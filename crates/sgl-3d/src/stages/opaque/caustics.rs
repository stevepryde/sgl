//! Project the field independently of the camera after light visibility,
//! then specialise only the participating material's lighting draws.
pub(crate) mod gpu;

use crate::scene::{
    caustics::{Allocation, Lease},
    static_edits::{grown, posed_bounds},
};
use crate::settings::CausticsQuality;
use crate::shading::{self, bind, caustics::Params, material};
use crate::view::{
    compile::Compiled,
    culling::{Frustum, widening},
    frame::{CameraMask, FrameContext},
    pipelines::{CameraShadows, GeometryPass},
};
use crate::{MaterialId, ShaderResourceId, WaterCaustics, counters};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::BindingResource as Resource;

pub(crate) static PROJECT: shading::Module = shading::Module {
    name: "water caustics",
    source: sgl_post_fx::embed_wgsl!("caustics/project.wgsl"),
    deps: &[&shading::WATER_PARAMS, &shading::PBR, &shading::FINITE],
};

#[derive(Default)]
pub(super) struct Caustics {
    programs: [Compiled<gpu::Programs>; 2],
    lease: Option<Arc<Lease>>,
    scene: u64,
    side: u32,
    written: Option<(Params, ShaderResourceId, u64)>,
}

pub(super) struct Receiver {
    material: MaterialId,
    group: wgpu::BindGroup,
}

// An empty wet volume can go away. Keep a warmed allocation across
// intermittent visibility, including a moving hull leaving the basin.
enum Coverage {
    Absent,
    Hidden,
    Visible,
}
fn coverage(ctx: &FrameContext<'_>, c: WaterCaustics) -> Coverage {
    let scene = ctx.scene;
    let material = scene.drawn_material(c.receiver);
    if material.values.unlit || material.values.blended() || material.users.is_empty() {
        return Coverage::Absent;
    }
    // The prepared list also excludes a reflected camera's own surface.
    let enabled = ctx
        .views
        .camera
        .list
        .holds_materials(&|id| id == c.receiver);
    let view = &ctx.values.view;
    let expanded = Mat4::from_scale(widening(ctx.sizes.render).extend(1.));
    let frustum = Frustum::new(
        Mat4::from_cols_array_2d(&view.view),
        expanded * Mat4::from_cols_array_2d(&view.projection),
        Mat4::IDENTITY,
        [0.; 2],
    );
    let min = c.origin - Vec3::Y * c.depths[1];
    let max = c.origin + Vec3::new(c.extent, -c.depths[0], c.extent);
    let reaches = |[lo, hi]: [Vec3; 2]| {
        let wet = [lo.max(min), hi.min(max)];
        wet[0].cmple(wet[1]).all() && frustum.reaches(wet)
    };
    let mut result = Coverage::Absent;
    for (_, p) in scene.scatter.iter() {
        for mesh in &scene.drawn_model(p.model).meshes {
            if mesh.material != c.receiver || !mesh.scatter_drawable() {
                continue;
            }
            result = Coverage::Hidden;
            let radius = scene.scatter_radius(mesh, material.values);
            if enabled && p.chunks.iter().any(|chunk| reaches(chunk.bounds(radius))) {
                return Coverage::Visible;
            }
        }
    }
    for &model in material.users.keys() {
        let m = scene.drawn_model(model);
        for &id in scene.instances.of_model(model) {
            result = Coverage::Hidden;
            let instance = scene.instances.get(id).unwrap();
            if !enabled || !instance.state.visible {
                continue;
            }
            for (index, mesh) in m.meshes.iter().enumerate() {
                if mesh.material != c.receiver {
                    continue;
                }
                let Some(bounds) = instance.mesh_bounds(m, index) else {
                    continue;
                };
                let bounds = posed_bounds(
                    grown(bounds, material.displacement_bound()),
                    instance.state.pose,
                );
                if reaches(bounds) {
                    return Coverage::Visible;
                }
            }
        }
    }
    result
}

impl Caustics {
    pub(super) fn release(&mut self) {
        self.lease = None;
        self.written = None;
    }

    pub(super) fn prepare(
        &mut self,
        ctx: &mut FrameContext<'_>,
        mask: Option<CameraMask<'_>>,
    ) -> Option<Receiver> {
        let quality = ctx.effective.water_caustics;
        let source = ctx
            .scene
            .caustics
            .as_ref()
            .filter(|_| quality != CausticsQuality::Off);
        let Some(source) = source else {
            self.release();
            return None;
        };
        let c = source.config;
        let light = ctx.values.frame.directional_lights[c.light];
        let toward = Vec3::from(light.direction_to_light).normalize_or_zero();
        // A clear, index-matched interface is optically invisible, including
        // at grazing incidence where Schlick alone would reflect light.
        let invisible =
            c.ior == 1. && (c.attenuation_distance.is_infinite() || c.attenuation_color == [1.; 3]);
        if invisible
            || light.illuminance <= 0.
            || toward.y <= 0.
            || !light.color.iter().any(|v| *v > 0.)
        {
            self.release();
            return None;
        }
        let (side, layers) = match quality {
            CausticsQuality::Low => (96, 4),
            CausticsQuality::High => (192, 8),
            CausticsQuality::Off => unreachable!(),
        };
        if self.scene != ctx.scene.id || self.side != side {
            self.release();
        }
        let attempt = ctx.scene.caustics_attempt();
        match coverage(ctx, c) {
            Coverage::Absent => {
                self.release();
                return None;
            }
            Coverage::Hidden => {
                if !ctx.compiler.planning()
                    && let Some(lease) = &self.lease
                    && let Some(a) = lease.lock().unwrap().as_mut()
                {
                    a.attempt = attempt;
                    a.pending = false;
                    if !same_mask(a, mask) {
                        a.lighting = None;
                    }
                }
                return None;
            }
            Coverage::Visible => {}
        }
        let field = ctx.scene.caustic_surface(source);
        let texture = matches!(field.binding, Resource::TextureView(_));
        let programs = self.programs[usize::from(texture)].get(ctx.compiler, PROJECT.name, || {
            move |creator: &crate::view::compile::Creator<'_>| gpu::Programs::new(creator, texture)
        });
        let params = Params {
            origin: c.origin.to_array(),
            extent: c.extent,
            toward: toward.to_array(),
            ior: c.ior,
            absorption: c
                .attenuation_color
                .map(|v| material::attenuation_coefficient(v, c.attenuation_distance)),
            f0: material::ior_f0(c.ior),
            depths: c.depths,
            size: field.size,
            side,
            layers,
            light: c.light as u32,
            pad: 0,
        };
        if self
            .lease
            .as_ref()
            .is_none_or(|l| l.lock().unwrap().is_none())
        {
            let lease = Arc::new(Lease::new(Some(gpu::allocate(ctx.device, side, layers))));
            source.register(&lease);
            self.scene = ctx.scene.id;
            self.side = side;
            self.lease = Some(lease);
            self.written = None;
        }
        let mut data = self.lease.as_ref().unwrap().lock().unwrap();
        let a = data.as_mut().unwrap();
        if !ctx.compiler.planning() {
            a.attempt = attempt;
            let previous = self.written;
            if previous.is_none_or(|(p, _, _)| p != params) {
                counters::write_buffer(ctx.queue, &a.uniform, 0, bytemuck::bytes_of(&params));
            }
            // Placement and light slot change the lookup alone.
            let same = previous.is_some_and(|(p, id, revision)| {
                id == c.field
                    && revision == field.revision
                    && Params {
                        origin: params.origin,
                        light: params.light,
                        ..p
                    } == params
            });
            self.written = Some((params, c.field, field.revision));
            if !a.valid || !same {
                a.valid = false;
                a.pending = true;
                programs.unwrap().generate(ctx, a, field, &params);
            }
        }
        let shadows = match mask {
            None => CameraShadows::WaterMaps,
            Some(CameraMask::Contact(_)) => CameraShadows::WaterContactMask,
            Some(CameraMask::Traced(_)) => CameraShadows::WaterShadowMask,
        };
        let layout = ctx.pipelines.water_layout(ctx.device, shadows);
        if !same_mask(a, mask) {
            let (view, slots) = resources(mask);
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: bind::caustics::PARAMS,
                    resource: a.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: bind::caustics::VOLUME,
                    resource: Resource::TextureView(&a.volume),
                },
            ];
            if let Some(view) = view {
                entries.push(wgpu::BindGroupEntry {
                    binding: if slots.is_some() {
                        bind::shadow_mask::MASK
                    } else {
                        bind::contact_shadow::MASK
                    },
                    resource: Resource::TextureView(view),
                });
            }
            if let Some(slots) = slots {
                entries.push(wgpu::BindGroupEntry {
                    binding: bind::shadow_mask::SLOTS,
                    resource: slots.as_entire_binding(),
                });
            }
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water receiver"),
                layout,
                entries: &entries,
            });
            a.lighting = Some((view.cloned(), slots.cloned(), group));
        }
        Some(Receiver {
            material: c.receiver,
            group: a.lighting.as_ref().unwrap().2.clone(),
        })
    }
}

fn resources(mask: Option<CameraMask<'_>>) -> (Option<&wgpu::TextureView>, Option<&wgpu::Buffer>) {
    match mask {
        None => (None, None),
        Some(CameraMask::Contact(v)) => (Some(v), None),
        Some(CameraMask::Traced(m)) => (Some(m.mask), Some(m.slots)),
    }
}

fn same_mask(a: &Allocation, mask: Option<CameraMask<'_>>) -> bool {
    a.lighting
        .as_ref()
        .is_some_and(|(v, s, _)| (v.as_ref(), s.as_ref()) == resources(mask))
}

pub(super) fn draw(
    scene: &crate::Scene,
    pipelines: &mut crate::view::pipelines::GeometryPipelines,
    list: &crate::view::draw_list::gpu::GpuList,
    pass: &mut wgpu::RenderPass<'_>,
    kind: GeometryPass,
    receiver: Option<Receiver>,
    dry: Option<&wgpu::BindGroup>,
) {
    let Some(receiver) = receiver else {
        if let Some(group) = dry {
            pass.set_bind_group(3, group, &[]);
        }
        list.draw(scene, pipelines, pass, kind);
        return;
    };
    let mut wet = kind;
    match &mut wet {
        GeometryPass::Lighting { shadows, .. } | GeometryPass::Fused { shadows, .. } => {
            *shadows = shadows.water()
        }
        _ => unreachable!(),
    }
    list.draw_runs(
        scene,
        pipelines,
        pass,
        receiver.material,
        |receives, pass| {
            if receives {
                pass.set_bind_group(3, &receiver.group, &[]);
                wet
            } else {
                pass.set_bind_group(3, dry, &[]);
                kind
            }
        },
    );
}
