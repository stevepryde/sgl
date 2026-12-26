//! The bounded medium uses the nearest transmitting receiver, including
//! its planar or screen-space picture. One snapshot, one resolve. Only
//! temporal views keep path classes and only finish promotes the trial.
use crate::shading::{
    bind::{BindingTier, WATER_SPAN_FORMAT},
    gbuffer::COLOR,
    water_style::{BASIN_STYLE_CHANGED, BASIN_STYLIZED, WaterStyleUniform},
};
use crate::view::{
    FrameViews,
    compile::{Compiled, Creation, Creator},
    culling::{Frustum, widening},
    frame::FrameContext,
    history::Kept,
    pipelines::{GeometryPass, GeometryPipelines},
    targets::{attachment, mask_targets, target, target_with_usage},
};
use crate::{FrameInput, Scene, WaterMedium, shading};
use glam::Mat4;

pub(crate) fn program() -> String {
    use shading::shader::resources::{Kind, OCEAN_SURFACE, WATER_WAVE, ocean_accessor, ocean_type};
    ocean_type(&[Kind::Ocean])
        + OCEAN_SURFACE
        + WATER_WAVE
        + &ocean_accessor("basin_sea")
        + include_str!("water_grid.wgsl")
        + &shading::compose(&[&WATERLINE])
}

static WATERLINE: shading::Module = shading::Module {
    name: "waterline",
    source: sgl_post_fx::embed_wgsl!("waterline.wgsl"),
    deps: &[
        &shading::FULLSCREEN_VS,
        &shading::UNIFORMS,
        &shading::VIEW_DEPTH,
        &shading::GBUFFER,
        &shading::WATER_OPTICS,
        &shading::WATER_STYLE,
        &shading::TEMPORAL_MASKS,
        &shading::SCENE_COLOR,
        &shading::PROBE_SAMPLING,
    ],
};

/// Include the segment from eye to near clip. The projection's last
/// plane normally culls it. The eye plane rejects basins behind us.
pub(crate) fn visible(scene: &Scene, input: &FrameInput, size: [u32; 2]) -> Option<WaterMedium> {
    let mut m = scene.water_medium()?;
    // OceanQuality::Off binds a level surface to the receiver. Skip its
    // grid, bounds inflation and bindings here as well.
    if m.sea(scene).is_some_and(|o| o.trial.is_none()) {
        m.ocean = None;
    }
    let mut bounds = m.bounds;
    bounds[1].y += m.bound(scene);
    let c = input.camera;
    let scale = widening(size);
    let projection = Mat4::from_scale(scale.extend(1.)) * c.projection;
    let frustum = Frustum::new(c.view, projection, Mat4::IDENTITY, [0.; 2]);
    frustum.reaches_from_eye(c.view, bounds).then_some(m)
}

/// Keep material order and depth ties. Only the top's batches opt into
/// the two-sided receiver variant with its signed boundary marker.
pub(super) fn receivers(
    views: &FrameViews,
    scene: &Scene,
    pipelines: &mut GeometryPipelines,
    medium: Option<WaterMedium>,
    pass: &mut wgpu::RenderPass<'_>,
) {
    let list = &views.blended;
    let mut first = 0;
    while first < list.batch_count() {
        let water = |i| medium.is_some_and(|m| list.batch_material(i) == m.surface);
        let active = water(first);
        let end = if medium.is_some() {
            (first + 1..list.batch_count())
                .find(|&i| water(i) != active)
                .unwrap_or(list.batch_count())
        } else {
            list.batch_count()
        };
        let kind = if active {
            GeometryPass::WaterReceiver
        } else {
            GeometryPass::Receivers
        };
        list.draw_batches(scene, pipelines, &views.instances, pass, kind, first..end);
        first = end;
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Basin {
    low: [f32; 3],
    ior: f32,
    high: [f32; 3],
    side: u32,
    extinction: [f32; 3],
    sky_affect: f32,
    scatter: [f32; 3],
    flags: u32,
    bound: f32,
    spacing: f32,
    grid_origin: [f32; 2],
}

#[cfg(test)]
pub(crate) fn mirror() -> shading::layout_tests::Mirror {
    shading::layout_tests::mirror!(
        "waterline",
        "Basin",
        Basin,
        [
            low,
            ior,
            high,
            side,
            extinction,
            sky_affect,
            scatter,
            flags,
            bound,
            spacing,
            grid_origin
        ]
    )
}

struct Program {
    pipe: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
}

fn programs(creator: &Creator<'_>) -> Creation<[Program; 2]> {
    let module = creator
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("waterline"),
            source: wgpu::ShaderSource::Wgsl(program().into()),
        });
    let [reactive, composition] = mask_targets();
    let attachments = [
        Some(COLOR.into()),
        Some(WATER_SPAN_FORMAT.into()),
        reactive,
        composition,
        Some(wgpu::TextureFormat::R8Uint.into()),
    ];
    let create = |masked| {
        creator
            .render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("waterline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(shading::FULLSCREEN_VS_ENTRY),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(if masked {
                        "water_temporal_fs"
                    } else {
                        "water_fs"
                    }),
                    compilation_options: Default::default(),
                    targets: if masked {
                        &attachments
                    } else {
                        &attachments[..2]
                    },
                }),
                primitive: Default::default(),
                multisample: Default::default(),
                depth_stencil: None,
                multiview_mask: None,
                cache: None,
            })
            .map(|pipe| Program {
                layout: pipe.get_bind_group_layout(0),
                pipe,
            })
    };
    create(false).zip(create(true)).map(|(a, b)| [a, b])
}

#[derive(Default)]
pub(crate) struct Waterline {
    programs: Compiled<[Program; 2]>,
    live: Option<Box<Inputs>>,
}

struct Inputs {
    copy: wgpu::TextureView,
    span: wgpu::TextureView,
    lit: Option<crate::view::cached_group::CachedGroup>,
    lit_gi: Option<u64>,
    unlit: Option<crate::view::cached_group::CachedGroup>,
    basin: wgpu::Buffer,
    style: wgpu::Buffer,
    written: Option<Basin>,
    written_style: Option<WaterStyleUniform>,
    paths: Option<[wgpu::TextureView; 2]>,
    history: Kept<usize>,
    committed_style: Kept<Option<WaterStyleUniform>>,
    // Depth, waves and path parity advance independently, especially
    // after long pauses, skipped receivers and replays. Keep each live
    // combination until one of its owners releases it.
    groups: Vec<(Key, wgpu::BindGroup)>,
}
#[derive(PartialEq)]
struct Key {
    depth: wgpu::TextureView,
    nearest: wgpu::TextureView,
    pmrem: wgpu::TextureView,
    picture: wgpu::TextureView,
    fog: wgpu::TextureView,
    field: Option<wgpu::Buffer>,
    sea: Option<wgpu::Buffer>,
    shore: Option<wgpu::TextureView>,
    previous: Option<usize>,
}

impl Waterline {
    pub fn forget_groups(&mut self) {
        if let Some(live) = &mut self.live {
            live.groups.clear();
            if let Some(lit) = &mut live.lit {
                lit.forget();
            }
            if let Some(unlit) = &mut live.unlit {
                unlit.forget();
            }
        }
    }
    pub fn has_history(&self) -> bool {
        self.live
            .as_ref()
            .is_some_and(|i| i.history.last().is_some())
    }
    pub(super) fn span(&self) -> Option<&wgpu::TextureView> {
        self.live.as_ref().map(|live| &live.span)
    }
    pub(crate) fn release(&mut self) -> bool {
        self.live.take().is_some()
    }
    pub(crate) fn settle(&mut self, finished: bool) -> bool {
        if let Some(live) = &mut self.live {
            if finished && live.history.last().is_some() && live.history.left().is_none() {
                self.live = None;
                return true;
            }
            live.history.settle(finished);
            live.committed_style.settle(finished);
        }
        false
    }
    pub(super) fn group(&mut self, ctx: &FrameContext<'_>, lit: bool) -> Option<wgpu::BindGroup> {
        let live = self.live.as_mut()?;
        let slot = if lit { &mut live.lit } else { &mut live.unlit };
        let group = slot.get_or_insert_with(|| {
            crate::view::cached_group::CachedGroup::new(shading::bind::water_frame(ctx.device, lit))
        });
        Some(
            ctx.bindings
                .water_group(ctx.device, ctx.scene, group, lit, &live.basin, &live.span)
                .clone(),
        )
    }
    pub(super) fn encode(
        &mut self,
        ctx: &mut FrameContext<'_>,
        medium: WaterMedium,
        tier: BindingTier,
        picture: &wgpu::TextureView,
        cleared: bool,
    ) {
        let masks = ctx.targets.temporal_masks();
        let device = ctx.device;
        let size = ctx.sizes.render;
        let live = self.live.get_or_insert_with(|| {
            Box::new(Inputs {
                span: target_with_usage(
                    device,
                    "water span",
                    size,
                    WATER_SPAN_FORMAT,
                    wgpu::TextureUsages::STORAGE_BINDING,
                ),
                lit: None,
                lit_gi: None,
                unlit: None,
                copy: target(device, "water background", size, COLOR),
                basin: crate::counters::buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some("water medium"),
                        size: size_of::<Basin>() as u64,
                        // Also the unused read-only storage slot without waves.
                        usage: wgpu::BufferUsages::UNIFORM
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    },
                ),
                style: crate::counters::buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some("water style"),
                        size: size_of::<WaterStyleUniform>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                ),
                written: None,
                written_style: None,
                paths: None,
                history: Kept::default(),
                committed_style: Kept::default(),
                groups: Vec::new(),
            })
        });
        if live.lit_gi != ctx.bindings.gi_generation {
            if let Some(lit) = &mut live.lit {
                lit.forget();
            }
            live.lit_gi = ctx.bindings.gi_generation;
        }
        let Some(programs) = self.programs.get(ctx.compiler, "waterline", || programs) else {
            return;
        };
        let program = &programs[usize::from(masks.is_some())];
        if live.paths.is_none() && masks.is_some() {
            live.groups.clear();
            live.history.forget();
            live.committed_style.forget();
            live.paths = masks.map(|_| {
                std::array::from_fn(|_| {
                    target(device, "water path", size, wgpu::TextureFormat::R8Uint)
                })
            });
        }
        let previous = live.history.last().copied().unwrap_or(0);
        let valid = ctx.history.valid && live.history.last().is_some();
        let stylized = medium.style.is_stylized();
        let active_style = stylized.then(|| {
            let uniform = WaterStyleUniform::from_style(medium.style);
            if live.written_style != Some(uniform) {
                crate::counters::write_buffer(
                    ctx.queue,
                    &live.style,
                    0,
                    bytemuck::bytes_of(&uniform),
                );
                live.written_style = Some(uniform);
            }
            uniform
        });
        let style_changed = valid
            && live
                .committed_style
                .last()
                .is_some_and(|prev| *prev != active_style);
        let field = medium.waves(ctx.scene);
        let wave = field.map(|f| {
            let state = f.trial.as_ref().map_or(&f.current, |t| &t.state);
            &f.surfaces[state.surface]
        });
        let ocean = medium.sea(ctx.scene);
        let sea = ocean.and_then(|o| {
            o.target()
                .checked_sub(1)
                .map(|i| &o.gpu.as_ref().unwrap().surfaces[i])
        });
        let shore = field.and_then(|f| f.shore.as_ref()).map(|s| &s.view);
        let origin = medium.origin();
        let basin = Basin {
            low: medium.bounds[0].to_array(),
            high: medium.bounds[1].to_array(),
            extinction: medium.extinction.to_array(),
            scatter: medium.in_scattering.to_array(),
            ior: ctx.scene.drawn_material(medium.surface).values.ior,
            bound: medium.bound(ctx.scene),
            spacing: field.map_or_else(
                || ocean.map_or(0., |o| o.sea.extent / crate::content::ocean::SIDE as f32),
                |f| f.current.area.spacing,
            ),
            grid_origin: origin.to_array(),
            side: field.map_or(0, |f| f.current.area.side),
            sky_affect: ctx.input.fog.sky_affect.clamp(0., 1.),
            flags: u32::from(tier == BindingTier::Extended)
                | u32::from(valid) << 1
                | u32::from(sea.is_some()) << 2
                | u32::from(shore.is_some()) << 3
                | ctx.scene.water_open_edges << 4
                | if stylized { BASIN_STYLIZED } else { 0 }
                | if style_changed {
                    BASIN_STYLE_CHANGED
                } else {
                    0
                },
        };
        if live.written != Some(basin) {
            crate::counters::write_buffer(ctx.queue, &live.basin, 0, bytemuck::bytes_of(&basin));
            live.written = Some(basin);
        }
        let targets = ctx.targets;
        let fog = ctx.bindings.fog();
        let key = Key {
            depth: targets.depth.clone(),
            nearest: ctx.surface.depth.clone(),
            pmrem: ctx.bindings.environment().pmrem.clone(),
            picture: picture.clone(),
            fog: fog.view.clone(),
            field: wave.cloned(),
            sea: sea.cloned(),
            shore: shore.cloned(),
            previous: masks.map(|_| previous),
        };
        live.groups.retain(|(k, _)| {
            targets.holds_depth(&k.depth)
                && targets.holds_surface_depth(&k.nearest)
                && k.pmrem == ctx.bindings.environment().pmrem
                && k.picture == *picture
                && k.fog == *fog.view
                && k.shore.as_ref() == shore
                && match (&k.sea, sea) {
                    (None, None) => true,
                    (Some(b), Some(_)) => ocean.unwrap().gpu.as_ref().unwrap().surfaces.contains(b),
                    _ => false,
                }
                && match (&k.field, field) {
                    (None, None) => true,
                    (Some(buffer), Some(f)) => f.surfaces.contains(buffer),
                    _ => false,
                }
        });
        let tex = wgpu::BindingResource::TextureView;
        let mut entries = [
            (0, ctx.views.camera.buffer.as_entire_binding()),
            (1, ctx.bindings.frame.as_entire_binding()),
            (2, live.basin.as_entire_binding()),
            (3, wave.unwrap_or(&live.basin).as_entire_binding()),
            (4, tex(&targets.depth)),
            (5, tex(ctx.surface.depth)),
            (6, tex(ctx.surface.receivers)),
            (7, tex(&live.copy)),
            (8, tex(picture)),
            (9, tex(fog.view)),
            (10, wgpu::BindingResource::Sampler(fog.sampler)),
            (11, tex(&ctx.bindings.environment().pmrem)),
            (14, sea.unwrap_or(&live.basin).as_entire_binding()),
            (15, tex(shore.unwrap_or(&live.copy))),
            (16, live.style.as_entire_binding()),
            (12, tex(&live.copy)),
            (13, tex(&targets.motion)),
        ];
        let mut attachments = [
            attachment(&targets.composite),
            attachment(&live.span),
            None,
            None,
            None,
        ];
        let (num, count) = if let (Some(masks), Some(paths)) = (masks, &live.paths) {
            entries[15].1 = tex(&paths[previous]);
            let next = previous ^ 1;
            live.history.leave(next);
            live.committed_style.leave(active_style);
            attachments[2] = super::loaded(attachment(&masks[0]), cleared);
            attachments[3] = super::loaded(attachment(&masks[1]), cleared);
            attachments[4] = attachment(&paths[next]);
            (17, 5)
        } else {
            (15, 2)
        };
        let index = live
            .groups
            .iter()
            .position(|(k, _)| *k == key)
            .unwrap_or_else(|| {
                let entries =
                    entries.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("waterline"),
                    layout: &program.layout,
                    entries: &entries[..num],
                });
                live.groups.push((key, group));
                live.groups.len() - 1
            });
        let group = &live.groups[index].1;
        let image = targets.composite.texture();
        ctx.encoder.copy_texture_to_texture(
            image.as_image_copy(),
            live.copy.texture().as_image_copy(),
            image.size(),
        );
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("waterline"),
            color_attachments: &attachments[..count],
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("waterline")),
            ..Default::default()
        });
        pass.set_pipeline(&program.pipe);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
