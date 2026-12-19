//! Wicked Engine 4323a33, WickedEngine/wiEmittedParticle.cpp (MIT,
//! LICENSE-wicked.txt). DrawInstancedIndirect from a compacted visible
//! list, reused for incident radiance and composite before the next view.
use super::effects::{Effects, SOFT_FADE};
use crate::Scene;
use crate::shading::{
    self,
    particles::{self, LANES, PARTICLES},
    sprite::SPRITE,
};
use crate::view::{
    FrameViews,
    compile::{Compiled, Creator, SharedModule},
    frame::FrameContext,
};

pub(crate) static DRAW: shading::Module = shading::Module {
    name: "particle draw",
    source: sgl_post_fx::embed_wgsl!("particles.wgsl"),
    deps: &[
        &SOFT_FADE,
        &shading::FRAME_FOG,
        &shading::TEMPORAL_MASKS,
        &SPRITE,
        &PARTICLES,
    ],
};
pub(crate) static CULL: shading::Module = shading::Module {
    name: "particle culling",
    source: sgl_post_fx::embed_wgsl!("particle_cull.wgsl"),
    deps: &[&shading::UNIFORMS, &SPRITE, &PARTICLES],
};

pub(crate) fn visible(scene: &Scene, views: &FrameViews) -> bool {
    !scene.particles.is_empty() && scene.particles.iter().any(|(_, pool)| in_view(pool, views))
}

fn in_view(pool: &crate::scene::particles::Pool, views: &FrameViews) -> bool {
    pool.bounds().is_some_and(|bounds| {
        crate::view::culling::clip_intersects(bounds, views.camera.view.view_projection())
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Look {
    pub blend: crate::ParticleBlend,
    pub textured: bool,
    pub extended: bool,
}

pub(super) struct ParticleProgram {
    pub look: Look,
    pub draw: wgpu::BindGroupLayout,
    pub shader: SharedModule,
}

struct Variant {
    look: Look,
    dry: Compiled<Effects>,
    wet: Compiled<Effects>,
}

struct Programs {
    pipeline: wgpu::ComputePipeline,
    camera: wgpu::BindGroupLayout,
}

#[derive(Default)]
pub(crate) struct Particles {
    programs: Compiled<Programs>,
    variants: Vec<Variant>,
    dry_shader: Option<SharedModule>,
    wet_shader: Option<SharedModule>,
    visible: Vec<(crate::ParticlePoolId, usize)>,
    camera: Option<wgpu::BindGroup>,
    depth: [Option<(wgpu::TextureView, wgpu::BindGroup)>; 2],
}

impl Particles {
    pub fn resize(&mut self) {
        self.depth = [None, None];
    }
    pub fn cull(&mut self, ctx: &mut FrameContext<'_>) {
        // Drop any cached depth binding whose target has been retired (e.g.
        // TAA turned off while the pool is hidden) while retaining both live
        // ping-pong depth targets across intermittent visibility (AR-14).
        for slot in &mut self.depth {
            if slot
                .as_ref()
                .is_some_and(|(view, _)| !ctx.targets.holds_depth(view))
            {
                *slot = None;
            }
        }
        self.visible.clear();
        if !ctx.effective.composite.particles {
            if self.camera.is_some()
                && (ctx.scene.particles.is_empty()
                    || !ctx
                        .scene
                        .particles
                        .iter()
                        .any(|(_, p)| p.bounds().is_some()))
            {
                self.camera = None;
                self.depth = [None, None];
            }
            return;
        }
        if ctx.scene.particles.is_empty() {
            return;
        }
        for (id, pool) in ctx
            .scene
            .particles
            .iter()
            .filter(|(_, p)| in_view(p, ctx.views))
        {
            let look = Look {
                blend: pool.blend,
                textured: pool.image.is_some(),
                extended: pool.appearance().is_some(),
            };
            let index = self
                .variants
                .iter()
                .position(|v| v.look == look)
                .unwrap_or_else(|| {
                    self.variants.push(Variant {
                        look,
                        dry: Default::default(),
                        wet: Default::default(),
                    });
                    self.variants.len() - 1
                });
            self.visible.push((id, index));
            let variant = &mut self.variants[index];
            let layouts = &pool.gpu().layouts;
            if ctx.effective.waterline.is_some() {
                variant.wet.get(ctx.compiler, "wet particles", || {
                    let draw = layouts.draw.clone();
                    let shader = self
                        .wet_shader
                        .get_or_insert_with(|| {
                            SharedModule::new("wet particles", || {
                                shading::compose_transparent(&[&DRAW], true)
                            })
                        })
                        .clone();
                    let program = ParticleProgram { look, draw, shader };
                    move |creator| {
                        Effects::pipelines(
                            creator,
                            &shading::bind::water_frame(creator.device(), false),
                            Some(&program),
                            true,
                        )
                    }
                });
            }
            let label = match (look.textured, look.blend) {
                (false, crate::ParticleBlend::Additive) => "additive particle orbs",
                (true, crate::ParticleBlend::Additive) => "additive particle images",
                (false, crate::ParticleBlend::Blended) => "blended particle orbs",
                (true, crate::ParticleBlend::Blended) => "blended particle images",
            };
            variant.dry.get(ctx.compiler, label, || {
                let unlit = ctx.bindings.unlit.clone();
                let draw = layouts.draw.clone();
                let shader = self
                    .dry_shader
                    .get_or_insert_with(|| SharedModule::composed(DRAW.name, &DRAW))
                    .clone();
                let program = ParticleProgram { look, draw, shader };
                move |creator| Effects::pipelines(creator, &unlit, Some(&program), false)
            });
        }
        let Some(program) = self.programs.get(ctx.compiler, "particle visibility", || {
            let cull = ctx
                .scene
                .particles
                .get(self.visible[0].0)
                .unwrap()
                .gpu()
                .layouts
                .cull
                .clone();
            move |creator: &Creator<'_>| {
                let device = creator.device();
                let camera = particles::camera(device);
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("particle culling"),
                    source: wgpu::ShaderSource::Wgsl(shading::compose(&[&CULL]).into()),
                });
                let pipeline = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("particle culling"),
                    module: &shader,
                    entry_point: Some("particle_cull"),
                    layout: Some(
                        &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("particle culling"),
                            bind_group_layouts: &[Some(&camera), Some(&cull)],
                            immediate_size: 0,
                        }),
                    ),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("PARTICLE_LANES", f64::from(LANES))],
                        ..Default::default()
                    },
                    cache: None,
                });
                pipeline.map(move |pipeline| Programs { pipeline, camera })
            }
        }) else {
            return;
        };
        let camera = self.camera.get_or_insert_with(|| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle camera"),
                layout: &program.camera,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ctx.views.camera.buffer.as_entire_binding(),
                }],
            })
        });
        for &(id, _) in &self.visible {
            let pool = ctx.scene.particles.get(id).unwrap();
            let state = pool.rendered();
            ctx.encoder.clear_buffer(&pool.gpu().draw_args, 4, Some(4));
            let mut pass = ctx
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("particle culling"),
                    timestamp_writes: ctx.timing.and_then(|t| t.compute_pass("particle culling")),
                });
            pass.set_pipeline(&program.pipeline);
            pass.set_bind_group(0, &*camera, &[]);
            pass.set_bind_group(1, &state.cull, &[]);
            pass.dispatch_workgroups_indirect(&state.dispatch, 0);
        }
    }

    pub fn draw(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
        (device, depth, exposure): (&wgpu::Device, &wgpu::TextureView, &wgpu::TextureView),
        masked: bool,
        water: bool,
    ) {
        if self.programs.ready().is_none() {
            return;
        }
        for &(id, index) in &self.visible {
            let pool = scene.particles.get(id).unwrap();
            let variant = &self.variants[index];
            let Some(effects) = (if water { &variant.wet } else { &variant.dry }).ready() else {
                continue;
            };
            let index = if let Some(i) = self
                .depth
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|(bound, _)| bound == depth))
            {
                i
            } else {
                let i = self.depth.iter().position(Option::is_none).unwrap_or(0);
                self.depth[i] = Some((depth.clone(), effects.depth_group(device, depth, exposure)));
                i
            };
            let group = &self.depth[index].as_ref().expect("populated above").1;
            effects.bind(pass, unlit, group, masked);
            pass.set_bind_group(2, &pool.rendered().draw, &[]);
            pass.draw_indirect(&pool.gpu().draw_args, 0);
        }
    }

    pub fn draw_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
    ) {
        if self.programs.ready().is_none() {
            return;
        }
        for &(id, index) in &self.visible {
            let Some(effects) = self.variants[index].dry.ready() else {
                continue;
            };
            let pool = scene.particles.get(id).unwrap();
            effects.bind_depth(pass, unlit);
            pass.set_bind_group(2, &pool.rendered().draw, &[]);
            pass.draw_indirect(&pool.gpu().draw_args, 0);
        }
    }
}
