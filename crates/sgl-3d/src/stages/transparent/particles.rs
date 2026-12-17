//! Wicked Engine 4323a33, WickedEngine/wiEmittedParticle.cpp (MIT,
//! LICENSE-wicked.txt). DrawInstancedIndirect from a compacted visible
//! list, reused for incident radiance and composite before the next view.
use super::effects::{Effects, GLOW};
use crate::Scene;
use crate::shading::{
    self,
    particles::{self, LANES, PARTICLES},
    sprite::SPRITE,
};
use crate::view::{
    FrameViews,
    compile::{Compiled, Creator},
    frame::FrameContext,
};

pub(crate) static DRAW: shading::Module = shading::Module {
    name: "particle draw",
    source: sgl_post_fx::embed_wgsl!("particles.wgsl"),
    deps: &[&GLOW, &SPRITE, &PARTICLES],
};
pub(crate) static CULL: shading::Module = shading::Module {
    name: "particle culling",
    source: sgl_post_fx::embed_wgsl!("particle_cull.wgsl"),
    deps: &[&shading::UNIFORMS, &SPRITE, &PARTICLES],
};

pub(crate) fn visible(scene: &Scene, views: &FrameViews) -> bool {
    scene
        .particles
        .as_ref()
        .and_then(|pool| pool.bounds())
        .is_some_and(|bounds| {
            crate::view::culling::clip_intersects(bounds, views.camera.view.view_projection())
        })
}

struct Programs {
    pipeline: wgpu::ComputePipeline,
    camera: wgpu::BindGroupLayout,
    glow: Effects,
}

#[derive(Default)]
pub(crate) struct Particles {
    programs: Compiled<Programs>,
    wet: Compiled<Effects>,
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
        if !ctx.effective.composite.particles {
            if self.camera.is_some() && ctx.scene.particles.is_none() {
                self.camera = None;
                self.depth = [None, None];
            }
            return;
        }
        let pool = ctx.scene.particles.as_ref().unwrap();
        if ctx.effective.waterline.is_some() {
            self.wet.get(ctx.compiler, "wet particles", || {
                let draw = pool.layouts.draw.clone();
                move |creator| {
                    Effects::pipelines(
                        creator,
                        &shading::bind::water_frame(creator.device(), false),
                        Some(&draw),
                        true,
                    )
                }
            });
        }
        let Some(program) = self
            .programs
            .get(ctx.compiler, "particle visibility and glow", || {
                let unlit = ctx.bindings.unlit.clone();
                let draw = pool.layouts.draw.clone();
                let cull = pool.layouts.cull.clone();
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
                        layout: Some(&device.create_pipeline_layout(
                            &wgpu::PipelineLayoutDescriptor {
                                label: Some("particle culling"),
                                bind_group_layouts: &[Some(&camera), Some(&cull)],
                                immediate_size: 0,
                            },
                        )),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &[("PARTICLE_LANES", f64::from(LANES))],
                            ..Default::default()
                        },
                        cache: None,
                    });
                    pipeline
                        .zip(Effects::pipelines(creator, &unlit, Some(&draw), false))
                        .map(move |(pipeline, glow)| Programs {
                            pipeline,
                            camera,
                            glow,
                        })
                }
            })
        else {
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
        let state = pool.rendered();
        ctx.encoder.clear_buffer(&pool.draw_args, 4, Some(4));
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

    pub fn draw(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
        (device, depth, exposure): (&wgpu::Device, &wgpu::TextureView, &wgpu::TextureView),
        masked: bool,
        water: bool,
    ) {
        let Some(program) = self.programs.ready() else {
            return;
        };
        let pool = scene.particles.as_ref().unwrap();
        let index = if let Some(i) = self
            .depth
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(bound, _)| bound == depth))
        {
            i
        } else {
            let i = self.depth.iter().position(Option::is_none).unwrap_or(0);
            self.depth[i] = Some((
                depth.clone(),
                program.glow.depth_group(device, depth, exposure),
            ));
            i
        };
        let group = &self.depth[index].as_ref().expect("populated above").1;
        let glow = if water {
            let Some(wet) = self.wet.ready() else {
                return;
            };
            wet
        } else {
            &program.glow
        };
        glow.bind(pass, unlit, group, masked);
        pass.set_bind_group(2, &pool.rendered().draw, &[]);
        pass.draw_indirect(&pool.draw_args, 0);
    }

    pub fn draw_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
    ) {
        let Some(program) = self.programs.ready() else {
            return;
        };
        let pool = scene.particles.as_ref().unwrap();
        program.glow.bind_depth(pass, unlit);
        pass.set_bind_group(2, &pool.rendered().draw, &[]);
        pass.draw_indirect(&pool.draw_args, 0);
    }
}
