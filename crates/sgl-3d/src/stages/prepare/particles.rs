//! Wicked Engine 4323a33, WickedEngine/wiEmittedParticle.cpp (MIT,
//! LICENSE-wicked.txt). Live-list ping-pong, indirect simulation and
//! separate visibility for SGL's views. The scene owns both parities.
use crate::shading::{
    self,
    particles::{LANES, PARTICLES},
};
use crate::timing::GpuTiming;
use crate::view::compile::{Compiled, Compiler, Creator, SharedModule};

pub(crate) static SIMULATION: shading::Module = shading::Module {
    name: "particle simulation",
    source: sgl_post_fx::embed_wgsl!("particles.wgsl"),
    deps: &[&PARTICLES],
};

#[derive(Default)]
pub(crate) struct Simulation {
    shader: Option<SharedModule>,
    programs: [Compiled<[wgpu::ComputePipeline; 2]>; 4],
}

impl Simulation {
    pub fn encode(
        &mut self,
        compiler: &Compiler,
        encoder: &mut wgpu::CommandEncoder,
        scene: &crate::Scene,
        timing: Option<&GpuTiming>,
    ) {
        if scene.particles.is_empty() {
            return;
        }
        for (_, pool) in scene.particles.iter() {
            let Some(count) = pool.step() else { continue };
            let field = pool.field.is_some();
            let extended = pool.appearance().is_some();
            let Some([emit, simulate]) = self.programs
                [usize::from(field) + 2 * usize::from(extended)]
            .get(compiler, "particle simulation", || {
                let shader = self
                    .shader
                    .get_or_insert_with(|| SharedModule::composed(SIMULATION.name, &SIMULATION))
                    .clone();
                let group = pool.gpu().layouts.simulation.clone();
                move |creator: &Creator<'_>| {
                    let entries = if field {
                        ["emit_field", "simulate_field"]
                    } else {
                        ["emit", "simulate"]
                    };
                    let device = creator.device();
                    let shader = shader.get(device);
                    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("particle simulation"),
                        bind_group_layouts: &[Some(&group)],
                        immediate_size: 0,
                    });
                    crate::view::compile::Creation::array(entries.map(|entry| {
                        creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: Some(&layout),
                            module: shader,
                            entry_point: Some(entry),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[
                                    ("PARTICLE_LANES", f64::from(LANES)),
                                    ("extended_appearance", f64::from(extended)),
                                ],
                                ..Default::default()
                            },
                            cache: None,
                        })
                    }))
                }
            }) else {
                continue;
            };
            let next = pool.rendered();
            encoder.clear_buffer(&next.live, 0, Some(4));
            encoder.clear_buffer(&next.dispatch, 0, Some(4));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle simulation"),
                timestamp_writes: timing.and_then(|t| t.compute_pass("particle simulation")),
            });
            pass.set_bind_group(0, &next.simulation, &[]);
            if count > 0 {
                pass.set_pipeline(emit);
                pass.dispatch_workgroups(count.div_ceil(LANES), 1, 1);
            }
            pass.set_pipeline(simulate);
            pass.dispatch_workgroups_indirect(&pool.current().dispatch, 0);
        }
    }
}
