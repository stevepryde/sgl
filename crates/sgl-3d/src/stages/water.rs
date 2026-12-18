//! Primary Prepare. Advance scene fields before snapshotting their shader
//! inputs. One compute pass per working field, timed as "water field".
use crate::scene::water::{Field, Step};
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::{Scene, counters, shading};

pub(crate) mod shore;
static GRID: shading::Module = shading::Module {
    name: "water grid",
    source: sgl_post_fx::embed_wgsl!("water_grid.wgsl"),
    deps: &[],
};

pub(crate) static WATER: shading::Module = shading::Module {
    name: "water field",
    source: sgl_post_fx::embed_wgsl!("water.wgsl"),
    deps: &[&GRID],
};

struct Programs {
    inputs: wgpu::BindGroupLayout,
    advance: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
}

const SLOT: u64 = size_of::<Step>() as u64;

impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(WATER.name),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&WATER]).into()),
        });
        let inputs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(WATER.name),
            entries: &[0, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding != 2,
                        }
                    },
                    has_dynamic_offset: binding == 0,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(WATER.name),
            bind_group_layouts: &[Some(&inputs)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        pipeline("advance")
            .zip(pipeline("publish"))
            .map(move |(advance, publish)| Self {
                inputs,
                advance,
                publish,
            })
    }

    fn groups(&self, device: &wgpu::Device, f: &mut Field) {
        if f.groups
            .as_ref()
            .is_some_and(|(layout, _)| layout == &self.inputs)
        {
            return;
        }
        // Each state can write either remaining state or either surface.
        let mut groups = Vec::with_capacity(12);
        for (i, src) in f.states.iter().enumerate() {
            for dst in [
                &f.states[(i + 1) % 3],
                &f.states[(i + 2) % 3],
                &f.surfaces[0],
                &f.surfaces[1],
            ] {
                groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(WATER.name),
                    layout: &self.inputs,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &f.uniforms,
                                offset: 0,
                                size: wgpu::BufferSize::new(SLOT),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dst.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: f.mask.as_entire_binding(),
                        },
                    ],
                }));
            }
        }
        f.groups = Some((self.inputs.clone(), groups));
    }
}

#[derive(Default)]
pub(crate) struct Water {
    programs: Compiled<Programs>,
    shore: Compiled<shore::Programs>,
}

impl Water {
    pub fn encode(
        &mut self,
        compiler: &Compiler,
        (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
        scene: &mut Scene,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        if scene.water.is_empty() {
            return;
        }
        let planning = compiler.planning();
        for f in &mut scene.water {
            let surface = f.prepare();
            if let Some(shore) = f.shore.as_ref().filter(|s| s.dirty)
                && let Some(programs) = self
                    .shore
                    .get(compiler, shore::SHORE.name, || shore::Programs::new)
                && !planning
            {
                if surface.is_none() {
                    counters::write_buffer(
                        queue,
                        &f.uniforms,
                        0,
                        bytemuck::bytes_of(&f.current.area),
                    );
                }
                programs.encode(device, encoder, f, &shore.view, timing);
            }
            // Keep the last finished pair readable even after submission.
            // Clear scratch before a sparse write after a reset, when the
            // retired pair rejoins scratch, or when replaying an abandoned
            // attempt whose later substeps dirtied scratch outside step 0.
            if !planning
                && (f.reset || ((f.current.retired || f.scratch_dirty) && surface.is_some()))
            {
                for (index, buffer) in f.states.iter().enumerate() {
                    if index != f.current.source {
                        encoder.clear_buffer(buffer, 0, None);
                    }
                }
                encoder.clear_buffer(&f.surfaces[f.current.surface ^ 1], 0, None);
            }
            let Some(surface) = surface else { continue };
            let Some(programs) = self.programs.get(compiler, WATER.name, || Programs::new) else {
                continue;
            };
            if planning {
                continue;
            }
            programs.groups(device, f);
            f.pending.push(surface);
            counters::write_buffer(queue, &f.uniforms, 0, bytemuck::cast_slice(&f.pending));
            f.pending.pop();
            let groups = &f.groups.as_ref().unwrap().1;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(WATER.name),
                timestamp_writes: timing.and_then(|t| t.compute_pass(WATER.name)),
            });
            let mut dispatch =
                |pipeline: &wgpu::ComputePipeline, slot: usize, group: usize, step: &Step| {
                    let size = step.size();
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &groups[group], &[slot as u32 * SLOT as u32]);
                    pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
                };
            let mut from = f.trial.as_ref().unwrap().state.source;
            for (slot, step) in f.pending.iter().enumerate() {
                if step.start == step.end {
                    continue;
                }
                let to = f.destination(from);
                dispatch(
                    &programs.advance,
                    slot,
                    4 * from + usize::from(to != (from + 1) % 3),
                    step,
                );
                from = to;
            }
            let output = &mut f.trial.as_mut().unwrap().state;
            output.source = from;
            dispatch(
                &programs.publish,
                f.pending.len(),
                4 * from + 2 + output.surface,
                &surface,
            );
            f.scratch_dirty = true;
        }
        scene.select_water_inputs(true);
    }
}

// Isolate the storage transaction. Public retries keep the reset queued,
// so withdraw it here to observe both finished buffers on a normal frame.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn an_unfinished_reset_preserves_the_source_for_republication() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let id = scene.add_water_field(Default::default(), &[]).unwrap();
    let mut water = Water::default();
    let compiler = Compiler::new(&device);
    let mut frame = |scene: &mut Scene, finish| {
        let mut encoder = device.create_command_encoder(&Default::default());
        water.encode(&compiler, (&device, &queue, &mut encoder), scene, None);
        queue.submit([encoder.finish()]);
        if finish {
            scene.test_frame(&device, &queue);
        }
    };
    let crest = crate::WaterImpulse {
        center: [0.125; 2],
        height: 0.25,
        radius: 0.125,
    };
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sample = |scene: &Scene| {
        let mut encoder = device.create_command_encoder(&Default::default());
        let (tx, rx) = std::sync::mpsc::channel();
        scene
            .sample_water(
                id,
                &[crest.center],
                &mut encoder,
                &readback,
                move |_, samples| {
                    tx.send(samples.unwrap()[0]).unwrap();
                },
            )
            .unwrap();
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.try_recv().unwrap()
    };
    scene.advance_water(id, 0.005, &[crest]).unwrap();
    frame(&mut scene, true);
    assert_eq!(sample(&scene).height, 0.);
    scene.advance_water(id, 0.005, &[]).unwrap();
    frame(&mut scene, true);
    let before = sample(&scene);
    assert!(before.height > 0. && before.foam == 0.);
    scene.reset_water(id).unwrap();
    frame(&mut scene, false);
    scene.water[0].reset = false;
    frame(&mut scene, true);
    assert_eq!(sample(&scene).height, before.height);
    // Publishing foam reads the simulation source without evolving it.
    scene.set_water_foam(id, true).unwrap();
    frame(&mut scene, true);
    let after = sample(&scene);
    assert_eq!(after.height, before.height);
    assert!(after.foam > 0.);
}

// Multi-step sparse retry regression: an 8×8 basin with isolated wet cells
// at (1,1) and (6,6). Three 10 ms ticks (impulse at first, then second, then
// none) submitted without finish and retried must match an uninterrupted run
// exactly instead of double-accumulating the second cell from dirty scratch.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn an_abandoned_multi_step_sparse_submission_retries_identically() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let field = crate::WaterField {
        resolution: 8,
        extent: 2.0,
        depth: 2.0,
        displacement_bound: 1.0,
        foam: false,
    };
    let mut obstacles = vec![true; 64];
    obstacles[8 + 1] = false; // (1, 1)
    obstacles[6 * 8 + 6] = false; // (6, 6)
    let cell = |ix: usize, iz: usize| [(ix as f32 + 0.5) * 0.25, (iz as f32 + 0.5) * 0.25];
    let p1 = cell(1, 1);
    let p2 = cell(6, 6);
    let run = |abandon_once: bool| {
        let mut scene = Scene::new(&device, &queue);
        let id = scene.add_water_field(field, &obstacles).unwrap();
        let mut water = Water::default();
        let compiler = Compiler::new(&device);
        let imp = |center| crate::WaterImpulse {
            center,
            height: 0.25,
            radius: 0.1,
        };
        scene.advance_water(id, 0.01, &[imp(p1)]).unwrap();
        scene.advance_water(id, 0.01, &[imp(p2)]).unwrap();
        scene.advance_water(id, 0.01, &[]).unwrap();
        let mut encode_submit = |scene: &mut Scene, finish: bool| {
            let mut encoder = device.create_command_encoder(&Default::default());
            water.encode(&compiler, (&device, &queue, &mut encoder), scene, None);
            queue.submit([encoder.finish()]);
            if finish {
                scene.test_frame(&device, &queue);
            }
        };
        if abandon_once {
            encode_submit(&mut scene, false);
        }
        encode_submit(&mut scene, true);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let (tx, rx) = std::sync::mpsc::channel();
        scene
            .sample_water(id, &[p1, p2], &mut encoder, &readback, move |_, samples| {
                tx.send(samples.unwrap().to_vec()).unwrap();
            })
            .unwrap();
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.try_recv().unwrap()
    };
    let clean = run(false);
    let retried = run(true);
    assert!(
        clean[1].height > 0.15 && clean[1].height < 0.30,
        "unexpected baseline height at (6,6): {:?}",
        clean[1]
    );
    assert_eq!(retried[0].height, clean[0].height);
    assert_eq!(retried[1].height, clean[1].height);
}
