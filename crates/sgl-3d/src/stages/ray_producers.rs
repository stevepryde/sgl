//! Prepare's optional ray producers. The scene has chosen its final ranges.
//! Record into the frame encoder before emission mips, BLAS builds and GI.
use crate::content::identity::Identity;
use crate::scene::ray_emission::bake::uniform;
use crate::shading::{material::animation_phase, shader};
use crate::view::compile::{Compiled, Compiler};
use crate::{InstanceId, RayEmissionId, Scene, ShaderId};
use std::collections::HashMap;

const BAKE: &str = "ray emission bake";
const VERTICES: &str = "ray material vertices";
const LEAVES: &str = "ray displaced triangles";
type Pipeline = Compiled<wgpu::ComputePipeline>;

#[derive(Default)]
pub(crate) struct RayProducers {
    bakes: HashMap<RayEmissionId, Pipeline>,
    shaders: HashMap<ShaderId, Pipeline>,
    instances: HashMap<InstanceId, Bindings>,
    leaves: Pipeline,
}

struct Bindings {
    job: wgpu::Buffer,
    params: wgpu::Buffer,
    source: wgpu::Buffer,
    tree: wgpu::Buffer,
    vertex: wgpu::BindGroup,
    leaves: Option<wgpu::BindGroup>,
}

// shader/displacement.wgsl's SglRayJob.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    model: [[f32; 4]; 4],
    instance: [f32; 4],
    time: f32,
    phase: f32,
    mesh: u32,
    vertices: u32,
    count: u32,
    triangles: u32,
    table: u32,
    bound: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Clock {
    time: f32,
    phase: f32,
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 2] {
    use crate::shading::layout_tests::mirror;
    [
        mirror!(
            "ray_vertices",
            "SglRayJob",
            Job,
            [
                model, instance, time, phase, mesh, vertices, count, triangles, table, bound
            ]
        ),
        mirror!("ray_bake", "RayEmissionContext", Clock, [time, phase]),
    ]
}

fn program<'a>(
    slot: &'a mut Pipeline,
    compiler: &Compiler,
    label: &'static str,
    source: impl FnOnce() -> String,
) -> Option<&'a wgpu::ComputePipeline> {
    slot.get(compiler, label, || {
        let text = source();
        move |creator| {
            let module = creator
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(text.as_str().into()),
                });
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        }
    })
    .map(|p| &*p)
}

fn group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    resources: [wgpu::BindingResource<'_>; 3],
) -> wgpu::BindGroup {
    let mut binding = 0;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ray producer"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &resources.map(|resource| {
            let entry = wgpu::BindGroupEntry { binding, resource };
            binding += 1;
            entry
        }),
    })
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    timing: Option<&crate::timing::GpuTiming>,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    grid: [u32; 2],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: timing.and_then(|t| t.compute_pass(label)),
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(grid[0], grid[1], 1);
}

fn grid(count: u32) -> [u32; 2] {
    let groups = count.div_ceil(64);
    let width = groups.min(65535);
    [width, groups.div_ceil(width)]
}

impl RayProducers {
    pub fn encode(
        &mut self,
        compiler: &Compiler,
        (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
        scene: &mut Scene,
        time: f64,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let emission = &mut scene.ray_emission;
        self.bakes
            .retain(|id, _| emission.bakes.iter().any(|b| b.id == *id));
        for (bake, target) in emission.baking() {
            let slot = self.bakes.entry(bake.id).or_default();
            let Some(pipeline) = program(slot, compiler, BAKE, || {
                shader::emission_program(&bake.source)
            }) else {
                continue;
            };
            if target.binding.as_ref().is_none_or(|(p, _)| p != pipeline) {
                let bindings = group(
                    device,
                    pipeline,
                    [
                        wgpu::BindingResource::TextureView(&target.output),
                        target.clock.as_entire_binding(),
                        target.params.as_entire_binding(),
                    ],
                );
                target.binding = Some((pipeline.clone(), bindings));
            }
            let (_, bindings) = target.binding.as_ref().unwrap();
            crate::counters::write_buffer(
                queue,
                &target.clock,
                0,
                bytemuck::bytes_of(&Clock {
                    time: time as f32,
                    phase: animation_phase(time),
                }),
            );
            let size = target.output.texture().size();
            dispatch(
                encoder,
                timing,
                BAKE,
                pipeline,
                bindings,
                [size.width.div_ceil(8), size.height.div_ceil(8)],
            );
        }

        let source = scene.rays.source();
        let tree = scene.rays.instance_buffer();
        self.instances.retain(|id, b| {
            scene.instances.get(*id).is_ok_and(|i| {
                i.displaced
                    .as_ref()
                    .is_some_and(|p| p.gpu() && p.resident())
            }) && b.source == *source
                && b.tree == *tree
        });
        self.shaders.retain(|id, _| scene.shaders.get(*id).is_ok());
        for &id in &scene.instances.displaced {
            let instance = scene.instances.get(id).unwrap();
            let Some(p) = instance.displaced().filter(|p| p.gpu()) else {
                continue;
            };
            let model = scene.drawn_model(instance.state.model);
            let material = scene.drawn_material(model.meshes[0].material);
            let shader = material.values.shader.unwrap();
            let mesh = &model.ray_meshes[0];
            let triangles = mesh.index_count / 3;
            let table = if scene
                .acceleration_structures()
                .is_some_and(|a| a.holds(id.index()))
            {
                0
            } else {
                p.leaf_table(triangles)
            };
            let slot = self.shaders.entry(shader.shader).or_default();
            let vertex = program(slot, compiler, VERTICES, || {
                shader::displacement_program(Some(
                    &scene.shaders.get(shader.shader).unwrap().source,
                ))
            });
            let leaves = if table != 0 {
                program(&mut self.leaves, compiler, LEAVES, || {
                    shader::displacement_program(None)
                })
            } else {
                None
            };
            let Some(vertex) = vertex else { continue };
            let params = material.shader_params();
            if self.instances.get(&id).is_some_and(|b| b.params != *params) {
                self.instances.remove(&id);
            }
            let bindings = self.instances.entry(id).or_insert_with(|| {
                let job = uniform(device, std::mem::size_of::<Job>() as u32);
                let vertex = group(
                    device,
                    vertex,
                    [
                        job.as_entire_binding(),
                        source.as_entire_binding(),
                        params.as_entire_binding(),
                    ],
                );
                Bindings {
                    job,
                    vertex,
                    params: params.clone(),
                    source: source.clone(),
                    tree: tree.clone(),
                    leaves: None,
                }
            });
            let job = Job {
                model: instance.state.pose.to_cols_array_2d(),
                instance: instance.shader_data,
                time: time as f32,
                phase: animation_phase(time),
                mesh: model.ray.mesh_word,
                vertices: p.vertices(),
                count: mesh.vertex_count,
                triangles,
                table,
                bound: shader.displacement_bound,
            };
            crate::counters::write_buffer(queue, &bindings.job, 0, bytemuck::bytes_of(&job));
            dispatch(
                encoder,
                timing,
                VERTICES,
                vertex,
                &bindings.vertex,
                grid(job.count),
            );
            if let Some(leaves) = leaves {
                let group = bindings.leaves.get_or_insert_with(|| {
                    group(
                        device,
                        leaves,
                        [
                            bindings.job.as_entire_binding(),
                            source.as_entire_binding(),
                            tree.as_entire_binding(),
                        ],
                    )
                });
                dispatch(encoder, timing, LEAVES, leaves, group, grid(triangles));
            }
        }
    }
}
