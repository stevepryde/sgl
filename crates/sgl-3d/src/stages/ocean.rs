//! Primary Prepare and between-frame probe captures. The two dispatches share a storage layout;
//! dispatch order makes the transposed rows visible to the column pass.
use crate::{
    Camera, Scene,
    content::ocean::{BAND_BYTES, HEADER_BYTES, MODES, SIDE},
    counters,
    scene::ocean::Storage,
    settings::OceanQuality,
    view::compile::{Compiled, Compiler, Creation, Creator},
};

const LABEL: &str = "ocean";
pub(crate) const HORIZONTAL: &str = "horizontal";
pub(crate) const VERTICAL: &str = "vertical";

pub(crate) fn program() -> String {
    include_str!("ocean.wgsl")
        .replace("$SURFACE", crate::shading::shader::resources::OCEAN_SURFACE)
        .replace("$SIDE", &SIDE.to_string())
        .replace("$MODES", &MODES.to_string())
        .replace("$LANES", &(SIDE / 2).to_string())
        .replace("$STAGES", &SIDE.ilog2().to_string())
}

struct Programs {
    inputs: wgpu::BindGroupLayout,
    horizontal: wgpu::ComputePipeline,
    vertical: wgpu::ComputePipeline,
}
impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let source = program();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(LABEL),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let inputs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(LABEL),
            entries: &[0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding == 0,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(LABEL),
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
        pipeline(HORIZONTAL)
            .zip(pipeline(VERTICAL))
            .map(move |(horizontal, vertical)| Self {
                inputs,
                horizontal,
                vertical,
            })
    }

    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu: &Storage,
        target: usize,
        bands: usize,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(LABEL),
            timestamp_writes: timing.and_then(|t| t.compute_pass(LABEL)),
        });
        pass.set_bind_group(0, &gpu.groups.as_ref().unwrap().1[target], &[]);
        for pipeline in [&self.horizontal, &self.vertical] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(SIDE as u32, bands as u32, 1);
        }
    }

    fn groups(&self, device: &wgpu::Device, gpu: &mut Storage) {
        if gpu
            .groups
            .as_ref()
            .is_some_and(|(layout, _)| layout == &self.inputs)
        {
            return;
        }
        gpu.groups = Some((
            self.inputs.clone(),
            gpu.surfaces.each_ref().map(|surface| {
                let entries = [&gpu.modes, &gpu.scratch, surface];
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(LABEL),
                    layout: &self.inputs,
                    entries: &std::array::from_fn::<_, 3, _>(|i| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: entries[i].as_entire_binding(),
                    }),
                })
            }),
        ));
    }
}

#[derive(Default)]
pub(crate) struct Synthesis {
    programs: Compiled<Programs>,
}

impl Synthesis {
    pub fn encode(
        &mut self,
        compiler: &Compiler,
        (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
        scene: &mut Scene,
        level: OceanQuality,
        view: (&Camera, [u32; 2]),
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        if scene.oceans.is_empty() {
            return;
        }
        scene.prepare_oceans(device, level, view);
        if compiler.planning() && level != OceanQuality::Off {
            scene.plan_ocean_motion();
        }
        let origin = scene.origin();
        for f in &mut scene.oceans {
            if !compiler.planning() {
                f.upload(queue, origin);
            }
            let Some(next) = f.trial else { continue };
            let Some(programs) = self.programs.get(compiler, LABEL, || Programs::new) else {
                continue;
            };
            if compiler.planning() || f.committed == f.trial {
                continue;
            }
            let target = f.target() - 1;
            let gpu = f.gpu.as_mut().unwrap();
            if f.committed
                .is_some_and(|s| s.sea == next.sea && s.bands == next.bands)
            {
                // Only the primary footprint changed. Keep its previous
                // value for motion without resynthesising a paused sea.
                encoder.copy_buffer_to_buffer(
                    &gpu.surfaces[f.current - 1],
                    HEADER_BYTES as u64,
                    &gpu.surfaces[target],
                    HEADER_BYTES as u64,
                    (next.bands * BAND_BYTES) as u64,
                );
                continue;
            }
            programs.groups(device, gpu);
            counters::write_buffer(
                queue,
                &gpu.modes,
                0,
                bytemuck::cast_slice(f.spectrum.at(next.sea, next.bands)),
            );
            programs.dispatch(encoder, gpu, target, next.bands, timing);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
