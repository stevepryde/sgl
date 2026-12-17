//! Linear HDR variant of the scene mip build (SGL f6322715). Keep level
//! parameters and bindings across in-place writes. Unlike authored maps,
//! the producer can be earlier in the caller's own command encoder.
use super::{Compiler, Creation, Creator};
use crate::{Scene, shading};

pub(crate) const REFRESH_ENTRY: &str = "refresh";
pub(crate) static REFRESH: shading::Module = shading::Module {
    name: "ray_emission",
    source: sgl_post_fx::embed_wgsl!("emission.wgsl"),
    deps: &[&super::FOOTPRINT],
};

pub(super) struct Program {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

const LABEL: &str = "ray emission mips";

impl Program {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            ty,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(LABEL),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                ),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(LABEL),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&REFRESH]).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(LABEL),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        creator
            .compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(LABEL),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(REFRESH_ENTRY),
                compilation_options: Default::default(),
                cache: None,
            })
            .map(move |pipeline| Self { layout, pipeline })
    }

    fn params(
        scratch: &mut Vec<u32>,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        first: u32,
        stride: u32,
    ) -> wgpu::Buffer {
        let size = view.texture().size();
        scratch.clear();
        scratch.resize(
            (size.max_mips(wgpu::TextureDimension::D2) * stride / 4) as usize,
            0,
        );
        let (mut src, mut dst) = (0, first);
        let (mut w, mut h) = (size.width, size.height);
        for row in scratch.chunks_mut(stride as usize / 4) {
            row[..4].copy_from_slice(&[src, dst, w, h]);
            if src != 0 {
                w = (w / 2).max(1);
                h = (h / 2).max(1);
            }
            src = dst;
            dst += 2 * w * h;
        }
        crate::counters::buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some(LABEL),
                usage: wgpu::BufferUsages::UNIFORM,
                contents: bytemuck::cast_slice(scratch),
            },
        )
    }

    fn group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        buffer: &wgpu::Buffer,
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(LABEL),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: params,
                        offset: 0,
                        size: wgpu::BufferSize::new(16),
                    }),
                },
            ],
        })
    }
}

impl super::MipChains {
    pub(crate) fn refresh_emission(
        &mut self,
        compiler: &Compiler,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene: &mut Scene,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let Some(program) = self.emission.get(compiler, LABEL, || Program::new) else {
            return;
        };
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(LABEL),
            timestamp_writes: timing.and_then(|t| t.compute_pass(LABEL)),
        });
        pass.set_pipeline(&program.pipeline);
        for (id, view, buffer, chain) in scene.emission_updates() {
            let first = chain.first;
            let group = chain.group_for(
                id,
                || Program::params(&mut self.emission_params, device, view, first, stride),
                |params| program.group(device, view, buffer, params),
            );
            let size = view.texture().size();
            for level in 0..size.max_mips(wgpu::TextureDimension::D2) {
                pass.set_bind_group(0, group, &[stride * level]);
                pass.dispatch_workgroups(
                    (size.width >> level).max(1).div_ceil(8),
                    (size.height >> level).max(1).div_ceil(8),
                    1,
                );
            }
        }
    }
}

// Five texels cover two equal intervals. The middle texel straddles both,
// the end texels belong to one each. Reuse a cached input after rewriting
// its contents while the other input is selected.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn alternating_odd_rows_preserve_each_half_and_the_full_mean() {
    use crate::{settings::WorldSpaceReflections, test_support};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let a = test_support::emission_field(&device, [5, 1], &mut scene);
    let b = test_support::emission_field(&device, [5, 1], &mut scene);
    let mut mips = super::MipChains::default();
    let compiler = Compiler::new(&device);
    for ((id, texture), column, expected) in [
        (&a, 0, [4., 0., 2.]),
        (&b, 2, [2., 2., 2.]),
        (&a, 4, [0., 4., 2.]),
    ] {
        let mut pixels = [[0u16; 4]; 5];
        pixels[column][0] = test_support::to_half(10.);
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            Default::default(),
            texture.size(),
        );
        scene.shader_resource_written(*id).unwrap();
        scene
            .set_ray_emission(&queue, ids.materials[0], Some(*id))
            .unwrap();
        let attempt = scene.begin_frame(&device, &queue);
        scene.prepare_emission(&device, &queue, true, WorldSpaceReflections::Off);
        let mut encoder = device.create_command_encoder(&Default::default());
        mips.refresh_emission(&compiler, &device, &mut encoder, &mut scene, None);
        queue.submit([encoder.finish()]);
        let first = scene.emission_updates().next().unwrap().3.first as usize;
        scene.finish_frame(attempt);
        let words = test_support::read_words(&device, &queue, scene.rays.source());
        let filtered = [5, 6, 7].map(|i| test_support::half(&words[first + 2 * i].to_le_bytes()));
        assert_eq!(filtered, expected);
    }
}
