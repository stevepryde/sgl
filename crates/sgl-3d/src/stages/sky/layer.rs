//! One active layer per view. Its module and resources follow identity,
//! while edits to its uniforms invalidate only the environment capture.
use super::environment::{CAPTURE_ENTRY, SKY_ENVIRONMENT};
use crate::scene::sky_layers::{Key, Module};
use crate::shading::sky_layer::{self, SkyLayerFrame};
use crate::view::compile::{Compiled, Compiler, SharedModule};
use crate::view::sky_layer::LayerBindings;

pub(super) struct Layer {
    id: crate::SkyLayerId,
    pub bindings: LayerBindings,
    frame: wgpu::Buffer,
    params: wgpu::Buffer,
    uploaded: Option<(SkyLayerFrame, crate::SkyLayer)>,
    pub capture: Compiled<wgpu::ComputePipeline>,
}

impl Layer {
    fn new(device: &wgpu::Device, key: Key, module: &Module) -> Self {
        let uniform = |binding, size| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let label = Some("sky layer");
        let frame_size = size_of::<SkyLayerFrame>() as u64;
        let params_size = crate::shader::SKY_LAYER_PARAMS_MAX_BYTES as u64;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[uniform(0, frame_size), uniform(1, params_size)],
        });
        let buffer = |size| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label,
                    size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        let frame = buffer(frame_size);
        let params = buffer(params_size);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let source = module.source.clone();
        let backdrop = SharedModule::new("sky layer backdrop", move || {
            sky_layer::program(&sky_layer::BACKDROP, &source)
        });
        Self {
            id: key.layer.id,
            bindings: LayerBindings {
                layout,
                group,
                backdrop,
            },
            frame,
            params,
            uploaded: None,
            capture: Compiled::default(),
        }
    }

    pub fn select(
        slot: &mut Option<Box<Self>>,
        device: &wgpu::Device,
        active: Option<(Key, &Module)>,
    ) {
        let Some((key, module)) = active else {
            *slot = None;
            return;
        };
        if slot.as_ref().is_none_or(|l| l.id != key.layer.id) {
            *slot = Some(Box::new(Self::new(device, key, module)));
        }
    }

    pub fn prepare_capture(
        &mut self,
        compiler: &Compiler,
        capture_layout: &wgpu::BindGroupLayout,
        module: &Module,
    ) -> bool {
        self.capture
            .get(compiler, "sky layer capture", || {
                let group0 = capture_layout.clone();
                let group1 = self.bindings.layout.clone();
                let source = module.source.clone();
                move |creator| {
                    let device = creator.device();
                    let label = Some("sky layer capture");
                    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label,
                        source: wgpu::ShaderSource::Wgsl(
                            sky_layer::program(&SKY_ENVIRONMENT, &source).into(),
                        ),
                    });
                    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label,
                        bind_group_layouts: &[Some(&group0), Some(&group1)],
                        immediate_size: 0,
                    });
                    creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label,
                        layout: Some(&layout),
                        module: &shader,
                        entry_point: Some(CAPTURE_ENTRY),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                }
            })
            .is_some()
    }

    pub fn upload(&mut self, queue: &wgpu::Queue, key: Key, sun_dir: [f32; 3]) {
        let seconds = f64::from_bits(key.clock.unwrap_or_default());
        let frame = SkyLayerFrame {
            sun_dir,
            time: seconds as f32,
            phase: crate::shading::material::animation_phase(seconds),
            padding: [0.; 3],
        };
        let previous = self.uploaded.as_ref();
        let bytes = bytemuck::bytes_of(&frame);
        if previous.is_none_or(|(old, _)| bytemuck::bytes_of(old) != bytes) {
            crate::counters::write_buffer(queue, &self.frame, 0, bytes);
        }
        if previous.is_none_or(|(_, old)| old != &key.layer) {
            crate::counters::write_buffer(queue, &self.params, 0, &key.layer.parameters);
        }
        self.uploaded = Some((frame, key.layer));
    }
}
