//! The diffuse axes of a prepared environment, in the procedural sky's order.
use crate::{
    shading::{self, Module},
    view::{
        compile::{Creation, Creator},
        frame::FrameContext,
    },
};
pub(crate) static MAP: Module = Module {
    name: "map diffuse axes",
    source: sgl_post_fx::embed_wgsl!("map.wgsl"),
    deps: &[&shading::BIND_LIT, &shading::ENVIRONMENT],
};
pub(super) struct Projection {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    pub axes: wgpu::Buffer,
}
impl Projection {
    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let label = Some("map diffuse axes");
        let axes = device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: 96,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let output = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &output,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: axes.as_entire_binding(),
            }],
        });
        let lit = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &shading::bind::lit_entries(),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&lit), Some(&output)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&MAP]).into()),
        });
        creator
            .compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("map_axes"),
                compilation_options: Default::default(),
                cache: None,
            })
            .map(move |pipeline| Self {
                pipeline,
                group,
                axes,
            })
    }
    pub fn encode(&self, ctx: &mut FrameContext<'_>) {
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("map diffuse axes"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        pass.set_bind_group(1, &self.group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}
