//! One dispatch to distribute energy and one to resolve the filtered volume.
use super::{PROJECT, Params};
use crate::{
    counters,
    scene::caustics::{Allocation, Surface},
    shading,
    view::compile::{Creation, Creator},
};
use wgpu::{
    BindingResource as Resource, BindingType, BufferBindingType, BufferUsages, TextureFormat,
};

pub(crate) mod bindings {
    pub const POOL: u32 = 0;
    pub const FLUX: u32 = 1;
    pub const FOCUSED: u32 = 2;
    pub const CELLS: u32 = 3;
    pub const AUTHORED: u32 = 4;
}

pub(super) struct Programs {
    layout: wgpu::BindGroupLayout,
    project: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
}

const FORMAT: TextureFormat = TextureFormat::Rgba16Float;

pub(crate) fn entries(texture: bool) -> [wgpu::BindGroupLayoutEntry; 4] {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buffer = |ty| BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let field = if texture {
        entry(
            bindings::AUTHORED,
            BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        )
    } else {
        entry(
            bindings::CELLS,
            buffer(BufferBindingType::Storage { read_only: true }),
        )
    };
    [
        entry(bindings::POOL, buffer(BufferBindingType::Uniform)),
        entry(
            bindings::FLUX,
            buffer(BufferBindingType::Storage { read_only: false }),
        ),
        entry(
            bindings::FOCUSED,
            BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: FORMAT,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
        ),
        field,
    ]
}

impl Programs {
    pub(super) fn new(creator: &Creator<'_>, texture: bool) -> Creation<Self> {
        let device = creator.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(PROJECT.name),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&PROJECT]).into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(PROJECT.name),
            entries: &entries(texture),
        });
        let program = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(PROJECT.name),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry_point| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(PROJECT.name),
                layout: Some(&program),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        make(if texture {
            "authored_field"
        } else {
            "simulate"
        })
        .zip(make("resolve"))
        .map(move |(project, resolve)| Self {
            layout,
            project,
            resolve,
        })
    }

    pub(super) fn generate(
        &self,
        ctx: &mut crate::view::frame::FrameContext<'_>,
        a: &mut Allocation,
        field: Surface<'_>,
        params: &Params,
    ) {
        let group = if let Some(index) = a.inputs.iter().position(|(id, _)| *id == field.id) {
            &a.inputs[index].1
        } else {
            let binding = if matches!(field.binding, Resource::TextureView(_)) {
                bindings::AUTHORED
            } else {
                bindings::CELLS
            };
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.layout,
                label: Some(PROJECT.name),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: bindings::POOL,
                        resource: a.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: bindings::FLUX,
                        resource: a.bins.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: bindings::FOCUSED,
                        resource: Resource::TextureView(&a.volume),
                    },
                    wgpu::BindGroupEntry {
                        binding,
                        resource: field.binding,
                    },
                ],
            });
            a.inputs.push((field.id, group));
            &a.inputs.last().unwrap().1
        };
        ctx.encoder.clear_buffer(&a.bins, 0, None);
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PROJECT.name),
                timestamp_writes: ctx.timing.and_then(|t| t.compute_pass(PROJECT.name)),
            });
        pass.set_bind_group(0, group, &[]);
        let groups = params.side / 8;
        pass.set_pipeline(&self.project);
        pass.dispatch_workgroups(groups * 2, groups * 2, params.layers);
        pass.set_pipeline(&self.resolve);
        pass.dispatch_workgroups(groups, groups, params.layers);
    }
}

pub(super) fn allocate(device: &wgpu::Device, side: u32, layers: u32) -> Allocation {
    let make = |size, usage| {
        counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some(PROJECT.name),
                size,
                usage: usage | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )
    };
    let volume = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(PROJECT.name),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    Allocation {
        bins: make(u64::from(side * side * layers) * 12, BufferUsages::STORAGE),
        uniform: make(size_of::<Params>() as u64, BufferUsages::UNIFORM),
        volume,
        inputs: Vec::new(),
        lighting: None,
        attempt: 0,
        pending: false,
        valid: false,
    }
}
