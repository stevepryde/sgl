//! Atmosphere pipelines and their per-view GPU storage.
use super::environment::{EnvironmentAtlas, EnvironmentPipelines};
use super::{
    FORMAT, MULTISCATTERING, MULTISCATTERING_ENTRY, MULTISCATTERING_SIZE, SKY_VIEW, SKY_VIEW_ENTRY,
    SKY_VIEW_SIZE, SkyUniform, TRANSMITTANCE, TRANSMITTANCE_ENTRY, TRANSMITTANCE_SIZE,
};
use crate::view::compile::{Creation, Creator};

pub(super) struct Pipelines {
    pub(super) transmittance: wgpu::ComputePipeline,
    pub(super) multiscattering: wgpu::ComputePipeline,
    pub(super) sky_view: wgpu::ComputePipeline,
    /// The passes' layouts, in that order.
    layouts: [wgpu::BindGroupLayout; 3],
    /// Linear and clamped (Bevy's `AtmosphereSampler`).
    pub(super) sampler: wgpu::Sampler,
    /// The environment atlas's capture and filter.
    pub(super) environment: EnvironmentPipelines,
}

impl Pipelines {
    pub(super) fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let uniform = entry(
            0,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size_of::<SkyUniform>() as u64),
            },
        );
        let table = |binding| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let sampler = entry(
            3,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        );
        let output = entry(
            4,
            wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
        );
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        // At most two sampled tables and one storage table a pass.
        let layouts = [
            layout("sky transmittance", &[uniform, output]),
            layout("sky multiscattering", &[uniform, table(1), sampler, output]),
            layout("sky view", &[uniform, table(1), table(2), sampler, output]),
        ];
        let pipeline = |module: &'static crate::shading::Module, entry, layout| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(module.name),
                source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[module]).into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(module.name),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(module.name),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let transmittance = pipeline(&TRANSMITTANCE, TRANSMITTANCE_ENTRY, &layouts[0]);
        let multiscattering = pipeline(&MULTISCATTERING, MULTISCATTERING_ENTRY, &layouts[1]);
        let sky_view = pipeline(&SKY_VIEW, SKY_VIEW_ENTRY, &layouts[2]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky tables"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let environment = EnvironmentPipelines::new(creator);
        transmittance
            .zip(multiscattering)
            .zip(sky_view)
            .zip(environment)
            .map(
                move |(((transmittance, multiscattering), sky_view), environment)| Self {
                    transmittance,
                    multiscattering,
                    sky_view,
                    sampler,
                    layouts,
                    environment,
                },
            )
    }
}

/// The tables, their uniform and the passes' groups.
pub(super) struct Tables {
    pub(super) uniform: wgpu::Buffer,
    /// The tables, which tests read back.
    #[cfg_attr(not(all(test, not(target_arch = "wasm32"))), allow(dead_code))]
    pub(super) transmittance: wgpu::Texture,
    #[cfg_attr(not(all(test, not(target_arch = "wasm32"))), allow(dead_code))]
    pub(super) multiscattering: wgpu::Texture,
    #[cfg_attr(not(all(test, not(target_arch = "wasm32"))), allow(dead_code))]
    pub(super) sky_view: wgpu::Texture,
    pub(super) sky_view_view: wgpu::TextureView,
    /// The transmittance and multiple-scattering tables as the aerial
    /// volume's march samples them.
    pub(super) table_views: [wgpu::TextureView; 2],
    pub(super) groups: [wgpu::BindGroup; 3],
    /// The environment atlas, which the capture fills from the sky view.
    pub(super) environment: EnvironmentAtlas,
}

impl Tables {
    pub(super) fn new(device: &wgpu::Device, pipelines: &Pipelines) -> Self {
        let table = |label, [width, height]: [u32; 2]| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let transmittance = table("sky transmittance table", TRANSMITTANCE_SIZE);
        let multiscattering = table("sky multiscattering table", [MULTISCATTERING_SIZE; 2]);
        let sky_view = table("sky view table", SKY_VIEW_SIZE);
        let uniform = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("sky"),
                size: size_of::<SkyUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let views = [&transmittance, &multiscattering, &sky_view]
            .map(|texture| texture.create_view(&Default::default()));
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let uniform_entry = wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        };
        let sampler = wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::Sampler(&pipelines.sampler),
        };
        let group = |label, layout, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        let [transmittance_view, multiscattering_view, sky_view_view] = views;
        let groups = [
            group(
                "sky transmittance",
                &pipelines.layouts[0],
                &[uniform_entry.clone(), view(4, &transmittance_view)],
            ),
            group(
                "sky multiscattering",
                &pipelines.layouts[1],
                &[
                    uniform_entry.clone(),
                    view(1, &transmittance_view),
                    sampler.clone(),
                    view(4, &multiscattering_view),
                ],
            ),
            group(
                "sky view",
                &pipelines.layouts[2],
                &[
                    uniform_entry,
                    view(1, &transmittance_view),
                    view(2, &multiscattering_view),
                    sampler,
                    view(4, &sky_view_view),
                ],
            ),
        ];
        let environment = EnvironmentAtlas::new(
            device,
            &pipelines.environment,
            (&uniform, &sky_view_view, &pipelines.sampler),
        );
        Self {
            uniform,
            transmittance,
            multiscattering,
            sky_view,
            sky_view_view,
            table_views: [transmittance_view, multiscattering_view],
            groups,
            environment,
        }
    }
}
