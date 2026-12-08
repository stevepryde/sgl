//! The bind group layouts of the fog's passes (`fog.wgsl`'s group 1): the
//! columns' bounds, the injection, the filter and the integration.
use super::FORMAT;

/// What the columns' reaches and bounds store: a slice count, and two
/// packed (`fog.wgsl` `spread_bounds`).
pub(super) const BOUNDS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

pub(super) struct Layouts {
    /// `bound_columns`: the opaque depth into each column's own reach.
    pub reach: wgpu::BindGroupLayout,
    /// `spread_bounds`: the reaches into the frame's bounds.
    pub spread: wgpu::BindGroupLayout,
    pub inject: wgpu::BindGroupLayout,
    pub filter: wgpu::BindGroupLayout,
    pub integrate: wgpu::BindGroupLayout,
}

impl Layouts {
    pub fn new(device: &wgpu::Device) -> Self {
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
                min_binding_size: None,
            },
        );
        let texture = |binding, filterable| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
            )
        };
        let storage = |binding| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
            )
        };
        let read_only_storage = |binding| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let sampler = |binding| {
            entry(
                binding,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            )
        };
        // A map of the columns: their reaches or their bounds.
        let columns = |binding| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let columns_storage = |binding| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: BOUNDS_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        Self {
            reach: layout(
                "volumetric fog column reach",
                &[
                    uniform,
                    entry(
                        14,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                    ),
                    columns_storage(15),
                ],
            ),
            spread: layout(
                "volumetric fog column bounds",
                &[uniform, columns(16), columns_storage(17)],
            ),
            inject: layout(
                "volumetric fog injection",
                &[
                    uniform,
                    texture(1, true),
                    sampler(2),
                    storage(3),
                    read_only_storage(6),
                    read_only_storage(9),
                    columns(12),
                    columns(13),
                ],
            ),
            filter: layout(
                "volumetric fog filter",
                &[uniform, texture(7, false), storage(8), columns(12)],
            ),
            integrate: layout(
                "volumetric fog integration",
                &[
                    uniform,
                    texture(4, false),
                    storage(5),
                    texture(10, true),
                    sampler(11),
                    columns(12),
                ],
            ),
        }
    }
}
