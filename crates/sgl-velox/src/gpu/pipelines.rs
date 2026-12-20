// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pass layouts are explicit. Bindings stay compatible when a style does not
//! read every available texture or an optimizer removes an unused light path.

use crate::{Error, Instance, Scene, Settings, Vertex, shader};
use wgpu::{
    BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, BufferBindingType, ColorTargetState, ColorWrites,
    CompareFunction, DepthBiasState, DepthStencilState, Device, FragmentState, MultisampleState,
    PipelineCompilationOptions, PipelineLayoutDescriptor, RenderPipeline, RenderPipelineDescriptor,
    SamplerBindingType, ShaderModule, ShaderModuleDescriptor, ShaderStages, TextureFormat,
    TextureSampleType, TextureViewDimension, VertexBufferLayout, VertexState, VertexStepMode,
    vertex_attr_array,
};

use super::{DEPTH, HDR};

pub(crate) struct View {
    pub sky: RenderPipeline,
    pub opaque: RenderPipeline,
    pub blended: RenderPipeline,
}

pub(crate) struct Water {
    pub mirror: View,
    pub ocean: RenderPipeline,
}

pub(crate) struct Programs {
    pub material: BindGroupLayout,
    pub shadow: RenderPipeline,
    pub irradiance: RenderPipeline,
    pub main: View,
    pub water: Option<Water>,
    pub sprites: RenderPipeline,
    pub ao: RenderPipeline,
    pub compose: RenderPipeline,
    pub meter: RenderPipeline,
    pub reduce: RenderPipeline,
    pub upsample: RenderPipeline,
    pub display: RenderPipeline,
}

const ALPHA: BlendState = BlendState {
    color: BlendState::ALPHA_BLENDING.color,
    // The resolved scene's alpha stores linear depth for refraction and AO.
    alpha: BlendComponent {
        src_factor: BlendFactor::Zero,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    },
};
const ADD: BlendComponent = BlendComponent {
    src_factor: BlendFactor::One,
    dst_factor: BlendFactor::One,
    operation: BlendOperation::Add,
};

fn uniform() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn texture(binding: u32) -> BindingType {
    BindingType::Texture {
        sample_type: if binding == 2 {
            TextureSampleType::Depth
        } else {
            TextureSampleType::Float { filterable: true }
        },
        view_dimension: if matches!(binding, 2 | 10) {
            TextureViewDimension::D2Array
        } else {
            TextureViewDimension::D2
        },
        multisampled: false,
    }
}

fn entry(binding: u32, ty: BindingType) -> BindGroupLayoutEntry {
    let visibility = match binding {
        0 => ShaderStages::VERTEX_FRAGMENT,
        12 => ShaderStages::VERTEX,
        _ => ShaderStages::FRAGMENT,
    };
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn pass_layout(device: &Device, bindings: &[u32]) -> BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .map(|&binding| {
            let ty = match binding {
                0 => uniform(),
                1 | 16 => BindingType::Sampler(SamplerBindingType::Filtering),
                3 => BindingType::Sampler(SamplerBindingType::Comparison),
                4 | 11 | 12 => BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                _ => texture(binding),
            };
            entry(binding, ty)
        })
        .collect();
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Velox pass"),
        entries: &entries,
    })
}

struct Compiler<'a> {
    device: &'a Device,
    module: ShaderModule,
    material: &'a BindGroupLayout,
}

impl Compiler<'_> {
    fn view(&self, reflected: bool) -> View {
        let (samples, fs, bindings): (_, _, &[u32]) = if reflected {
            (1, "reflected", &[0, 1, 2, 3, 4, 5])
        } else {
            (4, "forward", &[0, 1, 2, 3, 4, 5, 6, 7])
        };
        View {
            sky: self.pipeline("screen", "sky", samples, HDR, true, None, &[0]),
            opaque: self.pipeline("vs", fs, samples, HDR, true, None, bindings),
            blended: self.pipeline("vs", fs, samples, HDR, true, Some(ALPHA), bindings),
        }
    }

    #[allow(clippy::too_many_arguments)] // One row per pass in Programs::new.
    fn pipeline(
        &self,
        vs: &str,
        fs: &str,
        samples: u32,
        format: TextureFormat,
        depth: bool,
        blend: Option<BlendState>,
        bindings: &[u32],
    ) -> RenderPipeline {
        let shadow = vs == "caster";
        let meshes = shadow || vs == "vs";
        let vertex = [
            Some(VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: VertexStepMode::Vertex,
                attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4,4=>Unorm16x4],
            }),
            Some(VertexBufferLayout {
                array_stride: size_of::<Instance>() as u64,
                step_mode: VertexStepMode::Instance,
                attributes: &vertex_attr_array![5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4],
            }),
        ];
        let group = pass_layout(self.device, bindings);
        let groups = [Some(&group), Some(self.material)];
        let layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some(fs),
                bind_group_layouts: &groups[..if meshes { 2 } else { 1 }],
                immediate_size: 0,
            });
        self.device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&layout),
                vertex: VertexState {
                    module: &self.module,
                    entry_point: Some(vs),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: if meshes { &vertex } else { &[] },
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth.then_some(DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(blend.is_none() && fs != "sky"),
                    depth_compare: Some(CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: if shadow {
                        DepthBiasState {
                            constant: 1,
                            slope_scale: 1.2,
                            clamp: 0.,
                        }
                    } else {
                        DepthBiasState::default()
                    },
                }),
                multisample: MultisampleState {
                    count: samples,
                    ..MultisampleState::default()
                },
                fragment: Some(FragmentState {
                    module: &self.module,
                    entry_point: Some(fs),
                    compilation_options: PipelineCompilationOptions {
                        constants: if vs == "vs" && blend.is_some() {
                            &[("alpha_blend", 1.)]
                        } else {
                            &[]
                        },
                        ..PipelineCompilationOptions::default()
                    },
                    targets: &[Some(ColorTargetState {
                        format,
                        blend,
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }
}

impl Programs {
    pub fn new(device: &Device, settings: Settings, scene: &Scene<'_>) -> Result<Self, Error> {
        let wgsl = shader::source(scene, settings)?;
        let material = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Velox material"),
            entries: &[
                entry(0, uniform()),
                entry(1, texture(1)),
                entry(2, BindingType::Sampler(SamplerBindingType::Filtering)),
                entry(3, texture(3)),
                entry(4, texture(4)),
            ],
        });
        let c = Compiler {
            device,
            material: &material,
            module: device.create_shader_module(ShaderModuleDescriptor {
                label: Some("Velox"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            }),
        };
        let screen =
            |name, bindings: &[u32]| c.pipeline("screen", name, 1, HDR, false, None, bindings);
        Ok(Self {
            shadow: c.pipeline(
                "caster",
                "shadow",
                1,
                TextureFormat::Rgba8Unorm,
                true,
                None,
                &[0],
            ),
            irradiance: screen("irradiance", &[0, 2, 10, 11]),
            main: c.view(false),
            water: scene.water.as_ref().map(|_| Water {
                mirror: c.view(true),
                ocean: c.pipeline("ocean", "water", 4, HDR, true, None, &[0, 1, 2, 3, 6, 8, 9]),
            }),
            sprites: c.pipeline("billboard", "particle", 4, HDR, true, Some(ALPHA), &[0, 12]),
            ao: screen("gtao", &[0, 8]),
            compose: screen("compose", &[0, 1, 8, 13]),
            meter: screen("meter", &[14, 16]),
            reduce: screen("reduce_meter", &[14, 16]),
            upsample: c.pipeline(
                "screen",
                "upsample",
                1,
                HDR,
                false,
                Some(BlendState {
                    color: ADD,
                    alpha: ADD,
                }),
                &[14, 16],
            ),
            display: c.pipeline(
                "screen",
                "display",
                1,
                settings.format,
                false,
                None,
                &[14, 15, 16],
            ),
            material,
        })
    }
}
