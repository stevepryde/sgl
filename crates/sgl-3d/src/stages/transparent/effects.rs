//! Caller-authored additive glow (`Glow` vertices in the scene's transient
//! geometry) with metric soft intersections against the opaque depth.
use crate::scene::transient::Transient;
use crate::shading::gbuffer;
use crate::shading::vertex::{GlowVertex, VertexLayout, vertex_layout};
use crate::view::compile::{Creation, Creator};
use crate::view::targets::mask_targets;

/// Additive glow, under the unlit group 0.
pub(crate) static GLOW: crate::shading::Module = crate::shading::Module {
    name: "glow",
    source: sgl_post_fx::embed_wgsl!("glow.wgsl"),
    deps: &[
        &crate::shading::BIND_UNLIT,
        &crate::shading::FRAME_FOG,
        &crate::shading::TEMPORAL_MASKS,
        &crate::shading::VIEW_DEPTH,
    ],
};
/// The entry points the glow's pipelines are created with.
pub(crate) const GLOW_VS_ENTRY: &str = "glow_vs";
pub(crate) const GLOW_SOFT_FS_ENTRY: &str = "glow_soft_fs";
pub(crate) const GLOW_SOFT_MASKED_FS_ENTRY: &str = "glow_soft_masked_fs";
pub(crate) const GLOW_DEPTH_FS_ENTRY: &str = "glow_depth_fs";
/// The glow's vertex buffer, read by `glow_vs`.
pub(crate) const GLOW_LAYOUT: VertexLayout = vertex_layout!(
    GlowVertex,
    [
        position,
        color,
        kind,
        soft_distance,
        uv,
        taper,
        ripple_frequency,
        ripple_amplitude,
        other,
        offset,
    ]
);

pub(crate) struct Effects {
    soft_glow: wgpu::RenderPipeline,
    /// `soft_glow` also writing the temporal masks (`mask_targets`).
    soft_glow_masked: wgpu::RenderPipeline,
    /// Depth-only pass for displaced planar reflectors' pictures.
    depth: wgpu::RenderPipeline,
    depth_layout: wgpu::BindGroupLayout,
}

impl Effects {
    pub fn new(creator: &Creator<'_>, unlit: &wgpu::BindGroupLayout) -> Creation<Self> {
        Self::pipelines(creator, unlit, None, false)
    }

    pub(super) fn pipelines(
        creator: &Creator<'_>,
        unlit: &wgpu::BindGroupLayout,
        particles: Option<&wgpu::BindGroupLayout>,
        water: bool,
    ) -> Creation<Self> {
        let root = if particles.is_some() {
            &super::particles::DRAW
        } else {
            &GLOW
        };
        let device = creator.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("additive glow"),
            source: wgpu::ShaderSource::Wgsl(
                crate::shading::compose_transparent(&[root], water).into(),
            ),
        });
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soft effect depth"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layouts = [Some(unlit), Some(&depth_layout), particles];
        let soft_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soft additive geometry"),
            bind_group_layouts: &layouts[..2 + usize::from(particles.is_some())],
            immediate_size: 0,
        });
        let buffers = [Some(GLOW_LAYOUT.buffer)];
        let glow_targets = [Some(wgpu::ColorTargetState {
            format: gbuffer::COLOR,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let [reactive, composition] = mask_targets();
        let masked_targets = [glow_targets[0].clone(), reactive, composition];
        let make = |masked: bool| {
            creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("additive transient geometry"),
                layout: Some(&soft_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(if particles.is_some() {
                        "particle_vs"
                    } else {
                        GLOW_VS_ENTRY
                    }),
                    compilation_options: Default::default(),
                    buffers: if particles.is_some() { &[] } else { &buffers },
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if masked {
                        GLOW_SOFT_MASKED_FS_ENTRY
                    } else {
                        GLOW_SOFT_FS_ENTRY
                    }),
                    compilation_options: Default::default(),
                    targets: if masked {
                        &masked_targets
                    } else {
                        &glow_targets
                    },
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: gbuffer::DEPTH,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let depth_layouts = [Some(unlit), None, particles];
        let depth_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("additive geometry depth"),
                bind_group_layouts: &depth_layouts[..if particles.is_some() { 3 } else { 1 }],
                immediate_size: 0,
            });
        let depth = creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("additive transient geometry depth"),
            layout: Some(&depth_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if particles.is_some() {
                    "particle_vs"
                } else {
                    GLOW_VS_ENTRY
                }),
                compilation_options: Default::default(),
                buffers: if particles.is_some() { &[] } else { &buffers },
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(GLOW_DEPTH_FS_ENTRY),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: gbuffer::DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let soft_glow = make(false);
        let soft_glow_masked = make(true);
        soft_glow.zip(soft_glow_masked).zip(depth).map(
            move |((soft_glow, soft_glow_masked), depth)| Self {
                soft_glow,
                soft_glow_masked,
                depth,
                depth_layout,
            },
        )
    }

    /// The opaque depth soft intersections read and the frame's
    /// `exposure` multiplier the reactive mask is computed at, as group 1.
    /// Recreate it when the depth target is.
    pub fn depth_group(
        &self,
        device: &wgpu::Device,
        depth: &wgpu::TextureView,
        exposure: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soft effect primary depth"),
            layout: &self.depth_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(exposure),
                },
            ],
        })
    }

    /// Draws the glow with soft intersections, into a pass whose colour
    /// attachment is followed by the temporal masks when `masked`. The
    /// sampled depth attachment must be read-only (`depth_ops: None`).
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        unlit: &wgpu::BindGroup,
        depth: &wgpu::BindGroup,
        transient: &Transient,
        masked: bool,
    ) {
        // Nothing to draw; WebGPU warns of an empty draw.
        if transient.glow_count == 0 {
            return;
        }
        self.bind(pass, unlit, depth, masked);
        pass.set_vertex_buffer(0, transient.glow.slice(..));
        pass.draw(0..transient.glow_count, 0..1);
    }

    pub fn draw_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        unlit: &wgpu::BindGroup,
        transient: &Transient,
    ) {
        if transient.glow_count == 0 {
            return;
        }
        self.bind_depth(pass, unlit);
        pass.set_vertex_buffer(0, transient.glow.slice(..));
        pass.draw(0..transient.glow_count, 0..1);
    }

    pub(super) fn bind_depth(&self, pass: &mut wgpu::RenderPass<'_>, unlit: &wgpu::BindGroup) {
        pass.set_pipeline(&self.depth);
        pass.set_bind_group(0, unlit, &[]);
    }

    pub(super) fn bind(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        unlit: &wgpu::BindGroup,
        depth: &wgpu::BindGroup,
        masked: bool,
    ) {
        pass.set_pipeline(if masked {
            &self.soft_glow_masked
        } else {
            &self.soft_glow
        });
        pass.set_bind_group(0, unlit, &[]);
        pass.set_bind_group(1, depth, &[]);
    }
}
