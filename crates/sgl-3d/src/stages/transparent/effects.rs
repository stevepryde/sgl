//! Glow and particle pipelines with metric soft intersections against opaque depth.
use super::particles::ParticleProgram;
use crate::shading::gbuffer;
use crate::shading::vertex::{GlowVertex, VertexLayout, vertex_layout};
use crate::view::compile::{Creation, Creator};
use crate::view::targets::mask_targets;

#[cfg(test)]
pub(crate) use crate::shading::glow::GLOW;
pub(super) use crate::shading::glow::SOFT_FADE;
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
    color: wgpu::RenderPipeline,
    /// `color` also writing the temporal masks (`mask_targets`).
    color_masked: wgpu::RenderPipeline,
    /// Depth-only pass for displaced planar reflectors' pictures (dry variants only).
    depth: Option<wgpu::RenderPipeline>,
    depth_layout: wgpu::BindGroupLayout,
}

impl Effects {
    pub(super) fn pipelines(
        creator: &Creator<'_>,
        unlit: &wgpu::BindGroupLayout,
        particle: &ParticleProgram,
        water: bool,
    ) -> Creation<Self> {
        let depth_layout = depth_layout(creator.device());
        let make = |form| {
            pipeline(
                creator,
                unlit,
                &depth_layout,
                Program {
                    shader: particle.shader.get(creator.device()),
                    particle: Some(particle.look),
                    blended: particle.look.blend == crate::ParticleBlend::Blended,
                    params: Some(&particle.draw),
                    resources: None,
                },
                form,
            )
        };
        let pair = make(Form::Color(false)).zip(make(Form::Color(true)));
        if water {
            return pair.map(move |(color, color_masked)| Self {
                color,
                color_masked,
                depth: None,
                depth_layout,
            });
        }
        pair.zip(make(Form::Depth))
            .map(move |((color, color_masked), depth)| Self {
                color,
                color_masked,
                depth: Some(depth),
                depth_layout,
            })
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
        depth_group(device, &self.depth_layout, depth, exposure)
    }
    pub(super) fn bind_depth(&self, pass: &mut wgpu::RenderPass<'_>, unlit: &wgpu::BindGroup) {
        let Some(depth) = &self.depth else {
            return;
        };
        pass.set_pipeline(depth);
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
            &self.color_masked
        } else {
            &self.color
        });
        pass.set_bind_group(0, unlit, &[]);
        pass.set_bind_group(1, depth, &[]);
    }
}

pub(super) fn depth_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    depth: &wgpu::TextureView,
    exposure: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("soft effect primary depth"),
        layout,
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

pub(super) fn depth_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("soft effect depth"),
        entries: &crate::shading::glow::depth_entries(),
    })
}
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum Form {
    Color(bool),
    Depth,
}
pub(super) struct Program<'a> {
    pub shader: &'a wgpu::ShaderModule,
    pub particle: Option<super::particles::Look>,
    pub params: Option<&'a wgpu::BindGroupLayout>,
    pub resources: Option<&'a wgpu::BindGroupLayout>,
    pub blended: bool,
}
pub(super) fn pipeline(
    creator: &Creator<'_>,
    unlit: &wgpu::BindGroupLayout,
    depth_layout: &wgpu::BindGroupLayout,
    program: Program<'_>,
    form: Form,
) -> Creation<wgpu::RenderPipeline> {
    let look = program.particle;
    let shader = program.shader;
    let blended = program.blended;
    let vertex = match look {
        None => GLOW_VS_ENTRY,
        Some(l) if l.extended && l.textured => "particle_image_vs",
        Some(l) if l.extended => "particle_orb_vs",
        Some(_) => "particle_vs",
    };
    let [plain, masked_entry, depth_entry] = match look {
        None => [
            GLOW_SOFT_FS_ENTRY,
            GLOW_SOFT_MASKED_FS_ENTRY,
            GLOW_DEPTH_FS_ENTRY,
        ],
        Some(l) if l.textured => ["image_fs", "image_masked_fs", "image_depth_fs"],
        Some(_) => ["orb_fs", "orb_masked_fs", "orb_depth_fs"],
    };

    let depth = form == Form::Depth;
    let masked = form == Form::Color(true);
    let layouts = [
        Some(unlit),
        (!depth).then_some(depth_layout),
        program.params,
        program.resources,
    ];
    let count = if program.resources.is_some() {
        4
    } else if program.params.is_some() {
        3
    } else if depth {
        1
    } else {
        2
    };
    let layout = creator
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soft effects"),
            bind_group_layouts: &layouts[..count],
            immediate_size: 0,
        });
    let buffers = [Some(GLOW_LAYOUT.buffer)];
    let color_targets = [Some(wgpu::ColorTargetState {
        format: gbuffer::COLOR,
        blend: Some(if blended {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }
        }),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let [reactive, composition] = mask_targets();
    let masked_targets = [color_targets[0].clone(), reactive, composition];

    let constants = [(
        if look.is_some() {
            "particle_blended"
        } else {
            "glow_blended"
        },
        f64::from(blended),
    )];
    creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("soft effects"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: if look.is_some() { &[] } else { &buffers },
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(if depth {
                depth_entry
            } else if masked {
                masked_entry
            } else {
                plain
            }),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: if !depth { &constants } else { &[] },
                ..Default::default()
            },
            targets: if depth {
                &[]
            } else if masked {
                &masked_targets
            } else {
                &color_targets
            },
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: gbuffer::DEPTH,
            depth_write_enabled: Some(depth),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}
