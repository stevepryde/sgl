//! Sprite pipeline layouts and compilation jobs.
use super::*;
use crate::shading::gbuffer::{COLOR as HDR, DEPTH, MOTION};
use crate::view::compile::Creation;
use crate::view::targets::{composition_targets, mask_targets};

pub(super) fn depth_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("soft sprite depth"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    })
}

/// Depth and masked draws share the unordered vertex layout.
pub(super) struct Programs {
    pub(super) depth: wgpu::RenderPipeline,
    pub(super) masked: [wgpu::RenderPipeline; 3],
    pub(super) blended_depth: wgpu::RenderPipeline,
    pub(super) footprint: wgpu::RenderPipeline,
}

/// Ordered colours, compiled separately for each depth binding layout.
pub(super) struct Colors {
    pub(super) blended: [wgpu::RenderPipeline; 2],
    pub(super) additive: [wgpu::RenderPipeline; 2],
}

pub(super) struct Job {
    pub(super) shader: SharedModule,
    pub(super) unlit: wgpu::BindGroupLayout,
    pub(super) velocity: bool,
    pub(super) water: bool,
}

fn color(blend: Option<wgpu::BlendState>) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState {
        format: HDR,
        blend,
        write_mask: wgpu::ColorWrites::ALL,
    })
}

impl Job {
    fn pipeline(
        &self,
        creator: &Creator<'_>,
        layout: &wgpu::PipelineLayout,
        (label, vertex, entry): (&str, &str, &str),
        constants: &[(&str, f64)],
        targets: &[Option<wgpu::ColorTargetState>],
        depth_write: bool,
    ) -> Creation<wgpu::RenderPipeline> {
        let shader = self.shader.get(creator.device());
        let compilation_options = wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        };
        creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: compilation_options.clone(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(entry),
                compilation_options,
                targets,
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(depth_write),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    pub(super) fn programs(&self, creator: &Creator<'_>) -> Creation<Programs> {
        let device = creator.device();
        let batch = crate::shading::sprite::batch_layout(device, self.velocity);
        let vertex = if self.velocity {
            "sprite_velocity_vs"
        } else {
            VS_ENTRY
        };
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("masked sprites"),
            bind_group_layouts: &[Some(&self.unlit), Some(&batch)],
            immediate_size: 0,
        });
        let [reactive, composition] = mask_targets();
        let [kept, marked] = composition_targets();
        let depth = self.pipeline(
            creator,
            &layout,
            ("masked sprite depth and motion", vertex, DEPTH_FS_ENTRY),
            &[],
            &[Some(wgpu::ColorTargetState {
                format: MOTION,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            true,
        );
        let masked = Creation::array([
            self.pipeline(
                creator,
                &layout,
                ("masked sprites", vertex, MASKED_FS_ENTRY),
                &[],
                &[color(None)],
                false,
            ),
            self.pipeline(
                creator,
                &layout,
                (
                    "masked sprites with temporal masks",
                    vertex,
                    MASKED_MASKED_FS_ENTRY,
                ),
                &[],
                &[color(None), reactive.clone(), composition.clone()],
                false,
            ),
            self.pipeline(
                creator,
                &layout,
                (
                    "changed masked sprites with temporal masks",
                    vertex,
                    MASKED_MASKED_FS_ENTRY,
                ),
                &[("sprite_marks", 1.)],
                &[color(None), reactive.clone(), composition.clone()],
                false,
            ),
        ]);
        let blended_depth = self.pipeline(
            creator,
            &layout,
            ("blended sprite depth", vertex, PRESENT_FS_ENTRY),
            &[],
            &[],
            true,
        );
        let footprint = self.pipeline(
            creator,
            &layout,
            ("masked sprites' last footprint", vertex, FOOTPRINT_FS_ENTRY),
            &[],
            &[
                Some(wgpu::ColorTargetState {
                    format: HDR,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                }),
                kept,
                marked,
            ],
            false,
        );
        depth.zip(masked).zip(blended_depth).zip(footprint).map(
            |(((depth, masked), blended_depth), footprint)| Programs {
                depth,
                masked,
                blended_depth,
                footprint,
            },
        )
    }

    pub(super) fn colors(&self, creator: &Creator<'_>, soft: bool) -> Creation<Colors> {
        let device = creator.device();
        let batch = crate::shading::sprite::batch_layout(device, self.velocity);
        let vertex = if self.velocity {
            "sprite_ordered_velocity_vs"
        } else {
            ORDERED_VS_ENTRY
        };
        let order = crate::shading::sprite::order_layout(device);
        let wet = self
            .water
            .then(|| crate::shading::bind::water_frame(device, false));
        let depth = soft.then(|| depth_layout(device));
        let groups = [
            Some(wet.as_ref().unwrap_or(&self.unlit)),
            Some(&batch),
            Some(&order),
            depth.as_ref(),
        ];
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ordered sprites"),
            bind_group_layouts: &groups[..3 + usize::from(soft)],
            immediate_size: 0,
        });
        let [reactive, composition] = mask_targets();
        let premultiplied = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let additive_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        });
        let colors = |blend, [entry, masked]: [&str; 2]| {
            Creation::array([
                self.pipeline(
                    creator,
                    &layout,
                    ("sprite colour", vertex, entry),
                    &[],
                    &[color(blend)],
                    false,
                ),
                self.pipeline(
                    creator,
                    &layout,
                    ("sprite colour with temporal masks", vertex, masked),
                    &[],
                    &[color(blend), reactive.clone(), composition.clone()],
                    false,
                ),
            ])
        };
        let blended = colors(
            premultiplied,
            if soft {
                ["sprite_soft_blended_fs", "sprite_soft_blended_masked_fs"]
            } else {
                [BLENDED_FS_ENTRY, BLENDED_MASKED_FS_ENTRY]
            },
        );
        let additive = colors(
            additive_blend,
            if soft {
                ["sprite_soft_additive_fs", "sprite_soft_additive_masked_fs"]
            } else {
                [ADDITIVE_FS_ENTRY, ADDITIVE_MASKED_FS_ENTRY]
            },
        );
        blended
            .zip(additive)
            .map(|(blended, additive)| Colors { blended, additive })
    }
}
