//! The backdrop behind opaque geometry, under the unlit group 0: the frame
//! environment's panorama, one colour, or the procedural sky (the sky
//! stage's sky-view table, bound where a panorama is, and the lights'
//! discs). It is drawn last in the pass that draws the surfaces, where they
//! left the cleared far depth (0, reversed-Z), tested `Equal` without
//! writing it, as Bevy 9d12036 draws its skybox last in its main opaque
//! pass (`crates/bevy_core_pipeline/src/core_3d/main_opaque_pass_3d_node.rs`
//! 99-108) over the reversed-Z far value, its depth unwritten
//! (`skybox/mod.rs` 159-160): no pass of its own, and no pixel a surface
//! covers shaded, nor its targets stored and loaded again between two
//! passes. It is timed with that pass.
use crate::shading::programs::CameraShadows;
use crate::shading::{self, gbuffer};
use crate::view::compile::{Compiled, Compiler, Creation, Creator, SharedModule};
use crate::view::pipelines::{GeometryPass, targets};

pub(crate) static BACKDROP: shading::Module = shading::Module {
    name: "backdrop",
    source: sgl_post_fx::embed_wgsl!("backdrop.wgsl"),
    deps: &[
        &shading::BIND_UNLIT,
        &shading::ENVIRONMENT,
        &shading::FULLSCREEN,
        &shading::GBUFFER,
        &shading::SCENE_COLOR,
        &shading::sky::SKY,
    ],
};
/// The entry points the backdrop's pipelines are created with: the vertex,
/// and the fragment of each pass it is drawn in (`BackdropPass`).
pub(crate) const BACKDROP_VS_ENTRY: &str = "backdrop_vs";
pub(crate) const BACKDROP_FS_ENTRY: &str = "backdrop_fs";
pub(crate) const BACKDROP_LIGHTING_FS_ENTRY: &str = "backdrop_lighting_fs";
pub(crate) const BACKDROP_FUSED_FS_ENTRY: &str = "backdrop_fused_fs";

/// The passes the backdrop is drawn in, whose colour targets its pipeline
/// takes: a probe capture face's (`GeometryPass::Forward`), the two-pass
/// form's lighting pass and the fused pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BackdropPass {
    Capture,
    Lighting { source_id: bool },
    Fused(gbuffer::GBufferTargets),
}

impl BackdropPass {
    /// 1 capture + 2 lighting (`source_id`) + 8 fused (`GBufferTargets`).
    const COUNT: usize = 11;

    fn slot(self) -> usize {
        match self {
            Self::Capture => 0,
            Self::Lighting { source_id } => 1 + usize::from(source_id),
            Self::Fused(t) => {
                3 + ((usize::from(t.coated) << 2)
                    | (usize::from(t.anisotropy) << 1)
                    | usize::from(t.source_id))
            }
        }
    }

    /// The geometry pass whose targets it draws into, and the locations of
    /// lit colour and motion among them.
    fn targets(self) -> (GeometryPass, [usize; 2], &'static str) {
        let (shadows, deferred_gi) = (CameraShadows::Maps, false);
        match self {
            Self::Capture => (GeometryPass::Forward, [0, 1], BACKDROP_FS_ENTRY),
            Self::Lighting { source_id } => (
                GeometryPass::Lighting {
                    shadows,
                    deferred_gi,
                    source_id,
                },
                [0, 2],
                BACKDROP_LIGHTING_FS_ENTRY,
            ),
            Self::Fused(targets) => (
                GeometryPass::Fused {
                    shadows,
                    deferred_gi,
                    targets,
                },
                [4, 2],
                BACKDROP_FUSED_FS_ENTRY,
            ),
        }
    }
}

pub(crate) struct BackdropDraw {
    /// Shared backdrop shader module across all target-layout variants.
    module: SharedModule,
    /// By `BackdropPass::slot`.
    pipelines: [Compiled<wgpu::RenderPipeline>; BackdropPass::COUNT],
    /// The unlit group 0's layout, which the pipelines are created over.
    unlit: wgpu::BindGroupLayout,
}

impl BackdropDraw {
    pub fn new(unlit: &wgpu::BindGroupLayout) -> Self {
        Self {
            module: SharedModule::new("backdrop", || shading::compose(&[&BACKDROP])),
            pipelines: Default::default(),
            unlit: unlit.clone(),
        }
    }

    /// The backdrop's pipeline for `pass`, made where a frame or capture
    /// first draws it or by its compile job; none in a planning pass while
    /// it is missing, where the caller leaves the draw out.
    pub fn pipeline(
        &mut self,
        compiler: &Compiler,
        pass: BackdropPass,
    ) -> Option<wgpu::RenderPipeline> {
        let unlit = &self.unlit;
        let module = &self.module;
        self.pipelines[pass.slot()]
            .get(compiler, "backdrop", || {
                let unlit = unlit.clone();
                let module = module.clone();
                move |creator: &Creator<'_>| Self::create(creator, &module, &unlit, pass)
            })
            .map(|pipeline| pipeline.clone())
    }

    fn create(
        creator: &Creator<'_>,
        module: &SharedModule,
        unlit: &wgpu::BindGroupLayout,
        pass: BackdropPass,
    ) -> Creation<wgpu::RenderPipeline> {
        let device = creator.device();
        let shader = module.get(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(unlit)],
            immediate_size: 0,
        });
        // The pass's every target, written at lit colour and motion alone.
        let (geometry, written, entry) = pass.targets();
        let targets: Vec<_> = targets(geometry, gbuffer::ambient_format(device))
            .into_iter()
            .enumerate()
            .map(|(location, format)| {
                format.map(|format| wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: if written.contains(&location) {
                        wgpu::ColorWrites::ALL
                    } else {
                        wgpu::ColorWrites::empty()
                    },
                })
            })
            .collect();
        creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("backdrop"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(BACKDROP_VS_ENTRY),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            // Where no surface was drawn: its triangle's depth is the far
            // value the pass cleared to (`fullscreen_position`).
            depth_stencil: Some(wgpu::DepthStencilState {
                format: gbuffer::DEPTH,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Equal),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    /// Draws the backdrop with its `pipeline` into the pass's colour and
    /// motion targets, under `unlit` group 0, after the pass's surfaces.
    pub fn draw(
        pipeline: &wgpu::RenderPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        unlit: &wgpu::BindGroup,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, unlit, &[]);
        pass.draw(0..3, 0..1);
    }
}
