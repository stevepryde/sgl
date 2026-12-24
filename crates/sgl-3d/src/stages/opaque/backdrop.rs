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

pub(crate) use crate::shading::sky_layer::BACKDROP;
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
    Lighting { source_id: bool, deferred_gi: bool },
    Fused(gbuffer::GBufferTargets, bool),
}

impl BackdropPass {
    /// Capture and ten layouts each for ambient and deferred GI response.
    const COUNT: usize = 21;

    fn slot(self) -> usize {
        match self {
            Self::Capture => 0,
            Self::Lighting {
                source_id,
                deferred_gi,
            } => 1 + usize::from(source_id) + 10 * usize::from(deferred_gi),
            Self::Fused(t, deferred_gi) => {
                3 + 10 * usize::from(deferred_gi)
                    + ((usize::from(t.coated) << 2)
                        | (usize::from(t.anisotropy) << 1)
                        | usize::from(t.source_id))
            }
        }
    }

    /// The geometry pass whose targets it draws into, and the locations of
    /// lit colour (and motion, in camera passes) among them.
    fn targets(self) -> (GeometryPass, &'static [usize], &'static str) {
        let shadows = CameraShadows::Maps;
        match self {
            Self::Capture => (GeometryPass::Forward, &[0], BACKDROP_FS_ENTRY),
            Self::Lighting {
                source_id,
                deferred_gi,
            } => (
                GeometryPass::Lighting {
                    shadows,
                    deferred_gi,
                    source_id,
                },
                &[0, 2],
                BACKDROP_LIGHTING_FS_ENTRY,
            ),
            Self::Fused(targets, deferred_gi) => (
                GeometryPass::Fused {
                    shadows,
                    deferred_gi,
                    targets,
                },
                &[4, 2],
                BACKDROP_FUSED_FS_ENTRY,
            ),
        }
    }
}

struct LayerDraw {
    bindings: crate::view::sky_layer::LayerBindings,
    pipelines: [Compiled<wgpu::RenderPipeline>; BackdropPass::COUNT],
}

pub(super) struct Draw {
    pipeline: wgpu::RenderPipeline,
    layer: Option<wgpu::BindGroup>,
}

pub(crate) struct BackdropDraw {
    layer: Option<Box<LayerDraw>>,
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
            layer: None,
            module: SharedModule::new("backdrop", || shading::compose(&[&BACKDROP])),
            pipelines: Default::default(),
            unlit: unlit.clone(),
        }
    }

    pub fn set_layer(&mut self, layer: Option<&crate::view::sky_layer::LayerBindings>) {
        let Some(bindings) = layer else {
            self.layer = None;
            return;
        };
        if self
            .layer
            .as_ref()
            .is_none_or(|l| l.bindings.group != bindings.group)
        {
            self.layer = Some(Box::new(LayerDraw {
                bindings: bindings.clone(),
                pipelines: Default::default(),
            }));
        }
    }

    /// The backdrop's pipeline for `pass`, made where a frame or capture
    /// first draws it or by its compile job; none in a planning pass while
    /// it is missing, where the caller leaves the draw out.
    pub(super) fn pipeline(&mut self, compiler: &Compiler, pass: BackdropPass) -> Option<Draw> {
        // Probe faces already sample the layered atlas.
        let layer = self
            .layer
            .as_mut()
            .filter(|_| pass != BackdropPass::Capture);
        let (label, slots, module, bindings) = match layer {
            Some(layer) => (
                "sky layer backdrop",
                &mut layer.pipelines,
                &layer.bindings.backdrop,
                Some(&layer.bindings),
            ),
            None => ("backdrop", &mut self.pipelines, &self.module, None),
        };
        let pipeline = slots[pass.slot()].get(compiler, label, || {
            let unlit = self.unlit.clone();
            let module = module.clone();
            let layout = bindings.map(|b| b.layout.clone());
            move |creator: &Creator<'_>| {
                Self::create(creator, &module, &unlit, layout.as_ref(), pass)
            }
        })?;
        Some(Draw {
            pipeline: pipeline.clone(),
            layer: bindings.map(|b| b.group.clone()),
        })
    }

    fn create(
        creator: &Creator<'_>,
        module: &SharedModule,
        unlit: &wgpu::BindGroupLayout,
        layer: Option<&wgpu::BindGroupLayout>,
        pass: BackdropPass,
    ) -> Creation<wgpu::RenderPipeline> {
        let device = creator.device();
        let shader = module.get(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(unlit), layer][..if layer.is_some() { 2 } else { 1 }],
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
    pub(super) fn draw(draw: &Draw, pass: &mut wgpu::RenderPass<'_>, unlit: &wgpu::BindGroup) {
        pass.set_pipeline(&draw.pipeline);
        if let Some(group) = &draw.layer {
            pass.set_bind_group(1, group, &[]);
        }
        pass.set_bind_group(0, unlit, &[]);
        pass.draw(0..3, 0..1);
    }
}
