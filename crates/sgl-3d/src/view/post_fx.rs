//! SGL post effects (`sgl-post-fx`) in SGL3D: the one place
//! SGL3D-specific adaptation of the effects library exists. Each view owns
//! its context and lends it to Crystal SSR and TAA.
//!
//! Per frame, as in Diligent's Hydrogent renderer (`HnPostProcessTask`):
//! `prepare` before any geometry decides whether history continues and, with
//! TAA, the frame's jitter; after the G-buffer and the receivers, `begin`
//! converts SGL3D's surface (the receivers' over the G-buffer's) and camera
//! into DiligentFX's inputs in one fullscreen pass and runs
//! `PostFXContext::Execute` once for every effect; SSR and TAA then read that
//! context. The pass writes the depth and the motion, and in a frame Crystal
//! SSR runs in the normal and the material it traces from, which TAA does
//! not read.
mod inputs;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

use crate::view::compile::{Creation, Creator};
pub(crate) use inputs::{FS_MAIN_ENTRY, FS_TEMPORAL_ENTRY, INPUTS};
use inputs::{Inputs, MATERIAL_FORMAT, MOTION_FORMAT, NORMAL_FORMAT, Traced};

use super::cached_group::CachedGroup;
use super::compile::{Compiled, Compiler};
use super::history::{CameraFrame, Kept};
use super::targets::{SharedTargets, Surface};
use crate::shading;
use glam::{Mat4, Vec4};
use sgl_post_fx::post_fx_context::{self, FrameDesc, PostFXContext};
use sgl_post_fx::screen_space_reflection::{self, FeatureFlags, ScreenSpaceReflection};
use sgl_post_fx::temporal_anti_aliasing::{self, TemporalAntiAliasing};
use sgl_post_fx::{CameraAttribs, ScreenSpaceReflectionAttribs, TemporalAntiAliasingAttribs};

/// Distance in metres of the effect camera's far plane. DiligentFX's camera
/// (`CameraAttribs::SetClipPlanes`) has a finite far plane where SGL3D's
/// projection is infinite; surfaces beyond it are background to the effects
/// (for SSR neither traced nor reflected). DiligentFX stores ray vectors in
/// RGBA16F, so it must stay well below 65 504 m. Full-float storage with a
/// farther plane was measured and not taken (`sgl-post-fx` PROVENANCE.md
/// DFX-33).
pub(crate) const FAR_PLANE: f32 = 10_000.;

/// Crystal's DiligentFX attributes, the same at every
/// `Settings::screen_space_reflections` level: DiligentFX's
/// `ScreenSpaceReflectionAttribs` defaults, `RoughnessThreshold` 0.2
/// included as in AMD's SSSR sample, with the traversal budget of Diligent's
/// own renderer, Hydrogent (`HnPostProcessTaskParams`:
/// `MaxTraversalIntersections` 64), and the material input `begin` writes:
/// perceptual roughness in channel 0, as Hydrogent supplies it.
/// `ScreenSpaceReflection` sets `AlphaInterpolation` itself.
///
/// Each ray follows its lobe's peak, the mirror direction
/// (`GGXImportanceSampleBias` 1, DFX-20), as Godot's SSR traces: one GGX
/// sample per pixel leaves noise on glossy, normal-mapped receivers that the
/// denoiser cannot remove, and its temporal pass holds it as blotches. The
/// spatial reconstruction still widens reflections with roughness. The
/// temporal pass keeps sgl-post-fx's default 0.95 of its clamped history
/// (DFX-49).
pub(crate) fn ssr_attribs() -> ScreenSpaceReflectionAttribs {
    ScreenSpaceReflectionAttribs {
        is_roughness_perceptual: 1,
        roughness_channel: 0,
        max_traversal_intersections: 64,
        ggx_importance_sample_bias: 1.,
        ..Default::default()
    }
}

/// Hydrogent's texture mip bias while TAA runs (`HnBeginFrameTask`:
/// `MipBias = UseTAA ? -0.5 : 0.0`), which keeps jittered samples of
/// minified textures as sharp as the resolved image.
pub(crate) const TAA_MIP_BIAS: f32 = -0.5;

/// Hydrogent's TAA feature flags (`HnPostProcessTaskParams::TAAFeatureFlags`).
const TAA_FEATURE_FLAGS: temporal_anti_aliasing::FeatureFlags =
    temporal_anti_aliasing::FeatureFlags(
        temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER.0
            | temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY.0,
    );

/// What changes in a TAA frame without a motion vector of its own at the
/// pixel, which raises its rejection there (Frame item 11).
#[derive(Clone, Copy)]
pub(crate) struct Responsive<'a> {
    /// The reactive and the transparency and composition masks (R8, the
    /// render size), while the frame binds them (`SharedTargets`).
    pub masks: Option<&'a [wgpu::TextureView; 2]>,
    /// The motion reach: the largest motion, in render pixels a frame, in
    /// the 3x3 neighbourhood of each `TILE_SIZE` tile.
    pub reach: &'a wgpu::TextureView,
}

pub(crate) struct PostFx {
    context: PostFXContext,
    /// Created when SSR first runs and dropped when it is switched off.
    ssr: Option<ScreenSpaceReflection>,
    taa: Option<TemporalAntiAliasing>,
    /// The frame index of the view's last finished frame, which the
    /// effects' history refers to.
    history: Kept<u32>,
    inputs: Option<Inputs>,
    /// The inputs pass of a frame Crystal SSR runs in, and of one it does
    /// not.
    traced_pass: InputsPass,
    temporal_pass: InputsPass,
    /// The renderer's compiler, which the inputs passes' slots follow.
    compiler: Compiler,
    /// It again, as the effects' techniques ask it for their pipelines.
    pipelines: sgl_post_fx::render_technique::Pipelines,
    /// The inputs pass's near and far planes.
    planes: wgpu::Buffer,
    /// This frame's index and NDC jitter, and whether the effects' history
    /// restarts.
    frame_index: u32,
    jitter: [f32; 2],
    reset_accumulation: bool,
    /// Whether this frame's camera moved from the previous one's
    /// (`TemporalAntiAliasing::camera_moved`), which TAA re-arms the view on.
    camera_moved: bool,
}

/// One of the inputs pass's two programs: its pipeline, and its bind group,
/// kept while it binds the same targets (a resize or another surface makes
/// it again).
#[derive(Default)]
struct InputsPass {
    pipeline: Compiled<wgpu::RenderPipeline>,
    group: Option<CachedGroup>,
}

/// Diligent's shaders place view space in front of the camera at +z (`w =
/// +z`, e.g. `ScreenXYDepthToViewSpace`); SGL3D's is right-handed, looking
/// down −z. Mirroring z in view space keeps every clip position: the view
/// becomes `S · view` and the projection `projection · S`.
fn left_handed(view: Mat4, projection: Mat4) -> (Mat4, Mat4) {
    let mirror = Mat4::from_diagonal(Vec4::new(1., 1., -1., 1.));
    (mirror * view, projection * mirror)
}

/// `CameraAttribs` for SGL3D's reversed-Z camera with its infinite far plane
/// moved to `FAR_PLANE`, the projection the inputs pass converts depth to.
/// The projection is `sgl_3d::perspective`'s form: near in `w_axis.z`, no far
/// plane.
/// `projection` carries the frame's `jitter` (NDC), which `f2Jitter` records.
fn camera_attribs(
    view: Mat4,
    projection: Mat4,
    jitter: [f32; 2],
    size: [u32; 2],
    frame_index: u32,
) -> CameraAttribs {
    let far = FAR_PLANE;
    let (view, mut projection) = left_handed(view, projection);
    // Reversed-Z with a far plane: z_ndc = near (far - z) / ((far - near) z).
    let near = projection.w_axis.z;
    projection.z_axis.z = -near / (far - near);
    projection.w_axis.z = near * far / (far - near);
    let view_projection = projection * view;
    let columns = Mat4::to_cols_array;
    let mut attribs = CameraAttribs {
        f4_position: view.inverse().w_axis.to_array(),
        f4_viewport_size: [
            size[0] as f32,
            size[1] as f32,
            1. / size[0] as f32,
            1. / size[1] as f32,
        ],
        f_handness: -1.,
        ui_frame_index: frame_index,
        f2_jitter: jitter,
        m_view: columns(&view),
        m_proj: columns(&projection),
        m_view_proj: columns(&view_projection),
        m_view_inv: columns(&view.inverse()),
        m_proj_inv: columns(&projection.inverse()),
        m_view_proj_inv: columns(&view_projection.inverse()),
        ..Default::default()
    };
    // Reversed-Z: fNearZ > fFarZ.
    attribs.set_clip_planes(far, near);
    attribs
}

/// SGL3D's pass groups, one per upstream debug group.
fn pass_group(pass: &str) -> &'static str {
    match pass {
        "ComputeBlueNoiseTexture" => "DiligentFX blue noise",
        "ComputeReprojectedDepth" => "DiligentFX reprojected depth",
        "ComputeHierarchicalDepthBuffer" => "SSR depth hierarchy",
        "ComputeStencilMaskAndExtractRoughness" => "SSR mask and roughness",
        "ComputeDownsampledStencilMask" => "SSR half-resolution mask",
        "ComputeIntersection" => "SSR intersection",
        "SpatialReconstruction" => "SSR spatial reconstruction",
        "ComputeTemporalAccumulation" => "SSR temporal accumulation",
        "ComputeBilateralCleanup" => "SSR bilateral cleanup",
        "TemporalAccumulation" => "TAA",
        _ => "DiligentFX",
    }
}

impl PostFx {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007), the effects' included (sgl-post-fx's
    /// DFX-67); the next frame that runs it makes them again.
    pub fn forget_inputs(&mut self) {
        for pass in [&mut self.traced_pass, &mut self.temporal_pass] {
            pass.group = None;
        }
        self.context.forget_inputs();
        if let Some(ssr) = &mut self.ssr {
            ssr.forget_inputs();
        }
        if let Some(taa) = &mut self.taa {
            taa.forget_inputs();
        }
    }

    /// With `taa`, the effects include TAA. Their techniques' pipelines
    /// and the inputs pass's are made as `compiler` says: where a frame
    /// first needs them, or by compile jobs.
    #[cfg_attr(
        target_arch = "wasm32",
        allow(
            clippy::arc_with_non_send_sync,
            reason = "one type for both targets: jobs cross threads on native"
        )
    )]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, taa: bool, compiler: &Compiler) -> Self {
        let pipelines: sgl_post_fx::render_technique::Pipelines =
            std::sync::Arc::new(TechniqueCompiler(compiler.clone()));
        let mut context = PostFXContext::new(
            device,
            queue,
            // No frame draws with a pipeline that is not ready, so there is
            // no pending state for the transition to hide; it would fade SSR
            // in over wall-clock time.
            post_fx_context::CreateInfo {
                transition_duration: 0.,
            },
        );
        context.set_pipeline_compiler(pipelines.clone());
        Self {
            context,
            ssr: None,
            taa: taa.then(|| {
                let mut taa = TemporalAntiAliasing::new(device);
                taa.set_pipeline_compiler(pipelines.clone());
                taa
            }),
            history: Kept::default(),
            inputs: None,
            traced_pass: InputsPass::default(),
            temporal_pass: InputsPass::default(),
            compiler: compiler.clone(),
            pipelines,
            planes: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("DiligentFX input planes"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            frame_index: 0,
            jitter: [0.; 2],
            camera_moved: false,
            reset_accumulation: true,
        }
    }

    /// The inputs pass's pipeline: with `traced`, of a frame Crystal SSR
    /// runs in, which also writes the normal and the material.
    fn inputs_pipeline(creator: &Creator<'_>, traced: bool) -> Creation<wgpu::RenderPipeline> {
        let module = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("DiligentFX inputs"),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[&INPUTS]).into()),
            });
        let target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let traced_targets = [
            target(NORMAL_FORMAT),
            target(MATERIAL_FORMAT),
            target(MOTION_FORMAT),
        ];
        let temporal_targets = [target(MOTION_FORMAT)];
        creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if traced {
                "DiligentFX inputs from the G-buffer"
            } else {
                "DiligentFX depth and motion from the G-buffer"
            }),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(shading::FULLSCREEN_VS_ENTRY),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if traced {
                    FS_MAIN_ENTRY
                } else {
                    FS_TEMPORAL_ENTRY
                }),
                compilation_options: Default::default(),
                targets: if traced {
                    &traced_targets
                } else {
                    &temporal_targets
                },
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn taa(&self) -> bool {
        self.taa.is_some()
    }

    /// Releases SSR and its history; the next `screen_space_reflections`
    /// starts a new effect. The inputs it traces from go with the next
    /// `begin` without it.
    pub fn release_screen_space_reflections(&mut self) {
        self.ssr = None;
    }

    /// Before the frame's geometry: prepares the effects for this frame and
    /// returns its NDC jitter, zero without TAA or when history restarts (as
    /// Hydrogent's `HnPostProcessTask::Prepare` publishes it).
    /// `history_valid` is false after a reset, resize or camera cut;
    /// `frame_index` counts frames since that reset. History continues from
    /// the view's last finished frame, so a frame rendered again has its
    /// index and reads and writes the same halves of the effects' pairs,
    /// which the index's parity selects.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        size: [u32; 2],
        frame_index: u32,
        history_valid: bool,
    ) -> [f32; 2] {
        // History continues only while SGL3D's does and follows the last
        // finished frame, the rule DiligentFX's TAA applies (DFX-12 in
        // sgl-post-fx's PROVENANCE.md).
        self.reset_accumulation = !history_valid
            || self
                .history
                .last()
                .is_none_or(|&last| frame_index != last.wrapping_add(1));
        self.history.leave(frame_index);
        self.frame_index = frame_index;
        self.context.prepare_resources(
            device,
            &FrameDesc {
                index: frame_index,
                width: size[0],
                height: size[1],
                output_width: size[0],
                output_height: size[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        self.jitter = match &mut self.taa {
            Some(taa) => {
                taa.prepare_resources(device, encoder, &self.context, TAA_FEATURE_FLAGS, 0);
                if self.reset_accumulation {
                    [0.; 2]
                } else {
                    taa.get_jitter_offset(0)
                }
            }
            None => [0.; 2],
        };
        self.jitter
    }

    /// After `prepare`, when FSR rather than TAA jitters the frame: the
    /// frame's NDC jitter, which the effects' camera records (`f2Jitter`).
    pub fn set_jitter(&mut self, jitter: [f32; 2]) {
        self.jitter = jitter;
    }

    /// After `prepare`, the G-buffer and the receivers: converts the
    /// `surface` over the G-buffer into DiligentFX's inputs and executes the
    /// post-effect context. Where `covered`, the frame's planar coverage
    /// mask (`shading::planar_coverage`), holds a reflector's surface, the
    /// material Crystal SSR traces from reports the surface as untraced:
    /// its reflection is the reflector's picture. `view` is right-handed and `projection` is
    /// `perspective`'s infinite reversed-Z form with the frame's jitter
    /// applied; `previous` is the view's camera history, the previous
    /// camera. `traced` is whether Crystal SSR runs this frame
    /// (`screen_space_reflections`): only then are the normal and the
    /// material it traces from held and written.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        t: &SharedTargets,
        (surface, covered): (Surface<'_>, &wgpu::TextureView),
        size: [u32; 2],
        view: Mat4,
        projection: Mat4,
        previous: Option<CameraFrame>,
        traced: bool,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        if self
            .inputs
            .as_ref()
            .is_none_or(|inputs| inputs.size != size)
        {
            self.inputs = Some(Inputs::new(device, size));
        }
        let inputs = self.inputs.as_mut().unwrap();
        if !traced {
            // With the group that binds what the pass read for them.
            inputs.traced = None;
            self.traced_pass.group = None;
        } else if inputs.traced.is_none() {
            inputs.traced = Some(Traced::new(device, size));
        }
        let inputs = &*inputs;
        let near = projection.w_axis.z;
        crate::counters::write_buffer(
            queue,
            &self.planes,
            0,
            bytemuck::cast_slice(&[near, FAR_PLANE, 0., 0.]),
        );
        let resource = |binding, view| (binding, wgpu::BindingResource::TextureView(view));
        let pass = if traced {
            &mut self.traced_pass
        } else {
            &mut self.temporal_pass
        };
        // Not in a planning pass whose pipeline is still compiling.
        if let Some(pipeline) = pass.pipeline.get(&self.compiler, "DiligentFX inputs", || {
            move |creator: &Creator<'_>| Self::inputs_pipeline(creator, traced)
        }) {
            // What both programs read, then what only the traced surface
            // needs.
            let entries = [
                resource(3, &t.motion),
                resource(4, surface.depth),
                (5, self.planes.as_entire_binding()),
                resource(0, &t.normal),
                resource(1, &t.material),
                resource(2, &t.f0),
                resource(6, &t.depth),
                resource(7, surface.receivers),
                resource(8, covered),
            ];
            let entries = if traced { &entries[..] } else { &entries[..3] };
            let group = pass
                .group
                .get_or_insert_with(|| CachedGroup::new(pipeline.get_bind_group_layout(0)))
                .get(device, "DiligentFX inputs", entries);
            let attachment = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            // The traced surface's normal and material, then the motion.
            let (traced_attachments, motion_attachment);
            let color_attachments: &[_] = match &inputs.traced {
                Some(traced) => {
                    traced_attachments =
                        [&traced.normal, &traced.material, &inputs.motion].map(attachment);
                    &traced_attachments
                }
                None => {
                    motion_attachment = [attachment(&inputs.motion)];
                    &motion_attachment
                }
            };
            let depth = &inputs.depth[(self.frame_index & 1) as usize];
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("DiligentFX inputs"),
                color_attachments,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timing.and_then(|t| t.render_pass("DiligentFX inputs")),
                ..Default::default()
            });
            render_pass.set_pipeline(pipeline);
            render_pass.set_bind_group(0, group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        let depth_view = &inputs.depth[(self.frame_index & 1) as usize];
        let previous_depth = &inputs.depth[(self.frame_index.wrapping_add(1) & 1) as usize];
        let camera = camera_attribs(view, projection, self.jitter, size, self.frame_index);
        let reset_accumulation = self.reset_accumulation;
        if reset_accumulation {
            // A new history has no previous frame: its previous depth is the
            // far plane, as Diligent's depth buffers are cleared when created
            // (Tutorial27_PostProcessing), so reprojection fails and the
            // frame seeds the effects' history. The previous camera is this
            // frame's (Hydrogent's HnBeginFrameTask on its first frame).
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("DiligentFX previous depth reset"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: previous_depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        let previous_camera = match (self.history.last(), previous) {
            (Some(&last), Some(previous)) if !reset_accumulation => camera_attribs(
                previous.view,
                previous.jittered_projection(),
                previous.jitter,
                size,
                last,
            ),
            _ => camera,
        };
        self.camera_moved = TemporalAntiAliasing::camera_moved(&camera, &previous_camera);
        let timestamps =
            |pass: &'static str| timing.and_then(|timing| timing.render_pass(pass_group(pass)));
        self.context
            .execute(&mut post_fx_context::RenderAttributes {
                device,
                queue,
                device_context: encoder,
                curr_depth_buffer_srv: depth_view,
                prev_depth_buffer_srv: previous_depth,
                curr_camera: Some(&camera),
                prev_camera: Some(&previous_camera),
                camera_attribs_cb: None,
                pass_timestamps: Some(&timestamps),
            });
    }

    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }

    /// DiligentFX SSR of `radiance` after `begin`: for each traced receiver,
    /// the radiance its traced lobe reflects, premultiplied by the confidence
    /// in it (rgb), and that confidence (a). `frame_time` is the seconds
    /// since the previous frame.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_space_reflections(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame_time: f32,
        half_resolution: bool,
        radiance: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        let inputs = self.inputs.as_ref().expect("PostFx::begin");
        let traced = inputs
            .traced
            .as_ref()
            .expect("PostFx::begin with the traced inputs");
        let feature_flags = if half_resolution {
            FeatureFlags::HALF_RESOLUTION
        } else {
            FeatureFlags::NONE
        };
        let ssr = self.ssr.get_or_insert_with(|| {
            let mut ssr = ScreenSpaceReflection::new(device);
            ssr.set_pipeline_compiler(self.pipelines.clone());
            ssr
        });
        ssr.prepare_resources(device, encoder, &mut self.context, feature_flags);
        let depth_view = &inputs.depth[(self.frame_index & 1) as usize];
        let timestamps =
            |pass: &'static str| timing.and_then(|timing| timing.render_pass(pass_group(pass)));
        ssr.execute(&mut screen_space_reflection::RenderAttributes {
            device,
            queue,
            device_context: encoder,
            post_fx_context: &mut self.context,
            color_buffer_srv: radiance,
            depth_buffer_srv: depth_view,
            normal_buffer_srv: &traced.normal,
            material_buffer_srv: &traced.material,
            motion_vectors_srv: &inputs.motion,
            ssr_attribs: &ssr_attribs(),
            pass_timestamps: Some(&timestamps),
            reset_accumulation: self.reset_accumulation,
            frame_time,
        });
        ssr.get_ssr_radiance_srv()
    }

    /// What Crystal SSR's last frame traced from, the material (perceptual
    /// roughness in red), and its result.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn traced_from_and_result(&self) -> Option<[&wgpu::TextureView; 2]> {
        let traced = self.inputs.as_ref()?.traced.as_ref()?;
        Some([&traced.material, self.ssr.as_ref()?.get_ssr_radiance_srv()])
    }

    /// The anti-aliased frame of the last `temporal_anti_aliasing`.
    pub fn taa_output(&self) -> &wgpu::TextureView {
        self.taa
            .as_ref()
            .expect("PostFx::new with TAA")
            .get_accumulated_frame_srv(false, 0)
    }

    /// DiligentFX TAA of `color`, the frame's linear HDR before bloom and
    /// tone mapping, after `begin`. Requires a context created with `taa`.
    /// `responsive` marks what changes without a motion vector of its own:
    /// the frame's temporal masks, while it has them, as TAA's responsive
    /// masks, and the motion reach (`stages::antialiasing::reach`) as its
    /// neighbourhood motion; `rigid_object_motion` what changed across the
    /// view without one. Camera motion is `begin`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn temporal_anti_aliasing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        rigid_object_motion: bool,
        responsive: Responsive<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        let taa = self.taa.as_mut().expect("PostFx::new with TAA");
        let inputs = self.inputs.as_ref().expect("PostFx::begin");
        let held = responsive
            .masks
            .map(|[reactive, composition]| [reactive, composition]);
        let masks: &[&wgpu::TextureView] = held.as_ref().map_or(&[], |masks| masks);
        let timestamps =
            |pass: &'static str| timing.and_then(|timing| timing.render_pass(pass_group(pass)));
        // The resolve the frame does not bind too, made in the view's first
        // TAA frame, planned (`Renderer::compile`) or not: any later frame
        // may bind the masks or not, as what marks them comes and goes
        // (the register's F-15).
        taa.prepare_responsive_variant(
            device,
            &self.context,
            TAA_FEATURE_FLAGS,
            if masks.is_empty() { 2 } else { 0 },
            Some(crate::shading::motion_tiles::TILE_SIZE),
        );
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: encoder,
            post_fx_context: &mut self.context,
            color_buffer_srv: color,
            depth_buffer_srv: &inputs.depth[(self.frame_index & 1) as usize],
            motion_vectors_srv: &inputs.motion,
            responsive_masks: masks,
            neighborhood_motion: Some(temporal_anti_aliasing::NeighborhoodMotion {
                srv: responsive.reach,
                tile_size: crate::shading::motion_tiles::TILE_SIZE,
            }),
            taa_attribs: &TemporalAntiAliasingAttribs {
                reset_accumulation: u32::from(self.reset_accumulation),
                temporal_stability_factor: 0.88,
                rigid_object_motion: u32::from(rigid_object_motion),
                camera_motion: u32::from(self.camera_moved),
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: Some(&timestamps),
        });
        taa.get_accumulated_frame_srv(false, 0)
    }
}

/// The renderer's compiler as `sgl-post-fx`'s: a technique's pipeline is a
/// `Compiled` slot kept in the technique, so a frame creates it in place
/// and a planning pass queues it as a compile job (the architecture's
/// Program compilation).
struct TechniqueCompiler(Compiler);

impl sgl_post_fx::render_technique::PipelineCompiler for TechniqueCompiler {
    fn compile(
        &self,
        _: &wgpu::Device,
        slot: &mut sgl_post_fx::render_technique::PipelineSlot,
        label: &'static str,
        describe: sgl_post_fx::render_technique::DescribePipeline,
    ) -> Option<wgpu::RenderPipeline> {
        slot.get_or_insert_with(Compiled::<wgpu::RenderPipeline>::default)
            .get(&self.0, label, || {
                move |creator: &Creator<'_>| {
                    let mut created = None;
                    describe(creator.device(), &mut |desc| {
                        created = Some(creator.render_pipeline(desc));
                    });
                    created.expect("a technique describes its pipeline")
                }
            })
            .map(|pipeline| pipeline.clone())
    }
}
