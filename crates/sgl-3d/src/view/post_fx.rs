//! SGL post effects (`sgl-post-fx`) in SGL3D: the one place
//! SGL3D-specific adaptation of the effects library exists. Each view owns
//! its context and lends it to Crystal SSR and TAA.
//!
//! Per frame, as in Diligent's Hydrogent renderer (`HnPostProcessTask`):
//! `prepare` before any geometry decides whether history continues and, with
//! TAA, the frame's jitter; after the G-buffer and the receivers, `begin`
//! gives DiligentFX SGL3D's camera and the surface (the receivers' over the
//! G-buffer's) and runs `PostFXContext::Execute` once for every effect; SSR
//! and TAA then read that context. The effects read the surface's infinite
//! reversed-Z depth, the previous frame's (`SharedTargets::previous_depth`)
//! and the G-buffer's motion themselves, scaled to NDC (`motion_scale`), so
//! nothing is copied for them; a frame Crystal SSR runs in packs the normal
//! and roughness it traces from (`traced_inputs`).
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
mod traced_inputs;

use crate::view::compile::Creator;
use crate::{Backdrop, DirectionalLight, EnvironmentId, FrameEnvironment, Sky};
use traced_inputs::TracedInputs;
#[cfg(test)]
pub(crate) use traced_inputs::{PACK_ENTRY, TRACED_INPUTS};

use super::compile::{Compiled, Compiler};
use super::history::{CameraFrame, Kept};
use super::targets::SharedTargets;
use glam::{Mat4, Vec4};
use sgl_post_fx::post_fx_context::{self, FrameDesc, PostFXContext};
use sgl_post_fx::screen_space_reflection::{self, FeatureFlags, ScreenSpaceReflection};
use sgl_post_fx::temporal_anti_aliasing::{self, TemporalAntiAliasing};
use sgl_post_fx::{CameraAttribs, ScreenSpaceReflectionAttribs, TemporalAntiAliasingAttribs};

/// Distance in metres beyond which a surface is background to Crystal SSR,
/// neither traced nor reflected (`far_plane_depth`, DFX-71), where SGL3D's
/// projection has no far plane. DiligentFX stores ray vectors in RGBA16F, so
/// it must stay well below 65 504 m. Full-float storage with a
/// farther plane was measured and not taken (`sgl-post-fx` PROVENANCE.md
/// DFX-33).
pub(crate) const FAR_PLANE: f32 = 10_000.;

/// The scale of the G-buffer's motion, in UV (+y down), to DiligentFX's, in
/// NDC (+y up).
const MOTION_SCALE: [f32; 2] = [2., -2.];

/// Crystal's DiligentFX attributes, the same at every
/// `Settings::screen_space_reflections` level: DiligentFX's
/// `ScreenSpaceReflectionAttribs` defaults, `RoughnessThreshold` 0.2
/// included as in AMD's SSSR sample, with the traversal budget of Diligent's
/// own renderer, Hydrogent (`HnPostProcessTaskParams`:
/// `MaxTraversalIntersections` 64), the G-buffer's motion scaled to NDC, and
/// the material input `begin` packs: perceptual roughness, as Hydrogent
/// supplies it, in the normal's alpha (channel 3).
/// `ScreenSpaceReflection` sets `AlphaInterpolation` itself, and
/// `screen_space_reflections` the far plane's depth, which follows the near
/// plane.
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
        roughness_channel: 3,
        max_traversal_intersections: 64,
        ggx_importance_sample_bias: 1.,
        motion_scale: MOTION_SCALE,
        ..Default::default()
    }
}

/// Hydrogent's texture mip bias while TAA runs (`HnBeginFrameTask`:
/// `MipBias = UseTAA ? -0.5 : 0.0`), which keeps jittered samples of
/// minified textures as sharp as the resolved image.
pub(crate) const TAA_MIP_BIAS: f32 = -0.5;

/// What changes in a TAA frame without a motion vector of its own at the
/// pixel, which raises its rejection there (Frame item 11).
#[derive(Clone, Copy)]
pub(crate) struct Responsive<'a> {
    backdrop: Background,
    /// The reactive and the transparency and composition masks (R8, the
    /// render size), while the frame binds them (`SharedTargets`).
    pub masks: Option<&'a [wgpu::TextureView; 2]>,
}

/// Appearance inputs without the panorama yaw (already in the motion
/// vectors) or changes to a light's shadows and fog (neither lights the sky).
#[derive(Clone, Copy, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "Keep exact layer bytes inline in Copy history without per-frame allocations (AR-14)"
)]
enum Background {
    Color([f32; 3]),
    Panorama {
        map: EnvironmentId,
        brightness: f32,
    },
    Sky {
        brightness: f32,
        sky: Sky,
        layer_clock: Option<u64>,
        radius: f32,
        lights: [Option<SkyLight>; 2],
    },
}

#[derive(Clone, Copy, PartialEq)]
struct SkyLight {
    direction: glam::Vec3,
    color: [f32; 3],
    illuminance: f32,
    disc: [f32; 4],
}

impl<'a> Responsive<'a> {
    pub fn of(ctx: &super::frame::FrameContext<'a>) -> Self {
        let input = ctx.input;
        let frame = &ctx.values.frame;
        let backdrop = match input.backdrop {
            Backdrop::Color(rgb) => Background::Color(rgb),
            Backdrop::Environment { brightness, .. } => match input.environment {
                FrameEnvironment::Map(map) if ctx.scene.environments.slots.get(map).is_some() => {
                    Background::Panorama { map, brightness }
                }
                FrameEnvironment::Sky(mut sky) => {
                    let layer = ctx.scene.applied_sky_layer(input).map(|(key, _)| key);
                    sky.layer = layer.map(|key| key.layer);
                    Background::Sky {
                        layer_clock: layer.and_then(|key| key.clock),
                        brightness,
                        sky: sky.resolved(),
                        radius: frame.sky_camera_radius,
                        lights: std::array::from_fn(|i| {
                            input.directional_lights[i]
                                .filter(DirectionalLight::is_on)
                                .map(|light| SkyLight {
                                    direction: light.direction,
                                    color: light.color,
                                    illuminance: light.illuminance,
                                    disc: frame.sky_discs[i],
                                })
                        }),
                    }
                }
                _ => Background::Color([0.; 3]),
            },
        };
        Self {
            backdrop,
            masks: ctx.targets.temporal_masks(),
        }
    }
}

pub(crate) struct PostFx {
    context: PostFXContext,
    /// Created when SSR first runs and dropped when it is switched off.
    ssr: Option<ScreenSpaceReflection>,
    taa: Option<TemporalAntiAliasing>,
    /// The view's last finished frame, which the effects' history refers
    /// to.
    history: Kept<Rendered>,
    traced_inputs: TracedInputs,
    /// Whether Crystal SSR's result may hold what a caller drew over it
    /// since a finished frame last cleared it.
    result_drawn_over: bool,
    /// The renderer's compiler, which the packing program's slot follows.
    compiler: Compiler,
    /// It again, as the effects' techniques ask it for their pipelines.
    pipelines: sgl_post_fx::render_technique::Pipelines,
    /// This frame's `FAR_PLANE` in device depth.
    far_plane_depth: f32,
    /// This frame's index and NDC jitter, and whether the effects' history
    /// restarts.
    frame_index: u32,
    jitter: [f32; 2],
    reset_accumulation: bool,
    /// 1×1 far-plane (0.0) depth bound on reset frames so a speculative reset
    /// never clears or mutates the last finished frame's depth buffer.
    cleared_depth: wgpu::TextureView,
}

/// What the next frame's effects need of a frame.
#[derive(Clone, Copy)]
struct Rendered {
    /// Its frame index.
    index: u32,
    /// Whether its surface was the one its receivers drew
    /// (`SharedTargets::surface`), whose depth is then its depth.
    receivers: bool,
    /// Whether its caller drew over Crystal SSR's result.
    drawn_over: bool,
    /// Only recorded on a TAA resolve. Camera history handles panorama yaw.
    backdrop: Option<Background>,
}

/// Diligent's shaders place view space in front of the camera at +z (`w =
/// +z`, e.g. `ScreenXYDepthToViewSpace`); SGL3D's is right-handed, looking
/// down −z. Mirroring z in view space keeps every clip position: the view
/// becomes `S · view` and the projection `projection · S`.
fn left_handed(view: Mat4, projection: Mat4) -> (Mat4, Mat4) {
    let mirror = Mat4::from_diagonal(Vec4::new(1., 1., -1., 1.));
    (mirror * view, projection * mirror)
}

/// `CameraAttribs` for SGL3D's camera as it rasterizes, reversed-Z with an
/// infinite far plane (`sgl_3d::perspective`'s form: near in `w_axis.z`),
/// whose far depth is 0; `FAR_PLANE` stands for its distance.
/// `projection` carries the frame's `jitter` (NDC), which `f2Jitter` records.
fn camera_attribs(
    view: Mat4,
    projection: Mat4,
    jitter: [f32; 2],
    size: [u32; 2],
    frame_index: u32,
) -> CameraAttribs {
    let near = projection.w_axis.z;
    let (view, projection) = left_handed(view, projection);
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
    attribs.set_clip_planes(FAR_PLANE, near);
    attribs
}

/// SGL3D's pass groups, one per upstream debug group.
fn pass_group(pass: &str) -> &'static str {
    match pass {
        "ComputeBlueNoiseTexture" => "DiligentFX blue noise",
        "ComputeHierarchicalDepthBuffer" => "SSR depth hierarchy",
        "ComputeStencilMaskAndExtractRoughness" => "SSR mask and roughness",
        "ComputeDownsampledStencilMask" => "SSR half-resolution tiles",
        "ComputeIntersection" => "SSR intersection",
        "SpatialReconstruction" => "SSR spatial reconstruction",
        "ComputeTemporalAccumulation" => "SSR temporal accumulation",
        "ComputeBilateralCleanup" => "SSR bilateral cleanup",
        "TemporalAccumulation" => "TAA",
        _ => "DiligentFX",
    }
}

impl PostFx {
    pub fn forget_coverage(&mut self) {
        self.traced_inputs.forget_inputs();
    }

    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007), the effects' included (sgl-post-fx's
    /// DFX-67); the next frame that runs it makes them again.
    pub fn forget_inputs(&mut self) {
        self.traced_inputs.forget_inputs();
        self.context.forget_inputs();
        if let Some(ssr) = &mut self.ssr {
            ssr.forget_inputs();
        }
        if let Some(taa) = &mut self.taa {
            taa.forget_inputs();
        }
    }

    /// With `taa`, the effects include TAA. Their techniques' pipelines
    /// and the packing program are made as `compiler` says: where a frame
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
            traced_inputs: TracedInputs::default(),
            result_drawn_over: false,
            compiler: compiler.clone(),
            pipelines,
            far_plane_depth: 0.,
            frame_index: 0,
            jitter: [0.; 2],

            reset_accumulation: true,
            cleared_depth: device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("cleared previous depth"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::shading::gbuffer::DEPTH,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
        }
    }

    pub fn taa(&self) -> bool {
        self.taa.is_some()
    }

    /// Releases SSR and its history; the next `screen_space_reflections`
    /// starts a new effect. What it traces from goes with the next `begin`
    /// without it.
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
                .is_none_or(|last| frame_index != last.index.wrapping_add(1));
        self.history.leave(Rendered {
            index: frame_index,
            receivers: false,
            drawn_over: false,
            backdrop: None,
        });
        self.frame_index = frame_index;
        self.context.prepare_resources(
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
                taa.prepare_resources(device, &self.context, 0);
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

    /// After `prepare`, the G-buffer and the receivers: executes the
    /// post-effect context for the surface of `t`, the one its receivers
    /// drew with `receivers` (`SharedTargets::surface`), and the previous
    /// finished frame's depth, which `t` holds
    /// (`SharedTargets::begin_depth`). `view` is right-handed and
    /// `projection` is `perspective`'s infinite reversed-Z form with the
    /// frame's jitter applied; `previous` is the view's camera history, the
    /// previous camera. `traced` is whether Crystal SSR runs this frame
    /// (`screen_space_reflections`): only then are the normal and roughness
    /// it traces from held and packed. Where `covered`, the frame's planar
    /// coverage mask (`shading::planar_coverage`), holds a reflector's
    /// surface, they report it as untraced: its reflection is the
    /// reflector's picture.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        t: &SharedTargets,
        (receivers, covered): (bool, &wgpu::TextureView),
        size: [u32; 2],
        view: Mat4,
        projection: Mat4,
        previous: Option<CameraFrame>,
        traced: bool,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        self.history.leave(Rendered {
            index: self.frame_index,
            receivers,
            drawn_over: false,
            backdrop: None,
        });
        self.far_plane_depth = projection.w_axis.z / FAR_PLANE;
        if traced {
            self.traced_inputs.encode(
                (device, &self.compiler),
                encoder,
                t,
                (t.surface(receivers), covered),
                size,
                timing,
            );
        } else {
            self.traced_inputs.release();
        }

        let last = self.history.last().filter(|_| !self.reset_accumulation);
        let previous_depth = if self.reset_accumulation {
            // A new history has no previous frame: bind a zeroed 1×1 far-plane
            // depth so reprojection fails without clearing the last finished
            // frame's depth buffer (preserving it across abandoned departures).
            &self.cleared_depth
        } else {
            t.previous_depth(last.is_some_and(|last| last.receivers))
        };
        let camera = camera_attribs(view, projection, self.jitter, size, self.frame_index);
        let previous_camera = match (last, previous) {
            (Some(last), Some(previous)) => camera_attribs(
                previous.view,
                previous.jittered_projection(),
                previous.jitter,
                size,
                last.index,
            ),
            _ => camera,
        };

        self.context
            .execute(&mut post_fx_context::RenderAttributes {
                device,
                queue,
                device_context: encoder,
                prev_depth_buffer_srv: previous_depth,
                curr_camera: &camera,
                prev_camera: &previous_camera,
            });
    }

    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        // An unfinished frame may never have been submitted, its clear
        // with it.
        let drawn_over = self.history.left().is_some_and(|frame| frame.drawn_over);
        self.result_drawn_over = drawn_over || (self.result_drawn_over && !finished);
        self.history.settle(finished);
        if let Some(taa) = &mut self.taa {
            taa.settle(finished);
        }
    }

    /// DiligentFX SSR of `radiance` after `begin`, over the surface's `depth`
    /// and the G-buffer's `motion`: for each traced receiver,
    /// the radiance its traced lobe reflects, premultiplied by the confidence
    /// in it (rgb), and that confidence (a). `frame_time` is the seconds
    /// since the previous frame. `drawn_over` is whether the caller draws
    /// over the result it is given, which the next frame then clears.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_space_reflections(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame_time: f32,
        half_resolution: bool,
        radiance: &wgpu::TextureView,
        (depth, motion): (&wgpu::TextureView, &wgpu::TextureView),
        drawn_over: bool,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        if let Some(frame) = self.history.left().copied() {
            self.history.leave(Rendered {
                drawn_over,
                ..frame
            });
        }
        let normal_roughness = self
            .traced_inputs
            .normal_roughness()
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
        if self.result_drawn_over {
            ssr.clear_ssr_radiance(
                &self.context,
                &mut post_fx_context::TextureOperationAttribs {
                    device,
                    device_context: encoder,
                    timestamp_writes: None,
                },
            );
        }
        let timestamps =
            |pass: &'static str| timing.and_then(|timing| timing.render_pass(pass_group(pass)));
        ssr.execute(&mut screen_space_reflection::RenderAttributes {
            device,
            queue,
            device_context: encoder,
            post_fx_context: &mut self.context,
            color_buffer_srv: radiance,
            depth_buffer_srv: depth,
            normal_buffer_srv: normal_roughness,
            material_buffer_srv: normal_roughness,
            motion_vectors_srv: motion,
            ssr_attribs: &ScreenSpaceReflectionAttribs {
                far_plane_depth: self.far_plane_depth,
                ..ssr_attribs()
            },
            pass_timestamps: timing.is_some().then_some(&timestamps),
            reset_accumulation: self.reset_accumulation,
            frame_time,
        });
        ssr.get_ssr_radiance_srv()
    }

    /// What Crystal SSR's last frame traced from, the normal (perceptual
    /// roughness in alpha, negative where untraced), and its result.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn traced_from_and_result(&self) -> Option<[&wgpu::TextureView; 2]> {
        Some([
            self.traced_inputs.normal_roughness()?,
            self.ssr.as_ref()?.get_ssr_radiance_srv(),
        ])
    }

    /// The anti-aliased frame of the last `temporal_anti_aliasing`.
    pub fn taa_output(&self) -> &wgpu::TextureView {
        self.taa
            .as_ref()
            .expect("PostFx::new with TAA")
            .get_accumulated_frame_srv(false, 0)
    }

    /// Native TAA of `color`, the frame's linear HDR before bloom and
    /// tone mapping, after `begin`, with the surface's `depth` and `motion`,
    /// the G-buffer's (current - previous UV, and its depth motion). Requires a context created with
    /// `taa`.
    /// `responsive` marks what changes without a motion vector of its own:
    /// the frame's temporal masks, while it has them, as TAA's responsive
    /// masks; `rigid_object_motion` what changed across the view without one.
    /// Camera motion is `begin`'s. Returns true when the resolve wrote
    /// `taa_output`. Until the pipeline is ready, display `color`.
    #[allow(clippy::too_many_arguments)]
    pub fn temporal_anti_aliasing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        (depth, motion): (&wgpu::TextureView, &wgpu::TextureView),
        rigid_object_motion: bool,
        responsive: Responsive<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> bool {
        let taa = self.taa.as_mut().expect("PostFx::new with TAA");
        let background_changed = self
            .history
            .last()
            .and_then(|h| h.backdrop)
            .is_some_and(|previous| previous != responsive.backdrop);
        self.history.leave(Rendered {
            backdrop: Some(responsive.backdrop),
            ..*self.history.left().expect("PostFx::begin before TAA")
        });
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
        taa.prepare_responsive_variant(device, if masks.is_empty() { 2 } else { 0 });
        let status = taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: encoder,
            post_fx_context: &self.context,
            color_buffer_srv: color,
            depth_buffer_srv: depth,
            motion_vectors_srv: motion,
            responsive_masks: masks,
            taa_attribs: &TemporalAntiAliasingAttribs {
                motion_scale: MOTION_SCALE,
                reset_accumulation: u32::from(self.reset_accumulation),
                background_changed,
                rigid_object_motion: u32::from(rigid_object_motion),
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: timing.is_some().then_some(&timestamps),
        });
        status == sgl_post_fx::screen_space_reflection::PostFxExecutionStatus::Ready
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
    fn compile_compute(
        &self,
        _: &wgpu::Device,
        slot: &mut sgl_post_fx::render_technique::PipelineSlot,
        label: &'static str,
        describe: sgl_post_fx::render_technique::DescribeComputePipeline,
    ) -> Option<wgpu::ComputePipeline> {
        slot.get_or_insert_with(Compiled::<wgpu::ComputePipeline>::default)
            .get(&self.0, label, || {
                move |creator: &Creator<'_>| {
                    let mut created = None;
                    describe(creator.device(), &mut |desc| {
                        created = Some(creator.compute_pipeline(desc));
                    });
                    created.expect("a technique describes its pipeline")
                }
            })
            .map(|pipeline| pipeline.clone())
    }
}
