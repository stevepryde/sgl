//! AMD FidelityFX Super Resolution 2 and 3.1.4 (`sp-fidelity`, FidelityFX SDK
//! 1.1.4, run by `sp-fidelity-wgpu`) as SGL3D's upscaling
//! antialiasing: the one place SGL3D-specific adaptation of the port exists,
//! as `view/post_fx.rs` is for DiligentFX.
//!
//! FSR3 uses the standalone `ffx_fsr3upscaler` component, with its own SDK
//! quality/jitter helpers and three shared scratch textures, not the composite
//! frame-generation API. The same HDR placement, masks, reversed-Z camera,
//! motion scale, exposure and reset rules below apply to both versions; see
//! `docs/techniques/super-resolution-upscaler.md`, `ffx_fsr3upscaler.cpp`
//! and `samples/fsrapi/fsrapirendermodule.cpp` at the retained SDK revision.
//! Godot's `servers/rendering/renderer_rd/effects/fsr2.cpp` follows the same
//! caller-owned inputs and per-view history pattern.
//!
//! Integrated as AMD's documentation describes
//! (`vendor/sdk-1.1.4/docs/techniques/super-resolution-temporal.md` in `sp-fidelity`,
//! cited below as "docs" with line numbers) and as AMD's FSR sample does it
//! (`samples/fsrapi/fsrapirendermodule.{h,cpp}` at the SDK revision):
//!
//! - Placement (docs 281–301): every pass up to and including heat distortion
//!   renders at the render size; FSR2 upscales the linear HDR frame to the
//!   scene size; bloom and tone mapping follow at the scene size.
//! - Context: created for the scene size, with the render size the quality
//!   gives as its maximum render size (docs 364–365:
//!   `contextDescription.maxRenderSize` is the render size), and recreated
//!   when either changes, as the sample's `UpdateFSRContext` does. FSR sizes
//!   its render-resolution targets by the maximum render size, so the scene
//!   size there would hold them 2.25 (Quality) to 9 (Ultra Performance)
//!   times too large. A quality change restarts every history in any case
//!   (the register's F-16).
//! - Jitter: `ffxFsr2GetJitterOffset` over `ffxFsr2GetJitterPhaseCount`
//!   phases, counted by frame as the sample's `m_JitterIndex`; the projection
//!   offset is `(2 x / width, -2 y / height)` in NDC and the dispatch gets the
//!   pixel offset (docs 382–435).
//! - Texture mip bias `log2(render / display) - 1` (docs 453–470; the
//!   sample's `cMipBias` at its preset ratios).
//! - Motion vectors: SGL3D's unjittered `stable_motion` is current minus
//!   previous UV (+y down) at the render size. FSR2 wants the motion from the
//!   current pixel to its previous position (docs 199): it multiplies by
//!   `motionVectorScale / renderSize` (`fsr2Dispatch`,
//!   `LoadInputMotionVector`) and reprojects to `uv + motion`
//!   (`ffx_fsr2_reproject.h`), so the scale is minus the render size.
//! - Depth: SGL3D's infinite reversed-Z surface depth (the opaque depth, or
//!   the receivers' over it: the Surface contract), flagged
//!   `FFX_FSR2_ENABLE_DEPTH_INVERTED | FFX_FSR2_ENABLE_DEPTH_INFINITE`, with
//!   `cameraNear = FLT_MAX` and `cameraFar` the near plane, as the sample and
//!   the SDK's debug checker expect for that configuration.
//! - Exposure: the frame's exposure stage meters the frame before FSR2, and
//!   FSR2 reads its 1×1 exposure texture: the docs (262) ask for the exposure
//!   the later tone mapping uses. `FFX_FSR2_ENABLE_AUTO_EXPOSURE` (docs 266,
//!   used by the sample) would substitute an ISO-100 estimate of the frame's
//!   average luminance, a different exposure than the displayed image has.
//!   The input is not pre-exposed: `preExposure` is 1.
//! - `FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE`: linear HDR input (docs 478–482).
//! - `frameTimeDelta` in milliseconds from the frame's `frame_time_ms`
//!   (docs 472–476), made finite and non-negative first
//!   (`frame_time_delta`): the SDK's clamp to a second passes a NaN on to
//!   its luminance pyramid's temporal blend.
//! - Sharpening: dispatched with `enableSharpening` false, so FSR's
//!   accumulate pass writes the output and its RCAS never runs; post
//!   sharpens the frame instead, once, after tone mapping, as it does every
//!   antialiasing mode's (`Settings::sharpening`, Frame item 15), and
//!   `Settings::sharpness` is the sharpening slider the docs (110) ask
//!   applications to expose. This departs from AMD's integration, in which
//!   FSR's own RCAS sharpens, and from Godot and Wicked Engine, which pass
//!   the sharpness to this dispatch: their RCAS sharpens the linear HDR
//!   frame, the sharpening would differ between FSR and the other modes,
//!   and a frame also upscaled spatially would be sharpened twice (D-61).
//! - Reactive and transparency-and-composition masks (docs 222–242) at the
//!   render size, bound in the frames a writer marks them (the register's
//!   F-15); in any other the dispatch names none and the SDK binds its own
//!   1×1 zero texture in their place (`ffxFsr2ContextDispatch`: a null
//!   reactive or transparency-and-composition resource takes
//!   `INTERNAL_DEFAULT_REACTIVITY`), which reads as a cleared mask does.
//!   They are written as AMD's FSR sample writes them from its
//!   translucency pass (`view::targets::mask_targets`): cleared before the camera's
//!   transparent draws, additive effects marking reactivity as its reactive
//!   particles do, at the frame's exposure, a pixel's reactivity at most 0.9
//!   (`shading/temporal_masks.wgsl`), and mist marking transparency and
//!   composition as its translucent materials do (`glow.wgsl`, `mist.wgsl`).
//!   Before them, opaque and masked surfaces whose shading changes where
//!   they stand still (`Scene::shading_changes`) mark transparency and
//!   composition 1, as its animated textures do (docs 237 name animated
//!   textures; `view::targets::composition_targets`). After
//!   them all, heat distortion marks its weight where it covers (in front
//!   of the opaque depth) as transparency and composition, accumulated as
//!   the translucent draws accumulate theirs, under their condition
//!   (`heat.wgsl`). It displaces the frame in screen space: its pixels keep
//!   the surface behind's motion while what they show changes, which the
//!   upscaler docs give the T&C mask, for areas whose "motion vectors [do
//!   not match] the change in shading", "a softer alternative compared to
//!   the reactive mask, as it only affects locks and color clamping"
//!   (`super-resolution-upscaler.md` 131). Reactivity is for content that
//!   leaves no depth or motion footprint, its alpha the proxy (docs
//!   222–227); distortion has the surface behind as its footprint and no
//!   alpha, and AMD's sample draws no distortion to follow. SDK
//!   1.1.4's `ffxFsr2ContextGenerateReactiveMask` schedules nothing, and the
//!   docs prefer masks rendered from materials to generated ones.
//! - Reset on SGL3D history loss: an invalid temporal frame (a camera cut, a
//!   resize or another scene), a frame after one FSR did not run in or that
//!   was not finished (U-2), or a new render size; the docs (447–451) reset
//!   for camera jump cuts. Content and lighting changes keep
//!   history: FSR2's shading change detection handles them (docs 720, 777).
//!
//! The context's pipelines are created with it; an error there (for example a
//! pass the device cannot run) leaves FSR2 unavailable and the caller falls
//! back to TAA. So does a dispatch whose job fails, which the backend
//! reports through `take_job_error`, since `ffxFsr2ContextDispatch` ignores
//! its jobs' result.
//!
//! Resource sets (`sp_fidelity_wgpu::FfxWgpuResourceSet`): the port's backend
//! runs the SDK's own formats, texture atomics and wave operations on a
//! device with every feature of its `required_features`, as native devices
//! have; the SDK's formats with the depth atomics in a storage buffer on one
//! with `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, as a browser with
//! `texture-formats-tier2` has through `sgl-webgpu`; and its core set
//! (WebGPU's core storage formats, buffer atomics) on one with
//! `core_required_features` only, as any other browser has. Which runs is the
//! backend's, from the device's features; `features` requests the first the
//! adapter has. FSR3's three shared textures are the backend's allocations
//! for the same reason.
use crate::settings::{FsrQuality, FsrVersion};
use crate::view::history::Kept;
use sp_fidelity::fsr2::{
    FFX_FSR2_ENABLE_DEPTH_INFINITE, FFX_FSR2_ENABLE_DEPTH_INVERTED,
    FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE, FfxFsr2Context, FfxFsr2ContextDescription,
    FfxFsr2DispatchDescription, FfxFsr2QualityMode, ffx_fsr2_context_create,
    ffx_fsr2_context_destroy, ffx_fsr2_context_dispatch, ffx_fsr2_get_jitter_offset,
    ffx_fsr2_get_jitter_phase_count, ffx_fsr2_get_render_resolution_from_quality_mode,
};
use sp_fidelity::fsr3upscaler::*;
use sp_fidelity::types::{
    FFX_RESOURCE_STATE_COMPUTE_READ, FFX_RESOURCE_STATE_UNORDERED_ACCESS, FfxCommandList,
    FfxDimensions2D, FfxEffect, FfxFloatCoords2D, FfxResource, FfxResourceDescription,
};
use sp_fidelity_wgpu::{FfxWgpuBackend, FfxWgpuPassTimestamps, ffx_get_interface_wgpu};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// The device features FSR cannot run without: the wgpu backend's core set.
fn required_features() -> wgpu::Features {
    sp_fidelity_wgpu::core_required_features()
}

/// `graphics_device::fsr_features`.
pub(crate) fn features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let available = adapter.features();
    sp_fidelity_wgpu::features_for(available).map_or(wgpu::Features::empty(), |features| {
        features | (available & sp_fidelity_wgpu::optional_features())
    })
}

/// Whether FSR runs on a device with `features`.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn supported(features: wgpu::Features) -> bool {
    features.contains(required_features())
}

/// The SDK quality mode, `None` for Native AA (the sample's `NativeAA`
/// preset, ratio 1).
fn quality_mode(quality: FsrQuality) -> Option<FfxFsr2QualityMode> {
    match quality {
        FsrQuality::NativeAa => None,
        FsrQuality::Quality => Some(FfxFsr2QualityMode::Quality),
        FsrQuality::Balanced => Some(FfxFsr2QualityMode::Balanced),
        FsrQuality::Performance => Some(FfxFsr2QualityMode::Performance),
        FsrQuality::UltraPerformance => Some(FfxFsr2QualityMode::UltraPerformance),
    }
}

/// The render size for a `display` (scene) size:
/// `ffxFsr2GetRenderResolutionFromQualityMode`, at least one pixel.
pub(crate) fn render_size(display: [u32; 2], quality: FsrQuality, version: FsrVersion) -> [u32; 2] {
    if version == FsrVersion::Fsr3 {
        let mode = match quality {
            FsrQuality::NativeAa => FfxFsr3UpscalerQualityMode::NativeAa,
            FsrQuality::Quality => FfxFsr3UpscalerQualityMode::Quality,
            FsrQuality::Balanced => FfxFsr3UpscalerQualityMode::Balanced,
            FsrQuality::Performance => FfxFsr3UpscalerQualityMode::Performance,
            FsrQuality::UltraPerformance => FfxFsr3UpscalerQualityMode::UltraPerformance,
        };
        let (width, height) =
            ffx_fsr3_upscaler_get_render_resolution_from_quality_mode(display[0], display[1], mode)
                .expect("valid FSR3 quality mode");
        return [width.max(1), height.max(1)];
    }
    let Some(mode) = quality_mode(quality) else {
        return display;
    };
    let (width, height) =
        ffx_fsr2_get_render_resolution_from_quality_mode(display[0], display[1], mode)
            .expect("every FfxFsr2QualityMode is in range");
    [width.max(1), height.max(1)]
}

/// The texture mip bias AMD recommends, `log2(render / display) - 1`
/// (docs 458).
pub(crate) fn mip_bias(render: [u32; 2], display: [u32; 2]) -> f32 {
    (render[0] as f32 / display[0] as f32).log2() - 1.
}

/// Compute passes one dispatch may record: its clears and passes
/// (`fsr2Dispatch`), with room to spare. Timed together as "FSR2", as AMD's
/// sample profiles the whole upscale.
const MAX_TIMED_PASSES: u32 = 24;

/// A validation error scope around the port's calls. Native wgpu reports its
/// error when the scope is popped, so FSR falls back to TAA at once with
/// wgpu's message. WebGPU resolves a pop after the call returns: the error is
/// then read at the next dispatch (`Fsr::deferred_error`), and FSR falls back
/// a frame late with the same message.
struct ValidationScope(wgpu::ErrorScopeGuard);

/// A popped scope whose error wgpu has not reported yet.
type PendingError = std::pin::Pin<Box<dyn Future<Output = Option<wgpu::Error>>>>;

impl ValidationScope {
    fn push(device: &wgpu::Device) -> Self {
        Self(device.push_error_scope(wgpu::ErrorFilter::Validation))
    }

    /// The scope's error, or the pop to ask again where wgpu reports later.
    /// It is boxed only where it is still pending, so a dispatch whose
    /// error wgpu reports at once allocates nothing of SGL's (AR-14).
    fn pop(self) -> Result<Option<wgpu::Error>, PendingError> {
        let mut popped = self.0.pop();
        match std::pin::Pin::new(&mut popped)
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        {
            std::task::Poll::Ready(error) => Ok(error),
            std::task::Poll::Pending => Err(Box::pin(popped)),
        }
    }
}

fn ready(pending: &mut PendingError) -> std::task::Poll<Option<wgpu::Error>> {
    pending
        .as_mut()
        .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
}

/// `frameTimeDelta` for a frame of `frame_time_ms`: that time where it is
/// finite, no less than zero, and a 60 Hz frame's where it is not. The SDK
/// clamps to [0, 1000] ms with comparisons a NaN passes
/// (`ffxFsr2ContextDispatch`, `ffxFsr3UpscalerContextDispatch`).
fn frame_time_delta(frame_time_ms: f32) -> f32 {
    if frame_time_ms.is_finite() {
        frame_time_ms.max(0.)
    } else {
        1000. / 60.
    }
}

/// What FSR's accumulation continues from: the render size of a frame it
/// ran in.
struct FsrRun {
    render_size: [u32; 2],
}

/// The camera and frame inputs of one dispatch.
pub(crate) struct Inputs<'a> {
    /// The complete linear HDR frame at the render size.
    pub color: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    pub motion: &'a wgpu::TextureView,
    /// The reactive and transparency-and-composition masks, where the frame
    /// binds them (the register's F-15); else the SDK's zero default.
    pub masks: Option<&'a [wgpu::TextureView; 2]>,
    /// `perspective`'s infinite reversed-Z projection, unjittered.
    pub projection: glam::Mat4,
    pub frame_time_ms: f32,
    /// The frame's 1×1 R32Float exposure multiplier.
    pub exposure: &'a wgpu::Texture,
}

pub(crate) struct Fsr {
    backend: Rc<RefCell<FfxWgpuBackend>>,
    context: Context,
    /// Scopes popped around the context's creation and earlier dispatches
    /// whose errors wgpu had not reported yet (WebGPU).
    pending: Vec<PendingError>,
    display_size: [u32; 2],
    output: wgpu::TextureView,
    jitter_index: i32,
    /// This frame's jitter in render pixels, as `jitterOffset` takes it.
    jitter: [f32; 2],
    /// The context's maximum render size, which every dispatch renders at.
    render_size: [u32; 2],
    /// Stands in for the frame's encoder while the backend, which takes its
    /// command list by value, records into it: made at the first dispatch,
    /// never recorded into and kept, so no frame makes an encoder to drop.
    placeholder: Option<wgpu::CommandEncoder>,
    reset: bool,
    /// The run of the view's last finished frame, where FSR ran in it.
    history: Kept<FsrRun>,
}

impl Fsr {
    /// A context upscaling frames of `render_size` to `display_size`, or
    /// why FSR cannot run.
    pub fn new(
        device: &wgpu::Device,
        display_size: [u32; 2],
        render_size: [u32; 2],
        version: FsrVersion,
    ) -> Result<Self, String> {
        if !device.features().contains(required_features()) {
            return Err(format!(
                "the device lacks {}'s features {:?}",
                version.label(),
                required_features() - device.features()
            ));
        }
        // WebGPU's default is four; `graphics_device::limits` requests the
        // adapter's. The browser would report a pass over the limit only
        // after the frame.
        let storage_textures = sp_fidelity_wgpu::storage_textures_per_stage(match version {
            FsrVersion::Fsr2 => FfxEffect::Fsr2,
            FsrVersion::Fsr3 => FfxEffect::Fsr3Upscaler,
        })
        .expect("the port states FSR2's and FSR3's storage textures a stage");
        let available = device.limits().max_storage_textures_per_shader_stage;
        if available < storage_textures {
            return Err(format!(
                "the device binds {available} storage textures a shader stage and {} needs \
                 {storage_textures}",
                version.label()
            ));
        }
        let scope = ValidationScope::push(device);
        let (backend, interface) = ffx_get_interface_wgpu(device);
        let dimensions = |[width, height]: [u32; 2]| FfxDimensions2D { width, height };
        let (size, max_render_size) = (dimensions(display_size), dimensions(render_size));
        let (context, created) = match version {
            FsrVersion::Fsr2 => {
                let mut context = FfxFsr2Context::default();
                let created = ffx_fsr2_context_create(
                    &mut context,
                    &FfxFsr2ContextDescription {
                        flags: FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE
                            | FFX_FSR2_ENABLE_DEPTH_INVERTED
                            | FFX_FSR2_ENABLE_DEPTH_INFINITE,
                        max_render_size,
                        display_size: size,
                        fp_message: None,
                        backend_interface: interface,
                    },
                );
                (Context::Fsr2(context), created)
            }
            FsrVersion::Fsr3 => {
                let mut context = FfxFsr3UpscalerContext::default();
                let created = ffx_fsr3_upscaler_context_create(
                    &mut context,
                    &FfxFsr3UpscalerContextDescription {
                        flags: FFX_FSR3UPSCALER_ENABLE_HIGH_DYNAMIC_RANGE
                            | FFX_FSR3UPSCALER_ENABLE_DEPTH_INVERTED
                            | FFX_FSR3UPSCALER_ENABLE_DEPTH_INFINITE,
                        max_render_size,
                        max_upscale_size: size,
                        fp_message: None,
                        backend_interface: interface,
                    },
                );
                // Standalone FSR3 exposes these three scratch outputs to its
                // caller (ffxFsr3UpscalerGetSharedResourceDescriptions). They
                // belong to this context, even without frame generation.
                // The backend allocates them as it does the context's own:
                // in the SDK's formats, or its core resource set's where the
                // device lacks them.
                let shared = created.and_then(|()| {
                    let descs = ffx_fsr3_upscaler_get_shared_resource_descriptions(&context)?;
                    let texture =
                        |description: sp_fidelity::types::FfxCreateResourceDescription<'_>| {
                            backend
                                .borrow()
                                .ffx_create_texture_wgpu(FfxEffect::Fsr3Upscaler, &description)
                                .map(|texture| SharedTexture {
                                    texture,
                                    description: description.resource_description,
                                    name: description.name,
                                })
                        };
                    Ok(Shared {
                        depth: texture(descs.dilated_depth)?,
                        motion: texture(descs.dilated_motion_vectors)?,
                        previous_depth: texture(descs.reconstructed_prev_nearest_depth)?,
                    })
                });
                let (shared, created) = match shared {
                    Ok(shared) => (Some(shared), Ok(())),
                    Err(error) => (None, Err(error)),
                };
                (
                    Context::Fsr3 {
                        context,
                        shared: shared.map(Box::new),
                    },
                    created,
                )
            }
        };
        let texture = |label, size: [u32; 2], format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
                view_formats: &[],
            })
        };
        // The backend's output is RGBA16F; captures copy from it.
        let output = texture(
            version.label(),
            display_size,
            crate::shading::gbuffer::COLOR,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
        )
        .create_view(&Default::default());
        let (error, pending) = match scope.pop() {
            Ok(error) => (error, Vec::new()),
            Err(pending) => (None, vec![pending]),
        };
        let fsr = Self {
            backend,
            context,
            pending,
            display_size,
            output,
            jitter_index: 0,
            jitter: [0.; 2],
            render_size,
            placeholder: None,
            reset: true,
            history: Kept::default(),
        };
        match (created, error) {
            (Ok(()), None) => Ok(fsr),
            (Err(code), _) => Err(format!(
                "{} context creation failed ({code:#x})",
                version.label()
            )),
            (Ok(()), Some(error)) => Err(format!(
                "{} context creation failed: {error}",
                version.label()
            )),
        }
    }

    pub fn version(&self) -> FsrVersion {
        match self.context {
            Context::Fsr2(_) => FsrVersion::Fsr2,
            Context::Fsr3 { .. } => FsrVersion::Fsr3,
        }
    }

    pub fn display_size(&self) -> [u32; 2] {
        self.display_size
    }

    /// The render size the context was created for.
    pub fn render_size(&self) -> [u32; 2] {
        self.render_size
    }

    /// Calls `observer` around every GPU job the context's dispatches
    /// record, with the textures and constants each binds.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn observe_jobs(&self, observer: sp_fidelity_wgpu::FfxWgpuJobObserver) {
        self.backend.borrow_mut().set_job_observer(Some(observer));
    }

    /// The upscaled frame of the last successful `dispatch`.
    pub fn output(&self) -> &wgpu::TextureView {
        &self.output
    }

    /// Settles the last render (U-2): a finished frame FSR ran in is the
    /// one its accumulation continues from; one it did not run in ends the
    /// accumulation. A frame FSR ran in that is not finished ends it too:
    /// AMD's context advanced its own frame state (`first_execution`, its
    /// frame index, previous jitter and constants) when the dispatch was
    /// recorded, and has no way to take that back (the History contract's
    /// first exception, D-58).
    pub fn settle(&mut self, finished: bool) {
        let ran = self.history.left().is_some();
        self.history.settle(finished);
        if ran && !finished {
            self.history.forget();
        }
    }

    /// Before the frame's geometry, which renders at `render_size`, the
    /// context's: decides whether history continues and
    /// returns the frame's projection jitter in NDC. It continues from the
    /// view's last finished frame where FSR ran at this render size, unless
    /// `history_valid` is false. A planning pass (`Renderer::compile`)
    /// returns the jitter the next frame applies and changes nothing: FSR
    /// does not run in one.
    pub fn prepare(
        &mut self,
        render_size: [u32; 2],
        history_valid: bool,
        planning: bool,
    ) -> [f32; 2] {
        debug_assert_eq!(
            render_size, self.render_size,
            "the context's maximum render size is the frame's"
        );
        if !planning {
            self.reset = !history_valid
                || self
                    .history
                    .last()
                    .is_none_or(|history| history.render_size != render_size);
            self.history.leave(FsrRun { render_size });
        }
        let [width, height] = render_size.map(|v| i32::try_from(v).unwrap_or(i32::MAX));
        let display_width = i32::try_from(self.display_size[0]).unwrap_or(i32::MAX);
        let (x, y) = match self.version() {
            FsrVersion::Fsr2 => ffx_fsr2_get_jitter_offset(
                self.jitter_index,
                ffx_fsr2_get_jitter_phase_count(width, display_width),
            ),
            FsrVersion::Fsr3 => ffx_fsr3_upscaler_get_jitter_offset(
                self.jitter_index,
                ffx_fsr3_upscaler_get_jitter_phase_count(width, display_width),
            ),
        }
        .expect("the SDK's jitter phase count is positive");
        if planning {
            return [2. * x / width as f32, -2. * y / height as f32];
        }
        self.jitter_index = self.jitter_index.wrapping_add(1).max(0);
        self.jitter = [x, y];
        [2. * x / width as f32, -2. * y / height as f32]
    }

    /// The first error of a scope popped earlier that wgpu has reported
    /// since, dropping every scope it has answered.
    fn deferred_error(&mut self) -> Option<wgpu::Error> {
        let mut first = None;
        self.pending.retain_mut(|pending| match ready(pending) {
            std::task::Poll::Ready(error) => {
                first = first.take().or(error);
                false
            }
            std::task::Poll::Pending => true,
        });
        first
    }

    /// Upscales `inputs.color` into `output`. An error leaves the output
    /// undefined for this frame. A job that fails, one whose bind group wgpu
    /// rejects among them, records nothing invalid and stops the jobs after
    /// it (sp-fidelity-wgpu's SDK-P28), so the frame's encoder stays valid
    /// and the caller falls back to TAA; the error carries wgpu's message.
    pub fn dispatch(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> Result<(), String> {
        let projection = inputs.projection;
        let label = self.version().label();
        // What WebGPU has reported since about the context's creation or an
        // earlier frame's dispatch: FSR stops here, a frame late.
        if let Some(error) = self.deferred_error() {
            return Err(format!("{label} failed: {error}"));
        }
        let scope = ValidationScope::push(device);
        // The backend records into an encoder it owns while it dispatches;
        // lend it the frame's encoder and take it back afterwards.
        let placeholder = self.placeholder.take().unwrap_or_else(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("FSR placeholder"),
            })
        });
        let recorded = std::mem::replace(encoder, placeholder);
        let mut description = Dispatch {
            jitter_offset: FfxFloatCoords2D {
                x: self.jitter[0],
                y: self.jitter[1],
            },
            motion_vector_scale: FfxFloatCoords2D {
                x: -(self.render_size[0] as f32),
                y: -(self.render_size[1] as f32),
            },
            render_size: FfxDimensions2D {
                width: self.render_size[0],
                height: self.render_size[1],
            },
            frame_time_delta: frame_time_delta(inputs.frame_time_ms),
            pre_exposure: 1.,
            reset: self.reset,
            camera_near: f32::MAX,
            // `perspective`: near in w_axis.z, cot(fov / 2) in y_axis.y.
            camera_far: projection.w_axis.z,
            camera_fov_angle_vertical: 2. * projection.y_axis.y.recip().atan(),
            view_space_to_meters_factor: 1.,
            ..Default::default()
        };
        {
            let mut backend = self.backend.borrow_mut();
            backend.set_pass_timestamps(
                timing
                    .and_then(|t| t.reserve_compute_passes(label, MAX_TIMED_PASSES))
                    .map(|(query_set, first, count)| FfxWgpuPassTimestamps {
                        query_set,
                        first,
                        count,
                        used: Cell::new(0),
                    }),
            );
            let read = FFX_RESOURCE_STATE_COMPUTE_READ;
            description.command_list = backend.ffx_get_command_list_wgpu(recorded);
            description.color =
                backend.ffx_get_resource_wgpu(inputs.color.texture(), "FSR_InputColor", read);
            description.depth =
                backend.ffx_get_resource_wgpu(inputs.depth.texture(), "FSR_InputDepth", read);
            description.motion_vectors = backend.ffx_get_resource_wgpu(
                inputs.motion.texture(),
                "FSR_InputMotionVectors",
                read,
            );
            description.exposure =
                backend.ffx_get_resource_wgpu(inputs.exposure, "FSR_InputExposure", read);
            // Without them both stay the null resource `Dispatch` begins
            // with, for which the SDK binds its 1×1 zero default.
            if let Some([reactive, composition]) = inputs.masks {
                description.reactive =
                    backend.ffx_get_resource_wgpu(reactive.texture(), "FSR_InputReactiveMap", read);
                description.transparency_and_composition = backend.ffx_get_resource_wgpu(
                    composition.texture(),
                    "FSR_TransparencyAndCompositionMap",
                    read,
                );
            }
            description.output = backend.ffx_get_resource_wgpu(
                self.output.texture(),
                "FSR_OutputUpscaledColor",
                FFX_RESOURCE_STATE_UNORDERED_ACCESS,
            );
        }
        let result = self
            .context
            .dispatch(&description, &self.backend, self.display_size);
        let mut backend = self.backend.borrow_mut();
        if let (Some(timing), Some(pool)) = (timing, backend.set_pass_timestamps(None)) {
            timing.release_unused(pool.count - pool.used.get());
        }
        let recorded = backend
            .ffx_take_command_list_wgpu(description.command_list)
            .expect("the FSR command list");
        self.placeholder = Some(std::mem::replace(encoder, recorded));
        // `ffxFsr2ContextDispatch` ignores its jobs' result, as AMD's does.
        let job_error = backend.take_job_error();
        drop(backend);
        let error = scope.pop().unwrap_or_else(|pending| {
            self.pending.push(pending);
            None
        });
        match (result, job_error, error) {
            (Ok(()), None, None) => Ok(()),
            (Err(code), _, _) => Err(format!("{label} dispatch failed ({code:#x})")),
            (Ok(()), Some(job), _) => Err(format!("{label} dispatch failed: {job}")),
            (Ok(()), None, Some(error)) => Err(format!("{label} dispatch failed: {error}")),
        }
    }
}

impl Drop for Fsr {
    fn drop(&mut self) {
        // fsr2Release reports no error; a context whose creation failed is
        // released the same way.
        match &mut self.context {
            Context::Fsr2(context) => {
                let _ = ffx_fsr2_context_destroy(context);
            }
            Context::Fsr3 { context, .. } => {
                let _ = ffx_fsr3_upscaler_context_destroy(context);
            }
        }
    }
}

/// One of FSR3's shared textures, with the SDK's description of it, which
/// the texture's own format differs from on the backend's core resource set.
struct SharedTexture {
    texture: wgpu::Texture,
    description: FfxResourceDescription,
    name: &'static str,
}

struct Shared {
    depth: SharedTexture,
    motion: SharedTexture,
    previous_depth: SharedTexture,
}

enum Context {
    Fsr2(FfxFsr2Context),
    Fsr3 {
        context: FfxFsr3UpscalerContext,
        shared: Option<Box<Shared>>,
    },
}

#[derive(Default)]
struct Dispatch {
    command_list: FfxCommandList,
    color: FfxResource,
    depth: FfxResource,
    motion_vectors: FfxResource,
    exposure: FfxResource,
    reactive: FfxResource,
    transparency_and_composition: FfxResource,
    output: FfxResource,
    jitter_offset: FfxFloatCoords2D,
    motion_vector_scale: FfxFloatCoords2D,
    render_size: FfxDimensions2D,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_angle_vertical: f32,
    view_space_to_meters_factor: f32,
}

impl Context {
    fn dispatch(
        &mut self,
        frame: &Dispatch,
        backend: &Rc<RefCell<FfxWgpuBackend>>,
        display: [u32; 2],
    ) -> Result<(), sp_fidelity::error::FfxErrorCode> {
        match self {
            Self::Fsr2(context) => ffx_fsr2_context_dispatch(
                context,
                &FfxFsr2DispatchDescription {
                    command_list: frame.command_list,
                    color: frame.color.clone(),
                    depth: frame.depth.clone(),
                    motion_vectors: frame.motion_vectors.clone(),
                    exposure: frame.exposure.clone(),
                    reactive: frame.reactive.clone(),
                    transparency_and_composition: frame.transparency_and_composition.clone(),
                    output: frame.output.clone(),
                    jitter_offset: frame.jitter_offset,
                    motion_vector_scale: frame.motion_vector_scale,
                    render_size: frame.render_size,
                    // Post sharpens every frame once (Frame item 15).
                    enable_sharpening: false,
                    frame_time_delta: frame.frame_time_delta,
                    pre_exposure: frame.pre_exposure,
                    reset: frame.reset,
                    camera_near: frame.camera_near,
                    camera_far: frame.camera_far,
                    camera_fov_angle_vertical: frame.camera_fov_angle_vertical,
                    view_space_to_meters_factor: frame.view_space_to_meters_factor,
                    ..Default::default()
                },
            ),
            Self::Fsr3 { context, shared } => {
                let shared = shared.as_ref().expect("created FSR3 shared resources");
                let write = FFX_RESOURCE_STATE_UNORDERED_ACCESS;
                let (depth, motion, previous_depth) = {
                    let mut backend = backend.borrow_mut();
                    let mut register = |shared: &SharedTexture| {
                        backend.ffx_get_described_resource_wgpu(
                            &shared.texture,
                            shared.description,
                            shared.name,
                            write,
                        )
                    };
                    (
                        register(&shared.depth),
                        register(&shared.motion),
                        register(&shared.previous_depth),
                    )
                };
                ffx_fsr3_upscaler_context_dispatch(
                    context,
                    &FfxFsr3UpscalerDispatchDescription {
                        command_list: frame.command_list,
                        color: frame.color.clone(),
                        depth: frame.depth.clone(),
                        motion_vectors: frame.motion_vectors.clone(),
                        exposure: frame.exposure.clone(),
                        reactive: frame.reactive.clone(),
                        transparency_and_composition: frame.transparency_and_composition.clone(),
                        output: frame.output.clone(),
                        jitter_offset: frame.jitter_offset,
                        motion_vector_scale: frame.motion_vector_scale,
                        render_size: frame.render_size,
                        // Post sharpens every frame once (Frame item 15).
                        enable_sharpening: false,
                        frame_time_delta: frame.frame_time_delta,
                        pre_exposure: frame.pre_exposure,
                        reset: frame.reset,
                        camera_near: frame.camera_near,
                        camera_far: frame.camera_far,
                        camera_fov_angle_vertical: frame.camera_fov_angle_vertical,
                        view_space_to_meters_factor: frame.view_space_to_meters_factor,
                        upscale_size: FfxDimensions2D {
                            width: display[0],
                            height: display[1],
                        },
                        dilated_depth: depth,
                        dilated_motion_vectors: motion,
                        reconstructed_prev_nearest_depth: previous_depth,
                        ..Default::default()
                    },
                )
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
