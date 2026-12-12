//! One camera's frame: its targets and sizes, its stages with their state,
//! group 0's bindings, and every history kept in screen space or fit to its
//! camera, which `view_stages` renders after the frame's shared
//! scene work (`shared::Shared`).
use super::Renderer;
use super::effective;
use super::shared::Shared;
use crate::settings::{Antialiasing, RenderPreset, Settings};
use crate::stages::shadows::local::LocalShadowStats;
use crate::stages::{
    antialiasing, cull::Cull, depth_of_field::DepthOfField, exposure::Exposure, fog::VolumetricFog,
    hdr_effect::HdrEffectStage, light_culling::LightCulling, motion_blur::MotionBlur,
    opaque::Opaque, outline::OutlineStage, post::Post, reflections::Reflections, shadows::Shadows,
    shadows::contact::ContactShadowStage, shadows::traced::TracedShadows, sky::Sky,
    transparent::Transparent,
};
use crate::view::FrameViews;
use crate::view::bindings::FrameBindings;
use crate::view::draw_list::GeometryStats;
use crate::view::draw_list::readback::StatisticsReadback;
use crate::view::effective::Effective;
use crate::view::history::{CameraFrame, CameraHistory, HistoryFrame};
use crate::view::post_fx::PostFx;
use crate::view::targets::{SharedTargets, Sizes};
use crate::{FrameInput, Scene};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// One view's part of a frame ([`Renderer::render`]): the view, its
/// camera and frame values, its settings and what it renders into. Scene
/// work is timed with the primary view's `timing`.
pub struct ViewFrame<'a> {
    pub view: &'a mut View,
    pub input: &'a FrameInput,
    pub settings: &'a Settings,
    pub output: ViewOutput<'a>,
    pub timing: Option<&'a crate::timing::GpuTiming>,
}

/// What a view renders into, of the view's output format and size.
#[derive(Clone, Copy, Debug)]
pub enum ViewOutput<'a> {
    /// A texture of the game's: offscreen or a surface's.
    Texture(&'a wgpu::TextureView),
    /// A render texture of the frame's scene (`Scene::add_render_texture`),
    /// which its materials sample: the view is created with
    /// `RenderTexture::format` and sized to the texture. It renders in the
    /// frames where a surface that samples the texture lies in the frustum
    /// and visibility mask of another view the frame renders, before every
    /// such view that does not feed it in turn; in other frames, and while
    /// the game does not list it, it draws nothing and the texture keeps
    /// its picture (the architecture's Frame, "Render textures").
    RenderTexture(crate::RenderTextureId),
}

/// Why a view could not be created.
#[derive(Debug)]
pub enum ViewError {
    /// The surface requires an unsupported transfer or format/colour-space pair.
    UnsupportedSurfaceOutput {
        format: wgpu::TextureFormat,
        color_space: wgpu::SurfaceColorSpace,
    },
}

impl std::fmt::Display for ViewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSurfaceOutput {
                format,
                color_space,
            } => {
                write!(
                    f,
                    "unsupported SGL3D surface output: {format:?} in {color_space:?}"
                )
            }
        }
    }
}

impl std::error::Error for ViewError {}

/// One camera's frame of a scene: its targets and sizes, its stages with
/// their state, group 0's bindings, and every history kept in screen space
/// or fit to its camera. A game creates one for each image of the scene it
/// draws (a window, each half of a split screen, an inset, a rear view, an
/// editor's viewports), sizes it with [`View::resize`], lists it in
/// [`Renderer::render`] and drops it when it is done, which releases
/// everything it held. Its history continues only from its scene's last
/// finished frame, so a view that a finished frame of its scene did not
/// render restarts, as on a cut. A view may draw into a render texture of
/// its scene instead of a texture of the game's ([`ViewOutput`]).
// Every stage and every other field over a few hundred bytes is boxed, so a
// `View` is about a kilobyte: a debug build copies one several times on the
// stack as it is built, returned and moved, in the game's code too, and the
// browser's stack is 1 MiB (#839, #893).
pub struct View {
    pub(crate) output_encodes_srgb: bool,
    /// The format of the textures it renders into.
    pub(crate) output_format: wgpu::TextureFormat,
    pub(crate) sizes: Sizes,
    /// A change of preset restarts history even if the pixel sizes agree.
    preset: RenderPreset,
    pub(crate) targets: Box<SharedTargets>,
    pub(crate) views: Box<FrameViews>,
    pub(crate) bindings: Box<FrameBindings>,
    /// DiligentFX's post-effect context, while TAA or Crystal SSR runs.
    pub(crate) post_fx: Option<Box<PostFx>>,
    pub(crate) cull: Box<Cull>,
    /// The procedural sky's tables, while its frames name one.
    pub(crate) sky: Box<Sky>,
    /// The camera's geometry statistics, read back without blocking.
    pub(crate) statistics: StatisticsReadback,
    pub(crate) shadows: Box<Shadows>,
    pub(crate) traced_shadows: Box<TracedShadows>,
    pub(crate) contact_shadows: Box<ContactShadowStage>,
    pub(crate) light_culling: Box<LightCulling>,
    pub(crate) fog: Box<VolumetricFog>,
    pub(crate) opaque: Box<Opaque>,
    pub(crate) reflections: Box<Reflections>,
    pub(crate) transparent: Box<Transparent>,
    pub(crate) exposure: Box<Exposure>,
    pub(crate) antialiasing: Box<antialiasing::Antialiasing>,
    pub(crate) hdr_effect: Box<HdrEffectStage>,
    pub(crate) depth_of_field: Box<DepthOfField>,
    pub(crate) motion_blur: Box<MotionBlur>,
    pub(crate) post: Box<Post>,
    pub(crate) outline: OutlineStage,
    pub(crate) history: CameraHistory,
    /// History restarts: the targets changed since the last finished frame
    /// was rendered, or the view's last render was a reset that was not
    /// finished. A reset holds until a frame is finished.
    pub(crate) pending_reset: bool,
    /// Counts target changes, so `settle` keeps a reset requested after the
    /// frame it commits was rendered.
    pub(crate) targets_generation: u64,
    /// The scene frame attempt of the view's last finished frame.
    pub(crate) finished: Option<u64>,
    /// The last rendered frame, which `settle` commits or drops.
    pub(crate) rendered: Option<Pending>,
    /// The identity of the renderer that created the view (`Renderer::id`).
    pub(crate) renderer: u64,
    /// The reflected views of the planar reflectors its last rendered frame
    /// showed (`renderer::reflected`), dropped when a frame stops showing
    /// theirs.
    pub(crate) reflected: Vec<super::reflected::ReflectedView>,
    /// An empty list `reflected::keep` trades with `reflected` each frame.
    pub(crate) reflected_spare: Vec<super::reflected::ReflectedView>,
    /// The numerical frame probe, once a frame asked for it.
    #[cfg(feature = "diagnostics")]
    pub(crate) probe: Option<crate::stages::frame_probe::FrameProbe>,
    /// Which target completed the last rendered frame's scene
    /// (`DiagnosticTarget::Antialiased`).
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) completed: Option<crate::view::frame::Completed>,
}

/// `make()` built in a stack frame of its own and moved to the heap, so the
/// caller's frame holds a pointer: `View::create` builds every stage this
/// way, so its own frame stays small however many stages a view has (#893).
fn boxed<T>(make: impl FnOnce() -> T) -> Box<T> {
    Box::new(make())
}

/// A rendered frame the view has not settled: the scene frame attempt it
/// was part of, the flag `Renderer::finish_frame` sets when that attempt is
/// finished, its history and the targets generation it rendered with.
pub(crate) struct Pending {
    pub attempt: u64,
    pub finished: Arc<AtomicBool>,
    pub history: HistoryFrame,
    pub generation: u64,
}

impl View {
    /// A view of `renderer`'s scenes rendering into a composition texture
    /// at `output_size` physical pixels at `device_scale`, with its stages
    /// built for the frame `settings` describe. Float textures hold
    /// display-referred linear sRGB on both platforms. An sRGB attachment
    /// performs its transfer; other unorm outputs receive sRGB-encoded
    /// colour, dithered in that exact encoding, which an 8-bit texture a
    /// game shows or captures should take (`Rgba8Unorm`, D-143). Use
    /// [`Self::new_surface`] for direct presentation.
    pub fn new(
        renderer: &Renderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        output_size: [u32; 2],
        device_scale: f32,
        settings: &Settings,
    ) -> Result<Self, ViewError> {
        Ok(Self::create(
            (&renderer.shared, renderer.id),
            (device, queue),
            crate::stages::post::Output::texture(output_format),
            output_size,
            device_scale,
            settings,
        ))
    }

    /// A view of `renderer`'s scenes rendering directly to a surface
    /// configured with `config`. Its format and colour space determine the
    /// display transfer, including browser float canvases. Supports Auto,
    /// sRGB, extended sRGB and extended linear sRGB. Pass
    /// `surface.get_capabilities(&adapter)` from the configured surface so
    /// native Auto float output follows its actual linear/sRGB capability.
    /// Configure an SDR surface in its non-sRGB 8-bit format (`Bgra8Unorm`,
    /// `Rgba8Unorm`), natively as a browser canvas is: the view writes it
    /// the exact sRGB encoding and dither, where an `*Srgb` surface's
    /// attachment encodes and, on Apple GPUs, bands the darkest shadows
    /// (D-143). Recreate the view when the surface format or colour space
    /// changes.
    pub fn new_surface(
        renderer: &Renderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &wgpu::SurfaceConfiguration,
        capabilities: &wgpu::SurfaceCapabilities,
        device_scale: f32,
        settings: &Settings,
    ) -> Result<Self, ViewError> {
        let output = crate::stages::post::Output::surface(
            config,
            capabilities,
            device.adapter_info().backend,
        )
        .ok_or(ViewError::UnsupportedSurfaceOutput {
            format: config.format,
            color_space: config.color_space,
        })?;
        Ok(Self::create(
            (&renderer.shared, renderer.id),
            (device, queue),
            output,
            [config.width, config.height],
            device_scale,
            settings,
        ))
    }

    /// A view of the renderer whose shared part is `shared` and identity
    /// `renderer`, rendering into `output`.
    pub(super) fn create(
        (shared, renderer): (&Shared, u64),
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        output: crate::stages::post::Output,
        output_size: [u32; 2],
        device_scale: f32,
        settings: &Settings,
    ) -> Self {
        let scene = effective::scene_size(
            output_size,
            settings.preset,
            settings.scene_resolution,
            device_scale,
        );
        let sizing = effective::sizing(settings);
        let mut antialiasing = boxed(antialiasing::Antialiasing::default);
        let (render, _) = antialiasing.resize(device, scene, sizing.fsr);
        let sizes = Sizes {
            render,
            scene,
            output: output_size,
        };
        let layouts = &shared.layouts;
        let views = boxed(|| FrameViews::new(device));
        let shadows = boxed(|| Shadows::new(device, settings.shadow_quality));
        let fog = boxed(|| VolumetricFog::new(device));
        let bindings = boxed(|| {
            FrameBindings::new(
                device,
                layouts,
                &views,
                shadows.maps(),
                fog.volume(),
                shared.dynamic_gi.probes(),
            )
        });
        let targets = boxed(|| SharedTargets::new(device, queue, render, false));
        let cull = boxed(|| Cull::new(device));
        let exposure = boxed(|| Exposure::new(device));
        let first_frame = effective::first_frame(
            settings,
            shared.device(antialiasing.fsr_running(), cull.occlusion_supported()),
        );
        Self {
            output_encodes_srgb: output.encodes_srgb,
            output_format: output.format,
            opaque: boxed(|| {
                Opaque::new(
                    &bindings.unlit,
                    [&bindings.shadow_mask, &bindings.contact_shadow],
                )
            }),
            traced_shadows: boxed(|| TracedShadows::new(device, &bindings.lit, &bindings.scene)),
            contact_shadows: boxed(|| ContactShadowStage::new(device)),
            light_culling: boxed(|| LightCulling::new(device)),
            reflections: boxed(|| Reflections::new(device, queue, render, &first_frame)),
            transparent: boxed(|| {
                Transparent::new(
                    device,
                    &bindings.blended,
                    exposure.view(),
                    bindings.lit.tier,
                )
            }),
            exposure,
            antialiasing,
            hdr_effect: Box::default(),
            depth_of_field: boxed(DepthOfField::new),
            motion_blur: boxed(MotionBlur::new),
            post: boxed(|| Post::new(device, output, sizes, first_frame.bloom)),
            outline: OutlineStage::default(),
            cull,
            sky: Box::default(),
            statistics: StatisticsReadback::default(),
            sizes,
            preset: settings.preset,
            targets,
            views,
            bindings,
            post_fx: None,
            shadows,
            fog,
            history: CameraHistory::default(),
            pending_reset: false,
            targets_generation: 0,
            finished: None,
            rendered: None,
            renderer,
            reflected: Vec::new(),
            reflected_spare: Vec::new(),
            #[cfg(feature = "diagnostics")]
            probe: None,
            #[cfg(any(test, feature = "diagnostics"))]
            completed: None,
        }
    }

    /// Sizes the targets for an output of `output_size` physical pixels at
    /// `device_scale` and the size-affecting settings, and starts or stops
    /// FSR. Cheap when nothing changed, so a game calls it every frame;
    /// when the targets change, the view's history restarts.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        output_size: [u32; 2],
        device_scale: f32,
        settings: &Settings,
    ) {
        self.settle(false);
        let scene = effective::scene_size(
            output_size,
            settings.preset,
            settings.scene_resolution,
            device_scale,
        );
        let sizing = effective::sizing(settings);
        let (render, restarted) = self.antialiasing.resize(device, scene, sizing.fsr);
        if restarted {
            self.pending_reset = true;
            self.targets_generation = self.targets_generation.wrapping_add(1);
            self.post.forget_inputs();
            self.hdr_effect.forget_inputs();
            self.depth_of_field.forget_inputs();
            self.motion_blur.forget_inputs();
        }
        let sizes = Sizes {
            render,
            scene,
            output: output_size,
        };
        if self.sizes == sizes && self.preset == settings.preset {
            return;
        }
        self.targets.resize(device, render);
        self.exposure.forget_inputs();
        self.hdr_effect.forget_inputs();
        self.depth_of_field.forget_inputs();
        self.motion_blur.forget_inputs();
        self.post.resize(device, sizes, sizing.bloom_targets);
        self.transparent.resize();
        self.reflections.resize(device, render);
        // Every other stage's groups that bind the replaced targets, which
        // a view resized and not rendered (a planar reflector's kept
        // reflected view) would otherwise keep alive (#1007).
        self.cull.forget_inputs();
        self.fog.forget_inputs();
        self.opaque.forget_inputs();
        self.traced_shadows.forget_inputs();
        self.contact_shadows.forget_inputs();
        self.light_culling.forget_inputs();
        self.outline.forget_inputs();
        if let Some(post_fx) = &mut self.post_fx {
            post_fx.forget_inputs();
        }
        self.bindings.forget_refresh_groups();
        self.sizes = sizes;
        self.preset = settings.preset;
        self.pending_reset = true;
        self.targets_generation = self.targets_generation.wrapping_add(1);
    }

    /// Releases the shadow maps while the view renders nothing (a planar
    /// reflector's kept reflected view, `Shadows::release`), and group 0's
    /// groups that bound them.
    pub(super) fn release_shadows(&mut self, device: &wgpu::Device) {
        self.shadows.release(device);
        self.bindings.release_shadow_maps(self.shadows.maps());
    }

    /// Whether shaders must write sRGB-encoded values into this view's
    /// output. Use the same transfer for UI composed directly over the
    /// scene; false means linear values (including hardware sRGB attachment
    /// encoding).
    pub fn output_encodes_srgb(&self) -> bool {
        self.output_encodes_srgb
    }

    /// Reads back a texture rendered by this view as tightly packed, opaque
    /// display-referred sRGB RGBA8 rows, using the view's resolved output
    /// format and colour-space transfer (including [`Self::new_surface`]
    /// browser sRGB float canvases and linear `ExtendedSrgbLinear` surfaces).
    pub async fn read_output_async(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Result<crate::OutputFrame, crate::ReadbackError> {
        if texture.format() != self.output_format {
            return Err(crate::ReadbackError::FormatMismatch {
                expected: self.output_format,
                actual: texture.format(),
            });
        }
        crate::readback::read_output_with_transfer_async(
            device,
            queue,
            texture,
            self.output_encodes_srgb,
        )
        .await
    }

    /// Blocking native wrapper around [`Self::read_output_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_output(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Result<crate::OutputFrame, crate::ReadbackError> {
        pollster::block_on(self.read_output_async(device, queue, texture))
    }

    /// Reads back a texture rendered by this view and writes it to `path` as an
    /// opaque display-referred sRGB RGBA8 PNG.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_output(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        path: &std::path::Path,
    ) -> Result<(), crate::ReadbackError> {
        let frame = self.read_output(device, queue, texture)?;
        crate::readback::save_output_png(&frame, path)
    }

    /// Whether a requested procedural sky is waiting for its pipelines,
    /// a finished capture or further filtering. False without a sky.
    /// A live probe can wait for this to clear before a sky-driven refresh.
    pub fn sky_environment_pending(&mut self) -> bool {
        self.settle(false);
        self.sky.environment_pending()
    }

    /// The antialiasing that runs for `settings`: their choice resolved for
    /// the preset, with TAA where FSR is chosen but not running (see
    /// `fsr_error`, or awaiting `resize`). The saved choice is unchanged.
    pub fn antialiasing_in_effect(&self, settings: &Settings) -> Antialiasing {
        effective::antialiasing(settings, self.antialiasing.fsr_running())
    }

    /// Why FSR3, when selected at the last `resize`, is unavailable.
    pub fn fsr_error(&self) -> Option<&str> {
        self.antialiasing.error()
    }

    /// The size every pass up to antialiasing renders at: the scene size,
    /// or FSR's render size while it upscales.
    pub fn render_size(&self) -> [u32; 2] {
        self.sizes.render
    }

    /// The size the HDR effect, depth of field, motion blur, bloom, SMAA
    /// and tone mapping run at
    /// (`SceneResolution`).
    pub fn scene_size(&self) -> [u32; 2] {
        self.sizes.scene
    }

    /// The camera's submitted geometry in the most recent completed frame:
    /// its opaque and masked surfaces counted on the GPU and read back
    /// without blocking, the map requested once the frame was finished,
    /// with its blended surfaces' counts from the same frame. None until a
    /// frame's readback has arrived, which takes a few frames.
    pub fn geometry_stats(&mut self, device: &wgpu::Device) -> Option<GeometryStats> {
        self.settle(false);
        self.statistics.poll(device);
        self.statistics.latest()
    }

    /// The last rendered frame's local-light shadows: how many casting
    /// lights in the camera's view have a shadow, how many the atlas had no
    /// room for, and what the frame drew.
    pub fn local_shadow_stats(&self) -> LocalShadowStats {
        self.shadows.local.stats()
    }

    /// Whether `Settings::occlusion_culling` runs for `settings`: it is on,
    /// the device binds the depth pyramid's six storage textures a stage
    /// (`graphics_device::limits` requests the adapter's) and, with the
    /// `diagnostics` feature, the culling layer is on. Otherwise the camera
    /// culls by frustum alone. The saved choice is unchanged.
    pub fn occlusion_culling_in_effect(&self, settings: &Settings) -> bool {
        settings.occlusion_culling
            && self.cull.occlusion_supported()
            && !settings.diagnostics_in_effect().disable.culling
    }

    /// Begins the view's frame of `scene` seen as `input` with `settings`:
    /// settles its last render, begins its history (which restarts for a
    /// camera cut, a resize, an unfinished reset, and a frame that does not
    /// follow its own last finished frame), and resolves its effective
    /// configuration, holding the surface's targets from a scene's first
    /// receiver on. `planar`: the frame shows a planar reflector's picture
    /// in it.
    pub(super) fn begin(
        &mut self,
        device: &wgpu::Device,
        shared: &Shared,
        scene: &Scene,
        input: &FrameInput,
        settings: &Settings,
        planar: bool,
    ) -> (HistoryFrame, Effective) {
        self.settle(true);
        let history = self.begin_history(scene, input);
        if scene.materials.counts.holds_receivers() {
            self.targets.hold_surface(device);
        }
        let effective = effective::resolve(
            settings,
            input,
            effective::SceneContent {
                planar,
                ..effective::SceneContent::of(scene, input)
            },
            shared.device(
                self.antialiasing.fsr_running(),
                self.cull.occlusion_supported(),
            ),
        );
        (history, effective)
    }

    /// The history of a frame of `scene` seen by `input`'s camera, in the
    /// render frame of the scene's origin. It continues only from the
    /// scene's last finished frame, when that frame rendered this view, and
    /// not while a reset is pending (a resize, or a reset rendered and not
    /// finished).
    pub(crate) fn begin_history(&self, scene: &Scene, input: &FrameInput) -> HistoryFrame {
        let reset = input.camera_cut
            || self.pending_reset
            || self.finished.is_none()
            || self.finished != scene.last_finished();
        let camera = CameraFrame {
            view: input.camera.view,
            projection: input.camera.projection,
            jitter: [0.; 2],
        };
        let mut frame = self.history.begin(
            camera,
            reset,
            scene.origin(),
            input.elapsed_seconds,
            input.visibility_mask,
        );
        self.history
            .set_backdrop(&mut frame, crate::view::backdrop_yaw(input));
        frame
    }

    /// Settles the last render, if one is pending, and the view renders
    /// `again` or it was finished (`Renderer::finish_frame` set its
    /// attempt's flag, whichever frames came after it). A finished render
    /// commits its camera history, its reset, its local shadow cache,
    /// culling pyramid, exposure, statistics and probe readback; an
    /// unfinished reset holds, so the next render resets too (a cut that
    /// was never shown has not happened yet). Then every stage that keeps
    /// what describes its GPU history as the last finished frame left it
    /// (`view::history::Kept`) settles it: exactly once per render, at the
    /// start of the view's first `&mut self` method after its frame was
    /// finished, or as unfinished when it renders again first. A method
    /// called between `render` and `finish_frame` leaves the render
    /// pending. The History contract's "What a frame commits".
    pub(crate) fn settle(&mut self, again: bool) {
        let Some(pending) = &self.rendered else {
            return;
        };
        let finished = pending.finished.load(Ordering::Acquire);
        if !finished && !again {
            return;
        }
        let Some(Pending {
            attempt,
            history,
            generation,
            ..
        }) = self.rendered.take()
        else {
            return;
        };
        if !finished && !history.valid {
            self.pending_reset = true;
        }
        if finished {
            self.history.finish(history);
            // A resize after the render still restarts the next frame.
            if generation == self.targets_generation {
                self.pending_reset = false;
            }
            self.finished = Some(attempt);
            self.targets.finish_depth();
            self.shadows.local.finish_frame();
            self.cull.finish_frame();
            self.exposure.finish_frame();
            self.statistics.submitted();
            #[cfg(feature = "diagnostics")]
            if let Some(probe) = &mut self.probe {
                probe.submitted();
            }
        }
        if let Some(post_fx) = &mut self.post_fx {
            post_fx.settle(finished);
        }
        self.antialiasing.settle(finished);
        self.sky.settle(finished);
        self.reflections.settle(finished);
        self.opaque.settle(finished);
        self.traced_shadows.settle(finished);
    }
}
