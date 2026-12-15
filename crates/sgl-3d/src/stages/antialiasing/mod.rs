//! Antialiasing: DiligentFX's TAA (a thin operation over the renderer's
//! lent post-effect context) or AMD's FSR (`fsr.rs`), resolving the
//! complete linear HDR frame from the render size to the scene size before
//! bloom and tone mapping, as in Hydrogent, Bevy, Unreal and AMD's FSR
//! placement.
//!
//! Reads: the complete HDR frame (the composite), the surface's depth and
//! motion (the Surface contract), the temporal masks, the camera's
//! projection, the frame time, the frame's exposure (`stages::exposure`)
//! and the lent post-effect context, whose inputs hold the surface.
//! Writes: the frame's jitter and mip bias; TAA's accumulation (in the context)
//! or its own FSR output; which view completes the scene (`Completed`).
//! Honours: the antialiasing in effect, FSR and its quality (the effective
//! sizing), the TAA and FSR diagnostics layers. Nothing here sharpens: FSR
//! is dispatched without its RCAS, and post sharpens.
//! Timing groups: `TAA`, `FSR3`.
//! History: FSR's context, which restarts on SGL3D's history loss and after
//! a frame it ran in that was not finished (U-2); TAA's lives in the
//! post-effect context.
pub(crate) mod fsr;
pub(crate) mod stability;

use crate::settings::FsrQuality;
use crate::view::Jitter;
use crate::view::effective::Effective;
use crate::view::frame::{Completed, FrameContext};
use crate::view::history::HistoryFrame;
use crate::view::post_fx::{PostFx, Responsive, TAA_MIP_BIAS};
use crate::view::targets::Sizes;

#[derive(Default)]
pub(crate) struct Antialiasing {
    /// Present while FSR3 is chosen and its context runs on this device.
    fsr: Option<fsr::Fsr>,
    stability: stability::Stability,
    /// Why FSR3 could not run; it is not retried.
    error: Option<String>,
    selected: bool,
    /// FSR3 failed this frame and stopped.
    failed: bool,
}

impl Antialiasing {
    pub fn fsr_running(&self) -> bool {
        self.fsr.is_some()
    }

    pub fn error(&self) -> Option<&str> {
        self.selected.then_some(self.error.as_deref()).flatten()
    }

    /// Recreate the context on output-size or render-size changes, the last a
    /// change of quality: its maximum render size is the render size. Once
    /// failed, FSR3 stays unavailable for this view. Returns the render size
    /// and whether the context was dropped or made.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        scene_size: [u32; 2],
        selection: Option<FsrQuality>,
    ) -> ([u32; 2], bool) {
        self.selected = selection.is_some();
        let Some(quality) = selection.filter(|_| self.error.is_none()) else {
            let dropped = self.fsr.take().is_some();
            if dropped {
                self.stability.release();
            }
            return (scene_size, dropped);
        };
        let render_size = fsr::render_size(scene_size, quality);
        let mut restarted = false;
        if self
            .fsr
            .as_ref()
            .is_none_or(|fsr| fsr.display_size() != scene_size || fsr.render_size() != render_size)
        {
            self.fsr = None;
            self.stability.release();
            restarted = true;
            match fsr::Fsr::new(device, scene_size, render_size) {
                Ok(fsr) => self.fsr = Some(fsr),
                Err(error) => {
                    self.error = Some(error);
                    return (scene_size, restarted);
                }
            }
        }
        (render_size, restarted)
    }

    /// Before the frame's geometry, after the lent post-effect context's
    /// `prepare` returned `context_jitter`: the jitter and mip bias of the
    /// temporal antialiasing that runs, if any. TAA's jitter is the
    /// context's, at Hydrogent's mip bias. FSR decides whether its history
    /// continues and jitters at AMD's mip bias; the context's camera records
    /// that jitter.
    pub fn prepare(
        &mut self,
        effective: &Effective,
        sizes: Sizes,
        history: HistoryFrame,
        post_fx: Option<&mut PostFx>,
        (context_jitter, planning): (Option<[f32; 2]>, bool),
    ) -> Option<Jitter> {
        if effective.taa {
            Some(Jitter {
                ndc: context_jitter.expect("TAA runs in the post-effect context"),
                mip_bias: TAA_MIP_BIAS,
            })
        } else if effective.fsr {
            let upscaler = self.fsr.as_mut().unwrap();
            let jitter = Jitter {
                ndc: upscaler.prepare(sizes.render, history.valid, planning),
                mip_bias: fsr::mip_bias(sizes.render, sizes.scene),
            };
            if let Some(post_fx) = post_fx {
                post_fx.set_jitter(jitter.ndc);
            }
            Some(jitter)
        } else {
            None
        }
    }

    /// Settles the last render's FSR history: see `Fsr::settle`.
    pub fn settle(&mut self, finished: bool) {
        if let Some(fsr) = &mut self.fsr {
            fsr.settle(finished);
        }
    }

    /// TAA or FSR of the composite, the complete linear HDR frame, which
    /// `exposure` exposes. Returns where the completed scene is: the
    /// composite when neither ran, or FSR failed.
    pub fn encode(
        &mut self,
        ctx: &mut FrameContext<'_>,
        post_fx: Option<&mut PostFx>,
        exposure: &wgpu::Texture,
    ) -> Completed {
        if !ctx.compiler.planning() && !ctx.effective.fsr && !ctx.effective.taa {
            // SharedTargets releases the masks here. Keep the colours in
            // case this frame is abandoned before settling history.
            self.stability.forget_masks();
        }
        let color = &ctx.targets.composite;
        if ctx.effective.taa {
            let post_fx = post_fx.unwrap();
            post_fx.temporal_anti_aliasing(
                ctx.device,
                ctx.queue,
                ctx.encoder,
                color,
                (ctx.surface.depth, &ctx.targets.motion),
                // What changed since the last submitted frame without a
                // motion vector that no footprint marks (M-9), and material
                // groups the frame's mask switched (F-10). Camera motion is
                // `PostFx::begin`'s; footprints reach it through the masks.
                ctx.scene.rigid_objects_changed() || ctx.history.visibility_changed,
                Responsive {
                    masks: ctx.targets.temporal_masks(),
                },
                ctx.timing,
            );
            Completed::Taa
        } else if ctx.effective.fsr {
            // A planning pass leaves FSR alone: AMD's context advances its
            // frame state where a dispatch is recorded and cannot take it
            // back (`Fsr::settle`), so one recorded here would end the
            // view's accumulation and shift its jitter sequence.
            let upscaler = self.fsr.as_mut().unwrap();
            if ctx.compiler.planning() {
                self.stability.encode(ctx, upscaler, exposure);
                return Completed::Fsr;
            }
            // FSR upscales the same linear HDR frame (AMD's FSR placement).
            let inputs = fsr::Inputs {
                color,
                depth: ctx.surface.depth,
                motion: &ctx.targets.motion,
                masks: ctx.targets.temporal_masks(),
                projection: glam::Mat4::from_cols_array_2d(&ctx.values.view.projection),
                frame_time_ms: ctx.input.frame_time_ms,
                exposure,
            };
            match upscaler.dispatch(ctx.device, ctx.encoder, &inputs, ctx.timing) {
                Ok(()) => {
                    self.stability.encode(ctx, upscaler, exposure);
                    Completed::Fsr
                }
                // TAA, the antialiasing in effect without FSR, takes over.
                Err(error) => {
                    self.error = Some(error);
                    self.fsr = None;
                    self.stability.release();
                    self.failed = true;
                    Completed::Composite
                }
            }
        } else {
            Completed::Composite
        }
    }

    /// Whether FSR failed and stopped since the last call.
    pub fn take_failure(&mut self) -> bool {
        std::mem::take(&mut self.failed)
    }

    /// FSR's output of the last successful frame.
    pub fn output(&self) -> &wgpu::TextureView {
        self.stability
            .output()
            .unwrap_or_else(|| self.fsr.as_ref().expect("FSR ran").output())
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn fsr(&self) -> Option<&fsr::Fsr> {
        self.fsr.as_ref()
    }
}
