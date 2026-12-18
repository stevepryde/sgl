//! An offline frame is a sequence of attempts on a dedicated scene. Only
//! the final attempt commits. Never open an interactive frame or borrow
//! the interactive renderer's probes, GPU mirrors, views or pipelines.
use super::{Compilation, Renderer, View, ViewError, ViewFrame, ViewOutput, frame};
use crate::readback::{HdrFrame, ReadbackError};
use crate::settings::Settings;
use crate::stages::accumulate::Accumulation;
use crate::timing::GpuTiming;
use crate::{CaptureRequest, CaptureSample, FrameInput, Scene};

// Limit outstanding command buffers between GPU waits on long shots and warmups.
const SUBMISSION_BATCH: usize = 4;

/// Reusable offline view. Move a dedicated scene here, or create a fresh
/// one and populate it through [Self::scene]. Drop to end capture.
pub struct CaptureSession {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    scene: Scene,
    view: View,
    settings: Settings,
    stage: Accumulation,
    #[cfg(target_arch = "wasm32")]
    pace: Pacing,
}

// Held across WebGPU waits. A submitted sample can already have overwritten
// committed probe storage, even though the frame metadata is still pending.
struct CaptureAttempt<'a> {
    renderer: &'a mut Renderer,
    submitted: bool,
}

impl Drop for CaptureAttempt<'_> {
    fn drop(&mut self) {
        if self.submitted {
            self.renderer.shared.dynamic_gi.abandon_capture();
        }
    }
}

/// A warmup failed before submitting the affected step.
#[derive(Debug)]
pub enum WarmupError<E> {
    /// Preview dimensions were zero or exceeded the device's 2D texture limit.
    InvalidSize([u32; 2]),
    /// The game stopped evaluation.
    Evaluate(E),
}

impl<E: std::fmt::Display> std::fmt::Display for WarmupError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSize(size) => write!(
                f,
                "warmup needs nonzero dimensions within device limits, got {size:?}"
            ),
            Self::Evaluate(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for WarmupError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSize(_) => None,
            Self::Evaluate(error) => Some(error),
        }
    }
}

// Keep restoration live across WebGPU waits, including cancellation.
struct Preview<'a> {
    session: &'a mut CaptureSession,
    original: [u32; 2],
}

impl Drop for Preview<'_> {
    fn drop(&mut self) {
        self.session.resize(self.original);
    }
}

impl CaptureSession {
    /// As [View::new], with full-resolution sampling replacing AA, motion
    /// blur and occlusion reuse. Use a separate scene for interactive play.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: Scene,
        format: wgpu::TextureFormat,
        size: [u32; 2],
        settings: &Settings,
    ) -> Result<Self, ViewError> {
        let renderer = Renderer::new(device);
        let settings = CaptureRequest::settings(None, *settings);
        let view = View::new(&renderer, device, queue, format, size, 1., &settings)?;
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            renderer,
            scene,
            view,
            settings,
            stage: Accumulation::new(device, size),
            #[cfg(target_arch = "wasm32")]
            pace: Default::default(),
        })
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn test_froxels(&self) -> &wgpu::TextureView {
        self.view.fog.test_volumes()[0]
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn test_probes(&self) -> &wgpu::Texture {
        self.renderer.shared.dynamic_gi.probes().texture()
    }

    /// Edit the private scene between output frames.
    pub fn scene(&mut self) -> &mut Scene {
        &mut self.scene
    }

    /// Change output size between requests, releasing replaced targets.
    pub fn resize(&mut self, size: [u32; 2]) {
        if self.view.sizes.output != size {
            self.view.resize(&self.device, size, 1., &self.settings);
            self.stage.resize(&self.device, size);
        }
    }

    /// Settle dynamic GI and persistent simulations before recording. Each
    /// time in seconds is one complete single-sample frame, in slice order.
    /// The temporary output uses the session format. Empty input does nothing.
    ///
    /// Both preview dimensions must be nonzero for a nonempty run. On return
    /// or cancellation the previous size is restored. Completed steps and
    /// callback edits remain in the private scene.
    pub async fn warmup<E>(
        &mut self,
        times: &[f64],
        preview_size: [u32; 2],
        mut evaluate: impl FnMut(&mut Scene, CaptureSample) -> Result<FrameInput, E>,
    ) -> Result<(), WarmupError<E>> {
        if times.is_empty() {
            return Ok(());
        }
        let max_dim = self.device.limits().max_texture_dimension_2d;
        if preview_size.contains(&0) || preview_size[0] > max_dim || preview_size[1] > max_dim {
            return Err(WarmupError::InvalidSize(preview_size));
        }
        let output = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("capture warmup"),
                size: wgpu::Extent3d {
                    width: preview_size[0],
                    height: preview_size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.view.output_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let preview = Preview {
            original: self.view.sizes.output,
            session: self,
        };
        preview.session.resize(preview_size);
        for (index, &seconds) in times.iter().enumerate() {
            let step = CaptureRequest::still(index as u64, seconds, std::num::NonZeroU16::MIN);
            preview
                .session
                .capture(step, &output, None, &mut evaluate)
                .await
                .map_err(WarmupError::Evaluate)?;
            if (index + 1).is_multiple_of(SUBMISSION_BATCH) && index + 1 < times.len() {
                #[cfg(not(target_arch = "wasm32"))]
                wait(&preview.session.device);
                #[cfg(target_arch = "wasm32")]
                wait(&preview.session.queue, &mut preview.session.pace).await;
            }
        }
        Ok(())
    }

    /// Plan the same scene and display passes as a finished sample.
    /// Run jobs as for [Renderer::compile]. Newly revealed content can
    /// request additional variants, just as on an interactive frame.
    pub fn compile(
        &mut self,
        request: CaptureRequest,
        input: FrameInput,
        output: &wgpu::TextureView,
    ) -> Compilation {
        let settings = CaptureRequest::settings(request.aperture, self.settings);
        let (input, mut phase) = request.prepare(request.sample(0), input, self.view.sizes.render);
        // Reach both the first sample's GI update and the display chain.
        phase.last = true;
        self.renderer.compile_frame(
            &self.device,
            &self.queue,
            &mut self.scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(output),
                timing: None,
            }],
            Some((phase, &mut self.stage)),
        )
    }

    /// Evaluate one scene state at each requested time. Return an error to
    /// cancel before that draw. Only the last submission touches `output`
    /// and commits a frame. The callback's scene edits remain private.
    ///
    /// Step game simulation or enqueue per-frame GPU work only on
    /// `sample.is_first()`, or evaluate directly at `sample.seconds`. GI is
    /// updated on the first sample and shared across the shutter. SGL commits
    /// persistent state (WaterField, ParticlePool and dynamic GI) once, after
    /// submitting `sample.is_last()`. A single sample satisfies both tests.
    ///
    /// Timings cover the final sample (including `capture resolve`) so large
    /// shots and reflected views stay within the 128-pass timestamp window.
    /// Dropping the future or cancelling after a GI submission restarts the
    /// private probes.
    /// Hold GI placement, exposure and the post look fixed. The last
    /// sample supplies depth, selection and HDR effect inputs. Start a new
    /// request at a cut. The camera must be perspective for an aperture.
    /// Native callers can use `pollster::block_on`. WebGPU yields between
    /// batches so outstanding submissions stay bounded on long shots.
    pub async fn capture<E>(
        &mut self,
        request: CaptureRequest,
        output: &wgpu::TextureView,
        timing: Option<&GpuTiming>,
        mut evaluate: impl FnMut(&mut Scene, CaptureSample) -> Result<FrameInput, E>,
    ) -> Result<CapturedFrame<'_>, E> {
        let settings = CaptureRequest::settings(request.aperture, self.settings);
        let device = &self.device;
        let queue = &self.queue;
        let mut shot = CaptureAttempt {
            renderer: &mut self.renderer,
            submitted: false,
        };
        for index in 0..u32::from(request.samples.get()) {
            let sample = request.sample(index);
            let input = evaluate(&mut self.scene, sample);
            self.scene.instances.discard_capture_shader_edits();
            let (input, phase) = request.prepare(sample, input?, self.view.sizes.render);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("capture sample"),
            });
            let finished = shot.renderer.unheld_flag();
            let attempt = frame::render(
                &mut shot.renderer.shared,
                (device, queue, &mut encoder),
                &mut self.scene,
                &mut [ViewFrame {
                    view: &mut self.view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(output),
                    timing: timing.filter(|_| phase.last),
                }],
                &finished,
                Some((phase, &mut self.stage)),
            );
            queue.submit([encoder.finish()]);
            shot.submitted = true;
            if phase.last {
                shot.renderer.rendered = Some((attempt, finished));
                shot.renderer.finish_frame(&mut self.scene);
                shot.submitted = false;
            } else if (index as usize + 1).is_multiple_of(SUBMISSION_BATCH) {
                // Bound in-flight command buffers as well as the running mean.
                #[cfg(not(target_arch = "wasm32"))]
                wait(device);
                #[cfg(target_arch = "wasm32")]
                wait(queue, &mut self.pace).await;
            }
        }
        Ok(CapturedFrame {
            device,
            queue,
            hdr: &self.stage.resolved,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn wait(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("capture GPU wait");
}

#[cfg(target_arch = "wasm32")]
type Pacing = std::sync::Arc<std::sync::Mutex<(bool, Option<std::task::Waker>)>>;

#[cfg(target_arch = "wasm32")]
async fn wait(queue: &wgpu::Queue, state: &mut Pacing) {
    use std::sync::Arc;
    use std::task::Poll;
    // An abandoned future may still have a callback in flight. Reuse
    // the session's signal only once the previous callback has let go.
    if let Some(slot) = Arc::get_mut(state) {
        *slot.get_mut().unwrap() = (false, None);
    } else {
        *state = Default::default();
    }
    let handler = state.clone();
    queue.on_submitted_work_done(move || {
        let wake = {
            let mut inner = handler.lock().unwrap();
            inner.0 = true;
            inner.1.take()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
    });
    std::future::poll_fn(|cx| {
        let mut inner = state.lock().unwrap();
        if inner.0 {
            return Poll::Ready(());
        }
        inner.1 = Some(cx.waker().clone());
        Poll::Pending
    })
    .await
}

/// Borrowed until the next use of the session. No readback is implicit.
pub struct CapturedFrame<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    hdr: &'a wgpu::TextureView,
}

impl CapturedFrame<'_> {
    /// Scene-linear RGBA16F before the HDR effect or display processing.
    pub fn hdr(&self) -> &wgpu::TextureView {
        self.hdr
    }

    /// Read only on request, on native or browser WebGPU.
    pub async fn read_hdr_async(&self) -> Result<HdrFrame, ReadbackError> {
        crate::readback::read_hdr(self.device, self.queue, self.hdr.texture()).await
    }

    /// Blocking native form of [Self::read_hdr_async].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_hdr(&self) -> Result<HdrFrame, ReadbackError> {
        pollster::block_on(self.read_hdr_async())
    }
}
