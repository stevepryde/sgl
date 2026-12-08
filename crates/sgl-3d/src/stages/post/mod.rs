//! Post: bloom's chain, whose first downsample weighs the scene as the
//! frame's exposure shows it, then local exposure's base where the frame
//! asks for it (`local_exposure`), then tone mapping, which mixes the
//! chain's mip 0 into the scene as it reads it (bloom's composite, D-175),
//! with the frame's exposure, local exposure and colour grading, dithered
//! to the output; where SMAA runs (or stands in for TAA
//! that did not run), tone mapping at the scene size, then SMAA, whose
//! blend writes the output, dithered, where the scene is at its size and
//! nothing follows; else the antialiased scene resampled and dithered to
//! the output. Opt-in spatial
//! upscaling reconstructs a smaller scene with AMD FSR1 EASU, in the final
//! pass where nothing sharpens it. Where sharpening is in effect, the final
//! pass, which writes the output transfer and the dither, runs AMD's RCAS
//! over the display-referred image at the output size, whichever
//! antialiasing completed the frame: over EASU's output, SMAA's at the
//! output size, SMAA's on a smaller scene sampled at the output's pixels,
//! or an output-size target the scene is tone mapped into. It keeps no
//! history.
//!
//! Reads: the completed scene at the scene size, focused and motion-blurred
//! where depth of field and motion blur ran (`stages::depth_of_field`,
//! `stages::motion_blur`), within `shading::SCENE_COLOR`'s bound
//! (`inputs`), which antialiasing completed it (`Completed`), and the
//! frame's exposure (`stages::exposure`).
//! Writes: its own bloom chain, local exposure's grid and base while it
//! runs, SMAA, tone-mapped scene,
//! antialiased and tone-mapped targets, EASU's output-size target where RCAS
//! sharpens it, the sharpening input, and the output. The diagnostic output-size
//! tone-mapped target exists only while capture is enabled, and holds the
//! final image, sharpened where sharpening runs, undithered. The tone-mapped
//! scene and SMAA's edge, mask
//! and weight targets are made the first frame SMAA runs at the scene size,
//! and the antialiased scene the first frame a pass after SMAA reads it (a
//! resample to another size, EASU, RCAS or the diagnostics capture); SMAA's
//! own are released when it stops.
//! The output-size sharpening input is made the first frame that sharpens
//! without SMAA or EASU, and released the first that does not.
//! Honours: bloom (and the frame's authored bloom parameters, and the
//! effective sizing's bloom targets), the frame's local exposure and colour
//! grading, the
//! antialiasing in effect and SMAA's quality, spatial upscaling, the
//! sharpness, the bloom and SMAA diagnostics layers and the diagnostics
//! tone-map capture.
//! Timing groups: `bloom`, `local exposure`, `SMAA`, `tone map`, `spatial
//! upscale`, `sharpening`. `tone map` includes bloom's composite and local
//! exposure's lookup. While SMAA runs and is not the last pass, `tone map`
//! also times the resample after
//! it, so its passes are not consecutive; the group sums them. `spatial
//! upscale` times EASU, in the final pass where it runs there; `sharpening`
//! times the final pass where it runs RCAS, and `tone map` the final pass
//! otherwise.
pub(crate) mod bloom;
pub(crate) mod fsr1;
pub(crate) mod inputs;
pub(crate) mod local_exposure;
mod output;
pub(crate) mod smaa;
pub(crate) mod tone_map;
pub(crate) use output::Output;

use crate::settings::{Antialiasing, SmaaQuality};
use crate::shading::gbuffer::COLOR as HDR;
use crate::view::compile::Compiler;
use crate::view::effective::Effective;
use crate::view::frame::{Completed, FrameContext};
use crate::view::targets::{Sizes, target};

/// What post does with one completed scene.
#[derive(Clone, Copy, Debug)]
struct Presentation {
    bloom: bool,
    /// SMAA antialiases the scene, at this preset.
    smaa: Option<SmaaQuality>,
    /// Tone mapping writes the tone-mapped target, which is then presented.
    capture: bool,
    spatial: bool,
    /// RCAS sharpens the final image at this sharpness.
    sharpness: Option<f32>,
}

/// The frame's authored look that post applies.
#[derive(Clone, Copy)]
struct Look<'a> {
    /// The frame's exposure multiplier.
    exposure: &'a wgpu::TextureView,
    bloom: &'a crate::BloomParameters,
    grading: &'a crate::ColorGrading,
    tone_mapping: crate::settings::ToneMapping,
    local_exposure: crate::LocalExposure,
}

/// Tone mapping's scene-size output for SMAA or spatial upscaling, and
/// SMAA's output only while it runs and a pass after it reads one.
struct SmaaTargets {
    /// The tone-mapped scene.
    tone_mapped: wgpu::TextureView,
    antialiased: Option<wgpu::TextureView>,
}

impl SmaaTargets {
    fn new(device: &wgpu::Device, scene: [u32; 2]) -> Self {
        Self {
            tone_mapped: target(device, "tone-mapped scene", scene, HDR),
            antialiased: None,
        }
    }
}

pub(crate) struct Post {
    inputs: inputs::Inputs,
    bloom: bloom::Bloom,
    /// The bloom settings the inputs' uniform holds, once a frame wrote
    /// them.
    blend: Option<bloom::BloomSettings>,
    smaa: smaa::Smaa,
    scene_size: [u32; 2],
    output_size: [u32; 2],
    fsr1: fsr1::Fsr1,
    local_exposure: local_exposure::LocalExposure,
    /// SMAA's targets, from the first frame SMAA runs at `scene_size`.
    smaa_targets: Option<SmaaTargets>,
    /// The display-referred image RCAS reads at the output size, in FSR1's
    /// gamma 2, where neither SMAA nor EASU gives it one.
    sharpening_input: Option<wgpu::TextureView>,
    tone_map: tone_map::ToneMap,
}

impl Post {
    /// Presentation for `sizes`, bloom's targets full size with
    /// `bloom_enabled`.
    pub fn new(device: &wgpu::Device, output: Output, sizes: Sizes, bloom_enabled: bool) -> Self {
        let inputs = inputs::Inputs::new(device);
        Self {
            bloom: bloom::Bloom::new(device, sizes.scene, bloom_enabled),
            blend: None,
            smaa: smaa::Smaa::new(device, sizes.scene[0], sizes.scene[1], output),
            scene_size: sizes.scene,
            output_size: sizes.output,
            fsr1: fsr1::Fsr1::default(),
            local_exposure: local_exposure::LocalExposure::default(),
            smaa_targets: None,
            sharpening_input: None,
            tone_map: tone_map::ToneMap::new(device, &inputs, output, sizes.output),
            inputs,
        }
    }

    /// New targets for `sizes`, bloom's full size with `bloom_targets`.
    pub fn resize(&mut self, device: &wgpu::Device, sizes: Sizes, bloom_targets: bool) {
        self.inputs.forget();
        self.bloom.resize(device, sizes.scene, bloom_targets);
        self.scene_size = sizes.scene;
        self.output_size = sizes.output;
        self.fsr1.release();
        self.local_exposure.release();
        self.smaa_targets = None;
        self.sharpening_input = None;
        self.smaa.forget_inputs();
        self.tone_map.resize(device, sizes.output);
        self.smaa.resize(sizes.scene[0], sizes.scene[1]);
    }

    /// Holds the renderer's SMAA `tables`, before the first frame SMAA may
    /// run (`smaa_may_run`).
    pub fn hold_smaa_tables(&mut self, tables: &smaa::Tables) {
        self.smaa.hold_tables(tables);
    }

    /// Drops cached input groups, which may hold a replaced input's views.
    pub fn forget_inputs(&mut self) {
        self.inputs.forget();
    }

    /// The tone-mapped scene, when diagnostics capture it before presenting.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn tone_mapped(&self) -> &wgpu::TextureView {
        self.tone_map.tone_mapped()
    }

    /// The tone-mapped scene, when the last frame captured it.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn captured_tone_mapped(&self) -> Option<&wgpu::TextureView> {
        self.tone_map.captured()
    }

    /// Bloom, antialiasing and tone mapping of `completed`, the view holding
    /// the scene as `kind`, exposed by `exposure`, into `output`.
    pub fn encode(
        &mut self,
        ctx: &mut FrameContext<'_>,
        completed: &wgpu::TextureView,
        kind: Completed,
        exposure: &wgpu::TextureView,
        output: &wgpu::TextureView,
    ) {
        let presentation = Presentation {
            bloom: ctx.effective.bloom,
            smaa: smaa_resolves(ctx.effective, ctx.sizes, kind)
                .then_some(ctx.effective.smaa_quality),
            capture: ctx.effective.capture_tone_target,
            spatial: spatial_resolves(ctx.effective.upscaling, ctx.sizes, kind),
            sharpness: ctx.effective.sharpness,
        };
        let look = Look {
            exposure,
            bloom: &ctx.input.bloom,
            grading: &ctx.input.color_grading,
            tone_mapping: ctx.effective.tone_mapping,
            local_exposure: ctx.input.local_exposure,
        };
        self.present(
            (ctx.device, ctx.compiler),
            ctx.queue,
            ctx.encoder,
            completed,
            presentation,
            look,
            output,
            ctx.timing,
        );
    }

    /// Bloom, then tone mapping of `completed` to `output`, as
    /// `presentation` asks, with `look`; with SMAA, tone mapping at the scene
    /// size, SMAA, then the result resampled to `output`.
    #[allow(clippy::too_many_arguments)]
    fn present(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        completed: &wgpu::TextureView,
        presentation: Presentation,
        look: Look<'_>,
        output: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        if self.bloom.prepare(device, presentation.bloom) {
            self.inputs.forget();
        }
        // Without bloom, or at intensity 0 where Bevy skips its node, the
        // tone map reads the completed scene alone: a blend of 0.
        let blooms = presentation.bloom && look.bloom.intensity != 0.;
        let blend = if blooms {
            bloom::settings(look.bloom)
        } else {
            bloom::BloomSettings::default()
        };
        if self.blend != Some(blend) {
            crate::counters::write_buffer(
                queue,
                &self.inputs.settings,
                0,
                bytemuck::bytes_of(&blend),
            );
            self.blend = Some(blend);
        }
        if blooms {
            self.bloom.encode(
                (device, compiler),
                encoder,
                &self.inputs,
                completed,
                look.exposure,
                look.bloom,
                timing,
            );
        }
        // Local exposure's base, from the image the tone map is about to
        // read, the completed scene with the frame's bloom, at the frame's
        // exposure.
        let lookup = look.local_exposure.contrasts().and_then(|contrasts| {
            let (grid, base) = self.local_exposure.encode(
                (device, compiler),
                encoder,
                local_exposure::Image {
                    scene: completed,
                    bloom: self.bloom.halo(),
                    blend: &self.inputs.settings,
                    exposure: look.exposure,
                },
                self.scene_size,
                timing,
            )?;
            Some((grid, base, contrasts))
        });
        if lookup.is_none() {
            self.local_exposure.release();
        }
        self.tone_map.set_local_exposure(queue, lookup);
        // SMAA after tone mapping and before the resample to the output, as
        // Godot (`_render_buffers_post_process_and_tonemap`) and Bevy order
        // them: its thresholds are for display colour.
        if presentation.smaa.is_none() {
            self.smaa.release();
        }
        // EASU writes its own target only for RCAS to read; unsharpened, the
        // final pass runs it.
        if !(presentation.spatial && presentation.sharpness.is_some()) && self.fsr1.target_is_held()
        {
            self.inputs.forget();
            self.fsr1.release();
        }
        // RCAS reads EASU's output, or SMAA's, at the output size or
        // sampled at the output's pixels from a smaller scene; else the
        // scene tone mapped into its own input.
        let sharpening_input = presentation.sharpness.is_some()
            && !presentation.spatial
            && presentation.smaa.is_none();
        if !sharpening_input && self.sharpening_input.take().is_some() {
            self.inputs.forget();
        }
        let output_size = self.output_size;
        // RCAS as the final pass, over `input`.
        let sharpen = |input| {
            presentation
                .sharpness
                .map(|sharpness| tone_map::Final::Sharpen { sharpness, input })
        };
        if presentation.smaa.is_none() && !presentation.spatial {
            if self.smaa_targets.take().is_some() {
                self.inputs.forget();
            }
            let Some(last) = sharpen(tone_map::RcasInput::Encoded) else {
                self.tone_map.encode(
                    (device, compiler),
                    queue,
                    encoder,
                    &self.inputs,
                    completed,
                    self.bloom.halo(),
                    look.exposure,
                    look.grading,
                    look.tone_mapping,
                    tone_map::Destination::Output {
                        capture: presentation.capture,
                        output,
                    },
                    timing,
                );
                return;
            };
            let input = self.sharpening_input.get_or_insert_with(|| {
                target(device, "sharpening input", output_size, fsr1::ENCODED)
            });
            self.tone_map.encode(
                (device, compiler),
                queue,
                encoder,
                &self.inputs,
                completed,
                self.bloom.halo(),
                look.exposure,
                look.grading,
                look.tone_mapping,
                tone_map::Destination::Encoded(input),
                timing,
            );
            self.tone_map.present_final(
                (device, compiler),
                queue,
                encoder,
                &self.inputs,
                input,
                self.bloom.halo(),
                presentation.capture,
                last,
                output,
                timing,
            );
            return;
        }
        let scene_size = self.scene_size;
        let targets = self
            .smaa_targets
            .get_or_insert_with(|| SmaaTargets::new(device, scene_size));
        // SMAA's blend is the frame's last pass where the scene is at the
        // output's size and nothing sharpens or captures it: it writes the
        // output, and its own target is neither made nor resampled
        // (D-175).
        let last = presentation.smaa.is_some()
            && scene_size == output_size
            && presentation.sharpness.is_none()
            && !presentation.capture;
        if (presentation.smaa.is_none() || last) && targets.antialiased.take().is_some() {
            self.inputs.forget();
        }
        self.tone_map.encode(
            (device, compiler),
            queue,
            encoder,
            &self.inputs,
            completed,
            self.bloom.halo(),
            look.exposure,
            look.grading,
            look.tone_mapping,
            tone_map::Destination::Intermediate(&targets.tone_mapped),
            timing,
        );
        let scene = if let Some(quality) = presentation.smaa {
            if last {
                self.tone_map.release_capture(&self.inputs);
                self.smaa.encode(
                    (device, compiler),
                    encoder,
                    &targets.tone_mapped,
                    smaa::Destination::Output(output),
                    quality,
                    timing,
                );
                return;
            }
            let antialiased = targets
                .antialiased
                .get_or_insert_with(|| target(device, "antialiased scene", scene_size, HDR));
            self.smaa.encode(
                (device, compiler),
                encoder,
                &targets.tone_mapped,
                smaa::Destination::Linear(antialiased),
                quality,
                timing,
            );
            &*antialiased
        } else {
            &targets.tone_mapped
        };
        let (scene, last) = if presentation.spatial {
            match sharpen(tone_map::RcasInput::Encoded) {
                Some(last) => {
                    let upscaled = self.fsr1.encode(
                        (device, compiler),
                        encoder,
                        &self.inputs,
                        scene,
                        self.bloom.halo(),
                        output_size,
                        timing,
                    );
                    (upscaled, last)
                }
                None => (scene, tone_map::Final::Upscale),
            }
        } else {
            let input = if scene_size == output_size {
                tone_map::RcasInput::Display
            } else {
                tone_map::RcasInput::Resampled
            };
            (scene, sharpen(input).unwrap_or(tone_map::Final::Resample))
        };
        self.tone_map.present_final(
            (device, compiler),
            queue,
            encoder,
            &self.inputs,
            scene,
            self.bloom.halo(),
            presentation.capture,
            last,
            output,
            timing,
        );
    }
}

/// Spatial upscaling fills only the scene-to-output gap, never FSR's
/// render-to-scene gap (including a failed FSR dispatch).
fn spatial_resolves(
    choice: crate::settings::Upscaling,
    sizes: Sizes,
    completed: Completed,
) -> bool {
    choice == crate::settings::Upscaling::On
        && (sizes.render == sizes.scene || completed == Completed::Fsr)
        && sizes.scene[0] <= sizes.output[0]
        && sizes.scene[1] <= sizes.output[1]
        && sizes.scene != sizes.output
}

/// Whether SMAA antialiases the scene `completed` holds: SMAA is in effect,
/// or it stands in for TAA that did not run, which is TAA in effect that
/// cannot run with this camera or diagnostics layer, or TAA replacing FSR
/// that failed this frame. A frame FSR did not upscale is otherwise
/// presented as it is, as is any frame not at the scene size.
fn smaa_resolves(effective: &Effective, sizes: Sizes, completed: Completed) -> bool {
    smaa_may_run(effective, sizes)
        && match effective.antialiasing {
            Antialiasing::Taa => completed != Completed::Taa,
            Antialiasing::Fsr3 => completed != Completed::Fsr,
            _ => true,
        }
}

/// Whether SMAA may run in a frame of `effective` at `sizes`, before its
/// stages complete it (`smaa_resolves`): chosen; in place of TAA that
/// cannot run; or in place of FSR that runs, should its dispatch fail.
pub(crate) fn smaa_may_run(effective: &Effective, sizes: Sizes) -> bool {
    let antialiasing = match effective.antialiasing {
        Antialiasing::Smaa => true,
        Antialiasing::Taa => !effective.taa,
        Antialiasing::Fsr3 => effective.fsr,
        _ => false,
    };
    antialiasing && effective.smaa && sizes.render == sizes.scene
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
