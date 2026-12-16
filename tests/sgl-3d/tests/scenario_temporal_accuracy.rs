//! Deterministic HDR edge experiment. SGL_SCENARIO_DUMP saves the frame
//! measurements. The input oracle is point sampling at the projected
//! jitter. The output reference is the area integral of the original
//! geometry, independent of the samples, reconstruction and AA algorithm.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::{Pose, View},
    image::Image,
    rig::{Dump, HALF_STEP, Rig, Shape},
    temporal::{DEPTH, HOLD, VIEW, device, sdr},
};
use sgl_3d::{
    diagnostics::DiagnosticTarget,
    glam::{Vec2, Vec3},
    settings::{Antialiasing, FsrQuality},
};

#[test]
fn taa_wire() {
    measure(Antialiasing::Taa, WIRE);
}
#[test]
fn taa_sparse() {
    measure(Antialiasing::Taa, SPARSE);
}
#[test]
fn taa_slat() {
    measure(Antialiasing::Taa, SLAT);
}
#[test]
fn fsr_quality_wire() {
    measure(Antialiasing::Fsr3, WIRE);
}
#[test]
fn fsr_quality_slat() {
    measure(Antialiasing::Fsr3, SLAT);
}

// These are explicit reproductions of the open defect. They run the
// entire script before reporting all three independent failure modes.
#[derive(Default, Debug)]
struct Accuracy {
    worst_step: f32,
    display: DisplayChange,
    worst_width_error_px: f32,
    worst_departure: f32,
}

// A single large step could be a fade. At each fixed pixel and channel,
// measure a rise AND a fall in each complete cycle, including the wrap.
// Separately compare like phases, since a repeating pattern can have
// perfectly stable phase history and still be visibly flickering.
#[derive(Default, Debug)]
struct DisplayChange {
    step: u8,
    repeated_swing: u8,
    phase_drift: u8,
}

impl DisplayChange {
    fn settled(&self) -> bool {
        self.repeated_swing == 0 && self.phase_drift == 0
    }
}

#[derive(Default)]
struct DisplaySteps {
    frames: Vec<Vec<u8>>,
    peak: u8,
}

impl DisplaySteps {
    fn record(&mut self, frame: Vec<u8>) -> u8 {
        let step = self.frames.last().map_or(0, |prev| {
            prev.chunks_exact(4)
                .zip(frame.chunks_exact(4))
                .flat_map(|(a, b)| (0..3).map(move |c| a[c].abs_diff(b[c])))
                .max()
                .unwrap()
        });
        self.peak = self.peak.max(step);
        self.frames.push(frame);
        step
    }

    fn measure(&self, cycle: u32) -> DisplayChange {
        let period = cycle as usize;
        let mut result = DisplayChange {
            step: self.peak,
            ..Default::default()
        };
        assert_eq!(self.frames.len(), 2 * period + 1);
        for i in (0..self.frames[0].len()).filter(|i| i % 4 != 3) {
            let mut repeated = u8::MAX;
            for start in [0, period] {
                let mut low = self.frames[start][i];
                let mut high = low;
                let (mut rise, mut fall) = (0, 0);
                for t in start + 1..=start + period {
                    let v = self.frames[t][i];
                    rise = rise.max(v.saturating_sub(low));
                    fall = fall.max(high.saturating_sub(v));
                    low = low.min(v);
                    high = high.max(v);
                }
                repeated = repeated.min(rise).min(fall);
            }
            result.repeated_swing = result.repeated_swing.max(repeated);
            for t in period..=2 * period {
                result.phase_drift = result
                    .phase_drift
                    .max(self.frames[t][i].abs_diff(self.frames[t - period][i]));
            }
        }
        result
    }
}

// With the same worst step, a monotone fade and a repeating pulse
// have opposite diagnoses. A one-off excursion in either cycle must
// not count as recurring, even if another channel pulses in the other.
#[test]
fn separate_fades_from_repeating_pulses() {
    let measure = |red: [u8; 5], separate: bool| {
        let mut display = DisplaySteps::default();
        for (i, r) in red.into_iter().enumerate() {
            display.record(vec![
                r,
                if separate && i == 1 { 255 } else { 0 },
                if separate && i == 3 { 255 } else { 0 },
                0,
            ]);
        }
        display.measure(2)
    };
    let fade = measure([0, 50, 100, 150, 200], false);
    let pulse = measure([50, 0, 50, 0, 50], false);
    assert_eq!(
        (fade.step, fade.repeated_swing, fade.phase_drift),
        (50, 0, 100)
    );
    assert_eq!(
        (pulse.step, pulse.repeated_swing, pulse.phase_drift),
        (50, 50, 0)
    );
    assert_eq!(measure([0; 5], true).repeated_swing, 0);
}

fn require_convergence(method: Antialiasing, strip: Strip) {
    let Some(result) = measure(method, strip) else {
        return;
    };
    // The exact display-space target is no modulation. At most one
    // native 16-phase sample of area error, or one render sample at
    // Quality's 1.5x scale over 18 phases. A departed signal may differ
    // from the uniform wall only by the two binary16 stores.
    let one_sample = if method == Antialiasing::Taa {
        1. / 16.
    } else {
        1.5 / 18.
    };
    assert!(
        result.display.settled()
            && result.worst_width_error_px <= one_sample
            && result.worst_departure <= 2. * HALF_STEP * sdr(strip.3),
        "{method:?} {}: {result:?}",
        strip.0
    );
}

#[test]
#[ignore = "open #1138: exact convergence on a bright subpixel wire"]
fn taa_convergence() {
    require_convergence(Antialiasing::Taa, WIRE);
}
#[test]
#[ignore = "open #1138: gaps of three or more jitter phases"]
fn taa_sparse_convergence() {
    require_convergence(Antialiasing::Taa, SPARSE);
}
#[test]
#[ignore = "open #1138: exact convergence and departure at Quality"]
fn fsr_quality_convergence() {
    require_convergence(Antialiasing::Fsr3, WIRE);
}
#[test]
#[ignore = "open #1138: dark occluder on an HDR background"]
fn fsr_quality_dark_convergence() {
    require_convergence(Antialiasing::Fsr3, SLAT);
}

type Strip = (&'static str, f32, f32, f32);
const SPARSE: Strip = ("sparse", 0.25, LIGHT, DARK);
const WIRE: Strip = ("wire", 0.75, LIGHT, DARK);
const SLAT: Strip = ("slat", 1., DARK, LIGHT);
const LIGHT: f32 = 4.;
const DARK: f32 = 1. / 64.;
const LENS: View = View {
    size: [192, 12],
    ..VIEW
};

// Each of 16 cells contains one strip spanning the full height.
// The 1/64 offset avoids exact ties on raster sample centres.
fn left(cell: u32) -> f32 {
    (12 * cell + 5) as f32 + cell as f32 / 16. + 1. / 64.
}

// AMD SDK 1.1.4 ffx_fsr3upscaler_upsample.h, initial HDR sample:
// normalized Gaussian about the output centre. The vertical weights
// cancel on an extruded strip. Compute the line integral in f64 from
// the geometry, without reading the GPU input or its kernel weights.
fn initial_fsr(x: u32, width: f32, fg: f32, bg: f32) -> f32 {
    let centre = (f64::from(x) + 0.5) / 1.5;
    let mut light = 0.;
    let mut total = 0.;
    for sx in 0..128 {
        let d = (f64::from(sx) + 0.5) - centre;
        if d <= -1.5 || d > 1.5 {
            continue;
        }
        let u = (sx as f32 + 0.5) * 1.5;
        let in_strip = (0.0..width).contains(&(u - left(sx / 8)));
        let weight = (-2.3 * d * d).exp();
        let c = f64::from(if in_strip { fg } else { bg });
        light += weight * c / (1. + c);
        total += weight;
    }
    (light / total) as f32
}

// Project the continuous strip onto the independent sample lattice,
// integrating the radius-one Blackman-Harris window in double precision.
// This gives the finite-sample answer, distinct from ideal box coverage.
// A biased or displaced blur can conserve width and still fail here.
fn taa_samples((_, width, fg, bg): Strip) -> [[f64; 192]; 16] {
    let mut samples = [[0.; 192]; 16];
    let bounded = |v: f32| f64::from(v) / (1. + f64::from(v));
    for n in 1..=16u32 {
        let jx = f64::from(n.reverse_bits()) / 4294967296. - 0.5;
        let jy = 0.5 - f64::from((n % 3) * 9 + (n / 3 % 3) * 3 + n / 9) / 27.;
        // Marginalize the circular window in Y. The strip's radiance
        // does not depend on the vertical coordinate.
        let columns = [-1., 0., 1.].map(|x| {
            [-1., 0., 1.]
                .into_iter()
                .map(|y| {
                    let radius = (x - jx).hypot(y - jy);
                    if radius >= 1. {
                        return 0.;
                    }
                    let theta = std::f64::consts::PI * radius;
                    0.35875
                        + 0.48829 * theta.cos()
                        + 0.14128 * (2. * theta).cos()
                        + 0.01168 * (3. * theta).cos()
                })
                .sum::<f64>()
        });
        let norm: f64 = columns.iter().sum();
        for (x, out) in samples[n as usize - 1].iter_mut().enumerate() {
            let u = x as f64 + 0.5 - jx - f64::from(left(x as u32 / 12));
            let covered: f64 = columns
                .iter()
                .enumerate()
                .filter(|(i, _)| (0.0..f64::from(width)).contains(&(u + *i as f64 - 1.)))
                .map(|(_, w)| w)
                .sum();
            *out = bounded(bg) + covered / norm * (bounded(fg) - bounded(bg));
        }
    }
    samples
}

// Independent controls for the same periodic input. The unclipped
// exponential filter has an exact periodic steady state, obtained by
// summing the geometric series over all *earlier cycles*. It generally
// oscillates even when the camera and scene are constant. These are
// reference signals, not a copy of the adaptive resolve or a tolerance.
fn controls(strip: Strip, dump: &Dump) {
    let samples = taa_samples(strip);
    let mut previous = [0.; 192];
    let mut peak = 0f64;
    // Resting confidence in the temporal history register.
    let retention = 0.964_f64;
    let norm = (1. - retention) / (1. - retention.powi(16));
    let mean: [f32; 192] =
        std::array::from_fn(|x| (samples.iter().map(|v| v[x]).sum::<f64>() / 16.) as f32);
    dump.floats("phase-mean", &mean);
    for t in 0usize..=16 {
        let phase = t % 16;
        let reference: [f64; 192] = std::array::from_fn(|x| {
            (0..16)
                .map(|lag| samples[(phase + 16 - lag) % 16][x] * retention.powi(lag as i32) * norm)
                .sum()
        });
        if t > 0 {
            for (a, b) in reference.iter().zip(previous) {
                peak = peak.max((a - b).abs());
            }
            dump.floats(
                &format!("phase-{phase:02}-ema"),
                &reference.map(|v| v as f32),
            );
        }
        previous = reference;
    }
    eprintln!("Taa {} unclipped exponential max step {peak:.7}", strip.0);
}

// The integral over one cell divided by contrast is its apparent
// strip width. The centroids of all cells should follow a two-pixel
// pan even when edge errors of opposite signs cancel in the integral.
fn check_rows(
    image: &Image,
    ideal: &[f32; 192],
    strip: Strip,
    frame: u32,
    pan: f32,
    steady: bool,
    report: &mut Accuracy,
) {
    let (name, width, fg, bg) = strip;
    let contrast = sdr(fg) - sdr(bg);
    let single_error: f32 = ideal
        .iter()
        .enumerate()
        .map(|(x, &v)| {
            let u = x as f32 + 0.5 + pan - left(x as u32 / 12);
            let c = if (0.0..width).contains(&u) { fg } else { bg };
            (sdr(c) - v).powi(2)
        })
        .sum();
    for (y, row) in image.texels.chunks_exact(192).enumerate() {
        for channel in 0..3 {
            let mut energy = 0.;
            let mut moment = 0.;
            let mut error = 0.;
            for (cell, columns) in row.chunks_exact(12).enumerate() {
                let mut area = 0.;
                for (x, pixel) in columns.iter().enumerate() {
                    let v = sdr(pixel[channel]);
                    let fraction = (v - sdr(bg)) / contrast;
                    area += fraction;
                    moment += fraction * (x as f32 + 0.5);
                    error += (v - ideal[12 * cell + x]).powi(2);
                }
                energy += area;
                if steady {
                    report.worst_width_error_px =
                        report.worst_width_error_px.max((area - width).abs());
                }
            }
            if steady {
                assert!(
                    error < single_error,
                    "{name} frame {frame} row {y} channel {channel}: squared error {error} vs centre sample {single_error}"
                );
            } else {
                let centre = (left(0) + left(15) - 15. * 12. + width) * 0.5;
                let observed = moment / energy;
                assert!(
                    (observed - (centre - pan)).abs() < pan * 0.5,
                    "{name} frame {frame} row {y} channel {channel}: centroid {observed} nearer frozen {centre} than moving {}",
                    centre - pan
                );
            }
        }
    }
}

// Check the rendering inputs before any temporal filter can hide a
// wrong raster phase, parallax sign or foreground/background assignment.
struct Sample {
    method: Antialiasing,
    frame: u32,
    pan: f32,
    travel: f32,
    visible: bool,
}

fn inputs(rig: &Rig, (name, width, fg, bg): Strip, sample: Sample) -> (Image, Image, Image) {
    let Sample {
        method,
        frame,
        pan,
        travel,
        visible,
    } = sample;
    let render = rig.views[0].view.render_size();
    assert_eq!(
        render,
        if method == Antialiasing::Taa {
            LENS.size
        } else {
            [128, 8]
        }
    );
    let [render_width, _] = render;
    let scale = 192. / render_width as f32;
    let jitter = screen_jitter(method, frame).x;
    let source = rig.read(DiagnosticTarget::Composite);
    let motion = rig.read(DiagnosticTarget::Motion);
    let depth = rig.read(DiagnosticTarget::Depth);
    assert_eq!(source.size, render);
    assert_eq!(motion.size, source.size);
    assert_eq!(depth.size, source.size);

    for (i, colour) in source.texels.iter().enumerate() {
        let x = i as u32 % render_width;
        let u = (x as f32 + 0.5 - jitter) * scale + pan;
        let dx = u - left((u / 12.).floor() as u32);
        let expected = if visible && (0.0..width).contains(&dx) {
            fg
        } else {
            bg
        };
        // The wall is twice as far away. Camera translation produces
        // pure horizontal parallax and never changes view depth.
        let dx_px = if expected == bg {
            -0.5 * travel
        } else {
            -travel
        };
        let z = LENS.near / if expected == bg { 2. * DEPTH } else { DEPTH };
        // Infinite reverse Z. Both planes are frontoparallel, so
        // all vertices have the same clip w, a power of two.
        let budget_z = 4. * f32::EPSILON * z;
        let observed_z = depth.texels[i][0];
        assert!(
            (observed_z - z).abs() <= budget_z,
            "{method:?} {name} depth frame {frame} ({x},{}): {observed_z}, expected {z}",
            i as u32 / render_width
        );
        let [mx, my, mz, valid] = motion.texels[i];
        if frame > 0 {
            // A pixel value stored in half plus two float
            // projections and the perspective divide in UV.
            let budget = dx_px.abs() * HALF_STEP + 8. * f32::EPSILON * 192.;
            assert!(
                (mx * 192. - dx_px).abs() <= budget
                    && (my * 12.).abs() <= budget
                    && mz.abs() <= 8. * f32::EPSILON
                    && valid == 1.,
                "{method:?} {name} motion frame {frame} ({x},{}): {:?}, expected {dx_px} px",
                i as u32 / render_width,
                motion.texels[i]
            );
        }
        assert_eq!(
            colour[..3],
            [expected; 3],
            "{method:?} {name} input frame {frame} at {x},{} u={u}",
            i as u32 / render_width
        );
    }

    (source, motion, depth)
}

// Fixed 16-phase TAA and the SDK's 8*(3/2)^2 Quality phases.
// The script and sample oracle must not depend on the renderer's
// current view size, which can still be the pre-resize native size.
fn method_cycle(method: Antialiasing) -> u32 {
    if method == Antialiasing::Taa { 16 } else { 18 }
}

fn strips(px: f32, width: f32, fg: f32) -> Shape {
    let mut strips = Shape {
        quads: vec![],
        blend: None,
    };
    for cell in 0..16 {
        let offset = Vec3::X * ((left(cell) + width * 0.5 - 96.) * px);
        let mut quad = Shape::card(Vec2::new(width, 20.) * px, 0., fg).quads[0];
        quad.corners = quad.corners.map(|p| p + offset);
        strips.quads.push(quad);
    }
    strips
}

fn measure(method: Antialiasing, (name, width, fg, bg): Strip) -> Option<Accuracy> {
    let gpu = device(method)?;

    let mut rig = Rig::new(&gpu, LENS, method, DARK);
    rig.views[0].settings.fsr_quality = FsrQuality::Quality;
    let cycle = method_cycle(method);
    let px = LENS.pixel_metres(DEPTH);
    rig.add_static(
        &Shape::card(Vec2::new(500., 36.) * px, 0., bg),
        Pose::at(Vec3::NEG_Z * (2. * DEPTH)),
        0,
    );
    let strips = strips(px, width, fg);
    let id = rig.add_static(&strips, Pose::at(Vec3::NEG_Z * DEPTH), 0);
    let mut dump = Dump::new(&format!("temporal_accuracy_{method:?}_{name}"));
    let mut previous: Option<Image> = None;
    let mut frame = 0;
    let mut last_pan = 0.;
    let mut previous_ideal = [0.; 192];
    let mut report = Accuracy::default();
    let mut display = DisplaySteps::default();
    let mut worst = 0f32;
    let mut worst_at = [0; 4];
    if method == Antialiasing::Taa {
        controls((name, width, fg, bg), &dump);
    }
    for (stage, count) in [
        ("settle", 6 * cycle),
        ("still", 2 * cycle),
        ("pan", 16),
        ("gone", HOLD),
    ] {
        if stage == "gone" {
            rig.set_visible(id, false);
        }
        for tick in 1..=count {
            let pan = if stage == "pan" {
                (8 - tick.abs_diff(8)) as f32 * 0.25
            } else {
                0.
            };
            rig.look(Pose::at(Vec3::X * (px * pan)));
            rig.render(frame);
            let view = &rig.views[0];
            assert_eq!(view.view.antialiasing_in_effect(&view.settings), method);
            let (source, motion, depth) = inputs(
                &rig,
                (name, width, fg, bg),
                Sample {
                    method,
                    frame,
                    pan,
                    travel: pan - last_pan,
                    visible: stage != "gone",
                },
            );
            last_pan = pan;
            let image = rig.read(DiagnosticTarget::Antialiased);
            assert_eq!(image.size, LENS.size);
            let display_step = (stage == "still" || (stage == "settle" && tick == count))
                .then(|| display.record(rig.display_rgba8()));
            let mut ideal = [0.; 192];
            for (x, reference) in ideal.iter_mut().enumerate() {
                let a = left(x as u32 / 12) - pan - x as f32;
                let coverage = if stage == "gone" {
                    0.
                } else {
                    ((a + width).min(1.) - a.max(0.)).max(0.)
                };
                *reference = sdr(bg) + coverage * (sdr(fg) - sdr(bg));
            }
            let label = format!("{frame:03}-{stage}");
            for (key, plane) in [
                ("depth", &depth),
                ("composite", &source),
                ("motion", &motion),
                ("resolved", &image),
            ] {
                dump.floats(
                    &format!("{label}-{key}"),
                    bytemuck::cast_slice(&plane.texels),
                );
            }
            dump.floats(&format!("{label}-ideal"), &ideal);
            if stage == "still" || (stage == "pan" && tick == 8) {
                check_rows(
                    &image,
                    &ideal,
                    (name, width, fg, bg),
                    frame,
                    pan,
                    stage == "still",
                    &mut report,
                );
            }
            let mut error2 = 0f64;
            let mut peak = 0f32;
            let mut at = [0; 3];
            let mut values = [0.; 2];
            let mut step = 0f32;
            let mut step_at = [0; 3];
            let mut error_step = 0f32;
            for (i, colour) in image.texels.iter().enumerate() {
                let x = i as u32 % 192;
                let y = i as u32 / 192;
                let expected = ideal[x as usize];
                let settled = matches!(stage, "settle" | "still");
                // A TAA sample's 3x3 neighbourhood never touches a strip
                // in the outer two columns of a cell before the pan.
                if settled && method == Antialiasing::Taa && !(2..10).contains(&(x % 12)) {
                    // T-26. Invert the stored history fraction into
                    // the number of old samples relative to one new sample.
                    // Test one transition from the actual quantized state.
                    let old_samples = previous.as_ref().map_or(0., |prev| {
                        let prior = prev.texels[i][3];
                        prior / (1. - prior)
                    });
                    let n = old_samples + 1.;
                    let expected_confidence = (n / (n + 1.)).min(0.964);
                    let a = colour[3];
                    // binary16 spacing on [0.5, 1), plus projection roundoff.
                    let bound = 0.5 * HALF_STEP + 4. * f32::EPSILON;
                    assert!(
                        (a - expected_confidence).abs() <= bound,
                        "{name} confidence frame {frame} ({x},{y}): {a}, expected {expected_confidence}"
                    );
                }
                for (channel, &v) in colour[..3].iter().enumerate() {
                    assert!(
                        v.is_finite() && v >= 0.,
                        "{method:?} frame {frame} at {x},{y}: {v}"
                    );
                    let actual = sdr(v);
                    if frame == 0 {
                        if method == Antialiasing::Taa {
                            assert_eq!(v, source.texels[i][channel], "TAA reset ({x},{y})");
                        } else {
                            let filtered = initial_fsr(x, width, fg, bg);
                            // Two half stores. The bounded transform is
                            // nonexpanding in relative radiance.
                            assert!(
                                (actual - filtered).abs() <= 2. * HALF_STEP * filtered,
                                "FSR initial ({x},{y}): {actual}, expected {filtered}"
                            );
                        }
                    }
                    let error = (actual - expected).abs();
                    if (method == Antialiasing::Taa && settled && !(2..10).contains(&(x % 12)))
                        || (stage == "gone" && tick == count)
                    {
                        assert!(
                            error <= 2. * HALF_STEP * expected,
                            "{name} wall frame {frame} ({x},{y},{channel}): {actual}, expected {expected}"
                        );
                    }
                    error2 += f64::from(error).powi(2);
                    if error > peak {
                        peak = error;
                        at = [x, y, channel as u32];
                        values = [expected, actual];
                    }
                    if let Some(prev) = &previous {
                        // The change in reconstruction error removes the
                        // actual motion of the edge during the pan.
                        let prior = sdr(prev.texels[i][channel]);
                        let prior_error = prior - previous_ideal[x as usize];
                        error_step = error_step.max((actual - expected - prior_error).abs());
                        let delta = (actual - prior).abs();
                        if stage == "still" {
                            // Same one-eighth full-scale budget as the cage test.
                            assert!(
                                delta < 1. / 8.,
                                "{method:?} {name} frame {frame} ({x},{y},{channel}) step {delta}"
                            );
                        }
                        if delta > step {
                            step_at = [x, y, channel as u32];
                            step = delta;
                        }
                        if stage == "still" && delta > worst {
                            worst = delta;
                            worst_at = [frame, x, y, channel as u32];
                        }
                    }
                }
            }
            if stage == "gone" && tick == count {
                report.worst_departure = peak;
            }
            let rmse = (error2 / (3 * image.texels.len()) as f64).sqrt();
            dump.metric(
                label,
                serde_json::json!({
                    "pan_px": pan, "rmse": rmse, "worst_xyc": at,
                    "max_error_step": previous.as_ref().map(|_| error_step),
                    "expected": values[0], "observed": values[1],
                    "max_step": step, "step_xyc": step_at, "display_step": display_step,
                }),
            );
            if tick == count {
                eprintln!(
                    "{method:?} {name} {stage} {frame}: rms {rmse:.5}, max {peak:.5} at {at:?} expected/actual {values:?}, step {step:.5}"
                );
            }
            previous_ideal = ideal;
            previous = Some(image);
            frame += 1;
        }
    }
    report.worst_step = worst;
    report.display = display.measure(cycle);
    eprintln!("{method:?} {name} {report:?} worst step at {worst_at:?}");
    Some(report)
}

// No depth or motion discontinuity reveals a lamp switching off. The
// source becomes spatially constant, so any residual stripe is history.
// At this phase several strips miss the raster sample on the first tick.
fn extinguish(method: Antialiasing) {
    let Some(gpu) = device(method) else {
        return;
    };
    let mut rig = Rig::new(&gpu, LENS, method, DARK);
    rig.views[0].settings.fsr_quality = FsrQuality::Quality;
    let px = LENS.pixel_metres(DEPTH);
    rig.add_static(
        &Shape::card(Vec2::new(500., 36.) * px, 0., DARK),
        Pose::at(Vec3::NEG_Z * (2. * DEPTH)),
        0,
    );
    let (_, materials) =
        rig.add_editable(&strips(px, WIRE.1, LIGHT), Pose::at(Vec3::NEG_Z * DEPTH), 0);
    let start = method_cycle(method) * 5 + 3;
    for frame in 0..start {
        rig.render(frame);
    }
    let before = rig.read(DiagnosticTarget::Antialiased);
    for row in before.texels.chunks_exact(192) {
        for cell in row.chunks_exact(12) {
            assert!(
                cell.iter().any(|c| c[0] > DARK + HALF_STEP),
                "missing lit strip before the edit"
            );
        }
    }
    for mat in materials {
        let mut values = rig.scene.material(mat).unwrap();
        values.base = [DARK, DARK, DARK, 1.];
        rig.scene.set_material(&rig.gpu.queue, mat, values).unwrap();
    }
    // Two binary16 stores at the background radiance. Check every tick,
    // including after the one-frame mark retires.
    let limit = 2. * HALF_STEP * sdr(DARK);
    for tick in 0..method_cycle(method) {
        rig.render(start + tick);
        for target in [DiagnosticTarget::Composite, DiagnosticTarget::Antialiased] {
            let image = rig.read(target);
            for (i, c) in image.texels.iter().enumerate() {
                for (channel, &v) in c[..3].iter().enumerate() {
                    assert!(
                        (sdr(v) - sdr(DARK)).abs() <= limit,
                        "{method:?} {target:?} tick {tick}, ({}, {}, {channel}) expected {DARK}, got {v}",
                        i % image.size[0] as usize,
                        i / image.size[0] as usize
                    );
                }
            }
        }
    }
}

#[test]
fn taa_extinguished_strips() {
    extinguish(Antialiasing::Taa);
}

#[test]
fn fsr_quality_extinguished_strips() {
    extinguish(Antialiasing::Fsr3);
}

// A luminous opening can disappear between raster samples, or because
// the light behind it went out. The latter changes no mesh, material,
// mask or camera. No temporal filter may retain the light indefinitely.
fn grille(method: Antialiasing, cycles: u32) {
    let Some(gpu) = device(method) else { return };
    let lens = View {
        size: [24, 12],
        ..VIEW
    };
    let mut rig = Rig::new(&gpu, lens, method, LIGHT);
    rig.views[0].settings.fsr_quality = FsrQuality::Quality;
    let px = lens.pixel_metres(DEPTH);
    let slope = 0.25;
    // Keep all samples away from edge ties, including the TAA reset.
    let start = 12. + 97. / 256.;
    let end = start + 0.75;
    for (a, b) in [(-12., start), (end, 36.)] {
        let mut panel = Shape::card(Vec2::new(b - a, 16.) * px, 0., DARK);
        for p in &mut panel.quads[0].corners {
            p.x += ((a + b) * 0.5 - 12.) * px + slope * (6. * px - p.y);
        }
        rig.add_static(&panel, Pose::at(Vec3::NEG_Z * DEPTH), 0);
    }
    let opening = [
        Vec2::new(start, 0.),
        Vec2::new(end, 0.),
        Vec2::new(end + 3., 12.),
        Vec2::new(start + 3., 12.),
    ];
    let truth: Vec<_> = (0..288)
        .map(|i| {
            let a = scenario::geometry::coverage(&opening, [i % 24, i / 24], 0.);
            sdr(DARK) + a * (sdr(LIGHT) - sdr(DARK))
        })
        .collect();
    let cycle = method_cycle(method);
    let off = cycle * cycles + 3;
    let mut dump = Dump::new(&format!("temporal_accuracy_{method:?}_diagonal_{cycles}"));
    dump.floats("lit-ideal", &truth);
    let mut previous: Option<Image> = None;
    let mut peak = 0f32;
    let mut worst_error = 0f32;
    let mut baseline = 0f32;
    let mut after = vec![0f32; cycle as usize];
    let mut display = DisplaySteps::default();
    let mut at = [0; 3];
    for frame in 0..off + cycle {
        if frame == off {
            rig.views[0].input.backdrop = sgl_3d::Backdrop::Color([DARK; 3]);
        }
        rig.render(frame);
        let source = rig.read(DiagnosticTarget::Composite);
        let resolved = rig.read(DiagnosticTarget::Antialiased);
        assert_eq!(
            source.size,
            if method == Antialiasing::Taa {
                lens.size
            } else {
                [16, 8]
            }
        );
        assert_eq!(resolved.size, lens.size);
        let phase = format!("{frame:03}");
        dump.floats(
            &format!("{phase}-composite"),
            bytemuck::cast_slice(&source.texels),
        );
        dump.floats(
            &format!("{phase}-resolved"),
            bytemuck::cast_slice(&resolved.texels),
        );
        let scale = 24. / source.size[0] as f32;
        let [jx, jy] = screen_jitter(method, frame).to_array();
        for (i, c) in source.texels.iter().enumerate() {
            let x = i as u32 % source.size[0];
            let y = i as u32 / source.size[0];
            let t = scale * ((x as f32 + 0.5 - jx) - slope * (y as f32 + 0.5 - jy));
            let expected = if frame < off && (start..end).contains(&t) {
                LIGHT
            } else {
                DARK
            };
            assert_eq!(
                c[..3],
                [expected; 3],
                "{method:?} tick {frame} sample ({x},{y}) at {t}"
            );
        }
        let mut step_max = 0f32;
        let mut error_max = 0f32;
        for (i, c) in resolved.texels.iter().enumerate() {
            let x = i % 24;
            let y = i / 24;
            let centre = x as f32 + 0.5 - slope * (y as f32 + 0.5);
            let single = if (start..end).contains(&centre) {
                LIGHT
            } else {
                DARK
            };
            for (channel, &v) in c[..3].iter().enumerate() {
                assert!(v.is_finite() && v >= 0.);
                let ideal = if frame >= off { sdr(DARK) } else { truth[i] };
                let error = (sdr(v) - ideal).abs();
                let step = previous
                    .as_ref()
                    .map_or(0., |p| (sdr(v) - sdr(p.texels[i][channel])).abs());
                error_max = error_max.max(error);
                step_max = step_max.max(step);
                if frame >= off {
                    let residual = &mut after[(frame - off) as usize];
                    *residual = residual.max(error);
                } else if frame + 1 == off && cycles < 3 {
                    worst_error = worst_error.max(error);
                    baseline = baseline.max((sdr(single) - truth[i]).abs());
                } else if cycles >= 3 && frame >= off - 2 * cycle {
                    if step > peak {
                        peak = step;
                        at = [frame, x as u32, y as u32];
                    }
                    worst_error = worst_error.max(error);
                    baseline = baseline.max((sdr(single) - truth[i]).abs());
                }
            }
        }
        let display_step =
            (cycles >= 3 && frame < off && frame + 1 >= off.saturating_sub(2 * cycle))
                .then(|| display.record(rig.display_rgba8()));
        dump.metric(
            phase,
            serde_json::json!({"lit":frame<off,"max_step":step_max,"max_error":error_max,"display_step":display_step}),
        );
        previous = Some(resolved);
    }
    eprintln!(
        "{method:?} slit max step {peak} at {at:?}, error {worst_error} vs {baseline}, switch {after:?}"
    );
    // The single-cycle switch case measures response only.
    let change = (cycles >= 3).then(|| display.measure(cycle));
    // Use the same six-frame removal window as the reflected pillars.
    // In this interval every input row would have seen the lit opening
    // at least twice. No frame after that may bring the light back.
    let limit = 2. * HALF_STEP * sdr(DARK);
    assert!(
        worst_error < baseline
            && change.as_ref().is_none_or(DisplayChange::settled)
            && after[5..].iter().all(|&v| v <= limit),
        "{method:?} max error {worst_error} vs centre {baseline}, step {peak} at {at:?}, display {change:?}, expected <= {limit} from frame six, got {after:?}"
    );
}

#[test]
#[ignore = "open #1138: stationary diagonal opening and light change"]
fn taa_diagonal_convergence() {
    grille(Antialiasing::Taa, 8);
}

#[test]
#[ignore = "open #1138: stationary diagonal opening and light change"]
fn fsr_quality_diagonal_convergence() {
    grille(Antialiasing::Fsr3, 8);
}

#[test]
#[ignore = "open #1138: light change after the first jitter cycle"]
fn taa_first_cycle_light_change() {
    grille(Antialiasing::Taa, 1);
}

// Both surfaces emit the same red radiance. Only green identifies the
// silhouette. Rounding the bounded colour to half loses all headroom
// at 8192 / 8193, even though every input red is exactly representable.
#[test]
fn taa_constant_hdr_channel_at_depth_edges() {
    let Some(gpu) = device(Antialiasing::Taa) else {
        return;
    };
    let mut rig = Rig::new(&gpu, LENS, Antialiasing::Taa, DARK);
    let px = LENS.pixel_metres(DEPTH);
    const RED: f32 = 8192.;
    for (shape, depth, green) in [
        (
            Shape::card(Vec2::new(500., 36.) * px, 0., DARK),
            2. * DEPTH,
            DARK,
        ),
        (strips(px, WIRE.1, LIGHT), DEPTH, LIGHT),
    ] {
        let (_, materials) = rig.add_editable(&shape, Pose::at(Vec3::NEG_Z * depth), 0);
        for id in materials {
            let mut mat = rig.scene.material(id).unwrap();
            mat.base = [RED, green, 0., 1.];
            rig.scene.set_material(&rig.gpu.queue, id, mat).unwrap();
        }
    }
    for frame in 0..64 {
        rig.render(frame);
        let raw = rig.read(DiagnosticTarget::Composite);
        let aa = rig.read(DiagnosticTarget::Antialiased);
        for (i, (input, c)) in raw.texels.iter().zip(&aa.texels).enumerate() {
            assert_eq!(input[0], RED);
            assert_eq!(c[0], RED, "tick {frame}, ({},{}) red", i % 192, i / 192);
        }
    }
}

// Halton in render pixels. Positive Y is down on screen. Diligent's
// vertical offset is in projection space, AMD supplies screen offsets.
fn screen_jitter(method: Antialiasing, frame: u32) -> Vec2 {
    if method == Antialiasing::Taa && frame == 0 {
        return Vec2::ZERO;
    }
    let n = frame % method_cycle(method) + 1;
    let x = n.reverse_bits() as f32 / 4294967296. - 0.5;
    let y = ((n % 3) * 9 + (n / 3 % 3) * 3 + n / 9) as f32 / 27. - 0.5;
    Vec2::new(x, if method == Antialiasing::Taa { -y } else { y })
}

// No lights, textures or screen-space shading. Six display pixels span
// four render pixels at Quality. On the aligned board no phase crosses
// an edge. The displaced board crosses horizontal and vertical edges on
// different phases, exposing a reversed axis or a factor-of-two error.
// The input oracle is geometric membership at the physical sample point.
// It never reads the renderer's jitter or antialiased result.
fn checkerboard_inputs(method: Antialiasing) {
    let Some(gpu) = device(method) else { return };
    let lens = View {
        size: [96, 54],
        ..VIEW
    };
    let px = lens.pixel_metres(DEPTH);
    let size = if method == Antialiasing::Fsr3 {
        [64, 36]
    } else {
        lens.size
    };
    let scale = 96. / size[0] as f32;
    let cycle = method_cycle(method);
    for shift in [Vec2::ZERO, Vec2::new(0.211, 0.319)] {
        let mut rig = Rig::new(&gpu, lens, method, 0.0625);
        rig.views[0].settings.fsr_quality = FsrQuality::Quality;
        rig.views[0].settings.soft_shadows = sgl_3d::settings::SoftShadows::Off;
        rig.views[0].settings.ray_traced_shadows = false;
        let mut board = Shape {
            quads: vec![],
            blend: None,
        };
        for row in 1..8 {
            for col in 1..15 {
                if (row + col) % 2 == 0 {
                    let centre = Vec2::new(6. * col as f32 + 3., 6. * row as f32 + 3.) + shift;
                    let offset = Vec3::new(centre.x - 48., 27. - centre.y, 0.) * px;
                    let mut tile = Shape::card(Vec2::splat(6. * px), 0., 0.5).quads[0];
                    tile.corners = tile.corners.map(|p| p + offset);
                    board.quads.push(tile);
                }
            }
        }
        rig.add_static(&board, Pose::at(Vec3::NEG_Z * DEPTH), 0);
        // Cross the phase wrap, including TAA's initially unjittered frame.
        for tick in 0..=cycle {
            rig.render(tick);
            let color = rig.read(DiagnosticTarget::Composite);
            let depth = rig.read(DiagnosticTarget::Depth);
            let motion = rig.read(DiagnosticTarget::Motion);
            assert_eq!(color.size, size);
            assert_eq!(depth.size, size);
            assert_eq!(motion.size, size);
            assert_eq!(rig.read(DiagnosticTarget::Exposure).texels[0][0], 1.);
            let jitter = screen_jitter(method, tick);
            for (i, c) in color.texels.iter().enumerate() {
                let x = i as u32 % size[0];
                let y = i as u32 / size[0];
                let p = (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - jitter) * scale;
                let [col, row] = ((p - shift) / 6.).floor().as_ivec2().to_array();
                let tile = (1..15).contains(&col) && (1..8).contains(&row) && (col + row) % 2 == 0;
                let rgb = if tile { 0.5 } else { 0.0625 };
                let z = if tile { lens.near / DEPTH } else { 0. };
                let velocity = [0., 0., 0., if tile { 1. } else { 0. }];
                assert!(
                    c[..3] == [rgb; 3]
                        && (depth.texels[i][0] - z).abs() <= 4. * f32::EPSILON * z
                        && motion.texels[i] == velocity,
                    "{method:?} tick {tick} ({x},{y}) at {p} shift {shift}, expected {rgb} z {z} motion {velocity:?}, got {c:?} z {} motion {:?}",
                    depth.texels[i][0],
                    motion.texels[i]
                );
            }
        }
    }
}

#[test]
fn taa_unlit_checkerboard_inputs() {
    checkerboard_inputs(Antialiasing::Taa);
}

#[test]
fn fsr_quality_unlit_checkerboard_inputs() {
    checkerboard_inputs(Antialiasing::Fsr3);
}

// A complete 3×3 neighbourhood can sample three different ribs at
// once, then miss every rib. The single wire and slat cannot do this.
// Work in display pixels. At Quality the pitches are 1.11 and 1.18
// render pixels, and the width is 0.46875 render pixels.
fn ribs(method: Antialiasing, strict: bool) {
    let Some(gpu) = device(method) else { return };
    let lens = View {
        size: [24, 18],
        ..VIEW
    };
    let mut rig = Rig::new(&gpu, lens, method, DARK);
    rig.views[0].settings.fsr_quality = FsrQuality::Quality;
    let px = lens.pixel_metres(DEPTH);
    let tops = [6.203125, 7.875, 9.6484375];
    let width = 45. / 64.;
    let bright = 0.375;
    let dark = 1. / 4096.;
    let wall = DEPTH + DEPTH / 1024.;
    rig.add_static(
        &Shape::card(Vec2::splat(32.) * px, 0., dark),
        Pose::at(Vec3::NEG_Z * wall),
        0,
    );
    let mut shape = Shape {
        quads: vec![],
        blend: None,
    };
    for top in tops {
        let mut quad = Shape::card(Vec2::new(32., width) * px, 0., bright).quads[0];
        for p in &mut quad.corners {
            p.y += (9. - top - width * 0.5) * px;
        }
        shape.quads.push(quad);
    }
    let id = rig.add_static(&shape, Pose::at(Vec3::NEG_Z * DEPTH), 0);
    // Analytic fraction of each display pixel covered by the union.
    let area: [f32; 18] = std::array::from_fn(|y| {
        let y = y as f32;
        tops.iter()
            .map(|&a| ((a + width).min(y + 1.) - a.max(y)).max(0.))
            .sum()
    });
    let mut dump = Dump::new(&format!("temporal_accuracy_{method:?}_ribs"));
    dump.floats("coverage", &area);
    let mut result = Accuracy::default();
    let mut previous: Option<Image> = None;
    let cycle = method_cycle(method);
    let off = 8 * cycle;
    let mut peak_error = 0f32;
    let mut worst = [0; 4];
    let scale = if method == Antialiasing::Taa { 1. } else { 1.5 };
    let mut sampled_width = 0.;
    let mut resolved_width = 0.;
    let mut display = DisplaySteps::default();
    let contrast = sdr(bright) - sdr(dark);
    for frame in 0..off + 6 {
        if frame == off {
            rig.set_visible(id, false);
        }
        rig.render(frame);
        let view = &rig.views[0];
        assert_eq!(view.view.antialiasing_in_effect(&view.settings), method);
        let source = rig.read(DiagnosticTarget::Composite);
        let depth = rig.read(DiagnosticTarget::Depth);
        let image = rig.read(DiagnosticTarget::Antialiased);
        assert_eq!(
            source.size,
            if method == Antialiasing::Taa {
                lens.size
            } else {
                [16, 12]
            }
        );
        assert_eq!(depth.size, source.size);
        assert_eq!(image.size, lens.size);
        let label = format!("{frame:03}");
        for (name, data) in [
            ("composite", &source),
            ("depth", &depth),
            ("resolved", &image),
        ] {
            dump.floats(
                &format!("{label}-{name}"),
                bytemuck::cast_slice(&data.texels),
            );
        }
        let jy = screen_jitter(method, frame).y;
        for (i, c) in source.texels.iter().enumerate() {
            let x = i as u32 % source.size[0];
            let y = i as u32 / source.size[0];
            let v = (y as f32 + 0.5 - jy) * scale;
            let hit = frame < off && tops.iter().any(|&a| (a..a + width).contains(&v));
            if x == 0 && hit && frame >= off - cycle {
                sampled_width += scale;
            }
            let expected = if hit { bright } else { dark };
            let z = lens.near / if hit { DEPTH } else { wall };
            assert_eq!(
                c[..3],
                [expected; 3],
                "{method:?} tick {frame} sample ({x},{y}), height {v}"
            );
            let actual = depth.texels[i][0];
            assert!(
                (actual - z).abs() <= 4. * f32::EPSILON * z,
                "{method:?} tick {frame} depth ({x},{y}), expected {z}, got {actual}"
            );
        }
        let mut step = 0f32;
        let mut error = 0f32;
        let mut width_error = 0f32;
        for x in 0..24 {
            let mut sum = [0.; 3];
            for (y, &fraction) in area.iter().enumerate() {
                let i = y * 24 + x;
                for (channel, &v) in image.texels[i][..3].iter().enumerate() {
                    assert!(
                        v.is_finite() && v >= 0.,
                        "{method:?} tick {frame} ({x},{y},{channel}): {v}"
                    );
                    let coverage = (sdr(v) - sdr(dark)) / contrast;
                    sum[channel] += coverage;
                    let expected = if frame < off { fraction } else { 0. };
                    error = error.max((coverage - expected).abs());
                    if let Some(prev) = &previous {
                        let delta = (sdr(v) - sdr(prev.texels[i][channel])).abs();
                        step = step.max(delta);
                        if (off - 2 * cycle..off).contains(&frame) && delta > result.worst_step {
                            result.worst_step = delta;
                            worst = [frame, x as u32, y as u32, channel as u32];
                        }
                    }
                }
            }
            let expected = if frame < off { 3. * width } else { 0. };
            for total in sum {
                if (off - cycle..off).contains(&frame) {
                    resolved_width += f64::from(total);
                }
                width_error = width_error.max((total - expected).abs());
            }
        }
        if (off - 2 * cycle..off).contains(&frame) {
            peak_error = peak_error.max(error);
            result.worst_width_error_px = result.worst_width_error_px.max(width_error);
        }
        if frame >= off {
            result.worst_departure = result.worst_departure.max(error * contrast);
        }
        let display_step = (off - 2 * cycle - 1..off)
            .contains(&frame)
            .then(|| display.record(rig.display_rgba8()));
        dump.metric(
            label,
            serde_json::json!({
                "max_step":step, "display_step":display_step,
                "max_coverage_error":error,
                "max_width_error_px":width_error
            }),
        );
        previous = Some(image);
    }
    result.display = display.measure(cycle);
    sampled_width /= cycle as f32;
    resolved_width /= f64::from(24 * 3 * cycle);
    eprintln!(
        "{method:?} ribs {result:?}, worst step at {worst:?}, max coverage error {peak_error}, mean widths {sampled_width} sampled, {resolved_width} resolved"
    );
    // One binary16 store each for the composite and resolve.
    let limit = 2. * HALF_STEP * sdr(dark);
    assert!(
        result.worst_departure <= limit,
        "{method:?} residual {result:?}, expected <= {limit}"
    );
    if strict {
        // Retain at least the accuracy of directly integrating all
        // jitter phases. A displaced or blurred strip can preserve the
        // total, so also require lower peak error than centre sampling.
        let width_budget = (sampled_width - 3. * width).abs() + 2. * HALF_STEP * 3. * width;
        let point_error = area
            .into_iter()
            .enumerate()
            .map(|(y, c)| {
                let centre = y as f32 + 0.5;
                let hit = tops.iter().any(|&a| (a..a + width).contains(&centre));
                (f32::from(hit) - c).abs()
            })
            .fold(0., f32::max);
        assert!(
            result.worst_width_error_px <= width_budget
                && peak_error < point_error
                && result.display.settled(),
            "{method:?} {result:?}, expected width error <= {width_budget} px, coverage error {peak_error} < {point_error} and zero step at {worst:?}"
        );
    }
}

#[test]
fn taa_ribs() {
    ribs(Antialiasing::Taa, false);
}
#[test]
fn fsr_quality_ribs() {
    ribs(Antialiasing::Fsr3, false);
}
#[test]
#[ignore = "open #1138: TAA loses coverage when several ribs miss together"]
fn taa_ribs_convergence() {
    ribs(Antialiasing::Taa, true);
}
#[test]
#[ignore = "open #1138: FSR3 loses coverage when several ribs miss together"]
fn fsr_quality_ribs_convergence() {
    ribs(Antialiasing::Fsr3, true);
}
