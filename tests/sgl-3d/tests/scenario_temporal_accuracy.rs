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
    worst_width_error_px: f32,
    worst_departure: f32,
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
        result.worst_step == 0.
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
    let cycle = method_cycle(method);
    // Halton base 2 is bit reversal. Projection shifts right by
    // jitter, so a pixel samples that far to its left.
    let jitter = if frame == 0 && method == Antialiasing::Taa {
        0.
    } else {
        (frame % cycle + 1).reverse_bits() as f32 / 4294967296. - 0.5
    };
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
    let mut report = Accuracy::default();
    let mut worst = 0f32;
    let mut worst_at = [0; 4];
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
                        let delta = (actual - sdr(prev.texels[i][channel])).abs();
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
                    "expected": values[0], "observed": values[1],
                    "max_step": step, "step_xyc": step_at,
                }),
            );
            if tick == count {
                eprintln!(
                    "{method:?} {name} {stage} {frame}: rms {rmse:.5}, max {peak:.5} at {at:?} expected/actual {values:?}, step {step:.5}"
                );
            }
            previous = Some(image);
            frame += 1;
        }
    }
    report.worst_step = worst;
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
