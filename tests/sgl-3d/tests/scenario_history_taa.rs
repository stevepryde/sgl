//! Native TAA on RGB textures, panorama motion and changes in backdrop
//! illumination. The isolated filter tests live in `sgl-post-fx-tests`.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::{Motion, Pose, coverage};
use scenario::image::{Region, centre, pixels};
use scenario::rig::{HALF_STEP, Rig, gpu};
use scenario::temporal::{DEPTH, JITTER_CYCLE, SETTLE, SKY, VIEW, px, still};
use sgl_3d::diagnostics::DiagnosticTarget;
use sgl_3d::glam::{Mat3, Vec2, Vec3};
use sgl_3d::settings::Antialiasing;
use sgl_3d::{Backdrop, Camera};

/// A 64-texel square image whose red varies from texel to texel (a fixed
/// hash, bytes 40 to 220), with two constant channels.
fn red_noise(green: u8, blue: u8) -> sgl_3d::asset::Image {
    let image = ::image::RgbaImage::from_fn(64, 64, |x, y| {
        let hash =
            (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663)).wrapping_mul(2_654_435_761);
        let red = 40 + (hash >> 24) % 181;
        ::image::Rgba([red as u8, green, blue, 255])
    });
    sgl_3d::asset::Image::Rgba8(image)
}

/// A colour transform or a radial clip can move red when a constant
/// channel rounds differently. Hold blue at white so changing green
/// leaves the HDR weights the same. Check every tick, including warmup.
#[test]
fn a_channel_flat_at_rest_leaves_the_others_alone() {
    let Some(gpu) = gpu() else { return };
    let (size, pose, card) = texture_card();
    let reds = |flat: u8| -> Vec<Vec<f32>> {
        let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, SKY);
        rig.add_textured(size, red_noise(flat, 255), pose);
        rig.look(still(0));
        (0..SETTLE + 2 * JITTER_CYCLE)
            .map(|frame| {
                rig.render(frame);
                let image = rig.read(DiagnosticTarget::Antialiased);
                card.iter().map(|pixel| image.at(pixel)[0]).collect()
            })
            .collect()
    };
    let exact = reds(0);
    for flat in [128, 255] {
        for (t, (a, b)) in exact.iter().zip(reds(flat)).enumerate() {
            for (p, (x, y)) in card.iter().zip(a.iter().zip(b)) {
                assert_eq!(*x, y, "green {flat} frame {t} pixel {p:?}");
            }
        }
    }
}

fn texture_card() -> (Vec2, Pose, Region) {
    let size = Vec2::splat(64. * px());
    let pose = Pose::at(Vec3::new(0., 0., -DEPTH));
    let camera = VIEW.camera(still(0));
    let corner = |x: f32, y: f32| pose.position + Vec3::new(x * size.x, y * size.y, 0.) / 2.;
    let outline = VIEW
        .project_polygon(
            &camera,
            &[
                corner(-1., -1.),
                corner(1., -1.),
                corner(1., 1.),
                corner(-1., 1.),
            ],
        )
        .unwrap();
    let card = Region::from_fn(VIEW.size, |p| coverage(&outline, p, 2.) >= 1.);
    (size, pose, card)
}

// On the same coloured card change both constant channels, including
// across red. This changes the peak and therefore the expected weights.
// Integrate the actual raster inputs in f64 in one batch, independently
// of the GPU's incremental half-float state. A clip or arithmetic RGB
// average changes red. Altering a constant channel is also a defect.
#[test]
fn an_hdr_texture_keeps_flat_channels_and_integrates_red() {
    let Some(gpu) = gpu() else { return };
    let (size, pose, card) = texture_card();
    for flat in [0, 128, 255] {
        let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, SKY);
        rig.add_textured(size, red_noise(flat, flat), pose);
        rig.look(still(0));
        let mut sums = vec![[0f64; 2]; card.len()];
        for t in 0..=JITTER_CYCLE * 3 {
            let mut error = [0f64; 2];
            rig.render(t);
            let image = rig.read(DiagnosticTarget::Antialiased);
            let raster = rig.read(DiagnosticTarget::Composite);
            for (p, sum) in card.iter().zip(&mut sums) {
                let i = (p[1] * VIEW.size[0] + p[0]) as usize;
                let [r, g, b, _] = raster.texels[i].map(f64::from);
                let actual = image.texels[i];
                assert_eq!(
                    actual[1..3],
                    raster.texels[i][1..3],
                    "flat {flat} pixel {p:?} tick {t}"
                );
                let scale = 1. + r.max(g).max(b);
                sum[0] += r / scale;
                sum[1] += 1. / scale;
                let mut range = (r as f32, r as f32);
                for y in p[1] - 1..=p[1] + 1 {
                    for x in p[0] - 1..=p[0] + 1 {
                        let v = raster.at([x, y])[0];
                        range = (range.0.min(v), range.1.max(v));
                    }
                }
                assert!(
                    (range.0..=range.1).contains(&actual[0]),
                    "flat {flat} tick {t} pixel {p:?} red {} outside {range:?}",
                    actual[0]
                );
                if t == 0 {
                    assert_eq!(actual[0], r as f32);
                    continue;
                }
                let mean = sum[0] / sum[1];
                // Rectification can clip past observations outside the
                // current neighbourhood. Across the textured surface the
                // resolve must be closer to the integral than point sampling.
                error[0] += (f64::from(actual[0]) - mean).powi(2);
                error[1] += (r - mean).powi(2);
            }
            if t >= JITTER_CYCLE {
                assert!(
                    error[0] < error[1],
                    "flat {flat} tick {t}: squared errors {error:?}"
                );
            }
        }
    }
}

/// The sky's `Motion` truth at the pixel position `pixel` (RG,
/// current-minus-previous UV): the direction through it now, turned by
/// `turn` radians about +Y, which is where the same point of a panorama
/// turned from yaw `y0` to `y1` lay (`turn = y0 - y1`), projected through
/// the last frame's camera.
fn sky_motion(now: &Camera, before: &Camera, turn: f32, pixel: Vec2) -> Vec2 {
    let was = Mat3::from_rotation_y(turn) * VIEW.ray(now, pixel);
    let (then, _) = VIEW
        .project(before, before.eye + was)
        .expect("the turned direction in front of the camera");
    let size = Vec2::new(VIEW.size[0] as f32, VIEW.size[1] as f32);
    (pixel - then) / size
}

/// Residual jitter over two thousandths of a pixel is significant here.
const STILL_UV: f32 = 0.002 / VIEW.size[0] as f32;

/// The backdrop's yaw at a frame: none for a colour.
type Yaw<'a> = &'a dyn Fn(u32) -> Option<f32>;

/// M-10 (O-11 of the 2026-11-18 history audit). Plausible defects: the sky
/// writes the camera's rotation alone while the game turns its panorama, so
/// TAA reprojects the sky from where it no longer is and FSR and motion
/// blur see it still; the turn applied the wrong way, from the wrong yaw,
/// or across a restart or a change from a colour, which has no direction.
/// The oracle is analytic, as case 1's (`motion_vectors_match_the_script`):
/// at every sky pixel, the panorama's point through it now projected where
/// it lay through the last frame's camera at the last frame's yaw, within
/// the truth's spread over the pixel (its jittered sample lies anywhere in
/// it), a half-float step and `STILL_UV`. Scripts: a still camera under a
/// panorama turning 0.004 rad a frame; a camera turning with it, which
/// sees it still; the same panorama, turning, after a camera cut, which
/// restarts history; and a colour backdrop replaced by a turned panorama.
#[test]
fn a_turning_backdrop_moves_the_sky() {
    let Some(gpu) = gpu() else { return };
    let rate = 0.004;
    let turning = |f: u32| Some(0.3 + rate * f as f32);
    let from_colour = |f: u32| (f >= 3).then_some(0.3);
    // Name, camera, backdrop, and whether the last frame cuts.
    let cases: [(&str, Motion, Yaw, bool); 4] = [
        ("still camera", Motion::STILL, &turning, false),
        ("camera turning with it", Motion::yaw(rate), &turning, false),
        ("after a cut", Motion::STILL, &turning, true),
        ("from a colour", Motion::STILL, &from_colour, false),
    ];
    let frame = 3;
    for (name, camera, yaw, cut) in cases {
        let camera_at = |f: u32| camera.pose(Pose::at(Vec3::ZERO), f);
        let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, SKY);
        for f in 0..=frame {
            rig.look(camera_at(f));
            rig.views[0].input.backdrop = match yaw(f) {
                Some(yaw) => Backdrop::Environment {
                    yaw,
                    brightness: 1.,
                },
                None => Backdrop::Color([SKY; 3]),
            };
            rig.views[0].input.camera_cut = cut && f == frame;
            rig.render(f);
        }
        let motion = rig.read(DiagnosticTarget::Motion);
        let now = VIEW.camera(camera_at(frame));
        // After a restart the last frame's camera is this one's.
        let before = if cut {
            now
        } else {
            VIEW.camera(camera_at(frame - 1))
        };
        let turn = match (cut, yaw(frame - 1), yaw(frame)) {
            (false, Some(y0), Some(y1)) => y0 - y1,
            _ => 0.,
        };
        let (mut worst, mut largest) = (0f32, 0f32);
        for pixel in pixels(VIEW.size) {
            let at = |p: Vec2| sky_motion(&now, &before, turn, p);
            let expected = at(centre(pixel));
            let spread = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)]
                .map(|(x, y)| Vec2::new(pixel[0] as f32 + x, pixel[1] as f32 + y))
                .iter()
                .map(|&c| (at(c) - expected).abs())
                .fold(Vec2::ZERO, Vec2::max);
            let [r, g, _, a] = motion.at(pixel);
            let off = (Vec2::new(r, g) - expected).abs();
            worst = worst.max(off.x.max(off.y));
            largest = largest.max(expected.abs().max_element());
            assert!(
                off.cmple(spread + expected.abs() * HALF_STEP + STILL_UV)
                    .all()
                    && a == 0.,
                "{name}: the sky at {pixel:?} wrote motion {:?} where the camera and the panorama's turn give {expected}",
                motion.at(pixel)
            );
        }
        eprintln!(
            "sky motion, {name}: largest truth {} px, largest error {} px",
            largest * VIEW.size[0] as f32,
            worst * VIEW.size[0] as f32
        );
    }
}

/// M-10b. The backdrop writes neither motion nor a mask for a change of
/// brightness. A completed estimate must not outlive the old backdrop.
#[test]
fn a_backdrop_edit_is_visible_on_its_first_frame() {
    let Some(gpu) = gpu() else { return };
    let after = 0.2;
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, SKY);
    rig.admit(after);
    rig.look(still(0));
    for frame in 0..SETTLE + JITTER_CYCLE {
        if frame == SETTLE {
            rig.views[0].input.backdrop = Backdrop::Color([after; 3]);
        }
        rig.render(frame);
        let expected = if frame >= SETTLE { after } else { SKY };
        for (i, pixel) in rig.antialiased().texels.iter().enumerate() {
            for &v in &pixel[..3] {
                assert!(
                    (v - expected).abs() <= expected * HALF_STEP,
                    "pixel {i}, tick {frame}, {v} vs {expected}"
                );
            }
        }
    }
}

/// A sun at a new azimuth changes the sky table without a camera,
/// brightness or exposure change. The sky must come from this composite
/// while the fully covered interior of the textured card keeps its
/// independently integrated colour. A global reset fails the latter.
#[test]
fn a_moving_sun_updates_sky_without_resetting_opaque_detail() {
    use sgl_3d::{DirectionalLight, FrameEnvironment, Sky};
    let Some(gpu) = gpu() else { return };
    let (size, pose, card) = texture_card();
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, SKY);
    rig.add_textured(size, red_noise(0, 255), pose);
    rig.look(still(0));
    let input = &mut rig.views[0].input;
    input.backdrop = Backdrop::Environment {
        yaw: 0.,
        brightness: 1.,
    };
    input.environment = FrameEnvironment::Sky(Sky {
        aerial_perspective: 0.,
        ..Sky::default()
    });
    let sun = |x| DirectionalLight {
        direction: Vec3::new(x, -0.25, 1.).normalize(),
        illuminance: 4.,
        ..DirectionalLight::default()
    };
    input.directional_lights[0] = Some(sun(-0.75));
    for frame in 0..=JITTER_CYCLE {
        rig.render(frame);
    }
    let settled = rig.read(DiagnosticTarget::Antialiased);
    // Render the same jitter site with the original sun as the control.
    rig.render_unfinished(JITTER_CYCLE + 1);
    let control = rig.read(DiagnosticTarget::Antialiased);
    rig.views[0].input.directional_lights[0] = Some(sun(0.75));
    rig.render(JITTER_CYCLE + 1);
    let current = rig.read(DiagnosticTarget::Composite);
    let out = rig.read(DiagnosticTarget::Antialiased);
    // The card spans the middle 64 columns. Stay clear of its footprint.
    let mut contrast = 0f32;
    for p in pixels(VIEW.size).filter(|p| p[0] < 60 || p[0] >= 132) {
        contrast = contrast.max((settled.at(p)[0] - current.at(p)[0]).abs());
        assert_eq!(out.at(p)[..3], current.at(p)[..3], "sky pixel {p:?}");
    }
    assert!(contrast > HALF_STEP, "a new sun must change the sky");
    for p in card.iter() {
        assert_eq!(out.at(p)[..3], control.at(p)[..3], "card pixel {p:?}");
    }
}
