//! The HDR effect suite of the scenario harness (`specs/testing.md`,
//! "SGL3D scenario harness"): `Scene::add_hdr_effect` and
//! `FrameInput::hdr_effect` (Frame item 12) through the public API, on
//! unlit planes at known metric depths, reading `DiagnosticTarget::HdrEffect`
//! (the effect's frame) against `DiagnosticTarget::Antialiased` (what it was
//! given), both linear. The effect is Beer-Lambert attenuation by distance,
//! `color × exp(−σ d)` with a coefficient `σ` a channel, as an underwater
//! colour shift takes it; the oracle is that attenuation computed from the
//! fixture: `d` is a plane's view depth over the cosine between the
//! pixel's view ray and the camera's axis, the ray from the lens's field of
//! view (`View::ray`). Each case runs alone by name:
//! `cargo test -p sgl-3d-tests --test scenario_hdr_effect
//! a_far_surface_is_attenuated_more_than_a_near_one`.
//!
//! The effect keeps no history: it is a function of the frame, its depth,
//! the camera and the effect's parameters, so moving objects, an
//! appearance and a departure reach it only as a different frame, and a
//! camera cut needs nothing of it; the suite runs at rest. The camera
//! reaches it through each pixel's ray and the eye, which a moved and
//! turned camera covers (each pixel placed in the world, the sky marked),
//! as an orthographic one does. The context's other values (exposure, the
//! pixel's place, time and phase past an hour) and the contract's
//! functions against the context are cases; so are FSR's render-size depth
//! under a larger frame, a resize, two views of one frame, and the stages
//! after reading the effect's frame. A view that draws a render texture is
//! `renderer::render_texture_tests`'. Not covered: an off-centre
//! projection, whose rays the inverse projection gives as it does these.
//!
//! Not covered: whether an effect looks right, which the owner judges.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::{Pose, View};
use scenario::image::{Image, Region, centre};
use scenario::rig::{Gpu, Quad, Rig, Shape, fsr_gpu, gpu};
use scenario::temporal::SETTLE;
use sgl_3d::diagnostics::DiagnosticTarget;
use sgl_3d::glam::{Vec3, camera};
use sgl_3d::settings::{Antialiasing, DepthOfField, FsrQuality};
use sgl_3d::{DepthOfFieldParameters, Exposure, HdrEffect, ShaderSource};

/// A wide lens, so the distance along the view ray differs from the view
/// depth by up to a third toward the corners.
const LENS: View = View {
    size: [160, 96],
    fov_y: 1.2,
    near: 0.1,
};
/// The grey the sky shows where no plane covers it (none does here).
const SKY: f32 = 0.5;
/// The planes' radiance.
const RADIANCE: f32 = 2.;
/// Metres to the near plane, left of the centre column, and the far one,
/// right of it.
const NEAR: f32 = 2.;
const FAR: f32 = 9.;
/// Attenuation per metre, red, green and blue: blue light carries least
/// far, as under water it is red that goes first; any three serve.
const COEFFICIENT: [f32; 3] = [0.02, 0.08, 0.2];

/// The effect a game would write for an underwater colour shift by
/// distance (the package README's example takes the same form).
const ATTENUATION: &str = r#"
struct EffectParams {
 coefficient:vec3<f32>,
 unused:f32,
}
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return color*exp(-params.coefficient*ctx.distance);
}
"#;

/// `ATTENUATION` added to `rig`'s scene, with `coefficient`.
fn attenuation(rig: &mut Rig, coefficient: [f32; 3]) -> HdrEffect {
    let effect = rig
        .scene
        .add_hdr_effect(ShaderSource {
            wgsl: ATTENUATION.into(),
            label: "attenuation".into(),
        })
        .unwrap();
    let block = [coefficient[0], coefficient[1], coefficient[2], 0.];
    rig.scene
        .hdr_effect(effect, bytemuck::cast_slice(&block))
        .unwrap()
}

/// An unlit plane facing the camera `depth` metres ahead, of `RADIANCE`,
/// from the view's centre column toward `side` (-1 left, +1 right), far
/// wider and taller than the view.
fn plane(depth: f32, side: f32) -> (Shape, Pose) {
    let extent = 4. * depth;
    let (low, high) = if side < 0. {
        (-extent, 0.)
    } else {
        (0., extent)
    };
    let quad = Quad {
        corners: [
            Vec3::new(low, -extent, 0.),
            Vec3::new(high, -extent, 0.),
            Vec3::new(high, extent, 0.),
            Vec3::new(low, extent, 0.),
        ],
        radiance: RADIANCE,
    };
    (
        Shape {
            quads: vec![quad],
            blend: None,
        },
        Pose::at(Vec3::new(0., 0., -depth)),
    )
}

/// A rig of `lens` under `antialiasing` with the near plane on the left
/// and the far one on the right, view 0 applying `ATTENUATION` at
/// `COEFFICIENT`.
fn rig(gpu: &Gpu, lens: View, antialiasing: Antialiasing) -> Rig {
    let mut rig = Rig::new(gpu, lens, antialiasing, SKY);
    let (near, at) = plane(NEAR, -1.);
    rig.add(&near, at, 0);
    let (far, at) = plane(FAR, 1.);
    rig.add(&far, at, 0);
    rig.views[0].input.hdr_effect = Some(attenuation(&mut rig, COEFFICIENT));
    rig
}

/// The view depth of the plane at pixel column `x` of a frame `width`
/// wide.
fn depth_at(x: u32, width: u32) -> f32 {
    if x < width / 2 { NEAR } else { FAR }
}

/// The metres along `lens`'s view ray through pixel `pixel`, from the eye
/// at the origin looking down -Z, to the plane at view depth `depth`.
fn distance(lens: &View, pixel: [u32; 2], depth: f32) -> f32 {
    let camera = lens.camera(Pose::at(Vec3::ZERO));
    let ray = lens.ray(&camera, centre(pixel));
    depth / -ray.z
}

/// The pixels of a frame `size` wide at least `margin` pixels from the
/// centre column, where the planes meet.
fn away_from_the_split(size: [u32; 2], margin: u32) -> Region {
    let split = size[0] / 2;
    Region::from_fn(size, |[x, _]| x + margin < split || x >= split + margin)
}

/// The largest error of `effect`, the effect's frame of `lens`, relative
/// to `given`, the antialiased frame it was given, attenuated by `σ` along
/// each pixel's ray to its plane, over `region`.
fn worst_error(lens: &View, given: &Image, effect: &Image, region: &Region) -> f32 {
    let mut worst = 0f32;
    for pixel in region.iter() {
        let d = distance(lens, pixel, depth_at(pixel[0], lens.size[0]));
        let [input, output] = [given.at(pixel), effect.at(pixel)];
        for c in 0..3 {
            let expected = input[c] * (-COEFFICIENT[c] * d).exp();
            worst = worst.max((output[c] - expected).abs() / expected);
        }
    }
    worst
}

/// What a half-float holds of a value: within 2^-11 of it, relative. The
/// given and the effect's frames are each stored in one.
const HALF_ROUNDING: f32 = 1. / 2048.;

// Plausible defects: the effect given the wrong distance (the view depth
// instead of the length along the ray, the depth of another pixel, or
// none), the wrong colour (exposed, tone-mapped or of another stage), or
// its result not reaching the frame. The oracle is the fixture's
// attenuation: each pixel's antialiased colour times exp(−σ d), d the
// plane's depth over the ray's cosine with the axis, from the lens's field
// of view; within the two half-floats' rounding. The far plane's pixels so
// keep less of their light than the near one's in every channel, by
// exp(−σ (d_far − d_near)), the more for blue.
#[test]
fn a_far_surface_is_attenuated_more_than_a_near_one() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    rig.render(0);
    let given = rig.read(DiagnosticTarget::Antialiased);
    let effect = rig.read(DiagnosticTarget::HdrEffect);
    let region = away_from_the_split(LENS.size, 1);
    let worst = worst_error(&LENS, &given, &effect, &region);
    assert!(
        worst <= 2. * HALF_ROUNDING,
        "off the fixture's attenuation by {worst}, relative"
    );
    let row = LENS.size[1] / 2;
    let [near, far] = [[LENS.size[0] / 4, row], [3 * LENS.size[0] / 4, row]];
    for c in 0..3 {
        let kept = |pixel: [u32; 2]| effect.at(pixel)[c] / given.at(pixel)[c];
        assert!(
            kept(far) < kept(near),
            "channel {c}: the far plane keeps {} of its light, the near one {}",
            kept(far),
            kept(near)
        );
    }
}

// Plausible defect: the effect reading the depth at its own pixel's
// position in the render-size target (or the frame's at the depth's), so
// under FSR, whose render size is half the frame's here, a pixel left of
// the centre reads the depth of one twice as far right, across the split
// onto the far plane. The oracle is the fixture's attenuation, as above,
// with FSR3 at its Performance quality (half the frame's size a side),
// away from the split by two render texels, which FSR's jitter and its
// resampling of the colour reach.
#[test]
fn under_fsr_each_pixel_reads_the_depth_under_it() {
    let Some(gpu) = fsr_gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Fsr3);
    rig.views[0].settings.fsr_quality = FsrQuality::Performance;
    for frame in 0..SETTLE {
        rig.render(frame);
    }
    let render = rig.render_size();
    assert_eq!(render, LENS.size.map(|s| s / 2), "FSR renders at half size");
    let given = rig.read(DiagnosticTarget::Antialiased);
    let effect = rig.read(DiagnosticTarget::HdrEffect);
    assert_eq!(
        effect.size, LENS.size,
        "the effect runs at the frame's size"
    );
    let region = away_from_the_split(LENS.size, 4);
    let worst = worst_error(&LENS, &given, &effect, &region);
    assert!(
        worst <= 2. * HALF_ROUNDING,
        "off the fixture's attenuation by {worst}, relative"
    );
}

// Plausible defect: the effect's target or frame values kept at the size
// they were made for, so a resized view applies its effect at the old size
// (a validation error) or with the old frame's rays. The oracle is the
// fixture's attenuation at the new size.
#[test]
fn a_resized_view_applies_its_effect_at_its_new_size() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    rig.render(0);
    let small = View {
        size: LENS.size.map(|s| s / 2),
        ..LENS
    };
    rig.views[0].lens = small;
    rig.render(1);
    let given = rig.read(DiagnosticTarget::Antialiased);
    let effect = rig.read(DiagnosticTarget::HdrEffect);
    assert_eq!(effect.size, small.size);
    let worst = worst_error(&small, &given, &effect, &away_from_the_split(small.size, 1));
    assert!(
        worst <= 2. * HALF_ROUNDING,
        "off the fixture's attenuation by {worst}, relative"
    );
}

// Plausible defect: state shared between views (one parameter buffer,
// pipeline map or target for the renderer), so the last view's effect or
// parameters apply to every view of a frame. The oracle is equivalence:
// two views of one frame of different sizes, one attenuating and one
// applying a second effect, each present what a rig of that view alone
// presents, and a third with no effect runs none.
#[test]
fn views_apply_their_own_effects() {
    let Some(gpu) = gpu() else {
        return;
    };
    let small = View {
        size: [96, 64],
        ..LENS
    };
    const DESATURATE: &str = r#"
struct EffectParams {
 amount:f32,
}
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let grey=dot(color,vec3(0.2126,0.7152,0.0722));
 return mix(color,vec3(grey*0.5),params.amount);
}
"#;
    let desaturate = |rig: &mut Rig| {
        let effect = rig
            .scene
            .add_hdr_effect(ShaderSource {
                wgsl: DESATURATE.into(),
                label: "desaturate".into(),
            })
            .unwrap();
        rig.scene
            .hdr_effect(effect, &0.75f32.to_le_bytes())
            .unwrap()
    };
    let alone = {
        let mut first = rig(&gpu, LENS, Antialiasing::Off);
        first.render(0);
        let mut second = rig(&gpu, small, Antialiasing::Off);
        second.views[0].input.hdr_effect = Some(desaturate(&mut second));
        second.render(0);
        [
            first.read(DiagnosticTarget::HdrEffect),
            second.read(DiagnosticTarget::HdrEffect),
        ]
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    let second = rig.add_view(small, Antialiasing::Off);
    rig.views[second].input.hdr_effect = Some(desaturate(&mut rig));
    let third = rig.add_view(small, Antialiasing::Off);
    rig.views[third].input.hdr_effect = None;
    rig.render(0);
    assert!(
        rig.read_view(0, DiagnosticTarget::HdrEffect) == alone[0],
        "view 0 differs"
    );
    assert!(
        rig.read_view(second, DiagnosticTarget::HdrEffect) == alone[1],
        "view 1 differs"
    );
    assert!(
        rig.views[third]
            .view
            .diagnostic_target(DiagnosticTarget::HdrEffect)
            .is_none(),
        "the view without an effect ran one"
    );
}

// Plausible defect: the stages after the effect (depth of field, bloom and
// the tone map) reading the antialiased frame instead of the effect's, so
// the effect has no effect, or depth of field running first. The oracle
// is the stage order: under an effect that darkens to nothing, depth of
// field's focused frame is black, as is the tone-mapped frame (within its
// dither, an 8-bit code), though both planes and the sky are lit.
#[test]
fn the_stages_after_read_the_effects_frame() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    rig.views[0].input.hdr_effect = Some(attenuation(&mut rig, [1e4; 3]));
    rig.views[0].settings.depth_of_field = DepthOfField::Medium;
    rig.views[0].input.depth_of_field = DepthOfFieldParameters {
        focus_distance: NEAR,
        f_number: 1.,
        sensor_height: 0.024,
    };
    rig.views[0].settings.diagnostics.capture_tone_target = true;
    rig.render(0);
    let given = rig.read(DiagnosticTarget::Antialiased);
    assert!(
        given
            .texels
            .iter()
            .all(|texel| texel[0] >= SKY.min(RADIANCE)),
        "the fixture is lit"
    );
    let focused = rig.read(DiagnosticTarget::DepthOfField);
    assert!(
        focused.texels.iter().all(|texel| texel[..3] == [0.; 3]),
        "depth of field did not focus the effect's frame"
    );
    let tone_mapped = rig.read(DiagnosticTarget::ToneMapped);
    assert!(
        tone_mapped
            .texels
            .iter()
            .all(|texel| texel[..3].iter().all(|&c| c < 1. / 255.)),
        "the tone map did not take the effect's frame"
    );
}

/// `wgsl` added to `rig`'s scene and applied by view 0 with `params`.
fn apply(rig: &mut Rig, wgsl: &str, params: [f32; 4]) {
    let effect = rig
        .scene
        .add_hdr_effect(ShaderSource {
            wgsl: wgsl.into(),
            label: "context".into(),
        })
        .unwrap();
    rig.views[0].input.hdr_effect = Some(
        rig.scene
            .hdr_effect(effect, bytemuck::cast_slice(&params))
            .unwrap(),
    );
}

/// An effect that writes the pixel's world position, `eye + ray ×
/// distance`, offset by its parameters' xyz into positive values, and 0 at
/// the sky.
const WORLD: &str = r#"
struct EffectParams { offset:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 if ctx.view_depth>=SCENE_DEPTH_FAR {
  return vec3(0.);
 }
 return ctx.eye+ctx.ray*ctx.distance+params.offset.xyz;
}
"#;

// Plausible defects: the view's inverse not taken (or its transpose), the
// ray's y flipped or taken in view space, the eye of the render frame's
// origin rather than the camera's, or the sky given a distance. The
// oracle is the fixture: a camera 2 m right, 1.5 m up and 3 m back, turned
// 0.4 rad about +Y, sees a plane across z = −6, 14 m wide and 20 m high,
// and the sky about it; each pixel's ray from the lens's field of view and
// the camera's pose meets the plane where the effect must place it, and a
// pixel whose ray passes it shows the sky's mark. Pixels within 0.3 m of
// the plane's edges are left out; the half-float output holds positions
// offset by 20 m, 10 to 30, to within 0.008 m.
#[test]
fn the_context_places_each_pixel_in_the_world() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = Rig::new(&gpu, LENS, Antialiasing::Off, SKY);
    let [left, right, half] = [-10., 4., 10.];
    let quad = Quad {
        corners: [
            Vec3::new(left, -half, 0.),
            Vec3::new(right, -half, 0.),
            Vec3::new(right, half, 0.),
            Vec3::new(left, half, 0.),
        ],
        radiance: RADIANCE,
    };
    let shape = Shape {
        quads: vec![quad],
        blend: None,
    };
    rig.add(&shape, Pose::at(Vec3::new(0., 0., -6.)), 0);
    let pose = Pose {
        position: Vec3::new(2., 1.5, 3.),
        yaw: 0.4,
    };
    rig.look(pose);
    let offset = 20.;
    apply(&mut rig, WORLD, [offset, offset, offset, 0.]);
    rig.render(0);
    let effect = rig.read(DiagnosticTarget::HdrEffect);
    let camera = LENS.camera(pose);
    let (mut plane, mut sky) = (0, 0);
    for y in 0..LENS.size[1] {
        for x in 0..LENS.size[0] {
            let ray = LENS.ray(&camera, centre([x, y]));
            let hit = (ray.z < 0.).then(|| pose.position + ray * ((-6. - pose.position.z) / ray.z));
            let texel = effect.at([x, y]);
            let inside = |hit: Vec3, by: f32| {
                hit.x > left + by && hit.x < right - by && hit.y.abs() < half - by
            };
            match hit {
                Some(hit) if inside(hit, 0.3) => {
                    plane += 1;
                    for c in 0..3 {
                        let expected = hit[c] + offset;
                        assert!(
                            (texel[c] - expected).abs() <= 0.02,
                            "pixel {x},{y} channel {c}: {} for {expected}",
                            texel[c]
                        );
                    }
                }
                Some(hit) if inside(hit, -0.3) => {}
                _ => {
                    sky += 1;
                    assert_eq!(texel[..3], [0.; 3], "pixel {x},{y} is sky");
                }
            }
        }
    }
    assert!(
        plane > 1000 && sky > 1000,
        "{plane} plane and {sky} sky pixels"
    );
}

// Plausible defects: the exposure read from another texel or taken before
// the frame's stops, the contract's functions disagreeing with the
// context they say they give (a colour sampled half a pixel off, a depth
// of another texel), or the pixel's place in the wrong convention. The
// oracle is the contract: at an exposure of +1 stop the multiplier is 2;
// effect_color, effect_view_depth and effect_distance at the pixel's uv
// equal its colour, view depth and distance; uv × size is the pixel,
// whose centre lies at half a pixel; and size is the frame's, which the
// parameters carry. The effect writes the multiplier and the sums of the
// differences, which must read 2, and 0 and 0 to within f32 rounding, at
// every pixel, sky included.
#[test]
fn the_contracts_functions_and_values_agree_with_the_frame() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    rig.views[0].input.exposure = Exposure {
        stops: 1.,
        automatic: None,
    };
    let size = LENS.size.map(|s| s as f32);
    apply(
        &mut rig,
        r#"
struct EffectParams { size:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let sampled=effect_color(ctx.uv);
 let colour=abs(sampled.r-color.r)+abs(sampled.g-color.g)+abs(sampled.b-color.b);
 let place=abs(ctx.uv.x*ctx.size.x-ctx.pixel.x)+abs(ctx.uv.y*ctx.size.y-ctx.pixel.y)
  +abs(fract(ctx.pixel.x)-0.5)+abs(fract(ctx.pixel.y)-0.5)
  +abs(ctx.size.x-params.size.x)+abs(ctx.size.y-params.size.y);
 let depth=abs(effect_distance(ctx.uv)-ctx.distance)+abs(effect_view_depth(ctx.uv)-ctx.view_depth);
 return vec3(ctx.exposure,colour+place,depth);
}
"#,
        [size[0], size[1], 0., 0.],
    );
    rig.render(0);
    let effect = rig.read(DiagnosticTarget::HdrEffect);
    for (i, texel) in effect.texels.iter().enumerate() {
        assert_eq!(texel[0], 2., "texel {i}'s exposure");
        // Within f32 rounding of uv × size and of bilinear weights at a
        // texel's centre: a few ulps at these magnitudes.
        assert!(
            texel[1] <= 1e-4 && texel[2] <= 1e-4,
            "texel {i}: {:?}",
            &texel[..3]
        );
    }
}

// Plausible defect: the phase not reaching the effect, or taken from the
// f32 time, which past an hour has lost the precision the phase keeps. The
// oracle is the contract: 3601.5 s into a session the time is 3601.5,
// which the half-float output holds to 2, and the phase is where it falls
// in the hour, 1.5 s, which the effect scales back to seconds.
#[test]
fn the_time_and_phase_reach_the_effect() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    apply(
        &mut rig,
        r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return vec3(ctx.time,ctx.phase*3600.,0.);
}
"#,
        [0.; 4],
    );
    // Frames at 60 a second: 3601.5 s.
    rig.render(216_090);
    let texel = rig.read(DiagnosticTarget::HdrEffect).at([0, 0]);
    assert!((texel[0] - 3601.5).abs() <= 2., "time {}", texel[0]);
    assert!((texel[1] - 1.5).abs() <= 0.01, "phase {} s", texel[1]);
}

// Plausible defects: an orthographic camera's rays taken from its origin,
// so distances grow off the axis, or its sky given the far plane's depth
// (the device depth's clear value read as a surface). The oracle is the
// contract: under an orthographic projection a pixel's distance is its view
// depth, from the camera's plane, so each plane reads its own depth across
// it, and beyond the near plane's left edge, where neither plane lies,
// the sky reads SCENE_DEPTH_FAR, which the output holds as binary16's
// largest value.
#[test]
fn an_orthographic_camera_measures_from_its_plane() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = rig(&gpu, LENS, Antialiasing::Off);
    // 24 m across: the near plane spans 8 m left of the centre.
    let half = [12., 12. * LENS.size[1] as f32 / LENS.size[0] as f32];
    rig.views[0].input.camera.projection =
        camera::rh::proj::directx::orthographic(-half[0], half[0], -half[1], half[1], 100., 0.1);
    apply(
        &mut rig,
        r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return vec3(ctx.distance,ctx.view_depth,select(0.,1.,ctx.view_depth>=SCENE_DEPTH_FAR));
}
"#,
        [0.; 4],
    );
    rig.render(0);
    let effect = rig.read(DiagnosticTarget::HdrEffect);
    let metres = 2. * half[0] / LENS.size[0] as f32;
    let (mut near, mut far, mut sky) = (0, 0, 0);
    for y in 0..LENS.size[1] {
        for x in 0..LENS.size[0] {
            let at = (x as f32 + 0.5) * metres - half[0];
            let expected = if at < -4. * NEAR - 0.2 {
                sky += 1;
                [65504., 65504., 1.]
            } else if (-4. * NEAR + 0.2..-0.2).contains(&at) {
                near += 1;
                [NEAR, NEAR, 0.]
            } else if at > 0.2 {
                far += 1;
                [FAR, FAR, 0.]
            } else {
                continue;
            };
            let texel = effect.at([x, y]);
            for c in 0..3 {
                assert!(
                    (texel[c] - expected[c]).abs() <= 0.01 * expected[c].max(1.),
                    "pixel {x},{y}: {:?} for {expected:?}",
                    &texel[..3]
                );
            }
        }
    }
    assert!(
        near > 100 && far > 100 && sky > 100,
        "{near} near, {far} far, {sky} sky pixels"
    );
}

const SUN_SURFACE_SHADER: &str = r#"
struct ShaderParams { unused:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color=vec4(0.,0.,0.,s.base_color.a);
 out.emission=select(ctx.sun_dir*0.5+vec3(0.5),ctx.sun_color,ctx.pixel.y>=32.);
 return out;
}
"#;

const SUN_EFFECT_SHADER: &str = r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return select(ctx.sun_dir*0.5+vec3(0.5),ctx.sun_color,ctx.pixel.y>=32.);
}
"#;

fn assert_sun_sample(
    label: &str,
    encoded_dir: [f32; 4],
    color: [f32; 4],
    expected_dir: [f32; 3],
    expected_color: [f32; 3],
) {
    for c in 0..3 {
        let dir = encoded_dir[c] * 2. - 1.;
        assert!(
            (dir - expected_dir[c]).abs() <= 0.01,
            "{label}: sun_dir[{c}] = {dir}, expected {}",
            expected_dir[c]
        );
        assert!(
            (color[c] - expected_color[c]).abs() <= 0.01 * expected_color[c].max(1.),
            "{label}: sun_color[{c}] = {}, expected {}",
            color[c],
            expected_color[c]
        );
    }
}

// Plausible defects: `SurfaceContext` or `EffectContext` receiving an
// unnormalized or wrong-sign direction, raw color without illuminance,
// exposure/BRDF scaling, or missing blended-pass assignment.
#[test]
fn primary_sun_reaches_materials_and_effects() {
    let Some(gpu) = gpu() else {
        return;
    };
    let lens = View {
        size: [64, 64],
        fov_y: 1.0,
        near: 0.1,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    let shader = rig
        .scene
        .add_shader(ShaderSource {
            wgsl: SUN_SURFACE_SHADER.into(),
            label: "primary sun surface".into(),
        })
        .unwrap();
    let effect_id = rig
        .scene
        .add_hdr_effect(ShaderSource {
            wgsl: SUN_EFFECT_SHADER.into(),
            label: "primary sun effect".into(),
        })
        .unwrap();
    let effect = rig.scene.hdr_effect(effect_id, &[0u8; 16]).unwrap();

    let (opaque_left, left_pose) = plane(2., -1.);
    rig.add_shaded(&opaque_left, left_pose, 0, (shader, 0.), &[0u8; 16]);
    let (right_shape, right_pose) = plane(2., 1.);
    let blended_right = right_shape.blended(1.0);
    rig.add_shaded(&blended_right, right_pose, 0, (shader, 0.), &[0u8; 16]);

    rig.views[0].input.directional_lights[0] = Some(sgl_3d::DirectionalLight {
        direction: Vec3::new(3., -4., 0.),
        color: [0.25, 0.5, 0.75],
        illuminance: 4.,
        ..Default::default()
    });
    rig.views[0].input.hdr_effect = Some(effect);

    rig.render(0);
    let surface = rig.read(DiagnosticTarget::Composite);
    let hdr = rig.read(DiagnosticTarget::HdrEffect);

    let expected_dir = [-0.6, 0.8, 0.];
    let expected_color = [1., 2., 3.];
    assert_sun_sample(
        "opaque material",
        surface.at([16, 16]),
        surface.at([16, 48]),
        expected_dir,
        expected_color,
    );
    assert_sun_sample(
        "blended material",
        surface.at([48, 16]),
        surface.at([48, 48]),
        expected_dir,
        expected_color,
    );
    assert_sun_sample(
        "HDR effect",
        hdr.at([16, 16]),
        hdr.at([16, 48]),
        expected_dir,
        expected_color,
    );
}

// Plausible defect: primary sun leaked across views in one `Renderer::render`
// submission via shared renderer or stage state.
#[test]
fn primary_sun_is_view_local() {
    let Some(gpu) = gpu() else {
        return;
    };
    let lens = View {
        size: [64, 64],
        fov_y: 1.0,
        near: 0.1,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    let view1 = rig.add_view(lens, Antialiasing::Off);
    let shader = rig
        .scene
        .add_shader(ShaderSource {
            wgsl: SUN_SURFACE_SHADER.into(),
            label: "primary sun view-local surface".into(),
        })
        .unwrap();
    let effect_id = rig
        .scene
        .add_hdr_effect(ShaderSource {
            wgsl: SUN_EFFECT_SHADER.into(),
            label: "primary sun view-local effect".into(),
        })
        .unwrap();
    let effect = rig.scene.hdr_effect(effect_id, &[0u8; 16]).unwrap();

    let (left, left_pose) = plane(2., -1.);
    let (right, right_pose) = plane(2., 1.);
    rig.add_shaded(&left, left_pose, 0, (shader, 0.), &[0u8; 16]);
    rig.add_shaded(&right, right_pose, 0, (shader, 0.), &[0u8; 16]);

    rig.views[0].input.directional_lights[0] = Some(sgl_3d::DirectionalLight {
        direction: Vec3::new(3., -4., 0.),
        color: [0.5, 1.0, 0.25],
        illuminance: 2.,
        ..Default::default()
    });
    rig.views[0].input.hdr_effect = Some(effect);

    rig.views[view1].input.directional_lights[0] = Some(sgl_3d::DirectionalLight {
        direction: Vec3::new(0., -3., 4.),
        color: [0.25, 0.5, 1.0],
        illuminance: 4.,
        ..Default::default()
    });
    rig.views[view1].input.hdr_effect = Some(effect);

    // One submission rendering both views.
    rig.render(0);

    for (view, label, expected_dir, expected_color) in [
        (0, "view 0", [-0.6, 0.8, 0.], [1., 2., 0.5]),
        (view1, "view 1", [0., 0.6, -0.8], [1., 2., 4.]),
    ] {
        let surface = rig.read_view(view, DiagnosticTarget::Composite);
        let hdr = rig.read_view(view, DiagnosticTarget::HdrEffect);
        assert_sun_sample(
            &format!("{label} surface"),
            surface.at([16, 16]),
            surface.at([16, 48]),
            expected_dir,
            expected_color,
        );
        assert_sun_sample(
            &format!("{label} HDR effect"),
            hdr.at([16, 16]),
            hdr.at([16, 48]),
            expected_dir,
            expected_color,
        );
    }
}

/// Encodes `effect_normal(uv)` into positive linear RGB: exact `[0, 0, 0]` when
/// `effect_normal(uv)` is zero, else `n * 0.25 + 0.5` (strictly in `[0.25, 0.75]`),
/// so zero is unambiguous even next to a `+Z` surface `[0.5, 0.5, 0.75]`.
const NORMAL_READBACK: &str = r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let n=effect_normal(ctx.uv);
 if all(n==vec3(0.)) {
  return vec3(0.);
 }
 return n*0.25+vec3(0.5);
}
"#;

fn decode_normal_readback(texel: [f32; 4]) -> Vec3 {
    if texel[0] == 0. && texel[1] == 0. && texel[2] == 0. {
        return Vec3::ZERO;
    }
    Vec3::new(
        (texel[0] - 0.5) * 4.,
        (texel[1] - 0.5) * 4.,
        (texel[2] - 0.5) * 4.,
    )
}

fn solid_normal_image(n_tangent: Vec3) -> sgl_3d::asset::Image {
    let n = n_tangent.normalize();
    let enc = |v: f32| ((v * 0.5 + 0.5).clamp(0., 1.) * 255.).round() as u8;
    sgl_3d::asset::Image::Rgba8(image::RgbaImage::from_pixel(
        4,
        4,
        image::Rgba([enc(n.x), enc(n.y), enc(n.z), 255]),
    ))
}

fn oriented_quad(
    center: Vec3,
    right: Vec3,
    up: Vec3,
    material: sgl_3d::asset::Material,
    images: Vec<sgl_3d::asset::Image>,
) -> sgl_3d::asset::Asset {
    use sgl_3d::asset::{Asset, CpuMesh, Vertex};
    let n = right.cross(up).normalize();
    let t = right.normalize();
    let v = |sx: f32, sy: f32, u: f32, vv: f32| Vertex {
        position: (center + right * sx + up * sy).to_array(),
        normal: n.to_array(),
        tangent: [t.x, t.y, t.z, 1.],
        uv: [u, vv],
        uv1: [0.; 2],
        color: [1.; 4],
    };
    Asset {
        meshes: vec![CpuMesh {
            vertices: vec![
                v(-1., -1., 0., 1.),
                v(1., -1., 1., 1.),
                v(1., 1., 1., 0.),
                v(-1., 1., 0., 0.),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            material: 0,
            deformation: Default::default(),
        }],
        materials: vec![material],
        images,
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

// Plausible defects: sky decoding cleared octahedral (0,0) as +Z instead of
// returning zero, normals transformed into view space instead of world space,
// coated opaque surfaces returning coat normal instead of base normal, or
// unlit surfaces failing to return their shaded-side geometry normal.
#[test]
fn effect_normal_reads_world_normals_and_zeros_sky() {
    use sgl_3d::asset::{Material, MaterialTexture};
    use sgl_3d::glam::Mat4;
    use sgl_3d::{InstanceState, Mobility};
    let Some(gpu) = gpu() else {
        return;
    };
    let lens = View {
        size: [128, 96],
        fov_y: 1.0,
        near: 0.1,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.25);

    // 1. +Z plane on the left (right beside sky at the top-left corner).
    let plus_z = oriented_quad(
        Vec3::new(-1.5, -0.5, -4.),
        Vec3::X * 0.9,
        Vec3::Y * 0.9,
        Material {
            unlit: true,
            base: [0.5, 0.5, 0.5, 1.],
            ..Default::default()
        },
        Vec::new(),
    );
    // 2. Coated lit plane in the centre: geometry faces +Z, base normal map
    // tilts strongly toward +X, coat normal map tilts strongly toward +Y.
    let base_local = Vec3::new(0.6, 0., 0.8).normalize();
    let coat_local = Vec3::new(0., 0.7, 0.7141428).normalize();
    let coated = oriented_quad(
        Vec3::new(0., -0.5, -4.),
        Vec3::X * 0.9,
        Vec3::Y * 0.9,
        Material {
            base: [0.5, 0.5, 0.5, 1.],
            clearcoat: 1.0,
            coat_roughness: 0.1,
            normal_texture: Some(MaterialTexture::new(0)),
            coat_normal_texture: Some(MaterialTexture::new(1)),
            ..Default::default()
        },
        vec![
            solid_normal_image(base_local),
            solid_normal_image(coat_local),
        ],
    );
    // 3. Unlit tilted double-sided plane on the right, viewed from its back
    // side so shaded-side geometry normal flips to face the camera.
    let unlit_front_n = Vec3::new(0.5, 0.3, -0.8124038).normalize();
    let right_axis = Vec3::Y.cross(unlit_front_n).normalize();
    let up_axis = unlit_front_n.cross(right_axis).normalize();
    let unlit_back = oriented_quad(
        Vec3::new(1.5, -0.5, -4.),
        right_axis * 0.9,
        up_axis * 0.9,
        Material {
            unlit: true,
            double_sided: true,
            base: [0.5, 0.5, 0.5, 1.],
            ..Default::default()
        },
        Vec::new(),
    );

    for asset in [plus_z, coated, unlit_back] {
        let ids = rig.scene.add_asset(&gpu.device, &gpu.queue, asset).unwrap();
        rig.scene
            .add_instance(
                &gpu.device,
                &gpu.queue,
                InstanceState::new(ids.model),
                Mobility::Static,
            )
            .unwrap();
    }
    apply(&mut rig, NORMAL_READBACK, [0.; 4]);

    // Test both an axis-aligned camera and a rotated camera to verify normals
    // remain world-space invariant.
    let cameras = [
        (Vec3::ZERO, Vec3::new(0., 0., -4.)),
        (Vec3::new(0.6, 0.4, 0.5), Vec3::new(-0.1, -0.3, -4.)),
    ];
    for (frame, (eye, target)) in cameras.into_iter().enumerate() {
        let view = camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
        rig.views[0].input.camera.eye = eye;
        rig.views[0].input.camera.view = view;
        rig.render(frame as u32);
        let hdr = rig.read(DiagnosticTarget::HdrEffect);
        let proj_view = rig.views[0].input.camera.projection * view;
        let project = |world: Vec3| -> [u32; 2] {
            let clip = proj_view * world.extend(1.);
            let ndc = clip.truncate() / clip.w;
            let x = ((ndc.x * 0.5 + 0.5) * lens.size[0] as f32).floor() as u32;
            let y = ((0.5 - ndc.y * 0.5) * lens.size[1] as f32).floor() as u32;
            [x, y]
        };

        // Sky at top row: exact [0, 0, 0].
        assert_eq!(
            hdr.at([lens.size[0] / 2, 2])[..3],
            [0., 0., 0.],
            "frame {frame}: sky must return exact zero normal"
        );
        // +Z plane: world normal (0, 0, 1).
        let n_z = decode_normal_readback(hdr.at(project(Vec3::new(-1.5, -0.5, -4.))));
        assert!(
            (n_z - Vec3::Z).length() < 0.02,
            "frame {frame}: +Z plane normal {n_z:?}"
        );
        // Coated lit plane: returns mapped base normal (not coat normal).
        let n_coated = decode_normal_readback(hdr.at(project(Vec3::new(0., -0.5, -4.))));
        assert!(
            (n_coated - base_local).length() < 0.03,
            "frame {frame}: coated plane must return base normal {base_local:?}, got {n_coated:?}"
        );
        // Double-sided unlit plane viewed from back: returns flipped geometry normal (-unlit_front_n).
        let expected_unlit = -unlit_front_n;
        let n_unlit = decode_normal_readback(hdr.at(project(Vec3::new(1.5, -0.5, -4.))));
        assert!(
            (n_unlit - expected_unlit).length() < 0.02,
            "frame {frame}: unlit back-face normal expected {expected_unlit:?}, got {n_unlit:?}"
        );
    }
    let _ = Mat4::IDENTITY;
}

// Plausible defects: instances sharing one material sharing a mask, masks lost
// across set_instance / set_instance_material_override / set_model, stale mask
// leaking after remove_instance + slot reuse, or invalid InstanceId mutating
// scene state instead of returning SceneError::UnknownInstance.
#[test]
fn instance_effect_mask_survives_edits_and_resets_on_reuse() {
    use sgl_3d::glam::Mat4;
    use sgl_3d::{InstanceState, MaterialOverride, Mobility, SceneError};
    let Some(gpu) = gpu() else {
        return;
    };
    let lens = View {
        size: [96, 64],
        fov_y: 1.0,
        near: 0.1,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.25);

    // One shared model & material for two side-by-side instances.
    let panel = oriented_quad(
        Vec3::ZERO,
        Vec3::X * 0.7,
        Vec3::Y * 0.7,
        sgl_3d::asset::Material {
            unlit: true,
            base: [0.5, 0.5, 0.5, 1.],
            ..Default::default()
        },
        Vec::new(),
    );
    let shared = rig.scene.add_asset(&gpu.device, &gpu.queue, panel).unwrap();
    let alt = rig
        .scene
        .add_asset(
            &gpu.device,
            &gpu.queue,
            oriented_quad(
                Vec3::ZERO,
                Vec3::X * 0.7,
                Vec3::Y * 0.7,
                sgl_3d::asset::Material {
                    unlit: true,
                    base: [0.7, 0.7, 0.7, 1.],
                    ..Default::default()
                },
                Vec::new(),
            ),
        )
        .unwrap();
    let left_pose = Mat4::from_translation(Vec3::new(-1.0, 0., -3.));
    let right_pose = Mat4::from_translation(Vec3::new(1.0, 0., -3.));
    let left = rig
        .scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState {
                pose: left_pose,
                ..InstanceState::new(shared.model)
            },
            Mobility::Moving,
        )
        .unwrap();
    let right = rig
        .scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState {
                pose: right_pose,
                ..InstanceState::new(shared.model)
            },
            Mobility::Moving,
        )
        .unwrap();

    apply(
        &mut rig,
        r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return vec3(f32(effect_mask(ctx.uv)),0.,0.);
}
"#,
        [0.; 4],
    );

    let left_px = [lens.size[0] / 4, lens.size[1] / 2];
    let right_px = [3 * lens.size[0] / 4, lens.size[1] / 2];
    let sky_px = [lens.size[0] / 2, 2];

    // Defaults are 0.
    rig.render(0);
    let hdr = rig.read(DiagnosticTarget::HdrEffect);
    assert_eq!(hdr.at(left_px)[0], 0.);
    assert_eq!(hdr.at(right_px)[0], 0.);
    assert_eq!(hdr.at(sky_px)[0], 0.);

    // Distinct masks across two instances sharing one material: 1 and 255.
    rig.scene.set_instance_effect_mask(left, 1).unwrap();
    rig.scene.set_instance_effect_mask(right, 255).unwrap();
    rig.render(1);
    let hdr = rig.read(DiagnosticTarget::HdrEffect);
    assert_eq!(hdr.at(left_px)[0], 1.);
    assert_eq!(hdr.at(right_px)[0], 255.);
    assert_eq!(hdr.at(sky_px)[0], 0.);

    // Edit left to 127, clear right to 0.
    rig.scene.set_instance_effect_mask(left, 127).unwrap();
    rig.scene.set_instance_effect_mask(right, 0).unwrap();
    rig.render(2);
    let hdr = rig.read(DiagnosticTarget::HdrEffect);
    assert_eq!(hdr.at(left_px)[0], 127.);
    assert_eq!(hdr.at(right_px)[0], 0.);

    // Survives set_instance (pose + model swap) and set_instance_material_override.
    rig.scene
        .set_instance(
            &gpu.queue,
            left,
            InstanceState {
                model: alt.model,
                pose: Mat4::from_translation(Vec3::new(-1.0, 0.05, -3.)),
                ..InstanceState::new(alt.model)
            },
        )
        .unwrap();
    rig.scene
        .set_instance_material_override(
            &gpu.queue,
            left,
            Some(MaterialOverride {
                tint: [0.9, 0.8, 0.7],
                ..Default::default()
            }),
        )
        .unwrap();
    rig.render(3);
    assert_eq!(rig.read(DiagnosticTarget::HdrEffect).at(left_px)[0], 127.);

    // Remove left -> invalid id returns UnknownInstance; reusing slot starts at 0.
    rig.scene.remove_instance(left).unwrap();
    assert!(matches!(
        rig.scene.set_instance_effect_mask(left, 99),
        Err(SceneError::UnknownInstance)
    ));
    let reused = rig
        .scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState {
                pose: left_pose,
                ..InstanceState::new(shared.model)
            },
            Mobility::Static,
        )
        .unwrap();
    assert_ne!(reused, left, "reused slot must carry a fresh generation");
    assert_eq!(
        sgl_3d::diagnostics::source_id(reused),
        sgl_3d::diagnostics::source_id(left),
        "slot was reused"
    );
    rig.render(4);
    assert_eq!(
        rig.read(DiagnosticTarget::HdrEffect).at(left_px)[0],
        0.,
        "reused instance slot must reset effect_mask to 0"
    );
}

// Plausible defects: masked sprite leaking the tagged opaque surface's normal
// or mask behind it, blended reflection receiver failing to override opaque or
// farther masked sprite with its traced-lobe normal and receiver mask, or a
// nearer masked sprite failing to zero a farther receiver.
#[test]
fn receiver_and_masked_sprite_normals_and_masks() {
    use sgl_3d::asset::{Image as AssetImage, Material, MaterialTexture};
    use sgl_3d::glam::Vec2;
    use sgl_3d::sprite::{Sprite, SpriteBatch, SpriteBlend};
    use sgl_3d::{AlphaMode, InstanceState, Mobility};
    let Some(gpu) = gpu() else {
        return;
    };
    let lens = View {
        size: [128, 96],
        fov_y: 1.0,
        near: 0.1,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.25);

    // Tagged opaque backdrop plane at z = -6 covering whole frame: mask 42, normal +Z.
    let bg = rig
        .scene
        .add_asset(
            &gpu.device,
            &gpu.queue,
            oriented_quad(
                Vec3::new(0., 0., -6.),
                Vec3::X * 12.,
                Vec3::Y * 12.,
                Material {
                    unlit: true,
                    base: [0.4, 0.4, 0.4, 1.],
                    ..Default::default()
                },
                Vec::new(),
            ),
        )
        .unwrap();
    let bg_inst = rig
        .scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState::new(bg.model),
            Mobility::Static,
        )
        .unwrap();
    rig.scene.set_instance_effect_mask(bg_inst, 42).unwrap();

    // Coated blended reflection receiver on the right half at z = -3:
    // base normal tilts +X, coat normal tilts +Y -> traced lobe is coat (+Y tilt)!
    let base_n = Vec3::new(0.6, 0., 0.8).normalize();
    let coat_n = Vec3::new(0., 0.6, 0.8).normalize();
    let recv = rig
        .scene
        .add_asset(
            &gpu.device,
            &gpu.queue,
            oriented_quad(
                Vec3::new(1.0, 0., -3.),
                Vec3::X * 1.1,
                Vec3::Y * 1.5,
                Material {
                    alpha: AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    base: [0.5, 0.6, 0.7, 0.5],
                    clearcoat: 1.0,
                    coat_roughness: 0.05,
                    normal_texture: Some(MaterialTexture::new(0)),
                    coat_normal_texture: Some(MaterialTexture::new(1)),
                    ..Default::default()
                },
                vec![solid_normal_image(base_n), solid_normal_image(coat_n)],
            ),
        )
        .unwrap();
    let recv_inst = rig
        .scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState::new(recv.model),
            Mobility::Static,
        )
        .unwrap();
    rig.scene.set_instance_effect_mask(recv_inst, 199).unwrap();

    // Masked sprites:
    // 1) Left half at z = -4 (in front of opaque backdrop).
    // 2) Top-right at z = -4.5 (BEHIND the receiver at z = -3 -> receiver must win!).
    // 3) Bottom-right at z = -2 (IN FRONT of the receiver at z = -3 -> sprite must win!).
    let white_img = rig
        .scene
        .add_sprite_image(
            &gpu.device,
            &gpu.queue,
            &AssetImage::Rgba8(image::RgbaImage::from_pixel(
                4,
                4,
                image::Rgba([255, 255, 255, 255]),
            )),
        )
        .unwrap();
    let batch = rig
        .scene
        .add_sprite_batch(&SpriteBatch {
            blend: SpriteBlend::Masked { cutoff: 0.5 },
            ..SpriteBatch::new(white_img)
        })
        .unwrap();
    rig.scene
        .set_sprites(
            &gpu.device,
            &gpu.queue,
            batch,
            &[
                Sprite::new(Vec3::new(-1.3, 0., -4.), Vec2::new(1.5, 1.5)),
                Sprite::new(Vec3::new(1.3, 0.8, -4.5), Vec2::new(1.2, 1.0)),
                Sprite::new(Vec3::new(0.6, -0.4, -2.), Vec2::new(0.8, 0.8)),
            ],
        )
        .unwrap();

    // Pass 1: read effect_normal.
    apply(&mut rig, NORMAL_READBACK, [0.; 4]);
    rig.render(0);
    let normals = rig.read(DiagnosticTarget::HdrEffect);

    // Pass 2: read effect_mask.
    apply(
        &mut rig,
        r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return vec3(f32(effect_mask(ctx.uv)),0.,0.);
}
"#,
        [0.; 4],
    );
    rig.render(1);
    let masks = rig.read(DiagnosticTarget::HdrEffect);

    let proj = rig.views[0].input.camera.projection * rig.views[0].input.camera.view;
    let px = |world: Vec3| -> [u32; 2] {
        let clip = proj * world.extend(1.);
        let ndc = clip.truncate() / clip.w;
        [
            ((ndc.x * 0.5 + 0.5) * lens.size[0] as f32).floor() as u32,
            ((0.5 - ndc.y * 0.5) * lens.size[1] as f32).floor() as u32,
        ]
    };

    // Plain opaque pixel (top-left outside sprite): normal +Z, mask 42.
    let opaque_p = px(Vec3::new(-3.2, 2.5, -6.));
    assert!((decode_normal_readback(normals.at(opaque_p)) - Vec3::Z).length() < 0.02);
    assert_eq!(masks.at(opaque_p)[0], 42.);

    // Masked sprite over tagged opaque: zero normal and zero mask!
    let sprite_over_opaque = px(Vec3::new(-1.3, 0., -4.));
    assert_eq!(normals.at(sprite_over_opaque)[..3], [0., 0., 0.]);
    assert_eq!(masks.at(sprite_over_opaque)[0], 0.);

    // Receiver nearer than farther masked sprite (top-right): coat normal + mask 199!
    let recv_over_sprite = px(Vec3::new(0.85, 0.5, -3.));
    let recv_n = decode_normal_readback(normals.at(recv_over_sprite));
    assert!(
        (recv_n - coat_n).length() < 0.03,
        "receiver must return its traced-lobe normal {coat_n:?}, got {recv_n:?}"
    );
    assert_eq!(masks.at(recv_over_sprite)[0], 199.);

    // Nearer masked sprite in front of receiver (bottom-right): zero normal and zero mask!
    let sprite_over_recv = px(Vec3::new(0.6, -0.4, -2.));
    assert_eq!(normals.at(sprite_over_recv)[..3], [0., 0., 0.]);
    assert_eq!(masks.at(sprite_over_recv)[0], 0.);
}

fn verify_render_aligned_normals_masks_and_edge_clamp(rig: &mut Rig, lens: View, margin: u32) {
    // Left half tilted +Y at z = -3 (mask 17), right half tilted -Y at z = -6 (mask 200).
    // At y = 0 (mid_y), depth is constant 3.0 on the left and 6.0 on the right with a
    // clean step at x = 0 so every pixel — including across the transition boundary —
    // must read depth, normal, and mask from the exact same render-size texel.
    let left_n = Vec3::new(0., 0.5, 0.8660254).normalize();
    let right_n = Vec3::new(0., -0.5, 0.8660254).normalize();
    let make = |side: f32, n: Vec3| {
        let right_v = Vec3::X;
        let x0 = if side < 0. { -10. } else { 0. };
        let x1 = if side < 0. { 0. } else { 10. };
        let z_base = if side < 0. { -3. } else { -6. };
        use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
        let v = |x: f32, y: f32| {
            // Plane through (0, 0, z_base) with normal n: z = z_base - (n.x * x + n.y * y) / n.z
            let z = z_base - (n.x * x + n.y * y) / n.z;
            Vertex {
                position: [x, y, z],
                normal: n.to_array(),
                tangent: [right_v.x, right_v.y, right_v.z, 1.],
                uv: [0.5, 0.5],
                uv1: [0.; 2],
                color: [1.; 4],
            }
        };
        Asset {
            meshes: vec![CpuMesh {
                vertices: vec![v(x0, -2.5), v(x1, -2.5), v(x1, 2.5), v(x0, 2.5)],
                indices: vec![0, 1, 2, 0, 2, 3],
                material: 0,
                deformation: Default::default(),
            }],
            materials: vec![Material {
                unlit: true,
                base: [0.5, 0.5, 0.5, 1.],
                ..Default::default()
            }],
            images: Vec::new(),
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        }
    };
    let left_ids = rig
        .scene
        .add_asset(&rig.gpu.device, &rig.gpu.queue, make(-1., left_n))
        .unwrap();
    let right_ids = rig
        .scene
        .add_asset(&rig.gpu.device, &rig.gpu.queue, make(1., right_n))
        .unwrap();
    let left_inst = rig
        .scene
        .add_instance(
            &rig.gpu.device,
            &rig.gpu.queue,
            sgl_3d::InstanceState::new(left_ids.model),
            sgl_3d::Mobility::Static,
        )
        .unwrap();
    let right_inst = rig
        .scene
        .add_instance(
            &rig.gpu.device,
            &rig.gpu.queue,
            sgl_3d::InstanceState::new(right_ids.model),
            sgl_3d::Mobility::Static,
        )
        .unwrap();
    rig.scene.set_instance_effect_mask(left_inst, 17).unwrap();
    rig.scene.set_instance_effect_mask(right_inst, 200).unwrap();

    // Row 0: sample out-of-bounds UVs (-0.25, 0.5) on left half and (1.25, 0.5)
    // on right half to verify clamping; interior rows: sample ctx.uv directly.
    apply(
        rig,
        r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 var uv=ctx.uv;
 if ctx.pixel.y<1. {
  uv=select(vec2(-0.25,0.5),vec2(1.25,0.5),ctx.uv.x>=0.5);
 }
 let n=effect_normal(uv);
 let m=f32(effect_mask(uv));
 return vec3(n.y*0.5+0.5,m,effect_view_depth(uv));
}
"#,
        [0.; 4],
    );
    for frame in 0..SETTLE {
        rig.render(frame);
    }
    let hdr = rig.read(DiagnosticTarget::HdrEffect);
    assert_eq!(hdr.size, lens.size);
    let split = lens.size[0] / 2;
    let mid_y = lens.size[1] / 2;
    let mut saw_left = false;
    let mut saw_right = false;
    for x in 0..lens.size[0] {
        let texel = hdr.at([x, mid_y]);
        let ny = texel[0] * 2. - 1.;
        let depth = texel[2];
        // Every pixel — including right across the transition boundary — must
        // read normal, mask, and view depth from the exact same render-size texel.
        let is_left = depth < 4.5;
        let (exp_ny, exp_m) = if is_left {
            saw_left = true;
            (left_n.y, 17.)
        } else {
            saw_right = true;
            (right_n.y, 200.)
        };
        assert!(
            (ny - exp_ny).abs() < 0.03 && texel[1] == exp_m,
            "pixel {x},{mid_y} (depth={depth}): ny={ny} (exp {exp_ny}), mask={} (exp {exp_m})",
            texel[1]
        );
        if x + margin < split {
            assert!(is_left, "interior left pixel {x} had depth {depth}");
        } else if x >= split + margin {
            assert!(!is_left, "interior right pixel {x} had depth {depth}");
        }
    }
    assert!(saw_left && saw_right, "row must span both surfaces");
    // Edge-clamped out-of-bounds UVs at row 0.
    let clamp_left = hdr.at([4, 0]);
    let clamp_right = hdr.at([lens.size[0] - 5, 0]);
    assert_eq!(clamp_left[1], 17., "negative UV must clamp to left edge");
    assert!((clamp_left[0] * 2. - 1. - left_n.y).abs() < 0.03);
    assert_eq!(clamp_right[1], 200., "UV > 1 must clamp to right edge");
    assert!((clamp_right[0] * 2. - 1. - right_n.y).abs() < 0.03);
}

// Plausible defect: effect_normal or effect_mask indexing G-buffer targets with
// scene-size ctx.pixel instead of clamped floor(uv * textureDimensions(effect_depth)),
// misaligning normals/masks under FSR3's non-integral render-vs-scene scale.
#[test]
fn under_fsr_normals_and_masks_align_with_render_depth_and_clamp_at_edges() {
    let Some(gpu) = fsr_gpu() else {
        return;
    };
    let mut rig = Rig::new(&gpu, LENS, Antialiasing::Fsr3, SKY);
    // Quality uses non-integral 1/1.5x scale (render != scene).
    rig.views[0].settings.fsr_quality = FsrQuality::Quality;
    verify_render_aligned_normals_masks_and_edge_clamp(&mut rig, LENS, 4);
    assert_ne!(
        rig.render_size(),
        LENS.size,
        "FSR Quality must render below scene size"
    );
}

// Companion TAA jitter + edge-clamping verification (runs on every GPU).
#[test]
fn under_taa_normals_and_masks_align_and_clamp_at_edges() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = Rig::new(&gpu, LENS, Antialiasing::Taa, SKY);
    verify_render_aligned_normals_masks_and_edge_clamp(&mut rig, LENS, 2);
}
