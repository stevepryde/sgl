//! The directional-light resolver under a procedural sky.
use super::{FrameShadow, directional_light, directional_shadow};
use crate::content::lighting::{DirectionalLight, DirectionalShadow, FrameEnvironment, Sky};
use crate::{Camera, FrameInput};
use glam::{Mat4, Vec3};
use wasm_bindgen_test::wasm_bindgen_test;

/// A frame seen from `eye` with one shadowed light whose centre stands
/// `elevation` radians above the horizontal, under `environment`.
fn input(environment: FrameEnvironment, eye: Vec3, elevation: f32) -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye,
    });
    input.environment = environment;
    input.directional_lights[0] = Some(DirectionalLight {
        direction: -Vec3::new(0., elevation.sin(), -elevation.cos()),
        illuminance: 1.,
        shadow: Some(DirectionalShadow::default()),
        ..DirectionalLight::default()
    });
    input
}

// Plausible defects: a sun below the planet's horizon still lighting surfaces
// through the planet, or still casting the frame's shadow (and so its
// cascades and its ray-traced shadow slot). The oracle is the spec: a light
// whose disc is wholly below the horizon is off and casts no shadow. From
// 1 m above the ground the horizon dips by acos(R / (R + 1)), about 0.03°;
// a sun whose centre is 1° below the horizontal has its 0.53° disc wholly
// below it. Under a map the same light is on: the sky is what turns it off.
#[wasm_bindgen_test(unsupported = test)]
fn a_light_wholly_below_the_horizon_is_off_and_casts_no_shadow() {
    let eye = Vec3::new(0., 1., 0.);
    let sky = FrameEnvironment::Sky(Sky::default());
    let below = input(sky, eye, -1f32.to_radians());
    assert_eq!(directional_light(&below, 0, eye), None);
    assert_eq!(directional_shadow(&below, eye), None);
    let shadow = FrameShadow::camera(
        &below,
        1024,
        crate::view::effective::ShadowFilter::default(),
        0,
        glam::DVec3::ZERO,
        true,
    );
    assert_eq!(shadow.light, None);
    let mapped = input(FrameEnvironment::None, eye, -1f32.to_radians());
    assert!(directional_light(&mapped, 0, eye).is_some());
    assert!(directional_shadow(&mapped, eye).is_some());
    // Well above the horizon the sky keeps it on, with its shadow.
    let above = input(sky, eye, 10f32.to_radians());
    assert!(directional_light(&above, 0, eye).is_some());
    assert_eq!(
        directional_shadow(&above, eye).map(|(index, _)| index),
        Some(0)
    );
}

// Plausible defect: a light whose centre has set below the horizon while
// part of its disc still shows takes the transmittance of a path that ends
// on the ground a few hundred metres off, so the setting sun turns white and
// several times brighter. The oracle is physical: the air toward a lower
// light is never thinner, and less of its disc shows, so as a light falls
// from above the horizon to wholly below it its colour, and its disc's
// radiance in the backdrop until the disc is gone, never rise in any channel.
// From 2 m up the horizon dips 0.045°; elevations from 1° to -1° in steps of
// 0.002° take the 0.53° disc across it.
#[wasm_bindgen_test(unsupported = test)]
fn a_setting_light_never_brightens() {
    let eye = Vec3::new(0., 2., 0.);
    let sky = FrameEnvironment::Sky(Sky::default());
    let mut previous: Option<([f32; 3], [f32; 3])> = None;
    for step in 0..=1000 {
        let elevation = (1. - 0.002 * step as f32).to_radians();
        let setting = input(sky, eye, elevation);
        let color = directional_light(&setting, 0, eye)
            .map_or([0.; 3], |light| light.color.map(|c| c * light.illuminance));
        let (_, discs) = super::sky_backdrop(&setting, eye);
        let disc = [discs[0][0], discs[0][1], discs[0][2]];
        if let Some((last_color, last_disc)) = previous {
            for c in 0..3 {
                assert!(
                    color[c] <= last_color[c] * (1. + 1e-5)
                        && disc[c] <= last_disc[c] * (1. + 1e-5),
                    "at {}°, channel {c}: light {} after {}, disc {} after {}",
                    elevation.to_degrees(),
                    color[c],
                    last_color[c],
                    disc[c],
                    last_disc[c]
                );
            }
        }
        previous = Some((color, disc));
    }
    assert_eq!(previous.map(|(color, _)| color), Some([0.; 3]));
}

// Plausible defects: primary sun selection picking the brighter or
// shadow-casting slot instead of the first active slot in order, skipping an
// active black light, returning unnormalized direction, or leaving non-zero
// fields when no active directional light reaches the view.
#[wasm_bindgen_test(unsupported = test)]
fn primary_sun_follows_active_slot_order() {
    let eye = Vec3::ZERO;
    let resolve = |lights: [Option<DirectionalLight>; 2]| {
        let mut frame_input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye,
        });
        frame_input.directional_lights = lights;
        super::frame_uniform(
            &frame_input,
            eye,
            &FrameShadow::default(),
            None,
            None,
            &Default::default(),
        )
        .primary_sun
    };
    let light = |dir: Vec3, color: [f32; 3], illuminance: f32, shadow: bool| DirectionalLight {
        direction: dir,
        color,
        illuminance,
        shadow: shadow.then(DirectionalShadow::default),
        ..DirectionalLight::default()
    };
    let assert_sun = |label: &str,
                      got: crate::shading::uniforms::PrimarySunUniform,
                      dir: [f32; 3],
                      color: [f32; 3]| {
        for c in 0..3 {
            assert!(
                (got.sun_dir[c] - dir[c]).abs() < 1e-6,
                "{label}: sun_dir[{c}] = {}, expected {}",
                got.sun_dir[c],
                dir[c]
            );
            assert!(
                (got.sun_color[c] - color[c]).abs() < 1e-6,
                "{label}: sun_color[{c}] = {}, expected {}",
                got.sun_color[c],
                color[c]
            );
        }
    };

    // Absent.
    assert_sun("absent", resolve([None, None]), [0.; 3], [0.; 3]);
    // Zero-length direction.
    assert_sun(
        "zero-length",
        resolve([Some(light(Vec3::ZERO, [1.; 3], 4., false)), None]),
        [0.; 3],
        [0.; 3],
    );
    // Zero illuminance.
    assert_sun(
        "zero-illuminance",
        resolve([
            Some(light(Vec3::new(3., -4., 0.), [1.; 3], 0., false)),
            None,
        ]),
        [0.; 3],
        [0.; 3],
    );
    // Second-only active.
    assert_sun(
        "second-only",
        resolve([
            None,
            Some(light(Vec3::new(3., -4., 0.), [0.25, 0.5, 0.75], 4., false)),
        ]),
        [-0.6, 0.8, 0.],
        [1., 2., 3.],
    );
    // Two active: first wins.
    assert_sun(
        "two-active",
        resolve([
            Some(light(Vec3::new(3., -4., 0.), [0.25, 0.5, 0.75], 4., false)),
            Some(light(Vec3::new(0., -3., 4.), [1., 1., 1.], 2., false)),
        ]),
        [-0.6, 0.8, 0.],
        [1., 2., 3.],
    );
    // Brighter second: first still wins.
    assert_sun(
        "brighter-second",
        resolve([
            Some(light(Vec3::new(3., -4., 0.), [0.25, 0.5, 0.75], 1., false)),
            Some(light(Vec3::new(0., -3., 4.), [1., 1., 1.], 100., false)),
        ]),
        [-0.6, 0.8, 0.],
        [0.25, 0.5, 0.75],
    );
    // Shadow-casting second: unshadowed first still wins.
    assert_sun(
        "shadow-casting-second",
        resolve([
            Some(light(Vec3::new(3., -4., 0.), [0.5, 0.25, 0.75], 2., false)),
            Some(light(Vec3::new(0., -3., 4.), [1., 1., 1.], 10., true)),
        ]),
        [-0.6, 0.8, 0.],
        [1., 0.5, 1.5],
    );
    // Active black light: preserves direction and returns black (does not fall through to slot 1).
    assert_sun(
        "active-black",
        resolve([
            Some(light(Vec3::new(3., -4., 0.), [0.; 3], 4., false)),
            Some(light(Vec3::new(0., -3., 4.), [1., 1., 1.], 10., false)),
        ]),
        [-0.6, 0.8, 0.],
        [0.; 3],
    );

    // Under a procedural sky, a slot-0 sun fully below the horizon falls
    // through to an active above-horizon slot-1 sun, and a sun straddling the
    // horizon scales its resolved colour by the visible disc fraction.
    let resolve_sky = |sky_eye: Vec3, lights: [Option<DirectionalLight>; 2]| {
        let mut input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: sky_eye,
        });
        input.environment = FrameEnvironment::Sky(Sky::default());
        input.directional_lights = lights;
        super::frame_uniform(
            &input,
            sky_eye,
            &FrameShadow::default(),
            None,
            None,
            &Default::default(),
        )
        .primary_sun
    };
    let below = DirectionalLight {
        direction: Vec3::new(0., 0.1, -1.).normalize(), // shines upward -> light is below horizon
        color: [1., 1., 1.],
        illuminance: 10.,
        ..DirectionalLight::default()
    };
    let above = DirectionalLight {
        direction: Vec3::NEG_Y, // zenith
        color: [0.5, 0.75, 1.],
        illuminance: 4.,
        ..DirectionalLight::default()
    };
    let sky_eye = Vec3::new(0., 2., 0.);
    let fallthrough = resolve_sky(sky_eye, [Some(below), Some(above)]);
    assert!(
        (Vec3::from(fallthrough.sun_dir) - Vec3::Y).length() < 1e-6,
        "below-horizon slot 0 must fall through to slot 1: {:?}",
        fallthrough.sun_dir
    );
    let slot1_alone = resolve_sky(sky_eye, [None, Some(above)]);
    assert_sun(
        "below-horizon-fallthrough",
        fallthrough,
        slot1_alone.sun_dir,
        slot1_alone.sun_color,
    );

    // Partial disc visibility: a wide sun centred on the geometric horizon
    // (eye at y = 0 -> horizon dip is 0, half the disc above) has strictly
    // positive colour below a full-disc sun just above the horizon.
    let mut horizon = DirectionalLight {
        direction: Vec3::NEG_Z,
        color: [1., 1., 1.],
        illuminance: 10.,
        angular_diameter: 2.0f32.to_radians(),
        ..DirectionalLight::default()
    };
    let half_disc = resolve_sky(Vec3::ZERO, [Some(horizon), None]);
    horizon.direction = Vec3::new(
        0.,
        -(1.5f32.to_radians().sin()),
        -(1.5f32.to_radians().cos()),
    );
    let full_disc = resolve_sky(Vec3::ZERO, [Some(horizon), None]);
    for c in 0..3 {
        assert!(
            half_disc.sun_color[c] > 0. && half_disc.sun_color[c] < full_disc.sun_color[c],
            "channel {c}: partial disc {} vs full disc {}",
            half_disc.sun_color[c],
            full_disc.sun_color[c]
        );
    }
}
