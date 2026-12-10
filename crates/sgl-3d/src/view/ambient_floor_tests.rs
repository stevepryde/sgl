//! Sanitization and uniform packing of `FrameInput::ambient_floor`.
use super::pack_ambient_floor;
use crate::content::lighting::AmbientFloor;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test(unsupported = test)]
fn ambient_floor_default_is_inactive_and_sanitizes_invalid_values() {
    let off = pack_ambient_floor(AmbientFloor::DEFAULT);
    assert!(!off.active);
    assert_eq!(off.sky, [0.; 3]);
    assert_eq!(off.ground, [0.; 3]);
    assert_eq!(off.near, 0.);
    assert_eq!(off.far, 32.);
    assert_eq!(off.far_scale, 0.);

    // Negative / NaN / infinite inputs sanitize without activating the flag when intensity <= 0.
    let bad = pack_ambient_floor(AmbientFloor {
        sky_color: [-1., f32::NAN, f32::INFINITY],
        ground_color: [1., 1., 1.],
        intensity: f32::NAN,
        near_distance: -5.,
        far_distance: f32::INFINITY,
        far_scale: f32::NAN,
    });
    assert!(!bad.active);
    assert_eq!(bad.sky, [0.; 3]);
    assert_eq!(bad.ground, [0.; 3]);
    assert_eq!(bad.near, 0.);
    assert_eq!(bad.far, 0.);
    assert_eq!(bad.far_scale, 0.);
}

#[wasm_bindgen_test(unsupported = test)]
fn ambient_floor_scales_by_inv_pi_and_clamps_distance_and_far_scale() {
    let packed = pack_ambient_floor(AmbientFloor {
        sky_color: [0.5, -0.2, 1.0],
        ground_color: [0.25, f32::NAN, 0.0],
        intensity: std::f32::consts::PI * 2.,
        near_distance: 10.,
        far_distance: 4., // < near_distance -> clamped to near_distance
        far_scale: 1.5,   // > 1 -> clamped to 1
    });
    assert!(packed.active);
    assert!((packed.sky[0] - 1.0).abs() < 1e-6);
    assert_eq!(packed.sky[1], 0.);
    assert!((packed.sky[2] - 2.0).abs() < 1e-6);
    assert!((packed.ground[0] - 0.5).abs() < 1e-6);
    assert_eq!(packed.ground[1], 0.);
    assert_eq!(packed.ground[2], 0.);
    assert_eq!(packed.near, 10.);
    assert_eq!(packed.far, 10.);
    assert_eq!(packed.far_scale, 1.);
}
