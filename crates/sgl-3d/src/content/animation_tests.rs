//! Clips sampled, blended and layered, against values worked by hand from
//! the glTF 2.0 specification's interpolation formulas (Appendix C) and
//! three.js's additive mode, never from the code under test.
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use glam::{Quat, Vec3};
use wasm_bindgen_test::wasm_bindgen_test;

use super::{BoneMask, IkWorkspace, Inertializer, LookAtBone, Pose, TwoBoneIk, Wrap};
use crate::deformation::{
    Channel, ChannelValues, Clip, Interpolation, MorphWeight, Node, Rig, Transform,
};

const TOLERANCE: f32 = 1e-5;

fn node(parent: Option<usize>, rest: Transform) -> Node {
    Node {
        name: None,
        parent,
        rest,
    }
}

/// A rig of `nodes` identity-rest nodes, each a root, with `morphs` morph
/// weights (node, rest).
fn rig(nodes: usize, morphs: &[(usize, f32)]) -> Rig {
    Rig {
        nodes: (0..nodes)
            .map(|_| node(None, Transform::IDENTITY))
            .collect(),
        morph_weights: morphs
            .iter()
            .map(|&(node, rest)| MorphWeight { node, rest })
            .collect(),
        ..Default::default()
    }
}

fn channel(
    node: usize,
    interpolation: Interpolation,
    times: &[f32],
    values: ChannelValues,
) -> Channel {
    Channel {
        node,
        interpolation,
        times: times.to_vec(),
        values,
    }
}

fn clip(channels: Vec<Channel>) -> Clip {
    Clip {
        name: None,
        channels,
    }
}

fn sampled(rig: &Rig, clip: &Clip, time: f32, wrap: Wrap) -> Pose {
    let mut pose = Pose::rest(rig);
    pose.sample(rig, clip, time, wrap);
    pose
}

#[track_caller]
fn assert_vec3(actual: Vec3, expected: Vec3) {
    assert!(
        actual.abs_diff_eq(expected, TOLERANCE),
        "{actual} is not {expected}"
    );
}

/// The same rotation: `q` and `-q` are one rotation.
#[track_caller]
fn assert_rotation(actual: Quat, expected: Quat) {
    assert!(
        (actual.length() - 1.).abs() < TOLERANCE,
        "{actual} is not a unit quaternion"
    );
    assert!(
        actual.abs_diff_eq(expected, TOLERANCE) || actual.abs_diff_eq(-expected, TOLERANCE),
        "{actual} is not {expected}"
    );
}

// Plausible defects: the fraction taken over the clip or a fixed interval
// instead of the keyframes' own span, or the wrong span chosen.
// Oracle: glTF's v = (1 - t)·v_k + t·v_k+1 with t = (time - t_k) / (t_k+1 - t_k),
// worked by hand for keys at 0, 1 and 4.
#[wasm_bindgen_test(unsupported = test)]
fn linear_translation_interpolates_within_unequal_key_intervals() {
    let rig = rig(1, &[]);
    let clip = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 1., 4.],
        ChannelValues::Translation(vec![
            Vec3::ZERO,
            Vec3::new(2., 0., 0.),
            Vec3::new(8., 4., 0.),
        ]),
    )]);
    let at = |time| sampled(&rig, &clip, time, Wrap::Clamp).nodes[0].translation;
    assert_vec3(at(0.5), Vec3::new(1., 0., 0.));
    // (2.5 - 1) / 3 = 0.5 of the way from (2, 0, 0) to (8, 4, 0).
    assert_vec3(at(2.5), Vec3::new(5., 2., 0.));
    // (3 - 1) / 3 = 2/3 of the way.
    assert_vec3(at(3.), Vec3::new(6., 8. / 3., 0.));
}

// Plausible defect: rotations interpolated component-wise without
// renormalising, or by an angle that is not linear in time.
// Oracle: slerp between two rotations about one axis turns the angle
// linearly: halfway from 0 to 90 degrees about Y is 45 degrees, and keys at
// 1 and 3 seconds put 2 seconds halfway between 90 and 180 degrees.
#[wasm_bindgen_test(unsupported = test)]
fn linear_rotation_turns_the_angle_linearly() {
    let rig = rig(1, &[]);
    let clip = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 1., 3.],
        ChannelValues::Rotation(vec![
            Quat::IDENTITY,
            Quat::from_rotation_y(FRAC_PI_2),
            Quat::from_rotation_y(PI),
        ]),
    )]);
    let at = |time| sampled(&rig, &clip, time, Wrap::Clamp).nodes[0].rotation;
    assert_rotation(at(0.5), Quat::from_rotation_y(FRAC_PI_4));
    assert_rotation(at(2.), Quat::from_rotation_y(0.75 * PI));
    assert_rotation(at(0.25), Quat::from_rotation_y(PI / 8.));
}

/// glTF's spherical linear interpolation (Appendix C), written out in f64:
/// a = acos(|d|), s = d / |d|, v = sin(a(1 - t)) / sin(a)·q0 + s·sin(at) / sin(a)·q1.
fn gltf_slerp(q0: [f64; 4], q1: [f64; 4], t: f64) -> Quat {
    let d: f64 = q0.iter().zip(&q1).map(|(a, b)| a * b).sum();
    let a = d.abs().acos();
    let s = d.signum();
    let k0 = (a * (1. - t)).sin() / a.sin();
    let k1 = s * (a * t).sin() / a.sin();
    let v: Vec<f64> = q0.iter().zip(&q1).map(|(a, b)| k0 * a + k1 * b).collect();
    Quat::from_xyzw(v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32)
}

// Plausible defect: a second key stored as the negated quaternion (the same
// rotation) interpolated the long way round, through the opposite
// orientation. Oracles: halfway from 0 to 170 degrees about Z the short
// way is 85 degrees (the long way, 265); and glTF's formula worked in f64
// for keys about a tilted axis at a fraction that is not a midpoint.
#[wasm_bindgen_test(unsupported = test)]
fn antipodal_linear_rotation_keys_take_the_shorter_way() {
    let rig = rig(1, &[]);
    let far = Quat::from_rotation_z(170f32.to_radians());
    let clip_z = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 1.],
        ChannelValues::Rotation(vec![Quat::IDENTITY, -far]),
    )]);
    let halfway = sampled(&rig, &clip_z, 0.5, Wrap::Clamp).nodes[0].rotation;
    assert_rotation(halfway, Quat::from_rotation_z(85f32.to_radians()));

    let axis = Vec3::new(1., 2., 2.).normalize();
    let from = Quat::from_axis_angle(axis, 0.3);
    let to = Quat::from_axis_angle(axis, 2.1);
    let clip_tilted = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 2.],
        ChannelValues::Rotation(vec![from, -to]),
    )]);
    let f64s = |q: Quat| q.to_array().map(f64::from);
    let expected = gltf_slerp(f64s(from), f64s(-to), 0.3);
    assert_rotation(
        sampled(&rig, &clip_tilted, 0.6, Wrap::Clamp).nodes[0].rotation,
        expected,
    );
    // The same rotation as the short way about the axis: 0.3 + 0.3·1.8.
    assert_rotation(expected, Quat::from_axis_angle(axis, 0.84));
}

// Plausible defects: tangents not scaled by the key interval, the wrong
// keyframe's tangent (in for out), or the in-tangent and out-tangent
// swapped in the keyframe triplet.
// Oracle: glTF's Hermite spline worked by hand. Keys at 0, 2 and 3 seconds:
// span 2 then span 1. Basis at t = 0.25: h00 = 0.84375, h10 = 0.140625,
// h01 = 0.15625, h11 = -0.046875; at t = 0.5: 0.5, 0.125, 0.5, -0.125.
#[wasm_bindgen_test(unsupported = test)]
fn cubic_spline_scales_tangents_by_the_key_interval() {
    let rig = rig(1, &[]);
    let x = |v: f32| Vec3::new(v, 0., 0.);
    // Keyframes: (in-tangent, value, out-tangent).
    let values = vec![
        x(100.),
        x(0.),
        x(1.), // key 0 at 0 s; its in-tangent is never used
        x(3.),
        x(1.),
        x(-2.), // key 1 at 2 s
        x(4.),
        x(5.),
        x(100.), // key 2 at 3 s; its out-tangent is never used
    ];
    let clip = clip(vec![channel(
        0,
        Interpolation::CubicSpline,
        &[0., 2., 3.],
        ChannelValues::Translation(values),
    )]);
    let at = |time| {
        sampled(&rig, &clip, time, Wrap::Clamp).nodes[0]
            .translation
            .x
    };
    // t = 0.5 s / 2 s = 0.25: 0.84375·0 + 2·0.140625·1 + 0.15625·1 + 2·(-0.046875)·3
    // = 0.28125 + 0.15625 - 0.28125 = 0.15625.
    assert!((at(0.5) - 0.15625).abs() < TOLERANCE, "{}", at(0.5));
    // t = 0.5 s / 1 s = 0.5: 0.5·1 + 1·0.125·(-2) + 0.5·5 + 1·(-0.125)·4
    // = 0.5 - 0.25 + 2.5 - 0.5 = 2.25.
    assert!((at(2.5) - 2.25).abs() < TOLERANCE, "{}", at(2.5));
    // At and outside the keys, the keyframe's value, not a tangent.
    assert!((at(2.) - 1.).abs() < TOLERANCE);
    assert!((at(-1.) - 0.).abs() < TOLERANCE);
    assert!((at(9.) - 5.).abs() < TOLERANCE);
}

// Plausible defect: a cubic-spline rotation left unnormalised, or slerped
// instead of splined. Oracle: with zero tangents the spline at the midpoint
// is the mean of the two keys (0.5·v0 + 0.5·v1); normalised, the mean of
// 0 and 90 degrees about X is 45 degrees. With non-zero tangents the
// result is glTF's spline worked by hand, normalised.
#[wasm_bindgen_test(unsupported = test)]
fn cubic_spline_rotations_are_normalised() {
    let rig = rig(1, &[]);
    let zero = Quat::from_xyzw(0., 0., 0., 0.);
    let quarter = Quat::from_rotation_x(FRAC_PI_2);
    let flat = clip(vec![channel(
        0,
        Interpolation::CubicSpline,
        &[0., 1.],
        ChannelValues::Rotation(vec![zero, Quat::IDENTITY, zero, zero, quarter, zero]),
    )]);
    assert_rotation(
        sampled(&rig, &flat, 0.5, Wrap::Clamp).nodes[0].rotation,
        Quat::from_rotation_x(FRAC_PI_4),
    );
    // Out-tangent (0, 0, 0, 1) on key 0, span 2, t = 0.5:
    // 0.5·(0, 0, 0, 1) + 2·0.125·(0, 0, 0, 1) + 0.5·(s, 0, 0, s) with
    // s = sin 45° = cos 45°, so (0.5s, 0, 0, 0.75 + 0.5s), normalised.
    let tangent = Quat::from_xyzw(0., 0., 0., 1.);
    let leaning = clip(vec![channel(
        0,
        Interpolation::CubicSpline,
        &[0., 2.],
        ChannelValues::Rotation(vec![zero, Quat::IDENTITY, tangent, zero, quarter, zero]),
    )]);
    let s = FRAC_PI_4.sin();
    let expected = Quat::from_xyzw(0.5 * s, 0., 0., 0.75 + 0.5 * s).normalize();
    assert_rotation(
        sampled(&rig, &leaning, 1., Wrap::Clamp).nodes[0].rotation,
        expected,
    );
}

// Plausible defects: a step key changing before its successor's time, times
// outside the keys extrapolated, or a loop wrapping by the wrong duration.
// Oracle: glTF's STEP holds v_k over [t_k, t_k+1), the first key before the
// start, the last after the end; a 2-second clip looped at 3.25 seconds
// samples 1.25 seconds.
#[wasm_bindgen_test(unsupported = test)]
fn step_holds_and_wrapping_clamps_or_loops() {
    let rig = rig(1, &[]);
    let x = |v: f32| Vec3::new(v, 0., 0.);
    let clip = clip(vec![channel(
        0,
        Interpolation::Step,
        &[0., 1., 2.],
        ChannelValues::Translation(vec![x(10.), x(20.), x(30.)]),
    )]);
    let at = |time, wrap| sampled(&rig, &clip, time, wrap).nodes[0].translation.x;
    assert_eq!(at(0.999, Wrap::Clamp), 10.);
    assert_eq!(at(1., Wrap::Clamp), 20.);
    assert_eq!(at(1.5, Wrap::Clamp), 20.);
    assert_eq!(at(-1., Wrap::Clamp), 10.);
    assert_eq!(at(3.25, Wrap::Clamp), 30.);
    assert_eq!(at(3.25, Wrap::Loop), 20.);
    assert_eq!(at(2.5, Wrap::Loop), 10.);
    assert_eq!(at(-0.5, Wrap::Loop), 20.);
    assert_eq!(at(f32::NAN, Wrap::Loop), 10.);
    assert_eq!(at(f32::NAN, Wrap::Clamp), 10.);
}

// Plausible defects: a property the clip does not animate left at the value
// the pose held from the previous clip, or zeroed instead of at rest.
// Oracle: the rig's rest values, set by the test.
#[wasm_bindgen_test(unsupported = test)]
fn a_channel_the_clip_lacks_keeps_its_rest_value() {
    let rest = Transform {
        translation: Vec3::new(0., 1., 0.),
        rotation: Quat::from_rotation_x(0.4),
        scale: Vec3::splat(2.),
    };
    let rig = Rig {
        nodes: vec![node(None, Transform::IDENTITY), node(Some(0), rest)],
        morph_weights: vec![MorphWeight { node: 1, rest: 0.3 }],
        ..Default::default()
    };
    let moves_node_1 = clip(vec![
        channel(
            1,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Rotation(vec![Quat::IDENTITY, Quat::from_rotation_y(1.)]),
        ),
        channel(
            1,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::MorphWeights(vec![0., 1.]),
        ),
    ]);
    let moves_node_0 = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 1.],
        ChannelValues::Translation(vec![Vec3::ZERO, Vec3::X]),
    )]);
    let mut pose = Pose::rest(&rig);
    pose.sample(&rig, &moves_node_1, 0.5, Wrap::Clamp);
    pose.sample(&rig, &moves_node_0, 0.5, Wrap::Clamp);
    assert_vec3(pose.nodes[0].translation, Vec3::new(0.5, 0., 0.));
    assert_eq!(pose.nodes[1], rest);
    assert_eq!(pose.morph_weights, vec![0.3]);
}

// Plausible defects: a crossfade weighted the wrong way round, rotations
// mixed the long way or unnormalised, morph weights left out of the blend.
// Oracle: lerp and same-axis slerp worked by hand.
#[wasm_bindgen_test(unsupported = test)]
fn two_clip_crossfade_weights_each_pose() {
    let rig = rig(1, &[(0, 0.)]);
    let still = clip(vec![channel(
        0,
        Interpolation::Step,
        &[0.],
        ChannelValues::MorphWeights(vec![1.]),
    )]);
    let turned = clip(vec![
        channel(
            0,
            Interpolation::Step,
            &[0.],
            ChannelValues::Translation(vec![Vec3::new(4., 0., 0.)]),
        ),
        // The negated quaternion of a quarter turn: the same rotation.
        channel(
            0,
            Interpolation::Step,
            &[0.],
            ChannelValues::Rotation(vec![-Quat::from_rotation_z(FRAC_PI_2)]),
        ),
        channel(
            0,
            Interpolation::Step,
            &[0.],
            ChannelValues::Scale(vec![Vec3::splat(3.)]),
        ),
    ]);
    let from = sampled(&rig, &still, 0., Wrap::Clamp);
    let to = sampled(&rig, &turned, 0., Wrap::Clamp);
    let blended = |weight| {
        let mut pose = from.clone();
        pose.blend(&to, weight);
        pose
    };
    assert_eq!(blended(0.), from);
    let all = blended(1.);
    assert_vec3(all.nodes[0].translation, Vec3::new(4., 0., 0.));
    assert_rotation(all.nodes[0].rotation, Quat::from_rotation_z(FRAC_PI_2));
    assert_eq!(all.morph_weights, vec![0.]);
    let quarter = blended(0.25);
    assert_vec3(quarter.nodes[0].translation, Vec3::new(1., 0., 0.));
    assert_rotation(quarter.nodes[0].rotation, Quat::from_rotation_z(PI / 8.));
    assert_vec3(quarter.nodes[0].scale, Vec3::splat(1.5));
    assert!((quarter.morph_weights[0] - 0.75).abs() < TOLERANCE);
    // Weights clamp to 0..=1.
    assert_eq!(blended(1.5), blended(1.));
    assert_eq!(blended(-1.), from);
}

// Plausible defects: the additive difference taken without the reference
// (the reference added twice), the rotation delta applied on the wrong side
// or as an absolute rotation, nodes the additive clip leaves alone moved,
// and morph weights replaced instead of added to.
// Oracle: three.js's additive mode worked by hand: an arm resting at 30
// degrees about X; an additive wave whose first frame, the reference, is
// 20 degrees about Z and whose last is that followed by 60 degrees about
// Y, so its delta (reference⁻¹ · additive) is 60 degrees about Y, applied
// after the base rotation. None of the three axes commute, so a delta
// taken or applied on the other side lands elsewhere. A translation, scale
// and morph weight add w·(a - r), with a reference that is not zero (or one
// for scale), so a difference that drops the reference or multiplies
// scales lands elsewhere.
#[wasm_bindgen_test(unsupported = test)]
fn additive_upper_body_and_morph_layer_on_the_base() {
    // Hips (0), spine (1), arm (2) and leg (3); the face's morph weight on
    // the spine.
    let arm_rest = Quat::from_rotation_x(30f32.to_radians());
    let rig = Rig {
        nodes: vec![
            node(None, Transform::IDENTITY),
            node(Some(0), Transform::IDENTITY),
            node(
                Some(1),
                Transform {
                    rotation: arm_rest,
                    scale: Vec3::splat(1.5),
                    ..Transform::IDENTITY
                },
            ),
            node(Some(0), Transform::IDENTITY),
        ],
        morph_weights: vec![MorphWeight { node: 1, rest: 0. }],
        ..Default::default()
    };
    let walk = clip(vec![
        channel(
            0,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Translation(vec![Vec3::ZERO, Vec3::new(0., 0., 2.)]),
        ),
        channel(
            3,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Rotation(vec![Quat::IDENTITY, Quat::from_rotation_x(1.)]),
        ),
        channel(
            1,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::MorphWeights(vec![0.2, 0.2]),
        ),
    ]);
    let wave = clip(vec![
        channel(
            2,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Rotation(vec![
                Quat::from_rotation_z(20f32.to_radians()),
                Quat::from_rotation_z(20f32.to_radians()) * Quat::from_rotation_y(PI / 3.),
            ]),
        ),
        channel(
            2,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Translation(vec![Vec3::Y, Vec3::new(0., 1.4, 0.)]),
        ),
        channel(
            2,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Scale(vec![Vec3::splat(2.), Vec3::splat(3.)]),
        ),
        channel(
            1,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::MorphWeights(vec![0.1, 0.7]),
        ),
    ]);
    let base = sampled(&rig, &walk, 0.5, Wrap::Clamp);
    let reference = sampled(&rig, &wave, 0., Wrap::Clamp);
    let additive = sampled(&rig, &wave, 1., Wrap::Clamp);
    let mut layered = base.clone();
    layered.add(&additive, &reference, 0.5);
    // Half of 60 degrees about Y, after the arm's rest.
    assert_rotation(
        layered.nodes[2].rotation,
        arm_rest * Quat::from_rotation_y(PI / 6.),
    );
    // The arm rests at the origin and scale 1.5: 0 + 0.5·(1.4 - 1) and
    // 1.5 + 0.5·(3 - 2).
    assert_vec3(layered.nodes[2].translation, Vec3::new(0., 0.2, 0.));
    assert_vec3(layered.nodes[2].scale, Vec3::splat(2.));
    // 0.2 + 0.5·(0.7 - 0.1).
    assert!((layered.morph_weights[0] - 0.5).abs() < TOLERANCE);
    for node in [0, 1, 3] {
        assert_vec3(
            layered.nodes[node].translation,
            base.nodes[node].translation,
        );
        assert_rotation(layered.nodes[node].rotation, base.nodes[node].rotation);
        assert_vec3(layered.nodes[node].scale, base.nodes[node].scale);
    }
    // At full weight the arm reaches its rest followed by the whole delta.
    let mut full = base.clone();
    full.add(&additive, &reference, 1.);
    assert_rotation(
        full.nodes[2].rotation,
        arm_rest * Quat::from_rotation_y(PI / 3.),
    );
    // A reference rotation that is not unit length (a game-built pose)
    // gives the same delta.
    let mut scaled_reference = reference.clone();
    scaled_reference.nodes[2].rotation = reference.nodes[2].rotation * 2.;
    let mut scaled = base.clone();
    scaled.add(&additive, &scaled_reference, 0.5);
    assert_rotation(scaled.nodes[2].rotation, layered.nodes[2].rotation);
    // A NaN weight adds nothing.
    let mut unweighted = base.clone();
    unweighted.add(&additive, &reference, f32::NAN);
    assert_eq!(unweighted, base);
}

// Plausible defects: a node's morph weights read with a single target's
// stride, or a cubic spline's weights read as (in, value, out) per target
// instead of all in-tangents, all values, then all out-tangents (glTF
// 3.11). Oracle: the Hermite basis at t = 0.5 (0.5, 0.125, 0.5, -0.125)
// worked by hand for two targets with distinct tangents.
#[wasm_bindgen_test(unsupported = test)]
fn morph_weights_follow_gltfs_keyframe_layout() {
    // Node 1's two weights follow node 0's one.
    let rig = rig(2, &[(0, 0.), (1, 0.), (1, 0.)]);
    #[rustfmt::skip]
    let cubic = clip(vec![channel(
        1,
        Interpolation::CubicSpline,
        &[0., 1.],
        ChannelValues::MorphWeights(vec![
            9., 9., /* values */ 0., 1., /* out */ 1., 0., // key 0
            2., -1., /* values */ 1., 0., /* out */ 9., 9., // key 1
        ]),
    )]);
    let pose = sampled(&rig, &cubic, 0.5, Wrap::Clamp);
    // Target 0: 0.5·0 + 0.125·1 + 0.5·1 - 0.125·2 = 0.375.
    // Target 1: 0.5·1 + 0.125·0 + 0.5·0 - 0.125·(-1) = 0.625.
    assert_eq!(pose.morph_weights[0], 0.);
    assert!(
        (pose.morph_weights[1] - 0.375).abs() < TOLERANCE,
        "{:?}",
        pose.morph_weights
    );
    assert!(
        (pose.morph_weights[2] - 0.625).abs() < TOLERANCE,
        "{:?}",
        pose.morph_weights
    );

    let linear = clip(vec![channel(
        1,
        Interpolation::Linear,
        &[0., 2.],
        ChannelValues::MorphWeights(vec![0., 1., 1., 0.]),
    )]);
    let pose = sampled(&rig, &linear, 0.5, Wrap::Clamp);
    assert_eq!(pose.morph_weights, vec![0., 0.25, 0.75]);
}

// Plausible defect: a game-built clip that does not fit the rig panics
// (an index out of range) or writes another node's or weight's value.
// Oracle: each such channel is skipped, leaving the rest pose.
#[wasm_bindgen_test(unsupported = test)]
fn channels_the_rig_cannot_take_are_skipped() {
    let rig = rig(2, &[(0, 0.5)]);
    let misfits = clip(vec![
        // A node the rig lacks.
        channel(
            7,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Translation(vec![Vec3::X; 2]),
        ),
        // Two keyframes, three values.
        channel(
            0,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::Translation(vec![Vec3::X; 3]),
        ),
        // A cubic spline with one value a keyframe.
        channel(
            0,
            Interpolation::CubicSpline,
            &[0., 1.],
            ChannelValues::Scale(vec![Vec3::X; 2]),
        ),
        // No keyframes.
        channel(
            0,
            Interpolation::Step,
            &[],
            ChannelValues::Rotation(Vec::new()),
        ),
        // Morph weights for a node without any, and with the wrong count.
        channel(
            1,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::MorphWeights(vec![1., 1.]),
        ),
        channel(
            0,
            Interpolation::Linear,
            &[0., 1.],
            ChannelValues::MorphWeights(vec![1.; 4]),
        ),
    ]);
    for time in [-1., 0., 0.5, 1., 2.] {
        assert_eq!(sampled(&rig, &misfits, time, Wrap::Loop), Pose::rest(&rig));
    }
}

/// `q`'s components as glTF's normalised signed 8-bit rotation keys hold
/// them, decoded: `round(127 c) / 127` (glTF 2.0, 3.11, Animations, and
/// 3.6.2.3, normalised integers), which leaves the key slightly off unit.
fn i8_key(q: Quat) -> Quat {
    Quat::from_array(q.to_array().map(|c| (c * 127.).round() / 127.))
}

/// `q` in f64, normalised.
fn unit_f64(q: Quat) -> [f64; 4] {
    let q = q.to_array().map(f64::from);
    let length = q.iter().map(|c| c * c).sum::<f64>().sqrt();
    q.map(|c| c / length)
}

// Plausible defect: linear rotation keys slerped as stored, so keys off
// unit (glTF's normalised 8-bit rotations, whose rounding leaves them up to
// about 1% off) take the angle between them from a cosine scaled by their
// lengths and weight their components unequally, turning the pose off the
// path between the rotations. Oracle: glTF's slerp (Appendix C) worked in
// f64 on the keys' rotations, the decoded keys normalised, at fractions
// that are not midpoints; and, for keys scaled by a half and by two, the
// angle about their shared axis turning linearly.
#[wasm_bindgen_test(unsupported = test)]
fn rotation_keys_off_unit_turn_between_their_rotations() {
    let rig = rig(1, &[]);
    let axis = Vec3::new(1., 2., 2.).normalize();
    let (from, to) = (
        i8_key(Quat::from_axis_angle(axis, 0.3)),
        i8_key(Quat::from_axis_angle(axis, 2.1)),
    );
    let quantized = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 1.],
        ChannelValues::Rotation(vec![from, to]),
    )]);
    for t in [0.2f32, 0.7] {
        assert_rotation(
            sampled(&rig, &quantized, t, Wrap::Clamp).nodes[0].rotation,
            gltf_slerp(unit_f64(from), unit_f64(to), f64::from(t)),
        );
    }
    let scaled = clip(vec![channel(
        0,
        Interpolation::Linear,
        &[0., 1.],
        ChannelValues::Rotation(vec![
            Quat::from_rotation_y(0.2) * 0.5,
            Quat::from_rotation_y(1.8) * 2.,
        ]),
    )]);
    assert_rotation(
        sampled(&rig, &scaled, 0.25, Wrap::Clamp).nodes[0].rotation,
        Quat::from_rotation_y(0.6),
    );
}

// Plausible defects: a zero quaternion in a pose (a game's degenerate
// rotation) blended or added as given, whose normalisation divides zero by
// zero and puts NaN in every joint matrix below it. A zero quaternion has
// no direction, so it is taken as no rotation, as sampling takes zero keys.
// Oracle: blends and additions with the identity in its place, worked by
// hand: halfway from it to 90 degrees about Y is 45 degrees, all the way
// toward it is the identity, and adding 60 degrees about Z to it gives 60
// degrees about Z, while a zero additive or reference adds no rotation.
#[wasm_bindgen_test(unsupported = test)]
fn a_zero_rotation_blends_and_adds_as_no_rotation() {
    let zero = Quat::from_xyzw(0., 0., 0., 0.);
    let pose = |rotation| Pose {
        nodes: vec![Transform {
            rotation,
            ..Transform::IDENTITY
        }],
        morph_weights: Vec::new(),
    };
    let quarter = Quat::from_rotation_y(FRAC_PI_2);
    let blended = |from, to, weight| {
        let mut blended = pose(from);
        blended.blend(&pose(to), weight);
        blended.nodes[0].rotation
    };
    assert_rotation(
        blended(zero, quarter, 0.5),
        Quat::from_rotation_y(FRAC_PI_4),
    );
    assert_rotation(
        blended(quarter, zero, 0.5),
        Quat::from_rotation_y(FRAC_PI_4),
    );
    assert_rotation(blended(quarter, zero, 1.), Quat::IDENTITY);
    assert_rotation(blended(zero, zero, 0.5), Quat::IDENTITY);

    let sixty = Quat::from_rotation_z(PI / 3.);
    let added = |base, additive, reference| {
        let mut added = pose(base);
        added.add(&pose(additive), &pose(reference), 1.);
        added.nodes[0].rotation
    };
    assert_rotation(added(zero, sixty, Quat::IDENTITY), sixty);
    assert_rotation(added(quarter, zero, Quat::IDENTITY), quarter);
    assert_rotation(added(quarter, sixty, zero), quarter * sixty);
}

#[wasm_bindgen_test(unsupported = test)]
fn negative_additive_weight_subtracts_node_and_morph_deltas() {
    let rest = Pose::rest(&rig(1, &[(0, 0.5)]));
    let mut layer = rest.clone();
    layer.nodes[0].translation = Vec3::X * 2.;
    layer.nodes[0].rotation = Quat::from_rotation_y(FRAC_PI_2);
    layer.nodes[0].scale = Vec3::splat(2.);
    layer.morph_weights[0] = 1.;

    let mut pose = rest.clone();
    pose.add(&layer, &rest, -0.5);
    assert_vec3(pose.nodes[0].translation, -Vec3::X);
    assert_rotation(pose.nodes[0].rotation, Quat::from_rotation_y(-FRAC_PI_4));
    assert_vec3(pose.nodes[0].scale, Vec3::splat(0.5));
    assert_eq!(pose.morph_weights, [0.25]);
}

#[wasm_bindgen_test(unsupported = test)]
fn subtree_layers_keep_siblings_and_morphs_independent() {
    let mut rig = rig(4, &[(2, 0.25)]);
    rig.nodes[0].parent = Some(2);
    rig.nodes[2].parent = Some(3);
    rig.nodes[1].parent = Some(3);
    let rest = Pose::rest(&rig);
    let mut layer = rest.clone();
    layer.nodes.fill(Transform {
        translation: Vec3::X * 4.,
        rotation: -Quat::from_rotation_y(FRAC_PI_2),
        scale: Vec3::splat(3.),
    });
    layer.morph_weights[0] = 1.;
    let mut mask = BoneMask::subtree(&rig, 2, 0.5);
    mask.set_node(2, 2.)
        .set_subtree(&rig, 99, 1.)
        .set_node(1, f32::NAN);
    let mut pose = rest.clone();
    pose.blend_masked(&layer, &mask, 1.);
    assert_vec3(pose.nodes[0].translation, Vec3::X * 2.);
    assert_rotation(pose.nodes[0].rotation, Quat::from_rotation_y(FRAC_PI_4));
    assert_vec3(pose.nodes[2].scale, Vec3::splat(3.));
    assert_eq!(pose.nodes[1], rest.nodes[1]);
    assert_eq!(pose.nodes[3], rest.nodes[3]);
    assert_eq!(pose.morph_weights, rest.morph_weights);
    let mut reference = rest.clone();
    reference.nodes[0].rotation = Quat::from_rotation_y(FRAC_PI_4);
    pose.add_masked(&layer, &reference, &mask, -2.);
    assert_rotation(pose.nodes[0].rotation, Quat::IDENTITY);
    assert_vec3(pose.nodes[0].translation, -Vec3::X * 2.);
    assert_eq!(pose.morph_weights, rest.morph_weights);
    mask.invert().set_morph_weight(0.5);
    pose.add_masked(&layer, &rest, &mask, 1.);
    assert_eq!(pose.morph_weights, [0.625]);
    assert_vec3(pose.nodes[1].translation, Vec3::X * 4.);
    assert_vec3(pose.nodes[2].translation, -Vec3::X * 4.);
    let kept = pose.clone();
    pose.blend_masked(&layer, &BoneMask::all(&rig), f32::NAN);
    pose.add_masked(&layer, &rest, &mask, f32::NAN);
    assert_eq!(pose, kept);
}

fn limb() -> Rig {
    let mut rig = rig(3, &[]);
    for i in 1..=2 {
        rig.nodes[i].parent = Some(i - 1);
        rig.nodes[i].rest.translation = Vec3::X;
    }
    rig
}

#[wasm_bindgen_test(unsupported = test)]
fn limb_hits_target_on_pole_side_and_blends_local_angles() {
    let rig = limb();
    let mut ws = IkWorkspace::default();
    let chain = TwoBoneIk::new(0, 1, 2);
    let target = Vec3::X + Vec3::Y;
    for (pole, expected) in [(Vec3::Y, Vec3::Y), (Vec3::X, Vec3::X)] {
        let mut pose = Pose::rest(&rig);
        assert!(pose.solve_two_bone_ik(&rig, chain, target, pole, 1., &mut ws));
        assert_vec3(
            pose.node_global(&rig, 1, &mut ws)
                .unwrap()
                .w_axis
                .truncate(),
            expected,
        );
        assert_vec3(
            pose.node_global(&rig, 2, &mut ws)
                .unwrap()
                .w_axis
                .truncate(),
            target,
        );
        // A collinear pole retains the previous side.
        assert!(pose.solve_two_bone_ik(&rig, chain, target, target * 2., 1., &mut ws));
        assert_vec3(pose.nodes[0].rotation * Vec3::X, expected);
    }
    let mut pose = Pose::rest(&rig);
    assert!(pose.solve_two_bone_ik(&rig, chain, target, Vec3::Y, 0.5, &mut ws));
    assert_rotation(pose.nodes[0].rotation, Quat::from_rotation_z(FRAC_PI_4));
    assert_rotation(pose.nodes[1].rotation, Quat::from_rotation_z(-FRAC_PI_4));
}

#[wasm_bindgen_test(unsupported = test)]
fn limb_reaches_an_opposite_target_at_full_extension() {
    let mut rig = limb();
    for node in &mut rig.nodes[1..] {
        node.rest.translation = Vec3::new(1., 3., 7.);
    }
    let mut chain = TwoBoneIk::new(0, 1, 2);
    chain.max_reach = 1.;
    let target = Vec3::new(-2., -6., -14.);
    let mut pose = Pose::rest(&rig);
    let mut ws = IkWorkspace::default();
    assert!(pose.solve_two_bone_ik(&rig, chain, target, Vec3::Y, 1., &mut ws));
    let tip = pose.node_global(&rig, 2, &mut ws).unwrap();
    assert_vec3(tip.w_axis.truncate(), target);
}

#[wasm_bindgen_test(unsupported = test)]
fn limb_limits_extension_through_rotated_parent_and_skipped_joint() {
    let mut rig = limb();
    rig.nodes.push(node(
        None,
        Transform {
            rotation: Quat::from_rotation_z(FRAC_PI_2),
            translation: Vec3::X,
            ..Transform::IDENTITY
        },
    ));
    rig.nodes[0].parent = Some(3);
    rig.nodes.push(node(
        Some(0),
        Transform {
            rotation: Quat::from_rotation_x(FRAC_PI_4),
            ..Transform::IDENTITY
        },
    ));
    rig.nodes[1].parent = Some(4);
    let mut ws = IkWorkspace::default();
    let mut pose = Pose::rest(&rig);
    assert!(pose.solve_two_bone_ik(
        &rig,
        TwoBoneIk::new(0, 1, 2),
        Vec3::X + Vec3::Z * 10.,
        Vec3::X + Vec3::Y,
        1.,
        &mut ws
    ));
    assert_vec3(
        pose.node_global(&rig, 2, &mut ws)
            .unwrap()
            .w_axis
            .truncate(),
        Vec3::X + Vec3::Z * 1.992,
    );
    assert!(pose.node_global(&rig, 1, &mut ws).unwrap().w_axis.y > 0.08);
    assert_eq!(pose.nodes[4], rig.nodes[4].rest);
}

#[wasm_bindgen_test(unsupported = test)]
fn invalid_limb_is_atomic() {
    let rig = limb();
    let mut ws = IkWorkspace::default();
    let good = TwoBoneIk::new(0, 1, 2);
    let mut pose = Pose::rest(&rig);
    for (chain, target, pole, weight) in [
        (good, Vec3::NAN, Vec3::X, 1.),
        (good, Vec3::Y, Vec3::NAN, 1.),
        (good, Vec3::Y, Vec3::X, f32::NAN),
        (good, Vec3::Y, Vec3::X, 0.),
        (good, Vec3::ZERO, Vec3::X, 1.),
        (TwoBoneIk::new(0, 2, 1), Vec3::Y, Vec3::X, 1.),
        (TwoBoneIk::new(0, 1, 3), Vec3::Y, Vec3::X, 1.),
        (
            TwoBoneIk {
                max_reach: f32::NAN,
                ..good
            },
            Vec3::Y,
            Vec3::X,
            1.,
        ),
    ] {
        assert!(!pose.solve_two_bone_ik(&rig, chain, target, pole, weight, &mut ws));
        assert_eq!(pose, Pose::rest(&rig));
    }
    pose.nodes[2].translation = Vec3::ZERO;
    let before = pose.clone();
    assert!(!pose.solve_two_bone_ik(&rig, good, Vec3::Y, Vec3::X, 1., &mut ws));
    assert_eq!(pose, before);
}

#[wasm_bindgen_test(unsupported = test)]
fn look_at_distributes_remaining_aim_and_limits_yaw_and_pitch() {
    let mut rig = limb();
    rig.nodes[1].rest.translation = Vec3::Y;
    let mut ws = IkWorkspace::default();
    let mut pose = Pose::rest(&rig);
    let neck = LookAtBone {
        node: 0,
        weight: 1.,
        forward_local: Vec3::Z,
        up_local: Vec3::Y,
        max_yaw: FRAC_PI_4,
        max_pitch: FRAC_PI_4,
    };
    let head = LookAtBone {
        node: 1,
        max_yaw: PI,
        ..neck
    };
    let target = Vec3::X * 2. + Vec3::Y;
    // Lock neck pitch so the head sits at target height.
    assert!(pose.solve_look_at(
        &rig,
        &[
            LookAtBone {
                max_pitch: 0.,
                ..neck
            },
            head
        ],
        target,
        1.,
        &mut ws
    ));
    assert_rotation(pose.nodes[0].rotation, Quat::from_rotation_y(FRAC_PI_4));
    assert_rotation(pose.nodes[1].rotation, Quat::from_rotation_y(FRAC_PI_4));
    assert_vec3(
        pose.node_global(&rig, 1, &mut ws)
            .unwrap()
            .transform_vector3(Vec3::Z),
        Vec3::X,
    );
    let mut pose = Pose::rest(&rig);
    assert!(pose.solve_look_at(
        &rig,
        &[LookAtBone {
            weight: 0.5,
            ..neck
        }],
        Vec3::Y,
        0.5,
        &mut ws
    ));
    assert_rotation(
        pose.nodes[0].rotation,
        Quat::from_rotation_x(-FRAC_PI_4 * 0.25),
    );
    let kept = pose.clone();
    assert!(!pose.solve_look_at(&rig, &[neck], Vec3::NAN, 1., &mut ws));
    assert_eq!(pose, kept);
}

#[wasm_bindgen_test(unsupported = test)]
fn non_finite_additive_weights_leave_nodes_and_morphs_untouched() {
    let rig = rig(2, &[(0, 0.25)]);
    let rest = Pose::rest(&rig);
    let mut layer = rest.clone();
    layer.nodes[1].translation = Vec3::X;
    layer.nodes[1].rotation = Quat::from_rotation_y(FRAC_PI_4);
    let mask = BoneMask::all(&rig);
    for weight in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut pose = rest.clone();
        pose.add_masked(&layer, &rest, &mask, weight);
        assert_eq!(pose, rest);
        pose.add(&layer, &rest, weight);
        assert_eq!(pose, rest);
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn limb_rejects_distorted_and_singular_scales_without_partial_turns() {
    let mut rig = limb();
    rig.nodes.push(node(None, Transform::IDENTITY));
    rig.nodes[0].parent = Some(3);
    rig.nodes.push(node(Some(0), Transform::IDENTITY));
    rig.nodes[1].parent = Some(4);
    let mut ws = IkWorkspace::default();
    let target = Vec3::X + Vec3::Y;
    let chain = TwoBoneIk::new(0, 1, 2);
    for node in [3, 0, 4, 1, 2] {
        for scale in [Vec3::new(1., 2., 1.), Vec3::new(1., 1., 0.)] {
            let mut pose = Pose::rest(&rig);
            pose.nodes[node].scale = scale;
            let before = pose.clone();
            assert!(!pose.solve_two_bone_ik(&rig, chain, target, Vec3::Y, 1., &mut ws));
            assert_eq!(pose, before);
        }
    }
    let mut pose = Pose::rest(&rig);
    pose.nodes[3].scale = Vec3::splat(2.);
    assert!(pose.solve_two_bone_ik(&rig, chain, target, Vec3::Y, 1., &mut ws));
    assert_vec3(
        pose.node_global(&rig, 2, &mut ws)
            .unwrap()
            .w_axis
            .truncate(),
        target,
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn weighted_look_at_keeps_right_level_and_turns_positive_at_the_rear() {
    let rig = rig(1, &[]);
    let bone = LookAtBone {
        node: 0,
        weight: 1.,
        forward_local: Vec3::Z,
        up_local: Vec3::Y,
        max_yaw: FRAC_PI_2,
        max_pitch: FRAC_PI_4,
    };
    let mut ws = IkWorkspace::default();
    let mut pose = Pose::rest(&rig);
    assert!(pose.solve_look_at(&rig, &[bone], Vec3::X + Vec3::Y * 2., 0.5, &mut ws));
    let rotation = pose.nodes[0].rotation;
    // Half the limited aim is 45 degrees right and 22.5 degrees up, with no bank.
    assert_vec3(rotation * Vec3::X, (Vec3::X - Vec3::Z).normalize());
    assert!(((rotation * Vec3::Z).y - (FRAC_PI_4 / 2.).sin()).abs() < TOLERANCE);
    for x in [-f32::EPSILON, 0., f32::EPSILON] {
        let mut pose = Pose::rest(&rig);
        assert!(pose.solve_look_at(&rig, &[bone], Vec3::new(x, 0., -1.), 1., &mut ws));
        assert_vec3(pose.nodes[0].rotation * Vec3::Z, Vec3::X);
    }
}

// A moving pose reaches rest at the cut. Its first derivative should survive
// even when the new rotation error is perpendicular to the incoming spin.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_preserves_pose_and_velocity_across_a_cut() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::new(&rig);
    let mut pose = Pose::rest(&rig);
    pose.nodes[0].translation = -Vec3::X * 0.25;
    pose.nodes[0].scale.y = 0.5;
    pose.nodes[0].rotation = Quat::from_rotation_x(-0.5);
    pose.morph_weights[0] = -0.25;
    inertia.apply(&mut pose, 0.);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 0.25);

    let mut target = Pose::rest(&rig);
    target.nodes[0].translation = Vec3::splat(3.);
    target.nodes[0].scale = Vec3::splat(2.);
    target.nodes[0].rotation = Quat::from_rotation_y(FRAC_PI_2);
    target.morph_weights[0] = 0.8;
    inertia.transition(1.);
    pose.clone_from(&target);
    inertia.apply(&mut pose, 0.);
    assert_vec3(pose.nodes[0].translation, Vec3::ZERO);
    assert_vec3(pose.nodes[0].scale, Vec3::ONE);
    assert_rotation(pose.nodes[0].rotation, Quat::IDENTITY);
    assert!(pose.morph_weights[0].abs() < TOLERANCE);

    let dt = 0.0001;
    inertia.apply(&mut target, dt);
    let out = target.nodes[0];
    assert!((out.translation / dt).abs_diff_eq(Vec3::X, 0.002));
    assert!(((out.scale - Vec3::ONE) / dt).abs_diff_eq(2. * Vec3::Y, 0.002));
    assert!((out.rotation.to_scaled_axis() / dt).abs_diff_eq(2. * Vec3::X, 0.002));
    assert!((target.morph_weights[0] / dt - 1.).abs() < 0.002);
}

// Independent landmarks of the critically damped unit step: at one quarter
// of the nominated time the exponential is 1/2, at one half it is 1/4.
// A second cut must start from the moving output, not the original clip.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_decays_in_elapsed_time_and_restarts_from_the_output() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    inertia.apply(&mut pose, 0.);
    inertia.transition(1.);
    let mut target = pose.clone();
    target.nodes[0].translation = Vec3::Y;
    target.nodes[0].scale = Vec3::splat(2.);
    target.nodes[0].rotation = Quat::from_rotation_z(1.);
    target.morph_weights[0] = 1.;
    for fraction in [0.15342641, 0.4034264] {
        pose.clone_from(&target);
        inertia.apply(&mut pose, 0.25);
        assert_vec3(pose.nodes[0].translation, Vec3::Y * fraction);
        assert_vec3(pose.nodes[0].scale, Vec3::splat(1. + fraction));
        assert_rotation(pose.nodes[0].rotation, Quat::from_rotation_z(fraction));
        assert!((pose.morph_weights[0] - fraction).abs() < TOLERANCE);
    }
    inertia.transition(0.5);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 0.);
    assert_vec3(pose.nodes[0].translation, Vec3::Y * 0.4034264);
    // The last two samples differ by 0.25 over 0.25 seconds. Replacing an
    // active spring must carry that speed once, without adding it twice.
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 0.0001);
    assert!((pose.nodes[0].translation.y - 0.4035264).abs() < 1e-6);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 5.);
    assert_eq!(pose, Pose::rest(&rig));
}

#[wasm_bindgen_test(unsupported = test)]
fn inertialization_uses_the_short_arc_across_pi_and_ignores_quaternion_sign() {
    let rig = rig(1, &[]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    let start = Quat::from_rotation_z(PI - 0.02);
    pose.nodes[0].rotation = start * 3.;
    inertia.apply(&mut pose, 0.);
    assert_eq!(pose.nodes[0].rotation, start * 3.);
    pose.nodes[0].rotation = -start;
    inertia.apply(&mut pose, 0.02);
    inertia.transition(1.);
    for sign in [1., -1., 1., -1.] {
        let previous = pose.nodes[0].rotation;
        pose.nodes[0].rotation = Quat::from_rotation_z(-PI + 0.02) * sign;
        inertia.apply(&mut pose, 0.25);
        assert!(previous.dot(pose.nodes[0].rotation) > 0.);
        let direction = pose.nodes[0].rotation * Vec3::X;
        assert!(direction.x < -0.9997);
    }
    assert!((pose.nodes[0].rotation * Vec3::X).y < 0.);
}

// At a half turn either arc is legal, but changing the representation
// must not pick the other arc. Near zero, acos(w) alone loses the angle.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_resolves_half_turn_ties_and_small_angles() {
    let rig = rig(1, &[]);
    let turn = |target| {
        let mut inertia = Inertializer::new(&rig);
        let mut pose = Pose::rest(&rig);
        inertia.apply(&mut pose, 0.);
        inertia.transition(1.);
        pose.nodes[0].rotation = target;
        inertia.apply(&mut pose, 0.25);
        pose.nodes[0].rotation
    };
    let half_turn = Quat::from_xyzw(0., 1., 0., 0.);
    let intermediate = turn(half_turn);
    assert_rotation(intermediate, turn(-half_turn));
    assert!(((intermediate * Vec3::Z).z - 0.886).abs() < 0.001);
    let small = turn(Quat::from_rotation_x(0.0001));
    assert!(((small * Vec3::Y).z - 0.00001534264).abs() < 1e-8);
}

// A later arm overrides only covered nodes. Morph coverage is independent
// of the node they belong to. The third node follows the raw pose exactly.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_combines_masks_with_independent_decay_times() {
    let rig = rig(3, &[(2, 0.)]);
    let mut inertia = Inertializer::new(&rig);
    let mut pose = Pose::rest(&rig);
    inertia.apply(&mut pose, 0.);
    let mut slow = BoneMask::none(&rig);
    slow.set_node(0, 1.).set_node(1, 1.).set_morph_weight(0.5);
    let mut fast = BoneMask::none(&rig);
    fast.set_node(1, 1.);
    inertia.transition_masked(&slow, 1.);
    inertia.transition_masked(&fast, 0.5);
    for node in &mut pose.nodes {
        node.translation = Vec3::X;
    }
    pose.morph_weights[0] = 1.;
    inertia.apply(&mut pose, 0.25);
    assert_vec3(pose.nodes[0].translation, Vec3::X * 0.15342641);
    assert_vec3(pose.nodes[1].translation, Vec3::X * 0.4034264);
    assert_vec3(pose.nodes[2].translation, Vec3::X);
    assert!((pose.morph_weights[0] - 0.5767132).abs() < TOLERANCE);

    inertia.transition_masked(&fast, 0.1);
    pose.nodes[0].translation = Vec3::X;
    pose.nodes[2].translation = Vec3::Z;
    pose.morph_weights[0] = 1.;
    inertia.apply(&mut pose, 0.25);
    assert_vec3(pose.nodes[0].translation, Vec3::X * 0.4034264);
    assert_vec3(pose.nodes[2].translation, Vec3::Z);
    assert!((pose.morph_weights[0] - 0.7017132).abs() < TOLERANCE);
}

#[wasm_bindgen_test(unsupported = test)]
fn inertialization_reset_and_resize_discard_history_and_pending_cuts() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    for change in 0..3 {
        inertia.apply(&mut pose, 0.1);
        inertia.transition(1.);
        pose.nodes[0].translation += Vec3::X;
        pose.morph_weights[0] += 1.;
        inertia.apply(&mut pose, 0.1);
        inertia.transition(0.5);
        match change {
            0 => inertia.reset(),
            1 => pose.nodes.push(Transform::IDENTITY),
            _ => pose.morph_weights.push(0.),
        }
        pose.nodes[0] = Transform::IDENTITY;
        pose.morph_weights[0] = 0.;
        let expected = pose.clone();
        inertia.apply(&mut pose, 0.1);
        assert_eq!(pose, expected);
        inertia.transition(1.);
        inertia.apply(&mut pose, 0.1);
        assert_eq!(pose, expected);
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn inertialization_bad_times_pause_and_extreme_times_stay_finite() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::new(&rig);
    let mut pose = Pose::rest(&rig);
    pose.nodes[0].rotation = Quat::from_xyzw(0., 0., 0., 0.);
    inertia.apply(&mut pose, f32::NAN);
    inertia.transition(1.);
    pose.nodes[0].rotation = Quat::from_rotation_z(1.);
    inertia.apply(&mut pose, 0.);
    assert_rotation(pose.nodes[0].rotation, Quat::IDENTITY);
    pose.set_rest(&rig);
    inertia.transition(1.);
    for bad in [0., -1., f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        inertia.transition(bad);
        pose.nodes[0].translation = Vec3::X;
        pose.morph_weights[0] = 1.;
        inertia.apply(&mut pose, bad);
        assert_eq!(pose, Pose::rest(&rig));
    }
    pose.nodes[0].translation = Vec3::X;
    pose.morph_weights[0] = 1.;
    inertia.apply(&mut pose, 0.25);
    assert_vec3(pose.nodes[0].translation, Vec3::X * 0.15342641);
    assert!((pose.morph_weights[0] - 0.15342641).abs() < TOLERANCE);

    let tiny = f32::from_bits(1);
    inertia.transition(tiny);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, tiny);
    assert!(pose.nodes[0].translation.is_finite() && pose.morph_weights[0].is_finite());
    pose.set_rest(&rig);
    inertia.apply(&mut pose, f32::MAX);
    assert_eq!(pose, Pose::rest(&rig));
}

// A bad last channel must not consume the cut or advance earlier channels.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_rejects_nonfinite_samples_and_recovers() {
    let rig = rig(2, &[(1, 0.)]);
    for channel in 0..4 {
        let mut inertia = Inertializer::new(&rig);
        let mut pose = Pose::rest(&rig);
        inertia.apply(&mut pose, 0.);
        inertia.transition(1.);
        pose.nodes[0].translation = Vec3::X;
        match channel {
            0 => pose.nodes[1].translation.y = f32::NAN,
            1 => pose.nodes[1].scale.x = f32::INFINITY,
            2 => pose.nodes[1].rotation.w = f32::NEG_INFINITY,
            _ => pose.morph_weights[0] = f32::NAN,
        }
        inertia.apply(&mut pose, 0.25);
        assert_eq!(pose.nodes[0].translation, Vec3::X);

        pose.set_rest(&rig);
        pose.nodes[0].translation = Vec3::X;
        inertia.apply(&mut pose, 0.25);
        assert_vec3(pose.nodes[0].translation, Vec3::X * 0.15342641);
        inertia.transition(1.);
        pose.nodes[1].translation = Vec3::Y;
        pose.nodes[1].scale = Vec3::splat(2.);
        pose.nodes[1].rotation = Quat::from_rotation_z(1.);
        pose.morph_weights[0] = 1.;
        inertia.apply(&mut pose, 0.25);
        assert_vec3(pose.nodes[1].translation, Vec3::Y * 0.15342641);
        assert_vec3(pose.nodes[1].scale, Vec3::splat(1.1534264));
        assert_rotation(pose.nodes[1].rotation, Quat::from_rotation_z(0.15342641));
        assert!((pose.morph_weights[0] - 0.15342641).abs() < TOLERANCE);
    }
}

// Starting at zero error with unit speed, a quarter second of travel
// is halved by decay. A microsecond floor loses 99.9% of this motion.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_measures_velocity_over_one_nanosecond() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    pose.nodes[0].translation.x = -1e-9;
    pose.nodes[0].scale.y = 1e-9;
    pose.nodes[0].rotation = Quat::from_rotation_z(-1e-9);
    pose.morph_weights[0] = -1e-9;
    inertia.apply(&mut pose, 0.);
    pose.set_rest(&rig);
    pose.nodes[0].scale.y = 0.;
    inertia.apply(&mut pose, 1e-9);
    inertia.transition(1.);
    inertia.apply(&mut pose, 0.25);
    assert_vec3(pose.nodes[0].translation, Vec3::X * 0.125);
    assert_vec3(pose.nodes[0].scale, Vec3::new(1., -0.125, 1.));
    assert_rotation(pose.nodes[0].rotation, Quat::from_rotation_z(0.125));
    assert!((pose.morph_weights[0] - 0.125).abs() < TOLERANCE);
}

#[wasm_bindgen_test(unsupported = test)]
fn inertialization_bounds_output_when_velocity_exceeds_f32() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    pose.nodes[0].translation.x = -f32::MAX;
    pose.morph_weights[0] = f32::MAX;
    inertia.apply(&mut pose, 0.);
    pose.nodes[0].translation.x = f32::MAX;
    pose.morph_weights[0] = -f32::MAX;
    inertia.apply(&mut pose, f32::from_bits(1));
    inertia.transition(1.);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 0.25);
    assert_eq!(pose.nodes[0].translation.x, f32::MAX);
    assert_eq!(pose.morph_weights[0], -f32::MAX);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, f32::MAX);
    assert_eq!(pose, Pose::rest(&rig));
}

// At a zero crossing even sub-micro-unit speeds can carry a slow spring
// well beyond the settling tolerance before its velocity decays.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_retains_slow_motion_for_long_half_lives() {
    let rig = rig(1, &[(0, 0.)]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    pose.nodes[0].translation.x = -5e-7;
    pose.morph_weights[0] = 5e-7;
    inertia.apply(&mut pose, 0.);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 1.);
    inertia.transition(400.);
    inertia.apply(&mut pose, 0.);
    inertia.apply(&mut pose, 100.);
    assert!((pose.nodes[0].translation.x - 2.5e-5).abs() < 1e-9);
    assert!((pose.morph_weights[0] + 2.5e-5).abs() < 1e-9);
}

#[wasm_bindgen_test(unsupported = test)]
fn inertialization_leaves_rotations_without_offsets_verbatim() {
    let rig = rig(2, &[]);
    let mut inertia = Inertializer::default();
    let mut pose = Pose::rest(&rig);
    let mut mask = BoneMask::none(&rig);
    mask.set_node(0, 1.);
    inertia.apply(&mut pose, 0.);
    inertia.transition_masked(&mask, 1.);
    pose.nodes[0].translation = Vec3::X;
    pose.nodes[0].rotation = Quat::IDENTITY * 2.;
    let spin = Quat::from_rotation_y(1.);
    pose.nodes[1].rotation = -spin * 3.;
    inertia.apply(&mut pose, 0.25);
    assert_eq!(pose.nodes[0].rotation, Quat::IDENTITY * 2.);
    assert_eq!(pose.nodes[1].rotation, -spin * 3.);
    inertia.transition(1.);
    pose.set_rest(&rig);
    inertia.apply(&mut pose, 0.);
    assert_rotation(pose.nodes[1].rotation, spin);
}

#[wasm_bindgen_test(unsupported = test)]
fn inertialization_masks_only_nodes_present_in_both_rigs() {
    let short = BoneMask::all(&rig(1, &[]));
    let long = BoneMask::all(&rig(3, &[]));
    let rig = rig(2, &[]);
    let mut inertia = Inertializer::new(&rig);
    let mut pose = Pose::rest(&rig);
    inertia.apply(&mut pose, 0.);
    inertia.transition_masked(&long, 0.5);
    inertia.transition_masked(&short, 1.);
    pose.nodes[0].translation = Vec3::X;
    pose.nodes[1].translation = Vec3::Y;
    inertia.apply(&mut pose, 0.25);
    assert_vec3(pose.nodes[0].translation, Vec3::X * 0.15342641);
    assert_vec3(pose.nodes[1].translation, Vec3::Y * 0.4034264);
}

// Interrupt an X turn with a half-covered Y cut. Observe the new pose's
// parent-space spin directly: half the outgoing X speed, with no Z drift.
#[wasm_bindgen_test(unsupported = test)]
fn inertialization_interrupts_a_turn_with_a_noncommuting_masked_cut() {
    let rig = rig(1, &[]);
    let mut inertia = Inertializer::new(&rig);
    let mut pose = Pose::rest(&rig);
    inertia.apply(&mut pose, 0.);
    inertia.transition(1.);
    pose.nodes[0].rotation = Quat::from_rotation_x(1.);
    inertia.apply(&mut pose, 0.25);
    let outgoing = pose.nodes[0].rotation;
    assert_rotation(outgoing, Quat::from_rotation_x(0.15342641));
    let mut mask = BoneMask::none(&rig);
    mask.set_node(0, 0.5);
    inertia.transition_masked(&mask, 1.);
    let target = Quat::from_rotation_y(FRAC_PI_2) * outgoing;
    pose.nodes[0].rotation = target;
    inertia.apply(&mut pose, 0.);
    let cut = pose.nodes[0].rotation;
    assert_rotation(cut, Quat::from_rotation_y(FRAC_PI_4) * outgoing);
    pose.nodes[0].rotation = target;
    let dt = 0.0001;
    inertia.apply(&mut pose, dt);
    let spin = (pose.nodes[0].rotation * cut.conjugate()).to_scaled_axis() / dt;
    assert!(spin.abs_diff_eq(Vec3::X * 0.30685282, 0.002), "{spin}");
}
