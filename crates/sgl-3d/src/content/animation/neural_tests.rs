use super::*;
use crate::deformation::Node;
use serde_json::json;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "../../../tests/fixtures/neural.rs"]
mod fixture;

fn model() -> NeuralMotionModel {
    NeuralMotionModel::from_bytes(&fixture::file(&fixture::header())).unwrap()
}

#[wasm_bindgen_test(unsupported = test)]
fn malformed_files_fail_before_inference() {
    let good = fixture::file(&fixture::header());
    let fails = |bytes: &[u8]| assert!(NeuralMotionModel::from_bytes(bytes).is_err());
    for n in [0, 4, 11, 13, good.len() - 1] {
        fails(&good[..n]);
    }
    let mut trailing = good.clone();
    trailing.push(0);
    fails(&trailing);
    let start = payload_start(&good);
    for (offset, bytes) in [
        (0, &b"BAD!"[..]),
        (4, &[2]),
        (8, &[255; 4]),
        (12, &[255]),
        (start, &f32::INFINITY.to_le_bytes()),
        (start + 38 * 4, &[0; 4]),
        (start + 58 * 8, &0x7e00u16.to_le_bytes()),
        (good.len() - 2, &0xfc00u16.to_le_bytes()),
    ] {
        let mut bad = good.clone();
        bad[offset..offset + bytes.len()].copy_from_slice(bytes);
        fails(&bad);
    }
    for (path, value) in [
        ("/experts", json!(0)),
        ("/rate", json!(0)),
        ("/carry", json!(1e100)),
        ("/joint_names", json!([])),
        ("/layout/tags", json!(2)),
        ("/layout/future_frames", json!([1, 2])),
        ("/goal", json!(false)),
        ("/commands/stride", json!(["missing", 5])),
        ("/x", json!(29)),
        ("/y", json!(12)),
        ("/networks/gate", json!([])),
        ("/networks/gate/0/1", json!(1)),
        ("/networks/decoder/1/0", json!(1)),
        ("/networks/decoder/1/2", json!(3)),
        ("/networks/stepper/0/2", json!(29)),
        ("/networks/projector/0/1", json!(28)),
        ("/networks/decoder/0/1", json!(usize::MAX)),
    ] {
        let mut header = fixture::header();
        *header.pointer_mut(path).unwrap() = value;
        assert!(
            NeuralMotionModel::from_bytes(&fixture::file(&header)).is_err(),
            "{path}"
        );
    }
    // Positional arrays contain the right shapes but omit required network names.
    let mut header = fixture::header();
    let n = &header["networks"];
    header["networks"] = json!([n["gate"], n["decoder"], n["stepper"], n["projector"]]);
    fails(&fixture::file(&header));
    let mut header = fixture::header();
    header.as_object_mut().unwrap().remove("commands");
    fails(&fixture::file(&header));
}

fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 2e-5, "{a} != {b}");
}

#[wasm_bindgen_test(unsupported = test)]
fn command_projection_gated_decode_and_residual_step() {
    let m = model();
    let mut s = NeuralMotionState::new(&m);
    let mut raw = [0.; 38];
    m.command_query(&mut raw, "stride", 0.25, true).unwrap();
    // Unobserved anchor is at its nonzero mean. A reflected quarter cycle
    // has sine 1 and second harmonic cosine -1.
    assert_eq!(&raw[24..26], &[1., 0.75]);
    for (actual, expected) in raw[31..].iter().zip([1., -1., 0.25, 1., 0., 0., -1.]) {
        close(*actual, expected);
    }
    let q = m.build_query(&mut raw).unwrap();
    q.trajectory[0][0] = 14.;
    q.anchor.unwrap().fill(0.);
    s.project(&m, &raw).unwrap();
    let f = s.decode(&m).unwrap();
    // Gate logits 100 and 100 + (1 + 5 - 6 + exp(-1)).
    close(f.gate_weights[1], 0.5909465);
    close(f.gate_weights[0], 0.4090535);
    // Normalized x0=2, physical z=3. First hidden neuron mixes -6
    // and 3 before ELU, yielding -0.4941331. Output experts have
    // slopes 1 and 2, intercepts +1 and -1, then scale 2, shift 10.
    close(f.root_position.x, 8.063935);
    close(f.root_position.y, 2.);
    close(f.root_position.z, 3.);
    close(f.contacts[0], 0.26894143);
    close(f.features[0], 14.);
    assert_eq!(f.root_velocity, Vec3::new(1., 2., 3.));
    close(f.root_yaw_rate, 0.5);
    assert!((f.rotations[0] * Vec3::X).abs_diff_eq(Vec3::Y, 1e-5));
    assert!((f.rotations[0] * Vec3::Y).abs_diff_eq(-Vec3::X, 1e-5));
    assert!((f.rotations[1] * Vec3::Y).abs_diff_eq(Vec3::Z, 1e-5));
    assert!(s.step(&m, &raw).is_err());
    assert!(s.project(&m, &raw[..14]).is_err());
    raw[24] = 0.;
    s.step(&m, &raw[24..]).unwrap();
    // x0 becomes 0.5 * 2 + (-2) = -1 in normalized units.
    let f = s.decode(&m).unwrap();
    close(f.features[0], 8.);
    close(f.root_position.y, -0.63212055);
}

#[wasm_bindgen_test(unsupported = test)]
fn causal_filter_extends_first_frame_and_resets_on_seek() {
    let m = model();
    let mut state = NeuralMotionState::new(&m);
    state.set_smoothing(true);
    let mut raw = m.x_mean().to_vec();
    for (x, y) in [(14., 2.), (10., 1.5), (10., 0.5), (10., 0.)] {
        raw[0] = x;
        state.project(&m, &raw).unwrap();
        close(state.decode(&m).unwrap().root_position.y, y);
    }
    state.set_smoothing(true);
    raw[0] = 18.;
    state.project(&m, &raw).unwrap();
    close(state.decode(&m).unwrap().root_position.y, 4.);
}

#[wasm_bindgen_test(unsupported = test)]
fn rig_compensates_static_parents_and_leaves_other_channels_alone() {
    let m = model();
    let mut state = NeuralMotionState::new(&m);
    state.project(&m, m.x_mean()).unwrap();
    let f = state.decode(&m).unwrap();
    let target = Mat4::from_rotation_translation(f.rotations[0], f.root_position);
    let node = |name: &str, parent, translation, rotation| Node {
        name: Some(name.into()),
        parent,
        rest: Transform {
            translation,
            rotation,
            scale: Vec3::ONE,
        },
    };
    let mut rig = Rig {
        nodes: vec![
            node("knee", Some(2), -Vec3::Y, Quat::IDENTITY),
            node("base", None, Vec3::Z, Quat::from_rotation_y(0.6)),
            node("hip", Some(3), Vec3::Y, Quat::IDENTITY),
            node("offset", Some(1), Vec3::X, Quat::from_rotation_x(0.4)),
            node("prop", Some(2), Vec3::ZERO, Quat::IDENTITY),
        ],
        ..Default::default()
    };
    let binding = NeuralMotionRig::bind(&m, &rig).unwrap();
    let mut pose = Pose::rest(&rig);
    pose.nodes[0].translation = Vec3::ZERO;
    pose.nodes[4].translation = Vec3::splat(9.);
    pose.morph_weights.push(0.6);
    state.write_pose(&binding, &rig, &mut pose);
    let world = pose.nodes[1].matrix() * pose.nodes[3].matrix() * pose.nodes[2].matrix();
    assert!(world.abs_diff_eq(target, 1e-5));
    assert_eq!(pose.nodes[0].translation, -Vec3::Y);
    assert!((pose.nodes[0].rotation * Vec3::Y).abs_diff_eq(Vec3::Z, 1e-5));
    assert_eq!(pose.nodes[4].translation, Vec3::splat(9.));
    assert_eq!(pose.morph_weights, [0.6]);
    let mut rest = Pose::rest(&rig);
    rest.blend_masked(&pose, binding.model_mask(), 1.);
    assert!(
        rest.nodes[2]
            .matrix()
            .abs_diff_eq(pose.nodes[2].matrix(), 1e-5)
    );
    assert_eq!(rest.nodes[4].translation, Vec3::ZERO);
    rig.nodes[0].name = None;
    assert!(
        matches!(NeuralMotionRig::bind(&m,&rig),Err(NeuralMotionError::MissingJoint(n)) if n=="knee")
    );
    let (mut p, mut yaw) = (Vec3::Y, 0.);
    integrate_root(&mut p, &mut yaw, Vec3::Z * 2., std::f32::consts::PI, 0.5);
    assert!(p.abs_diff_eq(Vec3::Y + Vec3::X, 1e-5));
}

#[wasm_bindgen_test(unsupported = test)]
fn v1_rejects_otherwise_consistent_nonstandard_layouts() {
    // A one-layer network per stage, no actions. Supply complete, finite
    // statistics and zero weights so payload validation cannot mask a bad layout.
    let load = |frames: &[usize], clock: bool, x: usize, z: usize, intent: usize| {
        let mut h = fixture::header();
        h["actions"] = json!([]);
        h["commands"] = json!({});
        h["layout"]["action_tags"] = json!(0);
        h["layout"]["future_frames"] = json!(frames);
        if !clock {
            h["layout"]["clock"] = json!([]);
        }
        h["x"] = json!(x);
        h["z"] = json!(z);
        let s = x + z;
        h["networks"]["decoder"] = json!([[2, 20, s]]);
        h["networks"]["stepper"] = json!([[1, s, s + intent]]);
        h["networks"]["projector"] = json!([[1, s, x]]);
        let mut file = fixture::file(&h);
        file.truncate(payload_start(&file));
        for _ in 0..2 * (s + 19) {
            file.extend(1f32.to_le_bytes());
        }
        let words = 10 + 40 * (s + 1) + s * (s + intent + 1) + s * (x + 1);
        file.resize(file.len() + words * 2, 0);
        NeuralMotionModel::from_bytes(&file)
    };
    load(&[4, 8, 12], true, 37, 1, 13).unwrap();
    assert!(load(&[4, 8, 12], true, 37, 0, 13).is_err());
    assert!(load(&[4], true, 27, 1, 13).is_err());
    assert!(load(&[4, 8, 12], false, 31, 1, 7).is_err());
}

fn payload_start(file: &[u8]) -> usize {
    12 + u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize
}

#[wasm_bindgen_test(unsupported = test)]
fn loader_bounds_json_and_expanded_parameters_before_payload_read() {
    use NeuralMotionError::*;
    let mut file = fixture::file(&fixture::header());
    let payload = file.split_off(payload_start(&file));
    let oversized = 4 * 1024 * 1024 + 1u32;
    file[8..12].copy_from_slice(&oversized.to_le_bytes());
    file.resize(12 + oversized as usize, b' ');
    file.extend(payload);
    assert!(matches!(
        NeuralMotionModel::from_bytes(&file),
        Err(InvalidLength)
    ));

    // The middle matrix alone needs 2,147,580,964 bytes as f32. Reject its
    // shape before requesting a gigabyte of matching binary16 payload.
    let mut h = fixture::header();
    h["networks"]["gate"] = json!([[1, 23171, 4], [1, 23171, 23171], [1, 2, 23171]]);
    assert!(matches!(
        NeuralMotionModel::from_bytes(&fixture::file(&h)),
        Err(InvalidDimensions)
    ));
}

#[wasm_bindgen_test(unsupported = test)]
fn invalid_root_updates_preserve_both_values() {
    let inf = f32::INFINITY;
    let max = f32::MAX;
    for (mut p, mut yaw, v, rate, dt) in [
        (Vec3::X, 1., Vec3::Y, 2., f32::NAN),
        (Vec3::X, 1., Vec3::splat(inf), 2., 1.),
        (Vec3::X, 1., Vec3::Y, inf, 1.),
        (Vec3::splat(inf), 1., Vec3::Y, 2., 1.),
        (Vec3::X, f32::NAN, Vec3::Y, 2., 1.),
        (Vec3::X, max, Vec3::Y, max, 1.),
        (Vec3::Y * max, 0., Vec3::Y * max, 0.5, 1.),
    ] {
        let before = (p.to_array().map(f32::to_bits), yaw.to_bits());
        integrate_root(&mut p, &mut yaw, v, rate, dt);
        assert_eq!((p.to_array().map(f32::to_bits), yaw.to_bits()), before);
    }
}

fn test_rig() -> Rig {
    let node = |name: &str, parent| Node {
        name: Some(name.into()),
        parent,
        rest: Transform::IDENTITY,
    };
    Rig {
        nodes: vec![
            node("base", None),
            node("hip", Some(0)),
            node("knee", Some(1)),
        ],
        ..Default::default()
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn binding_requires_unique_names_and_one_modeled_subtree() {
    let m = model();
    let mut rig = test_rig();
    let mut h = fixture::header();
    h["joint_names"] = json!(["hip", "hip"]);
    let duplicate = NeuralMotionModel::from_bytes(&fixture::file(&h)).unwrap();
    assert!(NeuralMotionRig::bind(&duplicate, &rig).is_err());
    rig.nodes.push(rig.nodes[2].clone());
    assert!(NeuralMotionRig::bind(&m, &rig).is_err());
    rig.nodes.pop();
    rig.nodes[2].parent = Some(0);
    assert!(NeuralMotionRig::bind(&m, &rig).is_err());
}

#[wasm_bindgen_test(unsupported = test)]
fn binding_requires_invertible_positive_uniform_ancestors() {
    let m = model();
    let mut rig = test_rig();
    for scale in [Vec3::ZERO, Vec3::NEG_ONE, Vec3::new(1., 1., 2.)] {
        rig.nodes[0].rest.scale = scale;
        assert!(NeuralMotionRig::bind(&m, &rig).is_err());
    }
    rig.nodes[0].rest.scale = Vec3::splat(0.5);
    let binding = NeuralMotionRig::bind(&m, &rig).unwrap();
    let mut state = NeuralMotionState::new(&m);
    let position = state.decode(&m).unwrap().root_position;
    let mut pose = Pose::rest(&rig);
    state.write_pose(&binding, &rig, &mut pose);
    assert!(pose.nodes[1].translation.abs_diff_eq(position * 2., 1e-5));
    // Forward TRS and determinant are finite, but inverse translation overflows.
    rig.nodes[0].rest.translation = Vec3::X * f32::MAX;
    assert!(NeuralMotionRig::bind(&m, &rig).is_err());
}

#[wasm_bindgen_test(unsupported = test)]
fn rejected_project_and_step_keep_the_last_valid_state() {
    let mut h = fixture::header();
    h["carry"] = json!(f32::MAX);
    let m = NeuralMotionModel::from_bytes(&fixture::file(&h)).unwrap();
    let mut state = NeuralMotionState::new(&m);
    let mut raw = m.x_mean().to_vec();
    raw[0] = 14.;
    state.project(&m, &raw).unwrap();
    let previous = state.decode(&m).unwrap().root_position;

    // The skill's standard deviation is 0.5. Normalization overflows even
    // though every raw input is finite.
    raw[24] = f32::MAX;
    assert_eq!(
        state.project(&m, &raw),
        Err(NeuralMotionError::NonFiniteState)
    );
    let frame = state.decode(&m).unwrap();
    close(frame.features[0], 14.);
    assert_eq!(frame.root_position, previous);

    // The residual is zero, but carrying forward normalized x0=2 overflows.
    assert_eq!(
        state.step(&m, &m.x_mean()[24..]),
        Err(NeuralMotionError::NonFiniteState)
    );
    let frame = state.decode(&m).unwrap();
    close(frame.features[0], 14.);
    assert_eq!(frame.root_position, previous);
}

fn with_pose_means(values: &[f32]) -> NeuralMotionModel {
    let mut file = fixture::file(&fixture::header());
    let start = payload_start(&file) + 38 * 8;
    for (word, value) in file[start..].chunks_exact_mut(4).zip(values) {
        word.copy_from_slice(&value.to_le_bytes());
    }
    NeuralMotionModel::from_bytes(&file).unwrap()
}

#[wasm_bindgen_test(unsupported = test)]
fn degenerate_basis_columns_fall_back_to_identity() {
    // First joint has a tiny first column. Second has almost parallel columns.
    let m = with_pose_means(&[0., 1e-9, 0., 0., 0., 1., 0., 1., 0., 0., 2., 1e-9]);
    let mut state = NeuralMotionState::new(&m);
    let frame = state.decode(&m).unwrap();
    assert_eq!(frame.rotations, &[Quat::IDENTITY; 2]);

    // Identical non-unit columns must also fall back despite f32 cross residuals.
    let m2 = with_pose_means(&[1., 2., 6., 1., 2., 6., -3., 5., 7., 6., -10., -14.]);
    let mut state2 = NeuralMotionState::new(&m2);
    let frame2 = state2.decode(&m2).unwrap();
    assert_eq!(frame2.rotations, &[Quat::IDENTITY; 2]);
}

#[wasm_bindgen_test(unsupported = test)]
fn decoder_overflow_leaves_pose_and_filter_history_intact() {
    let mut file = fixture::file(&fixture::header());
    // Physical root Y has an extreme but finite scale.
    let offset = payload_start(&file) + 38 * 8 + (19 + 13) * 4;
    file[offset..offset + 4].copy_from_slice(&f32::MAX.to_le_bytes());
    let m = NeuralMotionModel::from_bytes(&file).unwrap();
    let mut state = NeuralMotionState::new(&m);
    let rig = test_rig();
    let binding = NeuralMotionRig::bind(&m, &rig).unwrap();
    let mut pose = Pose::rest(&rig);
    state.set_smoothing(true);
    let mut raw = m.x_mean().to_vec();
    let first = state.decode(&m).unwrap().root_position;
    raw[0] = 14.;
    state.project(&m, &raw).unwrap();
    assert!(matches!(
        state.decode(&m),
        Err(NeuralMotionError::NonFiniteState)
    ));
    state.write_pose(&binding, &rig, &mut pose);
    assert_eq!(pose.nodes[1].translation, first);

    raw[0] = 12.;
    state.project(&m, &raw).unwrap();
    // The rejected sample must not participate in the next filtered result.
    close(state.decode(&m).unwrap().root_position.y / f32::MAX, 0.25);
}
