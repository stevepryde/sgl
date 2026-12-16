//! Which edits leave instance footprints (the register's M-23), which raise
//! the view-wide signal instead (M-9), and how long each lasts: observed
//! through real scene edits and frames, never by setting either directly.
use super::Scene;
use crate::content::identity::ModelId;
use crate::test_support;
use crate::{InstanceState, Mobility, SurfaceMaterial};
use glam::{Mat4, Vec3};

/// How many stand footprints are pending.
fn pending(scene: &Scene) -> usize {
    scene.footprints.pending()
}

fn shown(model: ModelId) -> InstanceState {
    InstanceState {
        model,
        pose: Mat4::IDENTITY,
        visible: true,
        capture_visible: true,
    }
}

fn at(x: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, 0., 0.))
}

// Plausible defects: an appearance or live edit left unmarked, a departure
// creating an unnecessary stood-state mark (D-157), marks retired before a
// frame begun after the edit is finished, or repeated identical writes marking
// anything. The oracle is M-23: live visible changes no motion vector
// describes mark where the instance stands until a frame begun after the edit
// is finished, departures (hiding, removal, empty geometry replacement) leave
// no live stand (vacated bounds are separate, D-217), and none raises the view-wide
// signal.
#[test]
fn footprints_track_stands_until_a_frame_is_finished_and_ignore_unchanged_poses() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let mut state = shown(model);
    let id = scene
        .add_instance(&device, &queue, state, Mobility::Moving)
        .unwrap();
    assert_eq!(pending(&scene), 1, "an appearance marks where it stands");
    scene.test_frame(&device, &queue);
    assert_eq!(pending(&scene), 0, "a finished frame retires it");
    scene.set_instance(&queue, id, state).unwrap();
    assert_eq!(pending(&scene), 0, "a repeated pose marks nothing");
    scene
        .set_model(
            &device,
            &queue,
            model,
            crate::PreparedModel::new(Vec::new()).unwrap(),
        )
        .unwrap();
    assert_eq!(
        pending(&scene),
        0,
        "empty geometry leaves no live meshes to mark"
    );
    let model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    state = shown(model);
    scene.set_instance(&queue, id, state).unwrap();
    assert_eq!(pending(&scene), 1, "new model marks where it stands");
    scene.test_frame(&device, &queue);
    state.visible = false;
    scene.set_instance(&queue, id, state).unwrap();
    assert_eq!(
        pending(&scene),
        0,
        "hiding leaves no stood footprint (D-157)"
    );
    scene.test_frame(&device, &queue);
    state.pose = at(1.);
    scene.set_instance(&queue, id, state).unwrap();
    assert_eq!(pending(&scene), 0, "a hidden instance moved shows nothing");
    state.visible = true;
    scene.set_instance(&queue, id, state).unwrap();
    assert_eq!(pending(&scene), 1, "showing marks where it stands");
    assert!(!scene.rigid_objects_changed(), "nothing view-wide");
    scene.begin_frame(&device, &queue);
    let retried = scene.begin_frame(&device, &queue);
    assert_eq!(pending(&scene), 1, "an unfinished frame retires nothing");
    assert!(scene.finish_frame(retried));
    assert_eq!(pending(&scene), 0, "a finished frame retires it");
    scene.remove_instance(id).unwrap();
    assert_eq!(
        pending(&scene),
        0,
        "removal leaves no stood footprint (D-157)"
    );
    assert!(!scene.rigid_objects_changed(), "nothing view-wide");
}

// Plausible defects: a moving instance's move, which its motion vectors
// describe, leaving footprints (so a scene with anything moving marks it
// every frame), or a live change that writes no motion vector leaving none.
// The expected values are M-23's: a pose change of a moving instance whose
// last submitted pose applies (visible in that frame and now, the same model)
// leaves none, wherever it moves; every visible change M-5 and M-4 give no
// motion (another model, shown after a hidden frame, a hidden new instance
// shown and moved before its first submitted frame, a static instance moved)
// leaves a stand footprint until a frame is submitted; hiding leaves no stand;
// none raises the view-wide signal.
#[test]
fn footprints_leave_moves_with_motion_to_the_pixels() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut add_model = || {
        scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model
    };
    let (model, other) = (add_model(), add_model());
    let moving = scene
        .add_instance(&device, &queue, shown(model), Mobility::Moving)
        .unwrap();
    let fixed = scene
        .add_instance(&device, &queue, shown(model), Mobility::Static)
        .unwrap();
    let mut state = InstanceState {
        pose: at(0.5),
        ..shown(model)
    };
    scene.test_frame(&device, &queue);
    let expect = |scene: &mut Scene, change: InstanceState, id, marks: bool, what: &str| {
        scene.set_instance(&queue, id, change).unwrap();
        assert_eq!(pending(scene) > 0, marks, "{what}");
        assert!(!scene.rigid_objects_changed(), "{what}: nothing view-wide");
        scene.test_frame(&device, &queue);
        assert_eq!(pending(scene), 0, "{what}: a finished frame retires it");
    };
    for (x, what) in [
        (0.5, "a moving instance moved from its submitted pose"),
        (1000., "a moving instance moved out of view"),
        (0.75, "a moving instance moved back into view"),
    ] {
        state.pose = at(x);
        expect(&mut scene, state, moving, false, what);
    }
    state.model = other;
    expect(
        &mut scene,
        state,
        moving,
        true,
        "a moving instance given another model",
    );
    state.pose = at(1.);
    expect(
        &mut scene,
        state,
        moving,
        false,
        "the next move of the other model",
    );
    state.visible = false;
    expect(
        &mut scene,
        state,
        moving,
        false,
        "a moving instance hidden leaves no stood footprint",
    );
    state = InstanceState {
        pose: at(2.),
        ..shown(other)
    };
    expect(
        &mut scene,
        state,
        moving,
        true,
        "a moving instance shown elsewhere after a hidden frame",
    );
    expect(
        &mut scene,
        InstanceState {
            pose: at(0.25),
            ..shown(model)
        },
        fixed,
        true,
        "a static instance moved",
    );
    let fresh = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                visible: false,
                ..shown(model)
            },
            Mobility::Moving,
        )
        .unwrap();
    assert_eq!(pending(&scene), 0, "a hidden instance added shows nothing");
    scene
        .set_instance(
            &queue,
            fresh,
            InstanceState {
                pose: at(3.),
                ..shown(model)
            },
        )
        .unwrap();
    assert_eq!(
        pending(&scene),
        1,
        "an instance with no submitted frame shown and moved marks where it stands"
    );
}

// Plausible defect: a material edit that changes what its users draw on a
// live opaque/masked surface left unmarked, so the camera at rest fades the
// change in over many frames. The expected values are M-23's: an edit marks
// where visible opaque/masked instances stand until a submitted frame;
// transitions to blended or time-reading shaders mark themselves via M-11 /
// M-16; colour edits mark prior bounds instead of a stand (D-218), and materials
// nothing visible draws with leave no mark;
// none raises the view-wide signal.
#[test]
fn material_edits_that_change_what_is_drawn_leave_footprints_until_a_frame_is_finished() {
    use crate::{AlphaMode, MaterialShader};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let shader = test_support::add_test_shader(&mut scene);
    let mut material = |visible: bool| {
        let ids = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap();
        let state = InstanceState {
            visible,
            ..InstanceState::new(ids.model)
        };
        scene
            .add_instance(&device, &queue, state, Mobility::Moving)
            .unwrap();
        ids.materials[0]
    };
    let (visible, hidden) = (material(true), material(false));
    let base = scene.material(visible).unwrap();
    let masked = |cutoff| SurfaceMaterial {
        alpha: AlphaMode::Mask { cutoff },
        ..base
    };
    let blended = |receives_screen_space_reflections, keeps_specular| SurfaceMaterial {
        alpha: AlphaMode::Blend {
            receives_screen_space_reflections,
            keeps_specular,
        },
        ..base
    };
    let edits = [
        (
            "visibility group",
            base,
            SurfaceMaterial {
                visibility_group: base.visibility_group ^ 2,
                ..base
            },
            true,
        ),
        ("opaque to masked", base, masked(0.5), true),
        ("mask cutoff", masked(0.5), masked(0.75), true),
        // Transition to blended marks itself via M-11; return to opaque marks stand.
        ("opaque to blended", base, blended(false, false), false),
        ("blended to opaque", blended(false, false), base, true),
        (
            "double-sided",
            base,
            SurfaceMaterial {
                double_sided: !base.double_sided,
                ..base
            },
            true,
        ),
        // Transition to a time-reading shader marks itself every frame (M-16).
        (
            "a shader that reads the time",
            base,
            SurfaceMaterial {
                shader: Some(MaterialShader {
                    shader,
                    displacement_bound: 0.5,
                }),
                ..base
            },
            false,
        ),
        (
            "colour",
            base,
            SurfaceMaterial {
                base: [0.25, 0.5, 0.75, base.base[3]],
                ..base
            },
            false,
        ),
        (
            "blended specular",
            blended(false, false),
            blended(false, true),
            false,
        ),
    ];
    for (name, before, after, draws) in edits {
        for (id, users) in [(visible, "a visible instance"), (hidden, "nothing visible")] {
            scene.set_material(&queue, id, before).unwrap();
            scene.test_frame(&device, &queue);
            scene.set_material(&queue, id, after).unwrap();
            let expected = draws && id == visible;
            assert_eq!(
                pending(&scene) > 0,
                expected,
                "{name} edit of a material {users} draws with"
            );
            assert!(!scene.rigid_objects_changed(), "{name}: nothing view-wide");
            scene.test_frame(&device, &queue);
            assert_eq!(pending(&scene), 0, "{name}: retired by a finished frame");
        }
    }
}

/// A shader that moves each vertex along +Y by its parameters' `lift`,
/// reading no time: its displacement stands still.
const LIFTING_SHADER: &str = r#"
struct ShaderParams {
 lift:f32,
 unused:vec3<f32>,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.y+=params.lift;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 return s;
}
"#;

// Plausible defects: a change past the footprints' cap, or of an instance
// whose shader displaces it where a footprint drawn without the shader
// would not mark it, left unmarked; or one that a footprint marks raising
// the view-wide signal too. The oracle is M-9 with M-23: past 1024 pending
// footprint draws, one for each marked mesh (a model of two meshes stands
// in two, so 512 of them fill it), or the triangle cap, and for a live
// instance drawn with a shader whose `displacement_bound` is positive and
// that reads no time, the change raises the view-wide signal and adds no
// footprint; a shader that reads the time is marked every frame (M-16) and
// needs neither.
#[test]
fn past_the_cap_or_under_a_displacing_shader_a_change_rearms_the_view() {
    use super::footprints::{MAX_FOOTPRINT_DRAWS, MAX_FOOTPRINT_TRIANGLES};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    // A model of two meshes: each stand is two draws.
    let mut pair = test_support::cube();
    pair.meshes.push(pair.meshes[0].clone());
    let cube = scene.add_asset(&device, &queue, pair).unwrap().model;
    for _ in 0..MAX_FOOTPRINT_DRAWS / 2 {
        scene
            .add_instance(&device, &queue, shown(cube), Mobility::Moving)
            .unwrap();
    }
    assert_eq!(pending(&scene), MAX_FOOTPRINT_DRAWS / 2);
    assert!(!scene.rigid_objects_changed(), "up to the cap");
    scene
        .add_instance(&device, &queue, shown(cube), Mobility::Moving)
        .unwrap();
    assert_eq!(
        pending(&scene),
        MAX_FOOTPRINT_DRAWS / 2,
        "past it, none added"
    );
    assert!(scene.rigid_objects_changed(), "past the cap");
    scene.test_frame(&device, &queue);
    assert!(!scene.rigid_objects_changed());

    // A model of more triangles than the cap admits.
    let mut big = test_support::cube();
    let quads = (MAX_FOOTPRINT_TRIANGLES / 2 + 1) as u32;
    let mesh = &mut big.meshes[0];
    let (vertices, indices) = (mesh.vertices.clone(), mesh.indices[..6].to_vec());
    mesh.vertices = vertices[..4].to_vec();
    mesh.indices = (0..quads).flat_map(|_| indices.iter().copied()).collect();
    let big = scene.add_asset(&device, &queue, big).unwrap().model;
    scene
        .add_instance(&device, &queue, shown(big), Mobility::Moving)
        .unwrap();
    assert_eq!(pending(&scene), 0, "too many triangles");
    assert!(scene.rigid_objects_changed(), "past the triangle cap");
    scene.test_frame(&device, &queue);

    let lifting = scene
        .add_shader(crate::ShaderSource {
            wgsl: LIFTING_SHADER.into(),
            label: "lifting".into(),
        })
        .unwrap();
    let timed = test_support::add_test_shader(&mut scene);
    for (shader, view_wide, what) in [
        (lifting, true, "a displacing shader that reads no time"),
        (timed, false, "a displacing shader that reads the time"),
    ] {
        let ids = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap();
        test_support::set_shader(&mut scene, &queue, ids.materials[0], (shader, 0.5));
        let id = scene
            .add_instance(&device, &queue, shown(ids.model), Mobility::Moving)
            .unwrap();
        assert_eq!(scene.rigid_objects_changed(), view_wide, "{what}: added");
        assert_eq!(pending(&scene), 0, "{what}: no footprint");
        scene.test_frame(&device, &queue);
        scene.remove_instance(id).unwrap();
        assert!(!scene.rigid_objects_changed(), "{what}: removed");
        assert_eq!(pending(&scene), 0, "{what}: no footprint");
        scene.test_frame(&device, &queue);
    }
}

// Plausible defect: an instance added drawn with a material marked every
// frame needs no footprint, but is then counted as marked for the frame
// window, so an edit in the same window that makes its material need one
// (the time-reading shader removed) marks nothing and the frame fades the
// new surface in. The oracle is M-23: after that edit the instance stands
// marked until a frame is finished, and nothing is raised view-wide.
#[test]
fn an_instance_needing_no_footprint_is_marked_once_an_edit_makes_it_need_one() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let timed = test_support::add_test_shader(&mut scene);
    let ids = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    let material = ids.materials[0];
    test_support::set_shader(&mut scene, &queue, material, (timed, 0.));
    scene
        .add_instance(&device, &queue, shown(ids.model), Mobility::Moving)
        .unwrap();
    assert_eq!(pending(&scene), 0, "marked every frame by its shader");
    let plain = SurfaceMaterial {
        shader: None,
        ..scene.material(material).unwrap()
    };
    scene.set_material(&queue, material, plain).unwrap();
    assert_eq!(pending(&scene), 1, "a plain surface now: where it stands");
    assert!(!scene.rigid_objects_changed());
}

// Plausible defects (AR-10 review of D-157):
// 1. A follow-up edit in the same frame window escalating a plain stand to a
//    displacing shader or over-cap mesh is skipped if the instance was already
//    marked, silently dropping the view-wide signal.
// 2. Re-editing an instance after an unfinished `begin_frame` duplicates its
//    pending stand entry.
// 3. Removing or hiding an instance before `begin_frame` leaves its dead stand
//    charged against `MAX_FOOTPRINT_DRAWS`, causing spurious view-wide signals.
#[test]
fn follow_up_edits_escalate_deduplicate_and_release_cap_on_removal() {
    use super::footprints::MAX_FOOTPRINT_DRAWS;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let lifting = scene
        .add_shader(crate::ShaderSource {
            wgsl: LIFTING_SHADER.into(),
            label: "lifting".into(),
        })
        .unwrap();
    let plain_ids = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    let _id = scene
        .add_instance(&device, &queue, shown(plain_ids.model), Mobility::Moving)
        .unwrap();
    assert_eq!(pending(&scene), 1);
    assert!(!scene.rigid_objects_changed());

    // 1. Same-window escalation to a non-time-reading displacing shader must
    //    purge the stand and raise the view-wide signal.
    test_support::set_shader(&mut scene, &queue, plain_ids.materials[0], (lifting, 0.5));
    assert_eq!(pending(&scene), 0, "escalated stand purged");
    assert!(
        scene.rigid_objects_changed(),
        "displacing shader escalation raises view-wide signal"
    );
    scene.test_frame(&device, &queue);
    assert!(!scene.rigid_objects_changed());

    // 2. Unfinished frame + re-edit must not duplicate the stand entry.
    let cube = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let re = scene
        .add_instance(&device, &queue, shown(cube), Mobility::Static)
        .unwrap();
    assert_eq!(pending(&scene), 1);
    let _dropped = scene.begin_frame(&device, &queue);
    scene
        .set_instance(
            &queue,
            re,
            InstanceState {
                pose: at(2.),
                ..shown(cube)
            },
        )
        .unwrap();
    assert_eq!(
        pending(&scene),
        1,
        "re-edit after unfinished begin_frame must not duplicate stand"
    );
    scene.test_frame(&device, &queue);
    assert_eq!(pending(&scene), 0);

    // 3. Adding and removing instances before `begin_frame` must release their
    //    cap budget so a subsequent full batch up to MAX_FOOTPRINT_DRAWS fits
    //    without spuriously raising the view-wide signal.
    for _ in 0..16 {
        let tmp = scene
            .add_instance(&device, &queue, shown(cube), Mobility::Moving)
            .unwrap();
        scene.remove_instance(tmp).unwrap();
    }
    assert_eq!(pending(&scene), 0, "removed stands freed immediately");
    for _ in 0..MAX_FOOTPRINT_DRAWS {
        scene
            .add_instance(&device, &queue, shown(cube), Mobility::Moving)
            .unwrap();
    }
    assert_eq!(pending(&scene), MAX_FOOTPRINT_DRAWS);
    assert!(
        !scene.rigid_objects_changed(),
        "dead stands must not consume cap budget"
    );
}

// A static pose changed between submission and finish has no motion
// vector, but the next completed frame still has to commit its new pose.
#[test]
fn static_departure_follows_the_last_completed_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let id = scene
        .add_instance(&device, &queue, shown(model), Mobility::Static)
        .unwrap();
    let first = scene.begin_frame(&device, &queue);
    scene
        .set_instance(
            &queue,
            id,
            InstanceState {
                pose: at(4.),
                ..shown(model)
            },
        )
        .unwrap();
    assert!(scene.finish_frame(first));
    scene.test_frame(&device, &queue);
    scene.remove_instance(id).unwrap();
    let [departed] = scene.footprints.departures.marks.as_slice() else {
        panic!("one vacated cube");
    };
    assert_eq!(departed.pose.transform_point3(Vec3::ZERO), Vec3::X * 4.);
}
