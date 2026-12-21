//! A game that animates allocates nothing per frame once its buffers have
//! their size: sampling, blending, local and joint matrices, and posing an
//! instance. The oracle is the heap itself: this binary's global allocator
//! counts the allocations the measuring thread makes, and the requirement
//! is that a steady-state frame makes none, apart from those of the GPU
//! upload wgpu makes for SGL.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use sgl_3d::animation::{BoneMask, IkWorkspace, LookAtBone, Pose, TwoBoneIk, Wrap};
use sgl_3d::deformation::{
    Channel, ChannelValues, Clip, Interpolation, Joint, JointMatrices, MorphWeight, Node, Rig,
    Transform,
};
use sgl_3d::glam::{Mat4, Quat, Vec3};
use sgl_3d::spring_bones::{
    Collider, ColliderGroup, ColliderShape, Sheet, Spring, SpringBones, SpringJoint, SpringSystem,
};
use wasm_bindgen_test::wasm_bindgen_test;

/// The system allocator, counting the allocations of a thread while it
/// measures.
struct Counting;

thread_local! {
    static MEASURING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    // `try_with`: a thread's locals may be gone while it exits.
    let _ = MEASURING.try_with(|measuring| {
        if measuring.get() {
            ALLOCATIONS.with(|allocations| allocations.set(allocations.get() + 1));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The allocations `work` makes on this thread.
fn allocations(work: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|allocations| allocations.set(0));
    MEASURING.with(|measuring| measuring.set(true));
    work();
    MEASURING.with(|measuring| measuring.set(false));
    ALLOCATIONS.with(Cell::get)
}

/// Nodes in a humanoid's shape: a spine of six, two arms and two legs of
/// five, and fingers, 61 in all, built children before parents so composing
/// them walks ancestors that are not yet composed. Every node is a joint and
/// every node is animated; the head carries four morph weights.
const NODES: usize = 61;

fn rig() -> Rig {
    // Parents in top-down order: the spine, then limbs off spine nodes.
    let mut parents: Vec<Option<usize>> = vec![None];
    parents.extend((1..6).map(|i| Some(i - 1)));
    for root in [4, 4, 0, 0] {
        let first = parents.len();
        parents.push(Some(root));
        parents.extend((first + 1..first + 5).map(|i| Some(i - 1)));
    }
    while parents.len() < NODES {
        // Three-bone fingers off the arms' last nodes.
        let hand = [10, 15][parents.len() % 2];
        let first = parents.len();
        parents.push(Some(hand));
        parents.push(Some(first));
        parents.push(Some(first + 1));
    }
    parents.truncate(NODES);
    // Reversed, so children come before parents.
    let order = |node: usize| NODES - 1 - node;
    let mut nodes: Vec<Node> = (0..NODES)
        .map(|_| Node {
            name: None,
            parent: None,
            rest: Transform::IDENTITY,
        })
        .collect();
    for (node, parent) in parents.iter().enumerate() {
        nodes[order(node)] = Node {
            name: None,
            parent: parent.map(order),
            rest: Transform {
                translation: Vec3::new(0., 0.2, 0.01 * node as f32),
                ..Transform::IDENTITY
            },
        };
    }
    let channel = |node: usize, phase: f32| -> [Channel; 2] {
        let times = vec![0., 0.5, 1.];
        [
            Channel {
                node,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: ChannelValues::Rotation(
                    [0., 0.4, 0.]
                        .map(|angle| Quat::from_rotation_z(angle + phase))
                        .to_vec(),
                ),
            },
            Channel {
                node,
                interpolation: Interpolation::CubicSpline,
                times,
                values: ChannelValues::Translation(vec![Vec3::new(0., 0.2, phase); 9]),
            },
        ]
    };
    let clip = |phase: f32| Clip {
        name: None,
        channels: (0..NODES)
            .flat_map(|node| channel(node, phase))
            .chain([Channel {
                node: order(5),
                interpolation: Interpolation::Linear,
                times: vec![0., 1.],
                values: ChannelValues::MorphWeights(vec![0., 0., 0., 0., 1., 0.5, 0.25, phase]),
            }])
            .collect(),
    };
    Rig {
        joints: (0..NODES)
            .map(|node| Joint {
                node,
                inverse_bind: Mat4::from_translation(Vec3::new(0., -0.1, 0.)),
            })
            .collect(),
        nodes,
        morph_weights: (0..4)
            .map(|_| MorphWeight {
                node: order(5),
                name: None,
                rest: 0.,
            })
            .collect(),
        clips: vec![clip(0.), clip(0.3)],
        springs: SpringSystem::default(),
    }
}

/// One frame of the documented path for one instance: two clips sampled,
/// crossfaded and layered, then composed into joint matrices.
struct Animator {
    walk: Pose,
    run: Pose,
    reference: Pose,
    mask: BoneMask,
    workspace: IkWorkspace,
    locals: Vec<Mat4>,
    joints: JointMatrices,
}

impl Animator {
    fn new(rig: &Rig) -> Self {
        Self {
            walk: Pose::rest(rig),
            run: Pose::rest(rig),
            reference: Pose::rest(rig),
            mask: BoneMask::subtree(rig, NODES - 5, 0.7),
            workspace: IkWorkspace::default(),
            locals: Vec::new(),
            joints: JointMatrices::new(),
        }
    }

    fn frame(&mut self, rig: &Rig, time: f32) {
        self.walk.sample(rig, &rig.clips[0], time, Wrap::Loop);
        self.run.sample(rig, &rig.clips[1], time * 1.3, Wrap::Loop);
        self.reference.sample(rig, &rig.clips[1], 0., Wrap::Clamp);
        self.walk.blend(&self.run, 0.4);
        self.walk.add(&self.run, &self.reference, 0.2);
        self.walk.blend_masked(&self.run, &self.mask, 0.3);
        self.walk
            .add_masked(&self.run, &self.reference, &self.mask, 0.25);
        let shoulder = NODES - 7;
        let root = self
            .walk
            .node_global(rig, shoulder, &mut self.workspace)
            .unwrap()
            .w_axis
            .truncate();
        assert!(self.walk.solve_two_bone_ik(
            rig,
            TwoBoneIk::new(shoulder, shoulder - 1, shoulder - 2),
            root + Vec3::Z * 0.3,
            root + Vec3::X,
            0.8,
            &mut self.workspace
        ));
        let head = LookAtBone {
            node: NODES - 6,
            forward_local: Vec3::Z,
            up_local: Vec3::Y,
            max_yaw: 1.,
            max_pitch: 0.5,
            weight: 1.,
        };
        assert!(
            self.walk
                .solve_look_at(rig, &[head], Vec3::Z, 0.5, &mut self.workspace)
        );
        self.walk.local_matrices(&mut self.locals);
        rig.joint_matrices(&self.locals, &mut self.joints)
            .expect("the pose is the rig's");
    }
}

// Plausible defects: composing joint matrices into a fresh vector, or
// fresh scratch for node transforms or ancestor walks, on every call;
// sampling or blending reallocating a pose's buffers.
#[wasm_bindgen_test(unsupported = test)]
fn a_steady_animation_frame_allocates_nothing() {
    let rig = rig();
    let mut animator = Animator::new(&rig);
    // The first frame sizes the buffers.
    animator.frame(&rig, 0.);
    assert_eq!(animator.joints.matrices().len(), NODES);
    let made = allocations(|| {
        for frame in 1..30 {
            animator.frame(&rig, frame as f32 / 30.);
        }
    });
    assert_eq!(made, 0, "allocations in 29 steady frames");
}

// Plausible defect: the allocation count missing allocations, so the test
// above passes whatever the path does. A vector's first push allocates.
#[wasm_bindgen_test(unsupported = test)]
fn the_count_sees_an_allocation() {
    let made = allocations(|| {
        std::hint::black_box(vec![std::hint::black_box(1u8)]);
    });
    assert_eq!(made, 1);
}

// Plausible defects: `step_with`, centre-space history transforms, filtered
// collider sets, sheet link intersections, skipped intermediate traversal, or
// angle-limited pose writes allocating scratch per frame.
#[wasm_bindgen_test(unsupported = test)]
fn spring_bones_step_with_allocates_nothing() {
    let mut rig = rig();
    // Build three descending spring chains off the spine: two linked in a
    // sheet (one centred, one world-space) and one with a skipped node, plus
    // collider groups and cone angle limits.
    let order = |node: usize| NODES - 1 - node;
    let joint = |node: usize| SpringJoint {
        node,
        stiffness: 0.8,
        drag: 0.4,
        gravity: Vec3::new(0., -0.9, 0.),
        radius: 0.03,
    };
    // Arm 0: 6 -> 7 -> 8 -> 9 -> 10 (off spine 4)
    // Arm 1: 11 -> 12 -> 13 -> 14 -> 15 (off spine 4)
    // Leg 0: 16 -> 17 -> 18 -> 19 -> 20 (off root 0)
    rig.springs = SpringSystem {
        colliders: vec![
            Collider {
                node: order(4),
                shape: ColliderShape::Sphere {
                    center: Vec3::ZERO,
                    radius: 0.15,
                },
            },
            Collider {
                node: order(0),
                shape: ColliderShape::Capsule {
                    head: Vec3::ZERO,
                    tail: Vec3::new(0., 0.5, 0.),
                    radius: 0.12,
                },
            },
        ],
        collider_groups: vec![
            ColliderGroup {
                name: Some("upper".into()),
                colliders: vec![0, 1],
            },
            ColliderGroup {
                name: Some("lower".into()),
                colliders: vec![1],
            },
        ],
        springs: vec![
            Spring {
                name: Some("arm_a".into()),
                joints: [6, 7, 8, 9, 10].map(|n| joint(order(n))).to_vec(),
                collider_groups: vec![0],
                center: Some(order(4)),
                max_angle: Some(0.9),
            },
            Spring {
                name: Some("arm_b".into()),
                joints: [11, 12, 13, 14, 15].map(|n| joint(order(n))).to_vec(),
                collider_groups: vec![0, 1],
                center: None,
                max_angle: Some(0.9),
            },
            Spring {
                name: Some("leg_skipped".into()),
                // Skips node 17 and 19 to exercise intermediate path composition.
                joints: [16, 18, 20].map(|n| joint(order(n))).to_vec(),
                collider_groups: vec![1],
                center: Some(order(0)),
                max_angle: Some(1.1),
            },
        ],
    };
    let sheet = Sheet {
        chains: vec![0, 1],
        shear: true,
        stiffness: 0.5,
        ..Sheet::default()
    };
    let mut springs = SpringBones::from_rig(&rig, &[sheet]).expect("valid spring system");
    let mut pose = Pose::rest(&rig);
    let mut locals = Vec::new();
    let mut joints = JointMatrices::new();
    let mut run_frame = |frame: usize| -> Quat {
        let t = frame as f32 / 45.;
        pose.sample(&rig, &rig.clips[0], t, Wrap::Loop);
        let world = Mat4::from_rotation_translation(
            Quat::from_rotation_y(t * 1.2),
            Vec3::new((t * 2.).sin(), 0., t * 1.5),
        );
        if frame.is_multiple_of(2) {
            springs.step_with_bones(&rig, &mut pose, world, 1. / 45., |s| {
                Vec3::X * s.fraction - s.velocity_world * 0.01
            });
        } else {
            springs.step_with(
                &rig,
                &mut pose,
                world,
                |chain, root| Vec3::new((root.x + chain as f32).sin() * 0.5, 0., 0.3),
                1. / 45.,
            );
        }
        pose.local_matrices(&mut locals);
        rig.joint_matrices(&locals, &mut joints).unwrap();
        pose.nodes[order(6)].rotation
    };
    // Warm up Pose/locals/joints buffers before counting.
    let initial_rot = run_frame(0);
    let mut final_rot = initial_rot;
    let made = allocations(|| {
        for frame in 1..40 {
            final_rot = run_frame(frame);
        }
    });
    assert_eq!(
        made, 0,
        "allocations in 39 steady centered/filtered/linked/angle-limited spring_bones frames"
    );
    assert_ne!(
        final_rot, initial_rot,
        "spring chain did not move during allocation test"
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
    use sgl_3d::deformation::{Influence, MeshDeformation, MorphDelta, MorphTarget};
    use sgl_3d::{InstanceState, Mobility, Scene};

    /// A skinned, morphed strip of `NODES` vertices, one per joint.
    fn asset(rig: Rig) -> Asset {
        let vertex = |i: usize| Vertex {
            uv1: [0.0; 2],
            position: [i as f32 * 0.1, (i % 2) as f32, 0.],
            normal: [0., 0., 1.],
            uv: [0.; 2],
            tangent: [1., 0., 0., 1.],
            color: [1.; 4],
        };
        Asset {
            meshes: vec![CpuMesh {
                vertices: (0..NODES).map(vertex).collect(),
                indices: (0..NODES as u32 - 2)
                    .flat_map(|i| [i, i + 1, i + 2])
                    .collect(),
                material: 0,
                deformation: MeshDeformation {
                    influences: (0..NODES as u32)
                        .map(|joint| Influence {
                            joints: [joint, 0, 0, 0],
                            weights: [1., 0., 0., 0.],
                        })
                        .collect(),
                    morph_targets: (0..4)
                        .map(|weight| MorphTarget {
                            weight,
                            deltas: vec![
                                MorphDelta {
                                    position: [0., 0., 0.1],
                                    ..Default::default()
                                };
                                NODES
                            ],
                        })
                        .collect(),
                },
            }],
            materials: vec![Material::default()],
            images: Vec::new(),
            rig,
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        }
    }

    // Plausible defects: posing an instance building its upload words or
    // its meshes' deformed bounds in fresh vectors every call. Posing
    // uploads the joint matrices and morph weights with one
    // `Queue::write_buffer`, which allocates its staging buffer in wgpu;
    // the oracle is as many writes of as many bytes made directly.
    #[test]
    fn posing_an_instance_every_frame_allocates_nothing() {
        let adapter =
            pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()));
        let Ok(adapter) = adapter else {
            assert!(
                !std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0"),
                "GPU required"
            );
            eprintln!("skipping GPU test: no adapter");
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let rig = rig();
        let mut scene = Scene::new(&device, &queue);
        let model = scene
            .add_asset(&device, &queue, asset(rig.clone()))
            .unwrap()
            .model;
        let instance = scene
            .add_instance(&device, &queue, InstanceState::new(model), Mobility::Moving)
            .unwrap();
        let mut animator = Animator::new(&rig);
        let mut frame = |time: f32| {
            animator.frame(&rig, time);
            scene
                .set_instance_deformation(
                    &queue,
                    instance,
                    animator.joints.matrices(),
                    &animator.walk.morph_weights,
                )
                .unwrap();
        };
        // Each frame is submitted, as a game's is, outside the count: wgpu
        // keeps its writes until a submission.
        let submit = || {
            queue.submit([]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        };
        frame(0.);
        submit();
        let mut made = 0;
        for step in 1..30 {
            made += allocations(|| frame(step as f32 / 30.));
            submit();
        }
        // Each joint's matrix and each morph weight, as 32-bit words.
        let upload = (NODES * 16 + 4) * 4;
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: upload as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let words = vec![0u8; upload];
        queue.write_buffer(&target, 0, &words);
        submit();
        let mut written = 0;
        for _ in 1..30 {
            written += allocations(|| queue.write_buffer(&target, 0, &words));
            submit();
        }
        assert_eq!(
            made, written,
            "allocations in 29 steady frames against 29 bare uploads"
        );
    }
}

// A short take forces repeated cuts, covering search, blend history,
// limb correction and solved-pose feedback after warm-up.
#[wasm_bindgen_test(unsupported = test)]
fn motion_matching_and_rolling_support_reuse_storage() {
    use sgl_3d::animation::{
        CharacterAnimator, CharacterHooks, MotionAdaptation, MotionDatabase, MotionFoot,
        MotionFrame, MotionRoot, MotionTake, MotionTrajectory, MotionWarpTarget, MotionWarpWindow,
    };
    struct Moving;
    impl CharacterHooks for Moving {
        fn warp_target(&mut self, previous: MotionRoot, frame: usize) -> Option<MotionWarpTarget> {
            Some(MotionWarpTarget {
                root: MotionRoot {
                    pos: previous.pos + Vec3::X * (0.02 * frame as f32),
                    yaw: 0.2,
                },
            })
        }
        fn floor_height(&mut self, _: usize, point: Vec3) -> Option<f32> {
            Some(0.1 * point.z)
        }
    }
    let rig = rig();

    // Exercise the real full-body model on this rig's corresponding limbs.
    let joints = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24,
    ]
    .map(|n| NODES - 1 - n);
    let feet = [14, 18].map(|i| MotionFoot {
        leg: TwoBoneIk::new(joints[i], joints[i + 1], joints[i + 2]),
        knee_axis: Vec3::X,
        ankle_from_shoe: Quat::IDENTITY,
        sole: [-0.05, 0.10, 0.14].map(|z| Vec3::new(0., -0.1, z)),
        half_width: 0.04,
        margin: 0.,
    });
    let prepare = |height| {
        let take = MotionTake::new(
            &[MotionFrame {
                root: MotionRoot::default(),
                hip: Vec3::Y * height,
                contacts: Some([1.; 2]),
            }; 40],
            &[Quat::IDENTITY; 40 * 22],
        )
        .unwrap();
        let bytes = MotionDatabase::bake(&rig, &joints, feet, &[take]).unwrap();
        MotionDatabase::from_bytes(&bytes, joints.len()).unwrap()
    };
    let db = prepare(0.);
    let crouched = prepare(-0.1);
    let model = sgl_3d::animation::MotionTransitionModel::from_bytes(include_bytes!(
        "../fixtures/character/transition.sgtn"
    ))
    .unwrap();
    let mut actor = CharacterAnimator::new(&db, &rig, &joints, feet)
        .unwrap()
        .with_transition_model(&model)
        .unwrap();
    actor.set_adaptation(MotionAdaptation {
        terrain: 1.,
        stride: 1.,
        orientation: 1.,
        slope: 1.,
    });
    let mut root = MotionRoot::default();
    let target = MotionTrajectory {
        next: root,
        future: [root; 3],
    };
    let frames: [_; 14] = std::array::from_fn(|i| MotionFrame {
        root: MotionRoot {
            pos: Vec3::Z * (0.02 * i as f32),
            yaw: 0.,
        },
        hip: Vec3::Y,
        contacts: (i != 3).then_some([0., 1.]),
    });
    let action = MotionTake::new(&frames, &[Quat::IDENTITY; 14 * 22])
        .unwrap()
        .with_warp_window(MotionWarpWindow { start: 0, end: 3 })
        .unwrap();
    actor.tick(&rig, root, target, &mut ()).unwrap();
    let made = allocations(|| {
        for tick in 0..160 {
            if tick == 45 {
                actor.set_locomotion(&crouched).unwrap();
            }
            if tick == 105 {
                actor.set_locomotion(&db).unwrap();
            }
            if tick == 90 || tick == 91 {
                actor.play(&action).unwrap();
            }
            if tick == 92 {
                actor.cancel_action();
            }
            if tick == 120 {
                actor.play(&action).unwrap();
            }
            if tick == 135 {
                actor.reset();
            }
            root = actor.tick(&rig, root, target, &mut Moving).unwrap().root;
        }
    });
    assert_eq!(
        made, 0,
        "allocations across take changes, action and re-entry"
    );
}

// Count prediction, resolved movement history and both torso writes together.
#[wasm_bindgen_test(unsupported = test)]
fn live_intent_and_torso_lean_allocate_nothing() {
    use sgl_3d::animation::{MotionIntent, MotionLean, MotionRoot};
    let mut pose = Pose::rest(&rig());
    let mut intent = MotionIntent::default();
    let mut lean = MotionLean::new();
    let mut root = MotionRoot::default();
    let mut tick = |direction, facing| {
        let path = intent.update(root, direction, 1.5, facing);
        lean.advance(root, path.next);
        lean.apply(&mut pose, 1, 0.6);
        lean.apply(&mut pose, 2, 0.4);
        root = path.next;
        std::hint::black_box((&pose, path));
    };
    tick(Vec3::Z, None);
    let made = allocations(|| {
        for dir in [Vec3::Z, Vec3::X, Vec3::NEG_Z, Vec3::ZERO] {
            for _ in 0..30 {
                tick(dir, (dir == Vec3::NEG_Z).then_some(0.));
            }
        }
    });
    assert_eq!(
        made, 0,
        "allocations during travel, turning, strafing and braking"
    );
}
