//! Instance footprints observed in real frames (the register's M-23): the
//! transparency and composition mask where a changed live instance stands,
//! and nowhere else, for one frame, under TAA and FSR. Every expected pixel comes from the fixture's geometry projected by hand,
//! never from the shaders.
use crate::asset::{Asset, CpuMesh, Image, MaterialTexture, Vertex};
use crate::deformation::{Influence, MeshDeformation};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::{
    AlphaMode, Camera, FrameInput, InstanceId, InstanceState, Mobility, ModelId, Scene,
    test_support,
};
use glam::{Mat4, Vec2, Vec3};

const SIZE: [u32; 2] = [64, 64];

/// Where the card stands, and the point of the view far from every card.
const LEFT: Vec3 = Vec3::new(-1.2, 0., -5.);
const RIGHT: Vec3 = Vec3::new(1.2, 0., -5.);
const FAR: Vec3 = Vec3::new(0., 1.6, -5.);

fn settings(antialiasing: settings::Antialiasing) -> Settings {
    Settings {
        antialiasing,
        fsr_quality: settings::FsrQuality::NativeAa,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    }
}

/// The camera at the origin looking down -Z.
fn camera() -> Camera {
    Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    }
}

/// Where world point `p` lands in the camera's frame, in pixels from the
/// top left.
fn pixel(p: Vec3) -> Vec2 {
    let camera = camera();
    let clip = camera.projection * camera.view * p.extend(1.);
    let ndc = clip.truncate().truncate() / clip.w;
    Vec2::new(
        (ndc.x * 0.5 + 0.5) * SIZE[0] as f32,
        (0.5 - ndc.y * 0.5) * SIZE[1] as f32,
    )
}

/// A square facing +Z centred at `centre`, `half` metres to each side, its
/// U rising along +X, with the fixture material.
fn square(centre: Vec3, half: f32) -> CpuMesh {
    CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| Vertex {
                tangent: [1., 0., 0., 1.],
                position: (centre + Vec3::new(x * half, y * half, 0.)).to_array(),
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                uv1: [0.0; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: MeshDeformation::default(),
    }
}

/// An asset of one square of `half` about `centre` in its model's space.
fn card(centre: Vec3, half: f32) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes = vec![square(centre, half)];
    asset
}

/// A renderer running `antialiasing` at the scene size, or `None` where it
/// cannot.
fn renderer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    antialiasing: settings::Antialiasing,
) -> Option<(TestRenderer, Settings, wgpu::TextureView)> {
    let settings = settings(antialiasing);
    let renderer = TestRenderer::for_test(device, queue, SIZE, &settings);
    if renderer.view.antialiasing_in_effect(&settings) != antialiasing {
        eprintln!("skipping {antialiasing:?}: {:?}", renderer.view.fsr_error());
        return None;
    }
    let output = crate::view::targets::target(device, "footprint frames", SIZE, gbuffer::COLOR);
    Some((renderer, settings, output))
}

/// One frame of `scene`, finished, and its transparency and composition
/// mask, 0..=255 at each pixel; none where the frame bound no masks.
fn frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (renderer, settings, output): &mut (TestRenderer, Settings, wgpu::TextureView),
    scene: &mut Scene,
) -> Option<Vec<u8>> {
    let input = FrameInput::new(camera());
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        scene,
        &input,
        settings,
        output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(scene);
    let masks = renderer.targets().temporal_masks()?;
    Some(test_support::read(device, queue, masks[1].texture(), 1))
}

fn at(marks: &[u8], p: Vec3) -> u8 {
    let p = pixel(p);
    marks[p.y as usize * SIZE[0] as usize + p.x as usize]
}

fn place(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    model: ModelId,
    pose: Mat4,
    mobility: Mobility,
) -> InstanceId {
    let state = InstanceState {
        pose,
        ..InstanceState::new(model)
    };
    scene.add_instance(device, queue, state, mobility).unwrap()
}

/// An edit of a scene holding one card, and the points it marks.
type Edit = fn(&mut Scene, &wgpu::Device, &wgpu::Queue, &Fixture);

/// What an edit works on: the card at `LEFT` (its instance, model and
/// material), the model of a card at `RIGHT` in its model's space, and a
/// static card below `LEFT`.
struct Fixture {
    card: InstanceId,
    model: ModelId,
    material: crate::MaterialId,
    right: ModelId,
    fixed: InstanceId,
}

fn fixture(device: &wgpu::Device, queue: &wgpu::Queue, scene: &mut Scene) -> Fixture {
    let ids = scene.add_asset(device, queue, card(LEFT, 0.5)).unwrap();
    let (model, material) = (ids.model, ids.materials[0]);
    let right = scene
        .add_asset(device, queue, card(RIGHT, 0.5))
        .unwrap()
        .model;
    let card = place(
        device,
        queue,
        scene,
        model,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    // A static card below, which only the static move edits.
    let low = scene.add_asset(device, queue, card_below()).unwrap().model;
    let fixed = place(device, queue, scene, low, Mat4::IDENTITY, Mobility::Static);
    Fixture {
        card,
        model,
        material,
        right,
        fixed,
    }
}

/// The static card: below `LEFT`.
fn card_below() -> Asset {
    card(LEFT - Vec3::Y * 1.2, 0.4)
}

// Plausible defects: a live change no motion vector describes leaving its new
// pixels unmarked (TAA then lags in-place shading edits and arrivals at rest),
// marking pixels far from it, keeping the mark a frame longer, or raising the
// view-wide signal as before. Each edit is made at rest on a scene holding no
// other mask writer. The oracle is M-23 (D-157): in the frame after the edit
// the transparency and composition mask is 255 where the changed live card
// stands, hand-projected, and 0 far from it. The scene raises nothing
// view-wide; a frame later nothing is marked or pending and the frame binds no
// masks (F-15). FSR runs the addition where the device has it.
#[test]
fn a_changed_instance_marks_where_it_stands_and_nothing_else() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let edits: [(&str, Edit, &[Vec3]); 4] = [
        (
            "added",
            |scene, device, queue, f| {
                place(
                    device,
                    queue,
                    scene,
                    f.right,
                    Mat4::IDENTITY,
                    Mobility::Moving,
                );
            },
            &[RIGHT],
        ),
        (
            "given another model",
            |scene, _, queue, f| {
                let state = InstanceState {
                    model: f.right,
                    ..*scene.instance(f.card).unwrap()
                };
                scene.set_instance(queue, f.card, state).unwrap();
            },
            &[RIGHT],
        ),
        (
            "a static card moved",
            |scene, _, queue, f| {
                let state = InstanceState {
                    pose: Mat4::from_translation(RIGHT - LEFT),
                    ..*scene.instance(f.fixed).unwrap()
                };
                scene.set_instance(queue, f.fixed, state).unwrap();
            },
            &[Vec3::new(1.2, -1.2, -5.)],
        ),
        (
            "its geometry replaced",
            |scene, device, queue, f| {
                let mesh = square(RIGHT, 0.5);
                let prepared = crate::PreparedModel::new(vec![crate::ModelMesh {
                    vertices: mesh.vertices,
                    indices: mesh.indices,
                    material: f.material,
                    deformation: MeshDeformation::default(),
                }])
                .unwrap();
                scene.set_model(device, queue, f.model, prepared).unwrap();
            },
            &[RIGHT],
        ),
    ];
    let methods = [settings::Antialiasing::Taa, settings::Antialiasing::Fsr3];
    for method in methods {
        for (name, edit, marked) in edits {
            if method != settings::Antialiasing::Taa && name != "added" {
                continue;
            }
            let Some(mut frames) = renderer(&device, &queue, method) else {
                continue;
            };
            let mut scene = Scene::new(&device, &queue);
            let f = fixture(&device, &queue, &mut scene);
            for _ in 0..2 {
                frame(&device, &queue, &mut frames, &mut scene);
            }
            assert!(
                frame(&device, &queue, &mut frames, &mut scene).is_none(),
                "{method:?} {name}: a frame without a change binds no masks"
            );
            edit(&mut scene, &device, &queue, &f);
            assert!(
                !scene.rigid_objects_changed(),
                "{method:?} {name}: nothing view-wide"
            );
            let marks = frame(&device, &queue, &mut frames, &mut scene)
                .unwrap_or_else(|| panic!("{method:?} {name}: the frame binds the masks"));
            for &p in marked {
                assert_eq!(at(&marks, p), 255, "{method:?} {name}: {p}");
            }
            assert_eq!(at(&marks, FAR), 0, "{method:?} {name}: far from it");
            let after = frame(&device, &queue, &mut frames, &mut scene);
            assert_eq!(scene.footprints.pending(), 0, "{method:?} {name}: retired");
            assert!(
                after.is_none(),
                "{method:?} {name}: a frame later binds masks nothing marks"
            );
        }
    }
}

// A vacated 1 m square at z=-5 is 64/(10 tan(0.5)) pixels across.
// The steady projection determines the outward integer rectangle even on
// a jittered frame. Only the smaller square in front can write depth.
#[test]
fn a_departure_marks_both_masks_except_in_front_of_the_card() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let f = fixture(&device, &queue, &mut scene);
    let cover = scene
        .add_asset(&device, &queue, card(LEFT * 0.5, 0.10))
        .unwrap()
        .model;
    place(
        &device,
        &queue,
        &mut scene,
        cover,
        Mat4::IDENTITY,
        Mobility::Static,
    );
    frame(&device, &queue, &mut frames, &mut scene);
    scene.remove_instance(f.card).unwrap();
    let composition = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    let targets = frames.0.targets();
    let reactive = test_support::mask_red(
        &device,
        &queue,
        targets.temporal_masks().unwrap()[0].texture(),
    );
    let depth = test_support::read(&device, &queue, targets.depth.texture(), 4);
    let metres = 32. / (5. * 0.5_f32.tan());
    let centre = Vec2::new(32. + LEFT.x * metres, 32.);
    let low = (centre - 0.5 * metres).floor();
    let high = (centre + 0.5 * metres).ceil();
    let mut blocked = 0;
    let mut marked = 0;
    for (i, &value) in composition.iter().enumerate() {
        let p = Vec2::new((i % 64) as f32, (i / 64) as f32);
        let inside = p.cmpge(low).all() && p.cmplt(high).all();
        let covered = f32::from_ne_bytes(depth[i * 4..i * 4 + 4].try_into().unwrap()) > 0.1 / 5.;
        let mark = inside && !covered;
        blocked += usize::from(inside && covered);
        marked += usize::from(mark);
        assert_eq!(value, if mark { 255 } else { 0 }, "composition {p}");
        // 0.9 in R8Unorm lies halfway between codes 229 and 230.
        if mark {
            assert!(
                [229, 230].contains(&reactive[i]),
                "reactive {p}: {}",
                reactive[i]
            );
        } else {
            assert_eq!(reactive[i], 0, "reactive {p}");
        }
    }
    assert!(blocked > 0 && marked > 0);
    assert!(frame(&device, &queue, &mut frames, &mut scene).is_none());
}

// Plausible defects (sgl#945; M-23, M-11): an edit of an instance's
// material override, which changes its shading where it stands still,
// leaving its pixels unmarked, or marking its plain sibling of the same
// model and material; a faded instance, drawn blended, not marking its
// coverage, or left with a footprint as well; a fade's end leaving the
// restored opaque surface unmarked. The oracle is M-23 (D-157) and M-11:
// the frame after an opaque tint or fade-end edit marks transparency and
// composition 255 where the instance stands, and 0 at its sibling and far
// from both; while it is faded, each frame marks its coverage there, its base
// alpha, 1, times the override's (0.5: 127.5 of 255; 0.25: 63.75), with no
// footprint; a TAA frame after none of these binds no masks (F-15).
#[test]
fn an_override_edit_marks_its_instance_and_a_fade_marks_its_coverage() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, card(Vec3::ZERO, 0.5))
        .unwrap()
        .model;
    let [card, _sibling] = [LEFT, RIGHT].map(|at| {
        let pose = Mat4::from_translation(at);
        place(&device, &queue, &mut scene, model, pose, Mobility::Moving)
    });
    for _ in 0..2 {
        frame(&device, &queue, &mut frames, &mut scene);
    }
    let alpha = |alpha| crate::MaterialOverride {
        alpha,
        ..crate::MaterialOverride::default()
    };
    let tinted = crate::MaterialOverride {
        tint: [1., 0.2, 0.2],
        ..crate::MaterialOverride::default()
    };
    // Each edit, what the frame after it marks at the card, and what the
    // frame after that does (none: it binds no masks).
    let edits = [
        ("tinted", Some(tinted), 255, None),
        ("faded", Some(alpha(0.5)), 128, Some(128)),
        ("faded further", Some(alpha(0.25)), 64, Some(64)),
        ("restored", None, 255, None),
    ];
    for (name, over, marked, later) in edits {
        scene
            .set_instance_material_override(&queue, card, over)
            .unwrap();
        assert!(!scene.rigid_objects_changed(), "{name}: nothing view-wide");
        let marks = frame(&device, &queue, &mut frames, &mut scene)
            .unwrap_or_else(|| panic!("{name}: the frame binds the masks"));
        let close = |mark: u8, expected: u8| mark.abs_diff(expected) <= 1;
        assert!(
            close(at(&marks, LEFT), marked),
            "{name}: {} at the card, expected {marked}",
            at(&marks, LEFT)
        );
        assert_eq!(at(&marks, RIGHT), 0, "{name}: its sibling");
        assert_eq!(at(&marks, FAR), 0, "{name}: far from it");
        let after = frame(&device, &queue, &mut frames, &mut scene);
        assert_eq!(scene.footprints.pending(), 0, "{name}: retired");
        match (after, later) {
            (None, None) => {}
            (Some(marks), Some(coverage)) => {
                assert!(
                    close(at(&marks, LEFT), coverage),
                    "{name}, a frame later: {} at the card, expected {coverage}",
                    at(&marks, LEFT)
                );
                assert_eq!(at(&marks, RIGHT), 0, "{name}, a frame later: its sibling");
            }
            (after, _) => panic!(
                "{name}: a frame later the masks are {}",
                if after.is_some() {
                    "bound"
                } else {
                    "not bound"
                }
            ),
        }
    }
}

// Plausible defects: where a live instance stands left unmarked where the
// camera's cull draws a coarser level whose surface lies behind the base
// level's; a masked mesh's cut-out texels left unmarked on a stand edit; or a
// deforming instance marked at its bind pose rather than its deformed
// positions. The oracle is M-23's rule: where a changed live instance stands
// is drawn with no depth test, so a card appearing behind a wall marks the
// pixels it projects to; cut-out texels are marked; a skinned card translated
// by its one joint marks where the joint put it on an override edit, and not
// where its bind pose lies.
#[test]
fn footprints_follow_depth_cut_outs_and_deformation_where_instances_stand() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    // A wall at 3 m before `LEFT`, covering it.
    let mut scene = Scene::new(&device, &queue);
    let wall = scene
        .add_asset(&device, &queue, card(Vec3::new(-1.2, 0., -3.), 0.8))
        .unwrap()
        .model;
    place(
        &device,
        &queue,
        &mut scene,
        wall,
        Mat4::IDENTITY,
        Mobility::Static,
    );
    let behind = scene
        .add_asset(&device, &queue, card(LEFT, 0.3))
        .unwrap()
        .model;
    for _ in 0..3 {
        frame(&device, &queue, &mut frames, &mut scene);
    }
    place(
        &device,
        &queue,
        &mut scene,
        behind,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    assert_eq!(at(&marks, LEFT), 255, "where a card stands behind the wall");

    // A masked card whose left half is cut out, edited in place.
    let mut scene = Scene::new(&device, &queue);
    let mut masked = card(RIGHT, 0.5);
    masked.images = vec![Image::Rgba8(test_support::half_cut_out())];
    masked.materials[0].base_texture = Some(MaterialTexture::new(0));
    masked.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
    let masked = scene.add_asset(&device, &queue, masked).unwrap().model;
    let id = place(
        &device,
        &queue,
        &mut scene,
        masked,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    for _ in 0..3 {
        frame(&device, &queue, &mut frames, &mut scene);
    }
    scene
        .set_instance_material_override(
            &queue,
            id,
            Some(crate::MaterialOverride {
                tint: [1., 0.2, 0.2],
                ..crate::MaterialOverride::default()
            }),
        )
        .unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    let cut_out = RIGHT - Vec3::X * 0.25;
    assert_eq!(at(&marks, cut_out), 255, "a cut-out texel where it stands");

    // A skinned card at `LEFT` whose joint carries it to `RIGHT`, edited in place.
    let mut scene = Scene::new(&device, &queue);
    let mut skinned = card(LEFT, 0.5);
    skinned.meshes[0].deformation = MeshDeformation {
        influences: vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.],
            };
            4
        ],
        morph_targets: Vec::new(),
    };
    let skinned = scene.add_asset(&device, &queue, skinned).unwrap().model;
    let id = place(
        &device,
        &queue,
        &mut scene,
        skinned,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    let joint = [Mat4::from_translation(RIGHT - LEFT)];
    scene
        .set_instance_deformation(&queue, id, &joint, &[])
        .unwrap();
    for _ in 0..3 {
        frame(&device, &queue, &mut frames, &mut scene);
    }
    scene
        .set_instance_material_override(
            &queue,
            id,
            Some(crate::MaterialOverride {
                tint: [1., 0.2, 0.2],
                ..crate::MaterialOverride::default()
            }),
        )
        .unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    assert_eq!(at(&marks, RIGHT), 255, "where the joint put it");
    assert_eq!(at(&marks, LEFT), 0, "its bind pose");

    // An edit after the last submitted pose must not redirect its departure.
    scene
        .set_instance_deformation(&queue, id, &[Mat4::IDENTITY], &[])
        .unwrap();
    scene.remove_instance(id).unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    assert_eq!(at(&marks, RIGHT), 255, "the last submitted joint");
    assert_eq!(at(&marks, LEFT), 0, "the unseen joint edit");
}

// The old mesh can no longer be looked up after a model swap, or be
// mistaken for blended if a fade started before the hide. Only LEFT
// reached the camera. Geometry with no indices must also vacate LEFT.
#[test]
fn departures_use_submitted_geometry_after_intervening_edits() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    for swap in [true, false] {
        let mut scene = Scene::new(&device, &queue);
        let f = fixture(&device, &queue, &mut scene);
        frame(&device, &queue, &mut frames, &mut scene);
        if swap {
            scene
                .set_instance(&queue, f.card, InstanceState::new(f.right))
                .unwrap();
            scene
                .set_instance_material_override(
                    &queue,
                    f.card,
                    Some(crate::MaterialOverride {
                        alpha: 0.5,
                        ..Default::default()
                    }),
                )
                .unwrap();
            scene.remove_instance(f.card).unwrap();
        } else {
            let empty = crate::PreparedModel::new(vec![crate::ModelMesh {
                vertices: square(RIGHT, 0.5).vertices,
                indices: vec![],
                material: f.material,
                deformation: Default::default(),
            }])
            .unwrap();
            scene.set_model(&device, &queue, f.model, empty).unwrap();
        }
        let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
        assert_eq!(at(&marks, LEFT), 255, "submitted card, swap={swap}");
        assert_eq!(at(&marks, RIGHT), 0, "unsubmitted card, swap={swap}");
    }
}

// M-9 alone never reaches FSR. Fill the window entirely off screen,
// then remove the only visible card. A dropped overflow loses its mask.
#[test]
fn departure_overflow_marks_one_fsr_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Fsr3) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let f = fixture(&device, &queue, &mut scene);
    let offscreen = Mat4::from_translation(Vec3::X * 100.);
    let others: Vec<_> = (0..1024)
        .map(|_| {
            place(
                &device,
                &queue,
                &mut scene,
                f.right,
                offscreen,
                Mobility::Moving,
            )
        })
        .collect();
    frame(&device, &queue, &mut frames, &mut scene);
    for id in others {
        scene.remove_instance(id).unwrap();
    }
    scene.remove_instance(f.card).unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    assert!(marks.iter().all(|&m| m == 255));
    let next = frame(&device, &queue, &mut frames, &mut scene);
    assert!(next.iter().flatten().all(|&m| m == 0));
}

// A quantized small move can leave the final display unchanged even if
// the masks ignore all motion. Measure them before dilation and resolve.
// The move leaves a 3/4 by 1/2 rectangle in common. The layer supplies
// half the radiance, but changing it affects the whole composite.
#[test]
fn plain_alpha_marks_displaced_area_and_retires_the_last_layer() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut layer = card(LEFT, 0.5);
    layer.materials[0].base[3] = 0.5;
    layer.materials[0].alpha = AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let glass = scene.add_asset(&device, &queue, layer).unwrap().model;
    let solid = scene
        .add_asset(&device, &queue, card(RIGHT, 0.5))
        .unwrap()
        .model;
    let id = place(
        &device,
        &queue,
        &mut scene,
        glass,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    frame(&device, &queue, &mut frames, &mut scene);
    let metres = -2. * LEFT.z * (0.5_f32).tan() / SIZE[0] as f32;
    let offset = Vec3::new(0.25, 0.5, 0.) * metres;
    for (movement, expected) in [
        (Vec3::ZERO, [0., 0.]),
        (offset, [5. / 16., 5. / 8.]),
        (offset, [0., 0.]),
    ] {
        scene
            .set_instance(
                &queue,
                id,
                InstanceState {
                    pose: Mat4::from_translation(movement),
                    ..InstanceState::new(glass)
                },
            )
            .unwrap();
        let composition = frame(&device, &queue, &mut frames, &mut scene).unwrap();
        let reactive = test_support::mask_red(
            &device,
            &queue,
            frames.0.targets().temporal_masks().unwrap()[0].texture(),
        );
        for (image, want) in [&reactive, &composition].into_iter().zip(expected) {
            let observed = f32::from(at(image, LEFT)) / 255.;
            assert!(
                (observed - want).abs() <= 0.5 / 255.,
                "move {movement}, mask {observed}, expected {want}"
            );
            assert_eq!(at(image, FAR), 0);
        }
    }
    // No blended candidate is left to draw a departure mask.
    scene
        .set_instance(&queue, id, InstanceState::new(solid))
        .unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    assert_eq!([LEFT, RIGHT, FAR].map(|p| at(&marks, p)), [255, 255, 0]);
    let next = frame(&device, &queue, &mut frames, &mut scene);
    assert!(next.iter().flatten().all(|&m| m == 0));
}

// An instance-wide reset would make the untouched left half of the model
// flicker too. The two cards share one object record but use different
// materials. A repeated write must not keep the mask alive.
#[test]
fn colour_changes_mark_only_the_affected_mesh() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = card(LEFT, 0.5);
    asset.materials.push(asset.materials[0].clone());
    let mut right = square(RIGHT, 0.5);
    right.material = 1;
    asset.meshes.push(right);
    let ids = scene.add_asset(&device, &queue, asset).unwrap();
    place(
        &device,
        &queue,
        &mut scene,
        ids.model,
        Mat4::IDENTITY,
        Mobility::Static,
    );
    frame(&device, &queue, &mut frames, &mut scene);
    let id = ids.materials[1];
    let mut value = scene.material(id).unwrap();
    value.emission = [0., 4., 0.];
    scene.set_material(&queue, id, value).unwrap();
    let mask = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    assert_eq!(at(&mask, LEFT), 0);
    assert_eq!(at(&mask, RIGHT), 255);
    scene.set_material(&queue, id, value).unwrap();
    assert!(frame(&device, &queue, &mut frames, &mut scene).is_none());
}

// Charging offscreen motion against the draw budget can reject the entire
// view's history. The only visible change is a square crossing the eye.
// Each pixel square touching its old extent must be marked, even the rim
// where the jittered point sample would miss. No other mark may survive.
#[test]
fn offscreen_alpha_motion_keeps_the_last_visible_footprint_local() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut layer = card(LEFT, 0.5);
    layer.materials[0].base[3] = 0.5;
    layer.materials[0].alpha = AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let glass = scene.add_asset(&device, &queue, layer).unwrap().model;
    let behind = Mat4::from_translation(Vec3::Z * 10.);
    let mut actors: Vec<_> = (0..1024)
        .map(|_| place(&device, &queue, &mut scene, glass, behind, Mobility::Moving))
        .collect();
    let visible = place(
        &device,
        &queue,
        &mut scene,
        glass,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    actors.push(visible);
    frame(&device, &queue, &mut frames, &mut scene);
    for id in actors {
        scene
            .set_instance(
                &queue,
                id,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::Z * 11.),
                    ..InstanceState::new(glass)
                },
            )
            .unwrap();
    }
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    let lo = pixel(LEFT + Vec3::new(-0.5, 0.5, 0.)).floor().as_uvec2();
    let hi = pixel(LEFT + Vec3::new(0.5, -0.5, 0.)).ceil().as_uvec2();
    for (i, &mark) in marks.iter().enumerate() {
        let x = i as u32 % SIZE[0];
        let y = i as u32 / SIZE[0];
        let covered = (lo.x..hi.x).contains(&x) && (lo.y..hi.y).contains(&y);
        assert_eq!(mark, if covered { 255 } else { 0 }, "pixel {x},{y}");
    }
    assert!(
        frame(&device, &queue, &mut frames, &mut scene)
            .iter()
            .flatten()
            .all(|&m| m == 0)
    );
}

// Reclassifying the right-hand alpha layer for TAA must not put the
// opaque left-hand mesh on the shared list of changed geometry.
#[test]
fn changing_alpha_tracking_spares_opaque_siblings_in_fsr() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Fsr3) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut mixed = super::composition_tests::glass();
    let mut glass = square(RIGHT, 0.5);
    glass.material = 1;
    mixed
        .materials
        .insert(0, card(LEFT, 0.5).materials.remove(0));
    mixed.meshes = vec![square(LEFT, 0.5), glass];
    let ids = scene.add_asset(&device, &queue, mixed).unwrap();
    place(
        &device,
        &queue,
        &mut scene,
        ids.model,
        Mat4::IDENTITY,
        Mobility::Static,
    );
    frame(&device, &queue, &mut frames, &mut scene);
    let material = ids.materials[1];
    let mut values = scene.material(material).unwrap();
    for layers in [Some(super::composition_tests::STILL), None] {
        values.normal_layers = layers;
        scene.set_material(&queue, material, values).unwrap();
        let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
        assert_eq!(at(&marks, LEFT), 0);
        assert_eq!(at(&marks, RIGHT), 102); // 40% covered
    }
}

// A quarter-pixel move across a pixel boundary. Neither end has a
// fragment at this jitter site. A binary mark would expose unfiltered
// colour on every slight movement of an animated translucent silhouette.
#[test]
fn a_missed_strand_marks_the_fraction_displaced_at_both_ends() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let metres = 10. * (0.5_f32).tan() / 64.;
    let mut strand = super::composition_tests::glass();
    let mut strip = square(Vec3::new(0., 0., -5.), 1.);
    for v in &mut strip.vertices {
        v.position[0] = (v.position[0] + 1.) * metres / 8.;
    }
    strand.meshes = vec![strip];
    let model = scene.add_asset(&device, &queue, strand).unwrap().model;
    let id = place(
        &device,
        &queue,
        &mut scene,
        model,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    frame(&device, &queue, &mut frames, &mut scene);
    scene
        .set_instance(
            &queue,
            id,
            InstanceState {
                pose: Mat4::from_translation(Vec3::NEG_X * metres / 4.),
                ..InstanceState::new(model)
            },
        )
        .unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    for (x, &mark) in marks.chunks_exact(64).nth(32).unwrap().iter().enumerate() {
        let expected = if (31..=32).contains(&x) { 0.25 } else { 0. };
        assert!(
            (f32::from(mark) / 255. - expected).abs() <= 0.5 / 255.,
            "column {x}, mask {mark}"
        );
    }
}

// The near plane cuts the corner of the projected triangle, leaving
// 0 <= x+y <= 0.6 in NDC. The second triangle is edge-on along x=y.
// Neither its rectangle nor the missing corner can change a pixel.
#[test]
fn moving_alpha_excludes_the_clipped_corner_and_edge_on_geometry() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut glass = super::composition_tests::glass();
    let mut triangles = square(LEFT, 0.5);
    triangles.vertices = [
        (0.9, 0.9, 0.05),
        (-0.9, 0.9, 0.2),
        (0.9, -0.9, 0.2),
        (-0.8, -0.8, 1.),
        (0., 0., 2.),
        (0.8, 0.8, 1.),
    ]
    .map(|(x, y, z)| {
        let h = z * (0.5_f32).tan();
        Vertex {
            position: [x * h, y * h, -z],
            ..triangles.vertices[0]
        }
    })
    .to_vec();
    triangles.indices = vec![0, 1, 2, 3, 4, 5];
    glass.meshes = vec![triangles];
    let model = scene.add_asset(&device, &queue, glass).unwrap().model;
    let id = place(
        &device,
        &queue,
        &mut scene,
        model,
        Mat4::IDENTITY,
        Mobility::Moving,
    );
    frame(&device, &queue, &mut frames, &mut scene);
    scene
        .set_instance(
            &queue,
            id,
            InstanceState {
                pose: Mat4::from_translation(Vec3::Z * 10.),
                ..InstanceState::new(model)
            },
        )
        .unwrap();
    let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
    for (i, &mark) in marks.iter().enumerate() {
        let x = (i % 64) as f32;
        let y = (i / 64) as f32;
        // Ignore exact tangencies at x+y=0. The visible portion is
        // bounded by x<=0.9 and y<=0.9, including the two short edges.
        let lo = (x - y - 1.) / 32.;
        let hi = (x - y + 1.) / 32.;
        if hi == 0. {
            continue;
        }
        let visible = hi > 0. && lo < 0.6 && x < 60.8 && y + 1. > 3.2;
        assert_eq!(mark, if visible { 255 } else { 0 }, "pixel {x},{y}");
    }
}

// Only the right mesh starts and stops using normal layers. Counting its
// departure twice exceeds the budget with just 513 unchanged placements.
// Marking every translucent sibling also invalidates LEFT.
#[test]
fn changing_alpha_tracking_marks_only_the_changed_mesh_once() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some(mut frames) = renderer(&device, &queue, settings::Antialiasing::Taa) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut mixed = super::composition_tests::glass();
    let mut glass = square(RIGHT, 0.2);
    glass.material = 1;
    mixed.materials.push(mixed.materials[0].clone());
    mixed.meshes = vec![square(LEFT, 0.2), glass];
    let ids = scene.add_asset(&device, &queue, mixed).unwrap();
    for _ in 0..513 {
        place(
            &device,
            &queue,
            &mut scene,
            ids.model,
            Mat4::IDENTITY,
            Mobility::Static,
        );
    }
    frame(&device, &queue, &mut frames, &mut scene);
    frame(&device, &queue, &mut frames, &mut scene);
    let material = ids.materials[1];
    let mut values = scene.material(material).unwrap();
    for layers in [Some(super::composition_tests::STILL), None] {
        values.normal_layers = layers;
        scene.set_material(&queue, material, values).unwrap();
        let marks = frame(&device, &queue, &mut frames, &mut scene).unwrap();
        assert_eq!([FAR, LEFT, RIGHT].map(|p| at(&marks, p)), [0, 0, 255]);
    }
}
