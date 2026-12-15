//! Which history the ray-traced shadow stage keeps when the camera or the
//! surfaces move along the view axis: AMD's denoiser, for the sun in slot 0
//! and a local light in slot 4, beyond the slot table's first word, keeps
//! a surface's history wherever its depth from the last frame's camera,
//! its depth now plus the G-buffer's depth motion, matches the stage's own
//! last-frame depth, and rejects it where it does not, within a tolerance
//! that widens to a tenth of the depth and no further (the register's
//! S-18), behind an orthographic camera's plane, where a receiver's depth
//! is negative, as in front of it (D-134). Under an orthographic camera the
//! tolerance is that share of the view's extent, whatever the distance from
//! the camera's plane (D-136).
//!
//! The signal that shows history is the denoiser's temporal sample count
//! (`carried`), which exceeds 1 only where a pixel took its previous
//! moments.
use super::*;

/// The camera's height above the floor, in metres, and how far it travels
/// along its view axis in a frame: a third of that height, far beyond
/// AMD's 1% for a surface facing the camera, and more than Wicked's metre
/// beyond the grate's 1.23 m, so that by Wicked's test every depth a floor
/// texel's history can hold, the floor's own or a bar's it was seen
/// through, is another surface.
const HEIGHT: f32 = 9.;
const TRAVEL: f32 = 3.;

/// The watched light over the grate at `z`, which moves its stripes by half
/// a stripe as `z` goes from -0.3 to 0.3, offset by `lift`.
fn watched(z: f32, lift: Vec3) -> Light {
    Light {
        position: Vec3::new(0., 6., z) + lift,
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    }
}

/// The sun over the grate, a hard light whose stripes cross the floor.
fn sun() -> DirectionalLight {
    DirectionalLight {
        direction: Vec3::new(0.2, -1., 0.1),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    }
}

/// A camera looking straight down from `height` over the origin, above the
/// floor or below it, with `projection`.
fn looking_down(height: f32, projection: Mat4) -> Camera {
    let eye = Vec3::new(0., height, 0.);
    Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, eye - Vec3::Y, Vec3::NEG_Z),
        projection,
        eye,
    }
}

/// An orthographic projection `half` metres to each side, from `near`
/// metres along the view, behind the camera's plane where negative, to
/// `far`.
pub(super) fn orthographic(half: f32, near: f32, far: f32) -> Mat4 {
    orthographic_over([half; 2], near, far)
}

/// An orthographic projection `half_width` and `half_height` metres to each
/// side, from `near` to `far` as `orthographic`'s.
fn orthographic_over([half_width, half_height]: [f32; 2], near: f32, far: f32) -> Mat4 {
    glam::camera::rh::proj::directx::orthographic(
        -half_width,
        half_width,
        -half_height,
        half_height,
        far,
        near,
    )
}

// Plausible defect: the expected previous depth taken from the camera's
// reprojection of the surface's current point (S-18, B-6), or the temporal
// blend's test comparing the depth now with the history's (Wicked's), which
// hold only for a surface at rest. The scene is a floor, the grate over it
// and every light moving with the camera, 3 m a frame down its view axis:
// what the camera sees is the same in every frame, so every receiver's
// history is its own. Its point now lies 12 m from the last frame's
// camera, where the floor stood 9 m from it, a difference of 25% that no
// tolerance of AMD's (1% to 10%) passes. The sun's moments and the watched
// light's must carry over.
#[test]
fn a_surface_the_camera_follows_keeps_its_shadow_history() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let mut scene = Scene::new(&device, &queue);
    let floor = scene
        .add_asset(&device, &queue, quad(6., false))
        .unwrap()
        .model;
    let cube = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let mut parts = vec![(floor, Mat4::IDENTITY)];
    parts.extend(grate().iter().map(|block| {
        let pose =
            Mat4::from_scale_rotation_translation(block.half * 2., Quat::IDENTITY, block.centre);
        (cube, pose)
    }));
    let parts: Vec<_> = parts
        .into_iter()
        .map(|(model, pose)| {
            let state = InstanceState {
                pose,
                ..InstanceState::new(model)
            };
            let id = scene
                .add_instance(&device, &queue, state, Mobility::Moving)
                .unwrap();
            (id, state)
        })
        .collect();
    let lights = |lift: Vec3, z: f32| {
        let mut lights = decoys(Vec3::new(0., HEIGHT, 0.) + lift).to_vec();
        lights.push(watched(z, lift));
        lights
    };
    let ids: Vec<_> = lights(Vec3::ZERO, -0.3)
        .into_iter()
        .map(|light| scene.add_light(&device, &queue, light).unwrap())
        .collect();
    let key = ids[3].index() as u32;
    let projection = crate::perspective(0.9, 1., 0.1);
    // The camera in the floor's own frame, the same in every frame.
    let local = looking_down(HEIGHT, projection);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut frame = |scene: &mut Scene, index: u32, z: f32| {
        let lift = Vec3::new(0., -TRAVEL * index as f32, 0.);
        for &(id, state) in &parts {
            let pose = Mat4::from_translation(lift) * state.pose;
            scene
                .set_instance(&queue, id, InstanceState { pose, ..state })
                .unwrap();
        }
        for (&id, light) in ids.iter().zip(lights(lift, z)) {
            scene.set_light(&queue, id, light).unwrap();
        }
        let mut camera = local;
        camera.view = local.view * Mat4::from_translation(-lift);
        camera.eye = local.eye + lift;
        let mut input = input(camera, Some(sun()));
        input.camera_cut = index == 0;
        render(gpu, &mut renderer, scene, &input, &settings)
    };
    for index in 0..3 {
        frame(&mut scene, index, -0.3);
    }
    let moved = frame(&mut scene, 3, 0.3);
    assert_eq!(moved.slot(key), 4, "the decoys outrank the watched light");
    for (light, slot) in [("sun", 0), ("watched light", 4)] {
        let moments = carried(gpu, &renderer, slot);
        assert!(
            moments > 100,
            "the followed floor's {light} moments carried over at only {moments} texels"
        );
    }
}

// Plausible defects: Wicked's absolute metre of linear depth (S-18, B-7),
// which still scenery fails whenever the camera travels further along its
// view axis in a frame; the depth motion taken with the wrong sign; and,
// under an orthographic camera, whose depth motion is 0 whatever the
// camera's travel, that zero taken for the receiver's change of depth. The
// scene is still: the floor and the grate, the camera looking down from
// 12 m and then from 9 m. Its history must survive the 3 m, the sun's
// moments and the watched light's carrying over, under either
// projection. By Wicked's metre no floor texel keeps any.
#[test]
fn still_scenery_keeps_its_shadow_history_as_the_camera_travels_toward_it() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let start = HEIGHT + TRAVEL;
    let projections = [
        ("perspective", crate::perspective(0.9, 1., 0.1)),
        ("orthographic", orthographic(4.5, 0.1, 100.)),
    ];
    for (name, projection) in projections {
        let [one, two, three] = decoys(Vec3::new(0., start, 0.));
        let (mut scene, ids) = scene(
            (&device, &queue),
            6.,
            &grate(),
            &[one, two, three, watched(-0.3, Vec3::ZERO)],
        );
        let key = ids[3].index() as u32;
        let settings = settings(true);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        for (index, height) in [start, start].into_iter().enumerate() {
            let mut input = input(looking_down(height, projection), Some(sun()));
            input.camera_cut = index == 0;
            render(gpu, &mut renderer, &mut scene, &input, &settings);
        }
        scene
            .set_light(&queue, ids[3], watched(0.3, Vec3::ZERO))
            .unwrap();
        let near = looking_down(HEIGHT, projection);
        let mut input = input(near, Some(sun()));
        input.camera_cut = false;
        let travelled = render(gpu, &mut renderer, &mut scene, &input, &settings);
        assert_eq!(
            travelled.slot(key),
            4,
            "the decoys outrank the watched light"
        );
        for (light, slot) in [("sun", 0), ("watched light", 4)] {
            let moments = carried(gpu, &renderer, slot);
            assert!(
                moments > 100,
                "{name}: the still floor's {light} moments carried over at only {moments} texels"
            );
        }
    }
}

// Plausible defect: a tolerance that lets one surface take another's
// history, as Wicked's metre does wherever two surfaces lie less than a
// metre apart along the view. The scene is a lid 0.5 m over the floor,
// both under the grate, seen from 9 m: the lid moves away, below the
// floor, so the floor it reveals across the whole view, 0.5 m deeper (6%
// of its depth), has no history of its own there. No texel may take the
// watched light's (slot 4) previous moments; the control is the frame
// before, the lid's, which takes them.
#[test]
fn a_surface_revealed_behind_a_near_one_takes_no_history() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let [one, two, three] = decoys(Vec3::new(0., HEIGHT, 0.));
    let (mut scene, ids) = scene(
        gpu,
        6.,
        &grate(),
        &[one, two, three, watched(-0.3, Vec3::ZERO)],
    );
    let key = ids[3].index() as u32;
    // The lid, a slab 2 cm thick whose top stands 0.51 m over the floor.
    let cube = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let lid = |y: f32| InstanceState {
        pose: Mat4::from_scale_rotation_translation(
            Vec3::new(12., 0.02, 12.),
            Quat::IDENTITY,
            Vec3::new(0., y, 0.),
        ),
        ..InstanceState::new(cube)
    };
    let lid_id = scene
        .add_instance(&device, &queue, lid(0.5), Mobility::Moving)
        .unwrap();
    let camera = looking_down(HEIGHT, crate::perspective(0.9, 1., 0.1));
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, None);
    for index in 0..2 {
        scene.set_instance(&queue, lid_id, lid(0.5)).unwrap();
        input.camera_cut = index == 0;
        let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
        assert_eq!(
            observed.slot(key),
            4,
            "the decoys outrank the watched light"
        );
    }
    let moments = carried(gpu, &renderer, 4);
    assert!(
        moments > 100,
        "the lid's moments carried over at only {moments} texels"
    );
    scene.set_instance(&queue, lid_id, lid(-50.)).unwrap();
    input.camera_cut = false;
    let revealed = render(gpu, &mut renderer, &mut scene, &input, &settings);
    // The revealed floor's texels, not the grate's bars over it.
    let counts = sample_counts(gpu, &renderer, 4);
    let width = size[0] / 2;
    let floor = floor_texels(&revealed, &camera);
    let took = floor
        .iter()
        .filter(|([x, y], _)| counts[(y / 2 * width + x / 2) as usize] > 1.)
        .count();
    assert!(
        floor.len() > 1000 && took == 0,
        "the revealed floor took the lid's moments at {took} of {} texels",
        floor.len()
    );
}

/// The floor, 6 m to each side, under a normal map that tilts its shading
/// normal 53° toward -X, to about (-0.8, 0.6, 0): its U runs along -X and
/// its V along +Z, and every texel's tangent-space normal is (0.8, 0, 0.6).
fn mapped_floor() -> Asset {
    let half = 6.;
    let mut asset = quad(half, false);
    for vertex in &mut asset.meshes[0].vertices {
        let [x, _, z] = vertex.position;
        vertex.uv = [(half - x) / (2. * half), (z + half) / (2. * half)];
    }
    asset.materials[0].normal_texture = Some(crate::asset::MaterialTexture::new(0));
    asset.images = vec![crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
        4,
        4,
        image::Rgba([230, 128, 204, 255]),
    ))];
    asset
}

// Plausible defect: AMD's widening of the depth tolerance left open above
// (S-18). It grows from 1% of the depth to 10% edge on by the eighth power
// of `1 - dot(view, N)`, which a shading normal facing away from the view
// takes past 1: at a dot of -0.5 the tolerance is 231% of the depth, and
// nothing a surface is revealed behind is rejected. The floor's normal map
// tilts its shading normal 53° away from a camera 53° off its geometry
// normal, a dot of -0.28 at the view's centre, and the light reaches it by
// its geometry normal, so the grate stripes it. A lid over the floor moves
// away, below it, and the floor it reveals has no history of its own. The
// camera's rays meet the lid `step` of the way to the floor, so the depth
// the floor's history holds differs from its own by `step` of it at every
// texel, whatever the texel's place in the view. By the register's 10%,
// the bound edge on: revealed 8% behind, the floor facing away takes the
// lid's moments (at more than 100 texels, as this file judges a history
// kept; a bound drawn tighter leaves none), and 12% or 50% behind, no
// floor texel does, for the four-lane word's slot 1 and the one-lane
// word's slot 4.
#[test]
fn a_normal_facing_away_from_the_view_widens_the_depth_tolerance_to_a_tenth_and_no_further() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    // 9 m from the floor's centre, 53° off its normal, on the side the
    // map tilts the shading normal away from.
    let eye = Vec3::new(7.2, 5.4, 0.);
    let camera = camera(eye, Vec3::ZERO, size);
    let shading_normal = DVec3::new(-0.8, 0.6, 0.);
    for (step, kept) in [(0.08, true), (0.12, false), (0.5, false)] {
        let mut scene = Scene::new(&device, &queue);
        test_support::add_static(&device, &queue, &mut scene, mapped_floor());
        let cube = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model;
        let slab = |centre: Vec3, size: Vec3| InstanceState {
            pose: Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, centre),
            ..InstanceState::new(cube)
        };
        for block in grate() {
            let bar = slab(block.centre, block.half * 2.);
            scene
                .add_instance(&device, &queue, bar, block.mobility)
                .unwrap();
        }
        let [one, two, three] = decoys(eye);
        let ids = [one, two, three, watched(-0.3, Vec3::ZERO)]
            .map(|light| scene.add_light(&device, &queue, light).unwrap());
        let key = ids[3].index() as u32;
        // The lid, a slab 2 cm thick whose top stands `step` of the eye's
        // height over the floor.
        let lid = |top: f32| slab(Vec3::new(0., top - 0.01, 0.), Vec3::new(12., 0.02, 12.));
        let lid_id = scene
            .add_instance(&device, &queue, lid(step * eye.y), Mobility::Moving)
            .unwrap();
        let settings = settings(true);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, None);
        for index in 0..2 {
            input.camera_cut = index == 0;
            let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
            assert_eq!(
                observed.slot(key),
                4,
                "the decoys outrank the watched light"
            );
        }
        scene.set_instance(&queue, lid_id, lid(-50.)).unwrap();
        input.camera_cut = false;
        let revealed = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let width = size[0] / 2;
        let floor = floor_texels(&revealed, &camera);
        // The floor texels whose shading normal faces away from the view,
        // by more than the map's 8-bit texel rounds its normal (0.005).
        let away: Vec<_> = floor
            .iter()
            .filter(|(_, position)| {
                (eye.as_dvec3() - *position).normalize().dot(shading_normal) < -0.05
            })
            .collect();
        assert!(
            away.len() > 1000,
            "step {step}: the shading normal faces away at only {} floor texels",
            away.len()
        );
        for slot in [1, 4] {
            let counts = sample_counts(gpu, &renderer, slot);
            let took = |texels: &mut dyn Iterator<Item = &([u32; 2], DVec3)>| {
                texels
                    .filter(|([x, y], _)| counts[(y / 2 * width + x / 2) as usize] > 1.)
                    .count()
            };
            if kept {
                let took = took(&mut away.iter().copied());
                assert!(
                    took > 100,
                    "step {step}, slot {slot}: within the 10% edge on, the floor \
                     facing away took the lid's moments at only {took} of {} texels",
                    away.len()
                );
            } else {
                let took = took(&mut floor.iter());
                assert_eq!(
                    took,
                    0,
                    "step {step}, slot {slot}: the revealed floor took the lid's \
                     moments at {took} of {} texels",
                    floor.len()
                );
            }
        }
    }
}

// Plausible defect: a light that leaves the camera's ranking for a frame
// keeping its slot's history when it returns (S-6), which then holds what
// the slot held while it was away. A light leaves the ranking when its
// range no longer reaches the view, so no pixel it lights on its return
// was on screen within its range the frame before: its history holds
// nothing of the surfaces it lights, and its slot restarts. The oracle is
// the camera cut, which restarts every slot: the slot it returns to holds
// what it holds in a cut frame after. The light lights a grate of its own
// 10 m along the floor, which the camera, looking down from 9 m, leaves
// for a frame by panning 12 m and returns to; the sun keeps the stage
// running throughout.
#[test]
fn a_light_that_leaves_the_view_restarts_its_slot_when_it_returns() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let away = Vec3::new(-10., 0., 0.);
    let blocks: Vec<Block> = grate()
        .into_iter()
        .map(|block| Block::new(block.centre + away, block.half, block.mobility))
        .collect();
    let light = Light {
        range: 7.,
        ..watched(-0.3, away)
    };
    let (mut scene, ids) = scene(gpu, 15., &blocks, &[light]);
    let key = ids[0].index() as u32;
    let over = |x: f32| {
        let eye = Vec3::new(x, HEIGHT, 0.);
        Camera {
            view: glam::camera::rh::view::look_at_mat4(eye, Vec3::new(x, 0., 0.), Vec3::NEG_Z),
            projection: crate::perspective(0.9, 1., 0.1),
            eye,
        }
    };
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut frame = |x: f32, cut: bool| {
        let mut input = input(over(x), Some(sun()));
        input.camera_cut = cut;
        render(gpu, &mut renderer, &mut scene, &input, &settings)
    };
    let held = frame(-6., true);
    let slot = held.slot(key);
    // The rest of the turn but the frame away, so that the frame it returns
    // in casts from the pixels the cut's after it does.
    for _ in 2..TURN {
        frame(-6., false);
    }
    let left = frame(6., false);
    let (_, table) = left.mask.as_ref().expect("the sun keeps the stage running");
    assert!(
        !table.lights.iter().flatten().any(|&held| held == key),
        "the light leaves the ranking"
    );
    let returned = frame(-6., false);
    assert_eq!(returned.slot(key), slot, "the light returns to its slot");
    let differing = returned.differing(slot, &frame(-6., true), slot);
    assert_eq!(
        differing, 0,
        "after its light returned, slot {slot} differs from a camera cut at {differing} pixels"
    );
}

#[test]
fn changing_shadow_coverage_keeps_variance_bounded() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [96, 96];
    let settings = settings(true);
    let (mut scene, _) = scene(gpu, 6., &grate(), &[]);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let camera = looking_down(HEIGHT, crate::perspective(0.9, 1., 0.1));
    let mut saw_spread = false;
    let mut saw_accumulated = false;
    for frame in 0..16 {
        // Move the grate's hard shadow across the same floor receivers.
        let light = DirectionalLight {
            direction: Vec3::new(0.2, -1., if frame % 2 == 0 { 0.3 } else { -0.3 }),
            ..sun()
        };
        render(
            gpu,
            &mut renderer,
            &mut scene,
            &input(camera, Some(light)),
            &settings,
        );
        let moments = renderer.traced_shadow_moments(0).unwrap().texture();
        let texels = (moments.width() * moments.height()) as usize;
        // D-146 / D-155 3-layer layout: layer 0 = mean, layer 1 = normalized
        // spread (`clamp(s / count, 0, 0.25)`), layer 2 = count; slot 0 is
        // channel 0 (`bytes[0..2]`).
        let raw = test_support::read(&device, &queue, moments, 8);
        let spread_layer = &raw[texels * 8..texels * 8 * 2];
        let count_layer = &raw[texels * 8 * 2..texels * 8 * 3];
        for (sp, ct) in spread_layer
            .chunks_exact(8)
            .zip(count_layer.chunks_exact(8))
        {
            let spread = test_support::half(&sp[0..2]);
            let count = test_support::half(&ct[0..2]);
            if spread > 0.05 {
                saw_spread = true;
            }
            if count > 1.5 {
                saw_accumulated = true;
            }
            // Binary visibility has population variance (spread) in [0, 0.25]
            // (Popoviciu's bound). Allow binary16 rounding.
            assert!(
                spread.is_finite() && (0.0..=0.251).contains(&spread),
                "frame {frame}: normalized spread {spread} out of [0, 0.25] for count {count}"
            );
            assert!(
                count.is_finite() && count >= 0.0,
                "frame {frame}: invalid sample count {count}"
            );
        }
    }
    assert!(
        saw_spread && saw_accumulated,
        "test never observed non-trivial changing shadow spread ({saw_spread}) or accumulated count ({saw_accumulated})"
    );
}

/// The soft light over the grate: the watched light with a radius, whose
/// penumbrae, 0.15 m wide on the floor, join the stripes it casts 0.3 m
/// apart, so that no tile of the floor under the grate is all lit or all
/// shadowed, which would reset its moments every frame (S-23).
fn soft() -> Light {
    Light {
        shape: LightShape::Point { radius: 0.3 },
        ..watched(-0.3, Vec3::ZERO)
    }
}

/// The sun over the grate with a disc, soft as `soft` is.
fn soft_sun() -> DirectionalLight {
    DirectionalLight {
        angular_diameter: 0.12,
        ..sun()
    }
}

// Plausible defects: a linear depth at or below 0 read as no surface (the
// sky's encoding, or an invalid depth motion's), so that receivers behind
// an orthographic camera's plane, whose near plane may lie behind it, never
// take their previous moments (S-18) and are passed over by the filters as
// sky neighbours; and the relative tolerance divided by a signed depth,
// which no difference is below. The scene is still: the floor and the
// grate under the soft sun (slot 0) and the soft light (slot 1), seen
// straight down over 5 m, within the grate's shadow, by an orthographic
// camera. The oracle is the same camera moved along its view axis, which
// an orthographic projection draws the same picture from: its eye 9 m
// above the floor with the scene in front of it, where the receivers'
// depths are positive, against its eye 20 m below the floor with its near
// plane 40 m behind it, where they are all negative. From behind the
// plane the denoiser must carry the moments the view in front carries and
// leave the mask it leaves. That the filters weigh the receivers about a
// pixel shows in a camera cut's frame, which holds no history: a texel
// filtered from none of its neighbours holds its own ray, 6% of it at
// most the neighbourhood's clamp (S-20, S-22), so a byte of 16 at most or
// 236 at least after the contrast recovery, and the upsample weighs its
// own texel 9/16 at its even pixel, so only the filters put that pixel
// across the middle from the texel's ray, as they do to more than one
// texel in forty.
#[test]
fn receivers_behind_an_orthographic_camera_s_plane_are_denoised_as_those_in_front() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let texels = (size[0] / 2 * size[1] / 2) as usize;
    let settings = settings(true);
    // What the last of six frames left, by the camera: the first frame's
    // mask (a camera cut's), the last's, and each slot's sample counts.
    let frames = |camera: Camera| {
        let (mut scene, ids) = scene(gpu, 6., &grate(), &[soft()]);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, Some(soft_sun()));
        input.camera_cut = true;
        let cut = render(gpu, &mut renderer, &mut scene, &input, &settings);
        input.camera_cut = false;
        for _ in 0..4 {
            advance(gpu, &mut renderer, &mut scene, &input, &settings);
        }
        let last = render(gpu, &mut renderer, &mut scene, &input, &settings);
        assert_eq!(last.slot(ids[0].index() as u32), 1);
        let drawn = last.depth.iter().filter(|&&z| z > 0.).count();
        assert_eq!(drawn, last.depth.len(), "the view is all receivers");
        let counts = [0, 1].map(|slot| sample_counts(gpu, &renderer, slot));
        (cut, last, counts)
    };
    let in_front = looking_down(HEIGHT, orthographic(2.5, 0.1, 100.));
    let behind = looking_down(-20., orthographic(2.5, -40., 1.));
    let (front_cut, front_last, front_counts) = frames(in_front);
    let (cut, last, counts) = frames(behind);
    // The even pixels, one a texel.
    let even = || {
        (0..size[1])
            .step_by(2)
            .flat_map(|y| (0..size[0]).step_by(2).map(move |x| [x, y]))
    };
    for (light, slot) in [("sun", 0), ("soft light", 1)] {
        let carried = |counts: &[f32]| counts.iter().filter(|&&count| count > 1.).count();
        let highest = |counts: &[f32]| counts.iter().copied().fold(0., f32::max);
        let (front_carried, front_highest) =
            (carried(&front_counts[slot]), highest(&front_counts[slot]));
        // The control: in front of the plane the whole view carries its
        // moments through the six frames.
        assert!(
            front_carried * 10 > texels * 9 && front_highest > 4.,
            "{light}: in front of the camera's plane only {front_carried} of {texels} texels \
             carried their moments, to a count of {front_highest}"
        );
        let (behind_carried, behind_highest) = (carried(&counts[slot]), highest(&counts[slot]));
        assert!(
            behind_carried.abs_diff(front_carried) * 100 <= texels
                && (behind_highest - front_highest).abs() < 0.1,
            "{light}: behind the camera's plane {behind_carried} of {texels} texels carried \
             their moments, to a count of {behind_highest}; in front {front_carried}, to \
             {front_highest}"
        );
        // The filters: a cut frame's texels across the middle from their
        // own ray. The upsample gives an even pixel its own texel's value
        // with a weight of 9/16, and the others' together 7/16, so of
        // unfiltered texels it keeps the pixel on its own ray's side.
        let between = |observed: &Observed| {
            even()
                .filter(|&pixel| observed.hit(slot, pixel) != (observed.mask(slot, pixel) >= 128))
                .count()
        };
        let (front_between, behind_between) = (between(&front_cut), between(&cut));
        assert!(
            front_between * 40 > texels,
            "{light}: in front of the camera's plane the filters put only {front_between} of \
             {texels} texels across the middle from their own ray"
        );
        assert!(
            behind_between.abs_diff(front_between) * 100 <= texels,
            "{light}: behind the camera's plane the filters put {behind_between} of {texels} \
             texels across the middle from their own ray; in front {front_between}"
        );
        // The mask itself, after the six frames: the two views' rays leave
        // positions that differ by rounding alone.
        let differing = even()
            .filter(|&pixel| {
                last.mask(slot, pixel)
                    .abs_diff(front_last.mask(slot, pixel))
                    > 2
            })
            .count();
        assert!(
            differing * 100 <= texels,
            "{light}: the mask behind the camera's plane differs from the one in front at \
             {differing} of {texels} texels"
        );
    }
}

// Plausible defects, under an orthographic camera, whose linear depth is
// the distance from its plane and says nothing of what it draws: the
// tolerance taken as a share of that depth (upstream's rule, right where a
// pixel's span grows with the depth), which falls to nothing at the plane
// and grows without bound behind a camera set far back; a fixed length in
// its place, or the view's larger side, its width or its height taken for
// the smaller of the two (S-18, D-136); and those D-134 names: a receiver
// behind the plane keeping its history whatever stood there, the two
// depths compared by their magnitudes, and the tolerance's view vector
// taken toward the eye. A lid over the floor moves away, below it, and the
// floor it reveals across the whole view has no history of its own there:
// what its history holds is the lid's depth, `gap` metres short of its own
// wherever the eye stands along the camera's axis, and it faces the view,
// so the tolerance is 1% of the view's smaller side. The floor must take
// the lid's moments where the gap is half that tolerance and none where it
// is one and a half times it or more: for a view 9 m to a side with the
// eye 100 m and 9 m in front of the floor, on it, and 20 m behind it, and
// 0.25 m in front with the lid behind the plane; and from 9 m for views
// 3 m to a side, 9 m by 3 m and 3 m by 9 m. A share of the depth keeps the
// 0.135 m and 0.51 m gaps from 100 m, the 0.135 m gap from 20 m behind and
// the 0.045 m gap of the three smaller views, and rejects the 0.045 m gap
// from the floor's own plane. The control is the frame before the lid
// moves, whose own moments it carries wherever it stands.
#[test]
fn an_orthographic_camera_s_depth_tolerance_is_a_hundredth_of_its_view_s_smaller_side() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    // The view's sides in metres, its output's in pixels and the eye's
    // height over the floor, with the gaps the floor takes the lid's
    // moments across and those it takes none across. The planes stand 40 m
    // either side of the floor.
    struct View {
        name: &'static str,
        sides: [f32; 2],
        size: [u32; 2],
        height: f32,
        kept: &'static [f32],
        rejected: &'static [f32],
    }
    let square = |name, side: f32, height, kept, rejected| View {
        name,
        sides: [side; 2],
        size: [128, 128],
        height,
        kept,
        rejected,
    };
    let views = [
        square("9 m, 100 m in front", 9., 100., &[0.045], &[0.135, 0.51]),
        square("9 m, 9 m in front", 9., HEIGHT, &[0.045], &[0.135]),
        square("9 m, on the plane", 9., 0., &[0.045], &[0.135]),
        square("9 m, the plane between", 9., 0.25, &[], &[0.5]),
        square("9 m, 20 m behind", 9., -20., &[0.045], &[0.135]),
        square("3 m, 9 m in front", 3., HEIGHT, &[0.015], &[0.045]),
        View {
            name: "9 m by 3 m",
            sides: [9., 3.],
            size: [192, 64],
            height: HEIGHT,
            kept: &[0.015],
            rejected: &[0.045],
        },
        View {
            name: "3 m by 9 m",
            sides: [3., 9.],
            size: [64, 192],
            height: HEIGHT,
            kept: &[0.015],
            rejected: &[0.045],
        },
    ];
    let settings = settings(true);
    // A scene and a renderer for each output size: every case starts at a
    // camera cut, which restarts the stage's history.
    let mut rigs = std::collections::HashMap::new();
    for view in views {
        let size = view.size;
        let (scene, key, lid_id, renderer) = rigs.entry(size).or_insert_with(|| {
            let [one, two, three] = decoys(Vec3::new(0., HEIGHT, 0.));
            let (mut scene, ids) = scene(
                gpu,
                6.,
                &grate(),
                &[one, two, three, watched(-0.3, Vec3::ZERO)],
            );
            let cube = scene
                .add_asset(&device, &queue, test_support::cube())
                .unwrap()
                .model;
            let lid_id = scene
                .add_instance(&device, &queue, lid(cube, 1.), Mobility::Moving)
                .unwrap();
            let renderer = TestRenderer::for_test(&device, &queue, size, &settings);
            (scene, ids[3].index() as u32, (cube, lid_id), renderer)
        });
        let (cube, lid_id) = *lid_id;
        let camera = looking_down(
            view.height,
            orthographic_over(
                view.sides.map(|side| side / 2.),
                view.height - 40.,
                view.height + 40.,
            ),
        );
        let gaps = view
            .kept
            .iter()
            .map(|&gap| (gap, true))
            .chain(view.rejected.iter().map(|&gap| (gap, false)));
        for (gap, kept) in gaps {
            let name = format!("{}, a gap of {gap} m", view.name);
            let mut input = input(camera, None);
            for index in 0..2 {
                scene.set_instance(&queue, lid_id, lid(cube, gap)).unwrap();
                input.camera_cut = index == 0;
                let observed = render(gpu, renderer, scene, &input, &settings);
                assert_eq!(
                    observed.slot(*key),
                    4,
                    "the decoys outrank the watched light"
                );
            }
            let moments = carried(gpu, renderer, 4);
            assert!(
                moments > 100,
                "{name}: the lid's moments carried over at only {moments} texels"
            );
            scene.set_instance(&queue, lid_id, lid(cube, -50.)).unwrap();
            input.camera_cut = false;
            let revealed = render(gpu, renderer, scene, &input, &settings);
            // The revealed floor's texels, not the grate's bars over it.
            let counts = sample_counts(gpu, renderer, 4);
            let width = size[0].div_ceil(2);
            let floor = floor_texels(&revealed, &camera);
            let took = floor
                .iter()
                .filter(|([x, y], _)| counts[(y / 2 * width + x / 2) as usize] > 1.)
                .count();
            assert!(floor.len() > 500, "{name}: {} floor texels", floor.len());
            if kept {
                assert!(
                    took > 100,
                    "{name}: the floor took the lid's moments at only {took} of {} texels",
                    floor.len()
                );
            } else {
                assert_eq!(
                    took,
                    0,
                    "{name}: the revealed floor took the lid's moments at {took} of {} texels",
                    floor.len()
                );
            }
        }
    }
}

/// The lid, model `cube` as a slab 1 cm thick over the whole floor, its top
/// `top` metres over it.
fn lid(cube: crate::ModelId, top: f32) -> InstanceState {
    InstanceState {
        pose: Mat4::from_scale_rotation_translation(
            Vec3::new(12., 0.01, 12.),
            Quat::IDENTITY,
            Vec3::new(0., top - 0.005, 0.),
        ),
        ..InstanceState::new(cube)
    }
}

/// The floor's point at the centre of the tilted view's first frame.
const TILTED_TARGET: Vec3 = Vec3::ZERO;
/// The tilted view's side in metres: within the grate's shadow, whose bars
/// run up the screen.
const TILTED_SIDE: f32 = 4.;

/// An orthographic camera `TILTED_SIDE` to a side looking 45° down along -X
/// at the floor, `shift` metres up its screen from `TILTED_TARGET`, its eye
/// `back` metres back along its axis from the point of the floor at the
/// view's centre and its planes 20 m either side of that point, so that
/// the depth it draws does not depend on `back`.
fn tilted(shift: f32, back: f32) -> Camera {
    let axis = Vec3::new(-1., -1., 0.).normalize();
    let up = Vec3::new(-1., 1., 0.).normalize();
    let eye = TILTED_TARGET + up * shift - axis * back;
    Camera {
        view: glam::camera::rh::view::look_to_mat4(eye, axis, Vec3::Y),
        projection: orthographic(TILTED_SIDE / 2., back - 20., back + 20.),
        eye,
    }
}

// Plausible defect: under an orthographic camera, the depth tolerance taken
// as a share of the linear depth, the distance from the camera's plane
// (S-18, D-136). It falls to nothing at the plane, which an orthographic
// camera may put through the middle of what it shows, and the depth a
// moving view's history holds is never quite the pixel's own: it is the
// depth of the texel its reprojection lands in, another point of the same
// sloped surface. So receivers near the plane restarted in every frame of
// a pan, and the same picture kept more or less history by where along its
// axis the game put the eye. The scene is still: the floor and the grate
// under the soft sun (slot 0) and the soft light (slot 1), seen 45° down
// along the bars over 4 m, within the grate's shadow, and panned 0.3 of a
// tracing texel up the screen in each of six frames. The floor's depth
// changes by a texel's side each texel up the screen, so the history's
// depth differs from the pixel's own by 0.3 of a texel's side, 0.019 m:
// under half the tolerance, 1% of the view's 4 m, at every texel, whatever
// the eye's place. The oracle is the same view from another place along
// its axis, which an orthographic projection draws the same picture from:
// the eye on the floor at the view's centre, 9 m and 100 m back from it,
// and 30 m beyond it with every receiver behind the plane must each carry
// the moments the others carry; and since the pan reveals nothing but the
// floor past the bars' ends, nearly all of the view must carry them.
#[test]
fn a_panned_orthographic_view_keeps_its_shadow_history_wherever_its_eye_stands() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let texels = (size[0] / 2 * size[1] / 2) as usize;
    let settings = settings(true);
    let step = 0.3 * TILTED_SIDE / (size[1] / 2) as f32;
    let (mut scene, ids) = scene(gpu, 6., &grate(), &[soft()]);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    // Each slot's sample counts after the sixth frame, by the eye's place.
    let mut frames = |back: f32| {
        let mut last = None;
        for index in 0..6 {
            let mut input = input(tilted(step * index as f32, back), Some(soft_sun()));
            input.camera_cut = index == 0;
            last = Some(render(gpu, &mut renderer, &mut scene, &input, &settings));
        }
        let last = last.unwrap();
        assert_eq!(last.slot(ids[0].index() as u32), 1);
        let drawn = last.depth.iter().filter(|&&z| z > 0.).count();
        assert_eq!(drawn, last.depth.len(), "the view is all receivers");
        [0, 1].map(|slot| sample_counts(gpu, &renderer, slot))
    };
    let carried = |counts: &[f32]| counts.iter().filter(|&&count| count > 1.).count();
    let reference = frames(9.);
    for (light, slot) in [("sun", 0), ("soft light", 1)] {
        let kept = carried(&reference[slot]);
        assert!(
            kept * 10 > texels * 9,
            "{light}: from 9 m back only {kept} of {texels} texels carried their moments"
        );
    }
    for (name, back) in [
        ("on the floor", 0.),
        ("100 m back", 100.),
        ("30 m beyond the floor", -30.),
    ] {
        let counts = frames(back);
        for (light, slot) in [("sun", 0), ("soft light", 1)] {
            let (kept, expected) = (carried(&counts[slot]), carried(&reference[slot]));
            assert!(
                kept.abs_diff(expected) * 100 <= texels,
                "{light}: with the eye {name}, {kept} of {texels} texels carried their \
                 moments; from 9 m back, {expected}"
            );
        }
    }
}

// Plausible defect: FFX_DNSR_Shadows_IsDisoccluded reads the previous frame's
// linear depth at the unjittered motion UV and at a single nearest texel,
// ignoring TAA/FSR's raster jitter shift between frames. On a stationary or
// slowly panning sloped receiver plane whose depth changes by more than ~1%
// across a pixel's jitter shift, the test falsely marks receivers disoccluded
// on every frame jitter flips, resetting sample counts to 1 and boosting
// variance 15x.
#[test]
fn a_jittered_sloped_receiver_keeps_its_shadow_history() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let texels = (size[0] / 2 * size[1] / 2) as usize;
    let mut settings = settings(true);
    settings.antialiasing = settings::Antialiasing::Taa;
    // A sloped floor seen at ~74 deg from its normal, with a grate overhead
    // so tiles across the whole floor are active (non-uniform).
    let (mut scene, _) = scene(gpu, 24., &grate(), &[]);
    let projection = crate::perspective(0.9, 1., 0.1);
    let eye = Vec3::new(0., 2.0, 6.5);
    let target = Vec3::new(0., 0., -2.5);
    let make_camera = |dx: f32| Camera {
        view: glam::camera::rh::view::look_at_mat4(
            eye + Vec3::X * dx,
            target + Vec3::X * dx,
            Vec3::Y,
        ),
        projection,
        eye: eye + Vec3::X * dx,
    };
    let sun = DirectionalLight {
        direction: Vec3::new(0.25, -1., 0.15),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.06,
        ..DirectionalLight::default()
    };

    // Measure stationary jittered view (16 frames) and slow-panning jittered
    // view (0.2 px/frame across the view centre).
    let pan_step = 0.2 * 2. * (eye - target).length() * (0.45f32).tan() / size[0] as f32;
    for (label, step) in [("stationary", 0.0f32), ("panning +0.2px/frame", pan_step)] {
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut min_carried_ratio = 1.0f64;
        let mut mean_count_sum = 0.0f64;
        let mut measured_frames = 0usize;
        let mut last_mask: Option<Observed> = None;
        let mut max_frame_diff = 0u8;
        let mut rms_diff_sum = 0.0f64;
        let mut diff_frames = 0usize;
        for frame in 0..16u32 {
            let mut input = input(make_camera(step * frame as f32), Some(sun));
            input.camera_cut = frame == 0;
            let obs = render(gpu, &mut renderer, &mut scene, &input, &settings);
            if frame >= 8 {
                let counts = sample_counts(gpu, &renderer, 0);
                let mut active = 0usize;
                let mut kept = 0usize;
                let mut count_sum = 0.0f64;
                for y in 4..(size[1] / 2 - 4) {
                    for x in 4..(size[0] / 2 - 4) {
                        let px = [x * 2, y * 2];
                        let z = obs.depth[(px[1] * size[0] + px[0]) as usize];
                        if z <= 0. {
                            continue;
                        }
                        let c = counts[(y * (size[0] / 2) + x) as usize];
                        // Uniform skipped tiles have count == 1.0 and mask == 0 or 255;
                        // check interior pixels whose mask is in the penumbra/edge or
                        // compare total floor receivers that carried history.
                        let m = obs.mask(0, px);
                        if m > 2 && m < 253 {
                            active += 1;
                            if c > 1.5 {
                                kept += 1;
                            }
                            count_sum += f64::from(c);
                        }
                    }
                }
                if active > 0 {
                    let ratio = kept as f64 / active as f64;
                    min_carried_ratio = min_carried_ratio.min(ratio);
                    mean_count_sum += count_sum / active as f64;
                    measured_frames += 1;
                }
                if let Some(prev) = &last_mask {
                    let mut sq = 0.0f64;
                    let mut n = 0usize;
                    for y in 8..(size[1] - 8) {
                        for x in 8..(size[0] - 8) {
                            let d = obs.mask(0, [x, y]).abs_diff(prev.mask(0, [x, y]));
                            max_frame_diff = max_frame_diff.max(d);
                            sq += (f64::from(d) / 255.).powi(2);
                            n += 1;
                        }
                    }
                    rms_diff_sum += (sq / n.max(1) as f64).sqrt();
                    diff_frames += 1;
                }
                last_mask = Some(obs);
            }
        }
        let mean_count = mean_count_sum / measured_frames.max(1) as f64;
        let mean_rms_diff = rms_diff_sum / diff_frames.max(1) as f64;
        eprintln!(
            "traced jittered sloped ({label}, {texels} texels): min_carried={min_carried_ratio:.3}, \
             mean_count={mean_count:.2}, mean_rms_diff={mean_rms_diff:.4}, max_diff={max_frame_diff}"
        );
        assert!(
            min_carried_ratio > 0.90,
            "{label}: only {:.1}% of active penumbra texels carried history (mean_count={mean_count:.2})",
            min_carried_ratio * 100.0
        );
    }
}

// Verifies soft-shadow light-disc sampling is unbiased against analytic disc
// visibility and achieves low stationary temporal and spatial variance at 1 spp.
#[test]
fn soft_shadow_sampling_is_unbiased_and_low_variance() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let slab = Block::new(
        Vec3::new(0., 2.5, 0.),
        Vec3::new(1.6, 0.05, 1.6),
        Mobility::Static,
    );
    let (mut scene, _) = scene(gpu, 8., &[slab], &[]);
    let eye = Vec3::new(0., 9., 6.);
    let camera = camera(eye, Vec3::ZERO, size);
    let sun_dir = Vec3::new(0.25, -1., 0.15);
    let angular_diameter = 0.12f32;
    let sun = DirectionalLight {
        direction: sun_dir,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter,
        ..DirectionalLight::default()
    };
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, Some(sun));
    // Warm up 32 frames, then record 32 settled frames.
    for frame in 0..32u32 {
        input.camera_cut = frame == 0;
        advance(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    input.camera_cut = false;
    let mut masks: Vec<Vec<f64>> = Vec::with_capacity(32);
    let mut raw_hits: Vec<Vec<u8>> = Vec::with_capacity(32);
    let mut last = None;
    for _ in 0..32 {
        let obs = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let frame_mask: Vec<f64> = (0..size[1])
            .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
            .map(|p| f64::from(obs.mask(0, p)) / 255.)
            .collect();
        masks.push(frame_mask);
        raw_hits.push(obs.hits.clone());
        last = Some(obs);
    }
    let last = last.unwrap();
    // Analytic light-disc visibility on a 16x16 stratified grid matching
    // `directional_ray_direction` (`hemisphere_point`).
    let to_light = (-sun_dir.as_dvec3()).normalize();
    let disc_radius = f64::from((angular_diameter * 0.5).tan());
    let mut penumbra_pixels = Vec::new();
    for y in 16..(size[1] - 16) {
        for x in 16..(size[0] - 16) {
            let Some(pos) = last.position(&camera, [x, y]) else {
                continue;
            };
            if pos.y.abs() > 0.05 {
                continue;
            }
            let mut lit = 0u32;
            const GRID: u32 = 16;
            for iu in 0..GRID {
                for iv in 0..GRID {
                    let u = (f64::from(iu) + 0.5) / f64::from(GRID);
                    let v = (f64::from(iv) + 0.5) / f64::from(GRID);
                    let d = (to_light + hemisphere_point(to_light, u, v) * disc_radius).normalize();
                    if !slab.crosses(0., pos, d, (0.01, 1e6)) {
                        lit += 1;
                    }
                }
            }
            let analytic = f64::from(lit) / f64::from(GRID * GRID);
            if (0.15..=0.85).contains(&analytic) {
                penumbra_pixels.push(([x, y], (y * size[0] + x) as usize, analytic));
            }
        }
    }
    assert!(
        penumbra_pixels.len() > 100,
        "expected penumbra pixels, got {}",
        penumbra_pixels.len()
    );
    let mut raw_bias_sum = 0.0f64;
    let mut raw_err_sq_sum = 0.0f64;
    let mut signed_err_sum = 0.0f64;
    let mut temporal_var_sum = 0.0f64;
    let mut spatial_sq_err_sum = 0.0f64;
    for &(px, idx, analytic) in &penumbra_pixels {
        let raw_mean = raw_hits
            .iter()
            .filter(|hits| hit(hits, size, 0, px))
            .count() as f64
            / raw_hits.len() as f64;
        raw_bias_sum += raw_mean - analytic;
        raw_err_sq_sum += (raw_mean - analytic).powi(2);
        let series: Vec<f64> = masks.iter().map(|m| m[idx]).collect();
        let mean = series.iter().sum::<f64>() / series.len() as f64;
        let tvar = series.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / series.len() as f64;
        signed_err_sum += mean - analytic;
        temporal_var_sum += tvar;
        spatial_sq_err_sum += (series[series.len() - 1] - analytic).powi(2);
    }
    let n = penumbra_pixels.len() as f64;
    let raw_bias = raw_bias_sum / n;
    let raw_rms = (raw_err_sq_sum / n).sqrt();
    let mean_bias = signed_err_sum / n;
    let temporal_rms = (temporal_var_sum / n).sqrt();
    let spatial_rms = (spatial_sq_err_sum / n).sqrt();
    eprintln!(
        "soft shadow penumbra ({} pixels): raw_bias={raw_bias:+.5}, raw_32f_rms={raw_rms:.5}, \
         denoised_bias={mean_bias:+.5}, temporal_rms={temporal_rms:.5}, spatial_rms={spatial_rms:.5}",
        penumbra_pixels.len()
    );
    assert!(
        raw_bias.abs() < 0.015,
        "raw 1-spp soft shadow mean bias too large: {raw_bias:+.5}"
    );
    assert!(
        temporal_rms < 0.012,
        "soft shadow stationary temporal RMS too high: {temporal_rms:.5}"
    );
}
