//! Several dynamic GI volumes, a scene's cascades, in real frames: each
//! keeps its own probes whatever the others do, through a scroll of another
//! and through cascades added and removed; together they trace within the
//! one budget of rays, of which each has a part no other takes; a closed
//! room's light settles at its closed form in every cascade and where they
//! hand over; and two renderers hold the same cascades.
use super::buffers::BUDGET_PROBES;
use super::tests::{
    EYE, LARGE, MOST_RAYS, PERIOD, Receiver, SETTLED, SIZE, STARTING_LEAST, add_cube, add_static,
    along, hold_the_same_probes, input, inward, irradiance_seen, large_scene, render, settings,
    two_lights, uniform_environment,
};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{DynamicGiQuality, Settings};
use crate::{DynamicGiVolume, FrameInput, Scene, test_support};
use glam::{Mat4, Vec3};

/// `probes` probes an axis, `spacing` apart, about `centre`.
fn about(centre: Vec3, spacing: f32, probes: u32) -> DynamicGiVolume {
    DynamicGiVolume {
        origin: centre - Vec3::splat((probes - 1) as f32 * spacing * 0.5),
        spacing: Vec3::splat(spacing),
        probes: [probes; 3],
    }
}

/// An open scene under a sky of uniform radiance holding `volumes`, seen
/// from within them.
fn open_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    volumes: &[DynamicGiVolume],
) -> (Scene, FrameInput) {
    let mut scene = Scene::new(device, queue);
    let environment = uniform_environment(device, queue, &mut scene, [0.5; 3]);
    scene.set_dynamic_gi_volumes(device, volumes).unwrap();
    let mut input = input(Vec3::new(0.3, 0.2, 0.9));
    input.environment = crate::FrameEnvironment::Map(environment);
    (scene, input)
}

/// The rays each probe of `cascade` traced beside its fixed rays in the
/// last frame, by its stored index.
fn rays(gpu: (&wgpu::Device, &wgpu::Queue), renderer: &TestRenderer, cascade: usize) -> Vec<u32> {
    renderer
        .test_dynamic_gi()
        .test_probe_rays(gpu.0, gpu.1, cascade)
}

/// The probes of `cascade` that started afresh in the last frame, by their
/// stored index: a probe that starts traces at least an eighth of the most
/// rays, and one whose light has settled the fewest.
fn started(
    gpu: (&wgpu::Device, &wgpu::Queue),
    renderer: &TestRenderer,
    cascade: usize,
) -> Vec<usize> {
    let rays = rays(gpu, renderer, cascade);
    assert!(
        rays.iter()
            .all(|&rays| rays >= STARTING_LEAST || rays <= SETTLED),
        "cascade {cascade}: {rays:?}"
    );
    (0..rays.len())
        .filter(|&probe| rays[probe] >= STARTING_LEAST)
        .collect()
}

/// Every ray, fixed rays included, `cascade` traced in the last frame.
fn traced(gpu: (&wgpu::Device, &wgpu::Queue), renderer: &TestRenderer, cascade: usize) -> u32 {
    renderer
        .test_dynamic_gi()
        .test_traced_rays(gpu.0, gpu.1, cascade)
}

// Four cascades whose light has settled, in two scenes. One scrolls its
// finest volume a spacing along x and the other along z. In each, only the
// plane of the finest volume that entered starts afresh, 25 probes, stored
// where the plane that left was; and the three coarser volumes hold the
// same words in both scenes, in that frame and those after it, so nothing
// of a volume's scroll reaches another's probes. (Nothing reflects here, so
// no probe's light follows where another volume lies.)
#[test]
fn scrolling_one_cascade_leaves_the_others_word_for_word() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let volumes: Vec<DynamicGiVolume> = [1., 2., 4., 8.]
        .map(|spacing| about(Vec3::ZERO, spacing, 5))
        .to_vec();
    let settings = settings(DynamicGiQuality::High);
    // Each scene's scroll, in spacings, and the stored coordinate its plane
    // enters at: the one the plane that left had.
    let scrolls = [(Vec3::X, 0), (Vec3::Z, 2)];
    let mut scenes = scrolls.map(|_| {
        let (scene, input) = open_scene(&device, &queue, &volumes);
        let renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        (scene, input, renderer)
    });
    for (scene, input, renderer) in &mut scenes {
        render(&device, &queue, renderer, scene, input, &settings, 120);
    }
    let state = |renderer: &TestRenderer, cascade| {
        renderer
            .test_dynamic_gi()
            .test_state(&device, &queue, cascade)
    };
    for frame in 0..4 {
        for ((scene, input, renderer), (along, axis)) in scenes.iter_mut().zip(scrolls) {
            if frame == 0 {
                let mut scrolled = volumes.clone();
                scrolled[0].origin += along * volumes[0].spacing;
                scene.set_dynamic_gi_volumes(&device, &scrolled).unwrap();
            }
            render(&device, &queue, renderer, scene, input, &settings, 1);
            if frame > 0 {
                continue;
            }
            // Stored index x + 5 (y + 5 z).
            let plane: Vec<usize> = (0..125)
                .filter(|index| index / 5usize.pow(axis) % 5 == 0)
                .collect();
            assert_eq!(started(gpu, renderer, 0), plane, "the plane that entered");
            for cascade in 1..4 {
                assert_eq!(
                    started(gpu, renderer, cascade),
                    [0usize; 0],
                    "cascade {cascade}"
                );
            }
        }
        let [(_, _, first), (_, _, second)] = &scenes;
        for cascade in 1..4 {
            let (first, second) = (state(first, cascade), state(second, cascade));
            assert!(!first.is_empty());
            for ((name, first), (_, second)) in first.iter().zip(&second) {
                let differ = first.iter().zip(second).filter(|(a, b)| a != b).count();
                assert_eq!(
                    (differ, first.len()),
                    (0, second.len()),
                    "frame {frame}: words of cascade {cascade}'s {name} differ"
                );
            }
        }
    }
}

/// Each texel of `cascade`'s layer of the probe texture, as the last frame
/// left it.
fn layer(gpu: (&wgpu::Device, &wgpu::Queue), renderer: &TestRenderer, cascade: usize) -> Vec<f32> {
    let state = renderer.test_dynamic_gi().test_state(gpu.0, gpu.1, cascade);
    let (name, words) = &state[0];
    assert_eq!(*name, "probe texture");
    bytemuck::cast_slice::<u32, u8>(words)
        .chunks_exact(2)
        .map(test_support::half)
        .collect()
}

// A scene's volumes each keep their probes while volumes about them come
// and go: a volume added between two, the finest removed, and one added
// under the two that remain. In the frame after each change no probe of a
// volume that stayed starts afresh, its layer of the probe texture holds
// the light it held, though it may be another layer, and a receiver only
// the coarsest volume reaches is lit as before; the volume added starts.
#[test]
fn adding_or_removing_a_cascade_keeps_the_others_probes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let [fine, middle, coarse] = [1., 2., 4.].map(|spacing| about(Vec3::ZERO, spacing, 8));
    let finer = about(Vec3::ZERO, 0.5, 8);
    let (mut scene, input) = open_scene(&device, &queue, &[fine, coarse]);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    // Only the coarsest volume reaches it.
    let far = [(Vec3::new(-12.1, 0.2, -12.3), Vec3::Y)];
    // Each stack, the place each of its volumes had in the stack before, and
    // the volume that is new.
    let stacks: [(&[DynamicGiVolume], &[Option<usize>]); 4] = [
        (&[fine, coarse], &[None, None]),
        (&[fine, middle, coarse], &[Some(0), None, Some(1)]),
        (&[middle, coarse], &[Some(1), Some(2)]),
        (&[finer, middle, coarse], &[None, Some(0), Some(1)]),
    ];
    let mut held: Vec<Vec<f32>> = Vec::new();
    for (volumes, kept) in stacks {
        scene.set_dynamic_gi_volumes(&device, volumes).unwrap();
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        for (cascade, kept) in kept.iter().enumerate() {
            let started = started(gpu, &renderer, cascade).len();
            let Some(kept) = *kept else {
                assert!(started > 0, "{volumes:?}: cascade {cascade} is new");
                continue;
            };
            assert_eq!(started, 0, "{volumes:?}: cascade {cascade} stayed");
            let (before, after) = (&held[kept], layer(gpu, &renderer, cascade));
            let lit = before.iter().filter(|&&texel| texel > 0.4).count();
            let moved = before
                .iter()
                .zip(&after)
                .filter(|(before, after)| (**before - **after).abs() > 0.01)
                .count();
            assert!(
                lit > before.len() / 8 && moved == 0 && before.len() == after.len(),
                "{volumes:?}: {moved} texels of cascade {cascade}'s layer of {} moved, {lit} lit",
                before.len()
            );
        }
        if held.is_empty() {
            // Every probe starts and its light settles.
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                40,
            );
        } else {
            let seen = irradiance_seen(&device, &queue, &renderer, &along(&far), Receiver::Moving);
            assert!(
                seen[0][3] == 1. && (seen[0][1] - 0.5).abs() < 0.01,
                "{volumes:?}: {seen:?}"
            );
        }
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            120,
        );
        held = (0..volumes.len())
            .map(|cascade| layer(gpu, &renderer, cascade))
            .collect();
    }
}

/// The frame's budget of rays at High, which a scene's volumes share.
const BUDGET: u32 = BUDGET_PROBES * MOST_RAYS;

// Three volumes of 1000 probes start together, asking for many times the
// frame's budget. Over the frames that start them, the three together never
// trace more than the one budget a single volume has, each frame that all
// three are starting uses at least half of it, and each volume traces in
// every one of those frames.
#[test]
fn the_stacks_rays_never_pass_the_budget() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let volumes = [2., 4., 8.].map(|spacing| about(Vec3::ZERO, spacing, 10));
    let (mut scene, input) = open_scene(&device, &queue, &volumes);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut contested = 0;
    for frame in 0..24 {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        let traced = [0, 1, 2].map(|cascade| traced(gpu, &renderer, cascade));
        let all: u32 = traced.iter().sum();
        assert!(all <= BUDGET, "frame {frame}: {traced:?} pass {BUDGET}");
        let starting = [0, 1, 2].map(|cascade| !started(gpu, &renderer, cascade).is_empty());
        if starting == [true; 3] {
            contested += 1;
            assert!(
                all >= BUDGET / 2 && traced.iter().all(|&traced| traced > 0),
                "frame {frame}: {traced:?} of {BUDGET}"
            );
        }
    }
    assert!(contested >= 2, "{contested} frames started all three");
}

/// Renders `PERIOD` frames after `starting`'s probes were all made to start
/// afresh, and returns the rays each of the two volumes traced in each
/// frame that left probes still to start, at least one; requires that every
/// probe of `settled` takes a turn among the frames, and that the two never
/// trace more than the budget.
fn starts_beside(
    gpu: (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    (scene, input, settings): (&mut Scene, &FrameInput, &Settings),
    (starting, settled): (usize, usize),
) -> Vec<[u32; 2]> {
    let mut turns = vec![0; rays(gpu, renderer, settled).len()];
    let frames: Vec<(usize, [u32; 2])> = (0..PERIOD)
        .map(|frame| {
            render(gpu.0, gpu.1, renderer, scene, input, settings, 1);
            for (turns, rays) in turns.iter_mut().zip(rays(gpu, renderer, settled)) {
                *turns += u32::from(rays > 0);
            }
            let traced = [0, 1].map(|cascade| traced(gpu, renderer, cascade));
            assert!(traced[0] + traced[1] <= BUDGET, "frame {frame}: {traced:?}");
            (started(gpu, renderer, starting).len(), traced)
        })
        .collect();
    let waiting = turns.iter().filter(|&&turns| turns == 0).count();
    assert_eq!(
        waiting, 0,
        "{waiting} probes of cascade {settled} took no turn in {PERIOD} frames: {frames:?}"
    );
    // A frame after which probes still start held fewer than asked for it.
    let contested: Vec<[u32; 2]> = frames
        .windows(2)
        .filter(|pair| pair[1].0 > 0)
        .map(|pair| pair[0].1)
        .collect();
    assert!(!contested.is_empty(), "{frames:?}");
    contested
}

// Two 1,000-probe volumes that cannot start in a single frame. Every probe of the
// finer starts afresh, asking for several frames' budgets: each probe of
// the coarser still takes its turn within the eight frames a settled probe
// waits at most, and the finer traces more than its own half of the
// budget, taking what the coarser leaves of its half. Then every probe of
// the coarser starts afresh: it never traces more than its half, and each
// probe of the finer still takes its turn.
#[test]
fn no_cascade_starves_while_a_finer_one_starts() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let [fine, coarse] = [1., 4.].map(|spacing| about(Vec3::ZERO, spacing, 10));
    let (mut scene, input) = open_scene(&device, &queue, &[fine, coarse]);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let settle = |renderer: &mut TestRenderer, scene: &mut Scene| {
        render(&device, &queue, renderer, scene, &input, &settings, 160);
        for cascade in [0, 1] {
            assert_eq!(
                started(gpu, renderer, cascade),
                [0usize; 0],
                "cascade {cascade}"
            );
        }
    };
    settle(&mut renderer, &mut scene);
    // A whole lattice along x: every probe of the volume enters.
    let away = |volume: DynamicGiVolume| DynamicGiVolume {
        origin: volume.origin + Vec3::X * volume.spacing * volume.probes[0] as f32,
        ..volume
    };
    scene
        .set_dynamic_gi_volumes(&device, &[away(fine), coarse])
        .unwrap();
    let frames = starts_beside(gpu, &mut renderer, (&mut scene, &input, &settings), (0, 1));
    assert!(
        frames.iter().all(|traced| traced[0] > BUDGET / 2),
        "{frames:?} of {BUDGET}"
    );
    settle(&mut renderer, &mut scene);
    scene
        .set_dynamic_gi_volumes(&device, &[away(fine), away(coarse)])
        .unwrap();
    let frames = starts_beside(gpu, &mut renderer, (&mut scene, &input, &settings), (1, 0));
    assert!(
        frames
            .iter()
            .all(|traced| traced[1] <= BUDGET / 2 && traced[1] >= BUDGET / 4),
        "{frames:?} of {BUDGET}"
    );
}

// A closed room whose walls, seen from within, emit E and reflect half the
// light that reaches them, with three volumes inside it, the coarsest's
// outer probes beyond its walls, and two slabs of the walls' material
// where the finest volume hands over to the second and the second to the
// third, so the probes' hits on them take two and three volumes' light.
// The light within is the same from every direction, L, and each surface
// gives back its emission and half of what the probes give it, damped by
// 0.95: L = E + 0.95 L / 2, so every probe in the room settles at
// E / (1 - 0.95 / 2), and a receiver takes that from each volume and where
// one hands over to the next. One volume settles a few hundredths under
// it, its hits weighing the probes behind the surfaces a little, and so do
// the three: a hit that took two volumes' light whole where they hand
// over, or lost the share one left the other, would settle elsewhere, each
// bounce's error growing by the series.
#[test]
fn a_closed_furnace_holds_its_closed_form_across_cascades() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let emission = 0.2;
    let closed_form = emission / (1. - 0.95 * 0.5);
    // In the room's air, which no surface's cell holds, so a moving receiver
    // alone takes it: in the finest volume's core, where it hands over to
    // the second, in the second's core, where that hands over to the third,
    // and in the third alone. And on the walls, as a static receiver.
    let air = [
        (Vec3::new(0.3, -0.4, 0.2), Vec3::Y),
        (Vec3::new(1.2, 0.3, -0.6), Vec3::X),
        (Vec3::new(-1.1, 1.2, 0.4), Vec3::NEG_Z),
        (Vec3::new(2.2, -0.3, 1.4), Vec3::NEG_X),
        (Vec3::new(0.4, 2.9, -1.3), Vec3::Z),
        (Vec3::new(-3.1, 0.6, 2.2), Vec3::Y),
        (Vec3::new(4.6, 1.3, -2.4), Vec3::NEG_X),
    ];
    let walls = [
        (Vec3::new(-0.7, -5.99, 3.1), Vec3::Y),
        (Vec3::new(5.99, 2.3, 0.8), Vec3::NEG_X),
        (Vec3::new(1.9, -2.6, -5.99), Vec3::Z),
        // On the slabs' faces, toward the room's centre and away.
        (Vec3::new(0.89, 0.3, -0.4), Vec3::NEG_X),
        (Vec3::new(1.31, -0.5, 0.2), Vec3::X),
        (Vec3::new(0.4, -1.99, -0.3), Vec3::Y),
        (Vec3::new(-0.6, -2.41, 0.5), Vec3::NEG_Y),
    ];
    // Probes out to ±2 and ±4, and at ±1.4, ±4.2 and ±7.
    let volumes = [
        about(Vec3::ZERO, 1., 5),
        about(Vec3::ZERO, 2., 5),
        about(Vec3::ZERO, 2.8, 6),
    ];
    // The light each receiver takes once `volumes`' light has settled in the
    // room.
    let settled = |volumes: &[DynamicGiVolume]| {
        let mut scene = Scene::new(&device, &queue);
        let mut room = inward(test_support::cube());
        room.materials[0].base = [0.5, 0.5, 0.5, 1.];
        room.materials[0].metallic = 0.;
        room.materials[0].roughness = 1.;
        room.materials[0].emissive = [emission; 3];
        // Walls at ±6.
        add_static(
            &device,
            &queue,
            &mut scene,
            room,
            Mat4::from_scale(Vec3::splat(12.)),
        );
        // Across the finest volume's fade along x, and the second's along y.
        for (centre, size) in [
            (Vec3::new(1.1, 0., 0.), Vec3::new(0.4, 2.4, 2.4)),
            (Vec3::new(0., -2.2, 0.), Vec3::new(2.4, 0.4, 2.4)),
        ] {
            add_cube(
                &device,
                &queue,
                &mut scene,
                Mat4::from_translation(centre) * Mat4::from_scale(size),
                crate::Mobility::Static,
                |material| {
                    material.base = [0.5, 0.5, 0.5, 1.];
                    material.metallic = 0.;
                    material.roughness = 1.;
                    material.emissive = [emission; 3];
                },
            );
        }
        scene.set_dynamic_gi_volumes(&device, volumes).unwrap();
        let input = input(Vec3::new(0., 0., 1.));
        let settings = settings(DynamicGiQuality::High);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        // Each bounce takes a turn of every probe, at most 8 frames apart.
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            600,
        );
        let mut lights = Vec::new();
        for (places, receiver) in [(&air[..], Receiver::Moving), (&walls, Receiver::Static)] {
            let seen = irradiance_seen(&device, &queue, &renderer, &along(places), receiver);
            for (place, seen) in places.iter().zip(seen) {
                assert!(
                    seen[3] >= 1. - 1e-6 && (seen[1] / closed_form - 1.).abs() <= 0.04,
                    "{} volumes: {place:?} took {seen:?}, not {closed_form}",
                    volumes.len()
                );
                lights.push(seen[1]);
            }
        }
        lights
    };
    let (stack, alone) = (settled(&volumes), settled(&volumes[2..]));
    for (stack, alone) in stack.iter().zip(&alone) {
        assert!(
            (stack / alone - 1.).abs() <= 2e-3,
            "three volumes hold {stack:?} where the coarsest alone holds {alone:?}"
        );
    }
}

/// `two_lights`' scene with a finer volume within its own.
fn lit_cascades(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, FrameInput) {
    let (mut scene, input) = two_lights(device, queue);
    let coarse = scene.dynamic_gi_volumes().next().unwrap();
    // Keep startup contested even with the shared first-frame allocation.
    let fine = about(Vec3::ZERO, 1., 8);
    scene
        .set_dynamic_gi_volumes(device, &[fine, coarse])
        .unwrap();
    (scene, input)
}

/// `large_scene` with a finer volume of 320 probes about its camera.
fn large_cascades(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, FrameInput) {
    let (mut scene, input) = large_scene(device, queue);
    let fine = DynamicGiVolume {
        origin: EYE - Vec3::new(3.5, 2., 7.),
        spacing: Vec3::ONE,
        probes: [8, 5, 8],
    };
    scene
        .set_dynamic_gi_volumes(device, &[fine, LARGE])
        .unwrap();
    (scene, input)
}

/// `hold_the_same_probes` over two cascades lit by a sun and a point light,
/// whose hits take both cascades' light, and over two larger ones. Both ask
/// for more than the frame's budget, so each cascade's starting probes'
/// room and what the coarser leaves the finer are contested.
fn two_renderers_hold_the_same(gpu: (&wgpu::Device, &wgpu::Queue), settings: &Settings) {
    for make in [lit_cascades, large_cascades] {
        let rays = hold_the_same_probes(gpu, make, settings, 6);
        let started = rays.iter().filter(|&&rays| rays > 0).count();
        assert!(started > 0 && started < rays.len(), "{started} started");
    }
}

// Two renderers given the same scene of two cascades, settings and frames
// hold the same probes in each cascade, word for word (D-85): the cascades
// are allocated, traced and blended in one order, and what one leaves
// another of the budget is the same in both.
#[test]
fn two_renderers_hold_the_same_cascades() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let settings = settings(DynamicGiQuality::Low);
    two_renderers_hold_the_same((&device, &queue), &settings);
}

// As `two_renderers_hold_the_same_cascades`, with the probes' rays traced in
// hardware.
#[test]
fn two_renderers_hold_the_same_cascades_tracing_in_hardware() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let settings = Settings {
        hardware_ray_tracing: true,
        ..settings(DynamicGiQuality::Low)
    };
    two_renderers_hold_the_same((&device, &queue), &settings);
}
