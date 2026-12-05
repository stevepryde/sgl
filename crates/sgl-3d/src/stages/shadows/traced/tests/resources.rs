//! What the ray-traced shadow stage holds on the device from frame to
//! frame: a word of the slot table keeps its denoiser targets only while
//! its lights come and go within `denoise::IDLE_FRAMES` frames (D-146), the
//! stage its own only while it runs or has run within as many (#1019), and
//! frames that change nothing the stage binds make no bind group (AR-14).
use super::*;
use crate::shading::shadow_mask::SHADOW_MASK_EMPTY;
use crate::stages::shadows::traced::denoise::IDLE_FRAMES;

/// The texture views and buffers `instance`'s device holds
/// (`wgpu::Instance::generate_report`), once its work is done.
fn held(instance: &wgpu::Instance, device: &wgpu::Device) -> [usize; 2] {
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let report = instance.generate_report().unwrap();
    let hub = report.hub_report();
    [hub.texture_views.num_allocated, hub.buffers.num_allocated]
}

/// The textures, texture views, buffers and bind groups `instance`'s
/// device holds (`wgpu::Instance::generate_report`), once its work is
/// done. A view a cached group binds counts while the group keeps it.
fn held_with_groups(instance: &wgpu::Instance, device: &wgpu::Device) -> [usize; 4] {
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let report = instance.generate_report().unwrap();
    let hub = report.hub_report();
    [
        hub.textures.num_allocated,
        hub.texture_views.num_allocated,
        hub.buffers.num_allocated,
        hub.bind_groups.num_allocated,
    ]
}

/// A hard point light over the grate, which takes slot 4 behind the
/// decoys, where `casts_shadow`.
fn watched(casts_shadow: bool) -> Light {
    Light {
        position: Vec3::new(0., 6., -0.3),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow,
        ..Light::default()
    }
}

// Plausible defects: a word's targets kept until a resize after its last
// light left (the 50 MB a word at 1920×1080 the change removes), let go
// with the denoiser's groups still binding them, so the device holds them
// still, let go within the window, so a light that leaves the ranking for
// a frame reallocates them, or made again without the history restarting,
// so the returning light reads what the word held before. The oracles: the
// device's own count of the texture views and buffers it holds, which
// returns to what it held before the word first held a light; and for the
// returning light, the camera cut's frame after it, which holds no
// history, as in `a_slot_whose_light_changed_and_a_camera_cut_restart_its_history`.
#[test]
fn a_word_lets_go_of_its_targets_once_its_lights_have_been_gone_for_its_idle_frames() {
    let mut supported = false;
    let Some((instance, device, queue)) = test_support::counted_device_choosing(|adapter, _| {
        let features = crate::graphics_device::ray_tracing_features(adapter);
        supported = !features.is_empty();
        features
    }) else {
        return;
    };
    if !supported {
        eprintln!("unsupported: the adapter has no hardware ray queries");
        return;
    }
    let gpu = (&device, &queue);
    let size = [64, 64];
    let eye = Vec3::new(0., 9., 3.);
    let [one, two, three] = decoys(eye);
    let (mut scene, ids) = scene(gpu, 6., &grate(), &[one, two, three, watched(false)]);
    let light = ids[3];
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera(eye, Vec3::ZERO, size), None);
    // Frames since the camera cut, which is the first.
    let frames = std::cell::Cell::new(0usize);
    let frame = |renderer: &mut TestRenderer, scene: &mut Scene, input: &mut FrameInput| {
        input.camera_cut = frames.get() == 0;
        advance(gpu, renderer, scene, input, &settings);
        frames.set(frames.get() + 1);
        held(&instance, &device)
    };
    // The decoys alone, in the first word.
    frame(&mut renderer, &mut scene, &mut input);
    let alone = frame(&mut renderer, &mut scene, &mut input);
    let (_, table) = renderer.traced_shadows().expect("the stage runs");
    assert_eq!(table.lights[1], [SHADOW_MASK_EMPTY; 4]);
    // The watched light takes slot 4, the second word's first.
    scene.set_light(&queue, light, watched(true)).unwrap();
    frame(&mut renderer, &mut scene, &mut input);
    let holding = frame(&mut renderer, &mut scene, &mut input);
    let (_, table) = renderer.traced_shadows().unwrap();
    assert_eq!(table.lights[1][0], light.index() as u32);
    assert!(
        holding[0] > alone[0] && holding[1] > alone[1],
        "the second word's targets show in the device's count: {holding:?} against {alone:?}"
    );
    // It leaves: the word keeps its targets for its idle frames, then lets
    // go of them.
    scene.set_light(&queue, light, watched(false)).unwrap();
    for idle in 1..IDLE_FRAMES {
        let now = frame(&mut renderer, &mut scene, &mut input);
        assert_eq!(now, holding, "{idle} frames after the light left");
    }
    assert_eq!(
        frame(&mut renderer, &mut scene, &mut input),
        alone,
        "{IDLE_FRAMES} frames after the light left, the device holds what it held before the word held one"
    );
    // A frame whose turn casts from the pixels a restart's do, so that the
    // returning light's frame and the camera cut's compare exactly.
    while !frames.get().is_multiple_of(TURN) {
        frame(&mut renderer, &mut scene, &mut input);
    }
    scene.set_light(&queue, light, watched(true)).unwrap();
    input.camera_cut = false;
    let back = render(gpu, &mut renderer, &mut scene, &input, &settings);
    assert_eq!(back.slot(light.index() as u32), 4);
    assert_eq!(held(&instance, &device), holding);
    input.camera_cut = true;
    let cut = render(gpu, &mut renderer, &mut scene, &input, &settings);
    let differing = back.differing(4, &cut, 4);
    assert_eq!(
        differing, 0,
        "the returning light's slot differs from a camera cut's at {differing} pixels"
    );
}

// Plausible defects: the stage's own targets (the shadow mask, the depth
// pair, the tile masks, the normals, the denoised visibility and the
// denoiser's scratch, about 59 MB at 1920×1080) kept until a resize after
// it stops running (#1019); let go while a group still binds them, the
// stage's own or the opaque stage's that take the mask (the lighting
// pass's group 3, alone or with screen-space indirect light), so the device
// holds them still; let go within the idle frames, so a setting toggled for
// a moment reallocates them; or made again without restarting, so the
// stage reads what it held before. The oracles: the device's own count of
// what it holds, which returns to what the same renderer held before the
// stage ever ran; and a renderer that never ran it, whose first frame with
// the stage holds exactly the mask the re-enabled frame does.
#[test]
fn the_stage_lets_go_of_its_targets_once_it_has_not_run_for_its_idle_frames() {
    let mut supported = false;
    let Some((instance, device, queue)) = test_support::counted_device_choosing(|adapter, _| {
        let features = crate::graphics_device::ray_tracing_features(adapter);
        supported = !features.is_empty();
        features
    }) else {
        return;
    };
    if !supported {
        eprintln!("unsupported: the adapter has no hardware ray queries");
        return;
    }
    let gpu = (&device, &queue);
    let size = [64, 64];
    let eye = Vec3::new(0., 9., 3.);
    let (mut scene, _) = scene(gpu, 6., &grate(), &[watched(true)]);
    // Screen-space indirect light, whose groups bind the mask beside its
    // kept result while both run.
    let off = Settings {
        screen_space_indirect: settings::ScreenSpaceIndirect::Low,
        ..settings(false)
    };
    let on = Settings {
        ray_traced_shadows: true,
        ..off
    };
    let input = input(camera(eye, Vec3::ZERO, size), None);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &off);
    let mut frame = |renderer: &mut TestRenderer, settings: &Settings| {
        advance(gpu, renderer, &mut scene, &input, settings);
        held_with_groups(&instance, &device)
    };
    // Screen-space indirect light reads its kept result from its second
    // frame, each half of its pair from its third.
    for _ in 0..3 {
        frame(&mut renderer, &off);
    }
    let never = frame(&mut renderer, &off);
    assert!(renderer.traced_shadows().is_none());
    for _ in 0..3 {
        frame(&mut renderer, &on);
    }
    let holding = frame(&mut renderer, &on);
    assert!(renderer.traced_shadows().is_some(), "the stage runs");
    assert!(
        holding[1] > never[1] && holding[2] > never[2],
        "the stage's targets show in the device's count: {holding:?} against {never:?}"
    );
    // Turned off, it keeps its targets for its idle frames, then lets go of
    // them and of every group that binds them.
    let kept = frame(&mut renderer, &off);
    assert!(
        renderer.traced_shadows().is_none(),
        "the stage does not run"
    );
    assert!(
        kept[1] > never[1] && kept[2] > never[2],
        "the first frame without the stage keeps its targets: {kept:?} against {never:?}"
    );
    for idle in 2..IDLE_FRAMES {
        let now = frame(&mut renderer, &off);
        assert_eq!(now, kept, "{idle} frames after the stage last ran");
    }
    assert_eq!(
        frame(&mut renderer, &off),
        never,
        "{IDLE_FRAMES} frames after the stage last ran, the device holds what it held before it ran"
    );
    // Turned on again, it makes its targets again and restarts as a
    // renderer's first frame with it does.
    let back = render(gpu, &mut renderer, &mut scene, &input, &on);
    assert_eq!(
        held_with_groups(&instance, &device)[..3],
        holding[..3],
        "the stage holds its targets again"
    );
    let mut fresh = TestRenderer::for_test(&device, &queue, size, &on);
    let first = render(gpu, &mut fresh, &mut scene, &input, &on);
    let (back, first) = (back.mask.unwrap(), first.mask.unwrap());
    assert_eq!(back.1.lights, first.1.lights, "the slot table");
    assert!(
        back.0 == first.0,
        "the re-enabled frame's mask differs from a fresh renderer's first frame's at {} bytes",
        back.0.iter().zip(&first.0).filter(|(a, b)| a != b).count()
    );
}

// Plausible defects: a group that binds one half of a pair cached in a
// single slot, so that it is made again every frame as the pair alternates
// (the trace's, which bound the half its depth went to, did), or a group
// made again for something that changes every frame without changing what
// it binds (the seed, the turn, the slot table's contents). The scene
// fills the slot table's first word (the sun in slot 0 and the decoys) and
// the second's first slot alone, so both shapes of the denoiser's chains
// run. The oracle is wgpu's identity of each group the stage keeps: once
// both halves of every pair have been written, every frame keeps the same.
#[test]
fn steady_frames_make_no_bind_groups() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [64, 64];
    let eye = Vec3::new(0., 9., 3.);
    let [one, two, three] = decoys(eye);
    let (mut scene, _) = scene(gpu, 6., &grate(), &[one, two, three, watched(true)]);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let sun = DirectionalLight {
        direction: Vec3::new(0.2, -1., 0.1),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let mut input = input(camera(eye, Vec3::ZERO, size), Some(sun));
    // In the stage's fixed order: its trace's, upsample's and chains'.
    let groups = |renderer: &TestRenderer| renderer.view.traced_shadows.cached_groups();
    for frame in 0..TURN {
        input.camera_cut = frame == 0;
        advance(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    let (_, table) = renderer.traced_shadows().expect("the stage runs");
    assert_eq!(table.lights[0][0], SHADOW_MASK_DIRECTIONAL);
    assert_ne!(table.lights[1][0], SHADOW_MASK_EMPTY);
    let kept = groups(&renderer);
    // The trace's, the upsample's two and, for each of the two words' two
    // halves, its classification's and three filter passes'.
    assert_eq!(kept.len(), 1 + 2 + 2 * 2 * 4, "the groups the stage keeps");
    for frame in TURN..2 * TURN {
        advance(gpu, &mut renderer, &mut scene, &input, &settings);
        assert!(
            groups(&renderer) == kept,
            "frame {frame} made a bind group the frames before it did not"
        );
    }
}
