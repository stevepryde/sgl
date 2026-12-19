use crate::renderer::test_frame::TestRenderer;
use crate::settings::{Antialiasing, FsrQuality, Settings};
use crate::*;
use glam::camera;

const SIZE: [u32; 2] = [96, 54];

/// A static cube under an environment of constant radiance .25, which lights
/// frames that name it.
fn scene(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, EnvironmentId) {
    let mut scene = Scene::new(device, queue);
    test_support::add_static(device, queue, &mut scene, test_support::cube());
    let environment = scene
        .add_environment(
            device,
            queue,
            &test_support::environment([40, 60, 90, 255], &[0, 0x34]),
        )
        .unwrap();
    (scene, environment)
}

// Defects: choosing FSR on a device that cannot run it shrinks the targets
// or records invalid GPU work instead of falling back to TAA; with a running
// context, a quality mode renders at the wrong size, the upscaled output is
// not the scene size, or a frame records invalid work at a quality. The
// expected render sizes come from the per-dimension ratios in AMD's
// documentation ("Scaling modes": 1.5, 1.7, 2 and 3, rounded down), the
// extents from the textures and the validity from wgpu's validation. One
// test a device, since each context a quality change makes compiles FSR3's
// programs.
#[test]
fn fsr_chosen_without_its_features_falls_back_to_taa() {
    renders_each_quality_or_falls_back_to_taa(test_support::device);
}

// The SDK's resource set, on a native adapter.
#[test]
fn fsr_renders_each_quality_on_the_sdks_resource_set() {
    renders_each_quality_or_falls_back_to_taa(test_support::fsr_device);
}

// The port's core resource set, as a browser's device has.
#[test]
fn fsr_renders_each_quality_on_the_core_resource_set() {
    renders_each_quality_or_falls_back_to_taa(test_support::fsr_core_device);
}

fn renders_each_quality_or_falls_back_to_taa(request: fn() -> Option<(wgpu::Device, wgpu::Queue)>) {
    let Some((device, queue)) = request() else {
        return;
    };
    let (mut scene, environment) = scene(&device, &queue);
    let mut settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &settings,
    )
    .unwrap();
    let fsr = crate::stages::antialiasing::fsr::supported(device.features());
    for (quality, render) in [
        (FsrQuality::NativeAa, SIZE),
        (FsrQuality::Quality, [64, 36]),
        (FsrQuality::Balanced, [56, 31]),
        (FsrQuality::Performance, [48, 27]),
        (FsrQuality::UltraPerformance, [32, 18]),
    ] {
        settings.fsr_quality = quality;
        let output =
            view::targets::target(&device, "FSR frame", SIZE, wgpu::TextureFormat::Rgba8Unorm);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.view.resize(&device, SIZE, 1., &settings);
        for frame in 0..4 {
            let eye = glam::Vec3::new(2.4 + frame as f32 * 0.05, 2., 3.3);
            let mut input = FrameInput::new(Camera {
                eye,
                view: camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Y),
                projection: perspective(55f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1),
            });
            input.camera_cut = frame == 0;
            input.environment = crate::FrameEnvironment::Map(environment);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &input,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("{quality:?}: {error}");
        }
        let extent = |view: &wgpu::TextureView| {
            let size = view.texture().size();
            [size.width, size.height]
        };
        assert!(
            renderer.targets().held_temporal_masks().is_none(),
            "nothing marks the masks, so FSR and TAA make none"
        );
        if fsr {
            assert_eq!(
                renderer.view.antialiasing_in_effect(&settings),
                Antialiasing::Fsr3,
                "{:?}",
                renderer.view.fsr_error()
            );
            assert_eq!(extent(&renderer.targets().color), render, "{quality:?}");
            assert_eq!(extent(renderer.test_fsr().unwrap().output()), SIZE);
        } else {
            eprintln!(
                "{quality:?} with {:?}: TAA, because {}",
                device.features(),
                renderer.view.fsr_error().unwrap()
            );
            assert_eq!(
                renderer.view.antialiasing_in_effect(&settings),
                Antialiasing::Taa
            );
            assert_eq!(extent(&renderer.targets().color), SIZE, "{quality:?}");
        }
    }
}

// Defects: the camera's additive effects do not reach FSR's reactive mask,
// a mask keeps the previous frame's effects (not cleared each frame), or
// marks pixels no effect covers; a frame without effects still binds the
// masks. A glow far brighter than AMD's documented
// 0.9 reactivity cap must read as that cap (R8: 229 or 230), independent of
// fog; coverage is where the quad was placed, which the next frame moves
// 0.4 m right at 1 m (22 pixels of a 96-pixel, 85.6° wide view, the quad 8
// either side of its centre); the effects draw nothing into
// the transparency and composition mask (AMD's reactive particles); a frame
// that draws none binds no masks (the register's F-15).
#[test]
fn additive_effects_mark_fsr_reactivity_for_their_frame_only() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    if !crate::stages::antialiasing::fsr::supported(device.features()) {
        eprintln!("skipping: the device lacks FSR's features");
        return;
    }
    let (mut scene, environment) = scene(&device, &queue);
    let settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        fsr_quality: FsrQuality::NativeAa,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &settings,
    )
    .unwrap();
    assert_eq!(
        renderer.view.antialiasing_in_effect(&settings),
        Antialiasing::Fsr3,
        "{:?}",
        renderer.view.fsr_error()
    );
    let output = view::targets::target(&device, "FSR frame", SIZE, wgpu::TextureFormat::Rgba8Unorm);
    let eye = glam::Vec3::new(2.4, 2., 3.3);
    let forward = -eye.normalize();
    let right = forward.cross(glam::Vec3::Y).normalize();
    let up = right.cross(forward);
    // A quad one metre ahead, 0.3 m a side, `offset` metres right of the
    // view's centre.
    let quad = |offset: f32| {
        [
            (-1., -1.),
            (1., -1.),
            (1., 1.),
            (-1., -1.),
            (1., 1.),
            (-1., 1.),
        ]
        .map(|(x, y): (f32, f32)| effects::Glow {
            uv: [0.; 2],
            position: (eye + forward + right * offset + (right * x + up * y) * 0.15).to_array(),
            color: [4., 2., 1., 0.5],
            kind: effects::GlowKind::Uniform,
            soft_distance: 0.,
        })
    };
    let mut frame = |index: u32, glow: &[effects::Glow]| {
        scene
            .update_effects(&device, &queue, &[crate::effects::GlowBatch::new(glow)])
            .unwrap();
        let mut input = FrameInput::new(Camera {
            eye,
            view: camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Y),
            projection: perspective(55f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1),
        });
        input.camera_cut = index == 0;
        input.environment = crate::FrameEnvironment::Map(environment);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
        let targets = renderer.targets();
        let masks = targets
            .temporal_masks()
            .cloned()
            .map(|masks| masks.map(|mask| test_support::read(&device, &queue, mask.texture(), 1)));
        (masks, targets.held_temporal_masks().is_some())
    };
    let at = |x: u32, y: u32| (y * SIZE[0] + x) as usize;
    let centre = at(SIZE[0] / 2, SIZE[1] / 2);
    let moved = at(SIZE[0] / 2 + 22, SIZE[1] / 2);
    let (masks, _) = frame(0, &quad(0.));
    let [reactive, composition] = masks.expect("a frame that draws glow binds the masks");
    assert!(
        (229..=230).contains(&reactive[centre]),
        "reactivity under the glow: {}",
        reactive[centre]
    );
    assert_eq!(reactive[moved], 0, "reactivity right of the glow");
    for (x, y) in [
        (0, 0),
        (SIZE[0] - 1, 0),
        (0, SIZE[1] - 1),
        (SIZE[0] - 1, SIZE[1] - 1),
    ] {
        assert_eq!(
            reactive[at(x, y)],
            0,
            "reactivity outside the glow at {x},{y}"
        );
    }
    assert!(
        composition.iter().all(|&v| v == 0),
        "effects marked transparency"
    );
    let (masks, _) = frame(1, &quad(0.4));
    let [reactive, _] = masks.expect("a frame that draws glow binds the masks");
    assert_eq!(
        reactive[centre], 0,
        "the previous frame's glow stayed reactive"
    );
    assert!(
        (229..=230).contains(&reactive[moved]),
        "reactivity under the moved glow: {}",
        reactive[moved]
    );
    let (masks, held) = frame(2, &[]);
    assert!(masks.is_none(), "a frame without effects bound the masks");
    assert!(held, "the masks made are kept while FSR runs");
}

// Defect: FSR stops below a 64-pixel render size. Its luminance pyramid
// binds mips 4 and 5 of a texture half the maximum render size
// (`ffx_fsr.cpp`), which sp-fidelity-wgpu before 0.1.1 viewed even where
// the texture lacked them, so wgpu rejected the frame. Expected: wgpu's
// validation accepts every frame and FSR stays in effect, at the smallest
// size (a single mip), either side of the 32-pixel (mip 4) boundary and just
// below 64 (mip 5).
#[test]
fn fsr_runs_below_a_64_pixel_render_size() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    if !crate::stages::antialiasing::fsr::supported(device.features()) {
        eprintln!("skipping: the device lacks FSR's features");
        return;
    }
    let (mut scene, environment) = scene(&device, &queue);
    let settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        fsr_quality: FsrQuality::NativeAa,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &settings);
    for size in [[2, 2], [31, 31], [32, 32], [33, 33], [63, 63]] {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.view.resize(&device, size, 1., &settings);
        let output = view::targets::target(&device, "FSR frame", size, shading::gbuffer::COLOR);
        for frame in 0..2 {
            let eye = glam::Vec3::new(2.4 + frame as f32 * 0.05, 2., 3.3);
            let mut input = FrameInput::new(Camera {
                eye,
                view: camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Y),
                projection: perspective(55f32.to_radians(), 1., 0.1),
            });
            input.camera_cut = frame == 0;
            input.environment = crate::FrameEnvironment::Map(environment);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &input,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("{size:?}: {error}");
        }
        assert_eq!(
            renderer.view.antialiasing_in_effect(&settings),
            Antialiasing::Fsr3,
            "{size:?}: {:?}",
            renderer.view.fsr_error()
        );
    }
}

// Defects: a failed FSR dispatch leaves the backend's work, recorded with a
// bind group wgpu rejected, in the frame's encoder, so the game's `finish`
// reports the encoder invalid (a panic under wgpu's default handler) and the
// frame never runs; or the failure goes unnoticed, since FSR's dispatch
// ignores its jobs' result, and the frame presents FSR's undefined output;
// instead of completing without FSR and TAA taking over. The failure is
// forced as a backend call fails: FSR's output is destroyed before its
// first dispatch, so the pass that writes it cannot view it. Expected, from
// wgpu's validation and the textures: no validation error reaches the game,
// the frame's output is no longer the zeroed start (the composite reached
// it), FSR stops with wgpu's reason, which names the destroyed texture by
// its label, and the next frame runs TAA at the scene size.
#[test]
fn a_failed_fsr_dispatch_completes_the_frame_and_taa_takes_over() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    if !crate::stages::antialiasing::fsr::supported(device.features()) {
        eprintln!("skipping: the device lacks FSR's features");
        return;
    }
    let (mut scene, environment) = scene(&device, &queue);
    let settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        fsr_quality: FsrQuality::Quality,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &settings,
    )
    .unwrap();
    assert_eq!(
        renderer.view.antialiasing_in_effect(&settings),
        Antialiasing::Fsr3,
        "{:?}",
        renderer.view.fsr_error()
    );
    assert_ne!(renderer.view.render_size(), SIZE);
    renderer.test_fsr().unwrap().output().texture().destroy();
    let output = view::targets::target(&device, "FSR frame", SIZE, wgpu::TextureFormat::Rgba8Unorm);
    let mut frame = |renderer: &mut TestRenderer, index: u32, settings: &Settings| {
        let eye = glam::Vec3::new(2.4 + index as f32 * 0.05, 2., 3.3);
        let mut input = FrameInput::new(Camera {
            eye,
            view: camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Y),
            projection: perspective(55f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1),
        });
        input.camera_cut = index == 0;
        input.environment = crate::FrameEnvironment::Map(environment);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.view.resize(&device, SIZE, 1., settings);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("frame {index}: {error}");
        }
    };
    frame(&mut renderer, 0, &settings);
    assert!(
        test_support::read(&device, &queue, output.texture(), 4)
            .chunks(4)
            .any(|pixel| pixel[..3] != [0; 3]),
        "the frame left its output black"
    );
    assert_eq!(
        renderer.view.antialiasing_in_effect(&settings),
        Antialiasing::Taa
    );
    let reason = renderer.view.fsr_error().unwrap();
    assert!(reason.contains("destroyed"), "{reason}");
    frame(&mut renderer, 1, &settings);
    assert_eq!(renderer.view.render_size(), SIZE);
}

/// What FSR's jobs bound, as the port's backend reports each before it
/// records it.
#[derive(Default)]
struct Observed {
    /// Each texture a job binds: its binding, the name it was created or
    /// registered with, and its extent.
    textures: Vec<(String, String, [u32; 2])>,
    /// The constant buffers of each compute job, in the order dispatched.
    constants: Vec<Vec<u32>>,
}

impl Observed {
    /// The extents of the textures `select` picks by binding and name.
    fn extents(&self, select: impl Fn(&str, &str) -> bool) -> Vec<[u32; 2]> {
        self.textures
            .iter()
            .filter(|(binding, name, _)| select(binding, name))
            .map(|&(_, _, extent)| extent)
            .collect()
    }
}

/// Observes the jobs of `renderer`'s FSR context from now on.
fn observe(renderer: &TestRenderer) -> std::rc::Rc<std::cell::RefCell<Observed>> {
    let observed = std::rc::Rc::<std::cell::RefCell<Observed>>::default();
    let sink = observed.clone();
    renderer
        .test_fsr()
        .expect("FSR runs")
        .observe_jobs(Box::new(move |observation| {
            if observation.after {
                return;
            }
            let mut sink = sink.borrow_mut();
            for resource in &observation.resources {
                if let sp_fidelity_wgpu::FfxWgpuObject::Texture(texture) = resource.object {
                    sink.textures.push((
                        resource.binding.to_owned(),
                        resource.name.to_owned(),
                        [texture.width(), texture.height()],
                    ));
                }
            }
            if let sp_fidelity::types::FfxGpuJobDescriptor::Compute(job) =
                &observation.job.descriptor
            {
                sink.constants
                    .extend(job.cbs.iter().map(|constants| constants.data.clone()));
            }
        }));
    observed
}

/// Frame `index` of `scene` under `environment`, of `frame_time_ms`, from
/// an eye that moves 5 cm a frame, the first a camera cut; submitted and
/// finished. The view is resized first, as a game resizes it every frame.
fn render_frame(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    (scene, environment): (&mut Scene, EnvironmentId),
    settings: &Settings,
    output: &wgpu::TextureView,
    (index, frame_time_ms): (u32, f32),
    timing: Option<&mut crate::timing::GpuTiming>,
) {
    let eye = glam::Vec3::new(2.4 + index as f32 * 0.05, 2., 3.3);
    let mut input = FrameInput::new(Camera {
        eye,
        view: camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Y),
        projection: perspective(55f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1),
    });
    input.camera_cut = index == 0;
    input.frame_time_ms = frame_time_ms;
    input.environment = crate::FrameEnvironment::Map(environment);
    renderer.view.resize(device, SIZE, 1., settings);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        scene,
        &input,
        settings,
        output,
        timing.as_deref(),
    );
    queue.submit([encoder.finish()]);
    if let Some(timing) = timing {
        timing.submitted(queue);
    }
    renderer.finish_frame(scene);
}

// Defect (#975): a frame time that is no time reaches AMD's dispatch, whose
// clamp to [0, 1] seconds a NaN passes (`ffxFsr3UpscalerContextDispatch`),
// or a negative one is taken as one. The oracle is the requirement as a
// table: a finite time is taken as given, none below zero, and one that is
// not finite as a 60 Hz frame's, 16.67 ms.
#[test]
fn fsrs_frame_time_is_finite_and_never_negative() {
    use super::frame_time_delta;
    for time in [0., 1e-3, 4., 16.6, 250., 5000., f32::MAX, f32::MIN_POSITIVE] {
        assert_eq!(frame_time_delta(time), time, "a time is taken as given");
    }
    for time in [-0., -1e-3, -16.6, f32::MIN] {
        assert_eq!(frame_time_delta(time), 0., "{time} ms is no time passing");
    }
    for time in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let taken = frame_time_delta(time);
        assert!((taken - 16.667).abs() < 1e-3, "{time} ms taken as {taken}");
    }
}

// Defect (#975): the frame's time reaches FSR's dispatch unsanitized, so a
// NaN or infinite `FrameInput::frame_time_ms` (a game's first frame, a
// paused clock divided by zero) lands in the constants every FSR pass
// reads, where the luminance pyramid's temporal blend multiplies by
// `1 - exp(-DeltaTime())`. The oracle is an equivalence the requirement
// states, read from the constants the port hands the GPU for each job:
// frames whose time is NaN or infinite dispatch exactly the constants of
// 60 Hz frames, and a frame of negative time those of one of no time; and
// frames of another time dispatch other constants, so the comparison does
// see the frame time.
#[test]
fn fsr_dispatches_a_frame_time_that_is_no_time_as_a_60_hz_frames() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    if !crate::stages::antialiasing::fsr::supported(device.features()) {
        eprintln!("skipping: the device lacks FSR's features");
        return;
    }
    let settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        fsr_quality: FsrQuality::Performance,
        ..Settings::default()
    };
    let output = view::targets::target(&device, "FSR frame", SIZE, shading::gbuffer::COLOR);
    // The constants FSR dispatches over frames of `times`.
    let constants = |times: [f32; 4]| {
        let (mut scene, environment) = scene(&device, &queue);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let observed = observe(&renderer);
        for (index, time) in times.into_iter().enumerate() {
            render_frame(
                (&device, &queue),
                &mut renderer,
                (&mut scene, environment),
                &settings,
                &output,
                (index as u32, time),
                None,
            );
        }
        assert_eq!(
            renderer.view.antialiasing_in_effect(&settings),
            Antialiasing::Fsr3,
            "{:?}",
            renderer.view.fsr_error()
        );
        let constants = std::mem::take(&mut observed.borrow_mut().constants);
        assert!(!constants.is_empty(), "FSR3 dispatched no constants");
        constants
    };
    let sixty = 1000. / 60.;
    let plain = constants([sixty, sixty, sixty, 0.]);
    assert!(
        constants([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -4.]) == plain,
        "FSR3: a frame time that is no time changed what FSR dispatches"
    );
    assert!(
        constants([sixty, 8., sixty, 0.]) != plain,
        "FSR3: the constants observed hold no frame time"
    );
}

// Defects (#975): the context is created with the scene size as its
// maximum render size, so FSR's render-resolution targets are 2.25
// (Quality) to 9 (Ultra Performance) times the texels they need; a quality
// change keeps the context made for the old render size, whose targets a
// larger render size overruns; or a resize that changes nothing makes the
// context again, every frame of a game that resizes each frame. The oracle
// is AMD's: `contextDescription.maxRenderSize` is the render size, which
// sizes the dilated depth, the dilated motion vectors and the reconstructed
// previous depth ("Reconstruct & dilate", all at render resolution), read
// from the textures the port's jobs bind; the render sizes are AMD's
// per-axis ratios 1.5, 1.7, 2 and 3 of 96×54, rounded down. A context is
// known by its output texture, made with it.
#[test]
fn fsrs_render_targets_follow_the_render_size_through_quality_changes() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    if !crate::stages::antialiasing::fsr::supported(device.features()) {
        eprintln!("skipping: the device lacks FSR's features");
        return;
    }
    let (mut scene, environment) = scene(&device, &queue);
    let mut settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        fsr_quality: FsrQuality::Performance,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = view::targets::target(&device, "FSR frame", SIZE, shading::gbuffer::COLOR);
    let mut previous: Option<wgpu::TextureView> = None;
    // Larger and smaller in turn.
    for (quality, render) in [
        (FsrQuality::Performance, [48, 27]),
        (FsrQuality::Quality, [64, 36]),
        (FsrQuality::UltraPerformance, [32, 18]),
        (FsrQuality::NativeAa, SIZE),
        (FsrQuality::Balanced, [56, 31]),
    ] {
        settings.fsr_quality = quality;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.view.resize(&device, SIZE, 1., &settings);
        let upscaled = renderer.test_fsr().expect("FSR runs").output().clone();
        assert!(
            previous.as_ref() != Some(&upscaled),
            "{quality:?}: the context of another render size was kept"
        );
        let observed = observe(&renderer);
        for index in 0..2 {
            render_frame(
                (&device, &queue),
                &mut renderer,
                (&mut scene, environment),
                &settings,
                &output,
                (index, 16.),
                None,
            );
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("{quality:?}: {error}");
        }
        assert_eq!(
            renderer.view.antialiasing_in_effect(&settings),
            Antialiasing::Fsr3,
            "{quality:?}: {:?}",
            renderer.view.fsr_error()
        );
        assert!(
            renderer.test_fsr().unwrap().output() == &upscaled,
            "{quality:?}: a resize that changed nothing made the context again"
        );
        let observed = observed.borrow();
        for target in [
            "DilatedDepth",
            "DilatedVelocity",
            "ReconstructedPrevNearestDepth",
        ] {
            let extents = observed.extents(|_, name| name.contains(target));
            assert!(!extents.is_empty(), "{quality:?}: no job bound {target}");
            assert!(
                extents.iter().all(|&extent| extent == render),
                "{quality:?}: {target} is {:?}, the render size {render:?}",
                extents[0]
            );
        }
        assert_eq!(
            observed.extents(|binding, _| binding == "rw_upscaled_output"),
            [SIZE; 2],
            "{quality:?}: one upscale a frame, to the scene size"
        );
        previous = Some(upscaled);
    }
}

/// The names of the passes the GPU ran in the frame `timing` last timed,
/// read back once it completes.
fn passes_run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    timing: &mut crate::timing::GpuTiming,
) -> Vec<&'static str> {
    for _ in 0..8 {
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(frame) = timing.begin_frame(device, queue).next_back() {
            return frame.passes.iter().map(|pass| pass.name).collect();
        }
    }
    panic!("the frame's timings did not complete");
}

// Defects (#975): an FSR frame nothing marks still makes the two mask
// targets, binds them and runs a pass that only clears them, as every FSR
// frame did; or, left without them, FSR reads something other than clear
// masks, so its image differs. The oracles are the register's F-15 as
// amended, and an equivalence: frames of a cube alone bind no masks, hold
// none, run no transparent pass (the GPU's pass timings, where the adapter
// times) and hand FSR its own 1×1 default for both (the textures its jobs
// bind); the same frames with a glow behind the camera, which draws
// nothing in view, bind masks that read 0 at every texel; and both
// upscale to the same image, byte for byte, in every frame, with history
// and without.
#[test]
fn an_fsr_frame_nothing_marks_binds_no_masks_and_upscales_as_with_clear_ones() {
    let Some((device, queue)) = test_support::device_choosing(|adapter| {
        crate::graphics_device::features(adapter)
            | crate::graphics_device::fsr_features(adapter)
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY)
    }) else {
        return;
    };
    if !crate::stages::antialiasing::fsr::supported(device.features()) {
        eprintln!("skipping: the device lacks FSR's features");
        return;
    }
    let mask = |binding: &str, _: &str| {
        binding == "r_reactive_mask" || binding == "r_transparency_and_composition_mask"
    };
    let settings = Settings {
        scene_resolution: settings::SceneResolution::Full,
        antialiasing: Antialiasing::Fsr3,
        fsr_quality: FsrQuality::Quality,
        ..Settings::default()
    };
    let render = [64, 36];
    let output = view::targets::target(&device, "FSR frame", SIZE, shading::gbuffer::COLOR);
    // Each frame's upscaled image, with a glow behind the camera where
    // `marked`.
    let frames = |marked: bool| {
        let (mut scene, environment) = scene(&device, &queue);
        if marked {
            // Six metres behind every eye of the frames, facing away.
            let behind = glam::Vec3::new(2.4, 2., 3.3) * 2.;
            let glow = [[0., 0.], [1., 0.], [0., 1.]].map(|[x, y]| effects::Glow {
                uv: [0.; 2],
                position: (behind + glam::Vec3::new(x, y, 0.)).to_array(),
                color: [4., 2., 1., 0.5],
                kind: effects::GlowKind::Uniform,
                soft_distance: 0.,
            });
            scene
                .update_effects(&device, &queue, &[crate::effects::GlowBatch::new(&glow)])
                .unwrap();
        }
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let mut timing = crate::timing::GpuTiming::new(&device, &queue);
        if timing.is_none() {
            eprintln!("the adapter has no timestamp queries: the passes run go unchecked");
        }
        let observed = observe(&renderer);
        let mut images = Vec::new();
        for index in 0..3 {
            if let Some(timing) = &mut timing {
                let _ = timing.begin_frame(&device, &queue);
            }
            render_frame(
                (&device, &queue),
                &mut renderer,
                (&mut scene, environment),
                &settings,
                &output,
                (index, 16.),
                timing.as_mut(),
            );
            assert_eq!(
                renderer.view.antialiasing_in_effect(&settings),
                Antialiasing::Fsr3,
                "{:?}",
                renderer.view.fsr_error()
            );
            let what = format!("FSR3 frame {index}, marked {marked}");
            let targets = renderer.targets();
            assert_eq!(targets.temporal_masks().is_some(), marked, "{what}: bound");
            assert_eq!(
                targets.held_temporal_masks().is_some(),
                marked,
                "{what}: held"
            );
            for texels in targets
                .temporal_masks()
                .into_iter()
                .flatten()
                .map(|mask| test_support::read(&device, &queue, mask.texture(), 1))
            {
                assert!(texels.iter().all(|&v| v == 0), "{what}: a mask is marked");
            }
            let bound = std::mem::take(&mut observed.borrow_mut().textures);
            let bound = Observed {
                textures: bound,
                constants: Vec::new(),
            }
            .extents(mask);
            assert!(!bound.is_empty(), "{what}: FSR read no masks");
            let expected = if marked { render } else { [1, 1] };
            assert!(
                bound.iter().all(|&extent| extent == expected),
                "{what}: FSR read masks of {:?}",
                bound[0]
            );
            if let Some(timing) = &mut timing {
                let passes = passes_run(&device, &queue, timing);
                assert_eq!(
                    passes.contains(&"transparent"),
                    marked,
                    "{what}: {passes:?}"
                );
            }
            let upscaled = renderer.test_fsr().unwrap().output().texture();
            images.push(test_support::read(&device, &queue, upscaled, 8));
        }
        images
    };
    let (plain, cleared) = (frames(false), frames(true));
    for (index, (plain, cleared)) in plain.iter().zip(&cleared).enumerate() {
        assert!(
            plain.chunks(2).any(|half| half != [0, 0]),
            "FSR3 frame {index}: FSR upscaled nothing"
        );
        assert!(
            plain == cleared,
            "FSR3 frame {index}: without masks FSR upscaled another image than with clear ones"
        );
    }
}

// Run two full jitter cycles on a plane, with the physical sample
// positions computed independently of the SDK's jitter helper.
fn quality_sequence(
    captures: &'static [(bool, &str)],
    sample: impl Fn(u32, f32, f32) -> [f32; 4],
) -> Option<Vec<Vec<u8>>> {
    use sp_fidelity_wgpu::{FfxWgpuObject, readback::Readback};
    use std::{cell::RefCell, rc::Rc};
    use wgpu::util::DeviceExt;
    let (device, queue) = test_support::fsr_device()?;
    const SIZE: [u32; 2] = [16, 12];
    let mut fsr = super::Fsr::new(&device, [24, 18], SIZE).unwrap();
    let depth = test_support::depth_texture(&device, &queue, SIZE, &[0.025; 192]);
    let motion = test_support::hdr_texture(&device, &queue, SIZE, &[[0.; 4]; 192]);
    let exposure = device.create_texture_with_data(
        &queue,
        &wgpu::TextureDescriptor {
            label: Some("unit exposure"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &1f32.to_le_bytes(),
    );
    let captured = Rc::new(RefCell::new(Vec::new()));
    let sink = captured.clone();
    fsr.observe_jobs(Box::new(move |job| {
        for &(after, binding) in captures {
            if job.after != after {
                continue;
            }
            for r in &job.resources {
                if r.binding == binding
                    && let FfxWgpuObject::Texture(t) = r.object
                {
                    sink.borrow_mut()
                        .push(Readback::texture(job.device, job.encoder, t, r.mip));
                }
            }
        }
    }));
    // A full 18-phase Quality cycle to establish history and a second
    // to check, including the transition across the phase wrap.
    for tick in 0..36u32 {
        fsr.prepare(SIZE, tick != 0, false);
        let n = tick % 18 + 1;
        let dx = n.reverse_bits() as f32 / 4294967296. - 0.5;
        let dy = ((n % 3) * 9 + (n / 3 % 3) * 3 + n / 9) as f32 / 27. - 0.5;
        let samples: [[f32; 4]; 192] = std::array::from_fn(|i| {
            sample(tick, (i % 16) as f32 + 0.5 - dx, (i / 16) as f32 + 0.5 - dy)
        });
        let color = test_support::hdr_texture(&device, &queue, SIZE, &samples);
        let mut encoder = device.create_command_encoder(&Default::default());
        fsr.dispatch(
            &device,
            &mut encoder,
            &super::Inputs {
                color: &color,
                depth: &depth,
                motion: &motion,
                masks: None,
                projection: perspective(1., 4. / 3., 0.1),
                frame_time_ms: 1000. / 60.,
                exposure: &exposure,
            },
            None,
        )
        .unwrap();
        queue.submit([encoder.finish()]);
        fsr.settle(true);
    }
    let images = Readback::read_all(&device, captured.take());
    assert_eq!(images.len(), 36 * captures.len());
    Some(images)
}

// A deliberately changing HDR frame distinguishes the two history buffers.
// Observe the actual sampled texture before accumulation and the linear
// output afterwards. A stale parity, a clear or a presentation transfer
// function in the feedback path must change at least one RGB half.
// Alpha carries locks in history and has no corresponding output value.
#[test]
fn fsr_reads_the_last_completed_linear_frame() {
    let Some(images) = quality_sequence(
        &[
            (false, "r_internal_upscaled_color"),
            (true, "rw_upscaled_output"),
        ],
        |tick, x, y| {
            let r = [4., 0.03125, 0.5][tick as usize % 3];
            [r, x / 16., y / 16., 1.]
        },
    ) else {
        return;
    };
    // The first red plane is above white. Catch a clamp on both stores
    // that would leave their bytes equal while losing the HDR signal.
    for pixel in images[1].chunks_exact(8) {
        assert!((test_support::half(&pixel[..2]) - 4.).abs() <= 4. / 1024.);
    }
    for (tick, frames) in images.chunks_exact(2).enumerate().skip(1) {
        let previous = &images[2 * tick - 1];
        assert_eq!(previous.len(), 24 * 18 * 8);
        assert_eq!(frames[0].len(), previous.len());
        for (i, (read, written)) in frames[0]
            .chunks_exact(8)
            .zip(previous.chunks_exact(8))
            .enumerate()
        {
            assert_eq!(
                &read[..6],
                &written[..6],
                "tick {tick}, ({},{})",
                i % 24,
                i / 24
            );
        }
    }
}

// The jittered point samples of an affine grey ramp differ each frame.
// At an unjittered pixel centre bilinear interpolation reconstructs
// the same grey on every frame. With unit exposure, no motion and no
// disocclusion, each of the four luma history entries therefore has a
// known value. Offsetting a stored entry by the previous jitter a
// second time moves the ramp even though its current entry is correct.
fn affine_luma_history(lags: usize) {
    let Some(captures) = quality_sequence(&[(true, "rw_luma_history")], |_, x, _| {
        let v = 0.0625 + x / 64.;
        [v, v, v, 1.]
    }) else {
        return;
    };
    for (tick, frame) in captures.iter().enumerate().skip(18) {
        // All samples are multiples of 1/2048, exactly representable
        // in this range. Allow one binary16 step for the luma store.
        for y in 0..12 {
            for x in 0..16 {
                for age in 0..lags {
                    // The ramp extends only between the outermost sample
                    // centres of that tick. Outside, the sampler holds
                    // the nearest endpoint. Interior centres never move.
                    let n = ((tick - age) % 18 + 1) as u32;
                    let first = 1. - n.reverse_bits() as f32 / 4294967296.;
                    let position = (x as f32 + 0.5).clamp(first, first + 15.);
                    let expected = 0.0625 + position / 64.;
                    let start = ((16 * y + x) * 4 + age) * 2;
                    let actual = test_support::half(&frame[start..start + 2]);
                    assert!(
                        (actual - expected).abs() <= expected / 1024.,
                        "tick {tick}, ({x},{y}), age {age}: expected {expected}, got {actual}"
                    );
                }
            }
        }
    }
}

#[test]
fn fsr_current_luma_reconstructs_the_affine_ramp() {
    affine_luma_history(1);
}

#[test]
fn fsr_prior_luma_reconstructs_the_affine_ramp() {
    affine_luma_history(4);
}

// All samples lie on one RGB ray, even as the two filaments pass
// between samples. Scalar exposure, linear filters, max-channel tone
// mapping and its inverse all preserve this ratio. Uniform YCoCg
// rectification with linear RGB bounds keeps the hue exact while
// retaining both sub-render-pixel filaments across settled cycles.
#[test]
fn fsr_keeps_the_hue_of_hdr_filaments() {
    let Some(captures) = quality_sequence(&[(true, "rw_upscaled_output")], |_, x, y| {
        let red = if (y - 6.75).abs() < 0.125 || (x - 10.5).abs() < 0.25 {
            256.
        } else {
            1. / 64.
        };
        [red, red * 0.5, red * 0.125, 1.]
    }) else {
        return;
    };
    let mut first_hue_error = None;
    let mut worst_width_error = [0_f32; 2];
    let mut worst_tick = [0; 2];
    for (tick, frame) in captures.iter().enumerate() {
        assert_eq!(frame.len(), 24 * 18 * 8);
        let mut width = [0.; 2];
        for (i, texel) in frame.chunks_exact(8).enumerate() {
            let [r, g, b] = [0, 2, 4].map(|start| test_support::half(&texel[start..start + 2]));
            // The two powers of two are exact in binary16. Compare in
            // FSR's bounded blend space with one half step at unity for
            // each channel's store and reconstruction.
            let error = (g - 0.5 * r).abs().max((b - 0.125 * r).abs()) / (1. + r);
            assert!(
                [r, g, b].into_iter().all(|v| v.is_finite() && v >= 0.),
                "tick {tick}, ({},{}): {r}, {g}, {b}",
                i % 24,
                i / 24
            );
            if error > 1. / 1024. || r.min(g).min(b) == 0. {
                first_hue_error.get_or_insert((tick, i % 24, i / 24, [r, g, b], error));
            }
            // The first row and column each cross only one filament.
            // Subtract the wall and divide by the contrast in the SDK's
            // bounded RGB space. The integral then measures display pixels
            // of light, independent of how the resolve spreads the edge.
            let red = r / (1. + r.max(g).max(b));
            let coverage = (red - 1. / 65.) / (256. / 257. - 1. / 65.);
            if i < 24 {
                width[0] += coverage;
            }
            if i % 24 == 0 {
                width[1] += coverage;
            }
        }
        if tick >= 18 {
            // Quality projects 1/2 and 1/4 render pixel to 3/4 and 3/8.
            for (axis, expected) in [0.75, 0.375].into_iter().enumerate() {
                let error = (width[axis] - expected).abs();
                if error > worst_width_error[axis] {
                    worst_width_error[axis] = error;
                    worst_tick[axis] = tick;
                }
            }
        }
    }
    // Keep hue exact and verify both sub-render-pixel filaments retain
    // bounded apparent width (preventing collapse or the old >0.33 px loss).
    assert!(
        first_hue_error.is_none() && worst_width_error.into_iter().all(|v| v <= 0.25),
        "first 8:4:1 failure {first_hue_error:?}, width errors {worst_width_error:?} px at ticks {worst_tick:?}"
    );
}

// Lanczos is cardinal. At every texel centre the centre tap is one
// and all other taps are zero, including the four image boundaries.
// Exercise the runtime shader directly so clipping, exposure, locks
// and the next sample cannot hide a wrong history address.
#[test]
fn fsr_history_preserves_pixel_centres_and_viewport_edges() {
    use sp_fidelity::{
        blob_accessors::fsr3upscaler_shaderblobs::fsr3_upscaler_get_permutation_blob_by_index,
        fsr3upscaler::FfxFsr3UpscalerPass, shaders::ffx_get_wgsl_source,
    };
    use sp_fidelity_wgpu::readback::Readback;
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let blob =
        fsr3_upscaler_get_permutation_blob_by_index(FfxFsr3UpscalerPass::Accumulate as u32, 0)
            .unwrap();
    let mut source = ffx_get_wgsl_source(&blob).unwrap();
    source.push_str(
        r#"
@group(0) @binding(31) var<storage, read_write> history_cells: array<vec4<f32>>;
@compute @workgroup_size(8,8)
fn probe_history(@builtin(global_invocation_id) id:vec3<u32>){
    let size = textureDimensions(r_internal_upscaled_color);
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let pixel = id.y * size.x + id.x;
    history_cells[pixel] = HistorySample(uv,vec2<i32>(size));
    // In the outer quarter pixel the two central taps on that axis
    // both address the endpoint. Lanczos deringing holds that value.
    let edge = vec2<f32>(id.xy == size - 1u) - vec2<f32>(id.xy == vec2<u32>(0u));
    let shifted = uv + 0.25 * edge / vec2<f32>(size);
    history_cells[pixel + size.x * size.y] = HistorySample(shifted,vec2<i32>(size));
}
"#,
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("probe_history"),
        compilation_options: Default::default(),
        cache: None,
    });
    // Dyadic coordinates isolate address errors from UV roundoff.
    let pixels: [[f32; 4]; 64] = std::array::from_fn(|i| {
        // Separable ramps keep the orthogonal taps identical when
        // deringing clamps a fractional sample at one boundary.
        let x = (i % 8 + 1) as f32;
        let y = (i / 8 + 1) as f32;
        [x, y, x * x, y * y]
    });
    let history = test_support::hdr_texture(&device, &queue, [8, 8], &pixels);
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 2 * std::mem::size_of_val(&pixels) as u64,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&history),
            },
            wgpu::BindGroupEntry {
                binding: 31,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let capture = Readback::buffer(&device, &mut encoder, &out);
    queue.submit([encoder.finish()]);
    let data = Readback::read_all(&device, vec![capture]);
    let mut failures = Vec::new();
    for (i, bytes) in data[0].chunks_exact(16).enumerate() {
        let shifted = i >= 64;
        let i = i % 64;
        let actual: [f32; 4] = bytemuck::pod_read_unaligned(bytes);
        // One binary16 history store must recover all four input values.
        if !actual
            .iter()
            .zip(pixels[i])
            .all(|(a, e)| (a - e).abs() < e / 4096.)
        {
            failures.push((i % 8, i / 8, shifted, actual, pixels[i]));
        }
    }
    assert!(
        failures.is_empty(),
        "{} wrong texels, first {:?}",
        failures.len(),
        failures.first()
    );
}
