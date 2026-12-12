//! Frame-level lighting regressions, sharing the replay's geometry and motion.
#![cfg(not(target_arch = "wasm32"))]
#[path = "../../../examples/sgl-3d/examples/support/lighting/mod.rs"]
mod lighting;
mod scenario;

use lighting::*;
use scenario::rig::{Gpu, gpu};
use sgl_3d::settings::{Antialiasing, FsrQuality};
use sgl_3d::{Renderer, glam::Vec3, graphics_device::BindingTier};

fn run(gpu: &Gpu, route: Route) {
    let mut renderer = Renderer::new(&gpu.device);
    if renderer.binding_tier() == BindingTier::Basic {
        eprintln!("Basic binding tier has no DDGI");
        return;
    }
    let mut config = settings();
    instrument(&mut config);
    let mut stage = Stage::new(&gpu.device, &gpu.queue, &renderer, route, SIZE, config);
    let mut samples = vec![];
    for frame in 0..FRAMES {
        stage.draw(&mut renderer, frame, None);
        if checkpoint(route, frame) || frame % 8 == 0 {
            let sample = pollster::block_on(stage.measure(frame)).unwrap();
            if checkpoint(route, frame) {
                println!("{route:?} {sample:?}");
            }
            samples.push(sample);
        }
    }
    validate(route, &samples).unwrap();
}
#[test]
fn sliding_door() {
    if let Some(gpu) = gpu() {
        run(&gpu, Route::Door);
    }
}
#[test]
fn thin_floors() {
    if let Some(gpu) = gpu() {
        run(&gpu, Route::Floors);
    }
}
#[test]
fn tunnel_exit() {
    if let Some(gpu) = gpu() {
        run(&gpu, Route::Tunnel);
    }
}
#[test]
fn demolition_and_rebuild() {
    if let Some(gpu) = gpu() {
        run(&gpu, Route::Demolition);
    }
}
#[test]
fn streaming_teleport() {
    if let Some(gpu) = gpu() {
        run(&gpu, Route::Streaming);
    }
}

use sgl_3d::{
    DynamicGiVolume, HemisphereLight, Scene,
    settings::{
        AmbientOcclusionQuality as Ao, DynamicGiQuality as Gi, ScreenSpaceReflections as Ssr,
    },
};

#[test]
fn indoor_shadow_and_mirror_have_distinct_sources() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device);
    let mut config = settings();
    config.dynamic_gi = Gi::Off;
    config.ambient_occlusion = Ao::Off;
    config.screen_space_reflections = Ssr::Off;
    instrument(&mut config);
    let mut stage = Stage::new(
        &gpu.device,
        &gpu.queue,
        &renderer,
        Route::Tunnel,
        SIZE,
        config,
    );
    stage.input.hemisphere_light.intensity = 0.;
    stage.input.exposure.automatic = None;
    stage.draw(&mut renderer, 0, None);
    let shadow = pollster::block_on(stage.measure(0)).unwrap();
    stage.input.directional_lights[0].as_mut().unwrap().shadow = None;
    stage.draw(&mut renderer, 1, None);
    let exposed = pollster::block_on(stage.measure(1)).unwrap();
    // A horizontal diffuse patch has L = rho * E * cos(theta) / pi.
    // The sun is vertical to within 1%, and the roof spans the whole patch.
    let sun = 0.45 * 12. / std::f32::consts::PI;
    assert!(
        (exposed.rgb.x - sun).abs() < 0.05 * sun && shadow.rgb.x < 0.01 * sun,
        "roof shadow {shadow:?}, unshadowed {exposed:?}, normal incidence {sun}"
    );
    stage.input.directional_lights = [None; 2];
    stage.draw(&mut renderer, 2, None);
    let dark = pollster::block_on(stage.measure(2)).unwrap();
    stage.settings.screen_space_reflections = Ssr::Full;
    for frame in 3..24 {
        stage.draw(&mut renderer, frame, None);
    }
    let reflected = pollster::block_on(stage.measure(23)).unwrap();
    // There is no sky or direct light. Only the visible red pillar can
    // illuminate the metallic strip, and only through a reflection.
    assert!(
        dark.mirror_red == 0. && reflected.mirror_red > 0. && reflected.rgb == Vec3::ZERO,
        "reflection leaked or was absent: {dark:?}, {reflected:?}"
    );
}

#[test]
fn contact_occlusion_reduces_diffuse_fill_without_creating_light() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device);
    let mut config = settings();
    config.dynamic_gi = Gi::Off;
    config.ambient_occlusion = Ao::Off;
    config.screen_space_reflections = Ssr::Off;
    instrument(&mut config);
    let mut stage = Stage::new(
        &gpu.device,
        &gpu.queue,
        &renderer,
        Route::Door,
        SIZE,
        config,
    );
    stage.input.hemisphere_light = HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: 1.,
    };
    stage.draw(&mut renderer, 0, None);
    let open = pollster::block_on(stage.measure(0)).unwrap();
    for quality in [Ao::Low, Ao::Medium, Ao::High, Ao::Ultra] {
        stage.settings.ambient_occlusion = quality;
        for frame in 1..=8 {
            stage.draw(&mut renderer, frame, None);
        }
        let contact = pollster::block_on(stage.measure(8)).unwrap();
        assert!(
            contact.receiver_mean < open.receiver_mean
                && contact.rgb.x > contact.receiver_mean
                && contact.rgb.x <= open.rgb.x,
            "{quality:?} contact {contact:?}, uniform {open:?}"
        );
    }
}

#[test]
fn covered_box_survives_snapping_and_rebasing() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new(&gpu.device, &gpu.queue);
    let extent = Vec3::new(2., 1., 3.);
    let coarse = DynamicGiVolume::covering(Vec3::ZERO, extent * 2., 2.).unwrap();
    for x in [0., 0.49, 0.5, 0.51, -0.5] {
        let center = Vec3::X * x;
        let fine = DynamicGiVolume::covering(center, extent, 1.).unwrap();
        scene
            .set_dynamic_gi_volumes(&gpu.device, &[fine, coarse])
            .unwrap();
        for corner in 0..8 {
            let signs = Vec3::from_array(std::array::from_fn(|axis| {
                if corner & (1 << axis) == 0 { -1. } else { 1. }
            }));
            assert_eq!(scene.dynamic_gi_coverage(center + extent * signs), Some(0));
        }
        // First lattice spans [-3.5,3.5]. A point at 3.75 crosses its
        // edge only once the anchor scrolls one whole metre.
        let index = if x >= 0.5 { 0 } else { 1 };
        assert_eq!(scene.dynamic_gi_coverage(Vec3::X * 3.75), Some(index));
    }
    scene
        .move_origin(&gpu.device, &gpu.queue, Vec3::X * 100.)
        .unwrap();
    assert_eq!(scene.dynamic_gi_coverage(Vec3::ZERO), None);
    assert_eq!(scene.dynamic_gi_coverage(Vec3::NEG_X * 100.), Some(0));
}

#[test]
fn procedural_slabs_isolate_storeys_at_different_lattice_phases() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device);
    if renderer.binding_tier() == BindingTier::Basic {
        return;
    }
    let mut config = settings();
    config.ambient_occlusion = Ao::Off;
    config.screen_space_reflections = Ssr::Off;
    instrument(&mut config);
    // Coplanar, just on either side of a lattice plane and halfway between
    // probes. The support spans two rooms even for the 1 cm slab.
    for (index, phase) in [0., -0.001, 0.001, 0.25].into_iter().enumerate() {
        config.dynamic_gi = [Gi::Low, Gi::High, Gi::Ultra, Gi::High][index];
        let mut stage = Stage::new(
            &gpu.device,
            &gpu.queue,
            &renderer,
            Route::Floors,
            SIZE,
            config,
        );
        stage.layout(
            [0.01, 0.05, 0.12, 0.25][index],
            Vec3::new(phase, phase, -phase),
        );
        for frame in 0..48 {
            stage.draw(&mut renderer, frame, None);
        }
        let dark = pollster::block_on(stage.measure(47)).unwrap();
        stage.remove_floor();
        for frame in 48..144 {
            stage.draw(&mut renderer, frame, None);
        }
        let lit = pollster::block_on(stage.measure(143)).unwrap();
        assert!(
            lit.rgb.x > open_storey().x * 0.5 && dark.rgb.x < lit.rgb.x * 0.01,
            "phase {phase}, floor {dark:?}, removed {lit:?}"
        );
    }
}

#[test]
fn temporal_aa_keeps_lighting_across_resize_and_discards_it_on_teleport() {
    temporal_lighting(Antialiasing::Taa);
}

#[test]
fn fsr_keeps_lighting_across_resize_and_discards_it_on_teleport() {
    temporal_lighting(Antialiasing::Fsr3);
}

fn temporal_lighting(method: Antialiasing) {
    use sgl_3d::diagnostics::DiagnosticTarget;
    let Some(gpu) = scenario::temporal::device(method) else {
        return;
    };
    let mut renderer = Renderer::new(&gpu.device);
    if renderer.binding_tier() == BindingTier::Basic {
        return;
    }
    // Exercise DDGI with full SSR and high AO on the same wall. Check
    // both the scene and the temporal output so history cannot hide a
    // lighting discontinuity, or retain the old room after a cut.
    let mut config = settings();
    config.antialiasing = method;
    config.fsr_quality = FsrQuality::Quality;
    let mut stage = Stage::new(
        &gpu.device,
        &gpu.queue,
        &renderer,
        Route::Streaming,
        SIZE,
        config,
    );
    for frame in 0..46 {
        stage.draw(&mut renderer, frame, None);
    }
    // The centre of the image stays on the same opaque wall. Sample after
    // temporal resolve, so a surviving red history is visible to the test.
    let centre = |stage: &Stage<'_>, target| {
        use sgl_3d::diagnostics;
        let target = stage.view.diagnostic_target(target).unwrap();
        let surface = target.texture();
        let data = diagnostics::read(&gpu.device, &gpu.queue, surface, 8);
        let offset = (surface.height() / 2 * surface.width() + surface.width() / 2) as usize * 8;
        Vec3::from_array(std::array::from_fn(|i| {
            diagnostics::half(&data[offset + 2 * i..])
        }))
    };
    let read = |stage: &Stage<'_>| {
        [DiagnosticTarget::Composite, DiagnosticTarget::Antialiased].map(|t| centre(stage, t))
    };
    let first = read(&stage);
    stage.resize([131, 87]);
    stage.draw(&mut renderer, 46, None);
    let resized = read(&stage);
    stage.draw(&mut renderer, CLOSE, None);
    let cut = read(&stage);
    for frame in CLOSE + 1..=CLOSE + 16 {
        stage.draw(&mut renderer, frame, None);
    }
    let blue = read(&stage);
    for i in 0..2 {
        let (first, next, cut, blue) = (first[i], resized[i], cut[i], blue[i]);
        assert!(
            first.min_element() > 0.
                && next.x > 2. * next.z
                && ((next - first) / first).abs().max_element() < 0.1,
            "{method:?} target {i} resize changed stable receiver {first:?} -> {next:?}"
        );
        assert!(
            cut.min_element() > 0. && cut.x <= cut.z,
            "{method:?} target {i} previous room survived cut {cut:?}"
        );
        assert!(
            blue.z > 2. * blue.x,
            "{method:?} target {i} missing blue light after cut {blue:?}"
        );
    }
}

#[test]
fn a_partial_opening_matches_cosine_weighted_rays() {
    let Some(gpu) = scenario::rig::ray_gpu() else {
        return;
    };
    let mut renderer = Renderer::new(&gpu.device);
    if renderer.binding_tier() == BindingTier::Basic {
        return;
    }
    let mut config = settings();
    config.ambient_occlusion = Ao::Off;
    config.screen_space_reflections = Ssr::Off;
    instrument(&mut config);
    // Hold the script at half travel. Neither the display-only lining nor
    // a delayed old frame should contribute to the measured single bounce.
    for hardware in [false, true] {
        if hardware
            && !gpu
                .device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            continue;
        }
        config.hardware_ray_tracing = hardware;
        let mut stage = Stage::new(
            &gpu.device,
            &gpu.queue,
            &renderer,
            Route::Door,
            SIZE,
            config,
        );
        for _ in 0..144 {
            stage.draw(&mut renderer, OPEN + 8, None);
        }
        assert_eq!(
            renderer.ray_tracing_in_effect(&config, &stage.scene),
            hardware
        );
        let half = pollster::block_on(stage.measure(OPEN + 8)).unwrap().rgb;
        let expected = reference(2.1);
        // The half-open result must be closer to the ray integral at
        // half travel than to either extreme, independently in RGB.
        let error = (half - expected).abs();
        assert!(
            error.cmplt((half - reference(0.)).abs()).all()
                && error.cmplt((half - reference(4.2)).abs()).all(),
            "hardware {hardware}: half door {half:?} vs rays {expected:?}"
        );
    }
}
