//! Opaque blockers of supplemental moving-object rays through the Ultra frame path.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use sgl_3d::glam::camera;
use sgl_3d::{
    Camera, FrameInput, InstanceId, InstanceState, Mobility, Renderer, Scene, View, ViewFrame,
    ViewOutput,
    asset::{Asset, CpuMesh, Material, Vertex},
    diagnostics::DiagnosticTarget,
    environment::{EnvironmentMap, PmremAtlas},
    glam::{Mat4, Vec3},
    perspective,
    settings::{self, Settings},
};

const SIZE: [u32; 2] = [128, 128];

/// A device, or `None` after printing why. `SGL_REQUIRE_GPU` turns the skip
/// into a failure.
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    let result = pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())
        .and_then(|adapter| {
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_limits: sgl_3d::graphics_device::limits(&adapter),
                ..Default::default()
            }))
            .map_err(|e| e.to_string())
        });
    match result {
        Ok(device) => Some(device),
        Err(error) => {
            assert!(
                !required,
                "GPU test cannot run but SGL_REQUIRE_GPU is set: {error}"
            );
            eprintln!("skipping GPU test: {error}");
            None
        }
    }
}

fn material(base: [f32; 4], metallic: f32, roughness: f32) -> Material {
    Material {
        anisotropy_strength: 0.,
        anisotropy_rotation: 0.,
        anisotropy_texture: None,
        name: "fixture".into(),
        visibility_group: 0,
        casts_directional_shadow: true,
        base,
        emissive: [0.; 3],
        metallic,
        roughness,
        ior: 1.5,
        specular: 1.,
        specular_color: [1.; 3],
        specular_texture: None,
        specular_color_texture: None,
        clearcoat: 0.,
        coat_roughness: 0.,
        clearcoat_texture: None,
        coat_roughness_texture: None,
        coat_normal_texture: None,
        coat_normal_scale: 1.,
        iridescence: 0.,
        iridescence_ior: 1.3,
        iridescence_thickness: [100., 400.],
        iridescence_texture: None,
        iridescence_thickness_texture: None,
        sheen_color: [0.; 3],
        sheen_roughness: 0.,
        sheen_color_texture: None,
        sheen_roughness_texture: None,
        diffuse_transmission: 0.,
        diffuse_transmission_color: [1.; 3],
        diffuse_transmission_texture: None,
        diffuse_transmission_color_texture: None,
        base_texture: None,
        mr_texture: None,
        occlusion_texture: None,
        occlusion_strength: 1.,
        emissive_texture: None,
        normal_texture: None,
        normal_scale: 1.,
        normal_layers: None,
        detail_image: None,
        micro_detail: None,
        wetness: None,
        bump_texture: None,
        bump_scale: 0.,
        transmission: 0.,
        transmission_texture: None,
        thickness: 0.,
        thickness_texture: None,
        attenuation_distance: f32::INFINITY,
        attenuation_color: [1.; 3],
        dispersion: 0.,
        double_sided: true,
        unlit: false,
        toon: None,
        emits_into_gi: true,
        outline: None,
        alpha: sgl_3d::AlphaMode::Opaque,
    }
}

fn quad(corners: [Vec3; 4], normal: Vec3, material: usize) -> CpuMesh {
    CpuMesh {
        vertices: corners
            .map(|position| Vertex {
                uv1: [0.0; 2],
                tangent: [1., 0., 0., 1.],
                position: position.to_array(),
                normal: normal.to_array(),
                uv: [(position.x + 6.) / 12., (position.z + 20.) / 24.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
        deformation: Default::default(),
    }
}

/// A uniform environment of `radiance` in every direction and at every roughness.
fn environment(radiance: f32) -> EnvironmentMap {
    // Exact for the fixture's positive powers of two.
    let half = |v: f32| ((v.log2() as i32 + 15) << 10) as u16;
    let texel = if radiance > 0. {
        [half(radiance), half(radiance), half(radiance), half(1.)]
    } else {
        [0, 0, 0, half(1.)]
    };
    let byte = (radiance.min(1.) * 255.) as u8;
    EnvironmentMap {
        panorama: image::RgbaImage::from_pixel(4, 2, image::Rgba([byte, byte, byte, 255])),
        filtered: PmremAtlas {
            width: 336,
            height: 64,
            rgba16: texel
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .cycle()
                .take(336 * 64 * 8)
                .collect(),
        },
    }
}

/// The caller's output texture.
fn target(device: &wgpu::Device, size: [u32; 2]) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("frame output"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

struct Frames {
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene: Scene,
    /// The offscreen model, which only reflections show.
    offscreen_model: InstanceId,
    renderer: Renderer,
    view: View,
    settings: Settings,
    input: FrameInput,
    output: wgpu::TextureView,
    size: [u32; 2],
}
impl Frames {
    fn new(wall_z: Option<f32>) -> Option<Self> {
        Self::with_roughness(wall_z, 0.045)
    }
    fn with_roughness(wall_z: Option<f32>, roughness: f32) -> Option<Self> {
        // An unlit offscreen model's radiance is independent of scene lighting
        // and the static wall.
        let mut offscreen_model = material([6., 6., 6., 1.], 0., 1.);
        offscreen_model.unlit = true;
        Self::with_offscreen_model(wall_z, roughness, offscreen_model)
    }
    /// A mirror at z = -4 under the camera at the origin, looking down -Z, and
    /// an `offscreen_model` behind it at z = 2 that only reflections show.
    fn with_offscreen_model(
        wall_z: Option<f32>,
        roughness: f32,
        offscreen_model: Material,
    ) -> Option<Self> {
        let scenario::rig::Gpu { device, queue } = scenario::rig::ray_gpu()?;
        let panel = |z, material| {
            quad(
                [
                    Vec3::new(-20., -20., z),
                    Vec3::new(20., -20., z),
                    Vec3::new(20., 20., z),
                    Vec3::new(-20., 20., z),
                ],
                Vec3::Z,
                material,
            )
        };
        let mut mirror = material([0.9, 0.9, 0.9, 1.], 1., roughness);
        mirror.double_sided = true;
        let mut world = Asset {
            meshes: vec![panel(-4., 0)],
            materials: vec![mirror],
            images: vec![],
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        };
        if let Some(z) = wall_z {
            world.materials.push(material([0.1, 0.1, 0.1, 1.], 0., 1.));
            world.meshes.push(panel(z, 1));
        }
        let mut scene = Scene::new(&device, &queue);
        let world = scene.add_asset(&device, &queue, world).unwrap().model;
        let shown = |model| InstanceState {
            model,
            pose: Mat4::IDENTITY,
            visible: true,
            capture_visible: true,
        };
        scene
            .add_instance(&device, &queue, shown(world), Mobility::Static)
            .unwrap();
        let offscreen_model = Asset {
            meshes: vec![panel(2., 0)],
            materials: vec![offscreen_model],
            images: vec![],
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        };
        let offscreen_model = scene
            .add_asset(&device, &queue, offscreen_model)
            .unwrap()
            .model;
        let offscreen_model = scene
            .add_instance(&device, &queue, shown(offscreen_model), Mobility::Moving)
            .unwrap();
        let mut input = FrameInput::new(Camera {
            eye: Vec3::ZERO,
            view: Mat4::IDENTITY,
            projection: perspective(1., 1., 0.1),
        });
        input.environment = sgl_3d::FrameEnvironment::Map(
            scene
                .add_environment(&device, &queue, &environment(0.25))
                .unwrap(),
        );
        // A game's Ultra: High render resources plus full SSR and world rays.
        let settings = Settings {
            screen_space_reflections: settings::ScreenSpaceReflections::Full,
            world_space_reflections: settings::WorldSpaceReflections::Moving,
            scene_resolution: settings::SceneResolution::Full,
            atmosphere: false,
            bloom: settings::Bloom::Off,
            antialiasing: settings::Antialiasing::Off,
            ..Settings::default()
        };
        let renderer = Renderer::new(&device);
        let view = View::new(
            &renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            SIZE,
            1.,
            &settings,
        )
        .unwrap();
        let output = target(&device, SIZE);
        Some(Self {
            device,
            queue,
            scene,
            offscreen_model,
            renderer,
            view,
            settings,
            input,
            output,
            size: SIZE,
        })
    }
    fn render(&mut self) -> f32 {
        for index in 0..6 {
            self.frame(index == 0);
        }
        self.reflected()
    }
    /// The last frame's mean radiance over the central receivers.
    fn reflected(&self) -> f32 {
        let pixels = self.composite();
        // Central receivers see only the mirror in primary visibility. Their
        // secondary rays head behind the camera toward the offscreen model and
        // wall.
        let mut sum = 0.;
        for y in 56..72 {
            for x in 56..72 {
                let p = pixels[(y * SIZE[0] + x) as usize];
                assert!(
                    p.iter().all(|v| v.is_finite()),
                    "nonfinite reflected radiance: {p:?}"
                );
                sum += (p[0] + p[1] + p[2]) / 3.;
            }
        }
        sum / 256.
    }
    fn frame(&mut self, camera_cut: bool) {
        let encoder = self.encode_frame(camera_cut);
        self.queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
    }
    fn encode_frame(&mut self, camera_cut: bool) -> wgpu::CommandEncoder {
        self.input.camera_cut = camera_cut;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            &mut self.scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input: &self.input,
                settings: &self.settings,
                output: ViewOutput::Texture(&self.output),
                timing: None,
            }],
        );
        encoder
    }
    /// The last frame's HDR composite.
    fn composite(&self) -> Vec<[f32; 4]> {
        self.rgba(
            self.view
                .diagnostic_target(DiagnosticTarget::Composite)
                .unwrap(),
        )
    }
    fn history() -> Option<Self> {
        let mut frames = Self::with_roughness(None, 0.12)?;
        frames.move_offscreen_model(0.);
        Some(frames)
    }
    fn move_offscreen_model(&mut self, x: f32) {
        self.pose_offscreen_model(
            Mat4::from_translation(Vec3::new(x, 0., 0.))
                * Mat4::from_scale(Vec3::new(0.04, 0.04, 1.)),
        );
    }
    fn pose_offscreen_model(&mut self, pose: Mat4) {
        let state = InstanceState {
            pose,
            ..*self.scene.instance(self.offscreen_model).unwrap()
        };
        self.scene
            .set_instance(&self.queue, self.offscreen_model, state)
            .unwrap();
    }
    fn move_camera(&mut self, x: f32) {
        let eye = Vec3::new(x, 0., 0.);
        self.input.camera.eye = eye;
        self.input.camera.view = camera::rh::view::look_at_mat4(eye, eye - Vec3::Z, Vec3::Y);
    }
    fn resize(&mut self, size: [u32; 2]) {
        self.size = size;
        self.input.camera.projection = perspective(1., size[0] as f32 / size[1] as f32, 0.1);
        self.view.resize(&self.device, size, 1., &self.settings);
        self.output = target(&self.device, size);
    }
    /// Texels of an RGBA16F target, row-major.
    fn rgba(&self, view: &wgpu::TextureView) -> Vec<[f32; 4]> {
        let texture = view.texture();
        let [width, height] = self.size;
        let row = (width * 8).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite readback"),
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = buffer.get_mapped_range(..).unwrap();
        mapped
            .chunks(row as usize)
            .flat_map(|line| line[..(width * 8) as usize].chunks_exact(8))
            .map(|texel| std::array::from_fn(|c| half(&texel[c * 2..c * 2 + 2])))
            .collect()
    }
}
fn half(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = if bits & 0x8000 == 0 { 1. } else { -1. };
    let exponent = i32::from((bits >> 10) & 31);
    let fraction = f32::from(bits & 1023);
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0. => f32::INFINITY,
        31 => f32::NAN,
        _ => (1. + fraction / 1024.) * 2f32.powi(exponent - 15),
    }
}

// Defect: world-space ray hits shade without the scene's lights (their list
// empty or unbound). Independent signal: a diffuse-only point light adds
// nothing to the metal mirror itself, so it can reach the composite only
// through the mirror's ray hits on the moving offscreen model that only
// reflections show.
#[test]
fn ray_hits_on_a_moving_instance_take_scene_lights() {
    let Some(mut frames) =
        Frames::with_offscreen_model(None, 0.045, material([0.9, 0.9, 0.9, 1.], 0., 1.))
    else {
        return;
    };
    let dark = frames.render();
    frames
        .scene
        .add_light(
            &frames.device,
            &frames.queue,
            sgl_3d::Light {
                position: Vec3::new(0., 0., 1.),
                shape: sgl_3d::LightShape::Point {
                    radius: sgl_3d::LightShape::DEFAULT_RADIUS,
                },
                color: [1.; 3],
                intensity: 20.,
                range: 4.,
                specular: 0.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let lit = frames.render();
    eprintln!("world ray hits: without the light {dark}, with it {lit}");
    assert!(
        lit > dark + 0.5,
        "the offscreen model's reflection took no light: {lit} vs {dark}"
    );
}

// Defect: dropping static instances before intersection reflects the
// offscreen model through an opaque wall. Independent signal: GPU HDR radiance
// must return to the same scene's normal fallback when a wall lies between
// mirror and offscreen model; a wall beyond the offscreen model must preserve
// it. Shader/type checks cannot detect this scene-visibility error. Executes
// production world trace and composition.
#[test]
fn opaque_static_geometry_blocks_offscreen_model_in_ultra() {
    let Some(mut clear) = Frames::new(None) else {
        return;
    };
    let clear_ray = clear.render();
    clear.settings.world_space_reflections = settings::WorldSpaceReflections::Off;
    let fallback = clear.render();
    let mut blocked = Frames::new(Some(1.)).unwrap();
    let blocked_ray = blocked.render();
    blocked.settings.world_space_reflections = settings::WorldSpaceReflections::Off;
    let blocked_fallback = blocked.render();
    let mut behind = Frames::new(Some(3.)).unwrap();
    let behind_ray = behind.render();
    eprintln!(
        "Ultra world rays: clear={clear_ray}, fallback={fallback}, blocked={blocked_ray}, blocked_fallback={blocked_fallback}, wall_behind_offscreen_model={behind_ray}"
    );
    assert!(
        clear_ray > fallback + 1.,
        "unobstructed moving object must supply reflected radiance"
    );
    assert!(
        (blocked_ray - blocked_fallback).abs() < 0.01,
        "static closest hit must retain normal fallback: {blocked_ray} versus {blocked_fallback}"
    );
    assert!(
        (behind_ray - clear_ray).abs() < 0.01,
        "a wall beyond the offscreen model must not suppress the nearer moving hit"
    );
}

// Defect: world-space ray hits shade with the sky alone, or the trace binds an
// empty probe collection, so a reflected moving object inside a probe shows sky
// specular where probe captures take the probe's; or the hit looks up the wrong
// cell of the probe grid (transposed axes, a wrong stride). Independent signal:
// a probe whose influence holds the lit metal offscreen model and no receiver
// leaves the composite unchanged with world rays off, and with them on the
// reflected offscreen model takes its radiance (16 times the sky's); a second
// probe far from the scene changes nothing the rays see. Executes the
// production world trace and composition.
#[test]
fn ray_hits_take_installed_probe_specular() {
    let Some(mut frames) = Frames::with_offscreen_model(None, 0.045, material([1.; 4], 1., 0.5))
    else {
        return;
    };
    let sky_ray = frames.render();
    frames.settings.world_space_reflections = settings::WorldSpaceReflections::Off;
    let sky_fallback = frames.render();
    let face = 64usize;
    // Radiance four (binary16 0x4400) in every direction and at every level.
    let texels = [0x4400u16, 0x4400, 0x4400, 0x3c00]
        .into_iter()
        .cycle()
        .take((0..7).map(|mip| 6 * (face >> mip).pow(2) * 4).sum())
        .collect();
    let probe = sgl_3d::BakedSpecularProbe {
        center: Vec3::new(0., 0., 2.),
        world_to_local: Mat4::IDENTITY,
        // The offscreen model's plane, behind the camera; the mirror is at z = -4.
        influence: sgl_3d::SpecularProbeBox {
            min: Vec3::new(-30., -30., 1.),
            max: Vec3::new(30., 30., 3.),
        },
        blend: Vec3::ZERO,
        proxy: None,
        radiance: sgl_3d::SpecularProbeRadiance {
            face_size: face as u32,
            texels: sgl_3d::SpecularProbeTexels::Rgba16Float(texels),
        },
    };
    frames
        .scene
        .set_baked_specular_probes(&frames.device, &frames.queue, std::slice::from_ref(&probe))
        .unwrap();
    let probe_fallback = frames.render();
    frames.settings.world_space_reflections = settings::WorldSpaceReflections::Moving;
    let probe_ray = frames.render();
    // Far off on all three axes, it makes the grid's axes unequal and puts the
    // offscreen model's cell at different coordinates on each, so a transposed
    // or mis-strided lookup reads a cell that does not list the first probe.
    let far = sgl_3d::BakedSpecularProbe {
        center: Vec3::new(-205., 105., -90.),
        influence: sgl_3d::SpecularProbeBox {
            min: Vec3::new(-210., 100., -95.),
            max: Vec3::new(-200., 110., -85.),
        },
        ..probe.clone()
    };
    frames
        .scene
        .set_baked_specular_probes(&frames.device, &frames.queue, &[probe, far])
        .unwrap();
    let two_probe_ray = frames.render();
    eprintln!(
        "Ray hit environment: sky={sky_ray}, probe={probe_ray}, with a far probe={two_probe_ray}, fallback without probe={sky_fallback}, with probe={probe_fallback}"
    );
    assert!(
        (probe_fallback - sky_fallback).abs() < 0.01,
        "the probe must hold no receiver: {probe_fallback} versus {sky_fallback}"
    );
    assert!(
        probe_ray > sky_ray + 1.,
        "a ray hit inside a probe must take its specular: {probe_ray} versus {sky_ray}"
    );
    assert_eq!(
        two_probe_ray, probe_ray,
        "a probe far from every hit must not change the hits' specular"
    );
}

fn max_difference(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| a[..3].iter().zip(&b[..3]))
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0., f32::max)
}

// Defect: old world histories survive discontinuities although motion vectors
// describe only the preceding frame. Independent oracle: a new effect rendering
// the same scene. The glossy reflected model's edges make stale accumulation
// observable in actual HDR output, beyond shader/type validation. A frame
// rendered and not finished is no discontinuity: see
// `world_reflections_keep_their_history_across_an_unfinished_frame`.
#[test]
fn world_history_restarts_after_discontinuities() {
    let mut failed = Vec::new();
    for transition in ["camera cut", "SSR off", "world off", "resize"] {
        let Some(mut dirty) = Frames::history() else {
            return;
        };
        for i in 0..8 {
            dirty.frame(i == 0);
        }
        let mut fresh = Frames::history().unwrap();
        dirty.move_offscreen_model(0.3);
        fresh.move_offscreen_model(0.3);
        dirty.move_camera(0.15);
        fresh.move_camera(0.15);
        match transition {
            "SSR off" => {
                dirty.settings.screen_space_reflections = settings::ScreenSpaceReflections::Off;
                dirty.frame(false);
                dirty.frame(false);
                dirty.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
            }
            "world off" => {
                dirty.settings.world_space_reflections = settings::WorldSpaceReflections::Off;
                dirty.frame(false);
                dirty.settings.world_space_reflections = settings::WorldSpaceReflections::Moving;
            }
            "resize" => {
                dirty.resize([144, 112]);
                fresh.resize([144, 112]);
            }
            _ => {}
        }
        dirty.frame(transition == "camera cut");
        fresh.frame(true);
        let difference = max_difference(&dirty.composite(), &fresh.composite());
        eprintln!("World history {transition}: max HDR difference from new effect={difference}");
        if difference >= 0.001 {
            failed.push((transition, difference));
        }
    }
    assert!(
        failed.is_empty(),
        "world history survived discontinuities: {failed:?}"
    );
}

// Reusing the last mode's jitter sequence or radiance leaves a different
// glossy edge than a camera cut at the same pose. Exercise both directions
// and a hardware toggle that keeps the same reach.
#[test]
fn world_history_restarts_when_ray_sources_change() {
    use settings::WorldSpaceReflections::{All, Moving};
    let Some(mut frames) = Frames::history() else {
        return;
    };
    let switches: &[_] = if frames
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        &[(true, All), (false, All), (true, All), (true, Moving)]
    } else {
        &[(false, All), (false, Moving)]
    };
    frames.settings.hardware_ray_tracing = true;
    for &(hardware, reach) in switches {
        for _ in 0..5 {
            frames.frame(false);
        }
        frames.settings.hardware_ray_tracing = hardware;
        frames.settings.world_space_reflections = reach;
        frames.frame(false);
        let switched = frames.composite();
        frames.frame(true);
        let difference = max_difference(&switched, &frames.composite());
        assert!(
            difference < 0.001,
            "{reach:?}, hardware {hardware}: switched vs cut={difference}"
        );
    }
}

// Plausible defects (B-4 of the 2026-11-18 history audit, R-27): a frame
// rendered and not finished, its encoder dropped or its commands submitted,
// restarts the world rays' history, leaves its own as the next frame's
// history, or the frame rendered again writes the half its history is in.
// The oracle is equivalence: while the camera and the reflected model move,
// a run with an unfinished attempt from a camera a metre aside equals
// exactly the run without it, in the HDR composite of the frame rendered
// again and the two after.
#[test]
fn world_reflections_keep_their_history_across_an_unfinished_frame() {
    let run = |attempt: Option<bool>| {
        let mut frames = Frames::history()?;
        frames.settings.hardware_ray_tracing = true;
        frames.settings.world_space_reflections = settings::WorldSpaceReflections::All;
        let mut composites = Vec::new();
        for frame in 0..11 {
            let x = 0.02 * frame as f32;
            frames.move_offscreen_model(x);
            if frame == 8
                && let Some(submitted) = attempt
            {
                frames.move_camera(x + 1.);
                frames.settings.world_space_reflections = settings::WorldSpaceReflections::Moving;
                let encoder = frames.encode_frame(false);
                frames.settings.world_space_reflections = settings::WorldSpaceReflections::All;
                if submitted {
                    frames.queue.submit([encoder.finish()]);
                }
            }
            frames.move_camera(x);
            frames.frame(frame == 0);
            if frame >= 8 {
                composites.push(frames.composite());
            }
        }
        Some(composites)
    };
    let Some(plain) = run(None) else { return };
    for submitted in [false, true] {
        let attempted = run(Some(submitted)).unwrap();
        for (frame, (plain, attempted)) in plain.iter().zip(&attempted).enumerate() {
            let difference = max_difference(plain, attempted);
            assert_eq!(
                difference, 0.,
                "frame {frame} from the unfinished attempt (submitted: {submitted}) differs from the run without it by {difference}"
            );
        }
    }
}

// Defect: after a resize, a world reflection pass keeps a group that binds
// a target from before it, on either side of the history pair. Independent
// oracle: a new effect at the new size, frame by frame while the history
// pair alternates.
#[test]
fn world_frames_after_a_resize_equal_a_new_effect() {
    let Some(mut resized) = Frames::history() else {
        return;
    };
    resized.settings.hardware_ray_tracing = true;
    resized.settings.world_space_reflections = settings::WorldSpaceReflections::All;
    for i in 0..8 {
        resized.frame(i == 0);
    }
    let mut fresh = Frames::history().unwrap();
    fresh.settings = resized.settings;
    let size = [144, 112];
    resized.resize(size);
    fresh.resize(size);
    for frame in 0..3 {
        resized.frame(false);
        fresh.frame(frame == 0);
        let difference = max_difference(&resized.composite(), &fresh.composite());
        eprintln!(
            "World frame {frame} after a resize: max HDR difference from new effect={difference}"
        );
        assert!(
            difference < 0.001,
            "frame {frame} after the resize differs from a new effect by {difference}"
        );
    }
}

#[test]
fn consecutive_world_frames_keep_accumulation() {
    let Some(mut accumulated) = Frames::history() else {
        return;
    };
    for i in 0..8 {
        accumulated.frame(i == 0);
    }
    let mut fresh = Frames::history().unwrap();
    fresh.frame(true);
    let difference = max_difference(&accumulated.composite(), &fresh.composite());
    eprintln!("World consecutive history: max HDR difference from new effect={difference}");
    assert!(
        difference > 0.01,
        "consecutive frames must retain progressive sampling and accumulation"
    );
}

// Defect: a frame with world rays traces the ray instances an earlier frame
// uploaded, or none, so after a frame without world rays its rays find a
// moving object where it was, or nowhere. Independent signal: the unlit
// offscreen model (radiance 6 against a 0.25 sky) raises the central
// receivers' reflected radiance only where their rays hit it. Moved into their
// rays from beyond every one of them, during a frame without world rays, it
// must show in the next frame with them. Executes the production prepare
// upload, world trace and composition.
#[test]
fn world_rays_trace_poses_moved_while_they_were_off() {
    let Some(mut frames) = Frames::new(None) else {
        return;
    };
    frames.pose_offscreen_model(Mat4::from_translation(Vec3::X * 100.));
    let aside = frames.render();
    frames.settings.world_space_reflections = settings::WorldSpaceReflections::Off;
    frames.frame(false);
    frames.pose_offscreen_model(Mat4::IDENTITY);
    frames.settings.world_space_reflections = settings::WorldSpaceReflections::Moving;
    frames.frame(false);
    let moved = frames.reflected();
    eprintln!(
        "World rays after a frame without them: offscreen model aside={aside}, moved into view={moved}"
    );
    assert!(
        moved > aside + 1.,
        "the first world frame must trace the offscreen model where it now is: {moved} versus {aside}"
    );
}

fn box_meshes(min: Vec3, max: Vec3, material: usize) -> Vec<CpuMesh> {
    let [x0, y0, z0] = min.to_array();
    let [x1, y1, z1] = max.to_array();
    vec![
        // +Y top
        quad(
            [
                Vec3::new(x0, y1, z1),
                Vec3::new(x1, y1, z1),
                Vec3::new(x1, y1, z0),
                Vec3::new(x0, y1, z0),
            ],
            Vec3::Y,
            material,
        ),
        // -Y bottom
        quad(
            [
                Vec3::new(x0, y0, z0),
                Vec3::new(x1, y0, z0),
                Vec3::new(x1, y0, z1),
                Vec3::new(x0, y0, z1),
            ],
            Vec3::NEG_Y,
            material,
        ),
        // +X right
        quad(
            [
                Vec3::new(x1, y0, z1),
                Vec3::new(x1, y0, z0),
                Vec3::new(x1, y1, z0),
                Vec3::new(x1, y1, z1),
            ],
            Vec3::X,
            material,
        ),
        // -X left
        quad(
            [
                Vec3::new(x0, y0, z0),
                Vec3::new(x0, y0, z1),
                Vec3::new(x0, y1, z1),
                Vec3::new(x0, y1, z0),
            ],
            Vec3::NEG_X,
            material,
        ),
        // +Z front
        quad(
            [
                Vec3::new(x0, y0, z1),
                Vec3::new(x1, y0, z1),
                Vec3::new(x1, y1, z1),
                Vec3::new(x0, y1, z1),
            ],
            Vec3::Z,
            material,
        ),
        // -Z back
        quad(
            [
                Vec3::new(x1, y0, z0),
                Vec3::new(x0, y0, z0),
                Vec3::new(x0, y1, z0),
                Vec3::new(x1, y1, z0),
            ],
            Vec3::NEG_Z,
            material,
        ),
    ]
}

fn read_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    size: [u32; 2],
) -> Vec<[f32; 4]> {
    let texture = view.texture();
    let [width, height] = size;
    let row = (width * 8).div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba16f readback"),
        size: u64::from(row * height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = buffer.get_mapped_range(..).unwrap();
    mapped
        .chunks(row as usize)
        .flat_map(|line| line[..(width * 8) as usize].chunks_exact(8))
        .map(|texel| std::array::from_fn(|c| half(&texel[c * 2..c * 2 + 2])))
        .collect()
}

fn read_rgba32f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    size: [u32; 2],
) -> Vec<[f32; 4]> {
    let texture = view.texture();
    let [width, height] = size;
    let row = (width * 16).div_ceil(256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba32f readback"),
        size: u64::from(row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.get_mapped_range(..).unwrap();
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let start = (y * row) as usize;
        for texel in bytes[start..start + (width * 16) as usize].chunks_exact(16) {
            pixels.push(std::array::from_fn(|c| {
                f32::from_le_bytes(texel[c * 4..c * 4 + 4].try_into().unwrap())
            }));
        }
    }
    pixels
}

// Regression for #1049: a thin elevated road deck suspended above a dark ground
// plane and straddled by a 4x2x4 m DDGI lattice (probes below the deck at y=0
// and above at y=2) under a bright sky environment. Below-deck probes see the
// dark deck underside straight up and open distance sideways past the 5 m deck
// edges (high depth variance), which previously gave them ~41% weight and
// darkened the road's reflected sky in visible patches across Off, Moving and
// All. Oracle: equivalence against the same deck with DynamicGiQuality::Off
// (unoccluded sky reflection) and direct DynamicGiLight sky_visibility > 0.92
// uniformly across the deck.
#[test]
fn an_elevated_road_above_below_deck_probes_reflects_a_uniform_open_sky() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut glossy_deck = material([0.85, 0.85, 0.85, 1.], 1., 0.08);
    glossy_deck.double_sided = false;
    let mut black_ground = material([0., 0., 0., 1.], 0., 1.);
    black_ground.double_sided = false;

    let mut meshes = box_meshes(Vec3::new(-60., -1.4, -60.), Vec3::new(60., -1.0, 60.), 1);
    meshes.extend(box_meshes(
        Vec3::new(-2.5, 0.8, -28.),
        Vec3::new(2.5, 1.0, 8.),
        0,
    ));
    let world = Asset {
        meshes,
        materials: vec![glossy_deck, black_ground],
        images: vec![],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let mut scene = Scene::new(&device, &queue);
    let ids = scene.add_asset(&device, &queue, world).unwrap();
    let deck_material = ids.materials[0];
    let model = ids.model;
    scene
        .add_instance(&device, &queue, InstanceState::new(model), Mobility::Static)
        .unwrap();
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[sgl_3d::DynamicGiVolume {
                origin: Vec3::new(-4., 0., -20.),
                spacing: Vec3::new(4., 2., 4.),
                probes: [3, 2, 7],
            }],
        )
        .unwrap();

    let eye = Vec3::new(0., 2.2, 3.0);
    let mut input = FrameInput::new(Camera {
        eye,
        view: camera::rh::view::look_at_mat4(eye, Vec3::new(0., 0.8, -10.), Vec3::Y),
        projection: perspective(0.8, 1., 0.1),
    });
    let sky = scene
        .add_environment(&device, &queue, &environment(1.))
        .unwrap();
    input.environment = sgl_3d::FrameEnvironment::Map(sky);
    input.backdrop = sgl_3d::Backdrop::Color([0.; 3]);
    input.diffuse_environment.intensity = 0.;
    input.hemisphere_light.intensity = 0.;
    input.reflection_environment.intensity = 1.;

    let base_settings = Settings {
        screen_space_reflections: settings::ScreenSpaceReflections::Full,
        scene_resolution: settings::SceneResolution::Full,
        ambient_occlusion: settings::AmbientOcclusionQuality::High,
        atmosphere: false,
        bloom: settings::Bloom::Off,
        antialiasing: settings::Antialiasing::Off,
        ..Settings::default()
    };
    let mut renderer = Renderer::new(&device);
    let output = target(&device, SIZE);
    let mut view = View::new(
        &renderer,
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &base_settings,
    )
    .unwrap();

    let mut sample_deck = |scene: &mut Scene,
                           view: &mut View,
                           dynamic_gi: settings::DynamicGiQuality,
                           reach: settings::WorldSpaceReflections|
     -> (Vec<f32>, Vec<f32>) {
        let mut settings = Settings {
            dynamic_gi,
            world_space_reflections: reach,
            ..base_settings
        };
        settings.diagnostics.capture_dynamic_gi_light =
            dynamic_gi != settings::DynamicGiQuality::Off;
        for frame in 0..6 {
            input.camera_cut = frame == 0;
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                scene,
                &mut [ViewFrame {
                    view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(&output),
                    timing: None,
                }],
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(scene);
        }
        let hdr = read_rgba16f(
            &device,
            &queue,
            view.diagnostic_target(DiagnosticTarget::Composite).unwrap(),
            SIZE,
        );
        let gi_sky = view
            .diagnostic_target(DiagnosticTarget::DynamicGiLight)
            .map(|t| read_rgba32f(&device, &queue, t, SIZE));
        // Central lane of the elevated road from z ≈ -3 to z ≈ -15 (spanning
        // directly over and midway between the y=0 below-deck probes).
        let mut radiances = Vec::new();
        let mut visibilities = Vec::new();
        for y in 66..112 {
            for x in 54..74 {
                let idx = (y * SIZE[0] + x) as usize;
                let p = hdr[idx];
                radiances.push((p[0] + p[1] + p[2]) / 3.);
                if let Some(gi) = &gi_sky {
                    visibilities.push(gi[idx][3]);
                }
            }
        }
        (radiances, visibilities)
    };

    let (control, _) = sample_deck(
        &mut scene,
        &mut view,
        settings::DynamicGiQuality::Off,
        settings::WorldSpaceReflections::Off,
    );
    assert!(
        control.iter().all(|&c| c > 0.7),
        "control road must reflect the bright open sky: min={}",
        control.iter().copied().fold(f32::INFINITY, f32::min)
    );
    // XeGTAO must compute and keep bent normals even when DynamicGiQuality::Off
    // (`Effective::deferred_gi == false`) so `SpecularAO_Cones` runs on every AO view.
    let ao_words = sgl_3d::diagnostics::read(
        &device,
        &queue,
        view.diagnostic_target(DiagnosticTarget::AmbientOcclusion)
            .unwrap()
            .texture(),
        4,
    );
    let center_idx = (88 * SIZE[0] + 64) as usize * 4;
    let center_word = u32::from_le_bytes(ao_words[center_idx..center_idx + 4].try_into().unwrap());
    assert_ne!(
        center_word & 0x00ff_0000,
        0x0080_0000,
        "AO view without deferred_gi omitted XeGTAO bent normals: {center_word:#010x}"
    );

    for reach in [
        settings::WorldSpaceReflections::Off,
        settings::WorldSpaceReflections::Moving,
        settings::WorldSpaceReflections::All,
    ] {
        let (lit, sky_vis) = sample_deck(
            &mut scene,
            &mut view,
            settings::DynamicGiQuality::High,
            reach,
        );
        let min_sky = sky_vis.iter().copied().fold(f32::INFINITY, f32::min);
        let max_sky = sky_vis.iter().copied().fold(0f32, f32::max);
        let ratios: Vec<f32> = lit.iter().zip(&control).map(|(&l, &c)| l / c).collect();
        let min_ratio = ratios.iter().copied().fold(f32::INFINITY, f32::min);
        let max_ratio = ratios.iter().copied().fold(0f32, f32::max);
        eprintln!(
            "Elevated road ({reach:?}): sky_visibility=[{min_sky:.4}, {max_sky:.4}], reflected/open=[{min_ratio:.4}, {max_ratio:.4}]"
        );
        assert!(
            min_sky > 0.92 && (max_sky - min_sky) < 0.08,
            "{reach:?}: below-deck probes darkened or patched upper-deck sky_visibility: [{min_sky}, {max_sky}]"
        );
        let floor = if reach == settings::WorldSpaceReflections::All {
            0.97
        } else {
            0.90
        };
        assert!(
            min_ratio > floor && (max_ratio - min_ratio) < 0.08,
            "{reach:?}: reflected sky darkened or patched along the elevated road: ratio range [{min_ratio}, {max_ratio}]"
        );
    }

    // Escaped sky rays under WorldSpaceReflections::All must scale by the
    // receiver's `SurfaceMaterial::environment_scale`, matching Off/Moving.
    let mut scaled = scene.material(deck_material).unwrap();
    scaled.environment_scale = 0.25;
    scene.set_material(&queue, deck_material, scaled).unwrap();
    let (scaled_all, _) = sample_deck(
        &mut scene,
        &mut view,
        settings::DynamicGiQuality::High,
        settings::WorldSpaceReflections::All,
    );
    let mean_control = control.iter().sum::<f32>() / control.len() as f32;
    let mean_scaled = scaled_all.iter().sum::<f32>() / scaled_all.len() as f32;
    assert!(
        (mean_scaled / mean_control - 0.25).abs() < 0.04,
        "All escaped sky rays ignored SurfaceMaterial::environment_scale: {mean_scaled} vs 0.25 * {mean_control}"
    );
}

// Regression for #1049: inside a covered tunnel with DDGI probes both inside
// and outside the roof and walls, sky-specular darkening must be preserved
// deep inside the tunnel (where reflected rays strike the dark ceiling) across
// Off, Moving and All, while under All reflected rays from the tunnel floor
// that aim out through the open portal escape the scene and resolve the bright
// sky directly.
#[test]
fn a_covered_tunnel_darkens_sky_specular_while_all_resolves_its_open_portal() {
    let Some((device, queue)) = device() else {
        return;
    };
    // Glossy dielectric road surface (F0 = 0.04, black diffuse so all HDR colour
    // comes from reflected sky).
    let mut glossy_floor = material([0., 0., 0., 1.], 0., 0.06);
    glossy_floor.double_sided = false;
    let mut black_shell = material([0., 0., 0., 1.], 0., 1.);
    black_shell.double_sided = false;

    // Glossy floor z in [-36, 12]; 40 m covered tunnel shell over z in [-28, 12]
    // (roof y in [2.4, 2.8], walls x = ±2.4, back wall z = 12), open portal at z = -28.
    let mut meshes = box_meshes(Vec3::new(-2.6, -0.4, -36.), Vec3::new(2.6, 0.0, 12.), 0);
    meshes.extend(box_meshes(
        Vec3::new(-2.6, 2.4, -28.),
        Vec3::new(2.6, 2.8, 12.),
        1,
    ));
    meshes.extend(box_meshes(
        Vec3::new(-2.6, 0.0, -28.),
        Vec3::new(-2.2, 2.8, 12.),
        1,
    ));
    meshes.extend(box_meshes(
        Vec3::new(2.2, 0.0, -28.),
        Vec3::new(2.6, 2.8, 12.),
        1,
    ));
    meshes.extend(box_meshes(
        Vec3::new(-2.6, 0.0, 11.6),
        Vec3::new(2.6, 2.8, 12.0),
        1,
    ));

    let world = Asset {
        meshes,
        materials: vec![glossy_floor, black_shell],
        images: vec![],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let mut scene = Scene::new(&device, &queue);
    let ids = scene.add_asset(&device, &queue, world).unwrap();
    let model = ids.model;
    scene
        .add_instance(&device, &queue, InstanceState::new(model), Mobility::Static)
        .unwrap();
    // Probes below the floor (y=-1.0), inside the tunnel (x=0, y=1.2, z=-24..8),
    // and outside the roof, walls and portal (x=±4, y=3.4, z=-32), keeping the
    // y=0 floor strictly inside the volume (share = 1).
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[sgl_3d::DynamicGiVolume {
                origin: Vec3::new(-4., -1.0, -32.),
                spacing: Vec3::new(4., 2.2, 8.),
                probes: [3, 3, 6],
            }],
        )
        .unwrap();

    let deep_eye = Vec3::new(0., 1.2, 6.0);
    let portal_eye = Vec3::new(0., 1.2, -18.0);
    let make_camera = |eye: Vec3| Camera {
        eye,
        // Pitched down (-16.7 deg, fov_y 0.55) so the y=2.4 ceiling lies
        // off-screen above the frustum (SSR misses on the floor); central rows
        // hit floor 4 m ahead of `eye` (z = +2.0 deep inside, or z = -22.0
        // where reflected rays exit the z = -28 portal at y = 1.8 m < 2.4 m).
        view: camera::rh::view::look_at_mat4(eye, eye + Vec3::new(0., -1.2, -4.0), Vec3::Y),
        projection: perspective(0.55, 1., 0.1),
    };
    let mut input = FrameInput::new(make_camera(deep_eye));
    let sky = scene
        .add_environment(&device, &queue, &environment(1.))
        .unwrap();
    input.environment = sgl_3d::FrameEnvironment::Map(sky);
    input.backdrop = sgl_3d::Backdrop::Color([0.; 3]);
    input.diffuse_environment.intensity = 0.;
    input.hemisphere_light.intensity = 0.;
    input.reflection_environment.intensity = 1.;

    let base_settings = Settings {
        screen_space_reflections: settings::ScreenSpaceReflections::Full,
        scene_resolution: settings::SceneResolution::Full,
        ambient_occlusion: settings::AmbientOcclusionQuality::Off,
        atmosphere: false,
        bloom: settings::Bloom::Off,
        antialiasing: settings::Antialiasing::Off,
        ..Settings::default()
    };
    let mut renderer = Renderer::new(&device);
    let output = target(&device, SIZE);
    let mut view = View::new(
        &renderer,
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &base_settings,
    )
    .unwrap();

    let mut measure = |eye: Vec3,
                       dynamic_gi: settings::DynamicGiQuality,
                       reach: settings::WorldSpaceReflections|
     -> f32 {
        input.camera = make_camera(eye);
        let settings = Settings {
            dynamic_gi,
            world_space_reflections: reach,
            ..base_settings
        };
        for frame in 0..5 {
            input.camera_cut = frame == 0;
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(&output),
                    timing: None,
                }],
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
        }
        let hdr = read_rgba16f(
            &device,
            &queue,
            view.diagnostic_target(DiagnosticTarget::Composite).unwrap(),
            SIZE,
        );
        let mut sum = 0.;
        let mut count = 0u32;
        for y in 56..72 {
            for x in 56..72 {
                let p = hdr[(y * SIZE[0] + x) as usize];
                sum += (p[0] + p[1] + p[2]) / 3.;
                count += 1;
            }
        }
        sum / count as f32
    };

    let open_floor = measure(
        deep_eye,
        settings::DynamicGiQuality::Off,
        settings::WorldSpaceReflections::Off,
    );
    assert!(
        open_floor > 0.05,
        "without GI or world rays, dielectric floor Fresnel must reflect the sky: {open_floor}"
    );

    for reach in [
        settings::WorldSpaceReflections::Off,
        settings::WorldSpaceReflections::Moving,
        settings::WorldSpaceReflections::All,
    ] {
        let interior = measure(deep_eye, settings::DynamicGiQuality::High, reach);
        eprintln!("Covered tunnel ({reach:?}): deep interior={interior:.5} (open {open_floor:.5})");
        assert!(
            interior < open_floor * 0.2,
            "{reach:?}: deep interior floor must stay darkened by the covered tunnel: {interior} vs open {open_floor}"
        );
    }
    let portal_all = measure(
        portal_eye,
        settings::DynamicGiQuality::High,
        settings::WorldSpaceReflections::All,
    );
    let interior_all = measure(
        deep_eye,
        settings::DynamicGiQuality::High,
        settings::WorldSpaceReflections::All,
    );
    eprintln!(
        "Covered tunnel portal (All): portal-aimed={portal_all:.5} (open {open_floor:.5}, deep interior={interior_all:.5})"
    );
    assert!(
        portal_all > open_floor * 0.85 && portal_all > interior_all * 5.,
        "All: floor aiming out through the open tunnel portal must resolve bright sky: portal={portal_all} vs open={open_floor}, interior={interior_all}"
    );
}
