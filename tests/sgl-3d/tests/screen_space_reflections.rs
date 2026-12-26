//! Crystal and Velvet SSR through SGL3D's public Scene and Renderer API.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use sgl_3d::glam::camera;
use sgl_3d::{
    Backdrop, Camera, FrameInput, InstanceState, Mobility, ModelId, Renderer, Scene,
    SpecularProbeTexels, View, ViewFrame, ViewOutput,
    asset::{Asset, CpuMesh, Material, MaterialTexture, Vertex},
    diagnostics::DiagnosticTarget,
    environment::{EnvironmentMap, PmremAtlas},
    glam::{Mat4, Vec2, Vec3},
    perspective,
    settings::{self, Settings},
};

// DiligentFX's hit validation (ValidateHit, SSR_ComputeIntersection.fx)
// accepts a hit within 2.5 % of its view depth of the surface it lands on, so
// it needs a realistic pixel footprint.
const SIZE: [u32; 2] = [480, 320];

/// A device, or `None` after printing why. `SGL_REQUIRE_GPU` turns the skip
/// into a failure.
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    device_with_fsr(false)
}

fn device_with_fsr(fsr: bool) -> Option<(wgpu::Device, wgpu::Queue)> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    let result = pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())
        .and_then(|adapter| {
            let required_features = if fsr {
                sgl_3d::graphics_device::features(&adapter)
                    | sgl_3d::graphics_device::fsr_features(&adapter)
            } else {
                wgpu::Features::empty()
            };
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features,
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

/// A floor at y=-1 and, unless `panel` is zero, an unlit panel of that
/// radiance standing on it.
fn world(floor: Material, panel: f32) -> Asset {
    let [a, b, c, d] =
        [(-6., 4.), (6., 4.), (6., -20.), (-6., -20.)].map(|(x, z)| Vec3::new(x, -1., z));
    let mut asset = Asset {
        meshes: vec![quad([a, b, c, d], Vec3::Y, 0)],
        materials: vec![floor],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    if panel > 0. {
        let mut glow = material([panel, panel, panel, 1.], 0., 1.);
        glow.unlit = true;
        asset.materials.push(glow);
        let [e, f, g, h] =
            [(-1., -1.), (1., -1.), (1., 0.2), (-1., 0.2)].map(|(x, y)| Vec3::new(x, y, -6.));
        asset.meshes.push(quad([e, f, g, h], Vec3::Z, 1));
    }
    asset
}

fn smooth_metal() -> Material {
    material([0.9, 0.9, 0.9, 1.], 1., 0.05)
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

struct Frames {
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene: Scene,
    /// The world, a static instance's model.
    world: ModelId,
    /// The models the caller places.
    models: Vec<ModelId>,
    renderer: Renderer,
    view: View,
    settings: Settings,
    input: FrameInput,
    output: wgpu::TextureView,
    size: [u32; 2],
}

/// `model` at the identity pose, shown everywhere.
fn shown(model: ModelId) -> InstanceState {
    InstanceState {
        model,
        pose: Mat4::IDENTITY,
        visible: true,
        capture_visible: true,
    }
}

impl Frames {
    fn new(world: Asset, environment: EnvironmentMap, ssr: bool, size: [u32; 2]) -> Option<Self> {
        Self::with_models(world, vec![], environment, ssr, size)
    }

    /// With `models` added, for the caller to place.
    fn with_models(
        world: Asset,
        models: Vec<Asset>,
        environment: EnvironmentMap,
        ssr: bool,
        size: [u32; 2],
    ) -> Option<Self> {
        Self::with_models_device(device()?, world, models, environment, ssr, size)
    }

    fn with_models_fsr(
        world: Asset,
        models: Vec<Asset>,
        environment: EnvironmentMap,
        ssr: bool,
        size: [u32; 2],
    ) -> Option<Self> {
        Self::with_models_device(
            device_with_fsr(true)?,
            world,
            models,
            environment,
            ssr,
            size,
        )
    }

    fn with_models_device(
        (device, queue): (wgpu::Device, wgpu::Queue),
        world: Asset,
        models: Vec<Asset>,
        environment: EnvironmentMap,
        ssr: bool,
        size: [u32; 2],
    ) -> Option<Self> {
        let mut scene = Scene::new(&device, &queue);
        let world = scene.add_asset(&device, &queue, world).unwrap().model;
        scene
            .add_instance(&device, &queue, shown(world), Mobility::Static)
            .unwrap();
        let models = models
            .into_iter()
            .map(|model| scene.add_asset(&device, &queue, model).unwrap().model)
            .collect();
        let eye = Vec3::new(0., 0.2, 2.);
        let mut input = FrameInput::new(Camera {
            eye,
            view: camera::rh::view::look_at_mat4(eye, Vec3::new(0., -0.6, -6.), Vec3::Y),
            projection: perspective(1., size[0] as f32 / size[1] as f32, 0.1),
        });
        input.backdrop = Backdrop::Color([0.; 3]);
        input.environment = sgl_3d::FrameEnvironment::Map(
            scene
                .add_environment(&device, &queue, &environment)
                .unwrap(),
        );
        let settings = Settings {
            scene_resolution: settings::SceneResolution::Full,
            atmosphere: false,
            bloom: settings::Bloom::Off,
            screen_space_reflections: if ssr {
                settings::ScreenSpaceReflections::Full
            } else {
                settings::ScreenSpaceReflections::Off
            },
            ..Settings::default()
        };
        let renderer = Renderer::new(&device);
        let view = View::new(
            &renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            size,
            1.,
            &settings,
        )
        .unwrap();
        let output = target(&device, size);
        Some(Self {
            device,
            queue,
            scene,
            world,
            models,
            renderer,
            view,
            settings,
            input,
            output,
            size,
        })
    }

    fn resize(&mut self, size: [u32; 2]) {
        self.size = size;
        self.input.camera.projection = perspective(1., size[0] as f32 / size[1] as f32, 0.1);
        self.view.resize(&self.device, size, 1., &self.settings);
        self.output = target(&self.device, size);
    }

    /// Move the camera sideways to `x`; floor depth per pixel is unchanged.
    fn look_from(&mut self, x: f32) {
        let eye = Vec3::new(x, 0.2, 2.);
        self.input.camera.eye = eye;
        self.input.camera.view =
            camera::rh::view::look_at_mat4(eye, Vec3::new(x, -0.6, -6.), Vec3::Y);
    }

    fn render(&mut self, frames: usize, reset: bool) {
        for index in 0..frames {
            self.input.camera_cut = reset && index == 0;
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
            self.queue.submit([encoder.finish()]);
            self.renderer.finish_frame(&mut self.scene);
        }
    }

    /// `target` of the last frame.
    fn target(&self, target: DiagnosticTarget) -> &wgpu::TextureView {
        self.view.diagnostic_target(target).unwrap()
    }

    /// RGB of the HDR composite, row-major.
    fn composite(&self) -> Vec<[f32; 3]> {
        let pixels: Vec<[f32; 3]> = self
            .texels::<4>(self.target(DiagnosticTarget::Composite))
            .into_iter()
            .map(|[r, g, b, _]| [r, g, b])
            .collect();
        assert!(
            pixels.iter().flatten().all(|v| v.is_finite()),
            "composition must stay finite"
        );
        pixels
    }

    /// Final 8-bit display output (post-TAA/FSR3), row-major.
    fn output_rgba(&self) -> Vec<[u8; 4]> {
        let texture = self.output.texture();
        let [width, height] = [texture.width(), texture.height()];
        let row = (width * 4).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output readback"),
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
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = slice.get_mapped_range().unwrap();
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height as usize {
            let start = y * row as usize;
            for x in 0..width as usize {
                let i = start + x * 4;
                pixels.push([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            }
        }
        pixels
    }

    /// Texels of an `N`-channel half-float target, row-major.
    fn texels<const N: usize>(&self, view: &wgpu::TextureView) -> Vec<[f32; N]> {
        let bytes = N as u32 * 2;
        let texture = view.texture();
        let [width, height] = [texture.width(), texture.height()];
        let row = (width * bytes).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("target readback"),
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
            .flat_map(|line| line[..(width * bytes) as usize].chunks_exact(bytes as usize))
            .map(|texel| std::array::from_fn(|c| half(&texel[c * 2..c * 2 + 2])))
            .collect()
    }

    /// Composite luminance where `point` projects.
    fn luminance_at(&self, composite: &[[f32; 3]], point: Vec3) -> f32 {
        let camera = self.input.camera;
        let ndc = (camera.projection * camera.view).project_point3(point);
        let size = Vec2::new(self.size[0] as f32, self.size[1] as f32);
        let pixel = (Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * size).as_uvec2();
        luminance(composite[(pixel.y * self.size[0] + pixel.x) as usize])
    }
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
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

/// Mirror images across the floor at y=-1: the panel centre and the black sky above it.
const PANEL_MIRROR: Vec3 = Vec3::new(0., -1.6, -6.);
const SKY_MIRROR: Vec3 = Vec3::new(0., -3.5, -6.);

/// Enough frames for the temporal denoiser to settle.
const FRAMES: usize = 6;

const METHODS: [settings::ReflectionMethod; 2] = [
    settings::ReflectionMethod::Crystal,
    settings::ReflectionMethod::Velvet,
];

// Defect: a method is not traced or composited, or its frame matrices are in
// the wrong convention (the reflection lands elsewhere or nowhere).
#[test]
fn reflects_an_emitter_where_the_mirror_puts_it() {
    for method in METHODS {
        let Some(mut frames) = Frames::new(world(smooth_metal(), 4.), environment(0.), true, SIZE)
        else {
            return;
        };
        frames.settings.reflection_method = method;
        frames.render(FRAMES, true);
        let composite = frames.composite();
        let panel = frames.luminance_at(&composite, PANEL_MIRROR);
        let sky = frames.luminance_at(&composite, SKY_MIRROR);
        assert!(
            panel > 2.,
            "{method:?}: floor reflecting the panel: luminance {panel}"
        );
        assert!(
            sky < 0.2,
            "{method:?}: floor reflecting black sky: luminance {sky}"
        );
    }
}

// A camera-only emitter distinguishes screen hits from scene hits. A blended
// mirror above the opaque one needs that screen image even with All enabled.
// Removing it must immediately restore the opaque mirror's black sky.
#[test]
fn a_camera_only_emitter_reflects_in_a_blended_mirror_but_not_in_direct_rays() {
    let Some(gpu) = scenario::rig::ray_gpu() else {
        return;
    };
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("unsupported: no hardware ray queries");
        return;
    }
    let mut water = smooth_metal();
    water.alpha = sgl_3d::AlphaMode::Blend {
        receives_screen_space_reflections: true,
        keeps_specular: true,
    };
    let mut panel = world(smooth_metal(), 4.);
    panel.meshes.remove(0);
    let mut frames = Frames::with_models_device(
        (gpu.device, gpu.queue),
        world(smooth_metal(), 0.),
        vec![panel, world(water, 0.)],
        environment(0.),
        true,
        SIZE,
    )
    .unwrap();
    frames.settings.hardware_ray_tracing = true;
    frames.settings.world_space_reflections = settings::WorldSpaceReflections::All;
    frames.settings.antialiasing = settings::Antialiasing::Off;
    let emitter = shown(frames.models[0]);
    let panel = frames
        .scene
        .add_instance(&frames.device, &frames.queue, emitter, Mobility::Moving)
        .unwrap();
    let water = InstanceState {
        pose: Mat4::from_translation(Vec3::Y * 0.01),
        ..shown(frames.models[1])
    };
    let receiver = frames
        .scene
        .add_instance(
            &frames.device,
            &frames.queue,
            InstanceState {
                visible: false,
                ..water
            },
            Mobility::Moving,
        )
        .unwrap();
    let camera = frames.input.camera;
    for method in METHODS {
        frames.settings.reflection_method = method;
        let mut state = emitter;
        for (capture_visible, visible, bright) in [
            (true, false, true),
            (false, false, false),
            (false, true, true),
            (false, false, false),
        ] {
            state.capture_visible = capture_visible;
            frames
                .scene
                .set_instance(&frames.queue, panel, state)
                .unwrap();
            frames
                .scene
                .set_instance(&frames.queue, receiver, InstanceState { visible, ..water })
                .unwrap();
            frames.render(if visible { FRAMES } else { 1 }, capture_visible);
            let pixels = frames.composite();
            let reflected = frames.luminance_at(&pixels, PANEL_MIRROR);
            let actual = frames.luminance_at(&pixels, Vec3::new(0., -0.4, -6.));
            assert!(actual > 3.9, "camera lost the emitter: {actual}");
            assert!(
                if bright {
                    reflected > 2.
                } else {
                    reflected < 0.2
                },
                "{method:?}, capture={capture_visible}, water={visible}: reflection={reflected}"
            );
            if capture_visible {
                // Tilt down until the upper half of the panel leaves the
                // viewport. Its mirror image must keep the same radiance.
                frames.input.camera.view = camera::rh::view::look_at_mat4(
                    camera.eye,
                    camera.eye + Vec3::new(0., -0.65, -1.),
                    Vec3::Y,
                );
                frames.render(1, false);
                let partial = frames.luminance_at(&frames.composite(), PANEL_MIRROR);
                assert!(
                    (partial - reflected).abs() < 0.01,
                    "{method:?}: {reflected} to {partial}"
                );
                frames.input.camera = camera;
            }
        }
    }
}

/// The effect camera's far plane, 10 km, past which surfaces are background
/// to Crystal (`ReflectionMethod::Crystal`, sgl-post-fx PROVENANCE.md DFX-33).
const CRYSTAL_FAR_PLANE: f32 = 10_000.;

// Defect: Crystal decided what is background by a fixed depth epsilon, which
// the near plane moves: with a 1 mm near plane everything past 909 m, and
// with the default 0.1 m everything past 9.1 km, was sky to it (DFX-61). A
// camera 1.2 m above a mirror floor looks at an unlit panel `distance` away,
// a fifth of that tall and wide. The oracle is the mirror geometry and the
// documented far plane: the floor shows the panel's radiance where its
// mirror image projects when the panel is inside the far plane, and the
// black sky's where it is beyond.
#[test]
fn reflects_a_distant_emitter_up_to_the_far_plane_whatever_the_near_plane() {
    for (near, distance) in [
        (0.001, 2_000.),
        (0.1, 0.98 * CRYSTAL_FAR_PLANE),
        (0.1, 1.02 * CRYSTAL_FAR_PLANE),
    ] {
        let size = distance / 5.;
        let [a, b, c, d] = [(-1., 4.), (1., 4.), (1., -1.1), (-1., -1.1)]
            .map(|(x, z)| Vec3::new(x * distance / 2., -1., z * distance));
        let mut glow = material([4., 4., 4., 1.], 0., 1.);
        glow.unlit = true;
        let [e, f, g, h] = [(-1., -1.), (1., -1.), (1., size), (-1., size)]
            .map(|(x, y)| Vec3::new(x * size, y, -distance));
        let world = Asset {
            meshes: vec![
                quad([a, b, c, d], Vec3::Y, 0),
                quad([e, f, g, h], Vec3::Z, 1),
            ],
            materials: vec![smooth_metal(), glow],
            images: Vec::new(),
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        };
        let Some(mut frames) = Frames::new(world, environment(0.), true, SIZE) else {
            return;
        };
        frames.settings.reflection_method = settings::ReflectionMethod::Crystal;
        let eye = Vec3::new(0., 0.2, 0.);
        frames.input.camera = Camera {
            eye,
            view: camera::rh::view::look_at_mat4(eye, Vec3::new(0., 0.2, -1.), Vec3::Y),
            projection: perspective(1., SIZE[0] as f32 / SIZE[1] as f32, near),
        };
        frames.render(FRAMES, true);
        let composite = frames.composite();
        let centre = (size - 1.) / 2.;
        let panel = frames.luminance_at(&composite, Vec3::new(0., centre, -distance));
        assert!(
            panel > 2.,
            "near {near}, panel {distance} m away: luminance {panel}"
        );
        let mirror = frames.luminance_at(&composite, Vec3::new(0., -2. - centre, -distance));
        if distance < CRYSTAL_FAR_PLANE {
            assert!(
                mirror > 2.,
                "near {near}: floor reflecting the panel {distance} m away: luminance {mirror}"
            );
        } else {
            assert!(
                mirror < 0.2,
                "near {near}: floor reflecting the panel {distance} m away, past the far plane: luminance {mirror}"
            );
        }
    }
}

// Defect: the trace ends at the first surface a ray passes behind, so a thin
// foreground object blanks every reflection seen past it (DFX-18, and Godot's
// depth tolerance). A bar floats near the camera, across the screen between
// the floor's reflection of the panel and the panel: the floor's rays pass
// metres behind it and never touch it.
#[test]
fn reflects_past_a_thin_occluder_the_ray_passes_behind() {
    for method in METHODS {
        let mut world = world(smooth_metal(), 4.);
        world.materials.push(material([0.1, 0.1, 0.1, 1.], 0., 1.));
        let [a, b, c, d] =
            [(-4., -0.24), (4., -0.24), (4., -0.2), (-4., -0.2)].map(|(x, y)| Vec3::new(x, y, -1.));
        world.meshes.push(quad([a, b, c, d], Vec3::Z, 2));
        let Some(mut frames) = Frames::new(world, environment(0.), true, SIZE) else {
            return;
        };
        frames.settings.reflection_method = method;
        frames.render(FRAMES, true);
        let composite = frames.composite();
        let panel = frames.luminance_at(&composite, PANEL_MIRROR);
        assert!(
            panel > 2.,
            "{method:?}: floor reflecting the panel past the bar: luminance {panel}"
        );
    }
}

// Defect: the static capture draws every material whatever the frame's
// visibility mask selects, so a game cannot leave geometry out of a probe (a
// reflection probe's culling mask). The capture looks straight at the unlit
// panel, which is in visibility group 2; with the group unselected it sees the
// black sky behind it.
#[test]
fn static_probe_capture_leaves_out_unselected_visibility_groups() {
    let mut world = world(smooth_metal(), 4.);
    world.materials[1].visibility_group = 2;
    let Some(mut frames) = Frames::new(world, environment(0.), false, SIZE) else {
        return;
    };
    let mut panel = |mask| {
        frames.input.visibility_mask = mask;
        frames.render(1, true);
        let face_size = 64;
        let probe = frames
            .renderer
            .capture_specular_probe(
                &frames.device,
                &frames.queue,
                &mut frames.scene,
                &mut frames.view,
                &frames.input,
                &frames.settings,
                Vec3::new(0., -0.4, 2.),
                face_size,
            )
            .unwrap();
        let SpecularProbeTexels::Rgba16Float(texels) = probe.texels else {
            panic!("captures are RGBA16F");
        };
        // Level 0, the -Z face (4), its centre texel.
        let size = face_size as usize;
        let texel = (4 * size * size + size / 2 * size + size / 2) * 4;
        let rgb = std::array::from_fn(|c| half(&texels[texel + c].to_le_bytes()));
        luminance(rgb)
    };
    let (selected, unselected) = (panel(2), panel(0));
    assert!(selected > 2., "selected panel: luminance {selected}");
    assert!(unselected < 0.1, "unselected panel: luminance {unselected}");
}

// Defect: environment specular ignores ambient occlusion, so a glossy floor
// keeps reflecting the open environment right against a wall that hides most
// of it. SSR is off, so the floor's specular is the environment's alone, and
// the metal floor has no diffuse for ambient occlusion to darken instead. Its
// F0 is a dielectric's, which multi-bounce barely brightens back, and its
// roughness (0.32, linear alpha = 0.1024 > 0.09) exercises `SpecularAO_Cones`
// above Filament's 0.1..0.3 mirror fade (`D-186`).
#[test]
fn ambient_occlusion_occludes_environment_specular_against_a_wall() {
    let mut world = world(material([0.04, 0.04, 0.04, 1.], 1., 0.32), 0.);
    let [a, b, c, d] =
        [(-6., -1.), (6., -1.), (6., 3.), (-6., 3.)].map(|(x, y)| Vec3::new(x, y, -6.));
    world.meshes.push(quad([a, b, c, d], Vec3::Z, 0));
    let Some(mut frames) = Frames::new(world, environment(4.), false, SIZE) else {
        return;
    };
    frames.render(FRAMES, true);
    let open = frames.composite();
    frames.settings.ambient_occlusion = settings::AmbientOcclusionQuality::Ultra;
    frames.render(FRAMES, true);
    let occluded = frames.composite();
    let [near, far] = [Vec3::new(0., -1., -5.9), Vec3::new(0., -1., -2.)]
        .map(|point| [&open, &occluded].map(|composite| frames.luminance_at(composite, point)));
    assert!(
        near[1] < 0.8 * near[0],
        "floor against the wall: luminance {} without ambient occlusion, {} with",
        near[0],
        near[1]
    );
    assert!(
        (far[1] - far[0]).abs() <= 0.02 * far[0],
        "open floor: luminance {} without ambient occlusion, {} with",
        far[0],
        far[1]
    );
}

// Defect: screen-space reflections cannot see a moving object's underside, so
// the floor beneath a hovering box reflects the bright environment instead of
// the box. This floor point's mirror ray passes under the box's front edge and
// meets its underside, which the camera never sees.
#[test]
fn world_space_reflections_find_a_moving_objects_hidden_underside() {
    let (lo, hi) = (Vec3::new(-1., -0.7, -4.), Vec3::new(1., -0.3, -3.));
    let corner = |x: bool, y: bool, z: bool| {
        Vec3::new(
            if x { hi.x } else { lo.x },
            if y { hi.y } else { lo.y },
            if z { hi.z } else { lo.z },
        )
    };
    let faces = [
        ([(0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)], Vec3::NEG_Y),
        ([(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)], Vec3::Y),
        ([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], Vec3::Z),
        ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], Vec3::NEG_Z),
        ([(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], Vec3::NEG_X),
        ([(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)], Vec3::X),
    ]
    .map(|(corners, normal)| {
        quad(
            corners.map(|(x, y, z)| corner(x == 1, y == 1, z == 1)),
            normal,
            0,
        )
    });
    let mut black = material([0., 0., 0., 1.], 0., 1.);
    black.unlit = true;
    let model = Asset {
        meshes: faces.to_vec(),
        materials: vec![black],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let Some(mut frames) = Frames::with_models(
        world(smooth_metal(), 0.),
        vec![model],
        environment(4.),
        true,
        SIZE,
    ) else {
        return;
    };
    frames
        .scene
        .add_instance(
            &frames.device,
            &frames.queue,
            shown(frames.models[0]),
            Mobility::Moving,
        )
        .unwrap();
    frames.render(FRAMES, true);
    let screen_only = frames.composite();
    frames.settings.world_space_reflections = settings::WorldSpaceReflections::Moving;
    frames.render(FRAMES, true);
    let traced = frames.composite();
    let floor = Vec3::new(0., -1., -2.4);
    let [before, after] = [&screen_only, &traced].map(|c| frames.luminance_at(c, floor));
    assert!(
        after < 0.5 * before,
        "floor under the box: luminance {before} with screen-space reflections, {after} with world-space rays"
    );
}

// A clear coat is not normal-mapped, so relief in the base's normal map must
// not bend the coat's reflection: the panel still appears where the flat
// floor's mirror puts it. The rough metal base makes the coat the only glossy
// lobe: tracing it with the base's roughness loses the panel, composing it
// with the base's F0 exceeds what a coat can reflect.
#[test]
fn coated_floor_reflects_with_its_geometry_normal_despite_its_normal_map() {
    for method in METHODS {
        for resolution in [
            settings::ScreenSpaceReflections::Full,
            settings::ScreenSpaceReflections::Half,
        ] {
            let floor = || {
                let mut floor = material([0.9, 0.9, 0.9, 1.], 1., 0.9);
                floor.clearcoat = 1.;
                floor.coat_roughness = 0.05;
                floor
            };
            let world = |panel| {
                let mut world = world(floor(), panel);
                // A constant 45 degree tangent-space tilt; off the mapped normal, the
                // mirror ray leaves the panel and reflects the black sky instead.
                world
                    .images
                    .push(sgl_3d::asset::Image::Rgba8(image::RgbaImage::from_pixel(
                        1,
                        1,
                        image::Rgba([218, 128, 218, 255]),
                    )));
                for vertex in &mut world.meshes[0].vertices {
                    vertex.uv = [vertex.position[0], vertex.position[2]];
                }
                world.materials[0].normal_texture =
                    Some(MaterialTexture::new(world.images.len() - 1));
                world
            };
            let Some(mut frames) = Frames::new(world(40.), environment(0.), true, SIZE) else {
                return;
            };
            frames.settings.reflection_method = method;
            frames.settings.screen_space_reflections = resolution;
            frames.render(FRAMES, true);
            let composite = frames.composite();
            let panel = frames.luminance_at(&composite, PANEL_MIRROR);
            let sky = frames.luminance_at(&composite, SKY_MIRROR);
            // The same floor without the panel: the base's own shading there.
            let mut unlit = Frames::new(world(0.), environment(0.), true, SIZE).unwrap();
            unlit.settings.reflection_method = method;
            unlit.settings.screen_space_reflections = resolution;
            unlit.render(FRAMES, true);
            let base = unlit.luminance_at(&unlit.composite(), PANEL_MIRROR);
            // The coat reflects the panel with the coat's Fresnel (F0 0.04) at the
            // receiver's view angle, not the metal base's (F0 0.9): the reflection is
            // nearer the coat's Schlick value than the base's.
            let eye = frames.input.camera.eye;
            let toward = PANEL_MIRROR - eye;
            let receiver = eye + toward * ((-1. - eye.y) / toward.y);
            let n_dot_v = (eye - receiver).normalize().y;
            let schlick = |f0: f32| 40. * (f0 + (1. - f0) * (1. - n_dot_v).powi(5));
            let reflected = panel - base;
            eprintln!(
                "coat SSR {method:?} {resolution:?}: panel={reflected}, sky={sky}, base={base}"
            );
            assert!(
                reflected > 2.
                    && (reflected - schlick(0.04)).abs() < (reflected - schlick(0.9)).abs(),
                "coated floor reflecting the panel: {reflected} over the base's {base}; coat {}, base {}",
                schlick(0.04),
                schlick(0.9)
            );
            assert!(
                sky < 0.2,
                "coated floor reflecting black sky: luminance {sky}"
            );
        }
    }
}

// With nothing on screen to reflect, confidence is zero and composition adds
// the traced lobe's environment specular, which source completion leaves out:
// the floor equals the environment-only floor. Double counting doubles it;
// counting neither leaves a black metal floor. A smooth receiver is traced; a
// rough one is not, and completion keeps its environment specular. Both
// paths use SGL3D's split-sum table; they differ only by the composite's
// half-float roundings.
#[test]
fn environment_is_reflected_once_on_smooth_and_rough_receivers() {
    for roughness in [0.05, 0.6] {
        let floor = material([0.9, 0.9, 0.9, 1.], 1., roughness);
        let Some(mut ssr) = Frames::new(world(floor.clone(), 0.), environment(1.), true, SIZE)
        else {
            return;
        };
        let mut reference = Frames::new(world(floor, 0.), environment(1.), false, SIZE).unwrap();
        reference.render(1, true);
        let expected = reference.composite();
        for frame in 0..FRAMES {
            ssr.render(1, frame == 0);
            let composite = ssr.composite();
            for point in [(0., -3.), (0., -8.), (-2., -5.)].map(|(x, z)| Vec3::new(x, -1., z)) {
                let ratio =
                    ssr.luminance_at(&composite, point) / reference.luminance_at(&expected, point);
                assert!(
                    (ratio - 1.).abs() < 5e-3,
                    "roughness {roughness}, frame {frame}, floor at {point}: {ratio} of the environment-only floor"
                );
            }
        }
    }
}

// A panel that emits exactly the environment's radiance leaves nothing for a
// reflection to tell apart: the floor must be the environment-only floor
// whether a ray hits the panel or misses into the environment, including
// where only some of a pixel's rays hit (the panel reflection's edges, which
// a glossy receiver blurs). Counting partly covered pixels' hits by the hit
// share twice (`lerp(environment, reflected, confidence)` of an average that
// counts misses as black) darkens those edges by up to a quarter.
#[test]
fn partly_covered_reflections_keep_the_environment_energy() {
    let floor = || material([0.9, 0.9, 0.9, 1.], 1., 0.1);
    let Some(gpu) = scenario::rig::ray_gpu() else {
        return;
    };
    let mut ssr = Frames::with_models_device(
        (gpu.device, gpu.queue),
        world(floor(), 2.),
        vec![],
        environment(2.),
        true,
        SIZE,
    )
    .unwrap();
    let mut reference = Frames::new(world(floor(), 2.), environment(2.), false, SIZE).unwrap();
    for reach in [
        settings::WorldSpaceReflections::Off,
        settings::WorldSpaceReflections::All,
    ] {
        ssr.settings.hardware_ray_tracing = true;
        ssr.settings.world_space_reflections = reach;
        for frame in 0..FRAMES {
            ssr.render(1, frame == 0);
            reference.render(1, frame == 0);
            let (composite, expected) = (ssr.composite(), reference.composite());
            let worst = composite
                .iter()
                .zip(&expected)
                .filter(|(_, e)| luminance(**e) > 0.1)
                .map(|(c, e)| (luminance(*c) / luminance(*e) - 1.).abs())
                .fold(0., f32::max);
            assert!(
                worst < 5e-3,
                "{reach:?}, frame {frame}: a pixel differs from the environment-only frame by {worst}"
            );
        }
    }
}

// SSR fades out towards its roughness cutoff, so a receiver's reflection is
// continuous in roughness: just below the cutoff it matches the untraced
// receiver just above it. A hard cutoff switches from the SSR reflection of
// the panel to the black environment there.
#[test]
fn reflections_are_continuous_across_the_roughness_cutoff() {
    let Some(gpu) = scenario::rig::ray_gpu() else {
        return;
    };
    let cutoff = sgl_3d::diagnostics::crystal_roughness_threshold();
    for direct in [false, true] {
        if direct
            && !gpu
                .device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            continue;
        }
        let at = |roughness: f32| {
            let floor = material([0.9, 0.9, 0.9, 1.], 1., roughness);
            let mut frames = Frames::with_models_device(
                (gpu.device.clone(), gpu.queue.clone()),
                world(floor, 40.),
                vec![],
                environment(0.),
                true,
                SIZE,
            )
            .unwrap();
            if direct {
                frames.settings.hardware_ray_tracing = true;
                frames.settings.world_space_reflections = settings::WorldSpaceReflections::All;
            }
            frames.render(FRAMES, true);
            frames.luminance_at(&frames.composite(), PANEL_MIRROR)
        };
        let traced = at(cutoff - 0.06);
        assert!(
            traced > 2.,
            "a floor well below the cutoff reflects the panel: luminance {traced}"
        );
        let (below, above) = (at(cutoff - 0.002), at(cutoff + 0.002));
        assert!(
            (below - above).abs() < 0.02 * traced,
            "direct={direct}: across the cutoff the reflection jumps from {below} to {above} (traced floor {traced})"
        );
    }
}

fn max_difference(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (luminance(*a) - luminance(*b)).abs())
        .fold(0., f32::max)
}

// After a resize, which restarts history without a camera cut, frames equal
// those of a renderer created at the new size. Over several frames, so a
// group still binding a target from before the resize, on either side of a
// history pair, shows.
#[test]
fn resize_restarts_at_the_new_size() {
    let (size, resized_size) = ([96, 64], [80, 48]);
    for method in METHODS {
        let start = |size| {
            let mut frames = Frames::new(world(smooth_metal(), 4.), environment(0.25), true, size)?;
            frames.settings.reflection_method = method;
            Some(frames)
        };
        let Some(mut fresh) = start(resized_size) else {
            return;
        };
        let mut resized = start(size).unwrap();
        resized.render(FRAMES, true);
        resized.resize(resized_size);
        for frame in 0..FRAMES {
            fresh.render(1, frame == 0);
            resized.render(1, false);
            let difference = max_difference(&fresh.composite(), &resized.composite());
            assert!(
                difference < 1e-3,
                "{method:?}: frame {frame} after the resize differs by {difference}"
            );
        }
    }
}

// A resize that keeps the render size (scene resolution Half rounds both
// output sizes down to it) replaces the shared targets but not the methods'
// own, which must then bind the new ones: while the camera moves, frames
// after it equal those of a renderer created at the new output size.
#[test]
fn resize_to_the_same_render_size_binds_the_new_shared_targets() {
    let (size, resized_size) = ([96, 64], [97, 65]);
    for method in METHODS {
        let start = |size| {
            let mut frames = Frames::new(world(smooth_metal(), 4.), environment(0.25), true, size)?;
            frames.settings.reflection_method = method;
            frames.settings.scene_resolution = settings::SceneResolution::Half;
            frames.resize(size);
            Some(frames)
        };
        let Some(mut fresh) = start(resized_size) else {
            return;
        };
        let mut resized = start(size).unwrap();
        resized.render(FRAMES, true);
        resized.resize(resized_size);
        for frame in 0..FRAMES {
            for frames in [&mut fresh, &mut resized] {
                frames.look_from(0.05 * (frame + 1) as f32);
            }
            fresh.render(1, frame == 0);
            resized.render(1, false);
            let difference = max_difference(&fresh.composite(), &resized.composite());
            assert!(
                difference < 1e-3,
                "{method:?}: frame {frame} after the resize differs by {difference}"
            );
        }
    }
}

/// Plausible defects (B-4 of the 2026-11-18 history audit, R-2, R-24): a
/// frame rendered and not finished, its encoder dropped or its commands
/// submitted, restarts `method`'s history, leaves its own as the next
/// frame's history, or the frame rendered again writes the half of a pair
/// its history is in. The oracle is equivalence: while the camera pans, a
/// run with an unfinished attempt from a camera half a metre aside equals
/// exactly the run without it, in the HDR composite of the frame rendered
/// again and the two after.
fn keeps_its_history_across_an_unfinished_frame(method: settings::ReflectionMethod) {
    let size = [96, 64];
    let start = || {
        let mut frames = Frames::new(world(smooth_metal(), 4.), environment(0.25), true, size)?;
        frames.settings.reflection_method = method;
        frames.settings.antialiasing = settings::Antialiasing::Off;
        frames.resize(size);
        Some(frames)
    };
    let run = |attempt: Option<bool>| {
        let mut frames = start()?;
        let mut composites = Vec::new();
        for frame in 0..FRAMES + 3 {
            let x = 0.03 * frame as f32;
            if frame == FRAMES
                && let Some(submitted) = attempt
            {
                frames.look_from(x + 0.5);
                frames.input.camera_cut = false;
                let mut encoder = frames.device.create_command_encoder(&Default::default());
                frames.renderer.render(
                    &frames.device,
                    &frames.queue,
                    &mut encoder,
                    &mut frames.scene,
                    &mut [ViewFrame {
                        view: &mut frames.view,
                        input: &frames.input,
                        settings: &frames.settings,
                        output: ViewOutput::Texture(&frames.output),
                        timing: None,
                    }],
                );
                if submitted {
                    frames.queue.submit([encoder.finish()]);
                }
            }
            frames.look_from(x);
            frames.render(1, frame == 0);
            if frame >= FRAMES {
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
                "{method:?}: frame {frame} from the unfinished attempt (submitted: {submitted}) differs from the run without it by {difference}"
            );
        }
    }
}

#[test]
fn crystal_keeps_its_history_across_an_unfinished_frame() {
    keeps_its_history_across_an_unfinished_frame(settings::ReflectionMethod::Crystal);
}

#[test]
fn velvet_keeps_its_history_across_an_unfinished_frame() {
    keeps_its_history_across_an_unfinished_frame(settings::ReflectionMethod::Velvet);
}

// A camera cut (a history reset without a resize) discards the effect's
// history: frames after it equal those of a pipeline started at the new view.
#[test]
fn camera_cut_restarts_history() {
    let fixture = || world(smooth_metal(), 4.);
    let Some(mut fresh) = Frames::new(fixture(), environment(0.25), true, SIZE) else {
        return;
    };
    let mut cut = Frames::new(fixture(), environment(0.25), true, SIZE).unwrap();
    cut.look_from(1.5);
    cut.render(FRAMES, true);
    cut.look_from(0.);
    for frame in 0..FRAMES {
        fresh.render(1, frame == 0);
        cut.render(1, frame == 0);
        let difference = max_difference(&fresh.composite(), &cut.composite());
        assert!(
            difference < 1e-3,
            "frame {frame} after the cut differs by {difference}"
        );
    }
}

// SSR switched off for some frames discards its history: its next frame
// equals that of SSR first switched on at the same frame. SSR that ran
// throughout differs, so history does shape the frame.
#[test]
fn switching_off_discards_history() {
    let fixture = || world(smooth_metal(), 4.);
    let Some(mut missed) = Frames::new(fixture(), environment(0.25), true, SIZE) else {
        return;
    };
    let mut late = Frames::new(fixture(), environment(0.25), false, SIZE).unwrap();
    let mut steady = Frames::new(fixture(), environment(0.25), true, SIZE).unwrap();
    missed.render(FRAMES, true);
    missed.settings.screen_space_reflections = settings::ScreenSpaceReflections::Off;
    missed.render(2, false);
    missed.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
    late.render(FRAMES + 2, true);
    late.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
    steady.render(FRAMES + 2, true);
    for frames in [&mut missed, &mut late, &mut steady] {
        frames.render(1, false);
    }
    let restarted = missed.composite();
    let difference = max_difference(&restarted, &late.composite());
    assert!(
        difference < 1e-3,
        "after missed frames the method differs from a new one by {difference}"
    );
    let history = max_difference(&restarted, &steady.composite());
    assert!(
        history > 1e-2,
        "history made no difference ({history}); the comparison above proves nothing"
    );
}

/// A named edit of a running frame sequence.
type Edit = (&'static str, fn(&mut Frames));

// Defect: a content edit or a lighting switch restarts every history (#356).
// History restarts only for a camera cut, a resize or another scene, as in
// Hydrogent, FSR and Wicked; each history rejects changed content itself.
// After an edit that leaves the frame's content as it was, the frame equals
// one without the edit, while a camera cut at the same point differs, so
// history does shape these frames.
#[test]
fn content_edits_keep_history() {
    for method in METHODS {
        let start = || {
            let mut frames = Frames::new(world(smooth_metal(), 4.), environment(0.25), true, SIZE)?;
            frames.settings.reflection_method = method;
            frames.render(FRAMES, true);
            Some(frames)
        };
        let Some(mut steady) = start() else {
            return;
        };
        let mut edited = start().unwrap();
        let edits: [Edit; 2] = [
            ("registering no LODs", |frames| {
                frames
                    .scene
                    .set_mesh_lods(frames.world, 0, Vec::new())
                    .unwrap()
            }),
            ("adding a light that is off", |frames| {
                frames
                    .scene
                    .add_light(
                        &frames.device,
                        &frames.queue,
                        sgl_3d::Light {
                            position: Vec3::new(0., 2., -4.),
                            shape: sgl_3d::LightShape::Point {
                                radius: sgl_3d::LightShape::DEFAULT_RADIUS,
                            },
                            color: [1.; 3],
                            intensity: 0.,
                            range: 10.,
                            specular: 1.,
                            casts_shadow: true,
                            ..Default::default()
                        },
                    )
                    .map(drop)
                    .unwrap()
            }),
        ];
        for (edit, apply) in edits {
            apply(&mut edited);
            steady.render(1, false);
            edited.render(1, false);
            let difference = max_difference(&steady.composite(), &edited.composite());
            assert!(
                difference < 1e-3,
                "{method:?}: {edit} changed the next frame by {difference}"
            );
        }
        steady.render(1, false);
        edited.render(1, true);
        let history = max_difference(&steady.composite(), &edited.composite());
        assert!(
            history > 1e-2,
            "{method:?}: a camera cut made no difference ({history}); the comparison above proves nothing"
        );
    }
}

// The sky is at infinity, so it moves with the camera's rotation only
// (Diligent's EnvMap.psh, Bevy's skybox motion vectors); SSR and TAA
// reproject it with that motion. After a turn and a step forward, a sky
// pixel's motion is where its view direction was in the previous frame.
#[test]
fn sky_motion_follows_camera_rotation() {
    let Some(mut frames) = Frames::new(world(smooth_metal(), 0.), environment(0.25), false, SIZE)
    else {
        return;
    };
    // Unjittered pixel centres.
    frames.settings.antialiasing = settings::Antialiasing::Off;
    // Looking 31 degrees up with a 57 degree field of view: only sky.
    let camera = |eye: Vec3, yaw: f32| {
        let view = camera::rh::view::look_at_mat4(
            eye,
            eye + Vec3::new(yaw.sin(), 0.6, -yaw.cos()),
            Vec3::Y,
        );
        (eye, view)
    };
    let (eye, view) = camera(Vec3::new(0., 0.2, 2.), 0.);
    frames.input.camera.eye = eye;
    frames.input.camera.view = view;
    frames.render(2, true);
    let previous = frames.input.camera.projection * view;
    let (eye, view) = camera(Vec3::new(0., 0.2, 1.), 0.05);
    frames.input.camera.eye = eye;
    frames.input.camera.view = view;
    frames.render(1, false);
    let current = frames.input.camera.projection * view;

    let motion = frames.texels::<4>(frames.target(DiagnosticTarget::Motion));
    let size = Vec2::new(SIZE[0] as f32, SIZE[1] as f32);
    for pixel in [Vec2::new(360., 40.), Vec2::new(60., 280.)] {
        let centre = (pixel + 0.5) / size;
        let ndc = Vec2::new(centre.x * 2. - 1., 1. - centre.y * 2.);
        let direction = current.inverse().project_point3(ndc.extend(1.)) - eye;
        let was = previous * direction.extend(0.);
        let was = Vec2::new(was.x / was.w, was.y / was.w);
        // Current minus previous UV (+y down).
        let expected = (ndc - was) * Vec2::new(0.5, -0.5);
        let texel = motion[(pixel.y as u32 * SIZE[0] + pixel.x as u32) as usize];
        let actual = Vec2::new(texel[0], texel[1]);
        assert!(expected.length() > 0.01, "the turn moved {pixel}");
        assert!(
            (actual - expected).length() < 1e-3,
            "sky motion at {pixel} is {actual}, expected {expected}"
        );
    }
}

#[path = "support/coated_normals.rs"]
mod coated_normals;

fn glossy_floor(floor_roughness: f32) -> Asset {
    let floor_mat = material([0.9, 0.9, 0.9, 1.], 1., floor_roughness);
    Asset {
        materials: vec![floor_mat],
        meshes: vec![quad(
            [
                Vec3::new(-12., 0., 2.),
                Vec3::new(12., 0., 2.),
                Vec3::new(12., 0., -30.),
                Vec3::new(-12., 0., -30.),
            ],
            Vec3::Y,
            0,
        )],
        images: Vec::new(),
        rig: Default::default(),
        lights: Default::default(),
        instanced: Vec::new(),
        ignored: Vec::new(),
    }
}

fn warm_pillars() -> Asset {
    let mut wall_mat = material([4.0, 3.0, 2.0, 1.], 0., 1.);
    wall_mat.unlit = true;
    let meshes = [-1.8f32, 0.0, 1.8]
        .into_iter()
        .map(|x| {
            quad(
                [
                    Vec3::new(x - 0.35, 0., -6.),
                    Vec3::new(x + 0.35, 0., -6.),
                    Vec3::new(x + 0.35, 3.0, -6.),
                    Vec3::new(x - 0.35, 3.0, -6.),
                ],
                Vec3::Z,
                0,
            )
        })
        .collect();
    Asset {
        materials: vec![wall_mat],
        meshes,
        images: Vec::new(),
        rig: Default::default(),
        lights: Default::default(),
        instanced: Vec::new(),
        ignored: Vec::new(),
    }
}

// Mathematical stationary stability + step-change departure test for Crystal SSR
// (specs/testing.md §Mathematical and signal-processing oracles #3 & #5).
// Reads `DiagnosticTarget::Composite` (pre-TAA) so TAA cannot mask SSR flicker.
// 1. With Antialiasing::Off, deterministic Crystal rays (`GGXImportanceSampleBias = 1.0`)
//    must be strictly temporally invariant on a glossy floor (r = 0.12) across
//    16 frames (`max_delta == 0.0` — fails when SpatialReconstruction rotates
//    its Bayer kernel by `uiFrameIndex`).
// 2. With Antialiasing::Taa (16 Sobol jitter phases) on a grazing glossy floor
//    (r = 0.0 and r = 0.12) reflecting a high-contrast vertical stripe wall,
//    settled stationary temporal RMS and max step over 16 jitter phases must
//    stay low, paired with fast clearing when the reflected wall is hidden.
#[test]
fn crystal_stationary_floor_stability_and_departure_under_taa_jitter() {
    let size = [192, 128];
    // Part 1: Unjittered glossy floor (r = 0.12) must be strictly temporally invariant.
    {
        let Some(mut frames) = Frames::new(glossy_floor(0.12), environment(0.125), true, size)
        else {
            return;
        };
        let pillars = frames
            .scene
            .add_asset(&frames.device, &frames.queue, warm_pillars())
            .unwrap();
        frames
            .scene
            .add_instance(
                &frames.device,
                &frames.queue,
                InstanceState {
                    model: pillars.model,
                    pose: Mat4::IDENTITY,
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
        frames.settings.reflection_method = settings::ReflectionMethod::Crystal;
        frames.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
        frames.settings.antialiasing = settings::Antialiasing::Off;
        frames.resize(size);
        let eye = Vec3::new(0., 0.65, 2.0);
        let target_pt = Vec3::new(0., 0.45, -6.0);
        frames.input.camera.eye = eye;
        frames.input.camera.view = camera::rh::view::look_at_mat4(eye, target_pt, Vec3::Y);
        frames.render(24, true);
        let baseline = frames.composite();
        let mut max_delta = 0f32;
        for _ in 0..16 {
            frames.render(1, false);
            let cur = frames.composite();
            // Lower half is the glossy floor.
            for y in 74..(size[1] - 4) {
                for x in 4..(size[0] - 4) {
                    let i = (y * size[0] + x) as usize;
                    let d = (luminance(cur[i]) - luminance(baseline[i])).abs();
                    max_delta = max_delta.max(d);
                }
            }
        }
        eprintln!("crystal unjittered glossy (r=0.12) max_delta across 16 frames = {max_delta:.6}");
        assert!(
            max_delta < 1e-4,
            "unjittered deterministic Crystal glossy floor varied by {max_delta:.6} across 16 frames"
        );
    }

    // Part 2: Grazing floor under TAA (16 Sobol jitter phases) at r = 0.0 and r = 0.12,
    // paired with Part 3 (instant pillar removal convergence so stability is not freezing).
    for floor_roughness in [0.0f32, 0.12] {
        let Some(mut frames) = Frames::new(
            glossy_floor(floor_roughness),
            environment(0.125),
            true,
            size,
        ) else {
            return;
        };
        let pillars = frames
            .scene
            .add_asset(&frames.device, &frames.queue, warm_pillars())
            .unwrap();
        let pillar_instance = frames
            .scene
            .add_instance(
                &frames.device,
                &frames.queue,
                InstanceState {
                    model: pillars.model,
                    pose: Mat4::IDENTITY,
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
        frames.settings.reflection_method = settings::ReflectionMethod::Crystal;
        frames.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
        frames.settings.antialiasing = settings::Antialiasing::Taa;
        frames.resize(size);
        let eye = Vec3::new(0., 0.65, 2.0);
        let target_pt = Vec3::new(0., 0.45, -6.0);
        frames.input.camera.eye = eye;
        frames.input.camera.view = camera::rh::view::look_at_mat4(eye, target_pt, Vec3::Y);
        frames.render(32, true);

        // Stay strictly below the rasterized base of the pillars (y = 68..70) so
        // every pixel measured is purely the reflective floor surface.
        let floor_indices: Vec<usize> = (74..(size[1] - 4))
            .flat_map(|y| (4..(size[0] - 4)).map(move |x| (y * size[0] + x) as usize))
            .collect();
        let mut samples: Vec<Vec<f32>> = Vec::with_capacity(16);
        for _ in 0..16 {
            frames.render(1, false);
            let cur = frames.composite();
            samples.push(floor_indices.iter().map(|&i| luminance(cur[i])).collect());
        }

        let mut sum_var = 0.0f64;
        let mut active = 0usize;
        let mut max_step = 0.0f32;
        let mut settled_mean = 0.0f64;
        for p in 0..floor_indices.len() {
            let mean: f64 = samples.iter().map(|f| f64::from(f[p])).sum::<f64>() / 16.0;
            if mean > 0.35 {
                let var: f64 = samples
                    .iter()
                    .map(|f| {
                        let d = f64::from(f[p]) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / 16.0;
                sum_var += var;
                settled_mean += mean;
                active += 1;
                for w in samples.windows(2) {
                    max_step = max_step.max((w[1][p] - w[0][p]).abs());
                }
            }
        }
        let rms = (sum_var / active.max(1) as f64).sqrt();
        settled_mean /= active.max(1) as f64;
        eprintln!(
            "crystal TAA jittered floor (r={floor_roughness:.2}): active={active}, settled_mean={settled_mean:.4}, temporal_rms={rms:.6}, max_step={max_step:.6}"
        );
        assert!(active > 1000, "too few reflective floor pixels: {active}");
        assert!(
            rms < 0.03,
            "crystal TAA jittered floor (r={floor_roughness:.2}) temporal_rms={rms:.6} >= 0.03"
        );
        assert!(
            max_step < 0.30,
            "crystal TAA jittered floor (r={floor_roughness:.2}) max_step={max_step:.6} >= 0.30"
        );

        // Part 3: Hide the pillars; the reflection must clear quickly instead of
        // lingering in frozen history.
        frames
            .scene
            .set_instance(
                &frames.queue,
                pillar_instance,
                InstanceState {
                    model: pillars.model,
                    pose: Mat4::IDENTITY,
                    visible: false,
                    capture_visible: false,
                },
            )
            .unwrap();
        frames.render(2, false);
        let after = frames.composite();
        let mut residual_sum = 0.0f64;
        let mut residual_count = 0usize;
        for (p, &idx) in floor_indices.iter().enumerate() {
            let mean: f64 = samples.iter().map(|f| f64::from(f[p])).sum::<f64>() / 16.0;
            if mean > 0.35 {
                residual_sum += f64::from(luminance(after[idx]));
                residual_count += 1;
            }
        }
        let after_mean = residual_sum / residual_count.max(1) as f64;
        eprintln!(
            "  after pillar departure (2f, r={floor_roughness:.2}): mean={after_mean:.4} (was {settled_mean:.4})"
        );
        assert!(
            after_mean < 0.25,
            "crystal reflection failed to clear after departure (r={floor_roughness:.2}): {after_mean:.4}"
        );
    }
}

/// DFX-69: Crystal SSR preserves perpendicular contact reflections within 2 px
/// of a shoreline/wall seam and passes through back-facing horizontal terrace
/// top faces at mip 0 so stepped voxel geometry reflects continuously without
/// sky gaps between blocks.
#[test]
fn crystal_reflects_shoreline_contact_and_stepped_terraces_without_gaps() {
    let size = [256, 160];
    let mut floor_mat = material([0.95, 0.95, 0.95, 1.], 1., 0.0);
    floor_mat.double_sided = false;
    let mut wall_mat = material([0.0, 0.0, 0.0, 1.], 0., 1.0);
    wall_mat.unlit = true;
    wall_mat.base = [2.0, 2.0, 2.0, 1.];
    wall_mat.double_sided = false;

    // Mirror floor y = 0 from z = 4 to z = -4, meeting a 2-step staircase:
    // Step 1: low 0.15 m vertical shore lip at z = -4 (y = 0..0.15), horizontal
    // top ledge y = 0.15 (z = -4..-5.0, normal +Y — back-facing to upward
    // reflection rays).
    // Step 2: vertical wall at z = -5.0 (y = 0.15..2.0, normal +Z).
    let floor_quad = quad(
        [
            Vec3::new(-6., 0., 4.),
            Vec3::new(6., 0., 4.),
            Vec3::new(6., 0., -4.),
            Vec3::new(-6., 0., -4.),
        ],
        Vec3::Y,
        0,
    );
    let step1_wall = quad(
        [
            Vec3::new(-6., 0.0, -4.0),
            Vec3::new(6., 0.0, -4.0),
            Vec3::new(6., 0.15, -4.0),
            Vec3::new(-6., 0.15, -4.0),
        ],
        Vec3::Z,
        1,
    );
    let step1_top = quad(
        [
            Vec3::new(-6., 0.15, -4.0),
            Vec3::new(6., 0.15, -4.0),
            Vec3::new(6., 0.15, -5.0),
            Vec3::new(-6., 0.15, -5.0),
        ],
        Vec3::Y,
        1,
    );
    let step2_wall = quad(
        [
            Vec3::new(-6., 0.15, -5.0),
            Vec3::new(6., 0.15, -5.0),
            Vec3::new(6., 2.0, -5.0),
            Vec3::new(-6., 2.0, -5.0),
        ],
        Vec3::Z,
        1,
    );
    let world_asset = Asset {
        meshes: vec![floor_quad, step1_wall, step1_top, step2_wall],
        materials: vec![floor_mat, wall_mat],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };

    let Some(mut frames) = Frames::new(world_asset, environment(0.0), true, size) else {
        return;
    };
    frames.settings.reflection_method = settings::ReflectionMethod::Crystal;
    frames.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
    frames.settings.antialiasing = settings::Antialiasing::Off;
    frames.resize(size);
    let eye = Vec3::new(0., 1.2, 2.5);
    let target_pt = Vec3::new(0., 0.1, -4.5);
    frames.input.camera.eye = eye;
    frames.input.camera.view = camera::rh::view::look_at_mat4(eye, target_pt, Vec3::Y);
    frames.render(8, true);

    let composite = frames.composite();
    let cx = size[0] / 2;
    // Project the shoreline seam (0, 0, -4) into pixel Y.
    let vp = frames.input.camera.projection * frames.input.camera.view;
    let seam_clip = vp * Vec3::new(0., 0., -4.).extend(1.);
    let seam_ndc_y = seam_clip.y / seam_clip.w;
    let seam_y = ((0.5 - 0.5 * seam_ndc_y) * size[1] as f32).ceil() as u32;

    // 1. Immediately below the seam (1..=3 px), the perpendicular contact
    //    reflection must hit the bright step instead of dropping to black sky
    //    from an unconditional 2 px self-reflection rejection.
    let contact_min = (seam_y..=(seam_y + 2))
        .map(|y| luminance(composite[(y * size[0] + cx) as usize]))
        .fold(f32::INFINITY, f32::min);
    eprintln!("crystal shoreline contact (seam_y={seam_y}): min_luma={contact_min:.4}");
    assert!(
        contact_min > 0.5,
        "crystal dropped shoreline contact reflection within 2px of seam (seam_y={seam_y}, min_luma={contact_min:.4})"
    );

    // 2. Across the next 20 rows below the seam (spanning Step 1, the
    //    horizontal top ledge, and Step 2), there must be zero black gaps
    //    caused by stopping on the back-facing horizontal ledge.
    let mut gap_rows = Vec::new();
    for y in seam_y..(seam_y + 20) {
        let luma = luminance(composite[(y * size[0] + cx) as usize]);
        if luma < 0.5 {
            gap_rows.push((y, luma));
        }
    }
    eprintln!("crystal stepped terrace reflection gap rows in [seam_y..+20): {gap_rows:?}");
    assert!(
        gap_rows.is_empty(),
        "crystal left sky gaps between reflected terraced steps: {gap_rows:?}"
    );
}

/// U-12 / M-11: A blended receiver (water-like transmissive surface with
/// `receives_screen_space_reflections: true` and `keeps_specular: true`) owns
/// its depth and motion vectors in `receiver_fs` and must not permanently mark
/// FSR3's reactive mask, so stationary water and its shoreline remain
/// temporally stable under FSR3 NativeAa while departing reflections still
/// clear cleanly.
#[test]
fn blended_receiver_is_temporally_stable_under_fsr3_and_clears_on_departure() {
    let size = [256, 160];
    let mut seabed_mat = material([0.08, 0.14, 0.16, 1.], 0., 0.9);
    seabed_mat.unlit = true;
    let mut water_mat = material([0.06, 0.18, 0.24, 0.6], 0., 0.0);
    water_mat.transmission = 0.75;
    water_mat.thickness = 1.0;
    water_mat.ior = 1.333;
    water_mat.alpha = sgl_3d::AlphaMode::Blend {
        receives_screen_space_reflections: true,
        keeps_specular: true,
    };
    let mut wall_mat = material([1.6, 1.4, 1.0, 1.], 0., 1.0);
    wall_mat.unlit = true;

    let seabed = quad(
        [
            Vec3::new(-8., -1.5, 4.),
            Vec3::new(8., -1.5, 4.),
            Vec3::new(8., -1.5, -16.),
            Vec3::new(-8., -1.5, -16.),
        ],
        Vec3::Y,
        0,
    );
    let water = quad(
        [
            Vec3::new(-8., 0., 4.),
            Vec3::new(8., 0., 4.),
            Vec3::new(8., 0., -8.),
            Vec3::new(-8., 0., -8.),
        ],
        Vec3::Y,
        1,
    );
    let wall = Asset {
        meshes: vec![quad(
            [
                Vec3::new(-4., 0., -8.),
                Vec3::new(4., 0., -8.),
                Vec3::new(4., 3., -8.),
                Vec3::new(-4., 3., -8.),
            ],
            Vec3::Z,
            0,
        )],
        materials: vec![wall_mat],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let world_asset = Asset {
        meshes: vec![seabed, water],
        materials: vec![seabed_mat, water_mat],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };

    let Some(mut frames) =
        Frames::with_models_fsr(world_asset, vec![wall], environment(0.25), true, size)
    else {
        return;
    };
    let wall_model = frames.models[0];
    let wall_instance = frames
        .scene
        .add_instance(
            &frames.device,
            &frames.queue,
            shown(wall_model),
            Mobility::Static,
        )
        .unwrap();
    frames.settings.antialiasing = settings::Antialiasing::Fsr3;
    frames.settings.fsr_quality = settings::FsrQuality::NativeAa;
    frames.settings.reflection_method = settings::ReflectionMethod::Crystal;
    frames.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
    frames.resize(size);
    if frames.view.antialiasing_in_effect(&frames.settings) != settings::Antialiasing::Fsr3 {
        eprintln!("skipping: FSR3 does not run on this adapter");
        return;
    }

    let eye = Vec3::new(0., 1.1, 2.0);
    let target_pt = Vec3::new(0., 0.1, -8.0);
    frames.input.camera.eye = eye;
    frames.input.camera.view = camera::rh::view::look_at_mat4(eye, target_pt, Vec3::Y);
    frames.render(24, true);

    let mut snaps: Vec<Vec<[u8; 4]>> = Vec::with_capacity(12);
    for _ in 0..12 {
        frames.render(1, false);
        snaps.push(frames.output_rgba());
    }
    let mut max_ptp = 0u8;
    let mut gt12 = 0usize;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    // Lower half covers the water surface and shoreline reflection.
    for y in (size[1] / 2 + 4)..(size[1] - 4) {
        for x in 16..(size[0] - 16) {
            let idx = (y * size[0] + x) as usize;
            let mut d = 0u8;
            for c in 0..3 {
                let lo = snaps.iter().map(|s| s[idx][c]).min().unwrap();
                let hi = snaps.iter().map(|s| s[idx][c]).max().unwrap();
                d = d.max(hi - lo);
            }
            max_ptp = max_ptp.max(d);
            if d > 12 {
                gt12 += 1;
            }
            sum_sq += f64::from(d) * f64::from(d);
            count += 1;
        }
    }
    let rms = (sum_sq / count as f64).sqrt();
    eprintln!(
        "blended receiver FSR3 NativeAa stability: max_ptp={max_ptp}, gt12={gt12}, rms={rms:.3}"
    );
    assert!(
        gt12 == 0 && rms < 2.0,
        "blended receiver jittered under FSR3 NativeAa: max_ptp={max_ptp}, gt12={gt12}, rms={rms:.3}"
    );

    // Confirm the reflection is present before departure and clears after hiding the wall.
    let probe_idx = ((size[1] * 3 / 4) * size[0] + size[0] / 2) as usize;
    let before_luma = snaps.last().unwrap()[probe_idx][0];
    frames
        .scene
        .set_instance(
            &frames.queue,
            wall_instance,
            InstanceState {
                model: wall_model,
                pose: Mat4::IDENTITY,
                visible: false,
                capture_visible: false,
            },
        )
        .unwrap();
    frames.render(6, false);
    let after = frames.output_rgba();
    let after_luma = after[probe_idx][0];
    eprintln!("blended receiver FSR3 departure: before_r={before_luma}, after_r={after_luma}");
    assert!(
        before_luma > after_luma.saturating_add(15),
        "expected reflected wall to clear after departure: before_r={before_luma}, after_r={after_luma}"
    );
}

// The doorway's virtual image in the side wall x=0.4 is at x=1.43.
// The corresponding wall point is about 2.2 m from the opening. A five
// degree turn hides the light source but keeps that wall point visible.
// Check pre-TAA HDR under real jitter, including the half-resolution
// representative changes. The glossy lower half must still reflect it.
#[test]
fn rough_wall_keeps_its_light_as_a_bright_opening_leaves_the_screen() {
    let mut rough = material([0.8, 0.8, 0.8, 1.], 0.55, 1.);
    rough.normal_texture = Some(MaterialTexture::new(0));
    rough.mr_texture = Some(MaterialTexture::new(1));
    let mut asset = world(rough, 10.);
    let wall = |bottom: f32, top: f32, index: usize| {
        let mut mesh = quad(
            [(-3., bottom), (-0.2, bottom), (-0.2, top), (-3., top)]
                .map(|(z, y)| Vec3::new(0.4, y, z)),
            Vec3::NEG_X,
            index,
        );
        for vertex in &mut mesh.vertices {
            vertex.tangent = [0., 0., 1., 1.];
            vertex.uv = [vertex.position[2], vertex.position[1]];
        }
        mesh
    };
    asset.meshes[0] = wall(0., 1., 0);
    asset.meshes[1] = quad(
        [(-0.72, -0.8), (-0.54, -0.8), (-0.54, 0.8), (-0.72, 0.8)]
            .map(|(x, y)| Vec3::new(x, y, -2.66)),
        Vec3::Z,
        1,
    );
    asset.meshes.push(wall(-1., 0., 2));
    asset.materials.push(smooth_metal());
    let normals = image::RgbaImage::from_fn(64, 64, |x, y| {
        let tilt = if (x / 8 + y / 8).is_multiple_of(2) {
            124
        } else {
            132
        };
        image::Rgba([tilt, 128, 255, 255])
    });
    let mr = image::RgbaImage::from_fn(64, 64, |x, y| {
        // One strip alternates across 0.4 by one 8-bit roughness
        // level in each direction. The rest spans the old 0.7 boundary.
        let roughness = if y < 4 {
            if (x + y).is_multiple_of(2) { 101 } else { 103 }
        } else if (x / 8 + y / 8).is_multiple_of(2) {
            158
        } else {
            199
        };
        image::Rgba([255, roughness, 255, 255])
    });
    asset
        .images
        .extend([normals, mr].map(sgl_3d::asset::Image::Rgba8));
    let Some(mut frames) = Frames::new(asset, environment(0.125), true, SIZE) else {
        return;
    };
    frames.settings.screen_space_reflections = settings::ScreenSpaceReflections::Half;
    frames.settings.antialiasing = settings::Antialiasing::Taa;
    frames.settings.ambient_occlusion = settings::AmbientOcclusionQuality::Off;
    for method in METHODS {
        frames.settings.reflection_method = method;
        // Track each point separately. Different points deliberately have
        // different material properties.
        let mut range = [(f32::INFINITY, 0_f32); 13];
        let mut gloss = 0_f32;
        let mut end = 0_f32;
        for i in 0..48 {
            let yaw = (23. + 5. * ((i as f32 - 16.) / 8.).clamp(0., 1.)).to_radians();
            frames.input.camera.eye = Vec3::ZERO;
            frames.input.camera.view = camera::rh::view::look_at_mat4(
                Vec3::ZERO,
                Vec3::new(yaw.sin(), 0., -yaw.cos()),
                Vec3::Y,
            );
            frames.render(1, i == 0);
            if i < 8 {
                continue;
            }
            let c = frames.composite();
            let sample = |y| frames.luminance_at(&c, Vec3::new(1.43, y, -2.66));
            for (index, (low, high)) in range.iter_mut().enumerate() {
                let luma = sample((index + 1) as f32 * 0.05);
                *low = low.min(luma);
                *high = high.max(luma);
            }
            if i < 16 {
                gloss = gloss.max(sample(-0.4));
            }
            end = sample(-0.4);
        }
        for (low, high) in range {
            assert!(
                low > 0. && low >= 0.9 * high,
                "{method:?} rough wall under jitter and during pan: {low}..{high}"
            );
        }
        assert!(
            gloss > 1. && end < 0.5 * gloss,
            "{method:?} bright opening must be reflected by glossy wall before leaving the view: {gloss} -> {end}"
        );
    }
}

// An unlit warm edge against black has no Cg variation but high Co contrast.
// SDK-P39's old chroma disk let a rounding error in Cg drag Co to the
// jittered neighbourhood mean, flashing red on the stationary silhouette.
// Measure the presented edges and their reflections over a Quality cycle.
#[test]
fn stationary_velvet_floor_and_warm_edges_under_fsr3_quality() {
    let size = [288, 192];
    let Some(mut frames) = Frames::with_models_fsr(
        glossy_floor(0.12),
        vec![warm_pillars()],
        environment(1. / 256.),
        true,
        size,
    ) else {
        return;
    };
    let pillars = frames.models[0];
    let instance = frames
        .scene
        .add_instance(
            &frames.device,
            &frames.queue,
            shown(pillars),
            Mobility::Static,
        )
        .unwrap();
    frames.settings.reflection_method = settings::ReflectionMethod::Velvet;
    frames.settings.screen_space_reflections = settings::ScreenSpaceReflections::Half;
    frames.settings.antialiasing = settings::Antialiasing::Fsr3;
    frames.settings.fsr_quality = settings::FsrQuality::Quality;
    frames.settings.sharpening = settings::Sharpening::On;
    frames.settings.sharpness = 0.8;
    frames.resize(size);
    if frames.view.antialiasing_in_effect(&frames.settings) != settings::Antialiasing::Fsr3 {
        eprintln!("skipping: FSR3 does not run on this adapter");
        return;
    }
    let eye = Vec3::new(0., 0.65, 2.);
    frames.input.camera.eye = eye;
    frames.input.camera.view =
        camera::rh::view::look_at_mat4(eye, Vec3::new(0., 0.45, -6.), Vec3::Y);
    // The top band crosses the pillars, the bottom one their reflected images.
    // Leave the horizon and the contact edge out of both.
    let w = size[0] as usize;
    let regions = [34 * w..86 * w, 112 * w..180 * w];
    let phases = 18;
    frames.render(4 * phases, true);
    let mut previous = frames.output_rgba();
    let mut peak = [0; 2];
    let mut step = [0; 2];
    let mut peak_sdr = [0f32; 2];
    let mut last_hdr = frames.texels::<4>(frames.target(DiagnosticTarget::Antialiased));
    for _ in 0..phases {
        frames.render(1, false);
        let current = frames.output_rgba();
        let hdr = frames.texels::<4>(frames.target(DiagnosticTarget::Antialiased));
        for (j, region) in regions.iter().enumerate() {
            for i in region.clone() {
                peak[j] = peak[j].max(current[i][0]);
                step[j] = step[j].max(current[i][0].abs_diff(previous[i][0]));
                let sdr = |v: f32| v / (1. + v);
                peak_sdr[j] = peak_sdr[j].max((sdr(hdr[i][0]) - sdr(last_hdr[i][0])).abs());
            }
        }
        previous = current;
        last_hdr = hdr;
    }
    frames
        .scene
        .set_instance(
            &frames.queue,
            instance,
            InstanceState {
                visible: false,
                capture_visible: false,
                ..shown(pillars)
            },
        )
        .unwrap();
    frames.render(6, false);
    let gone = frames.output_rgba();
    // Measure energy over the same lit footprint before and after departure,
    // as in the Crystal case above.
    let residual = regions.map(|region| {
        let mut before = 0u64;
        let mut after = 0u64;
        for i in region {
            before += u64::from(previous[i][0]);
            after += u64::from(gone[i][0]);
        }
        after as f64 / before as f64
    });
    eprintln!(
        "stationary warm pillars and floor: {peak:?}, max step {step:?}, sdr {peak_sdr:?}, residual {residual:?}"
    );
    // One Quality cycle samples each output pixel eight times on average
    // (18 / 1.5²). A single settled step in the HDR blend space must stay
    // below a full-contrast sample's share of that cycle.
    assert!(
        peak_sdr.into_iter().all(|x| x < 1. / 8.),
        "warm-edge flash: {peak_sdr:?}"
    );
    // Both the pillars and their reflections must be bright, then leave
    // the dark background visible without resetting the camera.
    for j in 0..2 {
        assert!(
            peak[j] > 128 && residual[j] < 0.25,
            "band {j}: {peak:?}, residual {residual:?}"
        );
    }
}

// A comb of luminous trim over dark posts and its inverse, a cage in
// front of a bright lamp. Both leading edges are narrower than one
// Quality input sample. The slight lean sweeps through subpixel phases.
#[test]
fn fsr_quality_resolves_subpixel_strips_and_bars() {
    // A single missed bar in front of a very bright filament can
    // dominate a scene-linear average even at low feedback.
    for peak in [4., 40.] {
        subpixel_strips_and_bars(peak, settings::Antialiasing::Fsr3);
    }
}

#[test]
fn taa_resolves_subpixel_strips_and_bars() {
    for peak in [4., 40.] {
        subpixel_strips_and_bars(peak, settings::Antialiasing::Taa);
    }
}

fn subpixel_strips_and_bars(peak: f32, aa: settings::Antialiasing) {
    let size = [288, 192];
    let mut dark = material([0.001, 0.001, 0.001, 1.], 0., 1.);
    dark.unlit = true;
    let mut light = dark.clone();
    light.base = [peak, peak * 0.5, peak * 0.1125, 1.];
    let mut medium = dark.clone();
    medium.base = [0.4, 0.22, 0.13, 1.];
    let asset = |meshes, materials| Asset {
        materials,
        meshes,
        images: Vec::new(),
        rig: Default::default(),
        lights: Default::default(),
        instanced: Vec::new(),
        ignored: Vec::new(),
    };
    let mut features = asset(Vec::new(), vec![light, dark, medium]);
    // One display pixel at the front face, 8 m from the eye.
    let pixel = 16. * 0.5f32.tan() / size[1] as f32;
    let rect = |x: f32, width: f32, depth: f32, mat: usize| {
        let h = 4.;
        let left = (x - width * 0.5) * pixel;
        let right = (x + width * 0.5) * pixel;
        quad(
            [(left, -h), (right, -h), (right, h), (left, h)]
                .map(|(u, v)| Vec3::new(u + v * 0.005, v, depth)),
            Vec3::Z,
            mat,
        )
    };
    for i in 0..34 {
        let x = -111.0 + i as f32 * 2.73;
        features.meshes.push(rect(x, 0.75, -6., 0));
        features.meshes.push(rect(-x, 1.0, -6., 1));
        for side in [x, -x] {
            features.meshes.push(rect(side - 1.2, 0.45, -6.02, 2));
            features.meshes.push(rect(side + 1.2, 1.5, -6.02, 2));
        }
    }
    // Fine horizontal shading remains after the instance disappears.
    // An empty, flat backdrop would hide ghosts on textured surfaces.
    let mut materials = features.materials.clone();
    for (index, scale) in [(0, 0.9), (1, 2.)] {
        let mut stripe = materials[index].clone();
        for channel in &mut stripe.base[..3] {
            *channel *= scale;
        }
        materials.push(stripe);
    }
    let mut panels = vec![rect(70., 138., -6.1, 0), rect(-70., 138., -6.1, 1)];
    for i in -12..12 {
        let y = i as f32 * 3. * pixel;
        for (side, mat) in [(1., 3), (-1., 4)] {
            let x = side * 70.;
            panels.push(quad(
                [
                    (x - 69., y),
                    (x + 69., y),
                    (x + 69., y + 1.5 * pixel),
                    (x - 69., y + 1.5 * pixel),
                ]
                .map(|(u, v)| Vec3::new(u * pixel, v, -6.09)),
                Vec3::Z,
                mat,
            ));
        }
    }
    let backdrop = asset(panels, materials);
    let make = if aa == settings::Antialiasing::Fsr3 {
        Frames::with_models_fsr
    } else {
        Frames::with_models
    };
    let Some(mut f) = make(
        backdrop,
        vec![features],
        environment(1. / 256.),
        false,
        size,
    ) else {
        return;
    };
    let model = f.models[0];
    let id = f
        .scene
        .add_instance(&f.device, &f.queue, shown(model), Mobility::Static)
        .unwrap();
    f.settings.antialiasing = aa;
    f.settings.fsr_quality = settings::FsrQuality::Quality;
    f.settings.sharpening = settings::Sharpening::On;
    f.settings.sharpness = 0.8;
    f.resize(size);
    if f.view.antialiasing_in_effect(&f.settings) != aa {
        return;
    }
    let eye = Vec3::new(0., 0., 2.);
    f.input.camera.eye = eye;
    f.input.camera.view = camera::rh::view::look_at_mat4(eye, Vec3::new(0., 0., -6.), Vec3::Y);
    let crop = |f: &Frames, target| {
        let hdr = f.texels::<4>(f.target(target));
        // Work in bounded red before tone mapping and RCAS.
        [15, 160].map(|left| {
            (70..122)
                .flat_map(|y| (left..left + 113).map(move |x| y * 288 + x))
                .map(|i| hdr[i][0] / (1. + hdr[i][0]))
                .collect::<Vec<_>>()
        })
    };
    let read = |f: &Frames| crop(f, DiagnosticTarget::Antialiased);
    let raw = |f: &Frames| {
        (aa == settings::Antialiasing::Taa).then(|| crop(f, DiagnosticTarget::Composite))
    };
    f.render(72, true);
    let mut previous = read(&f);
    let mut points = raw(&f);
    let mut energy = [0f64; 2];
    let mut step = [0f32; 2];
    // Measure at least two full jitter cycles. Keep the warm-pillar
    // single-step limit on solid bars and both FSR bands.
    for _ in 0..36 {
        f.render(1, false);
        let now = read(&f);
        for j in 0..2 {
            for (x, y) in now[j].iter().zip(&previous[j]) {
                step[j] = step[j].max((x - y).abs());
            }
        }
        if let Some(next) = raw(&f) {
            // The 0.75 px strips can disappear from an entire footprint.
            // Integrate their temporal modulation against unfiltered jitter.
            for (i, (a, b)) in [
                (&previous[0], &now[0]),
                (&points.as_ref().unwrap()[0], &next[0]),
            ]
            .into_iter()
            .enumerate()
            {
                energy[i] += a
                    .iter()
                    .zip(b)
                    .map(|(v, w)| f64::from(v - w).powi(2))
                    .sum::<f64>();
            }
            points = Some(next);
        }
        previous = now;
    }
    eprintln!("strip/bar peak {peak}, step {step:?}");
    f.scene
        .set_instance(
            &f.queue,
            id,
            InstanceState {
                visible: false,
                capture_visible: false,
                ..shown(model)
            },
        )
        .unwrap();
    if aa == settings::Antialiasing::Taa {
        // In the textured backdrop the panel stripes survive removal.
        // Compare with the actual two panel radiances in each crop.
        f.render(1, false);
        let panel = raw(&f).unwrap();
        for (band, resolved) in read(&f).iter().enumerate() {
            let low = panel[band].iter().copied().fold(f32::INFINITY, f32::min);
            let high = panel[band].iter().copied().fold(0., f32::max);
            assert!(
                resolved.iter().all(|v| (low..=high).contains(v)),
                "band {band}: residual outside {low}..{high}"
            );
        }
        f.render(5, false);
    } else {
        f.render(6, false);
    }
    let gone = read(&f);
    f.scene.set_instance(&f.queue, id, shown(model)).unwrap();
    f.render(6, false);
    let back = read(&f);

    // Integrate the front faces analytically across each scanline. All
    // 34 strips are wholly inside the crop, independent of lean. Rear
    // bevels only add contrast. Require at least half the ideal signal
    // even on reappearance, and less than a quarter after removal.
    let white = peak / (1. + peak);
    let black = 0.001 / 1.001;
    for (j, width) in [0.75, 1.].into_iter().enumerate() {
        let ideal = (white - black) * 34. * width / 113.;
        let contrast = |samples: &[f32]| {
            let mean = samples.iter().sum::<f32>() / samples.len() as f32;
            if j == 0 { mean - black } else { white - mean }
        };
        let settled = contrast(&previous[j]);
        let removed = contrast(&gone[j]);
        let restored = contrast(&back[j]);
        eprintln!("band {j}: settled {settled}, removed {removed}, restored {restored}");
        assert!(
            settled > ideal / 2. && restored > ideal / 2. && removed.abs() < ideal / 4.,
            "band {j}: ideal {ideal}, settled {settled}, removed {removed}, restored {restored}"
        );
    }
    if aa == settings::Antialiasing::Taa {
        // A complete miss can replace both bevel and front face with
        // the wall. Require at least half the raw modulation energy
        // removed over two cycles, plus a separate peak bound on bars.
        assert!(energy[0] < energy[1] / 2., "strip modulation {energy:?}");
        assert!(step[1] < 1. / 16., "bar flash: {step:?}");
    } else {
        assert!(step[0] < 1. / 8., "strip flash: {step:?}");
        assert!(step[1] < 1. / 8., "bar flash: {step:?}");
    }
}

// A separate basin changes the camera's fog pass. It cannot remove the
// incident panel's fog from the radiance traced by a dry mirror.
#[test]
fn distant_water_preserves_a_dry_mirrors_fogged_incident_radiance() {
    let Some(mut f) = Frames::new(world(smooth_metal(), 4.), environment(0.), true, SIZE) else {
        return;
    };
    f.settings.atmosphere = true;
    f.input.atmosphere = true;
    f.input.fog = sgl_3d::Fog {
        density: 0.1,
        albedo: [0.; 3],
        ambient: 0.,
        length: 16.,
        ..Default::default()
    };
    let mut water = material([1.; 4], 0., 0.);
    water.alpha = sgl_3d::AlphaMode::Blend {
        receives_screen_space_reflections: true,
        keeps_specular: true,
    };
    water.transmission = 1.;
    let surface = f
        .scene
        .add_materials(&f.device, &f.queue, &[water], &[])
        .unwrap()[0];
    let medium = sgl_3d::WaterMedium {
        field_origin: None,
        ocean: None,
        surface,
        bounds: [Vec3::new(3., -2., -9.), Vec3::new(5., 0., -7.)],
        extinction: Vec3::ONE,
        in_scattering: Vec3::ZERO,
        field: None,
        style: Default::default(),
    };
    for method in METHODS {
        f.settings.reflection_method = method;
        let [off, on] = [None, Some(medium)].map(|water| {
            f.scene.set_water_medium(water).unwrap();
            f.render(FRAMES, true);
            f.luminance_at(&f.composite(), PANEL_MIRROR)
        });
        assert!(
            off > 0.25 && (on - off).abs() < 0.01,
            "{method:?} reflected panel off {off} on {on}"
        );
    }
}
