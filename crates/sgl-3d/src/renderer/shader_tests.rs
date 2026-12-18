//! Programmable surfaces (`Scene::add_shader`) observed at real boundaries:
//! frames rendered, submitted and finished through `Renderer::render`, and
//! their depth, surface depth, motion and composite read back. Each oracle
//! is the test's own analytic surface, projected through its own camera:
//! the fixture shader (`test_support::TEST_SHADER`) moves a flat quad along
//! a direction by its parameters, its time, its vertices' data and its
//! instance's, so the displaced quad is a plane the CPU intersects each
//! pixel's ray with.
use crate::asset::{self, Vertex};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::test_support::{self, TestShaderParams, add_test_shader, read, set_test_params};
use crate::{
    AlphaMode, Camera, FrameInput, InstanceId, InstanceState, MaterialId, MaterialShader, Mobility,
    ModelMesh, PreparedModel, Scene, SceneError, ShaderSource,
};
use glam::{DVec3, DVec4, Mat4, Vec3};

pub(super) const SIZE: [u32; 2] = [32, 32];

/// Settings that leave the frame's targets as the geometry wrote them: no
/// antialiasing (no jitter), bloom, ambient occlusion or atmosphere.
pub(super) fn settings() -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ambient_occlusion: settings::AmbientOcclusionQuality::Off,
        ..Settings::default()
    }
}

/// `settings` with screen-space reflections, whose receivers write the
/// surface depth.
fn receiving() -> Settings {
    Settings {
        screen_space_reflections: settings::ScreenSpaceReflections::Full,
        reflection_method: settings::ReflectionMethod::Velvet,
        ..settings()
    }
}

/// A renderer whose frames are rendered, submitted and finished as a
/// game's are, and its scene.
pub(super) struct Harness {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: TestRenderer,
    pub settings: Settings,
    pub output: wgpu::TextureView,
    pub scene: Scene,
}

impl Harness {
    pub fn new(settings: Settings) -> Option<Self> {
        Some(Self::on(test_support::device()?, settings))
    }

    pub fn on((device, queue): (wgpu::Device, wgpu::Queue), settings: Settings) -> Self {
        let renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let output = crate::view::targets::target(
            &device,
            "shader frames",
            SIZE,
            crate::shading::gbuffer::COLOR,
        );
        let scene = Scene::new(&device, &queue);
        Self {
            device,
            queue,
            renderer,
            settings,
            output,
            scene,
        }
    }

    /// Renders, submits and finishes a frame of `input`.
    pub fn frame(&mut self, input: &FrameInput) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            &mut self.scene,
            input,
            &self.settings,
            &self.output,
            None,
        );
        self.queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
    }

    /// A depth texture's texels.
    fn depths(&self, texture: &wgpu::Texture) -> Vec<f32> {
        bytemuck::cast_slice(&read(&self.device, &self.queue, texture, 4)).to_vec()
    }

    /// The opaque depth.
    fn depth(&self) -> Vec<f32> {
        self.depths(self.renderer.targets().depth.texture())
    }

    /// The surface depth: the opaque depth with the receivers over it.
    fn surface_depth(&self) -> Vec<f32> {
        let surface = self.renderer.targets().surface.as_ref().expect("receivers");
        self.depths(surface.depth.texture())
    }

    /// The motion target's texels.
    fn motion(&self) -> Vec<[f32; 2]> {
        let texels = read(
            &self.device,
            &self.queue,
            self.renderer.targets().motion.texture(),
            8,
        );
        texels
            .chunks_exact(8)
            .map(|texel| [test_support::half(texel), test_support::half(&texel[2..])])
            .collect()
    }

    /// The composite's texels, HDR before exposure and tone mapping.
    pub fn composite(&self) -> Vec<[f32; 4]> {
        let texels = read(
            &self.device,
            &self.queue,
            self.renderer.targets().composite.texture(),
            8,
        );
        texels
            .chunks_exact(8)
            .map(|texel| std::array::from_fn(|channel| test_support::half(&texel[channel * 2..])))
            .collect()
    }

    /// A material of `values`, with its identity.
    pub fn material(&mut self, values: asset::Material) -> MaterialId {
        let (device, queue) = (&self.device, &self.queue);
        self.scene
            .add_materials(device, queue, &[values], &[])
            .unwrap_or_else(|error| panic!("{error}"))[0]
    }

    /// A material of `values` drawn through `shader`, whose vertices move
    /// at most `bound`, with its identity.
    pub fn shaded(
        &mut self,
        values: asset::Material,
        shader: crate::ShaderId,
        bound: f32,
    ) -> MaterialId {
        let material = self.material(values);
        test_support::set_shader(&mut self.scene, &self.queue, material, (shader, bound));
        material
    }

    /// A static instance of `mesh`'s quad drawn with `material`, its
    /// vertices carrying `data` (none where empty), with `instance` its
    /// shader data.
    pub fn place(
        &mut self,
        (vertices, data): (Vec<Vertex>, Vec<[f32; 4]>),
        material: MaterialId,
        instance: [f32; 4],
    ) -> InstanceId {
        let (device, queue) = (&self.device, &self.queue);
        let mesh = ModelMesh {
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            material,
            deformation: Default::default(),
        };
        let prepared = PreparedModel::with_shader_data(vec![mesh], vec![data]).unwrap();
        let model = self.scene.add_model(device, queue, prepared).unwrap();
        let id = self
            .scene
            .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
            .unwrap();
        self.scene
            .set_instance_shader_data(queue, id, instance)
            .unwrap();
        id
    }
}

/// A quad in the plane y = 0 over `x` and `z`, facing +Y, its vertices'
/// shader data `slope` times their x.
fn ground(x: [f32; 2], z: [f32; 2], slope: f32) -> (Vec<Vertex>, Vec<[f32; 4]>) {
    let corners = [(x[0], z[1]), (x[1], z[1]), (x[1], z[0]), (x[0], z[0])];
    let vertices = corners
        .map(|(x, z)| Vertex {
            position: [x, 0., z],
            normal: [0., 1., 0.],
            color: [1.; 4],
            ..bytemuck::Zeroable::zeroed()
        })
        .to_vec();
    let data = corners.map(|(x, _)| [slope * x, 0., 0., 0.]).to_vec();
    (vertices, data)
}

/// A quad in the plane z = `z` over `x` and `y`, facing +Z.
pub(super) fn wall(x: [f32; 2], y: [f32; 2], z: f32) -> (Vec<Vertex>, Vec<[f32; 4]>) {
    let corners = [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])];
    let vertices = corners
        .map(|(x, y)| Vertex {
            position: [x, y, z],
            normal: [0., 0., 1.],
            color: [1.; 4],
            ..bytemuck::Zeroable::zeroed()
        })
        .to_vec();
    (vertices, Vec::new())
}

/// A double-sided lit white material.
fn opaque() -> asset::Material {
    asset::Material {
        base: [0.8, 0.8, 0.8, 1.],
        metallic: 0.,
        double_sided: true,
        ..Default::default()
    }
}

/// A blended receiver of screen-space reflections.
fn receiver() -> asset::Material {
    asset::Material {
        alpha: AlphaMode::Blend {
            receives_screen_space_reflections: true,
            keeps_specular: true,
        },
        ..opaque()
    }
}

/// A camera above and in front of the origin, looking at it.
fn looking_down() -> Camera {
    let eye = Vec3::new(0., 4., 6.);
    Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: crate::perspective(1., 1., 0.1),
        eye,
    }
}

/// A frame of `camera` at `time`, with a black backdrop.
pub(super) fn frame(camera: Camera, time: f64) -> FrameInput {
    let mut input = FrameInput::new(camera);
    input.elapsed_seconds = time;
    input.backdrop = crate::Backdrop::Color([0.; 3]);

    input
}

/// The ray of `camera` through the centre of pixel `pixel`: its origin on
/// the near plane and its direction, in f64.
pub(super) fn ray(camera: &Camera, [x, y]: [u32; 2]) -> (DVec3, DVec3) {
    let clip_from_world = (camera.projection * camera.view).as_dmat4();
    let world_from_clip = clip_from_world.inverse();
    let ndc_x = (f64::from(x) + 0.5) / f64::from(SIZE[0]) * 2. - 1.;
    let ndc_y = 1. - (f64::from(y) + 0.5) / f64::from(SIZE[1]) * 2.;
    let at = |depth: f64| {
        let p = world_from_clip * DVec4::new(ndc_x, ndc_y, depth, 1.);
        p.truncate() / p.w
    };
    let (near, beyond) = (at(1.), at(0.5));
    (near, (beyond - near).normalize())
}

/// Where `ray` meets the plane y = `a` + `b` x.
fn meets((origin, direction): (DVec3, DVec3), (a, b): (f64, f64)) -> DVec3 {
    let normal = DVec3::new(-b, 1., 0.);
    let t = (a - normal.dot(origin)) / normal.dot(direction);
    origin + direction * t
}

/// `point`'s device depth through `camera`, and its position on screen in
/// motion's units (UV, +Y down).
fn project(camera: &Camera, point: DVec3) -> (f64, [f64; 2]) {
    let clip = (camera.projection * camera.view).as_dmat4() * point.extend(1.);
    (
        clip.z / clip.w,
        [clip.x / clip.w * 0.5, -clip.y / clip.w * 0.5],
    )
}

pub(super) fn texel<T: Copy>(texels: &[T], [x, y]: [u32; 2]) -> T {
    texels[(y * SIZE[0] + x) as usize]
}

fn assert_depth(observed: f32, expected: f64, label: &str) {
    assert!(
        (f64::from(observed) - expected).abs() <= 2e-4 * expected,
        "{label}: depth {observed}, expected {expected}"
    );
}

/// Pixels spread over the target.
const PIXELS: [[u32; 2]; 5] = [[4, 12], [27, 12], [16, 16], [6, 26], [25, 27]];

// Plausible defects: the shader's vertex function not applied, applied in
// one pass only, or given another vertex's or instance's data (the
// per-vertex stream or the object record wired to the wrong vertex,
// instance or word). The oracle is the test's own surface: two quads, each
// lifted along +Y by the parameters' lift, its vertices' data (0.1 times
// their x, which tilts it) and its instance's (0.5 on the left, 1 on the
// right), so each is the plane y = 0.25 + c + 0.1 x, which the CPU
// intersects each pixel's ray with through the frame's camera. The opaque
// depth holds the nearer plane at every pixel; the receiver pass's surface
// depth holds a blended receiver's plane alike.
#[test]
fn the_vertex_function_places_the_surface_in_every_camera_pass() {
    let Some(mut harness) = Harness::new(receiving()) else {
        return;
    };
    let params = TestShaderParams {
        direction: [0., 1., 0.],
        lift: 0.25,
        ..Default::default()
    };
    let camera = looking_down();
    let halves: [([f32; 2], f32); 2] = [([-8., 0.], 0.5), ([0., 8.], 1.)];
    for (kind, receives) in [("opaque", false), ("receiver", true)] {
        harness.scene = Scene::new(&harness.device, &harness.queue);
        let shader = add_test_shader(&mut harness.scene);
        let values = if receives { receiver() } else { opaque() };
        let material = harness.shaded(values, shader, 2.);
        set_test_params(&mut harness.scene, &harness.queue, material, params);
        for (x, instance) in halves {
            harness.place(ground(x, [-8., 8.], 0.1), material, [instance, 0., 0., 0.]);
        }
        harness.frame(&frame(camera, 0.));
        let depths = if receives {
            harness.surface_depth()
        } else {
            harness.depth()
        };
        let mut checked = 0;
        for pixel in PIXELS {
            // The plane whose quad the pixel's ray meets on its own half.
            let expected = halves.iter().find_map(|&(x, instance)| {
                let hit = meets(ray(&camera, pixel), (0.25 + f64::from(instance), 0.1));
                (hit.x > f64::from(x[0]) + 0.3 && hit.x < f64::from(x[1]) - 0.3)
                    .then(|| project(&camera, hit).0)
            });
            if let Some(expected) = expected {
                assert_depth(
                    texel(&depths, pixel),
                    expected,
                    &format!("{kind} {pixel:?}"),
                );
                checked += 1;
            }
        }
        assert!(checked >= 4, "{kind}: the pixels lie on the quads");
    }
}

// Plausible defects: the evaluation motion is measured from takes this
// frame's time, parameters or instance data, or the last submitted frame's
// are not kept as scene and renderer history, so a surface the shader
// moves writes no motion, or one it stopped moving writes some. The oracle
// is the test's surface through its own camera: a ground lifted by
// 0.5 sin(2 t), then by a lift its parameters change, then by its
// instance's data, at frames whose time, parameters and data the test
// chooses; each pixel's motion is where its point of this frame's plane lay
// on the last frame's plane (straight below it), projected.
#[test]
fn motion_follows_the_shaders_time_and_parameters() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let shader = add_test_shader(&mut harness.scene);
    let material = harness.shaded(opaque(), shader, 2.);
    let instance = harness.place(ground([-8., 8.], [-8., 8.], 0.), material, [0.; 4]);
    let camera = looking_down();
    let waving = TestShaderParams {
        direction: [0., 1., 0.],
        amplitude: 0.5,
        frequency: 2.,
        ..Default::default()
    };
    let height = |params: TestShaderParams, time: f64, data: f32| {
        f64::from(params.lift)
            + f64::from(params.amplitude) * (f64::from(params.frequency) * time).sin()
            + f64::from(data)
    };
    let lifted = TestShaderParams {
        direction: [0., 1., 0.],
        lift: 0.2,
        ..Default::default()
    };
    // Each step: the parameters and instance data set before it, its time,
    // and the plane's height in the step before.
    let steps = [
        (waving, 0., 0.3, None),
        (waving, 0., 0.55, Some(height(waving, 0.3, 0.))),
        (lifted, 0., 0.55, Some(height(waving, 0.55, 0.))),
        (lifted, 0., 0.55, Some(height(lifted, 0.55, 0.))),
        (lifted, 0.3, 0.55, Some(height(lifted, 0.55, 0.))),
        (lifted, 0.3, 0.55, Some(height(lifted, 0.55, 0.3))),
    ];
    for (step, (params, data, time, previous)) in steps.into_iter().enumerate() {
        set_test_params(&mut harness.scene, &harness.queue, material, params);
        harness
            .scene
            .set_instance_shader_data(&harness.queue, instance, [data, 0., 0., 0.])
            .unwrap();
        harness.frame(&frame(camera, time));
        let Some(previous) = previous else {
            continue;
        };
        let motion = harness.motion();
        let now = height(params, time, data);
        for pixel in PIXELS {
            let point = meets(ray(&camera, pixel), (now, 0.));
            let before = point - DVec3::Y * (now - previous);
            let (_, [x, y]) = project(&camera, point);
            let (_, [x0, y0]) = project(&camera, before);
            let expected = [x - x0, y - y0];
            let observed = texel(&motion, pixel);
            for axis in 0..2 {
                assert!(
                    (f64::from(observed[axis]) - expected[axis]).abs()
                        <= 2e-3 * expected[axis].abs() + 2e-4,
                    "step {step} {pixel:?}: motion {observed:?}, expected {expected:?}"
                );
            }
        }
    }
}

// Plausible defect: an effect anchored through the render frame, its
// instance's data translated by a move of the render origin, or the last
// submitted frame's data or pose left in the old frame, so a move the
// camera follows moves the surface or writes motion. The oracle is the
// world: after `move_origin` by Δ, with the camera moved by Δ, the frame is
// the same frame: the depth unchanged and no motion.
#[test]
fn a_render_origin_move_moves_no_surface() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let shader = add_test_shader(&mut harness.scene);
    let material = harness.shaded(opaque(), shader, 4.);
    set_test_params(
        &mut harness.scene,
        &harness.queue,
        material,
        TestShaderParams {
            direction: [0., 1., 0.],
            ..Default::default()
        },
    );
    harness.place(
        ground([-8., 8.], [-8., 8.], 0.1),
        material,
        [0.75, 0., 0., 0.],
    );
    let camera = looking_down();
    harness.frame(&frame(camera, 1.));
    let before = harness.depth();
    let by = Vec3::new(10., 0., -20.);
    harness
        .scene
        .move_origin(&harness.device, &harness.queue, by)
        .unwrap();
    let moved = Camera {
        view: camera.view * Mat4::from_translation(by),
        eye: camera.eye - by,
        ..camera
    };
    harness.frame(&frame(moved, 1.));
    let after = harness.depth();
    let motion = harness.motion();
    for pixel in PIXELS {
        let (was, is) = (texel(&before, pixel), texel(&after, pixel));
        assert!(
            (was - is).abs() <= 1e-4 * was,
            "{pixel:?}: depth {was} before the move, {is} after"
        );
        let [x, y] = texel(&motion, pixel);
        assert!(
            x.abs() < 1e-4 && y.abs() < 1e-4,
            "{pixel:?}: motion {x}, {y}"
        );
    }
}

// Plausible defect: culling by the mesh's rest bounds, so a surface the
// shader moves into view is culled where it lands: by the camera's
// GPU-built list (an opaque wall) and its CPU-built blended list (a
// receiver). The oracle is the frustum: both walls lie 12 m below the view
// at rest and the shader lifts them 12 m into it, to z = -4; with a
// displacement bound of 0 they are culled, the depth at their pixels the
// sky's, and with one of 12 they are drawn at their lifted depth.
#[test]
fn culling_grows_the_bounds_by_the_displacement_bound() {
    let Some(mut harness) = Harness::new(receiving()) else {
        return;
    };
    let shader = add_test_shader(&mut harness.scene);
    let params = TestShaderParams {
        direction: [0., 1., 0.],
        lift: 12.,
        ..Default::default()
    };
    let walls = [opaque(), receiver()].map(|values| {
        let material = harness.shaded(values, shader, 0.);
        set_test_params(&mut harness.scene, &harness.queue, material, params);
        material
    });
    harness.place(wall([-2., -0.5], [-13., -11.], -4.), walls[0], [0.; 4]);
    harness.place(wall([0.5, 2.], [-13., -11.], -4.), walls[1], [0.; 4]);
    let camera = Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    };
    // At x = -1.25 and 1.25 m on z = -4, NDC -0.57 and 0.57 under
    // cot(0.5) = 1.83: columns 6.8 and 25.2.
    let (left, right) = ([7, 16], [25, 16]);
    for (bound, drawn) in [(0., false), (12., true)] {
        for material in walls {
            let mut values = harness.scene.material(material).unwrap();
            values.shader = values.shader.map(|shader| MaterialShader {
                displacement_bound: bound,
                ..shader
            });
            harness
                .scene
                .set_material(&harness.queue, material, values)
                .unwrap();
        }
        harness.frame(&frame(camera, 0.));
        let expected = if drawn { 0.1 / 4. } else { 0. };
        assert_depth(
            texel(&harness.depth(), left),
            expected,
            &format!("the opaque wall at a bound of {bound}"),
        );
        assert_depth(
            texel(&harness.surface_depth(), right),
            expected,
            &format!("the receiver at a bound of {bound}"),
        );
    }
}

// Plausible defects: the scene depth a blended surface's shader reads in
// another space (device depth, or view depth along the axis rather than
// the ray), from another target (the surface depth, the blended surface's
// own), or bound where the tier's sampled textures are spent. The oracle
// is the test's own geometry through its camera: an unlit blended quad 1 m
// above an opaque ground writes the distance along each pixel's ray to the
// ground behind it, and whether scene depth is available, into its
// emission, which the composite holds as they are (no exposure or tone
// mapping yet): within 1 % of the CPU's distance on the Extended tier, and
// none on the Basic tier, which binds no scene depth.
#[test]
fn blended_shaders_read_the_opaque_depth_behind_them_on_the_extended_tier() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let basic = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .unwrap();
    for (tier, device) in [("Extended", test_support::device()), ("Basic", Some(basic))] {
        let Some(device) = device else {
            return;
        };
        let mut harness = Harness::on(device, settings());
        let extended =
            harness.renderer.binding_tier() == crate::graphics_device::BindingTier::Extended;
        assert_eq!(extended, tier == "Extended", "the {tier} device's tier");
        let shader = add_test_shader(&mut harness.scene);
        let black = asset::Material {
            base: [0., 0., 0., 1.],
            unlit: true,
            double_sided: true,
            ..Default::default()
        };
        let ground_material = harness.material(black.clone());
        harness.place(ground([-8., 8.], [-8., 8.], 0.), ground_material, [0.; 4]);
        let glass = harness.shaded(
            asset::Material {
                alpha: AlphaMode::Blend {
                    receives_screen_space_reflections: false,
                    keeps_specular: false,
                },
                ..black
            },
            shader,
            1.,
        );
        set_test_params(
            &mut harness.scene,
            &harness.queue,
            glass,
            TestShaderParams {
                direction: [0., 1., 0.],
                lift: 1.,
                ..Default::default()
            },
        );
        harness.place(ground([-8., 8.], [-8., 8.], 0.), glass, [0.; 4]);
        let camera = looking_down();
        harness.frame(&frame(camera, 0.));
        let composite = harness.composite();
        for pixel in PIXELS {
            let [behind, available, ..] = texel(&composite, pixel);
            let ray = ray(&camera, pixel);
            let distance = meets(ray, (0., 0.)).distance(meets(ray, (1., 0.)));
            if extended {
                assert!(
                    (f64::from(behind) - distance).abs() <= 0.01 * distance && available == 1.,
                    "{tier} {pixel:?}: {behind} behind and available {available}, expected {distance}"
                );
            } else {
                assert!(
                    behind == 0. && available == 0.,
                    "{tier} {pixel:?}: {behind} behind and available {available}"
                );
            }
        }
    }
}

// Plausible defect: an instance added at a removed instance's index reading
// that instance's shader data, which lives apart from its object record.
// The oracle is the rest plane: an instance whose data lifted it by 1 m is
// removed and an instance added in its place, whose data is zero, so the
// opaque depth holds the plane y = 0 through the test's camera.
#[test]
fn an_added_instance_reads_no_removed_instances_data() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let shader = add_test_shader(&mut harness.scene);
    let material = harness.shaded(opaque(), shader, 2.);
    set_test_params(
        &mut harness.scene,
        &harness.queue,
        material,
        TestShaderParams {
            direction: [0., 1., 0.],
            ..Default::default()
        },
    );
    let lifted = harness.place(ground([-8., 8.], [-8., 8.], 0.), material, [1., 0., 0., 0.]);
    let camera = looking_down();
    harness.frame(&frame(camera, 0.));
    let model = harness.scene.instance(lifted).unwrap().model;
    harness.scene.remove_instance(lifted).unwrap();
    harness
        .scene
        .add_instance(
            &harness.device,
            &harness.queue,
            InstanceState::new(model),
            Mobility::Static,
        )
        .unwrap();
    harness.frame(&frame(camera, 0.));
    let depths = harness.depth();
    for pixel in PIXELS {
        let expected = project(&camera, meets(ray(&camera, pixel), (0., 0.))).0;
        assert_depth(texel(&depths, pixel), expected, &format!("{pixel:?}"));
    }
}

// Plausible defects: a fragment's instance data not passed from its vertex
// stage, which alone reads the instances' shader data (zero), or the last
// submitted frame's in place of this frame's. The oracle is the test's own
// data: the fixture shader adds its instance's data's y to its emission,
// which an unlit black material's composite holds as written, before and
// after the data changes.
#[test]
fn the_surface_function_reads_this_frames_instance_data() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let shader = add_test_shader(&mut harness.scene);
    let material = harness.shaded(
        asset::Material {
            base: [0., 0., 0., 1.],
            unlit: true,
            double_sided: true,
            ..Default::default()
        },
        shader,
        0.,
    );
    let instance = harness.place(
        ground([-8., 8.], [-8., 8.], 0.),
        material,
        [0., 0.25, 0., 0.],
    );
    let camera = looking_down();
    harness.frame(&frame(camera, 0.));
    let first = harness.composite();
    harness
        .scene
        .set_instance_shader_data(&harness.queue, instance, [0., 0.5, 0., 0.])
        .unwrap();
    harness.frame(&frame(camera, 1. / 60.));
    let second = harness.composite();
    for pixel in PIXELS {
        for (composite, expected) in [(&first, 0.25), (&second, 0.5)] {
            let [red, green, blue, _] = texel(composite, pixel);
            assert!(
                red == 0. && green == 0. && (blue - expected).abs() <= 1e-3,
                "{pixel:?}: emission {red}, {green}, {blue}, expected blue {expected}"
            );
        }
    }
}

// Plausible defect: a removed shader's programs and pipelines kept, so a
// game that replaces its shaders leaks a set of modules and pipelines each
// time. The oracle is the renderer's own count of the modules and
// pipelines it holds for shaders: some while a drawn material names one,
// none once none does, even while the shader itself still lives.
#[test]
fn a_removed_shader_frees_its_programs() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let material = harness.material(asset::Material {
        alpha: AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
        ..Default::default()
    });
    harness.place(ground([-8., 8.], [-8., 8.], 0.), material, [0.; 4]);
    let camera = looking_down();
    for _ in 0..4 {
        let shader = add_test_shader(&mut harness.scene);
        let mut values = harness.scene.material(material).unwrap();
        values.shader = Some(MaterialShader {
            shader,
            displacement_bound: 0.,
        });
        harness
            .scene
            .set_material(&harness.queue, material, values)
            .unwrap();
        harness.frame(&frame(camera, 0.));
        let (modules, pipelines) = harness.renderer.test_shader_programs();
        assert!(modules > 0 && pipelines > 0, "a drawn shader's programs");
        values.shader = None;
        harness
            .scene
            .set_material(&harness.queue, material, values)
            .unwrap();
        harness.frame(&frame(camera, 0.));
        assert_eq!(harness.renderer.test_shader_programs(), (0, 0));
        harness.scene.remove_shader(shader).unwrap();
    }
}

// Plausible defects: a shader's or its parameter block's lifetime rules
// not held, so a material names an ended shader or another scene's, a
// shader is removed under a material that names it, or a block of the
// wrong size is written. The oracle is the contract's typed refusal.
#[test]
fn shader_lifetimes_and_parameter_blocks_are_held_to() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let shader = add_test_shader(&mut harness.scene);
    let named = harness.shaded(opaque(), shader, 1.);
    let plain = harness.material(asset::Material::default());
    let scene = &mut harness.scene;
    assert!(matches!(
        scene.set_shader_parameters(&queue, named, &[0; 12]),
        Err(SceneError::ShaderParameters {
            expected: 32,
            given: 12
        })
    ));
    assert!(matches!(
        scene.set_shader_parameters(&queue, plain, &[0; 32]),
        Err(SceneError::ShaderParameters {
            expected: 0,
            given: 32
        })
    ));
    assert!(matches!(
        scene.remove_shader(shader),
        Err(SceneError::ShaderInUse)
    ));
    // Another scene's identity, and an ended one.
    let mut other = Scene::new(&device, &queue);
    let foreign = add_test_shader(&mut other);
    let mut foreign_values = scene.material(plain).unwrap();
    foreign_values.shader = Some(MaterialShader {
        shader: foreign,
        displacement_bound: 1.,
    });
    assert!(matches!(
        scene.set_material(&queue, plain, foreign_values),
        Err(SceneError::UnknownShader)
    ));
    let mut values = scene.material(named).unwrap();
    values.shader = None;
    scene.set_material(&queue, named, values).unwrap();
    scene.remove_shader(shader).unwrap();
    assert!(matches!(
        scene.remove_shader(shader),
        Err(SceneError::UnknownShader)
    ));
    assert!(matches!(
        scene.shader_parameters_layout(shader),
        Err(SceneError::UnknownShader)
    ));
    values.shader = Some(MaterialShader {
        shader,
        displacement_bound: 1.,
    });
    assert!(matches!(
        scene.set_material(&queue, named, values),
        Err(SceneError::UnknownShader)
    ));
    let live = add_test_shader(scene);
    values.shader = Some(MaterialShader {
        shader: live,
        displacement_bound: f32::NAN,
    });
    assert!(matches!(
        scene.set_material(&queue, named, values),
        Err(SceneError::InvalidDisplacementBound)
    ));
    // A refused module adds nothing.
    assert!(matches!(
        scene.add_shader(ShaderSource {
            wgsl: "fn material_vertex() {}".into(),
            label: "broken".into(),
        }),
        Err(SceneError::Shader(_))
    ));
    // A mesh's data, one entry per vertex or none.
    let (vertices, mut data) = ground([0., 1.], [0., 1.], 0.);
    data.pop();
    let mesh = ModelMesh {
        vertices,
        indices: vec![0, 1, 2],
        material: plain,
        deformation: Default::default(),
    };
    assert!(matches!(
        PreparedModel::with_shader_data(vec![mesh.clone(), mesh.clone()], vec![Vec::new(), data]),
        Err(SceneError::ShaderDataLength { mesh: 1 })
    ));
    assert!(matches!(
        PreparedModel::with_shader_data(vec![mesh], Vec::new()),
        Err(SceneError::ShaderDataLength { mesh: 0 })
    ));
}

/// A shader that scales its vertices' normals by its parameters' `scale`
/// and shows the geometry normal it is given at each fragment in its
/// emission, as `0.5 n + 0.5`.
const NORMAL_SCALING_SHADER: &str = r#"
struct ShaderParams {
 scale:f32,
 unused0:f32,
 unused1:f32,
 unused2:f32,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 var out=v;
 out.normal=v.normal*params.scale;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.emission=ctx.geometry_normal*0.5+0.5;
 return out;
}
"#;

// Plausible defects: a normal the vertex function returns zero normalised
// as is, so the fragment's geometry normal and every lobe shaded from it is
// NaN, which TAA and bloom spread; or one it lengthens left unnormalised.
// The shader contract asks for a unit normal, so zero is a game shader's
// bug, which keeps the normal it was given. The oracle is the ground's own
// normal, +Y: an unlit black material shows the geometry normal in its
// emission, which the composite holds as written, (0.5, 1, 0.5), whether
// the shader scales the normal by zero or by three.
#[test]
fn a_zero_normal_from_the_vertex_function_keeps_the_normal_it_was_given() {
    let Some(mut harness) = Harness::new(settings()) else {
        return;
    };
    let shader = harness
        .scene
        .add_shader(ShaderSource {
            wgsl: NORMAL_SCALING_SHADER.into(),
            label: "normal scaling".into(),
        })
        .unwrap_or_else(|error| panic!("{error}"));
    let material = harness.shaded(
        asset::Material {
            base: [0., 0., 0., 1.],
            unlit: true,
            double_sided: true,
            ..Default::default()
        },
        shader,
        0.,
    );
    harness.place(ground([-8., 8.], [-8., 8.], 0.), material, [0.; 4]);
    let camera = looking_down();
    for (index, scale) in [0f32, 3.].into_iter().enumerate() {
        harness
            .scene
            .set_shader_parameters(
                &harness.queue,
                material,
                bytemuck::bytes_of(&[scale, 0., 0., 0.]),
            )
            .unwrap();
        harness.frame(&frame(camera, index as f64 / 60.));
        let composite = harness.composite();
        for pixel in PIXELS {
            let [red, green, blue, _] = texel(&composite, pixel);
            assert!(
                (red - 0.5).abs() <= 1e-3
                    && (green - 1.).abs() <= 1e-3
                    && (blue - 0.5).abs() <= 1e-3,
                "scale {scale}, {pixel:?}: emission {red}, {green}, {blue}, expected 0.5, 1, 0.5"
            );
        }
    }
}

#[test]
fn only_shaders_that_can_add_clearcoat_widen_the_material_target() {
    use crate::shading::gbuffer::material_format;
    use wgpu::TextureFormat::{Rg8Unorm, Rgba8Unorm};
    let Some(mut h) = Harness::new(settings()) else {
        return;
    };
    let _ordinary = h.material(opaque());
    let material = h.material(opaque());
    let format =
        |scene: &Scene| material_format(super::effective::gbuffer_targets(scene, false).coated);
    let (shader, _) = test_support::field_shader(&h.device, &mut h.scene);
    test_support::set_shader(&mut h.scene, &h.queue, material, (shader, 0.5));
    assert_eq!(format(&h.scene), Rg8Unorm);
    let coat = h
        .scene
        .add_shader(ShaderSource {
            label: "dynamic clearcoat".into(),
            wgsl: test_support::TEST_SHADER.replace(
                "out.emission=",
                "if params.lift > 0. { out.clearcoat=params.lift; } out.emission=",
            ),
        })
        .unwrap();
    test_support::set_shader(&mut h.scene, &h.queue, material, (coat, 0.5));
    assert_eq!(format(&h.scene), Rgba8Unorm);
    test_support::set_shader(&mut h.scene, &h.queue, material, (shader, 0.5));
    assert_eq!(format(&h.scene), Rg8Unorm);
}

// Observe the material input to a shader directly as linear emission.
// A front-facing plane at z=-4 has a known screen footprint, including
// the sign of the screen Y axis. Distinct x/y scales catch a swapped max.
fn observe_surface(body: &str, check: impl Fn(Harness, MaterialId, FrameInput)) {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let floor = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    for device in [Some(floor), test_support::device()].into_iter().flatten() {
        let mut h = Harness::on(device, settings());
        let shader = h
            .scene
            .add_shader(ShaderSource {
                label: "material observer".into(),
                wgsl: format!(
                    r#"
struct ShaderParams {{ unused:vec4f }}
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {{ return v; }}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {{
 var result=s;
 result.base_color=vec4(0.,0.,0.,1.);
 {body}
 return result;
}}
"#
                ),
            })
            .unwrap();
        let id = h.shaded(
            asset::Material {
                roughness: 0.5,
                ior: 1.6,
                unlit: true,
                ..opaque()
            },
            shader,
            0.,
        );
        h.place(wall([-12., 12.], [-8., 8.], -4.), id, [0.; 4]);
        let input = frame(
            Camera {
                view: Mat4::IDENTITY,
                eye: Vec3::ZERO,
                projection: crate::perspective(std::f32::consts::FRAC_PI_2, 2., 0.1),
            },
            0.,
        );
        check(h, id, input);
    }
}

#[test]
fn shader_pixel_footprint_and_specular_filter_in_divergent_control_flow() {
    let body = r#"
 if c.pixel.x<16. {
  result.emission=vec3(c.position_dx.x,-c.position_dy.y,c.world_pixel_size);
 } else {
  result.emission=vec3(sgl_filter_roughness(s.roughness,0.1875),sgl_filter_roughness(0.,0.),sgl_filter_roughness(1.,0.5));
 }"#;
    observe_surface(body, |mut h, _, input| {
        h.frame(&input);
        let pixels = h.composite();
        // 16 x 8 metres on a 32 x 32 target. Adding 3/16 variance
        // to alpha²=1/16 gives a perceptual roughness of sqrt(1/2).
        for (x, expected) in [
            (8, [0.5, 0.25, 0.5]),
            (24, [std::f32::consts::FRAC_1_SQRT_2, 0.045, 1.]),
        ] {
            let actual = texel(&pixels, [x, 16]);
            for c in 0..3 {
                assert!(
                    (actual[c] - expected[c]).abs() < 0.001,
                    "{actual:?} vs {expected:?}"
                );
            }
        }
    });
}

#[test]
fn shader_observes_wet_dielectrics_and_unchanged_dry_or_metal_surfaces() {
    let body = "result.emission=vec3(s.base_color.r,s.roughness,s.ior);";
    observe_surface(body, |mut h, id, input| {
        let original = h.scene.material(id).unwrap();
        let mut sample = |metallic, wetness| {
            h.scene
                .set_material(
                    &h.queue,
                    id,
                    crate::SurfaceMaterial {
                        metallic,
                        wetness,
                        ..original
                    },
                )
                .unwrap();
            h.frame(&input);
            texel(&h.composite(), [16, 16])
        };
        let film = |level, porosity| Some(crate::Wetness { level, porosity });
        let dry = sample(0., None);
        let wet = sample(0., film(1., 1.));
        assert!(
            wet[0] > 0. && wet[0] < dry[0] && wet[1] < dry[1] && (wet[2] - 1.333).abs() < 0.002,
            "{wet:?} vs {dry:?}"
        );
        let sealed = sample(0., film(1., 0.));
        assert_eq!(sealed[0], dry[0]);
        assert_eq!(sample(0., film(0., 1.)), dry);
        assert_eq!(sample(1., film(1., 1.)), sample(1., None));
    });
}

#[test]
fn shader_identity_and_blending_preserve_unlit_wet_colour() {
    let Some(mut h) = Harness::new(settings()) else {
        return;
    };
    let id = h.material(asset::Material {
        unlit: true,
        ..opaque()
    });
    h.place(wall([-2., 2.], [-2., 2.], -3.), id, [0.; 4]);
    let input = frame(
        Camera {
            eye: Vec3::ZERO,
            view: Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
        },
        0.,
    );
    let shader = h
        .scene
        .add_shader(ShaderSource {
            label: "identity".into(),
            wgsl: include_str!("../shading/shader_default.wgsl").into(),
        })
        .unwrap();
    let dry = h.scene.material(id).unwrap();
    let mut wet = dry;
    wet.wetness = Some(crate::Wetness {
        level: 1.,
        porosity: 1.,
    });
    let mut draw = |values| {
        h.scene.set_material(&h.queue, id, values).unwrap();
        h.frame(&input);
        let rgb = texel(&h.composite(), [16, 16]);
        Vec3::from_slice(&rgb)
    };
    let reference = draw(dry);
    let plain = draw(wet);
    assert!(
        plain.min_element() > 0. && plain.cmplt(reference).all(),
        "{plain} vs {reference}"
    );
    let shaded = draw(crate::SurfaceMaterial {
        shader: Some(MaterialShader {
            shader,
            displacement_bound: 0.,
        }),
        ..wet
    });
    let blended = draw(crate::SurfaceMaterial {
        alpha: AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
        ..wet
    });
    for actual in [shaded, blended] {
        assert!(actual.abs_diff_eq(plain, 0.001), "{actual} vs {plain}");
    }
}

// Observe each positive face from outside and inside the same cube.
// The two unequal slopes distinguish U from decreasing V on every plane.
#[test]
fn shader_triplanar_detail_reverses_the_whole_frame_on_back_faces() {
    let Some(mut h) = Harness::new(settings()) else {
        return;
    };
    let mut asset = test_support::cube();
    test_support::add_detail(&mut asset);
    asset.materials[0].unlit = true;
    asset.materials[0].micro_detail.as_mut().unwrap().strength = 1.;
    asset.images[0] = asset::Image::Rgba8(image::RgbaImage::from_pixel(
        4,
        4,
        image::Rgba([204, 153, 226, 255]),
    ));
    let (ids, _) = test_support::add_static(&h.device, &h.queue, &mut h.scene, asset);
    let shader = h
        .scene
        .add_shader(ShaderSource {
            label: "normal observer".into(),
            wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex { return v; }
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color=vec4(0.,0.,0.,1.);
 out.emission=s.normal*0.5+vec3(0.5);
 return out;
}"#
            .into(),
        })
        .unwrap();
    test_support::set_shader(&mut h.scene, &h.queue, ids.materials[0], (shader, 0.));
    for (axis, up, expected) in [
        (Vec3::X, Vec3::Z, Vec3::new(1., 0.6, -0.2)),
        (Vec3::Y, Vec3::X, Vec3::new(-0.2, 1., 0.6)),
        (Vec3::Z, Vec3::Y, Vec3::new(0.6, -0.2, 1.)),
    ] {
        for (eye, sign) in [(axis * 2., 1.), (Vec3::ZERO, -1.)] {
            h.frame(&frame(
                Camera {
                    eye,
                    view: glam::camera::rh::view::look_at_mat4(eye, axis * 0.5, up),
                    projection: crate::perspective(1., 1., 0.1),
                },
                0.,
            ));
            let observed = Vec3::from_slice(&texel(&h.composite(), [16, 16])) * 2. - Vec3::ONE;
            let wanted = expected.normalize() * sign;
            assert!(
                observed.abs_diff_eq(wanted, 0.002),
                "{axis} from {eye}: {observed} vs {wanted}"
            );
        }
    }
}
