//! Exercise real frame ordering and publication through the camera diagnostic.
use crate::{
    Camera, DirectionalLight, FrameInput, InstanceId, InstanceState, Mobility, Scene,
    renderer::test_frame::TestRenderer,
    settings::{
        AmbientOcclusionQuality, Antialiasing, DynamicGiQuality as Gi, SceneResolution, Settings,
    },
    test_support as t,
};
use glam::{Mat4, Quat, Vec3};

struct Room {
    d: wgpu::Device,
    q: wgpu::Queue,
    scene: Scene,
    renderer: TestRenderer,
    input: FrameInput,
    settings: Settings,
    output: wgpu::TextureView,
}
fn camera(eye: Vec3, d: Vec3, up: Vec3) -> Camera {
    Camera {
        eye,
        view: glam::camera::rh::view::look_to_mat4(eye, d, up),
        projection: crate::perspective(1., 1., 0.1),
    }
}
impl Room {
    fn new() -> Option<Self> {
        let (d, q) = t::device()?;
        let mut settings = Settings {
            dynamic_gi: Gi::Low,
            antialiasing: Antialiasing::Off,
            ambient_occlusion: AmbientOcclusionQuality::Off,
            scene_resolution: SceneResolution::Full,
            ..Default::default()
        };
        settings.diagnostics.capture_dynamic_gi_light = true;
        settings.diagnostics.dynamic_gi = true;
        let renderer = TestRenderer::for_test(&d, &q, [16; 2], &settings);
        let output =
            crate::view::targets::target(&d, "GI fixture", [16; 2], crate::shading::gbuffer::COLOR);
        let scene = Scene::new(&d, &q);
        let mut input = FrameInput::new(camera(Vec3::Y * 0.9, -Vec3::Y, -Vec3::Z));
        input.hemisphere_light.intensity = 0.;
        Some(Self {
            d,
            q,
            scene,
            renderer,
            input,
            settings,
            output,
        })
    }
    fn plane(
        &mut self,
        face: usize,
        center: Vec3,
        size: Vec3,
        base: [f32; 3],
        emission: [f32; 3],
        mobility: Mobility,
    ) -> InstanceId {
        let mut asset = t::cube();
        asset.meshes[0].indices = asset.meshes[0].indices[face * 6..face * 6 + 6].to_vec();
        let m = &mut asset.materials[0];
        m.base = [base[0], base[1], base[2], 1.];
        m.metallic = 0.;
        m.emissive = emission;
        m.roughness = 1.;
        let model = self.scene.add_asset(&self.d, &self.q, asset).unwrap().model;
        let pose = Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, center);
        self.scene
            .add_instance(
                &self.d,
                &self.q,
                InstanceState {
                    pose,
                    ..InstanceState::new(model)
                },
                mobility,
            )
            .unwrap()
    }
    fn floor(&mut self) -> InstanceId {
        self.plane(
            3,
            -Vec3::Y * 0.5,
            Vec3::new(6., 1., 6.),
            [1.; 3],
            [0.; 3],
            Mobility::Static,
        )
    }
    fn move_by(&mut self, id: InstanceId, delta: Vec3) {
        let mut s = *self.scene.instance(id).unwrap();
        s.pose = Mat4::from_translation(delta) * s.pose;
        self.scene.set_instance(&self.q, id, s).unwrap();
    }
    fn encode(&mut self) -> wgpu::CommandBuffer {
        let mut e = self.d.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.d,
            &self.q,
            &mut e,
            &mut self.scene,
            &self.input,
            &self.settings,
            &self.output,
            None,
        );
        e.finish()
    }
    fn read(&self) -> [f32; 4] {
        let bytes = t::read(
            &self.d,
            &self.q,
            self.renderer.dynamic_gi_light().unwrap().texture(),
            16,
        );
        let i = 16 * (8 * 16 + 8);
        bytemuck::pod_read_unaligned(&bytes[i..i + 16])
    }
    fn frame(&mut self) -> [f32; 4] {
        let commands = self.encode();
        self.q.submit([commands]);
        self.renderer.finish_frame(&mut self.scene);
        self.read()
    }
    fn report(&mut self) -> crate::diagnostics::DynamicGiReport {
        self.renderer
            .take_dynamic_gi_reports(&self.d)
            .pop()
            .unwrap()
    }
    fn committed(&self) -> (u64, Vec<u8>) {
        let gi = self.renderer.test_dynamic_gi();
        let (_, view) = gi.lights(&self.scene).unwrap();
        (
            gi.committed.as_ref().unwrap().inputs.revision,
            t::read(&self.d, &self.q, view.texture(), 8),
        )
    }
}
#[test]
fn direct_wall_bounce_tracks_sun_and_point_light_without_warmup() {
    let Some(mut r) = Room::new() else { return };
    r.floor();
    r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 4., 6.),
        [1., 0., 0.],
        [0.; 3],
        Mobility::Static,
    );
    r.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::X,
        ..Default::default()
    });
    let sun = r.frame();
    assert!(sun[0] > 0. && sun[1] == 0. && sun[2] == 0., "sun {sun:?}");
    // A Lambertian red wall under pi lux emits unit red at normal incidence.
    let (_, atlas) = r.committed();
    let peak = atlas.chunks_exact(8).map(t::half).fold(0., f32::max);
    assert!((peak - 1.).abs() < 0.001, "peak {peak}");
    r.input.directional_lights[0] = None;
    assert_eq!(r.frame()[..3], [0.; 3]);
    assert_eq!(r.report().rebuilt_bricks, 0);
    let id = r
        .scene
        .add_light(
            &r.d,
            &r.q,
            crate::Light {
                position: Vec3::Y,
                ..Default::default()
            },
        )
        .unwrap();
    let point = r.frame();
    assert!(
        point[0] > 0. && point[1] == 0. && point[2] == 0.,
        "point {point:?}"
    );
    // With no camera or scene edit, the diagnostic must relight both
    // transitions on the first frame, including the stationary reuse path.
    r.settings.diagnostics.disable.local_lights = true;
    assert_eq!(r.frame()[..3], [0.; 3]);
    r.settings.diagnostics.disable.local_lights = false;
    assert_eq!(r.frame(), point);
    r.scene.remove_light(id).unwrap();
    assert_eq!(r.frame()[..3], [0.; 3]);

    // A black sheet on the side opposite the red wall can only affect
    // its incoming sunlight through the two-sided directional caster mask.
    let mut wall = t::cube();
    wall.meshes[0].indices.truncate(6);
    wall.materials[0].base = [0., 0., 0., 1.];
    let mut state = InstanceState::new(r.scene.add_asset(&r.d, &r.q, wall.clone()).unwrap().model);
    state.pose = Mat4::from_scale_rotation_translation(
        Vec3::new(1., 8., 10.),
        Quat::IDENTITY,
        Vec3::new(-0.7, 1., 0.),
    );
    let sheet = r
        .scene
        .add_instance(&r.d, &r.q, state, Mobility::Static)
        .unwrap();
    r.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::X,
        shadow: Some(Default::default()),
        ..Default::default()
    });
    let shadow = r.frame();
    wall.materials[0].casts_directional_shadow = false;
    state.model = r.scene.add_asset(&r.d, &r.q, wall).unwrap().model;
    r.scene.set_instance(&r.q, sheet, state).unwrap();
    let restored = r.frame();
    assert!(restored[0] > shadow[0], "{shadow:?} -> {restored:?}");
}
#[test]
fn only_the_same_frame_second_bounce_reaches_behind_the_receiver() {
    let Some(mut r) = Room::new() else { return };
    r.input.camera = camera(Vec3::new(-0.6, 0., 0.), Vec3::X, Vec3::Y);
    // C and A face left. Only B, on the left, faces them both.
    r.plane(
        0,
        Vec3::X * 0.5,
        Vec3::new(1., 1., 1.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    r.plane(
        0,
        Vec3::new(2.1, 2., 0.),
        Vec3::new(1., 3., 6.),
        [0.; 3],
        [1., 0., 0.],
        Mobility::Static,
    );
    r.plane(
        1,
        -Vec3::X * 1.7,
        Vec3::new(1., 6., 6.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        let light = r.frame();
        assert_eq!(light[0] > 0., quality != Gi::Low, "{quality:?} {light:?}");
        assert_eq!(light[1..3], [0.; 2]);
        assert!(light[0] <= 1.);
        let (_, atlas) = r.committed();
        assert!(atlas.chunks_exact(8).all(|p| t::half(p) <= 1.));
    }
}
#[test]
fn sky_colour_changes_immediately_and_only_structural_doors_block_it() {
    let Some(mut r) = Room::new() else { return };
    r.floor();
    r.input.environment = crate::FrameEnvironment::Sky(Default::default());
    let sun = DirectionalLight {
        direction: -Vec3::Y,
        color: [1., 0., 0.],
        ..Default::default()
    };
    r.input.directional_lights[0] = Some(sun);
    let red = r.frame();
    assert!(red[0] > 0. && red[1] == 0., "{red:?}");
    r.input.directional_lights[0] = Some(DirectionalLight {
        color: [0., 1., 0.],
        ..sun
    });
    let green = r.frame();
    assert!(green[1] > 0. && green[0] == 0., "{green:?}");
    assert_eq!(r.report().rebuilt_bricks, 0);
    // Also verify a receiver outside GI coverage updates on frame 1 rather
    // than sampling a stale PMREM cycle across the outer fade boundary.
    let far_floor = r.plane(
        3,
        Vec3::new(0., -40.5, 0.),
        Vec3::new(60., 1., 60.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    let saved_eye = r.input.camera.eye;
    let far_eye = Vec3::new(0., -18.5, 0.);
    r.input.camera = camera(far_eye, -Vec3::Y, -Vec3::Z);
    let uncovered_green = r.frame();
    assert!(
        uncovered_green[1] > 0. && uncovered_green[2] == 0.,
        "{uncovered_green:?}"
    );
    r.input.directional_lights[0] = Some(DirectionalLight {
        color: [0., 0., 1.],
        ..sun
    });
    let uncovered_blue = r.frame();
    assert!(
        uncovered_blue[2] > 0. && uncovered_blue[1] == 0.,
        "{uncovered_blue:?}"
    );
    r.scene.remove_instance(far_floor).unwrap();
    r.input.camera = camera(saved_eye, -Vec3::Y, -Vec3::Z);
    r.input.directional_lights[0] = Some(DirectionalLight {
        color: [0., 1., 0.],
        ..sun
    });
    assert_eq!(r.frame(), green);
    let door = |r: &mut Room, mobility| {
        r.plane(
            2,
            Vec3::new(32., 2., 0.),
            Vec3::new(8., 1., 8.),
            [0.; 3],
            [0.; 3],
            mobility,
        )
    };
    let shift = -Vec3::X * 32.;
    let moving = door(&mut r, Mobility::Moving);
    r.move_by(moving, shift);
    assert_eq!(r.frame(), green);
    assert_eq!(r.report().dirty_bricks, 0);
    let structural = door(&mut r, Mobility::MovingStructure);
    r.move_by(structural, shift);
    let shut = r.frame();
    assert!(shut[1] < green[1] && shut[3] == 0., "{green:?} -> {shut:?}");
    let dirty = r.report().dirty_bricks;
    assert!(dirty > 0 && dirty < 192, "dirty {dirty}");
    r.move_by(structural, -shift);
    assert_eq!(r.frame(), green);
    r.move_by(structural, shift);
    // Isolate bounced light from a ceiling emitter above the shutter.
    r.input.directional_lights[0] = None;
    r.input.environment = crate::FrameEnvironment::None;
    r.plane(
        2,
        Vec3::Y * 3.,
        Vec3::new(5., 1., 5.),
        [0.; 3],
        [1., 0., 0.],
        Mobility::Static,
    );
    let closed = r.frame();
    r.move_by(structural, -shift);
    let open = r.frame();
    assert!(open[0] > closed[0], "{closed:?} -> {open:?}");
}
#[test]
fn abandoned_structure_never_replaces_the_committed_field() {
    let Some(mut r) = Room::new() else { return };
    r.floor();
    let id = r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 4., 6.),
        [0.; 3],
        [1., 0., 0.],
        Mobility::MovingStructure,
    );
    let lit = r.frame();
    assert!(lit[0] > 0.);
    let before = r.committed();
    r.move_by(id, Vec3::X * 32.);
    drop(r.encode());
    assert!(r.committed() == before);
    let attempt = r.encode();
    r.q.submit([attempt]);
    let dark = r.read();
    assert_eq!(dark[0], 0.);
    assert!(r.committed() == before);
    assert_eq!(r.frame(), dark);
    let offset = Vec3::new(12., 0., 4.);
    r.scene.move_origin(&r.d, &r.q, offset).unwrap();
    r.input.camera = camera(r.input.camera.eye - offset, -Vec3::Y, -Vec3::Z);
    assert_eq!(r.frame(), dark);
    assert_eq!(r.report().dirty_bricks, 0);
    r.input.camera = camera(r.input.camera.eye + Vec3::X * 1.25, -Vec3::Y, -Vec3::Z);
    r.frame();
    assert_eq!(r.report().rebuilt_bricks, 16);
}

#[test]
fn a_constant_map_reaches_open_receivers_and_is_cleared_on_removal() {
    let Some(mut r) = Room::new() else { return };
    // Camera-only receiver. With no geometry in the field the entire
    // hemisphere escapes, so a constant map has a known integral.
    let floor = r.floor();
    let mut state = *r.scene.instance(floor).unwrap();
    state.capture_visible = false;
    r.scene.set_instance(&r.q, floor, state).unwrap();
    let map = t::environment(
        [0; 4],
        bytemuck::cast_slice(&[0x3c00u16, 0x3800, 0, 0x3c00]),
    );
    let id = r.scene.add_environment(&r.d, &r.q, &map).unwrap();
    r.input.environment = crate::FrameEnvironment::Map(id);
    let lit = r.frame();
    assert!(
        (lit[0] - 1.).abs() < 0.001 && (lit[1] - 0.5).abs() < 0.001 && lit[2] == 0.,
        "{lit:?}"
    );
    r.input.environment = crate::FrameEnvironment::None;
    assert_eq!(r.frame()[..3], [0.; 3]);
}

#[test]
fn switching_scene_and_reenabling_discard_the_previous_structure() {
    let Some(mut r) = Room::new() else { return };
    r.floor();
    let emitter = r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 4., 6.),
        [0.; 3],
        [1., 0., 0.],
        Mobility::Static,
    );
    let lit = r.frame();
    assert!(lit[0] > 0.);
    let mut other = Scene::new(&r.d, &r.q);
    std::mem::swap(&mut r.scene, &mut other);
    r.floor();
    assert_eq!(r.frame()[..3], [0.; 3]);
    std::mem::swap(&mut r.scene, &mut other);
    assert_eq!(r.frame(), lit);
    r.settings.dynamic_gi = Gi::Off;
    let commands = r.encode();
    r.q.submit([commands]);
    r.renderer.finish_frame(&mut r.scene);
    assert!(r.renderer.test_dynamic_gi().lights(&r.scene).is_none());
    r.move_by(emitter, Vec3::X * 32.);
    r.settings.dynamic_gi = Gi::Low;
    assert_eq!(r.frame()[..3], [0.; 3]);
    assert_eq!(r.report().rebuilt_bricks, 192);
}
mod lighting;
