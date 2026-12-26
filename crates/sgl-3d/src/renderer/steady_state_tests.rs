//! AR-14 at the frame boundary: a warmed view's frames, with every stage
//! that keeps bind groups across frames running, create no GPU object, and
//! a resize lets go of what the old size's targets were bound into.
use crate::asset::{Asset, CpuMesh, Material, Vertex};
use crate::baked_specular_probe::SpecularProbeBox;
use crate::content::images::Image;
use crate::heat_distortion::HeatDistortion;
use crate::settings::{self, Settings};
use crate::shading::bind::BindingTier;
use crate::sprite::{Sprite, SpriteBatch, SpriteBlend};
use crate::{
    Camera, FrameInput, InstanceState, LiveSpecularProbe, Mobility, ProbeRefreshPace, Scene,
    TestRenderer, test_support,
};
use glam::{Mat4, Vec2, Vec3};

const SIZE: [u32; 2] = [64, 64];

/// A square of `half` metres a side about the origin on the plane facing
/// +Z, of `material`.
fn square(half: f32, material: Material) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| Vertex {
                uv1: [0.; 2],
                tangent: [1., 0., 0., 1.],
                position: [x * half, y * half, 0.],
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }];
    asset.materials = vec![material];
    asset
}

/// A smooth metal floor, which world-space reflections trace from.
fn floor() -> Asset {
    square(
        8.,
        Material {
            base: [1.; 4],
            metallic: 1.,
            roughness: 0.1,
            ..Material::default()
        },
    )
}

/// Clear glass, which the Extended tier refracts through a copy of the
/// frame (`Transmission`).
fn glass() -> Asset {
    square(
        0.4,
        Material {
            base: [1.; 4],
            roughness: 0.,
            transmission: 1.,
            thickness: 0.1,
            ..Material::default()
        },
    )
}

/// A half-transparent red pane, a blended surface.
fn pane() -> Asset {
    square(
        0.3,
        Material {
            base: [1., 0., 0., 0.5],
            alpha: crate::AlphaMode::Blend {
                receives_screen_space_reflections: false,
                keeps_specular: false,
            },
            double_sided: true,
            ..Material::default()
        },
    )
}

/// What the frames see: a metal floor, glass, a blended pane, a moving
/// cube and a skinned one that cast into shadowed lights and the sun,
/// sprites, mist, heat shimmer and a live specular probe.
struct Fixture {
    device: wgpu::Device,
    queue: wgpu::Queue,
    instance: wgpu::Instance,
    scene: Scene,
    renderer: TestRenderer,
    settings: Settings,
    input: FrameInput,
    output: wgpu::TextureView,
    cube: (crate::InstanceId, InstanceState),
    water: crate::ShaderResourceId,
    fog_fields: [crate::FogField; 4],
    field: (crate::ShaderId, [crate::ShaderResourceId; 2]),
    /// A skinned character posed every frame.
    character: crate::InstanceId,
    /// A shadowed light that casts every other frame, so its atlas place
    /// is given up and taken again.
    blinking: (crate::LightId, crate::Light),
    probe: crate::LiveSpecularProbeId,
    pools: [crate::ParticlePoolId; 2],
    frames: u32,
}

fn traced_device(trace: &std::path::Path) -> Option<(wgpu::Instance, wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = test_support::adapter_of(&instance)?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: crate::graphics_device::features(&adapter),
        required_limits: crate::graphics_device::limits(&adapter),
        trace: wgpu::Trace::Directory(trace.to_path_buf()),
        ..Default::default()
    }))
    .unwrap();
    Some((instance, device, queue))
}

fn steady_input() -> FrameInput {
    let eye = Vec3::new(0., 1.2, 3.);
    let mut input = FrameInput::new(Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0., 0.5, 0.), Vec3::Y),
        projection: crate::perspective(1., 1., 0.1),
        eye,
    });
    input.directional_lights[0] = Some(crate::DirectionalLight {
        direction: Vec3::new(0.3, -1., 0.2).normalize(),
        color: [1.; 3],
        illuminance: 2.,
        shadow: Some(crate::DirectionalShadow {
            distance: 20.,
            cascades: 2,
        }),
        ..Default::default()
    });
    input.local_exposure = crate::LocalExposure {
        highlight_contrast: 0.5,
        shadow_contrast: 0.5,
    };
    input.atmosphere = true;
    input.mist = crate::Mist {
        thin_color: [0.6; 3],
        dense_color: [0.9; 3],
        opacity: 0.5,
        ..crate::Mist::default()
    };
    input
}

impl Fixture {
    fn new(trace: &std::path::Path) -> Option<Self> {
        let (instance, device, queue) = traced_device(trace)?;
        let settings = Settings {
            antialiasing: settings::Antialiasing::Taa,
            bloom: settings::Bloom::Off,
            heat_distortion: true,
            // Exercise the same cascades and local atlas at mobile resolution.
            shadow_quality: settings::ShadowQuality::Low,
            // World-space reflections trace where screen-space ones miss.
            screen_space_reflections: settings::ScreenSpaceReflections::Half,
            world_space_reflections: settings::WorldSpaceReflections::All,
            // Four clipmaps, both bounce passes and deferred GI at 32³.
            dynamic_gi: settings::DynamicGiQuality::Medium,
            ..Settings::default()
        };
        let renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        if renderer.view.antialiasing_in_effect(&settings) != settings.antialiasing {
            eprintln!("skipping: TAA does not run here");
            return None;
        }
        let mut scene = Scene::new(&device, &queue);
        let water = scene.add_water_field(Default::default(), &[]).unwrap();
        let fog_fields = std::array::from_fn(|_| test_support::fog_field(&device, &mut scene));
        let place = |scene: &mut Scene, asset, pose, mobility| {
            let model = scene.add_asset(&device, &queue, asset).unwrap().model;
            let state = InstanceState {
                pose,
                ..InstanceState::new(model)
            };
            let id = scene
                .add_instance(&device, &queue, state, mobility)
                .unwrap();
            (id, state)
        };
        let flat = Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let floor = scene.add_asset(&device, &queue, floor()).unwrap();
        let field = test_support::field_shader(&device, &mut scene);
        test_support::set_shader(&mut scene, &queue, floor.materials[0], (field.0, 0.5));
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: flat,
                    ..InstanceState::new(floor.model)
                },
                Mobility::Static,
            )
            .unwrap();
        let at = Mat4::from_translation;
        // Exercise the receiver's reflected view, its two depth
        // parities, filtered picture, and the transmission copy together.
        let pane_at = Vec3::new(-0.5, 0.6, 1.);
        let reflector = scene
            .add_planar_reflector(crate::PlanarReflector::new(pane_at, Vec3::Z))
            .unwrap();
        let glass = scene.add_asset(&device, &queue, glass()).unwrap();
        let values = scene.material(glass.materials[0]).unwrap();
        scene
            .set_material(
                &queue,
                glass.materials[0],
                crate::SurfaceMaterial {
                    planar_reflector: Some(reflector),
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    roughness: 0.15,
                    ..values
                },
            )
            .unwrap();
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: at(pane_at),
                    ..InstanceState::new(glass.model)
                },
                Mobility::Moving,
            )
            .unwrap();
        place(
            &mut scene,
            pane(),
            at(Vec3::new(0.5, 0.6, 1.2)),
            Mobility::Static,
        );
        let cube = place(
            &mut scene,
            test_support::cube(),
            at(Vec3::new(0., 0.5, 0.)) * Mat4::from_scale(Vec3::splat(0.3)),
            Mobility::MovingStructure,
        );
        scene
            .add_light(
                &device,
                &queue,
                crate::Light {
                    position: Vec3::new(0.4, 1.5, 0.6),
                    range: 6.,
                    intensity: 8.,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let blinking = crate::Light {
            position: Vec3::new(-0.6, 1.2, 0.4),
            range: 5.,
            intensity: 6.,
            casts_shadow: true,
            ..Default::default()
        };
        let blinking = (
            scene.add_light(&device, &queue, blinking).unwrap(),
            blinking,
        );
        // A cube skinned whole to one joint.
        let mut skinned = test_support::cube();
        skinned.materials[0].outline = Some(Default::default());
        for mesh in &mut skinned.meshes {
            mesh.deformation.influences = vec![
                crate::deformation::Influence {
                    joints: [0; 4],
                    weights: [1., 0., 0., 0.],
                };
                mesh.vertices.len()
            ];
        }
        let (character, _) = place(
            &mut scene,
            skinned,
            at(Vec3::new(0.6, 0.3, 0.4)) * Mat4::from_scale(Vec3::splat(0.2)),
            Mobility::Moving,
        );
        let white = Image::Rgba8(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
        let image = scene.add_sprite_image(&device, &queue, &white).unwrap();
        let pools = [
            (None, crate::ParticleBlend::Additive),
            (Some(image), crate::ParticleBlend::Blended),
        ]
        .map(|(image, blend)| {
            scene
                .add_particle_pool(crate::ParticlePool {
                    image,
                    rotation_jitter: 0.5,
                    blend,
                    ..crate::ParticlePool::new(128, [Vec3::splat(-4.), Vec3::splat(4.)])
                })
                .unwrap()
        });
        for (blend, x) in [
            (SpriteBlend::Blended, -0.3),
            (SpriteBlend::Masked { cutoff: 0.5 }, 0.3),
        ] {
            let batch = scene
                .add_sprite_batch(&SpriteBatch {
                    blend,
                    facing: crate::sprite::SpriteFacing::Velocity {
                        stretch_seconds: 0.15,
                    },
                    soft_distance: if matches!(blend, crate::sprite::SpriteBlend::Masked { .. }) {
                        0.
                    } else {
                        0.25
                    },
                    ..SpriteBatch::new(image)
                })
                .unwrap();
            let sprites = [0., 0.4].map(|z| Sprite {
                tint: [0.5, 0.8, 1., 0.6],
                ..Sprite::new(Vec3::new(x, 1., z), Vec2::splat(0.25))
            });
            scene.set_sprites(&device, &queue, batch, &sprites).unwrap();
        }
        scene
            .update_mist(
                &device,
                &[[-0.6, 0.3, 1.5], [0.6, 0.3, 1.5], [0., 0.3, 1.8]],
            )
            .unwrap();
        let heat = [[-0.8, 0.2], [0.8, 0.2], [0., 1.4]].map(|[x, y]| HeatDistortion {
            position: [x, y, 1.6],
            displacement: [2., 0.],
            weight: 0.6,
        });
        scene.update_heat_distortion(&queue, &heat).unwrap();
        let probe = scene
            .add_live_specular_probe(
                &device,
                &queue,
                LiveSpecularProbe {
                    center: Vec3::new(0., 1., 0.),
                    world_to_local: Mat4::from_translation(-Vec3::new(0., 1., 0.)),
                    influence: SpecularProbeBox {
                        min: Vec3::splat(-2.),
                        max: Vec3::splat(2.),
                    },
                    blend: Vec3::ZERO,
                    proxy: None,
                    face_size: 64,
                    hidden_groups: 0,
                },
            )
            .unwrap();
        let input = steady_input();
        let output = crate::view::targets::target(
            &device,
            "steady frames",
            SIZE,
            crate::shading::gbuffer::COLOR,
        );
        Some(Self {
            device,
            queue,
            instance,
            scene,
            renderer,
            settings,
            input,
            output,
            cube,
            fog_fields,
            field,
            water,
            character,
            blinking,
            probe,
            pools,
            frames: 0,
        })
    }

    fn step_particles(&mut self) {
        let burst = crate::ParticleBurst {
            position: Vec3::Y,
            count: 2,
            velocity: Vec3::Y,
            spread: 0.5,
        };
        for id in self.pools {
            self.scene
                .step_particle_pool(
                    id,
                    1. / 60.,
                    &[
                        burst,
                        crate::ParticleBurst {
                            position: Vec3::X,
                            ..burst
                        },
                    ],
                )
                .unwrap();
        }
    }

    /// Renders, submits and finishes a frame, the cube moved between two
    /// places with its structural voxels updated
    /// and a face of the probe refreshed, then lets the device free what
    /// nothing holds any more.
    fn frame(&mut self, advance: bool) {
        self.frames += 1;
        if advance {
            self.step_particles();
        }
        self.scene
            .advance_water(
                self.water,
                1. / 60.,
                &[crate::WaterImpulse {
                    center: [8., 8.],
                    radius: 1.,
                    height: 0.02,
                }],
            )
            .unwrap();
        // Two independent ping-pong producers. Four recurring combinations
        // defeat a cache sized only for the view's history parity.
        let frame = self.frames as usize;
        let mut fog = [
            self.fog_fields[(frame / 2) % 2],
            self.fog_fields[2 + (frame / 3) % 2],
        ];
        fog[0].volume.center.x = self.frames as f32 * 0.01;
        let allocations = test_support::allocations(|| self.scene.update_fog_fields(&fog).unwrap());
        if self.frames > 1 {
            assert_eq!(allocations, 0, "moving or rebinding a warm fog field");
        }
        let (cube, state) = self.cube;
        let lift = Mat4::from_translation(Vec3::Y * 0.1 * (self.frames % 2) as f32);
        self.scene
            .set_instance(
                &self.queue,
                cube,
                InstanceState {
                    pose: lift * state.pose,
                    ..state
                },
            )
            .unwrap();
        let swing = Mat4::from_rotation_y(0.3 * (self.frames % 3) as f32);
        self.scene
            .set_instance_deformation(&self.queue, self.character, &[swing], &[])
            .unwrap();
        let (light, blinking) = self.blinking;
        self.scene
            .set_light(
                &self.queue,
                light,
                crate::Light {
                    casts_shadow: true,
                    ..blinking
                },
            )
            .unwrap();
        self.renderer
            .renderer
            .refresh_specular_probe(
                &self.device,
                &self.queue,
                &mut self.scene,
                &mut self.renderer.view,
                &self.input,
                &self.settings,
                None,
                self.probe,
                ProbeRefreshPace::FacePerCall,
            )
            .unwrap();
        self.input.elapsed_seconds += 1. / 60.;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            &mut self.scene,
            &self.input,
            &self.settings,
            &self.output,
            None,
        );
        self.queue.submit([encoder.finish()]);
        // Prepare the next displacement while this submission still
        // owns the pending snapshot. A 30 Hz simulation on a 60 Hz display
        // needs all four (current, previous) pairs after warm-up.
        let (shader, fields) = self.field;
        self.scene
            .set_shader_resources(shader, &[fields[(self.frames as usize / 2) % 2]])
            .unwrap();
        self.renderer.finish_frame(&mut self.scene);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    fn resize(&mut self, size: [u32; 2]) {
        self.renderer
            .view
            .resize(&self.device, size, 1., &self.settings);
        self.output = crate::view::targets::target(
            &self.device,
            "steady frames",
            size,
            crate::shading::gbuffer::COLOR,
        );
    }

    /// The bind groups, buffers, textures and texture views the device
    /// holds.
    fn held(&self) -> [usize; 4] {
        let report = self.instance.generate_report().unwrap();
        let hub = report.hub_report();
        [
            hub.bind_groups.num_allocated,
            hub.buffers.num_allocated,
            hub.textures.num_allocated,
            hub.texture_views.num_allocated,
        ]
    }
}

/// How many times `name(` begins an action in a wgpu trace.
fn count(trace: &str, name: &str) -> usize {
    trace.matches(&format!("{name}(")).count()
}

// AR-14, D-144. Plausible defects: a stage that makes a bind group, a
// buffer, a texture or a view every frame (or every other, one per history
// parity) instead of keeping it while what it binds is unchanged: TAA's
// resolve, local exposure's build, the transmission copy's source, the
// local shadow atlas's copies or its places given up and taken again, a
// deforming instance's deform pass, dynamic GI's alternating atlases,
// completion's deferred dynamic GI light, world-space reflections, the
// blended surfaces', mist's, sprites' and heat's draws, or a live probe
// face's lit and unlit group 0; and a cached group that keeps the old
// size's targets alive after a resize. The fixture runs all of them at
// once, warmed for both history parities, the device polled after each
// frame. The oracles: wgpu's API trace of the steady frames holds their
// passes and no creation of a bind group, buffer, texture or view; and the
// device's own report holds, after a resize away and back and one frame,
// no more textures and views than in the steady frames before it.
#[test]
fn warmed_frames_create_nothing_and_a_resize_lets_go_of_the_old_targets() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-steady-state-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    // Record byte boundaries and read the trace once. Each snapshot
    // otherwise copies the whole cold-start trace again.
    let path = directory.join("trace.ron");
    let offset = || std::fs::metadata(&path).unwrap().len() as usize;
    let Some(mut fixture) = Fixture::new(&directory) else {
        return;
    };
    if fixture.renderer.binding_tier() != BindingTier::Extended {
        eprintln!("the Basic tier draws transmission without its copy");
    }
    // FacePerCall draws six faces and filters on the seventh call.
    // The first face has no committed GI yet. Two cycles plus the
    // particle pause below let that face see both real atlas slots.
    let probe_cycle = 6 + 1;
    for _ in 0..2 * probe_cycle {
        fixture.frame(true);
    }
    assert_eq!(
        fixture
            .renderer
            .view
            .planar_reflections(&fixture.device)
            .len(),
        1
    );
    // wgpu's trace cannot see heap churn while grouping displaced
    // instances and computing crops. Measure that CPU work in isolation.
    let mut gathered = crate::scene::named_surfaces::Gathered::default();
    let (mut shown, mut tested) = (Vec::new(), Vec::new());
    let mut gather = || {
        fixture.scene.mirrors(&mut gathered);
        super::reflected::shown(
            &fixture.scene,
            &gathered.surfaces,
            (&fixture.input, &fixture.settings, SIZE),
            |_| None,
            (&mut shown, &mut tested),
        );
    };
    gather();
    assert_eq!(test_support::allocations(gather), 0);
    // The trace below sees GPU creations, but cannot see burst scratch
    // rebuilt on the CPU each step. Measure that before entering wgpu.
    assert_eq!(test_support::allocations(|| fixture.step_particles()), 0);
    fixture.frame(false);
    let held = fixture.held();
    let warm = offset();
    // One complete refresh exercises all six faces, filtering, both
    // frame parities and all four displacement input pairs.
    let steady = probe_cycle;
    for _ in 0..steady {
        fixture.frame(true);
    }
    let after_steady = offset();
    assert_eq!(
        fixture.held(),
        held,
        "steady frames changed what the device holds"
    );

    fixture.frame(false);
    let after_pause = offset();

    // Stepping past the pool's lifetime stops culling and simulation work.
    for id in fixture.pools {
        fixture.scene.step_particle_pool(id, 10., &[]).unwrap();
    }
    fixture.frame(false);
    let after_expiry = offset();
    for id in fixture.pools {
        fixture.scene.step_particle_pool(id, 1. / 60., &[]).unwrap();
    }
    fixture.frame(false);
    let traced = offset();
    fixture.resize([96, 80]);
    for _ in 0..4 {
        fixture.frame(true);
    }
    let resized = offset();
    fixture.resize(SIZE);
    fixture.frame(true);
    let [_, _, textures, views] = fixture.held();
    let [.., steady_textures, steady_views] = held;
    assert!(
        textures <= steady_textures && views <= steady_views,
        "after a resize away and back, the device holds {textures} textures and {views} views, \
         where the steady frames held {steady_textures} and {steady_views}"
    );
    let ordinary = std::fs::read_to_string(&path).unwrap();
    let frames = &ordinary[warm..after_steady];
    for created in [
        "CreateBindGroup",
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
    ] {
        assert_eq!(
            count(frames, created),
            0,
            "steady frames recorded {created}"
        );
    }
    // The control: the frames' work is in the trace, which records a
    // creation when one happens (the resize's below).
    assert!(count(frames, "RunRenderPass") >= steady);
    assert!(count(frames, "RunComputePass") >= steady);
    // Observe command recording, not just unchanged state. Dispatching
    // the integrator at dt=0 would otherwise look like a pause.
    assert!(frames.contains("particle simulation") && frames.contains("particle culling"));
    let pause = &ordinary[after_steady..after_pause];
    assert!(pause.contains("particle culling") && !pause.contains("particle simulation"));
    let idle_slice = &ordinary[after_expiry..traced];
    assert!(
        !idle_slice.contains("particle simulation") && !idle_slice.contains("particle culling"),
        "expired particle pool still scheduled simulation or culling"
    );
    assert!(count(&ordinary[traced..resized], "CreateTextureView") > 0);
    // The offline test below observes the same events in a real capture.
    for event in CAPTURE_EVENTS {
        assert!(
            !ordinary.contains(event),
            "ordinary render recorded {event}"
        );
    }
    assert!(
        fixture
            .renderer
            .test_dynamic_gi()
            .lights(&fixture.scene)
            .is_some()
    );
    drop(fixture);
    let _ = std::fs::remove_dir_all(&directory);
}

// Exercise a moving clipmap independently of the multi-view trace so that
// disabling GI isolates the resources it owns. A still view cannot detect
// temporary dirty-brick or section storage allocated on a scroll.
#[test]
fn scrolling_voxels_reuse_planning_and_gpu_storage_after_reenable() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-voxel-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let id = scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(model),
            Mobility::MovingStructure,
        )
        .unwrap();
    let mut settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        dynamic_gi: settings::DynamicGiQuality::High,
        ..Default::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output =
        crate::view::targets::target(&device, "scroll", SIZE, crate::shading::gbuffer::COLOR);
    let mut input = steady_input();
    input.environment = crate::FrameEnvironment::Sky(crate::Sky::default());
    let textures = || {
        instance
            .generate_report()
            .unwrap()
            .hub_report()
            .textures
            .num_allocated
    };
    let path = directory.join("trace.ron");
    let mut active = 0;
    let mut start = 0;
    for tick in 0..17 {
        // A whole brick of motion in both directions, with changed sky
        // radiance and the cube moving independently of the camera.
        // After both slots are warm, hold the camera and scene unchanged
        // for five frames. Resuming must still find the other atlas.
        let motion = tick.min(10) + u32::from(tick == 16);
        let x = (motion % 2) as f32 * 2.;
        let eye = Vec3::new(x, 1.2, 3.);
        input.camera.eye = eye;
        input.camera.view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        input.directional_lights[0].as_mut().unwrap().illuminance = 1. + x;
        let mut state = InstanceState::new(model);
        state.pose = Mat4::from_translation(Vec3::Y * (motion % 3) as f32 * 0.25);
        if !(11..=15).contains(&tick) {
            scene.set_instance(&queue, id, state).unwrap();
        }
        settings.dynamic_gi = if tick == 4 {
            settings::DynamicGiQuality::Off
        } else {
            settings::DynamicGiQuality::High
        };
        // Re-enabling creates new textures. Measure only after both
        // publication slots have actually been used.
        if tick == 2 || tick == 9 {
            start = std::fs::metadata(&path).unwrap().len() as usize;
        }
        if tick == 16 {
            // Measure SGL's planning separately from the wgpu trace and encoder.
            let shared = &mut renderer.renderer.shared;
            let effective = super::effective::resolve(
                &settings,
                &input,
                super::effective::SceneContent::of(&scene, &input),
                shared.device(false, renderer.view.cull.occlusion_supported()),
            );
            shared.compiler.plan(|| {
                let allocations = test_support::allocations(|| {
                    shared
                        .dynamic_gi
                        .prepare(&device, &scene, &effective, &input, &shared.compiler)
                });
                assert_eq!(allocations, 0, "warm GI brick and section planning");
            });
        }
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
        let finish_allocations = test_support::allocations(|| renderer.finish_frame(&mut scene));
        if tick >= 11 {
            assert_eq!(finish_allocations, 0, "finish at {tick}");
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(
            renderer.test_dynamic_gi().lights(&scene).is_some(),
            tick != 4
        );
        if tick == 4 {
            assert!(textures() < active, "disabled GI retained the clipmaps");
        }
        if tick == 3 || tick == 16 {
            active = textures();
            let trace = std::fs::read_to_string(&path).unwrap();
            for event in [
                "CreateBindGroup",
                "CreateBuffer",
                "CreateTexture",
                "CreateTextureView",
            ] {
                assert_eq!(
                    count(&trace[start..], event),
                    0,
                    "tick {tick} recorded {event}"
                );
            }
        }
    }
    drop(renderer);
    let _ = std::fs::remove_dir_all(&directory);
}

// Stationary frames must retain both GI atlas parities for wet-surface and
// live-probe lighting groups (AR-14 on moving -> stationary -> moving), while
// immediately releasing a removed or replaced LightGrid even on stationary
// frames when the GI atlas generation is unchanged.
#[test]
fn stationary_gi_releases_replaced_light_grid_and_reuses_wet_and_probe_groups_on_resume() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-gi-alternates-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let cube_model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let moving = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(0., -0.5, -1.5))
                    * Mat4::from_scale(Vec3::splat(0.4)),
                ..InstanceState::new(cube_model)
            },
            Mobility::MovingStructure,
        )
        .unwrap();
    let surface = scene
        .add_asset(
            &device,
            &queue,
            square(
                8.,
                Material {
                    transmission: 1.,
                    ior: 1.33,
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                ..InstanceState::new(surface.model)
            },
            Mobility::Static,
        )
        .unwrap();
    let wet_pane = scene.add_asset(&device, &queue, pane()).unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(0., -0.5, 0.2)),
                ..InstanceState::new(wet_pane.model)
            },
            Mobility::Static,
        )
        .unwrap();
    scene
        .set_water_medium(Some(crate::WaterMedium {
            field_origin: None,
            ocean: None,
            surface: surface.materials[0],
            bounds: [Vec3::new(-8., -2., -8.), Vec3::new(8., 0., 8.)],
            extinction: Vec3::ONE,
            in_scattering: Vec3::Y,
            field: None,
            style: crate::WaterStyle::default(),
        }))
        .unwrap();
    let probe = scene
        .add_live_specular_probe(
            &device,
            &queue,
            LiveSpecularProbe {
                center: Vec3::new(0., 0.5, 0.),
                world_to_local: Mat4::from_translation(-Vec3::new(0., 0.5, 0.)),
                influence: SpecularProbeBox {
                    min: Vec3::splat(-3.),
                    max: Vec3::splat(3.),
                },
                blend: Vec3::ZERO,
                proxy: None,
                face_size: 64,
                hidden_groups: 0,
            },
        )
        .unwrap();
    scene
        .set_light_grid(
            &device,
            &queue,
            Some(crate::LightGrid {
                origin: Vec3::splat(-4.),
                cell_size: Vec3::ONE,
                cells: [8, 8, 8],
                step: 0.,
            }),
        )
        .unwrap();
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        dynamic_gi: settings::DynamicGiQuality::Low,
        screen_space_reflections: settings::ScreenSpaceReflections::Off,
        ..Default::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(
        &device,
        "gi alternates",
        SIZE,
        crate::shading::gbuffer::COLOR,
    );
    let mut input = steady_input();
    input.camera.eye = Vec3::new(0., -0.4, 2.0);
    input.camera.view =
        glam::camera::rh::view::look_at_mat4(input.camera.eye, Vec3::new(0., -0.5, 0.), Vec3::Y);
    let textures = || {
        instance
            .generate_report()
            .unwrap()
            .hub_report()
            .textures
            .num_allocated
    };
    let path = directory.join("trace.ron");
    let mut step = |scene: &mut Scene, motion: Option<u32>| {
        if let Some(m) = motion {
            scene
                .set_instance(
                    &queue,
                    moving,
                    InstanceState {
                        pose: Mat4::from_translation(Vec3::new((m % 2) as f32 * 0.5, -0.5, -1.5))
                            * Mat4::from_scale(Vec3::splat(0.4)),
                        ..InstanceState::new(cube_model)
                    },
                )
                .unwrap();
        }
        renderer
            .renderer
            .refresh_specular_probe(
                &device,
                &queue,
                scene,
                &mut renderer.view,
                &input,
                &settings,
                None,
                probe,
                ProbeRefreshPace::Whole,
            )
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    // Warm both live GI atlas slots across deferred GI, wet surfaces and
    // live probe refresh faces.
    for m in 0..4 {
        step(&mut scene, Some(m));
    }
    let warm_offset = std::fs::metadata(&path).unwrap().len() as usize;
    let warm_trace = std::fs::read_to_string(&path).unwrap();
    assert!(
        warm_trace.contains("wet surfaces"),
        "expected wet-surface lit bind group during warmup"
    );
    assert!(
        warm_trace.contains("reflection source deferred dynamic GI"),
        "expected deferred GI bind group during warmup"
    );
    // Hold stationary past IDLE_USES, then resume motion. Every lit and
    // deferred GI cache must still hold the other live atlas parity.
    for _ in 0..5 {
        step(&mut scene, None);
    }
    for m in 4..6 {
        step(&mut scene, Some(m));
    }
    let resumed_trace = std::fs::read_to_string(&path).unwrap();
    for event in [
        "CreateBindGroup",
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
    ] {
        assert_eq!(
            count(&resumed_trace[warm_offset..], event),
            0,
            "moving -> stationary -> moving recorded {event}"
        );
    }
    // Hold stationary, remove the LightGrid (GI atlas generation unchanged),
    // and verify the old grid texture is released on the next stationary frame.
    step(&mut scene, None);
    let with_grid = textures();
    scene.set_light_grid(&device, &queue, None).unwrap();
    step(&mut scene, None);
    let without_grid = textures();
    assert!(
        without_grid < with_grid,
        "removed LightGrid stayed alive on stationary frames ({with_grid} -> {without_grid})"
    );
    drop(renderer);
    let _ = std::fs::remove_dir_all(&directory);
}

const CAPTURE_EVENTS: [&str; 5] = [
    "capture mean",
    "capture HDR",
    "capture accumulation",
    "capture accumulate",
    "capture resolve",
];

// Keep the 40-sample capture and the ordinary multi-view trace within
// independent test budgets. Both use the same frame and output format.
#[test]
fn warmed_capture_reuses_gpu_objects_and_shader_edits_across_samples() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-offline-capture-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((_instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let (device, queue) = (&device, &queue);
    let input = steady_input();
    let output = crate::view::targets::target(
        device,
        "steady frames",
        SIZE,
        crate::shading::gbuffer::COLOR,
    );
    let mut scene = Scene::new(device, queue);
    let ids = scene
        .add_asset(device, queue, test_support::cube())
        .unwrap();
    let shader = test_support::add_test_shader(&mut scene);
    test_support::set_shader(&mut scene, queue, ids.materials[0], (shader, 0.));
    let instances = std::array::from_fn::<_, 8, _>(|_| {
        scene
            .add_instance(
                device,
                queue,
                InstanceState::new(ids.model),
                Mobility::MovingStructure,
            )
            .unwrap()
    });
    let mut capture = crate::CaptureSession::new(
        device,
        queue,
        scene,
        output.texture().format(),
        SIZE,
        &Settings {
            preset: settings::RenderPreset::High,
            dynamic_gi: settings::DynamicGiQuality::High,
            ..Default::default()
        },
    )
    .unwrap();
    let mut render = |samples: u16, warm: bool, illuminance: f32| {
        let mut input = input;
        input.directional_lights[0].as_mut().unwrap().illuminance = illuminance;
        let request = crate::CaptureRequest::still(1, 0., samples.try_into().unwrap());
        pollster::block_on(capture.capture(request, &output, None, |scene, sample| {
            // Grow the budget after warmup. An edit log that survives each
            // intermediate sample must reallocate inside this measured call.
            let allocations = test_support::allocations(|| {
                for id in instances {
                    scene
                        .set_instance_shader_data(queue, id, [0., sample.index as f32 + 1., 0., 0.])
                        .unwrap();
                }
            });
            if warm {
                assert_eq!(allocations, 0, "shader edits at sample {}", sample.index);
            }
            Ok::<_, ()>(input)
        }))
        .unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    // Warm both atlas bindings, then repeat the second exposure with
    // unchanged lighting. Shader data alone does not alter structure.
    render(4, false, 2.);
    render(4, true, 3.);
    let before_repeat = trace().len();
    render(4, true, 3.);
    let active = trace();
    for event in CAPTURE_EVENTS {
        assert!(active.contains(event), "wgpu did not record {event}");
    }
    assert!(!active[before_repeat..].contains("label: Some(\"dynamic GI\")"));
    render(32, true, 4.);
    let final_trace = trace();
    let warm = &final_trace[active.len()..];
    // Only sample zero should update lighting, even on a long exposure.
    assert_eq!(warm.matches("label: Some(\"dynamic GI\")").count(), 1);
    for created in [
        "CreateBindGroup",
        "CreateTexture",
        "CreateTextureView",
        "CreateBuffer",
        "CreateRenderPipeline",
    ] {
        assert_eq!(count(warm, created), 0, "warm capture recorded {created}");
    }
    drop(capture);
    drop(output);
    let _ = std::fs::remove_dir_all(&directory);
}

// Independent two- and three-frame simulation ticks visit twelve distinct
// current/previous bindings. Isolate the scene and the actual lazy bind
// lookup from command encoding and its driver allocations.
#[test]
fn independent_vertex_fields_reuse_every_binding_after_warmup() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-field-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let material = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .materials[0];
    let a = test_support::field_buffers(&device, &mut scene);
    let b = test_support::field_buffers(&device, &mut scene);
    let fields = |frame: usize| [a[frame / 2 % 2], b[frame / 3 % 2]];
    let shader = scene
        .add_shader(
            crate::ShaderSource {
                wgsl: test_support::TEST_SHADER.replace(
                    "let along=",
                    "let along=shader_vertex_0(ctx,0u).x+shader_vertex_1(ctx,0u).x+",
                ),
                label: "independent displacement fields".into(),
            }
            .with_resources(fields(0)),
        )
        .unwrap();
    test_support::set_shader(&mut scene, &queue, material, (shader, 0.5));
    // Settle the material and start the first cycle with its true predecessor.
    scene.test_frame(&device, &queue);
    let mut cycle = || {
        for tick in 1..=12 {
            let next = fields(tick);
            for (id, previous) in next.into_iter().zip(fields(tick - 1)) {
                if id != previous {
                    scene.shader_resource_written(id).unwrap();
                }
            }
            scene.set_shader_resources(shader, &next).unwrap();
            let attempt = scene.begin_frame(&device, &queue);
            let inputs = scene
                .shaders
                .get(shader)
                .unwrap()
                .inputs
                .as_deref()
                .unwrap();
            std::hint::black_box(scene.input_group(inputs, false));
            scene.finish_frame(attempt);
        }
    };
    let cold = trace().len();
    cycle();
    let warm = trace();
    assert_eq!(count(&warm[cold..], "CreateBindGroup"), 12);
    assert_eq!(test_support::allocations(cycle), 0);
    assert_eq!(count(&trace()[warm.len()..], "CreateBindGroup"), 0);
    drop((scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(&directory);
}

// Intermittent visibility across alternating TAA depth parity must keep both
// live particle depth bind groups (zero recreations on reveal) and release the
// retired depth view when TAA turns off while the pool is hidden (AR-14).
#[test]
fn intermittent_particle_visibility_keeps_live_depths_and_drops_retired_ones() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-particle-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut renderer = crate::Renderer::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let id = scene
        .add_particle_pool(crate::ParticlePool::new(
            64,
            [Vec3::splat(-2.), Vec3::splat(2.)],
        ))
        .unwrap();
    scene
        .step_particle_pool(
            id,
            1. / 60.,
            &[crate::ParticleBurst {
                position: Vec3::ZERO,
                count: 8,
                velocity: Vec3::ZERO,
                spread: 0.,
            }],
        )
        .unwrap();
    let mut settings = Settings {
        preset: settings::RenderPreset::Low,
        antialiasing: settings::Antialiasing::Taa,
        ..Default::default()
    };
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut view =
        crate::View::new(&renderer, &device, &queue, format, SIZE, 1., &settings).unwrap();
    let output = crate::view::targets::target(&device, "particle output", SIZE, format);
    let look = |eye: Vec3, target: Vec3| {
        FrameInput::new(Camera {
            eye,
            view: glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            projection: crate::perspective(1.0, SIZE[0] as f32 / SIZE[1] as f32, 0.1),
        })
    };
    let facing = look(Vec3::Z * 4., Vec3::ZERO);
    let away = look(Vec3::Z * 4., Vec3::Z * 8.);
    let mut draw = |view: &mut crate::View, input: &FrameInput, settings: &Settings| {
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &mut [crate::ViewFrame {
                view,
                input,
                settings,
                output: crate::ViewOutput::Texture(&output),
                timing: None,
            }],
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    // Warm both TAA depth parities (visible and hidden, warming TAA's masked
    // and unmasked groups too).
    for _ in 0..4 {
        draw(&mut view, &facing, &settings);
    }
    for _ in 0..2 {
        draw(&mut view, &away, &settings);
    }
    for _ in 0..2 {
        draw(&mut view, &facing, &settings);
    }
    let warm = trace().len();
    // 3 visible frames on parity 0 interspersed with hidden frames on parity 1,
    // then reveal on parity 1: must create zero bind groups.
    for step in 0..8 {
        let input = if step % 2 == 0 || step == 7 {
            &facing
        } else {
            &away
        };
        draw(&mut view, input, &settings);
    }
    let intermittent = trace();
    assert_eq!(
        count(&intermittent[warm..], "CreateBindGroup"),
        0,
        "intermittent particle visibility recreated a bind group"
    );
    let views_with_taa = instance
        .generate_report()
        .unwrap()
        .hub_report()
        .texture_views
        .num_allocated;
    // Turn TAA off while the pool is hidden: retired depth view must drop.
    settings.antialiasing = settings::Antialiasing::Off;
    view.resize(&device, SIZE, 1., &settings);
    draw(&mut view, &away, &settings);
    let views_without_taa = instance
        .generate_report()
        .unwrap()
        .hub_report()
        .texture_views
        .num_allocated;
    assert!(
        views_without_taa < views_with_taa,
        "retired depth view stayed pinned while pool was hidden ({views_without_taa} vs {views_with_taa})"
    );
    drop((output, view, scene, renderer, queue, device, instance));
    let _ = std::fs::remove_dir_all(&directory);
}

// A pause that still advances, a fresh encoder or uniform upload for an
// absent field, or a program cache pinning removed buffers shows up in
// wgpu's actual command stream or live device objects.
#[test]
fn water_dispatches_only_for_steps_and_releases_its_storage() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-water-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let held = || {
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        [
            hub.buffers.num_allocated,
            hub.bind_groups.num_allocated,
            hub.compute_pipelines.num_allocated,
        ]
    };
    let mut scene = Scene::new(&device, &queue);
    let compiler = crate::view::compile::Compiler::new(&device);
    let mut water = crate::stages::water::Water::default();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let mut render = |scene: &mut Scene| {
        let start = trace().len();
        let mut encoder = device.create_command_encoder(&Default::default());
        water.encode(&compiler, (&device, &queue, &mut encoder), scene, None);
        queue.submit([encoder.finish()]);
        scene.test_frame(&device, &queue);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        trace()[start..].to_owned()
    };
    // Settle unrelated scene uploads before comparing command counts.
    render(&mut scene);
    let before = held();
    let off = render(&mut scene);
    let id = scene.add_water_field(Default::default(), &[]).unwrap();
    let still = render(&mut scene);
    assert_eq!(held()[2], before[2]);
    let step = |s: &mut Scene| {
        s.advance_water(
            id,
            0.01,
            &[crate::WaterImpulse {
                center: [4., 4.],
                radius: 0.5,
                height: 0.1,
            }],
        )
        .unwrap();
    };
    step(&mut scene);
    let on = render(&mut scene);
    let active = held();
    let paused = render(&mut scene);
    assert_eq!(test_support::allocations(|| step(&mut scene)), 0);
    let warm = render(&mut scene);
    let textures = || {
        instance
            .generate_report()
            .unwrap()
            .hub_report()
            .textures
            .num_allocated
    };
    let unmasked = textures();
    let mut mask = vec![false; 128 * 128];
    mask[89] = true;
    scene.set_water_obstacles(id, &mask).unwrap();
    let installed = render(&mut scene);
    assert!(textures() > unmasked);
    assert_eq!(count(&installed, "DispatchWorkgroups"), 2);
    scene.set_water_obstacles(id, &mask).unwrap();
    let unchanged = render(&mut scene);
    assert_eq!(count(&unchanged, "DispatchWorkgroups"), 0);
    mask[89] = false;
    scene.set_water_obstacles(id, &mask).unwrap();
    assert_eq!(count(&render(&mut scene), "DispatchWorkgroups"), 2);
    scene.remove_shader_resource(id).unwrap();
    assert_eq!(textures(), unmasked);
    let removed = render(&mut scene);
    let after = held();
    assert!(active[0] > before[0] && active[1] > before[1] && active[2] > before[2]);
    assert_eq!(&before[..2], &after[..2]);
    for frame in [&off, &still, &paused, &removed] {
        assert_eq!(count(frame, "DispatchWorkgroups"), 0);
        assert_eq!(count(frame, "WriteBuffer"), 0);
    }
    for frame in [&on, &warm] {
        assert_eq!(count(frame, "DispatchWorkgroups"), 2);
        assert!(count(frame, "WriteBuffer") > 0);
    }
    for created in ["CreateBindGroup", "CreateBuffer", "CreateComputePipeline"] {
        assert_eq!(count(&warm, created), 0);
    }
    drop((water, scene, compiler, queue, device, instance));
    let _ = std::fs::remove_dir_all(&directory);
}

// Isolate residency, revision tracking and the mip pass from other scene
// uploads. A warm write must reuse its binding, a clean frame must issue
// no pass, and multiple notifications must coalesce into one refresh.
#[test]
fn in_place_ray_emission_and_alternating_inputs_reuse_the_chain() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-emission-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let ids = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    let ids2 = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    for model in [ids.model, ids2.model] {
        scene
            .add_instance(&device, &queue, InstanceState::new(model), Mobility::Static)
            .unwrap();
    }
    let (id, _) = test_support::emission_field(&device, [17, 9], &mut scene);
    let (b, _) = test_support::emission_field(&device, [17, 9], &mut scene);
    let held = || {
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        [
            hub.bind_groups.num_allocated,
            hub.buffers.num_allocated,
            hub.textures.num_allocated,
            hub.texture_views.num_allocated,
        ]
    };
    let compiler = crate::view::compile::Compiler::new(&device);
    let mut mips = crate::stages::mip_chains::MipChains::default();
    let mut frame = |scene: &mut Scene, materials: &[crate::MaterialId], id, writes: usize| {
        let attempt = scene.begin_frame(&device, &queue);
        let mut dirty = false;
        let allocations = test_support::allocations(|| {
            for &m in materials {
                scene.set_ray_emission(&queue, m, Some(id)).unwrap();
            }
            for _ in 0..writes {
                scene.shader_resource_written(id).unwrap();
            }
            dirty =
                scene.prepare_emission(&device, &queue, true, settings::WorldSpaceReflections::Off);
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        if dirty {
            mips.refresh_emission(&compiler, &device, &mut encoder, scene, None);
        }
        queue.submit([encoder.finish()]);
        scene.finish_frame(attempt);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        allocations
    };
    let single = [ids.materials[0]];
    let pair = [ids.materials[0], ids2.materials[0]];
    // Warm both single-material and shared two-material A/B alternations.
    frame(&mut scene, &single, id, 0);
    frame(&mut scene, &single, b, 0);
    frame(&mut scene, &single, id, 0);
    frame(&mut scene, &pair, id, 0);
    frame(&mut scene, &pair, b, 0);
    frame(&mut scene, &pair, id, 0);
    let warm = trace().len();
    assert_eq!(frame(&mut scene, &pair, id, 2), 0);
    let updated = trace();
    assert_eq!(count(&updated[warm..], "RunComputePass"), 1);
    assert_eq!(frame(&mut scene, &pair, id, 0), 0);
    let idle = trace();
    assert_eq!(count(&idle[updated.len()..], "RunComputePass"), 0);
    for next in [b, id, b, id, b, id, b, id] {
        assert_eq!(frame(&mut scene, &pair, next, 0), 0);
    }
    let swapped = trace();
    assert_eq!(count(&swapped[idle.len()..], "RunComputePass"), 8);
    for action in [
        "CreateBindGroup",
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
    ] {
        assert_eq!(
            count(&swapped[warm..], action),
            0,
            "steady frames recorded {action}"
        );
    }
    let both = held();
    scene.remove_shader_resource(b).unwrap();
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let one = held();
    assert_eq!(one, [both[0] - 1, both[1], both[2] - 1, both[3] - 1]);
    // The current texture remains registered, but the pass must drop
    // its reference and its uniform buffer as soon as it is disabled.
    assert!(!scene.prepare_emission(&device, &queue, false, settings::WorldSpaceReflections::Off));
    let off = held();
    assert_eq!(off, [one[0] - 1, one[1] - 1, one[2], one[3]]);
    for m in pair {
        scene.set_ray_emission(&queue, m, None).unwrap();
    }
    scene.remove_shader_resource(id).unwrap();
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let gone = held();
    eprintln!("held groups/buffers/textures/views: {both:?} -> {one:?} -> {off:?} -> {gone:?}");
    assert_eq!(gone, [off[0], off[1], off[2] - 1, off[3] - 1]);
    drop((mips, compiler, scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(&directory);
}

// Count actual project dispatches, retained device objects and binding churn.
// Repeated fields separated by long hidden stretches defeat parity-only caches.
#[test]
fn water_caustics_reuse_projection_and_retire_absent_consumers() {
    use crate::settings::{Antialiasing, CausticsQuality};
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-caustics-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let held = || {
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        [
            hub.buffers.num_allocated,
            hub.textures.num_allocated,
            hub.texture_views.num_allocated,
            hub.bind_groups.num_allocated,
        ]
    };
    let mut scene = Scene::new(&device, &queue);
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let fields = [0; 4].map(|_| {
        let view = crate::view::targets::target(
            &device,
            "authored water",
            SIZE,
            wgpu::TextureFormat::Rgba16Float,
        );
        scene
            .add_shader_resource(crate::ShaderResource::Texture2d(view.texture().clone()))
            .unwrap()
    });
    let basin = |field| {
        crate::WaterCaustics::new(
            field,
            ids.materials[0],
            Vec3::new(-4., 2., -4.),
            8.,
            [0.5, 4.],
        )
    };
    let mut renderer = crate::Renderer::new(&device);
    let settings = Settings {
        antialiasing: Antialiasing::Taa,
        water_caustics: CausticsQuality::Low,
        ..Default::default()
    };
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut view =
        crate::View::new(&renderer, &device, &queue, format, SIZE, 1., &settings).unwrap();
    let output = crate::view::targets::target(&device, "output", SIZE, format);
    let camera = |at| {
        let eye = Vec3::Z * 4.;
        let mut input = FrameInput::new(Camera {
            eye,
            view: glam::camera::rh::view::look_at_mat4(eye, at, Vec3::Y),
            projection: crate::perspective(1., 1., 0.1),
        });
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::new(0., -1., -1.),
            ..Default::default()
        });
        input
    };
    let facing = camera(Vec3::ZERO);
    let away = camera(Vec3::Z * 8.);
    let mut draw =
        |scene: &mut Scene, view: &mut crate::View, input: &FrameInput, settings: &Settings| {
            let mut encoder = device.create_command_encoder(&Default::default());
            let render_allocations = test_support::allocations(|| {
                renderer.render(
                    &device,
                    &queue,
                    &mut encoder,
                    scene,
                    &mut [crate::ViewFrame {
                        view,
                        input,
                        settings,
                        output: crate::ViewOutput::Texture(&output),
                        timing: None,
                    }],
                )
            });
            queue.submit([encoder.finish()]);
            let finish_allocations = test_support::allocations(|| renderer.finish_frame(scene));
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            (render_allocations, finish_allocations)
        };
    for _ in 0..6 {
        draw(&mut scene, &mut view, &facing, &settings);
    }
    let baseline = held();
    scene.set_water_caustics(Some(basin(fields[0]))).unwrap();
    assert!(matches!(
        scene.remove_shader_resource(fields[0]),
        Err(crate::SceneError::ShaderResourceInUse)
    ));
    draw(&mut scene, &mut view, &away, &settings);
    assert_eq!(held(), baseline);
    let start = trace().len();
    draw(&mut scene, &mut view, &facing, &settings);
    let cold = trace();
    assert!(cold[start..].contains("water caustics"));
    let active = held();
    assert!(active[1] > baseline[1] && active[0] > baseline[0]);
    draw(&mut scene, &mut view, &facing, &settings);
    let still = trace();
    assert!(!still[cold.len()..].contains("water caustics"));
    scene.shader_resource_written(fields[0]).unwrap();
    draw(&mut scene, &mut view, &facing, &settings);
    let changed = trace();
    assert!(changed[still.len()..].contains("water caustics"));
    // An unchanged frame omits the scatter and resolve dispatches.
    assert_eq!(
        count(&changed[still.len()..], "DispatchWorkgroups"),
        count(&still[cold.len()..], "DispatchWorkgroups") + 2,
    );
    eprintln!("caustics [buffers, textures, views, groups] dry {baseline:?}, active {active:?}");
    let mut cycle = |scene: &mut Scene, view: &mut crate::View| {
        let mut counts = [(0, 0); 12];
        for (tick, index) in [0, 1, 2, 3, 3, 3, 3, 3, 3, 2, 1, 0].into_iter().enumerate() {
            assert_eq!(
                test_support::allocations(|| scene
                    .set_water_caustics(Some(basin(fields[index])))
                    .unwrap()),
                0
            );
            counts[tick] = draw(
                scene,
                view,
                if (4..9).contains(&tick) {
                    &away
                } else {
                    &facing
                },
                &settings,
            );
        }
        counts
    };
    cycle(&mut scene, &mut view);
    let warm = trace().len();
    let counts = cycle(&mut scene, &mut view);
    // wgpu allocates to record commands and serialise the trace. Keep the
    // full counts for stack attribution, separate from the CPU-only finish.
    assert!(counts.iter().all(|&(_, finish)| finish == 0), "{counts:?}");
    eprintln!("warm (render, finish) allocations including wgpu trace: {counts:?}");
    let all = trace();
    for action in [
        "CreateBindGroup",
        "CreateTexture",
        "CreateBuffer",
        "CreateTextureView",
        "CreateComputePipeline",
        "CreateRenderPipeline",
    ] {
        assert_eq!(count(&all[warm..], action), 0, "{action}");
    }
    let before = held();
    scene.remove_shader_resource(fields[1]).unwrap();
    let after = held();
    assert!(
        after[3] < before[3] && after[1] < before[1],
        "dormant field held by a group"
    );
    let disabled = Settings {
        water_caustics: CausticsQuality::Off,
        ..settings
    };
    draw(&mut scene, &mut view, &facing, &disabled);
    let dry = held();
    draw(&mut scene, &mut view, &facing, &settings);
    assert!(held()[1] > dry[1]);
    scene.set_water_caustics(None).unwrap();
    assert_eq!(held(), dry);
    scene.set_water_caustics(Some(basin(fields[0]))).unwrap();
    draw(&mut scene, &mut view, &facing, &settings);
    // A finished scene attempt omitting this view retires the lease.
    scene.test_frame(&device, &queue);
    assert_eq!(held(), dry);
    draw(&mut scene, &mut view, &facing, &settings);
    view.resize(&device, [128, 128], 1., &settings);
    let resized = held();
    scene.set_water_caustics(None).unwrap();
    assert_eq!(held(), resized, "resize held the old projection");
    // Foam swaps the backing buffer, but has no optical effect. Compare
    // actual dispatch counts against a pause and a reset.
    view.resize(&device, SIZE, 1., &settings);
    let water = scene
        .add_water_field(
            crate::WaterField {
                extent: 8.,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    scene.set_water_caustics(Some(basin(water))).unwrap();
    scene
        .advance_water(
            water,
            0.01,
            &[crate::WaterImpulse {
                center: [4.; 2],
                radius: 1.,
                height: 0.1,
            }],
        )
        .unwrap();
    draw(&mut scene, &mut view, &facing, &settings);
    let mut dispatches = |scene: &mut Scene| {
        let from = trace().len();
        draw(scene, &mut view, &facing, &settings);
        count(&trace()[from..], "DispatchWorkgroups")
    };
    let paused = dispatches(&mut scene);
    scene.set_water_foam(water, true).unwrap();
    assert_eq!(dispatches(&mut scene), paused + 1, "foam only republishes");
    scene.reset_water(water).unwrap();
    assert_eq!(dispatches(&mut scene), paused + 2, "reset must reproject");
    // Both cameras see the cube bounds, but the reflected camera omits
    // its own material. Only the main view may dispatch projection.
    let mirror = scene
        .add_planar_reflector(crate::PlanarReflector::new(Vec3::Z * 0.5, Vec3::Z))
        .unwrap();
    let mut material = scene.material(ids.materials[0]).unwrap();
    material.planar_reflector = Some(mirror);
    scene
        .set_material(&queue, ids.materials[0], material)
        .unwrap();
    draw(&mut scene, &mut view, &facing, &disabled);
    assert_eq!(view.planar_reflections(&device).len(), 1);
    let start = trace().len();
    draw(&mut scene, &mut view, &facing, &disabled);
    let off = trace();
    draw(&mut scene, &mut view, &facing, &settings);
    assert_eq!(
        count(&trace()[off.len()..], "DispatchWorkgroups"),
        count(&off[start..], "DispatchWorkgroups") + 2
    );
    drop((renderer, view, output, scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}

// Separate SGL's CPU edits and triangle builder from wgpu's own queue
// staging allocations. Observe the real uploads through wgpu's trace.
#[test]
fn displaced_rays_reuse_geometry_and_scratch() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-displaced-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, id) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let poses = test_support::ray_cube(&device, &queue, &mut scene, id);
    let baseline = scene.diagnostic_resources();
    let mut cycle = || {
        for positions in &poses {
            scene
                .set_instance_ray_positions(id, Some(positions.clone()))
                .unwrap();
            scene.prepare_displacements(&device, &queue, !0, 0., true, |_, _, _| true);
            scene.finish_displacements(&device, &queue, false);
            scene.update_rays(&queue, !0, false);
            queue.submit([]);
        }
    };
    cycle();
    let start = trace().len();
    cycle();
    let warm = trace();
    assert_eq!(count(&warm[start..], "CreateBuffer"), 0);
    assert_eq!(count(&warm[start..], "CreateBindGroup"), 0);
    let allocations = test_support::allocations(|| {
        for positions in &poses {
            scene
                .set_instance_ray_positions(id, Some(positions.clone()))
                .unwrap();
        }
    });
    assert_eq!(allocations, 0);
    scene.set_instance_ray_positions(id, None).unwrap();
    assert_eq!(
        scene.diagnostic_resources().ray_source_live,
        baseline.ray_source_live
    );
    drop((scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}

// The hardware path has independent descriptor lists and a per-instance
// cache. Count SGL's selection and commit on edited frames, outside wgpu's
// recording and staging. The encoder counters prove a rebuild was exercised.
#[test]
fn displaced_rays_reuse_hardware_build_storage() {
    let Some((device, queue)) = test_support::ray_tracing_device(|l| l) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, id) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let poses = test_support::ray_cube(&device, &queue, &mut scene, id);
    for i in 0..6 {
        scene
            .set_instance_ray_positions(id, Some(poses[i % 2].clone()))
            .unwrap();
        let attempt = scene.begin_frame(&device, &queue);
        scene.prepare_displacements(&device, &queue, !0, 0., true, |_, _, _| true);
        let start = crate::counters::snapshot();
        let mut allocations = test_support::allocations(|| {
            scene
                .prepare_acceleration_structures(
                    &device,
                    &queue,
                    glam::Vec3::ZERO,
                    crate::shading::RayQueryForm::Baseline,
                )
                .unwrap();
        });
        scene.finish_displacements(&device, &queue, true);
        let mut encoder = device.create_command_encoder(&Default::default());
        scene.encode_acceleration_structures(&mut encoder);
        queue.submit([encoder.finish()]);
        allocations += test_support::allocations(|| assert!(scene.finish_frame(attempt)));
        if i >= 3 {
            assert_eq!(
                crate::counters::snapshot()
                    .since(&start)
                    .deformed_blas_builds,
                1
            );
            assert_eq!(allocations, 0);
        }
    }
}

// Observe the actual admitted wgpu handle and the triangle builder, counting
// host allocations outside queue staging and command recording.
fn displaced_camera_cycle(swap: bool) {
    use super::effective;
    use crate::content::identity::Identity;
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| wgpu::Limits {
        max_tlas_instance_count: 1,
        ..limits
    }) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (model, a) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let [positions, _] = test_support::ray_cube(&device, &queue, &mut scene, a);
    scene
        .set_instance_ray_positions(a, Some(positions.clone()))
        .unwrap();
    let b = if swap {
        let id = scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::X * 4.),
                    ..InstanceState::new(model.model)
                },
                Mobility::Static,
            )
            .unwrap();
        scene
            .set_instance_ray_positions(id, Some(positions))
            .unwrap();
        id
    } else {
        a
    };
    let mut shared = super::shared::Shared::new(&device);
    let settings = Settings {
        world_space_reflections: settings::WorldSpaceReflections::Moving,
        screen_space_reflections: settings::ScreenSpaceReflections::Full,
        hardware_ray_tracing: true,
        ray_traced_shadows: false,
        dynamic_gi: settings::DynamicGiQuality::Off,
        ..Default::default()
    };
    let eyes = [
        Vec3::Z * 3.,
        if swap {
            Vec3::new(4., 0., 3.)
        } else {
            -Vec3::Z * 2000.
        },
    ];
    let mut handles: [Option<wgpu::Blas>; 2] = [None, None];
    for tick in 0..10 {
        let index = tick % 2;
        let eye = eyes[index];
        let input = FrameInput::new(Camera {
            eye,
            view: Mat4::from_translation(-eye),
            projection: crate::perspective(1., 1., 0.1),
        });
        let effective = effective::resolve(
            &settings,
            &input,
            effective::SceneContent::of(&scene, &input),
            shared.device(false, false),
        );
        let attempt = scene.begin_frame(&device, &queue);
        let before = crate::counters::snapshot();
        let mut allocations = test_support::allocations(|| {
            shared.prepare.reach.displacements(
                (&device, &queue),
                &mut scene,
                &input,
                (true, false),
                std::iter::once((effective, &input, SIZE)),
            );
            scene
                .prepare_acceleration_structures(
                    &device,
                    &queue,
                    eye,
                    crate::shading::RayQueryForm::Baseline,
                )
                .unwrap();
            scene.finish_displacements(&device, &queue, true);
        });
        let accel = scene.acceleration_structures().unwrap();
        if swap || index == 0 {
            assert!(accel.holds([a, b][index].index()));
            let blas = accel.admitted_blas().unwrap();
            assert_eq!(handles[index].get_or_insert_with(|| blas.clone()), blas);
        } else {
            assert!(accel.admitted_blas().is_none());
            assert_eq!(
                scene.ray_displacement(a).unwrap(),
                crate::RayDisplacement::Inactive
            );
        }
        scene.update_rays(&queue, !0, true);
        let mut encoder = device.create_command_encoder(&Default::default());
        scene.encode_acceleration_structures(&mut encoder);
        queue.submit([encoder.finish()]);
        allocations += test_support::allocations(|| assert!(scene.finish_frame(attempt)));
        if tick >= 4 {
            let delta = crate::counters::snapshot().since(&before);
            assert_eq!(delta.step(crate::counters::BuildStep::RayBvh).calls, 0);
            assert_eq!(delta.deformed_blas_builds + delta.blas_builds, 0);
            assert_eq!(allocations, 0, "tick {tick}");
        }
    }
}

#[test]
fn displaced_hybrid_reach_oscillation_reuses_geometry() {
    displaced_camera_cycle(false)
}

#[test]
fn displaced_one_slot_swaps_reuse_both_trees_and_blases() {
    displaced_camera_cycle(true)
}

#[test]
fn displaced_hardware_fallback_narrows_direct_reflection_reach() {
    use super::effective;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, id) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let [positions, _] = test_support::ray_cube(&device, &queue, &mut scene, id);
    let mut state = *scene.instance(id).unwrap();
    state.pose = Mat4::from_translation(Vec3::Z * 2000.);
    scene.set_instance(&queue, id, state).unwrap();
    scene
        .set_instance_ray_positions(id, Some(positions))
        .unwrap();
    let input = FrameInput::new(Camera {
        eye: Vec3::Z * 3.,
        view: Mat4::from_translation(-Vec3::Z * 3.),
        projection: crate::perspective(1., 1., 0.1),
    });
    let settings = Settings {
        world_space_reflections: settings::WorldSpaceReflections::All,
        screen_space_reflections: settings::ScreenSpaceReflections::Full,
        hardware_ray_tracing: true,
        ray_traced_shadows: false,
        dynamic_gi: settings::DynamicGiQuality::Off,
        ..Default::default()
    };
    let mut effective = effective::resolve(
        &settings,
        &input,
        effective::SceneContent::of(&scene, &input),
        effective::Device {
            fsr_running: false,
            fused_supported: true,
            occlusion_supported: false,
            ray_queries: Some(crate::shading::RayQueryForm::Baseline),
            tier: crate::shading::bind::BindingTier::Extended,
        },
    );
    effective.hardware_ray_tracing =
        crate::view::effective::HardwareRayTracing::On(crate::shading::RayQueryForm::Baseline);
    let mut shared = super::shared::Shared::new(&device);
    shared.prepare.reach.displacements(
        (&device, &queue),
        &mut scene,
        &input,
        (true, false),
        std::iter::once((effective, &input, SIZE)),
    );
    assert_eq!(
        scene.ray_displacement(id).unwrap(),
        crate::RayDisplacement::Active
    );
    shared.prepare.reach.narrow_for_portable(&mut scene);
    scene.finish_displacements(&device, &queue, false);
    assert_eq!(
        scene.ray_displacement(id).unwrap(),
        crate::RayDisplacement::Inactive
    );
}

// Exercise both sides of the ocean surface and the game's input groups.
// A hidden draw can leave either parity dormant for many frames.
#[test]
fn ocean_pauses_reuses_and_releases_its_storage() {
    use crate::{Ocean, settings::OceanQuality};
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-ocean-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let held = || {
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        (hub.buffers.num_allocated, hub.bind_groups.num_allocated)
    };
    let mut scene = Scene::new(&device, &queue);
    let (asset, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let material = asset.materials[0];
    let plain = scene.material(material).unwrap();
    let id = scene.add_ocean(Default::default()).unwrap();
    let shader = scene
        .add_shader(
            crate::ShaderSource {
                label: "ocean trace".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position+=shader_vertex_0(ctx,v.position,0.).displacement;
 out.custom=vec4f(v.position,1.);
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface{
 var out=s;
 out.normal=shader_input_0(ctx.custom.xyz,0.).normal;
 return out;
}
"#
                .into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    test_support::set_shader(&mut scene, &queue, material, (shader, 3.));
    let mut settings = Settings {
        antialiasing: settings::Antialiasing::Taa,
        ..Default::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(
        &device,
        "ocean output",
        SIZE,
        crate::shading::gbuffer::COLOR,
    );
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let mut draw = |scene: &mut Scene, level, seconds, visible| {
        settings.ocean = level;
        let center = -scene.origin().as_vec3();
        let eye = center + Vec3::new(seconds as f32 * 0.02, 2., 6.);
        let camera = Camera {
            eye,
            view: glam::camera::rh::view::look_at_mat4(
                eye,
                if visible { center } else { eye + Vec3::Z },
                Vec3::Y,
            ),
            projection: crate::perspective(1., 1., 0.1),
        };
        scene
            .set_ocean(
                id,
                Ocean {
                    seconds,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &FrameInput::new(camera),
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    let high = OceanQuality::High;
    let off = OceanQuality::Off;
    for _ in 0..3 {
        draw(&mut scene, off, 0., true);
    }
    // Warm both TAA mask parities too. The first changing surface makes
    // them resident for the lifetime of the view, independent of the sea.
    let flat_buffers = held().0;
    draw(&mut scene, high, 1., true);
    draw(&mut scene, high, 2., true);
    draw(&mut scene, off, 2., true);
    let base = held();
    assert_eq!(base.0, flat_buffers);
    for time in [1., 2., 2., 3., 3., 4.] {
        draw(&mut scene, high, time, true);
    }
    let warm = trace().len();
    for i in 5..=21 {
        let shift = if i % 2 == 0 { 16. } else { -16. };
        scene.move_origin(&device, &queue, Vec3::X * shift).unwrap();
        draw(&mut scene, high, i as f64, !(7..19).contains(&i));
    }
    let events = trace();
    let events = &events[warm..];
    assert!(count(events, "DispatchWorkgroups") > 0);
    for event in [
        "CreateBindGroup",
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
    ] {
        assert_eq!(count(events, event), 0, "{event}");
    }
    let start = trace().len();
    draw(&mut scene, high, 22., true);
    let moving = trace();
    let dispatches = count(&moving[start..], "DispatchWorkgroups");
    draw(&mut scene, high, 22., true);
    let pause = trace();
    assert_eq!(
        count(&pause[moving.len()..], "DispatchWorkgroups") + 2,
        dispatches
    );
    assert!(held().0 > base.0);
    draw(&mut scene, off, 22., true);
    assert_eq!(held(), base);
    draw(&mut scene, high, 22., true);
    scene.set_material(&queue, material, plain).unwrap();
    scene.remove_shader(shader).unwrap();
    scene.remove_shader_resource(id).unwrap();
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert!(held().0 <= base.0 && held().1 <= base.1);
    drop((output, renderer, scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}

// A water surface may stay on screen through many turns of depth and
// temporal parity while the wave field pauses. Exercise both wave buffers
// against both depth parities, then leave the basin entirely. wgpu's live
// object report catches even a cached group retaining a discarded target.
#[test]
fn waterline_retains_live_parities_and_releases_dry_views() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("waterline-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut renderer = crate::Renderer::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let field = scene
        .add_water_field(Default::default(), &vec![false; 128 * 128])
        .unwrap();
    let ocean = scene
        .add_ocean(crate::Ocean {
            height: 0.25,
            ..Default::default()
        })
        .unwrap();
    let ids = scene
        .add_asset(
            &device,
            &queue,
            square(
                16.,
                Material {
                    transmission: 1.,
                    ior: 1.33,
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                ..InstanceState::new(ids.model)
            },
            Mobility::Static,
        )
        .unwrap();
    // Keep a second blend visible while the top comes and goes.
    let pane = scene.add_asset(&device, &queue, pane()).unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(0., -1.6, -1.5))
                    * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
                    * Mat4::from_scale(Vec3::splat(7.)),
                ..InstanceState::new(pane.model)
            },
            Mobility::Static,
        )
        .unwrap();
    let shader = test_support::add_test_shader(&mut scene);
    test_support::set_shader(&mut scene, &queue, ids.materials[0], (shader, 1.));
    let m = crate::WaterMedium {
        field_origin: None,
        ocean: Some(ocean),
        surface: ids.materials[0],
        bounds: [Vec3::new(-16., -2., -16.), Vec3::new(16., 0., 16.)],
        extinction: Vec3::ONE,
        in_scattering: Vec3::Y,
        field: Some(field),
        style: crate::WaterStyle::default(),
    };
    let settings = Settings {
        preset: settings::RenderPreset::Low,
        ocean: settings::OceanQuality::Low,
        antialiasing: settings::Antialiasing::Taa,
        screen_space_reflections: settings::ScreenSpaceReflections::Off,
        ..Default::default()
    };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let output = crate::view::targets::target(&device, "dive", SIZE, format);
    let mut view =
        crate::View::new(&renderer, &device, &queue, format, SIZE, 1., &settings).unwrap();
    let measure = std::cell::Cell::new(false);
    let mut draw = |scene: &mut Scene, eye: Vec3| {
        // Measure the production cache lookup in isolation from the
        // driver's command recording and trace serialization.
        view.transparent.measure_blended = if measure.get() {
            Some(|work| {
                assert_eq!(test_support::allocations(work), 0, "warm blended bindings");
            })
        } else {
            None
        };
        let input = FrameInput::new(Camera {
            eye,
            view: Mat4::from_rotation_x(if eye.z != 0. {
                0.
            } else if eye.y < 0. {
                std::f32::consts::FRAC_PI_2
            } else {
                0.6
            }) * Mat4::from_translation(-eye),
            projection: crate::perspective(1., 1., 0.1),
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &mut [crate::ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: crate::ViewOutput::Texture(&output),
                timing: None,
            }],
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        view.settle(false);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    let dry = Vec3::new(0., -1., -17.);
    let textures = || {
        instance
            .generate_report()
            .unwrap()
            .hub_report()
            .textures
            .num_allocated
    };
    scene.set_water_medium(Some(m)).unwrap();
    draw(&mut scene, dry);
    draw(&mut scene, dry);
    let outside = trace();
    assert!(
        !outside.contains("waterline")
            && !outside.contains("water span")
            && !outside.contains("water background")
            && !outside.contains("water path"),
        "dry scene compiled or drew a waterline"
    );
    let cycle = |scene: &mut Scene, draw: &mut dyn FnMut(&mut Scene, Vec3)| {
        for i in 0..12 {
            if i == 0 || i == 6 {
                scene
                    .advance_water(
                        field,
                        1. / 60.,
                        &[crate::WaterImpulse {
                            center: [16.; 2],
                            height: 0.1,
                            radius: 2.,
                        }],
                    )
                    .unwrap();
            }
            draw(scene, Vec3::Y * if i % 4 < 2 { 0.2 } else { -1. });
        }
    };
    cycle(&mut scene, &mut draw);
    let warm = trace().len();
    measure.set(true);
    cycle(&mut scene, &mut draw);
    measure.set(false);
    let steady = trace();
    let frames = &steady[warm..];
    assert!(frames.contains("waterline"));
    assert_eq!(
        frames.matches("blended receivers").count(),
        6,
        "two top frames and two submerged frames per cycle"
    );
    assert!(frames.matches("transparent draws").count() >= 12);
    let held = || {
        let report = instance.generate_report().unwrap();
        let h = report.hub_report();
        [
            h.bind_groups.num_allocated,
            h.buffers.num_allocated,
            h.textures.num_allocated,
            h.texture_views.num_allocated,
            h.render_pipelines.num_allocated,
        ]
    };
    let peak = held();
    for kind in [
        "CreateTexture",
        "CreateTextureView",
        "CreateBuffer",
        "CreateBindGroup",
        "CreateRenderPipeline",
    ] {
        assert_eq!(count(frames, kind), 0, "dive recreated {kind}");
    }
    let live = textures();
    draw(&mut scene, dry);
    assert!(
        textures() + 4 <= live,
        "dry view retained the snapshot or path history"
    );
    draw(&mut scene, Vec3::Y);
    let active = textures();
    scene.set_water_medium(None).unwrap();
    draw(&mut scene, dry);
    assert!(
        textures() + 4 <= active,
        "disabled water retained private textures"
    );
    eprintln!(
        "water groups/buffers/textures/views/pipelines {peak:?} -> {:?}",
        held()
    );
    drop((view, output, renderer, scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}

// AR-14 covers warmed frames. Material edits are exempt. Separately
// check that changing only a level reuses the GPU bindings. CPU counts
// isolate validation and frame completion, excluding set_material and
// wgpu's staging and encoding allocations.
#[test]
fn shader_modifiers_reuse_warm_bindings_while_wetness_changes() {
    warm_shader_bindings(None);
}

mod toon_tests {
    #[test]
    fn a_toon_material_reuses_its_shader_bindings() {
        super::warm_shader_bindings(Some(crate::ToonShading::default()));
    }
}

fn warm_shader_bindings(toon: Option<crate::ToonShading>) {
    use super::shader_tests::{Harness, settings};
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!(
            "sgl-modifiers-{}-{}",
            std::process::id(),
            toon.is_some()
        ));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let mut h = Harness::on((device, queue), settings());
    let mut asset = test_support::cube();
    test_support::add_detail(&mut asset);
    asset.materials[0].metallic = 0.;
    asset.materials[0].toon = toon;
    asset.materials[0].wetness = Some(crate::Wetness {
        level: 0.5,
        porosity: 0.5,
    });
    let (ids, _) = test_support::add_static(&h.device, &h.queue, &mut h.scene, asset);
    let id = ids.materials[0];
    let field = test_support::field_shader(&h.device, &mut h.scene);
    test_support::set_shader(&mut h.scene, &h.queue, id, (field.0, 0.5));
    let eye = Vec3::Z * 4.;
    let input = FrameInput::new(Camera {
        eye,
        view: Mat4::from_translation(-eye),
        projection: crate::perspective(1., 1., 0.1),
    });
    for _ in 0..4 {
        h.frame(&input);
    }
    h.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let warm = trace().len();
    for level in [0.75, 0.25, 0.5] {
        let scene = &mut h.scene;
        let mut next = scene.material(id).unwrap();
        next.wetness.as_mut().unwrap().level = level;
        if let Some(response) = &mut next.toon {
            response.softness = level;
        }
        let allocations = test_support::allocations(|| {
            scene
                .materials
                .validate_edit(
                    (
                        &scene.shaders,
                        &scene.render_textures,
                        &scene.planar_reflectors,
                    ),
                    id,
                    &next,
                )
                .unwrap();
        });
        assert_eq!(allocations, 0, "validating an unchanged binding layout");
        scene.set_material(&h.queue, id, next).unwrap();
        let mut encoder = h.device.create_command_encoder(&Default::default());
        h.renderer.render(
            &h.device,
            &h.queue,
            &mut encoder,
            scene,
            &input,
            &h.settings,
            &h.output,
            None,
        );
        h.queue.submit([encoder.finish()]);
        assert_eq!(
            test_support::allocations(|| h.renderer.finish_frame(scene)),
            0
        );
    }
    h.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let all = trace();
    let frames = &all[warm..];
    assert!(count(frames, "RunRenderPass") >= 3);
    for action in [
        "CreateBindGroup",
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
        "CreateRenderPipeline",
    ] {
        assert_eq!(count(frames, action), 0, "{action} during a level edit");
    }
    drop((h, instance));
    let _ = std::fs::remove_dir_all(&directory);
}

// Warm a real animated bake, vertex and portable leaf update. Observe
// allocations in SGL selection separately from wgpu's staging and encoding.
#[test]
fn ray_producers_reuse_warm_geometry_and_groups() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-producer-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, id) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    test_support::ray_producers(&device, &queue, &mut scene, id);
    let compiler = crate::view::compile::Compiler::new(&device);
    let mut stage = crate::stages::ray_producers::RayProducers::default();
    let mut mips = crate::stages::mip_chains::MipChains::default();
    let mut run = |time: f64, active: bool| {
        let attempt = scene.begin_frame(&device, &queue);
        let mut refresh = false;
        let allocations = test_support::allocations(|| {
            scene.prepare_displacements(&device, &queue, !0, time, active, |_, _, _| true);
            if active {
                scene.finish_displacements(&device, &queue, false);
            }
            scene.ray_emission.clock(time);
            refresh = scene.prepare_emission(
                &device,
                &queue,
                active,
                settings::WorldSpaceReflections::Off,
            );
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        stage.encode(
            &compiler,
            (&device, &queue, &mut encoder),
            &mut scene,
            time,
            None,
        );
        if refresh {
            mips.refresh_emission(&compiler, &device, &mut encoder, &mut scene, None);
        }
        queue.submit([encoder.finish()]);
        scene.finish_frame(attempt);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        allocations
    };
    let start = trace().len();
    run(0., false);
    let idle = trace();
    assert_eq!(count(&idle[start..], "DispatchWorkgroups"), 0);
    run(1., true);
    let start = trace().len();
    let before = crate::counters::snapshot();
    assert_eq!(run(2., true), 0);
    // The cube's 24 packed vertices alone would exceed this budget.
    assert!(crate::counters::snapshot().since(&before).uploaded_bytes() < 256);
    let warm = trace();
    assert!(count(&warm[start..], "DispatchWorkgroups") > 0);
    for operation in [
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
        "CreateBindGroup",
        "CreateComputePipeline",
        "CreateShaderModule",
    ] {
        assert_eq!(count(&warm[start..], operation), 0, "{operation}");
    }
    drop((stage, mips, scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}

// The trace catches create-and-drop churn that live counts cannot see.
// Counts after disable also catch layer programs retained by the backdrop.
#[test]
fn sky_layer_reuses_warm_bindings_and_releases_on_disable() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-sky-layer-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let held = || {
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        [
            hub.buffers.num_allocated,
            hub.bind_groups.num_allocated,
            hub.render_pipelines.num_allocated,
            hub.compute_pipelines.num_allocated,
            hub.shader_modules.num_allocated,
        ]
    };
    let mut scene = Scene::new(&device, &queue);
    let shader = "struct SkyLayerParams { gain:f32 }
        fn sky_layer(base:vec3f,c:SkyLayerContext,p:SkyLayerParams)->vec3f {
            return base+vec3f(c.phase*p.gain);
        }";
    let id = scene.add_sky_layer(shader).unwrap();
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        ..Default::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output =
        crate::view::targets::target(&device, "sky layer", SIZE, crate::shading::gbuffer::COLOR);
    let mut input = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
    });
    input.backdrop = crate::Backdrop::Environment {
        yaw: 0.,
        brightness: 1.,
    };
    let mut frame = |renderer: &mut TestRenderer, scene: &mut Scene, layer| {
        input.elapsed_seconds += 0.25;
        input.environment = crate::FrameEnvironment::Sky(crate::Sky {
            layer,
            aerial_perspective: 0.,
            ..Default::default()
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    for _ in 0..3 {
        frame(&mut renderer, &mut scene, None);
    }
    let baseline = held();
    let layer = scene.sky_layer(id, &1f32.to_le_bytes()).unwrap();
    frame(&mut renderer, &mut scene, Some(layer));
    assert!(held()[2] > baseline[2] && held()[3] > baseline[3]);
    let start = trace().len();
    for index in 1..=16 {
        let layer = scene.sky_layer(id, &(index as f32).to_le_bytes()).unwrap();
        frame(&mut renderer, &mut scene, Some(layer));
    }
    renderer.view.sky_environment_pending();
    let mut next = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
    });
    let allocations = test_support::allocations(|| {
        next.environment = crate::FrameEnvironment::Sky(crate::Sky {
            layer: Some(scene.sky_layer(id, &22f32.to_le_bytes()).unwrap()),
            aerial_perspective: 0.,
            ..Default::default()
        });
        let view = &mut renderer.view;
        view.sky.prepare(
            (&device, &renderer.renderer.shared.compiler),
            &next,
            next.camera.eye,
            false,
            scene.applied_sky_layer(&next),
        );
        view.opaque.backdrop.set_layer(view.sky.layer_bindings());
    });
    assert_eq!(allocations, 0, "warm layer selection and sky planning");
    let warm = trace();
    for op in [
        "CreateBuffer",
        "CreateBindGroup",
        "CreateTexture",
        "CreateTextureView",
        "CreateRenderPipeline",
        "CreateComputePipeline",
        "CreateShaderModule",
    ] {
        assert_eq!(count(&warm[start..], op), 0, "{op}");
    }
    frame(&mut renderer, &mut scene, None);
    assert_eq!(held(), baseline);
    frame(&mut renderer, &mut scene, Some(layer));
    scene.remove_sky_layer(id).unwrap();
    frame(&mut renderer, &mut scene, Some(layer));
    assert_eq!(held(), baseline);
    drop((renderer, scene, output, device, queue, instance));
    let _ = std::fs::remove_dir_all(directory);
}

#[test]
fn glow_programs_compile_and_reuse_warm_bindings() {
    glow_bindings(16);
}
#[test]
fn extended_glow_programs_compile_and_reuse_warm_bindings() {
    glow_bindings(48);
}
fn glow_bindings(sampled: u32) {
    let instance = wgpu::Instance::default();
    let Some(adapter) = test_support::adapter_of(&instance) else {
        return;
    };
    let mut limits = crate::graphics_device::limits(&adapter);
    if limits.max_sampled_textures_per_shader_stage < sampled {
        return;
    }
    limits.max_sampled_textures_per_shader_stage = sampled;
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("glow-{sampled}-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        trace: wgpu::Trace::Directory(directory.clone()),
        ..Default::default()
    }))
    .unwrap();
    let trace = || std::fs::read_to_string(directory.join("trace.ron")).unwrap();
    let mut renderer = crate::Renderer::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let surface = scene
        .add_asset(
            &device,
            &queue,
            square(
                8.,
                Material {
                    transmission: 1.,
                    ior: 1.33,
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                ..InstanceState::new(surface.model)
            },
            Mobility::Static,
        )
        .unwrap();
    let basin = crate::WaterMedium {
        surface: surface.materials[0],
        bounds: [Vec3::new(-8., -2., -8.), Vec3::new(8., 0., 8.)],
        extinction: Vec3::ONE,
        in_scattering: Vec3::Y,
        field: None,
        field_origin: None,
        ocean: None,
        style: crate::WaterStyle::default(),
    };
    let fields = test_support::field_buffers(&device, &mut scene);
    // Fill every sampled slot left by the unlit frame, depth and exposure.
    // The wet layout adds a storage texture, so the same inputs must fit.
    let texture = test_support::hdr_texture(&device, &queue, [1, 1], &[[0.; 4]]);
    let image = scene
        .add_shader_resource(crate::ShaderResource::Texture2d(texture.texture().clone()))
        .unwrap();
    let mut resources = vec![image; (sampled - 5) as usize];
    resources.insert(0, fields[0]);
    let mut wgsl = String::from(
        "struct GlowParams{gain:f32}
        fn glow_fragment(c:vec4f,x:GlowContext,p:GlowParams)->vec4f{
            var result=c*p.gain+shader_input_0(0u);",
    );
    for slot in 1..resources.len() {
        wgsl.push_str(&format!("result+=shader_input_{slot}(vec2u());"));
    }
    wgsl.push_str("return result;}");
    let shader = scene
        .add_glow_shader(
            crate::ShaderSource {
                label: "pulse".into(),
                wgsl,
            }
            .with_resources(resources.clone()),
        )
        .unwrap();
    use crate::effects::{Glow, GlowBatch, GlowBlend, GlowShader};
    // Separate triangles on either side of the view. Red comes only from
    // alpha over, blue only from additive light. The water scatters green.
    let triangle = |x: f32, color| {
        [[x - 0.75, -2., -3.], [x + 0.75, -2., -3.], [x, 0., -3.]].map(|position| Glow {
            position,
            color,
            ..Default::default()
        })
    };
    let red = [1., 0., 0., 1.];
    let blue = [0., 0., 1., 1.];
    let left = [triangle(-0.8, red), triangle(-0.8, blue)];
    let right = [triangle(0.8, red), triangle(0.8, blue)];
    let mut submit = |scene: &mut Scene, tick: usize| {
        resources[0] = fields[tick % 2];
        scene.set_glow_shader_resources(shader, &resources).unwrap();
        let params = (tick as f32).to_ne_bytes();
        let program = Some(GlowShader {
            shader,
            parameters: &params,
        });
        scene
            .update_effects(
                &device,
                &queue,
                &[
                    GlowBatch {
                        blend: GlowBlend::Blended,
                        ..GlowBatch::new(&left[0])
                    },
                    GlowBatch {
                        blend: GlowBlend::Blended,
                        shader: program,
                        ..GlowBatch::new(&right[0])
                    },
                    GlowBatch::new(&left[1]),
                    GlowBatch {
                        shader: program,
                        ..GlowBatch::new(&right[1])
                    },
                ],
            )
            .unwrap();
    };
    let input = FrameInput::new(Camera {
        eye: -Vec3::Y,
        view: Mat4::from_translation(Vec3::Y),
        projection: crate::perspective(1., 1., 0.1),
    });
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let output = crate::view::targets::target(&device, "glow", SIZE, format);
    for wet in [false, true] {
        scene.set_water_medium(wet.then_some(basin)).unwrap();
        for aa in [settings::Antialiasing::Off, settings::Antialiasing::Taa] {
            let settings = Settings {
                preset: settings::RenderPreset::Low,
                antialiasing: aa,
                screen_space_reflections: settings::ScreenSpaceReflections::Off,
                ..Default::default()
            };
            let mut view =
                crate::View::new(&renderer, &device, &queue, format, SIZE, 1., &settings).unwrap();
            submit(&mut scene, 0);
            let mut frame = crate::ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: crate::ViewOutput::Texture(&output),
                timing: None,
            };
            for _ in 0..8 {
                let jobs = renderer.compile(
                    &device,
                    &queue,
                    &mut scene,
                    std::slice::from_mut(&mut frame),
                );
                assert_eq!(jobs.errors, []);
                if jobs.ready() {
                    break;
                }
                for job in jobs.jobs {
                    job.run();
                }
            }
            let planned = trace().len();
            let mut warm = 0;
            for tick in 0..8 {
                submit(&mut scene, tick);
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.render(
                    &device,
                    &queue,
                    &mut encoder,
                    &mut scene,
                    std::slice::from_mut(&mut frame),
                );
                queue.submit([encoder.finish()]);
                renderer.finish_frame(&mut scene);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                if tick == 3 {
                    warm = trace().len();
                }
            }
            let log = trace();
            let composite = view.targets.composite.texture();
            let pixels = test_support::read(&device, &queue, composite, 8);
            let width = composite.width() as usize;
            for x in [width / 4, 3 * width / 4] {
                let start = (composite.height() as usize / 2 * width + x) * 8;
                let [red, blue] = [0, 4].map(|i| test_support::half(&pixels[start + i..]));
                assert!(
                    red > 0. && blue > 0.,
                    "missing glow at {x}: {red}, {blue}, wet={wet} {aa:?}"
                );
            }
            for name in [
                "CreateShaderModule",
                "CreateRenderPipeline",
                "CreateComputePipeline",
            ] {
                assert_eq!(
                    count(&log[planned..], name),
                    0,
                    "unplanned {name}, {sampled} wet={wet} {aa:?}"
                );
            }
            for name in [
                "CreateBindGroup",
                "CreateBuffer",
                "CreateTexture",
                "CreateTextureView",
            ] {
                assert_eq!(
                    count(&log[warm..], name),
                    0,
                    "warm {name}, {sampled} wet={wet} {aa:?}"
                );
            }
        }
    }
    drop((scene, renderer, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}

// A rebase may upload the anchors, never the individual transforms. After
// removal the device must release the rows, commands and their bind groups.
#[test]
fn scatter_uploads_only_metadata_on_rebase_and_releases_view_buffers() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("sgl-scatter-trace-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let Some((instance, device, queue)) = traced_device(&directory) else {
        return;
    };
    let path = directory.join("trace.ron");
    let settings = Settings {
        occlusion_culling: true,
        atmosphere: false,
        ..Default::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output =
        crate::view::targets::target(&device, "scatter", SIZE, crate::shading::gbuffer::COLOR);
    let mut scene = Scene::new(&device, &queue);
    let first = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    let model = first.model;
    let mut frame = |scene: &mut Scene, pos: f32, mask: u32| {
        let mut input = steady_input();
        input.visibility_mask = mask;
        input.camera.eye.x = pos;
        input.camera.view =
            glam::camera::rh::view::look_at_mat4(input.camera.eye, Vec3::ZERO, Vec3::Y);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        [hub.buffers.num_allocated, hub.bind_groups.num_allocated]
    };
    let mut b =
        crate::ScatterBatch::new(model, &[crate::ScatterInstance::new(Mat4::IDENTITY); 257])
            .unwrap();
    b.casts_shadows = true;
    b.distance_fade = Some(1.0..9.0);
    let before = crate::counters::snapshot();
    let id = scene.add_scatter(&device, &queue, b).unwrap();
    let install = crate::counters::snapshot().since(&before).uploaded_bytes();
    for i in 0..4 {
        frame(&mut scene, 0.1 * i as f32, 1);
    }
    let before = crate::counters::snapshot();
    let warm = std::fs::metadata(&path).unwrap().len() as usize;
    let held = frame(&mut scene, 0.4, 1);
    let motion = crate::counters::snapshot().since(&before);
    let trace = std::fs::read_to_string(&path).unwrap();
    let commands = &trace[warm..];
    assert!(count(commands, "RunComputePass") > 0 && count(commands, "RunRenderPass") > 0);
    for event in [
        "CreateBindGroup",
        "CreateBuffer",
        "CreateTexture",
        "CreateTextureView",
    ] {
        assert_eq!(
            count(commands, event),
            0,
            "moving the scatter camera recorded {event}"
        );
    }
    assert!(
        motion
            .uploads
            .iter()
            .all(|u| !u.file.ends_with("scene/scatter.rs"))
    );
    let before = crate::counters::snapshot();
    scene.move_origin(&device, &queue, Vec3::X).unwrap();
    let shifted = crate::counters::snapshot().since(&before).uploaded_bytes();
    assert!(
        shifted > 0 && shifted < install / 8,
        "{shifted} of {install}"
    );
    assert_eq!(frame(&mut scene, -0.6, 1), held);
    let other = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    for (asset, mask) in [(&first, 1), (&other, 2)] {
        let id = asset.materials[0];
        let mut material = scene.material(id).unwrap();
        material.visibility_group = mask;
        scene.set_material(&queue, id, material).unwrap();
    }
    let mut batch =
        crate::ScatterBatch::new(other.model, &[crate::ScatterInstance::new(Mat4::IDENTITY)])
            .unwrap();
    batch.casts_shadows = true;
    let second = scene.add_scatter(&device, &queue, batch).unwrap();
    for mask in [1, 2, 1, 2] {
        frame(&mut scene, -0.6, mask);
    }
    let warm = std::fs::metadata(&path).unwrap().len() as usize;
    for mask in [1, 2, 1, 2] {
        frame(&mut scene, -0.6, mask);
    }
    let trace = std::fs::read_to_string(&path).unwrap();
    for event in [
        "CreateBuffer",
        "CreateBindGroup",
        "CreateTexture",
        "CreateTextureView",
    ] {
        assert_eq!(
            count(&trace[warm..], event),
            0,
            "alternating masks recorded {event}"
        );
    }
    scene.remove_scatter(second).unwrap();
    scene.remove_scatter(id).unwrap();
    frame(&mut scene, -0.6, 1);
    let after = frame(&mut scene, -0.6, 1);
    assert!(
        after[0] < held[0] && after[1] < held[1],
        "{held:?} -> {after:?}"
    );
    drop((output, renderer, scene, queue, device, instance));
    let _ = std::fs::remove_dir_all(directory);
}
