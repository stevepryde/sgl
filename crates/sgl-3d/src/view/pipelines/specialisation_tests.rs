//! Which specialisations' pipelines the cache keeps as the scene's lit
//! constants change, and which it keeps as a feature stops.
use super::{Alpha, Cull, GeometryPass, GeometryPipelines, LayerConstants, Variant};
use crate::Scene;
use glam::Vec3;

fn pipelines(device: &wgpu::Device) -> GeometryPipelines {
    let tier = crate::shading::bind::BindingTier::of(&device.limits());
    GeometryPipelines::new(
        device,
        &crate::view::compile::Compiler::new(device),
        &crate::shading::bind::lit(device, tier),
        [
            &crate::shading::bind::shadow(device),
            &crate::shading::bind::scene(device),
            &crate::shading::bind::blended(device, tier),
            &crate::shading::bind::shadow_mask(device),
            &crate::shading::bind::contact_shadow(device),
            &crate::shading::bind::caster_positions(device),
        ],
    )
}

fn rectangle() -> crate::Light {
    crate::Light {
        position: Vec3::new(0., 4., 0.),
        shape: crate::LightShape::Rect {
            direction: Vec3::NEG_Y,
            width_axis: Vec3::X,
            width: 2.,
            height: 1.,
        },
        intensity: 10.,
        range: 10.,
        ..Default::default()
    }
}

// The GPU handles expose recompilation on a return to A. Cache occupancy
// catches speculative creation before demand and failure to evict A at C.
#[test]
fn pipelines_of_the_current_and_previous_specialisation_stay() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut pipelines = pipelines(&device);
    let request = |pipelines: &mut GeometryPipelines, scene: &Scene| {
        pipelines.with_pipeline(
            scene,
            GeometryPass::Forward,
            Variant {
                source: Default::default(),
                uv1: 0,
                transformed: 0,
                occlusion_specular: false,
                toon: false,
                modifiers: Default::default(),
                cull: Cull::Back,
                alpha: Alpha::Opaque,
                deformed: false,
                shader_sampled: 0,
            },
            None,
            Clone::clone,
        )
    };

    pipelines.specialise(LayerConstants::ALL, &scene);
    assert!(pipelines.cache.is_empty(), "no geometry requested");
    let a = request(&mut pipelines, &scene);
    let light = scene.add_light(&device, &queue, rectangle()).unwrap();
    pipelines.specialise(LayerConstants::ALL, &scene);
    assert_eq!(pipelines.cache.len(), 1, "B has no draws yet");
    let b = request(&mut pipelines, &scene);
    assert_ne!(a, b, "rectangle lights require different lit shading");

    scene.remove_light(light).unwrap();
    pipelines.specialise(LayerConstants::ALL, &scene);
    assert_eq!(
        request(&mut pipelines, &scene),
        a,
        "return to A reuses its pipeline"
    );
    scene.add_light(&device, &queue, rectangle()).unwrap();
    pipelines.specialise(LayerConstants::ALL, &scene);
    assert_eq!(request(&mut pipelines, &scene), b);

    scene
        .add_materials(
            &device,
            &queue,
            &[crate::asset::Material {
                iridescence: 1.,
                ..Default::default()
            }],
            &[],
        )
        .unwrap();
    pipelines.specialise(LayerConstants::ALL, &scene);
    assert_eq!(pipelines.cache.len(), 1, "C evicts A before its first draw");
    assert!(
        pipelines
            .cache
            .values()
            .any(|pipeline| pipeline.ready() == b.as_ref()),
        "B stays"
    );
    let c = request(&mut pipelines, &scene);
    assert_ne!(c, b, "films require different lit shading");
}

// A pass whose programs sample none of an occlusion map of its own and the
// specular maps keys none of their variants, so materials that differ only
// in them share that pass's pipelines. Plausible defects: the key keeping
// `Variant::occlusion_specular`, or those maps' second UV set, transform or
// shader-sampled state, for the receivers, the temporal composition mask,
// the anisotropy target or a volume layer. The oracle is that sharing: for
// each such pass the key of a material whose own occlusion map takes all
// three equals that of the same material without the map; and the G-buffer
// pass, which records the occlusion, keys it.
#[test]
fn passes_that_sample_none_of_these_maps_key_none_of_them() {
    use super::{LitConstants, PipelineKey};
    use crate::shading::bind::group2;
    let slot = 1 << group2::map_slot(group2::OCCLUSION_MAP);
    let plain = Variant {
        source: Default::default(),
        cull: Cull::Back,
        alpha: Alpha::Opaque,
        deformed: false,
        shader_sampled: 0,
        uv1: 0,
        transformed: 0,
        occlusion_specular: false,
        toon: false,
        modifiers: Default::default(),
    };
    let mapped = Variant {
        shader_sampled: slot,
        uv1: slot,
        transformed: slot,
        occlusion_specular: true,
        ..plain
    };
    let key = |pass, variant| {
        PipelineKey::new(
            pass,
            variant,
            None,
            (LayerConstants::ALL, LitConstants::default()),
            false,
            true,
        )
    };
    for pass in [
        GeometryPass::Receivers,
        GeometryPass::TemporalComposition { footprint: false },
        GeometryPass::GBufferAnisotropy,
        GeometryPass::VolumeEntry,
    ] {
        assert_eq!(key(pass, mapped), key(pass, plain), "{pass:?}");
    }
    let gbuffer = GeometryPass::GBuffer {
        coated: false,
        anisotropy: false,
    };
    assert_ne!(key(gbuffer, mapped), key(gbuffer, plain));
}

// Directional shadow passes canonicalize face culling to `Cull::None` so
// single-sided shells block sunlight from either side and share one pipeline
// across cull variants, while local shadows and camera passes keep their
// variant's culling.
#[test]
fn directional_shadow_passes_canonicalize_cull_none_while_local_and_camera_keep_cull() {
    use super::{LitConstants, PipelineKey};
    let make = |pass, cull| {
        PipelineKey::new(
            pass,
            Variant {
                source: Default::default(),
                cull,
                alpha: Alpha::Opaque,
                deformed: false,
                shader_sampled: 0,
                uv1: 0,
                transformed: 0,
                occlusion_specular: false,
                toon: false,
                modifiers: Default::default(),
            },
            None,
            (LayerConstants::ALL, LitConstants::default()),
            false,
            true,
        )
    };
    for pass in [
        GeometryPass::DirectionalShadow,
        GeometryPass::PairedShadow,
        GeometryPass::CaptureShadow,
    ] {
        let none = make(pass, Cull::None);
        for cull in [Cull::None, Cull::Back, Cull::Front] {
            let key = make(pass, cull);
            assert_eq!(
                key, none,
                "{pass:?} {cull:?} must canonicalize to Cull::None"
            );
            assert_eq!(key.cull(), Cull::None, "{pass:?} {cull:?}");
        }
    }
    for pass in [
        GeometryPass::LocalShadow,
        GeometryPass::Forward,
        GeometryPass::GBuffer {
            coated: false,
            anisotropy: false,
        },
    ] {
        assert_eq!(make(pass, Cull::Back).cull(), Cull::Back, "{pass:?}");
        assert_eq!(make(pass, Cull::Front).cull(), Cull::Front, "{pass:?}");
        assert_ne!(
            make(pass, Cull::Back),
            make(pass, Cull::Front),
            "{pass:?} must distinguish cull modes"
        );
    }
}

#[test]
fn motion_vertices_disabled_only_for_passes_that_write_no_motion() {
    use super::{CameraShadows, LitConstants, PipelineKey};
    use crate::shading::gbuffer::GBufferTargets;
    let motion_of = |pass, alpha| {
        let key = PipelineKey::new(
            pass,
            Variant {
                source: Default::default(),
                cull: Cull::Back,
                alpha,
                deformed: false,
                shader_sampled: 0,
                uv1: 0,
                transformed: 0,
                occlusion_specular: false,
                toon: false,
                modifiers: Default::default(),
            },
            None,
            (LayerConstants::ALL, LitConstants::default()),
            false,
            true,
        );
        key.constants()
            .into_iter()
            .find(|&(name, _)| name == "motion_vertices")
            .map(|(_, value)| value)
    };
    for pass in [
        GeometryPass::Forward,
        GeometryPass::Lighting {
            shadows: CameraShadows::Maps,
            deferred_gi: false,
            source_id: false,
        },
        GeometryPass::GBufferAnisotropy,
        GeometryPass::OutlineAnisotropy,
        GeometryPass::Blended {
            temporal_masks: false,
            planar: false,
            water: false,
        },
        GeometryPass::TemporalComposition { footprint: false },
        GeometryPass::PlanarCoverage,
        GeometryPass::VolumeEntry,
    ] {
        assert_eq!(
            motion_of(pass, Alpha::Opaque),
            Some(0.),
            "{pass:?} must disable motion_vertices"
        );
    }
    assert_eq!(motion_of(GeometryPass::Depth, Alpha::Mask), Some(0.));
    assert_eq!(motion_of(GeometryPass::Depth, Alpha::Opaque), None);
    // Passes that reset `LitConstants` (`Depth`, `Outline*`, `Volume*`) must
    // omit `clearcoat_enabled` so it stays at its WGSL default `true` and
    // custom shaders deriving coverage from clearcoat maps match casters.
    let clearcoat_of = |pass, alpha| {
        PipelineKey::new(
            pass,
            Variant {
                source: Default::default(),
                cull: Cull::Back,
                alpha,
                deformed: false,
                shader_sampled: 0,
                uv1: 0,
                transformed: 0,
                occlusion_specular: false,
                toon: false,
                modifiers: Default::default(),
            },
            None,
            (LayerConstants::ALL, LitConstants::default()),
            false,
            true,
        )
        .constants()
        .into_iter()
        .find(|&(name, _)| name == "clearcoat_enabled")
        .map(|(_, value)| value)
    };
    for (pass, alpha) in [
        (GeometryPass::Depth, Alpha::Mask),
        (GeometryPass::Depth, Alpha::Blend),
        (GeometryPass::OutlineFused(GBufferTargets::ALL), Alpha::Mask),
        (
            GeometryPass::OutlineStable {
                coated: false,
                anisotropy: false,
            },
            Alpha::Mask,
        ),
        (GeometryPass::OutlineAnisotropy, Alpha::Mask),
        (GeometryPass::OutlineColor { source_id: false }, Alpha::Mask),
        (GeometryPass::VolumeEntry, Alpha::Blend),
    ] {
        assert_eq!(
            clearcoat_of(pass, alpha),
            None,
            "{pass:?} ({alpha:?}) must preserve clearcoat_enabled WGSL default"
        );
    }
    assert_eq!(
        clearcoat_of(
            GeometryPass::Fused {
                shadows: CameraShadows::Maps,
                deferred_gi: false,
                targets: GBufferTargets::ALL,
            },
            Alpha::Opaque
        ),
        Some(0.)
    );
    for pass in [
        GeometryPass::GBuffer {
            coated: false,
            anisotropy: true,
        },
        GeometryPass::Fused {
            shadows: CameraShadows::Maps,
            deferred_gi: false,
            targets: GBufferTargets::ALL,
        },
        GeometryPass::Receivers,
        GeometryPass::WaterReceiver,
        GeometryPass::OutlineFused(GBufferTargets::ALL),
        GeometryPass::OutlineStable {
            coated: false,
            anisotropy: false,
        },
        GeometryPass::OutlineColor { source_id: false },
    ] {
        assert_eq!(
            motion_of(pass, Alpha::Opaque),
            Some(1.),
            "{pass:?} must keep motion_vertices enabled"
        );
    }
}

#[test]
fn lit_constants_track_local_lights_clearcoat_and_anisotropy() {
    use super::LitConstants;
    use crate::asset::Material;
    use crate::{Light, LightShape, ShaderSource};
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let constant = |lit: LitConstants, name: &str| {
        lit.constants()
            .into_iter()
            .find(|&(n, _)| n == name)
            .map(|(_, v)| v)
    };

    let empty = LitConstants::of(&scene);
    assert!(!empty.local_lights);
    assert!(!empty.clearcoat);
    assert!(!empty.anisotropy);
    assert_eq!(constant(empty, "local_lights_enabled"), Some(0.));
    assert_eq!(constant(empty, "clearcoat_enabled"), Some(0.));
    assert_eq!(constant(empty, "anisotropy_enabled"), Some(0.));

    // Point light toggles local_lights without enabling spot/rect flags.
    let point = scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0., 2., 0.),
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                intensity: 5.,
                range: 10.,
                ..Default::default()
            },
        )
        .unwrap();
    let with_point = LitConstants::of(&scene);
    assert!(with_point.local_lights);
    assert!(!with_point.spot_lights);
    assert!(!with_point.rect_lights);
    assert_eq!(constant(with_point, "local_lights_enabled"), Some(1.));
    scene.remove_light(point).unwrap();
    assert!(!LitConstants::of(&scene).local_lights);

    // Clearcoat material and `may_coat` custom shader both drive clearcoat.
    let ids = scene
        .add_materials(
            &device,
            &queue,
            &[Material {
                clearcoat: 0.7,
                ..Default::default()
            }],
            &[],
        )
        .unwrap();
    let mat = ids[0];
    let with_coat = LitConstants::of(&scene);
    assert!(with_coat.clearcoat);
    assert_eq!(constant(with_coat, "clearcoat_enabled"), Some(1.));

    let plain = scene.material(mat).unwrap();
    let plain = crate::SurfaceMaterial {
        clearcoat: 0.,
        ..plain
    };
    scene.set_material(&queue, mat, plain).unwrap();
    assert!(!LitConstants::of(&scene).clearcoat);

    let coat_shader = scene
        .add_shader(ShaderSource {
            wgsl: r#"
struct ShaderParams { coat: f32 }
fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex {
    return v;
}
fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface {
    var out = s;
    out.clearcoat = 0.9;
    out.coat_roughness = 0.08;
    return out;
}
"#
            .into(),
            label: "coat test".into(),
        })
        .unwrap();
    let mut shaded = plain;
    shaded.shader = Some(crate::MaterialShader {
        shader: coat_shader,
        displacement_bound: 0.,
    });
    scene.set_material(&queue, mat, shaded).unwrap();
    assert!(
        LitConstants::of(&scene).clearcoat,
        "may_coat custom shader must enable clearcoat_enabled"
    );
    scene.set_material(&queue, mat, plain).unwrap();
    assert!(!LitConstants::of(&scene).clearcoat);

    // Anisotropy strength and non-unit environment_scale both drive anisotropy.
    scene
        .set_material(
            &queue,
            mat,
            crate::SurfaceMaterial {
                anisotropy_strength: 0.6,
                ..plain
            },
        )
        .unwrap();
    let with_aniso = LitConstants::of(&scene);
    assert!(with_aniso.anisotropy);
    assert_eq!(constant(with_aniso, "anisotropy_enabled"), Some(1.));
    scene.set_material(&queue, mat, plain).unwrap();
    assert!(!LitConstants::of(&scene).anisotropy);

    scene
        .set_material(
            &queue,
            mat,
            crate::SurfaceMaterial {
                environment_scale: 0.5,
                ..plain
            },
        )
        .unwrap();
    assert!(LitConstants::of(&scene).anisotropy);
    scene.set_material(&queue, mat, plain).unwrap();
    assert!(!LitConstants::of(&scene).anisotropy);
}

// Plausible defects: gating `local_lights_enabled`, `clearcoat_enabled`, or
// `anisotropy_enabled` drops uncoated NORMAL.ba geometry normals, changes
// sun-only raster/reflection/GI shading, breaks `may_coat` custom shaders,
// breaks anisotropic materials, or breaks local-light shading in raster,
// world-space reflections, or dynamic GI.
#[test]
fn lit_constants_specialisations_preserve_shading_and_normals() {
    use super::LitConstants;
    use crate::asset::{Asset, CpuMesh, Image, Material, MaterialTexture, Vertex};
    use crate::settings::{
        AmbientOcclusionQuality, Antialiasing, DynamicGiQuality, ReflectionMethod, Settings,
        WorldSpaceReflections,
    };
    use crate::{
        Camera, DirectionalLight, DynamicGiVolume, FrameEnvironment, FrameInput, InstanceState,
        Light, LightShape, MaterialShader, Mobility, ShaderSource, TestRenderer, perspective,
        test_support,
    };
    use glam::Mat4;

    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const SIZE: [u32; 2] = [32, 32];
    let quad = |half: f32, material: Material, images: Vec<Image>| -> Asset {
        let mut asset = test_support::cube();
        asset.meshes = vec![CpuMesh {
            vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
                .map(|(x, y)| Vertex {
                    uv1: [0.; 2],
                    tangent: [1., 0., 0., 1.],
                    position: [x * half, y * half, 0.],
                    normal: [0., 0., 1.],
                    uv: [(x + 1.) * 0.5, (1. - y) * 0.5],
                    color: [1.; 4],
                })
                .to_vec(),
            indices: vec![0, 1, 2, 0, 2, 3],
            material: 0,
            deformation: Default::default(),
        }];
        asset.materials = vec![material];
        asset.images = images;
        asset
    };
    // A tilted tangent-space normal map so mapped NORMAL.rg differs from
    // geometry NORMAL.ba on uncoated surfaces.
    let tilted_normal = Image::Rgba8(image::RgbaImage::from_pixel(
        2,
        2,
        image::Rgba([200, 128, 220, 255]),
    ));
    let mut scene = Scene::new(&device, &queue);
    let wall = scene
        .add_asset(
            &device,
            &queue,
            quad(
                2.,
                Material {
                    base: [0.95, 0.25, 0.15, 1.],
                    roughness: 0.35,
                    normal_texture: Some(MaterialTexture::new(0)),
                    ..Default::default()
                },
                vec![tilted_normal],
            ),
        )
        .unwrap();
    let wall_mat = wall.materials[0];
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: wall.model,
                pose: Mat4::from_translation(Vec3::new(0., 0., -2.)),
                visible: true,
                capture_visible: true,
            },
            Mobility::Static,
        )
        .unwrap();
    // A smooth floor below to exercise world-space reflections and dynamic GI.
    let floor = scene
        .add_asset(
            &device,
            &queue,
            quad(
                4.,
                Material {
                    base: [0.9, 0.9, 0.9, 1.],
                    metallic: 1.,
                    roughness: 0.08,
                    ..Default::default()
                },
                Vec::new(),
            ),
        )
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: floor.model,
                pose: Mat4::from_translation(Vec3::new(0., -1., -2.))
                    * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                visible: true,
                capture_visible: true,
            },
            Mobility::Static,
        )
        .unwrap();
    // Behind-camera emissive green quad facing -Z so dynamic GI probe rays hit
    // and shade it through `surface_ray.wgsl` and bounce green indirect light
    // onto the red wall (unseen by primary raster or SSR).
    let bounce = scene
        .add_asset(
            &device,
            &queue,
            quad(
                6.,
                Material {
                    base: [0.1, 0.9, 0.1, 1.],
                    emissive: [0., 4., 0.],
                    roughness: 0.9,
                    ..Default::default()
                },
                Vec::new(),
            ),
        )
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: bounce.model,
                pose: Mat4::from_translation(Vec3::new(0., 0., 2.2))
                    * Mat4::from_rotation_y(std::f32::consts::PI),
                visible: true,
                capture_visible: true,
            },
            Mobility::Static,
        )
        .unwrap();
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume::covering(Vec3::new(0., 0., 0.), Vec3::splat(6.), 2.).unwrap()],
        )
        .unwrap();
    let env = scene
        .add_environment(
            &device,
            &queue,
            &test_support::environment([0, 0, 0, 255], &[0]),
        )
        .unwrap();
    let settings = Settings {
        ambient_occlusion: AmbientOcclusionQuality::Off,
        antialiasing: Antialiasing::Off,
        screen_space_reflections: crate::settings::ScreenSpaceReflections::Full,
        reflection_method: ReflectionMethod::Velvet,
        world_space_reflections: WorldSpaceReflections::All,
        dynamic_gi: DynamicGiQuality::Low,
        ..Settings::default()
    };
    let eye = Vec3::new(0., 0., 1.2);
    let mut input = FrameInput::new(Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0., -0.3, -2.), Vec3::Y),
        projection: perspective(1., 1., 0.1),
        eye,
    });
    input.camera_cut = true;
    input.environment = FrameEnvironment::Map(env);
    input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(0.2, -0.4, -1.).normalize(),
        color: [1.; 3],
        illuminance: 2.5,
        shadow: None,
        ..Default::default()
    });

    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("specialisation test output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output.create_view(&Default::default());

    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut render_once = |scene: &mut Scene, input: &FrameInput| {
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            input,
            &settings,
            &output_view,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        let normal = test_support::read_view(&device, &queue, &renderer.targets().normal, SIZE);
        let color = test_support::read_view(&device, &queue, &renderer.targets().color, SIZE);
        let composite =
            test_support::read_view(&device, &queue, &renderer.targets().composite, SIZE);
        let material = test_support::read_view(&device, &queue, &renderer.targets().material, SIZE);
        let anisotropy =
            test_support::read_view(&device, &queue, &renderer.targets().anisotropy, SIZE);
        (normal, color, composite, material, anisotropy)
    };

    // 1. Specialized sun-only scene (all three overrides false).
    let lit = LitConstants::of(&scene);
    assert!(!lit.local_lights && !lit.clearcoat && !lit.anisotropy);
    let (spec_normal, spec_color, spec_composite, _, _) = render_once(&mut scene, &input);

    // 2. Same visible scene, plus an out-of-range point light and unused
    // clearcoat/anisotropic materials so all three overrides are true.
    let far_light = scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0., 0., 500.),
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                intensity: 1.,
                range: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
    let dummy_mats = scene
        .add_materials(
            &device,
            &queue,
            &[Material {
                clearcoat: 0.8,
                anisotropy_strength: 0.5,
                ..Default::default()
            }],
            &[],
        )
        .unwrap();
    let lit_all = LitConstants::of(&scene);
    assert!(lit_all.local_lights && lit_all.clearcoat && lit_all.anisotropy);
    let (full_normal, full_color, full_composite, _, _) = render_once(&mut scene, &input);

    // Uncoated NORMAL (including NORMAL.ba geometry normal!), lit color, and
    // composite (including world-space reflections + dynamic GI) must match.
    for (i, (a, b)) in spec_normal.iter().zip(&full_normal).enumerate() {
        for c in 0..4 {
            assert!(
                (a[c] - b[c]).abs() < 1e-4,
                "normal mismatch at pixel {i} ch {c}: specialised={a:?} full={b:?}"
            );
        }
    }
    for (i, (a, b)) in spec_color.iter().zip(&full_color).enumerate() {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() < 1e-3,
                "color mismatch at pixel {i} ch {c}: specialised={a:?} full={b:?}"
            );
        }
    }
    for (i, (a, b)) in spec_composite.iter().zip(&full_composite).enumerate() {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() < 2e-3,
                "composite mismatch at pixel {i} ch {c}: specialised={a:?} full={b:?}"
            );
        }
    }
    // Verify NORMAL.rg (mapped) and NORMAL.ba (geometry) actually differ on the
    // normal-mapped wall so the check above has teeth.
    let center = (SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize;
    let cn = spec_normal[center];
    assert!(
        (cn[0] - cn[2]).abs() + (cn[1] - cn[3]).abs() > 0.05,
        "expected normal-mapped RG to differ from geometry BA: {cn:?}"
    );
    // With a black environment, the metallic floor's composite radiance comes
    // solely from reflection hits on the warm red wall, and the wall's
    // composite excess over direct `color` comes solely from dynamic GI rays.
    let floor_px = (SIZE[1] * 7 / 8 * SIZE[0] + SIZE[0] / 2) as usize;
    assert!(
        spec_composite[floor_px][0] > 0.02
            && spec_composite[floor_px][0] > spec_composite[floor_px][2] * 3.0,
        "expected metallic floor reflection to show warm red wall hit under black sky: {:?}",
        spec_composite[floor_px]
    );
    assert!(
        spec_composite[center][1] > spec_color[center][1] + 1e-3,
        "expected deferred dynamic GI rays to bounce green light onto wall under black sky: color={:?} composite={:?}",
        spec_color[center],
        spec_composite[center]
    );

    // Clean up dummy light and material before active feature checks.
    scene.remove_light(far_light).unwrap();
    let plain_dummy = crate::SurfaceMaterial::default();
    scene
        .set_material(&queue, dummy_mats[0], plain_dummy)
        .unwrap();
    assert!(!LitConstants::of(&scene).clearcoat);
    assert!(!LitConstants::of(&scene).anisotropy);

    // 3. Active `may_coat` custom shader on uncoated wall material.
    let coat_shader = scene
        .add_shader(ShaderSource {
            wgsl: r#"
struct ShaderParams { unused: f32 }
fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex {
    return v;
}
fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface {
    var out = s;
    out.clearcoat = 0.9;
    out.coat_roughness = 0.1;
    return out;
}
"#
            .into(),
            label: "coat shader".into(),
        })
        .unwrap();
    let base_wall = scene.material(wall_mat).unwrap();
    let mut coated_wall = base_wall;
    coated_wall.shader = Some(MaterialShader {
        shader: coat_shader,
        displacement_bound: 0.,
    });
    scene.set_material(&queue, wall_mat, coated_wall).unwrap();
    assert!(LitConstants::of(&scene).clearcoat);
    let (_, _, _, coat_mat, _) = render_once(&mut scene, &input);
    assert!(
        coat_mat[center][2] > 0.8,
        "may_coat shader must write clearcoat into G-buffer: {:?}",
        coat_mat[center]
    );

    // 4. Active anisotropic material with non-unit environment_scale.
    let aniso_wall = crate::SurfaceMaterial {
        anisotropy_strength: 0.75,
        environment_scale: 0.5,
        ..base_wall
    };
    scene.set_material(&queue, wall_mat, aniso_wall).unwrap();
    assert!(LitConstants::of(&scene).anisotropy);
    let (_, aniso_color, _, _, aniso_gb) = render_once(&mut scene, &input);
    assert!(
        (aniso_gb[center][2] - 0.75).abs() < 0.02 && (aniso_gb[center][3] - 0.5).abs() < 0.02,
        "anisotropy G-buffer mismatch: {:?}",
        aniso_gb[center]
    );
    assert!(
        aniso_color[center][..3].iter().all(|v| v.is_finite()),
        "anisotropic shading must be finite: {:?}",
        aniso_color[center]
    );
    scene.set_material(&queue, wall_mat, base_wall).unwrap();

    // 5. Active local light (sun off) illuminates wall across raster + WSR + GI.
    let mut local_input = input;
    local_input.directional_lights[0] = None;
    let (_, dark_color, _, _, _) = render_once(&mut scene, &local_input);
    let near_light = scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0., 0., -0.5),
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                intensity: 20.,
                range: 10.,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(LitConstants::of(&scene).local_lights);
    let (_, lit_color, lit_composite, _, _) = render_once(&mut scene, &local_input);
    assert!(
        lit_color[center][0] > dark_color[center][0] + 0.2,
        "local light must illuminate wall: lit={:?} dark={:?}",
        lit_color[center],
        dark_color[center]
    );
    assert!(
        lit_composite[center][..3].iter().all(|v| v.is_finite()),
        "local-light composite must be finite: {:?}",
        lit_composite[center]
    );
    scene.remove_light(near_light).unwrap();
    assert!(!LitConstants::of(&scene).local_lights);
}
