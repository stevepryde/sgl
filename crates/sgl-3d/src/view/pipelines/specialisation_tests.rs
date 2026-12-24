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
