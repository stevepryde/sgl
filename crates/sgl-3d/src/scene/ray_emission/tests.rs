use super::*;
use crate::{InstanceState, deformation::Influence, test_support};

#[test]
fn portable_rays_skip_deforming_emitters() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    for mesh in &mut asset.meshes {
        mesh.deformation.influences = vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.]
            };
            mesh.vertices.len()
        ];
    }
    let ids = scene.add_asset(&device, &queue, asset).unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(ids.model),
            crate::Mobility::MovingStructure,
        )
        .unwrap();
    let (field, _) = test_support::emission_field(&device, [17, 9], &mut scene);
    scene
        .set_ray_emission(&queue, ids.materials[0], Some(field))
        .unwrap();
    scene.begin_frame(&device, &queue);
    scene.update_rays(&queue, u32::MAX, false);
    let live = scene.diagnostic_resources().ray_source_live;
    let before = scene.gi_edits.revision();
    for _ in 0..2 {
        scene.shader_resource_written(field).unwrap();
        assert!(!scene.prepare_emission(&device, &queue, false, WorldSpaceReflections::All));
        assert_eq!(scene.diagnostic_resources().ray_source_live, live);
        assert_eq!(scene.gi_edits.revision(), before);
    }
    // Voxel GI voxelizes deforming MovingStructure emitters directly, while
    // portable reflections still leave their reflection consumers inactive.
    scene.shader_resource_written(field).unwrap();
    assert!(scene.prepare_emission(&device, &queue, true, WorldSpaceReflections::All));
    assert!(!scene.ray_emission.reflects(WorldSpaceReflections::All));
    assert!(!scene.ray_emission.reflects(WorldSpaceReflections::Moving));
}

// Read the actual packed pyramid before lighting. A single unbounded HDR
// component would otherwise turn every parent of its texel into infinity.
#[test]
fn procedural_ray_emission_saturates_before_half_filtering() {
    use crate::{
        stages::{mip_chains::MipChains, ray_producers::RayProducers},
        view::compile::Compiler,
    };
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let shader = scene
        .add_ray_emission_shader(
            "struct RayEmissionParams { samples:vec4f }
fn ray_emission(uv:vec2f,c:RayEmissionContext,p:RayEmissionParams)->vec3f {
 return select(p.samples.xyz,p.samples.wwz,uv.x>0.5);
}",
            [2, 1],
        )
        .unwrap();
    scene
        .set_procedural_ray_emission(&queue, ids.materials[0], Some(shader))
        .unwrap();
    scene
        .set_ray_emission_parameters(
            &queue,
            shader,
            bytemuck::bytes_of(&[f32::INFINITY, -2., f32::NAN, 70000.]),
        )
        .unwrap();
    let attempt = scene.begin_frame(&device, &queue);
    scene.prepare_emission(&device, &queue, true, WorldSpaceReflections::Off);
    let mut encoder = device.create_command_encoder(&Default::default());
    let compiler = Compiler::new(&device);
    RayProducers::default().encode(
        &compiler,
        (&device, &queue, &mut encoder),
        &mut scene,
        0.,
        None,
    );
    MipChains::default().refresh_emission(&compiler, &device, &mut encoder, &mut scene, None);
    queue.submit([encoder.finish()]);
    let first = scene.emission_updates().next().unwrap().3.first as usize;
    scene.finish_frame(attempt);
    let words = test_support::read_words(&device, &queue, scene.rays.source());
    let texel = |i: usize| {
        let at = first + 2 * i;
        let rg = words[at].to_le_bytes();
        [
            test_support::half(&rg),
            test_support::half(&rg[2..]),
            test_support::half(&words[at + 1].to_le_bytes()),
        ]
    };
    assert_eq!(texel(0), [0.; 3]);
    assert_eq!(texel(1), [65504., 65504., 0.]);
    assert_eq!(texel(2), [32752., 32752., 0.]);
}

// A dropped handle alone does not prove that a cached group released the
// resource. Observe backend allocations after the submitted work retires.
#[test]
fn managed_ray_emission_releases_targets_and_restores_parameters() {
    use crate::{
        stages::{mip_chains::MipChains, ray_producers::RayProducers},
        view::compile::Compiler,
    };
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let m = ids.materials[0];
    let compiler = Compiler::new(&device);
    let mut producers = RayProducers::default();
    let mut mips = MipChains::default();
    let live = || {
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let h = device.get_internal_counters().hal;
        [
            h.textures.read(),
            h.texture_views.read(),
            h.buffers.read(),
            h.bind_groups.read(),
        ]
    };
    let mut frame = |scene: &mut Scene, gi| {
        let attempt = scene.begin_frame(&device, &queue);
        let refresh = scene.prepare_emission(&device, &queue, gi, WorldSpaceReflections::Off);
        let mut encoder = device.create_command_encoder(&Default::default());
        producers.encode(&compiler, (&device, &queue, &mut encoder), scene, 0., None);
        if refresh {
            mips.refresh_emission(&compiler, &device, &mut encoder, scene, None);
        }
        queue.submit([encoder.finish()]);
        scene.finish_frame(attempt);
        refresh
    };
    frame(&mut scene, false);
    let idle = live();
    let base = scene.diagnostic_resources().ray_source_live;
    let bake = scene
        .add_ray_emission_shader(
            "struct RayEmissionParams { gain:vec4f }
         fn ray_emission(uv:vec2f,c:RayEmissionContext,p:RayEmissionParams)->vec3f {
            return p.gain.xyz * 2.;
         }",
            [2, 1],
        )
        .unwrap();
    let bytes = bytemuck::bytes_of(&[3_f32, 0., 0., 0.]);
    scene
        .set_ray_emission_parameters(&queue, bake, bytes)
        .unwrap();
    scene
        .set_procedural_ray_emission(&queue, m, Some(bake))
        .unwrap();
    assert_eq!(live(), idle);
    let check_light = |scene: &Scene| {
        let first = scene.ray_emission.images[0].chain.as_ref().unwrap().first as usize;
        let words = test_support::read_words(&device, &queue, scene.rays.source());
        assert_eq!(test_support::half(&words[first].to_le_bytes()), 6.);
    };
    assert!(frame(&mut scene, true));
    let active = live();
    assert!(
        active.iter().zip(idle).all(|(&a, b)| a > b),
        "{idle:?} -> {active:?}"
    );
    check_light(&scene);
    let revision = scene.gi_edits.revision();
    scene
        .set_ray_emission_parameters(&queue, bake, bytes)
        .unwrap();
    assert!(!frame(&mut scene, true));
    assert_eq!(scene.gi_edits.revision(), revision);
    assert!(!frame(&mut scene, false));
    assert_eq!(live(), idle);
    assert_eq!(scene.diagnostic_resources().ray_source_live, base);
    assert!(frame(&mut scene, true));
    assert_eq!(live(), active);
    check_light(&scene);
    scene.set_procedural_ray_emission(&queue, m, None).unwrap();
    assert!(!frame(&mut scene, true));
    assert_eq!(live(), idle);
    assert_eq!(scene.diagnostic_resources().ray_source_live, base);
    scene
        .set_procedural_ray_emission(&queue, m, Some(bake))
        .unwrap();
    assert!(frame(&mut scene, true));
    assert_eq!(live(), active);
    check_light(&scene);
}
