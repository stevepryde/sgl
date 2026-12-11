//! What a ray-traced shadow ray may stop at beside the boxes of the other
//! tests: a material that casts no directional shadow, the receiver's own
//! mesh where the camera would draw a coarser level of it, and a box behind
//! a light with a size (#951). Each observes the trace's own hits, before
//! any filter.
use super::*;

/// The floor texels of `texels` that `visible` decides, with its decision,
/// asserting the trace's hit of `slot` at each is that decision; `label`
/// names the light.
fn assert_hits(
    observed: &Observed,
    slot: usize,
    texels: &[([u32; 2], DVec3)],
    visible: impl Fn(DVec3) -> Option<bool>,
    label: &str,
) -> Vec<(DVec3, bool)> {
    texels
        .iter()
        .filter_map(|&(pixel, position)| {
            let visible = visible(position)?;
            assert_eq!(
                observed.hit(slot, pixel),
                visible,
                "{label}: the ray from {pixel:?} ({position:?})"
            );
            Some((position, visible))
        })
        .collect()
}

// A box of a material that casts no directional shadow
// (`asset::Material::casts_directional_shadow` off) beside a box that
// casts, over a floor under the sun and a point light. Plausible defects:
// the sun's rays stopping at a material its cascades draw none of, so a
// decorative mesh shadows under ray-traced shadows and not under the maps
// (#951); a local light's rays passing it, which the local atlas draws; the
// bit read for another material, so the casting box stops no sun ray. The
// oracle is the boxes' geometry in f64 (the slab test) and the flag's
// meaning: the sun sees the floor past the box that does not cast, and
// not past the one that does; the point light sees it past neither.
#[test]
fn a_material_that_casts_no_directional_shadow_stops_local_lights_rays_alone() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let half = Vec3::new(0.8, 0.2, 0.8);
    let uncast = Block::new(Vec3::new(-2., 2., 0.), half, Mobility::Static);
    let cast = Block::new(Vec3::new(2., 2., 0.), half, Mobility::Static);
    let point = Light {
        position: Vec3::new(0., 6., 1.5),
        shape: LightShape::Point { radius: 0. },
        intensity: 50.,
        range: 14.,
        casts_shadow: true,
        ..Light::default()
    };
    let (mut scene, ids) = scene(gpu, 8., &[cast], &[point]);
    let mut asset = test_support::cube();
    asset.materials[0].casts_directional_shadow = false;
    let model = scene.add_asset(&device, &queue, asset).unwrap().model;
    let state = InstanceState {
        pose: Mat4::from_scale_rotation_translation(
            uncast.half * 2.,
            Quat::IDENTITY,
            uncast.centre,
        ),
        ..InstanceState::new(model)
    };
    scene
        .add_instance(&device, &queue, state, Mobility::Static)
        .unwrap();
    let sun = DirectionalLight {
        direction: Vec3::new(0.2, -1., 0.15),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let size = [256, 192];
    let camera = camera(Vec3::new(0., 10., 8.), Vec3::new(0., 0., -0.5), size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, Some(sun));
    input.camera_cut = true;
    let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
    let texels = floor_texels(&observed, &camera);
    let to_sun = -sun.direction.as_dvec3().normalize();
    let far = (0.01, f64::from(f32::MAX));
    // Each texel the sun's segment decides against both boxes apart: what
    // stands in it is the casting box alone.
    let behind = |block: Block, position| occluded(&[block], position, to_sun, far);
    let sunlit = assert_hits(
        &observed,
        observed.slot(SHADOW_MASK_DIRECTIONAL),
        &texels,
        |position| {
            behind(uncast, position)?;
            behind(cast, position).map(|occluded| !occluded)
        },
        "the sun",
    );
    let under = |block: Block| {
        sunlit
            .iter()
            .filter(|&&(position, _)| behind(block, position) == Some(true))
            .count()
    };
    assert!(
        under(uncast) > 50 && under(cast) > 50,
        "{} floor texels behind the box that casts no directional shadow and {} behind the one that does",
        under(uncast),
        under(cast)
    );
    // The point light's rays stop at both.
    let blocks = [uncast, cast];
    let lamp_lit = assert_hits(
        &observed,
        observed.slot(ids[0].index() as u32),
        &texels,
        |position| local_visibility(&point, position, &blocks).map(|visible| visible == Some(true)),
        "the point light",
    );
    let to_lamp = |position: DVec3| {
        let to = point.position.as_dvec3() - position;
        (to.normalize(), (0.01, to.length()))
    };
    let shadowed = lamp_lit
        .iter()
        .filter(|&&(position, visible)| {
            let (direction, interval) = to_lamp(position);
            !visible && occluded(&[uncast], position, direction, interval) == Some(true)
        })
        .count();
    assert!(
        shadowed > 50,
        "{shadowed} floor texels in the point light's shadow of the box that casts no directional shadow"
    );
}

/// A sphere of radius 1 about the origin, `latitude` bands by `longitude`
/// segments of a single-sided material, wound to face out: a convex body,
/// each of its quads planar (an isosceles trapezoid).
fn sphere(latitude: u32, longitude: u32) -> Asset {
    let mut vertices = Vec::new();
    for y in 0..=latitude {
        let phi = std::f32::consts::PI * y as f32 / latitude as f32;
        for x in 0..=longitude {
            let theta = std::f32::consts::TAU * x as f32 / longitude as f32;
            let p = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            vertices.push(Vertex {
                uv1: [0.; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: p.to_array(),
                normal: p.to_array(),
                uv: [0.; 2],
                color: [1.; 4],
            });
        }
    }
    let mut indices = Vec::new();
    for y in 0..latitude {
        for x in 0..longitude {
            let a = y * (longitude + 1) + x;
            let b = a + longitude + 1;
            if y > 0 {
                indices.extend([a, a + 1, b]);
            }
            if y + 1 < latitude {
                indices.extend([a + 1, b + 1, b]);
            }
        }
    }
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices,
        indices,
        material: 0,
        deformation: Default::default(),
    }];
    asset
}

// A sphere of radius 10 m with a coarser level, 130 m from the camera,
// where that level's error is under half a pixel and the camera draws it
// while nothing traces from its surfaces, lit by a hard sun behind the
// camera. Plausible defect (#951): with ray-traced shadows the camera
// still draws the coarser level, whose faces lie up to 0.1 m inside the
// base level the rays trace, so a shadow ray toward the sun starts inside
// the base sphere, meets its face from behind and the sphere shadows its
// own lit side. Oracles: the triangles the camera submits are the base
// level's while ray-traced shadows are in effect and the coarser level's
// otherwise (the setting off, or on without hardware ray tracing, where
// the maps shadow); the drawn depth, in f64, lies inside the sphere by
// more than the rays' start clearance (TMin, 0.01 m) only where the
// coarser level is drawn; and a convex body does not shadow itself, so
// every tracing texel on the sphere whose face faces the sun holds the sun
// unoccluded. A face faces the sun where the sphere's normal at it is
// within acos 0.3 of the sun's direction: a base face tilts from that
// normal by at most half its own span, pi/32.
#[test]
fn a_far_mesh_with_levels_of_detail_does_not_shadow_itself() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    const RADIUS: f32 = 10.;
    let centre = Vec3::new(0., 0., -130.);
    let mut scene = Scene::new(&device, &queue);
    let base_asset = sphere(32, 64);
    let base_triangles = base_asset.meshes[0].indices.len() as u64 / 3;
    let coarse_asset = sphere(16, 32);
    let coarse_triangles = coarse_asset.meshes[0].indices.len() as u64 / 3;
    let base = scene.add_asset(&device, &queue, base_asset).unwrap().model;
    let coarse = scene
        .add_asset(&device, &queue, coarse_asset)
        .unwrap()
        .model;
    // A coarse face's plane lies 1 - cos²(pi/32) = 0.0096 inside the unit
    // sphere at most, at the equator, and the base level's lies between.
    scene
        .set_mesh_lods(
            base,
            0,
            vec![crate::lod::MeshLod {
                model: coarse,
                mesh: 0,
                max_error: 0.011,
            }],
        )
        .unwrap();
    let state = InstanceState {
        pose: Mat4::from_scale_rotation_translation(Vec3::splat(RADIUS), Quat::IDENTITY, centre),
        ..InstanceState::new(base)
    };
    scene
        .add_instance(&device, &queue, state, Mobility::Static)
        .unwrap();
    let sun = DirectionalLight {
        direction: Vec3::new(0.2, -0.3, -1.),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let to_sun = -sun.direction.as_dvec3().normalize();
    let size = [256, 256];
    let camera = camera(Vec3::ZERO, centre, size);
    let mut settings = Settings {
        occlusion_culling: false,
        ..settings(false)
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, Some(sun));
    input.camera_cut = true;
    for (traced, hardware) in [(false, true), (true, false), (true, true)] {
        let label = format!("ray-traced shadows {traced}, hardware ray tracing {hardware}");
        settings.ray_traced_shadows = traced;
        settings.hardware_ray_tracing = hardware;
        let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let in_effect = traced && hardware;
        assert_eq!(
            renderer.ray_traced_shadows_in_effect(&settings, &settings, &scene),
            in_effect,
            "{label}"
        );
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let stats = renderer
            .view
            .geometry_stats(&device)
            .expect("the frame's draw counts");
        assert_eq!(
            stats.static_instances.1,
            if in_effect {
                base_triangles
            } else {
                coarse_triangles
            },
            "{label}: the triangles the camera submits"
        );
        // Each tracing texel whose block shows the sphere alone, with the
        // position its depth gives.
        let [width, height] = observed.size;
        let texels: Vec<([u32; 2], DVec3)> = (0..height)
            .step_by(2)
            .flat_map(|y| (0..width).step_by(2).map(move |x| [x, y]))
            .filter_map(|[x, y]| {
                let position = observed.position(&camera, [x, y])?;
                [[x + 1, y], [x, y + 1], [x + 1, y + 1]]
                    .into_iter()
                    .all(|pixel| observed.position(&camera, pixel).is_some())
                    .then_some(([x, y], position))
            })
            .collect();
        let inset = texels
            .iter()
            .map(|(_, position)| f64::from(RADIUS) - position.distance(centre.as_dvec3()))
            .fold(0., f64::max);
        if !in_effect {
            assert!(
                inset > 0.05,
                "{label}: the drawn level lies {inset} m inside the sphere at most, where a ray's start clears 0.01 m"
            );
            continue;
        }
        assert!(
            inset < 0.03,
            "{label}: the drawn level lies {inset} m inside the sphere, the base level's 0.024 m at most"
        );
        let slot = observed.slot(SHADOW_MASK_DIRECTIONAL);
        let facing: Vec<_> = texels
            .iter()
            .filter(|(_, position)| (*position - centre.as_dvec3()).normalize().dot(to_sun) > 0.3)
            .collect();
        let shadowed: Vec<_> = facing
            .iter()
            .filter(|(pixel, _)| !observed.hit(slot, *pixel))
            .map(|(pixel, _)| *pixel)
            .collect();
        assert!(
            facing.len() > 150,
            "{label}: {} tracing texels face the sun",
            facing.len()
        );
        assert!(
            shadowed.is_empty(),
            "{label}: {} of {} tracing texels facing the sun hold it shadowed by their own sphere, such as {:?}",
            shadowed.len(),
            facing.len(),
            &shadowed[..shadowed.len().min(4)]
        );
    }
}

// A point light with a size, and a closed box wholly behind it from the
// floor below: its underside 0.1 m above the light's centre, inside the
// light's sphere of 0.3 m. Plausible defect (#951): a ray drawn toward the
// half of the sphere facing away from the receiver, as Wicked Engine draws
// it, runs up to the radius past the centre, through the box, and leaves it
// by its top, a back face, so the box shadows a light it stands behind,
// which the light's maps, projected from its centre, never show. The
// oracle is geometry: the ray ends on the disc of the light's radius facing
// the receiver, whose highest point above the centre is the radius times
// the sine of the ray's angle from the vertical; from the floor within
// 0.9 m of the point under the light that is under 0.087 m, below the box,
// so nothing stands between such a texel and any point of the disc. Over
// three frames, each with its own draws.
#[test]
fn a_box_behind_a_sized_light_does_not_shadow_it() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let lamp = Light {
        position: Vec3::new(0., 3., 0.),
        shape: LightShape::Point { radius: 0.3 },
        intensity: 20.,
        range: 12.,
        casts_shadow: true,
        ..Light::default()
    };
    // 0.5 m by 0.5 m and 0.02 m thick, its underside at 3.1 m.
    let bracket = Block::new(
        Vec3::new(0., 3.11, 0.),
        Vec3::new(0.25, 0.01, 0.25),
        Mobility::Static,
    );
    let (mut scene, ids) = scene(gpu, 6., &[bracket], &[lamp]);
    let size = [256, 192];
    let camera = camera(Vec3::new(0., 2., 4.), Vec3::ZERO, size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, None);
    input.shadow_softness = 1.;
    for frame in 0..3 {
        input.camera_cut = frame == 0;
        let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let slot = observed.slot(ids[0].index() as u32);
        let below: Vec<_> = floor_texels(&observed, &camera)
            .into_iter()
            .filter(|(_, position)| position.x.hypot(position.z) < 0.9)
            .collect();
        let shadowed: Vec<_> = below
            .iter()
            .filter(|(pixel, _)| !observed.hit(slot, *pixel))
            .map(|(pixel, _)| *pixel)
            .collect();
        assert!(
            below.len() > 300,
            "frame {frame}: {} floor texels under the light",
            below.len()
        );
        assert!(
            shadowed.is_empty(),
            "frame {frame}: {} of {} floor texels under the light hold it shadowed by the box behind it, such as {:?}",
            shadowed.len(),
            below.len(),
            &shadowed[..shadowed.len().min(4)]
        );
    }
}

// A single-sided horizontal quad facing -Y (inward, away from both the sun and
// a point light above it) over a floor. Directional ray-traced shadows use
// `SCENE_SIDES_DIRECTIONAL_BOTH` to match the two-sided cascades and DDGI, so
// the sun is blocked; local-light ray-traced shadows retain `SCENE_SIDES_SHADOW`
// to match the single-sided local shadow atlas, so the point light is not
// blocked by a single-sided face turned away from it.
#[test]
fn a_single_sided_inward_caster_blocks_the_sun_but_not_local_lights() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let point = Light {
        position: Vec3::new(0., 6., 1.5),
        shape: LightShape::Point { radius: 0. },
        intensity: 50.,
        range: 14.,
        casts_shadow: true,
        ..Light::default()
    };
    let (mut scene, ids) = scene(gpu, 8., &[], &[point]);
    // Single-sided quad at y = 2 facing -Y (CW seen from +Y, CCW seen from -Y).
    let half = 1.2_f32;
    let y = 2.0_f32;
    let mut ceiling = test_support::cube();
    ceiling.meshes = vec![CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, z)| Vertex {
                uv1: [0.; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: [x * half, y, z * half],
                normal: [0., -1., 0.],
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }];
    ceiling.materials[0].double_sided = false;
    let model = scene.add_asset(&device, &queue, ceiling).unwrap().model;
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                visible: false,
                capture_visible: true,
                ..InstanceState::new(model)
            },
            Mobility::Static,
        )
        .unwrap();
    let sun = DirectionalLight {
        direction: Vec3::new(0.2, -1., 0.15),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let size = [256, 192];
    let camera = camera(Vec3::new(0., 10., 8.), Vec3::ZERO, size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, Some(sun));
    input.camera_cut = true;
    let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
    let texels = floor_texels(&observed, &camera);
    let to_sun = -sun.direction.as_dvec3().normalize();
    let hits_quad = |origin: DVec3, dir: DVec3, max_t: f64| -> Option<bool> {
        if dir.y.abs() < 1e-6 {
            return Some(false);
        }
        let t = (f64::from(y) - origin.y) / dir.y;
        if t <= 0.01 || t >= max_t {
            return Some(false);
        }
        let p = origin + dir * t;
        let extent = p.x.abs().max(p.z.abs());
        if (extent - f64::from(half)).abs() < 0.05 {
            return None;
        }
        Some(extent < f64::from(half))
    };
    let sun_hits = assert_hits(
        &observed,
        observed.slot(SHADOW_MASK_DIRECTIONAL),
        &texels,
        |position| hits_quad(position, to_sun, f64::from(f32::MAX)).map(|blocked| !blocked),
        "sun blocked by inward-facing single-sided caster",
    );
    let sun_blocked = sun_hits.iter().filter(|&&(_, visible)| !visible).count();
    assert!(
        sun_blocked > 50,
        "only {sun_blocked} floor texels shadowed by inward-facing single-sided caster"
    );
    let point_hits = assert_hits(
        &observed,
        observed.slot(ids[0].index() as u32),
        &texels,
        |position| {
            let to = point.position.as_dvec3() - position;
            let len = to.length();
            hits_quad(position, to / len, len - 0.01).map(|_| true)
        },
        "point light unblocked by inward-facing single-sided caster",
    );
    let under_point = point_hits
        .iter()
        .filter(|&&(position, _)| {
            let to = point.position.as_dvec3() - position;
            let len = to.length();
            hits_quad(position, to / len, len - 0.01) == Some(true)
        })
        .count();
    assert!(
        under_point > 50,
        "only {under_point} floor texels under inward-facing quad for point light"
    );
}
