use super::*;

impl Room {
    fn unit_sky(&mut self) {
        self.input.hemisphere_light = crate::HemisphereLight {
            sky_color: [1.; 3],
            ground_color: [1.; 3],
            intensity: std::f32::consts::PI,
        };
    }

    // Signed face in the finest grid. Read a world-space point well
    // inside the panel so edge coverage does not enter the expectation.
    fn face(&self, p: Vec3, f: usize, direct: bool) -> [f32; 4] {
        let gi = self.renderer.test_dynamic_gi();
        let (grid, output) = gi.lights(&self.scene).unwrap();
        let view = if direct && self.settings.dynamic_gi != Gi::Low {
            &gi.field.as_ref().unwrap().buffers.atlases[0].view
        } else {
            output
        };
        let level = grid.cascades[0];
        let [x, y, z] = ((p - Vec3::from_array(level.origin)) / level.cell)
            .floor()
            .as_uvec3()
            .to_array();
        let tex = view.texture();
        let offset = 8 * ((z * tex.height() + y) * tex.width() + x + f as u32 * grid.n) as usize;
        let bytes = t::read(&self.d, &self.q, tex, 8);
        std::array::from_fn(|i| t::half(&bytes[offset + 2 * i..]))
    }
}

#[test]
fn white_corner_never_exceeds_unit_sky_after_injection_and_propagation() {
    let Some(mut r) = Room::new() else { return };
    r.unit_sky();
    r.floor();
    r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 3., 6.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        r.frame();
        let (_, atlas) = r.committed();
        let mut peak = 0f32;
        for texel in atlas.chunks_exact(8) {
            for channel in texel[..6].chunks_exact(2) {
                let v = t::half(channel);
                assert!((0.0..=1.).contains(&v), "{quality:?} {v}");
                peak = peak.max(v);
            }
        }
        assert!(peak > 0.9, "{quality:?} dark furnace {peak}");
    }
}

#[test]
fn outdoor_wall_receives_sky_above_an_opposite_wall() {
    let Some(mut r) = Room::new() else { return };
    r.unit_sky();
    for (face, x) in [(0, 1.7), (1, -1.7)] {
        r.plane(
            face,
            Vec3::new(x, 0., 0.),
            Vec3::new(1., 2., 8.),
            [1.; 3],
            [0.; 3],
            Mobility::Static,
        );
    }
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        r.frame();
        let wall = r.face(Vec3::X * 1.2, 1, true);
        assert!(
            wall[0] > 0. && wall[0] < 1. && wall[3] == 1.,
            "{quality:?} {wall:?}"
        );
    }
}

#[test]
fn unlit_white_panel_emits_but_reflects_no_sun() {
    let Some(mut r) = Room::new() else { return };
    let panel = r.plane(
        0,
        Vec3::X * 1.7,
        Vec3::splat(1.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    let m = r
        .scene
        .drawn_model(r.scene.instance(panel).unwrap().model)
        .meshes[0]
        .material;
    let mut material = r.scene.material(m).unwrap();
    material.unlit = true;
    r.scene.set_material(&r.q, m, material).unwrap();
    r.frame();
    let p = Vec3::X * 1.2;
    assert_eq!(r.face(p, 1, false), [1.; 4]);
    r.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::X,
        ..Default::default()
    });
    // A coloured decal on an unlit voxel must never restore diffuse reflectance.
    let decal_image = r
        .scene
        .add_decal_image(crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([0, 255, 0, 255]),
        )))
        .unwrap();
    r.scene
        .add_decal(
            &r.d,
            &r.q,
            crate::Decal {
                position: p,
                ..crate::Decal::new(decal_image)
            },
        )
        .unwrap();
    r.frame();
    assert_eq!(r.face(p, 1, false), [1.; 4]);
    let mut material = r.scene.material(m).unwrap();
    material.emits_into_gi = false;
    r.scene.set_material(&r.q, m, material).unwrap();
    r.frame();
    assert_eq!(r.face(p, 1, false), [0., 0., 0., 1.]);
}

#[test]
fn gpu_displacement_moves_structure_without_ray_tracing() {
    let Some(mut r) = Room::new() else { return };
    r.settings.world_space_reflections = crate::settings::WorldSpaceReflections::Off;
    r.settings.ray_traced_shadows = false;
    let mut cube = t::cube();
    cube.materials[0].emissive = [1.; 3];
    let (ids, id) = t::add_static(&r.d, &r.q, &mut r.scene, cube);
    t::ray_cube(&r.d, &r.q, &mut r.scene, id);
    let m = r.scene.drawn_model(ids.model).meshes[0].material;
    let shader = r
        .scene
        .add_shader(crate::ShaderSource {
            label: "lift".into(),
            wgsl: "struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {
 var result=v;
 result.position.y+=2.25*c.time;
 return result;
}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface{return s;}"
                .into(),
        })
        .unwrap();
    let mut material = r.scene.material(m).unwrap();
    material.shader = Some(crate::MaterialShader {
        shader,
        displacement_bound: 2.5,
    });
    r.scene.set_material(&r.q, m, material).unwrap();
    r.scene.use_material_ray_displacement(id).unwrap();
    let rest = Vec3::new(0.5, 0., 0.);
    let moved = rest + 2.25 * Vec3::Y;
    r.frame();
    assert_eq!(r.face(rest, 0, false), [1.; 4]);
    r.input.elapsed_seconds = 1.;
    r.frame();
    assert_eq!(r.face(moved, 0, false), [1.; 4]);
    assert_eq!(r.face(rest, 0, false), [0.; 4]);
}

#[test]
fn map_diffuse_axes_follow_environment_yaw() {
    let Some(mut r) = Room::new() else { return };
    let mut map = t::environment([0; 4], &[0; 8]);
    // CubeUV roughness-one tiles: +X red and +Z green.
    for (tile, rgb) in [(0, [1., 0., 0.]), (2, [0., 1., 0.])] {
        for y in 0..16 {
            for x in 288 + tile * 16..304 + tile * 16 {
                let i = (y * 336 + x) * 8;
                map.filtered.rgba16[i..i + 6]
                    .copy_from_slice(bytemuck::cast_slice(&rgb.map(t::to_half)));
            }
        }
    }
    let id = r.scene.add_environment(&r.d, &r.q, &map).unwrap();
    r.input.environment = crate::FrameEnvironment::Map(id);
    let axis = |r: &Room| {
        let words = t::read_words(
            &r.d,
            &r.q,
            &r.renderer
                .test_dynamic_gi()
                .committed
                .as_ref()
                .unwrap()
                .axes,
        );
        [words[0], words[1], words[2]].map(f32::from_bits)
    };
    r.frame();
    assert_eq!(axis(&r), [1., 0., 0.]);
    r.input.diffuse_environment.yaw = std::f32::consts::FRAC_PI_2;
    r.frame();
    assert_eq!(axis(&r), [0., 1., 0.]);
}

#[test]
fn live_refresh_after_abandonment_reads_committed_gi_and_releases_it_on_disable() {
    let Some(mut r) = Room::new() else { return };
    r.settings.dynamic_gi = Gi::High;
    r.floor();
    let wall = r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 4., 6.),
        [0.; 3],
        [1., 0., 0.],
        Mobility::MovingStructure,
    );
    let center = r.input.camera.eye;
    let probe = r
        .scene
        .add_live_specular_probe(
            &r.d,
            &r.q,
            crate::LiveSpecularProbe {
                center,
                world_to_local: Mat4::from_translation(-center),
                influence: crate::baked_specular_probe::SpecularProbeBox {
                    min: Vec3::splat(-1.),
                    max: Vec3::splat(1.),
                },
                blend: Vec3::ZERO,
                proxy: None,
                face_size: 64,
                hidden_groups: 0,
            },
        )
        .unwrap();
    assert!(r.frame()[0] > 0.);
    r.move_by(wall, Vec3::X * 64.);
    let abandoned = r.encode();
    r.q.submit([abandoned]);
    assert_eq!(r.read()[0], 0.);
    assert_eq!(
        r.renderer
            .renderer
            .refresh_specular_probe(
                &r.d,
                &r.q,
                &mut r.scene,
                &mut r.renderer.view,
                &r.input,
                &r.settings,
                None,
                probe,
                crate::ProbeRefreshPace::Whole
            )
            .unwrap(),
        crate::ProbeRefresh::Published
    );
    let cube = r.scene.live_probe_cube(probe).unwrap();
    let texels = t::read(&r.d, &r.q, &cube.texture, 8);
    // The wall has moved away. Only its committed indirect light can
    // leave red on the floor seen from the centre of the probe.
    let face = 64 * 64 * 8;
    assert!((0..6).any(|i| {
        let at = face * (6 * cube.cube as usize + i) + (32 * 64 + 32) * 8;
        t::half(&texels[at..]) > 0. && t::half(&texels[at + 2..]) == 0.
    }));
    let bound = || {
        r.renderer
            .view
            .bindings
            .refresh
            .lock()
            .unwrap()
            .iter()
            .filter(|pair| pair[0].cached().is_some())
            .count()
    };
    assert_eq!(bound(), 6);
    r.settings.dynamic_gi = Gi::Off;
    let commands = r.encode();
    r.q.submit([commands]);
    r.renderer.finish_frame(&mut r.scene);
    assert!(r.renderer.test_dynamic_gi().lights(&r.scene).is_none());
    assert!(
        r.renderer
            .view
            .bindings
            .refresh
            .lock()
            .unwrap()
            .iter()
            .all(|pair| pair[0].cached().is_none())
    );
}

#[test]
fn coplanar_receivers_keep_their_own_sky_scale_in_deferred_light() {
    let Some(mut r) = Room::new() else { return };
    let map = t::environment(
        [0; 4],
        bytemuck::cast_slice(&[0x3c00u16, 0x3800, 0, 0x3c00]),
    );
    r.input.environment =
        crate::FrameEnvironment::Map(r.scene.add_environment(&r.d, &r.q, &map).unwrap());
    for x in [-0.5, 0.5] {
        let id = r.plane(
            3,
            Vec3::new(x, -0.5, 0.),
            Vec3::new(1., 1., 2.),
            [1.; 3],
            [0.; 3],
            Mobility::Static,
        );
        // Isolate escaping sky from actual reflected floor radiance.
        let mut state = *r.scene.instance(id).unwrap();
        state.capture_visible = false;
        r.scene.set_instance(&r.q, id, state).unwrap();
        if x < 0. {
            let m = r
                .scene
                .drawn_model(r.scene.instance(id).unwrap().model)
                .meshes[0]
                .material;
            let mut material = r.scene.material(m).unwrap();
            material.environment_scale = 0.;
            r.scene.set_material(&r.q, m, material).unwrap();
        }
    }
    r.frame();
    // Pixel 7 interpolates representatives 6 and 8 across the seam.
    let bytes = t::read(
        &r.d,
        &r.q,
        r.renderer.dynamic_gi_light().unwrap().texture(),
        16,
    );
    let pixel = |x: usize| -> [f32; 4] {
        let i = 16 * (8 * 16 + x);
        bytemuck::pod_read_unaligned(&bytes[i..i + 16])
    };
    assert_eq!(pixel(8), [1., 0.5, 0., 1.]);
    assert_eq!(pixel(7), [0., 0., 0., 1.]);
    // Also check the colour after applying the stored material response.
    let color = t::read(&r.d, &r.q, r.renderer.targets().composite.texture(), 8);
    let rgb = |x: usize| -> [f32; 3] {
        std::array::from_fn(|c| t::half(&color[8 * (8 * 16 + x) + 2 * c..]))
    };
    assert!(rgb(8)[0] > 0. && rgb(8)[1] > 0., "{:?}", rgb(8));
    assert_eq!(rgb(7), [0.; 3]);
}

#[test]
fn light_grid_sky_occlusion_gates_voxel_gi_sky_and_sun_while_keeping_emission() {
    let Some(mut r) = Room::new() else { return };
    r.unit_sky();
    r.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::NEG_Y,
        illuminance: 4.,
        ..Default::default()
    });
    r.floor();
    let grid = crate::LightGrid {
        origin: Vec3::splat(-12.),
        cell_size: Vec3::splat(2.),
        cells: [12, 12, 12],
        step: 0.,
    };
    r.scene.set_light_grid(&r.d, &r.q, Some(grid)).unwrap();
    let dark = vec![
        crate::LightCell {
            irradiance: [0.; 3],
            sky_visibility: 0.,
        };
        12 * 12 * 12
    ];
    let dark_region = crate::PreparedLightRegion::new(grid.origin, grid.cells, &dark).unwrap();
    r.scene.write_light_cells(&r.q, &dark_region).unwrap();
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        r.frame();
        // Open-topped floor inside zero-sky LightGrid must receive neither sun nor sky
        // in the voxel atlas or in deferred receiver shading.
        let floor_face = r.face(Vec3::new(0., 0.1, 0.), 2, true);
        assert_eq!(
            floor_face,
            [0., 0., 0., 1.],
            "{quality:?} leaked sun/sky into voxel face (or missed floor voxel): {floor_face:?}"
        );
        let bytes = t::read(
            &r.d,
            &r.q,
            r.renderer.dynamic_gi_light().unwrap().texture(),
            16,
        );
        let center: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[16 * (8 * 16 + 8)..][..16]);
        assert_eq!(
            center,
            [0., 0., 0., 0.],
            "{quality:?} leaked escaped sky onto receiver: {center:?}"
        );
    }
    // Emissive geometry inside the dark LightGrid must still bounce into the floor.
    let emitter = r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 2., 4.),
        [0.; 3],
        [6., 0., 0.],
        Mobility::Static,
    );
    r.settings.dynamic_gi = Gi::High;
    r.frame();
    let bytes = t::read(
        &r.d,
        &r.q,
        r.renderer.dynamic_gi_light().unwrap().texture(),
        16,
    );
    let center: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[16 * (8 * 16 + 8)..][..16]);
    assert!(
        center[0] > 0.05 && center[1] == 0. && center[2] == 0. && center[3] == 0.,
        "emissive bounce should remain intact under dark LightGrid: {center:?}"
    );
    r.scene.remove_instance(emitter).unwrap();
    // Opening LightGrid sky visibility must invalidate cached GI lighting and admit sun/sky.
    let open = vec![
        crate::LightCell {
            irradiance: [0.; 3],
            sky_visibility: 1.,
        };
        12 * 12 * 12
    ];
    let open_region = crate::PreparedLightRegion::new(grid.origin, grid.cells, &open).unwrap();
    r.scene.write_light_cells(&r.q, &open_region).unwrap();
    r.frame();
    let floor_face = r.face(Vec3::new(0., 0.1, 0.), 2, true);
    assert!(
        floor_face[0] > 1.0 && floor_face[3] == 1.,
        "opening LightGrid sky must restore voxel sun/sky lighting: {floor_face:?}"
    );
}

#[test]
fn narrow_covered_trench_wall_has_no_snapped_dark_blotch() {
    let Some(mut r) = Room::new() else { return };
    r.unit_sky();
    // Narrow 2 m trench (x = -1..1, y = 0..3, z = -4..4) with an overhead slab
    // over z = -1..2 so oblique cones from the left wall graze nearby dark faces.
    r.plane(
        3,
        Vec3::new(0., -0.5, 0.),
        Vec3::new(4., 1., 8.),
        [0.7; 3],
        [0.; 3],
        Mobility::Static,
    );
    r.plane(
        1,
        Vec3::new(-1.5, 1.5, 0.),
        Vec3::new(1., 3., 8.),
        [0.7; 3],
        [0.; 3],
        Mobility::Static,
    );
    r.plane(
        0,
        Vec3::new(1.5, 1.5, 0.),
        Vec3::new(1., 3., 8.),
        [0.7; 3],
        [0.; 3],
        Mobility::Static,
    );
    r.plane(
        2,
        Vec3::new(0., 3.5, 0.5),
        Vec3::new(4., 1., 3.),
        [0.4; 3],
        [0.; 3],
        Mobility::Static,
    );
    // Look straight at the flat left wall (x = -1) from inside the trench.
    r.input.camera = camera(
        Vec3::new(0.2, 1.4, -0.2),
        Vec3::new(-1.2, 0., 0.4).normalize(),
        Vec3::Y,
    );
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        r.frame();
        let bytes = t::read(
            &r.d,
            &r.q,
            r.renderer.dynamic_gi_light().unwrap().texture(),
            16,
        );
        let pixel = |x: usize, y: usize| -> f32 {
            let v: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[16 * (y * 16 + x)..][..16]);
            v[0]
        };
        let mut max_step = 0f32;
        let mut min_val = f32::MAX;
        let mut max_val = 0f32;
        for y in 4..12 {
            for x in 4..12 {
                let c = pixel(x, y);
                min_val = min_val.min(c);
                max_val = max_val.max(c);
                max_step = max_step
                    .max((c - pixel(x + 1, y)).abs())
                    .max((c - pixel(x, y + 1)).abs());
            }
        }
        assert!(
            min_val > 0.02 && max_step < 0.06 && max_step <= max_val * 0.35,
            "{quality:?} discontinuous dark blotch on flat trench wall: min={min_val:.3} max={max_val:.3} max_step={max_step:.3}"
        );
    }
}

#[test]
fn grazing_shadowed_sun_and_ceiling_mounted_local_light_do_not_self_occlude() {
    let Some(mut r) = Room::new() else { return };
    r.floor();
    // Low-angle shadowed sun (20 deg elevation, well below 45 deg) must light
    // the flat floor without self-shadowing on adjacent floor voxels.
    let elev = 20_f32.to_radians();
    r.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(-elev.cos(), -elev.sin(), 0.),
        illuminance: 10.,
        shadow: Some(Default::default()),
        ..Default::default()
    });
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        r.frame();
        let floor_face = r.face(Vec3::new(0., 0.05, 0.), 2, true);
        let expected = 10. * elev.sin() / std::f32::consts::PI;
        assert!(
            (floor_face[0] - expected).abs() < 0.05,
            "{quality:?} grazing shadowed sun self-occluded: got {floor_face:?}, expected ~{expected}"
        );
    }
    r.input.directional_lights[0] = None;

    // Ceiling slab at y = 2.0 (bottom face -Y) with a shadowed point light 8 cm
    // below it (inside the ceiling's voxel cell) and 2.5 m laterally away from
    // the sampled floor point (~37 deg elevation, testing both grazing floor
    // clearance and destination-cell clearance).
    r.plane(
        2,
        Vec3::new(0., 2.5, 0.),
        Vec3::new(6., 1., 6.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    let lamp = r
        .scene
        .add_light(
            &r.d,
            &r.q,
            crate::Light {
                position: Vec3::new(2.5, 1.92, 0.),
                intensity: 120.,
                range: 12.,
                casts_shadow: true,
                ..Default::default()
            },
        )
        .unwrap();
    for quality in [Gi::Low, Gi::Medium, Gi::High] {
        r.settings.dynamic_gi = quality;
        r.frame();
        let floor_face = r.face(Vec3::new(0., 0.05, 0.), 2, true);
        assert!(
            floor_face[0] > 0.25 && floor_face[3] == 1.,
            "{quality:?} ceiling-mounted shadowed lamp self-occluded: {floor_face:?}"
        );
    }
    // An intervening wall strictly between the floor sample and the lamp must
    // still cast a shadow.
    r.plane(
        0,
        Vec3::new(1.75, 1.0, 0.),
        Vec3::new(1., 2.0, 6.),
        [1.; 3],
        [0.; 3],
        Mobility::Static,
    );
    r.settings.dynamic_gi = Gi::High;
    r.frame();
    let shadowed_floor = r.face(Vec3::new(0., 0.05, 0.), 2, true);
    assert!(
        shadowed_floor[0] < 0.01,
        "intervening wall failed to shadow local light in voxel GI: {shadowed_floor:?}"
    );
    r.scene.remove_light(lamp).unwrap();
}

#[test]
fn light_emits_into_gi_false_skips_injection_and_keeps_gi_reused() {
    let Some(mut r) = Room::new() else { return };
    r.settings.dynamic_gi = Gi::High;
    r.floor();
    r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 4., 6.),
        [1., 0., 0.],
        [0.; 3],
        Mobility::Static,
    );
    let lamp = r
        .scene
        .add_light(
            &r.d,
            &r.q,
            crate::Light {
                position: Vec3::new(0.2, 1.0, 0.),
                color: [1., 1., 1.],
                intensity: 120.,
                range: 8.,
                emits_into_gi: false,
                ..Default::default()
            },
        )
        .unwrap();
    let baseline = r.frame();
    assert_eq!(
        baseline[..3],
        [0.; 3],
        "emits_into_gi = false must inject no GI bounce: {baseline:?}"
    );
    // Moving an opted-out light must reuse the published GI field without relighting.
    r.scene
        .set_light(
            &r.q,
            lamp,
            crate::Light {
                position: Vec3::new(0.4, 1.1, 0.3),
                color: [1., 1., 1.],
                intensity: 120.,
                range: 8.,
                emits_into_gi: false,
                ..Default::default()
            },
        )
        .unwrap();
    let after_move = r.frame();
    assert_eq!(after_move[..3], [0.; 3]);
    let gi = r.renderer.test_dynamic_gi();
    assert!(
        gi.committed.as_ref().unwrap().inputs.reuse,
        "moving emits_into_gi = false light must reuse GI"
    );
    assert!(!gi.planner.relight_all && gi.planner.relight.is_empty());

    // Opting the same light back in must trigger incremental relighting and bounce red off the wall.
    r.scene
        .set_light(
            &r.q,
            lamp,
            crate::Light {
                position: Vec3::new(0.4, 1.1, 0.3),
                color: [1., 1., 1.],
                intensity: 120.,
                range: 8.,
                emits_into_gi: true,
                ..Default::default()
            },
        )
        .unwrap();
    let lit = r.frame();
    assert!(
        lit[0] > 0.05,
        "enabling emits_into_gi must inject light and bounce off red wall: {lit:?}"
    );
    r.scene.remove_light(lamp).unwrap();
}

#[test]
fn incremental_local_light_and_inner_scroll_relight_only_touched_bricks() {
    let Some(mut r) = Room::new() else { return };
    r.settings.dynamic_gi = Gi::High;
    r.floor();
    r.plane(
        0,
        Vec3::new(1.7, 1.5, 0.),
        Vec3::new(1., 4., 6.),
        [1., 0., 0.],
        [0.; 3],
        Mobility::Static,
    );
    let lamp = r
        .scene
        .add_light(
            &r.d,
            &r.q,
            crate::Light {
                position: Vec3::new(0.3, 1.0, 0.),
                color: [0., 1., 0.],
                intensity: 60.,
                range: 2.0,
                emits_into_gi: true,
                ..Default::default()
            },
        )
        .unwrap();
    // Initial full build lights the scene.
    let initial = r.frame();
    assert!(
        initial[1] > 0.01,
        "initial green lamp should bounce on floor: {initial:?}"
    );
    let total_bricks = 4 * 6 * 6 * 6; // High: 4 cascades x 6^3 bricks = 864.

    // 1. Moving a short-range GI-emitting light relights only overlapping bricks,
    //    not the entire clipmap, and updates the direct-radiance torus accurately.
    r.scene
        .set_light(
            &r.q,
            lamp,
            crate::Light {
                position: Vec3::new(0.3, 1.0, 0.),
                color: [0., 0., 1.],
                intensity: 60.,
                range: 2.0,
                emits_into_gi: true,
                ..Default::default()
            },
        )
        .unwrap();
    let blue_lit = r.frame();
    {
        let gi = r.renderer.test_dynamic_gi();
        assert!(
            !gi.planner.relight_all,
            "local light edit must stay incremental"
        );
        assert!(
            !gi.planner.relight.is_empty() && gi.planner.relight.len() < total_bricks,
            "expected partial brick relight, got {} / {total_bricks}",
            gi.planner.relight.len()
        );
    }
    assert!(
        blue_lit[2] > 0.01 && blue_lit[1] < 0.001,
        "incremental light color change should replace green with blue bounce: {blue_lit:?}"
    );

    // 2. Moving a GI-emitting light far outside the clipmap reuses the published GI field.
    let far = r
        .scene
        .add_light(
            &r.d,
            &r.q,
            crate::Light {
                position: Vec3::new(200., 0., 0.),
                intensity: 50.,
                range: 5.,
                emits_into_gi: true,
                ..Default::default()
            },
        )
        .unwrap();
    r.frame();
    {
        let gi = r.renderer.test_dynamic_gi();
        assert!(
            gi.committed.as_ref().unwrap().inputs.reuse,
            "light outside clipmap bounds should reuse GI"
        );
        assert!(!gi.planner.relight_all && gi.planner.relight.is_empty());
    }
    r.scene.remove_light(far).unwrap();
    r.frame();

    // 3. Turn on sun so the red wall stays brightly lit across an inner-cascade scroll.
    r.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(1., -0.5, 0.).normalize(),
        illuminance: 6.,
        ..Default::default()
    });
    let sunlit = r.frame();
    assert!(
        sunlit[0] > 0.05,
        "sunlit red wall should bounce red: {sunlit:?}"
    );

    // Scroll camera by one Cascade-0 brick (1.5 m on High) so only inner cascades scroll.
    r.input.camera = camera(r.input.camera.eye + Vec3::X * 1.5, -Vec3::Y, -Vec3::Z);
    let scrolled = r.frame();
    {
        let gi = r.renderer.test_dynamic_gi();
        assert!(
            !gi.planner.relight_all,
            "inner-cascade scroll must relight only entering bricks"
        );
        assert!(
            !gi.planner.relight.is_empty() && gi.planner.relight.len() < total_bricks,
            "expected partial brick relight on inner scroll, got {} / {total_bricks}",
            gi.planner.relight.len()
        );
    }
    // Retained sunlit red-wall direct radiance must survive the inner scroll intact.
    let wall_face = r.face(Vec3::new(1.2, 1.5, 0.), 1, true);
    assert!(
        wall_face[0] > 0.5 && scrolled[0] > 0.02,
        "retained direct radiance should survive inner scroll: wall={wall_face:?} floor={scrolled:?}"
    );
    r.scene.remove_light(lamp).unwrap();
}
