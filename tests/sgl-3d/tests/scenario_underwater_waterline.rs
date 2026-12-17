//! Read linear HDR before the lens. A white wall, half in water, is a
//! radiometer: red has only extinction, green approaches known scatter,
//! and blue is a control that only air can dim.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::{Pose, View},
    rig::{Gpu, Rig, floor_gpu, fsr_gpu, gpu},
};
use sgl_3d::{
    AlphaMode, InstanceState, SurfaceMaterial, WaterMedium,
    diagnostics::DiagnosticTarget as Target,
    glam::{Mat4, Vec2, Vec3},
    settings::Antialiasing,
};

const LENS: View = View {
    size: [129, 129],
    fov_y: std::f32::consts::FRAC_PI_2,
    near: 0.25,
};
const CENTER: [u32; 2] = [64, 64];
const WALL: f32 = 4.;

fn pool(gpu: &Gpu, aa: Antialiasing) -> Rig {
    let mut r = basin(gpu, aa);
    r.add_emissive(Vec2::splat(32.), [1.; 3], Pose::at(-Vec3::Z * WALL));
    r
}

fn basin(gpu: &Gpu, aa: Antialiasing) -> Rig {
    let mut r = Rig::new(gpu, LENS, aa, 1.);
    let (id, surface) = r.add_emissive(Vec2::splat(16.), [0.; 3], Pose::at(Vec3::ZERO));
    let state = InstanceState {
        pose: Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        ..*r.scene.instance(id).unwrap()
    };
    r.scene.set_instance(&r.gpu.queue, id, state).unwrap();
    r.scene
        .set_material(
            &r.gpu.queue,
            surface,
            SurfaceMaterial {
                alpha: AlphaMode::Blend {
                    receives_screen_space_reflections: true,
                    keeps_specular: true,
                },
                unlit: false,
                transmission: 1.,
                ior: 1.,
                roughness: 0.,
                // Strongly tinted slab: accidentally drawing ordinary transmission
                // in addition to the water path would wipe out the blue control.
                attenuation_color: [0.01; 3],
                attenuation_distance: 0.1,
                thickness: 3.,
                ..r.scene.material(surface).unwrap()
            },
        )
        .unwrap();
    r.scene
        .set_water_medium(Some(WaterMedium {
            surface,
            bounds: [Vec3::splat(-8.), Vec3::new(8., 0., 8.)],
            extinction: Vec3::new(0.25, 0.5, 0.),
            in_scattering: Vec3::new(0., 0.25, 0.),
            field: None,
        }))
        .unwrap();
    r
}

fn wall(g: &Gpu) {
    let mut r = pool(g, Antialiasing::Off);
    r.add_view(LENS, Antialiasing::Off);
    for (frame, y) in [1., 0.04, 0.].into_iter().enumerate() {
        r.look_view(0, Pose::at(Vec3::Y * y));
        r.look_view(1, Pose::at(-Vec3::Y * y));
        r.render(frame as u32);
        for (view, eye) in [y, -y].into_iter().enumerate() {
            let image = r.read_view(view, Target::Composite);
            for row in [8, 32, 64, 96, 120] {
                // Similar triangles on a wall at z=-4. Fraction below
                // zero is the fraction of the segment submerged.
                let rise = (64. - row as f32) * WALL / 64.5;
                let end = eye + rise;
                let fraction = if eye >= 0. && end >= 0. {
                    0.
                } else if eye <= 0. && end <= 0. {
                    1.
                } else {
                    (-eye.min(end)) / rise.abs()
                };
                let length = fraction * WALL.hypot(rise);
                let rgb = image.at([64, row]);
                let measured = -rgb[0].ln() / 0.25;
                let green = 0.25 + 0.75 * (-0.5 * length).exp();
                assert!(
                    (measured - length).abs() < 0.006
                        && (green - rgb[1]).abs() < 0.002
                        && (rgb[2] - 1.).abs() < 0.002,
                    "eye {eye}, row {row}, wet {length} m, measured {measured} m, RGB {rgb:?}"
                );
            }
        }
    }
}

#[test]
fn wall_and_near_clip_in_opposite_views() {
    if let Some(g) = gpu() {
        wall(&g);
    }
}
#[test]
fn basic_wall_and_near_clip_in_opposite_views() {
    if let Some(g) = floor_gpu() {
        wall(&g);
    }
}

#[test]
fn water_displaces_air_only_until_the_basin_ends() {
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Off);
    let view = &mut r.views[0];
    view.settings.atmosphere = true;
    view.input.atmosphere = true;
    view.input.fog = sgl_3d::Fog {
        density: 0.2,
        albedo: [0.; 3],
        ambient: 0.,
        length: 8.,
        ..Default::default()
    };
    r.look(Pose::at(-Vec3::Y));
    let mut basin = r.scene.water_medium().unwrap();
    for (frame, wet) in [4., 2., 0.].into_iter().enumerate() {
        basin.bounds[0].z = -wet;
        r.scene.set_water_medium(Some(basin)).unwrap();
        r.render(frame as u32);
        let [red, _, blue, _] = r.read(Target::Composite).at(CENTER);
        // The red/blue ratio cancels any error from the froxel spacing.
        let air = 0.2 * (WALL - wet);
        assert!(
            (blue.ln() + air).abs() < 0.05 && ((red / blue).ln() + wet * 0.25).abs() < 0.004,
            "{wet}m wet: {red} {blue}"
        );
    }
}

#[test]
fn snells_window_tracks_the_receiver_ior() {
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Off);
    let mut m = r.scene.water_medium().unwrap();
    m.extinction = Vec3::ZERO;
    r.scene.set_water_medium(Some(m)).unwrap();
    let eye = -Vec3::Y;
    for (index, n) in [1.2f32, 1.333, 1.6].into_iter().enumerate() {
        let values = r.scene.material(m.surface).unwrap();
        r.scene
            .set_material(&g.queue, m.surface, SurfaceMaterial { ior: n, ..values })
            .unwrap();
        for (i, offset) in [-0.02, 0.02].into_iter().enumerate() {
            let angle = n.recip().asin() + offset;
            let camera = &mut r.views[0].input.camera;
            camera.eye = eye;
            camera.view = Mat4::from_rotation_x(angle - std::f32::consts::FRAC_PI_2)
                * Mat4::from_translation(-eye);
            r.render((2 * index + i) as u32);
            let through = r.read(Target::Composite).value(CENTER);
            assert!(
                if offset < 0. {
                    through > 0.25
                } else {
                    through < 0.001
                },
                "n {n}, angle {angle}, transmission {through}"
            );
        }
    }
}

#[test]
fn refraction_picks_the_submerged_strip_on_extended_only() {
    for (gpu, bent) in [(gpu(), true), (floor_gpu(), false)] {
        let Some(g) = gpu else { continue };
        let mut r = pool(&g, Antialiasing::Off);
        let m = r.scene.water_medium().unwrap();
        let values = r.scene.material(m.surface).unwrap();
        r.scene
            .set_material(
                &g.queue,
                m.surface,
                SurfaceMaterial {
                    ior: 1.333,
                    ..values
                },
            )
            .unwrap();
        // Row 96 hits water at z=-2.016. Snell's law sends the ray to
        // y=-2.18 on the red strip. The straight sample at y=-0.98 is white.
        r.add_emissive(
            Vec2::new(4., 0.5),
            [1., 0., 0.],
            Pose::at(Vec3::new(0., -2.18, -3.99)),
        );
        r.look(Pose::at(Vec3::Y));
        r.render(0);
        let rgb = r.read(Target::Composite).at([64, 96]);
        assert!(
            rgb[0] > 0.25 && if bent { rgb[2] < 0.001 } else { rgb[2] > 0.75 },
            "bent {bent}, {rgb:?}"
        );
    }
}

#[test]
fn total_internal_reflection_sees_the_submerged_wall() {
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Off);
    let m = r.scene.water_medium().unwrap();
    let values = r.scene.material(m.surface).unwrap();
    r.scene
        .set_material(
            &g.queue,
            m.surface,
            SurfaceMaterial {
                ior: 1.333,
                ..values
            },
        )
        .unwrap();
    // At slope 32/64.5 the reflected ray meets the red strip at
    // y=-0.98. Above the surface the wall is white.
    r.add_emissive(
        Vec2::new(4., 1.5),
        [1., 0., 0.],
        Pose::at(Vec3::new(0., -1., -3.99)),
    );
    r.look(Pose::at(-Vec3::Y));
    r.render(0);
    let rgb = r.read(Target::Composite).at([64, 32]);
    let length = 3.99f32.hypot(3.99 * 32. / 64.5);
    assert!(
        (rgb[0] - (-0.25 * length).exp()).abs() < 0.003 && rgb[2] < 0.001,
        "{rgb:?}"
    );
}

// A broad pulse rises past a stationary eye. At the lower sample the
// entry moves behind the near plane. At the upper sample an exit replaces
// a dry path. Neither change requires any opaque depth or camera motion.
fn crossing(g: &Gpu, aa: Antialiasing) {
    use sgl_3d::{MaterialShader, ShaderSource, WaterField, WaterImpulse};
    let mut r = pool(g, aa);
    let mut m = r.scene.water_medium().unwrap();
    let field = r
        .scene
        .add_water_field(
            WaterField {
                resolution: 32,
                extent: 16.,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    let shader=r.scene.add_shader(ShaderSource{
        label:"rising top".into(),
        // Move the entire calibration plane by the central crest.
        wgsl:r#"
struct ShaderParams { v:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.z+=shader_vertex_0(ctx,528u).x;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}
"#.into(),
    }.with_resources([field])).unwrap();
    let old = r.scene.material(m.surface).unwrap();
    r.scene
        .set_material(
            &g.queue,
            m.surface,
            SurfaceMaterial {
                shader: Some(MaterialShader {
                    shader,
                    displacement_bound: 0.5,
                }),
                ..old
            },
        )
        .unwrap();
    m.field = Some(field);
    r.scene.set_water_medium(Some(m)).unwrap();
    r.look(Pose::at(Vec3::Y * 0.05));
    let mark = |r: &Rig| r.read(Target::TemporalComposition).at([64, 52])[0];
    r.render(0);
    if aa == Antialiasing::Fsr3 {
        assert!(r.views[0].view.fsr_error().is_none());
    }
    r.render(1);
    assert_eq!(mark(&r), 0.);
    r.scene
        .advance_water(
            field,
            0.01,
            &[WaterImpulse {
                center: [8.25, 8.25],
                height: 0.4,
                radius: 8.,
            }],
        )
        .unwrap();
    r.render_unfinished(2);
    assert_eq!(mark(&r), 1.);
    r.render(2);
    assert_eq!(mark(&r), 1., "unfinished crossing consumed rejection");
    let wet = r.read(Target::Composite).at([64, 52])[0];
    assert!(wet < 0.75, "the crest must dim the wall: {wet}");
    let resolved = r.read(Target::Antialiased).at([64, 52])[0];
    assert!(
        (resolved - wet).abs() < 0.08,
        "old dry wall leaked through: {resolved} vs {wet}"
    );
    r.render(3);
    assert_eq!(mark(&r), 0., "paused wave rejected history again");
    r.scene.reset_water(field).unwrap();
    r.render(4);
    assert_eq!(mark(&r), 1., "a retreating crest must reject too");
    r.views[0].input.camera_cut = true;
    r.look(Pose::at(-Vec3::Y));
    r.render(5);
    let resolved = r.read(Target::Antialiased).at(CENTER)[0];
    assert!(
        (resolved - (-1f32).exp()).abs() < 0.025,
        "cut kept dry wall {resolved}"
    );
    r.views[0].input.camera_cut = false;
    r.scene.set_water_medium(None).unwrap();
    r.render(6);
    let dry = r.read(Target::Antialiased).at(CENTER)[0];
    assert!(
        (dry - 1.).abs() < 0.025,
        "detaching retained submerged light {dry}"
    );
}

#[test]
fn taa_wave_retry_and_cut() {
    if let Some(g) = gpu() {
        crossing(&g, Antialiasing::Taa);
    }
}
#[test]
fn fsr_wave_retry_and_cut() {
    if let Some(g) = fsr_gpu() {
        crossing(&g, Antialiasing::Fsr3);
    }
}

fn tir_scene(g: &Gpu) -> Rig {
    let mut r = basin(g, Antialiasing::Off);
    let mut m = r.scene.water_medium().unwrap();
    m.bounds[0].z = -12.;
    m.extinction = Vec3::ZERO;
    m.in_scattering = Vec3::ZERO;
    r.scene.set_water_medium(Some(m)).unwrap();
    let values = r.scene.material(m.surface).unwrap();
    r.scene
        .set_material(
            &g.queue,
            m.surface,
            SurfaceMaterial {
                ior: 1.333,
                ..values
            },
        )
        .unwrap();
    // Focal length 60 pixels. The slope 30/60 crosses at 2 m and
    // bounces to y=-0.5 at 3 m. Its image is row 54 (slope 10/60).
    // The actual red hit there is 9 m away and at y=+0.5.
    r.look(Pose::at(-Vec3::Y));
    r.views[0].input.camera.projection = sgl_3d::perspective(2. * (64.5f32 / 60.).atan(), 1., 0.25);
    for z in [-3., -9.] {
        r.add_emissive(
            Vec2::new(2., 0.3),
            [1., 0., 0.],
            Pose::at(Vec3::new(0., 0.5, z)),
        );
    }
    r
}

#[test]
fn tir_blocks_an_air_sprite_but_keeps_a_submerged_sprite() {
    let Some(g) = gpu() else { return };
    let mut r = tir_scene(&g);
    // Both project to row 34. The reflecting boundary is at depth 2.
    blended_sprite(&mut r, Vec3::new(0., 0.25, -2.5), [1., 0., 0., 1.]);
    r.render(0);
    assert_eq!(
        r.read(Target::Composite).at([64, 34])[0],
        0.,
        "above-water sprite leaked through TIR"
    );
    blended_sprite(&mut r, Vec3::new(0., -0.25, -1.5), [0., 1., 0., 1.]);
    r.render(1);
    assert!(
        r.read(Target::Composite).at([64, 34])[1] > 0.99,
        "lost the foreground sprite"
    );
}

#[test]
fn tir_blocks_heat_behind_interface_and_taps_across_boundary() {
    use sgl_3d::heat_distortion::HeatDistortion;
    let Some(g) = gpu() else { return };
    let mut r = tir_scene(&g);
    r.views[0].settings.heat_distortion = true;
    // Above-water red sprite at row 4 (inside Snell's window where water transmits).
    blended_sprite(&mut r, Vec3::new(0., 1.5, -2.5), [1., 0., 0., 1.]);
    let heat_tri = |center: Vec3, displacement: [f32; 2]| {
        [
            center + Vec3::new(-0.4, -0.4, 0.),
            center + Vec3::new(0.4, -0.4, 0.),
            center + Vec3::new(0., 0.4, 0.),
        ]
        .map(|p| HeatDistortion {
            position: p.to_array(),
            displacement,
            weight: 1.,
        })
    };
    // Case 1: heat triangle behind TIR interface (z = -2.5, TIR at depth 2.0) tapping row 4.
    r.scene
        .update_heat_distortion(&g.queue, &heat_tri(Vec3::new(0., 0.25, -2.5), [0., -30.]))
        .unwrap();
    r.render(0);
    assert_eq!(
        r.read(Target::Composite).at([64, 34])[0],
        0.,
        "behind-TIR heat leaked above-water red into reflecting pixel"
    );
    // Case 2: submerged heat in front of TIR (z = -1.5) tapping across the TIR boundary to row 4.
    r.scene
        .update_heat_distortion(&g.queue, &heat_tri(Vec3::new(0., -0.25, -1.5), [0., -30.]))
        .unwrap();
    r.render(1);
    assert_eq!(
        r.read(Target::Composite).at([64, 34])[0],
        0.,
        "in-front-of-TIR heat tapped across TIR boundary into Snell's window"
    );
    // Case 3: submerged heat in front of TIR tapping submerged green on the same side of TIR
    // (row 44, still totally reflecting) must warp normally.
    blended_sprite(&mut r, Vec3::new(0., -0.5, -1.5), [0., 1., 0., 1.]);
    r.scene
        .update_heat_distortion(&g.queue, &heat_tri(Vec3::new(0., -0.25, -1.5), [0., 10.]))
        .unwrap();
    r.render(2);
    assert!(
        r.read(Target::Composite).at([64, 34])[1] > 0.5,
        "submerged heat failed to warp valid underwater light"
    );
}

#[test]
fn internal_reflection_rejects_the_actual_above_water_hit() {
    let Some(g) = gpu() else { return };
    let mut r = tir_scene(&g);
    r.render(0);
    let image = r.read(Target::Composite);
    assert_eq!(
        image.value([64, 34]),
        0.,
        "above-water red leaked through TIR"
    );
    let depth = r.read(Target::Depth);
    assert!((depth.at([64, 54])[0] - 0.25 / 9.).abs() < 1e-5);
    assert!((depth.at([64, 34])[0] - 0.25 / 3.).abs() < 1e-5);
}

#[test]
fn sky_fog_excludes_air_in_front_of_a_detached_basin_at_zero_share() {
    let Some(g) = gpu() else { return };
    let mut r = basin(&g, Antialiasing::Off);
    let mut m = r.scene.water_medium().unwrap();
    m.bounds[0].z = -4.;
    m.bounds[1].z = -2.;
    m.extinction = Vec3::ZERO;
    r.scene.set_water_medium(Some(m)).unwrap();
    r.look(Pose::at(-Vec3::Y));
    let v = &mut r.views[0];
    v.settings.atmosphere = true;
    v.input.atmosphere = true;
    v.input.fog = sgl_3d::Fog {
        density: 0.2,
        albedo: [0.; 3],
        ambient: 0.,
        length: 8.,
        sky_affect: 0.,
        ..Default::default()
    };
    r.render(0);
    let sky = r.read(Target::Composite).value(CENTER);
    assert!((sky - 1.).abs() < 0.002, "white sky dimmed to {sky}");
}

#[test]
fn partial_sky_fog_weights_only_the_air_interval() {
    let Some(g) = gpu() else { return };
    let mut r = basin(&g, Antialiasing::Off);
    let mut m = r.scene.water_medium().unwrap();
    m.bounds[0].z = -4.;
    r.scene.set_water_medium(Some(m)).unwrap();
    r.look(Pose::at(-Vec3::Y));
    let v = &mut r.views[0];
    v.settings.atmosphere = true;
    v.input.atmosphere = true;
    v.input.fog = sgl_3d::Fog {
        density: 0.2,
        albedo: [0.; 3],
        ambient: 0.,
        length: 8.,
        sky_affect: 0.5,
        ..Default::default()
    };
    r.render(0);
    let blue = r.read(Target::Composite).at(CENTER)[2];
    let sky = 0.5 + 0.5 * (-0.2f32 * 4.).exp();
    assert!((blue - sky).abs() < 0.01, "sky {blue}, expected {sky}");
}

fn blended_sprite(r: &mut Rig, at: Vec3, tint: [f32; 4]) {
    use sgl_3d::{
        asset::Image,
        sprite::{Sprite, SpriteBatch},
    };
    let g = &r.gpu;
    let white = Image::Rgba8(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
    let image = r
        .scene
        .add_sprite_image(&g.device, &g.queue, &white)
        .unwrap();
    let id = r.scene.add_sprite_batch(&SpriteBatch::new(image)).unwrap();
    let sprite = Sprite {
        tint,
        ..Sprite::new(at, Vec2::splat(0.5))
    };
    r.scene
        .set_sprites(&g.device, &g.queue, id, &[sprite])
        .unwrap();
}

fn blended_pair(r: &mut Rig, offset: f32, depth: f32) {
    blended_sprite(r, Vec3::new(offset, -1., -depth), [1.; 4]);
    let (_, mat) = r.add_emissive(
        Vec2::splat(0.5),
        [1.; 3],
        Pose::at(Vec3::new(-offset, -1., -depth)),
    );
    let values = r.scene.material(mat).unwrap();
    r.scene
        .set_material(
            &r.gpu.queue,
            mat,
            SurfaceMaterial {
                alpha: AlphaMode::Blend {
                    receives_screen_space_reflections: false,
                    keeps_specular: false,
                },
                ..values
            },
        )
        .unwrap();
}

#[test]
fn orthographic_sprite_and_blended_mesh_use_four_metres_of_water() {
    let Some(g) = gpu() else { return };
    let mut r = basin(&g, Antialiasing::Off);
    r.look(Pose::at(-Vec3::Y));
    r.views[0].input.camera.projection =
        sgl_3d::glam::camera::rh::proj::directx::orthographic(-2., 2., -2., 2., 16., 0.25);
    blended_pair(&mut r, 0.5, 4.);
    r.render(0);
    let image = r.read(Target::Composite);
    for x in [48, 80] {
        let red = image.at([x, 64])[0];
        assert!((red - (-1f32).exp()).abs() < 0.002, "x {x}: {red}");
    }
}

#[test]
fn submerged_sprite_and_blended_mesh_end_the_water_path_at_the_fragment() {
    for g in [floor_gpu(), gpu()].into_iter().flatten() {
        let mut r = pool(&g, Antialiasing::Off);
        r.look(Pose::at(-Vec3::Y));
        let view = &mut r.views[0];
        view.settings.atmosphere = true;
        view.input.atmosphere = true;
        view.input.fog = sgl_3d::Fog {
            density: 0.2,
            albedo: [0.; 3],
            ambient: 0.,
            length: 8.,
            ..Default::default()
        };
        let offset = 2. * 16. / 64.5;
        blended_pair(&mut r, offset, 2.);
        r.render(0);
        let image = r.read(Target::Composite);
        let length = 2f32.hypot(offset);
        for x in [48, 80] {
            let [red, green, blue, _] = image.at([x, 64]);
            assert!(
                (red - (-0.25 * length).exp()).abs() < 0.002
                    && (green - 0.25 - 0.75 * (-0.5 * length).exp()).abs() < 0.002
                    && (blue - 1.).abs() < 0.002,
                "x {x} RGB {red} {green} {blue}"
            );
        }
    }
}

// A single cell centre rises 40 cm. The horizontal ray 20 cm above
// still water crosses its two linear flanks at half height, 50 cm apart.
fn isolated_crest(edge: bool, glass: bool, near: f32) {
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Off);
    let mut m = r.scene.water_medium().unwrap();
    let field = r
        .scene
        .add_water_field(
            sgl_3d::WaterField {
                resolution: 32,
                extent: 16.,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    m.field = Some(field);
    m.extinction = Vec3::splat(1.);
    m.in_scattering = Vec3::ZERO;
    r.scene.set_water_medium(Some(m)).unwrap();
    let x = if edge { -7.9 } else { 0.25 };
    r.look(Pose::at(Vec3::new(x, 0.2, 0.)));
    r.views[0].input.camera.projection = sgl_3d::perspective(LENS.fov_y, 1., near);
    r.scene
        .advance_water(
            field,
            0.01,
            &[sgl_3d::WaterImpulse {
                center: [if edge { 0.25 } else { 8.25 }, 6.75],
                height: 0.4,
                radius: 0.1,
            }],
        )
        .unwrap();
    if glass {
        let (_, pane) =
            r.add_emissive(Vec2::splat(0.8), [0.; 3], Pose::at(Vec3::new(x, 0.2, -0.5)));
        let values = r.scene.material(pane).unwrap();
        r.scene
            .set_material(
                &g.queue,
                pane,
                SurfaceMaterial {
                    base: [1., 1., 1., 0.],
                    alpha: AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: false,
                    },
                    unlit: false,
                    transmission: 1.,
                    ior: 1.,
                    ..values
                },
            )
            .unwrap();
    }
    r.render(0);
    let amount = r.read(Target::Composite).value(CENTER);
    assert!(
        (amount - (-0.5f32).exp()).abs() < 0.003,
        "crest transmission {amount}"
    );
}
#[test]
fn displaced_rim_reaches_the_basin_edge() {
    isolated_crest(true, false, 0.25);
}
#[test]
fn displaced_crossing_behind_a_nearer_glass_receiver() {
    isolated_crest(false, true, 0.25);
}
#[test]
fn displaced_crest_entirely_before_near_clip() {
    isolated_crest(false, false, 2.);
}

#[test]
fn oblique_depth_uses_the_actual_pixel_ray() {
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Off);
    r.look(Pose::at(-Vec3::Y));
    r.views[0].input.camera.projection.x_axis.z = 0.08;
    r.render(0);
    let image = r.read(Target::Composite);
    for x in [40, 88] {
        let length = 4f32.hypot(4. * 24. / 64.5);
        let red = image.at([x, 64])[0];
        assert!(
            (red - (-0.25 * length).exp()).abs() < 0.002,
            "oblique {x} {red}"
        );
    }
}

// Move a vertical side across the central ray. The receiver is above
// the eye and never contributes to that ray's motion or masks.
fn side(r: &mut Rig, wet: bool) {
    let mut m = r.scene.water_medium().unwrap();
    m.bounds[0].z = -8.;
    m.bounds[1].z = -1.;
    m.bounds[1].x = if wet { 0.4 } else { -0.4 };
    r.scene.set_water_medium(Some(m)).unwrap();
}

#[test]
fn abandoned_plan_with_an_unused_producer_preserves_its_finished_paths() {
    use sgl_3d::{RenderTexture, ViewFrame, ViewOutput};
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Off);
    let output = r
        .scene
        .add_render_texture(&g.device, RenderTexture::new(LENS.size))
        .unwrap();
    let index = r.add_producer(LENS, Antialiasing::Taa, output);
    r.look_view(index, Pose::at(-Vec3::Y));
    side(&mut r, true);
    r.render_order(0, &[index, 0]);
    r.render_order(1, &[index, 0]);
    assert_eq!(
        r.read_view(index, Target::TemporalComposition).at(CENTER)[0],
        0.
    );
    // As a secondary view with no reader the producer is skipped.
    let (main, feed) = r.views.split_at_mut(index);
    let a = &mut main[0];
    let b = &mut feed[0];
    let _ = r.renderer.compile(
        &g.device,
        &g.queue,
        &mut r.scene,
        &mut [
            ViewFrame {
                view: &mut a.view,
                input: &a.input,
                settings: &a.settings,
                output: ViewOutput::Texture(&a.output.0),
                timing: None,
            },
            ViewFrame {
                view: &mut b.view,
                input: &b.input,
                settings: &b.settings,
                output: ViewOutput::RenderTexture(output),
                timing: None,
            },
        ],
    );
    side(&mut r, false);
    r.render_order(2, &[index, 0]);
    assert_eq!(
        r.read_view(index, Target::TemporalComposition).at(CENTER)[0],
        1.
    );
}

#[test]
fn disabling_ssr_preserves_rejection_when_the_water_recedes() {
    use sgl_3d::settings::ScreenSpaceReflections;
    let Some(g) = gpu() else { return };
    let mut r = pool(&g, Antialiasing::Taa);
    r.look(Pose::at(-Vec3::Y));
    side(&mut r, true);
    r.views[0].settings.screen_space_reflections = ScreenSpaceReflections::Full;
    r.render(0);
    r.render(1);
    assert_eq!(r.read(Target::TemporalComposition).at(CENTER)[0], 0.);
    side(&mut r, false);
    r.views[0].settings.screen_space_reflections = ScreenSpaceReflections::Off;
    r.render(2);
    let mask = r.read(Target::TemporalComposition);
    assert_eq!(mask.at(CENTER)[0], 1.);
    assert_eq!(mask.at([20, 64])[0], 0.);
}

#[test]
fn finished_fsr_crossings_reject_locally_in_both_directions() {
    use scenario::rig::Shape;
    let Some(g) = fsr_gpu() else { return };
    let mut r = pool(&g, Antialiasing::Fsr3);
    r.look(Pose::at(-Vec3::Y));
    // On either side of the crossing a subpixel grating needs several
    // jitter phases to resolve. Compare those regions to uninterrupted
    // accumulation and to a cut, which cannot preserve that detail.
    for x in [-2., 2.] {
        r.add(
            &Shape::grating(Vec2::splat(1.), 0.1, 0.1, 1., 0.027, 0.12),
            Pose::at(Vec3::new(x, -1., -3.5)),
            0,
        );
    }
    let mut stable = Vec::new();
    let mut cut = Vec::new();
    for pass in 0..3 {
        // Native FSR has eight jitter phases. Align the three runs.
        for frame in 0..32 {
            let wet = pass == 2 && (12..24).contains(&frame);
            side(&mut r, wet);
            let crossing = frame == 12 || frame == 24;
            r.views[0].input.camera_cut = frame == 0 || (pass == 1 && crossing);
            r.render(frame);
            assert!(r.views[0].view.fsr_error().is_none());
            if !crossing {
                continue;
            }
            let resolved = r.read(Target::Antialiased);
            if pass == 0 {
                stable.push(resolved);
                continue;
            }
            if pass == 1 {
                cut.push(resolved);
                continue;
            }
            let i = usize::from(frame == 24);
            let expected = if wet { (-0.75f32).exp() } else { 1. };
            let red = resolved.at(CENTER)[0];
            assert!(
                (red - expected).abs() < 0.04,
                "frame {frame}: old light {red}, expected {expected}"
            );
            let mask = r.read(Target::TemporalComposition);
            assert_eq!(mask.at(CENTER)[0], 1.);
            for left in [22, 96] {
                let mut deviation = 0.;
                let mut reset = 0.;
                for x in left..left + 10 {
                    for y in 59..69 {
                        let p = [x, y];
                        assert_eq!(mask.at(p)[0], 0.);
                        let reference = stable[i].at(p)[2];
                        deviation += (resolved.at(p)[2] - reference).abs();
                        reset += (cut[i].at(p)[2] - reference).abs();
                    }
                }
                assert!(
                    reset > 0.5 && deviation < 0.25 * reset,
                    "frame {frame}, x {left}: deviation {deviation}, reset {reset}"
                );
            }
        }
    }
}

#[test]
fn clamped_trough_before_near_leaves_half_a_metre_underwater() {
    let Some(g) = gpu() else { return };
    let mut r = basin(&g, Antialiasing::Off);
    let field = r
        .scene
        .add_water_field(
            sgl_3d::WaterField {
                resolution: 32,
                extent: 16.,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    let mut m = r.scene.water_medium().unwrap();
    m.field = Some(field);
    m.extinction = Vec3::ONE;
    m.in_scattering = Vec3::ZERO;
    r.scene.set_water_medium(Some(m)).unwrap();
    r.scene
        .advance_water(
            field,
            0.01,
            &[sgl_3d::WaterImpulse {
                center: [8.25, 8.25],
                radius: 0.1,
                height: -0.5,
            }],
        )
        .unwrap();
    let (id, _) = r.add_emissive(Vec2::splat(4.), [1.; 3], Pose::at(-Vec3::Y));
    let state = InstanceState {
        pose: Mat4::from_translation(-Vec3::Y)
            * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        ..*r.scene.instance(id).unwrap()
    };
    r.scene.set_instance(&g.queue, id, state).unwrap();
    let camera = &mut r.views[0].input.camera;
    camera.eye = Vec3::new(0.25, 1., 0.25);
    camera.view = sgl_3d::glam::camera::rh::view::look_to_mat4(camera.eye, -Vec3::Y, -Vec3::Z);
    camera.projection = sgl_3d::perspective(LENS.fov_y, 1., 1.75);
    r.render(0);
    let transmission = r.read(Target::Composite).value(CENTER);
    assert!(
        (transmission - (-0.5f32).exp()).abs() < 0.002,
        "trough transmission {transmission}"
    );
}

#[test]
fn abandoned_dry_departure_keeps_finished_wet_classifications() {
    use scenario::rig::Shape;
    use sgl_3d::{ViewFrame, ViewOutput};
    let Some(g) = gpu() else { return };
    let build = || {
        let mut r = pool(&g, Antialiasing::Taa);
        // Subpixel grating whose TAA output visibly differs if history resets.
        r.add(
            &Shape::grating(Vec2::splat(1.), 0.1, 0.1, 1., 0.027, 0.12),
            Pose::at(Vec3::new(0., -3., -3.5)),
            0,
        );
        r.look(Pose::at(-Vec3::Y * 3.));
        r
    };
    let wet = Pose::at(-Vec3::Y * 3.);
    let dry = Pose::at(Vec3::new(0., -3., -17.));

    // Uninterrupted wet control run over frames 0..=4.
    let mut control = build();
    let mut expected = Vec::new();
    for frame in 0..=4 {
        control.render(frame);
        if frame >= 2 {
            expected.push(control.read(Target::Antialiased));
        }
    }

    // Interrupted run: abandon a dry departure before frames 2, 3, and 4 via
    // compile, unsubmitted encode, and submitted-without-finish respectively.
    let mut r = build();
    r.render(0);
    r.render(1);
    for attempt in 0..3 {
        r.look(dry);
        match attempt {
            0 => {
                let v = &mut r.views[0];
                let _ = r.renderer.compile(
                    &g.device,
                    &g.queue,
                    &mut r.scene,
                    &mut [ViewFrame {
                        view: &mut v.view,
                        input: &v.input,
                        settings: &v.settings,
                        output: ViewOutput::Texture(&v.output.0),
                        timing: None,
                    }],
                );
            }
            1 => r.render_unsubmitted(90 + attempt),
            _ => r.render_unfinished(90 + attempt),
        }
        r.look(wet);
        r.render(2 + attempt);
        let mask = r.read(Target::TemporalComposition);
        let resolved = r.read(Target::Antialiased);
        let reference = &expected[attempt as usize];
        let mut max_diff = 0f32;
        for y in 32..96 {
            for x in 32..96 {
                assert_eq!(
                    mask.at([x, y])[0],
                    0.,
                    "attempt {attempt}, rejected wet pixel {x},{y}"
                );
                let a = resolved.at([x, y]);
                let b = reference.at([x, y]);
                for c in 0..3 {
                    max_diff = max_diff.max((a[c] - b[c]).abs());
                }
            }
        }
        assert!(
            max_diff < 1e-4,
            "attempt {attempt}: abandoned dry departure broke TAA continuity (max_diff {max_diff})"
        );
    }
}
