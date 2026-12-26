//! Independent behavioral and radiometric oracles for stylized `WaterMedium`
//! controls and built-in `WaterPreset`s (D-263).
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::{Pose, View},
    rig::{Gpu, Rig, floor_gpu, gpu},
};
use sgl_3d::{
    AlphaMode, InstanceState, MaterialShader, SceneError, ShaderSource, SurfaceMaterial,
    WaterField, WaterImpulse, WaterMedium, WaterPreset, WaterStyle,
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

fn flat_basin(gpu: &Gpu, aa: Antialiasing) -> (Rig, sgl_3d::MaterialId) {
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
                ior: 1.33,
                roughness: 0.,
                ..r.scene.material(surface).unwrap()
            },
        )
        .unwrap();
    // Neutral floor 2 m below water.
    let (floor_id, _) = r.add_emissive(
        Vec2::splat(16.),
        [0.4, 0.35, 0.25],
        Pose::at(Vec3::new(0., -2., 0.)),
    );
    let floor_state = InstanceState {
        pose: Mat4::from_translation(Vec3::new(0., -2., 0.))
            * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        ..*r.scene.instance(floor_id).unwrap()
    };
    r.scene
        .set_instance(&r.gpu.queue, floor_id, floor_state)
        .unwrap();
    let eye = Vec3::new(0., 3.0, 4.0);
    r.views[0].input.camera.eye = eye;
    r.views[0].input.camera.view =
        sgl_3d::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
    (r, surface)
}

fn attach_wave_field(
    r: &mut Rig,
    surface: sgl_3d::MaterialId,
    impulse: Option<WaterImpulse>,
) -> sgl_3d::ShaderResourceId {
    use sgl_3d::{ModelMesh, PreparedModel, asset::Vertex};
    let field = r
        .scene
        .add_water_field(
            WaterField {
                resolution: 64,
                extent: 16.,
                depth: 2.,
                displacement_bound: 0.5,
                foam: true,
            },
            &[],
        )
        .unwrap();
    // Subdivided 64x64 grid matching WaterField cell centres over [-8, 8]^2 at y = 0.
    let side = 64usize;
    let step = 16. / side as f32;
    let mut vertices = Vec::with_capacity(side * side);
    for z in 0..side {
        for x in 0..side {
            vertices.push(Vertex {
                position: [
                    -8. + (x as f32 + 0.5) * step,
                    0.,
                    -8. + (z as f32 + 0.5) * step,
                ],
                normal: [0., 1., 0.],
                uv: [x as f32 / (side - 1) as f32, z as f32 / (side - 1) as f32],
                uv1: [0.; 2],
                color: [1.; 4],
                tangent: [1., 0., 0., 1.],
            });
        }
    }
    let mut indices = Vec::with_capacity((side - 1) * (side - 1) * 6);
    for z in 0..(side - 1) as u32 {
        for x in 0..(side - 1) as u32 {
            let a = z * side as u32 + x;
            let b = a + 1;
            let c = a + side as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    let model = r
        .scene
        .add_model(
            &r.gpu.device,
            &r.gpu.queue,
            PreparedModel::new(vec![ModelMesh {
                vertices,
                indices,
                material: surface,
                deformation: Default::default(),
            }])
            .unwrap(),
        )
        .unwrap();
    r.scene
        .add_instance(
            &r.gpu.device,
            &r.gpu.queue,
            InstanceState::new(model),
            sgl_3d::Mobility::Static,
        )
        .unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "stylized wave surface".into(),
                wgsl: r#"
struct ShaderParams { v: vec4f }
fn material_vertex(v: MaterialVertex, ctx: VertexContext, p: ShaderParams) -> MaterialVertex {
 var out = v;
 let uv = clamp(v.uv * 63.0, vec2f(0.0), vec2f(63.0));
 let cell = vec2u(round(uv));
 let w = shader_vertex_0(ctx, cell.y * 64u + cell.x);
 out.position.y += w.x;
 out.normal = normalize(vec3f(w.y, 1.0, w.z));
 return out;
}
fn material_surface(s: MaterialSurface, ctx: SurfaceContext, p: ShaderParams) -> MaterialSurface {
 return s;
}
"#
                .into(),
            }
            .with_resources([field]),
        )
        .unwrap();
    let old = r.scene.material(surface).unwrap();
    r.scene
        .set_material(
            &r.gpu.queue,
            surface,
            SurfaceMaterial {
                shader: Some(MaterialShader {
                    shader,
                    displacement_bound: 0.5,
                }),
                ..old
            },
        )
        .unwrap();
    if let Some(imp) = impulse {
        // Advance several ticks so the circular wave pulse develops steep slopes.
        for _ in 0..4 {
            r.scene.advance_water(field, 0.06, &[imp]).unwrap();
        }
    }
    field
}

fn look_down(r: &mut Rig, height: f32, origin: Vec3) {
    let eye = Vec3::new(0., height, 0.001) - origin;
    let target = -origin;
    r.views[0].input.camera.eye = eye;
    r.views[0].input.camera.view =
        sgl_3d::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
}

fn water_patch_stats(image: &scenario::image::Image) -> ([f32; 3], [f32; 3], f32) {
    let mut sum = [0.0f64; 3];
    let mut max = [0.0f32; 3];
    let mut lumas = Vec::new();
    for y in 24..105 {
        for x in 24..105 {
            let rgb = image.at([x, y]);
            for c in 0..3 {
                assert!(
                    rgb[c].is_finite() && rgb[c] >= 0.0,
                    "non-finite or negative pixel at ({x},{y}): {rgb:?}"
                );
                sum[c] += f64::from(rgb[c]);
                max[c] = max[c].max(rgb[c]);
            }
            lumas.push(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]);
        }
    }
    let n = lumas.len() as f64;
    let mean = [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
    ];
    let mean_luma = lumas.iter().sum::<f32>() / lumas.len() as f32;
    let var = lumas.iter().map(|l| (l - mean_luma).powi(2)).sum::<f32>() / lumas.len() as f32;
    (mean, max, var.sqrt())
}

#[test]
fn realistic_default_matches_analytical_radiometer() {
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Off);
    let old = r.scene.material(surface).unwrap();
    r.scene
        .set_material(&g.queue, surface, SurfaceMaterial { ior: 1.0, ..old })
        .unwrap();
    r.scene
        .set_water_medium(Some(WaterMedium {
            extinction: Vec3::new(0.25, 0.5, 0.0),
            in_scattering: Vec3::new(0.0, 0.25, 0.0),
            ..WaterMedium::new(surface, [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)])
        }))
        .unwrap();
    look_down(&mut r, 2.0, Vec3::ZERO);
    r.render(0);
    let rgb = r.read(Target::Composite).at(CENTER);
    // Floor at y = -2 emits [0.4, 0.35, 0.25]; 2 m straight water column.
    let exp_r = 0.4 * (-0.25 * 2.0f32).exp();
    let exp_g = 0.25 + (0.35 - 0.25) * (-0.5 * 2.0f32).exp();
    let exp_b = 0.25;
    assert!(
        (rgb[0] - exp_r).abs() < 0.005
            && (rgb[1] - exp_g).abs() < 0.005
            && (rgb[2] - exp_b).abs() < 0.005,
        "realistic default drifted: got {rgb:?}, expected [{exp_r}, {exp_g}, {exp_b}]"
    );
}

#[test]
fn surface_caustics_and_jitter_switch_between_grid_and_organic() {
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Off);
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    look_down(&mut r, 3.0, Vec3::ZERO);

    // Flat opaque water with surface_caustics = 0 is completely uniform.
    let flat_style = WaterStyle {
        transmission: 0.0,
        reflection_strength: 0.0,
        surface_color: [0.05, 0.05, 0.08],
        surface_caustics: 0.0,
        ..WaterStyle::default()
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(flat_style),
        ))
        .unwrap();
    r.render(0);
    let (mean_off, _, std_off) = water_patch_stats(&r.read(Target::Composite));
    assert!(
        std_off < 1e-4 && (mean_off[0] - 0.05).abs() < 0.002,
        "flat water should be uniform: mean {mean_off:?}, std {std_off}"
    );

    // Zero jitter + zero warp produces a periodic grid; nonzero jitter breaks grid symmetry.
    let grid_style = WaterStyle {
        surface_caustics: 1.0,
        caustic_jitter: 0.0,
        caustic_warp: 0.0,
        caustic_patches: 0.0,
        caustic_base: 1.0,
        caustic_strength: 1.6,
        caustic_scale: 1.5,
        caustic_sharpness: 32.0,
        caustic_color: [1.0, 0.1, 0.7],
        flow_speed: 0.0,
        ..flat_style
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(grid_style),
        ))
        .unwrap();
    r.render(1);
    let grid_img = r.read(Target::Composite);
    let (_, max_grid, std_grid) = water_patch_stats(&grid_img);
    assert!(
        max_grid[0] > 0.6 && std_grid > 0.05,
        "surface_caustics did not lift bright pattern: max {max_grid:?}, std {std_grid}"
    );

    // Measure horizontal row-to-row variance along a fixed vertical column at cell center vs organic jitter.
    let organic_style = WaterStyle {
        caustic_jitter: 0.45,
        ..grid_style
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(organic_style),
        ))
        .unwrap();
    r.render(2);
    let organic_img = r.read(Target::Composite);
    // With jitter = 0 and warp = 0, the Voronoi grid is strictly symmetric under X <-> -X
    // about cell boundaries, and every horizontal grid line has constant red channel along X.
    // Check that grid_img differs strongly from organic_img and has much higher row-wise constancy
    // along its brightest horizontal grid line.
    let mut diff_sum = 0.0f32;
    for y in 24..105 {
        for x in 24..105 {
            diff_sum += (grid_img.at([x, y])[0] - organic_img.at([x, y])[0]).abs();
        }
    }
    let mean_diff = diff_sum / (81.0 * 81.0);
    assert!(
        mean_diff > 0.03,
        "caustic_jitter had negligible effect: mean_diff {mean_diff}"
    );
    let min_row_std = |img: &scenario::image::Image| -> f32 {
        (32..96)
            .filter_map(|y| {
                let vals: Vec<f32> = (32..96).map(|x| img.at([x, y])[0]).collect();
                let mean = vals.iter().sum::<f32>() / vals.len() as f32;
                (mean > 0.3).then(|| {
                    (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32)
                        .sqrt()
                })
            })
            .fold(f32::INFINITY, f32::min)
    };
    let grid_line_std = min_row_std(&grid_img);
    let organic_line_std = min_row_std(&organic_img);
    assert!(
        grid_line_std < 0.03 && organic_line_std > grid_line_std * 3.0,
        "zero-jitter grid line should be straight/uniform ({grid_line_std}) vs organic ({organic_line_std})"
    );
}

#[test]
fn contour_lines_step_across_waves() {
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Off);
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    look_down(&mut r, 3.0, Vec3::ZERO);

    let base_style = WaterStyle {
        transmission: 0.0,
        reflection_strength: 0.0,
        surface_color: [0.02, 0.06, 0.16],
        contour_lines: 0.0,
        contour_color: [0.6, 0.85, 1.0],
        contour_step: 0.08,
        flow_speed: 0.0,
        ..WaterStyle::default()
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(base_style),
        ))
        .unwrap();
    r.render(0);
    let (_, _, std_off) = water_patch_stats(&r.read(Target::Composite));
    assert!(std_off < 1e-4);

    let contour_style = WaterStyle {
        contour_lines: 1.0,
        contour_highlight: 1.0,
        foam_color: [0.95, 0.9, 0.75],
        ..base_style
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(contour_style),
        ))
        .unwrap();
    r.render(1);
    let (_, max_on, std_on) = water_patch_stats(&r.read(Target::Composite));
    assert!(
        std_on > 0.08 && max_on[2] > 0.5,
        "contour_lines did not draw visible stripes: max {max_on:?}, std {std_on}"
    );
}

#[test]
fn slope_weighted_emission_lights_steep_ripples_not_flat_water() {
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Off);
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    look_down(&mut r, 4.0, Vec3::ZERO);

    let style = WaterStyle {
        transmission: 0.0,
        reflection_strength: 0.0,
        surface_color: [0.01, 0.02, 0.04],
        emission: 4.0,
        emission_color: [0.0, 0.9, 1.0],
        ripple_paint: 0.5,
        ripple_reach: 0.5,
        ripple_softness: 0.2,
        ripple_sparkle: 0.0,
        ..WaterStyle::default()
    };

    // Completely flat surface: slope = 0 -> zero emission.
    r.scene
        .set_water_medium(Some(WaterMedium::new(surface, bounds).with_style(style)))
        .unwrap();
    r.render(0);
    let (_, max_flat, _) = water_patch_stats(&r.read(Target::Composite));
    assert!(
        max_flat[1] < 0.03 && max_flat[2] < 0.05,
        "flat water should not emit slope glow: {max_flat:?}"
    );

    // Remove the coarse flat quad instance before adding the subdivided wave grid
    // so only the displaced wave mesh draws the receiver top.
    let (mut r_wave, surface_wave) = flat_basin(&g, Antialiasing::Off);
    let _ = surface_wave;
    // Actually build a clean scene with only the subdivided wave grid as the water top.
    let mut r2 = Rig::new(&g, LENS, Antialiasing::Off, 1.);
    let surface2 = r2
        .scene
        .add_materials(
            &g.device,
            &g.queue,
            &[sgl_3d::asset::Material {
                alpha: AlphaMode::Blend {
                    receives_screen_space_reflections: true,
                    keeps_specular: true,
                },
                unlit: false,
                transmission: 1.,
                ior: 1.33,
                roughness: 0.,
                ..Default::default()
            }],
            &[],
        )
        .unwrap()[0];
    let field = attach_wave_field(
        &mut r2,
        surface2,
        Some(WaterImpulse {
            center: [8.0, 8.0],
            radius: 1.5,
            height: 0.45,
        }),
    );
    look_down(&mut r2, 4.0, Vec3::ZERO);
    let mut medium = WaterMedium::new(surface2, bounds).with_style(style);
    medium.field = Some(field);
    r2.scene.set_water_medium(Some(medium)).unwrap();
    r2.render(0);
    let (_, max_wave, _) = water_patch_stats(&r2.read(Target::Composite));
    let _ = &mut r_wave;
    assert!(
        max_wave[1] > 1.5 && max_wave[2] > 1.8 && max_wave[0] < 0.05,
        "steep wave slopes did not trigger cyan HDR emission: {max_wave:?}"
    );
}

#[test]
fn floating_cover_renders_crust_pieces_and_occludes_reflections() {
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Off);
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    // Bright blue emissive panel above the water + planar reflector so bare water reflects strongly.
    r.add_emissive(
        Vec2::new(32., 16.),
        [0.5, 1.0, 4.0],
        Pose::at(Vec3::new(0., 3.0, -7.0)),
    );
    let reflector = r
        .scene
        .add_planar_reflector(sgl_3d::PlanarReflector::new(Vec3::ZERO, Vec3::Y))
        .unwrap();
    let old = r.scene.material(surface).unwrap();
    r.scene
        .set_material(
            &g.queue,
            surface,
            SurfaceMaterial {
                planar_reflector: Some(reflector),
                ..old
            },
        )
        .unwrap();
    r.views[0].settings.planar_reflections = sgl_3d::settings::PlanarReflections::Full;
    // Grazing camera looking downward at the water surface toward the reflected panel.
    let eye = Vec3::new(0., 1.2, 5.5);
    r.views[0].input.camera.eye = eye;
    r.views[0].input.camera.view =
        sgl_3d::glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0., -0.5, 0.0), Vec3::Y);

    let bare_style = WaterStyle {
        transmission: 0.0,
        reflection_strength: 2.0,
        surface_color: [0.0, 0.0, 0.0],
        floating_cover: 0.0,
        ..WaterStyle::default()
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(bare_style),
        ))
        .unwrap();
    r.render(0);
    // Sample lower half (rows 72..120), guaranteed on the water surface.
    let lower_mean = |img: &scenario::image::Image| -> ([f32; 3], f32) {
        let mut sum = [0.0f64; 3];
        let mut lumas = Vec::new();
        for y in 72..120 {
            for x in 24..105 {
                let rgb = img.at([x, y]);
                for c in 0..3 {
                    sum[c] += f64::from(rgb[c]);
                }
                lumas.push(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]);
            }
        }
        let n = lumas.len() as f64;
        let mean = [
            (sum[0] / n) as f32,
            (sum[1] / n) as f32,
            (sum[2] / n) as f32,
        ];
        let ml = lumas.iter().sum::<f32>() / lumas.len() as f32;
        let std = (lumas.iter().map(|l| (l - ml).powi(2)).sum::<f32>() / lumas.len() as f32).sqrt();
        (mean, std)
    };
    let (mean_bare, _) = lower_mean(&r.read(Target::Composite));

    // Full dark crust suppresses bright blue sky reflection and replaces with dark olive cover.
    let crust_style = WaterStyle {
        floating_cover: 1.0,
        cover_color: [0.05, 0.08, 0.02],
        cover_scale: 2.0,
        cover_roughness: 0.5,
        cover_split: 0.0,
        cover_sheen: 0.0,
        ..bare_style
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(crust_style),
        ))
        .unwrap();
    r.render(1);
    let (mean_crust, _) = lower_mean(&r.read(Target::Composite));
    assert!(
        mean_bare[2] > 0.25 && mean_bare[2] > mean_crust[2] * 3.0,
        "floating_cover did not occlude reflections: bare {mean_bare:?} vs crust {mean_crust:?}"
    );

    // Enabling discrete pieces (Swamp duckweed) produces distinct patchy piece variation.
    let pieces_style = WaterStyle {
        floating_cover: 0.5,
        cover_pieces: 1.0,
        ..crust_style
    };
    r.scene
        .set_water_medium(Some(
            WaterMedium::new(surface, bounds).with_style(pieces_style),
        ))
        .unwrap();
    r.render(2);
    let (_, std_pieces) = lower_mean(&r.read(Target::Composite));
    assert!(
        std_pieces > 0.02,
        "discrete cover_pieces produced flat image: std {std_pieces}"
    );
}

fn verify_all_presets(g: &Gpu) {
    let mut r = Rig::new(g, LENS, Antialiasing::Off, 1.);
    let surface = r
        .scene
        .add_materials(
            &g.device,
            &g.queue,
            &[sgl_3d::asset::Material {
                alpha: AlphaMode::Blend {
                    receives_screen_space_reflections: true,
                    keeps_specular: true,
                },
                unlit: false,
                transmission: 1.,
                ior: 1.33,
                roughness: 0.,
                ..Default::default()
            }],
            &[],
        )
        .unwrap()[0];
    let (floor_id, _) = r.add_emissive(
        Vec2::splat(16.),
        [0.4, 0.35, 0.25],
        Pose::at(Vec3::new(0., -2., 0.)),
    );
    let floor_state = InstanceState {
        pose: Mat4::from_translation(Vec3::new(0., -2., 0.))
            * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        ..*r.scene.instance(floor_id).unwrap()
    };
    r.scene
        .set_instance(&r.gpu.queue, floor_id, floor_state)
        .unwrap();
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    let field = attach_wave_field(
        &mut r,
        surface,
        Some(WaterImpulse {
            center: [8.0, 8.0],
            radius: 1.5,
            height: 0.45,
        }),
    );
    look_down(&mut r, 3.5, Vec3::ZERO);
    r.views[0].input.environment = sgl_3d::FrameEnvironment::Sky(sgl_3d::Sky::default());

    for (i, preset) in WaterPreset::ALL.into_iter().enumerate() {
        let mut medium = WaterMedium::preset(surface, bounds, preset);
        medium.field = Some(field);
        r.scene.set_water_medium(Some(medium)).unwrap();
        r.views[0].input.elapsed_seconds = 1.25;
        r.render(i as u32);
        let img = r.read(Target::Composite);
        let (mean, max, std) = water_patch_stats(&img);
        match preset {
            WaterPreset::Realistic => {}
            WaterPreset::CelShaded => {
                assert!(
                    mean[2] > mean[0] && max[0] > 0.6 && std > 0.05,
                    "CelShaded signature mismatch: mean {mean:?}, max {max:?}, std {std}"
                );
            }
            WaterPreset::UkiyoE => {
                assert!(
                    mean[2] > mean[0] && std > 0.02,
                    "UkiyoE signature mismatch: mean {mean:?}, std {std}"
                );
            }
            WaterPreset::Bioluminescent => {
                assert!(
                    max[2] > max[0] && max[2] > 0.5,
                    "Bioluminescent signature mismatch: max {max:?}"
                );
            }
            WaterPreset::Synthwave => {
                assert!(
                    max[0] > 0.4 && max[2] > 0.4 && std > 0.05,
                    "Synthwave signature mismatch: max {max:?}, std {std}"
                );
            }
            WaterPreset::Lava => {
                assert!(
                    mean[0] > mean[2] && max[0] > 0.5,
                    "Lava signature mismatch: mean {mean:?}, max {max:?}"
                );
            }
            WaterPreset::Ice => {
                // Frozen water (flow_speed == 0) must remain identical at a later timestamp.
                r.views[0].input.elapsed_seconds = 15.0;
                r.render(100);
                let later = r.read(Target::Composite);
                let mut drift = 0.0f32;
                for y in 24..105 {
                    for x in 24..105 {
                        let a = img.at([x, y]);
                        let b = later.at([x, y]);
                        drift = drift.max((a[0] - b[0]).abs().max((a[1] - b[1]).abs()));
                    }
                }
                assert!(drift < 1e-4, "Ice preset drifted over time: {drift}");
            }
            WaterPreset::Swamp => {
                assert!(
                    mean[1] > mean[2] && std > 0.005,
                    "Swamp signature mismatch: mean {mean:?}, std {std}"
                );
            }
        }
    }
}

#[test]
fn all_presets_render_on_extended_tier() {
    if let Some(g) = gpu() {
        verify_all_presets(&g);
    }
}

#[test]
fn all_presets_render_on_basic_tier() {
    if let Some(g) = floor_gpu() {
        verify_all_presets(&g);
    }
}

#[test]
fn stylized_water_patterns_are_invariant_under_move_origin() {
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Off);
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    r.scene
        .set_water_medium(Some(WaterMedium::synthwave(surface, bounds)))
        .unwrap();
    look_down(&mut r, 3.0, Vec3::ZERO);
    r.render(0);
    let before = r.read(Target::Composite);

    let shift = Vec3::new(37.5, 0.0, -21.25);
    r.move_origin(shift);
    look_down(&mut r, 3.0, shift);
    // Render at the same frame timestamp so procedural drift does not advance.
    r.render(0);
    let after = r.read(Target::Composite);

    let mut max_err = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut count = 0usize;
    for y in 24..105 {
        for x in 24..105 {
            let a = before.at([x, y]);
            let b = after.at([x, y]);
            for c in 0..3 {
                let d = (a[c] - b[c]).abs();
                max_err = max_err.max(d);
                sq_err += f64::from(d) * f64::from(d);
                count += 1;
            }
        }
    }
    let rms = (sq_err / count as f64).sqrt();
    assert!(
        rms < 0.001 && max_err < 0.005,
        "stylized water shifted across move_origin: rms {rms}, max_err {max_err}"
    );
}

#[test]
fn invalid_style_is_rejected_and_live_preset_switch_updates_taa() {
    use sgl_3d::{ViewFrame, ViewOutput};
    let Some(g) = gpu() else { return };
    let (mut r, surface) = flat_basin(&g, Antialiasing::Taa);
    let bounds = [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)];
    look_down(&mut r, 3.0, Vec3::ZERO);

    let cel = WaterMedium::cel_shaded(surface, bounds);
    let lava = WaterMedium::lava(surface, bounds);
    let realistic = WaterMedium::realistic(surface, bounds);
    r.scene.set_water_medium(Some(cel)).unwrap();

    // Reject invalid style without mutating live basin.
    let mut bad = cel;
    bad.style.surface_caustics = f32::NAN;
    assert!(matches!(
        r.scene.set_water_medium(Some(bad)),
        Err(SceneError::InvalidWaterMedium)
    ));
    assert_eq!(r.scene.water_medium(), Some(cel));

    let mask = |r: &Rig| r.read(Target::TemporalComposition).at(CENTER)[0];

    // Settle TAA on CelShaded; unchanged frames keep TemporalComposition clear.
    r.render(0);
    r.render(1);
    assert_eq!(mask(&r), 0.0, "steady CelShaded should not mark T&C");

    // Planning pass with a different preset must not commit or invalidate history.
    r.scene.set_water_medium(Some(lava)).unwrap();
    {
        let view = &mut r.views[0];
        let _ = r.renderer.compile(
            &g.device,
            &g.queue,
            &mut r.scene,
            &mut [ViewFrame {
                view: &mut view.view,
                input: &view.input,
                settings: &view.settings,
                output: ViewOutput::Texture(&view.output.0),
                timing: None,
            }],
        );
    }
    r.scene.set_water_medium(Some(cel)).unwrap();
    r.render(2);
    assert_eq!(
        mask(&r),
        0.0,
        "planning pass with Lava must not alter committed CelShaded style"
    );

    // Abandoned render (no finish_frame) with Lava must not commit Lava.
    r.scene.set_water_medium(Some(lava)).unwrap();
    {
        let view = &mut r.views[0];
        let mut encoder = g.device.create_command_encoder(&Default::default());
        r.renderer.render(
            &g.device,
            &g.queue,
            &mut encoder,
            &mut r.scene,
            &mut [ViewFrame {
                view: &mut view.view,
                input: &view.input,
                settings: &view.settings,
                output: ViewOutput::Texture(&view.output.0),
                timing: None,
            }],
        );
        g.queue.submit([encoder.finish()]);
    }
    r.scene.set_water_medium(Some(cel)).unwrap();
    r.render(3);
    assert_eq!(
        mask(&r),
        0.0,
        "abandoned Lava render must not alter committed CelShaded style"
    );

    // Committed switch to Lava marks TemporalComposition = 1 on the changed frame...
    r.scene.set_water_medium(Some(lava)).unwrap();
    r.render(4);
    assert!(
        mask(&r) > 0.99,
        "committed CelShaded -> Lava switch must mark TemporalComposition: {}",
        mask(&r)
    );
    // ...and clears on the subsequent unchanged Lava frame.
    r.render(5);
    assert_eq!(
        mask(&r),
        0.0,
        "unchanged frame after Lava commit should clear TemporalComposition"
    );

    // Committed switch from stylized back to realistic (fast path) also marks T&C once.
    r.scene.set_water_medium(Some(realistic)).unwrap();
    r.render(6);
    assert!(
        mask(&r) > 0.99,
        "committed Lava -> Realistic switch must mark TemporalComposition: {}",
        mask(&r)
    );
    r.render(7);
    assert_eq!(
        mask(&r),
        0.0,
        "unchanged frame after Realistic commit should clear TemporalComposition"
    );
}
