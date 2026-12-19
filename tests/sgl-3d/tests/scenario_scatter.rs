//! Static placements observed through the public frame, including history and ray identity.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::{Pose, View},
    rig::{Gpu, Rig, Shape, floor_gpu, gpu},
};
use sgl_3d::{
    diagnostics::DiagnosticTarget as T,
    glam::{Mat4, Vec2, Vec3},
    settings::Antialiasing as Aa,
    *,
};
const LENS: View = View {
    size: [128, 128],
    fov_y: std::f32::consts::FRAC_PI_2,
    near: 0.1,
};
const MID: [u32; 2] = [64, 64];

fn rig(g: &Gpu, aa: Aa) -> Rig {
    Rig::new(g, LENS, aa, 0.)
}
fn card(r: &mut Rig) -> AssetIds {
    r.scene
        .add_asset(
            &r.gpu.device,
            &r.gpu.queue,
            Shape::card(Vec2::splat(2.), 0., 1.).asset(0),
        )
        .unwrap()
}
fn at(x: f32, z: f32) -> ScatterInstance {
    ScatterInstance::new(Mat4::from_translation(Vec3::new(x, 0., z)))
}
fn add(r: &mut Rig, b: ScatterBatch) -> ScatterId {
    r.scene.add_scatter(&r.gpu.device, &r.gpu.queue, b).unwrap()
}
fn batch(model: ModelId) -> ScatterBatch {
    ScatterBatch::new(model, &[at(0., -4.)]).unwrap()
}
fn pixels(r: &Rig) -> usize {
    r.read(T::Depth).texels.iter().filter(|p| p[0] > 0.).count()
}

#[test]
fn scatter_fade_is_radial_and_depth_agrees_with_lighting() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    r.views[0].settings.diagnostics.capture_source_id = true;
    for split in [false, true] {
        r.views[0].settings.diagnostics.disable.fused_opaque = split;
        for (start, end, width) in [
            (5., 7., 32),
            (4., 6., 32),
            (3., 7., 27),
            (3., 5., 16),
            (1., 5., 5),
            (2., 4., 0),
            (1., 3., 0),
        ] {
            let mut b = batch(ids.model);
            b.distance_fade = Some(start..end);
            let id = add(&mut r, b);
            r.render(0);
            assert_eq!(pixels(&r), width * width, "{start}..{end}");
            assert_eq!(
                r.read(T::Composite)
                    .texels
                    .iter()
                    .filter(|p| p[0] > 0.5)
                    .count(),
                width * width
            );
            if width > 0 {
                assert_eq!(r.read(T::SourceId).at(MID)[..2], [0., 0.]);
                assert_eq!(r.read(T::Motion).at(MID)[3], 1.);
            }
            r.scene.remove_scatter(id).unwrap();
        }
    }
    // Both pivots lie five metres from the eye. Widths are 12.8 and 16 pixels.
    let mut b = ScatterBatch::new(ids.model, &[at(0., -5.), at(3., -4.)]).unwrap();
    b.distance_fade = Some(4.0..6.0);
    add(&mut r, b);
    r.render(1);
    assert_eq!(pixels(&r), 12 * 12 + 16 * 16);
}

#[test]
fn scatter_skips_two_indices_in_a_mixed_model() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let mut asset = Shape::card(Vec2::splat(2.), 0., 1.).asset(0);
    let mut empty = Shape::card(Vec2::splat(4.), 0., 1.)
        .asset(0)
        .meshes
        .remove(0);
    empty.indices.truncate(2);
    asset.meshes.push(empty);
    let ids = r.scene.add_asset(&g.device, &g.queue, asset).unwrap();
    let mut b = batch(ids.model);
    b.casts_shadows = true;
    add(&mut r, b);
    r.render(0);
    assert_eq!(pixels(&r), 32 * 32);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        r.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances,
        (1, 2)
    );
}

#[test]
fn scatter_sparse_pivots_keep_local_precision_across_rebase() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    add(
        &mut r,
        ScatterBatch::new(ids.model, &[at(1., -4.), at(100_000_000., -4.)]).unwrap(),
    );
    for frame in 0..2 {
        if frame == 1 {
            r.move_origin(Vec3::X);
        }
        r.render(frame);
        let depth = r.read(T::Depth);
        assert!(depth.at([95, 64])[0] > 0.);
        assert_eq!(depth.at([63, 64])[0], 0.);
        assert_eq!(r.read(T::Motion).at([80, 64]), [0., 0., 0., 1.]);
    }
    // Rebase directly to 100,000,001 m (100M then 1 m on a fresh scene): the
    // second pivot must land at X = -1, not collapse onto X = 0.
    let mut far = rig(&g, Aa::Off);
    let ids = card(&mut far);
    add(
        &mut far,
        ScatterBatch::new(ids.model, &[at(1., -4.), at(100_000_000., -4.)]).unwrap(),
    );
    far.scene
        .move_origin(&g.device, &g.queue, Vec3::X * 100_000_000.)
        .unwrap();
    far.scene.move_origin(&g.device, &g.queue, Vec3::X).unwrap();
    far.render(0);
    let depth = far.read(T::Depth);
    assert!(depth.at([32, 64])[0] > 0.);
    assert_eq!(depth.at([65, 64])[0], 0.);
    // Pivots 0 and 1024 sharing anchor 512, rebased by 1024 then +eps (2^-17):
    // with fade 0..eps and eye at 0, the second pivot at -eps is rejected (0
    // triangles), whereas collapsing to 0 would admit it. Then rebase by -2*eps
    // (total 1024 - eps) with eye at 5*eps and fade 0..6*eps: true distance is
    // 4*eps so the chunk and pivot must be admitted (2 triangles).
    let eps = 2.0f32.powi(-17);
    let mut split = rig(&g, Aa::Off);
    let ids = card(&mut split);
    split.views[0].settings.diagnostics.disable.culling = true;
    let mut b_out = ScatterBatch::new(ids.model, &[at(0., 0.), at(1024., 0.)]).unwrap();
    b_out.distance_fade = Some(0.0..eps);
    add(&mut split, b_out);
    split
        .scene
        .move_origin(&g.device, &g.queue, Vec3::X * 1024.)
        .unwrap();
    split
        .scene
        .move_origin(&g.device, &g.queue, Vec3::X * eps)
        .unwrap();
    split.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        split.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        0
    );
    let mut split_in = rig(&g, Aa::Off);
    let ids = card(&mut split_in);
    split_in.views[0].settings.diagnostics.disable.culling = true;
    let mut b_in = ScatterBatch::new(ids.model, &[at(0., 0.), at(1024., 0.)]).unwrap();
    b_in.distance_fade = Some(0.0..6. * eps);
    add(&mut split_in, b_in);
    split_in
        .scene
        .move_origin(&g.device, &g.queue, Vec3::X * 1024.)
        .unwrap();
    split_in
        .scene
        .move_origin(&g.device, &g.queue, Vec3::X * (-eps))
        .unwrap();
    split_in.views[0].input.camera.eye = Vec3::X * (5. * eps);
    split_in.views[0].input.camera.view =
        Mat4::from_translation(-split_in.views[0].input.camera.eye);
    split_in.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        split_in.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        2
    );
    // Double-rounding guard: pivots 0, 1.5 rebased by -2^24, eye 2^24, fade 0..1
    // must admit only the first placement (2 triangles), not both (4).
    let mut dbl = rig(&g, Aa::Off);
    let ids = card(&mut dbl);
    dbl.views[0].settings.diagnostics.disable.culling = true;
    let mut b_dbl = ScatterBatch::new(ids.model, &[at(0., 0.), at(1.5, 0.)]).unwrap();
    b_dbl.distance_fade = Some(0.0..1.0);
    add(&mut dbl, b_dbl);
    let big = (1u32 << 24) as f32;
    dbl.scene
        .move_origin(&g.device, &g.queue, Vec3::X * (-big))
        .unwrap();
    dbl.views[0].input.camera.eye = Vec3::X * big;
    dbl.views[0].input.camera.view = Mat4::from_translation(-dbl.views[0].input.camera.eye);
    dbl.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        dbl.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        2
    );
    // Sub-f64-ULP rebase: pivots 0, 1024 rebased by 2^-60, eye 0, fade 0..2^-60
    // must preserve the shift and reject both placements (0 triangles).
    let mut tiny_shift = rig(&g, Aa::Off);
    let ids = card(&mut tiny_shift);
    tiny_shift.views[0].settings.diagnostics.disable.culling = true;
    let shift = 2.0f32.powi(-60);
    let mut b_tiny = ScatterBatch::new(ids.model, &[at(0., 0.), at(1024., 0.)]).unwrap();
    b_tiny.distance_fade = Some(0.0..shift);
    add(&mut tiny_shift, b_tiny);
    tiny_shift
        .scene
        .move_origin(&g.device, &g.queue, Vec3::X * shift)
        .unwrap();
    tiny_shift.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        tiny_shift.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        0
    );
}

#[test]
fn scatter_only_caustic_receiver_gets_underwater_attenuation() {
    use wgpu::util::DeviceExt;
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    let id = ids.materials[0];
    let mut m = r.scene.material(id).unwrap();
    m.unlit = false;
    m.specular = 0.;
    m.roughness = 1.;
    r.scene.set_material(&g.queue, id, m).unwrap();
    add(
        &mut r,
        ScatterBatch::new(
            ids.model,
            &[ScatterInstance::new(Mat4::from_rotation_x(
                -std::f32::consts::FRAC_PI_2,
            ))],
        )
        .unwrap(),
    );
    let eye = Vec3::Y * 2.;
    r.views[0].input.camera = Camera {
        eye,
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, -Vec3::Z),
        projection: perspective(1., 1., 0.1),
    };
    r.views[0].input.directional_lights[0] = Some(DirectionalLight {
        direction: -Vec3::Y,
        ..Default::default()
    });
    let texture = g.device.create_texture_with_data(
        &g.queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        Default::default(),
        &[0; 64],
    );
    let field = r
        .scene
        .add_shader_resource(ShaderResource::Texture2d(texture))
        .unwrap();
    let mut c = WaterCaustics::new(field, id, Vec3::new(-4., 2., -4.), 8., [1., 2.001]);
    c.attenuation_distance = 2.;
    c.attenuation_color = [0.5, 1., 1.];
    r.scene.set_water_caustics(Some(c)).unwrap();
    r.views[0].settings.water_caustics = settings::CausticsQuality::High;
    r.render(0);
    let [red, green, ..] = r.read(T::Composite).at(MID);
    assert!(
        green > 0. && (red / green - 0.5).abs() < 0.005,
        "{red} {green}"
    );
}

#[test]
fn scatter_affine_parity_and_no_ray_receiver_alias() {
    let Some(g) = floor_gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    let mut pose = Mat4::from_translation(Vec3::new(0., 0., -4.))
        * Mat4::from_scale(Vec3::new(-1.5, 0.75, 1.));
    pose.y_axis.x = 0.25;
    pose.x_axis.z = 0.5;
    let ordinary = r
        .scene
        .add_instance(
            &g.device,
            &g.queue,
            InstanceState {
                pose,
                ..InstanceState::new(ids.model)
            },
            Mobility::Static,
        )
        .unwrap();
    r.views[0].settings.diagnostics.capture_source_id = true;
    r.render(0);
    assert!(r.read(T::SourceId).at(MID)[0] > 0.);
    let expected = [T::Depth, T::Normal, T::Composite, T::Motion].map(|t| r.read(t));
    r.scene.remove_instance(ordinary).unwrap();
    let mut data = vec![at(-20., -5.); 128];
    data.push(ScatterInstance::new(pose));
    add(&mut r, ScatterBatch::new(ids.model, &data).unwrap());
    r.views[0].input.camera_cut = true;
    r.render(1);
    // Intersect an independent camera ray with the transformed card's
    // plane. Compare its reciprocal depth and world normal before parity.
    let m = pose.as_dmat4();
    let n = m
        .inverse()
        .transpose()
        .transform_vector3(glam::DVec3::Z)
        .normalize();
    let ray = glam::DVec3::new(4.5 / 64., -0.5 / 64., -1.);
    let z = n.dot(m.w_axis.truncate()) / n.dot(ray);
    let sample = [68, 64];
    assert!((r.read(T::Depth).at(sample)[0] as f64 - 0.1 / z).abs() < 1e-6);
    let [x, y, ..] = r.read(T::Normal).at(sample);
    let actual = Vec3::new(x, y, 1. - x.abs() - y.abs()).normalize();
    assert!(actual.distance(n.as_vec3()) < 0.002, "{actual:?} {n:?}");

    for (target, image) in [T::Depth, T::Normal, T::Composite, T::Motion]
        .into_iter()
        .zip(expected)
    {
        let actual = r.read(target);
        assert!(
            actual
                .texels
                .iter()
                .zip(image.texels)
                .all(|(a, b)| a.iter().zip(b).all(|(x, y)| (*x - y).abs() < 0.001)),
            "{target:?}"
        );
    }
    assert_eq!(r.read(T::SourceId).at(MID)[..2], [0., 0.]);
}

#[test]
fn scatter_visibility_and_lod_change_without_duplicate_draws() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    let mut asset = Shape::card(Vec2::splat(2.), 0., 1.).asset(0);
    asset.meshes[0].indices.truncate(3);
    let low = r.scene.add_asset(&g.device, &g.queue, asset).unwrap().model;
    add(&mut r, batch(ids.model));
    let mut v = r.scene.material(ids.materials[0]).unwrap();
    v.visibility_group = 2;
    r.scene.set_material(&g.queue, ids.materials[0], v).unwrap();
    for (frame, error, mask, triangles) in [(0, 2., 2, 2), (1, 0., 2, 1), (2, 0., 1, 0)] {
        r.scene
            .set_mesh_lods(
                ids.model,
                0,
                vec![lod::MeshLod {
                    model: low,
                    mesh: 0,
                    max_error: error,
                }],
            )
            .unwrap();
        r.views[0].input.visibility_mask = mask;
        r.render(frame);
        g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(
            r.views[0]
                .view
                .geometry_stats(&g.device)
                .unwrap()
                .static_instances
                .1,
            triangles
        );
        assert_eq!(
            r.views[0]
                .view
                .geometry_stats_for_model(&g.device, &r.scene, ids.model)
                .unwrap()
                .unwrap()
                .1,
            triangles
        );
    }
}

#[test]
fn scatter_origin_and_retry_preserve_motion() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    let mut b = batch(ids.model);
    b.distance_fade = Some(3.0..5.0);
    add(&mut r, b);
    r.render(0);
    r.move_origin(Vec3::new(12., -8., 4.));
    r.look(Pose::at(Vec3::Z));
    r.render_unsubmitted(1);
    r.look(Pose::at(Vec3::ZERO));
    r.render(2);
    assert_eq!(pixels(&r), 256);
    assert_eq!(r.read(T::Motion).at([69, 64]), [0., 0., 0., 1.]);
    r.look(Pose::at(-Vec3::Z));
    r.render(3);
    let motion = r.read(T::Motion).at([72, 64]);
    // Current depth 3 and scale 1. Previous depth 4 and scale 1/2.
    assert!(
        (motion[0] - 8.5 / 128. * (1. - 3. / 8.)).abs() < 0.0001,
        "{motion:?}"
    );
    r.views[0].input.camera_cut = true;
    r.look(Pose::at(Vec3::ZERO));
    r.render(4);
    assert_eq!(r.read(T::Motion).at([69, 64]), [0., 0., 0., 1.]);
}

#[test]
fn scatter_departures_survive_submission_edits() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Taa);
    let ids = card(&mut r);
    let id = add(&mut r, batch(ids.model));
    r.render(0);
    r.render_then(1, |r| r.scene.remove_scatter(id).unwrap());
    r.render(2);
    assert_eq!(pixels(&r), 0);
    assert_eq!(r.read(T::TemporalComposition).at(MID)[0], 1.);
    r.render(3);
    assert!(
        r.views[0]
            .view
            .diagnostic_target(T::TemporalComposition)
            .is_none()
            || r.read(T::TemporalComposition).at(MID)[0] == 0.
    );
}

fn wind(r: &mut Rig, offset: f32) -> AssetIds {
    let ids = card(r);
    let g = &r.gpu;
    let mut mesh = Shape::card(Vec2::splat(2.), 0., 1.)
        .asset(0)
        .meshes
        .pop()
        .unwrap();
    for v in &mut mesh.vertices {
        v.position[0] += offset;
    }
    let model = PreparedModel::with_shader_data(
        vec![ModelMesh {
            vertices: mesh.vertices,
            indices: mesh.indices,
            material: ids.materials[0],
            deformation: Default::default(),
        }],
        vec![vec![[0.25, 0., 0., 0.]; 4]],
    )
    .unwrap();
    r.scene
        .set_model(&g.device, &g.queue, ids.model, model)
        .unwrap();
    let shader = r
        .scene
        .add_shader(ShaderSource {
            label: "wind".into(),
            wgsl: r#"
struct ShaderParams { shift:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {
 var o=v;
 o.position.x+=v.shader_data.x+c.instance.x+c.time+p.shift.x;
 o.custom.x=v.shader_data.x;
 return o;
}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var o=s;
 o.base_color=vec4(c.instance.y,c.custom.x,c.instance.z,c.instance.w);
 return o;
}"#
            .into(),
        })
        .unwrap();
    let mut m = r.scene.material(ids.materials[0]).unwrap();
    m.shader = Some(MaterialShader {
        shader,
        displacement_bound: 4.,
    });
    m.alpha = AlphaMode::Mask { cutoff: 0.5 };
    r.scene.set_material(&g.queue, ids.materials[0], m).unwrap();
    ids
}

#[test]
fn scatter_motion_tracks_camera_fade_and_wind() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = wind(&mut r, 0.);
    let mut p = at(0., -4.);
    p.shader_data = [-0.25, 0.75, 0.5, 1.];
    let mut b = ScatterBatch::new(ids.model, &[p]).unwrap();
    b.distance_fade = Some(3.0..5.0);
    add(&mut r, b);
    r.render(0);
    assert_eq!(pixels(&r), 256);
    assert_eq!(r.read(T::Composite).at(MID)[..3], [0.75, 0.25, 0.5]);
    r.look(Pose::at(-Vec3::Z));
    r.render(30);
    let motion = r.read(T::Motion).at([72, 64]);
    let previous_x = (8.5 * 3. / 64. - 0.5) * 0.5;
    assert!(
        (motion[0] - (8.5 / 128. - previous_x / 8.)).abs() < 0.0001,
        "{motion:?}"
    );
    assert!(
        (motion[1] - (0.5 / 128.) * (1. - 3. / 8.)).abs() < 0.0001,
        "{motion:?}"
    );
}

#[test]
fn scatter_partial_chunks_keep_placement_colour_and_mask_after_rebind() {
    let Some(g) = floor_gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = wind(&mut r, 0.);
    let center = |i: u32| [8 + 7 * (i % 17), 10 + 12 * (i / 17)];
    let data: Vec<_> = (0..129)
        .map(|n| {
            let i = n * 97 % 129;
            let [x, y] = center(i);
            let mut pose = Mat4::from_translation(Vec3::new(
                (x as f32 - 64.) / 16.,
                (64. - y as f32) / 16.,
                -4.,
            )) * Mat4::from_scale(Vec3::splat(0.125));
            if i.is_multiple_of(4) {
                pose.x_axis.x *= -1.;
            }
            ScatterInstance {
                pose,
                shader_data: [-0.25, i as f32 / 128., 0.5, if i == 17 { 0. } else { 1. }],
            }
        })
        .collect();
    add(&mut r, ScatterBatch::new(ids.model, &data).unwrap());
    for split in [false, true] {
        let mut material = r.scene.material(ids.materials[0]).unwrap();
        material.roughness = if split { 0.3 } else { 0.7 };
        r.scene
            .set_material(&g.queue, ids.materials[0], material)
            .unwrap();
        r.views[0].settings.diagnostics.disable.fused_opaque = split;
        r.render(0);
        let image = r.read(T::Composite);
        assert_eq!(pixels(&r), 128 * 16);
        for i in 0..129 {
            let c = image.at(center(i));
            if i == 17 {
                assert_eq!(c[..3], [0.; 3]);
            } else {
                assert_eq!(c[..3], [i as f32 / 128., 0.25, 0.5], "{i}");
            }
        }
    }
}

#[test]
fn scatter_displacement_reaches_inside_frustum_from_offset_pivot() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = wind(&mut r, 1.5);
    // The pivot is outside the right plane. Rest x spans 5..7, displaced x spans 2..4.
    let mut p = at(4.5, -4.);
    p.shader_data = [-3.25, 1., 0., 1.];
    add(&mut r, ScatterBatch::new(ids.model, &[p]).unwrap());
    r.render(0);
    assert_eq!(pixels(&r), 32 * 32);
    assert_eq!(r.read(T::Composite).at([112, 64])[0], 1.);
}

#[test]
fn scatter_composition_follows_material_changes() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Taa);
    let ids = card(&mut r);
    let mut b = batch(ids.model);
    b.distance_fade = Some(3.0..5.0);
    add(&mut r, b);
    r.render(0);
    let mut m = r.scene.material(ids.materials[0]).unwrap();
    m.base = [0.125, 0.25, 0.75, 1.];
    r.scene.set_material(&g.queue, ids.materials[0], m).unwrap();
    r.render(1);
    assert_eq!(r.read(T::TemporalComposition).at(MID)[0], 1.);
    assert_eq!(r.read(T::Composite).at(MID)[..3], [0.125, 0.25, 0.75]);
    r.look(Pose::at(Vec3::Z * 0.1));
    r.render(2);
    assert!(
        r.views[0]
            .view
            .diagnostic_target(T::TemporalComposition)
            .is_none()
            || r.read(T::TemporalComposition).at(MID)[0] == 0.
    );
}

#[test]
fn scatter_wind_marks_only_covered_pixels_after_appearance_retires() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Taa);
    let ids = wind(&mut r, 0.);
    let mut p = at(0., -4.);
    p.shader_data = [-0.25, 1., 0., 1.];
    add(&mut r, ScatterBatch::new(ids.model, &[p]).unwrap());
    r.render(0);
    r.render(1);
    r.render(2);
    let mark = r.read(T::TemporalComposition);
    assert_eq!(mark.at(MID)[0], 1.);
    assert_eq!(mark.at([40, 64])[0], 0.);
}

#[test]
fn scatter_local_faces_erase_departed_casters() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    let mut receiver = Shape::card(Vec2::splat(12.), 0., 1.).asset(0);
    receiver.materials[0].unlit = false;
    r.add_model(receiver, Pose::at(-6. * Vec3::Z));
    r.scene
        .add_light(
            &g.device,
            &g.queue,
            Light {
                position: Vec3::new(2., 0., -2.),
                range: 12.,
                intensity: 50.,
                casts_shadow: true,
                ..Default::default()
            },
        )
        .unwrap();
    // The line from (2,0,-2) to (-2,0,-6) crosses the caster centre.
    let sample = |r: &Rig| r.read(T::Composite).at([43, 64])[0];
    let off = add(&mut r, batch(ids.model));
    r.render(0);
    let lit = sample(&r);
    assert!(lit > 0.01, "{lit}");
    r.scene.remove_scatter(off).unwrap();
    let mut b = batch(ids.model);
    b.casts_shadows = true;
    let id = add(&mut r, b);
    r.render(1);
    assert!(sample(&r) < 0.1 * lit, "{} vs {lit}", sample(&r));
    r.scene.remove_scatter(id).unwrap();
    r.render(2);
    assert!((sample(&r) - lit).abs() < 0.01 * lit);
}

#[test]
fn scatter_masked_casters_follow_wind_and_camera_fade() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = wind(&mut r, 0.);
    let mut receiver = Shape::card(Vec2::splat(12.), 0., 1.).asset(0);
    receiver.materials[0].unlit = false;
    r.add_model(receiver, Pose::at(-6. * Vec3::Z));
    let mut p = at(0., -4.);
    p.shader_data = [-0.25, 1., 0., 1.];
    let mut b = ScatterBatch::new(ids.model, &[p]).unwrap();
    b.distance_fade = Some(4.0..5.0);
    b.casts_shadows = true;
    add(&mut r, b);
    r.views[0].input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(-1., 0., -1.).normalize(),
        angular_diameter: 0.,
        illuminance: 6.,
        color: [1.; 3],
        shadow: Some(DirectionalShadow {
            distance: 12.,
            cascades: 1,
        }),
        ..Default::default()
    });
    // The sunlight crosses the pivot en route to the receiver at x=-2.
    r.render(0);
    let dark = r.read(T::Composite).at([43, 64])[0];
    r.render(120);
    let lit = r.read(T::Composite).at([43, 64])[0];
    assert!(lit > 0.3 && dark < lit * 0.1, "wind {dark} to {lit}");
    r.views[0].input.directional_lights[0] = None;
    r.scene
        .add_light(
            &g.device,
            &g.queue,
            Light {
                position: Vec3::new(2., 0., -2.),
                range: 12.,
                intensity: 50.,
                casts_shadow: true,
                ..Default::default()
            },
        )
        .unwrap();
    r.render(0);
    let dark = r.read(T::Composite).at([43, 64])[0];
    r.look(Pose::at(Vec3::Z));
    r.render(0);
    let lit = r.read(T::Composite).at([46, 64])[0];
    assert!(lit > 0.01 && dark < lit * 0.1, "fade {dark} to {lit}");
}

#[test]
fn scatter_views_keep_independent_eyes_after_skip_and_resize() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    let mut b = batch(ids.model);
    b.distance_fade = Some(3.0..5.0);
    add(&mut r, b);
    let other = r.add_view(LENS, Aa::Off);
    r.look_view(
        other,
        Pose {
            position: -7. * Vec3::Z,
            yaw: std::f32::consts::PI,
        },
    );
    let count = |r: &Rig, v| {
        r.read_view(v, T::Depth)
            .texels
            .iter()
            .filter(|p| p[0] > 0.)
            .count()
    };
    for (frame, order) in [[0, other], [other, 0]].iter().enumerate() {
        r.render_order(frame as u32, order);
        assert_eq!([count(&r, 0), count(&r, other)], [256, 42 * 42]);
    }
    r.look(Pose::at(Vec3::Z));
    r.render_order(2, &[0]);
    assert_eq!(pixels(&r), 0);
    r.views[other].lens.size = [96, 96];
    r.look_view(other, Pose::at(Vec3::ZERO));
    r.render_order(3, &[other]);
    assert_eq!(count(&r, other), 12 * 12);
    assert_eq!(r.read_view(other, T::Motion).at([52, 48]), [0., 0., 0., 1.]);
}

#[test]
fn scatter_planar_reflections_use_the_reflected_eye_in_both_orders() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let plane = -4. * Vec3::Z;
    let reflector = r
        .scene
        .add_planar_reflector(PlanarReflector::new(plane, Vec3::Z))
        .unwrap();
    let (_, mat) = r.add_emissive(Vec2::splat(8.), [0.; 3], Pose::at(plane));
    let mut m = r.scene.material(mat).unwrap();
    m.base = [1.; 4];
    m.metallic = 1.;
    m.roughness = 0.;
    m.unlit = false;
    m.double_sided = false;
    m.planar_reflector = Some(reflector);
    r.scene.set_material(&g.queue, mat, m).unwrap();
    let ids = card(&mut r);
    let mut b = ScatterBatch::new(ids.model, &[at(0., 2.)]).unwrap();
    // Reflected distances are 10 and 11 metres. Both real eyes are close to the card.
    b.distance_fade = Some(10.0..11.0);
    add(&mut r, b);
    let other = r.add_view(LENS, Aa::Off);
    r.look_view(other, Pose::at(Vec3::Z));
    for v in &mut r.views {
        v.settings.planar_reflections = settings::PlanarReflections::Full;
    }
    for (i, order) in [&[0][..], &[other], &[0, other], &[other, 0]]
        .iter()
        .enumerate()
    {
        r.render_order(i as u32, order);
        for &v in *order {
            let c = r.read_view(v, T::Composite).at(MID)[0];
            assert!(if v == 0 { c > 0.8 } else { c < 0.01 }, "{v} {c}");
        }
    }
}

fn reflection(g: &Gpu, hardware: bool) {
    let mut r = rig(g, Aa::Off);
    let v = &mut r.views[0];
    v.settings.hardware_ray_tracing = hardware;
    v.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
    v.settings.world_space_reflections = settings::WorldSpaceReflections::All;
    let mirror = card(&mut r);
    let mut m = r.scene.material(mirror.materials[0]).unwrap();
    m.unlit = false;
    m.metallic = 1.;
    m.roughness = 0.045;
    r.scene
        .set_material(&g.queue, mirror.materials[0], m)
        .unwrap();
    add(&mut r, batch(mirror.model));
    // Only the red ordinary card should be hit, even with a white scatter card in front.
    r.add_emissive(Vec2::splat(12.), [4., 0., 0.], Pose::at(3. * Vec3::Z));
    let white = card(&mut r);
    add(
        &mut r,
        ScatterBatch::new(white.model, &[at(0., 1.)]).unwrap(),
    );
    r.render(0);
    if hardware {
        assert!(
            r.renderer
                .ray_tracing_in_effect(&r.views[0].settings, &r.scene)
        );
    }
    let c = r.read(T::Composite);
    assert!(c.texels.iter().flatten().all(|v| v.is_finite()));
    let p = c.at(MID);
    assert!(p[0] > 2. && p[1] < 0.01, "{p:?}");
}

#[test]
fn scatter_portable_reflection_hits_the_ordinary_surface() {
    if let Some(g) = gpu() {
        reflection(&g, false);
    }
}
#[test]
fn scatter_hardware_reflection_hits_the_ordinary_surface() {
    if let Some(g) = scenario::rig::ray_gpu()
        && g.device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        reflection(&g, true);
    }
}

#[test]
fn scatter_distinct_batches_rebind_shader_fields() {
    use wgpu::util::DeviceExt;
    let Some(g) = floor_gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let fields = [0.25f32, 0.75].map(|value| {
        let buffer = g
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[value; 4]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        r.scene
            .add_shader_resource(ShaderResource::Buffer(buffer))
            .unwrap()
    });
    let ids = card(&mut r);
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "batch colour".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var o=s;
 o.base_color=vec4(shader_input_0(0u).x,c.instance.x,0.,1.);
 return o;
}"#
                .into(),
            }
            .with_resources([fields[0]]),
        )
        .unwrap();
    let mut m = r.scene.material(ids.materials[0]).unwrap();
    m.shader = Some(MaterialShader {
        shader,
        displacement_bound: 0.,
    });
    r.scene.set_material(&g.queue, ids.materials[0], m).unwrap();
    for (x, value) in [(-1.5, 0.5), (1.5, 1.)] {
        let mut p = at(x, -4.);
        p.shader_data[0] = value;
        add(&mut r, ScatterBatch::new(ids.model, &[p]).unwrap());
    }
    for (frame, index) in [0, 1, 0].into_iter().enumerate() {
        r.scene
            .set_shader_resources(shader, &[fields[index]])
            .unwrap();
        r.render(frame as u32);
        let image = r.read(T::Composite);
        let red = [0.25, 0.75][index];
        assert_eq!(image.at([40, 64])[..2], [red, 0.5]);
        assert_eq!(image.at([88, 64])[..2], [red, 1.]);
    }
}

#[test]
fn scatter_fade_end_rejects_tiny_and_extreme_pivots() {
    let Some(g) = gpu() else { return };
    let mut r = rig(&g, Aa::Off);
    let ids = card(&mut r);
    // Disable frustum rejection so only the radial test can remove a draw.
    r.views[0].settings.diagnostics.disable.culling = true;
    for (frame, (x, end, triangles)) in [
        (2e-38, 2e-38, 0),
        (2e-38, 4e-38, 2),
        (f32::MAX, f32::MAX, 0),
        (1e30, 2e30, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let mut b = ScatterBatch::new(ids.model, &[at(x, 0.)]).unwrap();
        b.distance_fade = Some(0.0..end);
        let id = add(&mut r, b);
        r.render(frame as u32);
        g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(
            r.views[0]
                .view
                .geometry_stats(&g.device)
                .unwrap()
                .static_instances
                .1,
            triangles,
            "{x} at {end}"
        );
        r.scene.remove_scatter(id).unwrap();
    }
    // Normal fade interval N..1.5N (N = f32::MIN_POSITIVE) at midpoint 1.25N
    // must evaluate half scale (z = -2 -> depth 0.05), not full scale (0.025).
    let mut offset_asset = Shape::card(Vec2::splat(2.), 0., 1.).asset(0);
    for v in &mut offset_asset.meshes[0].vertices {
        v.position[2] -= 4.;
    }
    let offset_model = r
        .scene
        .add_asset(&g.device, &g.queue, offset_asset)
        .unwrap()
        .model;
    let n = f32::MIN_POSITIVE;
    let mut tiny = ScatterBatch::new(offset_model, &[at(1.25 * n, 0.)]).unwrap();
    tiny.distance_fade = Some(n..1.5 * n);
    let tiny_id = add(&mut r, tiny);
    r.render(4);
    let depth = r.read(T::Depth).at(MID)[0];
    assert!(
        (depth - 0.05).abs() < 1e-3,
        "expected half-scale depth 0.05, got {depth}"
    );
    r.scene.remove_scatter(tiny_id).unwrap();
    // Subnormal component difference (1.75N - N = 0.75N) paired with Y = N
    // gives radial distance 1.25N; lifting before subtraction avoids FTZ flush.
    let mut subdiff = ScatterBatch::new(
        offset_model,
        &[ScatterInstance::new(Mat4::from_translation(Vec3::new(
            1.75 * n,
            n,
            0.,
        )))],
    )
    .unwrap();
    subdiff.distance_fade = Some(n..1.5 * n);
    let subdiff_id = add(&mut r, subdiff);
    r.views[0].input.camera.eye = Vec3::new(n, 0., 0.);
    r.views[0].input.camera.view = Mat4::from_translation(-r.views[0].input.camera.eye);
    r.render(5);
    let depth = r.read(T::Depth).at(MID)[0];
    assert!(
        (depth - 0.05).abs() < 1e-3,
        "expected half-scale depth 0.05 on subnormal component diff, got {depth}"
    );
    r.scene.remove_scatter(subdiff_id).unwrap();
    // Subnormal total distance 0.75N (pivot 1.75N, eye N) with fade 0..1.5N
    // must keep lifted precision through smoothstep (half scale -> depth 0.05).
    let mut subdist = ScatterBatch::new(offset_model, &[at(1.75 * n, 0.)]).unwrap();
    subdist.distance_fade = Some(0.0..1.5 * n);
    add(&mut r, subdist);
    r.render(6);
    let depth = r.read(T::Depth).at(MID)[0];
    assert!(
        (depth - 0.05).abs() < 1e-3,
        "expected half-scale depth 0.05 on subnormal total distance, got {depth}"
    );
    // Pivots N and 2.5N with eye N and fade 0..1.5N must admit only the first
    // placement (2 triangles), never flushing ±0.75N offsets to zero.
    let mut pair_rig = rig(&g, Aa::Off);
    let pair_ids = card(&mut pair_rig);
    pair_rig.views[0].settings.diagnostics.disable.culling = true;
    let mut pair_batch = ScatterBatch::new(pair_ids.model, &[at(n, 0.), at(2.5 * n, 0.)]).unwrap();
    pair_batch.distance_fade = Some(0.0..1.5 * n);
    add(&mut pair_rig, pair_batch);
    pair_rig.views[0].input.camera.eye = Vec3::X * n;
    pair_rig.views[0].input.camera.view =
        Mat4::from_translation(-pair_rig.views[0].input.camera.eye);
    pair_rig.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        pair_rig.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        2
    );
    // Pivots 1, 1023 with successive X shifts 2^-24 and -2^-25 + 2^-49 must
    // reconstruct the first placement at 1 - 2^-24 (distance 2^-24 from eye 1),
    // rejecting both placements for fade 0..2^-24.
    let mut step_rig = rig(&g, Aa::Off);
    let step_ids = card(&mut step_rig);
    step_rig.views[0].settings.diagnostics.disable.culling = true;
    let mut step_batch = ScatterBatch::new(step_ids.model, &[at(1., 0.), at(1023., 0.)]).unwrap();
    step_batch.distance_fade = Some(0.0..2f32.powi(-24));
    add(&mut step_rig, step_batch);
    step_rig.move_origin(Vec3::X * 2f32.powi(-24));
    step_rig.move_origin(Vec3::X * (-2f32.powi(-25) + 2f32.powi(-49)));
    step_rig.views[0].input.camera.eye = Vec3::X;
    step_rig.views[0].input.camera.view =
        Mat4::from_translation(-step_rig.views[0].input.camera.eye);
    step_rig.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        step_rig.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        0
    );
    // Moving origin by 2^-60, installing pivots 0 and 1024, then moving back by
    // -2^-60 must place the first pivot at +2^-60 and reject it for fade 0..2^-60.
    let mut pre_rig = rig(&g, Aa::Off);
    let pre_ids = card(&mut pre_rig);
    pre_rig.views[0].settings.diagnostics.disable.culling = true;
    pre_rig.move_origin(Vec3::X * 2f32.powi(-60));
    let mut pre_batch = ScatterBatch::new(pre_ids.model, &[at(0., 0.), at(1024., 0.)]).unwrap();
    pre_batch.distance_fade = Some(0.0..2f32.powi(-60));
    add(&mut pre_rig, pre_batch);
    pre_rig.move_origin(Vec3::X * -2f32.powi(-60));
    pre_rig.views[0].input.camera.eye = Vec3::ZERO;
    pre_rig.views[0].input.camera.view = Mat4::IDENTITY;
    pre_rig.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        pre_rig.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        0
    );
    // Pivot 1.5N rebased by N becomes subnormal 0.5N; eye 1.5N with fade
    // 0..1.25N must admit it at true distance N without FTZ erasure.
    let mut sub_rig = rig(&g, Aa::Off);
    let sub_ids = card(&mut sub_rig);
    sub_rig.views[0].settings.diagnostics.disable.culling = true;
    let mut sub_batch = ScatterBatch::new(sub_ids.model, &[at(1.5 * n, 0.)]).unwrap();
    sub_batch.distance_fade = Some(0.0..1.25 * n);
    add(&mut sub_rig, sub_batch);
    sub_rig.move_origin(Vec3::X * n);
    sub_rig.views[0].input.camera.eye = Vec3::X * (1.5 * n);
    sub_rig.views[0].input.camera.view = Mat4::from_translation(-sub_rig.views[0].input.camera.eye);
    sub_rig.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        sub_rig.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        2
    );
    // Exact distance 27 at pivot (10, 2, -25) with eye zero and fade
    // 27.next_down()..27 must reject the placement at its disappearance endpoint
    // without normalizing-division rounding error.
    let mut pyth_rig = rig(&g, Aa::Off);
    let pyth_ids = card(&mut pyth_rig);
    pyth_rig.views[0].settings.diagnostics.disable.culling = true;
    let mut pyth_batch = ScatterBatch::new(
        pyth_ids.model,
        &[ScatterInstance::new(Mat4::from_translation(Vec3::new(
            10., 2., -25.,
        )))],
    )
    .unwrap();
    pyth_batch.distance_fade = Some(27.0f32.next_down()..27.0);
    add(&mut pyth_rig, pyth_batch);
    pyth_rig.render(0);
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(
        pyth_rig.views[0]
            .view
            .geometry_stats(&g.device)
            .unwrap()
            .static_instances
            .1,
        0
    );
    // Rebased chunk temporal removal footprint must preserve anchor residuals
    // and outward-rounded extents so a card just past the near plane still gets
    // its temporal invalidation mark on removal.
    let near = 0.125 + 2f32.powi(-18);
    let mut fp_rig = Rig::new(&g, View { near, ..LENS }, Aa::Taa, 0.);
    let fp_ids = card(&mut fp_rig);
    let scale = Mat4::from_scale(Vec3::new(1., 1., 2f32.powi(-20)));
    let fp_batch = ScatterBatch::new(
        fp_ids.model,
        &[
            ScatterInstance::new(Mat4::from_translation(Vec3::ZERO) * scale),
            ScatterInstance::new(Mat4::from_translation(Vec3::Z * 1024.) * scale),
        ],
    )
    .unwrap();
    let fp_id = add(&mut fp_rig, fp_batch);
    fp_rig.move_origin(Vec3::Z * (0.125 + 2f32.powi(-17)));
    fp_rig.views[0].input.camera.eye = Vec3::ZERO;
    fp_rig.views[0].input.camera.view = Mat4::IDENTITY;
    fp_rig.render(0);
    assert!(
        fp_rig.read(T::Depth).at(MID)[0] > 0.,
        "rebased card must be visible past near plane"
    );
    fp_rig.scene.remove_scatter(fp_id).unwrap();
    fp_rig.render(1);
    assert_eq!(
        fp_rig.read(T::TemporalComposition).at(MID)[0],
        1.,
        "removal footprint must cover the rebased card past the near plane"
    );
    // GPU-rounded pivot + local offset (local Z = -1, pivot Z = 1, Z scale
    // 3*2^-26, shift Z = -2^-24, eye Z = 1.125, near = 0.125 + 2^-25): card
    // renders at Z = 1 - 2^-24 and must still receive a removal footprint mark.
    let mut gpr_rig = Rig::new(
        &g,
        View {
            near: 0.125 + 2f32.powi(-25),
            ..LENS
        },
        Aa::Taa,
        0.,
    );
    let mut local_z_asset = Shape::card(Vec2::splat(2.), 0., 1.).asset(0);
    for v in &mut local_z_asset.meshes[0].vertices {
        v.position[2] = -1.;
    }
    let local_z_model = gpr_rig
        .scene
        .add_asset(&g.device, &g.queue, local_z_asset)
        .unwrap()
        .model;
    let gpr_batch = ScatterBatch::new(
        local_z_model,
        &[ScatterInstance::new(
            Mat4::from_translation(Vec3::Z)
                * Mat4::from_scale(Vec3::new(1., 1., 3. * 2f32.powi(-26))),
        )],
    )
    .unwrap();
    let gpr_id = add(&mut gpr_rig, gpr_batch);
    gpr_rig.move_origin(Vec3::Z * -2f32.powi(-24));
    gpr_rig.views[0].input.camera.eye = Vec3::Z * 1.125;
    gpr_rig.views[0].input.camera.view = Mat4::from_translation(-gpr_rig.views[0].input.camera.eye);
    gpr_rig.render(0);
    assert!(
        gpr_rig.read(T::Depth).at(MID)[0] > 0.,
        "GPU-rounded pivot card must be visible past near plane"
    );
    gpr_rig.scene.remove_scatter(gpr_id).unwrap();
    // Moving origin +1 on Z after removal must preserve the submitted rounded
    // card bounds (-2^-24, distance 0.125 + 2^-24 > near) rather than shrinking
    // back to the exact pivot (+2^-26, behind near).
    gpr_rig.move_origin(Vec3::Z);
    gpr_rig.views[0].input.camera.eye = Vec3::Z * 0.125;
    gpr_rig.views[0].input.camera.view = Mat4::from_translation(-gpr_rig.views[0].input.camera.eye);
    gpr_rig.render(1);
    assert_eq!(
        gpr_rig.read(T::TemporalComposition).at(MID)[0],
        1.,
        "removal footprint must preserve submitted rounded bounds across post-removal rebase"
    );
    // Same rounded-pivot card with reversed order: render(0) -> move_origin(+Z)
    // -> remove_scatter -> render(1). Live chunk rebase must also retain Frame-0
    // submitted rounded bounds so subsequent removal still marks MID.
    let mut rev_rig = Rig::new(
        &g,
        View {
            near: 0.125 + 2f32.powi(-25),
            ..LENS
        },
        Aa::Taa,
        0.,
    );
    let mut rev_asset = Shape::card(Vec2::splat(2.), 0., 1.).asset(0);
    for v in &mut rev_asset.meshes[0].vertices {
        v.position[2] = -1.;
    }
    let rev_model = rev_rig
        .scene
        .add_asset(&g.device, &g.queue, rev_asset)
        .unwrap()
        .model;
    let rev_batch = ScatterBatch::new(
        rev_model,
        &[ScatterInstance::new(
            Mat4::from_translation(Vec3::Z)
                * Mat4::from_scale(Vec3::new(1., 1., 3. * 2f32.powi(-26))),
        )],
    )
    .unwrap();
    let rev_id = add(&mut rev_rig, rev_batch);
    rev_rig.move_origin(Vec3::Z * -2f32.powi(-24));
    rev_rig.views[0].input.camera.eye = Vec3::Z * 1.125;
    rev_rig.views[0].input.camera.view = Mat4::from_translation(-rev_rig.views[0].input.camera.eye);
    rev_rig.render(0);
    assert!(
        rev_rig.read(T::Depth).at(MID)[0] > 0.,
        "live-rebased rounded-pivot card must be visible past near plane"
    );
    rev_rig.move_origin(Vec3::Z);
    rev_rig.scene.remove_scatter(rev_id).unwrap();
    rev_rig.views[0].input.camera.eye = Vec3::Z * 0.125;
    rev_rig.views[0].input.camera.view = Mat4::from_translation(-rev_rig.views[0].input.camera.eye);
    rev_rig.render(1);
    assert_eq!(
        rev_rig.read(T::TemporalComposition).at(MID)[0],
        1.,
        "removal after live rebase must preserve Frame-0 submitted rounded bounds"
    );
    // Rebase occurring after begin_frame(0) and before finish_frame(0) must
    // still trigger a fresh snapshot on Frame 1 so moving +Z and removing
    // before Frame 2 preserves Frame 1's submitted rounded bounds at -2^-24.
    let mut mid_rig = Rig::new(
        &g,
        View {
            near: 0.125 + 2f32.powi(-25),
            ..LENS
        },
        Aa::Taa,
        0.,
    );
    let mut mid_asset = Shape::card(Vec2::splat(2.), 0., 1.).asset(0);
    for v in &mut mid_asset.meshes[0].vertices {
        v.position[2] = -1.;
    }
    let mid_model = mid_rig
        .scene
        .add_asset(&g.device, &g.queue, mid_asset)
        .unwrap()
        .model;
    let mid_batch = ScatterBatch::new(
        mid_model,
        &[ScatterInstance::new(
            Mat4::from_translation(Vec3::Z)
                * Mat4::from_scale(Vec3::new(1., 1., 3. * 2f32.powi(-26))),
        )],
    )
    .unwrap();
    let mid_id = add(&mut mid_rig, mid_batch);
    mid_rig.look(Pose::at(Vec3::Z * 1.125));
    mid_rig.render_then(0, |r| r.move_origin(-Vec3::Z * 2f32.powi(-24)));
    mid_rig.render(1);
    assert!(
        mid_rig.read(T::Depth).at(MID)[0] > 0.,
        "frame 1 rounded-pivot card must be visible past near plane"
    );
    mid_rig.move_origin(Vec3::Z);
    mid_rig.scene.remove_scatter(mid_id).unwrap();
    mid_rig.views[0].input.camera.eye = Vec3::Z * 0.125;
    mid_rig.views[0].input.camera.view = Mat4::from_translation(-mid_rig.views[0].input.camera.eye);
    mid_rig.render(2);
    assert_eq!(
        mid_rig.read(T::TemporalComposition).at(MID)[0],
        1.,
        "removal must preserve Frame-1 bounds after an in-flight Frame-0 rebase"
    );
    // Ultra-narrow fade 1..1.next_up() at pivot Z = -1.next_up(), eye Z = -2^-40
    // (true interpolation fraction 1 - 2^-17, scale ~1.75e-10) must shrink a
    // half-width 16384 card to sub-pixel width (< 0.001 px -> 0 covered pixels),
    // not quantize to 255/256 (~96 px wide).
    let mut narrow_rig = rig(&g, Aa::Off);
    let narrow_ids = card(&mut narrow_rig);
    let one_up = 1.0f32.next_up();
    let mut narrow_batch = ScatterBatch::new(
        narrow_ids.model,
        &[ScatterInstance::new(
            Mat4::from_translation(Vec3::Z * -one_up) * Mat4::from_scale(Vec3::splat(16384.)),
        )],
    )
    .unwrap();
    narrow_batch.distance_fade = Some(1.0..one_up);
    add(&mut narrow_rig, narrow_batch);
    narrow_rig.views[0].input.camera.eye = Vec3::Z * -2f32.powi(-40);
    narrow_rig.views[0].input.camera.view =
        Mat4::from_translation(-narrow_rig.views[0].input.camera.eye);
    narrow_rig.render(0);
    assert_eq!(
        pixels(&narrow_rig),
        0,
        "narrow fade near endpoint must shrink giant card to sub-pixel size"
    );
}
