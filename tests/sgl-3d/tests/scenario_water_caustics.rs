//! Isolate direct illumination on a horizontal diffuse card. Excludes
//! multi-bounce transport, cliff faces and participating media.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::{Pose, View},
    image::Image,
    rig::{Gpu, Rig, Shape, floor_gpu, gpu},
};
use sgl_3d::{
    Camera, DirectionalLight, DirectionalShadow, ShaderResource, WaterCaustics,
    diagnostics::DiagnosticTarget::Composite,
    glam::{Mat4, Vec2, Vec3},
    settings::{Antialiasing, CausticsQuality},
};
use wgpu::util::DeviceExt;

const N: u32 = 192;
const SIDE: f32 = 8.;
const IOR: f32 = 1.33;

fn card(r: &mut Rig, y: f32, size: f32) -> sgl_3d::MaterialId {
    let (id, materials) = r.add_editable(
        &Shape::card(Vec2::splat(size), 0., 1.),
        Pose::at(Vec3::ZERO),
        0,
    );
    let mut state = *r.scene.instance(id).unwrap();
    state.pose =
        Mat4::from_translation(Vec3::Y * y) * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    r.scene.set_instance(&r.gpu.queue, id, state).unwrap();
    let material = materials[0];
    let mut m = r.scene.material(material).unwrap();
    m.unlit = false;
    m.roughness = 1.;
    m.specular = 0.;
    r.scene.set_material(&r.gpu.queue, material, m).unwrap();
    material
}

fn look(r: &mut Rig, y: f32) {
    // Same eight metres across the image at both camera heights.
    let eye = Vec3::Y * y;
    r.views[0].input.camera = Camera {
        eye,
        view: sgl_3d::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, -Vec3::Z),
        projection: sgl_3d::perspective(2. * (SIDE * 0.5 / y).atan(), 1., 0.05),
    };
}

fn setup(device: &Gpu) -> (Rig, sgl_3d::MaterialId) {
    let mut r = Rig::new(
        device,
        View {
            size: [N; 2],
            fov_y: 1.,
            near: 0.05,
        },
        Antialiasing::Off,
        0.,
    );
    look(&mut r, 1.5);
    r.views[0].input.directional_lights[0] = Some(DirectionalLight {
        direction: -Vec3::Y,
        ..Default::default()
    });
    let receiver = card(&mut r, 0., 10.);
    (r, receiver)
}

fn surface(
    r: &mut Rig,
    receiver: sgl_3d::MaterialId,
    sample: impl Fn(f32) -> (f32, f32),
) -> WaterCaustics {
    let data: Vec<_> = (0..512)
        .map(|i| {
            let (height, slope) = sample((i as f32 + 0.5) * SIDE / 512.);
            [height, -slope, 0., 0.]
        })
        .collect();
    texture(r, receiver, &data)
}

fn texture(r: &mut Rig, receiver: sgl_3d::MaterialId, data: &[[f32; 4]]) -> WaterCaustics {
    let tex = r.gpu.device.create_texture_with_data(
        &r.gpu.queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 512,
                height: (data.len() / 512) as u32,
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
        bytemuck::cast_slice(data),
    );
    let field = r
        .scene
        .add_shader_resource(ShaderResource::Texture2d(tex))
        .unwrap();
    WaterCaustics::new(field, receiver, Vec3::new(-4., 2., -4.), SIDE, [1., 2.001])
}

fn profile(r: &mut Rig, c: WaterCaustics) -> Vec<f32> {
    let (base, wet) = images(r, c);
    (0..N)
        .map(|x| {
            let p = [x, N / 2];
            assert!(base.at(p)[0] > 0.);
            wet.at(p)[0] / base.at(p)[0]
        })
        .collect()
}

fn images(r: &mut Rig, c: WaterCaustics) -> (Image, Image) {
    r.scene.set_water_caustics(Some(c)).unwrap();
    r.views[0].settings.water_caustics = CausticsQuality::Off;
    r.render(0);
    let base = r.read(Composite);
    r.views[0].settings.water_caustics = CausticsQuality::High;
    r.render(1);
    let wet = r.read(Composite);
    (base, wet)
}

fn mean(p: &[f32]) -> f32 {
    p.iter().sum::<f32>() / p.len() as f32
}

#[test]
fn flat_transmission_dry_bounds_and_second_light_on_basic() {
    let Some(device) = floor_gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let mut c = surface(&mut r, receiver, |_| (0., 0.));
    c.attenuation_distance = 2.;
    c.attenuation_color = [0.5, 0.75, 1.];
    let t = 1. - ((IOR - 1.) / (IOR + 1.)).powi(2);
    let p = profile(&mut r, c);
    assert!(
        p.iter().all(|v| (v - 0.5 * t).abs() < 0.003),
        "{:?}",
        &p[..10]
    );
    // Place the footprint over only the right half of the floor.
    c.origin.x = 0.;
    c.light = 1;
    r.views[0].input.directional_lights[1] = r.views[0].input.directional_lights[0];
    let p = profile(&mut r, c);
    assert!(p[..96].iter().all(|&v| v == 1.));
    assert!((p[150] - (1. + 0.5 * t) * 0.5).abs() < 0.003);
    let high = r.read(Composite);
    // The renderer shares its pipeline cache across views. A second view
    // of exactly this floor keeps the default Off even as the first opts in.
    let dry = r.add_view(r.views[0].lens, Antialiasing::Off);
    r.views[dry].input = r.views[0].input;
    r.views[0].settings.water_caustics = CausticsQuality::Low;
    r.render(2);
    let low = r.read(Composite);
    let simultaneous = r.read_view(dry, Composite);
    r.views[0].settings.water_caustics = CausticsQuality::Off;
    r.render(3);
    let off = r.read(Composite);
    r.scene.set_water_caustics(None).unwrap();
    r.render(4);
    assert_eq!(off.texels, r.read(Composite).texels);
    assert_eq!(off.texels, simultaneous.texels);
    for wet in [low, high] {
        for y in 0..N {
            for x in 0..N {
                let delta = off.at([x, y])[0] - wet.at([x, y])[0];
                if x < N / 2 {
                    assert_eq!(delta, 0.);
                } else {
                    assert!(delta > 0.01);
                }
            }
        }
    }
    c.origin.y = -1.;
    assert!(profile(&mut r, c).iter().all(|&v| v == 1.));
}

// Snell's law in the vertical plane, in angles. The renderer uses vector
// refraction in 3D. No projected derivatives or grid interpolation here.
fn tangent(slope: f32) -> f32 {
    let tilt = slope.atan();
    (tilt - (tilt.sin() / IOR).asin()).tan()
}

#[test]
fn tilted_plane_shifts_the_footprint_and_changes_its_area() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let slope = 0.23;
    let c = surface(&mut r, receiver, |x| ((x - 4.) * slope, slope));
    let p = profile(&mut r, c);
    let offset = (2. - 4. * slope) * tangent(slope);
    let edge = p.iter().position(|&v| v > 0.5).unwrap() as f32 * SIDE / N as f32;
    let area = 1. + slope * tangent(slope);
    let t = 1. - ((IOR - 1.) / (IOR + 1.)).powi(2);
    assert!(
        (offset - edge).abs() < SIDE / N as f32,
        "edge {edge} vs {offset}"
    );
    assert!((mean(&p[16..176]) - t / area).abs() < 0.004);
}

fn wave(x: f32, cycles: f32) -> (f32, f32) {
    let k = std::f32::consts::TAU * cycles / SIDE;
    (0.24 * (k * x).cos(), -0.24 * k * (k * x).sin())
}

#[test]
fn sinusoid_matches_ray_histogram_above_and_below_water_and_survives_retry() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let c = surface(&mut r, receiver, |x| wave(x, 2.));
    look(&mut r, 5.);
    let above = profile(&mut r, c);
    look(&mut r, 1.5); // The entire water plane is now behind the camera.
    let below = profile(&mut r, c);
    const RAYS: usize = 100000;
    let mut expected = [0.; 32];
    for i in 0..RAYS {
        let x = SIDE * (i as f32 + 0.5) / RAYS as f32;
        let (h, s) = wave(x, 2.);
        let hit = x + (2. + h) * tangent(s);
        let bin = (hit / SIDE * 32.) as usize;
        expected[bin] += 32. / RAYS as f32;
    }
    for p in [&above, &below] {
        let total = mean(p);
        assert!((0.97..0.99).contains(&total), "total {total}");
        for (i, chunk) in p.chunks(6).enumerate() {
            assert!(
                (mean(chunk) / total - expected[i]).abs() < 0.04,
                "bin {i}: {} vs {}",
                mean(chunk) / total,
                expected[i]
            );
        }
    }
    let original = r.read(Composite);
    let sun = r.views[0].input.directional_lights[0];
    r.views[0].input.directional_lights[0]
        .as_mut()
        .unwrap()
        .direction = Vec3::new(1., -1., 0.);
    r.render_unfinished(2);
    r.views[0].input.directional_lights[0] = sun;
    r.render(2);
    assert_eq!(r.read(Composite).texels, original.texels);
}

#[test]
fn folds_and_grazing_incidence_stay_finite_and_spend_at_most_incident_energy() {
    let Some(device) = floor_gpu() else { return };
    let (mut r, receiver) = setup(&device);
    // Troughs at the two walls keep the vertical-light footprint inside
    // the basin even when rays cross. At grazing angles rays can escape.
    let c = surface(&mut r, receiver, |x| wave(x + SIDE / 12., 6.));
    for direction in [-Vec3::Y, Vec3::new(1., -0.01, 0.)] {
        r.views[0].input.directional_lights[0]
            .as_mut()
            .unwrap()
            .direction = direction;
        let p = profile(&mut r, c);
        assert!(p.iter().all(|&v| (0.0..=8.01).contains(&v)));
        let total = mean(&p);
        assert!((0.05..=1.002).contains(&total), "flux {total}");
        eprintln!(
            "flux={total}, peak={}",
            p.iter().copied().fold(0., f32::max)
        );
        if direction.x == 0. {
            assert!(total > 0.9 && p.iter().any(|v| *v > 2.));
        }
    }
}

#[test]
fn shadow_removes_the_bright_crest() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let c = surface(&mut r, receiver, |x| wave(x, 2.));
    r.views[0].input.directional_lights[0]
        .as_mut()
        .unwrap()
        .shadow = Some(DirectionalShadow {
        distance: 12.,
        cascades: 2,
    });
    r.scene.set_water_caustics(Some(c)).unwrap();
    r.views[0].settings.water_caustics = CausticsQuality::High;
    r.render(0);
    let before: Image = r.read(Composite);
    card(&mut r, 2.5, 2.); // Behind the submerged camera, between light and floor.
    r.render(1);
    let after = r.read(Composite);
    let centre = [N / 2; 2];
    assert!(before.at(centre)[0] > 1.1);
    assert!(after.at(centre)[0] < 0.01, "{:?}", after.at(centre));
    assert_eq!(before.at([160, 96]), after.at([160, 96]));
}

#[test]
fn moving_field_focuses_then_pauses_and_resets() {
    let Some(device) = floor_gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let field = r
        .scene
        .add_water_field(
            sgl_3d::WaterField {
                extent: SIDE,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    let c = WaterCaustics::new(field, receiver, Vec3::new(-4., 2., -4.), SIDE, [1., 2.001]);
    r.scene.set_water_caustics(Some(c)).unwrap();
    assert!(matches!(
        r.scene.remove_shader_resource(field),
        Err(sgl_3d::SceneError::ShaderResourceInUse)
    ));
    r.views[0].settings.water_caustics = CausticsQuality::Low;
    r.render(0);
    let flat = r.read(Composite);
    r.scene
        .advance_water(
            field,
            0.01,
            &[sgl_3d::WaterImpulse {
                center: [4.; 2],
                height: 0.25,
                radius: 1.2,
            }],
        )
        .unwrap();
    r.render(1);
    let crest = r.read(Composite);
    let centre = [N / 2; 2];
    assert!(crest.at(centre)[0] > flat.at(centre)[0] * 1.5);
    r.render(2);
    assert_eq!(r.read(Composite).texels, crest.texels);
    r.scene.reset_water(field).unwrap();
    r.render_unfinished(3);
    r.render(3);
    assert_eq!(r.read(Composite).texels, flat.texels);
}

// An index-matched, lossless interface cannot bend or reflect any light.
// Even Schlick's grazing term alone would leave a visible pattern here.
#[test]
fn index_matched_wave_is_invisible_under_oblique_light() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let mut c = surface(&mut r, receiver, |x| wave(x, 3.));
    c.ior = 1.;
    r.views[0].input.directional_lights[0]
        .as_mut()
        .unwrap()
        .direction = Vec3::new(1., -1., 0.);
    let (base, wet) = images(&mut r, c);
    assert!(base.texels.iter().all(|v| v[0] > 0.));
    assert_eq!(wet.texels, base.texels);
}

#[test]
fn tilted_plane_under_oblique_sun_receives_its_projected_flux() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let slope = -0.5f32;
    let mut c = surface(&mut r, receiver, |x| ((x - 4.) * slope, slope));
    c.origin.y = 3.;
    c.depths = [2.1, 3.001];
    r.views[0].input.directional_lights[0]
        .as_mut()
        .unwrap()
        .direction = Vec3::new(1., -1., 0.);
    let p = profile(&mut r, c);
    // 45 degrees to vertical, measured from the tilted downward normal.
    // Each metre along X intercepts half as many rays as the flat plane.
    let tilt = slope.atan();
    let incidence = std::f32::consts::FRAC_PI_4 - tilt;
    let exit = tilt + (incidence.sin() / IOR).asin();
    let area = 1. + slope * exit.tan();
    let transmission =
        (1. - ((IOR - 1.) / (IOR + 1.)).powi(2)) * (1. - (1. - incidence.cos()).powi(5));
    let expected = 0.5 * transmission / area;
    let measured = mean(&p[60..180]);
    assert!(
        (measured - expected).abs() < 0.004,
        "oblique {measured} vs {expected}"
    );
    eprintln!("tilted plane {measured} vs {expected}");
}

#[test]
fn flat_translated_light_integrates_partial_cells_at_both_walls() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let c = surface(&mut r, receiver, |_| (0., 0.));
    for cells in [0., 0.24, 0.26, 0.5, 0.75] {
        let exit = (cells * SIDE / N as f32 / 2.).atan();
        let theta = (exit.sin() * IOR).asin();
        r.views[0].input.directional_lights[0]
            .as_mut()
            .unwrap()
            .direction = Vec3::new(theta.tan(), -1., 0.);
        let (base, wet) = images(&mut r, c);
        let transmission =
            (1. - ((IOR - 1.) / (IOR + 1.)).powi(2)) * (1. - (1. - theta.cos()).powi(5));
        for (i, (a, b)) in base.texels.iter().zip(&wet.texels).enumerate() {
            // The entrance column loses exactly the uncovered fraction.
            // Every other column including the exit is fully illuminated.
            let expected = if i % N as usize == 0 {
                transmission * (1. - cells)
            } else {
                transmission
            };
            let ratio = b[0] / a[0];
            assert!(
                (ratio - expected).abs() < 0.003,
                "{cells} cells, pixel {i}: {ratio} vs {expected}"
            );
        }
    }
}

#[test]
fn equal_depth_lighting_follows_gbuffer_motion_owner() {
    let Some(device) = gpu() else { return };
    for split in [false, true] {
        let (mut r, red) = setup(&device);
        let blue = card(&mut r, 0., 10.);
        let ids = r.instances();
        for (id, base) in [(red, [1., 0., 0., 1.]), (blue, [0., 0., 1., 1.])] {
            let mut mat = r.scene.material(id).unwrap();
            mat.base = base;
            r.scene.set_material(&r.gpu.queue, id, mat).unwrap();
        }
        r.views[0].settings.diagnostics.disable.fused_opaque = split;
        let mut c = surface(&mut r, red, |_| (0., 0.));
        r.render(0);
        let centre = [N / 2; 2];
        let original = r.read(Composite).at(centre);
        r.views[0].settings.water_caustics = CausticsQuality::High;
        // The two cards move in opposite directions without changing depth.
        // Their G-buffer motion sign identifies the surface independently.
        for (tick, receiver) in [red, blue].into_iter().enumerate() {
            c.receiver = receiver;
            r.scene.set_water_caustics(Some(c)).unwrap();
            for (&id, dx) in ids.iter().zip([0.25, -0.25]) {
                let mut state = *r.scene.instance(id).unwrap();
                state.pose.w_axis.x += dx;
                r.scene.set_instance(&r.gpu.queue, id, state).unwrap();
            }
            r.render(tick as u32 + 1);
            let motion = r
                .read(sgl_3d::diagnostics::DiagnosticTarget::Motion)
                .at(centre)[0];
            let lit = r.read(Composite).at(centre);
            assert!((motion.abs() - 0.25 / SIDE).abs() < 0.001, "{motion}");
            assert_eq!(lit[0] > lit[2], motion > 0., "{motion} vs {lit:?}");
            assert_eq!(lit[0] > lit[2], original[0] > original[2]);
        }
    }
}

#[test]
fn equal_depth_occlusion_culling_lighting_follows_gbuffer_owner() {
    let Some(device) = gpu() else { return };
    for split in [false, true] {
        for receiver_is_red in [true, false] {
            let mut r = Rig::new(
                &device,
                View {
                    size: [N; 2],
                    fov_y: 1.,
                    near: 0.05,
                },
                Antialiasing::Off,
                0.,
            );
            look(&mut r, 1.5);
            r.views[0].input.directional_lights[0] = Some(DirectionalLight {
                direction: -Vec3::Y,
                ..Default::default()
            });
            // `red` is added first (earlier material set) with a smaller
            // footprint so `blocker` hides it completely on frame 0 while
            // coplanar `blue` remains visible around the blocker's border.
            let red = card(&mut r, 0., 2.);
            let blue = card(&mut r, 0., 10.);
            let _blocker = card(&mut r, 0.5, 4.);
            let ids = r.instances();
            for (id, base) in [(red, [1., 0., 0., 1.]), (blue, [0., 0., 1., 1.])] {
                let mut mat = r.scene.material(id).unwrap();
                mat.base = base;
                r.scene.set_material(&r.gpu.queue, id, mat).unwrap();
            }
            r.views[0].settings.occlusion_culling = true;
            r.views[0].settings.diagnostics.disable.fused_opaque = split;
            let receiver = if receiver_is_red { red } else { blue };
            let c = surface(&mut r, receiver, |_| (0., 0.));
            r.views[0].settings.water_caustics = CausticsQuality::High;
            r.scene.set_water_caustics(Some(c)).unwrap();
            // Frame 0 builds the depth pyramid with `blocker` covering `red`.
            r.render(0);
            // Frame 1 removes `blocker` and moves `red` (+X) and `blue` (-X)
            // without changing depth: `blue` draws Early while `red` draws
            // Late, so `red` must win both the G-buffer motion and lighting.
            let mut hidden = *r.scene.instance(ids[2]).unwrap();
            hidden.visible = false;
            r.scene.set_instance(&r.gpu.queue, ids[2], hidden).unwrap();
            for (&id, dx) in ids[..2].iter().zip([0.25, -0.25]) {
                let mut state = *r.scene.instance(id).unwrap();
                state.pose.w_axis.x += dx;
                r.scene.set_instance(&r.gpu.queue, id, state).unwrap();
            }
            r.render(1);
            let centre = [N / 2; 2];
            let motion = r
                .read(sgl_3d::diagnostics::DiagnosticTarget::Motion)
                .at(centre)[0];
            let lit = r.read(Composite).at(centre);
            assert!(
                (motion - 0.25 / SIDE).abs() < 0.001,
                "split={split} receiver_is_red={receiver_is_red}: expected red Late motion, got {motion}"
            );
            assert!(
                lit[0] > lit[2],
                "split={split} receiver_is_red={receiver_is_red}: lighting must match red G-buffer owner, got {lit:?}"
            );
        }
    }
}

// Crossed waves and a sun oblique in both axes. Integrate the continuous
// surface into coarse bins without the GPU's grid, texture or splat kernel.
#[test]
fn oblique_crossed_waves_match_two_dimensional_ray_distribution() {
    let Some(device) = gpu() else { return };
    let (mut r, receiver) = setup(&device);
    let wave = |x: f32, z: f32| {
        let k = std::f32::consts::TAU / SIDE;
        let (sx, cx) = (2. * k * x).sin_cos();
        let (sz, cz) = (3. * k * z).sin_cos();
        [0.17 * sx * sz, -0.34 * k * cx * sz, -0.51 * k * sx * cz, 0.]
    };
    let sample = |i: usize, side: usize| (i as f32 + 0.5) * SIDE / side as f32;
    let data: Vec<_> = (0..512 * 512)
        .map(|i| wave(sample(i % 512, 512), sample(i / 512, 512)))
        .collect();
    let c = texture(&mut r, receiver, &data);
    let sun = Vec3::new(0.55, -1., 0.35).normalize();
    r.views[0].input.directional_lights[0]
        .as_mut()
        .unwrap()
        .direction = sun;
    let (base, wet) = images(&mut r, c);
    const BINS: usize = 12;
    const RAYS: usize = 1024;
    let mut expected = [0.; BINS * BINS];
    let mut actual = [0.; BINS * BINS];
    for row in 0..RAYS {
        let z = sample(row, RAYS);
        for col in 0..RAYS {
            let x = sample(col, RAYS);
            let [height, nx, nz, _] = wave(x, z);
            let down = Vec3::new(-nx, -1., -nz).normalize();
            let incidence = sun.dot(down).acos();
            let transmitted = (incidence.sin() / IOR).asin();
            let tangent = (sun - down * incidence.cos()).normalize();
            let ray = down * transmitted.cos() + tangent * transmitted.sin();
            let hit = Vec3::new(x, 2. + height, z) + ray * ((2. + height) / -ray.y);
            if !(0.0..SIDE).contains(&hit.x) || !(0.0..SIDE).contains(&hit.z) {
                continue;
            }
            let bin = |v: f32| (v / SIDE * BINS as f32) as usize;
            // Along the incident beam, project surface area onto a
            // horizontal plane. Each source patch spans these two tangents.
            let projected = |v: Vec3| v - sun * (v.y / sun.y);
            let area = projected(Vec3::new(1., -nx, 0.))
                .cross(projected(Vec3::new(0., -nz, 1.)))
                .length();
            let transmission =
                (1. - ((IOR - 1.) / (IOR + 1.)).powi(2)) * (1. - (1. - incidence.cos()).powi(5));
            expected[bin(hit.z) * BINS + bin(hit.x)] +=
                area * transmission * (BINS as f32 / RAYS as f32).powi(2);
        }
    }
    let pixels = N as usize / BINS;
    for (i, (a, b)) in base.texels.iter().zip(&wet.texels).enumerate() {
        let bin = (i / N as usize / pixels) * BINS + i % N as usize / pixels;
        actual[bin] += b[0] / a[0] / (pixels * pixels) as f32;
    }
    eprintln!("2D flux {} vs {}", mean(&actual), mean(&expected));
    assert!((mean(&actual) - mean(&expected)).abs() < 0.003 && mean(&actual) <= 1.);
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 0.04, "2D bin {i}: {a} vs {b}");
    }
}
