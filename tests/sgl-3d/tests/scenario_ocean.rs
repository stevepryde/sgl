//! Open sea phase, motion, band transitions and independent wake detail.
//! Excludes ray intersections, gameplay buoyancy and shoreline run-up.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::Pose,
    rig::{Rig, Shape, floor_gpu, fsr_gpu},
    temporal::VIEW,
};
use sgl_3d::{
    Ocean, SceneError, ShaderSource, WaterImpulse,
    diagnostics::DiagnosticTarget as Target,
    glam::{Vec2, Vec3},
    settings::{Antialiasing, OceanQuality},
};

const GAUGE: &str = r#"
struct ShaderParams { point:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 let wave=shader_vertex_0(ctx,ctx.model[3].xyz-vec3f(0.,2.,0.),p.point.w);
 out.position.z+=wave.displacement.y;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}
"#;

fn height(r: &Rig, i: usize) -> f32 {
    let depth = r.read_view(i, Target::Depth).at([96, 54])[0];
    4. - VIEW.near / depth
}

#[test]
fn committed_motion_survives_retries_origin_and_quality_changes() {
    let Some(device) = fsr_gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Taa, 0.);
    r.add_view(VIEW, Antialiasing::Fsr3);
    r.views[0].settings.ocean = OceanQuality::High;
    let mut sea = Ocean::default();
    let id = r.scene.add_ocean(sea).unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "sea gauge".into(),
                wgsl: GAUGE.into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    r.add_shaded(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, sea.displacement_bound()),
        &[0; 16],
    );
    assert!(matches!(
        r.scene.remove_shader_resource(id),
        Err(SceneError::ShaderResourceInUse)
    ));
    r.render(0);
    let first = height(&r, 0);
    assert!(first.abs() > 0.001);
    let measure = |r: &Rig, old: f32| {
        let h = height(r, 0);
        for i in 0..2 {
            let dz = r.read_view(i, Target::Motion).at([96, 54])[2];
            assert!(
                (h - height(r, i)).abs() < 1e-4 && (dz - (h - old)).abs() < 0.001,
                "view {i}, {h}, {old}, {dz}"
            );
        }
        h
    };
    r.move_origin(Vec3::new(351.25, 2., -77.5));
    r.render(1);
    assert!((measure(&r, first) - first).abs() < 1e-4);
    sea.seconds = 4.;
    r.scene.set_ocean(id, sea).unwrap();
    r.render_unfinished(2);
    sea.seconds = 1.;
    r.scene.set_ocean(id, sea).unwrap();
    r.render(3);
    let second = measure(&r, first);
    assert!((second - first).abs() > 0.01);
    r.render(4);
    assert!((measure(&r, second) - second).abs() < 1e-5);
    r.views[0].settings.ocean = OceanQuality::Low;
    r.render(5);
    let low = measure(&r, second);
    r.views[0].settings.ocean = OceanQuality::Off;
    r.render(6);
    assert!(measure(&r, low).abs() < 1e-5);
    assert_eq!(r.scene.diagnostic_resources().ocean, 0);
    r.views[0].settings.ocean = OceanQuality::High;
    r.render(7);
    assert!((measure(&r, 0.) - second).abs() < 1e-4);
}

#[test]
fn basic_tier_adds_a_local_wake_without_advancing_the_sea() {
    let Some(device) = floor_gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    r.views[0].settings.ocean = OceanQuality::High;
    let ocean = r.scene.add_ocean(Ocean::default()).unwrap();
    let wake = r.scene.add_water_field(Default::default(), &[]).unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "shore".into(),
                wgsl: GAUGE.replace(
                    "wave.displacement.y",
                    "wave.displacement.y + shader_vertex_1(ctx,0u).x",
                ),
            }
            .with_resources([ocean, wake]),
        )
        .unwrap();
    r.add_shaded(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 3.5),
        &[0; 16],
    );
    r.render(0);
    let base = height(&r, 0);
    assert!(base.abs() > 0.001);
    r.scene
        .advance_water(
            wake,
            0.01,
            &[WaterImpulse {
                center: [0.125; 2],
                height: 0.25,
                radius: 0.125,
            }],
        )
        .unwrap();
    r.render(1);
    assert!((height(&r, 0) - base - 0.25).abs() < 1e-5);
}

// The upper 64x64 samples cover one complete tile of the longest ring.
// Its area mean is the dense reference for footprints wider than a tile.
// Rows below it sweep the last band through its 4-to-2 sample fade.
#[test]
fn far_field_converges_to_the_dense_average_without_a_step() {
    let Some(device) = floor_gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    r.views[0].settings.ocean = OceanQuality::High;
    let id = r.scene.add_ocean(Ocean::default()).unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "tile integral".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 let ij=floor(ctx.pixel);
 let anchor=vec3f(4.*ij.x-128.,-128.,4.*min(ij.y,64.)-128.);
 let spacing=select(6.,8.+(ij.y-64.)*0.25,ij.y>=64.);
 let wave=shader_input_0(anchor,spacing);
 out.base_color=vec4f(0.5+0.25*wave.displacement.y,0.5+wave.slope.x,wave.folding,1.);
 return out;
}
"#
                .into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    r.add_shaded(
        &Shape::card(Vec2::splat(16.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 0.),
        &[0; 16],
    );
    r.render(0);
    let image = r.read(Target::Composite);
    let h = |x, y| (image.at([x, y])[0] - 0.5) * 4.;
    let mut average = 0.;
    for y in 0..64 {
        for x in 0..64 {
            average += h(x, y) / 4096.;
        }
    }
    assert!(average.abs() < 0.005, "tile average {average}");
    let rms = |y| ((0..64).map(|x| (h(x, y) - average).powi(2)).sum::<f32>() / 64.).sqrt();
    let near = rms(64);
    let far = rms(96);
    let jump = (64..96)
        .map(|y| (rms(y) - rms(y + 1)).abs())
        .fold(0., f32::max);
    println!("tile mean {average} m, RMS {near} -> {far} m, peak step {jump} m");
    assert!(near > 0.05 && far < 0.005 && jump < near * 0.07);
    assert!((64..96).all(|y| rms(y + 1) <= rms(y) + 0.002));
}

#[test]
fn low_flight_across_stitched_edges_and_cut_to_altitude() {
    use sgl_3d::{
        InstanceState, MaterialShader, Mobility, PreparedModel, PreparedModelOptions, RayData,
        Scene, SceneOptions, glam::camera,
    };
    let Some(gpu) = floor_gpu() else { return };
    let mut r = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    r.scene = Scene::with_options(
        &gpu.device,
        &gpu.queue,
        SceneOptions {
            ray_data: RayData::Disabled,
        },
    );
    r.views[0].settings.ocean = OceanQuality::Low;
    let sea = Ocean::default();
    let id = r.scene.add_ocean(sea).unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "flight".into(),
                wgsl: include_str!("../../../examples/sgl-3d/examples/support/ocean.wgsl").into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    let material = r
        .scene
        .add_materials(&gpu.device, &gpu.queue, &[Default::default()], &[])
        .unwrap()[0];
    let mut m = r.scene.material(material).unwrap();
    m.shader = Some(MaterialShader {
        shader,
        displacement_bound: sea.displacement_bound(),
    });
    r.scene.set_material(&gpu.queue, material, m).unwrap();
    for patch in sea.patches(material, OceanQuality::Low) {
        let model = PreparedModel::with_options(
            vec![patch],
            PreparedModelOptions {
                ray_data: RayData::Disabled,
            },
        )
        .unwrap();
        let model = r.scene.add_model(&gpu.device, &gpu.queue, model).unwrap();
        r.scene
            .add_instance(
                &gpu.device,
                &gpu.queue,
                InstanceState::new(model),
                Mobility::Static,
            )
            .unwrap();
    }
    let mut origin = Vec3::ZERO;
    let mut prior: Option<f32> = None;
    for (frame, x) in [3.999, 4.001, 7.999, 8.001, 8.001, 8.001]
        .into_iter()
        .enumerate()
    {
        if frame == 4 {
            origin = Vec3::new(-16., 0., 128.);
            r.move_origin(origin);
        }
        let aerial = frame == 5;
        let eye = Vec3::new(x, if aerial { 2500. } else { 2. }, 0.) - origin;
        let input = &mut r.views[0].input;
        input.camera_cut = aerial || frame == 0;
        input.camera.eye = eye;
        input.camera.view =
            camera::rh::view::look_at_mat4(eye, eye + Vec3::new(0., -1., -1.), Vec3::Y);
        r.render(frame as u32);
        let depth = r.read(Target::Depth);
        assert!(
            depth.texels.iter().all(|v| v[0] > 0.),
            "hole at frame {frame}"
        );
        let centre = VIEW.near / depth.at([96, 54])[0];
        if let Some(last) = prior
            && matches!(frame, 1 | 3 | 4)
        {
            assert!(
                (centre - last).abs() < 0.01,
                "seam at {x}, {last} -> {centre}"
            );
        }
        if aerial {
            // At this altitude the projected spacing removes all bands.
            let ray_down = (1. + 0.5 * VIEW.pixel_metres(1.)) / 2f32.sqrt();
            assert!((centre * ray_down - 2500.).abs() < 0.1, "{centre}");
        }
        prior = Some(centre);
    }
}

// Compare the caster silhouette in camera depth to the umbra cast by
// that same wave. A static mesh whose displacements do not invalidate
// the local atlas keeps casting its first shadow.
#[test]
fn static_shadow_tracks_the_displaced_silhouette() {
    use sgl_3d::{
        Light, LightShape, MaterialShader, Mobility,
        settings::{ShadowQuality, SoftShadows},
    };
    let Some(gpu) = floor_gpu() else { return };
    let mut r = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    r.views[0].settings.ocean = OceanQuality::High;
    r.views[0].settings.soft_shadows = SoftShadows::Off;
    r.views[0].settings.shadow_quality = ShadowQuality::Low;
    let sea = Ocean::default();
    let ocean = r.scene.add_ocean(sea).unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "wave silhouette".into(),
                wgsl: GAUGE.replace(
                    "out.position.z+=wave.displacement.y;",
                    "out.position.x+=clamp(wave.displacement.y,-0.5,0.5);",
                ),
            }
            .with_resources([ocean]),
        )
        .unwrap();
    let (_, caster) = r.add_placed_as(
        &Shape::card(Vec2::splat(1.5), 0., 1.),
        Pose::at(Vec3::new(-0.75, 0., -3.)),
        0,
        true,
        Mobility::Static,
    );
    let mut m = r.scene.material(caster[0]).unwrap();
    m.shader = Some(MaterialShader {
        shader,
        displacement_bound: 0.5,
    });
    r.scene.set_material(&gpu.queue, caster[0], m).unwrap();
    let (_, wall) = r.add_editable(
        &Shape::card(Vec2::splat(12.), 0., 1.),
        Pose::at(-Vec3::Z * 6.),
        0,
    );
    let mut m = r.scene.material(wall[0]).unwrap();
    m.unlit = false;
    r.scene.set_material(&gpu.queue, wall[0], m).unwrap();
    let mut lamp = Light {
        position: Vec3::new(-3., 0., 0.),
        intensity: 400.,
        range: 18.,
        casts_shadow: false,
        shape: LightShape::Spot {
            direction: Vec3::new(1., 0., -1.).normalize(),
            inner_angle: 0.2,
            outer_angle: 0.25,
            radius: 0.,
        },
        ..Default::default()
    };
    let id = r.scene.add_light(&gpu.device, &gpu.queue, lamp).unwrap();
    r.render(0);
    let reference = r.read(Target::Composite);
    lamp.casts_shadow = true;
    r.scene.set_light(&gpu.queue, id, lamp).unwrap();
    let mut edges = Vec::new();
    for i in 1..=5 {
        r.scene
            .set_ocean(
                ocean,
                Ocean {
                    seconds: i as f64,
                    ..sea
                },
            )
            .unwrap();
        r.render(i);
        let depth = r.read(Target::Depth);
        let edge = (0..192)
            .rfind(|&x| depth.at([x, 54])[0] > VIEW.near / 4.)
            .unwrap()
            + 1;
        edges.push(edge);
        let column = edge + (3. / VIEW.pixel_metres(6.)).round() as u32;
        let light = r.read(Target::Composite);
        let visibility = |x| light.at([x, 54])[0] / reference.at([x, 54])[0];
        assert!(
            visibility(column - 3) < 0.5 && visibility(column + 3) > 0.5,
            "edge {edge}, shadow column {column}"
        );
    }
    assert!(
        edges.iter().max().unwrap() - edges.iter().min().unwrap() > 6,
        "{edges:?}"
    );
}

#[test]
fn whitecaps_follow_compression_and_switch_off_independently() {
    let Some(device) = floor_gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    r.views[0].settings.ocean = OceanQuality::High;
    let sea = Ocean {
        height: 4.5,
        wind: Vec2::new(8., 3.),
        foam: true,
        ..Default::default()
    };
    let id = r.scene.add_ocean(sea).unwrap();
    const SOURCE: &str = r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 let sample=shader_input_0(vec3f(ctx.pixel.x*0.05,-4.,ctx.pixel.y*0.05),0.);
 out.base_color=vec4f(sample.folding,sample.foam,0.,1.);
 return out;
}
"#;
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "whitecaps".into(),
                wgsl: SOURCE.into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    r.add_shaded(
        &Shape::card(Vec2::splat(16.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 0.),
        &[0; 16],
    );
    r.render(0);
    let crest = r.read(Target::Composite);
    assert!(crest.texels.iter().any(|v| v[1] > 0.1));
    assert!(crest.texels.iter().any(|v| v[0] == 0.));
    r.scene.set_ocean(id, Ocean { foam: false, ..sea }).unwrap();
    r.render(1);
    let bare = r.read(Target::Composite);
    for (a, b) in crest.texels.iter().zip(&bare.texels) {
        assert!(a[1] == 0. || a[0] > 0.);
        assert!(b[1] == 0. && a[0] == b[0]);
    }
}

// A vertical gauge at a fixed rest point measures one ocean height as
// view-depth shift. Only camera elevation changes the band selection.
#[test]
fn grazing_camera_resolves_the_plane_footprint_for_both_motion_poses() {
    use scenario::geometry::View;
    let Some(gpu) = floor_gpu() else { return };
    let lens = View {
        size: [1280, 720],
        fov_y: std::f32::consts::FRAC_PI_3,
        near: 0.1,
    };
    let mut r = Rig::new(&gpu, lens, Antialiasing::Taa, 0.);
    r.views[0].settings.ocean = OceanQuality::High;
    let sea = Ocean::default();
    let id = r.scene.add_ocean(sea).unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "grazing ocean".into(),
                wgsl: GAUGE.replace("ctx.model[3].xyz-vec3f(0.,2.,0.)", "ctx.model[3].xyz"),
            }
            .with_resources([id]),
        )
        .unwrap();
    let point = Vec3::NEG_Z * 200.;
    r.add_shaded(
        &Shape::card(Vec2::splat(60.), 0., 1.),
        Pose::at(point),
        0,
        (shader, sea.displacement_bound()),
        &[0; 16],
    );
    let mut last = None;
    for (frame, altitude) in [20., 2., 20.].into_iter().enumerate() {
        r.look(Pose::at(Vec3::Y * altitude));
        let camera = &r.views[0].input.camera;
        let pixel = lens.project(camera, point).unwrap().0;
        let ray = lens.ray(camera, pixel + Vec2::Y);
        let adjacent = camera.eye - ray * (altitude / ray.y);
        let span = point.distance(adjacent);
        let xy = pixel.as_uvec2().to_array();
        r.render(frame as u32);
        let h = 200. - lens.near / r.read(Target::Depth).at(xy)[0];
        println!("altitude {altitude}, adjacent ray span {span}, displacement {h}");
        if altitude == 2. {
            assert!(span > 16. && h.abs() < 0.0001);
        } else {
            assert!(span < 8. && h.abs() > 0.01);
        }
        if let Some(previous) = last {
            let dz = r.read(Target::Motion).at(xy)[2];
            let error: f32 = dz - (h - previous);
            assert!(
                error.abs() < 0.001,
                "motion {dz}, depth change {}",
                h - previous
            );
        }
        last = Some(h);
    }
}
