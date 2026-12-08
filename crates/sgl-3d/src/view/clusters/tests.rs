//! Clusters judged by brute force, through the production assignment,
//! upload and shader lookup.
use super::*;
use crate::scene::buffer;
use crate::shading::{self, bind::group0, uniforms::ViewUniform};
use crate::{Decal, DecalImageId, Light, LightShape, Scene};
use glam::camera;
use glam::{Quat, Vec2, Vec3, Vec4Swizzles};

/// A small deterministic generator.
struct Random(u32);

impl Random {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
    fn direction(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.range(-1., 1.),
                self.range(-1., 1.),
                self.range(-1., 1.),
            );
            if (0.01..=1.).contains(&v.length_squared()) {
                return v.normalize();
            }
        }
    }
}

/// A random light around `center`, within `extent` on each axis.
fn random_light(random: &mut Random, center: Vec3, extent: Vec3) -> Light {
    let kind = random.unit();
    let shape = if kind < 1. / 3. {
        LightShape::Point {
            radius: LightShape::DEFAULT_RADIUS,
        }
    } else if kind < 2. / 3. {
        let outer_angle = random.range(0.05, 1.55);
        LightShape::Spot {
            direction: random.direction() * random.range(0.5, 3.),
            inner_angle: outer_angle * random.unit(),
            outer_angle,
            radius: LightShape::DEFAULT_RADIUS,
        }
    } else {
        LightShape::Rect {
            direction: random.direction() * random.range(0.5, 3.),
            width_axis: random.direction(),
            width: random.range(0.1, 5.),
            height: random.range(0.1, 5.),
        }
    };
    Light {
        position: center
            + extent
                * Vec3::new(
                    random.range(-1., 1.),
                    random.range(-1., 1.),
                    random.range(-1., 1.),
                ),
        shape,
        color: [1.; 3],
        intensity: 1.,
        range: random.range(0.3, 30.),
        baked: random.unit() < 0.3,
        specular: 1.,
        casts_shadow: false,
        ..Default::default()
    }
}

/// Whether `light` reaches `point`, with a margin that keeps floating-point
/// ties at the edge of its range or cone from deciding: inside its range
/// and, for a spot, inside its outer cone, where Filament's attenuation is
/// not zero, and for a rectangle, in front of its face, which Bevy's
/// `rect_light` lights.
fn reaches(light: &Light, point: Vec3) -> bool {
    let offset = point - light.position;
    if offset.length() >= light.range * 0.999 {
        return false;
    }
    match light.shape {
        LightShape::Point { .. } => true,
        LightShape::Spot {
            direction,
            outer_angle,
            ..
        } => {
            offset.length() > 1e-3
                && offset
                    .normalize()
                    .dot(direction.normalize())
                    .clamp(-1., 1.)
                    .acos()
                    < outer_angle - 1e-3
        }
        LightShape::Rect { direction, .. } => offset.dot(direction.normalize()) > 1e-3,
    }
}

/// A box of `size` at `position`, turned by `rotation`; `judge` gives it
/// its image.
fn decal(position: Vec3, rotation: Quat, size: Vec3) -> Decal {
    Decal {
        position,
        rotation,
        size,
        base_color: DecalImageId::issue(0, 0),
        normal: None,
        metallic_roughness: None,
        color: [1.; 4],
        base_color_mix: 1.,
        upper_fade: 0.,
        lower_fade: 0.,
        normal_fade: 0.,
    }
}

/// A random decal box around `center`, within `extent` on each axis, any
/// way round: from a thin marking to a deep box.
fn random_decal(random: &mut Random, center: Vec3, extent: Vec3) -> Decal {
    decal(
        center
            + extent
                * Vec3::new(
                    random.range(-1., 1.),
                    random.range(-1., 1.),
                    random.range(-1., 1.),
                ),
        Quat::from_axis_angle(random.direction(), random.range(0., 6.3)),
        Vec3::new(
            random.range(0.1, 12.),
            random.range(0.05, 6.),
            random.range(0.1, 12.),
        ),
    )
}

/// A point inside `decal`'s box, uniformly.
fn point_in(random: &mut Random, decal: &Decal) -> Vec3 {
    let local = Vec3::new(
        random.range(-0.5, 0.5),
        random.range(-0.5, 0.5),
        random.range(-0.5, 0.5),
    ) * decal.size;
    decal.position + decal.rotation * local
}

/// Whether `point` is inside `decal`'s box, short of its faces by a margin
/// that keeps floating-point ties there from deciding.
fn inside(decal: &Decal, point: Vec3) -> bool {
    let local = decal.rotation.inverse() * (point - decal.position);
    local.abs().cmplt(decal.size * 0.5 * 0.999).all()
}

/// One camera to judge: its view and projection at `screen` pixels.
struct Camera {
    label: &'static str,
    view: Mat4,
    projection: Mat4,
    screen: [u32; 2],
}

/// A point the camera sees and the pixel it lands on, or None.
fn seen(camera: &Camera, point: Vec3) -> Option<[f32; 2]> {
    let view = camera.view.transform_point3(point);
    let orthographic = camera.projection.w_axis.w == 1.;
    let clip = camera.projection * view.extend(1.);
    let ndc = clip.xyz() / clip.w;
    let inside = clip.w > 0.
        && ndc.x.abs() < 1.
        && ndc.y.abs() < 1.
        && if orthographic {
            (0.0..1.0).contains(&ndc.z)
        } else {
            ndc.z > 0. && ndc.z < 1.
        };
    inside.then(|| {
        [
            (ndc.x * 0.5 + 0.5) * camera.screen[0] as f32,
            (0.5 - ndc.y * 0.5) * camera.screen[1] as f32,
        ]
    })
}

/// Points the camera sees: some along random pixels' rays, most near the
/// lights and inside the decals, where the test has teeth.
fn samples(
    random: &mut Random,
    camera: &Camera,
    lights: &[Light],
    decals: &[Decal],
) -> Vec<(Vec3, [f32; 2])> {
    let inverse = (camera.projection * camera.view).inverse();
    let orthographic = camera.projection.w_axis.w == 1.;
    let mut samples = Vec::new();
    while samples.len() < 512 {
        let ndc = Vec2::new(random.range(-1., 1.), random.range(-1., 1.));
        // Reversed Z: a depth spread over many orders of magnitude.
        let depth = if orthographic {
            random.unit()
        } else {
            10f32.powf(random.range(-4.5, 0.))
        };
        let point = inverse.project_point3(ndc.extend(depth));
        if let Some(pixel) = seen(camera, point) {
            samples.push((point, pixel));
        }
    }
    let mut attempts = 0;
    while samples.len() < 4096 && attempts < 200_000 {
        attempts += 1;
        let pick =
            |random: &mut Random, count: usize| (random.unit() * count as f32) as usize % count;
        let point = if decals.is_empty() || (!lights.is_empty() && random.unit() < 0.5) {
            let light = &lights[pick(random, lights.len())];
            light.position + random.direction() * light.range * random.unit().sqrt()
        } else {
            let decal = decals[pick(random, decals.len())];
            point_in(random, &decal)
        };
        if let Some(pixel) = seen(camera, point) {
            samples.push((point, pixel));
        }
    }
    samples
}

/// The production shader's cluster range for each sample.
fn look_up(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &Camera,
    clusters: &Clusters,
    samples: &[(Vec3, [f32; 2])],
) -> Vec<[u32; 4]> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cluster lookup"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"{}
@group(0) @binding(3) var<storage,read> samples:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> ranges:array<vec4<u32>>;
@compute @workgroup_size(64) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {{
 if id.x<arrayLength(&ranges) {{
  let range=cluster_range(samples[id.x*2u].xyz,samples[id.x*2u+1u].xy);
  ranges[id.x]=vec4(range.first,range.live,range.baked,range.decals);
 }}
}}
"#,
                shading::compose(&[&shading::BIND_LIT, &shading::CLUSTERS])
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let view = ViewUniform {
        view: camera.view.to_cols_array_2d(),
        ..bytemuck::Zeroable::zeroed()
    };
    let view = buffer(
        device,
        "lookup view",
        bytemuck::bytes_of(&view),
        wgpu::BufferUsages::UNIFORM,
    );
    let points: Vec<[f32; 4]> = samples
        .iter()
        .flat_map(|(point, pixel)| [point.extend(1.).to_array(), [pixel[0], pixel[1], 0., 0.]])
        .collect();
    let points = buffer(
        device,
        "lookup samples",
        bytemuck::cast_slice(&points),
        wgpu::BufferUsages::STORAGE,
    );
    let bytes = (samples.len() * 16) as u64;
    let ranges = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: group0::VIEW,
                resource: view.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: group0::CLUSTERS,
                resource: clusters.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: points.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: ranges.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((samples.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&ranges, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    let (send, receive) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap()
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receive.recv().unwrap().unwrap();
    bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec()
}

/// Clusters `lights` and `decals` for `camera` as a frame does and checks
/// every sample.
fn judge(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    random: &mut Random,
    camera: &Camera,
    lights: &[Light],
    decals: &[Decal],
) {
    let samples = samples(random, camera, lights, decals);
    judge_samples(
        (device, queue),
        camera,
        (lights, decals),
        (&samples, None),
        |clusters, scene| {
            clusters.cluster(
                device,
                queue,
                &scene.lights,
                true,
                &scene.decals,
                camera.view,
                camera.projection,
                camera.screen,
                CAMERA_CLUSTERS,
            );
        },
    );
}

/// Lists `lights` and `decals` in clusters `build` makes of a scene that
/// holds them, and checks that each of `samples` finds through the
/// shader's lookup, seen from `camera`, every light that reaches it and
/// every decal that holds it; beyond the box `beyond`, only those that
/// reach the box too.
fn judge_samples(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    camera: &Camera,
    (lights, decals): (&[Light], &[Decal]),
    (samples, beyond): (&[(Vec3, [f32; 2])], Option<&BoxVolume>),
    build: impl FnOnce(&mut Clusters, &Scene),
) {
    let mut scene = Scene::new(device, queue);
    let ids: Vec<_> = lights
        .iter()
        .map(|light| scene.add_light(device, queue, *light).unwrap())
        .collect();
    let blank = scene
        .add_decal_image(crate::asset::Image::Rgba8(image::RgbaImage::new(1, 1)))
        .unwrap();
    let decal_ids: Vec<_> = decals
        .iter()
        .map(|decal| {
            let decal = Decal {
                base_color: blank,
                ..*decal
            };
            scene.add_decal(device, queue, decal).unwrap()
        })
        .collect();
    let mut clusters = Clusters::new(device, "judged clusters");
    build(&mut clusters, &scene);
    let ranges = look_up(device, queue, camera, &clusters, samples);
    let data = clusters.data();
    let (mut reached, mut covered) = (0, 0);
    for ((point, pixel), [first, live, baked, decal_count]) in samples.iter().zip(ranges) {
        let first = first as usize;
        let live_end = first + live as usize;
        let baked_end = live_end + baked as usize;
        let live_lights = &data[first..live_end];
        let baked_lights = &data[live_end..baked_end];
        let listed_decals = &data[baked_end..baked_end + decal_count as usize];
        let outside = beyond.filter(|bounds| point.clamp(bounds.min, bounds.max) != *point);
        for (light, id) in lights.iter().zip(&ids) {
            if !reaches(light, *point) || outside.is_some_and(|bounds| !bounds.reaches(light)) {
                continue;
            }
            reached += 1;
            let listed = if light.baked {
                baked_lights
            } else {
                live_lights
            };
            assert!(
                listed.contains(&(id.index() as u32)),
                "{}: {light:?} reaches {point} (pixel {pixel:?}) but is not in its cluster's {} lights",
                camera.label,
                if light.baked { "baked" } else { "live" },
            );
        }
        for (decal, id) in decals.iter().zip(&decal_ids) {
            if !inside(decal, *point) || outside.is_some_and(|bounds| !bounds.overlaps_decal(decal))
            {
                continue;
            }
            covered += 1;
            assert!(
                listed_decals.contains(&(id.index() as u32)),
                "{}: {decal:?} holds {point} (pixel {pixel:?}) but is not in its cluster's decals",
                camera.label,
            );
        }
    }
    // Most samples were drawn near lights and inside decals, so the checks
    // above are not vacuous.
    if !lights.is_empty() {
        assert!(
            reached >= 256,
            "{}: only {reached} light-point pairs",
            camera.label
        );
    }
    if !decals.is_empty() {
        assert!(
            covered >= 256,
            "{}: only {covered} decal-point pairs",
            camera.label
        );
    }
}

// Plausible defects: a plane, slice or tile that the CPU assignment and the
// shader's lookup place differently; a sphere refinement or cone test that
// drops a cluster a light reaches; a decal's bound that misses a corner of
// its box; a far slice that ends before a light or decal; live lights,
// baked lights and decals in each other's range. The oracle is a
// brute-force distance and angle test of every light, and a containment
// test of every decal's box, against points the camera sees.
#[test]
fn every_light_and_decal_reaching_a_point_is_in_its_cluster() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut random = Random(0x2545_f491);
    for (index, screen) in [[1920, 1080], [1280, 720], [333, 777], [64, 48], [1, 1]]
        .into_iter()
        .enumerate()
    {
        for _ in 0..3 {
            let eye = Vec3::new(
                random.range(-50., 50.),
                random.range(-5., 20.),
                random.range(-50., 50.),
            );
            let target = eye + random.direction();
            let up = if random.direction().y.abs() > 0.99 {
                Vec3::X
            } else {
                Vec3::Y
            };
            let aspect = screen[0] as f32 / screen[1] as f32;
            let camera = Camera {
                label: ["1920x1080", "1280x720", "333x777", "64x48", "1x1"][index],
                view: camera::rh::view::look_at_mat4(eye, target, up),
                projection: crate::perspective(
                    random.range(0.3, 2.),
                    aspect,
                    random.range(0.05, 1.),
                ),
                screen,
            };
            let lights: Vec<_> = (0..200)
                .map(|_| random_light(&mut random, eye, Vec3::splat(60.)))
                .collect();
            let decals: Vec<_> = (0..100)
                .map(|_| random_decal(&mut random, eye, Vec3::splat(60.)))
                .collect();
            judge(&device, &queue, &mut random, &camera, &lights, &decals);
        }
    }
    // Down a lit corridor 3 km long: fixtures on its ceiling and walls every
    // 8 m, spots and strips shining down and inward, and a light near the
    // camera that casts shadows.
    let mut lights = Vec::new();
    for station in 0..375 {
        let z = -(station as f32) * 8.;
        for (position, direction) in [
            (Vec3::new(0., 8.5, z), Vec3::NEG_Y),
            (Vec3::new(-6., 4.5, z), Vec3::X),
            (Vec3::new(6., 4.5, z), Vec3::NEG_X),
        ] {
            lights.push(Light {
                position,
                shape: match station % 3 {
                    0 => LightShape::Point {
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    1 => LightShape::Spot {
                        direction,
                        inner_angle: 0.3,
                        outer_angle: 1.4,
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    _ => LightShape::Rect {
                        direction,
                        width_axis: Vec3::Z,
                        width: 5.8,
                        height: 0.3,
                    },
                },
                color: [1.; 3],
                intensity: 1.,
                range: random.range(8., 25.),
                baked: station % 3 != 0,
                specular: 1.,
                casts_shadow: false,
                ..Default::default()
            });
        }
    }
    lights.push(Light {
        position: Vec3::new(0., 0.6, 2.9),
        shape: LightShape::Point {
            radius: LightShape::DEFAULT_RADIUS,
        },
        color: [1.; 3],
        intensity: 1.,
        range: 9.,
        baked: false,
        specular: 1.,
        casts_shadow: true,
        ..Default::default()
    });
    // Markings on its floor, a few degrees off true, and panels on its walls.
    let mut decals = Vec::new();
    for station in 0..375 {
        let z = -(station as f32) * 8. - 4.;
        decals.push(decal(
            Vec3::new(random.range(-3., 3.), 0., z),
            Quat::from_rotation_y(random.range(-0.1, 0.1)),
            Vec3::new(0.4, 0.3, 3.),
        ));
        for side in [-1., 1.] {
            decals.push(decal(
                Vec3::new(side * 6., 2.5, z),
                Quat::from_rotation_z(side * std::f32::consts::FRAC_PI_2),
                Vec3::new(2., 0.5, 2.5),
            ));
        }
    }
    for (label, eye, target) in [
        ("corridor", Vec3::new(0., 2.5, 6.), Vec3::new(0., 2., -100.)),
        (
            "corridor, toward a wall",
            Vec3::new(-2., 2.5, -300.),
            Vec3::new(5., 3., -340.),
        ),
    ] {
        let camera = Camera {
            label,
            view: camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            projection: crate::perspective(1.1, 16. / 9., 0.1),
            screen: [1920, 1080],
        };
        judge(&device, &queue, &mut random, &camera, &lights, &decals);
    }
    // Every light ends within the first depth slice (5 m), so the slicing
    // has no farther light to reach.
    let camera = Camera {
        label: "lights within the first slice",
        view: camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y),
        projection: crate::perspective(1.2, 16. / 9., 0.1),
        screen: [1280, 720],
    };
    let lights: Vec<_> = (0..100)
        .map(|_| {
            let mut light = random_light(&mut random, Vec3::new(0., 0., -2.), Vec3::splat(1.5));
            light.range = random.range(0.3, 1.4);
            light
        })
        .collect();
    judge(&device, &queue, &mut random, &camera, &lights, &[]);
    // Decals alone: the slicing reaches as far as the farthest decal.
    let decals: Vec<_> = (0..100)
        .map(|_| random_decal(&mut random, Vec3::new(0., 0., -40.), Vec3::splat(30.)))
        .collect();
    let camera = Camera {
        label: "decals alone",
        ..camera
    };
    judge(&device, &queue, &mut random, &camera, &[], &decals);
    // Orthographic, reversed Z (near 1, far 0).
    let eye = Vec3::new(10., 30., 10.);
    let camera = Camera {
        label: "orthographic",
        view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: camera::rh::proj::directx::orthographic(-40., 40., -25., 25., 200., 0.5),
        screen: [1600, 1000],
    };
    let lights: Vec<_> = (0..200)
        .map(|_| random_light(&mut random, Vec3::ZERO, Vec3::splat(40.)))
        .collect();
    let decals: Vec<_> = (0..100)
        .map(|_| random_decal(&mut random, Vec3::ZERO, Vec3::splat(40.)))
        .collect();
    judge(&device, &queue, &mut random, &camera, &lights, &decals);
    // Orthographic with its near plane 40 m behind the eye: lights behind the
    // eye reach what it sees.
    let camera = Camera {
        label: "orthographic, near plane behind the eye",
        projection: camera::rh::proj::directx::orthographic(-40., 40., -25., 25., 200., -40.),
        ..camera
    };
    let lights: Vec<_> = (0..200)
        .map(|_| random_light(&mut random, eye, Vec3::splat(40.)))
        .collect();
    let decals: Vec<_> = (0..100)
        .map(|_| random_decal(&mut random, eye, Vec3::splat(40.)))
        .collect();
    judge(&device, &queue, &mut random, &camera, &lights, &decals);
}

// A cluster past CLUSTER_MOST_ITEMS keeps its first items, live lights
// before baked lights before decals, as the shader's cluster_range reads
// no more; the next cluster's list is unchanged.
#[test]
fn a_full_cluster_keeps_its_live_lights_then_its_baked_lights() {
    let most = CLUSTER_MOST_ITEMS as u32;
    let mut pairs: Vec<(u32, u32)> = (0..most - 2).map(|light| (0, light)).collect();
    pairs.push((1, 7));
    pairs.extend((0..3).map(|light| (0, (most + light) | BAKED)));
    pairs.extend((0..2).map(|decal| (0, decal | DECAL)));
    pairs.push((1, 9 | DECAL));
    let (mut cursor, mut words) = (Vec::new(), Vec::new());
    pack(2, &pairs, &mut cursor, &mut words);
    let data = &words[GRID_WORDS..];
    let header = |cluster: usize| &data[cluster * CLUSTER_HEADER_WORDS..][..CLUSTER_HEADER_WORDS];
    assert_eq!(header(0)[1..], [most - 2, 2, 0]);
    assert_eq!(header(1)[1..], [1, 0, 1]);
    let first = header(0)[0] as usize;
    let live: Vec<u32> = (0..most - 2).collect();
    assert_eq!(data[first..first + live.len()], live);
    assert_eq!(data[first + live.len()..][..2], [most, most + 1]);
    let next = header(1)[0] as usize;
    assert_eq!(next, first + CLUSTER_MOST_ITEMS);
    assert_eq!(data[next..], [7, 9]);
}

// Plausible defects: a cell the CPU's grid and the shader's lookup place
// differently, at a face or along an axis; a decal whose turned box
// overlaps a cell its separating-axis test leaves out; a light or decal
// that reaches the box but not the cluster a point outside it takes. The
// oracle is the brute-force distance, angle and containment test of
// `judge`, at points inside the cascades' box (on cell faces and corners
// too), and outside it. A dynamic GI probe ray's hit takes the grid's
// cluster.
#[test]
fn every_light_and_decal_reaching_a_point_is_in_its_world_cell() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut random = Random(0x9e37_79b9);
    // A wide, low box, as cascades about a camera are, and a thin one.
    for (label, extent) in [
        (
            "wide box",
            BoxVolume {
                min: Vec3::new(-48., -6., -40.),
                max: Vec3::new(48., 18., 40.),
            },
        ),
        (
            "thin box",
            BoxVolume {
                min: Vec3::new(-20., 0., -3.),
                max: Vec3::new(20., 0.5, 3.),
            },
        ),
    ] {
        let center = (extent.min + extent.max) * 0.5;
        let half = (extent.max - extent.min) * 0.5;
        let lights: Vec<_> = (0..200)
            .map(|_| random_light(&mut random, center, half * 1.3))
            .collect();
        let decals: Vec<_> = (0..100)
            .map(|_| random_decal(&mut random, center, half * 1.3))
            .collect();
        let world = WorldGrid::over(&extent);
        assert!(u64::from(world.cells()) <= VOLUME_GRID_CELLS, "{label}");
        let mut samples = Vec::new();
        while samples.len() < 4096 {
            let point = match samples.len() % 4 {
                // Anywhere about the box, some outside it.
                0 => {
                    center
                        + half
                            * 1.5
                            * Vec3::new(
                                random.range(-1., 1.),
                                random.range(-1., 1.),
                                random.range(-1., 1.),
                            )
                }
                // On a cell's face, edge or corner.
                1 => {
                    let cell = Vec3::new(random.unit(), random.unit(), random.unit())
                        * world.dimensions.as_vec3();
                    world.origin + cell.floor() * world.side
                }
                2 => {
                    let light = &lights[samples.len() % lights.len()];
                    light.position + random.direction() * light.range * random.unit().sqrt()
                }
                _ => point_in(&mut random, &decals[samples.len() % decals.len()]),
            };
            samples.push((point, [0.; 2]));
        }
        // The lookup reads no view for a world grid.
        let camera = Camera {
            label,
            view: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            screen: [1, 1],
        };
        judge_samples(
            (&device, &queue),
            &camera,
            (&lights, &decals),
            (&samples, Some(&world.bounds())),
            |clusters, scene| {
                clusters.grid(&device, &queue, &scene.lights, true, &scene.decals, &extent);
            },
        );
    }
}

// Plausible defect: a decal's box against a cell's box decided by its
// bounding sphere or its axis-aligned bounds, which list a turned flat
// marking in cells it never touches, or a separating-axis test that drops
// a cell it does touch. Oracle: containment of points sampled densely
// through the decal's box: a cell holding one overlaps; a cell the decal's
// box, a 0.05 m marking turned 45 degrees, passes well clear of does not.
#[test]
fn a_turned_flat_decal_overlaps_only_the_cells_it_crosses() {
    let marking = decal(
        Vec3::new(0.5, 0.5, 0.5),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
        Vec3::new(4., 0.05, 0.4),
    );
    let unit = |x: f32, y: f32, z: f32| BoxVolume {
        min: Vec3::new(x, y, z),
        max: Vec3::new(x + 1., y + 1., z + 1.),
    };
    let mut random = Random(7);
    for _ in 0..2000 {
        let point = point_in(&mut random, &marking);
        let floor = point.floor();
        assert!(
            unit(floor.x, floor.y, floor.z).overlaps_decal(&marking),
            "{point} is in the decal"
        );
    }
    // Above and below its plane, and beside it across its width, which its
    // bounding sphere reaches and its axis-aligned bounds cover.
    for cell in [
        unit(0., 1., 0.),
        unit(0., -1., 0.),
        unit(1., 0., 1.),
        unit(-1., 0., -1.),
    ] {
        assert!(!cell.overlaps_decal(&marking), "{cell:?}");
    }
}
