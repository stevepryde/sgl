//! Clusters judged by brute force, through the production lists, upload,
//! light culling and shader lookup.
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

/// One camera to judge: its view and unjittered raster projection at
/// `screen` pixels, with optional subpixel jitter and an unclipped
/// projection where an oblique reflection plane clips `projection`.
#[derive(Clone, Copy)]
struct Camera {
    label: &'static str,
    view: Mat4,
    projection: Mat4,
    unclipped: Option<Mat4>,
    jitter: [f32; 2],
    screen: [u32; 2],
}

impl Camera {
    fn plain(label: &'static str, view: Mat4, projection: Mat4, screen: [u32; 2]) -> Self {
        Self {
            label,
            view,
            projection,
            unclipped: None,
            jitter: [0.; 2],
            screen,
        }
    }

    /// The rasterized view-projection (`vertex.wgsl` adds `2 * jitter * w`).
    fn raster(&self) -> Mat4 {
        Mat4::from_translation(Vec3::new(2. * self.jitter[0], 2. * self.jitter[1], 0.))
            * self.projection
            * self.view
    }
}

/// A point the camera sees and the pixel it lands on, or None.
fn seen(camera: &Camera, point: Vec3) -> Option<[f32; 2]> {
    let orthographic = camera.projection.w_axis.w == 1.;
    let clip = camera.raster() * point.extend(1.);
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
    let inverse = camera.raster().inverse();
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

/// The production shader's cluster range for each sample, over `clusters`.
fn look_up(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &Camera,
    clusters: &wgpu::Buffer,
    samples: &[(Vec3, [f32; 2])],
) -> Vec<[u32; 3]> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cluster lookup"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"{}
@group(0) @binding(3) var<storage,read> samples:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> ranges:array<ClusterRange>;
@compute @workgroup_size(64) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {{
 if id.x<arrayLength(&ranges) {{
  ranges[id.x]=cluster_range(samples[id.x*2u].xyz,samples[id.x*2u+1u].xy);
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
    let view = buffer(
        device,
        "lookup view",
        bytemuck::bytes_of(&view_uniform(camera)),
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
    let ranges = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (samples.len() * std::mem::size_of::<[u32; 3]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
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
                resource: clusters.as_entire_binding(),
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
    queue.submit([encoder.finish()]);
    crate::test_support::read_words(device, queue, &ranges)
        .chunks_exact(3)
        .map(|range| [range[0], range[1], range[2]])
        .collect()
}

/// The camera's view uniform, carrying its unjittered raster projection and
/// subpixel jitter as `prepare` writes them.
fn view_uniform(camera: &Camera) -> ViewUniform {
    ViewUniform {
        view: camera.view.to_cols_array_2d(),
        projection: camera.projection.to_cols_array_2d(),
        jitter: camera.jitter,
        viewport: camera.screen.map(|side| side as f32),
        ..bytemuck::Zeroable::zeroed()
    }
}

/// An opaque plane: its unit normal and offset (`normal · x + offset` is
/// 0 on it), seen from either side.
type Plane = (Vec3, f32);

/// The camera's reversed-Z device depth at each pixel's centre, rows top
/// to bottom, of the nearest of `planes` its ray meets; 0, the sky's,
/// where it meets none.
fn depths(camera: &Camera, planes: &[Plane]) -> Vec<f32> {
    let clip = camera.raster();
    let inverse = clip.inverse();
    let [width, height] = camera.screen;
    let mut depths = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let ndc = Vec2::new(
                (x as f32 + 0.5) / width as f32 * 2. - 1.,
                1. - (y as f32 + 0.5) / height as f32 * 2.,
            );
            let origin = inverse.project_point3(ndc.extend(1.));
            let toward = inverse.project_point3(ndc.extend(0.5)) - origin;
            let nearest = planes
                .iter()
                .map(|&(normal, offset)| -(normal.dot(origin) + offset) / normal.dot(toward))
                .filter(|t| t.is_finite() && *t > 0.)
                .min_by(f32::total_cmp);
            let depth = nearest.map_or(0., |t| clip.project_point3(origin + toward * t).z);
            depths.push(if depth > 0. && depth <= 1. { depth } else { 0. });
        }
    }
    depths
}

/// Points on the opaque surfaces `depths` holds, at pixel centres, and
/// their pixels: where the opaque stage shades, through the tiles'
/// masked lists.
fn surface_samples(
    random: &mut Random,
    camera: &Camera,
    depths: &[f32],
    count: usize,
) -> Vec<(Vec3, [f32; 2])> {
    let inverse = camera.raster().inverse();
    let [width, height] = camera.screen;
    let mut samples = Vec::new();
    for _ in 0..count * 8 {
        if samples.len() == count {
            break;
        }
        let x = ((random.unit() * width as f32) as u32).min(width - 1);
        let y = ((random.unit() * height as f32) as u32).min(height - 1);
        let depth = depths[(y * width + x) as usize];
        if depth == 0. {
            continue;
        }
        let pixel = [x as f32 + 0.5, y as f32 + 0.5];
        let ndc = Vec2::new(
            pixel[0] / width as f32 * 2. - 1.,
            1. - pixel[1] / height as f32 * 2.,
        );
        samples.push((inverse.project_point3(ndc.extend(depth)), pixel));
    }
    samples
}

/// Fills `clusters`' tiles over the camera's depth `depths` with the light
/// culling stage's shader, as the stage binds it, into `target`: the
/// clusters' buffer, or a copy of its start too short for every tile's
/// lists.
fn cull(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    camera: &Camera,
    scene: &Scene,
    clusters: &Clusters,
    depths: &[f32],
    target: &wgpu::Buffer,
) {
    let Some(tiles) = clusters.tile_layout() else {
        return;
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("light culling"),
        source: wgpu::ShaderSource::Wgsl(
            shading::compose(&[&crate::stages::light_culling::LIGHT_CULLING]).into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some(crate::stages::light_culling::ENTRY),
        compilation_options: Default::default(),
        cache: None,
    });
    let depth = crate::test_support::depth_texture(device, queue, camera.screen, depths);
    let view = buffer(
        device,
        "culling view",
        bytemuck::bytes_of(&view_uniform(camera)),
        wgpu::BufferUsages::UNIFORM,
    );
    let allocated = buffer(device, "allocated", &[0; 4], wgpu::BufferUsages::STORAGE);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: view.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&depth),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scene.lights.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: scene.decals.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: target.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: allocated.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    if target != clusters.buffer() {
        encoder.copy_buffer_to_buffer(clusters.buffer(), 0, target, 0, target.size());
    }
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(tiles.tiles[0], tiles.tiles[1], 1);
    }
    queue.submit([encoder.finish()]);
}

/// Lists `lights` and `decals` as the camera's tiles over the opaque
/// `planes` and checks every sample, near the lights and decals, anywhere
/// in front of or behind the planes, and on them.
fn judge(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    random: &mut Random,
    camera: &Camera,
    (lights, decals): (&[Light], &[Decal]),
    planes: &[Plane],
) {
    let depths = depths(camera, planes);
    let mut samples = samples(random, camera, lights, decals);
    samples.extend(surface_samples(random, camera, &depths, 1024));
    judge_samples(
        (device, queue),
        camera,
        (lights, decals),
        (&samples, None),
        |clusters, scene| {
            camera_tiles(device, queue, camera, clusters, scene);
            cull(
                (device, queue),
                camera,
                scene,
                clusters,
                &depths,
                clusters.buffer(),
            );
            None
        },
    );
}

/// The camera's candidates, as prepare lists them.
fn camera_tiles(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &Camera,
    clusters: &mut Clusters,
    scene: &Scene,
) {
    clusters.tiles(
        device,
        queue,
        &scene.lights,
        true,
        &scene.decals,
        camera.view,
        camera.unclipped.unwrap_or(camera.projection),
        camera.screen,
    );
}

/// Lists `lights` and `decals` in clusters `build` makes of a scene that
/// holds them, and checks that each of `samples` finds through the
/// shader's lookup, seen from `camera`, every light that reaches it and
/// every decal that holds it; beyond the box `beyond`, only those that
/// reach the box too. `build` may return a buffer the clusters were
/// written to in place of their own. Returns each sample's lights and
/// decals, by index in `lights` and `decals`.
fn judge_samples(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    camera: &Camera,
    (lights, decals): (&[Light], &[Decal]),
    (samples, beyond): (&[(Vec3, [f32; 2])], Option<&BoxVolume>),
    build: impl FnOnce(&mut Clusters, &Scene) -> Option<wgpu::Buffer>,
) -> Vec<(Vec<usize>, Vec<usize>)> {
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
    // The decals' records, as a frame's prepare writes them.
    scene.upload_decals(device, queue);
    let mut clusters = Clusters::new(device, "judged clusters");
    let written = build(&mut clusters, &scene);
    let written = written.as_ref().unwrap_or(clusters.buffer());
    let ranges = look_up(device, queue, camera, written, samples);
    let words = crate::test_support::read_words(device, queue, written);
    let data = &words[GRID_WORDS..];
    let (mut reached, mut covered) = (0, 0);
    let mut listed = Vec::with_capacity(samples.len());
    // Mark each sample's listed lights and decals by scene index, then clear them.
    let mut light_marks = vec![false; ids.iter().map(|id| id.index() + 1).max().unwrap_or(0)];
    let mut decal_marks = vec![false; decal_ids.iter().map(|id| id.index() + 1).max().unwrap_or(0)];
    for ((point, pixel), [first, light_count, decal_count]) in samples.iter().zip(ranges) {
        let first = first as usize;
        let lights_end = first + light_count as usize;
        let decals_end = lights_end + decal_count as usize;
        for &item in &data[first..lights_end] {
            if let Some(mark) = light_marks.get_mut(item as usize) {
                *mark = true;
            }
        }
        for &decal in &data[lights_end..decals_end] {
            if let Some(mark) = decal_marks.get_mut(decal as usize) {
                *mark = true;
            }
        }
        let outside = beyond.filter(|bounds| point.clamp(bounds.min, bounds.max) != *point);
        let mut sample_lights = Vec::new();
        for (index, (light, id)) in lights.iter().zip(&ids).enumerate() {
            let found = light_marks[id.index()];
            if found {
                sample_lights.push(index);
            }
            if !reaches(light, *point) || outside.is_some_and(|bounds| !bounds.reaches(light)) {
                continue;
            }
            reached += 1;
            assert!(
                found,
                "{}: {light:?} reaches {point} (pixel {pixel:?}) but is not in its cluster's lights",
                camera.label,
            );
        }
        let mut sample_decals = Vec::new();
        for (index, (decal, id)) in decals.iter().zip(&decal_ids).enumerate() {
            let found = decal_marks[id.index()];
            if found {
                sample_decals.push(index);
            }
            if !inside(decal, *point) || outside.is_some_and(|bounds| !bounds.overlaps_decal(decal))
            {
                continue;
            }
            covered += 1;
            assert!(
                found,
                "{}: {decal:?} holds {point} (pixel {pixel:?}) but is not in its cluster's decals",
                camera.label,
            );
        }
        for &item in &data[first..lights_end] {
            if let Some(mark) = light_marks.get_mut(item as usize) {
                *mark = false;
            }
        }
        for &decal in &data[lights_end..decals_end] {
            if let Some(mark) = decal_marks.get_mut(decal as usize) {
                *mark = false;
            }
        }
        listed.push((sample_lights, sample_decals));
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
    listed
}

/// Opaque planes about a random camera at `eye`: a floor below it and a
/// wall across its view, some way off.
fn random_planes(random: &mut Random, eye: Vec3) -> Vec<Plane> {
    let floor = eye.y - random.range(0.5, 10.);
    let normal = Vec3::new(random.range(-1., 1.), 0., random.range(-1., 1.)).normalize_or(Vec3::X);
    let wall = eye + normal * random.range(5., 80.);
    vec![(Vec3::Y, -floor), (normal, -normal.dot(wall))]
}

// Plausible defects: a tile's planes, box, slices or depth bounds that the
// shader's culling and its lookup place differently; a spot's cone or
// sphere, a rectangle's face or a decal's box test that drops a tile it
// reaches; a list's header that counts the wrong kind; a point in front of
// or behind the opaque surface (fog, glass) taking a list culled to the
// surface. The oracle is a brute-force distance and angle test of every
// light, and a containment test of every decal's box, against points the
// camera sees: near the lights, inside the decals, on the opaque planes
// whose depth the culling reads, and anywhere in front of or behind them.
#[test]
fn every_light_and_decal_reaching_a_point_is_in_its_tile() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut random = Random(0x2545_f491);
    for (index, screen) in [[1920, 1080], [333, 777], [64, 48], [1, 1]]
        .into_iter()
        .enumerate()
    {
        for round in 0..2 {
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
            let jitter = if round == 0 {
                [
                    random.range(-0.5, 0.5) / screen[0] as f32,
                    random.range(-0.5, 0.5) / screen[1] as f32,
                ]
            } else {
                [0.; 2]
            };
            let camera = Camera {
                jitter,
                ..Camera::plain(
                    ["1920x1080", "333x777", "64x48", "1x1"][index],
                    camera::rh::view::look_at_mat4(eye, target, up),
                    crate::perspective(random.range(0.3, 2.), aspect, random.range(0.05, 1.)),
                    screen,
                )
            };
            let lights: Vec<_> = (0..200)
                .map(|_| random_light(&mut random, eye, Vec3::splat(60.)))
                .collect();
            let decals: Vec<_> = (0..100)
                .map(|_| random_decal(&mut random, eye, Vec3::splat(60.)))
                .collect();
            // The second round sees only the sky, as the two-pass form's
            // culling before its G-buffer pass does.
            let planes = if round == 0 {
                random_planes(&mut random, eye)
            } else {
                Vec::new()
            };
            judge(
                &device,
                &queue,
                &mut random,
                &camera,
                (&lights, &decals),
                &planes,
            );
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
    // Its floor, walls and ceiling.
    let corridor = [
        (Vec3::Y, 0.),
        (Vec3::X, 6.),
        (Vec3::NEG_X, 6.),
        (Vec3::NEG_Y, 9.),
    ];
    for (label, eye, target) in [
        ("corridor", Vec3::new(0., 2.5, 6.), Vec3::new(0., 2., -100.)),
        (
            "corridor, toward a wall",
            Vec3::new(-2., 2.5, -300.),
            Vec3::new(5., 3., -340.),
        ),
    ] {
        let camera = Camera::plain(
            label,
            camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            crate::perspective(1.1, 16. / 9., 0.1),
            [1280, 720],
        );
        judge(
            &device,
            &queue,
            &mut random,
            &camera,
            (&lights, &decals),
            &corridor,
        );
    }
    // Decals alone.
    let camera = Camera::plain(
        "decals alone",
        camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y),
        crate::perspective(1.2, 16. / 9., 0.1),
        [1280, 720],
    );
    let decals: Vec<_> = (0..100)
        .map(|_| random_decal(&mut random, Vec3::new(0., 0., -40.), Vec3::splat(30.)))
        .collect();
    let ground = [(Vec3::Y, 5.)];
    judge(
        &device,
        &queue,
        &mut random,
        &camera,
        (&[], &decals),
        &ground,
    );
    // Orthographic, reversed Z (near 1, far 0).
    let eye = Vec3::new(10., 30., 10.);
    let camera = Camera::plain(
        "orthographic",
        camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        camera::rh::proj::directx::orthographic(-40., 40., -25., 25., 200., 0.5),
        [800, 500],
    );
    let lights: Vec<_> = (0..200)
        .map(|_| random_light(&mut random, Vec3::ZERO, Vec3::splat(40.)))
        .collect();
    let decals: Vec<_> = (0..100)
        .map(|_| random_decal(&mut random, Vec3::ZERO, Vec3::splat(40.)))
        .collect();
    let ground = [(Vec3::Y, 10.)];
    judge(
        &device,
        &queue,
        &mut random,
        &camera,
        (&lights, &decals),
        &ground,
    );
    // Orthographic with its near plane 40 m behind the eye: lights behind the
    // eye reach what it sees, and so does the ground there.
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
    let ground = [(Vec3::Y, -45.)];
    judge(
        &device,
        &queue,
        &mut random,
        &camera,
        (&lights, &decals),
        &ground,
    );
    // A cropped, flipped and oblique reflected camera (`view::reflected_camera`).
    let viewer_eye = Vec3::new(2., 4., 12.);
    let viewer = crate::Camera {
        view: camera::rh::view::look_at_mat4(viewer_eye, Vec3::new(0., 1., -10.), Vec3::Y),
        projection: crate::perspective(1.1, 16. / 9., 0.1),
        eye: viewer_eye,
    };
    let mirror_normal = Vec3::new(0.15, 1., 0.1).normalize();
    let mirror_plane = mirror_normal.extend(0.);
    let reflected = crate::view::reflected_camera::camera(
        &viewer,
        mirror_plane,
        crate::view::reflected_camera::Rect {
            min: Vec2::new(-0.6, -0.7),
            max: Vec2::new(0.4, 0.3),
        },
    );
    let clipped =
        crate::view::reflected_camera::oblique(reflected.projection, reflected.view, mirror_plane)
            .expect("mirror plane lies in front of the reflected frustum");
    let reflected_cam = Camera {
        label: "cropped oblique reflected",
        view: reflected.view,
        projection: clipped,
        unclipped: Some(reflected.projection),
        jitter: [0.; 2],
        screen: [480, 320],
    };
    let center = Vec3::new(0., 6., -8.);
    let lights: Vec<_> = (0..200)
        .map(|_| random_light(&mut random, center, Vec3::new(25., 12., 25.)))
        .collect();
    let decals: Vec<_> = (0..100)
        .map(|_| random_decal(&mut random, center, Vec3::new(25., 12., 25.)))
        .collect();
    let ceiling_and_wall = [(Vec3::NEG_Y, 14.), (Vec3::Z, 24.)];
    judge(
        &device,
        &queue,
        &mut random,
        &reflected_cam,
        (&lights, &decals),
        &ceiling_and_wall,
    );
}

/// A wall 10 m ahead of a camera at the origin looking down -z, and what
/// lights it: the camera, the wall and its depth.
fn wall() -> (Camera, Vec<Plane>) {
    (
        Camera::plain(
            "wall",
            camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y),
            crate::perspective(1.1, 16. / 9., 0.1),
            [1920, 1080],
        ),
        vec![(Vec3::Z, 10.)],
    )
}

/// A light of `shape` at `position` with `range`.
fn light(position: Vec3, shape: LightShape, range: f32) -> Light {
    Light {
        position,
        shape,
        color: [1.; 3],
        intensity: 1.,
        range,
        specular: 1.,
        casts_shadow: false,
        ..Default::default()
    }
}

// Plausible defects: a tile whose opaque pixels' depths are not used, so it
// lists a light wholly behind or in front of its surfaces; a spot listed by
// its range's sphere alone, or a rectangle wherever its range reaches,
// behind its face too; a decal listed by its bounding sphere, which lights
// the wall a flat marking juts from 59 times its thickness above and below
// it; and, in getting those, a point in front of the wall (fog, glass) or
// behind it that loses one. Oracle: the geometry of each light and decal
// against points on the wall, and the brute-force test of `judge_samples`
// against points on and about the wall.
#[test]
fn a_tile_lists_for_its_surfaces_only_what_reaches_them() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let (camera, planes) = wall();
    let point = LightShape::Point {
        radius: LightShape::DEFAULT_RADIUS,
    };
    let spot = |direction: Vec3, outer_angle: f32| LightShape::Spot {
        direction,
        inner_angle: 0.,
        outer_angle,
        radius: LightShape::DEFAULT_RADIUS,
    };
    let lights = [
        // Behind the wall, 11 to 17 m away.
        light(Vec3::new(0., 0., -14.), point, 3.),
        // In front of it, 3 to 7 m away.
        light(Vec3::new(-3., 1., -5.), point, 2.),
        // A narrow spot 1 m before the wall, on it at its centre.
        light(Vec3::new(0., 0., -9.), spot(Vec3::NEG_Z, 0.1), 5.),
        // A wide one to its right.
        light(Vec3::new(5., 0., -9.), spot(Vec3::NEG_Z, 1.5), 3.),
        // A rectangle half a metre before the wall, facing away from it.
        light(
            Vec3::new(-5., 0., -9.5),
            LightShape::Rect {
                direction: Vec3::Z,
                width_axis: Vec3::X,
                width: 1.,
                height: 1.,
            },
            3.,
        ),
    ];
    let decals = [
        // A flat marking jutting from the wall below its centre, 4 m wide,
        // 0.4 m deep and 2 cm thick.
        decal(
            Vec3::new(0., -2., -10.),
            Quat::IDENTITY,
            Vec3::new(4., 0.02, 0.4),
        ),
        // A box behind the wall.
        decal(Vec3::new(0., 2., -15.), Quat::IDENTITY, Vec3::splat(2.)),
    ];
    let depths = depths(&camera, &planes);
    let mut random = Random(0x051a_b1e5);
    let mut on_wall = surface_samples(&mut random, &camera, &depths, 8192);
    // Where the narrow spot lights the wall, and the marking meets it.
    on_wall.extend((0..256).filter_map(|index| {
        let point = if index % 2 == 0 {
            let (sin, cos) = random.range(0., std::f32::consts::TAU).sin_cos();
            Vec3::new(cos, sin, 0.) * random.range(0., 0.09) + Vec3::new(0., 0., -10.)
        } else {
            Vec3::new(random.range(-1.9, 1.9), random.range(-2.009, -1.991), -10.)
        };
        seen(&camera, point).map(|pixel| (point, pixel))
    }));
    let mut samples = on_wall.clone();
    samples.extend(self::samples(&mut random, &camera, &lights, &decals));
    // Fog and glass in front of the wall, before the lights there.
    samples.extend((0..256).filter_map(|_| {
        let point = Vec3::new(
            random.range(-3., 3.),
            random.range(-2., 2.),
            random.range(-9.9, -1.),
        );
        seen(&camera, point).map(|pixel| (point, pixel))
    }));
    let listed = judge_samples(
        (&device, &queue),
        &camera,
        (&lights, &decals),
        (&samples, None),
        |clusters, scene| {
            camera_tiles(&device, &queue, &camera, clusters, scene);
            cull(
                (&device, &queue),
                &camera,
                scene,
                clusters,
                &depths,
                clusters.buffer(),
            );
            None
        },
    );
    for ((point, pixel), (lights_listed, decals_listed)) in on_wall.iter().zip(&listed) {
        let beside = |center: Vec3| (*point - center).truncate().length();
        let absent = [
            (0, "the light behind the wall", true),
            (1, "the light in front of the wall", true),
            (
                2,
                "the narrow spot, a metre off its axis",
                beside(Vec3::new(0., 0., -10.)) > 1.,
            ),
            // Its range meets the wall 2.83 m about its centre; a tile there
            // is 0.37 m a side.
            (
                3,
                "the wide spot, past its range",
                beside(Vec3::new(5., 0., -10.)) > 3.5,
            ),
            (4, "the rectangle, behind its face", true),
        ];
        for (light, what, away) in absent {
            assert!(
                !away || !lights_listed.contains(&light),
                "{point} (pixel {pixel:?}) on the wall lists {what}",
            );
        }
        assert!(
            (point.y + 2.).abs() <= 0.6 || !decals_listed.contains(&0),
            "{point} (pixel {pixel:?}) on the wall lists the marking",
        );
        assert!(
            !decals_listed.contains(&1),
            "{point} (pixel {pixel:?}) on the wall lists the box behind it",
        );
    }
}

// Plausible defect: a tile whose lists do not fit the clusters' buffer
// left empty, or reading past it, where it must take every candidate.
// Oracle: the brute-force test of `judge_samples`, through a copy of the
// clusters' start with room for the tiles' headers and a few items.
#[test]
fn a_tile_without_room_takes_every_candidate() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let (camera, planes) = wall();
    let mut random = Random(0x0ddb_a110);
    let lights: Vec<_> = (0..100)
        .map(|_| random_light(&mut random, Vec3::new(0., 0., -10.), Vec3::new(8., 5., 4.)))
        .collect();
    let decals: Vec<_> = (0..50)
        .map(|_| random_decal(&mut random, Vec3::new(0., 0., -10.), Vec3::new(8., 5., 4.)))
        .collect();
    let depths = depths(&camera, &planes);
    let mut samples = samples(&mut random, &camera, &lights, &decals);
    samples.extend(surface_samples(&mut random, &camera, &depths, 1024));
    judge_samples(
        (&device, &queue),
        &camera,
        (&lights, &decals),
        (&samples, None),
        |clusters, scene| {
            camera_tiles(&device, &queue, &camera, clusters, scene);
            let tiles = clusters.tile_layout().unwrap();
            let words = GRID_WORDS
                + CLUSTER_HEADER_WORDS
                + tiles.candidates as usize
                + (tiles.tiles[0] * tiles.tiles[1]) as usize * CLUSTER_TILE_WORDS
                + 64;
            let short = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("short clusters"),
                size: (words * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            cull((&device, &queue), &camera, scene, clusters, &depths, &short);
            Some(short)
        },
    );
}

// A cluster past CLUSTER_MOST_ITEMS keeps its first items, lights
// before decals. The next cluster's list is unchanged.
#[test]
fn a_full_cluster_keeps_its_lights_then_the_decals_that_fit() {
    let most = CLUSTER_MOST_ITEMS as u32;
    let mut pairs: Vec<(u32, u32)> = (0..most - 2).map(|light| (0, light)).collect();
    pairs.push((1, 7));
    pairs.extend((11..14).map(|decal| (0, decal | DECAL)));
    pairs.push((1, 9 | DECAL));
    let (mut cursor, mut words) = (Vec::new(), Vec::new());
    pack(2, &pairs, &mut cursor, &mut words);
    let data = &words[GRID_WORDS..];
    let header = |cluster: usize| &data[cluster * CLUSTER_HEADER_WORDS..][..CLUSTER_HEADER_WORDS];
    assert_eq!(header(0)[1..], [most - 2, 2]);
    assert_eq!(header(1)[1..], [1, 1]);
    let first = header(0)[0] as usize;
    let lights: Vec<u32> = (0..most - 2).collect();
    assert_eq!(data[first..first + lights.len()], lights);
    assert_eq!(data[first + lights.len()..][..2], [11, 12]);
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
        let camera = Camera::plain(label, Mat4::IDENTITY, Mat4::IDENTITY, [1, 1]);
        judge_samples(
            (&device, &queue),
            &camera,
            (&lights, &decals),
            (&samples, Some(&world.bounds())),
            |clusters, scene| {
                clusters.grid(&device, &queue, &scene.lights, true, &scene.decals, &extent);
                None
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

// Plausible defect: when frame 2 has a point light in view but no decal
// survives frustum culling (`has_decals() == false`), skipping the preliminary
// sky-depth cull leaves frame 1's tile headers in the buffer; without clamping
// tile counts against `candidates` in `cluster_tile_range`, stale decals leak
// into frame 2's G-buffer pass.
#[test]
fn tiles_tracks_has_decals_and_clamps_stale_tile_counts() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let screen = [64, 64];
    let camera = Camera::plain(
        "stale-decal-guard",
        Mat4::IDENTITY,
        crate::perspective(1., 1., 0.1),
        screen,
    );
    let mut scene = Scene::new(&device, &queue);
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0., 0., -2.),
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                intensity: 5.,
                range: 10.,
                ..Default::default()
            },
        )
        .unwrap();
    let img = scene
        .add_decal_image(crate::asset::Image::Rgba8(image::RgbaImage::new(1, 1)))
        .unwrap();
    let in_view = Decal {
        base_color: img,
        ..decal(Vec3::new(0., 0., -2.), Quat::IDENTITY, Vec3::splat(2.))
    };
    let decal_id = scene.add_decal(&device, &queue, in_view).unwrap();
    scene.upload_decals(&device, &queue);

    let mut clusters = Clusters::new(&device, "stale decal test");
    assert!(!clusters.has_decals());

    // Frame 1: both light and decal in view; sky-depth cull populates tiles.
    camera_tiles(&device, &queue, &camera, &mut clusters, &scene);
    assert!(clusters.has_decals());
    assert!(clusters.tile_layout().is_some());
    let sky = vec![0.0f32; (screen[0] * screen[1]) as usize];
    cull(
        (&device, &queue),
        &camera,
        &scene,
        &clusters,
        &sky,
        clusters.buffer(),
    );
    let sample = [(Vec3::new(0., 0., -2.), [32.5, 32.5])];
    let frame1 = look_up(&device, &queue, &camera, clusters.buffer(), &sample);
    assert_eq!(frame1[0][1], 1, "frame 1 sees the light");
    assert_eq!(frame1[0][2], 1, "frame 1 sees the decal");

    // Frame 2: move decal behind camera while point light remains in view.
    let out_of_view = Decal {
        position: Vec3::new(0., 0., 50.),
        ..in_view
    };
    scene.set_decal(&queue, decal_id, out_of_view).unwrap();
    scene.upload_decals(&device, &queue);
    camera_tiles(&device, &queue, &camera, &mut clusters, &scene);
    assert!(
        !clusters.has_decals(),
        "decal moved out of frustum must clear has_decals"
    );
    assert!(
        clusters.tile_layout().is_some(),
        "point light stays in frustum so tile grid stays active"
    );
    // Deliberately do NOT run `cull(...)` here (simulating skipped CullDepth::Sky):
    // tile headers still contain stale Frame 1 bytes, yet lookup must clamp
    // decals to 0 because candidate decals == 0.
    let frame2_before_cull = look_up(&device, &queue, &camera, clusters.buffer(), &sample);
    assert_eq!(
        frame2_before_cull[0][2], 0,
        "stale tile decal count must be clamped to 0 when no decal candidate exists"
    );

    // `list` and `grid` also reset `has_decals`.
    scene.set_decal(&queue, decal_id, in_view).unwrap();
    camera_tiles(&device, &queue, &camera, &mut clusters, &scene);
    assert!(clusters.has_decals());
    clusters.list(
        &device,
        &queue,
        &scene.lights,
        true,
        |_| true,
        &scene.decals,
        |_| true,
    );
    assert!(!clusters.has_decals());
    camera_tiles(&device, &queue, &camera, &mut clusters, &scene);
    assert!(clusters.has_decals());
    clusters.grid(
        &device,
        &queue,
        &scene.lights,
        true,
        &scene.decals,
        &BoxVolume {
            min: Vec3::splat(-5.),
            max: Vec3::splat(5.),
        },
    );
    assert!(!clusters.has_decals());
}
