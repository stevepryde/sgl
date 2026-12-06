//! The pass over the analytic plane-and-wall fixture (`test_geometry`), and
//! the kept result's read over authored texels.
use super::{Inputs, ScreenIndirect};
use crate::settings::ScreenSpaceIndirect;
use crate::stages::opaque::ambient_occlusion::AmbientOcclusion;
use crate::stages::opaque::test_geometry::{PlaneAndWall, Wall, plane_and_wall, wall_visibility};
use crate::view::history::{CameraFrame, HistoryFrame};
use glam::{Mat4, Vec3, Vec4};

const SIZE: [u32; 2] = [129, 113];
/// The least reach the pass takes, which the fixture's wall spans.
const RADIUS: f32 = 1.;
/// The frames the pass accumulates at most, `SCREEN_INDIRECT_MOST_HISTORY`:
/// a level's output once a still view has settled.
const SETTLED_FRAMES: u32 = 16;

fn projection() -> Mat4 {
    crate::perspective(60f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1)
}

/// The camera's view of the fixture: turned 180° about y with the scene
/// where `rotated` (`PlaneAndWall::rotated`).
fn camera_view(rotated: bool) -> Mat4 {
    if rotated {
        Mat4::from_diagonal(Vec4::new(-1., 1., -1., 1.))
    } else {
        Mat4::IDENTITY
    }
}

/// A frame's history: the camera at the origin seeing the fixture turned
/// as `rotated` says, unmoved since the last frame where `valid`, else
/// restarted.
fn history(valid: bool, rotated: bool) -> HistoryFrame {
    let camera = CameraFrame {
        view: camera_view(rotated),
        projection: projection(),
        jitter: [0.; 2],
    };
    let stable = camera.projection * camera.view;
    HistoryFrame {
        stable,
        previous: stable,
        previous_camera: valid.then_some(camera),
        valid,
        frames: u32::from(valid),
        camera,
        origin: glam::DVec3::ZERO,
        elapsed_seconds: 0.,
        previous_elapsed_seconds: 0.,
        visibility_mask: 0,
        visibility_changed: false,
        backdrop_yaw: None,
        previous_backdrop_yaw: 0.,
    }
}

/// The kept result one frame wrote: each half-size texel's light and
/// coverage, and its geometry (depth, count, and the normal's octahedral
/// coordinates).
struct KeptTexels {
    light: Vec<[f32; 4]>,
    geometry: Vec<[f32; 4]>,
}

impl KeptTexels {
    fn half() -> [u32; 2] {
        SIZE.map(|extent| extent.div_ceil(2))
    }

    /// Where texel (`x`, `y`) lies in a frame's texels.
    fn index(x: u32, y: u32) -> usize {
        (y * Self::half()[0] + x) as usize
    }

    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        self.light[Self::index(x, y)]
    }
}

/// The kept texels of `bytes`, Rgba32Uint as `screen_indirect_pack` packs
/// them: light and coverage, then depth, count and the normal's two
/// signed 16-bit coordinates.
fn texels(bytes: &[u8]) -> KeptTexels {
    let half = |at: &[u8]| crate::test_support::half(at);
    let snorm = |at: &[u8]| f32::from(i16::from_le_bytes([at[0], at[1]])) / 32767.;
    let (light, geometry) = bytes
        .chunks_exact(16)
        .map(|t| {
            (
                [half(&t[0..]), half(&t[2..]), half(&t[4..]), half(&t[6..])],
                [
                    half(&t[8..]),
                    half(&t[10..]),
                    snorm(&t[12..]),
                    snorm(&t[14..]),
                ],
            )
        })
        .unzip();
    KeptTexels { light, geometry }
}

/// The pass and the depth pyramid it reads, over one device.
struct Pass {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pyramid: AmbientOcclusion,
    stage: ScreenIndirect,
    motion: wgpu::TextureView,
    /// The light and coverage the last frame accumulated, before the
    /// filter: a restarting frame's own gather.
    accumulated: Vec<[f32; 4]>,
}

impl Pass {
    fn new() -> Option<Self> {
        let (device, queue) = crate::test_support::device()?;
        // Valid zero motion (still camera): reprojected_color reads the
        // captured radiance at the same pixel; `history(false, ...)` still
        // resets temporal accumulation via `p.reset`.
        let motion = crate::test_support::hdr_texture(
            &device,
            &queue,
            SIZE,
            &vec![[0., 0., 0., 1.]; (SIZE[0] * SIZE[1]) as usize],
        );
        Some(Self {
            pyramid: AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now(),
            stage: ScreenIndirect::new(&device),
            motion,
            accumulated: Vec::new(),
            device,
            queue,
        })
    }

    /// A frame of `fixture` at `level` and `radius` with `history`, settled
    /// as `finished`: what it kept, and the half of the pair it wrote.
    fn frame(
        &mut self,
        fixture: &PlaneAndWall,
        (level, radius): (ScreenSpaceIndirect, f32),
        history: &HistoryFrame,
        finished: bool,
    ) -> (KeptTexels, wgpu::TextureView) {
        let targets = plane_and_wall(&self.device, &self.queue, SIZE, projection(), fixture);
        self.frame_of(targets, fixture.rotated, (level, radius), history, finished)
    }

    /// `frame` of the depth, normals and lit colour `targets`, seen by a
    /// camera turned as `rotated` says (`camera_view`).
    fn frame_of(
        &mut self,
        [depth, normals, color]: [wgpu::TextureView; 3],
        rotated: bool,
        (level, radius): (ScreenSpaceIndirect, f32),
        history: &HistoryFrame,
        finished: bool,
    ) -> (KeptTexels, wgpu::TextureView) {
        let Self {
            device,
            queue,
            pyramid,
            stage,
            motion,
            accumulated,
        } = self;
        let settings = crate::view::effective::ScreenIndirect { level, radius };
        stage.begin(device, queue, settings, SIZE, history);
        let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
        view.view = camera_view(rotated).to_cols_array_2d();
        view.projection = projection().to_cols_array_2d();
        view.jitter = [history.camera.jitter[0] / 2., history.camera.jitter[1] / 2.];
        let mut encoder = device.create_command_encoder(&Default::default());
        pyramid.encode_depth_pyramid(
            device,
            queue,
            &mut encoder,
            &depth,
            &view,
            radius,
            (None, super::TIMING_GROUP),
        );
        let inputs = Inputs {
            depth_pyramid: pyramid.depth_view().unwrap(),
            hilbert: pyramid.hilbert(),
            normals: &normals,
            motion,
        };
        stage.encode_for_test(
            (device, &crate::view::compile::Compiler::new(device)),
            queue,
            &mut encoder,
            &inputs,
            &color,
            &view,
            history,
            settings,
        );
        queue.submit([encoder.finish()]);
        let written = stage.written().unwrap().clone();
        let bytes = crate::test_support::read(device, queue, written.texture(), 16);
        *accumulated =
            crate::test_support::read(device, queue, stage.accumulated().unwrap().texture(), 8)
                .chunks_exact(8)
                .map(|t| std::array::from_fn(|c| crate::test_support::half(&t[2 * c..])))
                .collect();
        stage.settle(finished);
        (texels(&bytes), written)
    }

    /// What `level` keeps of `fixture`, with the least radius, after
    /// `SETTLED_FRAMES` frames of a still camera and scene: each frame takes
    /// the last one's history, its depth motion valid, and draws the next
    /// frame's noise, as a game's still frames do.
    fn settled(&mut self, fixture: &PlaneAndWall, level: ScreenSpaceIndirect) -> KeptTexels {
        let still = crate::test_support::hdr_texture(
            &self.device,
            &self.queue,
            SIZE,
            &vec![[0., 0., 0., 1.]; (SIZE[0] * SIZE[1]) as usize],
        );
        let none = std::mem::replace(&mut self.motion, still);
        self.stage = ScreenIndirect::new(&self.device);
        let mut kept = None;
        for frame in 0..SETTLED_FRAMES {
            let history = HistoryFrame {
                frames: frame,
                ..history(frame > 0, fixture.rotated)
            };
            kept = Some(self.frame(fixture, (level, RADIUS), &history, true).0);
        }
        self.motion = none;
        self.stage = ScreenIndirect::new(&self.device);
        kept.expect("at least one frame")
    }

    /// The first frame of `fixture` at `level` with the least radius.
    fn first(&mut self, fixture: &PlaneAndWall, level: ScreenSpaceIndirect) -> KeptTexels {
        self.frame(
            fixture,
            (level, RADIUS),
            &history(false, fixture.rotated),
            true,
        )
        .0
    }

    /// Each texel's gather of `targets`, its light's red and its coverage,
    /// as the mean of `NOISE_FRAMES` restarting frames: every draw of the
    /// gather's noise once, so what the gather gives however long it is
    /// accumulated.
    fn gather_mean(
        &mut self,
        targets: &[wgpu::TextureView; 3],
        settings: (ScreenSpaceIndirect, f32),
    ) -> Vec<[f64; 2]> {
        self.stage = ScreenIndirect::new(&self.device);
        let mut mean = vec![[0.; 2]; self.texel_count()];
        for frame in 0..NOISE_FRAMES {
            let history = HistoryFrame {
                frames: frame,
                ..history(false, false)
            };
            self.frame_of(targets.clone(), false, settings, &history, true);
            for (mean, texel) in mean.iter_mut().zip(&self.accumulated) {
                mean[0] += f64::from(texel[0]) / f64::from(NOISE_FRAMES);
                mean[1] += f64::from(texel[3]) / f64::from(NOISE_FRAMES);
            }
        }
        self.stage = ScreenIndirect::new(&self.device);
        mean
    }

    fn texel_count(&self) -> usize {
        (KeptTexels::half()[0] * KeptTexels::half()[1]) as usize
    }

    /// `frames` frames of a still camera over what `targets` draws for
    /// each, every frame after the first taking the last one's history and
    /// drawing its own noise: `each` takes a frame's number, what it kept
    /// and what it accumulated before the filter.
    fn still_frames(
        &mut self,
        frames: u32,
        settings: (ScreenSpaceIndirect, f32),
        mut targets: impl FnMut(u32) -> [wgpu::TextureView; 3],
        mut each: impl FnMut(u32, &KeptTexels, &[[f32; 4]]),
    ) {
        let still = crate::test_support::hdr_texture(
            &self.device,
            &self.queue,
            SIZE,
            &vec![[0., 0., 0., 1.]; (SIZE[0] * SIZE[1]) as usize],
        );
        let none = std::mem::replace(&mut self.motion, still);
        self.stage = ScreenIndirect::new(&self.device);
        for frame in 0..frames {
            let history = HistoryFrame {
                frames: frame,
                ..history(frame > 0, false)
            };
            let (kept, _) = self.frame_of(targets(frame), false, settings, &history, true);
            each(frame, &kept, &self.accumulated);
        }
        self.motion = none;
        self.stage = ScreenIndirect::new(&self.device);
    }
}

/// The frames the gather's noise repeats after (`xegtao_noise`).
const NOISE_FRAMES: u32 = 64;

/// The depth, normals and lit colour a full-screen triangle writes from
/// `body`, WGSL that takes each pixel's primary `ray` (z = -1) and sets its
/// distance along it `t`, its world normal `n`, its lit colour `c` and
/// whether it is `sky`.
fn drawn(pass: &Pass, body: &str) -> [wgpu::TextureView; 3] {
    let projection = projection();
    crate::stages::opaque::test_geometry::rasterize(
        &pass.device,
        &pass.queue,
        SIZE,
        &format!(
            r#"
 let uv=pixel.xy/vec2({width}.0,{height}.0);
 let ray=vec3((uv.x*2.-1.)/{px},(1.-uv.y*2.)/{py},-1.);
 var t=1e9; var n=vec3(0.,0.,1.); var c=vec3(0.); var sky=false;
 {body}
 let z=ray.z*t;
 var o:Output; o.normal=gbuffer_encode_normals(n,n); o.color=vec4(c,1.); o.depth=select(({pz}*z+{pw})/(-z),0.,sky); return o;
"#,
            width = SIZE[0],
            height = SIZE[1],
            px = projection.x_axis.x,
            py = projection.y_axis.y,
            pz = projection.z_axis.z,
            pw = projection.w_axis.z,
        ),
    )
}

/// The primary ray (z = -1) through the centre of half-size texel (`x`,
/// `y`)'s receiver, the full-size pixel at its upper left.
fn receiver_ray(x: u32, y: u32) -> [f64; 2] {
    let projection = projection();
    [
        ((f64::from(2 * x) + 0.5) / f64::from(SIZE[0]) * 2. - 1.) / f64::from(projection.x_axis.x),
        (1. - (f64::from(2 * y) + 0.5) / f64::from(SIZE[1]) * 2.) / f64::from(projection.y_axis.y),
    ]
}

/// Runs `entry`, a compute entry point in `body` appended to the pass's
/// shader, once for each of `queries`, with the pass's bindings `bound`:
/// what it wrote to `results` for each. `body` reads `queries[id.x]`, two
/// vectors, and writes `results[id.x]`.
fn observe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (body, entry): (&str, &str),
    queries: &[[[f32; 4]; 2]],
    bound: &[(u32, wgpu::BindingResource<'_>)],
) -> Vec<[f32; 4]> {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "{}\n{}\n{body}",
                crate::shading::compose(&[&super::SCREEN_INDIRECT_PASS]),
                r#"
@group(1) @binding(0) var<storage,read> queries:array<array<vec4<f32>,2>>;
@group(1) @binding(1) var<storage,read_write> results:array<vec4<f32>>;
"#
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let inputs = crate::scene::buffer(
        device,
        "queries",
        bytemuck::cast_slice(queries),
        wgpu::BufferUsages::STORAGE,
    );
    let results = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("results"),
        size: (queries.len() * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = |index, entries: &[(u32, wgpu::BindingResource<'_>)]| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(index),
            entries: &entries
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect::<Vec<_>>(),
        })
    };
    let pass_inputs = group(0, bound);
    let observed = group(
        1,
        &[
            (0, inputs.as_entire_binding()),
            (1, results.as_entire_binding()),
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut compute = encoder.begin_compute_pass(&Default::default());
        compute.set_pipeline(&pipeline);
        compute.set_bind_group(0, &pass_inputs, &[]);
        compute.set_bind_group(1, &observed, &[]);
        compute.dispatch_workgroups(queries.len() as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    crate::test_support::read_words(device, queue, &results)
        .chunks_exact(4)
        .map(|texel| std::array::from_fn(|channel| f32::from_bits(texel[channel])))
        .collect()
}

/// The plane's receivers beside the fixture's wall at which the oracle is
/// held: three rows, every texel whose receiver lies 0.08 to 0.95 m from
/// the wall, with that distance.
fn beside_wall() -> Vec<([u32; 2], f64)> {
    let p00 = f64::from(projection().x_axis.x);
    let mut receivers = Vec::new();
    for y in [20, 28, 36] {
        for x in 0..KeptTexels::half()[0] {
            let pixel = f64::from(2 * x) + 0.5;
            let world_x = (pixel / f64::from(SIZE[0]) * 2. - 1.) * 3. / p00;
            let distance = 0.6 - world_x;
            if (0.08..=0.95).contains(&distance) {
                receivers.push(([x, y], distance));
            }
        }
    }
    receivers
}

fn red_wall(wall: Wall) -> PlaneAndWall {
    PlaneAndWall {
        wall: Some(wall),
        ..PlaneAndWall::plane()
    }
}

/// The mean and largest absolute error of `measured` against `expected`.
fn errors(pairs: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    let errors: Vec<f64> = pairs.map(|(m, e)| (m - e).abs()).collect();
    assert!(!errors.is_empty());
    (
        errors.iter().sum::<f64>() / errors.len() as f64,
        errors.iter().copied().fold(0., f64::max),
    )
}

// Defect: the sector weights, the slice setup, the thickness or the reach
// do not integrate what the receiver's cosine-weighted hemisphere sees, so
// the bounce is too dim, too bright or missing (a gain stands in for a
// measure). Oracle: an independent f64 ray integral over the fixture's
// planes (`wall_visibility`): on the plane, with the wall the only occluder
// and the only emitter, of radiance 1 in red, light / L and coverage both
// equal one less the unoccluded share of the cosine-weighted hemisphere
// within the radius. Held twice: the gather's whole mean (`gather_mean`),
// which holds no noise, and one frame's kept result, the camera and scene
// turned or not, which holds one draw of it through the filter. The wall
// meets the plane at about 0.15 m a pixel, so the radius spans under seven
// pixels of it: the budgets are a twentieth of the hemisphere in the mean
// and a tenth at most, and a result of zero fails both.
#[test]
fn gathered_light_matches_an_independent_hemisphere_integral() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let receivers = beside_wall();
    let expected = |distance: f64| 1. - wall_visibility(distance, f64::from(RADIUS));
    let zero = errors(receivers.iter().map(|&(_, d)| (0., expected(d))));
    assert!(
        zero.0 > 0.16 && zero.1 > 0.30,
        "the fixture must reject zero"
    );
    let held = |name: &str, (mean, max): (f64, f64)| {
        assert!(mean <= 0.05, "{name} mean error {mean}");
        assert!(max <= 0.10, "{name} largest error {max}");
    };
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let wall = red_wall(Wall::Facing([1., 0., 0.]));
        let targets = plane_and_wall(&pass.device, &pass.queue, SIZE, projection(), &wall);
        let mean = pass.gather_mean(&targets, (level, RADIUS));
        for (name, channel) in [("light", 0), ("coverage", 1)] {
            let error = errors(
                receivers
                    .iter()
                    .map(|&([x, y], d)| (mean[KeptTexels::index(x, y)][channel], expected(d))),
            );
            println!(
                "{level:?} gather mean: {name} MAE {:.4} max {:.4}",
                error.0, error.1
            );
            held(&format!("{level:?} mean {name}"), error);
        }
        for rotated in [false, true] {
            let kept = pass.first(
                &PlaneAndWall {
                    rotated,
                    ..wall.clone()
                },
                level,
            );
            for (name, channel) in [("light", 0), ("coverage", 3)] {
                let error = errors(
                    receivers
                        .iter()
                        .map(|&([x, y], d)| (f64::from(kept.at(x, y)[channel]), expected(d))),
                );
                println!(
                    "{level:?} rotated={rotated} first frame: {name} MAE {:.4} max {:.4}",
                    error.0, error.1
                );
                held(&format!("{level:?} first frame {name}"), error);
            }
        }
    }
}

/// A floor 1.2 m below the camera and, 5 m ahead, a wall facing it, lit
/// `wall` and standing on the floor: the receivers lie nearly edge on to
/// the camera and what lights them faces it.
fn floor_and_far_wall(pass: &Pass, wall: [f32; 3]) -> [wgpu::TextureView; 3] {
    drawn(
        pass,
        &format!(
            "t=5.; c=vec3({:?},{:?},{:?}); if ray.y<0. {{ let ft=-1.2/ray.y; if ft<t {{ t=ft; n=vec3(0.,1.,0.); c=vec3(0.); }} }}",
            wall[0], wall[1], wall[2]
        ),
    )
}

// Defect: a receiver seen at a grazing angle, its normal far from the view
// vector, is integrated as one facing the camera: the slice's projected
// normal, its angle gamma or the sectors' measure about it are wrong, so a
// floor seen from eye height takes too much or too little of what stands on
// it. Oracle: the same integral (`wall_visibility`), which holds for any
// plane and a wall perpendicular to it: the floor's texels 0.1 to 0.9 m
// before the far wall, within 1 m of the view's centre line, take light and
// coverage of one less the unoccluded share, by the gather's whole mean and
// to the budgets of the plane that faces the camera.
#[test]
fn a_floor_seen_at_a_grazing_angle_matches_the_hemisphere_integral() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let mut receivers = Vec::new();
    for y in 0..KeptTexels::half()[1] {
        for x in 0..KeptTexels::half()[0] {
            let [ray_x, ray_y] = receiver_ray(x, y);
            if ray_y >= 0. {
                continue;
            }
            let depth = -1.2 / ray_y;
            if (0.1..=0.9).contains(&(5. - depth)) && (ray_x * depth).abs() <= 1. {
                receivers.push(([x, y], 5. - depth));
            }
        }
    }
    let expected = |distance: f64| 1. - wall_visibility(distance, f64::from(RADIUS));
    let zero = errors(receivers.iter().map(|&(_, d)| (0., expected(d))));
    assert!(
        receivers.len() >= 30 && zero.0 > 0.1,
        "the fixture must reject zero: {} receivers, {zero:?}",
        receivers.len()
    );
    let targets = floor_and_far_wall(&pass, [1., 0., 0.]);
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let mean = pass.gather_mean(&targets, (level, RADIUS));
        for (name, channel) in [("light", 0), ("coverage", 1)] {
            let (mean, max) = errors(
                receivers
                    .iter()
                    .map(|&([x, y], d)| (mean[KeptTexels::index(x, y)][channel], expected(d))),
            );
            println!("{level:?} grazing floor: {name} MAE {mean:.4} max {max:.4}");
            assert!(mean <= 0.05, "{level:?} {name} mean error {mean}");
            assert!(max <= 0.10, "{level:?} {name} largest error {max}");
        }
    }
}

// Defect: the search spans less than the radius that cuts its samples (as
// SSRT3's halved projection of it does, D-65, or its spacing, radius /
// (steps + 1), which never samples the last step of it), so a surface
// between half the radius and the radius from a receiver goes unseen.
// Oracle: the hemisphere integral (`wall_visibility`) is above 0 for every
// receiver closer to the wall than the 1 m radius, so on the plane every
// receiver 0.6 to 0.95 m from the wall takes some coverage, at both levels.
// High is held to its first frame, the stricter read, which its two slices
// a frame pass. Low is read once settled, as a still view shows it: its one
// slice a frame is one direction, and a receiver 0.9 m from the wall meets
// the wall within the radius in about one direction of four, so its single
// frame shows the noise draw, not the reach (D-91).
#[test]
fn receivers_toward_the_radius_take_coverage() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let fixture = red_wall(Wall::Facing([1., 0., 0.]));
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let kept = match level {
            ScreenSpaceIndirect::Low => pass.settled(&fixture, level),
            _ => pass.first(&fixture, level),
        };
        let far: Vec<_> = beside_wall()
            .into_iter()
            .filter(|&(_, distance)| (0.6..=0.95).contains(&distance))
            .collect();
        assert!(!far.is_empty());
        for ([x, y], distance) in far {
            assert!(
                1. - wall_visibility(distance, f64::from(RADIUS)) > 0.,
                "the oracle must see the wall at {distance} m"
            );
            assert!(
                kept.at(x, y)[3] > 0.,
                "{level:?}: the receiver {distance:.3} m from the wall takes no coverage"
            );
        }
    }
}

// Defect: a plane covers or lights itself: its own samples, which lie on
// its horizon, are counted above it (a sample taken to stand on the march's
// line and not where its depth was read, or measured in another slice than
// its own), or the thickness is turned toward the camera. A plane that
// slopes across the view, lit unevenly, is the hard case: its depth differs
// in every pixel and its bounce sources hold a bright texel beside a dark
// one. Oracle: a plane with nothing on it sees none of itself. The plane
// that faces the camera, whose normal the G-buffer holds exactly, gathers
// and keeps exactly nothing in every texel of every frame. The sloped
// plane's normal is held to the G-buffer's 16 bits, so a sample of it lies
// within about a thousandth of a radian of the horizon, under a millionth
// of a slice's measure: a frame's mean coverage is held to a ten-thousandth
// of the hemisphere and its light to a ten-thousandth of the plane's
// brightest colour. Samples counted at the march's line gave over twenty
// times that coverage.
#[test]
fn an_open_plane_gathers_nothing() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let facing = "t=3.; c=vec3(1.);";
    // Through (0, 0, -3), its normal a third of the way to edge on, in
    // squares a seventh of a metre across.
    let brightest = 4.;
    let sloped = "n=normalize(vec3(0.4,0.25,1.)); t=-3.*n.z/dot(n,ray); let hit=ray*t; \
                  c=vec3(select(0.2,4.,fract((floor(hit.x*7.)+floor(hit.y*7.))*0.5)<0.25));";
    for (name, plane, exact) in [("facing", facing, true), ("sloped", sloped, false)] {
        let targets = drawn(&pass, plane);
        for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
            for radius in [RADIUS, 5.] {
                let mut worst = [0f64; 2];
                for frame in 0..8 {
                    let history = HistoryFrame {
                        frames: frame,
                        ..history(false, false)
                    };
                    let (kept, _) =
                        pass.frame_of(targets.clone(), false, (level, radius), &history, true);
                    for texels in [&pass.accumulated, &kept.light] {
                        let coverage = texels.iter().map(|t| f64::from(t[3])).sum::<f64>()
                            / texels.len() as f64;
                        let light = texels.iter().map(|t| f64::from(t[0])).fold(0., f64::max);
                        worst = [worst[0].max(coverage), worst[1].max(light)];
                    }
                }
                println!(
                    "{name} plane, {level:?}, radius {radius}: mean coverage {:.2e}, most light {:.2e}",
                    worst[0], worst[1]
                );
                let budget = if exact { 0. } else { 1e-4 };
                assert!(
                    worst[0] <= budget && worst[1] <= budget * brightest,
                    "{name} plane, {level:?}, radius {radius}: mean coverage {}, most light {}",
                    worst[0],
                    worst[1]
                );
            }
        }
    }
}

// Defect: the bounce mixes channels, or a weight that is not a measure
// (a gain, a sum past the hemisphere) makes light. Oracle: under an emitter
// red only, every receiver's green and blue are exactly 0, its coverage
// lies within 0 to 1, and its light is at most the brightest lit colour in
// reach (1) times its coverage.
#[test]
fn the_bounce_keeps_its_emitters_colour_and_creates_no_energy() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let kept = pass.first(&red_wall(Wall::Facing([1., 0., 0.])), level);
        let mut lit = 0;
        for texel in &kept.light {
            let [r, g, b, coverage] = *texel;
            assert_eq!([g, b], [0.; 2], "{level:?}: another channel lit");
            assert!(
                (0. ..=1.).contains(&coverage),
                "{level:?}: coverage {coverage}"
            );
            // Half-float rounding of each.
            assert!(
                r <= coverage * 1.001 + 1e-3,
                "{level:?}: light {r} past coverage {coverage}"
            );
            lit += usize::from(r > 0.);
        }
        assert!(lit > 0, "{level:?}: nothing was lit");
    }
}

// Defect: an emitter's light reaches a receiver it faces away from (the
// emitter's normal ignored), or the facing test also drops its coverage.
// Oracle: a lit card 1 m from the camera, facing it and so away from the
// plane 2 m behind it, within a 3 m radius, gives the plane exactly no
// light. Coverage is a property of the geometry alone, so the plane beside
// the card gathers the same coverage, above 0, whichever way the card
// faces: read of the gather, since what a frame keeps of it is filtered by
// its light too.
#[test]
fn a_surface_facing_away_gives_no_light() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let rows = 50..65;
    let card = |plate_faces_plane| PlaneAndWall {
        plate: Some(rows.clone()),
        plate_faces_plane,
        plate_color: [1., 0., 0.],
        ..PlaneAndWall::plane()
    };
    // The gathered coverage of the plane's rows beside the card.
    let beside = |gathered: &[[f32; 4]]| -> Vec<f32> {
        (0..KeptTexels::half()[0])
            .flat_map(|x| {
                [rows.start / 2 - 2, rows.end / 2 + 2].map(|y| gathered[KeptTexels::index(x, y)][3])
            })
            .collect()
    };
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let mut frame = |plate_faces_plane| {
            let (kept, _) = pass.frame(
                &card(plate_faces_plane),
                (level, 3.),
                &history(false, false),
                true,
            );
            (kept, beside(&pass.accumulated))
        };
        let ((away, away_coverage), (toward, toward_coverage)) = (frame(false), frame(true));
        for (index, texel) in away.light.iter().enumerate() {
            assert_eq!(texel[..3], [0.; 3], "{level:?}: texel {index} lit");
        }
        assert!(
            toward.light.iter().any(|texel| texel[0] > 0.),
            "{level:?}: the card lights nothing when it faces the plane"
        );
        let mean = away_coverage.iter().sum::<f32>() / away_coverage.len() as f32;
        println!("{level:?}: coverage beside the card {mean:.4}");
        assert!(mean > 0., "{level:?}: the card covers nothing");
        assert_eq!(
            away_coverage, toward_coverage,
            "{level:?}: the card's coverage depends on which way it faces"
        );
    }
}

// Defect: the sky, whose depth is the pyramid's largest, occludes or lights
// what lies beside it. Oracle: with bright sky where the wall stood, the
// plane takes exactly no light and no coverage, and nothing is kept at the
// sky.
#[test]
fn the_sky_gives_no_light_and_covers_nothing() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let kept = pass.first(&red_wall(Wall::Sky([8.; 3])), level);
        let p00 = projection().x_axis.x;
        for y in 0..KeptTexels::half()[1] {
            for x in 0..KeptTexels::half()[0] {
                let ray_x = ((2 * x) as f32 + 0.5) / SIZE[0] as f32 * 2. - 1.;
                let sky = ray_x > 0. && 0.6 / (ray_x / p00) < 3.;
                let index = (y * KeptTexels::half()[0] + x) as usize;
                assert_eq!(
                    kept.light[index], [0.; 4],
                    "{level:?}: ({x}, {y}) sky={sky}"
                );
                if sky {
                    assert_eq!(kept.geometry[index], [0.; 4], "{level:?}: kept at the sky");
                }
            }
        }
    }
}

// Defect: the search's lack of falloff lets a near surface light and
// occlude whatever lies behind it on screen at any distance. Oracle: a lit
// card 2 m in front of the plane, past the 1 m radius, leaves the plane
// beside it exactly unlit and uncovered.
#[test]
fn a_surface_beyond_the_radius_gives_no_light_and_covers_nothing() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let rows = 50..65;
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let fixture = PlaneAndWall {
            plate: Some(rows.clone()),
            plate_color: [4.; 3],
            ..PlaneAndWall::plane()
        };
        let kept = pass.first(&fixture, level);
        let mut checked = 0;
        for y in 0..KeptTexels::half()[1] {
            if rows.contains(&(2 * y)) {
                continue;
            }
            for x in 0..KeptTexels::half()[0] {
                assert_eq!(kept.at(x, y), [0.; 4], "{level:?}: plane ({x}, {y})");
                checked += 1;
            }
        }
        assert!(checked > 0);
    }
}

/// EXT_texture_shared_exponent's decoding of `word`, as the gather reads
/// a bounce source's colour.
fn rgb9e5(word: u32) -> [f64; 3] {
    let scale = 2f64.powi((word >> 27) as i32 - 15 - 9);
    [0, 9, 18].map(|shift| f64::from((word >> shift) & 511) * scale)
}

// Defect: the bounce sources' levels are sized otherwise than the texture
// that holds them, so where a level's last row or column of the frame
// falls outside it (an odd half size), the prefilter drops its writes there
// and the gather loads outside the texture: the frame's bottom and right
// edges take light from nothing, or from texels that are not theirs.
// Oracle: an independent mean of the lit colour over the full-size pixels
// each texel covers, the frame's edge pixels repeated past it as the
// prefilter's clamped loads repeat them. Every texel of every level that a
// pixel of the frame falls in holds that mean, and the gather's load at the
// frame's bottom-right pixel returns that pixel's own colour at its first
// level, the full-size targets, and its texel's mean at each level past it.
// The fixture's 129x113 frame leaves every level's last column and row
// partly outside it.
#[test]
fn every_bounce_source_level_holds_the_frame_to_its_edges() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    // Lit colour that differs in every pixel, facing the camera.
    let color = |x: u32, y: u32| {
        [
            (f64::from(x) + 0.5) / f64::from(SIZE[0]),
            (f64::from(y) + 0.5) / f64::from(SIZE[1]),
            0.25,
        ]
    };
    let targets = crate::stages::opaque::test_geometry::rasterize(
        &pass.device,
        &pass.queue,
        SIZE,
        &format!(
            "var o:Output; o.normal=gbuffer_encode_normals(vec3(0.,0.,1.),vec3(0.,0.,1.)); o.color=vec4(pixel.x/{w}.,pixel.y/{h}.,0.25,1.); o.depth=0.1/3.; return o;",
            w = SIZE[0],
            h = SIZE[1],
        ),
    );
    pass.frame_of(
        targets,
        false,
        (ScreenSpaceIndirect::Low, RADIUS),
        &history(false, false),
        true,
    );
    // The mean colour of level `level`'s texel `[x, y]`.
    let mean = |level: u32, x: u32, y: u32| {
        let side = 2u32 << level;
        let mut sum = [0.; 3];
        for py in y * side..(y + 1) * side {
            for px in x * side..(x + 1) * side {
                let c = color(px.min(SIZE[0] - 1), py.min(SIZE[1] - 1));
                for channel in 0..3 {
                    sum[channel] += c[channel];
                }
            }
        }
        sum.map(|total| total / f64::from(side * side))
    };
    let close = |got: [f64; 3], want: [f64; 3]| {
        // Shared-exponent rounding: a 512th of the largest channel.
        got.iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= 2. / 512. * 0.8 + 1e-6)
    };
    let targets = pass.stage.targets.as_ref().unwrap();
    let sources = targets.sources.texture();
    for level in 0..super::SOURCE_MIPS {
        let extent = sources
            .size()
            .mip_level_size(level, wgpu::TextureDimension::D2);
        let covered = SIZE.map(|side| side.div_ceil(2 << level));
        assert!(
            extent.width >= covered[0] && extent.height >= covered[1],
            "level {level} holds {}x{} texels; the frame falls in {covered:?}",
            extent.width,
            extent.height
        );
        let bytes = crate::test_support::read_mip(&pass.device, &pass.queue, sources, level);
        // A texel's colour is its first word.
        let stride = sources.format().block_copy_size(None).unwrap();
        for y in 0..covered[1] {
            for x in 0..covered[0] {
                let at = ((y * extent.width + x) * stride) as usize;
                let word = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                let (got, want) = (rgb9e5(word), mean(level, x, y));
                assert!(
                    close(got, want),
                    "level {level} texel ({x}, {y}) holds {got:?}, the mean of its pixels {want:?}"
                );
            }
        }
    }
    // The gather's load at the frame's bottom-right pixel, at each level it
    // reads: the full-size pixel itself, then the bounce sources' levels.
    let corner = SIZE.map(|side| (f64::from(side) - 0.5) / f64::from(side));
    let queries: Vec<[[f32; 4]; 2]> = (0..=super::SOURCE_MIPS)
        .map(|mip| {
            [
                [corner[0] as f32, corner[1] as f32, mip as f32, 0.],
                [0.; 4],
            ]
        })
        .collect();
    let view = wgpu::BindingResource::TextureView;
    let loaded = observe(
        &pass.device,
        &pass.queue,
        (
            r#"
@compute @workgroup_size(1)
fn observe_source(@builtin(global_invocation_id) id:vec3<u32>) {
 let query=queries[id.x][0];
 let mip=u32(query.z);
 results[id.x]=vec4(sample_color(sample_hit(query.xy,mip),mip),0.);
}
"#,
            "observe_source",
        ),
        &queries,
        &[
            (0, pass.stage.params.as_entire_binding()),
            (1, view(pass.pyramid.depth_view().unwrap())),
            (9, view(&targets.sources)),
            (12, view(&pass.motion)),
            (25, view(&targets.radiance[1])),
        ],
    );
    let last = SIZE.map(|side| side - 1);
    for mip in 0..=4u32 {
        let got = std::array::from_fn(|c| f64::from(loaded[mip as usize][c]));
        let want = match mip {
            0 => color(last[0], last[1]),
            _ => mean(mip - 1, last[0] >> mip, last[1] >> mip),
        };
        assert!(
            close(got, want),
            "level {mip}: the bottom-right pixel loads {got:?}, expected {want:?}"
        );
    }
}

// Defect: a fragment reads the kept result at the wrong place (its current
// position, flipped rows, the wrong texel scale), or reads across an edge
// into another surface's light, or reads where nothing passes, or weighs
// the texels about it other than bilinearly. Oracle: authored texels of
// two surfaces, red
// at 2 m on the left, its blue rising by 0.25 a texel, and green at 4 m on
// the right, both facing the camera, and a row whose count is 0: a point on
// either surface reads its own light and coverage exactly, at its centre
// and at the edge where its footprint straddles the other; a point between
// them, one behind the camera, one off screen, one whose normal opposes the
// texels', and one over the uncounted row read none. Between two of the
// left surface's texel centres a point reads the ramp's linear value.
#[test]
fn a_fragment_reads_the_light_kept_at_its_previous_position_and_none_across_an_edge() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let render = [16u32, 8];
    let half = [8u32, 4];
    let projection = crate::perspective(1., 2., 0.1);
    let red = [1., 0., 0., 0.5];
    let green = [0., 1., 0., 0.25];
    let mut light = Vec::new();
    let mut geometry = Vec::new();
    for y in 0..half[1] {
        for x in 0..half[0] {
            let (texel, depth) = if x < 4 {
                ([red[0], red[1], 0.25 * x as f32, red[3]], 2.)
            } else {
                (green, 4.)
            };
            light.push(texel);
            // Normal +z, octahedral (0, 0); the last row counts nothing.
            geometry.push([depth, if y == 3 { 0. } else { 4. }, 0., 0.]);
        }
    }
    let kept = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("authored kept result"),
        size: wgpu::Extent3d {
            width: half[0],
            height: half[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    // As screen_indirect_pack packs them: half floats in pairs, and the
    // normal's octahedral (0, 0) as two signed 16-bit zeros.
    let pair = |a: f32, b: f32| {
        u32::from(crate::test_support::to_half(a))
            | u32::from(crate::test_support::to_half(b)) << 16
    };
    let words: Vec<u32> = light
        .iter()
        .zip(&geometry)
        .flat_map(|(l, g): (&[f32; 4], &[f32; 4])| {
            [pair(l[0], l[1]), pair(l[2], l[3]), pair(g[0], g[1]), 0]
        })
        .collect();
    queue.write_texture(
        kept.as_image_copy(),
        bytemuck::cast_slice(&words),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(half[0] * 16),
            rows_per_image: Some(half[1]),
        },
        kept.size(),
    );
    let camera = CameraFrame {
        view: Mat4::IDENTITY,
        projection,
        jitter: [0.; 2],
    };
    // A point at render pixel position `pixel` (centres at .5) and positive
    // view depth `depth`, packed as (pixel.x, pixel.y, depth, 0).
    let sample = |pixel: [f32; 2], depth: f32| Vec4::new(pixel[0], pixel[1], depth, 0.);
    let facing = Vec4::Z;
    let none = [0.; 4];
    // The left surface's light with the ramp's blue `blue`.
    let left = |blue| [red[0], red[1], blue, red[3]];
    let cases = [
        // Texel 1.
        ("left centre", sample([2.5, 2.5], 2.), facing, left(0.25)),
        ("right centre", sample([12.5, 2.5], 4.), facing, green),
        // Texel 3.5: half its weight on each surface's texels.
        (
            "left at the edge",
            sample([7.5, 2.5], 2.),
            facing,
            left(0.75),
        ),
        ("right at the edge", sample([7.5, 2.5], 4.), facing, green),
        ("between them", sample([7.5, 2.5], 3.), facing, none),
        ("behind the camera", sample([2.5, 2.5], -1.), facing, none),
        ("off screen", sample([-4., 2.5], 2.), facing, none),
        ("opposed", sample([2.5, 2.5], 2.), -Vec4::Z, none),
        ("uncounted row", sample([2.5, 6.5], 2.), facing, none),
        // Texels 1.25 and 1.75: a quarter of the way from texel 1 to 2,
        // and three quarters.
        (
            "left a quarter on",
            sample([3., 2.5], 2.),
            facing,
            left(0.3125),
        ),
        (
            "left three quarters on",
            sample([4., 2.5], 2.),
            facing,
            left(0.4375),
        ),
        // Same-depth 45-degree bevel between texels 1 and 2: fails the strict
        // tangent-plane test yet shares depth and hemisphere, so the bevel
        // fallback prevents odd-pixel bevels from flashing to unoccluded
        // ambient while depth cliffs ("between them"), close foreground/
        // background gaps ("close depth gap"), and opposing normals ("opposed")
        // still return zero.
        (
            "same-depth bevel",
            sample([3.5, 2.5], 2.),
            Vec4::new(
                std::f32::consts::FRAC_1_SQRT_2,
                0.,
                std::f32::consts::FRAC_1_SQRT_2,
                0.,
            ),
            left(0.375),
        ),
        ("close depth gap", sample([2.5, 2.5], 2.03), facing, none),
    ];
    let queries: Vec<[[f32; 4]; 2]> = cases
        .iter()
        .map(|&(_, c, n, _)| [c.to_array(), n.to_array()])
        .collect();
    let inputs = crate::scene::buffer(
        &device,
        "reads",
        bytemuck::cast_slice(&queries),
        wgpu::BufferUsages::STORAGE,
    );
    let source = format!(
        "{}\n{}",
        crate::shading::compose(&[&crate::shading::SCREEN_INDIRECT]),
        r#"
@group(0) @binding(0) var kept:texture_2d<u32>;
@group(0) @binding(1) var<uniform> kept_view:ScreenIndirectView;
@group(0) @binding(2) var<storage,read> queries:array<array<vec4<f32>,2>>;
@group(0) @binding(3) var<storage,read_write> results:array<vec4<f32>>;
@compute @workgroup_size(1)
fn observe(@builtin(global_invocation_id) id:vec3<u32>) {
 let query=queries[id.x];
 let taken=screen_indirect_read(kept,kept_view,query[0].xy,query[0].z,query[1].xyz);
 results[id.x]=vec4(taken.light,taken.coverage);
}
"#
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("kept result read"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("kept result read"),
        layout: None,
        module: &module,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let kept_view = kept.create_view(&Default::default());
    // Each case's read.
    let read = || -> Vec<[f32; 4]> {
        let uniform = crate::scene::buffer(
            &device,
            "kept view",
            bytemuck::bytes_of(&super::KeptView::of(&camera, render)),
            wgpu::BufferUsages::UNIFORM,
        );
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read light"),
            size: (cases.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kept result read"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&kept_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inputs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: results.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cases.len() as u32, 1, 1);
        }
        queue.submit([encoder.finish()]);
        crate::test_support::read_words(&device, &queue, &results)
            .chunks_exact(4)
            .map(|texel| std::array::from_fn(|channel| f32::from_bits(texel[channel])))
            .collect()
    };
    for ((name, _, _, expected), got) in cases.iter().zip(&read()) {
        for (channel, (&got, &want)) in got.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6,
                "{name}: channel {channel} read {got}, expected {want}"
            );
        }
    }
}

// Defect: a frame rendered and not finished advances the pair, so the next
// frame reads what the abandoned frame wrote, or writes over the last
// finished frame's result (SI-6). Oracle: after a finished frame of the
// red wall and an unfinished frame of the plane alone, the next frame
// reads the half the finished frame wrote, still holding exactly what it
// kept, and writes the half the unfinished frame wrote.
#[test]
fn the_kept_result_survives_an_unfinished_frame() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let settings = (ScreenSpaceIndirect::Low, RADIUS);
    let (finished, _) = pass.frame(
        &red_wall(Wall::Facing([1., 0., 0.])),
        settings,
        &history(false, false),
        true,
    );
    let kept_bytes = |pass: &Pass| {
        let (half, kept) = pass
            .stage
            .previous_kept()
            .expect("the frame continues the last");
        (
            half,
            crate::test_support::read(&pass.device, &pass.queue, kept.texture(), 16),
        )
    };
    let plane = PlaneAndWall::plane();
    let (_, abandoned_written) = pass.frame(&plane, settings, &history(true, false), false);
    // The next frame begins as the abandoned one did.
    let settings_frame = crate::view::effective::ScreenIndirect {
        level: settings.0,
        radius: settings.1,
    };
    assert!(pass.stage.begin(
        &pass.device,
        &pass.queue,
        settings_frame,
        SIZE,
        &history(true, false),
    ));
    let (half, bytes) = kept_bytes(&pass);
    let read = texels(&bytes);
    assert_eq!(
        (read.light, read.geometry),
        (finished.light, finished.geometry),
        "the next frame reads other than the finished frame kept"
    );
    assert_eq!(half, 0, "the finished frame wrote the first half");
    assert_eq!(
        pass.stage.written().unwrap(),
        &abandoned_written,
        "the next frame writes another half than the abandoned one"
    );
}

// Defect: turning the setting off leaves what it made allocated: its own
// targets, the groups that bind its kept result (which keep that and the
// last frame's G-buffer inputs alive), the lighting pipelines that read it,
// or, where ambient occlusion is off, the ambient occlusion stage and its
// depth pyramid it created to read (about 11 MB at 1080p), though it holds
// nothing while off. Oracle: the frames' stages and pipelines, read after
// each frame over a cube in view: with ambient occlusion off, a frame with
// the setting off holds none of them; with ambient occlusion on, its stage
// stays, as ambient occlusion keeps it, and the bounce's targets, groups
// and pipelines go. The second frame is the first that reads a kept
// result, so the first to take those pipelines.
#[test]
fn turning_the_bounce_off_releases_what_it_made() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [32, 24];
    let mut scene = crate::Scene::new(&device, &queue);
    let cube = scene
        .add_asset(&device, &queue, crate::test_support::cube())
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            crate::InstanceState {
                pose: Mat4::from_translation(Vec3::new(0., 0., -4.)),
                ..crate::InstanceState::new(cube.model)
            },
            crate::Mobility::Static,
        )
        .unwrap();
    let input = crate::FrameInput::new(crate::Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 4. / 3., 0.1),
        eye: Vec3::ZERO,
    });
    let output =
        crate::view::targets::target(&device, "lifetime", size, crate::shading::gbuffer::COLOR);
    let settings = |bounce, occlusion| crate::settings::Settings {
        screen_space_indirect: bounce,
        ambient_occlusion: occlusion,
        ..crate::settings::Settings::default()
    };
    use crate::settings::AmbientOcclusionQuality as Occlusion;
    let (on, off) = (ScreenSpaceIndirect::Low, ScreenSpaceIndirect::Off);
    for (occlusion, occlusion_while_off) in [(Occlusion::Off, false), (Occlusion::Medium, true)] {
        let mut renderer =
            crate::TestRenderer::for_test(&device, &queue, size, &settings(on, occlusion));
        for (bounce, held) in [
            (on, (true, true, false)),
            (on, (true, true, true)),
            (off, (occlusion_while_off, false, false)),
        ] {
            let settings = settings(bounce, occlusion);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &input,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
            let (occlusion_held, bounce_held) = renderer.view.opaque.holds_occlusion_and_bounce();
            assert_eq!(
                (
                    occlusion_held,
                    bounce_held,
                    renderer.test_screen_indirect_pipelines() > 0
                ),
                held,
                "ambient occlusion {occlusion:?}, bounce {bounce:?}: \
                 (occlusion stage, bounce targets or groups, bounce pipelines)"
            );
        }
    }
}

/// The integral of cos(t) * |sin(t + gamma)| over t from `from` to `to`, in
/// f64 by Simpson's rule: what GTAO integrates in a slice (Jimenez et al.
/// 2016), which the gather's sectors are shares of.
fn slice_integral(from: f64, to: f64, gamma: f64) -> f64 {
    let intervals = 20_000;
    let step = (to - from) / f64::from(intervals);
    let f = |t: f64| t.cos() * (t + gamma).sin().abs();
    let inner: f64 = (1..intervals)
        .map(|i| f(from + f64::from(i) * step) * if i % 2 == 1 { 4. } else { 2. })
        .sum();
    (f(from) + inner + f(to)) * step / 3.
}

// Defect: the measure the sectors are shares of is not the one GTAO
// integrates (a wrong antiderivative, its turn at the view vector missed,
// the projected normal's angle or length wrong), or the sectors a pair of
// angles covers are not that measure's share (a bias in the rounding), so
// the bounce is weighed by something other than the cosine-weighted
// hemisphere. Oracle, all in f64 and none of it the shader's closed forms:
// the measure below an angle is the quadrature of cos(t) * |sin(t + gamma)|
// (`slice_integral`), to 1e-5 across gamma; over the slices of a normal
// tilted up to 85 degrees from the view vector, the mean of the projected
// normal's length times the slice's whole measure is 1, the hemisphere over
// PI, to 1e-4; and over evenly spread roundings the sectors between two
// angles number 32 times the quadrature's share, to the spread's step,
// however narrow the pair.
#[test]
fn a_slices_sectors_are_shares_of_the_cosine_weighted_hemisphere() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    use std::f64::consts::{FRAC_PI_2, PI};
    let gammas = [-1.5, -1., -0.4, 0., 0.3, 0.9, 1.5];
    let alphas: Vec<f64> = (0..=16)
        .map(|i| -FRAC_PI_2 + PI * f64::from(i) / 16.)
        .collect();
    let tilts = [0f64, 30., 60., 85.].map(f64::to_radians);
    let azimuths = [0.3, 2.];
    let slices = 256;
    // Two angles and gamma.
    let spans = [
        [-1.2, 0.4, 0.3],
        [0.5, 0.51, -0.7],
        [-FRAC_PI_2, FRAC_PI_2, 1.],
        [0.2, 0.9, 0.],
    ];
    let roundings = 64;
    let mut queries: Vec<[[f32; 4]; 2]> = Vec::new();
    for gamma in gammas {
        for &alpha in &alphas {
            queries.push([[0.; 4], [alpha as f32, gamma as f32, 0., 0.]]);
        }
    }
    for tilt in tilts {
        for azimuth in azimuths {
            for slice in 0..slices {
                let phi = (f64::from(slice) + 0.5) / f64::from(slices) * PI;
                queries.push([
                    [1., 0., 0., 0.],
                    [tilt as f32, azimuth as f32, phi as f32, 0.],
                ]);
            }
        }
    }
    for [low, high, gamma] in spans {
        for rounding in 0..roundings {
            let rounding = (f64::from(rounding) + 0.5) / f64::from(roundings);
            queries.push([
                [2., 0., 0., 0.],
                [low as f32, high as f32, gamma as f32, rounding as f32],
            ]);
        }
    }
    // slice_of reads the frame's pixel size for a slice's step, which
    // nothing here takes.
    let stage = ScreenIndirect::new(&device);
    let results = observe(
        &device,
        &queue,
        (
            r#"
@compute @workgroup_size(1)
fn observe_slice(@builtin(global_invocation_id) id:vec3<u32>) {
 let kind=u32(queries[id.x][0].x);
 let q=queries[id.x][1];
 var result=vec4(0.);
 if kind==0u {
  let slice=slice_angles(q.y);
  result=vec4(slice_measure_below(q.x,slice),slice.total,0.,0.);
 } else if kind==1u {
  let view_vec=vec3(0.,0.,-1.);
  let normal=cos(q.x)*view_vec+sin(q.x)*vec3(cos(q.y),sin(q.y),0.);
  let slice=slice_of(view_vec,normal,q.z);
  result=vec4(slice.projected_length*slice.total,0.,0.,0.);
 } else {
  result=vec4(f32(countOneBits(slice_sectors(q.xy,slice_angles(q.z),q.w))),0.,0.,0.);
 }
 results[id.x]=result;
}
"#,
            "observe_slice",
        ),
        &queries,
        &[(0, stage.params.as_entire_binding())],
    );
    let mut results = results.iter();
    let mut worst = 0f64;
    for gamma in gammas {
        let whole = slice_integral(-FRAC_PI_2, FRAC_PI_2, gamma);
        for &alpha in &alphas {
            let got = results.next().unwrap();
            let below = slice_integral(-FRAC_PI_2, alpha, gamma);
            let error = (f64::from(got[0]) - below)
                .abs()
                .max((f64::from(got[1]) - whole).abs());
            worst = worst.max(error);
            assert!(
                error <= 1e-5,
                "gamma {gamma}, alpha {alpha}: measure {} of {}, the quadrature's {below} of {whole}",
                got[0],
                got[1]
            );
        }
    }
    println!("measure below an angle: largest error {worst:.2e}");
    for tilt in tilts {
        for azimuth in azimuths {
            let mean = results
                .by_ref()
                .take(slices as usize)
                .map(|r| f64::from(r[0]))
                .sum::<f64>()
                / f64::from(slices);
            println!(
                "normal tilted {:.0} degrees toward {azimuth}: the slices' mean measure {mean:.6}",
                tilt.to_degrees()
            );
            assert!(
                (mean - 1.).abs() <= 1e-4,
                "a normal tilted {tilt} toward {azimuth}: its slices weigh {mean}, not the hemisphere"
            );
        }
    }
    for [low, high, gamma] in spans {
        let sectors = results
            .by_ref()
            .take(roundings as usize)
            .map(|r| f64::from(r[0]))
            .sum::<f64>()
            / f64::from(roundings);
        let share = slice_integral(low, high, gamma) / slice_integral(-FRAC_PI_2, FRAC_PI_2, gamma);
        println!(
            "angles {low:.2} to {high:.2}, gamma {gamma}: {sectors:.4} sectors, the share's {:.4}",
            share * 32.
        );
        assert!(
            (sectors - share * 32.).abs() <= 1. / f64::from(roundings),
            "angles {low} to {high}, gamma {gamma}: {sectors} sectors for a share of {share}"
        );
    }
}

/// A ground 1.2 m below the camera, with a post 0.2 m square and 0.9 m tall
/// standing on it 4 m ahead at x = `post_x`, or none, under the sky; each of
/// the three lit as `colors` says, in that order.
fn ground_and_post(pass: &Pass, post_x: Option<f32>, colors: [f32; 3]) -> [wgpu::TextureView; 3] {
    let [ground, post, sky] = colors;
    drawn(
        pass,
        &format!(
            r#"
 n=vec3(0.,1.,0.); c=vec3({sky:?}); sky=true;
 if ray.y<0. {{ t=-1.2/ray.y; sky=false; c=vec3({ground:?}); }}
 if {standing} {{
  let lo=vec3({x:?}-0.1,-1.2,-4.1); let hi=vec3({x:?}+0.1,-0.3,-3.9);
  let a=lo/ray; let b=hi/ray; let near=min(a,b); let far=max(a,b);
  let enter=max(max(near.x,near.y),near.z); let leave=min(min(far.x,far.y),far.z);
  if enter<leave && enter>0. && enter<t {{
   t=enter; sky=false; c=vec3({post:?});
   if enter==near.x {{ n=vec3(-sign(ray.x),0.,0.); }} else if enter==near.z {{ n=vec3(0.,0.,1.); }} else {{ n=vec3(0.,1.,0.); }}
  }}
 }}
"#,
            standing = post_x.is_some(),
            x = post_x.unwrap_or(0.),
        ),
    )
}

/// The ground's texel under world (`x`, -1.2, `z`).
fn ground_texel(x: f32, z: f32) -> [u32; 2] {
    let projection = projection();
    let ndc = [
        x / -z * projection.x_axis.x,
        -1.2 / -z * projection.y_axis.y,
    ];
    [
        ((ndc[0] + 1.) / 2. * SIZE[0] as f32 / 2.) as u32,
        ((1. - ndc[1]) / 2. * SIZE[1] as f32 / 2.) as u32,
    ]
}

// Defect: the sky lights what stands against it: a bounce source's texel
// that straddles a silhouette takes the sky's colour into its mean, or a
// march sample that falls on the sky is taken for a surface, so a dark post
// under a bright sky throws the sky's light onto the ground (or the ground
// onto the post). Oracle: with the ground and the post unlit and the sky at
// 8, nothing in the frame gives light, so every texel gathers and keeps
// exactly no light over frames of a still view, at a 3 m radius whose
// samples read every level; the ground beside the post is covered by it,
// which shows the post was searched.
#[test]
fn a_bright_sky_lights_nothing_at_a_silhouette() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let targets = ground_and_post(&pass, Some(0.), [0., 0., 8.]);
    let [x, y] = ground_texel(0.25, -3.8);
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let mut covered = 0.;
        pass.still_frames(
            8,
            (level, 3.),
            |_| targets.clone(),
            |frame, kept, accumulated| {
                for (name, texels) in [("gathered", accumulated), ("kept", kept.light.as_slice())] {
                    let most = texels
                        .iter()
                        .flat_map(|t| &t[..3])
                        .fold(0f32, |most, &channel| most.max(channel));
                    assert_eq!(
                        most, 0.,
                        "{level:?} frame {frame}: the sky leaks into the {name} light"
                    );
                }
                covered = kept.at(x, y)[3];
            },
        );
        println!("{level:?}: coverage beside the post {covered:.4}");
        assert!(
            covered > 0.02,
            "{level:?}: the post covers nothing: {covered}"
        );
    }
}

// Defect: light crosses a crease: the accumulation's neighbourhood, its
// reprojected taps or the filter take a texel of the other face, so a wall
// takes the light of the floor it stands on, or gives its own away. Oracle:
// with the wall lit and the plane it stands on unlit, the plane takes the
// wall's light and the wall, which sees only the unlit plane and none of
// itself, takes exactly none, in what a settled view gathers and in what it
// keeps; the plane's texel at the wall's foot, half of whose hemisphere the
// wall fills, keeps more than a quarter of its radiance, so a frame of
// nothing fails.
#[test]
fn a_wall_takes_none_of_its_own_light_across_the_corner() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let fixture = red_wall(Wall::Facing([1., 0., 0.]));
    let targets = plane_and_wall(&pass.device, &pass.queue, SIZE, projection(), &fixture);
    let on_wall = |x: u32| {
        let [ray_x, _] = receiver_ray(x, 0);
        ray_x > 0. && 0.6 / ray_x < 3.
    };
    let foot = (0..KeptTexels::half()[0])
        .find(|&x| on_wall(x))
        .expect("the wall is in view")
        - 1;
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let mut bleed = 0f32;
        let mut beside = 0.;
        pass.still_frames(
            SETTLED_FRAMES,
            (level, RADIUS),
            |_| targets.clone(),
            |_, kept, accumulated| {
                for y in 0..KeptTexels::half()[1] {
                    for x in (0..KeptTexels::half()[0]).filter(|&x| on_wall(x)) {
                        let index = KeptTexels::index(x, y);
                        bleed = bleed.max(accumulated[index][0]).max(kept.light[index][0]);
                    }
                }
                beside = kept.at(foot, KeptTexels::half()[1] / 2)[0];
            },
        );
        println!("{level:?}: corner bleed {bleed}, light at the wall's foot {beside:.4}");
        assert_eq!(
            bleed, 0.,
            "{level:?}: the wall takes light across the corner"
        );
        assert!(
            beside > 0.25,
            "{level:?}: the plane at the wall's foot keeps {beside}"
        );
    }
}

// Defect: a thin surface in front blocks everything below its horizon, as a
// horizon search without sectors does, so the light of what lies beyond a
// railing, a sign or a held card never reaches the ground before it.
// Oracle: a card 0.13 m wide floating 2.2 m above the plane, between the
// plane's receivers and a strip of the wall lit to 0.5 m above the plane.
// Taken as SCREEN_INDIRECT_THICKNESS deep, the card fills the space 1.2 to
// 2.2 m above the plane, and no ray from a receiver to the strip rises
// above 0.5 m: the strip's light passes under the card, so the receivers
// gather with the card what they gather without it, to a fiftieth, while
// their coverage rises by the card's, which shows it was searched and is
// within the 3 m radius. A horizon search gives those slices no light.
#[test]
fn light_passes_under_a_thin_surface() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let scene = |card: bool| {
        drawn(
            &pass,
            &format!(
                "t=3.; if ray.x>0. {{ let wt=0.6/ray.x; if wt<t {{ t=wt; n=vec3(-1.,0.,0.); \
                 if (ray*wt).z+3.<0.5 {{ c=vec3(1.,0.,0.); }} }} }} \
                 if {card} && pixel.x>=64. && pixel.x<80. {{ t=0.8; n=vec3(0.,0.,1.); c=vec3(0.); }}"
            ),
        )
    };
    let (with, without) = (scene(true), scene(false));
    // The plane left of the card's columns.
    let region = |mean: &[[f64; 2]]| -> [f64; 2] {
        let texels: Vec<[f64; 2]> = (4..KeptTexels::half()[1] - 4)
            .flat_map(|y| (18..30).map(move |x| mean[KeptTexels::index(x, y)]))
            .collect();
        [0, 1].map(|channel| texels.iter().map(|t| t[channel]).sum::<f64>() / texels.len() as f64)
    };
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let open = region(&pass.gather_mean(&without, (level, 3.)));
        let under = region(&pass.gather_mean(&with, (level, 3.)));
        println!(
            "{level:?}: light {:.5} without the card and {:.5} with it; coverage {:.5} and {:.5}",
            open[0], under[0], open[1], under[1]
        );
        // A thousandth of the strip's radiance: the receivers stand 0.8 to
        // 1.5 m from a strip four pixels wide.
        assert!(
            open[0] > 0.001,
            "{level:?}: the strip lights nothing: {}",
            open[0]
        );
        assert!(
            (under[0] / open[0] - 1.).abs() <= 0.02,
            "{level:?}: the card changes the strip's light from {} to {}",
            open[0],
            under[0]
        );
        assert!(
            under[1] > open[1] + 0.005,
            "{level:?}: the card covers nothing: {} against {}",
            under[1],
            open[1]
        );
    }
}

/// How far above the plane the lit square's centre lies (`lit_patch`).
const PATCH_HEIGHT: f64 = 0.45;

/// The fixture's plane and wall, unlit, with a square of the wall `side`
/// metres across lit at `radiance`, centred `PATCH_HEIGHT` from the plane.
fn lit_patch(pass: &Pass, side: f64, radiance: f64) -> [wgpu::TextureView; 3] {
    drawn(
        pass,
        &format!(
            "t=3.; if ray.x>0. {{ let wt=0.6/ray.x; if wt<t {{ t=wt; n=vec3(-1.,0.,0.); let hit=ray*wt; \
             if abs(hit.y)<{half:?} && abs(hit.z+3.-{PATCH_HEIGHT:?})<{half:?} {{ c=vec3({radiance:?}); }} }} }}",
            half = side / 2.,
        ),
    )
}

/// The light, as irradiance / PI over the patch's radiance times its
/// radiance, a point of the plane at `x`, `y` takes from `lit_patch`'s
/// square within `radius`: an independent f64 integral of the form factor
/// over the wall, the square being the wall's points whose pixel's centre
/// ray meets the wall inside it, as the fixture's raster draws it.
fn patch_light(x: f64, y: f64, side: f64, radiance: f64, radius: f64) -> f64 {
    let projection = projection();
    let (px, py) = (
        f64::from(projection.x_axis.x),
        f64::from(projection.y_axis.y),
    );
    let (width, height) = (f64::from(SIZE[0]), f64::from(SIZE[1]));
    let drawn = |wy: f64, wz: f64| {
        // The wall point (0.6, wy, wz - 3), its pixel, and that pixel's
        // centre ray's point of the wall.
        let depth = 3. - wz;
        let pixel = [
            ((0.6 / depth * px + 1.) / 2. * width).floor() + 0.5,
            ((1. - wy / depth * py) / 2. * height).floor() + 0.5,
        ];
        let ray = [
            (pixel[0] / width * 2. - 1.) / px,
            (1. - pixel[1] / height * 2.) / py,
        ];
        let t = 0.6 / ray[0];
        (ray[1] * t).abs() < side / 2. && (3. - t - PATCH_HEIGHT).abs() < side / 2.
    };
    let steps = 240;
    let reach = side / 2. + 0.15;
    let cell = 2. * reach / f64::from(steps);
    let mut light = 0.;
    for a in 0..steps {
        for b in 0..steps {
            let wy = -reach + (f64::from(a) + 0.5) * cell;
            let wz = PATCH_HEIGHT - reach + (f64::from(b) + 0.5) * cell;
            if wz <= 0. || !drawn(wy, wz) {
                continue;
            }
            let delta = [0.6 - x, wy - y, wz];
            let distance2: f64 = delta.iter().map(|d| d * d).sum();
            if distance2.sqrt() > radius {
                continue;
            }
            light += radiance * delta[2] * delta[0] / (distance2 * distance2) * cell * cell
                / std::f64::consts::PI;
        }
    }
    light
}

/// The plane's texels over which the patch's light is read: rows about the
/// patch, each texel 0.15 to 0.9 m from the wall, with its point of the
/// plane.
fn below_patch() -> Vec<([u32; 2], [f64; 2])> {
    let mut receivers = Vec::new();
    for y in 18..39 {
        for x in 0..KeptTexels::half()[0] {
            let point = receiver_ray(x, y).map(|ray| ray * 3.);
            if (0.15..=0.9).contains(&(0.6 - point[0])) {
                receivers.push(([x, y], point));
            }
        }
    }
    receivers
}

/// What the small-emitter fixture measures of one emitter, each a share of
/// the oracle's light over `below_patch` except the last three, shares of
/// the settled light.
struct Emitter {
    gathered: f64,
    settled: f64,
    texel_flicker: f64,
    region_flicker: f64,
    lowest_frame: f64,
}

/// The light `lit_patch`'s square of `side` at `radiance` gives the plane
/// below it at `level` and `radius`: by the gather's whole mean and, over 32
/// frames of a still view once it has settled, by what is kept.
fn small_emitter(
    pass: &mut Pass,
    (level, radius): (ScreenSpaceIndirect, f32),
    (side, radiance): (f64, f64),
) -> Emitter {
    let receivers = below_patch();
    let count = receivers.len() as f64;
    let targets = lit_patch(pass, side, radiance);
    let oracle = receivers
        .iter()
        .map(|&(_, [x, y])| patch_light(x, y, side, radiance, f64::from(radius)))
        .sum::<f64>()
        / count;
    let mean = pass.gather_mean(&targets, (level, radius));
    let gathered = receivers
        .iter()
        .map(|&([x, y], _)| mean[KeptTexels::index(x, y)][0])
        .sum::<f64>()
        / count;
    let mut shown: Vec<Vec<f64>> = Vec::new();
    pass.still_frames(
        SETTLED_FRAMES + 32,
        (level, radius),
        |_| targets.clone(),
        |frame, kept, _| {
            if frame >= SETTLED_FRAMES {
                shown.push(
                    receivers
                        .iter()
                        .map(|&([x, y], _)| f64::from(kept.at(x, y)[0]))
                        .collect(),
                );
            }
        },
    );
    let frames = shown.len() as f64;
    let means: Vec<f64> = (0..receivers.len())
        .map(|i| shown.iter().map(|f| f[i]).sum::<f64>() / frames)
        .collect();
    let settled = means.iter().sum::<f64>() / count;
    let rms = |values: &mut dyn Iterator<Item = f64>| (values.sum::<f64>() / frames).sqrt();
    let texel_flicker = (0..receivers.len())
        .map(|i| rms(&mut shown.iter().map(|f| (f[i] - means[i]).powi(2))))
        .sum::<f64>()
        / count
        / settled;
    let region: Vec<f64> = shown
        .iter()
        .map(|f| f.iter().sum::<f64>() / count)
        .collect();
    let emitter = Emitter {
        gathered: gathered / oracle,
        settled: settled / oracle,
        texel_flicker,
        region_flicker: rms(&mut region.iter().map(|r| (r - settled).powi(2))) / settled,
        lowest_frame: region.iter().copied().fold(f64::MAX, f64::min) / settled,
    };
    println!(
        "radius {radius} {level:?} side {side} radiance {radiance}: oracle {oracle:.5}, gathered {:.3}, settled {:.3}, texel flicker RMS {:.3}, region flicker RMS {:.3}, lowest frame {:.3}",
        emitter.gathered,
        emitter.settled,
        emitter.texel_flicker,
        emitter.region_flicker,
        emitter.lowest_frame
    );
    emitter
}

/// An emitter 0.1 m across at radiance 64 and one 0.4 m across at radiance
/// 4, of one power, at `radius`, each held to `least_light` of the oracle's
/// at least and to `most_flicker` over the region at most.
fn small_emitters_keep_their_light(radius: f32, least_light: f64, most_flicker: f64) {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let [small, large] = [(0.1, 64.), (0.4, 4.)]
            .map(|emitter| small_emitter(&mut pass, (level, radius), emitter));
        for (name, emitter) in [("0.1 m", &small), ("0.4 m", &large)] {
            assert!(
                (least_light..=1.25).contains(&emitter.gathered),
                "radius {radius} {level:?} {name}: gathers {} of the oracle's light",
                emitter.gathered
            );
            let kept = emitter.settled / emitter.gathered;
            assert!(
                (0.85..=1.15).contains(&kept),
                "radius {radius} {level:?} {name}: keeps {kept} of what it gathers"
            );
            assert!(
                emitter.region_flicker <= most_flicker
                    && emitter.lowest_frame >= 1. - 3. * most_flicker,
                "radius {radius} {level:?} {name}: region flicker {}, lowest frame {}",
                emitter.region_flicker,
                emitter.lowest_frame
            );
        }
        let sizes = small.gathered / large.gathered;
        assert!(
            (0.8..=1.25).contains(&sizes),
            "radius {radius} {level:?}: the small emitter gathers {sizes} of the large one's light"
        );
    }
}

// Defect: a small bright emitter loses or gains light against a large dim
// one of the same power (a bounce source's mean taken by something other
// than area, its depth pulled off the emitter, a sector's weight that is not
// a measure), or what is kept of it is not what was gathered (an
// accumulation that favours the frames that found it, or a filter that keeps
// each find to itself), or it flickers: found by one frame in many, it
// falls out of a history that takes its misses for a change. Oracle: an
// independent f64 integral of the form factor over the lit square
// (`patch_light`), over the plane 0.15 to 0.9 m from the wall. At the 1 m
// radius the gather's whole mean is within 0.85 to 1.25 of it for a square
// 0.1 m across at radiance 64, under a pixel wide, and for one 0.4 m across
// at radiance 4, and the two within a quarter of each other; a settled view
// keeps 0.85 to 1.15 of what it gathers; and over 32 settled frames the
// region's light stays within 0.1 RMS of its mean and never falls below 0.7
// of it.
#[test]
fn a_small_emitter_keeps_its_light_at_the_least_radius() {
    small_emitters_keep_their_light(RADIUS, 0.85, 0.1);
}

// As above at SSRT3's default 5 m radius, where a slice's twelve steps a
// side stand 0.25 m apart half a metre from the receiver and an emitter
// just above the wall's foot is weighed with the dark floor before it
// (D-103): the gather gives at least half the oracle's light, the two sizes
// still within a quarter of each other, and the region's light stays within
// 0.2 RMS of its mean and above 0.4 of it.
#[test]
fn a_small_emitter_keeps_its_light_at_the_default_radius() {
    small_emitters_keep_their_light(5., 0.5, 0.2);
}

// Defect: what an occluder leaves behind stays: the accumulation holds the
// frames that saw it for as long as a plain 16-frame history does, so
// something that moves trails its shade (SI-7). Oracle: a post stands on a
// lit ground for 24 frames of a still view and is gone from the next. With nothing left to cover it, the ground beside where it stood
// gathers no coverage, and a plain accumulation of SETTLED_FRAMES frames
// would still keep (15/16)^4, 0.77, of the post's coverage four frames on:
// 0.25 and 0.5 m from it under half of that is kept, at both levels. Where
// the post stays, the same texels keep at least 0.7 of it over those
// frames, so the history is not simply short.
#[test]
fn a_history_lets_go_of_an_occluder_that_left() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let colors = [0.5, 0.1, 0.5];
    let with = ground_and_post(&pass, Some(0.), colors);
    let without = ground_and_post(&pass, None, colors);
    let texels = [0.25, 0.5].map(|distance| ground_texel(distance, -3.8));
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        // The texels' kept coverage at the 24th frame and four frames on.
        let mut run = |leaves: bool| {
            let mut coverage = [[0f32; 2]; 2];
            pass.still_frames(
                28,
                (level, 5.),
                |frame| {
                    if leaves && frame >= 24 {
                        without.clone()
                    } else {
                        with.clone()
                    }
                },
                |frame, kept, _| {
                    for (at, &[x, y]) in texels.iter().enumerate() {
                        match frame {
                            23 => coverage[0][at] = kept.at(x, y)[3],
                            27 => coverage[1][at] = kept.at(x, y)[3],
                            _ => {}
                        }
                    }
                },
            );
            coverage
        };
        let (left, stayed) = (run(true), run(false));
        println!(
            "{level:?}: coverage beside the post {:?}; four frames after it left {:?}; had it stayed {:?}",
            left[0], left[1], stayed[1]
        );
        for at in 0..texels.len() {
            assert!(
                left[0][at] > 0.02,
                "{level:?}: the post covers nothing: {:?}",
                left[0]
            );
            let plain = (15f32 / 16.).powi(4) * left[0][at];
            assert!(
                left[1][at] <= 0.5 * plain,
                "{level:?}: four frames after the post left, {} of its coverage is kept; a plain accumulation keeps {plain}",
                left[1][at]
            );
            assert!(
                stayed[1][at] >= 0.7 * left[0][at],
                "{level:?}: the post stays and its coverage falls from {} to {}",
                left[0][at],
                stayed[1][at]
            );
        }
    }
}

// Verifies that raising SCREEN_INDIRECT_MOST_HISTORY to 32 reduces stationary
// temporal flicker after full 40-frame warmup while preserving fast SI-7
// post-removal convergence when an occluder leaves a saturated history.
#[test]
fn stationary_ssil_has_low_variance_and_fast_post_removal_convergence() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let level = ScreenSpaceIndirect::High;
    let views = lit_patch(&pass, 0.1, 64.);
    let region = below_patch();
    let mut region_series = Vec::with_capacity(32);
    let mut texel_series: Vec<Vec<f64>> = vec![Vec::with_capacity(32); region.len()];
    pass.still_frames(
        40 + 32,
        (level, RADIUS),
        |_| views.clone(),
        |frame, kept, _| {
            if frame >= 40 {
                let mut sum = 0.0f64;
                for (i, &([x, y], _)) in region.iter().enumerate() {
                    let red = f64::from(kept.at(x, y)[0]);
                    texel_series[i].push(red);
                    sum += red;
                }
                region_series.push(sum / region.len() as f64);
            }
        },
    );
    let region_mean = region_series.iter().sum::<f64>() / region_series.len() as f64;
    let region_rms = (region_series
        .iter()
        .map(|&v| ((v - region_mean) / region_mean).powi(2))
        .sum::<f64>()
        / region_series.len() as f64)
        .sqrt();
    let texel_rms = (texel_series
        .iter()
        .map(|s| {
            let m = s.iter().sum::<f64>() / s.len() as f64;
            s.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / s.len() as f64
        })
        .sum::<f64>()
        / texel_series.len() as f64)
        .sqrt()
        / region_mean;
    let colors = [0.5, 0.1, 0.5];
    let with = ground_and_post(&pass, Some(0.), colors);
    let without = ground_and_post(&pass, None, colors);
    let texels = [0.25, 0.5].map(|distance| ground_texel(distance, -3.8));
    let mut before = [0f32; 2];
    let mut after = [0f32; 2];
    pass.still_frames(
        44,
        (ScreenSpaceIndirect::Low, 5.),
        |frame| {
            if frame >= 40 {
                without.clone()
            } else {
                with.clone()
            }
        },
        |frame, kept, _| {
            for (at, &[x, y]) in texels.iter().enumerate() {
                if frame == 39 {
                    before[at] = kept.at(x, y)[3];
                } else if frame == 43 {
                    after[at] = kept.at(x, y)[3];
                }
            }
        },
    );
    eprintln!(
        "SSIL saturated (MAX_HISTORY=32): High 0.1m texel_rms={texel_rms:.4}, region_rms={region_rms:.4}; \
         Low 40f post-removal before={before:?} -> 4f after={after:?}"
    );
    assert!(
        texel_rms < 0.12 && region_rms < 0.035,
        "SSIL stationary flicker too high: texel_rms={texel_rms:.4}, region_rms={region_rms:.4}"
    );
    for at in 0..2 {
        assert!(
            after[at] < 0.15 * before[at],
            "SSIL post-removal from 40-frame history too slow at tap {at}: {after:?} vs {before:?}"
        );
    }
}

// Defect: sparse fine-mip sampling of a small bright HDR emitter produces
// isolated single-texel spikes that the mean-guided à-trous filter spreads
// into glaring bright dots across the floor, especially on the first frame
// after an emitter flashes on (count = 1), and leaves high per-texel flicker
// even once settled. Oracle: independent f64 form-factor integral
// (`patch_light`) on the 0.1 m radiance-64 emitter at the default 5 m radius,
// paired with the equal-power smooth 0.4 m radiance-4 emitter. On the first
// flash frame and once settled, peak/oracle and temporal impulse spikes stay
// tightly bounded (`<= 2.5x` flash, `<= 2.5x` and `<= 1.75x` smooth settled,
// temporal spike `<= 2.0x` Low / `<= 1.6x` High), per-texel flicker RMS stays
// `<= 0.14` (Low) / `<= 0.09` (High), and total integrated energy is preserved.
#[test]
fn a_bright_small_emitter_produces_no_firefly_dots_on_the_floor() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let receivers = below_patch();
    let oracles: Vec<f64> = receivers
        .iter()
        .map(|&(_, [x, y])| patch_light(x, y, 0.1, 64., 5.))
        .collect();
    let dark = lit_patch(&pass, 0.1, 0.);
    let lit = lit_patch(&pass, 0.1, 64.);
    for (level, max_texel_flicker, max_temporal_spike) in [
        (ScreenSpaceIndirect::Low, 0.14, 2.0),
        (ScreenSpaceIndirect::High, 0.09, 1.6),
    ] {
        // Phase 1: settle dark, then flash the bright emitter on.
        let mut flash_peak_ratio = 0.0f64;
        let mut flash_ratios = Vec::new();
        pass.still_frames(
            SETTLED_FRAMES + 4,
            (level, 5.),
            |frame| {
                if frame < SETTLED_FRAMES {
                    dark.clone()
                } else {
                    lit.clone()
                }
            },
            |frame, kept, _| {
                if frame == SETTLED_FRAMES + 1 {
                    for (idx, &([x, y], _)) in receivers.iter().enumerate() {
                        let ratio = f64::from(kept.at(x, y)[0]) / oracles[idx].max(1e-6);
                        flash_peak_ratio = flash_peak_ratio.max(ratio);
                        flash_ratios.push(ratio);
                    }
                }
            },
        );
        flash_ratios.sort_by(f64::total_cmp);
        let flash_p95 = flash_ratios[(flash_ratios.len() * 95) / 100];

        // Phase 2: settled frames (per-texel flicker + spatial peak ratio).
        let mut settled_peak_ratio = 0.0f64;
        let mut peak_info = ([0u32; 2], 0.0f64, 0.0f64);
        let mut shown: Vec<Vec<f64>> = Vec::new();
        pass.still_frames(
            SETTLED_FRAMES + 32,
            (level, 5.),
            |_| lit.clone(),
            |frame, kept, _| {
                if frame >= SETTLED_FRAMES {
                    let row: Vec<f64> = receivers
                        .iter()
                        .enumerate()
                        .map(|(idx, &([x, y], _))| {
                            let v = f64::from(kept.at(x, y)[0]);
                            let r = v / oracles[idx].max(1e-6);
                            if r > settled_peak_ratio {
                                settled_peak_ratio = r;
                                peak_info = ([x, y], v, oracles[idx]);
                            }
                            v
                        })
                        .collect();
                    shown.push(row);
                }
            },
        );
        let smooth = lit_patch(&pass, 0.4, 4.);
        let smooth_oracles: Vec<f64> = receivers
            .iter()
            .map(|&(_, [x, y])| patch_light(x, y, 0.4, 4., 5.))
            .collect();
        let mut smooth_peak_ratio = 0.0f64;
        pass.still_frames(
            SETTLED_FRAMES + 32,
            (level, 5.),
            |_| smooth.clone(),
            |frame, kept, _| {
                if frame >= SETTLED_FRAMES {
                    for (idx, &([x, y], _)) in receivers.iter().enumerate() {
                        let r = f64::from(kept.at(x, y)[0]) / smooth_oracles[idx].max(1e-6);
                        smooth_peak_ratio = smooth_peak_ratio.max(r);
                    }
                }
            },
        );
        let frames = shown.len() as f64;
        let means: Vec<f64> = (0..receivers.len())
            .map(|i| shown.iter().map(|f| f[i]).sum::<f64>() / frames)
            .collect();
        let mean_settled = means.iter().sum::<f64>() / receivers.len() as f64;
        let mean_oracle = oracles.iter().sum::<f64>() / receivers.len() as f64;
        let texel_flicker = (0..receivers.len())
            .map(|i| (shown.iter().map(|f| (f[i] - means[i]).powi(2)).sum::<f64>() / frames).sqrt())
            .sum::<f64>()
            / receivers.len() as f64
            / mean_settled.max(1e-6);
        let temporal_spike = (0..receivers.len())
            .filter(|&i| means[i] > 0.25 * mean_settled)
            .map(|i| shown.iter().map(|f| f[i]).fold(0.0f64, f64::max) / means[i])
            .fold(0.0f64, f64::max);
        let energy_share = mean_settled / mean_oracle;
        println!(
            "{level:?} small bright emitter: flash peak/oracle {flash_peak_ratio:.2} (p95 {flash_p95:.2}), settled peak/oracle {settled_peak_ratio:.2} at {:?} (v={:.4} vs oracle={:.4}; smooth 0.4m peak/oracle {smooth_peak_ratio:.2}), temporal spike {temporal_spike:.2}, texel flicker {texel_flicker:.3}, energy share {energy_share:.3}",
            peak_info.0, peak_info.1, peak_info.2
        );
        assert!(
            energy_share >= 0.5,
            "{level:?}: small bright emitter lost too much energy ({energy_share:.3} of oracle)"
        );
        assert!(
            flash_peak_ratio <= 2.5 && flash_p95 <= 1.8,
            "{level:?}: post-flash bright firefly dots on floor: peak/oracle {flash_peak_ratio:.2}, p95 {flash_p95:.2}"
        );
        assert!(
            settled_peak_ratio <= 2.5 && settled_peak_ratio <= smooth_peak_ratio * 1.75,
            "{level:?}: settled bright firefly dots on floor: peak/oracle {settled_peak_ratio:.2} vs smooth 0.4m {smooth_peak_ratio:.2}"
        );
        assert!(
            temporal_spike <= max_temporal_spike,
            "{level:?}: random bright firefly dot spiked to {temporal_spike:.2}x its settled mean (limit {max_temporal_spike})"
        );
        assert!(
            texel_flicker <= max_texel_flicker,
            "{level:?}: settled per-texel flicker RMS {texel_flicker:.3} exceeds {max_texel_flicker}"
        );
    }
}

// Defect: when SI-7's control chart rejects stale history after a sudden
// lighting step, `kept_moments.slow` resets to the new neighbourhood mean
// while `kept_moments.fast` is left half-way at the old value. On the very
// next constant frame `fast` still disagrees with `slow` and triggers a
// spurious second reset back to count 1. Oracle: after settling 20 frames
// beside a bright wall and switching the wall off at frame 20, once the
// mean accumulated count drops (history reset), it must rise monotonically
// on the next two constant frames rather than stalling or dropping again.
#[test]
fn a_change_reset_does_not_retrigger_on_the_next_frame() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let lit = plane_and_wall(
        &pass.device,
        &pass.queue,
        SIZE,
        projection(),
        &red_wall(Wall::Facing([4., 0., 0.])),
    );
    let dark = plane_and_wall(
        &pass.device,
        &pass.queue,
        SIZE,
        projection(),
        &red_wall(Wall::Facing([0.; 3])),
    );
    let band = beside_wall();
    let mut counts = Vec::new();
    pass.still_frames(
        28,
        (ScreenSpaceIndirect::High, RADIUS),
        |frame| {
            if frame < 20 {
                lit.clone()
            } else {
                dark.clone()
            }
        },
        |frame, kept, _| {
            if frame >= 19 {
                let mean_count = band
                    .iter()
                    .map(|&([x, y], _)| f64::from(kept.geometry[KeptTexels::index(x, y)][1]))
                    .sum::<f64>()
                    / band.len() as f64;
                counts.push((frame, mean_count));
            }
        },
    );
    println!("SI-7 step-change counts: {counts:?}");
    let settled = counts[0].1;
    assert!(
        settled >= 12.0,
        "history did not settle before step change: {settled}"
    );
    // Find the first frame where the step triggers a reset (count drops below
    // half of settled).
    let reset_idx = counts
        .iter()
        .position(|&(f, c)| f >= 20 && c < 0.5 * settled)
        .expect("SI-7 never reset history after wall turned off");
    let (f0, c0) = counts[reset_idx];
    let (f1, c1) = counts[reset_idx + 1];
    let (f2, c2) = counts[reset_idx + 2];
    assert!(
        c1 >= c0 + 0.7 && c2 >= c1 + 0.7,
        "spurious double-reset after change at frame {f0}: counts ({f0}:{c0:.2}, {f1}:{c1:.2}, {f2}:{c2:.2})"
    );
}

// Plausible defect: when stationary under TAA jitter, `temporal` samples the
// unjittered `previous_uv = receiver_uv(texel) - velocity.xy` so bilinear
// weights collapse to (1, 0, 0, 0) and only tap 0 is tested. Where sub-pixel
// jitter shifts a sharp step/bevel edge across an even pixel `2k`, tap 0 held
// the opposite side on the previous frame and is rejected; without falling
// back to the 2x2 bracket around `previous_uv + jitter_delta`, `count` resets
// to 1 on every Halton phase flip.
// Oracle: alternating +-0.45 px horizontal jitter across a vertical depth step
// centred on even pixel 64 (texel 32) must preserve accumulated history
// (`count >= 8.0` after 12 frames) on both jitter phases, rather than
// resetting to `count == 1.0`.
#[test]
fn temporal_keeps_history_across_subpixel_jittered_bevel_edges() {
    let Some(mut pass) = Pass::new() else {
        return;
    };
    let proj = projection();
    let pz = proj.z_axis.z;
    let pw = proj.w_axis.z;
    let mut previous_camera: Option<CameraFrame> = None;
    let mut edge_counts = Vec::new();
    for frame in 0..12u32 {
        let jitter_px: f32 = if frame % 2 == 0 { -0.45 } else { 0.45 };
        let jitter_ndc = [2.0 * jitter_px / SIZE[0] as f32, 0.0];
        let edge_x = 64.5 + jitter_px;
        let fragment = format!(
            "let z = select(-4.0, -2.0, pixel.x < {edge_x});\
             var o: Output;\
             o.normal = gbuffer_encode_normals(vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, 1.0));\
             o.color = vec4(0.2, 0.2, 0.2, 1.0);\
             o.depth = ({pz} * z + {pw}) / (-z);\
             return o;"
        );
        let targets = crate::stages::opaque::test_geometry::rasterize(
            &pass.device,
            &pass.queue,
            SIZE,
            &fragment,
        );
        let camera = CameraFrame {
            view: Mat4::IDENTITY,
            projection: proj,
            jitter: jitter_ndc,
        };
        let stable = camera.projection * camera.view;
        let h = HistoryFrame {
            stable,
            previous: stable,
            previous_camera,
            valid: frame > 0,
            frames: frame,
            camera,
            origin: glam::DVec3::ZERO,
            elapsed_seconds: 0.,
            previous_elapsed_seconds: 0.,
            visibility_mask: 0,
            visibility_changed: false,
            backdrop_yaw: None,
            previous_backdrop_yaw: 0.,
        };
        let (kept, _) = pass.frame_of(
            targets,
            false,
            (ScreenSpaceIndirect::High, RADIUS),
            &h,
            true,
        );
        previous_camera = Some(camera);
        let edge_count = kept.geometry[KeptTexels::index(32, 28)][1];
        edge_counts.push((frame, edge_count));
    }
    println!("jittered step edge texel (32,28) counts: {edge_counts:?}");
    let (_, c10) = edge_counts[10];
    let (_, c11) = edge_counts[11];
    assert!(
        c10 >= 8.0 && c11 >= 8.0,
        "sub-pixel jittered edge reset temporal history instead of keeping it via jittered 2x2 bracket: frame 10 count={c10:.2}, frame 11 count={c11:.2}"
    );
}
