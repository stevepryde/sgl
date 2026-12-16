//! A texture-level fixture for the shipping resolve. Every tick below
//! records an actual render pass. Expected values come from geometric
//! areas, exact moments of test fields or externally visible identities.
//! No test reads private integration state.
use super::*;
use wgpu::{TextureFormat, TextureView};

const ODD: [u32; 2] = [17, 9];

struct Resolve<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    context: PostFXContext,
    taa: TemporalAntiAliasing,
    size: [u32; 2],
    camera: CameraAttribs,
    previous: CameraAttribs,
    depth: TextureView,
    previous_depth: TextureView,
    motion: TextureView,
    masks: Vec<TextureView>,
    inputs: TemporalAntiAliasingAttribs,
}

fn grid<T>([width, height]: [u32; 2], sample: impl Fn(u32, u32) -> T) -> Vec<T> {
    (0..width * height)
        .map(|i| sample(i % width, i / width))
        .collect()
}

fn plane(device: &wgpu::Device, queue: &wgpu::Queue, size: [u32; 2], z: f32) -> TextureView {
    let mut encoder = device.create_command_encoder(&Default::default());
    let view = depth_at_size(device, &mut encoder, size, z);
    queue.submit([encoder.finish()]);
    view
}

fn at(camera: CameraAttribs, z: f32) -> f32 {
    camera.m_proj[10] + camera.m_proj[14] / z
}

impl<'a> Resolve<'a> {
    fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        size: [u32; 2],
        reversed: bool,
    ) -> Self {
        let mut cam = camera(reversed, 0);
        let [w, h] = size.map(|s| s as f32);
        cam.f4_viewport_size = [w, h, 1. / w, 1. / h];
        let depth = plane(device, queue, size, at(cam, 2.));
        let motion = texels_at(
            device,
            queue,
            size,
            TextureFormat::Rgba16Float,
            &half(&[0., 0., 0., 1.]).repeat((size[0] * size[1]) as usize),
        );
        Self {
            device,
            queue,
            size,
            context: PostFXContext::new(device, queue, Default::default()),
            taa: TemporalAntiAliasing::new(device),
            camera: cam,
            previous: cam,
            previous_depth: depth.clone(),
            depth,
            motion,
            masks: vec![],
            inputs: Default::default(),
        }
    }

    fn prepare(&mut self, index: u32) {
        let [width, height] = self.size;
        let flags = if self.camera.f_far_plane_depth == 0. {
            post_fx_context::FeatureFlags::REVERSED_DEPTH
        } else {
            post_fx_context::FeatureFlags::NONE
        };
        self.context.prepare_resources(
            &FrameDesc {
                index,
                width,
                height,
                output_width: width,
                output_height: height,
            },
            flags,
        );
        self.taa.prepare_resources(self.device, &self.context, 0);
    }

    fn velocity(&mut self, field: impl Fn(u32, u32) -> [f32; 4]) {
        self.motion = texels_at(
            self.device,
            self.queue,
            self.size,
            TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&grid(self.size, field)),
        );
    }

    fn tick(&mut self, index: u32, field: impl Fn(u32, u32) -> [f32; 3]) -> Vec<[f32; 3]> {
        self.prepare(index);
        let color = grid(self.size, |x, y| {
            let [r, g, b] = field(x, y);
            [r, g, b, 0.25]
        });
        // A nonfilterable WebGPU source, including on the first frame.
        let source = texels_at(
            self.device,
            self.queue,
            self.size,
            TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&color),
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.camera.ui_frame_index = index;
        self.context.execute(&mut RenderAttributes {
            device: self.device,
            queue: self.queue,
            device_context: &mut encoder,
            prev_depth_buffer_srv: &self.previous_depth,
            curr_camera: &self.camera,
            prev_camera: &self.previous,
        });
        let masks: Vec<_> = self.masks.iter().collect();
        let status = self
            .taa
            .execute(&mut temporal_anti_aliasing::RenderAttributes {
                device: self.device,
                queue: self.queue,
                device_context: &mut encoder,
                post_fx_context: &self.context,
                color_buffer_srv: &source,
                depth_buffer_srv: &self.depth,
                motion_vectors_srv: &self.motion,
                responsive_masks: &masks,
                taa_attribs: &self.inputs,
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
        assert_eq!(
            status,
            screen_space_reflection::PostFxExecutionStatus::Ready
        );
        self.queue.submit([encoder.finish()]);
        read_rgba16f(
            self.device,
            self.queue,
            self.taa.get_accumulated_frame_srv(false, 0),
        )
        .into_iter()
        .map(|[r, g, b, _]| [r, g, b])
        .collect()
    }
}

// Orthogonality and stratification constrain much more than a jitter
// amplitude limit. Folding either dimension, repeating a point or a DC
// bias breaks at least one occupancy for these dyadic pixel partitions.
#[test]
fn jitter_covers_every_dyadic_pixel_partition() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let mut sites = vec![];
    for frame in 0..=32 {
        r.prepare(frame);
        let [x, y] = r.taa.get_jitter_offset(0);
        let site = [0.5 - x * ODD[0] as f32 / 2., 0.5 + y * ODD[1] as f32 / 2.];
        if frame == 0 {
            assert_eq!(site, [0.5; 2]);
        } else {
            assert!(site.iter().all(|v| (0.0..1.).contains(v)));
            sites.push(site);
        }
        r.tick(frame, |_, _| [1.; 3]);
    }
    assert_eq!(sites[..16], sites[16..]);
    for w in [1, 2, 4, 8, 16] {
        let mut cells = [0; 16];
        for [x, y] in &sites[..16] {
            cells[(x * w as f32) as usize + w * (y * (16 / w) as f32) as usize] += 1;
        }
        assert_eq!(cells, [1; 16], "width {w}");
    }
    for i in 0..2 {
        let sum: f32 = sites.iter().map(|xy| xy[i]).sum();
        assert!((sum - 16.).abs() < 32. * f32::EPSILON);
    }
}

// An isolated pulse has no valid history once the neighbourhood
// goes dark. Check its spectral ratio, bounded energy and locality.
#[test]
fn a_one_site_filament_never_creates_a_second_light() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let mut exposure = vec![0; (ODD[0] * ODD[1]) as usize];
    for frame in 0..=49 {
        let on = |x: u32, y: u32| frame > 0 && (x + 3 * y) % 16 == (frame - 1) % 16;
        let image = r.tick(
            frame,
            |x, y| if on(x, y) { [15., 3.75, 0.] } else { [0.; 3] },
        );
        for (i, [red, green, blue]) in image.into_iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            assert_eq!(blue, 0.);
            assert_eq!(green, red / 4.);
            assert!((0. ..=15.).contains(&red));
            let unlit = (x.saturating_sub(1)..=(x + 1).min(ODD[0] - 1))
                .all(|u| (y.saturating_sub(1)..=(y + 1).min(ODD[1] - 1)).all(|v| !on(u, v)));
            // Integrate the observed pulse until the whole 3x3 goes
            // dark. Its energy is 15/16 in the bounded domain.
            // A full miss clears colour, while every sensor site still
            // counts towards the number of observations.
            let hits = &mut exposure[i];
            if unlit {
                *hits = 0;
            }
            *hits += u32::from(on(x, y));
            let expected = (15. / 16.) * *hits as f32 / (frame + 1) as f32;
            assert!(
                (red / (1. + red) - expected).abs() <= expected * 16. / 1024.,
                "tick {frame} pixel {i} red {red}, expected energy {expected}"
            );
        }
    }
}

// An HDR affine field has its box average exactly at the pixel centre.
// Keep the shared maximum constant so weights cancel. The mean of the
// spatially offset rasters gives the expected value even during warm-up.
#[test]
fn ramps_have_the_right_first_moment_at_every_tick() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let mut centroid = [0.; 2];
    for frame in 0..=32 {
        r.prepare(frame);
        let [x, y] = r.taa.get_jitter_offset(0);
        r.camera.f2_jitter = [x, y];
        let dx = -x * ODD[0] as f32 / 2.;
        let dy = y * ODD[1] as f32 / 2.;
        centroid[0] += dx;
        centroid[1] += dy;
        let result = r.tick(frame, |x, y| {
            [8192., 1. + x as f32 + dx, 1. + y as f32 + dy]
        });
        for (i, v) in result.iter().enumerate() {
            assert_eq!(v[0], 8192., "tick {frame} pixel {i}");
            // Skip viewport borders where the 3x3 neighbourhood is one-sided
            // and clamps the linear ramp inward.
            let xy = [i as u32 % ODD[0], i as u32 / ODD[0]];
            if xy
                .into_iter()
                .zip(ODD)
                .any(|(p, size)| p == 0 || p + 1 == size)
            {
                continue;
            }
            for (axis, p) in xy.into_iter().enumerate() {
                let expected = 1. + p as f32 + centroid[axis] / (frame + 1) as f32;
                let roundoff = (1. + p as f32) * (frame + 1) as f32 / 1024.;
                assert!(
                    (v[axis + 1] - expected).abs() <= roundoff,
                    "tick {frame} pixel {i} axis {axis} got {v:?}, expected {expected}"
                );
            }
        }
    }
}

// Distinct frames alternate a one-pixel grating. Since the maximum
// channel is constant, a pair of opposite phases integrates to one.
fn stripes(x: u32, y: u32, tick: u32) -> [f32; 3] {
    [3., 2. * ((x + y + (tick % 2)) % 2) as f32, 1.]
}

#[test]
fn retries_cuts_index_gaps_and_resizes_never_leak_a_sample() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let frames = [u32::MAX - 1, u32::MAX, 0, 0, 2, 2, 3, 4, 5, 6];
    for (attempt, frame) in frames.into_iter().enumerate() {
        let stray = matches!(attempt, 2 | 4);
        r.inputs.reset_accumulation = u32::from(attempt == 7);
        r.inputs.rigid_object_motion = u32::from(attempt == 9);
        if attempt == 8 {
            let fresh = Resolve::new(&d, &q, SIZE, true);
            r.size = SIZE;
            r.motion = fresh.motion;
            r.depth = fresh.depth;
            r.previous_depth = fresh.previous_depth;
            r.camera = fresh.camera;
            r.previous = fresh.previous;
        }
        let field = |x, y| {
            if stray {
                stripes(x, y, 1)
            } else {
                stripes(x, y, frame)
            }
        };
        let output = r.tick(frame, field);
        // Count each submitted observation once, including the reset
        // sample. Neither discarded attempt contributes to its retry.
        for (i, got) in output.into_iter().enumerate() {
            let (x, y) = (i as u32 % r.size[0], i as u32 / r.size[0]);
            let want = match attempt {
                1 | 6 | 9 => 1.,
                2 | 3 => (2. + field(x, y)[1]) / 3.,
                _ => field(x, y)[1],
            };
            assert_eq!([got[0], got[2]], [3., 1.]);
            assert!(
                (got[1] - want).abs() < 0.002,
                "attempt {attempt}, frame {frame}, pixel {i}, {got:?} vs {want}"
            );
        }
    }
}

// A one-texel motion out of the view cannot pick up the opposite
// border's history. A two-pixel translation in Y tests the UV sign.
#[test]
fn whole_pixel_tracks_cross_parities_and_stop_at_the_viewport() {
    let Some((d, q)) = device() else { return };
    for (scale, units) in [([1., 1.], [2., -2.]), ([2., -2.], [1., 1.])] {
        let mut r = Resolve::new(&d, &q, ODD, true);
        r.inputs.motion_scale = scale;
        let [w, h] = ODD.map(|s| s as f32);
        for (frame, dx, dy) in [(1, 0, 0), (2, 1, -2), (3, -3, 2)] {
            r.velocity(|_, _| [units[0] * dx as f32 / w, units[1] * dy as f32 / h, 0., 1.]);
            // Increase contrast every tick so a correctly transported
            // observation is inside the new variance box, even at a corner.
            let current = |x, y| {
                [
                    3.,
                    1. + (stripes(x, y, 0)[1] - 1.) * (frame as f32 / 4.),
                    1.,
                ]
            };
            let resolved = r.tick(frame, current);
            for (i, got) in resolved.into_iter().enumerate() {
                let x = (i as u32 % ODD[0]) as i32;
                let y = (i as u32 / ODD[0]) as i32;
                let inside =
                    |x, y| (0..ODD[0] as i32).contains(&x) && (0..ODD[1] as i32).contains(&y);
                let a = current(x as u32, y as u32);
                let mut expected = a[1];
                if frame >= 2 && inside(x - dx, y - dy) {
                    // Every move flips parity. Sum only the observations
                    // since the last time the track crossed the viewport.
                    let sign = (a[1] - 1.).signum();
                    expected = 1. + sign * 0.25 / 2.;
                    if frame == 3 && inside(x - dx - 1, y - dy + 2) {
                        expected = 1. + sign * (0.25 - 0.5 + 0.75) / 3.;
                    }
                }
                assert!(
                    (got[1] - expected).abs() < 0.002,
                    "frame {frame}, ({x},{y}), scale {scale:?}, got {got:?}, expected green {expected}"
                );
            }
        }
    }
}

// A moving plane, a plane at rest with a changed near plane, a real
// occluder, and sky have different visibility even when XY is identical.
#[test]
fn depth_motion_and_the_previous_projection_identify_the_surface() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        for (previous_z, motion_z, valid, keep) in [
            (2., 0., true, true),
            (1., -1., true, true),
            (1., 0., true, false),
            (1., -1., false, false),
            (0., 0., false, false),
        ] {
            let mut r = Resolve::new(&d, &q, ODD, reversed);
            let previous = camera_with_near(reversed, 0, 0.5);
            let z = if previous_z == 0. {
                previous.f_far_plane_depth
            } else {
                at(previous, previous_z)
            };
            r.camera = previous;
            r.previous = previous;
            r.depth = plane(&d, &q, ODD, z);
            r.previous_depth = r.depth.clone();
            r.tick(1, |x, y| stripes(x, y, 1));
            r.camera = camera(reversed, 2);
            r.depth = plane(&d, &q, ODD, at(r.camera, 2.));
            r.velocity(|_, _| [0., 0., motion_z, f32::from(valid)]);
            let expected = grid(
                ODD,
                |x, y| if keep { [3., 1., 1.] } else { stripes(x, y, 0) },
            );
            for (i, pixel) in r.tick(2, |x, y| stripes(x, y, 0)).iter().enumerate() {
                assert_eq!(
                    *pixel, expected[i],
                    "pixel {i} reversed {reversed}, prior Z {previous_z}, dz {motion_z}, valid {valid}"
                );
            }
        }
    }
}

// A changed half-plane in the caller's previous depth has an exact
// screen boundary. A 1-pixel pan leaves the first column out of view
// and the one-pixel neighbourhood admits the last supported column.
#[test]
fn previous_depth_and_motion_are_sampled_in_their_own_coordinates() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        r.tick(1, |_, _| [3., 1., 1.]);
        let mut encoder = d.create_command_encoder(&Default::default());
        let z = grid(SIZE, |x, _| {
            at(r.camera, if x < SIZE[0] / 2 { 2. } else { 1. })
        });
        r.previous_depth = depth_values(&d, &q, &mut encoder, &z);
        q.submit([encoder.finish()]);
        r.velocity(|_, _| [2. / SIZE[0] as f32, 0., 0., 1.]);
        let image = r.tick(2, |x, y| stripes(x, y, 0));
        for (i, pixel) in image.into_iter().enumerate() {
            let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
            let kept = (1..=SIZE[0] / 2 + 1).contains(&x);
            assert_eq!(
                pixel,
                if kept {
                    [3., (1. + stripes(x, y, 0)[1]) * 0.5, 1.]
                } else {
                    stripes(x, y, 0)
                },
                "({x},{y}) reversed {reversed}"
            );
        }
    }
}

// The mark touches a corner, a tile boundary and the last texel of an
// odd extent. Its 3x3 footprint must clear, with no help from motion.
#[test]
fn responsive_coverage_is_local_and_does_not_return_when_unbound() {
    let Some((d, q)) = device() else { return };
    for (count, channel) in [(1, 0), (2, 0), (2, 1)] {
        let mut r = Resolve::new(&d, &q, ODD, true);
        let points = [(0, 0), (8, 4), (16, 8)];
        r.tick(1, |x, y| stripes(x, y, 1));
        for i in 0..count {
            let mask = grid(ODD, |x, y| {
                if i == channel && points.contains(&(x, y)) {
                    255u8
                } else {
                    0
                }
            });
            r.masks
                .push(texels_at(&d, &q, ODD, TextureFormat::R8Unorm, &mask));
        }
        for frame in 2..=4 {
            let out = r.tick(frame, |x, y| stripes(x, y, 0));
            for (i, c) in out.iter().enumerate() {
                let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
                let marked = points
                    .iter()
                    .any(|&(a, b)| a.abs_diff(x) <= 1 && b.abs_diff(y) <= 1);
                let target = stripes(x, y, 0);
                let expected = if marked {
                    target[1]
                } else {
                    (2. + (frame - 2) as f32 * target[1]) / frame as f32
                };
                assert!(
                    (c[1] - expected).abs() < 0.002,
                    "mask {channel}/{count}, tick {frame}, ({x},{y}) got {c:?}, want {expected}"
                );
            }
            r.masks.clear();
        }
    }
}

// A translating affine ramp has an analytic value at every pixel
// centre. A sign, scale or axis error in either reconstruction shifts it.
// X changes only green and Y only blue. Keeping red dominant and fixed
// makes the exact radiometric and bounded-HDR answers coincide.
#[test]
fn fractional_motion_reconstructs_the_surface_at_the_pixel_centre() {
    let Some((d, q)) = device() else { return };
    for (dx, dy) in [(0.375, -0.25), (-0.125, 0.5)] {
        // Leave room for four successive reprojections. The
        // colour box couples the two axes even on an affine field.
        let size = [33, 25];
        let mut r = Resolve::new(&d, &q, size, true);
        let [w, h] = size.map(|v| v as f32);
        let surface = |x: f32, y: f32| [64., 4. + x, 4. + 2. * y];
        r.tick(0, |x, y| surface(x as f32, y as f32));
        r.velocity(|_, _| [dx * 2. / w, dy * (-2.) / h, 0., 1.]);
        for tick in 1..=4 {
            let jx = if tick % 2 == 0 { 0.25 } else { -0.375 };
            let jy = if tick < 3 { 0.125 } else { -0.25 };
            r.camera.f2_jitter = [jx * 2. / w, -jy * 2. / h];
            let field = |x, y| surface(x as f32 - tick as f32 * dx, y as f32 - tick as f32 * dy);
            let out = r.tick(tick, |x, y| {
                surface(
                    x as f32 - tick as f32 * dx - jx,
                    y as f32 - tick as f32 * dy - jy,
                )
            });
            for (i, c) in out.into_iter().enumerate() {
                let (x, y) = (i as u32 % size[0], i as u32 / size[0]);
                assert_eq!(c[0], 64.);
                for channel in 0..2 {
                    // No edge extension or viewport rejection can enter
                    // the support of this component on these sites.
                    if x >= 2 * tick
                        && x + 2 * tick < size[0]
                        && y >= 2 * tick
                        && y + 2 * tick < size[1]
                    {
                        let want = field(x, y)[channel + 1];
                        assert!(
                            (want - c[channel + 1]).abs() <= want * tick as f32 / 1024.,
                            "tick {tick}, ({x},{y}) channel {channel} got {c:?}, expected {want}"
                        );
                    }
                }
            }
        }
    }
}

// The negative lobes of a high-order interpolant can overshoot. A step
// admits no brightness beyond either endpoint, including at the border.
#[test]
fn fractional_step_preserves_hue_and_creates_no_radiance() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let [w, h] = ODD.map(|v| v as f32);
    for (low, high) in [(0.125, 0.5), (0.015625, 4096.)] {
        for frame in 0..9 {
            r.velocity(|_, _| [0.75 / w, 0.5 / h, 0., 1.]);
            r.camera.f2_jitter = [-0.5 / w, 0.5 / h];
            let output = r.tick(frame, |x, y| {
                let v = if x + 2 * y < 16 { low } else { high };
                [v, v * 0.25, v * 0.125]
            });
            for (i, [red, green, blue]) in output.into_iter().enumerate() {
                assert!(
                    (low..=high).contains(&red),
                    "tick {frame} pixel {i} got {red} outside [{low},{high}]"
                );
                assert!(
                    (green - red * 0.25).abs() <= red / 1024.
                        && (blue - red * 0.125).abs() <= red / 1024.,
                    "tick {frame} pixel {i}: {red:?} -> [{green:?}, {blue:?}]"
                );
            }
        }
    }
}

// Test both depth orders. Two equally close foreground texels moving entirely outside
// the old viewport must not borrow stationary background history.
#[test]
fn near_surface_owns_motion_at_a_depth_edge() {
    let Some((d, q)) = device() else { return };
    for reversed in [true, false] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        let is_front = |x, y| (x == 20 && y == 20) || (x == 22 && y == 18);
        let depths = grid(SIZE, |x, y| {
            at(r.camera, if is_front(x, y) { 1. } else { 2. })
        });
        let mut e = d.create_command_encoder(&Default::default());
        r.depth = depth_values(&d, &q, &mut e, &depths);
        q.submit([e.finish()]);
        r.previous_depth = r.depth.clone();
        r.tick(1, |x, y| stripes(x, y, 1));
        r.velocity(|x, y| [if is_front(x, y) { 4. } else { 0. }, 0., 0., 1.]);
        let out = r.tick(2, |x, y| stripes(x, y, 0));
        for (i, c) in out.into_iter().enumerate() {
            let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
            let distance = x
                .abs_diff(20)
                .max(y.abs_diff(20))
                .min(x.abs_diff(22).max(y.abs_diff(18)));
            let expected = if distance <= 1 {
                stripes(x, y, 0)
            } else {
                [3., 1., 1.]
            };
            assert_eq!(c, expected, "({x},{y}) reversed {reversed}");
        }
    }
}

// With XY motion alone a static surface still reprojects in depth under
// camera translation. A point behind the old eye has no visible history,
// even if a depth texel there happens to match today's surface.
#[test]
fn two_channel_motion_uses_the_previous_eye() {
    let Some((d, q)) = device() else { return };
    for (eye, old_depth, visible) in [(-1., 3., true), (3., 2., false)] {
        let mut r = Resolve::new(&d, &q, SIZE, true);
        let current = r.camera;
        r.previous = moved(r.camera, [0., 0., eye], 0.);
        r.camera = r.previous;
        r.motion = texture(&d, &q, TextureFormat::Rg16Float, &half(&[0., 0.]));
        r.depth = plane(&d, &q, SIZE, at(r.camera, old_depth));
        r.previous_depth = r.depth.clone();
        r.tick(1, |x, y| stripes(x, y, 1));
        r.camera = current;
        r.depth = plane(&d, &q, SIZE, at(current, 2.));
        let out = r.tick(2, |x, y| stripes(x, y, 0));
        let (x, y) = (SIZE[0] / 2, SIZE[1] / 2);
        let wanted = if visible {
            [3., 1., 1.]
        } else {
            stripes(x, y, 0)
        };
        assert_eq!(
            out[(y * SIZE[0] + x) as usize],
            wanted,
            "previous eye {eye}"
        );
    }
}

// Input saturation at the finite storage ceiling must not turn infinity
// into a NaN, overflow a running weight, or contaminate other pixels.
#[test]
fn hdr_ceiling_and_black_are_finite_through_two_periods() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for frame in 0..=32 {
        let out = r.tick(frame, |x, y| {
            if x == 8 && y == 4 {
                [f32::INFINITY; 3]
            } else {
                [0.; 3]
            }
        });
        for (i, c) in out.into_iter().enumerate() {
            let expected = if i == 4 * ODD[0] as usize + 8 {
                65504.
            } else {
                0.
            };
            assert_eq!(c, [expected; 3], "frame {frame} pixel {i}");
        }
    }
}

// A quarter-pixel move leaves an interpolated colour, not a point
// sample. Sixteen isolated vertical bars disappear at successive ticks
// of the next period. After each disappearance, neither the provisional
// image nor any later frame may reintroduce the bar.
#[test]
fn partial_tracks_do_not_publish_a_departed_bar_after_motion() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, SIZE, true);
    let wall = [0.125, 0.0625, 0.03125];
    for t in 0..=50 {
        if t == 1 || t == 2 {
            let step = if t == 1 { 0.25 } else { 0. };
            r.velocity(|_, _| [2. * step / SIZE[0] as f32, 0., 0., 1.]);
        }
        let field = |x: u32, _: u32| {
            if x % 4 == 1 && t < 2 + x / 4 {
                [32., 8., 2.]
            } else {
                wall
            }
        };
        let out = r.tick(t, field);
        for (i, c) in out.into_iter().enumerate() {
            let x = i as u32 % SIZE[0];
            if t >= 2 + x / 4 {
                assert_eq!(c, wall, "tick {t}, pixel {i}");
            }
        }
    }
}

// Red and green pulses have different exposures. A black frame
// between them must clear the first hue, even at the same site.
#[test]
fn coloured_subpixel_lights_leave_no_residual_hue() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for tick in 0..=48 {
        let sample = match tick % 16 {
            3 => [63., 0., 0.],
            5 | 13 => [0., 7., 0.],
            _ => [0.; 3],
        };
        let image = r.tick(tick, |x, y| if (x, y) == (8, 4) { sample } else { [0.; 3] });
        for (i, c) in image.into_iter().enumerate() {
            for (v, limit) in c.into_iter().zip(sample) {
                if i == 4 * ODD[0] as usize + 8 && limit > 0. {
                    // Only this observation contributes colour. Every
                    // observation since reset contributes to the age.
                    let expected = (limit / (1. + limit)) / (tick + 1) as f32;
                    assert!(
                        (v / (1. + v) - expected).abs() <= expected / 1024.,
                        "tick {tick}: {c:?}, expected energy {expected}"
                    );
                } else {
                    assert_eq!(v, 0., "tick {tick} pixel {i}");
                }
            }
        }
    }
}

// With a one-pixel period every raster site has the same colour.
// Neighbourhood clipping cannot tell a missed stripe from its removal.
// Each 1/16 increment moves the edge over exactly one more sample bin.
// A quarter, a sixteenth and their complements exercise both polarities
// and long runs with no spatial evidence at all.
#[test]
fn one_pixel_pitch_retains_the_coverage_of_each_phase() {
    let Some((d, q)) = device() else { return };
    for (bins, offset, shaded) in [(1, 11, false), (4, 4, true), (12, 13, true), (15, 7, false)] {
        let mut r = Resolve::new(&d, &q, ODD, true);
        let mut energy = 0.;
        let mut hits = 0;
        for tick in 0..=48 {
            r.prepare(tick);
            let jitter = r.taa.get_jitter_offset(0);
            r.camera.f2_jitter = jitter;
            let x = 0.5 - 0.5 * ODD[0] as f32 * jitter[0];
            let hit = (x + offset as f32 / 16.).fract() < bins as f32 / 16.;
            hits += u32::from(hit && (1..=16).contains(&tick));
            // A shallow transverse ramp tests the same visibility signal
            // without any exactly flat neighbourhoods. Red stays dominant.
            let colour = |x: u32| if shaded { (x + 1) as f32 / 256. } else { 0. };
            let dark = if shaded { 0.125 } else { 0. };
            let out = r.tick(tick, |x, _| [if hit { 1. } else { dark }, colour(x), 0.]);
            for (i, c) in out.iter().enumerate() {
                let x = i as u32 % ODD[0];
                assert_eq!(c[0], if hit { 1. } else { dark }, "tick {tick} pixel {i}");
                if shaded {
                    let lo = colour(x.saturating_sub(1));
                    let hi = colour((x + 1).min(ODD[0] - 1));
                    assert!(
                        (lo..=hi).contains(&c[1]),
                        "tick {tick} pixel {i} green {} outside [{lo}, {hi}]",
                        c[1]
                    );
                } else {
                    assert_eq!(c[1], 0.);
                }
                assert_eq!(c[2], 0.);
            }
            if tick > 0 {
                energy += out[0][0] / (1. + out[0][0]);
                if tick % 16 == 0 {
                    assert_eq!(hits, bins);
                    let truth = (bins as f32 * 0.5 + (16 - bins) as f32 * dark / (1. + dark)) / 16.;
                    assert!((energy / 16. - truth).abs() <= truth * 16. / 1024.);
                    energy = 0.;
                }
            }
        }
    }
}

// A uniform prior frame is invariant under translation. The first two
// observations have equal weight, halved again by half coverage. Red fixes exposure,
// green distinguishes both endpoints. Overlap of marks describes the
// same region twice. Adding or multiplying the two masks would fail.
#[test]
fn partial_coverage_marks_only_the_unreliable_area() {
    let Some((d, q)) = device() else { return };
    for (masks, green) in [
        (&[][..], [0.5, 1.5]),
        (&[0.5][..], [0.25, 1.75]),
        (&[0.25, 0.5][..], [0.25, 1.75]),
        (&[0.5, 0.25][..], [0.25, 1.75]),
        (&[0., 1.][..], [0., 2.]),
    ] {
        let mut r = Resolve::new(&d, &q, SIZE, true);
        r.tick(0, |_, _| [4., 1., 0.]);
        r.velocity(|_, _| [0.5 / SIZE[0] as f32, 0., 0., 1.]);
        for &amount in masks {
            let values = half(&[amount]).repeat((SIZE[0] * SIZE[1]) as usize);
            r.masks
                .push(texels_at(&d, &q, SIZE, TextureFormat::R16Float, &values));
        }
        let out = r.tick(1, |x, _| [4., (x % 2) as f32 * 2., 0.]);
        for (i, pixel) in out.into_iter().enumerate() {
            assert_eq!(pixel, [4., green[i % 2], 0.], "pixel {i}, marks {masks:?}");
        }
    }
}

// Both bars miss the centre on the previous raster. The two-pixel bar
// then disappears from *every* neighbouring ray, before the first
// estimate is complete. The half-pixel wire continues to cover exactly
// alternate sites. Reusing the whole depth interval ghosts the bar,
// while trusting just the centre erases the wire. An interior back wall
// pixel must not inherit the nearer object's colour in either Z order.
#[test]
fn a_departed_occluder_and_an_intermittent_wire_are_distinct() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        let mut encoder = d.create_command_encoder(&Default::default());
        let depth = [
            [6, 7, 29],
            [7, 8, SIZE[0]],
            [29, SIZE[0], SIZE[0]],
            [SIZE[0]; 3],
        ]
        .map(|columns| {
            let z = grid(SIZE, |x, _| {
                at(r.camera, if columns.contains(&x) { 1. } else { 2. })
            });
            depth_values(&d, &q, &mut encoder, &z)
        });
        q.submit([encoder.finish()]);
        for t in 0..=35 {
            let wire = t % 2 == 1;
            let gone = t >= 13;
            r.previous_depth = r.depth.clone();
            r.depth = depth[usize::from(gone) * 2 + usize::from(!wire)].clone();
            let image = r.tick(t, |x, _| {
                let bar = if wire { 6..8 } else { 7..9 };
                [
                    3.,
                    if (!gone && bar.contains(&x)) || (wire && x == 29) {
                        1.
                    } else {
                        0.
                    },
                    0.,
                ]
            });
            for (i, c) in image.into_iter().enumerate() {
                let x = i as u32 % SIZE[0];
                let odd = t.div_ceil(2) as f32 / (t + 1) as f32;
                let want = match x {
                    6 if !gone => odd,
                    7 if !gone => 1.,
                    8 if !gone => 1. - odd,
                    // A missed wire leaves a flat wall, unlike the
                    // alternating bar edge with spatial support.
                    29 if wire => 1. / (t + 1) as f32,
                    _ => 0.,
                };
                // Peak 3 gives an exact reciprocal scale of 1/4. Each
                // store on [0,1] loses at most 2^-11 and the error from
                // store k contributes k/n to the final mean.
                let n = (t + 1) as f32;
                let bound = (n + 1.) / 4096.;
                assert!(
                    (c[1] - want).abs() <= bound,
                    "{reversed:?} tick {t}, pixel {i}, expected {want}, got {c:?}"
                );
            }
        }
    }
}

// A hue swap within the range of a texture is indistinguishable from
// jitter. Mark the edit for one frame exactly as a material edit does.
// The old exposure must not return after the mark retires.
#[test]
fn a_marked_lighting_change_cannot_reappear_after_the_mark_retires() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, false);
    let pairs = [
        ([0.; 3], [65504., 64., 8.]),
        ([65504., 64., 8.], [0.; 3]),
        ([4., 1., 0.], [0., 1., 4.]),
        ([0.5; 3], [0.75; 3]),
    ];
    for t in 0..=65 {
        let field = |x: u32, y: u32| {
            let (start, end) = pairs[((x + y) % 4) as usize];
            if t < 22 + y { start } else { end }
        };
        r.masks.clear();
        if (22..22 + ODD[1]).contains(&t) {
            let edited = grid(ODD, |_, y| if t == 22 + y { 255u8 } else { 0 });
            r.masks
                .push(texels_at(&d, &q, ODD, TextureFormat::R8Unorm, &edited));
        }
        let output = r.tick(t, field);
        for (i, pixel) in output.into_iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            assert_eq!(pixel, field(x, y), "tick {t}, pixel ({x},{y})");
        }
    }
}

// Sixteen wires one stratum wide, each at a different offset. On the
// third cycle the layer disappears with zero motion and no edit mask.
// Four-pixel spacing keeps all 3x3 footprints independent. Every
// missed ray sees a uniform wall and must clear the previous light.
#[test]
fn a_missing_wire_is_detected_at_its_first_absent_sample() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, SIZE, true);
    let mut encoder = d.create_command_encoder(&Default::default());
    let back = r.depth.clone();
    let mut columns = Vec::new();
    for i in 0..16 {
        let z = grid(SIZE, |x, _| {
            at(r.camera, if x == 4 * i + 1 { 1. } else { 2. })
        });
        columns.push(depth_values(&d, &q, &mut encoder, &z));
    }
    q.submit([encoder.finish()]);
    for t in 0..=64 {
        r.prepare(t);
        let j = r.taa.get_jitter_offset(0);
        r.camera.f2_jitter = j;
        let site = ((0.5 - j[0] * SIZE[0] as f32 / 2.) * 16.) as usize;
        r.previous_depth = r.depth.clone();
        let present = (1..=32).contains(&t);
        r.depth = if present {
            columns[site].clone()
        } else {
            back.clone()
        };
        let out = r.tick(t, |x, _| {
            [
                3.,
                if present && x as usize == 4 * site + 1 {
                    1.
                } else {
                    0.
                },
                0.,
            ]
        });
        for (i, pixel) in out.into_iter().enumerate() {
            let x = i % SIZE[0] as usize;
            if !present || x != 4 * site + 1 {
                assert_eq!(pixel, [3., 0., 0.], "tick {t}, pixel {i}");
            } else {
                // Each stratum is visited once every sixteen ticks.
                // The wall clears the last visit but preserves age.
                let n = (t + 1) as f32;
                assert!(
                    (pixel[1] - 1. / n).abs() < 1. / 1024.,
                    "tick {t} pixel {i} {pixel:?}"
                );
            }
        }
    }
}

// Sample position on the sensor, in pixels from the texel centre.
// WGPU raster Y is opposite the projection's Y.
fn sample_offset(r: &mut Resolve<'_>, tick: u32) -> [f32; 2] {
    r.prepare(tick);
    let [x, y] = r.taa.get_jitter_offset(0);
    r.camera.f2_jitter = [x, y];
    let [w, h] = r.size.map(|s| s as f32);
    [-x * w * 0.5, y * h * 0.5]
}

// A Fourier mode integrates exactly over a square: multiply its value
// at the centre by sinc(fx)*sinc(fy). The two different directions catch
// an axis swap, the contrast detects interpolation blur even with perfect
// phase, and the stop catches a switch back to raw jittered samples.
#[test]
fn diagonal_detail_in_motion_and_on_the_first_frame_after_stopping() {
    use std::f64::consts::{PI, TAU};
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, SIZE, true);
    let [w, h] = SIZE.map(|s| s as f32);
    let modes = [(11. / 32., 10. / 32.), (-6. / 32., 4. / 32.)];
    let wave = |x: f64, y: f64| modes.map(|(fx, fy)| 0.375 * (TAU * (fx * x + fy * y)).sin());
    let sinc = |f: f64| (PI * f).sin() / (PI * f);
    let attenuation = modes.map(|(fx, fy)| sinc(fx) * sinc(fy));
    let mut previous = vec![];
    let mut pan = [0.; 2];
    let mut power = [0.; 2];
    let mut signal = [0.; 2];
    let mut squared_error = [0.; 2];
    for tick in 0..=256 {
        let step = match tick {
            32..=63 => [0.375, 0.25],
            64..=95 => [0.5, -0.5],
            96..=127 => [0.125, 0.25],
            _ => [0., 0.],
        };
        let [jx, jy] = sample_offset(&mut r, tick).map(f64::from);
        pan[0] += step[0];
        pan[1] += step[1];
        r.velocity(|_, _| [-2. * step[0] as f32 / w, 2. * step[1] as f32 / h, 0., 1.]);
        let site = |i: u32, axis: usize| f64::from(i) + 0.5 + pan[axis];
        let image = r.tick(tick, |x, y| {
            let [red, green] = wave(site(x, 0) + jx, site(y, 1) + jy);
            [(0.5 + red) as f32, (0.5 + green) as f32, 1.]
        });
        let mut step_energy = [0.; 2];
        let mut residual = [0.; 2];
        for (i, pixel) in image.iter().enumerate() {
            let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
            assert_eq!(pixel[2], 1.);
            // The central 32x32 covers a complete period on each axis,
            // without clamped samples at the viewport edge.
            if !(16..48).contains(&x) || !(8..40).contains(&y) {
                continue;
            }
            let centre = wave(site(x, 0), site(y, 1));
            for k in 0..2 {
                let v = pixel[k];
                let truth = centre[k] * attenuation[k];
                let value = f64::from(v) - 0.5;
                assert!((0.125..=0.875).contains(&v), "tick {tick}, {x},{y} {v}");
                if (32..128).contains(&tick) {
                    power[k] += truth * truth;
                    signal[k] += truth * value;
                    squared_error[k] += (value - truth).powi(2);
                }
                if tick == 128 {
                    let before: [f32; 3] = previous[i];
                    assert!(
                        (v - before[k]).abs() <= 0.75 / 16.,
                        "stop {x},{y}: {before:?} -> {pixel:?}"
                    );
                }
                if tick >= 144 {
                    let step = (v - previous[i][k]).abs();
                    assert!(step < 0.75 / 4., "tick {tick}, {x},{y}: step {step}");
                    step_energy[k] += f64::from(step).powi(2);
                }
                if tick >= 240 {
                    let error = value - truth;
                    assert!(
                        error.abs() < 0.75 / 4.,
                        "tick {tick}, {x},{y}: error {error}"
                    );
                    residual[k] += error * error;
                }
            }
        }
        // The two modes have different directions. Their joint colour
        // can leave the local box at isolated sites. Bound RMS over one
        // full spatial period for each mode on every settled frame.
        for k in 0..2 {
            let samples = 32. * 32.;
            assert!(step_energy[k] < samples * (0.75_f64 / 16.).powi(2));
            assert!(residual[k] < samples * (0.75_f64 / 16.).powi(2));
        }
        previous = image;
    }
    // Keep at least the strongest in-phase response of the matched
    // comparison (0.323 / 0.765); bound the error energy independently.
    for (k, min) in [0.33, 0.77].into_iter().enumerate() {
        let contrast = signal[k] / power[k];
        assert!(contrast >= min, "mode {k} has contrast {contrast}");
        assert!(
            squared_error[k] < power[k] * 0.5,
            "mode {k}, error {} vs power {}",
            squared_error[k],
            power[k]
        );
    }
}

// A 2.5 pixel lit strip followed by 3.5 pixels of dark paint. Exactly
// one pixel in each repeat straddles both surfaces. Integrate their
// bounded radiances by area and undo the transform analytically.
fn paint(x: u32, dx: f32) -> f32 {
    if (x % 6) as f32 + 0.5 + dx < 2.5 {
        1.125
    } else {
        0.375
    }
}

fn lit_pixel(x: u32, light: f32) -> f32 {
    if x % 6 != 2 {
        return light * paint(x, 0.);
    }
    let a = light * 1.125;
    let b = light * 0.375;
    (a + b + 2. * a * b) / (2. + a + b)
}

// Use separate brightness and hue strips so a third surface cannot
// enlarge the box. Flat interiors and the constant blue across a hue
// edge must track the current light. At a brightness edge the previous
// exposure can remain inside the new range during a fade.
#[test]
fn brightness_and_hue_fades_follow_the_light_on_both_sides_of_an_edge() {
    let Some((d, q)) = device() else { return };
    for hue in [false, true] {
        let mut r = Resolve::new(&d, &q, ODD, true);
        let mut previous = vec![];
        for t in 0u32..=188 {
            let [dx, _] = sample_offset(&mut r, t);
            let k = 0.5 + (60 - t.abs_diff(92).min(60)) as f32 / 60.;
            let image = r.tick(t, |x, _| {
                let base = paint(x, dx);
                if hue { [2., base, k] } else { [base * k; 3] }
            });
            if t >= 16 {
                for (i, &pixel) in image.iter().enumerate() {
                    let x = i as u32 % ODD[0];
                    let before: [f32; 3] = previous[i];
                    if hue {
                        assert_eq!(pixel[0], 2.);
                        assert!((pixel[2] - k).abs() <= 1. / 1024.);
                        assert!((pixel[2] - before[2]).abs() <= 1. / 60. + 2. / 1024.);
                        if x % 6 != 2 {
                            assert!(
                                (pixel[1] - paint(x, dx)).abs() <= 1. / 64.,
                                "tick {t} pixel {i} green {} drifted from {}",
                                pixel[1],
                                paint(x, dx)
                            );
                        }
                    } else {
                        let v = pixel[0];
                        assert_eq!(pixel, [v; 3]);
                        let left = paint(x.saturating_sub(1), dx);
                        let right = paint((x + 1).min(ODD[0] - 1), dx);
                        let epsilon = 1. / 1024.;
                        assert!(
                            (k * left.min(right) - epsilon..=k * left.max(right) + epsilon)
                                .contains(&v)
                        );
                        assert!(
                            (v - before[0]).abs() < 3. * 1.125 / 60.,
                            "tick {t} at {i}: {before:?} -> {pixel:?}"
                        );
                        if t <= 32 {
                            assert!((v - lit_pixel(x, k)).abs() < k * (1.125 - 0.375) / 16.);
                        }
                    }
                }
            }
            previous = image;
        }
    }
}

#[test]
fn one_ulp_on_an_adjacent_row_does_not_change_edge_relighting() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for t in 0..=33 {
        let [dx, _] = sample_offset(&mut r, t);
        let image = r.tick(t, |x, y| {
            let mut v = paint(x, dx);
            if t >= 32 {
                v *= 0.5;
                // Both adjacent rows around y=6 change by one binary16
                // step. The comparison rows around y=2 remain uniform.
                if y == 5 || y == 7 {
                    v += if v > 0.5 { 1. / 2048. } else { 1. / 8192. };
                }
            }
            [v; 3]
        });
        let w = ODD[0] as usize;
        for (a, b) in image[2 * w..3 * w].iter().zip(&image[6 * w..7 * w]) {
            assert!(
                (a[0] - b[0]).abs() <= 1. / 1024.,
                "tick {t}: {a:?} vs {b:?}"
            );
        }
    }
}

// A shadow can leave supported colours in history. Test immediate
// extinction above the shadow's brightest paint and convergence to
// the shaded integral after the old exposure has decayed.
#[test]
fn a_moving_shadow_leaves_no_bright_afterimage() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, SIZE, true);
    for t in 0u32..=288 {
        let [dx, _] = sample_offset(&mut r, t);
        let end = t.saturating_sub(32) * 3;
        let illumination = |x| if x < end { 0.5 } else { 1. };
        let image = r.tick(t, |x, _| [paint(x, dx) * illumination(x); 3]);
        if t < 16 {
            continue;
        }
        for (i, pixel) in image.into_iter().enumerate() {
            let x = i as u32 % SIZE[0];
            if x.abs_diff(end) <= 1 && t > 32 {
                continue;
            }
            let light = illumination(x);
            let c = pixel[0];
            assert_eq!(pixel, [c; 3]);
            assert!((0.375 * light..=1.125 * light).contains(&c));
            if t <= 32 || t > 272 {
                let expected = lit_pixel(x, light);
                assert!(
                    (c - expected).abs() <= (1.125 - 0.375) * light / 16.,
                    "tick {t}, pixel {i}, got {c} vs {expected}"
                );
            }
        }
    }
}

// Deterministic +/-2% lighting noise on a plane and on half-covered
// paint. Compare the resolved sequence with both the integral of the
// actual sensor sites and the independent noiseless area average.
#[test]
fn noisy_illumination_retains_energy_and_reduces_noise() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let count = (ODD[0] * ODD[1]) as usize;
    let mut sums = vec![0.; count];
    let mut window = vec![0.; count];
    let mut resolved = vec![0.; count];
    let mut rms = [0.; 2];
    let mut observations = [0; 2];
    let mut random = 0xa53c_f97bu32;
    for t in 0..=112 {
        let [dx, _] = sample_offset(&mut r, t);
        let mut source = vec![];
        for (i, sum) in sums.iter_mut().enumerate() {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            let eps = (random as f32 / u32::MAX as f32 - 0.5) * 0.04;
            let x = i as u32 % ODD[0];
            let y = i as u32 / ODD[0];
            let base = if y < 3 { 1. } else { paint(x, dx) };
            let v = base * (1. + eps);
            source.push(v);
            if t > 16 {
                *sum += f64::from(v) / (1. + f64::from(v));
            }
        }
        let image = r.tick(t, |x, y| [source[(x + ODD[0] * y) as usize]; 3]);
        if t <= 16 {
            continue;
        }
        for (i, pixel) in image.into_iter().enumerate() {
            assert_eq!(
                pixel, [pixel[0]; 3],
                "grey noise changed hue at {i}, tick {t}"
            );
            let v = f64::from(pixel[0]);
            resolved[i] += v / (1. + v);
            window[i] += v / (1. + v);
            let band = usize::from(i as u32 / ODD[0] >= 3);
            let target = if band == 0 {
                1.
            } else {
                lit_pixel(i as u32 % ODD[0], 1.)
            };
            rms[band] += f64::from(pixel[0] / target - 1.).powi(2);
            observations[band] += 1;
            if t % 16 == 0 {
                // Compare each full Sobol cycle independently. A persistent
                // exposure shift cannot cancel against a later one.
                let mean = f64::from(target) / (1. + f64::from(target));
                let error = (window[i] / 16. - mean).abs();
                assert!(
                    error < mean * 0.02,
                    "tick {t} pixel {i}: bias {error}, mean {mean}"
                );
                window[i] = 0.;
            }
        }
    }
    for (i, (actual, reference)) in resolved.into_iter().zip(sums).enumerate() {
        assert!(
            (actual - reference).abs() <= reference * 16. / 1024.,
            "pixel {i} energy {actual} vs {reference}"
        );
    }
    // The RMS of uniform noise of amplitude a is a/sqrt(3). Require
    // at least four effective samples including sensor and store error.
    for (error, n) in rms.into_iter().zip(observations) {
        let sigma = (error / f64::from(n)).sqrt();
        assert!(sigma < 0.02 / 12f64.sqrt(), "relative RMS {sigma}");
    }
}

// A stationary stroke ends halfway through a pixel. A one-ULP variation
// of its dark backing cannot expose a whole bright or dark sample. The
// flat-field test below never mixes two surfaces. The noisy stripe test
// uses much lower contrast, where loss of support is harder to detect.
#[test]
fn a_one_ulp_light_change_keeps_a_half_covered_stroke() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let dark = 1. / 16.;
    let bright = 0.75;
    // The adjacent binary16 value below 2^-4 is 2^-15 lower.
    let dimmed = dark - 1. / 32768.;
    for t in 0..=64 {
        let [dx, _] = sample_offset(&mut r, t);
        let out = r.tick(t, |x, y| {
            let background = if t > 16 && (t + y) % 3 == 0 {
                dimmed
            } else {
                dark
            };
            let v = if (x % 4) as f32 + dx < 1. {
                bright
            } else {
                background
            };
            [v * 0.25, v * 0.75, v]
        });
        if t < 16 {
            continue;
        }
        for (i, rgb) in out.iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            // Invert the area integral of the two bounded endpoints.
            let area = match x % 4 {
                0 => 1.,
                1 => 0.5,
                _ => 0.,
            };
            let expected = area * bright / (1. + bright) + (1. - area) * dark / (1. + dark);
            for (channel, tint) in [0.25, 0.75, 1.].into_iter().enumerate() {
                let observed = rgb[channel] / (1. + rgb[2]);
                let ideal = expected * tint;
                // One jitter stratum of geometric uncertainty plus
                // storage and lighting error. Fully covered pixels have
                // no sampling uncertainty.
                let contrast = bright / (1. + bright) - dark / (1. + dark);
                let error = ideal * 16. / 1024.
                    + (dark - dimmed) * tint
                    + if area == 0.5 {
                        contrast * tint / 16.
                    } else {
                        0.
                    };
                assert!(
                    (observed - ideal).abs() <= error,
                    "tick {t} ({x},{y}) channel {channel}: bounded {observed}, expected {ideal} ±{error}, RGB {rgb:?}"
                );
            }
        }
    }
}

// One binary16 step in a previously uniform field cannot invalidate
// the history, including when the perturbation changes sign every frame.
#[test]
fn single_ulp_variations_do_not_discard_a_uniform_history() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for t in 0..64 {
        let image = r.tick(t, |x, y| {
            let delta = if t <= 16 {
                0.
            } else if (t + x + y) % 2 == 0 {
                1. / 1024.
            } else {
                -1. / 1024.
            };
            // Fix the peak so both phases bracket the old colour in
            // bounded RGB as well as in linear radiance.
            [1.5 + delta, 1.5 - delta, 2.]
        });
        for (i, v) in image.into_iter().enumerate() {
            assert_eq!(v, [1.5, 1.5, 2.], "tick {t}, pixel {i}");
        }
    }
}

// A yellow slat between magenta neighbours alternates with a full
// miss. Componentwise clipping of black to their minimum creates red.
#[test]
fn staggered_depth_layers_preserve_hue_and_clear_on_a_miss() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        let mut encoder = d.create_command_encoder(&Default::default());
        let z = grid(SIZE, |x, _| {
            at(
                r.camera,
                match x {
                    31 => 1.,
                    30 | 32 => 1.25,
                    _ => 2.,
                },
            )
        });
        let slats = depth_values(&d, &q, &mut encoder, &z);
        q.submit([encoder.finish()]);
        let wall = r.depth.clone();
        let mut energy = 0.;
        for t in 0..=48 {
            let [dx, _] = sample_offset(&mut r, t);
            r.previous_depth = r.depth.clone();
            r.depth = if dx < 0. { slats.clone() } else { wall.clone() };
            let image = r.tick(t, |x, _| match x {
                31 if dx < 0. => [3., 3., 0.],
                30 | 32 if dx < 0. => [1., 0., 1.],
                _ => [0.; 3],
            });
            if t == 0 {
                continue;
            }
            for row in image.chunks_exact(SIZE[0] as usize) {
                let [v, g, b] = row[31];
                if dx < 0. {
                    assert!(
                        (1. ..=3.).contains(&v) && (0.5..=v).contains(&g) && b <= g,
                        "tick {t} yellow slat lost hue: {row:?}",
                    );
                } else {
                    assert_eq!([v, g, b], [0.; 3]);
                }
            }
            energy += image[31][0] / (1. + image[31][0]);
            if t % 16 == 0 {
                // The RGB box admits yellow from radiance 1 to 3.
                // Exactly half of the sensor sites hit the slat.
                assert!((0.25..=0.375).contains(&(energy / 16.)));
                energy = 0.;
            }
        }
    }
}

// The paint under test is on a flat panel. Jitter can put shallow trim
// under its left neighbour or a recess under its right. Neither is the
// foreground of the other. The single-depth wire and departure cases
// never replace one neighbour with an unrelated layer on the other side.
#[test]
fn a_recess_and_a_raised_edge_do_not_erase_paint_between_them() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        let mut encoder = d.create_command_encoder(&Default::default());
        let [trim, recess] = [(30, 1.), (32, 3.)].map(|(column, z)| {
            let depths = grid(SIZE, |x, _| at(r.camera, if x == column { z } else { 2. }));
            depth_values(&d, &q, &mut encoder, &depths)
        });
        q.submit([encoder.finish()]);
        let panel = r.depth.clone();
        let mut errors = [[0f32; 2]; 3];
        for t in 0..=48 {
            let [dx, _] = sample_offset(&mut r, t);
            let covered = [dx < -0.125, dx < 0., dx > 0.25];
            r.previous_depth = r.depth.clone();
            r.depth = if covered[0] {
                trim.clone()
            } else if covered[2] {
                recess.clone()
            } else {
                panel.clone()
            };
            let image = r.tick(t, |x, _| {
                let green = match x {
                    30..=32 if covered[(x - 30) as usize] => 1.,
                    _ => 0.,
                };
                [3., green, 0.]
            });
            if t == 0 {
                continue;
            }
            for row in image.chunks_exact(SIZE[0] as usize) {
                for (x, &[red, green, blue]) in row.iter().enumerate() {
                    assert_eq!([red, blue], [3., 0.]);
                    if !(30..=32).contains(&x) {
                        assert_eq!(green, 0.);
                        continue;
                    }
                    let j = x - 30;
                    let area = [0.375, 0.5, 0.25][j];
                    if !(0..3).any(|k| covered[k] && k.abs_diff(j) <= 1) {
                        assert_eq!(green, 0., "tick {t}, x {x}");
                    }
                    errors[j][0] += (green - area).powi(2);
                    errors[j][1] += (f32::from(covered[j]) - area).powi(2);
                }
            }
            if t % 16 == 0 {
                for [filtered, raw] in errors {
                    assert!(
                        filtered < raw,
                        "reversed {reversed} tick {t}: {filtered} vs {raw}"
                    );
                }
                errors = [[0.; 2]; 3];
            }
        }
    }
}

// A half-painted stripe between two darker neighbours cannot retain
// half intensity when every ray misses it. On lit phases require a
// contribution, with lower error than the jittered sample on both phases.
#[test]
fn a_stopped_stripe_reduces_error_and_respects_the_current_support() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let stripe = |x: u32, dx: f32| match x % 4 {
        1 => {
            if dx > 0. {
                1.
            } else {
                0.
            }
        }
        0 => 0.125,
        _ => 0.0625,
    };
    for t in 0..=49 {
        let [dx, _] = sample_offset(&mut r, t);
        let step = if t == 1 { 0.25 } else { 0. };
        r.velocity(|_, _| [2. * step / ODD[0] as f32, 0., 0., 1.]);
        let out = r.tick(t, |x, _| {
            [3., stripe(x, if t == 0 { 0.25 } else { dx }), 0.]
        });
        if t < 17 {
            continue;
        }
        for (i, c) in out.iter().enumerate() {
            let x = i as u32 % ODD[0];
            let expected = (stripe(x, -0.25) + stripe(x, 0.25)) * 0.5;
            if x % 4 == 1 {
                let sample = stripe(x, dx);
                assert!(
                    (c[1] - expected).abs() < (sample - expected).abs(),
                    "tick {t}, {i}: {c:?}"
                );
                if sample == 0. {
                    assert!(c[1] <= 0.125);
                } else {
                    assert!(c[1] > 0.0625);
                }
                continue;
            }
            assert!(
                (c[1] - expected).abs() <= 17. / 4096.,
                "tick {t} pixel {i}: green {}, area {expected}",
                c[1]
            );
        }
    }
}

// A narrow dark groove beside a half-lit stripe moves one stratum into
// the pixel. One site seeing the groove is not a change of illumination
// over the whole pixel. A subsequent blackout or flash, however, is.
#[test]
fn an_isolated_groove_reduces_flicker_and_clears_after_a_lighting_edit() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let bounded = |x: f64| x / (1. + x);
    // The corner must not count its own clamped reads as neighbours.
    let ink = |x, y| x % 4 == 2 || (x == 0 && y == 0);
    let mut squared = vec![[0f64; 2]; (ODD[0] * ODD[1]) as usize];
    for t in 0..=80 {
        let [dx, _] = sample_offset(&mut r, t);
        let replaced = if t < 65 { 0. } else { 8. };
        let field = |x, y| {
            let c = if t >= 49 {
                replaced
            } else if !ink(x, y) {
                0.125
            } else if dx >= 0. {
                0.5
            } else if t > 16 && dx < -7. / 16. {
                1. / 512.
            } else {
                0.0625
            };
            [c; 3]
        };
        let out = r.tick(t, field);
        if t <= 16 {
            continue;
        }
        for (i, rgb) in out.iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            if t >= 49 {
                assert_eq!(*rgb, [replaced; 3], "tick {t}, pixel {i}");
                continue;
            }
            let raw = bounded(f64::from(field(x, y)[0]));
            let expected = (8. * bounded(0.5) + 7. * bounded(0.0625) + bounded(1. / 512.)) / 16.;
            assert_eq!(*rgb, [rgb[0]; 3]);
            if !ink(x, y) {
                assert_eq!(rgb[0], 0.125);
                continue;
            }
            let v = bounded(f64::from(rgb[0]));
            assert!((raw.min(bounded(0.125))..=raw.max(bounded(0.125))).contains(&v));
            squared[i][0] += (v - expected).powi(2);
            squared[i][1] += (raw - expected).powi(2);
            if t % 16 == 0 {
                let [filtered, point] = squared[i];
                assert!(
                    filtered < point,
                    "tick {t} pixel {i}: {filtered} vs {point}"
                );
                squared[i] = [0.; 2];
            }
        }
    }
}

// One silhouette enters a formerly background-only pixel while the
// opposite one uncovers the backdrop through a textured surface. The previous period
// saw a single surface at both centres. Only one of the 16 sites changes
// sides, even though this phase alone is entirely different.
#[test]
fn creeping_silhouettes_retain_supported_coverage_and_clear_unsupported_paint() {
    let Some((d, q)) = device() else { return };
    for (reversed, wall) in [(true, false), (true, true), (false, true)] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        let back = if wall {
            at(r.camera, 2.05)
        } else {
            r.camera.f_far_plane_depth
        };
        let mut encoder = d.create_command_encoder(&Default::default());
        let layers = [17..49, 16..48].map(|span| {
            let z = grid(SIZE, |x, _| {
                if span.contains(&x) {
                    at(r.camera, 2.)
                } else {
                    back
                }
            });
            depth_values(&d, &q, &mut encoder, &z)
        });
        q.submit([encoder.finish()]);
        let background = 0.125;
        let dim = 1. / 64.;
        let lit = 1. / 32.;
        let bounded = |x: f32| f64::from(x) / (1. + f64::from(x));
        for t in 0..=64 {
            let [dx, _] = sample_offset(&mut r, t);
            // Edges are just beyond the rightmost stratum centre. A step
            // of 1/1024 pixel crosses it and no other.
            let shift = if t >= 17 { 1. / 1024. } else { 0. };
            let left = 16. + 15. / 32. + 1. / 2048.;
            let hit = |x: u32| (left..left + 32.).contains(&(x as f32 + dx + shift));
            r.previous_depth = r.depth.clone();
            r.depth = layers[usize::from(hit(16))].clone();
            r.velocity(|x, _| {
                if hit(x) {
                    [
                        if t == 17 {
                            -2. / (1024. * SIZE[0] as f32)
                        } else {
                            0.
                        },
                        0.,
                        0.,
                        1.,
                    ]
                } else {
                    [0., 0., 0., f32::from(wall)]
                }
            });
            let out = r.tick(t, |x, _| {
                [if !hit(x) {
                    background
                } else if dx + shift < 0. {
                    dim
                } else {
                    lit
                }; 3]
            });
            if t < 16 {
                continue;
            }
            for (i, c) in out.iter().enumerate() {
                let x = i as u32 % SIZE[0];
                let sample = if !hit(x) {
                    background
                } else if dx + shift < 0. {
                    dim
                } else {
                    lit
                };
                assert_eq!(*c, [c[0]; 3]);
                if !(16..=48).contains(&x) || (18..48).contains(&x) {
                    // Interior paint fills the footprint with just one
                    // colour this frame. Neither old paint nor sky survives.
                    assert_eq!(c[0], sample, "tick {t} x {x}");
                } else if x == 16 {
                    let changed = bounded(background) - bounded(c[0]);
                    let contrast = bounded(background) - bounded(lit);
                    assert!(
                        changed >= 0. && changed <= contrast / 16. + 1. / 1024.,
                        "reversed {reversed} wall {wall} tick {t} x {x}: {c:?}"
                    );
                    if hit(x) {
                        assert!(changed > 0.);
                    }
                } else {
                    assert!((dim..=background).contains(&c[0]));
                    if !hit(x) {
                        assert!(c[0] < background, "tick {t} lost all paint");
                    }
                }
            }
        }
    }
}

// A painted edge moves half a pixel left and stops, covering the right
// quarter of column 8. At the stop the centre tap and the two taps used
// to undo horizontal jitter are dark, but the right neighbour stays lit.
// A one-sided bound would erase the edge for this frame only.
#[test]
fn stopping_at_quarter_coverage_keeps_the_lit_neighbour() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let mut hits = 0;
    for t in 0..=33 {
        let [mut dx, _] = sample_offset(&mut r, t);
        if t <= 1 {
            dx = if t == 0 { 0. } else { -0.25 };
            r.camera.f2_jitter = [-2. * dx / ODD[0] as f32, 0.];
        }
        let step = if t == 1 { -0.5 } else { 0. };
        r.velocity(|_, _| [2. * step / ODD[0] as f32, 0., 0., 1.]);
        hits += u32::from(t >= 2 && dx >= 0.25);
        let boundary = if t == 0 { 8.75 } else { 8.25 };
        let out = r.tick(t, |x, _| [3., f32::from(x as f32 + dx >= boundary), 0.]);
        for (i, c) in out.iter().enumerate() {
            let x = i as u32 % ODD[0];
            let want = match (x, t) {
                (8, 1) => 0.375, // halfway between the old half-step and a quarter
                (8, 2) => 0.25,  // two observations plus a new dark site
                (8, 3..) => {
                    // Both initial samples contribute 0.375, then count
                    // the covered sites since the stop independently.
                    (0.75 + hits as f32) / (t + 1) as f32
                }
                _ => f32::from(x >= 9),
            };
            assert!(
                (c[1] - want).abs() <= 17. / 4096.,
                "tick {t} pixel {i}: green {} expected {want}",
                c[1]
            );
        }
    }
}

#[test]
fn near_black_history_cannot_turn_yellow_red_between_magenta_neighbours() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    r.tick(0, |_, _| [1. / 1024.; 3]);
    let out = r.tick(1, |x, _| if x == 8 { [3., 3., 0.] } else { [1., 0., 1.] });
    for row in out.chunks_exact(ODD[0] as usize) {
        let [red, green, blue] = row[8];
        // YCoCg variance clamping keeps the slat predominantly yellow rather
        // than collapsing it to pure red [1, 0, 0].
        assert!(
            (1. ..=3.).contains(&red) && green >= red * 0.75 && blue <= red * 0.25,
            "{:?}",
            row[8]
        );
    }
}

#[test]
fn mature_red_history_clears_on_a_stationary_greyscale_checkerboard() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for t in 0..68 {
        r.tick(t, |_, _| [3., 0., 0.]);
    }
    for (i, c) in r
        .tick(68, |x, y| [((x + y) % 2) as f32; 3])
        .into_iter()
        .enumerate()
    {
        // Zero-width Co/Cg removes 100% of red chroma on frame 1.
        assert_eq!(c[0], c[1], "pixel {i}: {c:?}");
        assert_eq!(c[1], c[2], "pixel {i}: {c:?}");
        assert!((0. ..=1.).contains(&c[0]), "pixel {i}: {c:?}");
    }
}

#[test]
fn half_pixel_transport_preserves_mixed_hues_and_suppresses_bright_emitters() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, SIZE, true);
    let ramp = |x: f32, y: f32| [32., 4. + x, 4. + 2. * y];
    r.tick(0, |x, y| match x {
        40..=56 if y < 12 => ramp((x - 40) as f32, y as f32),
        7 => [10., 1., 1.],
        8 => [1., 10., 1.],
        23 => [4096.; 3],
        _ => [0.; 3],
    });
    r.velocity(|x, _| {
        [
            1. / SIZE[0] as f32,
            if x >= 40 { -1. / SIZE[1] as f32 } else { 0. },
            0.,
            1.,
        ]
    });
    // The dark neighbours admit a darker sample, so a broken filter
    // cannot be hidden by the lower colour bound. The two history
    // hues have the same peak, hence their midpoint is the linear mean.
    let out = r.tick(1, |x, y| match x {
        40..=56 if y < 12 => ramp((x - 40) as f32 - 0.5, y as f32 - 0.5),
        8 => [5.5, 5.5, 1.],
        23 => [4096.; 3],
        _ => [0.; 3],
    });
    for (y, row) in out.chunks_exact(SIZE[0] as usize).enumerate() {
        if (1..11).contains(&y) {
            for (x, &c) in row[41..56].iter().enumerate() {
                assert_eq!(c, ramp(x as f32 + 0.5, y as f32 - 0.5));
            }
        }
        assert_eq!(row[8], [5.5, 5.5, 1.]);
        // For grey, 4096/4097 covers half the history footprint and
        // history covers half the two-frame integral. Undo the latter.
        for c in row[24] {
            let bounded = 2. * c / (1. + c);
            assert!((bounded - 2048. / 4097.).abs() < 1. / 2048., "{c}");
            let hdr = bounded / (1. - bounded);
            assert!((hdr - 4096. / 4098.).abs() < 1. / 512., "{hdr}");
        }
    }
}

// The old emitter occupies less than a quarter of the new dark pixel.
// Interpolating HDR before compression would make even this sliver white.
#[test]
fn bright_emitter_does_not_bleed_across_fractional_motion() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let edge = |x, _| [if x < 8 { 65504. } else { 0. }; 3];
    r.tick(0, edge);
    r.velocity(|_, _| [0.5 / ODD[0] as f32, 0., 0., 1.]);
    let out = r.tick(1, edge);
    for row in out.chunks_exact(ODD[0] as usize) {
        for c in row[8] {
            assert!(c > 0. && c / (1. + c) < 0.25, "dark side {c}");
        }
        assert_eq!(row[9], [0.; 3]);
    }
}

#[test]
fn constant_channel_preserved_across_multi_hue_hdr_blend() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let field = |x: u32, t: u32| {
        if (x + t).is_multiple_of(2) {
            [10., 1., 1.]
        } else {
            [1., 10., 1.]
        }
    };
    r.tick(0, |x, _| field(x, 0));
    for c in r.tick(1, |x, _| field(x, 1)) {
        // Both contributors have equal radiometric weight, so the mean
        // is on the line segment between them, even though its peak falls.
        assert_eq!(c, [5.5, 5.5, 1.]);
    }
    // Extend through 160 ticks on stationary horizontal mixed-hue edges across
    // all channel pairs, fractional coverages (1/2 and 1/8), peaks (10 and 3),
    // non-binary16 flat channels (0.1), iso-Y flat-R edges ([1024,0,4]/[1024,2,0]),
    // and a 1-ULP tilted red-blue edge: binary16 drift on zero-width or narrow
    // faces must be damped each frame rather than flashing.
    for (a, b, fixed_opt, edge_y, max_step) in [
        (
            [10.0f32, 1., 1.],
            [1.0f32, 10., 1.],
            Some((2usize, 1.0f32)),
            4.5f32,
            0.2f32,
        ),
        (
            [10., 1., 1.],
            [1., 1., 10.],
            Some((1usize, 1.)),
            4.5f32,
            0.2f32,
        ),
        (
            [1., 10., 1.],
            [1., 1., 10.],
            Some((0usize, 1.)),
            4.5f32,
            0.2f32,
        ),
        (
            [10., 1., 1.],
            [1., 1., 10.],
            Some((1usize, 1.)),
            4.125f32,
            0.2f32,
        ),
        (
            [10., 1., 1.],
            [1., 1., 10.007_812_5],
            Some((1usize, 1.)),
            4.125f32,
            0.2f32,
        ),
        (
            [3., 1., 1.],
            [1., 1., 3.],
            Some((1usize, 1.)),
            4.5f32,
            0.06f32,
        ),
        (
            [10., 1., 0.1],
            [1., 10., 0.1],
            Some((2usize, 0.099_975_586)),
            4.5f32,
            0.2f32,
        ),
        (
            [1024., 0., 4.],
            [1024., 2., 0.],
            Some((0usize, 1024.)),
            4.5f32,
            0.1f32,
        ),
        (
            [1024., 0., 4.],
            [1024., 2., 0.],
            Some((0usize, 1024.)),
            4.125f32,
            0.1f32,
        ),
        (
            [3., 2. + 1. / 512., 1.],
            [1., 3., 1. + 1. / 256.],
            None,
            4.5f32,
            0.05f32,
        ),
        (
            [3., 2. + 1. / 512., 1.],
            [1., 3., 1. + 1. / 256.],
            None,
            4.125f32,
            0.05f32,
        ),
        (
            [1.5, 0.75 + 19. / 1024., 0.],
            [1. / 32., 1.5, 3. / 512.],
            None,
            4.125f32,
            0.05f32,
        ),
        (
            [1.5, 0.75 - 1. / 512., 1. / 32.],
            [1. / 64., 1.5, 3. / 256.],
            None,
            4.5f32,
            0.05f32,
        ),
    ] {
        let frac = edge_y - 4.0;
        let lo = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
        let hi = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
        let peak_span = (hi[0] - lo[0])
            .max(hi[1] - lo[1])
            .max(hi[2] - lo[2])
            .max(1e-3);
        let mut edge = Resolve::new(&d, &q, ODD, true);
        let mut prev_row: Vec<[f32; 3]> = Vec::new();
        for t in 0..=160 {
            let [_, dy] = sample_offset(&mut edge, t);
            let out = edge.tick(t, |_, y| if (y as f32 + 0.5 + dy) < edge_y { a } else { b });
            let row = &out[4 * ODD[0] as usize..5 * ODD[0] as usize];
            for (x, &c) in row.iter().enumerate() {
                if let Some((fixed, fixed_val)) = fixed_opt {
                    assert_eq!(
                        c[fixed], fixed_val,
                        "pair {a:?}/{b:?} y={edge_y} tick {t} col {x}: {c:?}"
                    );
                }
                for ch in 0..3 {
                    assert!(
                        c[ch] >= lo[ch] - 1e-3 && c[ch] <= hi[ch] + 1e-3,
                        "pair {a:?}/{b:?} y={edge_y} tick {t} col {x} ch {ch}: {c:?}"
                    );
                    if t >= 64 {
                        let target = a[ch] * frac + b[ch] * (1.0 - frac);
                        assert!(
                            (c[ch] - target).abs() < peak_span * 0.08 + 1e-3,
                            "pair {a:?}/{b:?} y={edge_y} tick {t} col {x} lost target {target}: {c:?}"
                        );
                        let step = (c[ch] - prev_row[x][ch]).abs();
                        assert!(
                            step < max_step,
                            "pair {a:?}/{b:?} y={edge_y} tick {t} col {x} strobed by {step}: {:?} -> {c:?}",
                            prev_row[x]
                        );
                    }
                }
            }
            prev_row = row.to_vec();
        }
    }
    // Out-of-box history stays strictly inside observed RGB bounds and keeps
    // flat RGB channels exact after YCoCg + RGB clamping.
    for (prev_c, top, bot, fixed, fixed_val) in [
        (
            [10.0f32, 1.015_625, 1.],
            [10.0f32, 1., 1.],
            [1.0f32, 1., 10.],
            1usize,
            1.0f32,
        ),
        ([1024., 2., 4.], [1024., 2., 0.], [1024., 0., 4.], 0, 1024.),
    ] {
        let mut rej = Resolve::new(&d, &q, ODD, true);
        rej.tick(0, |_, _| prev_c);
        let out = rej.tick(1, |_, y| if y < 4 { top } else { bot });
        let row = &out[4 * ODD[0] as usize..5 * ODD[0] as usize];
        for (x, &c) in row.iter().enumerate() {
            assert_eq!(
                c[fixed], fixed_val,
                "flat channel drifted for {prev_c:?} over {top:?}/{bot:?} col {x}: {c:?}"
            );
            for ch in 0..3 {
                let lo = top[ch].min(bot[ch]);
                let hi = top[ch].max(bot[ch]);
                assert!(
                    (lo..=hi).contains(&c[ch]),
                    "out-of-bounds {prev_c:?} over {top:?}/{bot:?} col {x} ch {ch}: {c:?}"
                );
            }
        }
    }
}

#[test]
fn absent_intermediate_layer_is_rejected_between_two_depths() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        let mut r = Resolve::new(&d, &q, SIZE, reversed);
        let mut encoder = d.create_command_encoder(&Default::default());
        let z = grid(SIZE, |x, _| at(r.camera, if x % 2 == 0 { 2. } else { 10. }));
        r.previous_depth = depth_values(&d, &q, &mut encoder, &z);
        q.submit([encoder.finish()]);
        r.depth = r.previous_depth.clone();
        r.tick(0, |x, y| stripes(x, y, 1));
        r.depth = plane(&d, &q, SIZE, at(r.camera, 5.));
        r.velocity(|_, _| [0., 0., 1., 1.]);
        // The surface would have been at 6 m. No ray there saw it.
        assert_eq!(
            r.tick(1, |x, y| stripes(x, y, 0)),
            grid(SIZE, |x, y| stripes(x, y, 0))
        );
        // A 5 m texel wins dilation even at its 10 m neighbour. Neither
        // that neighbour nor the next plane at 15 m supplies its slope.
        r.previous_depth = plane(&d, &q, SIZE, at(r.camera, 6.));
        let mut encoder = d.create_command_encoder(&Default::default());
        let z = grid(SIZE, |x, _| {
            at(
                r.camera,
                match x {
                    30 => 5.,
                    31 => 10.,
                    _ => 15.,
                },
            )
        });
        r.depth = depth_values(&d, &q, &mut encoder, &z);
        q.submit([encoder.finish()]);
        r.velocity(|_, _| [2. / SIZE[0] as f32, 0., 0., 1.]);
        let out = r.tick(1, |x, y| stripes(x, y, 1));
        // Change parity again so an incorrectly accepted one-pixel
        // translation produces a mixture instead of the new stripe.
        assert_eq!(out[31], stripes(31, 0, 1));
    }
}

// Horizontal motion of a horizontally striped receiver cannot change its
// colour. The mark starts on a cut. Exercise both directions of travel
// and both partial and full coverage, then unbind the mask completely.
#[test]
fn reactive_departure_clears_over_a_striped_wall() {
    let Some((d, q)) = device() else { return };
    for dx in [0., 0.375, -0.375] {
        for amount in [191u8, 255] {
            let mut r = Resolve::new(&d, &q, ODD, true);
            let wall = |_: u32, y: u32| [3., (y % 2) as f32, 1.];
            let mask = grid(ODD, |x, _| if x == 8 { amount } else { 0 });
            r.masks
                .push(texels_at(&d, &q, ODD, TextureFormat::R8Unorm, &mask));
            r.tick(0, |x, y| if x == 8 { wall(x, y + 1) } else { wall(x, y) });
            r.masks.clear();
            r.velocity(|_, _| [2. * dx / ODD[0] as f32, 0., 0., 1.]);
            let out = r.tick(1, wall);
            for (i, c) in out.into_iter().enumerate() {
                let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
                assert_eq!(c, wall(x, y), "dx {dx} mask {amount} at {x},{y}");
            }
            // Retry with brighter stripes. At the outer probe only the
            // far bilinear tap touches a dilated mark (column 7 or 9).
            // One more pixel away the two wall exposures average.
            let lit = r.tick(1, |_, y| [3., 2. * (y % 2) as f32, 1.]);
            let row = &lit[3 * ODD[0] as usize..];
            let (outer, clean) = if dx < 0. { (6, 5) } else { (10, 11) };
            assert_eq!(row[outer][1], if dx == 0. { 1.5 } else { 2. });
            assert_eq!(row[clean][1], 1.5);
        }
    }
}

#[test]
fn rigid_object_motion_caps_reuse_without_discarding_history() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for t in 0..32 {
        r.tick(t, |x, y| stripes(x, y, 0));
    }
    r.inputs.rigid_object_motion = 1;
    for (i, c) in r.tick(32, |x, y| stripes(x, y, 1)).into_iter().enumerate() {
        // 90% of the settled contrast must survive a visibility edit.
        let expected = if i % 2 == 0 { 0.2 } else { 1.8 };
        assert!((c[1] - expected).abs() < 0.002, "pixel {i} {c:?}");
    }
}

#[test]
fn a_uniform_replacement_clears_colour_without_restarting_confidence() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    for t in 0..32 {
        r.tick(t, |_, _| [3., 2., 1.]);
    }
    assert!(
        r.tick(32, |_, _| [3., 0., 1.])
            .iter()
            .all(|c| *c == [3., 0., 1.])
    );
    // A single new bright sample contributes one of 34 observations.
    for (i, c) in r.tick(33, |x, y| stripes(x, y, 0)).into_iter().enumerate() {
        assert!(
            (c[1] - (i % 2) as f32 / 17.).abs() < 1. / 16384.,
            "pixel {i} {c:?}"
        );
    }
}

#[test]
fn slow_motion_changes_feedback_continuously() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let field = |y: u32| [3., (y % 2) as f32, 1.];
    for t in 0..80 {
        r.tick(t, |_, y| field(y));
    }
    // Retry the same tick to sample a speed sweep against identical history.
    // Horizontal travel cannot change this horizontal grating, so every
    // difference measures the response to the new vertical phase.
    let mut last = 0.;
    for step in 0..=110 {
        let speed = step as f32 / 1000.;
        r.velocity(|_, _| [2. * speed / ODD[0] as f32, 0., 0., 1.]);
        let g = r.tick(80, |_, y| field(y + 1))[4 * ODD[0] as usize + 8][1];
        assert!(
            g >= last && (step == 0 || g - last < 1. / 255.),
            "speed {speed} {last} -> {g}"
        );
        if step == 0 {
            assert!((g - 0.015).abs() < 0.001);
        }
        last = g;
    }
    // The final 0.11-pixel displacement loses 11% of horizontal overlap.
    assert!((last - 0.11).abs() < 0.001);

    let mask = grid(ODD, |_, _| 1u8);
    r.masks
        .push(texels_at(&d, &q, ODD, TextureFormat::R8Unorm, &mask));
    r.velocity(|_, _| [0., 0., 0., 1.]);
    r.tick(80, |_, y| field(y));
    let mut prior = 0.;
    for step in 9..=100 {
        let speed = step as f32 / 1000.;
        r.velocity(|_, _| [2. * speed / ODD[0] as f32, 0., 0., 1.]);
        let g = r.tick(81, |_, y| field(y + 1))[4 * ODD[0] as usize + 8][1];
        // Smoothstep's peak slope is 1.5 over the 90 intervals.
        // Allow the independent feedback-rate change and two half stores.
        if step == 9 {
            assert!(g > 0.015 && g < 0.015 + 2. / 255.);
        } else {
            let limit = if step == 10 {
                1. / 1024.
            } else {
                1.5 * 1.1 / 90. + 2. / 1024.
            };
            assert!(
                g >= prior && g - prior < limit,
                "speed {speed}: {prior} -> {g}"
            );
        }
        prior = g;
    }
    assert_eq!(prior, 1.);
}

#[test]
fn stationary_depth_ignores_invalid_motion_but_rejects_solid_sky_changes() {
    let Some((d, q)) = device() else { return };
    for reversed in [false, true] {
        let mut r = Resolve::new(&d, &q, ODD, reversed);
        let sky = plane(&d, &q, ODD, r.camera.f_far_plane_depth);
        let surface = r.depth.clone();
        r.tick(0, |x, y| stripes(x, y, 1));
        r.previous_depth = plane(&d, &q, ODD, at(r.camera, 6.));
        r.velocity(|_, _| [0., 0., 99., 0.]);
        let out = r.tick(1, |x, y| stripes(x, y, 0));
        assert!(out.iter().all(|c| *c == [3., 1., 1.]));
        for (old, new) in [(sky.clone(), surface.clone()), (surface, sky)] {
            r.previous_depth = old;
            r.depth = new;
            for (i, c) in r.tick(1, |x, y| stripes(x, y, 0)).into_iter().enumerate() {
                assert_eq!(c, stripes(i as u32 % ODD[0], i as u32 / ODD[0], 0));
            }
        }
    }
}
