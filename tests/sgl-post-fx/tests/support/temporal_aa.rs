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

// One phase out of sixteen lights each pixel. Its neighbours have
// different phases, so a single phase's box can be completely dark.
// Evaluate independent counts at each tick, including the 16->1 wrap.
#[test]
fn one_site_filaments_have_their_area_and_no_recurrent_pulse() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let mut reference = None;
    for frame in 0..=49 {
        let site = |x: u32, y: u32| 1 + (x + 3 * y) % 16;
        let on = |x, y| frame > 0 && site(x, y) == 1 + (frame - 1) % 16;
        let image = r.tick(
            frame,
            |x, y| if on(x, y) { [15., 3.75, 0.] } else { [0.; 3] },
        );
        for (i, v) in image.iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            // A pulse of radiance 15 has bounded energy 15/16.
            let energy = if frame >= site(x, y) {
                (15. / 16.) / frame.min(16) as f32
            } else {
                0.
            };
            let expected = energy / (1. - energy);
            for (&actual, want) in v.iter().zip([expected, expected * 0.25, 0.]) {
                assert!(
                    (actual - want).abs() <= want * 16. / 1024.,
                    "tick {frame}, ({x},{y}) {v:?} expected {want}"
                );
            }
        }
        if frame >= 16 {
            assert_eq!(
                *reference.get_or_insert_with(|| image.clone()),
                image,
                "tick {frame}"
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
        if frame <= 16 {
            centroid[0] += dx;
            centroid[1] += dy;
        }
        let result = r.tick(frame, |x, y| {
            [8192., 1. + x as f32 + dx, 1. + y as f32 + dy]
        });
        for (i, v) in result.iter().enumerate() {
            assert_eq!(v[0], 8192., "tick {frame} pixel {i}");
            for (axis, p) in [i as u32 % ODD[0], i as u32 / ODD[0]]
                .into_iter()
                .enumerate()
            {
                let expected = 1. + p as f32 + centroid[axis] / frame.clamp(1, 16) as f32;
                let roundoff = (1. + p as f32) * frame.clamp(1, 16) as f32 / 1024.;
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
        // Only the repeat of frame zero combines two valid observations.
        let expected = if attempt == 3 {
            vec![[3., 1., 1.]; output.len()]
        } else {
            grid(r.size, field)
        };
        for (i, (got, want)) in output.into_iter().zip(expected).enumerate() {
            assert_eq!(got, want, "attempt {attempt}, frame {frame}, pixel {i}");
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
        for (frame, dx, dy) in [(0, 0, 0), (1, 0, 0), (2, 1, -2), (3, -3, 2)] {
            r.velocity(|_, _| [units[0] * dx as f32 / w, units[1] * dy as f32 / h, 0., 1.]);
            let current = |x, y| stripes(x, y, 0);
            let resolved = r.tick(frame, current);
            for (i, got) in resolved.into_iter().enumerate() {
                let x = (i as u32 % ODD[0]) as i32;
                let y = (i as u32 / ODD[0]) as i32;
                let inside =
                    |x, y| (0..ODD[0] as i32).contains(&x) && (0..ODD[1] as i32).contains(&y);
                let a = current(x as u32, y as u32);
                let mut expected = a[1];
                if frame >= 2 && inside(x - dx, y - dy) {
                    // Moving by odd parity exchanges black and green.
                    expected = 1.;
                    if frame == 3 && inside(x - dx - 1, y - dy + 2) {
                        expected = (2. + a[1]) / 3.;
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
            r.tick(0, |_, _| [0.; 3]);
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
        r.tick(0, |_, _| [0.; 3]);
        r.tick(1, |x, y| stripes(x, y, 0));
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
                if kept { [3., 1., 1.] } else { stripes(x, y, 0) },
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
        r.tick(0, |_, _| [0.; 3]);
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
        let mut r = Resolve::new(&d, &q, ODD, true);
        let [w, h] = ODD.map(|v| v as f32);
        let surface = |x: f32, y: f32| [32., 4. + x, 4. + 2. * y];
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
                let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
                assert_eq!(c[0], 32.);
                for (channel, (t, n)) in [(x, ODD[0]), (y, ODD[1])].into_iter().enumerate() {
                    // No edge extension or viewport rejection can enter
                    // the support of this component on these sites.
                    if t >= tick && t + tick < n {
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
                assert_eq!(
                    [red * 0.25, red * 0.125],
                    [green, blue],
                    "tick {frame} pixel {i}"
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
        r.tick(0, |_, _| [0.; 3]);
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
        r.tick(0, |_, _| [0.; 3]);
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
// image nor later publication of a sum may reintroduce the bar.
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

// A foreground speck with two differently coloured light sources.
// Pure red and pure green have independent duty cycles. Directly add
// the bounded contributions and their masses, including the dark sites.
// This catches averaging linear HDR, clipping the minority hue, replacing
// the mean with the last observation, and losing rare samples after wrap.
#[test]
fn coloured_subpixel_light_conserves_both_exposures() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let (mut red, mut green) = (0, 0);
    let mut complete = None;
    for t in 0..=48 {
        let sample = match t % 16 {
            3 => [63., 0., 0.],
            5 | 13 => [0., 7., 0.],
            _ => [0.; 3],
        };
        if t <= 16 {
            red += i32::from(sample[0] > 0.);
            green += i32::from(sample[1] > 0.);
        }
        let out = r.tick(t, |x, y| if x == 8 && y == 4 { sample } else { [0.; 3] });
        let dark = t.clamp(1, 16) as i32 - red - green;
        // Integrate in units of 1/64: red has one unit of mass,
        // green eight, the unlit fraction sixty-four.
        let mass = (red + 8 * green + 64 * dark) as f32;
        let expected = [63. * red as f32 / mass, 56. * green as f32 / mass, 0.];
        for (i, c) in out.into_iter().enumerate() {
            if i == 4 * ODD[0] as usize + 8 {
                for (v, want) in c.into_iter().zip(expected) {
                    assert!(
                        (v - want).abs() <= want * t.min(16) as f32 / 1024.,
                        "tick {t}: {c:?}, expected {expected:?}"
                    );
                }
                if t >= 16 {
                    assert_eq!(*complete.get_or_insert(c), c, "tick {t}");
                }
            } else {
                assert_eq!(c, [0.; 3], "tick {t}, pixel {i}");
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
        let mut stable = None;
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
            if tick < 16 {
                continue;
            }
            assert_eq!(hits, bins);
            let truth = (bins as f32 * 0.5 + (16 - bins) as f32 * dark / (1. + dark)) / 16.;
            for (i, c) in out.iter().enumerate() {
                assert_eq!(c[1], colour(i as u32 % ODD[0]), "tick {tick} pixel {i}");
                assert_eq!(c[2], 0.);
                assert!(
                    (c[0] / (1. + c[0]) - truth).abs() <= truth * 16. / 1024.,
                    "{bins}/16 tick {tick} pixel {i} got {c:?}, expected energy {truth}"
                );
            }
            assert_eq!(
                *stable.get_or_insert_with(|| out.clone()),
                out,
                "tick {tick}"
            );
        }
    }
}

// The old texel covers three quarters after a quarter-pixel step. Half
// reactive coverage therefore leaves 3/8 reusable. Red fixes exposure,
// green distinguishes both endpoints. Overlap of marks describes the
// same region twice. Adding or multiplying the two masks would fail.
#[test]
fn partial_coverage_marks_only_the_unreliable_area() {
    let Some((d, q)) = device() else { return };
    for (masks, green) in [
        (&[][..], [0.75, 1.25]),
        (&[0.5][..], [0.375, 1.625]),
        (&[0.25, 0.5][..], [0.375, 1.625]),
        (&[0.5, 0.25][..], [0.375, 1.625]),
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
                let odd = if t == 0 {
                    0.
                } else if t >= 16 {
                    0.5
                } else {
                    t.div_ceil(2) as f32 / t as f32
                };
                let want = match x {
                    6 if !gone => odd,
                    7 if !gone => 1.,
                    8 if !gone => 1. - odd,
                    29 => odd,
                    _ => 0.,
                };
                // Peak 3 gives an exact reciprocal scale of 1/4. Each
                // store on [0,1] loses at most 2^-11 and the error from
                // store k contributes k/n to the final mean.
                let n = t.clamp(1, 16) as f32;
                let bound = (n + 1.) / 4096.;
                assert!(
                    (c[1] - want).abs() <= bound,
                    "{reversed:?} tick {t}, pixel {i}, expected {want}, got {c:?}"
                );
            }
        }
    }
}

// The first complete observation can be black, saturated or have the
// exact same luminance maximum as its replacement. Check the first new
// frame and all subsequent frames, including both publication boundaries.
#[test]
fn a_uniform_lighting_change_cannot_reappear_after_wrap() {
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
        let output = r.tick(t, field);
        for (i, pixel) in output.into_iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            assert_eq!(pixel, field(x, y), "tick {t}, pixel ({x},{y})");
        }
    }
}

// Sixteen wires one stratum wide, each at a different offset. On the
// third cycle the layer disappears with zero motion and no edit mask.
// A miss before the wire's first due ray is indistinguishable from
// ordinary jitter. The first absent ray must clear it and it must stay
// clear. Four-pixel spacing keeps all 3x3 footprints independent.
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
    let mut last_hit = [0; 16];
    for t in 0..=64 {
        r.prepare(t);
        let j = r.taa.get_jitter_offset(0);
        r.camera.f2_jitter = j;
        let site = ((0.5 - j[0] * SIZE[0] as f32 / 2.) * 16.) as usize;
        r.previous_depth = r.depth.clone();
        let present = (1..=32).contains(&t);
        r.depth = if present {
            last_hit[site] = t;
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
            let last = last_hit[x / 4];
            if x % 4 != 1 || last == 0 || t - last >= 16 {
                assert_eq!(pixel, [3., 0., 0.], "tick {t}, pixel {i}");
            } else {
                let n = t.min(16) as f32;
                assert!(
                    (pixel[1] - 1. / n).abs() <= (n + 1.) / 4096.,
                    "tick {t}, pixel {i} got {pixel:?}"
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
    for tick in 0..=160 {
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
                    assert_eq!(pixel, &previous[i], "tick {tick}, {x},{y}");
                    // At this pitch use the exact quadrature error of
                    // the 16 sampling sites, below 1/64 for these modes.
                    assert!(
                        (value - truth).abs() < 1. / 64.,
                        "tick {tick}, {x},{y} {v} vs {}",
                        truth + 0.5
                    );
                }
            }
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

// A gradual change cannot be published at the jitter frequency. The
// upper stripe changes its brightness; the lower stripe changes just
// blue, with its peak channel fixed. Both test every phase, including
// periods that straddle the ends of the 60-frame ramps.
#[test]
fn brightness_and_hue_fades_follow_the_light_on_both_sides_of_an_edge() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let mut previous = vec![];
    let light = |t: u32| 0.5 + (60 - t.abs_diff(92).min(60)) as f32 / 60.;
    for t in 0..=188 {
        let [dx, _] = sample_offset(&mut r, t);
        let k = light(t);
        let image = r.tick(t, |x, y| {
            let base = paint(x, dx);
            if y < 4 { [base * k; 3] } else { [2., base, k] }
        });
        if t >= 16 {
            for (i, &pixel) in image.iter().enumerate() {
                let x = i as u32 % ODD[0];
                let y = i as u32 / ODD[0];
                let channel = if y < 4 { 0 } else { 2 };
                let value = pixel[channel];
                let expected = |illum| if y < 4 { lit_pixel(x, illum) } else { illum };
                // Allow two ticks of response and one half store.
                let epsilon = 1. / 1024.;
                let lo = expected(k - 2. / 60.) - epsilon;
                let hi = expected(k + 2. / 60.) + epsilon;
                assert!(
                    (lo..=hi).contains(&value),
                    "tick {t}, {x},{y} {value} outside {lo}..{hi} at {}",
                    expected(k)
                );
                if t > 32 {
                    let before: [f32; 3] = previous[i];
                    let limit = expected(k + 2. / 60.) - expected(k) + 2. * epsilon;
                    assert!(
                        (value - before[channel]).abs() <= limit,
                        "tick {t}, {x},{y}: {before:?} -> {pixel:?}, limit {limit}"
                    );
                }
                if y >= 4 {
                    let green = if x % 6 == 2 { 0.75 } else { paint(x, 0.) };
                    assert_eq!(pixel[0], 2.);
                    assert!(
                        (pixel[1] - green).abs() < 1. / 256.,
                        "tick {t}, {x},{y} green {:?} vs {green}",
                        pixel[1]
                    );
                }
            }
        }
        previous = image;
    }
}

// Moving a shadow across the strip changes neither depth nor motion.
// Only the frame in which the shadow splits an edge's neighbours is
// ambiguous. Once both are in shadow the old exposure must not return.
#[test]
fn a_moving_shadow_leaves_no_bright_afterimage() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, SIZE, true);
    for t in 0u32..=96 {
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
            let expected = lit_pixel(x, illumination(x));
            for c in pixel {
                assert!(
                    (c - expected).abs() <= expected * 16. / 1024.,
                    "tick {t}, pixel {i}, got {c} vs {expected}"
                );
            }
        }
    }
}

// Deterministic +/-2% lighting noise on a plane and on half-covered
// paint. Build the reference from the actual sensor sites, in f64, by
// integrating bounded energy and then inverting once per pixel. This
// distinguishes reducing noise from clipping away small bright samples.
#[test]
fn noisy_illumination_retains_the_energy_of_each_period() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let count = (ODD[0] * ODD[1]) as usize;
    let mut sums = vec![0.; count];
    let mut reference = vec![0.; count];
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
            if t > 0 {
                *sum += f64::from(v) / (1. + f64::from(v));
            }
        }
        let image = r.tick(t, |x, y| [source[(x + ODD[0] * y) as usize]; 3]);
        if t == 0 {
            continue;
        }
        for (i, pixel) in image.into_iter().enumerate() {
            if t <= 16 || t % 16 == 0 {
                reference[i] = sums[i] / f64::from(t.min(16));
            }
            let expected = reference[i] / (1. - reference[i]);
            // At site k a unit roundoff in the mean contributes k/n
            // of a unit to the result. Include the corresponding mass
            // store and convert back to the bounded space for comparison.
            for v in pixel {
                let measured = f64::from(v) / (1. + f64::from(v));
                assert!(
                    (measured - reference[i]).abs() <= f64::from(t.min(16)) * reference[i] / 1024.,
                    "tick {t}, pixel {i}: {v} vs {expected}"
                );
            }
            if t >= 16 {
                let band = usize::from(i as u32 / ODD[0] >= 3);
                let target = if band == 0 {
                    1.
                } else {
                    lit_pixel(i as u32 % ODD[0], 1.)
                };
                rms[band] += f64::from(pixel[0] / target - 1.).powi(2);
                observations[band] += 1;
            }
        }
        if t % 16 == 0 {
            sums.fill(0.);
        }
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
    let mut first = Vec::new();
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
        if t == 16 {
            first.clone_from(&out);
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
                // At most one half rounding of the partial mean and one
                // of its mass at each site, plus the input perturbation.
                let error = ideal * 16. / 1024. + (dark - dimmed) * tint;
                assert!(
                    (observed - ideal).abs() <= error,
                    "tick {t} ({x},{y}) channel {channel}: bounded {observed}, expected {ideal} ±{error}, RGB {rgb:?}"
                );
            }
            if t < 32 {
                assert_eq!(
                    *rgb, first[i],
                    "discarded complete coverage at tick {t} ({x},{y})"
                );
            }
        }
    }
}

// One binary16 step in a previously uniform field cannot invalidate
// the period, including when the perturbation changes sign every frame.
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
            [1.5 + delta, 1.5 - delta, 1.5]
        });
        for (i, v) in image.into_iter().enumerate() {
            assert_eq!(v, [1.5; 3], "tick {t}, pixel {i}");
        }
    }
}

// Three half-pixel slats sit in front of a screen. The centre slat
// projects slightly closer than its neighbours. On every second X
// stratum the 3x3 footprint sees no screen, then no slats. Consecutive
// depth intervals are disjoint despite zero motion. Rejecting either
// observation would replace the complete estimate by a single sample.
#[test]
fn staggered_depth_layers_contribute_even_without_an_adjacent_common_surface() {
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
        let mut hits = 0;
        let mut full = None;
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
            if t <= 16 && dx < 0. {
                hits += 1;
            }
            let count = t.min(16) as f32;
            let bounded = 0.75 * hits as f32 / count;
            let expected = bounded / (1. - bounded);
            for row in image.chunks_exact(SIZE[0] as usize) {
                let [v, g, b] = row[31];
                assert_eq!([g, b], [v, 0.]);
                assert!(
                    (v - expected).abs() <= expected * count / 1024.,
                    "tick {t}: {v} vs {expected}"
                );
                if t >= 16 {
                    assert_eq!(v, *full.get_or_insert(v));
                }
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
        let mut hits = [0u32; 3];
        let mut settled = Vec::new();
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
            if t <= 16 {
                for (n, hit) in hits.iter_mut().zip(covered) {
                    *n += u32::from(hit);
                }
            }
            // With constant peak radiance the green channel is area.
            // The full widths are known without reading any jitter.
            let n = t.min(16) as f32;
            let area = if t >= 16 {
                [0.375, 0.5, 0.25]
            } else {
                hits.map(|k| k as f32 / n)
            };
            for (i, rgb) in image.iter().enumerate() {
                let x = i % SIZE[0] as usize;
                let expected = if (30..=32).contains(&x) {
                    area[x - 30]
                } else {
                    0.
                };
                // Sum of the k/n weighted binary16 half steps up to n.
                assert!(
                    (rgb[1] - expected).abs() <= (n + 1.) / 4096.,
                    "reversed={reversed}, tick {t}, pixel {i}: green {} expected {expected}",
                    rgb[1]
                );
                if t > 16 {
                    assert_eq!(rgb, &settled[i], "tick {t}, pixel {i}");
                }
            }
            if t == 16 {
                settled = image;
            }
        }
    }
}

// The Fourier stop test never has a final reconstruction footprint
// lying entirely to one side of the mean. Here each fourth pixel is
// half painted. Its last dark site cannot veto the other fifteen.
#[test]
fn the_last_site_after_motion_cannot_discard_the_new_integral() {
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
    let mut first = Vec::new();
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
        if t == 17 {
            first.clone_from(&out);
        }
        for (i, c) in out.iter().enumerate() {
            let x = i as u32 % ODD[0];
            let expected = (stripe(x, -0.25) + stripe(x, 0.25)) * 0.5;
            assert!(
                (c[1] - expected).abs() <= 17. / 4096.,
                "tick {t} pixel {i}: green {}, area {expected}",
                c[1]
            );
            assert_eq!(*c, first[i], "tick {t} pixel {i}");
        }
    }
}

// A narrow dark groove beside a half-lit stripe moves one stratum into
// the pixel. One site seeing the groove is not a change of illumination
// over the whole pixel. A subsequent blackout or flash, however, is.
#[test]
fn a_new_extreme_at_one_site_changes_only_its_share_of_the_pixel() {
    let Some((d, q)) = device() else { return };
    let mut r = Resolve::new(&d, &q, ODD, true);
    let bounded = |x: f64| x / (1. + x);
    // The corner must not count its own clamped reads as neighbours.
    let ink = |x, y| x % 4 == 2 || (x == 0 && y == 0);
    for t in 0..=80 {
        let [dx, _] = sample_offset(&mut r, t);
        let replaced = |y| if y < 4 { 0. } else { 8. };
        let out = r.tick(t, |x, y| {
            let c = if t >= 49 {
                replaced(y)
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
        });
        if t < 16 {
            continue;
        }
        for (i, rgb) in out.iter().enumerate() {
            let (x, y) = (i as u32 % ODD[0], i as u32 / ODD[0]);
            if t >= 49 {
                assert_eq!(*rgb, [replaced(y); 3], "tick {t}, pixel {i}");
                continue;
            }
            let groove = if t >= 32 { 1. } else { 0. };
            let expected = if ink(x, y) {
                (8. * bounded(0.5) + (8. - groove) * bounded(0.0625) + groove * bounded(1. / 512.))
                    / 16.
            } else {
                bounded(0.125)
            };
            for &c in rgb {
                let observed = bounded(f64::from(c));
                assert!(
                    (observed - expected).abs() <= expected * 16. / 1024.,
                    "tick {t}, pixel {i}: bounded {observed}, expected {expected}"
                );
            }
        }
    }
}

// One silhouette enters a formerly background-only pixel while the
// opposite one uncovers the backdrop through a textured surface. The previous period
// saw a single surface at both centres. Only one of the 16 sites changes
// sides, even though this phase alone is entirely different.
#[test]
fn creeping_silhouettes_change_one_site_instead_of_a_whole_pixel() {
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
            let paint = (bounded(lit) + bounded(dim)) * 0.5;
            let delta = if t >= 32 {
                (bounded(background) - bounded(lit)) / 16.
            } else {
                0.
            };
            for (i, c) in out.iter().enumerate() {
                let expected = match i as u32 % SIZE[0] {
                    16 => bounded(background) - delta,
                    48 => paint + delta,
                    17..48 => paint,
                    _ => bounded(background),
                };
                for &v in c {
                    assert!(
                        (bounded(v) - expected).abs() <= expected * 16. / 1024.,
                        "reversed {reversed} wall {wall} tick {t} pixel {i}: bounded {}, expected {expected}",
                        bounded(v)
                    );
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
    for t in 0..=33 {
        let [mut dx, _] = sample_offset(&mut r, t);
        if t <= 1 {
            dx = if t == 0 { 0. } else { -0.25 };
            r.camera.f2_jitter = [-2. * dx / ODD[0] as f32, 0.];
        }
        let step = if t == 1 { -0.5 } else { 0. };
        r.velocity(|_, _| [2. * step / ODD[0] as f32, 0., 0., 1.]);
        let boundary = if t == 0 { 8.75 } else { 8.25 };
        let out = r.tick(t, |x, _| [3., f32::from(x as f32 + dx >= boundary), 0.]);
        for (i, c) in out.iter().enumerate() {
            let x = i as u32 % ODD[0];
            let want = match (x, t) {
                (8, 1) => 0.375,             // halfway between the old half-step and a quarter
                (8, 2) => 0.375 * 15. / 16., // one new dark site
                (8, 3..=16) => continue,
                (8, 17..) => 0.25,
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
