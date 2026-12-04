//! Motion blur observed in real frames: an unlit square that moves, or does
//! not, across a static camera's view of a black backdrop.
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, MotionBlur, Settings};
use crate::shading::gbuffer;
use crate::{Backdrop, Camera, FrameInput, InstanceState, Mobility, Scene, test_support};
use glam::{Mat4, Vec3};

const SIZE: [u32; 2] = [100, 70];
/// The square's depth and half width in metres.
const DEPTH: f32 = 5.;
const HALF: f32 = 1.2;

fn projection() -> Mat4 {
    crate::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, 0.1)
}

/// An unlit white square facing the camera.
fn square() -> crate::asset::Asset {
    let mut asset = test_support::cube();
    asset.meshes[0] = crate::asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: [x * HALF, y * HALF, -DEPTH],
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    asset.materials[0].unlit = true;
    asset.materials[0].base = [1.; 4];
    asset
}

/// What the last of two frames left: the frame before motion blur, the
/// blurred frame when motion blur ran, and the output.
struct Frames {
    antialiased: Vec<[f32; 4]>,
    blurred: Option<Vec<[f32; 4]>>,
    output: Vec<u8>,
}

fn texels(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .chunks_exact(8)
        .map(|texel| std::array::from_fn(|channel| test_support::half(&texel[channel * 2..])))
        .collect()
}

/// How the square moves between the two frames.
#[derive(Clone, Copy, Debug)]
struct Motion {
    /// The world axis it moves along: X (across rows) or Y (down columns).
    axis: Vec3,
    /// Its positions along `axis` in the two frames, in metres.
    positions: [f32; 2],
    /// The second frame is a camera cut.
    cut: bool,
}

/// Two frames of the square, a moving instance, as `motion` moves it, with
/// motion blur at `blur` and an authored `shutter`.
fn frames(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    blur: MotionBlur,
    shutter: f32,
    motion: Motion,
) -> Frames {
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        motion_blur: blur,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(device, queue, SIZE, &settings);
    let mut scene = Scene::new(device, queue);
    let ids = scene.add_asset(device, queue, square()).unwrap();
    let mut state = InstanceState {
        model: ids.model,
        pose: Mat4::IDENTITY,
        visible: true,
        capture_visible: true,
    };
    let instance = scene
        .add_instance(device, queue, state, Mobility::Moving)
        .unwrap();
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: projection(),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.motion_blur.shutter_angle = shutter;
    let output = crate::view::targets::target(device, "motion blur frames", SIZE, gbuffer::COLOR);
    for (index, position) in motion.positions.into_iter().enumerate() {
        state.pose = Mat4::from_translation(motion.axis * position);
        scene.set_instance(queue, instance, state).unwrap();
        input.camera_cut = index == 1 && motion.cut;
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            device,
            queue,
            &mut encoder,
            &mut scene,
            &input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
    }
    let read =
        |view: &wgpu::TextureView| texels(&test_support::read(device, queue, view.texture(), 8));
    Frames {
        antialiased: read(&renderer.targets().composite),
        blurred: renderer.motion_blurred().map(read),
        output: test_support::read(device, queue, output.texture(), 8),
    }
}

/// Where a point `along` metres down `axis` at the square's depth lands on
/// that axis of the frame, in pixels (columns for X, rows for Y).
fn pixel(axis: Vec3, along: f32) -> f32 {
    let clip = projection() * (axis * along + Vec3::new(0., 0., -DEPTH)).extend(1.);
    if axis.x != 0. {
        (clip.x / clip.w + 1.) / 2. * SIZE[0] as f32
    } else {
        (1. - clip.y / clip.w) / 2. * SIZE[1] as f32
    }
}

// Plausible defects: blur along the wrong axis, with the wrong sign in y or
// the wrong length (pixels against UV, the full motion against the
// shutter's share, the setting's scale lost), blur that stops at a moving
// object's silhouette or at the edge of its tile instead of spreading over
// what is behind it (per-pixel blur's known artifact, or a lost
// neighbourhood maximum), or blur that reaches pixels its motion cannot. The
// oracle is the geometry: the square's motion projected through the camera
// gives its motion in pixels, and a shutter blurs each line of the frame
// before motion blur along that motion by a box of the shutter's share of it
// (McGuire et al. 2012). Lines the square does not cross keep their pixels
// exactly, and so do pixels beyond half the blur from the square. Each
// square ends just short of a 32-pixel tile edge, so its blur on that side
// lies in tiles that hold none of it.
#[test]
fn a_moving_square_blurs_over_the_shutters_share_of_its_motion() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    // Its right edge ends at column 61.9, its blur reaching past 64.
    let across = Motion {
        axis: Vec3::X,
        positions: [-1.77, -0.27],
        cut: false,
    };
    // Moving down, its top edge starts at row 31.7, its blur reaching above 32.
    let down = Motion {
        axis: Vec3::Y,
        positions: [0.555, -0.945],
        cut: false,
    };
    for (motion, blur, shutter, scale) in [
        (across, MotionBlur::Full, 1., 1.),
        (across, MotionBlur::Full, 0.6, 1.),
        (across, MotionBlur::Reduced, 1., 0.5),
        (down, MotionBlur::Full, 1., 1.),
    ] {
        let frames = frames(&device, &queue, blur, shutter, motion);
        let blurred = frames.blurred.expect("motion blur ran");
        let travel =
            pixel(motion.axis, motion.positions[1]) - pixel(motion.axis, motion.positions[0]);
        let length = travel.abs() * shutter * scale;
        let [width, height] = SIZE.map(|v| v as usize);
        // Lines along the motion: rows for X, columns for Y.
        let (lines, span) = if motion.axis.x != 0. {
            (height, width)
        } else {
            (width, height)
        };
        let at = |line: usize, k: usize| {
            if motion.axis.x != 0. {
                line * width + k
            } else {
                k * width + line
            }
        };
        let crossed: Vec<usize> = (0..lines)
            .filter(|&line| (0..span).any(|k| frames.antialiased[at(line, k)][0] > 0.))
            .collect();
        assert!(
            crossed.len() > 20,
            "the square crosses {} lines",
            crossed.len()
        );
        let ends = [-HALF, HALF].map(|side| pixel(motion.axis, motion.positions[1] + side));
        let (first, last) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
        for line in 0..lines {
            let before: Vec<[f32; 4]> =
                (0..span).map(|k| frames.antialiased[at(line, k)]).collect();
            for k in 0..span {
                let after = blurred[at(line, k)];
                let centre = k as f32 + 0.5;
                let outside = centre < first - length / 2. - 1. || centre > last + length / 2. + 1.;
                let label = format!(
                    "{:?} {blur:?} shutter {shutter}: line {line}, pixel {k}",
                    motion.axis
                );
                if !crossed.contains(&line) || outside {
                    assert_eq!(after, before[k], "{label} beyond the blur changed");
                    continue;
                }
                // The line before blur averaged over the blur's box.
                let (start, end) = (centre - length / 2., centre + length / 2.);
                let expected = (0..span)
                    .map(|j| {
                        let overlap = (end.min(j as f32 + 1.) - start.max(j as f32)).max(0.);
                        overlap * before[j][0]
                    })
                    .sum::<f32>()
                    / length;
                assert!(
                    (after[0] - expected).abs() < 0.15,
                    "{label} is {} where a {length:.1} px box gives {expected}",
                    after[0]
                );
            }
        }
    }
}

// Plausible defects: the filter changes pixels that did not move (noise,
// rounding through its weights, tiles that blur without motion), or motion
// that should be zero is not (a static camera's or a resting instance's).
// The oracle is the same frames with motion blur off: a square at rest in
// front of a static camera presents exactly the same output with motion
// blur at full strength.
#[test]
fn a_static_frame_is_unchanged_by_motion_blur() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let resting = Motion {
        axis: Vec3::X,
        positions: [0.3, 0.3],
        cut: false,
    };
    let off = frames(&device, &queue, MotionBlur::Off, 1., resting);
    let full = frames(&device, &queue, MotionBlur::Full, 1., resting);
    assert!(full.blurred.is_some(), "motion blur ran");
    assert!(off.blurred.is_none(), "motion blur did not run while off");
    assert!(off.output == full.output, "a static frame changed");
}

// Plausible defect: a frame that restarts history blurs a moving instance by
// its motion from before the restart, smearing a respawned or teleported
// object across the screen, as TAA would ghost it if it kept history. The
// oracle is the same frames with motion blur off: after a camera cut, the
// moving square presents exactly as it does without motion blur.
#[test]
fn a_camera_cut_frame_is_not_blurred() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let teleported = Motion {
        axis: Vec3::X,
        positions: [-1.77, -0.27],
        cut: true,
    };
    let off = frames(&device, &queue, MotionBlur::Off, 1., teleported);
    let full = frames(&device, &queue, MotionBlur::Full, 1., teleported);
    assert!(off.output == full.output, "a camera-cut frame was blurred");
}

/// The tile passes and the filter run directly on fixture targets: a
/// frame, surface depth and a blur vector per pixel, with a static camera's
/// near plane of 0.1 m and the noise of frame 3.
struct Fixture {
    size: [u32; 2],
    filter: super::Filter,
    frame: wgpu::TextureView,
    motion: wgpu::TextureView,
    depth: wgpu::TextureView,
}

const NEAR: f32 = 0.1;

impl Fixture {
    /// `color` and `depth` (linear, in metres) per pixel, rows top to
    /// bottom.
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: [u32; 2],
        color: &[[f32; 4]],
        depth: &[f32],
    ) -> Self {
        let device_depth: Vec<f32> = depth.iter().map(|z| NEAR / z).collect();
        let motion = vec![[0.; 4]; (size[0] * size[1]) as usize];
        Self {
            size,
            filter: super::Filter::new(&crate::view::compile::Creator::now(device)).now(),
            frame: test_support::hdr_texture(device, queue, size, color),
            motion: test_support::hdr_texture(device, queue, size, &motion),
            depth: test_support::depth_texture(device, queue, size, &device_depth),
        }
    }

    /// The blurred frame where each pixel's blur vector is `velocity`, in
    /// pixels: the motion target holds it, scaled by 1.
    fn blur(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        velocity: &[[f32; 2]],
    ) -> Vec<[f32; 4]> {
        let halves: Vec<u16> = velocity
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0., 0.])
            .map(test_support::to_half)
            .collect();
        queue.write_texture(
            self.motion.texture().as_image_copy(),
            bytemuck::cast_slice(&halves),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.size[0] * 8),
                rows_per_image: Some(self.size[1]),
            },
            self.motion.texture().size(),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        self.filter.dispatch(
            (device, &crate::view::compile::Compiler::new(device), queue),
            &mut encoder,
            &self.frame,
            [&self.motion, &self.depth],
            (
                crate::shading::motion_tiles::MotionTilesUniform {
                    velocity_scale: [1.; 2],
                    render_scale: [1.; 2],
                },
                super::MotionBlurUniform {
                    near: NEAR,
                    frame: 3,
                },
            ),
            None,
        );
        queue.submit([encoder.finish()]);
        texels(&test_support::read(
            device,
            queue,
            self.filter.output.as_ref().unwrap().texture(),
            8,
        ))
    }
}

/// Every pixel of `size`, rows top to bottom, mapped through `f`.
fn per_pixel<T>(size: [u32; 2], f: impl Fn(u32, u32) -> T) -> Vec<T> {
    (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
        .map(|[x, y]| f(x, y))
        .collect()
}

// Plausible defect: motion blur turning a texel of +infinity, which an
// RGBA16F frame holds where radiance passed its range on a backend that
// rounds overflow to infinity (#464) and which reaches it unclamped when
// neither TAA nor FSR ran, into NaN or spreading it as infinity: its filter
// weighs each sample, a weight of 0 times infinity is NaN, and its averages
// carry infinity to every pixel that gathers the texel. The frame moves
// 9.6 pixels across its left part and stands still on its right, so tiles
// of every variant (early exit, the cheap average and the weighted filter)
// gather an infinite texel. Oracle: RD-4's finite-output invariant over the
// blurred frame.
#[test]
fn infinite_texels_blur_into_a_finite_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [96u32, 64];
    let inf = f32::INFINITY;
    let infinite = [
        ([44, 20], [inf, inf, inf]),
        ([20, 20], [inf, 0.5, 0.25]),
        ([70, 40], [0.25, inf, 0.5]),
        ([36, 50], [0.5, 0.25, inf]),
        ([90, 10], [inf, inf, inf]),
    ];
    let frame = per_pixel(size, |x, y| {
        let [r, g, b] = infinite
            .iter()
            .find(|(at, _)| *at == [x, y])
            .map_or([0.2, 0.1, 0.05], |(_, color)| *color);
        [r, g, b, 1.]
    });
    // Every surface 5 m away.
    let depth = vec![5.; (size[0] * size[1]) as usize];
    let mut fixture = Fixture::new(&device, &queue, size, &frame, &depth);
    let velocity = per_pixel(size, |x, _| if x < 40 { [9.6, 0.] } else { [0.; 2] });
    let blurred = fixture.blur(&device, &queue, &velocity);
    let non_finite: Vec<_> = blurred
        .iter()
        .enumerate()
        .filter(|(_, texel)| !texel.iter().all(|value| value.is_finite()))
        .map(|(index, texel)| (index as u32 % size[0], index as u32 / size[0], *texel))
        .collect();
    assert!(
        non_finite.is_empty(),
        "{} non-finite pixels, first {:?}",
        non_finite.len(),
        non_finite.first()
    );
}

/// A red band over rows 24 to 39, across the whole frame, over a green
/// backdrop.
const BAND: std::ops::Range<u32> = 24..40;

fn band_frame(size: [u32; 2]) -> Vec<[f32; 4]> {
    per_pixel(size, |_, y| {
        if BAND.contains(&y) {
            [1., 0., 0., 1.]
        } else {
            [0., 1., 0., 1.]
        }
    })
}

// Plausible defect: a tile whose blurs are about as long but cross is taken
// for one of even blur, whose cheap average ignores depth and samples along
// each pixel's own motion, so a foreground edge moving across its length's
// normal is not blurred over the backdrop moving another way behind it
// (Wicked compares the blurs' lengths only). The band, 5 m away, moves 20.5
// pixels down; the backdrop, 50 m away, 20 pixels across, uniform along its
// motion. Oracle: the band's swept coverage (McGuire et al. 2012): each
// column of the blurred frame is the column before blur averaged over a
// 20.5-pixel box, since the backdrop's own motion changes nothing and the
// band is in front; where the backdrop takes the cheap average it stays
// green. The tolerance is the first test's, the filter's 16 jittered
// samples.
#[test]
fn crossing_blurs_take_the_weighted_filter() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [96u32, 64];
    let depth = per_pixel(size, |_, y| if BAND.contains(&y) { 5. } else { 50. });
    let mut fixture = Fixture::new(&device, &queue, size, &band_frame(size), &depth);
    let length = 20.5;
    let velocity = per_pixel(size, |_, y| {
        if BAND.contains(&y) {
            [0., length]
        } else {
            [20., 0.]
        }
    });
    let blurred = fixture.blur(&device, &queue, &velocity);
    for y in 0..size[1] {
        let centre = y as f32 + 0.5;
        let (start, end) = (centre - length / 2., centre + length / 2.);
        let red = ((end.min(BAND.end as f32) - start.max(BAND.start as f32)).max(0.)) / length;
        for x in 0..size[0] {
            let after = blurred[(y * size[0] + x) as usize];
            assert!(
                (after[0] - red).abs() < 0.15 && (after[1] - (1. - red)).abs() < 0.15,
                "pixel ({x}, {y}) is {after:?} where the band covers {red}"
            );
        }
    }
}

// Plausible defect: the filter's soft depth comparison spans a fixed depth
// (Wicked's metre), so whether a surface counts as in front of another
// depends on the scene's scale: surfaces centimetres apart near the camera
// blend as one layer, while the same arrangement far off is hard-edged.
// Guertin et al. 2014 compare depths relative to the nearer one, so
// "comparing objects at 10 and 20 z-units will give similar results to
// objects at 1000 and 2000". Oracle: that invariance. The band moves 20
// pixels down in front of a still backdrop a quarter further away (where
// the relative comparison is between its ends), once at 0.5 m and once 64
// times further; the frames on screen are the same, so the blurred frames
// are too, to binary16's rounding.
#[test]
fn soft_depth_comparison_is_relative_to_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [96u32, 64];
    let velocity = per_pixel(size, |_, y| {
        if BAND.contains(&y) {
            [0., 20.]
        } else {
            [0.; 2]
        }
    });
    let frame = band_frame(size);
    let [near, far] = [1., 64.].map(|scale| {
        let depth = per_pixel(size, |_, y| {
            scale * if BAND.contains(&y) { 0.5 } else { 0.625 }
        });
        Fixture::new(&device, &queue, size, &frame, &depth).blur(&device, &queue, &velocity)
    });
    let blurred = near
        .iter()
        .zip(&frame)
        .filter(|(after, before)| (after[0] - before[0]).abs() > 0.1)
        .count();
    assert!(blurred > 100, "{blurred} pixels blurred");
    for (index, (a, b)) in near.iter().zip(&far).enumerate() {
        assert!(
            (0..3).all(|c| (a[c] - b[c]).abs() < 2e-3),
            "pixel ({}, {}) is {a:?} at 0.5 m and {b:?} at 32 m",
            index as u32 % size[0],
            index as u32 / size[0]
        );
    }
}

// Plausible defect: the filter reads each sample's colour at the texel
// holding its position, so as a blur lengthens its result steps by a whole
// sample's share (1/16) each time a sample crosses a texel's edge, and a
// steadily accelerating edge's blur flickers in steps. Oracle: continuity
// in the blur's length. An edge's box blur over a frame whose texels are
// linearly interpolated changes, for a blur longer by d, by at most d / 2:
// each of the filter's samples moves at most half the change, over a
// colour of slope at most 1 a pixel. The frame is white left of column 48
// and black from it; every pixel blurs across by 4 to 5 pixels, in steps of
// 1/64 of a pixel, one tile variant throughout (the cheap average).
#[test]
fn blur_changes_continuously_with_its_length() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [96u32, 64];
    let frame = per_pixel(size, |x, _| if x < 48 { [1.; 4] } else { [0., 0., 0., 1.] });
    let depth = vec![5.; (size[0] * size[1]) as usize];
    let mut fixture = Fixture::new(&device, &queue, size, &frame, &depth);
    let step = 1. / 64.;
    let row = 20;
    let mut last: Option<Vec<[f32; 4]>> = None;
    for k in 0..=64 {
        let length = 4. + k as f32 * step;
        let blurred = fixture.blur(&device, &queue, &vec![[length, 0.]; frame.len()]);
        if let Some(last) = &last {
            for x in 40..56 {
                let index = (row * size[0] + x) as usize;
                let change = (blurred[index][0] - last[index][0]).abs();
                assert!(
                    change <= step / 2. + 2e-3,
                    "column {x} changed by {change} as the blur grew to {length} px"
                );
            }
        }
        last = Some(blurred);
    }
}

// Plausible defects: the tiles' spread misses a velocity that crosses the
// longest, merges tiles without carrying their spread, or grows where every
// blur is one vector or its negation, which would send even blur to the
// weighted filter. Oracle: a brute-force reduction over each tile's 3x3
// neighbourhood of the fixture's velocities: the longest's length, and the
// largest distance of any velocity from the longest the tiles chose or its
// negation (a velocity and its negation blur alike in the mirrored
// average). The tiles may overstate the spread but never understate it,
// and where every velocity is one vector or its negation, as in the
// uniform and opposed columns, it is 0.
#[test]
fn tile_spread_bounds_every_velocity_in_the_neighbourhood() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    use crate::shading::motion_tiles::{MOTION_TILES, MotionTilesUniform, TILE_SIZE};
    let size = [256u32, 64];
    let mut seed = 0x2545_f491_u32;
    let mut random = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 * 60. - 30.
    };
    // Tile columns: 0-1 uniform, 2 a velocity and its negation (so the
    // neighbourhoods of tiles 0 and 1 hold one up to sign), 3 crossing, 4 slowly
    // turning, 5 random, 6 uniform, and 7 a short crossing velocity in each
    // row before the longest of all, so the spread must outlast a change of
    // the longest.
    let velocity: Vec<[f32; 2]> = per_pixel(size, |x, y| (x, y))
        .into_iter()
        .map(|(x, y)| match x / TILE_SIZE {
            0 | 1 => [12., 5.],
            2 if (x + y) % 2 == 0 => [12., 5.],
            2 => [-12., -5.],
            3 if (x + y) % 2 == 0 => [20., 0.],
            3 => [0., 20.],
            4 => {
                let angle = (x - 4 * TILE_SIZE) as f32 * 0.01;
                [20. * angle.cos(), 20. * angle.sin()]
            }
            5 => [random(), random()],
            6 => [12., 5.],
            _ if x % TILE_SIZE < 16 => [0., 10.],
            _ => [60., 0.],
        })
        .collect();
    let motion = test_support::hdr_texture(
        &device,
        &queue,
        size,
        &velocity
            .iter()
            .map(|[x, y]| [*x, *y, 0., 0.])
            .collect::<Vec<_>>(),
    );
    let mut tiles = crate::view::motion_tiles::MotionTiles::new(
        &device,
        crate::view::compile::SharedModule::composed("motion tiles fixture", &MOTION_TILES),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    let neighborhood = {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        tiles
            .encode(
                (&device, &crate::view::compile::Compiler::new(&device)),
                &queue,
                &mut pass,
                [&motion, &motion],
                MotionTilesUniform {
                    velocity_scale: [1.; 2],
                    render_scale: [1.; 2],
                },
            )
            .clone()
    };
    queue.submit([encoder.finish()]);
    let read = texels(&test_support::read(
        &device,
        &queue,
        neighborhood.texture(),
        8,
    ));
    let distance_up_to_sign = |a: [f32; 2], b: [f32; 2]| {
        let minus = (a[0] - b[0]).hypot(a[1] - b[1]);
        let plus = (a[0] + b[0]).hypot(a[1] + b[1]);
        minus.min(plus)
    };
    let tiles_size = size.map(|v| v.div_ceil(TILE_SIZE));
    for ty in 0..tiles_size[1] {
        for tx in 0..tiles_size[0] {
            let tile = read[(ty * tiles_size[0] + tx) as usize];
            let longest = [tile[0], tile[1]];
            let reach =
                |t: u32, n: u32| t.saturating_sub(1) * TILE_SIZE..((t + 2) * TILE_SIZE).min(n);
            let within: Vec<[f32; 2]> = reach(ty, size[1])
                .flat_map(|y| reach(tx, size[0]).map(move |x| (x, y)))
                .map(|(x, y)| velocity[(y * size[0] + x) as usize])
                .collect();
            let longest_length = within.iter().map(|v| v[0].hypot(v[1])).fold(0., f32::max);
            let spread = within
                .iter()
                .map(|&v| distance_up_to_sign(v, longest))
                .fold(0., f32::max);
            let label = format!("tile ({tx}, {ty}): {tile:?}");
            // Binary16 rounding of the stored values, relative.
            let tolerance = 2e-3 * longest_length.max(1.);
            assert!(
                (longest[0].hypot(longest[1]) - longest_length).abs() <= tolerance,
                "{label} is not the longest, {longest_length}"
            );
            assert!(
                tile[2] >= spread - tolerance,
                "{label} spread under {spread}"
            );
            if spread == 0. {
                assert!(tile[2] <= tolerance, "{label} spreads where it is even");
            }
        }
    }
}
