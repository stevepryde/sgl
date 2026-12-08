//! How soon a probe's texels are traced again at the render sizes whose
//! probes take the stage's least rays a frame: the stamps the trace leaves
//! in its rays target, frame by frame, against the texels each probe's
//! normal sets over its horizon (`basis`, f64).
use super::basis;
use super::tests::{fixture, settings};
use crate::renderer::test_frame::TestRenderer;
use crate::shading::gbuffer;
use crate::{Camera, test_support};
use glam::{DVec3, Mat4, Vec3};

/// The frames a probe with history may leave a texel untraced: half the
/// frames a pixel accumulates (#1042).
const WITHIN: usize = 16;
/// The frames observed after the first two, which start the history.
const FRAMES: usize = 20;

/// A probe as a frame left it: its normal, where it is valid and holds
/// history, and the texels it traced, a bit each.
#[derive(Clone, Copy)]
struct Seen {
    normal: Option<DVec3>,
    traced: u64,
}

/// The G-buffer's octahedral normal (gbuffer.wgsl's
/// gbuffer_octahedral_decode; Cigolle et al. 2014).
fn normal(x: f64, y: f64) -> DVec3 {
    let z = 1. - x.abs() - y.abs();
    let fold = (-z).clamp(0., 1.);
    let unfold = |value: f64| value + if value >= 0. { -fold } else { fold };
    DVec3::new(unfold(x), unfold(y), z).normalize()
}

/// The texels a probe of normal `normal` must trace (the first) and those
/// it may (the second): their centres above the sine 0.15 below its tangent
/// plane (common.wgsl's SCREEN_PROBE_HORIZON), a hundredth either side left
/// to f32.
fn over_horizon(normal: DVec3) -> [u64; 2] {
    let mut sets = [0; 2];
    for texel in 0..basis::TEXELS {
        let above = DVec3::from_array(basis::direction(basis::texel_centre(texel))).dot(normal);
        for (set, least) in sets.iter_mut().zip([-0.14, -0.16]) {
            *set |= u64::from(above > least) << texel;
        }
    }
    sets
}

/// Renders the fixture at `size`, the camera moving `pan` metres aside a
/// frame, and requires every probe that kept its history and its normal
/// through `WITHIN` frames to have traced each texel over its horizon in
/// them, and none below it. Returns the lattice's tile, the share of its
/// probes the requirement covered and the longest a texel waited, in
/// frames.
fn retraced(size: [u32; 2], pan: f32) -> Option<(u32, f64, usize)> {
    let (device, queue) = test_support::device()?;
    let settings = settings(false);
    let (mut scene, mut input) = fixture(&device, &queue);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let output = crate::view::targets::target(&device, "retrace frames", size, gbuffer::COLOR);
    let mut frames: Vec<Vec<Seen>> = Vec::new();
    let mut lattice = [0; 2];
    let mut tile = 0;
    for frame in 0..FRAMES + 2 {
        let eye = Vec3::new(frame as f32 * pan, 0.5, 3.5);
        input.camera = Camera {
            view: Mat4::from_translation(-eye),
            projection: crate::perspective(1., size[0] as f32 / size[1] as f32, 0.1),
            eye,
        };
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
        if frame < 2 {
            continue;
        }
        let probes = renderer.test_screen_probes();
        lattice = probes.test_tiles();
        tile = probes.test_tile();
        let serial = probes.test_serial();
        let normals = probes.test_target(&device, &queue, "normals");
        let rays = probes.test_target(&device, &queue, "rays");
        let words: &[u32] = bytemuck::cast_slice(&rays);
        let width = lattice[0] as usize * basis::SIDE;
        let mut seen: Vec<Seen> = normals
            .chunks_exact(8)
            .map(|texel| {
                let [x, y, fresh, valid] =
                    std::array::from_fn(|at| f64::from(test_support::half(&texel[at * 2..])));
                Seen {
                    normal: (valid > 0. && fresh <= 0.).then(|| normal(x, y)),
                    traced: 0,
                }
            })
            .collect();
        for (at, ray) in words.chunks_exact(4).enumerate() {
            if ray[2] == serial {
                let [x, y] = [at % width, at / width];
                let probe = y / basis::SIDE * lattice[0] as usize + x / basis::SIDE;
                seen[probe].traced |= 1 << (y % basis::SIDE * basis::SIDE + x % basis::SIDE);
            }
        }
        frames.push(seen);
    }
    let probes = (lattice[0] * lattice[1]) as usize;
    let mut covered = 0;
    let mut longest = 0;
    for probe in 0..probes {
        let mut whole = false;
        for window in frames.windows(WITHIN) {
            let Some(first) = window[0][probe].normal else {
                continue;
            };
            let steady = window.iter().all(|frame| {
                frame[probe]
                    .normal
                    .is_some_and(|normal| normal.dot(first) > 0.999_999)
            });
            if !steady {
                continue;
            }
            whole = true;
            let [must, may] = over_horizon(first);
            let traced = window
                .iter()
                .fold(0, |traced, frame| traced | frame[probe].traced);
            assert_eq!(
                must & !traced,
                0,
                "{size:?}: the probe of tile {:?} left texels untraced for {WITHIN} frames",
                [probe % lattice[0] as usize, probe / lattice[0] as usize]
            );
            assert_eq!(
                traced & !may,
                0,
                "{size:?}: a probe traced below its horizon"
            );
            // The longest any of its texels waited between two rays.
            for texel in (0..basis::TEXELS).filter(|texel| must >> texel & 1 == 1) {
                let mut last = None;
                for (at, frame) in window.iter().enumerate() {
                    if frame[probe].traced >> texel & 1 == 1 {
                        if let Some(last) = last {
                            longest = longest.max(at - last);
                        }
                        last = Some(at);
                    }
                }
            }
        }
        covered += usize::from(whole);
    }
    Some((tile, covered as f64 / probes as f64, longest))
}

/// `retraced` at `size`, whose tile is `tile` pixels (#1042's table), still
/// and in a pan: most of the lattice's probes kept their history and
/// normal, so the requirement covered them.
fn retraced_at(size: [u32; 2], tile: u32) {
    for (what, pan) in [("still", 0.), ("in a pan", 0.02)] {
        let Some((side, covered, longest)) = retraced(size, pan) else {
            return;
        };
        eprintln!(
            "{size:?}, {what}: a tile of {side} pixels; {:.1}% of the probes kept their history \
             and normal for {WITHIN} frames, and none of their texels waited more than \
             {longest} frames",
            covered * 100.
        );
        assert_eq!(side, tile);
        assert!(covered > 0.8, "{size:?}, {what}: {covered} of the probes");
    }
}

// Plausible defects: at a render size whose probes take three rays a frame,
// the lanes of a frame land on one texel or the order's start does not
// pass every texel (#1042: a texel then kept one ray's radiance for as long
// as the order took to return, a blob a tile across), the tile's side
// leaves a probe fewer than three rays, or a probe's fresh neighbours take
// its rays in a moving view. The oracle is the stamps the trace leaves:
// every probe that kept its history and normal for sixteen frames traced
// each texel over its horizon in them, at the two sizes the issue reports,
// still and under a pan of a few pixels a frame.
#[test]
fn every_texel_is_traced_again_within_sixteen_frames_at_2560_by_1600() {
    retraced_at([2560, 1600], 20);
}

#[test]
fn every_texel_is_traced_again_within_sixteen_frames_at_3840_by_2160() {
    retraced_at([3840, 2160], 29);
}
