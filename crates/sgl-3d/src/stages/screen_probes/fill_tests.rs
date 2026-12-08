//! What a screen probe holds for the texels it has no ray for: the light a
//! surface there takes at `DynamicGiQuality::High`, observed through the
//! production shading (`surface_irradiance`) at each probe's own position
//! and normal.
use super::tests::{SIZE, fixture, render, settings};
use crate::renderer::test_frame::TestRenderer;
use crate::stages::dynamic_gi::tests::{Receiver, irradiance_seen, surface_irradiance_seen};
use crate::{DynamicGiVolume, test_support};
use glam::{DVec3, Vec3};

/// The G-buffer's octahedral normal (gbuffer.wgsl's
/// gbuffer_octahedral_decode; Cigolle et al. 2014).
fn normal(x: f64, y: f64) -> DVec3 {
    let z = 1. - x.abs() - y.abs();
    let fold = (-z).clamp(0., 1.);
    let unfold = |value: f64| value + if value >= 0. { -fold } else { fold };
    DVec3::new(unfold(x), unfold(y), z).normalize()
}

/// The irradiance maps' texels a side of a probe (common.wgsl's
/// SCREEN_PROBE_MAP_SIDE).
const MAP_SIDE: usize = 3;

// Plausible defects: a probe without rays holds nothing, or black, or the
// mean of no texels (the first frames after a cut then start dark and
// brighten, #1042), the volume's light is taken without its share, without
// the frame's ambient in the share the volume leaves, or at another point
// than the probe's, or the projection's fill gives the map's eight outer
// texels a slope no ray measured. The oracle is the shading the probes
// replace: with a budget of no rays, through a cut and the frames after
// it, every texel of every probe's irradiance map holds what a static
// surface at the probe takes at High (`surface_irradiance`, observed), in
// light and in sky visibility, within one step of a half float; the
// fixture's probes stand both where the volume gives all of that light and
// where it leaves a share to the environment.
#[test]
fn a_probe_without_rays_holds_the_volumes_light() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let settings = settings(false);
    let (mut scene, mut input) = fixture(&device, &queue);
    // A volume that holds the floor and the wall's middle, and leaves the
    // wall's sides outside it.
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., -3., -7.),
                spacing: Vec3::splat(2.),
                probes: [5, 5, 6],
            }],
        )
        .unwrap();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    // The volume takes the room's light.
    for _ in 0..24 {
        render(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    renderer.test_screen_probes().test_set_budget(0);
    let mut worst = 0;
    let mut range = [f32::MAX, 0f32];
    let mut shares = [0usize; 2];
    for frame in 0..4 {
        input.camera_cut = frame == 0;
        render(gpu, &mut renderer, &mut scene, &input, &settings);
        let probes = renderer.test_screen_probes();
        let tiles = probes.test_tiles();
        let rays = probes.test_target(&device, &queue, "rays");
        let serial = probes.test_serial();
        let traced = bytemuck::cast_slice::<u8, u32>(&rays)
            .chunks_exact(4)
            .filter(|ray| ray[2] == serial)
            .count();
        assert_eq!(traced, 0, "frame {frame}: rays under a budget of none");
        let positions = probes.test_target(&device, &queue, "positions");
        let normals = probes.test_target(&device, &queue, "normals");
        let maps = probes.test_target(&device, &queue, "irradiance maps");
        let positions: &[[f32; 4]] = bytemuck::cast_slice(&positions);
        let mut placed = Vec::new();
        let mut queries = Vec::new();
        for (tile, header) in normals.chunks_exact(8).enumerate() {
            let [x, y, _, valid] =
                std::array::from_fn(|at| f64::from(test_support::half(&header[at * 2..])));
            if valid <= 0. {
                continue;
            }
            let position = Vec3::from_slice(&positions[tile][..3]);
            placed.push(tile);
            queries.push((
                position,
                normal(x, y).as_vec3(),
                input.camera.eye - position,
            ));
        }
        assert!(
            placed.len() > 1000,
            "frame {frame}: {} probes",
            placed.len()
        );
        let expected = surface_irradiance_seen(&device, &queue, &renderer, &queries);
        for share in irradiance_seen(&device, &queue, &renderer, &queries, Receiver::Static) {
            shares[usize::from(share[3] >= 1.)] += 1;
        }
        let width = tiles[0] as usize * MAP_SIDE;
        for (&tile, expected) in placed.iter().zip(&expected) {
            range = [range[0].min(expected[1]), range[1].max(expected[1])];
            let corner = [
                tile % tiles[0] as usize * MAP_SIDE,
                tile / tiles[0] as usize * MAP_SIDE,
            ];
            for texel in 0..MAP_SIDE * MAP_SIDE {
                let at = (corner[1] + texel / MAP_SIDE) * width + corner[0] + texel % MAP_SIDE;
                for channel in 0..4 {
                    let held = u16::from_le_bytes([
                        maps[at * 8 + channel * 2],
                        maps[at * 8 + channel * 2 + 1],
                    ]);
                    let steps = held.abs_diff(test_support::to_half(expected[channel]));
                    assert!(
                        steps <= 1,
                        "frame {frame}: the probe of tile {tile} holds {} in channel {channel} \
                         of its map's texel {texel}, not {}",
                        test_support::half(&held.to_le_bytes()),
                        expected[channel]
                    );
                    worst = worst.max(steps);
                }
            }
        }
    }
    eprintln!(
        "without rays: every probe's map is the shading's light within {worst} steps of a half \
         float; that light ranges over {range:?}, and the volume gives all of it at {} probes \
         and a share of it at {}",
        shares[1], shares[0]
    );
    assert!(range[1] > 1.5 * range[0] && range[1] > 0.05, "{range:?}");
    assert!(shares.iter().all(|&probes| probes > 200), "{shares:?}");
}
