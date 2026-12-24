//! Read actual filtered texels through the directional sampler. Using
//! a distinct front colour exposes a swapped lane or reversed sign.
use super::{buffers::*, fixture::*, voxelize_tests::*};
use crate::{settings::RenderPreset, shading::dynamic_gi::*, test_support};
use glam::{DVec3, Vec3};

#[test]
fn six_front_to_back_stacks() {
    let Some(f) = fixture(unit()) else { return };
    f.fill(|face, _, p| {
        // Each stack has a low red cell and a high green one. Both are premultiplied.
        if p[face as usize / 2] % 2 == 0 {
            [0.25, 0., 0., 0.25]
        } else {
            [0., 0.5, 0., 0.5]
        }
    });
    let queries: Vec<_> = [-Vec3::X, Vec3::X, -Vec3::Y, Vec3::Y, -Vec3::Z, Vec3::Z]
        .map(|d| [[0.5, 0.5, 0.5, 1.], d.extend(0.).to_array(), [0.; 4]])
        .into();
    let result = f.sample(&queries);
    for (i, tap) in result.iter().enumerate() {
        let expected = if i % 2 == 0 {
            [0.125, 0.5, 0., 0.625]
        } else {
            [0.25, 0.375, 0., 0.625]
        };
        assert_eq!(*tap, expected, "face {i}");
    }
}
#[test]
fn bright_neighbours_never_reach_boundary_texels_at_any_mip() {
    // A checkerboard leaves a bright neighbour across every internal
    // face and cascade edge of every dark tile, including the 48-wide tier.
    for preset in [RenderPreset::Low, RenderPreset::High] {
        let grid = Grid::new(preset);
        let Some(f) = fixture(grid) else { return };
        f.fill(|face, c, _| {
            if (face + c).is_multiple_of(2) {
                [0.; 4]
            } else {
                [128., 64., 32., 1.]
            }
        });
        let mut queries = vec![];
        for level in 0..MIPS {
            let side = grid.n >> level;
            for (face, d) in [-Vec3::X, Vec3::X, -Vec3::Y, Vec3::Y, -Vec3::Z, Vec3::Z]
                .into_iter()
                .enumerate()
            {
                for c in 0..grid.count {
                    if !(face as u32 + c).is_multiple_of(2) {
                        continue;
                    }
                    for z in 0..side {
                        for t in 0..side {
                            let along = (t as f32 + 0.5) / side as f32;
                            let depth = (z as f32 + 0.5) / side as f32;
                            for edge in [0., 0.5 / side as f32, 1. - 0.5 / side as f32, 1.] {
                                for [x, y] in [[edge, along], [along, edge]] {
                                    queries.push([
                                        [x, y, depth, level as f32],
                                        d.extend(c as f32).to_array(),
                                        [0.; 4],
                                    ]);
                                }
                            }
                        }
                    }
                }
            }
        }
        queries.push([[0.5, 0.5, 0.5, 2.], [1., 0., 0., 0.], [0.; 4]]);
        let mut results = f.sample(&queries);
        assert_eq!(results.pop().unwrap(), [128., 64., 32., 1.]);
        for (sample, q) in results.into_iter().zip(queries) {
            assert_eq!(sample, [0.; 4], "{q:?}");
        }
    }
}
#[test]
fn entering_bricks_wrap_to_a_fresh_logical_atlas() {
    let grid = unit();
    let Some(f) = fixture(grid) else { return };
    let all: Vec<_> = (0..64)
        .map(|i| DirtyBrick {
            base: [8 * (i % 4), 8 * ((i / 4) % 4), 8 * (i / 16)],
            cascade: 0,
        })
        .collect();
    let initial = grid.placement(DVec3::splat(16.), DVec3::ZERO);
    let current = grid.placement(DVec3::splat(24.), DVec3::ZERO);
    let entering: Vec<_> = all
        .iter()
        .copied()
        .filter(|b| b.base.contains(&24))
        .collect();
    let tris = [1., 9., 17., 25., 33.].map(|x| {
        let mut t = red();
        for v in [&mut t.a, &mut t.b, &mut t.c] {
            *v = v.map(|a| a + x);
        }
        t.emission = [0.; 3];
        t
    });
    f.build(&initial, &all, &tris);
    f.build(&current, &entering, &tris);
    f.light(&current);
    let read = || test_support::read(f.device, f.queue, f.b.atlases[1].view.texture(), 8);
    let scrolled = read();
    let mut fresh = grid.placement(DVec3::splat(24.), DVec3::ZERO);
    fresh.uniform.cascades[0].wrap = [0; 3];
    f.build(&fresh, &all, &tris);
    f.light(&fresh);
    let reference = read();
    // Four lit cells in the shifted window. A black atlas cannot pass.
    assert_eq!(
        reference
            .chunks_exact(8)
            .filter(|pixel| test_support::half(pixel) > 0.)
            .count(),
        4
    );
    assert!(
        reference == scrolled,
        "logical publication differs from fresh build"
    );
}
