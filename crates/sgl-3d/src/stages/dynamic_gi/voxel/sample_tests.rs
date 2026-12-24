use super::{buffers::*, fixture::*, voxelize_tests::*};
use crate::{settings::RenderPreset, shading::dynamic_gi::*};
use glam::{DVec3, Vec3};

fn receiver(p: Vec3, n: Vec3, v: Vec3) -> Query {
    [
        p.extend(-1.).to_array(),
        n.extend(0.).to_array(),
        v.extend(0.).to_array(),
    ]
}
#[test]
fn default_webgpu_limits_run_every_voxel_pass() {
    let grid = unit();
    let Some(f) = fixture(grid) else { return };
    let placement = grid.placement(DVec3::splat(16.), DVec3::ZERO);
    f.build(
        &placement,
        &[DirtyBrick {
            base: [0; 3],
            cascade: 0,
        }],
        &[red()],
    );
    f.light(&placement);
    let taps = f.sample_at(
        1,
        &[
            [[0., 0., 0., 0.], [-1., 0., 0., 0.], [0.; 4]],
            [[0., 0., 0., 2.], [-1., 0., 0., 0.], [0.; 4]],
            receiver(Vec3::splat(16.), Vec3::Y, Vec3::Y),
        ],
    );
    // Emission four plus one Lambertian unit over 9/32 coverage.
    assert!((taps[0][0] - 5. * 72. / 255.).abs() < 0.002, "{taps:?}");
    assert!((taps[1][0] - taps[0][0] / 16.).abs() < 0.001);
    assert_eq!(taps[2], [0., 0., 0., 1.]);
}
#[test]
fn signed_sheets_preserve_coverage_and_share_corner_radiance() {
    let Some(f) = fixture(unit()) else { return };
    let diagonal = Vec3::new(1., -1., 1.).normalize();
    let query = |d: Vec3| [[0.5, 0.5, 0.5, 0.], d.extend(0.).to_array(), [0.; 4]];
    f.fill(|face, _, _| if face == 2 { [4., 0., 0., 1.] } else { [0.; 4] });
    let taps = f.sample(&[query(diagonal), query(-diagonal), query(Vec3::X)]);
    assert_eq!(taps, [[4., 0., 0., 1.], [0.; 4], [0.; 4]]);
    f.fill(|face, _, _| match face {
        2 => [4., 0., 0., 1.],
        1 => [0., 0., 2., 1.],
        _ => [0.; 4],
    });
    assert_eq!(f.sample(&[query(diagonal)])[0], [2., 0., 1., 1.]);
    f.fill(|_, _, _| [0.25; 4]);
    assert_eq!(f.sample(&[query(diagonal)])[0], [0.25; 4]);
}

#[test]
fn white_furnace_preserves_unit_radiance() {
    for tier in [RenderPreset::Low, RenderPreset::Medium, RenderPreset::High] {
        let Some(f) = fixture(Grid::new(tier)) else {
            return;
        };
        f.fill(|_, _, _| [1.; 4]);
        let queries = [
            Vec3::Y,
            Vec3::X,
            Vec3::NEG_Z,
            Vec3::ONE.normalize(),
            Vec3::new(-1., 2., 3.).normalize(),
        ]
        .map(|n| receiver(Vec3::ZERO, n, n));
        for tap in f.sample(&queries) {
            assert!(
                tap[..3].iter().all(|&x| (0.99999..=1.).contains(&x)),
                "{tier:?} {tap:?}"
            );
            assert_eq!(tap[3], 0.);
        }
        // Premultiplied unit radiance with partial opacity. A single
        // base-level tap cannot absorb more than 1/4 of the unit sky.
        f.fill(|_, _, _| [0.25; 4]);
        for light in f.sample(&queries.map(|mut q| {
            q[0][3] = -3.;
            q
        })) {
            let escape = 1. - light[3];
            assert!(escape > 0. && escape < 0.75, "{tier:?} {light:?}");
            for channel in &light[..3] {
                assert!((channel + escape - 1.).abs() < 1e-5, "{tier:?} {light:?}");
            }
        }
    }
}

// A thin opaque wall emits only toward -X. Even an axial cone whose
// footprint overlaps both sides may never borrow the opposite face.
#[test]
fn red_wall_lights_only_the_facing_floor() {
    let Some(f) = fixture(unit()) else { return };
    f.fill(|face, _, [x, _, _]| match (x, face) {
        (16, 1) => [4., 0., 0., 1.],
        (16, 0) => [0., 0., 0., 1.],
        _ => [0.; 4],
    });
    let taps = f.sample(&[-2., 3.].map(|x| receiver(Vec3::X * x, Vec3::Y, Vec3::Y)));
    assert!(taps[0][0] > 0. && taps[0][1..3] == [0., 0.], "{taps:?}");
    assert_eq!(taps[1][..3], [0.; 3]);
}

#[test]
fn only_opacity_in_the_dominant_sky_direction_blocks_the_sky() {
    let Some(f) = fixture(unit()) else { return };
    let up = receiver(Vec3::ZERO, Vec3::Y, Vec3::Y);
    let grazing = receiver(Vec3::ZERO, Vec3::Y, Vec3::new(-1., 0.0001, 0.).normalize());
    // The lower hemisphere is completely opaque, right up to the tangent plane.
    f.fill(|_, _, [_, y, _]| if y < 16 { [0., 0., 0., 1.] } else { [0.; 4] });
    let open = f.sample(&[up, grazing]);
    assert_eq!([open[0][3], open[1][3]], [1.; 2], "{open:?}");
    for light in [0., 128.] {
        f.fill(|_, _, p| {
            if p.iter().all(|v| (13..19).contains(v)) {
                [0.; 4]
            } else {
                [light, 0., 0., 1.]
            }
        });
        let closed = f.sample(&[up, grazing]);
        assert_eq!([closed[0][3], closed[1][3]], [0.; 2], "{closed:?}");
    }
    f.fill(|_, _, [x, _, _]| if x >= 19 { [0., 0., 0., 1.] } else { [0.; 4] });
    let half = f.sample(&[up, grazing]);
    assert_eq!([half[0][3], half[1][3]], [1., 0.], "{half:?}");
}

#[test]
fn camera_snap_and_cascade_fade_are_continuous_in_both_directions() {
    let grid = Grid {
        cell: 1.,
        ..Grid::new(RenderPreset::Low)
    };
    let Some(f) = fixture(grid) else { return };
    // A field periodic over exactly one brick stays in logical order as
    // the window moves. Its value varies across cells and across cascades.
    f.fill(|_, c, [x, _, _]| {
        [
            if c == 0 {
                0.5 + (x % 8) as f32 / 16.
            } else {
                0.125
            },
            0.,
            0.,
            1.,
        ]
    });
    let origin = DVec3::new(1_099_511_627_776., -1_099_511_627_776., 0.);
    let p = Vec3::new(13., 0., 0.);
    let query = [p.extend(-2.).to_array(), [-1., 0., 0., 1.], [0.; 4]];
    let sample = |x: f64| {
        f.place(origin + DVec3::X * x, origin);
        f.sample(&[query, receiver(p, Vec3::Y, Vec3::Y)])
    };
    // Isolate the discontinuity from the nonzero slope of the fade.
    // At the tie either neighbouring brick origin must give the same
    // answer at exactly the same eye, including the full cone gather.
    let mut left = grid.placement(origin + DVec3::X * 3.999, origin);
    let right = grid.placement(origin + DVec3::X * 4., origin);
    left.uniform.eye = right.uniform.eye;
    f.queue
        .write_buffer(&f.b.uniform, 0, bytemuck::bytes_of(&left.uniform));
    let before = f.sample(&[query, receiver(p, Vec3::Y, Vec3::Y)]);
    let after = sample(4.);
    for i in 0..2 {
        assert!(
            (before[i][0] - after[i][0]).abs() < 1e-5,
            "{before:?} {after:?}"
        );
    }
    let mut path = vec![];
    for i in 0..=32 {
        path.push(sample(3. + f64::from(i) / 16.));
    }
    assert_eq!(path[0][0][0], 0.125);
    assert!(path[32][0][0] > 0.7);
    for (i, pair) in path.windows(2).enumerate().rev() {
        assert_eq!(sample(3. + i as f64 / 16.), pair[0]);
        for j in 0..2 {
            assert!((pair[0][j][0] - pair[1][j][0]).abs() < 0.06, "{pair:?}");
        }
    }
}

#[test]
fn forward_support_never_reaches_back_across_a_fade_region_wall() {
    let Some(f) = fixture(unit()) else { return };
    f.fill(|face, _, [x, _, _]| match (x, face) {
        (23, 1) => [4., 0., 0., 1.],
        (23, 0) => [0., 0., 0., 1.],
        _ => [0.; 4],
    });
    let p = Vec3::X * 8.125;
    let taps = f.sample(&[
        receiver(p, Vec3::Y, Vec3::Y),
        receiver(p, Vec3::X, Vec3::X),
        receiver(Vec3::X * 5., Vec3::X, Vec3::X),
    ]);
    assert_eq!(taps[0][..3], [0.; 3]);
    assert_eq!(taps[1][..3], [0.; 3]);
    assert!(taps[2][0] > 0.);
}

#[test]
fn low_sky_cannot_escape_a_one_cell_shell_at_any_offset() {
    let Some(f) = fixture(Grid {
        cell: 1.,
        ..Grid::new(RenderPreset::Low)
    }) else {
        return;
    };
    let queries: Vec<_> = [0., 0.25, 0.5, 0.75]
        .into_iter()
        .flat_map(|y| {
            [0., 0.5, 1.].map(|roughness| {
                let mut q = receiver(Vec3::Y * y, Vec3::Y, Vec3::Y);
                q[2][3] = roughness;
                q
            })
        })
        .collect();
    // Last shell is the last cell of the outermost Low cascade.
    for (cascade, radius) in [(0, 3), (0, 10), (1, 12), (2, 15)] {
        f.fill(|_, c, p| {
            let r = p.map(|x| x.abs_diff(16)).into_iter().max().unwrap();
            if c == cascade && r == radius {
                [0., 0., 0., 1.]
            } else {
                [0.; 4]
            }
        });
        for tap in f.sample(&queries) {
            assert_eq!(tap[3], 0., "cascade {cascade}, radius {radius}: {tap:?}");
        }
    }
}

#[test]
fn grazing_sky_at_all_roughnesses_clears_an_opaque_floor() {
    let Some(f) = fixture(Grid {
        cell: 1.,
        ..Grid::new(RenderPreset::Low)
    }) else {
        return;
    };
    // Occupy y <= 16 across all cascades to simulate a double-sided floor at y=0.25
    // that occupies [0, 1) in cascade 0 and [0, 2) in cascade 1.
    f.fill(|_, _, [_, y, _]| if y <= 16 { [0., 0., 0., 1.] } else { [0.; 4] });
    let grazing = Vec3::new(1., 0.0001, 0.).normalize();
    for y in [0., 0.25, 0.5, 0.75] {
        let queries = [0., 0.5, 1.].map(|alpha| {
            [
                (Vec3::Y * y).extend(-4.).to_array(),
                Vec3::Y.extend(0.).to_array(),
                grazing.extend(alpha).to_array(),
            ]
        });
        for tap in f.sample(&queries) {
            assert_eq!(tap[3], 1., "{tap:?}");
        }
    }
}

#[test]
fn high_macro_skips_match_every_mip_zero_crossing_bit_for_bit() {
    let Some(f) = fixture(Grid::new(RenderPreset::High)) else {
        return;
    };
    // Sparse partially transmitting faces in all four cascades. Nonzero
    // products distinguish missed cells even behind the first blocker.
    f.fill(|face, c, [x, y, z]| {
        let occupied = (x * 7 + y * 17 + z * 31 + face * 13 + c * 19) % 257 == 0;
        [0., 0., 0., if occupied { 0.375 } else { 0. }]
    });
    let mut rays = Vec::new();
    for i in -8..=8 {
        for j in -8..=8 {
            for d in [
                Vec3::new(i as f32, 8., j as f32),
                Vec3::new(-8., i as f32, j as f32),
            ] {
                let mut ray = receiver(Vec3::new(0.125, 0., -0.25), Vec3::Y, d.normalize());
                ray[0][3] = -4.;
                rays.push(ray);
            }
        }
    }
    let skipped = f.sample(&rays);
    // Mark every block occupied without changing a single mip-0 texel.
    let size = f.grid.extent(MIPS);
    let mut dst = f.b.atlases[0].view.texture().as_image_copy();
    dst.mip_level = MIPS;
    let opaque = vec![
        [crate::test_support::to_half(255.); 4];
        (size.width * size.height * size.depth_or_array_layers) as usize
    ];
    f.queue.write_texture(
        dst,
        bytemuck::cast_slice(&opaque),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 8),
            rows_per_image: Some(size.height),
        },
        size,
    );
    let walked = f.sample(&rays);
    assert!(walked.iter().any(|v| v[3] < 1.) && walked.iter().any(|v| v[3] == 1.));
    for (i, (a, b)) in skipped.iter().zip(walked).enumerate() {
        assert_eq!(a[3].to_bits(), b[3].to_bits(), "ray {:?}", rays[i]);
    }
}

#[test]
fn opaque_sheet_between_receiver_and_emitter_stops_diffuse_cones() {
    let grid = Grid::new(RenderPreset::High);
    let Some(f) = fixture(grid) else { return };
    let up = receiver(Vec3::ZERO, Vec3::Y, Vec3::Y);
    for blocked in [false, true] {
        // The receiver is at the origin. The black and luminous sheets
        // face down at 3.5 and 6.5 fine-cell widths respectively.
        f.fill(|face, c, [_, y, _]| {
            let row = (y as i32 - grid.n as i32 / 2) << c;
            let contains = |height: i32| row <= height && height < row + (1 << c);
            if face != 3 {
                [0.; 4]
            } else if blocked && contains(3) {
                [0., 0., 0., 1.]
            } else if contains(6) {
                [1.; 4]
            } else {
                [0.; 4]
            }
        });
        let light = f.sample(&[up])[0];
        if blocked {
            assert_eq!(light, [0.; 4]);
        } else {
            assert!(light[0] > 0.);
        }
    }
}
