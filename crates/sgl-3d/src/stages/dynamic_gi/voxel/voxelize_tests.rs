//! The host clips in f64, independent of the GPU's plane and edge
//! rejection, tile bounds, winding and fixed-point accumulation.
use super::{buffers::*, fixture::*};
use crate::{settings::RenderPreset, shading::dynamic_gi::*, test_support};
use glam::DVec3;

fn triangle(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Triangle {
    Triangle {
        a,
        b,
        c,
        double_sided: false,
        casts_directional_shadow: true,
        albedo: 255,
        emission: [4., 0., 0.],
    }
}
pub(super) fn red() -> Triangle {
    triangle(
        [0.5, 0.125, 0.125],
        [0.5, 0.875, 0.125],
        [0.5, 0.125, 0.875],
    )
}
fn blue() -> Triangle {
    Triangle {
        albedo: 255 << 16,
        emission: [0., 0., 10.],
        ..red()
    }
}
fn brick(f: &Fixture, tris: &[Triangle]) -> Vec<VoxelSurface> {
    // Unit cells with logical and physical zero coincident at the world origin.
    let placement = f.grid.placement(DVec3::splat(16.), DVec3::ZERO);
    f.build(
        &placement,
        &[DirtyBrick {
            base: [0; 3],
            cascade: 0,
        }],
        tris,
    );
    let words = test_support::read_words(f.device, f.queue, &f.b.surfaces);
    bytemuck::cast_slice(&words).to_vec()
}
pub(super) fn unit() -> Grid {
    Grid {
        cell: 1.,
        count: 1,
        ..Grid::new(RenderPreset::Low)
    }
}

fn clip(t: Triangle, cell: DVec3) -> Vec<DVec3> {
    let mut polygon: Vec<_> = [t.a, t.b, t.c]
        .map(|p| DVec3::from(glam::Vec3::from(p)) - cell)
        .into();
    for axis in 0..3 {
        for bound in [0., 1.] {
            // Earlier clipping planes can leave a mathematical edge contact
            // a few f64 ulps outside the next plane. Snap those vertices.
            for vertex in &mut polygon {
                if (vertex[axis] - bound).abs() < 1e-13 {
                    vertex[axis] = bound;
                }
            }
            let inside = |p: DVec3| {
                if bound == 0. {
                    p[axis] >= 0.
                } else {
                    p[axis] <= 1.
                }
            };
            let vertices = std::mem::take(&mut polygon);
            for (&a, &b) in vertices.iter().zip(vertices.iter().cycle().skip(1)) {
                if inside(a) {
                    polygon.push(a);
                }
                if inside(a) != inside(b) {
                    polygon.push(a.lerp(b, (bound - a[axis]) / (b[axis] - a[axis])));
                }
            }
        }
    }
    polygon
}

#[test]
fn closed_triangle_box_contacts_match_double_precision_clipping() {
    let Some(f) = fixture(unit()) else { return };
    for t in [
        red(),
        triangle([7., 7., -3.], [1., 1., 1.], [6., 3., -2.]),
        triangle(
            [10106. / 1024., -10134. / 1024., -8485. / 1024.],
            [1., 1., 1.],
            [5561. / 1024., -4549. / 1024., -3730. / 1024.],
        ),
        triangle([-12., -5., 1.25], [27., 0., 6.75], [1., 35., 2.5]),
        triangle([1., 1., 1.], [1., 5., 1.], [1., 2., 6.]),
        triangle([0.25, 3., 2.], [7.75, 3.001, 2.], [7.75, 3., 2.001]),
        triangle([1., 1., 1.], [2., 2., 2.], [5., 4., 3.]),
        triangle([5.25, 4., 1.], [2., 4., 1.], [1., 4., 4.]),
    ] {
        let cells = brick(&f, &[t]);
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    let p = DVec3::new(x as f64, y as f64, z as f64);
                    let hit = cells[x + 32 * (y + 32 * z)]
                        .albedo_opacity
                        .iter()
                        .any(|a| a >> 24 != 0);
                    assert_eq!(
                        hit,
                        !clip(t, p).is_empty(),
                        "{p:?} for {:?}",
                        [t.a, t.b, t.c]
                    );
                }
            }
        }
    }
}
fn hdr(bits: u32) -> [f32; 3] {
    [0, 9, 18].map(|shift| ((bits >> shift) & 511u32) as f32 * 2f32.powi((bits >> 27) as i32 - 24))
}
#[test]
fn unequal_projected_areas_mix_independently_of_section_and_triangle_order() {
    let Some(f) = fixture(unit()) else { return };
    // Right triangles have area 9/32 and 3/32. Total coverage 3/8.
    let small = Triangle {
        b: [0.5, 0.375, 0.125],
        ..blue()
    };
    let a = brick(&f, &[red(), small]);
    let b = brick(&f, &[small, red()]);
    assert_eq!(a, b);
    let rgba = a[0].albedo_opacity[0].to_le_bytes();
    assert_eq!(rgba, [191, 0, 64, 96]);
    assert_eq!(hdr(a[0].emission[0]), [3., 0., 2.5]);
    // 384 HDR contributions cross both the section boundary and the
    // 32-bit emission-sum limit many times. The mean remains finite.
    let mut many = vec![
        Triangle {
            emission: [32768., 0., 0.],
            ..red()
        };
        256
    ];
    many.extend(
        [Triangle {
            emission: [0., 0., 12288.],
            ..blue()
        }; 128],
    );
    let a = brick(&f, &many);
    many.reverse();
    many.rotate_left(71);
    let b = brick(&f, &many);
    assert_eq!(a, b);
    let light = hdr(a[0].emission[0]);
    assert!(
        (light[0] - 65536. / 3.).abs() < 64. && light[2] == 4096.,
        "{light:?}"
    );
}
#[test]
fn opposite_sides_of_one_cell_keep_pure_colours() {
    let Some(f) = fixture(unit()) else { return };
    let b = blue();
    let cell = brick(
        &f,
        &[
            red(),
            Triangle {
                b: b.c,
                c: b.b,
                ..b
            },
        ],
    )[0];
    assert_eq!(
        cell.albedo_opacity.map(|v| v & 0xffffff),
        [255, 255 << 16, 0, 0, 0, 0]
    );
    assert_eq!(hdr(cell.emission[0]), [4., 0., 0.]);
    assert_eq!(hdr(cell.emission[1]), [0., 0., 10.]);
    let both = brick(
        &f,
        &[Triangle {
            double_sided: true,
            ..b
        }],
    )[0];
    assert_eq!(both.albedo_opacity[0] & 0xffffff, 255 << 16);
    assert_eq!(both.albedo_opacity[1], both.albedo_opacity[0]);
}
#[test]
fn removal_rebuilds_the_remaining_neighbour_then_clears_an_empty_brick() {
    let Some(f) = fixture(unit()) else { return };
    let original = brick(&f, &[blue()]);
    let mixed = brick(&f, &[red(), blue()]);
    assert_ne!(mixed[0], original[0]);
    assert_eq!(brick(&f, &[blue()]), original);
    let empty = brick(&f, &[]);
    assert!(
        empty
            .iter()
            .all(|v| v.albedo_opacity == [0; 6] && v.emission == [0; 6] && v.caster == [0; 2])
    );
}
#[test]
fn excluding_a_directional_caster_preserves_local_occlusion() {
    let Some(f) = fixture(unit()) else { return };
    let a = brick(&f, &[red()])[0];
    let b = brick(
        &f,
        &[Triangle {
            casts_directional_shadow: false,
            ..red()
        }],
    )[0];
    assert_eq!(a.caster, [72 | (72 << 8), 1 << 16]);
    assert_eq!(b.caster, [0, 1 << 16]);
    assert_eq!(a.albedo_opacity, b.albedo_opacity);
    assert_eq!(b.albedo_opacity[0] >> 24, 72);
}

#[test]
fn transformed_instance_spans_multiple_brick_batches() {
    use crate::shading::uniforms::OBJECT_MIRRORED;
    use glam::{Mat4, Vec3};
    let Some(f) = fixture(unit()) else { return };
    let placement = f.grid.placement(DVec3::splat(16.), DVec3::ZERO);
    let dirty: Vec<_> = (0..20)
        .map(|i| DirtyBrick {
            base: [(i % 4) * 8, (i / 4 % 4) * 8, (i / 16) * 8],
            cascade: 0,
        })
        .collect();
    let mut instance = Instance::default();
    instance.object.model = (Mat4::from_translation(Vec3::new(32., 1., 1.))
        * Mat4::from_scale(Vec3::new(-2., 1., 2.)))
    .to_cols_array_2d();
    instance.object.flags |= OBJECT_MIRRORED;
    let local = triangle([0.5, 0., 0.], [15.5, 0., 0.], [0.5, 6., 7.]);
    let world = triangle([31., 1., 1.], [1., 1., 1.], [31., 7., 15.]);
    f.build_instance(&placement, &dirty, &[local], instance);
    let words = test_support::read_words(f.device, f.queue, &f.b.surfaces);
    let cells: &[VoxelSurface] = bytemuck::cast_slice(&words);
    for z in 0..16 {
        for y in 0..8 {
            for x in 0..32 {
                let p = DVec3::new(x as f64, y as f64, z as f64);
                let cell = cells[x + 32 * (y + 32 * z)];
                let hit = !clip(world, p).is_empty();
                assert_eq!(cell.albedo_opacity[3] != 0, hit, "{p:?}");
                assert_eq!(cell.albedo_opacity[4] != 0, hit, "{p:?}");
                assert_eq!(cell.albedo_opacity[2] | cell.albedo_opacity[5], 0);
            }
        }
    }
}

#[test]
fn deformed_masked_instance_samples_voxel_mips_and_overrides() {
    use crate::{
        asset::{Image, Rgba8MipChain},
        shading::uniforms::{OBJECT_GI_STRUCTURAL, OBJECT_HAS_OVERRIDE, OBJECT_NO_GI_EMISSION},
    };
    let Some(f) = fixture(unit()) else { return };
    let placement = f.grid.placement(DVec3::splat(16.), DVec3::ZERO);
    // The only mip averages two opaque red and two transparent black
    // texels. No level-zero lookup can produce the half-red result.
    let image = Image::Rgba8Mips(
        Rgba8MipChain::new(image::RgbaImage::from_fn(2, 2, |x, _| {
            image::Rgba(if x == 0 { [255, 0, 0, 255] } else { [0; 4] })
        }))
        .unwrap(),
    );
    let t = red();
    let rest = triangle([12., 0., 0.], [12., 1., 0.], [12., 0., 1.]);
    let build = |flags, cutoff| {
        let mut instance = Instance {
            deformed: &[t.a, t.b, t.c],
            mask: Some((&image, cutoff)),
            ..Instance::default()
        };
        instance.object.flags = flags | OBJECT_HAS_OVERRIDE;
        instance.object.override_tint = [0.5, 1., 1., 0.5];
        instance.object.override_emission = [0., 1., 0.];
        f.build_instance(
            &placement,
            &[DirtyBrick {
                base: [0; 3],
                cascade: 0,
            }],
            &[rest],
            instance,
        );
        let words = test_support::read_words(f.device, f.queue, &f.b.surfaces);
        bytemuck::cast_slice::<_, VoxelSurface>(&words)[0]
    };
    let cell = build(OBJECT_GI_STRUCTURAL, 0.2);
    assert!((63..=65).contains(&(cell.albedo_opacity[0] & 255)));
    let e = hdr(cell.emission[0]);
    assert!((e[0] - 2.).abs() < 0.03 && e[1] == 1., "{e:?}");
    let dark = build(OBJECT_GI_STRUCTURAL | OBJECT_NO_GI_EMISSION, 0.2);
    assert_eq!(dark.albedo_opacity, cell.albedo_opacity);
    assert_eq!(dark.emission, [0; 6]);
    for empty in [build(OBJECT_GI_STRUCTURAL, 0.3), build(0, 0.2)] {
        assert_eq!(empty.albedo_opacity, [0; 6]);
        assert_eq!(empty.caster, [0; 2]);
    }
}

#[test]
fn inward_single_sided_roof_casts_both_ways() {
    let Some(f) = fixture(unit()) else { return };
    let roof = triangle(
        [0.125, 0.5, 0.125],
        [0.875, 0.5, 0.125],
        [0.125, 0.5, 0.875],
    );
    let cell = brick(&f, &[roof])[0];
    assert_eq!(cell.caster[0].to_le_bytes(), [0, 0, 72, 72]);
    assert_eq!(cell.albedo_opacity[2], 0);
    assert_eq!(cell.emission[2], 0);
    assert_eq!(cell.albedo_opacity[3].to_le_bytes(), [255, 0, 0, 72]);
    assert_eq!(hdr(cell.emission[3]), [4., 0., 0.]);
}

#[test]
fn one_quantum_sliver_retains_dim_emission() {
    let Some(f) = fixture(unit()) else { return };
    let mut t = triangle([0.5, 0.1, 0.1], [0.5, 0.101, 0.1], [0.5, 0.1, 0.101]);
    t.emission = [0.25, 0.125, 0.0625];
    let cell = brick(&f, &[t])[0];
    assert_eq!(cell.albedo_opacity[0] >> 24, 1);
    assert_eq!(hdr(cell.emission[0]), t.emission);
    let peak = Triangle {
        emission: [65408.; 3],
        ..red()
    };
    assert_eq!(hdr(brick(&f, &[peak])[0].emission[0]), peak.emission);
}

#[test]
fn a_million_sections_accumulate_first_and_last_before_resolve() {
    let Some(mut f) = fixture(unit()) else { return };
    // With 16 bricks, the unbatched job list would exceed 128 MiB.
    const EXTRA: usize = 1 << 20;
    f.b = Buffers::new(f.device, f.p, f.grid, EXTRA + 3, None);
    let outside = Triangle {
        albedo: 255 << 8,
        ..triangle([12., 0., 0.], [12., 1., 0.], [12., 0., 1.])
    };
    let placement = f.grid.placement(DVec3::splat(16.), DVec3::ZERO);
    f.build_instance(
        &placement,
        &[DirtyBrick {
            base: [0; 3],
            cascade: 0,
        }],
        &[red(), outside, blue()],
        Instance {
            extra_middle_sections: EXTRA,
            ..Default::default()
        },
    );
    let words = test_support::read_words(f.device, f.queue, &f.b.surfaces);
    let cell = bytemuck::cast_slice::<_, VoxelSurface>(&words)[0];
    // Equal projected areas of red and blue, each 9/32 of a cell.
    assert_eq!(hdr(cell.emission[0]), [2., 0., 5.]);
    assert_eq!(cell.albedo_opacity[0] >> 24, 143);
}

#[test]
fn a_subcell_sheet_blocks_only_the_emission_behind_it() {
    let Some(f) = fixture(unit()) else { return };
    let backing = |a, b, c| Triangle {
        emission: [0.; 3],
        ..triangle(a, b, c)
    };
    let a = [0.5, 0., 0.];
    let b = [0.5, 1., 0.];
    let c = [0.5, 1., 1.];
    let d = [0.5, 0., 1.];
    // Radiance four over a right triangle with legs 3/4. The dark
    // sheet and the strip share a cell even as their depth order swaps.
    for (offset, expected) in [(0.002, 1.125), (0., 1.125), (-0.002, 0.)] {
        let mut strip = red();
        for p in [&mut strip.a, &mut strip.b, &mut strip.c] {
            p[0] += offset;
        }
        let cells = brick(&f, &[backing(a, b, c), backing(a, c, d), strip]);
        assert_eq!(
            hdr(cells[0].emission[0]),
            [expected, 0., 0.],
            "offset {offset}"
        );
    }
}

#[test]
fn large_and_chunked_section_triangles_match_double_precision_clipping() {
    let Some(f) = fixture(unit()) else { return };
    // First 65 small triangles push the large brick-spanning triangle into
    // the second 64-triangle section chunk and onto the 8x8 large-triangle path.
    let mut tris = Vec::with_capacity(66);
    for i in 0..65 {
        let y = 0.2 + (i as f32) * 0.002;
        tris.push(triangle(
            [12.5, y, 0.2],
            [12.5, y + 0.001, 0.2],
            [12.5, y, 0.201],
        ));
    }
    let big = triangle([0.5, 0.25, 0.25], [0.5, 7.75, 0.25], [0.5, 0.25, 7.75]);
    tris.push(big);
    let cells = brick(&f, &tris);
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let p = DVec3::new(x as f64, y as f64, z as f64);
                let hit = cells[x + 32 * (y + 32 * z)]
                    .albedo_opacity
                    .iter()
                    .any(|a| a >> 24 != 0);
                assert_eq!(hit, !clip(big, p).is_empty(), "{p:?}");
            }
        }
    }
}
