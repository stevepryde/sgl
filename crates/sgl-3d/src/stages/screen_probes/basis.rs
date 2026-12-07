//! A screen probe's directions, in double precision: the equal-area
//! octahedral map each probe's 8×8 radiance texels cover the sphere with
//! (`direction`, `square`; common.wgsl's `screen_probe_direction` and
//! `screen_probe_square` are their twins), and the directions within each
//! texel at which a probe samples the cosine to its normal
//! (`cosine_directions`), which the stage uploads.
//!
//! The map is Clarberg's ("Fast Equal-Area Mapping of the (Hemi)Sphere
//! using SIMD", JGT 13(3), 2008), as pbrt-v4 states it
//! (`EqualAreaSquareToSphere`, `EqualAreaSphereToSquare`; practice only, no
//! code taken): every texel of the square covers the same solid angle, so a
//! probe's rays are stratified by their texels and its mean over texels is
//! its mean over the sphere.
use std::f64::consts::PI;

/// The texels along a probe's side, and in a probe.
pub(crate) const SIDE: usize = 8;
pub(crate) const TEXELS: usize = SIDE * SIDE;

/// The direction at `[u, v]` of the square [-1, 1]².
pub(crate) fn direction([u, v]: [f64; 2]) -> [f64; 3] {
    let (au, av) = (u.abs(), v.abs());
    // The signed distance to the diagonal the equator folds along.
    let distance = 1. - (au + av);
    let radius = 1. - distance.abs();
    let phi = if radius == 0. {
        PI / 4.
    } else {
        (PI / 4.) * ((av - au) / radius + 1.)
    };
    let z = (1. - radius * radius).copysign(distance);
    let sine = radius * (2. - radius * radius).sqrt();
    [
        (phi.cos() * sine).copysign(u),
        (phi.sin() * sine).copysign(v),
        z,
    ]
}

/// Where the unit direction `[x, y, z]` lies in the square: `direction`'s
/// inverse.
#[cfg(test)]
pub(crate) fn square([x, y, z]: [f64; 3]) -> [f64; 2] {
    let (ax, ay) = (x.abs(), y.abs());
    let radius = (1. - z.abs()).max(0.).sqrt();
    let (most, least) = (ax.max(ay), ax.min(ay));
    let phi = if most == 0. {
        0.
    } else {
        (least / most).atan() * (2. / PI)
    };
    let mut v = phi * radius;
    let mut u = radius - v;
    if ax < ay {
        std::mem::swap(&mut u, &mut v);
    }
    if z < 0. {
        std::mem::swap(&mut u, &mut v);
        u = 1. - u;
        v = 1. - v;
    }
    [u.copysign(x), v.copysign(y)]
}

/// The corner of texel `texel` nearest [-1, -1], and a texel's side.
fn texel_corner(texel: usize) -> [f64; 2] {
    let side = TEXEL_SIDE;
    [
        (texel % SIDE) as f64 * side - 1.,
        (texel / SIDE) as f64 * side - 1.,
    ]
}
const TEXEL_SIDE: f64 = 2. / SIDE as f64;

/// The centre of texel `texel` in the square.
#[cfg(test)]
pub(crate) fn texel_centre(texel: usize) -> [f64; 2] {
    let [u, v] = texel_corner(texel);
    [u + TEXEL_SIDE / 2., v + TEXEL_SIDE / 2.]
}

/// The points along a texel's side at which a probe samples the cosine to
/// its normal, and their count in a texel.
pub(crate) const COSINE_SIDE: usize = 4;
pub(crate) const COSINE_SAMPLES: usize = COSINE_SIDE * COSINE_SIDE;

/// Each texel's `COSINE_SAMPLES` directions, texel by texel: the centres of
/// a 4×4 grid over it, each of the same solid angle. The mean over them of
/// the cosine to a probe's normal, clamped at zero, is the texel's share of
/// the probe's irradiance over that normal (`ScreenProbeBasis` in
/// common.wgsl), to the midpoint rule's error, which the probe's division
/// by the shares' sum removes from a uniform radiance.
pub(crate) fn cosine_directions() -> [[f32; 4]; TEXELS * COSINE_SAMPLES] {
    std::array::from_fn(|index| {
        let (texel, sample) = (index / COSINE_SAMPLES, index % COSINE_SAMPLES);
        let [u, v] = texel_corner(texel);
        let step = TEXEL_SIDE / COSINE_SIDE as f64;
        let [x, y, z] = direction([
            u + ((sample % COSINE_SIDE) as f64 + 0.5) * step,
            v + ((sample / COSINE_SIDE) as f64 + 0.5) * step,
        ]);
        [x as f32, y as f32, z as f32, 0.]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Dunavant's seven-point rule of degree 5 on a triangle ("High degree
    /// efficient symmetrical Gaussian quadrature rules for the triangle", IJNME
    /// 21, 1985): barycentric coordinates and weights that sum to 1.
    const TRIANGLE_RULE: [([f64; 3], f64); 7] = {
        const A: f64 = 0.059_715_871_789_77;
        const B: f64 = 0.470_142_064_105_115;
        const C: f64 = 0.797_426_985_353_087;
        const D: f64 = 0.101_286_507_323_456;
        const WB: f64 = 0.132_394_152_788_506;
        const WD: f64 = 0.125_939_180_544_827;
        [
            ([1. / 3., 1. / 3., 1. / 3.], 0.225),
            ([A, B, B], WB),
            ([B, A, B], WB),
            ([B, B, A], WB),
            ([C, D, D], WD),
            ([D, C, D], WD),
            ([D, D, C], WD),
        ]
    };

    /// The cells along the side of a square the quadrature integrates whole.
    const CELLS: usize = 8;
    /// How many times the quadrature halves a square that touches a pole
    /// before it integrates what is left whole.
    const POLE_LEVELS: u32 = 12;

    /// The integral of `f(point, scale)` over the square of side `side` at
    /// `corner`, a texel or a part of one, by the triangle rule over `CELLS`²
    /// cells, each split along the diagonal that runs as the equator's fold
    /// does in its quadrant, so that no triangle crosses it. The map's
    /// derivatives are unbounded at the two poles (the square's centre and its
    /// corners), so a square that touches one is quartered `levels` times
    /// first. `scale` is the cell's side.
    fn integrate<const N: usize>(
        corner: [f64; 2],
        side: f64,
        levels: u32,
        f: &impl Fn([f64; 2], f64) -> [f64; N],
    ) -> [f64; N] {
        let mut sum = [0.; N];
        let touches_pole = [0., side].into_iter().any(|du| {
            [0., side].into_iter().any(|dv| {
                let (u, v) = ((corner[0] + du).abs(), (corner[1] + dv).abs());
                (u < 1e-12 && v < 1e-12) || ((u - 1.).abs() < 1e-12 && (v - 1.).abs() < 1e-12)
            })
        });
        if touches_pole && levels > 0 {
            let half = side / 2.;
            for quarter in 0..4 {
                let at = [
                    corner[0] + (quarter % 2) as f64 * half,
                    corner[1] + (quarter / 2) as f64 * half,
                ];
                let part = integrate(at, half, levels - 1, f);
                for (sum, part) in sum.iter_mut().zip(part) {
                    *sum += part;
                }
            }
            return sum;
        }
        let cell = side / CELLS as f64;
        // The fold runs along u + v = 1 where u and v share a sign, and along
        // u - v = 1 where they differ: a cell's diagonal runs with it.
        let centre = [corner[0] + side / 2., corner[1] + side / 2.];
        let falling = (centre[0] > 0.) == (centre[1] > 0.);
        for row in 0..CELLS {
            for column in 0..CELLS {
                let (u0, v0) = (
                    corner[0] + column as f64 * cell,
                    corner[1] + row as f64 * cell,
                );
                let (u1, v1) = (u0 + cell, v0 + cell);
                let triangles = if falling {
                    [
                        [[u0, v0], [u1, v0], [u0, v1]],
                        [[u1, v1], [u0, v1], [u1, v0]],
                    ]
                } else {
                    [
                        [[u0, v0], [u1, v0], [u1, v1]],
                        [[u0, v0], [u1, v1], [u0, v1]],
                    ]
                };
                for [a, b, c] in triangles {
                    for (barycentric, weight) in TRIANGLE_RULE {
                        let point = [
                            barycentric[0] * a[0] + barycentric[1] * b[0] + barycentric[2] * c[0],
                            barycentric[0] * a[1] + barycentric[1] * b[1] + barycentric[2] * c[1],
                        ];
                        let value = f(point, cell);
                        // A triangle is half a cell.
                        let area = weight * cell * cell / 2.;
                        for (sum, value) in sum.iter_mut().zip(value) {
                            *sum += value * area;
                        }
                    }
                }
            }
        }
        sum
    }

    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// The solid angle a unit area of the square covers at `point`, from
    /// the map alone: the triple product of the direction and its two
    /// partial derivatives, each a fourth-order central difference of step
    /// a thousandth of `scale`.
    fn solid_angle_density(point: [f64; 2], scale: f64) -> f64 {
        let step = scale * 1e-3;
        let derivative = |axis: usize| -> [f64; 3] {
            let at = |steps: f64| {
                let mut moved = point;
                moved[axis] += steps * step;
                direction(moved)
            };
            let (far_below, below, above, far_above) = (at(-2.), at(-1.), at(1.), at(2.));
            std::array::from_fn(|i| {
                (far_below[i] - 8. * below[i] + 8. * above[i] - far_above[i]) / (12. * step)
            })
        };
        dot(direction(point), cross(derivative(0), derivative(1))).abs()
    }

    // Plausible defects: a map that is octahedral but not equal-area (the
    // plain octahedral projection's texels differ in solid angle by a
    // factor near 3 over an 8×8 map, so stratified rays weigh unequally
    // and a mean over texels is no mean over the sphere), a fold that
    // mirrors the wrong hemisphere, or an inverse that is not the map's.
    // The oracle is the sphere: each texel's solid angle, the integral of
    // the map's own Jacobian taken by finite differences of `direction`,
    // is 4π/64, and all 64 cover 4π; and a direction mapped to the square
    // and back is itself.
    #[wasm_bindgen_test(unsupported = test)]
    fn equal_area_octahedral_texels_have_equal_solid_angle() {
        let expected = 4. * PI / TEXELS as f64;
        let mut total = 0.;
        for texel in 0..TEXELS {
            let [solid_angle] = integrate(
                texel_corner(texel),
                TEXEL_SIDE,
                POLE_LEVELS,
                &|point, scale| [solid_angle_density(point, scale)],
            );
            assert!(
                (solid_angle - expected).abs() < 1e-9,
                "texel {texel} covers {solid_angle}, not {expected}"
            );
            total += solid_angle;
        }
        assert!((total - 4. * PI).abs() < 1e-8, "{total}");
        // The plain octahedral map fails the same measure: a texel at its
        // centre covers a quarter less than a 64th of the sphere.
        let plain = |[u, v]: [f64; 2]| {
            let z = 1. - u.abs() - v.abs();
            let fold = (-z).max(0.);
            let (x, y) = (u - fold.copysign(u), v - fold.copysign(v));
            let length = (x * x + y * y + z * z).sqrt();
            [x / length, y / length, z / length]
        };
        let plain_density = |point: [f64; 2], scale: f64| {
            let step = scale * 1e-3;
            let derivative = |axis: usize| -> [f64; 3] {
                let at = |steps: f64| {
                    let mut moved = point;
                    moved[axis] += steps * step;
                    plain(moved)
                };
                let (below, above) = (at(-1.), at(1.));
                std::array::from_fn(|i| (above[i] - below[i]) / (2. * step))
            };
            [dot(plain(point), cross(derivative(0), derivative(1))).abs()]
        };
        let central = integrate([0., 0.], TEXEL_SIDE, POLE_LEVELS, &plain_density)[0];
        assert!((central - expected).abs() > 0.2 * expected, "{central}");

        // The inverse: 4096 directions spread over the sphere (a Fibonacci
        // lattice), the six axes and the texels' centres.
        let golden = (5f64.sqrt() + 1.) / 2.;
        let lattice = (0..4096).map(|i| {
            let z = 1. - (2. * i as f64 + 1.) / 4096.;
            let phi = 2. * PI * (i as f64 / golden).fract();
            let sine = (1. - z * z).sqrt();
            [phi.cos() * sine, phi.sin() * sine, z]
        });
        let axes = [
            [1., 0., 0.],
            [-1., 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ];
        let centres = (0..TEXELS).map(|texel| direction(texel_centre(texel)));
        for expected in lattice.chain(axes).chain(centres) {
            let point = square(expected);
            assert!(point.iter().all(|c| (-1. ..=1.).contains(c)), "{point:?}");
            let returned = direction(point);
            let error = (0..3)
                .map(|i| (returned[i] - expected[i]).abs())
                .fold(0., f64::max);
            assert!(error < 1e-6, "{expected:?} returned as {returned:?}");
        }
    }
}
