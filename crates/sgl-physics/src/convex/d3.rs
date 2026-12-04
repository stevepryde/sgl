//! The 3D convex kernel: GJK distance and the shape cast.
//!
//! Ported from `Box3D` v0.1.0 (commit
//! `8441b4a06d6d09dcfb0b0f704df4d847d1437b92`), `src/distance.c`
//! (`b3GetProxySupport`, `b3ShapeDistance` with `b3SolveSimplex2`,
//! `b3SolveSimplex3`, `b3SolveSimplex4`, the `b3BarycentricCoords`
//! functions and `b3ComputeWitnessPoints`, and `b3ShapeCast`), with the
//! types of `include/box3d/types.h` and `include/box3d/collision.h` and the
//! vector functions of `include/box3d/math_functions.h` and
//! `src/math_internal.h`. Copyright 2026 Erin Catto, MIT; the source credits
//! Dirk Gregorius with portions of the file. `LICENSE-box3d.txt` is beside
//! this crate's manifest. Departures and algorithm notes are in
//! `PROVENANCE.md`.
//!
//! The simplex is built in the Minkowski difference B − A: each vertex is
//! `w = wB − wA`, the opposite of the 2D source, and the search walks
//! toward the origin.

use sgl_core::math::Vec3;

use super::{
    Cast, ClosestPoints, DistanceState, MIN_DIRECTION_LENGTH_SQUARED, cast_by_advancement, is_unit,
    max_float,
};

mod simplex;

use simplex::{Simplex, SimplexVertex};

/// The most points a 3D proxy holds. The source's proxy points at a caller's
/// array of up to `B3_MAX_SHAPE_CAST_POINTS` (64); this one owns its points,
/// and sixteen is the largest hull the crate offers.
pub(crate) const MAX_POINTS: usize = 16;

/// The most support points one distance query takes
/// (`B3_MAX_GJK_ITERATIONS`). Two boxes settle in fewer than ten; the cap is
/// reached only when rounding makes the search cycle without repeating a
/// vertex or losing ground.
pub(crate) const MAX_GJK_ITERATIONS: u32 = 32;

/// Every bit of an `f32` but its sign: its magnitude, and magnitudes order
/// as these bits do.
const MAGNITUDE_BITS: u32 = 0x7fff_ffff;

/// The exponent field of an `f32`: alone, the power of two at or below a
/// normal number's magnitude.
const EXPONENT_BITS: u32 = 0x7f80_0000;

/// One step of the exponent field: the power of two with field `n` steps
/// is `2^(n - 127)`, from `2^-126` at one step to `2^127` at 254.
const EXPONENT_STEP: u32 = 1 << 23;

/// A 3D convex shape: up to [`MAX_POINTS`] points and a radius.
pub(crate) type Proxy = super::Proxy<Vec3, MAX_POINTS>;

/// A rotation as the three columns of its matrix (`b3Matrix3`): where it
/// sends the x, y and z axes. The caller supplies it, as a matrix or as a
/// unit quaternion: the kernel calls no trigonometric function.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rot {
    /// Where the rotation sends the x axis.
    pub cx: Vec3,
    /// Where the rotation sends the y axis.
    pub cy: Vec3,
    /// Where the rotation sends the z axis.
    pub cz: Vec3,
}

impl Rot {
    /// No rotation.
    #[cfg(test)]
    pub(crate) const IDENTITY: Self = Self {
        cx: Vec3::X,
        cy: Vec3::Y,
        cz: Vec3::Z,
    };

    /// The rotation of the unit quaternion `x i + y j + z k + w`
    /// (`b3MakeMatrixFromQuat`).
    pub(crate) fn from_quat(x: f32, y: f32, z: f32, w: f32) -> Self {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let xw = x * w;
        let yz = y * z;
        let yw = y * w;
        let zw = z * w;

        Self {
            cx: Vec3::new(1.0 - 2.0 * (yy + zz), 2.0 * (xy + zw), 2.0 * (xz - yw)),
            cy: Vec3::new(2.0 * (xy - zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + xw)),
            cz: Vec3::new(2.0 * (xz + yw), 2.0 * (yz - xw), 1.0 - 2.0 * (xx + yy)),
        }
    }

    /// `v` rotated (`b3MulMV`).
    fn apply(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.cx.x * v.x + self.cy.x * v.y + self.cz.x * v.z,
            self.cx.y * v.x + self.cy.y * v.y + self.cz.y * v.z,
            self.cx.z * v.x + self.cy.z * v.y + self.cz.z * v.z,
        )
    }
}

impl Proxy {
    /// The hull of `points`, each rotated by `rotation` and then moved by
    /// `position`, grown by `radius`: the step by which `b3ShapeDistance`
    /// brings shape B into shape A's frame.
    pub(crate) fn offset(points: &[Vec3], radius: f32, position: Vec3, rotation: &Rot) -> Self {
        Self::mapped(points, radius, |point| rotation.apply(point) + position)
    }
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// `v` as a unit vector, or zero when it is too short (`b3Normalize`).
fn normalize(v: Vec3) -> Vec3 {
    let length_squared = v.x * v.x + v.y * v.y + v.z * v.z;
    if length_squared > MIN_DIRECTION_LENGTH_SQUARED {
        let s = 1.0 / length_squared.sqrt();
        Vec3::new(s * v.x, s * v.y, s * v.z)
    } else {
        Vec3::ZERO
    }
}

/// The index of the point furthest along `axis`, the first of equals
/// (`b3GetProxySupport`). The points are measured from the first, so the
/// comparison is as precise far from the frame's origin as near it.
fn find_support(points: &[Vec3], axis: Vec3) -> usize {
    let origin = points[0];
    let mut max_index = 0;
    let mut max_projection = 0.0;
    for (index, point) in points.iter().enumerate().skip(1) {
        let projection = dot(axis, *point - origin);
        if projection > max_projection {
            max_index = index;
            max_projection = projection;
        }
    }
    max_index
}

/// The power of two that brings `points` to unit size, their largest
/// component into `[1, 2)`: the reciprocal of that component's power of
/// two, made from its exponent field.
///
/// The kernel reads a pair through the signs and ratios of products of
/// lengths, which the pair's size does not change, but the products are up
/// to the sixth power of that size. At the size the points arrive in they
/// overflow `f32` for a pair a few million units across and fall under
/// [`MIN_DIRECTION_LENGTH_SQUARED`] for one a millionth of a unit across,
/// and either read as overlap (#1003). So every product of two lengths
/// here is taken at unit size, where it does neither. A power of two
/// changes no digit of any point, so each sign, ratio and length is the
/// bits the source's arithmetic gives wherever that neither overflows nor
/// underflows.
fn unit_scale(points: &[Vec3]) -> f32 {
    let largest = points.iter().fold(0, |largest: u32, p| {
        largest
            .max(p.x.to_bits() & MAGNITUDE_BITS)
            .max(p.y.to_bits() & MAGNITUDE_BITS)
            .max(p.z.to_bits() & MAGNITUDE_BITS)
    });
    // A field of `n` steps has its reciprocal at `254 - n`, while that is
    // a field: the top binade, whose reciprocal is below the smallest
    // normal number, takes the one beneath's and lands in `[2, 4)`.
    // Numbers below the smallest normal one have no field and take the
    // largest power, landing below 2.
    let exponent = (largest & EXPONENT_BITS).min(253 * EXPONENT_STEP);
    f32::from_bits(254 * EXPONENT_STEP - exponent)
}

/// `points` at unit size ([`unit_scale`]), all by the one power of two.
fn unit_sized<const N: usize>(points: [Vec3; N]) -> [Vec3; N] {
    let scale = unit_scale(&points);
    points.map(|p| p * scale)
}

/// The length of `v`, squared at unit size ([`unit_scale`]).
fn length(v: Vec3) -> f32 {
    let scale = unit_scale(&[v]);
    let u = v * scale;
    dot(u, u).sqrt() / scale
}

/// The direction from the solved simplex toward the origin: from a point,
/// straight back; from a segment, perpendicular to it in the plane it
/// makes with the origin; from a triangle, its normal on the origin's side.
///
/// It is worked from the simplex at unit size ([`unit_scale`]), so its
/// length does not depend on the pair's size: it is zero only when the
/// origin is on the point or on the segment's line, or the triangle has no
/// area, and otherwise lies between about `1e-15`, for a simplex as thin as
/// `f32` can hold, and about a thousand. How far a point lies along it
/// ([`find_support`]) is a length times that.
fn search_direction(s: &Simplex) -> Vec3 {
    let v = &s.v;
    match s.count {
        1 => {
            let [a] = unit_sized([v[0].w]);
            -a
        }
        2 => {
            let [a, b] = unit_sized([v[0].w, v[1].w]);
            let ab = b - a;
            cross(cross(ab, -a), ab)
        }
        _ => {
            let [a, b, c] = unit_sized([v[0].w, v[1].w, v[2].w]);
            let n = cross(b - a, c - a);
            if dot(n, a) < 0.0 { n } else { -n }
        }
    }
}

/// A result for cores that overlap.
fn overlapped(point_a: Vec3, point_b: Vec3, iterations: u32) -> ClosestPoints<Vec3> {
    ClosestPoints {
        state: DistanceState::Overlapped,
        point_a,
        point_b,
        normal: Vec3::ZERO,
        distance: 0.0,
        iterations,
    }
}

/// The closest points between two shapes in one frame, their distance and
/// the unit normal from `a` toward `b` (`b3ShapeDistance`).
///
/// With `use_radii` the points lie on the shapes' surfaces and the distance
/// is between the surfaces, stopping at zero. Without it they lie on the
/// cores and the distance is between the cores, so a caller that wants a
/// signed separation subtracts the radii itself. Cores that overlap give
/// [`DistanceState::Overlapped`], zero distance and no normal either way.
///
/// GJK grows a simplex in the Minkowski difference toward the origin: solve
/// the simplex for its part nearest the origin, look for a support point
/// further that way, and stop when the support point is one the simplex
/// already had or the distance stops shrinking. Four vertices that hold the
/// origin mean overlap.
pub(crate) fn distance(a: &Proxy, b: &Proxy, use_radii: bool) -> ClosestPoints<Vec3> {
    gjk(a, b, use_radii, MAX_GJK_ITERATIONS)
}

/// [`distance`] with its iteration cap as an argument: it is
/// [`MAX_GJK_ITERATIONS`] for every caller but the test of the cap itself.
fn gjk(a: &Proxy, b: &Proxy, use_radii: bool, max_iterations: u32) -> ClosestPoints<Vec3> {
    let points_a = a.points();
    let points_b = b.points();

    let mut simplex = Simplex::new(SimplexVertex::new(points_a, points_b, 0, 0));
    // The last simplex solved and found nearer the origin: the source's
    // backup, taken before each new vertex is added.
    let mut accepted: Option<Simplex> = None;

    // The closest point of the last simplex solved, which the next must
    // come nearer than.
    let mut closest: Option<Vec3> = None;
    let mut normal = Vec3::ZERO;

    let mut iterations = 0;
    let mut cap_reached = true;
    while iterations < max_iterations {
        if !simplex.solve() {
            // No progress: answer from the last simplex.
            cap_reached = false;
            break;
        }

        if simplex.count == 4 {
            // The origin is inside the tetrahedron.
            let (point_a, point_b) = simplex.witness_points();
            return overlapped(point_a, point_b, iterations);
        }

        // The distance must shrink: the two closest points are compared
        // at their own unit size.
        let closest_point = simplex.closest_point();
        if let Some(last) = closest {
            let [now, before] = unit_sized([closest_point, last]);
            if dot(now, now) >= dot(before, before) {
                // No progress: answer from the last simplex.
                cap_reached = false;
                break;
            }
        }
        closest = Some(closest_point);

        let direction = search_direction(&simplex);
        if dot(direction, direction) < MIN_DIRECTION_LENGTH_SQUARED {
            // The origin is on the simplex's point, segment or triangle,
            // as nearly as `f32` can tell at its size, so the cores
            // overlap.
            let (point_a, point_b) = simplex.witness_points();
            return overlapped(point_a, point_b, iterations);
        }

        normal = -direction;

        // New support points.
        let index_a = find_support(points_a, -direction);
        let index_b = find_support(points_b, direction);

        // Keep this simplex: adding the vertex can fail by cycling.
        accepted = Some(simplex);

        // A duplicate support point is the main termination criterion.
        if simplex.v[..simplex.count]
            .iter()
            .any(|vertex| vertex.index_a == index_a && vertex.index_b == index_b)
        {
            cap_reached = false;
            break;
        }

        simplex.push(SimplexVertex::new(points_a, points_b, index_a, index_b));
        iterations += 1;
    }

    // However the search ended, the working simplex may hold a vertex that
    // was never solved (at the cap it always does), so the answer comes
    // from the last one accepted. With none, no simplex was solved: a cap
    // of zero.
    let Some(simplex) = accepted else {
        return overlapped(Vec3::ZERO, Vec3::ZERO, iterations);
    };

    let normal = normalize(normal);
    if !is_unit(normal) {
        // Treat as overlap.
        return overlapped(Vec3::ZERO, Vec3::ZERO, iterations);
    }

    let (mut point_a, mut point_b) = simplex.witness_points();
    let mut distance = length(point_b - point_a);

    if use_radii {
        distance = max_float(0.0, distance - a.radius() - b.radius());

        // The points stay on the perimeters even when the shapes overlap,
        // so they move smoothly.
        point_a += normal * a.radius();
        point_b -= normal * b.radius();
    }

    ClosestPoints {
        state: if cap_reached {
            DistanceState::IterationCap
        } else {
            DistanceState::Separated
        },
        point_a,
        point_b,
        normal,
        distance,
        iterations,
    }
}

/// Where shape `b`, moved by `translation_b`, first meets the fixed shape
/// `a`, both in one frame (`b3ShapeCast`). See
/// [`cast_by_advancement`] for the parameters.
pub(crate) fn shape_cast(
    a: &Proxy,
    b: &Proxy,
    translation_b: Vec3,
    max_fraction: f32,
    can_encroach: bool,
    slop: f32,
) -> Cast<Vec3> {
    cast_by_advancement(
        a,
        b,
        translation_b,
        max_fraction,
        can_encroach,
        slop,
        |a, b| distance(a, b, false),
    )
}

#[cfg(test)]
mod tests;
