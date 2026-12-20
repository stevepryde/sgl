//! Sphere, capsule and plane colliders for spring-bone chains and sheets.
//!
//! Collision push and segment-distance math are ported from Godot Engine
//! revision 8f2e46bca3c1cca8f3b759a0eaf67e44082b81a4
//! (<https://github.com/godotengine/godot>, MIT, `LICENSE-godot.txt`):
//! `_collide` of `scene/3d/spring_bone_collision_sphere_3d.cpp` and
//! `scene/3d/spring_bone_collision_capsule_3d.cpp`, and
//! `Geometry3D::get_closest_points_between_segments` of
//! `core/math/geometry_3d.cpp`.
use glam::{DVec3, Mat3, Mat4, Vec3};

use super::CMP_EPSILON;

/// A shape on a node of the body that keeps a chain's tails out of it,
/// moving with the node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Collider {
    pub node: usize,
    pub shape: ColliderShape,
}

/// A collider's shape in its node's space: the node's composed scale and
/// the instance's move its points and grow its radius, by the uniform
/// scale (the cube root of the determinant); a non-uniform scale is not
/// supported beyond that, so a sphere stays a sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    /// The finite, nonzero normal points into the allowed half-space through `offset`.
    Plane {
        offset: Vec3,
        normal: Vec3,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    /// The points within `radius` of the segment from `head` to `tail`.
    /// Coincident endpoints (`head == tail`) behave as a sphere at `head`.
    Capsule {
        head: Vec3,
        tail: Vec3,
        radius: f32,
    },
}

impl ColliderShape {
    /// The shape taken through `matrix`: its points, and its radius by the
    /// matrix's uniform scale.
    pub(super) fn placed(self, matrix: Mat4) -> Self {
        match self {
            Self::Plane { offset, normal } => {
                let linear = Mat3::from_mat4(matrix).as_dmat3();
                let normal = if linear.determinant() == 0. {
                    Vec3::ZERO
                } else {
                    (linear.inverse().transpose() * normal.as_dvec3())
                        .normalize_or_zero()
                        .as_vec3()
                };
                Self::Plane {
                    offset: matrix.transform_point3(offset),
                    normal,
                }
            }
            Self::Sphere { center, radius } => Self::Sphere {
                center: matrix.transform_point3(center),
                radius: radius * uniform_scale(matrix),
            },
            Self::Capsule { head, tail, radius } => Self::Capsule {
                head: matrix.transform_point3(head),
                tail: matrix.transform_point3(tail),
                radius: radius * uniform_scale(matrix),
            },
        }
    }

    /// `point` moved out of the shape grown by `bone_radius`, to its surface
    /// along the line from the nearest point of the sphere's centre or the
    /// capsule's segment (Godot's `_collide`). Modified (D-100): Godot
    /// leaves a point past a capsule's head where it is when the segment's
    /// squared length is under `CMP_EPSILON` (shorter than 3.16 mm), while
    /// a point behind the head is pushed out of the head's sphere, so a
    /// short capsule kept tails out on one side only. Here a short segment
    /// pushes as any other; one too short to square lies within rounding of
    /// its tail and pushes from it.
    pub(super) fn collide(self, bone_radius: f32, point: Vec3) -> Vec3 {
        match self {
            Self::Plane { offset, normal } => {
                let n = normal.as_dvec3();
                let depth = f64::from(bone_radius) - (point.as_dvec3() - offset.as_dvec3()).dot(n);
                (point.as_dvec3() + n * depth.max(0.)).as_vec3()
            }
            Self::Sphere { center, radius } => collide_sphere(center, radius, bone_radius, point),
            Self::Capsule { head, tail, radius } => {
                let nearest =
                    nearest_point_on_segment(head.as_dvec3(), tail.as_dvec3(), point.as_dvec3());
                if !nearest.is_finite() {
                    return Vec3::NAN;
                }
                collide_sphere_dvec(nearest, radius, bone_radius, point)
            }
        }
    }

    /// SGL's second departure (D-100): where `tail`, `length` from `head`,
    /// is still within `bone_radius` of the shape after Godot's push and
    /// length restore, the nearest point to it of the circle where the
    /// bone's length sphere meets the shape's surface grown by
    /// `bone_radius`, which satisfies both at once. A capsule takes the
    /// sphere at its segment's point nearest the tail. Where no circle
    /// exists (the head within the grown shape, or the shape beyond the
    /// bone's reach) `tail` stands, as Godot leaves it.
    pub(super) fn onto_reach(
        self,
        bone_radius: f32,
        head: Vec3,
        length: f32,
        tail: Vec3,
        previous: Vec3,
    ) -> Vec3 {
        let (center, radius) = match self {
            Self::Plane { offset, normal } => {
                let n = normal.as_dvec3();
                let along = (offset.as_dvec3() - head.as_dvec3()).dot(n) + f64::from(bone_radius);
                if tail != head && (tail.as_dvec3() - head.as_dvec3()).dot(n) >= along {
                    return tail;
                }
                return reach_circle(head, length, tail, previous, normal, along);
            }
            Self::Sphere { center, radius } => (center, radius),
            Self::Capsule {
                head,
                tail: end,
                radius,
            } => {
                let nearest =
                    nearest_point_on_segment(head.as_dvec3(), end.as_dvec3(), tail.as_dvec3());
                (nearest.as_vec3(), radius)
            }
        };
        let reach = f64::from(radius) + f64::from(bone_radius);
        let tail_d = tail.as_dvec3();
        let center_d = center.as_dvec3();
        let tail_dist = tail_d.distance(center_d);
        if !center.is_finite() || !reach.is_finite() || !tail_dist.is_finite() {
            return Vec3::NAN;
        }
        if tail_dist >= reach {
            return tail;
        }
        let head_d = head.as_dvec3();
        let axis_d = center_d - head_d;
        let distance = axis_d.length();
        if !distance.is_finite() {
            return Vec3::NAN;
        }
        // A head the bone before placed on the surface lies within rounding
        // of it: within Godot's tolerance it counts as outside.
        if !(distance > 0. && distance >= reach - f64::from(CMP_EPSILON)) {
            return tail;
        }
        let axis = (axis_d / distance).as_vec3();
        // The circle's plane lies `along` from the head towards the centre,
        // and the circle has radius `across` in it.
        let length_d = f64::from(length);
        let along_d = (distance * distance + length_d * length_d - reach * reach) / (2. * distance);
        reach_circle(head, length, tail, previous, axis, along_d)
    }
}

fn reach_circle(
    head: Vec3,
    length: f32,
    tail: Vec3,
    previous: Vec3,
    axis: Vec3,
    along_d: f64,
) -> Vec3 {
    let length_d = f64::from(length);
    if !along_d.is_finite() {
        return Vec3::NAN;
    }
    if along_d.abs() > length_d {
        return tail;
    }
    let along = along_d as f32;
    let across = (length_d * length_d - along_d * along_d).max(0.).sqrt() as f32;
    let perpendicular = |point: Vec3| {
        let offset = point - head;
        axis.cross(offset).cross(axis).normalize_or_zero()
    };
    // A bone pointing straight at the centre has no nearest point: take
    // the previous tail's side, and failing that a fixed one.
    let mut side = perpendicular(tail);
    if side == Vec3::ZERO {
        side = perpendicular(previous);
    }
    if side == Vec3::ZERO {
        side = axis.any_orthonormal_vector();
    }
    head + axis * along + side * across
}

impl ColliderShape {
    /// A sheet link's segment from `start` to `end`, `radius` thick, against
    /// the shape: where it enters, the fraction of the way along the
    /// segment of its point deepest in the shape, and the move that takes
    /// that point out to the shape's surface grown by `radius`. A capsule
    /// is the sphere at the point of its segment nearest the link's. `Ok(None)`
    /// where the link is clear, or runs through the very centre, which
    /// gives no way out (the tails' own collider pass still holds them);
    /// `Err(())` when non-finite overflow occurs.
    pub(super) fn push_segment(
        self,
        radius: f32,
        start: Vec3,
        end: Vec3,
    ) -> Result<Option<(f32, Vec3)>, ()> {
        let start_d = start.as_dvec3();
        let end_d = end.as_dvec3();
        let radius_d = f64::from(radius);
        let (along_d, center_d, shape_radius) = match self {
            Self::Plane { offset, normal } => {
                let n = normal.as_dvec3();
                let a = (start_d - offset.as_dvec3()).dot(n);
                let b = (end_d - offset.as_dvec3()).dot(n);
                let depth = radius_d - a.min(b);
                if depth <= 0. {
                    return Ok(None);
                }
                let push = (n * depth).as_vec3();
                if !push.is_finite() {
                    return Err(());
                }
                return Ok(Some((if a <= b { 0. } else { 1. }, push)));
            }
            Self::Sphere { center, radius } => {
                let c = center.as_dvec3();
                let along = nearest_along_f64(start_d, end_d, c);
                if !along.is_finite() {
                    return Err(());
                }
                (along, c, f64::from(radius))
            }
            Self::Capsule { head, tail, radius } => {
                // Clamp the capsule segment to the orthogonal projection of
                // the link endpoints first so huge capsules suffer no axial
                // cancellation or f32 dot overflow.
                let q0 = nearest_point_on_segment(head.as_dvec3(), tail.as_dvec3(), start_d);
                let q1 = nearest_point_on_segment(head.as_dvec3(), tail.as_dvec3(), end_d);
                if !q0.is_finite() || !q1.is_finite() {
                    return Err(());
                }
                let (along, at) = closest_between_segments(start_d, end_d, q0, q1);
                if !along.is_finite() || !at.is_finite() {
                    return Err(());
                }
                (along, q0 + (q1 - q0) * at, f64::from(radius))
            }
        };
        let on_link = start_d + (end_d - start_d) * along_d;
        let offset = on_link - center_d;
        let distance = offset.length();
        let reach = shape_radius + radius_d;
        if !distance.is_finite() || !reach.is_finite() {
            return Err(());
        }
        if !(distance > 0. && distance < reach) {
            return Ok(None);
        }
        let push = (offset * ((reach - distance) / distance)).as_vec3();
        if !push.is_finite() {
            return Err(());
        }
        Ok(Some((along_d as f32, push)))
    }

    pub(super) fn is_valid(self) -> bool {
        let (points, radius) = match self {
            Self::Plane { offset, normal } => {
                return offset.is_finite() && normal.is_finite() && normal != Vec3::ZERO;
            }
            Self::Sphere { center, radius } => ([center, center], radius),
            Self::Capsule { head, tail, radius } => ([head, tail], radius),
        };
        points.iter().all(|point| point.is_finite()) && radius.is_finite() && radius >= 0.
    }
}

/// The one factor a matrix scales lengths by: the cube root of its 3×3's
/// absolute determinant, exact for a uniform scale. Under a non-uniform
/// scale a radius takes this mean, so a sphere stays a sphere.
pub(super) fn uniform_scale(matrix: Mat4) -> f32 {
    Mat3::from_mat4(matrix).determinant().abs().cbrt()
}

/// Godot's `SpringBoneCollisionSphere3D::_collide_sphere`, outside only,
/// evaluated in f64 so large coordinates do not overflow f32 lengths.
fn collide_sphere(origin: Vec3, radius: f32, bone_radius: f32, point: Vec3) -> Vec3 {
    collide_sphere_dvec(origin.as_dvec3(), radius, bone_radius, point)
}

fn collide_sphere_dvec(origin_d: DVec3, radius: f32, bone_radius: f32, point: Vec3) -> Vec3 {
    let offset = point.as_dvec3() - origin_d;
    let dist = offset.length();
    let reach = f64::from(bone_radius) + f64::from(radius);
    if !dist.is_finite() || !reach.is_finite() {
        return Vec3::NAN;
    }
    if dist > reach {
        point
    } else if dist > 0. {
        (origin_d + (offset / dist) * reach).as_vec3()
    } else {
        origin_d.as_vec3()
    }
}

/// Nearest point on segment `start..=end` to `point` in `f64`.
///
/// Inside the segment slab (`0 < t < 1`), evaluates the perpendicular offset
/// `((P - A) × (P - B)) × (B - A) / |B - A|²` using Plücker moment
/// `A × B + (B - A) × P` when `P` is closer to the origin than to either
/// endpoint (products of 24-bit `f32` coordinates are exact in 53-bit `f64`),
/// and `(P - A) × (P - B)` otherwise. This avoids both `f32` dot overflow and
/// catastrophic axial/perpendicular cancellation on huge oblique or asymmetric
/// capsules.
fn nearest_point_on_segment(start: DVec3, end: DVec3, point: DVec3) -> DVec3 {
    let axis = end - start;
    let len_sq = axis.length_squared();
    if !len_sq.is_finite() {
        return DVec3::NAN;
    }
    if len_sq == 0. {
        return start;
    }
    let pa = point - start;
    let pb = point - end;
    let d_start = pa.dot(axis);
    let d_end = pb.dot(axis);
    if !d_start.is_finite() || !d_end.is_finite() {
        return DVec3::NAN;
    }
    if d_start <= 0. {
        return start;
    }
    if d_end >= 0. {
        return end;
    }
    let moment = if point.length_squared() < pa.length_squared().min(pb.length_squared()) {
        start.cross(end) + axis.cross(point)
    } else {
        pa.cross(pb)
    };
    let perp = moment.cross(axis) / len_sq;
    if !perp.is_finite() {
        return DVec3::NAN;
    }
    point - perp
}

/// How far along the segment from `start` to `end` its point nearest
/// `point` lies, `0..=1`; 0 for a segment of no length.
fn nearest_along_f64(start: DVec3, end: DVec3, point: DVec3) -> f64 {
    let axis = end - start;
    let length_squared = axis.length_squared();
    if !length_squared.is_finite() {
        return f64::NAN;
    }
    if length_squared > 0. {
        let dot = axis.dot(point - start);
        if !dot.is_finite() {
            return f64::NAN;
        }
        (dot / length_squared).clamp(0., 1.)
    } else {
        0.
    }
}

/// Godot's `Geometry3D::get_closest_points_between_segments`
/// (core/math/geometry_3d.cpp at revision
/// 8f2e46bca3c1cca8f3b759a0eaf67e44082b81a4, based, as Godot says, on David
/// Eberly's computation of the distance between line segments): the
/// nearest points of the segment from `p0` to `p1` and the segment from
/// `q0` to `q1`, as the fractions of the way along each. Modified: evaluated
/// in `f64` so large segments cannot overflow dot products; returns
/// the fractions, from which Godot computes the points; and takes segments
/// as parallel by their angle (the squared sine under `CMP_EPSILON`),
/// where Godot compares the determinant, a length to the fourth power,
/// with `CMP_EPSILON` itself, which takes every pair of short segments as
/// parallel whatever their angle: a link and a capsule of a character at a
/// quarter of its size.
fn closest_between_segments(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> (f64, f64) {
    let p = p1 - p0;
    let q = q1 - q0;
    let r = p0 - q0;
    let a = p.dot(p);
    let b = p.dot(q);
    let c = q.dot(q);
    let d = p.dot(r);
    let e = q.dot(r);
    let det = a * c - b * b;
    // The fraction along the first segment nearest the second's point at
    // `numerator / a` clamped: Godot's repeated ternaries.
    let clamped = |numerator: f64| {
        if numerator <= 0. {
            0.
        } else if numerator >= a {
            1.
        } else {
            numerator / a
        }
    };
    if det > f64::from(CMP_EPSILON) * a * c {
        // Non-parallel segments.
        let bte = b * e;
        let ctd = c * d;
        if bte <= ctd {
            // s <= 0
            if e <= 0. {
                (clamped(-d), 0.)
            } else if e < c {
                (0., e / c)
            } else {
                (clamped(b - d), 1.)
            }
        } else {
            let s = bte - ctd;
            if s >= det {
                // s >= 1
                if b + e <= 0. {
                    (clamped(-d), 0.)
                } else if b + e < c {
                    (1., (b + e) / c)
                } else {
                    (clamped(b - d), 1.)
                }
            } else {
                // 0 < s < 1
                let ate = a * e;
                let btd = b * d;
                if ate <= btd {
                    (clamped(-d), 0.)
                } else {
                    let t = ate - btd;
                    if t >= det {
                        (clamped(b - d), 1.)
                    } else {
                        (s / det, t / det)
                    }
                }
            }
        }
    } else if e <= 0. {
        // Parallel segments.
        (clamped(-d), 0.)
    } else if e >= c {
        (clamped(b - d), 1.)
    } else {
        (0., e / c)
    }
}
