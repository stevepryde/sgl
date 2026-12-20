//! World-space length, cone, collision and sheet constraints for the Godot
//! spring-bone port. See the parent module for provenance and modifications.
use super::{Bone, Collider, ColliderShape, Link, direction};
use glam::{Mat4, Vec3};
use std::f32::consts::PI;

/// How many times each step runs every collider's push over a tail. One
/// pass places a tail on a sphere's surface exactly. A capsule's nearest
/// point moves along its segment as the tail is placed on the circle, so a
/// pass leaves the tail within the capsule by about the square of that
/// movement over the radius; a second pass takes it from there, its own
/// residue the square again (0.7 mm, then 1 µm, in the capsule test), and
/// a third reaches f32 rounding. The same passes let a tail pushed into one
/// collider by the next settle against both, and let cone and collision
/// projections alternate before ending on the cone (D-248).
const COLLIDER_ROUNDS: usize = 3;
/// One pass of the sheets' links over the bones' tails, in order: each pair
/// of tails moved along the line between them, half each, to the link's
/// length, whether they are further apart or closer (the position-based
/// distance constraint for two equal masses, Jolt's
/// `ApplyEdgeConstraints` at zero compliance: rigid).
pub(super) fn pull(bones: &mut [Bone], links: &[Link]) -> Option<()> {
    for link in links {
        let [a, b] = link.bones;
        let delta = bones[b].tail - bones[a].tail;
        let length = delta.length();
        if !length.is_finite() {
            return None;
        }
        if !length.is_normal() {
            continue;
        }
        let correction = delta * ((length - link.rest) / (2. * length) * link.stiffness);
        bones[a].tail += correction;
        bones[b].tail -= correction;
    }
    Some(())
}

/// One pass of the sheets' links against each link's shared colliders: where a
/// link's segment enters a collider grown by the link's radius, its two tails
/// move along the way out so that the segment's deepest point lands on the
/// surface. With that point the fraction `t` along the link and `push` the
/// move it needs, the position-based projection of the point for two equal
/// masses (Müller et al. 2007, eq. 5) moves the first tail by
/// `push (1 − t) / ((1 − t)² + t²)` and the second by `push t / ((1 − t)² + t²)`,
/// which moves the point by exactly `push`.
pub(super) fn collide_links(
    bones: &mut [Bone],
    links: &[Link],
    colliders: &[ColliderShape],
    collider_indices: &[usize],
) -> Option<()> {
    for link in links {
        let [a, b] = link.bones;
        let shared =
            &collider_indices[link.colliders_start..link.colliders_start + link.colliders_len];
        for &collider_index in shared {
            let collider = colliders[collider_index];
            let Some((along, push)) = collider
                .push_segment(link.radius, bones[a].tail, bones[b].tail)
                .ok()?
            else {
                continue;
            };
            let weight = (1. - along) * (1. - along) + along * along;
            bones[a].tail += push * ((1. - along) / weight);
            bones[b].tail += push * (along / weight);
        }
    }
    Some(())
}

/// Each collider placed in the world through `world` and its node.
pub(super) fn place(
    placed: &mut [ColliderShape],
    colliders: &[Collider],
    nodes: &[Mat4],
    world: Mat4,
) -> Option<()> {
    for ((placed, collider), node) in placed.iter_mut().zip(colliders).zip(nodes) {
        *placed = collider.shape.placed(world * *node);
        if !placed.is_valid() {
            return None;
        }
    }
    Some(())
}

/// `tail` taken onto the bone `length` from `origin` (within `max_angle` of
/// `axis`), then through the collider + cone pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn onto_bone(
    colliders: &[ColliderShape],
    bone_colliders: &[usize],
    radius: f32,
    origin: Vec3,
    axis: Vec3,
    length: f32,
    tail: Vec3,
    previous: Vec3,
    max_angle: Option<f32>,
) -> Option<Vec3> {
    let tail = limit_cone(origin, axis, length, tail, previous, max_angle)?;
    keep_out(
        colliders,
        bone_colliders,
        radius,
        origin,
        axis,
        length,
        tail,
        previous,
        max_angle,
    )
}

/// The collider and cone pass over a tail `length` from `origin`, `radius`
/// thick: `COLLIDER_ROUNDS` times, each collider's Godot push, length restore,
/// and SGL's placement on the circle where the two meet, followed by cone
/// projection when `max_angle` is set so bone length and `max_angle` take
/// precedence when a collider and angle limit conflict (D-248).
#[allow(clippy::too_many_arguments)]
pub(super) fn keep_out(
    colliders: &[ColliderShape],
    bone_colliders: &[usize],
    radius: f32,
    origin: Vec3,
    axis: Vec3,
    length: f32,
    mut tail: Vec3,
    previous: Vec3,
    max_angle: Option<f32>,
) -> Option<Vec3> {
    if !tail.is_finite() || !previous.is_finite() {
        return None;
    }
    if bone_colliders.is_empty() {
        return if max_angle.is_some() {
            limit_cone(origin, axis, length, tail, previous, max_angle)
        } else {
            Some(tail)
        };
    }
    for _ in 0..COLLIDER_ROUNDS {
        for &collider_index in bone_colliders {
            let collider = colliders[collider_index];
            tail = collider.collide(radius, tail);
            tail = limit_length(origin, tail, length)?;
            tail = collider.onto_reach(radius, origin, length, tail, previous);
            if !tail.is_finite() {
                return None;
            }
        }
        if max_angle.is_some() {
            tail = limit_cone(origin, axis, length, tail, previous, max_angle)?;
        }
    }
    tail.is_finite().then_some(tail)
}

/// Projects `tail` onto the sphere of radius `length` around `origin`, clamped
/// within the cone of half-angle `max_angle` around unit `axis`.
///
/// `None` preserves unrestricted `limit_length`. `Some(0.0)` locks to `axis`;
/// `Some(PI)` is unrestricted (using `axis` only if the candidate collapsed to
/// `origin`). For antiparallel candidates, picks the previous valid tangent
/// perpendicular to `axis`, or a deterministic orthonormal vector.
fn limit_cone(
    origin: Vec3,
    axis: Vec3,
    length: f32,
    tail: Vec3,
    previous: Vec3,
    max_angle: Option<f32>,
) -> Option<Vec3> {
    let Some(theta) = max_angle else {
        return limit_length(origin, tail, length);
    };
    let direction = direction(tail - origin)?;
    if theta == 0. || direction == Vec3::ZERO {
        return Some(origin + axis * length);
    }
    if theta >= PI {
        return Some(origin + direction * length);
    }
    let cos_angle = axis.dot(direction);
    let cos_limit = theta.cos();
    if cos_angle >= cos_limit {
        return Some(origin + direction * length);
    }
    let perp = |vec: Vec3| {
        let p = vec - axis * axis.dot(vec);
        if p.length_squared() > 1e-12 {
            p.normalize()
        } else {
            Vec3::ZERO
        }
    };
    let mut tangent = perp(direction);
    if tangent == Vec3::ZERO {
        let prev_dir = self::direction(previous - origin)?;
        if prev_dir != Vec3::ZERO {
            tangent = perp(prev_dir);
        }
    }
    if tangent == Vec3::ZERO {
        tangent = axis.any_orthonormal_vector();
    }
    let projected = (axis * cos_limit + tangent * theta.sin()).normalize();
    Some(origin + projected * length)
}

/// Godot's `limit_length`: `destination` moved along the line from
/// `origin` to `length` from it.
fn limit_length(origin: Vec3, destination: Vec3, length: f32) -> Option<Vec3> {
    Some(origin + direction(destination - origin)? * length)
}
