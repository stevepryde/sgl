//! Paired boot clearance and the lateral constraint on each IK circle.
use super::{Feet, Goal, Landing, Quat, Vec3};

// Allow a small inward bend relative to the hip, in shoe half-widths.
const INWARD: f32 = 0.32;

pub(super) fn knee_crosses(goal: &Goal, half_width: f32) -> bool {
    (goal.knee - goal.hip).dot(goal.outward) < -INWARD * half_width
}

// Restrict the bend direction on the IK circle without changing
// bone lengths or moving the ankle. Keep the knee near its own hip
// laterally, allowing a small amount of inward bend.
pub(super) fn bend(goal: &Goal, axis: Vec3, reach: f32, bend: Vec3, half_width: f32) -> Vec3 {
    let direction = bend - axis * bend.dot(axis);
    if goal.outward == Vec3::ZERO || reach < 1e-6 {
        return direction;
    }
    let a = goal.hip.distance_squared(goal.knee);
    let b = goal.authored_ankle.distance_squared(goal.knee);
    let along = (a - b + reach * reach) / (2. * reach);
    let height = (a - along * along).max(0.).sqrt();
    let side = goal.outward;
    let lateral = side - axis * axis.dot(side);
    let room = height * lateral.length();
    if room < 1e-5 {
        return direction;
    }
    let normal = lateral.normalize();
    let limit = ((-INWARD * half_width - along * axis.dot(side)) / room).clamp(-1., 1.);
    if direction.normalize_or_zero().dot(normal) >= limit {
        return direction;
    }
    let tangent = (direction - normal * direction.dot(normal)).normalize_or_zero();
    normal * limit + tangent * (1. - limit * limit).sqrt()
}

pub(super) fn separate(
    feet: &mut Feet,
    left: &mut Landing,
    right: &mut Landing,
    contacts: [f32; 2],
    yaw: Quat,
) {
    // Work in the turning pelvis frame, independent of rig handedness.
    let pelvis = (left.goal.hip - right.goal.hip)
        .with_y(0.)
        .normalize_or_zero();
    if pelvis == Vec3::ZERO {
        return;
    }
    // Follow a little of the stance angle so an extended stride can
    // pass beside the other boot, without following a crossed ankle.
    let between =
        left.goal.ankle - right.goal.ankle + yaw.inverse() * (left.horizontal - right.horizontal);
    let across = (pelvis + between.with_y(0.).normalize_or_zero() * 0.12).normalize_or_zero();
    let mid = (left.goal.hip + right.goal.hip) * 0.5;
    // Measure the inner edge of each boot, including the toe after
    // rotation. Prefer the more strongly supported anchor.
    let mut gap = [0.; 2];
    for (i, landing) in [&*left, &*right].into_iter().enumerate() {
        let foot = feet.binding[i];
        let side = if i == 0 { across } else { -across };
        let boot = landing.goal.rotation * foot.ankle_from_shoe;
        let side_edge = foot.half_width * side.dot(boot * Vec3::X).abs();
        let mut radius = 1.25 * foot.half_width;
        for point in foot.sole {
            radius = radius.max(side_edge - side.dot(boot * point));
        }
        let pos = landing.goal.ankle + yaw.inverse() * landing.horizontal;
        gap[i] = side.dot(pos - mid) - radius;
    }
    let needed = (-gap[0] - gap[1]).max(0.);
    // Recorded support is invalid when this foot has no ground.
    let load = |landing: &Landing, score: f32| if landing.support.is_some() { score } else { 0. };
    let share = (0.5 + (load(right, contacts[1]) - load(left, contacts[0])) * 1.5).clamp(0., 1.);
    let allowance = left.goal.hip.distance(right.goal.hip) * 0.85;
    let plane = (gap[0] + share * needed).clamp(-allowance, allowance);
    for (i, landing) in [left, right].into_iter().enumerate() {
        let side = if i == 0 { across } else { -across };
        let shift = ((if i == 0 { plane } else { -plane }) - gap[i]).max(0.);
        let push = yaw * (side * shift);
        landing.horizontal += push;
        if feet.plants[i].held {
            feet.plants[i].anchor += push;
        }
        landing.goal.outward = if i == 0 { pelvis } else { -pelvis };
    }
}

// Both boots can finish a pivot on the same side of the body. Settle
// weight over the stance, leaving both world anchors where they landed.
pub(super) fn balance(feet: &Feet, goals: &[Option<Goal>; 2], moving: f32) -> Vec3 {
    let [Some(a), Some(b)] = goals else {
        return Vec3::ZERO;
    };
    if moving >= 1. || !feet.plants.iter().all(|p| p.held) {
        return Vec3::ZERO;
    }
    let side = a.outward;
    let center = (a.hip + b.hip) * 0.5;
    let l = side.dot(a.ankle - center);
    let r = side.dot(b.ankle - center);
    let margin = 0.25 * (l - r).max(0.);
    let shift = (l - margin).min(0.) + (r + margin).max(0.);
    side * shift * ((1. - moving) * feet.adaptation.orientation)
}
