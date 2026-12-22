//! Post-contact carry adapted from sgl-tech b3267c7 (Steve Pryde, MIT).
use super::super::{IkWorkspace, Pose, Quat, Rig, TwoBoneIk, Vec3};
use super::{Body, Gesture, Grip, GripMode, ease};

/// +X is the performer's left in a +Z forward model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
}
impl Hand {
    pub(super) fn sign(self) -> f32 {
        if self == Self::Left { 1. } else { -1. }
    }
    pub(super) fn arm(self) -> usize {
        if self == Self::Left { 7 } else { 11 }
    }
    pub fn other(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

/// The item's +Y axis runs from butt to tip. Dimensions are in metres.
/// The socket may be an attachment transform, no extra rig node required.
#[derive(Clone, Copy, Debug)]
pub struct Equipment {
    pub hand: Hand,
    pub wrist_from_item: Quat,
    /// Length below the primary wrist along -Y.
    pub below: f32,
    /// Lateral clearance from the torso centre, including clothing and item radius.
    pub clearance: f32,
    /// Extra space between the shaft and the leg, including item radius.
    pub leg_clearance: f32,
    /// Additional reach for a socket inset into the palm.
    pub inset: f32,
    /// Pitch away from upright at rest, in radians.
    pub pitch: f32,
    /// Second grip relative to the primary wrist in item axes.
    pub support: Option<Vec3>,
}

impl Equipment {
    pub fn new(hand: Hand, wrist_from_item: Quat, below: f32, radius: f32) -> Self {
        Self {
            hand,
            wrist_from_item,
            below,
            clearance: 0.20 + radius,
            leg_clearance: 0.10 + radius,
            inset: 0.,
            pitch: 0.15,
            support: None,
        }
    }
}

/// Inputs to one carry solve. Follow a sampled arm during aimed actions.
/// Set momentum to zero while following a trained grip track.
#[derive(Clone, Copy)]
pub struct CarryInput {
    pub item: Equipment,
    pub run: f32,
    pub follow: f32,
    pub momentum: f32,
    pub grip: Option<Grip>,
    /// Pass the same faded gesture as the reaching arm, mirrored for a left-hand item.
    pub gesture: Option<Gesture>,
    pub stepping: bool,
}

#[derive(Default)]
pub struct Carry {
    run: f32,
    lag: Option<Vec3>,
    response: f32,
}

impl Carry {
    pub fn response(&self) -> f32 {
        self.response
    }

    /// Call after planting, before accessory springs. Use a stable grip
    /// pose to seed elbow roll, independent of the locomotion donor.
    /// A failed second grip returns false with the primary grip intact.
    pub fn solve(
        &mut self,
        body: &Body,
        ik: &mut IkWorkspace,
        rig: &Rig,
        pose: &mut Pose,
        reference: &Pose,
        input: CarryInput,
    ) -> bool {
        let item = input.item;
        let hand = item.hand;
        let side = hand.sign();
        let a = hand.arm();
        let leg = if hand == Hand::Left { 14 } else { 18 };
        let bones = body.joints;
        if !item.wrist_from_item.is_normalized()
            || !item.below.is_finite()
            || item.below < 0.
            || item.leg_clearance < 0.
            || item.clearance < 0.
        {
            return false;
        }
        let mut joint = |i: usize| pose.node_global(rig, bones[i], ik).unwrap();
        let hips = joint(0);
        let chest = joint(3);
        let shoulder = joint(a).w_axis.truncate();
        let wrist_pose = joint(a + 2);
        let wrist = wrist_pose.w_axis.truncate();
        let [knee, ankle, toe] = [leg + 1, leg + 2, leg + 3].map(|i| joint(i).w_axis.truncate());
        let hip = hips.w_axis.truncate();
        // Calibrate model lateral against each rest frame, even if bone axes differ.
        let lateral =
            |m: glam::Mat4, i: usize| m.transform_vector3(body.bind[i].inverse() * Vec3::X);
        let out = ((lateral(chest, 3) + lateral(hips, 0)) * side)
            .with_y(0.)
            .normalize_or(Vec3::X * side);
        let forward = Vec3::Y.cross(out) * -side;
        let swing = (wrist - shoulder).dot(forward);
        let scale = body.arm_scale;
        self.run += (input.run.clamp(0., 1.) - self.run) * 0.15;
        let run = ease(0., 1., self.run);
        let follow = input.follow.clamp(0., 1.);
        let floor = item.below + 0.112 * body.scale - shoulder.y;
        let mut reach = 0.155 * scale + 0.5 * swing;
        let mut height = (-0.245 * scale + 0.05 * run * scale + 0.08 * swing).max(floor + 0.01);
        let mut pitch = item.pitch + 0.42 * run + 0.62 * swing / scale;
        let mut clearance = item
            .clearance
            .max((knee - hip).dot(out) + item.leg_clearance);
        let mut pole = out * 0.85 - forward - Vec3::Y * 0.5;
        if follow > 0. {
            let axis = wrist_pose.transform_vector3(item.wrist_from_item * Vec3::Y);
            reach += (swing - reach) * follow;
            height += ((wrist.y - shoulder.y).max(floor) - height) * follow;
            pitch += (axis.dot(forward).atan2(axis.y) - pitch) * follow;
            clearance += 0.055 * scale * follow;
        }
        let raised = (wrist.y - shoulder.y + 0.25 * scale).clamp(-0.23 * scale, 0.13 * scale);
        let target = Vec3::new(swing, raised, run);
        let lag = self.lag.get_or_insert(target);
        *lag = lag.lerp(target, 0.18);
        self.response += (input.momentum.clamp(0., 1.) * (1. - follow) - self.response) * 0.23;
        reach += self.response * (0.21 * swing + 0.33 * (swing - lag.x) - 0.075 * run * scale);
        height = (height
            + self.response * (0.52 * raised - 0.026 * run * scale + 0.24 * (raised - lag.y)))
            .max(floor);
        pitch += self.response * (1.15 * (lag.x - swing) / scale + 0.13 * (lag.z - run));
        if let Some(g) = input.grip {
            let w = g.weight.clamp(0., 1.);
            reach += (g.reach - reach) * w;
            match g.mode {
                GripMode::Absolute => {
                    pitch = pitch * (1. - w) + g.pitch;
                    height += (g.height - height) * w;
                    let (s, c) = pitch.sin_cos();
                    let axis = Vec3::Y * c + forward * s;
                    let palm = forward * c - Vec3::Y * s;
                    pole = pole.lerp(out * 0.7 - axis - palm, w);
                    clearance = clearance.max(item.clearance + 0.095 * w * scale);
                }
                GripMode::Relative => {
                    pitch += (g.pitch - pitch) * w;
                    height += g.height * w;
                    pole += Vec3::Y * 0.9 * w;
                }
            }
        }
        if let Some(g) = input.gesture {
            // The network's second hand is always the counterbalance,
            // including when the whole performance is mirrored.
            let goal = g.right_hand;
            reach += g.weight * (goal.z - reach).clamp(-0.10 * scale, 0.12 * scale);
            height += g.weight * (goal.y - height).clamp(0., 0.19 * scale);
            if input.stepping {
                height += (floor + 0.08 * scale - height).max(0.) * g.weight;
            }
            pitch += g.weight * (goal.z * 0.5 / scale).clamp(-0.13, 0.20);
        }
        // Leave space across the chest for the supporting forearm.
        if item.support.is_some() {
            reach = reach.max(0.21 * scale);
        }
        let target = shoulder
            + forward * reach
            + Vec3::Y * height
            + out * (clearance + item.inset - (shoulder - hip).dot(out));
        let arm = TwoBoneIk::new(bones[a], bones[a + 1], bones[a + 2]);
        let original = [pose.nodes[arm.root].rotation, pose.nodes[arm.mid].rotation];
        for i in [arm.root, arm.mid] {
            pose.nodes[i].rotation = reference.nodes[i].rotation;
        }
        if !pose.solve_two_bone_ik(rig, arm, target, shoulder + pole, 1., ik) {
            [pose.nodes[arm.root].rotation, pose.nodes[arm.mid].rotation] = original;
            return false;
        }
        let lower = pose
            .node_global(rig, arm.mid, ik)
            .unwrap()
            .to_scale_rotation_translation()
            .1;
        let wrist = pose
            .node_global(rig, arm.tip, ik)
            .unwrap()
            .w_axis
            .truncate();
        let mut aim =
            Quat::from_rotation_y(forward.x.atan2(forward.z)) * Quat::from_rotation_x(pitch);
        let mut tilt = 0.065 + 0.07 * follow;
        for point in [ankle, toe] {
            let delta = point - wrist;
            let depth = delta.dot(aim * Vec3::NEG_Y);
            if depth > item.below + item.leg_clearance {
                continue;
            }
            let slope = (delta.dot(out) + item.leg_clearance + 0.005) / depth.max(0.25);
            tilt = tilt.max(slope * ease(0., 0.35, depth));
        }
        aim *= Quat::from_rotation_z(side * tilt.min(0.34));
        let axis = body.offsets[a + 2].normalize();
        let forearm = aim.inverse() * (lower * axis);
        let twist = forearm.x.atan2(forearm.z).clamp(-0.6, 0.6);
        aim *= Quat::from_rotation_y(twist);
        pose.nodes[arm.tip].rotation = lower.inverse() * aim * item.wrist_from_item.inverse();
        let Some(offset) = item.support else {
            return true;
        };
        let i = hand.other().arm();
        let free = TwoBoneIk::new(bones[i], bones[i + 1], bones[i + 2]);
        let mut point = |n: usize| {
            pose.node_global(rig, bones[n], ik)
                .unwrap()
                .w_axis
                .truncate()
        };
        let span = aim * offset;
        let bounds = |i: usize, limit: f32| {
            let upper = body.offsets[i + 1].length();
            let lower = body.offsets[i + 2].length();
            [(upper - lower).abs() + 0.0001, (upper + lower) * limit]
        };
        // The other shoulder defines a second reach volume in primary-wrist space.
        let center = point(i) - span;
        let primary = bounds(a, arm.max_reach);
        let secondary = bounds(i, 0.97);
        // The reach correction can undo the ankle tilt. Raise the item
        // just enough to clear the legs and re-fit both grips together.
        let legs = [[14, 15, 16, 17], [18, 19, 20, 21]].map(|leg| leg.map(&mut point));
        let down = aim * Vec3::NEG_Y;
        let mut target = wrist;
        let mut attempts = 0;
        let grip = loop {
            let Some(grip) = shared_grip(target, shoulder, center, forward, primary, secondary)
            else {
                return false;
            };
            let mut gap = f32::INFINITY;
            for leg in legs {
                for pair in leg.windows(2) {
                    gap = gap.min(leg_gap(pair[0] - grip, pair[1] - grip, down, item.below));
                }
            }
            if gap >= item.leg_clearance {
                break grip;
            }
            // Bounded retries for conflicting constraints. Keep the primary
            // hand in its original carry when no safe second grip is found.
            if attempts == 5 {
                return false;
            }
            target = grip + (Vec3::Y * 2. + forward) * (item.leg_clearance - gap + 0.001);
            attempts += 1;
        };
        let saved = [pose.nodes[arm.root].rotation, pose.nodes[arm.mid].rotation];
        if !pose.solve_two_bone_ik(rig, arm, grip, shoulder + pole, 1., ik) {
            return false;
        }
        if !pose.solve_two_bone_ik(rig, free, grip + span, hip - out - forward, 1., ik) {
            [pose.nodes[arm.root].rotation, pose.nodes[arm.mid].rotation] = saved;
            return false;
        }
        let lower = pose
            .node_global(rig, arm.mid, ik)
            .unwrap()
            .to_scale_rotation_translation()
            .1;
        pose.nodes[arm.tip].rotation = lower.inverse() * aim * item.wrist_from_item.inverse();
        true
    }
}

// IK silently shortens overextended reaches and lengthens overfolded
// reaches. Move both grips together before either arm gets clamped.
fn shared_grip(
    wrist: Vec3,
    shoulder: Vec3,
    center: Vec3,
    forward: Vec3,
    [near, far]: [f32; 2],
    [min, max]: [f32; 2],
) -> Option<Vec3> {
    if !center.is_finite() || min > max || near > far {
        return None;
    }
    let wrist = shoulder + (wrist - shoulder).clamp_length_max(far);
    let delta = wrist - center;
    let radius = delta.length().clamp(min, max);
    let grip = center + delta.normalize_or(forward) * radius;
    let reach = grip.distance(shoulder);
    if (near..=far).contains(&reach) {
        return Some(grip);
    }
    // Both limits are active. Pick the closest point on the intersection
    // circle, favouring the front if the goal lies on the centre line.
    let primary = reach.clamp(near, far);
    let axis = center - shoulder;
    let d = axis.length();
    if d <= f32::EPSILON || d > primary + radius || d < (primary - radius).abs() {
        return None;
    }
    let axis = axis / d;
    let x = (primary * primary - radius * radius + d * d) / (2. * d);
    let r = (primary * primary - x * x).max(0.).sqrt();
    let front = forward
        .reject_from_normalized(axis)
        .normalize_or(axis.any_orthonormal_vector());
    let side = (wrist - shoulder)
        .reject_from_normalized(axis)
        .normalize_or(front);
    Some(shoulder + axis * x + side * r)
}

// Closest approach of a leg segment to the shaft below the wrist.
// Project onto the infinite shaft first, then constrain to its endpoints.
fn leg_gap(from: Vec3, to: Vec3, down: Vec3, below: f32) -> f32 {
    let leg = to - from;
    let across = leg.reject_from_normalized(down);
    let t = (-from.dot(across) / across.length_squared().max(1e-12)).clamp(0., 1.);
    let depth = (from + leg * t).dot(down).clamp(0., below);
    let v = down * depth - from;
    let along = (v.dot(leg) / leg.length_squared().max(1e-12)).clamp(0., 1.);
    v.distance(leg * along)
}
