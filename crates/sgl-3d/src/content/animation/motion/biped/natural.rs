//! Pre-plant and post-plant layers from sgl-tech b3267c7 (Steve Pryde, MIT).
use super::super::{DT, IkWorkspace, MotionRoot, Pose, Quat, Rig, Vec3, signed_angle};
use super::{Body, Gesture, Hand, ease};

/// Sample an idle once at its neutral frame. Add only the difference,
/// leaving gait and action contacts in charge of the lower body.
pub struct IdleOffset {
    origin: Vec3,
    joints: [usize; 14],
    rotations: [Quat; 14],
}
impl IdleOffset {
    pub fn new(body: &Body, reference: &Pose) -> Self {
        let joints = std::array::from_fn(|i| body.joints[i]);
        Self {
            origin: reference.nodes[joints[0]].translation,
            joints,
            rotations: joints.map(|n| reference.nodes[n].rotation),
        }
    }

    pub fn apply(&self, pose: &mut Pose, sample: &Pose, weight: f32) {
        let w = weight.clamp(0., 1.);
        let hips = self.joints[0];
        pose.nodes[hips].translation += (sample.nodes[hips].translation - self.origin) * w;
        for (&id, &q) in self.joints.iter().zip(&self.rotations) {
            let delta = sample.nodes[id].rotation * q.inverse();
            pose.nodes[id].rotation = Quat::IDENTITY.slerp(delta, w) * pose.nodes[id].rotation;
        }
    }
}

/// Retain per actor. Reset on teleport. Run each chosen layer at most
/// once per 60 Hz update. Skip arm filtering during committed attacks.
#[derive(Default)]
pub struct NaturalMotion {
    arms: [Option<[Quat; 3]>; 2],
    stance: f32,
    lead: f32,
    head: Option<[Quat; 2]>,
}
impl NaturalMotion {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn smooth_arm(&mut self, body: &Body, pose: &mut Pose, hand: Hand) {
        let a = hand.arm();
        let joints = [a, a + 1, a + 2].map(|i| body.joints[i]);
        let history = self.arms[usize::from(hand == Hand::Right)]
            .get_or_insert_with(|| joints.map(|i| pose.nodes[i].rotation));
        for (q, i) in history.iter_mut().zip(joints) {
            *q = q.slerp(pose.nodes[i].rotation, 0.42).normalize();
            pose.nodes[i].rotation = *q;
        }
    }
    pub fn release_arms(&mut self) {
        self.arms = [None; 2];
    }

    /// Drive the unladen arm with the opposite thigh.
    pub fn counter_swing(
        body: &Body,
        ik: &mut IkWorkspace,
        rig: &Rig,
        pose: &mut Pose,
        hand: Hand,
        weight: f32,
    ) {
        let thigh = if hand == Hand::Left { 18 } else { 14 };
        let [hip, knee] = [thigh, thigh + 1].map(|i| {
            pose.node_global(rig, body.joints[i], ik)
                .unwrap()
                .w_axis
                .truncate()
        });
        let drive = ((knee.z - hip.z) / body.scale).clamp(-0.25, 0.25) * weight.clamp(0., 1.);
        let a = hand.arm();
        for (id, parent, share) in [(a - 1, 3, 0.19), (a, a - 1, 0.78)] {
            let rotation = pose
                .node_global(rig, body.joints[parent], ik)
                .unwrap()
                .to_scale_rotation_translation()
                .1;
            let q = &mut pose.nodes[body.joints[id]].rotation;
            *q = rotation.inverse() * Quat::from_rotation_x(-drive * share) * rotation * *q;
        }
    }

    /// Anticipate a reach only after both feet have accepted weight.
    pub fn balance(
        &mut self,
        body: &Body,
        ik: &mut IkWorkspace,
        rig: &Rig,
        pose: &mut Pose,
        g: Option<Gesture>,
        standing: bool,
    ) {
        let Some(g) = g else {
            self.stance = 0.;
            return;
        };
        self.stance = (self.stance + if standing { 1. / 18. } else { -1. / 12. }).clamp(0., 1.);
        let w = g.weight * ease(0., 1., self.stance);
        if w > 0. {
            let side = ((g.ahead.x - 0.05) * 3.5).tanh();
            let load = ease(0.16, -0.33, g.ahead.y);
            let shift = Vec3::new(
                0.045 * side,
                -0.012 - 0.024 * load,
                0.016 - 0.054 * g.ahead.z,
            ) * w
                * body.scale;
            body.shift_hips(ik, rig, pose, shift);
        }
    }

    pub fn gaze_lead(&mut self, previous: MotionRoot, root: MotionRoot) -> f32 {
        let spin = (signed_angle(root.yaw - previous.yaw) / DT).clamp(-6., 6.);
        self.lead += 0.20 * ((spin * 0.16).clamp(-0.78, 0.78) - self.lead);
        self.lead
    }

    /// After neck aim and before eye aim. Filter in the rotating body's
    /// frame so even a fast pivot never leaves the head trailing in world space.
    pub fn stabilize_head(
        &mut self,
        body: &Body,
        ik: &mut IkWorkspace,
        rig: &Rig,
        pose: &mut Pose,
        weight: f32,
    ) {
        let neck = pose
            .node_global(rig, body.joints[4], ik)
            .unwrap()
            .to_scale_rotation_translation()
            .1;
        let head = &mut pose.nodes[body.joints[5]].rotation;
        let target = neck * *head;
        let [first, second] = self.head.get_or_insert([target; 2]);
        let gain = 1. - 0.61 * weight.clamp(0., 1.);
        *first = first.slerp(target, gain).normalize();
        *second = second.slerp(*first, gain).normalize();
        *head = neck.inverse() * *second;
    }
}

/// Short uphill probe for an unloaded boot. Recompute from resolved
/// travel each tick. Preserve missing ground at the actual probe.
#[derive(Default)]
pub struct StairClearance([Vec3; 2]);
impl StairClearance {
    pub fn new(
        body: &Body,
        previous: MotionRoot,
        root: MotionRoot,
        contacts: Option<[f32; 2]>,
        mut path: impl FnMut(Vec3) -> f32,
    ) -> Self {
        if let Some(c) = contacts {
            let dir = (root.pos - previous.pos).with_y(0.).normalize_or_zero();
            let rise = path(root.pos + dir * (0.5 * body.scale)) - root.pos.y;
            if rise > 0.10 * body.scale {
                return Self(c.map(|w| dir * (0.14 * body.scale * ease(0.45, 0.05, w))));
            }
        }
        Self::default()
    }
    pub fn height(
        &self,
        side: usize,
        point: Vec3,
        mut floor: impl FnMut(Vec3) -> Option<f32>,
    ) -> Option<f32> {
        let mut y = floor(point)?;
        let ahead = self.0[side];
        if ahead != Vec3::ZERO {
            for i in 1..=7 {
                let offset = ahead * (i as f32 / 7.);
                if let Some(probe) = floor(point + offset) {
                    y = y.max(probe - 1.25 * offset.length());
                }
            }
        }
        Some(y)
    }
}
