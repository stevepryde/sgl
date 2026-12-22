//! Pre-contact layers adapted from sgl-tech 2373218 (Steve Pryde, MIT).
use super::super::{IkWorkspace, Pose, Quat, Rig, TwoBoneIk, Vec3};
use super::{Body, Gesture, Hand, ease};

impl Body {
    pub fn shift_hips(&self, ik: &mut IkWorkspace, rig: &Rig, pose: &mut Pose, shift: Vec3) {
        let hips = self.joints[0];
        let offset = match rig.nodes[hips].parent {
            Some(i) => pose
                .node_global(rig, i, ik)
                .unwrap()
                .inverse()
                .transform_vector3(shift),
            None => shift,
        };
        pose.nodes[hips].translation += offset;
    }

    // Keep the generated stride and swing height. Fold the legs around
    // their current ankles before SGL settles them on the actual ground.
    pub fn crouch(
        &self,
        ik: &mut IkWorkspace,
        rig: &Rig,
        pose: &mut Pose,
        amount: f32,
        speed: f32,
    ) {
        let w = amount.clamp(0., 1.);
        if w < 0.001 {
            return;
        }
        let moving = ease(0., 0.5, speed);
        let shift =
            Vec3::new(0., -0.234 + 0.038 * moving, -0.117 + 0.036 * moving) * w * self.scale;
        let boots = self.feet;
        let targets = boots.map(|foot| {
            let knee = pose.node_global(rig, foot.leg.mid, ik).unwrap();
            let ankle = pose.node_global(rig, foot.leg.tip, ik).unwrap();
            (
                knee.w_axis.truncate(),
                ankle.to_scale_rotation_translation(),
            )
        });
        self.shift_hips(ik, rig, pose, shift);
        for (side, (foot, (knee, (_, rotation, ankle)))) in
            boots.into_iter().zip(targets).enumerate()
        {
            let leg = foot.leg;
            let outward = if side == 0 { 0.048 } else { -0.048 };
            let pole = knee + shift * 0.5 + Vec3::new(outward, 0., 0.21) * w * self.scale;
            pose.solve_two_bone_ik(rig, leg, ankle, pole, 1., ik);
            let shin = pose
                .node_global(rig, leg.mid, ik)
                .unwrap()
                .to_scale_rotation_translation()
                .1;
            pose.nodes[leg.tip].rotation = shin.inverse() * rotation;
        }
        // Balance over the balls of the feet. Let the neck counter the
        // forward lean as the knees rise.
        for (i, pitch) in [(1, 0.20), (2, 0.16), (3, 0.09), (4, -0.24), (5, -0.12)] {
            let q = &mut pose.nodes[self.joints[i]].rotation;
            *q = Quat::from_rotation_x(pitch * w) * *q;
        }
    }

    /// Distribute the gesture through the torso and selected arm. The caller
    /// may constrain the shoulder-relative destination against equipment.
    /// Returns the requested reach in metres after applying that constraint.
    pub fn reach(
        &self,
        ik: &mut IkWorkspace,
        rig: &Rig,
        pose: &mut Pose,
        hand: Hand,
        g: Gesture,
        limit: impl FnOnce(&Pose, &mut IkWorkspace, Vec3, Vec3) -> Vec3,
    ) -> f32 {
        let w = g.weight.clamp(0., 1.);
        // Share the turn over the spine, retaining the underlying gait.
        // Let her lean into a far reach and come back over the feet.
        let lean = Vec3::new(
            0.25 * (g.hand.z - 0.14),
            0.54 * (g.hand.x - 0.10),
            -0.32 * g.hand.x,
        );
        let turn = (g.chest * 0.72 + lean)
            .clamp(Vec3::new(-0.23, -0.39, -0.17), Vec3::new(0.26, 0.39, 0.17));
        for (i, part) in [(1, 0.20), (2, 0.38), (3, 0.42)] {
            let q = &mut pose.nodes[self.joints[i]].rotation;
            *q = (Quat::from_scaled_axis(turn * (w * part)) * *q).normalize();
        }
        let a = hand.arm();
        let sign = hand.sign();
        let lift = ease(-0.21, 0.31, g.hand.y);
        let collar = &mut pose.nodes[self.joints[a - 1]].rotation;
        *collar =
            Quat::from_scaled_axis(Vec3::new(0., -sign * 0.36 * g.hand.z, sign * 0.26 * lift) * w)
                * *collar;
        let mut arm = TwoBoneIk::new(self.joints[a], self.joints[a + 1], self.joints[a + 2]);
        arm.max_reach = 0.96;
        let shoulder = pose
            .node_global(rig, arm.root, ik)
            .unwrap()
            .w_axis
            .truncate();
        // Keep the glove in front when crossing the centreline. Transport a
        // comfortable bend plane with the reach, then bias it with the
        // generated elbow. The pole cannot flip at extension.
        let reach = limit(pose, ik, shoulder, g.hand);
        let axis = reach.normalize_or(Vec3::Z);
        let neutral = Quat::from_rotation_arc(Vec3::Z, axis) * Vec3::new(0.7 * sign, -0.72, 0.);
        let bias = g.elbow - axis * axis.dot(g.elbow);
        let pole = neutral + bias.clamp_length_max(0.19) * 3.7;
        let original = [arm.root, arm.mid].map(|n| pose.nodes[n].rotation);
        for n in [arm.root, arm.mid] {
            pose.nodes[n].rotation = rig.nodes[n].rest.rotation;
        }
        let reach = if reach.length_squared() > 1e-8 {
            reach
        } else {
            Vec3::Z * 0.18 * self.arm_scale
        };
        pose.solve_two_bone_ik(
            rig,
            arm,
            shoulder + reach.clamp_length(0.18 * self.arm_scale, 0.40 * self.arm_scale),
            shoulder + pole,
            1.,
            ik,
        );
        for (n, start) in [arm.root, arm.mid].into_iter().zip(original) {
            let q = &mut pose.nodes[n].rotation;
            *q = start.slerp(*q, w).normalize();
        }
        let wrist = &mut pose.nodes[arm.tip].rotation;
        *wrist = wrist
            .slerp(Quat::from_scaled_axis(g.wrist.clamp_length_max(0.85)), w)
            .normalize();
        reach.length()
    }
}
