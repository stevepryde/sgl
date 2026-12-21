//! The same rig maps authored motion into poses for baking and playback.
use super::{DT, IkWorkspace, MotionError, MotionFoot, Pose, Quat, Rig, Vec3, axis, within};
use glam::Mat4;

pub(super) struct Binding {
    pub joints: Vec<usize>,
    pub nodes: usize,
    to_parent: Mat4,
    parent_rotation: Quat,
}

pub(super) struct Observation {
    pub ankles: [Vec3; 2],
    pub hip: Vec3,
    rotations: [Quat; 3],
}

impl Binding {
    pub fn new(
        rig: &Rig,
        joints: &[usize],
        feet: [MotionFoot; 2],
        rest: &Pose,
        workspace: &mut IkWorkspace,
    ) -> Result<Self, MotionError> {
        if joints.is_empty() || joints.len() > rig.nodes.len() {
            return Err(MotionError::InvalidRig);
        }
        let hips = joints[0];
        for (i, &node) in joints.iter().enumerate() {
            if node >= rig.nodes.len() || joints[..i].contains(&node) || !within(rig, node, hips) {
                return Err(MotionError::InvalidRig);
            }
        }
        for foot in feet {
            foot.validate(rig, joints)?;
        }
        let [a, b] = feet.map(|f| f.leg);
        if within(rig, a.root, b.root) || within(rig, b.root, a.root) {
            return Err(MotionError::InvalidRig);
        }
        let to_parent = match rig.nodes[hips].parent {
            Some(i) => rest
                .node_global(rig, i, workspace)
                .ok_or(MotionError::InvalidRig)?
                .inverse(),
            None => Mat4::IDENTITY,
        };
        if !to_parent.is_finite() {
            return Err(MotionError::InvalidRig);
        }
        Ok(Self {
            joints: joints.to_vec(),
            nodes: rig.nodes.len(),
            to_parent,
            parent_rotation: to_parent.to_scale_rotation_translation().1,
        })
    }

    pub fn write_pose(
        &self,
        pose: &mut Pose,
        rig: &Rig,
        hip: Vec3,
        rotations: impl Iterator<Item = Quat>,
    ) {
        pose.set_rest(rig);
        for (&i, q) in self.joints.iter().zip(rotations) {
            pose.nodes[i].rotation = q;
        }
        let node = &mut pose.nodes[self.joints[0]];
        node.translation = self.to_parent.transform_point3(hip);
        node.rotation = self.parent_rotation * node.rotation;
    }

    pub fn shift_pelvis(&self, pose: &mut Pose, offset: Vec3) {
        pose.nodes[self.joints[0]].translation += self.to_parent.transform_vector3(offset);
    }

    pub fn observe(
        &self,
        pose: &Pose,
        rig: &Rig,
        hip: Vec3,
        feet: [MotionFoot; 2],
        workspace: &mut IkWorkspace,
    ) -> Result<Observation, MotionError> {
        let mut ankles = [Vec3::ZERO; 2];
        for (ankle, foot) in ankles.iter_mut().zip(feet) {
            *ankle = pose
                .node_global(rig, foot.leg.tip, workspace)
                .ok_or(MotionError::InvalidRig)?
                .w_axis
                .truncate();
        }
        let rotations =
            [self.joints[0], feet[0].leg.mid, feet[1].leg.mid].map(|i| pose.nodes[i].rotation);
        Ok(Observation {
            ankles,
            hip,
            rotations,
        })
    }

    pub fn rates(&self, prev: &Observation, now: &Observation, feet: [MotionFoot; 2]) -> [f32; 3] {
        std::array::from_fn(|j| {
            let rate = axis(now.rotations[j] * prev.rotations[j].inverse());
            if j == 0 {
                (self.parent_rotation.inverse() * rate).y / DT
            } else {
                rate.dot(feet[j - 1].knee_axis) / DT
            }
        })
    }
}
