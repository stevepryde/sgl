//! Asset-space pose queries and rotation-only constraints.
use super::{Mat4, Pose, Quat, Rig, Vec3, slerp, within};
use glam::{DQuat, Mat3};

/// Reuse across queries and solves. Each call reads the current pose afresh.
#[derive(Default, Clone, Debug)]
pub struct IkWorkspace {
    locals: Vec<Mat4>,
    globals: Vec<Option<Mat4>>,
    walk: Vec<usize>,
}

impl IkWorkspace {
    fn prepare(&mut self, pose: &Pose, rig: &Rig) -> bool {
        if pose.nodes.len() != rig.nodes.len() {
            return false;
        }
        pose.local_matrices(&mut self.locals);
        self.globals.clear();
        self.globals.resize(rig.nodes.len(), None);
        self.walk.clear();
        self.walk.reserve(rig.nodes.len());
        true
    }

    fn global(&mut self, rig: &Rig, node: usize) -> Option<Mat4> {
        let matrix = rig
            .global(node, &self.locals, &mut self.globals, &mut self.walk)
            .ok()?;
        // Rig::global caps a cyclic walk. IK needs an actual parent frame.
        if self.walk.len() == rig.nodes.len() && rig.nodes[*self.walk.last()?].parent.is_some() {
            self.globals.fill(None);
            return None;
        }
        matrix.is_finite().then_some(matrix)
    }

    fn parent_inverse(&mut self, rig: &Rig, node: usize) -> Option<Mat3> {
        let Some(parent) = rig.nodes.get(node)?.parent else {
            return Some(Mat3::IDENTITY);
        };
        let linear = Mat3::from_mat4(self.global(rig, parent)?);
        if linear.determinant() == 0. {
            return None;
        }
        let inverse = linear.inverse();
        inverse.is_finite().then_some(inverse)
    }
}

/// Two segments between three rig nodes. Intervening nodes retain their pose.
#[derive(Clone, Copy, Debug)]
pub struct TwoBoneIk {
    pub root: usize,
    pub mid: usize,
    pub tip: usize,
    /// Fraction of full extension in (0, 1]. Leave some bend to avoid popping.
    pub max_reach: f32,
}

impl TwoBoneIk {
    pub fn new(root: usize, mid: usize, tip: usize) -> Self {
        Self {
            root,
            mid,
            tip,
            max_reach: 0.996,
        }
    }
}

/// One joint's local aim axes, contribution and angular limits in radians
/// relative to its input rotation.
#[derive(Clone, Copy, Debug)]
pub struct LookAtBone {
    pub node: usize,
    pub weight: f32,
    pub forward_local: Vec3,
    pub up_local: Vec3,
    pub max_yaw: f32,
    pub max_pitch: f32,
}

impl Pose {
    /// The posed node's transform in asset space, or None for a malformed path.
    pub fn node_global(&self, rig: &Rig, node: usize, workspace: &mut IkWorkspace) -> Option<Mat4> {
        workspace.prepare(self, rig).then_some(())?;
        workspace.global(rig, node)
    }

    /// Bend toward the pole point and reach toward the target, both in asset
    /// space. Blends the two solved local rotations independently. A degenerate
    /// triangle, invalid path, singular or non-uniform scale from tip to rig
    /// root, or nonpositive weight returns false without changing the pose.
    pub fn solve_two_bone_ik(
        &mut self,
        rig: &Rig,
        chain: TwoBoneIk,
        target_asset: Vec3,
        pole_asset: Vec3,
        weight: f32,
        workspace: &mut IkWorkspace,
    ) -> bool {
        let TwoBoneIk {
            root,
            mid,
            tip,
            max_reach,
        } = chain;
        let valid_inputs = weight.is_finite()
            && weight > 0.
            && target_asset.is_finite()
            && pole_asset.is_finite()
            && max_reach > 0.
            && max_reach <= 1.;
        if !valid_inputs
            || root == mid
            || mid == tip
            || !within(rig, mid, root)
            || !within(rig, tip, mid)
            || !workspace.prepare(self, rig)
        {
            return false;
        }
        let Some((upper, lower)) =
            self.limb_rotations(rig, chain, target_asset, pole_asset, workspace)
        else {
            return false;
        };
        let weight = weight.min(1.);
        self.nodes[root].rotation = slerp(self.nodes[root].rotation, upper, weight);
        self.nodes[mid].rotation = slerp(self.nodes[mid].rotation, lower, weight);
        true
    }

    fn limb_rotations(
        &self,
        rig: &Rig,
        chain: TwoBoneIk,
        target: Vec3,
        pole: Vec3,
        ws: &mut IkWorkspace,
    ) -> Option<(Quat, Quat)> {
        let TwoBoneIk {
            root,
            mid,
            tip,
            max_reach,
        } = chain;
        // The first query after prepare walks the entire path to the rig root.
        // The cosine law needs lengths to stay fixed as both joints turn.
        let end = ws.global(rig, tip)?.w_axis.truncate();
        for &node in &ws.walk {
            let scale = self.nodes[node].scale.abs();
            let largest = scale.max_element();
            if largest == 0. || largest - scale.min_element() > largest * 1e-5 {
                return None;
            }
        }
        let start = ws.global(rig, root)?.w_axis.truncate();
        let elbow = ws.global(rig, mid)?.w_axis.truncate();
        let axis = (target - start).try_normalize()?;
        let a = elbow.distance(start);
        let b = end.distance(elbow);
        let min = (a - b).abs();
        let max = (a + b) * max_reach;
        if !max.is_finite() || max < min || a <= 0. || b <= 0. {
            return None;
        }
        let distance = target.distance(start).clamp(min, max);
        // Project the upper segment onto the reach axis by the cosine law.
        let along = ((a - b) * (a + b) + distance * distance) / (2. * distance);
        let height = (a * a - along * along).max(0.).sqrt();
        // A mathematically collinear pole can leave a tiny perpendicular
        // after rounding. Do not let its sign flip the bend plane.
        let side = |v: Vec3| {
            let normal = axis.cross(v.try_normalize()?);
            if normal.length_squared() <= f32::EPSILON * f32::EPSILON {
                return None;
            }
            normal.cross(axis).try_normalize()
        };
        let bend = side(pole - start)
            .or_else(|| side(elbow - start))
            .unwrap_or_else(|| axis.any_orthonormal_vector());
        let upper = axis * along + bend * height;
        let lower = axis * distance - upper;

        // Compose the fully solved root in scratch so the elbow sees its
        // new parent frame, including any intervening twist nodes.
        let parent = ws.parent_inverse(rig, root)?;
        let mut solved = self.nodes[root];
        solved.rotation = turn(parent * (elbow - start), parent * upper, solved.rotation)?;
        ws.locals[root] = solved.matrix();
        ws.globals.fill(None);
        let elbow = ws.global(rig, mid)?.w_axis.truncate();
        let end = ws.global(rig, tip)?.w_axis.truncate();
        let parent = ws.parent_inverse(rig, mid)?;
        let mid_rotation = turn(
            parent * (end - elbow),
            parent * lower,
            self.nodes[mid].rotation,
        )?;
        Some((solved.rotation, mid_rotation))
    }

    /// Aim in slice order (parent first). Each joint sees the preceding
    /// joints' weighted turns. Invalid, zero-weight and coincident joints
    /// are skipped. Weight scales the limited yaw and pitch independently.
    /// A target directly behind selects positive yaw. Returns whether any
    /// joint was solved.
    pub fn solve_look_at(
        &mut self,
        rig: &Rig,
        chain: &[LookAtBone],
        target_asset: Vec3,
        weight: f32,
        workspace: &mut IkWorkspace,
    ) -> bool {
        if !target_asset.is_finite()
            || !weight.is_finite()
            || weight <= 0.
            || !workspace.prepare(self, rig)
        {
            return false;
        }
        let mut solved = false;
        for bone in chain {
            let Some(rotation) = self.aim(rig, bone, target_asset, weight, workspace) else {
                continue;
            };
            self.nodes[bone.node].rotation = rotation;
            workspace.locals[bone.node] = self.nodes[bone.node].matrix();
            workspace.globals.fill(None);
            solved = true;
        }
        solved
    }

    fn aim(
        &self,
        rig: &Rig,
        bone: &LookAtBone,
        target: Vec3,
        weight: f32,
        ws: &mut IkWorkspace,
    ) -> Option<Quat> {
        let LookAtBone {
            node,
            forward_local,
            up_local,
            max_yaw,
            max_pitch,
            ..
        } = *bone;
        if !bone.weight.is_finite()
            || bone.weight <= 0.
            || !max_yaw.is_finite()
            || !max_pitch.is_finite()
            || max_yaw < 0.
            || max_pitch < 0.
        {
            return None;
        }
        let origin = ws.global(rig, node)?.w_axis.truncate();
        let rotation = self.nodes[node].rotation;
        let direction = rotation.conjugate()
            * (ws.parent_inverse(rig, node)? * (target - origin)).try_normalize()?;
        let forward = forward_local.try_normalize()?;
        let right = up_local.cross(forward).try_normalize()?;
        let up = forward.cross(right);
        let x = direction.dot(right);
        let z = direction.dot(forward);
        let horizontal = x.hypot(z);
        // Straight up or down has no yaw.
        let yaw = if horizontal <= f32::EPSILON {
            0.
        } else if z < 0. && x.abs() <= f32::EPSILON * horizontal {
            // Roundoff or a signed zero must not choose the side at the seam.
            std::f32::consts::PI
        } else {
            x.atan2(z)
        }
        .clamp(-max_yaw, max_yaw);
        let pitch = direction
            .dot(up)
            .atan2(horizontal)
            .clamp(-max_pitch, max_pitch);
        let weight = (bone.weight * weight).min(1.);
        let result = (rotation
            * Quat::from_axis_angle(up, yaw * weight)
            * Quat::from_axis_angle(right, -pitch * weight))
        .normalize();
        result.is_finite().then_some(result)
    }
}

fn turn(from: Vec3, to: Vec3, rotation: Quat) -> Option<Quat> {
    // A nearly opposite pair can lose the turn axis to f32 cancellation.
    // Below the input precision, choose a stable perpendicular for the half-turn.
    let from = from.as_dvec3().try_normalize()?;
    let to = to.as_dvec3().try_normalize()?;
    let cross = from.cross(to);
    let dot = from.dot(to);
    let arc = if dot < 0. && cross.length() <= f64::from(f32::EPSILON) {
        DQuat::from_vec4(from.any_orthonormal_vector().extend(0.))
    } else {
        DQuat::from_vec4(cross.extend(1. + dot)).normalize()
    };
    let result = (arc.as_quat() * rotation).normalize();
    result.is_finite().then_some(result)
}
