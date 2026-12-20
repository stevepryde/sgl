//! Option E, extracted from sgl-tech ab71397, src/bin/motion_compare
//! (MIT, Copyright (c) 2026 Steve Pryde). The fixed clock, search cadence,
//! arithmetic order and distinction between solved and unsolved poses matter.
use super::{IkWorkspace, Mat4, Pose, Quat, Rig, TwoBoneIk, Vec3, within};
use std::f32::consts::{PI, TAU};
use std::fmt;

mod blend;
mod database;
mod ground;
use blend::Blend;
pub use database::MotionDatabase;
pub use ground::MotionFoot;
use ground::Plant;
#[cfg(test)]
mod tests;

const DT: f32 = 1. / 60.;
const PERIOD: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionError {
    InvalidDatabase,
    InvalidRig,
    InvalidInput,
}

impl fmt::Display for MotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidDatabase => "invalid motion data, take boundaries or search horizon",
            Self::InvalidRig => "incompatible motion joint mapping, leg chains or pose",
            Self::InvalidInput => "invalid trajectory or pose observation",
        })
    }
}
impl std::error::Error for MotionError {}

/// World position in metres and heading about +Y in radians. Zero faces +Z.
#[derive(Clone, Copy, Default, Debug)]
pub struct MotionRoot {
    pub pos: Vec3,
    pub yaw: f32,
}
impl MotionRoot {
    pub fn rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw)
    }

    fn relative(self, other: Self) -> Self {
        Self {
            pos: self.rotation().inverse() * (other.pos - self.pos),
            yaw: other.yaw - self.yaw,
        }
    }
    fn finite(self) -> bool {
        self.pos.is_finite() && self.yaw.is_finite()
    }
}

/// Caller-predicted world targets, measured from the last simulation pose.
/// On the first tick use the starting root as `next`.
#[derive(Clone, Copy, Debug)]
pub struct MotionTrajectory {
    pub next: MotionRoot,
    /// Targets at 0.2, 0.4 and 0.6 seconds. Only XZ and yaw enter the search.
    pub future: [MotionRoot; 3],
}

/// One 60 Hz result. Resolve `root` against gameplay before grounding.
#[derive(Clone, Copy, Debug)]
pub struct MotionStep {
    pub root: MotionRoot,
    /// Blended hip translation in the moving heading frame.
    pub hip: Vec3,
    /// Displayed database row, after advancing from the matched row.
    pub frame: usize,
    /// A jump to another row, excluding initial selection.
    pub changed: bool,
    /// Current and three-tick lookahead support scores, left then right.
    pub contacts: [f32; 2],
    pub anticipated: [f32; 2],
}

fn axis(q: Quat) -> Vec3 {
    (if q.w < 0. { -q } else { q }).to_scaled_axis()
}

#[derive(Default)]
struct Steering {
    velocity: Vec3,
    turn: f32,
}
impl Steering {
    fn advance(&mut self, root: MotionRoot, desired: MotionRoot, delta: MotionRoot) -> MotionRoot {
        let target = (desired.pos - root.pos) * 60.;
        let yaw = ((desired.yaw - root.yaw + PI).rem_euclid(TAU) - PI) * 60.;
        let source = root.rotation() * (delta.pos * 60.);
        self.velocity = self.velocity.lerp(source.lerp(target, 0.38), 0.29);
        self.turn += (delta.yaw * 60. * 0.62 + yaw * 0.38 - self.turn) * 0.29;
        MotionRoot {
            pos: root.pos + self.velocity * DT,
            yaw: root.yaw + self.turn * DT,
        }
    }
}

struct Observation {
    ankles: [Vec3; 2],
    hip: Vec3,
    rotations: [Quat; 3],
}

/// Per-actor locomotion state. Share the database, keep one matcher per
/// character. Call [Self::step], optionally [Self::ground], then [Self::observe]
/// once per simulation tick. Render interpolation never updates this history.
pub struct MotionMatcher {
    db: MotionDatabase,
    joints: Vec<usize>,
    nodes: usize,
    feet: [MotionFoot; 2],
    to_parent: Mat4,
    parent_rotation: Quat,
    workspace: IkWorkspace,
    cursor: Option<usize>,
    phase: usize,
    blend: Blend,
    steering: Steering,
    plants: [Plant; 2],
    grounded: bool,
    observed: Option<Observation>,
    feedback: [f32; 18],
}

impl MotionMatcher {
    /// Bind database columns to distinct rig nodes in database order, hips
    /// first. Pass the left and right leg in that order. Keep ancestors of
    /// the hips at rest and both leg chains at positive uniform scale.
    /// Prepare knee flexion about parent-local X and ankle forward along +Z.
    pub fn new(
        db: &MotionDatabase,
        rig: &Rig,
        joints: &[usize],
        feet: [MotionFoot; 2],
    ) -> Result<Self, MotionError> {
        if joints.len() != db.joints() || joints.len() > rig.nodes.len() {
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
        let rest = Pose::rest(rig);
        let mut workspace = IkWorkspace::default();
        let to_parent = match rig.nodes[hips].parent {
            Some(i) => rest
                .node_global(rig, i, &mut workspace)
                .ok_or(MotionError::InvalidRig)?
                .inverse(),
            None => Mat4::IDENTITY,
        };
        if !to_parent.is_finite() {
            return Err(MotionError::InvalidRig);
        }
        Ok(Self {
            db: db.clone(),
            joints: joints.to_vec(),
            nodes: rig.nodes.len(),
            feet,
            to_parent,
            parent_rotation: to_parent.to_scale_rotation_translation().1,
            workspace,
            cursor: None,
            phase: 0,
            blend: Blend::new(joints.len()),
            steering: Steering::default(),
            plants: Default::default(),
            grounded: false,
            observed: None,
            feedback: [0.; 18],
        })
    }

    /// Discard all motion history on a teleport or a restart. Reuse storage.
    pub fn reset(&mut self) {
        self.cursor = None;
        self.phase = 0;
        self.steering = Steering::default();
        self.grounded = false;
        self.observed = None;
        self.feedback.fill(0.);
    }

    /// Advance from the last resolved world root. Start with a fresh base
    /// pose. Only mapped rotations and the hip translation are replaced.
    pub fn step(
        &mut self,
        root: MotionRoot,
        trajectory: MotionTrajectory,
        pose: &mut Pose,
    ) -> Result<MotionStep, MotionError> {
        if pose.nodes.len() != self.nodes {
            return Err(MotionError::InvalidRig);
        }
        if !root.finite()
            || !trajectory.next.finite()
            || !trajectory.future.iter().all(|x| x.finite())
        {
            return Err(MotionError::InvalidInput);
        }
        let first = self.cursor.is_none();
        let matched = match self.cursor {
            Some(i) if self.phase != 0 && self.db.row(i).remaining() > 0 => i,
            _ => {
                let mut query = [0.; database::FEATURES];
                for (chunk, target) in query[..12].chunks_exact_mut(4).zip(trajectory.future) {
                    let goal = root.relative(target);
                    chunk.copy_from_slice(&[
                        goal.pos.x,
                        goal.pos.z,
                        goal.yaw.sin(),
                        goal.yaw.cos(),
                    ]);
                }
                query[12..].copy_from_slice(&self.feedback);
                self.db.search(self.cursor, &query)?
            }
        };
        let changed = self.cursor.is_some_and(|i| i != matched);
        // The match aligns with the last displayed sample. Its successor
        // supplies the first incoming pose, including on a take switch.
        let prev = self.db.row(matched);
        let frame = matched + usize::from(!first);
        let row = self.db.row(frame);
        self.blend.advance(row, changed.then_some(prev), first);
        for (&i, q) in self.joints.iter().zip(self.blend.rotations()) {
            pose.nodes[i].rotation = q;
        }
        let hip = self.blend.hip();
        let node = &mut pose.nodes[self.joints[0]];
        node.translation = self.to_parent.transform_point3(hip);
        node.rotation = self.parent_rotation * node.rotation;
        let root = if first {
            root
        } else {
            self.steering
                .advance(root, trajectory.next, prev.root().relative(row.root()))
        };
        // A tick without support breaks the old world-space anchors.
        if !self.grounded {
            self.plants = Default::default();
        }
        self.grounded = false;
        self.cursor = Some(frame);
        self.phase = (self.phase + 1) % PERIOD;
        Ok(MotionStep {
            root,
            hip,
            frame,
            changed,
            contacts: row.contacts(),
            anticipated: self.db.anticipated(frame),
        })
    }

    /// Feed the solved simulation pose back into subsequent searches. Use
    /// the resolved root even if the game clipped the proposed movement.
    pub fn observe(&mut self, rig: &Rig, pose: &Pose, root: MotionRoot) -> Result<(), MotionError> {
        if !root.finite() || self.cursor.is_none() {
            return Err(MotionError::InvalidInput);
        }
        if pose.nodes.len() != self.nodes || rig.nodes.len() != self.nodes {
            return Err(MotionError::InvalidRig);
        }
        let yaw = root.rotation();
        let inv = yaw.inverse();
        let mut ankles = [Vec3::ZERO; 2];
        for (ankle, foot) in ankles.iter_mut().zip(self.feet) {
            let global = pose
                .node_global(rig, foot.leg.tip, &mut self.workspace)
                .ok_or(MotionError::InvalidRig)?;
            *ankle = root.pos + yaw * global.w_axis.truncate();
        }
        let hip = root.pos + yaw * self.blend.hip();
        let rotations = [self.joints[0], self.feet[0].leg.mid, self.feet[1].leg.mid]
            .map(|i| pose.nodes[i].rotation);
        let mut feedback = [0.; 18];
        for (j, &ankle) in ankles.iter().enumerate() {
            let k = j * 6;
            feedback[k..k + 3].copy_from_slice(&(inv * (ankle - root.pos)).to_array());
            if let Some(p) = &self.observed {
                feedback[k + 3..k + 6]
                    .copy_from_slice(&(inv * (ankle - p.ankles[j]) / DT).to_array());
            }
        }
        if let Some(p) = &self.observed {
            feedback[12..15].copy_from_slice(&(inv * (hip - p.hip) / DT).to_array());
            for (j, q) in rotations.into_iter().enumerate() {
                let rate = axis(q * p.rotations[j].inverse());
                feedback[15 + j] = if j == 0 {
                    (self.parent_rotation.inverse() * rate).y
                } else {
                    rate.x
                } / DT;
            }
        }
        if !feedback.iter().all(|x| x.is_finite()) {
            return Err(MotionError::InvalidInput);
        }
        self.feedback = feedback;
        self.observed = Some(Observation {
            ankles,
            hip,
            rotations,
        });
        Ok(())
    }
}
