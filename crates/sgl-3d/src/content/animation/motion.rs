//! Option E, extracted from sgl-tech ab71397, src/bin/motion_compare
//! (MIT, Copyright (c) 2026 Steve Pryde). The fixed clock, search cadence,
//! arithmetic order and distinction between solved and unsolved poses matter.
use super::{IkWorkspace, Pose, Quat, Rig, TwoBoneIk, Vec3, within};
use std::f32::consts::{PI, TAU};
use std::fmt;

mod binding;
pub mod biped;
mod blend;
mod database;
mod ground;
mod hooks;
mod intent;
mod take;
mod transition;
mod warp;
use binding::{Binding, Observation};
use blend::{Blend, Body};
use database::Cursor;
pub use database::MotionDatabase;
use ground::Feet;
pub use ground::{MotionAdaptation, MotionFoot};
pub use hooks::{CharacterHooks, HandTarget};
pub use intent::{MotionIntent, MotionLean};
use take::Playback;
pub use take::{MotionFrame, MotionTake};
pub use transition::MotionTransitionModel;
pub use warp::{MotionWarpTarget, MotionWarpWindow};
#[cfg(test)]
mod tests;

const DT: f32 = 1. / 60.;
const PERIOD: usize = 8;
const CONTACT_LOOKAHEAD: usize = 3;
const HORIZONS: [usize; 3] = [12, 24, 36];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionError {
    InvalidDatabase,
    InvalidTake,
    InvalidRig,
    InvalidInput,
}

impl fmt::Display for MotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidDatabase => "invalid motion data, take boundaries or search horizon",
            Self::InvalidTake => "invalid motion samples or rotations",
            Self::InvalidRig => "incompatible motion joint mapping, leg chains or pose",
            Self::InvalidInput => "invalid trajectory or pose observation",
        })
    }
}
impl std::error::Error for MotionError {}

/// World position in metres and heading about +Y in radians. Zero faces +Z.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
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

impl MotionTrajectory {
    /// Predict a level path from live planar velocity (world m/s) and
    /// desired facing in radians. Face independently of travel to strafe.
    /// Pass an explicit trajectory for a known or collision-predicted path.
    pub fn from_velocity(root: MotionRoot, velocity: Vec3, facing: f32) -> Self {
        let turn = signed_angle(facing - root.yaw);
        let target = |ticks: f32| {
            let time = ticks * DT;
            // Follow the short arc, allowing a half-turn over half a second.
            let limit = TAU * time;
            MotionRoot {
                pos: root.pos + velocity.with_y(0.) * time,
                yaw: root.yaw + turn.clamp(-limit, limit),
            }
        };
        Self {
            next: target(1.),
            future: HORIZONS.map(|ticks| target(ticks as f32)),
        }
    }
}

fn signed_angle(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// Sample actually displayed on this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionSource {
    Locomotion(usize),
    /// Continuous generated travel, including internal prediction cuts.
    Generated,
    Action {
        frame: usize,
        last: bool,
    },
}

/// All sources provide a body and the *incoming* pair on a cut.
/// History belongs to the actor, not to an individual take.
struct Sample<'a> {
    gap: Option<transition::Gap<'a>>,
    body: Body<'a>,
    alignment: Option<Body<'a>>,
    delta: MotionRoot,
    source: MotionSource,
    contacts: Option<[f32; 2]>,
    anticipated: [f32; 2],
}

/// One 60 Hz result. The root returned from tick includes collision resolution.
#[derive(Clone, Copy, Debug)]
pub struct MotionStep {
    pub root: MotionRoot,
    /// Blended hip translation in the moving heading frame.
    pub hip: Vec3,
    pub source: MotionSource,
    /// A cut to another motion, excluding initial selection.
    pub changed: bool,
    /// Current and three-tick lookahead support scores, left then right.
    pub contacts: Option<[f32; 2]>,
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
        let yaw = signed_angle(desired.yaw - root.yaw) * 60.;
        let source = root.rotation() * (delta.pos * 60.);
        self.velocity = self.velocity.lerp(source.lerp(target, 0.38), 0.29);
        self.turn += (delta.yaw * 60. * 0.62 + yaw * 0.38 - self.turn) * 0.29;
        MotionRoot {
            pos: root.pos + self.velocity * DT,
            yaw: root.yaw + self.turn * DT,
        }
    }
}

/// One actor, one clock. The game supplies targets and resolves movement.
/// Only completed simulation poses drive the next search.
pub struct CharacterAnimator {
    locomotion: Locomotion,
    binding: Binding,
    feet: Feet,
    pose: Pose,

    workspace: IkWorkspace,
    cursor: Cursor,
    decoded: [Vec<[f32; 4]>; 2],
    action: Option<Playback>,
    blend: Blend,
    steering: Steering,
    observed: Option<Observation>,
    feedback: [f32; 18],
}

enum Locomotion {
    Matched(MotionDatabase),
    Generated(Box<biped::Generator>),
}

impl CharacterAnimator {
    /// Bind database columns to distinct rig nodes in database order, hips
    /// first. Pass the left and right leg in that order. Keep ancestors of
    /// the hips at rest and both leg chains at positive uniform scale.
    /// Prepare knee rates along each foot binding's signed flexion axis.
    pub fn new(
        db: &MotionDatabase,
        rig: &Rig,
        joints: &[usize],
        feet: [MotionFoot; 2],
    ) -> Result<Self, MotionError> {
        if joints.len() != db.joints() {
            return Err(MotionError::InvalidRig);
        }
        Self::bind(Locomotion::Matched(db.clone()), rig, joints, feet)
    }

    fn bind(
        locomotion: Locomotion,
        rig: &Rig,
        joints: &[usize],
        feet: [MotionFoot; 2],
    ) -> Result<Self, MotionError> {
        let rest = Pose::rest(rig);
        let mut workspace = IkWorkspace::default();
        let binding = Binding::new(rig, joints, feet, &rest, &mut workspace)?;
        Ok(Self {
            locomotion,
            binding,
            feet: Feet::new(feet),
            pose: rest,
            workspace,
            cursor: Cursor::default(),
            decoded: std::array::from_fn(|_| vec![[0.; 4]; joints.len()]),
            action: None,
            blend: Blend::new(joints.len()),
            steering: Steering::default(),
            observed: None,
            feedback: [0.; 18],
        })
    }

    /// Bind shared, rig-specific SGTN weights for full-body cuts. Call
    /// during construction, before playing any samples. The training
    /// skeleton, joint order and rest axes must match the supplied rig.
    pub fn with_transition_model(
        mut self,
        model: &MotionTransitionModel,
    ) -> Result<Self, MotionError> {
        if self.observed.is_some() {
            return Err(MotionError::InvalidInput);
        }
        self.blend
            .bind(model, &self.binding.joints, self.feet.binding)?;
        Ok(self)
    }

    /// Set pose adjustments. Clamp strengths to 0..=1, disabling nonfinite values.
    /// Reset preserves these settings.
    pub fn set_adaptation(&mut self, adaptation: MotionAdaptation) {
        self.feet.set_adaptation(adaptation);
    }

    /// Discard all motion history on a teleport or a restart. Reuse storage.
    pub fn reset(&mut self) {
        self.cursor = Cursor::default();
        self.action = None;
        self.steering = Steering::default();
        self.feet.release();
        self.observed = None;
        self.feedback.fill(0.);
        if let Locomotion::Generated(g) = &mut self.locomotion {
            g.resume(None);
        }
    }

    /// The last completed simulation pose. Interpolate copies for display.
    pub fn pose(&self) -> &Pose {
        &self.pose
    }

    /// Restrict matching to a different set of takes (e.g. crouched travel).
    /// The new database must use the same joint order. Keep the last solved
    /// observation, outgoing velocity and active action.
    pub fn set_locomotion(&mut self, db: &MotionDatabase) -> Result<(), MotionError> {
        if db.joints() != self.binding.joints.len() {
            return Err(MotionError::InvalidRig);
        }
        if !matches!(&self.locomotion, Locomotion::Matched(current) if current.same_storage(db)) {
            self.locomotion = Locomotion::Matched(db.clone());
            self.cursor = Cursor::default();
        }
        Ok(())
    }

    /// Select the settled recurrent state and carry this world-space velocity
    /// into generated gait after a planned landing. Call after the last action
    /// tick or cancellation. Ordinary exits use the last contact phase.
    pub fn recover_gait(&mut self, velocity: Vec3) {
        if let Locomotion::Generated(g) = &mut self.locomotion
            && velocity.is_finite()
        {
            g.recover(velocity.with_y(0.));
        }
    }

    /// Start or interrupt a full-body action on the next tick. Its final
    /// sample automatically leads back into locomotion without a reset.
    pub fn play(&mut self, action: &MotionTake) -> Result<(), MotionError> {
        self.play_from(action, 0)
    }

    /// Align any non-final sample to the last displayed tick. The next tick
    /// uses its successor and original frame number, including for warping.
    /// With no history, display the alignment sample at the supplied root.
    pub fn play_from(&mut self, action: &MotionTake, alignment: usize) -> Result<(), MotionError> {
        if alignment >= action.frames.len() - 1 {
            return Err(MotionError::InvalidTake);
        }
        if action.joints() != self.binding.joints.len() {
            return Err(MotionError::InvalidRig);
        }
        self.action = Some(Playback {
            action: action.clone(),
            start: alignment,
            current: None,
        });
        Ok(())
    }

    /// Return to matching from the last solved action pose.
    pub fn cancel_action(&mut self) {
        self.action = None;
    }

    /// Advance once at 60 Hz from the last resolved root. The hooks run
    /// synchronously. Invalid inputs are rejected before sampling. If a
    /// hook fails the pose contract, history is discarded for the next tick.
    pub fn tick(
        &mut self,
        rig: &Rig,
        root: MotionRoot,
        trajectory: MotionTrajectory,
        hooks: &mut impl CharacterHooks,
    ) -> Result<MotionStep, MotionError> {
        if rig.nodes.len() != self.binding.nodes
            || rig.morph_weights.len() != self.pose.morph_weights.len()
        {
            return Err(MotionError::InvalidRig);
        }
        if !root.finite()
            || !trajectory.next.finite()
            || !trajectory.future.iter().all(|x| x.finite())
        {
            return Err(MotionError::InvalidInput);
        }
        let first = self.observed.is_none();
        let mut generated = root;
        let sample = if let Some(playback) = &mut self.action {
            self.cursor = Cursor::default();
            playback.advance(first)
        } else {
            match &mut self.locomotion {
                Locomotion::Generated(g) => {
                    generated = g.steer(root, trajectory, hooks);
                    g.advance(root, trajectory, first)?
                }
                Locomotion::Matched(db) => self.cursor.advance(
                    db,
                    &mut self.decoded,
                    root,
                    trajectory,
                    (!first).then_some(&self.feedback),
                    self.feet.support(),
                )?,
            }
        };
        self.blend.advance(&sample, first);
        let hip = self.blend.hip();
        self.binding
            .write_pose(&mut self.pose, rig, hip, self.blend.rotations());
        let proposed = match sample.source {
            MotionSource::Generated => generated,
            _ if first => root,
            MotionSource::Locomotion(_) => {
                self.steering.advance(root, trajectory.next, sample.delta)
            }
            MotionSource::Action { .. } => MotionRoot {
                pos: root.pos + root.rotation() * sample.delta.pos,
                yaw: root.yaw + sample.delta.yaw,
            },
        };
        let mut step = MotionStep {
            root: proposed,
            hip,
            source: sample.source,
            changed: sample.alignment.is_some(),
            contacts: sample.contacts,
            anticipated: sample.anticipated,
        };
        let authored = root.rotation() * sample.delta.pos;
        if let MotionSource::Action { frame, last } = step.source {
            if !first {
                step.root = self
                    .action
                    .as_ref()
                    .unwrap()
                    .action
                    .warp(root, frame, proposed, hooks);
            }
            if last {
                self.action = None;
            }
        }
        step.root = hooks.resolve(root, &step);
        if let Err(err) = self.finish(rig, root, authored, &step, hooks) {
            self.reset();
            self.pose.set_rest(rig);
            return Err(err);
        }
        // Resume from actual travel, never from pre-jump momentum or
        // downward landing velocity. Unobstructed reference steering is untouched.
        if step.root != proposed || matches!(step.source, MotionSource::Action { .. }) {
            self.steering.velocity = (step.root.pos - root.pos).with_y(0.) / DT;
            self.steering.turn = signed_angle(step.root.yaw - root.yaw) / DT;
            if let Locomotion::Generated(g) = &mut self.locomotion {
                // A floor-height correction alone must not perturb planar steering.
                let action = matches!(step.source, MotionSource::Action { .. });
                if action {
                    g.resume(step.contacts);
                }
                if action
                    || (step.root.pos - proposed.pos).with_y(0.) != Vec3::ZERO
                    || step.root.yaw != proposed.yaw
                {
                    g.resolved(self.steering.velocity, self.steering.turn);
                }
            }
        }
        Ok(step)
    }

    fn finish(
        &mut self,
        rig: &Rig,
        previous: MotionRoot,
        authored: Vec3,
        step: &MotionStep,
        hooks: &mut impl CharacterHooks,
    ) -> Result<(), MotionError> {
        let root = step.root;
        if !root.finite() {
            return Err(MotionError::InvalidInput);
        }
        hooks.layers(rig, &mut self.pose, step);
        self.check_layout(rig)?;
        let travel = self
            .feet
            .travel(root.rotation(), authored, root.pos - previous.pos);
        // A roll can start mid-stride with a large residual foot lock.
        // Look ahead through the six-tick unload. With n ticks until
        // flight, retain at most n/(n+1) of the previous correction.
        let takeoff_retention = self
            .action
            .as_ref()
            .and_then(|play| {
                play.action.frames[play.current?..]
                    .iter()
                    .take(7)
                    .position(|sample| sample.contacts.is_none())
            })
            .map_or(1., |n| n as f32 / (n + 1) as f32);
        self.feet.solve(
            &mut self.pose,
            hooks,
            ground::Ground {
                rig,
                binding: &self.binding,
                step,
                travel,
                takeoff_retention,
                workspace: &mut self.workspace,
            },
        )?;
        for hand in hooks.hands(step).into_iter().flatten() {
            if hand.weight == 0. {
                continue;
            }
            let inv = root.rotation().inverse();
            // Grips are optional. A rejected solve leaves both joints untouched.
            self.pose.solve_two_bone_ik(
                rig,
                hand.arm,
                inv * (hand.position - root.pos),
                inv * (hand.pole - root.pos),
                hand.weight,
                &mut self.workspace,
            );
        }
        hooks.secondary(rig, &mut self.pose, previous, step);
        self.check_layout(rig)?;
        self.observe(rig, root)
    }

    fn check_layout(&self, rig: &Rig) -> Result<(), MotionError> {
        if self.pose.nodes.len() != self.binding.nodes
            || self.pose.morph_weights.len() != rig.morph_weights.len()
        {
            return Err(MotionError::InvalidRig);
        }
        Ok(())
    }

    fn observe(&mut self, rig: &Rig, root: MotionRoot) -> Result<(), MotionError> {
        let mut current = self.binding.observe(
            &self.pose,
            rig,
            self.blend.hip(),
            self.feet.binding,
            &mut self.workspace,
        )?;
        let yaw = root.rotation();
        let inv = yaw.inverse();
        current.ankles = current.ankles.map(|a| root.pos + yaw * a);
        current.hip = root.pos + yaw * current.hip;
        let mut feedback = [0.; 18];
        for (j, &ankle) in current.ankles.iter().enumerate() {
            let k = j * 6;
            feedback[k..k + 3].copy_from_slice(&(inv * (ankle - root.pos)).to_array());
            if let Some(p) = &self.observed {
                feedback[k + 3..k + 6]
                    .copy_from_slice(&(inv * (ankle - p.ankles[j]) / DT).to_array());
            }
        }
        if let Some(p) = &self.observed {
            feedback[12..15].copy_from_slice(&(inv * (current.hip - p.hip) / DT).to_array());
            feedback[15..].copy_from_slice(&self.binding.rates(p, &current, self.feet.binding));
        }
        if !feedback.iter().all(|x| x.is_finite()) {
            return Err(MotionError::InvalidInput);
        }
        self.feedback = feedback;
        self.observed = Some(current);
        Ok(())
    }
}
