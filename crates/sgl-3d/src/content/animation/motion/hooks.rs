//! Game-owned decisions within a single fixed simulation tick.
use super::{MotionRoot, MotionStep, MotionWarpTarget, Pose, Rig, TwoBoneIk, Vec3};

/// A world-space hand constraint for the current tick, e.g. a rung or a
/// ledge. Put the pole on the desired elbow side. Nonpositive or nonfinite
/// weights disable the grip. Finite weights above one give a full grip.
#[derive(Clone, Copy, Debug)]
pub struct HandTarget {
    pub arm: TwoBoneIk,
    pub position: Vec3,
    pub pole: Vec3,
    pub weight: f32,
}

/// Callbacks for [super::CharacterAnimator::tick], in evaluation order.
/// Implement only what a game needs. Pass `&mut ()` for a flat floor at Y=0.
/// Keep the pose's layout and rig fixed. Use layers for intentional changes
/// to the body and secondary for details that follow the solved limbs.
pub trait CharacterHooks {
    /// Ground height ahead of a generated stride, used for uphill cadence.
    fn path_height(&mut self, point: Vec3) -> f32 {
        point.y
    }

    /// Desired action endpoint for this tick inside a warp window.
    /// None or a nonfinite root keeps the ordinary authored movement.
    fn warp_target(&mut self, _previous: MotionRoot, _frame: usize) -> Option<MotionWarpTarget> {
        None
    }

    /// Resolve the proposed movement against the world once. Return the
    /// actual root, including any gameplay-owned vertical motion.
    fn resolve(&mut self, _previous: MotionRoot, proposal: &MotionStep) -> MotionRoot {
        proposal.root
    }

    /// Apply masked gestures, offsets or spine aiming before solving contacts.
    fn layers(&mut self, _rig: &Rig, _pose: &mut Pose, _step: &MotionStep) {}

    /// Floor Y at this point (left 0, right 1). Terrain and slope may query multiple
    /// world-space points per foot per tick. None at the ankle releases that
    /// foot. Missing probes are ignored. Unsupported frames skip all queries.
    fn floor_height(&mut self, _foot: usize, _point: Vec3) -> Option<f32> {
        Some(0.)
    }

    /// Hand targets after movement resolution, before secondary motion.
    /// An invalid or unsolvable target leaves the current pose unchanged.
    /// The other hand and the rest of the tick still run.
    fn hands(&mut self, _step: &MotionStep) -> [Option<HandTarget>; 2] {
        [None; 2]
    }

    /// Apply gaze, facial morphs, cloth and springs after contacts. Keep
    /// planted chains and their ancestors intact. Observation runs afterwards.
    fn secondary(
        &mut self,
        _rig: &Rig,
        _pose: &mut Pose,
        _previous: MotionRoot,
        _step: &MotionStep,
    ) {
    }
}

impl CharacterHooks for () {}
