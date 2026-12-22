//! Fixed-step controls adapted from sgl-tech b3267c7 (Steve Pryde, MIT).
use super::super::{CharacterAnimator, DT, MotionRoot, MotionSource, MotionStep, Vec3};
use super::{JUMP_RECOVERY, ease};

/// One recent button press. Supply the same simulation clock in seconds
/// when queuing and consuming. A step sequence needs time to find a plant.
pub struct ActionBuffer<T>(Option<(T, f64)>);
impl<T> Default for ActionBuffer<T> {
    fn default() -> Self {
        Self(None)
    }
}
impl<T> ActionBuffer<T> {
    pub fn push(&mut self, request: T, time: f64, sequence: bool) {
        self.0 = Some((request, time + if sequence { 1.25 } else { 0.28 }));
    }
    pub fn pending(&self) -> bool {
        self.0.is_some()
    }
    pub fn poll(&mut self, time: f64, busy: bool) -> Option<T> {
        if time > self.0.as_ref()?.1 {
            self.0 = None;
        }
        if busy {
            None
        } else {
            self.0.take().map(|(a, _)| a)
        }
    }
}

/// Smooth entry and exit. Suppress a held crouch while airborne or
/// committed to a full-body action, and restore it on returning to gait.
#[derive(Default)]
pub struct Crouch {
    bend: f32,
    amount: f32,
}
impl Crouch {
    pub fn update(&mut self, held: bool, committed: bool) -> f32 {
        let rate = if committed { 0.26 } else { 0.17 };
        self.bend += (f32::from(held && !committed) - self.bend) * rate;
        self.amount += (ease(0., 1., self.bend) - self.amount) * rate;
        self.amount
    }
}

/// Which part of the active take must finish before yielding to input.
pub enum Handoff {
    /// No early exit without an authored window. Defer if reversing
    /// over a leading foot which has not taken the load yet.
    Action {
        exit: Option<usize>,
        wait_for: Option<usize>,
    },
    Footwork {
        frames: usize,
        jump: bool,
        released: bool,
    },
}
impl Handoff {
    /// After tick, mark early exits as the final displayed action frame.
    /// Recover planned steps from the resolved world velocity, once.
    pub fn finish(
        self,
        actor: &mut CharacterAnimator,
        previous: MotionRoot,
        step: &mut MotionStep,
        moving: bool,
        queued: bool,
    ) -> bool {
        let MotionSource::Action { frame, last } = &mut step.source else {
            return false;
        };
        let demand = moving || queued;
        let leave = match self {
            Self::Action { exit, wait_for } => {
                let loaded = wait_for.is_none_or(|i| {
                    step.contacts
                        .is_some_and(|c| c.get(i).is_some_and(|w| *w >= 0.65))
                });
                demand && loaded && step.contacts.is_some() && exit.is_some_and(|i| *frame >= i)
            }
            Self::Footwork {
                frames,
                jump,
                released,
            } => {
                let landing = jump && *frame + JUMP_RECOVERY >= frames;
                (released || (landing && demand))
                    && step.contacts.is_some_and(|[a, b]| a.min(b) > 0.90)
            }
        };
        if leave && !*last {
            actor.cancel_action();
            *last = true;
        }
        if *last && matches!(self, Self::Footwork { .. }) {
            let velocity = (step.root.pos - previous.pos).with_y(0.) / DT;
            actor.recover_gait(if moving { velocity } else { Vec3::ZERO });
        }
        *last
    }
}
