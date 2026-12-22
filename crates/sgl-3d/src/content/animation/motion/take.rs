//! A single sample format for locomotion preparation and action playback.
use super::{MotionError, MotionRoot, MotionWarpWindow, Quat, Vec3, blend::Body};
use std::sync::Arc;

/// One authored sample at 60 Hz. The root follows the take in metres with
/// continuous yaw. The hip is relative to that moving frame, as in a database.
#[derive(Clone, Copy, Debug)]
pub struct MotionFrame {
    pub root: MotionRoot,
    pub hip: Vec3,
    /// Left and right support scores. Use None during flight or suspension
    /// to release both anchors and disable even the sole clearance correction.
    pub contacts: Option<[f32; 2]>,
}

/// An immutable 60 Hz performance. Play it directly as an action or
/// bake grounded takes into a searchable [`MotionDatabase`](super::MotionDatabase).
#[derive(Clone, Debug)]
pub struct MotionTake {
    pub(super) frames: Arc<[MotionFrame]>,
    pub(super) window: Option<MotionWarpWindow>,
    pub(super) rotations: Arc<[[f32; 4]]>,
}

impl MotionTake {
    /// Supply at least two samples and frame-major rotations in database
    /// order. Hips rotate in the heading frame, all other joints in parent
    /// space. Sample zero aligns with the outgoing pose when cutting in.
    pub fn new(frames: &[MotionFrame], rotations: &[Quat]) -> Result<Self, MotionError> {
        if frames.len() < 2
            || rotations.is_empty()
            || !rotations.len().is_multiple_of(frames.len())
            || rotations.iter().any(|q| !q.is_normalized())
            || frames.iter().any(|f| {
                !f.root.finite()
                    || !f.hip.is_finite()
                    || f.contacts
                        .is_some_and(|c| c.iter().any(|v| !(0. ..=1.).contains(v)))
            })
        {
            return Err(MotionError::InvalidTake);
        }
        Ok(Self {
            frames: frames.into(),
            window: None,
            rotations: rotations.iter().map(|q| q.to_array()).collect(),
        })
    }

    /// Align this action to a live world target. Windowed takes cannot be baked.
    pub fn with_warp_window(mut self, window: MotionWarpWindow) -> Result<Self, MotionError> {
        if window.start >= window.end || window.end >= self.frames.len() {
            return Err(MotionError::InvalidTake);
        }
        self.window = Some(window);
        Ok(self)
    }

    pub(super) fn joints(&self) -> usize {
        self.rotations.len() / self.frames.len()
    }

    pub(super) fn body(&self, i: usize) -> Body<'_> {
        let n = self.joints();
        Body {
            hip: self.frames[i].hip,
            rotations: &self.rotations[i * n..][..n],
        }
    }
}

pub(super) struct Playback {
    pub action: MotionTake,
    pub start: usize,
    pub current: Option<usize>,
}

impl Playback {
    pub fn advance(&mut self, first: bool) -> super::Sample<'_> {
        let cut = self.current.is_none() && !first;
        let prev = self.current.unwrap_or(self.start);
        let i = prev + usize::from(!first);
        let frames = &self.action.frames;
        let n = (frames.len() - 1 - prev).min(super::transition::HORIZON_TICKS);
        let frame = frames[i];
        self.current = Some(i);
        super::Sample {
            gap: (cut && n >= 5).then_some(super::transition::Gap::Action {
                take: &self.action,
                start: prev,
                ticks: n,
            }),
            body: self.action.body(i),
            alignment: cut.then(|| self.action.body(prev)),
            delta: frames[prev].root.relative(frame.root),
            source: super::MotionSource::Action {
                frame: i,
                last: i + 1 == frames.len(),
            },
            contacts: frame.contacts,
            anticipated: frames[(i + super::CONTACT_LOOKAHEAD).min(frames.len() - 1)]
                .contacts
                .unwrap_or_default(),
        }
    }
}
