//! Ordered 60 Hz motion samples and the actor's matching cursor.
use super::{
    MotionError, MotionRoot, MotionSource, MotionTake, MotionTrajectory, PERIOD, Quat, Sample,
    Vec3, blend::Body,
};
use std::sync::Arc;
mod bake;
pub(super) mod codec;
mod index;

const FEATURES: usize = 30;
const HORIZON: usize = super::HORIZONS[2];
type Features = [f32; FEATURES];

/// Immutable 60 Hz takes shared by characters using the same prepared motion.
#[derive(Debug, Clone)]
pub struct MotionDatabase {
    samples: codec::Samples,
    remaining: Arc<[u32]>,
    index: Arc<index::Index>,
}

impl MotionDatabase {
    /// Load a padding-free little-endian SGMM v1 database produced by
    /// [Self::bake]. Supply the joint count of the intended binding.
    pub fn from_bytes(bytes: &[u8], joints: usize) -> Result<Self, MotionError> {
        codec::load(bytes, joints).ok_or(MotionError::InvalidDatabase)
    }

    pub(super) fn joints(&self) -> usize {
        self.samples.joints
    }

    pub(super) fn same_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.index, &other.index)
    }
}

/// Only the search keeps a database cursor. A posture change or action
/// drops it while preserving the actor's outgoing motion and observations.
#[derive(Default)]
pub(super) struct Cursor {
    frame: Option<usize>,
    phase: usize,
}
impl Cursor {
    pub fn advance<'a>(
        &mut self,
        db: &MotionDatabase,
        scratch: &'a mut [Vec<[f32; 4]>; 2],
        root: MotionRoot,
        trajectory: MotionTrajectory,
        feedback: &[f32; 18],
        first: bool,
    ) -> Result<Sample<'a>, MotionError> {
        let matched = match self.frame {
            Some(i) if self.phase != 0 && db.remaining[i] > 0 => i,
            _ => {
                let mut query = [0.; FEATURES];
                trajectory_features(root, trajectory.future, &mut query);
                query[12..].copy_from_slice(feedback);
                db.index.search(&db.remaining, self.frame, query)?
            }
        };
        // After startup the winning row aligns with the previous tick.
        // Its successor supplies the first incoming displayed sample.
        let changed = !first && self.frame != Some(matched);
        let prev = db.samples.row(matched);
        let frame = matched + usize::from(!first);
        let row = db.samples.row(frame);
        let [current, alignment] = scratch;
        self.frame = Some(frame);
        self.phase = (self.phase + 1) % PERIOD;
        Ok(Sample {
            body: row.body(current),
            alignment: changed.then(|| prev.body(alignment)),
            delta: prev.root().relative(row.root()),
            source: MotionSource::Locomotion(frame),
            contacts: Some(row.contacts()),
            anticipated: db
                .samples
                .row(frame + db.remaining[frame].min(3) as usize)
                .contacts(),
        })
    }
}

fn trajectory_features(root: MotionRoot, future: [MotionRoot; 3], query: &mut [f32; FEATURES]) {
    for (chunk, target) in query[..12].chunks_exact_mut(4).zip(future) {
        let goal = root.relative(target);
        chunk.copy_from_slice(&[goal.pos.x, goal.pos.z, goal.yaw.sin(), goal.yaw.cos()]);
    }
}
