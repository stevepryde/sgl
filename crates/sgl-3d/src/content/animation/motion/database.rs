//! Ordered 60 Hz motion samples and the actor's matching cursor.
use super::{
    CONTACT_LOOKAHEAD, DT, HORIZONS, MotionError, MotionRoot, MotionSource, MotionTake,
    MotionTrajectory, PERIOD, Quat, Sample, Vec3, blend::Body, ground::PLANT,
};
use std::sync::Arc;
mod bake;
pub(super) mod codec;
mod index;
pub(super) mod transition;

const FEATURES: usize = 30;
const HORIZON: usize = HORIZONS[2];
type Features = [f32; FEATURES];

/// Immutable 60 Hz takes shared by characters using the same prepared motion.
#[derive(Debug, Clone)]
pub struct MotionDatabase {
    samples: codec::Samples,
    network: Option<Arc<transition::Network>>,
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
            && match (&self.network, &other.network) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }

    fn contact_cost(&self, i: usize, support: [Option<[f32; 2]>; 2], walk: f32) -> f32 {
        if support == [None; 2] {
            return 0.;
        }
        // Match the outgoing contact and its direction of change.
        // The alignment row is simultaneous with the previous pose.
        // All candidates have a full search horizon available.
        let now = self.samples.row(i).contacts();
        let next = self.samples.row(i + CONTACT_LOOKAHEAD).contacts();
        // Tolerate small timing differences in soft contact ramps.
        // A full miss costs about 30 squared feature units per foot
        // per instant, enough to favor a compatible nearby stride.
        let gap = |d: f32| (d.abs() - 0.2).max(0.).powi(2);
        let mismatch =
            |k: usize| support[k].map_or(0., |[a, b]| gap(a - now[k]) + gap(b - next[k]));
        // A running take can match a slow pivot through toe-off,
        // then leave both feet in the air. Check support through
        // the first trajectory target, allowing either foot to land.
        let mut flight = 0.;
        if walk > 0. && support.iter().all(Option::is_some) {
            let mut held = next[0].max(next[1]);
            for t in (2 * CONTACT_LOOKAHEAD..=HORIZONS[0]).step_by(CONTACT_LOOKAHEAD) {
                let [a, b] = self.samples.row(i + t).contacts();
                held = held.min(a.max(b));
            }
            flight = walk * (PLANT - held).max(0.).powi(2);
        }
        48. * (mismatch(0) + mismatch(1) + flight)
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
        db: &'a MotionDatabase,
        scratch: &'a mut [Vec<[f32; 4]>; 2],
        root: MotionRoot,
        trajectory: MotionTrajectory,
        feedback: Option<&[f32; 18]>,
        support: [Option<[f32; 2]>; 2],
    ) -> Result<Sample<'a>, MotionError> {
        let first = feedback.is_none();
        let matched = match self.frame {
            Some(i) if self.phase != 0 && db.remaining[i] > 0 => i,
            _ => {
                let mut query = [0.; FEATURES];
                trajectory_features(root, trajectory.future, &mut query);
                if let Some(feedback) = feedback {
                    query[12..].copy_from_slice(feedback);
                }
                // Predict pace on exit, after the initial braking interval.
                let [_, mid, end] = trajectory.future;
                let speed = (end.pos - mid.pos).with_y(0.).length()
                    / (DT * (HORIZONS[2] - HORIZONS[1]) as f32);
                let walk = ((1.2 - speed) / 0.3).clamp(0., 1.);
                db.index.search(&db.remaining, self.frame, query, |i| {
                    db.contact_cost(i, support, walk)
                })?
            }
        };
        // After startup the winning row aligns with the previous tick.
        // Its successor supplies the first incoming displayed sample.
        let changed = !first && self.frame != Some(matched);
        let prev = db.samples.row(matched);
        let frame = matched + usize::from(!first);
        let row = db.samples.row(frame);
        let [current, alignment] = scratch;
        // A reset cursor means action exit, startup or posture change.
        // Only a cut within this database has two compatible endpoints.
        let gap = match (&db.network, self.frame) {
            (Some(net), Some(out)) if changed => Some(transition::Gap {
                net,
                contacts: db.samples.row(out).contacts(),
                penultimate: db.samples.row(matched + 11),
                end: db.samples.row(matched + 12),
            }),
            _ => None,
        };
        self.frame = Some(frame);
        self.phase = (self.phase + 1) % PERIOD;
        Ok(Sample {
            gap,
            body: row.body(current),
            alignment: changed.then(|| prev.body(alignment)),
            delta: prev.root().relative(row.root()),
            source: MotionSource::Locomotion(frame),
            contacts: Some(row.contacts()),
            anticipated: db
                .samples
                .row(frame + (db.remaining[frame] as usize).min(CONTACT_LOOKAHEAD))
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
