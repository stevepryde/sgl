//! The uncompressed Option E records from sgl-tech ab71397, build_mm_db.py.
//! No centering or quantization. Both can change which sample wins a search.
use super::{
    MotionError, MotionRoot, MotionSource, MotionTrajectory, PERIOD, Quat, Sample, Vec3,
    blend::Body,
};
use std::sync::Arc;
mod bake;

pub(super) const FEATURES: usize = 30;
pub(super) const HORIZON: usize = super::HORIZONS[2];
const HEADER: usize = 1 + FEATURES;
const FIXED: usize = HEADER + 8;

/// Immutable 60 Hz takes shared by characters using the same prepared motion.
/// See the character motion section of the SGL3D content specification for
/// feature coordinates and ordering.
#[derive(Debug, Clone)]
pub struct MotionDatabase {
    weights: [f32; FEATURES],
    rows: Arc<[f32]>,
    width: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Row<'a>(pub &'a [f32]);

impl<'a> Row<'a> {
    pub fn remaining(self) -> usize {
        self.0[0] as usize
    }
    pub fn root(self) -> MotionRoot {
        MotionRoot {
            pos: Vec3::new(self.0[HEADER], 0., self.0[HEADER + 1]),
            yaw: self.0[HEADER + 2],
        }
    }
    pub fn body(self) -> Body<'a> {
        Body {
            hip: Vec3::from_slice(&self.0[HEADER + 3..]),
            rotations: self.0[FIXED..].as_chunks::<4>().0,
        }
    }
    pub fn contacts(self) -> [f32; 2] {
        [self.0[HEADER + 6], self.0[HEADER + 7]]
    }
}

impl MotionDatabase {
    /// Load little-endian f32 data. The first 30 values are feature multipliers.
    /// Each row is remaining ticks, 30 unscaled features, root X/Z/yaw, hip
    /// XYZ, left/right contacts, then one XYZW quaternion per mapped joint.
    /// Yaw must be continuous within a take. Each take counts down to zero.
    pub fn from_bytes(bytes: &[u8], joints: usize) -> Result<Self, MotionError> {
        let width = joints
            .checked_mul(4)
            .and_then(|n| n.checked_add(FIXED))
            .ok_or(MotionError::InvalidDatabase)?;
        if joints == 0
            || !bytes.len().is_multiple_of(4)
            || bytes.len() / 4 <= FEATURES
            || !(bytes.len() / 4 - FEATURES).is_multiple_of(width)
        {
            return Err(MotionError::InvalidDatabase);
        }
        let mut floats = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let weights = std::array::from_fn(|_| floats.next().unwrap());
        if weights.iter().any(|w| !w.is_finite() || *w < 0.) {
            return Err(MotionError::InvalidDatabase);
        }
        let rows: Arc<[f32]> = floats.collect();
        let mut expected = None;
        let mut searchable = false;
        for (index, r) in rows.chunks_exact(width).enumerate() {
            let row = Row(r);
            let left = row.remaining();
            if !r.iter().all(|x| x.is_finite())
                || r[0] != left as f32
                || left >= rows.len() / width - index
                || expected.is_some_and(|n| n != left)
                || row.contacts().iter().any(|v| !(0. ..=1.).contains(v))
                || r[FIXED..]
                    .chunks_exact(4)
                    .any(|q| !Quat::from_slice(q).is_normalized())
            {
                return Err(MotionError::InvalidDatabase);
            }
            expected = left.checked_sub(1);
            searchable |= left >= HORIZON;
        }
        if !searchable {
            return Err(MotionError::InvalidDatabase);
        }
        Ok(Self {
            weights,
            rows,
            width,
        })
    }

    pub(super) fn joints(&self) -> usize {
        (self.width - FIXED) / 4
    }

    pub(super) fn same_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows)
    }

    fn row(&self, index: usize) -> Row<'_> {
        Row(&self.rows[index * self.width..][..self.width])
    }

    fn anticipated(&self, frame: usize) -> [f32; 2] {
        self.row(frame + 3.min(self.row(frame).remaining()))
            .contacts()
    }

    fn search(&self, cursor: Option<usize>, query: &[f32; FEATURES]) -> Result<usize, MotionError> {
        let cost = |row: Row<'_>| {
            let mut score = 0.;
            for (j, &target) in query.iter().enumerate() {
                let diff = (row.0[j + 1] - target) * self.weights[j];
                score += diff * diff;
            }
            score
        };
        let mut best = cursor.filter(|&i| self.row(i).remaining() >= PERIOD);
        let mut limit = best.map_or(f32::INFINITY, |i| cost(self.row(i)) * 0.83 - 1.5);
        for (j, r) in self.rows.chunks_exact(self.width).enumerate() {
            let row = Row(r);
            if row.remaining() < HORIZON || cursor.is_some_and(|i| j.abs_diff(i) < 18) {
                continue;
            }
            let score = cost(row);
            if score < limit {
                limit = score;
                best = Some(j);
            }
        }
        best.ok_or(MotionError::InvalidInput)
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
        root: MotionRoot,
        trajectory: MotionTrajectory,
        feedback: &[f32; 18],
        first: bool,
    ) -> Result<Sample<'a>, MotionError> {
        let matched = match self.frame {
            Some(i) if self.phase != 0 && db.row(i).remaining() > 0 => i,
            _ => {
                let mut query = [0.; FEATURES];
                trajectory_features(root, trajectory.future, &mut query);
                query[12..].copy_from_slice(feedback);
                db.search(self.frame, &query)?
            }
        };
        // After startup the winning row aligns with the previous tick.
        // Its successor supplies the first incoming displayed sample.
        let changed = !first && self.frame != Some(matched);
        let prev = db.row(matched);
        let frame = matched + usize::from(!first);
        let row = db.row(frame);
        self.frame = Some(frame);
        self.phase = (self.phase + 1) % PERIOD;
        Ok(Sample {
            body: row.body(),
            alignment: changed.then(|| prev.body()),
            delta: prev.root().relative(row.root()),
            source: MotionSource::Locomotion(frame),
            contacts: Some(row.contacts()),
            anticipated: db.anticipated(frame),
        })
    }
}

fn trajectory_features(root: MotionRoot, future: [MotionRoot; 3], query: &mut [f32; FEATURES]) {
    for (chunk, target) in query[..12].chunks_exact_mut(4).zip(future) {
        let goal = root.relative(target);
        chunk.copy_from_slice(&[goal.pos.x, goal.pos.z, goal.yaw.sin(), goal.yaw.cos()]);
    }
}
