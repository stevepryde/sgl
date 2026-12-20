//! The uncompressed Option E records from sgl-tech ab71397, build_mm_db.py.
//! No centering or quantization. Both can change which sample wins a search.
use super::{MotionError, MotionRoot, Quat, Vec3};
use std::sync::Arc;

pub(super) const FEATURES: usize = 30;
pub(super) const HORIZON: usize = 36;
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

impl Row<'_> {
    pub fn remaining(self) -> usize {
        self.0[0] as usize
    }
    pub fn root(self) -> MotionRoot {
        MotionRoot {
            pos: Vec3::new(self.0[HEADER], 0., self.0[HEADER + 1]),
            yaw: self.0[HEADER + 2],
        }
    }
    pub fn hip(self) -> Vec3 {
        Vec3::from_slice(&self.0[HEADER + 3..])
    }
    pub fn contacts(self) -> [f32; 2] {
        [self.0[HEADER + 6], self.0[HEADER + 7]]
    }
    pub fn rotation(self, index: usize) -> Quat {
        Quat::from_slice(&self.0[FIXED + 4 * index..])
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

    pub(super) fn row(&self, index: usize) -> Row<'_> {
        Row(&self.rows[index * self.width..][..self.width])
    }

    pub(super) fn anticipated(&self, frame: usize) -> [f32; 2] {
        self.row(frame + 3.min(self.row(frame).remaining()))
            .contacts()
    }

    pub(super) fn search(
        &self,
        cursor: Option<usize>,
        query: &[f32; FEATURES],
    ) -> Result<usize, MotionError> {
        let cost = |row: Row<'_>| {
            let mut score = 0.;
            for (j, &target) in query.iter().enumerate() {
                let diff = (row.0[j + 1] - target) * self.weights[j];
                score += diff * diff;
            }
            score
        };
        let mut best = cursor.filter(|&i| self.row(i).remaining() >= super::PERIOD);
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
