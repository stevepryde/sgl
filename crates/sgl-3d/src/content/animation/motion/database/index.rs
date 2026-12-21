//! Hierarchical AABB pruning adapted from Daniel Holden's Motion-Matching,
//! database.h (57b7250, MIT, see LICENSE-motion-matching.txt). Fit only
//! searchable rows. Continuation, exclusions and strict source order are SGL's.
use super::{FEATURES, Features, HORIZON, MotionError, PERIOD};

const LEAF: usize = 16;
const PARENT: usize = 256;

#[derive(Debug)]
pub(super) struct Index {
    weights: Features,
    rows: Vec<Features>,
    parents: Vec<Bounds>,
    leaves: Vec<Bounds>,
}

#[derive(Debug, Clone)]
struct Bounds {
    low: Features,
    high: Features,
}

impl Bounds {
    const EMPTY: Self = Self {
        low: [f32::INFINITY; FEATURES],
        high: [f32::NEG_INFINITY; FEATURES],
    };

    fn include(&mut self, row: &Features) {
        for (j, &x) in row.iter().enumerate() {
            self.low[j] = self.low[j].min(x);
            self.high[j] = self.high[j].max(x);
        }
    }

    fn skip(&self, query: &Features, limit: f32) -> bool {
        self.low[0] > self.high[0]
            || distance(query, |j| query[j].clamp(self.low[j], self.high[j])) >= limit
    }
}

// Keep the same scalar rounding and component order for rows and bounds.
fn distance(query: &Features, point: impl Fn(usize) -> f32) -> f32 {
    let mut score = 0.;
    for (j, &q) in query.iter().enumerate() {
        let d = point(j) - q;
        score += d * d;
    }
    score
}

pub(super) fn weighted(mut row: Features, weights: &Features) -> Option<Features> {
    for (x, w) in row.iter_mut().zip(weights) {
        *x *= w;
        if !x.is_finite() {
            return None;
        }
    }
    Some(row)
}

impl Index {
    pub(super) fn new(weights: Features, rows: Vec<Features>, remaining: &[u32]) -> Self {
        let mut parents = vec![Bounds::EMPTY; rows.len().div_ceil(PARENT)];
        let mut leaves = vec![Bounds::EMPTY; rows.len().div_ceil(LEAF)];
        for (i, row) in rows.iter().enumerate() {
            if remaining[i] >= HORIZON as u32 {
                parents[i / PARENT].include(row);
                leaves[i / LEAF].include(row);
            }
        }
        Self {
            weights,
            rows,
            parents,
            leaves,
        }
    }

    pub(super) fn search(
        &self,
        remaining: &[u32],
        cursor: Option<usize>,
        query: Features,
        cut_cost: impl Fn(usize) -> f32,
    ) -> Result<usize, MotionError> {
        let query = weighted(query, &self.weights).ok_or(MotionError::InvalidInput)?;
        let cost = |i: usize| distance(&query, |j| self.rows[i][j]);
        let mut best = cursor.filter(|&i| remaining[i] >= PERIOD as u32);
        let mut limit = best.map_or(f32::INFINITY, |i| cost(i) * 0.83 - 1.5);
        for (p, parent) in self.parents.iter().enumerate() {
            if parent.skip(&query, limit) {
                continue;
            }
            let start = p * PARENT;
            let end = (start + PARENT).min(self.rows.len());
            for first in (start..end).step_by(LEAF) {
                if self.leaves[first / LEAF].skip(&query, limit) {
                    continue;
                }
                let leaf = &remaining[first..(first + LEAF).min(end)];
                for (offset, &left) in leaf.iter().enumerate() {
                    let i = first + offset;
                    if left < HORIZON as u32 || cursor.is_some_and(|j| i.abs_diff(j) < 18) {
                        continue;
                    }
                    // Cut cost is nonnegative. Only read contact data for
                    // rows whose trajectory and pose can beat the incumbent.
                    let score = cost(i);
                    if score >= limit {
                        continue;
                    }
                    let score = score + cut_cost(i);
                    if score < limit {
                        best = Some(i);
                        limit = score;
                    }
                }
            }
        }
        best.ok_or(MotionError::InvalidInput)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Compare to an ordered scalar scan, including empty boxes, the partial
    // final parent, ties across parents and continuation inside a take tail.
    #[wasm_bindgen_test(unsupported = test)]
    fn pruning_preserves_the_exhaustive_winner() {
        let remaining: Vec<_> = [290u32, 18, 23, 260, 205]
            .into_iter()
            .flat_map(|n| (0..n).rev())
            .collect();
        let weights = std::array::from_fn(|j| (j % 7) as f32 * 0.37);
        let mut rows: Vec<Features> = (0..remaining.len())
            .map(|i| std::array::from_fn(|j| ((i * (j + 9) % 113) as f32 - 55.) * weights[j]))
            .collect();
        rows[512] = rows[0];
        // Give the partial final parent (512..796) a unique searchable optimum.
        let unique_query: Features = std::array::from_fn(|j| 120. + j as f32);
        rows[720] = std::array::from_fn(|j| unique_query[j] * weights[j]);
        let index = Index::new(weights, rows, &remaining);
        assert_eq!(
            index
                .search(&remaining, None, unique_query, |_| 0.)
                .unwrap(),
            720
        );
        for cursor in [None, Some(0), Some(17), Some(282), Some(283), Some(517)] {
            for seed in 0..32 {
                let query = std::array::from_fn(|j| (seed * (j + 7) % 113) as f32 - 55.);
                let score = |i: usize| {
                    index.rows[i].iter().enumerate().fold(0., |sum, (j, x)| {
                        let d = x - query[j] * weights[j];
                        sum + d * d
                    })
                };
                let mut expected = cursor.filter(|&i| remaining[i] >= 8);
                let mut limit = expected.map_or(f32::INFINITY, |i| score(i) * 0.83 - 1.5);
                for (i, &left) in remaining.iter().enumerate() {
                    if left >= 36 && cursor.is_none_or(|c| i.abs_diff(c) >= 18) && score(i) < limit
                    {
                        expected = Some(i);
                        limit = score(i);
                    }
                }
                assert_eq!(
                    index.search(&remaining, cursor, query, |_| 0.).unwrap(),
                    expected.unwrap()
                );
            }
        }
    }
}
