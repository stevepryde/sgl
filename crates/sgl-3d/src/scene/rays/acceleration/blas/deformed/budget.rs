//! Fair scheduling of recurring skinning builds.
use crate::content::identity::{Identity, InstanceId};
/// One pose-dirty deforming instance competing for the recurring vertex budget.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecurringCandidate {
    pub id: InstanceId,
    pub distance: f32,
    pub last_built_tick: u64,
    pub vertices: u32,
}

/// Selects which `candidates` rebuild this frame within `budget` vertices.
///
/// Under contention, alternates the first guaranteed admission between nearest
/// (`prefer_oldest == false`) and least recently rebuilt (`prefer_oldest == true`),
/// admitting that instance regardless of vertex count, then fills remaining
/// capacity nearest-first with any candidate that fits. Returns
/// `(admitted_count, contested)` with the admitted candidates placed in
/// `candidates[..admitted_count]`.
pub(super) fn select_recurring(
    candidates: &mut [RecurringCandidate],
    budget: u32,
    prefer_oldest: bool,
) -> (usize, bool) {
    if candidates.is_empty() {
        return (0, false);
    }
    let first = if prefer_oldest {
        candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.last_built_tick
                    .cmp(&b.last_built_tick)
                    .then(a.distance.total_cmp(&b.distance))
                    .then(a.id.index().cmp(&b.id.index()))
            })
            .expect("non-empty")
            .0
    } else {
        candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.distance
                    .total_cmp(&b.distance)
                    .then(a.last_built_tick.cmp(&b.last_built_tick))
                    .then(a.id.index().cmp(&b.id.index()))
            })
            .expect("non-empty")
            .0
    };
    candidates.swap(0, first);
    candidates[1..].sort_unstable_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then(a.last_built_tick.cmp(&b.last_built_tick))
            .then(a.id.index().cmp(&b.id.index()))
    });
    let mut spent = candidates[0].vertices;
    let mut admitted = 1usize;
    let mut contested = false;
    for i in 1..candidates.len() {
        let next = candidates[i].vertices;
        if spent.saturating_add(next) <= budget {
            candidates.swap(admitted, i);
            spent = spent.saturating_add(next);
            admitted += 1;
        } else {
            contested = true;
        }
    }
    (admitted, contested)
}

#[cfg(test)]
mod tests {
    use super::{RecurringCandidate, select_recurring};
    use crate::content::identity::{Identity, InstanceId};
    use wasm_bindgen_test::wasm_bindgen_test;

    fn candidate(
        index: usize,
        distance: f32,
        last_built_tick: u64,
        vertices: u32,
    ) -> RecurringCandidate {
        RecurringCandidate {
            id: InstanceId::issue(index, 1),
            distance,
            last_built_tick,
            vertices,
        }
    }

    // Plausible defects: oversized first candidate skipped so it never updates;
    // oldest-first reservation ignored under contention so distant animated
    // characters starve indefinitely; tie-breaking nondeterministic; or
    // remaining capacity not filled nearest-first with smaller candidates that fit.
    #[wasm_bindgen_test(unsupported = test)]
    fn deformed_budget_guarantees_near_and_oldest_progress() {
        // Oversized near candidate is still admitted first; smaller ones that fit follow.
        let mut list = vec![
            candidate(0, 2.0, 5, 500),
            candidate(1, 5.0, 1, 200),
            candidate(2, 3.0, 3, 200),
        ];
        let (admitted, contested) = select_recurring(&mut list, 300, false);
        assert_eq!(admitted, 1);
        assert!(contested);
        assert_eq!(list[0].id.index(), 0);

        // Next contested frame alternates to oldest-first, servicing instance 1.
        let (admitted, contested) = select_recurring(&mut list, 300, true);
        assert_eq!(admitted, 1);
        assert!(contested);
        assert_eq!(list[0].id.index(), 1);

        // Smaller candidates pack into remaining budget nearest-first.
        let mut pack = vec![
            candidate(10, 1.0, 5, 100),
            candidate(11, 2.0, 5, 250),
            candidate(12, 3.0, 5, 150),
            candidate(13, 4.0, 5, 50),
        ];
        let (admitted, contested) = select_recurring(&mut pack, 300, false);
        assert_eq!(admitted, 3);
        assert!(contested);
        let chosen: Vec<usize> = pack[..admitted].iter().map(|c| c.id.index()).collect();
        assert_eq!(chosen, [10, 12, 13]);

        // Bounded service latency across 2N contested frames for N=5 continuously dirty characters.
        let n = 5usize;
        let mut last_tick = vec![1u64; n];
        let mut prefer_oldest = false;
        let mut max_wait = 0u64;
        for tick in 2..=30u64 {
            let mut items: Vec<_> = (0..n)
                .map(|i| candidate(i, (i + 1) as f32 * 2.0, last_tick[i], 200))
                .collect();
            let (admitted, contested) = select_recurring(&mut items, 250, prefer_oldest);
            assert_eq!(admitted, 1);
            assert!(contested);
            let served = items[0].id.index();
            last_tick[served] = tick;
            for &built_at in &last_tick {
                max_wait = max_wait.max(tick - built_at);
            }
            prefer_oldest = !prefer_oldest;
        }
        assert!(
            max_wait <= (2 * n) as u64,
            "max outstanding wait {max_wait} exceeded 2N={}",
            2 * n
        );
    }
}
