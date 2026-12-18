//! Triggers: which sensors a body is in, and which it entered and left
//! between two steps. Pure functions over lists the game keeps, so a
//! trigger's state rolls back with the rest of the game's.

use crate::query::visit_overlaps;
use crate::shape::{ColliderKind, Shape};
use crate::space::Vector;
use crate::world::{Unanswered, World};
use std::borrow::Cow;
use std::cmp::Ordering;

/// The ids of the sensors on a layer in `mask` that `shape` at `position`
/// overlaps, ascending, each once however many sensors share it: what a
/// game keeps for each body from one step to the next and hands to
/// [`sensor_events`]. Touching is not overlap ([`crate::query::overlaps`]). Every sensor
/// is taken where it stands.
///
/// A list rather than a fixed array: a body may stand in any number of
/// sensors, and a list never drops one to fit.
///
/// [`Unanswered`] when the world will not walk the shape's region.
pub fn sensors_at<V: Vector, W: World<V> + ?Sized>(
    shape: &Shape<V>,
    position: V,
    world: &W,
    mask: u32,
) -> Result<Vec<u64>, Unanswered> {
    let mut ids = Vec::new();
    visit_overlaps(
        shape,
        position,
        world,
        mask,
        |collider| collider.kind == ColliderKind::Sensor,
        |collider| ids.push(collider.id),
    )?;
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// The sensors a body entered and left between two steps, given the ids it
/// was in before and is in after (as [`sensors_at`] lists them; any order,
/// repeats ignored): `(entered, left)`, each ascending. A sensor entered and
/// left in consecutive steps is reported entered once and left once; one
/// the body stays in is reported neither. `Box2D`'s sensor begin and end
/// events, over lists the game holds.
#[must_use]
pub fn sensor_events(before: &[u64], after: &[u64]) -> (Vec<u64>, Vec<u64>) {
    fn normalize(ids: &[u64]) -> Cow<'_, [u64]> {
        if ids.windows(2).all(|w| w[0] < w[1]) {
            Cow::Borrowed(ids)
        } else {
            let mut sorted = ids.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            Cow::Owned(sorted)
        }
    }
    let before = normalize(before);
    let after = normalize(after);
    let mut entered = Vec::new();
    let mut left = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < before.len() && j < after.len() {
        match before[i].cmp(&after[j]) {
            Ordering::Less => {
                left.push(before[i]);
                i += 1;
            }
            Ordering::Greater => {
                entered.push(after[j]);
                j += 1;
            }
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    left.extend_from_slice(&before[i..]);
    entered.extend_from_slice(&after[j..]);
    (entered, left)
}
