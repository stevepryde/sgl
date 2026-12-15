//! The allocator's placements, judged by the atlas's geometry and the
//! eviction and hysteresis rules it ports.
use super::*;
use crate::content::identity::Identity;
use wasm_bindgen_test::wasm_bindgen_test;

/// The atlas's size: its slots are 512, 256, 128 and 64 texels.
const SIZE: u32 = 4096;

#[cfg(not(target_arch = "wasm32"))]
impl Atlas {
    /// Force overflow below the traced slot budget without changing face sizes.
    pub(in crate::stages::shadows) fn limit_to_four_cubes(&mut self) {
        for quadrant in &mut self.quadrants {
            quadrant.truncate(6);
        }
    }
}

fn light(index: usize) -> LightId {
    LightId::issue(index, index as u64 + 1)
}

/// Each held face's texel rectangle, by its light.
fn rects(atlas: &Atlas) -> Vec<(LightId, [u32; 4])> {
    let mut rects = Vec::new();
    for (&light, &allocation) in &atlas.owners {
        let placement = atlas.placement(allocation);
        for face in 0..allocation.count {
            let [x, y] = placement.origin(face);
            rects.push((light, [x, y, x + placement.size, y + placement.size]));
        }
    }
    rects
}

// Plausible defects: a slot given to two lights, a stolen light keeping its
// placement, faces crossing a quadrant's edge or the atlas's, or a slot
// origin computed with the wrong quadrant or subdivision. The oracle is the
// rectangles' geometry: every held face lies inside the atlas and overlaps no
// other.
#[wasm_bindgen_test(unsupported = test)]
fn held_faces_never_overlap() {
    let mut atlas = Atlas::new(SIZE);
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for frame in 1..400 {
        let mut lights = Vec::new();
        for index in 0..120 {
            if random() % 3 != 0 {
                let coverage = (random() % 1000) as f32 / 500.;
                let faces = if random() % 2 == 0 { 1 } else { 6 };
                lights.push((light(index), coverage, faces));
            }
        }
        lights.sort_by(|a, b| b.1.total_cmp(&a.1));
        atlas.place(lights.into_iter(), frame);
        let rects = rects(&atlas);
        for (i, (light, a)) in rects.iter().enumerate() {
            assert!(a[2] <= SIZE && a[3] <= SIZE, "{light:?} {a:?}");
            for (other, b) in &rects[i + 1..] {
                let disjoint = a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1];
                assert!(
                    disjoint,
                    "frame {frame}: {light:?} {a:?} and {other:?} {b:?}"
                );
            }
        }
    }
}

// Plausible defects: no hysteresis (a light whose wanted size changes moves,
// and redraws, every frame), or one that never ends. The oracle is Godot's
// rule: a light holds its slots for REALLOCATION_FRAMES before it moves to
// the size it wants.
#[wasm_bindgen_test(unsupported = test)]
fn a_light_moves_to_its_wanted_size_only_after_holding_its_slots() {
    let mut atlas = Atlas::new(SIZE);
    atlas.place(std::iter::once((light(0), 0., 1)), 1);
    let small = atlas.placed(light(0)).unwrap();
    assert_eq!(small.size, 64);
    for frame in 2..=1 + REALLOCATION_FRAMES {
        atlas.place(std::iter::once((light(0), 1., 1)), frame);
        assert_eq!(atlas.placed(light(0)), Some(small));
    }
    atlas.place(std::iter::once((light(0), 1., 1)), 2 + REALLOCATION_FRAMES);
    let large = atlas.placed(light(0)).unwrap();
    assert_eq!(large.size, 512);
}

// Plausible defect: the wanted size rounded up to a power of two before it
// is capped, which overflows (a panic with overflow checks, else the
// smallest slot) for a light at or behind the camera, whose coverage is
// huge. The oracle is the requirement: the most covering light takes the
// largest slot.
#[wasm_bindgen_test(unsupported = test)]
fn a_huge_coverage_takes_the_largest_slot() {
    let mut atlas = Atlas::new(SIZE);
    atlas.place(std::iter::once((light(0), 1e9, 1)), 1);
    assert_eq!(atlas.placed(light(0)).unwrap().size, 512);
}

/// Fills the 64-texel quadrant with one-slot lights 0..1024 seen at frame 1,
/// except `stale`, last seen at frame `stale_frame`.
fn full(stale: usize, stale_frame: u64) -> Atlas {
    let mut atlas = Atlas::new(SIZE);
    atlas.place((0..1024).map(|i| (light(i), 0., 1)), 1);
    for frame in 2..=stale_frame {
        atlas.place(std::iter::once((light(stale), 0., 1)), frame);
    }
    atlas
}

// An older, absent light should be evicted first. A light in the pass
// must never lose its placement to one processed later.
#[wasm_bindgen_test(unsupported = test)]
fn a_full_quadrant_gives_up_the_least_recently_seen_light() {
    // Light 7 was seen more recently than every other: light 0, the first
    // of the least recently seen, loses its slot to light 2000.
    let mut atlas = full(7, 5);
    let frame = 2 + REALLOCATION_FRAMES;
    atlas.place(std::iter::once((light(2000), 0., 1)), frame);
    let taken = atlas.placed(light(2000)).unwrap();
    assert_eq!(taken.origin(0), [2048, 2048]);
    assert!(!atlas.owners.contains_key(&light(0)));
    assert!(atlas.owners.contains_key(&light(7)));
}

// Touching the new light first used to leave it unshadowed while an
// absent owner waited out its grace period. Simply lifting that period
// would take the first slot from a light still needed later in the pass.
#[wasm_bindgen_test(unsupported = test)]
fn pressure_reclaims_only_absent_lights() {
    let mut atlas = full(7, 1);
    let kept = atlas.placed(light(0)).unwrap();
    let absent = atlas.placed(light(7)).unwrap();
    let candidates = std::iter::once(2000)
        .chain((0..1024).filter(|&i| i != 7))
        .map(|i| (light(i), 0., 1));
    atlas.place(candidates, 2);
    assert_eq!(atlas.placed(light(0)), Some(kept));
    assert_eq!(atlas.placed(light(2000)), Some(absent));
    assert!(atlas.placed(light(7)).is_none());
}

// Introducing a slightly higher-ranked cube used to shift all 170
// resident cubes by six faces. Every cached face would have been redrawn
// even though a complete, larger run was available in the next quadrant.
#[wasm_bindgen_test(unsupported = test)]
fn spill_into_a_larger_quadrant_preserves_resident_faces() {
    let mut atlas = Atlas::new(SIZE);
    let resident = (0..170).map(|i| (light(i), 0.01, 6));
    atlas.place(resident.clone(), 1);
    let previous = rects(&atlas);
    let newcomer = light(170);
    atlas.place(std::iter::once((newcomer, 0.02, 6)).chain(resident), 2);
    let spill = atlas.placed(newcomer).unwrap();
    assert!(spill.size > atlas.placed(light(0)).unwrap().size);
    let current = rects(&atlas);
    for face in previous {
        assert!(current.contains(&face), "displaced {face:?}");
    }
}

// With 224 six-face lights and 16 spots, an exact packing exists: each
// quadrant holds four single faces alongside its cube runs. If a group of
// spots splits a run, one cube disappears despite six free faces.
#[wasm_bindgen_test(unsupported = test)]
fn fragmented_slots_fit_all_admitted_faces() {
    let mut atlas = Atlas::new(SIZE);
    let candidates = (0..240).map(|i| (light(i), 0., if i < 16 { 1 } else { 6 }));
    atlas.place(candidates.clone(), 1);
    // Every 64 × 64 tile of the physical texture belongs to exactly
    // one face in a full pack, independently of the allocator's bookkeeping.
    let mut covered = [[false; 64]; 64];
    for (id, _, count) in candidates.clone() {
        let place = atlas.placed(id).unwrap();
        let width = place.size as usize / 64;
        for face in 0..count {
            let [x, y] = place.origin(face).map(|v| v as usize / 64);
            for row in &mut covered[y..y + width] {
                for tile in &mut row[x..x + width] {
                    assert!(!*tile, "overlap at {id:?} face {face}");
                    *tile = true;
                }
            }
        }
    }
    assert!(covered.iter().flatten().all(|tile| *tile));
    let previous = atlas.owners.clone();
    atlas.place(candidates, 2);
    assert_eq!(
        atlas.owners, previous,
        "a full stationary pass must reuse its faces"
    );
}

// Plausible defects: a cube's faces spread over two quadrants, or placed
// past the end of a quadrant's slots. The oracle is the layout: six faces of
// one light lie in one quadrant, wrapping its rows.
#[wasm_bindgen_test(unsupported = test)]
fn a_cube_takes_six_consecutive_slots_of_one_quadrant() {
    let mut atlas = Atlas::new(SIZE);
    atlas.place(std::iter::once((light(0), 10., 6)), 1);
    let cube = atlas.placed(light(0)).unwrap();
    assert_eq!(cube.size, 512);
    let quadrants: Vec<_> = (0..6)
        .map(|face| cube.origin(face).map(|texel| texel / (SIZE / 2)))
        .collect();
    assert!(quadrants.iter().all(|&quadrant| quadrant == quadrants[0]));
    let rows: Vec<_> = (0..6).map(|face| cube.origin(face)[1]).collect();
    assert!(rows.iter().any(|&row| row != rows[0]), "{rows:?}");
}

// Plausible defect: the atlas remembering when it last saw every light a
// scene ever had, so a game that adds and removes lights grows it without
// bound; lights that found no room hold no slots to release. The oracle is
// the count of lights the scene still has.
#[wasm_bindgen_test(unsupported = test)]
fn removed_lights_are_forgotten() {
    let mut atlas = Atlas::new(SIZE);
    // Fill every cube run and alternate admitting and rejecting the new light.
    let resident: Vec<_> = (0..224).map(light).collect();
    let mut churned = Vec::new();
    for frame in 1..200 {
        let id = LightId::issue(1000, 1000 + frame);
        let priority = frame % 2 == 0;
        let candidates = std::iter::once(id)
            .filter(|_| priority)
            .chain(resident.iter().copied())
            .chain(std::iter::once(id).filter(|_| !priority))
            .map(|id| (id, 0., 6));
        atlas.place(candidates, frame);
        assert_eq!(atlas.placed(id).is_some(), priority);
        churned.push(id);
        atlas.retain(|light| resident.contains(&light) || light == id);
    }
    assert!(
        atlas.seen.len() <= resident.len() + 1,
        "{}",
        atlas.seen.len()
    );
    assert!(
        churned[..churned.len() - 1]
            .iter()
            .all(|id| !atlas.seen.contains_key(id))
    );
}

// AR-14. Plausible defect: evicting lights collecting the ended ones into a
// fresh vector, a heap allocation every frame a light leaves the view or
// closes its cone. The oracle is the heap: once the atlas's maps have held
// as many lights as the frames bring, a frame where a placed light leaves
// and another returns allocates nothing.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn evicting_a_placed_light_allocates_nothing_once_warm() {
    let mut atlas = Atlas::new(SIZE);
    let lights: Vec<_> = (0..8).map(light).collect();
    let frame = |atlas: &mut Atlas, frame: u64| {
        // Half the lights each frame, alternating halves.
        let shown = |id: LightId| {
            (lights.iter().position(|&l| l == id).unwrap() as u64 + frame).is_multiple_of(2)
        };
        atlas.place(
            lights
                .iter()
                .copied()
                .filter(|&id| shown(id))
                .map(|id| (id, 0.5, 6)),
            frame,
        );
        atlas.retain(shown);
    };
    for index in 1..4 {
        frame(&mut atlas, index);
    }
    let made = crate::test_support::allocations(|| {
        for index in 4..40 {
            frame(&mut atlas, index);
        }
    });
    assert_eq!(made, 0, "allocations in 36 frames that evict lights");
    assert_eq!(atlas.owners.len(), 4);
}
