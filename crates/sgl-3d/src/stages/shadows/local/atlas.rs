//! Who holds which part of the local-light shadow atlas. A port of Godot
//! b130438's servers/rendering/renderer_rd/storage_rd/light_storage.cpp
//! (`shadow_atlas_update_light`, `_shadow_atlas_find_shadow`,
//! `_shadow_atlas_find_omni_shadows`, `_shadow_atlas_invalidate_shadow` and
//! `shadow_atlas_set_quadrant_subdivision`'s size order), MIT
//! (src/LICENSE-godot.txt).
//!
//! The square atlas is four quadrants, each split into square power-of-two
//! slots. A light asks for the slot size its screen coverage wants and
//! takes free slots, or the least recently seen ones of lights not yet seen
//! this frame, searching from the largest size that fits down. It keeps its
//! slots until it wants another size, and then moves only once it has held
//! them for `REALLOCATION_FRAMES` unless the pass would lose a shadow.
//! A light takes as many consecutive slots of one quadrant as it has
//! faces: Godot's omni lights take two, one per paraboloid; a cube takes six,
//! one per face, as Wicked Engine lays a point light's faces side by side.
//!
//! Divergences from Godot:
//! - Admit the pass as a whole, so the allocator knows all visible owners
//!   before it considers eviction. Under pressure reclaim absent lights
//!   immediately, then try larger slots and repack only if the remaining
//!   runs are fragmented (S-33).
//! - Godot's ticks are wall-clock milliseconds; these are the stage's
//!   frames, and the tolerance is Godot's 500 ms at 60 frames per second, so
//!   it lasts longer in time at a lower frame rate. SGL3D reads no clock it
//!   is not given, and `FrameInput`'s elapsed time is the game's, which may
//!   stop or be left unset.
//! - Godot's default quadrants hold 4, 4, 16 and 64 slots; these hold 16,
//!   64, 256 and 1024, so dozens of cubes fit.
//! - A light whose face count changes (a spot that widens past one face, or
//!   a point light that becomes a narrow spot) moves at once, and gives up
//!   its slots if it finds none; Godot's lights never change kind.
use crate::content::identity::LightId;
use std::collections::HashMap;

/// Each quadrant's slots per side: room for over two hundred cubes, in slots
/// of 512, 256, 128 and 64 texels in a 4096-texel atlas, and half that in a
/// 2048-texel one (`ShadowQuality::atlas_size`), as Godot's slots follow its
/// atlas size.
const SUBDIVISIONS: [u32; 4] = [4, 8, 16, 32];
/// Frames a light normally holds its slots before resize or eviction.
const REALLOCATION_FRAMES: u64 = 30;
// Every quadrant holds a cube's six faces.
const _: () = assert!(SUBDIVISIONS[0] * SUBDIVISIONS[0] >= 6);

#[derive(Clone, Copy, Default)]
struct Slot {
    owner: Option<LightId>,
    /// The frame it was allocated.
    allocated: u64,
}

/// A light's slots: `count` consecutive slots of `quadrant` from `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Allocation {
    quadrant: usize,
    first: usize,
    count: usize,
}

/// Where a light's faces are: one slot each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    quadrant: usize,
    first: usize,
    /// A slot's width and height in texels.
    pub size: u32,
    /// The atlas's width and height in texels.
    pub atlas: u32,
}

impl Placement {
    /// Face `face`'s slot among every slot of the atlas.
    pub fn cell(&self, face: usize) -> usize {
        cell_offset(self.quadrant) + self.first + face
    }

    /// Face `face`'s top-left texel.
    pub fn origin(&self, face: usize) -> [u32; 2] {
        let subdivision = SUBDIVISIONS[self.quadrant] as usize;
        let slot = self.first + face;
        let quadrant = self.atlas / 2;
        [
            (self.quadrant as u32 & 1) * quadrant + (slot % subdivision) as u32 * self.size,
            (self.quadrant as u32 >> 1) * quadrant + (slot / subdivision) as u32 * self.size,
        ]
    }
}

/// The index of `quadrant`'s first slot among every slot of the atlas.
fn cell_offset(quadrant: usize) -> usize {
    SUBDIVISIONS[..quadrant]
        .iter()
        .map(|subdivision| (subdivision * subdivision) as usize)
        .sum()
}

/// Every slot of the atlas.
pub(crate) fn cell_count() -> usize {
    cell_offset(SUBDIVISIONS.len())
}

pub(crate) struct Atlas {
    /// Its width and height in texels.
    size: u32,
    quadrants: [Vec<Slot>; 4],
    /// Quadrants by subdivision, finest first.
    size_order: [usize; 4],
    owners: HashMap<LightId, Allocation>,
    /// The frame each light was last seen (Godot's `last_scene_pass`).
    seen: HashMap<LightId, u64>,
}

impl Atlas {
    /// An empty atlas of `size` texels a side.
    pub fn new(size: u32) -> Self {
        let mut size_order = [0, 1, 2, 3];
        size_order.sort_by_key(|&quadrant| std::cmp::Reverse(SUBDIVISIONS[quadrant]));
        Self {
            size,
            quadrants: SUBDIVISIONS
                .map(|subdivision| vec![Slot::default(); (subdivision * subdivision) as usize]),
            size_order,
            owners: HashMap::new(),
            seen: HashMap::new(),
        }
    }

    /// Allocate all candidates in coverage order before emitting any draw.
    /// A slot belonging to a light still to come in this pass is occupied,
    /// even when the light hasn't been visited in the placement loop yet.
    pub fn place(
        &mut self,
        candidates: impl Iterator<Item = (LightId, f32, usize)> + Clone,
        frame: u64,
    ) {
        let mut faces_left = cell_count();
        // A cube needs six consecutive slots in a single quadrant. Spots
        // can use the remainders. These two limits completely characterize
        // what fits when the runs are packed.
        let cube_capacity: usize = self.quadrants.iter().map(|q| q.len() / 6).sum();
        let mut cubes = 0;
        for (light, _, faces) in candidates.clone() {
            if faces > faces_left || (faces == 6 && cubes == cube_capacity) {
                self.invalidate(light);
                continue;
            }
            faces_left -= faces;
            cubes += usize::from(faces == 6);
            self.seen.insert(light, frame);
        }
        for (light, coverage, faces) in candidates.clone() {
            if self.seen.get(&light) == Some(&frame) && !self.update(light, coverage, faces, frame)
            {
                self.repack(candidates, cubes, frame);
                break;
            }
        }
    }

    pub fn placed(&self, light: LightId) -> Option<Placement> {
        self.owners.get(&light).map(|&held| self.placement(held))
    }

    /// Compact once when incremental placement fails. Keep each quadrant's
    /// remaining space contiguous. A spot may break a free cube run only
    /// if every remaining cube still has room. Prefer the wanted size or
    /// smaller and use a larger slot only to avoid losing coverage.
    fn repack(
        &mut self,
        candidates: impl Iterator<Item = (LightId, f32, usize)>,
        mut cubes: usize,
        frame: u64,
    ) {
        self.owners.clear();
        for quadrant in &mut self.quadrants {
            quadrant.fill(Slot::default());
        }
        let mut free = self.quadrants.each_ref().map(Vec::len);
        for (light, coverage, count) in candidates {
            if self.seen.get(&light) != Some(&frame) {
                continue;
            }
            let wanted = self.desired_size(coverage);
            let runs: usize = free.iter().map(|n| n / 6).sum();
            let quadrant = (0..free.len())
                .filter(|&q| free[q] >= count)
                .filter(|&q| count == 6 || runs > cubes || !free[q].is_multiple_of(6))
                .min_by_key(|&q| {
                    let size = (self.size >> 1) / SUBDIVISIONS[q];
                    (size > wanted, size.abs_diff(wanted))
                })
                .expect("admitted faces fit a compact atlas");
            let first = self.quadrants[quadrant].len() - free[quadrant];
            free[quadrant] -= count;
            cubes -= usize::from(count == 6);
            self.assign(
                light,
                Allocation {
                    quadrant,
                    first,
                    count,
                },
                frame,
            );
        }
    }

    fn desired_size(&self, coverage: f32) -> u32 {
        let quadrant_size = self.size >> 1;
        let largest = quadrant_size / SUBDIVISIONS.iter().min().unwrap();
        // Cap before rounding: coverage at or behind the camera may overflow.
        let wanted = (quadrant_size as f32 * coverage.max(0.)).min(largest as f32) as u32;
        wanted.next_power_of_two().min(largest)
    }

    /// Try placing the admitted light in the existing layout. When even
    /// early eviction cannot fit it, the caller compacts the whole pass.
    fn update(&mut self, light: LightId, coverage: f32, faces: usize, frame: u64) -> bool {
        let quadrant_size = self.size >> 1;
        let desired_fit = self.desired_size(coverage);
        let best = self
            .size_order
            .iter()
            .position(|&q| quadrant_size / SUBDIVISIONS[q] >= desired_fit)
            .expect("the desired size is capped at the largest slot");
        let best_subdivision = SUBDIVISIONS[self.size_order[best]];
        let (preferred, larger) = self.size_order.split_at(best + 1);
        let old = self.owners.get(&light).copied();
        let mut old_subdivision = None;
        if let Some(old) = old {
            let held = frame.saturating_sub(self.quadrants[old.quadrant][old.first].allocated);
            let realloc = old.count != faces
                || (SUBDIVISIONS[old.quadrant] != best_subdivision && held > REALLOCATION_FRAMES);
            if !realloc {
                return true;
            }
            if old.count == faces {
                old_subdivision = Some(SUBDIVISIONS[old.quadrant]);
            }
        }
        let Some((quadrant, first)) = self
            .find(preferred.iter().rev(), faces, old_subdivision, frame, true)
            .or_else(|| {
                // A size change alone never justifies early eviction.
                if old_subdivision.is_some() {
                    return None;
                }
                // Exhaust the preferred range, then try the nearest larger
                // runs before a repack that could displace cached faces.
                self.find(
                    preferred.iter().rev().chain(larger),
                    faces,
                    None,
                    frame,
                    false,
                )
            })
        else {
            return old.is_some_and(|held| held.count == faces);
        };
        if let Some(old) = old {
            self.release(light, old);
        }
        for slot in first..first + faces {
            if let Some(owner) = self.quadrants[quadrant][slot].owner {
                self.invalidate(owner);
            }
        }
        let allocation = Allocation {
            quadrant,
            first,
            count: faces,
        };
        self.assign(light, allocation, frame);
        true
    }

    fn assign(&mut self, light: LightId, allocation: Allocation, frame: u64) {
        let Allocation {
            quadrant,
            first,
            count,
        } = allocation;
        self.quadrants[quadrant][first..first + count].fill(Slot {
            owner: Some(light),
            allocated: frame,
        });
        self.owners.insert(light, allocation);
    }

    /// Forgets the lights `live` rejects, lights the scene removed, and
    /// frees their slots.
    pub fn retain(&mut self, live: impl Fn(LightId) -> bool) {
        // In place, collecting nothing (AR-14).
        let quadrants = &mut self.quadrants;
        self.owners.retain(|&light, &mut allocation| {
            let keep = live(light);
            if !keep {
                free(quadrants, light, allocation);
            }
            keep
        });
        self.seen.retain(|&light, _| live(light));
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(super) fn holds(&self, light: LightId) -> bool {
        self.owners.contains_key(&light)
    }

    fn placement(&self, allocation: Allocation) -> Placement {
        Placement {
            quadrant: allocation.quadrant,
            first: allocation.first,
            size: (self.size >> 1) / SUBDIVISIONS[allocation.quadrant],
            atlas: self.size,
        }
    }

    /// `faces` consecutive slots in one of `quadrants`, searched in order
    /// of preference, stopping at a quadrant of the light's current
    /// size (`current`): free ones first, else those whose owners were seen
    /// least recently, among absent owners. The first attempt honours
    /// `REALLOCATION_FRAMES` even for absent lights.
    fn find<'a>(
        &self,
        quadrants: impl Iterator<Item = &'a usize>,
        faces: usize,
        current: Option<u32>,
        frame: u64,
        keep_recent: bool,
    ) -> Option<(usize, usize)> {
        for &quadrant in quadrants {
            if current == Some(SUBDIVISIONS[quadrant]) {
                return None;
            }
            let slots = &self.quadrants[quadrant];
            let mut found = None;
            let mut min_pass = 0;
            'window: for first in 0..=slots.len() - faces {
                let mut pass = 0;
                for slot in &slots[first..first + faces] {
                    let Some(owner) = slot.owner else {
                        continue;
                    };
                    let seen = self.seen.get(&owner).copied().unwrap_or(0);
                    if seen == frame
                        || (keep_recent
                            && frame.saturating_sub(slot.allocated) < REALLOCATION_FRAMES)
                    {
                        continue 'window;
                    }
                    pass += seen + 1;
                }
                if found.is_none() || pass < min_pass {
                    found = Some(first);
                    min_pass = pass;
                    if pass == 0 {
                        break;
                    }
                }
            }
            if let Some(first) = found {
                return Some((quadrant, first));
            }
        }
        None
    }

    /// Frees `light`'s slots.
    fn release(&mut self, light: LightId, allocation: Allocation) {
        free(&mut self.quadrants, light, allocation);
        self.owners.remove(&light);
    }

    /// Takes every slot from `light`, whose slots another light takes.
    fn invalidate(&mut self, light: LightId) {
        if let Some(allocation) = self.owners.get(&light).copied() {
            self.release(light, allocation);
        }
    }
}

/// Frees the slots of `allocation` that `light` still holds.
fn free(quadrants: &mut [Vec<Slot>; 4], light: LightId, allocation: Allocation) {
    let slots = &mut quadrants[allocation.quadrant];
    for slot in &mut slots[allocation.first..allocation.first + allocation.count] {
        if slot.owner == Some(light) {
            *slot = Slot::default();
        }
    }
}

#[cfg(test)]
mod tests;
