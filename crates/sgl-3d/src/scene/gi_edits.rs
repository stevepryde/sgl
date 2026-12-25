//! Structural changes to voxelized surfaces. Each renderer
//! consumes the journal from its own last submitted scene revision, so a
//! different view, skipped frame or failed submission cannot eat an edit.
use glam::Vec3;
use std::collections::VecDeque;

/// Overflow causes a rebuild from current geometry.
pub(crate) const MAX_EDITS: usize = 256;

#[derive(Clone, Copy)]
pub(crate) struct GiEdit {
    pub bounds: [Vec3; 2],
    /// False for albedo/emission-only material updates that cannot change
    /// voxel structural opacity or shadow casting for other bricks.
    pub structural: bool,
}

pub(crate) struct GiEdits {
    entries: VecDeque<GiEdit>,
    revision: u64,
}

impl Default for GiEdits {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(MAX_EDITS),
            revision: 0,
        }
    }
}

impl GiEdits {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// None means a renderer fell behind. Revalidate the whole volume.
    pub fn since(&self, revision: u64) -> Option<impl Iterator<Item = GiEdit> + Clone + '_> {
        let count = usize::try_from(self.revision.checked_sub(revision)?).ok()?;
        Some(
            self.entries
                .range(self.entries.len().checked_sub(count)?..)
                .copied(),
        )
    }

    // Match the outward rounding of static edit bounds. A retired object's
    // old extent can fall beyond the new coordinate frame. Keep its
    // representable subset without making it block a legitimate rebase.
    pub fn move_origin(&mut self, by: Vec3) {
        for edit in &mut self.entries {
            edit.bounds = super::static_edits::outward(
                edit.bounds[0].as_dvec3() - by.as_dvec3(),
                edit.bounds[1].as_dvec3() - by.as_dvec3(),
            )
            .map(|p| p.clamp(Vec3::splat(f32::MIN), Vec3::splat(f32::MAX)));
        }
    }

    fn push(&mut self, bounds: [Vec3; 2], structural: bool) {
        if self.entries.len() == MAX_EDITS {
            self.entries.pop_front();
        }
        self.entries.push_back(GiEdit { bounds, structural });
        self.revision += 1;
    }

    pub fn record(&mut self, bounds: [Vec3; 2]) {
        self.push(bounds, true);
    }

    pub fn record_surface(&mut self, bounds: [Vec3; 2]) {
        self.push(bounds, false);
    }

    pub fn mover(&mut self, before: [Vec3; 2], after: [Vec3; 2]) {
        self.record(before);
        if before != after {
            self.record(after);
        }
    }
}
