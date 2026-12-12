//! Local changes that can affect the light seen by probes. Each renderer
//! consumes the journal from its own last submitted scene revision, so a
//! different view, skipped frame or failed submission cannot eat an edit.
use crate::Light;
use glam::Vec3;
use std::collections::VecDeque;

/// Match the number of moving receivers the GI allocator can service.
pub(crate) const MAX_EDITS: usize = 256;

#[derive(Clone, Copy)]
pub(crate) struct GiEdit {
    pub bounds: [Vec3; 2],
    pub geometry: bool,
}

pub(crate) struct GiEdits {
    entries: VecDeque<GiEdit>,
    revision: u64,
    last_geometry: u64,
}

impl Default for GiEdits {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(MAX_EDITS),
            revision: 0,
            last_geometry: 0,
        }
    }
}

impl GiEdits {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn geometry_since(&self, revision: u64) -> bool {
        self.last_geometry > revision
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

    pub fn decal(&mut self, decal: &crate::Decal) {
        let half = glam::Mat3::from_quat(decal.rotation.normalize()).abs() * (decal.size * 0.5);
        self.record([decal.position - half, decal.position + half], false);
    }

    pub fn record(&mut self, bounds: [Vec3; 2], geometry: bool) {
        if self.entries.len() == MAX_EDITS {
            self.entries.pop_front();
        }
        self.entries.push_back(GiEdit { bounds, geometry });
        self.revision += 1;
        if geometry {
            self.last_geometry = self.revision;
        }
    }

    pub fn mover(&mut self, before: [Vec3; 2], after: [Vec3; 2]) {
        self.record([before[0].min(after[0]), before[1].max(after[1])], true);
    }

    pub fn light(&mut self, light: &Light) {
        self.record(light_bounds(light), false);
    }
}

pub(crate) fn light_bounds(light: &Light) -> [Vec3; 2] {
    let extent = Vec3::splat(light.range);
    [light.position - extent, light.position + extent]
}
