//! Direct packed geometry builds after TLAS admission. No skinning snapshot
//! or recurring pose budget applies to these entries.
use super::*;

impl DeformedBlases {
    pub fn release_displaced(&mut self) {
        self.entries.retain(|_, entry| {
            !matches!(
                entry,
                DeformedBlas::Built {
                    displaced: true,
                    ..
                }
            )
        });
    }

    /// As with a pose without snapshot storage, rebuild in place on edits.
    /// The same input revision also names the portable inline triangles, so
    /// never defer it independently or spend a skinning snapshot on it.
    pub fn displaced(
        &mut self,
        (device, limits): (&wgpu::Device, &wgpu::Limits),
        (id, model, positions): (
            InstanceId,
            &crate::scene::models::Model,
            &crate::scene::rays::displaced::Positions,
        ),
        form: RayQueryForm,
        builds: &mut Vec<BlasBuild>,
        spare_lists: &mut Vec<BuildLists>,
    ) -> Option<(wgpu::Blas, bool)> {
        use crate::scene::rays::VERTEX_WORDS;
        let geometry = model.blas_revision;
        let candidate_masks = model.ray_class == RayClass::Masked;
        let previous = match self.entries.get(&id) {
            Some(DeformedBlas::Built {
                blas,
                geometry: g,
                revision,
                candidate_masks: masks,
                displaced: true,
                ..
            }) if *g == geometry && *masks == candidate_masks => {
                if *revision == positions.revision {
                    return Some((blas.clone(), false));
                }
                Some(blas.clone())
            }
            _ => None,
        };
        let (mut sizes, mut starts) = spare_lists.pop().unwrap_or_default();
        sizes.extend(build::sizes(model, form));
        let Some(blas) = previous.or_else(|| {
            if !fits(geometries(model).map(|(_, mesh)| mesh), limits) {
                return None;
            }
            create(
                device,
                "displaced ray BLAS",
                &sizes,
                wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
            )
        }) else {
            sizes.clear();
            spare_lists.push((sizes, starts));
            return None;
        };
        starts.push(GeometryStart {
            first_vertex: positions.vertices() / VERTEX_WORDS,
            first_index: model.ray_meshes[0].indices,
        });
        builds.push(BlasBuild {
            built: Built::Deformed {
                id,
                geometry,
                revision: positions.revision,
                candidate_masks,
                has_snapshot: false,
                displaced: true,
            },
            blas: blas.clone(),
            sizes,
            starts,
            stride: u64::from(VERTEX_WORDS) * 4,
            snapshot_copy: None,
        });
        Some((blas, true))
    }
}
