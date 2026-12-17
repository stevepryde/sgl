//! Queue one GPU pose build and its matching ray snapshot.
use super::*;

impl DeformedBlases {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_build(
        &self,
        id: InstanceId,
        instance: &Instance,
        model: &crate::scene::models::Model,
        blas: wgpu::Blas,
        candidate_masks: bool,
        snapshot: Option<(u32, u32)>,
        form: RayQueryForm,
        builds: &mut Vec<BlasBuild>,
        spare_lists: &mut Vec<BuildLists>,
        resolved: &mut Vec<ResolvedDeformed>,
    ) {
        let (mut sizes, starts) = spare_lists.pop().unwrap_or_default();
        sizes.extend(build::sizes(model, form));
        self.push_build_with_sizes(
            id,
            instance,
            model,
            blas,
            candidate_masks,
            snapshot,
            sizes,
            starts,
            builds,
            resolved,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_build_with_sizes(
        &self,
        id: InstanceId,
        instance: &Instance,
        model: &crate::scene::models::Model,
        blas: wgpu::Blas,
        candidate_masks: bool,
        snapshot: Option<(u32, u32)>,
        sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
        mut starts: Vec<GeometryStart>,
        builds: &mut Vec<BlasBuild>,
        resolved: &mut Vec<ResolvedDeformed>,
    ) {
        let deformation = instance.deformation.as_ref().expect("a deforming instance");
        let rig = model.deformation.as_ref().expect("a deforming model");
        starts.clear();
        starts.extend(geometries(model).map(|(mesh, words)| {
            let positions = deformation.positions(rig, mesh);
            debug_assert_eq!(
                positions % DEFORMED_POSITION_WORDS,
                0,
                "positions are aligned"
            );
            GeometryStart {
                first_vertex: positions / DEFORMED_POSITION_WORDS,
                first_index: words.indices,
            }
        }));
        let (src_positions, src_normals) = deformation.snapshot_words();
        let snapshot_copy = snapshot.map(|(dst_positions, dst_normals)| SnapshotCopy {
            src_positions,
            src_normals,
            dst_positions,
            dst_normals,
            vertices: rig.vertices,
        });
        let (snap_pos, snap_norm) = snapshot.unwrap_or((0, 0));
        builds.push(BlasBuild {
            built: Built::Deformed {
                id,
                geometry: model.blas_revision,
                revision: deformation.revision,
                candidate_masks,
                has_snapshot: snapshot_copy.is_some(),
                displaced: false,
            },
            blas: blas.clone(),
            sizes,
            starts,
            stride: u64::from(DEFORMED_POSITION_WORDS) * 4,
            snapshot_copy,
        });
        resolved.push(ResolvedDeformed {
            id,
            blas,
            effective_revision: deformation.revision,
            snapshot_positions: snap_pos,
            snapshot_normals: snap_norm,
            rebuilt: true,
        });
    }
}
