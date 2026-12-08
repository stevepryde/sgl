//! One BLAS's build: its geometries over the ray source, each opaque or
//! not under the form in effect, where each one's vertices and indices
//! start, whether the device holds it, and its creation.
use super::super::allocated;
use crate::content::identity::{InstanceId, ModelId};
use crate::scene::models::Model;
use crate::scene::rays::{RayMeshWords, VERTEX_WORDS};
use crate::shading::RayQueryForm;

/// Whether each of `model`'s geometries is built without `OPAQUE` under
/// `form`: a masked mesh's under the candidate form, whose query's loop
/// judges its candidates; none under the baseline, whose query forces
/// opacity.
pub(super) fn non_opaque(model: &Model, form: RayQueryForm) -> impl Iterator<Item = bool> + '_ {
    let candidates = form == RayQueryForm::Candidates;
    model
        .ray_masked
        .iter()
        .map(move |&masked| masked && candidates)
}

/// What a frame's BLAS build makes.
pub(super) enum Built {
    Model {
        id: ModelId,
        geometry: u64,
        vertices: u32,
    },
    Deformed {
        id: InstanceId,
        geometry: u64,
        revision: u64,
    },
}

/// Where one geometry's vertices and indices start in the ray source: its
/// first vertex in whole strides and its first index.
pub(super) struct GeometryStart {
    pub first_vertex: u32,
    pub first_index: u32,
}

/// A build's geometry sizes and starts, kept for the next build to fill.
pub(super) type BuildLists = (
    Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
    Vec<GeometryStart>,
);

/// One BLAS a frame builds: its geometries' sizes and starts, read with
/// `stride` bytes between vertices.
pub(in super::super) struct BlasBuild {
    pub(super) built: Built,
    pub(super) blas: wgpu::Blas,
    pub(super) sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
    pub(super) starts: Vec<GeometryStart>,
    pub(super) stride: u64,
}

impl BlasBuild {
    /// Its build entry over `source`, the ray source, its geometries in
    /// `geometries`, emptied first, whose room it keeps.
    pub fn entry<'a>(
        &'a self,
        source: &'a wgpu::Buffer,
        mut geometries: Vec<wgpu::BlasTriangleGeometry<'a>>,
    ) -> wgpu::BlasBuildEntry<'a> {
        geometries.clear();
        geometries.extend(self.sizes.iter().zip(&self.starts).map(|(size, start)| {
            wgpu::BlasTriangleGeometry {
                size,
                vertex_buffer: source,
                first_vertex: start.first_vertex,
                vertex_stride: self.stride,
                index_buffer: Some(source),
                first_index: Some(start.first_index),
                transform_buffer: None,
                transform_buffer_offset: None,
            }
        }));
        wgpu::BlasBuildEntry {
            blas: &self.blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(geometries),
        }
    }

    /// Its lists, emptied, for another build to fill (AR-14).
    pub(super) fn into_lists(mut self) -> BuildLists {
        self.sizes.clear();
        self.starts.clear();
        (self.sizes, self.starts)
    }

    /// Counts the build (`counters`).
    pub fn count(&self) {
        match self.built {
            Built::Model { vertices, .. } => crate::counters::blas_build(vertices),
            Built::Deformed { .. } => crate::counters::deformed_blas_build(),
        }
    }
}

/// The most words a BLAS geometry's first index and index count may each
/// be: wgpu 30 takes both in `u32` bytes and refuses either at 4 GiB or
/// beyond (`OffsetLimitedTo4GB`, `wgpu-core` `command/ray_tracing.rs`
/// 777–797); its vertex offset is a `u64`.
const INDEX_WORD_LIMIT: u32 = u32::MAX / 4;

/// Whether the device holds a BLAS over `meshes`: no more geometries than
/// `max_blas_geometry_count`, no more triangles than
/// `max_blas_primitive_count`, as wgpu 30 also checks each geometry's
/// vertex count against that limit (`wgpu-core` `device/ray_tracing.rs`
/// 93–98), no mesh of more vertices than it, and no mesh whose first index
/// or index count exceeds `INDEX_WORD_LIMIT`, as a model placed past 4 GiB
/// in the ray source would.
pub(super) fn fits(meshes: &[RayMeshWords], limits: &wgpu::Limits) -> bool {
    let triangles: u64 = meshes
        .iter()
        .map(|mesh| u64::from(mesh.index_count / 3))
        .sum();
    meshes.len() as u64 <= u64::from(limits.max_blas_geometry_count)
        && triangles <= u64::from(limits.max_blas_primitive_count)
        && meshes.iter().all(|mesh| {
            mesh.vertex_count <= limits.max_blas_primitive_count
                && mesh.indices <= INDEX_WORD_LIMIT
                && mesh.index_count <= INDEX_WORD_LIMIT
        })
}

/// Each geometry's sizes over `meshes`: `Float32x3` positions, which need no
/// extended vertex format, and `Uint32` indices, each geometry `OPAQUE` but
/// those `non_opaque` names, as Wicked Engine clears `FLAG_OPAQUE` from an
/// alpha-tested material's geometry (`wiScene.cpp` 4232–4244). A mesh's indices
/// count its whole triangles only, as its BVH and culling ranges do: wgpu
/// refuses a count that is not a multiple of three (`wgpu-core`
/// `command/ray_tracing.rs` 755–760).
pub(super) fn sizes<'a>(
    meshes: &'a [RayMeshWords],
    non_opaque: impl Iterator<Item = bool> + 'a,
) -> impl Iterator<Item = wgpu::BlasTriangleGeometrySizeDescriptor> + 'a {
    meshes.iter().zip(non_opaque).map(|(mesh, non_opaque)| {
        wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: mesh.vertex_count,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(mesh.index_count / 3 * 3),
            flags: if non_opaque {
                wgpu::AccelerationStructureGeometryFlags::empty()
            } else {
                wgpu::AccelerationStructureGeometryFlags::OPAQUE
            },
        }
    })
}

/// The geometries `sizes` builds without `OPAQUE`.
pub(super) fn built_non_opaque(
    sizes: &[wgpu::BlasTriangleGeometrySizeDescriptor],
) -> impl Iterator<Item = bool> + '_ {
    sizes.iter().map(|size| {
        !size
            .flags
            .contains(wgpu::AccelerationStructureGeometryFlags::OPAQUE)
    })
}

/// A BLAS for `sizes` with `flags`, unless the device's memory cannot hold
/// it.
pub(super) fn create(
    device: &wgpu::Device,
    label: &str,
    sizes: &[wgpu::BlasTriangleGeometrySizeDescriptor],
    flags: wgpu::AccelerationStructureFlags,
) -> Option<wgpu::Blas> {
    allocated(device, || {
        device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some(label),
                flags,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: sizes.to_vec(),
            },
        )
    })
}

/// The build of `model`'s BLAS (`id`) under `form`, unless the device
/// cannot hold it. Bevy's flags (`blas.rs` 158–164): a game changes a rigid
/// model's geometry by replacing it, never by refitting it.
pub(super) fn model_build(
    device: &wgpu::Device,
    id: ModelId,
    model: &Model,
    form: RayQueryForm,
    (mut sizes, mut starts): BuildLists,
) -> Option<BlasBuild> {
    sizes.extend(self::sizes(&model.ray_meshes, non_opaque(model, form)));
    let blas = create(
        device,
        "scene model BLAS",
        &sizes,
        wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
            | wgpu::AccelerationStructureFlags::ALLOW_COMPACTION,
    )?;
    starts.extend(model.ray_meshes.iter().map(|mesh| {
        debug_assert_eq!(mesh.vertices % VERTEX_WORDS, 0, "a vertex block is aligned");
        GeometryStart {
            first_vertex: mesh.vertices / VERTEX_WORDS,
            first_index: mesh.indices,
        }
    }));
    Some(BlasBuild {
        built: Built::Model {
            id,
            geometry: model.geometry,
            vertices: model.ray_meshes.iter().map(|mesh| mesh.vertex_count).sum(),
        },
        blas,
        sizes,
        starts,
        stride: u64::from(VERTEX_WORDS) * 4,
    })
}

#[cfg(test)]
mod tests {
    use super::{fits, sizes};
    use crate::scene::rays::RayMeshWords;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Plausible defect: a mesh's raw index count given to its BLAS when it
    // is not a multiple of three, as a mesh the scene accepts may have (its
    // BVH and culling ranges drop the indices past its last whole
    // triangle): wgpu then refuses the frame's build (`InvalidIndexCount`),
    // an uncaptured error that panics the game. The oracle is wgpu's rule,
    // each geometry's count a multiple of three, holding each mesh's whole
    // triangles.
    #[wasm_bindgen_test(unsupported = test)]
    fn blas_geometries_hold_whole_triangles() {
        let mesh = |index_count| RayMeshWords {
            vertices: 0,
            vertex_count: 4,
            indices: 0,
            index_count,
        };
        let meshes = [mesh(7), mesh(6), mesh(2), mesh(0)];
        let counts: Vec<_> = sizes(&meshes, [false; 4].into_iter())
            .map(|size| size.index_count)
            .collect();
        assert_eq!(counts, [Some(6), Some(6), Some(0), Some(0)]);
    }

    // Plausible defect: a model placed in the ray source past 4 GiB (Metal
    // binds a source that large) handed to the BLAS build, whose index
    // offset wgpu 30 takes in `u32` bytes: it refuses the frame's build
    // (`OffsetLimitedTo4GB`), an uncaptured error that panics the game. The
    // oracle is wgpu's rule: a geometry's index offset in bytes below 4 GiB.
    #[wasm_bindgen_test(unsupported = test)]
    fn indices_past_four_gibibytes_are_left_out() {
        let limits =
            wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
        let mesh = |indices| RayMeshWords {
            vertices: 0,
            vertex_count: 3,
            indices,
            index_count: 3,
        };
        assert!(fits(&[mesh(0)], &limits));
        assert!(fits(&[mesh((1 << 30) - 1)], &limits));
        assert!(!fits(&[mesh(1 << 30)], &limits));
        assert!(!fits(&[mesh(0), mesh(1 << 31)], &limits));
    }
}
