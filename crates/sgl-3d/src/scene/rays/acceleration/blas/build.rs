//! One BLAS's build: its geometries over the ray source, each opaque or
//! not under the form in effect, where each one's vertices and indices
//! start, whether the device holds it, and its creation.
use super::super::allocated;
use crate::content::identity::{InstanceId, ModelId};
use crate::scene::models::Model;
use crate::scene::ray_class::RayClass;
use crate::scene::rays::{RayMeshWords, VERTEX_WORDS};
use crate::shading::RayQueryForm;

/// Rigid and deformed builds use the same order as the shader's remap.
pub(super) fn geometries(model: &Model) -> impl Iterator<Item = (usize, &RayMeshWords)> {
    model
        .blas_meshes
        .iter()
        .map(|&id| (id as usize, &model.ray_meshes[id as usize]))
}

pub(super) fn vertices(model: &Model) -> u32 {
    geometries(model).map(|(_, mesh)| mesh.vertex_count).sum()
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
        candidate_masks: bool,
        has_snapshot: bool,
        displaced: bool,
    },
}

/// GPU-to-GPU copy from the scene source's current deformed slots into the
/// ray-instance buffer's persistent snapshot for one rebuilt deforming BLAS.
#[derive(Clone, Copy)]
pub(in super::super) struct SnapshotCopy {
    pub src_positions: u32,
    pub src_normals: u32,
    pub dst_positions: u32,
    pub dst_normals: u32,
    pub vertices: u32,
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
    pub(in super::super) snapshot_copy: Option<SnapshotCopy>,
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
pub(super) fn fits<'a>(
    meshes: impl Iterator<Item = &'a RayMeshWords>,
    limits: &wgpu::Limits,
) -> bool {
    let mut triangles = 0u64;
    for (index, mesh) in meshes.enumerate() {
        triangles += u64::from(mesh.index_count / 3);
        if index >= limits.max_blas_geometry_count as usize
            || triangles > u64::from(limits.max_blas_primitive_count)
            || mesh.vertex_count > limits.max_blas_primitive_count
            || mesh.indices > INDEX_WORD_LIMIT
            || mesh.index_count > INDEX_WORD_LIMIT
        {
            return false;
        }
    }
    true
}

/// Wicked Engine clears FLAG_OPAQUE for alpha testing (wiScene.cpp 4232–4244).
/// Only the candidate query reports masked triangles to the shader. Like
/// the portable BVH, take whole triangles only (wgpu InvalidIndexCount).
pub(super) fn sizes(
    model: &Model,
    form: RayQueryForm,
) -> impl Iterator<Item = wgpu::BlasTriangleGeometrySizeDescriptor> + '_ {
    geometries(model).map(move |(id, mesh)| wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: mesh.vertex_count,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(mesh.index_count / 3 * 3),
        flags: if form == RayQueryForm::Candidates && model.meshes[id].ray_class == RayClass::Masked
        {
            wgpu::AccelerationStructureGeometryFlags::empty()
        } else {
            wgpu::AccelerationStructureGeometryFlags::OPAQUE
        },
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
    sizes.extend(self::sizes(model, form));
    let blas = create(
        device,
        "scene model BLAS",
        &sizes,
        wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
            | wgpu::AccelerationStructureFlags::ALLOW_COMPACTION,
    )?;
    starts.extend(geometries(model).map(|(_, mesh)| {
        debug_assert_eq!(mesh.vertices % VERTEX_WORDS, 0, "a vertex block is aligned");
        GeometryStart {
            first_vertex: mesh.vertices / VERTEX_WORDS,
            first_index: mesh.indices,
        }
    }));
    Some(BlasBuild {
        built: Built::Model {
            id,
            geometry: model.blas_revision,
            vertices: vertices(model),
        },
        blas,
        sizes,
        starts,
        stride: u64::from(VERTEX_WORDS) * 4,
        snapshot_copy: None,
    })
}

#[cfg(test)]
mod tests {
    use super::fits;
    use crate::scene::rays::RayMeshWords;
    use wasm_bindgen_test::wasm_bindgen_test;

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
        assert!(fits([mesh(0)].iter(), &limits));
        assert!(fits([mesh((1 << 30) - 1)].iter(), &limits));
        assert!(!fits([mesh(1 << 30)].iter(), &limits));
        assert!(!fits([mesh(0), mesh(1 << 31)].iter(), &limits));
    }
}
