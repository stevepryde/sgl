//! Prepared geometry (the architecture's "Prepared geometry"): everything
//! of building a model that depends only on its meshes, done without a
//! device or a scene, so a game prepares its models on whichever threads
//! it chooses and `Scene::add_model` and `set_model` only place and copy
//! them (`models`).
use super::deformation::{self, PreparedDeformation};
use super::mesh_ranges::{INDICES_PER_LEAF, MeshRanges};
use super::rays::{self, PreparedRayModel, RayMesh};
use super::shadow_clusters::ClusteredIndices;
use super::{RayData, SceneError};
use crate::asset::{self, Vertex};
use crate::content::identity::MaterialId;
use crate::content::model::ModelMesh;
use crate::counters::{BuildStep, step};
use crate::shading::culling::MAX_MESH_SECTIONS;
use crate::shading::packed_vertex::UvRect;
use crate::shading::vertex::CasterVertex;
use glam::{Vec2, Vec3};

/// A model's geometry, prepared for `Scene::add_model` or `Scene::set_model`
/// by `PreparedModel::new`, which needs no device and no scene: build it on
/// any thread and give it to the scene on the one that edits it. The
/// operation consumes it.
pub struct PreparedModel {
    ray_data: RayData,
    pub(super) ray_displacement: bool,
    pub(super) bounds: [Vec3; 2],
    pub(super) meshes: Vec<PreparedMesh>,
    pub(super) rays: PreparedRayModel,
    pub(super) deformation: Option<PreparedDeformation>,
}

/// Capabilities of a prepared model. Its ray-data mode must match the scene
/// that takes it; existing constructors retain ray data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreparedModelOptions {
    pub ray_data: RayData,
}

/// One mesh of a prepared model.
pub(super) struct PreparedMesh {
    pub material: MaterialId,
    /// Every vertex has an authored tangent frame.
    pub tangents: bool,
    pub outline: Option<crate::shading::material_outline::Stream>,
    /// Its shadow casters' positions; none when its model deforms, whose
    /// instances' casters read their deformed positions from the ray source.
    pub positions: Vec<CasterVertex>,
    pub indices: Vec<u32>,
    pub ranges: MeshRanges,
    /// Every section's triangles pair (`rays::paired`).
    pub pairs: bool,
    /// None without triangles.
    pub clusters: Option<ClusteredIndices>,
}

/// `vertices` and `indices` as a mesh: indices name vertices, positions
/// and both UV sets are finite, each UV rectangle has a finite extent,
/// and normals are finite and not zero, as a packed vertex needs
/// (`shading::packed_vertex`): its frame a normal, and its UVs fractions of
/// their mesh's rectangle, which an infinite extent collapses onto its
/// corner. Returns whether every vertex has an authored tangent frame.
pub(super) fn validate_geometry(vertices: &[Vertex], indices: &[u32]) -> Result<bool, SceneError> {
    if indices
        .iter()
        .any(|&index| index as usize >= vertices.len())
    {
        return Err(SceneError::IndexOutOfRange);
    }
    if !vertices.iter().all(|vertex| {
        (vertex.position.iter())
            .chain(&vertex.uv)
            .chain(&vertex.uv1)
            .all(|x| x.is_finite())
            && Vec3::from_array(vertex.normal)
                .as_dvec3()
                .try_normalize()
                .is_some()
    }) || [
        UvRect::of(vertices.iter().map(|vertex| vertex.uv)),
        UvRect::of(vertices.iter().map(|vertex| vertex.uv1)),
    ]
    .iter()
    .any(|rect| !Vec2::from_array(rect.extent).is_finite())
    {
        return Err(SceneError::NonFiniteGeometry);
    }
    Ok(asset::tangent_frames(vertices))
}

/// Whether a mesh of `triangles` holds at most `MAX_MESH_SECTIONS`
/// sections, the most a GPU-built list's section cull strides over.
pub(crate) fn fits_sections(triangles: usize) -> bool {
    triangles.div_ceil(INDICES_PER_LEAF / 3) <= MAX_MESH_SECTIONS as usize
}

impl PreparedModel {
    /// Prepare extrusion data for all meshes using these materials, including
    /// materials that will only acquire an outline through a later edit.
    pub fn with_material_outlines(mut self, materials: &[MaterialId]) -> Result<Self, SceneError> {
        for (i, m) in self.meshes.iter_mut().enumerate() {
            if m.indices.len() >= 3 && materials.contains(&m.material) && m.outline.is_none() {
                m.outline = Some(super::outline_geometry::prepare(
                    self.rays.vertices(i),
                    &m.indices,
                    self.deformation.as_ref().filter(|d| d.deforms(i)),
                    i,
                )?);
            }
        }
        Ok(self)
    }

    /// `meshes`, an ordered list each drawn with a material of the scene
    /// that will take them, prepared: validated (indices name vertices,
    /// positions, UVs and normals are as `Vertex` requires, a deformation
    /// fits its vertices, a mesh
    /// holds at most 65,536 sections of 128 triangles), with each mesh's
    /// culling hierarchy, whose leaves are its sections, and shadow-caster
    /// clusters, a portable BVH for a rigid model, and its ray-source words
    /// (including section tables) and shadow-caster geometry packed. What needs the
    /// scene or the device (its materials, the device's limits) is checked
    /// when it is added.
    pub fn new(meshes: Vec<ModelMesh>) -> Result<Self, SceneError> {
        Self::with_options(meshes, PreparedModelOptions::default())
    }

    /// Prepares geometry for a scene with the same ray-data capability.
    /// Disabled skips the model BVH, retaining the shared raster source.
    pub fn with_options(
        meshes: Vec<ModelMesh>,
        options: PreparedModelOptions,
    ) -> Result<Self, SceneError> {
        let streams = vec![Vec::new(); meshes.len()];
        Self::prepare(meshes, streams, options)
    }

    /// Retain the topology and packed attributes of one rigid mesh so its
    /// instances can supply displaced positions to rays. No GPU work until
    /// a registered instance is in reach of a ray consumer.
    pub fn with_ray_displacement(mut self) -> Result<Self, SceneError> {
        if self.ray_data == RayData::Disabled
            || self.deformation.is_some()
            || self.meshes.len() != 1
            || self.meshes[0].indices.len() < 3
        {
            return Err(SceneError::InvalidRayDisplacement);
        }
        self.ray_displacement = true;
        Ok(self)
    }

    /// The ray-data capability this model was prepared for.
    pub fn ray_data(&self) -> RayData {
        self.ray_data
    }

    /// `meshes` prepared as `new` prepares them, each with the data its
    /// material's shader reads per vertex (`MaterialVertex::shader_data`):
    /// `shader_data[i]` is mesh `i`'s, empty for none, whose vertices read
    /// zero, or one entry per vertex, held beside its vertices once, 16
    /// bytes a vertex. A mesh given another count is refused
    /// (`SceneError::ShaderDataLength`).
    pub fn with_shader_data(
        meshes: Vec<ModelMesh>,
        shader_data: Vec<Vec<[f32; 4]>>,
    ) -> Result<Self, SceneError> {
        Self::with_shader_data_and_options(meshes, shader_data, PreparedModelOptions::default())
    }

    /// `with_shader_data` with an explicit capability matching its scene.
    pub fn with_shader_data_and_options(
        meshes: Vec<ModelMesh>,
        shader_data: Vec<Vec<[f32; 4]>>,
        options: PreparedModelOptions,
    ) -> Result<Self, SceneError> {
        if let Some(mesh) = (0..meshes.len().max(shader_data.len())).find(|&index| {
            match (meshes.get(index), shader_data.get(index)) {
                (Some(mesh), Some(data)) => !data.is_empty() && data.len() != mesh.vertices.len(),
                _ => true,
            }
        }) {
            return Err(SceneError::ShaderDataLength { mesh });
        }
        Self::prepare(meshes, shader_data, options)
    }

    fn prepare(
        meshes: Vec<ModelMesh>,
        shader_data: Vec<Vec<[f32; 4]>>,
        options: PreparedModelOptions,
    ) -> Result<Self, SceneError> {
        let tangents = step(BuildStep::Validate, || {
            if !meshes
                .iter()
                .all(|mesh| fits_sections(mesh.indices.len() / 3))
            {
                return Err(SceneError::TooManySections);
            }
            let tangents = meshes
                .iter()
                .map(|mesh| validate_geometry(&mesh.vertices, &mesh.indices))
                .collect::<Result<Vec<_>, _>>()?;
            deformation::validate(&meshes)?;
            Ok::<_, SceneError>(tangents)
        })?;
        let ranges: Vec<_> = step(BuildStep::Ranges, || {
            #[cfg(not(target_arch = "wasm32"))]
            if meshes.len() >= 2 {
                return std::thread::scope(|scope| {
                    let handles: Vec<_> = meshes
                        .iter()
                        .map(|mesh| scope.spawn(|| MeshRanges::new(&mesh.vertices, &mesh.indices)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                        .collect()
                });
            }
            meshes
                .iter()
                .map(|mesh| MeshRanges::new(&mesh.vertices, &mesh.indices))
                .collect()
        });
        let ray_meshes: Vec<_> = meshes
            .iter()
            .zip(&ranges)
            .zip(&shader_data)
            .map(|((mesh, ranges), shader_data)| RayMesh {
                vertices: &mesh.vertices,
                indices: &mesh.indices,
                ranges,
                shader_data,
            })
            .collect();
        let deformation = step(BuildStep::Pack, || PreparedDeformation::new(&meshes));
        let deforms = deformation.is_some();
        // Portable rays skip deforming instances. Hardware traces their
        // deformed positions with the original mesh records and indices.
        let build_bvh = options.ray_data == RayData::Enabled && !deforms;
        let bounds = meshes.iter().flat_map(|mesh| &mesh.vertices).fold(
            [Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)],
            |bounds, vertex| {
                let p = Vec3::from_array(vertex.position);
                [bounds[0].min(p), bounds[1].max(p)]
            },
        );
        #[cfg(not(target_arch = "wasm32"))]
        let (rays, clusters_list) = std::thread::scope(|scope| {
            let clusters_handle = scope.spawn(|| {
                if meshes.len() >= 2 {
                    std::thread::scope(|inner| {
                        let hs: Vec<_> = meshes
                            .iter()
                            .map(|mesh| {
                                inner.spawn(|| ClusteredIndices::new(&mesh.vertices, &mesh.indices))
                            })
                            .collect();
                        hs.into_iter()
                            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                            .collect::<Vec<_>>()
                    })
                } else {
                    meshes
                        .iter()
                        .map(|mesh| ClusteredIndices::new(&mesh.vertices, &mesh.indices))
                        .collect()
                }
            });
            let rays = rays::prepare_model(&ray_meshes, build_bvh);
            let clusters = step(BuildStep::Clusters, || {
                clusters_handle
                    .join()
                    .unwrap_or_else(|p| std::panic::resume_unwind(p))
            });
            (rays, clusters)
        });
        #[cfg(target_arch = "wasm32")]
        let (rays, clusters_list) = (
            rays::prepare_model(&ray_meshes, build_bvh),
            meshes
                .iter()
                .map(|mesh| {
                    step(BuildStep::Clusters, || {
                        ClusteredIndices::new(&mesh.vertices, &mesh.indices)
                    })
                })
                .collect::<Vec<_>>(),
        );
        let meshes = meshes
            .into_iter()
            .zip(tangents)
            .zip(ranges)
            .zip(clusters_list)
            .map(|(((mesh, tangents), ranges), clusters)| {
                let positions = step(BuildStep::Pack, || {
                    if deforms {
                        Vec::new()
                    } else {
                        mesh.vertices
                            .iter()
                            .map(|vertex| CasterVertex {
                                position: vertex.position,
                            })
                            .collect()
                    }
                });
                let pairs = ranges.sections().all(|(_, section)| {
                    rays::paired(&mesh.indices[section.start as usize..section.end as usize])
                });
                PreparedMesh {
                    material: mesh.material,
                    tangents,
                    outline: None,
                    positions,
                    ranges,
                    pairs,
                    clusters,
                    indices: mesh.indices,
                }
            })
            .collect();
        Ok(Self {
            ray_data: options.ray_data,
            ray_displacement: false,
            bounds,
            meshes,
            rays,
            deformation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::content::identity::Identity;
    use wasm_bindgen_test::wasm_bindgen_test;

    // The same geometry in all three cases. Skinning just the second mesh
    // must skip the whole tree without losing the shared vertex streams.
    #[wasm_bindgen_test(unsupported = test)]
    fn only_rigid_ray_enabled_models_build_a_portable_bvh() {
        use crate::deformation::Influence;

        let vertices: Vec<_> = (0..768)
            .map(|i| Vertex {
                position: [
                    (i / 3) as f32,
                    (i % 3 == 1) as u8 as f32,
                    (i % 3 == 2) as u8 as f32,
                ],
                uv1: [i as f32, 1.],
                normal: [0., 0., 1.],
                ..bytemuck::Zeroable::zeroed()
            })
            .collect();
        let mesh = ModelMesh {
            indices: (0..vertices.len() as u32).collect(),
            vertices,
            material: MaterialId::issue(0, 0),
            deformation: Default::default(),
        };
        let shader_data = vec![[1., 2., 3., 4.]; mesh.vertices.len()];
        let prepare = |second, ray_data| {
            let before = crate::counters::snapshot();
            let model = PreparedModel::with_shader_data_and_options(
                vec![mesh.clone(), second],
                vec![Vec::new(), shader_data.clone()],
                PreparedModelOptions { ray_data },
            )
            .unwrap();
            (model, crate::counters::snapshot().since(&before))
        };
        let (enabled, delta) = prepare(mesh.clone(), RayData::Enabled);
        assert_eq!(delta.step(BuildStep::RayBvh).calls, 1);
        let (disabled, delta) = prepare(mesh.clone(), RayData::Disabled);
        assert_eq!(delta.step(BuildStep::RayBvh).calls, 0);
        assert!(delta.step(BuildStep::Ranges).calls > 0);
        assert!(delta.step(BuildStep::Clusters).calls > 0);
        assert_eq!(enabled.rays.words(), disabled.rays.words());
        assert_eq!(
            enabled.meshes[0].positions.len(),
            disabled.meshes[0].positions.len()
        );
        assert_eq!(enabled.meshes[0].indices, disabled.meshes[0].indices);
        assert!(disabled.meshes[0].clusters.is_some());

        let mut skinned = mesh.clone();
        skinned.deformation.influences = vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.],
            };
            skinned.vertices.len()
        ];
        let (mixed, delta) = prepare(skinned, RayData::Enabled);
        assert_eq!(delta.step(BuildStep::RayBvh).calls, 0);
        assert_eq!(mixed.rays.words(), disabled.rays.words());
    }

    /// One mesh of triangles at `vertices`, three to a triangle.
    fn model(vertices: Vec<Vertex>) -> Result<PreparedModel, SceneError> {
        PreparedModel::new(vec![ModelMesh {
            material: MaterialId::issue(0, 0),
            indices: (0..vertices.len() as u32).collect(),
            vertices,
            deformation: Default::default(),
        }])
    }

    // Individually finite weights can still overflow their f32 sum. The
    // validator must reject that before normalization loses every influence.
    #[wasm_bindgen_test(unsupported = test)]
    fn overflowing_skin_weight_sums_are_rejected() {
        use crate::deformation::{Influence, MeshDeformation};
        let mut mesh = ModelMesh {
            material: MaterialId::issue(0, 0),
            vertices: vec![vertex([0., 0., 1.])],
            indices: Vec::new(),
            deformation: MeshDeformation {
                influences: vec![Influence {
                    joints: [0; 4],
                    weights: [f32::MAX, f32::MAX, 0., 0.],
                }],
                morph_targets: Vec::new(),
            },
        };
        assert!(matches!(
            deformation::validate(std::slice::from_ref(&mesh)),
            Err(SceneError::InvalidDeformation)
        ));
        mesh.deformation.influences[0].weights = [f32::MAX, 0., 0., 0.];
        assert!(deformation::validate(&[mesh]).is_ok());
    }

    fn vertex(normal: [f32; 3]) -> Vertex {
        Vertex {
            position: [0.; 3],
            normal,
            ..bytemuck::Zeroable::zeroed()
        }
    }

    // Plausible defects: a vertex whose normal has no frame reaching the
    // encoder, which cannot pack it, or a non-finite UV in either set
    // collapsing its whole mesh's packed UVs onto one texel (#584).
    // The vertex encoding contract rejects either as non-finite geometry.
    #[wasm_bindgen_test(unsupported = test)]
    fn unpackable_vertices_are_refused() {
        let unit = [0., 0., 1.];
        assert!(model(vec![vertex(unit); 3]).is_ok());
        for normal in [[0.; 3], [f32::NAN, 0., 1.], [f32::INFINITY, 0., 0.]] {
            assert!(matches!(
                model(vec![vertex(unit), vertex(normal), vertex(unit)]),
                Err(SceneError::NonFiniteGeometry)
            ));
        }
        let with = |uv: [f32; 2], uv1: [f32; 2]| {
            let mut vertices = vec![vertex(unit); 3];
            vertices[1].uv = uv;
            vertices[1].uv1 = uv1;
            model(vertices)
        };
        assert!(with([-1e30, 1e30], [-1., 2.]).is_ok());
        // Finite UVs whose rectangle's extent overflows f32 collapse as an
        // infinite one does.
        let mut spanning = vec![vertex(unit); 3];
        spanning[0].uv = [-3e38, 0.];
        spanning[1].uv = [3e38, 0.];
        assert!(matches!(
            model(spanning),
            Err(SceneError::NonFiniteGeometry)
        ));
        for (uv, uv1) in [
            ([f32::INFINITY, 0.], [0.; 2]),
            ([0., f32::NAN], [0.; 2]),
            ([0.; 2], [f32::NEG_INFINITY, 0.]),
            ([0.; 2], [0., f32::NAN]),
        ] {
            assert!(matches!(with(uv, uv1), Err(SceneError::NonFiniteGeometry)));
        }
    }

    // The packed vertex does not grow for a second UV set: a mesh keeps
    // one only where a vertex's `uv1` is not zero, as a stream after its
    // geometry (its rectangle, then a word a vertex), which its record's
    // twelfth word names. Plausible defects: every mesh paying for the
    // stream, the record naming it wrongly, or the set packed across the
    // first set's rectangle. Oracle, by hand: `uv1` (2, 10), (4, 10) and
    // (2, 30) span the rectangle from (2, 10) over (2, 20), so they pack
    // as the 16-bit fractions (0, 0), (1, 0) and (0, 1).
    #[wasm_bindgen_test(unsupported = test)]
    fn a_second_uv_set_is_a_stream_only_a_mesh_that_has_one_keeps() {
        let mesh = |second: [[f32; 2]; 3]| ModelMesh {
            vertices: [[0., 0.], [1., 0.], [0., 1.]]
                .into_iter()
                .zip(second)
                .map(|([x, y], uv1)| Vertex {
                    position: [x, y, 0.],
                    normal: [0., 0., 1.],
                    uv: [x * 7., y * 9.],
                    uv1,
                    color: [1.; 4],
                    ..bytemuck::Zeroable::zeroed()
                })
                .collect(),
            indices: vec![0, 1, 2],
            material: MaterialId::issue(0, 0),
            deformation: Default::default(),
        };
        let options = PreparedModelOptions {
            ray_data: RayData::Disabled,
        };
        let words = |second| {
            PreparedModel::with_options(vec![mesh(second)], options)
                .unwrap()
                .rays
                .words()
                .to_vec()
        };
        let plain = words([[0.; 2]; 3]);
        let second = words([[2., 10.], [4., 10.], [2., 30.]]);
        // Its record's twelfth word: none, and where the stream starts.
        assert_eq!(plain[11], 0);
        assert_eq!(second.len(), plain.len() + 4 + 3);
        let stream = second.len() - 7;
        assert_eq!(second[11] as usize, stream);
        assert_eq!(second[..11], plain[..11]);
        assert_eq!(second[12..stream], plain[12..]);
        let rectangle: &[f32] = bytemuck::cast_slice(&second[stream..stream + 4]);
        assert_eq!(rectangle, [2., 10., 2., 20.]);
        assert_eq!(second[stream + 4..], [0, 0xffff, 0xffff << 16]);
    }
}
