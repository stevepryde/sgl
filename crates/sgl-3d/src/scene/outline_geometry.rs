//! Equal-position accumulation adapted from Godot Mesh::create_outline,
//! ed1daf0bf001b61586d9930840f2f1394092c079 scene/resources/mesh.cpp.
//! Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md).
//! Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur. MIT, see LICENSE-godot.txt.
//! Preserve split attributes, weighting by corner angle so tessellation
//! doesn't bias the result. Evaluate animated groups in the vertex shader.
use super::{PreparedModel, Scene, SceneError, deformation::PreparedDeformation, models::Mesh};
use crate::{
    MaterialId,
    shading::{
        material_outline::{self, MAX_INCIDENT_FACES},
        packed_vertex::PackedVertex,
    },
};
use glam::DVec3;
use std::collections::{BTreeMap, HashMap};

pub(super) fn coordinate(v: f32) -> u32 {
    if v == 0. { 0 } else { v.to_bits() }
}

#[derive(Default)]
struct Group {
    first: u32,
    normal: DVec3,
    abs_normal: DVec3,
    corners: Vec<u32>,
}

pub(super) fn prepare(
    vertices: &[PackedVertex],
    indices: &[u32],
    deformation: Option<&PreparedDeformation>,
    mesh: usize,
) -> Result<material_outline::Stream, SceneError> {
    let mut weld = HashMap::new();
    let mut groups = Vec::<Group>::new();
    let mut stream = Vec::with_capacity(vertices.len());
    for (i, v) in vertices.iter().enumerate() {
        let mut key = v.position.map(coordinate).to_vec();
        if let Some(d) = deformation {
            d.position_key(mesh, i, &mut key);
        }
        stream.push(*weld.entry(key).or_insert_with(|| {
            let at = groups.len() as u32;
            groups.push(Group {
                first: i as u32,
                ..Default::default()
            });
            at
        }));
    }
    for (t, tri) in indices.chunks_exact(3).enumerate() {
        let point = |j: usize| glam::Vec3::from(vertices[tri[j % 3] as usize].position).as_dvec3();
        for j in 0..3 {
            let g = &mut groups[stream[tri[j] as usize] as usize];
            if deformation.is_some() {
                // A pathological fan gets no expansion as a whole, never per-copy truncation.
                if g.corners.len() <= MAX_INCIDENT_FACES {
                    g.corners.push((t * 3 + j) as u32);
                }
            } else {
                let a = point(j + 1) - point(j);
                let b = point(j + 2) - point(j);
                let cross = a.cross(b);
                if let Some(n) = cross.try_normalize() {
                    let weighted = n * cross.length().atan2(a.dot(b));
                    g.normal += weighted;
                    g.abs_normal += weighted.abs();
                }
            }
        }
    }
    if deformation.is_some() {
        let mut offsets = Vec::with_capacity(groups.len());
        for group in groups {
            offsets.push(u32::try_from(stream.len()).map_err(|_| SceneError::DeviceLimit)?);
            let corners = if group.corners.len() > MAX_INCIDENT_FACES {
                &[][..]
            } else {
                &group.corners
            };
            stream.extend([group.first, corners.len() as u32]);
            stream.extend_from_slice(corners);
        }
        for word in &mut stream[..vertices.len()] {
            *word = offsets[*word as usize];
        }
    } else {
        for word in &mut stream {
            let group = &groups[*word as usize];
            *word = material_outline::pack(group.normal, group.abs_normal);
        }
    }
    Ok(material_outline::Stream {
        words: stream.into_boxed_slice(),
        deforming: deformation.is_some(),
    })
}

impl Mesh {
    pub(super) fn require_outline(&self) -> Result<(), SceneError> {
        if self.count >= 3 && self.outline.is_none() {
            return Err(SceneError::MissingOutlineGeometry);
        }
        Ok(())
    }
}
#[derive(Default)]
pub(crate) struct Outlines {
    dirty: bool,
    pub groups: HashMap<MaterialId, wgpu::BindGroup>,
}
impl Outlines {
    pub(super) fn invalidate(&mut self) {
        self.groups.clear();
        self.dirty = true;
    }
}

impl Scene {
    pub(super) fn validate_outline_model(&self, model: &PreparedModel) -> Result<(), SceneError> {
        for mesh in &model.meshes {
            if mesh.indices.len() >= 3
                && mesh.outline.is_none()
                && self.materials.get(mesh.material)?.values.outline.is_some()
            {
                return Err(SceneError::MissingOutlineGeometry);
            }
        }
        Ok(())
    }

    pub(super) fn prepare_outlines(&mut self, device: &wgpu::Device) {
        if !std::mem::take(&mut self.outlines.dirty) || !self.materials.counts.holds_outlines() {
            return;
        }
        let mut streams = BTreeMap::new();
        let mut inks = HashMap::new();
        for (_, model) in self.models.slots.iter() {
            for (i, m) in model.meshes.iter().enumerate() {
                let Some(ink) = self.drawn_material(m.material).values.outline else {
                    continue;
                };
                for (model, i) in std::iter::once((model, i))
                    .chain(m.lods.iter().map(|l| (self.drawn_model(l.model), l.mesh)))
                {
                    if let Some(data) = &model.meshes[i].outline {
                        let mesh = model.ray_meshes[i];
                        streams.insert(
                            model.ray.mesh_word(i),
                            (mesh.vertex_count, mesh.index_count, data),
                        );
                        inks.insert(m.material, ink);
                    }
                }
            }
        }
        if streams.is_empty() {
            return;
        }
        let words = material_outline::encode(streams);
        let buffer = |usage, contents: &[u8]| {
            crate::counters::buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("material outline"),
                    contents,
                    usage,
                },
            )
        };
        let geometry = buffer(wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&words));
        let layout = material_outline::layout(device);
        for (id, ink) in inks {
            let params = buffer(
                wgpu::BufferUsages::UNIFORM,
                bytemuck::bytes_of(&material_outline::OutlineInk {
                    color: ink.color,
                    width: ink.width,
                    limits: [ink.min_pixels, ink.max_pixels],
                    padding: [0.; 2],
                }),
            );
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material outline"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: material_outline::GEOMETRY,
                        resource: geometry.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: material_outline::INK,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            self.outlines.groups.insert(id, group);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{MaterialOutline, test_support as ts};
    #[test]
    fn split_cube_corners_follow_the_diagonal_under_either_triangulation() {
        let mut cube = ts::cube().meshes.remove(0);
        let vertices: Vec<_> = cube
            .vertices
            .iter()
            .map(|v| PackedVertex {
                position: v.position,
                ..Default::default()
            })
            .collect();
        for _ in 0..2 {
            let stream = prepare(&vertices, &cube.indices, None, 0).unwrap();
            for (v, word) in vertices.iter().zip(stream.words) {
                let [x, y, z] = v.position;
                // A diagonal intersects the octahedron at (±1/3,±1/3,±1/3).
                // The lower hemisphere folds its two coordinates out to ±2/3.
                let value = if z > 0. { 10922 } else { 21845 };
                for (axis, packed) in [(x, word as i16), (y, (word >> 16) as i16)] {
                    assert_eq!(packed, if axis > 0. { value } else { -value });
                }
            }
            for face in cube.indices.chunks_exact_mut(6) {
                let a = face[0];
                face.copy_from_slice(&[a, a + 1, a + 3, a + 1, a + 2, a + 3]);
            }
        }
    }
    #[test]
    fn split_corners_share_only_matching_position_deformations() {
        use crate::content::identity::Identity;
        use crate::deformation::{Influence, MorphDelta, MorphTarget};
        let mut cube = ts::cube().meshes.remove(0);
        let corner = cube.vertices[0].position;
        let copies: Vec<_> = cube
            .vertices
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.position == corner).then_some(i))
            .collect();
        let [a, b, c] = copies[..] else {
            panic!("three faces meet at a cube corner")
        };
        for change_joint in [false, true] {
            let mut skin = vec![
                Influence {
                    joints: [0, 1, 0, 0],
                    weights: [3., 17., 0., 0.]
                };
                cube.vertices.len()
            ];
            skin[b] = Influence {
                joints: [0, 0, 1, 0],
                weights: [1., 2., 17., 0.],
            };
            let mut deltas = vec![
                MorphDelta {
                    position: [0.; 3],
                    normal: [0.; 3],
                    tangent: [0.; 3]
                };
                cube.vertices.len()
            ];
            deltas[b].normal[0] = 1.;
            if change_joint {
                skin[c].joints[0] = 2;
            } else {
                deltas[c].position[0] = 1.;
            }
            cube.deformation.influences = skin;
            cube.deformation.morph_targets = vec![MorphTarget { weight: 0, deltas }];
            let id = MaterialId::issue(0, 1);
            let prepared = PreparedModel::new(vec![crate::ModelMesh {
                vertices: cube.vertices.clone(),
                indices: cube.indices.clone(),
                deformation: cube.deformation.clone(),
                material: id,
            }])
            .unwrap()
            .with_material_outlines(&[id])
            .unwrap();
            let stream = &prepared.meshes[0].outline.as_ref().unwrap().words;
            assert_eq!(
                stream[a], stream[b],
                "normal deltas and repeated proportional joint weights leave the seam closed"
            );
            assert_ne!(
                stream[a], stream[c],
                "separately moving faces must have independent adjacency"
            );
        }
    }
    #[test]
    fn rigid_fan_in_a_skinned_model_keeps_its_packed_direction() {
        use crate::content::identity::Identity;
        use crate::deformation::Influence;
        let material = MaterialId::issue(0, 1);
        let cube = ts::cube().meshes.remove(0);
        let skinned = crate::ModelMesh {
            material,
            deformation: crate::deformation::MeshDeformation {
                influences: vec![
                    Influence {
                        joints: [0; 4],
                        weights: [1., 0., 0., 0.]
                    };
                    cube.vertices.len()
                ],
                ..Default::default()
            },
            vertices: cube.vertices,
            indices: cube.indices,
        };
        let mut vertex = skinned.vertices[0];
        vertex.position = [0.; 3];
        vertex.normal = [0., 0., 1.];
        let mut vertices = vec![vertex];
        let mut indices = Vec::new();
        for i in 0..129 {
            let (y, x) = (std::f32::consts::TAU * i as f32 / 129.).sin_cos();
            vertex.position = [x, y, 0.];
            vertices.push(vertex);
            indices.extend([0, i + 1, (i + 1) % 129 + 1]);
        }
        let fan = crate::ModelMesh {
            material,
            vertices,
            indices,
            deformation: Default::default(),
        };
        let model = PreparedModel::new(vec![skinned, fan])
            .unwrap()
            .with_material_outlines(&[material])
            .unwrap();
        let fan = model.meshes[1].outline.as_ref().unwrap();
        // Every incident face points along +Z, the origin of the octahedral map.
        assert!(!fan.deforming);
        assert_eq!(fan.words[0], 0);
    }

    #[test]
    fn stationary_ink_edit_leaves_one_bound_per_instance() {
        let Some((device, queue)) = ts::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let mut cube = ts::cube();
        cube.materials[0].outline = Some(Default::default());
        let ids = scene.add_asset(&device, &queue, cube).unwrap();
        for i in 0..513 {
            let mut state = crate::InstanceState::new(ids.model);
            state.pose = glam::Mat4::from_translation(glam::Vec3::X * i as f32);
            scene
                .add_instance(&device, &queue, state, crate::Mobility::Static)
                .unwrap();
        }
        scene.test_frame(&device, &queue);
        let mut m = scene.material(ids.materials[0]).unwrap();
        m.base[0] = 0.5;
        m.alpha = crate::AlphaMode::Mask { cutoff: 0.4 };
        m.outline.as_mut().unwrap().color = [1., 0., 0.];
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        let attempt = scene.begin_frame(&device, &queue);
        assert!(!scene.footprints.overflowed());
        assert_eq!(scene.footprints.bounds().count(), 513);
        // Overlapping edit before the submitted frame finishes must not overflow.
        m.outline.as_mut().unwrap().color = [0., 1., 0.];
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        assert!(!scene.footprints.overflowed());
        scene.finish_frame(attempt);
        let next = scene.begin_frame(&device, &queue);
        assert!(!scene.footprints.overflowed());
        assert_eq!(scene.footprints.bounds().count(), 513);
        scene.finish_frame(next);
        assert!(scene.footprints.is_empty());
    }

    #[test]
    fn discarded_live_overflow_clears_when_poses_coalesce_on_retry() {
        let Some((device, queue)) = ts::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let mut cube = ts::cube();
        cube.materials[0].outline = Some(Default::default());
        let ids = scene.add_asset(&device, &queue, cube).unwrap();
        let mut moving = Vec::with_capacity(513);
        for i in 0..513 {
            let mut state = crate::InstanceState::new(ids.model);
            state.pose = glam::Mat4::from_translation(glam::Vec3::X * i as f32);
            moving.push(
                scene
                    .add_instance(&device, &queue, state, crate::Mobility::Moving)
                    .unwrap(),
            );
        }
        scene.test_frame(&device, &queue);
        let mut m = scene.material(ids.materials[0]).unwrap();
        m.outline.as_mut().unwrap().color = [1., 0., 0.];
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        for (i, &id) in moving.iter().enumerate() {
            scene
                .set_instance(
                    &queue,
                    id,
                    crate::InstanceState {
                        pose: glam::Mat4::from_translation(glam::Vec3::new(i as f32, 10., 0.)),
                        ..crate::InstanceState::new(ids.model)
                    },
                )
                .unwrap();
        }
        let _discarded = scene.begin_frame(&device, &queue);
        assert!(scene.footprints.overflowed());
        for (i, &id) in moving.iter().enumerate() {
            scene
                .set_instance(
                    &queue,
                    id,
                    crate::InstanceState {
                        pose: glam::Mat4::from_translation(glam::Vec3::X * i as f32),
                        ..crate::InstanceState::new(ids.model)
                    },
                )
                .unwrap();
        }
        let retry = scene.begin_frame(&device, &queue);
        assert!(!scene.footprints.overflowed());
        assert_eq!(scene.footprints.bounds().count(), 513);
        scene.finish_frame(retry);
        assert!(scene.footprints.is_empty());

        // Move 513 instances A -> B, submit, edit ink, then finish: A retires
        // with the in-flight frame so the next frame has only 513 B bounds.
        for (i, &id) in moving.iter().enumerate() {
            scene
                .set_instance(
                    &queue,
                    id,
                    crate::InstanceState {
                        pose: glam::Mat4::from_translation(glam::Vec3::new(i as f32, 20., 0.)),
                        ..crate::InstanceState::new(ids.model)
                    },
                )
                .unwrap();
        }
        let in_flight = scene.begin_frame(&device, &queue);
        m.outline.as_mut().unwrap().color = [0., 0., 1.];
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene.finish_frame(in_flight);
        let after = scene.begin_frame(&device, &queue);
        assert!(!scene.footprints.overflowed());
        assert_eq!(scene.footprints.bounds().count(), 513);
        scene.finish_frame(after);

        // Repeatedly editing, beginning, and discarding with distinct poses
        // must drop discarded-pose bounds and keep backing storage bounded.
        for step in 1..6 {
            for (i, &id) in moving.iter().enumerate() {
                scene
                    .set_instance(
                        &queue,
                        id,
                        crate::InstanceState {
                            pose: glam::Mat4::from_translation(glam::Vec3::new(
                                i as f32,
                                20. + step as f32,
                                0.,
                            )),
                            ..crate::InstanceState::new(ids.model)
                        },
                    )
                    .unwrap();
            }
            let _discarded = scene.begin_frame(&device, &queue);
            m.outline.as_mut().unwrap().color = [step as f32 * 0.1, 0., 1.];
            scene.set_material(&queue, ids.materials[0], m).unwrap();
            for (i, &id) in moving.iter().enumerate() {
                scene
                    .set_instance(
                        &queue,
                        id,
                        crate::InstanceState {
                            pose: glam::Mat4::from_translation(glam::Vec3::new(i as f32, 20., 0.)),
                            ..crate::InstanceState::new(ids.model)
                        },
                    )
                    .unwrap();
            }
            let _retry = scene.begin_frame(&device, &queue);
            assert!(!scene.footprints.overflowed());
            assert_eq!(scene.footprints.departure_count(), 513);
            assert_eq!(scene.footprints.bounds().count(), 513);
        }
        // Finish, reduce reach 100 -> 1, submit, edit colour, finish: next
        // window must carry reach 1, not the retired 100.
        let done = scene.begin_frame(&device, &queue);
        scene.finish_frame(done);
        m.outline.as_mut().unwrap().max_pixels = 100.;
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene.test_frame(&device, &queue);
        m.outline.as_mut().unwrap().max_pixels = 1.;
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        let reduced = scene.begin_frame(&device, &queue);
        m.outline.as_mut().unwrap().color = [0.2, 0.8, 0.3];
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene.finish_frame(reduced);
        let follow = scene.begin_frame(&device, &queue);
        assert!(!scene.footprints.overflowed());
        assert!(scene.footprints.bounds().all(|d| d.reach == 1.));
        scene.finish_frame(follow);
    }

    #[test]
    fn disabling_or_enabling_ink_and_discarded_retries_preserve_exact_bounds() {
        let Some((device, queue)) = ts::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let mut cube = ts::cube();
        cube.materials[0].outline = Some(MaterialOutline {
            max_pixels: 1.,
            ..Default::default()
        });
        let ids = scene.add_asset(&device, &queue, cube).unwrap();
        let first = glam::Mat4::from_translation(glam::Vec3::new(0., 0., -4.));
        let second = glam::Mat4::from_translation(glam::Vec3::new(3., 0., -4.));
        let id = scene
            .add_instance(
                &device,
                &queue,
                crate::InstanceState {
                    pose: first,
                    ..crate::InstanceState::new(ids.model)
                },
                crate::Mobility::Moving,
            )
            .unwrap();
        scene.test_frame(&device, &queue);
        // Enlarge reach at `first`, discard that attempt, move to `second`, retry:
        // `first` must keep its original 1-pixel departure reach, not 100.
        let mut m = scene.material(ids.materials[0]).unwrap();
        m.outline.as_mut().unwrap().max_pixels = 100.;
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        let _discarded = scene.begin_frame(&device, &queue);
        scene
            .set_instance(
                &queue,
                id,
                crate::InstanceState {
                    pose: second,
                    ..crate::InstanceState::new(ids.model)
                },
            )
            .unwrap();
        let retry = scene.begin_frame(&device, &queue);
        let bounds: Vec<_> = scene.footprints.bounds().collect();
        assert!(bounds.iter().any(|d| d.pose == first && d.reach == 1.));
        assert!(bounds.iter().any(|d| d.pose == second && d.reach == 100.));
        drop(bounds);
        scene.finish_frame(retry);

        // Disable ink at `second`, move back to `first`: both poses are marked.
        m.outline = None;
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene
            .set_instance(
                &queue,
                id,
                crate::InstanceState {
                    pose: first,
                    ..crate::InstanceState::new(ids.model)
                },
            )
            .unwrap();
        let attempt = scene.begin_frame(&device, &queue);
        let bounds: Vec<_> = scene.footprints.bounds().collect();
        assert!(bounds.iter().any(|d| d.pose == second && d.reach == 100.));
        assert!(bounds.iter().any(|d| d.pose == first && d.reach == 0.));
        drop(bounds);
        scene.finish_frame(attempt);

        // Enable ink at `first`, move to `second`: both zero-reach `first` and
        // new-reach `second` are marked.
        m.outline = Some(MaterialOutline {
            max_pixels: 4.,
            ..Default::default()
        });
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene
            .set_instance(
                &queue,
                id,
                crate::InstanceState {
                    pose: second,
                    ..crate::InstanceState::new(ids.model)
                },
            )
            .unwrap();
        let attempt = scene.begin_frame(&device, &queue);
        let bounds: Vec<_> = scene.footprints.bounds().collect();
        assert!(bounds.iter().any(|d| d.pose == first && d.reach == 0.));
        assert!(bounds.iter().any(|d| d.pose == second && d.reach == 4.));
        drop(bounds);
        scene.finish_frame(attempt);

        // Settle the instance first so it skips preparation (`rendered = None`),
        // then begin a frame, disable its outline, and finish — the next frame
        // must still mark its 4px rim.
        scene.test_frame(&device, &queue);
        assert_eq!(scene.instances.active(), 0);
        let in_flight = scene.begin_frame(&device, &queue);
        m.outline = None;
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene.finish_frame(in_flight);
        let next = scene.begin_frame(&device, &queue);
        assert!(
            scene
                .footprints
                .bounds()
                .any(|d| d.pose == second && d.reach == 4.)
        );
        scene.finish_frame(next);

        // Adding and immediately removing 1,025 outlined instances before a
        // frame must not retain dead rim entries or overflow.
        m.outline = Some(MaterialOutline {
            max_pixels: 4.,
            ..Default::default()
        });
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        scene.test_frame(&device, &queue);
        for _ in 0..1025 {
            let temp = scene
                .add_instance(
                    &device,
                    &queue,
                    crate::InstanceState::new(ids.model),
                    crate::Mobility::Static,
                )
                .unwrap();
            scene.remove_instance(temp).unwrap();
        }
        let clean = scene.begin_frame(&device, &queue);
        assert!(!scene.footprints.overflowed());
        assert_eq!(scene.footprints.bounds().count(), 0);
        scene.finish_frame(clean);
    }

    #[test]
    fn activation_checks_lods_and_replacement_keeps_the_prepared_model() {
        let Some((d, q)) = ts::device() else { return };
        let mut scene = Scene::new(&d, &q);
        let asset = ts::cube();
        let id = scene.add_materials(&d, &q, &asset.materials, &[]).unwrap()[0];
        let make = || {
            PreparedModel::new(vec![crate::ModelMesh {
                material: id,
                vertices: asset.meshes[0].vertices.clone(),
                indices: asset.meshes[0].indices.clone(),
                deformation: Default::default(),
            }])
            .unwrap()
        };
        let model = scene
            .add_model(&d, &q, make().with_material_outlines(&[id]).unwrap())
            .unwrap();
        let other = scene.add_asset(&d, &q, ts::cube()).unwrap().model;
        let lod = || {
            vec![crate::lod::MeshLod {
                model: other,
                mesh: 0,
                max_error: 0.,
            }]
        };
        scene.set_mesh_lods(model, 0, lod()).unwrap();
        let mut values = scene.material(id).unwrap();
        values.outline = Some(Default::default());
        assert!(matches!(
            scene.set_material(&q, id, values),
            Err(SceneError::MissingOutlineGeometry)
        ));
        scene.set_mesh_lods(model, 0, vec![]).unwrap();
        scene.set_material(&q, id, values).unwrap();
        assert!(matches!(
            scene.set_mesh_lods(model, 0, lod()),
            Err(SceneError::MissingOutlineGeometry)
        ));
        assert!(matches!(
            scene.set_model(&d, &q, model, make()),
            Err(SceneError::MissingOutlineGeometry)
        ));
        scene.test_frame(&d, &q);
        assert!(scene.outlines.groups.contains_key(&id));
    }

    #[test]
    fn invalid_edits_preserve_a_drawable_material() {
        let Some((d, q)) = ts::device() else { return };
        let mut scene = Scene::new(&d, &q);
        let (ids, _) = ts::add_static(&d, &q, &mut scene, ts::cube());
        let id = ids.materials[0];
        let old = scene.material(id).unwrap();
        let mut m = old;
        m.outline = Some(MaterialOutline::default());
        assert!(matches!(
            scene.set_material(&q, id, m),
            Err(SceneError::MissingOutlineGeometry)
        ));
        m.transmission = 0.2;
        assert!(matches!(
            scene.set_material(&q, id, m),
            Err(SceneError::IncompatibleOutline)
        ));
        m.transmission = 0.;
        m.outline.as_mut().unwrap().max_pixels = f32::NAN;
        assert!(matches!(
            scene.set_material(&q, id, m),
            Err(SceneError::InvalidMaterialFactors)
        ));
        assert_eq!(scene.material(id).unwrap(), old);
        scene.test_frame(&d, &q);
        assert!(scene.outlines.groups.is_empty());
    }
}
