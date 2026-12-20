//! A glTF document's rig as plain data: its node hierarchy, its skins'
//! joints in one list, the morph weights of its morphed mesh nodes, and its
//! animation clips.
use std::collections::{HashMap, hash_map::Entry};
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use gltf::accessor::{DataType, Dimensions};
use gltf::animation::{Interpolation as GltfInterpolation, Property, util::ReadOutputs};

use super::super::asset::{Result, Vertex};
use super::super::deformation::{
    Channel, ChannelValues, Clip, Influence, Interpolation, Joint, MAX_INDEX, MorphDelta,
    MorphTarget, MorphWeight, Node, Rig, Transform,
};
use super::super::load_budget::Budget;
use super::super::spring_bones::SpringSystem;
use super::Ignored;
use super::attributes;
use super::check_accessor;

/// A shear can decompose to finite values while changing the authored basis.
/// Allow floating-point roundoff relative to each axis, independent of translation.
fn matches_matrix(transform: gltf::scene::Transform, rest: Transform) -> bool {
    let gltf::scene::Transform::Matrix { matrix } = transform else {
        return true;
    };
    let recomposed = rest.matrix().to_cols_array_2d();
    matrix.iter().zip(recomposed).all(|(column, actual)| {
        let scale = Vec3::from_slice(column).abs().max_element();
        Vec3::from_slice(column).abs_diff_eq(Vec3::from_slice(&actual), 1e-5 * scale)
            && (column[3] - actual[3]).abs() <= 1e-6
    })
}

/// The rig being imported, where each skin's joints and each morphed
/// node's weights start in it, and each mesh's morph targets.
pub(super) struct Rigging {
    pub rig: Rig,
    /// Each skin's first joint, by skin index.
    skins: Vec<u32>,
    /// Each morphed node's first weight.
    morphs: HashMap<usize, u32>,
    /// Each mesh's morph-target count, read once even for many channels.
    targets: Vec<usize>,
    /// Read and charge names on the first use of each morphed mesh.
    names: HashMap<usize, Vec<Arc<str>>>,
    decoded_budget: Budget,
}

impl Rigging {
    /// The document's nodes, each with its parent (`parents`), skins, clips
    /// and spring-bone descriptors; empty when it has no skin, morph target,
    /// animation, or `VRMC_springBone` springs/colliders. `buffer_bytes` is
    /// the total length of `buffers`.
    pub fn new(
        document: &gltf::Document,
        parents: &[Option<usize>],
        (buffers, buffer_bytes): (&[gltf::buffer::Data], usize),
        springs: SpringSystem,
        decoded_budget: Budget,
    ) -> Result<Self> {
        let mut rigging = Self {
            rig: Rig::default(),
            skins: Vec::new(),
            morphs: HashMap::new(),
            targets: document
                .meshes()
                .map(|mesh| morph_target_count(&mesh))
                .collect(),
            names: HashMap::new(),
            decoded_budget,
        };
        let morphed = rigging.targets.iter().any(|&targets| targets > 0);
        let has_springs = !springs.springs.is_empty() || !springs.colliders.is_empty();
        rigging.rig.springs = springs;
        if document.skins().next().is_none()
            && document.animations().next().is_none()
            && !morphed
            && !has_springs
        {
            return Ok(rigging);
        }
        // The nodes whose rest pose feeds a joint matrix or spring/collider
        // transform: each skin's joints, spring joints, spring centres,
        // colliders, and all of their ancestors (including skipped spring
        // intermediate nodes).
        let mut posed = vec![false; parents.len()];
        let mark_ancestors = |start: usize, posed: &mut [bool]| {
            let mut node = Some(start);
            while let Some(index) = node.filter(|&index| !posed[index]) {
                posed[index] = true;
                node = parents[index];
            }
        };
        for joint in document.skins().flat_map(|skin| skin.joints()) {
            mark_ancestors(joint.index(), &mut posed);
        }
        for spring in &rigging.rig.springs.springs {
            for joint in &spring.joints {
                mark_ancestors(joint.node, &mut posed);
            }
            if let Some(center) = spring.center {
                mark_ancestors(center, &mut posed);
            }
        }
        for collider in &rigging.rig.springs.colliders {
            mark_ancestors(collider.node, &mut posed);
        }
        rigging.rig.nodes = document
            .nodes()
            .map(|node| {
                // A matrix with a zero-scale axis decomposes to a NaN
                // rotation, which posing spreads to every joint or spring beneath it.
                let (translation, rotation, scale) = node.transform().decomposed();
                let rest = Transform {
                    translation: Vec3::from_array(translation),
                    rotation: Quat::from_array(rotation),
                    scale: Vec3::from_array(scale),
                };
                if posed[node.index()] {
                    let finite = rest.translation.is_finite() && rest.rotation.is_finite() && rest.scale.is_finite();
                    if !finite || !matches_matrix(node.transform(), rest) {
                        return Err(format!(
                            "node {} ({}), a joint, spring, collider, or ancestor of one, has a transform that does not decompose to a finite translation, rotation and scale; re-export it without shear or a zero-scale axis",
                            node.index(),
                            node.name().unwrap_or("unnamed")
                        ).into());
                    }
                }
                Ok(Node {
                    name: node.name().map(str::to_owned),
                    parent: parents[node.index()],
                    rest,
                })
            })
            .collect::<Result<_>>()?;
        for skin in document.skins() {
            rigging.skins.push(rigging.rig.joints.len() as u32);
            if let Some(accessor) = skin.inverse_bind_matrices() {
                check_accessor(
                    &accessor,
                    &format!("skin {}: inverse bind matrices", skin.index()),
                    &[DataType::F32],
                    &[Dimensions::Mat4],
                    Some(skin.joints().count()),
                    (buffers, buffer_bytes),
                )?;
            }
            let reader = skin.reader(|buffer| Some(&buffers[buffer.index()].0));
            let inverse_binds: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
                Some(matrices) => matrices.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
                None => vec![Mat4::IDENTITY; skin.joints().count()],
            };
            if inverse_binds.len() != skin.joints().count()
                || inverse_binds.iter().any(|m| !m.is_finite())
            {
                return Err(format!(
                    "skin {} has {} finite inverse bind matrices for {} joints",
                    skin.index(),
                    inverse_binds.len(),
                    skin.joints().count()
                )
                .into());
            }
            rigging
                .rig
                .joints
                .extend(
                    skin.joints()
                        .zip(inverse_binds)
                        .map(|(node, inverse_bind)| Joint {
                            node: node.index(),
                            inverse_bind,
                        }),
                );
        }
        rigging.rig.clips = document
            .animations()
            .map(|animation| read_clip(&animation, (buffers, buffer_bytes), &rigging.targets))
            .collect::<Result<_>>()?;
        Ok(rigging)
    }

    /// `mesh`'s morph-target count.
    pub fn mesh_targets(&self, mesh: &gltf::Mesh<'_>) -> usize {
        self.targets[mesh.index()]
    }

    /// The first joint of `skin` and its joint count.
    pub fn skin(&self, skin: &gltf::Skin) -> (u32, u32) {
        (self.skins[skin.index()], skin.joints().count() as u32)
    }

    /// The first of the morph weights of `node`, added on first use
    /// with its rest weights (the node's, else its mesh's, else zero).
    pub fn morph_weights(&mut self, node: &gltf::Node<'_>, mesh: &gltf::Mesh<'_>) -> Result<u32> {
        if let Some(&first) = self.morphs.get(&node.index()) {
            return Ok(first);
        }
        let count = self.mesh_targets(mesh);
        let rest = node
            .weights()
            .or_else(|| mesh.weights())
            .map(<[f32]>::to_vec)
            .unwrap_or_else(|| vec![0.; count]);
        if rest.len() != count || rest.iter().any(|w| !w.is_finite()) {
            return Err(format!(
                "node {} has {} finite rest morph weights for {count} targets",
                node.index(),
                rest.len()
            )
            .into());
        }
        let first = self.rig.morph_weights.len() as u32;
        if (first as usize + count) > MAX_INDEX as usize + 1 {
            return Err(format!(
                "node {} has morph weights beyond the 65536 an asset may have",
                node.index()
            )
            .into());
        }
        let names = match self.names.entry(mesh.index()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(super::morph_names::read(
                mesh,
                count,
                &mut self.decoded_budget,
            )?),
        };
        self.rig
            .morph_weights
            .extend(rest.into_iter().enumerate().map(|(i, rest)| MorphWeight {
                node: node.index(),
                name: names.get(i).cloned(),
                rest,
            }));
        self.morphs.insert(node.index(), first);
        Ok(first)
    }
}

/// Each node's parent, the hierarchy glTF 2.0 requires (3.5.3: disjoint
/// strict trees, each node with at most one parent and none its own
/// ancestor), which gltf's validation leaves unchecked: a node with two
/// parents, or under a cycle, is refused, whether or not the document
/// deforms, since the loader's and `Rig`'s walks of it assume trees.
pub(super) fn parents(document: &gltf::Document) -> Result<Vec<Option<usize>>> {
    let nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            if parents[child.index()].replace(node.index()).is_some() {
                return Err(format!(
                    "node {} has more than one parent; the node hierarchy must be a set of trees",
                    child.index()
                )
                .into());
            }
        }
    }
    // With one parent at most, each node is reached once from the roots,
    // and only one under a cycle is not.
    let mut reached = vec![false; nodes.len()];
    let mut stack: Vec<usize> = (0..nodes.len())
        .filter(|&node| parents[node].is_none())
        .collect();
    while let Some(node) = stack.pop() {
        reached[node] = true;
        stack.extend(nodes[node].children().map(|child| child.index()));
    }
    if let Some(node) = reached.iter().position(|reached| !reached) {
        return Err(format!(
            "node {node}'s ancestors form a cycle; the node hierarchy must be a set of trees"
        )
        .into());
    }
    Ok(parents)
}

/// `mesh`'s morph-target count: its first primitive with targets' (glTF
/// 2.0 3.7.2.2, as KhronosGroup/glTF#2650 words it), which every primitive
/// with targets must share; a primitive without any takes none.
fn morph_target_count(mesh: &gltf::Mesh<'_>) -> usize {
    mesh.primitives()
        .map(|primitive| primitive.morph_targets().count())
        .find(|&count| count > 0)
        .unwrap_or(0)
}

/// `animation`'s clip; `targets` holds each mesh's morph-target count.
fn read_clip(
    animation: &gltf::Animation<'_>,
    (buffers, buffer_bytes): (&[gltf::buffer::Data], usize),
    targets: &[usize],
) -> Result<Clip> {
    let label = format!("animation {}", animation.index());
    let channels = animation
        .channels()
        .map(|channel| {
            // glTF 2.0 3.11's accessor types for keyframe times and each
            // property's values.
            use DataType::{F32, I8, I16, U8, U16};
            let sampler = channel.sampler();
            check_accessor(
                &sampler.input(),
                &format!("{label}: keyframe times"),
                &[F32],
                &[Dimensions::Scalar],
                None,
                (buffers, buffer_bytes),
            )?;
            let interpolation = match sampler.interpolation() {
                GltfInterpolation::Step => Interpolation::Step,
                GltfInterpolation::Linear => Interpolation::Linear,
                GltfInterpolation::CubicSpline => Interpolation::CubicSpline,
            };
            // A keyframe's values: a cubic spline's in-tangent, value and
            // out-tangent, each one element a morph target for weights.
            let per_key = if interpolation == Interpolation::CubicSpline {
                3
            } else {
                1
            };
            let (types, shape, per_value): (&[DataType], _, _) = match channel.target().property() {
                Property::Translation | Property::Scale => (&[F32], Dimensions::Vec3, 1),
                Property::Rotation => (&[F32, I8, U8, I16, U16], Dimensions::Vec4, 1),
                Property::MorphTargetWeights => {
                    let targets = channel
                        .target()
                        .node()
                        .mesh()
                        .map_or(0, |mesh| targets[mesh.index()]);
                    if targets == 0 {
                        return Err(format!(
                            "{label}: morph weights animate a node without morph targets"
                        )
                        .into());
                    }
                    (&[F32, I8, U8, I16, U16], Dimensions::Scalar, targets)
                }
            };
            let values = sampler
                .input()
                .count()
                .checked_mul(per_key)
                .and_then(|values| values.checked_mul(per_value))
                .ok_or_else(|| format!("{label}: a channel has too many keyframe values"))?;
            let what = format!("{label}: keyframe values");
            check_accessor(
                &sampler.output(),
                &what,
                types,
                &[shape],
                Some(values),
                (buffers, buffer_bytes),
            )?;
            attributes::check_normalized(&sampler.output(), &what)?;
            let reader = channel.reader(|buffer| Some(&buffers[buffer.index()].0));
            let times: Vec<f32> = reader
                .read_inputs()
                .ok_or_else(|| format!("{label}: a channel has no keyframe times"))?
                .collect();
            if times.is_empty()
                || times.iter().any(|t| !t.is_finite())
                || times.windows(2).any(|pair| pair[1] <= pair[0])
            {
                return Err(format!(
                    "{label}: keyframe times must be finite and strictly increasing; re-export valid glTF"
                )
                .into());
            }
            let values = match reader
                .read_outputs()
                .ok_or_else(|| format!("{label}: a channel has no keyframe values"))?
            {
                ReadOutputs::Translations(values) => {
                    ChannelValues::Translation(values.map(Vec3::from_array).collect())
                }
                ReadOutputs::Rotations(values) => {
                    ChannelValues::Rotation(values.into_f32().map(Quat::from_array).collect())
                }
                ReadOutputs::Scales(values) => {
                    ChannelValues::Scale(values.map(Vec3::from_array).collect())
                }
                ReadOutputs::MorphTargetWeights(values) => {
                    ChannelValues::MorphWeights(values.into_f32().collect())
                }
            };
            Ok(Channel {
                node: channel.target().node().index(),
                interpolation,
                times,
                values,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Clip {
        name: animation.name().map(str::to_owned),
        channels,
    })
}

/// A skinned primitive's influences on the joints of its skin, which starts
/// at joint `first` of the asset's rig and has `count` joints: each with
/// finite, nonnegative weights of finite positive sum, naming joints of its skin
/// among the 65536 an asset may have.
pub(super) fn read_influences<'a, 's, F>(
    reader: &gltf::mesh::Reader<'a, 's, F>,
    (first, count): (u32, u32),
    vertices: usize,
    label: &str,
) -> Result<Vec<Influence>>
where
    F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'s [u8]>,
{
    let joints: Vec<[u16; 4]> = reader
        .read_joints(0)
        .ok_or_else(|| format!("{label}: a skinned primitive lacks JOINTS_0"))?
        .into_u16()
        .collect();
    let weights: Vec<[f32; 4]> = reader
        .read_weights(0)
        .ok_or_else(|| format!("{label}: a skinned primitive lacks WEIGHTS_0"))?
        .into_f32()
        .collect();
    if joints.len() != vertices || weights.len() != vertices {
        return Err(format!("{label}: joint and weight counts differ from positions").into());
    }
    joints
        .into_iter()
        .zip(weights)
        .map(|(joints, weights)| {
            if joints.iter().any(|&joint| u32::from(joint) >= count) {
                return Err(format!("{label}: a vertex names a joint its skin lacks").into());
            }
            if joints.iter().any(|&joint| first + u32::from(joint) > MAX_INDEX) {
                return Err(
                    format!("{label}: a vertex names a joint beyond the 65536 an asset may have")
                        .into(),
                );
            }
            let sum = weights.iter().sum::<f32>();
            if weights.iter().any(|w| !w.is_finite() || *w < 0.)
                || !sum.is_finite()
                || sum <= 0.
            {
                return Err(format!(
                    "{label}: a vertex's joint weights must be finite and nonnegative with a finite positive sum"
                )
                .into());
            }
            Ok(Influence {
                joints: joints.map(|joint| first + u32::from(joint)),
                weights,
            })
        })
        .collect()
}

/// A primitive's morph targets, scaled by the rig's weights from `first`,
/// in the space its vertices were baked to: positions by `transform`;
/// normals by `normal_transform`, and tangents by `transform` projected off
/// the baked normal, each at the factor that normalized its baked vector.
/// A target displaces no tangent of a `baked` vertex whose tangent is
/// absent (zero), as when it was not authored or lay along its normal.
/// Each morph target attribute of `root`'s primitives whose displacement
/// SGL3D does not apply (`Ignored::MorphTargetAttribute`): any but
/// `POSITION`, `NORMAL` and `TANGENT`. gltf-json 1.4.1's `MorphTarget`
/// keeps only those three and drops the rest as it parses, so the targets'
/// keys are read again from the document's JSON, `json`, and only when a
/// primitive has targets.
pub(super) fn ignored_morph_attributes(
    json: &[u8],
    root: &gltf::json::Root,
) -> Result<Vec<Ignored>> {
    use serde::Deserialize;
    use serde::de::IgnoredAny;
    use std::collections::BTreeMap;
    #[derive(Deserialize)]
    struct Document {
        #[serde(default)]
        meshes: Vec<Mesh>,
    }
    #[derive(Deserialize)]
    struct Mesh {
        #[serde(default)]
        primitives: Vec<Primitive>,
    }
    #[derive(Deserialize)]
    struct Primitive {
        targets: Option<Vec<BTreeMap<String, IgnoredAny>>>,
    }
    let morphed = root
        .meshes
        .iter()
        .flat_map(|mesh| &mesh.primitives)
        .any(|primitive| primitive.targets.is_some());
    if !morphed {
        return Ok(Vec::new());
    }
    let document: Document = serde_json::from_slice(json)?;
    let mut ignored = Vec::new();
    for (mesh, data) in document.meshes.iter().enumerate() {
        for (primitive, data) in data.primitives.iter().enumerate() {
            for (target, attributes) in data.targets.iter().flatten().enumerate() {
                ignored.extend(
                    attributes
                        .keys()
                        .filter(|name| !matches!(name.as_str(), "POSITION" | "NORMAL" | "TANGENT"))
                        .map(|name| Ignored::MorphTargetAttribute {
                            mesh,
                            primitive,
                            target,
                            name: name.clone(),
                        }),
                );
            }
        }
    }
    Ok(ignored)
}

pub(super) fn read_morph_targets(
    (primitive, buffers): (&gltf::Primitive<'_>, &[gltf::buffer::Data]),
    first: u32,
    (transform, normal_transform): (Mat4, Mat4),
    (normals, authored_tangents): (&[[f32; 3]], Option<&[[f32; 4]]>),
    baked: &[Vertex],
    label: &str,
) -> Result<Vec<MorphTarget>> {
    let count = normals.len();
    let read = |values: Option<Vec<[f32; 3]>>, target: usize| -> Result<Vec<Vec3>> {
        let Some(values) = values else {
            return Ok(vec![Vec3::ZERO; count]);
        };
        if values.len() != count || values.iter().flatten().any(|v| !v.is_finite()) {
            return Err(
                format!("{label}: morph target {target} does not match its positions").into(),
            );
        }
        Ok(values.into_iter().map(Vec3::from_array).collect())
    };
    let displacements =
        |accessor: Option<gltf::Accessor<'_>>| accessor.and_then(|a| attributes::read(&a, buffers));
    primitive
        .morph_targets()
        .enumerate()
        .map(|(target, displaced)| {
            let positions = read(displacements(displaced.positions()), target)?;
            let target_normals = read(displacements(displaced.normals()), target)?;
            let tangents = read(displacements(displaced.tangents()), target)?;
            let deltas = (0..count)
                .map(|vertex| {
                    // The baked normal was normalized after `normal_transform`,
                    // and the baked tangent after `transform` and projection
                    // off it; their displacements keep those scales.
                    let normal =
                        normal_transform.transform_vector3(Vec3::from_array(normals[vertex]));
                    let baked_normal = normal.normalize();
                    let tangent = authored_tangents
                        .filter(|_| baked[vertex].tangent != [0.0; 4])
                        .map_or(Vec3::ZERO, |authored| {
                            let [x, y, z, _] = authored[vertex];
                            let transformed = transform.transform_vector3(Vec3::new(x, y, z));
                            let projected =
                                transformed - baked_normal * baked_normal.dot(transformed);
                            transform.transform_vector3(tangents[vertex]) / projected.length()
                        });
                    MorphDelta {
                        position: transform.transform_vector3(positions[vertex]).to_array(),
                        normal: (normal_transform.transform_vector3(target_normals[vertex])
                            / normal.length())
                        .to_array(),
                        tangent: tangent.to_array(),
                    }
                })
                .collect();
            Ok(MorphTarget {
                weight: first + target as u32,
                deltas,
            })
        })
        .collect()
}
