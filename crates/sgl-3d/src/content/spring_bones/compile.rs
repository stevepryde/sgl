//! Lower manual and authored chains, collider sets and sheet links into solver storage.
use super::{
    Bone, Chain, ChainField, Collider, CompiledChain, Head, Link, Placement, Rig, Sheet,
    SpringBones, SpringBonesError, SpringJoint, is_zero_approx, topology,
};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::PI;
use std::ops::Range;

/// Construction-time unified input shared by [`SpringBones::new`] and
/// [`SpringBones::from_rig`].
struct ChainSpec<'a> {
    joints: &'a [SpringJoint],
    tip: f32,
    center: Option<usize>,
    max_angle: Option<f32>,
    colliders: Range<usize>,
}

pub(super) fn from_rig(rig: &Rig, sheets: &[Sheet]) -> Result<SpringBones, SpringBonesError> {
    let system = &rig.springs;
    for (index, spring) in system.springs.iter().enumerate() {
        if !valid_max_angle(spring.max_angle) {
            return Err(SpringBonesError::ChainValue {
                chain: index,
                field: ChainField::MaxAngle,
            });
        }
        for joint in &spring.joints {
            for (field, valid) in [
                (ChainField::Stiffness, nonnegative(joint.stiffness)),
                (ChainField::Drag, valid_drag(joint.drag)),
                (ChainField::Gravity, joint.gravity.is_finite()),
                (ChainField::Radius, nonnegative(joint.radius)),
            ] {
                if !valid {
                    return Err(SpringBonesError::ChainValue {
                        chain: index,
                        field,
                    });
                }
            }
        }
    }
    validate_colliders(rig.nodes.len(), &system.colliders)?;
    for (group_index, group) in system.collider_groups.iter().enumerate() {
        for &collider in &group.colliders {
            if collider >= system.colliders.len() {
                return Err(SpringBonesError::GroupCollider {
                    group: group_index,
                    collider,
                });
            }
        }
    }
    let mut collider_indices = Vec::new();
    let mut seen = vec![false; system.colliders.len()];
    let mut specs = Vec::with_capacity(system.springs.len());
    for (index, spring) in system.springs.iter().enumerate() {
        let start = collider_indices.len();
        for &group in &spring.collider_groups {
            let Some(group_def) = system.collider_groups.get(group) else {
                return Err(SpringBonesError::ColliderGroup {
                    chain: index,
                    group,
                });
            };
            for &collider in &group_def.colliders {
                if !seen[collider] {
                    seen[collider] = true;
                    collider_indices.push(collider);
                }
            }
        }
        for &collider in &collider_indices[start..] {
            seen[collider] = false;
        }
        let end = collider_indices.len();
        specs.push(ChainSpec {
            joints: &spring.joints,
            tip: 0.,
            center: spring.center,
            max_angle: spring.max_angle,
            colliders: start..end,
        });
    }
    compile(
        rig,
        &specs,
        sheets,
        &system.colliders,
        collider_indices,
        false,
    )
}

pub(super) fn manual(
    rig: &Rig,
    chains: &[Chain],
    sheets: &[Sheet],
    colliders: &[Collider],
) -> Result<SpringBones, SpringBonesError> {
    let mut total_joints = 0usize;
    for (index, chain) in chains.iter().enumerate() {
        for (field, valid) in [
            (ChainField::Tip, nonnegative(chain.tip)),
            (ChainField::Stiffness, nonnegative(chain.stiffness)),
            (ChainField::Drag, valid_drag(chain.drag)),
            (ChainField::Gravity, nonnegative(chain.gravity)),
            (ChainField::Radius, nonnegative(chain.radius)),
            (ChainField::MaxAngle, valid_max_angle(chain.max_angle)),
        ] {
            if !valid {
                return Err(SpringBonesError::ChainValue {
                    chain: index,
                    field,
                });
            }
        }
        total_joints += chain.nodes.len();
    }
    let mut joints_storage = Vec::with_capacity(total_joints);
    let mut joint_ranges = Vec::with_capacity(chains.len());
    for chain in chains {
        let start = joints_storage.len();
        let gravity = if chain.gravity == 0. {
            Vec3::ZERO
        } else {
            Vec3::NEG_Y * chain.gravity
        };
        joints_storage.extend(chain.nodes.iter().map(|&node| SpringJoint {
            node,
            stiffness: chain.stiffness,
            drag: chain.drag,
            gravity,
            radius: chain.radius,
        }));
        joint_ranges.push(start..joints_storage.len());
    }
    let collider_indices: Vec<usize> = (0..colliders.len()).collect();
    let all_colliders = 0..colliders.len();
    let specs: Vec<ChainSpec<'_>> = chains
        .iter()
        .zip(joint_ranges)
        .map(|(chain, range)| ChainSpec {
            joints: &joints_storage[range],
            tip: chain.tip,
            center: None,
            max_angle: chain.max_angle,
            colliders: all_colliders.clone(),
        })
        .collect();
    compile(rig, &specs, sheets, colliders, collider_indices, true)
}

fn compile(
    rig: &Rig,
    specs: &[ChainSpec<'_>],
    sheets: &[Sheet],
    colliders: &[Collider],
    mut collider_indices: Vec<usize>,
    all_colliders_shared: bool,
) -> Result<SpringBones, SpringBonesError> {
    let node_count = rig.nodes.len();
    let topology::Topology {
        owners,
        intermediates,
        chain_paths,
    } = topology::compile(
        node_count,
        |node| rig.nodes[node].parent,
        specs.iter().map(|spec| (spec.joints, spec.center)),
    )
    .map_err(|error| error.cause)?;

    // The sheet that names each chain: a chain belongs to one sheet.
    let mut sheet_of: Vec<Option<usize>> = vec![None; specs.len()];
    for (index, sheet) in sheets.iter().enumerate() {
        if !(0. ..=1.).contains(&sheet.stiffness) {
            return Err(SpringBonesError::SheetStiffness { sheet: index });
        }
        for &chain in &sheet.chains {
            if chain >= specs.len() {
                return Err(SpringBonesError::SheetChain {
                    sheet: index,
                    chain,
                });
            }
            if let Some(first) = sheet_of[chain] {
                return Err(SpringBonesError::SharedChain {
                    first,
                    second: index,
                    chain,
                });
            }
            sheet_of[chain] = Some(index);
        }
    }

    validate_colliders(node_count, colliders)?;

    // Solved by the depth of their first node in the rig, the authored
    // order otherwise: a chain hanging from another chain's node starts
    // deeper than that chain, so it follows that chain's solved motion
    // whatever order the caller or asset gives.
    let depth = |node: usize| {
        let mut at = node;
        let mut depth = 0;
        while let Some(parent) = rig.nodes[at]
            .parent
            .filter(|&parent| parent < node_count && depth < node_count)
        {
            at = parent;
            depth += 1;
        }
        depth
    };
    let mut order: Vec<usize> = (0..specs.len()).collect();
    order.sort_by_key(|&index| specs[index].joints.first().map_or(0, |j| depth(j.node)));

    let mut bones = Vec::new();
    let mut compiled_chains = Vec::with_capacity(specs.len());
    let mut starts = vec![0; specs.len()];
    let mut bone_counts = vec![0; specs.len()];
    let mut restored = vec![false; specs.len()];
    let mut slot_of_original = vec![0; specs.len()];
    let mut chain_is_active = vec![false; specs.len()];

    for (slot, &index) in order.iter().enumerate() {
        let spec = &specs[index];
        slot_of_original[index] = slot;
        starts[index] = bones.len();
        let hangs = {
            let mut above = spec
                .joints
                .first()
                .and_then(|joint| rig.nodes[joint.node].parent);
            let mut steps = 0;
            let mut follows = false;
            while let Some(node) = above.filter(|&node| node < node_count && steps < node_count) {
                if owners[node].is_some_and(|owner| restored[owner]) {
                    follows = true;
                    break;
                }
                above = rig.nodes[node].parent;
                steps += 1;
            }
            follows
        };
        restored[index] = sheet_of[index].is_some() || hangs;

        let paths = &chain_paths[index];
        let segment_count = paths.len();
        let has_tip = !spec.joints.is_empty() && spec.tip > 0.;
        let total_bones = segment_count + usize::from(has_tip);
        bone_counts[index] = total_bones;

        let mut simulated_count = 0;
        for (position, &joint) in spec.joints.iter().take(total_bones).enumerate() {
            let (path_start, path_len, axis, length, tip) = if let Some(range) = paths.get(position)
            {
                let path = &intermediates[range.clone()];
                let axis = if path.len() == 1 {
                    rig.nodes[path[0]].rest.translation
                } else {
                    let mut composed = Mat4::IDENTITY;
                    for &intermediate in path {
                        composed *= rig.nodes[intermediate].rest.matrix();
                    }
                    composed.w_axis.truncate()
                };
                (range.start, path.len(), axis, axis.length(), 0.)
            } else {
                let rest = rig.nodes[joint.node].rest;
                (
                    0,
                    0,
                    rest.rotation.inverse() * rest.translation,
                    spec.tip,
                    spec.tip,
                )
            };
            // Godot's `_init_joints`: a joint whose bone has no length at
            // rest gets no Verlet state.
            let simulated = axis.is_finite() && length.is_finite() && !is_zero_approx(axis);
            simulated_count += usize::from(simulated);
            let animated = rig.nodes[joint.node].rest;
            let head = if spec.max_angle.is_some() {
                Head::Composed
            } else if position == 0 {
                if hangs { Head::Composed } else { Head::Root }
            } else if bones.last().is_some_and(|above: &Bone| above.simulated) {
                Head::Above
            } else {
                Head::Composed
            };
            bones.push(Bone {
                chain: slot,
                node: joint.node,
                path_start,
                path_len,
                stiffness: joint.stiffness,
                drag: joint.drag,
                gravity: joint.gravity,
                radius: joint.radius,
                tip,
                max_angle: spec.max_angle,
                simulated,
                restored: restored[index],
                head,
                reach: None,
                forward: axis.normalize_or_zero(),
                length,
                animated,
                animated_matrix: animated.matrix(),
                tail: Vec3::ZERO,
                previous_tail: Vec3::ZERO,
                turn: Quat::IDENTITY,
                previous_turn: Quat::IDENTITY,
            });
        }
        chain_is_active[index] = simulated_count > 0;
        compiled_chains.push(CompiledChain {
            original_index: index,
            first_bone: starts[index],
            bone_count: total_bones,
            simulated_count,
            root_node: spec.joints.first().map_or(0, |joint| joint.node),
            center: spec.center,
            colliders_start: spec.colliders.start,
            colliders_len: spec.colliders.len(),
            animated_root_asset: Vec3::ZERO,
            center_asset: Mat4::IDENTITY,
            center_world: Mat4::IDENTITY,
            center_world_inv: Mat4::IDENTITY,
        });
    }

    // Active chains in authored index order for `step_with`.
    let active_chains: Vec<usize> = (0..specs.len())
        .filter(|&index| chain_is_active[index])
        .map(|index| slot_of_original[index])
        .collect();

    // A composed head needs every restored bone above it composed in
    // the same round.
    let mut bone_of: Vec<Option<usize>> = vec![None; node_count];
    for (index, bone) in bones.iter().enumerate() {
        bone_of[bone.node] = Some(index);
    }
    for index in 0..bones.len() {
        if !(bones[index].restored && bones[index].head == Head::Composed) {
            continue;
        }
        let mut above = rig.nodes[bones[index].node].parent;
        let mut steps = 0;
        while let Some(node) = above.filter(|&node| node < node_count && steps < node_count) {
            if let Some(bone) = bone_of[node].filter(|&bone| bones[bone].restored) {
                bones[bone].head = Head::Composed;
            }
            above = rig.nodes[node].parent;
            steps += 1;
        }
    }

    // Each pair of neighbouring chains' tails at one depth, down to the
    // shorter chain's last bone, between bones that swing. Each link
    // collides only against the intersection of its two endpoint chains'
    // effective collider sets (D-248).
    let mut links = Vec::new();
    let mut in_b = vec![false; colliders.len()];
    for sheet in sheets {
        let closing = (sheet.closed && sheet.chains.len() > 2)
            .then(|| [sheet.chains[sheet.chains.len() - 1], sheet.chains[0]]);
        let pairs = sheet
            .chains
            .windows(2)
            .map(|pair| [pair[0], pair[1]])
            .chain(closing);
        for [a, b] in pairs {
            let depth = bone_counts[a].min(bone_counts[b]);
            if depth == 0 {
                continue;
            }
            let (colliders_start, colliders_len) = if all_colliders_shared {
                (0, colliders.len())
            } else {
                let range_a = specs[a].colliders.clone();
                let range_b = specs[b].colliders.clone();
                for &c in &collider_indices[range_b.clone()] {
                    in_b[c] = true;
                }
                let shared: Vec<usize> = collider_indices[range_a]
                    .iter()
                    .copied()
                    .filter(|&c| in_b[c])
                    .collect();
                for &c in &collider_indices[range_b] {
                    in_b[c] = false;
                }
                let start = collider_indices.len();
                let len = shared.len();
                collider_indices.extend(shared);
                (start, len)
            };
            let mut link = |left: usize, right: usize| {
                let bones_ab = [starts[a] + left, starts[b] + right];
                if bones_ab.iter().all(|&bone| bones[bone].simulated) {
                    links.push(Link {
                        bones: bones_ab,
                        stiffness: sheet.stiffness,
                        colliders_start,
                        colliders_len,
                        offset: Vec3::ZERO,
                        rest: 0.,
                        radius: 0.,
                    });
                }
            };
            for at in 0..depth {
                link(at, at);
                if sheet.shear && at + 1 < depth {
                    link(at, at + 1);
                    link(at + 1, at);
                }
            }
        }
    }

    // Retain only colliders referenced by at least one active chain or sheet
    // link, remapping collider index slices so an unused collider's node
    // animation (e.g. zero scale) never disrupts active chains.
    let mut used = vec![false; colliders.len()];
    for chain in &mut compiled_chains {
        if chain_is_active[chain.original_index] {
            for &c in &collider_indices
                [chain.colliders_start..chain.colliders_start + chain.colliders_len]
            {
                used[c] = true;
            }
        } else {
            chain.colliders_start = 0;
            chain.colliders_len = 0;
        }
    }
    for link in &links {
        for &c in &collider_indices[link.colliders_start..link.colliders_start + link.colliders_len]
        {
            used[c] = true;
        }
    }
    let mut remap = vec![None; colliders.len()];
    let mut active_colliders = Vec::new();
    for (index, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[index] = Some(active_colliders.len());
            active_colliders.push(colliders[index]);
        }
    }
    for index in &mut collider_indices {
        if let Some(mapped) = remap[*index] {
            *index = mapped;
        }
    }

    let bone_len = bones.len();
    let chain_len = compiled_chains.len();
    Ok(SpringBones {
        bones,
        intermediates,
        collider_indices,
        chains: compiled_chains,
        active_chains,
        chain_forces: vec![Vec3::ZERO; chain_len],
        bone_forces: vec![Vec3::ZERO; bone_len],
        links,
        collider_nodes: vec![Mat4::IDENTITY; active_colliders.len()],
        placed_colliders: active_colliders
            .iter()
            .map(|collider| collider.shape)
            .collect(),
        colliders: active_colliders,
        node_count,
        locals: Vec::with_capacity(node_count),
        globals: vec![None; node_count],
        walk: Vec::with_capacity(node_count),
        written_rotations: vec![None; bone_len],
        world: Placement::IDENTITY,
        elapsed: 0.,
        started: false,
    })
}

fn nonnegative(value: f32) -> bool {
    value.is_finite() && value >= 0.
}

fn valid_drag(value: f32) -> bool {
    value.is_finite() && (0. ..=1.).contains(&value)
}

fn valid_max_angle(value: Option<f32>) -> bool {
    value.is_none_or(|angle| angle.is_finite() && (0. ..=PI).contains(&angle))
}

fn validate_colliders(node_count: usize, colliders: &[Collider]) -> Result<(), SpringBonesError> {
    for (index, collider) in colliders.iter().enumerate() {
        if collider.node >= node_count {
            return Err(SpringBonesError::ColliderNode {
                collider: index,
                node: collider.node,
            });
        }
        if !collider.shape.is_valid() {
            return Err(SpringBonesError::ColliderShape { collider: index });
        }
    }
    Ok(())
}
