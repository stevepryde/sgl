//! Plain descriptors and validation errors for spring-bone secondary motion
//! (both authored `VRMC_springBone` 1.0 systems on [`Rig::springs`] and manual
//! [`Chain`] definitions).
use glam::Vec3;

use super::Collider;
use crate::content::deformation::Rig;

/// Authored secondary-motion definitions attached to a [`Rig`], imported from
/// glTF `VRMC_springBone` 1.0 or built in code and compiled by
/// [`SpringBones::from_rig`](super::SpringBones::from_rig).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpringSystem {
    pub springs: Vec<Spring>,
    pub colliders: Vec<Collider>,
    pub collider_groups: Vec<ColliderGroup>,
}

/// A named set of collider indices in [`SpringSystem::colliders`].
#[derive(Clone, Debug, PartialEq)]
pub struct ColliderGroup {
    pub name: Option<String>,
    /// Indices into [`SpringSystem::colliders`].
    pub colliders: Vec<usize>,
}

/// One authored spring chain in [`SpringSystem::springs`]: per-joint parameters
/// along a descending node path, optional collider-group filtering, optional
/// simulation centre node, and optional cone swing limit.
///
/// The terminal joint supplies only the preceding bone's endpoint; a 1-joint
/// spring is valid and inert (no synthetic tip is invented).
#[derive(Clone, Debug, PartialEq)]
pub struct Spring {
    pub name: Option<String>,
    pub joints: Vec<SpringJoint>,
    /// Indices into [`SpringSystem::collider_groups`]. Empty means no colliders.
    pub collider_groups: Vec<usize>,
    /// Optional centre node (`Rig::nodes` index) in whose animated space Verlet
    /// tail history is stored: must be the spring's first joint or an ancestor
    /// of it, and must not belong to or descend from another spring's joint path.
    pub center: Option<usize>,
    /// Optional maximum swing angle in radians (`0..=PI`) from each bone's
    /// current animated direction through its solved parent. `None` is
    /// unrestricted.
    pub max_angle: Option<f32>,
}

/// Per-joint settings for one node in a [`Spring`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringJoint {
    /// Node index in [`Rig::nodes`].
    pub node: usize,
    /// Return force toward the animated direction, in world units (finite, `>= 0`).
    pub stiffness: f32,
    /// Fraction of Verlet velocity lost each fixed step (`0..=1`).
    pub drag: f32,
    /// World-space gravity acceleration vector (`gravityDir * gravityPower`).
    pub gravity: Vec3,
    /// Collision radius in the joint's node space (finite, `>= 0`).
    pub radius: f32,
}

/// A manual chain of a rig's nodes that swings: a ponytail, a tail, a scarf
/// end, a strap or a coat tail. Each bone runs from a node to the next (a
/// strict descendant; skipped intermediate nodes keep their animated
/// transforms), and the last from the last node by `tip`; each turns its node.
/// The first node stays where its parent puts it. The four strengths mean what
/// VRM's `stiffness`, `dragForce`, `gravityPower` and `hitRadius` mean, and
/// default to Godot's. `tip` and `radius` are lengths in the node's space and
/// scale into the world with it (its ancestors' scale and the instance's), as
/// the bones' own lengths do; `stiffness` and `gravity` are in world units, as
/// VRM's are, so a scaled character swings at the same rates. A radius scales
/// by the node's uniform scale (the cube root of its determinant); a
/// non-uniform scale is not supported beyond that.
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    /// Rig nodes, each a strict descendant of the node before it. A node (and
    /// any skipped intermediate node between consecutive chain nodes) belongs
    /// to one chain: forked parts (two pigtails) are chains from the fork's
    /// children. A chain may hang from another chain's node, in any order:
    /// it follows that chain's solved motion.
    pub nodes: Vec<usize>,
    /// The length of a last bone beyond the last node, in the last node's
    /// space, pointing the way the last node lies from its parent (Godot's
    /// `end_bone_length`); zero for none, since glTF does not keep a leaf
    /// bone's tail. Without it the last node does not turn.
    pub tip: f32,
    /// How strongly each bone returns to its animated direction, in world
    /// units. 1 by default.
    pub stiffness: f32,
    /// How much of each bone's motion is lost every step, `0..=1`: 0 swings
    /// on, 1 stops at once. 0.4 by default.
    pub drag: f32,
    /// The strength of the pull down the world's −Y, in world units, as
    /// stiffness's: a bone held out level with `gravity` equal to `stiffness`
    /// settles halfway between level and straight down. 0 by default.
    pub gravity: f32,
    /// How far each bone's tail stays from every collider's surface, in
    /// the bone's node's space. 0.02 by default.
    pub radius: f32,
    /// Optional maximum swing angle in radians (`0..=PI`) from each bone's
    /// current animated direction through its solved parent. `None` is
    /// unrestricted.
    pub max_angle: Option<f32>,
}

impl Default for Chain {
    /// No nodes, with Godot's defaults.
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            tip: 0.,
            stiffness: 1.,
            drag: 0.4,
            gravity: 0.,
            radius: 0.02,
            max_angle: None,
        }
    }
}

impl Chain {
    /// The chain from `node` down through only children, until a node has
    /// none or several, with the default settings. A built rig's cycle ends
    /// it once it is as long as there are nodes. At a fork the parts below
    /// are chains of their own, from the fork's children, since a node
    /// belongs to one chain.
    pub fn from_root(rig: &Rig, node: usize) -> Self {
        let mut nodes = vec![node];
        let mut at = node;
        while nodes.len() < rig.nodes.len() {
            let mut children = rig
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, child)| child.parent == Some(at))
                .map(|(index, _)| index);
            match (children.next(), children.next()) {
                (Some(child), None) => {
                    nodes.push(child);
                    at = child;
                }
                _ => break,
            }
        }
        Self {
            nodes,
            ..Self::default()
        }
    }
}

/// Chains that lie side by side and hold together as one surface: a cape,
/// cloak or coat (open), or a skirt (closed). Each chain's bone tails are
/// linked to the next chain's at the same depth, at their distance in the
/// pose `step` is given, as far down as the shorter of the two chains goes;
/// the links pull toward that distance and collide with the colliders shared by the
/// two linked chains. A chain belongs to at most one sheet.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// Indices into the chains given to `SpringBones::new` or the springs in
    /// `Rig::springs.springs` for `SpringBones::from_rig`, in the order they
    /// lie side by side (whatever their order there).
    pub chains: Vec<usize>,
    /// Whether the last chain is linked to the first, round a body: a
    /// skirt. Needs three chains or more to add a link.
    pub closed: bool,
    /// Fraction of link length error corrected each iteration (0..=1).
    /// Collision constraints still apply at zero stiffness.
    pub stiffness: f32,
    /// Add both diagonals of each cell to resist shearing.
    pub shear: bool,
}

impl Default for Sheet {
    fn default() -> Self {
        Self {
            chains: Vec::new(),
            closed: false,
            stiffness: 1.,
            shear: false,
        }
    }
}

/// A chain or spring joint setting that [`SpringBones`](super::SpringBones) refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainField {
    Tip,
    Stiffness,
    Drag,
    Gravity,
    Radius,
    MaxAngle,
}

/// Why [`SpringBones::new`](super::SpringBones::new) or
/// [`SpringBones::from_rig`](super::SpringBones::from_rig) refused its input.
/// Indices count from zero, in the order they were given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpringBonesError {
    /// Chain `chain` names `node`, which the rig lacks.
    ChainNode { chain: usize, node: usize },
    /// Chain `chain`'s `node` is not a strict descendant of the node before it.
    NotDescendant { chain: usize, node: usize },
    /// Chains `first` and `second` both claim `node` (directly or along a
    /// skipped intermediate path): a node is turned by one chain, and forked
    /// parts start at the fork's children.
    SharedNode {
        first: usize,
        second: usize,
        node: usize,
    },
    /// Chain `chain`'s `field` is not finite or is out of range.
    ChainValue { chain: usize, field: ChainField },
    /// Chain `chain`'s centre names `node`, which the rig lacks.
    CenterNode { chain: usize, node: usize },
    /// Chain `chain`'s centre `node` is neither its first joint nor an ancestor
    /// of it, or belongs to or descends from another chain's joint path.
    InvalidCenter { chain: usize, node: usize },
    /// Chain `chain` names collider group `group`, which does not exist.
    ColliderGroup { chain: usize, group: usize },
    /// Collider group `group` names collider `collider`, which does not exist.
    GroupCollider { group: usize, collider: usize },
    /// Sheet stiffness is non-finite or outside 0..=1.
    SheetStiffness { sheet: usize },
    /// Sheet `sheet` names chain `chain`, which was not given.
    SheetChain { sheet: usize, chain: usize },
    /// Sheets `first` and `second` both name chain `chain`, or one sheet
    /// names it twice (`first == second`): a chain belongs to one sheet.
    SharedChain {
        first: usize,
        second: usize,
        chain: usize,
    },
    /// Collider `collider` names `node`, which the rig lacks.
    ColliderNode { collider: usize, node: usize },
    /// Collider `collider`'s shape has a point that is not finite, or a
    /// radius that is not finite or is negative, or an invalid plane normal.
    ColliderShape { collider: usize },
}

impl std::fmt::Display for SpringBonesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ChainNode { chain, node } => {
                write!(f, "chain {chain} names node {node}, which the rig lacks")
            }
            Self::NotDescendant { chain, node } => write!(
                f,
                "chain {chain}'s node {node} is not a strict descendant of the node before it"
            ),
            Self::SharedNode {
                first,
                second,
                node,
            } => write!(
                f,
                "chains {first} and {second} both claim node {node}; a node belongs to one chain"
            ),
            Self::ChainValue { chain, field } => {
                let (name, range) = match field {
                    ChainField::Tip => ("tip", "finite and nonnegative"),
                    ChainField::Stiffness => ("stiffness", "finite and nonnegative"),
                    ChainField::Drag => ("drag", "within 0..=1"),
                    ChainField::Gravity => ("gravity", "finite (and nonnegative on Chain)"),
                    ChainField::Radius => ("radius", "finite and nonnegative"),
                    ChainField::MaxAngle => ("max_angle", "finite and within 0..=PI"),
                };
                write!(f, "chain {chain}'s {name} must be {range}")
            }
            Self::CenterNode { chain, node } => {
                write!(
                    f,
                    "chain {chain}'s center names node {node}, which the rig lacks"
                )
            }
            Self::InvalidCenter { chain, node } => write!(
                f,
                "chain {chain}'s center node {node} must be its first joint or an ancestor of it and outside other chains' joint paths"
            ),
            Self::ColliderGroup { chain, group } => write!(
                f,
                "chain {chain} names collider group {group}, which does not exist"
            ),
            Self::GroupCollider { group, collider } => write!(
                f,
                "collider group {group} names collider {collider}, which does not exist"
            ),
            Self::SheetStiffness { sheet } => {
                write!(f, "sheet {sheet} stiffness must be within 0..=1")
            }
            Self::SheetChain { sheet, chain } => {
                write!(f, "sheet {sheet} names chain {chain}, which was not given")
            }
            Self::SharedChain {
                first,
                second,
                chain,
            } => write!(
                f,
                "sheets {first} and {second} both name chain {chain}; a chain belongs to one sheet"
            ),
            Self::ColliderNode { collider, node } => {
                write!(
                    f,
                    "collider {collider} names node {node}, which the rig lacks"
                )
            }
            Self::ColliderShape { collider } => write!(
                f,
                "collider {collider}'s points must be finite with finite nonnegative radius or finite nonzero plane normal"
            ),
        }
    }
}

impl std::error::Error for SpringBonesError {}
