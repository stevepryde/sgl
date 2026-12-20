//! Secondary motion on the CPU: hair, tails, straps and loose clothing that
//! lag, swing and settle as the body moves, and stay out of it. A game either
//! compiles authored `VRMC_springBone` 1.0 metadata from `Rig::springs` via
//! [`SpringBones::from_rig`] or names manual chains ([`Chain`]) and colliders
//! ([`Collider`]) via [`SpringBones::new`], optionally tying side-by-side
//! chains into a [`Sheet`]. Each frame, after sampling its animation into a
//! [`Pose`], it calls [`SpringBones::step`], [`SpringBones::step_with`] or
//! [`SpringBones::step_with_bones`] with
//! that pose, the instance's world matrix, world-space force(s) and its `dt`.
//! The step turns each chain's simulated nodes in the pose and changes nothing
//! else; the pose then goes to `Rig::joint_matrices` and
//! `Scene::set_instance_deformation` as any pose does. It is presentation: it
//! holds no authority, and a server does not run it.
//!
//! Ported from Godot Engine's `SpringBoneSimulator3D`, which implements
//! [VRM's spring bone](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_springBone-1.0),
//! at revision 8f2e46bca3c1cca8f3b759a0eaf67e44082b81a4
//! (<https://github.com/godotengine/godot>, MIT, `LICENSE-godot.txt`):
//! `_init_joints`, `_update_bone_axis`, `get_end_bone_axis` and
//! `_process_joints` of scene/3d/spring_bone_simulator_3d.cpp;
//! `limit_length`, `get_from_to_rotation` and `get_local_pose_rotation` of
//! scene/3d/skeleton_modifier_3d.cpp; and `_collide` of
//! scene/3d/spring_bone_collision_sphere_3d.cpp and
//! scene/3d/spring_bone_collision_capsule_3d.cpp. Modified: translated to
//! Rust over SGL3D's rig and pose, which `deformation` composes; supports both
//! authored per-joint `VRMC_springBone` 1.0 settings (with collider-group
//! filtering, skipped intermediate nodes, and optional centre-node history)
//! and manual uniform `Chain` definitions with Godot's defaults; bone axes
//! follow the pose (`mutable_bone_axes`). Lengths scale: a bone's length,
//! `tip` and every radius are in their node's space and reach the world
//! through its composed scale and the instance's, where Godot keeps them
//! unscaled, so a rig authored in centimetres under a 0.01 root, or a scaled
//! instance, moves as its world size. A capsule shorter than Godot's tolerance
//! collides as any other (`ColliderShape::collide`), and a bone that lands on
//! its animated direction takes no turn (`from_to_rotation`). Not ported:
//! rotation-axis locks, curves and inside colliders. Plane contacts use
//! the signed distance to the allowed half-space.
//!
//! Two departures (D-100) and extensions (D-248). Godot and VRM integrate once
//! per rendered frame, so drag and stiffness act per frame and the same hair
//! is looser at 144 Hz than at 60. All three methods run fixed steps of
//! `STEP_SECONDS`, carrying the remainder to the next call and placing each
//! step's world matrix between the last call's and this one's at the step's
//! time, run at most `MAX_STEPS_PER_CALL` a call (dropping the surplus time,
//! so a hitch cannot spiral), and write each bone's turn between its last two
//! steps' by the remainder. And Godot restores a bone's length after pushing
//! its tail out of a collider, which can put the tail back inside; where it
//! does, SGL places the tail on the circle where the bone's reach meets the
//! collider's surface (`ColliderShape::onto_reach`), and repeats the collider
//! pass `COLLIDER_ROUNDS` times; the pose written between two steps goes
//! through the same pass where it is drawn, so what is drawn stays outside
//! every collider at any call rate. When a chain sets `max_angle`, each round
//! ends by projecting onto the cone around the bone's parent-transformed
//! animated direction, so bone length and `max_angle` take precedence when a
//! collider and cone limit conflict (D-248). When a spring names a `center`
//! node, Verlet tail samples are stored in that centre node's animated space
//! and mapped into world space for integration, constraint solving and sheet
//! rounds before mapping back. Interpolation maps the two tail samples
//! through the current animated centre even between ticks (D-248).
//!
//! Sheets (`Sheet`: a cape, a skirt) tie side-by-side chains together with
//! links between neighbouring chains' tails at the same depth, each held at
//! the distance the pose gives it, both ways: position-based dynamics with
//! the tails as particles of equal mass (Müller et al. 2007, "Position
//! Based Dynamics", its distance constraint and its collision projection,
//! eq. 5), as Jolt Physics' edge constraint at zero compliance and its
//! `SHEET_ITERATIONS` rounds a step
//! (`SoftBodyMotionProperties::ApplyEdgeConstraints` and
//! `SoftBodyCreationSettings::mNumIterations` at revision
//! cb1a6244912555d12b580265ce7540de262eab44, MIT). Written from the paper's
//! formulas; no Jolt or SPCRJointDynamics code is copied. Each round the
//! links are put back to their lengths, each link collides against the
//! intersection of its two endpoint chains' effective collider sets (D-248),
//! and every chain in a sheet is put back root to tip through its bones'
//! lengths, cone limits and tail collider pass, so bones never stretch and
//! tails never enter the body. By default (D-100) there are no shear
//! links across the grid's cells, which Jolt and SPCRJointDynamics add: bones
//! do not stretch, so a cell with both diagonals fixed is a rigid plate, and a
//! closed sheet of them cannot move. Bones and links alone are the two thread
//! directions of a woven cloth, neither stretching, with nothing across the
//! diagonals (a Chebyshev net; Mack and Taylor 1956, "The fitting of woven
//! cloth to surfaces"), so the sheet shears and folds as cloth does, and each
//! chain's stiffness back to its animated direction is what resists shear.
//! Optionally add both diagonals and reduce the per-iteration distance
//! correction with [`Sheet::stiffness`] for softer cloth.
//! Each link's segment is pushed out of its shared colliders, as
//! SPCRJointDynamics collides its links (revision
//! 7ebe63eb48e7737f3c443511ad2dc2caf1bf96b9, MIT), so a collider wider
//! than the gap between two chains does not wedge them apart and go
//! between them; one narrower than the gap meets only the links and can
//! pass through a cell. The nearest points of a link and a capsule's segment
//! are Godot's `Geometry3D::get_closest_points_between_segments`
//! (core/math/geometry_3d.cpp, at Godot's revision above), ported.

use glam::{Mat3, Mat4, Quat, Vec3};

use super::animation::Pose;
use super::deformation::{Rig, Transform};

mod collider;
mod compile;
mod config;
mod constraints;
pub(super) mod topology;

pub use collider::{Collider, ColliderShape};
pub use config::{
    Chain, ChainField, ColliderGroup, Sheet, Spring, SpringBonesError, SpringJoint, SpringSystem,
};

use collider::uniform_scale;
use constraints::{collide_links, keep_out, onto_bone, place, pull};

/// A simulated bone just before a fixed tick. For centred springs both
/// Verlet samples are expressed through this tick's centre transform.
#[derive(Clone, Copy, Debug)]
pub struct SpringBoneSample {
    /// Authored chain index.
    pub chain: usize,
    /// Zero-based index among simulated bones only.
    pub bone: usize,
    /// Root to tip, 0 to 1 (1 for a single simulated bone).
    pub fraction: f32,
    pub tail_world: Vec3,
    /// World units per second.
    pub velocity_world: Vec3,
}

enum Forces<'a> {
    Chain(&'a mut dyn FnMut(usize, Vec3) -> Vec3),
    Bone(&'a mut dyn FnMut(SpringBoneSample) -> Vec3),
}

/// The fixed simulation step, in seconds (D-100): drag and stiffness act
/// per step, so a chain moves alike at every frame rate.
const STEP_SECONDS: f32 = 1. / 60.;
/// The most steps one `step` call runs: eight cover a frame down to 7.5 Hz.
/// A longer frame (a hitch, a breakpoint) drops the surplus time instead of
/// catching up, so a slow frame cannot make the next one slower.
const MAX_STEPS_PER_CALL: u32 = 8;
/// How many rounds each step runs over a sheet: its links put back to
/// their lengths and collided, then its chains' length restore, cone limit
/// and collider pass. Jolt's default solver iteration count
/// (`SoftBodyCreationSettings::mNumIterations`), so a sheet's cost per step
/// is fixed by its content.
const SHEET_ITERATIONS: usize = 5;
/// Godot's `CMP_EPSILON`, the tolerance of its `is_zero_approx`.
const CMP_EPSILON: f32 = 0.00001;

/// Chains of a rig's nodes swinging under their colliders, and their state
/// between frames: one per instance. Each frame, sample the instance's
/// pose, call [`Self::step`], [`Self::step_with`] or [`Self::step_with_bones`],
/// then pose the instance from it. All three reuse the solver's buffers.
#[derive(Clone, Debug)]
pub struct SpringBones {
    /// Every chain's bones, in depth-sorted chain order, each chain root first.
    bones: Vec<Bone>,
    /// Intermediate path nodes (skipped nodes plus child node, parent-to-child)
    /// for segment bones.
    intermediates: Vec<usize>,
    /// Flat pool of deduplicated collider indices referenced by chains and links.
    collider_indices: Vec<usize>,
    /// Compiled chains in depth-sorted order (matches `bones` order).
    chains: Vec<CompiledChain>,
    /// Active chains (those with at least one simulated bone) sorted in
    /// authored chain/spring index order, storing indices into `self.chains`.
    active_chains: Vec<usize>,
    /// Per-chain sampled world-space force for the current fixed tick,
    /// indexed by slot in `self.chains`.
    chain_forces: Vec<Vec3>,
    bone_forces: Vec<Vec3>,
    /// Every sheet's links between bone tails.
    links: Vec<Link>,
    colliders: Vec<Collider>,
    /// Each collider's node's transform in the asset's space this call.
    collider_nodes: Vec<Mat4>,
    /// Each collider in world space at the step being run.
    placed_colliders: Vec<ColliderShape>,
    /// How many nodes the rig has.
    node_count: usize,
    /// Each node's matrix relative to its parent: the pose's, with the
    /// chains' nodes turned as far as the solve has reached.
    locals: Vec<Mat4>,
    /// `Rig::global`'s composed nodes and ancestor walk.
    globals: Vec<Option<Mat4>>,
    walk: Vec<usize>,
    /// Scratch rotations built in `write` before committing atomically to `pose`.
    written_rotations: Vec<Option<Quat>>,
    /// The world matrix of the last call.
    world: Placement,
    /// The time since the last step, under `STEP_SECONDS`.
    elapsed: f32,
    /// Whether the bones hold a solve; false until the first step and
    /// after `reset`.
    started: bool,
}

/// One compiled chain in depth-sorted order.
#[derive(Clone, Copy, Debug)]
struct CompiledChain {
    /// Index in the caller's `chains` slice or `Rig::springs.springs`.
    original_index: usize,
    first_bone: usize,
    bone_count: usize,
    simulated_count: usize,
    /// The chain's first joint node (only used when the chain has simulated bones).
    root_node: usize,
    /// Optional centre node in whose animated space Verlet tail history lives.
    center: Option<usize>,
    /// Range into `SpringBones::collider_indices`.
    colliders_start: usize,
    colliders_len: usize,
    /// Animated root position in asset space for this `step_with` call.
    animated_root_asset: Vec3,
    /// Animated centre transform in asset space for this `step_with` call.
    center_asset: Mat4,
    /// Animated centre transform in world space and its inverse for the current tick.
    center_world: Mat4,
    center_world_inv: Mat4,
}

/// One bone of a chain: Godot's joint and its Verlet state.
#[derive(Clone, Copy, Debug)]
struct Bone {
    /// Depth-sorted chain slot in `SpringBones::chains`.
    chain: usize,
    /// The node the bone turns.
    node: usize,
    /// Range into `SpringBones::intermediates` (empty for a synthetic tip).
    path_start: usize,
    path_len: usize,
    stiffness: f32,
    drag: f32,
    gravity: Vec3,
    radius: f32,
    tip: f32,
    max_angle: Option<f32>,
    /// Whether the bone has a length at rest and swings: Godot gives a
    /// joint without one no Verlet state.
    simulated: bool,
    /// Whether the bone's chain is in a sheet or hangs below one that is,
    /// so it is put back after the sheets' links each round.
    restored: bool,
    /// Where a restored bone's head is found in the sheets' rounds before
    /// the last.
    head: Head,
    /// The bone's head in the world, and its length and radius there, from
    /// the step's first pass, held for sheet rounds on simulated bones.
    reach: Option<Reach>,
    /// The bone's direction in its node's space, a unit vector, and its
    /// length (Godot's `forward_vector` and `length`), from the latest pose.
    forward: Vec3,
    length: f32,
    /// The node's transform relative to its parent in this call's pose, and
    /// its matrix.
    animated: Transform,
    animated_matrix: Mat4,
    /// The tail's position at the last two steps (Godot's `current_tail` and
    /// `prev_tail`): stored in the chain's animated `center` space when
    /// `center` is `Some`, or in world space otherwise.
    tail: Vec3,
    previous_tail: Vec3,
    /// The turn from the bone's animated direction to its solved one, in
    /// the asset's space, at the last two steps (Godot's `current_rot`).
    turn: Quat,
    previous_turn: Quat,
}

impl Bone {
    /// The bone's direction and length from `pose`, as Godot's
    /// `_update_bone_axis` and `get_end_bone_axis` take them: the composed
    /// offset from `node` to its descendant endpoint (`locals` along the
    /// skipped intermediate path); for a synthetic tip, the last node's
    /// translation in its rest frame, `tip` long. A zero axis keeps the last.
    fn update_axis(
        &mut self,
        rig: &Rig,
        pose: &Pose,
        locals: &[Mat4],
        intermediates: &[usize],
    ) -> Option<()> {
        let (axis, length) = if self.path_len == 0 {
            (
                rig.nodes[self.node].rest.rotation.inverse() * pose.nodes[self.node].translation,
                self.tip,
            )
        } else if self.path_len == 1 {
            let child = intermediates[self.path_start];
            let axis = pose.nodes[child].translation;
            (axis, axis.length())
        } else {
            let mut composed = Mat4::IDENTITY;
            for &intermediate in &intermediates[self.path_start..self.path_start + self.path_len] {
                composed *= locals[intermediate];
            }
            let axis = composed.w_axis.truncate();
            (axis, axis.length())
        };
        if !axis.length_squared().is_finite() || !length.is_finite() {
            return None;
        }
        if !is_zero_approx(axis) {
            self.forward = axis.normalize();
            self.length = length;
        }
        Some(())
    }

    /// The bone's tail in the asset's space, its node at `global`.
    fn tail_at(&self, global: Mat4) -> Vec3 {
        global.transform_point3(self.forward * self.length)
    }
}

/// Where a bone's head lies in a sheet's rounds before the last, which
/// compose no frames: the head moves only as the tails above it do, and
/// its world length and radius stay the first pass's, since the rounds only
/// turn bones. The last round composes every frame through the rig, and any
/// bone with `max_angle` (and its restored ancestors) composes every round so
/// its cone axis follows its solved parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Head {
    /// A chain's first bone below no bone a sheet moves: where the first
    /// pass placed it.
    Root,
    /// At the tail of the bone before it in the chain, which swings.
    Above,
    /// Composed through the rig every round: a chain's first bone hanging
    /// from a node of a restored chain, a bone below one that does not
    /// swing, any restored bone with `max_angle`, and every restored bone
    /// above those.
    Composed,
}

/// A sheet edge or diagonal between two bone tails.
#[derive(Clone, Copy, Debug)]
struct Link {
    /// The two bones, indices into `SpringBones::bones`.
    bones: [usize; 2],
    stiffness: f32,
    /// Intersection of the two endpoint chains' effective colliders, as a
    /// range into `SpringBones::collider_indices`.
    colliders_start: usize,
    colliders_len: usize,
    /// The second tail less the first in the asset's space in this call's
    /// pose, which the step's world takes to the link's length.
    offset: Vec3,
    /// The link's length in the world at the step being run.
    rest: f32,
    /// How far the link's segment stays from its shared colliders' surfaces:
    /// the larger of its two bones' radii in the world, so two chains of
    /// different radii keep the thicker one's clearance between them.
    radius: f32,
}

/// A world matrix as a scale, a rotation and a translation, so that two
/// can be interpolated.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placement {
    scale: Vec3,
    rotation: Quat,
    translation: Vec3,
}

impl Placement {
    const IDENTITY: Self = Self {
        scale: Vec3::ONE,
        rotation: Quat::IDENTITY,
        translation: Vec3::ZERO,
    };

    fn of(matrix: Mat4) -> Self {
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        Self {
            scale,
            rotation: rotation.normalize(),
            translation,
        }
    }

    fn is_finite(&self) -> bool {
        self.scale.is_finite() && self.rotation.is_finite() && self.translation.is_finite()
    }

    /// The placement the fraction `t` of the way from `self` to `to`.
    fn lerp(&self, to: &Self, t: f32) -> Self {
        Self {
            scale: self.scale.lerp(to.scale, t),
            rotation: self.rotation.slerp(to.rotation, t),
            translation: self.translation.lerp(to.translation, t),
        }
    }

    fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// The inverse of the matrix's basis applied to `direction` (Godot's
    /// `p_inverted_center_transform.basis.xform`).
    fn inverse_direction(&self, direction: Vec3) -> Vec3 {
        (self.rotation.inverse() * direction) / self.scale
    }
}

/// A node's place in the asset's space as the solve has posed it.
#[derive(Clone, Copy, Debug)]
struct Frame {
    /// The node's transform in the asset's space.
    matrix: Mat4,
    rotation: Quat,
    parent_rotation: Quat,
}

impl SpringBones {
    /// Compiles `rig.springs` (imported from glTF `VRMC_springBone` 1.0 or
    /// authored in code) and optional `sheets` referencing authored spring
    /// indices into a solver, at rest until the first `step` or `step_with`.
    /// Empty `rig.springs` produces an inert solver.
    pub fn from_rig(rig: &Rig, sheets: &[Sheet]) -> Result<Self, SpringBonesError> {
        compile::from_rig(rig, sheets)
    }

    /// Manual chains, the sheets that tie them, and colliders on `rig`, at
    /// rest until the first `step` or `step_with`. Compiles into the same
    /// internal representation as [`Self::from_rig`], assigning all
    /// `colliders` to every chain and sheet link. Refuses a node the rig
    /// lacks, a chain node that is not a strict descendant of its predecessor,
    /// a node two chains claim (directly or via skipped intermediates), a
    /// chain a sheet names that was not given or that two sheets (or one
    /// twice) name, and a chain value or collider shape that is not finite or
    /// is out of range, saying which.
    pub fn new(
        rig: &Rig,
        chains: &[Chain],
        sheets: &[Sheet],
        colliders: &[Collider],
    ) -> Result<Self, SpringBonesError> {
        compile::manual(rig, chains, sheets, colliders)
    }

    /// Advances the chains by `dt` seconds with a uniform world-space `force`
    /// and turns their simulated nodes in `pose`. Delegates to
    /// [`Self::step_with`].
    ///
    /// `pose` is the instance's pose as animated this frame (sampled, or
    /// the rest pose): each chain node's rotation is its animated direction,
    /// which stiffness pulls towards, so give a fresh pose every call,
    /// never last frame's output. `world` is the instance's model-to-world
    /// matrix this frame, taken as a scale, a rotation and a translation, so
    /// walking, turning and jumping move the chains by inertia. `force` is a
    /// world-space push on every bone, in world units as gravity's: vary it
    /// for wind.
    ///
    /// The chains move in fixed steps (D-100), so they move alike at any
    /// frame rate; a call of more than eight steps' time runs eight, the
    /// frame's movement spread across them. A non-finite or non-positive `dt`
    /// runs no step and still writes the pose. A non-finite `world` or `force`
    /// resets the chains ([`Self::reset`]) and leaves the pose as it was
    /// given, as does a singular centre transform or a state that the inputs
    /// drove past `f32`'s range. A pose or rig with another number of nodes
    /// than the rig given at construction is left alone.
    pub fn step(&mut self, rig: &Rig, pose: &mut Pose, world: Mat4, force: Vec3, dt: f32) {
        if !force.is_finite() {
            if rig.nodes.len() == self.node_count && pose.nodes.len() == self.node_count {
                self.reset();
            }
            return;
        }
        self.step_with(rig, pose, world, |_, _| force, dt);
    }

    /// Advances the chains by `dt` seconds, sampling a per-chain world-space
    /// external force via `force(chain_index, animated_world_root_position)`
    /// once per active chain per fixed simulation tick (in authored chain or
    /// spring index order) before depth-ordered solving.
    ///
    /// Allocates nothing once constructed. A non-finite `world`, non-finite
    /// sampled force, singular `center` transform, or non-finite intermediate
    /// state resets motion ([`Self::reset`]) and leaves `pose` untouched.
    pub fn step_with(
        &mut self,
        rig: &Rig,
        pose: &mut Pose,
        world: Mat4,
        mut force: impl FnMut(usize, Vec3) -> Vec3,
        dt: f32,
    ) {
        self.step_forces(rig, pose, world, Forces::Chain(&mut force), dt);
    }

    /// As [`Self::step_with`], sampling world forces in authored chain order,
    /// root to tip, once per simulated bone before each fixed tick.
    pub fn step_with_bones(
        &mut self,
        rig: &Rig,
        pose: &mut Pose,
        world: Mat4,
        dt: f32,
        mut force: impl FnMut(SpringBoneSample) -> Vec3,
    ) {
        self.step_forces(rig, pose, world, Forces::Bone(&mut force), dt);
    }

    fn step_forces(&mut self, rig: &Rig, pose: &mut Pose, world: Mat4, force: Forces<'_>, dt: f32) {
        if rig.nodes.len() != self.node_count || pose.nodes.len() != self.node_count {
            return;
        }
        if self.advance(rig, pose, world, force, dt).is_none() {
            self.reset();
        }
    }

    // All failure paths discard motion. Only write() commits to the caller's
    // pose, after the entire solve and interpolation have succeeded.
    fn advance(
        &mut self,
        rig: &Rig,
        pose: &mut Pose,
        world: Mat4,
        mut force: Forces<'_>,
        dt: f32,
    ) -> Option<()> {
        if singular(world) {
            return None;
        }
        let placement = Placement::of(world);
        if !placement.is_finite() {
            return None;
        }
        if self.bones.is_empty() {
            self.world = placement;
            self.started = true;
            return Some(());
        }
        pose.local_matrices(&mut self.locals);
        for bone in &mut self.bones {
            bone.animated = pose.nodes[bone.node];
            bone.animated_matrix = self.locals[bone.node];
            bone.update_axis(rig, pose, &self.locals, &self.intermediates)?;
        }
        self.globals.fill(None);
        for (matrix, collider) in self.collider_nodes.iter_mut().zip(&self.colliders) {
            *matrix = rig
                .global(
                    collider.node,
                    &self.locals,
                    &mut self.globals,
                    &mut self.walk,
                )
                .ok()?;
            if singular(*matrix) {
                return None;
            }
        }
        // Sample each active chain's animated centre transform and root
        // position BEFORE any spring rotations are applied.
        for &slot in &self.active_chains {
            if let Some(center) = self.chains[slot].center {
                let global = rig
                    .global(center, &self.locals, &mut self.globals, &mut self.walk)
                    .ok()?;
                if singular(global) {
                    return None;
                }
                self.chains[slot].center_asset = global;
            }
            let root = self.chains[slot].root_node;
            let global = rig
                .global(root, &self.locals, &mut self.globals, &mut self.walk)
                .ok()?;
            if singular(global) {
                return None;
            }
            self.chains[slot].animated_root_asset = global.w_axis.truncate();
        }
        // Each link's length is its tails' distance in this pose, as each
        // bone's is its own.
        for link in &mut self.links {
            let [a, b] = link.bones.map(|bone| &self.bones[bone]);
            let mut tail = |bone: &Bone| {
                rig.global(bone.node, &self.locals, &mut self.globals, &mut self.walk)
                    .map(|global| bone.tail_at(global))
            };
            link.offset = tail(b).ok()? - tail(a).ok()?;
            if !link.offset.is_finite() {
                return None;
            }
        }
        if !self.started {
            self.start(rig, placement)?;
        }
        if dt.is_finite() && dt > 0. {
            let total = self.elapsed + dt;
            let due = (total / STEP_SECONDS).floor();
            let capped = due > MAX_STEPS_PER_CALL as f32;
            let steps = if capped {
                MAX_STEPS_PER_CALL
            } else {
                due as u32
            };
            for step in 0..steps {
                // How far through the call the step's world lies: at its
                // own time, or, for a hitch whose surplus time is dropped,
                // spread evenly over the steps run, so no step sees most of
                // the frame's movement at once.
                let at = if capped {
                    (step + 1) as f32 / steps as f32
                } else {
                    (STEP_SECONDS - self.elapsed + step as f32 * STEP_SECONDS) / dt
                };
                let step_world = self.world.lerp(&placement, at.clamp(0., 1.));
                let step_world_matrix = step_world.matrix();
                if singular(step_world_matrix) {
                    return None;
                }
                if let Forces::Chain(force) = &mut force {
                    for &slot in &self.active_chains {
                        let chain = &self.chains[slot];
                        let root_world =
                            step_world_matrix.transform_point3(chain.animated_root_asset);
                        if !root_world.is_finite() {
                            return None;
                        }
                        let sampled = force(chain.original_index, root_world);
                        if !sampled.is_finite() {
                            return None;
                        }
                        self.chain_forces[slot] = sampled;
                    }
                }
                self.simulate(rig, &step_world, &mut force)?;
            }
            self.elapsed = if capped {
                0.
            } else {
                (total - steps as f32 * STEP_SECONDS).clamp(0., STEP_SECONDS)
            };
        }
        self.world = placement;
        self.write(rig, pose, &placement)
    }

    /// Starts the next call at rest in the pose it is given,
    /// as for a spawn, a teleport or a camera cut: no motion (world-space or
    /// centre-space) carries over.
    pub fn reset(&mut self) {
        self.started = false;
        self.elapsed = 0.;
    }

    /// Godot's `_init_joints`: each tail where the animated pose puts it,
    /// stored in centre space when its chain has a `center` node.
    fn start(&mut self, rig: &Rig, world: Placement) -> Option<()> {
        let world_matrix = world.matrix();
        for chain in &mut self.chains {
            if chain.center.is_some() {
                let center_world = world_matrix * chain.center_asset;
                if singular(center_world) {
                    return None;
                }
                chain.center_world = center_world;
                chain.center_world_inv = center_world.inverse();
            }
        }
        self.globals.fill(None);
        for bone in &mut self.bones {
            bone.turn = Quat::IDENTITY;
            bone.previous_turn = Quat::IDENTITY;
            if !bone.simulated {
                continue;
            }
            let global = rig
                .global(bone.node, &self.locals, &mut self.globals, &mut self.walk)
                .ok()?;
            let world_tail = world_matrix.transform_point3(bone.tail_at(global));
            let chain = &self.chains[bone.chain];
            let stored = if chain.center.is_some() {
                chain.center_world_inv.transform_point3(world_tail)
            } else {
                world_tail
            };
            if !stored.is_finite() {
                return None;
            }
            bone.tail = stored;
            bone.previous_tail = stored;
        }
        self.world = world;
        self.elapsed = 0.;
        self.started = true;
        Some(())
    }

    /// One fixed step of every chain under `world` (Godot's
    /// `_process_joints`), chain after chain in depth order, each bone after
    /// its parent; then `SHEET_ITERATIONS` rounds of the sheets' links put
    /// back to their lengths and collided against their shared colliders, each
    /// followed by every chain in a sheet or below one put back root to tip.
    /// Centered chains map their Verlet samples from centre space to world
    /// space at tick entry and back to centre space at tick exit.
    fn simulate(&mut self, rig: &Rig, world: &Placement, forces: &mut Forces<'_>) -> Option<()> {
        let Self {
            bones,
            chains,
            chain_forces,
            bone_forces,
            active_chains,
            collider_indices,
            links,
            collider_nodes,
            colliders,
            placed_colliders,
            locals,
            globals,
            walk,
            ..
        } = self;
        let world_matrix = world.matrix();
        for chain in chains.iter_mut() {
            if chain.center.is_some() {
                let center_world = world_matrix * chain.center_asset;
                if singular(center_world) {
                    return None;
                }
                chain.center_world = center_world;
                chain.center_world_inv = center_world.inverse();
            }
        }
        // Map centered Verlet samples into world space for this tick.
        for bone in bones.iter_mut() {
            if !bone.simulated {
                continue;
            }
            let chain = &chains[bone.chain];
            if chain.center.is_some() {
                bone.tail = chain.center_world.transform_point3(bone.tail);
                bone.previous_tail = chain.center_world.transform_point3(bone.previous_tail);
            }
        }
        if let Forces::Bone(force) = forces {
            for &slot in active_chains.iter() {
                let chain = &chains[slot];
                let range = chain.first_bone..chain.first_bone + chain.bone_count;
                for (index, i) in range.filter(|&i| bones[i].simulated).enumerate() {
                    let bone = &bones[i];
                    let velocity = (bone.tail - bone.previous_tail) / STEP_SECONDS;
                    if !bone.tail.is_finite() || !velocity.is_finite() {
                        return None;
                    }
                    let fraction = if chain.simulated_count == 1 {
                        1.
                    } else {
                        index as f32 / (chain.simulated_count - 1) as f32
                    };
                    bone_forces[i] = force(SpringBoneSample {
                        chain: chain.original_index,
                        bone: index,
                        fraction,
                        tail_world: bone.tail,
                        velocity_world: velocity,
                    });
                    if !bone_forces[i].is_finite() {
                        return None;
                    }
                }
            }
        }
        place(placed_colliders, colliders, collider_nodes, world_matrix)?;
        for bone in bones.iter() {
            locals[bone.node] = bone.animated_matrix;
        }
        globals.fill(None);
        for (index, bone) in bones.iter_mut().enumerate() {
            bone.reach = None;
            if !bone.simulated {
                continue;
            }
            let frame = frame(rig, bone.node, locals, globals, walk)?;
            let reach = Reach::of(bone, world_matrix, frame)?;
            let chain = &chains[bone.chain];
            let force = match forces {
                Forces::Chain(_) => chain_forces[bone.chain],
                Forces::Bone(_) => bone_forces[index],
            };
            let combined = force + bone.gravity;
            if !combined.is_finite() {
                return None;
            }
            let external = combined * STEP_SECONDS;
            // Integration of velocity by Verlet. Stiffness, as gravity, is
            // in world units, along the animated direction.
            let next = bone.tail
                + (bone.tail - bone.previous_tail) * (1. - bone.drag)
                + reach.axis * (bone.stiffness * STEP_SECONDS)
                + external;
            if !external.is_finite() || !next.is_finite() {
                return None;
            }
            bone.previous_tail = bone.tail;
            bone.previous_turn = bone.turn;
            let bone_colliders = &collider_indices
                [chain.colliders_start..chain.colliders_start + chain.colliders_len];
            settle(
                bone,
                next,
                frame,
                &reach,
                world,
                placed_colliders,
                bone_colliders,
            )?;
            locals[bone.node] = solved(bone, bone.turn, frame).matrix();
            globals[bone.node] = None;
            bone.reach = Some(reach);
        }
        if !links.is_empty() {
            for link in links.iter_mut() {
                link.rest = world_matrix.transform_vector3(link.offset).length();
                if !link.rest.is_finite() {
                    return None;
                }
                let [a, b] = link
                    .bones
                    .map(|bone| bones[bone].reach.map_or(0., |reach| reach.radius));
                link.radius = a.max(b);
            }
            let composed = bones
                .iter()
                .any(|bone| bone.restored && bone.head == Head::Composed);
            for round in 0..SHEET_ITERATIONS {
                pull(bones, links)?;
                collide_links(bones, links, placed_colliders, collider_indices)?;
                // The chains the links moved, back onto their bones, cone
                // limits and colliders, from the solved pose above them.
                let last = round + 1 == SHEET_ITERATIONS;
                let composes = |bone: &Bone| bone.restored && (last || bone.head == Head::Composed);
                if last || composed {
                    for bone in bones.iter().filter(|bone| composes(bone)) {
                        locals[bone.node] = bone.animated_matrix;
                    }
                    globals.fill(None);
                }
                for index in 0..bones.len() {
                    let bone = &bones[index];
                    if !(bone.restored && bone.simulated) {
                        continue;
                    }
                    let chain = &chains[bone.chain];
                    let bone_colliders = &collider_indices
                        [chain.colliders_start..chain.colliders_start + chain.colliders_len];
                    if composes(bone) {
                        let bone = &mut bones[index];
                        let frame = frame(rig, bone.node, locals, globals, walk)?;
                        let reach = Reach::of(bone, world_matrix, frame)?;
                        settle(
                            bone,
                            bone.tail,
                            frame,
                            &reach,
                            world,
                            placed_colliders,
                            bone_colliders,
                        )?;
                        locals[bone.node] = solved(bone, bone.turn, frame).matrix();
                        globals[bone.node] = None;
                    } else if let Some(reach) = bone.reach {
                        let origin = match bone.head {
                            Head::Above => bones[index - 1].tail,
                            _ => reach.origin,
                        };
                        let tail = onto_bone(
                            placed_colliders,
                            bone_colliders,
                            reach.radius,
                            origin,
                            reach.axis,
                            reach.length,
                            bone.tail,
                            bone.previous_tail,
                            bone.max_angle,
                        )?;
                        bones[index].tail = tail;
                    }
                }
            }
        }
        // Map centered Verlet samples back to centre space.
        for bone in bones.iter_mut() {
            if !bone.simulated {
                continue;
            }
            let chain = &chains[bone.chain];
            if chain.center.is_some() {
                bone.tail = chain.center_world_inv.transform_point3(bone.tail);
                bone.previous_tail = chain.center_world_inv.transform_point3(bone.previous_tail);
                if !bone.tail.is_finite() || !bone.previous_tail.is_finite() {
                    return None;
                }
            }
        }
        Some(())
    }

    /// Interpolate centre-space tails or unrestricted asset-space turns
    /// at the fraction of a step since the last tick. A turn between
    /// two collision-free or angle-valid steps can dip into a collider or past
    /// `max_angle`, so each bone's tail in the configuration drawn (this
    /// call's world, its parents as written) goes through the step's collider
    /// and cone pass against the colliders placed there, and the pose takes
    /// the turn to the result; the state is unchanged. Commits to `pose`
    /// atomically only after every simulated bone yields a finite rotation.
    fn write(&mut self, rig: &Rig, pose: &mut Pose, world: &Placement) -> Option<()> {
        let Self {
            bones,
            chains,
            collider_indices,
            colliders,
            collider_nodes,
            placed_colliders,
            locals,
            globals,
            walk,
            written_rotations,
            elapsed,
            ..
        } = self;
        let world_matrix = world.matrix();
        for chain in chains.iter_mut() {
            if chain.center.is_some() {
                let center_world = world_matrix * chain.center_asset;
                if singular(center_world) {
                    return None;
                }
                chain.center_world = center_world;
            }
        }
        place(placed_colliders, colliders, collider_nodes, world_matrix)?;
        for bone in bones.iter() {
            locals[bone.node] = bone.animated_matrix;
        }
        globals.fill(None);
        written_rotations.fill(None);
        let alpha = *elapsed / STEP_SECONDS;
        for (index, bone) in bones.iter().enumerate() {
            if !bone.simulated {
                continue;
            }
            let frame = frame(rig, bone.node, locals, globals, walk)?;
            let reach = Reach::of(bone, world_matrix, frame)?;
            let chain = &chains[bone.chain];
            let bone_colliders = &collider_indices
                [chain.colliders_start..chain.colliders_start + chain.colliders_len];
            let from = direction(frame.matrix.transform_vector3(bone.forward))?;
            let turn = if chain.center.is_some() {
                // Both samples belong to the current animated centre. Using
                // the last tick's asset-space turn would leave a bend behind
                // when the centre rotates between ticks.
                let sample = bone.previous_tail.lerp(bone.tail, alpha);
                let tail = chain.center_world.transform_point3(sample);
                let previous = chain.center_world.transform_point3(bone.previous_tail);
                let kept = onto_bone(
                    placed_colliders,
                    bone_colliders,
                    reach.radius,
                    reach.origin,
                    reach.axis,
                    reach.length,
                    tail,
                    previous,
                    bone.max_angle,
                )?;
                let to = direction(world.inverse_direction(kept - reach.origin))?;
                // A centre-space tail has no old asset-space turn to reuse
                // for a half-turn. Take the arc in this frame instead.
                from_to_rotation(from, to, Quat::IDENTITY)
            } else {
                let turn = bone.previous_turn.slerp(bone.turn, alpha);
                let axis = direction(world_matrix.transform_vector3(turn * from))?;
                let tail = reach.origin + axis * reach.length;
                let kept = keep_out(
                    placed_colliders,
                    bone_colliders,
                    reach.radius,
                    reach.origin,
                    reach.axis,
                    reach.length,
                    tail,
                    bone.tail,
                    bone.max_angle,
                )?;
                if kept == tail {
                    turn
                } else {
                    let to = direction(world.inverse_direction(kept - reach.origin))?;
                    from_to_rotation(from, to, turn)
                }
            };
            let local = solved(bone, turn, frame);
            if !local.rotation.is_finite() {
                return None;
            }
            locals[bone.node] = local.matrix();
            globals[bone.node] = None;
            written_rotations[index] = Some(local.rotation);
        }
        for (bone, rotation) in bones.iter().zip(written_rotations.iter()) {
            if let Some(rotation) = *rotation {
                pose.nodes[bone.node].rotation = rotation;
            }
        }
        Some(())
    }
}

/// A bone's head in the world and its length and radius there. Lengths are
/// in the node's space and scale with it (D-100), where Godot keeps them
/// unscaled: the bone is its animated axis taken into the world, and its
/// radius scales by the node's uniform scale.
#[derive(Clone, Copy, Debug)]
struct Reach {
    origin: Vec3,
    /// Unit animated axis in the world.
    axis: Vec3,
    length: f32,
    radius: f32,
}

impl Reach {
    fn of(bone: &Bone, world: Mat4, frame: Frame) -> Option<Self> {
        let to_world = world * frame.matrix;
        let axis = to_world.transform_vector3(bone.forward * bone.length);
        let length = axis.length();
        let radius = bone.radius * uniform_scale(to_world);
        if !to_world.is_finite() || !length.is_normal() || !radius.is_finite() {
            return None;
        }
        Some(Self {
            origin: to_world.w_axis.truncate(),
            axis: axis / length,
            length,
            radius,
        })
    }
}

/// Keep Godot's zero-vector fallback, but never turn an overflow into a zero.
fn direction(vector: Vec3) -> Option<Vec3> {
    vector
        .length_squared()
        .is_finite()
        .then(|| vector.normalize_or_zero())
}

/// The bone's tail taken from `tail` onto its length, cone limit and collider
/// pass, and its turn derived from where the tail lands: the turn, in the
/// asset's space, from the bone's animated direction there to the solved one
/// taken back from the world.
fn settle(
    bone: &mut Bone,
    tail: Vec3,
    frame: Frame,
    reach: &Reach,
    world: &Placement,
    colliders: &[ColliderShape],
    bone_colliders: &[usize],
) -> Option<()> {
    let tail = onto_bone(
        colliders,
        bone_colliders,
        reach.radius,
        reach.origin,
        reach.axis,
        reach.length,
        tail,
        bone.previous_tail,
        bone.max_angle,
    )?;
    bone.tail = tail;
    let from = direction(frame.matrix.transform_vector3(bone.forward))?;
    let to = direction(world.inverse_direction(tail - reach.origin))?;
    bone.turn = from_to_rotation(from, to, bone.turn);
    bone.turn.is_finite().then_some(())
}

/// Where `node` is in the asset's space with `locals`, composed by the rig.
/// `None` for a node or parent the rig cannot compose or whose rotation is
/// not finite (an axis scaled to zero).
fn frame(
    rig: &Rig,
    node: usize,
    locals: &[Mat4],
    globals: &mut [Option<Mat4>],
    walk: &mut Vec<usize>,
) -> Option<Frame> {
    let global = rig.global(node, locals, globals, walk).ok()?;
    let parent_rotation = match rig.nodes[node].parent {
        Some(parent) => rotation_of(rig.global(parent, locals, globals, walk).ok()?)?,
        None => Quat::IDENTITY,
    };
    Some(Frame {
        matrix: global,
        rotation: rotation_of(global)?,
        parent_rotation,
    })
}

/// A matrix's rotation, normalised; `None` if it is not finite.
fn rotation_of(matrix: Mat4) -> Option<Quat> {
    if singular(matrix) {
        return None;
    }
    let rotation = matrix.to_scale_rotation_translation().1.normalize();
    rotation.is_finite().then_some(rotation)
}

/// Whether `matrix` is non-finite, has a degenerate 3×3 (zero or collinear
/// axes relative to their lengths), or cannot invert cleanly to finite floats.
fn singular(matrix: Mat4) -> bool {
    let axes = Mat3::from_mat4(matrix);
    let volume = axes.x_axis.length() * axes.y_axis.length() * axes.z_axis.length();
    !matrix.is_finite()
        || !volume.is_finite()
        || volume == 0.
        || axes.determinant().abs() <= 1e-6 * volume
        || !matrix.inverse().is_finite()
}

/// The bone's node's transform relative to its parent once `turn` takes
/// its animated rotation in the asset's space to the solved one (Godot's
/// `get_local_pose_rotation`): only its rotation changes.
fn solved(bone: &Bone, turn: Quat, frame: Frame) -> Transform {
    let rotation = (frame.parent_rotation.inverse() * (turn * frame.rotation)).normalize();
    Transform {
        rotation,
        ..bone.animated
    }
}

/// Godot's `get_from_to_rotation`, modified to honour the solved direction
/// even when the bone has returned to rest or turned completely around.
fn from_to_rotation(from: Vec3, to: Vec3, previous: Quat) -> Quat {
    if from == Vec3::ZERO || to == Vec3::ZERO {
        return previous;
    }
    let dot = from.dot(to);
    // Near a half-turn cancellation in the cross product can tilt the axis.
    let axis = if dot < -1. + CMP_EPSILON {
        from.as_dvec3().cross(to.as_dvec3()).as_vec3()
    } else {
        from.cross(to)
    };
    if dot >= 0. && is_zero_approx(axis) {
        return Quat::IDENTITY;
    }
    let Some(unit) = axis.try_normalize() else {
        // At exactly 180 degrees any perpendicular axis works. Preserve an
        // existing solution, otherwise choose a deterministic half-turn.
        return if previous * from == to {
            previous
        } else {
            Quat::from_vec4(from.any_orthonormal_vector().extend(0.))
        };
    };
    Quat::from_axis_angle(unit, axis.length().atan2(dot))
}

/// Godot's `Vector3::is_zero_approx`.
fn is_zero_approx(vector: Vec3) -> bool {
    vector.abs().max_element() < CMP_EPSILON
}

#[cfg(test)]
#[path = "spring_bones_tests.rs"]
mod tests;
