//! Sampling and blending a rig's animation clips into poses, on the CPU: a
//! game calls it with its own times and weights, and feeds the pose to
//! `Rig::joint_matrices` and `Scene::set_instance_deformation`. Games own
//! clocks, transition decisions and layer order. An optional [`Inertializer`]
//! keeps output history across pose changes.
//!
//! Sampling follows the glTF 2.0 specification's animation sampler
//! interpolation (Appendix C), whose shortest-path spherical interpolation
//! blending shares. Blending and additive layering follow three.js r187's `PropertyMixer`
//! and `AnimationUtils.makeClipAdditive` (MIT,
//! <https://github.com/mrdoob/three.js/tree/r187/src/animation>), whose
//! formulas are rewritten here, not copied.
use glam::{Mat4, Quat, Vec3, Vec4};

use super::deformation::{Channel, ChannelValues, Clip, Interpolation, Rig, Transform};

mod ik;
mod inertialize;
mod neural;
pub use ik::{IkWorkspace, LookAtBone, TwoBoneIk};
pub use inertialize::Inertializer;
pub use neural::{
    NeuralMotionError, NeuralMotionFrame, NeuralMotionModel, NeuralMotionQuery, NeuralMotionRig,
    NeuralMotionState, integrate_root,
};

/// Per-node layer weights and one independent weight for all morphs.
/// `all` includes morphs. `none` and `subtree` preserve the receiving pose's
/// morphs. Node edits never change morph coverage. Weights clamp to 0..=1
/// with NaN treated as zero. Missing nodes have zero coverage.
#[derive(Clone, Debug, PartialEq)]
pub struct BoneMask {
    weights: Vec<f32>,
    morph_weight: f32,
}

impl BoneMask {
    pub fn all(rig: &Rig) -> Self {
        Self {
            weights: vec![1.; rig.nodes.len()],
            morph_weight: 1.,
        }
    }

    pub fn none(rig: &Rig) -> Self {
        Self {
            weights: vec![0.; rig.nodes.len()],
            morph_weight: 0.,
        }
    }

    pub fn subtree(rig: &Rig, root: usize, weight: f32) -> Self {
        let mut mask = Self::none(rig);
        mask.set_subtree(rig, root, weight);
        mask
    }

    pub fn set_node(&mut self, node: usize, weight: f32) -> &mut Self {
        if let Some(entry) = self.weights.get_mut(node) {
            *entry = layer_weight(weight);
        }
        self
    }

    /// Includes the root and every descendant, in any rig node order.
    pub fn set_subtree(&mut self, rig: &Rig, root: usize, weight: f32) -> &mut Self {
        if root < rig.nodes.len() && root < self.weights.len() {
            for (node, entry) in self.weights.iter_mut().enumerate() {
                if within(rig, node, root) {
                    *entry = layer_weight(weight);
                }
            }
        }
        self
    }

    pub fn set_morph_weight(&mut self, weight: f32) -> &mut Self {
        self.morph_weight = layer_weight(weight);
        self
    }

    /// Complements both the node weights and morph weight.
    pub fn invert(&mut self) -> &mut Self {
        for weight in &mut self.weights {
            *weight = 1. - *weight;
        }
        self.morph_weight = 1. - self.morph_weight;
        self
    }

    pub fn weight(&self, node: usize) -> f32 {
        self.weights.get(node).copied().unwrap_or(0.)
    }
}

fn layer_weight(weight: f32) -> f32 {
    if weight > 0. { weight.min(1.) } else { 0. }
}

fn within(rig: &Rig, mut node: usize, root: usize) -> bool {
    for _ in 0..rig.nodes.len() {
        if node == root {
            return true;
        }
        let Some(parent) = rig.nodes.get(node).and_then(|n| n.parent) else {
            break;
        };
        node = parent;
    }
    false
}

/// How a time past a clip's duration maps into it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Wrap {
    /// Each channel holds its first keyframe before its first time and its
    /// last after its last, as glTF defines.
    #[default]
    Clamp,
    /// The time wraps into `[0, duration)` (`Clip::duration`), as three.js's
    /// `LoopRepeat` does; a clip of no duration samples time zero.
    Loop,
}

/// A rig's pose: each node's transform relative to its parent and each
/// morph weight, in the rig's order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pose {
    pub nodes: Vec<Transform>,
    pub morph_weights: Vec<f32>,
}

impl Pose {
    /// `rig`'s rest pose.
    pub fn rest(rig: &Rig) -> Self {
        let mut pose = Self::default();
        pose.set_rest(rig);
        pose
    }

    /// `clip` at `time` seconds: the rig's rest pose with each of the clip's
    /// channels set as glTF interpolates it, so a node or morph weight the
    /// clip does not animate keeps its rest value. A channel the rig cannot
    /// take is skipped: one naming a node it lacks, without keyframes,
    /// whose value count does not match its keyframes and interpolation, or
    /// whose morph weights the node does not have. A NaN time samples time
    /// zero. The pose's buffers are reused.
    pub fn sample(&mut self, rig: &Rig, clip: &Clip, time: f32, wrap: Wrap) {
        self.set_rest(rig);
        let time = match wrap {
            _ if time.is_nan() => 0.,
            Wrap::Clamp => time,
            Wrap::Loop => {
                let duration = clip.duration();
                if duration > 0. && time.is_finite() {
                    time.rem_euclid(duration)
                } else {
                    0.
                }
            }
        };
        for channel in &clip.channels {
            self.sample_channel(rig, channel, time);
        }
    }

    /// Moves this pose towards `other` by `weight`, clamped to `0..=1`
    /// (zero keeps this pose, one takes `other`): translation, scale and
    /// morph weights linearly, rotation by shortest-path spherical
    /// interpolation, of each rotation normalised (a zero one is no
    /// rotation). Several poses blend incrementally, as three.js's
    /// `PropertyMixer` accumulates: start from the first and blend the
    /// `i`th in by `w_i / (w_1 + … + w_i)`. Both
    /// poses are of one rig; entries one lacks are left as they are.
    pub fn blend(&mut self, other: &Pose, weight: f32) {
        self.blend_layer(other, None, layer_weight(weight));
    }

    /// As [`Self::blend`], multiplying the clamped layer weight by the mask.
    pub fn blend_masked(&mut self, other: &Pose, mask: &BoneMask, weight: f32) {
        self.blend_layer(other, Some(mask), layer_weight(weight));
    }

    fn blend_layer(&mut self, other: &Pose, mask: Option<&BoneMask>, weight: f32) {
        for (i, (node, other)) in self.nodes.iter_mut().zip(&other.nodes).enumerate() {
            let weight = mask.map_or(weight, |m| weight * m.weight(i));
            if mask.is_some() && weight == 0. {
                continue;
            }
            node.translation = node.translation.lerp(other.translation, weight);
            node.rotation = slerp(node.rotation, other.rotation, weight);
            node.scale = node.scale.lerp(other.scale, weight);
        }
        let weight = mask.map_or(weight, |m| weight * m.morph_weight);
        if mask.is_some() && weight == 0. {
            return;
        }
        for (morph, other) in self.morph_weights.iter_mut().zip(&other.morph_weights) {
            *morph += (other - *morph) * weight;
        }
    }

    /// Adds `additive`'s difference from `reference`, scaled by `weight`,
    /// as three.js's additive blend mode does: translation, scale and morph
    /// weights add `weight * (additive - reference)`; rotation is followed
    /// by `weight` of the rotation from the reference to the additive pose
    /// (`rotation * slerp(identity, reference⁻¹ * additive, weight)`).
    /// Where `additive` equals `reference`, as at every node an additive
    /// clip does not animate when both are sampled from the same rig, the
    /// pose is unchanged. The reference is usually the additive clip
    /// sampled at its first time. All three poses are of one rig; a zero
    /// rotation in any of them is no rotation. A non-finite weight adds nothing.
    pub fn add(&mut self, additive: &Pose, reference: &Pose, weight: f32) {
        self.add_layer(additive, reference, None, weight);
    }

    /// As [`Self::add`], scaling the signed, unclamped delta weight by the mask.
    pub fn add_masked(&mut self, additive: &Pose, reference: &Pose, mask: &BoneMask, weight: f32) {
        self.add_layer(additive, reference, Some(mask), weight);
    }

    fn add_layer(
        &mut self,
        additive: &Pose,
        reference: &Pose,
        mask: Option<&BoneMask>,
        weight: f32,
    ) {
        if !weight.is_finite() {
            return;
        }
        for (i, (node, (additive, reference))) in self
            .nodes
            .iter_mut()
            .zip(additive.nodes.iter().zip(&reference.nodes))
            .enumerate()
        {
            let factor = mask.map_or(1., |m| m.weight(i));
            if factor == 0. {
                continue;
            }
            let weight = weight * factor;
            node.translation += (additive.translation - reference.translation) * weight;
            // Each normalised, so a non-unit rotation (a game-built pose)
            // still gives the delta's true angle, and a zero one is no
            // rotation rather than NaN.
            let delta = unit(reference.rotation).conjugate() * unit(additive.rotation);
            node.rotation = unit(unit(node.rotation) * slerp(Quat::IDENTITY, delta, weight));
            node.scale += (additive.scale - reference.scale) * weight;
        }
        let factor = mask.map_or(1., |m| m.morph_weight);
        if factor == 0. {
            return;
        }
        let weight = weight * factor;
        for (morph, (additive, reference)) in self
            .morph_weights
            .iter_mut()
            .zip(additive.morph_weights.iter().zip(&reference.morph_weights))
        {
            *morph += (additive - reference) * weight;
        }
    }

    /// Each node's matrix relative to its parent, into `locals` (cleared
    /// first and reused): `Rig::joint_matrices`'s input.
    pub fn local_matrices(&self, locals: &mut Vec<Mat4>) {
        locals.clear();
        locals.extend(self.nodes.iter().map(Transform::matrix));
    }

    /// Sets this pose to `rig`'s rest pose, reusing its buffers.
    fn set_rest(&mut self, rig: &Rig) {
        self.nodes.clear();
        self.nodes.extend(rig.nodes.iter().map(|node| node.rest));
        self.morph_weights.clear();
        self.morph_weights
            .extend(rig.morph_weights.iter().map(|weight| weight.rest));
    }

    /// Sets what `channel` animates to its value at `time`, if the rig can
    /// take it.
    fn sample_channel(&mut self, rig: &Rig, channel: &Channel, time: f32) {
        let times = channel.times.as_slice();
        let Some(node) = self
            .nodes
            .get_mut(channel.node)
            .filter(|_| !times.is_empty())
        else {
            return;
        };
        let per_key = match channel.interpolation {
            Interpolation::CubicSpline => 3,
            Interpolation::Step | Interpolation::Linear => 1,
        };
        let fits =
            |values: usize, width: usize| Some(values) == times.len().checked_mul(per_key * width);
        let segment = Segment::at(times, time);
        match &channel.values {
            ChannelValues::Translation(values) if fits(values.len(), 1) => {
                node.translation = segment.vector(channel.interpolation, values, 1, 0);
            }
            ChannelValues::Scale(values) if fits(values.len(), 1) => {
                node.scale = segment.vector(channel.interpolation, values, 1, 0);
            }
            ChannelValues::Rotation(values) if fits(values.len(), 1) => {
                node.rotation = segment.rotation(channel.interpolation, values);
            }
            ChannelValues::MorphWeights(values) => {
                // A node's morph weights are consecutive in the rig.
                let Some(first) = rig
                    .morph_weights
                    .iter()
                    .position(|weight| weight.node == channel.node)
                else {
                    return;
                };
                let width = rig.morph_weights[first..]
                    .iter()
                    .take_while(|weight| weight.node == channel.node)
                    .count();
                if !fits(values.len(), width) || first + width > self.morph_weights.len() {
                    return;
                }
                for (target, weight) in self.morph_weights[first..first + width]
                    .iter_mut()
                    .enumerate()
                {
                    *weight = segment.vector(channel.interpolation, values, width, target);
                }
            }
            _ => {}
        }
    }
}

/// Where a time falls among a channel's keyframe times.
#[derive(Clone, Copy, Debug)]
enum Segment {
    /// At or outside the keyframes: keyframe `key`'s value.
    Hold { key: usize },
    /// Between keyframes `key` and `key + 1`, `span` seconds apart, at the
    /// fraction `t` of the span.
    Between { key: usize, t: f32, span: f32 },
}

impl Segment {
    /// The segment of `times` (strictly increasing and not empty) holding
    /// `time`, found by a binary search.
    fn at(times: &[f32], time: f32) -> Self {
        let last = times.len() - 1;
        if time <= times[0] || last == 0 {
            return Self::Hold { key: 0 };
        }
        if time >= times[last] {
            return Self::Hold { key: last };
        }
        // Between the first and last times, so 1 <= after <= last when the
        // times increase; the clamp keeps a game-built channel's in range.
        let after = times
            .partition_point(|&key_time| key_time <= time)
            .clamp(1, last);
        let key = after - 1;
        let span = times[after] - times[key];
        let t = (time - times[key]) / span;
        // Times that do not increase (a game-built channel) would make `t`
        // fall outside 0..=1 or be NaN; hold the keyframe instead.
        if t.is_finite() && (0. ..=1.).contains(&t) {
            Self::Between { key, t, span }
        } else {
            Self::Hold { key }
        }
    }

    /// The value at this segment of a channel whose keyframes each hold
    /// `width` elements (a node's morph weights; one otherwise), element
    /// `item`. A cubic spline's keyframe holds its in-tangents, values and
    /// out-tangents in that order, each `width` elements.
    fn vector<T: Lerp>(
        self,
        interpolation: Interpolation,
        values: &[T],
        width: usize,
        item: usize,
    ) -> T {
        let element = |key: usize, part: usize| match interpolation {
            Interpolation::CubicSpline => values[(key * 3 + part) * width + item],
            Interpolation::Step | Interpolation::Linear => values[key * width + item],
        };
        match self {
            Self::Hold { key } => element(key, VALUE),
            Self::Between { key, t, span } => match interpolation {
                Interpolation::Step => element(key, VALUE),
                Interpolation::Linear => element(key, VALUE).lerp_to(element(key + 1, VALUE), t),
                Interpolation::CubicSpline => hermite(
                    [
                        element(key, VALUE),
                        element(key, OUT_TANGENT),
                        element(key + 1, IN_TANGENT),
                        element(key + 1, VALUE),
                    ],
                    t,
                    span,
                ),
            },
        }
    }

    /// A rotation channel's unit rotation at this segment: linear keys by
    /// shortest-path spherical interpolation, a cubic spline's components
    /// by the spline and then normalised, as glTF defines.
    fn rotation(self, interpolation: Interpolation, values: &[Quat]) -> Quat {
        let element = |key: usize, part: usize| match interpolation {
            Interpolation::CubicSpline => Vec4::from(values[key * 3 + part]),
            Interpolation::Step | Interpolation::Linear => Vec4::from(values[key]),
        };
        let rotation = match self {
            Self::Between { key, t, span } => match interpolation {
                Interpolation::Step => element(key, VALUE),
                Interpolation::Linear => Vec4::from(slerp(
                    Quat::from_vec4(element(key, VALUE)),
                    Quat::from_vec4(element(key + 1, VALUE)),
                    t,
                )),
                Interpolation::CubicSpline => hermite(
                    [
                        element(key, VALUE),
                        element(key, OUT_TANGENT),
                        element(key + 1, IN_TANGENT),
                        element(key + 1, VALUE),
                    ],
                    t,
                    span,
                ),
            },
            Self::Hold { key } => element(key, VALUE),
        };
        unit(Quat::from_vec4(rotation))
    }
}

/// A cubic-spline keyframe's in-tangent, value and out-tangent.
const IN_TANGENT: usize = 0;
const VALUE: usize = 1;
const OUT_TANGENT: usize = 2;

/// What a channel interpolates: a vector space's sum and scaling.
trait Lerp: Copy + std::ops::Add<Output = Self> + std::ops::Mul<f32, Output = Self> {
    fn lerp_to(self, end: Self, t: f32) -> Self {
        self * (1. - t) + end * t
    }
}

impl Lerp for f32 {}
impl Lerp for Vec3 {}
impl Lerp for Vec4 {}

/// glTF's cubic Hermite spline between keyframes `k` and `k + 1`, `span`
/// seconds apart, at the fraction `t`, from `[v_k, b_k, a_k+1, v_k+1]`
/// (value, out-tangent, next in-tangent, next value), the tangents scaled
/// by the span.
fn hermite<T: Lerp>([value, out_tangent, next_in_tangent, next]: [T; 4], t: f32, span: f32) -> T {
    let (t2, t3) = (t * t, t * t * t);
    value * (2. * t3 - 3. * t2 + 1.)
        + out_tangent * (span * (t3 - 2. * t2 + t))
        + next * (-2. * t3 + 3. * t2)
        + next_in_tangent * (span * (t3 - t2))
}

/// Shortest-path spherical interpolation from `from` to `to` by `t`, glTF's
/// for linear rotation keys: `to` is negated when the two lie more than a
/// half-turn apart (glTF's `s = sign(d)`), and where the angle between them
/// vanishes the result is the normalised linear interpolation, which avoids
/// dividing by its sine. Both are normalised first, so a key not quite unit
/// (glTF's normalised 8-bit and 16-bit rotations, or a game's pose) turns
/// by the true angle between the rotations, and a zero one, which has no
/// direction, is no rotation.
fn slerp(from: Quat, to: Quat, t: f32) -> Quat {
    let (from, mut to) = (Vec4::from(unit(from)), Vec4::from(unit(to)));
    let mut cos = from.dot(to);
    if cos < 0. {
        to = -to;
        cos = -cos;
    }
    let sin_squared = 1. - cos * cos;
    let (from_scale, to_scale) = if sin_squared > f32::EPSILON {
        let sin = sin_squared.sqrt();
        let angle = cos.acos();
        (((1. - t) * angle).sin() / sin, (t * angle).sin() / sin)
    } else {
        (1. - t, t)
    };
    Quat::from_vec4(from * from_scale + to * to_scale).normalize()
}

/// `q` normalised; a zero quaternion (degenerate keys, or a game's pose),
/// which has no direction, or one not finite, is no rotation.
fn unit(q: Quat) -> Quat {
    Quat::from_vec4(Vec4::from(q).normalize_or(Vec4::W))
}

#[cfg(test)]
#[path = "animation_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "animation/neural_tests.rs"]
mod neural_tests;
