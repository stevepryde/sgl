//! Caller-driven SGLM v1 inference. Only model loading, binding and state
//! construction allocate. State and binding must use the same model throughout.
use super::{BoneMask, Pose, Rig, unit, within};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::fmt;

mod model;
use model::Layer;
pub use model::{NeuralMotionModel, NeuralMotionQuery};

#[derive(Debug, PartialEq, Eq)]
pub enum NeuralMotionError {
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidLength,
    InvalidHeader,
    InvalidDimensions,
    InvalidParameter,
    MissingJoint(String),
    AmbiguousJoint(String),
    OutsideRoot(String),
    InvalidRootParent,
    NonFiniteState,
    InvalidInput,
    UnknownAction,
}

impl fmt::Display for NeuralMotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use NeuralMotionError::*;
        f.write_str(match self {
            InvalidMagic => "missing SGLM magic",
            UnsupportedVersion(v) => return write!(f, "unsupported SGLM version {v}"),
            InvalidLength => "incorrect SGLM file length",
            InvalidHeader => "invalid SGLM metadata or feature layout",
            InvalidDimensions => "invalid SGLM dimensions",
            InvalidParameter => "non-finite SGLM parameter or nonpositive deviation",
            MissingJoint(name) => return write!(f, "missing rig node {name}"),
            AmbiguousJoint(name) => return write!(f, "multiple bindings for joint {name}"),
            OutsideRoot(name) => return write!(f, "joint {name} outside modeled root"),
            NonFiniteState => "non-finite neural motion state or output",
            InvalidRootParent => "invalid static ancestor of modeled root",
            InvalidInput => "invalid neural motion query, intent or phase",
            UnknownAction => "unknown neural motion action",
        })
    }
}
impl std::error::Error for NeuralMotionError {}

/// Binding to a rig with static ancestors above the first modeled joint.
pub struct NeuralMotionRig {
    nodes: Vec<usize>,
    mask: BoneMask,
    to_parent: Mat4,
    inverse_rotation: Quat,
}

impl NeuralMotionRig {
    pub fn bind(model: &NeuralMotionModel, rig: &Rig) -> Result<Self, NeuralMotionError> {
        let mut mask = BoneMask::none(rig);
        let mut nodes = Vec::with_capacity(model.joint_names().len());
        for name in model.joint_names() {
            let mut matches = rig
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.name.as_ref() == Some(name));
            let (index, _) = matches
                .next()
                .ok_or_else(|| NeuralMotionError::MissingJoint(name.clone()))?;
            if matches.next().is_some() || mask.weight(index) != 0. {
                return Err(NeuralMotionError::AmbiguousJoint(name.clone()));
            }
            if let Some(&root) = nodes.first()
                && !within(rig, index, root)
            {
                return Err(NeuralMotionError::OutsideRoot(name.clone()));
            }
            mask.set_node(index, 1.);
            nodes.push(index);
        }
        let mut parent = rig.nodes[nodes[0]].parent;
        let mut transform = Mat4::IDENTITY;
        let mut rotation = Quat::IDENTITY;
        for _ in 0..rig.nodes.len() {
            let Some(i) = parent else { break };
            let node = rig
                .nodes
                .get(i)
                .ok_or(NeuralMotionError::InvalidRootParent)?;
            let scale = node.rest.scale;
            if mask.weight(i) != 0.
                || !node.rest.rotation.is_normalized()
                || !scale.is_finite()
                || scale.x <= 0.
                || scale != Vec3::splat(scale.x)
            {
                return Err(NeuralMotionError::InvalidRootParent);
            }
            transform = node.rest.matrix() * transform;
            rotation = node.rest.rotation * rotation;
            parent = node.parent;
        }
        let det = transform.determinant();
        if parent.is_some() || !det.is_finite() || det == 0. || !transform.is_finite() {
            return Err(NeuralMotionError::InvalidRootParent);
        }
        let to_parent = transform.inverse();
        if !to_parent.is_finite() {
            return Err(NeuralMotionError::InvalidRootParent);
        }
        Ok(Self {
            nodes,
            mask,
            to_parent,
            inverse_rotation: unit(rotation).conjugate(),
        })
    }

    /// Full coverage on modeled nodes only, with no morph coverage.
    pub fn model_mask(&self) -> &BoneMask {
        &self.mask
    }
}

/// Output borrowed until the next state update. Distances are metres,
/// rates are per second and positive yaw turns +Z toward +X.
pub struct NeuralMotionFrame<'a> {
    /// Parent-local, except the first joint in the moving yaw frame.
    pub rotations: &'a [Quat],
    pub root_position: Vec3,
    pub root_velocity: Vec3,
    pub root_yaw_rate: f32,
    /// Probabilities in effector order.
    pub contacts: &'a [f32],
    /// Physical features for trajectory reprojection.
    pub features: &'a [f32],
    pub gate_weights: &'a [f32],
}

/// Per-actor recurrent state and scratch. Reuse with the model passed to
/// [Self::new]. Project at a start or seek, step on subsequent fixed ticks.
pub struct NeuralMotionState {
    s: Vec<f32>,
    features: Vec<f32>,
    gate_input: Vec<f32>,
    gates: Vec<f32>,
    input: Vec<f32>,
    scratch: Scratch,
    rotations: Vec<Quat>,
    root: Vec3,
    history: Vec<[f32; 2]>,
    smoothing: bool,
    seeded: bool,
}

impl NeuralMotionState {
    pub fn new(m: &NeuralMotionModel) -> Self {
        let s = m.feature_dim() + m.latent_dim();
        let e = m.effector_names().len();
        let width = [&m.gate, &m.decoder, &m.stepper, &m.projector]
            .into_iter()
            .flatten()
            .map(|l| l.rows)
            .max()
            .unwrap();
        Self {
            s: vec![0.; s],
            features: vec![0.; m.feature_dim()],
            gate_input: vec![0.; m.skill_names().len() + 2 + e],
            gates: vec![0.; m.expert_count()],
            input: vec![0.; s + m.intent_dim()],
            scratch: Scratch {
                a: vec![0.; width],
                b: vec![0.; width],
            },
            rotations: vec![Quat::IDENTITY; m.joint_names().len()],
            root: Vec3::ZERO,
            history: vec![[0.; 2]; m.pose_dim()],
            smoothing: false,
            seeded: false,
        }
    }

    /// Enable causal [1,2,1]/4 filtering of decoded bases and root motion
    /// (one tick of delay). Call again to reset history on a seek.
    pub fn set_smoothing(&mut self, enabled: bool) {
        self.smoothing = enabled;
        self.seeded = false;
    }

    /// Replace the recurrent state from a full raw feature vector.
    pub fn project(&mut self, m: &NeuralMotionModel, raw: &[f32]) -> Result<(), NeuralMotionError> {
        if raw.len() != m.feature_dim() || !raw.iter().all(|v| v.is_finite()) {
            return Err(NeuralMotionError::InvalidInput);
        }
        let input = &mut self.input[..raw.len()];
        m.x.normalize(raw, 0, input);
        let candidate = self.scratch.run(&m.projector, input, &[1.]);
        require_finite(candidate)?;
        self.s.copy_from_slice(candidate);
        Ok(())
    }

    /// Advance one tick using just the raw intent (tags through clock).
    pub fn step(&mut self, m: &NeuralMotionModel, intent: &[f32]) -> Result<(), NeuralMotionError> {
        if intent.len() != m.intent_dim() || !intent.iter().all(|v| v.is_finite()) {
            return Err(NeuralMotionError::InvalidInput);
        }
        let (state, next) = self.input.split_at_mut(self.s.len());
        state.copy_from_slice(&self.s);
        m.x.normalize(intent, m.kin, next);
        let candidate = self.scratch.run(&m.stepper, &self.input, &[1.]);
        for (next, &old) in candidate.iter_mut().zip(&self.s) {
            *next += m.carry() * old;
        }
        require_finite(candidate)?;
        self.s.copy_from_slice(candidate);
        Ok(())
    }

    /// Decode the current state. With smoothing enabled call once per tick.
    /// A failed decode leaves the last writable pose and filter history intact.
    pub fn decode(
        &mut self,
        m: &NeuralMotionModel,
    ) -> Result<NeuralMotionFrame<'_>, NeuralMotionError> {
        let x = m.feature_dim();
        let t = m.skill_names().len();
        self.features.copy_from_slice(&self.s[..x]);
        m.x.restore(&mut self.features);
        let f = &self.features;
        require_finite(f)?;
        let hip = Vec3::from_slice(&f[m.kin - 3..]);
        self.gate_input[..t].copy_from_slice(&f[m.kin..m.kin + t]);
        self.gate_input[t] = hip.x.hypot(hip.z);
        self.gate_input[t + 1] = hip.y;
        let effectors = &f[m.future_frames().len() * 5..m.kin - 3];
        for (c, effector) in self.gate_input[t + 2..]
            .iter_mut()
            .zip(effectors.chunks_exact(6))
        {
            *c = (-Vec3::from_slice(&effector[3..]).length_squared()).exp();
        }
        let logits = self.scratch.run(&m.gate, &self.gate_input, &[1.]);
        require_finite(logits)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for (g, logit) in self.gates.iter_mut().zip(logits) {
            *g = (*logit - max).exp();
        }
        let sum = self.gates.iter().sum::<f32>();
        for g in &mut self.gates {
            *g /= sum;
        }

        let input = &mut self.input[..self.s.len()];
        input.copy_from_slice(&self.s);
        m.z.restore(&mut input[x..]);
        let output = self.scratch.run(&m.decoder, input, &self.gates);
        let (pose, contacts) = output.split_at_mut(m.pose_dim());
        m.y.restore(pose);
        require_finite(pose)?;
        require_finite(contacts)?;
        for c in contacts.iter_mut() {
            *c = 1. / (1. + (-c.clamp(-80., 80.)).exp());
        }
        let (bases, root) = pose.split_at_mut(self.rotations.len() * 6);
        for (r, columns) in self.rotations.iter_mut().zip(bases.chunks_exact(6)) {
            *r = rotation(columns);
        }
        if self.smoothing {
            // Filter orthonormal columns, never the network's unconstrained 6D values.
            for (r, columns) in self.rotations.iter().zip(bases.chunks_exact_mut(6)) {
                columns[..3].copy_from_slice(&(*r * Vec3::X).to_array());
                columns[3..].copy_from_slice(&(*r * Vec3::Y).to_array());
            }
            for (v, h) in bases
                .iter_mut()
                .chain(root.iter_mut())
                .zip(&mut self.history)
            {
                let current = *v;
                if !self.seeded {
                    *h = [current; 2];
                }
                // Scale first so even a constant f32::MAX signal stays finite.
                *v = current * 0.25 + h[1] * 0.5 + h[0] * 0.25;
                *h = [h[1], current];
            }
            self.seeded = true;
            for (r, columns) in self.rotations.iter_mut().zip(bases.chunks_exact(6)) {
                *r = rotation(columns);
            }
        }
        self.root = Vec3::from_slice(root);
        Ok(NeuralMotionFrame {
            rotations: &self.rotations,
            root_position: self.root,
            root_velocity: Vec3::from_slice(&root[3..]),
            root_yaw_rate: root[6],
            contacts,
            features: &self.features,
            gate_weights: &self.gates,
        })
    }

    /// Write the last decode into a pose sized for the bound rig. Preserve
    /// unmodeled nodes, scales and all morphs.
    pub fn write_pose(&self, binding: &NeuralMotionRig, rig: &Rig, pose: &mut Pose) {
        for (&node, &r) in binding.nodes.iter().zip(&self.rotations) {
            pose.nodes[node].rotation = r;
            pose.nodes[node].translation = rig.nodes[node].rest.translation;
        }
        let root = &mut pose.nodes[binding.nodes[0]];
        root.rotation = binding.inverse_rotation * self.rotations[0];
        root.translation = binding.to_parent.transform_point3(self.root);
    }
}

fn require_finite(values: &[f32]) -> Result<(), NeuralMotionError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(NeuralMotionError::NonFiniteState)
    }
}

/// Advance yaw in radians before rotating local velocity into world axes.
/// Leave both unchanged if any input or result is non-finite.
pub fn integrate_root(
    position: &mut Vec3,
    yaw: &mut f32,
    velocity_local: Vec3,
    yaw_rate: f32,
    dt: f32,
) {
    if !dt.is_finite()
        || !velocity_local.is_finite()
        || !yaw_rate.is_finite()
        || !position.is_finite()
        || !yaw.is_finite()
    {
        return;
    }
    let next_yaw = *yaw + yaw_rate * dt;
    if !next_yaw.is_finite() {
        return;
    }
    let next_position = *position + Quat::from_rotation_y(next_yaw) * (velocity_local * dt);
    if next_position.is_finite() {
        *position = next_position;
        *yaw = next_yaw;
    }
}

fn rotation(columns: &[f32]) -> Quat {
    let a = Vec3::from_slice(columns).as_dvec3();
    let b = Vec3::from_slice(&columns[3..]).as_dvec3();
    let a_len = a.length();
    let b_len = b.length();
    if !a_len.is_finite() || a_len < 1e-8 || !b_len.is_finite() || b_len < 1e-8 {
        return Quat::IDENTITY;
    }
    let x = a / a_len;
    let b_unit = b / b_len;
    let cross = x.cross(b_unit);
    let cross_len = cross.length();
    if !cross_len.is_finite() || cross_len < 1e-6 {
        return Quat::IDENTITY;
    }
    let z = cross / cross_len;
    let y = z.cross(x);
    unit(Quat::from_mat3(&Mat3::from_cols(
        x.as_vec3(),
        y.as_vec3(),
        z.as_vec3(),
    )))
}

struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Scratch {
    fn run(&mut self, layers: &[Layer], input: &[f32], gates: &[f32]) -> &mut [f32] {
        let (mut src, mut dst) = (&mut self.a, &mut self.b);
        let mut width = 0;
        for (i, layer) in layers.iter().enumerate() {
            let v = if i == 0 { input } else { &src[..width] };
            width = layer.rows;
            let out = &mut dst[..width];
            out.fill(0.);
            let mut weights = layer.weights.chunks_exact(v.len());
            for (&gate, biases) in gates.iter().zip(layer.biases.chunks_exact(width)) {
                for ((y, b), row) in out.iter_mut().zip(biases).zip(&mut weights) {
                    *y += gate * (dot(row, v) + b);
                }
            }
            if i + 1 < layers.len() {
                for y in out {
                    if *y < 0. {
                        *y = y.exp_m1();
                    }
                }
            }
            std::mem::swap(&mut src, &mut dst);
        }
        &mut src[..width]
    }
}

// Independent lanes keep long dense rows vectorizable without unsafe code.
fn dot(row: &[f32], input: &[f32]) -> f32 {
    let (w, tail_w) = row.as_chunks::<4>();
    let (x, tail_x) = input.as_chunks::<4>();
    let mut sum = Vec4::ZERO;
    for (&a, &b) in w.iter().zip(x) {
        sum += Vec4::from_array(a) * Vec4::from_array(b);
    }
    tail_w
        .iter()
        .zip(tail_x)
        .fold(sum.element_sum(), |s, (a, b)| s + a * b)
}
