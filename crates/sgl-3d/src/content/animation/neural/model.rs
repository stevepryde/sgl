//! SGLM v1 file layout. All dimensional arithmetic is checked before sizing
//! any numeric buffers, including on 32-bit targets.
use super::NeuralMotionError::{self, *};
use crate::content::f16_to_f32;
use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeMap;

const MAX_METADATA_BYTES: usize = 4 * 1024 * 1024;
// Bound the whole expanded model, leaving room for the source and actor
// buffers in a wasm32 address space. This also bounds each individual Vec.
const MAX_NUMERIC_BYTES: usize = 256 * 1024 * 1024;

// Serde also accepts structs as positional arrays. SGLM requires objects
// with named fields, even when the arrays would have the right shapes.
fn object<'de, T: Deserialize<'de>, D: Deserializer<'de>>(d: D) -> Result<T, D::Error> {
    struct Object<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an SGLM JSON object")
        }
        fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<T, M::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }
    d.deserialize_map(Object(std::marker::PhantomData))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    future_frames: [usize; 3],
    trajectory: [String; 5],
    effectors: [String; 6],
    hip: [String; 3],
    tags: usize,
    anchor: Vec<String>,
    action_tags: usize,
    clock: [String; 6],
}

type Shape = [usize; 3];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Networks {
    gate: Vec<Shape>,
    decoder: Vec<Shape>,
    stepper: Vec<Shape>,
    projector: Vec<Shape>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    x: usize,
    y: usize,
    z: usize,
    rate: f32,
    experts: usize,
    carry: f32,
    goal: bool,
    joint_names: Vec<String>,
    effector_names: Vec<String>,
    skill_names: Vec<String>,
    actions: Vec<String>,
    commands: BTreeMap<String, (String, usize)>,
    #[serde(deserialize_with = "object")]
    layout: Layout,
    #[serde(deserialize_with = "object")]
    networks: Networks,
}

impl Header {
    fn validate(&self, payload: &[u8]) -> Result<usize, NeuralMotionError> {
        let l = &self.layout;
        let e = self.effector_names.len();
        let t = self.skill_names.len();
        let a = self.actions.len();
        let anchor = ["active", "dx", "dy", "dz", "fx", "fz"];
        let clock = ["side", "u", "sin", "cos", "sin2", "cos2"];
        if self.experts == 0
            || self.rate <= 0.
            || !self.rate.is_finite()
            || !self.carry.is_finite()
            || self.joint_names.is_empty()
            || l.trajectory != ["dx", "dy", "dz", "fx", "fz"]
            || l.effectors != ["px", "py", "pz", "vx", "vy", "vz"]
            || l.hip != ["vx", "vy", "vz"]
            || l.tags != t
            || l.action_tags != a
            || l.anchor != anchor[..if self.goal { 6 } else { 0 }]
            || l.clock != clock
            || self.commands.len() != a
            || self.commands.iter().any(|(name, (skill, samples))| {
                !self.actions.contains(name) || *samples < 2 || !self.skill_names.contains(skill)
            })
        {
            return Err(InvalidHeader);
        }
        let b = sum(&[18, product(6, e)?])?;
        if self.z == 0
            || self.x != sum(&[b, t, l.anchor.len(), a, l.clock.len()])?
            || self.y != sum(&[product(6, self.joint_names.len())?, 7])?
        {
            return Err(InvalidDimensions);
        }
        let s = sum(&[self.x, self.z])?;
        let n = &self.networks;
        let stats_bytes = product(8, sum(&[s, self.y])?)?;
        let mut parameters = 0;
        for (layers, experts, mut input, output) in [
            (&n.gate, 1, sum(&[t, 2, e])?, self.experts),
            (&n.decoder, self.experts, s, sum(&[self.y, e])?),
            (&n.stepper, 1, sum(&[s, self.x - b])?, s),
            (&n.projector, 1, self.x, s),
        ] {
            for &[k, rows, cols] in layers {
                if k != experts || cols != input || rows == 0 {
                    return Err(InvalidDimensions);
                }
                let params = product(product(k, rows)?, sum(&[cols, 1])?)?;
                parameters = sum(&[parameters, params])?;
                input = rows;
            }
            if layers.is_empty() || input != output {
                return Err(InvalidDimensions);
            }
        }
        let expanded = sum(&[stats_bytes, product(parameters, size_of::<f32>())?])?;
        if expanded > MAX_NUMERIC_BYTES.min(isize::MAX as usize) {
            return Err(InvalidDimensions);
        }
        if sum(&[stats_bytes, product(parameters, 2)?])? != payload.len() {
            return Err(InvalidLength);
        }
        // Reject bad values even at EOF before allocating the expanded model.
        let mut data = payload;
        for width in [self.x, self.y, self.z] {
            let (stats, rest) = data.split_at(width * 8);
            data = rest;
            for (i, word) in stats.as_chunks::<4>().0.iter().enumerate() {
                let value = f32::from_le_bytes(*word);
                if !value.is_finite() || (i >= width && value <= 0.) {
                    return Err(InvalidParameter);
                }
            }
        }
        if data
            .as_chunks::<2>()
            .0
            .iter()
            .any(|b| u16::from_le_bytes(*b) & 0x7c00 == 0x7c00)
        {
            return Err(InvalidParameter);
        }
        Ok(b)
    }
}

fn product(a: usize, b: usize) -> Result<usize, NeuralMotionError> {
    a.checked_mul(b).ok_or(InvalidDimensions)
}

fn sum(terms: &[usize]) -> Result<usize, NeuralMotionError> {
    terms
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
        .ok_or(InvalidDimensions)
}

pub(super) struct Layer {
    pub rows: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

pub(super) struct Stats {
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl Stats {
    pub fn normalize(&self, raw: &[f32], start: usize, out: &mut [f32]) {
        for (i, (v, dst)) in raw.iter().zip(out).enumerate() {
            *dst = (v - self.mean[start + i]) / self.std[start + i];
        }
    }

    pub fn restore(&self, values: &mut [f32]) {
        for ((v, scale), mean) in values.iter_mut().zip(&self.std).zip(&self.mean) {
            *v = *v * scale + mean;
        }
    }
}

/// Shared, immutable SGLM v1 weights and feature metadata.
pub struct NeuralMotionModel {
    header: Header,
    pub(super) x: Stats,
    pub(super) y: Stats,
    pub(super) z: Stats,
    pub(super) gate: Vec<Layer>,
    pub(super) decoder: Vec<Layer>,
    pub(super) stepper: Vec<Layer>,
    pub(super) projector: Vec<Layer>,
    pub(super) kin: usize,
}

impl NeuralMotionModel {
    /// Reads one complete .nmm file, including unaligned little-endian parameters.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NeuralMotionError> {
        let (prefix, bytes) = bytes.split_at_checked(12).ok_or(InvalidLength)?;
        if &prefix[..4] != b"SGLM" {
            return Err(InvalidMagic);
        }
        let version = u32::from_le_bytes(prefix[4..8].try_into().unwrap());
        if version != 1 {
            return Err(UnsupportedVersion(version));
        }
        let len = u32::from_le_bytes(prefix[8..].try_into().unwrap()) as usize;
        if len > MAX_METADATA_BYTES {
            return Err(InvalidLength);
        }
        let (json, payload) = bytes.split_at_checked(len).ok_or(InvalidLength)?;
        let mut reader = serde_json::Deserializer::from_slice(json);
        let header: Header = object(&mut reader).map_err(|_| InvalidHeader)?;
        reader.end().map_err(|_| InvalidHeader)?;
        let kin = header.validate(payload)?;

        let (stats, params) = payload.split_at(8 * (header.x + header.y + header.z));
        let mut words = stats
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes);
        let mut read_stats = |n| Stats {
            mean: words.by_ref().take(n).collect(),
            std: words.by_ref().take(n).collect(),
        };
        let mut halves = params.as_chunks::<2>().0.iter().copied().map(f16_to_f32);
        let mut read_net = |layers: &[Shape]| {
            layers
                .iter()
                .map(|&[k, rows, cols]| Layer {
                    rows,
                    weights: halves.by_ref().take(k * rows * cols).collect(),
                    biases: halves.by_ref().take(k * rows).collect(),
                })
                .collect()
        };
        let n = &header.networks;
        Ok(Self {
            x: read_stats(header.x),
            y: read_stats(header.y),
            z: read_stats(header.z),
            gate: read_net(&n.gate),
            decoder: read_net(&n.decoder),
            stepper: read_net(&n.stepper),
            projector: read_net(&n.projector),
            header,
            kin,
        })
    }

    pub fn rate(&self) -> f32 {
        self.header.rate
    }
    pub fn joint_names(&self) -> &[String] {
        &self.header.joint_names
    }
    pub fn effector_names(&self) -> &[String] {
        &self.header.effector_names
    }
    pub fn skill_names(&self) -> &[String] {
        &self.header.skill_names
    }
    pub fn action_names(&self) -> &[String] {
        &self.header.actions
    }
    /// Skill and sample count including the endpoint.
    pub fn command(&self, action: &str) -> Option<(&str, usize)> {
        self.header
            .commands
            .get(action)
            .map(|(skill, n)| (skill.as_str(), *n))
    }
    pub fn future_frames(&self) -> &[usize] {
        &self.header.layout.future_frames
    }
    pub fn has_goal(&self) -> bool {
        self.header.goal
    }
    pub fn feature_dim(&self) -> usize {
        self.header.x
    }
    pub fn latent_dim(&self) -> usize {
        self.header.z
    }
    pub fn expert_count(&self) -> usize {
        self.header.experts
    }
    pub fn x_mean(&self) -> &[f32] {
        &self.x.mean
    }
    pub fn x_std(&self) -> &[f32] {
        &self.x.std
    }
    /// Number of trailing raw query components consumed by one step.
    pub fn intent_dim(&self) -> usize {
        self.header.x - self.kin
    }
    pub(super) fn carry(&self) -> f32 {
        self.header.carry
    }
    pub(super) fn pose_dim(&self) -> usize {
        self.header.y
    }

    /// Reset caller storage to the training mean and expose the raw blocks.
    pub fn query_from_mean<'a>(
        &self,
        raw: &'a mut [f32],
    ) -> Result<NeuralMotionQuery<'a>, NeuralMotionError> {
        if raw.len() != self.feature_dim() {
            return Err(InvalidInput);
        }
        raw.copy_from_slice(self.x_mean());
        self.build_query(raw)
    }

    /// View an existing raw query without clearing it. Use raw zeros for
    /// inactive anchors and for action tags and clock without an action.
    pub fn build_query<'a>(
        &self,
        raw: &'a mut [f32],
    ) -> Result<NeuralMotionQuery<'a>, NeuralMotionError> {
        if raw.len() != self.feature_dim() {
            return Err(InvalidInput);
        }
        let (trajectory, rest) = raw.split_at_mut(5 * self.future_frames().len());
        let (effectors, rest) = rest.split_at_mut(6 * self.effector_names().len());
        let (hip, rest) = rest.split_at_mut(3);
        let (tags, rest) = rest.split_at_mut(self.skill_names().len());
        let (anchor, rest) = rest.split_at_mut(self.header.layout.anchor.len());
        let (action_tags, clock) = rest.split_at_mut(self.action_names().len());
        Ok(NeuralMotionQuery {
            trajectory: trajectory.as_chunks_mut().0,
            effectors: effectors.as_chunks_mut().0,
            hip: hip.try_into().unwrap(),
            tags,
            anchor: anchor.try_into().ok(),
            action_tags,
            clock: clock.try_into().ok(),
        })
    }

    /// Fill one command at normalised phase u. Unknown kinematics and goal
    /// stay at the mean, becoming zero after normalisation.
    pub fn command_query(
        &self,
        raw: &mut [f32],
        action: &str,
        u: f32,
        reflected: bool,
    ) -> Result<(), NeuralMotionError> {
        let (skill, _) = self.command(action).ok_or(UnknownAction)?;
        if !(0.0..=1.0).contains(&u) {
            return Err(InvalidInput);
        }
        let q = self.query_from_mean(raw)?;
        q.tags.fill(0.);
        q.tags[self.skill_names().iter().position(|s| s == skill).unwrap()] = 1.;
        q.action_tags.fill(0.);
        q.action_tags[self
            .action_names()
            .iter()
            .position(|s| s == action)
            .unwrap()] = 1.;
        let a = std::f64::consts::TAU * f64::from(u);
        *q.clock.unwrap() = [
            if reflected { -1. } else { 1. },
            u,
            a.sin() as f32,
            a.cos() as f32,
            (2. * a).sin() as f32,
            (2. * a).cos() as f32,
        ];
        Ok(())
    }
}

/// Writable raw feature blocks in model order, in the current yaw frame.
pub struct NeuralMotionQuery<'a> {
    /// [dx, dy, dz, facing x, facing z] for each future frame.
    pub trajectory: &'a mut [[f32; 5]],
    /// Root-relative position then world velocity, both in local axes.
    pub effectors: &'a mut [[f32; 6]],
    pub hip: &'a mut [f32; 3],
    /// Fuzzy skill weights in 0..=1.
    pub tags: &'a mut [f32],
    /// [active, dx, dy, dz, facing x, facing z].
    pub anchor: Option<&'a mut [f32; 6]>,
    pub action_tags: &'a mut [f32],
    /// [side, u, sin(2πu), cos(2πu), sin(4πu), cos(4πu)].
    pub clock: Option<&'a mut [f32; 6]>,
}
