//! Conditional actions from sgl-tech 2373218 (MIT, Copyright (c) 2026 Steve Pryde).
use super::super::{
    DT, MotionError, MotionFrame, MotionRoot, MotionTake, MotionWarpWindow, Pose, Quat, Rig, Vec3,
};
use super::{
    Profile, Result,
    gait::{predict, read_network},
};
use std::sync::Arc;

const BODY: usize = 98;
#[derive(Clone, serde::Deserialize)]
pub(super) struct Slot {
    name: String,
    #[serde(default)]
    bones: Vec<String>,
    #[serde(default)]
    morphs: Vec<[String; 2]>,
    grip: Option<GripMode>,
    root: Option<Vec<[f32; 4]>>,
    frames: usize,
    warp: Option<[usize; 2]>,
    #[serde(default)]
    flight: Vec<[usize; 2]>,
    exit: Option<usize>,
    travel_end: Option<usize>,
}

impl Slot {
    fn width(&self) -> usize {
        self.bones.len() * 4 + self.morphs.len()
    }
}

/// Relative blends the pitch and offsets height. Absolute carries an
/// unwrapped pitch contribution (including flips) and targets height.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GripMode {
    Relative,
    Absolute,
}

/// Metres from the shoulder, radians around the carry frame's X axis.
#[derive(Clone, Copy)]
pub struct Grip {
    pub mode: GripMode,
    pub weight: f32,
    pub pitch: f32,
    pub reach: f32,
    pub height: f32,
}

/// Only the channels supervised for this action are exposed.
pub struct ActionSample<'a> {
    body: &'a [f32],
    details: &'a [f32],
    binding: &'a Binding,
}
impl ActionSample<'_> {
    pub fn rotations(&self) -> [Quat; 22] {
        std::array::from_fn(|j| Quat::from_slice(&self.body[3 + 4 * j..7 + 4 * j]).normalize())
    }
    pub fn apply_details(&self, pose: &mut Pose) {
        self.binding.apply(pose, self.details);
    }
}

#[derive(Clone, Default)]
struct Binding {
    bones: Vec<usize>,
    morphs: Vec<usize>,
}
impl Binding {
    fn apply(&self, pose: &mut Pose, details: &[f32]) {
        let (q, weights) = details.split_at(self.bones.len() * 4);
        for (&id, v) in self.bones.iter().zip(q.chunks_exact(4)) {
            pose.nodes[id].rotation = Quat::from_slice(v).normalize();
        }
        for (&id, &value) in self.morphs.iter().zip(weights) {
            pose.morph_weights[id] = value.clamp(0., 1.);
        }
    }
}

struct Library {
    weights: Vec<Vec<f32>>,
    slots: Vec<Slot>,
}

/// A bound decoder with independent scratch and the most recent full-body plan.
#[derive(Clone)]
pub struct Actions {
    library: Arc<Library>,
    binding: Vec<Binding>,
    output: Vec<f32>,
    grips: Vec<Grip>,
    details: Vec<f32>,
    planned: Option<usize>,
}

impl Actions {
    pub(super) fn load(mut bytes: &[u8], p: &Profile) -> Result<Self> {
        if p.slots.is_empty() {
            return Err(MotionError::InvalidTake);
        }
        let mut names = std::collections::HashSet::new();
        for s in &p.slots {
            if s.name.trim().is_empty()
                || !names.insert(&s.name)
                || !(2..=65535).contains(&s.frames)
                || s.warp.is_some_and(|[a, b]| a >= b || b >= s.frames)
                || s.travel_end.is_some_and(|i| i >= s.frames)
                || s.exit.is_some_and(|i| i >= s.frames)
                || s.flight.iter().any(|&[a, b]| a >= b || b > s.frames)
                || s.root.as_ref().is_some_and(|r| {
                    r.len() != s.frames || !r.iter().flatten().all(|f| f.is_finite())
                })
                || s.bones.iter().any(|n| p.names.contains(n))
            {
                return Err(MotionError::InvalidTake);
            }
        }
        let mut weights = Vec::new();
        let mut width = 0;
        for bank in p.slots.chunks(3) {
            let n = BODY + bank.iter().map(Slot::width).sum::<usize>();
            if n > BODY + 4096 {
                return Err(MotionError::InvalidTake);
            }
            weights.push(read_network(
                super::section(&mut bytes)?,
                b"KZA1",
                2 * n,
                17,
                n,
            )?);
            width = width.max(n);
        }
        if !bytes.is_empty() {
            return Err(MotionError::InvalidTake);
        }
        Ok(Self {
            library: Arc::new(Library {
                weights,
                slots: p.slots.clone(),
            }),
            binding: Vec::new(),
            output: vec![0.; width],
            grips: Vec::new(),
            details: Vec::new(),
            planned: None,
        })
    }

    pub(super) fn bind(&mut self, rig: &Rig) -> Result<()> {
        for s in &self.library.slots {
            let bones = s
                .bones
                .iter()
                .map(|b| rig.node_index(b).ok_or(MotionError::InvalidRig))
                .collect::<Result<Vec<_>>>()?;
            let morphs = s
                .morphs
                .iter()
                .map(|[node, key]| {
                    rig.node_index(node)
                        .and_then(|i| rig.morph_index(i, key))
                        .ok_or(MotionError::InvalidRig)
                })
                .collect::<Result<Vec<_>>>()?;
            self.binding.push(Binding { bones, morphs });
        }
        Ok(())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.library.slots.iter().map(|s| s.name.as_str())
    }
    pub(super) fn index(&self, name: &str) -> Result<usize> {
        self.names()
            .position(|n| n == name)
            .ok_or(MotionError::InvalidInput)
    }
    pub(super) fn exit_index(&self, i: usize) -> Option<usize> {
        self.library.slots[i].exit
    }
    pub(super) fn warpable(&self, i: usize) -> bool {
        self.library.slots[i].warp.is_some()
    }
    pub fn exit(&self, name: &str) -> Option<usize> {
        self.library.slots.get(self.index(name).ok()?)?.exit
    }
    pub fn grip(&self, frame: usize) -> Option<Grip> {
        self.grips.get(frame).copied()
    }
    pub fn apply_details(&self, pose: &mut Pose, frame: usize) {
        if let Some(i) = self.planned {
            let s = &self.library.slots[i];
            if frame < s.frames && s.width() > 0 {
                self.binding[i].apply(
                    pose,
                    &self.details[frame * s.width()..(frame + 1) * s.width()],
                );
            }
        }
    }
    /// Sample by name for masked overlays. Context is normalized speed,
    /// lateral intent and left minus right support.
    pub fn sample(
        &mut self,
        name: &str,
        phase: f32,
        context: [f32; 3],
    ) -> Result<ActionSample<'_>> {
        let index = self.index(name)?;
        self.evaluate(index, phase, context)?;
        Ok(ActionSample {
            body: &self.output[..BODY],
            details: &self.output[self.range(index)],
            binding: &self.binding[index],
        })
    }
    fn range(&self, index: usize) -> std::ops::Range<usize> {
        let start = BODY
            + self.library.slots[index / 3 * 3..index]
                .iter()
                .map(Slot::width)
                .sum::<usize>();
        start..start + self.library.slots[index].width()
    }

    fn evaluate(&mut self, index: usize, phase: f32, context: [f32; 3]) -> Result<()> {
        if !phase.is_finite() || !context.iter().all(|v| v.is_finite()) {
            return Err(MotionError::InvalidInput);
        }
        let phase = phase.clamp(0., 1.);
        let mut x = [0.; 17];
        x[index % 3] = 2.;
        x[3] = phase * 2. - 1.;
        for (i, pair) in x[4..14].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let angle = (i + 1) as f32 * std::f32::consts::PI * phase;
            (pair[0], pair[1]) = angle.sin_cos();
        }
        x[14..].copy_from_slice(&context);
        let bank = index / 3;
        let n = BODY
            + self.library.slots[bank * 3..]
                .iter()
                .take(3)
                .map(Slot::width)
                .sum::<usize>();
        let (mean, rest) = self.library.weights[bank].split_at(n);
        let (scale, weights) = rest.split_at(n);
        let range = self.range(index);
        let out = &mut self.output[..n];
        predict(weights, &x, out);
        for (i, v) in out.iter_mut().enumerate() {
            *v = *v * scale[i] + mean[i];
        }
        if !out.iter().all(|v| v.is_finite())
            || out[3..91]
                .chunks_exact(4)
                .chain(
                    out[range]
                        .chunks_exact(4)
                        .take(self.binding[index].bones.len()),
                )
                .any(|q| Quat::from_slice(q).length_squared() < 1e-8)
        {
            return Err(MotionError::InvalidTake);
        }
        Ok(())
    }

    /// Generate once on entry. Auxiliary tracks use MotionSource::Action.frame.
    pub fn plan(&mut self, name: &str, context: [f32; 3]) -> Result<MotionTake> {
        let index = self.index(name)?;
        self.plan_index(index, context)
    }
    pub(super) fn plan_index(&mut self, index: usize, context: [f32; 3]) -> Result<MotionTake> {
        let library = self.library.clone();
        let spec = &library.slots[index];
        let count = spec.frames;
        let range = self.range(index);
        let mut frames = Vec::with_capacity(count);
        let mut rotations = Vec::with_capacity(count * 22);
        self.planned = None;
        self.grips.clear();
        self.details.clear();
        let mut root = MotionRoot::default();
        for i in 0..count {
            self.evaluate(index, i as f32 / (count - 1) as f32, context)?;
            let y = &self.output;
            rotations.extend(
                y[3..91]
                    .chunks_exact(4)
                    .map(|v| Quat::from_slice(v).normalize()),
            );
            self.details.extend_from_slice(&y[range.clone()]);
            if let Some(curve) = &spec.root {
                let [x, h, z, yaw] = curve[i.min(spec.travel_end.unwrap_or(i))];
                root = MotionRoot {
                    pos: Vec3::new(x, h, z),
                    yaw,
                };
            } else if i > 0 && spec.travel_end.is_none_or(|end| i <= end) {
                root.pos.z += y[93].max(0.) * DT;
            }
            let flight = spec.flight.iter().any(|&[a, b]| (a..b).contains(&i));
            let contacts = (!flight).then(|| [y[91].clamp(0., 1.), y[92].clamp(0., 1.)]);
            frames.push(MotionFrame {
                root,
                hip: Vec3::from_slice(y),
                contacts,
            });
            if let Some(mode) = spec.grip {
                self.grips.push(Grip {
                    mode,
                    weight: y[94].clamp(0., 1.),
                    pitch: y[95],
                    reach: y[96],
                    height: y[97],
                });
            }
        }
        let mut take = MotionTake::new(&frames, &rotations)?;
        if let Some([start, end]) = spec.warp {
            take = take.with_warp_window(MotionWarpWindow { start, end })?;
        }
        self.planned = Some(index);
        Ok(take)
    }
}
