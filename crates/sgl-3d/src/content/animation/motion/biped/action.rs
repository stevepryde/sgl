//! Conditional actions from sgl-tech 2373218 (MIT, Copyright (c) 2026 Steve Pryde).
use super::super::{
    DT, MotionError, MotionFrame, MotionRoot, MotionTake, MotionWarpWindow, Quat, Vec3,
};
use super::{
    Profile, Result,
    gait::{predict, read_network},
};
use std::sync::Arc;

const BODY: usize = 98;
#[derive(Clone, serde::Deserialize)]
pub(super) struct Slot {
    frames: usize,
    warp: Option<[usize; 2]>,
    #[serde(default)]
    flight: Vec<[usize; 2]>,
    exit: Option<usize>,
    travel_end: Option<usize>,
}

/// Optional prop controls. Application to a socket or IK target belongs to the game.
#[derive(Clone, Copy)]
pub struct Grip {
    pub weight: f32,
    pub pitch: f32,
    pub reach: f32,
    pub height: f32,
}

/// One generated pose. Detail outputs (e.g. finger rotations) are game-defined.
pub struct ActionSample<'a>(&'a [f32]);
impl ActionSample<'_> {
    pub fn details(&self) -> &[f32] {
        &self.0[BODY..]
    }
    pub fn rotations(&self) -> [Quat; 22] {
        std::array::from_fn(|j| Quat::from_slice(&self.0[3 + 4 * j..7 + 4 * j]).normalize())
    }
}

/// Per-actor scratch and prop track. Slots follow the game recipe's training order.
#[derive(Clone)]
pub struct Actions {
    weights: Arc<[f32]>,
    slots: Arc<[Slot]>,
    output: Vec<f32>,
    grips: Vec<Grip>,
}

impl Actions {
    pub(super) fn load(bytes: &[u8], p: &Profile) -> Result<Self> {
        if p.slots.is_empty() || p.slots.len() > 3 || p.details > 4096 {
            return Err(MotionError::InvalidTake);
        }
        for s in &p.slots {
            if !(2..=65535).contains(&s.frames)
                || s.warp.is_some_and(|[a, b]| a >= b || b >= s.frames)
                || s.travel_end.is_some_and(|i| i >= s.frames)
                || s.exit.is_some_and(|i| i >= s.frames)
                || s.flight.iter().any(|&[a, b]| a >= b || b > s.frames)
            {
                return Err(MotionError::InvalidTake);
            }
        }
        let n = BODY + p.details;
        let weights = read_network(bytes, b"KZA1", 2 * n, 17, n)?;
        Ok(Self {
            weights: weights.into(),
            slots: p.slots.clone().into(),
            output: vec![0.; n],
            grips: Vec::new(),
        })
    }

    /// Suggested earliest handoff frame. The game decides whether to interrupt.
    pub fn exit(&self, slot: usize) -> Option<usize> {
        self.slots.get(slot)?.exit
    }
    pub fn grip(&self, frame: usize) -> Option<Grip> {
        self.grips.get(frame).copied()
    }
    pub fn details(&self) -> usize {
        self.output.len() - BODY
    }

    /// Phase is in [0,1]. Context is the trained speed, lateral and support signal.
    pub fn sample(
        &mut self,
        slot: usize,
        phase: f32,
        context: [f32; 3],
    ) -> Result<ActionSample<'_>> {
        if slot >= self.slots.len() || !phase.is_finite() || !context.iter().all(|v| v.is_finite())
        {
            return Err(MotionError::InvalidInput);
        }
        let phase = phase.clamp(0., 1.);
        let mut x = [0.; 17];
        x[slot] = 2.;
        x[3] = phase * 2. - 1.;
        for (i, pair) in x[4..14].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let angle = (i + 1) as f32 * std::f32::consts::PI * phase;
            (pair[0], pair[1]) = angle.sin_cos();
        }
        x[14..].copy_from_slice(&context);
        let (mean, rest) = self.weights.split_at(self.output.len());
        let (scale, weights) = rest.split_at(self.output.len());
        predict(weights, &x, &mut self.output);
        for (i, v) in self.output.iter_mut().enumerate() {
            *v = *v * scale[i] + mean[i];
        }
        if !self.output.iter().all(|v| v.is_finite())
            || self.output[3..91]
                .chunks_exact(4)
                .any(|q| Quat::from_slice(q).length_squared() < 1e-8)
        {
            return Err(MotionError::InvalidTake);
        }
        Ok(ActionSample(&self.output))
    }

    /// Generate once on action entry. The same take supplies alignment,
    /// support lookahead and the endpoint for gameplay root warping.
    pub fn plan(&mut self, slot: usize, context: [f32; 3]) -> Result<MotionTake> {
        let slots = self.slots.clone();
        let spec = slots.get(slot).ok_or(MotionError::InvalidInput)?;
        let count = spec.frames;
        let mut frames = Vec::with_capacity(count);
        let mut rotations = Vec::with_capacity(count * 22);
        self.grips.clear();
        let mut root = MotionRoot::default();
        for i in 0..count {
            let sample = self.sample(slot, i as f32 / (count - 1) as f32, context)?;
            rotations.extend(sample.rotations());
            let y = sample.0;
            if i > 0 && spec.travel_end.is_none_or(|end| i <= end) {
                root.pos.z += y[93].max(0.) * DT;
            }
            let flight = spec.flight.iter().any(|&[a, b]| (a..b).contains(&i));
            let contacts = (!flight).then(|| [y[91].clamp(0., 1.), y[92].clamp(0., 1.)]);
            frames.push(MotionFrame {
                root,
                hip: Vec3::from_slice(y),
                contacts,
            });
            let grip = Grip {
                weight: y[94].clamp(0., 1.),
                pitch: y[95],
                reach: y[96],
                height: y[97],
            };
            self.grips.push(grip);
        }
        let take = MotionTake::new(&frames, &rotations)?;
        if let Some([start, end]) = spec.warp {
            take.with_warp_window(MotionWarpWindow { start, end })
        } else {
            Ok(take)
        }
    }
}
