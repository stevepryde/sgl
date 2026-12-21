//! SGTN v2. See scripts/motion_compiler/train_transitions.py.
use super::{MotionError, MotionFoot, MotionTake, Quat, Vec3, axis, database::codec::Row};
use std::sync::Arc;

pub(super) const HORIZON_TICKS: usize = 12;
const CONTEXT: usize = 16;
const WIDTH: usize = 32;
const LOCAL: usize = 9;
const HEAD: usize = (LOCAL + CONTEXT + 1) * WIDTH + (WIDTH + 1) * (WIDTH + 4);

/// Shared in-between weights trained on the actor's mapped body and rest axes.
#[derive(Clone, Debug)]
pub struct MotionTransitionModel {
    joints: usize,
    legs: [usize; 6],
    data: Arc<[f32]>,
}

impl MotionTransitionModel {
    /// Decode a little-endian SGTN v2 model. Bind once per actor.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MotionError> {
        if bytes.len() < 20 || &bytes[..6] != b"SGTN\x02\x00" {
            return Err(MotionError::InvalidDatabase);
        }
        let word = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]) as usize;
        let joints = word(6);
        let legs = std::array::from_fn(|i| word(8 + 2 * i));
        let input = 17 + 15 * joints;
        let floats = 2 * input + (input + 1) * CONTEXT + HEAD;
        if bytes.len() != 20 + 4 * floats
            || legs
                .iter()
                .enumerate()
                .any(|(i, &j)| j == 0 || j >= joints || legs[..i].contains(&j))
        {
            return Err(MotionError::InvalidDatabase);
        }
        let data: Arc<[f32]> = bytes[20..]
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        if data.iter().any(|x| !x.is_finite() || x.abs() > 1e4)
            || data[input..2 * input].iter().any(|&x| x <= 0.)
        {
            return Err(MotionError::InvalidDatabase);
        }
        Ok(Self { joints, legs, data })
    }
}

/// Borrow the destination in its original representation, within one take.
pub(super) enum Gap<'a> {
    Database([Row<'a>; 2]),
    Action {
        take: &'a MotionTake,
        start: usize,
        ticks: usize,
    },
}

fn dense<const N: usize>(params: &mut &[f32], x: &[f32]) -> [f32; N] {
    let (weights, rest) = params.split_at(N * x.len());
    let (bias, tail) = rest.split_at(N);
    *params = tail;
    std::array::from_fn(|j| {
        let row = &weights[j * x.len()..][..x.len()];
        bias[j] + row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>()
    })
}

// Choose adjacent representations for the two samples at the far end.
// In particular, a wrist passing 180 degrees must not spin back through zero.
pub(super) fn near(v: Vec3, reference: Vec3) -> Vec3 {
    if v.dot(reference) < 0. && (v - reference).length_squared() > super::PI.powi(2) {
        v - super::TAU * v.normalize_or_zero()
    } else {
        v
    }
}

#[derive(Default, Clone, Copy)]
struct Channel {
    velocity: Vec3,
    end: Vec3,
    exit: Vec3,
    residual: [Vec3; 2],
}

impl Channel {
    fn infer(
        &mut self,
        n: f32,
        kind: f32,
        context: [f32; CONTEXT],
        mut params: &[f32],
        limit: f32,
    ) {
        // Project onto the boundary velocity deviations. This shares the
        // learned timing across joints regardless of their local axes.
        let a = n * self.velocity - self.end;
        let b = n * self.exit - self.end;
        let scale = (a.length_squared() + b.length_squared()).sqrt().max(0.001);
        let [u, v, d] = [a, b, self.end].map(|x| x / scale);
        let mut x = [0.; LOCAL + CONTEXT];
        x[..LOCAL].copy_from_slice(
            &[
                u.dot(u),
                u.dot(v),
                v.dot(v),
                d.dot(u),
                d.dot(v),
                d.length(),
                scale.ln() * 0.25,
                kind,
                n / 12.,
            ]
            .map(|f| f.clamp(-4., 4.)),
        );
        x[LOCAL..].copy_from_slice(&context);
        let h = dense::<WIDTH>(&mut params, &x).map(f32::tanh);
        let h = dense::<WIDTH>(&mut params, &h).map(f32::tanh);
        let weights = dense::<4>(&mut params, &h);
        self.residual = std::array::from_fn(|k| {
            ((a * weights[k * 2] + b * weights[k * 2 + 1]) * 0.1).clamp_length_max(limit)
        });
    }

    fn at(self, t: f32, n: f32) -> Vec3 {
        // Lagrange at 0,1,n-1,n in the outgoing chart. Both learned
        // functions vanish at all four knots.
        let (a, b) = (t - n + 1., t - n);
        let denom = (n - 1.) * (n - 2.);
        let w = t * (t - 1.) * a * b / (n * (n - 2.) * 0.25).powi(2);
        self.velocity * (t * a * b / denom) - (self.end - self.exit) * (t * (t - 1.) * b / denom)
            + self.end * (t * (t - 1.) * a / (n * (n - 1.)))
            + (self.residual[0] + self.residual[1] * (4. * t / n - 2.)) * w
    }
}

/// Actor-local scratch, reused even when a second cut interrupts the first.
pub(super) struct Curve {
    model: MotionTransitionModel,
    input: Vec<f32>,
    channels: Vec<Channel>,
    hip: Vec3,
    anchors: Vec<Quat>,
    ticks: f32,
}

impl Curve {
    pub fn new(
        model: &MotionTransitionModel,
        joints: &[usize],
        feet: [MotionFoot; 2],
    ) -> Result<Self, MotionError> {
        let legs = feet
            .into_iter()
            .flat_map(|f| [f.leg.root, f.leg.mid, f.leg.tip]);
        if joints.len() != model.joints || legs.ne(model.legs.map(|i| joints[i])) {
            return Err(MotionError::InvalidRig);
        }
        Ok(Self {
            model: model.clone(),
            input: vec![0.; 17 + 15 * joints.len()],
            channels: vec![Channel::default(); joints.len() + 1],
            hip: Vec3::ZERO,
            anchors: vec![Quat::IDENTITY; joints.len()],
            ticks: 0.,
        })
    }

    pub fn fit(
        &mut self,
        gap: &Gap<'_>,
        contacts: [f32; 2],
        hip: [Vec3; 2],
        joint: impl Fn(usize) -> [Quat; 2],
    ) {
        let (n, after, [c, d]) = match gap {
            Gap::Database(rows) => (HORIZON_TICKS, rows[1].contacts(), rows.map(|r| r.hip())),
            Gap::Action { take, start, ticks } => {
                let end = start + ticks;
                let frames = &take.frames;
                (
                    *ticks,
                    frames[end].contacts.unwrap_or_default(),
                    [frames[end - 1].hip, frames[end].hip],
                )
            }
        };
        self.ticks = n as f32;
        self.hip = hip[1];
        let x = &mut self.input;
        x[..3].copy_from_slice(&hip[1].to_array());
        let h = &mut self.channels[0];
        h.velocity = hip[1] - hip[0];
        h.end = d - hip[1];
        h.exit = d - c;
        for (i, anchor) in self.anchors.iter_mut().enumerate() {
            let [older, out] = joint(i);
            *anchor = out;
            let [prev, last] = match gap {
                Gap::Database(rows) => rows.map(|r| r.rotation(i)),
                Gap::Action { take, start, ticks } => {
                    [start + ticks - 1, start + ticks].map(|t| take.body(t).rotation(i))
                }
            };
            let q = &mut self.channels[i + 1];
            q.velocity = axis(out * older.inverse());
            q.end = axis(last * out.inverse());
            q.exit = q.end - near(axis(prev * out.inverse()), q.end);
            let start = 3 + 6 * i;
            x[start..start + 3].copy_from_slice(&(out * Vec3::X).to_array());
            x[start + 3..start + 6].copy_from_slice(&(out * Vec3::Y).to_array());
        }
        let mut start = 3 + 6 * self.anchors.len();
        let width = 3 * self.channels.len();
        for (j, ch) in self.channels.iter().enumerate() {
            for (k, v) in [ch.velocity, ch.end, ch.exit].into_iter().enumerate() {
                let pos = start + width * k + 3 * j;
                x[pos..pos + 3].copy_from_slice(&v.to_array());
            }
        }
        start += 3 * width;
        x[start..].copy_from_slice(&[contacts[0], contacts[1], after[0], after[1], self.ticks]);
        let (mean, rest) = self.model.data.split_at(x.len());
        let (std, mut params) = rest.split_at(x.len());
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((*v - mean[i]) / std[i]).clamp(-4., 4.);
        }
        let context = dense::<CONTEXT>(&mut params, x).map(f32::tanh);
        self.channels[0].infer(self.ticks, 1., context, params, 0.05);
        for (i, ch) in self.channels[1..].iter_mut().enumerate() {
            let kind = if self.model.legs.contains(&i) {
                -1.
            } else {
                0.
            };
            ch.infer(self.ticks, kind, context, params, 0.35);
        }
    }

    pub fn hip(&self, t: f32) -> Vec3 {
        self.hip + self.channels[0].at(t, self.ticks)
    }
    pub fn rotation(&self, i: usize, t: f32) -> Quat {
        Quat::from_scaled_axis(self.channels[i + 1].at(t, self.ticks)) * self.anchors[i]
    }
    pub fn ticks(&self) -> f32 {
        self.ticks
    }
}
