//! Phase and history conditioned gait. Adapted from sgl-tech 2373218
//! (MIT, Copyright (c) 2026 Steve Pryde). See ../LICENSE-sgl-tech.txt.
use super::super::{
    CharacterHooks, DT, MotionError, MotionFrame, MotionRoot, MotionSource, MotionStep, MotionTake,
    MotionTrajectory, Playback, Pose, Quat, Sample, TAU, Vec3,
};
use super::{Result, ease};
use std::sync::Arc;

fn angle_delta(angle: f32) -> f32 {
    angle.sin().atan2(angle.cos())
}

const WIDTH: usize = 128;
const JOINTS: usize = 22;
// Hip translation, rotation vectors relative to the neutral pose, support.
const N: usize = 3 + JOINTS * 3 + 2;
type Signal = [f32; N];

pub(super) struct Network {
    neutral: [Quat; JOINTS],
    mean: Signal,
    scale: Signal,
    weights: Vec<f32>,
}

fn dense(input: &[f32], output: &mut [f32], weights: &mut &[f32]) {
    let (matrix, rest) = weights.split_at(input.len() * output.len());
    let (bias, next) = rest.split_at(output.len());
    *weights = next;
    output.copy_from_slice(bias);
    for (&x, row) in input.iter().zip(matrix.chunks_exact(output.len())) {
        for (a, w) in output.iter_mut().zip(row) {
            *a += x * w;
        }
    }
}

pub(super) fn read_network(
    bytes: &[u8],
    header: &[u8; 4],
    prefix: usize,
    inputs: usize,
    outputs: usize,
) -> Result<Vec<f32>> {
    let expected = prefix + (inputs + 1) * WIDTH + (WIDTH + 1) * (WIDTH + outputs);
    if !bytes.starts_with(header) || bytes.len() != 4 + expected * 4 {
        return Err(MotionError::InvalidTake);
    }
    let values: Vec<_> = bytes[4..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    if !values.iter().all(|v| v.is_finite()) {
        return Err(MotionError::InvalidTake);
    }
    Ok(values)
}

pub(super) fn predict(mut weights: &[f32], input: &[f32], output: &mut [f32]) {
    let mut a = [0.; WIDTH];
    let mut b = [0.; WIDTH];
    dense(input, &mut a, &mut weights);
    dense(&a.map(f32::tanh), &mut b, &mut weights);
    dense(&b.map(f32::tanh), output, &mut weights);
}

impl Network {
    pub(super) fn load(bytes: &[u8], inputs: usize, outputs: usize) -> Result<Self> {
        let raw = read_network(bytes, b"KZ01", 4 * JOINTS + 2 * N, inputs, outputs)?;
        let mut data = raw.into_iter();
        let neutral = std::array::from_fn(|_| {
            Quat::from_array(std::array::from_fn(|_| data.next().unwrap()))
        });
        let mean: Signal = std::array::from_fn(|_| data.next().unwrap());
        let scale: Signal = std::array::from_fn(|_| data.next().unwrap());
        let weights: Vec<_> = data.collect();
        if !neutral.iter().all(|q| q.is_normalized())
            || !scale.iter().all(|&v| v.is_finite() && v > 0.)
        {
            return Err(MotionError::InvalidTake);
        }
        Ok(Self {
            neutral,
            mean,
            scale,
            weights,
        })
    }

    fn predict(&self, input: &[f32], output: &mut [f32]) {
        predict(&self.weights, input, output);
    }

    fn rotation(&self, signal: &Signal, joint: usize) -> Quat {
        let start = 3 + joint * 3;
        let axis = Vec3::from_array(std::array::from_fn(|i| {
            let k = start + i;
            signal[k] * self.scale[k] + self.mean[k]
        }));
        (Quat::from_scaled_axis(axis) * self.neutral[joint]).normalize()
    }
}

pub struct Refiner {
    net: Arc<Network>,
    history: Option<Signal>,
    previous: Option<[Quat; 13]>,
}

impl Refiner {
    pub(super) fn new(net: Arc<Network>) -> Self {
        Self {
            net,
            history: None,
            previous: None,
        }
    }

    pub fn reset(&mut self) {
        self.history = None;
        self.previous = None;
    }

    pub fn apply(&mut self, pose: &mut Pose, step: &MotionStep, joints: &[usize; JOINTS]) {
        let mut x = [0.; N];
        x[..3].copy_from_slice(&step.hip.to_array());
        for (j, &id) in joints.iter().enumerate() {
            let delta = pose.nodes[id].rotation * self.net.neutral[j].inverse();
            let axis = (if delta.w < 0. { -delta } else { delta }).to_scaled_axis();
            x[3 + j * 3..6 + j * 3].copy_from_slice(&axis.to_array());
        }
        x[N - 2..].copy_from_slice(&step.contacts.unwrap_or_default());
        for (k, v) in x.iter_mut().enumerate() {
            *v = ((*v - self.net.mean[k]) / self.net.scale[k]).clamp(-4., 4.);
        }
        let past = self.history.get_or_insert(x);
        let mut input = [0.; 2 * N];
        input[..N].copy_from_slice(&x);
        input[N..].copy_from_slice(past);
        for (p, v) in past.iter_mut().zip(x) {
            *p += (v - *p) * 0.12;
        }
        self.net.predict(&input, &mut x[6..45]);
        let rotations = self
            .previous
            .get_or_insert_with(|| std::array::from_fn(|i| pose.nodes[joints[i + 1]].rotation));
        for (i, q) in rotations.iter_mut().enumerate() {
            let target = self.net.rotation(&x, i + 1);
            let rate = if i < 5 { 0.45 } else { 0.17 };
            *q = q.slerp(target, rate).normalize();
            pose.nodes[joints[i + 1]].rotation = *q;
        }
    }
}

// Keep 100 ms of generated history. Predictions use the pose six ticks
// earlier, as in closed-loop training. No database pose enters the loop.
const DELAY: usize = 6;
const PLAN: usize = 6;
#[derive(Clone, Copy)]
struct Gait {
    past: [Signal; DELAY],
    phase: f32,
    velocity: Vec3,
    turn: f32,
    effort: f32,
}

impl Default for Gait {
    fn default() -> Self {
        Self {
            past: [[0.; N]; DELAY],
            phase: 0.25,
            velocity: Vec3::ZERO,
            turn: 0.,
            effort: 0.,
        }
    }
}

impl Gait {
    fn advance(&mut self, net: &Network, velocity: Vec3, heading: f32, turn: f32, climb: f32) {
        self.velocity = self.velocity.lerp(velocity, 0.23);
        self.turn += (turn - self.turn) * 0.18;
        // Filter in world space and express each sample in its own heading,
        // as in the capture-derived controls. The axes turn during a plan.
        let local = Quat::from_rotation_y(-heading) * self.velocity;
        let speed = local.length();
        let side = local.x.abs() / speed.max(0.1);
        let back = (-local.z / speed.max(0.1)).max(0.);
        let pace = speed * (1. + 0.18 * side + 0.4 * back);
        self.effort += (ease(0.78, 1.30, pace) - self.effort) * 0.09;
        let active = ease(0.01, 0.27, speed + 0.24 * self.turn.abs());
        // Change support before a planted leg is asked to rotate under
        // the opposite hip. Keep a stepping cadence even at zero travel.
        let pivot_hz = 1.55 * ease(1., 3., self.turn.abs());
        let hz = (0.62
            + 0.24 * pace
            + 0.22 * climb
            + 0.40 * self.effort
            + 0.12 * self.turn.abs()
            + 0.1 * side
            + 0.12 * back)
            .max(pivot_hz)
            .min(1.55)
            * active;
        self.phase = (self.phase + TAU * hz * DT).rem_euclid(TAU);
        let (s, c) = self.phase.sin_cos();
        let mut input = [0.; 10 + N];
        input[..10].copy_from_slice(&[
            local.x,
            local.z,
            self.turn / 3.,
            self.effort,
            active,
            hz,
            active * s,
            active * c,
            active * 2. * s * c,
            active * (c * c - s * s),
        ]);
        input[10..].copy_from_slice(&self.past[0]);
        self.past.rotate_left(1);
        net.predict(&input, &mut self.past[DELAY - 1]);
        // Adjacent phases share momentum even during sharp input changes.
        for k in 0..N - 2 {
            self.past[DELAY - 1][k] += 0.3 * (self.past[DELAY - 2][k] - self.past[DELAY - 1][k]);
        }
    }
}

pub(crate) struct Generator {
    playback: Playback,
    net: Arc<Network>,
    gait: Option<Gait>,
    relaxed: Gait,
    support: Option<[f32; 2]>,
    remaining: usize,
    yaw_rate: f32,
    speed: Vec3,
    stride: f32,
    climbing: f32,
}

impl Generator {
    pub(super) fn new(net: Arc<Network>) -> Result<Self> {
        let frame = MotionFrame {
            root: MotionRoot::default(),
            hip: Vec3::ZERO,
            contacts: None,
        };
        let action = MotionTake::new(&[frame; PLAN + 4], &[Quat::IDENTITY; (PLAN + 4) * JOINTS])?;
        let mut relaxed = Gait::default();
        for _ in 0..90 {
            relaxed.advance(&net, Vec3::ZERO, 0., 0., 0.);
        }
        Ok(Self {
            net,
            playback: Playback {
                action,
                start: 0,
                current: None,
            },
            relaxed,
            gait: None,
            support: None,
            remaining: 0,
            yaw_rate: 0.,
            speed: Vec3::ZERO,
            stride: 1.,
            climbing: 0.,
        })
    }

    // Use the same settled pose and recurrent history on both sides of
    // the handoff. A zero-filled history produces a second, spurious rise.
    pub fn relaxed_pose(&self) -> (Vec3, [Quat; JOINTS]) {
        let y = &self.relaxed.past[DELAY - 1];
        let hip = Vec3::from_array(std::array::from_fn(|i| {
            y[i] * self.net.scale[i] + self.net.mean[i]
        }));
        (hip, std::array::from_fn(|i| self.net.rotation(y, i)))
    }
    pub fn resolved(&mut self, velocity: Vec3, turn: f32) {
        self.speed = velocity;
        self.yaw_rate = turn;
        if let Some(gait) = &mut self.gait {
            gait.velocity = velocity;
            gait.turn = turn;
        }
    }

    pub fn recover(&mut self, velocity: Vec3) {
        self.yaw_rate = 0.;
        self.speed = velocity;
        self.gait = Some(Gait {
            velocity,
            ..self.relaxed
        });
    }
    pub fn resume(&mut self, support: Option<[f32; 2]>) {
        self.gait = None;
        self.support = support;
        self.remaining = 0;
        self.yaw_rate = 0.;
        self.stride = 1.;
        self.climbing = 0.;
        self.speed = Vec3::ZERO;
    }

    // Always steer this tick, including between plans. Only body motion
    // is predicted ahead. SGL resolves the generated contacts on terrain.
    pub fn steer(
        &mut self,
        root: MotionRoot,
        path: MotionTrajectory,
        ground: &mut impl CharacterHooks,
    ) -> MotionRoot {
        let turn = angle_delta(path.future[0].yaw - root.yaw);
        self.yaw_rate += ((turn * 8.).clamp(-4., 4.) - self.yaw_rate) * 0.24;
        let desired = (path.next.pos - root.pos) / DT;
        let incline = (ground.path_height(root.pos + desired.normalize_or_zero() * 0.55)
            - root.pos.y)
            .max(0.);
        // Shorten the step when climbing or still recovering from a pivot.
        self.climbing += (ease(0.13, 0.32, incline) - self.climbing) * 0.22;
        let climb = 1. - 0.48 * self.climbing;
        let pivot = 1. - 0.28 * ease(1.0, 2.8, self.yaw_rate.abs());
        self.stride += (climb * pivot - self.stride) * 0.22;
        self.speed = self.speed.lerp(desired * self.stride, 0.25);
        MotionRoot {
            pos: root.pos + self.speed * DT,
            yaw: root.yaw + self.yaw_rate * DT,
        }
    }

    // Supply SGL with short overlapping predictions. Three extra ticks
    // provide its anticipatory foot solver with the next landing.
    pub fn advance(
        &mut self,
        root: MotionRoot,
        path: MotionTrajectory,
        first: bool,
    ) -> Result<Sample<'_>> {
        if self.remaining > 0 {
            self.remaining -= 1;
        } else {
            self.plan(root, path, first)?;
            self.playback.current = None;
        }
        let mut sample = self.playback.advance(first);
        sample.source = MotionSource::Generated;
        Ok(sample)
    }

    fn plan(&mut self, root: MotionRoot, path: MotionTrajectory, first: bool) -> Result<()> {
        let buffer = &mut self.playback.action;
        let frames = Arc::get_mut(&mut buffer.frames).unwrap();
        let rotations = Arc::get_mut(&mut buffer.rotations).unwrap();
        let inv = root.rotation().inverse();
        let velocity = (path.next.pos - root.pos) / DT;
        let forecast = (path.future[0].pos - root.pos) / 0.2;
        let turn = (angle_delta(path.future[0].yaw - root.yaw) / 0.2).clamp(-3., 3.);
        let start = self.gait.is_none();
        let mut state = self.gait.unwrap_or_default();
        // SGL blends rotations on entry, but contacts apply immediately.
        // Start in late stance on the supporting leg of the outgoing take.
        let support = self.support.take();
        if let Some([left, right]) = support
            && (left - right).abs() > 0.5
        {
            state.phase = TAU * if right > left { 0.625 } else { 0.125 };
        }
        if start && !first {
            // The incoming plan predicts the requested stride. Root steering
            // separately carries actual momentum through the handoff.
            state.velocity = velocity * self.stride;
            state.effort = ease(0.78, 1.3, state.velocity.length());
        }
        let mut travel = MotionRoot::default();
        for (t, frame) in frames.iter_mut().enumerate() {
            if t > 0 || start {
                let v = velocity.lerp(forecast, t as f32 / 12.) * self.stride;
                if t > 0 {
                    travel.pos += inv * v * DT;
                    travel.yaw += turn * DT;
                }
                state.advance(&self.net, v, root.yaw + travel.yaw, turn, self.climbing);
            }
            let y = &state.past[DELAY - 1];
            let value = |i: usize| y[i] * self.net.scale[i] + self.net.mean[i];
            let contacts = std::array::from_fn(|i| {
                let predicted = value(N - 2 + i).clamp(0., 1.);
                // A planted foot must eventually unload to begin the swing.
                let swing = state.phase.cos() * if i == 0 { -1. } else { 1. };
                let moving = ease(0.02, 0.28, state.velocity.length() + state.turn.abs() * 0.2);
                let contact = predicted * (1. - moving * ease(0.32, 0.92, swing));
                support.map_or(contact, |prior| {
                    prior[i] + (contact - prior[i]) * ease(0., DELAY as f32, t as f32)
                })
            });
            *frame = MotionFrame {
                root: travel,
                hip: Vec3::new(value(0), value(1), value(2)),
                contacts: Some(contacts),
            };
            for j in 0..JOINTS {
                let q = self.net.rotation(y, j);
                if !q.is_normalized() || !frame.hip.is_finite() {
                    return Err(MotionError::InvalidTake);
                }
                rotations[t * JOINTS + j] = q.to_array();
            }
            if t == PLAN {
                self.gait = Some(state);
            }
        }
        // With history SGL uses frame zero as alignment and starts on
        // frame one. Only the very first tick displays frame zero.
        self.remaining = PLAN - 1 + usize::from(first);
        Ok(())
    }
}
