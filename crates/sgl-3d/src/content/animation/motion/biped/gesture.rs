//! Sample a whole gesture, optionally guided by three points in shoulder space.
//! The network never reads a clip or receives an action label.
// Adapted from sgl-tech 2373218 (MIT, Copyright (c) 2026 Steve Pryde).
use super::super::Vec3;
use super::{
    Result, ease,
    gait::{predict, read_network},
};
use std::{f32::consts::TAU, sync::Arc};
const KNOTS: usize = 17;
const LATENT: usize = 24;
const CHANNELS: usize = 15;
const PLAN: usize = KNOTS * CHANNELS;
// Deterministic samples keep a film reproducible across render frame rates.
pub struct Noise(u32);
impl Noise {
    pub fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(2654435769))
    }

    pub fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 9) as f32 + 0.5) / 8388608.
    }
}

#[derive(Clone, Copy)]
pub struct Gesture {
    pub weight: f32,
    pub hand: Vec3,
    pub ahead: Vec3,
    pub elbow: Vec3,
    pub chest: Vec3,
    pub wrist: Vec3,
    pub right_hand: Vec3,
}

#[derive(Clone)]
pub struct Planner {
    weights: Arc<[f32]>,
    request: Option<(Option<[Vec3; 3]>, u32)>,
    knots: [[f32; CHANNELS]; KNOTS],
}

impl Planner {
    pub(super) fn load(bytes: &[u8]) -> Result<Self> {
        Ok(Self {
            weights: read_network(bytes, b"KZG1", PLAN * (1 + LATENT), LATENT + 10, LATENT)?.into(),
            request: None,
            knots: [[0.; CHANNELS]; KNOTS],
        })
    }

    fn generate(&mut self, goals: Option<[Vec3; 3]>, mut noise: Noise) {
        let conditions = goals
            .unwrap_or([Vec3::ZERO; 3])
            .map(|p| (p * 5.).to_array());
        draw::<LATENT, { LATENT + 10 }>(
            &self.weights,
            &mut noise,
            conditions.as_flattened(),
            self.knots.as_flattened_mut(),
        );
        let Some(goals) = goals else { return };
        // Spread the remaining wrist error across neighbouring knots.
        // Preserve the sampled motion between goals and through recovery.
        let errors =
            std::array::from_fn::<_, 3, _>(|i| goals[i] - Vec3::from_slice(&self.knots[3 + 5 * i]));
        for (i, knot) in self.knots.iter_mut().enumerate() {
            let mut hand = Vec3::from_slice(knot);
            for (j, error) in errors.iter().enumerate() {
                hand += error * ease(5., 0., (i as f32 - (3 + 5 * j) as f32).abs());
            }
            knot[..3].copy_from_slice(&hand.to_array());
        }
    }

    pub fn sample(&mut self, goals: Option<[Vec3; 3]>, seed: u32, phase: f32) -> Gesture {
        if self.request != Some((goals, seed)) {
            let noise = Noise::new(seed);
            self.generate(goals, noise);
            self.request = Some((goals, seed));
        }
        let t = phase.clamp(0., 1.) * (KNOTS - 1) as f32;
        Gesture::at(
            &self.knots,
            t,
            ease(0., 0.19, phase) * ease(1., 0.81, phase),
        )
    }
}

impl Gesture {
    fn at<const N: usize>(knots: &[[f32; N]], t: f32, weight: f32) -> Self {
        Gesture {
            weight,
            hand: curve(knots, t, 0),
            ahead: curve(knots, t + 1., 0),
            elbow: curve(knots, t, 3),
            chest: curve(knots, t, 6),
            wrist: curve(knots, t, 9),
            right_hand: curve(knots, t, 12),
        }
    }
}

// Both generators regress the endpoint of a flow in the whitened
// coordinates of an entire movement. Integrate once per request.
pub(super) fn draw<const Z: usize, const X: usize>(
    weights: &[f32],
    noise: &mut Noise,
    conditions: &[f32],
    output: &mut [f32],
) {
    let (mean, rest) = weights.split_at(output.len());
    let (basis, net) = rest.split_at(output.len() * Z);
    let mut x = [0.; X];
    for pair in x[..Z].as_chunks_mut::<2>().0 {
        let length = (-2. * noise.uniform().ln()).sqrt();
        let (s, c) = (TAU * noise.uniform()).sin_cos();
        *pair = [length * c, length * s];
    }
    x[Z + 1..].copy_from_slice(conditions);
    let mut end = [0.; Z];
    for step in 0..8 {
        x[Z] = step as f32 * 0.25 - 1.;
        predict(net, &x, &mut end);
        for (z, dest) in x[..Z].iter_mut().zip(end) {
            *z += (dest - *z) / (8 - step) as f32;
        }
    }
    output.copy_from_slice(mean);
    for (&z, axis) in x[..Z].iter().zip(basis.chunks_exact(output.len())) {
        for (v, w) in output.iter_mut().zip(axis) {
            *v += z * w;
        }
    }
}

// A uniform cubic B-spline keeps velocity and acceleration continuous.
pub(super) fn curve<const N: usize>(knots: &[[f32; N]], t: f32, start: usize) -> Vec3 {
    let i = t.floor() as usize;
    let u = t.fract();
    let weights = [
        (1. - u).powi(3),
        4. - 6. * u * u + 3. * u.powi(3),
        1. + 3. * u + 3. * u * u - 3. * u.powi(3),
        u.powi(3),
    ];
    let mut v = Vec3::ZERO;
    for (k, w) in weights.iter().enumerate() {
        let index = (i + k).saturating_sub(1).min(knots.len() - 1);
        v += Vec3::from_slice(&knots[index][start..]) * (*w / 6.);
    }
    v
}
