//! SGTN v1. The matching offline trainer is scripts/motion_compiler/train_transitions.py.
use super::{MotionDatabase, MotionError, Quat, Vec3, codec::Row};
use crate::content::animation::motion::{MotionFoot, axis};

const INPUT: usize = 100;
const WIDTH: usize = 96;
const OUTPUT: usize = 48;
const FLOATS: usize =
    2 * (INPUT + OUTPUT) + (INPUT + 1) * WIDTH + (WIDTH + 1) * WIDTH + (WIDTH + 1) * OUTPUT;
type Pose = [Vec3; 8]; // translation, pelvis rotation, two sets of thigh, shin and shoe

#[derive(Debug)]
pub(super) struct Network {
    columns: [usize; 7],
    data: Box<[f32]>,
}

impl MotionDatabase {
    /// Attach a trained SGTN v1 model to matching within this database.
    /// Use the same rig, rest axes and joint order as the training captures.
    pub fn with_transition_model(mut self, bytes: &[u8]) -> Result<Self, MotionError> {
        if bytes.len() != 18 + FLOATS * 4 || &bytes[..6] != b"SGTN\x01\x00" {
            return Err(MotionError::InvalidDatabase);
        }
        let mut columns = [0; 7];
        for (col, pair) in columns[1..].iter_mut().zip(bytes[6..18].chunks_exact(2)) {
            *col = u16::from_le_bytes([pair[0], pair[1]]) as usize;
        }
        let data: Box<[f32]> = bytes[18..]
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        if columns
            .iter()
            .enumerate()
            .any(|(i, &c)| c >= self.joints() || columns[..i].contains(&c))
            || data.iter().any(|x| !x.is_finite() || x.abs() > 1e4)
            || data[INPUT..2 * INPUT]
                .iter()
                .chain(&data[2 * INPUT + OUTPUT..2 * (INPUT + OUTPUT)])
                .any(|&x| x <= 0.)
        {
            return Err(MotionError::InvalidDatabase);
        }
        self.network = Some(super::Arc::new(Network { columns, data }));
        Ok(self)
    }

    pub(in super::super) fn check_model(
        &self,
        joints: &[usize],
        feet: [MotionFoot; 2],
    ) -> Result<(), MotionError> {
        if let Some(net) = &self.network {
            let legs = feet
                .into_iter()
                .flat_map(|f| [f.leg.root, f.leg.mid, f.leg.tip]);
            if legs.ne(net.columns[1..].iter().map(|&c| joints[c])) {
                return Err(MotionError::InvalidRig);
            }
        }
        Ok(())
    }
}

// Output-major weights followed by one bias per output.
fn dense<const N: usize>(params: &mut &[f32], x: &[f32]) -> [f32; N] {
    let (weights, rest) = params.split_at(N * x.len());
    let (bias, tail) = rest.split_at(N);
    *params = tail;
    std::array::from_fn(|j| {
        let row = &weights[j * x.len()..][..x.len()];
        bias[j] + row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>()
    })
}

pub(in super::super) struct Gap<'a> {
    pub(super) net: &'a Network,
    pub(super) contacts: [f32; 2],
    pub(super) penultimate: Row<'a>,
    pub(super) end: Row<'a>,
}

impl Gap<'_> {
    pub(in super::super) fn predict(
        &self,
        hip: [Vec3; 2],
        joint: impl Fn(usize) -> [Quat; 2],
    ) -> Option<Curve> {
        let columns = self.net.columns;
        let mut knots = [[Vec3::ZERO; 8]; 4];
        for j in 0..8 {
            let [a, b, c, d] = if j == 0 {
                [hip[0], hip[1], self.penultimate.hip(), self.end.hip()]
            } else {
                let i = columns[j - 1];
                let [a, b] = joint(i);
                let values = [a, b, self.penultimate.rotation(i), self.end.rotation(i)].map(axis);
                // The model uses a local rotation-vector chart. Fall back
                // before its branch cut rather than wrapping through zero.
                if values.iter().any(|v| v.length_squared() > 2.8 * 2.8) {
                    return None;
                }
                values
            };
            knots[0][j] = b;
            knots[1][j] = b + (b - a);
            knots[2][j] = c;
            knots[3][j] = d;
        }
        let [a, b, c, d] = knots;
        let mut x = [0.; INPUT];
        for j in 0..8 {
            for (k, v) in [a[j], b[j] - a[j], d[j], d[j] - c[j]]
                .into_iter()
                .enumerate()
            {
                x[k * 24 + j * 3..][..3].copy_from_slice(&v.to_array());
            }
        }
        x[96..98].copy_from_slice(&self.contacts);
        x[98..].copy_from_slice(&self.end.contacts());
        let p = &self.net.data;
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((*v - p[i]) / p[INPUT + i]).clamp(-4., 4.);
        }
        let mut layers = &p[2 * (INPUT + OUTPUT)..];
        let h = dense::<WIDTH>(&mut layers, &x).map(f32::tanh);
        let h = dense::<WIDTH>(&mut layers, &h).map(f32::tanh);
        let y = dense::<OUTPUT>(&mut layers, &h);
        let residual = std::array::from_fn(|k| {
            std::array::from_fn(|j| {
                let v = Vec3::from_array(std::array::from_fn(|axis| {
                    let i = 24 * k + 3 * j + axis;
                    p[2 * INPUT + i] + p[2 * INPUT + OUTPUT + i] * y[i].clamp(-4., 4.)
                }));
                v.clamp_length_max(if j == 0 { 0.05 } else { 0.35 })
            })
        });
        Some(Curve {
            columns,
            knots,
            residual,
        })
    }
}

pub(in super::super) struct Curve {
    pub(in super::super) columns: [usize; 7],
    knots: [Pose; 4],
    residual: [Pose; 2],
}
impl Curve {
    pub(in super::super) fn at(&self, t: f32) -> Pose {
        // Lagrange basis at 0, 1, 11 and 12. Both learned basis functions
        // vanish at those knots, preserving the discrete endpoint velocities.
        let [a, b, c, d] = &self.knots;
        let [u, v] = &self.residual;
        let w = t * (t - 1.) * (t - 11.) * (t - 12.) / 900.;
        std::array::from_fn(|j| {
            a[j] * (-(t - 1.) * (t - 11.) * (t - 12.) / 132.)
                + b[j] * (t * (t - 11.) * (t - 12.) / 110.)
                - c[j] * (t * (t - 1.) * (t - 12.) / 110.)
                + d[j] * (t * (t - 1.) * (t - 11.) / 132.)
                + (u[j] + v[j] * ((t - 6.) / 3.)) * w
        })
    }
}
