//! Discrete two-sample fit from sgl-tech ab71397, motion_compare/motion.rs.
use super::{
    MotionError, MotionFoot, MotionTransitionModel, Quat, Sample, Vec3, axis,
    transition::{Curve, Gap, near},
};

#[derive(Clone, Copy)]
pub(super) struct Body<'a> {
    pub hip: Vec3,
    pub rotations: &'a [[f32; 4]],
}
impl Body<'_> {
    pub(super) fn rotation(self, i: usize) -> Quat {
        Quat::from_array(self.rotations[i])
    }
}

// Evaluate (a + b*t) exp(-rate*t) in ticks. Fit at 0 and 1, including
// the incoming motion, so the first displayed difference survives a cut.
#[derive(Default)]
struct Offset {
    a: Vec3,
    b: Vec3,
    mix: f32,
}
const RATE: f32 = 0.32;
impl Offset {
    fn fit(&mut self, a: Vec3, next: Vec3, mode: Mode, radius: f32) {
        *self = match mode {
            Mode::Inertial => Self {
                a,
                b: next * RATE.exp() - a,
                mix: 0.,
            },
            Mode::Match => Self::default(),
            Mode::Action => {
                // Trust a captured arc most when this channel already lines
                // up in position and speed. A punch can extend and retract
                // between two almost identical boundary poses.
                let distance = a.length_squared() + (next - a).length_squared() * 9.;
                Self {
                    a,
                    b: next,
                    mix: 1. / (1. + distance / (radius * radius)),
                }
            }
        };
    }

    // The offset from the captured path goes to zero at n-1 and n.
    fn authored(&self, t: f32, n: f32) -> Vec3 {
        let common = (t - n + 1.) * (t - n) / (n - 1.);
        (self.b * (t / (n - 2.)) - self.a * ((t - 1.) / n)) * common
    }

    fn rotation(&self, t: f32, n: f32, incoming: Quat) -> Quat {
        Quat::from_scaled_axis(self.authored(t, n)) * incoming
    }

    fn at(&self, t: f32) -> Vec3 {
        (self.a + self.b * t) * (-RATE * t).exp()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Inertial,
    Match,
    Action,
}

#[derive(Default)]
struct Channel<T> {
    older: T,
    out: T,
    offset: Offset,
}

/// Keep the last two outputs *before* IK. The search observes the separate
/// displayed pose, so planting a foot never accumulates into the blend.
pub(super) struct Blend {
    hip: Channel<Vec3>,
    rotations: Vec<Channel<Quat>>,
    age: f32,
    curve: Option<Curve>,
    mode: Mode,
    contacts: [f32; 2],
}

impl Blend {
    pub fn new(joints: usize) -> Self {
        let mut rotations = Vec::new();
        rotations.resize_with(joints, Channel::default);
        Self {
            hip: Channel::default(),
            rotations,
            age: 0.,
            curve: None,
            mode: Mode::Inertial,
            contacts: [0.; 2],
        }
    }

    pub fn bind(
        &mut self,
        model: &MotionTransitionModel,
        joints: &[usize],
        feet: [MotionFoot; 2],
    ) -> Result<(), MotionError> {
        self.curve = Some(Curve::new(model, joints, feet)?);
        Ok(())
    }

    pub fn advance(&mut self, sample: &Sample<'_>, first: bool) {
        let row = sample.body;
        if first {
            self.mode = Mode::Inertial;
            self.hip = Channel::default();
            self.rotations.fill_with(Channel::default);
            self.age = 0.;
        }
        let h = &mut self.hip;
        if let Some(prev) = sample.alignment {
            self.age = 0.;
            self.mode = Mode::Inertial;
            if let (Some(curve), Some(gap)) = (&mut self.curve, &sample.gap) {
                curve.fit(gap, self.contacts, [h.older, h.out], |i| {
                    let q = &self.rotations[i];
                    [q.older, q.out]
                });
                self.mode = match gap {
                    Gap::Action { .. } => Mode::Action,
                    Gap::Database(_) => Mode::Match,
                };
            }
            h.offset.fit(
                h.out - prev.hip,
                h.out + (h.out - h.older) - row.hip,
                self.mode,
                0.06,
            );
            for (j, q) in self.rotations.iter_mut().enumerate() {
                let velocity = q.out * q.older.inverse();
                let a = axis(q.out * prev.rotation(j).inverse());
                let b = axis(velocity * q.out * row.rotation(j).inverse());
                q.offset.fit(a, near(b, a), self.mode, 0.55);
                if let (Some(curve), Some(Gap::Action { take, start, ticks })) =
                    (&self.curve, &sample.gap)
                {
                    // A fast spin can take opposite routes to the same
                    // endpoint. Never switch slerp branches mid-transition.
                    // If the routes diverge by a quarter turn, choose one
                    // for the entire joint. Prefer the captured arc for a
                    // nearby alignment, the prediction for a distant one.
                    for t in 2..ticks - 1 {
                        let target = q.offset.rotation(
                            t as f32,
                            curve.ticks(),
                            take.body(start + t).rotation(j),
                        );
                        if target.dot(curve.rotation(j, t as f32)).abs()
                            < std::f32::consts::FRAC_1_SQRT_2
                        {
                            q.offset.mix =
                                f32::from(a.length_squared() < std::f32::consts::FRAC_PI_2.powi(2));
                            break;
                        }
                    }
                }
            }
        }
        self.contacts = sample.contacts.unwrap_or_default();
        self.age += 1.;
        let t = self.age;
        let curve = self
            .curve
            .as_ref()
            .filter(|c| self.mode != Mode::Inertial && t < c.ticks() - 1.);
        if self.mode != Mode::Inertial && curve.is_none() {
            self.mode = Mode::Inertial;
            h.offset = Offset::default();
            for q in &mut self.rotations {
                q.offset = Offset::default();
            }
        }
        let hip = if let Some(c) = curve {
            let predicted = c.hip(t);
            if self.mode == Mode::Action {
                predicted.lerp(row.hip + h.offset.authored(t, c.ticks()), h.offset.mix)
            } else {
                predicted
            }
        } else {
            row.hip + h.offset.at(t)
        };
        h.older = if first { hip } else { h.out };
        h.out = hip;
        for (j, q) in self.rotations.iter_mut().enumerate() {
            let rotation = if let Some(c) = curve {
                let predicted = c.rotation(j, t);
                if self.mode == Mode::Action {
                    let target = q.offset.rotation(t, c.ticks(), row.rotation(j));
                    predicted.slerp(target, q.offset.mix)
                } else {
                    predicted
                }
            } else {
                Quat::from_scaled_axis(q.offset.at(t)) * row.rotation(j)
            }
            .normalize();
            q.older = if first { rotation } else { q.out };
            q.out = rotation;
        }
    }

    pub fn hip(&self) -> Vec3 {
        self.hip.out
    }
    pub fn rotations(&self) -> impl Iterator<Item = Quat> + '_ {
        self.rotations.iter().map(|q| q.out)
    }
}
