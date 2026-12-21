//! Discrete two-sample fit from sgl-tech ab71397, motion_compare/motion.rs.
use super::{
    Quat, Vec3, axis,
    database::transition::{Curve, Gap},
};

#[derive(Clone, Copy)]
pub(super) struct Body<'a> {
    pub hip: Vec3,
    pub rotations: &'a [[f32; 4]],
}
impl Body<'_> {
    fn rotation(self, i: usize) -> Quat {
        Quat::from_array(self.rotations[i])
    }
}

// Evaluate (a + b*t) exp(-rate*t) in ticks. Fit at 0 and 1, including
// the incoming motion, so the first displayed difference survives a cut.
#[derive(Default)]
struct Offset {
    a: Vec3,
    b: Vec3,
}
const RATE: f32 = 0.32;
impl Offset {
    fn fit(&mut self, a: Vec3, next: Vec3) {
        self.a = a;
        self.b = next * RATE.exp() - a;
    }
    fn at(&self, t: f32) -> Vec3 {
        (self.a + self.b * t) * (-RATE * t).exp()
    }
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
        }
    }

    pub fn advance(
        &mut self,
        row: Body<'_>,
        incoming_previous: Option<Body<'_>>,
        gap: Option<Gap<'_>>,
        first: bool,
    ) {
        if first {
            self.curve = None;
            self.hip = Channel::default();
            self.rotations.fill_with(Channel::default);
            self.age = 0.;
        }
        let h = &mut self.hip;
        if let Some(prev) = incoming_previous {
            self.age = 0.;
            self.curve = gap.and_then(|g| {
                g.predict([h.older, h.out], |i| {
                    let q = &self.rotations[i];
                    [q.older, q.out]
                })
            });
            h.offset
                .fit(h.out - prev.hip, h.out + (h.out - h.older) - row.hip);
            for (j, q) in self.rotations.iter_mut().enumerate() {
                let velocity = q.out * q.older.inverse();
                q.offset.fit(
                    axis(q.out * prev.rotation(j).inverse()),
                    axis(velocity * q.out * row.rotation(j).inverse()),
                );
            }
        }
        self.age += 1.;
        let hip = row.hip + h.offset.at(self.age);
        h.older = if first { hip } else { h.out };
        h.out = hip;
        for (j, q) in self.rotations.iter_mut().enumerate() {
            let rotation =
                (Quat::from_scaled_axis(q.offset.at(self.age)) * row.rotation(j)).normalize();
            q.older = if first { rotation } else { q.out };
            q.out = rotation;
        }
        if let Some(curve) = &self.curve {
            let pose = curve.at(self.age);
            h.out = pose[0];
            h.offset = Offset::default();
            for (&j, v) in curve.columns.iter().zip(&pose[1..]) {
                let q = &mut self.rotations[j];
                q.out = Quat::from_scaled_axis(*v);
                q.offset = Offset::default();
            }
            if self.age >= 11. {
                self.curve = None;
            }
        }
    }

    pub fn hip(&self) -> Vec3 {
        self.hip.out
    }
    pub fn rotations(&self) -> impl Iterator<Item = Quat> + '_ {
        self.rotations.iter().map(|q| q.out)
    }
}
