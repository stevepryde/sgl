//! Critically damped pose offsets following Daniel Holden's inertialization
//! and dead blending (https://github.com/orangeduck/Motion-Matching, MIT).
//! Derived from the spring equations for SGL's parent-relative transforms.

use super::{BoneMask, Pose, Rig, Transform, unit};
use glam::{DQuat, DVec3, Quat};
use std::f64::consts::LN_2;
use std::ops::{Add, Mul, Sub};

/// Smooths discontinuous changes of local pose, keeping one history per actor.
/// Call [`Self::apply`] every frame on the fresh target, before IK and secondary
/// motion. Arm a transition only when switching targets. The incoming velocity
/// is assumed zero at the switch, so no second sample is needed.
///
/// [`Default`] sizes the buffers at first use. [`Self::new`] sizes them up front.
#[derive(Debug, Default)]
pub struct Inertializer {
    nodes: Vec<Node>,
    morphs: Vec<Morph>,
}

#[derive(Debug, Default)]
struct Node {
    previous: Transform,
    translation: Motion<DVec3>,
    rotation: Motion<DVec3>,
    scale: Motion<DVec3>,
    transition: Transition,
}

#[derive(Debug, Default)]
struct Morph {
    previous: f32,
    motion: Motion<f64>,
    transition: Transition,
}

#[derive(Debug, Default)]
struct Motion<T> {
    velocity: T,
    offset: T,
    offset_velocity: T,
}

#[derive(Debug, Default)]
struct Transition {
    half_life: f32,
    pending_weight: f32,
}

impl Inertializer {
    /// Preallocate all output and spring history for `rig`.
    pub fn new(rig: &Rig) -> Self {
        Self {
            nodes: Vec::with_capacity(rig.nodes.len()),
            morphs: Vec::with_capacity(rig.morph_weights.len()),
        }
    }

    /// Forget the previous output and all transitions, retaining storage.
    /// Use after a seek, teleport or switch to another rig of the same size.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.morphs.clear();
    }

    /// Smooth the next pose change over the whole rig. The spring rate is
    /// `4 ln(2) / half_life` per second. Ignores nonpositive or nonfinite times.
    pub fn transition(&mut self, half_life: f32) {
        self.arm(None, half_life);
    }

    /// As [`Self::transition`], scaling the initial offset and velocity by
    /// mask weight. The last positive weight wins for each node and for
    /// morphs. Zero coverage leaves pending and running transitions alone.
    pub fn transition_masked(&mut self, mask: &BoneMask, half_life: f32) {
        self.arm(Some(mask), half_life);
    }

    fn arm(&mut self, mask: Option<&BoneMask>, half_life: f32) {
        if !half_life.is_finite() || half_life <= 0. {
            return;
        }
        for (i, node) in self.nodes.iter_mut().enumerate() {
            node.transition
                .arm(half_life, mask.map_or(1., |m| m.weight(i)));
        }
        for morph in &mut self.morphs {
            morph
                .transition
                .arm(half_life, mask.map_or(1., |m| m.morph_weight));
        }
    }

    /// Apply remaining offsets in place and remember the output. First use,
    /// reset or a change in pose dimensions just records the pose. Rotations
    /// are normalised in history but written back only for nonzero offsets.
    /// A nonfinite transform or morph weight skips the whole sample, leaving
    /// the pose, history and pending transitions unchanged.
    /// Nonpositive or nonfinite `dt` (seconds) evaluates at zero elapsed time
    /// without updating velocity estimates.
    pub fn apply(&mut self, pose: &mut Pose, dt: f32) {
        if pose.nodes.iter().any(|node| {
            !node.translation.is_finite() || !node.rotation.is_finite() || !node.scale.is_finite()
        }) || pose.morph_weights.iter().any(|w| !w.is_finite())
        {
            return;
        }
        if self.nodes.len() != pose.nodes.len() || self.morphs.len() != pose.morph_weights.len() {
            self.reset();
            self.nodes.extend(pose.nodes.iter().map(|node| Node {
                previous: Transform {
                    rotation: unit(node.rotation),
                    ..*node
                },
                ..Node::default()
            }));
            self.morphs
                .extend(pose.morph_weights.iter().map(|&previous| Morph {
                    previous,
                    ..Morph::default()
                }));
            return;
        }

        let dt = if dt.is_finite() && dt > 0. {
            f64::from(dt)
        } else {
            0.
        };
        // Even a full-range f32 difference over the smallest positive f32
        // fits in f64. Narrow only when writing the final pose.
        let inv_dt = if dt > 0. { dt.recip() } else { 0. };
        for (node, target) in self.nodes.iter_mut().zip(&mut pose.nodes) {
            let mut orientation = unit(target.rotation);
            if let Some(spring) = node.transition.spring(dt) {
                if spring.weight > 0. {
                    node.translation.seed(
                        node.previous.translation.as_dvec3() - target.translation.as_dvec3(),
                        spring.weight,
                    );
                    node.scale.seed(
                        node.previous.scale.as_dvec3() - target.scale.as_dvec3(),
                        spring.weight,
                    );
                    node.rotation.seed(
                        rotation_delta(node.previous.rotation, orientation),
                        spring.weight,
                    );
                    node.rotation.offset_velocity =
                        log_velocity(node.rotation.offset, node.rotation.offset_velocity);
                }
                let translation = node.translation.advance(&spring);
                let rotation = node.rotation.advance(&spring);
                let scale = node.scale.advance(&spring);
                target.translation = finite_vec(target.translation.as_dvec3() + translation);
                if rotation != DVec3::ZERO {
                    orientation = unit(
                        (DQuat::from_scaled_axis(rotation) * orientation.as_dquat()).as_quat(),
                    );
                    // Keep the output hemisphere when the source alternates signs.
                    if orientation.dot(node.previous.rotation) < 0. {
                        orientation = -orientation;
                    }
                    target.rotation = orientation;
                }
                target.scale = finite_vec(target.scale.as_dvec3() + scale);
                if node.translation.settled() && node.rotation.settled() && node.scale.settled() {
                    node.transition.half_life = 0.;
                }
            }
            if dt > 0. {
                node.translation.velocity =
                    (target.translation.as_dvec3() - node.previous.translation.as_dvec3()) * inv_dt;
                node.rotation.velocity =
                    rotation_delta(orientation, node.previous.rotation) * inv_dt;
                node.scale.velocity =
                    (target.scale.as_dvec3() - node.previous.scale.as_dvec3()) * inv_dt;
            }
            node.previous = Transform {
                rotation: orientation,
                ..*target
            };
        }

        for (morph, target) in self.morphs.iter_mut().zip(&mut pose.morph_weights) {
            if let Some(spring) = morph.transition.spring(dt) {
                if spring.weight > 0. {
                    morph.motion.seed(
                        f64::from(morph.previous) - f64::from(*target),
                        spring.weight,
                    );
                }
                let offset = morph.motion.advance(&spring);
                *target = (f64::from(*target) + offset).clamp(-LIMIT, LIMIT) as f32;
                if morph.motion.settled() {
                    morph.transition.half_life = 0.;
                }
            }
            if dt > 0. {
                morph.motion.velocity = (f64::from(*target) - f64::from(morph.previous)) * inv_dt;
            }
            morph.previous = *target;
        }
    }
}

// Widen before spring arithmetic so even the ratio of the largest and
// smallest positive f32 times and the products before exp decay are finite.
const LIMIT: f64 = f32::MAX as f64;

fn finite_vec(value: DVec3) -> glam::Vec3 {
    value
        .clamp(DVec3::splat(-LIMIT), DVec3::splat(LIMIT))
        .as_vec3()
}

struct Spring {
    weight: f64,
    dt: f64,
    rate: f64,
    decay: f64,
}

impl Transition {
    fn arm(&mut self, half_life: f32, weight: f32) {
        if weight > 0. {
            self.half_life = half_life;
            self.pending_weight = weight;
        }
    }

    fn spring(&mut self, dt: f64) -> Option<Spring> {
        if self.half_life == 0. {
            return None;
        }
        let rate = 4. * LN_2 / f64::from(self.half_life);
        Some(Spring {
            weight: f64::from(std::mem::take(&mut self.pending_weight)),
            dt,
            rate,
            decay: (-rate * dt).exp(),
        })
    }
}

impl<T> Motion<T>
where
    T: Copy
        + Mul<f64, Output = T>
        + Add<Output = T>
        + Sub<Output = T>
        + Default
        + PartialEq
        + Residual,
{
    fn seed(&mut self, delta: T, weight: f64) {
        self.offset = delta * weight;
        self.offset_velocity = self.velocity * weight;
    }

    fn advance(&mut self, spring: &Spring) -> T {
        let j = self.offset_velocity + self.offset * spring.rate;
        self.offset = (self.offset + j * spring.dt) * spring.decay;
        self.offset_velocity =
            (self.offset_velocity - j * (spring.rate * spring.dt)) * spring.decay;
        // At a zero crossing, speed / rate bounds remaining travel. A slow
        // spring can still move visibly even at very low speed.
        if self.offset.small(1e-6) && self.offset_velocity.small(1e-6 * spring.rate.min(1.)) {
            self.offset = T::default();
            self.offset_velocity = T::default();
        }
        self.offset
    }

    fn settled(&self) -> bool {
        self.offset == T::default() && self.offset_velocity == T::default()
    }
}

trait Residual {
    fn small(self, tolerance: f64) -> bool;
}

impl Residual for DVec3 {
    fn small(self, tolerance: f64) -> bool {
        self.length_squared() < tolerance * tolerance
    }
}

impl Residual for f64 {
    fn small(self, tolerance: f64) -> bool {
        self.abs() < tolerance
    }
}

/// Twice the quaternion logarithm. atan2 retains tiny rotations even when
/// rounding puts w at one. At exactly pi, break the sign tie consistently.
fn rotation_delta(to: Quat, from: Quat) -> DVec3 {
    let mut q = to.as_dquat() * from.as_dquat().conjugate();
    if q.w < 0. || (q.w == 0. && (q.x, q.y, q.z) < (0., 0., 0.)) {
        q = -q;
    }
    let v = q.xyz();
    let sin = v.length();
    if sin == 0. {
        DVec3::ZERO
    } else {
        v * (2. * sin.atan2(q.w) / sin)
    }
}

/// Inverse left Jacobian of SO(3). A parent-space angular velocity is
/// generally not the derivative of the rotation vector when their axes differ.
fn log_velocity(r: DVec3, omega: DVec3) -> DVec3 {
    let half = 0.5 * r.length();
    if half == 0. {
        return omega;
    }
    let axis = r / (2. * half);
    let cross = axis.cross(omega);
    omega - cross * half + axis.cross(cross) * (1. - half / half.tan())
}
