//! Adapted from sgl-tech c6321fa, src/bin/kaze/{camera,motion}.rs
//! (MIT, Copyright (c) 2026 Steve Pryde, see LICENSE-sgl-tech.txt).
use super::{DT, MotionRoot, MotionTrajectory, Pose, Quat, Vec3, signed_angle};

/// Smoothed live input for one actor. Update once per 60 Hz simulation tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct MotionIntent {
    velocity: Vec3,
    facing: f32,
}

impl MotionIntent {
    /// Start at rest with a world heading in radians. Invalid headings face +Z.
    pub fn new(facing: f32) -> Self {
        let mut intent = Self::default();
        intent.set_facing(facing);
        intent
    }

    /// Discard momentum on a restart or teleport.
    pub fn reset(&mut self, facing: f32) {
        *self = Self::new(facing);
    }

    /// Filtered planar world velocity in metres per second, before collision.
    pub fn velocity(&self) -> Vec3 {
        self.velocity
    }

    /// Desired world heading in radians.
    pub fn facing(&self) -> f32 {
        self.facing
    }

    /// Set the heading in radians, ignoring nonfinite values.
    pub fn set_facing(&mut self, facing: f32) {
        if facing.is_finite() {
            self.facing = facing;
        }
    }

    /// Predict from the last resolved root, a world direction and speed in m/s.
    /// Supply a yaw in radians to strafe. Otherwise turn toward travel and
    /// brake through sharp pivots. Release direction to stop without turning.
    pub fn update(
        &mut self,
        root: MotionRoot,
        direction: Vec3,
        speed: f32,
        strafe_facing: Option<f32>,
    ) -> MotionTrajectory {
        let root = if root.finite() {
            root
        } else {
            MotionRoot::default()
        };
        let dir = if direction.is_finite() {
            direction.with_y(0.).normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let speed = if speed.is_finite() { speed.max(0.) } else { 0. };
        let strafe = strafe_facing.filter(|yaw| yaw.is_finite());
        if let Some(yaw) = strafe {
            self.facing = yaw;
        } else if dir != Vec3::ZERO && speed > 0. {
            self.facing = dir.x.atan2(dir.z);
        }
        let throttle = |alignment: f32| {
            if strafe.is_some() {
                return 1.;
            }
            let t = ((alignment + 0.7) / 1.7).clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        let stopping = dir == Vec3::ZERO || speed == 0.;
        let response = if stopping {
            16.
        } else if speed <= 0.9 {
            9.
        } else {
            6.
        };
        let mut velocity = self.velocity;
        let goal = dir * speed;
        let drive = throttle((root.rotation() * Vec3::Z).dot(dir));
        self.velocity = velocity.lerp(goal * drive, 1. - (-response * DT).exp());
        let mut path = MotionTrajectory::from_velocity(root, self.velocity, self.facing);
        if stopping {
            return path;
        }

        // Steering still responds this tick. Forecast a pivot at a pace
        // the recordings can follow, easing into the exit heading.
        const TURN_RATE: f32 = 3.9;
        let turn = signed_angle(self.facing - root.yaw);
        let bend = ((turn.abs() - 0.35) / 0.85).clamp(0., 1.);
        let mut pos = root.pos;
        let mut time = 0.;
        for (target, ticks) in path.future.iter_mut().zip(super::HORIZONS) {
            let end = ticks as f32 * DT;
            let dt = end - time;
            let limit = (TURN_RATE * end).min(turn.abs() * (1. - (-3. * end).exp()));
            target.yaw = root.yaw + turn.clamp(-limit, limit);
            // Integrate the exponential velocity response over this interval
            // with throttle sampled halfway through the turn. Keep the live
            // velocity projection for gentle steering.
            let mid = TURN_RATE * (time + dt * 0.5);
            let aim = goal * throttle((turn.abs() - mid).max(0.).cos());
            let change = (aim - velocity) * (1. - (-response * dt).exp());
            pos += aim * dt - change / response;
            target.pos = target.pos.lerp(pos, bend);
            velocity += change;
            time = end;
        }
        path
    }
}

/// Spring-damped torso pitch and bank driven by resolved movement at 60 Hz.
#[derive(Clone, Copy, Debug, Default)]
pub struct MotionLean {
    velocity: Option<Vec3>,
    angles: Vec3,
    rate: Vec3,
}

impl MotionLean {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear the rotation and velocity history on a discontinuity.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advance once after collision resolution. The first pair of roots
    /// establishes velocity without interpreting it as acceleration.
    pub fn advance(&mut self, previous: MotionRoot, current: MotionRoot) -> Quat {
        let velocity = (current.pos - previous.pos) / DT;
        let turn = current.yaw - previous.yaw;
        if !velocity.is_finite() || !turn.is_finite() {
            self.reset();
            return Quat::IDENTITY;
        }
        let Some(last) = self.velocity.replace(velocity) else {
            return Quat::IDENTITY;
        };
        let accel = current.rotation().inverse() * ((velocity - last) / DT);
        let spin = (signed_angle(turn) / DT).clamp(-6., 6.);
        let goal =
            Vec3::new(0.008 * accel.z, 0., -0.007 * accel.x - 0.014 * spin).clamp_length_max(0.115);
        if !goal.is_finite() {
            self.reset();
            return Quat::IDENTITY;
        }
        self.rate += ((goal - self.angles) * 144. - self.rate * 24.) * DT;
        self.angles += self.rate * DT;
        self.rotation()
    }

    /// Local rotation for a torso with +Y up and +Z forward.
    pub fn rotation(&self) -> Quat {
        (Quat::from_rotation_x(self.angles.x) * Quat::from_rotation_z(self.angles.z)).normalize()
    }

    /// Add a share of the current lean to a local joint in the sampled pose.
    pub fn apply(&self, pose: &mut Pose, node: usize, weight: f32) {
        if weight.is_finite()
            && weight > 0.
            && let Some(joint) = pose.nodes.get_mut(node)
        {
            let lean = Quat::IDENTITY.slerp(self.rotation(), weight.min(1.));
            joint.rotation = (joint.rotation * lean).normalize();
        }
    }
}
