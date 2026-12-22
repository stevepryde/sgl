//! Generated 22-joint bipeds. Prepare SGBP assets with scripts/motion_compiler.
//! One [Model] can drive many actors. Bind once for each rig and keep the
//! resulting animator, posture and optional action state with that actor.
use super::{
    CharacterAnimator, IkWorkspace, Locomotion, MotionError, MotionFoot, MotionTransitionModel,
    Pose, Quat, Rig, TwoBoneIk, Vec3,
};
use serde::Deserialize;
use std::sync::Arc;
mod action;
mod carry;
mod control;
mod controller;
pub use carry::{Carry, CarryInput, Equipment, Hand};
pub use control::{ActionBuffer, Crouch, Handoff};
pub use controller::{Controller, NaturalLayers};
mod gait;
mod natural;
pub use natural::{IdleOffset, NaturalMotion, StairClearance};
mod gesture;
mod posture;
mod steps;
pub use action::{ActionSample, Actions, Grip, GripMode};
pub(super) use gait::Generator;
pub use gait::Refiner;
pub use gesture::{Gesture, Noise, Planner};
pub use steps::{Footwork, JUMP_RECOVERY, Request, Sequence, Step, Terrain};

type Result<T> = std::result::Result<T, MotionError>;

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[derive(Deserialize)]
struct Profile {
    names: [String; 22],
    positions: [[f32; 3]; 22],
    rotations: [[f32; 4]; 22],
    axes: [[f32; 3]; 2],
    shoes: [[f32; 4]; 2],
    sole: [[[f32; 3]; 3]; 2],
    width: [f32; 2],
    home: [[f32; 3]; 2],
    slots: Vec<action::Slot>,
}

/// Immutable weights. No database, original takes, filesystem or GPU required.
pub struct Model {
    profile: Profile,
    gait: Arc<gait::Network>,
    transition: MotionTransitionModel,
    refine: Option<Arc<gait::Network>>,
    gestures: Option<Planner>,
    steps: Option<Footwork>,
    actions: Option<Actions>,
}

/// Geometry for a validated rig. Keep it paired with the same rig as the animator.
#[derive(Clone, Copy)]
pub struct Body {
    joints: [usize; 22],
    feet: [MotionFoot; 2],
    home: [Vec3; 2],
    bind: [Quat; 22],
    offsets: [Vec3; 22],
    hip_height: f32,
    toe: [Quat; 2],
    scale: f32,
    arm_scale: f32,
}

impl Body {
    pub fn joints(&self) -> &[usize; 22] {
        &self.joints
    }
    /// Both balls of the feet in the launch frame. Sole points are already
    /// measured in metres, including the scale of the exported armature.
    pub fn anchors(&self, rig: &Rig, pose: &Pose, ik: &mut IkWorkspace) -> Result<[Vec3; 2]> {
        let mut points = [Vec3::ZERO; 2];
        for (p, foot) in points.iter_mut().zip(self.feet) {
            let (_, q, pos) = pose
                .node_global(rig, foot.leg.tip, ik)
                .ok_or(MotionError::InvalidRig)?
                .to_scale_rotation_translation();
            *p = pos + q * (foot.ankle_from_shoe * foot.sole[1]);
        }
        Ok(points)
    }

    pub fn feet(&self) -> [MotionFoot; 2] {
        self.feet
    }
}

fn section<'a>(bytes: &mut &'a [u8]) -> Result<&'a [u8]> {
    let (size, tail) = bytes
        .split_first_chunk::<4>()
        .ok_or(MotionError::InvalidTake)?;
    let (data, rest) = tail
        .split_at_checked(u32::from_le_bytes(*size) as usize)
        .ok_or(MotionError::InvalidTake)?;
    *bytes = rest;
    Ok(data)
}

impl Model {
    /// Decode a versioned, length-delimited SGBP asset. Optional models use empty sections.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut bytes = bytes
            .strip_prefix(b"SGBP\x02")
            .ok_or(MotionError::InvalidTake)?;
        let profile: Profile =
            serde_json::from_slice(section(&mut bytes)?).map_err(|_| MotionError::InvalidRig)?;
        let gait = Arc::new(gait::Network::load(section(&mut bytes)?, 81, 71)?);
        let transition = MotionTransitionModel::from_bytes(section(&mut bytes)?)?;
        let r = section(&mut bytes)?;
        let refine = (!r.is_empty())
            .then(|| gait::Network::load(r, 142, 39).map(Arc::new))
            .transpose()?;
        let g = section(&mut bytes)?;
        let gestures = (!g.is_empty()).then(|| Planner::load(g)).transpose()?;
        let f = section(&mut bytes)?;
        let steps = (!f.is_empty()).then(|| Footwork::load(f)).transpose()?;
        let a = section(&mut bytes)?;
        let actions = (!a.is_empty())
            .then(|| Actions::load(a, &profile))
            .transpose()?;
        if actions.is_none() && !profile.slots.is_empty() {
            return Err(MotionError::InvalidTake);
        }
        if !bytes.is_empty() {
            return Err(MotionError::InvalidTake);
        }
        Ok(Self {
            profile,
            gait,
            transition,
            refine,
            gestures,
            steps,
            actions,
        })
    }

    /// Check the actual rest frame of every mapped bone, including rotated ankles.
    /// Different meshes, names outside the mapping and extra leaf bones are allowed.
    pub fn body(&self, rig: &Rig) -> Result<Body> {
        let p = &self.profile;
        let mut joints = [0; 22];
        let mut work = IkWorkspace::default();
        let rest = Pose::rest(rig);
        let bind = p.rotations.map(Quat::from_array);
        let pos = p.positions.map(Vec3::from_array);
        let mut offsets = [Vec3::ZERO; 22];
        let mut scales = [Vec3::ONE; 22];
        for (i, name) in p.names.iter().enumerate() {
            let id = rig.node_index(name).ok_or(MotionError::InvalidRig)?;
            let (scale, q, v) = rest
                .node_global(rig, id, &mut work)
                .ok_or(MotionError::InvalidRig)?
                .to_scale_rotation_translation();
            if joints[..i].contains(&id)
                || !bind[i].is_normalized()
                || !q.is_normalized()
                || !v.is_finite()
                || !pos[i].is_finite()
                || v.distance(pos[i]) > 0.0001
                || q.dot(bind[i]).abs() < 0.999999
            {
                return Err(MotionError::InvalidRig);
            }
            if i > 0 {
                let parent = match i {
                    6 | 10 => 3,
                    14 | 18 => 0,
                    _ => i - 1,
                };
                if rig.nodes[id].parent != Some(joints[parent]) {
                    return Err(MotionError::InvalidRig);
                }
                offsets[i] = scales[parent] * rig.nodes[id].rest.translation;
                if offsets[i].length() < 1e-5 {
                    return Err(MotionError::InvalidRig);
                }
            }
            scales[i] = scale;
            joints[i] = id;
        }
        let feet = [0, 1].map(|i| {
            let j = 14 + 4 * i;
            MotionFoot {
                leg: TwoBoneIk::new(joints[j], joints[j + 1], joints[j + 2]),
                knee_axis: Vec3::from_array(p.axes[i]),
                ankle_from_shoe: Quat::from_array(p.shoes[i]),
                sole: p.sole[i].map(Vec3::from_array),
                half_width: p.width[i],
                margin: 0.003,
            }
        });
        let home = p.home.map(Vec3::from_array);
        for (i, foot) in feet.iter().enumerate() {
            foot.validate(rig, &joints)?;
            if !home[i].is_finite()
                || foot.half_width <= 0.
                || foot.sole[0].z >= foot.sole[1].z
                || foot.sole[1].z >= foot.sole[2].z
            {
                return Err(MotionError::InvalidRig);
            }
        }
        // The planning distances are in metres on the reference performer.
        // Rounding measurements to mm avoids sensitivity to import precision.
        let relative = |i: usize, mm: f32| {
            ((offsets[i].length() + offsets[i + 1].length()) * 1000.).round() / mm
        };
        let toe = [17, 21].map(|j| rig.nodes[joints[j]].rest.rotation);
        let hip_height = (pos[0].y * 1000.).round() / 1000.;
        Ok(Body {
            joints,
            feet,
            home,
            bind,
            offsets,
            hip_height,
            toe,
            scale: relative(15, 743.),
            arm_scale: relative(8, 418.),
        })
    }

    /// Construct independent recurrent state, predictions, cuts and contact history.
    pub fn bind(&self, rig: &Rig) -> Result<(CharacterAnimator, Body)> {
        let body = self.body(rig)?;
        let generator = Box::new(Generator::new(self.gait.clone())?);
        let actor = CharacterAnimator::bind(
            Locomotion::Generated(generator),
            rig,
            &body.joints,
            body.feet,
        )?
        .with_transition_model(&self.transition)?;
        Ok((actor, body))
    }
    pub fn transition(&self) -> &MotionTransitionModel {
        &self.transition
    }
    pub fn refiner(&self) -> Option<Refiner> {
        self.refine.clone().map(Refiner::new)
    }
    pub fn gestures(&self) -> Option<Planner> {
        self.gestures.clone()
    }
    /// Bind named detail channels to the target mesh once per actor.
    pub fn actions(&self, rig: &Rig) -> Result<Option<Actions>> {
        let mut actions = self.actions.clone();
        if let Some(a) = &mut actions {
            a.bind(rig)?;
        }
        Ok(actions)
    }
    pub fn footwork(&self) -> Option<Footwork> {
        self.steps.clone()
    }
}

impl CharacterAnimator {
    /// Settled pose for ending planned movements in the generated gait's frame.
    pub fn relaxed_pose(&self) -> Option<(Vec3, [Quat; 22])> {
        match &self.locomotion {
            Locomotion::Generated(g) => Some(g.relaxed_pose()),
            Locomotion::Matched(_) => None,
        }
    }
}
