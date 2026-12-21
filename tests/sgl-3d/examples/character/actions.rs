//! Prepared Kaze takes and a right-arm gesture. The layer never advances
//! the body or reads its future motion.
use super::{asset, kaze::*};
use sgl_3d::{
    animation::*,
    deformation::Rig,
    glam::{Quat, Vec3},
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Jump,
    Roll,
    Climb,
    Attack,
    Dance,
}

pub struct Library {
    pub neutral: MotionDatabase,
    pub crouch: MotionDatabase,
    jump: [MotionTake; 2],
    roll: [MotionTake; 2],
    climb: MotionTake,
    pub climb_offset: Vec3,
    attack: MotionTake,
    dance: MotionTake,
}

impl Library {
    pub fn load() -> Result<Self> {
        let db = |name| -> Result<_> {
            Ok(MotionDatabase::from_bytes(
                &std::fs::read(asset(name))?,
                JOINTS.len(),
            )?)
        };
        let (frames, rotations) = samples("climb.bin")?;
        let window = MotionWarpWindow { start: 0, end: 18 };
        let climb = MotionTake::new(&frames, &rotations)?.with_warp_window(window)?;
        let climb_offset = frames[window.end].root.pos - frames[window.start].root.pos;
        Ok(Self {
            neutral: db("mm_db.bin")?,
            crouch: db("crouch.bin")?,
            jump: [take("jump.bin")?, take("jump_left.bin")?],
            roll: [take("roll.bin")?, take("roll_left.bin")?],
            climb,
            climb_offset,
            attack: take("attack.bin")?,
            dance: take("dance.bin")?,
        })
    }

    pub fn get(&self, action: Action, pose: &Pose, rig: &Rig, kaze: &mut Kaze) -> &MotionTake {
        // Choose the mirrored take when the left boot is ahead. This
        // preserves the loaded foot without waiting for a stride boundary.
        let mut variant = || {
            let [left, right] = kaze.limbs.map(|leg| {
                pose.node_global(rig, leg.tip, &mut kaze.ik)
                    .unwrap()
                    .w_axis
                    .z
            });
            usize::from(left > right)
        };
        match action {
            Action::Jump => &self.jump[variant()],
            Action::Roll => &self.roll[variant()],
            Action::Climb => &self.climb,
            Action::Attack => &self.attack,
            Action::Dance => &self.dance,
        }
    }
}

fn take(name: &str) -> Result<MotionTake> {
    let (frames, rotations) = samples(name)?;
    Ok(MotionTake::new(&frames, &rotations)?)
}

// These five performances face +Z. Root XYZ, local hip XYZ, two support
// scores (-1,-1 when unsupported), then the same joint order as locomotion.
fn samples(name: &str) -> Result<(Vec<MotionFrame>, Vec<Quat>)> {
    const WIDTH: usize = 8 + 4 * JOINTS.len();
    let bytes = std::fs::read(asset(name))?;
    if !bytes.len().is_multiple_of(4 * WIDTH) {
        return Err("Incomplete action sample".into());
    }
    let mut frames = Vec::new();
    let mut rotations = Vec::new();
    for chunk in bytes.chunks_exact(4 * WIDTH) {
        let row: [f32; WIDTH] =
            std::array::from_fn(|i| f32::from_le_bytes(chunk[4 * i..][..4].try_into().unwrap()));
        let support = [row[6], row[7]];
        frames.push(MotionFrame {
            root: MotionRoot {
                pos: Vec3::from_slice(&row),
                yaw: 0.,
            },
            hip: Vec3::from_slice(&row[3..]),
            contacts: (support != [-1.; 2]).then_some(support),
        });
        rotations.extend(row[8..].chunks_exact(4).map(Quat::from_slice));
    }
    Ok((frames, rotations))
}

pub struct Wave {
    arm: BoneMask,
    layer: Pose,
    work: IkWorkspace,
    age: f32,
    interrupted: Option<f32>,
}

impl Wave {
    pub fn new(rig: &Rig, kaze: &Kaze) -> Self {
        Self {
            arm: BoneMask::subtree(rig, kaze.bones[11], 1.),
            layer: Pose::rest(rig),
            work: IkWorkspace::default(),
            age: 2.,
            interrupted: None,
        }
    }

    pub fn start(&mut self) {
        if self.age >= 1.65 {
            self.age = 0.;
            self.interrupted = None;
        }
    }

    pub fn advance(&mut self, fade: bool) {
        if self.age < 1.65 {
            if fade {
                self.interrupted.get_or_insert(self.age);
            }
            self.age += DT;
            if self
                .interrupted
                .is_some_and(|start| self.age >= start + 0.2)
            {
                self.age = 1.65;
            }
        }
    }

    pub fn weight(&self) -> f32 {
        // Release the current arm weight on interruption, without speeding
        // up the wrist or finishing the lift over a new full-body action.
        if self.age >= 1.65 {
            return 0.;
        }
        let t = self.interrupted.unwrap_or(self.age);
        ease(0., 0.32, t) * ease(1.65, 1.28, t) * ease(0.2, 0., self.age - t)
    }

    pub fn apply(&mut self, rig: &Rig, pose: &mut Pose, kaze: &Kaze) {
        if self.weight() == 0. {
            return;
        }
        // Pose an open palm in front of the right shoulder. The elbow
        // follows a smaller arc than the wrist, lagging the hand slightly.
        let shoulder = pose
            .node_global(rig, kaze.bones[10], &mut self.work)
            .unwrap()
            .to_scale_rotation_translation()
            .1;
        let phase = (self.age - 0.32) * 13.;
        let upper =
            Quat::from_rotation_y(0.55) * Quat::from_rotation_z(0.17 + 0.06 * (phase - 0.9).sin());
        let lower = Quat::from_rotation_z(-1.5 + 0.18 * (phase - 0.42).sin())
            * Quat::from_rotation_y(0.33)
            * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let nodes = &mut self.layer.nodes;
        nodes[kaze.bones[11]].rotation = shoulder.inverse() * upper;
        nodes[kaze.bones[12]].rotation = upper.inverse() * lower;
        nodes[kaze.bones[13]].rotation = Quat::from_rotation_y(0.34 * phase.sin());
        pose.blend_masked(&self.layer, &self.arm, self.weight());
    }
}

// The body takes only contain wrist tracks. Curl the character's own
// fingers into a fist for the punch and relax them again on the recovery.
pub struct Fists(Vec<(usize, Quat)>);
impl Fists {
    pub fn new(rig: &Rig) -> Result<Self> {
        let mut joints = Vec::new();
        for (side, sign) in [("L", -1.), ("R", 1.)] {
            for finger in ["Index", "Middle", "Ring", "Little"] {
                for (i, degrees) in [66f32, 84., 49.].into_iter().enumerate() {
                    let id = node(rig, &format!("J_Bip_{side}_{finger}{}", i + 1))?;
                    let curl = Quat::from_rotation_z(sign * degrees.to_radians());
                    joints.push((id, rig.nodes[id].rest.rotation * curl));
                }
            }
            // Fold the thumb over the index and middle fingers. Orient each
            // segment in hand space, then store that target in parent space.
            let mut parent = Quat::IDENTITY;
            let axis = -sign * Vec3::X;
            let directions = [
                Vec3::new(-sign * 0.80, -0.50, 0.38),
                Vec3::new(-sign * 0.66, -0.48, -0.52),
                Vec3::new(-sign * 0.40, -0.27, -0.86),
            ];
            for (i, dir) in directions.into_iter().enumerate() {
                let id = node(rig, &format!("J_Bip_{side}_Thumb{}", i + 1))?;
                let rest = parent * rig.nodes[id].rest.rotation;
                let folded = Quat::from_rotation_arc(rest * axis, dir.normalize()) * rest;
                joints.push((id, parent.inverse() * folded));
                parent = folded;
            }
        }
        Ok(Self(joints))
    }
    pub fn apply(&self, pose: &mut Pose, t: f32) {
        let amount = ease(0., 9., t) * ease(76., 63., t);
        for &(i, target) in &self.0 {
            let rotation = &mut pose.nodes[i].rotation;
            *rotation = rotation.slerp(target, amount);
        }
    }
}
