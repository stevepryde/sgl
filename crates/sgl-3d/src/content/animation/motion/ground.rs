//! Rolling support from sgl-tech ab71397, motion_compare/hero.rs.
use super::{CharacterHooks, MotionError, MotionStep, Pose, Quat, Rig, TwoBoneIk, Vec3, within};

pub(super) const RELEASE: f32 = 0.32;
pub(super) const PLANT: f32 = 0.65;

/// Leg and shoe geometry supplied per character. Shoe coordinates are
/// metres from the ankle, with +Z forward, X across the shoe and Y up.
#[derive(Clone, Copy, Debug)]
pub struct MotionFoot {
    pub leg: TwoBoneIk,
    /// Unit knee flexion axis in the knee parent's local frame. Use the
    /// same signed axis when preparing angular rates for this database.
    pub knee_axis: Vec3,
    /// Rotate shoe vectors into the ankle joint's local coordinates.
    pub ankle_from_shoe: Quat,
    /// Heel, ball and toe material points relative to the ankle.
    pub sole: [Vec3; 3],
    pub half_width: f32,
    /// Desired outsole clearance in metres.
    pub margin: f32,
}

impl MotionFoot {
    pub(super) fn validate(self, rig: &Rig, joints: &[usize]) -> Result<(), MotionError> {
        let leg = self.leg;
        if ![leg.root, leg.mid, leg.tip]
            .iter()
            .all(|i| joints.contains(i))
            || leg.root == joints[0]
            || leg.root == leg.mid
            || leg.tip == leg.mid
            || !within(rig, leg.mid, leg.root)
            || !within(rig, leg.tip, leg.mid)
            || !self.knee_axis.is_normalized()
            || !self.ankle_from_shoe.is_normalized()
            || !(leg.max_reach > 0. && leg.max_reach <= 1.)
            || !self.sole.iter().all(|v| v.is_finite())
            || ![self.half_width, self.margin]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
        {
            return Err(MotionError::InvalidRig);
        }
        let mut node = Some(leg.tip);
        for _ in 0..rig.nodes.len() {
            let Some(i) = node else { return Ok(()) };
            let n = rig.nodes.get(i).ok_or(MotionError::InvalidRig)?;
            let s = n.rest.scale;
            if !s.is_finite()
                || s.min_element() <= 0.
                || s.max_element() - s.min_element() > s.max_element() * 1e-5
            {
                return Err(MotionError::InvalidRig);
            }
            node = n.parent;
        }
        if node.is_some() {
            return Err(MotionError::InvalidRig);
        }
        Ok(())
    }

    fn lowest(self, rotation: Quat) -> Vec3 {
        self.sole
            .into_iter()
            .min_by(|a, b| (rotation * *a).y.total_cmp(&(rotation * *b).y))
            .unwrap()
    }
}

#[derive(Default, Clone, Copy)]
struct Plant {
    rotation: Quat,
    anchor: Vec3,
    held: bool,
    weight: f32,
    correction: Vec3,
}

pub(super) struct Feet {
    pub binding: [MotionFoot; 2],
    plants: [Plant; 2],
}
impl Feet {
    pub fn new(binding: [MotionFoot; 2]) -> Self {
        Self {
            binding,
            plants: Default::default(),
        }
    }
    pub fn release(&mut self) {
        self.plants = Default::default();
    }

    pub fn solve(
        &mut self,
        rig: &Rig,
        pose: &mut Pose,
        step: &MotionStep,
        hooks: &mut impl CharacterHooks,
        workspace: &mut super::IkWorkspace,
    ) -> Result<(), MotionError> {
        let Some(contact) = step.contacts else {
            self.release();
            return Ok(());
        };
        let root = step.root;
        let future = step.anticipated;
        let yaw = root.rotation();
        for (i, foot) in self.binding.into_iter().enumerate() {
            let leg = foot.leg;
            let mut global = |node| {
                pose.node_global(rig, node, workspace)
                    .ok_or(MotionError::InvalidRig)
            };
            let (_, rotation, ankle) = global(leg.tip)?.to_scale_rotation_translation();
            let world = root.pos + yaw * ankle;
            let p = &mut self.plants[i];
            let Some(floor) = hooks.floor_height(i, world) else {
                *p = Plant::default();
                continue;
            };
            if !floor.is_finite() {
                return Err(MotionError::InvalidInput);
            }
            let shoe = rotation * foot.ankle_from_shoe;
            let boot = yaw * shoe;
            let sole = (boot * foot.lowest(boot)).y - foot.half_width * (shoe * Vec3::X).y.abs();
            let clearance = world.y + sole - foot.margin - floor;
            let on = contact[i] > if p.held { RELEASE } else { PLANT };
            if on && !p.held {
                p.anchor = world + p.correction;
            }
            if on && p.held {
                // Use the same material point on both sides of a rolling contact.
                let support = foot.lowest(p.rotation);
                p.anchor += p.rotation * support - boot * support;
            }
            p.rotation = boot;
            p.held = on;
            let anticipate = future[i] > PLANT && clearance < 0.07;
            p.weight = (p.weight + if on || anticipate { 0.25 } else { -0.17 }).clamp(0., 1.);
            let amount = p.weight * p.weight * (3. - 2. * p.weight);
            let horizontal = if on {
                (p.anchor - world).with_y(0.).clamp_length_max(0.20)
            } else {
                p.correction.with_y(0.) * 0.80
            };
            p.correction = horizontal
                .with_y((-clearance * if clearance < 0. { 1. } else { amount }).clamp(-0.075, 0.1));
            let goal = ankle + yaw.inverse() * p.correction;
            let hip = global(leg.root)?.w_axis.truncate();
            let knee = global(leg.mid)?.w_axis.truncate();
            let span = hip.distance(knee) + knee.distance(ankle);
            let d = goal - hip;
            let gap = span - d.length();
            let reach = span - 0.5 * (gap + gap.hypot(0.015));
            let pole = knee + (goal - ankle) * 0.5 + shoe * Vec3::Z * 0.035;
            if !pose.solve_two_bone_ik(
                rig,
                leg,
                hip + d.normalize_or_zero() * reach,
                pole,
                1.,
                workspace,
            ) {
                return Err(MotionError::InvalidRig);
            }
            // An imported skeleton may have a twist bone below the knee.
            // Restore the ankle in the actual parent frame, not the knee's.
            let parent = rig.nodes[leg.tip].parent.ok_or(MotionError::InvalidRig)?;
            let parent_rotation = pose
                .node_global(rig, parent, workspace)
                .ok_or(MotionError::InvalidRig)?
                .to_scale_rotation_translation()
                .1;
            pose.nodes[leg.tip].rotation = (parent_rotation.inverse() * rotation).normalize();
        }
        Ok(())
    }
}
