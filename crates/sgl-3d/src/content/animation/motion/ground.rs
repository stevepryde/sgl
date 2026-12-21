//! Rolling support from sgl-tech ab71397, motion_compare/hero.rs.
use super::{
    Binding, CharacterHooks, DT, IkWorkspace, MotionError, MotionStep, Pose, Quat, Rig, TwoBoneIk,
    Vec3, within,
};

pub(super) const RELEASE: f32 = 0.32;
pub(super) const PLANT: f32 = 0.65;
const SOFT_REACH: f32 = 0.015;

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

    fn lowest_along(self, rotation: Quat, up: Vec3) -> Vec3 {
        self.sole
            .into_iter()
            .min_by(|a, b| up.dot(rotation * *a).total_cmp(&up.dot(rotation * *b)))
            .unwrap()
    }
}

#[derive(Default, Clone, Copy)]
struct Plant {
    rotation: Quat,
    support: Vec3,
    anchor: Vec3,
    held: bool,
    weight: f32,
    correction: Vec3,
    gradient: Vec3,
    riser: f32,
}

/// Independent strengths in 0..=1. All adjustments are off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionAdaptation {
    /// Lower the pelvis for reach and lift swinging feet ahead of steps.
    pub terrain: f32,
    /// Scale longitudinal swing to match travel speed.
    pub stride: f32,
    /// Turn swing offsets toward resolved travel.
    pub orientation: f32,
    /// Tilt shoes to continuous ground.
    pub slope: f32,
}

pub(super) struct Travel {
    direction: Vec3,
    forward: Vec3,
    stride: f32,
    angle: f32,
    moving: f32,
}

impl Travel {
    fn new(a: Vec3, b: Vec3) -> Self {
        let forward = a.normalize_or_zero();
        let direction = b.normalize_or_zero();
        let fade = |d: f32| (d / 0.25).min(1.);
        let moving = fade(b.length());
        let weight = moving * fade(a.length());
        Self {
            direction,
            forward,
            moving,
            stride: ((b.length() / a.length().max(1e-6)) - 1.).clamp(-0.35, 0.35) * weight,
            angle: forward
                .cross(direction)
                .y
                .atan2(forward.dot(direction))
                .clamp(-0.6, 0.6)
                * weight,
        }
    }

    fn offset(&self, leg: Vec3, swing: f32, settings: MotionAdaptation) -> Vec3 {
        let stride = self.forward * (leg.dot(self.forward) * self.stride * settings.stride * swing);
        let turn = self.angle * settings.orientation * swing;
        if turn == 0. {
            return stride;
        }
        let planar = leg.with_y(0.);
        Quat::from_rotation_y(turn) * (planar + stride) - planar
    }
}

pub(super) struct Ground<'a> {
    pub rig: &'a Rig,
    pub binding: &'a Binding,
    pub step: &'a MotionStep,
    pub travel: Travel,
    pub workspace: &'a mut IkWorkspace,
}

struct Goal {
    hip: Vec3,
    span: f32,
    ankle: Vec3,
    knee: Vec3,
    authored_ankle: Vec3,
    forward: Vec3,
    rotation: Quat,
}

impl Goal {
    // Reserve the soft end of the reach curve when settling. Below this
    // distance the ankle can land exactly, even with a rig-specific limit.
    fn soft_start(&self, leg: TwoBoneIk) -> f32 {
        let max = self.span * leg.max_reach;
        max - SOFT_REACH.min(max * 0.1)
    }

    fn deficit(&self, leg: TwoBoneIk) -> f32 {
        let delta = self.hip - self.ankle;
        let reach = self.soft_start(leg);
        let vertical = (reach * reach - delta.with_y(0.).length_squared())
            .max(0.)
            .sqrt();
        (delta.y - vertical).clamp(0., self.span * 0.18)
    }
}

pub(super) struct Feet {
    pub binding: [MotionFoot; 2],
    plants: [Plant; 2],
    adaptation: MotionAdaptation,
    drop: f32,
    authored: Vec3,
    actual: Vec3,
}
impl Feet {
    pub fn new(binding: [MotionFoot; 2]) -> Self {
        Self {
            binding,
            plants: Default::default(),
            adaptation: Default::default(),
            drop: 0.,
            authored: Vec3::ZERO,
            actual: Vec3::ZERO,
        }
    }

    pub fn set_adaptation(&mut self, settings: MotionAdaptation) {
        let strength = |v: f32| if v.is_finite() { v.clamp(0., 1.) } else { 0. };
        self.adaptation = MotionAdaptation {
            terrain: strength(settings.terrain),
            stride: strength(settings.stride),
            orientation: strength(settings.orientation),
            slope: strength(settings.slope),
        };
        if self.adaptation.terrain == 0. {
            self.drop = 0.;
            for plant in &mut self.plants {
                plant.riser = 0.;
            }
        }
        if self.adaptation.slope == 0. {
            for plant in &mut self.plants {
                plant.gradient = Vec3::ZERO;
            }
        }
    }

    pub fn release(&mut self) {
        self.plants = Default::default();
        self.authored = Vec3::ZERO;
        self.actual = Vec3::ZERO;
        self.drop = 0.;
    }

    pub fn travel(&mut self, yaw: Quat, authored: Vec3, actual: Vec3) -> Travel {
        // Filter in heading space so turns rotate the entire history together.
        let local = |delta: Vec3| yaw.inverse() * delta.with_y(0.) / DT;
        self.authored = self.authored.lerp(local(authored), 0.14);
        self.actual = self.actual.lerp(local(actual), 0.14);
        Travel::new(yaw * self.authored, yaw * self.actual)
    }

    pub fn solve(
        &mut self,
        pose: &mut Pose,
        hooks: &mut impl CharacterHooks,
        mut ground: Ground<'_>,
    ) -> Result<(), MotionError> {
        let Some(contact) = ground.step.contacts else {
            self.release();
            return Ok(());
        };
        let mut goals = [None, None];
        let mut needed = 0f32;
        for (i, goal) in goals.iter_mut().enumerate() {
            *goal = self.gather(i, contact[i], pose, hooks, &mut ground)?;
            if let Some(g) = goal {
                needed = needed.max(g.deficit(self.binding[i].leg));
            }
        }
        let terrain = self.adaptation.terrain;
        if terrain > 0. {
            let target = needed * terrain;
            // Settle promptly on loading, rise more slowly on release.
            self.drop += (target - self.drop) * if target > self.drop { 0.4 } else { 0.18 };
            ground.binding.lower(pose, self.drop);
        }
        let Ground { rig, workspace, .. } = ground;
        for (foot, goal) in self.binding.into_iter().zip(goals) {
            let Some(goal) = goal else { continue };
            let leg = foot.leg;
            let hip = goal.hip - Vec3::Y * self.drop;
            let d = goal.ankle - hip;
            let distance = d.length();
            let (target, pole) = if self.adaptation == MotionAdaptation::default() {
                // Preserve the reference replay's soft reach and pole.
                let gap = goal.span - distance;
                let reach = goal.span - 0.5 * (gap + gap.hypot(SOFT_REACH));
                let pole =
                    goal.knee + (goal.ankle - goal.authored_ankle) * 0.5 + goal.forward * 0.035;
                (hip + d.normalize_or_zero() * reach, pole)
            } else {
                let start = goal.soft_start(leg);
                let target = if distance <= start {
                    goal.ankle
                } else {
                    // A hyperbola tangent to exact reach at start, approaching
                    // the IK limit without hitting its hard extension clamp.
                    let width = goal.span * leg.max_reach - start;
                    let excess = distance - start;
                    hip + d * ((start + width * excess / (width + excess)) / distance)
                };
                // Remove the authored axial component before projecting onto
                // the new plane so a lateral lock never steers the knee.
                let authored = (goal.authored_ankle - goal.hip).normalize_or_zero();
                let thigh = goal.knee - goal.hip;
                let axis = d.normalize_or_zero();
                // Positive flexion about +X swings the shin back, so a
                // downward leg bends toward +Z. Respect intervening twists.
                let parent = rig.nodes[leg.mid].parent.ok_or(MotionError::InvalidRig)?;
                let flexion = pose
                    .node_global(rig, parent, workspace)
                    .ok_or(MotionError::InvalidRig)?
                    .transform_vector3(foot.knee_axis)
                    .normalize_or_zero();
                let front = axis.cross(flexion).normalize_or_zero();
                // Fade shoe guidance as it pitches along the leg or points
                // behind the knee, where its projected direction can reverse.
                let guide = front.lerp(goal.forward, front.dot(goal.forward).clamp(0., 1.));
                let bend = thigh - authored * thigh.dot(authored) + guide * (0.25 * goal.span);
                let pole = hip.lerp(goal.ankle, 0.5) + bend - axis * bend.dot(axis);
                (target, pole)
            };
            if !pose.solve_two_bone_ik(rig, leg, target, pole, 1., workspace) {
                return Err(MotionError::InvalidRig);
            }
            // Restore through the actual parent, including any shin twist.
            let parent = rig.nodes[leg.tip].parent.ok_or(MotionError::InvalidRig)?;
            let parent_rotation = pose
                .node_global(rig, parent, workspace)
                .ok_or(MotionError::InvalidRig)?
                .to_scale_rotation_translation()
                .1;
            pose.nodes[leg.tip].rotation = (parent_rotation.inverse() * goal.rotation).normalize();
        }
        Ok(())
    }

    fn gather(
        &mut self,
        i: usize,
        contact: f32,
        pose: &Pose,
        hooks: &mut impl CharacterHooks,
        ground: &mut Ground<'_>,
    ) -> Result<Option<Goal>, MotionError> {
        let foot = self.binding[i];
        let leg = foot.leg;
        let step = ground.step;
        let yaw = step.root.rotation();
        let mut global = |node| {
            pose.node_global(ground.rig, node, ground.workspace)
                .ok_or(MotionError::InvalidRig)
        };
        let (_, mut rotation, ankle) = global(leg.tip)?.to_scale_rotation_translation();
        let hip = global(leg.root)?.w_axis.truncate();
        let knee = global(leg.mid)?.w_axis.truncate();
        let span = hip.distance(knee) + knee.distance(ankle);
        let p = &mut self.plants[i];
        let on = contact > if p.held { RELEASE } else { PLANT };
        let swing = if on {
            0.
        } else {
            (1. - contact / PLANT).max(0.)
        };
        let offset = ground
            .travel
            .offset(yaw * (ankle - hip), swing, self.adaptation);
        let world = step.root.pos + yaw * ankle + offset;
        let terrain = self.adaptation.terrain;
        let slope = self.adaptation.slope;
        let surface = if on && p.held && (terrain > 0. || slope > 0.) {
            world + (p.anchor - world).with_y(0.).clamp_length_max(0.20)
        } else {
            world
        };
        let mut sample = |point| match hooks.floor_height(i, point) {
            Some(h) if !h.is_finite() => Err(MotionError::InvalidInput),
            height => Ok(height),
        };
        let Some(floor) = sample(surface)? else {
            *p = Plant::default();
            return Ok(None);
        };
        let mut shoe = rotation * foot.ankle_from_shoe;
        let mut boot = yaw * shoe;
        let mut raw_gradient = Vec3::ZERO;
        if slope > 0. {
            raw_gradient = foot.gradient(surface, boot, floor, &mut sample)?;
            // Tilt lags the edge, but clearance and contact use today's plane.
            p.gradient = p.gradient.lerp(raw_gradient, 0.20);
            if p.gradient != Vec3::ZERO {
                let normal = (Vec3::Y - p.gradient).normalize();
                let tilt = Quat::from_rotation_arc(Vec3::Y, normal);
                // Apply only ground swing, retaining the shoe's twist and roll.
                let tilt =
                    Quat::from_scaled_axis(tilt.to_scaled_axis().clamp_length_max(0.52) * slope);
                rotation = (yaw.inverse() * tilt * yaw * rotation).normalize();
                shoe = rotation * foot.ankle_from_shoe;
                boot = yaw * shoe;
            }
        }
        if on && !p.held {
            p.anchor = world + p.correction;
        }
        if on && p.held {
            let support = p.support;
            p.anchor += p.rotation * support - boot * support;
        }
        let up = Vec3::Y - raw_gradient;
        p.rotation = boot;
        p.support = if raw_gradient == Vec3::ZERO {
            foot.lowest(boot)
        } else {
            foot.lowest_along(boot, up)
        };
        p.held = on;
        let horizontal = if on {
            (p.anchor - world).with_y(0.).clamp_length_max(0.20)
        } else {
            p.correction.with_y(0.) * 0.80
        };
        let shift_from_surface = (world + horizontal - surface).with_y(0.);
        let sole = if raw_gradient == Vec3::ZERO {
            (boot * p.support).y - foot.half_width * (shoe * Vec3::X).y.abs()
        } else {
            // Height above the support plane at each rotated material point.
            foot.sole
                .into_iter()
                .map(|v| up.dot(boot * v + shift_from_surface))
                .fold(f32::INFINITY, f32::min)
                - foot.half_width * up.dot(boot * Vec3::X).abs()
        };
        let clearance = world.y + sole - foot.margin - floor;
        let anticipate = step.anticipated[i] > PLANT && clearance < 0.07;
        p.weight = (p.weight + if on || anticipate { 0.25 } else { -0.17 }).clamp(0., 1.);
        let amount = p.weight * p.weight * (3. - 2. * p.weight);
        let limit = span * 0.22 * terrain;
        let mut lift = (-clearance * if clearance < 0. { 1. } else { amount })
            .clamp(-limit.max(0.075), limit.max(0.1));
        if swing == 0. {
            p.riser = 0.;
        } else if terrain > 0. {
            let mut riser = 0.;
            if ground.travel.moving > 0. {
                let dir = ground.travel.direction;
                let side = boot * Vec3::X;
                let lateral = side * foot.half_width;
                let edge = lateral * side.dot(dir).signum();
                let mut required = lift;
                // Sample both lateral edges of the sole so a yawed heel
                // leaving a step cannot lose clearance prematurely.
                for v in foot.sole {
                    let base = world + horizontal + boot * v;
                    for sign in [-1., 1.] {
                        let point = base + lateral * sign;
                        if let Some(h) = sample(point)? {
                            required = required.max(h + foot.margin - point.y);
                        }
                    }
                }
                if clearance > 0. {
                    let lead = foot
                        .sole
                        .map(|v| boot * v + edge)
                        .into_iter()
                        .max_by(|a, b| a.dot(dir).total_cmp(&b.dot(dir)))
                        .unwrap();
                    let range = (foot.sole[2] - foot.sole[0]).length().max(0.18 * span);
                    let mut rise = 0f32;
                    for probe in 1..=3 {
                        let point = world + horizontal + lead + dir * (range * probe as f32 / 3.);
                        let rel = (point - surface).with_y(0.);
                        if let Some(h) = sample(point)? {
                            rise = rise.max(h - floor - raw_gradient.dot(rel));
                        }
                    }
                    if rise > clearance {
                        let anticipate = terrain
                            * ground.travel.moving
                            * (clearance / (0.05 * span).max(1e-6)).min(1.);
                        riser = ((rise - clearance).min(span * 0.22) - lift) * anticipate;
                    }
                }
                lift += (required.min(span * 0.22) - lift).max(0.) * terrain;
            }
            // Carry actual lift into the descent, but taper only the
            // anticipation into contact. Direct clearance always wins.
            p.riser += (riser - p.riser) * if riser > p.riser { 0.35 } else { 0.14 };
            p.riser = p.riser.max(lift * terrain);
            lift = lift.max(lift.min(0.) + p.riser * swing);
        }
        p.correction = horizontal.with_y(lift);
        let goal = ankle + yaw.inverse() * (offset + p.correction);
        Ok(Some(Goal {
            hip,
            span,
            ankle: goal,
            knee,
            authored_ankle: ankle,
            forward: shoe * Vec3::Z,
            rotation,
        }))
    }
}

impl MotionFoot {
    fn gradient(
        self,
        world: Vec3,
        boot: Quat,
        floor: f32,
        sample: &mut impl FnMut(Vec3) -> Result<Option<f32>, MotionError>,
    ) -> Result<Vec3, MotionError> {
        let forward = (boot * Vec3::Z).with_y(0.).normalize_or_zero();
        let side = Vec3::Y.cross(forward);
        let heel = self.sole[0].z;
        let ball = self.sole[1].z;
        let width = self.half_width;
        if ball - heel < 1e-5 || width < 1e-5 {
            return Ok(Vec3::ZERO);
        }
        let [Some(back), Some(front), Some(left), Some(right)] = [
            sample(world + forward * heel)?,
            sample(world + forward * ball)?,
            sample(world - side * width)?,
            sample(world + side * width)?,
        ] else {
            return Ok(Vec3::ZERO);
        };
        let dz = (front - back) / (ball - heel);
        let dx = (right - left) / (2. * width);
        let gradient = forward * dz + side * dx;
        if !dz.is_finite() || !dx.is_finite() || !gradient.is_finite() {
            return Err(MotionError::InvalidInput);
        }
        // A ledge split across the shoe disagrees with the centre height.
        if (back - heel * dz - floor).abs() > 0.005 || ((left + right) * 0.5 - floor).abs() > 0.005
        {
            return Ok(Vec3::ZERO);
        }
        Ok(gradient)
    }
}
