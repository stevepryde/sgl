//! Rolling support from sgl-tech ab71397, motion_compare/hero.rs.
use super::{
    Binding, CharacterHooks, DT, IkWorkspace, MotionError, MotionStep, Pose, Quat, Rig, TwoBoneIk,
    Vec3,
};

pub(super) const RELEASE: f32 = 0.32;
pub(super) const PLANT: f32 = 0.65;
const SOFT_REACH: f32 = 0.015;

mod foot;
mod separation;
pub use foot::MotionFoot;

#[derive(Default, Clone, Copy)]
struct Plant {
    rotation: Quat,
    support: Vec3,
    anchor: Vec3,
    held: bool,
    contact: Option<[f32; 2]>,
    weight: f32,
    correction: Vec3,
    gradient: Vec3,
    riser: f32,
    ankle_y: Option<f32>,
}

/// Independent strengths in 0..=1. All adjustments are off by default.
/// Enabling stride or orientation also favors transitions with matching
/// foot contacts. Orientation shifts plant reach toward the hip.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionAdaptation {
    /// Lower the pelvis for reach and lift swinging feet ahead of steps.
    pub terrain: f32,
    /// Scale longitudinal swing to match travel speed.
    pub stride: f32,
    /// Turn swing offsets toward resolved travel.
    /// Nonzero values also separate the legs and guide the knees.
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
    pub takeoff_retention: f32,
    pub workspace: &'a mut IkWorkspace,
}

fn floor_sample(
    hooks: &mut impl CharacterHooks,
    i: usize,
    point: Vec3,
) -> Result<Option<f32>, MotionError> {
    match hooks.floor_height(i, point) {
        Some(h) if !h.is_finite() => Err(MotionError::InvalidInput),
        height => Ok(height),
    }
}

struct Landing {
    goal: Goal,
    horizontal: Vec3,
    support: Option<Support>,
}

struct Support {
    world: Vec3,
    surface: Vec3,
    gradient: Vec3,
    floor: f32,
    swing: f32,
}

struct Goal {
    hip: Vec3,
    span: f32,
    ankle: Vec3,
    knee: Vec3,
    authored_ankle: Vec3,
    forward: Vec3,
    rotation: Quat,
    outward: Vec3,
}

const TERRAIN_REACH: f32 = 0.22;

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
        // Reserve the same vertical travel as the sole correction. Otherwise
        // a loaded foot on the lower stair can hang at full extension.
        (delta.y - vertical).clamp(0., self.span * TERRAIN_REACH)
    }
}

pub(super) struct Feet {
    pub binding: [MotionFoot; 2],
    plants: [Plant; 2],
    adaptation: MotionAdaptation,
    drop: f32,
    balance: Vec3,
    authored: Vec3,
    actual: Vec3,
    twist: [f32; 2],
}
impl Feet {
    pub fn new(binding: [MotionFoot; 2]) -> Self {
        Self {
            binding,
            plants: Default::default(),
            adaptation: Default::default(),
            drop: 0.,
            balance: Vec3::ZERO,
            authored: Vec3::ZERO,
            actual: Vec3::ZERO,
            twist: [0.; 2],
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
        if self.adaptation.orientation == 0. {
            self.twist = [0.; 2];
            self.balance = Vec3::ZERO;
        }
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

    pub fn support(&self) -> [Option<[f32; 2]>; 2] {
        if self.adaptation.stride > 0. || self.adaptation.orientation > 0. {
            self.plants.map(|p| p.contact)
        } else {
            [None; 2]
        }
    }

    pub fn release(&mut self) {
        self.twist = [0.; 2];
        self.unplant();
    }

    fn unplant(&mut self) {
        self.plants = Default::default();
        self.balance = Vec3::ZERO;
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
        let flight = ground.step.contacts.is_none();
        if flight {
            self.unplant();
            if self.adaptation.orientation == 0. {
                return Ok(());
            }
        }
        let contact = ground.step.contacts.unwrap_or_default();
        let mut left = self.gather(0, contact[0], pose, hooks, &mut ground)?;
        let mut right = self.gather(1, contact[1], pose, hooks, &mut ground)?;
        if self.adaptation.orientation > 0. {
            separation::separate(
                self,
                &mut left,
                &mut right,
                contact,
                ground.step.root.rotation(),
            );
        }
        let mut goals = [None, None];
        let mut needed = 0f32;
        for (i, landing) in [left, right].into_iter().enumerate() {
            let Landing {
                mut goal,
                horizontal,
                support,
            } = landing;
            if let Some(surface) = support {
                self.clearance(i, &mut goal, horizontal, surface, hooks, &ground)?;
                needed = needed.max(goal.deficit(self.binding[i].leg));
            } else {
                if horizontal == Vec3::ZERO
                    && self.twist[i] == 0.
                    && !separation::knee_crosses(&goal, self.binding[i].half_width)
                {
                    continue;
                }
                goal.ankle += ground.step.root.rotation().inverse() * horizontal;
            }
            goals[i] = Some(goal);
        }
        let terrain = self.adaptation.terrain;
        if terrain > 0. {
            let target = needed * terrain;
            // Settle promptly on loading, rise more slowly on release.
            self.drop += (target - self.drop) * if target > self.drop { 0.4 } else { 0.18 };
        }
        let center = separation::balance(self, &goals, ground.travel.moving);
        self.balance = self.balance.lerp(center, 0.18);
        if ground.takeoff_retention < 1. && !self.plants.iter().any(|p| p.held) {
            self.drop *= ground.takeoff_retention;
            self.balance *= ground.takeoff_retention;
        }
        let offset = self.balance - Vec3::Y * self.drop;
        if offset != Vec3::ZERO {
            ground.binding.shift_pelvis(pose, offset);
        }
        let Ground { rig, workspace, .. } = ground;
        for (i, (foot, goal)) in self.binding.into_iter().zip(goals).enumerate() {
            let Some(goal) = goal else { continue };
            let mut leg = foot.leg;
            let hip = goal.hip + offset;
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
                // An airborne leg may already be straighter than its
                // reach limit. Switching IK on for a small separation
                // must not shorten the leg and kick the knee out.
                let mut start = goal.soft_start(leg);
                if flight {
                    let authored = (goal.authored_ankle - hip).length();
                    start = start.max(authored);
                    leg.max_reach = leg.max_reach.max((authored / goal.span).min(1.));
                }
                let mut target = if distance <= start {
                    goal.ankle
                } else {
                    // A hyperbola tangent to exact reach at start, approaching
                    // the IK limit without hitting its hard extension clamp.
                    let width = (goal.span * leg.max_reach - start).max(0.);
                    let excess = distance - start;
                    hip + d * ((start + width * excess / (width + excess)) / distance)
                };
                // Soft reach can pull a sole onto the high side of a ledge.
                // Recheck the final horizontal footprint before solving IK.
                if terrain > 0. && self.plants[i].contact.is_some() && target != goal.ankle {
                    let root = ground.step.root;
                    let point = root.pos + root.rotation() * target;
                    let plant = &mut self.plants[i];
                    if let Some((gap, material)) =
                        foot.probe(point, plant.rotation, plant.gradient, &mut |v| {
                            floor_sample(hooks, i, v)
                        })?
                        && gap < 0.
                    {
                        target.y += (-gap * terrain).min((hip.y - target.y).max(0.));
                        plant.support = material;
                    }
                }
                let axis = (target - hip).normalize_or_zero();
                // Remove the authored axial component before projecting onto
                // the new plane so a lateral lock never steers the knee.
                let authored = (goal.authored_ankle - goal.hip).normalize_or_zero();
                let thigh = goal.knee - goal.hip;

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
                // In flight a tiny clearance correction can turn IK on for
                // just one tick. Keep the captured bend plane as the ankle
                // correction goes to zero, even if the shoe points away.
                let mut guidance = 0.25 * goal.span;
                if flight {
                    guidance = guidance.min(target.distance(goal.authored_ankle));
                }
                let bend = thigh - authored * thigh.dot(authored) + guide * guidance;
                let direction =
                    separation::bend(&goal, axis, target.distance(hip), bend, foot.half_width);
                let pole = hip.lerp(target, 0.5) + direction;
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
    ) -> Result<Landing, MotionError> {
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
        let loaded_action = on
            && p.held
            && matches!(
                step.source,
                super::MotionSource::Action { .. } | super::MotionSource::Generated
            );
        // Carry the planted boot's heading through an action's load phase.
        // Preserve heel-to-toe roll and release the twist as the foot lifts.
        self.twist[i] = if self.adaptation.orientation == 0. {
            0.
        } else if loaded_action {
            let old = (p.rotation * Vec3::Z).with_y(0.);
            let new = (yaw * rotation * foot.ankle_from_shoe * Vec3::Z).with_y(0.);
            new.cross(old).y.atan2(new.dot(old)).clamp(-0.5, 0.5) * 0.96
        } else if self.twist[i].abs() > 0.001 {
            self.twist[i] * 0.75
        } else {
            0.
        };
        if self.twist[i] != 0. {
            rotation = Quat::from_rotation_y(self.twist[i]) * rotation;
        }
        let goal = Goal {
            hip,
            span,
            ankle,
            knee,
            authored_ankle: ankle,
            forward: rotation * foot.ankle_from_shoe * Vec3::Z,
            rotation,
            outward: Vec3::ZERO,
        };
        let free = Landing {
            goal,
            horizontal: Vec3::ZERO,
            support: None,
        };
        if step.contacts.is_none() {
            return Ok(free);
        }
        let swing = if on {
            0.
        } else {
            (1. - contact / PLANT).max(0.)
        };
        // A contact can drop straight from locked to a full swing. Fade
        // stride and turn in as that boot unloads, even on level ground.
        let travel_weight = 1. - p.weight;
        let offset =
            ground
                .travel
                .offset(yaw * (ankle - hip), swing * travel_weight, self.adaptation);
        let world = step.root.pos + yaw * ankle + offset;
        let terrain = self.adaptation.terrain;
        let slope = self.adaptation.slope;
        // During a pivot the free ankle can rotate well past the boot.
        // Shift the reach limit toward the hip with orientation adaptation,
        // keeping at least the authored leg extension.
        let orientation = self.adaptation.orientation;
        let planar = (yaw * (ankle - hip) + offset).with_y(0.) * orientation;
        let reach = (0.2 + orientation * (0.70 * span * leg.max_reach - 0.2)).max(planar.length());
        let correction = |anchor: Vec3| {
            let delta = (anchor - world).with_y(0.);
            let target = planar + delta;
            if target.length_squared() > reach * reach {
                target.clamp_length_max(reach) - planar
            } else {
                delta
            }
        };
        let surface = if on && p.held && (terrain > 0. || slope > 0.) {
            world + correction(p.anchor)
        } else {
            world
        };
        let mut sample = |point| floor_sample(hooks, i, point);
        let Some(floor) = sample(surface)? else {
            *p = Plant::default();
            return Ok(free);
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
        // As an action loads an already planted foot, ease the sole
        // normal into the new pose. Release it ahead of toe-off.
        let load = contact.min(step.anticipated[i]);
        if loaded_action && orientation > 0. && load > PLANT {
            let weight = (load - PLANT) / (1. - PLANT) * orientation;
            let normal = Quat::from_rotation_arc(boot * Vec3::Y, p.rotation * Vec3::Y);
            let tilt = Quat::IDENTITY.slerp(normal, 0.65 * weight);
            rotation = (yaw.inverse() * tilt * yaw * rotation).normalize();
            shoe = rotation * foot.ankle_from_shoe;
            boot = yaw * shoe;
        }
        let releasing = p.held && !on;
        if p.held {
            let support = p.support;
            p.anchor += p.rotation * support - boot * support;
        } else if on {
            p.anchor = world + p.correction;
        }
        let up = Vec3::Y - raw_gradient;
        p.rotation = boot;
        p.support = if raw_gradient == Vec3::ZERO {
            foot.lowest(boot)
        } else {
            foot.lowest_along(boot, up)
        };
        p.held = on;
        p.contact = Some([contact, step.anticipated[i]]);
        let horizontal = if on {
            correction(p.anchor)
        } else {
            let mut retain = 0.8 + 0.17 * p.weight * orientation;
            if orientation > 0. {
                retain = retain.min(ground.takeoff_retention);
            }
            let released = p.correction.with_y(0.) * retain;
            // A fast toe pivot can carry the ankle against its swing
            // direction. Limit how far the support can move on release.
            if releasing && orientation > 0. {
                let delta = released - correction(p.anchor);
                released + (delta.clamp_length_max(0.055 * span) - delta) * orientation
            } else {
                released
            }
        };
        Ok(Landing {
            goal: Goal {
                ankle: ankle + yaw.inverse() * offset,
                forward: shoe * Vec3::Z,
                rotation,
                ..free.goal
            },
            horizontal,
            support: Some(Support {
                world,
                surface,
                gradient: raw_gradient,
                floor,
                swing,
            }),
        })
    }

    fn clearance(
        &mut self,
        i: usize,
        goal: &mut Goal,
        horizontal: Vec3,
        support: Support,
        hooks: &mut impl CharacterHooks,
        ground: &Ground<'_>,
    ) -> Result<(), MotionError> {
        let Support {
            world,
            surface,
            gradient: raw_gradient,
            floor,
            swing,
        } = support;
        let foot = self.binding[i];
        let step = ground.step;
        let yaw = step.root.rotation();
        let span = goal.span;
        let p = &mut self.plants[i];
        let terrain = self.adaptation.terrain;
        let boot = p.rotation;
        let up = Vec3::Y - raw_gradient;
        let mut sample = |point| floor_sample(hooks, i, point);
        let shift_from_surface = (world + horizontal - surface).with_y(0.);
        let sole = if raw_gradient == Vec3::ZERO {
            (boot * p.support).y - foot.half_width * (boot * Vec3::X).y.abs()
        } else {
            // Height above the support plane at each rotated material point.
            foot.sole
                .into_iter()
                .map(|v| up.dot(boot * v + shift_from_surface))
                .fold(f32::INFINITY, f32::min)
                - foot.half_width * up.dot(boot * Vec3::X).abs()
        };
        let mut clearance = world.y + sole - foot.margin - floor;
        let lateral = boot * Vec3::X * foot.half_width;
        if terrain > 0.
            && let Some((nearest, material)) =
                foot.probe(world + horizontal, boot, raw_gradient, &mut sample)?
        {
            p.support = material;
            clearance += (nearest - clearance) * terrain;
        }
        let anticipate = step.anticipated[i] > PLANT && clearance < 0.07;
        p.weight = (p.weight + if p.held || anticipate { 0.25 } else { -0.17 }).clamp(0., 1.);
        let amount = p.weight * p.weight * (3. - 2. * p.weight);
        let limit = span * TERRAIN_REACH * terrain;
        let mut lift = (-clearance * if clearance < 0. { 1. } else { amount })
            .clamp(-limit.max(0.075), (span * 0.60 * terrain).max(0.1));
        let previous_y = p.ankle_y.replace(world.y);
        let rising = (world.y - previous_y.unwrap_or(world.y)).max(0.);
        if swing == 0. {
            p.riser = 0.;
        } else if terrain > 0. {
            let mut riser = 0f32;
            if ground.travel.moving > 0. {
                let dir = ground.travel.direction;
                let point = world + horizontal;
                // Probe the full width of the upcoming step in travel
                // space. A toe pointing down during swing will unfold
                // before landing. Its current projection is too short.
                let range = (foot.sole[2] - foot.sole[0]).length().max(0.18 * span);
                let side = Vec3::Y.cross(dir) * foot.half_width;
                let lead = foot.sole[2].z;
                let bottom = world.y + (boot * foot.lowest(boot)).y - lateral.y.abs() - foot.margin;
                // Once past the hip, shorten the lookahead so a boot
                // about to land does not climb the *following* step.
                let extension = (point - step.root.pos - yaw * goal.hip).dot(dir).max(0.);
                for probe in 1..=6 {
                    let distance = range * probe as f32 / 3.;
                    let ahead = point + dir * (lead + distance);
                    let weight = (2.5 - (distance + extension) / range).clamp(0., 1.);
                    if weight == 0. {
                        break;
                    }
                    for pos in [ahead - side, ahead, ahead + side] {
                        if let Some(h) = sample(pos)? {
                            // Account for lift already in the animation,
                            // including the uphill motion of the root.
                            let height = h - bottom - rising * probe as f32;
                            if h - floor < span && (probe <= 3 || height > 0.12 * span) {
                                riser = riser.max(height * weight);
                            }
                        }
                    }
                }
                riser = riser.min(span * 0.55) * terrain * ground.travel.moving;
            }
            // Carry actual lift into the descent, but taper only the
            // anticipation into contact. Direct clearance always wins.
            p.riser +=
                ((riser - p.riser) * if riser > p.riser { 0.35 } else { 0.16 }).min(span * 0.06);
            p.riser = p.riser.max(lift * terrain);
            let extra = (p.riser - lift.max(0.)).max(0.);
            let landing = step.anticipated[i] * (extra / (0.25 * span)).min(1.).powi(2);
            let target = lift + extra * swing * (1. - landing);
            // Only limit the extra lift. The sole must clear the ground now.
            let budget = (0.075 * span - rising).max(0.);
            lift = target.min(p.correction.y + budget).max(lift);
        }
        // A toe leaving a ledge can see the bottom of a gap for just one
        // tick. Bound changes in the terrain offset as the boot unloads.
        // The authored swing, direct clearance and loaded steps stay free.
        if terrain > 0. && previous_y.is_some() && (!p.held || step.anticipated[i] < PLANT) {
            let previous = p.correction.y;
            let descent = if p.held || anticipate { 0.03 } else { 0.012 };
            let lower = previous - descent * span;
            let upper = previous + (0.045 * span - rising).max(0.012 * span);
            lift = lift.max(lower).min(upper.max(-clearance));
        }
        p.correction = horizontal.with_y(lift);
        goal.ankle += yaw.inverse() * p.correction;
        Ok(())
    }
}
