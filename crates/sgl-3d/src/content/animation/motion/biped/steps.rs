//! Generate one continuous performance from overlapping, contact-aligned
//! predictions. All positions during planning are local to the launch root.
// Adapted from sgl-tech 2373218 (MIT, Copyright (c) 2026 Steve Pryde).
use super::super::{MotionError, MotionFrame, MotionRoot, MotionTake, Quat, Vec3};
use super::{
    Body, Result, ease,
    gait::read_network,
    gesture::{Gesture, Noise, curve, draw},
};
use glam::Mat3;
use std::{f32::consts::PI, sync::Arc};

/// Terrain used to reserve reachable foot placements at plan time.
pub trait Terrain {
    fn height(&self, point: Vec3) -> f32;
    fn path_height(&self, point: Vec3) -> f32 {
        self.height(point)
    }
    fn guide(&self, _from: Vec3, to: Vec3) -> Vec3 {
        to
    }
    fn walkable(&self, _point: Vec3) -> bool {
        true
    }
}
impl Terrain for () {
    fn height(&self, _point: Vec3) -> f32 {
        0.
    }
}

/// Game-selected event within a sequence. Yaw is relative to the last stance.
#[derive(Clone, Copy, Default)]
pub struct Step {
    pub jump: bool,
    pub yaw: f32,
    pub prepare_jump: bool,
}

const KNOTS: usize = 21;
const CHANNELS: usize = 42;
const OUTPUTS: usize = KNOTS * CHANNELS + 4;
const LATENT: usize = 48;
const INPUTS: usize = LATENT + 8;
const PREP: usize = 20;
const RECOVER: usize = 34;
pub const JUMP_RECOVERY: usize = 18;
// Ticks spent building and absorbing horizontal speed either side of flight.
const PUSH: f32 = 10.;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Sequence {
    Steps(usize),
    Pivot,
    Jump,
    Series(usize),
}

#[derive(Clone)]
pub struct Footwork(Arc<[f32]>);

/// Positions, support anchors and velocities use the launch root's local
/// frame, except for the world-space root and terrain queries. Support is
/// left minus right. Pass the last resolved velocity as incoming and the
/// requested travel velocity separately. Rest comes from the bound animator.
pub struct Request<'a> {
    pub seed: u32,
    pub sequence: Sequence,
    pub root: MotionRoot,
    pub ground: &'a dyn Terrain,
    pub support: f32,
    pub velocity: Vec3,
    pub incoming: Vec3,
    pub body: &'a Body,
    pub entry: Option<[Vec3; 2]>,
    pub rest: (Vec3, [Quat; 22]),
}

#[derive(Clone, Copy)]
struct Stance {
    home: [Vec3; 2],
    balls: [Vec3; 2],
    yaw: f32,
}

impl Stance {
    fn center(self) -> Vec3 {
        (self.balls[0] + self.balls[1]) * 0.5
            - Quat::from_rotation_y(self.yaw) * (self.home[0] + self.home[1]) * 0.5
    }
}

struct Event {
    start: usize,
    end: usize,
    foot: Option<usize>,
    from: Stance,
    to: Stance,
    knots: [[f32; CHANNELS]; KNOTS],
    floors: [[f32; 2]; 2],
}

impl Request<'_> {
    fn world(&self, p: Vec3) -> Vec3 {
        self.root.pos + self.root.rotation() * p
    }

    // Test the space needed for the stance, including both feet. The
    // centre alone can be walkable while one foot is beyond the trail lip.
    fn room(&self, p: Vec3) -> bool {
        let h = self.ground.path_height(p);
        (0..8).all(|i| {
            let (x, z) = (i as f32 * PI / 4.).sin_cos();
            let probe = p + Vec3::new(x, 0., z) * 0.43;
            self.ground.walkable(probe) && (self.ground.height(probe) - h).abs() < 0.125
        })
    }
    // A narrow bridge can fit a turn even if there isn't room for a
    // full stride in every direction. Check both rotated soles directly.
    fn fits(&self, stance: Stance) -> bool {
        let h = self.ground.path_height(self.world(stance.center()));
        let rot = Quat::from_rotation_y(stance.yaw);
        self.body.feet.iter().enumerate().all(|(i, foot)| {
            foot.sole.iter().all(|&v| {
                [-foot.half_width, foot.half_width].into_iter().all(|x| {
                    let p = self.world(stance.balls[i] + rot * (v - foot.sole[1] + Vec3::X * x));
                    self.ground.walkable(p) && (self.ground.height(p) - h).abs() < 0.125
                })
            })
        })
    }

    fn landing(&self, from: Stance, to: Stance) -> Stance {
        let mut last = self.world(from.center());
        let turning = from.yaw != to.yaw;
        let narrow = turning || !self.room(last);
        let mut safe = from;
        for k in 1..=16 {
            let u = k as f32 / 16.;
            let point = self.world(from.center().lerp(to.center(), u));
            if self.ground.guide(last, point).distance_squared(point) > 1e-8 {
                break;
            }
            last = point;
            // Only shorten straight strides. A partial turn would move
            // the pivot and invalidate the stance for the following step.
            if k == 16 || (!turning && k % 4 == 0) {
                let candidate = Stance {
                    home: from.home,
                    balls: [0, 1].map(|i| from.balls[i].lerp(to.balls[i], u)),
                    yaw: to.yaw,
                };
                if (!narrow && !self.room(point)) || !self.fits(candidate) {
                    break;
                }
                safe = candidate;
            }
        }
        safe
    }

    fn heights(&self, stance: Stance) -> [f32; 2] {
        [0, 1].map(|i| {
            let foot = self.body.feet[i];
            let rot = Quat::from_rotation_y(stance.yaw);
            let mut top = f32::NEG_INFINITY;
            for v in foot.sole {
                for x in [-foot.half_width, 0., foot.half_width] {
                    let probe = stance.balls[i] + rot * (v - foot.sole[1] + Vec3::X * x);
                    top = top.max(self.ground.height(self.world(probe)) - probe.y);
                }
            }
            top
        })
    }
}

impl Event {
    fn duration(&self) -> f32 {
        (self.end - self.start) as f32
    }
    fn progress(&self, t: f32) -> f32 {
        ((t - self.start as f32) / self.duration()).clamp(0., 1.)
    }
    fn mid(&self) -> f32 {
        (self.start + self.end) as f32 * 0.5
    }
    fn sample(&self, t: f32, col: usize) -> Vec3 {
        let time = 5. + 10. * (t - self.start as f32) / self.duration();
        curve(&self.knots, time.clamp(0., 20.), col)
    }
    fn support(&self) -> Vec3 {
        match self.foot {
            Some(i) => self.from.balls[1 - i],
            None => self.from.balls[0].lerp(self.to.balls[1], 0.5),
        }
    }
}

impl Footwork {
    pub(super) fn load(bytes: &[u8]) -> Result<Self> {
        Ok(Self(
            read_network(bytes, b"KZF2", OUTPUTS * (LATENT + 1), INPUTS, LATENT)?.into(),
        ))
    }

    fn predict(
        &self,
        noise: &mut Noise,
        goals: [f32; 7],
        previous: Option<&Event>,
    ) -> [f32; OUTPUTS] {
        // Keep a whole sample. Favour expressive movement with a reachable
        // continuation from the previous wrist, not independent limb picks.
        let mut plan = [0.; OUTPUTS];
        let mut best = f32::NEG_INFINITY;
        for _ in 0..5 {
            let mut output = [0.; OUTPUTS];
            draw::<LATENT, INPUTS>(&self.0, noise, &goals, &mut output);
            let knots = output.as_chunks::<CHANNELS>().0;
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = -lo;
            for k in &knots[3..18] {
                let hand = Vec3::from_slice(k);
                lo = lo.min(hand);
                hi = hi.max(hand);
            }
            let cost = previous.map_or(0., |prev| {
                let before = prev.sample(prev.end as f32, 0);
                before.distance(curve(knots, 5., 0))
            });
            let score = (hi - lo).length() + hi.y + hi.z + lo.z.min(0.) - 1.6 * cost;
            if score > best {
                best = score;
                plan = output;
            }
        }
        plan
    }

    fn events(
        &self,
        select: &mut impl FnMut(usize, usize, &mut Noise) -> Step,
        req: &Request,
        lead: usize,
        entry: Stance,
        noise: &mut Noise,
    ) -> Vec<Event> {
        let mut events = Vec::new();
        let mut from = entry;
        let count = match req.sequence {
            Sequence::Steps(n) | Sequence::Series(n) => n,
            Sequence::Pivot => 2,
            Sequence::Jump => 1,
        };
        let mut foot = lead;
        let mut start = if req.sequence == Sequence::Jump {
            14
        } else {
            PREP
        };
        let sign = if lead == 0 { 1. } else { -1. };
        let scale = req.body.scale;
        let steering = req.velocity.length() > 0.3;
        for i in 0..count {
            let free = matches!(req.sequence, Sequence::Series(_));
            let custom = if free {
                select(i, foot, noise)
            } else {
                Step::default()
            };
            let jump = req.sequence == Sequence::Jump || custom.jump;
            let turn = if req.sequence == Sequence::Pivot {
                sign * PI * 0.5
            } else if jump {
                0.
            } else {
                custom.yaw
            };
            let side = if jump {
                0.
            } else if foot == 0 {
                1.
            } else {
                -1.
            };
            let angle = if steering {
                req.velocity.x.abs().atan2(req.velocity.z.abs())
            } else if free {
                noise.uniform() * 0.85
            } else {
                noise.uniform() * 1.46
            };
            let forward = if req.velocity.z < -0.3 { -1. } else { 1. };
            let close = i + 1 == count && count > 1;
            let goal = if req.sequence == Sequence::Jump {
                req.velocity * 0.45
            } else if jump {
                if steering {
                    req.velocity.normalize_or_zero() * 0.46
                } else {
                    Vec3::new(
                        (noise.uniform() - 0.5) * 0.25,
                        0.,
                        0.24 + noise.uniform() * 0.31,
                    )
                }
            } else if close || turn != 0. {
                req.body.home[foot] - req.body.home[1 - foot]
            } else {
                Vec3::new(
                    side * (0.198 + 0.26 * angle.sin()) * scale,
                    0.,
                    forward * 0.37 * angle.cos() * scale,
                )
            };
            let depth = if jump {
                1.25
            } else if free && turn == 0. {
                0.36 + noise.uniform() * 1.05
            } else {
                0.5
            };
            let reach = if jump {
                0.64
            } else {
                0.8 + noise.uniform() * 0.57
            };
            // Sample both understated and overhead gestures. Jump training
            // covers the lower, counterbalancing arcs of two-foot hops.
            let height = if jump {
                -0.28 + 0.28 * noise.uniform()
            } else {
                -0.16 + 0.52 * noise.uniform()
            };
            let output = self.predict(
                noise,
                [
                    2. * side,
                    1.6 * turn,
                    3. * goal.x,
                    3. * goal.z,
                    reach * req.body.arm_scale,
                    depth,
                    height * 4. * req.body.arm_scale,
                ],
                events.last(),
            );
            let (knots, params) = output.as_chunks::<CHANNELS>();
            let mut path = [[0.; CHANNELS]; KNOTS];
            for (k, row) in path.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = 0.25
                        * (knots[k.saturating_sub(1)][j]
                            + 2. * knots[k][j]
                            + knots[(k + 1).min(20)][j]);
                }
            }
            let yaw = from.yaw
                + if turn != 0. && free {
                    params[1].clamp(-1.55, 1.55)
                } else {
                    turn
                };
            let rot = Quat::from_rotation_y(yaw);
            let predicted = Vec3::new(params[2], 0., params[3]);
            let mut to = from;
            to.yaw = yaw;
            let ticks = if jump {
                let flight = (params[0] * 1.40).round().clamp(22., 33.);
                let displacement = if req.sequence == Sequence::Jump {
                    // Player jumps inherit the requested direction and pace.
                    // Keep stationary jumps over their takeoff footprint.
                    req.velocity * ((flight + PUSH) / 60.)
                } else {
                    predicted.lerp(goal, 0.2).clamp_length_max(0.58)
                };
                let center = from.center() + rot * displacement;
                to.balls = req.body.home.map(|p| center + rot * p);
                flight
            } else {
                let span = if close || req.sequence == Sequence::Pivot {
                    goal
                } else {
                    let v = predicted.lerp(goal, 0.22);
                    Vec3::new(
                        side * (v.x * side).clamp(0.17 * scale, 0.48 * scale),
                        0.,
                        v.z.clamp(-0.4 * scale, 0.46 * scale),
                    )
                };
                to.balls[foot] = from.balls[1 - foot] + rot * span;
                (params[0] + 3.)
                    .round()
                    .clamp(if turn == 0. { 23. } else { 25. }, 39.)
            };
            to = req.landing(from, to);
            if turn != 0. && to.yaw == from.yaw && free {
                // Try a compact turn around the same support point.
                to.yaw = yaw;
                to.balls[foot] =
                    from.balls[1 - foot] + rot * (req.body.home[foot] - req.body.home[1 - foot]);
                to = req.landing(from, to);
            }
            let end = start + ticks as usize;
            events.push(Event {
                start,
                end,
                foot: (!jump).then_some(foot),
                from,
                to,
                knots: path,
                floors: if jump {
                    [req.heights(from), req.heights(to)]
                } else {
                    [[0.; 2]; 2]
                },
            });
            from = to;
            if !jump {
                foot = 1 - foot;
            }
            start = end
                + if jump || (custom.prepare_jump) {
                    23
                } else if turn != 0. {
                    5
                } else {
                    8
                };
        }
        events
    }

    /// Plan a requested step count, a half-turn or a jump in launch-local space.
    pub fn plan(&self, req: Request<'_>) -> Result<(MotionTake, Vec<Gesture>)> {
        if matches!(req.sequence, Sequence::Series(_)) {
            return Err(MotionError::InvalidInput);
        }
        self.plan_series(|_, _, _| Step::default(), req)
    }

    /// For a series ask the game to choose each step, pivot or jump in turn.
    pub fn plan_series(
        &self,
        mut select: impl FnMut(usize, usize, &mut Noise) -> Step,
        req: Request<'_>,
    ) -> Result<(MotionTake, Vec<Gesture>)> {
        if !req.velocity.is_finite()
            || !req.incoming.is_finite()
            || !req.root.finite()
            || matches!(req.sequence, Sequence::Steps(0) | Sequence::Series(0))
        {
            return Err(MotionError::InvalidInput);
        }
        let mut noise = Noise::new(req.seed);
        noise.uniform();
        let lead = if req.velocity.x.abs() > 0.25 {
            usize::from(req.velocity.x < 0.)
        } else if req.support.abs() > 0.42 {
            usize::from(req.support > 0.)
        } else {
            usize::from(noise.uniform() < 0.5)
        };
        // Keep draws aligned with the movement training replay.
        if !matches!(req.sequence, Sequence::Series(_)) {
            noise.uniform();
        }
        if req.sequence == Sequence::Jump {
            noise.uniform();
        }
        // Finish an open stride before shifting onto the next support.
        let mut entry = Stance {
            home: req.body.home,
            balls: req.body.home,
            yaw: 0.,
        };
        let mut arriving = None;
        let incoming = req.incoming.clamp_length_max(3.5);
        if let Some(balls) = req.entry {
            let offsets = [0, 1].map(|i| (balls[i] - req.body.home[i]).with_y(0.));
            if offsets.iter().any(|d| d.length() > 0.07) || incoming.length() > 0.35 {
                let free = if req.support.abs() > 0.25 {
                    usize::from(req.support > 0.)
                } else {
                    usize::from(offsets[1].length() > offsets[0].length())
                };
                arriving = Some(free);
                entry.balls[1 - free] += offsets[1 - free].clamp_length_max(0.18);
                let mut braking = entry;
                let advance = (incoming * 0.18).clamp_length_max(0.30);
                braking.balls[free] += advance;
                // Keep the closing boot on its own side of the pinned leg.
                let sign = if free == 0 { 1. } else { -1. };
                let pin = entry.balls[1 - free].x;
                braking.balls[free].x = pin
                    + sign
                        * ((braking.balls[free].x - pin) * sign)
                            .clamp(0.17 * req.body.scale, 0.44 * req.body.scale);
                entry = req.landing(entry, braking);
            }
        }
        let mut events = self.events(&mut select, &req, lead, entry, &mut noise);
        if req.sequence == Sequence::Pivot && events[1].to.yaw.abs() < PI {
            noise.uniform();
            let other = self.events(&mut select, &req, 1 - lead, entry, &mut noise);
            if other[1].to.yaw.abs() > events[1].to.yaw.abs() {
                events = other;
            }
        }
        let Some(last) = events.last() else {
            return Err(MotionError::InvalidInput);
        };
        let single_jump = req.sequence == Sequence::Jump;
        let prep_ticks = events[0].start;
        let end = last.end + if single_jump { JUMP_RECOVERY } else { RECOVER };
        let mut frames = Vec::with_capacity(end + 1);
        let mut rotations = Vec::with_capacity((end + 1) * 22);
        let mut gestures = Vec::with_capacity(end + 1);
        let (rest, base) = req.rest;
        let scale = req.body.scale;
        for frame in 0..=end {
            let t = frame as f32;
            // Blend overlapping context on either side of the support
            // exchange. Keep the individual foot contacts outside the blend.
            let k = events.partition_point(|e| e.mid() < t);
            let a = &events[k.saturating_sub(1)];
            let b = &events[k.min(events.len() - 1)];
            let mix = if a.mid() == b.mid() {
                0.
            } else {
                ease(a.mid(), b.mid(), t)
            };
            let v = |col| a.sample(t, col).lerp(b.sample(t, col), mix);
            // Keep the entire compression curve, including both sides of a
            // jump, in the same event.
            let cut = if a.foot.is_none() {
                b.start as f32 - 1.
            } else if b.foot.is_none() {
                a.end as f32 + 1.
            } else {
                (a.end + b.start) as f32 * 0.5
            };
            let event = if t < cut { a } else { b };
            let u = event.progress(t);
            let s = u * u * u * (10. + u * (6. * u - 15.));
            let swing = 16. * (u * (1. - u)).powi(2);
            let jump = event.foot.is_none();
            let flight = jump && u > 0. && u < 1.;
            let delta_yaw = event.to.yaw - event.from.yaw;
            let yaw = event.from.yaw + delta_yaw * ease(0., 1., u);
            let rot = Quat::from_rotation_y(yaw);
            let inv = rot.inverse();
            // Overlap the centre's travel across double support. There is
            // no stop at each plant and no reset between turns.
            let mut root = a.from.center() - entry.center() * (1. - ease(0., prep_ticks as f32, t));
            // Hermite entry tangent preserves the last actual gait velocity,
            // even when the player has already released the movement key.
            let phase = (t / prep_ticks as f32).min(1.);
            root += incoming * (t / 60.) * (1. - phase).powi(2);
            let mut turn = 0.;
            for e in &events[k.saturating_sub(1)..(k + 1).min(events.len())] {
                let angle = e.to.yaw - e.from.yaw;
                turn += angle
                    * (ease(-0.28, 0.78, (t - e.start as f32) / e.duration())
                        - ease(0., 1., e.progress(t)));
                let pad = if e.foot.is_none() { 12. } else { 10. };
                let rate = if single_jump {
                    // Constant horizontal velocity while unsupported. The
                    // launch and landing ramps integrate to one PUSH interval.
                    let x = t - e.start as f32;
                    let span = e.duration() + PUSH;
                    let ramp = |d: f32| (d + PUSH).max(0.).powi(2) / (2. * PUSH);
                    if x < 0. {
                        ramp(x) / span
                    } else if x > e.duration() {
                        1. - ramp(e.duration() - x) / span
                    } else {
                        (x + PUSH * 0.5) / span
                    }
                } else {
                    ease(e.start as f32 - pad, e.end as f32 + pad, t)
                };
                root += (e.to.center() - e.from.center()) * rate;
            }

            let weight = ease(0., 25., t) * ease(end as f32, last.end as f32, t);
            let arm = if single_jump {
                // Finish the reach as both soles take weight. A running
                // landing can hand the next step straight to the gait.
                ease(1., 19., t) * ease(5., -9., t - last.end as f32)
            } else {
                ease(1., 27., t) * ease(end as f32 - 1., last.end as f32 + 3., t)
            };
            let ahead = a.sample(t + 6., 0).lerp(b.sample(t + 6., 0), mix);
            let mut gesture = Gesture {
                weight: arm,
                hand: v(0),
                ahead,
                elbow: v(3),
                chest: v(6),
                wrist: v(9),
                right_hand: v(12),
            };
            gesture.chest.x += 0.10;
            gesture.chest.y += 0.57 * turn;
            gestures.push(gesture);
            let mut pose = base;
            let pelvis = (v(18) + Vec3::Y * turn * 0.36)
                .clamp(Vec3::new(-0.25, -0.4, -0.15), Vec3::new(0.32, 0.4, 0.15));
            pose[0] = base[0].slerp(Quat::from_scaled_axis(pelvis), weight);
            let head = (v(21) - Vec3::new(0.49, 0., 0.)).clamp_length_max(0.36);
            pose[4] = Quat::from_scaled_axis(head * (0.48 * weight)) * base[4];
            let mut boots = [Vec3::ZERO; 2];
            let mut shoes = [Quat::IDENTITY; 2];
            let mut contacts = [1.; 2];
            let mut hip = rest;
            let raw = v(15);
            let load = ease(0., PREP as f32, t) * ease(end as f32, last.end as f32, t);
            let anchor = if single_jump {
                Vec3::ZERO
            } else {
                inv * (a.support().lerp(b.support(), mix) - root)
            };
            let dx = raw.x.clamp(-0.08, 0.08) * 0.46 - anchor.x;
            hip.x += (anchor.x + 0.052 * (dx / 0.052).tanh() - rest.x) * load;
            hip.z += ((raw.z - 0.06) * 0.56).clamp(-0.067, 0.067) * weight;
            hip.y += ((raw.y - (req.body.hip_height - 0.016)) * 1.17)
                .clamp(-0.19 * scale, 0.018 * scale)
                * weight;
            let mut rise = 0.;
            let mut floor = [0.; 2];
            if jump {
                let dt = (t - event.start as f32).max(event.end as f32 - t) - event.duration();
                let prep = ease(22., 7., dt);
                let speed = 4.905 * event.duration() / 60.;
                // Interpolate the two actual support planes during flight.
                // The walking solver releases its accumulated corrections
                // at takeoff, so give the jump the same height on both sides.
                let ground = req.ground.path_height(req.world(root));
                for (i, y) in floor.iter_mut().enumerate() {
                    let start = event.floors[0][i];
                    let finish = event.floors[1][i];
                    *y = ((start + (finish - start) * u - ground).clamp(-0.11, 0.11)
                        + req.body.feet[i].margin)
                        * prep;
                }
                // Continue the vertical velocity into the loading and
                // landing bends. Gravity governs the unsupported interval.
                rise = 0.5 * 9.81 * (event.duration() / 60.).powi(2) * u * (1. - u);
                let compression = 0.5 * speed * 0.165;
                let down = 1. - (1. - (dt / 9.9).clamp(0., 1.)).powi(2);
                hip.y += (req.body.hip_height - 0.043 * scale + rise - compression * down - hip.y)
                    * prep
                    + floor[0].min(floor[1]);
                hip.z += prep * (0.04 - 0.08 * u);
            }
            for i in 0..2 {
                let j = 24 + 9 * i;
                let free = jump || event.foot == Some(i);
                let foot = event.sample(t, j);
                let angle = event.sample(t, j + 3);
                let mut ball = event.from.balls[i];
                let mut pitch = 0.;
                let mut twist = 0.;
                let mut lift = 0.;
                if jump {
                    let d = (t - event.start as f32).max(event.end as f32 - t) - event.duration();
                    let toe = ease(8., 0., d);
                    pitch = toe * (0.22 + 0.22 * (angle.x * 2.).tanh());
                    contacts[i] = ease(0., 5., d);
                    lift += floor[i];
                    twist = 0.18 * angle.y.tanh() * swing;
                    lift += rise + (foot.y * 0.94).clamp(0., 0.16) * swing;
                    ball = ball.lerp(event.to.balls[i], if single_jump { u } else { s });
                    // Preserve the recorded stagger of the knees in flight.
                    ball += rot * Vec3::Z * (foot.z * 0.9).clamp(-0.11, 0.11) * swing;
                } else if free {
                    // Move in the turning support frame so a large pivot
                    // takes the free boot around the stance leg.
                    let pin = event.from.balls[1 - i];
                    let from = Quat::from_rotation_y(-event.from.yaw) * (ball - pin);
                    let to = Quat::from_rotation_y(-event.to.yaw) * (event.to.balls[i] - pin);
                    let path =
                        event.sample(event.end as f32, j) - event.sample(event.start as f32, j);
                    let arc = (foot - event.sample(event.start as f32, j) - path * s)
                        .with_y(0.)
                        .clamp_length_max(0.05);
                    ball = pin + rot * (from.lerp(to, s) + arc * swing);
                    pitch = 0.55 * (angle.x * 1.6).tanh() * swing;
                    twist = 0.32 * (angle.y * 2.).tanh() * swing;
                    lift =
                        (0.037 * scale + 0.115 * scale * (foot.y * 9.).tanh()).max(0.035) * swing;
                    contacts[i] = 1. - ease(0., 0.16, u) * ease(1., 0.84, u);
                } else if delta_yaw != 0. {
                    pitch = 0.21 * delta_yaw.abs() * swing;
                }
                if arriving == Some(i) && frame < prep_ticks {
                    if let Some(balls) = req.entry {
                        ball = balls[i].with_y(0.).lerp(ball, ease(0.12, 0.89, phase));
                    }
                    let release = if req.support.abs() > 0.42 {
                        1.
                    } else {
                        ease(0.22, 0.36, phase)
                    };
                    contacts[i] = 1. - release * ease(0.95, 0.73, phase);
                    lift += 0.09 * scale * (4. * phase * (1. - phase)).powf(1.35);
                }
                let shoe = Quat::from_rotation_y(twist) * Quat::from_rotation_x(pitch);
                let low = req.body.feet[i]
                    .sole
                    .iter()
                    .map(|&p| (shoe * p).y)
                    .fold(f32::INFINITY, f32::min);
                let mut ankle = inv * (ball - root) - shoe * req.body.feet[i].sole[1];
                ankle.y = lift - low;
                boots[i] = ankle;
                shoes[i] = shoe * req.body.feet[i].ankle_from_shoe.inverse();
            }
            // Leave flexion at both knees even when the generated stride
            // was captured on a taller person.
            let lengths = |j: usize| req.body.offsets[j];
            for (i, j) in [14, 18].into_iter().enumerate() {
                let offset = pose[0] * lengths(j);
                let flat = (boots[i] - hip - offset).with_y(0.).length_squared();
                let reach = (lengths(j + 1).length() + lengths(j + 2).length()) * 0.986;
                let ceiling = boots[i].y - offset.y + (reach * reach - flat).max(0.).sqrt();
                // Soft minimum starts bending before the leg hits full extension.
                let margin = (0.042 - (hip.y - ceiling).abs()).max(0.);
                hip.y = hip.y.min(ceiling) - margin * margin / (4. * 0.042);
            }
            for (i, j) in [14, 18].into_iter().enumerate() {
                let from = hip + pose[0] * lengths(j);
                let pole = Vec3::Z * 0.16 + v(30 + 9 * i).clamp_length_max(0.13) * weight;
                let [thigh, shin] = bend(
                    boots[i] - from,
                    lengths(j + 1),
                    lengths(j + 2),
                    pole,
                    req.body.bind[j],
                    req.body.bind[j + 1],
                );
                pose[j] = pose[0].inverse() * thigh;
                pose[j + 1] = thigh.inverse() * shin;
                pose[j + 2] = shin.inverse() * shoes[i];
                pose[j + 3] = req.body.toe[i];
            }
            // Enter and leave on the locomotion network's relaxed pose.
            // SGL keeps the world anchors while this local offset fades.
            let legs = ease(0., if single_jump { 9. } else { 16. }, t)
                * ease(end as f32, last.end as f32 + 3., t);
            hip = rest.lerp(hip, legs);
            for j in 14..22 {
                pose[j] = base[j].slerp(pose[j], legs);
            }
            rotations.extend(pose);
            frames.push(MotionFrame {
                root: MotionRoot { pos: root, yaw },
                hip,
                contacts: (!flight).then_some(contacts),
            });
        }
        Ok((MotionTake::new(&frames, &rotations)?, gestures))
    }
}

// Analytic two-bone solve in the predicted knee plane. Preserve the rig's
// own bone lengths and derive ankle orientation independently of the shin.
fn bend(target: Vec3, upper: Vec3, lower: Vec3, pole: Vec3, thigh: Quat, shin: Quat) -> [Quat; 2] {
    let axis = target.normalize();
    let d = target.length();
    let a = upper.length();
    let along = (a * a - lower.length_squared() + d * d) / (2. * d);
    let across = axis.cross(pole).normalize_or(Vec3::NEG_X);
    let knee = axis * along + across.cross(axis) * (a * a - along * along).max(0.).sqrt();
    let orient = |segment: Vec3, bind: Vec3, rest: Quat| {
        let y = -segment.normalize();
        // Preserve twist around the long axis. If the bind has only
        // sagittal pitch, the shortest arc already carries the lateral axis.
        let frame = Quat::from_mat3(&Mat3::from_cols(-across, y, (-across).cross(y)));
        if (rest * Vec3::X).distance_squared(Vec3::X) < 1e-10 && (rest * Vec3::Y).y > 0. {
            frame * Quat::from_rotation_arc(bind.normalize(), Vec3::NEG_Y)
        } else {
            frame * Quat::from_rotation_arc((rest * bind).normalize(), Vec3::NEG_Y) * rest
        }
    };
    [
        orient(knee, upper, thigh),
        orient(target - knee, lower, shin),
    ]
}
