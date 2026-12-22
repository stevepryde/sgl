//! Caller-driven 60 Hz player or NPC. One intent, one animator, one resolved root.
//! Control timing adapted from sgl-tech b3267c7 (Steve Pryde, MIT).
use super::super::{
    CharacterAnimator, CharacterHooks, DT, IkWorkspace, MotionAdaptation, MotionError,
    MotionIntent, MotionLean, MotionRoot, MotionSource, MotionStep, MotionWarpTarget, Pose, Rig,
    Vec3,
};
use super::{
    ActionBuffer, Actions, Body, Carry, CarryInput, Crouch, Equipment, Footwork, Gesture, Hand,
    Handoff, IdleOffset, Model, NaturalMotion, Request, Result, Sequence, StairClearance, Terrain,
    ease,
};
use crate::animation::{LookAtBone, Wrap};

#[derive(Clone, Copy)]
enum Command {
    Action(usize, Option<MotionRoot>),
    Feet(Sequence),
}

/// Optional layers for generated gait. Disable those already supplied
/// by the character animation or the game's own constraints.
#[derive(Clone, Copy, Debug)]
pub struct NaturalLayers {
    pub counter_swing: bool,
    pub smooth_arms: bool,
    pub balance: bool,
    pub gaze: bool,
    pub stairs: bool,
}
impl Default for NaturalLayers {
    fn default() -> Self {
        Self {
            counter_swing: true,
            smooth_arms: true,
            balance: true,
            gaze: true,
            stairs: true,
        }
    }
}

/// Per-actor controls. Movement, facing and crouch persist until changed.
/// Actions are one-shot requests. Reset when teleporting or restarting.
pub struct Controller {
    actor: CharacterAnimator,
    intent: MotionIntent,
    root: MotionRoot,
    velocity: Vec3,
    direction: Vec3,
    speed: f32,
    facing: Option<f32>,
    held: bool,
    crouch: Crouch,
    tick: u64,
    support: f32,
    steps: Option<Footwork>,
    pending: ActionBuffer<Command>,
    active: Option<Command>,
    entry: Vec3,
    releasing: bool,
    release: f32,
    layers: Layers,
}

struct Layers {
    body: Body,
    ik: IkWorkspace,
    lean: MotionLean,
    natural: NaturalMotion,
    enabled: NaturalLayers,
    actions: Option<Actions>,
    steps: Vec<Gesture>,
    reach: Option<Gesture>,
    gaze: [LookAtBone; 2],
    equipment: Option<Equipment>,
    carry: Carry,
    idle: Option<(usize, IdleOffset)>,
    reference: Pose,
}

impl Controller {
    pub fn new(model: &Model, rig: &Rig, root: MotionRoot) -> Result<Self> {
        if !root.finite() {
            return Err(MotionError::InvalidInput);
        }
        let (mut actor, body) = model.bind(rig)?;
        actor.set_adaptation(MotionAdaptation {
            terrain: 1.,
            stride: 0.8,
            orientation: 0.8,
            slope: 1.,
        });
        let gaze = [4, 5].map(|i| LookAtBone {
            node: body.joints[i],
            weight: if i == 4 { 0.28 } else { 0.52 },
            forward_local: body.bind[i].inverse() * Vec3::Z,
            up_local: body.bind[i].inverse() * Vec3::Y,
            max_yaw: 0.58,
            max_pitch: 0.34,
        });
        Ok(Self {
            actor,
            intent: MotionIntent::new(root.yaw),
            root,
            velocity: Vec3::ZERO,
            direction: Vec3::ZERO,
            speed: 0.,
            facing: None,
            held: false,
            crouch: Crouch::default(),
            tick: 0,
            support: 0.,
            steps: model.footwork(),
            pending: ActionBuffer::default(),
            active: None,
            entry: Vec3::ZERO,
            releasing: false,
            release: 0.,
            layers: Layers {
                body,
                ik: IkWorkspace::default(),
                lean: MotionLean::new(),
                natural: NaturalMotion::default(),
                enabled: NaturalLayers::default(),
                actions: model.actions(rig)?,
                steps: vec![],
                reach: None,
                gaze,
                equipment: None,
                carry: Carry::default(),
                idle: None,
                reference: Pose::rest(rig),
            },
        })
    }

    pub fn reset(&mut self, root: MotionRoot) {
        self.actor.reset();
        self.root = root;
        self.intent.reset(root.yaw);
        self.tick = 0;
        self.velocity = Vec3::ZERO;
        self.support = 0.;
        self.direction = Vec3::ZERO;
        self.speed = 0.;
        self.facing = None;
        self.held = false;
        self.crouch = Crouch::default();
        self.pending = ActionBuffer::default();
        self.active = None;
        self.entry = Vec3::ZERO;
        self.release = 0.;
        self.releasing = false;
        let l = &mut self.layers;
        l.natural.reset();
        l.lean.reset();
        l.carry = Carry::default();
        l.steps.clear();
        l.reach = None;
    }

    pub fn pose(&self) -> &Pose {
        self.actor.pose()
    }
    pub fn root(&self) -> MotionRoot {
        self.root
    }
    pub fn body(&self) -> &Body {
        &self.layers.body
    }

    /// Select a character-specific breathing and grip reference. None uses rest.
    pub fn set_idle(&mut self, rig: &Rig, clip: Option<usize>) -> Result<()> {
        let l = &mut self.layers;
        if let Some(i) = clip {
            let clip = rig.clips.get(i).ok_or(MotionError::InvalidRig)?;
            l.reference.sample(rig, clip, 0., Wrap::Loop);
            l.idle = Some((i, IdleOffset::new(&l.body, &l.reference)));
        } else {
            l.reference.set_rest(rig);
            l.idle = None;
        }
        Ok(())
    }
    pub fn set_layers(&mut self, layers: NaturalLayers) {
        self.layers.natural.reset();
        self.layers.enabled = layers;
    }
    pub fn equip(&mut self, item: Option<Equipment>) {
        self.layers.equipment = item;
        self.layers.carry = Carry::default();
        self.layers.natural.release_arms();
    }
    /// Optional one-handed reach sampled from the gesture planner. Clear to release.
    pub fn set_gesture(&mut self, gesture: Option<Gesture>) {
        self.layers.reach = gesture;
    }
    /// World direction, metres per second. Zero direction brakes.
    pub fn move_towards(&mut self, direction: Vec3, speed: f32) {
        self.direction = direction.with_y(0.).normalize_or_zero();
        self.speed = if speed.is_finite() { speed.max(0.) } else { 0. };
    }
    /// World yaw in radians while strafing. None faces travel.
    pub fn face(&mut self, yaw: Option<f32>) {
        self.facing = yaw;
    }
    pub fn set_crouch(&mut self, held: bool) {
        self.held = held;
    }

    fn queue(&mut self, cmd: Command) {
        let sequence = matches!(self.active, Some(Command::Feet(Sequence::Steps(_))));
        self.pending.push(cmd, self.tick as f64 / 60., sequence);
        self.releasing |= sequence;
    }
    pub fn jump(&mut self) -> Result<()> {
        self.footwork(Sequence::Jump)
    }
    pub fn pivot(&mut self) -> Result<()> {
        self.footwork(Sequence::Pivot)
    }
    pub fn steps(&mut self, count: usize) -> Result<()> {
        self.footwork(Sequence::Steps(count))
    }
    fn footwork(&mut self, sequence: Sequence) -> Result<()> {
        if self.steps.is_none() || matches!(sequence, Sequence::Steps(0)) {
            return Err(MotionError::InvalidInput);
        }
        self.queue(Command::Feet(sequence));
        Ok(())
    }
    pub fn perform(&mut self, name: &str) -> Result<()> {
        self.perform_at(name, None)
    }
    /// Supply a target for an action with a trained warp window.
    pub fn perform_at(&mut self, name: &str, target: Option<MotionRoot>) -> Result<()> {
        let actions = self
            .layers
            .actions
            .as_ref()
            .ok_or(MotionError::InvalidInput)?;
        let i = actions.index(name)?;
        if target.is_some_and(|t| !t.finite() || !actions.warpable(i)) {
            return Err(MotionError::InvalidInput);
        }
        self.queue(Command::Action(i, target));
        Ok(())
    }
    pub fn busy(&self) -> bool {
        self.active.is_some() || self.pending.pending()
    }
    pub fn tick(&mut self, rig: &Rig, terrain: &dyn Terrain) -> Result<MotionStep> {
        let result = self.advance(rig, terrain);
        if result.is_err() {
            self.reset(self.root);
        }
        result
    }
    fn advance(&mut self, rig: &Rig, terrain: &dyn Terrain) -> Result<MotionStep> {
        let time = self.tick as f64 / 60.;
        let root = self.root;
        let speed = if self.held {
            self.speed.min(0.48 * self.layers.body.scale)
        } else {
            self.speed
        };
        let moving = self.direction != Vec3::ZERO && speed > 0.;
        let path = self.intent.update(root, self.direction, speed, self.facing);
        let local = root.rotation().inverse() * self.intent.velocity();
        let l = &mut self.layers;
        if let Some(cmd) = self.pending.poll(time, self.active.is_some()) {
            let take = match cmd {
                Command::Action(i, _) => {
                    let context = [
                        (local.length() / 1.2 - 1.).clamp(-1., 1.),
                        local.x.clamp(-1., 1.),
                        self.support,
                    ];
                    l.actions.as_mut().unwrap().plan_index(i, context)?
                }
                Command::Feet(sequence) => {
                    let entry = if self.tick == 0 {
                        None
                    } else {
                        Some(l.body.anchors(rig, self.actor.pose(), &mut l.ik)?)
                    };
                    let (take, gestures) = self.steps.as_ref().unwrap().plan(Request {
                        seed: self.tick as u32,
                        sequence,
                        root,
                        ground: terrain,
                        support: self.support,
                        velocity: root.rotation().inverse() * (self.direction * speed),
                        incoming: root.rotation().inverse() * self.velocity,
                        body: &l.body,
                        entry,
                        rest: self.actor.relaxed_pose().unwrap(),
                    })?;
                    l.steps = gestures;
                    take
                }
            };
            self.actor.play(&take)?;
            self.active = Some(cmd);
            self.entry = self.direction;
        }
        if matches!(self.active, Some(Command::Feet(Sequence::Steps(_)))) {
            self.releasing |= self.entry.distance_squared(self.direction) > 0.01 || self.held;
            if self.releasing {
                self.release = (self.release + 1. / 9.).min(1.);
            }
        }
        let crouch = self.crouch.update(self.held, self.active.is_some());
        let mut hooks = Evaluation {
            l,
            terrain,
            stairs: StairClearance::default(),
            gesture: None,
            time: time as f32,
            speed: local.length(),
            crouch,
            active: self.active,
            release: self.release,
        };
        let mut step = self.actor.tick(rig, root, path, &mut hooks)?;
        self.velocity = (step.root.pos - root.pos).with_y(0.) / DT;
        self.support = step.contacts.map_or(0., |[a, b]| a - b);
        if let Some(active) = self.active {
            let exit = match active {
                Command::Action(i, _) => {
                    let a = l.actions.as_ref().unwrap();
                    Handoff::Action {
                        exit: a.exit_index(i),
                        wait_for: None,
                    }
                }
                Command::Feet(sequence) => Handoff::Footwork {
                    frames: l.steps.len(),
                    jump: sequence == Sequence::Jump,
                    released: self.release >= 1.,
                },
            };
            if exit.finish(
                &mut self.actor,
                root,
                &mut step,
                moving,
                self.pending.pending(),
            ) {
                if !moving && self.facing.is_none() {
                    self.intent.reset(step.root.yaw);
                }
                self.active = None;
                l.steps.clear();
                self.release = 0.;
                self.releasing = false;
            }
        }
        self.tick += 1;
        self.root = step.root;
        Ok(step)
    }
}

struct Evaluation<'a> {
    l: &'a mut Layers,
    terrain: &'a dyn Terrain,
    stairs: StairClearance,
    gesture: Option<Gesture>,
    time: f32,
    speed: f32,
    crouch: f32,
    active: Option<Command>,
    release: f32,
}
impl CharacterHooks for Evaluation<'_> {
    fn path_height(&mut self, p: Vec3) -> f32 {
        self.terrain.path_height(p)
    }
    fn warp_target(&mut self, _: MotionRoot, _: usize) -> Option<MotionWarpTarget> {
        if let Some(Command::Action(_, Some(root))) = self.active {
            Some(MotionWarpTarget { root })
        } else {
            None
        }
    }
    fn resolve(&mut self, previous: MotionRoot, step: &MotionStep) -> MotionRoot {
        let mut root = step.root;
        root.pos = self.terrain.guide(previous.pos, root.pos);
        // Gait and footwork carry elevation at the hips. A named take or
        // its warp can move the root vertically. Only guide may constrain it.
        if !matches!(self.active, Some(Command::Action(..))) {
            root.pos.y = self.terrain.path_height(root.pos);
        }
        if step.source == MotionSource::Generated {
            if self.l.enabled.stairs {
                self.stairs =
                    StairClearance::new(&self.l.body, previous, root, step.contacts, |p| {
                        self.terrain.path_height(p)
                    });
            }
            self.l.lean.advance(previous, root);
        } else {
            self.l.lean.reset();
        }
        root
    }
    fn floor_height(&mut self, foot: usize, p: Vec3) -> Option<f32> {
        self.stairs
            .height(foot, p, |p| Some(self.terrain.height(p)))
    }

    fn layers(&mut self, rig: &Rig, pose: &mut Pose, step: &MotionStep) {
        let l = &mut self.l;
        let b = &l.body;
        if let Some((clip, _)) = &l.idle {
            l.reference
                .sample(rig, &rig.clips[*clip], self.time, Wrap::Loop);
        }
        let gait = step.source == MotionSource::Generated;
        if gait {
            l.lean.apply(pose, b.joints[1], 0.6);
            l.lean.apply(pose, b.joints[2], 0.4);
            for hand in [Hand::Left, Hand::Right] {
                if l.equipment.is_none_or(|e| e.hand != hand) {
                    if l.enabled.counter_swing {
                        NaturalMotion::counter_swing(
                            b,
                            &mut l.ik,
                            rig,
                            pose,
                            hand,
                            ease(0.05, 0.9, self.speed),
                        );
                    }
                    if l.enabled.smooth_arms {
                        l.natural.smooth_arm(b, pose, hand);
                    }
                }
            }
        } else if l.steps.is_empty() {
            l.natural.release_arms();
        }
        let gesture = match step.source {
            MotionSource::Action { frame, .. } => l.steps.get(frame).copied(),
            _ => l.reach,
        };
        let standing =
            gait && self.speed < 0.12 && step.contacts.is_some_and(|[a, b]| a.min(b) > 0.86);

        let hand = l.equipment.map_or(Hand::Left, |e| e.hand.other());
        let gesture = gesture.map(|mut g| {
            g.weight *= 1. - self.release;
            if hand == Hand::Right {
                g.hand.x *= -1.;
                g.right_hand.x *= -1.;
                g.ahead.x *= -1.;
                g.elbow.x *= -1.;
                g.chest *= Vec3::new(1., -1., -1.);
                g.wrist *= Vec3::new(1., -1., -1.);
            }
            g
        });
        self.gesture = gesture;
        if l.enabled.balance {
            l.natural
                .balance(b, &mut l.ik, rig, pose, gesture, standing);
        }
        if let Some(g) = gesture {
            b.reach(&mut l.ik, rig, pose, hand, g, |_, _, _, mut p| {
                p.z = p.z.max(0.11 * b.arm_scale);
                p
            });
            if !gait && l.enabled.smooth_arms {
                l.natural.smooth_arm(b, pose, hand);
            }
        }
        if gait && let Some((_, idle)) = &l.idle {
            idle.apply(
                pose,
                &l.reference,
                (1. - ease(0., 0.6, self.speed)) * (1. - gesture.map_or(0., |g| g.weight)),
            );
        }
        if let MotionSource::Action { frame, .. } = step.source
            && let Some(Command::Action(..)) = self.active
        {
            l.actions.as_ref().unwrap().apply_details(pose, frame);
        }
        b.crouch(&mut l.ik, rig, pose, self.crouch, self.speed);
    }
    fn secondary(&mut self, rig: &Rig, pose: &mut Pose, previous: MotionRoot, step: &MotionStep) {
        let l = &mut self.l;
        let gait = step.source == MotionSource::Generated;
        if l.enabled.gaze {
            let lead = l.natural.gaze_lead(previous, step.root);
            if gait {
                let target = Vec3::new(
                    lead * 3.,
                    l.body.hip_height + 0.52 * l.body.scale - 0.22 * self.crouch,
                    3.,
                );
                pose.solve_look_at(rig, &l.gaze, target, 1., &mut l.ik);
            }
            l.natural
                .stabilize_head(&l.body, &mut l.ik, rig, pose, f32::from(gait));
        }
        if let Some(item) = l.equipment {
            let grip = match (self.active, step.source) {
                (Some(Command::Action(..)), MotionSource::Action { frame, .. }) => {
                    l.actions.as_ref().and_then(|a| a.grip(frame))
                }
                _ => None,
            };
            l.carry.solve(
                &l.body,
                &mut l.ik,
                rig,
                pose,
                &l.reference,
                CarryInput {
                    item,
                    run: self.speed / 2.4,
                    follow: 0.,
                    momentum: f32::from(gait || !l.steps.is_empty()),
                    grip,
                    gesture: self.gesture,
                    stepping: !l.steps.is_empty(),
                },
            );
        }
    }
}
