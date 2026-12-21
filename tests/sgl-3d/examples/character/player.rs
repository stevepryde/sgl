//! Input, gameplay decisions and the terrace. CharacterAnimator owns both
//! the locomotion and the action samples, including every transition.
use super::{
    actions::{Action, Fists, Library, Wave},
    kaze::*,
};
use sgl_3d::{animation::*, deformation::Rig, glam::Vec3};

pub const LIP: f32 = 5.5;
pub const HEIGHT: f32 = 0.9;
pub const WIDTH: f32 = 8.;
pub const END: f32 = 14.;
const REACH: f32 = 0.55;

#[derive(Default, Clone, Copy)]
pub struct Input {
    pub direction: Vec3,
    pub run: bool,
    pub strafe: bool,
    pub turn: f32,
    pub crouch: bool,
    pub action: Option<Action>,
    pub wave: bool,
}

pub const DEMO_TICKS: usize = 2100;

pub struct Player {
    pub rig: Rig,
    pub root: MotionRoot,
    pub tick: usize,
    pub camera: Vec3,
    pub animator: CharacterAnimator,
    path: Vec<MotionRoot>,
    library: Library,
    world: World,
    intent: MotionIntent,
    velocity: Vec3,
}

impl Player {
    pub fn new(mut rig: Rig, replay: bool) -> Result<Self> {
        let kaze = Kaze::new(&mut rig)?;
        let path = if replay { recording() } else { Vec::new() };
        let root = path.first().copied().unwrap_or_default();
        let library = Library::load()?;
        let mut animator =
            CharacterAnimator::new(&library.neutral, &rig, &kaze.bones, kaze.feet())?;
        if !replay {
            let model = MotionTransitionModel::from_bytes(&std::fs::read(super::asset(
                "transition.sgtn",
            ))?)?;
            animator = animator.with_transition_model(&model)?;
            animator.set_adaptation(MotionAdaptation {
                terrain: 1.,
                stride: 1.,
                orientation: 1.,
                slope: 1.,
            });
        }
        let world = World {
            climb_offset: library.climb_offset,
            fists: Fists::new(&rig)?,
            wave: Wave::new(&rig, &kaze),
            smile: face_morph(&rig, "Fcl_MTH_Fun")?,
            kaze,
            active: None,
            start: root,
            carry: Vec3::ZERO,
            above: false,
            lean: MotionLean::new(),
        };
        Ok(Self {
            root,
            rig,
            animator,
            library,
            path,
            world,
            intent: MotionIntent::new(root.yaw),
            camera: root.pos,
            tick: 0,
            velocity: Vec3::ZERO,
        })
    }

    pub fn restart(&mut self) {
        self.root = MotionRoot::default();
        self.intent.reset(self.root.yaw);
        self.world.lean.reset();
        self.camera = self.root.pos;
        self.velocity = Vec3::ZERO;
        self.world.above = false;
        self.world.active = None;
        self.world.wave = Wave::new(&self.rig, &self.world.kaze);
        self.world.kaze.springs.reset();
        self.world.kaze.ticks = 0;
        self.animator.reset();
        self.tick = 0;
    }

    pub fn duration(&self) -> usize {
        if self.path.is_empty() {
            DEMO_TICKS
        } else {
            self.path.len()
        }
    }

    pub fn step(&mut self, input: Input) -> Result<MotionStep> {
        let result = if self.path.is_empty() {
            self.control(input)?
        } else {
            let intent = trajectory(&self.path, self.tick);
            self.camera = intent.next.pos;
            self.animator
                .tick(&self.rig, self.root, intent, &mut self.world.kaze)?
        };
        self.velocity = (result.root.pos - self.root.pos).with_y(0.) / DT;
        self.root = result.root;
        self.tick += 1;
        Ok(result)
    }

    fn control(&mut self, input: Input) -> Result<MotionStep> {
        let moving = input.direction != Vec3::ZERO;
        let facing = (input.strafe || input.turn != 0.)
            .then_some(self.intent.facing() + input.turn * 3. * DT);
        // Use speeds covered by the available performances.
        let speed = match (input.crouch, input.strafe, input.run) {
            (true, _, _) => 0.65,
            (_, true, false) => 0.55,
            (_, true, true) => 1.,
            (_, false, false) => 0.73,
            (_, false, true) => 1.4,
        };
        let db = if input.crouch {
            &self.library.crouch
        } else {
            &self.library.neutral
        };
        self.animator.set_locomotion(db)?;
        let world = &mut self.world;
        if world.active == Some(Action::Dance) && (input.action.is_some() || moving) {
            world.active = None;
            self.animator.cancel_action();
        }
        if world.active.is_none() {
            let near_wall =
                !world.above && self.root.pos.z > LIP - 0.75 && self.root.yaw.cos() > 0.96;
            if let Some(action) = input.action
                && (action != Action::Climb || near_wall)
            {
                self.animator.play(self.library.get(
                    action,
                    self.animator.pose(),
                    &self.rig,
                    &mut world.kaze,
                ))?;
                world.active = Some(action);
                world.start = self.root;
                world.carry = self.velocity;
            } else if input.wave {
                world.wave.start();
            }
        }
        world.wave.advance(world.active.is_some());
        let mut intent = self
            .intent
            .update(self.root, input.direction, speed, facing);
        for target in std::iter::once(&mut intent.next).chain(&mut intent.future) {
            world.limit(target);
        }
        let step = self.animator.tick(&self.rig, self.root, intent, world)?;
        if world.active == Some(Action::Jump)
            && moving
            && matches!(step.source, MotionSource::Action { frame: 70.., .. })
        {
            // Resume at the loaded landing pose when travel is requested.
            // A standing jump keeps the full authored recovery.
            self.animator.cancel_action();
            world.active = None;
        }
        if matches!(step.source, MotionSource::Action { last: true, .. }) {
            if world.active == Some(Action::Climb) {
                world.above = true;
            }
            world.active = None;
        }
        // Keep the arc visible rather than following every vertical change.
        let mut focus = step.root.pos;
        if world.active == Some(Action::Jump) {
            focus.y = world.start.pos.y + 0.3 * (focus.y - world.start.pos.y);
        }
        self.camera = self.camera.lerp(focus, 0.18);
        Ok(step)
    }
}

struct World {
    climb_offset: Vec3,
    kaze: Kaze,
    active: Option<Action>,
    start: MotionRoot,
    carry: Vec3,
    above: bool,
    lean: MotionLean,
    wave: Wave,
    smile: usize,
    fists: Fists,
}

impl World {
    fn limit(&self, r: &mut MotionRoot) {
        r.pos.x = r.pos.x.clamp(-WIDTH + 0.6, WIDTH - 0.6);
        let (lo, hi) = if self.above {
            (LIP + 0.45, END - 0.4)
        } else {
            (-WIDTH + 0.6, LIP - REACH)
        };
        r.pos.z = r.pos.z.clamp(lo, hi);
    }
}

impl CharacterHooks for World {
    fn warp_target(&mut self, _: MotionRoot, _: usize) -> Option<MotionWarpTarget> {
        Some(MotionWarpTarget {
            root: MotionRoot {
                pos: self.start.pos.with_z(LIP - REACH) + self.climb_offset,
                yaw: 0.,
            },
        })
    }

    fn resolve(&mut self, previous: MotionRoot, step: &MotionStep) -> MotionRoot {
        let mut r = step.root;
        if let MotionSource::Action { frame, .. } = step.source {
            let t = frame as f32;
            match self.active {
                Some(Action::Jump) => {
                    // Carry the entering velocity through flight. Let the
                    // loaded legs brake it on contact.
                    let speed = 1. - 0.63 * ease(0., 7., t) * ease(20., 12., t);
                    r.pos += self.carry * DT * speed * ease(72., 62., t);
                }
                Some(Action::Climb) => {}
                _ => r.pos += self.carry * DT * ease(9., 0., t),
            }
        }
        if self.active != Some(Action::Climb) {
            self.limit(&mut r);
        }
        if matches!(step.source, MotionSource::Locomotion(_)) {
            self.lean.advance(previous, r);
        } else {
            // Full-body actions supply their own torso motion.
            self.lean.reset();
        }
        r
    }

    fn floor_height(&mut self, _foot: usize, ankle: Vec3) -> Option<f32> {
        Some(
            if self.above || self.active == Some(Action::Climb) && ankle.z >= LIP {
                HEIGHT
            } else {
                0.
            },
        )
    }

    fn layers(&mut self, rig: &Rig, pose: &mut Pose, step: &MotionStep) {
        if matches!(step.source, MotionSource::Locomotion(_)) {
            self.lean.apply(pose, self.kaze.bones[1], 0.6);
            self.lean.apply(pose, self.kaze.bones[2], 0.4);
        }
        self.kaze.layers(rig, pose, step);
        self.wave.apply(rig, pose, &self.kaze);
        if self.active == Some(Action::Attack)
            && let MotionSource::Action { frame, .. } = step.source
        {
            self.fists.apply(pose, frame as f32);
        }
    }

    fn hands(&mut self, step: &MotionStep) -> [Option<HandTarget>; 2] {
        if self.active == Some(Action::Climb)
            && let MotionSource::Action { frame, .. } = step.source
        {
            let t = frame as f32;
            let b = &self.kaze.bones;
            let position = Vec3::new(self.start.pos.x + 0.19, HEIGHT + 0.115, LIP + 0.055);
            return [
                Some(HandTarget {
                    arm: TwoBoneIk::new(b[7], b[8], b[9]),
                    position,
                    pole: position + Vec3::new(0.4, 0.1, -0.08),
                    weight: ease(16., 22., t) * ease(31., 25., t),
                }),
                None,
            ];
        }
        [None; 2]
    }

    fn secondary(&mut self, rig: &Rig, pose: &mut Pose, previous: MotionRoot, step: &MotionStep) {
        // Looking at a point in front of the character becomes singular
        // during an inverted roll. Follow the authored head tuck instead.
        self.kaze.gaze_weight = 0.77;
        if self.active == Some(Action::Roll)
            && let MotionSource::Action { frame, .. } = step.source
        {
            let t = frame as f32;
            self.kaze.gaze_weight *= 1. - ease(0., 18., t) * ease(80., 60., t);
        }
        self.kaze.secondary(rig, pose, previous, step);
        pose.morph_weights[self.smile] = 0.5 * self.wave.weight();
    }
}

#[cfg(test)]
mod tests;
