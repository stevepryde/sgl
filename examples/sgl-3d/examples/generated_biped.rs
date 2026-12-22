//! Run an unarmed actor from one SGBP file. See docs/character-recipe.md.
use sgl_3d::{
    animation::{
        biped::{self, Sequence},
        *,
    },
    asset::load_slice,
    deformation::Rig,
    glam::Vec3,
};
use std::{env, fs};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Layers {
    body: biped::Body,
    ik: IkWorkspace,
    steps: Vec<biped::Gesture>,
    crouch: f32,
    speed: f32,
}

impl CharacterHooks for Layers {
    fn layers(&mut self, rig: &Rig, pose: &mut Pose, step: &MotionStep) {
        if let MotionSource::Action { frame, .. } = step.source
            && let Some(&g) = self.steps.get(frame)
        {
            self.body.reach(&mut self.ik, rig, pose, g, |_, _, _, p| p);
        }
        self.body
            .crouch(&mut self.ik, rig, pose, self.crouch, self.speed);
    }
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let rig = load_slice(&fs::read(args.next().ok_or("Expected target GLB")?)?)?.rig;
    let model = biped::Model::from_bytes(&fs::read(args.next().ok_or("Expected biped.sgbp")?)?)?;
    let (mut actor, body) = model.bind(&rig)?;
    let steps = model.footwork().ok_or("Include footwork when packing")?;
    let mut actions = model.actions().ok_or("Include punch as the first action")?;
    let mut layers = Layers {
        body,
        ik: IkWorkspace::default(),
        steps: vec![],
        crouch: 0.,
        speed: 0.,
    };
    let mut root = MotionRoot::default();
    let mut intent = MotionIntent::new(root.yaw);
    let mut velocity = Vec3::ZERO;
    let mut support = 0.;
    let mut heading = 0.;
    for tick in 0..720 {
        let speed = match tick {
            20..135 => 1.1,
            135..292 => 2.4,
            520..640 => 1.4,
            _ => 0.,
        };
        let direction = if tick < 520 { Vec3::Z } else { Vec3::NEG_Z };
        layers.speed = speed;
        let crouching = (65..116).contains(&tick);
        layers.crouch = (layers.crouch + if crouching { 0.05 } else { -0.05 }).clamp(0., 1.);
        if tick == 192 || tick == 396 {
            let sequence = if tick == 192 {
                Sequence::Jump
            } else {
                Sequence::Pivot
            };
            let entry = body.anchors(&rig, actor.pose(), &mut layers.ik)?;
            let (take, gestures) = steps.plan(biped::Request {
                seed: tick,
                sequence,
                root,
                ground: &(),
                support,
                velocity: root.rotation().inverse() * (direction * speed),
                incoming: root.rotation().inverse() * velocity,
                body: &body,
                entry: Some(entry),
                rest: actor.relaxed_pose().unwrap(),
            })?;
            actor.play(&take)?;
            layers.steps = gestures;
        }
        if tick == 308 || tick == 562 {
            let punch = actions.plan(0, [speed / 1.2 - 1., 0., support])?;
            actor.play(&punch)?;
        }
        let path = intent.update(root, direction, speed, Some(heading));
        let step = actor.tick(&rig, root, path, &mut layers)?;
        velocity = (step.root.pos - root.pos) * 60.;
        root = step.root;
        if let Some([left, right]) = step.contacts {
            support = left - right;
        }
        if let MotionSource::Action { frame, last } = step.source
            && !layers.steps.is_empty()
        {
            heading = root.yaw;
            let landed = frame + biped::JUMP_RECOVERY >= layers.steps.len()
                && speed > 0.
                && step.contacts.is_some_and(|[a, b]| a.min(b) > 0.9);
            if last || landed {
                actor.cancel_action();
                actor.recover_gait(if landed { velocity } else { Vec3::ZERO });
                layers.steps.clear();
            }
        }
        if tick % 60 == 59 {
            let hip = actor
                .pose()
                .node_global(&rig, body.joints()[0], &mut layers.ik)
                .unwrap();
            println!(
                "tick {tick} {:?}, travel {:.2} m, yaw {:.2}, hip {:.2} m, support {:.2?}",
                step.source, root.pos.z, root.yaw, hip.w_axis.y, step.contacts
            );
        }
    }
    Ok(())
}
