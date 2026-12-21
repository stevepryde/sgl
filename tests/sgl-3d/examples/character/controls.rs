//! Both the live window and the recorded input test send key changes here.
//! Queue taps until the next simulation tick, including a press and release
//! that arrive between two draws.
use super::{actions::Action, player::Input};
use sgl_3d::glam::{Quat, Vec3};
use std::collections::HashSet;
use winit::keyboard::KeyCode;

#[derive(Default)]
pub struct Controls {
    held: HashSet<KeyCode>,
    action: Option<Action>,
    wave: bool,
}

impl Controls {
    pub fn key(&mut self, code: KeyCode, down: bool) {
        use KeyCode::*;
        if !down {
            self.held.remove(&code);
        } else if self.held.insert(code) {
            match code {
                Space => self.action = Some(Action::Jump),
                KeyF => self.action = Some(Action::Attack),
                KeyE => self.action = Some(Action::Climb),
                KeyR => self.action = Some(Action::Roll),
                KeyB => self.action = Some(Action::Dance),
                KeyV => self.wave = true,
                _ => {}
            }
        }
    }

    pub fn sample(&mut self, yaw: f32) -> Input {
        use KeyCode::*;
        let held = |key| self.held.contains(&key);
        let axis = |a, b| f32::from(held(a)) - f32::from(held(b));
        let turn = axis(ArrowLeft, ArrowRight);
        let direction = Vec3::new(axis(KeyA, KeyD), 0., axis(KeyW, KeyS));
        Input {
            direction: Quat::from_rotation_y(yaw) * direction,
            run: held(ShiftLeft) || held(ShiftRight),
            strafe: held(AltLeft) || held(AltRight) || turn != 0.,
            turn,
            crouch: held(KeyC),
            action: self.action.take(),
            wave: std::mem::take(&mut self.wave),
        }
    }

    /// Timings are key-down and key-up ticks. No future input, route
    /// or sample indices go into the player's trajectory prediction.
    pub fn demonstration(&mut self, tick: usize) -> Input {
        use KeyCode::*;
        for (key, interval) in [
            (KeyW, 36..202),
            (ShiftLeft, 108..420),
            (KeyA, 202..292),
            (KeyD, 292..420),
            (KeyV, 471..472),
            (KeyW, 475..587),
            (AltLeft, 475..587),
            (ArrowRight, 590..630),
            (KeyS, 690..900),
            (ShiftLeft, 690..900),
            (Space, 760..761),
            (KeyC, 940..1080),
            (KeyW, 940..1370),
            (ShiftLeft, 1080..1370),
            (KeyE, 1360..1361),
            (KeyW, 1425..1515),
            (KeyR, 1510..1511),
            (ArrowRight, 1630..1670),
            (KeyV, 1660..1661),
            (KeyF, 1780..1781),
            (KeyB, 1860..1861),
            (KeyF, 1980..1981), // Interrupt the dance mid-step.
        ] {
            if tick == interval.start || tick == interval.end {
                self.key(key, tick == interval.start);
            }
        }
        self.sample(0.)
    }
}
