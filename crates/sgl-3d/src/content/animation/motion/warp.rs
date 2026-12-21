//! Reproject the remaining action from the last collision-resolved root.
use super::{CharacterHooks, MotionRoot, MotionTake, Quat, signed_angle};

/// Sample indices. Corrections apply after start through end inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionWarpWindow {
    pub start: usize,
    pub end: usize,
}

/// Desired world transform at the end of the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionWarpTarget {
    pub root: MotionRoot,
}

impl MotionTake {
    pub(super) fn warp(
        &self,
        previous: MotionRoot,
        frame: usize,
        authored: MotionRoot,
        hooks: &mut impl CharacterHooks,
    ) -> MotionRoot {
        let Some(MotionWarpWindow { start, end }) = self.window else {
            return authored;
        };
        if frame <= start || frame > end {
            return authored;
        }
        let Some(target) = hooks
            .warp_target(previous, frame)
            .map(|t| t.root)
            .filter(|t| t.finite())
        else {
            return authored;
        };
        if frame == end {
            return MotionRoot {
                pos: target.pos,
                yaw: authored.yaw + signed_angle(target.yaw - authored.yaw),
            };
        }
        let remaining = self.frames[frame - 1].root.relative(self.frames[end].root);
        let endpoint = previous.pos + previous.rotation() * remaining.pos;
        // 1 - smoothstep(u) = smoothstep(1 - u). Evaluate the tail
        // directly to avoid cancellation at the end of a long window.
        let tail = |i| {
            let v = (end - i) as f64 / (end - start) as f64;
            v * v * (3. - 2. * v)
        };
        let k = (1. - tail(frame) / tail(frame - 1)) as f32;
        let dy = k * signed_angle(target.yaw - (previous.yaw + remaining.yaw));
        // Turning now rotates the entire unplayed suffix about this sample.
        let suffix = endpoint - authored.pos;
        MotionRoot {
            pos: authored.pos
                + k * (target.pos - endpoint)
                + (suffix - Quat::from_rotation_y(dy) * suffix),
            yaw: authored.yaw + dy,
        }
    }
}
