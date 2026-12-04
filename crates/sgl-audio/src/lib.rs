//! Deterministic 3D spatialization and safe audio playback for SGL games.
//!
//! - [`Listener3d`], [`SpatialMix`], and [`spatialize`] provide deterministic
//!   distance attenuation and constant-power stereo panning on every target
//!   (including `wasm32` and headless builds with `--no-default-features`).
//! - [`AudioEngine`] manages audio clips decoded once, tracked looping and
//!   one-shot emitters, and live playback on native targets (`rodio`'s mixer)
//!   and browsers (`wasm32` Web Audio API), with the same gains on both and
//!   zero `unsafe` code.

mod engine;
#[cfg(all(feature = "playback", not(target_arch = "wasm32")))]
mod native;
mod spatial;
#[cfg(feature = "playback")]
mod voice;
#[cfg(all(feature = "playback", target_arch = "wasm32"))]
mod web;

pub use engine::{AudioEngine, AudioError, EmitterState};
pub use spatial::{Listener3d, SpatialMix, spatialize};

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_1_SQRT_2;
    use glam::Vec3;
    use std::collections::HashSet;

    fn assert_close(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} to be within {eps} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn attenuation_is_unity_at_zero_monotone_and_zero_at_range() {
        let listener = Listener3d::default();
        let range = 10.0;

        let at_origin = spatialize(&listener, Vec3::ZERO, range, 1.0);
        assert_close(at_origin.gain, 1.0, 1e-6);
        assert_close(at_origin.pan, 0.0, 1e-6);
        assert_close(at_origin.left_gain, FRAC_1_SQRT_2, 1e-6);
        assert_close(at_origin.right_gain, FRAC_1_SQRT_2, 1e-6);

        let mut prev_gain = at_origin.gain;
        for step in 1_u16..=10 {
            let d = f32::from(step);
            let mix = spatialize(&listener, Vec3::new(0.0, 0.0, -d), range, 1.0);
            assert!(
                mix.gain < prev_gain || (step == 10 && mix.gain == 0.0),
                "gain should strictly decrease until range: d={d}, prev={prev_gain}, cur={}",
                mix.gain
            );
            prev_gain = mix.gain;
        }

        let at_range = spatialize(&listener, Vec3::new(0.0, 0.0, -range), range, 1.0);
        assert_eq!(at_range, SpatialMix::SILENT);

        let beyond_range = spatialize(&listener, Vec3::new(0.0, 0.0, -range * 2.5), range, 1.0);
        assert_eq!(beyond_range, SpatialMix::SILENT);
    }

    #[test]
    fn non_positive_range_acts_as_centered_2d() {
        let listener = Listener3d::default();
        let mix = spatialize(&listener, Vec3::new(100.0, 50.0, -20.0), 0.0, 0.8);
        assert_close(mix.gain, 0.8, 1e-6);
        assert_close(mix.pan, 0.0, 1e-6);
        assert_close(mix.left_gain, 0.8, 1e-6);
        assert_close(mix.right_gain, 0.8, 1e-6);

        let neg_range = spatialize(&listener, Vec3::new(-50.0, 0.0, 0.0), -5.0, 0.5);
        assert_close(neg_range.gain, 0.5, 1e-6);
        assert_close(neg_range.pan, 0.0, 1e-6);
        assert_close(neg_range.left_gain, 0.5, 1e-6);
        assert_close(neg_range.right_gain, 0.5, 1e-6);
    }

    #[test]
    fn range_that_is_not_a_number_is_silent_and_an_infinite_one_is_2d() {
        let listener = Listener3d::default();
        for position in [Vec3::ZERO, Vec3::new(3.0, 0.0, -4.0)] {
            assert_eq!(
                spatialize(&listener, position, f32::NAN, 1.0),
                SpatialMix::SILENT
            );
            let unbounded = spatialize(&listener, position, f32::INFINITY, 0.8);
            assert_eq!(
                (unbounded.pan, unbounded.left_gain, unbounded.right_gain),
                (0.0, 0.8, 0.8)
            );
        }

        let mut engine = AudioEngine::headless();
        engine.load_clip("torch", vec![1, 2, 3]);
        engine.sync_emitter(
            1,
            EmitterState {
                clip: "torch".to_owned(),
                position: Some(Vec3::new(1.0, 0.0, 0.0)),
                range: f32::NAN,
                volume: 1.0,
                playing: true,
                looping: true,
            },
        );
        assert_eq!(engine.emitter_mix(1), Some(SpatialMix::SILENT));
    }

    #[test]
    fn master_volume_mute_and_pause_show_in_the_mix_without_update() {
        let mut engine = AudioEngine::headless();
        engine.load_clip("music", vec![1, 2, 3]);
        engine.sync_emitter(
            1,
            EmitterState {
                clip: "music".to_owned(),
                playing: true,
                ..EmitterState::default()
            },
        );
        let gain = |engine: &AudioEngine| engine.emitter_mix(1).map(|mix| mix.gain);
        assert_eq!(gain(&engine), Some(1.0));

        engine.set_master_volume(0.5);
        assert_eq!(gain(&engine), Some(0.5));
        engine.set_muted(true);
        assert_eq!(gain(&engine), Some(0.0));
        engine.set_muted(false);
        assert_eq!(gain(&engine), Some(0.5));
        engine.set_paused(true);
        assert_eq!(gain(&engine), Some(0.0));
        engine.set_paused(false);
        assert_eq!(gain(&engine), Some(0.5));
    }

    #[test]
    fn stereo_panning_left_right_center_behind_and_constant_power() {
        let listener = Listener3d::default();
        let range = 20.0;

        // Hard right (+X)
        let right = spatialize(&listener, Vec3::new(4.0, 0.0, 0.0), range, 1.0);
        assert_close(right.pan, 1.0, 1e-6);
        assert_close(right.left_gain, 0.0, 1e-6);
        assert_close(right.right_gain, right.gain, 1e-6);

        // Hard left (-X)
        let left = spatialize(&listener, Vec3::new(-4.0, 0.0, 0.0), range, 1.0);
        assert_close(left.pan, -1.0, 1e-6);
        assert_close(left.left_gain, left.gain, 1e-6);
        assert_close(left.right_gain, 0.0, 1e-6);

        // Directly ahead (-Z) and directly behind (+Z) both center pan
        let front = spatialize(&listener, Vec3::new(0.0, 0.0, -4.0), range, 1.0);
        let behind = spatialize(&listener, Vec3::new(0.0, 0.0, 4.0), range, 1.0);
        assert_close(front.pan, 0.0, 1e-6);
        assert_close(behind.pan, 0.0, 1e-6);
        assert_close(front.left_gain, front.right_gain, 1e-6);
        assert_close(behind.left_gain, behind.right_gain, 1e-6);

        // Constant-power energy preservation at arbitrary diagonal angle
        let diag = spatialize(&listener, Vec3::new(3.0, 0.0, -4.0), range, 0.9);
        assert!(diag.pan > 0.0 && diag.pan < 1.0);
        let energy = diag.left_gain * diag.left_gain + diag.right_gain * diag.right_gain;
        assert_close(energy, diag.gain * diag.gain, 1e-5);
    }

    #[test]
    fn rotated_listener_flips_pan_sides() {
        // Facing +X with up +Y -> right is +Z.
        let listener = Listener3d {
            position: Vec3::new(1.0, 2.0, 3.0),
            forward: Vec3::X,
            up: Vec3::Y,
        };
        assert_close(listener.right().distance(Vec3::Z), 0.0, 1e-6);

        let to_right = spatialize(&listener, Vec3::new(1.0, 2.0, 8.0), 20.0, 1.0);
        assert_close(to_right.pan, 1.0, 1e-6);
        assert_close(to_right.left_gain, 0.0, 1e-6);
        assert!(to_right.right_gain > 0.0);

        let to_left = spatialize(&listener, Vec3::new(1.0, 2.0, -2.0), 20.0, 1.0);
        assert_close(to_left.pan, -1.0, 1e-6);
        assert!(to_left.left_gain > 0.0);
        assert_close(to_left.right_gain, 0.0, 1e-6);
    }

    #[test]
    fn headless_engine_clips_emitters_controls_and_retain() {
        let mut engine = AudioEngine::headless();
        assert!(engine.is_headless());
        assert!(!engine.has_clip("torch"));

        engine.load_clip("torch", vec![1, 2, 3]);
        assert!(engine.has_clip("torch"));
        assert!(engine.play_oneshot("torch", 0.75, Some((Vec3::new(2.0, 0.0, 0.0), 10.0))));
        assert!(!engine.play_oneshot("missing", 1.0, None));

        // Hot-reload clip bytes
        engine.load_clip("torch", vec![4, 5, 6, 7]);
        assert!(engine.has_clip("torch"));

        engine.sync_emitter(
            1,
            EmitterState {
                clip: "torch".to_owned(),
                position: Some(Vec3::new(5.0, 0.0, 0.0)),
                range: 10.0,
                volume: 1.0,
                playing: true,
                looping: true,
            },
        );
        engine.sync_emitter(
            2,
            EmitterState {
                clip: "torch".to_owned(),
                position: None,
                range: 0.0,
                volume: 0.5,
                playing: true,
                looping: false,
            },
        );

        let mix1 = engine.emitter_mix(1).expect("emitter 1 tracked");
        assert_close(mix1.gain, 0.25, 1e-6);
        assert_close(mix1.pan, 1.0, 1e-6);

        let mix2 = engine.emitter_mix(2).expect("emitter 2 tracked");
        assert_close(mix2.gain, 0.5, 1e-6);
        assert_close(mix2.pan, 0.0, 1e-6);
        assert_close(mix2.left_gain, 0.5, 1e-6);
        assert_close(mix2.right_gain, 0.5, 1e-6);

        // Move listener to emitter 1's position and update
        engine.set_listener(Listener3d {
            position: Vec3::new(5.0, 0.0, 0.0),
            ..Listener3d::default()
        });
        assert_eq!(engine.listener().position, Vec3::new(5.0, 0.0, 0.0));
        engine.update();
        let mix1_at_source = engine.emitter_mix(1).unwrap();
        assert_close(mix1_at_source.gain, 1.0, 1e-6);
        assert_close(mix1_at_source.pan, 0.0, 1e-6);

        // Master volume scaling
        engine.set_master_volume(0.5);
        engine.update();
        assert_close(engine.emitter_mix(1).unwrap().gain, 0.5, 1e-6);

        // Mute silences output
        engine.set_muted(true);
        engine.update();
        assert_eq!(engine.emitter_mix(1).unwrap(), SpatialMix::SILENT);
        engine.set_muted(false);
        engine.update();
        assert_close(engine.emitter_mix(1).unwrap().gain, 0.5, 1e-6);

        // Pause silences computed mix and restores on resume
        engine.set_paused(true);
        engine.resume();
        engine.update();
        assert_eq!(engine.emitter_mix(1).unwrap(), SpatialMix::SILENT);
        engine.set_paused(false);
        engine.resume();
        engine.update();
        assert_close(engine.emitter_mix(1).unwrap().gain, 0.5, 1e-6);

        // Stopping an emitter silences it
        engine.sync_emitter(
            1,
            EmitterState {
                clip: "torch".to_owned(),
                position: Some(Vec3::new(5.0, 0.0, 0.0)),
                range: 10.0,
                volume: 1.0,
                playing: false,
                looping: true,
            },
        );
        assert_eq!(engine.emitter_mix(1).unwrap(), SpatialMix::SILENT);

        // Retain only emitter 2, then remove it
        let keep = HashSet::from([2_u64]);
        engine.retain_emitters(&keep);
        assert!(engine.emitter_mix(1).is_none());
        assert!(engine.emitter_mix(2).is_some());

        engine.remove_emitter(2);
        assert!(engine.emitter_mix(2).is_none());

        engine.remove_clip("torch");
        assert!(!engine.has_clip("torch"));
    }
}
