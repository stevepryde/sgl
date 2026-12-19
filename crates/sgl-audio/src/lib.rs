//! Deterministic 3D spatialization and safe audio playback for SGL games.
//!
//! - [`Listener3d`], [`SpatialMix`], and [`spatialize`] provide deterministic
//!   distance attenuation, constant-power stereo panning and each source's
//!   listener-space direction on every target (including `wasm32` and
//!   headless builds with `--no-default-features`).
//! - [`Spatialization::Binaural`] plays positional sources through measured
//!   head filters (HRTFs) of their direction for headphones, so ahead,
//!   behind, above and below sound apart.
//! - [`AudioEngine`] plays encoded clips and generated PCM as whole clips or
//!   [regions](ClipRegion). Tracked emitters and one-shots play on native
//!   targets (`rodio`'s mixer) and browsers (`wasm32` Web Audio API) with
//!   the same gains on both and
//!   zero `unsafe` code. Emitters and one-shots play on a [`Bus`] with its
//!   own volume, mute and pause, at a pitch and start phase of their own,
//!   muffled by a low-pass filter for occlusion and air absorption, and
//!   send what share of themselves they choose to one shared stereo room
//!   [`Reverb`]. A transparent peak limiter keeps the master output within
//!   full scale.
//! - [`doppler_pitch`] and [`lowpass_cutoff_hz`] are the pure formulas
//!   behind moving and muffled sources.

mod clip;
mod engine;
mod hrtf;
#[cfg(all(feature = "playback", not(target_arch = "wasm32")))]
mod native;
mod reverb;
mod spatial;
#[cfg(feature = "playback")]
mod voice;
#[cfg(all(feature = "playback", target_arch = "wasm32"))]
mod web;

pub use clip::{ClipRegion, PcmChannels, PcmError};
pub use engine::{AudioEngine, AudioError, Bus, ClipId, EmitterState, Oneshot};
pub use reverb::Reverb;
pub use spatial::{
    LOWPASS_MAX_HZ, LOWPASS_MIN_HZ, Listener3d, MAX_PITCH, MIN_PITCH, SpatialMix, Spatialization,
    doppler_pitch, lowpass_cutoff_hz, spatialize,
};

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

        let at_origin = spatialize(&listener, Vec3::ZERO, range, 1.0, Spatialization::Stereo);
        assert_close(at_origin.gain, 1.0, 1e-6);
        assert_close(at_origin.pan, 0.0, 1e-6);
        assert_close(at_origin.left_gain, FRAC_1_SQRT_2, 1e-6);
        assert_close(at_origin.right_gain, FRAC_1_SQRT_2, 1e-6);

        let mut prev_gain = at_origin.gain;
        for step in 1_u16..=10 {
            let d = f32::from(step);
            let mix = spatialize(
                &listener,
                Vec3::new(0.0, 0.0, -d),
                range,
                1.0,
                Spatialization::Stereo,
            );
            assert!(
                mix.gain < prev_gain || (step == 10 && mix.gain == 0.0),
                "gain should strictly decrease until range: d={d}, prev={prev_gain}, cur={}",
                mix.gain
            );
            prev_gain = mix.gain;
        }

        let at_range = spatialize(
            &listener,
            Vec3::new(0.0, 0.0, -range),
            range,
            1.0,
            Spatialization::Stereo,
        );
        assert_eq!(at_range, SpatialMix::SILENT);

        let beyond_range = spatialize(
            &listener,
            Vec3::new(0.0, 0.0, -range * 2.5),
            range,
            1.0,
            Spatialization::Stereo,
        );
        assert_eq!(beyond_range, SpatialMix::SILENT);
    }

    #[test]
    fn non_positive_range_acts_as_centered_2d() {
        let listener = Listener3d::default();
        let mix = spatialize(
            &listener,
            Vec3::new(100.0, 50.0, -20.0),
            0.0,
            0.8,
            Spatialization::Stereo,
        );
        assert_close(mix.gain, 0.8, 1e-6);
        assert_close(mix.pan, 0.0, 1e-6);
        assert_close(mix.left_gain, 0.8, 1e-6);
        assert_close(mix.right_gain, 0.8, 1e-6);

        let neg_range = spatialize(
            &listener,
            Vec3::new(-50.0, 0.0, 0.0),
            -5.0,
            0.5,
            Spatialization::Stereo,
        );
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
                spatialize(&listener, position, f32::NAN, 1.0, Spatialization::Stereo),
                SpatialMix::SILENT
            );
            let unbounded = spatialize(
                &listener,
                position,
                f32::INFINITY,
                0.8,
                Spatialization::Stereo,
            );
            assert_eq!(
                (unbounded.pan, unbounded.left_gain, unbounded.right_gain),
                (0.0, 0.8, 0.8)
            );
        }

        let mut engine = AudioEngine::headless();
        let torch = engine.load_clip("torch", vec![1, 2, 3]);
        engine.sync_emitter(
            1,
            EmitterState {
                clip: torch,
                position: Some(Vec3::new(1.0, 0.0, 0.0)),
                range: f32::NAN,
                playing: true,
                looping: true,
                ..EmitterState::default()
            },
        );
        assert_eq!(engine.emitter_mix(1), Some(SpatialMix::SILENT));
    }

    #[test]
    fn master_volume_mute_and_pause_show_in_the_mix_without_update() {
        let mut engine = AudioEngine::headless();
        let music = engine.load_clip("music", vec![1, 2, 3]);
        engine.sync_emitter(
            1,
            EmitterState {
                clip: music,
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
        let right = spatialize(
            &listener,
            Vec3::new(4.0, 0.0, 0.0),
            range,
            1.0,
            Spatialization::Stereo,
        );
        assert_close(right.pan, 1.0, 1e-6);
        assert_close(right.left_gain, 0.0, 1e-6);
        assert_close(right.right_gain, right.gain, 1e-6);

        // Hard left (-X)
        let left = spatialize(
            &listener,
            Vec3::new(-4.0, 0.0, 0.0),
            range,
            1.0,
            Spatialization::Stereo,
        );
        assert_close(left.pan, -1.0, 1e-6);
        assert_close(left.left_gain, left.gain, 1e-6);
        assert_close(left.right_gain, 0.0, 1e-6);

        // Directly ahead (-Z) and directly behind (+Z) both center pan
        let front = spatialize(
            &listener,
            Vec3::new(0.0, 0.0, -4.0),
            range,
            1.0,
            Spatialization::Stereo,
        );
        let behind = spatialize(
            &listener,
            Vec3::new(0.0, 0.0, 4.0),
            range,
            1.0,
            Spatialization::Stereo,
        );
        assert_close(front.pan, 0.0, 1e-6);
        assert_close(behind.pan, 0.0, 1e-6);
        assert_close(front.left_gain, front.right_gain, 1e-6);
        assert_close(behind.left_gain, behind.right_gain, 1e-6);

        // Constant-power energy preservation at arbitrary diagonal angle
        let diag = spatialize(
            &listener,
            Vec3::new(3.0, 0.0, -4.0),
            range,
            0.9,
            Spatialization::Stereo,
        );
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

        let to_right = spatialize(
            &listener,
            Vec3::new(1.0, 2.0, 8.0),
            20.0,
            1.0,
            Spatialization::Stereo,
        );
        assert_close(to_right.pan, 1.0, 1e-6);
        assert_close(to_right.left_gain, 0.0, 1e-6);
        assert!(to_right.right_gain > 0.0);

        let to_left = spatialize(
            &listener,
            Vec3::new(1.0, 2.0, -2.0),
            20.0,
            1.0,
            Spatialization::Stereo,
        );
        assert_close(to_left.pan, -1.0, 1e-6);
        assert!(to_left.left_gain > 0.0);
        assert_close(to_left.right_gain, 0.0, 1e-6);
    }

    #[test]
    fn direction_is_the_source_in_the_listeners_axes_and_binaural_centres_the_mix() {
        let close = |actual: Vec3, expected: Vec3| {
            assert!(
                actual.distance(expected) <= 1e-6,
                "expected {expected}, got {actual}"
            );
        };
        let heard = |listener: &Listener3d, position, spatialization| {
            spatialize(listener, position, 20.0, 1.0, spatialization)
        };
        let listener = Listener3d::default();
        let stereo = heard(&listener, Vec3::new(3.0, 0.0, -4.0), Spatialization::Stereo);
        close(stereo.direction, Vec3::new(0.6, 0.0, -0.8));

        // Facing +X with +Y up: +Z is to the right, +Y above, -X behind.
        let turned = Listener3d {
            position: Vec3::new(1.0, 2.0, 3.0),
            forward: Vec3::X,
            up: Vec3::Y,
        };
        for (position, expected) in [
            (Vec3::new(1.0, 2.0, 8.0), Vec3::X),
            (Vec3::new(1.0, 7.0, 3.0), Vec3::Y),
            (Vec3::new(-4.0, 2.0, 3.0), Vec3::Z),
        ] {
            close(
                heard(&turned, position, Spatialization::Stereo).direction,
                expected,
            );
        }
        // Looking straight up with the top of the head towards -Z: a source
        // further up is ahead, one at -Z above the head.
        let looking_up = Listener3d {
            position: Vec3::ZERO,
            forward: Vec3::Y,
            up: Vec3::NEG_Z,
        };
        close(
            heard(
                &looking_up,
                Vec3::new(0.0, 5.0, 0.0),
                Spatialization::Stereo,
            )
            .direction,
            Vec3::NEG_Z,
        );
        close(
            heard(
                &looking_up,
                Vec3::new(0.0, 0.0, -5.0),
                Spatialization::Stereo,
            )
            .direction,
            Vec3::Y,
        );
        // At the listener, or without a place: no direction.
        assert_eq!(
            heard(&listener, Vec3::ZERO, Spatialization::Binaural).direction,
            Vec3::ZERO
        );
        assert_eq!(
            spatialize(&listener, Vec3::X, 0.0, 1.0, Spatialization::Binaural).direction,
            Vec3::ZERO
        );

        // Binaural: the same gain and direction, centred by the pan law.
        let binaural = heard(
            &listener,
            Vec3::new(3.0, 0.0, -4.0),
            Spatialization::Binaural,
        );
        assert_eq!(
            (binaural.gain, binaural.direction),
            (stereo.gain, stereo.direction)
        );
        assert_close(binaural.pan, 0.0, 0.0);
        assert_close(binaural.left_gain, binaural.gain * FRAC_1_SQRT_2, 1e-6);
        assert_close(binaural.right_gain, binaural.gain * FRAC_1_SQRT_2, 1e-6);

        let mut engine = AudioEngine::headless();
        assert_eq!(engine.spatialization(), Spatialization::Stereo);
        let clip = engine.load_clip("hum", vec![1]);
        let state = EmitterState {
            clip,
            position: Some(Vec3::new(3.0, 0.0, -4.0)),
            range: 20.0,
            playing: true,
            ..EmitterState::default()
        };
        engine.sync_emitter(1, state);
        engine.sync_emitter(
            2,
            EmitterState {
                position: None,
                ..state
            },
        );
        assert_eq!(engine.emitter_mix(1), Some(stereo));
        engine.set_spatialization(Spatialization::Binaural);
        assert_eq!(engine.emitter_mix(1), Some(binaural));
        // A source without a place plays as it did.
        assert_eq!(engine.emitter_mix(2), Some(SpatialMix::centered(1.0)));
    }

    #[test]
    fn headless_engine_clips_emitters_controls_and_retain() {
        let mut engine = AudioEngine::headless();
        assert!(engine.is_headless());
        assert!(!engine.has_clip("torch"));

        let torch = engine.load_clip("torch", vec![1, 2, 3]);
        assert!(engine.has_clip("torch"));
        assert!(engine.play_oneshot(torch, 0.75, Some((Vec3::new(2.0, 0.0, 0.0), 10.0))));
        assert!(!engine.play_oneshot(ClipId::NONE, 1.0, None));

        // Hot-reload clip bytes
        assert_eq!(engine.load_clip("torch", vec![4, 5, 6, 7]), torch);
        assert!(engine.has_clip("torch"));

        engine.sync_emitter(
            1,
            EmitterState {
                clip: torch,
                position: Some(Vec3::new(5.0, 0.0, 0.0)),
                range: 10.0,
                playing: true,
                looping: true,
                ..EmitterState::default()
            },
        );
        engine.sync_emitter(
            2,
            EmitterState {
                clip: torch,
                volume: 0.5,
                playing: true,
                ..EmitterState::default()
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
                clip: torch,
                position: Some(Vec3::new(5.0, 0.0, 0.0)),
                range: 10.0,
                looping: true,
                ..EmitterState::default()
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

    #[test]
    fn clip_ids_survive_reloads_and_play_nothing_once_removed() {
        let mut engine = AudioEngine::headless();
        let torch = engine.load_clip("torch", vec![1]);
        let drip = engine.load_clip(String::from("drip"), vec![2]);
        assert!(!torch.is_none() && torch != drip);
        assert_eq!(engine.clip_id("torch"), Some(torch));
        assert_eq!(engine.load_clip("torch", vec![3]), torch);

        engine.remove_clip("torch");
        assert!(!engine.has_clip("torch"));
        assert_eq!(engine.clip_id("torch"), None);
        assert!(!engine.play_oneshot(torch, 1.0, None));
        assert!(engine.play_oneshot(drip, 1.0, None));

        assert_eq!(engine.load_clip("torch", vec![4]), torch);
        assert!(engine.play_oneshot(torch, 1.0, None));
        assert!(!engine.play_oneshot(ClipId::default(), 1.0, None));
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact: clamp bounds and products of powers of two.
    fn buses_scale_mute_and_pause_only_their_own_emitters() {
        let mut engine = AudioEngine::headless();
        let clip = engine.load_clip("clip", vec![1]);
        for (id, bus) in (1_u64..).zip(Bus::ALL) {
            engine.sync_emitter(
                id,
                EmitterState {
                    clip,
                    bus,
                    playing: true,
                    ..EmitterState::default()
                },
            );
        }
        let gains = |engine: &AudioEngine| {
            [1, 2, 3, 4].map(|id| engine.emitter_mix(id).expect("tracked").gain)
        };
        assert_eq!(gains(&engine), [1.0; 4]);

        engine.set_bus_volume(Bus::Music, 0.5);
        engine.set_master_volume(0.5);
        assert_eq!(gains(&engine), [0.5, 0.5, 0.25, 0.5]);
        assert_eq!(engine.bus_volume(Bus::Music), 0.5);

        engine.set_bus_muted(Bus::Ambience, true);
        engine.set_bus_paused(Bus::Sfx, true);
        assert!(engine.is_bus_muted(Bus::Ambience) && engine.is_bus_paused(Bus::Sfx));
        assert_eq!(gains(&engine), [0.0, 0.0, 0.25, 0.5]);

        engine.set_bus_paused(Bus::Sfx, false);
        engine.set_bus_muted(Bus::Ambience, false);
        for volume in [-1.0, f32::NAN, f32::INFINITY] {
            engine.set_bus_volume(Bus::Ui, volume);
            assert_eq!(engine.bus_volume(Bus::Ui), 0.0);
        }
        assert_eq!(gains(&engine), [0.5, 0.5, 0.25, 0.0]);
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact: clamp bounds and products of powers of two.
    fn doppler_pitch_rises_as_source_and_listener_close_and_falls_as_they_part() {
        let listener = Listener3d::default();
        let ahead = Vec3::new(0.0, 0.0, -10.0);
        let c = 340.0;
        let toward_listener = Vec3::new(0.0, 0.0, 34.0);
        let pitch = |listener_velocity, source_velocity| {
            doppler_pitch(&listener, listener_velocity, ahead, source_velocity, c)
        };
        // A source closing at a tenth of c: c / (c - v).
        assert_close(pitch(Vec3::ZERO, toward_listener), 340.0 / 306.0, 1e-6);
        assert_close(pitch(Vec3::ZERO, -toward_listener), 340.0 / 374.0, 1e-6);
        // A listener closing at a tenth of c: (c + v) / c.
        assert_close(pitch(-toward_listener, Vec3::ZERO), 1.1, 1e-6);
        assert_close(pitch(toward_listener, Vec3::ZERO), 0.9, 1e-6);
        // Moving together, or across the line between them: no shift.
        assert_close(pitch(toward_listener, toward_listener), 1.0, 1e-6);
        assert_close(pitch(Vec3::X * 50.0, Vec3::Y * 80.0), 1.0, 1e-6);
        // Clamped to two octaves either way.
        assert_eq!(pitch(Vec3::ZERO, toward_listener * 20.0), 4.0);
        assert_eq!(pitch(toward_listener * 9.0, Vec3::ZERO), 0.25);

        let still =
            |position, c| doppler_pitch(&listener, Vec3::ZERO, position, toward_listener, c);
        assert_eq!(still(Vec3::ZERO, c), 1.0);
        assert_eq!(still(ahead, 0.0), 1.0);
        assert_eq!(still(ahead, f32::NAN), 1.0);
        assert_eq!(still(Vec3::splat(f32::INFINITY), c), 1.0);
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact: clamp bounds and products of powers of two.
    fn cutoff_falls_geometrically_with_occlusion_and_distant_air() {
        assert_eq!(lowpass_cutoff_hz(0.0, 0.0, 5.0, 10.0), LOWPASS_MAX_HZ);
        assert_eq!(lowpass_cutoff_hz(1.0, 0.0, 5.0, 10.0), LOWPASS_MIN_HZ);
        // Half way between 400 and 20000 Hz in octaves: sqrt(400 * 20000).
        assert_close(lowpass_cutoff_hz(0.5, 0.0, 0.0, 10.0), 2_828.427, 0.01);
        // Air at the edge of the range muffles by 0.35.
        assert_close(
            lowpass_cutoff_hz(0.0, 1.0, 10.0, 10.0),
            20_000.0 * 0.02_f32.powf(0.35),
            0.01,
        );
        assert_eq!(lowpass_cutoff_hz(0.0, 1.0, 0.0, 10.0), LOWPASS_MAX_HZ);
        // A source without a place in the world has no distance to absorb.
        assert_eq!(lowpass_cutoff_hz(0.0, 1.0, 10.0, 0.0), LOWPASS_MAX_HZ);
        assert_eq!(lowpass_cutoff_hz(2.0, 0.0, 0.0, 0.0), LOWPASS_MIN_HZ);
        assert_eq!(
            lowpass_cutoff_hz(f32::NAN, f32::NAN, 1.0, 1.0),
            LOWPASS_MAX_HZ
        );

        let mut engine = AudioEngine::headless();
        let clip = engine.load_clip("hum", vec![1]);
        engine.sync_emitter(
            7,
            EmitterState {
                clip,
                position: Some(Vec3::new(0.0, 0.0, -10.0)),
                range: 20.0,
                air_absorption: 1.0,
                occlusion: 0.25,
                playing: true,
                ..EmitterState::default()
            },
        );
        let expected = |distance| lowpass_cutoff_hz(0.25, 1.0, distance, 20.0);
        assert_eq!(engine.emitter_cutoff_hz(7), Some(expected(10.0)));
        engine.set_listener(Listener3d {
            position: Vec3::new(0.0, 0.0, -5.0),
            ..Listener3d::default()
        });
        engine.update();
        assert_eq!(engine.emitter_cutoff_hz(7), Some(expected(5.0)));
        assert!(engine.emitter_cutoff_hz(8).is_none());
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact: clamp bounds, fallbacks and halvings.
    fn reverb_presets_and_sanitized_rooms_are_what_the_engine_reports() {
        let mut engine = AudioEngine::headless();
        assert_eq!(engine.reverb(), Reverb::OFF);
        assert_eq!(Reverb::default(), Reverb::OFF);
        for preset in [
            Reverb::SMALL_ROOM,
            Reverb::HALL,
            Reverb::CAVERN,
            Reverb::OFF,
        ] {
            engine.set_reverb(preset);
            assert_eq!(engine.reverb(), preset);
        }
        let cases = [
            (
                Reverb {
                    wet: 2.0,
                    decay: 50.0,
                    damping: -1.0,
                    predelay: 1.0,
                },
                Reverb {
                    wet: 1.0,
                    decay: 10.0,
                    damping: 0.0,
                    predelay: 0.25,
                },
            ),
            (
                Reverb {
                    wet: -1.0,
                    decay: 0.0,
                    damping: 2.0,
                    predelay: -1.0,
                },
                Reverb {
                    wet: 0.0,
                    decay: 0.1,
                    damping: 1.0,
                    predelay: 0.0,
                },
            ),
            (
                Reverb {
                    wet: f32::NAN,
                    decay: f32::INFINITY,
                    damping: f32::NAN,
                    predelay: f32::INFINITY,
                },
                Reverb {
                    wet: 0.0,
                    decay: 0.1,
                    damping: 0.5,
                    predelay: 0.0,
                },
            ),
        ];
        for (asked, sanitized) in cases {
            engine.set_reverb(asked);
            assert_eq!(engine.reverb(), sanitized, "{asked:?}");
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact: clamp bounds, fallbacks and halvings.
    fn emitter_reverb_is_its_send_times_wet_and_silent_while_muted_or_paused() {
        let mut engine = AudioEngine::headless();
        let clip = engine.load_clip("drip", vec![1]);
        let sends = [
            (Bus::Sfx, 0.5),
            (Bus::Ambience, 2.0),
            (Bus::Ui, 0.0),
            (Bus::Music, f32::NAN),
        ];
        for (id, (bus, reverb)) in (1_u64..).zip(sends) {
            engine.sync_emitter(
                id,
                EmitterState {
                    clip,
                    bus,
                    reverb,
                    playing: true,
                    ..EmitterState::default()
                },
            );
        }
        let sends = |engine: &AudioEngine| {
            [1, 2, 3, 4].map(|id| engine.emitter_reverb(id).expect("tracked"))
        };
        assert_eq!(sends(&engine), [0.0; 4], "no room by default");
        assert_eq!(EmitterState::default().reverb, 0.0);
        assert_eq!(Oneshot::default().reverb, 0.0);
        assert!(engine.emitter_reverb(9).is_none());

        engine.set_reverb(Reverb::HALL);
        assert_eq!(sends(&engine), [0.2, 0.4, 0.0, 0.0]);

        engine.set_bus_muted(Bus::Sfx, true);
        engine.set_bus_paused(Bus::Ambience, true);
        assert_eq!(sends(&engine), [0.0; 4]);
        engine.set_bus_muted(Bus::Sfx, false);
        engine.set_bus_paused(Bus::Ambience, false);
        assert_eq!(sends(&engine), [0.2, 0.4, 0.0, 0.0]);

        engine.set_muted(true);
        assert_eq!(sends(&engine), [0.0; 4]);
        engine.set_muted(false);
        engine.set_paused(true);
        assert_eq!(sends(&engine), [0.0; 4]);
        engine.set_paused(false);
        assert_eq!(sends(&engine), [0.2, 0.4, 0.0, 0.0]);
    }

    #[test]
    fn retain_emitters_by_keeps_those_the_predicate_accepts() {
        let mut engine = AudioEngine::headless();
        for id in 1..=6 {
            engine.sync_emitter(id, EmitterState::default());
        }
        engine.retain_emitters_by(|id| id % 2 == 0);
        let kept: Vec<u64> = (1..=6)
            .filter(|&id| engine.emitter_mix(id).is_some())
            .collect();
        assert_eq!(kept, [2, 4, 6]);
    }
}
