//! Native playback, rendered offline: an engine or backend mixes at the
//! clips' own sample rate into a buffer the test pulls, so every expected
//! sample is worked out by hand from the clip and the mixing rules in the
//! package README.
//!
//! Clips are 8 kHz, where the 5 ms gain ramp is exactly 40 frames. A 16-bit
//! sample `s` decodes to `s / 32768`, so 16384 is 0.5 and -8192 is -0.25.

mod regions;

use super::{NativeBackend, VoiceControl, pack, unpack};
use crate::engine::is_positional;
use crate::reverb::{COMB_LENGTHS, impulse_response, scaled_length};
use crate::voice::{Cue, VoiceMix, VoiceParams, VoiceStart};
use crate::{
    AudioEngine, Bus, ClipId, EmitterState, LOWPASS_MAX_HZ, Listener3d, Oneshot, Reverb,
    SpatialMix, Spatialization, spatialize,
};
use core::f32::consts::FRAC_1_SQRT_2;
use core::sync::atomic::Ordering;
use glam::Vec3;
use std::sync::Arc;

const LOOP: Cue = Cue {
    looping: true,
    region: None,
    phase: 0.0,
};
const RATE: u32 = 8_000;
/// Frames in the 5 ms gain ramp at [`RATE`].
const RAMP: usize = 40;
const HALF: i16 = 16_384;

/// A 16-bit PCM WAV of `frames` copies of `frame` (one sample per channel).
fn wav(frame: &[i16], frames: usize) -> Vec<u8> {
    let channels = u16::try_from(frame.len()).expect("few channels");
    wav_at(RATE, channels, &frame.repeat(frames))
}

/// A 16-bit PCM WAV at `rate` of interleaved `samples`.
pub(crate) fn wav_at(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len() * 2).expect("small test wav");
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    wav.extend_from_slice(&(channels * 2).to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

/// A one-channel clip at [`RATE`] whose frame `i` is `8 * i`, so the frame
/// a voice reads can be told from the sample it plays: `i / 4096`.
fn ramp(frames: i16) -> Vec<u8> {
    let samples: Vec<i16> = (0..frames).map(|i| i * 8).collect();
    wav_at(RATE, 1, &samples)
}

/// The sample of frame `i` of [`ramp`], at any fractional `i`.
fn ramp_at(i: f32) -> f32 {
    i / 4_096.0
}

fn assert_frame(actual: (f32, f32), expected: (f32, f32), what: &str) {
    assert!(
        (actual.0 - expected.0).abs() <= 1e-6 && (actual.1 - expected.1).abs() <= 1e-6,
        "{what}: expected {expected:?}, got {actual:?}"
    );
}

fn emitter(clip: ClipId, volume: f32, looping: bool) -> EmitterState {
    EmitterState {
        clip,
        volume,
        playing: true,
        looping,
        ..EmitterState::default()
    }
}

/// A clip a backend-level test caches itself.
const CLIP: ClipId = ClipId(1);

/// A voice at `mix` on the default bus, at its own pitch and unfiltered.
fn params(mix: VoiceMix) -> VoiceParams {
    VoiceParams {
        mix,
        bus: Bus::Sfx,
        rate: 1.0,
        cutoff_hz: LOWPASS_MAX_HZ,
        reverb: 0.0,
        direction: Vec3::ZERO,
    }
}

/// What the browser's graph outputs for one frame of a clip. Each gain node
/// scales its input and each merger input sums what is connected to it (Web
/// Audio API, `GainNode` and `ChannelMergerNode`). `web.rs` gives a
/// two-channel clip a gain node from each channel to each output, and any
/// other clip one from its single signal (its channel, or the mean of them)
/// to each output, set from the same [`VoiceMix`] the native voice plays.
fn browser_graph(frame: &[f32], mix: VoiceMix) -> (f32, f32) {
    let gains = mix.gains();
    if let [left, right] = frame {
        (
            gains.ll * left + gains.lr * right,
            gains.rl * left + gains.rr * right,
        )
    } else {
        let signal = frame.iter().sum::<f32>() / f32::from(u8::try_from(frame.len()).unwrap());
        let (left, right) = gains.mono();
        (left * signal, right * signal)
    }
}

#[test]
fn positional_stereo_clip_panned_hard_left_keeps_its_right_channel() {
    // Left channel silent, right channel 0.5. At 4 of a range of 8 the
    // attenuation is (1 - 4/8)^2 = 0.25; hard left puts all of it in the left
    // output, of the clip folded to mono: 0.25 * (0 + 0.5) / 2.
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let right_only = engine.load_clip("right-only", wav(&[0, HALF], 8));
    assert!(engine.play_oneshot(right_only, 1.0, Some((Vec3::new(-4.0, 0.0, 0.0), 8.0))));

    for frame in output.pull(8) {
        assert_frame(frame, (0.0625, 0.0), "right-only clip, hard left");
    }
}

/// One frame of a clip, the volume and place it is played at, and the output
/// frame the mixing rules give.
type Case = (&'static [i16], f32, Option<(Vec3, f32)>, (f32, f32));

#[test]
fn native_and_browser_agree_with_the_mixing_rules_across_pan_and_distance() {
    // cos and sin of 72 degrees: the pan angle (0.6 + 1) * 45 degrees of a
    // source at (3, 0, -4), five units away and 0.6 of the way to the right.
    const COS_72: f32 = 0.309_017;
    const SIN_72: f32 = 0.951_056_5;
    let mono: &[i16] = &[HALF];
    let stereo: &[i16] = &[HALF, -8_192];
    let at = |x: f32, z: f32, range: f32| Some((Vec3::new(x, 0.0, z), range));
    let cases: [Case; 12] = [
        // Not positional: unity per channel, and a stereo clip keeps its image.
        (mono, 0.8, None, (0.4, 0.4)),
        (stereo, 0.8, None, (0.4, -0.2)),
        (stereo, 0.8, at(7.0, 0.0, 0.0), (0.4, -0.2)),
        (mono, 0.8, at(5.0, 0.0, f32::INFINITY), (0.4, 0.4)),
        // Ahead at half the range: 0.25 of the level, 1/sqrt(2) to each side.
        (
            mono,
            1.0,
            at(0.0, -4.0, 8.0),
            (0.125 * FRAC_1_SQRT_2, 0.125 * FRAC_1_SQRT_2),
        ),
        // The stereo clip folds to (0.5 - 0.25) / 2 = 0.125.
        (
            stereo,
            1.0,
            at(0.0, -4.0, 8.0),
            (0.031_25 * FRAC_1_SQRT_2, 0.031_25 * FRAC_1_SQRT_2),
        ),
        (mono, 1.0, at(4.0, 0.0, 8.0), (0.0, 0.125)),
        (stereo, 1.0, at(-4.0, 0.0, 8.0), (0.031_25, 0.0)),
        (
            mono,
            1.0,
            at(3.0, -4.0, 10.0),
            (0.125 * COS_72, 0.125 * SIN_72),
        ),
        (
            stereo,
            2.0,
            at(3.0, -4.0, 10.0),
            (0.0625 * COS_72, 0.0625 * SIN_72),
        ),
        // Out of range, and a range that is not a number: silent.
        (mono, 1.0, at(0.0, -9.0, 8.0), (0.0, 0.0)),
        (mono, 1.0, at(1.0, 0.0, f32::NAN), (0.0, 0.0)),
    ];

    for (index, (clip, volume, place, expected)) in cases.into_iter().enumerate() {
        let what = format!("case {index}");
        let (mut engine, mut output) = AudioEngine::offline(RATE);
        let id = engine.load_clip("clip", wav(clip, 4));
        assert!(engine.play_oneshot(id, volume, place), "{what}");
        for frame in output.pull(4) {
            assert_frame(frame, expected, &what);
        }

        let mix = match place {
            Some((position, range)) => spatialize(
                &Listener3d::default(),
                position,
                range,
                volume,
                Spatialization::Stereo,
            ),
            None => SpatialMix::centered(volume),
        };
        let frame: Vec<f32> = clip.iter().map(|&s| f32::from(s) / 32_768.0).collect();
        let browser = browser_graph(&frame, VoiceMix::new(&mix, is_positional(place), false));
        assert_frame(browser, expected, &format!("{what} in the browser"));
    }
}

#[test]
fn clip_with_more_than_two_channels_folds_to_its_mean() {
    // (0.25 + 0.5 - 0.25 + 1.0) / 4 = 0.375, whether or not it is positional.
    let frame = [0.25, 0.5, -0.25, 1.0];
    let (mut backend, mut output) = NativeBackend::offline(RATE);
    backend.insert_pcm(CLIP, 1, &frame.repeat(4), 4, RATE);

    let centered = VoiceMix {
        left: 1.0,
        right: 1.0,
        positional: false,
        binaural: false,
    };
    let hard_left = VoiceMix {
        left: 1.0,
        right: 0.0,
        positional: true,
        binaural: false,
    };
    for (mix, expected) in [(centered, (0.375, 0.375)), (hard_left, (0.375, 0.0))] {
        let VoiceStart::Started(voice) = backend.start(CLIP, 1, Cue::default(), params(mix), true)
        else {
            panic!("a cached clip starts");
        };
        for played in output.pull(4) {
            assert_frame(played, expected, "four-channel clip");
        }
        assert_frame(
            browser_graph(&frame, mix),
            expected,
            "four-channel clip in the browser",
        );
        drop(voice);
    }
}

#[test]
fn pause_is_heard_without_update_and_holds_the_clip_in_place() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav(&[HALF], 1_000));
    assert!(engine.play_oneshot(tone, 1.0, None));
    for frame in output.pull(100) {
        assert_frame(frame, (0.5, 0.5), "before the pause");
    }

    engine.set_paused(true);
    let fade = output.pull(RAMP);
    assert!(
        fade.windows(2).all(|pair| pair[1].0 < pair[0].0),
        "a pause fades out: {fade:?}"
    );
    assert_eq!(fade[RAMP - 1], (0.0, 0.0), "silent once the ramp ends");
    assert!(
        output.pull(2_000).iter().all(|&frame| frame == (0.0, 0.0)),
        "nothing plays while paused"
    );

    // 100 frames played before the pause and 40 while it faded out: 860 of
    // the 1000 are left, however long the pause lasted.
    engine.set_paused(false);
    let rest = output.pull(2_000);
    let sounding = rest.iter().take_while(|frame| frame.0 > 0.0).count();
    assert_eq!(sounding, 860);
    assert_frame(
        rest[RAMP - 1],
        (0.5, 0.5),
        "back at full level after the ramp",
    );
    assert!(rest[sounding..].iter().all(|&frame| frame == (0.0, 0.0)));
}

#[test]
fn mute_is_heard_without_update_and_lets_the_clip_run_on() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav(&[HALF], 300));
    assert!(engine.play_oneshot(tone, 1.0, None));
    output.pull(100);

    engine.set_muted(true);
    let muted = output.pull(100);
    assert_eq!(muted[RAMP - 1], (0.0, 0.0));
    assert!(muted[RAMP..].iter().all(|&frame| frame == (0.0, 0.0)));

    // Unlike a pause, the clip kept running: 200 of its 300 frames are gone.
    engine.set_muted(false);
    let rest = output.pull(300);
    assert_eq!(rest.iter().take_while(|frame| frame.0 > 0.0).count(), 100);
}

#[test]
fn gain_change_is_heard_without_update_as_a_ramp_not_a_step() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav(&[HALF], 16));
    engine.sync_emitter(1, emitter(tone, 1.0, true));
    assert_frame(output.pull(10)[9], (0.5, 0.5), "full level");

    // 0.5 to 0.1 over 40 frames: 0.01 a frame, 0.3 half way.
    engine.set_master_volume(0.2);
    let ramp = output.pull(RAMP + 10);
    let mut previous = 0.5;
    for &(left, right) in &ramp[..RAMP] {
        assert!((left - right).abs() <= 1e-6);
        let drop = previous - left;
        assert!(
            (0.0099..=0.0101).contains(&drop),
            "each frame moves one fortieth of the change, not {drop}"
        );
        previous = left;
    }
    assert_frame(ramp[RAMP / 2 - 1], (0.3, 0.3), "half way");
    for &frame in &ramp[RAMP - 1..] {
        assert_frame(frame, (0.1, 0.1), "at and after the ramp's end");
    }
}

#[test]
fn removed_emitter_fades_out_and_its_voice_ends() {
    let (mut backend, mut output) = NativeBackend::offline(RATE);
    backend.load_clip(CLIP, 1, wav(&[HALF], 16));
    let mix = VoiceMix {
        left: 1.0,
        right: 1.0,
        positional: false,
        binaural: false,
    };
    let VoiceStart::Started(voice) = backend.start(CLIP, 1, LOOP, params(mix), false) else {
        panic!("a decoded clip starts");
    };
    output.pull(10);
    assert_eq!(
        backend.sample_owners(CLIP),
        Some(2),
        "the cache and the voice"
    );

    drop(voice);
    let fade = output.pull(RAMP + 1);
    assert!(
        (fade[0].0 - 0.4875).abs() <= 1e-6,
        "one fortieth down, not cut"
    );
    assert_eq!(fade[RAMP - 1], (0.0, 0.0));
    assert_eq!(
        backend.sample_owners(CLIP),
        Some(1),
        "the mixer let the voice go"
    );
}

#[test]
fn clip_is_decoded_once_and_shared_by_every_voice() {
    let (mut backend, mut output) = NativeBackend::offline(RATE);
    backend.load_clip(CLIP, 7, wav(&[HALF / 2, -4_096], 3));
    assert_eq!(
        backend.decoded(CLIP),
        Some((vec![0.25, -0.125, 0.25, -0.125, 0.25, -0.125], 2, RATE))
    );
    assert_eq!(backend.sample_owners(CLIP), Some(1));

    let mix = VoiceMix {
        left: 1.0,
        right: 1.0,
        positional: false,
        binaural: false,
    };
    let voices: Vec<_> = (0..3)
        .map(|_| backend.start(CLIP, 7, LOOP, params(mix), true))
        .collect();
    assert!(
        voices
            .iter()
            .all(|start| matches!(start, VoiceStart::Started(_)))
    );
    // Each voice holds the cached samples themselves, not a decode of its own.
    assert_eq!(backend.sample_owners(CLIP), Some(4));
    assert_frame(
        output.pull(1)[0],
        (0.75, -0.375),
        "three voices of one clip",
    );

    // Another revision's voices cannot start from this one's samples.
    assert!(matches!(
        backend.start(CLIP, 8, LOOP, params(mix), true),
        VoiceStart::Unavailable
    ));
}

#[test]
fn undecodable_clip_is_loaded_but_never_plays() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let noise = engine.load_clip("noise", vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let empty = engine.load_clip("empty", Vec::new());
    assert!(engine.has_clip("noise") && engine.has_clip("empty"));
    assert!(!engine.play_oneshot(noise, 1.0, None));
    assert!(!engine.play_oneshot(empty, 1.0, None));
    engine.sync_emitter(1, emitter(noise, 1.0, true));
    engine.update();
    assert_eq!(engine.held_voices(), 0);
    assert!(output.pull(8).iter().all(|&frame| frame == (0.0, 0.0)));
}

#[test]
fn finished_emitter_releases_its_voice_and_waits_to_be_played_again() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let blip = engine.load_clip("blip", wav(&[HALF], 50));
    engine.sync_emitter(1, emitter(blip, 1.0, false));
    assert_eq!(engine.held_voices(), 1);

    let played = output.pull(60);
    assert!(played[..50].iter().all(|&frame| frame == (0.5, 0.5)));
    assert!(played[50..].iter().all(|&frame| frame == (0.0, 0.0)));

    // The clip is over: its voice is let go, and it does not start again
    // while the emitter is merely kept in sync.
    engine.update();
    assert_eq!(engine.held_voices(), 0);
    engine.sync_emitter(1, emitter(blip, 1.0, false));
    engine.update();
    assert_eq!(engine.held_voices(), 0);
    assert!(output.pull(60).iter().all(|&frame| frame == (0.0, 0.0)));

    // Stopping and playing it again does.
    engine.sync_emitter(
        1,
        EmitterState {
            playing: false,
            ..emitter(blip, 1.0, false)
        },
    );
    engine.sync_emitter(1, emitter(blip, 1.0, false));
    assert_eq!(engine.held_voices(), 1);
    assert!(output.pull(50).iter().all(|&frame| frame == (0.5, 0.5)));
}

#[test]
fn oneshots_stop_at_64_and_a_louder_one_takes_the_quietest_place() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    // 1/64 a sample, so that 64 of them stay below the limiter's full scale.
    let tone = engine.load_clip("tone", wav(&[512], 4_000));
    // Volumes 1/64, 2/64 ... 64/64.
    for step in 1_u8..=64 {
        assert!(engine.play_oneshot(tone, f32::from(step) / 64.0, None));
    }
    assert_eq!(engine.held_voices(), 64);

    // Quieter than every one sounding: not played.
    assert!(!engine.play_oneshot(tone, 1.0 / 128.0, None));
    // As loud as the quietest: not louder, so not played either.
    assert!(!engine.play_oneshot(tone, 1.0 / 64.0, None));
    assert_eq!(engine.held_voices(), 64);
    // (1 + 2 + ... + 64) / 64 = 32.5 of volume, at 1/64 a sample.
    assert_frame(
        output.pull(1)[0],
        (0.507_812_5, 0.507_812_5),
        "64 one-shots",
    );

    // Louder: it takes the place of the 1/64 one, which fades out.
    assert!(engine.play_oneshot(tone, 1.0, None));
    assert_eq!(engine.held_voices(), 64);
    // (2 + 3 + ... + 64) / 64 + 1 = 33.484375 of volume.
    let after = output.pull(RAMP + 1)[RAMP];
    assert!(
        (after.0 - 0.523_193_36).abs() <= 1e-6 && (after.1 - 0.523_193_36).abs() <= 1e-6,
        "the quietest gave way: {after:?}"
    );

    // Ones that have finished make room without anyone giving way.
    output.pull(4_000);
    assert!(engine.play_oneshot(tone, 1.0 / 128.0, None));
    assert_eq!(engine.held_voices(), 1);
}

#[test]
fn locked_output_drops_oneshots_instead_of_keeping_them_to_play_late() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav(&[HALF], 100));

    // As in a browser before the user has interacted with the page.
    output.set_locked(true);
    for _ in 0..200 {
        assert!(!engine.play_oneshot(tone, 1.0, None));
    }
    engine.update();
    assert_eq!(engine.held_voices(), 0);

    // Once it runs, none of them is heard, and a new one is.
    output.set_locked(false);
    engine.update();
    assert!(output.pull(100).iter().all(|&frame| frame == (0.0, 0.0)));
    assert!(engine.play_oneshot(tone, 1.0, None));
    assert_frame(output.pull(1)[0], (0.5, 0.5), "a one-shot after the unlock");
}

#[test]
fn packed_mix_keeps_both_gains_and_the_positional_flag() {
    let gains = [
        0.0,
        f32::MIN_POSITIVE,
        0.25,
        FRAC_1_SQRT_2,
        1.0,
        37.5,
        f32::MAX,
    ];
    for left in gains {
        for right in gains {
            for (positional, binaural) in [(false, false), (true, false), (true, true)] {
                let mix = VoiceMix {
                    left,
                    right,
                    positional,
                    binaural,
                };
                assert_eq!(unpack(pack(mix)), mix);
            }
        }
    }
}

#[test]
fn audio_thread_never_reads_half_of_a_gain_update() {
    // One thread swaps a voice between hard left and hard right while another
    // reads it. Any other pair is half of each update.
    let hard_left = VoiceMix {
        left: 1.0,
        right: 0.0,
        positional: true,
        binaural: false,
    };
    let hard_right = VoiceMix {
        left: 0.0,
        right: 1.0,
        positional: false,
        binaural: false,
    };
    let control = Arc::new(VoiceControl::new(params(hard_left)));
    let voice = super::NativeVoice {
        control: Arc::clone(&control),
    };
    let writer = std::thread::spawn(move || {
        for _ in 0..100_000 {
            voice.set(params(hard_right));
            voice.set(params(hard_left));
        }
    });
    for _ in 0..100_000 {
        let seen = unpack(control.mix.load(Ordering::Relaxed));
        assert!(
            seen == hard_left || seen == hard_right,
            "torn update: {seen:?}"
        );
    }
    writer.join().expect("writer finishes");
}

#[test]
fn paused_bus_holds_its_voices_while_other_buses_play() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let effect = engine.load_clip("effect", wav(&[HALF], 1_000));
    let click = engine.load_clip("click", wav(&[HALF / 2], 16));
    assert!(engine.play_oneshot(effect, 1.0, None));
    engine.sync_emitter(
        1,
        EmitterState {
            bus: Bus::Ui,
            ..emitter(click, 1.0, true)
        },
    );
    for frame in output.pull(100) {
        assert_frame(frame, (0.75, 0.75), "both buses");
    }

    engine.set_bus_paused(Bus::Sfx, true);
    assert!(engine.is_bus_paused(Bus::Sfx) && !engine.is_bus_paused(Bus::Ui));
    let fade = output.pull(RAMP);
    assert!(
        fade.windows(2).all(|pair| pair[1].0 < pair[0].0),
        "the effect fades out: {fade:?}"
    );
    for frame in output.pull(2_000) {
        assert_frame(frame, (0.25, 0.25), "the interface plays on alone");
    }

    // 100 frames played and 40 faded out: 860 of the 1000 are left.
    engine.set_bus_paused(Bus::Sfx, false);
    let rest = output.pull(2_000);
    let sounding = rest
        .iter()
        .take_while(|frame| frame.0 > 0.25 + 1e-6)
        .count();
    assert_eq!(sounding, 860);
    assert_frame(rest[RAMP - 1], (0.75, 0.75), "both again after the ramp");
    for &frame in &rest[sounding..] {
        assert_frame(frame, (0.25, 0.25), "the effect has ended");
    }
}

#[test]
fn bus_volume_and_mute_reach_only_their_own_voices() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav(&[HALF], 16));
    engine.sync_emitter(1, emitter(tone, 1.0, true));
    engine.sync_emitter(
        2,
        EmitterState {
            bus: Bus::Music,
            ..emitter(tone, 1.0, true)
        },
    );
    engine.set_bus_volume(Bus::Music, 0.5);
    engine.set_master_volume(0.5);
    // Effects 0.5 * 0.5, music 0.5 * 0.5 * 0.5.
    assert_frame(output.pull(RAMP + 1)[RAMP], (0.375, 0.375), "bus volume");
    engine.set_bus_muted(Bus::Sfx, true);
    assert_frame(output.pull(RAMP + 1)[RAMP], (0.125, 0.125), "effects muted");
    engine.set_bus_muted(Bus::Sfx, false);
    engine.set_bus_muted(Bus::Music, true);
    assert_frame(output.pull(RAMP + 1)[RAMP], (0.25, 0.25), "music muted");
}

#[test]
fn pitch_two_reads_every_other_frame_in_half_the_time() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("ramp", ramp(1_000));
    let options = crate::Oneshot {
        pitch: 2.0,
        ..crate::Oneshot::default()
    };
    assert!(engine.play_oneshot_with(clip, options));
    let played = output.pull(600);
    for (n, &frame) in played[..500].iter().enumerate() {
        let expected = ramp_at(2.0 * f32::from(u16::try_from(n).unwrap()));
        assert_frame(frame, (expected, expected), "frame 2n");
    }
    assert!(played[500..].iter().all(|&frame| frame == (0.0, 0.0)));
}

#[test]
fn pitch_half_interpolates_between_frames_for_twice_the_time() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("ramp", ramp(1_000));
    let options = crate::Oneshot {
        pitch: 0.5,
        ..crate::Oneshot::default()
    };
    assert!(engine.play_oneshot_with(clip, options));
    let played = output.pull(2_100);
    // Positions 0, 0.5, 1 ... 998.5 lie on the ramp; 999 and 999.5 hold its
    // last frame, and the clip ends after 2000 frames.
    for (n, &frame) in played[..1_998].iter().enumerate() {
        let expected = ramp_at(0.5 * f32::from(u16::try_from(n).unwrap()));
        assert_frame(frame, (expected, expected), "frame n / 2");
    }
    assert_frame(
        played[1_999],
        (ramp_at(999.0), ramp_at(999.0)),
        "last frame",
    );
    assert!(played[2_000..].iter().all(|&frame| frame == (0.0, 0.0)));
}

#[test]
fn emitter_pitch_changes_without_restarting_its_clip() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("ramp", ramp(1_000));
    engine.sync_emitter(1, emitter(clip, 1.0, true));
    output.pull(100);
    engine.sync_emitter(
        1,
        EmitterState {
            pitch: 2.0,
            ..emitter(clip, 1.0, true)
        },
    );
    for (n, frame) in (0_u16..).zip(output.pull(10)) {
        let expected = ramp_at(100.0 + 2.0 * f32::from(n));
        assert_frame(frame, (expected, expected), "on from frame 100");
    }
}

#[test]
fn start_phase_starts_a_voice_part_way_through_its_clip() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("ramp", ramp(1_000));
    let options = crate::Oneshot {
        start_phase: 0.5,
        ..crate::Oneshot::default()
    };
    assert!(engine.play_oneshot_with(clip, options));
    let played = output.pull(600);
    assert_frame(played[0], (ramp_at(500.0), ramp_at(500.0)), "frame 500");
    assert_eq!(played.iter().take_while(|frame| frame.0 > 0.0).count(), 500);

    // A looping emitter wraps a phase past the end.
    engine.sync_emitter(
        1,
        EmitterState {
            start_phase: 1.25,
            ..emitter(clip, 1.0, true)
        },
    );
    assert_frame(
        output.pull(1)[0],
        (ramp_at(250.0), ramp_at(250.0)),
        "frame 250",
    );
}

#[test]
fn invalid_pitch_holds_a_voice_silent_until_it_is_valid_again() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("ramp", ramp(1_000));
    engine.sync_emitter(1, emitter(clip, 1.0, true));
    output.pull(100);
    for pitch in [0.0, -1.0, f32::NAN] {
        engine.sync_emitter(
            1,
            EmitterState {
                pitch,
                ..emitter(clip, 1.0, true)
            },
        );
        assert_eq!(engine.emitter_mix(1), Some(SpatialMix::SILENT));
        assert!(
            output.pull(RAMP + 100)[RAMP..]
                .iter()
                .all(|&f| f == (0.0, 0.0))
        );
    }
    engine.sync_emitter(1, emitter(clip, 1.0, true));
    let back = output.pull(RAMP + 1)[RAMP];
    let expected = ramp_at(100.0 + 40.0);
    assert_frame(back, (expected, expected), "on from where it stopped");
}

/// Amplitude of the `hz` component of `signal` at `rate`, by one bin of a
/// discrete Fourier transform over a whole number of its periods.
fn amplitude(signal: &[f32], hz: f64, rate: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &x) in (0_u32..).zip(signal) {
        let angle = core::f64::consts::TAU * hz * f64::from(n) / rate;
        re += f64::from(x) * angle.cos();
        im += f64::from(x) * angle.sin();
    }
    2.0 * re.hypot(im) / f64::from(u32::try_from(signal.len()).unwrap())
}

#[test]
fn occlusion_low_passes_a_voice_and_none_leaves_it_untouched() {
    const HIGH_RATE: u32 = 48_000;
    let rate = f64::from(HIGH_RATE);
    // A quarter of 200 Hz and a quarter of 6 kHz, for one second.
    let samples: Vec<i16> = (0..HIGH_RATE)
        .map(|n| {
            let t = f64::from(n) / rate;
            let x = 0.25 * (core::f64::consts::TAU * 200.0 * t).sin()
                + 0.25 * (core::f64::consts::TAU * 6_000.0 * t).sin();
            #[allow(clippy::cast_possible_truncation)]
            let sample = (x * 32_767.0).round() as i16;
            sample
        })
        .collect();
    let db = |out: f64, input: f64| 20.0 * (out / input).log10();

    for (occlusion, low_db, high_db) in [
        (0.0, (-0.05, 0.05), (-0.05, 0.05)),
        (1.0, (-1.0, 0.0), (-200.0, -20.0)),
    ] {
        let (mut engine, mut output) = AudioEngine::offline(HIGH_RATE);
        let clip = engine.load_clip("chord", wav_at(HIGH_RATE, 1, &samples));
        engine.sync_emitter(
            1,
            EmitterState {
                occlusion,
                ..emitter(clip, 1.0, true)
            },
        );
        // Past the filter's settling; 24000 frames hold whole periods of both.
        let left: Vec<f32> = output.pull(28_800)[4_800..]
            .iter()
            .map(|frame| frame.0)
            .collect();
        let input: Vec<f32> = samples[4_800..28_800]
            .iter()
            .map(|&s| f32::from(s) / 32_768.0)
            .collect();
        let low = db(
            amplitude(&left, 200.0, rate),
            amplitude(&input, 200.0, rate),
        );
        let high = db(
            amplitude(&left, 6_000.0, rate),
            amplitude(&input, 6_000.0, rate),
        );
        assert!(
            (low_db.0..=low_db.1).contains(&low),
            "200 Hz at occlusion {occlusion}: {low} dB"
        );
        assert!(
            (high_db.0..=high_db.1).contains(&high),
            "6 kHz at occlusion {occlusion}: {high} dB"
        );
    }
}

#[test]
fn filter_engages_and_releases_without_stepping_a_steady_signal() {
    // A steady level passes a low-pass whole at every cutoff, so any step
    // here is the filter starting from or leaving the wrong state.
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav(&[HALF], 16));
    engine.sync_emitter(1, emitter(tone, 1.0, true));
    output.pull(10);
    for occlusion in [1.0, 0.0, 0.5] {
        engine.sync_emitter(
            1,
            EmitterState {
                occlusion,
                ..emitter(tone, 1.0, true)
            },
        );
        for frame in output.pull(200) {
            assert!(
                (frame.0 - 0.5).abs() < 1e-4 && (frame.1 - 0.5).abs() < 1e-4,
                "occlusion {occlusion}: {frame:?}"
            );
        }
    }
}

/// A short dry burst: eight frames of 0.5, played centred with all of it
/// sent to the reverb. The reverb's tail starts after its shortest comb, far
/// past the burst, so every frame from [`BURST`] on is tail alone.
fn burst_tail(room: Reverb, send: f32, frames: usize) -> Vec<(f32, f32)> {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    engine.set_reverb(room);
    let burst = engine.load_clip("burst", wav(&[HALF], BURST));
    assert!(engine.play_oneshot_with(
        burst,
        Oneshot {
            reverb: send,
            ..Oneshot::default()
        }
    ));
    let played = output.pull(frames);
    for &frame in &played[..BURST] {
        assert_frame(frame, (0.5, 0.5), "the dry burst");
    }
    played[BURST..].to_vec()
}

/// Frames in [`burst_tail`]'s burst.
const BURST: usize = 8;

/// A room at full `wet` with neither pre-delay nor colour of its own.
const PLAIN_ROOM: Reverb = Reverb {
    wet: 1.0,
    decay: 1.0,
    damping: 0.5,
    predelay: 0.0,
};

fn energy(frames: &[(f32, f32)]) -> f64 {
    frames
        .iter()
        .map(|&(l, r)| f64::from(l).powi(2) + f64::from(r).powi(2))
        .sum()
}

#[test]
fn no_send_or_no_room_leaves_nothing_after_the_dry_burst() {
    for (room, send) in [(Reverb::HALL, 0.0), (Reverb::OFF, 1.0)] {
        let tail = burst_tail(room, send, 8_000);
        assert!(
            tail.iter().all(|&frame| frame == (0.0, 0.0)),
            "{room:?} at send {send}"
        );
    }
}

#[test]
fn predelay_holds_the_tail_back_by_exactly_its_length() {
    // The tail first sounds once the burst has crossed the pre-delay and the
    // left channel's shortest comb.
    let comb = scaled_length(COMB_LENGTHS[0], RATE);
    for (predelay, delay_frames) in [(0.0, 0), (0.05, 400)] {
        let tail = burst_tail(
            Reverb {
                predelay,
                ..PLAIN_ROOM
            },
            1.0,
            8_000,
        );
        let onset = delay_frames + comb - BURST;
        assert!(
            tail[..onset].iter().all(|&frame| frame == (0.0, 0.0)),
            "silent before the pre-delay of {predelay} s and the first comb"
        );
        assert!(tail[onset].0 != 0.0, "sounding at frame {onset}");
        assert!(
            energy(&tail[4_000..]) > 1e-6,
            "still ringing half a second after the burst"
        );
        // A centred source rings differently on each side.
        let (l, r): (Vec<f64>, Vec<f64>) = tail[onset..]
            .iter()
            .map(|&(l, r)| (f64::from(l), f64::from(r)))
            .unzip();
        let dot: f64 = l.iter().zip(&r).map(|(a, b)| a * b).sum();
        let norm = l.iter().map(|a| a * a).sum::<f64>() * r.iter().map(|b| b * b).sum::<f64>();
        let correlation = dot / norm.sqrt();
        assert!(
            correlation.abs() < 0.5,
            "left and right correlate by {correlation}"
        );
    }
}

#[test]
fn a_cavern_rings_on_long_after_a_small_room_and_damping_dulls_the_tail() {
    // Half a second after the burst: a 3.4 s decay has fallen about 9 dB, a
    // 0.45 s one about 67 dB.
    let at_half_second = |room: Reverb| {
        let tail = burst_tail(Reverb { wet: 1.0, ..room }, 1.0, 4_800);
        energy(&tail[4_000 - BURST..])
    };
    let cavern = at_half_second(Reverb::CAVERN);
    let small = at_half_second(Reverb::SMALL_ROOM);
    assert!(
        cavern > 1e4 * small,
        "cavern {cavern} against small room {small}"
    );

    // The share of the tail's energy in its sample-to-sample change, which
    // grows with its high frequencies.
    let brightness = |damping: f32| {
        let room = Reverb {
            decay: 1.6,
            damping,
            ..PLAIN_ROOM
        };
        let tail = burst_tail(room, 1.0, 4_800);
        let window = &tail[2_400..];
        let change: f64 = window
            .windows(2)
            .map(|pair| f64::from(pair[1].0 - pair[0].0).powi(2))
            .sum();
        let level: f64 = window.iter().map(|frame| f64::from(frame.0).powi(2)).sum();
        change / level
    };
    let bright = brightness(0.0);
    let damped = brightness(1.0);
    assert!(
        damped < 0.5 * bright,
        "damped {damped} against bright {bright}"
    );
}

/// The largest step between consecutive output frames, on either channel.
fn largest_step(frames: &[(f32, f32)]) -> f32 {
    frames
        .windows(2)
        .map(|pair| {
            (pair[1].0 - pair[0].0)
                .abs()
                .max((pair[1].1 - pair[0].1).abs())
        })
        .fold(0.0, f32::max)
}

/// A live change [`room_and_send_changes_never_step_a_steady_tone`] makes.
enum Change {
    Room(Reverb),
    Send(f32),
}

#[test]
fn room_and_send_changes_never_step_a_steady_tone() {
    // One period of 100 Hz, looped: in a settled room it and its tail are
    // 100 Hz sines, which move by at most 2 * pi * 100 / 8000 of their
    // amplitude a frame. A change that stepped the wet level, the send or
    // the pre-delay would jump by a share of the tail's whole amplitude
    // within the change's ramp; a smooth one moves no faster there than
    // either room does on its own.
    const PERIOD: usize = 80;
    let samples: Vec<i16> = (0..PERIOD)
        .map(|n| {
            let phase = core::f64::consts::TAU * f64::from(u8::try_from(n).unwrap())
                / f64::from(u8::try_from(PERIOD).unwrap());
            #[allow(clippy::cast_possible_truncation)]
            let sample = (phase.sin() * 6_000.0).round() as i16;
            sample
        })
        .collect();
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let tone = engine.load_clip("tone", wav_at(RATE, 1, &samples));
    engine.set_reverb(Reverb::SMALL_ROOM);
    let state = |reverb| EmitterState {
        reverb,
        ..emitter(tone, 1.0, true)
    };
    engine.sync_emitter(1, state(1.0));
    // Two seconds: a 0.45 s decay has fallen far below a sample's precision.
    output.pull(15_200);
    let settled = output.pull(800);
    let natural = largest_step(&settled);
    let peak = settled.iter().map(|f| f.0.abs()).fold(0.0, f32::max);
    assert!(peak > 0.1 && natural < 0.1 * peak, "{natural} of {peak}");

    let changes = [
        (
            "wetter",
            Change::Room(Reverb {
                wet: 0.6,
                ..Reverb::SMALL_ROOM
            }),
        ),
        ("send down", Change::Send(0.0)),
        ("send up", Change::Send(1.0)),
        ("into a hall", Change::Room(Reverb::HALL)),
        ("into a cavern", Change::Room(Reverb::CAVERN)),
        ("off", Change::Room(Reverb::OFF)),
    ];
    let mut before = settled;
    for (what, change) in changes {
        let last = before[before.len() - 1];
        match change {
            Change::Room(room) => engine.set_reverb(room),
            Change::Send(send) => engine.sync_emitter(1, state(send)),
        }
        let mut ramp = vec![last];
        ramp.extend(output.pull(RAMP + 1));
        let after = output.pull(800);
        let own = largest_step(&before).max(largest_step(&after));
        let step = largest_step(&ramp);
        assert!(
            step <= 1.5 * own,
            "{what}: a step of {step} where the rooms move by {own}"
        );
        output.pull(7_200);
        before = output.pull(800);
    }
}

#[test]
fn repeating_the_room_in_effect_changes_nothing() {
    let (mut engine, _output) = AudioEngine::offline(RATE);
    engine.set_reverb(Reverb::HALL);
    engine.set_reverb(Reverb::HALL);
    // Sanitized to the same room.
    engine.set_reverb(Reverb {
        wet: 0.4,
        decay: 1.6,
        damping: 0.4,
        predelay: 0.025,
    });
    assert_eq!(engine.room_changes(), 1);
    engine.set_reverb(Reverb::OFF);
    assert_eq!(engine.room_changes(), 2);
}

#[test]
fn limiter_holds_overlapping_voices_to_full_scale_and_recovers_to_unity() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let bed = engine.load_clip("bed", wav(&[HALF / 4], 16));
    engine.sync_emitter(1, emitter(bed, 1.0, true));
    // One normal voice passes untouched.
    assert!(
        output
            .pull(100)
            .iter()
            .all(|&frame| frame == (0.125, 0.125))
    );

    // Six one-shots of (0.9, 0.45) over the bed: (5.525, 2.825) in all.
    let hit = engine.load_clip("hit", wav(&[29_491, 14_746], 400));
    for _ in 0..6 {
        assert!(engine.play_oneshot(hit, 1.0, None));
    }
    let (l, r) = (
        6.0 * 29_491.0 / 32_768.0 + 0.125,
        6.0 * 14_746.0 / 32_768.0 + 0.125,
    );
    for frame in output.pull(400) {
        assert!(
            (frame.0 - 1.0).abs() <= 1e-6 && frame.0 <= 1.0 && frame.1 <= 1.0,
            "the louder side held at full scale: {frame:?}"
        );
        assert!(
            (frame.1 / frame.0 - r / l).abs() <= 1e-5,
            "the stereo balance held: {frame:?}"
        );
    }

    // The bed alone comes back smoothly: its gain recovers by at most
    // 1 - exp(-1 / (0.05 * 8000)) of the way to unity a frame.
    let recovery = output.pull(8_000);
    let most = 0.125 * (1.0 - (-1.0_f32 / 400.0).exp()) + 1e-7;
    for pair in recovery.windows(2) {
        let rise = pair[1].0 - pair[0].0;
        assert!((0.0..=most).contains(&rise), "rose by {rise}");
        assert!((pair[1].0 - pair[1].1).abs() <= f32::EPSILON);
    }
    assert!(recovery[0].0 < 0.05, "still limited: {:?}", recovery[0]);
    assert!(
        recovery[7_000..]
            .iter()
            .all(|&frame| frame == (0.125, 0.125)),
        "back at unity"
    );
}

#[test]
fn clip_at_another_rate_plays_at_its_own_pitch_and_length() {
    // A 16 kHz clip on an 8 kHz output: every other frame, in half the frames.
    let samples: Vec<i16> = (0..1_000).map(|i| i * 8).collect();
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let fast = engine.load_clip("fast", wav_at(16_000, 1, &samples));
    assert!(engine.play_oneshot(fast, 1.0, None));
    let played = output.pull(600);
    for (n, &frame) in (0_u16..).zip(&played[..500]) {
        let expected = ramp_at(2.0 * f32::from(n));
        assert_frame(frame, (expected, expected), "frame 2n of the 16 kHz clip");
    }
    assert!(played[500..].iter().all(|&frame| frame == (0.0, 0.0)));

    // An 8 kHz clip on a 16 kHz output: between every frame, in twice the
    // frames.
    let (mut engine, mut output) = AudioEngine::offline(16_000);
    let slow = engine.load_clip("slow", ramp(1_000));
    assert!(engine.play_oneshot(slow, 1.0, None));
    let played = output.pull(2_100);
    for (n, &frame) in (0_u16..).zip(&played[..1_998]) {
        let expected = ramp_at(0.5 * f32::from(n));
        assert_frame(frame, (expected, expected), "frame n / 2 of the 8 kHz clip");
    }
    assert!(played[2_000..].iter().all(|&frame| frame == (0.0, 0.0)));
}

#[test]
fn browser_impulse_response_is_the_live_reverb_heard_through_a_convolver() {
    // The browser convolves the send bus's mono down-mix with the impulse
    // response; the native reverb runs live. Both must hear a burst alike.
    let room = Reverb {
        predelay: 0.01,
        ..PLAIN_ROOM
    };
    let tail = burst_tail(room, 1.0, 4_000);
    let [ir_left, ir_right] = impulse_response(RATE, room);
    for (n, &(left, right)) in (BURST..).zip(&tail).take(3_000) {
        // Down-mix (0.5 + 0.5) / 2 for each of the burst's frames.
        let convolved = |ir: &[f32]| -> f32 {
            (n + 1 - BURST..=n)
                .map(|k| 0.5 * ir.get(k).copied().unwrap_or(0.0))
                .sum()
        };
        assert!(
            (left - convolved(&ir_left)).abs() <= 1e-5
                && (right - convolved(&ir_right)).abs() <= 1e-5,
            "frame {n}: live {:?}, convolved {:?}",
            (left, right),
            (convolved(&ir_left), convolved(&ir_right))
        );
    }
}
