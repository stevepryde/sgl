//! The head filters against the KEMAR data as `scripts/kemar-hrtf.ts`
//! documents its layout, and against what a head does to sound.

use super::{BinauralFilter, DATA, DATA_TAPS, HrtfSet, pack_direction};
use crate::native::tests::wav_at;
use crate::{AudioEngine, EmitterState, Spatialization};
use core::f32::consts::FRAC_1_SQRT_2;
use core::f64::consts::TAU;
use glam::Vec3;
use std::sync::Arc;

/// The stored left and right responses of `position`, read straight from
/// the data file: little-endian `f32`, each position's left then right
/// ear's 64 samples.
fn stored(position: usize) -> (Vec<f32>, Vec<f32>) {
    let read = |ear: usize| {
        let start = (position * 2 + ear) * DATA_TAPS * 4;
        DATA[start..start + DATA_TAPS * 4]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect()
    };
    (read(0), read(1))
}

/// Stored positions below elevation 0: rows -40 to -10 hold 29, 31, 37 and
/// 37 (their measurements from 0 to 180 degrees).
const ELEVATION_0: usize = 29 + 31 + 37 + 37;
/// The last stored position, the one overhead.
const OVERHEAD: usize = 367;

fn response(set: &HrtfSet, azimuth: f32, elevation: f32) -> (Vec<f32>, Vec<f32>, [f32; 2]) {
    let mut left = vec![0.0; set.taps()];
    let mut right = vec![0.0; set.taps()];
    let delays = set.response(azimuth, elevation, &mut left, &mut right);
    (left, right, delays)
}

fn energy(samples: &[f32]) -> f64 {
    samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum()
}

#[test]
#[allow(clippy::float_cmp)] // Exact: a measured direction takes one response at weight 1.
fn measured_directions_take_their_responses_and_the_left_mirrors_the_right() {
    let set = HrtfSet::new(44_100);
    // Elevation 0 is measured every 5 degrees, so azimuth 45 is its tenth.
    let (left, right) = stored(ELEVATION_0 + 9);
    let (at_left, at_right, _) = response(&set, 45.0, 0.0);
    assert_eq!(
        (at_left.as_slice(), at_right.as_slice()),
        (&left[..], &right[..])
    );
    // 45 degrees to the left: the same responses, ears swapped.
    let (mirror_left, mirror_right, _) = response(&set, 315.0, 0.0);
    assert_eq!((mirror_left, mirror_right), (right, left));

    let (overhead_left, overhead_right) = stored(OVERHEAD);
    for azimuth in [0.0, 123.0, 300.0] {
        let (left, right, _) = response(&set, azimuth, 90.0);
        for (actual, expected) in left
            .iter()
            .zip(&overhead_left)
            .chain(right.iter().zip(&overhead_right))
        {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "overhead from azimuth {azimuth}"
            );
        }
    }
    // Below the lowest row, -40 degrees, its responses hold.
    assert_eq!(response(&set, 0.0, -70.0).0, stored(0).0);
}

#[test]
fn between_measurements_the_responses_blend_linearly() {
    let set = HrtfSet::new(44_100);
    let halfway = |a: &[f32], b: &[f32]| -> Vec<f32> {
        a.iter().zip(b).map(|(a, b)| 0.5 * (a + b)).collect()
    };
    let close = |actual: &[f32], expected: &[f32], what: &str| {
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() <= 1e-6, "{what} tap {index}: {a} vs {e}");
        }
    };
    let (ahead, ahead_right) = stored(ELEVATION_0);
    let (five, five_right) = stored(ELEVATION_0 + 1);
    let (left, right, _) = response(&set, 2.5, 0.0);
    close(&left, &halfway(&ahead, &five), "azimuth 2.5, left");
    close(
        &right,
        &halfway(&ahead_right, &five_right),
        "azimuth 2.5, right",
    );

    // Elevation 10 follows elevation 0's 37 stored positions.
    let (ten, _) = stored(ELEVATION_0 + 37);
    close(
        &response(&set, 0.0, 5.0).0,
        &halfway(&ahead, &ten),
        "elevation 5",
    );
    // Just short of a full turn lies between 355 degrees and ahead; 355
    // degrees is 5 degrees mirrored, ears swapped.
    close(
        &response(&set, 357.5, 0.0).0,
        &halfway(&ahead, &five_right),
        "azimuth 357.5",
    );
}

#[test]
fn a_side_source_reaches_the_far_ear_later_and_much_quieter() {
    let rate = 48_000.0;
    let set = HrtfSet::new(48_000);
    let (left, right, [left_delay, right_delay]) = response(&set, 90.0, 0.0);
    // KEMAR's own responses put the far ear's onset 28 to 31 samples at
    // 44.1 kHz (0.63 to 0.70 ms) after the near ear's at 85 to 95 degrees.
    let seconds = f64::from(left_delay) / rate;
    assert!((6.0e-4..7.0e-4).contains(&seconds), "{seconds} s");
    assert!(right_delay == 0.0, "the near ear hears it first");
    // Head shadow: the far ear at least 10 dB down.
    assert!(energy(&right) > 10.0 * energy(&left));

    let (_, _, [near, far]) = response(&set, 270.0, 0.0);
    assert!(near == 0.0 && far > 0.0, "a source on the left");
    let (_, _, ahead) = response(&set, 0.0, 0.0);
    assert!(ahead == [0.0, 0.0], "ahead reaches both ears together");
    // Raised to 60 degrees it is half as far to the side: a shorter delay.
    let (_, _, [raised, _]) = response(&set, 90.0, 60.0);
    assert!(
        raised > 0.0 && raised < left_delay,
        "{raised} vs {left_delay}"
    );
}

#[test]
fn each_ear_averages_unit_energy_over_the_measured_sphere() {
    // Directions evenly spread over the area from -45 degrees (the lowest
    // row's band) up: equal steps in the sine of the elevation and in azimuth.
    let set = HrtfSet::new(44_100);
    let bands = 120;
    let around = 90;
    let low = (-45.0_f64).to_radians().sin();
    let mut sum = 0.0;
    for band in 0..bands {
        let sine = low + (1.0 - low) * (f64::from(band) + 0.5) / f64::from(bands);
        #[allow(clippy::cast_possible_truncation)]
        let elevation = sine.asin().to_degrees() as f32;
        for step in 0..around {
            #[allow(clippy::cast_possible_truncation)]
            let azimuth = (360.0 * (f64::from(step) + 0.5) / f64::from(around)) as f32;
            let (left, right, _) = response(&set, azimuth, elevation);
            sum += 0.5 * (energy(&left) + energy(&right));
        }
    }
    let mean = sum / f64::from(bands * around);
    // Blending neighbours loses a little of their energy; within 10%.
    assert!((0.9..=1.1).contains(&mean), "mean energy per ear {mean}");
}

/// `|H(f)|` of `response` at `rate`.
fn magnitude(response: &[f32], rate: f64, frequency: f64) -> f64 {
    let (re, im) = response
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(re, im), (n, &sample)| {
            #[allow(clippy::cast_precision_loss)]
            let phase = TAU * frequency * n as f64 / rate;
            (
                re + f64::from(sample) * phase.cos(),
                im - f64::from(sample) * phase.sin(),
            )
        });
    re.hypot(im)
}

#[test]
fn resampled_responses_keep_the_measured_magnitude_response() {
    let measured = HrtfSet::new(44_100);
    for rate in [48_000_u32, 96_000, 32_000] {
        let set = HrtfSet::new(rate);
        for (azimuth, elevation) in [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (45.0, 40.0)] {
            let (measured_left, measured_right, _) = response(&measured, azimuth, elevation);
            let (left, right, _) = response(&set, azimuth, elevation);
            for (original, resampled) in [(measured_left, left), (measured_right, right)] {
                let peak = (1..=100)
                    .map(|step| magnitude(&original, 44_100.0, f64::from(step) * 140.0))
                    .fold(0.0, f64::max);
                // Below 0.8 of the lower Nyquist frequency.
                for step in 1..=100 {
                    let frequency = f64::from(step) * 140.0;
                    if frequency > 0.4 * f64::from(rate.min(44_100)) {
                        break;
                    }
                    let before = magnitude(&original, 44_100.0, frequency);
                    let after = magnitude(&resampled, f64::from(rate), frequency);
                    assert!(
                        (after - before).abs() <= 0.05 * peak,
                        "{rate} Hz, ({azimuth}, {elevation}) at {frequency} Hz: {before} -> {after}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_filter_plays_an_impulse_as_each_ears_delayed_response() {
    let set = Arc::new(HrtfSet::new(48_000));
    let (left, right, [delay, _]) = response(&set, 90.0, 0.0);
    let mut filter = BinauralFilter::new(Arc::clone(&set));
    let right_of_listener = pack_direction(Vec3::X);
    filter.reset(right_of_listener);
    let frames = set.taps() + 40;
    let out: Vec<(f32, f32)> = (0..frames)
        .map(|n| filter.process(if n == 0 { 1.0 } else { 0.0 }, right_of_listener, 240))
        .collect();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let whole = delay as usize;
    let fraction = delay.fract();
    let tap = |response: &[f32], index: Option<usize>| {
        index
            .and_then(|index| response.get(index))
            .copied()
            .unwrap_or(0.0)
    };
    for (n, (out_left, out_right)) in out.into_iter().enumerate() {
        // A linear fractional delay of `delay` frames, then the response.
        let expected_left = (1.0 - fraction) * tap(&left, n.checked_sub(whole))
            + fraction * tap(&left, n.checked_sub(whole + 1));
        assert!(
            (out_left - expected_left).abs() <= 1e-6,
            "left frame {n}: {out_left} vs {expected_left}"
        );
        let expected_right = tap(&right, Some(n));
        assert!(
            (out_right - expected_right).abs() <= 1e-6,
            "right frame {n}: {out_right} vs {expected_right}"
        );
    }
}

#[test]
fn a_moved_source_reaches_its_new_responses_over_the_ramp() {
    let set = Arc::new(HrtfSet::new(48_000));
    let mut filter = BinauralFilter::new(Arc::clone(&set));
    filter.reset(pack_direction(Vec3::new(-1.0, 0.0, -1.0)));
    let behind = pack_direction(Vec3::Z);
    let ramp = 10;
    for _ in 0..ramp {
        filter.process(0.0, behind, ramp);
    }
    // Ramped and silent: an impulse now plays behind's responses (no delay
    // directly behind).
    let (left, right, _) = response(&set, 180.0, 0.0);
    for n in 0..set.taps() {
        let (out_left, out_right) = filter.process(if n == 0 { 1.0 } else { 0.0 }, behind, ramp);
        assert!(
            (out_left - left[n]).abs() <= 1e-6 && (out_right - right[n]).abs() <= 1e-6,
            "frame {n}"
        );
    }
}

/// The engine-level tests play at the data's own rate, 44.1 kHz.
const RATE: u32 = 44_100;

/// Deterministic white noise, 16-bit.
fn noise(frames: usize) -> Vec<i16> {
    let mut state: u32 = 0x1234_5678;
    (0..frames)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let [high, low, ..] = state.to_be_bytes();
            i16::from_be_bytes([high, low]) / 2
        })
        .collect()
}

/// A looping emitter of `samples` at `position` (range 100), heard with
/// `spatialization`, for `frames` frames.
fn play(
    spatialization: Spatialization,
    position: Vec3,
    samples: &[i16],
    looping: bool,
    frames: usize,
) -> Vec<(f32, f32)> {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    engine.set_spatialization(spatialization);
    let clip = engine.load_clip("clip", wav_at(RATE, 1, samples));
    engine.sync_emitter(
        1,
        EmitterState {
            clip,
            position: Some(position),
            range: 100.0,
            playing: true,
            looping,
            ..EmitterState::default()
        },
    );
    output.pull(frames)
}

#[test]
fn ahead_behind_above_and_below_sound_apart() {
    // Each direction's level at both ears every sixth of an octave from
    // 500 Hz to 16 kHz, in dB.
    let set = HrtfSet::new(RATE);
    let levels = |azimuth: f32, elevation: f32| -> Vec<f64> {
        let (left, right, _) = response(&set, azimuth, elevation);
        (0..=30)
            .map(|step| {
                let frequency = 500.0 * 2.0_f64.powf(f64::from(step) / 6.0);
                let power = magnitude(&left, f64::from(RATE), frequency).powi(2)
                    + magnitude(&right, f64::from(RATE), frequency).powi(2);
                10.0 * power.log10()
            })
            .collect()
    };
    let directions = [
        ("ahead", levels(0.0, 0.0)),
        ("behind", levels(180.0, 0.0)),
        ("above", levels(0.0, 90.0)),
        ("below", levels(0.0, -40.0)),
    ];
    for (index, (name, heard)) in directions.iter().enumerate() {
        for (other, other_heard) in &directions[index + 1..] {
            let widest = heard
                .iter()
                .zip(other_heard)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                widest >= 3.0,
                "{name} and {other} differ by at most {widest} dB"
            );
        }
    }
    // The pinna shades sound from behind: its 8-16 kHz octave falls further
    // below its 1-2 kHz octave than ahead's does.
    let tilt = |heard: &[f64]| {
        let mean = |range: core::ops::Range<usize>| {
            #[allow(clippy::cast_precision_loss)]
            let count = range.len() as f64;
            heard[range].iter().sum::<f64>() / count
        };
        mean(24..31) - mean(6..13)
    };
    let (ahead, behind) = (tilt(&directions[0].1), tilt(&directions[1].1));
    assert!(
        ahead - behind >= 3.0,
        "ahead {ahead} dB, behind {behind} dB"
    );
}

#[test]
fn a_binaural_source_feeds_each_ears_response_at_the_centred_pan_law_gain() {
    // Half scale, once. Four units ahead in a range of 100: (1 - 4/100)^2 of
    // the level, and the centred pan law's 1/sqrt(2) into each ear's
    // response.
    let mut impulse = vec![0_i16; 256];
    impulse[0] = 16_384;
    let played = play(
        Spatialization::Binaural,
        Vec3::new(0.0, 0.0, -4.0),
        &impulse,
        false,
        200,
    );
    let gain = (1.0_f32 - 4.0 / 100.0).powi(2) * FRAC_1_SQRT_2 * 0.5;
    let (left, right, _) = response(&HrtfSet::new(RATE), 0.0, 0.0);
    for (n, &(out_left, out_right)) in played.iter().enumerate() {
        let expected = |response: &[f32]| gain * response.get(n).copied().unwrap_or(0.0);
        assert!(
            (out_left - expected(&left)).abs() <= 1e-6
                && (out_right - expected(&right)).abs() <= 1e-6,
            "frame {n}: {:?} vs {:?}",
            (out_left, out_right),
            (expected(&left), expected(&right))
        );
    }
}

#[test]
fn switching_to_binaural_mid_play_settles_on_what_a_binaural_start_plays() {
    let clip = noise(4_096);
    let position = Vec3::new(3.0, 1.0, -2.0);
    let from_start = play(Spatialization::Binaural, position, &clip, true, 2_000);

    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let id = engine.load_clip("clip", wav_at(RATE, 1, &clip));
    engine.sync_emitter(
        1,
        EmitterState {
            clip: id,
            position: Some(position),
            range: 100.0,
            playing: true,
            looping: true,
            ..EmitterState::default()
        },
    );
    let mut switched = output.pull(1_000);
    engine.set_spatialization(Spatialization::Binaural);
    switched.extend(output.pull(1_000));
    assert_ne!(
        switched[..1_000],
        from_start[..1_000],
        "stereo until the switch"
    );
    // The 5 ms crossfade (220 frames), then the filters' 64 taps and up to
    // 29 frames of delay fill with what a binaural start heard.
    for n in 1_400..2_000 {
        let ((a, b), (c, d)) = (switched[n], from_start[n]);
        assert!(
            (a - c).abs() <= 1e-5 && (b - d).abs() <= 1e-5,
            "frame {n}: {:?} vs {:?}",
            switched[n],
            from_start[n]
        );
    }
}
