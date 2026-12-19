use super::*;
use crate::{ClipRegion, PcmChannels, PcmError};
use core::num::NonZeroU32;
use core::ops::Range;

fn region(frames: Range<u32>) -> ClipRegion {
    ClipRegion::from_frames(frames, NonZeroU32::new(RATE).unwrap())
}

#[test]
fn interleaved_pcm_keeps_stereo_and_folds_positional_sources() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine
        .load_pcm(
            "stereo",
            vec![0.125, -0.5, 0.5, 0.125],
            PcmChannels::Stereo,
            RATE,
        )
        .unwrap();
    assert!(engine.play_oneshot(clip, 1.0, None));
    assert_eq!(output.pull(3), [(0.125, -0.5), (0.5, 0.125), (0.0, 0.0)]);
    // Hard left at half range. Each pair is averaged and attenuated to 1/4.
    assert!(engine.play_oneshot(clip, 1.0, Some((-4.0 * Vec3::X, 8.0))));
    let played = output.pull(2);
    assert_frame(played[0], (-0.046_875, 0.0), "first stereo frame");
    assert_frame(played[1], (0.078_125, 0.0), "second stereo frame");
}

#[test]
fn pitched_region_interpolates_only_inside_the_selected_hit() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine
        .load_pcm(
            "hits",
            vec![-1.0, 0.125, 0.25, 0.375, 0.5, -1.0],
            PcmChannels::Mono,
            RATE,
        )
        .unwrap();
    let hit = Some(region(1..5));
    assert!(engine.play_oneshot_with(
        clip,
        Oneshot {
            pitch: 0.5,
            region: hit,
            start_phase: 0.5,
            ..Oneshot::default()
        }
    ));
    // Hold the last sample for the half frame before the end.
    assert_eq!(
        output.pull(5),
        [0.375, 0.4375, 0.5, 0.5, 0.0].map(|x| (x, x))
    );

    engine.sync_emitter(
        1,
        EmitterState {
            pitch: 1.5,
            region: hit,
            ..emitter(clip, 1.0, true)
        },
    );
    // Positions 0, 1.5, 3, 0.5, 2, 3.5. The last straddles the loop seam.
    assert_eq!(
        output.pull(6),
        [0.125, 0.3125, 0.5, 0.1875, 0.375, 0.3125].map(|x| (x, x))
    );
}

#[test]
fn encoded_region_restarts_only_on_change_and_clamps_to_the_clip() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("cues", wav_at(RATE, 1, &[0, HALF, -HALF, 8192]));
    let mut state = EmitterState {
        region: Some(region(1..3)),
        ..emitter(clip, 1.0, false)
    };
    engine.sync_emitter(1, state);
    assert_eq!(output.pull(1), [(0.5, 0.5)]);
    engine.sync_emitter(1, state);
    assert_eq!(output.pull(2), [(-0.5, -0.5), (0.0, 0.0)]);
    engine.update();
    engine.sync_emitter(1, state);
    assert_eq!(output.pull(1), [(0.0, 0.0)]);
    state.region = Some(region(3..10));
    engine.sync_emitter(1, state);
    assert_eq!(output.pull(2), [(0.25, 0.25), (0.0, 0.0)]);
    assert!(!engine.play_oneshot_with(
        clip,
        Oneshot {
            region: Some(region(4..8)),
            ..Oneshot::default()
        }
    ));
}

#[test]
fn pcm_replacement_preserves_playing_shots_and_restarts_emitters() {
    let (mut engine, mut output) = AudioEngine::offline(RATE);
    let clip = engine.load_clip("tone", wav(&[8192], 128));
    engine.sync_emitter(1, emitter(clip, 1.0, true));
    assert_eq!(
        engine.load_pcm("tone", vec![f32::NAN], PcmChannels::Mono, RATE),
        Err(PcmError::InvalidSample)
    );
    engine.update();
    assert!(engine.play_oneshot(clip, 1.0, None));
    assert_eq!(output.pull(1), [(0.5, 0.5)]);
    assert_eq!(
        engine.load_pcm("tone", vec![0.5; 8], PcmChannels::Mono, RATE),
        Ok(clip)
    );
    engine.update();
    output.pull(RAMP);
    assert_eq!(output.pull(1), [(0.75, 0.75)]);
    output.pull(128);
    assert_eq!(output.pull(1), [(0.5, 0.5)]);
}
