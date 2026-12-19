use crate::{AudioEngine, ClipRegion, Oneshot, PcmChannels, PcmError};
use core::num::NonZeroU32;
use core::time::Duration;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test(unsupported = test)]
fn invalid_pcm_never_registers_a_clip() {
    let mut engine = AudioEngine::headless();
    for (samples, rate, error) in [
        (vec![0.0, 0.0], 0, PcmError::InvalidRate),
        (vec![], 48_000, PcmError::Empty),
        (vec![0.0], 48_000, PcmError::PartialFrame),
        (vec![0.0, f32::NAN], 48_000, PcmError::InvalidSample),
        (vec![1.01, 0.0], 48_000, PcmError::InvalidSample),
        (vec![0.0, -1.01], 48_000, PcmError::InvalidSample),
    ] {
        assert_eq!(
            engine.load_pcm("hit", samples, PcmChannels::Stereo, rate),
            Err(error)
        );
        assert!(!engine.has_clip("hit"));
    }
}

fn cue(start: u64, end: u64) -> Oneshot {
    Oneshot {
        region: Some(ClipRegion {
            start: Duration::from_millis(start),
            end: Duration::from_millis(end),
        }),
        ..Oneshot::default()
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn headless_region_bounds_follow_the_current_clip() {
    let mut engine = AudioEngine::headless();
    // 200 interleaved samples at 1 kHz give 100 ms, not 200 ms.
    let clip = engine
        .load_pcm("pad", [-1.0, 1.0].repeat(100), PcmChannels::Stereo, 1_000)
        .unwrap();
    assert!(engine.play_oneshot_with(clip, cue(99, 150)));
    assert!(!engine.play_oneshot_with(clip, cue(100, 150)));
    assert!(
        engine
            .load_pcm("pad", vec![], PcmChannels::Mono, 1_000)
            .is_err()
    );
    assert!(engine.play_oneshot_with(clip, cue(99, 100)));
    assert!(!engine.play_oneshot_with(clip, cue(100, 150)));

    // An opaque encoded replacement has no known end.
    assert_eq!(engine.load_clip("pad", vec![1]), clip);
    assert!(engine.play_oneshot_with(clip, cue(100, 150)));
    assert!(!engine.play_oneshot_with(clip, cue(5, 5)));
    assert!(!engine.play_oneshot_with(clip, cue(5, 2)));
    engine.remove_clip("pad");
    assert!(!engine.play_oneshot_with(clip, cue(0, 1)));
    assert_eq!(
        engine.load_pcm("pad", vec![0.0; 50], PcmChannels::Mono, 1_000),
        Ok(clip)
    );
    assert!(!engine.play_oneshot_with(clip, cue(50, 60)));
}

#[wasm_bindgen_test(unsupported = test)]
fn region_boundaries_round_after_resampling() {
    let source = NonZeroU32::new(96_000).unwrap();
    // 2.5..3 decoded frames must collapse to an empty selection.
    assert_eq!(
        ClipRegion::from_frames(5..6, source).resolve(10, 48_000),
        None
    );
    assert_eq!(
        ClipRegion::from_frames(3..11, source).resolve(10, 48_000),
        Some(2..6)
    );
    let tail = ClipRegion {
        start: Duration::from_millis(9),
        end: Duration::MAX,
    };
    assert_eq!(tail.resolve(10, 1_000), Some(9..10));
}
