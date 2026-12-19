//! Procedural PCM audio example: packs generated footstep variants into one
//! mono PCM clip, selects a `ClipRegion` per step with a seeded
//! `sgl_core::random::Rng`, and layers a second procedural one-shot.
//!
//! Run live:
//! `cargo run -p sgl-audio-examples --example procedural`
//!
//! Run without opening an audio device:
//! `cargo run -p sgl-audio-examples --example procedural -- --headless`

use core::f32::consts::TAU;
use core::num::NonZeroU32;
use core::time::Duration;
use sgl_audio::{AudioEngine, ClipRegion, Oneshot, PcmChannels};
use sgl_core::math::Vec3;
use sgl_core::random::Rng;

const SAMPLE_RATE: u16 = 44_100;
const HIT_FRAMES: u16 = 6_615; // 150 ms at 44.1 kHz
const LAYER_FRAMES: u16 = 3_969; // 90 ms at 44.1 kHz
const VARIANT_COUNT: u16 = 4;
const STEP_COUNT: usize = 8;

/// Synthesizes `VARIANT_COUNT` distinct footstep hits packed end-to-end in one
/// normalized mono PCM buffer.
fn generate_footstep_bank(rng: &mut Rng) -> Vec<f32> {
    let sample_rate = f32::from(SAMPLE_RATE);
    let hit_len = f32::from(HIT_FRAMES);
    let mut samples = Vec::with_capacity(usize::from(VARIANT_COUNT) * usize::from(HIT_FRAMES));

    for variant in 0..VARIANT_COUNT {
        let offset = f32::from(variant);
        let start_hz = 125.0 + offset * 14.0;
        let end_hz = 48.0 + offset * 5.0;
        let scuff_gain = 0.24 + offset * 0.04;
        let alpha = 0.18 + offset * 0.04;
        let mut phase = 0.0_f32;
        let mut filtered = 0.0_f32;

        for frame in 0..HIT_FRAMES {
            let idx = f32::from(frame);
            let time_sec = idx / sample_rate;
            let progress = idx / hit_len;
            let attack = (time_sec / 0.002).min(1.0);
            let release = ((1.0 - progress) / 0.07).min(1.0);
            let envelope = attack * release;

            let freq = start_hz + (end_hz - start_hz) * progress.sqrt();
            phase += TAU * freq / sample_rate;
            let thump = phase.sin() * (-time_sec * 34.0).exp() * 0.55;

            let white = rng.f32() * 2.0 - 1.0;
            filtered += (white - filtered) * alpha;
            let scuff = filtered * (-time_sec * 48.0).exp() * scuff_gain;

            samples.push(((thump + scuff) * envelope).clamp(-1.0, 1.0));
        }
    }

    samples
}

/// Synthesizes a short crisp gravel-crunch layer for one-shot layering.
fn generate_gravel_layer(rng: &mut Rng) -> Vec<f32> {
    let sample_rate = f32::from(SAMPLE_RATE);
    let layer_len = f32::from(LAYER_FRAMES);
    let mut samples = Vec::with_capacity(usize::from(LAYER_FRAMES));
    let mut prev_white = 0.0_f32;
    let mut smoothed = 0.0_f32;

    for frame in 0..LAYER_FRAMES {
        let idx = f32::from(frame);
        let time_sec = idx / sample_rate;
        let progress = idx / layer_len;
        let attack = (time_sec / 0.004).min(1.0);
        let release = ((1.0 - progress) / 0.1).min(1.0);

        let white = rng.f32() * 2.0 - 1.0;
        let high_passed = white - prev_white;
        prev_white = white;
        smoothed += (high_passed - smoothed) * 0.35;

        let sample = smoothed * (-time_sec * 55.0).exp() * attack * release * 0.45;
        samples.push(sample.clamp(-1.0, 1.0));
    }

    samples
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let headless = std::env::args().any(|arg| arg == "--headless");
    let mut engine = if headless {
        AudioEngine::headless()
    } else {
        AudioEngine::open()?
    };

    let mut rng = Rng::from_seed(0x5EED_F007);
    let sample_rate_hz = u32::from(SAMPLE_RATE);
    let rate = NonZeroU32::new(sample_rate_hz).expect("sample rate is non-zero");

    let footsteps = engine.load_pcm(
        "footsteps",
        generate_footstep_bank(&mut rng),
        PcmChannels::Mono,
        sample_rate_hz,
    )?;
    let gravel = engine.load_pcm(
        "gravel_layer",
        generate_gravel_layer(&mut rng),
        PcmChannels::Mono,
        sample_rate_hz,
    )?;

    let hit_frames = u32::from(HIT_FRAMES);
    let regions: Vec<ClipRegion> = (0..VARIANT_COUNT)
        .map(|variant| {
            let start = u32::from(variant) * hit_frames;
            let end = start + hit_frames;
            ClipRegion::from_frames(start..end, rate)
        })
        .collect();

    for step in 0..STEP_COUNT {
        let variant = rng.usize(0..regions.len());
        let pitch = 0.92 + rng.f32() * 0.18;
        let volume = 0.75 + rng.f32() * 0.2;
        let side = if step.is_multiple_of(2) { -0.35 } else { 0.35 };
        let spatial = Some((Vec3::new(side, -1.0, -0.5), 12.0));

        let played_step = engine.play_oneshot_with(
            footsteps,
            Oneshot {
                volume,
                spatial,
                pitch,
                region: Some(regions[variant]),
                ..Oneshot::default()
            },
        );
        let played_layer = engine.play_oneshot_with(
            gravel,
            Oneshot {
                volume: 0.35 + rng.f32() * 0.15,
                spatial,
                pitch: 0.9 + rng.f32() * 0.25,
                ..Oneshot::default()
            },
        );
        assert!(played_step, "footstep region {variant} failed to play");
        assert!(played_layer, "gravel layer failed to play");

        engine.update();
        let step_num = step + 1;
        println!("step {step_num}: region #{variant} pitch={pitch:.2} volume={volume:.2}");

        if !headless {
            std::thread::sleep(Duration::from_millis(320));
        }
    }

    if !headless {
        std::thread::sleep(Duration::from_millis(250));
        engine.update();
    }

    Ok(())
}
