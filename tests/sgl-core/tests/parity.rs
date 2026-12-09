//! Frozen fixtures executed natively and in a wasm runtime: the values a
//! native server and a browser client must agree on (core.md acceptance).
//! Floats are compared by bit pattern.

use sgl_core::random::Rng;
use sgl_core::replay::{Recorder, Recording, Replayer};
use sgl_core::time::FixedClock;
use sgl_core::{Digest, SplitMix64, StateHasher};
use std::time::Duration;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test(unsupported = test)]
fn rng_and_digest_fixture_is_target_independent() {
    let mut rng = SplitMix64::new(0);
    let first = rng.next_u64();
    let second = rng.next_u64();
    let mut hasher = StateHasher::new();
    hasher.u64(first);
    hasher.u64(second);
    hasher.bool(true);
    hasher.bytes(b"wasm parity fixture");
    assert_eq!(first, 0xe220_a839_7b1d_cdaf);
    assert_eq!(second, 0x6e78_9e6a_a1b9_65f4);
    assert_eq!(
        hasher.finish().to_hex(),
        "af0a3288c337fbf4fc0d09befe8350acef89f0fffd1455bbbd4efa259f2a6dd0"
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn typed_writes_and_late_rng_draws_are_target_independent() {
    let mut hasher = StateHasher::new();
    hasher.u8(7);
    hasher.u16(0xbeef);
    hasher.u32(0xdead_beef);
    hasher.i32(-12_345);
    hasher.i64(i64::MIN);
    hasher.bool(false);
    hasher.sequence(&[1u32, 2, 3]);
    hasher.bytes(&[]);
    assert_eq!(
        hasher.finish().to_hex(),
        "7a7373ca6ac1ed53e706076e11083911b4ffd9f213f807347a680e3154da995d"
    );
    let mut rng = SplitMix64::new(0x5eed);
    let thousandth = (0..1000).map(|_| rng.next_u64()).last().unwrap();
    assert_eq!(thousandth, 15_036_098_347_904_298_379);
    assert_eq!(rng.range_inclusive(10, 20), 10);
}

/// Regenerated when `FixedClock` moved to exact `Duration` time (D-37); the
/// step, accumulator and `alpha` must still agree bit for bit across targets.
#[wasm_bindgen_test(unsupported = test)]
fn fixed_clock_cadence_is_target_independent() {
    let mut clock = FixedClock::with_hz(60.0);
    let mut steps = 0u32;
    for frame in 0..240u32 {
        // A render loop wobbling between 30 and 144 Hz with two stalls.
        let elapsed = match frame % 7 {
            0 => Duration::from_nanos(33_333_333),
            1 => Duration::from_nanos(6_944_444),
            2 => Duration::from_millis(250),
            _ => Duration::from_nanos(16_683_350),
        };
        clock.begin_frame(elapsed);
        while clock.step() {
            steps += 1;
        }
        clock.finish();
    }
    assert_eq!(steps, 219);
    assert_eq!(clock.alpha.to_bits(), 1_058_362_689);
}

/// `Rng::usize` must not reduce a different word width on wasm32 (#518).
#[wasm_bindgen_test(unsupported = test)]
fn seeded_rng_usize_is_target_independent() {
    let mut rng = Rng::from_seed(42);
    let draws: Vec<usize> = (0..8).map(|_| rng.usize(0..6)).collect();
    let wide = rng.usize(1_000..4_000_000_000);
    assert_eq!(draws, [4, 2, 4, 0, 3, 2, 5, 2]);
    assert_eq!(wide, 2_882_412_457);
}

/// Canonical RLE replay bytes must match bit-for-bit across native and wasm32 (#900).
#[wasm_bindgen_test(unsupported = test)]
fn replay_binary_encoding_is_frozen_and_target_independent() {
    let mut recorder = Recorder::new("parity-v1", 60, 0x0102_0304_0506_0708).unwrap();
    recorder.push_step(0x0001u16);
    recorder.push_step(0x0001u16);
    recorder.push_step(0x0001u16);
    recorder.push_step(0x0203u16);
    let checkpoint = Digest::hash_bytes(b"abc");
    recorder.record_digest(3, checkpoint).unwrap();

    let recording = recorder.finish();
    let encoded = recording.to_bytes().unwrap();

    #[rustfmt::skip]
    let expected: &[u8] = &[
        // Magic "SGLR" + format version 1
        b'S', b'G', b'L', b'R', 1,
        // version_tag len (9) + "parity-v1"
        9, 0, 0, 0, b'p', b'a', b'r', b'i', b't', b'y', b'-', b'v', b'1',
        // hz (60)
        60, 0, 0, 0,
        // seed (0x0102_0304_0506_0708 LE)
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
        // total_steps (4)
        4, 0, 0, 0, 0, 0, 0, 0,
        // run_count (2)
        2, 0, 0, 0,
        // run 0: run_len = 3, payload_len = 2, payload = 0x0001 LE
        3, 0, 0, 0, 2, 0, 0, 0, 0x01, 0x00,
        // run 1: run_len = 1, payload_len = 2, payload = 0x0203 LE
        1, 0, 0, 0, 2, 0, 0, 0, 0x03, 0x02,
        // checkpoint_count (1)
        1, 0, 0, 0,
        // checkpoint 0: step = 3 + BLAKE3("abc")
        3, 0, 0, 0, 0, 0, 0, 0,
        0x64, 0x37, 0xb3, 0xac, 0x38, 0x46, 0x51, 0x33,
        0xff, 0xb6, 0x3b, 0x75, 0x27, 0x3a, 0x8d, 0xb5,
        0x48, 0xc5, 0x58, 0x46, 0x5d, 0x79, 0xdb, 0x03,
        0xfd, 0x35, 0x9c, 0x6c, 0xd5, 0xbd, 0x9d, 0x85,
    ];
    assert_eq!(encoded.as_slice(), expected);

    let decoded = Recording::<u16>::from_bytes(expected).unwrap();
    assert_eq!(decoded, recording);
    let mut replayer = Replayer::new(decoded, "parity-v1").unwrap();
    let played: Vec<(u64, u16)> =
        core::iter::from_fn(|| replayer.next_step().map(|(s, &v)| (s, v))).collect();
    assert_eq!(played, [(0, 1), (1, 1), (2, 1), (3, 0x0203)]);
    assert_eq!(replayer.verify_digest(2, checkpoint), Ok(false));
    assert_eq!(replayer.verify_digest(3, checkpoint), Ok(true));
}
