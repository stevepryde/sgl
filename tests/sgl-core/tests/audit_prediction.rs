//! Tests audits showed missing in `sgl_core::prediction` (core.md 9): the
//! mutation run of #924 and the boundary review of #1000. Each names the defect it catches; the expectations come
//! from the spec's sentences, never from the code. Runs natively and in a
//! wasm runtime.

use sgl_core::prediction::{InputQueue, Playback, Sampled, SnapshotBuffer};
use wasm_bindgen_test::wasm_bindgen_test;

/// Defect: an input queue that hands out no input, or the wrong tick, or
/// that reads as empty while it holds inputs. Oracle: core.md 9
/// (`InputQueue` hands each tick out once, in order: its own input if it
/// arrived, else the last one taken). From tick 100: tick 100's input is
/// handed out as itself; tick 101, which never arrived, repeats it; tick
/// 102 is handed out as itself; the queue holds an input until it is
/// taken, and a queue that never received one hands out none.
#[wasm_bindgen_test(unsupported = test)]
fn an_input_queue_hands_out_each_tick_its_input_or_the_last_one() {
    let mut queue = InputQueue::new(100, 8);
    assert!(queue.is_empty());
    let _ = queue.push(100, 'a').unwrap();
    let _ = queue.push(102, 'c').unwrap();
    assert!(!queue.is_empty());
    let taken: Vec<(u64, Option<char>)> = (0..3)
        .map(|_| {
            let (tick, input) = queue.take();
            (tick, input.input().copied())
        })
        .collect();
    assert_eq!(
        taken,
        [(100, Some('a')), (101, Some('a')), (102, Some('c'))]
    );
    assert!(queue.is_empty());
    assert_eq!(queue.next_tick(), 103);
    let mut fresh: InputQueue<char> = InputQueue::new(7, 4);
    assert_eq!(fresh.take(), (7, sgl_core::prediction::TickInput::Missing));
    assert_eq!(fresh.next_tick(), 8);
}

/// Defect: a snapshot sample that reaches the next tick when the clock's
/// `alpha` is 1 or more, or a buffer that reads as empty while it holds
/// snapshots. Oracle: core.md 9 (`SnapshotBuffer` samples `delay_ticks`
/// behind the game's tick with `interpolate(a, b, t)` on the two snapshots
/// around the instant) and the sampler's own statement (`alpha` is clamped
/// to `[0, 1)`). Snapshots 0, 10 and 20 at ticks 0, 1 and 2, sampled at tick
/// 0 with an `alpha` of 1, 1.5 or the largest below 1, draw strictly
/// between the first two, never the second itself.
#[wasm_bindgen_test(unsupported = test)]
fn a_sample_stays_inside_its_tick_whatever_alpha_says() {
    for alpha in [1.0f32, 1.5, 1.0 - f32::EPSILON / 2.0] {
        let mut buffer = SnapshotBuffer::new(
            8,
            Playback {
                delay_ticks: 0,
                max_extrapolation_ticks: 4,
            },
        );
        assert!(buffer.is_empty());
        for (tick, value) in [(0u64, 0.0f64), (1, 10.0), (2, 20.0)] {
            buffer.push(tick, value).unwrap();
        }
        assert!(!buffer.is_empty());
        let drawn = buffer
            .sample(0, alpha, |a, b, t| a + (b - a) * f64::from(t))
            .expect("snapshots are held")
            .into_state();
        assert!(drawn > 9.9 && drawn < 10.0, "alpha {alpha}: {drawn}");
    }
}

/// The largest `f32` below 1: the most a fixed clock's `alpha` reaches.
const ALPHA_MAX: f32 = 1.0 - f32::EPSILON / 2.0;

/// The `t` that `sample` hands `interpolate` between two snapshots `span`
/// ticks apart, drawn `ticks_in` whole ticks plus `alpha` past the first.
fn t_between(span: u64, ticks_in: u64, alpha: f32) -> f32 {
    let mut buffer = SnapshotBuffer::new(
        3,
        Playback {
            delay_ticks: 0,
            max_extrapolation_ticks: 4,
        },
    );
    buffer.push(0, ()).unwrap();
    buffer.push(span, ()).unwrap();
    let mut seen = None;
    let sampled = buffer.sample(ticks_in, alpha, |(), (), t| seen = Some(t));
    assert_eq!(sampled, Some(Sampled::Interpolated(())), "span {span}");
    seen.expect("between two snapshots it interpolates")
}

/// Defect (#1000): late in a span of two or more ticks, `t` rounds up to 1
/// and draws the second snapshot itself, an instant the span never reaches.
/// Oracle: core.md 9 and the sampler's statement (`alpha` in `[0, 1)`): the
/// instant `k + alpha` ticks into a span of `n` is `(k + alpha) / n` of the
/// way, below 1 for every `k < n`; `t` grows with the instant and stays in
/// `[0, 1)`. At the last instant, `(n − 2^-24) / n` lies above the largest
/// `f32` below 1, so that is the closest `t` in range. Every span from 2 to
/// 1000 is swept tick by tick, at the start and the end of each tick.
#[wasm_bindgen_test(unsupported = test)]
fn a_sample_between_snapshots_never_reaches_the_second() {
    for span in 2..=1000u64 {
        let mut previous = 0.0f32;
        for ticks_in in 0..span {
            for alpha in [0.0, ALPHA_MAX] {
                let t = t_between(span, ticks_in, alpha);
                assert!(
                    (0.0..1.0).contains(&t),
                    "span {span}, {ticks_in} + {alpha}: t = {t}"
                );
                assert!(t >= previous, "span {span}, {ticks_in} + {alpha}");
                previous = t;
            }
        }
        assert_eq!(previous.to_bits(), ALPHA_MAX.to_bits(), "span {span}");
    }
}

/// Defect (#1000): the same rounding where a span is so long that whole
/// ticks near its end already round to 1 without `alpha`. Oracle as above:
/// in a span of 2^25 ticks, one tick before the end (`1 − 2^-25`, halfway
/// to 1) and its last instant are both below 1, and the closest `f32` in
/// range is the largest below 1; the midpoint is exactly 0.5.
#[wasm_bindgen_test(unsupported = test)]
fn a_sample_near_the_end_of_a_long_span_stays_below_the_second() {
    let span = 1u64 << 25;
    let t = |ticks_in, alpha| t_between(span, ticks_in, alpha).to_bits();
    assert_eq!(t(span / 2, 0.0), 0.5f32.to_bits());
    assert_eq!(t(span - 1, 0.0), ALPHA_MAX.to_bits());
    assert_eq!(t(span - 1, ALPHA_MAX), ALPHA_MAX.to_bits());
}

/// Defect (#1000): with no extrapolation allowed, a sample past the newest
/// snapshot holds `interpolate(before, newest, 1)`, which for the common
/// `a + (b − a) · t` is not `newest` for every pair (from 1 to 1e-20 it
/// lands on 0), instead of `newest` itself. Oracle: core.md 9 (past the
/// newest it extrapolates for at most `max_extrapolation_ticks`, then
/// holds, counting each such sample): with a bound of 0 every instant past
/// the newest is held at the newest, bit for bit, with nothing to
/// interpolate, and each such sample counts once. Exactly on the newest is
/// no extrapolation. With one snapshot held the same holds.
#[wasm_bindgen_test(unsupported = test)]
fn with_no_extrapolation_it_holds_the_newest_exactly() {
    let never = |_: &f64, _: &f64, t: f32| -> f64 { panic!("interpolated at t = {t}") };
    let (before, newest) = (1.0f64, 1e-20f64);
    assert_ne!(
        (before + (newest - before) * 1.0).to_bits(),
        newest.to_bits()
    );
    let playback = Playback {
        delay_ticks: 2,
        max_extrapolation_ticks: 0,
    };
    let mut buffer = SnapshotBuffer::new(4, playback);
    buffer.push(10, before).unwrap();
    buffer.push(11, newest).unwrap();
    let on = buffer.sample(13, 0.0, never).map(Sampled::into_state);
    assert_eq!(on.map(f64::to_bits), Some(newest.to_bits()));
    assert_eq!(buffer.extrapolations(), 0);
    let past = [
        (13, f32::MIN_POSITIVE),
        (13, 0.5),
        (14, 0.0),
        (u64::MAX, ALPHA_MAX),
    ];
    for (count, (now_tick, alpha)) in (1..).zip(past) {
        let sampled = buffer
            .sample(now_tick, alpha, never)
            .expect("snapshots are held");
        let Sampled::Held(held) = sampled else {
            panic!("{now_tick} + {alpha}: {sampled:?}");
        };
        assert_eq!(held.to_bits(), newest.to_bits(), "{now_tick} + {alpha}");
        assert_eq!(buffer.extrapolations(), count);
    }

    let mut single = SnapshotBuffer::new(3, playback);
    single.push(5, newest).unwrap();
    let held = single.sample(8, 0.25, never);
    assert_eq!(
        held.map(|s| s.into_state().to_bits()),
        Some(newest.to_bits())
    );
}
