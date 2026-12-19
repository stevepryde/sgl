# sgl-core

Deterministic game building blocks with zero I/O, clocks, threads, graphics, or other SGL dependencies. Runs identically on native clients, `wasm32` browsers, and headless servers.

## Modules

| Module / Type | Purpose |
| --- | --- |
| [`time::FixedClock`](src/time.rs) | Fixed-step simulation clock and render interpolation |
| [`prediction`](src/prediction.rs) | Client `Predictor`, `Correction`, server `InputQueue`, and `SnapshotBuffer` |
| [`replay`](src/replay.rs) | Deterministic per-step session recording and playback |
| [`hash`](src/hash.rs) | Schema-driven canonical hashing (`StateHasher`, `CanonicalWrite`, `Digest`) |
| [`rng`](src/rng.rs) | Frozen cross-target PRNG (`SplitMix64`, `derive_stream_seed`) |
| [`random::Rng`](src/random.rs) | General seeded PRNG (deterministic within its dependency version) |
| [`Grid2`](src/grid.rs) | Bounded row-major 2D grid |
| [`anim`](src/anim.rs) | `FrameAnimation` and `AnimationSequence` |
| [`math`](src/math.rs) | Shared `glam` vector and geometry types |

## Fixed-step timing (`time::FixedClock`)

- **`FixedClock::with_hz(hz)`** (render-paced): clamps each frame delta to one step and runs at most one step per frame; slows down cleanly when frames overrun.
- **`FixedClock::with_catch_up(hz, CatchUp)`** (real-time / networked): runs up to `max_steps_per_frame` and caps carried debt with `max_debt_steps` (`0` discards excess).
- Per-frame sequence: call `clock.begin_frame(elapsed)` (accumulates `Duration` exactly in nanoseconds), run `while clock.step() { /* integrate by clock.fixed_dt() */ }`, then call `clock.finish()`. Render at the resulting `clock.alpha`, read exact step duration with `fixed_step()` / `fixed_dt()`, and inspect `clock.dropped_dt` for discarded time.

## Prediction & interpolation (`prediction`)

- **Client `Predictor`:** applies each tick's input with your step function, stores unacknowledged inputs, reconciles against server snapshots (`reconcile`, returning `Behind`/`Ahead` when out of range), exposes `sample()` for interpolation, and smooths visual snaps with `Correction`.
- **Server `InputQueue`:** yields one input per tick (repeating last on gap, dropping late inputs); inspect queued ticks with `first_queued_tick`/`last_queued_tick` and jump ahead cleanly with `skip_to`.
- **Remote `SnapshotBuffer`:** use `push`/`sample` for a single consumer that drains past ticks, or `insert_recent`/`sample_with` for multi-view/velocity tracks that retain the newest `capacity` ticks without mutating on sample (returning `Sampled::Extrapolated` within the bound or `Sampled::Held` beyond it):

```rust
track.insert_recent(tick, state);
let drawn = track.sample_with(now_tick, alpha, State::lerp, |newest, ticks| {
    newest.moved(newest.velocity * ticks * TICK_SECONDS)
});
```

- **Diagnostics:** `Predictor::{corrections, pending().len()}`, `InputQueue::{gaps, late}`, `SnapshotBuffer::{len, extrapolations}` (`extrapolations()` increments on `sample()` only; count `Sampled` variants yourself when using `sample_with()`).

## Determinism & edge cases

- **Frozen contracts:** `SplitMix64`, `replay::Recording` binary streams, and `CanonicalWrite` hashes are frozen across targets and releases. `random::Rng` is deterministic across targets for a fixed seed within its dependency version (not promised across upstream upgrades); `Rng::u32`/`i32`/`usize` panic on empty ranges.
- **Animation ticks:** `FrameAnimation::tick` and `AnimationSequence::tick` advance only on positive finite `dt` (zero/negative/non-finite deltas are ignored without debt or RNG draws, though sequence ticks still clear the prior completion edge and action queue). `SequenceStep::RandomPause` spans inclusive `[min, max]`.

## References & checks

- Contract: [specs/core.md](../../specs/core.md) · Consumer setup: [docs/README.md](../../docs/README.md)
- Tests: `cargo test -p sgl-core -p sgl-core-tests` ([parity](../../tests/sgl-core/tests/parity.rs), [properties](../../tests/sgl-core/tests/properties.rs))
