# sgl-audio

Deterministic 3D spatialization and safe audio playback for native (rodio) and browser (`wasm32`, Web Audio API) games, plus zero-dependency headless mode (`--no-default-features` or `AudioEngine::headless()`).

## Core API & features

- **Spatialization (`Listener3d`, `SpatialMix`, `spatialize`):** always available with zero audio-device dependencies; identical gains on native, browser, and headless targets.
- **Playback (`AudioEngine`, default `playback` feature):**
  - **Native:** lock-free, allocation-free, `unsafe`-free mixer thread pulling pre-decoded `f32` clips (resampled as needed; ~21 MB/min at 44.1 kHz stereo). Decodes WAV, PCM, and MP3 via `rodio`/`symphonia`.
  - **Browser (`wasm32`):** Web Audio graph (`AudioBufferSourceNode` → `BiquadFilterNode` → `GainNode`s → `ChannelMergerNode`, `ConvolverNode` reverb, `DynamicsCompressorNode` limiter) using browser-supported formats (WAV, MP3, Ogg, AAC/MP4).
  - **Headless (`AudioEngine::headless`):** tracks clips, listener, buses, reverb, spatialization mode, emitters, `SpatialMix`, `emitter_cutoff_hz`, and `emitter_reverb` without opening a device or storing encoded clip bytes (PCM clips keep frame-count/rate metadata for region checks).

## Clips, playback & limits

- **Clip lifecycle:** `load_clip` (decodes synchronously on native, asynchronously in browsers) and `load_pcm` share one name registry; reloading keeps `ClipId` (in-flight one-shots finish on old samples; queued requests for old revisions drop). `remove_clip` silences the ID until reloaded; `clip_id(name)` looks it up. Undecodable clips remain registered (`has_clip`) and return `false` on play.
- **Live updates:** `set_paused`, `set_muted`, `set_master_volume`, bus controls, `sync_emitter`, and `play_oneshot_with` act immediately on live voices; call `update` once per frame to apply listener pose and reap finished voices. All gain, cutoff, and send changes ramp smoothly over 5 ms (click-free).
- **Voice rules:** non-looping emitters play once (toggle `playing` off/on to replay; changing `clip`, `region`, `looping`, or reloading restarts; `start_phase` applies on next start only). Up to **64 concurrent one-shots** (excess steals the quietest only if louder, else returns `false`). Emitters are game-counted.
- **Generated PCM & clip regions:** `load_pcm(name, samples: Vec<f32>, PcmChannels::{Mono, Stereo}, sample_rate_hz)` registers finite samples in `-1.0..=1.0` synchronously (returns `PcmError` without clobbering on invalid input). `Oneshot::region` / `EmitterState::region` accept `Option<ClipRegion>` (`{ start, end }` `Duration`s or `ClipRegion::from_frames(start..end, NonZeroU32)`), rounded to nearest frame (ties up), clamped to clip length; empty selections play nothing. Browsers isolate partial regions in separate cached buffers (up to 64 regions totaling `<=` clip length per clip).

## Buses, pitch, filtering, reverb & limiter

- **Buses (`Bus::{Sfx, Ambience, Music, Ui}`):** effective gain is `voice * bus * master` (default `1.0`; negative/non-finite → `0.0`), zero while bus or engine is muted/paused. `set_bus_paused` fades out and holds voice positions independently (e.g., pause world audio while `Ui` clicks keep playing).
- **Pitch & phase:** `pitch` scales playback rate, clamped to `MIN_PITCH..=MAX_PITCH` (`1/16..=16`; `<= 0` or non-finite holds silent). `start_phase` in `0.0..1.0` (wrapped) staggers shared loops. `doppler_pitch(listener, listener_vel, pos, vel, c)` computes `(c + v_l) / (c + v_s)` clamped to `0.25..=4.0`.
- **Occlusion & air absorption:** second-order Butterworth low-pass per voice; `lowpass_cutoff_hz(occlusion, air_absorption, distance, range)` maps `muffle = clamp(occlusion + 0.35 * air_absorption * clamp(d/range, 0, 1), 0, 1)` to `20000 * (400 / 20000)^muffle` Hz (`LOWPASS_MAX_HZ`..`LOWPASS_MIN_HZ`).
- **Room reverb (`set_reverb(Reverb)`):** shared stereo Freeverb (`Reverb::OFF`, `SMALL_ROOM`, `HALL`, `CAVERN`; clamped `wet 0..=1`, `decay 0.1..=10.0 s`, `damping 0..=1`, `predelay 0..=0.25 s`). Per-voice `reverb` send defaults to `0.0` (dry); `emitter_reverb(id)` returns `clamp(send, 0, 1) * wet` (or `0.0` if muted/paused). Native runs live allocation-free Freeverb (5 ms transitions); browser renders an IR (`predelay + 1.1 * decay`, max 6 s) into a `ConvolverNode` (40 ms crossfade).
- **Master limiter:** stereo-linked peak limiter always active—zero-lookahead transparent ceiling natively (50 ms release) and `DynamicsCompressorNode` (-0.5 dB, 20:1, 1 ms/50 ms) in browsers.

## Spatialization model

- **Distance attenuation:** `t = clamp(1 - d / range, 0, 1)`, `atten = t * t` (exact `0.0` at `d >= range`). `range <= 0` or infinite plays as unattenuated 2D audio (`pan = 0`); `NaN` is silent.
- **Stereo panning:** constant-power `pan = clamp(dir.dot(listener.right()), -1, 1)` (`0` when `d < 1e-4`), `left = gain * cos((pan+1)*π/4)`, `right = gain * sin((pan+1)*π/4)`. `SpatialMix::direction` is the listener-space unit vector (`+X` right, `+Y` up, `-Z` ahead; `ZERO` if non-positional/coincident/silent).
- **Channel folding:** non-positional stereo clips preserve L/R; positional clips fold to mono before panning/HRTF; `>2`-channel clips always fold to mono.

## Binaural spatialization

`set_spatialization(Spatialization::Binaural)` (default `Stereo`; 5 ms crossfade) filters positional sources per ear by `direction` for headphone playback (offer as a game toggle; coloured on speakers). Both modes preserve average unity ear energy.

- **Native:** diffuse-field-equalized, minimum-phase 64-tap KEMAR HRIRs (MIT Media Lab, 1994; `src/hrtf_kemar.bin`, 184 KB) resampled to device rate + Woodworth ITD (up to 0.66 ms), 5 ms smoothing, allocation-free. Ships `src/LICENSE-mit-kemar.txt` when native `playback` is enabled.
- **Browser (`wasm32`):** `PannerNode` (`"HRTF"`, distance rolloff off), energy-matched to native.

## Browser Web Audio notes (`wasm32`)

- **Autoplay unlock:** call `AudioEngine::resume()` from a user gesture handler (the engine also attempts resume on active playback). While suspended, emitters wait to start and one-shots drop (`false`).
- **Async decode:** triggers queued before `load_clip` finishes decoding start automatically on `update()`. `load_pcm` is immediately playable. If `AudioContext` fails, `AudioEngine::open()` returns `Err(AudioError::DeviceOpen(_))` so games can fall back to `AudioEngine::headless()`.

## Example

```sh
cargo run -p sgl-audio-examples --example procedural
cargo run -p sgl-audio-examples --example procedural -- --headless
```

See [`src/lib.rs`](src/lib.rs) for full signatures and [Building games with SGL](../../docs/README.md) for setup.
