# sgl-audio

Deterministic 3D spatialization and safe audio playback for SGL games.

## Features

- **Deterministic 3D spatialization** (`Listener3d`, `SpatialMix`, `spatialize`):
  always available with zero audio-device dependencies, suitable for headless
  tests, servers, and `wasm32` (`--no-default-features` compiles with zero
  audio or `web-sys` dependencies).
- **Binaural mode for headphones** (`Spatialization::Binaural`): each ear
  hears a positional source through measured head filters of its direction,
  so ahead, behind, above and below sound apart; see
  [Binaural spatialization](#binaural-spatialization).
- **Safe live playback** (`AudioEngine`), with the same gains on every target:
  - **Native**: behind the default `playback` feature, voices pulled at the
    output device's rate from clips decoded once (resampled when a clip's rate
    differs) and summed by one master source on `rodio`'s mixer, with no lock,
    allocation or decoding on the audio thread and no `unsafe` code.
  - **Browser (`wasm32`)**: backed by the Web Audio API behind the same
    default `playback` feature (`AudioContext`, an `AudioBufferSourceNode`
    through a `BiquadFilterNode` and `GainNode`s into a `ChannelMergerNode`,
    a `ConvolverNode` reverb and a `DynamicsCompressorNode` limiter), with
    asynchronous clip decoding.
- **Mixer buses, pitch and muffling**: every emitter and one-shot plays on a
  `Bus` (`Sfx`, `Ambience`, `Music`, `Ui`) with its own volume, mute and
  pause, at its own `pitch` and `start_phase`, through a low-pass filter set
  by `occlusion` and `air_absorption`. `doppler_pitch` and
  `lowpass_cutoff_hz` are the pure formulas behind moving and muffled sources.
- **Room reverb and master limiter**: each emitter and one-shot sends
  `reverb` of itself to one shared stereo `Reverb` room set by `set_reverb`,
  and a transparent peak limiter keeps the master output within full scale.
- **Headless mode** (`AudioEngine::headless`): tracks loaded clips, listener
  pose, master and bus controls, the room reverb, the spatialization mode,
  emitters, and computed `SpatialMix` (with each source's listener-space
  `direction`), low-pass cutoffs (`emitter_cutoff_hz`) and reverb sends
  (`emitter_reverb`) without opening an audio output device. It decodes nothing
  and keeps no clip bytes: generated PCM clips keep only frame-count and
  sample-rate metadata for region bounds checks, while encoded clips stay
  opaque.

## Playback

- **Clips are named once.** `load_clip` and `load_pcm` share the same names.
  Reloading a name keeps its `ClipId`. Playing one-shots finish on the old
  samples and queued requests for the old revision are discarded.
  `remove_clip` leaves the ID silent until its name is loaded again.
  `clip_id(name)` finds a loaded clip.
- **Clips are decoded once**, by `load_clip`: natively before it returns, so
  load long clips outside gameplay, and in a browser in the background. Every
  play reads the decoded samples, which a native engine holds as 32-bit
  floats: about 21 MB for a minute of 44.1 kHz stereo. A clip that cannot be
  decoded stays loaded (`has_clip`) and never plays (`play_oneshot` returns
  `false`).
- **Every call is heard at once.** `set_paused`, `set_muted`,
  `set_master_volume`, the bus controls, `sync_emitter` and `play_oneshot_with`
  act on the live voices themselves, so a game whose loop has stopped still
  pauses its audio.
  `update` applies the listener's pose and releases what has finished; call it
  once a frame.
- **Gains never step.** A voice reaches newly set gains over 5 ms, so a moving
  source, a volume change, a mute, a pause and a stop are free of clicks. A
  paused voice fades out, holds its place in its clip, and fades back in.
- **A non-looping emitter plays once.** Toggle `playing` off and on to replay
  it. Changing `clip`, `region` or `looping`, or reloading the clip, restarts
  playback on the next sync or update. Changing `start_phase` only affects
  the next start. Live controls update the current voice in place.
- **At most 64 one-shots sound at once.** Past that, a new one takes the place
  of the quietest when it is louder, and is otherwise not played
  (`play_oneshot` returns `false`). Emitters are the game's to count.

## Generated PCM and clip regions

`load_pcm(name, samples, channels, sample_rate_hz)` synchronously registers
a `Vec<f32>` as `PcmChannels::Mono` or interleaved left/right
`PcmChannels::Stereo`. Supply at least one complete frame, finite samples in
`-1.0..=1.0` and a nonzero rate. Invalid input or a Web Audio buffer error
returns `PcmError` and leaves any previous registration intact.

Set `Oneshot::region` or `EmitterState::region` to `Some(ClipRegion { start,
end })` using `Duration` offsets, or use `ClipRegion::from_frames(start..end,
rate)` with the source rate as a `NonZeroU32`. `None` plays the whole clip.
The voice starts inside the selection and stops at its exclusive end or
loops back to the selection's beginning. Choose clean loop boundaries.

Offsets round to the nearest decoded frame (ties up). The end is capped at
the clip length. Empty selections play nothing. `play_oneshot_with` rejects
them immediately when known or drops the request after browser decoding.
Headless checks PCM bounds but knows only whether `start < end` for encoded
clips. Native voices interpolate within shared samples. Browsers isolate
partial regions in separate buffers so interpolation cannot pick up the
next hit. Each clip caches up to 64 regions totaling at most its own length.

## Buses

- A voice's gain is its volume times its bus's volume times the master
  volume (each `1.0` by default; negative or not finite is `0.0`), and zero
  while its bus or the engine is muted or paused.
- `set_bus_paused` fades a bus's voices out and holds each in place, as
  `set_paused` does for all, while other buses play on: pause the world's
  `Sfx`, `Ambience` and `Music` and the pause menu's `Ui` clicks are still
  heard. A one-shot started on a paused bus waits silently for it to resume.

## Pitch and start phase

- `pitch` is a playback rate: `2.0` plays an octave up in half the time,
  `0.5` an octave down in twice the time. It is clamped to
  `MIN_PITCH..=MAX_PITCH` (`1/16..=16`); zero, negative or not finite holds
  the voice silent in place. Natively a voice steps a fractional cursor
  through its clip or selected region, interpolating linearly between frames;
  a browser sets the `AudioBufferSourceNode`'s `playbackRate`.
- `start_phase` is where a starting voice begins, as a share of its selected
  region (or the whole clip when `region` is `None`) in `0.0..1.0` (wrapped;
  `0.0` when not finite), applied only when starting. Give emitters sharing a
  loop different phases so they do not play it in step.
- `doppler_pitch(listener, listener_velocity, source_position,
  source_velocity, speed_of_sound)` gives the classical Doppler shift
  `(c + v_l) / (c + v_s)` along the line between them (`v_l` the listener's
  speed towards the source, `v_s` the source's away from the listener),
  clamped to `0.25..=4.0`, and `1.0` when they coincide or an input is
  invalid. Multiply it into `pitch`.

## Occlusion and air absorption

- Each voice runs through a second-order Butterworth low-pass filter: natively
  an allocation-free biquad (RBJ Audio EQ Cookbook, held below 0.49 of the
  output's sample rate, and bypassed while fully open), in a browser a
  `BiquadFilterNode`. A new cutoff is reached over the same 5 ms as a gain.
- `lowpass_cutoff_hz(occlusion, air_absorption, distance, range)` gives the
  cutoff: with both amounts clamped to `0.0..=1.0`,
  `muffle = clamp(occlusion + 0.35 * air_absorption * clamp(distance / range, 0, 1), 0, 1)`
  and `cutoff = 20000 * (400 / 20000)^muffle` Hz (`LOWPASS_MAX_HZ` to
  `LOWPASS_MIN_HZ`). A source without a place in the world has no distance
  for air to absorb over.

## Room reverb

- `set_reverb(Reverb)` sets one shared stereo room; `reverb()` returns it
  sanitized. `Reverb::OFF` (the default), `SMALL_ROOM`, `HALL` and `CAVERN`
  are presets. Fields are clamped, with a fallback when not finite: `wet`
  (tail level) to `0.0..=1.0` (`0.0`), `decay` (RT60 seconds) to
  `0.1..=10.0` (`0.1`), `damping` (high-frequency absorption, `0.0` bright
  stone to `1.0` heavily damped) to `0.0..=1.0` (`0.5`), and `predelay`
  (seconds before the tail) to `0.0..=0.25` (`0.0`).
- `EmitterState::reverb` and `Oneshot::reverb` (in `0.0..=1.0`, `0.0` by
  default and when not finite) are each voice's send: the share of its own
  output, after volume, buses, panning and muffling, that enters the room.
  Sends default to dry, so `Ui` and `Music` stay dry unless a game opts
  them in. The tail is heard on top of the dry mix at `send * wet`.
- `emitter_reverb(id)` gives that gain for a tracked emitter:
  `clamp(emitter.reverb, 0, 1) * reverb().wet`, or `0.0` while the engine or
  the emitter's bus is muted or paused.
- The room is Jezar's public-domain Freeverb (Schroeder-Moorer): the send
  bus summed to mono through a pre-delay, eight parallel damped feedback
  combs and four series all-passes per channel, the right channel's delays
  23 samples (at 44.1 kHz) longer for a wide tail. Delays scale from
  Freeverb's 44.1 kHz tuning to the output rate, and each comb's feedback is
  `10^(-3 * delay / decay)` (at most 0.995). Natively it runs live and
  allocation-free on the audio thread, idling once the room is off or its
  tail has died away; a browser renders the same network's impulse response
  (`predelay + 1.1 * decay` seconds, at most 6) into a `ConvolverNode`.
- Room changes never click. Natively `wet`, `decay` and `damping` move over
  5 ms and a new `predelay` crossfades in over it; a browser loads a new
  room into a second convolver and crossfades to it over 40 ms, so ringing
  tails carry on into the new room. A changed send reaches its voice over
  5 ms. Setting the room already in effect does nothing.

## Master limiter

- The master output always runs through a stereo-linked peak limiter.
  Natively it has no look-ahead and is exactly transparent, passing every
  sample untouched, until a frame's louder channel would exceed full scale;
  it then drops at once to hold that frame at full scale, both channels
  alike so the stereo image holds, and recovers exponentially with a 50 ms
  time constant. A browser uses a `DynamicsCompressorNode` as a ceiling
  (threshold -0.5 dB, hard knee, ratio 20, attack 1 ms, release 50 ms).

## Browser Web Audio Playback (`wasm32`)

- **Autoplay unlock**: browsers typically start a new `AudioContext` in the
  `suspended` state until a user gesture occurs. Call `AudioEngine::resume()`
  from a user input handler (pointer/key event) to unlock playback cleanly;
  `AudioEngine` also automatically attempts to resume a suspended context when
  unpaused playback is active (`play_oneshot`, `sync_emitter`, `update`).
  Until the context runs, emitters wait and start with it, and one-shots are
  dropped (`play_oneshot` returns `false`): none is kept to play late.
- **Asynchronous decoding & synchronous PCM**: `load_clip` starts decoding
  asynchronously via `AudioContext::decodeAudioData`; emitters and one-shots
  triggered on the same tick before decoding finishes are queued and start
  automatically on `update()` once decoded. `load_pcm` populates an
  `AudioBuffer` synchronously so generated clips play immediately.
- **Supported formats**: on native targets, WAV, PCM, and MP3 are decoded via
  `rodio`/`symphonia`. In browsers, decoding is delegated to the browser's
  `AudioContext::decodeAudioData`, supporting standard browser-decoded formats
  such as WAV, MP3, Ogg Vorbis/Opus (where supported by the browser), and
  AAC/MP4.
- **Fallback**: if `AudioContext` creation fails, `AudioEngine::open()` returns
  `Err(AudioError::DeviceOpen(_))` so games can fall back to
  `AudioEngine::headless()`.

## Spatialization Model

- **Distance attenuation**: quadratic smooth rolloff from `1.0` at distance `0`
  to exact `0.0` at distance `>= range` (`t = clamp(1 - d / range, 0, 1)`,
  `atten = t * t`). When `range <= 0` or is infinite, the emitter is treated
  as non-attenuated 2D audio centered at `pan = 0`. A `range` that is not a
  number is silent.
- **Constant-power stereo panning**: `pan = clamp(dir.dot(listener.right()), -1, 1)`
  (and `0` when `d < 1e-4`), mapped via `theta = (pan + 1) * PI / 4` to
  `left_gain = gain * cos(theta)` and `right_gain = gain * sin(theta)`,
  preserving unity stereo energy (`left_gain^2 + right_gain^2 == gain^2`) across
  all pan positions. Panning hears only left and right: ahead, behind, above
  and below are all `pan = 0`.
- **Direction**: `SpatialMix::direction` is the unit vector to the source in
  the listener's own axes (`+X` right, `+Y` up, `-Z` ahead, from `forward`
  and `up`), and `ZERO` for a source at the listener, without a place in the
  world, or silent.
- **How a mix meets a clip**, identically natively and in a browser:
  - *Non-positional* (no position, or the 2D ranges above): unity gain per
    channel (`left_gain == right_gain == gain`). A mono clip plays equally on
    both outputs and a stereo clip keeps its left and right.
  - *Positional*: the source is one point, so the clip's channels are averaged
    to mono, and `left_gain` and `right_gain` scale that. A stereo clip panned
    hard left is heard whole in the left output.
  - A clip with more than two channels is always averaged to mono.

## Binaural spatialization

- `set_spatialization(Spatialization)` chooses how positional emitters and
  one-shots are placed: `Stereo` (the default) pans them, `Binaural` filters
  each ear by the source's direction. Binaural is for headphones (over
  speakers it colours the sound), so offer it as a game option. Sources
  without a place in the world play the same either way. A change reaches
  playing voices at once, crossfading over 5 ms.
- A binaural source's `SpatialMix` is the centred mix (`pan = 0`,
  `left_gain == right_gain == gain / sqrt(2)`) with its `direction`; each ear
  then hears its clip, folded to mono, at that gain through the head filter
  of `direction`. Averaged over all directions each ear's filter has unit
  energy, so a source keeps the stereo mix's loudness on average: louder
  ahead and on the near side, quieter behind and on the far side.
- **Native**: Gardner and Martin's KEMAR head-related impulse responses (MIT
  Media Lab, 1994), diffuse-field equalized, made minimum phase and cut to 64
  samples at 44.1 kHz (`scripts/kemar-hrtf.ts` writes them to
  `src/hrtf_kemar.bin`; 184 KB in the binary), resampled once to the output
  rate. A direction's filter blends the four measurements around it, from
  -40 degrees elevation (lower directions take -40) to overhead, and the far
  ear is delayed by Woodworth's spherical-head interaural delay (up to
  0.66 ms) through a fractional delay line. Filters and delays move to a new
  direction over 5 ms, with no allocation on the audio thread. At an output
  rate other than 44.1 kHz the resampled filters start one resampling
  window early, a latency of 0.36 ms or more on both ears.
- **Browser (`wasm32`)**: a `PannerNode` with the `"HRTF"` panning model (the
  browser's own measured head filters) at the source's `direction`, its
  distance rolloff off (the engine sets the gain). Its signal is scaled so
  each ear's energy averages the native filters' over all directions; the
  two targets' filters come from different heads, so they colour a source
  somewhat differently.
- The KEMAR data is free to use provided its authors are cited:
  `src/LICENSE-mit-kemar.txt` carries the notice, which ships with any game
  using the native `playback` feature.

## Examples

The procedural example generates a bank of footsteps, chooses a region
with a seeded RNG and layers a gravel sound over each step.

```sh
cargo run -p sgl-audio-examples --example procedural
cargo run -p sgl-audio-examples --example procedural -- --headless
```
