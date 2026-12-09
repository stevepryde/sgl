# sgl-audio

Deterministic 3D spatialization and safe audio playback for SGL games.

## Features

- **Deterministic 3D spatialization** (`Listener3d`, `SpatialMix`, `spatialize`):
  always available with zero audio-device dependencies, suitable for headless
  tests, servers, and `wasm32` (`--no-default-features` compiles with zero
  audio or `web-sys` dependencies).
- **Safe live playback** (`AudioEngine`), with the same gains on every target:
  - **Native**: behind the default `playback` feature, voices that `rodio`'s
    mixer pulls from clips decoded once, with no lock, allocation or decoding
    on the audio thread and no `unsafe` code.
  - **Browser (`wasm32`)**: backed by the Web Audio API behind the same
    default `playback` feature (`AudioContext`, an `AudioBufferSourceNode`
    through a `BiquadFilterNode` and `GainNode`s into a `ChannelMergerNode`),
    with asynchronous clip decoding.
- **Mixer buses, pitch and muffling**: every emitter and one-shot plays on a
  `Bus` (`Sfx`, `Ambience`, `Music`, `Ui`) with its own volume, mute and
  pause, at its own `pitch` and `start_phase`, through a low-pass filter set
  by `occlusion` and `air_absorption`. `doppler_pitch` and
  `lowpass_cutoff_hz` are the pure formulas behind moving and muffled sources.
- **Headless mode** (`AudioEngine::headless`): tracks loaded clips, listener
  pose, master and bus controls, emitters, and computed `SpatialMix` and
  low-pass cutoffs (`emitter_cutoff_hz`) without opening an audio output
  device or decoding anything.

## Playback

- **Clips are named once.** `load_clip(name, bytes)` returns the name's
  `ClipId`, the same on every reload; emitters and one-shots take it, so
  `EmitterState` is `Copy` and syncing one every frame allocates nothing.
  `remove_clip` leaves the `ClipId` playing nothing until the name is loaded
  again; `clip_id(name)` finds a loaded clip's.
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
- **A non-looping emitter plays its clip once.** Its voice is released when
  the clip ends, and it plays again when `playing` goes `false` and `true`, or
  its clip changes. Changing an emitter's clip or looping mode restarts it;
  every other field reaches the playing voice without a restart.
- **At most 64 one-shots sound at once.** Past that, a new one takes the place
  of the quietest when it is louder, and is otherwise not played
  (`play_oneshot` returns `false`). Emitters are the game's to count.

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
  through its clip, interpolating linearly between frames; a browser sets the
  `AudioBufferSourceNode`'s `playbackRate`.
- `start_phase` is where a starting voice begins, as a share of its clip in
  `0.0..1.0` (wrapped; `0.0` when not finite). Give emitters sharing a loop
  different phases so they do not play it in step.
- `doppler_pitch(listener, listener_velocity, source_position,
  source_velocity, speed_of_sound)` gives the classical Doppler shift
  `(c + v_l) / (c + v_s)` along the line between them (`v_l` the listener's
  speed towards the source, `v_s` the source's away from the listener),
  clamped to `0.25..=4.0`, and `1.0` when they coincide or an input is
  invalid. Multiply it into `pitch`.

## Occlusion and air absorption

- Each voice runs through a second-order Butterworth low-pass filter: natively
  an allocation-free biquad (RBJ Audio EQ Cookbook, held below 0.49 of the
  clip's sample rate, and bypassed while fully open), in a browser a
  `BiquadFilterNode`. A new cutoff is reached over the same 5 ms as a gain.
- `lowpass_cutoff_hz(occlusion, air_absorption, distance, range)` gives the
  cutoff: with both amounts clamped to `0.0..=1.0`,
  `muffle = clamp(occlusion + 0.35 * air_absorption * clamp(distance / range, 0, 1), 0, 1)`
  and `cutoff = 20000 * (400 / 20000)^muffle` Hz (`LOWPASS_MAX_HZ` to
  `LOWPASS_MIN_HZ`). A source without a place in the world has no distance
  for air to absorb over.

## Browser Web Audio Playback (`wasm32`)

- **Autoplay unlock**: browsers typically start a new `AudioContext` in the
  `suspended` state until a user gesture occurs. Call `AudioEngine::resume()`
  from a user input handler (pointer/key event) to unlock playback cleanly;
  `AudioEngine` also automatically attempts to resume a suspended context when
  unpaused playback is active (`play_oneshot`, `sync_emitter`, `update`).
  Until the context runs, emitters wait and start with it, and one-shots are
  dropped (`play_oneshot` returns `false`): none is kept to play late.
- **Asynchronous decoding & same-tick play**: `load_clip` starts decoding
  asynchronously via `AudioContext::decodeAudioData`. Emitters and one-shots
  triggered on the same tick before decoding finishes are queued and start
  automatically on `update()` once decoded.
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
  all pan positions.
- **How a mix meets a clip**, identically natively and in a browser:
  - *Non-positional* (no position, or the 2D ranges above): unity gain per
    channel (`left_gain == right_gain == gain`). A mono clip plays equally on
    both outputs and a stereo clip keeps its left and right.
  - *Positional*: the source is one point, so the clip's channels are averaged
    to mono, and `left_gain` and `right_gain` scale that. A stereo clip panned
    hard left is heard whole in the left output.
  - A clip with more than two channels is always averaged to mono.
