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
    through `GainNode`s into a `ChannelMergerNode`), with asynchronous clip
    decoding.
- **Headless mode** (`AudioEngine::headless`): tracks loaded clips, listener
  pose, master volume, mute/pause state, emitters, and computed `SpatialMix`
  without opening an audio output device or decoding anything.

## Playback

- **Clips are decoded once**, by `load_clip`: natively before it returns, so
  load long clips outside gameplay, and in a browser in the background. Every
  play reads the decoded samples, which a native engine holds as 32-bit
  floats: about 21 MB for a minute of 44.1 kHz stereo. A clip that cannot be
  decoded stays loaded (`has_clip`) and never plays (`play_oneshot` returns
  `false`).
- **Every call is heard at once.** `set_paused`, `set_muted`,
  `set_master_volume`, `sync_emitter` and `play_oneshot` act on the live
  voices themselves, so a game whose loop has stopped still pauses its audio.
  `update` applies the listener's pose and releases what has finished; call it
  once a frame.
- **Gains never step.** A voice reaches newly set gains over 5 ms, so a moving
  source, a volume change, a mute, a pause and a stop are free of clicks. A
  paused voice fades out, holds its place in its clip, and fades back in.
- **A non-looping emitter plays its clip once.** Its voice is released when
  the clip ends, and it plays again when `playing` goes `false` and `true`, or
  its clip changes. Changing an emitter's clip or looping mode restarts it.
- **At most 64 one-shots sound at once.** Past that, a new one takes the place
  of the quietest when it is louder, and is otherwise not played
  (`play_oneshot` returns `false`). Emitters are the game's to count.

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
