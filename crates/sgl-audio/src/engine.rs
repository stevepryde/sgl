//! Retained audio engine supporting live native playback, browser Web Audio
//! playback (`wasm32`), and deterministic headless mode.

#[cfg(feature = "playback")]
use crate::spatial::has_place;
use crate::spatial::{Listener3d, SpatialMix, spatialize};
use core::fmt;
use glam::Vec3;
use std::collections::{HashMap, HashSet};

#[cfg(all(feature = "playback", not(target_arch = "wasm32")))]
use crate::native::{NativeBackend as LiveBackend, NativeVoice as Voice};
#[cfg(feature = "playback")]
use crate::voice::{VoiceMix, VoiceStart};
#[cfg(all(feature = "playback", target_arch = "wasm32"))]
use crate::web::{WebAudioBackend as LiveBackend, WebVoice as Voice};

/// Error returned when audio initialization or playback fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioError {
    /// Failed to open the native audio output device or browser Web Audio
    /// `AudioContext`.
    DeviceOpen(String),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceOpen(message) => write!(f, "failed to open audio output device: {message}"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Desired state of a tracked emitter passed to [`AudioEngine::sync_emitter`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmitterState {
    /// Clip identifier loaded via [`AudioEngine::load_clip`].
    pub clip: String,
    /// Optional 3D world position; `None` plays as centered non-attenuated 2D audio.
    pub position: Option<Vec3>,
    /// Maximum audible distance in world units. `<= 0.0` or infinite plays
    /// the emitter as centered non-attenuated 2D audio; a range that is not
    /// a number silences it.
    pub range: f32,
    /// Emitter linear volume multiplier (`>= 0.0`).
    pub volume: f32,
    /// Whether the emitter should be actively playing.
    pub playing: bool,
    /// Whether the emitter loops continuously while playing. A non-looping
    /// emitter plays its clip once and then stays silent until `playing`
    /// goes `false` and `true` again, or its clip changes.
    pub looping: bool,
}

impl Default for EmitterState {
    fn default() -> Self {
        Self {
            clip: String::new(),
            position: None,
            range: 0.0,
            volume: 1.0,
            playing: false,
            looping: false,
        }
    }
}

impl EmitterState {
    fn spatial(&self) -> Option<(Vec3, f32)> {
        self.position.map(|position| (position, self.range))
    }
}

/// One-shots that may sound at once. More than a busy scene layers audibly:
/// past it the quietest are masked by the rest, and a caller that never stops
/// triggering them cannot grow the mix without bound.
#[cfg(feature = "playback")]
const MAX_ONESHOTS: usize = 64;

/// What an emitter is playing, or played to its end.
#[cfg(feature = "playback")]
struct Playback {
    clip: String,
    revision: u64,
    looping: bool,
    /// `None` once a non-looping clip has played to its end.
    voice: Option<Voice>,
}

struct TrackedEmitter {
    state: EmitterState,
    mix: SpatialMix,
    #[cfg(feature = "playback")]
    playback: Option<Playback>,
}

#[cfg(feature = "playback")]
impl TrackedEmitter {
    /// Starts, updates, releases or stops this emitter's voice to match its
    /// state and mix.
    fn sync_voice(&mut self, clips: &HashMap<String, u64>, live: &LiveBackend) {
        let revision = if self.state.playing {
            clips.get(&self.state.clip).copied()
        } else {
            None
        };
        let Some(revision) = revision else {
            self.playback = None;
            return;
        };
        let mix = VoiceMix::new(&self.mix, is_positional(self.state.spatial()));

        if let Some(playback) = &mut self.playback
            && playback.clip == self.state.clip
            && playback.revision == revision
            && playback.looping == self.state.looping
        {
            if playback.voice.as_ref().is_some_and(Voice::has_ended) {
                playback.voice = None;
            } else if let Some(voice) = &playback.voice {
                voice.set_mix(mix);
            }
            return;
        }

        // Stop the voice of the clip or looping mode being left before its
        // successor starts.
        self.playback = None;
        if let VoiceStart::Started(voice) =
            live.start(&self.state.clip, revision, self.state.looping, mix, false)
        {
            self.playback = Some(Playback {
                clip: self.state.clip.clone(),
                revision,
                looping: self.state.looping,
                voice: Some(voice),
            });
        }
    }
}

#[cfg(feature = "playback")]
enum OneshotState {
    /// Waiting for its clip to decode or for the output to resume.
    Pending {
        clip: String,
        revision: u64,
    },
    Playing(Voice),
}

#[cfg(feature = "playback")]
struct Oneshot {
    volume: f32,
    spatial: Option<(Vec3, f32)>,
    /// The gain of its last computed mix, by which the quietest is found.
    gain: f32,
    state: OneshotState,
}

#[cfg(feature = "playback")]
impl Oneshot {
    fn has_ended(&self) -> bool {
        matches!(&self.state, OneshotState::Playing(voice) if voice.has_ended())
    }

    /// Brings the one-shot's voice in line with `mixer`, starting it if it
    /// was waiting. Returns `false` once it has nothing more to play.
    fn advance(
        &mut self,
        mixer: &MixInputs,
        clips: &HashMap<String, u64>,
        live: &LiveBackend,
    ) -> bool {
        let mix = mixer.mix(self.spatial, self.volume);
        self.gain = mix.gain;
        let mix = VoiceMix::new(&mix, is_positional(self.spatial));
        let voice = match &self.state {
            OneshotState::Playing(voice) => {
                if voice.has_ended() {
                    return false;
                }
                voice.set_mix(mix);
                return true;
            }
            OneshotState::Pending { clip, revision } => {
                if clips.get(clip) != Some(revision) {
                    return false;
                }
                match live.start(clip, *revision, false, mix, true) {
                    VoiceStart::Started(voice) => voice,
                    VoiceStart::Pending => return true,
                    VoiceStart::Unavailable => return false,
                }
            }
        };
        self.state = OneshotState::Playing(voice);
        true
    }
}

/// Where a new one-shot goes.
#[cfg(feature = "playback")]
enum Slot {
    Free,
    /// In place of the one-shot at this index, the quietest.
    Replace(usize),
}

/// Finds room for a one-shot of `gain` among at most [`MAX_ONESHOTS`]: a free
/// place, or the quietest one's when the new one is louder. `None` when it is
/// no louder than any that is sounding.
#[cfg(feature = "playback")]
fn oneshot_slot(oneshots: &mut Vec<Oneshot>, gain: f32) -> Option<Slot> {
    if oneshots.len() >= MAX_ONESHOTS {
        oneshots.retain(|oneshot| !oneshot.has_ended());
    }
    if oneshots.len() < MAX_ONESHOTS {
        return Some(Slot::Free);
    }
    let (index, quietest) = oneshots
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.gain.total_cmp(&b.1.gain))?;
    (quietest.gain < gain).then_some(Slot::Replace(index))
}

/// Whether a source at `spatial` has a place in the world, so that its clip
/// plays folded to mono and panned.
#[cfg(feature = "playback")]
pub(crate) fn is_positional(spatial: Option<(Vec3, f32)>) -> bool {
    spatial.is_some_and(|(_, range)| has_place(range))
}

enum Backend {
    Headless,
    #[cfg(feature = "playback")]
    Live(LiveBackend),
}

/// Spatial audio engine with live native/Web Audio playback and deterministic
/// headless mode.
///
/// A live engine's voices follow every call at once: [`Self::set_paused`],
/// [`Self::set_muted`], [`Self::set_master_volume`], [`Self::sync_emitter`]
/// and [`Self::play_oneshot`] need no [`Self::update`] to be heard.
/// [`Self::update`] applies the listener's pose and releases what has
/// finished; call it once a frame.
pub struct AudioEngine {
    /// Loaded clip identifiers, each with the revision of its bytes.
    clips: HashMap<String, u64>,
    next_clip_revision: u64,
    listener: Listener3d,
    master_volume: f32,
    muted: bool,
    paused: bool,
    // Keep voices before `backend` so they stop and disconnect before the
    // output device or Web Audio `AudioContext` is dropped.
    emitters: HashMap<u64, TrackedEmitter>,
    #[cfg(feature = "playback")]
    oneshots: Vec<Oneshot>,
    backend: Backend,
}

impl AudioEngine {
    /// Opens a live audio output backend when the `playback` feature is
    /// enabled (the default native output device via `rodio`, or a browser Web
    /// Audio `AudioContext` on `wasm32`); otherwise returns [`Self::headless`].
    pub fn open() -> Result<Self, AudioError> {
        #[cfg(feature = "playback")]
        {
            LiveBackend::open()
                .map(|live| Self::with_backend(Backend::Live(live)))
                .map_err(AudioError::DeviceOpen)
        }
        #[cfg(not(feature = "playback"))]
        {
            Ok(Self::headless())
        }
    }

    /// Creates a headless audio engine that never touches audio hardware.
    ///
    /// Tracks clips, listener pose, master volume, mute/pause state, emitters,
    /// and computed [`SpatialMix`] values deterministically. It decodes
    /// nothing and keeps no clip bytes.
    #[must_use]
    pub fn headless() -> Self {
        Self::with_backend(Backend::Headless)
    }

    fn with_backend(backend: Backend) -> Self {
        Self {
            clips: HashMap::new(),
            next_clip_revision: 1,
            listener: Listener3d::default(),
            master_volume: 1.0,
            muted: false,
            paused: false,
            emitters: HashMap::new(),
            #[cfg(feature = "playback")]
            oneshots: Vec::new(),
            backend,
        }
    }

    /// Returns `true` when running without a live audio output backend (native
    /// or browser Web Audio).
    #[must_use]
    pub fn is_headless(&self) -> bool {
        matches!(self.backend, Backend::Headless)
    }

    /// Attempts to unlock and resume a suspended audio backend.
    ///
    /// On `wasm32` with the `playback` feature, calls `AudioContext::resume()`
    /// if the context is currently suspended and the engine is not paused via
    /// [`Self::set_paused`]. Call this from a browser user-gesture handler
    /// (such as a pointer or key event) to satisfy autoplay policies.
    ///
    /// No-op on native targets and in headless mode.
    #[cfg_attr(
        not(all(feature = "playback", target_arch = "wasm32")),
        allow(clippy::unused_self)
    )]
    pub fn resume(&mut self) {
        #[cfg(all(feature = "playback", target_arch = "wasm32"))]
        if !self.paused
            && let Backend::Live(live) = &self.backend
        {
            live.resume_now();
        }
    }

    /// Loads or replaces encoded audio bytes (e.g., WAV or MP3) for `id`.
    ///
    /// A live engine decodes the clip once, here, and every play reads the
    /// decoded samples: natively before this returns, so load long clips
    /// outside gameplay; on `wasm32` asynchronously via
    /// `AudioContext::decodeAudioData`, with emitters and one-shots triggered
    /// before decoding finishes starting on [`Self::update`] once it has.
    #[cfg_attr(not(feature = "playback"), allow(clippy::needless_pass_by_value))]
    pub fn load_clip(&mut self, id: impl Into<String>, bytes: Vec<u8>) {
        let id = id.into();
        let revision = self.next_clip_revision;
        self.next_clip_revision = self.next_clip_revision.wrapping_add(1).max(1);
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &mut self.backend {
            live.load_clip(&id, revision, bytes);
        }
        #[cfg(not(feature = "playback"))]
        let _ = bytes;
        self.clips.insert(id, revision);
    }

    /// Returns whether a clip with `id` is currently loaded.
    #[must_use]
    pub fn has_clip(&self, id: &str) -> bool {
        self.clips.contains_key(id)
    }

    /// Removes a loaded clip from the cache.
    pub fn remove_clip(&mut self, id: &str) {
        self.clips.remove(id);
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &mut self.backend {
            live.remove_clip(id);
        }
    }

    /// Updates the 3D listener pose used for spatialization, which the next
    /// [`Self::update`] applies.
    pub fn set_listener(&mut self, listener: Listener3d) {
        self.listener = listener;
    }

    /// Returns the current 3D listener pose.
    #[must_use]
    pub fn listener(&self) -> Listener3d {
        self.listener
    }

    /// Sets the master linear volume multiplier (`>= 0.0`).
    pub fn set_master_volume(&mut self, volume: f32) {
        self.master_volume = sanitize_volume(volume);
        self.refresh();
    }

    /// Mutes or unmutes all output without losing emitter state.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.refresh();
    }

    /// Pauses or resumes all active playback, at once: every voice fades out
    /// and holds its place in its clip until resumed.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.refresh();
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            live.set_paused(paused);
        }
    }

    /// Creates, updates, restarts (if the clip or looping mode changed), or
    /// stops the emitter identified by `id`.
    pub fn sync_emitter(&mut self, id: u64, state: EmitterState) {
        let mixer = self.mix_inputs();
        let mix = mixer.emitter(&state);
        let emitter = self.emitters.entry(id).or_insert_with(|| TrackedEmitter {
            state: EmitterState::default(),
            mix,
            #[cfg(feature = "playback")]
            playback: None,
        });
        emitter.state = state;
        emitter.mix = mix;
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            emitter.sync_voice(&self.clips, live);
            if emitter.state.playing && !self.paused {
                live.wake();
            }
        }
    }

    /// Stops and removes emitter `id`.
    pub fn remove_emitter(&mut self, id: u64) {
        self.emitters.remove(&id);
    }

    /// Removes all tracked emitters whose IDs are not present in `keep`.
    pub fn retain_emitters(&mut self, keep: &HashSet<u64>) {
        self.emitters.retain(|id, _| keep.contains(id));
    }

    /// Plays a one-shot clip from the loaded clip cache, optionally spatialized
    /// at `(position, range)`.
    ///
    /// Returns `true` if the one-shot will be heard (it is playing, or queued
    /// until its clip finishes decoding or the engine is resumed), and always
    /// for a loaded clip in headless mode. Returns `false` if the clip is
    /// missing or failed to decode, if 64 one-shots are already sounding and
    /// none is quieter than this one (a louder one replaces the quietest), or
    /// if a browser has not yet let the page play audio: a one-shot triggered
    /// then is dropped, not kept to play late.
    #[cfg_attr(not(feature = "playback"), allow(clippy::unused_self))]
    pub fn play_oneshot(&mut self, clip: &str, volume: f32, spatial: Option<(Vec3, f32)>) -> bool {
        let Some(&revision) = self.clips.get(clip) else {
            return false;
        };

        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            if !self.paused {
                live.wake();
                if live.is_locked() {
                    return false;
                }
            }
            let mix = self.mix_inputs().mix(spatial, volume);
            let Some(slot) = oneshot_slot(&mut self.oneshots, mix.gain) else {
                return false;
            };
            let voice_mix = VoiceMix::new(&mix, is_positional(spatial));
            let state = match live.start(clip, revision, false, voice_mix, true) {
                VoiceStart::Started(voice) => OneshotState::Playing(voice),
                VoiceStart::Pending => OneshotState::Pending {
                    clip: clip.to_owned(),
                    revision,
                },
                VoiceStart::Unavailable => return false,
            };
            if let Slot::Replace(index) = slot {
                self.oneshots.swap_remove(index);
            }
            self.oneshots.push(Oneshot {
                volume,
                spatial,
                gain: mix.gain,
                state,
            });
            return true;
        }

        // Headless mode: the clip is loaded, and there is nothing to play it.
        let _ = (revision, volume, spatial);
        true
    }

    /// Recomputes spatial gains for all active emitters and one-shots against
    /// the current listener, master volume, mute, and pause state, starts any
    /// queued voices whose browser decode finished, and releases one-shots
    /// and non-looping emitter voices that have played to their end.
    pub fn update(&mut self) {
        self.refresh();
        #[cfg(feature = "playback")]
        if !self.paused
            && let Backend::Live(live) = &self.backend
            && (!self.oneshots.is_empty()
                || self.emitters.values().any(|emitter| emitter.state.playing))
        {
            live.wake();
        }
    }

    /// Returns the last computed [`SpatialMix`] for emitter `id`, if tracked.
    #[must_use]
    pub fn emitter_mix(&self, id: u64) -> Option<SpatialMix> {
        self.emitters.get(&id).map(|emitter| emitter.mix)
    }

    fn mix_inputs(&self) -> MixInputs {
        MixInputs {
            listener: self.listener,
            master: if self.muted || self.paused {
                0.0
            } else {
                self.master_volume
            },
        }
    }

    /// Recomputes every mix and brings the live voices in line with them.
    fn refresh(&mut self) {
        let mixer = self.mix_inputs();
        for emitter in self.emitters.values_mut() {
            emitter.mix = mixer.emitter(&emitter.state);
            #[cfg(feature = "playback")]
            if let Backend::Live(live) = &self.backend {
                emitter.sync_voice(&self.clips, live);
            }
        }
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            let clips = &self.clips;
            self.oneshots
                .retain_mut(|oneshot| oneshot.advance(&mixer, clips, live));
        }
    }
}

#[cfg(all(test, feature = "playback", not(target_arch = "wasm32")))]
impl AudioEngine {
    /// A live engine whose mixer the test pulls, in place of a device.
    pub(crate) fn offline(sample_rate: u32) -> (Self, crate::native::testing::OfflineOutput) {
        let (live, output) = LiveBackend::offline(sample_rate);
        (Self::with_backend(Backend::Live(live)), output)
    }

    /// Voices the engine holds: playing emitters' and one-shots'.
    pub(crate) fn held_voices(&self) -> usize {
        let emitters = self
            .emitters
            .values()
            .filter(|emitter| {
                emitter
                    .playback
                    .as_ref()
                    .is_some_and(|playback| playback.voice.is_some())
            })
            .count();
        emitters + self.oneshots.len()
    }
}

fn sanitize_volume(volume: f32) -> f32 {
    if volume.is_finite() {
        volume.max(0.0)
    } else {
        0.0
    }
}

/// What every mix is computed against.
#[derive(Clone, Copy)]
struct MixInputs {
    listener: Listener3d,
    /// The master volume, or zero while muted or paused.
    master: f32,
}

impl MixInputs {
    fn mix(&self, spatial: Option<(Vec3, f32)>, volume: f32) -> SpatialMix {
        let scaled_volume = sanitize_volume(volume) * self.master;
        if scaled_volume == 0.0 {
            return SpatialMix::SILENT;
        }
        match spatial {
            Some((position, range)) => spatialize(&self.listener, position, range, scaled_volume),
            None => SpatialMix::centered(scaled_volume),
        }
    }

    fn emitter(&self, state: &EmitterState) -> SpatialMix {
        if !state.playing {
            return SpatialMix::SILENT;
        }
        self.mix(state.spatial(), state.volume)
    }
}
