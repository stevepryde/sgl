//! Retained audio engine supporting live native playback, browser Web Audio
//! playback (`wasm32`), and deterministic headless mode.

use crate::clip::{ClipRegion, PcmChannels, PcmError, validate_pcm};
use crate::reverb::Reverb;
#[cfg(feature = "playback")]
use crate::spatial::sanitize_phase;
use crate::spatial::{
    Listener3d, SpatialMix, Spatialization, has_place, lowpass_cutoff_hz, sanitize_pitch,
    sanitize_unit, spatialize,
};
use core::fmt;
use glam::Vec3;
use std::collections::{HashMap, HashSet};

#[cfg(all(feature = "playback", not(target_arch = "wasm32")))]
use crate::native::{NativeBackend as LiveBackend, NativeVoice as Voice};
#[cfg(feature = "playback")]
use crate::voice::{Cue, VoiceMix, VoiceParams, VoiceStart};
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

/// A loaded clip's handle, from [`AudioEngine::load_clip`] or [`AudioEngine::load_pcm`].
///
/// A name keeps its `ClipId` for the engine's life: reloading it gives the
/// same one, and a removed clip's `ClipId` plays nothing until its name is
/// loaded again. [`Self::NONE`] (the default) never names a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClipId(pub(crate) u32);

impl ClipId {
    /// No clip: an emitter or one-shot of it is silent.
    pub const NONE: Self = Self(0);

    /// Whether this is [`Self::NONE`].
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

/// A mixer bus: a group of emitters and one-shots with its own volume, mute
/// and pause, applied on top of the engine's master controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Bus {
    /// Sound effects, the default.
    #[default]
    Sfx,
    /// Environmental loops and beds.
    Ambience,
    Music,
    /// Interface feedback, such as menu clicks.
    Ui,
}

impl Bus {
    /// Every bus, in index order.
    pub const ALL: [Self; 4] = [Self::Sfx, Self::Ambience, Self::Music, Self::Ui];

    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// One bus's controls.
#[derive(Clone, Copy)]
struct BusControls {
    volume: f32,
    muted: bool,
    paused: bool,
}

impl BusControls {
    const DEFAULT: Self = Self {
        volume: 1.0,
        muted: false,
        paused: false,
    };

    /// The volume, or zero while muted or paused.
    fn gain(self) -> f32 {
        if self.muted || self.paused {
            0.0
        } else {
            self.volume
        }
    }
}

/// Desired state of a tracked emitter passed to [`AudioEngine::sync_emitter`].
///
/// Changing `clip`, `region` or `looping` restarts playback. `start_phase` applies
/// only when starting. Other controls update the active voice in place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmitterState {
    /// A registered encoded or PCM clip.
    pub clip: ClipId,
    /// Optional 3D world position; `None` plays as centered non-attenuated 2D audio.
    pub position: Option<Vec3>,
    /// Maximum audible distance in world units. `<= 0.0` or infinite plays
    /// the emitter as centered non-attenuated 2D audio; a range that is not
    /// a number silences it.
    pub range: f32,
    /// Emitter linear volume multiplier (`>= 0.0`).
    pub volume: f32,
    /// The bus whose volume, mute and pause apply to the emitter.
    pub bus: Bus,
    /// Playback rate: `2.0` plays an octave up in half the time. Clamped to
    /// [`crate::MIN_PITCH`]`..=`[`crate::MAX_PITCH`]; zero, negative or not
    /// finite holds the clip silent in place.
    pub pitch: f32,
    /// Where in the region a starting voice begins, as a share of its length
    /// in `0.0..1.0` (wrapped; `0.0` when not finite), so emitters sharing a
    /// loop do not play it in step.
    pub start_phase: f32,
    /// Play just this interval. Defaults to the whole clip.
    pub region: Option<ClipRegion>,
    /// How much an obstacle muffles the emitter, in `0.0..=1.0`: see
    /// [`crate::lowpass_cutoff_hz`].
    pub occlusion: f32,
    /// How much air muffles the emitter towards the edge of its range, in
    /// `0.0..=1.0`: see [`crate::lowpass_cutoff_hz`].
    pub air_absorption: f32,
    /// Share of the emitter's output sent to the room reverb set by
    /// [`AudioEngine::set_reverb`], in `0.0..=1.0` (`0.0`, dry, by default
    /// and when not finite).
    pub reverb: f32,
    /// Whether the emitter should be actively playing.
    pub playing: bool,
    /// Whether the emitter loops continuously while playing. A non-looping
    /// emitter plays its clip once and then stays silent until `playing`
    /// goes `false` and `true` again, or its clip, region or loop mode changes.
    pub looping: bool,
}

impl Default for EmitterState {
    fn default() -> Self {
        Self {
            clip: ClipId::NONE,
            position: None,
            range: 0.0,
            volume: 1.0,
            bus: Bus::Sfx,
            pitch: 1.0,
            start_phase: 0.0,
            region: None,
            occlusion: 0.0,
            air_absorption: 0.0,
            reverb: 0.0,
            playing: false,
            looping: false,
        }
    }
}

impl EmitterState {
    fn sound(&self) -> Sound {
        Sound {
            volume: self.volume,
            spatial: self.position.map(|position| (position, self.range)),
            bus: self.bus,
            pitch: self.pitch,
            occlusion: self.occlusion,
            air_absorption: self.air_absorption,
            reverb: self.reverb,
        }
    }
}

/// How [`AudioEngine::play_oneshot_with`] plays a one-shot. The fields mean
/// what [`EmitterState`]'s do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oneshot {
    /// Linear volume multiplier (`>= 0.0`).
    pub volume: f32,
    /// `(position, range)` in the world, or `None` for centered 2D audio.
    pub spatial: Option<(Vec3, f32)>,
    pub bus: Bus,
    pub pitch: f32,
    pub start_phase: f32,
    /// Play just this interval. Defaults to the whole clip.
    pub region: Option<ClipRegion>,
    pub occlusion: f32,
    pub air_absorption: f32,
    pub reverb: f32,
}

impl Default for Oneshot {
    fn default() -> Self {
        Self {
            volume: 1.0,
            spatial: None,
            bus: Bus::Sfx,
            pitch: 1.0,
            start_phase: 0.0,
            region: None,
            occlusion: 0.0,
            air_absorption: 0.0,
            reverb: 0.0,
        }
    }
}

#[cfg(feature = "playback")]
impl Oneshot {
    fn cue(self) -> Cue {
        Cue {
            looping: false,
            region: self.region,
            phase: sanitize_phase(self.start_phase),
        }
    }

    fn sound(&self) -> Sound {
        Sound {
            volume: self.volume,
            spatial: self.spatial,
            bus: self.bus,
            pitch: self.pitch,
            occlusion: self.occlusion,
            air_absorption: self.air_absorption,
            reverb: self.reverb,
        }
    }
}

/// What an emitter or one-shot is heard by: everything but its clip.
#[derive(Clone, Copy)]
struct Sound {
    volume: f32,
    spatial: Option<(Vec3, f32)>,
    bus: Bus,
    pitch: f32,
    occlusion: f32,
    air_absorption: f32,
    #[cfg_attr(not(feature = "playback"), allow(dead_code))]
    reverb: f32,
}

/// How a sound is heard: its mix, its low-pass cutoff, and whether each ear
/// hears it through the head filter of its direction.
#[derive(Clone, Copy)]
struct Heard {
    mix: SpatialMix,
    cutoff_hz: f32,
    #[cfg_attr(not(feature = "playback"), allow(dead_code))]
    binaural: bool,
}

#[derive(Clone, Copy)]
struct LoadedClip {
    revision: u64,
    /// Only headless PCM needs metadata here. Live backends own their buffers.
    pcm: Option<(usize, u32)>,
}

/// Loaded clips, by name and by [`ClipId`].
struct Clips {
    ids: HashMap<String, ClipId>,
    entries: Vec<Option<LoadedClip>>,
    next_revision: u64,
}

impl Clips {
    /// Where `clip`'s revision is kept: `None` for [`ClipId::NONE`].
    fn slot(clip: ClipId) -> Option<usize> {
        usize::try_from(clip.0).ok()?.checked_sub(1)
    }

    fn entry(&self, clip: ClipId) -> Option<LoadedClip> {
        self.entries.get(Self::slot(clip)?).copied().flatten()
    }

    #[cfg(feature = "playback")]
    fn revision(&self, clip: ClipId) -> Option<u64> {
        Some(self.entry(clip)?.revision)
    }

    fn register(&mut self, id: &str, pcm: Option<(usize, u32)>) -> (ClipId, u64) {
        let clip = if let Some(&clip) = self.ids.get(id) {
            clip
        } else {
            let next = u32::try_from(self.entries.len() + 1).expect("fewer than 2^32 clip names");
            let clip = ClipId(next);
            self.ids.insert(id.to_owned(), clip);
            self.entries.push(None);
            clip
        };
        let revision = self.next_revision;
        self.next_revision = revision.wrapping_add(1).max(1);
        self.entries[Self::slot(clip).expect("registered id")] = Some(LoadedClip { revision, pcm });
        (clip, revision)
    }

    fn loaded(&self, id: &str) -> Option<ClipId> {
        self.ids
            .get(id)
            .copied()
            .filter(|&clip| self.entry(clip).is_some())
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
    clip: ClipId,
    revision: u64,
    looping: bool,
    region: Option<ClipRegion>,
    /// `None` once a non-looping clip has played to its end.
    voice: Option<Voice>,
}

struct TrackedEmitter {
    state: EmitterState,
    heard: Heard,
    #[cfg(feature = "playback")]
    playback: Option<Playback>,
}

#[cfg(feature = "playback")]
impl TrackedEmitter {
    /// Starts, updates, releases or stops this emitter's voice to match its
    /// state and mix.
    fn sync_voice(&mut self, clips: &Clips, live: &LiveBackend) {
        let revision = if self.state.playing {
            clips.revision(self.state.clip)
        } else {
            None
        };
        let Some(revision) = revision else {
            self.playback = None;
            return;
        };
        let params = voice_params(&self.state.sound(), self.heard);

        if let Some(playback) = &mut self.playback
            && playback.clip == self.state.clip
            && playback.revision == revision
            && playback.looping == self.state.looping
            && playback.region == self.state.region
        {
            if playback.voice.as_ref().is_some_and(Voice::has_ended) {
                playback.voice = None;
            } else if let Some(voice) = &playback.voice {
                voice.set(params);
            }
            return;
        }

        // Stop the voice of the clip or looping mode being left before its
        // successor starts.
        self.playback = None;
        if let VoiceStart::Started(voice) = live.start(
            self.state.clip,
            revision,
            Cue {
                looping: self.state.looping,
                region: self.state.region,
                phase: sanitize_phase(self.state.start_phase),
            },
            params,
            false,
        ) {
            self.playback = Some(Playback {
                clip: self.state.clip,
                revision,
                looping: self.state.looping,
                region: self.state.region,
                voice: Some(voice),
            });
        }
    }
}

#[cfg(feature = "playback")]
enum OneshotState {
    /// Waiting for its clip to decode or for the output to resume.
    Pending {
        clip: ClipId,
        revision: u64,
    },
    Playing(Voice),
}

#[cfg(feature = "playback")]
struct ActiveOneshot {
    options: Oneshot,
    /// The gain of its last computed mix, by which the quietest is found.
    gain: f32,
    state: OneshotState,
}

#[cfg(feature = "playback")]
impl ActiveOneshot {
    fn has_ended(&self) -> bool {
        matches!(&self.state, OneshotState::Playing(voice) if voice.has_ended())
    }

    /// Brings the one-shot's voice in line with `mixer`, starting it if it
    /// was waiting. Returns `false` once it has nothing more to play.
    fn advance(&mut self, mixer: &MixInputs, clips: &Clips, live: &LiveBackend) -> bool {
        let sound = self.options.sound();
        let heard = mixer.hear(&sound);
        self.gain = heard.mix.gain;
        let params = voice_params(&sound, heard);
        let voice = match &self.state {
            OneshotState::Playing(voice) => {
                if voice.has_ended() {
                    return false;
                }
                voice.set(params);
                return true;
            }
            OneshotState::Pending { clip, revision } => {
                if clips.revision(*clip) != Some(*revision) {
                    return false;
                }
                match live.start(*clip, *revision, self.options.cue(), params, true) {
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
fn oneshot_slot(oneshots: &mut Vec<ActiveOneshot>, gain: f32) -> Option<Slot> {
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
pub(crate) fn is_positional(spatial: Option<(Vec3, f32)>) -> bool {
    spatial.is_some_and(|(_, range)| has_place(range))
}

/// What a live voice of `sound` is set to, heard as `heard`.
#[cfg(feature = "playback")]
fn voice_params(sound: &Sound, heard: Heard) -> VoiceParams {
    VoiceParams {
        mix: VoiceMix::new(&heard.mix, is_positional(sound.spatial), heard.binaural),
        direction: heard.mix.direction,
        bus: sound.bus,
        rate: sanitize_pitch(sound.pitch),
        cutoff_hz: heard.cutoff_hz,
        reverb: sanitize_unit(sound.reverb),
    }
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
/// [`Self::set_muted`], [`Self::set_master_volume`], the bus controls,
/// [`Self::sync_emitter`] and [`Self::play_oneshot_with`] need no
/// [`Self::update`] to be heard. [`Self::update`] applies the listener's pose
/// and releases what has finished; call it once a frame.
pub struct AudioEngine {
    clips: Clips,
    listener: Listener3d,
    master_volume: f32,
    muted: bool,
    paused: bool,
    buses: [BusControls; 4],
    /// The sanitized room reverb in effect.
    reverb: Reverb,
    spatialization: Spatialization,
    // Keep voices before `backend` so they stop and disconnect before the
    // output device or Web Audio `AudioContext` is dropped.
    emitters: HashMap<u64, TrackedEmitter>,
    #[cfg(feature = "playback")]
    oneshots: Vec<ActiveOneshot>,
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
    /// Tracks clips, listener pose, master and bus controls, emitters,
    /// computed [`SpatialMix`] values and low-pass cutoffs deterministically.
    /// It decodes nothing and keeps no clip bytes.
    #[must_use]
    pub fn headless() -> Self {
        Self::with_backend(Backend::Headless)
    }

    fn with_backend(backend: Backend) -> Self {
        Self {
            clips: Clips {
                ids: HashMap::new(),
                entries: Vec::new(),
                next_revision: 1,
            },
            listener: Listener3d::default(),
            master_volume: 1.0,
            muted: false,
            paused: false,
            buses: [BusControls::DEFAULT; 4],
            reverb: Reverb::OFF,
            spatialization: Spatialization::Stereo,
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

    /// Loads or replaces encoded audio bytes (e.g., WAV or MP3) named `id`,
    /// and returns the clip's [`ClipId`]: the same one every time `id` is
    /// loaded.
    ///
    /// A live engine decodes the clip once, here, and every play reads the
    /// decoded samples: natively before this returns, so load long clips
    /// outside gameplay; on `wasm32` asynchronously via
    /// `AudioContext::decodeAudioData`, with emitters and one-shots triggered
    /// before decoding finishes starting on [`Self::update`] once it has.
    #[cfg_attr(not(feature = "playback"), allow(clippy::needless_pass_by_value))]
    pub fn load_clip(&mut self, id: impl AsRef<str>, bytes: Vec<u8>) -> ClipId {
        let (clip, revision) = self.clips.register(id.as_ref(), None);
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &mut self.backend {
            live.load_clip(clip, revision, bytes);
        }
        #[cfg(not(feature = "playback"))]
        let _ = (bytes, revision);
        clip
    }

    /// Registers generated mono or interleaved left/right stereo PCM. Samples
    /// must be finite in `-1.0..=1.0`, with at least one complete frame and
    /// a nonzero rate. An error leaves the previous registration untouched.
    /// Ready synchronously, including in browsers. Headless keeps only bounds.
    #[cfg_attr(
        any(not(feature = "playback"), target_arch = "wasm32"),
        allow(clippy::needless_pass_by_value)
    )]
    pub fn load_pcm(
        &mut self,
        name: impl AsRef<str>,
        samples: Vec<f32>,
        channels: PcmChannels,
        sample_rate_hz: u32,
    ) -> Result<ClipId, PcmError> {
        let frames = validate_pcm(&samples, channels, sample_rate_hz)?;
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &mut self.backend {
            #[cfg(target_arch = "wasm32")]
            let buffer = live.prepare_pcm(&samples, channels, sample_rate_hz)?;
            let (clip, revision) = self.clips.register(name.as_ref(), None);
            #[cfg(target_arch = "wasm32")]
            live.load_pcm(clip, revision, buffer);
            #[cfg(not(target_arch = "wasm32"))]
            live.load_pcm(clip, revision, samples, channels, sample_rate_hz);
            return Ok(clip);
        }
        Ok(self
            .clips
            .register(name.as_ref(), Some((frames, sample_rate_hz)))
            .0)
    }

    /// Returns whether a clip named `id` is currently loaded.
    #[must_use]
    pub fn has_clip(&self, id: &str) -> bool {
        self.clips.loaded(id).is_some()
    }

    /// The [`ClipId`] of the clip named `id`, if it is currently loaded.
    #[must_use]
    pub fn clip_id(&self, id: &str) -> Option<ClipId> {
        self.clips.loaded(id)
    }

    /// Removes the loaded clip named `id`: its emitters stop, and its
    /// [`ClipId`] plays nothing until `id` is loaded again.
    pub fn remove_clip(&mut self, id: &str) {
        let Some(&clip) = self.clips.ids.get(id) else {
            return;
        };
        if let Some(entry) = Clips::slot(clip).and_then(|slot| self.clips.entries.get_mut(slot)) {
            *entry = None;
        }
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &mut self.backend {
            live.remove_clip(clip);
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

    /// Sets `bus`'s linear volume multiplier (`>= 0.0`, `1.0` by default;
    /// `0.0` when not finite), applied on top of the master volume.
    pub fn set_bus_volume(&mut self, bus: Bus, volume: f32) {
        self.buses[bus.index()].volume = sanitize_volume(volume);
        self.refresh();
    }

    /// Returns `bus`'s volume multiplier.
    #[must_use]
    pub fn bus_volume(&self, bus: Bus) -> f32 {
        self.buses[bus.index()].volume
    }

    /// Mutes or unmutes `bus`: its clips keep running, silent.
    pub fn set_bus_muted(&mut self, bus: Bus, muted: bool) {
        self.buses[bus.index()].muted = muted;
        self.refresh();
    }

    /// Returns whether `bus` is muted.
    #[must_use]
    pub fn is_bus_muted(&self, bus: Bus) -> bool {
        self.buses[bus.index()].muted
    }

    /// Pauses or resumes `bus`, at once: its voices fade out and hold their
    /// place in their clips until resumed, while other buses play on.
    pub fn set_bus_paused(&mut self, bus: Bus, paused: bool) {
        self.buses[bus.index()].paused = paused;
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            live.set_bus_paused(bus, paused);
        }
        self.refresh();
    }

    /// Returns whether `bus` is paused.
    #[must_use]
    pub fn is_bus_paused(&self, bus: Bus) -> bool {
        self.buses[bus.index()].paused
    }

    /// Sets the room reverb every voice's [`EmitterState::reverb`] or
    /// [`Oneshot::reverb`] send is heard through, each field clamped to its
    /// range (see [`Reverb`]). Heard at once, without a click: the tail's
    /// level, decay and damping move over 5 ms and a new pre-delay
    /// crossfades in, and ringing tails carry on into the new room. Setting
    /// the room already in effect does nothing.
    pub fn set_reverb(&mut self, reverb: Reverb) {
        let reverb = reverb.sanitized();
        if reverb == self.reverb {
            return;
        }
        self.reverb = reverb;
        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            live.set_reverb(reverb);
        }
    }

    /// Returns the sanitized room reverb in effect ([`Reverb::OFF`] by
    /// default).
    #[must_use]
    pub fn reverb(&self) -> Reverb {
        self.reverb
    }

    /// Sets how positional emitters and one-shots are placed around the
    /// listener ([`Spatialization::Stereo`] by default). Heard at once: each
    /// playing voice crossfades to the new mode over 5 ms.
    pub fn set_spatialization(&mut self, spatialization: Spatialization) {
        self.spatialization = spatialization;
        self.refresh();
    }

    /// Returns how positional sources are placed around the listener.
    #[must_use]
    pub fn spatialization(&self) -> Spatialization {
        self.spatialization
    }

    /// Creates, updates, restarts (if the clip, region or looping mode changed), or
    /// stops the emitter identified by `id`. Changes to live controls reuse
    /// the playing voice.
    pub fn sync_emitter(&mut self, id: u64, state: EmitterState) {
        let heard = self.mix_inputs().emitter(&state);
        let emitter = self.emitters.entry(id).or_insert_with(|| TrackedEmitter {
            state,
            heard,
            #[cfg(feature = "playback")]
            playback: None,
        });
        emitter.state = state;
        emitter.heard = heard;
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

    /// Removes all tracked emitters whose IDs `keep` returns `false` for.
    pub fn retain_emitters_by(&mut self, mut keep: impl FnMut(u64) -> bool) {
        self.emitters.retain(|&id, _| keep(id));
    }

    /// Plays a one-shot of `clip` at `volume` on [`Bus::Sfx`], optionally
    /// spatialized at `(position, range)`: [`Self::play_oneshot_with`] with
    /// the other [`Oneshot`] fields at their defaults.
    pub fn play_oneshot(
        &mut self,
        clip: ClipId,
        volume: f32,
        spatial: Option<(Vec3, f32)>,
    ) -> bool {
        self.play_oneshot_with(
            clip,
            Oneshot {
                volume,
                spatial,
                ..Oneshot::default()
            },
        )
    }

    /// Plays a one-shot of `clip` from the loaded clip cache as `options`
    /// asks. Its voice follows its bus's controls and the listener until it
    /// ends.
    ///
    /// Returns `true` when accepted (playing or queued
    /// until its clip finishes decoding or the engine is resumed). A region
    /// known to be empty returns `false`. Pending requests with no frames after
    /// decoding are discarded. Headless checks bounds only for generated PCM.
    /// Returns `false` if the clip is
    /// missing or failed to decode, if 64 one-shots are already sounding and
    /// none is quieter than this one (a louder one replaces the quietest), or
    /// if a browser has not yet let the page play audio: a one-shot triggered
    /// then is dropped, not kept to play late.
    #[cfg_attr(not(feature = "playback"), allow(clippy::unused_self))]
    pub fn play_oneshot_with(&mut self, clip: ClipId, options: Oneshot) -> bool {
        let Some(entry) = self.clips.entry(clip) else {
            return false;
        };
        if let Some(region) = options.region
            && (region.start >= region.end
                || entry
                    .pcm
                    .is_some_and(|(frames, rate)| region.resolve(frames, rate).is_none()))
        {
            return false;
        }
        let revision = entry.revision;

        #[cfg(feature = "playback")]
        if let Backend::Live(live) = &self.backend {
            if !self.paused {
                live.wake();
                if live.is_locked() {
                    return false;
                }
            }
            let sound = options.sound();
            let heard = self.mix_inputs().hear(&sound);
            let Some(slot) = oneshot_slot(&mut self.oneshots, heard.mix.gain) else {
                return false;
            };
            let params = voice_params(&sound, heard);
            let state = match live.start(clip, revision, options.cue(), params, true) {
                VoiceStart::Started(voice) => OneshotState::Playing(voice),
                VoiceStart::Pending => OneshotState::Pending { clip, revision },
                VoiceStart::Unavailable => return false,
            };
            if let Slot::Replace(index) = slot {
                self.oneshots.swap_remove(index);
            }
            self.oneshots.push(ActiveOneshot {
                options,
                gain: heard.mix.gain,
                state,
            });
            return true;
        }

        // Headless mode: the clip is loaded, and there is nothing to play it.
        let _ = (revision, options);
        true
    }

    /// Recomputes spatial gains for all active emitters and one-shots against
    /// the current listener, master and bus controls, starts any queued
    /// voices whose browser decode finished, and releases one-shots and
    /// non-looping emitter voices that have played to their end.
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
        self.emitters.get(&id).map(|emitter| emitter.heard.mix)
    }

    /// Returns the last computed low-pass cutoff in Hz for emitter `id`, if
    /// tracked: [`crate::lowpass_cutoff_hz`] of its occlusion, air absorption
    /// and distance from the listener.
    #[must_use]
    pub fn emitter_cutoff_hz(&self, id: u64) -> Option<f32> {
        self.emitters
            .get(&id)
            .map(|emitter| emitter.heard.cutoff_hz)
    }

    /// Returns the reverb send gain of emitter `id`, if tracked:
    /// `clamp(emitter.reverb, 0, 1) * reverb().wet`, or `0.0` while the
    /// engine or the emitter's bus is muted or paused. The tail is heard at
    /// this gain times the emitter's own output.
    #[must_use]
    pub fn emitter_reverb(&self, id: u64) -> Option<f32> {
        let emitter = self.emitters.get(&id)?;
        let bus = self.buses[emitter.state.bus.index()];
        if self.muted || self.paused || bus.muted || bus.paused {
            return Some(0.0);
        }
        Some(sanitize_unit(emitter.state.reverb) * self.reverb.wet)
    }

    fn mix_inputs(&self) -> MixInputs {
        let master = if self.muted || self.paused {
            0.0
        } else {
            self.master_volume
        };
        MixInputs {
            listener: self.listener,
            buses: self.buses.map(|bus| master * bus.gain()),
            spatialization: self.spatialization,
        }
    }

    /// Recomputes every mix and brings the live voices in line with them.
    fn refresh(&mut self) {
        let mixer = self.mix_inputs();
        for emitter in self.emitters.values_mut() {
            emitter.heard = mixer.emitter(&emitter.state);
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

    /// How many times the engine has handed its backend a new room.
    pub(crate) fn room_changes(&self) -> u32 {
        match &self.backend {
            Backend::Live(live) => live.room_changes(),
            Backend::Headless => 0,
        }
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
    /// Each bus's volume times the master volume, or zero while either is
    /// muted or paused.
    buses: [f32; 4],
    spatialization: Spatialization,
}

impl MixInputs {
    fn hear(&self, sound: &Sound) -> Heard {
        let cutoff_hz = match sound.spatial {
            Some((position, range)) => lowpass_cutoff_hz(
                sound.occlusion,
                sound.air_absorption,
                position.distance(self.listener.position),
                range,
            ),
            None => lowpass_cutoff_hz(sound.occlusion, sound.air_absorption, 0.0, 0.0),
        };
        Heard {
            mix: self.mix(sound),
            cutoff_hz,
            binaural: self.spatialization == Spatialization::Binaural
                && is_positional(sound.spatial),
        }
    }

    fn emitter(&self, state: &EmitterState) -> Heard {
        let heard = self.hear(&state.sound());
        if state.playing {
            heard
        } else {
            Heard {
                mix: SpatialMix::SILENT,
                ..heard
            }
        }
    }

    fn mix(&self, sound: &Sound) -> SpatialMix {
        if sanitize_pitch(sound.pitch) == 0.0 {
            return SpatialMix::SILENT;
        }
        let scaled_volume = sanitize_volume(sound.volume) * self.buses[sound.bus.index()];
        if scaled_volume == 0.0 {
            return SpatialMix::SILENT;
        }
        match sound.spatial {
            Some((position, range)) => spatialize(
                &self.listener,
                position,
                range,
                scaled_volume,
                self.spatialization,
            ),
            None => SpatialMix::centered(scaled_volume),
        }
    }
}
