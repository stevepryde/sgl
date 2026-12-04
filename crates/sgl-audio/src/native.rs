//! Native live playback: clips decoded once to PCM, and the voices `rodio`'s
//! mixer pulls from them on the audio thread.

#![cfg(all(feature = "playback", not(target_arch = "wasm32")))]

use crate::voice::{GAIN_RAMP_MICROS, VoiceMix, VoiceStart};
use core::num::NonZero;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::time::Duration;
use rodio::mixer::Mixer;
use rodio::source::UniformSourceIterator;
use rodio::{
    ChannelCount, Decoder, DeviceSinkBuilder, MixerDeviceSink, Sample, SampleRate, Source,
};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

/// A clip's decoded samples, shared by every voice that plays it.
#[derive(Clone)]
struct Pcm {
    /// Interleaved frames of `channels` samples.
    samples: Arc<[Sample]>,
    channels: ChannelCount,
    sample_rate: SampleRate,
}

impl Pcm {
    /// Decodes a whole encoded clip. `None` when the bytes are not audio
    /// `rodio` can decode, or hold no frame.
    fn decode(bytes: Vec<u8>) -> Option<Self> {
        let decoder = Decoder::new(Cursor::new(bytes)).ok()?;
        let channels = decoder.channels();
        let sample_rate = decoder.sample_rate();
        // A stream may change its layout between spans; this keeps the whole
        // clip in the layout it opened with, and passes samples through
        // untouched while the layout holds.
        let mut samples: Vec<Sample> =
            UniformSourceIterator::new(decoder, channels, sample_rate).collect();
        let per_frame = usize::from(channels.get());
        samples.truncate(samples.len() - samples.len() % per_frame);
        if samples.is_empty() {
            return None;
        }
        Some(Self {
            samples: Arc::from(samples),
            channels,
            sample_rate,
        })
    }

    fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.get())
    }

    /// The pair `(x0, x1)` a voice plays for `frame` (see [`crate::voice`]).
    fn pair(&self, frame: usize) -> (Sample, Sample) {
        let per_frame = usize::from(self.channels.get());
        match &self.samples[frame * per_frame..][..per_frame] {
            [mono] => (*mono, *mono),
            [left, right] => (*left, *right),
            many => {
                let mean = many.iter().sum::<Sample>() / Sample::from(self.channels.get());
                (mean, mean)
            }
        }
    }
}

/// A [`VoiceMix`] in one word, so the audio thread never reads the left gain
/// of one update with the right gain of another. Gains are never negative,
/// which leaves the left gain's sign bit to carry `positional`.
fn pack(mix: VoiceMix) -> u64 {
    let left = (mix.left.to_bits() & !SIGN) | if mix.positional { SIGN } else { 0 };
    let right = mix.right.to_bits() & !SIGN;
    (u64::from(left) << 32) | u64::from(right)
}

fn unpack(word: u64) -> VoiceMix {
    let [l0, l1, l2, l3, r0, r1, r2, r3] = word.to_be_bytes();
    let left = u32::from_be_bytes([l0, l1, l2, l3]);
    let right = u32::from_be_bytes([r0, r1, r2, r3]);
    VoiceMix {
        left: f32::from_bits(left & !SIGN),
        right: f32::from_bits(right & !SIGN),
        positional: left & SIGN != 0,
    }
}

/// An `f32`'s sign bit.
const SIGN: u32 = 1 << 31;

/// The packed word of a mix with no output.
const SILENT_WORD: u64 = 0;

/// What the engine and one voice on the audio thread share.
struct VoiceControl {
    /// The packed [`VoiceMix`] the voice ramps towards.
    mix: AtomicU64,
    /// Set by the engine to fade the voice out and end it.
    stopped: AtomicBool,
    /// Set by the voice once it will produce no more samples.
    finished: AtomicBool,
}

/// The engine's handle to a playing voice. Dropping it fades the voice out
/// and ends it.
pub(crate) struct NativeVoice {
    control: Arc<VoiceControl>,
}

impl NativeVoice {
    pub(crate) fn set_mix(&self, mix: VoiceMix) {
        self.control.mix.store(pack(mix), Ordering::Relaxed);
    }

    pub(crate) fn has_ended(&self) -> bool {
        self.control.finished.load(Ordering::Relaxed)
    }
}

impl Drop for NativeVoice {
    fn drop(&mut self) {
        self.control.stopped.store(true, Ordering::Relaxed);
    }
}

/// One playing voice: a cursor over a clip's cached PCM that the mixer pulls
/// as interleaved stereo, with no allocation and no lock.
struct VoiceSource {
    pcm: Pcm,
    frame: usize,
    looping: bool,
    control: Arc<VoiceControl>,
    paused: Arc<AtomicBool>,
    /// The packed mix `target` was last derived from.
    seen: u64,
    /// The gains in use: `[ll, lr, rl, rr]`.
    gains: [f32; 4],
    target: [f32; 4],
    step: [f32; 4],
    /// Frames left until `gains` reaches `target`.
    ramp_left: u16,
    ramp_frames: u16,
    pending_right: Option<Sample>,
    done: bool,
}

fn gains_of(word: u64) -> [f32; 4] {
    let gains = unpack(word).gains();
    [gains.ll, gains.lr, gains.rl, gains.rr]
}

impl VoiceSource {
    fn new(pcm: Pcm, looping: bool, control: Arc<VoiceControl>, paused: Arc<AtomicBool>) -> Self {
        let seen = control.mix.load(Ordering::Relaxed);
        let gains = gains_of(seen);
        let ramp_frames =
            u64::from(pcm.sample_rate.get()) * u64::from(GAIN_RAMP_MICROS) / 1_000_000;
        Self {
            pcm,
            frame: 0,
            looping,
            control,
            paused,
            seen,
            gains,
            target: gains,
            step: [0.0; 4],
            ramp_left: 0,
            ramp_frames: u16::try_from(ramp_frames).unwrap_or(u16::MAX).max(1),
            pending_right: None,
            done: false,
        }
    }

    fn finish(&mut self) -> Option<(Sample, Sample)> {
        self.done = true;
        self.control.finished.store(true, Ordering::Relaxed);
        None
    }

    fn next_frame(&mut self) -> Option<(Sample, Sample)> {
        if self.done {
            return None;
        }
        // A stopped or paused voice fades to silence, then ends or holds its
        // place in the clip.
        let stopped = self.control.stopped.load(Ordering::Relaxed);
        let held = stopped || self.paused.load(Ordering::Relaxed);
        let word = if held {
            SILENT_WORD
        } else {
            self.control.mix.load(Ordering::Relaxed)
        };
        if word != self.seen {
            self.seen = word;
            self.target = gains_of(word);
            let frames = f32::from(self.ramp_frames);
            for ((step, target), gain) in self.step.iter_mut().zip(self.target).zip(self.gains) {
                *step = (target - gain) / frames;
            }
            self.ramp_left = self.ramp_frames;
        }
        if held && self.ramp_left == 0 {
            if stopped {
                return self.finish();
            }
            return Some((0.0, 0.0));
        }

        if self.frame == self.pcm.frames() {
            if !self.looping {
                return self.finish();
            }
            self.frame = 0;
        }
        let (x0, x1) = self.pcm.pair(self.frame);
        self.frame += 1;

        if self.ramp_left > 0 {
            self.ramp_left -= 1;
            if self.ramp_left == 0 {
                self.gains = self.target;
            } else {
                for (gain, step) in self.gains.iter_mut().zip(self.step) {
                    *gain += step;
                }
            }
        }
        let [ll, lr, rl, rr] = self.gains;
        Some((ll * x0 + lr * x1, rl * x0 + rr * x1))
    }
}

impl Iterator for VoiceSource {
    type Item = Sample;

    fn next(&mut self) -> Option<Sample> {
        if let Some(right) = self.pending_right.take() {
            return Some(right);
        }
        let (left, right) = self.next_frame()?;
        self.pending_right = Some(right);
        Some(left)
    }
}

impl Source for VoiceSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> ChannelCount {
        const STEREO: ChannelCount = NonZero::new(2).unwrap();
        STEREO
    }

    fn sample_rate(&self) -> SampleRate {
        self.pcm.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

impl Drop for VoiceSource {
    fn drop(&mut self) {
        // The mixer may drop a voice it never finished pulling, with its
        // output device.
        self.control.finished.store(true, Ordering::Relaxed);
    }
}

struct CachedClip {
    revision: u64,
    /// `None` when the clip's bytes could not be decoded.
    pcm: Option<Pcm>,
}

/// The native output: `rodio`'s mixer on the default device, and the decoded
/// clips its voices read.
pub(crate) struct NativeBackend {
    mixer: Mixer,
    clips: HashMap<String, CachedClip>,
    /// Read by every voice, so a pause takes effect without the engine
    /// visiting them.
    paused: Arc<AtomicBool>,
    /// The output stream the mixer feeds. `None` when a test pulls the mixer
    /// itself.
    _device: Option<MixerDeviceSink>,
    /// Stands in for a browser's locked output in the engine's tests.
    #[cfg(test)]
    locked: Arc<AtomicBool>,
}

impl NativeBackend {
    pub(crate) fn open() -> Result<Self, String> {
        let mut device = DeviceSinkBuilder::open_default_sink().map_err(|err| err.to_string())?;
        device.log_on_drop(false);
        Ok(Self::on(device.mixer().clone(), Some(device)))
    }

    fn on(mixer: Mixer, device: Option<MixerDeviceSink>) -> Self {
        Self {
            mixer,
            clips: HashMap::new(),
            paused: Arc::new(AtomicBool::new(false)),
            _device: device,
            #[cfg(test)]
            locked: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Decodes `bytes` once; every later play of `(id, revision)` reads the
    /// result.
    pub(crate) fn load_clip(&mut self, id: &str, revision: u64, bytes: Vec<u8>) {
        let pcm = Pcm::decode(bytes);
        self.clips
            .insert(id.to_owned(), CachedClip { revision, pcm });
    }

    pub(crate) fn remove_clip(&mut self, id: &str) {
        self.clips.remove(id);
    }

    pub(crate) fn start(
        &self,
        clip: &str,
        revision: u64,
        looping: bool,
        mix: VoiceMix,
        _transient: bool,
    ) -> VoiceStart<NativeVoice> {
        let Some(pcm) = self
            .clips
            .get(clip)
            .filter(|cached| cached.revision == revision)
            .and_then(|cached| cached.pcm.as_ref())
        else {
            return VoiceStart::Unavailable;
        };
        let control = Arc::new(VoiceControl {
            mix: AtomicU64::new(pack(mix)),
            stopped: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        });
        self.mixer.add(VoiceSource::new(
            pcm.clone(),
            looping,
            Arc::clone(&control),
            Arc::clone(&self.paused),
        ));
        VoiceStart::Started(NativeVoice { control })
    }

    pub(crate) fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    /// Whether the output refuses to run until the user interacts with the
    /// page. A native device never does.
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    pub(crate) fn is_locked(&self) -> bool {
        #[cfg(test)]
        {
            self.locked.load(Ordering::Relaxed)
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Asks a locked output to run. A native device needs no asking.
    #[allow(clippy::unused_self)]
    pub(crate) fn wake(&self) {}
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod testing {
    //! A native backend whose mixer a test pulls, in place of a device.

    use super::{Arc, AtomicBool, ChannelCount, NativeBackend, NonZero, Ordering};
    use rodio::mixer::MixerSource;

    /// The stereo output of an offline [`NativeBackend`].
    pub(crate) struct OfflineOutput {
        mixer: MixerSource,
        locked: Arc<AtomicBool>,
    }

    impl NativeBackend {
        /// A backend mixing at `sample_rate` into `OfflineOutput`, so a clip
        /// of that rate reaches it sample for sample.
        pub(crate) fn offline(sample_rate: u32) -> (Self, OfflineOutput) {
            const STEREO: ChannelCount = NonZero::new(2).unwrap();
            let rate = NonZero::new(sample_rate).expect("a sample rate above zero");
            let (mixer, source) = rodio::mixer::mixer(STEREO, rate);
            let backend = Self::on(mixer, None);
            let output = OfflineOutput {
                mixer: source,
                locked: Arc::clone(&backend.locked),
            };
            (backend, output)
        }

        /// How many owners the decoded samples of `id` have: the cache, and
        /// one for each voice playing them.
        pub(crate) fn sample_owners(&self, id: &str) -> Option<usize> {
            let pcm = self.clips.get(id)?.pcm.as_ref()?;
            Some(Arc::strong_count(&pcm.samples))
        }

        /// Caches `samples` as the decoded clip `(id, revision)`, for a
        /// layout the test's WAV writer does not produce.
        pub(crate) fn insert_pcm(
            &mut self,
            id: &str,
            revision: u64,
            samples: &[f32],
            channels: u16,
            sample_rate: u32,
        ) {
            let pcm = super::Pcm {
                samples: Arc::from(samples),
                channels: NonZero::new(channels).expect("a channel"),
                sample_rate: NonZero::new(sample_rate).expect("a sample rate above zero"),
            };
            self.clips.insert(
                id.to_owned(),
                super::CachedClip {
                    revision,
                    pcm: Some(pcm),
                },
            );
        }

        /// The decoded interleaved samples, channel count and sample rate of
        /// `id`.
        pub(crate) fn decoded(&self, id: &str) -> Option<(Vec<f32>, u16, u32)> {
            let pcm = self.clips.get(id)?.pcm.as_ref()?;
            Some((
                pcm.samples.to_vec(),
                pcm.channels.get(),
                pcm.sample_rate.get(),
            ))
        }
    }

    impl OfflineOutput {
        /// Pulls the next `frames` stereo frames the device would play.
        pub(crate) fn pull(&mut self, frames: usize) -> Vec<(f32, f32)> {
            (0..frames)
                .map(|_| {
                    let left = self.mixer.next().unwrap_or(0.0);
                    let right = self.mixer.next().unwrap_or(0.0);
                    (left, right)
                })
                .collect()
        }

        /// Makes the backend report its output as locked, as a browser's is
        /// before the user interacts with the page.
        pub(crate) fn set_locked(&self, locked: bool) {
            self.locked.store(locked, Ordering::Relaxed);
        }
    }
}
