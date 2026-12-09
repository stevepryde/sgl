//! Native live playback: clips decoded once to PCM, and the voices `rodio`'s
//! mixer pulls from them on the audio thread.

#![cfg(all(feature = "playback", not(target_arch = "wasm32")))]

use crate::engine::{Bus, ClipId};
use crate::spatial::LOWPASS_MAX_HZ;
use crate::voice::{GAIN_RAMP_MICROS, VoiceMix, VoiceParams, VoiceStart};
use core::f64::consts::{FRAC_1_SQRT_2, TAU};
use core::num::NonZero;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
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

    /// [`Self::frames`], to step a fractional cursor over.
    #[allow(clippy::cast_precision_loss)] // Exact below 2^53 frames.
    fn frames_f64(&self) -> f64 {
        self.frames() as f64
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

/// The pause bit of the whole engine in [`NativeBackend::paused`]; bus `i`
/// has bit `i`.
const ENGINE_PAUSED: u8 = 1 << 4;

fn pause_bit(bus: Bus) -> u8 {
    1 << bus.index()
}

/// What the engine and one voice on the audio thread share.
struct VoiceControl {
    /// The packed [`VoiceMix`] the voice ramps towards.
    mix: AtomicU64,
    /// The [`pause_bit`] of the voice's bus.
    bus: AtomicU8,
    /// The playback rate, as `f32` bits.
    rate: AtomicU32,
    /// The low-pass cutoff in Hz the voice ramps towards, as `f32` bits.
    cutoff: AtomicU32,
    /// Set by the engine to fade the voice out and end it.
    stopped: AtomicBool,
    /// Set by the voice once it will produce no more samples.
    finished: AtomicBool,
}

impl VoiceControl {
    fn new(params: VoiceParams) -> Self {
        Self {
            mix: AtomicU64::new(pack(params.mix)),
            bus: AtomicU8::new(pause_bit(params.bus)),
            rate: AtomicU32::new(params.rate.to_bits()),
            cutoff: AtomicU32::new(params.cutoff_hz.to_bits()),
            stopped: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        }
    }
}

/// The engine's handle to a playing voice. Dropping it fades the voice out
/// and ends it.
pub(crate) struct NativeVoice {
    control: Arc<VoiceControl>,
}

impl NativeVoice {
    pub(crate) fn set(&self, params: VoiceParams) {
        let control = &self.control;
        control.mix.store(pack(params.mix), Ordering::Relaxed);
        control.bus.store(pause_bit(params.bus), Ordering::Relaxed);
        control.rate.store(params.rate.to_bits(), Ordering::Relaxed);
        control
            .cutoff
            .store(params.cutoff_hz.to_bits(), Ordering::Relaxed);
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

/// Highest cutoff the low-pass filter runs at, as a share of the sample
/// rate: just below Nyquist, where the bilinear transform's coefficients
/// stay stable.
const MAX_CUTOFF_SHARE: f64 = 0.49;

/// How close an open filter's output must come to its input, on both
/// channels at once, for the voice to stop filtering without a click.
const BYPASS_TOLERANCE: f64 = 1e-4;

/// Normalized coefficients of a biquad.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    /// A second-order Butterworth low-pass (`Q = 1/sqrt(2)`) at `cutoff_hz`,
    /// from the RBJ Audio EQ Cookbook.
    fn lowpass(cutoff_hz: f32, sample_rate: f64) -> Self {
        let cutoff = f64::from(cutoff_hz).min(MAX_CUTOFF_SHARE * sample_rate);
        let (sin, cos) = (TAU * cutoff / sample_rate).sin_cos();
        let alpha = sin / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b1 = (1.0 - cos) / a0;
        Self {
            b0: b1 * 0.5,
            b1,
            b2: b1 * 0.5,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
        }
    }
}

/// A voice's stereo low-pass filter, which moves to a new cutoff
/// geometrically over the gain ramp and steps aside while fully open.
struct Lowpass {
    sample_rate: f64,
    /// The cutoff bits `target` was last read from.
    seen: u32,
    cutoff: f32,
    target: f32,
    /// What `cutoff` is multiplied by each frame of a ramp.
    step: f32,
    ramp_left: u16,
    biquad: Biquad,
    /// Each channel's last two inputs and outputs: `[x1, x2, y1, y2]`.
    history: [[f64; 4]; 2],
    /// Whether the input passes through untouched.
    bypassed: bool,
}

impl Lowpass {
    fn new(cutoff_bits: u32, sample_rate: SampleRate) -> Self {
        let sample_rate = f64::from(sample_rate.get());
        let cutoff = f32::from_bits(cutoff_bits);
        Self {
            sample_rate,
            seen: cutoff_bits,
            cutoff,
            target: cutoff,
            step: 1.0,
            ramp_left: 0,
            biquad: Biquad::lowpass(cutoff, sample_rate),
            history: [[0.0; 4]; 2],
            bypassed: cutoff >= LOWPASS_MAX_HZ,
        }
    }

    fn process(&mut self, input: (f32, f32), cutoff_bits: u32, ramp_frames: u16) -> (f32, f32) {
        if cutoff_bits != self.seen {
            self.seen = cutoff_bits;
            self.target = f32::from_bits(cutoff_bits);
            self.step = (self.target / self.cutoff).powf(1.0 / f32::from(ramp_frames));
            self.ramp_left = ramp_frames;
        }
        if self.ramp_left > 0 {
            self.ramp_left -= 1;
            self.cutoff = if self.ramp_left == 0 {
                self.target
            } else {
                self.cutoff * self.step
            };
            self.biquad = Biquad::lowpass(self.cutoff, self.sample_rate);
            if self.bypassed {
                // As if the filter had always run on a signal holding at
                // this frame: its first output is its input.
                let (left, right) = input;
                self.history = [[f64::from(left); 4], [f64::from(right); 4]];
                self.bypassed = false;
            }
        }
        if self.bypassed {
            return input;
        }
        let left = self.filter(0, input.0);
        let right = self.filter(1, input.1);
        if self.ramp_left == 0
            && self.cutoff >= LOWPASS_MAX_HZ
            && (left - f64::from(input.0)).abs() < BYPASS_TOLERANCE
            && (right - f64::from(input.1)).abs() < BYPASS_TOLERANCE
        {
            self.bypassed = true;
        }
        (narrow(left), narrow(right))
    }

    fn filter(&mut self, channel: usize, input: f32) -> f64 {
        let Biquad { b0, b1, b2, a1, a2 } = self.biquad;
        let [x1, x2, y1, y2] = self.history[channel];
        let x = f64::from(input);
        let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        self.history[channel] = [x, x1, y, y1];
        y
    }
}

#[allow(clippy::cast_possible_truncation)] // A sample's precision.
fn narrow(sample: f64) -> f32 {
    sample as f32
}

/// The frame a cursor at `position` is in.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn frame_at(position: f64) -> usize {
    // Never negative, and below the clip's frame count.
    position as usize
}

/// One playing voice: a fractional cursor over a clip's cached PCM that the
/// mixer pulls as interleaved stereo, with no allocation and no lock.
struct VoiceSource {
    pcm: Pcm,
    frames: usize,
    /// `frames`, to compare the cursor with.
    length: f64,
    /// Where in the clip the next frame is read, in frames: between two, it
    /// is interpolated linearly.
    position: f64,
    looping: bool,
    control: Arc<VoiceControl>,
    /// The engine's and buses' pause bits.
    paused: Arc<AtomicU8>,
    /// The packed mix `target` was last derived from.
    seen: u64,
    /// The gains in use: `[ll, lr, rl, rr]`.
    gains: [f32; 4],
    target: [f32; 4],
    step: [f32; 4],
    /// Frames left until `gains` reaches `target`.
    ramp_left: u16,
    ramp_frames: u16,
    lowpass: Lowpass,
    pending_right: Option<Sample>,
    done: bool,
}

fn gains_of(word: u64) -> [f32; 4] {
    let gains = unpack(word).gains();
    [gains.ll, gains.lr, gains.rl, gains.rr]
}

impl VoiceSource {
    fn new(
        pcm: Pcm,
        looping: bool,
        start_phase: f32,
        control: Arc<VoiceControl>,
        paused: Arc<AtomicU8>,
    ) -> Self {
        let seen = control.mix.load(Ordering::Relaxed);
        let gains = gains_of(seen);
        let ramp_frames =
            u64::from(pcm.sample_rate.get()) * u64::from(GAIN_RAMP_MICROS) / 1_000_000;
        let frames = pcm.frames();
        let length = pcm.frames_f64();
        let position = (f64::from(start_phase) * length)
            .floor()
            .clamp(0.0, length - 1.0);
        let lowpass = Lowpass::new(control.cutoff.load(Ordering::Relaxed), pcm.sample_rate);
        Self {
            pcm,
            frames,
            length,
            position,
            looping,
            control,
            paused,
            seen,
            gains,
            target: gains,
            step: [0.0; 4],
            ramp_left: 0,
            ramp_frames: u16::try_from(ramp_frames).unwrap_or(u16::MAX).max(1),
            lowpass,
            pending_right: None,
            done: false,
        }
    }

    fn finish(&mut self) -> Option<(Sample, Sample)> {
        self.done = true;
        self.control.finished.store(true, Ordering::Relaxed);
        None
    }

    /// The clip's pair at the cursor, interpolated between the frames
    /// either side of it.
    fn read(&self) -> (Sample, Sample) {
        let index = frame_at(self.position);
        let next = if index + 1 < self.frames {
            index + 1
        } else if self.looping {
            0
        } else {
            index
        };
        let (a0, a1) = self.pcm.pair(index);
        if next == index {
            return (a0, a1);
        }
        let (b0, b1) = self.pcm.pair(next);
        let fraction = narrow(self.position.fract());
        (a0 + (b0 - a0) * fraction, a1 + (b1 - a1) * fraction)
    }

    fn next_frame(&mut self) -> Option<(Sample, Sample)> {
        if self.done {
            return None;
        }
        // A stopped or paused voice fades to silence, then ends or holds its
        // place in the clip.
        let stopped = self.control.stopped.load(Ordering::Relaxed);
        let pause_bits = ENGINE_PAUSED | self.control.bus.load(Ordering::Relaxed);
        let held = stopped || self.paused.load(Ordering::Relaxed) & pause_bits != 0;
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

        if self.position >= self.length {
            if !self.looping {
                return self.finish();
            }
            self.position %= self.length;
        }
        let pair = self.read();
        let rate = f32::from_bits(self.control.rate.load(Ordering::Relaxed));
        self.position += f64::from(rate);
        let cutoff = self.control.cutoff.load(Ordering::Relaxed);
        let (x0, x1) = self.lowpass.process(pair, cutoff, self.ramp_frames);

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
    clips: HashMap<ClipId, CachedClip>,
    /// [`ENGINE_PAUSED`] and each paused bus's [`pause_bit`]. Read by every
    /// voice, so a pause takes effect without the engine visiting them.
    paused: Arc<AtomicU8>,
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
            paused: Arc::new(AtomicU8::new(0)),
            _device: device,
            #[cfg(test)]
            locked: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Decodes `bytes` once; every later play of `(id, revision)` reads the
    /// result.
    pub(crate) fn load_clip(&mut self, id: ClipId, revision: u64, bytes: Vec<u8>) {
        let pcm = Pcm::decode(bytes);
        self.clips.insert(id, CachedClip { revision, pcm });
    }

    pub(crate) fn remove_clip(&mut self, id: ClipId) {
        self.clips.remove(&id);
    }

    /// Starts a voice of `(clip, revision)` at `start_phase` (in `0.0..1.0`)
    /// of the clip.
    pub(crate) fn start(
        &self,
        clip: ClipId,
        revision: u64,
        looping: bool,
        start_phase: f32,
        params: VoiceParams,
        _transient: bool,
    ) -> VoiceStart<NativeVoice> {
        let Some(pcm) = self
            .clips
            .get(&clip)
            .filter(|cached| cached.revision == revision)
            .and_then(|cached| cached.pcm.as_ref())
        else {
            return VoiceStart::Unavailable;
        };
        let control = Arc::new(VoiceControl::new(params));
        self.mixer.add(VoiceSource::new(
            pcm.clone(),
            looping,
            start_phase,
            Arc::clone(&control),
            Arc::clone(&self.paused),
        ));
        VoiceStart::Started(NativeVoice { control })
    }

    pub(crate) fn set_paused(&self, paused: bool) {
        self.set_pause_bit(ENGINE_PAUSED, paused);
    }

    pub(crate) fn set_bus_paused(&self, bus: Bus, paused: bool) {
        self.set_pause_bit(pause_bit(bus), paused);
    }

    fn set_pause_bit(&self, bit: u8, paused: bool) {
        if paused {
            self.paused.fetch_or(bit, Ordering::Relaxed);
        } else {
            self.paused.fetch_and(!bit, Ordering::Relaxed);
        }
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

    use super::{Arc, AtomicBool, ChannelCount, ClipId, NativeBackend, NonZero, Ordering};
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
        pub(crate) fn sample_owners(&self, id: ClipId) -> Option<usize> {
            let pcm = self.clips.get(&id)?.pcm.as_ref()?;
            Some(Arc::strong_count(&pcm.samples))
        }

        /// Caches `samples` as the decoded clip `(id, revision)`, for a
        /// layout the test's WAV writer does not produce.
        pub(crate) fn insert_pcm(
            &mut self,
            id: ClipId,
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
                id,
                super::CachedClip {
                    revision,
                    pcm: Some(pcm),
                },
            );
        }

        /// The decoded interleaved samples, channel count and sample rate of
        /// `id`.
        pub(crate) fn decoded(&self, id: ClipId) -> Option<(Vec<f32>, u16, u32)> {
            let pcm = self.clips.get(&id)?.pcm.as_ref()?;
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
