//! Native live playback: clips decoded once to PCM, the voices that play
//! them at the output's rate (through head filters when binaural), and the
//! one master source `rodio`'s mixer pulls on the audio thread, which sums
//! the voices, runs their reverb sends through the room reverb and limits
//! the result to full scale.

#![cfg(all(feature = "playback", not(target_arch = "wasm32")))]

use crate::PcmChannels;
use crate::engine::{Bus, ClipId};
use crate::hrtf::{BinauralFilter, HrtfSet, pack_direction};
use crate::reverb::{Reverb, StereoReverb};
use crate::spatial::LOWPASS_MAX_HZ;
use crate::voice::{Cue, GAIN_RAMP_MICROS, VoiceMix, VoiceParams, VoiceStart};
use core::f64::consts::{FRAC_1_SQRT_2, TAU};
use core::num::NonZero;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use core::time::Duration;
use rodio::source::UniformSourceIterator;
use rodio::{
    ChannelCount, Decoder, DeviceSinkBuilder, MixerDeviceSink, Sample, SampleRate, Source,
};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};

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
/// which leaves the left gain's sign bit to carry `positional` and the
/// right's `binaural`.
fn pack(mix: VoiceMix) -> u64 {
    let flag = |set: bool| if set { SIGN } else { 0 };
    let left = (mix.left.to_bits() & !SIGN) | flag(mix.positional);
    let right = (mix.right.to_bits() & !SIGN) | flag(mix.binaural);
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
        binaural: right & SIGN != 0,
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
    /// The source's direction, packed by [`pack_direction`], whose head
    /// filters a binaural voice ramps towards.
    direction: AtomicU64,
    /// The [`pause_bit`] of the voice's bus.
    bus: AtomicU8,
    /// The playback rate, as `f32` bits.
    rate: AtomicU32,
    /// The low-pass cutoff in Hz the voice ramps towards, as `f32` bits.
    cutoff: AtomicU32,
    /// The reverb send in `0.0..=1.0` the voice ramps towards, as `f32` bits.
    reverb: AtomicU32,
    /// Set by the engine to fade the voice out and end it.
    stopped: AtomicBool,
    /// Set by the voice once it will produce no more samples.
    finished: AtomicBool,
}

impl VoiceControl {
    fn new(params: VoiceParams) -> Self {
        Self {
            mix: AtomicU64::new(pack(params.mix)),
            direction: AtomicU64::new(pack_direction(params.direction)),
            bus: AtomicU8::new(pause_bit(params.bus)),
            rate: AtomicU32::new(params.rate.to_bits()),
            cutoff: AtomicU32::new(params.cutoff_hz.to_bits()),
            reverb: AtomicU32::new(params.reverb.to_bits()),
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
        control
            .direction
            .store(pack_direction(params.direction), Ordering::Relaxed);
        control.bus.store(pause_bit(params.bus), Ordering::Relaxed);
        control.rate.store(params.rate.to_bits(), Ordering::Relaxed);
        control
            .cutoff
            .store(params.cutoff_hz.to_bits(), Ordering::Relaxed);
        control
            .reverb
            .store(params.reverb.to_bits(), Ordering::Relaxed);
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

/// One frame of a voice: its output, and the share of it sent to the room
/// reverb.
#[derive(Clone, Copy)]
struct VoiceFrame {
    left: Sample,
    right: Sample,
    send: f32,
}

/// One playing voice: a fractional cursor over a clip's cached PCM that the
/// [`MasterSource`] pulls a stereo frame at a time at the output rate, with no
/// allocation and no lock.
struct VoiceSource {
    pcm: Pcm,
    first: usize,
    frames: usize,
    /// `frames`, to compare the cursor with.
    length: f64,
    /// Where in the clip the next frame is read, in frames: between two, it
    /// is interpolated linearly.
    position: f64,
    /// Clip frames per output frame at a rate of `1.0`: the clip's sample
    /// rate over the output's.
    step: f64,
    looping: bool,
    control: Arc<VoiceControl>,
    /// The engine's and buses' pause bits.
    paused: Arc<AtomicU8>,
    /// The packed mix `target` was last derived from.
    seen: u64,
    /// The gains in use: `[ll, lr, rl, rr]`.
    gains: [f32; 4],
    target: [f32; 4],
    steps: [f32; 4],
    /// Frames left until `gains` reaches `target`.
    ramp_left: u16,
    ramp_frames: u16,
    /// The reverb send bits `send_target` was last read from.
    send_seen: u32,
    send: f32,
    send_target: f32,
    send_step: f32,
    send_ramp_left: u16,
    lowpass: Lowpass,
    binaural: BinauralFilter,
    /// The share of the output taken from the head filters, which moves
    /// linearly over the gain ramp to `1.0` while the mix is binaural and to
    /// `0.0` while it is not.
    blend: f32,
    blend_target: f32,
    blend_step: f32,
    blend_ramp_left: u16,
    done: bool,
}

fn gains_of(word: u64) -> [f32; 4] {
    let gains = unpack(word).gains();
    [gains.ll, gains.lr, gains.rl, gains.rr]
}

impl VoiceSource {
    fn new(
        pcm: Pcm,
        cue: Cue,
        region: core::ops::Range<usize>,
        control: Arc<VoiceControl>,
        paused: Arc<AtomicU8>,
        output_rate: SampleRate,
        hrtf: Arc<HrtfSet>,
    ) -> Self {
        let seen = control.mix.load(Ordering::Relaxed);
        let gains = gains_of(seen);
        let mut binaural = BinauralFilter::new(hrtf);
        let blend = if unpack(seen).binaural {
            binaural.reset(control.direction.load(Ordering::Relaxed));
            1.0
        } else {
            0.0
        };
        let send_seen = control.reverb.load(Ordering::Relaxed);
        let send = f32::from_bits(send_seen);
        let ramp_frames = u64::from(output_rate.get()) * u64::from(GAIN_RAMP_MICROS) / 1_000_000;
        let frames = region.len();
        #[allow(clippy::cast_precision_loss)] // Exact below 2^53 frames.
        let length = frames as f64;
        let position = (f64::from(cue.phase) * length)
            .floor()
            .clamp(0.0, length - 1.0);
        let step = f64::from(pcm.sample_rate.get()) / f64::from(output_rate.get());
        let lowpass = Lowpass::new(control.cutoff.load(Ordering::Relaxed), output_rate);
        Self {
            pcm,
            first: region.start,
            frames,
            length,
            position,
            step,
            looping: cue.looping,
            control,
            paused,
            seen,
            gains,
            target: gains,
            steps: [0.0; 4],
            ramp_left: 0,
            ramp_frames: u16::try_from(ramp_frames).unwrap_or(u16::MAX).max(1),
            send_seen,
            send,
            send_target: send,
            send_step: 0.0,
            send_ramp_left: 0,
            lowpass,
            binaural,
            blend,
            blend_target: blend,
            blend_step: 0.0,
            blend_ramp_left: 0,
            done: false,
        }
    }

    fn finish(&mut self) -> Option<VoiceFrame> {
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
        let (a0, a1) = self.pcm.pair(self.first + index);
        if next == index {
            return (a0, a1);
        }
        let (b0, b1) = self.pcm.pair(self.first + next);
        let fraction = narrow(self.position.fract());
        (a0 + (b0 - a0) * fraction, a1 + (b1 - a1) * fraction)
    }

    /// Moves the reverb send towards the engine's, linearly over the gain
    /// ramp.
    fn advance_send(&mut self) {
        let bits = self.control.reverb.load(Ordering::Relaxed);
        if bits != self.send_seen {
            self.send_seen = bits;
            self.send_target = f32::from_bits(bits);
            self.send_step = (self.send_target - self.send) / f32::from(self.ramp_frames);
            self.send_ramp_left = self.ramp_frames;
        }
        if self.send_ramp_left > 0 {
            self.send_ramp_left -= 1;
            self.send = if self.send_ramp_left == 0 {
                self.send_target
            } else {
                self.send + self.send_step
            };
        }
    }

    /// Moves the head filters' share of the output towards `binaural`'s,
    /// linearly over the gain ramp. A voice entering binaural playback
    /// starts its filters afresh at the source's direction.
    fn advance_blend(&mut self, binaural: bool) {
        let target = if binaural { 1.0 } else { 0.0 };
        #[allow(clippy::float_cmp)] // Exact: the targets are 0.0 and 1.0.
        if target != self.blend_target {
            if self.blend == 0.0 {
                self.binaural
                    .reset(self.control.direction.load(Ordering::Relaxed));
            }
            self.blend_target = target;
            self.blend_step = (target - self.blend) / f32::from(self.ramp_frames);
            self.blend_ramp_left = self.ramp_frames;
        }
        if self.blend_ramp_left > 0 {
            self.blend_ramp_left -= 1;
            self.blend = if self.blend_ramp_left == 0 {
                self.blend_target
            } else {
                self.blend + self.blend_step
            };
        }
    }

    fn next_frame(&mut self) -> Option<VoiceFrame> {
        if self.done {
            return None;
        }
        // A stopped or paused voice fades to silence, then ends or holds its
        // place in the clip. It keeps its binaural blend meanwhile.
        let stopped = self.control.stopped.load(Ordering::Relaxed);
        let pause_bits = ENGINE_PAUSED | self.control.bus.load(Ordering::Relaxed);
        let held = stopped || self.paused.load(Ordering::Relaxed) & pause_bits != 0;
        let live = self.control.mix.load(Ordering::Relaxed);
        let word = if held { SILENT_WORD } else { live };
        if word != self.seen {
            self.seen = word;
            self.target = gains_of(word);
            let frames = f32::from(self.ramp_frames);
            for ((step, target), gain) in self.steps.iter_mut().zip(self.target).zip(self.gains) {
                *step = (target - gain) / frames;
            }
            self.ramp_left = self.ramp_frames;
        }
        if held && self.ramp_left == 0 {
            if stopped {
                return self.finish();
            }
            return Some(VoiceFrame {
                left: 0.0,
                right: 0.0,
                send: 0.0,
            });
        }

        if self.position >= self.length {
            if !self.looping {
                return self.finish();
            }
            self.position %= self.length;
        }
        let pair = self.read();
        let rate = f32::from_bits(self.control.rate.load(Ordering::Relaxed));
        self.position += f64::from(rate) * self.step;
        let cutoff = self.control.cutoff.load(Ordering::Relaxed);
        let (x0, x1) = self.lowpass.process(pair, cutoff, self.ramp_frames);

        if self.ramp_left > 0 {
            self.ramp_left -= 1;
            if self.ramp_left == 0 {
                self.gains = self.target;
            } else {
                for (gain, step) in self.gains.iter_mut().zip(self.steps) {
                    *gain += step;
                }
            }
        }
        self.advance_send();
        self.advance_blend(unpack(live).binaural);
        let [ll, lr, rl, rr] = self.gains;
        let (mut left, mut right) = (ll * x0 + lr * x1, rl * x0 + rr * x1);
        if self.blend > 0.0 {
            // A binaural mix is centred: each ear's filter takes the same
            // signal, at the centred pan law's gain.
            let (ear_left, ear_right) = self.binaural.process(
                (left + right) * 0.5,
                self.control.direction.load(Ordering::Relaxed),
                self.ramp_frames,
            );
            left += (ear_left - left) * self.blend;
            right += (ear_right - right) * self.blend;
        }
        Some(VoiceFrame {
            left,
            right,
            send: self.send,
        })
    }
}

impl Drop for VoiceSource {
    fn drop(&mut self) {
        // The master may drop a voice it never finished pulling, with its
        // output device.
        self.control.finished.store(true, Ordering::Relaxed);
    }
}

/// How long the master limiter takes to recover from a peak: the time
/// constant of its exponential release, in seconds.
const LIMITER_RELEASE_SECS: f64 = 0.05;

/// A recovering limiter gain this close to unity snaps to it, so that it
/// reaches `1.0` exactly (and the output is untouched again) rather than
/// stalling a rounding step below it.
const LIMITER_SNAP: f64 = 1e-6;

/// The master output's peak limiter: a stereo-linked gain with no
/// look-ahead that is exactly `1.0`, passing the mix through untouched,
/// until a frame's louder channel would exceed full scale. It then drops at
/// once to bring that frame to full scale, both channels alike so the stereo
/// image holds, and recovers exponentially over [`LIMITER_RELEASE_SECS`].
struct MasterLimiter {
    /// In `f64`, whose rounding cannot stall the release short of
    /// [`LIMITER_SNAP`] at any sample rate.
    gain: f64,
    /// What the gain's distance below unity is multiplied by each frame.
    release: f64,
}

impl MasterLimiter {
    fn new(sample_rate: SampleRate) -> Self {
        Self {
            gain: 1.0,
            release: (-1.0 / (LIMITER_RELEASE_SECS * f64::from(sample_rate.get()))).exp(),
        }
    }

    fn process(&mut self, left: Sample, right: Sample) -> (Sample, Sample) {
        if !(left.is_finite() && right.is_finite()) {
            return (0.0, 0.0);
        }
        let peak = f64::from(left.abs().max(right.abs()));
        let mut gain = if self.gain < 1.0 {
            let released = 1.0 - (1.0 - self.gain) * self.release;
            if released >= 1.0 - LIMITER_SNAP {
                1.0
            } else {
                released
            }
        } else {
            1.0
        };
        if peak * gain > 1.0 {
            gain = 1.0 / peak;
        }
        self.gain = gain;
        #[allow(clippy::float_cmp)] // Exact: unity is the untouched state.
        if gain == 1.0 {
            return (left, right);
        }
        let gain = narrow(gain);
        // The clamp only takes up the rounding of `1 / peak`.
        (
            (left * gain).clamp(-1.0, 1.0),
            (right * gain).clamp(-1.0, 1.0),
        )
    }
}

/// The [`Reverb`] the engine has set, shared with the [`MasterSource`].
struct RoomControl {
    wet: AtomicU32,
    decay: AtomicU32,
    damping: AtomicU32,
    predelay: AtomicU32,
    /// Bumped after every store, so the master reloads the room only when
    /// it has changed.
    generation: AtomicU32,
}

impl RoomControl {
    fn new(room: Reverb) -> Self {
        Self {
            wet: AtomicU32::new(room.wet.to_bits()),
            decay: AtomicU32::new(room.decay.to_bits()),
            damping: AtomicU32::new(room.damping.to_bits()),
            predelay: AtomicU32::new(room.predelay.to_bits()),
            generation: AtomicU32::new(0),
        }
    }

    fn store(&self, room: Reverb) {
        self.wet.store(room.wet.to_bits(), Ordering::Relaxed);
        self.decay.store(room.decay.to_bits(), Ordering::Relaxed);
        self.damping
            .store(room.damping.to_bits(), Ordering::Relaxed);
        self.predelay
            .store(room.predelay.to_bits(), Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Release);
    }

    fn load(&self) -> Reverb {
        let field = |atomic: &AtomicU32| f32::from_bits(atomic.load(Ordering::Relaxed));
        Reverb {
            wet: field(&self.wet),
            decay: field(&self.decay),
            damping: field(&self.damping),
            predelay: field(&self.predelay),
        }
    }
}

/// Voices the master holds room for before its list first grows: the
/// one-shot limit and as many emitters.
const VOICE_CAPACITY: usize = 128;

/// The one stereo source the output pulls: every voice summed, their
/// reverb sends through the room reverb, and the whole through the
/// [`MasterLimiter`]. New voices arrive over a channel; a voice that ends is
/// dropped here, on the audio thread, with no lock.
struct MasterSource {
    sample_rate: SampleRate,
    incoming: Receiver<VoiceSource>,
    voices: Vec<VoiceSource>,
    room: Arc<RoomControl>,
    /// The [`RoomControl::generation`] `reverb` was last set from.
    room_generation: u32,
    reverb: StereoReverb,
    limiter: MasterLimiter,
    pending_right: Option<Sample>,
}

impl MasterSource {
    fn new(
        sample_rate: SampleRate,
        incoming: Receiver<VoiceSource>,
        room: Arc<RoomControl>,
    ) -> Self {
        let room_generation = room.generation.load(Ordering::Acquire);
        let reverb = StereoReverb::new(sample_rate.get(), room.load());
        Self {
            sample_rate,
            incoming,
            voices: Vec::with_capacity(VOICE_CAPACITY),
            room,
            room_generation,
            reverb,
            limiter: MasterLimiter::new(sample_rate),
            pending_right: None,
        }
    }

    fn next_frame(&mut self) -> (Sample, Sample) {
        while let Ok(voice) = self.incoming.try_recv() {
            self.voices.push(voice);
        }
        let generation = self.room.generation.load(Ordering::Acquire);
        if generation != self.room_generation {
            self.room_generation = generation;
            self.reverb.set(self.room.load());
        }
        let (mut left, mut right) = (0.0, 0.0);
        let (mut send_left, mut send_right) = (0.0, 0.0);
        let mut index = 0;
        while index < self.voices.len() {
            if let Some(frame) = self.voices[index].next_frame() {
                left += frame.left;
                right += frame.right;
                send_left += frame.left * frame.send;
                send_right += frame.right * frame.send;
                index += 1;
            } else {
                self.voices.swap_remove(index);
            }
        }
        let (wet_left, wet_right) = self.reverb.process(send_left, send_right);
        self.limiter.process(left + wet_left, right + wet_right)
    }
}

impl Iterator for MasterSource {
    type Item = Sample;

    /// Interleaved stereo, never ending: an idle master plays silence, so
    /// the device's mixer keeps it.
    fn next(&mut self) -> Option<Sample> {
        if let Some(right) = self.pending_right.take() {
            return Some(right);
        }
        let (left, right) = self.next_frame();
        self.pending_right = Some(right);
        Some(left)
    }
}

impl Source for MasterSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> ChannelCount {
        const STEREO: ChannelCount = NonZero::new(2).unwrap();
        STEREO
    }

    fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

struct CachedClip {
    revision: u64,
    /// `None` when the clip's bytes could not be decoded.
    pcm: Option<Pcm>,
}

/// The native output: one [`MasterSource`] on the default device's mixer,
/// and the decoded clips its voices read.
pub(crate) struct NativeBackend {
    /// Where new voices go to the master.
    voices: Sender<VoiceSource>,
    /// The rate the master runs at, which every voice plays at.
    sample_rate: SampleRate,
    /// The head filters, at `sample_rate`, that binaural voices share.
    hrtf: Arc<HrtfSet>,
    room: Arc<RoomControl>,
    clips: HashMap<ClipId, CachedClip>,
    /// [`ENGINE_PAUSED`] and each paused bus's [`pause_bit`]. Read by every
    /// voice, so a pause takes effect without the engine visiting them.
    paused: Arc<AtomicU8>,
    /// The output stream the master feeds. `None` when a test pulls the
    /// master itself.
    _device: Option<MixerDeviceSink>,
    /// Stands in for a browser's locked output in the engine's tests.
    #[cfg(test)]
    locked: Arc<AtomicBool>,
}

impl NativeBackend {
    pub(crate) fn open() -> Result<Self, String> {
        let mut device = DeviceSinkBuilder::open_default_sink().map_err(|err| err.to_string())?;
        device.log_on_drop(false);
        let (backend, master) = Self::at(device.config().sample_rate());
        device.mixer().add(master);
        Ok(Self {
            _device: Some(device),
            ..backend
        })
    }

    /// A backend whose voices play at `sample_rate`, and the master that
    /// mixes them.
    fn at(sample_rate: SampleRate) -> (Self, MasterSource) {
        let (voices, incoming) = mpsc::channel();
        let room = Arc::new(RoomControl::new(Reverb::OFF));
        let master = MasterSource::new(sample_rate, incoming, Arc::clone(&room));
        let backend = Self {
            voices,
            sample_rate,
            hrtf: Arc::new(HrtfSet::new(sample_rate.get())),
            room,
            clips: HashMap::new(),
            paused: Arc::new(AtomicU8::new(0)),
            _device: None,
            #[cfg(test)]
            locked: Arc::new(AtomicBool::new(false)),
        };
        (backend, master)
    }

    /// Decodes `bytes` once; every later play of `(id, revision)` reads the
    /// result.
    pub(crate) fn load_clip(&mut self, id: ClipId, revision: u64, bytes: Vec<u8>) {
        let pcm = Pcm::decode(bytes);
        self.clips.insert(id, CachedClip { revision, pcm });
    }

    pub(crate) fn load_pcm(
        &mut self,
        id: ClipId,
        revision: u64,
        samples: Vec<Sample>,
        channels: PcmChannels,
        rate: u32,
    ) {
        let pcm = Pcm {
            samples: Arc::from(samples),
            channels: ChannelCount::new(channels.count()).expect("mono or stereo"),
            sample_rate: SampleRate::new(rate).expect("validated PCM rate"),
        };
        self.clips.insert(
            id,
            CachedClip {
                revision,
                pcm: Some(pcm),
            },
        );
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
        cue: Cue,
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
        let region = if let Some(region) = cue.region {
            let Some(frames) = region.resolve(pcm.frames(), pcm.sample_rate.get()) else {
                return VoiceStart::Unavailable;
            };
            frames
        } else {
            0..pcm.frames()
        };
        let control = Arc::new(VoiceControl::new(params));
        // Without a master (its device is gone) the voice is dropped here,
        // which marks it finished.
        let _ = self.voices.send(VoiceSource::new(
            pcm.clone(),
            cue,
            region,
            Arc::clone(&control),
            Arc::clone(&self.paused),
            self.sample_rate,
            Arc::clone(&self.hrtf),
        ));
        VoiceStart::Started(NativeVoice { control })
    }

    /// Sets the room the master's reverb moves to.
    pub(crate) fn set_reverb(&self, room: Reverb) {
        self.room.store(room);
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
pub(crate) mod tests;

#[cfg(test)]
pub(crate) mod testing {
    //! A native backend whose master a test pulls, in place of a device.

    use super::{Arc, AtomicBool, ClipId, MasterSource, NativeBackend, NonZero, Ordering};

    /// The stereo output of an offline [`NativeBackend`].
    pub(crate) struct OfflineOutput {
        master: MasterSource,
        locked: Arc<AtomicBool>,
    }

    impl NativeBackend {
        /// A backend mixing at `sample_rate` into `OfflineOutput`, so a clip
        /// of that rate reaches it sample for sample.
        pub(crate) fn offline(sample_rate: u32) -> (Self, OfflineOutput) {
            let rate = NonZero::new(sample_rate).expect("a sample rate above zero");
            let (backend, master) = Self::at(rate);
            let output = OfflineOutput {
                master,
                locked: Arc::clone(&backend.locked),
            };
            (backend, output)
        }

        /// How many rooms [`Self::set_reverb`] has stored.
        pub(crate) fn room_changes(&self) -> u32 {
            self.room.generation.load(Ordering::Acquire)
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
            (0..frames).map(|_| self.master.next_frame()).collect()
        }

        /// Makes the backend report its output as locked, as a browser's is
        /// before the user interacts with the page.
        pub(crate) fn set_locked(&self, locked: bool) {
            self.locked.store(locked, Ordering::Relaxed);
        }
    }
}
