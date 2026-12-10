//! Room reverb: the [`Reverb`] a game sets, and the stereo network both live
//! backends hear it through.
//!
//! The network is Jezar at Dreampoint's public-domain Freeverb, a
//! Schroeder-Moorer reverberator: the send bus, summed to mono, runs through
//! a pre-delay, then eight parallel low-pass-damped feedback combs and four
//! series all-passes per channel, the right channel's delays 23 samples
//! (at 44.1 kHz) longer than the left's so that a centred source decorrelates
//! into a wide tail. Delay lengths scale from Freeverb's 44.1 kHz tuning to
//! the output rate, and each comb's feedback is set so that it falls 60 dB in
//! [`Reverb::decay`] seconds. The native backend runs it live; the browser
//! renders its impulse response once per room into a `ConvolverNode`.

use crate::spatial::sanitize_unit;

/// Room acoustics for [`crate::AudioEngine::set_reverb`]: how much of the
/// send bus is heard, and how the room it is heard in sounds.
///
/// Every voice sends `reverb` of its own output (see
/// [`crate::EmitterState::reverb`]) to one shared stereo room reverb, whose
/// tail is heard at `wet` on top of the dry mix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reverb {
    /// Level of the reverb tail, in `0.0..=1.0` (`0.0` when not finite).
    /// `0.0` turns the reverb off.
    pub wet: f32,
    /// Reverberation time (RT60): seconds for the tail to fall 60 dB, in
    /// `0.1..=10.0` (`0.1` when not finite).
    pub decay: f32,
    /// High-frequency absorption, in `0.0..=1.0` (`0.5` when not finite):
    /// `0.0` rings bright like stone or metal, `1.0` is heavily damped.
    pub damping: f32,
    /// Seconds before the diffuse tail begins, in `0.0..=0.25` (`0.0` when
    /// not finite).
    pub predelay: f32,
}

impl Reverb {
    /// No reverb: every voice is heard dry.
    pub const OFF: Self = Self {
        wet: 0.0,
        decay: 0.5,
        damping: 0.5,
        predelay: 0.0,
    };

    /// A small furnished room: short, dull and close.
    pub const SMALL_ROOM: Self = Self {
        wet: 0.25,
        decay: 0.45,
        damping: 0.65,
        predelay: 0.008,
    };

    /// A large hall.
    pub const HALL: Self = Self {
        wet: 0.40,
        decay: 1.6,
        damping: 0.40,
        predelay: 0.025,
    };

    /// A cavern: long, bright and distant.
    pub const CAVERN: Self = Self {
        wet: 0.55,
        decay: 3.4,
        damping: 0.25,
        predelay: 0.060,
    };

    /// Each field clamped to its range, with its fallback when not finite.
    pub(crate) fn sanitized(self) -> Self {
        let clamp = |value: f32, min: f32, max: f32, fallback: f32| {
            if value.is_finite() {
                value.clamp(min, max)
            } else {
                fallback
            }
        };
        Self {
            wet: sanitize_unit(self.wet),
            decay: clamp(self.decay, MIN_DECAY, MAX_DECAY, MIN_DECAY),
            damping: clamp(self.damping, 0.0, 1.0, 0.5),
            predelay: clamp(self.predelay, 0.0, MAX_PREDELAY, 0.0),
        }
    }
}

impl Default for Reverb {
    fn default() -> Self {
        Self::OFF
    }
}

/// Shortest and longest [`Reverb::decay`], in seconds.
const MIN_DECAY: f32 = 0.1;
const MAX_DECAY: f32 = 10.0;
/// Longest [`Reverb::predelay`], in seconds.
const MAX_PREDELAY: f32 = 0.25;

#[cfg(all(feature = "playback", not(target_arch = "wasm32")))]
pub(crate) use network::StereoReverb;
#[cfg(all(feature = "playback", any(target_arch = "wasm32", test)))]
pub(crate) use network::impulse_response;
#[cfg(all(test, feature = "playback", not(target_arch = "wasm32")))]
pub(crate) use network::{COMB_LENGTHS, scaled_length};

#[cfg(feature = "playback")]
mod network {
    use super::{MAX_PREDELAY, Reverb};
    use crate::voice::GAIN_RAMP_MICROS;

    /// The sample rate Freeverb's delay lengths are tuned for.
    const REFERENCE_RATE: f64 = 44_100.0;
    /// Freeverb's comb delays at [`REFERENCE_RATE`], in samples.
    pub(crate) const COMB_LENGTHS: [u16; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
    /// Freeverb's all-pass delays at [`REFERENCE_RATE`], in samples.
    const ALLPASS_LENGTHS: [u16; 4] = [556, 441, 341, 225];
    /// How much longer the right channel's delays are, at [`REFERENCE_RATE`].
    const STEREO_SPREAD: u16 = 23;
    /// Freeverb's `fixedgain`: the mono input's level into the combs, so
    /// eight resonant combs in parallel stay near unity energy.
    const INPUT_GAIN: f32 = 0.015;
    /// Freeverb's `scalewet`: the tail's level at full `wet`.
    const WET_SCALE: f32 = 3.0;
    /// Freeverb's `scaledamp`: the comb damper's coefficient at full damping.
    const DAMPING_SCALE: f32 = 0.4;
    /// Freeverb's all-pass feedback.
    const ALLPASS_FEEDBACK: f32 = 0.5;
    /// Highest comb feedback, so that the longest decay at the highest rate
    /// stays unconditionally stable.
    const MAX_FEEDBACK: f32 = 0.995;
    /// Below this energy per frame, summed over every comb's output, the
    /// pre-delayed input and the tail, the network is silent to 100 dB.
    const QUIET_ENERGY: f32 = 1e-10;
    /// Comb damper state below this is flushed to zero, so a dying tail
    /// never computes with subnormal floats.
    const FLUSH: f32 = 1e-20;

    /// `reference` samples at [`REFERENCE_RATE`], in samples at `sample_rate`.
    pub(crate) fn scaled_length(reference: u16, sample_rate: u32) -> usize {
        let scaled = (f64::from(reference) * f64::from(sample_rate) / REFERENCE_RATE).round();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // Finite, not negative, and far below `usize::MAX`.
        let samples = scaled as usize;
        samples.max(1)
    }

    #[allow(clippy::cast_precision_loss)] // Delay lengths are far below 2^24.
    fn as_f32(samples: usize) -> f32 {
        samples as f32
    }

    /// The feedback of a comb `length` samples long that falls 60 dB in
    /// `decay` seconds: `10^(-3 * delay / decay)`.
    fn comb_feedback(length: usize, sample_rate: f32, decay: f32) -> f32 {
        10.0_f32
            .powf(-3.0 * as_f32(length) / sample_rate / decay)
            .min(MAX_FEEDBACK)
    }

    /// A feedback comb with a one-pole low-pass in its loop (Freeverb's
    /// `comb`).
    struct Comb {
        buffer: Box<[f32]>,
        index: usize,
        /// The damper's state.
        store: f32,
        feedback: f32,
        feedback_target: f32,
        feedback_step: f32,
    }

    impl Comb {
        fn new(length: usize, feedback: f32) -> Self {
            Self {
                buffer: vec![0.0; length].into_boxed_slice(),
                index: 0,
                store: 0.0,
                feedback,
                feedback_target: feedback,
                feedback_step: 0.0,
            }
        }

        fn process(&mut self, input: f32, damp: f32) -> f32 {
            let output = self.buffer[self.index];
            self.store = output * (1.0 - damp) + self.store * damp;
            if self.store.abs() < FLUSH {
                self.store = 0.0;
            }
            self.buffer[self.index] = input + self.store * self.feedback;
            self.index += 1;
            if self.index == self.buffer.len() {
                self.index = 0;
            }
            output
        }

        fn clear(&mut self) {
            self.buffer.fill(0.0);
            self.store = 0.0;
        }
    }

    /// A Schroeder all-pass diffuser (Freeverb's `allpass`).
    struct Allpass {
        buffer: Box<[f32]>,
        index: usize,
    }

    impl Allpass {
        fn new(length: usize) -> Self {
            Self {
                buffer: vec![0.0; length].into_boxed_slice(),
                index: 0,
            }
        }

        fn process(&mut self, input: f32) -> f32 {
            let delayed = self.buffer[self.index];
            self.buffer[self.index] = input + delayed * ALLPASS_FEEDBACK;
            self.index += 1;
            if self.index == self.buffer.len() {
                self.index = 0;
            }
            delayed - input
        }

        fn clear(&mut self) {
            self.buffer.fill(0.0);
        }
    }

    /// The stereo room reverb. Every buffer is allocated by [`Self::new`]:
    /// processing and [`Self::set`] allocate nothing.
    ///
    /// A new `wet`, decay and damping are reached linearly over the 5 ms gain
    /// ramp, and a new pre-delay crossfades from the old delay tap to the new
    /// over it, so a room change never steps the signal. While `wet` is zero,
    /// or the send bus has been silent until the tail died away, the network
    /// clears itself and does no work.
    pub(crate) struct StereoReverb {
        sample_rate: f32,
        ramp_frames: u32,
        /// The room last set. A browser only renders impulse responses, and
        /// never changes a network's room.
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        room: Reverb,
        /// The mono input's pre-delay ring: long enough for the longest
        /// pre-delay.
        predelay: Box<[f32]>,
        write: usize,
        /// The pre-delay in samples, and the one it crossfades from.
        tap: usize,
        old_tap: usize,
        tap_fade_left: u32,
        combs: [[Comb; 8]; 2],
        allpasses: [[Allpass; 4]; 2],
        damp: f32,
        damp_target: f32,
        damp_step: f32,
        wet: f32,
        wet_target: f32,
        wet_step: f32,
        /// Frames left until `wet`, `damp` and every comb's feedback reach
        /// their targets.
        ramp_left: u32,
        /// Whether the network holds a tail.
        active: bool,
        /// Frames for which the input and the network have been silent.
        quiet_frames: usize,
        /// Silent frames after which every delay line has been flushed: the
        /// longest pre-delay, comb and all-pass chain together.
        quiet_limit: usize,
    }

    impl StereoReverb {
        /// A silent network at `sample_rate`, already at `room` (sanitized).
        pub(crate) fn new(sample_rate: u32, room: Reverb) -> Self {
            let rate = sample_rate.max(1);
            let ramp_frames =
                u32::try_from(u64::from(rate) * u64::from(GAIN_RAMP_MICROS) / 1_000_000)
                    .unwrap_or(u32::MAX)
                    .max(1);
            let sample_rate_f32 = {
                #[allow(clippy::cast_precision_loss)] // Audio rates are exact in f32.
                let value = rate as f32;
                value
            };
            let predelay_len = Self::tap_at(MAX_PREDELAY, sample_rate_f32) + 1;
            let spread = |channel: usize| if channel == 0 { 0 } else { STEREO_SPREAD };
            let combs = core::array::from_fn(|channel| {
                core::array::from_fn(|i| {
                    let length = scaled_length(COMB_LENGTHS[i] + spread(channel), rate);
                    Comb::new(length, comb_feedback(length, sample_rate_f32, room.decay))
                })
            });
            let allpasses = core::array::from_fn(|channel| {
                core::array::from_fn(|i| {
                    Allpass::new(scaled_length(ALLPASS_LENGTHS[i] + spread(channel), rate))
                })
            });
            let longest_comb = scaled_length(COMB_LENGTHS[7] + STEREO_SPREAD, rate);
            let allpass_chain: usize = ALLPASS_LENGTHS
                .iter()
                .map(|&length| scaled_length(length + STEREO_SPREAD, rate))
                .sum();
            let tap = Self::tap_at(room.predelay, sample_rate_f32);
            let damp = room.damping * DAMPING_SCALE;
            Self {
                sample_rate: sample_rate_f32,
                ramp_frames,
                room,
                predelay: vec![0.0; predelay_len].into_boxed_slice(),
                write: 0,
                tap,
                old_tap: tap,
                tap_fade_left: 0,
                combs,
                allpasses,
                damp,
                damp_target: damp,
                damp_step: 0.0,
                wet: room.wet,
                wet_target: room.wet,
                wet_step: 0.0,
                ramp_left: 0,
                active: false,
                quiet_frames: 0,
                quiet_limit: predelay_len + longest_comb + allpass_chain,
            }
        }

        /// `seconds` of pre-delay in whole samples.
        fn tap_at(seconds: f32, sample_rate: f32) -> usize {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            // Finite and in `0.0..=0.25 * sample_rate`.
            let samples = (seconds * sample_rate).round() as usize;
            samples
        }

        /// Moves the network towards `room` (sanitized). Unchanged rooms
        /// cost nothing.
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        pub(crate) fn set(&mut self, room: Reverb) {
            if room == self.room {
                return;
            }
            self.room = room;
            let tap = Self::tap_at(room.predelay, self.sample_rate).min(self.predelay.len() - 1);
            if tap != self.tap {
                self.old_tap = self.tap;
                self.tap = tap;
                self.tap_fade_left = self.ramp_frames;
            }
            self.wet_target = room.wet;
            self.damp_target = room.damping * DAMPING_SCALE;
            let sample_rate = self.sample_rate;
            for comb in self.combs.iter_mut().flatten() {
                comb.feedback_target = comb_feedback(comb.buffer.len(), sample_rate, room.decay);
            }
            if !self.active {
                // Nothing is ringing: the new room takes over at once.
                self.snap();
                return;
            }
            let frames = {
                #[allow(clippy::cast_precision_loss)] // A few thousand frames.
                let frames = self.ramp_frames as f32;
                frames
            };
            self.wet_step = (self.wet_target - self.wet) / frames;
            self.damp_step = (self.damp_target - self.damp) / frames;
            for comb in self.combs.iter_mut().flatten() {
                comb.feedback_step = (comb.feedback_target - comb.feedback) / frames;
            }
            self.ramp_left = self.ramp_frames;
        }

        /// Puts every ramped value at its target.
        fn snap(&mut self) {
            self.ramp_left = 0;
            self.wet = self.wet_target;
            self.damp = self.damp_target;
            for comb in self.combs.iter_mut().flatten() {
                comb.feedback = comb.feedback_target;
            }
            if !self.active {
                self.old_tap = self.tap;
                self.tap_fade_left = 0;
            }
        }

        fn clear(&mut self) {
            self.predelay.fill(0.0);
            for comb in self.combs.iter_mut().flatten() {
                comb.clear();
            }
            for allpass in self.allpasses.iter_mut().flatten() {
                allpass.clear();
            }
            self.active = false;
            self.quiet_frames = 0;
            self.old_tap = self.tap;
            self.tap_fade_left = 0;
        }

        /// The input `delay` samples ago, with `input` written first.
        fn delayed(&mut self, input: f32) -> f32 {
            let len = self.predelay.len();
            self.predelay[self.write] = input;
            let at = |tap: usize| (self.write + len - tap) % len;
            let mut output = self.predelay[at(self.tap)];
            if self.tap_fade_left > 0 {
                #[allow(clippy::cast_precision_loss)] // A few thousand frames.
                let old_share = self.tap_fade_left as f32 / self.ramp_frames as f32;
                let old = self.predelay[at(self.old_tap)];
                output = output * (1.0 - old_share) + old * old_share;
                self.tap_fade_left -= 1;
            }
            self.write = if self.write + 1 == len {
                0
            } else {
                self.write + 1
            };
            output
        }

        /// The tail of one frame of the stereo send bus.
        pub(crate) fn process(&mut self, left: f32, right: f32) -> (f32, f32) {
            if self.ramp_left > 0 {
                self.ramp_left -= 1;
                if self.ramp_left == 0 {
                    self.snap();
                } else {
                    self.wet += self.wet_step;
                    self.damp += self.damp_step;
                    for comb in self.combs.iter_mut().flatten() {
                        comb.feedback += comb.feedback_step;
                    }
                }
            }
            if self.wet == 0.0 && self.wet_target == 0.0 {
                if self.active {
                    self.clear();
                }
                return (0.0, 0.0);
            }
            if !self.active {
                if left == 0.0 && right == 0.0 {
                    return (0.0, 0.0);
                }
                self.active = true;
                self.quiet_frames = 0;
            }

            let input = (left + right) * INPUT_GAIN;
            let delayed = self.delayed(input);
            let mut energy = delayed * delayed;
            let mut tail = [0.0_f32; 2];
            let damp = self.damp;
            for ((combs, allpasses), out) in self
                .combs
                .iter_mut()
                .zip(self.allpasses.iter_mut())
                .zip(tail.iter_mut())
            {
                let mut sum = 0.0;
                for comb in combs {
                    let output = comb.process(delayed, damp);
                    energy += output * output;
                    sum += output;
                }
                for allpass in allpasses {
                    sum = allpass.process(sum);
                }
                energy += sum * sum;
                *out = sum;
            }
            if input == 0.0 && energy < QUIET_ENERGY {
                self.quiet_frames += 1;
                if self.quiet_frames >= self.quiet_limit {
                    self.clear();
                }
            } else {
                self.quiet_frames = 0;
            }
            let gain = self.wet * WET_SCALE;
            (tail[0] * gain, tail[1] * gain)
        }
    }

    /// The stereo response at `sample_rate` of `room` at full `wet` to a
    /// unit impulse on both channels, for `predelay + 1.1 * decay` seconds
    /// (at most 6). Convolving the send bus's mono down-mix `(l + r) / 2`
    /// with it gives what [`StereoReverb`] does at `wet = 1.0`.
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn impulse_response(sample_rate: u32, room: Reverb) -> [Vec<f32>; 2] {
        let room = Reverb { wet: 1.0, ..room };
        let mut reverb = StereoReverb::new(sample_rate, room);
        let seconds = (room.predelay + room.decay * 1.1).min(6.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // At most six seconds of frames.
        let frames = (seconds * reverb.sample_rate).ceil() as usize;
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        for n in 0..frames {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (l, r) = reverb.process(x, x);
            left.push(l);
            right.push(r);
        }
        [left, right]
    }
}
