//! Native binaural rendering: each ear hears a positional voice through the
//! head-related impulse response of its direction, delayed by the time sound
//! takes around the head.
//!
//! The responses are Gardner and Martin's KEMAR measurements (MIT Media Lab,
//! 1994; `LICENSE-mit-kemar.txt`), diffuse-field equalized, made minimum
//! phase and cut to 64 samples at 44.1 kHz by `scripts/kemar-hrtf.ts`, which
//! writes `hrtf_kemar.bin`. Minimum phase drops each response's onset, so the
//! interaural delay comes from Woodworth's spherical-head formula instead;
//! the two together are heard as the measured responses are (Kulkarni,
//! Isabelle and Colburn 1999). Each ear's energy averages 1 over the measured
//! sphere, so a source fed in at the centred pan law's `gain / sqrt(2)`
//! carries, on average over directions, the stereo mix's energy.

#![cfg(all(feature = "playback", not(target_arch = "wasm32")))]

use core::f64::consts::PI;
use glam::Vec3;
use std::sync::Arc;

/// The KEMAR responses, as `scripts/kemar-hrtf.ts` writes them.
const DATA: &[u8] = include_bytes!("hrtf_kemar.bin");

/// The rate the responses were measured at.
const DATA_RATE: f64 = 44_100.0;

/// Samples in each stored response.
const DATA_TAPS: usize = 64;

/// Each measured elevation in degrees, from the lowest, and the measurements
/// around its full circle, evenly spaced from azimuth 0 (ahead) clockwise.
/// Only those from 0 to 180 degrees are stored: the set is symmetric, so
/// azimuth `360 - a` is azimuth `a` with the ears swapped.
const ROWS: [(f32, usize); 14] = [
    (-40.0, 56),
    (-30.0, 60),
    (-20.0, 72),
    (-10.0, 72),
    (0.0, 72),
    (10.0, 72),
    (20.0, 72),
    (30.0, 60),
    (40.0, 56),
    (50.0, 45),
    (60.0, 36),
    (70.0, 24),
    (80.0, 12),
    (90.0, 1),
];

/// The spherical head's radius in metres: KEMAR's interaural delay at 90
/// degrees (about 0.66 ms) by Woodworth's formula.
const HEAD_RADIUS_M: f64 = 0.0875;

/// The speed of sound in air at 20 °C, in metres per second.
const SPEED_OF_SOUND_M_S: f64 = 343.0;

/// Input samples either side of an output sample that resampling reads, at
/// the input's own Nyquist frequency: the magnitude response holds to within
/// a few percent below 0.8 of the lower of the two Nyquist frequencies.
const RESAMPLE_HALF_WIDTH: f64 = 16.0;

/// Positions stored for a row of `count` measurements: those from 0 to 180
/// degrees.
const fn stored_in(count: usize) -> usize {
    count / 2 + 1
}

/// The KEMAR responses at the output rate, for every voice to share.
pub(crate) struct HrtfSet {
    /// Samples in each response at the output rate.
    taps: usize,
    /// For each stored position, row by row, the left then the right ear's
    /// response.
    responses: Box<[f32]>,
    /// The index of each row's first stored position.
    row_start: [usize; ROWS.len()],
    /// Output frames per second of interaural delay.
    sample_rate: f64,
}

impl HrtfSet {
    /// Reads the responses and resamples them to `sample_rate` Hz.
    pub(crate) fn new(sample_rate: u32) -> Self {
        let sample_rate = f64::from(sample_rate);
        let mut row_start = [0; ROWS.len()];
        let mut stored = 0;
        for (start, &(_, count)) in row_start.iter_mut().zip(&ROWS) {
            *start = stored;
            stored += stored_in(count);
        }
        let samples: Vec<f32> = DATA
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect();
        assert_eq!(
            samples.len(),
            stored * 2 * DATA_TAPS,
            "hrtf_kemar.bin layout"
        );
        let resampling = Resampling::new(DATA_RATE / sample_rate);
        let responses = samples
            .chunks_exact(DATA_TAPS)
            .flat_map(|response| resampling.resample(response))
            .collect();
        Self {
            taps: resampling.taps,
            responses,
            row_start,
            sample_rate,
        }
    }

    pub(crate) fn taps(&self) -> usize {
        self.taps
    }

    /// The longest interaural delay in output frames.
    fn max_delay(&self) -> f64 {
        woodworth_delay_secs(1.0) * self.sample_rate
    }

    /// Writes the left and right ear responses of a source at `azimuth`
    /// degrees (clockwise from ahead, in `0.0..360.0`) and `elevation`
    /// degrees, interpolated between the four measurements around it, and
    /// returns each ear's delay in output frames.
    ///
    /// Elevations below the lowest measured, -40 degrees, take its responses.
    pub(crate) fn response(
        &self,
        azimuth: f32,
        elevation: f32,
        left: &mut [f32],
        right: &mut [f32],
    ) -> [f32; 2] {
        left.fill(0.0);
        right.fill(0.0);
        let elevation = elevation.clamp(ROWS[0].0, ROWS[ROWS.len() - 1].0);
        let lower = ROWS
            .iter()
            .rposition(|&(row, _)| row <= elevation)
            .unwrap_or(0);
        let upper = (lower + 1).min(ROWS.len() - 1);
        let span = ROWS[upper].0 - ROWS[lower].0;
        let up = if span > 0.0 {
            (elevation - ROWS[lower].0) / span
        } else {
            0.0
        };
        for (row, row_weight) in [(lower, 1.0 - up), (upper, up)] {
            if row_weight <= 0.0 {
                continue;
            }
            let count = ROWS[row].1;
            #[allow(clippy::cast_precision_loss)] // At most 72.
            let step = 360.0 / count as f32;
            let at = azimuth.rem_euclid(360.0) / step;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            // In `0..count` (the rounding of `at` to `count` wraps to 0).
            let first = (at.floor() as usize) % count;
            let along = at - at.floor();
            for (index, weight) in [(first, 1.0 - along), ((first + 1) % count, along)] {
                let weight = weight * row_weight;
                if weight <= 0.0 {
                    continue;
                }
                // Past 180 degrees: the mirror position, ears swapped.
                let (position, swapped) = if 2 * index <= count {
                    (index, false)
                } else {
                    (count - index, true)
                };
                let base = (self.row_start[row] + position) * 2 * self.taps;
                let (stored_left, stored_right) =
                    self.responses[base..base + 2 * self.taps].split_at(self.taps);
                let (to_left, to_right) = if swapped {
                    (stored_right, stored_left)
                } else {
                    (stored_left, stored_right)
                };
                for (out, sample) in left.iter_mut().zip(to_left) {
                    *out += weight * sample;
                }
                for (out, sample) in right.iter_mut().zip(to_right) {
                    *out += weight * sample;
                }
            }
        }
        // The share of the source's direction along the ears' axis.
        let (azimuth, elevation) = (
            f64::from(azimuth).to_radians(),
            f64::from(elevation).to_radians(),
        );
        let lateral = azimuth.sin() * elevation.cos();
        let delay = narrow(woodworth_delay_secs(lateral.abs()) * self.sample_rate);
        // The ear facing away hears it later.
        if lateral > 0.0 {
            [delay, 0.0]
        } else {
            [0.0, delay]
        }
    }
}

/// The interaural time difference in seconds of a source whose direction
/// has `lateral` (in `0..=1`) along the ears' axis: Woodworth's
/// `(a / c) * (theta + sin(theta))`, with `theta = asin(lateral)`.
fn woodworth_delay_secs(lateral: f64) -> f64 {
    let theta = lateral.clamp(0.0, 1.0).asin();
    HEAD_RADIUS_M / SPEED_OF_SOUND_M_S * (theta + theta.sin())
}

#[allow(clippy::cast_possible_truncation)] // A sample's precision.
fn narrow(value: f64) -> f32 {
    value as f32
}

/// How stored responses become responses at the output rate, keeping their
/// magnitude response: Blackman-windowed sinc interpolation, low-passed at
/// the output's Nyquist frequency when it is the lower, and scaled by
/// `ratio` for the change in samples per second.
struct Resampling {
    /// Samples in a resampled response.
    taps: usize,
    /// How much each stored sample adds to each resampled one: `taps` rows
    /// of [`DATA_TAPS`], the same for every response.
    weights: Box<[f64]>,
}

impl Resampling {
    fn new(ratio: f64) -> Self {
        let cutoff = ratio.recip().min(1.0);
        let half_width = RESAMPLE_HALF_WIDTH / cutoff;
        // A resampled response starts this many input samples before a
        // stored one, so it keeps the ringing ahead of a sharp onset: a
        // latency common to both ears. At the data's own rate every output
        // sample is a stored one.
        #[allow(clippy::float_cmp)] // Exact: 44.1 kHz over itself.
        let lead = if ratio == 1.0 { 0.0 } else { half_width };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )] // Small and positive.
        let taps = ((DATA_TAPS as f64 + lead) / ratio).ceil() as usize;
        let weights = (0..taps)
            .flat_map(|n| {
                #[allow(clippy::cast_precision_loss)] // Fewer than 2^52 taps.
                let at = n as f64 * ratio - lead;
                (0..DATA_TAPS).map(move |m| {
                    #[allow(clippy::cast_precision_loss)]
                    let x = at - m as f64;
                    if x.abs() >= half_width {
                        return 0.0;
                    }
                    let window = 0.42
                        + 0.5 * (PI * x / half_width).cos()
                        + 0.08 * (2.0 * PI * x / half_width).cos();
                    ratio * cutoff * sinc(cutoff * x) * window
                })
            })
            .collect();
        Self { taps, weights }
    }

    fn resample<'a>(&'a self, response: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        self.weights.chunks_exact(DATA_TAPS).map(move |row| {
            let sum: f64 = row
                .iter()
                .zip(response)
                .map(|(weight, &sample)| weight * f64::from(sample))
                .sum();
            narrow(sum)
        })
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// A listener-space direction's azimuth (degrees clockwise from ahead, in
/// `0.0..360.0`) and elevation (degrees up), packed in one word so the audio
/// thread never reads one update's azimuth with another's elevation.
pub(crate) fn pack_direction(direction: Vec3) -> u64 {
    let (azimuth, elevation) = if direction.length_squared() > 0.0 {
        let direction = direction.normalize();
        (
            direction
                .x
                .atan2(-direction.z)
                .to_degrees()
                .rem_euclid(360.0),
            direction.y.clamp(-1.0, 1.0).asin().to_degrees(),
        )
    } else {
        (0.0, 0.0)
    };
    (u64::from(azimuth.to_bits()) << 32) | u64::from(elevation.to_bits())
}

fn unpack_direction(word: u64) -> (f32, f32) {
    let [a0, a1, a2, a3, e0, e1, e2, e3] = word.to_be_bytes();
    (
        f32::from_bits(u32::from_be_bytes([a0, a1, a2, a3])),
        f32::from_bits(u32::from_be_bytes([e0, e1, e2, e3])),
    )
}

/// One ear of a [`BinauralFilter`].
struct Ear {
    /// The response in use, and the one it ramps towards.
    response: Box<[f32]>,
    target: Box<[f32]>,
    step: Box<[f32]>,
    /// The delay in output frames in use, and its target and step.
    delay: f32,
    delay_target: f32,
    delay_step: f32,
    /// The delayed input, written twice (at `cursor` and `cursor + taps`)
    /// so the latest `taps` samples are one contiguous slice.
    history: Box<[f32]>,
    cursor: usize,
}

impl Ear {
    fn new(taps: usize) -> Self {
        Self {
            response: vec![0.0; taps].into_boxed_slice(),
            target: vec![0.0; taps].into_boxed_slice(),
            step: vec![0.0; taps].into_boxed_slice(),
            delay: 0.0,
            delay_target: 0.0,
            delay_step: 0.0,
            history: vec![0.0; 2 * taps].into_boxed_slice(),
            cursor: 0,
        }
    }

    /// Filters the next delayed input sample.
    fn filter(&mut self, delayed: f32) -> f32 {
        let taps = self.response.len();
        self.cursor = if self.cursor == 0 {
            taps - 1
        } else {
            self.cursor - 1
        };
        self.history[self.cursor] = delayed;
        self.history[self.cursor + taps] = delayed;
        // `recent[k]` is the input `k` frames ago.
        let recent = &self.history[self.cursor..self.cursor + taps];
        recent
            .iter()
            .zip(self.response.iter())
            .map(|(sample, tap)| sample * tap)
            .sum()
    }
}

/// A voice's two head filters: its mono signal through a fractional delay
/// line into each ear's response, which move to a new direction's over a
/// ramp. Allocated with the voice; the audio thread only reads and writes it.
pub(crate) struct BinauralFilter {
    set: Arc<HrtfSet>,
    /// The mono input, a power of two long.
    input: Box<[f32]>,
    written: usize,
    ears: [Ear; 2],
    /// The packed direction the targets were last computed for.
    seen: u64,
    ramp_left: u16,
}

impl BinauralFilter {
    pub(crate) fn new(set: Arc<HrtfSet>) -> Self {
        let taps = set.taps();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Small and positive.
        let delay_room = set.max_delay().ceil() as usize + 2;
        Self {
            input: vec![0.0; delay_room.next_power_of_two()].into_boxed_slice(),
            written: 0,
            ears: [Ear::new(taps), Ear::new(taps)],
            seen: u64::MAX,
            ramp_left: 0,
            set,
        }
    }

    /// Clears the filter's history and sets it straight to `direction`'s
    /// responses, for a voice entering binaural playback.
    pub(crate) fn reset(&mut self, direction: u64) {
        self.input.fill(0.0);
        self.retarget(direction, 1);
        for ear in &mut self.ears {
            ear.history.fill(0.0);
            ear.response.copy_from_slice(&ear.target);
            ear.delay = ear.delay_target;
        }
        self.ramp_left = 0;
    }

    fn retarget(&mut self, direction: u64, ramp_frames: u16) {
        self.seen = direction;
        let (azimuth, elevation) = unpack_direction(direction);
        let [left, right] = &mut self.ears;
        let delays = self
            .set
            .response(azimuth, elevation, &mut left.target, &mut right.target);
        let frames = f32::from(ramp_frames);
        for (ear, delay) in self.ears.iter_mut().zip(delays) {
            for ((step, target), current) in
                ear.step.iter_mut().zip(&*ear.target).zip(&*ear.response)
            {
                *step = (target - current) / frames;
            }
            ear.delay_target = delay;
            ear.delay_step = (delay - ear.delay) / frames;
        }
        self.ramp_left = ramp_frames;
    }

    /// The left and right ear outputs for the next `input` sample of a
    /// source in the packed `direction`, which a changed direction reaches
    /// over `ramp_frames`.
    pub(crate) fn process(&mut self, input: f32, direction: u64, ramp_frames: u16) -> (f32, f32) {
        if direction != self.seen {
            self.retarget(direction, ramp_frames);
        }
        if self.ramp_left > 0 {
            self.ramp_left -= 1;
            let done = self.ramp_left == 0;
            for ear in &mut self.ears {
                if done {
                    ear.response.copy_from_slice(&ear.target);
                    ear.delay = ear.delay_target;
                } else {
                    for (tap, step) in ear.response.iter_mut().zip(&*ear.step) {
                        *tap += step;
                    }
                    ear.delay += ear.delay_step;
                }
            }
        }
        let mask = self.input.len() - 1;
        self.written = (self.written + 1) & mask;
        self.input[self.written] = input;
        let mut out = [0.0; 2];
        for (out, ear) in out.iter_mut().zip(&mut self.ears) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            // Never negative, and below the input's length.
            let whole = ear.delay as usize;
            let fraction = ear.delay - ear.delay.floor();
            let newer = self.input[self.written.wrapping_sub(whole) & mask];
            let older = self.input[self.written.wrapping_sub(whole + 1) & mask];
            *out = ear.filter(newer + (older - newer) * fraction);
        }
        (out[0], out[1])
    }
}

#[cfg(test)]
mod tests;
