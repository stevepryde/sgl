//! Deterministic 3D distance attenuation, constant-power stereo panning and
//! the listener-space direction binaural playback places a source by.

use core::f32::consts::FRAC_PI_4;
use glam::Vec3;

/// Distance below which a 3D source is treated as colocated with the listener
/// and centered (`pan = 0.0`).
const COLOCATED_EPSILON: f32 = 1e-4;

/// A 3D audio listener pose in right-handed world space (Y-up by default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Listener3d {
    /// Listener position in world space.
    pub position: Vec3,
    /// Listener forward direction (need not be normalized).
    pub forward: Vec3,
    /// Listener up direction (need not be normalized).
    pub up: Vec3,
}

impl Default for Listener3d {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        }
    }
}

impl Listener3d {
    /// Unit vector pointing to the listener's right (`forward.cross(up)`),
    /// falling back to [`Vec3::X`] if `forward` and `up` are degenerate.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.forward
            .cross(self.up)
            .try_normalize()
            .unwrap_or(Vec3::X)
    }

    /// The world-space unit vector `direction` in the listener's own axes:
    /// `+X` to its right, `+Y` up and `-Z` ahead.
    fn listener_space(&self, direction: Vec3) -> Vec3 {
        let right = self.right();
        let ahead = self
            .forward
            .try_normalize()
            .filter(|ahead| ahead.dot(right).abs() < 1e-3)
            .unwrap_or_else(|| self.up.cross(right).try_normalize().unwrap_or(Vec3::NEG_Z));
        let up = right.cross(ahead);
        Vec3::new(
            direction.dot(right),
            direction.dot(up),
            -direction.dot(ahead),
        )
    }
}

/// How positional sources are placed around the listener.
///
/// Sources without a place in the world play the same in either mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Spatialization {
    /// Constant-power stereo panning by left and right alone, for speakers
    /// and headphones alike: ahead, behind, above and below all sound
    /// centred.
    #[default]
    Stereo,
    /// Binaural rendering for headphones: each ear hears the source through
    /// a head-related transfer function (HRTF) of its direction, with the
    /// delay between the ears, so ahead, behind, above and below sound
    /// apart. Over speakers it colours the sound; offer it as a headphone
    /// option.
    Binaural,
}

/// Computed stereo mix for an audio source.
///
/// Constant-power panning preserves total stereo energy:
/// `left_gain * left_gain + right_gain * right_gain == gain * gain` for all
/// pan values in `-1.0..=1.0`, with center pan (`pan == 0.0`) producing
/// `left_gain == right_gain == gain * FRAC_1_SQRT_2`.
///
/// [`crate::AudioEngine`] plays a source that has a place in the world as one
/// point: its clip's channels are averaged to mono, which `left_gain` and
/// `right_gain` then scale. A non-positional source keeps its clip's stereo
/// image, `left_gain` scaling the left channel and `right_gain` the right.
///
/// With [`Spatialization::Binaural`] a positional source is centred
/// (`pan == 0.0`), and each ear then hears it through the head filter of
/// its `direction`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpatialMix {
    /// Overall linear gain after volume and distance attenuation.
    pub gain: f32,
    /// Stereo pan in `-1.0..=1.0` (`-1.0` hard left, `0.0` center, `+1.0` hard right).
    pub pan: f32,
    /// Left-channel linear gain.
    pub left_gain: f32,
    /// Right-channel linear gain.
    pub right_gain: f32,
    /// Unit direction from the listener to the source in the listener's own
    /// axes (`+X` right, `+Y` up, `-Z` ahead), or [`Vec3::ZERO`] for a source
    /// without a place in the world, at the listener, or silent.
    pub direction: Vec3,
}

impl SpatialMix {
    /// Silence (`gain = 0`, `pan = 0`, `left_gain = 0`, `right_gain = 0`,
    /// `direction = ZERO`).
    pub const SILENT: Self = Self {
        gain: 0.0,
        pan: 0.0,
        left_gain: 0.0,
        right_gain: 0.0,
        direction: Vec3::ZERO,
    };

    /// Unity per-channel centered mix for non-positional 2D audio (`left == right == gain`).
    #[must_use]
    pub fn centered(gain: f32) -> Self {
        let gain = if gain.is_finite() { gain.max(0.0) } else { 0.0 };
        if gain == 0.0 {
            return Self::SILENT;
        }
        Self {
            gain,
            pan: 0.0,
            left_gain: gain,
            right_gain: gain,
            direction: Vec3::ZERO,
        }
    }

    /// Computes a constant-power stereo mix from linear `gain` and `pan`
    /// (`-1..=1`) of a source in `direction`.
    ///
    /// Maps `theta = (pan + 1.0) * FRAC_PI_4`, yielding
    /// `left_gain = gain * theta.cos()` and `right_gain = gain * theta.sin()`,
    /// so `left_gain^2 + right_gain^2 == gain^2` across the full pan range.
    #[must_use]
    fn from_gain_pan(gain: f32, pan: f32, direction: Vec3) -> Self {
        let gain = if gain.is_finite() { gain.max(0.0) } else { 0.0 };
        if gain == 0.0 {
            return Self::SILENT;
        }
        let pan = if pan.is_finite() {
            pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let theta = (pan + 1.0) * FRAC_PI_4;
        let left_gain = gain * theta.cos().max(0.0);
        let right_gain = gain * theta.sin().max(0.0);
        Self {
            gain,
            pan,
            left_gain,
            right_gain,
            direction,
        }
    }
}

/// Whether `range` gives a source a place in the world, so that it is
/// attenuated by distance and panned. Any other range plays it as centered
/// 2D audio, or not at all when the range is not a number.
pub(crate) fn has_place(range: f32) -> bool {
    range.is_finite() && range > 0.0
}

/// Computes deterministic 3D distance attenuation, constant-power stereo
/// panning and listener-space direction for a source relative to `listener`.
///
/// - **Attenuation**: smooth quadratic rolloff `t = clamp(1 - d / range, 0, 1)`,
///   `atten = t * t`, yielding `1.0` at `d == 0` and exact `0.0` for `d >= range`.
/// - **Non-attenuated 2D**: when `range <= 0.0` or `range` is infinite,
///   attenuation is bypassed (`gain = volume.max(0.0)`) and the mix is
///   centered (`pan = 0.0`), as [`SpatialMix::centered`] gives it.
/// - **No range**: a `range` that is not a number is silent.
/// - **Direction**: the unit vector to the source in the listener's axes
///   (`+X` right, `+Y` up, `-Z` ahead), `ZERO` when `d < 1e-4`.
/// - **Constant-power stereo panning**: `pan = clamp(dir.dot(listener.right()), -1, 1)`
///   (`0.0` when `d < 1e-4`, and with [`Spatialization::Binaural`]), with
///   `theta = (pan + 1) * FRAC_PI_4`, `left_gain = gain * cos(theta)`,
///   `right_gain = gain * sin(theta)`, preserving unity stereo energy
///   (`left_gain^2 + right_gain^2 == gain^2`).
#[must_use]
pub fn spatialize(
    listener: &Listener3d,
    source_position: Vec3,
    range: f32,
    volume: f32,
    spatialization: Spatialization,
) -> SpatialMix {
    let volume = if volume.is_finite() {
        volume.max(0.0)
    } else {
        0.0
    };
    if volume == 0.0 {
        return SpatialMix::SILENT;
    }
    if range.is_nan() {
        return SpatialMix::SILENT;
    }
    if !has_place(range) {
        return SpatialMix::centered(volume);
    }

    let to_source = source_position - listener.position;
    let distance = to_source.length();
    if !distance.is_finite() {
        return SpatialMix::SILENT;
    }
    if distance >= range {
        return SpatialMix::SILENT;
    }

    let t = (1.0 - distance / range).clamp(0.0, 1.0);
    let atten = t * t;
    let gain = volume * atten;

    if distance < COLOCATED_EPSILON {
        return SpatialMix::from_gain_pan(gain, 0.0, Vec3::ZERO);
    }
    let unit = to_source / distance;
    let direction = listener.listener_space(unit);
    let pan = match spatialization {
        Spatialization::Stereo => unit.dot(listener.right()).clamp(-1.0, 1.0),
        Spatialization::Binaural => 0.0,
    };
    SpatialMix::from_gain_pan(gain, pan, direction)
}

/// Fully open low-pass cutoff: an emitter neither occluded nor absorbed by
/// air plays unfiltered.
pub const LOWPASS_MAX_HZ: f32 = 20_000.0;

/// Low-pass cutoff of a fully muffled emitter (`occlusion == 1.0`).
pub const LOWPASS_MIN_HZ: f32 = 400.0;

/// Share of the muffling that air absorption adds at the edge of an
/// emitter's range (`air_absorption == 1.0`, `distance == range`).
const AIR_ABSORPTION_MUFFLE: f32 = 0.35;

/// Slowest playback rate an emitter or one-shot plays at: four octaves down.
pub const MIN_PITCH: f32 = 1.0 / 16.0;

/// Fastest playback rate an emitter or one-shot plays at: four octaves up.
pub const MAX_PITCH: f32 = 16.0;

/// Lowest and highest pitch [`doppler_pitch`] gives: two octaves either way.
const DOPPLER_MIN: f32 = 0.25;
const DOPPLER_MAX: f32 = 4.0;

/// A value in `0.0..=1.0`; anything not finite is `0.0`.
pub(crate) fn sanitize_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The playback rate a `pitch` plays at: within [`MIN_PITCH`]`..=`[`MAX_PITCH`]
/// when finite and positive, and `0.0` (no playback) otherwise.
pub(crate) fn sanitize_pitch(pitch: f32) -> f32 {
    if pitch.is_finite() && pitch > 0.0 {
        pitch.clamp(MIN_PITCH, MAX_PITCH)
    } else {
        0.0
    }
}

/// A clip phase in `0.0..1.0`: `phase` wrapped when finite, and `0.0`
/// otherwise.
#[cfg(feature = "playback")]
pub(crate) fn sanitize_phase(phase: f32) -> f32 {
    if phase.is_finite() {
        // `rem_euclid` can round up to exactly `1.0` for tiny negatives.
        let wrapped = phase.rem_euclid(1.0);
        if wrapped < 1.0 { wrapped } else { 0.0 }
    } else {
        0.0
    }
}

/// The low-pass cutoff in Hz of a source muffled by `occlusion` and by
/// `air_absorption` over `distance` of its `range`.
///
/// Both amounts are clamped to `0.0..=1.0` (`0.0` when not finite). Air
/// absorption grows with the share of the range covered,
/// `distance / range` clamped to `0.0..=1.0` (`0.0` for a source without a
/// place in the world, see [`spatialize`]). Together they give
/// `muffle = clamp(occlusion + 0.35 * air_absorption * distance / range, 0, 1)`,
/// and the cutoff falls geometrically with it, from [`LOWPASS_MAX_HZ`] at
/// `muffle == 0.0` to [`LOWPASS_MIN_HZ`] at `muffle == 1.0`:
/// `LOWPASS_MAX_HZ * (LOWPASS_MIN_HZ / LOWPASS_MAX_HZ).powf(muffle)`.
#[must_use]
pub fn lowpass_cutoff_hz(occlusion: f32, air_absorption: f32, distance: f32, range: f32) -> f32 {
    let occlusion = sanitize_unit(occlusion);
    let air = sanitize_unit(air_absorption);
    let distance_ratio = if has_place(range) && distance.is_finite() {
        (distance.max(0.0) / range).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let muffle = (occlusion + AIR_ABSORPTION_MUFFLE * air * distance_ratio).clamp(0.0, 1.0);
    if muffle == 0.0 {
        return LOWPASS_MAX_HZ;
    }
    if muffle >= 1.0 {
        return LOWPASS_MIN_HZ;
    }
    LOWPASS_MAX_HZ * (LOWPASS_MIN_HZ / LOWPASS_MAX_HZ).powf(muffle)
}

/// The classical Doppler pitch of a source heard by a moving listener, for
/// an emitter's or one-shot's `pitch`.
///
/// Along the line from the listener to the source, with `v_l` the listener's
/// speed towards the source and `v_s` the source's speed away from the
/// listener, the pitch is `(speed_of_sound + v_l) / (speed_of_sound + v_s)`,
/// clamped to `0.25..=4.0` (a source closing at the speed of sound or faster
/// gives `4.0`). Velocities are in world units per second, as is
/// `speed_of_sound` (343 m/s in air at 20 °C). Returns `1.0` when the source
/// and listener coincide, an input is not finite, or `speed_of_sound` is not
/// positive.
#[must_use]
pub fn doppler_pitch(
    listener: &Listener3d,
    listener_velocity: Vec3,
    source_position: Vec3,
    source_velocity: Vec3,
    speed_of_sound: f32,
) -> f32 {
    let finite = listener.position.is_finite()
        && listener_velocity.is_finite()
        && source_position.is_finite()
        && source_velocity.is_finite()
        && speed_of_sound.is_finite();
    if !finite || speed_of_sound <= 0.0 {
        return 1.0;
    }
    let to_source = source_position - listener.position;
    let distance = to_source.length();
    if !distance.is_finite() || distance < COLOCATED_EPSILON {
        return 1.0;
    }
    let direction = to_source / distance;
    let toward_source = listener_velocity.dot(direction);
    let away_from_listener = source_velocity.dot(direction);
    let numerator = speed_of_sound + toward_source;
    let denominator = speed_of_sound + away_from_listener;
    if denominator <= 0.0 {
        return DOPPLER_MAX;
    }
    let pitch = numerator / denominator;
    if pitch.is_finite() {
        pitch.clamp(DOPPLER_MIN, DOPPLER_MAX)
    } else {
        1.0
    }
}
