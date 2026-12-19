//! How a computed mix is applied to a clip's channels.
//!
//! Both live backends (the native mixer and the browser's Web Audio graph)
//! take their gains from here, so a clip sounds the same on each.
//!
//! A voice reduces every frame of its clip to a pair `(x0, x1)`: a one-channel
//! clip gives its sample twice, a two-channel clip its left and right, and a
//! clip with more channels the mean of them twice. [`VoiceGains`] then gives
//! the two outputs:
//!
//! ```text
//! out_left  = ll * x0 + lr * x1
//! out_right = rl * x0 + rr * x1
//! ```

#![cfg(feature = "playback")]

use crate::engine::Bus;
use crate::spatial::SpatialMix;
use glam::Vec3;

/// Time a voice takes to reach newly set gains, so a moving source, a volume
/// change, a pause or a stop never steps the signal. The native voice ramps
/// linearly over it; the browser approaches its target exponentially and is
/// within 5% of it by then.
pub(crate) const GAIN_RAMP_MICROS: u32 = 5_000;

/// What a voice is asked to play at: a mix's two output gains, whether its
/// source has a place in the world, and whether each ear hears it through
/// the head filter of its direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VoiceMix {
    /// Left output gain, finite and not negative.
    pub left: f32,
    /// Right output gain, finite and not negative.
    pub right: f32,
    /// A positional source is one point in space: its clip is folded to mono
    /// and panned. A non-positional one keeps its clip's own stereo image.
    pub positional: bool,
    /// A binaural voice is positional, and centred: its folded clip, at the
    /// left (equal to the right) gain, is fed to each ear's head filter.
    pub binaural: bool,
}

impl VoiceMix {
    pub(crate) fn new(mix: &SpatialMix, positional: bool, binaural: bool) -> Self {
        let gain = |value: f32| {
            if value.is_finite() && value > 0.0 {
                value
            } else {
                0.0
            }
        };
        Self {
            left: gain(mix.left_gain),
            right: gain(mix.right_gain),
            positional,
            binaural: positional && binaural,
        }
    }

    pub(crate) fn gains(self) -> VoiceGains {
        if self.positional {
            let left = self.left * 0.5;
            let right = self.right * 0.5;
            VoiceGains {
                ll: left,
                lr: left,
                rl: right,
                rr: right,
            }
        } else {
            VoiceGains {
                ll: self.left,
                lr: 0.0,
                rl: 0.0,
                rr: self.right,
            }
        }
    }
}

/// The gains from a clip's pair `(x0, x1)` to the two outputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VoiceGains {
    /// `x0` to the left output.
    pub ll: f32,
    /// `x1` to the left output.
    pub lr: f32,
    /// `x0` to the right output.
    pub rl: f32,
    /// `x1` to the right output.
    pub rr: f32,
}

impl VoiceGains {
    /// The left and right gains of a signal that is the same in both halves
    /// of its pair (`x0 == x1`): a one-channel clip, or a folded one.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub(crate) fn mono(self) -> (f32, f32) {
        (self.ll + self.lr, self.rl + self.rr)
    }
}

/// Set only at voice creation. The phase is relative to the selected region.
#[derive(Clone, Copy, Default)]
pub(crate) struct Cue {
    pub region: Option<crate::ClipRegion>,
    pub looping: bool,
    pub phase: f32,
}

/// Everything a live voice follows besides its clip: its mix, its source's
/// direction, the bus whose pause holds it, its playback rate, its low-pass
/// cutoff and its reverb send.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VoiceParams {
    pub mix: VoiceMix,
    /// The unit direction to the source in the listener's axes (see
    /// [`SpatialMix::direction`]), which a binaural voice's head filters
    /// follow.
    pub direction: Vec3,
    pub bus: Bus,
    /// Playback rate in [`crate::MIN_PITCH`]`..=`[`crate::MAX_PITCH`], or
    /// `0.0` to hold the clip in place.
    pub rate: f32,
    /// Low-pass cutoff in Hz, in
    /// [`crate::LOWPASS_MIN_HZ`]`..=`[`crate::LOWPASS_MAX_HZ`].
    pub cutoff_hz: f32,
    /// Share of the voice's output sent to the room reverb, in `0.0..=1.0`.
    pub reverb: f32,
}

/// What a backend answers when asked to start a voice.
pub(crate) enum VoiceStart<V> {
    /// The voice is playing.
    Started(V),
    /// The clip is still decoding, or the output is paused: ask again later.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Pending,
    /// The clip is missing, replaced, or could not be decoded.
    Unavailable,
}
