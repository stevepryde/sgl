//! PCM clip validation and sub-clip playback regions.

use core::fmt;
use core::num::NonZeroU32;
use core::ops::Range;
use core::time::Duration;

const NANOS_PER_SEC: u64 = 1_000_000_000;

/// Channel layout of interleaved floating-point PCM audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PcmChannels {
    /// Single-channel audio (one sample per frame).
    Mono,
    /// Two-channel interleaved audio (left, right).
    Stereo,
}

impl PcmChannels {
    /// Number of samples per interleaved frame.
    pub(crate) const fn count(self) -> u16 {
        match self {
            Self::Mono => 1,
            Self::Stereo => 2,
        }
    }
}

/// Error returned when loading or preparing a raw PCM audio clip fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PcmError {
    /// The sample buffer contains no samples.
    Empty,
    /// The sample count is not a whole multiple of the channel count.
    PartialFrame,
    /// At least one sample is non-finite or outside the normalized `[-1.0, 1.0]` range.
    InvalidSample,
    /// The sample rate is zero.
    InvalidRate,
    /// The audio backend rejected or failed to allocate the PCM buffer.
    Buffer(String),
}

impl fmt::Display for PcmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("PCM clip contains no samples"),
            Self::PartialFrame => f.write_str("PCM sample count is not a multiple of channels"),
            Self::InvalidSample => f.write_str("PCM sample is non-finite or out of [-1, 1]"),
            Self::InvalidRate => f.write_str("PCM sample rate must be non-zero"),
            Self::Buffer(message) => write!(f, "failed to build PCM audio buffer: {message}"),
        }
    }
}

impl std::error::Error for PcmError {}

/// Validates interleaved normalized PCM samples and returns the frame count.
pub(crate) fn validate_pcm(
    samples: &[f32],
    channels: PcmChannels,
    rate: u32,
) -> Result<usize, PcmError> {
    if rate == 0 {
        return Err(PcmError::InvalidRate);
    }
    if samples.is_empty() {
        return Err(PcmError::Empty);
    }
    let channel_count = usize::from(channels.count());
    if !samples.len().is_multiple_of(channel_count) {
        return Err(PcmError::PartialFrame);
    }
    if samples.iter().any(|s| !(-1.0..=1.0).contains(s)) {
        return Err(PcmError::InvalidSample);
    }
    Ok(samples.len() / channel_count)
}

/// A half-open time range `[start, end)` within a clip. Each endpoint
/// rounds to the nearest decoded frame, with ties rounded up. The end is
/// capped at the clip length. Empty regions play nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClipRegion {
    /// Inclusive start offset from the beginning of the clip.
    pub start: Duration,
    /// Exclusive end offset from the beginning of the clip.
    pub end: Duration,
}

impl ClipRegion {
    /// Builds a region from a half-open frame range at `sample_rate_hz`.
    /// Each boundary uses the first nanosecond at or after that frame so
    /// exact half-frame ties still round up when the clip is resampled.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)] // Ranges are idiomatic by value.
    pub fn from_frames(frames: Range<u32>, sample_rate_hz: NonZeroU32) -> Self {
        Self {
            start: frame_to_duration(frames.start, sample_rate_hz),
            end: frame_to_duration(frames.end, sample_rate_hz),
        }
    }

    /// Resolves this region to a non-empty frame range within `0..frames`.
    ///
    /// Both endpoints round to the nearest frame (half up), `end` clamps to
    /// `frames`, and `None` is returned if `frames == 0`, `rate == 0`, or the
    /// resolved range is empty.
    pub(crate) fn resolve(self, frames: usize, rate: u32) -> Option<Range<usize>> {
        if frames == 0 || rate == 0 || self.start >= self.end {
            return None;
        }
        let start = duration_to_frame(self.start, rate);
        let end = duration_to_frame(self.end, rate).min(frames);
        (start < end).then_some(start..end)
    }
}

fn frame_to_duration(frame: u32, sample_rate_hz: NonZeroU32) -> Duration {
    let rate = u64::from(sample_rate_hz.get());
    let nanos = (u64::from(frame) * NANOS_PER_SEC).div_ceil(rate);
    Duration::from_nanos(nanos)
}

fn duration_to_frame(duration: Duration, rate: u32) -> usize {
    let rate = u64::from(rate);
    let whole = duration.as_secs().saturating_mul(rate);
    let frac = (u64::from(duration.subsec_nanos()) * rate + NANOS_PER_SEC / 2) / NANOS_PER_SEC;
    usize::try_from(whole.saturating_add(frac)).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests;
