//! Deterministic per-step session input recording and replay.
//!
//! Games own their simulation loop, input schema, and storage I/O. This module
//! records one caller-defined input per fixed simulation step alongside
//! optional [`Digest`] checkpoints, serializes recordings in a canonical
//! run-length-encoded binary format, and plays them back with version-tag and
//! drift verification.
//!
//! # Binary format (version 1)
//!
//! All multi-byte integers are little-endian:
//! - Magic: `b"SGLR"` (4 bytes)
//! - Format version: `1u8`
//! - Version tag: `u32` byte length + UTF-8 bytes
//! - Fixed tick rate `hz`: `u32` (nonzero)
//! - Session seed: `u64`
//! - Total step count: `u64`
//! - RLE run count: `u32`, followed by runs of `{ run_len: u32, payload_len: u32, payload: [u8; payload_len] }`
//! - Checkpoint count: `u32`, followed by checkpoints sorted strictly ascending by step: `{ step: u64, digest: [u8; 32] }`

use crate::hash::Digest;
use core::fmt;

/// Magic header identifying a canonical SGL replay stream.
const MAGIC: &[u8; 4] = b"SGLR";

/// Current canonical binary format version.
const FORMAT_VERSION: u8 = 1;

/// Maximum UTF-8 byte length of [`ReplayHeader::version_tag`].
pub const MAX_VERSION_TAG_BYTES: usize = 256;

/// Maximum encoded byte length of one step's input payload.
pub const MAX_INPUT_BYTES: usize = 64 * 1024;

/// Maximum number of steps allowed in a single [`Recording`].
pub const MAX_RECORDING_STEPS: u64 = 10_000_000;

/// Maximum total expanded input bytes (wire payload or in-memory `size_of::<I>()`,
/// whichever is larger per step) across all steps during encoding and decoding.
///
/// Prevents a crafted RLE stream with a large repeat count from exhausting
/// memory during [`Recording::from_bytes`], and ensures every stream produced
/// by [`Recording::to_bytes`] can be decoded back.
pub const MAX_DECODED_INPUT_BYTES: u64 = 64 * 1024 * 1024;

/// Encoded byte size of one checkpoint record (`u64` step + 32-byte digest).
const CHECKPOINT_ENCODED_BYTES: u64 = 8 + 32;

/// Metadata identifying how a recorded session was simulated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayHeader {
    /// Game-defined simulation version tag checked on replay.
    pub version_tag: String,
    /// Fixed simulation tick rate in Hertz (always nonzero).
    pub hz: u32,
    /// Session RNG seed supplied to the simulation.
    pub seed: u64,
}

impl ReplayHeader {
    /// Creates a validated replay header.
    pub fn new(version_tag: impl Into<String>, hz: u32, seed: u64) -> Result<Self, ReplayError> {
        let version_tag = version_tag.into();
        let header = Self {
            version_tag,
            hz,
            seed,
        };
        header.validate()?;
        Ok(header)
    }

    fn validate(&self) -> Result<(), ReplayError> {
        if self.hz == 0 {
            return Err(ReplayError::InvalidHz);
        }
        if self.version_tag.len() > MAX_VERSION_TAG_BYTES {
            return Err(ReplayError::VersionTagTooLong {
                len: self.version_tag.len(),
                max: MAX_VERSION_TAG_BYTES,
            });
        }
        Ok(())
    }
}

/// Errors produced while creating, serializing, decoding, or opening a replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayError {
    /// Tick rate `hz` was zero.
    InvalidHz,
    /// `version_tag` exceeded [`MAX_VERSION_TAG_BYTES`].
    VersionTagTooLong { len: usize, max: usize },
    /// `version_tag` bytes were not valid UTF-8.
    InvalidVersionTag,
    /// Checkpoint step was outside `0..step_count`.
    StepOutOfRange { step: u64, step_count: u64 },
    /// Binary stream did not begin with the `SGLR` magic header.
    BadMagic,
    /// Binary stream declared an unknown format version.
    UnsupportedFormatVersion(u8),
    /// Binary stream ended before all declared fields were read.
    UnexpectedEof,
    /// Binary stream contained unconsumed trailing bytes.
    TrailingBytes(usize),
    /// An RLE run declared a zero repeat count.
    InvalidRunLength,
    /// Sum of RLE run lengths did not equal the header's total step count.
    StepCountMismatch { expected: u64, actual: u64 },
    /// Step count exceeded [`MAX_RECORDING_STEPS`].
    TooManySteps { count: u64, max: u64 },
    /// A single encoded step input exceeded [`MAX_INPUT_BYTES`].
    InputTooLarge { len: usize, max: usize },
    /// Total expanded input bytes exceeded [`MAX_DECODED_INPUT_BYTES`].
    DecodedBytesLimitExceeded { bytes: u64, max: u64 },
    /// Checkpoints in the binary stream were not strictly ascending by step.
    UnsortedCheckpoints,
    /// Decoding a step's input payload via [`ReplayInput::decode_input`] failed.
    InvalidInput { step: u64, message: String },
    /// Opening a [`Replayer`] failed because the recording's version tag differed.
    VersionMismatch { expected: String, found: String },
    /// A length or count overflowed target or wire arithmetic bounds.
    Overflow(&'static str),
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHz => f.write_str("replay tick rate hz must be nonzero"),
            Self::VersionTagTooLong { len, max } => {
                write!(f, "replay version tag length {len} exceeds maximum {max}")
            }
            Self::InvalidVersionTag => f.write_str("replay version tag is not valid UTF-8"),
            Self::StepOutOfRange { step, step_count } => write!(
                f,
                "checkpoint step {step} is out of range for recording with {step_count} steps"
            ),
            Self::BadMagic => f.write_str("invalid replay magic header"),
            Self::UnsupportedFormatVersion(version) => {
                write!(f, "unsupported replay format version {version}")
            }
            Self::UnexpectedEof => f.write_str("unexpected end of replay data"),
            Self::TrailingBytes(count) => {
                write!(f, "replay data contains {count} trailing byte(s)")
            }
            Self::InvalidRunLength => f.write_str("replay RLE run length must be nonzero"),
            Self::StepCountMismatch { expected, actual } => write!(
                f,
                "replay step count mismatch: header declared {expected}, runs summed to {actual}"
            ),
            Self::TooManySteps { count, max } => {
                write!(f, "replay step count {count} exceeds maximum {max}")
            }
            Self::InputTooLarge { len, max } => {
                write!(f, "encoded replay input length {len} exceeds maximum {max}")
            }
            Self::DecodedBytesLimitExceeded { bytes, max } => write!(
                f,
                "decoded replay input size {bytes} bytes exceeds maximum {max}"
            ),
            Self::UnsortedCheckpoints => {
                f.write_str("replay checkpoints must be sorted strictly ascending by step")
            }
            Self::InvalidInput { step, message } => {
                write!(f, "failed to decode replay input at step {step}: {message}")
            }
            Self::VersionMismatch { expected, found } => write!(
                f,
                "replay version tag mismatch: expected {expected:?}, found {found:?}"
            ),
            Self::Overflow(context) => write!(f, "replay arithmetic overflow: {context}"),
        }
    }
}

impl std::error::Error for ReplayError {}

/// A state-digest mismatch detected during replay verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayDrift {
    /// Zero-based simulation step at which the checkpoint differed.
    pub step: u64,
    /// Digest recorded during the original session.
    pub expected: Digest,
    /// Digest observed during replay.
    pub actual: Digest,
}

impl fmt::Display for ReplayDrift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "replay state drift at step {}: expected {}, got {}",
            self.step, self.expected, self.actual
        )
    }
}

impl std::error::Error for ReplayDrift {}

/// Canonical byte encoding for a per-step simulation input.
///
/// Implementations must be deterministic across platforms and round-trip every
/// valid value. Built-in implementations cover `()`, `bool`, little-endian
/// integer primitives (`u8`–`u64`, `i8`–`i64`), fixed byte arrays `[u8; N]`,
/// raw byte buffers `Vec<u8>`, and 2-, 3-, and 4-tuples of `ReplayInput`.
pub trait ReplayInput: Sized {
    /// Appends this input's canonical byte representation to `out`.
    fn encode_input(&self, out: &mut Vec<u8>);

    /// Decodes an input from the exact byte slice produced by [`encode_input`](Self::encode_input).
    fn decode_input(bytes: &[u8]) -> Result<Self, String>;
}

impl ReplayInput for () {
    fn encode_input(&self, _out: &mut Vec<u8>) {}

    fn decode_input(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(format!("expected 0 bytes for (), got {}", bytes.len()))
        }
    }
}

impl ReplayInput for bool {
    fn encode_input(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }

    fn decode_input(bytes: &[u8]) -> Result<Self, String> {
        match bytes {
            [0] => Ok(false),
            [1] => Ok(true),
            [other] => Err(format!("invalid bool byte {other}")),
            _ => Err(format!("expected 1 byte for bool, got {}", bytes.len())),
        }
    }
}

macro_rules! impl_replay_int {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ReplayInput for $ty {
                fn encode_input(&self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }

                fn decode_input(bytes: &[u8]) -> Result<Self, String> {
                    const SIZE: usize = core::mem::size_of::<$ty>();
                    let array: [u8; SIZE] = bytes.try_into().map_err(|_| {
                        format!(
                            "expected {SIZE} bytes for {}, got {}",
                            stringify!($ty),
                            bytes.len()
                        )
                    })?;
                    Ok(<$ty>::from_le_bytes(array))
                }
            }
        )*
    };
}

impl_replay_int!(u8, u16, u32, u64, i8, i16, i32, i64);

impl<const N: usize> ReplayInput for [u8; N] {
    fn encode_input(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self);
    }

    fn decode_input(bytes: &[u8]) -> Result<Self, String> {
        bytes
            .try_into()
            .map_err(|_| format!("expected {N} bytes for [u8; {N}], got {}", bytes.len()))
    }
}

impl ReplayInput for Vec<u8> {
    fn encode_input(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self);
    }

    fn decode_input(bytes: &[u8]) -> Result<Self, String> {
        Ok(bytes.to_vec())
    }
}

fn encode_framed<T: ReplayInput>(value: &T, out: &mut Vec<u8>) {
    let len_offset = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let payload_start = out.len();
    value.encode_input(out);
    let payload_len = out.len() - payload_start;
    let len_u32 = u32::try_from(payload_len).expect("replay tuple element exceeds u32::MAX bytes");
    out[len_offset..len_offset + 4].copy_from_slice(&len_u32.to_le_bytes());
}

fn decode_framed<T: ReplayInput>(cursor: &mut &[u8]) -> Result<T, String> {
    let header: [u8; 4] = cursor
        .get(..4)
        .ok_or_else(|| "truncated tuple field length".to_owned())?
        .try_into()
        .map_err(|_| "truncated tuple field length".to_owned())?;
    let len = usize::try_from(u32::from_le_bytes(header))
        .map_err(|_| "tuple field length exceeds platform usize".to_owned())?;
    let rest = &cursor[4..];
    let payload = rest.get(..len).ok_or_else(|| {
        format!(
            "truncated tuple field: need {len} bytes, have {}",
            rest.len()
        )
    })?;
    *cursor = &rest[len..];
    T::decode_input(payload)
}

impl<A: ReplayInput, B: ReplayInput> ReplayInput for (A, B) {
    fn encode_input(&self, out: &mut Vec<u8>) {
        encode_framed(&self.0, out);
        encode_framed(&self.1, out);
    }

    fn decode_input(mut bytes: &[u8]) -> Result<Self, String> {
        let a = decode_framed(&mut bytes)?;
        let b = decode_framed(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(format!("{} trailing byte(s) in 2-tuple", bytes.len()));
        }
        Ok((a, b))
    }
}

impl<A: ReplayInput, B: ReplayInput, C: ReplayInput> ReplayInput for (A, B, C) {
    fn encode_input(&self, out: &mut Vec<u8>) {
        encode_framed(&self.0, out);
        encode_framed(&self.1, out);
        encode_framed(&self.2, out);
    }

    fn decode_input(mut bytes: &[u8]) -> Result<Self, String> {
        let a = decode_framed(&mut bytes)?;
        let b = decode_framed(&mut bytes)?;
        let c = decode_framed(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(format!("{} trailing byte(s) in 3-tuple", bytes.len()));
        }
        Ok((a, b, c))
    }
}

impl<A: ReplayInput, B: ReplayInput, C: ReplayInput, D: ReplayInput> ReplayInput for (A, B, C, D) {
    fn encode_input(&self, out: &mut Vec<u8>) {
        encode_framed(&self.0, out);
        encode_framed(&self.1, out);
        encode_framed(&self.2, out);
        encode_framed(&self.3, out);
    }

    fn decode_input(mut bytes: &[u8]) -> Result<Self, String> {
        let a = decode_framed(&mut bytes)?;
        let b = decode_framed(&mut bytes)?;
        let c = decode_framed(&mut bytes)?;
        let d = decode_framed(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(format!("{} trailing byte(s) in 4-tuple", bytes.len()));
        }
        Ok((a, b, c, d))
    }
}

/// Records per-step inputs and optional state-digest checkpoints for one session.
#[derive(Clone, Debug)]
pub struct Recorder<I> {
    header: ReplayHeader,
    steps: Vec<I>,
    checkpoints: Vec<(u64, Digest)>,
}

impl<I> Recorder<I> {
    /// Starts a new session recorder with the given version tag, tick rate, and seed.
    pub fn new(version_tag: impl Into<String>, hz: u32, seed: u64) -> Result<Self, ReplayError> {
        let header = ReplayHeader::new(version_tag, hz, seed)?;
        Ok(Self {
            header,
            steps: Vec::new(),
            checkpoints: Vec::new(),
        })
    }

    /// Returns the session header.
    #[must_use]
    pub fn header(&self) -> &ReplayHeader {
        &self.header
    }

    /// Appends one step's input and returns the 0-based step index just recorded.
    pub fn push_step(&mut self, input: I) -> u64 {
        let step = u64::try_from(self.steps.len()).expect("recorded step count exceeds u64");
        self.steps.push(input);
        step
    }

    /// Records or replaces a state-digest checkpoint for a previously recorded step.
    pub fn record_digest(&mut self, step: u64, digest: Digest) -> Result<(), ReplayError> {
        let step_count = self.step_count();
        if step >= step_count {
            return Err(ReplayError::StepOutOfRange { step, step_count });
        }
        match self.checkpoints.binary_search_by_key(&step, |&(s, _)| s) {
            Ok(index) => self.checkpoints[index].1 = digest,
            Err(index) => self.checkpoints.insert(index, (step, digest)),
        }
        Ok(())
    }

    /// Returns the number of steps recorded so far.
    #[must_use]
    pub fn step_count(&self) -> u64 {
        u64::try_from(self.steps.len()).expect("recorded step count exceeds u64")
    }

    /// Finalizes the session into an immutable [`Recording`].
    #[must_use]
    pub fn finish(self) -> Recording<I> {
        Recording {
            header: self.header,
            steps: self.steps,
            checkpoints: self.checkpoints,
        }
    }
}

/// A completed session recording: header, per-step inputs, and sorted digest checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recording<I> {
    header: ReplayHeader,
    steps: Vec<I>,
    checkpoints: Vec<(u64, Digest)>,
}

impl<I> Recording<I> {
    /// Returns the recording header.
    #[must_use]
    pub fn header(&self) -> &ReplayHeader {
        &self.header
    }

    /// Returns all recorded per-step inputs in step order.
    #[must_use]
    pub fn steps(&self) -> &[I] {
        &self.steps
    }

    /// Returns recorded `(step, digest)` checkpoints sorted strictly ascending by step.
    #[must_use]
    pub fn checkpoints(&self) -> &[(u64, Digest)] {
        &self.checkpoints
    }
}

impl<I: ReplayInput> Recording<I> {
    /// Serializes this recording into the canonical little-endian RLE binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ReplayError> {
        self.header.validate()?;
        let total_steps =
            u64::try_from(self.steps.len()).map_err(|_| ReplayError::Overflow("total steps"))?;
        if total_steps > MAX_RECORDING_STEPS {
            return Err(ReplayError::TooManySteps {
                count: total_steps,
                max: MAX_RECORDING_STEPS,
            });
        }

        let tag_bytes = self.header.version_tag.as_bytes();
        let tag_len = u32::try_from(tag_bytes.len())
            .map_err(|_| ReplayError::Overflow("version tag length"))?;
        let checkpoint_count = u32::try_from(self.checkpoints.len())
            .map_err(|_| ReplayError::Overflow("checkpoint count"))?;

        let mut out = Vec::with_capacity(
            4 + 1 + 4 + tag_bytes.len() + 4 + 8 + 8 + 4 + 4 + self.checkpoints.len() * 40,
        );
        out.extend_from_slice(MAGIC);
        out.push(FORMAT_VERSION);
        out.extend_from_slice(&tag_len.to_le_bytes());
        out.extend_from_slice(tag_bytes);
        out.extend_from_slice(&self.header.hz.to_le_bytes());
        out.extend_from_slice(&self.header.seed.to_le_bytes());
        out.extend_from_slice(&total_steps.to_le_bytes());

        let run_count_offset = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());

        let elem_bytes = u64::try_from(core::mem::size_of::<I>())
            .map_err(|_| ReplayError::Overflow("input type size"))?;
        let mut decoded_bytes: u64 = 0;
        let mut run_count: u32 = 0;
        let mut current_payload = Vec::new();
        let mut next_payload = Vec::new();
        let mut current_run_len: u32 = 0;

        for input in &self.steps {
            next_payload.clear();
            input.encode_input(&mut next_payload);
            if next_payload.len() > MAX_INPUT_BYTES {
                return Err(ReplayError::InputTooLarge {
                    len: next_payload.len(),
                    max: MAX_INPUT_BYTES,
                });
            }
            let payload_bytes = u64::try_from(next_payload.len())
                .map_err(|_| ReplayError::Overflow("input payload length"))?;
            decoded_bytes = decoded_bytes
                .checked_add(payload_bytes.max(elem_bytes))
                .ok_or(ReplayError::Overflow("decoded input bytes"))?;
            if decoded_bytes > MAX_DECODED_INPUT_BYTES {
                return Err(ReplayError::DecodedBytesLimitExceeded {
                    bytes: decoded_bytes,
                    max: MAX_DECODED_INPUT_BYTES,
                });
            }
            if current_run_len > 0 && next_payload == current_payload && current_run_len < u32::MAX
            {
                current_run_len += 1;
            } else {
                if current_run_len > 0 {
                    write_run(&mut out, current_run_len, &current_payload)?;
                    run_count = run_count
                        .checked_add(1)
                        .ok_or(ReplayError::Overflow("run count"))?;
                }
                core::mem::swap(&mut current_payload, &mut next_payload);
                current_run_len = 1;
            }
        }
        if current_run_len > 0 {
            write_run(&mut out, current_run_len, &current_payload)?;
            run_count = run_count
                .checked_add(1)
                .ok_or(ReplayError::Overflow("run count"))?;
        }
        out[run_count_offset..run_count_offset + 4].copy_from_slice(&run_count.to_le_bytes());

        out.extend_from_slice(&checkpoint_count.to_le_bytes());
        let mut prev_step: Option<u64> = None;
        for &(step, digest) in &self.checkpoints {
            if step >= total_steps {
                return Err(ReplayError::StepOutOfRange {
                    step,
                    step_count: total_steps,
                });
            }
            if let Some(prev) = prev_step
                && step <= prev
            {
                return Err(ReplayError::UnsortedCheckpoints);
            }
            prev_step = Some(step);
            out.extend_from_slice(&step.to_le_bytes());
            out.extend_from_slice(&digest.0);
        }

        Ok(out)
    }

    /// Decodes a recording from bytes produced by [`to_bytes`](Self::to_bytes).
    ///
    /// Validates all headers, run lengths, step totals, checkpoint ordering,
    /// decoded-size caps, and trailing bytes using checked arithmetic before
    /// allocating step storage.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ReplayError> {
        let mut reader = ByteReader::new(bytes);

        let magic = reader.read_exact(4)?;
        if magic != MAGIC {
            return Err(ReplayError::BadMagic);
        }
        let version = reader.read_u8()?;
        if version != FORMAT_VERSION {
            return Err(ReplayError::UnsupportedFormatVersion(version));
        }

        let tag_len_u32 = reader.read_u32()?;
        let tag_len = usize::try_from(tag_len_u32)
            .map_err(|_| ReplayError::Overflow("version tag length"))?;
        if tag_len > MAX_VERSION_TAG_BYTES {
            return Err(ReplayError::VersionTagTooLong {
                len: tag_len,
                max: MAX_VERSION_TAG_BYTES,
            });
        }
        let tag_bytes = reader.read_exact(tag_len)?;
        let version_tag = core::str::from_utf8(tag_bytes)
            .map_err(|_| ReplayError::InvalidVersionTag)?
            .to_owned();

        let hz = reader.read_u32()?;
        let seed = reader.read_u64()?;
        let header = ReplayHeader::new(version_tag, hz, seed)?;

        let total_steps = reader.read_u64()?;
        if total_steps > MAX_RECORDING_STEPS {
            return Err(ReplayError::TooManySteps {
                count: total_steps,
                max: MAX_RECORDING_STEPS,
            });
        }
        let total_steps_usize = usize::try_from(total_steps)
            .map_err(|_| ReplayError::Overflow("total steps exceeds usize"))?;

        let run_count = reader.read_u32()?;
        let runs_start = reader.offset();

        // Pass 1: validate the entire remainder without allocating step storage.
        validate_runs::<I>(&mut reader, run_count, total_steps)?;
        let checkpoint_count = reader.read_u32()?;
        let checkpoint_count_usize = usize::try_from(checkpoint_count)
            .map_err(|_| ReplayError::Overflow("checkpoint count exceeds usize"))?;
        let checkpoints_start = reader.offset();
        validate_checkpoints(&mut reader, checkpoint_count, total_steps)?;

        // Pass 2: decode validated runs and checkpoints.
        let steps = decode_runs(bytes, runs_start, run_count, total_steps_usize)?;
        let checkpoints = decode_checkpoints(
            bytes,
            checkpoints_start,
            checkpoint_count,
            checkpoint_count_usize,
        )?;

        Ok(Self {
            header,
            steps,
            checkpoints,
        })
    }
}

fn validate_runs<I>(
    reader: &mut ByteReader<'_>,
    run_count: u32,
    total_steps: u64,
) -> Result<(), ReplayError> {
    let elem_bytes = u64::try_from(core::mem::size_of::<I>())
        .map_err(|_| ReplayError::Overflow("input type size"))?;
    let mut sum_steps: u64 = 0;
    let mut decoded_bytes: u64 = 0;
    for _ in 0..run_count {
        let run_len = reader.read_u32()?;
        if run_len == 0 {
            return Err(ReplayError::InvalidRunLength);
        }
        let payload_len_u32 = reader.read_u32()?;
        let payload_len = usize::try_from(payload_len_u32)
            .map_err(|_| ReplayError::Overflow("input payload length"))?;
        if payload_len > MAX_INPUT_BYTES {
            return Err(ReplayError::InputTooLarge {
                len: payload_len,
                max: MAX_INPUT_BYTES,
            });
        }
        let _payload = reader.read_exact(payload_len)?;
        sum_steps = sum_steps
            .checked_add(u64::from(run_len))
            .ok_or(ReplayError::Overflow("sum of run lengths"))?;
        if sum_steps > total_steps {
            return Err(ReplayError::StepCountMismatch {
                expected: total_steps,
                actual: sum_steps,
            });
        }
        let step_bytes = u64::from(payload_len_u32).max(elem_bytes);
        let run_bytes = u64::from(run_len)
            .checked_mul(step_bytes)
            .ok_or(ReplayError::Overflow("decoded run bytes"))?;
        decoded_bytes = decoded_bytes
            .checked_add(run_bytes)
            .ok_or(ReplayError::Overflow("decoded input bytes"))?;
        if decoded_bytes > MAX_DECODED_INPUT_BYTES {
            return Err(ReplayError::DecodedBytesLimitExceeded {
                bytes: decoded_bytes,
                max: MAX_DECODED_INPUT_BYTES,
            });
        }
    }
    if sum_steps != total_steps {
        return Err(ReplayError::StepCountMismatch {
            expected: total_steps,
            actual: sum_steps,
        });
    }
    Ok(())
}

fn validate_checkpoints(
    reader: &mut ByteReader<'_>,
    checkpoint_count: u32,
    total_steps: u64,
) -> Result<(), ReplayError> {
    let checkpoints_bytes_u64 = u64::from(checkpoint_count)
        .checked_mul(CHECKPOINT_ENCODED_BYTES)
        .ok_or(ReplayError::Overflow("checkpoint byte length"))?;
    let remaining_u64 =
        u64::try_from(reader.remaining()).map_err(|_| ReplayError::Overflow("remaining bytes"))?;
    if remaining_u64 < checkpoints_bytes_u64 {
        return Err(ReplayError::UnexpectedEof);
    }
    if remaining_u64 > checkpoints_bytes_u64 {
        let trailing = usize::try_from(remaining_u64 - checkpoints_bytes_u64)
            .map_err(|_| ReplayError::Overflow("trailing byte count"))?;
        return Err(ReplayError::TrailingBytes(trailing));
    }
    let mut prev_step: Option<u64> = None;
    for _ in 0..checkpoint_count {
        let step = reader.read_u64()?;
        let _digest = reader.read_exact(32)?;
        if step >= total_steps {
            return Err(ReplayError::StepOutOfRange {
                step,
                step_count: total_steps,
            });
        }
        if let Some(prev) = prev_step
            && step <= prev
        {
            return Err(ReplayError::UnsortedCheckpoints);
        }
        prev_step = Some(step);
    }
    Ok(())
}

fn decode_runs<I: ReplayInput>(
    bytes: &[u8],
    runs_start: usize,
    run_count: u32,
    total_steps_usize: usize,
) -> Result<Vec<I>, ReplayError> {
    let mut run_reader = ByteReader::from_offset(bytes, runs_start);
    let mut steps = Vec::with_capacity(total_steps_usize);
    let mut step_index: u64 = 0;
    for _ in 0..run_count {
        let run_len = run_reader.read_u32()?;
        let payload_len = usize::try_from(run_reader.read_u32()?)
            .map_err(|_| ReplayError::Overflow("input payload length"))?;
        let payload = run_reader.read_exact(payload_len)?;
        for _ in 0..run_len {
            let input = I::decode_input(payload).map_err(|message| ReplayError::InvalidInput {
                step: step_index,
                message,
            })?;
            steps.push(input);
            step_index += 1;
        }
    }
    Ok(steps)
}

fn decode_checkpoints(
    bytes: &[u8],
    checkpoints_start: usize,
    checkpoint_count: u32,
    checkpoint_count_usize: usize,
) -> Result<Vec<(u64, Digest)>, ReplayError> {
    let mut cp_reader = ByteReader::from_offset(bytes, checkpoints_start);
    let mut checkpoints = Vec::with_capacity(checkpoint_count_usize);
    for _ in 0..checkpoint_count {
        let step = cp_reader.read_u64()?;
        let raw = cp_reader.read_exact(32)?;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(raw);
        checkpoints.push((step, Digest(digest)));
    }
    Ok(checkpoints)
}

fn write_run(out: &mut Vec<u8>, run_len: u32, payload: &[u8]) -> Result<(), ReplayError> {
    let payload_len =
        u32::try_from(payload.len()).map_err(|_| ReplayError::Overflow("input payload length"))?;
    out.extend_from_slice(&run_len.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(())
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn from_offset(bytes: &'a [u8], offset: usize) -> Self {
        Self { bytes, offset }
    }

    fn offset(&self) -> usize {
        self.offset
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], ReplayError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(ReplayError::UnexpectedEof)?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or(ReplayError::UnexpectedEof)?;
        self.offset = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ReplayError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, ReplayError> {
        let raw = self.read_exact(4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, ReplayError> {
        let raw = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]))
    }
}

/// Plays back a [`Recording`] step by step and verifies recorded state digests.
#[derive(Clone, Debug)]
pub struct Replayer<I> {
    recording: Recording<I>,
    cursor: usize,
}

impl<I> Replayer<I> {
    /// Opens a recording for playback, rejecting a mismatched `expected_version_tag`.
    pub fn new(recording: Recording<I>, expected_version_tag: &str) -> Result<Self, ReplayError> {
        if recording.header.version_tag != expected_version_tag {
            return Err(ReplayError::VersionMismatch {
                expected: expected_version_tag.to_owned(),
                found: recording.header.version_tag,
            });
        }
        Ok(Self {
            recording,
            cursor: 0,
        })
    }

    /// Returns the recording header.
    #[must_use]
    pub fn header(&self) -> &ReplayHeader {
        &self.recording.header
    }

    /// Returns the number of steps already consumed (the next step index to yield).
    #[must_use]
    pub fn step(&self) -> u64 {
        u64::try_from(self.cursor).expect("replayer step cursor exceeds u64")
    }

    /// Returns the total number of steps in the recording.
    #[must_use]
    pub fn total_steps(&self) -> u64 {
        u64::try_from(self.recording.steps.len()).expect("recording step count exceeds u64")
    }

    /// Returns `true` when every recorded step has been yielded by [`next_step`](Self::next_step).
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.cursor >= self.recording.steps.len()
    }

    /// Advances playback by one fixed step, returning `(step_index, &input)`.
    pub fn next_step(&mut self) -> Option<(u64, &I)> {
        let input = self.recording.steps.get(self.cursor)?;
        let step = u64::try_from(self.cursor).expect("replayer step cursor exceeds u64");
        self.cursor += 1;
        Some((step, input))
    }

    /// Checks `actual` against any checkpoint recorded at `step`.
    ///
    /// Returns `Ok(true)` when a checkpoint exists at `step` and matches,
    /// `Ok(false)` when no checkpoint was recorded at `step`, and
    /// `Err(ReplayDrift)` when the digest differs.
    pub fn verify_digest(&self, step: u64, actual: Digest) -> Result<bool, ReplayDrift> {
        match self
            .recording
            .checkpoints
            .binary_search_by_key(&step, |&(s, _)| s)
        {
            Ok(index) => {
                let expected = self.recording.checkpoints[index].1;
                if expected == actual {
                    Ok(true)
                } else {
                    Err(ReplayDrift {
                        step,
                        expected,
                        actual,
                    })
                }
            }
            Err(_) => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::StateHasher;
    use crate::rng::SplitMix64;
    use crate::time::{CatchUp, FixedClock};
    use std::time::Duration;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct SimState {
        x: i64,
        vx: i64,
        score: u64,
        rng: SplitMix64,
    }

    impl SimState {
        fn new(seed: u64) -> Self {
            Self {
                x: 0,
                vx: 0,
                score: 0,
                rng: SplitMix64::new(seed),
            }
        }

        fn step(&mut self, input: (i8, bool)) {
            let (accel, boost) = input;
            self.vx += i64::from(accel) * if boost { 3 } else { 1 };
            self.x += self.vx;
            let bonus = self.rng.next_u64() & 0xff;
            self.score = self.score.wrapping_add(bonus + u64::from(boost));
        }

        fn digest(&self) -> Digest {
            let mut h = StateHasher::new();
            h.i64(self.x);
            h.i64(self.vx);
            h.u64(self.score);
            h.finish()
        }
    }

    fn record_sample_session() -> (Recording<(i8, bool)>, SimState) {
        let seed = 0x51a7_cafe_1234_5678;
        let mut recorder = Recorder::new("sim-v1", 60, seed).unwrap();
        let mut sim = SimState::new(seed);
        for step in 0..120u64 {
            let input = match step {
                0..=29 => (1i8, false),
                30..=59 => (0i8, false),
                60..=89 => (-2i8, true),
                _ => (1i8, step % 4 == 0),
            };
            let idx = recorder.push_step(input);
            assert_eq!(idx, step);
            sim.step(input);
            if step % 10 == 9 {
                recorder.record_digest(step, sim.digest()).unwrap();
            }
        }
        (recorder.finish(), sim)
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn seeded_session_replays_identically_under_render_paced_and_catch_up_clocks() {
        let (recording, final_recorded) = record_sample_session();
        let bytes = recording.to_bytes().unwrap();
        let decoded = Recording::<(i8, bool)>::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, recording);

        // Mode 1: render-paced 1 step per frame (exact step dt).
        let mut paced_clock = FixedClock::with_hz(60.0);
        let mut paced_replayer = Replayer::new(decoded.clone(), "sim-v1").unwrap();
        let mut paced_sim = SimState::new(paced_replayer.header().seed);
        let mut paced_verified = 0u32;
        while !paced_replayer.is_finished() {
            paced_clock.begin_frame(paced_clock.fixed_step());
            while paced_clock.step() {
                if let Some((step, &input)) = paced_replayer.next_step() {
                    paced_sim.step(input);
                    if paced_replayer
                        .verify_digest(step, paced_sim.digest())
                        .unwrap()
                    {
                        paced_verified += 1;
                    }
                }
            }
            paced_clock.finish();
        }
        assert_eq!(paced_sim, final_recorded);
        assert_eq!(paced_verified, 12);
        assert_eq!(paced_replayer.step(), 120);
        assert_eq!(paced_replayer.total_steps(), 120);

        // Mode 2: multi-step CatchUp clocking with irregular frame durations.
        let mut catch_up_clock = FixedClock::with_catch_up(
            60.0,
            CatchUp {
                max_steps_per_frame: 5,
                max_debt_steps: 4,
            },
        );
        let mut catch_up_replayer = Replayer::new(decoded, "sim-v1").unwrap();
        let mut catch_up_sim = SimState::new(catch_up_replayer.header().seed);
        let mut catch_up_verified = 0u32;
        let frame_times = [
            Duration::from_millis(50),
            Duration::from_millis(12),
            Duration::from_millis(75),
            Duration::from_millis(20),
        ];
        let mut frame_idx = 0usize;
        while !catch_up_replayer.is_finished() {
            catch_up_clock.begin_frame(frame_times[frame_idx % frame_times.len()]);
            frame_idx += 1;
            while catch_up_clock.step() {
                if let Some((step, &input)) = catch_up_replayer.next_step() {
                    catch_up_sim.step(input);
                    if catch_up_replayer
                        .verify_digest(step, catch_up_sim.digest())
                        .unwrap()
                    {
                        catch_up_verified += 1;
                    }
                }
            }
            catch_up_clock.finish();
        }
        assert_eq!(catch_up_sim, final_recorded);
        assert_eq!(catch_up_verified, 12);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn mutated_input_reports_exact_first_diverging_checkpoint_step() {
        let (recording, _) = record_sample_session();
        let mut mutated_steps = recording.steps().to_vec();
        // Mutate step 42; checkpoints exist at steps 9, 19, 29, 39, 49, ...
        mutated_steps[42] = (5, true);
        let mut replayer = Replayer::new(recording, "sim-v1").unwrap();
        let mut sim = SimState::new(replayer.header().seed);
        let mut first_drift = None;

        while let Some((step, _)) = replayer.next_step() {
            let input = mutated_steps[usize::try_from(step).unwrap()];
            sim.step(input);
            if let Err(drift) = replayer.verify_digest(step, sim.digest()) {
                first_drift = Some(drift);
                break;
            }
        }
        let drift = first_drift.expect("mutated step must trigger ReplayDrift");
        assert_eq!(drift.step, 49);
        assert_ne!(drift.expected, drift.actual);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn rle_coalesces_consecutive_identical_inputs() {
        let mut recorder = Recorder::new("rle", 60, 7).unwrap();
        for _ in 0..500 {
            recorder.push_step(0xdead_beef_u32);
        }
        for _ in 0..500 {
            recorder.push_step(0x1234_5678_u32);
        }
        let recording = recorder.finish();
        let bytes = recording.to_bytes().unwrap();
        // 1000 u32 inputs uncompressed would be 4000 bytes; 2 RLE runs fit under 80 bytes.
        assert!(
            bytes.len() < 80,
            "expected compact RLE, got {} bytes",
            bytes.len()
        );
        let decoded = Recording::<u32>::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, recording);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn built_in_replay_input_impls_round_trip() {
        fn check<T: ReplayInput + PartialEq + fmt::Debug>(value: &T) {
            let mut buf = Vec::new();
            value.encode_input(&mut buf);
            let decoded = T::decode_input(&buf).unwrap();
            assert_eq!(&decoded, value);
        }

        check(&());
        check(&false);
        check(&true);
        check(&0xabu8);
        check(&0x1234u16);
        check(&0xdead_beefu32);
        check(&0x0123_4567_89ab_cdefu64);
        check(&-42i8);
        check(&-12_345i16);
        check(&-1_000_000i32);
        check(&i64::MIN);
        check(&[1u8, 2, 3, 4, 5]);
        check(&vec![9u8, 8, 7, 6]);
        check(&(vec![1u8, 2], vec![3u8, 4, 5]));
        check(&(7u8, true, -99i32));
        check(&((), 12u16, [0xffu8; 3], vec![42u8]));
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn header_and_checkpoint_validation_return_typed_errors() {
        assert_eq!(
            Recorder::<()>::new("v1", 0, 1).unwrap_err(),
            ReplayError::InvalidHz
        );
        let long_tag = "a".repeat(MAX_VERSION_TAG_BYTES + 1);
        assert_eq!(
            Recorder::<()>::new(long_tag, 60, 1).unwrap_err(),
            ReplayError::VersionTagTooLong {
                len: MAX_VERSION_TAG_BYTES + 1,
                max: MAX_VERSION_TAG_BYTES,
            }
        );

        let mut rec = Recorder::new("v1", 60, 1).unwrap();
        let d = Digest::hash_bytes(b"state");
        assert_eq!(
            rec.record_digest(0, d),
            Err(ReplayError::StepOutOfRange {
                step: 0,
                step_count: 0,
            })
        );
        rec.push_step(1u8);
        rec.record_digest(0, d).unwrap();
        let d2 = Digest::hash_bytes(b"state2");
        rec.record_digest(0, d2).unwrap();
        let recording = rec.finish();
        assert_eq!(recording.checkpoints(), &[(0, d2)]);

        assert_eq!(
            Replayer::new(recording, "v2").unwrap_err(),
            ReplayError::VersionMismatch {
                expected: "v2".into(),
                found: "v1".into(),
            }
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn malformed_bytes_return_typed_errors() {
        let mut rec = Recorder::new("v1", 60, 1).unwrap();
        rec.push_step(1u8);
        rec.record_digest(0, Digest::hash_bytes(b"state2")).unwrap();
        let valid = rec.finish().to_bytes().unwrap();

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            Recording::<u8>::from_bytes(&bad_magic),
            Err(ReplayError::BadMagic)
        );

        let mut bad_ver = valid.clone();
        bad_ver[4] = 99;
        assert_eq!(
            Recording::<u8>::from_bytes(&bad_ver),
            Err(ReplayError::UnsupportedFormatVersion(99))
        );

        for len in 0..valid.len() {
            assert!(
                Recording::<u8>::from_bytes(&valid[..len]).is_err(),
                "expected error for prefix length {len}"
            );
        }

        let mut trailing = valid.clone();
        trailing.extend_from_slice(&[0xaa, 0xbb]);
        assert_eq!(
            Recording::<u8>::from_bytes(&trailing),
            Err(ReplayError::TrailingBytes(2))
        );

        // Crafted overflow / excessive step count (must not OOM or panic).
        let mut crafted = Vec::new();
        crafted.extend_from_slice(MAGIC);
        crafted.push(FORMAT_VERSION);
        crafted.extend_from_slice(&2u32.to_le_bytes());
        crafted.extend_from_slice(b"v1");
        crafted.extend_from_slice(&60u32.to_le_bytes());
        crafted.extend_from_slice(&0u64.to_le_bytes());
        crafted.extend_from_slice(&u64::MAX.to_le_bytes());
        crafted.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            Recording::<u8>::from_bytes(&crafted),
            Err(ReplayError::TooManySteps {
                count: u64::MAX,
                max: MAX_RECORDING_STEPS,
            })
        );

        // Crafted RLE bomb: valid total_steps <= MAX_RECORDING_STEPS, huge run_len * payload_len.
        let mut bomb = Vec::new();
        bomb.extend_from_slice(MAGIC);
        bomb.push(FORMAT_VERSION);
        bomb.extend_from_slice(&2u32.to_le_bytes());
        bomb.extend_from_slice(b"v1");
        bomb.extend_from_slice(&60u32.to_le_bytes());
        bomb.extend_from_slice(&0u64.to_le_bytes());
        bomb.extend_from_slice(&100_000u64.to_le_bytes());
        bomb.extend_from_slice(&1u32.to_le_bytes());
        bomb.extend_from_slice(&100_000u32.to_le_bytes());
        bomb.extend_from_slice(&1024u32.to_le_bytes());
        bomb.resize(bomb.len() + 1024, 0);
        bomb.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            Recording::<Vec<u8>>::from_bytes(&bomb),
            Err(ReplayError::DecodedBytesLimitExceeded {
                bytes: 100_000 * 1024,
                max: MAX_DECODED_INPUT_BYTES,
            })
        );

        // Zero-length RLE run.
        let mut zero_run = Vec::new();
        zero_run.extend_from_slice(MAGIC);
        zero_run.push(FORMAT_VERSION);
        zero_run.extend_from_slice(&2u32.to_le_bytes());
        zero_run.extend_from_slice(b"v1");
        zero_run.extend_from_slice(&60u32.to_le_bytes());
        zero_run.extend_from_slice(&0u64.to_le_bytes());
        zero_run.extend_from_slice(&0u64.to_le_bytes());
        zero_run.extend_from_slice(&1u32.to_le_bytes());
        zero_run.extend_from_slice(&0u32.to_le_bytes());
        zero_run.extend_from_slice(&0u32.to_le_bytes());
        zero_run.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            Recording::<()>::from_bytes(&zero_run),
            Err(ReplayError::InvalidRunLength)
        );
    }

    #[test]
    fn in_memory_decoded_byte_budget_bounds_from_bytes_and_to_bytes() {
        // Zero-payload RLE bomb targeting a large in-memory `I` (`size_of::<[u8; 4096]>()`)
        // must fail `validate_runs` before `Vec::with_capacity` allocates or panics.
        let max_steps_u32 = u32::try_from(MAX_RECORDING_STEPS).unwrap();
        let mut type_bomb = Vec::new();
        type_bomb.extend_from_slice(MAGIC);
        type_bomb.push(FORMAT_VERSION);
        type_bomb.extend_from_slice(&2u32.to_le_bytes());
        type_bomb.extend_from_slice(b"v1");
        type_bomb.extend_from_slice(&60u32.to_le_bytes());
        type_bomb.extend_from_slice(&0u64.to_le_bytes());
        type_bomb.extend_from_slice(&MAX_RECORDING_STEPS.to_le_bytes());
        type_bomb.extend_from_slice(&1u32.to_le_bytes());
        type_bomb.extend_from_slice(&max_steps_u32.to_le_bytes());
        type_bomb.extend_from_slice(&0u32.to_le_bytes());
        type_bomb.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            Recording::<[u8; 4096]>::from_bytes(&type_bomb),
            Err(ReplayError::DecodedBytesLimitExceeded {
                bytes: MAX_RECORDING_STEPS * 4096,
                max: MAX_DECODED_INPUT_BYTES,
            })
        );

        // `to_bytes` must enforce `MAX_DECODED_INPUT_BYTES` symmetrically with `from_bytes`.
        let mut over = Recorder::new("v1", 60, 1).unwrap();
        let chunk = vec![0u8; 32 * 1024];
        for _ in 0..2049 {
            over.push_step(chunk.clone());
        }
        assert_eq!(
            over.finish().to_bytes(),
            Err(ReplayError::DecodedBytesLimitExceeded {
                bytes: 2049 * 32 * 1024,
                max: MAX_DECODED_INPUT_BYTES,
            })
        );
    }
}
