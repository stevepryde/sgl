//! At fractional rates Chromium can interpolate the last frame with the
//! next hit even with an explicit duration or loop end. Give the resampler
//! only the frames it may read, and reuse them across plays of a sound sheet.

use core::ops::Range;
use js_sys::Float32Array;
use std::collections::HashMap;
use wasm_bindgen::JsValue;
use web_sys::{AudioBuffer, AudioContext};

// Cap the overhead of tiny slices while retaining a full sheet of variations.
const MAX_REGIONS: usize = 64;

/// Owned by one decoded revision. Voices retain their own buffer reference.
#[derive(Default)]
pub(super) struct Regions {
    buffers: HashMap<Range<u32>, AudioBuffer>,
    frames: u32,
}

impl Regions {
    pub(super) fn select(
        &mut self,
        context: &AudioContext,
        clip: &AudioBuffer,
        frames: Range<u32>,
    ) -> Result<AudioBuffer, JsValue> {
        if frames == (0..clip.length()) {
            return Ok(clip.clone());
        }
        if let Some(buffer) = self.buffers.get(&frames) {
            return Ok(buffer.clone());
        }
        let length = frames.end - frames.start;
        let channels = clip.number_of_channels();
        let buffer = context.create_buffer(channels, length, clip.sample_rate())?;
        let scratch = Float32Array::new_with_length(length);
        for channel in 0..channels {
            let channel = i32::try_from(channel).expect("Web Audio channel index fits i32");
            clip.copy_from_channel_with_f32_array_and_start_in_channel(
                &scratch,
                channel,
                frames.start,
            )?;
            buffer.copy_to_channel_with_f32_array(&scratch, channel)?;
        }
        // Keep at most one extra clip's worth of samples. Bound the number
        // of JS objects too, even for a moving window of single-frame cues.
        if length > clip.length() - self.frames || self.buffers.len() >= MAX_REGIONS {
            self.buffers.clear();
            self.frames = 0;
        }
        self.frames += length;
        self.buffers.insert(frames, buffer.clone());
        Ok(buffer)
    }
}
