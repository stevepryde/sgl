//! Web Audio sample probe for the browser lane. The page supplies an offline
//! context and renders the actual sources made by the public playback API.
#![cfg(target_arch = "wasm32")]

use core::num::NonZeroU32;
use sgl_audio::{AudioEngine, ClipId, ClipRegion, EmitterState, Oneshot, PcmChannels};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Probe {
    engine: AudioEngine,
    clip: ClipId,
}

#[wasm_bindgen]
impl Probe {
    #[wasm_bindgen(constructor)]
    pub fn open(sample_rate_hz: u32) -> Result<Self, JsError> {
        let mut engine = AudioEngine::open()?;
        // A delayed decode failure must not invalidate the new PCM revision.
        engine.load_clip("hits", vec![0]);
        let clip = engine.load_pcm(
            "hits",
            vec![
                -1., 1., -1., 1., 0.125, -0.25, 0.25, -0.5, 0.5, -0.75, 0.5, -0.75, -1., 1., -1.,
                1.,
            ],
            PcmChannels::Stereo,
            sample_rate_hz,
        )?;
        Ok(Self { engine, clip })
    }

    pub fn play(&mut self, looping: bool, single_frame: bool) {
        // At 48 kHz the cue spans 1.5..5.5 frames. Both ties round up,
        // including the end at 114583.333... ns in the source timeline.
        let (frames, pitch, start_phase) = if single_frame {
            (4..6, 2.0, 0.0)
        } else {
            (3..11, 0.5, 0.5)
        };
        let region = Some(ClipRegion::from_frames(
            frames,
            NonZeroU32::new(96_000).unwrap(),
        ));
        if looping {
            self.engine.sync_emitter(
                1,
                EmitterState {
                    clip: self.clip,
                    region,
                    playing: true,
                    looping,
                    pitch,
                    start_phase,
                    ..EmitterState::default()
                },
            );
        } else {
            self.engine.play_oneshot_with(
                self.clip,
                Oneshot {
                    region,
                    pitch,
                    start_phase,
                    ..Oneshot::default()
                },
            );
        }
    }
}
