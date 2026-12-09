//! Safe browser Web Audio playback backend for `wasm32`.

#![cfg(all(feature = "playback", target_arch = "wasm32"))]

use crate::engine::{Bus, ClipId};
use crate::voice::{GAIN_RAMP_MICROS, VoiceParams, VoiceStart};
use core::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{
    AudioBuffer, AudioBufferSourceNode, AudioContext, AudioContextState, AudioNode, AudioParam,
    AudioScheduledSourceNode, BiquadFilterNode, BiquadFilterType, ChannelCountMode,
    ChannelMergerNode, Event, GainNode,
};

/// A Butterworth low-pass's `Q` (`1/sqrt(2)`) in the decibels a Web Audio
/// `"lowpass"` `BiquadFilterNode` takes it in: `20 * log10(1/sqrt(2))`.
const BUTTERWORTH_Q_DB: f32 = -3.010_3;

/// The time constant with which `setTargetAtTime` is within 5% of its
/// target after [`GAIN_RAMP_MICROS`]: three time constants.
fn ramp_time_constant() -> f64 {
    f64::from(GAIN_RAMP_MICROS) / 1e6 / 3.0
}

fn pause_bit(bus: Bus) -> u8 {
    1 << bus.index()
}

struct DecodedClipEntry {
    revision: u64,
    state: DecodedClipState,
}

enum DecodedClipState {
    Decoding,
    Ready(AudioBuffer),
    Failed,
}

/// The gain nodes that carry a clip's pair `(x0, x1)` to the two outputs
/// (see [`crate::voice`]).
enum Routes {
    /// A clip whose pair is one signal twice (one channel, or more than two
    /// folded to their mean): a gain to each output.
    Mono { left: GainNode, right: GainNode },
    /// A two-channel clip: a gain from each channel to each output.
    Stereo {
        ll: GainNode,
        lr: GainNode,
        rl: GainNode,
        rr: GainNode,
    },
}

/// Active Web Audio voice graph: an `AudioBufferSourceNode` through a
/// low-pass `BiquadFilterNode`, split into its channels where it has more
/// than one, through [`Routes`] into the two inputs of a `ChannelMergerNode`,
/// to the destination.
pub(crate) struct WebVoice {
    context: AudioContext,
    source: AudioBufferSourceNode,
    filter: BiquadFilterNode,
    /// The paused buses' [`pause_bit`]s, shared with the backend.
    paused_buses: Rc<Cell<u8>>,
    /// Every node after `source`, to disconnect when the voice is dropped.
    nodes: Vec<AudioNode>,
    routes: Routes,
    ended: Rc<Cell<bool>>,
    _onended: Closure<dyn FnMut(Event)>,
}

/// Creates a gain node at `gain` from output `output` of `from` to input
/// `input` of `merger`.
fn route(
    context: &AudioContext,
    from: &AudioNode,
    output: u32,
    merger: &ChannelMergerNode,
    input: u32,
    gain: f32,
) -> Result<GainNode, JsValue> {
    let node = context.create_gain()?;
    node.gain().set_value(gain);
    from.connect_with_audio_node_and_output(&node, output)?;
    node.connect_with_audio_node_and_output_and_input(merger, 0, input)?;
    Ok(node)
}

impl WebVoice {
    fn start(
        context: &AudioContext,
        buffer: &AudioBuffer,
        looping: bool,
        start_phase: f32,
        params: VoiceParams,
        paused_buses: Rc<Cell<u8>>,
    ) -> Result<Self, JsValue> {
        // A paused bus's mix is silent; its voices also stop moving.
        let held = paused_buses.get() & pause_bit(params.bus) != 0;
        let mix = params.mix;
        let source = context.create_buffer_source()?;
        source.set_buffer(Some(buffer));
        source.set_loop(looping);
        source
            .playback_rate()
            .set_value(if held { 0.0 } else { params.rate });

        let filter = context.create_biquad_filter()?;
        filter.set_type(BiquadFilterType::Lowpass);
        filter.q().set_value(BUTTERWORTH_Q_DB);
        filter.frequency().set_value(params.cutoff_hz);
        source.connect_with_audio_node(&filter)?;

        let ended = Rc::new(Cell::new(false));
        let ended_flag = Rc::clone(&ended);
        let onended = Closure::<dyn FnMut(Event)>::new(move |_event: Event| {
            ended_flag.set(true);
        });
        AudioScheduledSourceNode::set_onended(&source, Some(onended.as_ref().unchecked_ref()));

        let merger = context.create_channel_merger_with_number_of_inputs(2)?;
        let gains = mix.gains();
        let channels = buffer.number_of_channels();
        let mut nodes: Vec<AudioNode> = Vec::new();
        let routes = if channels == 2 {
            let splitter = context.create_channel_splitter_with_number_of_outputs(2)?;
            filter.connect_with_audio_node(&splitter)?;
            let routes = Routes::Stereo {
                ll: route(context, &splitter, 0, &merger, 0, gains.ll)?,
                lr: route(context, &splitter, 1, &merger, 0, gains.lr)?,
                rl: route(context, &splitter, 0, &merger, 1, gains.rl)?,
                rr: route(context, &splitter, 1, &merger, 1, gains.rr)?,
            };
            nodes.push(splitter.into());
            routes
        } else {
            let (left, right) = gains.mono();
            if channels == 1 {
                Routes::Mono {
                    left: route(context, &filter, 0, &merger, 0, left)?,
                    right: route(context, &filter, 0, &merger, 1, right)?,
                }
            } else {
                // The mean of the clip's channels: each one into a single
                // one-channel gain of `1 / channels`, whose input sums them.
                let splitter = context.create_channel_splitter_with_number_of_outputs(channels)?;
                filter.connect_with_audio_node(&splitter)?;
                let fold = context.create_gain()?;
                fold.set_channel_count(1);
                fold.set_channel_count_mode(ChannelCountMode::Explicit);
                fold.gain()
                    .set_value(1.0 / f32::from(u16::try_from(channels).unwrap_or(u16::MAX)));
                for channel in 0..channels {
                    splitter.connect_with_audio_node_and_output(&fold, channel)?;
                }
                let routes = Routes::Mono {
                    left: route(context, &fold, 0, &merger, 0, left)?,
                    right: route(context, &fold, 0, &merger, 1, right)?,
                };
                nodes.push(splitter.into());
                nodes.push(fold.into());
                routes
            }
        };
        match &routes {
            Routes::Mono { left, right } => {
                nodes.extend([left, right].map(|node| AudioNode::from(node.clone())));
            }
            Routes::Stereo { ll, lr, rl, rr } => {
                nodes.extend([ll, lr, rl, rr].map(|node| AudioNode::from(node.clone())));
            }
        }
        merger.connect_with_audio_node(&context.destination())?;
        nodes.push(merger.into());

        let voice = Self {
            context: context.clone(),
            source,
            filter,
            paused_buses,
            nodes,
            routes,
            ended,
            _onended: onended,
        };
        let duration = buffer.duration();
        if duration > 0.0 {
            voice
                .source
                .start_with_when_and_grain_offset(0.0, f64::from(start_phase) * duration)?;
        } else {
            voice.source.start()?;
        }
        Ok(voice)
    }

    /// Moves the voice towards `params`, smoothly. While its bus is paused,
    /// its (silent) gains fade out and its playback rate falls to zero,
    /// holding its place in the clip.
    pub(crate) fn set(&self, params: VoiceParams) {
        let held = self.paused_buses.get() & pause_bit(params.bus) != 0;
        let time_constant = ramp_time_constant();
        let now = self.context.current_time();
        let approach = |param: AudioParam, value: f32| {
            let _ = param.set_target_at_time(value, now, time_constant);
        };
        approach(
            self.source.playback_rate(),
            if held { 0.0 } else { params.rate },
        );
        approach(self.filter.frequency(), params.cutoff_hz);
        let gains = params.mix.gains();
        match &self.routes {
            Routes::Mono { left, right } => {
                let (left_gain, right_gain) = gains.mono();
                approach(left.gain(), left_gain);
                approach(right.gain(), right_gain);
            }
            Routes::Stereo { ll, lr, rl, rr } => {
                approach(ll.gain(), gains.ll);
                approach(lr.gain(), gains.lr);
                approach(rl.gain(), gains.rl);
                approach(rr.gain(), gains.rr);
            }
        }
    }

    #[must_use]
    pub(crate) fn has_ended(&self) -> bool {
        self.ended.get()
    }
}

impl Drop for WebVoice {
    fn drop(&mut self) {
        AudioScheduledSourceNode::set_onended(&self.source, None);
        let _ = AudioScheduledSourceNode::stop(&self.source);
        let _ = self.source.disconnect();
        let _ = self.filter.disconnect();
        for node in &self.nodes {
            let _ = node.disconnect();
        }
    }
}

/// Live Web Audio backend owning an `AudioContext` and asynchronous decode cache.
pub(crate) struct WebAudioBackend {
    context: AudioContext,
    decoded_clips: Rc<RefCell<HashMap<ClipId, DecodedClipEntry>>>,
    desired_paused: Rc<Cell<bool>>,
    /// The paused buses' [`pause_bit`]s, read by every voice.
    paused_buses: Rc<Cell<u8>>,
    auto_resume_in_flight: Rc<Cell<bool>>,
}

impl WebAudioBackend {
    pub(crate) fn open() -> Result<Self, String> {
        let context = AudioContext::new().map_err(|err| js_error_message(&err))?;
        Ok(Self {
            context,
            decoded_clips: Rc::new(RefCell::new(HashMap::new())),
            desired_paused: Rc::new(Cell::new(false)),
            paused_buses: Rc::new(Cell::new(0)),
            auto_resume_in_flight: Rc::new(Cell::new(false)),
        })
    }

    /// Starts a voice playing `(clip, revision)` from `start_phase` (in
    /// `0.0..1.0`) of the clip.
    ///
    /// Nothing starts while the engine is paused. A `transient` voice (a
    /// one-shot) does not start while the context is suspended either: its
    /// clock stands still then, so the voice would wait and play late, with
    /// every other one started meanwhile.
    pub(crate) fn start(
        &self,
        clip: ClipId,
        revision: u64,
        looping: bool,
        start_phase: f32,
        params: VoiceParams,
        transient: bool,
    ) -> VoiceStart<WebVoice> {
        let map = self.decoded_clips.borrow();
        let Some(entry) = map.get(&clip).filter(|entry| entry.revision == revision) else {
            return VoiceStart::Unavailable;
        };
        let buffer = match &entry.state {
            DecodedClipState::Decoding => return VoiceStart::Pending,
            DecodedClipState::Failed => return VoiceStart::Unavailable,
            DecodedClipState::Ready(buffer) => buffer,
        };
        if self.desired_paused.get()
            || (transient && self.context.state() == AudioContextState::Suspended)
        {
            return VoiceStart::Pending;
        }
        match WebVoice::start(
            &self.context,
            buffer,
            looping,
            start_phase,
            params,
            Rc::clone(&self.paused_buses),
        ) {
            Ok(voice) => VoiceStart::Started(voice),
            Err(_) => VoiceStart::Unavailable,
        }
    }

    /// Suspends or resumes the context with the engine.
    pub(crate) fn set_paused(&self, paused: bool) {
        if paused {
            self.suspend();
        } else {
            self.resume_now();
        }
    }

    /// Pauses or resumes the voices of `bus`. The engine then sets every
    /// voice again, which fades it out and holds it, or brings it back.
    pub(crate) fn set_bus_paused(&self, bus: Bus, paused: bool) {
        let bits = self.paused_buses.get();
        self.paused_buses.set(if paused {
            bits | pause_bit(bus)
        } else {
            bits & !pause_bit(bus)
        });
    }

    /// Whether the context is suspended though the engine is not paused: the
    /// browser has not yet let the page play audio.
    pub(crate) fn is_locked(&self) -> bool {
        !self.desired_paused.get() && self.context.state() == AudioContextState::Suspended
    }

    /// Best-effort automatic resume during playback/update, throttled so a
    /// pre-gesture pending promise does not spam `context.resume()` every tick.
    /// Never suppresses explicit [`Self::resume_now`] calls.
    pub(crate) fn wake(&self) {
        if self.desired_paused.get()
            || self.context.state() != AudioContextState::Suspended
            || self.auto_resume_in_flight.get()
        {
            return;
        }
        let Ok(promise) = self.context.resume() else {
            return;
        };
        self.auto_resume_in_flight.set(true);
        let in_flight = Rc::clone(&self.auto_resume_in_flight);
        let desired_paused = Rc::clone(&self.desired_paused);
        let context = self.context.clone();
        spawn_local(async move {
            let _ = JsFuture::from(promise).await;
            in_flight.set(false);
            reconcile_context_state(&context, &desired_paused);
        });
    }

    /// Unconditionally invokes `AudioContext::resume()` synchronously when the
    /// context is not closed, preserving transient browser user activation even
    /// if an earlier pre-gesture `resume()` promise is still pending.
    pub(crate) fn resume_now(&self) {
        self.desired_paused.set(false);
        if self.context.state() == AudioContextState::Closed {
            return;
        }
        let Ok(promise) = self.context.resume() else {
            return;
        };
        let desired_paused = Rc::clone(&self.desired_paused);
        let context = self.context.clone();
        spawn_local(async move {
            let _ = JsFuture::from(promise).await;
            reconcile_context_state(&context, &desired_paused);
        });
    }

    /// Suspends the `AudioContext` and reconciles if rapid pause/resume toggles
    /// overlap while promises are settling.
    fn suspend(&self) {
        self.desired_paused.set(true);
        if self.context.state() == AudioContextState::Closed {
            return;
        }
        let Ok(promise) = self.context.suspend() else {
            return;
        };
        let desired_paused = Rc::clone(&self.desired_paused);
        let context = self.context.clone();
        spawn_local(async move {
            let _ = JsFuture::from(promise).await;
            reconcile_context_state(&context, &desired_paused);
        });
    }

    /// Starts asynchronous decoding of `bytes` for `(id, revision)` into the
    /// per-engine cache.
    #[allow(clippy::needless_pass_by_value)] // The native backend keeps the bytes.
    pub(crate) fn load_clip(&self, id: ClipId, revision: u64, bytes: Vec<u8>) {
        self.decoded_clips.borrow_mut().insert(
            id,
            DecodedClipEntry {
                revision,
                state: DecodedClipState::Decoding,
            },
        );

        let array_buffer = js_sys::Uint8Array::from(bytes.as_slice()).buffer();
        let Ok(promise) = self.context.decode_audio_data(&array_buffer) else {
            if let Some(entry) = self.decoded_clips.borrow_mut().get_mut(&id)
                && entry.revision == revision
            {
                entry.state = DecodedClipState::Failed;
            }
            return;
        };

        let cache = Rc::clone(&self.decoded_clips);
        spawn_local(async move {
            let result = JsFuture::from(promise).await;
            let mut map = cache.borrow_mut();
            let Some(entry) = map.get_mut(&id) else {
                return;
            };
            if entry.revision != revision {
                return;
            }
            entry.state = match result.and_then(JsCast::dyn_into::<AudioBuffer>) {
                Ok(buffer) => DecodedClipState::Ready(buffer),
                Err(_) => DecodedClipState::Failed,
            };
        });
    }

    pub(crate) fn remove_clip(&self, id: ClipId) {
        self.decoded_clips.borrow_mut().remove(&id);
    }
}

impl Drop for WebAudioBackend {
    fn drop(&mut self) {
        if self.context.state() != AudioContextState::Closed
            && let Ok(promise) = self.context.close()
        {
            spawn_local(async move {
                let _ = JsFuture::from(promise).await;
            });
        }
    }
}

fn reconcile_context_state(context: &AudioContext, desired_paused: &Cell<bool>) {
    match (desired_paused.get(), context.state()) {
        (true, AudioContextState::Running) => {
            if let Ok(promise) = context.suspend() {
                spawn_local(async move {
                    let _ = JsFuture::from(promise).await;
                });
            }
        }
        (false, AudioContextState::Suspended) => {
            if let Ok(promise) = context.resume() {
                spawn_local(async move {
                    let _ = JsFuture::from(promise).await;
                });
            }
        }
        _ => {}
    }
}

fn js_error_message(err: &JsValue) -> String {
    if let Some(msg) = err.as_string() {
        return msg;
    }
    if let Some(js_err) = err.dyn_ref::<js_sys::Error>() {
        return String::from(js_err.message());
    }
    format!("{err:?}")
}
