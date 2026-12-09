#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
use std::collections::HashSet;

use gilrs::ev::filter::{Filter, axis_dpad_to_button};
#[cfg(not(target_arch = "wasm32"))]
use gilrs::ff::{BaseEffect, BaseEffectType, Effect, EffectBuilder, Repeat, Replay, Ticks};

use crate::{
    Axis, Button, Drive, Event, EventType, GamepadId, Update, sanitize_stick, sanitize_trigger,
};

/// Gilrs buttons SGL reports, and their SGL names.
const BUTTONS: [(gilrs::Button, Button); 17] = [
    (gilrs::Button::South, Button::South),
    (gilrs::Button::East, Button::East),
    (gilrs::Button::West, Button::West),
    (gilrs::Button::North, Button::North),
    (gilrs::Button::DPadUp, Button::DPadUp),
    (gilrs::Button::DPadDown, Button::DPadDown),
    (gilrs::Button::DPadLeft, Button::DPadLeft),
    (gilrs::Button::DPadRight, Button::DPadRight),
    (gilrs::Button::LeftTrigger, Button::LeftTrigger),
    (gilrs::Button::RightTrigger, Button::RightTrigger),
    (gilrs::Button::LeftTrigger2, Button::LeftTrigger2),
    (gilrs::Button::RightTrigger2, Button::RightTrigger2),
    (gilrs::Button::LeftThumb, Button::LeftThumb),
    (gilrs::Button::RightThumb, Button::RightThumb),
    (gilrs::Button::Start, Button::Start),
    (gilrs::Button::Select, Button::Select),
    (gilrs::Button::Mode, Button::Mode),
];

/// Gilrs axes SGL reports, and their SGL names.
const AXES: [(gilrs::Axis, Axis); 4] = [
    (gilrs::Axis::LeftStickX, Axis::LeftStickX),
    (gilrs::Axis::LeftStickY, Axis::LeftStickY),
    (gilrs::Axis::RightStickX, Axis::RightStickX),
    (gilrs::Axis::RightStickY, Axis::RightStickY),
];

/// Gilrs analog trigger buttons mapped to SGL trigger axes.
///
/// In `gilrs 0.11`, all platforms (Linux SDL/evdev mappings, Windows `XInput` and
/// WGI, and `wasm32` Web Gamepad API) normalize lower-trigger travel into
/// `EventType::ButtonChanged(Button::LeftTrigger2 | RightTrigger2, 0.0..=1.0, _)`,
/// while also emitting `ButtonPressed`/`ButtonReleased` across the threshold
/// (and `1.0`/`0.0` `ButtonChanged` for digital triggers). `Axis::LeftZ` and
/// `Axis::RightZ` are non-SDL axes unused on Windows and Web and can conflict
/// with trigger button events on Linux, so analog triggers are read solely from
/// `ButtonChanged`.
const TRIGGER_AXES: [(gilrs::Button, Axis); 2] = [
    (gilrs::Button::LeftTrigger2, Axis::LeftTrigger),
    (gilrs::Button::RightTrigger2, Axis::RightTrigger),
];

pub(crate) struct Backend {
    inner: gilrs::Gilrs,
    initial: Vec<Update>,
    /// Pads reported connected and not since disconnected.
    connected: HashSet<GamepadId>,
    /// The effect each pad last played. Dropping one removes it from gilrs,
    /// which stops it.
    #[cfg(not(target_arch = "wasm32"))]
    effects: HashMap<GamepadId, Effect>,
    #[cfg(target_arch = "wasm32")]
    web: crate::web::Rumble,
}
impl Backend {
    pub(crate) fn new() -> Result<Self, String> {
        // Gilrs's default filters add a jitter filter and a dead zone to stick
        // and trigger values; SGL reports them unfiltered and leaves dead
        // zones to the game, so only the D-pad hat-to-button mapping runs.
        // State is updated by hand from the filtered event, as Gilrs does with
        // its defaults: the mapping releases a hat's button only when the
        // state holds the press it returned.
        let inner = gilrs::GilrsBuilder::new()
            .with_default_filters(false)
            .set_update_state(false)
            .build()
            .map_err(|e| e.to_string())?;
        let mut connected = HashSet::new();
        let initial = inner
            .gamepads()
            .filter_map(|(id, pad)| {
                on_connected(&mut connected, GamepadId(id.into()), pad.name().into())
            })
            .collect();
        Ok(Self {
            inner,
            initial,
            connected,
            #[cfg(not(target_arch = "wasm32"))]
            effects: HashMap::new(),
            #[cfg(target_arch = "wasm32")]
            web: crate::web::Rumble::new(),
        })
    }
    /// Append this poll's updates, in event order, to `updates`.
    pub(crate) fn poll(&mut self, updates: &mut Vec<Update>) {
        updates.append(&mut self.initial);
        while let Some(event) = self
            .inner
            .next_event()
            .filter_ev(&axis_dpad_to_button, &mut self.inner)
        {
            self.inner.update(&event);
            let id = GamepadId(event.id.into());
            let event = match event.event {
                gilrs::EventType::Connected => {
                    let name = self.inner.gamepad(event.id).name().into();
                    updates.extend(on_connected(&mut self.connected, id, name));
                    #[cfg(target_arch = "wasm32")]
                    self.web.connected(id);
                    continue;
                }
                gilrs::EventType::Disconnected => {
                    updates.push(on_disconnected(&mut self.connected, id));
                    #[cfg(not(target_arch = "wasm32"))]
                    self.effects.remove(&id);
                    #[cfg(target_arch = "wasm32")]
                    self.web.disconnected(id);
                    continue;
                }
                gilrs::EventType::ButtonPressed(button, _) => {
                    let Some(button) = map_button(button) else {
                        continue;
                    };
                    EventType::ButtonPressed(button)
                }
                gilrs::EventType::ButtonReleased(button, _) => {
                    let Some(button) = map_button(button) else {
                        continue;
                    };
                    EventType::ButtonReleased(button)
                }
                gilrs::EventType::ButtonChanged(button, value, _) => {
                    let Some(event) = map_trigger_change(button, value) else {
                        continue;
                    };
                    event
                }
                gilrs::EventType::AxisChanged(axis, value, _) => {
                    let Some(event) = map_axis_change(axis, value) else {
                        continue;
                    };
                    event
                }
                // Includes events the D-pad mapping dropped.
                _ => continue,
            };
            updates.push(Update::Input(Event { id, event }));
        }
        self.inner.inc();
        #[cfg(target_arch = "wasm32")]
        self.web.learn();
    }

    /// Replace the rumble `id` is playing with `drive`, or stop it. `false`
    /// for a pad that is not connected or has no force feedback.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn set_rumble(&mut self, id: GamepadId, drive: Option<Drive>) -> bool {
        let Some((pad, _)) = self
            .inner
            .gamepads()
            .find(|&(pad, gamepad)| usize::from(pad) == id.0 && gamepad.is_ff_supported())
        else {
            return false;
        };
        // gilrs adds the magnitudes of every effect playing on a pad, so the
        // old one goes before the new one starts.
        self.effects.remove(&id);
        let Some(drive) = drive else {
            return true;
        };
        // gilrs plays in whole ticks and divides by an effect's length, so a
        // rumble shorter than a millisecond still gets one tick. `Repeat::For`
        // stops an effect one tick after its length, and until then gilrs
        // replays it from the start: the silent delay, one tick longer than
        // the rumble, covers that tick.
        let millis = u32::try_from(drive.duration.as_millis()).unwrap_or(u32::MAX);
        let length = Ticks::from_ms(millis.max(1));
        let scheduling = Replay {
            after: Ticks::default(),
            play_for: length,
            with_delay: length + Ticks::from_ms(1),
        };
        let motor = |kind| BaseEffect {
            kind,
            scheduling,
            ..Default::default()
        };
        let Ok(effect) = EffectBuilder::new()
            .add_effect(motor(BaseEffectType::Strong {
                magnitude: motor_magnitude(drive.strong),
            }))
            .add_effect(motor(BaseEffectType::Weak {
                magnitude: motor_magnitude(drive.weak),
            }))
            .gamepads(&[pad])
            .repeat(Repeat::For(length))
            .finish(&mut self.inner)
        else {
            return false;
        };
        let playing = effect.play().is_ok();
        self.effects.insert(id, effect);
        playing
    }

    /// Replace the rumble `id` is playing with `drive`, or stop it. `false`
    /// for a pad that is not connected or has no dual-rumble actuator.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn set_rumble(&mut self, id: GamepadId, drive: Option<Drive>) -> bool {
        self.connected.contains(&id) && self.web.set(id, drive)
    }
}

/// A `0.0..=1.0` magnitude on gilrs's `u16` motor scale.
#[cfg(not(target_arch = "wasm32"))]
fn motor_magnitude(unit: f32) -> u16 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a magnitude in 0.0..=1.0 scales to 0.0..=65535.0"
    )]
    let magnitude = (unit * f32::from(u16::MAX)).round() as u16;
    magnitude
}

/// `Connected` for a pad, or nothing when it is already connected: Windows
/// can report again a pad that was listed at startup. Input already held when
/// a pad connects is not reported until it changes: gilrs starts each pad's
/// cached state empty and reports only later changes.
fn on_connected(connected: &mut HashSet<GamepadId>, id: GamepadId, name: String) -> Option<Update> {
    connected.insert(id).then_some(Update::Connected(id, name))
}

/// `Disconnected` for a pad, which a later `Connected` reports again.
fn on_disconnected(connected: &mut HashSet<GamepadId>, id: GamepadId) -> Update {
    connected.remove(&id);
    Update::Input(Event {
        id,
        event: EventType::Disconnected,
    })
}

fn map_button(button: gilrs::Button) -> Option<Button> {
    BUTTONS
        .iter()
        .find(|(gilrs, _)| *gilrs == button)
        .map(|&(_, button)| button)
}

fn map_trigger_change(button: gilrs::Button, value: f32) -> Option<EventType> {
    TRIGGER_AXES
        .iter()
        .find(|(gilrs, _)| *gilrs == button)
        .map(|&(_, axis)| EventType::AxisChanged(axis, sanitize_trigger(value)))
}

fn map_axis_change(axis: gilrs::Axis, value: f32) -> Option<EventType> {
    AXES.iter()
        .find(|(gilrs, _)| *gilrs == axis)
        .map(|&(_, axis)| EventType::AxisChanged(axis, sanitize_stick(value)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::State;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// #317: a repeated `Connected` for a pad already connected reports
    /// nothing and keeps its held state; after a disconnect it connects again.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_repeated_connected_is_ignored() {
        let mut connected = HashSet::new();
        let mut state = State::default();
        let id = GamepadId(3);
        let press = Update::Input(Event {
            id,
            event: EventType::ButtonPressed(Button::South),
        });
        let apply = |state: &mut State, update: Option<Update>| {
            update.and_then(|update| state.apply(update))
        };

        assert!(apply(&mut state, on_connected(&mut connected, id, "pad".into())).is_some());
        state.apply(press);
        assert!(apply(&mut state, on_connected(&mut connected, id, "pad".into())).is_none());
        assert!(state.pads[&id].is_pressed(Button::South));

        state.apply(on_disconnected(&mut connected, id));
        assert!(apply(&mut state, on_connected(&mut connected, id, "pad".into())).is_some());
        assert!(!state.pads[&id].is_pressed(Button::South));
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn trigger_button_changes_map_to_sanitized_trigger_axes() {
        assert_eq!(
            map_trigger_change(gilrs::Button::LeftTrigger2, 0.35),
            Some(EventType::AxisChanged(Axis::LeftTrigger, 0.35))
        );
        assert_eq!(
            map_trigger_change(gilrs::Button::RightTrigger2, 1.4),
            Some(EventType::AxisChanged(Axis::RightTrigger, 1.0))
        );
        assert_eq!(
            map_trigger_change(gilrs::Button::LeftTrigger2, -0.5),
            Some(EventType::AxisChanged(Axis::LeftTrigger, 0.0))
        );
        assert_eq!(
            map_trigger_change(gilrs::Button::RightTrigger2, f32::NAN),
            Some(EventType::AxisChanged(Axis::RightTrigger, 0.0))
        );
        // Unfiltered: a small travel inside gilrs's default dead zone (0.1)
        // reaches the game as read.
        assert_eq!(
            map_trigger_change(gilrs::Button::LeftTrigger2, 0.05),
            Some(EventType::AxisChanged(Axis::LeftTrigger, 0.05))
        );
        assert_eq!(map_trigger_change(gilrs::Button::LeftTrigger, 1.0), None);
        assert_eq!(map_trigger_change(gilrs::Button::RightTrigger, 1.0), None);
        assert_eq!(map_trigger_change(gilrs::Button::South, 1.0), None);
        assert_eq!(
            map_button(gilrs::Button::LeftTrigger2),
            Some(Button::LeftTrigger2)
        );
        assert_eq!(
            map_button(gilrs::Button::RightTrigger2),
            Some(Button::RightTrigger2)
        );
    }

    /// #998: stick readings reach the game unfiltered (gilrs's default
    /// jitter threshold is 0.01 and its dead zone 0.1) and sanitised to the
    /// stick range; non-stick axes are not reported.
    #[wasm_bindgen_test(unsupported = test)]
    fn stick_axis_changes_map_unfiltered_and_sanitized() {
        for (gilrs, axis) in AXES {
            for value in [0.004, -0.05, 0.5, -1.0, 1.0] {
                assert_eq!(
                    map_axis_change(gilrs, value),
                    Some(EventType::AxisChanged(axis, value))
                );
            }
            for (value, expected) in [(1.5, 1.0), (-1.5, -1.0), (f32::NAN, 0.0), (-0.0, 0.0)] {
                let Some(EventType::AxisChanged(mapped, reported)) = map_axis_change(gilrs, value)
                else {
                    panic!("{gilrs:?} must map");
                };
                assert_eq!(mapped, axis);
                assert_eq!(reported.to_bits(), f32::to_bits(expected), "{value:?}");
            }
        }
        for axis in [
            gilrs::Axis::LeftZ,
            gilrs::Axis::RightZ,
            gilrs::Axis::DPadX,
            gilrs::Axis::DPadY,
            gilrs::Axis::Unknown,
        ] {
            assert_eq!(map_axis_change(axis, 0.5), None);
        }
    }
}
