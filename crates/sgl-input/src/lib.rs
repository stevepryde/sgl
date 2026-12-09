//! Caller-polled controller input. Games own the window/event loop, focus,
//! bindings, active-player selection and menu behavior.
//!
//! Construct and poll on the window's main thread. macOS uses Apple's Game
//! Controller framework; other targets use Gilrs. Rumble goes through Core
//! Haptics on macOS, Gilrs force feedback on Windows and Linux, and the
//! Gamepad API's vibration actuator in the browser. See the `controllers`
//! example.
use std::collections::BTreeMap;
use std::time::Duration;

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod macos;
#[cfg(target_os = "macos")]
use macos::Backend;
#[cfg(not(target_os = "macos"))]
mod portable;
#[cfg(not(target_os = "macos"))]
use portable::Backend;
#[cfg(target_arch = "wasm32")]
mod web;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GamepadId(pub(crate) usize);

/// Face buttons are named by position: South is Xbox A / `PlayStation` Cross.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Button {
    South,
    East,
    West,
    North,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
    LeftTrigger,
    RightTrigger,
    LeftTrigger2,
    RightTrigger2,
    LeftThumb,
    RightThumb,
    Select,
    Start,
    Mode,
}

/// Controller axes.
///
/// Stick axes (`LeftStickX`, `LeftStickY`, `RightStickX`, `RightStickY`) range
/// from `-1.0..=1.0` with positive Y always pointing up. Trigger axes
/// (`LeftTrigger`, `RightTrigger`) range from `0.0..=1.0`, where `0.0` is
/// released and `1.0` is fully pressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    LeftStickX,
    LeftStickY,
    RightStickX,
    RightStickY,
    LeftTrigger,
    RightTrigger,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EventType {
    Connected,
    Disconnected,
    ButtonPressed(Button),
    ButtonReleased(Button),
    AxisChanged(Axis, f32),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub id: GamepadId,
    pub event: EventType,
}

#[derive(Debug)]
pub struct Gamepad {
    name: String,
    /// Held buttons, one bit per `Button` variant (`1 << button as u32`).
    pressed: u32,
    /// Latest value per `Axis` variant (`axis as usize`), `0.0` until reported.
    axes: [f32; 6],
}
impl Gamepad {
    fn new(name: String) -> Self {
        Self {
            name,
            pressed: 0,
            axes: [0.0; 6],
        }
    }
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub fn is_pressed(&self, button: Button) -> bool {
        self.pressed & button_bit(button) != 0
    }
    #[must_use]
    pub fn value(&self, axis: Axis) -> f32 {
        self.axes[axis as usize]
    }
}

/// A dual-motor rumble for [`Gamepads::set_rumble`].
///
/// `strong` drives the low-frequency motor (the left handle on most
/// controllers) and `weak` the high-frequency one (the right handle), each
/// `0.0..=1.0`: out-of-range magnitudes clamp and non-finite ones read `0.0`.
/// A zero duration, or both magnitudes at `0.0`, stops the rumble. A duration
/// above [`Rumble::MAX_DURATION`] plays for that long; send it again to go on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rumble {
    pub strong: f32,
    pub weak: f32,
    pub duration: Duration,
}
impl Rumble {
    /// Stops a controller's rumble.
    pub const STOP: Self = Self::new(0.0, 0.0, Duration::ZERO);
    /// The longest one rumble plays, so a game that stalls cannot leave a
    /// controller shaking.
    pub const MAX_DURATION: Duration = Duration::from_secs(5);

    #[must_use]
    pub const fn new(strong: f32, weak: f32, duration: Duration) -> Self {
        Self {
            strong,
            weak,
            duration,
        }
    }

    /// What a backend plays, or `None` to stop.
    fn drive(self) -> Option<Drive> {
        let drive = Drive {
            strong: sanitize_trigger(self.strong),
            weak: sanitize_trigger(self.weak),
            duration: self.duration.min(Self::MAX_DURATION),
        };
        (!drive.duration.is_zero() && (drive.strong > 0.0 || drive.weak > 0.0)).then_some(drive)
    }
}

/// A rumble to play: magnitudes in `0.0..=1.0` with at least one above zero,
/// for a duration above zero and at most [`Rumble::MAX_DURATION`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Drive {
    pub(crate) strong: f32,
    pub(crate) weak: f32,
    pub(crate) duration: Duration,
}

fn button_bit(button: Button) -> u32 {
    1 << button as u32
}

pub(crate) enum Update {
    Connected(GamepadId, String),
    Input(Event),
}

/// Clamp stick readings to `-1.0..=1.0`, replacing non-finite values and
/// `-0.0` with `0.0` (centred).
pub(crate) fn sanitize_stick(value: f32) -> f32 {
    if value.is_finite() {
        let clamped = value.clamp(-1.0, 1.0);
        if clamped == 0.0 { 0.0 } else { clamped }
    } else {
        0.0
    }
}

/// Clamp analog trigger readings (and rumble magnitudes) to `0.0..=1.0`,
/// replacing non-finite values with `0.0` (released).
pub(crate) fn sanitize_trigger(value: f32) -> f32 {
    if value.is_finite() {
        let clamped = value.clamp(0.0, 1.0);
        if clamped == 0.0 { 0.0 } else { clamped }
    } else {
        0.0
    }
}

#[derive(Default)]
struct State {
    pads: BTreeMap<GamepadId, Gamepad>,
}
impl State {
    fn apply(&mut self, update: Update) -> Option<Event> {
        let event = match update {
            Update::Connected(id, name) => {
                self.pads.insert(id, Gamepad::new(name));
                return Some(Event {
                    id,
                    event: EventType::Connected,
                });
            }
            Update::Input(event) => event,
        };
        if event.event == EventType::Disconnected {
            self.pads.remove(&event.id)?;
        } else {
            // Callbacks already in flight for a removed controller are ignored.
            let pad = self.pads.get_mut(&event.id)?;
            match event.event {
                EventType::ButtonPressed(button) => {
                    // A press of a held button (the seeded state and the
                    // handler both reporting one press on macOS) is dropped.
                    if pad.is_pressed(button) {
                        return None;
                    }
                    pad.pressed |= button_bit(button);
                }
                EventType::ButtonReleased(button) => {
                    // A release with no reported press (held when the pad
                    // connected on Gilrs) never reaches the game unmatched.
                    if !pad.is_pressed(button) {
                        return None;
                    }
                    pad.pressed &= !button_bit(button);
                }
                EventType::AxisChanged(axis, value) => {
                    pad.axes[axis as usize] = value;
                }
                _ => {}
            }
        }
        Some(event)
    }

    /// One poll's events: `updates`, drained in order, become the events the
    /// game sees. Both buffers keep their storage for the next poll.
    fn drain(&mut self, updates: &mut Vec<Update>, events: &mut Vec<Event>) {
        events.clear();
        events.extend(updates.drain(..).filter_map(|update| self.apply(update)));
    }
}

pub struct Gamepads {
    backend: Backend,
    state: State,
    /// Reused by every poll, so a warmed-up poll allocates nothing.
    updates: Vec<Update>,
    events: Vec<Event>,
}
impl Gamepads {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            backend: Backend::new()?,
            state: State::default(),
            updates: Vec::new(),
            events: Vec::new(),
        })
    }
    /// Drain ordered events and update current state. Poll even while unfocused
    /// so disconnects/releases are consumed; gate game actions on window focus.
    /// Press/release pairs remain in the event list even within a single poll.
    /// The slice is valid until the next poll, which reuses its storage.
    pub fn poll(&mut self) -> &[Event] {
        self.backend.poll(&mut self.updates);
        self.state.drain(&mut self.updates, &mut self.events);
        &self.events
    }
    /// Play `rumble` on a connected controller in place of any rumble it is
    /// playing, or stop it with [`Rumble::STOP`]. Returns `false`, doing
    /// nothing, when `id` is not connected or the controller or platform has
    /// no rumble. A rumble ends by itself after its duration, when its
    /// controller disconnects, and when this owner drops.
    pub fn set_rumble(&mut self, id: GamepadId, rumble: Rumble) -> bool {
        self.state.pads.contains_key(&id) && self.backend.set_rumble(id, rumble.drive())
    }
    #[must_use]
    pub fn gamepad(&self, id: GamepadId) -> Option<&Gamepad> {
        self.state.pads.get(&id)
    }
    pub fn gamepads(&self) -> impl Iterator<Item = (GamepadId, &Gamepad)> {
        self.state.pads.iter().map(|(&id, pad)| (id, pad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quick_taps_survive_polling_and_disconnect_clears_held_state() {
        let mut state = State::default();
        let id = GamepadId(0);
        state.apply(Update::Connected(id, "pad".into()));
        let events: Vec<_> = [
            EventType::ButtonPressed(Button::South),
            EventType::ButtonReleased(Button::South),
        ]
        .into_iter()
        .filter_map(|event| state.apply(Update::Input(Event { id, event })))
        .collect();
        assert_eq!(
            events.len(),
            2,
            "a complete tap between frames must remain actionable"
        );
        assert!(!state.pads[&id].is_pressed(Button::South));
        state.apply(Update::Input(Event {
            id,
            event: EventType::ButtonPressed(Button::DPadLeft),
        }));
        assert!(state.pads[&id].is_pressed(Button::DPadLeft));
        state.apply(Update::Input(Event {
            id,
            event: EventType::Disconnected,
        }));
        assert!(state.pads.is_empty());
        assert!(
            state
                .apply(Update::Input(Event {
                    id,
                    event: EventType::ButtonPressed(Button::South)
                }))
                .is_none()
        );
        let new_id = GamepadId(1);
        state.apply(Update::Connected(new_id, "pad".into()));
        assert!(!state.pads[&new_id].is_pressed(Button::DPadLeft));
    }

    /// #1069: once a poll has sized them, the update and event buffers keep
    /// their storage through later polls, busy or idle, and a tap between
    /// polls is still two events, with nothing left over from the poll before.
    #[test]
    fn a_warmed_poll_reuses_its_buffers_and_keeps_taps() {
        let mut state = State::default();
        let id = GamepadId(0);
        let (mut updates, mut events) = (Vec::new(), Vec::new());
        let tap = [
            EventType::ButtonPressed(Button::South),
            EventType::ButtonReleased(Button::South),
        ]
        .map(|event| Event { id, event });
        let queue_tap = |updates: &mut Vec<Update>| updates.extend(tap.map(Update::Input));

        updates.push(Update::Connected(id, "pad".into()));
        queue_tap(&mut updates);
        state.drain(&mut updates, &mut events);
        assert_eq!(events.len(), 3);
        let storage = |updates: &Vec<Update>, events: &Vec<Event>| {
            (
                updates.as_ptr(),
                updates.capacity(),
                events.as_ptr(),
                events.capacity(),
            )
        };
        let warmed = storage(&updates, &events);

        for _ in 0..8 {
            queue_tap(&mut updates);
            state.drain(&mut updates, &mut events);
            assert_eq!(events, tap);
            assert_eq!(storage(&updates, &events), warmed);

            state.drain(&mut updates, &mut events);
            assert!(events.is_empty());
            assert_eq!(storage(&updates, &events), warmed);
        }
        assert!(!state.pads[&id].is_pressed(Button::South));
    }

    /// #317: a release with no reported press (a button held when the pad
    /// connected) yields no event and changes no state; a matched release
    /// still reports.
    #[test]
    fn an_unmatched_release_is_dropped() {
        let mut state = State::default();
        let id = GamepadId(0);
        state.apply(Update::Connected(id, "pad".into()));
        state.apply(Update::Input(Event {
            id,
            event: EventType::ButtonPressed(Button::East),
        }));
        let release = |button| {
            Update::Input(Event {
                id,
                event: EventType::ButtonReleased(button),
            })
        };
        assert!(state.apply(release(Button::South)).is_none());
        assert!(state.pads[&id].is_pressed(Button::East));
        assert!(!state.pads[&id].is_pressed(Button::South));
        assert!(state.apply(release(Button::East)).is_some());
        assert!(!state.pads[&id].is_pressed(Button::East));
    }

    /// #531: a press reported twice without a release in between (macOS
    /// seeding held state as its handler fires) reaches the game once, so
    /// presses and releases stay paired (specs/input.md).
    #[test]
    fn a_repeated_press_is_reported_once() {
        let mut state = State::default();
        let id = GamepadId(0);
        state.apply(Update::Connected(id, "pad".into()));
        let events: Vec<_> = [
            EventType::ButtonPressed(Button::South),
            EventType::ButtonPressed(Button::South),
            EventType::ButtonReleased(Button::South),
        ]
        .into_iter()
        .filter_map(|event| state.apply(Update::Input(Event { id, event })))
        .map(|event| event.event)
        .collect();
        assert_eq!(
            events,
            [
                EventType::ButtonPressed(Button::South),
                EventType::ButtonReleased(Button::South),
            ]
        );
        assert!(!state.pads[&id].is_pressed(Button::South));
    }

    #[test]
    fn trigger_axes_default_to_zero_update_and_clear_on_disconnect() {
        let mut state = State::default();
        let id = GamepadId(0);
        state.apply(Update::Connected(id, "pad".into()));
        assert_eq!(
            state.pads[&id].value(Axis::LeftTrigger).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            state.pads[&id].value(Axis::RightTrigger).to_bits(),
            0.0_f32.to_bits()
        );

        let events: Vec<_> = [
            EventType::AxisChanged(Axis::LeftTrigger, 0.25),
            EventType::AxisChanged(Axis::RightTrigger, 0.75),
            EventType::ButtonPressed(Button::LeftTrigger2),
            EventType::AxisChanged(Axis::LeftTrigger, 1.0),
        ]
        .into_iter()
        .filter_map(|event| state.apply(Update::Input(Event { id, event })))
        .map(|event| event.event)
        .collect();
        assert_eq!(
            events,
            [
                EventType::AxisChanged(Axis::LeftTrigger, 0.25),
                EventType::AxisChanged(Axis::RightTrigger, 0.75),
                EventType::ButtonPressed(Button::LeftTrigger2),
                EventType::AxisChanged(Axis::LeftTrigger, 1.0),
            ]
        );
        assert_eq!(
            state.pads[&id].value(Axis::LeftTrigger).to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(
            state.pads[&id].value(Axis::RightTrigger).to_bits(),
            0.75_f32.to_bits()
        );
        assert!(state.pads[&id].is_pressed(Button::LeftTrigger2));
        assert!(!state.pads[&id].is_pressed(Button::RightTrigger2));

        state.apply(Update::Input(Event {
            id,
            event: EventType::Disconnected,
        }));
        assert!(state.pads.is_empty());
        assert!(
            state
                .apply(Update::Input(Event {
                    id,
                    event: EventType::AxisChanged(Axis::LeftTrigger, 0.5),
                }))
                .is_none()
        );

        let new_id = GamepadId(1);
        state.apply(Update::Connected(new_id, "pad".into()));
        assert_eq!(
            state.pads[&new_id].value(Axis::LeftTrigger).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            state.pads[&new_id].value(Axis::RightTrigger).to_bits(),
            0.0_f32.to_bits()
        );
    }

    /// #1070: what a backend is asked to play. Magnitudes clamp to
    /// `0.0..=1.0` and non-finite ones read `0.0`; the duration is capped at
    /// five seconds; a zero duration or no magnitude above zero is a stop.
    #[test]
    fn a_rumble_is_sanitized_and_bounded_before_it_plays() {
        let second = Duration::from_secs(1);
        let played = |strong, weak, duration| {
            Rumble::new(strong, weak, duration)
                .drive()
                .map(|drive| (drive.strong, drive.weak, drive.duration))
        };
        assert_eq!(played(0.75, 0.25, second), Some((0.75, 0.25, second)));
        assert_eq!(played(1.5, -0.5, second), Some((1.0, 0.0, second)));
        assert_eq!(played(f32::NAN, 0.5, second), Some((0.0, 0.5, second)));
        assert_eq!(played(0.5, f32::INFINITY, second), Some((0.5, 0.0, second)));
        assert_eq!(
            played(0.0, f32::MIN_POSITIVE, Duration::from_nanos(1)),
            Some((0.0, f32::MIN_POSITIVE, Duration::from_nanos(1)))
        );
        for long in [Duration::from_secs(6), Duration::MAX] {
            assert_eq!(
                played(1.0, 1.0, long),
                Some((1.0, 1.0, Duration::from_secs(5)))
            );
        }

        assert_eq!(Rumble::STOP.drive(), None);
        assert_eq!(Rumble::default().drive(), None);
        assert_eq!(played(1.0, 1.0, Duration::ZERO), None);
        for (strong, weak) in [
            (0.0, 0.0),
            (-0.0, -1.0),
            (f32::NAN, f32::NAN),
            (f32::NEG_INFINITY, f32::INFINITY),
        ] {
            assert_eq!(played(strong, weak, second), None, "{strong} {weak}");
        }
    }

    const BUTTONS: [Button; 17] = [
        Button::South,
        Button::East,
        Button::West,
        Button::North,
        Button::DPadUp,
        Button::DPadDown,
        Button::DPadLeft,
        Button::DPadRight,
        Button::LeftTrigger,
        Button::RightTrigger,
        Button::LeftTrigger2,
        Button::RightTrigger2,
        Button::LeftThumb,
        Button::RightThumb,
        Button::Select,
        Button::Start,
        Button::Mode,
    ];
    const AXES: [Axis; 6] = [
        Axis::LeftStickX,
        Axis::LeftStickY,
        Axis::RightStickX,
        Axis::RightStickY,
        Axis::LeftTrigger,
        Axis::RightTrigger,
    ];

    /// #998: every button and axis keeps its own held state, so pressing,
    /// releasing or moving one never shows on another.
    #[test]
    fn every_button_and_axis_has_its_own_state() {
        let mut state = State::default();
        let id = GamepadId(0);
        state.apply(Update::Connected(id, "pad".into()));
        let input = |state: &mut State, event| state.apply(Update::Input(Event { id, event }));
        let assert_held = |state: &State, held: &[Button]| {
            for button in BUTTONS {
                assert_eq!(
                    state.pads[&id].is_pressed(button),
                    held.contains(&button),
                    "{button:?} with {held:?} held"
                );
            }
        };

        let mut held = Vec::new();
        for button in BUTTONS {
            assert!(input(&mut state, EventType::ButtonPressed(button)).is_some());
            held.push(button);
            assert_held(&state, &held);
        }
        for button in BUTTONS {
            assert!(input(&mut state, EventType::ButtonReleased(button)).is_some());
            held.retain(|&b| b != button);
            assert_held(&state, &held);
        }

        let value = |i: u8| f32::from(i + 1) / 8.0;
        for (i, axis) in (0..).zip(AXES) {
            assert!(input(&mut state, EventType::AxisChanged(axis, value(i))).is_some());
            for (j, other) in (0..).zip(AXES) {
                let expected = if j <= i { value(j) } else { 0.0 };
                assert_eq!(
                    state.pads[&id].value(other).to_bits(),
                    expected.to_bits(),
                    "{other:?} after setting {axis:?}"
                );
            }
        }
    }

    /// #998: a stick reading is always finite, within `-1.0..=1.0` and never
    /// `-0.0`; in-range readings pass unchanged (no dead zone or
    /// quantisation), out-of-range ones clamp to the nearer end, and
    /// non-finite ones centre. Boundary values, then every 65 521st `f32`
    /// bit pattern (all signs, exponents, subnormals and NaN payloads).
    #[test]
    fn sanitize_stick_keeps_the_stick_range_and_centres_invalid_input() {
        let exact = |input: f32, expected: f32| {
            assert_eq!(
                sanitize_stick(input).to_bits(),
                expected.to_bits(),
                "sanitize_stick({input:?})"
            );
        };
        for value in [
            -1.0,
            -0.5,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            0.004,
            0.05,
            0.5,
            1.0_f32.next_down(),
            1.0,
        ] {
            exact(value, value);
        }
        exact(0.0, 0.0);
        exact(-0.0, 0.0);
        exact(1.0_f32.next_up(), 1.0);
        exact((-1.0_f32).next_down(), -1.0);
        exact(f32::MAX, 1.0);
        exact(f32::MIN, -1.0);
        for value in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            exact(value, 0.0);
        }

        for bits in (0..=u32::MAX).step_by(65_521) {
            let input = f32::from_bits(bits);
            let output = sanitize_stick(input);
            assert!(output.is_finite() && (-1.0..=1.0).contains(&output));
            assert_ne!(output.to_bits(), (-0.0_f32).to_bits(), "{input:?}");
            #[allow(
                clippy::manual_clamp,
                reason = "the oracle spells out the stick range instead of repeating the implementation's clamp"
            )]
            let expected = if !input.is_finite() || input == 0.0 {
                0.0
            } else if input > 1.0 {
                1.0
            } else if input < -1.0 {
                -1.0
            } else {
                input
            };
            assert_eq!(output.to_bits(), expected.to_bits(), "{input:?}");
        }
    }

    #[test]
    fn sanitize_trigger_clamps_and_replaces_non_finite() {
        assert_eq!(sanitize_trigger(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(sanitize_trigger(0.42).to_bits(), 0.42_f32.to_bits());
        assert_eq!(sanitize_trigger(1.0).to_bits(), 1.0_f32.to_bits());
        assert_eq!(sanitize_trigger(-0.25).to_bits(), 0.0_f32.to_bits());
        assert_eq!(sanitize_trigger(1.5).to_bits(), 1.0_f32.to_bits());

        for value in [-0.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(sanitize_trigger(value).to_bits(), 0.0_f32.to_bits());
        }
    }
}
