//! The only FFI boundary. All framework access and callback installation/removal
//! happens on the main thread. Blocks own only a channel sender and input IDs;
//! they never borrow Rust state or dereference the framework's callback pointer.
mod haptics;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::mpsc::{self, Receiver, Sender};

use crate::{
    Axis, Button, Drive, Event, EventType, GamepadId, Update, sanitize_stick, sanitize_trigger,
};
use block2::RcBlock;
use objc2::{MainThreadMarker, rc::Retained, runtime::Bool};
use objc2_game_controller::{
    GCController, GCControllerAxisInput, GCControllerButtonInput, GCDevice, GCExtendedGamepad,
};

type ButtonHandler = RcBlock<dyn Fn(NonNull<GCControllerButtonInput>, f32, Bool)>;
type AxisHandler = RcBlock<dyn Fn(NonNull<GCControllerAxisInput>, f32)>;

/// A connected controller's elements, each with the handler this pad
/// installed on it. Holding the handler keeps its address from being reused
/// while the pad lives, so drop can tell whether an element still holds it.
struct Pad {
    controller: Retained<GCController>,
    buttons: Vec<(Retained<GCControllerButtonInput>, ButtonHandler)>,
    axes: Vec<(Retained<GCControllerAxisInput>, AxisHandler)>,
    triggers: Vec<(Retained<GCControllerButtonInput>, ButtonHandler)>,
    /// Made on the first rumble; dropping them with the pad stops it.
    motors: Option<haptics::Motors>,
}
impl Pad {
    fn new(
        controller: Retained<GCController>,
        profile: &GCExtendedGamepad,
        id: GamepadId,
        sender: &Sender<Update>,
    ) -> Self {
        // SAFETY: Called only by the main-thread Backend with a retained profile.
        // These accessors return retained, typed elements. Optional controls are
        // omitted rather than inventing buttons for devices that lack them.
        let (buttons, axes, triggers) = unsafe {
            let dpad = profile.dpad();
            let left_trigger = profile.leftTrigger();
            let right_trigger = profile.rightTrigger();
            let mut buttons = vec![
                (Button::South, profile.buttonA()),
                (Button::East, profile.buttonB()),
                (Button::West, profile.buttonX()),
                (Button::North, profile.buttonY()),
                (Button::DPadUp, dpad.up()),
                (Button::DPadDown, dpad.down()),
                (Button::DPadLeft, dpad.left()),
                (Button::DPadRight, dpad.right()),
                (Button::LeftTrigger, profile.leftShoulder()),
                (Button::RightTrigger, profile.rightShoulder()),
                (Button::LeftTrigger2, left_trigger.clone()),
                (Button::RightTrigger2, right_trigger.clone()),
                (Button::Start, profile.buttonMenu()),
            ];
            for (button, input) in [
                (Button::Select, profile.buttonOptions()),
                (Button::Mode, profile.buttonHome()),
                (Button::LeftThumb, profile.leftThumbstickButton()),
                (Button::RightThumb, profile.rightThumbstickButton()),
            ] {
                if let Some(input) = input {
                    buttons.push((button, input));
                }
            }
            let left = profile.leftThumbstick();
            let right = profile.rightThumbstick();
            (
                buttons,
                vec![
                    (Axis::LeftStickX, left.xAxis()),
                    (Axis::LeftStickY, left.yAxis()),
                    (Axis::RightStickX, right.xAxis()),
                    (Axis::RightStickY, right.yAxis()),
                ],
                vec![
                    (Axis::LeftTrigger, left_trigger),
                    (Axis::RightTrigger, right_trigger),
                ],
            )
        };
        Self {
            controller,
            buttons: install_button_handlers(buttons, id, sender),
            axes: install_axis_handlers(axes, id, sender),
            triggers: install_trigger_handlers(triggers, id, sender),
            motors: None,
        }
    }

    fn set_rumble(&mut self, drive: Option<Drive>) -> bool {
        if self.motors.is_none() {
            // Stopping a controller that never rumbled needs no engine.
            if drive.is_none() {
                return haptics::Motors::supported(&self.controller);
            }
            self.motors = haptics::Motors::new(&self.controller);
        }
        self.motors.as_mut().is_some_and(|motors| motors.set(drive))
    }
}

fn install_button_handlers(
    buttons: Vec<(Button, Retained<GCControllerButtonInput>)>,
    id: GamepadId,
    sender: &Sender<Update>,
) -> Vec<(Retained<GCControllerButtonInput>, ButtonHandler)> {
    let mut handlers = Vec::with_capacity(buttons.len());
    for (button, input) in buttons {
        let events = sender.clone();
        let handler: ButtonHandler = RcBlock::new(
            move |_: NonNull<GCControllerButtonInput>, _: f32, pressed: Bool| {
                let event = if pressed.as_bool() {
                    EventType::ButtonPressed(button)
                } else {
                    EventType::ButtonReleased(button)
                };
                let _ = events.send(Update::Input(Event { id, event }));
            },
        );
        // SAFETY: The setter copies the block. Captures are owned and valid
        // until the framework drops the copy; its pointer is never dereferenced.
        unsafe {
            input.setPressedChangedHandler(RcBlock::as_ptr(&handler));
        }
        // Seed held input at connection; subsequent changes arrive in order.
        if unsafe { input.isPressed() } {
            let _ = sender.send(Update::Input(Event {
                id,
                event: EventType::ButtonPressed(button),
            }));
        }
        handlers.push((input, handler));
    }
    handlers
}

fn install_axis_handlers(
    axes: Vec<(Axis, Retained<GCControllerAxisInput>)>,
    id: GamepadId,
    sender: &Sender<Update>,
) -> Vec<(Retained<GCControllerAxisInput>, AxisHandler)> {
    let mut handlers = Vec::with_capacity(axes.len());
    for (axis, input) in axes {
        let events = sender.clone();
        let handler: AxisHandler =
            RcBlock::new(move |_: NonNull<GCControllerAxisInput>, value: f32| {
                let _ = events.send(Update::Input(Event {
                    id,
                    event: EventType::AxisChanged(axis, sanitize_stick(value)),
                }));
            });
        // SAFETY: Same copied-block ownership as buttons. Apple's stick Y
        // already points up, matching the public API; do not invert it. The
        // framework applies its own dead zone, which SGL cannot turn off.
        unsafe {
            input.setValueChangedHandler(RcBlock::as_ptr(&handler));
            let _ = sender.send(Update::Input(Event {
                id,
                event: EventType::AxisChanged(axis, sanitize_stick(input.value())),
            }));
        }
        handlers.push((input, handler));
    }
    handlers
}

fn install_trigger_handlers(
    triggers: Vec<(Axis, Retained<GCControllerButtonInput>)>,
    id: GamepadId,
    sender: &Sender<Update>,
) -> Vec<(Retained<GCControllerButtonInput>, ButtonHandler)> {
    let mut handlers = Vec::with_capacity(triggers.len());
    for (axis, input) in triggers {
        let events = sender.clone();
        let handler: ButtonHandler = RcBlock::new(
            move |_: NonNull<GCControllerButtonInput>, value: f32, _: Bool| {
                let _ = events.send(Update::Input(Event {
                    id,
                    event: EventType::AxisChanged(axis, sanitize_trigger(value)),
                }));
            },
        );
        // SAFETY: Same copied-block ownership as buttons. `valueChangedHandler`
        // is independent of `pressedChangedHandler` on `GCControllerButtonInput`,
        // so analog travel and digital `LeftTrigger2`/`RightTrigger2` coexist.
        let initial = unsafe {
            input.setValueChangedHandler(RcBlock::as_ptr(&handler));
            sanitize_trigger(input.value())
        };
        if initial != 0.0 {
            let _ = sender.send(Update::Input(Event {
                id,
                event: EventType::AxisChanged(axis, initial),
            }));
        }
        handlers.push((input, handler));
    }
    handlers
}

impl Drop for Pad {
    fn drop(&mut self) {
        // SAFETY: Backend is main-thread-bound and retains each element. Clear
        // our copied blocks before releasing objects on disconnect or shutdown,
        // but only where the element still holds ours: a heap block's copy is
        // the block itself, so a different pointer is a newer owner's handler,
        // which stays. The getters' pointers are only compared.
        unsafe {
            for (input, handler) in &self.buttons {
                if std::ptr::eq(input.pressedChangedHandler(), RcBlock::as_ptr(handler)) {
                    input.setPressedChangedHandler(std::ptr::null_mut());
                }
            }
            for (input, handler) in &self.axes {
                if std::ptr::eq(input.valueChangedHandler(), RcBlock::as_ptr(handler)) {
                    input.setValueChangedHandler(std::ptr::null_mut());
                }
            }
            for (input, handler) in &self.triggers {
                if std::ptr::eq(input.valueChangedHandler(), RcBlock::as_ptr(handler)) {
                    input.setValueChangedHandler(std::ptr::null_mut());
                }
            }
        }
    }
}

pub(crate) struct Backend {
    _main_thread: MainThreadMarker,
    connections: Connections<Pad>,
    /// The controllers one poll found present; empty between polls, its
    /// storage reused.
    present: Vec<Retained<GCController>>,
    sender: Sender<Update>,
    receiver: Receiver<Update>,
}
impl Backend {
    pub(crate) fn new() -> Result<Self, String> {
        let main_thread =
            MainThreadMarker::new().ok_or("Create gamepad input on the window's main thread")?;
        // SAFETY: Main-thread, process-local framework setting. Keep releases
        // flowing when the window loses focus; the game gates actions, not state.
        BACKGROUND_EVENTS.with(|owners| unsafe {
            owners.acquire(
                || GCController::shouldMonitorBackgroundEvents(),
                |on| GCController::setShouldMonitorBackgroundEvents(on),
            );
        });
        let (sender, receiver) = mpsc::channel();
        Ok(Self {
            _main_thread: main_thread,
            connections: Connections {
                pads: BTreeMap::new(),
                next_id: 0,
            },
            present: Vec::new(),
            sender,
            receiver,
        })
    }
    /// Append this poll's updates, in event order, to `updates`.
    pub(crate) fn poll(&mut self, updates: &mut Vec<Update>) {
        // SAFETY: MainThreadMarker prevents moving this owner to another thread.
        // The returned array and each controller are retained while inspected.
        let array = unsafe { GCController::controllers() };
        self.present
            .extend((0..array.count()).map(|i| array.objectAtIndex(i)));
        let sender = &self.sender;
        self.connections.poll(
            &mut self.present,
            &self.receiver,
            updates,
            |pad, controller| {
                std::ptr::eq(
                    Retained::as_ptr(controller),
                    Retained::as_ptr(&pad.controller),
                )
            },
            |controller, id| {
                // SAFETY: Accessing retained controller properties on the main
                // thread.
                let profile = unsafe { controller.extendedGamepad() }?;
                let name = unsafe { controller.vendorName() }
                    .map_or_else(|| "Controller".into(), |s| s.to_string());
                Some((Pad::new(controller, &profile, id, sender), name))
            },
        );
    }
    /// Replace the rumble `id` is playing with `drive`, or stop it. `false`
    /// for a controller that is not connected or has no haptics.
    pub(crate) fn set_rumble(&mut self, id: GamepadId, drive: Option<Drive>) -> bool {
        self.connections
            .pads
            .get_mut(&id)
            .is_some_and(|pad| pad.set_rumble(drive))
    }
}

/// Connected pads by connection id, and the order one poll reports them in.
/// Generic over the pad and the controller handle so the event order is
/// tested without controller hardware.
struct Connections<P> {
    pads: BTreeMap<GamepadId, P>,
    next_id: usize,
}
impl<P> Connections<P> {
    /// Append one poll's updates in event order. Callbacks already queued
    /// happened before this poll saw any controller missing, so they come
    /// first, then the disconnects, then new connections followed by the state
    /// they seed. Ids are never reused, so a callback that arrives after its
    /// disconnect cannot reach a replacement controller. `present` is left
    /// empty with its storage.
    fn poll<C>(
        &mut self,
        present: &mut Vec<C>,
        receiver: &Receiver<Update>,
        updates: &mut Vec<Update>,
        same: impl Fn(&P, &C) -> bool,
        mut connect: impl FnMut(C, GamepadId) -> Option<(P, String)>,
    ) {
        updates.extend(receiver.try_iter());
        self.pads.retain(|id, pad| {
            let kept = present.iter().any(|controller| same(pad, controller));
            if !kept {
                updates.push(Update::Input(Event {
                    id: *id,
                    event: EventType::Disconnected,
                }));
            }
            kept
        });
        for controller in present.drain(..) {
            if self.pads.values().any(|pad| same(pad, &controller)) {
                continue;
            }
            let id = GamepadId(self.next_id);
            let Some((pad, name)) = connect(controller, id) else {
                continue;
            };
            self.next_id += 1;
            updates.push(Update::Connected(id, name));
            self.pads.insert(id, pad);
        }
        updates.extend(receiver.try_iter());
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.connections.pads.clear();
        // SAFETY: The main-thread-bound owner restores the process-local value
        // only after removing its callbacks, and only as the last owner. No
        // system preference is changed.
        BACKGROUND_EVENTS.with(|owners| unsafe {
            owners.release(|on| GCController::setShouldMonitorBackgroundEvents(on));
        });
    }
}

thread_local! {
    /// Owners are main-thread-bound, so the main thread's count is the
    /// process's.
    static BACKGROUND_EVENTS: BackgroundEvents = const { BackgroundEvents::new() };
}

/// Background event delivery shared by every live owner: the first turns it
/// on and remembers the value it found; the last restores that value. An
/// owner replaced in place (`pads = Gamepads::new()?`) is built before the old
/// one drops, so a per-owner saved value would restore "off" under the live
/// one. Generic over the framework calls so the sequence is tested without it.
struct BackgroundEvents {
    owners: Cell<usize>,
    previous: Cell<bool>,
}
impl BackgroundEvents {
    const fn new() -> Self {
        Self {
            owners: Cell::new(0),
            previous: Cell::new(false),
        }
    }
    fn acquire(&self, read: impl FnOnce() -> bool, set: impl FnOnce(bool)) {
        if self.owners.get() == 0 {
            self.previous.set(read());
            set(true);
        }
        self.owners.set(self.owners.get() + 1);
    }
    fn release(&self, set: impl FnOnce(bool)) {
        let owners = self.owners.get() - 1;
        self.owners.set(owners);
        if owners == 0 {
            set(self.previous.get());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Button, State};

    /// #530: replacing a live owner keeps background delivery on, and the
    /// value found before the first owner returns once none is left (the
    /// README's restore-on-drop promise). `flag` stands in for the
    /// framework's process-wide setting.
    #[test]
    fn replacing_a_live_owner_keeps_background_events_on() {
        let flag = Cell::new(false);
        let owners = BackgroundEvents::new();
        let acquire = || owners.acquire(|| flag.get(), |on| flag.set(on));
        let release = || owners.release(|on| flag.set(on));

        acquire();
        assert!(flag.get());
        // `pads = Gamepads::new()?`: the new owner exists before the old drops.
        acquire();
        release();
        assert!(flag.get(), "the live owner keeps background events");
        release();
        assert!(!flag.get(), "the last owner restores the original value");

        // A value the game had already turned on stays on afterwards.
        flag.set(true);
        acquire();
        release();
        assert!(flag.get());
    }

    /// `Backend` and `Gamepads` polling over plain tokens for controllers and
    /// pads: the real connection order, event boundary and poll buffers.
    struct Polled {
        connections: Connections<u32>,
        state: State,
        sender: Sender<Update>,
        receiver: Receiver<Update>,
        present: Vec<u32>,
        updates: Vec<Update>,
        events: Vec<Event>,
    }
    impl Polled {
        fn new() -> Self {
            let (sender, receiver) = mpsc::channel();
            Self {
                connections: Connections {
                    pads: BTreeMap::new(),
                    next_id: 0,
                },
                state: State::default(),
                sender,
                receiver,
                present: Vec::new(),
                updates: Vec::new(),
                events: Vec::new(),
            }
        }
        fn send(&self, id: GamepadId, event: EventType) {
            self.sender
                .send(Update::Input(Event { id, event }))
                .unwrap();
        }
        fn poll(&mut self, present: &[u32]) -> &[Event] {
            self.present.extend_from_slice(present);
            self.connections.poll(
                &mut self.present,
                &self.receiver,
                &mut self.updates,
                |pad, controller| pad == controller,
                |controller, _| Some((controller, "pad".into())),
            );
            self.state.drain(&mut self.updates, &mut self.events);
            &self.events
        }
        fn storage(&self) -> [(usize, usize); 3] {
            [
                (self.present.as_ptr().addr(), self.present.capacity()),
                (self.updates.as_ptr().addr(), self.updates.capacity()),
                (self.events.as_ptr().addr(), self.events.capacity()),
            ]
        }
    }

    /// #302: a press and release queued before an unplug are reported before
    /// its disconnect, and a callback from the old connection that arrives
    /// after it does not touch the replacement controller.
    #[test]
    fn input_queued_before_an_unplug_precedes_its_disconnect() {
        let mut polled = Polled::new();
        let mut reported = Vec::new();
        let (old, new) = (GamepadId(0), GamepadId(1));

        reported.extend_from_slice(polled.poll(&[1]));
        polled.send(old, EventType::ButtonPressed(Button::South));
        polled.send(old, EventType::ButtonReleased(Button::South));
        // Unplugged and replaced before the next poll.
        reported.extend_from_slice(polled.poll(&[2]));
        // A late callback from the unplugged connection.
        polled.send(old, EventType::ButtonPressed(Button::South));
        reported.extend_from_slice(polled.poll(&[2]));

        let event = |id, event| Event { id, event };
        assert_eq!(
            reported,
            [
                event(old, EventType::Connected),
                event(old, EventType::ButtonPressed(Button::South)),
                event(old, EventType::ButtonReleased(Button::South)),
                event(old, EventType::Disconnected),
                event(new, EventType::Connected),
            ]
        );
        assert!(!polled.state.pads[&new].is_pressed(Button::South));
    }

    /// #1069: with two controllers connected and a poll's worth of input
    /// seen, later polls (idle, or carrying the same amount of input) keep
    /// the controller, update and event buffers' storage, and each returns
    /// only its own events.
    #[test]
    fn a_warmed_poll_reuses_its_buffers() {
        let mut polled = Polled::new();
        let pads = [GamepadId(0), GamepadId(1)];
        let tap = |polled: &Polled| {
            for id in pads {
                polled.send(id, EventType::ButtonPressed(Button::South));
                polled.send(id, EventType::ButtonReleased(Button::South));
            }
        };

        assert_eq!(polled.poll(&[1, 2]).len(), 2);
        tap(&polled);
        assert_eq!(polled.poll(&[1, 2]).len(), 4);
        let warmed = polled.storage();

        for _ in 0..8 {
            assert!(polled.poll(&[1, 2]).is_empty());
            assert_eq!(polled.storage(), warmed);
            tap(&polled);
            assert_eq!(polled.poll(&[1, 2]).len(), 4);
            assert_eq!(polled.storage(), warmed);
        }
    }
}
