# SGL input

`sgl-input` provides caller-polled controller events, current button/stick
state and rumble without a renderer or Steam dependency. macOS 11.3+ uses Apple's Game Controller
framework; Windows, Linux and the browser (`wasm32`, the Web Gamepad API) use
Gilrs. Construct one `Gamepads` instance on the window's main thread and poll
it while the event loop runs.

```rust,no_run
use sgl_input::{Gamepads, Button, EventType};
let mut pads = Gamepads::new()?;
// Once per frame, including while the window is unfocused:
for &event in pads.poll() {
    match event.event {
        EventType::ButtonPressed(Button::South) => { /* game action if focused */ }
        EventType::Disconnected => { /* clear that player's held actions */ }
        _ => {}
    }
}
# Ok::<(), String>(())
```

South/East/West/North are face-button positions. Stick values range from `-1.0..=1.0`
with positive Y pointing up. Stick and trigger values are not filtered: on
Windows, Linux and the web, Gilrs's jitter filter and dead zone are off, while on
macOS Apple's Game Controller framework applies its own dead zone, which SGL
cannot turn off. Apply the game's dead zone on every platform. Out-of-range
readings are clamped and non-finite ones read `0.0`. `Axis::LeftTrigger` and
`Axis::RightTrigger` report analog lower-trigger travel in `0.0..=1.0` (`0.0` released, `1.0` fully pressed).
`Button::LeftTrigger`/`Button::RightTrigger` are shoulder buttons;
`Button::LeftTrigger2`/`Button::RightTrigger2` are the lower triggers treated as
digital buttons. Press and
release events preserve taps between polls. `poll` returns a slice that lasts
until the next poll and, once warmed up, allocates nothing; `gamepad(id)` exposes the latest
state and returns `None` after disconnection. On Windows, Linux and the web
(Gilrs), a button held when a pad connects is not reported, and a deflected
stick or held trigger reads 0 until it changes. A browser shows a controller
only once the user has pressed one of its buttons with the page in view. IDs are local to this owner and must be discarded on disconnection; backends
may reuse them for later connections. They are not saved player identities. macOS supports extended-gamepad profiles
and omits optional buttons a device does not provide.

`set_rumble(id, Rumble::new(strong, weak, duration))` shakes a controller's
low-frequency (`strong`) and high-frequency (`weak`) motors, each `0.0..=1.0`,
in place of any rumble it is playing; `Rumble::STOP` stops it. It returns
`false`, doing nothing, for a disconnected controller or one without rumble.
A rumble ends by itself after its duration, capped at `Rumble::MAX_DURATION`
(5 s; send again to go on), on disconnect, and when the owner drops.

```rust,no_run
# use sgl_input::{Gamepads, Rumble};
# use std::time::Duration;
# let mut pads = Gamepads::new()?;
# let id = pads.gamepads().next().map(|(id, _)| id).ok_or("no controller")?;
// After the poll loop: its events borrow `pads`.
let felt = pads.set_rumble(id, Rumble::new(1.0, 0.5, Duration::from_millis(300)));
# Ok::<(), String>(())
```

Rumble uses Core Haptics on macOS (each handle's motor where the controller
offers them, otherwise the stronger magnitude over the whole controller),
Gilrs force feedback on Windows and Linux (in 50 ms steps), and the Gamepad
API's `dual-rumble` vibration actuator in the browser, where the browser
supports one. Trigger motors are not driven. Whether and how strongly to
rumble, and a player's setting to turn it off, are the game's.

On macOS, the owner enables process-local background event delivery so releases
are not lost during focus changes, and the last live owner restores the
previous value on drop. It does not change system preferences.

The game owns player assignment, focus gating, action bindings, deadzones, menu
navigation and release-before-resume behavior. Poll while unfocused to drain
releases/disconnects, but do not dispatch gameplay or menu actions then. Keep
one owner per process: on macOS a controller's callbacks go to the owner that
most recently connected it, so an older owner still alive gets no input from
it, even after the newer owner drops, until the controller reconnects. An owner's drop removes only callbacks it still holds, so replacing an
owner keeps the new one's input even if the new one polled first.

Try `cargo run -p sgl-input-examples --example controllers` with a focused window. The
example prints actual connection/button/stick events, updates its window title, and
rumbles a controller when its South button is pressed.
Device enumeration alone is not evidence that inputs work. Steam Input's native
action API is not implemented; emulated devices still depend on the OS backend.
See [the input contract](../../specs/input.md).

For dependency setup and other SGL building blocks, see
[Building games with SGL](../../docs/README.md). Repository checks and platform
requirements are in [Contributing](../../CONTRIBUTING.md).
