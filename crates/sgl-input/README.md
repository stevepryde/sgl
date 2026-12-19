# sgl-input

Caller-polled controller discovery, button/stick/trigger events, current state, and rumble with no renderer or Steam dependency. Uses Apple's Game Controller framework on macOS 11.3+ and Gilrs on Windows, Linux, and the browser (`wasm32`, Web Gamepad API).

## Quick start

Create one `Gamepads` owner on the window's main thread and poll once per frame (including while unfocused so releases and disconnects drain cleanly):

```rust,no_run
use std::time::Duration;
use sgl_input::{Button, EventType, Gamepads, Rumble};

let mut pads = Gamepads::new()?;
let mut rumble_target = None;

for &event in pads.poll() {
    match event.event {
        EventType::ButtonPressed(Button::South) => rumble_target = Some(event.id), // gate on window focus
        EventType::Disconnected => { /* clear player held state & discard id */ }
        _ => {}
    }
}
if let Some(id) = rumble_target {
    pads.set_rumble(id, Rumble::new(1.0, 0.5, Duration::from_millis(300)));
}
# Ok::<(), String>(())
```

## Mapping, state & rumble

- **Buttons & axes:** `South`/`East`/`West`/`North` are physical face positions. Sticks report `-1.0..=1.0` (`+Y` up); `Axis::LeftTrigger`/`RightTrigger` report `0.0..=1.0` analog travel (`Button::LeftTrigger`/`RightTrigger` are shoulders; `LeftTrigger2`/`RightTrigger2` are digital lower triggers). Out-of-range values clamp; non-finite values read `0.0`.
- **Dead zones:** Gilrs jitter filter and dead zone are off; macOS applies an OS-level dead zone SGL cannot disable. Apply your game's dead zone on all platforms.
- **Polling & IDs:** `poll()` preserves press/release taps between polls and allocates nothing once warmed; `gamepad(id)` returns current state (`None` after disconnect). IDs are session-local and may be reused after disconnect—discard on `Disconnected` and never persist them as player IDs.
- **Rumble:** `set_rumble(id, Rumble::new(strong, weak, duration))` replaces active rumble (`strong`/`weak` in `0.0..=1.0`, duration capped at `Rumble::MAX_DURATION` = 5 s; `Rumble::STOP` stops it; returns `false` if disconnected or unsupported). Uses Core Haptics on macOS, Gilrs force feedback (50 ms steps) on Windows/Linux, and Web Gamepad `dual-rumble` in browsers; trigger motors are not driven. Stops automatically on expiry, disconnect, or drop.

## Platform notes & ownership

- **Game owns:** player assignment, window focus gating, dead zones, action bindings, rumble toggle, and release-before-resume logic.
- **One owner per process:** on macOS, OS callbacks route to the most recent owner that connected a pad; dropping an owner cleans only its own active callbacks. macOS enables process-local background event delivery so focus changes never drop releases, restoring the prior setting when the last owner drops.
- **Startup & browser quirks:** Gilrs does not report buttons/axes already held at connect until they change; browsers expose a controller only after a button press with the page in view. Steam Input's native action API is not implemented.

## Example & contract

- Run: `cargo run -p sgl-input-examples --example controllers` (with a focused window)
- Contract: [specs/input.md](../../specs/input.md) · Consumer setup: [docs/README.md](../../docs/README.md)
