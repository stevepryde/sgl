# Controller input

SGL owns reusable controller discovery and normalized events/state. The consuming
game owns composition, its window/event loop, focus policy and action bindings.
This boundary was requested while fixing Detonator Squad's macOS controller path.

1. **Backend.** `sgl-input` must use Apple's Game Controller framework on macOS 11.3+
   and Gilrs on Windows, Linux and the browser (`wasm32`, where Gilrs reads the
   Web Gamepad API). The browser behaves as the other Gilrs targets below, and
   shows a controller only once the user has pressed one of its buttons with
   the page in view. It must not require Steam or rendering. The macOS
   owner must be created/polled/dropped on the main thread, with native callbacks
   removed before their owned elements are released; an owner removes only
   callbacks it still holds, never a newer owner's. It must receive releases
   while unfocused and restore process-local monitoring preferences when the
   last live owner drops, so an owner replaced in place keeps them.
2. **Input.** It must expose face buttons by position, D-pad, shoulders, lower
   triggers as both digital buttons (`Button::LeftTrigger2`/`Button::RightTrigger2`)
   and analog axes (`Axis::LeftTrigger`/`Axis::RightTrigger`), stick clicks,
   menu/options/home when available, and both sticks. Stick axes must use
   `-1.0..=1.0` with positive Y up; trigger axes must use `0.0..=1.0` (`0.0`
   released, `1.0` fully pressed). SGL applies no dead zone or jitter filter
   to sticks or triggers; dead zones are the game's (Apple's framework applies
   its own on macOS). Out-of-range readings clamp to the range and non-finite
   ones read `0.0`. A press and
   release between polls must remain two ordered events even when held state
   ends released. Absent optional controls must not generate invented input.
   `Gamepads::poll` returns its events as a slice valid until the next poll;
   once a poll has seen the connected controllers and a typical burst of
   input, later polls must reuse its buffers and make no heap allocation of
   SGL's own.
3. **Lifecycle.** It must discover controllers already connected and hot-plugged
   after initialization, each with one `Connected` (a repeated report is
   ignored). On macOS the buttons already held, the sticks' positions, and
   non-zero trigger values follow it; on Gilrs targets (Windows, Linux and
   the browser) input already held at connection is not
   reported until it changes (gilrs starts a pad's state empty), and a
   release with no reported press is dropped. A press of a button already
   held is dropped on every target. Input that happened before a
   disconnect must be reported before it. Disconnect must remove their held
   state; late callbacks from that connection must not affect a replacement
   controller. Device names must be display metadata, never identity keys.
4. **Composition.** The game must supply a running window event loop (in the
   browser, a per-frame callback on the page's main thread) and continue
   polling while unfocused. The library must not select a player, trigger game
   actions, change system settings, initialize Steam, or invent game bindings.

Acceptance: use the renderer-free `controllers` example on a focused native
window to exercise actual buttons, both sticks, D-pad and hot-plug. Exercise
press/release-before-poll and disconnect/reconnect state at the shared event
boundary. Validate the consuming game's menu activation, binding capture,
movement, bombs, pause and focus loss. Record hardware/OS limits honestly;
controller discovery and synthetic UI keys alone cannot establish compatibility.
