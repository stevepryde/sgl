# sgl-2d

Caller-driven Rust/wgpu 2D renderer and immediate-mode UI/HUD library for native and browser (`wasm32` + WebGPU) games. Provides sprite batches, a logical-resolution canvas, texture assets, Aseprite sheets, TTF glyph rendering, 2D lighting/shadows, overlays, and widgets. The game owns its window/canvas, event loop, simulation, input translation, and UI layout.

## Modules

| Module | Provides |
| --- | --- |
| [`canvas`](src/canvas.rs) | Logical-resolution scene renderer, world/screen channels, `Camera` (pan/zoom/rotation), lighting, shadows, overlays, letterbox blit, and `SpritePass` |
| [`assets`](src/assets.rs) | CPU texture loading and texture handles |
| [`aseprite`](src/aseprite.rs) | Aseprite JSON sheet metadata loader |
| [`canvas::text`](src/canvas/text.rs) | TTF glyph rasterization (`TextRenderer`, `draw_rotated`, outlines/shadows) |
| [`ui`](src/ui.rs) | Immediate-mode widgets, focus/pointer capture, sliders, numeric scrubbers, popovers, modals |

## Rendering & batching

- **Device setup:** `Context` and `Gpu::headless_async` use `sgl-webgpu` automatically on `wasm32`. Use `Context::try_new_with` / `Gpu::headless_with` (and `_async` variants) to request custom adapter limits/features (e.g., sharing a device with `sgl-3d`), or wrap an existing device as `Gpu { device, queue }`. Swapchain dimensions clamp per axis to the device's max 2D texture dimension (`Context::size()`).
- **Readback:** `Renderer::read_scene_async` works natively and in browsers; blocking `read_scene` and `capture_scene` (PNG) are native-only.
- **Batching & passes:** consecutive z-ordered sprites sharing a texture page and clip merge into one draw call; 1×1 white shapes/UI rects sample no texture page and do not break text/sprite batches. Under default gamma lighting with white `canvas_modulate` and no lights (or empty world channel), rendering takes one pass with no light targets; lit frames add one shadow-mask pass per 4 shadowed lights plus one lighting pass.
- **Shadow buffer limit:** shared across shadowed lights up to `max_buffer_size` / `u32` draw range; occluder edges that do not fit are dropped and lights without retained shadow geometry render unshadowed.

## Assets, Aseprite & text

- **Aseprite keys:** hash-export frame keys read trailing ASCII indices first (stripping an extension only if the key does not end in digits, preserving dotted names like `v1.2 0` or `hero.v2_0`). Indices must cover `0..len` (single-frame exports may omit the index).
- **Glyph atlases:** upload dirty pages returned after `end_frame` to the renderer; re-uploads at the same size patch only changed regions. Opaque unrotated outlines up to 4 target pixels wide rasterize into the glyph's own underlay quad (or one extra quad on overlap); other outlines and shadows draw one quad per copy.

## UI and HUDs

Build immediate-mode controls each frame with stable IDs and game-owned state. Reuse one `UiInput` across frames (lend to `Ui::begin`, clear after the frame) for zero steady-state heap allocations. Gate world input on `Ui::pointer_captured` / keyboard capture.

- **Widget behaviour:** clearable line/password edits keep text and caret clear of the button; numeric fields scrub horizontally (any drag suppresses click-to-type; oversized drafts use scientific notation); sliders jump on press, capture off-rect drags, support step snapping and `Left`/`Right`/`Home`/`End`, and remain focusable when disabled for `tooltip_for`. Open dropdowns and modals block pointer input to `overlay_panel_begin` and ordinary widgets regardless of submission order; equal-z draws preserve push order. See [Tool composition](../../specs/client.md#tool-composition).

### Composing a 2D HUD over SGL3D

Request one shared device with `sgl_3d::graphics_device::device_descriptor` (or `try_new_with_async` on `wasm32`), create the SGL3D `View` with `canvas::blit::SCENE_FORMAT` at `canvas.target_size()`, and record both renderers into one command encoder before a single submit:

```rust,ignore
let mut ctx = Context::try_new_with(window, true, |adapter| {
    sgl_3d::graphics_device::device_descriptor(adapter, wgpu::ExperimentalFeatures::disabled())
})?;
let (w, h) = canvas.target_size();
let mut view = View::new(&renderer, &ctx.device, &ctx.queue, SCENE_FORMAT, [w, h], 1., &settings)?;

// Per frame:
let frame = ctx.acquire();
let mut encoder = ctx.device.create_command_encoder(&Default::default());
renderer.render(&ctx.device, &ctx.queue, &mut encoder, &mut scene, &mut [ViewFrame {
    view: &mut view, input: &input, settings: &settings,
    output: ViewOutput::Texture(canvas.scene_view()), timing: None,
}]);
canvas.encode_screen(&ctx, &mut encoder, &mut hud);
if let Some(frame) = &frame { canvas.encode_blit_scene(&ctx, &mut encoder, frame); }
ctx.queue.submit([encoder.finish()]);
renderer.finish_frame(&mut scene);
if let Some(frame) = frame { frame.present(); }
```

Re-fetch `canvas.scene_view()` after `set_target_size`. Follow the [SGL3D frame lifecycle](../sgl-3d/docs/README.md#a-frame) and [3D integration conventions](../../docs/3d-development.md). Vectors/matrices from `sgl_core::math` and `sgl_3d::glam` interoperate directly.

## Examples, contracts & checks

- Examples: `cargo run -p sgl-direct-game` ([direct-game](../../examples/direct-game/src/main.rs)) · `cargo run -p sgl-2d-examples --example tool_ui` ([tool_ui.rs](../../examples/sgl-2d/examples/tool_ui.rs))
- Contracts: [specs/rendering.md](../../specs/rendering.md) · [specs/client.md](../../specs/client.md) · Consumer setup: [docs/README.md](../../docs/README.md)
- Checks: `cargo test -p sgl-2d -p sgl-2d-tests` ([Contributing](../../CONTRIBUTING.md#validate))
