# Rendering

`sgl-2d` renders through one caller-driven wgpu renderer, `canvas`. It
accepts a game-built `DrawList` and `LightFrame`, renders at a logical
resolution, and adds atlasing, letterboxing, camera transforms, text, shadows,
and lighting.
The game owns winit and decides when to update and draw. Lighting composites
in gamma space by default for Godot parity; `LightingSpace::Linear` is the
opt-in linear contract ([D-8](decisions.md)).

CPU-side texture loading and handles live in `assets`, including
the shared 1×1 white texture that flat quads scale up; overlay primitives
(lines, rect outlines, fills, circles) built from it live in `canvas::overlay`,
and immediate-mode widgets that emit screen-channel draw commands live in `ui`.
Their CPU-side contracts are in [client](client.md).

## Requirements

1. The game creates its window, brings the GPU up with `canvas::Context`
   (surface, adapter, device, configured surface), forwards resize events, and
   calls the renderer from its own redraw path. A failed bring-up returns a
   `RendererInitError` the game can show (`Context::try_new` /
   `try_new_async`); `Context::new` / `new_async` panic with it. Initial and
   resized surface dimensions are capped per axis to the device's maximum
   2D texture dimension; `Context::size` reports that configured size.
   The device is requested with default limits and no optional features
   unless the game supplies the request: `Context::try_new_with` /
   `try_new_with_async` and `Gpu::headless_with` / `headless_with_async`
   call the game's closure with the selected adapter and request the
   `wgpu::DeviceDescriptor` it returns, so one device can serve the canvas
   and another renderer (SGL3D's `graphics_device` helpers give its limits
   and features). A request the adapter refuses is the same
   `RendererInitError::Device` or `GpuError::NoDevice`. A game that
   negotiates its own device wraps it as `Gpu { device, queue }` for the
   offscreen path.
2. The game uploads decoded straight-alpha RGBA8 textures explicitly under
   their asset handles, through `Renderer` or a game-owned
   `canvas::sprite::SpritePass`. Rendering does not load files or decode
   images. Uploading a handle that is already uploaded replaces its pixels.
   A texture can be replaced under its existing handle, so draw data naming
   it draws the new pixels from the next frame without recreating the pass:
   equal dimensions write into its placement and preserve its registered
   normal map, while changed dimensions relocate it (between a shared atlas
   page and a standalone page when the size crosses the atlas limit, reusing
   a standalone page it had to itself) and detach the now-incompatible
   normal map. Replacing a handle used as a
   normal map updates every size-compatible diffuse association and detaches
   each incompatible one. Registering a normal map under a different handle
   for a diffuse that has one replaces it; the same handle again changes
   nothing.
3. A frame supplies game-owned draw and light data at the configured logical
   size. The camera supports translation, zoom, and `Camera::rotation` (matching
   `SpriteInstance::rot`, with `0.0` bit-identical to the unrotated path), and
   may carry a pixels-per-unit / y-up world convention so the game pushes
   world-unit positions and sizes and the renderer applies the pixel seam; the
   default remains y-down logical pixels. `TextRenderer::draw_rotated` rotates a
   text run around a pivot into rotated sprite quads (delegating `0.0` to the
   snapped `draw` path).
4. Pipelines, textures, bind groups, the camera uniform, quad data, instance
   allocation, and CPU scratch buffers (`DrawList::sort`, `TextRenderer`, `Ui`,
   `SpritePass`, `LightPass`) persist across frames ([D-144](decisions.md)):
   once warmed up at a high-water mark of sprites, glyphs, lights and UI
   widgets, steady-state frames perform zero SGL-side CPU heap allocations and
   zero GPU resource or bind-group creations. The instance buffer grows only
   when required, and
   never past the device's `max_buffer_size`: a frame with more instances
   than that holds draws the first that many in draw order (world, then
   screen) and drops the rest. The shadow vertex buffer is also capped by
   `max_buffer_size` and the u32 draw range. Shadow-casting lights share that
   vertex budget in light/occluder order; once a complete edge extrusion does
   not fit, it and subsequent edges are dropped. Retained edges still emit
   complete quads or pentagons, and remaining lights render unshadowed.
5. Adjacent sprites on the same texture page (atlas page or standalone
   texture) and clip share a draw call; shapes and sprites of a 1×1 opaque
   white texture draw without sampling and join the current batch without
   switching pages ([D-173](decisions.md)). `SpritePass::draw_stats` reports
   each channel's draw calls and instances as encoded for the latest
   `prepare`, after culling sprites with unknown textures or clips that
   cover no target pixel. Nearest sampling and premultiplied-alpha blending
   are the current defaults. Pages hold premultiplied texels, so linear
   sampling fades a sprite's edge into transparent texels without a dark
   fringe; under `LightingSpace::Linear` they decode sRGB before filtering,
   so world sprites filter in linear. A sample never reaches past the texels
   an instance's source rect touches. A game-owned `SpritePass` may target
   an sRGB format with its screen channel, which then matches the unorm
   target's opaque bytes.
6. Minimized or transiently unavailable surfaces skip a frame. The renderer
   does not request another redraw or advance game state.
7. The renderer renders and reads back its offscreen scene without a
   window: a `Gpu` (device + queue, which a windowed `Context` derefs to)
   is enough for uploads, `render_scene`, `render_screen`, `encode_screen`,
   `read_scene_async`, `read_scene` and `capture_scene`. Only the swapchain
   blit (`render`, `render_lit`, `blit_scene`, `encode_blit_scene`) needs a
   surface.
   `read_scene_async` is the readback on both platforms; `read_scene`, which
   blocks on it, and `capture_scene`, which writes a file, are native-only.
8. A game may produce the canvas's picture itself (an SGL3D view, its own
   passes) instead of the world channel. It renders into
   `Renderer::scene_view`: `SCENE_FORMAT`, sRGB-encoded values,
   `target_size` pixels, a view that is replaced when `set_target_size`
   changes the size. `Renderer::render_screen` then draws the list's screen
   channel over what the target holds, ignoring the world channel and
   lighting, and `Renderer::blit_scene` letterboxes the target into a
   swapchain frame as `render_lit` does. `encode_screen` and
   `encode_blit_scene` record the same passes into the game's encoder, so
   the picture, the HUD and the blit go to the queue in one submit. `read_scene_async` returns that
   same composed picture, with or without a surface frame. Under
   `LightingSpace::Gamma`, a frame with a white `canvas_modulate` and no lights
   (or an empty world channel) renders in one pass directly on the composited
   target; the world-channel and light targets (albedo, normal, light mask,
   light accumulation, and the `Rgba8Unorm` shadow-mask array, four shadowed
   lights per layer, [D-173](decisions.md)) are allocated at the current target
   size by the first lit frame (or `LightingSpace::Linear` world frame), and
   follow `set_target_size` from then on.

## Acceptance

- `examples/direct-game` implements `ApplicationHandler` itself on native and wasm.
- Repeated frames do not recreate a pipeline, sampler, texture, or window.
- Fixed headless scenes match the committed golden frames in
  `tests/sgl-2d/tests/golden/` in both lighting spaces.
- A renderer-only consumer does not link networking.
