# Architecture

SGL is a game library a game imports. The game owns the executable,
the loop, the world, and the rules. SGL consolidates reusable implementations
from working games. 3D clients, native and in the browser, use Rust/wgpu
through SGL3D, extracted from Hyperdrive. Existing 2D games retain their
caller-driven wgpu path.

## Design audience and origins

AI coding agents are the only authors and maintainers, of SGL and of the
games that consume it and their assets; the owner steers
([D-50](decisions.md)). Nothing assumes a person writes code, authors an
asset, performs a step or holds knowledge the repository does not. Public
boundaries must make ownership, inputs, outputs, and lifecycle explicit. Package guides
and runnable examples must be usable without access to the source games.
[The consumer guide](../docs/README.md) routes agents by task; the root README
introduces the project to people.

The [render showcase](../showcase/README.md) is a static consumer-facing website
with real SGL3D captures and matched feature comparisons. Scenes are selected
from a sidebar; feature cards explain each effect. Slide compares captures with
a directly draggable, keyboard-accessible divider. Toggle changes the feature
on image click and displays its current On/Off state. Source, scene metadata,
and attribution live in this repository; rendered media live on Cloudflare and
in ignored local capture directories. The website switches captured images;
it does not add a renderer or change the library's composition boundary.
The root `deploy.yml` publishes this site through spdeploy and Wrangler with
Workers Static Assets. The `refresh` operation builds the WebGPU example,
captures the authored views through the browser measurement harness, and
assembles the static artifact before publishing. The `deploy` operation reuses
published captures. Library validation and asset preparation run separately.

SGL began by consolidating recurring code from AI-authored games:
elemental_chaos (multiplayer action), shadow-sp (2D platforming), tiny / Kindred
Acre (persistent co-op farming), and torchmates (co-op action adventure).
Hyperdrive supplied the 3D renderer. Their shared patterns informed the
library; their rules, content, and process layouts stay with the games.

## Requirements

1. The game owns composition: window, timing, simulation, content, messages,
   authority, UI layout, and process layout.
2. SGL owns reusable, game-independent pieces extracted from the source games.
   When those games share a pattern, SGL should become the copy they call.
   No kind of reusable piece is excluded in advance: what decides is that
   games can reuse it, and that a game can take it or leave it while owning
   its executable and loop ([D-47](decisions.md)). Reusable in principle is
   enough: a piece does not have to be shared by several games, or extracted
   from more than one, before it belongs here ([D-49](decisions.md)). It is
   built and kept only if a game would plausibly use it and it adds
   something SGL does not already give; one that fails that is declined,
   or removed if it has landed ([D-76](decisions.md)).
3. Each package must own an implemented reusable boundary. New modules appear
   when extracted code needs a home.

   - `sgl-3d` (SGL3D) — retained 3D assets, PBR, lighting, shadows,
     reflections, post-processing, and rendering measurements, on native and
     browser (WebGPU) devices
   - `sgl-post-fx` — SGL's wgpu post-processing effects, including screen-space
     reflections and temporal anti-aliasing derived from DiligentFX; SGL3D
     owns scene and frame integration. Direct `sgl-post-fx` consumers may use
     conventional or reversed depth. SSR retains 32-bit resolved device depth
     for conventional projection and 16-bit for reversed projection, read
     without filtering; changing convention recreates its resources and
     resets history. Its post-effect context reports the latest frame
     description, including output-only size changes, without reallocating
     unchanged render-size depth resources. Its optional TAA
     `MOTION_ADAPTIVE_HISTORY` retains partial history rectification at rest,
     with camera/local-motion recovery holds and jitter-aware depth rejection
     that follows the surface's depth motion (motion input Z and W);
     SGL3D enables it with a 0.88 history stability factor. Other TAA flags
     retain their legacy resolve.
   - `sgl-webgpu` — SGL's WebGPU backend for wgpu in the browser, ported from
     wgpu's own and plugged in through wgpu's custom-backend interface. A
     browser game creates its `wgpu::Instance` from it; everything after is
     wgpu's API. It is where SGL adds WebGPU calls wgpu does not expose yet,
     such as the asynchronous pipeline creation SGL3D's compile jobs use.
     Empty on native.
   - `sgl-2d` — assets, immediate UI, and a caller-driven logical-canvas wgpu
     renderer
   - `sgl-input` — controller discovery and normalized events/state, independent
     of rendering; games retain focus, assignment and binding policy
   - `sgl-net` — opaque UDP, WebSocket, in-memory, and simulated transports
   - `sgl-physics` — kinematic physics for 2D and 3D: box bodies, worlds the
     game answers (tile and voxel grids among them), queries and a mover; no
     rigid bodies ([physics](physics.md))
   - `sgl-core` — deterministic grid, hash, time, animation, math, and RNG
     helpers
4. Native client, browser client, and headless server are all valid consumers.
   A server must be able to depend on `sgl-net`, `sgl-core` and `sgl-physics`
   without wgpu or winit.
   `sgl-3d` must not require `winit`, input handling, `sgl-net`, or a game crate.
   Its wgpu backend may depend on platform graphics libraries. SGL3D and the
   ports it runs build for `wasm32-unknown-unknown` and run in the browser on
   `sgl-webgpu` ([D-20](decisions.md), [D-75](decisions.md)).
5. Extract from working game code. Prefer one good implementation over four
   variants. Helpers take the game's tick rate, canvas size, wire identity,
   and types as parameters rather than baking one game's constants.
6. Render hot paths do not allocate in steady state ([D-144](decisions.md)).
   Once warmed up at a resolution, feature set and high-water mark, per-frame
   rendering across `sgl-3d`, `sgl-post-fx`, `sgl-2d` (including `TextRenderer`
   and `Ui`) and `sgl-webgpu` performs zero SGL-side CPU heap allocations and
   zero GPU resource or bind-group creations. Reuse struct-owned scratch
   buffers (`.clear()`), stack arrays and cached bind groups; grow only at
   high-water marks or cold transitions, and release replaced GPU views on
   resize or feature disable.

For 3D contracts, see [SGL3D](sgl3d.md); for its internal structure,
[SGL3D architecture](sgl3d-architecture.md). For consumer practice, see
[3D development](../docs/3d-development.md). SGL3D is the one 3D renderer, on
native and in the browser.

## Shared patterns

These already exist in the source games. They are the extraction list, not a
frozen SGL API.

- wgpu sprite batch, nearest sampling, persistent GPU resources
- Game-built draw list consumed by the renderer (world and screen channels)
- Logical canvas with letterbox blit to the swapchain
- CPU PNG decode and texture handles; renderer uploads RGBA8
- Texture atlas packing
- Fixed-step accumulator with interpolation alpha
- Client prediction bookkeeping: input history and replay, server input
  queue, snapshot interpolation
- Frame animation from an explicit sheet-frame order and fps
- Camera
- Collision primitives (AABB sweep, tiles, circles and rects)
- 2D lighting and darkness composite
- Immediate-mode UI on the screen draw list
- Glyph and text rendering
- Three delivery classes: reliable ordered and unreliable, each on one of
  four lanes, and latest-state
- Native UDP, browser WebSocket, in-memory duplex, server mux
- Caller-supplied time on transport poll and flush
- Deterministic RNG and canonical hashing
- RON for authored data, postcard for wire payloads

Gameplay, entity layout, maps, items, protocol enums, prediction policy, save
schema, rooms, and screen flow stay in the game. `sgl_core::prediction` keeps
the bookkeeping of prediction; what is predicted, the messages, authority and
when to snap stay the game's (D-95).

## Acceptance

- `examples/direct-game` owns winit and renders without linking `sgl-net`.
- `sgl-net` builds without wgpu or winit.
- Native workspace checks and the WASM lane, SGL3D included, pass.
- SGL3D is consumed through game-supplied geometry, lighting, camera data,
  and settings; it has no dependency on Hyperdrive rules or content.
