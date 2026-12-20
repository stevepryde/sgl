# Architecture

SGL is a game library a game imports. The game owns the executable,
the loop, the world, and the rules. SGL consolidates reusable implementations
from working games. Native and browser 3D clients choose a Rust/wgpu renderer
by Cargo dependency ([D-255](decisions.md)). Existing 2D games retain their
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
of real SGL3D WebGPU captures and matched feature comparisons, deployed via the
root `deploy.yml` to Cloudflare Workers Static Assets. Site source, scene
metadata, and attribution live in Git while rendered media stay on Cloudflare
and in ignored local capture directories; the site switches captured images and
does not alter the library's composition boundary.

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
   - [`sgl-velox`](velox.md) — an independent forward renderer for instanced
     scenes, with live indirect light, planar reflections, water and local
     exposure at native resolution
   - [`sgl-wgsl`](../crates/sgl-wgsl/README.md) — the counted-loop check
     for game-authored WGSL in both renderers. It operates on Naga modules
     without a GPU, backend or renderer dependency.
   - `sgl-post-fx` — SGL's wgpu post-processing effects (screen-space
     reflections, temporal anti-aliasing, and shared post-effect context)
     derived from DiligentFX and evolving under [RD-2](sgl3d.md#rendering-development);
     knows nothing of SGL3D, which owns scene and frame integration
     ([package guide](../crates/sgl-post-fx/README.md))
   - `sgl-webgpu` — SGL's WebGPU backend for wgpu in the browser, ported from
     wgpu's own and plugged in through wgpu's custom-backend interface. A
     browser game creates its `wgpu::Instance` from it; everything after is
     wgpu's API. It is where SGL adds WebGPU calls wgpu does not expose yet,
     such as the asynchronous pipeline creation SGL3D's compile jobs use.
     Empty on native.
   - `sgl-2d` — assets, immediate UI, and a caller-driven logical-canvas wgpu
     renderer
   - `sgl-audio` — deterministic 3D spatialization (zero-dependency core) and
     click-free audio playback, stereo-panned or binaural (measured HRTFs),
     on native (`rodio`), browser (Web Audio), and headless targets, with
     mixer buses, per-voice pitch,
     start phase, low-pass muffling and reverb send, one shared Freeverb room
     reverb (run live natively, rendered to a `ConvolverNode` impulse response
     in browsers), and a transparent master peak limiter
     ([package guide](../crates/sgl-audio/README.md)).
     Games may register encoded audio or generated mono/stereo PCM as named
     clips and play whole clips or bounded regions through the same voices.
     Games own synthesis, sound selection, variation, layering and trigger
     timing. Headless operation retains clip metadata and deterministic mixing
     without decoding or playing audio ([D-245](decisions.md)).
   - `sgl-input` — controller discovery, normalized events/state and rumble, independent
     of rendering; games retain focus, assignment and binding policy
   - `sgl-net` — opaque UDP, WebSocket, in-memory, and simulated transports
   - `sgl-physics` — kinematic physics for 2D and 3D: box bodies, worlds the
     game answers (tile and voxel grids among them), queries and a mover; no
     rigid bodies ([physics](physics.md))
   - `sgl-core` — deterministic grid, hash, time, animation, prediction,
     session replay, math, and RNG helpers
   - `sgl-capture` — zero-dependency offline fixed-rate video writer
     (`VideoWriter` via `ffmpeg` natively, optionally muxing a supplied WAV
     as AAC for the duration of the video, with shared config/error types on
     `wasm32`)
4. Native client, browser client, and headless server are all valid consumers.
   A server must be able to depend on `sgl-net`, `sgl-core`, `sgl-physics`, and
   `sgl-audio` (`--no-default-features` / headless) without wgpu or winit.
   Neither 3D renderer requires the other, `winit`, input handling, `sgl-net`,
   or a game crate. Their wgpu backends may depend on platform graphics
   libraries. Both build for `wasm32-unknown-unknown` and run in the browser on
   `sgl-webgpu` ([D-20](decisions.md), [D-75](decisions.md)).
5. Extract from working game code. Prefer one good implementation over four
   variants. Helpers take the game's tick rate, canvas size, wire identity,
   and types as parameters rather than baking one game's constants.
6. Render hot paths do not allocate in steady state ([D-144](decisions.md)).
   Once warmed up at a resolution, feature set and high-water mark, per-frame
   rendering across `sgl-3d`, `sgl-velox`, `sgl-post-fx`, `sgl-2d` (including `TextRenderer`
   and `Ui`) and `sgl-webgpu` performs zero SGL-side CPU heap allocations and
   zero GPU resource or bind-group creations. Reuse struct-owned scratch
   buffers (`.clear()`), stack arrays and cached bind groups; grow only at
   high-water marks or cold transitions, and release replaced GPU views on
   resize or feature disable.

For 3D contracts, see [SGL3D](sgl3d.md), [SGL3D architecture](sgl3d-architecture.md)
and [Velox](velox.md). Each owns its settings, scene representation and frame
API. The game owns any build features that select a renderer.

## Shared patterns

These recurring game patterns are consolidated across the workspace crates
above while keeping game policy separate:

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
