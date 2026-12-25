# Building games with SGL (Agent Reference)

Entry point for AI coding agents building or updating a game with SGL. Read the docs matching your SGL version or Git revision, and load only the crate guides and examples you need.

## Task router

| Task | Reference | Starting example / API |
| --- | --- | --- |
| Build a 3D game with SGL3D | [SGL3D agent guide](../crates/sgl-3d/docs/README.md), [3D conventions](3d-development.md) | [offscreen.rs](../examples/sgl-3d/examples/offscreen.rs), [browser_smoke.rs](../examples/sgl-3d/examples/browser_smoke.rs), [loading.rs](../examples/sgl-3d/examples/loading.rs) |
| Build a 3D game with Velox | [Velox guide](../crates/sgl-velox/README.md) | [Offscreen](../examples/sgl-velox/examples/velox_offscreen.rs), [WebGPU](../examples/sgl-velox/examples/velox_browser.rs), [Thalassa](../examples/sgl-velox/README.md) |
| Build and train a playable biped | [Character recipe](../crates/sgl-3d/docs/character-recipe.md) | [Manifest](../scripts/motion_compiler/example_biped_manifest.json), [player controller](../examples/sgl-3d/examples/generated_biped.rs) |
| Player movement, actions, foot placement and gestures | [Character motion](../crates/sgl-3d/docs/motion.md) | [Playable motion test](../tests/sgl-3d/fixtures/character/README.md), `animation::CharacterAnimator` |
| Lit toon materials | [Two-band lighting](../crates/sgl-3d/README.md#lit-toon-materials) | [outline.rs](../examples/sgl-3d/examples/outline.rs), `ToonShading` |
| Custom 3D shaders (water, wind, glass), GPU inputs, ocean, wakes, caustics, underwater | [sgl-3d README](../crates/sgl-3d/README.md#programmable-surfaces), [SGL3D guide](../crates/sgl-3d/docs/README.md#a-mirror-or-a-water-plane) | [water.rs](../examples/sgl-3d/examples/water.rs), [shaders.rs](../examples/sgl-3d/examples/shaders.rs), [volumes.rs](../examples/sgl-3d/examples/volumes.rs) |
| Custom sky layers, HDR post effects, object outlines, GPU particles | [sgl-3d README](../crates/sgl-3d/README.md#sky-layers), [features.md](../crates/sgl-3d/docs/features.md#gpu-particles) | [hdr_effect.rs](../examples/sgl-3d/examples/hdr_effect.rs), [outline.rs](../examples/sgl-3d/examples/outline.rs), [sprites.rs](../examples/sgl-3d/examples/sprites.rs) |
| Check normal-map green-up convention | [Steering](../crates/sgl-3d/docs/README.md#steering) | [normal_convention.rs](../examples/sgl-3d/examples/normal_convention.rs) |
| Build a 2D game or HUD / menu / tool UI over 3D | [sgl-2d](../crates/sgl-2d/README.md), [UI & HUDs](../crates/sgl-2d/README.md#ui-and-huds) | [direct-game](../examples/direct-game/src/main.rs), [tool_ui.rs](../examples/sgl-2d/examples/tool_ui.rs) |
| Fixed-step clock, deterministic RNG/hashing, prediction, replay | [sgl-core](../crates/sgl-core/README.md) | [`src/lib.rs`](../crates/sgl-core/src/lib.rs), [`src/prediction.rs`](../crates/sgl-core/src/prediction.rs), [`src/replay.rs`](../crates/sgl-core/src/replay.rs) |
| 2D/3D kinematic movement, worlds, surfaces, triggers, planar vehicle bumps | [sgl-physics](../crates/sgl-physics/README.md), [Physics](#physics) | [platformer.rs](../examples/sgl-physics/examples/platformer.rs), [net_mover.rs](../examples/sgl-physics/examples/net_mover.rs) |
| Multiplayer transports (UDP, WebSocket, memory, simulated) | [sgl-net](../crates/sgl-net/README.md) | [`src/lib.rs`](../crates/sgl-net/src/lib.rs) |
| Controller input & rumble | [sgl-input](../crates/sgl-input/README.md) | [controllers.rs](../examples/sgl-input/examples/controllers.rs) |
| 3D spatial / binaural audio, reverb, generated PCM, clip regions | [sgl-audio](../crates/sgl-audio/README.md) | [procedural.rs](../examples/sgl-audio/examples/procedural.rs) |
| Offline HDR stills, fixed-rate MP4 capture, texture readback | [sgl-capture](../crates/sgl-capture/README.md), [Offline capture](../crates/sgl-3d/docs/README.md#offline-stills-and-video) | [video_capture.rs](../examples/sgl-3d/examples/video_capture.rs) |
| Browser WebGPU wgpu backend (`wasm32`) | [sgl-webgpu](../crates/sgl-webgpu/README.md) | [browser_smoke.rs](../examples/sgl-3d/examples/browser_smoke.rs) |
| Standalone GPU post-FX (SSR, native TAA) | [sgl-post-fx](../crates/sgl-post-fx/README.md) | [`crates/sgl-3d/src/view/post_fx.rs`](../crates/sgl-3d/src/view/post_fx.rs) |

## Add SGL to a game

Depend only on the crates your game needs, all pinned to the **same version** (or same Git `rev`), and commit `Cargo.lock`:

```toml
[dependencies]
sgl-core = "0.23.0"
sgl-2d = "0.23.0"

# Browser (wasm32 + WebGPU) games also add:
[target.'cfg(target_arch = "wasm32")'.dependencies]
sgl-webgpu = "0.23.0"
```

Path (`{ path = "../sgl/crates/sgl-core" }`) and Git (`{ git = "https://github.com/stevepryde/sgl.git", rev = "<sha>" }`) dependencies work the same way. There is no umbrella crate or install step; Bun and Playwright are SGL repo tools, not game dependencies.

- **SGL3D mobility.** `Mobility::Moving` only receives dynamic GI. Use `Mobility::MovingStructure` for doors and moving emitters that change indirect light.
- **Browser `wgpu::Instance`:** call `sgl_webgpu::instance(&desc)` on `wasm32` where native calls `wgpu::Instance::default()`.
- **Shared math:** `sgl_core::math`, `sgl_2d`, `sgl_physics`, and `sgl_3d::glam` all re-export the same workspace `glam` types—pass vectors and matrices directly across crates.
- **Headless servers:** use `sgl-core`, `sgl-physics`, `sgl-net`, and `sgl-audio` (`--no-default-features` or `AudioEngine::headless()`) with zero GPU or windowing dependencies.

## Ownership contract

- **Game owns:** executable, window/canvas, event loop, input bindings, clocks, gameplay simulation (Rust), authored data schemas (RON), camera logic, UI layout, protocol, and saves.
- **SGL owns:** GPU/audio/transport resource retention, command encoding, loaders, widgets, and deterministic kernels.
- **Never:** build an engine/ECS wrapper around SGL, advance simulation from the renderer, or duplicate built-in glTF/audio/transport layers. Browser 3D requires WebGPU (WebGL2 is unsupported).

## Physics

`sgl-physics` is **kinematic** (no rigid bodies, forces, or joints): the game supplies velocity/motion inside its fixed step and SGL resolves collisions, slides, ledges, sensors, and queries in 2D and 3D.

- **Use `sgl-physics` (recommended default)** for characters, shooters, platformers, vehicles, and multiplayer: tunable, deterministic across native/WASM, and rollback-friendly. Collide against boxes, ramps, balls, capsules, convex shapes, tile/voxel `CellWorld`s, `TriangleSet`s (built from `CpuMesh` positions/indices), or `HeightField`s—never render meshes on the GPU.
- **Use [Rapier](https://rapier.rs)** (`rapier2d` / `rapier3d`) only when simulated rigid-body physics is central (stacking, destruction, physics puzzles). Its `glam` types interoperate directly; match SGL3D's metres and `-Y` gravity, set `IntegrationParameters::dt = clock.fixed_dt()`, and enable `enhanced-determinism` if cross-target determinism is required.

### Networked prediction pattern

1. Share one pure step function between server and client.
2. Server runs `FixedClock::with_catch_up` + `sgl_core::prediction::InputQueue` per client; client predicts with `Predictor` and reconciles from authoritative `MoverState` snapshots (replaying unacknowledged ticks).
3. Send `MoverState` (postcard-encoded; `MAX_POSTCARD_BYTES` fits 24 3D players per `sgl-net` `MAX_LATEST_STATE_BYTES`) on `Delivery::LatestState`, and tick-stamped inputs on `Delivery::Unreliable(lane)`.
4. Detect desyncs by comparing `sgl_core::hash::digest_of(&state)`. Copy [examples/sgl-physics/net_sim.rs](../examples/sgl-physics/net_sim.rs) and [net_mover.rs](../examples/sgl-physics/examples/net_mover.rs).

## Distributing a game

- **Browser builds:** use `[profile.web]`, `wasm-bindgen --target web` (no `wasm-opt`), ship the full output directory including `snippets/`, and serve `.wasm` with Brotli/gzip ([SGL3D distribution guide](../crates/sgl-3d/docs/README.md#distributing-a-game)).
- **Licence notices:** follow [docs/licensing.md](licensing.md) to generate and ship combined Cargo + SGL + asset notices with every native or browser build, and carry its [game-agent rules](licensing.md#instructions-for-game-agents) into the game's `AGENTS.md`.

## Updating a game

During `0.x`, patch bumps are non-breaking; minor bumps may require game code, data, or settings updates.

1. Note current vs target SGL version (or Git `rev`).
2. Read every intervening entry in [CHANGELOG.md](../CHANGELOG.md) (include `Unreleased` only for unreleased Git revisions).
3. Bump all SGL crate versions (or `rev`) together, apply listed migrations, and check updated crate docs/examples. Regenerate baked specular probes only when a documented input/format change requires it.
4. Build and test on all target platforms (native and/or browser WebGPU); compilation alone does not catch default or visual changes.
5. Refresh shipped [distribution notices](licensing.md) if dependencies, ports, or assets changed.
