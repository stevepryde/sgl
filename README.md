# Steve's Game Library (SGL)

A modular Rust game library built for AI coding agents and the people making games with them. Pick the crates you need, keep full ownership of your window, loop, and game logic, and target native GPUs (Metal, Vulkan, DX12) and the browser (WASM + WebGPU) from the same codebase—with no editor, ECS, or scripting runtime in the way.

Want a more complete engine experience—still AI-first, with no editor? Check out [Mycelium Engine](https://github.com/stevepryde/mycelium-engine).

## Rendered with SGL

Watch the 4K **Thalassa Sanctum** showcase on YouTube, or visit the [SGL render showcase](https://sgl.inspiredjourneys.dev) for 4K stills (including Bistro and Sponza), interactive A/B feature comparisons, and capture reports.

[![Thalassa Sanctum — 4K Showcase rendered with SGL3D (Watch on YouTube)](https://sgl.inspiredjourneys.dev/renders/thalassa/2026-12-18/video-poster.jpg)](https://youtu.be/bCcyO-gNvuU)

**Thalassa Sanctum** · [Watch 4K video on YouTube ↗](https://youtu.be/bCcyO-gNvuU) · [Explore the showcase ↗](https://sgl.inspiredjourneys.dev/?scene=thalassa)
Real-time Rust and SGL3D showcase featuring hardware ray tracing, dynamic diffuse GI, world-space and planar reflections, ray-traced shadows, FSR 3.1, open-ocean swells, GPU wave wakes, shallow water caustics, a continuous underwater waterline, volumetric fog fields, spatial audio, and offline HDR multi-sample video capture.

*All renders are unretouched SGL3D captures; see [capture details and scene credits](assets/showcase/README.md).*

## Getting started

The fastest way to use SGL is to point your AI coding agent at it and describe the game you want to build.

1. Give your agent this repository (or its GitHub URL) and tell it to start at [docs/README.md](docs/README.md):

   > Build a 3D/2D Rust game using Steve's Game Library (`https://github.com/stevepryde/sgl`). Read `docs/README.md` first. For 3D choose SGL3D or Velox and use that renderer's guide and examples.

2. Let your agent add the matching SGL crates from crates.io (or a local/Git checkout), copy the closest working example, and build from there.

Want to run a minimal local example yourself first? With [Rust](https://www.rust-lang.org/tools/install) installed:

```sh
git clone https://github.com/stevepryde/sgl.git
cd sgl
cargo run -p sgl-direct-game
```

**Documentation map:**
- **Making a game (for AI agents):** [Building games with SGL](docs/README.md) · [Velox guide and tour](crates/sgl-velox/README.md) · [SGL3D agent guide](crates/sgl-3d/docs/README.md) · [SGL3D features](crates/sgl-3d/docs/features.md) · [SGL3D settings](crates/sgl-3d/docs/settings.md)
- **Working on SGL itself:** [AGENTS.md](AGENTS.md) · [Contributing](CONTRIBUTING.md) · [Specs](specs/README.md)

## Features

- **3D materials, animation & geometry:** glTF 2.0 PBR (clearcoat, anisotropy, iridescence, sheen, transmission, volume, dispersion), skinning, morph targets, spring bones, instancing, GPU culling, mesh LOD, and decals.
- **Lighting, shadows, GI & reflections:** clustered point/spot/rect lights, cascaded and local shadows, contact shadows, hardware ray tracing, ray-traced shadows, dynamic diffuse GI, baked and live reflection probes, planar reflections, sharp and roughness-blurred screen-space reflections, and world-space reflections.
- **Worlds, water & shaders:** procedural atmospheric sky with custom WGSL sky layers, volumetric fog and 3D fog fields, GPU particle pools, open-ocean swells, local wave wakes, shallow water caustics, continuous air-to-water underwater rendering, custom WGSL surface shaders and HDR effects, micro-detail normals, wetness, and object outlines.
- **Image quality & capture:** AMD FSR 3.1 upscaling, native TAA, SMAA, RCAS sharpening, XeGTAO ambient occlusion, depth of field, motion blur, bloom, auto and local exposure, Khronos PBR Neutral / ACES Filmic / AgX tone mapping, colour grading, per-pass GPU timings, and deterministic offline HDR stills and MP4 video capture.
- **2D & UI:** sprite batches, logical canvases, texture atlases, Aseprite sheets, TTF glyph rendering, 2D lighting and shadows, overlays, and immediate-mode HUDs, menus, and tool UI that compose cleanly over 3D scenes.
- **Physics, core & input:** deterministic 2D and 3D kinematic physics (boxes, ramps, balls, capsules, convex hulls, tile/voxel grids, 3D triangle sets, height fields, moving platforms, planar vehicle bumps), fixed-step clocks, client prediction, snapshot interpolation, canonical hashing, seeded RNG, session replay, and cross-platform gamepad input with rumble.
- **Audio & networking:** deterministic 3D spatial audio, binaural HRTF headphone mode, room reverb, mixer buses, occlusion, Doppler, generated PCM and clip regions; opaque-payload UDP, WebSocket, and in-memory transports with multi-lane reliable, unreliable, and latest-state delivery.
- **Native & WebGPU first-class:** native Metal/Vulkan/DX12 and browser WASM + WebGPU share the same Rust API, with async pipeline compilation and browser-offloaded asset decoding.

## Crates

Use the same release or Git revision for all SGL dependencies. The current
crates.io release is `0.22.0`. Velox and the shared shader checker are available from Git until their first release.

| Crate | Purpose |
| --- | --- |
| [sgl-core](crates/sgl-core/README.md) | Fixed-step timing, prediction, replay, canonical hashing, seeded RNG, grids, animation, and math |
| [sgl-physics](crates/sgl-physics/README.md) | Deterministic 2D and 3D kinematic physics, worlds, surfaces, sensors, and planar vehicle bumps |
| [sgl-2d](crates/sgl-2d/README.md) | 2D sprite and canvas rendering, text, lighting, Aseprite sheets, and immediate-mode UI/HUDs |
| [sgl-3d](crates/sgl-3d/README.md) | Caller-driven 3D PBR renderer, lighting, shadows, GI, reflections, water, shaders, and post-FX |
| [sgl-velox](crates/sgl-velox/README.md) | Independent forward 3D renderer with instancing, live irradiance, planar reflections and water |
| [sgl-wgsl](crates/sgl-wgsl/README.md) | CPU-side loop validation for game shaders in both renderers |
| [sgl-post-fx](crates/sgl-post-fx/README.md) | Standalone wgpu SSR and native TAA passes used by SGL3D (derived from DiligentFX) |
| [sgl-audio](crates/sgl-audio/README.md) | Deterministic 3D spatialization, binaural HRTF, reverb, buses, and safe native/Web Audio playback |
| [sgl-input](crates/sgl-input/README.md) | Cross-platform gamepad discovery, events, state, and rumble |
| [sgl-net](crates/sgl-net/README.md) | Opaque-payload UDP, WebSocket, memory, and simulated transports |
| [sgl-capture](crates/sgl-capture/README.md) | Zero-dependency offline fixed-rate MP4 video writer (with optional audio muxing) |
| [sgl-webgpu](crates/sgl-webgpu/README.md) | Browser WebGPU backend for wgpu with async pipeline creation |

## Updates & expectations

SGL prioritises clean design over backwards compatibility. During `0.x`, breaking changes advance the minor version and non-breaking fixes/additions advance the patch version, with agent-ready migration notes in [CHANGELOG.md](CHANGELOG.md).

SGL is public because it builds on open-source engines and libraries—all original authors and licences are preserved in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). It is offered **as is**, with no guarantee of correctness, maintenance, or support. You are welcome to fork it or copy what you need into your own library.

## Credits & licence

SGL's rendering draws on open-source work and research from [AMD FidelityFX](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK), [Wicked Engine](https://github.com/turanszkij/WickedEngine), [DiligentFX](https://github.com/DiligentGraphics/DiligentFX), [Godot](https://github.com/godotengine/godot), [Filament](https://github.com/google/filament), [Bevy](https://github.com/bevyengine/bevy), [Intel XeGTAO](https://github.com/GameTechDev/XeGTAO), [SMAA](https://github.com/iryoku/smaa), and [three.js](https://github.com/mrdoob/three.js). Thank you to their authors and contributors.

First-party code is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). `sgl-post-fx` is [Apache-2.0](crates/sgl-post-fx/LICENSE.txt), and third-party notices live in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). When shipping a game, follow [shipping licence notices](docs/licensing.md) (or start from [DISTRIBUTION_NOTICES.txt](DISTRIBUTION_NOTICES.txt)).
