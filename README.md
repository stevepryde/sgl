# Steve's Game Library

SGL is a Rust game library built for AI coding agents and the people making
games with them. It gives agents reusable rendering, input, networking, and
simulation building blocks, with explicit contracts and working examples to
build from.

The game owns its loop, world, rules, and content. Choose the crates you need
and compose them in Rust. There is no required editor, ECS, or gameplay
scripting language. Native and browser (WASM + WebGPU) are first-class 3D
targets.

SGL grew out of AI-authored games that kept rebuilding the same internals.
This is the shared library those games now use. The aim is to make it easier
to build your own game—and, if it inspires you, your own library.

## Rendered with SGL

Watch the 48-second **Thalassa Sanctum** showcase video on YouTube or explore
the [SGL render showcase](https://sgl.inspiredjourneys.dev) for 4K stills,
WebGPU captures, feature off/on comparisons, and a draggable split view.

[![Thalassa Sanctum — Real-Time Rust & SGL 0.20 Showcase (Click to watch 4K video on YouTube)](https://sgl.inspiredjourneys.dev/renders/thalassa/2026-12-18/video-poster.jpg)](https://youtu.be/mk3B0wGcJmk)

**Thalassa Sanctum · 4K video & interactive demo** ([Watch on YouTube ↗](https://youtu.be/mk3B0wGcJmk) · [Explore on the showcase ↗](https://sgl.inspiredjourneys.dev/?scene=thalassa) · [Source in sgl-tech ↗](https://github.com/stevepryde/sgl-tech)):
an interactive alien volcanic fjord showcasing hardware ray tracing, High
dynamic GI, world-space and planar reflections, traced shadows, FSR3 Quality,
GPU wave simulation, shallow water caustics, a continuous underwater waterline
(`WaterMedium`), Phillips-spectrum ocean swells, animated volumetric fog fields,
HDR subframe `CaptureSession`, and spatial `sgl-audio`.

[![Bistro: a sunlit cobblestone street, café terrace, and blue scooter rendered with SGL3D](https://sgl.inspiredjourneys.dev/renders/bistro-sunlit-4k.png)](https://sgl.inspiredjourneys.dev/?scene=bistro&feature=gi&view=split)

**Bistro · 3840 × 2160**: detailed PBR materials, diffuse global illumination,
ambient occlusion, and cascaded shadows.

[![Sponza: sunlight across the atrium floor beneath ornate stone arches and colourful curtains rendered with SGL3D](https://sgl.inspiredjourneys.dev/renders/sponza.png)](https://sgl.inspiredjourneys.dev/?scene=sponza&feature=gi&view=split)

**Sponza · 1920 × 1080**: diffuse global illumination, sunlight and shadows,
and an authored local reflection probe for the covered gallery.

Scenes: Thalassa Sanctum ([sgl-tech](https://github.com/stevepryde/sgl-tech)),
Amazon Lumberyard Bistro, and Intel Sponza 2022 with the Curtains add-on.
[Capture details and full credits](assets/showcase/README.md).
Render files are hosted on Cloudflare, outside Git. Scene assets are not distributed.

## Start here

**Building a game with an AI agent?** Point it at
[Building games with SGL](docs/README.md). That guide routes it to the right
crate, contracts, and examples without loading the whole repository into
context. For 3D work, continue with [SGL3D for game agents](crates/sgl-3d/docs/README.md).

**Working on SGL itself?** Start with [AGENTS.md](AGENTS.md) and
[Contributing](CONTRIBUTING.md). The [spec index](specs/README.md) maps each
library boundary to its governing contract.

## Features

- **3D rendering:** glTF PBR materials, skinning and morph targets, instancing,
  mesh LOD, decals, clustered lights, cascaded and local shadows, dynamic
  diffuse GI, baked and live reflection probes, screen-space and software-ray reflections.
- **Image quality:** TAA, SMAA, FSR3 upscaling, XeGTAO ambient occlusion,
  volumetric fog, depth of field, motion blur, bloom, automatic exposure,
  Khronos PBR Neutral,
  ACES Filmic and AgX tone mapping, colour grading, and per-pass GPU timings.
- **2D and UI:** sprite batches, logical canvases, texture atlases, Aseprite
  sheets, glyph rendering, lighting, overlays, and immediate-mode widgets for
  game HUDs, menus, and tools.
- **Simulation, audio, and input:** fixed-step timing, deterministic hashing and RNG,
  grids, frame animation, kinematic physics for box bodies in 2D and 3D,
  3D spatialized audio playback, and controller events/state.
- **Networking:** reliable-ordered and latest-state delivery over UDP,
  WebSocket, or in-memory transports; simulated networks for repeatable tests.
- **Agent-oriented development:** explicit ownership and lifecycle contracts,
  task-based documentation, runnable examples, and native/WASM/browser checks.

See the [package guides](#crates) for APIs and limits, and the
[SGL3D feature guide](crates/sgl-3d/docs/features.md) for platform differences
and rendering settings.

## Crates

| Crate | Provides |
| --- | --- |
| [sgl-core](crates/sgl-core/README.md) | Fixed-step time, prediction, session replay, grids, hashing, seeded RNG, animation, and math |
| [sgl-capture](crates/sgl-capture/README.md) | Zero-dependency offline fixed-rate video writer (`ffmpeg` MP4 natively; shared config/error types on `wasm32`) |
| [sgl-physics](crates/sgl-physics/README.md) | Kinematic physics in 2D and 3D: box bodies, worlds, queries, and a mover |
| [sgl-net](crates/sgl-net/README.md) | Opaque-payload UDP, WebSocket, memory, and simulated transports |
| [sgl-input](crates/sgl-input/README.md) | Controller discovery, events, held state, and rumble |
| [sgl-2d](crates/sgl-2d/README.md) | Sprite and logical-canvas rendering, assets, text, lighting, and immediate UI; also HUDs over 3D |
| [sgl-audio](crates/sgl-audio/README.md) | Deterministic 3D spatialization and safe stereo-panned audio playback |
| [sgl-3d](crates/sgl-3d/docs/README.md) | PBR scenes, glTF assets, lighting, shadows, reflections, post-processing, and GPU diagnostics |
| [sgl-post-fx](crates/sgl-post-fx/README.md) | GPU post-processing effects used by SGL3D, derived from DiligentFX |
| [sgl-webgpu](crates/sgl-webgpu/README.md) | The browser's WebGPU backend for wgpu: a browser game creates its wgpu instance from it |

SGL is under active development. The library crates are published on crates.io
and share one version. Keep SGL dependencies on the same release or revision and
consult the matching docs when updating. See [dependency setup](docs/README.md#add-sgl-to-a-game).

## Updates and stability

SGL evolves for games maintained by AI coding agents. New releases may require
changes to game code; we prioritize improving the library over preserving old
APIs. Every consumer-facing update carries [changelog and migration notes](CHANGELOG.md)
that agents can follow.

Versions follow semver as Cargo applies it. Depend on SGL with ordinary
requirements such as `sgl-3d = "0.18.0"` and commit `Cargo.lock` (or reference
a full Git commit `rev`). During `0.x` a release that requires game changes
advances the minor version and a patch release never does, so `cargo update`
within a requirement is safe; move to a new minor version deliberately, using
the [agent update workflow](docs/README.md#updating-a-game). A version is
just a version: releases can be small and frequent, and there is no stable
or long-term-support line.

## Try it

With [Rust](https://www.rust-lang.org/tools/install) installed, clone this
repository and run the minimal 2D window example:

```sh
git clone https://github.com/stevepryde/sgl.git
cd sgl
cargo run -p sgl-direct-game
```

Rustup uses the repository's [pinned toolchain](rust-toolchain.toml).
The example draws a sprite with a game-owned window and event loop.
For a richer UI example, run `cargo run -p sgl-2d-examples --example tool_ui`.
For 3D, start with the [offscreen example](examples/sgl-3d/examples/offscreen.rs)
and its [frame guide](crates/sgl-3d/docs/README.md#a-frame).

Repository development also needs Bun, Node.js, the matching wasm-bindgen
CLI, and a GPU for browser checks. [Contributing](CONTRIBUTING.md) covers setup
and which checks to run.

## Why this is public, and what to expect

SGL borrows from and depends on open-source engines and libraries, so its own
source is public too, with their authors credited. Nothing taken from another
project is claimed as SGL's: that code, those techniques and that data remain
their authors' work, under their licences. What is SGL's own, written by AI
coding agents under one person's direction, is the assembly: choosing,
porting and adapting those pieces and joining them into one coherent library.

SGL is offered as is. It makes no guarantee of correctness or of continued
maintenance, and it comes with no support. Use it for your own purposes. You
are encouraged to fork it, or to copy the parts you want into a library of
your own.

## Inspirations and credits

SGL builds on the work generously shared by
[AMD FidelityFX](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK),
[Wicked Engine](https://github.com/turanszkij/WickedEngine),
[Diligent Graphics](https://github.com/DiligentGraphics/DiligentFX),
[Godot](https://github.com/godotengine/godot),
[Filament](https://github.com/google/filament),
[Bevy](https://github.com/bevyengine/bevy),
[Intel XeGTAO](https://github.com/GameTechDev/XeGTAO),
[SMAA](https://github.com/iryoku/smaa), and
[three.js](https://github.com/mrdoob/three.js).
Their implementations, research, and documentation have shaped SGL's rendering.
Thank you to their authors and contributors.

Source-specific attribution and licence terms are preserved in
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) and alongside the derived code.

## Licence

First-party source is available under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your choice. `sgl-post-fx` retains its
[Apache-2.0 licence](crates/sgl-post-fx/LICENSE.txt); bundled third-party code
and assets retain their own terms. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)
for attribution and licence details. Game agents should follow
[shipping licence notices](docs/licensing.md), which provides a combined
[distribution bundle](DISTRIBUTION_NOTICES.txt) and a generator for the game's
actual dependencies.
