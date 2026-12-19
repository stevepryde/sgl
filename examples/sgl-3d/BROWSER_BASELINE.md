# Browser performance baseline

Offscreen Chromium/WebGPU performance baseline built with `[profile.web]` ([Distributing a game](../../crates/sgl-3d/docs/README.md#distributing-a-game)). Requires [browser setup](../../CONTRIBUTING.md#setup).

```sh
bun scripts/tasks.ts measure-browser --baseline --frames 180 --output target/browser-baseline.json
```

## Workload & options

- **Default scene:** 1280×720 (`--size WxH`), 257 instances (225 opaque, 32 blended; 197,376 tris), 16× 256² RGBA8 textures, 32 animated poses, 8 point lights, 4-cascade sun, Full res, High AO, Half SSR, TAA, bloom, GI/atmosphere off. Runs 60 warmup frames, `frames` measured frames (60–3600), then 8 isolated single-asset upload frames. Zero external downloads.
- **Variants:**
  - `--scaled` — `SceneResolution::ThreeQuarter` + `Upscaling::On` (report separately from full-res comparisons)
  - `--prepared` — pre-builds CPU RGBA8 mip chains (`Rgba8MipChain`) before upload (measures CPU prep separately)
  - `--local-shadows` — enables point-light shadows on frame 0 after warmup (reports `local_shadows.activation`)
  - `--aa taa|fsr3` + `--fsr-quality native|quality|balanced|performance|ultra` + `--fsr-set core` (omits `texture-formats-tier2`)
  - `--depth-of-field low|medium|high` · `--hdr-effect` · `--outline sparse|dense` · `--capture FILE.png` · `--skip-build`

## Reading reports & reproducible comparisons

- **Key metrics:** `startup` (device/upload/renderer/first-frame), `cpu_encode` (render + encode wall time), `frame_complete_wall` (includes serialized queue completion & browser IPC—**not** GPU time or display pacing), `streamed_upload`, `gpu.total` / `gpu.passes` (non-overlapping timestamp median/p95/max in ms; percentiles are not additive), and partial `resources` counts (`null` = unavailable).
- **Comparison discipline:** match machine, browser, resolution, settings, and route; close competing GPU work; repeat `>= 3` runs. Keep before/after checkouts outside the repo with separate `CARGO_TARGET_DIR` and `SGL_BROWSER_MEASURE_DIR` (also holds `_bg.wasm` for checking compressed download size via `brotli -q 11` / `gzip -9`).
- **Source:** [browser_baseline.rs](examples/browser_baseline.rs), [tasks.ts](../../scripts/tasks.ts), [measurement.ts](../../browser/measurement.ts), [timing.rs](../../crates/sgl-3d/src/timing.rs).

## Startup against three.js

Compares cold and warm page-load latency, first visible frame (First Contentful Paint), input response (Event Timing; `<16 ms` reported as `<16`), and first-use shader/effect stalls between SGL (`View::new_surface`) and bundled `three.js` r187 `WebGPURenderer` on identical 1280×720 WebGPU scenes (`minimal` and `opening`). Not part of `check`.

```sh
bun scripts/tasks.ts measure-browser --startup --runs 5 --captures target/startup-captures --output target/startup.json
```

- **Flags:** `--scene minimal|opening`, `--startup-path prepared` (runs `Renderer::compile` vs `renderer.compileAsync`), `--skip-build`.
- **Phases recorded:** `document_received`, `code_received`, `code_ready`, `first_visible_world`, plus durations `device`, `asset_fetch`, `asset_decode` (+ `asset_decode_longest_frame_gap`), `asset_upload`, `view_setup`, `prepare`, `first_frame_encode_submit`, `first_frame_gpu_complete_proxy`, `first_frame_presented_after_submit`, and post-load interactions (camera turn, first masked/double-sided spawn + warm repeat, AO toggle).
- **Caveats:** cold runs reset Chromium HTTP/WASM/Dawn caches but not the OS Metal compiler cache; lighting units, soft shadows, bloom, and far plane differ slightly between libraries. `three.js` (MIT) is a dev dependency in root `package.json` only.
