# sgl-webgpu

SGL's browser WebGPU backend for `wgpu` (`wasm32` only; empty on native targets), ported from `wgpu`'s web backend through its custom-backend interface to expose newer browser WebGPU APIs immediately.

## Usage

Add on `wasm32` at the same version as your other SGL crates:

```toml
[target.'cfg(target_arch = "wasm32")'.dependencies]
sgl-webgpu = "0.22.0"
```

Create your `wgpu::Instance` here where native calls `wgpu::Instance::default()`:

```rust,ignore
let instance = sgl_webgpu::instance(&wgpu::InstanceDescriptor::new_without_display_handle());
```

All subsequent calls use standard `wgpu::*` types (`create_surface`, `request_adapter`, `request_device`, queues, encoders), so any crate taking a `wgpu::Device` works seamlessly. `sgl-2d` uses this backend automatically on `wasm32`. Enable optional `spirv`, `glsl`, or `naga-ir` features only if translating non-WGSL shader inputs.

## Differences from `wgpu`'s built-in web backend

- **Async pipeline creation:** `create_render_pipeline_async` and `create_compute_pipeline_async` compile pipelines asynchronously via WebGPU without stalling the main thread (errors resolve as the future's `Err`, not device errors).
- **Raw WebGPU interop:** use `device_as_webgpu`, `queue_as_webgpu`, `texture_as_webgpu`, `texture_view_as_webgpu`, `buffer_as_webgpu`, and `create_texture_from_webgpu_handle` from this crate (`wgpu`'s built-in `as_webgpu` helpers only reach `wgpu`'s own backend).
- **Error semantics:** `Buffer::get_mapped_range` / `get_mapped_range_mut` panic with the browser error instead of returning `Err`; failed `create_surface` returns wgpu's handle-unavailable error and logs the browser reason to the console.
- **Packaging & GC:** `wasm-bindgen` emits a JS helper under `snippets/` beside `.js`/`.wasm`—ship the entire output directory. Warmed render/compute passes, buffer writes, dynamic offsets, and submits allocate no JS heap garbage. `fragile-send-sync-non-atomic-wasm` is unsupported.

See [PROVENANCE.md](PROVENANCE.md) for upstream divergence notes and `wgpu` upgrade instructions.
