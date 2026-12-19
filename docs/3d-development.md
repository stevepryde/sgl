# 3D integration conventions (Agent Reference)

Core integration rules for native and browser (`wasm32` + WebGPU) 3D games using `sgl-3d`. For full APIs and frame workflows, see [SGL3D for game agents](../crates/sgl-3d/docs/README.md), [sgl-3d README](../crates/sgl-3d/README.md), and the [SGL3D spec](../specs/sgl3d.md).

## Device & surface setup

- **Instance:** use `wgpu::Instance::default()` natively and `sgl_webgpu::instance(&desc)` in the browser (`sgl-webgpu`).
- **Device:** request `sgl_3d::graphics_device::device_descriptor(&adapter, wgpu::ExperimentalFeatures::disabled())` (covers required limits, FSR features, and texture compression). Add `Features::TIMESTAMP_QUERY` if supported for `GpuTiming`. For opt-in native hardware ray tracing, pass `unsafe { wgpu::ExperimentalFeatures::enabled() }` and enable `Settings::hardware_ray_tracing` (and `Settings::ray_traced_shadows`).
- **Sharing a device with `sgl-2d`:** create one device via `sgl_2d::Context::try_new_with` (or `Gpu::headless_with`) requesting SGL3D's features and limits ([UI and HUDs](../crates/sgl-2d/README.md#ui-and-huds)). Use the `wgpu` version range from SGL's [workspace Cargo.toml](../Cargo.toml).
- **Display surfaces & sRGB:** use `View::new_surface` for direct window/canvas presentation and `View::new` for offscreen/float composition textures (linear sRGB on both platforms). Configure 8-bit SDR surfaces as non-sRGB (`Bgra8Unorm` or `Rgba8Unorm`) so SGL3D applies exact sRGB encoding and dithering itself (avoid `*Srgb` views, which band dark shadows on Apple GPUs).

## Units, coordinates & colour

- **Space:** metres, `+Y` up, right-handed camera looking along local `-Z`, reversed-Z depth (`1.0` near, `0.0` far; use `sgl_3d::perspective`). Adapt external asset/physics conventions once at the game boundary.
- **Math:** use `sgl_3d::glam` (identical to `sgl_core::math` and `sgl_physics`).
- **Colour & tone mapping:** keep light and HDR buffers linear until presentation. `Settings::tone_mapping` defaults to `KhronosPbrNeutral` (also `AcesFilmic`, `Agx`) and is independent of quality presets.

## Assets, animation & gameplay queries

- **Loading:** load once per scene via `asset::load`, `asset::load_slice`, or (browser) `asset::load_slice_in_browser` (off-thread image decoding). Filter rigid sub-parts with `LoadOptions::nodes`. Do not maintain a second glTF decoder for portraits or embedded models—render portraits with a `Scene`/`Renderer`/`View` and a studio camera.
- **Deformation:** sample and blend `Asset::rig` clips with `animation::Pose` on the game's clock, then submit per-frame joint matrices and morph weights via `Scene::set_instance_deformation`.
- **Gameplay physics:** keep collision, sight-lines, ground checks, and chase-camera casts on the CPU with `sgl-physics` (`TriangleSet` from `CpuMesh` or `HeightField`; see [Physics](README.md#physics)). SGL3D ray data serves rendering only.

## Frame loop & settings

- **Per-frame order:** update retained instances/lights/decals → `View::resize` per view → one `Renderer::render` with all `ViewFrame`s (primary view first) → optional `sgl-2d` HUD pass → `queue.submit` → `Renderer::finish_frame(&mut scene)`.
- **Browser specifics:** pass measured frame duration in `FrameInput::frame_time_ms` and `await` all async readbacks (`read_output_texture_async`, `capture_specular_probe_async`, `diagnostics::read_async`).
- **Temporal & simulation hygiene:** set `FrameInput::camera_cut = true` on camera cuts; pass final interpolated presentation poses; never step simulation from the renderer.
- **Settings persistence:** store `settings::Settings` in the game's config. Keep `Preset` vs explicit field overrides separate so preset switches and weaker adapters never overwrite saved user choices; query `*_in_effect` methods to display effective capabilities honestly.

*Working on SGL3D itself? Follow [specs/sgl3d-architecture.md](../specs/sgl3d-architecture.md) and [rendering development rules](../specs/sgl3d.md#rendering-development).*
