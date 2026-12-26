# SGL3D for game agents

Task-oriented reference for AI agents building or updating a 3D game with `sgl-3d` (native Metal/Vulkan/DX12 and browser WASM + WebGPU).

- **Feature catalog & APIs:** [features.md](features.md)
- **Every `Settings` & `FrameInput` field:** [settings.md](settings.md)
- **Shaders, water, GPU inputs, rays, timing, limits:** [package README](../README.md)
- **Integration rules:** [3D conventions](../../../docs/3d-development.md)

## A frame

Hold a `Scene` (retained content), `Renderer` (shared pipelines, dynamic GI, frame boundary), one `View` per rendered image, and `settings::Settings`. Pipelines compile lazily on first draw unless precompiled with `Renderer::compile`.

1. **Device:** build with `graphics_device::device_descriptor(&adapter, wgpu::ExperimentalFeatures::disabled())` (+ `TIMESTAMP_QUERY` if supported for `GpuTiming`, or `unsafe { wgpu::ExperimentalFeatures::enabled() }` for opt-in native HWRT + `Settings::{hardware_ray_tracing, ray_traced_shadows}`). On `wasm32`, create the `wgpu::Instance` via `sgl_webgpu::instance`. Check `Renderer::binding_tier` (`Extended` at `>= 48` textures/stage, else `Basic`; see [Platforms](features.md#platforms)).
2. **Scene & View:** start with `Scene::new(&device, &queue)` (or `Scene::with_options(&device, &queue, SceneOptions { ray_data: RayData::Disabled })` + matching `PreparedModelOptions` when skipping GI/WSR/HWRT). Load assets via `asset::load`, `asset::load_slice`, or browser `asset::load_slice_in_browser` (inspect `Asset::ignored`, install via `Scene::add_asset`, place `Asset::instanced` and `Asset::lights` via `PunctualLight::place`). Create `Renderer::new(&device)`, then `View::new_surface` for direct window/canvas output (use non-sRGB `Bgra8Unorm`/`Rgba8Unorm` for exact sRGB + dither; avoid `*Srgb` on Apple GPUs) or `View::new` for linear float composition textures. Use `View::output_encodes_srgb()` when composing UI directly over a view.
3. **Per-frame loop:**
   - Update dynamic state: `set_instance` (pose, `visible`, `capture_visible`), `set_instance_deformation` (from `animation::Pose` + optional `spring_bones::SpringBones::{step, step_with, step_with_bones}` compiled via `from_rig` or `new`), `set_light`, `set_decal`.
   - Call `View::resize` per view (no-op unless size, scale factor, or a [resize-applied setting](settings.md#when-changes-apply) changed).
   - Build `FrameInput` (`camera`, `elapsed_seconds: f64`, `frame_time_ms`, look/lights/environment).
   - Call `Renderer::render` **once per finished frame** with all `ViewFrame`s (primary view first), encode any [`sgl-2d` HUD](../../sgl-2d/README.md#ui-and-huds), submit, and call `Renderer::finish_frame(&mut scene)`.
4. **Cuts, retries & large worlds:**
   - Set `FrameInput::camera_cut = true` on camera cuts. History also resets on target-changing resize, scene switch, or skipping a view in a finished frame (`Fog::length` changes keep fog history).
   - Re-rendering an unfinished frame preserves most history (FSR resets; pending cuts/exposure resets hold; switched-off AA/reflections/projection reset; submitted fog with filtering/fields skips overwritten history once).
   - Shift large/streamed worlds near `(0, 0, 0)` with `Scene::move_origin` (chunk-aligned); histories and local shadow caches survive (directional cascades redraw that frame).

### Compiling ahead

Avoid first-frame shader stalls by calling `Renderer::compile` behind a loading screen (between `finish_frame` and `render`, after `View::resize`):

```rust,ignore
let compilation = renderer.compile(&device, &queue, &mut scene, &mut views);
for job in compilation.jobs {
    workers.send(job); // native: run `job.run()` on worker threads; browser: run here (all or N/frame)
}
if compilation.ready() { /* `render` creates no pipelines */ }
```

- Covers every stage pipeline plus each live probe's first refresh (`job.label()` names its stage; `Compilation::errors` reports failures once; dropped jobs re-offer; `pending` can rise as upstream stages unlock downstream ones).
- **FSR3 exception:** FSR3 creates its own pipelines synchronously on the calling thread inside `View::new`/`resize` and its first dispatch—select FSR3 while the loading screen is up.
- **Browser (`wasm32`):** requires `sgl_webgpu::instance`. Calling `job.run()` starts WebGPU async pipeline compilation without blocking; run all jobs at once for fastest load or ~8/frame for a smoother loading screen (`browser_loading.rs`).
- Re-call after level switches, settings changes, or re-enabling features that release programs when off. See [`examples/loading.rs`](../../../examples/sgl-3d/examples/loading.rs) and [`examples/browser_loading.rs`](../../../examples/sgl-3d/examples/browser_loading.rs).

### Several views

Dynamic GI defaults to `Off`. Enable [voxel GI](features.md#lighting-and-shadows) once on the primary view. Its camera centres a shared field that updates in the same frame, including after a cut.

Pass multiple `View`s (split screen, inset, rear view) in a single `Renderer::render` call. `views[0]` is primary and controls scene-wide state (`FrameInput` for GI/ray mask/time, plus `ocean`, `hardware_ray_tracing`, `dynamic_gi`, `anisotropic_filtering`, diagnostics); all other settings and targets are per-view. Keep temporal views in every finished frame (use SMAA or `Off` for intermittently rendered views). One `Renderer` renders one `Scene` at a time. Example: [`examples/views.rs`](../../../examples/sgl-3d/examples/views.rs).

### A view on an in-world screen

1. Create `Scene::add_render_texture(&device, RenderTexture::new(size))`.
2. Create a feed `View` with `RenderTexture::format`, pass `ViewOutput::RenderTexture(id)` in the same `Renderer::render` (keep main view at index 0; feeds auto-order before consumers and skip rendering when out of frustum—omit the feed to freeze it).
3. Set `SurfaceMaterial::emission_render_texture` on the screen material (emission controls brightness; `ClampToEdge` wrap; no mips; rays/GI see the authored emission map). Example: [`examples/monitor.rs`](../../../examples/sgl-3d/examples/monitor.rs).

### Close-up rock and wet surfaces

- Set `asset::Material::detail_image` (repeating linear RGB normal) and `micro_detail: Some(MicroDetail { projection: DetailProjection::Triplanar, scale: 4., strength: 0.5, fade_start: 8., fade_end: 18. })` (use `DetailProjection::Uv` on moving objects).
- Set `wetness: Some(Wetness { level: 0.6, porosity: 0.8 })` independently to darken porous dielectrics (including unlit) and smooth base reflections without altering clearcoat.
- Edit or disable (`None`) via `Scene::set_material`. Shared detail images share one GPU texture (freed when unused). On `Basic`, detail occupies the single fragment shader texture slot.

### A mirror or a water plane

Add `Scene::add_planar_reflector(PlanarReflector::new(point, normal))` and assign `SurfaceMaterial::planar_reflector` (no manual view required; controlled by `Settings::planar_reflections`, cost reported by `View::planar_reflections`).

- **Mirrors:** low-roughness metal (opaque/masked).
- **Refracting water:** lit material with `transmission > 0` and `AlphaMode::Blend { receives_screen_space_reflections: true, keeps_specular: true }` (reflects even with SSR off; refracts opaque background on `Extended`, straight blend on `Basic`). Pair with [open water](../README.md#open-water), [local water](../README.md#local-water), or [water caustics](../README.md#water-caustics) as needed, setting `MaterialShader::displacement_bound` to cover max excursion. Examples: [`planar_reflections.rs`](../../../examples/sgl-3d/examples/planar_reflections.rs), `water -- --run planar`.

### Diving through water

Attach a bounded underwater volume to an upward-facing transmitting receiver material (`ior >= 1.0`) via `Scene::set_water_medium`:

```rust,ignore
let bounds = [Vec3::new(-8., -2., -8.), Vec3::new(8., 0., 8.)]; // max Y = still water
scene.set_water_medium(Some(sgl_3d::WaterMedium {
    extinction: Vec3::new(0.4, 0.16, 0.1),      // per metre RGB
    in_scattering: Vec3::new(0.01, 0.08, 0.11), // linear RGB asymptotic colour
    field: None,        // optional local WaterField handle
    field_origin: None, // lower XZ corner in render metres (must fit inside bounds)
    ocean: None,        // optional Ocean handle (with Settings::ocean enabled)
    ..sgl_3d::WaterMedium::new(surface, bounds)
}))?;
```

- **Combined waves:** combine local field + ocean in the vertex shader via `sgl_water_wave(local, vec4f(sea.displacement.y, -sea.slope, sea.foam), edge, shore, spacing)` ([lagoon.wgsl](../../../examples/sgl-3d/examples/support/lagoon.wgsl)); use vertical displacement only, keep combined `displacement_bound` below basin depth, and tune planar reflector `clip_margin` if needed.
- **Behaviour:** handles continuous air-to-water split (even inside near clip), Snell's window, total internal reflection, and underwater extinction/in-scattering across blended surfaces, particles, and mist (keep basin out of game fog). `Scene::move_origin` shifts placements automatically. Detach with `set_water_medium(None)` before removing surface/wave handles. Run: `cargo run --release -p sgl-3d-examples --example water -- --run dive`.

### Stylized water presets and controls

`WaterMedium` shares one unified water shader for both realistic and stylized looks (`WaterStyle` + `WaterPreset`). Every stylized knob defaults to neutral/off (`WaterStyle::default()` == `WaterPreset::Realistic`), so realistic water renders identically with zero extra cost.

```rust,ignore
// One-line built-in preset (sets both optics and WaterStyle):
scene.set_water_medium(Some(sgl_3d::WaterMedium::cel_shaded(surface, bounds)))?;

// Or pick by enum and customize individual knobs:
let mut medium = sgl_3d::WaterMedium::preset(surface, bounds, sgl_3d::WaterPreset::Synthwave);
medium.style.caustic_jitter = 0.0; // crisp wave-riding grid
medium.style.emission = 1.8;       // boost slope-weighted neon ripple glow
scene.set_water_medium(Some(medium))?;
```

| Preset (`WaterPreset` / `WaterMedium::*`) | Visual vocabulary & game use |
| --- | --- |
| `Realistic` (`realistic`) | Default physical refraction, absorption, reflections, and underwater optics |
| `CelShaded` (`cel_shaded`) | "Wind Waker" / cartoon sea: flat vibrant blue, no reflections, crisp white surface caustics over a darker parallax layer |
| `UkiyoE` (`ukiyo_e`) | Woodblock / illustrated waves: stepped Prussian blue depth bands, no reflections, tapered inked contour lines with parchment highlight edges |
| `Bioluminescent` (`bioluminescent`) | Night cove / glowing surf: dark water where steep ripples and wakes emit electric blue light and twinkling sparks |
| `Synthwave` (`synthwave`) | Retro neon arena: zero-jitter surface caustics aligned into a glowing magenta grid riding every wave, cyan emissive ripples, boosted reflections |
| `Lava` (`lava`) | Volcanic magma: dark bumpy basalt floating cover split by glowing jagged orange-gold cracks and slow-flowing emissive ripples |
| `Ice` (`ice`) | Frozen lake (`flow_speed = 0`): razor-sharp jagged cracks, parallax depth walls, faceted ice plates, and windblown snow cover |
| `Swamp` (`swamp`) | Murky marsh: heavy olive-dark absorption under discrete floating duckweed pieces that part around wakes and steep ripples |

- **Five primary stylized controls on `WaterStyle`:**
  - `surface_caustics` (`0..=1`): lifts Voronoi caustics from the bed onto the water surface (cartoon foam, lava cracks, ice cracks, synthwave grid).
  - `caustic_jitter` (`0..=0.5`, default `0.382`): organic web (`~0.38..0.5`) vs aligned grid (`0.0` for `Synthwave`).
  - `contour_lines` (`0..=1`): height-stepped inked contour stripes across waves (`contour_step`, `contour_taper`, `contour_highlight`, `contour_color`).
  - `emission` (`>= 0`): linear HDR emissive glow weighted by steep wave slopes/ripples (`emission_color`, `ripple_paint`, `ripple_reach`, `ripple_softness`, `ripple_sparkle`).
  - `floating_cover` (`0..=1`): procedural surface crust, windblown snow, or discrete floating duckweed (`cover_color`, `cover_scale`, `cover_roughness`, `cover_stretch`, `cover_pieces`, `cover_split`, `cover_sheen`).
- **Rule of thumb:** dial realistic cues (`transmission`, `reflection_strength`) down before raising stylized knobs when authoring flat or graphic looks (e.g. `CelShaded`, `UkiyoE`, `Lava` set `reflection_strength = 0.0`, and `CelShaded`/`Synthwave`/`Lava` set `transmission = 0.0` so `surface_color` anchors the palette).
- **Screen-space effects stay out of the water pass:** pixelation (`pixel_size`), palette dithering, and full-scene ink outlines belong in post-processing / [`HDR effects`](../README.md#hdr-effects), not inside `WaterStyle`.
- **Examples:** `cargo run --release -p sgl-3d-examples --example water -- --run cel-shaded` (or `ukiyo-e`, `bioluminescent`, `synthwave`, `lava`, `ice`, `swamp`).

## Offline stills and video

`CaptureSession::new` takes a dedicated `Scene`, offscreen format, size, and `Settings` (`scene()` edits between shots; `compile` plans jobs).

1. **Optional warmup:** `session.warmup(&times, [320, 180], evaluate).await` advances simulations at preview size and restores prior resolution cleanly.
2. **Capture:** create `CaptureRequest::still(frame, seconds, samples)` (optionally with `shutter` duration and thin-lens `Aperture { pupil_radius, focus_distance }`), then `await` `session.capture(...)`.
3. **Callback contract:** evaluate at `sample.seconds`, guarding per-frame CPU steps and `step_particle_pool` with `sample.is_first()` (SGL commits water, particles, and GI once on `sample.is_last()`; the first sample supplies GI for the shutter, so keep exposure and look fixed). Subsampling replaces AA, velocity blur, and (with a lens) screen-space DoF.
4. **Output:** read linear pre-post HDR via `CapturedFrame::hdr()` / `read_hdr_async()` (`read_hdr()` native), or composite HUD and export display RGBA8 / WAV-muxed MP4 via [`sgl-capture`](../../sgl-capture/README.md). Return `Err` to cancel and resume at a cut. Example: [`video_capture.rs`](../../../examples/sgl-3d/examples/video_capture.rs).

## Runnable examples

Source: [`examples/sgl-3d/examples/`](../../../examples/sgl-3d/examples/) (in the Git repo, not the published crate).

| Example | Demonstrates |
| --- | --- |
| [`offscreen.rs`](../../../examples/sgl-3d/examples/offscreen.rs) | Core frame loop (`--decals`, `--motion-blur`, `--fog`, `--plume`, `--cookie`) |
| [`browser_smoke.rs`](../../../examples/sgl-3d/examples/browser_smoke.rs) | Browser WebGPU device, procedural scene, KTX2/probes, async readback |
| [`loading.rs`](../../../examples/sgl-3d/examples/loading.rs), [`browser_loading.rs`](../../../examples/sgl-3d/examples/browser_loading.rs) | `Renderer::compile` compile-ahead loops (native worker threads & browser) |
| [`biped.rs`](../../../examples/sgl-3d/examples/biped.rs) | [Character recipe](character-recipe.md) from rig measurements to learned transitions and two headless action exits |
| [Playable motion test](../../../tests/sgl-3d/fixtures/character/README.md) | [Option E character motion](motion.md), live steering, posture changes, actions, gestures and the original replay |
| [`skinned.rs`](../../../examples/sgl-3d/examples/skinned.rs), [`spring_bones.rs`](../../../examples/sgl-3d/examples/spring_bones.rs) | `animation::Pose` skinning/morphs with [material outlines](../README.md#material-outlines), ponytail & cape `spring_bones` |
| [`bench.rs`](../../../examples/sgl-3d/examples/bench.rs) with `--case scatter` | [Prepare and install rigid populations](../README.md#static-scatter), compare ordinary instances and distance fade |
| [`gltf_lights.rs`](../../../examples/sgl-3d/examples/gltf_lights.rs), [`gltf_instancing.rs`](../../../examples/sgl-3d/examples/gltf_instancing.rs), [`instances.rs`](../../../examples/sgl-3d/examples/instances.rs) | Authored glTF lights, GPU instancing, multi-instance draws |
| [`views.rs`](../../../examples/sgl-3d/examples/views.rs), [`monitor.rs`](../../../examples/sgl-3d/examples/monitor.rs), [`planar_reflections.rs`](../../../examples/sgl-3d/examples/planar_reflections.rs) | Multi-view inset, in-world render texture, planar mirrors |
| [`water.rs`](../../../examples/sgl-3d/examples/water.rs) | Ocean (`--run ocean`), wake (`--run wake`), caustics (`--run caustics-high`), planar, dive (`--run dive`), DoF (`dof-*`) |
| [`shaders.rs`](../../../examples/sgl-3d/examples/shaders.rs), [`volumes.rs`](../../../examples/sgl-3d/examples/volumes.rs), [`hdr_effect.rs`](../../../examples/sgl-3d/examples/hdr_effect.rs), [`outline.rs`](../../../examples/sgl-3d/examples/outline.rs) | Custom WGSL wind/glass/GPU inputs, volume paths, underwater HDR effect, selection outlines |
| [`sprites.rs`](../../../examples/sgl-3d/examples/sprites.rs), [`streaming.rs`](../../../examples/sgl-3d/examples/streaming.rs), [`dynamic_gi.rs`](../../../examples/sgl-3d/examples/dynamic_gi.rs) | Velocity-facing soft sprites and spinning GPU flipbooks with lifetime colour, chunk streaming + `move_origin`, dynamic GI (+ `--stripe`) |
| [`video_capture.rs`](../../../examples/sgl-3d/examples/video_capture.rs), [`normal_convention.rs`](../../../examples/sgl-3d/examples/normal_convention.rs) | Multi-sample shutter/lens HDR video + WAV mux; green-up normal-map checker |
| [LIGHTING.md](../../../examples/sgl-3d/LIGHTING.md), [BISTRO.md](../../../examples/sgl-3d/BISTRO.md), [SPONZA.md](../../../examples/sgl-3d/SPONZA.md), [BROWSER_BASELINE.md](../../../examples/sgl-3d/BROWSER_BASELINE.md) | Lighting regression suite, prepared scene benchmarks, browser baseline |

## Steering

- **Construct from defaults:** use `FrameInput::new(camera)`, `InstanceState::new(model)`, `Decal::new(image)`, and `..Default::default()` (`..DirectionalShadow::DEFAULT` in `const`) so new fields do not break your build.
- **Normal maps are OpenGL green-up (`+Y` toward decreasing `V`):** invert green on DirectX maps at export and write Z on 2-channel maps. Verify maps/glTFs with `cargo run --release -p sgl-3d-examples --example normal_convention -- PATH...`. Code-built meshes use glTF UVs (`V` down) and either valid `Vertex::tangent` or zero tangents (triangle frame).
- **Emissives & fixture lights:** give bright lenses/inlays their own material/mip chain separate from dark housings so coarse mips do not bleed glow. Place fixture lights at the actual aperture/globe with safe radius; set `emits_into_gi = false` on proxy-lit meshes.
- **Debugging shimmer:** freeze time and exposure, inspect visible triangle/depth/pre-AA colour over a jitter cycle, and toggle analytic lights vs emission independently before shifting geometry.
- **Probes:** treat baked probes as explicit content (`capture_specular_probe_async` / `set_baked_specular_probes`); refresh live probes only when needed using `ProbeRefreshPace`.
- **Effective capabilities:** persist `Settings` cleanly ([Presets](settings.md#presets)) and report actual state via `View::{antialiasing_in_effect, fsr_error, occlusion_culling_in_effect}` and `Renderer::{binding_tier, dynamic_gi_in_effect, volume_paths_in_effect, ray_tracing_in_effect, ray_traced_shadows_in_effect}`.
- **Asset caps & compression:** keep PNG/JPEG `<= 16,384` px/side within load budgets; provide decoded level-0 companions for ETC2/ASTC when ray data or decals are used ([Compressed images](../README.md#compressed-material-images)). Supply finite normal/bump scales.
- **Profile before changing:** measure per-pass GPU cost with `timing::GpuTiming` ([Pass timing](../README.md#gpu-pass-timing)). Put surface effects in [material shaders](../README.md#programmable-surfaces); renderer features belong in SGL3D ([specs/sgl3d.md](../../../specs/sgl3d.md#rendering-development)).

## Distributing a game

1. Ship combined licence notices per [docs/licensing.md](../../../docs/licensing.md) (including `sgl-3d`'s [THIRD_PARTY_NOTICES.txt](../THIRD_PARTY_NOTICES.txt), Cargo dependency notices, and asset licences).
2. For browser builds, add `[profile.web]` to the game's `Cargo.toml` (Cargo ignores dependency profiles), run `wasm-bindgen --target web` **without** `wasm-opt`, ship the full output directory (including `snippets/`), and serve `.wasm` with Brotli (or gzip):

```toml
[profile.web] # cargo build --profile web --target wasm32-unknown-unknown
inherits = "release"
lto = "fat"
codegen-units = 1
opt-level = "s"
strip = "symbols"
```
