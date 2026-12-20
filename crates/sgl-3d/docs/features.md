# SGL3D features

Complete catalog of what `sgl-3d` renders, its API entry points, platform behaviour, and limits. For every toggle and default, see [settings.md](settings.md).

## Platforms

Native (Metal, Vulkan, DX12) and browser (`wasm32` + WebGPU) run the same API (WebGL2 is unsupported because SGL3D requires compute).

| Capability | Native | Browser (WebGPU) |
| --- | --- | --- |
| AMD FSR 3.1 upscaling | Supported (`float32-filterable` + `>= 6` storage textures/stage) | Supported with same adapter features (`texture-formats-tier2` keeps SDK formats; else core formats + buffer atomics, ~1.6× memory); else falls back to TAA (`View::fsr_error`) |
| Hardware ray tracing & RT shadows | Opt-in on adapters with ray queries (`Settings::hardware_ray_tracing`) | Unavailable (uses software 4-wide QBVH + shadow maps) |
| `BindingTier::Extended` (`>= 48` textures/stage) | macOS/Apple4+ Metal, DX12, capable Vulkan | Chrome upper tier; default adapters fall back to `Basic` |
| `BindingTier::Basic` (down to 16 textures/stage) | Older mobile/low-limit Vulkan | Supported: keeps baked/live probes & dynamic GI; disables volume paths, extension/separate-occlusion maps (ORM still works), and refracted transmission (unrefracted blend) |

## Content

- **glTF 2.0 & PBR (`asset::load`, `load_slice`, `load_slice_in_browser`, `*_with_options`):** triangles/strips/fans, `KHR_mesh_quantization`, `EXT_meshopt_compression` / `KHR_meshopt_compression`, metallic-roughness, OpenGL green-up normal and bump maps (bump is per-pixel in raster, per-metre at ray hits), ORM occlusion (both tiers; includes micro-shadowing) and separate occlusion (`Extended`), emission, unlit, `KHR_materials_clearcoat`, `anisotropy`, `iridescence`, `sheen`, `diffuse_transmission`, `ior`, `specular`, `transmission`, `volume`, `dispersion` (extension maps on `Extended`, factors on `Basic`), `KHR_lights_punctual` (`Asset::lights` → `PunctualLight::place`), `EXT_mesh_gpu_instancing` (`Asset::instanced`), and `VRMC_springBone` 1.0 (`Rig::springs`) with `VRMC_springBone_extended_collider` 1.0 planes. The plane overrides the base collider. Its offset defaults to zero and its unit normal defaults to +Z. Inside colliders are unsupported. Supports `TEXCOORD_0`/`1` + per-map `KHR_texture_transform` on both tiers; generates MikkTSpace tangents by default (`TangentFrames::Generate`, `mikktspace` feature; skips vertices with `> 1024` incident triangles into `Asset::ignored`). Unsupported *required* extensions fail load; ignored optional features appear in `Asset::ignored`. See [Asset limits](../README.md#asset-and-environment-limits).
- **Compressed textures (`asset::Image::Compressed`):** offline-prepared KTX2 BC7, ETC2 RGBA8, and ASTC 4×4 mip chains supplied via `LoadOptions::images` ([recipe](../README.md#compressed-material-images)). Native non-uniform arrays share raster views with rays; software sampler decodes BC7 directly; ETC2/ASTC need decoded level-0 companions for rays/decals (omittable with `RayData::Disabled`).
- **[Static scatter](../README.md#static-scatter)** groups immutable copies of a rigid, opaque or masked model under one `ScatterId`. Camera and planar views use GPU culling, mesh LODs and per-placement shader data. Optional distance fade and raster shadows follow the view. Placements stay out of ray geometry, GI sources and probe captures.
- **Neural motion (`animation`)** — Share a `NeuralMotionModel` loaded from SGLM v1 bytes and a `NeuralMotionRig::bind` result per rig. Keep one `NeuralMotionState::new` and a reusable `model.x_mean().to_vec()` query per actor. Fill raw yaw-local blocks with `model.build_query` or use `model.command_query` with phase `frame / (samples - 1)`. The latter leaves unknown kinematics and goal at the mean. Project the full query on a start or correction. Otherwise step with `&raw[raw.len() - model.intent_dim()..]` at `model.rate()` Hz. Call `state.decode(&model)?` once per tick for physical features, contacts, gates and motion. Use `integrate_root` for world movement and `write_pose` on a rig-sized pose before layering or IK. Bind unique joint names in the modeled root’s subtree and keep its ancestors at rest with positive uniform scale. Failed updates preserve the previous state. Failed decodes preserve the last pose and filter history. Optional `set_smoothing(true)` delays the pose and root motion by one tick. Call it again to clear history on a seek.
- **Skinning, morphs & spring bones (`deformation`, `animation::Pose`, `spring_bones`):** 4 skin influences/vertex, up to 256 morph targets/mesh, GPU compute deformation once per changed instance/frame (identical poses elided; drives motion vectors, culling, shadows, and budgeted HWRT BLAS rebuilds). `animation::Pose` samples, crossfades, and layers clips with optional `BoneMask` weights. For smooth cuts, keep one `Inertializer` per actor, call `transition(half_life)` on a switch and `apply(&mut pose, dt)` every frame. A nonfinite transform or morph weight skips the entire sample. Use `transition_masked` for different body-part timings and `reset` on a seek. Apply limb IK or parent-first look-at with a reusable `IkWorkspace` before spring motion; `spring_bones` compiles authored `VRMC_springBone` 1.0 metadata (`SpringBones::from_rig`, with per-joint parameters, collider groups, skipped intermediate nodes, and centre-space history) or manual `Chain`s (`SpringBones::new`) plus linked capes/skirts (`Sheet`), cone `max_angle` limits, plane contacts, optional diagonal sheet links and adjustable stiffness, and per-chain `step_with` or per-tail `step_with_bones` wind at fixed 60 Hz with zero steady-state allocations.
- **Scene, instances & origin (`Scene`, `PreparedModel`, `InstanceState`):** build `PreparedModel::new` on any thread (28 B/vertex, +4 B for `uv1`); add/edit/remove between frames; shift large worlds cleanly via `Scene::move_origin` without resetting temporal history or local shadow caches. Static instances write no motion and bake into static probes; moving instances pose via `set_instance` and render in live probes.
- **Multi-view, render textures & planar reflectors:** list multiple `View`s in one `Renderer::render` ([Several views](README.md#several-views)); draw live in-world feeds via `Scene::add_render_texture` + `ViewOutput::RenderTexture` + `SurfaceMaterial::emission_render_texture` (auto-ordered, frustum-culled, no mips); mirror flat surfaces/water via `Scene::add_planar_reflector` + `SurfaceMaterial::planar_reflector` (`Settings::planar_reflections`, perspective only, up to 255/view, releases targets 2 s after leaving view).
- **Alpha modes, transmission & blended receivers:** `Masked` cuts out in all views/shadows/rays; `Blend` draws back-to-front without shadows (`keeps_specular` preserves full glass reflections; `ray_alpha_cutoff` exposes cores to rays; `receives_screen_space_reflections: true` enables SSR + motion reprojection on nearest water/glass layer). Transmissive materials refract opaque background on `Extended` (with roughness blur, Beer-Lambert thickness attenuation, and dispersion) and straight-blend on `Basic`.
- **Water suite:** [open ocean](../README.md#open-water) (`Scene::add_ocean`), [local wave fields](../README.md#local-water) (`Scene::add_water_field` + shore distance + async `sample_water`), [water caustics](../README.md#water-caustics) (`Scene::set_water_caustics`), and [continuous underwater `WaterMedium`](README.md#diving-through-water) (`Scene::set_water_medium`, 16 B/px `waterline` targets + 2 B/px TAA path images while in view).
- **[Material outlines](../README.md#material-outlines)** draw scene-linear contours after AO, including animated silhouettes and masked coverage. Use `material outline` for GPU timing.
- **[Lit toon materials](../README.md#lit-toon-materials)** use `toon: Some(ToonShading::default())` on authored or live materials for stepped diffuse light, tinted shadows and optional rim colour on both tiers.
- **Surface modifiers & custom shaders:** [micro-detail & wetness](README.md#close-up-rock-and-wet-surfaces) (triplanar or UV0, both tiers), scrolling dual `normal_layers` (`elapsed_seconds: f64`, FSR-aware), [programmable WGSL surface shaders](../README.md#programmable-surfaces) (`Scene::add_shader`, `SurfaceContext::{sun_dir, sun_color}`, `scene_depth_behind`, `scene_volume_path`), [external GPU inputs](../README.md#gpu-inputs-for-shaders-and-hdr-effects), [ray emission](../README.md#ray-emission), [displaced ray geometry](../README.md#displaced-ray-geometry), [HDR effects](../README.md#hdr-effects) (`EffectContext::{sun_dir, sun_color}`, `effect_normal`, `effect_mask`, `Scene::set_instance_effect_mask`), and [outlines](../README.md#outlines).
- **Decals, overrides & visibility:** clustered decals (`Scene::add_decal_image`, `add_decal`; shared atlas with spot cookies, up to 8 GiB native / 2 GiB browser; affects lighting, SSR, probes, and rays). Runtime material edits (`Scene::set_material`), per-instance `MaterialOverride` (`tint`, `alpha` fade `< 0.999`, additive `emissive`, shared draw), and `FrameInput::visibility_mask`.
- **GPU culling, LOD & instancing:** automatic GPU frustum + 128-tri section culling (`<= 65,536` sections/mesh) into indirect draws for primary camera and directional cascades; up to 8 authored mesh LODs (`Scene::set_mesh_lods`; primary draws hold LOD 0 while WSR or RT shadows are active); opt-in two-phase `Settings::occlusion_culling`; automatic instancing for CPU-built lists.

## Lighting and shadows

- **Directional lights & ambient:** up to 2 `DirectionalLight`s (`FrameInput::directional_lights`). First enabled shadowed slot casts up to 4 cascades (`2048²` at High, `1024²` at Low), both-sided casters (`casts_directional_shadow` opt-out), with optional contact-hardening `soft_shadows` and `shadow_opacity` / `fog_energy`. Optional `FrameInput::hemisphere_light` and viewer-distance-attenuated `FrameInput::ambient_floor` (camera views only, weighted by `1 - sky_visibility`).
- **Clustered punctual & area lights:** `Scene::add_light` (`Point`, `Spot` with optional `LightCookie`, `Rect` LTC area light), GPU-clustered into 32 px tiles (up to 8,192 lights + decals in view). `radius` / `angular_diameter` size specular highlights and soft-shadow penumbrae; `specular` scales highlights (`0` for reflected emitter fixtures). Local shadowed lights share one screen-coverage-prioritized atlas with static per-face caching (`View::local_shadow_stats`).
- **IBL, procedural sky & sky layers:** `FrameEnvironment::Map` (prefiltered `EnvironmentMap` + `diffuse_environment` / `reflection_environment` / `backdrop`) or `FrameEnvironment::Sky(Sky)` (Hillaire 2020 atmosphere + aerial perspective up to 32 km, independent of `atmosphere`). Procedural sky and [WGSL sky layers](../README.md#sky-layers) refresh specular IBL within 16 frames and diffuse within 31 frames (`sky_environment_pending()`).
- **Runtime light grid (`LightGrid`):** both tiers, no ray data required. Install via `Scene::set_light_grid`, build `PreparedLightRegion` on any thread (8 B/cell: linear RGB irradiance/π + sky visibility), upload via `Scene::write_light_cells`. Gates sun/sky and floors indirect diffuse light.
- **Dynamic diffuse GI (`DynamicGiVolume`):** both tiers with ray data. Install 1–4 cascaded DDGI volumes finest-first (`Scene::set_dynamic_gi_volumes`, `DynamicGiVolume::covering`, `Scene::dynamic_gi_coverage`). Scrolls by whole lattice spacings on unsnapped origins; pauses when converged; prioritizes moved blockers/lights; tracks directional sky visibility for shade specular occlusion; direct-samples up to 32 constant-emissive triangles across the stack (`emits_into_gi = false` opts out proxy-lit fixtures). Controlled by `Settings::dynamic_gi`.
- **Specular probes:** baked parallax-corrected cubes (`Renderer::capture_specular_probe_async` / `Scene::set_baked_specular_probes`) and up to 16 GPU-refreshed live probes (`Scene::add_live_specular_probe` + `Renderer::refresh_specular_probe` with `ProbeRefreshPace`, `hidden_groups`, dedicated shadow atlas; requires uncompressed baked probe face size).

## Reflections

Environment and probe specular always apply; additional layers stack in priority order:

- **Planar reflections:** exact mirrored renders for marked planes (`Settings::planar_reflections`).
- **Screen-space reflections (`Settings::screen_space_reflections`):** `Crystal` (via `sgl-post-fx`, sharp glossy `< 0.2` roughness, quad-eligible half-res tracing) or `Velvet` (roughness-blurred, fades into probes/sky over `0.3..0.4`). Runs on opaque surfaces and blended receivers.
- **World-space reflections (`Settings::world_space_reflections`):** requires SSR enabled. `Moving` traces moving instances on SSR misses; `All` traces full scene (with HWRT + no blended receivers, traces opaque surfaces directly beyond 1 km; otherwise fills SSR misses up to 1 km). Traces 1 ray per needed 2×2 block, roughness/footprint-filtered mips (level 0 for mirrors `<= 0.05` and cutouts).
- **Hardware ray tracing & RT shadows:** opt-in `Settings::hardware_ray_tracing` accelerates WSR, DDGI, and opt-in `Settings::ray_traced_shadows` (directional + up to 15 local lights denoised by FidelityFX; fog/blended/reflections keep maps).
- **Contact shadows (`Settings::contact_shadows`):** opt-in screen-space directional depth march (`Short`/`Medium`/`Long`, perspective opaque only; superseded by RT shadows).

## Image quality and post-processing

- **Ambient occlusion (`Settings::ambient_occlusion`):** XeGTAO with bent-normal directional specular occlusion and AO-owned temporal filtering (`Low` 2×2 bilateral, `Medium`/`High`/`Ultra` checkerboard). Changing clamped `ambient_occlusion_radius` resets AO history.
- **Antialiasing (`Settings::antialiasing`):** native TAA (`sgl-post-fx`, 16-phase jitter, 3×3 clip, dual `R8Unorm` responsive masks for blended/animated/edited/removed regions), SMAA 2.8 (`Low`/`Medium`/`High`/`Ultra`), or AMD FSR 3.1 (`FsrQuality::NativeAa`..`UltraPerformance`, no frame gen).
- **Post chain:** `exposure` (fixed or log-luminance auto histogram) → `TAA`/`FSR3` → custom [`HDR effect`](../README.md#hdr-effects) → `depth_of_field` (half-res tiled thin-lens gather, `<= 32` px blur) → `motion_blur` (tile-max shutter reconstruction) → energy-conserving `bloom` (firefly-damped) → `local_exposure` → `color_grading` + `tone_mapping` (`KhronosPbrNeutral` default, `AcesFilmic`, `Agx` + `AgxLook`, always 8-bit dithered) → `SMAA` → optional spatial `upscaling` → AMD RCAS `sharpening` → [`outline`](../README.md#outlines).
- **Atmosphere & effects:** volumetric froxel fog (`FrameInput::{atmosphere, fog}`, `Scene::update_fog_volumes` up to 1,024 boxes, shadowed directional/clustered lights + cookies), 3D textured fog fields (`Scene::update_fog_fields`, up to 5 `Rgba8Unorm`/`Rgba8Snorm`/`Rgba16Float` `Texture3d`s, `Settings::fog_fields`), world-space `sprite::Sprite` batches (`Scene::add_sprite_batch`), `Mist` billboards (`Scene::update_mist`), [additive or alpha-blended ribbons and lines](../README.md#ribbons-trails-and-lines) (`Scene::update_effects`, `effects::GlowBatch`, per-view batch sorting, bounded alpha-over coverage before metric depth fade, optional `glow_fragment` WGSL via `Scene::add_glow_shader`), and `heat_distortion` (`Scene::update_heat_distortion`). Fog/mist/glow updates return `Result<(), SceneError>` (`DeviceLimit` preserves prior data).

### Sprite batches

Set `SpriteFacing::Velocity { stretch_seconds }` to align each sprite's up
axis with its world-space `velocity` projected onto the camera plane.
Projected speed times the duration adds to height before pivot rotation
and `Fixed` sizing. A still or end-on sprite uses camera facing. The game
moves the pivot. Only velocity batches need the extra 16 bytes per sprite.
On blended or additive batches, set `soft_distance` in metres to fade
against opaque depth. Zero disables the fade and is required for masked
batches. Invalid uploads and restyles leave the previous batch intact.

### GPU particles

Create one pool per look/bounds (`Scene::add_particle_pool`, 132 B/slot + 184 B/pool, plus 48 B/pool for optional appearance) and queue bursts once per finished frame before rendering (`Scene::step_particle_pool`, retry-safe until `finish_frame`; duplicate pending steps return `ParticleStepPending`). See [`examples/sgl-3d/examples/sprites.rs`](../../../examples/sgl-3d/examples/sprites.rs).

```rust,ignore
use sgl_3d::{ParticleBlend, ParticleBurst, ParticlePool, glam::Vec3};

let bounds = [Vec3::splat(-8.), Vec3::splat(8.)];
let sparks = scene.add_particle_pool(ParticlePool::new(4096, bounds))?;
let mist = scene.add_particle_pool(ParticlePool {
    blend: ParticleBlend::Blended, image: Some(mist_image), gravity: Vec3::ZERO,
    size: 0.6, size_scale: [0.5, 2.], size_jitter: 0.25, brightness_jitter: 0.1,
    ..ParticlePool::new(512, bounds)
})?;
let burst = ParticleBurst { position: Vec3::ZERO, count: 128, velocity: Vec3::Y * 3., spread: 2. };
scene.step_particle_pool(sparks, dt, &[burst])?;
```

- Default `ParticlePool::new` renders additive soft radial orbs with no image; supplying `image` tints the full sprite. Pools draw in slot order (use `sprite::Sprite` for per-particle depth sorting).
- Set `rotation` in anticlockwise radians and `angular_velocity` in radians per second. Their nonnegative `rotation_jitter` and `angular_velocity_jitter` are independent ± ranges sampled at birth. All four default to zero. Set `color_end` to interpolate linear HDR RGB before brightness variation. Alpha keeps its own ramps.
- With an image, `atlas: Some(ParticleAtlas { columns, rows, mode })` selects equal cells in top-left row-major order. `ParticleAtlasMode::RandomCell` chooses once per birth. `Flipbook` plays once over life. Use at least one base texel per cell dimension and pad artwork for lower mips.
- `fade_in`/`fade_out` (defaults `0.1`/`0.2`), linear `size_scale`, birth-fixed `size_jitter`/`brightness_jitter` (`0..=1`), ballistic gravity + `exp(-drag * dt)`, optional 3D `velocity_field` (`ShaderResource::Texture3d` in m/s), soft depth intersections, fog, and temporal masks. No shadows or motion vectors. Pass `&[]` to advance without spawning; skip to pause; `move_origin` shifts boxes; `remove_particle_pool` frees storage.

## Tools

- **Timing & geometry counts:** `timing::GpuTiming` ([groups](../README.md#gpu-pass-timing)), non-blocking `View::geometry_stats`, CPU triangle queries (`geometry::triangles`, `obstructed_distance`).
- **Offline capture & readback:** [`CaptureSession`](README.md#offline-stills-and-video) (HDR multi-sample stills/video + `warmup`), shipping-safe `read_output_texture_async` / `View::read_output_async` (and native blocking `read_*` / `capture_*`) for screenshots and [`sgl-capture`](../../sgl-capture/README.md).

### Diagnostics

Behind the non-shipping `diagnostics` Cargo feature (never exposed to players): `Settings::diagnostics`, `View::{diagnostic_target, take_frame_probe_reports, geometry_stats_by_model, diagnostic_draws, diagnostic_view_times}`, `Scene::diagnostic_resources`, and `diagnostics::{counters, read_async, read_map_async}`.

- Enable `settings.diagnostics.ray_tracing` (or `.dynamic_gi`) and drain after `finish_frame` (8-frame ring buffers matched by `frame`):
  - `renderer.take_dynamic_gi_reports(device)` — per-cascade probe allocation, convergence, `primary`, and `visibility` rays.
  - `renderer.take_ray_reports(device)` — `RayWork` per pass (`world_reflections`, `traced_shadows`) separating hardware queries, retries, masked candidates, and portable QBVH node visits/exhaustions. Disable for production timings.

## Not provided

Animation state machines/clocks (`animation::Pose` is caller-driven), per-vertex cloth (use `spring_bones`), DLSS/MetalFX upscaling, runtime Basis Universal KTX2 transcoding (transcode offline), order-independent transparency, and occlusion culling on directional cascades (frustum-only).
