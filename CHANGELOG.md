# Changes and migrations

Migration guidance for agents maintaining games with SGL. Read all entries
after the game's current version through its target version, in version order.
`Unreleased` describes changes on Git that are not yet in a released version.
See the [update workflow](docs/README.md#updating-a-game) for dependency requirements
and validation in the consuming game.

One bullet per change: the crate and symbol, the old and new behaviour in a
clause, and the migration in a line or a short code sample. Record changes
that still compile but alter what a game sees (defaults, settings, units,
platforms, asset and bake formats), and say when no game-code change is
needed. Rationale, measurements and full API details belong in the package
docs and specs the entry links.

## Unreleased

- `sgl-3d` `WaterMedium` gains `style: WaterStyle` (defaulting to neutral/off `WaterPreset::Realistic` so realistic water renders identically) with five stylized surface controls (`surface_caustics`, `caustic_jitter`, `contour_lines`, `emission`, `floating_cover`) and built-in `WaterPreset` constructors (`Realistic`, `CelShaded`, `UkiyoE`, `Bioluminescent`, `Synthwave`, `Lava`, `Ice`, `Swamp`) on both `WaterStyle` and `WaterMedium`. Add `style: WaterStyle::default()` or use `..WaterMedium::new(surface, bounds)` in exhaustive `WaterMedium` literals.

## 0.23.0 — 2026-12-25

Move every SGL crate to `0.23.0` together and commit the updated `Cargo.lock`.
This release publishes [`sgl-velox`](crates/sgl-velox/README.md) and
[`sgl-wgsl`](crates/sgl-wgsl/README.md) for the first time and requires
game-code, data, and settings updates in `sgl-3d`: DDGI is replaced by
automatic clipmapped voxel GI (remove `DynamicGiVolume` and
`set_dynamic_gi_volumes`, replace `DynamicGiQuality::Ultra` with `High` or
`Preset`, and update `DynamicGiReport` / `GpuTiming` readers), `Light` gains
`emits_into_gi: bool`, `Mobility::Moving` now only receives GI (use
`Mobility::MovingStructure` for moving blockers and emitters), `MorphWeight`
gains `name` and loses `Copy`, and character motion replaces earlier
matching/grounding helpers with `CharacterAnimator`, `MotionDatabase` (SGMM
v1), `MotionSource::Generated`, SGBP v2 named biped libraries, and SGTN v2
full-body transitions (rebake/retrain affected motion assets and update
exhaustive matches/literals). Other crates need no game-code, data, or settings
changes.

- `sgl-3d` voxel GI `voxelize_large` compute shader previously returned early before `workgroupBarrier()` on an atomic job-count check (failing WebGPU WGSL uniformity validation in Chromium) → now checks the job bound inside lane `(0, 0)` before the barrier and exits uniformly afterward. No game-code changes are needed.

- `sgl-3d` `Light` gains `emits_into_gi: bool` (default `true`) so fast-moving or decorative local lights can opt out of dynamic voxel GI injection and avoid invalidating the GI cache. Add `emits_into_gi: true` or `..Default::default()` to exhaustive `Light` literals.

- `sgl-3d` voxel GI now retains direct voxel radiance in toroidal brick storage and relights only entering bricks and bricks overlapping changed GI-emitting local lights on inner-cascade scrolls and local light edits. No game-code changes are needed.

- `sgl-3d` voxel GI direct-lighting visibility walks now bias one cell along the emitting face normal (and across cascade handovers) and test only axes crossed before reaching a local light, fixing grazing self-shadowing and ceiling/wall-mounted lamp self-occlusion. No game-code changes are needed.

- `sgl-3d` voxel GI removes the snapped near-layer `voxel_axial` override that caused discontinuous dark blotches and sub-pixel flicker on flat walls and floors in narrow interiors. No game-code changes are needed.

- `sgl-3d` voxel GI direct lighting and receiver escaped sky now gate sky and directional sun against `LightGrid` sky visibility (matching `D-211`). No game-code changes are needed.

- `sgl-3d` DDGI → automatic voxel GI (default `Off`), with brick/cell `DynamicGiReport` and [voxel pass `GpuTiming` groups](crates/sgl-3d/README.md) including `GI occupied faces` and `GI deferred resolve`. Procedural diffuse sky now updates immediately even with GI `Off`. Remove `DynamicGiVolume` and `set_dynamic_gi_volumes`, replace `Ultra` with `High` or opt into `Preset`, and update diagnostics readers.

- `sgl-3d` `GpuTiming` (`light culling before geometry`) — two-pass opaque frames previously ran the preliminary sky-depth cull whenever the scene held any decal → now skips it when no decal reaches the camera's frustum. No game-code changes are needed.

- `sgl-3d` `Mobility::Moving` now only receives dynamic GI. Use `Mobility::MovingStructure` for moving blockers and emitters.

- `sgl-3d` `biped` — SGBP v1 positional actions → v2 named libraries, `Controller`, natural layers and equipment. Retrain actions and repack, use `model.actions(&rig)?` and action names, and pass the reaching `Hand` to `Body::reach`.

- `sgl-3d` `CharacterAnimator` — search only → search or generated biped gait. Handle `MotionSource::Generated` in exhaustive matches. Recompile biped recipes and omit `--legs` when training their transitions.

- The `sgl-3d` [transition trainer](scripts/motion_compiler/README.md#train-in-betweens) now fits supporting foot positions and movement with `--actions`. Existing SGTN v2 weights still load. Retrain to use the new objective.
- `sgl-3d` [`MotionAdaptation`](crates/sgl-3d/docs/motion.md#terrain-and-travel) now checks across the width of the next step, eases foot release over gaps and steering into each swing, and preserves the recorded leg extension during airborne separation. No game-code changes are needed.
- `sgl-3d` [full-body transitions](crates/sgl-3d/docs/motion.md#learned-in-betweens) now span locomotion and actions. Retrain SGTN v1 weights as v2, load with `MotionTransitionModel::from_bytes` and move `with_transition_model(&model)` from the database to the actor. Use `play_from` to enter an action mid-take. Nonzero `MotionAdaptation::orientation` keeps legs apart and steadies the loaded shoe at action entry.
- `sgl-3d` [`MotionIntent` and `CharacterAnimator`](crates/sgl-3d/docs/motion.md#terrain-and-travel) now predict pivot exits, prefer compatible foot contacts with stride or orientation enabled and sample the planted sole with terrain enabled. Return point heights from `floor_height` if your game previously expanded each query to the whole shoe.
- `sgl-3d` adds an [offline compiler](crates/sgl-3d/docs/motion.md#offline-motion-compiler) for SGMM v1 locomotion and SGMT v1 actions. No game-code changes are needed.
- `sgl-3d` adds [`MotionIntent` and `MotionLean`](crates/sgl-3d/docs/motion.md#live-controls-and-torso-lean) for optional live input smoothing and torso pitch and bank. No game-code changes are needed.
- `sgl-3d` [`CharacterAnimator`](crates/sgl-3d/docs/motion.md#terrain-and-travel) now smooths swing, shoe tilt and step lift and keeps knees flexed with adaptation enabled. No game-code changes are needed.
- `sgl-3d` [`CharacterAnimator`](crates/sgl-3d/docs/motion.md#terrain-and-travel) adds optional terrain, stride, orientation and slope adjustments and action targets via `MotionTake::with_warp_window`. No game-code changes are needed.
- `sgl-3d` [`MotionDatabase`](crates/sgl-3d/docs/motion.md#database-format) replaces float rows with SGMM v1 and scores separately weighted features and queries. Re-bake locomotion databases from the original takes.
- `sgl-3d` adds [`Rig::node_index` and `Rig::morph_index`](crates/sgl-3d/docs/motion.md#bind-once) for named bindings. `MorphWeight` gains `name` and loses `Copy`. Add `name: None` to unnamed literals and borrow or clone weights.
- `sgl-3d` `CharacterAnimator::tick` now skips a failed hand target instead of resetting the actor. No game-code changes are needed.
- [`sgl-velox`](crates/sgl-velox/README.md) adds a separately selectable 3D renderer with its own scene and frame inputs. Both renderers check game shader loops using [`sgl-wgsl`](crates/sgl-wgsl/README.md). No game-code changes are needed.
- `sgl-3d::animation` replaces unreleased SGLM, `Inertializer` and separate matching, grounding and observation calls with [`CharacterAnimator`](crates/sgl-3d/docs/motion.md). Bake or load grounded takes, call `tick` at 60 Hz with `CharacterHooks`, play actions with `play` and render `pose()`.

## 0.22.0 — 2026-12-20

Move every SGL crate to `0.22.0` together and commit the updated `Cargo.lock`.
This release requires game-code updates in `sgl-3d` and `sgl-audio`: in
`sgl-3d`, `Scene::update_effects` now takes `&[GlowBatch]` (moving `uv` onto
`Glow`), `SpringBonesError::NotChild` is renamed to `NotDescendant`, shader
inputs may no longer alias a view's composite or temporal composition mask,
built-in HDR effect sampled textures rise from 3 to 7, `PrimarySun` is a
reserved WGSL module name (`SurfaceContext` and `EffectContext` gain `sun_dir`
and `sun_color`), and exhaustive literals/matches must be updated for
`SurfaceMaterial`, `asset::Material`, `Rig`, `Chain`, `Sheet`, `ParticlePool`,
`SpriteBatch`/`Sprite`, `SpriteFacing`, `ColliderShape`, `ChainField`,
`SpringBonesError`, and `SceneError`. In `sgl-audio`, add `region: None` to
exhaustive `Oneshot` and `EmitterState` literals. Other crates need no
game-code, data or settings changes.

- `sgl-3d` `Pose::add` now ignores infinite weights as well as NaN. No game-code changes are needed.
- `sgl-3d` adds masked pose layers, limb IK, look-at and per-bone spring forces. No game-code changes are needed.
- `sgl-3d` adds sheet stiffness, diagonal links and plane collisions including `VRMC_springBone_extended_collider` 1.0 planes. Add `..Sheet::default()` to sheet literals, use `PartialEq` for sheets and handle `ColliderShape::Plane` and `SpringBonesError::SheetStiffness` in exhaustive matches.
- `sgl-3d` adds `Scene::add_scatter` and `remove_scatter` for immutable GPU-instanced rigid models with per-placement shader data, distance fade and optional raster shadows. Add `InvalidScatter` and `UnknownScatter` to exhaustive `SceneError` matches.
- `sgl-3d` material outlines → optional scene-linear ink on opaque and masked meshes. Add `outline: None` to exhaustive `asset::Material` and `SurfaceMaterial` literals and handle the new outline errors.
- `sgl-3d` `asset::Material` and `SurfaceMaterial` gain optional lit `toon` shading. Add `toon: None` to exhaustive literals to retain PBR.
- `sgl-3d` now rejects shader inputs that alias a view's composite or temporal composition mask. Copy diagnostic textures before using them as inputs.
- `sgl-3d` `Scene::update_effects` takes additive or blended `GlowBatch`es with optional WGSL shading. Wrap existing vertices in `&[GlowBatch::new(&vertices)]`, move tapered `uv` to `Glow`, and set other vertices' `uv` to `[0.; 2]`.
- `sgl-3d` extends `ParticlePool` with spin, lifetime colour, and atlas animation, and sprites with soft intersections and velocity facing. Use constructor defaults for new fields in complete literals and handle `SpriteFacing::Velocity` in exhaustive matches.
- `sgl-audio` adds `AudioEngine::load_pcm` for generated mono or interleaved stereo samples. No game-code changes are needed.
- `sgl-audio` on Web Audio now plays clips shorter than one pitched output step instead of dropping them. No game-code changes are needed.
- `sgl-audio` adds `ClipRegion` to select part of a clip for playback or looping. Add `region: None` to complete `Oneshot` and `EmitterState` literals to keep whole-clip playback.
- `sgl-3d` glTF import now falls back to an absent vertex tangent (`[0.0; 4]`) for finite zero-length authored `TANGENT` entries on non-anisotropic materials instead of rejecting the asset. No game-code changes are needed.
- `sgl-3d` WGSL `SurfaceContext` and `EffectContext` gain `sun_dir` and `sun_color` for the first active directional light (`PrimarySun` is now a reserved WGSL module name). Append both `vec3<f32>` arguments to positional context constructors; shaders that only read the supplied contexts need no changes.
- `sgl-3d` HDR effects gain `effect_normal`, `effect_mask`, and `Scene::set_instance_effect_mask`; built-in HDR effect sampled textures increase from 3 to 7. Pack excess game textures together, rename conflicting WGSL helpers, and test `DiagnosticTarget::Motion` alpha with `> 0` for valid depth motion.
- `sgl-3d` imports `VRMC_springBone` 1.0 into `Rig::springs` and adds `SpringBones::from_rig`, `step_with`, and `Chain::max_angle`. Add `springs: Default::default()` and `max_angle: None` to complete `Rig` and `Chain` literals. Replace `SpringBonesError::NotChild` with `SpringBonesError::NotDescendant` and cover new `SpringBonesError` variants and `ChainField::MaxAngle` in exhaustive matches.

## 0.21.0 — 2026-12-19

Move every SGL crate to `0.21.0` together and commit the updated `Cargo.lock`.
This release requires game-code updates in `sgl-3d`: `RenderPreset` expands to
three tiers (`Low`, `Medium`, `High`), quality enums gain `Preset` variants,
preset helpers (`Antialiasing::resolve`, `Bloom::enabled`,
`SoftShadows::enabled`, `RayTracedShadowQuality::resolve`) now take
`RenderPreset`, and `Antialiasing::Preset` resolves to `Fsr3` (with `Taa`
fallback) across all three tiers. Update exhaustive struct literals for
`Settings`, `SurfaceMaterial`, `asset::Material`, `PlanarReflector`, and `Sky`,
extend exhaustive matches on `SceneError`, `ShaderError`, and
`DiagnosticTarget`, and keep Basic-tier material shaders within 16 sampled
textures per stage. Other crates need no game-code, data or settings changes.

- `sgl-3d::settings::RenderPreset` expands from two tiers to three (`Low`, `Medium`, `High` default), adds `Preset` variants (default where quality already scaled with preset, opt-in beside `Off` default for `AmbientOcclusionQuality` and `ScreenSpaceReflections`), resolves `Antialiasing::Preset` to `Fsr3` on all three tiers (with `Taa` fallback), and changes `Antialiasing::resolve`, `Bloom::enabled`, `SoftShadows::enabled`, and `RayTracedShadowQuality::resolve` to take `RenderPreset`. Pass `settings.preset` to those helpers and update exhaustive matches on `RenderPreset` and quality enums.
- `sgl-3d::settings::AmbientOcclusionQuality::Low` now evaluates at half resolution (one full-resolution receiver per 2×2 block, 18 B/px) with depth/normal bilateral upsampling and temporal accumulation on targets ≥16×16. No game-code changes are needed.
- `sgl-3d` non-reflected outer directional shadow cascades (`index >= 2`) under fixed filtering now reserve their sampling margin and snap to a coarser whole-texel grid so `S-37` skips static outer cascade redraws during smooth camera motion. No game-code changes are needed.
- `sgl-3d::graphics_device::features` now requests `wgpu::Features::SHADER_F16` where the adapter supports it (native and WebGPU `shader-f16`) to narrow bounded workgroup tiles with an automatic FP32 fallback, and `graphics_device::device_descriptor` combines feature and limit requests. No game-code changes are needed.
- `sgl-3d::Settings::occlusion_culling` now runs on WebGPU's four-storage-texture floor (using three 4-level depth-pyramid passes where devices offer fewer than six storage textures per stage). No game-code changes are needed.
- `sgl-3d` `Scene::set_water_medium` / `WaterMedium` adds an optional bounded underwater waterline to transmitting receivers, including submerged views, local waves inside a larger ocean, shore damping, wet-lens crossings, scattering on refraction misses, and the `waterline` and `water shore` GPU timing groups. No game-code changes are needed.
- `sgl-3d` adds `Scene::add_ocean` and the `ocean` GPU timing group. Add `ocean: OceanQuality::Off` to exhaustive `Settings` literals.
- `sgl-3d::Scene::add_water_field` adds persistent local waves, async surface samples, and the `water field` GPU timing group. No game-code changes are needed.
- `sgl-3d::Scene::set_water_caustics` adds optional directional focusing and the `water caustics` GPU timing group. Add `water_caustics: CausticsQuality::Off` to exhaustive `Settings` literals.
- `sgl-3d::PlanarReflector` accepts a clip retreat in metres. Add `clip_margin: None` to exhaustive `PlanarReflector` literals for automatic retreat.
- `sgl-3d` `SurfaceMaterial` adds optional detail normals and wetness (`micro_detail`, `wetness`), `ray_alpha_cutoff` for blended ray coverage, `SurfaceContext` pixel footprints and `sgl_filter_roughness`, and extends `SurfaceMaterial::planar_reflector` from opaque and masked surfaces to lit transmitting `Blend` receivers (adding the `planar receiver filter` timing group alongside SSR). Add `micro_detail: None`, `wetness: None`, and `ray_alpha_cutoff: None` to exhaustive `SurfaceMaterial` literals and `detail_image: None` to exhaustive `asset::Material` literals.
- `sgl-3d::Sky` gains optional WGSL radiance layers. Add `layer: None` to exhaustive `Sky` literals and handle `UnknownSkyLayer` and `SkyLayerParameters` in exhaustive `SceneError` matches.
- `sgl-3d` adds `Scene::set_ray_emission` (optional linear HDR texture or procedural WGSL ray emission) and GPU material displacement alongside opt-in `Scene::set_instance_ray_positions` (rays use rest positions otherwise), adding `ray emission mips`, `ray emission bake`, `ray material vertices`, and `ray displaced triangles` GPU timing groups. Add `InvalidRayDisplacement` to exhaustive `SceneError` matches.
- `sgl-3d::ParticlePool` (`Scene::add_particle_pool`, `step_particle_pool`, `remove_particle_pool`) adds device-resident fading orb or sprite particles and the `particle simulation` and `particle culling` GPU timing groups. Extend exhaustive `SceneError` matches for particle errors.
- `sgl-3d` `Scene::update_fog_fields` adds local 3D density and emission alongside fog boxes. Set `fog_fields: true` in exhaustive `Settings` literals.
- `sgl-3d` `Scene::add_shader` and `add_hdr_effect` accept optional GPU textures and read-only buffers through `ShaderSource::with_resources`, validate wet blends, and cap Basic materials at 16 sampled textures per stage; vertex shaders retain motion from intact inputs when another input loses its history. Pack extra fragment inputs into one texture, rename helpers reported by `NameTaken`, and extend exhaustive `SceneError`, `ShaderError`, and `DiagnosticTarget` (`TemporalComposition`) matches.
- `sgl-3d` `WorldSpaceReflections` stabilizes half-resolution reflections on glossy pixels beside rough ones and keeps grazing reflections above opaque surfaces. No game-code changes are needed.
- `sgl-3d::CaptureSession` and `CaptureSample` add offline HDR stills and video from multiple samples per frame, optional `warmup` preview frames, `CaptureSample::{count, is_first, is_last}`, and the `capture accumulate` and `capture resolve` GPU timing groups. No game-code changes are needed.
- `sgl-capture::VideoWriter::open_with_audio` adds optional WAV-to-AAC muxing. No game-code changes are needed.

## 0.20.0 — 2026-12-17

Move every SGL crate to `0.20.0` together and commit the updated `Cargo.lock`.
This release breaks direct `sgl-post-fx` `TemporalAntiAliasing` callers,
updates `sgl-3d` ray diagnostics (`Diagnostics::ray_tracing` and
`DynamicGiReport::{primary, visibility}`), and changes `sgl-3d`'s
`RenderPreset::High` default antialiasing from native TAA to FSR3 Quality
(falling back to TAA where unsupported): request
`graphics_device::fsr_features(&adapter)` to run FSR3, or set
`Antialiasing::Taa` to keep native TAA. Other crates need no game-code, data or
settings changes.

- `sgl-3d` `Antialiasing::Preset` on `RenderPreset::High` now resolves to `Antialiasing::Fsr3` (`FsrQuality::Quality`, falling back to `Taa` where unsupported) instead of `Antialiasing::Taa`; `RenderPreset::Low` stays `Smaa`. Request `graphics_device::fsr_features(&adapter)` to run FSR3, or set `Antialiasing::Taa` to keep native TAA.
- `sgl-3d` `Antialiasing::Fsr3` updates to `sp-fidelity` 0.3.8, eliminating steady-state GPU resource allocations, limiting colour history per channel, reducing thin-edge flicker and fixing viewport border clamping, prior luma jitter drift and single-hue HDR filament colour shifts. No game-code changes are needed.
- `sgl-3d` `Antialiasing::Taa` now updates continuously, preserves constant HDR channels at contrasting edges, retains detail through visibility changes and refreshes pure sky on backdrop edits; isolated wires can dim when jitter misses them. No game-code changes are needed.
- `sgl-post-fx` `TemporalAntiAliasing` replaces feature flags, feedback settings and `camera_moved` (now detected internally) with one continuous resolve that preserves constant HDR channels; `TemporalAntiAliasingAttribs` drops `Pod`/`Zeroable`. Use `taa.prepare_resources(&device, &context, index)`, pass `(device, masks)` to `prepare_responsive_variant`, supply motion and red-channel [masks](crates/sgl-post-fx/README.md#native-taa-inputs) and use the input on `Pending`.
- `sgl-3d` temporal motion and invalidation now write zero motion for identical clip positions at varying depths, clear stale TAA and FSR3 colour behind hidden and removed meshes and after `Scene::set_material` base RGB, emission or unlit mode edits, and mark a published live reflection probe's influence bounds. No game-code changes are needed.
- `sgl-3d` hardware rays now budget recurring deformed BLAS rebuilds (retaining a coherent last-built pose snapshot when deferred while keeping raster animation current). No game-code changes are needed.
- `sgl-3d` diagnostics add `Diagnostics::ray_tracing` and `Renderer::take_ray_reports` and replace `DynamicGiReport`'s `visibility_rays`, visit and `exhausted_queries` fields with `DynamicGiReport::{primary, visibility}` (`RayWork`). Add `ray_tracing: false` (or `..Default::default()`) to exhaustive `Diagnostics` literals and migrate `visibility_rays` readers to `visibility.rays` (`u64`).
- `sgl-3d` `graphics_device::{features, limits}` now request native texture and sampler arrays where available so ray hits share raster views. No game-code changes are needed.
- `sgl-3d` `WorldSpaceReflections` filters glossy hits by roughness and distance instead of always sampling level 0, and `WorldSpaceReflections::All` skips screen-space tracing with hardware rays and no blended receivers. No game-code changes are needed.
- `sgl-3d` `Settings::ray_traced_shadows` keeps local shadows on opaque surfaces when the atlas overflows. No game-code changes are needed.

## 0.19.0 — 2026-12-12

Move every SGL crate to `0.19.0` together and commit the updated `Cargo.lock`.
Games using SGL3D baked diffuse lighting or irradiance volumes must migrate
to live lighting. Rebuild prepared meshes and update exhaustive
`MaterialOverride` literals and `SceneError` matches. On Basic, check
`Settings::dynamic_gi` if the scene provides ray data. Other crates need no
game-code, data or settings changes.

- `sgl-3d` removes baked diffuse lighting. Drop `FrameInput::baked_lighting`, `DisabledLayers::baked_lighting`, `Light::baked`, lightmaps, irradiance atlases and ambient cubes. Remove `asset::Vertex` fields `lightmap_uv` and `lightmap_bounds` and rebuild prepared meshes. Keep material UV1 and both baked and live specular probes.
- `sgl-3d` replaces irradiance volumes with a live `LightGrid` for game-propagated lighting. Use `Scene::set_light_grid`, then upload `PreparedLightRegion` updates through `Scene::write_light_cells` with one RGB irradiance and one sky visibility per `LightCell`.
- `sgl-3d::SceneError` drops `StaticInstance` and the baked lighting and irradiance errors. Update exhaustive matches to handle `InvalidLightGrid`, `InvalidLightRegion` and `LightRegionOutside`.
- `sgl-3d` adds `MaterialOverride::emits_into_gi`. Add `emits_into_gi: true` to exhaustive literals or use `..Default::default()`. Set it to false for fixtures already represented by an analytic light.
- `sgl-3d` honours `Settings::dynamic_gi` on Basic with scene ray data. Set `DynamicGiQuality::Off` to keep it off.
- `sgl-3d` adds `DynamicGiVolume::covering` to fit a region and `Scene::dynamic_gi_coverage` to find the finest enclosing grid. Oversized grids now return `DeviceLimit`. No game-code changes are needed.
- `sgl-3d` preserves the red channel in dynamic GI rays on Apple M5 Metal (#1099). No game-code changes are needed.
- `sgl-3d` dynamic GI settles small grids together on load or teleport, prioritizes local edits and shares the ray budget with small emitters. Probe placement and lighting stay steadier during movement, light changes and reflection refreshes. Occluded and waking probes leak less light through walls (#1083, #1084). No game-code changes are needed.
- `sgl-3d` directional cascades and ray-traced directional shadows now block light on both sides of single-sided casters and reduce leaks at thin junctions. Use `Material::casts_directional_shadow` to opt out. No game-code changes are needed.
- `sgl-3d` reclaims local shadow slots under pressure and uses a separate shadow atlas for live reflections. Unplaced casters keep only the light allowed through a full shadow. No game-code changes are needed.
- `sgl-3d` adds `View::sky_environment_pending()` for scheduling live reflection refreshes. No game-code changes are needed.
- `sgl-3d` limits Velvet mirror reflections to roughness below 0.4, fading from 0.3. No game-code changes are needed.
- `sgl-3d` fixes a Metal pipeline compilation failure when contact shadows and world-space reflections run together. No game-code changes are needed.
- `sgl-3d` keeps screen-space ambient occlusion out of indirect light sampling, preserves isolated surfaces, rejects stale shading at depth corners and keeps history across equivalent clamped radii. Bloom has a narrower halo. No game-code changes are needed.
- `sgl-3d` shares identical decoded, prepared and compressed material maps and their ray data across uploads so more streamed geometry fits within WebGPU limits. No game-code changes are needed.

## 0.18.0 — 2026-12-11

Move every SGL crate to `0.18.0` together and commit the updated `Cargo.lock`.
This release requires game-code changes for callers of `sgl-audio::spatialize`,
direct Crystal SSR users of `sgl-post-fx`, and games using exhaustive literals
for the affected `sgl-3d` and `sgl-audio` types. SGL3D diagnostic clients
that read `SourceId` with world-space reflections and frame probing disabled
must opt in to capture. Other games can update their dependencies as-is.

- `sgl-post-fx` and `sgl-3d` Crystal SSR, reflection composition, and depth history (#1076, [D-196](specs/decisions.md), [provenance](crates/sgl-post-fx/PROVENANCE.md)): replaces fragment SSR and the `DiligentFX inputs` copy with tiled WebGPU compute and ping-ponged depth, improves temporal rejection and filtering, and uses smaller storage formats where supported. Reflection source completion reuses the traced fallback and packs its outputs into a fragment pass. Crystal frames gain `SSR inputs` and `SSR half-resolution tiles` in `GpuTiming`. Direct post-fx callers must implement `PipelineCompiler::compile_compute`, handle `Resource::{StorageTexture, StorageBuffer}`, remove `DepthStencilStateDesc` and `copy_texture_depth`, and add `far_plane_depth`, `padding0`, and `motion_scale` (or `..Default::default()`) to `ScreenSpaceReflectionAttribs` literals. No SGL3D game-code changes are needed.
- `sgl-post-fx` and `sgl-3d` motion blur and opaque lighting: motion blur coalesces tile reduction and adapts its sample spacing continuously to motion. Opaque lighting specializes spot lights and single-face cube soft shadows. No game-code changes are needed.
- `sgl-3d` opaque G-buffer and `Diagnostics::capture_source_id` (#1075, [D-195](specs/decisions.md)): compacts fused opaque color MRTs from 60 B/px to 34 B/px uncoated / 36 B/px coated (`Rg8Unorm`/`Rgba8Unorm` `MATERIAL`, `Rg11b10Ufloat` `AMBIENT` with `Rgba16Float` fallback, 30,720-code `(multiscatter_share, albedo, sky_visibility)` in `COLOR.a`, omitted `anisotropy`/`source_id` attachments with `1×1` stand-ins), adds `MATERIAL_UNLIT` early-out and fused `surface_reflectance` deduplication, and gates `DiagnosticTarget::SourceId` on `world_space != Off || frame_probe || Diagnostics::capture_source_id` (feature `diagnostics`, default `false`). Add `capture_source_id: false` (or `..Default::default()`) to exhaustive `Diagnostics` struct literals and set `capture_source_id: true` in diagnostic harnesses that read `DiagnosticTarget::SourceId` without world-space reflections or `frame_probe`.
- `sgl-3d` ray-traced shadows (#1079, [D-194](specs/decisions.md)): prunes baked lights from ray-traced shadow slots when no visible opaque/masked receiver taking baked lights is in range (`S-39`), adds per-workgroup 3D AABB slot culling in `traced_trace.wgsl`, and dispatches À-Trous denoiser filter passes indirectly over non-cleared penumbra groups only. No game-code changes are needed.
- `sgl-3d` local lights and shadows (#1074, [D-193](specs/decisions.md)): pre-culls rectangle lights wholly below base and coat horizons before shadow/LTC evaluation, exits soft-shadow pre-checks on the first mixed cardinal tap, removes per-tap cube-shadow depth round-trips, splits `surface_rect_light` into direct base plus optional coat lobes, and skips moving-caster face copies for movers that cast nothing. No game-code changes are needed.
- `sgl-3d` `Settings::ambient_occlusion` and `graphics_device::features` ([D-189 and D-192](specs/decisions.md)): XeGTAO now preserves history on grazing surfaces under TAA/FSR3 jitter and smooths specular occlusion at grazing angles. Its depth pyramid uses `R16Float` storage writes when supported, with a core-WebGPU `R32Float` fallback. Temporal history depth and anti-lag share one `R32Uint` word, and reprojection reads use texture gathers. No game-code changes are needed.
- `sgl-3d` `geometry::TriangleBvh` and `geometry::obstructed_distance` (#1080): adds a 4-wide unquantized SIMD SAH BVH (`TriangleBvh::new`, `from_meshes`, `obstructed_distance`) for zero-allocation CPU ray queries over static collision/camera meshes and removes per-triangle `sqrt` from `obstructed_distance` using an `f64` squared-determinant cutoff. No game-code changes are needed; callers querying large meshes repeatedly can build a `TriangleBvh` once and reuse it.
- `sgl-3d` local soft shadows (`Settings::soft_shadows`, [D-191](specs/decisions.md)): removes the 128-texel atlas slot cutoff (`SOFT_SHADOW_LEAST_FACE_TEXELS`) so point and spot lights in 128- and 64-texel atlas slots keep their contact-hardening penumbra instead of popping between soft PCSS and hard Castaño '13 shadows across slot reallocations; lights whose widest penumbra lies within the fixed filter's radius still take the fixed filter continuously. No game-code changes are needed.
- `sgl-3d` `AmbientFloor` and `FrameInput::ambient_floor` (#1073, [D-190](specs/decisions.md)): adds an opt-in viewer-distance-attenuated hemisphere fill for sky-occluded interiors (`AmbientFloor::DEFAULT` is off with `intensity: 0.`), weighted by `saturate(1 - sky_visibility)`, attenuating smoothly from `near_distance` to `far_distance` down to `far_scale`, and evaluated solely in camera views (excluded from DDGI probe hits and static reflection probe captures) identically across inline and deferred GI. Add `ambient_floor: AmbientFloor::DEFAULT` to exhaustive `FrameInput` struct literals, or use `FrameInput::new`.
- `sgl-audio` `Spatialization`, `AudioEngine::set_spatialization` and `SpatialMix::direction` (#1046): adds an opt-in `Spatialization::Binaural` headphone mode (measured HRTFs; default `Stereo` is unchanged), `spatialize` takes a fifth `Spatialization` argument, and `SpatialMix` gains `direction`. Pass `Spatialization::Stereo` to `spatialize` and add `direction` to `SpatialMix` struct literals.
- `sgl-3d` `IrradianceVolume` and `IrradianceVolumeRole` (#1072, [D-188](specs/decisions.md)): adds `IrradianceVolumeRole::{Override, Baseline}` (default `Override`) and `IrradianceVolume::{role, step, DEFAULT}` (`step` finite in `0.0..=1.0` for plateau cell stepping, `0.0` bit-identical to trilinear); `Baseline` places the volume beneath dynamic GI cascades (flooring diffuse GI at the volume's light, capping sky visibility, handing over outside cascades and in occluded probe cells across inline and deferred GI, and sky-gating directional lights and escaped DDGI probe rays). Add `..IrradianceVolume::DEFAULT` to `IrradianceVolume` struct literals.

## 0.17.0 — 2026-12-10

Move every SGL crate to `0.17.0` together and commit the updated `Cargo.lock`.
This release requires game-code or packaging changes for games using `sgl-audio`
(`ClipId` handles and new `EmitterState`/`Oneshot` fields), `sgl-input`
(`Gamepads::poll` returning `&[Event]`), `sgl-2d` (`SpriteInstance::underlay`),
`sgl-3d` (`ScreenSpaceIndirect` removal, cascaded `Scene::set_dynamic_gi_volumes`,
`DynamicGiQuality::Ultra`, and `diagnostics` fields/`R32Uint` AO target),
direct `sgl-post-fx` callers (`PostFXContext` / `RenderAttributes` /
`TemporalAntiAliasingAttribs`), and `sgl-webgpu` browser bundles (shipping the
generated `snippets/` directory). Games using none of those APIs need no code,
data, or settings changes.

- `sgl-3d::readback`, `View::read_output*`, and new `sgl-capture` crate (#899, [D-187](specs/decisions.md)): exports fallible shipping-build output texture readback (`OutputFrame`, `ReadbackError`, `read_output_texture_async`, native `read_output_texture` / `capture_output_texture`, plus surface-transfer-aware `View::read_output_async` / `read_output` / `capture_output` for `Rgba8*`, `Bgra8*`, and `Rgba16Float`) and adds the zero-dependency `sgl-capture` crate (`VideoConfig`, `VideoQuality`, `VideoError`, native `VideoWriter` via `ffmpeg`) for fixed-rate offline MP4 capture. No game-code changes are needed.
- `sgl-core::replay` (#900): adds zero-I/O deterministic per-step session input recording and replay (`Recorder`, `Recording`, `Replayer`, `ReplayHeader`, `ReplayInput`, `ReplayError`, `ReplayDrift`) with canonical RLE binary encoding (`SGLR` v1), version-tag validation, and state-digest drift verification. No game-code changes are needed.
- `sgl-audio` clips, buses, pitch, muffling, room reverb, and master peak limiter (#1048, #1047, #1044, #1045): `AudioEngine::load_clip` now returns a stable `ClipId` used by `EmitterState::clip` and `play_oneshot*` instead of a clip name (`EmitterState` is now `Copy`); adds `Bus` (`set_bus_volume`/`set_bus_muted`/`set_bus_paused`), `Reverb` (`OFF`, `SMALL_ROOM`, `HALL`, `CAVERN`, `set_reverb`/`reverb`/`emitter_reverb`), `play_oneshot_with(clip, Oneshot)`, `clip_id`, `retain_emitters_by`, `emitter_cutoff_hz`, `doppler_pitch`, `lowpass_cutoff_hz`, and `EmitterState` fields `bus`, `pitch`, `start_phase`, `occlusion`, `air_absorption`, and `reverb`; the master output now passes through an always-on peak limiter (was unlimited) and native voices play at the output device's rate. Keep each `load_clip` result and pass it where the name went (`clip_id(name)` finds a loaded one), and add `..EmitterState::default()` / `..Oneshot::default()` to struct literals.
- `sgl-input` `Gamepads` (`poll` and controller rumble, #1069, #1070): `Gamepads::poll` now returns a reused `&[Event]` slice valid until the next poll instead of `Vec<Event>`, and `Gamepads::set_rumble(id, Rumble::new(strong, weak, duration)) -> bool` adds bounded dual-motor controller rumble (`Rumble::STOP`, `Rumble::MAX_DURATION` = 5 s) on macOS, Windows, Linux, and the browser. Iterate with `for &event in pads.poll()` and copy (`.to_vec()`) to retain events past the next poll.
- `sgl-2d` `ui::Slider` / `UiFrame::slider` (#1071): adds a horizontal slider widget with pointer capture (`Ui::pointer_captured`), optional step snapping, clipped label/value display, keyboard `Left`/`Right`/`Home`/`End` navigation, and disabled focusability for `tooltip_for`. No game-code changes are needed.
- `sgl-2d` `SpriteInstance`, `TextRenderer`, and `canvas` (#1063, [D-173](specs/decisions.md)): `SpriteInstance` gains `underlay: Option<Underlay>` (add `underlay: None` or use `..SpriteInstance::new(texture, pos)`); unrotated opaque text outlines up to 4 px draw via `underlay` instead of ring quads; 1×1 white sprites batch without switching texture pages; same-size texture re-uploads write dirty rects (retaining a CPU copy up to 4 MiB); unlit gamma frames skip world/light target allocation; shadowed lights pack 4 per `Rgba8Unorm` (`light::SHADOW_MASK_FORMAT`, was `R8Unorm`) mask pass.
- `sgl-3d` removes screen-space indirect light (`settings::ScreenSpaceIndirect`, `Settings::screen_space_indirect`, `FrameInput::screen_space_indirect_radius`, [D-158](specs/decisions.md)): delete those fields from `Settings` and `FrameInput` and use `Settings::dynamic_gi` with `Scene::set_dynamic_gi_volumes` alongside `Settings::ambient_occlusion`.
- `sgl-3d` dynamic GI (`Scene::set_dynamic_gi_volumes`, `DynamicGiQuality::Ultra`, #1042, #1043, #1049, #1054, #1055, [D-166](specs/decisions.md), [D-169](specs/decisions.md), [D-177](specs/decisions.md), [D-178](specs/decisions.md), [D-186](specs/decisions.md)): dynamic GI now accepts up to four cascaded volumes, finest first (`DYNAMIC_GI_MAX_CASCADES`), replacing `set_dynamic_gi_volume(&device, Option<DynamicGiVolume>)` and `dynamic_gi_volume()` with `set_dynamic_gi_volumes(&device, &[DynamicGiVolume])` and `dynamic_gi_volumes()`; origins unsnapped to the lattice scroll smoothly without resetting probes, and `DynamicGiReport` gains `cascade`. Adds opt-in `DynamicGiQuality::Ultra` (512 rays/probe, 65,536-ray frame budget; add `Ultra` to exhaustive `match`es), ray-mip material sampling (increasing ray-image buffer memory by 1/3–2/3), importance-weighted multi-light hit sampling, cell-selection normal bias against void leaks, geometry-aware tangent-plane probe suppression and horizon-clamped reflection-lobe sky visibility, and deferred opaque GI sampling inside `reflection source completion`. `DisabledLayers` gains `deferred_gi` and `Diagnostics` gains `capture_dynamic_gi_light` (gating `DiagnosticTarget::DynamicGiLight`); add both fields to struct literals or use `..Default::default()`.
- `sgl-3d` ambient occlusion (`Settings::ambient_occlusion`, #1043, #1049, #1054, [D-161](specs/decisions.md), [D-169](specs/decisions.md), [D-178](specs/decisions.md), [D-186](specs/decisions.md)): WebGPU browsers now compile and run XeGTAO, AO computes world-space bent normals in every AO view (driving Filament `SpecularAO_Cones` in source completion/composition alongside deferred dynamic GI), and `DiagnosticTarget::AmbientOcclusion` is now one packed `R32Uint` word per pixel (was `R32Float`): decode it with `diagnostics::ambient_visibility`. No other game-code changes are needed.
- `sgl-3d` reflections (#1049, #1056, [D-181](specs/decisions.md), [D-186](specs/decisions.md)): `WorldSpaceReflections::All` resolves escaped full-scene rays directly from the sharp reflection environment scaled by `SurfaceMaterial::environment_scale` (`alpha = 1`, far virtual depth), world-space reflections denoise only active ray tiles, Velvet's hi-z and roughness filter run as one compute pass (`GpuTiming` entry) each, and reflected views below `PlanarReflections::Full` use `FogQuality::Low`. No game-code changes are needed.
- `sgl-3d` compute passes (#1062, [D-184](specs/decisions.md)): untimed frames consolidate volumetric fog, Velvet, dynamic GI updates, ray-traced shadows, and world-space reflection rays/denoise into one compute pass each; timed frames keep every `GpuTiming` group using fewer entries (`ambient occlusion` 1, `world reflection denoise` 1, `ray-traced shadow filter` 1 per 4-slot group). No game-code changes are needed.
- `sgl-post-fx` `TemporalAntiAliasing` and `sgl-3d` TAA (`Antialiasing::Taa`, #1065, #1066, [D-159](specs/decisions.md)): adds continuous-depth shading-change rejection so textured edges respond to light changes without losing resting silhouette stability, alongside faster `textureGather` resolve paths. No game-code changes are needed.
- `sgl-3d` lights and decals (#1053, [D-183](specs/decisions.md)): camera lights and decals are culled on the GPU into 32-pixel screen tiles over opaque depth, and decals test exact boxes rather than bounding spheres. `GpuTiming` gains `light culling` and (in two-pass opaque frames with decals) `light culling before geometry`. No game-code changes are needed.
- `sgl-3d` scene upkeep, deform and culling (#1061, #1067, [D-182](specs/decisions.md)): coalesces instance uploads, deforms all meshes in one dispatch, eliminates remaining steady-state frame allocations across HW-RT skinning, local shadow eviction, and WebGPU FSR (reporting post-frame WebGPU FSR validation errors via `Renderer::fsr_error`), and fixes small-view WebGPU occlusion-culling pyramid bindings. No game-code changes are needed.
- `sgl-3d` directional shadow cascades and scene geometry (#1052, [D-163](specs/decisions.md), [D-180](specs/decisions.md)): cascades batch static clustered casters as hardware-indexed draws at any instance count, pack vertex tangent frames as quaternions, and trim geometry-pass interpolants. No game-code changes are needed.
- `sgl-3d` volumetric fog and procedural sky (#1058, [D-179](specs/decisions.md)): the fog stage runs after the opaque stage (bounding froxel columns by opaque depth, so `fog *` `GpuTiming` groups follow opaque), skips fog-only directional cascades under HW-RT shadows when `fog_energy <= 0.001`, and retains the procedural sky atlas across resizes and same-sky `camera_cut`s. No game-code changes are needed.
- `sgl-3d` opaque stage (#1051, [D-176](specs/decisions.md)): the fused form runs a depth prepass before the fused lit pass (retaining the fused form under occlusion culling and contact shadows) and draws the sky last in the final opaque pass. `GpuTiming` gains `depth prepass` and `depth prepass late`, and drops `sky`. No game-code changes are needed.
- `sgl-3d` post, motion blur and depth of field (#1059, [D-175](specs/decisions.md)): folds bloom composition into `tone map` (`bloom` no longer times the mix), writes SMAA directly to output when unscaled and unsharpened, and reduces motion-blur and DoF tiles in one pass each. No game-code changes are needed.
- `sgl-3d` transparent stage (#1060, [D-174](specs/decisions.md)): fuses masked-sprite colour, blended surfaces/sprites, glow, and mist into one render pass per target and builds transmission mips in one compute pass; `GpuTiming` replaces `blended` with `transparent`. No other game-code changes are needed.
- `sgl-3d` shadows and software ray tracing (#1050, [D-160](specs/decisions.md), [D-162](specs/decisions.md), [D-164](specs/decisions.md), [D-165](specs/decisions.md), [D-171](specs/decisions.md)): optimizes soft-shadow filtering (blue-noise sampling, wide-penumbra tap scaling, and fixed-filter fallback on 64/128-texel atlas slots), ray-traced shadow denoising, contact shadows, and 4-wide QBVH software ray traversal. No game-code changes are needed.
- `sgl-post-fx` `post_fx_context` and `TemporalAntiAliasingAttribs` (#1057, [D-172](specs/decisions.md)): temporal passes reproject depth inline, removing `PostFXContext::get_reprojected_depth`, `FeatureFlags::HALF_PRECISION_DEPTH`, and `RenderAttributes::{curr_depth_buffer_srv, camera_attribs_cb, pass_timestamps}`; `curr_camera` and `prev_camera` are now `&CameraAttribs` (were `Option`), `prepare_resources(&desc, flags)` drops `&device`, and `TemporalAntiAliasingAttribs` gains `motion_scale` (default `[1, 1]`; pass `[2, -2]` for +y-down UV motion). In `sgl-3d`, `GpuTiming` drops `DiligentFX reprojected depth`.
- `sgl-webgpu` (#1064, [D-170](specs/decisions.md)): eliminates per-call JS object/typed-array allocations across passes, encoders, buffer writes, dynamic offsets, and submits. `wasm-bindgen --target web` now emits a `snippets/` directory beside the game's `.js` and `.wasm`; ship and serve the whole output directory. No game-code changes are needed.
- Workspace `[profile.release]` and `[profile.bench]` now set `overflow-checks = false` to match `[profile.web]` and standard game release builds (`dev` and `test` retain `overflow-checks = true`; [D-185](specs/decisions.md)). No game-code changes are needed.

## 0.16.0 — 2026-12-06

Move every SGL crate to `0.16.0` together and commit the updated `Cargo.lock`.
This release requires changes for games using FSR2 (`Antialiasing::Fsr2`,
`FsrVersion`, or `Antialiasing::fsr()`) and for direct `sgl-post-fx` callers
constructing `RenderAttributes` with `neighborhood_motion`. No other game code,
data, or settings need to change.

- `sgl-3d` removes `Antialiasing::Fsr2` and `FsrVersion`, leaving `Antialiasing::Fsr3` (AMD FSR 3.1 upscaling, updated to `sp-fidelity` and `sp-fidelity-wgpu` `0.3.5` with SDK-P39 `RectifyHistory` chroma-to-luma decoupling) as SGL3D's sole FSR upscaler, and replaces `Antialiasing::fsr()` with `Antialiasing::is_fsr()` ([D-148](specs/decisions.md), [settings](crates/sgl-3d/docs/settings.md)). Migrate `Antialiasing::Fsr2` to `Antialiasing::Fsr3` and `aa.fsr().is_some()` to `aa.is_fsr()`.
- `sgl-3d` shadow maps (`ShadowQuality::High`, `Settings::soft_shadows`) and contact shadows (`Settings::contact_shadows`) no longer inject per-frame rotated shadow noise or per-frame depth dither under TAA and FSR3: non-soft High shadows always use static Castaño 9-tap Gaussian PCF, soft PCSS uses a frame-independent 16-tap Vogel disc with static spatial IGN, and contact shadows run undithered with deterministic converging-wave deduplication that eliminates a `textureStore` flicker race ([D-149](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` raster PBR shading samples base, layered, and clearcoat normal maps at neutral `0.0` mip bias instead of negative temporal `view.mip_bias`, and adds per-lobe Toksvig mip-length normal variance plus per-lobe screen-derivative specular antialiasing, keeping smooth clearcoats isolated from bumpy base normal maps ([D-150](specs/decisions.md)). No game-code changes are needed.
- `sgl-post-fx` `TemporalAntiAliasing` and `sgl-3d` TAA (`Antialiasing::Taa`): adds jitter-aware 4-term Blackman-Harris (`r = 1.0`) current-frame reconstruction, enables `YCOCG_COLOR_SPACE` and jitter-centered `GAUSSIAN_WEIGHTING` with Filament's `0.002` chroma box half-width floor and resolution-independent `ComputeVarianceGamma`, requires the whole current 3×3 depth neighborhood to be sky before flagging sky disocclusion so stationary sub-pixel sky slivers do not wipe history, requires two consecutive outlier frames at rest before applying the outer-hull clamp (applying Filament's resting `box_strength` once), and removes `sgl-3d`'s 63-pixel `TAA motion reach` tile pass along with `sgl-post-fx`'s `RenderAttributes::neighborhood_motion` / `NeighborhoodMotion` ([D-151](specs/decisions.md), [provenance](crates/sgl-post-fx/PROVENANCE.md)). No game-code changes are needed for `sgl-3d`; direct `sgl-post-fx` callers drop `neighborhood_motion` from `RenderAttributes`.
- `sgl-3d` temporal denoisers (ray-traced shadows, Velvet and world-space reflections, ambient occlusion, and screen-space indirect light): aligns previous-depth disocclusion lookups by `jitter_delta` in ray-traced shadows and reflections while keeping D-115's unjittered radiance grid, replaces `hash33` white noise with Hilbert-R2 + permuted 2D Sobol low-discrepancy sampling in ray-traced soft shadows and world-space reflections, and raises AO and SSIL stationary history caps from 16 to 32 frames ([D-152](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` `Settings::screen_space_indirect`: screen-space indirect light now runs before opaque lighting in the opaque stage's two-pass form and composes same-frame, eliminating bright disocclusion silhouettes behind moving characters and weapons, while bounce radiance gathers from a 7-level mip pyramid (2×2 through 128×128 full-size pixels) over the previous frame's depth-validated 2×2 bilinear reprojected lit colour with NaN-safe RGB9E5 packing; step-width-matched mip selection, perspective-correct emitter centroids, history-aware firefly clamping, and fresh-history HD wavelet widening suppress HDR firefly orbs across floors; subtracting raster jitter in `ScreenIndirectView`, locking stationary temporal history 1:1 with a jittered 2×2 bracket fallback and tight 1% same-depth bevel fallback, and guarding SI-7 fast-history resets on `kept_count >= 2` keep thin bevels, struts, and emitters stable under TAA and FSR3 without stalling sudden lighting changes ([guide](crates/sgl-3d/README.md#screen-space-indirect-light), [D-153](specs/decisions.md), [SI-1 to SI-8](specs/sgl3d-history.md#screen-space-indirect-light)). No game-code changes are needed.
- `sgl-post-fx` `ScreenSpaceReflection` and `sgl-3d` `ReflectionMethod::Crystal`: aligns previous-depth disocclusion and reflected-source visibility checks with raster jitter using plane-exact bilinear depth (`PreviousDepthDisocclusion` / `PreviousSourceDepthDisocclusion`), holds spatial reconstruction's Bayer kernel rotation static and skips the unused blue-noise pass when rays follow the deterministic mirror peak (`GGXImportanceSampleBias >= 1.0`), eliminating stationary floor shimmer and silhouette flicker under TAA and FSR3 while keeping both Crystal and Velvet ([D-154](specs/decisions.md), [provenance](crates/sgl-post-fx/PROVENANCE.md)). No game-code changes are needed.
- `sgl-3d` ray-traced shadow denoiser (`Settings::ray_traced_shadows`): stores normalized `spread` in moments layer 1 and replaces the 36-load manual 4×4 moments loop with a 3-`textureLoad` still-frame fast path and Jimenez's 5-tap hardware-bilinear Catmull-Rom filter (11 hardware fetches, zero loops, zero per-tap divisions) ([D-155](specs/decisions.md), [S-38](specs/sgl3d-history.md)). No game-code changes are needed.
- `sgl-3d` ambient occlusion (`Settings::ambient_occlusion`): drops the redundant `slow` anti-lag channel, compares fast history directly against accumulated visibility, and packs `(fast, deviation, count)` into `R32Uint` instead of `Rgba16Float`, cutting the AO stage footprint from 40 to 32 bytes/pixel (-20% VRAM, -25% temporal history bandwidth) while retaining SSIL's unbiased 10×10 `SI-7` anti-lag ([D-156](specs/decisions.md), [AO-11](specs/sgl3d-history.md)). No game-code changes are needed.
- `sgl-3d` instance footprints (`M-23`): removes the stood-state geometry buffer, second bind group, `GreaterEqual` render pipeline, and deferred scene-source freeing for departed instances (handled natively by post-D-151 TAA and FSR3), keeping only the minimal live-instance `stands` mark for identical-depth material-override edits and arrivals ([D-157](specs/decisions.md), [M-23](specs/sgl3d-history.md)). No game-code changes are needed.
- `sgl-3d` blended receivers (`M-11`, `U-12`) and `sgl-post-fx` `ScreenSpaceReflection` (`DFX-69`): blended receivers that own the surface depth and motion at their pixel (`receiver_fs`) no longer mark FSR3/TAA temporal masks every frame, eliminating permanent Halton jitter across stationary water and shorelines while keeping masks for non-receiver blended surfaces and receivers behind the nearest receiver; Crystal SSR's intersection pass restricts `< 2 px` self-reflection rejection to coplanar hits and passes through back-facing mip-0 surfaces within its traversal budget, eliminating shoreline contact gaps and sky gaps between reflected stepped terraces ([provenance](crates/sgl-post-fx/PROVENANCE.md), [U-12](specs/sgl3d-history.md)). No game-code changes are needed.

## 0.15.0 — 2026-12-05

Move every SGL crate to `0.15.0` together and commit the updated `Cargo.lock`.
This release requires changes for games using the affected 2D UI, lighting, or
3D material override and diagnostics APIs. Update full `FrameInput` literals
for the new `shadow_softness` field and apply a gamepad dead zone if you relied
on Gilrs to do it. Re-export malformed glTF assets that use unnormalized
integer colours, skin weights, rotation keys, or morph-weight keys. Review
physics replays and use the same version on both peers when sharing
simulations, since mover and contact results can differ.

- The workspace lockfile now uses `pin-project-lite` `0.2.19` in place of the yanked `0.2.17`. If a game's lockfile still selects a yanked version, run `cargo update -p pin-project-lite`. No game-code changes are needed.
- `sgl-3d` ray-traced shadows (`Settings::ray_traced_shadows`): the directional light and up to fifteen shadow-casting local lights are denoised, up from three local lights. Additional local lights use shadow maps. Low and High use two or three filter passes and share history. Staggered samples settle thin and diagonal shadows on their full-resolution edges, with less lag while panning and less stale history on tilted or newly revealed surfaces, including under orthographic cameras. LOD meshes draw at full detail while rays are active, the directional light respects `casts_directional_shadow`, and point and spot rays stop at the emitter disc. The cascades and local maps draw only when a pass or a light using the map fallback needs them, so `View::local_shadow_stats` can report zero faces. The denoiser uses 80 bytes per half-resolution texel per four lights instead of 96, and both the stage and idle light groups release their targets after 120 frames ([rendering decisions](specs/decisions.md), [settings](crates/sgl-3d/docs/settings.md)). No game-code changes are needed.
- `sgl-3d` rendering: a warmed view's frames create no bind group, buffer, texture or view and allocate no scratch lists, where transmission, local exposure without bloom, live probe refreshes, moving-instance ray uploads and the render loop's bookkeeping did every frame (AR-14, [D-144](specs/decisions.md)). No game-code changes are needed.
- `sgl-2d` `Ui::begin` borrows its frame input, so use `ui.begin(&mut text, &mut list, &input)` and keep, clear and refill one `UiInput`. Invalid frame times leave the caret running. Scrollbar and number drags keep pointer control until release, `UiFrame::icon_button` draws one focus ring when focused, and scroll areas discard non-finite offsets and wheel deltas.
- `sgl-2d` `TextRenderer::end_frame` returns the changed pages as a `&[Handle<Texture>]` it reuses, where it returned a new `Vec`, and rewrites a changed page's pixels in place in its asset (new `Assets::get_mut`). Migrate `for page in text.end_frame(..)` to `for &page in text.end_frame(..)`, and pass the same `Assets` every frame.
- `sgl-2d` `Renderer` allocates world and light targets on the first world or lit pass, keeping HUD-only renderers smaller. `encode_screen` and `encode_blit_scene` let games submit 3D and HUD passes together ([guide](crates/sgl-2d/README.md#ui-and-huds)). Constructors apply the same size policy as `set_target_size`, `set_ui_scale` and `TextRenderer::set_pixel_scale` ignore non-finite scales, and `fit_fractional` keeps the result inside the window. A game using `LightPass` directly constructs it with `LightPass::new(&device, &queue)`, attaches targets with `set_targets` (formerly `resize`), and handles optional `accum_view` and `accum_texture`. `LightPass::prepare` skips lights with non-finite inputs.
- `sgl-2d` `DrawList::sort`, `TextRenderer` draws (outlines and shadows included), every `Ui` widget, `FpsCounter` and `SpritePass` texture uploads allocate nothing once warm, where each frame allocated sort scratch, glyph and ring lists, widget names and labels ([D-144](specs/decisions.md)); `render_screen` sorts only the screen channel. `DrawList` gains a private field, so build one with `DrawList::new()` or `Default`, not a struct literal. No other game-code changes are needed.
- `sgl-webgpu`: `Queue::submit`, `begin_render_pass`, `CommandEncoder::finish`, `create_bind_group` and `execute_bundles` allocate nothing in Rust for up to 8 command buffers, attachments or bundles and 16 bind group entries, where each collected a `Vec` and `finish` copied the encoder's label ([provenance](crates/sgl-webgpu/PROVENANCE.md)). No game-code changes are needed.
- `sgl-post-fx` `PostFXContext`, `TemporalAntiAliasing` and `ScreenSpaceReflection`: a warmed frame makes no bind groups, where the context and TAA made theirs every frame, and each pass keeps its last two; new `forget_inputs` on each lets go of the caller's views their groups hold, which `prepare_resources` now also does when the render size changes, and `sgl-3d`'s `View::resize` calls it ([provenance](crates/sgl-post-fx/PROVENANCE.md), DFX-67). No game-code changes are needed; a game driving `sgl-post-fx` itself that replaces its views and stops executing the effects calls `forget_inputs` on each to free them.
- `sgl-3d` `View::new_surface` and `View::new`: an SDR window, canvas or 8-bit texture should be configured in its non-sRGB format (`Bgra8Unorm` or `Rgba8Unorm`), natively as a browser canvas already is, so SGL3D's exact sRGB encoding and dither reach the display; an `*Srgb` format still works, but its attachment encodes, which bands the darkest shadows on Apple GPUs ([D-143](specs/decisions.md)). A native game presenting SGL3D directly picks the non-sRGB 8-bit entry of `surface.get_capabilities(&adapter).formats` for its `SurfaceConfiguration::format`; a game that renders into sgl-2d's `SCENE_FORMAT` already does. No other game-code changes are needed.
- `sgl-physics` movers keep their floor beside steep faces and low steps, walk across the seams and valleys of a `TriangleSet`, and count repeat contacts on a tilted face once. `slide` and `move_and_slide` let an overlapping body slide out without going deeper, and a body driven into a steep slope or step nose while falling slides down to the floor. A collider within the contact band blocks only motion into it. Boxes report a step when they climb and cross the riser, and round bodies climb from oblique approaches without gaining speed along walls or steep slopes ([spec](specs/physics.md), [guide](crates/sgl-physics/README.md#the-mover)). No game-code changes are needed. Use the same version for peers and re-record walks that depend on the old mover results.
- `sgl-physics` 2D: `distance`, `cast`, `overlaps`, the mover (`slide`, `snap_to_ground`, `move_and_collide`, `move_and_slide`, `find_ledge`) and `planar::time_of_impact` and `planar::advance` read a round or convex pair at any size, as 3D does, where a pair more than a few million units across, or under a millionth of one, read as overlapping, was missed or was stopped early; `Convex::polygon` accepts a convex polygon of any size and `planar::bump` a contact normal of any length ([guide](crates/sgl-physics/README.md#round-and-convex-shapes), [D-138](specs/decisions.md)). Results at the sizes that worked are unchanged to the bit, and such a query costs about a tenth more. `planar::manifold` still needs bodies above about a millionth of a unit across (#1013). No game-code changes are needed.
- `sgl-physics` 3D: `distance`, `cast`, `ray` against a hull, `overlaps` and the mover (`slide`, `snap_to_ground`, `move_and_collide`, `move_and_slide`, `find_ledge`) read a round or convex pair at any size, where a pair more than a few million units across, or under a millionth of one, read as overlapping: `distance` answered 0, `cast` missed and a body did not move ([guide](crates/sgl-physics/README.md#round-and-convex-shapes), [D-135](specs/decisions.md)). Results at the sizes that worked are unchanged to the bit, and such a query costs about a fifth to a quarter more. No game-code changes are needed.
- `sgl-3d` `View::resize` and planar reflections: a view resized and not rendered again, such as a planar reflector's reflected view kept while the reflector is out of view, lets go of its old full-size targets and shadow cascades, where cached bind groups kept them allocated until it rendered again. No game-code changes are needed.
- `sgl-3d` dynamic GI (`Scene::set_dynamic_gi_volume`): a material with `casts_directional_shadow` off no longer shadows the directional light's bounce light, where a ceiling or shell so marked left the probes under it dark while the camera's view stayed sunlit. No game-code changes are needed.
- `sgl-3d` raster PBR shading: geometric specular antialiasing takes the geometry normal's variance once a fragment, from its world-space normal, for the base, coat and sheen roughness, and a rectangle light's transmitted lobe (`diffuse_transmission`) takes its face's form factor without a frame, so the opaque pass costs a little less; the image is unchanged to within `f32` rounding ([D-133](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` local exposure (`FrameInput::local_exposure`): a region at the very top or bottom of its ±8-stop range is drawn toward middle grey as far as one inside it, where the grid's blur leaned it a little toward the range's end, and the base's upsample takes four filtered samples a texel, where it took sixteen loads; it still runs after bloom ([D-131](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` PBR shading: an iridescent dielectric with `KHR_materials_specular` below 1 reflects toward 1 at grazing incidence under its film, by the film's strength, where the film stopped at the specular strength; an anisotropic material under a light with a `radius` or `angular_diameter` keeps about 0.7–1 of the highlight's energy, where it kept as little as 1% of it; and a map normal turned onto the anisotropy axis's bitangent shades finite, where it gave NaN ([D-130](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` `Settings::contact_shadows`: the pass costs about 13–18% less GPU time, writes the entire mask for axial and diagonal rays, and lights the pixel under the sun, where some pixels kept the previous frame's shadow ([D-121](specs/decisions.md), [D-129](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` planar reflections (`SurfaceMaterial::planar_reflector`): a surface whose normal map bends the picture past its edge fades to its environment and probe specular there, where the picture's edge texels smeared across it; each picture holds a guard band about its reflector (a sixteenth of the level's full size a side, so `View::planar_reflections` reports larger pictures), `ReflectionMethod::Crystal` and `Velvet` trace nothing on a surface that shows its picture, and a view shows at most 255 reflectors. No game-code changes are needed.
- `sgl-3d` sharpening (`Settings::sharpening`): RCAS attenuates noise as AMD's FSR2 and FSR3 sharpening does (`FSR_RCAS_DENOISE`), so a lone bright pixel is sharpened half as hard as an edge, where it took the whole lobe; spatial upscaling (`Upscaling::On`) without sharpening, and sharpening over SMAA on a smaller scene, each run one output-size pass fewer, and the output-size targets sharpening reads are 10-bit, half their RGBA16F size ([D-127](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` motion blur (`Settings::motion_blur`): a moving edge blurs over a backdrop moving another way at about its speed, where it stopped at its silhouette; whether one surface counts as in front of another no longer depends on the scene's scale, so surfaces close together near the camera stay separate and far ones blend a little more; and an edge's blur changes smoothly as it lengthens, where it stepped ([guide](crates/sgl-3d/README.md#motion-blur), D-126). No game-code changes are needed.
- `sgl-3d` micro-shadowing (a material's occlusion shadowing direct light): each lobe is shadowed at its own cosine, the coat's on its clearcoat normal and a rectangle light's at the direction its face lights the surface from on average, and an occlusion just under 1 shadows grazing light as little as 1 does, where every lobe took the base normal's cosine toward the light's centre and a coat facing a light below the base's horizon, a rising rectangle light or grazing light went dark below an occlusion of 1 ([D-125](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` soft shadows (`Settings::soft_shadows`): the blocker search no longer counts a surface behind a sloped receiver (a ledge below a slope's foot) as a blocker, where it narrowed the penumbra of a local or directional light's caster above the slope ([D-124](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` transparent effects: heat distortion where a later triangle is behind the opaque depth, weighs 0 or displaces nothing keeps an earlier triangle's warp, where it put back the unwarped frame; a `GlowKind::Tapered` glow with `taper` 0 no longer fades, and past v = 1 adds no light, where it could add negative light or NaN; a `SpriteSizing::Fixed` sprite behind the eye draws nothing, where an axis-locked one could turn over and show in front; and each mist billboard fades out by its inscribed circle, where a faint cut showed at its edges, and has its own noise pattern, chosen by its place in `Scene::update_mist`'s list, where all shared one ([guide](crates/sgl-3d/README.md#bounded-heat-shimmer)). No game-code changes are needed.
- `sgl-3d` GPU culling: a mesh of one section takes a thread of the section cull rather than a workgroup, and a mesh with `Scene::set_mesh_lods` levels outside the view no longer chooses its level, so the `cull` pass costs less (about a third at 20,000 one-section instances); what is drawn is unchanged ([D-123](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` software ray tracing (world-space reflections, dynamic GI and ray-traced shadows where `Settings::hardware_ray_tracing` does not trace them) takes the nearer BVH child first for a nearest hit and tests boxes by a reciprocal direction, so its rays cost about a third to three quarters less GPU time, and a BVH node holds 8 words, down from 12 ([D-122](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` procedural sky (`FrameEnvironment::Sky`): its marches evaluate the air once a sample and skip a directional light that is off, where they evaluated it up to four times and worked through every light slot, so the sky-view table and aerial perspective cost less; their values are unchanged to within half-float rounding. No game-code changes are needed.
- `sgl-3d` deformation, programmable surfaces and `animation`: a morphed normal is stored unit, where morph targets left it at whatever length their deltas summed to, and one they cancel keeps its rest normal, where it was zero and shaded as NaN; a normal a `material_vertex` returns zero keeps the normal it was given, where it became NaN; `Pose::blend`, `Pose::add` and linear rotation keys normalise each rotation first, so normalised 8-bit keys turn by their true angle and a zero rotation is no rotation, where it gave NaN; and a deforming model's rigid meshes are written only until each deformed-vertex slot holds them. No game-code changes are needed.
- `sgl-3d` local-light shadows: a spot wider than 45° or a rectangle light no longer reads shadow from the cube faces it does not draw, where its soft filter near their edge picked up a shadow another light, or its own earlier shape, left there; and a surface at the edge of a point or spot light's range is no longer shadowed where nothing blocks it. No game-code changes are needed.
- `sgl-3d` Velvet and world-space reflections (`ReflectionMethod::Velvet`, `Settings::world_space_reflections`) use unjittered history under TAA and FSR, with sharper, steadier edges. Velvet keeps radiance at the edge of screen hits, lets probe, sky or world-space rays fill misses, preserves bright sources beyond the old cap, treats view-aligned rays as misses, and holds less target memory. World-space mirrors keep each ray's detail, while rough reflections weigh reused rays by direction and bright hits keep nearby probe and sky specular ([guide](crates/sgl-3d/README.md#reflections), [D-115](specs/decisions.md), [D-119](specs/decisions.md), [D-120](specs/decisions.md)). No game-code changes are needed.
- `sgl-3d` glTF loading (`gltf::load_slice` and friends) refuses an integer `COLOR_0`, `WEIGHTS_0`, rotation or morph-weight keyframe accessor that is not marked `normalized`, which glTF does not allow and which loaded as if normalized; primitives of one material whose UVs, merged, would span more than 4 units and more than twice the narrowest one's own span load as separate meshes (`Asset::meshes`, `InstancedMesh::meshes`), so a tiled primitive no longer coarsens a [0, 1] one's UVs in ray-traced lookups; and `Scene::move_origin` fails with `SceneError::InvalidOrigin` and changes nothing where it would carry a held position past `f32`'s range, where it panicked part way or left positions infinite. A malformed asset with unnormalized integers must be re-exported; otherwise no game-code changes are needed.
- `sgl-3d` tone mapping and HDR effects: `AgxLook::Punchy` and `Golden` saturate about the graded luminance, as ASC CDL does, where they took it before the look (a `Punchy` scene grey of 1 shows 0.48 where it showed 0.45); the dither on an output whose attachment encodes sRGB follows the sRGB curve, where a 2.2 power left dark shadows under-dithered; a midtone range narrower than 0.2 blends its sections without a jump, a section's `gamma` is taken as at least 1e-4, and a grade that overflows shows as the curve's white instead of NaN; and `effect_color` filters a texel stored as +infinity at `SCENE_COLOR_MAX`, where a read beside it took the bound or NaN ([guide](crates/sgl-3d/README.md#exposure-bloom-and-colour-grading), D-117). No game-code changes are needed; a game using an AgX look re-checks its grade.
- `sgl-3d` Crystal reflections and `sgl-post-fx` `ScreenSpaceReflection`: a mirror pixel (roughness under 0.01) resolves its own ray exactly, where spatial reconstruction averaged eight taps of that ray to within one binary16 step; a ray along the view direction reflects nothing, where it could give NaN or a stray weight; and the passes keep their bind groups across frames while the views they bind are unchanged, holding a replaced view up to two frames ([provenance](crates/sgl-post-fx/PROVENANCE.md), DFX-66). No game-code changes are needed.
- `sgl-3d` transmissive surfaces (`SurfaceMaterial::transmission`) on the `Extended` tier: an opaque object in front of glass or water no longer shows inside it beside its own silhouette, fog in front of tinted glass keeps the fog's colour where it took the glass's tint, and a refracted ray that leaves behind the camera reads the frame unrefracted, where it mirrored the frame or gave NaN. `scene_volume_path` gives a zero-length path bounded by `VOLUME_EXIT` or `VOLUME_ENTRY` where a volume's two sides meet, where rounding gave the opaque or eye distance at some pixels, and takes faces within a ten-thousandth of their view depth of each other as one: leave that gap between volumes that touch ([guide](crates/sgl-3d/README.md#transmissive-glass-and-water), D-116). No game-code changes are needed.
- `sgl-3d` bloom (`Settings::bloom`, `FrameInput::bloom`): a bright area keeps its light through bloom, where the first downsample held everything under 20 times white, so wide bright emitters and skies glow more and are no longer darkened; a lone bright pixel is still held back, now judged as the frame's exposure shows it, automatic exposure included, as is the floor that lifted black in a dark frame exposed up; and the `bloom` timing group holds every bloom pass, so it reports more of the same work ([guide](crates/sgl-3d/README.md#exposure-bloom-and-colour-grading), D-113). No game-code changes are needed.
- `sgl-3d` depth of field (`Settings::depth_of_field`): what blurs by under one scene pixel of radius is in focus and left as the frame is, where in-focus pixels near a slightly blurred part, and slight blurs, took a quarter-resolution copy of the frame, and a tile's border beside an in-focus tile was blurred; a pixel's own blur now blends in from one scene pixel of radius to two, so the slightest blurs are weaker; and the blur around an over-range pixel stored as +infinity is no longer up to four times too bright, or NaN, where neither TAA nor FSR ran ([guide](crates/sgl-3d/README.md#depth-of-field), D-112). No game-code changes are needed.
- `sgl-3d` `Settings::ambient_occlusion`: XeGTAO skips the sky and keeps its history from bleeding into silhouettes. New or departing occluders settle in about three frames instead of fading for about a second. Multi-bounce occlusion keeps bright creases lighter and coloured, while opaque surfaces using screen-space indirect light keep the linear result. AO holds four bytes less per pixel ([guide](crates/sgl-3d/README.md#ambient-occlusion), [D-110](specs/decisions.md), [AO-11](specs/sgl3d-history.md#ambient-occlusion)). No game-code changes are needed.
- `sgl-3d` `DiagnosticTarget::AmbientOcclusion` (`diagnostics` feature) is R32Float visibility in 0 to 1, where it was R32Uint in 0 to 255: read `f32` texels and drop the division by 255.
- `sgl-3d` `Scene::set_instance_material_override` takes no `device`, and an override is now the instance's own data instead of a copy of its materials: ray-traced shadows, reflections and global illumination see its tint, emission and fade, which they ignored; `set_lightmap`, `set_shader_parameters`, `set_instance_shader_data` and later `set_material` edits reach an overridden instance, which they missed; and overridden instances share one draw, where each took its own. `MaterialOverride::alpha` under `0.999` fades the instance whatever its materials' base alpha (opaque meshes draw blended, cast no shadow and stop no ray; a masked mesh stays masked, cut out by its alpha times `alpha`), and `emissive` adds to the emitted light after the emission map, where the map scaled it. Migration: drop the first argument, `scene.set_instance_material_override(&queue, id, Some(over))`; a game that relied on a base alpha under 1 alone to blend an overridden opaque material sets `alpha` under `0.999`, and one that overrode a material with an emission map re-checks `emissive` ([instance material overrides](crates/sgl-3d/docs/features.md)).
- `sgl-3d` TAA (`Antialiasing::Taa`) without Crystal reflections no longer holds or draws the normal and material inputs only Crystal reads, and `sgl-post-fx` `PostFXContext::execute` no longer copies the previous depth or draws the blue noise: the effects read `RenderAttributes::prev_depth_buffer_srv` itself, and `ScreenSpaceReflection::execute` draws the noise. `GpuTiming` reports no `DiligentFX previous depth` group, and `DiligentFX blue noise` only while Crystal runs. No game-code changes are needed; a game driving `sgl-post-fx` itself keeps the previous depth buffer's contents until the frame's effects have executed (`get_previous_depth` now returns that view, after `execute`) and calls `PostFXContext::compute_blue_noise_texture` before reading `get_2d_blue_noise_srv` without SSR ([provenance](crates/sgl-post-fx/PROVENANCE.md), DFX-65).
- `sgl-3d` `Settings::dynamic_gi`: a surface on a lattice plane or in the volume fade uses other probes in its cell when the nearest probes give no light, avoiding a seam. Zero-distance hits count consistently for depth, relocation, probe class and sky visibility. A backface moves a probe only from within 0.17 spacings, down from 0.75, so probes behind single-sided walls remain closer to their lattice positions. No game-code changes are needed.
- `sgl-3d` FSR2 and FSR3 (`Antialiasing::Fsr2`, `Fsr3`) size their render-resolution targets by the render size, where every quality held them at the scene size (2.25 to 9 times the texels), so a `Settings::fsr_quality` change makes FSR's context again at the next `View::resize`, as a version change does; a frame in which nothing marks the reactive and composition masks makes and clears none; and a `FrameInput::frame_time_ms` that is NaN or infinite is taken as a 60 Hz frame's ([guide](crates/sgl-3d/README.md#fsr)). No game-code changes are needed.
- `sgl-3d` volumetric fog and aerial perspective: a surface nearer than the fog volume's first slice (7.8 m without the fog, under a procedural sky's `Sky::aerial_perspective`) fades its fog and air to none at the eye, where it took that slice's whole haze, so dense aerial haze no longer covers the near field. No game-code changes are needed.
- `sgl-3d` TAA (`Antialiasing::Taa`) and `sgl-post-fx` `temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY`: a depth disocclusion restarts a pixel's history confidence, so a newly uncovered surface averages its first frames equally and settles its edges and detail sooner, where the frame after kept 0.887 of the first sample; and `PostFXContext`'s reprojected depth is of the surface each depth texel holds, where it lay up to half a pixel aside while the camera turned (`sgl-post-fx` [provenance](crates/sgl-post-fx/PROVENANCE.md#disocclusion-and-confidence-972), DFX-64). No game-code changes are needed.
- `sgl-3d` automatic exposure (`AutoExposure`) averages each histogram bin at its middle, where it pulled the metered average toward mid-range by up to an eighth of a stop (dark scenes metered brighter, bright ones darker), and meters a NaN pixel as near-black, where it landed in an arbitrary bin. Auto-exposed frames may shift by up to an eighth of a stop. No game-code changes are needed.
- `sgl-net` `ThreadedUdpServer`'s worker wakes for a readable socket, a queued `send`, `disconnect` or `stop_admission`, or its endpoint's next timer, where it slept `ThreadedUdpConfig::poll_interval` between turns; `poll_interval` is now the least time between two turns, so an idle server answers at once and wakes only for its timers. `NativeWebSocketServer::poll` costs one turn per peer and per event, where each round visited every peer. The `udp` feature now depends on `mio` ([netcode](specs/netcode.md)). No game-code changes are needed.
- `sgl-3d` SMAA (`Antialiasing::Smaa`, every `Settings::smaa_quality`) blends a pixel with both neighbours where lines cross two opposite sides, so a line one pixel wide is smoothed evenly instead of on its upper or left side only; a line ending at a crossing edge is no longer measured one pixel too long; and its targets take 7 bytes a scene pixel, down from 16 ([guide](crates/sgl-3d/README.md#smaa)). No game-code changes are needed.
- `sgl-3d` occlusion culling (`Settings::occlusion_culling`) keeps its coarsest depth-pyramid levels at non-square render sizes on DX12 and Vulkan with robust image access, which read zero past a texture's edge, where those levels held the farthest depth and culled nothing (the 1×1 level at 16:9; from the 4×1 level the cull reads at 8:1 or wider). Large objects are culled there as on Metal. No game-code changes are needed.
- `sgl-3d` decals and spot light cookies no longer darken, fade or tilt their normals at their images' edges: the decal atlas's border around each image holds its edge texels at every mip, where it was transparent, and a decal's normal that cancels the surface's keeps the surface's, where it gave NaN. Decal and cookie edges look slightly different. No game-code changes are needed.
- `sgl-audio` `AudioEngine` plays a clip the same natively and in a browser: a positional source averages its clip's channels to mono before panning, where a stereo clip panned to one side lost its other channel, and a browser no longer plays non-positional mono clips 3 dB quieter and centred positional stereo clips 3 dB louder than native. `set_paused`, `set_muted` and `set_master_volume` are heard without `update`; gains ramp over 5 ms; native `load_clip` decodes the clip once, before it returns; a `range` that is not a number is silent; at most 64 one-shots sound at once, and a browser drops one-shots until its `AudioContext` runs (`play_oneshot` returns `false` for both); `StereoPannedSource`, which no game could construct, is removed ([guide](crates/sgl-audio/README.md#playback)). No game-code changes are needed; load long native clips outside gameplay.
- `sgl-webgpu` reports the browser's `GPUInternalError` as `wgpu::Error::Internal`, where it panicked; `Device::set_device_lost_callback` keeps only the last callback set, where every one set ran on loss; and the handler from `Device::on_uncaptured_error` is detached when the device drops, where it stayed on the `GPUDevice` ([provenance](crates/sgl-webgpu/PROVENANCE.md), D-75). No game-code changes are needed.
- `sgl-net` UDP `Endpoint`: reliable messages consumed from a closing peer, or released from a peer then closed with `ProtocolViolation`, no longer count toward `global_reliable_inbound_messages` or `global_reliable_inbound_bytes`, so they never hold another peer's messages for a poll or close it with `InboundOverflow`; and a source prefix below `challenge_prefix_burst` now earns one challenge every `challenge_prefix_refill_ms` however often it asks, where requests between refills delayed the next. No game-code changes are needed.
- `sgl-2d` sprite pages hold premultiplied texels (uploads stay straight-alpha): with `Renderer::set_sprite_filter(true)` / `SpritePass::set_filter(true)` a sprite's edge against transparent texels fades instead of darkening, under `LightingSpace::Linear` pages decode sRGB before filtering so world sprites filter in linear, a source rect narrower than a texel samples only the texels it touches, and `SpritePass::new` accepts an sRGB `screen_format`, writing linear values for it. Linear-filtered edges and linearly lit filtered sprites look slightly different. No game-code changes are needed.
- `sgl-core` `SnapshotBuffer::sample` and `sample_with` keep `t` below 1 between two snapshots, where late in a span of two or more ticks it rounded up to 1, and `sample` with `max_extrapolation_ticks: 0` holds the newest snapshot itself as `Sampled::Held` instead of calling `interpolate(before, newest, 1.0)`. No game-code changes are needed.
- `sgl-input` `Gamepads` on Windows, Linux and the web report stick and trigger values unfiltered, where Gilrs's jitter filter and dead zone dropped small changes and zeroed travel near rest; sticks on every platform clamp to `-1.0..=1.0` and read `0.0` for non-finite values ([guide](crates/sgl-input/README.md)). Games that relied on the built-in dead zone apply their own; otherwise no game-code changes are needed.
- `sgl-3d` `Settings::screen_space_indirect` is reimplemented: a moving object or a changed light no longer leaves a trail of occlusion or light where it was, the bounce changes slightly at both levels, and the pass costs more GPU time and memory ([guide](crates/sgl-3d/README.md#screen-space-indirect-light)). No game-code changes are needed.
- `sgl-3d` adds `FrameInput::shadow_softness` (1 by default): it scales shadow penumbrae, from the maps and from rays, by the directional light's disc and a point or spot light's `radius`, without changing their specular light; 0 gives hard edges, above 1 wider ones ([settings](crates/sgl-3d/docs/settings.md)). Add `shadow_softness: 1.0` to full `FrameInput` literals. `FrameInput::new(camera)` supplies it.
- `sgl-physics` `ColliderSet`: a moving query (`cast`, `ray`, `ray_spans`, `slide`, `move_and_slide` and the rest) walks only the grid cells along its motion, where it was offered every collider in the box enclosing it; a query allocates nothing; and `set_position` within the cells a collider already meets rewrites no bucket ([guide](crates/sgl-physics/README.md#worlds), D-111). Results are unchanged. No game-code changes are needed.
- `sgl-3d` `spring_bones`: a `ColliderShape::Capsule` shorter than 3.16 mm in the world pushes a tail past its head out as it does one behind, where it could leave it inside, and a bone that lands on its animated direction takes no turn, where it kept the last step's. No game-code changes are needed.
- `sgl-physics` `planar::advance` bumps a pair that already overlaps and is closing (a car spawned in another, or landing on one as `collide` turns true) at once, where it kept its speed for the step and could be pushed out the far side of a thin wall; a pile-up's steps cost about a third to a half less ([guide](crates/sgl-physics/README.md#planar-bumps), D-107). Steps that start with such a pair end elsewhere than before, so ones recorded on an earlier version, or shared with a peer on one, can differ. No game-code changes are needed.
- `sgl-physics` `HeightField::new` refuses a grid that reaches further along x and z together than `f32` holds (`|origin.x| + |origin.z|` near 3.4e38) with `SurfaceError::NotFinite`, where it built a field no query could answer. No game-code changes are needed.

## 0.14.0 — 2026-11-27

Move every SGL crate to `0.14.0` together and commit the updated `Cargo.lock`.
Game code must change only where a game matches `sgl_input::Axis` exhaustively
(add `Axis::LeftTrigger` and `Axis::RightTrigger`). Everything else is an
addition; browser games calling `sgl_audio::AudioEngine::open()` with default
`playback` now play live spatialized Web Audio instead of running headless.

- `sgl-audio` adds browser (`wasm32`) Web Audio playback (`AudioEngine::open` now opens a `web_sys::AudioContext` under default `playback`, returning `AudioError::DeviceOpen` when unavailable; `AudioEngine::resume` unlocks a suspended browser context when unpaused; same-tick `load_clip` + `play_oneshot`/`sync_emitter` queue until `decode_audio_data` completes; [guide](crates/sgl-audio/README.md)). No game-code changes are needed; browser games calling `AudioEngine::open()` now play live spatialized audio instead of running headless (call `resume()` inside a user-gesture handler if immediate autoplay unlock is needed).
- `sgl-input` `Axis` gains `LeftTrigger` and `RightTrigger` (`0.0..=1.0`, `0.0` released to `1.0` fully pressed, on macOS via `GCControllerButtonInput` and on Linux/Windows/Web via `gilrs`), alongside the existing digital `Button::LeftTrigger2` / `RightTrigger2` ([guide](crates/sgl-input/README.md)). Exhaustive matches on `sgl_input::Axis` add `Axis::LeftTrigger` and `Axis::RightTrigger` arms; no other game-code changes are needed.
- `sgl-2d` adds `Camera::rotation: f32` (clockwise radians under default y-down pixels, counter-clockwise under `WorldUnits::y_up`, default `0.0` bit-identical across `view_proj`, `world_to_screen`, and `screen_to_world`) and `TextRenderer::draw_rotated` (rotates glyph layout around a caller-chosen pivot; [guide](crates/sgl-2d/README.md)). No game-code changes are needed.

## 0.13.0 — 2026-11-27

Move every SGL crate to `0.13.0` together and commit the updated `Cargo.lock`.
Game code must change only where a game matches `sgl_3d::sprite::SpriteBlend`
exhaustively (add `SpriteBlend::Additive`). Everything else is an addition. A
game that adds `sgl-audio` with default `playback` regenerates its distribution
notices from its lockfile: `rodio` and its `symphonia` decoders add MPL-2.0 and
permissive dependency notices.

- `sgl-audio` (new crate) adds deterministic 3D distance attenuation and constant-power stereo panning (`Listener3d`, `SpatialMix`, `spatialize`, always available including `wasm32` and `--no-default-features`) and `AudioEngine` (`EmitterState`, `AudioError`, `StereoPannedSource` on native `playback`), with live atomic stereo gain updates over `rodio` (WAV/PCM/MP3 via `symphonia`) and `AudioEngine::headless` for headless tests and servers ([guide](crates/sgl-audio/README.md)). No game-code changes are needed; a game that adds `sgl-audio` with default `playback` regenerates its distribution notices (`rodio` and its `symphonia` decoders bring MPL-2.0 and permissive dependency notices).
- `sgl-3d` adds per-instance material overrides (`MaterialOverride { tint, alpha, emissive }`, `Scene::set_instance_material_override`, `Scene::instance_material_override`): multiplies a model's base linear colour and alpha (switching opaque base materials to blended transparency below `0.999`) and adds linear emission for one instance without duplicating geometry or mutating other instances sharing the model; passing `None` or an identity override restores the base materials and frees the cloned slots. No game-code changes are needed.
- `sgl-3d` `sprite::SpriteBlend` gains `Additive` (`SrcAlpha` + `One`, writing no depth, ordered among blended surfaces, for embers, sparks, lightning and glowing particles). Exhaustive matches on `sprite::SpriteBlend` add a `SpriteBlend::Additive` arm; no other game-code changes are needed.

## 0.12.1 — 2026-11-27

No game code, data or settings need to change.

- `sgl-3d` adds `spring_bones` ([guide](crates/sgl-3d/README.md#spring-bones)): `SpringBones::new(&rig, &[Chain], &[Sheet], &[Collider])` and `step(&rig, &mut pose, world, force, dt)` swing chains of rig nodes (hair, tails, loose clothing) in a sampled pose around sphere and capsule colliders, at a fixed 1/60 s, with `Sheet { chains, closed }` tying side-by-side chains into a cape or skirt; `reset()` restarts them at rest. No game-code changes are needed.

## 0.12.0 — 2026-11-26

Games that use default features need no changes. Games that disable
`sgl-3d` default features and rely on generated tangents must enable the
`mikktspace` feature explicitly or export tangents with their assets.

- `sgl-core` `prediction::InputQueue` adds `first_queued_tick` and `last_queued_tick`, the earliest and latest ticks with a queued input, and `skip_to(tick)`, which moves the next tick forward, discarding the inputs it passes without handing them out or making them the repeated input, where a server could only `take` them; `push` and `take` are unchanged. No game-code changes are needed.
- `sgl-core` `prediction::SnapshotBuffer` adds `insert_recent(tick, snapshot) -> Inserted` (keeps the newest `capacity` ticks in tick order: a full buffer drops its oldest for a newer tick, a late snapshot takes its place, one at a held tick replaces it), `newest() -> Option<(u64, &S)>`, and `sample_with(&self, now_tick, alpha, interpolate, extrapolate)`, which samples without changing the buffer and, past the newest snapshot, calls `extrapolate(newest, ticks)` on that snapshot alone, returning `Sampled::Extrapolated` within `max_extrapolation_ticks` and `Sampled::Held` beyond it ([guide](crates/sgl-core/README.md)). `push` and `sample` behave as before. No game-code changes are needed.
- `sgl-3d`: MikkTSpace tangent generation (`asset::TangentFrames::Generate`) is now the default-on `mikktspace` feature, and `bevy_mikktspace` an optional dependency; no game-code change is needed with default features. A game that exports its tangents or builds its meshes in code can set `default-features = false` (keeping any other features it names, such as `diagnostics`): a primitive that needs a frame and carries no `TANGENT` then keeps the frame of each triangle's coordinates and is listed as `asset::Ignored::TangentFrames`, and an anisotropic one fails the load. Regenerate the game's distribution notices after dropping it.
- `sgl-physics` adds `ray_spans` for picking ([guide](crates/sgl-physics/README.md#picking)): it lists every collider whose closed solid a ray touches, nearest first, as a `RaySpan { enter, exit, enter_normal, exit_normal, id }`, so a ray lying in a face, a tangent and a start inside a collider are picked, where `ray` (unchanged) meets none of them; it reads boxes, ramps, balls, capsules and 2D polygons, sensors included, and never lists a 3D convex shape. No game-code changes are needed; a game picking with `ray` that wants those cases calls `ray_spans(origin, motion, &world, mask)?.first()` instead.

## 0.11.0 — 2026-11-25

Move every SGL crate to `0.11.0` together and commit the updated `Cargo.lock`.
Game code must change only where a game used `sgl_core::collision`, which moves
to the new `sgl-physics` crate (the first entry gives the migration).
Everything else is an addition. A game that adds `sgl-physics` regenerates its
distribution notices from its lockfile: they gain Box2D's and Box3D's MIT
notices.

- `sgl-core` `collision` moves to the new `sgl-physics` crate, for 2D and 3D ([guide](crates/sgl-physics/README.md)): a body is a `Shape::Box { half }` at a position instead of an `Aabb`; `ColliderSet::insert` takes a `Collider` carrying the game's `id` and `layers` (inserting an id again replaces it; `query` and `get` are gone); `ColliderFlags` becomes `ColliderKind::{Solid, OneWay, Sensor}`; `CollisionConfig` is `MoverConfig`, built from a `MoverSettings` of named fields; `move_and_collide`, which slides, is renamed `slide`, and it and `snap_to_ground` take a layer mask and return a `Result` (only a world with a visit cap answers `Unanswered`); `sweep_aabb` becomes `cast`. `slide` now keeps all motion across `up` after a floor contact and all motion along a wall after one, never slides back into a face met in the same move, and resolves contacts at one instant to the lowest id, then position, not insertion order; `snap_to_ground` no longer reaches a floor through a steeper face; a non-finite position, body or result moves nothing. Add `sgl-physics` at the same version, then `set.insert(Collider::new(id, Shape::Box { half }, center).with_kind(kind))`, `MoverConfig::new(MoverSettings { up, skin, snap_distance, normal_threshold, block_epsilon })` and `slide(&Shape::Box { half: body.half }, body.center, delta, &set, ALL_LAYERS, &config)?`. `sgl_core::math` also re-exports `IVec3` and `Quat`.
- `sgl-physics` (new crate) adds queries over any world: `cast`, `ray`, `overlaps`, `distance` and `move_and_collide` (stops at the first contact, without sliding), with worlds `ColliderSet`, a slice, `CellWorld` (a tile or voxel grid the game answers cell by cell) and pairs of worlds. No game-code changes are needed.
- `sgl-physics` adds the mover ([guide](crates/sgl-physics/README.md#the-mover)): `move_and_slide` steps a `MoverState { position, velocity, floor }` with `MoverOptions` (step-up, ledge guard, one-way drop-through, push-out), and `find_ledge` finds a ledge to climb. No game-code changes are needed.
- `sgl-physics` adds ramps: `Collider::cut` (`with_cut(Cut::new(normal, offset))`; in 3D the normal needs a zero component), walked at flat-ground speed and met by every query as the shape it is. No game-code changes are needed.
- `sgl-physics` adds round bodies and convex colliders: `Shape::Ball { radius }`, `Shape::Capsule { half_axis, radius }` and `Shape::Convex` (`Convex::polygon(points, cos, sin)` in 2D, `Convex::hull(points, quat)` in 3D) are bodies and colliders for every query and the mover, through a convex kernel ported from Box2D and Box3D. No game-code changes are needed.
- `sgl-physics` adds moving colliders ([guide](crates/sgl-physics/README.md#moving-colliders)): `Collider::velocity` and `Collider::push` (`Push::Rigid` or `Push::Soft(limit)`), so `move_and_slide` carries a body standing on a moving collider, pushes out one a collider moved into or reports it `crushed`, and nudges a body off soft colliders; `ColliderSet` gains `set_position`, `set_velocity` and `remove` by id; `sensors_at` and `sensor_events` report the triggers a body entered and left. No game-code changes are needed.
- `sgl-physics` adds `planar` for vehicles bumping in a plane: `time_of_impact` for bodies that move and turn, `manifold`, `bump`, and `advance`, which steps a slice of `planar::Body` through its impacts in time order and returns them. No game-code changes are needed.
- `sgl-physics` adds 3D surfaces for sight and ground ([guide](crates/sgl-physics/README.md#surfaces)): `TriangleSet::new(positions, indices, ids)` and `HeightField::new(heights, columns, rows, cell, origin, ids)` are worlds every query accepts, and `ground_under(point, max_height, depth, &world, mask)` returns the highest `Ground { height, normal, id }` straight down. Nothing walks on them. No game-code changes are needed.
- `sgl-core` adds `prediction` (new): `Predictor` (input history, reconcile and replay through the game's step function), `InputQueue` (a server's per-client inputs by tick), `Correction` (a fading visual offset), `SnapshotBuffer` (snapshot interpolation with bounded extrapolation) and `Sample` (previous and current state for drawing between steps). No game-code changes are needed; a game may replace its own prediction bookkeeping with it ([guide](crates/sgl-core/README.md)).
- `sgl-2d` adds `canvas::Renderer::render_screen`, which draws a list's screen channel over the picture a game rendered into `scene_view` (an SGL3D view, its own passes), and `Renderer::blit_scene`, which letterboxes that canvas into a swapchain frame, where a HUD over SGL3D needed a game-owned `SpritePass` ([guide](crates/sgl-2d/README.md#ui-and-huds)). No game-code changes are needed.
- `sgl-2d` adds `canvas::Context::try_new_with` / `try_new_with_async` and `canvas::Gpu::headless_with` / `headless_with_async`, which take `impl FnOnce(&wgpu::Adapter) -> wgpu::DeviceDescriptor<'static>` and request the device it returns, where the canvas could only request a default-limits device, so one device can serve the canvas and SGL3D; a refused request is `RendererInitError::Device` / `GpuError::NoDevice`. No game-code changes are needed.

## 0.10.0 — 2026-11-24

Move every SGL crate to `0.10.0` together and commit the updated `Cargo.lock`.
Game code, data and settings must change; the first four entries give the
largest migrations. Normal maps are read green up (glTF's convention) at full
strength: check every map with the `normal_convention` example, invert a
DirectX map's green at export, and retune `normal_scale` and
`coat_normal_scale`. `asset::Material`'s maps become `Option<MaterialTexture>`,
each with its own sampler, UV set and transform. `ViewFrame::output` becomes a
`ViewOutput`. A browser build creates its wgpu instance through the new
`sgl-webgpu` crate. `Renderer::compile` (new) readies a frame's shaders and
pipelines behind a loading screen. Regenerate the game's distribution notices,
and rebake probe captures, lightmaps and reference images that show
normal-mapped surfaces if they should match.

- `sgl-3d` `asset::Material::normal_texture` and `coat_normal_texture` on every material without authored tangents (all but anisotropic ones) were read green down (toward increasing V: DirectX's convention, glTF's opposite), flattened many times over in raster at real resolutions, and flattened or turned on a stretched or sheared unwrap; they are now read green up (glTF's convention) at full strength, in raster and at ray hits, on their meshes' `Vertex::tangent` wherever every mesh drawing the material has one and on glTF's unit frame otherwise, and the glTF loader gives MikkTSpace tangents to a primitive without `TANGENT` whose material has a normal map, anisotropy or a clearcoat normal map (`asset::LoadOptions::tangents`: `asset::TangentFrames::Generate` by default, or `AuthoredOnly`; vertices split at mirrored seams; an anisotropic one loads instead of failing). Every normal-mapped surface changes: relief is far stronger, and a DirectX map, which the old reading suited, now lights inside out. Check that each normal map is green up (the `normal_convention` example tells; [guide](crates/sgl-3d/docs/README.md#steering)) and invert a DirectX one's green at export, including procedural maps the game writes; retune `normal_scale` and `coat_normal_scale` values chosen against the flattened relief; rebake probe captures, lightmaps and reference images that show normal-mapped surfaces if they should match. Code that builds `LoadOptions` field by field adds `tangents`; code-built meshes zero `Vertex::tangent` unless it holds the normal map's frame (a placeholder now shades their normal maps wrong), and their levels of detail carry frames where the base mesh's material has them (`SceneError::MissingAnisotropyTangents` otherwise). A primitive in which more than 1 024 triangles share one vertex is not framed and is listed as the new `asset::Ignored::TangentFrames` (exhaustive matches add an arm). Regenerate the game's distribution notices: `bevy_mikktspace` adds Zlib, MIT and Apache-2.0 terms.
- `sgl-3d` `asset::Material`'s eighteen map fields (`base_texture`, `mr_texture`, …) change from an image index to `Option<asset::MaterialTexture>`: an image with its own `asset::Sampler` (filters and wrapping), `uv_set` (`asset::UvSet::Uv0` or `Uv1`) and `transform` (`asset::UvTransform`, `KHR_texture_transform`'s offset, rotation and scale); `Material::wrap` is removed, and `asset::Vertex` gains `uv1`, the second UV set (96 bytes, which the decoded load budget charges a vertex). The glTF loader keeps each texture's sampler, `texCoord` and `KHR_texture_transform` (so quantised UVs sample at their authored range) instead of refusing nearest, non-trilinear or mixed sampling and maps off `TEXCOORD_0` or leaving the extension out, and fills `uv1` from `TEXCOORD_1` only for meshes whose material samples it; `TEXCOORD_1` still loads as `lightmap_uv`, which alone selects the lightmap chart. `Material` also gains `specular_texture` and `specular_color_texture` (`KHR_materials_specular`'s strength in alpha, colour in sRGB RGB), and an `occlusion_texture` other than the metallic-roughness map now shades: both were left out (`Ignored::SpecularMap` is removed; `Ignored::OcclusionMap` now names only an occlusion map on `TEXCOORD_2` or above). They load as any map: the UV set they name is required, their images are decoded, and a specular map on `TEXCOORD_2` or above fails the load; the `Basic` tier keeps their factors. Write `Some(MaterialTexture::new(index))` for `Some(index)` (other fields with `..MaterialTexture::new(image)`), set each map's `sampler.wrap` where `wrap` was set, add `uv1: [0.; 2]` to `Vertex` literals and `specular_texture: None, specular_color_texture: None` to `Material` literals without `..Default::default()`, and drop `Ignored::SpecularMap` arms ([guide](crates/sgl-3d/README.md#occlusion-and-specular-maps)).
- `sgl-3d` `ViewFrame::output` is now a `ViewOutput`: write `output: ViewOutput::Texture(&view)` where a frame passed `output: &view`. `ViewOutput::RenderTexture` draws a view into a scene render texture (`Scene::add_render_texture`) that a material shows as its emission map (`SurfaceMaterial::emission_render_texture`, `None` by default; add it to any `SurfaceMaterial` built field by field): an in-world monitor ([guide](crates/sgl-3d/README.md#render-textures)). Exhaustive matches on `SceneError` add `UnknownRenderTexture` and `RenderTextureInUse`.
- `sgl-webgpu` (new) is SGL's WebGPU backend for wgpu, ported from wgpu's own; SGL's browser builds now run on it, and `sgl-2d`, `sgl-3d` and `sgl-post-fx` no longer enable wgpu's `webgpu` feature. Beyond wgpu's backend, its adapters and devices report `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` where the browser has `texture-formats-tier2`, `Adapter::get_texture_format_features` reports the storage, render and multisample capabilities the browser's two format tiers add, and `create_render_pipeline_async` and `create_compute_pipeline_async` create a pipeline with the browser's asynchronous call and resolve to it, or to its validation or internal error. In the browser, add `sgl-webgpu` as a `wasm32` dependency and replace `wgpu::Instance::default()` with `sgl_webgpu::instance(&wgpu::InstanceDescriptor::new_without_display_handle())`; everything after is wgpu's API but for the differences its README lists (browser handles come from `sgl_webgpu::device_as_webgpu` and the like, not `as_webgpu`), and `sgl-2d`'s `Context` and `Gpu::headless_async` already do so. Native needs no change. The port carries wgpu's and wasm-bindgen's MIT notices in its `THIRD_PARTY_NOTICES.txt`.
- `sgl-3d` adds `Renderer::compile`, which readies a frame's shaders and pipelines before it, behind a loading screen: every one as a `CompileJob` for the game's threads (`CompileJob::label` names its stage), none created by the call, by the frame it readied or by the first refresh of each of the scene's live probes; FSR's upscaler still creates its own in the `View::new` or `View::resize` that builds its context and in the first frame after. In the browser, `CompileJob::run` starts WebGPU's asynchronous pipeline creation and returns, so the page does not stall while the browser compiles, and `Compilation::errors` is filled there too; the browser's device must come from `sgl_webgpu::instance`. `Renderer::new`, `View::new` and `View::resize` no longer create shaders or pipelines (FSR apart): the first frame that uses a stage does. No game-code changes are needed; to use it, call it each loading frame with `render`'s arguments, run `compilation.jobs` (all at once, or a handful a frame for a smoother loading screen), and keep presenting and calling `compile` until `compilation.ready()`, with no wait for the queue between batches ([guide](crates/sgl-3d/docs/README.md#compiling-ahead)).
- `sgl-2d` `SpriteInstance::normal`: a flipped (`flip_x`, `flip_y` or a negative `scale`) or rotated sprite's normal map lit it as if it were upright and unflipped, so a sprite flipped to face the other way was lit from the wrong side; the map's X and Y now turn with the sprite on the screen, under either camera convention, so such sprites look different. No game-code changes are needed.
- `sgl-3d` `Settings::soft_shadows`: a surface nearly edge on to a light (a hanging curtain under a high sun) followed its plane without bound and took up to half the light through an occluder above it, which normal maps showed as bright speckles; the plane is now followed no steeper than 10 m toward the light per metre across, so such surfaces keep the occluder's shadow; a surface the light grazes within about 6° of edge on shades some of itself again, so open ground under a sun lower than 6° is darker, slightly with the default 0.53° disc and by up to about three quarters with a 6–10° one. No game-code changes are needed.
- `sgl-3d` TAA and FSR: a scene holding a material whose shading may change (a game shader, moving normal layers, a render-texture screen), a blended material or a sprite batch made every TAA frame bind the temporal masks and run the masked resolve, and every TAA and FSR frame with such a material run the temporal composition pass; now only frames in which something marks them in that view do, and the two mask targets, once made, are kept while TAA or FSR runs. No game-code changes are needed.
- `sgl-3d` and `sgl-post-fx`, built without debug assertions, embed their WGSL without comments, indentation or trailing whitespace, every line kept so naga reports the same lines. No game-code changes are needed; build a browser game with the `web` profile in [Distributing a game](crates/sgl-3d/docs/README.md#distributing-a-game).
- `sgl-post-fx` `PostFXContext::new` uploads its blue-noise tables from stored bytes instead of parsing DiligentFX's C++ text. No game-code changes are needed.
- `sgl-3d`'s licence notices reproduce the 2008 INRIA notice of the Bruneton sky functions, which only the embedded shader carried. Regenerate the game's distribution notices.
- `sgl-3d` `Settings::screen_space_indirect`: each slice's samples now reach the full `screen_space_indirect_radius` (they stopped a step short), which slightly changes the bounce at both levels; turning it off releases its pipelines and bind groups as well as its targets, and `Renderer::compile` after turning it back on readies them again. No game-code changes are needed; a game that compiles ahead calls `compile` after turning it on, as after any settings change.
- `sgl-net` now exposes `udp` and `websocket` as independent, default-on Cargo features. Games using `default-features = false` must enable the transports they use. No game-code changes are needed.
- `sgl-2d` builds `fetch_runtime_bundle` with the narrower futures utility dependency and `TextRenderer` with fontdue’s standard-library maps. No game-code changes are needed.
- `sgl-3d` dynamic GI (`Settings::dynamic_gi`): two renderers given the same scene, settings and frames lit the volume's probes, and so drew their frames, slightly differently, varying from run to run; the probes now hold the same light on every run, so frames with dynamic GI on are reproducible on the same device. No game-code changes are needed.
- `sgl-3d` TAA and FSR: adding, removing, showing, hiding or swapping the model of an instance, moving a static one, replacing a model's geometry or a `Scene::set_material` edit that changes what is drawn re-armed TAA across the whole view for twelve frames (FSR saw nothing); the frame after now marks only where the instance stood and stands, so the rest of the view keeps its history and FSR rejects the instance's old pixels too. Past 1024 marked meshes (or 2²¹ of their triangles) pending before a frame, or for an instance drawn with a shader that displaces its vertices and reads no time, TAA still re-arms the view. No game-code changes are needed.
- `sgl-3d` adds, in the browser, `asset::load_slice_in_browser(&bytes, options).await` and `asset::decode_image_in_browser(&bytes).await`, which have the browser decode PNG and JPEG images off the page's thread into the new `Image::Browser` (copied into its texture, and the ray source, on the GPU); before, the only browser loader, `load_slice`, decoded them in WASM on the page's thread, which it still does. Replace `asset::load_slice_with_options(&bytes, options)?` with `asset::load_slice_in_browser(&bytes, options).await?`; decode decal and cookie images yourself (`Image::Rgba8`), since `add_decal_image` refuses a browser image with `SceneError::MissingDecodedImage`. Native is unchanged; on wasm32 an exhaustive `match` on `asset::Image` adds `Image::Browser`. `diagnostics::read_map_async` (new) reads a material map's texels back from its texture and the ray source.
- `sgl-3d` `View`, `Scene` and `Renderer` keep their state on the heap, so holding, returning or moving one no longer fills the browser's debug stack, and SMAA's lookup tables are decoded and uploaded once per renderer, the first frame a view may run SMAA, instead of in every view's creation; `ViewError::LookupTextures` is removed, as a view no longer decodes them. A game that boxed these values to spare the stack may stop; remove any `ViewError::LookupTextures` match arm. Nothing else changes.
- `sgl-3d` adds outlines of selected instances: `Scene::add_selection(&[InstanceId])` (`set_selection`, `remove_selection`) and `FrameInput::outline` (`Outline`: the selection, a width in output pixels and sRGB colours in sight and hidden; `None` by default) draw a line around them over the view's finished picture, before the HUD ([guide](crates/sgl-3d/README.md#outlines)). No game-code changes are needed; code that builds a `FrameInput` field by field adds `outline: None`, and exhaustive matches on `SceneError` add `UnknownSelection`.
- `sgl-3d` `Scene::add_materials` and `add_sprite_image` upload a decoded image's (`asset::Image::Rgba8`) first level and return, and the GPU builds its mip chain before the next frame or probe capture draws; before, the scene built it on the CPU, blocking the caller. `Rgba8MipChain::new` builds the same chains on the CPU. Minified textures look slightly sharper: levels are the area-weighted box mean of the level above in place of a wider tent filter. No game-code changes are needed; a game that prepared `Rgba8MipChain`s only to keep the page responsive can pass `Image::Rgba8` instead.
- `sgl-3d` adds world-space sprites: `Scene::add_sprite_image`, `add_sprite_batch` (`sprite::SpriteBatch`: facing, masked or blended, sizing), `set_sprites` (`sprite::Sprite`: pivot, size, rotation, atlas `SpriteRegion`, tint) and their `set_`/`remove_` operations draw each batch as one instanced draw facing every view; mist now faces the view's own axes, unskewed by TAA's jitter, and is ordered along its view axis. No game-code changes are needed; an exhaustive `SceneError` match adds `UnknownSpriteImage`, `UnknownSpriteBatch`, `SpriteImageInUse` and `InvalidSprite` ([guide](crates/sgl-3d/README.md#world-space-sprites)).
- `sgl-3d` `asset::Ignored` gains `MorphTargetAttribute { mesh, primitive, target, name }`: a morph target's `TEXCOORD_n`, `COLOR_n` or other displacement besides `POSITION`, `NORMAL` and `TANGENT` was dropped silently and is now listed in `Asset::ignored` (still not applied). Add an arm for it to any exhaustive `match` on `Ignored`; nothing else changes.
- `sgl-3d` `deformation::Rig::joint_matrices(&locals)` returned a new `Vec<Mat4>` every call and panicked on local matrices fewer than the rig's nodes; it now composes into a reused `deformation::JointMatrices` and returns `Result<(), deformation::RigError>`, refusing local matrices that are not one per node and joints or their ancestors' parents naming a missing node. Keep a `let mut joints = JointMatrices::new();` beside the pose, then `rig.joint_matrices(&locals, &mut joints)?;` and pass `joints.matrices()` where the returned vector went.
- `sgl-3d` `asset::load` and `load_slice` load `EXT_mesh_gpu_instancing` nodes into the new `Asset::instanced` (`InstancedMesh`: one mesh, once, with each node's instance `transforms`), which `Scene::add_asset` prepares as a model each in the new `AssetIds::instanced`; before, a file requiring the extension was refused and one using it drew each instanced node once. Loading installs nothing: add an instance of `ids.instanced[i]` at `asset_pose * transform` for each placement wanted ([guide](crates/sgl-3d/README.md#instanced-gltf-nodes)). Such a file no longer lists `Ignored::Extension("EXT_mesh_gpu_instancing")`; exhaustive matches on `asset::Ignored` add `Instancing` and `InstanceAttribute`. Code that builds `Asset { .. }` adds `instanced: Vec::new()`, and code that builds `AssetIds` adds `instanced`.
- `sgl-3d` `asset::load` and `load_slice` load glTF triangle strips and fans as triangle lists, `KHR_mesh_quantization` files (integer positions, normals, tangents, UVs and morph displacements) and `EXT_meshopt_compression` and `KHR_meshopt_compression` files (gltfpack `-c`/`-cc`, decoding compressed buffer views at import without reading fallback buffers); before, they refused all three. An unnormalized integer `TEXCOORD_0`/`TEXCOORD_1` now loads as its value, not normalized. The Meshopt port carries meshoptimizer's MIT notice in `THIRD_PARTY_NOTICES.txt`. No game-code changes are needed.
- `sgl-3d` `Antialiasing::Fsr2` and `Fsr3` run in the browser, and on any adapter without the native FSR features, where it grants `float32-filterable` and six storage textures a stage; before, they resolved to TAA there. `graphics_device::fsr_features` requests that feature, with `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` where the adapter has it, when the adapter lacks the native set. Update `sp-fidelity` and `sp-fidelity-wgpu` with SGL. No game-code changes are needed.
- `sgl-3d` `animation::Pose` (new) samples imported clips as glTF interpolates them (`Pose::sample` with `Wrap::Clamp` or `Wrap::Loop`, `Clip::duration`), crossfades poses (`Pose::blend`) and layers additive ones (`Pose::add`); `deformation::Node`'s rest transform moves from `translation`/`rotation`/`scale` into `rest: Transform`, and `Node::rest()` becomes `node.rest.matrix()`. Replace a hand-written sampler with `pose.sample(&rig, clip, time, Wrap::Loop); pose.local_matrices(&mut locals);` then `rig.joint_matrices(&locals, &mut joints)?` and `&pose.morph_weights`.
- `sgl-3d` `View` creates its local-light shadow atlases when a frame or probe capture first places a local shadow, not in `View::new`, so a view without one holds none. No game-code changes are needed.
- `sgl-3d` `asset::load` and `load_slice` load a glTF's `KHR_lights_punctual` lights into the new `Asset::lights` (`AssetLights`, placed with `PunctualLight::place`); before, the extension was ignored and a file requiring it was refused. A file whose lights the extension forbids (a bad type, negative intensity, zero range, invalid cone, a zero-scale spot or sun node) now fails to load. Loading installs nothing. Code that builds `Asset { .. }` adds `lights: Default::default()`.
- `sgl-3d` planar reflections (new): `Scene::add_planar_reflector(PlanarReflector::new(point, normal))` and `SurfaceMaterial::planar_reflector` make an opaque or masked surface mirror the scene, at `Settings::planar_reflections` (`Off`, `Quarter`, `Half` by default, `Full`); `View::planar_reflections` reports each picture. Code that builds a `SurfaceMaterial` or `Settings` field by field adds `planar_reflector: None` or `planar_reflections`; otherwise no game-code changes are needed.
- `sgl-3d` `timing::PassTime` gains `passes`, the timed passes in its group. No game-code changes are needed unless a game builds a `PassTime`.
- `sgl-post-fx`: a technique's pipeline comes from a `render_technique::PipelineCompiler` (in place by default; `set_pipeline_compiler` on the context, TAA and SSR), which is handed a `DescribePipeline` that passes the pipeline's descriptor to a sink, and an effect whose pipelines are not all ready returns `PostFxExecutionStatus::Pending`. `create_shader(file_name, entry_point, macros)` takes no device, `Shader`'s module is `Shader::module(&device)` in place of a public field, and `PostFXRenderTechnique::initialize_pso` takes the compiler and a `&'static str` name first. Direct callers update their arguments; games using SGL3D change nothing.
- `sgl-3d` adds HDR effects: a game's WGSL function over each view's resolved HDR frame, with its linear colour, depth and distance along the view ray, after TAA or FSR and before depth of field, motion blur, bloom and the tone map (`Scene::add_hdr_effect`, `hdr_effect_parameters_layout`, `remove_hdr_effect`, `Scene::hdr_effect` for `FrameInput::hdr_effect`, `None` by default; [guide](crates/sgl-3d/README.md#hdr-effects)); `DiagnosticTarget::HdrEffect` reads its frame. No game-code changes are needed; code that builds a `FrameInput` field by field adds `hdr_effect: None`, and exhaustive matches on `SceneError` add `UnknownHdrEffect` and `HdrEffectParameters`, on `DiagnosticTarget` `HdrEffect`. A material shader's `scene_depth` now returns `SCENE_DEPTH_FAR` at the sky under an orthographic or finite-far camera too, not the far plane's depth, and its module may call `projected_view_depth`, a name it can no longer declare.
- `sgl-3d` adds depth of field: `Settings::depth_of_field` (`DepthOfField::Off` by default, `Low`, `Medium`, `High`) focuses the antialiased frame through `FrameInput::depth_of_field` (`DepthOfFieldParameters`: focus distance, f-number, sensor height), after TAA or FSR and before motion blur; `DiagnosticTarget::DepthOfField` reads the focused frame. No game-code changes are needed; a game that matches every `DiagnosticTarget` adds the new variant.
- `sgl-3d` live specular probes (new): `Scene::add_live_specular_probe` places a probe the renderer captures on the GPU (`LiveSpecularProbe`, whose `hidden_groups` keep the reflecting object out of it), `set_live_specular_probe` moves it, and `Renderer::refresh_specular_probe(.., probe, ProbeRefreshPace::FacePerCall)`, called between frames when the game chooses, refreshes it with no readback or upload; the probe shows its last whole cube until the next is published ([guide](crates/sgl-3d/README.md#live-specular-probes)). Beside live probes, baked probes must be `Rgba16Float` at the same face size. Exhaustive matches on `SceneError` add `UnknownLiveSpecularProbe`. No other game-code changes are needed.

## 0.9.3 — 2026-11-20

Update SGL crates together to `0.9.3` and commit the lockfile. Existing game
code, settings and baked assets carry over.

- `sgl-3d` `Renderer` and `View` now skip shader and pipeline creation for unused GI, shadow, deformation, culling and optional image passes at startup. No game-code changes are needed.

## 0.9.2 — 2026-11-20

Move every SGL crate to `0.9.2` together and commit the updated `Cargo.lock`.
Games updating from 0.9.1 can keep their code, settings and baked assets.

- `sgl-3d` `Renderer` now creates each geometry pipeline on its first draw in a frame or probe capture, replacing eager creation during setup and scene changes. No game-code changes are needed.
- `sgl-3d` `View::new` and `View::new_surface` defer local exposure and presentation pipelines until the first frame that uses each one. No game-code changes are needed.

## 0.9.1 — 2026-11-20

Move every SGL crate to `0.9.1` together and commit the updated `Cargo.lock`.
No game code, data or settings changes are needed. Existing baked assets and
BC7 exports need no regeneration. Refresh the game's distribution notices to
carry the updated shadow-code attribution.

- `sgl-3d` ray-traced shadows no longer flash dark squares around thin geometry as coverage changes. No game-code changes are needed.

- `sgl-3d` `Settings::contact_shadows`: a floor seen near edge-on and the frame's border no longer shadow themselves in bands; a caster only a few pixels wide casts a thinner contact shadow. No game-code changes are needed.
- `sgl-3d` soft shadows (`Settings::soft_shadows`): a surface tilted to a large sun or a large point or spot light no longer shadows itself, and a caster's penumbra on a slope is no longer narrowed. No game-code changes are needed.

## 0.9.0 — 2026-11-20

Move every SGL crate to `0.9.0` together and commit the updated `Cargo.lock`.
Game code must change: `FrameInput::environment` is a `FrameEnvironment`,
`Settings::fsr_sharpening` and `fsr_sharpness` become `sharpening` and
`sharpness`, and `Scene::set_decal` loses its device argument; the first
three entries give each migration. `Settings`, `FrameInput`, `Light` and
`Fog` literals that name every field add the new fields below. The image
changes without code changes where soft shadows and sharpening now apply at
High, where a material has an occlusion map, and where dynamic GI occludes
the sky's reflection. Regenerate the game's distribution notices. Existing
baked assets and BC7 exports need no regeneration.

- `sgl-3d` `FrameInput::environment` is now `FrameEnvironment` (`None`, `Map(id)`, `Sky(Sky)`), was `Option<EnvironmentId>`: write `FrameEnvironment::Map(id)` for `Some(id)` and `FrameEnvironment::None` for `None`. `Sky` is a new procedural sky lit by the frame's directional lights, whose `illuminance` and `color` are then their light above the air. It gives diffuse and specular environment light, scaled by `diffuse_environment.intensity` and `reflection_environment.intensity`, and lights the dynamic GI volume, the fog's ambient share and probe captures; lower `hemisphere_light` where it stood in for sky light.
- `sgl-3d` `Settings::fsr_sharpening`/`fsr_sharpness` become `sharpening`
  (`settings::Sharpening::Preset`, `Off`, `On`) and `sharpness`, and now
  sharpen every antialiasing mode once, in post; TAA frames are sharpened on
  High by default, and FSR1 (`Upscaling::On`) follows `sharpness` instead of
  a fixed strength. Migrate `fsr_sharpening: true/false` to
  `Sharpening::On/Off` and rename `fsr_sharpness`; set `Sharpening::Off` to
  keep the previous TAA, SMAA and unantialiased image, and `sharpness: 0.9`
  for the previous FSR1 strength. Saved settings with the old keys still load,
  the keys dropped (unknown keys are ignored), as `Sharpening::Preset`:
  convert them on load as above. Timing group `sharpening` is new; `spatial upscale` times EASU alone,
  and an unsharpened EASU frame's final pass is timed under `tone map`.
- `sgl-3d` `Scene::set_decal` no longer takes the device, as `set_light`:
  `scene.set_decal(&queue, id, decal)`.
- `sgl-3d` `Settings::contact_shadows` (new, `Off` by default; `Short`, `Medium`, `Long`): screen-space contact shadows for the directional light with cascades, at the cost of the opaque stage's two-pass form. New timing group `contact shadows`. Distribution notices gain Bend Studio's Apache-2.0 notice: regenerate the game's notices. No game-code changes are needed.
- `sgl-3d` shading: a material's occlusion map now also shadows direct light (micro-shadowing), where it occluded ambient light only; materials without one are unchanged. No game-code changes are needed; lower `occlusion_strength` to weaken it, and look at occlusion-mapped materials under grazing light. Probe captures and other bakes taken before keep the earlier light and need no regeneration; recapture deliberately if the difference matters.
- `sgl-3d` `Fog::start` (new, 0 by default): the frame's fog medium begins that many metres from the camera, leaving nearer surfaces unfogged. No game-code changes are needed.
- `sgl-3d` `Sky::aerial_perspective` (new, default 1): under a procedural sky, distant opaque and blended surfaces, glow and mist take the air's haze through the fog volume. Set 0 for none. Frames without a sky are unchanged; no code changes are needed.
- `sgl-3d` adds `FrameInput::local_exposure` (`LocalExposure`, both
  contrasts 1 by default, which changes nothing); below 1 it draws large
  bright or dark regions toward middle grey before the tone map and keeps
  local detail. Timing group `local exposure` is new. No game-code changes
  are needed.
- `sgl-3d` `View::geometry_stats_by_model` polls once and borrows one
  completed frame's per-model counts for multiple lookups. Existing
  `geometry_stats_for_model` calls need no changes.
- `sgl-3d` `View` now creates volumetric fog and occlusion-culling pipelines
  on first use and keeps them for later frames. No game-code changes are needed.
- `sgl-3d` `Settings::screen_space_indirect` (new, `Off`) and
  `FrameInput::screen_space_indirect_radius` (new, 5.0 m): opt-in diffuse
  bounce between nearby on-screen surfaces. Add both fields to exhaustive
  literals or use `..`. Game shaders may now call `pack2x16float`,
  `unpack2x16float` and `quantizeToF16`, and `Scene::add_shader` refuses a
  module that declares `ScreenIndirect`, `ScreenIndirectView`,
  `ScreenIndirectTaps`, `ScreenIndirectKept`, `camera_screen_indirect`,
  `raster_screen_indirect` or a `screen_indirect_*` or `SCREEN_INDIRECT_*`
  name: rename any such declaration; no other game-code change is needed.
- `sgl-3d` `Light` gains `cookie: Option<LightCookie>` (default `None`): a
  spot projects a decal image (`LightCookie { image, up }`) that multiplies
  its light by the image's colour times alpha on surfaces, ray hits and the
  fog; an image a light projects cannot be removed, and `add_light` and
  `set_light` can now return `UnknownDecalImage` and `DeviceLimit`. A `Light` literal that
  names every field adds `cookie: None`; one built with
  `..Default::default()` needs no change.
- `sgl-3d` dynamic GI: where the volume lights a surface, the sky's share of
  its environment specular is now occluded by the sky the probes see, so
  shaded and enclosed surfaces stop reflecting the sky at full strength. No
  game-code changes are needed.
- `sgl-3d` `Settings::soft_shadows` (new, `Preset`: on at High, off at Low): camera shadows from the maps widen with distance from the caster by `DirectionalLight::angular_diameter` and a point or spot light's `radius`, under TAA or FSR at `ShadowQuality::High`. No game-code changes are needed; set `SoftShadows::Off` for the fixed filter.

## 0.8.1 — 2026-11-19

Move every SGL crate to `0.8.1` together and commit the updated `Cargo.lock`.
No game-code changes are needed. Existing baked assets and BC7 exports need
no regeneration.

- `sgl-post-fx` `ScreenSpaceReflection` (SGL3D Crystal) now weights reflection history by the motion of the reflector and the reflected source. Smooth changing light can retain history during camera motion. No game-code changes are needed.

## 0.8.0 — 2026-11-18

Move every SGL crate to `0.8.0` together and commit the updated `Cargo.lock`.
Game code must change: a renderer is now a `Renderer` and one `View` per
camera, `Scene::update_mist` loses its queue argument and
`Renderer::ray_traced_shadows_in_effect` takes the primary view's settings;
the entries below give each migration. Direct `sgl-post-fx` callers follow
its entries too. Existing baked assets and BC7 exports need no regeneration.

- `sgl-3d` TAA: a moving instance posed from its last submitted pose no
  longer re-arms full rejection across the whole view (its motion vectors
  re-arm only the pixels it covers and leaves), and a camera at rest away
  from the render origin is no longer taken as moving on f32 rounding of its
  matrices. Thin and sub-pixel detail now settles at rest while anything
  else in the scene moves, on screen or off. Appearances, departures,
  showing or hiding, model or geometry replacement, a moved
  `Mobility::Static` instance, drawing-changing material edits and a changed
  `FrameInput::visibility_mask` still re-arm the view. No game-code changes
  are needed; pose movers as `Mobility::Moving` every frame, as before.
- `sgl-post-fx` `TemporalAntiAliasingAttribs`: the resolve no longer
  compares cameras on the GPU; new `camera_motion` (with `padding0` to
  `padding2`, now 32 bytes) carries it, set from the new
  `TemporalAntiAliasing::camera_moved(&current, &previous)` over the
  cameras given to the context. `rigid_object_motion` is now for changes no
  motion vector describes. Direct callers set
  `camera_motion: u32::from(TemporalAntiAliasing::camera_moved(&curr, &prev))`
  and stop raising `rigid_object_motion` for moves whose motion vectors they
  write.
- `sgl-3d` motion vectors: an unchanged camera and pose now write exactly
  zero motion at any distance from the render origin (the previous position
  was composed in another order, leaving about 2e-4 px 100 m out). No
  game-code changes are needed.
- `sgl-post-fx` TAA, every flag: a still pixel (motion under 0.01 px on
  both axes) reads its own history instead of reprojecting by that residue,
  so outlines at rest no longer drift past the scene's radiance range far
  from the render origin. No code changes are needed.
- `sgl-3d` temporal masks (FSR's transparency-and-composition mask, TAA's
  responsive masks): an opaque or masked material with a game shader
  (`SurfaceMaterial::shader`) was marked on every frame; it is now marked
  only while its module reads `ctx.time` or `ctx.phase`, or in the frame
  after `Scene::set_shader_parameters` or `Scene::set_instance_shader_data`
  changes what it reads (an edited masked material over its whole
  footprint), so a still shaded surface now reaches TAA's resting stability
  and FSR's locks. Overlapping blended surfaces and glow could raise a
  pixel's reactivity above 0.9 (two 0.9 draws gave 0.99); reactivity now
  combines within AMD's recommended 0.9. No game-code changes are needed;
  write shader parameters and instance data only when they change
  (rewriting the same values marks nothing).
- `sgl-3d` glow (`Scene::update_effects`): its reactive-mask value was its
  radiance times alpha in the scene's light units; it is now that at the
  frame's exposure (`FrameInput::exposure`), what the glow adds to the
  displayed frame. No game-code changes are needed.
- `sgl-3d`: the sky's motion vectors follow a turn of
  `Backdrop::Environment`'s `yaw` between finished frames as well as the
  camera's rotation, so TAA, FSR and motion blur track a rotating backdrop;
  before, the sky wrote the camera's rotation only. A change of brightness,
  colour or environment still writes no motion. No game-code changes are
  needed.
- `sgl-3d` reflections: Crystal (the default screen-space method) keeps its
  accumulated history on a surface that moves with the camera, such as a
  vehicle a chase camera follows; its reflections there drifted by a pixel a
  frame or flickered while it moved. Velvet at
  `Settings::screen_space_reflections` Half keeps its history at the
  silhouettes of moving or camera-followed objects, which were noisy while
  they moved. No game-code changes are needed.
- `sgl-3d` ray-traced shadows (`Settings::ray_traced_shadows`): the denoiser
  and the temporal blend now keep a surface's history when the camera
  follows it or travels fast toward still scenery (they compared depths
  through the camera alone and against an absolute metre), and no longer let
  surfaces under a metre apart far away share history. No game-code changes
  are needed.
- `sgl-3d` `FrameInput::fog` (`Fog::length`): changing the fog length no
  longer restarts the volumetric fog's history and jitter. The fog
  reprojects through the last frame's length, so a length animated or
  recomputed every frame keeps accumulating. No game-code changes are
  needed; a game that held its length constant to keep fog history may now
  animate it.
- `sgl-3d` `Renderer`, `View`, `ViewFrame`, `ViewError`: a renderer now
  draws several views of one scene in one frame. `Renderer::new(&device)`
  takes only the device; each camera is a `View::new(&renderer, …)` or
  `View::new_surface(&renderer, …)` taking the old `Renderer::new` and
  `Renderer::new_surface` arguments after the renderer. `resize` and the
  per-camera queries (`render_size`, `scene_size`, `output_encodes_srgb`,
  `antialiasing_in_effect`, `fsr_error`, `geometry_stats`,
  `local_shadow_stats`, `occlusion_culling_in_effect`, and with
  `diagnostics` `diagnostic_target`, `diagnostic_draws`,
  `diagnostic_view_times`, `geometry_stats_for_model`,
  `take_frame_probe_reports`) move to `View`; `render` takes
  `&mut [ViewFrame { view, input, settings, output, timing }]`;
  `finish_frame(&mut scene)` is unchanged; `RendererError` is `ViewError`;
  `capture_specular_probe` and `capture_specular_probe_async` take the
  `&mut View` whose shadow maps they borrow, after `scene`. Game code must
  change; a single view:

  ```rust
  let mut renderer = Renderer::new(&device);
  let mut view = View::new(&renderer, &device, &queue, format, size, scale, &settings)?;
  // each frame, after editing the scene:
  view.resize(&device, size, scale, &settings);
  renderer.render(&device, &queue, &mut encoder, &mut scene,
      &mut [ViewFrame { view: &mut view, input: &input, settings: &settings, output: &target, timing: None }]);
  queue.submit([encoder.finish()]);
  renderer.finish_frame(&mut scene);
  ```
- `sgl-3d` several views: the first listed `ViewFrame` is the frame's
  primary view; its `hardware_ray_tracing`, `dynamic_gi`,
  `anisotropic_filtering`, diagnostics layers and visibility mask (for rays)
  apply to the frame, and dynamic GI follows its camera. A view left out of
  a finished frame of its scene restarts its history, and still reads back
  its statistics for the frames it was in. List every view of a frame in
  one `render`: two renderers drawing one scene in a frame make the first's
  views restart every frame. Each view holds its own targets, FSR context
  and local-light shadow atlas. One renderer shows one scene at a time. No
  game-code change beyond the migration above for a single view.
- `sgl-3d` `Renderer::ray_traced_shadows_in_effect`: takes the frame's
  primary view's settings after the view's (`(&settings, &primary,
  &scene)`), whose `hardware_ray_tracing` every view of the frame takes; it
  read the view's own, which was wrong for a secondary view. For one view
  pass its settings twice: `ray_traced_shadows_in_effect(&settings,
  &settings, &scene)`.
- `sgl-3d` `Scene::update_mist`: drops its unused `queue` argument. Game
  code changes: `scene.update_mist(&device, &positions)`.
- `sgl-3d` `Renderer::finish_frame`: commits what the frame drew (each
  instance's pose, visibility and shader data, deformations, shader
  parameter blocks, the rigid-change signal and static-edit bounds as they
  were when `render` ran); scene edits made after the submission and before
  `finish_frame` no longer become the finished frame's state (which zeroed
  the next frame's motion) and belong to the next frame, judged against
  what that frame drew (a model swapped back in that window raises the
  rigid-change signal). A frame rendered
  and not finished (its encoder dropped, or `finish_frame` omitted), whether
  or not its commands were submitted, and then rendered again as the same
  frame no longer restarts TAA, screen-space (Crystal, Velvet) and
  world-space reflections, ambient occlusion or ray-traced shadows; FSR
  still restarts, and filtered fog skips one frame of reprojection. A cut
  in an unfinished frame holds until a frame is finished (the next frame
  resets too, whatever its `camera_cut` says), and a stage switched off in
  the unfinished frame (antialiasing, a reflection method, another
  projection) restarts on the next, as after a finished one; ambient
  occlusion and ray-traced shadows continue, as FSR does when it did not
  run in the unfinished frame. Ray-traced
  shadows hold one more reduced-resolution texture while they run. No
  game-code change.
- `sgl-3d` `Scene::set_shader_parameters`: a material that gains or changes
  its shader no longer writes one frame of motion from all-zero parameters;
  its first frame measures from its own block. No game-code change.
- `sgl-3d` `diagnostics::Counters`: gains `deformations`, the deformations
  the deform pass dispatched. A game that builds `Counters` with a struct
  literal adds the field.
- `sgl-post-fx`: `TemporalAntiAliasing`'s motion-adaptive resolve reads each
  of `RenderAttributes::responsive_masks` as its largest value over the
  pixel's 3x3 neighbourhood, as FSR dilates its masks, so the jittered edges
  of still marked content settle at the mask's strength instead of
  alternating with full strength; marking now reaches one pixel beyond what
  the mask covers. No game-code changes are needed.
- `sgl-post-fx` `screen_space_reflection::RenderAttributes::motion_vectors_srv`:
  SSR's temporal pass now reads depth motion from the motion vectors' Z
  (previous minus current camera Z) and W (its validity, above 0 valid) and
  compares history with the depth that gives, so it requires a four-channel
  view (such as `Rgba16Float`) and panics on fewer, as motion-adaptive TAA
  does. Direct `sgl-post-fx` callers pass `[ndc_x, ndc_y, depth_motion,
  valid]`; a still scene passes `[x, y, 0., 1.]`. SGL3D games need no
  change.
- `sgl-post-fx` `TemporalAntiAliasing`, `ScreenSpaceReflection`: executing
  the same frame index again repeats that frame, its reset included, instead
  of restarting history. No change for callers that advance the index.

## 0.7.1 — 2026-11-18

Move every SGL crate to `0.7.1` together and commit the updated `Cargo.lock`.
No game-code changes are needed. Existing baked assets and BC7 exports need
no regeneration.

- `sgl-3d` reflections: world-space rays and Velvet keep their accumulated
  history on a surface that moves with the camera, such as a vehicle a chase
  camera follows. Its reflections were noisy while it moved and settled only
  at rest; they are now as steady in motion. No game-code changes are
  needed.

## 0.7.0 — 2026-11-17

Move every SGL crate to `0.7.0` together and commit the updated `Cargo.lock`.
A game that uses `sgl-3d` through its settings needs code changes only where
it awaits a probe capture in the browser, matches `DiagnosticTarget`
exhaustively, or looks up GPU timing groups by name; a direct caller of
`sgl-post-fx`'s TAA updates its attributes. `sgl-core`, `sgl-net` and
`sgl-input` have no API changes. Existing baked assets and BC7 exports need
no regeneration. Most of this release corrects what SGL3D rendered: expect
the image to change where the entries below say so.

- `sgl-3d::Renderer::capture_specular_probe_async`,
  `sgl-3d::diagnostics::read_async` and
  `sgl-2d::canvas::Renderer::read_scene_async` (with `CaptureError`, now on
  every target) await their readback, so they run in the browser too;
  `capture_specular_probe`, `diagnostics::read` and `read_scene` block on
  them natively, as before. In a browser build, where it always failed,
  `capture_specular_probe` is gone: await `capture_specular_probe_async`.
- `sgl-3d::diagnostics::DiagnosticTarget::Antialiased` (`diagnostics`
  feature) returns the last frame's linear HDR scene as antialiasing leaves
  it (TAA's or FSR's output, else the composite). Exhaustive
  `DiagnosticTarget` matches add `Antialiased`.
- `sgl-post-fx` `temporal_anti_aliasing`: `FeatureFlags::MOTION_ADAPTIVE_HISTORY`
  adds motion-adaptive history rectification, which keeps static sub-pixel
  geometry steady at rest while camera motion, object motion and depth
  disocclusion restore full rejection. Direct callers replace the unused
  `TemporalAntiAliasingAttribs::padding0` with `rigid_object_motion` (default
  zero), setting it when rigid geometry moves, appears or departs (the struct
  remains 16 bytes), and add `responsive_masks: &[], neighborhood_motion: None`
  to `RenderAttributes` to keep the resolve as it was; those two inputs
  (`NeighborhoodMotion`) let the flag reject history at rest where content
  changes without a motion vector of its own, and
  `TemporalAntiAliasing::prepare_responsive_variant` creates such a resolve
  ahead of the frame that needs it. Under the flag
  `RenderAttributes::motion_vectors_srv` must have four channels (such as
  `Rgba16Float`): Z the surface's previous minus current camera-space Z and W
  its validity (above 0 valid); the closest-motion history's Z and W carry
  holds. Under every flag an edge in motion no longer gets a fringe brighter
  or darker than anything in the scene: history is clipped within the
  neighbourhood's min/max range as well as its variance box.
- `sgl-3d` TAA uses that motion-adaptive history. Static sub-pixel geometry
  settles at rest, near, far and against the sky. Full rejection returns on
  camera motion, rigid changes, a changed `FrameInput::visibility_mask`, a
  `Scene::set_material` edit that changes what is drawn, local motion and
  disocclusion, and, with the camera at rest, wherever content changes
  without a motion vector of its own: blended surfaces, additive effects,
  mist, heat shimmer and moving normal layers (by the reactive and
  transparency-and-composition masks, now drawn in TAA frames that can mark
  them), and pixels within 32 to 63 pixels of anything moving a pixel a frame
  or more, so a deforming or skinned surface leaves no ghost where it was.
  The pass timing group `FSR composition` is renamed `temporal composition`,
  and TAA adds `TAA motion reach`: update any timing lookups by those names.
  No settings and no other game-code changes are needed.
- `sgl-3d` FSR2 at the frame's edges and corners: no darkened corner pixel
  (14% at the bottom-left on some jitter phases), no negative values in the
  column the camera turns towards at Ultra Performance, and no dip below the
  scene beside a brighter surface at the edge. It takes `sp-fidelity` and
  `sp-fidelity-wgpu` 0.3.2, which correct three faults of AMD's FSR2 there.
  FSR3 is unchanged. No game-code changes are needed.
- `sgl-3d` heat distortion (`Settings::heat_distortion`) now marks the
  transparency and composition mask where it covers, so FSR, and TAA by the
  entry above, no longer hold the shimmer as static detail. No game-code
  changes are needed.
- `sgl-3d` world-space reflections (`Settings::world_space_reflections`): a
  surface beside a nearer one, or meeting another at a crease, keeps its own
  reflection up to the edge (it took up to 72% of the other's over a few
  pixels); a reflection beside an untraced surface or a blended receiver no
  longer fades toward its fallback along a line one or two pixels wide; and
  the opaque surface a moving blended receiver uncovers no longer fades in
  over about a second. Image-changing along those edges only; no settings.
  No game-code changes are needed.
- `sgl-3d` ray-traced shadows (`Settings::ray_traced_shadows`): thin lit
  features against the sky or an unlit surface, and normal-mapped surfaces
  under a low light, no longer read as shadowed where nothing occludes them;
  a feature one render pixel wide at an odd column or row takes its own
  shadow, where it took its neighbours'; a one-pixel slit showing a far
  surface takes that surface's shadow from the texels about it. No settings.
  No game-code changes are needed.
- `sgl-3d` hardware ray tracing (`Settings::hardware_ray_tracing`) no longer
  traces a frame as if a model were absent when its BLAS was compacted just
  before it (seen on Metal under GPU load, one frame of rays through it
  meeting nothing): the TLAS keeps the built BLAS until the GPU has finished
  the compacted copy. No game-code changes are needed.
- `sgl-3d` over-range radiance that a backend stores as +infinity no longer
  presents black or NaN: reflection source completion reads the lit colour
  and the ambient light, and motion blur, bloom, tone mapping and the
  transmission copy read the scene colour, as 65504. It showed under opaque
  fog, where occlusion hides ambient light, behind a transmissive surface,
  and where neither TAA nor FSR ran. No game-code changes are needed.
- `sgl-post-fx` SSR now treats as background only depths at or beyond the
  camera's far plane, whatever the near plane (it lost surfaces past 909 m
  with a 1 mm near plane, past 9.1 km with 0.1 m), and every pass after the
  full-resolution mask takes eligibility from it rather than re-testing the
  8-bit roughness. No game-code changes are needed.

## 0.6.0 — 2026-11-12

Move every SGL crate to `0.6.0` together and commit the updated `Cargo.lock`.
Apply the SGL3D migrations below. The other five library crates have no API
changes; no game-code changes are needed for them.
Existing baked assets and BC7 exports need no regeneration.

- `sgl-3d` removes the Git-only FSR3 frame generation, `Settings::frame_generation`,
  `Presenter` and `PresentationFrame`. Use `Renderer::new_surface`, render
  scene and UI into the acquired surface, submit once, call
  `Renderer::finish_frame`, then present through wgpu. Use
  `Renderer::output_encodes_srgb()` to match direct UI composition to the output.
  FSR2/FSR3.1 upscaling and AO remain available. Remove saved frame-generation
  choices in consumers.

- `sgl-3d::Settings::ambient_occlusion` now matches raster jitter, advances
  XeGTAO's sample phase with effective TAA/FSR, and temporally filters visibility
  before lighting, including moving receivers. All antialiasing modes accumulate
  AO; Off/SMAA keep a fixed sample phase. Camera cuts and AO changes restart
  history. No game-code changes are needed.
- `sgl-3d::diagnostics::DiagnosticTarget::Motion` changes from RG16Float to
  RGBA16Float: RG retains UV motion, B is previous-minus-current perspective
  view depth in metres, and A marks valid depth motion. Update diagnostic
  readback strides from 4 to 8 bytes/texel; consumers needing UV use RG.

- `sgl-3d::Antialiasing` now offers mutually exclusive `Fsr2` and `Fsr3`
  temporal upscaling, with unchanged defaults and TAA fallback; FSR3 does not
  enable frame generation. Rename `Fsr2Quality` to `FsrQuality`, settings
  `fsr2_quality`/`fsr2_sharpening`/`fsr2_sharpness` to `fsr_*` (including saved
  data), `graphics_device::fsr2_features` to `fsr_features`, `Renderer::fsr2_error`
  to `fsr_error`, and diagnostics `disable.fsr2` to `disable.fsr`.
  Exhaustive `Antialiasing` matches must handle `Fsr3`.
- `sgl-3d` now uses the published `sp-fidelity` and `sp-fidelity-wgpu` crates
  instead of temporary Git pins, with frame generation disabled. Remove local
  patches for the old Git source if present; otherwise no game-code changes
  are needed. Refresh dependency notices; licence obligations are unchanged.

- `sgl-3d` showcase renders move from repository PNGs to a Cloudflare-hosted
  gallery with Slide/Toggle feature comparisons and a scene sidebar. Use the
  hosted README image URLs; publishing now uses
  `spdeploy --operation deploy --no-ui` and cached, bounded curl downloads.
  Install curl on the publishing machine; no game-code changes are needed.
- `sgl-3d::Fog::length` changes now restart fog history instead of reusing
  density at the old range's positions. No game-code changes are needed.
- `sgl-3d::MaterialShader` masked shadow casters now evaluate all material
  maps and mapped normals before custom coverage, matching camera passes;
  cached shadows follow material edits and scrolling normals too.
  No game-code changes are needed.
- `sgl-3d::ReflectionMethod::Velvet` and world reflections now reproject
  hit depth along the view ray, reject offscreen history candidates before
  choosing one, and compare depths in the previous camera's space. This
  prevents misplaced or discarded history; no game-code changes are needed.
- `sgl-3d::SurfaceMaterial::anisotropy_strength` now uses the decal-adjusted normal in the
  separate material pass, matching devices with larger attachment budgets.
  No game-code changes are needed.

- `sgl-3d-examples::{bistro, browser_bistro}` and `measure-browser` now accept
  `--split` to diagnose the existing two-pass opaque path and record
  `split_opaque` in reports. Defaults are unchanged; rebuild the examples to
  use the diagnostic, with no game-code or asset changes.

- `sgl-3d-examples::{bistro, browser_bistro}` accept explicit
  `transmissive_materials` fixture authoring for dielectric bulb shells; the
  opt-in `prepare-bistro-practical-lights.ts` recipe enables practical shadows
  instead of the baseline's unshadowed points. Existing fixtures are unchanged;
  generate the separate recipe to try it, with no game-code or asset changes.

- `sgl-3d-examples::{bistro, browser_bistro}` reports now include actual
  local-shadow atlas occupancy, overflow and draw work, with first-frame
  population separate from measured frames. Rebuild the examples to record
  these fields; no game-code changes or asset regeneration are needed.

- `sgl-3d-examples` now includes an optional Intel Sponza/Colorful Curtains
  lighting workload alongside Bistro, with neutral baselines and a source-HDR
  sunlit/GI recipe covering the full building rather than only the atrium.
  Run the [local-only bootstrap](examples/sgl-3d/SPONZA.md)
  and explicit sky/gallery-reflection exports; no game-code changes are needed.

- `sgl-3d` Bistro fixtures now use higher sunlight, façade-covering GI,
  authored point lights and ACES filmic instead of broad building shadow
  and emissive-only lamps. Rebuild the example and replay the fixtures;
  no game-code changes or asset regeneration are needed.

- `sgl-3d::{SceneOptions, PreparedModelOptions}`: scenes can now explicitly
  omit ray-only data with `RayData::Disabled`; existing constructors retain
  it. Use matching options for manually prepared models.
  `Renderer::{dynamic_gi_in_effect, ray_tracing_in_effect,
  ray_traced_shadows_in_effect}` now take `&Scene` after `&Settings`, and
  `world_space_reflections_in_effect` reports the same scene-aware fallback.
  ETC2/ASTC material images can omit their RGBA companion only when ray data
  is disabled; enabled rays and decal uploads reject a missing companion.
  No rendering settings are silently rewritten.

- `sgl-3d::SceneError` adds `MissingDecodedImage` and `RayDataMismatch`
  for missing ETC2/ASTC ray/decal companions and mismatched scene/model
  capabilities. Add both variants to exhaustive matches.

- `sgl-3d::asset::LoadOptions::budget`: import safety caps are now explicitly
  configurable with checked `LoadBudget::new(source_bytes, decoded_bytes)`;
  defaults remain 4 GiB per cap natively and 1 GiB on wasm32. Add `budget`
  to exhaustive `LoadOptions` literals, or use `..Default::default()`.
  Supplied images now count toward the decoded cap too; large callers must
  raise it explicitly or split their load. KTX2 constructors have matching
  `*_with_budget` variants; existing calls retain their defaults.

- `sgl-3d-examples::browser_bistro`: real prepared glTF scenes can now be
  measured and captured in WebGPU with shared native cameras, explicit
  fixture settings and optional lossless image deduplication during export.
  Run the [Bistro workflow](examples/sgl-3d/BISTRO.md); existing assets and
  library defaults are unchanged, and no game-code changes are needed.

- `sgl-3d-examples::browser_baseline`: `measure-browser --baseline` now
  measures a textured moving scene and bounded upload phases, with optional
  prepared mips, reduced-resolution spatial upscaling and frame capture.
  The existing streaming benchmark remains the default; no game-code changes
  are needed.

- `sgl-3d::asset::{CompressedFormat, CompressedImage, Image}`: material
  images now support ETC2 RGBA8 and ASTC 4×4 stored mip chains with an explicit
  decoded level-zero ray/decal companion, plus prepared `Rgba8MipChain`
  uploads. Request the matching compression features; existing BC7 struct
  literals must add `decoded_level_0: None`, and exhaustive matches must add
  `Image::Rgba8Mips`, `CompressedFormat::Etc2Rgba8` and
  `CompressedFormat::Astc4x4`. Existing BC7 exports need no rebake.

- `sgl-3d::Settings::upscaling`: reduced-resolution scenes can now opt into
  portable spatial upscaling after tone mapping; the default remains `Off`
  and native FSR2 is unchanged. Set `upscaling: Upscaling::On` with a smaller
  `scene_resolution`; settings literals without a default tail must add the field.

- `sgl-3d::Renderer`: unused FSR2 masks and post-processing targets are no
  longer always allocated, and XeGTAO retains unchanged bind groups between
  frames. No game-code changes are needed. Distribution notices now include
  the additional AMD FSR1 source attribution; regenerate the game's notices
  when adopting the port.

## 0.5.0 — 2026-10-24

New sgl-2d features; nothing changes for a game that does not opt in.

- `sgl-2d::canvas::Renderer::set_sprite_filter(linear)`: sprite pages were
  always sampled nearest; linear sampling is now selectable (nearest stays the
  default). Under linear sampling every fragment's sample is clamped half a
  texel inside its sprite's page rect, so atlas neighbours never bleed and
  1:1 sprites and text stay texel-exact. Opt in with
  `renderer.set_sprite_filter(true)`; otherwise no game-code changes are needed.
- `sgl-2d::canvas::SpriteInstance::shape`, `sgl-2d::canvas::Shape`,
  `sgl-2d::UiFrame::rounded_rect`: anti-aliased signed-distance rounded
  rectangles (fill, inner border of a given width and colour, corner radius)
  drawn through the sprite pipeline with the usual z order, clip and rotation,
  one target pixel wide at any UI scale. `SpriteInstance::new` sets
  `shape: None`; a `SpriteInstance` struct literal written without
  `..SpriteInstance::new(..)` must add `shape: None`. Draw one with
  `frame.rounded_rect(rect, radius, fill, border_width, border_color)`.
- `sgl-2d::UiFrame::clip()`: returns the clip currently applied, so a widget
  that clips its own text can narrow it and restore it instead of replacing an
  enclosing scroll area's clip. No game-code changes are needed.

## 0.4.2 — 2026-10-13

- `sgl-3d::Settings::tone_mapping`: fixed AgX is now selectable Khronos PBR
  Neutral (default), `AcesFilmic`, or `Agx`; grading stays neutral. Set
  `tone_mapping: ToneMapping::Agx` to retain the former transform and
  `ColorGrading::agx_look`; otherwise no game-code changes are needed.
  Distribution notices now include Khronos's Apache-2.0 attribution.
- `sgl-3d::Renderer::new`: browser float composition textures were incorrectly
  sRGB-encoded; float textures now stay linear on both platforms. No game-code
  changes are needed for composition. Direct surface callers use
  `Renderer::new_surface(device, queue, &surface_config, &surface_caps, device_scale, settings)`
  to select transfer from the actual format, colour space and capabilities.
- Repository: each crate's examples and integration tests moved to the
  unpublished `examples/<crate>` and `tests/<crate>` packages; run examples
  with `cargo run -p <crate>-examples --example <name>` (was `-p <crate>`).
  Published packages are unchanged; no game-code changes are needed.

## 0.4.1 — 2026-10-13

- Move every SGL crate to `0.4.1` together. Fixes only, but some change a
  signature, refuse input that loaded before, or change output; read every
  entry below. Compile breaks include `CollisionConfig` literals,
  `Grid2::filled`, custom `DatagramTransport`s, `EndpointConfig` literals,
  `sgl-2d` texture uploads, `scroll_area_end` and `Overlay` literals,
  `Scene::update_mist` and `update_effects`, newly native-only capture APIs
  on wasm32, and exhaustive matches on `GridError`, `AseDirection`,
  `AsepriteError`, `SceneError` and `Ignored`.

### sgl-core

- `CollisionConfig`: public fields let literals and mutation bypass
  validation; fields are now private, and `new` also panics on a negative or
  non-finite `skin`, `snap_distance` or `block_epsilon`, or an `up` whose
  length overflows. Migration: build with `CollisionConfig::new(up, skin,
  snap_distance, normal_threshold, block_epsilon)`, read through `up()`,
  `skin()`, `snap_distance()`, `normal_threshold()` and `block_epsilon()`,
  and reconstruct to change a value.
- `Grid2::filled`: panicked when the cells could not be allocated; now
  returns `Result<Self, GridError>` with new `GridError::TooLarge`.
  Migration: `Grid2::filled(w, h, 0u8)?`; exhaustive matches add the arm.
- `derive_stream_seed` components no longer cancel, so every derived seed
  changes, and `Rng::usize` on wasm32 now gives native's values. Content
  regenerated from a persisted base seed (worlds, replays) changes:
  regenerate it, or store the derived seeds before upgrading.
- `FrameAnimation::new` now panics on an infinite `fps`, and
  `FrameAnimation::tick`/`AnimationSequence::tick` ignore a nonpositive, NaN
  or infinite `dt`. Pass a finite `fps` and positive elapsed time.
- `StateHasher` promises distinct digests only within one schema; encoding
  and digests are unchanged. Games hashing several kinds of state in one
  stream add a leading tag or version.
- Fixes: `move_and_collide`, `sweep_aabb` and `snap_to_ground` no longer
  miss exact touches, grid-cell-boundary contacts or tiny motion, keep skin
  back-off on the swept path (diagonal slides stop slightly earlier), never
  push a body deeper into a solid it starts inside, and block one-way
  platforms by motion into the face under a tilted `up`; huge `ColliderSet`
  boxes no longer walk every cell; `AnimationSequence` ping-pong and
  zero-duration steps play once; `SequenceStep::RandomPause` is documented as
  `[min, max]`. No game-code changes.

### sgl-net

- `udp::DatagramTransport`: `send` now returns `io::Result<()>` and
  `receive` `io::Result<Option<(usize, SocketAddr)>>`, so refused sends keep
  their work and socket errors no longer end the poll. Standard adapters
  need no change; custom transports return their send result (temporary
  buffer exhaustion as `WouldBlock`), `Ok(None)` when empty and `Err` for a
  failed receive.
- `EndpointConfig::max_reliable_transmissions` is removed: UDP resends back
  off up to 1 s, and a peer closes `TimedOut` only after `timeout_ms` of
  silence, or 2 × (`timeout_ms` + 1 s) without acknowledgement. Migration:
  delete the field from literals; set `timeout_ms` for how long a stalled
  peer may last.
- `ClientIo::disconnect`/`ServerIo::disconnect`: an open connection now
  reports exactly one `Disconnected { reason: Local }` on every transport
  (was nothing, `Peer` or timing-dependent), a UDP client still in its
  handshake too (without `Connected`), and `ServerIoMux` forwards it.
  Games that clean up when they call `disconnect`: ignore that event, or
  move the cleanup to it.
- Configuration now refused: `NativeWebSocketClient::connect` with any
  scheme but `ws` (`InvalidInput`; it connected `wss://` in plaintext),
  WebSocket subprotocol names that are not one non-empty HTTP token, and
  `BrowserWebSocketConfig::latest_buffered_bytes` below
  `ENVELOPE_HEADER_LEN + MAX_LATEST_STATE_BYTES` (1186). Use `ws://` and
  terminate TLS at the edge, rename subprotocols on both peers, and raise a
  smaller watermark.
- `MemoryServerIo::send` after a disconnect returns `UnknownConnection`
  (was `Disconnected`), as every other server transport does. Match
  `UnknownConnection`.
- Changed behaviour, no game-code changes: native WebSocket reports a
  dropped stream as `Peer` and bad framing as `ProtocolViolation`; an
  over-cap inbound message on a full lane closes with `ProtocolViolation` at
  once (it waited on native, and closed `InboundOverflow` in the browser); browser `InboundOverflow` and
  `ProtocolViolation` closes reconnect under `ReconnectPolicy`, whose
  `max_attempts` count restarts only after a connection stays up
  `max_delay_ms`; native sockets set `TCP_NODELAY`; a 0 ms first round trip
  seeds UDP retransmission timing; `Delivery::LatestState` docs now promise
  it waits only for lane frames flushed with or before it.
  `udp::LANE_MESSAGES_PER_PEER_PER_POLL` is public.
- Fixes: UDP handshakes survive lost, reordered or late accepts, denies,
  confirms and cookies, including after `stop_admission`; closing and dropped
  endpoints notify peers and keep acknowledging through the grace;
  `ThreadedUdpServer` delivers messages before `Disconnected`, sends what was
  queued before `disconnect`, and no longer panics after a worker panic;
  `NativeWebSocketClient::connect` tries every resolved address, IPv6
  literals included, within one `handshake_timeout`; IPv6 literal origins are
  accepted; WebSocket worker fairness, keepalive, graceful close, browser
  flush pacing and `disconnect` during backoff; `memory_duplex` unreliable
  bounds; dual-stack challenge buckets. No game-code changes.

### sgl-2d

- Texture uploads: `Renderer::upload_texture`, `upload_normal_map`,
  `upload_light_cookie`, `SpritePass::upload`, `upload_normal` and
  `LightPass::upload_cookie` return `Result<(), TextureError>`, and
  `Renderer::replace_texture`/`SpritePass::replace`
  `Result<bool, TextureError>` (new `sgl_2d::canvas::TextureError`), where
  they panicked or ignored bad input; a normal map before its diffuse is
  `TextureError::DiffuseNotUploaded`, and a second one replaces the first.
  Handle or `.expect` each result and upload the diffuse first.
- `UiFrame::scroll_area_end` now takes the area's offset; a wheel tick
  scrolls only the innermost hovered area (from the next frame), areas nest
  within and restore the enclosing clip, and while the scrollbar shows,
  content is clipped `Ui::SCROLLBAR_WIDTH` (8 px) short. Migration:
  `frame.scroll_area_end(&mut offset);`, keep rows within
  `rect.max.x - Ui::SCROLLBAR_WIDTH`, and drop any `set_clip` that only
  restored the outer clip.
- `Overlay::units: WorldUnits` (new, default logical pixels): world-channel
  overlays under a world-unit camera shrank by `pixels_per_unit`. World
  gizmos set `units: camera.units()`; literals without
  `..Overlay::new(white)` add `units`.
- `Renderer::ui_size()` and `ui_pixel_scale()` (new): a target over 4096²
  scaled down laid the UI out too large and off the pointer; it now keeps
  the requested size. Lay out over `ui_size()` instead of
  `target_size() / ui_scale` and raster text at `ui_pixel_scale()`.
- Aseprite: `pingpong_reverse` tags parse as new
  `AseDirection::PingpongReverse` (was `Other`), and a frame past
  `meta.size` is new `AsepriteError::FrameOutsideSheet`; one-frame Hash
  exports and dotted titles now load. Add the variants to exhaustive
  matches; re-export sheets whose frames overrun.
- `Renderer::read_scene`, `capture_scene` and `CaptureError` are now
  native-only; in the browser they hung the tab. Browser games drop those
  calls.
- `fetch_runtime_bundle` (wasm) fetches assets relative to the manifest's
  directory (was `assets/` beside the page). Serve the manifest from the
  asset root, e.g. `fetch_runtime_bundle("assets/manifest.txt")`.
- `TextRenderer`: glyph pages are reused least recently used first, a
  glyph larger than a page gets its own (past the device limit, the upload
  fails with `TextureError::TooLarge`), and ring widths cap at
  `MAX_RING_WIDTH`. Call `end_frame` once per presented frame and log rather
  than unwrap page uploads.
- Fixes: UI layering of modals, popovers, panels and long draw lists;
  dropdown opening, closing and blocking; number-field drag, click and
  typing; line-edit clear layout; password clear zeroizes in place; splitter
  bounds; same-frame release and press; text laid out per exact size and
  nonpositive sizes; 2D light NaN and shadow caps; oversized swapchains,
  targets and sprite and shadow buffers; `DrawList::sort` with NaN `z`;
  `Overlay::circle` with a nonpositive radius. No game-code changes.

### sgl-3d

- `Scene::update_mist` and `update_effects` now return
  `Result<(), SceneError>`; oversized submissions to them and
  `update_fog_volumes` return `SceneError::DeviceLimit` and keep the
  previous content. Handle or `?` the result.
- Scene validation refuses invalid values that reached the GPU: material
  factors out of range or non-finite (new
  `SceneError::InvalidMaterialFactors`), non-finite normal, coat and bump
  scales, lightmap offsets and baked irradiance outside finite `0..=65504`,
  non-finite UVs, deformation weights whose sum overflows f32, anisotropic
  meshes whose tangents lie along their normals
  (`SceneError::MissingAnisotropyTangents`), `CompressedImage` sides above
  16384, and decal atlases past the device or 2 GiB (browser) and 8 GiB
  (native). Supply finite in-range values and non-parallel tangents;
  exhaustive `SceneError` matches add the variant.
  `Scene::set_baked_specular_probes` refuses a box whose extent overflows
  f32 with `ProbeError::InvalidProbe`; give it a finite extent.
- glTF import (`asset::load*`): malformed files panicked, aborted or loaded
  wrongly; malformed GLB headers, accessors, sparse accessors, images and
  KTX2 data, node cycles or multiple parents, singular joints, invalid
  material factors, repeated keyframe times, mismatched morph target counts,
  URIs outside the glTF's directory or through symlinks, and assets past the
  load budget now fail the load naming the element. Images and attributes it
  does not use (`TEXCOORD_2`+, `COLOR_1`+, `_NAME`) are skipped and listed as
  new `Ignored::Image` and `Ignored::Attribute`; `TEXCOORD_1` loads as
  `Vertex::lightmap_uv`; tiny uniform scales load; `EXT_materials_bump`
  defaults to 1. Buffer and image URIs must be embedded or relative regular
  files without `..` or symlinks, buffers must match `byteLength`, and
  PNG/JPEG sides must be at most 16384. Move referenced files beside the
  glTF or into its subdirectories, replace symlinks with files, split
  oversized images or assets, and re-export other files that now fail; add
  the arms to exhaustive `Ignored` matches; set `lightmap_uv` to `[0, 0]` on
  static models the irradiance bake does not chart.
- `Scene::add_shader` now refuses loops it cannot bound
  (`ShaderError::UnboundedLoop`) and declarations of WGSL built-in or
  SGL3D names (`ShaderError::NameTaken`). Rename such helpers (for example
  `my_smoothstep`); keep each loop counter's test and step in the loop's
  own test and update, start it at or below its limit, and set a nested
  `break if` loop's counter just before it. `MaterialVertex::tangent` docs now match behaviour:
  a vertex without tangents gets an arbitrary unit tangent, never zero.
- `diagnostics::read` is now native-only. Browser games drop the call.
- Changed look, no game-code changes: `ColorGrading` blends shadows (not
  highlights) with midtones, and negative `hue` wraps; `AutoExposure`
  ignores near-black pixels in its average and lands on target after long
  frames, and a non-finite or negative speed takes the default (use
  `f32::MAX`, not infinity, for instant); non-sRGB 8-bit outputs (and float
  outputs in the browser) are sRGB-encoded, no longer dark; SMAA runs after
  tone mapping; glow in fog looks dimmer; heat distortion under FSR2 is
  smaller; orthographic views shade with the camera's axis; lights reach
  surfaces facing them through the coat normal or any of their sphere;
  `Light::specular` governs coat and sheen dimming; blended `keeps_specular`
  materials fade diffuse transmission with coverage, and transmission dims
  beneath a sheen; fog froxels stay square.
- Fixes: ray-traced shadows lift ray origins off distant receivers;
  reflection (Velvet, Crystal, world-space) edge, history and step-cap
  fixes; dynamic GI history, ray budget and spacings past 170 m; fog, FSR2
  and exposure history resets; skinning, morph, deformation and anisotropy
  NaNs; local-light shadow slots and stale cached shadows; probe grids and
  captures; cull buffer, BLAS and pipeline growth past device limits. No
  game-code changes.

### sgl-post-fx

- WGSL `ProjectDirection` (`PostFX_Common`) takes the near plane's view Z as
  a fifth argument, so rays toward the camera no longer trace mirrored.
  WGSL calling it adds `g_Camera.fNearPlaneZ`.
- `ScreenSpaceReflectionAttribs::temporal_radiance_stability_factor`
  defaults to 0.95 (was 1.0, which left reflections dark after a reset).
  Set 1.0 explicitly to keep it; SGL3D already used 0.95.
- `ScreenSpaceReflection` reports a miss for a world normal whose squared
  length is more than 0.1 from 1, and caps `most_detailed_mip` at the top
  level. Games feeding SSR directly write unit world normals.
- Fixes: SSR half-resolution blocks, viewport edges, far-plane and NaN rays,
  off-screen history, mask-edge ghosting and step-cap streaks; TAA resize,
  first-frame, border and infinite-colour handling; `PostFXContext` frame
  description, camera buffer, half-precision depth toggle and frame index
  wrap. No game-code changes.

### sgl-input

- `Gamepad::name`, `is_pressed`, `value` and `Gamepads::gamepad` are now
  `#[must_use]`. Use or remove calls that discard them.
- Fixes: repeated presses, orphan releases and repeated `Connected` are
  dropped; macOS owner replacement keeps callbacks and background delivery,
  and input before an unplug is reported. No game-code changes.

### Packaging and examples

- Published packages no longer ship examples, tests, fixtures or unused
  vendored sources; `bytemuck`, `winit` and `pollster` are caret ranges, not
  exact pins. Distribution notices add NVIDIA Falcor's BSD-3-Clause notice
  and the vendored MIT OR Apache-2.0 Zstandard decoder; refresh the game's
  notices.
- `examples/direct-game` keeps one `Assets<Texture>` for
  `Renderer::white_texture`. Games that copied it pass their own texture
  cache.

## 0.4.0 — 2026-10-09

- Move every SGL crate to `0.4.0` together. Breaking: update `sgl-net`
  games, `FixedClock` callers, `SurfaceMaterial` and `Settings` literals
  and exhaustive `SceneError` matches as the entries below say.
- `sgl-net` `SendError::ReliableOverflow` → `SendError::WouldBlock`: a full
  reliable queue no longer disconnects the peer on any transport; the send is
  refused whole and may be retried. `Delivery::ReliableOrdered` →
  `Delivery::RELIABLE_ORDERED` (`Delivery::Reliable(Lane)`);
  `DisconnectReason::ReliableOverflow` → `InboundOverflow` (inbound only).
  `ClientIo::capacity(lane)` / `ServerIo::capacity(conn, lane)` are new
  required methods. `BrowserWebSocketConfig::reliable_buffered_bytes` now
  paces sends and must be at least `MAX_WEBSOCKET_FRAME_BYTES`;
  `ThreadedUdpServer::send` refuses connections it has not announced.
  Migration: rename the variants (exhaustive matches use
  `Delivery::Reliable(_)`); treat `WouldBlock` as "keep it and retry
  later", not as a lost connection; implement `capacity` on any
  `ServerIo`/`ClientIo` wrapper.
- `sgl-net` lanes: `RELIABLE_LANES` 1 → 4 independent lanes (each ordered on
  its own, unordered across lanes, own bounds, shared by weight). The new
  `ReliableConfig`/`LaneConfig` (`reliable` on `EndpointConfig`,
  `NativeWebSocketServerConfig`, `NativeWebSocketClientConfig` and
  `BrowserWebSocketConfig`; `memory_duplex_with`) replace
  `RELIABLE_OUTBOUND_*`, `RELIABLE_INBOUND_*`, `memory::MAX_RELIABLE_QUEUED`
  and `ThreadedUdpConfig::{reliable_queue_messages, reliable_queue_bytes,
  event_queue_messages}`, with the same values per lane (`DEFAULT_LANE_*`);
  `EndpointConfig::global_reliable_*_items` → `global_reliable_*_messages`,
  defaults 4,096 → 12,288 messages and 4 → 24 MiB.
  Migration: rename the constants and global fields, and move removed
  `ThreadedUdpConfig` bounds to `EndpointConfig::reliable.lanes[n]`; one-lane
  games change nothing else; others pick `Lane::new(n)` and set
  `config.reliable.lanes[n].weight`.
- `sgl-net` `MAX_RELIABLE_MESSAGE_BYTES` (64 KiB) →
  `ReliableConfig::max_message_bytes` (default
  `DEFAULT_RELIABLE_MESSAGE_BYTES`, 64 KiB; at most
  `RELIABLE_MESSAGE_BYTES_LIMIT`, 16 MiB); both ends must set the same cap,
  and `global_reliable_{outbound,inbound}_bytes` must be at least it. A lane
  holding no reliable bytes admits one message of any size up to the cap.
  Migration: use the constant or the configured value; delete game-side
  segmentation.
- `sgl-net` `Delivery::Unreliable(Lane)` (new): messages of at most
  `MAX_UNRELIABLE_BYTES` (1168) sent once, unordered, delivered at most
  once; a full send queue refuses with `WouldBlock`, and a receiver that is
  not polled drops its oldest unpolled ones. Migration: exhaustive
  `Delivery` matches add an arm.
- `sgl-net` wire format: UDP version 3 and WebSocket envelope version 2;
  old and new builds cannot connect, so rebuild servers and clients
  together and change the WebSocket subprotocol.
  `udp::MAX_RELIABLE_FRAGMENT_BYTES` 1168 → 1150; WebSocket frames carry at
  most `WEBSOCKET_FRAGMENT_BYTES` (16 KiB), so `MAX_WEBSOCKET_FRAME_BYTES`
  is 16,406 and an oversized frame is `ProtocolViolation` (was
  `Transport`). `Envelope` borrows its payload and gains
  `fragment: Fragment`, `encode_envelope(magic, &envelope)`, and
  `EnvelopeError` gains `InvalidLane`, `InvalidFlags` and `InvalidTotal`.
  `SimulatedConfig` gains `lane_loss_per_10k`. Migration: add
  `lane_loss_per_10k: [0; RELIABLE_LANES]` or `..Default::default()` to
  `SimulatedConfig` literals; direct envelope users pass an `Envelope`.
- `sgl-net` native WebSocket and UDP receivers: a lane past its `inbound_*`
  bounds (on UDP, or `EndpointConfig::global_reliable_inbound_messages`)
  stops taking messages until `poll` makes room, so the sender gets
  `WouldBlock` (was disconnected with `InboundOverflow`). A UDP sender
  waits while keepalives arrive; a native WebSocket sender still times out
  after its `timeout_ms`. No game-code changes needed; browser receivers
  still close on overflow, so size their `inbound_*` bounds for one poll
  interval.
- `sgl-net` UDP: a flush packs messages, latest state and acknowledgements
  into shared datagrams (was one item per datagram), so
  `max_packets_per_peer_flush` bounds datagrams, not messages. No game-code
  changes needed.
- `sgl-net` WebSocket: flushed latest state leaves ahead of lane frames
  flushed after it (was behind every released reliable frame), and a newer
  `send` no longer withholds it. No game-code changes needed.
- `sgl-core` `FixedClock`: accumulates exact `Duration` time (was `f32`
  seconds): `begin_frame` takes the frame's `Duration`, the `fixed_dt` field
  is now the `fixed_dt()` method beside `fixed_step()`, and `dropped_dt`
  reports unsimulated time. New opt-in `with_catch_up(hz, CatchUp { .. })`
  runs several steps per frame; `with_hz` and `new` keep one step per
  frame. Migration: pass the frame's elapsed `Duration` (e.g.
  `Duration::from_secs_f32(dt)` for an existing `f32` delta) and call
  `fixed_dt()`.
- `sgl-2d` `SpritePass::upload`: a handle already uploaded now has its pixels
  replaced (was ignored), and `SpritePass::replace` is public, so glyph pages
  from `TextRenderer::end_frame` update the existing pass. New
  `SpritePass::draw_stats` reports per-channel draws. No game-code changes
  required; games that upload unchanged textures every frame should upload
  only on change.
- `sgl-3d` programmable surfaces (new): `Scene::add_shader` takes a game's
  WGSL `material_vertex`, `material_surface` and `ShaderParams`, used by
  `SurfaceMaterial::shader` (`None` by default), with per-vertex data from
  `PreparedModel::with_shader_data`; blended materials may read
  `scene_volume_path`
  ([Programmable surfaces](crates/sgl-3d/README.md#programmable-surfaces)).
  Migration: `SurfaceMaterial` literals without `..` add `shader: None`;
  exhaustive `SceneError` matches add `UnknownShader`, `ShaderInUse`,
  `ShaderParameters`, `Shader`, `InvalidDisplacementBound` and
  `ShaderDataLength`.
- `sgl-3d` `Settings::volume_paths` (new, on by default; saved settings
  without it load on) and `Renderer::volume_paths_in_effect`. Migration: a
  `Settings` literal without `..` adds `volume_paths: true`.
- Docs: the [consumer guide](docs/README.md#physics) recommends custom
  arcade physics for most games and Rapier only where simulated physics is
  the game. No game-code changes needed.

## 0.3.0 — 2026-10-08

- Move every SGL crate to `0.3.0` together. Breaking: update `Asset`,
  material and `AlphaMode::Blend` literals and exhaustive `SceneError`
  matches as the entries below say.
- `sgl-3d` volumetric fog: a point or spot light's inverse square in the
  fog now adds the froxel's squared diagonal, so near lights no longer pulse
  or leave puffs, and their near fog is dimmer. Raise the light's
  `fog_energy` if its halo looks too faint; surfaces are unchanged.
- `sgl-3d` `Renderer::capture_specular_probe`: mip 0 held the one sample at
  each texel's centre, so a sub-texel emitter was stored at whole-texel
  energy or not at all; now each face renders at 2048 texels a side (or
  `face_size`, if larger) and is box-averaged to `face_size`. Captures take
  longer and use more memory, and fail in the browser before rendering. No
  game-code changes; re-export baked specular probes to pick it up; old
  exports still load.
- `sgl-3d` glTF loading: an unsupported extension listed only in
  `extensionsUsed` (an anisotropy texture's extensions included) no longer
  fails the load; it is left out and listed in the new `Asset::ignored`
  (`asset::Ignored`). Only unsupported `extensionsRequired` fail. Migration:
  `Asset` literals add `ignored: Vec::new()`; read `asset.ignored` after a
  load to see what was left out.
- `sgl-3d` occlusion maps, a load error before: one packed in the
  metallic-roughness image's red channel on `TEXCOORD_0` (ORM) occludes
  ambient diffuse, lightmap, atlas and ambient-cube diffuse and environment
  specular, taking the lesser of it and `Settings::ambient_occlusion`'s
  visibility where both apply; one in its own image or on another UV set
  loads unsampled (`Ignored::OcclusionMap`). New
  `asset::Material::occlusion_texture` (`None`), `occlusion_strength` (1)
  and `SurfaceMaterial::occlusion_strength`.
- `sgl-3d` `KHR_materials_ior` and `KHR_materials_specular`, a load error
  before: their factors set a dielectric's F0 and F90 through new `ior`
  (1.5), `specular` (1) and `specular_color` (`[1.; 3]`) on
  `asset::Material` and `SurfaceMaterial`; the defaults keep F0 0.04 and
  F90 1. Specular textures load unsampled (`Ignored::SpecularMap`).
  Migration: exhaustive material literals add the fields or take
  `..Default::default()`.
- `sgl-3d` `Scene::add_materials` and `set_material` refuse an IOR below 1,
  `specular` outside 0..=1 or a specular colour that is negative or not
  finite (`SceneError::InvalidReflectance`), and `occlusion_strength` outside
  0..=1 (`SceneError::InvalidOcclusion`). Migration: exhaustive matches on
  `SceneError` add both variants.
- `sgl-3d` binding tiers: a device with 48 or more sampled textures per
  shader stage takes `BindingTier::Extended`, any other `Basic`, reported by
  the new `Renderer::binding_tier()` (`graphics_device::BindingTier`). On
  `Basic`, devices with 21 to 47 (iOS GPUs older than Apple4, some Vulkan
  drivers), a material's anisotropy map gives way to its anisotropy
  factors, where it shaded before. No game-code change is needed; Metal on
  macOS, DX12 and Chrome's WebGPU take `Extended`.
- `sgl-3d` device floor: WebGPU's default limits (16 sampled textures per
  stage), down from 21, so a browser's default WebGPU adapter runs SGL3D,
  on `Basic`. On `Basic` baked light from a lightmap or irradiance atlas is
  non-directional and `Settings::dynamic_gi` resolves to `Off`, reported by
  the new `Renderer::dynamic_gi_in_effect(&settings)`; devices with 21 to
  47 lose both, where they ran before. No game-code change is needed.
- `sgl-3d` direct light: rough metals keep their multiply scattered energy
  under every light type (they were darker than under an even sky, and
  coloured metals shifted hue). Migration: none; lower any light intensity
  raised to make up for dark metals.
- `sgl-3d` environment specular reads a finer DFG table, so rough
  reflections change slightly. No game-code change.
- `sgl-3d` ray hits shade down to perceptual roughness 0.045, as raster does
  (was 0.0525). No game-code change.
- `sgl-3d` Fresnel is Schlick's fifth power (was Epic's exp2 fit), so
  highlights change slightly toward grazing. No game-code change.
- `sgl-3d` direct light on dielectrics: diffuse keeps only what the
  specular's Fresnel leaves, slightly darker. No game-code change.
- `sgl-3d` `LightShape::Point`/`Spot` `radius` and
  `DirectionalLight::angular_diameter` now also size specular highlights
  (they sized only ray ends), so the defaults widen highlights on smooth
  surfaces. Migration: none; a radius or angular diameter of 0 keeps a
  point's highlight and hardens ray-traced shadows.
- `sgl-3d` lightmaps, irradiance atlases, ambient cubes and the hemisphere
  fill light a material as the environment's diffuse light does (they took
  1 − F0 and 1, and no multiple scattering on metals). No game-code change
  or re-bake.
- `sgl-3d` multiple-scattered specular from the environment, hemisphere fill
  and volumes is darkened by `Settings::ambient_occlusion` and occlusion
  maps as specular (was left undarkened), so rough metals darken in creases.
  No game-code change.
- `sgl-3d` a lightmap's, atlas chart's or ambient cube's multiple-scattered
  specular takes the occlusion map as specular (was linearly), so occluded
  rough metals are slightly brighter. No game-code change.
- `sgl-3d` `DiagnosticTarget::Composite`'s alpha is 1 on opaque surfaces
  (was their base colour's alpha); the presented frame's is 1, as before.
  No game-code change.
- `sgl-3d` `KHR_materials_clearcoat` textures: load error → loaded and
  shaded on the `Extended` tier, the clearcoat normal map tilting the coat.
  New `asset::Material::clearcoat_texture`, `coat_roughness_texture`,
  `coat_normal_texture` (`None`), `coat_normal_scale` (1) and
  `SurfaceMaterial::coat_normal_scale`. Migration: literals add them or
  `..Default::default()`.
- `sgl-3d` `KHR_materials_iridescence`: unsupported → a thin film. New
  `asset::Material::iridescence` (0), `iridescence_ior` (1.3),
  `iridescence_thickness` (`[100., 400.]`), `iridescence_texture`,
  `iridescence_thickness_texture` (`None`), the first three on
  `SurfaceMaterial`. Migration: as above.
- `sgl-3d` `Scene::add_materials`/`set_material`: new
  `SceneError::InvalidIridescence` for a film outside its bounds.
  Migration: exhaustive `SceneError` matches add it.
- `sgl-3d` `Basic` tier: clearcoat and iridescence maps fall back to their
  factors, the clearcoat normal to the geometry normal. No game-code change.
- `sgl-3d` glTF: a primitive without `TEXCOORD_0` whose material has an
  emissive, normal or bump map loaded → refused. Migration: export UV0.
- `sgl-3d` `AlphaMode::Blend` gains `keeps_specular`: `true` fades only
  diffuse and emitted light by alpha, keeping reflections and highlights
  at full strength (glass); `false` is the previous behaviour, and glTF
  `BLEND` loads it. Migration: `Blend { receives_screen_space_reflections:
  r }` becomes `Blend { receives_screen_space_reflections: r,
  keeps_specular: false }`; patterns match `Blend { .. }`.
- `sgl-3d` transmission: new `transmission`, `thickness`,
  `attenuation_distance`, `attenuation_color` and `dispersion` on
  `SurfaceMaterial` and `asset::Material` (with `transmission_texture` and
  `thickness_texture`), loaded from `KHR_materials_transmission`,
  `KHR_materials_volume` and `KHR_materials_dispersion`, refract what lies
  behind on `Extended` and blend it through on `Basic`. Migration:
  exhaustive material literals take `..Default::default()` or the fields.
- `sgl-3d` a transmissive material draws with the blended surfaces whatever
  its alpha mode: it casts no shadow and rays pass through it. No game-code
  change.
- `sgl-3d` glTF files using those extensions, loaded opaque before, now load
  transmissive. No game-code change.
- `sgl-3d` `Scene::add_materials`/`set_material`: new
  `SceneError::InvalidTransmission` for values outside the extensions'
  bounds. Migration: exhaustive `SceneError` matches add it.
- `sgl-3d` `KHR_materials_sheen`, left out before: a sheen layer for cloth,
  through new `sheen_color` (`[0.; 3]`) and `sheen_roughness` (0) on
  `asset::Material` and `SurfaceMaterial` and `sheen_color_texture` and
  `sheen_roughness_texture` on `asset::Material`. Migration: exhaustive
  material literals add the fields or take `..Default::default()`.
- `sgl-3d` `KHR_materials_diffuse_transmission`, left out before: light
  passed through leaves, paper and, with `thickness`, volumes such as wax,
  through new
  `diffuse_transmission` (0) and `diffuse_transmission_color` (`[1.; 3]`)
  on `asset::Material` and `SurfaceMaterial` and
  `diffuse_transmission_texture` and `diffuse_transmission_color_texture`
  on `asset::Material`. Migration: as for the sheen.
- `sgl-3d` sheen and diffuse transmission maps bind on the `Extended`
  binding tier only; on `Basic` their factors apply alone. New
  `SceneError::InvalidSheen` and `InvalidDiffuseTransmission` refuse values
  outside glTF's ranges. No game-code change.

## 0.2.1 — 2026-10-07

- Move every SGL crate to `0.2.1` together; no API changes and no game-code
  changes.
- `Settings::ambient_occlusion` costs less GPU time; its output is
  unchanged.

## 0.2.0 — 2026-10-06

No baked or exported asset format changed: nothing needs re-baking. SGL3D's
[agent guide](crates/sgl-3d/docs/README.md),
[features](crates/sgl-3d/docs/features.md) and
[settings](crates/sgl-3d/docs/settings.md) describe 0.2.0.

### Upgrade steps

- Move every SGL crate to `0.2.0` (or `=0.2.0`) together; never mix 0.1 and
  0.2 crates. `sgl-core` and `sgl-input` have no API changes.
- Require wgpu and naga `30.0.1` (30.0.0 panics on WebGPU under current
  `wasm-bindgen`) and `sp-fidelity`/`sp-fidelity-wgpu` `0.2`, as caret
  requirements, not `=` pins. In the browser, require `wasm-bindgen` 0.2.127
  or later, with a `wasm-bindgen-cli` matching the game's `Cargo.lock`
  exactly: `cargo install wasm-bindgen-cli --version 0.2.129 --locked` for
  SGL's lockfile.
- glam 0.33: `sgl_3d::glam` moves from 0.30 to the glam of `sgl_core::math`
  and `sgl-2d`; drop conversions that only bridged them. A direct glam
  requirement needs 0.33.2. `Mat4::look_at_rh`/`look_to_rh` become
  `glam::camera::rh::view::look_at_mat4`/`look_to_mat4`, and projections
  `glam::camera::rh::proj::directx::{perspective, orthographic,
  perspective_infinite_reverse}` (same arguments).
- Game code calling wgpu, such as a 3D game's device and surface setup
  ([wgpu 30 changes](https://github.com/gfx-rs/wgpu/blob/v30.0.0/CHANGELOG.md)):
  `surface_texture.present()` becomes `queue.present(surface_texture)`;
  `SurfaceConfiguration` adds `color_space: wgpu::SurfaceColorSpace::Auto`
  (the old output) and `RequestAdapterOptions` `apply_limit_buckets: false`;
  `get_mapped_range` returns a `Result`; `VertexState::buffers` takes
  `&[Option<VertexBufferLayout>]`; `TextureUsages::TRANSIENT` is
  `TRANSIENT_ATTACHMENT`; WGSL integer vertex outputs declare
  `@interpolate(flat)`; Metal refuses a stage with more than 29 buffers and
  acceleration structures together.
- Regenerate the game's [licence notices](#licence-notices).

### sgl-2d

- `sgl_2d::render` (`Renderer`, `Sprite`, `SpriteBatch`, `TextureId` and the
  rest) is removed: port to the unchanged `canvas`, as
  [`examples/direct-game`](examples/direct-game/src/main.rs) does.
  - `render::Renderer::new(window)` becomes
    `canvas::Context::try_new_async(window, vsync)` (`try_new` natively) and
    `canvas::Renderer::new(&context, logical_w, logical_h, clear_srgb)`
    (`set_target_size` for native resolution); `resize` moves to `Context`.
    The canvas needs wgpu's default limits, not downlevel ones.
  - Textures become `assets::Texture`s in `Assets<Texture>`, uploaded with
    `Renderer::upload_texture` and drawn by handle (`white_texture` for flat
    quads).
  - `SpriteBatch::push(Sprite)` becomes `DrawList::push(SpriteInstance)`
    (`push_screen` for UI): `src: Some(Rect)`, `scale = size / source size`
    (× `pixels_per_unit` in world units), `position` at the centre (offset
    other pivots by `(0.5 - pivot) × size`, rotated), `rot`, ordered by `z`.
  - `view_projection` becomes `canvas::Camera` (`with_units`, `center`,
    `zoom`; no rotation). Tints and clear colours are sRGB
    (`canvas::linear_to_srgb`), or tints stay linear with
    `Renderer::with_lighting(LightingSpace::Linear)`.
  - A frame is `context.acquire()` (`None` replaces `FrameOutcome::Skipped`),
    `renderer.render(&context, &frame, &mut draw_list, &camera)`,
    `frame.present()`.
- `ui::edit_apply` is removed: use `UiFrame::line_edit`, or keep its logic in
  the game (backspace pops a character, then non-control characters append
  up to the limit).

### sgl-net

- `NativeWebSocketServer` keeps accepting after an accept error, where it
  closed the listener; server and client keep a backpressured peer when a
  ping or pong is due, where they disconnected it with
  `DisconnectReason::Transport`. No game-code changes.

### sgl-post-fx

Only for code that drives `sgl-post-fx` itself; SGL3D games need nothing.

- Pass `depth_buffer_srv` and `motion_vectors_srv` (filterable float, such
  as `Rg16Float`) to `temporal_anti_aliasing::RenderAttributes`, and drop
  `post_fx_context::RenderAttributes::motion_vectors_srv`,
  `CreateInfo::compute_closest_motion` and
  `PostFXContext::get_closest_motion_vectors`: TAA finds the closest motion.
- Set each `CameraAttribs`' clip planes with `set_clip_planes(near, far)`
  (far first for reversed-Z), or SSR and TAA keep no history.
- `ScreenSpaceReflectionAttribs::max_traversal_intersections` is capped at 256
  and `spatial_reconstruction_radius` at 8.

### sgl-3d: breaking changes

- **Settings** gains `fsr2_sharpening` (`true`), `fsr2_sharpness` (0.8),
  `smaa_quality` (`Medium`), `anisotropic_filtering` (`X8`), `shadow_quality`
  (`High`), `hardware_ray_tracing` and `ray_traced_shadows` (`false`),
  `ray_traced_shadow_quality` (`Preset`), `occlusion_culling` (`false`),
  `dynamic_gi` (`High`) and `fog_filter` (`true`); `Diagnostics` gains
  `dynamic_gi`. `world_space_reflections` is `WorldSpaceReflections`: `true`
  becomes `Moving`, `false` `Off`. A saved file holding the old bool fails to
  load: convert it where the game loads settings, or drop it (`Off`).
- **Struct literals** of `Settings`, `Light`, `DirectionalLight`,
  `asset::Material`, `SurfaceMaterial`, `asset::LoadOptions`, `Fog`, `Mist`
  and `ColorGrading` that name every field miss new ones (below, plus
  `Fog::sky_affect`, `Mist::drift`, `ColorGrading::agx_look`): build them
  with `..Default::default()`, and use `Decal::new(base_color)`,
  `InstanceState::new(model)` and `..DirectionalShadow::DEFAULT` in a
  `const`. New fields default to 0.1.0's look.
- **Device floor:** 21 sampled textures per shader stage (was 17; no known
  adapter offers 17–20) and `DownlevelFlags::INDIRECT_EXECUTION`, which
  `graphics_device::limits` requests; a game requesting its own must too.
- **Models:** `Scene::add_model` and `set_model` take a `PreparedModel`, not
  `Vec<ModelMesh>`: `scene.add_model(&device, &queue,
  PreparedModel::new(meshes)?)?`. `PreparedModel::new` validates and is
  `Send`, so prepare run-time geometry on worker threads.
- **Scene errors:** exhaustive matches add `TooManyLightmapCharts { .. }`,
  `TooManyLods`, `TooManySections`, `InvalidNormalLayers`, `InvalidOrigin`,
  `InvalidDynamicGiVolume`, `InvalidIrradianceVolume`,
  `InvalidIrradianceRegion` and `IrradianceRegionOutside`. Newly refused: a
  zero vertex normal (`NonFiniteGeometry`), over 65,536 distinct
  `lightmap_bounds` or 256 morph targets in a mesh, over 8 LODs a mesh
  (`set_mesh_lods`), a mesh over 8,388,608 triangles, and `add_instance`
  when the ray source is full (`DeviceLimit`).
- **Lights:** `LightShape::Point` is `Point { radius }` and `Spot` gains
  `radius` (use `LightShape::DEFAULT_RADIUS`; match `Point { .. }`). `Light`
  gains `fog_energy` and `shadow_opacity` (1); `DirectionalLight` those and
  `angular_diameter` (`SUN_ANGULAR_DIAMETER`). Sizes affect only rays.
  `add_light`/`set_light` refuse a negative or non-finite radius or fog
  energy, or an opacity outside 0..=1 (`InvalidLight`).
- **Directional shadows:** delete `DirectionalShadow::first_split`; SGL3D
  places the splits. A zero or non-finite `distance` no longer turns the
  shadow off (use `shadow: None`); distances stop at 8192 m.
- **glTF loading:** `asset::LoadOptions<'a>` gains a lifetime and the `Sync`
  callbacks `images` (return `ImageSource::Supplied(image)`, such as a BC7
  chain, to skip decoding a `GltfImage`) and `nodes`.
  `asset::load_slice_filtered(&bytes, pred)` becomes
  `load_slice_with_options(&bytes, LoadOptions { nodes: Some(&pred),
  ..LoadOptions::default() })`. `load_slice` now decodes `data:` URI images.
- **Materials:** `AlphaMode::Blend` is `AlphaMode::Blend {
  receives_screen_space_reflections }` (`false` is 0.1.0's; match
  `Blend { .. }`). `asset::Material` and `SurfaceMaterial` gain
  `normal_layers` (`None`) and `emits_into_gi` (`true`).
- **Frame time:** `FrameInput::elapsed_seconds` is `f64` (`as_secs_f64()`).
- **Internals now SGL3D's:** delete `FrameInput::crystal` and
  `CrystalParameters`; `Fog::detail_spread` and `temporal_reprojection`;
  `BloomParameters::low_frequency_boost`, `low_frequency_boost_curvature` and
  `high_pass_frequency`; `AutoExposure::min_log_luminance`,
  `max_log_luminance`, `filter_low`, `filter_high` and
  `exponential_transition_distance`. SGL3D keeps the old defaults. Auto
  exposure meters log2 luminance −8..8: to meter outside it, set
  `Exposure::stops = s` and shift the compensation curve's x by +s and
  `correction_min`/`correction_max` by −s.
- **Glow:** `effects::Glow::kind: f32` is `GlowKind`, which takes the removed
  `uv` and `other`: kind 0 is `Uniform`, 1 `Tapered { uv, profile:
  GlowProfile::default() }`, 2 `Line { other, offset }` (`offset` was
  `uv[0]`). `Glow` is no longer `Pod`.
- **Geometry statistics:** `Renderer::geometry_stats(&device)` takes
  `&mut self` and returns `Option<GeometryStats>` a few frames late (`None`
  until one arrives); opaque camera draws count per 128-triangle section.
  `geometry_stats_for_model(&device, &scene, model)` needs `diagnostics` and
  returns `Result<Option<_>, _>`. `lod` is a module (`MeshLod`,
  `MAX_MESH_LODS`).
- **Ambient occlusion:** a zero or non-finite
  `FrameInput::ambient_occlusion_radius` no longer turns AO off: set
  `Settings::ambient_occlusion` to `Off`. Radii clamp to 0.01–10000 m.

### sgl-3d: behaviour changes

These compile unchanged; check them on the game's routes.

- **Atmosphere off by default:** `FrameInput::new` sets `atmosphere: false`:
  set it `true` on frames that should show fog and mist.
- **Fog:** `Fog::ambient` defaults to 0 (was 1), so fog away from lights no
  longer glows (set `1.` for the old look); `Settings::fog_filter` blurs the
  froxels (`false` is 0.1.0's fog); directional shadows in fog fade over
  10–30 cm behind an occluder.
- **Shadows:** cascades split at 0.1, 0.2 and 0.5 of `distance` (Godot's),
  so near shadows are a little softer; receivers offset along the geometry
  normal, so shadow edges on normal-mapped surfaces and water stop crawling.
- **Coated materials:** `clearcoat` dims baked diffuse light (lightmaps,
  atlas charts, ambient cubes) as it dims live light.
- **TAA** keeps history under fast motion, as Godot's: fast surfaces are
  antialiased and softer. Timing group `DiligentFX closest motion` is now
  in `TAA`. TAA and reflections take no history from surfaces behind the
  last camera, and Crystal reflections stop smearing in fast motion.
- **Dither:** the output is always dithered by up to half an 8-bit step:
  exact image comparisons re-capture or allow one code value.
- **Draw order:** opaque and masked draws are built on the GPU, so coplanar
  surfaces in different draws have no defined winner: give an overlay a
  depth offset or make it a `Decal`.
- **World-space reflections** reach 1000 m (was 100 m); timing group
  `world reflection classify` joins `world reflection rays`.
- **Vertex packing:** vertex colours clamp to 0..1 and UVs are 16-bit across
  each mesh's UV rectangle: split a mesh tiled so often that 1/131,070 of its
  UV extent shows. Preparing a model costs more: check remeshing budgets.
- **Decals:** the scene's first decal, or removing its last, recompiles the
  lit pipelines: add decals at load if the hitch shows.
- **FSR2** falls back to TAA with `Renderer::fsr2_error` when wgpu rejects a
  pass, where it panicked, and runs at scene sizes under 64 pixels.

### sgl-3d: new features

- [Dynamic diffuse GI](crates/sgl-3d/README.md#dynamic-diffuse-gi):
  `Scene::set_dynamic_gi_volume` and `Settings::dynamic_gi`; a fixture a
  scene light stands for sets `emits_into_gi: false`.
- [Irradiance volume](crates/sgl-3d/README.md#irradiance-volume) the game
  computes and writes by region: `Scene::set_irradiance_volume`,
  `PreparedIrradianceRegion`, `write_irradiance_cells`.
- [Hardware ray tracing](crates/sgl-3d/README.md#hardware-ray-tracing)
  (opt-in; Metal on macOS 15 Apple silicon, Vulkan, DX12 tier 1.1 with DXC;
  no browser): request `graphics_device::ray_tracing_features(&adapter)`
  with `experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() }`
  and set `Settings::hardware_ray_tracing`; `Renderer::ray_tracing_in_effect`,
  `ray_tracing_error` and `ray_tracing_stats` report it. No feature
  requires it. Ray-traced shadows (`Settings::ray_traced_shadows`,
  `ray_traced_shadow_quality`) soften by light size while it is in effect;
  without it the shadow maps shadow everything.
- Occlusion culling (opt-in): `Settings::occlusion_culling`; timing groups
  `cull late`, `depth pyramid`, `geometry late`.
- [Scrolling normal layers](crates/sgl-3d/README.md#scrolling-normal-layers)
  animate water without uploads and mark FSR2's composition mask (timing
  group `FSR2 composition`).
- [Blended receivers](crates/sgl-3d/README.md#blended-receivers) take
  screen-space reflections (timing group `receivers`); world-space
  reflections `All` reflect static geometry too, best with hardware rays.
- `Scene::move_origin` keeps a large world near the origin
  ([lifecycle](crates/sgl-3d/README.md#retained-scene-and-frame-lifecycle)).
- [Settings](crates/sgl-3d/docs/settings.md) for shadow quality, SMAA
  quality, anisotropic filtering and FSR2 sharpening; the look fields above.
- [Diagnostics](crates/sgl-3d/README.md#validation-and-diagnostics) counters,
  resource sizes, per-view draws and times, and the `streaming` example.

### Licence notices

- `sgl-3d` and `sgl-post-fx` ship `THIRD_PARTY_NOTICES.txt` for their ported
  code, now including AMD FidelityFX Denoiser, AMD's single-pass downsampler,
  bcdec and Spartan Engine (all MIT). SGL's notices name Stephen Pryde.
- Follow the [distribution workflow](docs/licensing.md): regenerate the
  game's notices from its lockfile, targets and features (for the new ports
  and wgpu 30's dependencies), ship them in native and browser packages, and
  carry the rules into the game's `AGENTS.md`.

### From a Git revision between 0.1.0 and 0.2.0

Apply the entries above that are new since the pin (compare the
[changelog before the release](https://github.com/stevepryde/sgl/blob/095e23613c160aa8e001061f01b8e22040d4bf6a/CHANGELOG.md)),
then:

- `SceneResources::mesh_buffers`/`mesh_buffer_count` are
  `geometry_live`/`geometry_buffers`; `BuildStep` loses `RayWrite` and
  `MeshBuffers` and gains `Pack`, `Place` and `Write`.
- Delete uses of the instance-visibility oracle
  (`Diagnostics::instance_visibility`, `InstanceVisibility`,
  `Renderer::take_instance_visibility`, `InstanceVisibilityReport`) and of
  `DirectionalShadow::pancake_size`.
- `SceneError::TooManyLightmapCharts` is `TooManyLightmapCharts { mesh }`;
  `DynamicGiReport` gains `frame` and `skipped`.
- `Settings::ray_traced_shadow_quality` defaults to `Preset` (Low on the Low
  preset): set `High` for the earlier look.
- Rectangle lights lying on their fixtures are no longer shadowed by them in
  ray-traced shadows and dynamic GI, so what they light is brighter.

## 0.1.0 — Initial public baseline

- **Scope:** `sgl-core`, `sgl-net`, `sgl-input`, `sgl-2d`, `sgl-3d`, and
  `sgl-post-fx`, all at `0.1.0`. This is the public repository's starting
  snapshot, also published on crates.io.
- **Migration from the private repository:** update Git dependency URLs from
  `stevepryde/stevegame` to `stevepryde/sgl` and select a revision from the new
  repository. Its history starts fresh, so old commit pins do not exist there.
  The import changed repository metadata and package versions, without
  changing game APIs or baked formats. Existing game code needs no API rewrite
  solely for this import. Build the game against the selected dependency
  revision before committing its updated lockfile.
