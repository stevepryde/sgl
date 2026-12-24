# SGL3D settings

All rendering settings (`settings::Settings`, [`src/settings.rs`](../src/settings.rs)) and per-frame look/content values (`FrameInput`, [`src/frame_input.rs`](../src/frame_input.rs)). `Settings` is a single `serde` struct (`Settings::default()` = `RenderPreset::High` with default field values).

- **Per-view vs scene-wide:** pass each view its own `Settings` (`View::new`, `View::resize`, `ViewFrame`). The primary view (`views[0]`) selects scene-wide settings: `ocean`, `hardware_ray_tracing`, `dynamic_gi`, `anisotropic_filtering`, and `diagnostics`.
- **Capabilities vs requests:** `SceneOptions { ray_data: RayData::Disabled }` permanently disables GI, WSR, HWRT, and RT shadows for that scene without mutating saved `Settings`. Always use scene-aware `*_in_effect` queries.

## Presets

`Settings::preset` (`RenderPreset`: `Low`, `Medium`, `High` default) resolves any field set to `Preset` without overwriting the saved value; explicit choices always win. `ambient_occlusion`, `screen_space_reflections` and `dynamic_gi` default to `Off` and offer `Preset` so a game can opt in once and scale with tier switches. Fields without `Preset` must be set explicitly by game presets.

## Settings

| Setting | Field | Values *(default first)* | `Preset` (Low / Med / High) | Notes |
| --- | --- | --- | --- | --- |
| Antialiasing | `antialiasing` | `Preset`, `Taa`, `Smaa`, `Off`, `Fsr3` | `Fsr3` / `Fsr3` / `Fsr3` | `Fsr3` = AMD FSR 3.1 (no frame gen; falls back to `Taa` if unsupported; see [Platforms](features.md#platforms)). TAA/FSR require `perspective` (ortho uses SMAA for TAA, none for FSR). |
| FSR quality | `fsr_quality` | `Preset`, `NativeAa`, `Quality`, `Balanced`, `Performance`, `UltraPerformance` | `Performance` / `Balanced` / `Quality` | Scale factors: 1×, 1/1.5×, 1/1.7×, 1/2×, 1/3× per axis. Set `FrameInput::frame_time_ms`. Rebuilds context at `View::resize`—change from menus only. |
| Sharpening | `sharpening`, `sharpness` | `Preset`, `Off`, `On`; `0.8` (`0..=1`) | On if FSR/upscaling / `On` / `On` | AMD RCAS after tone map (with noise attenuation). |
| SMAA quality | `smaa_quality` | `Medium`, `Low`, `High`, `Ultra` | — | SMAA 2.8 search steps (4 / 8 / 16+diag / 32). |
| Anisotropic filtering | `anisotropic_filtering` | `Preset`, `Off`, `X2`, `X4`, `X8`, `X16` | `X2` / `X4` / `X8` | Scene-wide; applies to linear mipmapped material samplers. |
| Scene resolution | `scene_resolution` | `Preset`, `Hd`, `FullHd`, `Full`, `ThreeQuarter`, `Half` | 1.0 / 1.5 / 1.75 px/logical px (capped at output) | `Hd` = 1280×720, `FullHd` = 1920×1080. UI stays at output size. |
| Spatial upscaling | `upscaling` | `Off`, `On` | — | Portable post-tone-map enlargement from scene to output size (independent of FSR3; bypassed at 1:1). |
| Tone mapping | `tone_mapping` | `KhronosPbrNeutral`, `AcesFilmic`, `Agx` | Independent of preset | `Agx` uses `ColorGrading::agx_look`. Always 8-bit dithered. |
| Bloom | `bloom` | `Preset`, `Off`, `On` | `Off` / `On` / `On` | Energy-conserving, firefly-damped. |
| Shadow quality | `shadow_quality` | `Preset`, `Low`, `High` | `Low` / `High` / `High` | High: 2048² cascades, 4096² local atlas, soft/Gaussian filter. Low: 1024² cascades, 2048² atlas, hard 2×2 tap. |
| Soft shadows | `soft_shadows` | `Preset`, `Off`, `On` | `Off` / `Off` / `On` | Contact-hardening penumbrae from `angular_diameter`/`radius` (active at `ShadowQuality::High`; probes/rays/fog/rect lights keep fixed filters). |
| Ambient occlusion | `ambient_occlusion` | `Off`, `Preset`, `Low`, `Medium`, `High`, `Ultra` | `Low` / `Medium` / `High` | XeGTAO (`Low` 2×2 bilateral 1×2; Med/High/Ultra checkerboard 2×2, 3×3, 9×3). Perspective only. |
| Screen-space reflections | `screen_space_reflections` | `Off`, `Preset`, `Half`, `Full` | `Off` / `Half` / `Full` | Tracing resolution; perspective only. |
| Reflection method | `reflection_method` | `Crystal`, `Velvet` | — | `Crystal`: sharp glossy (`< 0.2` roughness). `Velvet`: roughness-blurred, fades over `0.3..0.4`. |
| World-space reflections | `world_space_reflections` | `Off`, `Moving`, `All` | — | Requires SSR. `Moving` fills misses with moving geometry; `All` traces full scene (intended for HWRT; skips SSR and traces opaque surfaces directly with no 1 km cap when HWRT is active and no blended receivers are drawn). |
| Water caustics | `water_caustics` | `Off`, `Low`, `High` | — | Directional caustics on [`Scene::set_water_caustics`](../README.md#water-caustics) (Low: 4×96², High: 8×192²). |
| Planar reflections | `planar_reflections` | `Half`, `Off`, `Quarter`, `Full` | — | Resolution scale for visible `PlanarReflector` surfaces; zero cost when none are visible. |
| Hardware ray tracing | `hardware_ray_tracing` | `false`, `true` | — | Scene-wide opt-in; requires `graphics_device::ray_tracing_features`. Accelerates WSR, GI, RT shadows (plus skinned/morphed rays and Metal masked geometry). |
| Ray-traced shadows | `ray_traced_shadows` | `false`, `true` | — | Opt-in (requires HWRT). Half-res denoised rays for directional + up to 15 local lights on opaque surfaces; fog/blended/reflections keep maps. |
| Ray-traced shadow quality | `ray_traced_shadow_quality` | `Preset`, `Low`, `High` | `Low` / `Low` / `High` | Denoiser filter passes (Low: 2, High: 3); keeps history on change. |
| Contact shadows | `contact_shadows` | `Off`, `Short`, `Medium`, `Long` | — | Directional screen-space march (63 / 127 / 191 render px; perspective opaque only; superseded by RT shadows). |
| Occlusion culling | `occlusion_culling` | `false`, `true` | — | Two-phase GPU Hi-Z culling (`>= 4` storage textures/stage); pays off on occluded scenes. Check `View::occlusion_culling_in_effect`. |
| Atmosphere | `atmosphere` | `true`, `false` | — | Enables volumetric fog and mist when `FrameInput::atmosphere` is true (sky aerial perspective is independent). |
| Fog quality | `fog_quality` | `Preset`, `Low`, `High` | `Low` / `Low` / `High` | 64 depth slices × 64 (Low) or 128 (High) lateral froxels; perspective only. |
| Fog fields | `fog_fields` | `true`, `false` | — | Enables 3D textured `FogField` boxes while atmosphere runs. |
| Fog filter | `fog_filter` | `true`, `false` | — | Spatial blur across froxel slices before integration. |
| Dynamic GI | `dynamic_gi` | `Off`, `Preset`, `Low`, `Medium`, `High` | `Low` / `Medium` / `High` | Both tiers with ray data. Low uses 3 × 32³ cells. Medium (4 × 32³) and High (4 × 48³) add a same-frame second bounce. |
| Volume paths | `volume_paths` | `true`, `false` | — | Enables `scene_volume_path` depth-layer passes on `Extended` tier (`VOLUME_NONE` when off or `Basic`). |
| Heat shimmer | `heat_distortion` | `false`, `true` | — | Enables `Scene::update_heat_distortion` screen distortion. |
| Depth of field | `depth_of_field` | `Off`, `Low`, `Medium`, `High` | — | Half-res gather rings: 2 / 3 / 4 (24 / 48 / 80 samples); perspective only. |
| Motion blur | `motion_blur` | `Off`, `Reduced`, `Full` | — | Comfort setting: full or half `FrameInput::motion_blur` shutter; perspective only. |
| Open water | `ocean` | `Off`, `Low`, `Medium`, `High` | — | Scene-wide [ocean](../README.md#open-water) detail; `Off` returns flat samples and frees storage. |
| Frame rate *(loop helper)* | `settings::FrameRate` | `Display`, `Fps60`..`Fps240` | — | Not in `Settings`; SGL3D never paces frames (`FrameRate::limit` gives cap). |

## When changes apply

- **At `View::resize` (call every frame):** `preset`, `scene_resolution`, switching to/from `Fsr3`, and `fsr_quality`.
- **Next rendered frame:** all other settings (`smaa_quality` rebuilds SMAA pipelines; `anisotropic_filtering` rebuilds material samplers; first use of fog/occlusion builds pipelines).
- Query `View::antialiasing_in_effect(&settings)` and `View::fsr_error()` to report effective state without mutating saved settings.

## Frame and scene values

Per-frame authored look on `FrameInput` (`src/frame_input.rs`) and scene content (never internal algorithm knobs):

| Field / API | Purpose & defaults |
| --- | --- |
| `exposure` | Fixed stops, or auto-exposure histogram (speeds, limits, compensation curve, metering mask); shared by FSR, bloom, tone map |
| `local_exposure` | Highlight & shadow contrast (`0..=1`; default `1, 1` = off; typical game values `0.75, 1.0`) |
| `bloom` | Scattering intensity (limited angle, firefly-damped) |
| `depth_of_field` | Thin lens: `focus_distance` (10 m), `f_number` (1), `sensor_height` (0.01866 m, Super 35) |
| `motion_blur` | Shutter angle fraction (default `0.5`) |
| `hdr_effect`, `outline` | Optional per-view [`Scene::hdr_effect`](../README.md#hdr-effects) (reads `effect_normal`/`effect_mask` with `Scene::set_instance_effect_mask`) and [`Outline`](../README.md#outlines) (default width 2 px, max 32 px; `None` = zero cost) |
| `color_grading` | White balance, hue (radians), post-saturation, shadows/midtones/highlights (saturation, contrast, gamma `>= 1e-4`, gain, lift), `AgxLook::{None, Punchy, Golden}` |
| `ambient_occlusion_radius`, `shadow_softness` | AO reach in metres (default `0.5`, clamped `0.01..=10000`); penumbra multiplier (default `1.0`, `0` = hard) |
| `directional_lights`, `hemisphere_light`, `ambient_floor` | Up to 2 directional lights (`DirectionalShadow::default()` = 150 m, 4 cascades; `fog_energy`, `shadow_opacity` default `1.0`; first active light supplies `SurfaceContext`/`EffectContext` `sun_dir` and `sun_color`), hemisphere fill, and camera-only `AmbientFloor` (off by default) |
| `environment`, `diffuse_environment`, `reflection_environment`, `backdrop` | `FrameEnvironment::{None, Map, Sky(Sky)}` (Earth defaults: `ground_height 0`, `rayleigh/mie/ozone 1`, `ground_albedo 0.3`, `sun_disc 1`, `aerial_perspective 1` up to 32 km) + diffuse/specular yaw/scale and backdrop |
| `atmosphere`, `fog`, `mist` | Master switch (default `false`), froxel medium (`start`, `length`, density/height/falloff, albedo, anisotropy, ambient share, `sky_affect`), and `Mist` billboards |
| [`ScatterBatch`](../README.md#static-scatter) | `distance_fade` defaults to `None`. Set `Some(start..end)` in metres to shrink to zero around the model origin. `casts_shadows` defaults to `false` and opts into raster maps. `ScatterInstance::shader_data` defaults to four zeros. |
| Scene content controls | `ProbeRefreshPace::{Whole, FacesThenFilter, FacePerCall}`, `emits_into_gi` (default `true`), `SurfaceMaterial::shader` + shader params/instance data/vertex data/[GPU inputs](../README.md#gpu-inputs-for-shaders-and-hdr-effects) |
| `Settings::diagnostics` *(feature-gated)* | Non-serialized debug toggles & [ray/GI counters](features.md#diagnostics); never shown to players |
