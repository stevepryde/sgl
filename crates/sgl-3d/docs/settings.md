# SGL3D settings

The rendering settings a game chooses: which mode or implementation to use,
and how much. They are the fields of `settings::Settings`
([`src/settings.rs`](../src/settings.rs)), one serde value: store it in the
game's own settings record and pass it to `View::new`, `View::resize` and,
in the view's `ViewFrame`, `Renderer::render`. Each view takes its own: a
split screen's halves or an inset may choose differently. A scene has one
of a few things, which the frame's primary view (the first listed) chooses
for every view: `ocean`, `hardware_ray_tracing`, `dynamic_gi`,
`anisotropic_filtering` and the diagnostics layers; the `*_in_effect`
queries for them take the primary view's settings.
`Settings::default()` is High with every choice at its default. The
game decides which settings, if any, to show players, and owns the menu, the
save file and its presets. A setting says which one or how much, never how:
SGL3D chooses each feature's internals for the value.

Settings express requests, not retained-scene capabilities. A scene created
with `SceneOptions { ray_data: RayData::Disabled }` omits ray-only storage and
preparation for its whole lifetime; this is not a quality preset or a runtime
toggle. Dynamic GI, world-space reflections, hardware rays and traced shadows
are off for that scene, while shadow maps, screen-space reflections and volume
paths remain available. Scene-aware effective queries take `(&settings, &scene)`;
saved settings are unchanged. Existing scene constructors retain ray data.

TAA uses motion-adaptive partial history rectification to stabilize static
subpixel geometry, with motion and depth rejection retained, and rejects at
rest what changes without motion vectors: effects, blended surfaces, moving
normal layers and what a moving or deforming surface leaves. No game-side filter or
history tuning is needed.

## Presets

`Settings::preset` (`RenderPreset`: `Low`, `Medium`, or `High`, the default) is
SGL3D's three-tier quality preset.

A setting whose saved value is `Preset` follows the tier when it is used; its
saved value stays `Preset`. An explicit value is never changed by the tier.
`AmbientOcclusionQuality` and `ScreenSpaceReflections` default to `Off` and
also offer `Preset` so a game can opt in once and let tier switches scale them
automatically. Scene-wide choices (`dynamic_gi`, `anisotropic_filtering`)
resolve against the primary view's tier. Settings without a `Preset` value have
no tier default, so a game preset that changes them should set them explicitly.

## Settings

| Setting | Field | Values (default first) | `Preset` gives | Notes |
| --- | --- | --- | --- | --- |
| Antialiasing | `Settings::antialiasing` | `Preset`, `Taa`, `Smaa`, `Off`, `Fsr3` | Low / Medium / High: FSR3 (falls back to TAA where unsupported) | `Fsr3` is AMD FSR3.1 temporal upscaling (no frame generation); request `graphics_device::fsr_features(&adapter)` to run it. TAA runs where the device cannot run FSR3: one without `float32-filterable` or six storage textures a shader stage ([Platforms](features.md#platforms)). TAA and FSR need a `perspective` camera: without one SMAA stands in for TAA, but an FSR frame is presented without SMAA. |
| FSR quality | `Settings::fsr_quality` | `Preset`, `NativeAa`, `Quality`, `Balanced`, `Performance`, `UltraPerformance` | Low: Performance. Medium: Balanced. High: Quality | Native AA renders every scene pixel; Quality, Balanced, Performance and Ultra Performance render 1/1.5, 1/1.7, 1/2 and 1/3 of it per axis. Set `FrameInput::frame_time_ms` every frame. A change of quality makes FSR3's context and programs again at the next `View::resize`: change it from a menu, not from frame to frame. |
| Sharpening | `Settings::sharpening`, `Settings::sharpness` | `Preset`, `Off`, `On`; 0.8, any of 0..=1 | Medium / High: On. Low: On only where FSR is the antialiasing in effect or spatial upscaling is On | AMD's RCAS sharpening of the displayed image, once, after tone mapping, whichever antialiasing ran (TAA, SMAA, Off, FSR3, spatial upscaling). `sharpness` is AMD's: 0 sharpens least, 1 most; values outside are clamped, NaN to 0. AMD's FSR3 noise attenuation: a lone bright pixel is sharpened half as hard as an edge. One full-screen pass at the output size, plus an output-size 10-bit target where neither SMAA nor spatial upscaling gives it its input. |
| SMAA quality | `Settings::smaa_quality` | `Medium`, `Low`, `High`, `Ultra` | | SMAA 2.8's presets: Low and Medium search up to 4 and 8 steps of two pixels each way along an edge; High up to 16 and also smooths diagonal lines and keeps sharp corners; Ultra up to 32 and finds fainter edges. Higher costs more. |
| Anisotropic filtering | `Settings::anisotropic_filtering` | `Preset`, `Off`, `X2`, `X4`, `X8`, `X16` | Low: X2. Medium: X4. High: X8 | The most samples material textures take where a surface is seen at a grazing angle: sharper floors and walls at a distance, at more texture bandwidth. Off filters trilinearly. Applies to maps whose sampler is linear and mipmapped linearly; an authored nearest or non-mipmapped filter keeps its own. |
| Scene resolution | `Settings::scene_resolution` | `Preset`, `Hd`, `FullHd`, `Full`, `ThreeQuarter`, `Half` | Low: 1.0, Medium: 1.5, High: 1.75 scene pixels per logical pixel, never above the output | `Hd` and `FullHd` fit within 1280×720 and 1920×1080. Pass the window's scale factor to `View::new` and `resize`. The game's UI keeps the output size. |
| Spatial upscaling | `Settings::upscaling` | `Off`, `On` | | Opt-in enlargement from scene to output size after tone mapping and SMAA. On uses SGL3D's portable spatial reconstruction (sharpened as Sharpening chooses); Off keeps linear presentation. Set the input size with `SceneResolution`. Equal-size frames bypass it; native FSR remains independent. |
| Tone mapping | `Settings::tone_mapping` | `KhronosPbrNeutral` (default), `AcesFilmic`, `Agx` | Independent of quality preset | Standard display transforms; neutral grading by default. AgX alone uses `ColorGrading::agx_look`. |
| Bloom | `Settings::bloom` | `Preset`, `Off`, `On` | Low: Off. Medium / High: On | |
| Shadow quality | `Settings::shadow_quality` | `Preset`, `Low`, `High` | Low: Low. Medium / High: High | The shadow maps' sizes and the camera's shadow filter, as Godot's desktop and mobile defaults. High: 2048-texel cascades, a 4096-texel local-light atlas, and soft filtering (or Castaño's Gaussian when `soft_shadows` is off). Low: 1024-texel cascades, a 2048-texel atlas, and one hard 2×2 tap. A change reallocates the maps on the next frame, which draws every shadow again; a view creates its local-light atlas only once it places a shadow. |
| Soft shadows | `Settings::soft_shadows` | `Preset`, `Off`, `On` | Low / Medium: Off. High: On | Contact-hardening shadows from the maps: sharp where a caster meets its receiver, widening with the distance between them by `DirectionalLight::angular_diameter` and a point or spot light's `radius`, as ray-traced shadows do. In effect at `ShadowQuality::High`; at `ShadowQuality::Low` or with `soft_shadows` off, fixed filters stay. Probe captures, ray hits, the fog and rectangle lights keep their filters, and so does a point or spot light whose widest penumbra lies within the fixed filter's radius. The filter follows each receiver's plane, no steeper than 10 m toward the light per metre across, so a surface tilted to a large light does not shadow itself and one nearly edge on to it keeps an occluder's shadow; a surface the light grazes within about 6° of edge on shades some of itself again (D-93). The plane comes from the pixel's interpolated normal, so a receiver that curves, ends or meets another surface within the penumbra is followed only as far as it is flat. Limit, shared with Godot and Bevy: a caster nearer a point or spot light than half way to its receiver has its penumbra's lit side cut off about the light's radius from the hard edge. |
| Ambient occlusion | `Settings::ambient_occlusion` | `Off`, `Preset`, `Low`, `Medium`, `High`, `Ultra` | Low: Low. Medium: Medium. High: High | `Low` evaluates one visible receiver per 2×2 block at ≥16×16 with bilateral reconstruction (1×2 slices×steps); `Medium`, `High`, and `Ultra` use horizontal-pair checkerboard evaluation (2×2, 3×3, and 9×3). Needs a `perspective` camera. |
| Screen-space reflections | `Settings::screen_space_reflections` | `Off`, `Preset`, `Half`, `Full` | Low: Off. Medium: Half. High: Full | The resolution rays are traced at. Needs a `perspective` camera. |
| Reflection method | `Settings::reflection_method` | `Crystal`, `Velvet` | | Crystal is sharp and reflects only glossy surfaces (perceptual roughness below 0.2). Velvet blurs with roughness and fades into probe and sky reflections over 0.3–0.4. |
| World-space reflections | `Settings::world_space_reflections` | `Off`, `Moving`, `All` | | What rays fill screen-space reflections' misses with, up to 1000 m from the reflecting surface, at half resolution, through a software BVH, or the scene's acceleration structures with hardware ray tracing. `Moving` shows moving objects, which baked probes cannot hold; a static surface in front of one leaves the probe or sky reflection. `All` shows everything: static surfaces too, as they stand rather than as their probes recorded them, as Wicked Engine's ray-traced reflections do. `All` is meant for hardware ray tracing, since on the software BVH every ray walks the static geometry too. Rays are traced only at pixels that need them (smooth enough, not resolved on screen), and denoised only on tiles near them, so a view without such surfaces pays only the classification pass. No preset turns either on. Needs screen-space reflections. |
| Water caustics | `Settings::water_caustics` | `Off`, `Low`, `High` | | Focus a directional light on a submerged material with [`Scene::set_water_caustics`](../README.md#water-caustics). All presets start off. High resolves finer patterns and more receiver depths. |
| Planar reflections | `Settings::planar_reflections` | `Half`, `Off`, `Quarter`, `Full` | | The resolution of planar reflectors' pictures (`Scene::add_planar_reflector`): texels per render pixel of the view that shows one, a side. No preset changes it, and it costs nothing until a view shows a reflector; each one then renders the scene again over its bounds on screen and a guard band about them. `Off` keeps ordinary reflections and transmission. It disables all planar pictures and their filtering for this view. |
| Hardware ray tracing | `Settings::hardware_ray_tracing` | `false`, `true` | | Opt-in: no preset turns it on. On a device requested with its feature (`graphics_device::ray_tracing_features`), frames that trace rays build acceleration structures over the scene, which cost memory and build time, and world-space reflections', the dynamic GI volume's and ray-traced shadows' rays trace them. On Metal masked models join them, their cut-out texels judged in the hardware's candidate loop; on Vulkan and DX12 they stay on the software BVHs. Those rays then see skinned and morphed instances too. Off frees the structures and traces the software BVHs alone. No feature needs it: without it the software BVHs trace those rays, and the shadow maps stand in for ray-traced shadows. `Renderer::ray_tracing_in_effect` and `ray_tracing_error` say whether it runs, `ray_tracing_stats` what it held. |
| Ray-traced shadows | `Settings::ray_traced_shadows` | `false`, `true` | | Opt-in: no preset turns it on. While hardware ray tracing is in effect, the camera's opaque surfaces take the shadows of the directional light with cascades and of up to fifteen casting local lights, independent of atlas placement, from rays at half resolution, each 2×2 block's pixels in turn over four frames, instead of from the maps: shadows soft by the light's size (a point or spot light's `radius`, the directional light's `angular_diameter`), each denoised by AMD's FidelityFX shadow denoiser, that reach beyond the directional shadow's distance. The fog, blended surfaces, reflections and other lights keep the maps; a frame with none of them, no material that passes diffuse light through and at most fifteen eligible local lights skips camera atlas placement and drawing. Live probes use their own atlas. While it runs (a light holds a slot), the opaque stage takes its two-pass form. Each group of four lights keeps 80 bytes per half-resolution pixel of history while it holds a light and for 120 frames after its last one leaves, and the stage releases its targets 120 frames after it last ran. `Renderer::ray_traced_shadows_in_effect` says whether the setting is in effect; the stage then runs on the frames where a light holds a slot. Without hardware ray tracing the maps shadow everything. |
| Ray-traced shadow quality | `Settings::ray_traced_shadow_quality` | `Preset`, `Low`, `High` | Low / Medium: Low. High: High | How much the ray-traced shadows are denoised while they run; without them it has no effect. High runs three filter steps per light group, Low runs two (noisier soft-shadow edges in motion). A change keeps the shadows' history. |
| Contact shadows | `Settings::contact_shadows` | `Off`, `Short`, `Medium`, `Long` | | Opt-in: no preset turns it on. Screen-space contact shadows for the directional light with cascades: one compute pass between the opaque depth prepass and lit pass marches the camera's depth 63, 127 or 191 render pixels toward the light, so casters the cascades are too coarse for (chair legs, kerbs, stands) shadow what they stand on; the camera's opaque surfaces take the lesser of that and the cascades' shadow, at the light's `shadow_opacity`. It sees only what the camera sees: a caster off screen or hidden casts none. A caster's outline against a surface well behind it casts none (Bend's `IgnoreEdgePixels`), so a floor seen near edge-on and the frame's border do not shadow themselves, and a caster only a few pixels wide casts a thinner shadow away from where it stands. The reach is in render pixels, so it covers less of the scene at a higher scene resolution. Needs a `perspective` camera and a shadowed directional light; gives way to ray-traced shadows, whose rays resolve contact already. Blended surfaces, the fog and reflections keep the cascades alone. |
| Occlusion culling | `Settings::occlusion_culling` | `false`, `true` | | Opt-in: no preset turns it on. The camera skips its opaque and masked geometry hidden behind what it draws, tested twice a frame, so nothing visible is lost or shows a frame late. It costs a late depth pass, two depth pyramids and the culls on continuous frames, so it pays only where a frame submits significant hidden geometry; measure the game's own routes. Needs four storage textures a shader stage (WebGPU's core floor), else the camera culls by frustum alone. `View::occlusion_culling_in_effect` says whether it runs. |
| Atmosphere | `Settings::atmosphere` | `true`, `false` | | The volumetric fog and mist, while the game turns `FrameInput::atmosphere` on (off by default, as Godot's fog). A procedural sky's aerial perspective (`Sky::aerial_perspective`) is not part of it and applies either way. |
| Fog quality | `Settings::fog_quality` | `Preset`, `Low`, `High` | Low / Medium: Low. High: High | The volumetric fog's froxels: 64 slices, and square froxels, Low 64 (Godot's default) or High 128 across the geometric mean of the frame's sides. Higher resolves sharper shafts and shadow edges in the fog at more cost. Needs a `perspective` camera. |
| Fog fields | `Settings::fog_fields` | `true`, `false` | | Allow textured fog boxes while atmosphere runs. With no `Scene::update_fog_fields` content there is no field work. Ordinary fog is independent. |
| Fog filter | `Settings::fog_filter` | `true`, `false` | | Blurs each slice of the fog's froxels across the frame before integration (Godot's `use_filter`, on by default): smoother fog with softer shafts and shadow edges in it, for two passes over the froxels. |
| Dynamic GI | `Settings::dynamic_gi` | `Preset`, `Off`, `Low`, `High`, `Ultra` | Low / Medium: Low. High: High | The most rays each probe of the scene's dynamic GI volumes traces on a turn, 512 at Ultra, 256 at High or 128 at Low, and the frame's budget of rays, 65,536, 32,768 or 16,384, which the volumes share. Probes take turns, near the camera every frame and farther out less often, with fewer rays far away; turns past the budget are spaced out, so a large or busy volume costs at most its budget. A probe whose light has settled traces few at either; one whose light changes settles faster and with less noise at High, and again at Ultra. Off traces none, and surfaces take their indirect diffuse light as without a volume. Without a volume nothing runs. No preset selects `Ultra`. Available on both binding tiers. Off with `RayData::Disabled` (`Renderer::dynamic_gi_in_effect`). |
| Volume paths | `Settings::volume_paths` | `true`, `false` | | Measures how far each view ray travels inside a blended volume whose shader reads `scene_volume_path`, for its absorption. Costs frames that draw such a material three depth passes over its meshes (timing group `volume layers`), and three render-size depth targets held from the first such frame until it is turned off. Off, or on a device of the `Basic` binding tier, the shader gets `VOLUME_NONE` and takes its own fallback thickness. `Renderer::volume_paths_in_effect` says whether it runs. |
| Heat shimmer | `Settings::heat_distortion` | `false`, `true` | | Needs geometry from `Scene::update_heat_distortion`. |
| Depth of field | `Settings::depth_of_field` | `Off`, `Low`, `Medium`, `High` | | Opt-in: no preset turns it on. Focuses the frame through `FrameInput::depth_of_field`'s lens. The levels are the rings of samples each blurred pixel gathers at half the scene size: 2, 3 or 4 (24, 48 or 80 samples); a pixel whose blur is smaller gathers fewer. Off runs no pass and holds no target. Needs a `perspective` camera. |
| Motion blur | `Settings::motion_blur` | `Off`, `Reduced`, `Full` | | A comfort choice: Full blurs over `FrameInput::motion_blur`'s shutter, Reduced over half of it. Needs a `perspective` camera. |
| [Open water](../README.md#open-water) | `ocean` | `Off`, `Low`, `Medium`, `High` | `Off` | Primary view selects the detail of all ocean fields. Local wakes are independent. |
| Frame rate | the game's loop, from `settings::FrameRate` | `Display`, `Fps60` to `Fps240` | | Not part of `Settings`: SGL3D does not pace frames. `FrameRate::limit` gives the cap. |

## When changes apply

The preset, scene resolution, antialiasing changes to or from FSR3 and FSR
quality size the targets, so they apply at the next `View::resize`, which
the game calls every frame. The rest apply on the next rendered frame; that
frame rebuilds SMAA's pipelines after an SMAA quality change, and every
material sampler after an anisotropic filtering change. The first frame
that uses volumetric fog or occlusion culling builds that effect's pipelines.
The view reuses them when the effect is enabled again.
`View::antialiasing_in_effect(&settings)` reports what actually runs and
`fsr_error()` why FSR did not; show the effective choice without rewriting
the saved value.

## Frame and scene values

These are the game's authored look or per-frame state, fields of `FrameInput`
([`src/frame_input.rs`](../src/frame_input.rs)), and its content on the scene
types. Under S3D-6 a game says which one or how much (a setting above, a
diagnostics switch below, or a value here), each with a default; how a feature
is done (its algorithm and internal parameters) is SGL3D's.

- `exposure`: fixed stops, or automatic exposure with its brightening and
  darkening speeds, limits, compensation curve and metering mask. SGL3D
  keeps Bevy's histogram range, outlier filter and exponential blend.
- `local_exposure`: highlight and shadow contrasts, 0..=1, 1 and 1 (off) by
  default: how much of their contrast about middle grey large bright and
  dark regions keep before the tone map, local detail kept. Patry's typical
  in-game values are 0.75 and 1. SGL3D owns the grid, blurs, blend and
  pivot. At 1 and 1 nothing runs; a cheaper tier authors 1 and 1.
- `bloom`: intensity; the halo uses a limited scattering angle to keep distant dark regions clear.
- `depth_of_field`: the lens, while `Settings::depth_of_field` is on: the
  focus distance in metres along the view (10 by default), the f-number (1)
  and the sensor height in metres (0.01866, Super 35); the focal length
  follows from the sensor and the camera's vertical field of view. A lens
  with a non-finite or non-positive value, or focused no farther than its
  focal length, focuses nothing.
- `motion_blur`: the shutter angle, the share of each frame's motion that
  blurs (0.5 by default).
- `hdr_effect`: the game's effect on this view's resolved HDR frame and its
  parameters (`Scene::hdr_effect`), `None` by default: content the game
  writes, not a setting; SGL3D owns its pass and place. With an effect it
  costs one fragment pass at the scene size and one target; `None` runs no
  pass and holds no target.
- `outline`: an outline of one of the scene's selections
  (`Scene::add_selection`) with its width in output pixels (2 by default,
  at most 32) and its colours in sight and hidden (white, and white at
  40%), `None` by default: the game's choice of what to highlight, not a
  setting; SGL3D owns how the line is drawn. With one it costs a depth-only
  pass over the selected instances and two scissored full-screen passes at
  the output size; `None` runs no pass and holds nothing.
- `color_grading`: white balance, hue, post-saturation, the midtone range,
  each section's saturation, contrast, gamma (at least 1e-4), gain and
  lift, and the AgX
  look (`AgxLook::None` by default, `Punchy` or `Golden`), applied only
  when `Settings::tone_mapping` is `Agx`. Hue is in radians,
  wrapping either direction every 2π (0 by default).
- `ambient_occlusion_radius`: occlusion reach in metres (0.5 by default),
  clamped to 0.01–10000; `Settings::ambient_occlusion` turns AO off.
- `shadow_softness`: scales shadow penumbrae, from the maps and from rays,
  by the directional light's disc and a point or spot light's `radius`,
  leaving their specular light as it is: 1 by default, 0 hard edges, above
  1 wider. Negative values clamp to 0, non-finite ones fall back to 1.
- `directional_lights`, `hemisphere_light`, `ambient_floor`: the lights that are
  not scene content. `ambient_floor` (`AmbientFloor::DEFAULT`, off with
  `intensity: 0.`) adds a viewer-distance-attenuated sky/ground fill weighted by
  `saturate(1 - sky_visibility)` for sky-occluded interiors (`near_distance` to
  `far_distance` down to `far_scale` in `0..=1`), evaluated in camera views only
  (excluded from DDGI probe hits and specular probe captures). A directional light's `shadow` is its cascades' reach: distance
  (kept 1 mm beyond the near plane to 8192 m) and cascade count
  (`DirectionalShadow::default()` is Bevy's 150 m and 4); SGL3D places the
  splits (Godot's) and the pancake. `None` casts none. Its
  `fog_energy`, as a scene light's
  (`Light::fog_energy`), scales its light in the volumetric fog: 1 by
  default, at most 0.001 leaves it out. Its `shadow_opacity`, as a scene
  light's (`Light::shadow_opacity`), is how dark its shadow is on surfaces
  and in the fog: 1 by default, at most 0.001 draws none.
- `environment` (`FrameEnvironment`): `None` by default (black); `Map`, one
  of the scene's environment maps; or `Sky(Sky)`, a procedural sky lit by
  `directional_lights`, which are then their light above the air. `Sky` is
  Earth by default: the ground at Y 0 (`ground_height`), the air's
  `rayleigh`, `mie` and `ozone` densities at 1 (scales of Earth's; 0
  removes one), `ground_albedo` 0.3, `sun_disc` 1 (0 draws no discs) and
  `aerial_perspective` 1: the air's haze over distance, how much air each
  metre of view distance counts as (0 none, above 1 hazier, so a small world
  reads as a large one). It applies whether or not `atmosphere` is on, with
  the fog over it when the fog runs, and reaches 32 km.
  `backdrop`'s brightness scales the sky; no yaw turns it.
- `atmosphere`: the volumetric fog and mist, off by default as Godot's
  (`volumetric_fog_enabled` and `fog_enabled`); `true` turns them on where
  the setting allows them; `fog` (the medium: density, height and falloff,
  albedo, anisotropy, the share of ambient light it scatters (none by
  default, as Godot's), the volume's length, how far from the camera the
  medium begins (`start`, 0 by default: nearer is clear, fog volumes
  excepted), and how much of it the sky takes (all by default, as
  Godot's)) and `mist` (its colours, opacity,
  billboard size and drift) shape them;
  SGL3D spaces the volume's slices and weights its history, preserving fog
  history across `Fog::length` changes. Fog volumes are
  scene content (`Scene::update_fog_volumes`, `Scene::update_fog_fields`).
- `diffuse_environment`, `reflection_environment`, `backdrop`: turn and scale
  the environment's diffuse and specular light (where no specular probe reflects),
  and show its panorama or a solid colour behind the scene. Both scale a
  procedural sky's light as a map's; no yaw turns a sky.
- A live specular probe's refresh (`Renderer::refresh_specular_probe`): when
  and how often the game calls it, for which probe, and its
  `ProbeRefreshPace`, how much of a refresh one call does: `Whole`,
  `FacesThenFilter` or `FacePerCall` (the default, one face a call and the
  filter in a seventh). A probe's `face_size` and `hidden_groups` (the
  material groups its faces leave out, none by default) are content
  (`LiveSpecularProbe`). Nothing refreshes unasked, and SGL3D owns the
  capture's resolution, culling, filter and shadows.
- A material's `emits_into_gi` (`asset::Material`, `SurfaceMaterial`;
  `true` by default): `false` keeps the light it gives off itself (its
  emission, an unlit material's whole colour) out of global illumination,
  for a fixture a scene light stands for. Content, not a setting.
- A material's shader and what its functions read: `SurfaceMaterial::shader`
  (`MaterialShader`: the shader and its `displacement_bound`, none by
  default, set through `Scene::set_material`), its parameter block (`Scene::set_shader_parameters`, zeros by
  default), an instance's shader data (`Scene::set_instance_shader_data`,
  zero by default) and a mesh's per-vertex data
  (`PreparedModel::with_shader_data`), plus optional [GPU inputs](../README.md#gpu-inputs-for-shaders-and-hdr-effects) shared by shader. Content, not settings: a shader
  changes what a surface is, never how SGL3D renders it.

With the `diagnostics` feature, `Settings::diagnostics` holds investigation
switches (layers off, the frame probe, the tone-target and deferred dynamic
GI light captures, [ray observations](features.md#diagnostics)). It is not serialized and is never shown to players.
