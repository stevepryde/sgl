# sgl-3d (SGL3D)

Caller-driven Rust/wgpu 3D PBR renderer for native (Metal, Vulkan, DX12) and browser (`wasm32` + WebGPU) games. Games supply geometry, materials, shaders, lights, environments, camera data, settings, and final presentation poses; SGL3D retains GPU resources and encodes passes into the game's command encoder (plus offline multi-sample HDR `CaptureSession`). It owns no window, event loop, input, simulation, networking, editor, or ECS.

## Documentation map

| Need | Read |
| --- | --- |
| Frame loop, compile-ahead, multi-view, water/mirrors, offline capture, steering | [SGL3D agent guide](docs/README.md), [3D conventions](../../docs/3d-development.md) |
| Rig a biped for gameplay, train transitions and diagnose footwork | [Character recipe](docs/character-recipe.md), [motion API](docs/motion.md) |
| Full feature catalog, platform limits, animated GPU particles and velocity-facing sprites | [SGL3D features](docs/features.md) |
| Every `Settings` and `FrameInput` field, defaults, presets | [SGL3D settings](docs/settings.md) |
| Exact Rust signatures | [`src/lib.rs`](src/lib.rs), `cargo doc -p sgl-3d --no-deps` |
| Governing specs & architecture (for SGL3D contributors) | [specs/sgl3d.md](../../specs/sgl3d.md), [specs/sgl3d-architecture.md](../../specs/sgl3d-architecture.md), [specs/sgl3d-history.md](../../specs/sgl3d-history.md) |

## Dependencies and data conventions

Pin `sgl-3d` to the same version/Git revision as all other SGL crates and match the `wgpu` range in root [`Cargo.toml`](../../Cargo.toml). Use `sgl_3d::glam` (shared with `sgl-core`, `sgl-2d`, and `sgl-physics`).

| Input | Convention |
| --- | --- |
| World space | Metres, `+Y` up; shift large worlds near `(0, 0, 0)` with `Scene::move_origin` |
| Camera & depth | Right-handed, local `-Z` forward; reversed-Z depth (`1` near, `0` far; `sgl_3d::perspective` builds infinite-far reversed-Z) |
| Matrices & poses | Column-major (`projection * view`); finite nonuniform/mirrored instance scales supported; pass final interpolated presentation poses |
| Cuts & timing | Set `FrameInput::camera_cut = true` on cuts; pass `FrameInput::frame_time_ms` (required for FSR3 / browser) |
| Colour & normals | Linear HDR lighting until presentation; base/emissive/sheen/diffuse-transmission/specular-colour maps sample as sRGB; normal maps are OpenGL **green-up** (`+Y` toward decreasing `V`) |
| Light units | Direction points where the light shines; point/spot/rect intensity in candela (`cd`), directional illuminance in lux (`lx`) |
| SDR display output | Configure 8-bit surfaces as non-sRGB (`Bgra8Unorm`/`Rgba8Unorm`) via `View::new_surface` so SGL3D encodes exact sRGB + dither (`View::output_encodes_srgb()` tells HUDs) |

## Retained scene and frame lifecycle

Dynamic GI defaults to `Off`. Procedural diffuse sky updates immediately at every tier, including `Off`. Set `Settings::dynamic_gi` to `Preset` or an explicit [quality](docs/settings.md) for automatic camera-following voxel GI. `Mobility::Moving` only receives dynamic GI. Use `Mobility::MovingStructure` for doors and moving emitters that change indirect light.

Hold a `Scene` (retained content), `Renderer` (shared pipelines, dynamic GI, frame boundary), one `View` per camera output, and `settings::Settings`:

1. **Device:** request `graphics_device::device_descriptor(&adapter, wgpu::ExperimentalFeatures::disabled())` (adds limits, FSR, texture compression; add `TIMESTAMP_QUERY` for `GpuTiming`, or `ExperimentalFeatures::enabled()` for opt-in HWRT). On `wasm32`, build the `wgpu::Instance` via `sgl_webgpu::instance`.
2. **Content:** populate `Scene::new(&device, &queue)` (or `Scene::with_options(&device, &queue, SceneOptions { ray_data: RayData::Disabled })` if no GI/WSR/HWRT is needed) via `asset::load*`, `PreparedModel::new`, `add_*`/`set_*`/`remove_*`. Optional: install `LightGrid` (`Scene::set_light_grid` / `write_light_cells`).
3. **Compile ahead:** call `Renderer::compile(&device, &queue, &mut scene, &mut views)` during loading screens and run `CompileJob`s on worker threads (native) or per frame (browser async) until `compilation.ready()` ([Compiling ahead](docs/README.md#compiling-ahead)). Note: FSR3 creates its own pipelines on the calling thread in `View::new`/`resize` and its first dispatch.
4. **Render & commit:** update moving/deforming instances (`set_instance`, `set_instance_deformation`) → `View::resize` per view → one `Renderer::render` with all `ViewFrame`s (primary view first; in-world render textures and planar reflectors auto-order) → optional `sgl-2d` HUD → `queue.submit` → `Renderer::finish_frame(&mut scene)`.

See [SGL3D agent guide](docs/README.md#a-frame) for full lifecycle details, multi-view, retry/abandon semantics, micro-detail/wetness, mirrors, underwater rendering, and `CaptureSession`.

## Static scatter

Use one batch for many rigid copies of a model, such as grass or gravel. Prepare
placements on any thread. Install and remove them together between frames.

```rust,ignore
let mut grass = ScatterInstance::new(pose);
grass.shader_data = [phase, stiffness, 0., 0.];
let mut batch = ScatterBatch::new(model, &[grass, ScatterInstance::new(other_pose)])?;
batch.distance_fade = Some(40.0..60.0);
batch.casts_shadows = true;
let patch = scene.add_scatter(device, queue, batch)?;
// When the patch leaves the world
scene.remove_scatter(patch)?;
```

Each pose is an invertible affine transform in the current render frame.
`move_origin` shifts existing batches. Both shader contexts receive the placement's
`instance` vector. `MaterialVertex::shader_data` remains per vertex. Fade shrinks
the displaced model about its origin with distance from each camera. Raster
shadow maps use that camera's fade. Both fade and casting default to off.

Use opaque or masked meshes without transmission, material outlines, planar
reflectors or emission render textures. Compatible material and LOD edits apply
to every placement. Remove batches before replacing or removing the model.
Use ordinary instances for individual edits, selection, effect masks, deformation,
ray intersections, GI contributions or probe captures.

Run `cargo run --release -p sgl-3d-examples --example bench -- --case scatter`
to compare the same placements with ordinary static instances.

## Lit toon materials

Set `asset::Material::toon` or `SurfaceMaterial::toon` to
`Some(ToonShading::default())` for two diffuse bands. Use `None` for PBR
(the default, including glTF imports). Unlit materials reject toon shading.

- `shadow_tint` defaults to linear RGB `[0.7; 3]` and colours the dark band and indirect fill in sun shadow.
- `softness` defaults to a hard edge (`0.`).
- `diffuse_ao_strength` defaults to `1.`. Reducing it affects screen AO alone and moves opaque indirect lighting into the draw.
- `rim_color` defaults to black. The first active directional light supplies the rim.

Each component must be finite in `0..=1` and renders at eight-bit normalized
precision. Reflections and specular captures see the bands. Dynamic GI
bounces physical diffuse light. Specular, transmission and emission keep
their ordinary controls. See the [outline example](../../examples/sgl-3d/examples/outline.rs).

## Programmable surfaces

Attach custom WGSL vertex and surface functions via `Scene::add_shader(ShaderSource)` and `SurfaceMaterial::shader` (`MaterialShader { shader, displacement_bound }`). Composed into all raster, shadow, receiver, and capture passes over [`src/shading/shader_contract.wgsl`](src/shading/shader_contract.wgsl) (compile-time loop budget: `shader::SHADER_LOOP_BUDGET` = 256):

- Define `struct ShaderParams` (up to `shader::SHADER_PARAMS_MAX_BYTES`), `fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex`, and `fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface`.
- Read `ctx.position_dx`, `ctx.position_dy`, and `ctx.world_pixel_size` (safe inside branches) for displaced world footprints; add unresolved normal variance with `sgl_filter_roughness(s.roughness, variance)`.
- Read `ctx.sun_dir` (unit world vector toward the light) and `ctx.sun_color` (linear RGB normal-incidence illuminance, after atmospheric transmission under `FrameEnvironment::Sky`) for the view's first active directional light (both zero when none reaches the view).
- Update shader params via `Scene::set_shader_parameters`, per-instance `vec4f` via `Scene::set_instance_shader_data`, and per-vertex `vec4f` via `PreparedModel::with_shader_data`.
- On `BindingTier::Extended`, blended surface shaders may call `scene_depth_behind(ctx)` and (with `Settings::volume_paths`) `scene_volume_path(ctx)` for finite-volume Beer-Lambert absorption.
- Examples: [`water.rs`](../../examples/sgl-3d/examples/water.rs), [`shaders.rs`](../../examples/sgl-3d/examples/shaders.rs), [`volumes.rs`](../../examples/sgl-3d/examples/volumes.rs).

## Ribbons, trails and lines

Submit complete triangle lists with `scene.update_effects(device, queue, &[GlowBatch::new(&vertices)])?` using `sgl_3d::effects`. Each call replaces all batches. Use `&[]` to clear. Supply straight linear RGBA and UVs on each `Glow`. Keep kind, taper profile and nonnegative soft distance in metres constant within each triangle. Invalid submissions preserve the previous draw.

`GlowBlend::Additive` adds light in submission order. Choose `Blended` for alpha over with coverage clamped to 0–1 before soft fade. Each view sorts whole blended batches with meshes and sprites by bounds centre. Split long or intersecting strips yourself when triangle order matters.

Register `ShaderSource` with `Scene::add_glow_shader`. Set `GlowBatch::shader` to `Some(GlowShader { shader, parameters })` with the byte layout from `glow_shader_parameters_layout`. The [scrolling example](../../examples/sgl-3d/examples/browser_smoke.rs) uses [glow_fragment](../../examples/sgl-3d/examples/support/glow.wgsl) after the profile and before soft fade and fog. `GlowContext` supplies UV, pixel, view depth, time and phase. Return straight RGBA. Use zero alpha for holes. Replace registered inputs with `set_glow_shader_resources` and clear referencing batches before `remove_glow_shader`.

## GPU inputs for shaders and HDR effects

Register external GPU buffers/textures once via `Scene::add_shader_resource` (keep live and unmapped until removed) and bind in slot order via `source.with_resources([...])` on `add_shader` or `add_hdr_effect`.

| `ShaderResource` | Required usage & format | WGSL address |
| --- | --- | --- |
| `Texture2d` | `TEXTURE_BINDING`, single-sampled float, 1 layer | `vec2u(x, y)` |
| `Texture2dArray` | Same, `>= 1` layers | `vec3u(x, y, layer)` |
| `Texture3d` | Same, 3D volume | `vec3u(x, y, z)` |
| `Buffer` | `STORAGE`, `>= 1` whole `vec4f` elements | `u32` index |

- **WGSL access:** `shader_vertex_N(ctx, addr)` in `material_vertex`; `shader_input_N(addr)` in `material_surface` / `hdr_effect` (zero-based slot `N`, clamped, unfiltered mip 0, returns `vec4f`). WebGPU floor allows 1 fragment texture + 2 fragment buffers and 2 vertex buffers (vertex slots reserve current + previous bindings). On `Basic`, micro-detail shares the single fragment texture slot (`ShaderError::Limit` if combined).
- **Writes & motion:** finish writes before render and call `Scene::shader_resource_written` after in-place overwrites. To preserve displacement motion vectors, alternate handles with `Scene::set_shader_resources` (keep prior handle intact until `finish_frame`); cover excursion with `displacement_bound`. Overwriting a needed previous vertex input—or swapping displacement when the surface reads `ctx.position` / `ctx.view_depth`—rejects local history. HDR effects read current inputs only (`Scene::set_hdr_effect_resources`). Keep view outputs, composite and temporal composition textures disjoint from inputs. Detach before calling `remove_shader_resource`.

### Ray emission

Share dynamic glow with world-space reflections and dynamic GI (both tiers):

- **Procedural bake:** `Scene::add_ray_emission_shader(wgsl, [w, h])` (`struct RayEmissionParams`, `fn ray_emission(uv: vec2f, ctx: RayEmissionContext, p: RayEmissionParams) -> vec3f`), update with `set_ray_emission_parameters` (layout via `ray_emission_parameters_layout`), attach via `set_procedural_ray_emission(queue, material, Some(id))`. Re-bakes only when time/params change while rays need it; RGB clamped to `0..=65504`.
- **External texture:** attach a registered 2D `Rgba16Float`/`Rgba32Float` texture (up to 512×512, linear RGB `0..=65504` in mip 0) via `Scene::set_ray_emission(queue, material, Some(field))` and call `shader_resource_written` on overwrite (never feed current frame output back). Replaces authored emission map/factor in rays; set `emits_into_gi = false` on proxy-lit fixtures to avoid double-lighting. Detach with `None` before removing. Example: `cargo run -p sgl-3d-examples --release --example dynamic_gi -- --stripe`.

### Displaced ray geometry

By default, rays intersect rest meshes and pass through non-transmitting `AlphaMode::Blend` surfaces.

- **Blended ray coverage:** set `SurfaceMaterial::ray_alpha_cutoff = Some(0.5)` to make blended cores ray-visible (tests base/vertex/texture/instance alpha before custom shading; use `casts_directional_shadow = false` to pass sunlight).
- **Displaced vertices:** prepare the rigid indexed mesh with `PreparedModel::new(meshes)?.with_ray_displacement()?` (requires ray data enabled):
  - *GPU material displacement:* set a material shader (no external resources) with positive `displacement_bound`, then call `Scene::use_material_ray_displacement(id)`. Runs `material_vertex` on GPU; re-select if the shader is replaced.
  - *CPU positions:* call `Scene::set_instance_ray_positions(id, Some(Arc<[[f32; 3]]>))` (model-space positions in original vertex order; share `Arc` across instances). Pass `None` to restore `Rest`.
- Keep raster vertex motion and `displacement_bound` in sync (ray hits keep original normals/UVs/cutout; surface shaders do not run at hits). Query `Scene::ray_displacement(id)` (`Active`, `Inactive`, `DeviceLimit`, `Rest`).

## Open water

Enable via primary view `Settings::ocean` (`Low`/`Medium`/`High`; `Off` returns flat samples and frees storage on `finish_frame`).

- Register `let id = scene.add_ocean(Ocean { .. })?;` (heights `0..=100` m, wind `1..=100` m/s, repeat `16..=4096` m, `foam: bool`, `|seconds| <= 1e12`), advance with `set_ocean(id, sea)`, and bind via `source.with_resources([id])`.
- Generate LOD mesh rings with `sea.patches(material, settings.ocean)` (place each ring as a separate model for culling) and set `MaterialShader::displacement_bound` `>= sea.displacement_bound()`.
- In WGSL: `let sea = shader_vertex_0(ctx, world_rest_point, vertex_spacing_m);` (or `shader_input_0(world_rest_point, 0.)` in fragment) returns `displacement`, `normal`, `slope`, `folding`, and `foam`. Layer a local wake by binding `[ocean_id, wake_id]` (`height += w.x`, `normalize(sea.normal + sea.normal.y * vec3f(w.y, 0., w.z))`, fading to zero at basin edge); fits on `Basic`.
- Example: `cargo run --release -p sgl-3d-examples --example water -- --run ocean` ([ocean.rs](../../examples/sgl-3d/examples/support/ocean.rs), [ocean.wgsl](../../examples/sgl-3d/examples/support/ocean.wgsl)).

## Local water

`Scene::add_water_field(WaterField::default(), &obstacle_mask)` creates a bounded constant-depth wave simulation (default 32 × 32 m, 2 m deep, 128² cells; blocked cells and outer edges reflect waves; masked grids support up to 8192² within device limits).

- Bind `ShaderResourceId` with `with_resources([field])` and include `WaterField::displacement_bound` (default 0.5 m) in `MaterialShader::displacement_bound`. Read `let w = shader_vertex_0(ctx, z * resolution + x);` (`w.x` = ΔY, `normalize(vec3f(w.y, 1., w.z))` = normal, `w.w` = foam).
- **Shore distance:** with a mask, `scene.water_shore(field)?` returns a 2D `ShaderResourceId` (`shader_input_N(vec2u(x, z)).x` = metres to nearest blocked cell centre). `set_water_obstacles(field, &mask)` resets waves while keeping the handle (detach before clearing with `&[]`).
- **Stepping & floaters:** call `scene.advance_water(field, seconds, &impulses)` before render (fixed substeps `<= 10 ms` / half-cell wave travel; capped at 8 ticks per call, 64 whole ticks per finished frame, up to 12 impulses carried to next tick; `set_water_foam` / `reset_water`). Read heights asynchronously after `finish_frame` with `sample_water` (16 bytes/point `MAP_READ | COPY_DST` buffer).
- Example: `cargo run --release -p sgl-3d-examples --example water -- --run wake`.

## Water caustics

Focus one directional light onto a submerged lit opaque/masked material (`Scene::set_water_caustics(Some(WaterCaustics::new(field, floor_mat, origin, extent, [shallow, deep])))` + `Settings::water_caustics` `Low`/`High`):

- One square per scene; `field` is a local water handle or registered `Texture2d` (height + negative X/Z slopes in mip 0 RGB). Match water `ior`, `attenuation_color`, and `attenuation_distance`; keep depth interval `[shallow, deep]` tight (positive depths below rest Y).
- `Low` = 4× 96² planes, `High` = 8× 192² planes; peaks soften above 4× (`< 8×`). Planar reflectors inherit caustics; probe faces/ray hits/GI omit them. Detach with `None` before removing field or material.
- Example: `cargo run --release -p sgl-3d-examples --example water -- --run caustics-high`.
- **Stylized water & underwater basins:** configure `WaterMedium::preset` (`Realistic`, `CelShaded`, `UkiyoE`, `Bioluminescent`, `Synthwave`, `Lava`, `Ice`, `Swamp`) or tune `WaterStyle` (`surface_caustics`, `caustic_jitter`, `contour_lines`, `emission`, `floating_cover`) per [Stylized water presets and controls](docs/README.md#stylized-water-presets-and-controls).

## Sky layers

Add procedural clouds, moons, or stars to `FrameEnvironment::Sky(Sky)` via `Scene::add_sky_layer(wgsl)` and `Sky { layer: Some(scene.sky_layer(id, &bytes)?), .. }`:

- Define `struct SkyLayerParams` (up to 96 bytes; check with `sky_layer_parameters_layout`) and `fn sky_layer(base_sky: vec3f, ctx: SkyLayerContext, params: SkyLayerParams) -> vec3f` (`ctx.ray_dir`, `ctx.sun_dir`, `ctx.time`, `ctx.phase`; 256-iteration budget; no textures, globals, derivatives, or `discard`; output clamped `0..=65504`).
- Camera and planar views evaluate immediately; sky IBL/GI/reflections follow the [sky refresh schedule](docs/features.md#lighting-and-shadows). Clear `layer` or call `remove_sky_layer` to disable.

## HDR effects

Run a full-screen WGSL pass on resolved linear HDR (after TAA/FSR3, before DoF/motion blur/bloom/tone map) via `Scene::add_hdr_effect(ShaderSource)` and `FrameInput::hdr_effect = Some(scene.hdr_effect(id, &bytes)?)` over [`src/shading/hdr_effect_contract.wgsl`](src/shading/hdr_effect_contract.wgsl):

- Define `struct EffectParams` (up to `shader::HDR_EFFECT_PARAMS_MAX_BYTES` = 256; check with `hdr_effect_parameters_layout`) and `fn hdr_effect(color: vec3f, ctx: EffectContext, params: EffectParams) -> vec3f`.
- `color` and return are pre-exposure linear RGB (clamped `0..=65504`); sample neighbours via `effect_color(uv)`, `effect_view_depth(uv)`, `effect_distance(uv)`, `effect_normal(uv)` (world-space unit normal; `vec3f(0)` on sky/masked sprites), and `effect_mask(uv)` (8-bit per-instance game mask via `Scene::set_instance_effect_mask`; `0u` on sky/masked sprites), and read `ctx.sun_dir` and `ctx.sun_color` for the view's first active directional light (both zero when none reaches the view). Built-in bindings use 7 sampled textures (leaving 9 game textures on the 16-texture `Basic` floor and 41 on `Extended`). Example: [`hdr_effect.rs`](../../examples/sgl-3d/examples/hdr_effect.rs).

## Material outlines

Set `asset::Material::outline = Some(MaterialOutline::default())` before
`Scene::add_asset` to draw black ink 0.003 m wide, clamped to 0.5–4 physical
output pixels. Set `color` in linear RGB. Defaults and glTF imports leave it off.
For runtime edits via `Scene::set_material`, prepare each affected mesh and LOD
with `PreparedModel::with_material_outlines(&[material])` or enable ink at import.

Opaque and masked surfaces support skinning, morphs, fog, antialiasing and
planar reflections. Fading an opaque instance hides its ink. Transmission,
blending and shader displacement are incompatible. Use closed meshes for
continuous contours. Open sheets and intersecting parts can expose back faces.
Ink adds no shadow or ray geometry. See [skinned.rs](../../examples/sgl-3d/examples/skinned.rs).

## Outlines

Highlight selected instances over the finished display image (before HUDs) with visible and occluded colours via `Scene::add_selection`, `Scene::set_selection`, and `FrameInput::outline` (`Outline { selection, width, visible_color, hidden_color }`, width `<= 32` output pixels). Follows skinning, morphs, and alpha masking; `None` allocates nothing. Example: [`outline.rs`](../../examples/sgl-3d/examples/outline.rs).

## Asset and environment limits

- **Load budgets:** source bytes and decoded scene/image bytes each default to **4 GiB** native / **1 GiB** `wasm32` (override via checked `asset::LoadBudget::new` on `LoadOptions::budget`). File URIs allow only relative regular files under the glTF directory (no `..`, symlinks, or schemes) plus data URIs and GLB.
- **Counts & packing:** PNG/JPEG `<= 16,384` px/side; decal/cookie atlas `<= 8 GiB` native / `2 GiB` browser; up to `8,192` lights and decals in view; `<= 65,536` 128-tri sections/mesh; up to `lod::MAX_MESH_LODS` (8) LODs (`Scene::set_mesh_lods`). Vertices pack to 28 bytes (32 with `TEXCOORD_1`).
- **[Character motion](docs/motion.md)** — `animation::CharacterAnimator` runs Option E motion matching and authored actions in one 60 Hz tick. Use [`MotionIntent` and `MotionLean`](docs/motion.md#live-controls-and-torso-lean) to smooth live controls and bank the torso into turns. Bake grounded `MotionTake` samples into a compressed SGMM v1 `MotionDatabase` with exact indexed search or play a take as an action. Enable terrain, stride, orientation and slope adjustments with `set_adaptation`. Stride or orientation also favors turns that preserve the supporting foot. Orientation guides knees and shoes apart while preserving airborne extension. Stride and steering corrections ease in as each foot unloads. Terrain looks ahead across the width of the boot. Attach [in-betweens trained with foot contact](docs/motion.md#learned-in-betweens) with `CharacterAnimator::with_transition_model`. Use `play_from` to interrupt at a chosen action frame. Use `with_warp_window` to align an action to a live world target. Supply that target, movement resolution, layers, hand targets and secondary motion through `CharacterHooks`. An unsolvable grip affects only that hand.
- **[Generated bipeds](docs/character-recipe.md#generate-motion-instead-of-searching)** — Use [`animation::biped::Controller`](docs/motion.md#player-and-npc-controls) with one SGBP v2 package per compatible rig. Steer at 60 Hz, crouch, pivot, jump, equip an item and queue named actions. No resident search database.
- **[Offline motion compiler](docs/motion.md#offline-motion-compiler)** — Retarget GLB or BVH clips into SGMM v1 locomotion and SGMT v1 actions with contact metrics, credits and provenance.
- **Pose control (`animation`)** — [Bind bones and facial morphs](docs/motion.md#bind-once) once with `Rig::node_index` and `Rig::morph_index`. Use `BoneMask` with `Pose::blend_masked` or `add_masked`. Reuse an `IkWorkspace` for `node_global`, `solve_two_bone_ik` and `solve_look_at` with asset-space targets before secondary motion. Limb IK needs uniform, nonsingular scales along the tip's path to the root.
- **Secondary motion (`spring_bones`):** glTF `VRMC_springBone` 1.0 imports into `Rig::springs` (`SpringSystem`), including `VRMC_springBone_extended_collider` 1.0 planes; compile via `SpringBones::from_rig(&rig, &sheets)` or manual `SpringBones::new(&rig, &chains, &sheets, &colliders)`, and advance allocation-free with `step`, per-chain `step_with` or per-tail `step_with_bones` (supporting sheet stiffness and shear, plane colliders, collider groups, skipped intermediate nodes, centre-space inertia, and cone `max_angle` limits). Example: [`spring_bones.rs`](../../examples/sgl-3d/examples/spring_bones.rs).

### Material textures

Supports `TEXCOORD_0` and `TEXCOORD_1` with per-map `KHR_texture_transform` on both tiers. Generates MikkTSpace tangents at load for primitives lacking `TANGENT` on normal/clearcoat-normal/anisotropic materials by default (`LoadOptions::tangents = TangentFrames::Generate`, `mikktspace` Cargo feature). ORM occlusion packed in metallic-roughness red samples on both tiers; separate occlusion and glTF extension maps sample on `Extended` and fall back to factors on `Basic`.

### Compressed material images

Supply offline-compressed KTX2 mip chains through `LoadOptions::images` using `CompressedImage::from_ktx2` (BC7) or `from_ktx2_with_decoded_level_0` (ETC2 RGBA8 / ASTC 4×4; companion optional when `RayData::Disabled`). Basis Universal is not transcoded at runtime—transcode offline with Khronos `ktx`:

```sh
# Colour maps (use --format R8G8B8A8_UNORM --assign-tf linear for normal/data maps):
ktx create --format R8G8B8A8_SRGB --assign-tf srgb --generate-mipmap --encode uastc --uastc-quality 2 base.png master.ktx2
ktx transcode --target bc7 --zstd 19 master.ktx2 base.bc7.ktx2   # desktop / Apple silicon
ktx transcode --target astc --zstd 19 master.ktx2 base.astc.ktx2 # mobile / non-BC
```

## Hardware ray tracing

Opt-in (`Settings::hardware_ray_tracing = false` by default). Request `graphics_device::ray_tracing_features(&adapter)` with `wgpu::ExperimentalFeatures::enabled()` on supported native adapters to accelerate world-space reflections and opt-in `Settings::ray_traced_shadows` (directional + up to 15 local lights via AMD FidelityFX shadow denoiser) on hardware BLAS/TLAS (including skinned/morphed instances with budgeted BLAS updates, and masked models on Metal). Without it, software 4-wide QBVH traces rays and shadow maps handle shadows. Query `Renderer::{ray_tracing_in_effect, ray_tracing_error, ray_traced_shadows_in_effect}`.

- With native non-uniform binding arrays, ray hits share raster texture views (even on software traversal).
- With HWRT + SSR + `WorldSpaceReflections::All` and no blended reflection receivers, opaque reflections trace directly beyond 1 km (excluding `capture_visible = false`); otherwise SSR runs first and world rays fill misses up to 1 km ([Reflections](docs/features.md#reflections)).

## Binding tiers

`Renderer::binding_tier` picks `BindingTier::Extended` at `>= 48` sampled textures per shader stage and `BindingTier::Basic` down to WebGPU's 16-texture floor. Both tiers support baked/live specular probes and dynamic GI (with ray data). `Basic` disables volume paths, falls back to factors for extension/separate-occlusion maps, and blends transmission unrefracted ([Platforms](docs/features.md#platforms)).

## Browser (WASM + WebGPU)

Create `wgpu::Instance` with `sgl_webgpu::instance` ([`sgl-webgpu`](../sgl-webgpu/README.md)), decode glTF images off-thread with `asset::load_slice_in_browser`, pass `FrameInput::frame_time_ms`, and `await` async readbacks (`read_output_texture_async`, `View::read_output_async`, `CapturedFrame::read_hdr_async`, `capture_specular_probe_async`, `diagnostics::read_async`). FSR 3.1 runs when the adapter has `float32-filterable` and `>= 6` storage textures/stage (using `texture-formats-tier2` if present, else core formats + buffer atomics), falling back to TAA otherwise (`View::fsr_error`). Build with `[profile.web]`, run `wasm-bindgen --target web` (no `wasm-opt`), and ship `snippets/`.

## GPU pass timing

Pass `Some(&timing)` (`timing::GpuTiming::new(&device, &queue)` with `TIMESTAMP_QUERY`) on `ViewFrame::timing`, call `timing.submitted(&queue)` after submit, and drain completed reports from `timing.begin_frame(&device, &queue)`. Untimed frames fuse consecutive compute passes; timed frames split groups cleanly:

- **Prepare, water & sky:** `mip chains`, `ocean`, `water field`, `water shore`, `particle simulation`, `deform`, `cull`; `sky transmittance`, `sky multiscattering`, `sky view`, `aerial perspective`, `sky environment`
- **Ray inputs:** `ray emission bake`, `ray emission mips`, `ray material vertices`, `ray displaced triangles`
- **GI, shadows & probes:** `GI voxelization and resolve`, `GI occupied faces`, `GI structural opacity`, `GI direct lighting`, `GI directional filtering`, `GI second bounce`, `GI deferred resolve` (reconstruction and unsupported pixels run in `reflection source completion`); `directional shadow cascade 0..3`, `local shadow layers`, `local shadows`; `probe refresh shadows`, `probe refresh faces`, `probe refresh filter`
- **Opaque, RT/contact shadows & fog:** `depth prepass`, `light culling` / `light culling before geometry`, `water caustics`, `opaque geometry + lighting` (or `geometry` + `opaque lighting`), `depth pyramid`, `cull late`, `depth prepass late` (`geometry late`), `ambient occlusion`; `ray-traced shadow rays`, `ray-traced shadow tile classification`, `ray-traced shadow filter`, `ray-traced shadow upsample`; `contact shadows`; `fog injection`, `fog filter`, `fog integration`
- **Reflections & transparent:** `planar reflection`, `planar receiver filter`, `probe culling`, `reflection source completion`, Crystal `SSR` groups, Velvet `Godot SSR` groups, `world reflection classify`, `world reflection rays`, `world reflection denoise`, `reflection composition`; `waterline`, `receivers`, `volume layers`, `transmission copy`, `sprites`, `particle culling`, `transparent`, `temporal composition`, `heat distortion`
- **Offline capture:** `capture accumulate`, `capture resolve`
- **Post & output:** `exposure`, `TAA` / `FSR3`, `HDR effect`, `depth of field`, `motion blur`, `bloom`, `local exposure`, `tone map`, `SMAA`, `spatial upscale`, `sharpening`, `outline`

## Code structure & validation

Six strictly one-way layers enforced by `scripts/dependency-boundaries.test.ts` ([`specs/sgl3d-architecture.md`](../../specs/sgl3d-architecture.md)): `content` (no `wgpu`) → `shading` → `scene` → `view` → `stages` → `renderer`. Release builds strip WGSL comments/whitespace via `sgl_post_fx::embed_wgsl!` while preserving line numbers.

- **Checks:** run focused checks per [Contributing](../../CONTRIBUTING.md#validate) (`cargo clippy -p sgl-3d --all-targets -- -D warnings`, targeted `sgl-3d` and `sgl-3d-tests` runs).
- **Diagnostics feature** *(leave off in shipping builds)*: enables `Settings::diagnostics`, `View::diagnostic_target`, `take_frame_probe_reports`, `geometry_stats_by_model`, `diagnostic_draws`, `diagnostic_view_times`, `Renderer::{take_dynamic_gi_reports, take_ray_reports}`, `Scene::diagnostic_resources`, and `diagnostics::{counters, read_async, read_map_async}` ([Diagnostics](docs/features.md#diagnostics)).
- **Licence:** first-party `MIT OR Apache-2.0`; bundled third-party notices in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
