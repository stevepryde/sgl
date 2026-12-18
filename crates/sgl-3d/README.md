# SGL3D (`sgl-3d`)

Caller-driven Rust/wgpu 3D rendering for native (Metal, Vulkan, DX12) and
browser (`wasm32` + WebGPU) games. Games supply geometry, materials, shaders,
lights, environments, camera data, settings, and final presentation poses;
SGL3D retains GPU resources and encodes interactive passes into the game's command encoder.
For offline output, `CaptureSession` submits samples of a dedicated scene on the game's schedule.
It owns no window, event loop, input, simulation, networking, editor, or ECS.

## Where to read

| Audience / task | Document |
| --- | --- |
| Build or update a 3D game (frame loop, compile-ahead, multi-view, examples) | [SGL3D for game agents](docs/README.md), [3D development](../../docs/3d-development.md) |
| Offline HDR stills & video | [CaptureSession](docs/README.md#offline-stills-and-video), [`src/readback.rs`](src/readback.rs), [`sgl-capture`](../sgl-capture/README.md), [`video_capture.rs`](../../examples/sgl-3d/examples/video_capture.rs) |
| Feature catalog, API entry points, and limits | [SGL3D features](docs/features.md) |
| Every `Settings` and `FrameInput` field, defaults, and presets | [SGL3D settings](docs/settings.md) |
| Public Rust types and exact signatures | [`src/lib.rs`](src/lib.rs), `cargo doc -p sgl-3d --no-deps` |
| Consumer contract (`S3D-1..S3D-7`), rendering rules (`RD-1..RD-7`), roadmap | [SGL3D spec](../../specs/sgl3d.md) |
| Internal 6-layer architecture, stage order, shared contracts, `AR-1..AR-14` | [SGL3D architecture](../../specs/sgl3d-architecture.md) and [`specs/sgl3d/`](../../specs/sgl3d/) |
| Temporal history and motion-vector rejection register | [SGL3D temporal history](../../specs/sgl3d-history.md) |

## Dependencies and data conventions

Use `sgl-3d` at the same version or Git revision as all other SGL crates, with
the `wgpu` range in the [workspace manifest](../../Cargo.toml). Use
`sgl_3d::glam` for math types; `sgl-3d`, `sgl-2d`, `sgl-physics`, and `sgl-core`
share the workspace `glam`, so vectors and matrices cross boundaries directly.

| Input | Convention |
| --- | --- |
| Positions, light ranges, fog/volume bounds | Metres, `+Y` up; call `Scene::move_origin` to keep large worlds near `(0, 0, 0)` |
| [Textured fog](docs/features.md) | `Scene::update_fog_fields` takes up to five `FogField` boxes. Linear RGB emits radiance per metre, alpha scales density. Run [offscreen](../../examples/sgl-3d/examples/offscreen.rs) with `--plume`. |
| Camera | Right-handed, local forward `-Z`; reversed-Z depth (`1` near, `0` far); `sgl_3d::perspective` builds infinite-far reversed-Z |
| Shadow maps | Reversed-Z (clear `0`, nearer = greater); SGL3D splits and fits directional cascades from `DirectionalShadow { distance, cascades }` |
| Matrix arrays | Column-major (`projection * view`); instance poses allow finite nonuniform or mirrored scale |
| Camera cuts & poses | Set `FrameInput::camera_cut` on cuts; pass final interpolated presentation poses |
| [Ambient occlusion](docs/features.md) | XeGTAO uses visible depth and normals under centred reversed-Z perspective. Changing the clamped search radius restarts its history. |
| Colour & textures | Linear HDR lighting until presentation; base, emissive, sheen, diffuse-transmission, and specular-colour maps sample as sRGB; normal maps are OpenGL green-up (`+Y` toward decreasing `V`) |
| Light directions & units | Direction points where the light shines; point/spot/rect intensity in candela (`cd`), directional illuminance in lux (`lx`) |
| SDR display output | Configure 8-bit window/canvas surfaces as `Bgra8Unorm` or `Rgba8Unorm` via `View::new_surface` so SGL3D writes exact sRGB transfer + dither (`View::output_encodes_srgb()` reports transfer for HUDs) |

## Retained scene and frame lifecycle

Games hold a `Scene` (retained content), a `Renderer` (shared geometry
pipelines, bind-group layouts, mip chains, deform, and dynamic GI), one `View`
per camera image (targets, stages, and screen-space histories), and
`settings::Settings`:

1. **Device** — start with
   `graphics_device::device_descriptor(&adapter, wgpu::ExperimentalFeatures::disabled())`
   for renderer limits, FSR and supported texture compression. Add supported
   `Features::TIMESTAMP_QUERY` for `GpuTiming`. See [hardware ray tracing](#hardware-ray-tracing)
   for experimental ray queries. Use `sgl_webgpu::instance` on `wasm32`.
2. **Content:** populate `Scene::new()` (or
   `Scene::with_options(SceneOptions { ray_data: RayData::Disabled })` when no
   world-space ray features are used) between frames via `asset::load*`,
   `PreparedModel::new`, and `add_*` / `set_*` / `remove_*`.
   For game-propagated lighting, install a `LightGrid` with `Scene::set_light_grid`
   and upload changed boxes with `Scene::write_light_cells`. It works on both
   tiers with or without dynamic GI.
   For dynamic GI, install one to four `DynamicGiVolume`s with
   `Scene::set_dynamic_gi_volumes` (finest first). Defaults to `Preset` (`High`
   on `RenderPreset::High`, `Low` on `Low` and `Medium`) with scene ray data. Pass unsnapped origins for camera-following volumes;
   repeated positions keep the same probes even at half-spacing ties.
   Fit a box with `DynamicGiVolume::covering` and check placement with
   `Scene::dynamic_gi_coverage`. See the [lighting suite](../../examples/sgl-3d/LIGHTING.md)
   for scripted game scenes and measurement. Probes respond to scene and
   lighting edits within the selected quality's existing ray budget and
   filter isolated bright samples during motion and light changes.
3. **Compile ahead:** call `Renderer::compile(&device, &queue, &mut scene, &mut views)`
   during loading screens and run returned `CompileJob`s on worker threads
   (native) or immediately per frame (WebGPU async pipeline creation) until
   `compilation.ready()` ([guide](docs/README.md#compiling-ahead)). Note:
   `sp-fidelity` creates FSR3 pipelines on the calling thread during the
   `View::new` / `View::resize` that selects FSR3 (or changes its quality or
   scene size) and its first dispatch. FSR3 uses the
   [per-channel and thin-edge history corrections](../../specs/sgl3d-history/fsr3.md#u-48-rectification)
   on native and WebGPU. Native TAA continuously blends jittered HDR
   samples and clips history to the current neighbourhood. Subpixel detail
   can fade when a phase misses it. Backdrop edits refresh pure sky.
   TAA and FSR3 share two `R8Unorm` masks for blended layers without their
   own motion, animated shading, refraction and scene edits.
   Both methods use unjittered motion. Identical clip positions give zero
   motion even on sloped surfaces. Both mark the space vacated by hidden and removed meshes
   and invalidate old colour on base RGB, emission and unlit mode edits.
   Publishing a live specular probe marks its projected influence bounds.
4. **Render & commit:** each frame, update moving/deforming instances, call
   `View::resize` per view, call `Renderer::render` once with all `ViewFrame`s
   (primary view first; in-world `ViewOutput::RenderTexture` feeds and
   `PlanarReflector` views order automatically), encode any `sgl-2d` HUD,
   submit the command buffer, and call `Renderer::finish_frame(&mut scene)`.
   Skipping a view in a finished frame, changing its scene, resizing its
   targets, or setting `camera_cut` restarts that view's temporal history.

See [SGL3D for game agents](docs/README.md#a-frame) for multi-view, in-world
render textures and [planar mirrors and refracting water](docs/README.md#a-mirror-or-a-water-plane), and [features.md](docs/features.md)
for soft additive `Glow` intersections (GPU Gems 3 §23.4 metric fade over
reversed-Z primary depth, supporting perspective, orthographic, and oblique
planar-reflector projections), world-space sprites, [GPU particle pools](docs/features.md#gpu-particles), bounded heat shimmer,
cascaded `DynamicGiVolume`, baked and live specular reflection probes,
and viewer-distance-attenuated `AmbientFloor`
(`FrameInput::ambient_floor`) for sky-occluded interiors.

## Detail normals and wetness

Use [micro-detail and wetness](docs/README.md#close-up-rock-and-wet-surfaces)
on `asset::Material` or edit them through `SurfaceMaterial`. Both are optional
raster inputs to `material_surface`. On Basic, pairing detail with a shader
that reads a fragment texture returns `ShaderError::Limit` at assignment.

## Programmable surfaces

Games attach custom WGSL vertex and surface functions to materials via
`Scene::add_shader(ShaderSource)` and `SurfaceMaterial::shader`
(`MaterialShader { shader, displacement_bound }`). SGL3D validates loop budgets
(`shader::SHADER_LOOP_BUDGET`, 256 iterations per call) and composes the module
into every raster, shadow, receiver, and capture pass over the contract in
[`src/shading/shader_contract.wgsl`](src/shading/shader_contract.wgsl):

- Define `struct ShaderParams` (uniform block up to
  `shader::SHADER_PARAMS_MAX_BYTES`),
  `fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex`,
  and `fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface`.
- Read `ctx.position_dx`, `ctx.position_dy` and `ctx.world_pixel_size` even
  inside a branch. They give the displaced world derivatives under the
  view mip bias and the larger vector length. Apply additional unresolved
  normal variance with `sgl_filter_roughness(s.roughness, variance)`.
  The input roughness already includes normal-map mip variance.
- Update parameters via `Scene::set_shader_parameters`, per-instance `vec4<f32>`
  via `Scene::set_instance_shader_data`, and per-vertex `vec4<f32>` via
  `PreparedModel::with_shader_data`.
- On `BindingTier::Extended`, blended surface shaders may read
  `scene_depth_behind(ctx)` and (with `Settings::volume_paths`)
  `scene_volume_path(ctx)` for finite-volume Beer-Lambert absorption.
- Runnable examples: [`water.rs`](../../examples/sgl-3d/examples/water.rs),
  [`shaders.rs`](../../examples/sgl-3d/examples/shaders.rs),
  [`volumes.rs`](../../examples/sgl-3d/examples/volumes.rs).

## GPU inputs for shaders and HDR effects

Register each allocation once with `Scene::add_shader_resource`. Use the
scene's device and keep your own handle for writes. Keep it live and
unmapped until removal. Pass the handles in slot order to
`scene.add_shader(source.with_resources([height, offsets]))` or
`scene.add_hdr_effect(source.with_resources([height, offsets]))`.

| `ShaderResource` | Required usage and contents | WGSL address |
| --- | --- | --- |
| `Texture2d` | `TEXTURE_BINDING`, single-sampled float, one layer | `vec2u(x, y)` |
| `Texture2dArray` | Same, one or more layers | `vec3u(x, y, layer)` |
| `Texture3d` | Same, volume | `vec3u(x, y, z)` |
| `Buffer` | `STORAGE`, one or more whole `vec4f` elements | `u32` element index |

In `material_vertex`, call `shader_vertex_0(ctx, vec2u(x, y))` with the
unchanged vertex context. In `material_surface` or `hdr_effect`, call
`shader_input_1(0u)` for the first offset. The suffix is the zero-based
slot. Both return a `vec4f` and clamp the address. Textures use unfiltered
loads at mip zero. Registration rejects missing or unused slots, incorrect
stage or address types, and layouts over the device limits. At the WebGPU
floor a material can read one texture and two buffers in its surface
function and two buffers in its vertex function. Vertex reads reserve
both current and previous bindings.

Order game writes before SGL reads. Report each overwrite with
`Scene::shader_resource_written` before rendering, even if changing slots.
To preserve displacement motion, alternate allocations with
`Scene::set_shader_resources` and keep the last submitted ones intact
until `Renderer::finish_frame` commits the replacement. This selection
applies to all materials using that shader. Cover every displacement with
`MaterialShader::displacement_bound`. Each material uses current inputs for both
positions until its first finished frame with that shader. Keep view outputs
separate from inputs and previous vertex textures across all views.
Overwriting a required previous input rejects history locally. Other slots
retain their displacement motion. A displacement swap also rejects history
when the surface reads `ctx.position` or `ctx.view_depth`.
HDR reads only current inputs, selected with `Scene::set_hdr_effect_resources`.

Clear the material's shader or omit the view's effect to stop drawing it.
Remove unused programs and call `Scene::remove_shader_resource` when no
program, ray emitter or pending vertex history needs the handle. See
[wind](../../examples/sgl-3d/examples/support/wind.wgsl) and
[its setup](../../examples/sgl-3d/examples/shaders.rs).

### Ray emission

For a procedural source, give the scene a WGSL module and image size.
This moving stripe bakes once per changed time while rays need it.

```rust,ignore
let bake = scene.add_ray_emission_shader(r#"
struct RayEmissionParams { color: vec4f }
fn ray_emission(uv: vec2f, ctx: RayEmissionContext, p: RayEmissionParams) -> vec3f {
    let x = 0.5 + 0.35 * sin(ctx.time);
    return p.color.rgb * max(0., 1. - 12. * abs(uv.x - x));
}
"#, [128, 1])?;
scene.set_ray_emission_parameters(queue, bake, bytemuck::bytes_of(&[8.0f32, 2., 0., 0.]))?;
scene.set_procedural_ray_emission(queue, material, Some(bake))?;
```

UVs are texel centres. `time` and `phase` follow the primary view's
material clock. Use `ray_emission_parameters_layout` for the initially
zeroed block. The material loop and parameter budgets apply. SGL clamps
RGB to 0–65504, replaces non-finite components with zero and builds the
mips. Share a bake across materials. Detach with `None` before calling
`remove_ray_emission_shader`. No write notification is needed.

For an existing texture, follow the external producer workflow below.

Use `scene.set_ray_emission(queue, material, Some(field))?` to share a
game-generated glow with world reflections and dynamic GI. Raster can read
the same field through a shader input. Rays read the image directly.
Supply a registered 2D RGBA16Float or RGBA32Float texture up to 512×512.
Mip zero holds absolute scene-linear RGB (0 to 65504). Alpha is ignored.
The image replaces the authored emission map and factor before instance
additions. It uses the emission map's UVs and wrap. Pass `None` to restore
the map and factor. Set `emits_into_gi = false` on a fixture lit by a proxy
to keep its reflection without adding its light twice.

Finish writes before rendering and call `scene.shader_resource_written(field)?`
after overwriting texels. For a view, copy its last completed image to a
separate texture. A current frame output cannot feed its own lighting.
SGL updates a shared filtered chain once per changed input before tracing,
only while a ray consumer needs it. The timing group is `ray emission mips`.
If the scene buffer cannot fit the chain, rays keep authored emission.

Run `cargo run -p sgl-3d-examples --release --example dynamic_gi -- --stripe`
for a moving panel and its reflection. See [the shared texture](../../examples/sgl-3d/examples/support/stripe.rs).

### Displaced ray geometry

World reflections, dynamic GI and traced shadows normally intersect the
rest mesh. Non-transmitting `AlphaMode::Blend` surfaces normally let rays
through. Set `SurfaceMaterial::ray_alpha_cutoff = Some(0.5)` to keep the
core of a blended mesh in reflections and GI. Rays test base, vertex,
texture and instance alpha before any custom surface shading. Set the
authored `casts_directional_shadow` to false to let sunlight through.
Raster blending and shadow maps stay unchanged.

For a rigid ray-visible surface, call
`PreparedModel::new(meshes)?.with_ray_displacement()?` before adding the
model. Use one indexed triangle mesh with ray data enabled.

For GPU motion, set a material shader without external resource bindings
and a positive conservative `displacement_bound`, then call
`scene.use_material_ray_displacement(id)?`. SGL runs the same
`material_vertex` on packed rest data with the pose, instance data,
current parameters and primary clock. Only positions change. The portable
tree expands its boxes by the bound once and updates inline triangles on
the GPU. Hardware builds from the displaced vertices. Replacing the shader
returns rays to the rest mesh. Call the method again to select the new shader.

For CPU motion, including when the shader reads external resources,
call `scene.set_instance_ray_positions(id, Some(positions))?` with an
`Arc<[[f32; 3]]>` of finite model-space positions in original vertex order.
Share the array across instances. Only changes need submitting.

Keep the raster vertex function and its displacement bound in sync with
those positions. Ray hits keep the original triangles, material, normals,
tangents, UVs and cutout map. Shader code does not run at a hit. Local
shadow maps still follow the raster shader and its inputs.

`scene.ray_displacement(id)?` reports `Active` after Prepare selects the
positions, `Inactive` while pending or outside active ray coverage, and
`DeviceLimit` for a fallback to rest positions. Unsupported inputs return
`SceneError::InvalidRayDisplacement`. Pass `None` to return to `Rest` and
release the private geometry. Replacing the model clears registrations.
Temporary culling keeps warmed geometry while space permits. Turning off
all ray consumers releases it. Prepare retries resource fallbacks.
Run the [benchmark](../../examples/sgl-3d/examples/bench.rs) with
`--case displaced-` and optionally `--hardware-ray-tracing` for two mesh sizes.

## Open water

Set the primary view's `settings.ocean` to `OceanQuality::Low`, `Medium` or
`High`. Call `let id = scene.add_ocean(sea)?;` with an `Ocean` and register
the material shader with `source.with_resources([id])`. The default sea
has 1.5 m significant wave height, XZ wind (10, 4) m/s and a 256 m longest
repeat. Set `sea.foam = true` for crest coverage. Set `sea.seconds` (|seconds| ≤ 10¹²) and
call `scene.set_ocean(id, sea)?` before rendering. All cameras and shadows
share the instant. Leave time unchanged to pause. A probe captures the
requested instant without advancing frame history. Each quality preserves
the requested significant height before distance filtering. Use heights
of 0–100 m, wind speeds of 1–100 m/s and repeats of 16–4096 m.

Use `sea.patches(material, settings.ocean)` for indexed mesh rings around
the shot. Place each as a separate model at the same translation to cull
independently. The innermost ring has the finest spacing. Keep the centre
near the low-altitude route or use your own streamed meshes. Set
`MaterialShader::displacement_bound` to `sea.displacement_bound()` or a
bound covering all intended heights and additional vertex motion.

```wgsl
let point = (ctx.model * vec4f(v.position, 1.)).xyz;
let sea = shader_vertex_0(ctx, point, v.uv.x);
out.position += sea.displacement;
out.normal = sea.normal;
out.custom.x = sea.foam;
```

The last argument is vertex spacing in metres. Sample at the undisplaced
render-space point, including after `move_origin`. For per-pixel detail,
pass the rest point through `custom` and call `shader_input_0(point, 0.)`.
`OceanSample.folding` measures compression even with foam off. To layer
a local wake, bind `[id, wake]`. The world normal accounts for horizontal
displacement and defaults to up for collapsed or inverted folds. `slope`
holds the rest-coordinate height derivatives. For a wake sampled in world
XZ, add `w.x` to height and normalise `sea.normal + sea.normal.y *
vec3f(w.y, 0., w.z)`. Fade that contribution to zero at the basin edge.
Both fields fit together
on Basic. Neither requires transmission or ray data.

`Off` (default) returns a flat sample and releases field storage on frame
finish. Remove the patches when no surface is wanted. After detaching
shader users, remove the shader and call `scene.remove_shader_resource(id)`.
Run `cargo run --release -p sgl-3d-examples --example water -- --run ocean`
for the [flight](../../examples/sgl-3d/examples/support/ocean.rs) and its
[material](../../examples/sgl-3d/examples/support/ocean.wgsl).

## Diving through water

Use [a bounded water medium](docs/README.md#diving-through-water) for a
camera that crosses the top or looks out from below. The scene has none
by default. A level basin needs only a lit transmitting receiver and
`Scene::set_water_medium`. For a moving waterline, use the same local field
on the receiver and in the medium. Add `WaterMedium::ocean` for swell
beyond a local `field_origin` and across the basin. The
[lagoon shader](../../examples/sgl-3d/examples/support/lagoon.wgsl)
shares the waterline’s wave blend. Basic material shaders can read one
fragment texture input with or without water in view. Run
`cargo run --release -p sgl-3d-examples --example water -- --run dive`.

## Local water

`Scene::add_water_field(WaterField::default(), &[])` creates a 32 m square,
2 m deep, with 128 cells per side. Pass a row-major boolean slice instead
of `&[]` to block cells. The outer edges and blocked cells reflect waves.
The field models small waves at constant depth. It does not move boats,
resolve collisions or flood dry land.

- Bind the returned `ShaderResourceId` once with `with_resources([field])`.
  Cell `(x,z)` lies at `(x+0.5,z+0.5) * extent / resolution` metres.
  Read `let w = shader_vertex_0(ctx, z * resolution + x);` in WGSL.
  Add `w.x` to local Y, use `normalize(vec3f(w.y, 1., w.z))` for the normal
  and `w.w` for foam. Include `WaterField::displacement_bound` (default
  0.5 m) in the material bound. SGL manages previous inputs and writes.
- With a mask, `scene.water_shore(field)?` gives a 2D shader input.
  Read `shader_input_N(vec2u(x,z)).x` for metres to the nearest solid
  cell centre after Prepare. All-open masks return the field diagonal.
  Masked grids support up to 8192 cells per side within device limits.
  `set_water_obstacles(field, &mask)` resets waves on change and keeps
  the texture handle. Detach texture users before passing `&[]` to remove
  it. The field owns the texture. With no mask the query returns `None`.
- Call `scene.advance_water(field, seconds, &impulses)` before rendering.
  The field ticks every 10 ms or half a cell of wave travel, whichever is
  shorter. Each call returns the seconds accepted, capped at eight ticks.
  Excess time is dropped. Partial ticks carry over, including up to 12
  signed cosine pulses total for the next tick. Each pulse applies once.
  Queue up to 64 whole ticks per finished frame. Views share one update.
  A retry starts at the last finish. Pausing takes no calls. Cuts, resize
  and missing views leave the field intact.
- `set_water_foam` toggles crest foam independently (default off).
  `reset_water` restarts flat at time zero and discards pending disturbances
  and fractional time. Only that field loses displacement history. To turn
  the field off, detach or replace the shader inputs, finish outstanding
  use and call `remove_shader_resource`.
- For floaters, after `finish_frame` call `sample_water` with local XZ points,
  a command encoder, an unmapped `MAP_READ | COPY_DST` buffer of 16 bytes
  per point and a callback. Submit before the next render. The callback
  receives the finished simulation time in seconds and nearest-cell
  `WaterSample` values in request order. It runs when native device polling
  or browser event processing completes the map, possibly several frames
  later. Reuse the buffer after completion. Omitting queries costs no copies
  or readback storage.

Run `cargo run --release -p sgl-3d-examples --example water -- --run wake`
for [static geometry](../../examples/sgl-3d/examples/support/wake.rs) and
[the shader](../../examples/sgl-3d/examples/support/wake.wgsl).

## Water caustics

Focus one directional light onto a pool floor or submerged hull. Use the
same field and optical properties as the water surface. The camera can
be underwater or looking away from the source. No water draw is required.

```rust,ignore
use sgl_3d::{WaterCaustics, glam::Vec3, settings::CausticsQuality};

// The default 32 m field, centred on the origin. The floor is 2 m down.
let mut pool = WaterCaustics::new(field, floor, Vec3::new(-16., 0., -16.), 32., [0.6, 2.1]);
pool.ior = water.ior;
pool.attenuation_color = water.attenuation_color;
pool.attenuation_distance = water.attenuation_distance;
scene.set_water_caustics(Some(pool))?;
settings.water_caustics = CausticsQuality::Low;
```

- One square per scene, one lit opaque or masked receiver material.
  `origin` gives minimum XZ and rest Y in render metres. `light` selects
  a `FrameInput::directional_lights` slot (default 0). Only that light's
  direct contribution changes inside the volume, subject to its shadows.
  Planar reflected cameras inherit caustics. Specular probe faces, ray
  hits and indirect light omit them.
- `field` is a local water handle or a registered `ShaderResource::Texture2d`.
  For authored fields supply height in metres and negative X/Z slopes in
  RGB at cell centres in mip zero, U along +X and V along +Z. Report
  in-place writes with `Scene::shader_resource_written`. Keep the field
  separate from view outputs.
- Give positive depths below rest, shallow to deep. Start below the lowest
  trough and include all receiving depths. Keep the interval tight.
  Low interpolates four 96 × 96 planes and High eight 192 × 192 planes.
  Light escaping the sides is lost. Peaks soften above 4× and stay below
  8×. The projection approximates shallow water without tracing submerged
  occluders along bent rays.
- Each view reuses the projection across camera motion and pauses. Off
  (default) releases the view's projection. Detach with
  `scene.set_water_caustics(None)?` before removing the material or field.

Run `cargo run --release -p sgl-3d-examples --example water -- --run caustics-high`
to light the bed beneath the wake.

## Sky layers

Use one WGSL module for clouds, stars or other distant features. Compose
features in `sky_layer` and return linear RGB radiance. The base is the
atmosphere along the unit world ray, before the backdrop adds light discs.
`sun_dir` points to directional slot zero, or +Y when off. `time` is elapsed
seconds and `phase` cycles from zero to one each hour.

```rust
let id = scene.add_sky_layer(r#"
    struct SkyLayerParams { strength: f32 }
    fn sky_layer(base_sky: vec3f, ctx: SkyLayerContext, params: SkyLayerParams) -> vec3f {
        let moon = normalize(vec3f(0.3, 0.4, -1.0));
        let disc = smoothstep(0.999, 0.9995, dot(ctx.ray_dir, moon));
        return base_sky + vec3f(disc * params.strength);
    }
"#)?;
let layer = scene.sky_layer(id, &2.0_f32.to_le_bytes())?;
input.environment = sgl_3d::FrameEnvironment::Sky(sgl_3d::Sky {
    layer: Some(layer),
    ..Default::default()
});
```

Register once. Pass exactly the uniform bytes described by
`scene.sky_layer_parameters_layout(id)?` (up to 96 bytes). The 256-iteration
shader budget applies. No textures, globals, derivatives or discard.
Non-finite channels become zero and radiance is clamped to 0..65504.
Clear `layer` to disable it or call `scene.remove_sky_layer(id)?` to retire it.

The [sky refresh schedule](docs/features.md#lighting-and-shadows) applies
to parameter edits and to time changes when the layer reads either clock
field. Camera and planar views update immediately. TAA refreshes pure sky
on edits, FSR uses its own shading change detection, and motion follows
camera rotation. Offline captures sample the layer at each shutter time.

## HDR effects

Games run a custom full-screen WGSL pass on a view's resolved linear HDR frame
(after TAA/FSR3, before depth of field, motion blur, bloom, and tone mapping)
via `Scene::add_hdr_effect` and `FrameInput::hdr_effect`, over
[`src/shading/hdr_effect_contract.wgsl`](src/shading/hdr_effect_contract.wgsl):

```rust,ignore
use sgl_3d::ShaderSource;
const UNDERWATER: &str = r#"
struct EffectParams { absorption: vec3<f32>, _pad0: f32, scatter: vec3<f32>, _pad1: f32 }
fn hdr_effect(color: vec3<f32>, ctx: EffectContext, params: EffectParams) -> vec3<f32> {
    let kept = exp(-params.absorption * ctx.distance);
    return color * kept + params.scatter * (1. - kept);
}"#;
let effect = scene.add_hdr_effect(ShaderSource { wgsl: UNDERWATER.into(), label: "underwater".into() })?;
frame.hdr_effect = Some(scene.hdr_effect(effect, bytemuck::bytes_of(&water))?);
```

- `EffectParams` holds up to `shader::HDR_EFFECT_PARAMS_MAX_BYTES` (256 bytes);
   verify layout once with `Scene::hdr_effect_parameters_layout`.
- `color` and the return value are pre-exposure linear RGB (clamped by SGL3D to
  `0..=65504`); `effect_color(uv)`, `effect_view_depth(uv)`, and
  `effect_distance(uv)` sample arbitrary UVs. Example:
  [`hdr_effect.rs`](../../examples/sgl-3d/examples/hdr_effect.rs).

## Outlines

Highlight targeted instances over the finished display picture (before HUDs)
with separate visible and occluded colours via `Scene::add_selection`,
`Scene::set_selection`, and `FrameInput::outline` (`Outline { selection, width,
visible_color, hidden_color }`, width up to 32 output pixels). Skinned,
morphed, and alpha-masked geometry outlines as drawn; `None` runs no pass and
holds no targets. Example: [`outline.rs`](../../examples/sgl-3d/examples/outline.rs).

## Asset and environment limits

- **Import budgets:** source bytes and decoded scene/image bytes each default to
  `4 GiB` on native and `1 GiB` on `wasm32` (configurable via checked
  `asset::LoadBudget::new` on `LoadOptions::budget`). File URIs allow only
  relative regular files beneath the glTF directory (no schemes, `..`, or
  symlinks) plus base64 data URIs and GLB.
- **Images & geometry:** PNG/JPEG sides at most `16,384` texels; decal/cookie
  atlas capped at `8 GiB` native / `2 GiB` browser; up to `8,192` lights and
  decals in view; up to `65,536` 128-triangle sections per mesh and
  `lod::MAX_MESH_LODS` (8) spatial LODs (`Scene::set_mesh_lods`). Vertices pack
  into 28 bytes (`f32` positions, unit-quaternion normal/tangent frames within
  `0.01°`, 16-bit UVs over each mesh's UV rect, RGBA8 sRGB vertex colour).
  A second UV set adds four bytes per vertex and a 16-byte rectangle per mesh.

### Material textures

Materials support `TEXCOORD_0` and `TEXCOORD_1` (`Vertex::uv` and `Vertex::uv1`)
with `KHR_texture_transform` per map on both binding tiers.
Primitives lacking `TANGENT` on normal-mapped, clearcoat-normal, or anisotropic
materials generate MikkTSpace tangents at load by default
(`LoadOptions::tangents = TangentFrames::Generate`, `mikktspace` Cargo feature).
Occlusion maps packed in metallic-roughness red (ORM) sample on both tiers;
separate occlusion maps and glTF extension maps sample on `Extended` and fall
back to factors on `Basic`.

### Compressed material images

Supply pre-compressed KTX2 mip chains via `CompressedImage::from_ktx2` (BC7) or
`from_ktx2_with_decoded_level_0` (ETC2 RGBA8 / ASTC 4×4; companion omitted when
`RayData::Disabled`) through `LoadOptions::images`. SGL3D does not transcode
Basis Universal (`KHR_texture_basisu`) at runtime; transcode offline with
Khronos `ktx`:

```sh
# Colour maps (use --format R8G8B8A8_UNORM --assign-tf linear for normal/data maps):
ktx create --format R8G8B8A8_SRGB --assign-tf srgb --generate-mipmap \
  --encode uastc --uastc-quality 2 base.png master.ktx2
ktx transcode --target bc7 --zstd 19 master.ktx2 base.bc7.ktx2    # desktop GPUs (incl. Apple silicon)
ktx transcode --target astc --zstd 19 master.ktx2 base.astc.ktx2  # mobile/non-BC adapters
```

## Hardware ray tracing

On native devices with non-uniform texture and sampler arrays,
`graphics_device::features` and `limits` let ray hits sample the same views
as raster, including with software traversal. WebGPU, other devices and
maps beyond array capacity keep their texels in the ray source.

Optional and off by default (`Settings::hardware_ray_tracing = false`). Request
`graphics_device::ray_tracing_features(&adapter)` with
`wgpu::ExperimentalFeatures::enabled()` on supported native adapters to trace
world-space reflections, dynamic GI, and opt-in `Settings::ray_traced_shadows`
(directional + up to 15 local lights independent of atlas space, AMD FidelityFX
shadow denoiser) against hardware BLAS/TLAS structures (including skinned
and morphed instances—whose recurring BLAS updates are vertex-budgeted with
coherent retained ray pose snapshots when deferred—and, on Metal, masked
geometry). Without it,
reflections and GI trace SGL3D's 4-wide software QBVH and shadow maps
handle all shadows. Query effective state
with `Renderer::ray_tracing_in_effect`, `ray_tracing_error`, and
`ray_traced_shadows_in_effect`.

With hardware rays active and screen-space reflections enabled,
`WorldSpaceReflections::All` traces directly unless the view draws a
blended reflection receiver.
Direct reflections reach beyond 1 km and exclude `capture_visible = false`
instances even on screen. Other views keep screen-space hits first and
world rays for misses. See [reflections](docs/features.md#reflections).

On both paths, each 2×2 block traces a world ray if any pixel needs one,
so thin glossy strips keep their reflection beside rough surfaces.
Changing the sample preserves history on slopes and rejects it across creases.
World reflections lift their origin and stay above the
reflecting triangle in the selected ray geometry even when
a normal map points the reflection into it. Glossy hits filter material
maps by receiver roughness, hit distance, incidence and UV scale. Mirrors
and masked visibility tests sample level 0.

## Binding tiers

`Renderer::binding_tier` selects `BindingTier::Extended` when the adapter
offers `>= 48` sampled textures per shader stage, and `BindingTier::Basic`
below that down to WebGPU's 16-texture floor. `Basic` keeps baked and live
specular probes and dynamic GI with scene ray data. Volume paths are off.
Refracted transmission copies, separate occlusion maps and extension maps fall back to the
Basic shading defaults. Query
`Renderer::dynamic_gi_in_effect` and `volume_paths_in_effect`
([details](docs/features.md#platforms)).

## Browser (WASM + WebGPU)

Create the `wgpu::Instance` with `sgl_webgpu::instance`
([`sgl-webgpu`](../sgl-webgpu/README.md)), decode glTF images off the main
thread via `asset::load_slice_in_browser`, pass `FrameInput::frame_time_ms`,
and `await` async readbacks (`read_output_texture_async`,
`View::read_output_async`, `CapturedFrame::read_hdr_async`, `capture_specular_probe_async`,
`diagnostics::read_async`). FSR 3.1 upscaling runs on WebGPU adapters with
`float32-filterable` and `>= 6` storage textures per stage (using
`texture-formats-tier2` when present, else core WebGPU storage formats with
buffer atomics), falling back to TAA otherwise (`View::fsr_error`). Build with
`[profile.web]`, run `wasm-bindgen --target web` (without `wasm-opt`), and ship
the entire output directory including `snippets/`.

## GPU pass timing

Pass `Some(&timing)` (`timing::GpuTiming::new(&device, &queue)` with
`Features::TIMESTAMP_QUERY`) on `ViewFrame::timing` and call
`timing.submitted(&queue)` after `queue.submit`; drain non-blocking completed
reports from `timing.begin_frame(&device, &queue)`. Overlapping tile-GPU spans
are attributed monotonically so per-group times never exceed `total_ms`. Timed
frames split each compute timing group into its own pass; untimed frames fuse
consecutive compute dispatches within volumetric fog, Velvet, dynamic GI,
ray-traced shadows, and world-space reflections. Timing groups by stage:

- **Prepare & sky:** `particle simulation`, `deform`, `cull`; `sky transmittance`, `sky multiscattering`, `sky view`, `aerial perspective`, `sky environment`
- **Ray inputs** include `ray emission bake`, `ray emission mips`, `ray material vertices` and `ray displaced triangles`.
- **GI, shadows & probes:** `dynamic GI allocation`, `dynamic GI rays`, `dynamic GI blend`; `directional shadow cascade 0..3`, `local shadow layers`, `local shadows`; `probe refresh shadows`, `probe refresh faces`, `probe refresh filter`
- **Opaque, RT/contact shadows & fog:** `depth prepass`, `opaque geometry + lighting` (or `geometry` + `opaque lighting`), `depth pyramid`, `cull late`, `depth prepass late` (`geometry late`), `ambient occlusion`; `ray-traced shadow rays`, `ray-traced shadow tile classification`, `ray-traced shadow filter`, `ray-traced shadow upsample`; `contact shadows`; `fog injection`, `fog filter`, `fog integration`
- **Reflections & transparent:** `probe culling`, `reflection source completion`, Crystal `SSR` groups, Velvet `Godot SSR` groups, `world reflection classify`, `world reflection rays`, `world reflection denoise`, `reflection composition`; `receivers`, `volume layers`, `transmission copy`, `particle culling`, `transparent` (including GPU particles), `heat distortion`
- **Offline capture only** — `capture accumulate` for each intermediate sample, `capture resolve` for the last
- **Post & output:** `exposure`, `TAA` / `FSR3`, `HDR effect`, `depth of field`, `motion blur`, `bloom`, `local exposure`, `tone map`, `SMAA` (`SMAA edges`, `SMAA weights`, `SMAA blend`), `spatial upscaling`, `sharpening`, `outline`

## Code structure

`sgl-3d` is six strictly ordered one-way layers enforced by
`scripts/dependency-boundaries.test.ts` ([`specs/sgl3d-architecture.md`](../../specs/sgl3d-architecture.md)):
`content` (CPU data, glTF/KTX2, no `wgpu`) → `shading` (WGSL library, Rust
layout mirrors, game shader validation) → `scene` (retained GPU buffers,
software QBVH, hardware BLAS/TLAS, `PreparedModel`) → `view` (cameras, culled
draw lists, clusters, `Compiled` program slots, shared targets/bindings) →
`stages` (isolated rendering features) → `renderer` (`Renderer` and `View`
stage selection, ordering, and history resets). WGSL sources embed via
`sgl_post_fx::embed_wgsl!` (whitespace/comment-stripped with line numbers
preserved when `debug_assertions` are off).

## Validation and diagnostics

Run focused checks per [Contributing](../../CONTRIBUTING.md#validate)
(`cargo clippy -p sgl-3d --all-targets -- -D warnings`, targeted unit tests in
`sgl-3d`, and scenario suites in `sgl-3d-tests`). Enabling the `diagnostics`
Cargo feature exposes non-serialized investigation controls on
`Settings::diagnostics`, `View::diagnostic_target`, `take_frame_probe_reports`,
`geometry_stats_by_model`, `diagnostic_draws`, `diagnostic_view_times`,
`Renderer::take_dynamic_gi_reports`, `Renderer::take_ray_reports`,
`Scene::diagnostic_resources`, and
`diagnostics::{counters, read_async, read_map_async}`; leave it off in shipping
games. Set `settings.diagnostics.ray_tracing` to count hardware queries and
portable traversal separately [for each tracing pass](docs/features.md#diagnostics).
First-party code is `MIT OR Apache-2.0`; bundled third-party notices
live in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
