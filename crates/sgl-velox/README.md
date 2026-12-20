# sgl-velox

Use Velox for instanced worlds with native-resolution 4× MSAA, live indirect
light, water and planar reflections. It has no light bake, temporal history
or upscaler. The game supplies indexed geometry and wgpu texture views.
Choose SGL3D for its asset, animation, material and rendering features.

Select the renderer by Cargo dependency. A game shipping both builds can put
each dependency and its scene adapter behind its own Cargo feature. Share
simulation, input, audio, networking, physics and HUD code. Map scene data
and settings explicitly for each renderer. Velox has its own API and does
not interpret SGL3D settings.

Use the same SGL Git revision for every SGL crate until the first Velox release.
From an SGL checkout, run the [asset-free example](../../examples/sgl-velox/examples/velox_offscreen.rs)
or the [Thalassa tour](../../examples/sgl-velox/README.md).

For two builds, a game with a sibling SGL checkout can declare these
optional dependencies. Build with `--features velox` or `--features sgl3d`
and gate each renderer's scene adapter with the corresponding feature.

```toml
[features]
velox = ["dep:sgl-velox"]
sgl3d = ["dep:sgl-3d"]

[dependencies]
sgl-velox = { path = "../sgl/crates/sgl-velox", optional = true }
sgl-3d = { path = "../sgl/crates/sgl-3d", optional = true }
```

## Frame ownership

Create a wgpu device with baseline features and limits. On wasm32 create the
instance with [sgl-webgpu](../sgl-webgpu/README.md). Use the same device for
the output, material textures and any overlay. This example takes an existing
device and a single-sampled scene target.

```rust
use sgl_velox::{FrameInput, Renderer, Scene, Settings, wgpu};

fn create_scene(device: &wgpu::Device, width: u32, height: u32) -> Result<Renderer, sgl_velox::Error> {
    let settings = Settings { width, height, format: wgpu::TextureFormat::Rgba8Unorm };
    Renderer::new(device, settings, &Scene::default())
}

fn draw_sky(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::TextureView,
) -> Result<(), sgl_velox::Error> {
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.encode(queue, &mut encoder, target, &FrameInput::default())?;
    // Append other passes here before submitting.
    queue.submit([encoder.finish()]);
    Ok(())
}
```

- Use RGBA8 or BGRA8 UNORM or their sRGB variants. Match the output **view**
  format and extent. UNORM receives display-encoded color. On sRGB targets the
  shader accounts for the hardware transfer. For a 2D HUD use the canvas
  device, `canvas.scene_view()` and `sgl_2d::canvas::blit::SCENE_FORMAT`,
  submit, then call `canvas.render_screen`.
- Call `resize` for positive extents. Skip minimized frames. Recreate the
  renderer for a format or scene change. Submit once before encoding another
  frame with that renderer. The per-view uploads use queue writes. Call
  `invalidate_shadows` if discarding an encoded frame or editing a caster map.
- Pass optional timestamp writes only on a device with `TIMESTAMP_QUERY`.
  They bracket the first active pass through the final display pass. The
  caller resolves and reads the queries. No GPU wait occurs inside Velox.

## Scene and frame data

- Supply `Batch`es of indexed triangle meshes. Each mesh has position, normal,
  UV, tangent with handedness, linear RGBA16 vertex color and three filterable
  2D maps in base-color, normal and packed occlusion/roughness/metallic order.
  Use sRGB for base color and linear data for the others. The built-in style
  uses a dielectric response and ignores metallic. Alpha cutoff applies to
  geometry and shadows. Blended batches draw in supplied order after opaque
  batches. The game owns transparent ordering.
- Supply column-major affine transforms with nonzero orthogonal axes and an
  instance tint. Negative scales preserve tangent handedness. The caster's
  bounced light uses the base texture, vertex color and instance tint.
  Replace placements by batch index with `set_instances`.
  An empty slice hides the batch. CPU mesh and texture handles may be dropped
  after construction. Placement changes invalidate cached caster views.
- Use metres, +Y up, a right-handed orthonormal camera basis and a vertical
  field of view in radians. The default looks along −Z. Time is in seconds.
  Camera cuts need no history reset. Billboards use world sizes and radians.
- Scene lighting comprises a directional sun, an optional narrow spotlight,
  up to 64 direct point lights and up to 1,024 local irradiance emitters.
  Give point lights a positive range and source radius.
  Lights and shader functions are specialized at construction. Casters are
  static between placement or texture changes. Vertex-only style animation
  leaves the rest-pose shadow unchanged. For vertex motion set
  `Batch::max_displacement` to the largest local displacement in metres
  across the animation. The renderer expands the visibility bound before
  applying the instance scale.
- Omit `Water` to skip reflection and refraction work. When present, the ocean
  is at Y = 0. The dense part of its grid spans 96 m in XZ from `origin`.
  A white shoreline texel represents open water. In the default style,
  material variant 1 receives a planar reflection. `Reflection::height` places
  the receiver even when `separate_view` is false and the ocean view is shared.
- Omit `Scene::style` for the standard look. To author a style, start from
  [`DEFAULT_STYLE`](src/shaders/style.wgsl) and supply that complete WGSL
  function set with the same signatures. Material functions receive the
  [surface types](src/shaders/forward.wgsl). `mat` packs variant, cutoff and
  two parameters. Leave bindings, global variables and entry points to
  Velox. Construction parses custom WGSL and checks every callback and
  helper against the [256-iteration budget](../sgl-wgsl/README.md).
  Use counted `for` loops with constant integer bounds and positive steps.
  Nested loops multiply and calls count their callees. Handle `InvalidStyle`
  and `StyleLoop` from `Renderer::new` and use wgpu error scopes for device
  and pipeline diagnostics. The [tour style](../../examples/sgl-velox/examples/thalassa/style.wgsl)
  shows procedural surfaces, changing water, shafts and custom sprites.

See [provenance](PROVENANCE.md) and [bundled notices](THIRD_PARTY_NOTICES.txt).
