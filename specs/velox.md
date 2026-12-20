# Velox

[`sgl-velox`](../crates/sgl-velox/README.md) is the independent 3D renderer
chosen in [D-255](decisions.md). Its baseline is Velox's Thalassa renderer.
The research harness and other experimental variants stay outside SGL.

## Contract

1. The game selects this crate at build time and supplies the wgpu device,
   queue, command encoder and single-sample output view. It owns acquisition,
   submission, presentation, optional timing queries and readback. Rendering
   never blocks for the GPU. An overlay can load the result in the same encoder.
2. Scene input consists of indexed textured meshes, instance transforms and
   tints, lighting, optional water and optional game-authored WGSL. The built-in
   material and sky work without custom code. The library owns GPU layouts,
   passes and resource lifetimes. Asset paths, material names, special surface
   responses, world generation, tour cameras and capture policy stay in the
   game or example.
3. Each frame supplies a camera, clock, optional second reflection plane and
   billboards. The renderer culls per view, refreshes invalid shadow/flux maps,
   gathers live irradiance, draws reflected and primary forward views, resolves
   water and particles, then applies ambient occlusion, atmospheric effects,
   bloom, local exposure and tone mapping. Use native output resolution and
   four samples in the main view. Reuse no previous frame's color or depth.
4. Replacing placements invalidates affected cached shadows. Resizing releases
   old resolution-dependent targets. Follow [the allocation rule](architecture.md)
   after warmup. Shader loops have fixed ceilings (AR-12). Reject inputs above
   the supported light budgets before encoding. Empty scenes and empty light
   lists are valid. The shared [counted-loop check](../crates/sgl-wgsl/README.md)
   applies to every function a game supplies, helpers included, before GPU
   pipeline creation. The renderer's own loops have separate fixed budgets.
5. The same renderer runs with baseline wgpu features natively and through
   [sgl-webgpu](../crates/sgl-webgpu/README.md) in a browser. GPU timestamps
   are optional. Preserve the display encoding across RGBA and BGRA output and
   avoid applying the sRGB transfer twice.
6. A batch declares a conservative maximum displacement in local metres
   for its vertex style. Culling encloses this displacement on all axes
   under nonuniform scale. Rest-pose casters use instance tint for bounced
   light. Reflected transforms preserve tangent-space handedness.

Changes to the shader interface, public API or pass ownership require an
independent architecture review. Exercise the default path with game-independent
geometry and a known visibility change. For the migration, also compare raw
frames from the same tour, camera times, assets, device and resolution.
