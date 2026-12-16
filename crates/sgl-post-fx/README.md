# sgl-post-fx

SGL's wgpu post-processing effects, including screen-space reflections (SSR),
temporal anti-aliasing (TAA) and their shared post-effect context. The
reflection pipeline, shared context and host interfaces derive from
[DiligentFX](https://github.com/DiligentGraphics/DiligentFX/tree/f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b)
with subsequent fixes and enhancements. Native TAA adapts Bevy and Playdead's YCoCg transform.
This is not a Diligent Graphics product.

The library evolves for SGL3D under its [rendering development rules](../../specs/sgl3d.md#rendering-development).
DiligentFX is its origin, not a promise of 1:1 equivalence or a limit on its
features. Improvements may draw on other compatible implementations while
preserving their attribution and licences. This crate stays in the SGL
workspace and owns GPU effects; SGL3D owns scene conventions and frame
integration. It has no dependency on SGL3D.

[PROVENANCE.md](PROVENANCE.md) records the source revisions and useful
algorithm and implementation notes. `vendor/` in the repository retains the
original reference files unedited; the published crate keeps only their
licences, source revisions and the blue-noise table source from which
`scripts/blue-noise-tables.ts` writes the bytes it uploads
(`src/blue_noise/`).

- SSR is AMD's FidelityFX SSSR tracing with a confidence output and its own
  energy-preserving denoiser (spatial reconstruction, temporal accumulation,
  bilateral cleanup); `vendor/DiligentFX/PostProcess/ScreenSpaceReflection/README.md`
  describes the algorithm. Its view-space reconstruction removes a jittered
  projection's offset (DFX-15), and its spatial reconstruction averages
  tone-mapped samples as Wicked Engine's resolve does (DFX-16). Its radiance
  is premultiplied by confidence, to be composited as
  `radiance + (1 - confidence) * environment` (DFX-17). A ray more than the
  depth-buffer thickness behind a surface passes behind it, as Godot's
  hierarchical SSR traces (DFX-18). A ray stops at the viewport edge (DFX-22)
  and at the far plane (DFX-26), as AMD's hybrid traversal stops it. Only
  depths at or beyond the far plane are background, whatever the near plane
  (DFX-61). At half
  resolution each displaced pixel centre reads the ray of its containing
  2×2 block, so a mirror in a complete block reads its own ray (DFX-55).
  An unpaired final row or column clamps to the existing ray grid. The half-
  resolution mask keeps a block if any sampled pixel is a non-background
  surface within `RoughnessThreshold`, as the full-resolution mask decided it
  (DFX-62), which bilateral cleanup also reads; the intersection keeps its preferred
  quadrant pixel if eligible, otherwise chooses another eligible pixel in
  that quad (DFX-58). Rough or background neighbors no longer suppress a
  mirror strip. A quad with no eligible surface reports a miss. At full
  importance-sample bias a ray follows the mirror direction, as Godot's SSR
  traces (DFX-20), and at roughness 0 at any bias; the resolve clamps N·V
  above 0 as Filament does (DFX-40). The stored sample PDF is capped at
  binary16's largest finite value so glossy grazing rays retain finite
  reconstruction weights on every backend (DFX-60). Its temporal
  pass reprojects by the reflection's virtual point as AMD's reflection
  denoiser places it. Only confirmed hits with non-negligible BRDF weight
  set that distance; an all-miss sample kernel reprojects the surface
  (DFX-56). It compares the current pixel with the previous surface and hit candidates
  and reduces the radiance history's influence where the receiver or reflected
  source moves independently. Its existing Wicked Engine 2-deviation box
  limits the resulting history. Only candidates inside the previous viewport enter this
  comparison (DFX-57): an off-screen virtual point, including one behind the
  previous camera (DFX-31), leaves a valid surface candidate available. A
  surface that was behind the previous camera finds no history, in SSR and
  TAA alike (DFX-32). Both linearise a surface's reprojected depth with the
  previous camera's projection, so a changed near plane keeps history (DFX-43). Its
  denoiser passes run only on the 8×8 tiles with a confident
  hit within their reach, as AMD's denoiser runs only over its tile list; a
  skipped tile's histories hold zero radiance and DiligentFX's no-history
  variance (DFX-29).
- Native TAA writes one render attachment. Two alternating `Rgba16Float`
  textures hold linear HDR and signed confidence (16 bytes per pixel).
  Each frame blends a new observation with the previous estimate. Integer
  displacements fetch exact history. Fractional motion uses normalized Karis
  filtering of four linear HDR texels. RGB and 1.5σ YCoCg clipping apply
  at every displacement. The current 3×3 colour range bounds
  the result. A complete miss clears colour while preserving confidence,
  so isolated subpixel features can dim. Lighting changes inside that
  range can leave an afterimage on textured surfaces.
  See [provenance](PROVENANCE.md#native-taa).
- Both effects read colour at most 65504, binary16's largest finite value,
  as FSR2 clamps its input, so a texel of +infinity leaves their outputs
  finite (DFX-46).
- `PostFXContext::prepare_resources` records the latest `FrameDesc`, including
  output-only resizes. Its depth resources rebuild only when the render size
  or depth format changes. `get_frame_desc` reports that latest description.
- Host: derived from `ScreenSpaceReflection.cpp`, `TemporalAntiAliasing.cpp`,
  `PostFXContext.cpp` and `PostFXRenderTechnique.cpp`, recording into a
  caller's `wgpu::CommandEncoder` where
  Diligent records into a device context (module table in `src/lib.rs`).
- GPU: `shaders/wgsl/` mirrors the upstream shader files one WGSL module per
  HLSL file, beside SGL's own `TemporalAA`, `SSR_TileLists` and
  `SSR_ComputeDenoiserTiles` (DFX-29, DFX-73). SSR's passes are compute
  dispatches within core WebGPU's limits (DFX-72), TAA's a draw; `src/shaders.rs` assembles a shader
  as Diligent's shader factory compiles one (`HLSLDefinitions.fxh`, the
  macros, the file, its includes).
- Structures: `src/structures.rs` holds the host halves of `CameraAttribs`,
  and `ScreenSpaceReflectionAttribs` with the headers' defaults. The
  native `TemporalAntiAliasingAttribs` describes inputs to the resolve.

## Use

Most games use these effects through [SGL3D](../sgl-3d/docs/README.md), which
owns scene conventions, settings, and frame integration. Use this crate
directly only when supplying your own GPU pipeline and effect inputs.
See [Building games with SGL](../../docs/README.md) for dependency setup.

As DiligentFX's README describes, per frame:

```rust,ignore
context.prepare_resources(&FrameDesc { index, width, height, .. }, post_fx_context::FeatureFlags::REVERSED_DEPTH);
ssr.prepare_resources(&device, &mut encoder, &mut context, FeatureFlags::NONE);
context.execute(&mut post_fx_context::RenderAttributes { /* previous depth, cameras */ });
ssr.execute(&mut screen_space_reflection::RenderAttributes { /* G-buffer, attribs */ });
// ssr.get_ssr_radiance_srv(): rgb reflected radiance, a confidence
```

The effects read the previous depth buffer handed to `context.execute`
itself, so it must still hold the previous frame's depth when they execute
(PROVENANCE.md, DFX-65).

Each pass keeps its last two bind groups, which hold the views they bind, so
a warmed frame makes none (DFX-67). `prepare_resources` lets go of them when
the render size changes; a caller that replaces its views and then stops
executing an effect calls `forget_inputs` on the context and each effect to
free them at once.

Prepare TAA after selecting the frame on the context. Render with the
returned NDC translation on the projection and record that translation in
`CameraAttribs::f2_jitter`. On an explicit cut use zero jitter and set
`reset_accumulation`. Run the context with the resulting camera before TAA.

```rust,ignore
taa.prepare_resources(&device, &context, 0);
// Render the frame with TemporalAntiAliasing::get_jittered_proj_matrix(proj, taa.get_jitter_offset(0)).
context.execute(&mut camera_inputs);
let status = taa.execute(&mut inputs);
// On Ready, read taa.get_accumulated_frame_srv(false, 0).
// On Pending, keep the input colour.
```

A technique's pipeline is created where the technique is first used, in
place, so an effect is ready the frame it first executes. A caller that
compiles off its rendering thread gives the context and each effect a
`render_technique::PipelineCompiler` (`set_pipeline_compiler`). It is handed
each pipeline's creation as a closure that owns everything it reads but the
device, with a slot in the technique to keep its own state in, and returns
the pipeline once it has one. Until every technique of an effect has its
pipeline the effect leaves its passes out and `execute` returns
`PostFxExecutionStatus::Pending`, as DiligentFX's effects do while their
pipelines compile asynchronously (PROVENANCE DFX-2).

The context takes the frame's `curr_camera` and `prev_camera` and uploads
them with the transform from the current camera's clip space to the previous
one's (`FrameCameraAttribs`), through which SSR's and TAA's temporal passes
reproject a surface's depth where they read it (DFX-70).

The caller supplies Diligent's conventions: a left-handed camera (view space
+z forward), the depth buffer as a depth texture,
unit world normals (SSR traces a normal that is not unit length as a miss,
DFX-52), NDC motion vectors (current − previous) and the
previous frame's depth. TAA takes motion in another unit, such as SGL3D's
current − previous UV, through `TemporalAntiAliasingAttribs::motion_scale`,
which makes its XY NDC (`[2, -2]` for UV with +y down; DFX-70), and SSR
through `ScreenSpaceReflectionAttribs::motion_scale`. SSR stores distances in
binary16, so a camera with an infinite far plane, or one near or beyond
65 504 m, gives it a nearer one in `far_plane_depth`, beyond which surfaces
are background (DFX-71). A negative roughness marks a surface SSR does not
trace. A caller that draws over SSR's result calls `clear_ssr_radiance`
before the next `execute` (DFX-73). SSR's
temporal pass needs four-channel motion
vectors (such as `Rgba16Float`). XY carry the NDC motion, Z the surface's previous minus current
camera-space Z, its own and the camera's motion included, and W that depth
motion's validity (above 0 valid, 0 none). It compares history with the
depth that motion gives, so a surface the camera follows keeps its
reflection history, and with the camera's reprojection where W is 0
(DFX-63). Both conventional and reversed depth are supported.
SSR stores its resolved reprojection depth in `R32Float` for conventional
depth, and `R16Float` for reversed depth (DFX-59); neither needs optional
float filtering features. Changing depth convention recreates SSR's
resources and resets its history. Set each `CameraAttribs`' clip planes with
`set_clip_planes(near, far)`, passing far before near for reversed-Z: SSR's
temporal pass reads the near and far planes' depths (DFX-32). Leaving
those at zero discards reflection history. SSR's intersection clips rays
towards the camera at the near plane (DFX-39), just in front of the camera
when it is left at 0. The SSR output composites as
`(F0 · LUT.x + LUT.y) · lerp(environment, rgb, a)`.
The effects' `RenderAttributes::pass_timestamps` optionally supplies per-pass
timestamp writes by the name of each pass's upstream debug group.
`screen_space_reflection::RenderAttributes::frame_time` is the seconds since
the previous execution, which time the transition fade instead of a clock
(DFX-24): pass the measured frame time, or create the context with
`CreateInfo::transition_duration` 0, as SGL3D does. With the default
duration of 1.0 and `frame_time` left at 0, SSR's output stays zero.
SSR and TAA discard their history:
- on their first execution,
- after skipped frame indices,
- after a resize (or SSR's half-resolution change) recreates it (DFX-49,
  DFX-53),
- when SSR's `RenderAttributes::reset_accumulation` or
  `TemporalAntiAliasingAttribs::reset_accumulation` asks.

Executing the same frame index again repeats that frame, its reset included:
it reads the same history and writes the same halves, so a caller can render
a frame again after one it did not submit or finish (DFX-12, DFX-50).

### Native TAA inputs

Bind linear HDR scene colour, current depth and motion at the same size.
Exclude jitter from XY motion. Four-channel motion supplies the surface's
change of depth in Z with validity in W as above. With two channels or
an invalid Z the effect uses the camera transform. Set `motion_scale`
to convert the motion texture's XY units to NDC.

Supply zero, one or two `responsive_masks` at the render size. Their red
channels give fractional coverage where ordinary motion is unreliable.
Use the same channel for blended layers without independent velocity.
Any nonzero mark progressively blocks transport with the receiver from
0.01 to 0.10 px/frame. When the last mark leaves the 3×3 neighbourhood,
the old colour clears immediately.
Set `background_changed` on backdrop edits to refresh pure sky. For
changes without motion or local coverage, `rigid_object_motion` caps
history reuse at 90% before HDR weighting. Use `reset_accumulation` for cuts.

The in-place compiler resolves on the first frame. With a deferred
compiler, use the input colour on `Pending`. No history was written.
After `Ready` read RGB from `get_accumulated_frame_srv(false, index)`.
Alpha belongs to the effect. Allocate an index for each independent
sequence and keep its render size fixed until a resize.

## Translation conventions

The original port established these conventions, which the current shaders use:

- An HLSL matrix row is a WGSL matrix column, so constructors and `m[row][col]`
  read the same and HLSL `mul(a, b)` is WGSL `b * a`. Host matrices are glam
  `to_cols_array` of the column-vector matrix.
- WGSL has no overloading; an overload carries a type suffix
  (`IsInsideScreen_f2`, `MatrixFromRows_f3`). Function-like macros are
  functions; `#define NAME VALUE` is a `const`.
- HLSL `Load` outside a texture returns zero; every ported load goes through
  `HlslLoad*` (`DiligentCore/HLSLDefinitions.wgsl`), which does the same.
- Where WGSL forces anything else, a `// WGSL:` comment says what and why.
- Modules keep only the declarations the ported passes use, in upstream order.

[PROVENANCE.md](PROVENANCE.md) explains the existing adaptations and algorithm
changes; it is not an exhaustive conformance ledger.

## Tests

`cargo test -p sgl-post-fx -p sgl-post-fx-tests` includes the texture-level
TAA tests in `tests/sgl-post-fx/tests/support/temporal_aa.rs`. They compare
individual frames with geometric areas, analytical integrals and known
surface correspondences. SGL3D exercises projected geometry, animation,
lighting, masks and the frame lifecycle in its temporal scenarios.

## Licence

DiligentFX and DiligentCore are Copyright Diligent Graphics LLC and licensed
under the Apache License, Version 2.0 (`LICENSE.txt`, `vendor/*/License.txt`).
Neither ships a NOTICE file. The reflection code includes MIT-licensed
work from Godot (DFX-18, `LICENSE-godot.txt`) and AMD FidelityFX Denoiser
(DFX-25, `LICENSE-amd-fidelityfx-denoiser.txt`). Native TAA uses Bevy and Playdead under MIT (`LICENSE-bevy.txt` and `LICENSE-playdead.txt`). Every ported file states
its origin and that it was modified.
