# Native SMAA 1x

The WGSL shader ports Three.js 0.185.1's
`examples/jsm/tsl/display/SMAANode.js`; the port was first made in Hyperdrive,
before SGL3D was extracted from it. It retains Three's color-edge detection
and the upstream area and search lookup tables. No temporal samples, history
or jitter are involved.

Three places follow SMAA 2.8's `SMAA.hlsl` (iryoku/smaa 27fad0b) where
Three's port, of SMAA 2.7, differs ([D-105](../../../../../../specs/decisions.md)):

- **Search table addressing.** `search_length` addresses the centre of the
  fetched edges' texel in the 66×33 table (`SMAASearchLength`'s scale and
  bias, for the uncropped table). Three's `bias + e.x * 0.5` puts a left
  search that fetched crossing edges at all four texels on the boundary
  between the table's halves, where the point sampler returns the right
  searches' first texel: a last step of 2 pixels for a line the crossing
  edge stops after 1.
- **Targets and the edge mask.** The edges are RG8, the weights RGBA8, the
  area atlas RG8 and the search table R8, `SMAA.hlsl`'s formats, and an
  8-bit stencil masks the weight pass (usage note 9): edge detection
  discards a pixel under the threshold and marks the rest, and the weight
  pass runs only on marked pixels. The stencil states are Bevy 9d12036's
  (`crates/bevy_anti_alias/src/smaa/mod.rs`). The three scene-size targets
  take 7 bytes a scene pixel.
- **Neighborhood blending.** `SMAANeighborhoodBlendingPS`: a pixel crossed
  by a line on each of two opposite sides, as a line one pixel wide is,
  takes from both neighbours, each by its own weight and in proportion to
  it, in the same two fetches. Three's blend took from the heavier side
  alone, and from the upper or left one where they weighed the same.

`Settings::smaa_quality` chooses SMAA 2.8's preset (`SMAA.hlsl`
`SMAA_PRESET_*`, iryoku/smaa 27fad0b) as the detection and weight
pipelines' constants: Low and Medium search 4 and 8 steps at thresholds of
0.15 and 0.1; High searches 16 steps with 8 diagonal ones at 0.1, Ultra 32
and 16 at 0.05, and both round corners by 25%. Medium is Three's port as it
was. High's and Ultra's diagonal and corner detection port `SMAA.hlsl`'s,
with Bevy 9d12036's WGSL port of it
(`crates/bevy_anti_alias/src/smaa/smaa.wesl`, MIT OR Apache-2.0,
`../../../LICENSE-bevy.txt`) as the translation guide. Bevy's
`calculate_diag_weights` writes the first diagonal's `d.z` from `d.y`, which
is still 0 there, so it keeps that line's crossing edge on that side even
where the line's end was not found; this port keeps `SMAA.hlsl`'s `d.z`.
The corners take Three's search ends and distances, rounded as `SMAA.hlsl`
rounds its own.

Local contrast follows the reference's **colour** detector:
[`SMAAColorEdgeDetectionPS`](https://github.com/iryoku/smaa/blob/27fad0bf7313765b0472bef46b280734e558a26b/SMAA.hlsl#L791-L805)
compares the centre with the left-left and top-top pixels, as Three's
[`SMAANode.js`](https://github.com/mrdoob/three.js/blob/r185/examples/jsm/tsl/display/SMAANode.js#L346-L358)
does. The reference's luma detector and Bevy's luma port instead compare
the left with left-left and top with top-top. Substituting those pairs in
the colour detector changes which edges survive.

The port retains Three's fullscreen triangle, CPU-computed inverse dimensions,
vertex-interpolated UV/offset/pixel coordinates and sequential search corrections.
The final atlas correction uses explicit `fma` to prevent Metal reassociation of
the pixel size, 255 scale and normalized atlas value. Recomputing offsets in the
fragment or regrouping these expressions can change the chosen blend direction
at nearly equal weights.

`area.png` (160×560) and `search.png` (66×33) are decoded, otherwise unchanged
base64 PNGs from that installed Three.js source. They are embedded in Rust;
portable bundles do not need separate atlas files. The implementation and
lookup tables originate in [SMAA v2.8](https://github.com/iryoku/smaa/releases/tag/v2.8).
The adjacent `LICENSE-three.txt` and `LICENSE-smaa.txt` retain their notices.

A renderer decodes and uploads both once (`smaa::Tables::new`), the first
frame one of its views may run SMAA (`renderer::frame::render`, a planning
pass included), and every view shares them (`hold_tables`); a renderer
whose views never run SMAA holds none. Call
`Smaa::new(device, width, height, output)`, then
`resize(width, height)` when target size changes.
`encode((device, compiler), encoder, input, destination, quality, timing)`
performs edge detection, weight calculation, and blending, making the
scene-size edge, mask and weight targets on its first call at a size and the
detection and weight pipelines of a preset where it first runs; `release`
frees the targets while SMAA does not run, as does a resize. Input and
destination must be distinct equally sized views; input must be filterable
and texture-bindable. Blending writes SMAA's own RGBA16F target
(`Destination::Linear`), which a later pass resamples, upscales or sharpens
to the output, or the output itself with its transfer and dither
(`Destination::Output`), where the scene is at the output's size and no pass
follows SMAA.
Input is tone-mapped, display-linear colour (RGBA16F at the scene size, before
the output's transfer and dither). Edge detection compares its sRGB
encoding, the gamma-space colour `SMAA.hlsl`'s colour edge detection and
thresholds require; blending mixes the linear colour, as `SMAA.hlsl` asks of
its neighbourhood blending. Godot 4's SMAA runs at the same place, on its tone
mapper's output before scaling (`renderer_scene_render_rd.cpp`
`_render_buffers_post_process_and_tonemap`, `smaa_blending.glsl`), as Bevy's
runs after its tone mapping. Overlay the HUD after presentation. Resize and
release retain pipelines, samplers and lookup textures.

## Settings that isolate it

`Settings::antialiasing` `Off` skips all three SMAA passes. Tone mapping and any
chosen scene upscale precede a texel copy to the output attachment, which
dithers it and retains its normal sRGB conversion. `Settings::bloom` `Off` skips the
Gaussian pyramid and bloom sampling; its targets shrink independently of the
scene and reflection histories. `Settings::atmosphere` `false` skips the
volumetric fog and mist.

SMAA runs in the post stage after tone mapping, so the exposure does not change
which edges it finds; it can change the displayed reflection pixels but cannot
change ray hits or reflection history. Bloom can spread existing bright pixels; atmosphere can add
depth-dependent fog and procedural mist.

## Evidence

The following observations retain the original reports; they are not
acceptance of the current whole-scene output.

Numerical GPU checks exercise Off → On → Off at 80×64 and 37×29. Off matches
the independent sRGB transfer within one 8-bit code value, the output's
dither, for RGBA16F, RGBA and BGRA outputs. A separate HDR impulse check verifies that
Bloom Off removes previous halos and explicit On spreads positive energy into
otherwise black neighboring pixels, across High → Low → High. These establish
control behavior, not resolution of the reported scene artifacts.

```sh
cargo test -p sgl-3d --lib antialiasing_off_preserves_captured_pixels
cargo test -p sgl-3d --lib bloom_switch_removes_halos_and_preserves_low_override
```

The real-device test renders diagonal geometry at native resolution and at
16× resolution in each dimension. It compares the SMAA result with the
averaged high-resolution raster, at two sizes to exercise resize, at every
preset. This detects incorrect edge directions and atlas/search sampling that
shader compilation cannot reveal. It runs in the required check, never as a
build, startup or deployment gate.

```sh
cargo test -p sgl-3d --lib every_preset_approaches_supersampled_rasterization -- --nocapture
```

On 2026-09-09 the standalone module test passed on Apple M5 / Metal. Sum of
absolute diagonal coverage error fell from 7614.14 to 5358.38 at 128×96 (29.6%)
and from 10919.18 to 7355.44 after resizing to 192×128 (32.6%). These figures
establish the isolated filter's behavior; they do not establish Windows/Linux
GPU acceptance. On 2026-10-10, with the fixture in RGBA16F and edges detected
on the sRGB encoding, Medium gave 5359.61 and 7357.51. On 2026-12-05, with
`SMAA.hlsl`'s search addressing, formats and blending, 5359.61 and 7358.30.

The exposure check presents a diagonal 16 times brighter under an exposure 16
times lower, and the reverse, and requires the same antialiased image as the
scene's own:

```sh
cargo test -p sgl-3d --lib smaa_antialiases_the_displayed_image_whatever_the_exposure
```

The diagonal test compares against supersampled mathematical coverage; it does
not depend on AI image recognition.

The local-contrast GPU test reads the actual edge texture for a rising gradient
and a reversed step, horizontally and vertically, in each RGB channel and at
every preset. Hand-computed colour-reference contrasts require the former to
be suppressed and the latter retained; the luma detector's pixel pairs give
the opposite answers. It checks edge decisions, not captured-image digests.

```sh
cargo test -p sgl-3d --lib color_local_contrast_matches_reference_pixel_pairs
```

The search-length GPU test draws `search_length` for all 256 combinations of
edges a search's fetch can read, each way, and for the same fetches a quarter
of a table texel off, and requires the lengths of the table's generator
(`Scripts/SearchTex.py`, `deltaLeft` and `deltaRight`).

```sh
cargo test -p sgl-3d --lib search_length_is_the_generators_for_every_fetch
```

Two mask tests draw the frame's own pipelines into targets they read. Edge
detection must mark exactly the pixels a stepped boundary gives an edge, and
none across a step under the threshold. The weight pass must write nothing
under an unmarked mask, and under a mask marked everywhere give exactly the
weights the frame gave: the mask changes no weight.

```sh
cargo test -p sgl-3d --lib edge_detection_marks_only_the_pixels_with_an_edge
cargo test -p sgl-3d --lib the_weight_pass_runs_only_where_the_mask_is_marked
```

The thin-line test blends a white dash one pixel high between a row without
red and a row without green. The image is its own mirror image with red and
green exchanged, so the result must be too, and blue, 1 everywhere, must stay
1: blending from one side fails the first, shares that do not sum to 1 the
second.

```sh
cargo test -p sgl-3d --lib a_line_one_pixel_wide_blends_with_both_sides_alike
```
