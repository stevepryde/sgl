# XeGTAO visibility and bent normals with temporal filtering

Authority: Intel GameTechDev/XeGTAO commit
[`a5b1686c7ea37788eeb3576b5be47f7c03db532c`](https://github.com/GameTechDev/XeGTAO/tree/a5b1686c7ea37788eeb3576b5be47f7c03db532c).
The original `XeGTAO.h`, `XeGTAO.hlsli`, `vaGTAO.hlsl` and `vaGTAO.cpp`
are preserved in the repository under `reference/`. They are MIT licensed, copyright 2016–2021
Intel Corporation. The WGSL adaptation retains that license.

Configuration is full-resolution FP32 math (`XE_GTAO_USE_HALF_FLOAT_PRECISION=0`)
over upstream's default R16 working depths where the device stores them and
`XE_GTAO_FP32_DEPTHS` elsewhere (see below), visibility with bent normals
(`XE_GTAO_COMPUTE_BENT_NORMALS`, see below), supplied normals,
the Hilbert lookup texture (`XE_GTAO_HILBERT_LUT_AVAILABLE`,
vaGTAO's 64×64 R16Uint table of `HilbertIndex`), and the upstream default
one final denoise pass (beta 1.2).
Low/Medium/High/Ultra use the
upstream 1×2, 2×2, 3×3, and 9×3 slice/step counts. The physical radius is
clamped to 0.01–10000 m and multiplied by 1.457 internally.
`GTAOImGuiSettings` clamps it to at most 10000 and expects at least 0.01 (its
clamp's zero divides by zero in the falloff and sample spacing). The falloff
fraction is 0.615, sample distribution power is 2, thin occluder compensation
is zero, final power is 2.2, minimum visibility is 0.03, mip sampling offset
is 3.30, and working scale is 1.5.
The default small-radius fade, projected-normal 0.05 adjustment, pixel minimum
1.3, and denoiser leak threshold/strength 2.5/0.5 are preserved upstream choices.

## Platform difference catalogue

- HLSL becomes WGSL; FP32 math is retained. Horizon integration replaces
  upstream's `FastACos` and `cos(2*h - n)` / `cos(n ± pi/2)` calls with an
  algebraic formulation (`horizon_f(c) = acos(c) - c * sqrt(1 - c^2)` via a
  degree-3 minimax polynomial with max error `< 5.5e-6`, orthonormal slice basis
  without `cross`/`vec3 normal` in the inner loop, rotation recurrence for slice
  directions, `inverseSqrt` horizon projection, and exact IEEE-754 exponent mip
  selection `depth_mip` without `log2`). Per-slice depth pyramid fetches are
  batched back-to-back before horizon ALU for `steps == 2` and `steps == 3`.
  Shader compiler transcendental rounding can differ between drivers; bitwise
  whole-image equality is not claimed.
- The mapped world-space base normal arrives as signed octahedral coordinates in RG of
  the RGBA16Float normal target, with the geometry coat normal in BA. The
  wrapper decodes the base normal before world-to-view rotation and
  RH-to-positive-depth Z reflection rather than loading R11G11B10 packed integers.
- Depth is reversed-Z infinite device depth (1 at near, 0 at sky). Constants
  follow `GTAOUpdateConstants`, including its handedness correction. Sky texels
  are excluded before unpack. The reconstruction offset removes the frame's
  raster jitter from each pixel's NDC position before the projection scale is
  inverted, so the view-space ray matches the depth and normal texel. This is
  the same inverse-projection correction used by SGL's DiligentFX adapter
  ([DFX-15](../../../../../sgl-post-fx/PROVENANCE.md)); AMD FidelityFX SSSR's
  `FFX_SSSR_ScreenSpaceToViewSpace` likewise uses the full inverse projection.
  It changes no XeGTAO sampling or denoising constants.
- `XeGTAO_PrefilterDepths16x16` writes mips 0–3 in one dispatch, an 8×8 group
  to a 16×16 tile through workgroup memory, as upstream. Mip 4 would be a fifth
  storage texture, past WebGPU's default four per stage, so a second, small
  dispatch filters it from mip 3. Each output uses the identical four children
  and weighted filter, except where a child mip is one texel wide (a target
  under 16 pixels on that axis): upstream's tile then reads scratch holding the
  filter of edge-clamped pixels past that mip, where the port clamps onto the
  child mip's last texel, as its loads clamp. Mips 1–3 are filtered from
  workgroup memory's full floats; mip 4 from mip 3 as stored. Point-clamp loads replace GatherRed. Full mip dimensions use
  floor division, exactly as texture mip extents do.
- The working depth pyramid is `R16Float` on a device with
  `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, which
  `graphics_device::features` requests where the adapter stores to
  `R16Float` (native adapters, and a browser with `texture-formats-tier2`),
  and `R32Float`, a core WebGPU storage format, on any other (sgl#1077).
  `DEPTH_BIAS` is upstream's self-occlusion scale for each
  (`XeGTAO.hlsli` 279–284): 0.9992 over half floats and 0.99999 over full
  ones, which is less than a half float's rounding and would leave a surface
  occluding itself.
- Tiny targets allocate at least 16×16 backing depth storage so all five mips
  exist; the valid viewport and sample clamp remain the actual mip dimensions.
- Targets ≥16×16 sample the 5-mip working depth pyramid through a hardware
  non-filtering point/clamp sampler (`textureSampleLevel`), while tiny (<16 px)
  targets fall back to bounded integer mip loads via pipeline specialization
  (`USE_SAMPLER`). `main_pass` caches the mip-0 depth tile in workgroup memory
  for `xegtao_edges`.
- On `Medium`, `High`, and `Ultra` at ≥16×16 (`CHECKERBOARD`), `main_pass` runs
  half-width alternating-parity checkerboard evaluation (one evaluated
  pixel per horizontal pair, full-resolution depth edges for both pixels,
  half-width pair Hilbert indexing to avoid bipartite even/odd R2 bias),
  packing both pixels of each horizontal pair into a single `R32Uint` word at
  `(x >> 1, y)`. A surface takes priority over sky, and a receiver with no
  connected edge takes priority over one that can be reconstructed. Ties
  alternate.
- On `Low` at ≥16×16 (`HALF_RES`), `main_pass` evaluates one visible receiver
  per 2×2 block (including partial odd-border blocks) into `ceil(W/2) × ceil(H/2)`
  `working` and `bent` targets, ignoring sky and selecting alternating
  nearest/farthest linear depth by fixed block parity `(h.x + h.y) & 1` with
  raster-order ties (following DiligentFX
  [`SSAO_ComputeDownsampledDepth.fx` at f26cfe5](https://github.com/DiligentGraphics/DiligentFX/blob/f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b/Shaders/PostProcess/ScreenSpaceAmbientOcclusion/private/SSAO_ComputeDownsampledDepth.fx),
  Apache-2.0, adapted to keep a real full-resolution receiver and exclude sky).
  The representative's 2-bit block offset is packed into bits 8–9 of the working
  word (`working.wgsl`), and XeGTAO evaluates at that exact full-resolution pixel,
  depth, and G-buffer normal with Hilbert noise indexed by `h`. Tiny (<16 px)
  targets stay full-rate.
- In production, spatial denoising (or half-resolution bilateral upsampling) and
  temporal accumulation fuse into a single 16×8 compute pass sharing the
  single-owner working word layout in `working.wgsl`: under `CHECKERBOARD` /
  tiny full-rate (`resolve_from_working`) it unpacks the tile into workgroup
  memory (120 packed-pair loads vs 240 full-rate) and runs XeGTAO bilateral
  denoising into an 18×10 LDS tile; under `HALF_RES` (a separate
  `resolve_from_half` entry point so checkerboard pipelines do not reserve the
  half-resolution LDS tiles and half-res pipelines do not reserve `fused_tile`
  or `fused_bent`) it cooperatively caches a 12×8 half-resolution neighborhood
  (96 taps, loading each representative's view-space position, normal, and
  2-bit block offset), runs an in-LDS 3×3 bilateral pre-filter in the
  unclamped 0..1.5 working range into a 10×6 tile (avoiding 1-slice clamping
  bias and reducing variance without extra global reads), and reconstructs each
  of the 128 owned full-resolution pixels directly via a 4-tap bilateral
  upsample. Both bilateral stages use symmetric view-space plane-distance
  weighting (`max(|n·(P_i-P)|, |n_i·(P-P_i)|) / z` with DiligentFX
  [`SSAO_ComputeBilateralUpsampling.fx` at f26cfe5](https://github.com/DiligentGraphics/DiligentFX/blob/f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b/Shaders/PostProcess/ScreenSpaceAmbientOcclusion/private/SSAO_ComputeBilateralUpsampling.fx)
  Gaussian σ = 0.0075, reducing identically to `|z_i - z| / z` on face-on
  surfaces while remaining continuous across smooth grazing planes) and Wicked
  Engine [`ssr_upsampleCS.hlsl` at 2ff1d9e](https://github.com/turanszkij/WickedEngine/blob/2ff1d9e7b36091d6edf9f823af77e6bc9af20e3b/WickedEngine/shaders/ssr_upsampleCS.hlsl#L73-L77)
  (MIT) `max(0, n · n_i)^4` normal weighting; receivers with support ≤ 0.01
  reject temporal history and remain open with no bent normal. Both paths feed
  directly into temporal accumulation (with an affine-invariant 4-point raw
  half-res contrast floor over the exact representative coordinates under
  `HALF_RES` so linear gradients never inflate variance and spatial correlation
  does not cause AO-11 false resets) with no intermediate texture roundtrip. The standalone `denoise` entry point (also
  LDS-tiled over 18×10) is retained for single-pass unit tests.
- One R32Uint working word holds the same 8-bit packed working visibility
  (bits 0–7) and the same packed R8 UNORM edge value (its 8-bit integer, bits
  8–15) that upstream writes to two R8 targets, so the main pass makes one
  store per pixel and the denoiser reads one word per texel it reads, where
  it read two. Main output quantizes before denoising. The final R32Uint
  output holds the visibility alone and explicitly saturates the integer to
  255, matching R8Uint typed-UAV
  conversion ([Direct3D 11.3 §3.2.3.13](https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm#3.2.3.13)). The temporal pass, its one reader, divides the integer by 255.
- The sky (working depth 65504, `view_depth`'s clamp, which a surface past
  65504 m shares) takes visibility 1 and no edges without a horizon search,
  as DiligentFX's XeGTAO-based SSAO skips background pixels
  ([`SSAO_ComputeAmbientOcclusion.fx` at f26cfe5](https://github.com/DiligentGraphics/DiligentFX/blob/f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b/Shaders/PostProcess/ScreenSpaceAmbientOcclusion/private/SSAO_ComputeAmbientOcclusion.fx),
  `IsBackground`) and upstream's disabled early-out writes 1. Bit 16 of the
  working word marks it. The denoiser weighs only neighbours of its pixel's
  own kind, surface or sky (SGL3D's own): upstream's leak (threshold 2.5,
  strength 0.5) otherwise gives a pixel with three or four edges up to a
  third of each neighbour across them, which at a silhouette's tip or
  corner is the sky's. A receiver with all four edges closed keeps its own
  sample. Skipped receivers require a connected neighbour, preferring mutual
  connections. Without support they stay open with no bent normal.
- A normal along a slice's axis projects to nothing, and upstream divides by
  that length; the port divides by at least 1e-6, so the slice's cosine is 0
  rather than NaN, which WGSL lets a compiler assume never occurs.
- `XeGTAO_ClampDepth` uses `#ifdef XE_GTAO_USE_HALF_FLOAT_PRECISION` even when the
  selected mode defines it as zero. Its resulting 65504 clamp is preserved.
- `NoiseIndex` follows the camera history frame count in every AA mode. The
  original `288 * (NoiseIndex % 64)` Hilbert/R2 offset is unchanged. A camera
  cut restarts that count. AO owns temporal accumulation before lighting.
- Bent normals (`XE_GTAO_COMPUTE_BENT_NORMALS`, `XeGTAO.hlsli` 319–322,
  547–561, 714–717; Jimenez et al. 2016 Algorithm 2) are enabled. `t0` and `t1`
  are upstream's, evaluated from the horizon cosines by angle-sum and
  triple-angle identities collected into sums of signed sine and cosine cubes
  (the horizons' sines from `sqrt(1 - c²)`, `n`'s from
  the slice basis) rather than `sin`/`cos` of `FastACos` angles, as the
  visibility integral above is. Upstream rotates each slice's local vector by
  `XeGTAO_RotFromToMatrix((0, 0, -1), viewVec)` and sums; the rotation is
  linear and the same for every slice, so the port sums the local vectors and
  rotates once. Replacing that rotation with the exact slice basis
  (`ortho_unit`, `view_vec`) was measured and rejected: it moved the open
  plane's least `bent · n` from 0.99918 to 0.99717 at Ultra. The bent normal
  leaves the main pass in world space (the view rotation transposed, after
  the RH-to-positive-depth reflection) rather than view space, so temporal
  accumulation across camera rotation blends like directions.
- The working bent normal is a second `R32Uint` target beside the working
  word, at the same coordinates (one a checkerboard pair, the active
  pixel's; both half the render width under the checkerboard, which writes
  no more): `pack4x8snorm` of the world vector, 8 bits an axis as upstream's
  `XeGTAO_EncodeVisibilityBentNormal`, signed so that 0 is the zero vector,
  which marks no bent normal (sky, skipped pixel, degenerate sum). The
  denoiser sums bent normals under the visibility's own weights
  (`AddSample` over `AOTermType`) and normalizes them (`XeGTAO_Output`),
  0 staying 0. Skipped checkerboard pixels take their cardinal-only weights'
  sum. Source completion and composition read the bent normal for cone-based
  specular occlusion (`SpecularAO_Cones`, D-186) and deferred dynamic GI
  irradiance (`source_gi.wgsl`, D-178), so every view running ambient occlusion
  computes and accumulates bent normals.
- Generated normals and debug visualizations are not enabled configurations;
  no replacement AO algorithm is introduced.

## Cost decisions

The prefilter's two dispatches (upstream's tile filter, where the port had
five full-image passes), the Hilbert lookup texture, the shared working word
and the two-pixel denoise were each measured on Hyperdrive's route against
the five-pass port (sgl#234) and kept for a lower GPU frame time with every
visibility value unchanged. Not taken:

- One prefilter dispatch for all five mips where the adapter offers five
  storage textures per stage (an AR-3 specialisation): the mip-4 dispatch
  costs next to nothing.
- Half-precision horizon integration (`XE_GTAO_USE_HALF_FLOAT_PRECISION`):
  horizon search stays FP32 (upstream has no half path with FP32 depths, and
  Apple GPUs run f16 FMA at the f32 rate). When the device enables
  `SHADER_F16`, `temporal.wgsl` narrows its bounded `[0, 1.5]` visibility and
  unit-normal workgroup tiles (`lpfloat`) to `f16` while keeping view-space
  positions and temporal statistics in FP32.
- Shared-memory tiling of `main_pass` edges, fused `resolve_from_working`
  (20×12 + 18×10 LDS, 1,680 B before bent normals' 3,360 B), packed-pair checkerboard on Medium/High/Ultra,
  algebraic horizon integration, hardware point-clamp sampling, batched
  per-slice depth fetches, packed history depth+chart, parallel
  history DRAM fetches, and stationary single-tap reprojection were measured on
  Bistro `street` at 1920×1080 on Apple M5 (sgl#1033) and kept for >2× speedup
  across Medium, High, and Ultra while maintaining full physical and temporal
  acceptance.

Bent normals (sgl#1043) cost the `ambient occlusion` timing group, on Bistro
`street` at Ultra (`--max-quality`, 240 frames, Apple M5, alternating runs),
a median of 0.90 ms before against 1.01–1.12 ms with them at 1280×720, and
2.03–2.11 ms against 2.29–2.48 ms at 1920×1080.

## Predeclared numerical acceptance

These thresholds were written before candidate GPU execution. For an open plane,
mean absolute visibility error must be ≤0.025 against unoccluded visibility 1.
For a visible right-angle plane/wall junction, Ultra's mean absolute error must
be ≤0.16 and maximum absolute error ≤0.30 against a separately implemented f64
cosine-weighted hemisphere ray integral with the requested finite radius. The
oracle intersects actual planes and uses no horizon scan, depth pyramid,
XeGTAO constants, or shader formula. Ray integration uses stratified 256×256
samples. Samples omit the screen border, geometry discontinuity and exact contact
singularity. This is product-behavior evidence, not proof of HLSL conformance.
A nonmultiple-of-16 target must also execute, including its last row and column,
without invalid/omitted writes. Any failed physical tolerance must be escalated;
thresholds and algorithm constants must not be widened to pass. The same receiver
set must reject an always-unoccluded negative control against both physical
error budgets, so a missing AO pass cannot satisfy this acceptance test.

## Evidence boundary

CPU WGSL parsing/validation checks language and resource legality. Source review
compares the active authority branches and all constants above. No DXC is present
in the initial environment, so no original-HLSL executable comparison is claimed.
Independent physical tests cannot substitute for that stronger future conformance
evidence. Numerical test results are reported with implementation delivery.

## Active-branch source audit

`GTAOUpdateConstants` maps to Rust `Params` construction. `HilbertIndex` maps
to Rust `hilbert_index`, which fills the lookup texture, and
`SpatioTemporalNoise` to `noise`; `ComputeViewspacePosition` maps to
`position`; `ScreenSpaceToViewSpaceDepth` and `ClampDepth` map to
`view_depth`, `DepthMIPFilter` to `filter_depth`, and `PrefilterDepths16x16`
to `prefilter_depths` and `prefilter_depth4`. The active scalar,
supplied-normal `MainPass` branches map to `main_pass`, including
`CalculateEdges`, `PackEdges`, `FastSqrt`/`FastACos`, and `OutputWorkingTerm`,
which stores through `pack_working` and `pack_bent`. `RotFromToMatrix` maps to
`rotate_from_view_axis`, applied to the bent normal's slice sum.
`UnpackEdges` maps to `unpack_edges`; `AddSample` and final `Output` map to
`denoise_pixel`, which `denoise` runs for each pixel of its pair.
The signed arithmetic right shift in `FastSqrt` is retained exactly.
The raster-jitter reconstruction correction and intentional
storage/dispatch/normal-coordinate differences are catalogued above. No other
active-branch mathematical deviations are known after this audit.

Bent normals (`bent_normals_lean_to_the_open_directions`, 129×113, 32
accumulated frames, both world orientations): the open plane's least
`bent · n` is 0.99915/0.99915/0.99917 at Medium/High/Ultra and 0.99028 at
Low, whose one slice a frame only accumulation averages; at the wall–floor
corner every bent normal within 0.25 m of the contact leans further to the
open quadrant's diagonal than its normal does (least margin 0.043 floor,
0.117 wall), and the contact pixels' least `bent · diagonal` is 0.90–0.94
against the normal's 0.7071. The sky decodes to visibility 1 with no bent normal; no texel is NaN.

The numerical GPU fixture passed with fixed thresholds: open-plane mean error
0.009444 at 129×113 and 0.005403 at 17×19; junction final mean/max error
0.089380/0.170699 and raw mean/max error 0.096570/0.237365. The always-unoccluded
negative control failed both budgets at 0.197409/0.430237. These measurements use
30 receiver points and do not establish original-HLSL executable equivalence.

## Temporal filtering

The private `temporal` pass follows DiligentFX
[`SSAO_ComputeTemporalAccumulation.fx` at f26cfe5](https://github.com/DiligentGraphics/DiligentFX/blob/f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b/Shaders/PostProcess/ScreenSpaceAmbientOcclusion/private/SSAO_ComputeTemporalAccumulation.fx),
Apache-2.0, copyright Diligent Graphics LLC (retained source in `reference/`,
licence in `src/LICENSE-diligent.txt`). It follows XeGTAO's one spatial pass;
extra spatial denoising softened but did not sufficiently suppress Hyperdrive's
stationary wing noise. DiligentFX also bases its AO on XeGTAO. This keeps AO
noise out of the lighting input whose temporal upscaler can reject it as a
shading change.

Preserved: bilinear history with 1% relative depth rejection (upgraded with
plane-consistent perspective harmonic bilinear depth validation over continuous
`max_d ≤ 2 · min_d` footprints whose reciprocal-depth diagonal sums agree
within the packing error, so subpixel jitter on grazing ground retains
history while silhouette cliffs still reject per tap,
[D-189](../../../../../../specs/decisions.md)) and minimum total
weight 0.01; 3x3 visibility variance, gamma 0.5–2.5 and motion factor 128
(history cap raised from 16 to 32 alongside AO-11 departure detection,
[D-152](../../../../../../specs/decisions.md)). Each half of the history pair keeps two targets: one
`R32Uint` word of the accumulated visibility in 16 bits and the world-space
unit bent normal, octahedral in 8 bits an axis, in the other 16
(`shading/ambient_visibility.wgsl`, the stage's output,
[D-110](../../../../../../specs/decisions.md), D-178; none where there is
none), and another of the view depth and the ReBLUR fast-history anti-lag
state (`pack_depth_chart`, sgl#1077): 8 B/px per half. The depth takes 13
bits, an unsigned half float less its two lowest mantissa bits, so it is
kept to within 0.25%, a quarter of the 1% depth test, up to its greatest
code, 65280 m; 0 is the sky. `fast` takes 7 bits over 0 to 1 (half-step
within one 8-bit visibility step); `deviation` 7 bits linear over 0 to
0.25 (~0.5 visibility step, avoiding low-bit EMA decay latching); and
`count` 5 bits storing `count - 1` in exact one-frame steps from 1 to 32. The bent
normal takes the visibility's bilinear weights and depth rejection, is
blended as a vector by `max(1 / count, 1 / 8)` and normalized (SGL3D's own:
upstream has no temporal pass; AO-12 in the
[history register](../../../../../../specs/sgl3d-history.md)): a running
mean kept in octahedral steps of 1/127 holds still up to 1 / (254 w) short
of its input at weight w, sixteen steps at `1 / 32` and four at `1 / 8`.
The visibility keeps 16 bits: at 14, a `1 / 32` blend of the last half of
an 8-bit step rounds to no change, and the history lags its input by a
frame or more (`a_still_receiver_follows_one_step_of_visibility_at_the_accumulations_rate`).
In production, fusing denoise into `resolve_from_working` drops the intermediate
4 B/px denoised target, and AO's own targets take 18 B/px at half-resolution `Low`
on even extents (1 B/px each of working word and bent normal, 16 of history),
20 B/px under the checkerboard (`Medium`, `High`, `Ultra`: 2 B/px each of working
word and bent normal, 16 of history), and 24 on tiny (<16 px) full-rate targets;
tests that also allocate the standalone `denoise` output add 4. Stationary pixels
(`f == (0, 0)`) take a single-tap reprojection fast path. Any other pixel
reads its bilinear footprint's two history words with one `textureGather`
each, at the corner the four texels share, through the stage's point/clamp
sampler. Off-screen taps lose their depth before validation. The four
history samples are blended together with the accepted weights. Under checkerboard
evaluation, a zero-curvature 4-neighbor contrast (`((s00+s22)-(s20+s02))^2 / 4`
for evaluated pixels, `((s21+s01)-(s12+s10))^2 / 4` for skipped pixels) prevents
spatial correlation from underestimating noise variance without inflating
variance on linear ramps or curved contact shadows.

Added (SGL3D's own, [D-106](../../../../../../specs/decisions.md), simplified
in [D-156](../../../../../../specs/decisions.md), AO-11 in the
[history register](../../../../../../specs/sgl3d-history.md)): DiligentFX's
variance gate scales the count by its motion factor, which is 1 at rest, so
a still receiver kept an occluder's visibility after it had gone. ReBLUR-style
fast-history anti-lag compares a fast mean of the eight pixels about each pixel
directly against the main accumulated visibility (`accumulated.x`), normalized
by the slope-removed temporal variance, and restarts a history the scene has
left behind.

Adaptations: SGL supplies current-minus-previous UV motion, so no NDC scale
is needed. Reprojection subtracts motion and adds previous-minus-current
raster jitter in UV. Depth validation adds the receiver's previous-minus-current view-depth motion
from the G-buffer to its current linear depth. Both object and camera motion
are included, as [NRD's 2.5D motion guide](https://github.com/NVIDIA-RTX/NRD#integration)
requires. Reconstructing only the current world point in the previous view
incorrectly discarded a chase-camera vehicle's history on every moving frame.
Geometry writes the depth delta from its two evaluated clip positions alongside
UV motion in RGBA16Float (B is the delta, A marks validity). Behind-camera or
unrepresentable depth deltas reject history; sky has no valid depth motion.
Current depth reconstruction supports finite and infinite reversed perspective.
None of DiligentFX's denoising constants or rejection thresholds changed. Out-of-frame
bilinear taps are rejected, and sky writes unoccluded visibility with depth
zero rather than retaining a previous surface. The stage resets on camera
history loss, nonconsecutive frames, render-size, AO-quality or clamped radius changes.
The stage keeps the same ownership and order; there is no new public control.

On Hyperdrive's stationary 1920×1080 FSR3 Quality route (1280×720 render,
Medium AO), 160 timed frames on Apple M5 measured AO at 0.728 ms before and
0.988 ms with the temporal pass; complete GPU frame medians were 11.591 and
11.853 ms. These are local observations, not cross-device budget guarantees.
