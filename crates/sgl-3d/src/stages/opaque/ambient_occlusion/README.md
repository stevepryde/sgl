# XeGTAO FP32 visibility with temporal filtering

Authority: Intel GameTechDev/XeGTAO commit
[`a5b1686c7ea37788eeb3576b5be47f7c03db532c`](https://github.com/GameTechDev/XeGTAO/tree/a5b1686c7ea37788eeb3576b5be47f7c03db532c).
The original `XeGTAO.h`, `XeGTAO.hlsli`, `vaGTAO.hlsl` and `vaGTAO.cpp`
are preserved in the repository under `reference/`. They are MIT licensed, copyright 2016–2021
Intel Corporation. The WGSL adaptation retains that license.

Configuration is full-resolution FP32 (`XE_GTAO_FP32_DEPTHS`,
`XE_GTAO_USE_HALF_FLOAT_PRECISION=0`), scalar visibility, supplied normals,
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

- HLSL becomes WGSL; FP32 precision is retained, including the upstream bitwise
  fast-square-root approximation and fast acos. Shader compiler transcendental
  rounding can differ between drivers; bitwise whole-image equality is not claimed.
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
  child mip's last texel, as its loads clamp. There is no intermediate FP16
  conversion. Point-clamp loads replace GatherRed. Full mip dimensions use
  floor division, exactly as texture mip extents do.
- Tiny targets allocate at least 16×16 backing depth storage so all five mips
  exist; the valid viewport and sample clamp remain the actual mip dimensions.
- Explicit point-mip selection and clamped integer texture loads replace the
  point/point/point sampler. Positions still use the original snapped UVs;
  depth coordinate clamping does not change reconstructed sample XY.
- Each denoise invocation filters two horizontally adjacent pixels, as
  upstream, from twelve clamped integer loads of the 4×3 neighbourhood the
  pair shares in place of its seven gathers; cardinal/diagonal neighbors,
  symmetric edges, leak correction and summation order remain the original
  denoiser.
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
  corner is the sky's. Between surfaces the denoiser is unchanged.
- A normal along a slice's axis projects to nothing, and upstream divides by
  that length; the port divides by at least 1e-6, so the slice's cosine is 0
  rather than NaN, which WGSL lets a compiler assume never occurs.
- `XeGTAO_ClampDepth` uses `#ifdef XE_GTAO_USE_HALF_FLOAT_PRECISION` even when the
  selected mode defines it as zero. Its resulting 65504 clamp is preserved.
- `NoiseIndex` follows the camera history frame count in every AA mode. The
  original `288 * (NoiseIndex % 64)` Hilbert/R2 offset is unchanged. A camera
  cut restarts that count. AO owns temporal accumulation before lighting.
- Optional bent normals, generated normals and debug visualizations are not
  enabled configurations; no replacement AO algorithm is introduced.

## Cost decisions

The prefilter's two dispatches (upstream's tile filter, where the port had
five full-image passes), the Hilbert lookup texture, the shared working word
and the two-pixel denoise were each measured on Hyperdrive's route against
the five-pass port (sgl#234) and kept for a lower GPU frame time with every
visibility value unchanged. Not taken:

- One prefilter dispatch for all five mips where the adapter offers five
  storage textures per stage (an AR-3 specialisation): the mip-4 dispatch
  costs next to nothing.
- Half-precision math (`XE_GTAO_USE_HALF_FLOAT_PRECISION`): upstream has no
  half path with FP32 depths, and Apple GPUs run f16 FMA at the f32 rate, so
  the gain would be registers alone, for `SHADER_F16` and a specialised
  pipeline.
- `s*s` for the sample distribution power 2 and ∓sin(n) for the low-horizon
  cosines: they changed a few pixels by 1/255 without a measurable saving.
- A smaller temporal history than 16 bytes a half (sgl#960): each kept
  value is read by the next frame. A half-float depth steps by a tenth of
  the 1% depth test's threshold, 8-bit chart statistics stall
  an exponential mean below half a step, and one depth target for both
  halves is overwritten by a frame the game does not finish (AO-10).
- Shared-memory tiling of the 3×3 denoise: unmeasured, and upstream does
  not tile it either.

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
which stores through `pack_working`.
`UnpackEdges` maps to `unpack_edges`; `AddSample` and final `Output` map to
`denoise_pixel`, which `denoise` runs for each pixel of its pair.
The signed arithmetic right shift in `FastSqrt` is retained exactly.
The raster-jitter reconstruction correction and intentional
storage/dispatch/normal-coordinate differences are catalogued above. No other
active-branch mathematical deviations are known after this audit.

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

Preserved: bilinear history with 1% relative depth rejection and minimum total
weight 0.01; 3x3 visibility variance, gamma 0.5–2.5 and motion factor 128
(history cap raised from 16 to 32 alongside AO-11 departure detection,
[D-152](../../../../../../specs/decisions.md)). Each half of the history pair
keeps three targets: the visibility and the depth, a whole float each
(R32Float), and the packed ReBLUR fast-history anti-lag state (`fast`,
`deviation`, `count` in 11/10/11 bits of one R32Uint,
[D-156](../../../../../../specs/decisions.md)). The visibility a frame keeps is
the stage's output, R32Float in 0 to 1, which lighting composition reads from
the half the frame wrote: no target repeats it
([D-110](../../../../../../specs/decisions.md)). Unfiltered FP32 history avoids
re-quantizing the accumulating visibility each frame, and the 1% depth test
keeps the depth's 32 bits. The stage's own targets take 32 bytes a pixel (down
from 40 after dropping the redundant `slow` channel and packing state into
R32Uint, [D-156](../../../../../../specs/decisions.md)): XeGTAO's working and
denoised words 4 each, and each half of the history 12.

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
history loss, nonconsecutive frames, render-size, AO-quality or radius changes.
The stage keeps the same ownership and order; there is no new public control.

On Hyperdrive's stationary 1920×1080 FSR3 Quality route (1280×720 render,
Medium AO), 160 timed frames on Apple M5 measured AO at 0.728 ms before and
0.988 ms with the temporal pass; complete GPU frame medians were 11.591 and
11.853 ms. These are local observations, not cross-device budget guarantees.
