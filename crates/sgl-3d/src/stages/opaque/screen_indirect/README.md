# Screen-space indirect light

The opaque stage's near-field diffuse bounce (the architecture's
[Screen-space indirect light](../../../../../../specs/sgl3d-architecture.md#designs-that-span-stages),
[D-65](../../../../../../specs/decisions.md),
[D-103](../../../../../../specs/decisions.md),
[D-153](../../../../../../specs/decisions.md)): seven dispatches at half the
render size (plus coarse source mip reduction), rounded up, each texel's
receiver the full-size pixel at its upper left, before opaque lighting in the
two-pass form, plus one full-size capture dispatch after opaque lighting, all
in `screen_indirect.wgsl`, and the kept result's layout, similarity test and
read in `src/shading/screen_indirect.wgsl`, which the pass and the lit programs
both compose.

| Dispatch | Reads | Writes |
| --- | --- | --- |
| `prefilter_sources` | depth, normals, motion, previous captured radiance | the bounce sources' first four levels (2×2–16×16 full-size px) |
| `prefilter_sources_coarse` | bounce sources level 3 | bounce sources levels 4–6 (32×32–128×128 full-size px) |
| `gather` | depth, normals, motion, previous captured radiance, bounce sources | the frame's gather |
| `temporal` | depth, normals, gather, motion, last frame's kept result, accumulated light and moments | accumulated light, moments, the filter's guide |
| `filter_near`, `filter_mid` | guide, light | filtered light |
| `filter_far` | guide, light | the kept result (read same-frame by opaque lighting) |
| `capture_radiance` | depth, lit colour (after opaque lighting) | packed `rgb9e5` radiance + `f32` view depth (`Rg32Uint`) for next frame |

No dispatch writes more than four storage textures, WebGPU's default limit.

## Sources

- **Gather.** The visibility-bitmask horizon search of Therrien, Levesque and
  Gilet, "Screen Space Indirect Lighting with Visibility Bitmask" (2023,
  arXiv:2301.11376), ported from CDRIN SSRT3 commit
  [`b38d82140acf646ee485f9ab16a5fa84906f2231`](https://github.com/cdrinmatane/SSRT3/tree/b38d82140acf646ee485f9ab16a5fa84906f2231),
  `HDRP/Shaders/Resources/SSRTCS.compute`: `CSMain`'s slice loop,
  `HorizonSampling` and `ComputeOccludedBitfield`, at `HDRP/Scripts/SSRT_HDRP.cs`'s
  shipped defaults: 12 steps a side (`stepCount`), a constant 1 m thickness
  (`thickness`, `linearThickness` off), 32 sectors (`MAX_RAY`), one slice at
  Low (`rotationCount`) and two at High. MIT, copyright 2024 CDRIN
  (`src/LICENSE-ssrt3.txt`).
  `SSRTCS.compute` includes Unity HDRP headers: no helper from them is
  ported, nor SSRT3's denoiser, probe fallback, noise texture or
  `GIIntensity` (HDRP code or its parameters, which RD-2 excludes).
- **WGSL model.** Bevy commit `9d120361303727a66b62f31f0d053793af62417a`,
  `crates/bevy_pbr/src/ssao/ssao.wesl` (Visibility Bitmask Ambient
  Occlusion): the slice setup, `updateSectors` (`insertBits`),
  `processSample`'s front and back horizons, the squared sample spacing
  (180–181) and the Hilbert-index R2 noise (`load_noise`), whose XeGTAO form
  SGL3D already owns (`stages/opaque/xegtao_kernels.wgsl`). MIT OR
  Apache-2.0, used under MIT (`src/LICENSE-bevy.txt`).
- **Slice measure.** Jimenez, Wu, Pesce and Jarabo, "Practical Real-Time
  Strategies for Accurate Indirect Occlusion" (2016): the cosine-weighted
  integral over a slice, as Intel XeGTAO a5b1686 writes it (`XeGTAO.hlsli`,
  the `iarc` terms). XeGTAO's sample spacing (420–433), mip choice (438,
  `XE_GTAO_DEFAULT_DEPTH_MIP_SAMPLING_OFFSET` 3.3) and depth mip filter
  (579–601) come from `xegtao_kernels.wgsl`, which ambient occlusion
  shares. MIT, Intel (`../ambient_occlusion/reference/LICENSE`).
- **Emitter facing.** Godot commit `b13043816a0f234985030ec035363a005bc86c32`,
  `servers/rendering/renderer_rd/shaders/effects/ssil.glsl` 214:
  `smoothstep(0, 0.1, -dot(sample_normal, normalize(hit_delta)))`, from the
  G-buffer normal at the sample. MIT (`src/LICENSE-godot.txt`).
- **Bounce sources.** SSRTCS.compute's `HorizonSampling` point-samples
  `_LightPyramidTexture` and `_NormalPyramidTexture` at the depth's mip
  (`mipOptimization`); Godot b130438 copies the frame into a mipmapped
  texture for its SSIL (`servers/rendering/renderer_rd/effects/ss_effects.cpp`
  `allocate_last_frame_buffer`, `copy_internal_texture_to_last_frame`) and
  reads it at a coarse mip (`ssil.glsl` 211). The prefilter builds four
  half-size levels in one dispatch through workgroup memory, as XeGTAO's
  depth prefilter does; colour is packed shared-exponent by Bevy 9d12036's
  `crates/bevy_pbr/src/render/rgb9e5.wesl` (EXT_texture_shared_exponent).
- **Accumulation.** Schied et al., "Spatiotemporal Variance-Guided
  Filtering" (HPG 2017), section 4.1 and the moments of 4.2, with history cap
  32 (raised from DiligentFX f26cfe5's 16 in [D-152](../../../../../../specs/decisions.md))
  and DiligentFX's least total weight 0.01, as ambient occlusion's (AO-6,
  AO-7; Apache-2.0, `src/LICENSE-diligent.txt`). The fast history is Zhdan's,
  "ReBLUR: A Hierarchical Recurrent Denoiser" (GDC 2020), and the chart that
  reads it Roberts', "Control Chart Tests Based on Geometric Moving Averages"
  (Technometrics, 1959). The papers are implemented from their text; no code
  of theirs is copied.
- **Filter.** SVGF's edge-avoiding à-trous wavelet (section 4.4): the 3×3
  kernel, three passes 1, 2 and 4 texels apart, the normal weight (equation
  4, power 128) and the luminance weight's 4 deviations (equation 5).
- **Similarity.** Bevy 9d12036 `crates/bevy_solari/src/realtime/gbuffer_utils.wesl`
  `pixel_dissimilar` (38–44): a hard test in the previous view's space for
  the reads of the kept result, and its threshold as the scale of the
  statistics' and the filter's plane weight (`alike`).

## Departures

- **Weights** ([D-65](../../../../../../specs/decisions.md),
  [D-103](../../../../../../specs/decisions.md)). Not the paper's newly
  covered sectors over 32 times the receiver's and emitter's cosines, which
  SSRT3 makes up for with a `GIIntensity` of 10. A slice's sectors are equal
  shares of the measure GTAO integrates in it, the integral of
  `cos(α) |sin(α + γ)|` over the hemisphere (α the in-slice angle from the
  projected normal, γ its signed angle from the view vector;
  `slice_measure_below`), so every sector weighs
  `projected_normal_length * (γ sin γ + cos γ) / 32`. A sample sets the
  sectors between its front and back angles (`slice_sectors`), their bounds
  rounded by a noise, so the sectors set are on average the measure covered
  however narrow the interval. Averaged over slices a hemisphere of uniform
  radiance gathers that radiance with coverage 1. One slice may cover more
  than the hemisphere's measure, as much as another covers less: nothing is
  cut in the gather or the accumulation, and a coverage above 1 is brought
  to 1 with its light only where the kept result is packed.
- **Reach.** A sample farther from the receiver than the radius covers
  nothing and gives no light; SSRT3 has no falloff. The search projects the
  radius whole into pixels, as Bevy and XeGTAO do: SSRT3's `_HalfProjScale`
  halves it, so its search spans half its radius across the view.
- **Angles.** A sample stands where its depth was read (a bounce source
  keeps the place in its texel of what gives it its light, `Source.at`), not
  on the line the march steps along, and its angles are measured in its own
  slice, the plane through the view vector and the sample, by exact arc
  tangents (`slice_alphas`). So a plane's samples lie on the plane whatever
  its slope and an open plane gathers nothing
  (`an_open_plane_gathers_nothing`). SSRT3's `GTAOFastAcos` errs by up to
  0.008 rad, which leaves a receiver's own tangent plane covering a sliver
  of its horizon.
- **Spacing and level** ([D-103](../../../../../../specs/decisions.md),
  [D-153](../../../../../../specs/decisions.md)).
  SSRT3 steps `radius / (steps + 1)` evenly from a jittered start and reads
  mip `min((j + 1) / 2, 4)`. Sample `k` of `n` sits at `((k + noise) / n)²`
  of the projected radius plus XeGTAO's 1.3-pixel floor (`xegtao_sample_s`),
  densest by the receiver, where a surface's solid angle is largest, and
  reads the bounce-source mip matching the radial gap to the next step
  (`clamp(log2(max(step_width, 1.0)) - 1.0, 0, 7)`): the full-size targets
  at level 0 beside the receiver, and area-averaged bounce sources up to
  128×128 full-size pixels at sparse far steps so single-pixel HDR spikes do
  not alias into fireflies at 1080p–4K while thin occluders stay resolved.
- **Noise.** Bevy's Hilbert R2 noise turns the slices (`noise.x`) and jitters
  each slice's samples (`noise.y`, advanced by the golden ratio per slice,
  one value for all of a slice's samples so they stay in order outward) in
  place of SSRT3's spatial offsets, interleaved gradient noise and `rand`. A
  third value by the golden ratio rounds the sectors' bounds.
- **Bounce sources.** SSRT3's light and normal pyramids start at the full
  size; SGL3D's start at half (the pass's own size), the full-size targets
  standing for level 0 (with previous-frame captured radiance reprojected
  through `motion` via a depth-validated 2×2 bilinear footprint within 5%
  relative view depth so sub-pixel TAA jitter never drops thin emitters to
  black). One texel
  holds a source, so a sample makes one load: the mean colour of its area, so
  a level holds the light the frame does (the sky's share black); the normal
  of what lights it (the children's mean by luminance); and the
  perspective-correct (`1/z`) luminance-weighted centroid and depth of its
  bright children (`light >= 0.5 * brightest`) where an emitter stands out,
  so symmetric emitters stay centred and sloped planes stay exact, otherwise
  XeGTAO's depth filter of the children at the texel's centre. Level 0 is
  allocated with each side rounded up to a multiple of 64 (the coarsest mip's
  footprint), so every level
  covers the frame exactly, and the gather and the prefilter take each
  level's size from the texture.
- **Same-frame composition; previous-frame bounce radiance**
  ([D-153](../../../../../../specs/decisions.md)). Like Godot's SSIL,
  Wicked's SSGI and SSRT3, the pass runs after the two-pass G-buffer and
  depth pyramid and before opaque lighting, so opaque lighting reads this
  frame's filtered result bilaterally at each fragment's current screen
  position (with raster jitter removed via `ScreenIndirectView.jitter`, and a
  same-depth/same-hemisphere fallback when all four strict-plane taps miss a
  1–2 px bevel) with no receiver reprojection and no disocclusion silhouette
  ghosting. After opaque lighting, `capture_radiance` packs full-size lit
  colour (`rgb9e5`) and `f32` view depth into a parity-paired `Rg32Uint`
  buffer for the next frame's bounce sources.
- **A history the scene has left behind restarts**
  ([D-103](../../../../../../specs/decisions.md),
  [D-153](../../../../../../specs/decisions.md), SI-7). SSRT3, Godot's SSIL
  and Wicked's SSGI accumulate the whole gather, and a moving occluder's
  coverage stays in that history where the occluder had been, a dark wake
  behind it for as long as the history lasts. SVGF has no rule for it
  either. Beside the accumulated light the pass keeps a fast mean of what
  the receiver's surroundings gather (the 5×5 blocks of 2×2 texels alike
  it, the texel's own gather left out, at a rate of 1/2) and their
  accumulated mean, and reads one against the other as an EWMA control
  chart (once `kept_count >= 2`): within 2 standard deviations the history stands, past 3 it counts
  for nothing, the accumulation restarts from the frame's gather, and the
  fast mean resets toward the new surroundings mean (`mix(fast, wide_mean,
  rejected)`, matching AO-11) so a lighting step does not re-trigger on the
  next constant frame. Temporal lookup samples the unjittered motion grid
  first so stationary flat surfaces stay locked 1:1 without TAA bilinear
  smearing, falling back to the 2×2 bracket around `previous_uv + jitter_delta`
  when sub-pixel jitter shifts a thin bevel or silhouette across a receiver.
  The deviation is the lesser of the Gaussian ratio and
  the root of the Poisson deviance (`chart_deviations`): a gather is a count
  of sectors found, and a few bright finds of a small emitter are no change.
  Nothing is clamped toward a mean, so the accumulated light stays a mean of
  gathers.
- **The filter is guided by the neighbourhood's mean with first-pass firefly
  suppression** ([D-103](../../../../../../specs/decisions.md),
  [D-153](../../../../../../specs/decisions.md), SI-8). SVGF weighs a tap
  by how far its own light lies from the texel's. A gather's noise is
  skewed, a few bright finds among many misses, and that weight keeps each
  find where it is and out of its neighbours. The pass compares the
  accumulated means of the two texels' 5×5 neighbourhoods instead, against
  the larger of their deviations, so a pair weigh each other alike and the
  filter is a mean of the light. On the first pass (`filter_near`), each
  tap's luminance is clamped to a history-aware neighbourhood bound
  (blending from a capped deviation bound at fresh history `count < 8` to
  `other.mean + 2 * other.deviation` once settled, preserving chromaticity
  and leaving `history_out` unbiased), and on high-resolution views fresh
  history (`count < 4 / 8`) widens the wavelet footprint (`5×5` first pass and
  widened strides), preventing isolated HDR spikes from blooming into circular
  orbs across the three wavelet passes. Light and coverage take one weight. A
  pass's variance is taken as 3/8 of the last one's, the kernel's own
  reduction, in place of SVGF's filtered variance.

## Limits

- A sample claims the sectors from the last one claimed up to its own angle,
  so a feature narrower than the gap between samples is weighed by where the
  samples fall. At the 5 m default radius the gap is about 0.25 m half a
  metre out, and a small emitter just above a wall's foot gathers 0.58 to
  0.68 of what it should.
- The chart reads a change that comes all at once within one to three
  frames, and one that comes on gradually (an occluder walking past) two or
  three frames late (SI-7).
