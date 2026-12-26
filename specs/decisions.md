# Decisions

Architectural rationale for SGL. Use the [current specifications](README.md) for
required behavior and the [consumer guide](../docs/README.md) for game
integration.

**Recording rule (`RD-7`):** Keep each new `D-n` entry to **10 lines or fewer**
(Context, Decision, and accepted Trade-off). Put benchmark tables, per-pass
timings, and mutation logs in the commit message, never in this file. Keep `D-n`
identifiers stable.

## Foundational decisions index (`D-1`–`D-150`)

Full verbatim entries for `D-1` through `D-150` live in
[decisions-archive.md](decisions-archive.md). Still-active foundational rules
frequently cited by specs:

| ID | Rule |
| --- | --- |
| `D-8` | `sgl-2d` composites lighting in gamma space by default; `LightingSpace::Linear` is opt-in. |
| `D-12`, `D-14`, `D-18` | `sgl-3d` is a caller-driven 6-layer renderer aiming for fast, modern game rendering rather than 1:1 reference parity. |
| `D-20`, `D-27`, `D-48` | Native and browser (`wasm32` + WebGPU) are both first-class targets; each uses everything its platform supports without holding the other back. |
| `D-28`, `D-30` | Hardware ray tracing and ray-traced shadows are always opt-in; every RT feature has a portable software fallback (shadow maps for RT shadows). |
| `D-31` | SGL3D adapts bindings across `Basic` (`< 48` sampled textures/stage, down to WebGPU's 16) and `Extended` (`>= 48`) tiers. |
| `D-35`, `D-41` | Programmable WGSL surface shaders and `volume_paths` are game-authored content composed into SGL3D passes; SGL3D ships no built-in water/wind/glass looks. |
| `D-45`, `D-46`, `D-66` | Bump scale is per-pixel in raster and per-metre on rays; auto-exposure excludes near-black samples from lowering the mean; AO maps also micro-shadow direct light. |
| `D-47`, `D-49`, `D-76` | Any capability reusable in principle may join SGL as a library crate if a game would plausibly use it and it adds something SGL lacks. |
| `D-50` | SGL and consuming games are written and maintained solely by AI coding agents; never assume human steps, interactive tools, or eyeball-only checks. |
| `D-51` | SGL is public with exact upstream attribution and offered as-is with no warranty, maintenance promise, or outside-user support. |
| `D-52`, `D-53`, `D-54`, `D-68` | Cargo semver (`0.x` minor = breaking); land directly on `main` as one linear commit after proportional review; run focused checks per change and full `check` per batch/release; agents cut releases end-to-end. |
| `D-74`, `D-75`, `D-82` | DLSS/MetalFX are not planned (TAA, SMAA, FSR3); browser builds use `sgl-webgpu`'s custom backend (enabling `wgpu/custom` on `wasm32` only) and FSR3 tier2/core resource sets. |
| `D-86`, `D-89`, `D-90`, `D-92` | `Renderer::compile` plans shader/pipeline `CompileJob`s (including live probes) off the render thread; `View` stays `!Send` on its creator thread. |
| `D-94`, `D-95`, `D-97`, `D-100` | `sgl-physics` provides deterministic 2D/3D kinematic collision/movers; `sgl_core::prediction` handles prediction/snapshot bookkeeping; `spring_bones` drives secondary hair/cloth motion. |
| `D-143`, `D-144` | SDR surfaces use non-sRGB `Unorm` formats so SGL3D writes exact sRGB + dither; hot render paths perform zero steady-state CPU heap or GPU resource/bind-group allocations (`AR-14`). |
| `D-148`–`D-150` | Removed `Antialiasing::Fsr2`/`FsrVersion` (FSR 3.1 only), decoupled shadow/contact-shadow filtering from TAA jitter, and added per-lobe Toksvig + screen-derivative specular AA. |

## Recent decisions (`D-151` onward)

- **D-151 — Local motion for TAA (#1023).** Removing the view-wide
  motion-reach passes saved three dispatches. D-223 defines the resolve.
- **D-152** Decision, 2026-12-05 (#1024): upstream temporal denoisers fix stationary jitter
and variance under raster jitter: (1) ray-traced shadows (`FFX_DNSR_Shadows_IsDisoccluded`)
and reflections (`temporal_reprojection`) align previous-depth lookups by `jitter_delta`
with plane-exact bilinear depth over continuous receivers while keeping stable unjittered
radiance and history grids (`D-115`, `#939` , `#1015` ), raising jittered sloped-receiver RT
shadow history retention from `8.2%` to `94.6%` (`+0.000 px` panning lag) and eliminating
`317 → 0` failed reflection texels; (2) zero-texture 64×64 Hilbert-R2 + permuted 2D Sobol
sampling replaces `hash33` white noise in RT soft shadows (`-41.5%` temporal variance) and
world reflections (`-63.1%` temporal variance, `0.10%` bias vs 256-spp CPU GGX reference);
(3) AO and SSIL raise `MAX_HISTORY` from `16` to `32` (`-75%` AO stationary variance to
`0.593/255` , `-30%..-57%` SSIL region RMS, `< 2.3%` post-removal residual after 4 frames).
-  **D-153** (2026-12-05, #1029; *superseded by D-158*): moved screen-space indirect light
  composition same-frame over the two-pass G-buffer before D-158 removed SSIL completely.
- **D-154 — Retain both Crystal and Velvet SSR and eliminate Crystal's stationary jitter
under TAA/FSR3 (#1028, 2026-12-05).** Context: The 2026-12-05 audit (#1028) questioned
whether `ReflectionMethod::Crystal` (`sgl-post-fx`) should be removed under D-76 / RD-3
because of overlap with `ReflectionMethod::Velvet` and historical stationary floor flicker
notes (DFX-25), or fixed cleanly. Decision: **Keep both `ReflectionMethod::Crystal` and
`ReflectionMethod::Velvet` permanently** (reaffirming D-17; future audits must not
re-propose removing either method), and fix Crystal's three remaining stationary jitter
defects in `sgl-post-fx` (`DFX-68`): (1) `SSR_Reprojection.wgsl` adds shared
`PreviousDepthDisocclusion` (jitter-aligned
`PrevPos + (Prev.f2Jitter - Curr.f2Jitter) * NdcToPixels` with nearest + plane-exact
bilinear perspective device depth, matching D-152) and `PreviousSourceDepthDisocclusion`
(2×2 bilinear footprint + plane-exact bilinear depth for `SourceHistoryWeight` so sub-pixel
jitter across a stationary reflected silhouette does not falsely zero `SourceWeight` ),
replacing uncompensated `vec2<i32>` depth loads in `ComputeReprojection` and
`SourceHistoryWeight` ; (2) `SSR_ComputeSpatialReconstruction.wgsl` holds the Bayer 4×4
spatial kernel rotation static (`frame = 0u`, matching D-149) when rays follow the
deterministic mirror peak (`GGXImportanceSampleBias >= 1.0`, DFX-20); (3)
`ScreenSpaceReflection::execute` skips dispatching `ComputeBlueNoiseTexture` when
`ggx_importance_sample_bias >= 1.0` . DFX-29's denoiser-tile pass is retained (measured ~2×
denoiser speedup on Apple M5, `1.62 → 0.66 ms` ). Visual rationale (owner judgment): Crystal
delivers noticeably crisper, sharper mirror and glossy reflections than Velvet's softer
cone-blurred mip chain, whereas Velvet reaches rougher surfaces (up to 0.7 perceptual
roughness) with distance-widened roughness blur; both approaches serve distinct game
aesthetics and performance profiles.
- **D-155 — Replace 36-load RT shadow moments loop with normalized-spread Jimenez 5-tap
hardware Catmull-Rom + 3-load still fast path (#1026, 2026-12-05).** Context: D-147 (`S-38`)
replaced AMD's single-texel moments load with a manual 4×4 nested loop dropping 4 corners
(36 `textureLoad` s + 12 `s / count` divisions per active pixel, even on still frames)
because moments layer 1 stored unnormalized `s = spread * count` . Decision: Store
normalized `spread = select(clamp(s / count, 0, 0.25), 0, count <= 0)` in `Rgba16Float`
layer 1 (`FFX_DNSR_Shadows_WriteMoments`), add one persistent linear clamp sampler to
`Denoiser` (binding 14, core WebGPU), and replace the 36-load loop with: (1) an exact
3-`textureLoad` fast path when `all(f == vec2(0.0))` (every still pixel and exact integer
shift — 12× fewer fetches), and (2) Jimenez's standard 5-tap hardware-bilinear Catmull-Rom
(`BicubicFilterNoCorners`, matching NRD SIGMA) on mean and spread plus 1-tap
hardware bilinear on count (11 hardware fetches, 0 divisions, 0 loops — 3.3× fewer fetches
on panning frames, algebraically identical to the cornerless 4×4 Catmull-Rom kernel while
keeping full 11-bit fp16 precision for `spread` ). Also fixed a latent layer-indexing bug in
`changing_shadow_coverage_keeps_variance_bounded` (`tests/history.rs`), which had been
reading pre-D-146 channels from layer 0 (always zero) instead of layers 1 and 2.
Alternatives tested headless and rejected (128×128 thin diagonal strip, `±0.2 px/frame` ,
after D-152 jittered depth alignment): - Plain 3-tap hardware bilinear: failed the
`< 0.1 px` lag oracle (`-0.265 px` sun / `-0.379 px` point upwind lead, TAA `+0.2 px/f`
offset `-0.352 px` ) due to O(h²) bilinear diffusion. - 2-layer Bernoulli
`spread = m * (1 - m)` with 5-tap Catmull-Rom on `m` : failed the `< 0.1 px` lag oracle
(`-0.278 px` sun / `-0.231 px` point upwind lead, TAA `+0.2 px/f` offset `-0.366 px` )
because interpolating `m` across sharp hard-shadow edges injects spatial-gradient variance
on the leading side.
- **D-156 — Simplify AO anti-lag to packed `R32Uint` fast-vs-main history (32 B/px) and
retain SSIL `SI-7` (#1027, 2026-12-05).** Context: Audit #1027 evaluated replacing SGL3D's
custom EWMA control charts in AO (`AO-11`, `temporal.wgsl` ) and SSIL (`SI-7`,
`screen_indirect.wgsl` ) with simpler standard NRD ReBLUR fast-history anti-lag. Decision:
1. **Ambient occlusion (`AO-11`):** Drop the redundant `slow` channel and compare the
8-neighbor `fast` history (`FAST_RATE = 0.5`) directly against the main accumulated
visibility (`accumulated.x`, ReBLUR-style), packing
`(fast: 11b, deviation: 10b, count: 11b)` into a single `R32Uint` target instead of
`Rgba16Float` . Retain the slope-removed 3×3 neighborhood variance (`about` with planar
slope subtraction). This cuts AO's stage target footprint from **40 B/px to 32 B/px (-20%
VRAM, -25% temporal history bandwidth; saves 16.6 MB at 1080p and 66 MB at 4K)**. 2.
**Screen-space indirect light (`SI-7`):** Retain the unbiased 10×10 block-pooled
Poisson-deviance anti-lag (`5×5` blocks of `2×2` texels) unchanged, and fix stale `16 → 32`
history-cap prose across the AO/SSIL docs and specs. Alternatives tested headless and
rejected: - **AO pure per-pixel temporal variance** (`(curr - ref)²`, dropping the 3×3
slope-removed variance): failed the 16-frame noise-retention oracles (`122/957` synthetic
pixels and `479/14577` XeGTAO pixels falsely reset vs the `0.27%` `3σ` tail bound) because a
2-DOF Student-t variance estimate at frame 3 has heavy false-positive tails. - **SSIL 5×5
local ReBLUR fast-history anti-lag** (dropping the 10×10 `2×2` block reduction and
`Moments.w` ): failed 4/22 SSIL unit tests (`a_history_lets_go_of_an_occluder_that_left`
left `0.0223` residual vs `0.0027` baseline on Low 1-slice `0.037` -coverage occluder
departure; `stationary_ssil_has_low_variance_and_fast_post_removal_convergence` failed
departure; `a_change_reset_does_not_retrigger_on_the_next_frame` double-reset `3.15 → 2.52`
; `a_bright_small_emitter_produces_no_firefly_dots_on_the_floor` spiked to `2.12x` over the
`2.0x` bound). Furthermore, ReBLUR-style value clamping would bias sparse small emitters
(`0.1 m @ rad 64`) toward zero.
- **D-157 — Keep live instance footprints (#1025).** Draw live stands
  from current scene data. Release removed geometry immediately. D-217 and
  D-218 add projected bounds for vacated meshes and material changes.
- **D-158 — Remove screen-space indirect light (SSIL) and commit to world-space dynamic GI
(DDGI) + XeGTAO (2026-12-06).** Context: Re-evaluated `Settings::screen_space_indirect`
(`ScreenSpaceIndirect`, `FrameInput::screen_space_indirect_radius` ,
`stages/opaque/screen_indirect*` ) under **D-76** after real-game playtesting and SGL's own
Bistro/Sponza captures (`bistro-daylight.json`, `BISTRO.md` ). Even after D-153 moved
composition same-frame, SSIL forced the opaque stage into its two-pass form, cost ~3.5–4.2
ms/frame plus lighting-pass overhead, added view-dependent occlusion shadows behind
foreground objects (such as held weapons) and darkening/flicker under camera motion, and
produced no reliable visual win over world-space DDGI (`Settings::dynamic_gi`) paired with
XeGTAO (`Settings::ambient_occlusion`, which already supplies GTAO diffuse multi-bounce
occlusion under D-110). Decision: **Remove SSIL completely** (settings, frame input, opaque
pass, group-3 bind layouts and camera geometry shader variants, tests, and the `CDRIN SSRT3`
upstream notice; superseding D-65, D-103, and D-153). Owner direction on GI: SGL will
**not** maintain a screen-space GI alternative to DDGI. Indirect diffuse illumination
investment is focused on **world-space dynamic GI (`DDGI`, using hardware ray tracing when
available)** so that dynamic GI handles scene-wide bounce cleanly and even baked lighting
becomes obsolete, with XeGTAO handling local contact occlusion.
- **D-159 — Keep TAA in a fragment pass (#1030).** On Apple M5, the
  storage-texture prototype lost framebuffer compression. Use hardware
  gathers and direct attachment writes. D-223 retains this layout.
- **D-160 — Ray-traced shadows denoiser lane specialization, packed tile classification, and
upsample/trace optimization (RD-2, #1032, 2026-12-06).** Context: `stages::shadows::traced`
took `6.776 ms` under `--max-quality` (where AO overlapped concurrently with filter/upsample
under D-146) and `4.253 ms` isolated (`ambient_occlusion: Off`: `rays 2.740` ,
`tile classification 0.687` , `filter 0.391` , `upsample 0.435` ). Decision: Specialize
single-light (`traced_denoise_lanes_one.wgsl`) vs 4-light (`traced_denoise_lanes_four.wgsl`)
denoiser pipelines, tighten `traced_trace.wgsl` register usage and early-outs, optimize
`ffx_denoiser_shadows_tileclassification.wgsl` and `ffx_denoiser_shadows_filter.wgsl` with
packed reads and uniform-tile skips, and accelerate `traced_upsample.wgsl` . An experimental
`scene_rays_hardware.wgsl` change starting shadow rays with `first_hit = false` regressed
`rays` from `2.120 → 2.694 ms` (losing `RAY_FLAG_TERMINATE_ON_FIRST_HIT` early-outs on
foliage/back-faces) and was rejected.
- **D-161 — Ambient occlusion algebraic horizon integration, lockstep packed-pair
checkerboard, and fused LDS denoise+temporal pass (RD-2, #1033, 2026-12-06).** Context:
Isolated XeGTAO + temporal (`stages::opaque::ambient_occlusion`) took
`2.163 / 2.718 / 5.175 ms` (Medium / High / Ultra) at 1080p on Apple M5 Metal due to
per-slice `acos` /trig, scalar integer mip loads, full-rate tracing across all quality
tiers, and separate denoise and temporal passes. Decision: Replace per-slice trigonometry
with algebraic `horizon_f` integration and IEEE-754 exponent `depth_mip` , bind a
non-filtering point/clamp depth sampler with batched per-slice fetches, run lockstep
packed-pair checkerboard tracing on Medium/High/Ultra (targets ≥ 16×16) paired with a fused
LDS-tiled `denoise + temporal` pass (`working.wgsl` + `resolve_from_working` ), pack history
depth+chart into `Rg32Uint` (cutting production AO target footprint from 32 to 28
bytes/pixel), and add a stationary single-tap fast path.
- **D-162 — Soft shadows (PCSS) dual-ring hardware PCF pre-check and hoisted invariants
(RD-2, #1034, 2026-12-06).** Context: Enabling `Settings::soft_shadows` added
`+3.005–3.093 ms` to `opaque lighting` at 1080p on Bistro because every fragment ran the
full 16-tap blocker search + 16-tap Vogel filter even deep inside uniformly lit or uniformly
shadowed regions. Decision: Add a dual-ring hardware 2×2 PCF pre-check
(`shadow_soft_precheck`, up to 9 taps) with uniform-lit/uniform-shadow early-out and a
`blocker >= 0.5 * receiver` perspective local-light guard, short-circuit orthographic
cascades where `search <= fixed` , early-out when `camera_contact_shadow == 0` , and hoist
`textureDimensions` , Vogel rotation, and orthogonal receiver plane slope outside inner
loops.
- **D-163 — Zero-copy 16 m spatial-cluster hardware-indexed directional shadow cascades and
plain caster specialization (RD-2, #1035, 2026-12-06).** Context: Directional shadow
cascades 0..3 took `3.099–3.197 ms` on Bistro (`street`, 2048² High) because triangulated
glTF meshes do not match `SECTION_PAIRED` (0% on Bistro), invoking `caster.wgsl` 3× per
triangle via non-indexed vertex pulling with zero post-transform vertex cache reuse.
Prototyping per-frame GPU index compaction cut cascades to `1.85 ms` but added `+1.87 ms` to
`cull` copying ~18M `u32` indices per frame (net regression, confirming `#192` ). Decision:
For scenes within bounded capture-visible instances (`<= 64`, `<= 8192` static cluster
groups), `GpuList::indexed` (`view/draw_list/gpu/indexed.rs`) culls static meshes against
each cascade's 5 frustum planes using their already-uploaded 16 m `MeshClusters` and draws
coalesced index ranges directly via `GeometryPass::CaptureShadow` (sharing one group 2
binding across plain opaque materials, supporting
moving/deforming/mirrored/masked/shaded/unclipped casters, with zero steady-state
allocations under AR-14); scenes above 64 capture-visible instances retain the GPU-culled
indirect path. Combine with `override caster_has_shader` specialization, right-associative
`VP * (M * p)` transforms, and 3-float `MaskedCaster` varyings on `DEPTH_CLIP_CONTROL`
devices.
- **D-164 — Portable software ray tracing 64-byte quantized 4-wide QBVH4 and inline leaf
triangles (RD-2, #1036, 2026-12-06).** Context: Portable software BVH traversal (D-122's
8-word escape-link BVH2 with a 512-byte deferred stack) took `2.538 ms` for
`world reflection rays` (All, Velvet, SW) and `2.220 ms` for `dynamic GI rays` (Low, SW) on
Bistro (2.83M triangles) due to deep binary trees and 4-hop dependent
`leaf -> mesh -> indices -> PackedVertex` cache misses. Decision: Replace 8-word BVH2
interior nodes with 64-byte cache-line-aligned quantized 4-wide QBVH4 nodes (Ylitie et al.
2017, HPG 2017; MIT-compatible literature) packing 8-bit CPU-verified conservative child
AABBs tested in `vec4<f32>` via `unpack4x8unorm` + FMA, store `(v0, e1, e2, mesh, triangle)`
inline in model-BVH leaf records, shrink the fixed traversal stack from 512 B to 128 B
(`array<u32, 32>`) with an exact escape-link overflow fallback, and hoist per-tap
image/vertex reads in `scene_rays.wgsl` . Rejected: storing `t_near` on the traversal stack
(192 B regressed +0.02–0.04 ms) and splitting `count <= 4` leaves via SAH (+0.13 ms GI
regression).
- **D-165 — Screen-space contact shadows 256-pixel multi-pixel waves and sliding 16-sample
min/max hierarchy (RD-2, #1037, 2026-12-06).** Context: `stages::shadows::contact` (Godot
b130438 / Bend SSS 64-pixel wave, 1 pixel/thread) took `2.031 ms` (Medium, 127px) and
`2.571–2.588 ms` (Long, 191px) at 1080p on Apple M5 Metal due to 3.31×–4.41× overhang depth
overfetch and per-pixel scalar marching across non-occluding spans. Decision: Widen waves to
`WAVE_SIZE = 256` with `@workgroup_size(64, 1, 1)` (4 consecutive pixels/thread), store
128-bit aligned `DepthData4` quads, elide bounds checks on interior rays, filter
sky/OOB/superseded pixels and 4-sample hard shadows before the soft march, keep uniform
`light.z == 0` depth thresholds, and build an exact sliding 4-quad (16-sample) min/max skip
hierarchy (`QuadMM`/`BlockMM`, neutralising `EDGE_SKIP` ) for Medium and Long reaches
(compiled out on Short). Preserves full render resolution, exact 63/127/191-pixel reaches,
the 3-binding core WebGPU layout, AR-12 compile-time loop bounds, and AR-14 zero
steady-state allocations.
- **D-166 — Cascaded dynamic diffuse GI with continuous hand-over about the origin given
(RD-2, #1038, 2026-12-08).** Context: A scene held one dynamic GI volume, so a game chose
between probes close enough for a room's detail and a volume large enough for its level; and
a volume kept about a camera had to be installed on its lattice (within 1e-3 spacings), any
other origin restarting every probe. Decision: A scene holds up to `DYNAMIC_GI_MAX_CASCADES`
(4) volumes, finest first (`Scene::set_dynamic_gi_volumes` and `Scene::dynamic_gi_volumes`
replace the one-volume methods, with no shim), in one probe array texture at the binding the
one volume's took. A receiver takes each cascade's share of what the finer ones left, so the
weights and the fallback sum to one; a cascade a coarser one follows hands over between half
a spacing and a spacing and a half inside each face, where the planes a scroll brings in
have no share. `set_dynamic_gi_volumes` accepts any origin for an installed lattice, places
the probes at the lattice point nearest it and keeps the remainder (within half a spacing on
each axis) as the cascade's fade, about which the hand-over band is measured, so a volume
that follows a camera scrolls with no step in any receiver's light and a game no longer
snaps origins. The cascades share the tier's ray budget (half to the finest, half of the
remainder to each coarser one, the last two alike, allocated coarsest to finest with the
spare carried), are allocated, traced and blended in three groups of passes so each hit
reads every layer as the last frame left it, and pause only together. Rejected: a band fixed
to the probes (a spacing's step at each scroll), a budget per cascade (the frame's cost
growing with their count) and a pause per cascade (one's hits take the others' light).
-  **D-167** (2026-12-08, #1039; *superseded by D-169*): introduced a Brixelizer-derived
  screen-space radiance probe stage over DDGI volumes at `DynamicGiQuality::Ultra` ; retired
  by D-169 after ray-mip lack and sparse per-probe ray budgets caused blotching on
  high-contrast emitters.
-  **D-168** (2026-12-08, #1042; *superseded by D-169 except decision (1)*):
  `probe_hit_light` draws one shadowed light per GI ray hit by luminance-weighted reservoir
  sampling (Chao 1982) over directional and clustered lights, returning `light / share` so
  dim lights among bright ones do not speckle DDGI volumes (retained across all
  `DynamicGiQuality` levels). Screen-probe tile sizing and filtering were retired with the
  stage in D-169.
- **D-169 — Retire the screen probes; `Ultra` is cascaded DDGI at 512 rays, sampled once a
visible pixel at XeGTAO's bent normal, its hits filtered by ray cones (RD-2, #1043,
2026-12-08; supersedes D-167 and D-168 but D-168 (1)).** Context: On `game-fps` 's benchmark
slice at 1920×1080, a lava trench of black basalt with thin veins at emission 12 flashed
blotches 16–32 pixels across under `Ultra` 's screen probes while the camera moved and
boiled at rest, where `High` showed neither. Three causes: the ray source held level 0 of
each image alone, so a probe ray whose cone covered square metres point-sampled the veins
and one ray in many returned tens of times the mean; the screen probes' share of the one
32,768-ray budget, about three rays a probe a frame, could not average that out within a
pixel's 32 frames; and they cost 5.5–8.5 ms and 73 MB a view while reflections, captures and
transparent surfaces still saw the volumes (S3D-5). D-167's own measurement showed that most
of `Ultra` 's saving over `High` came from not sampling the volumes at each overdrawn
fragment. Decision: (1) `stages::screen_probes` , its targets, its history entries (SP-1 to
SP-5), `DiagnosticTarget::ScreenProbeLight` and `ScreenProbeHistory` , its timing groups,
its G-buffer probe share and its Brixelizer GI notice are removed. (2)
`DynamicGiQuality::Ultra` is `High` 's cascaded volumes with up to `DDGI_MOST_RAYS` (512)
rays a probe and a budget of 65,536 a frame; `Off` , `Low` and `High` are unchanged. A
lattice whose ray results at 512 a probe would pass the device's largest 2D texture takes
the most it holds (`held_rays`), never fewer than the 256 `fits` admits, so every lattice
`High` accepts `Ultra` accepts. (3) Ray cones (Akenine-Möller et al., Ray Tracing Gems ch.
20, 2019): the ray source keeps two mip chains below each image's level 0, sRGB colour
filtered in linear light and linear data, by the rule of the texture's own chain (a BC7
image's stored levels serving both; a decoded RGBA8 image's chains copied from its GPU-built
texture, through padded staging rows where a level's row is not 256-byte aligned, since wgpu
30 on Metal misplaces some row copies); the image header grows from 3 to 6 words, up to 15
levels. A hit samples at the level of detail its cone's footprint over the binding's UV area
gives, filtered by the sampler's mipmap filter; `shade_ray_hit` takes the cone's spread,
sqrt(4π / rays) for a dynamic GI probe ray and 0 for a world reflection ray, which samples
level 0 exactly as before (world reflection spread superseded by D-212).
(4) Deferred resolve: where a view defers it
(`Effective::deferred_gi`: dynamic GI in effect, a volume in the scene,
`DisabledLayers::deferred_gi` clear), a lit opaque fragment that no bake, chart or
irradiance volume share lights and that is not moving leaves the volumes' sample and the
hemisphere fill out of lit colour, writes its diffuse and multiple-scattering response under
any coat to the ambient texel and negates its split code; a compute pass after ambient
occlusion (`stages::opaque::dynamic_gi`, `dynamic GI resolve` ) samples the volumes once a
visible such pixel into an `Rgba32Float` target of light and sky visibility
(`DiagnosticTarget::DynamicGiLight`), and completion multiplies it by the response, adds it
and occludes it as the ambient. `shade_lit` keeps its inline sample for the Basic tier,
probe captures, ray hits, transparent and moving surfaces; a planar reflection's view defers
as the camera's does, at the plain normal, since it runs no ambient occlusion. The light
target is 32-bit because half floats in both the target and the response gave the parity a
one-sided bias. (5) Bent normals: XeGTAO computes its bent normal
(`XE_GTAO_COMPUTE_BENT_NORMALS`, Jimenez et al. 2016 Algorithm 2), denoised and temporally
accumulated beside the visibility in world space, and the stage's output becomes
`Rgba32Float` , visibility in x and the bent normal in yzw (0 where none; the stand-in is
(1, 0, 0, 0)); the resolve samples the volumes at `normalize(mix(n, bent, 1 − visibility))`
(`occlusion_bent_normal`), and completion's occlusion of the result is unchanged. Departures
from #1043's text, each with its reason: (a) `Ultra` 's 512 rays are clamped per lattice
(`held_rays`) rather than fixed, since a lattice that fits at 256 can pass the largest
texture at 512; (b) the resolve's light is `Rgba32Float` , not half float, for the parity
above; (c) the emitter scenarios judge the light by what DDGI can resolve: in motion, the
departure from a static wide view of the same wall points, and against the f64 truth, the
lattice's parallax (the truth at the probes' plane against the wall's) as the bound, since a
probe lattice cannot hold the light a wall receives from a strip 0.25 m in front of it.
Trade-offs kept: the volumes resolve nothing within a probe spacing that the bent normal
does not, so a small emitter's pool of light or a wall's contact shadow are as wide as the
lattice and XeGTAO's screen-space horizon allow; a moving surface and every surface the
resolve does not reach sample inline at their fragments; an `Ultra` lattice large enough to
be clamped traces fewer rays than 512.
- **D-170 — `sgl-webgpu` hands the browser reused JS descriptors and the wasm memory itself
(AR-14, #1064, 2026-12-09; extends D-144).** Context: D-144 took Rust allocations out of the
backend's per-frame calls, but wasm-bindgen's generated glue still built a JS object for
every descriptor and dictionary, an array for every slice of handles, a typed-array view for
every byte slice, offset slice and label, and a closure and `arguments` object for every
`catch` binding: a few to a few dozen JS objects for each pass, buffer write, dynamic-offset
bind, encoder and submit, hundreds to thousands a frame for the browser's collector.
Upstream also asked the browser for a buffer's size and usage on every `write_buffer_with` ,
read an encoder's label back at `finish` , and allocated every staging buffer. Decision: (1)
those calls go through helpers in `ext_bindings.rs` , whose JavaScript is one `inline_js`
module, so `webgpu.rs` stays a near-verbatim port; a game serves wasm-bindgen's `snippets/`
with its module. (2) `writeBuffer` and dynamic-offset `setBindGroup` read the wasm memory in
place, the JS side reading `memory.buffer` at each call and replacing its whole-memory
`Uint32Array` when that buffer changes, so a grown memory's detached buffer is never passed;
a Rust-side cache keyed on the memory's page count was rejected, since growth from JS by
zero pages detaches the buffer without changing the count. (3) Render pass, compute pass,
command encoder and command buffer descriptors, eight colour attachments with their clear
colours, a depth-stencil attachment, timestamp writes and submit arrays of 0 to 8 command
buffers are made once per thread and refilled; every handle a helper stores is cleared as
the browser's call returns, so no template keeps a texture view, query set or command buffer
alive. More than 8 colour attachments take upstream's mapping, more than 8 command buffers
`with_js_slice` . (4) An unlabelled, untimed compute pass, an unlabelled encoder and its
`finish` pass no descriptor. (5) Labels cross as JS strings kept per thread, the last 128
matched by their text, not their address, which a formatted label can share with a freed
one. (6) `WebBuffer` keeps its size and usage, `WebCommandEncoder` its label, and `WebQueue`
up to four staging buffers, taken smallest-fit and returned on drop; wgpu's own boxing of
each custom-backend object stays, as wgpu's interface requires it. Evidence: the browser
lane's backend page (`examples/sgl-webgpu/examples/browser_backend.rs`) writes through
`write_buffer` and `write_buffer_with` and binds dynamic offsets in a compute pass, a render
pass and render bundles before and right after growing the memory by 16 MiB from JS, and
reads back the exact bytes, storage words and column colours; draws a 4x pass of two colour
attachments around an empty slot with resolve targets and depth-stencil, then a single
loaded target, with no validation error and the second target's texels unchanged by the
first's clear; and over five warmed frames of writes, labelled and unlabelled passes,
dynamic binds and a submit counts no typed-array `subarray` view and one reused, emptied
descriptor, submit array, write source and offsets view of each kind.
- **D-171 — Local-light soft shadows: full shadow decided at the capped penumbra's reach,
the fixed filter where the soft one cannot differ or the slot is small, and per-pixel lookup
values found once (RD-2, #1050, 2026-12-09; refines D-162).** Context: Intel Sponza with
`sponza-lamps.json` (22 shadowed point lamps of radius 0.07 m) spent 71.6 ms in
`opaque geometry + lighting` at 1280×720 with no shadow face redrawn. D-162's pre-check
returned full shadow only where every checked blocker lay at least 0.55 of the way to the
receiver (0.5 in D-162, 0.55 since 144522b9), because a nearer caster's penumbra passes the
search disc. Lamps sit in fixtures and beside pillars, so that test failed across whole
rooms and every fragment behind a wall ran the 16-tap search and up to 32 filter taps to
return 0. 144522b9 had meanwhile capped the penumbra at 2.25 times the light's radius at the
receiver (`local_soft_penumbra`), which bounds the filter whatever the caster's distance.
Decision: (1) Full shadow: where the pre-check's nine taps are dark, four more hardware taps
at the filter's reach (the cap, never below the fixed filter's radius), along the rotation's
axes, decide it; all dark, the filter returns 0. A cube's four are looked up each in its own
face, as its filter's taps are, and one in a face not drawn is lit; a spot's are clamped to
its face (`shadow_soft_reach_dark`). The blocker-ratio guard,
`SOFT_SHADOW_DARK_EARLY_OUT_RATIO` and `local_shadow_cube_safe_dark_tap` are deleted (RD-3).
(2) The fixed filter: a light whose reach lies within the fixed filter's radius takes
Castaño's kernel outright, where the soft filter could only return that kernel or clip it to
the pre-check's 0 or 1; and so does a light whose faces are at most 128 texels across
(`SOFT_SHADOW_LEAST_FACE_TEXELS`: the atlas's 128- and 64-texel slots at
`ShadowQuality::High` ), where the fixed filter's radius is already 2.9 cm a metre from the
light. (3) `LocalShadowPixel` holds what a pixel's lookups share (the atlas's size, the
kernels' border, the soft filter's turn, found only for a receiver that takes the soft
filter); `shade_lit` 's light loop finds it once and passes it through
`scene_light_sample_at` , and `scene_light_sample` remains for one light. (4)
`scene_light_sample` returns before any lookup for a light that reaches neither side, takes
the cookie before the shadow, so a light its cookie darkens wholly looks up none, and looks
up a shadow only above a radiance of 2⁻²⁴ (`LIGHT_SHADOW_LEAST_RADIANCE`), the light staying
unshadowed below it. Departures from #1050's text, each with its reason: (a) four taps do
not make the rule exact. A straight shadow edge they miss lies beyond 0.707 of the reach,
where at most 0.09 of the filter's disc is lit; simulated over the pixels' rotations with
the 16-tap disc the mean visibility loses at most 0.009 of the light, between 0.71 and 0.98
of the reach, and stays monotonic (eight taps would lose 0.0005 for four more taps on every
dark fragment). (b) The radiance threshold is 2⁻²⁴, not the suggested 1e-4: #947's
`a_receiver_offset_past_the_range_keeps_the_shadow_at_the_range` holds a shadow at a
radiance of 4.9e-7, and Godot's `HALF_FLT_MIN` gate (b130438 `scene_forward_lights_inc.glsl`
502, 812) compares attenuation, not radiance. At 2⁻²⁴ it reaches only about the last 0.02%
of a light's range (an intensity of 8 reaching 9 m) and measures nothing. (c) The penumbra
rule's threshold is the fixed filter's radius (1.86 texels at a shadow softness of 1), not
1.25 or 1.5 texels: the reach is never below that radius, so a smaller constant could not
fire at the default softness, and at that radius the rule changes nothing but the
pre-check's clipped pixels. (d) Godot b130438 has no `shadow_LOD` and neither it nor Wicked
Engine 4323a33 (`shadowHF.hlsli`) lowers a local light's filter by slot size or distance:
both rules of (2) and the rule of (1) are SGL's, beyond the engines (RD-2). Wicked samples a
light's mask after its shadow; the cookie's order is SGL's too. Trade-offs kept: the 0.009
of (a), and a lit sliver narrower than the four taps' spacing that lies beyond the search
disc can be missed, where the pre-check already could miss one inside it; a large light
(radius well above 0.1 m) in a 128- or 64-texel slot loses its penumbra's widening, and a
light that changes slot size changes filter with its resolution; fragments in a penumbra,
and lit ones, cost what they did.
- **D-172 — Post-effect reprojection computed once a frame with no
reprojected-depth pass (RD-2, #1057, 2026-12-09).** Context: DiligentFX's context drew a
render-size reprojected depth every TAA or Crystal frame that the TAA resolve and SSR's
temporal pass each read at one texel, TAA evaluated 18 jitter weights at every pixel though
the jitter is the frame's, every TAA-only frame copied SGL3D's motion to NDC in a pass, and
Crystal SSR recomputed per pixel or per step what its size and attributes fix. Decision: the
host composes the current-clip-to-previous-clip transform in double precision
(`FrameCameraAttribs`) and the passes reproject a texel's depth with it where they read it
(`ReprojectDepth`), keeping DFX-32's near-plane rule and DFX-64's texel centre; the
reprojected-depth pass, its target and `HALF_PRECISION_DEPTH` go. TAA takes a `motion_scale` so SGL3D binds its G-buffer
motion and its inputs pass writes only depth on frames without Crystal; Crystal's normal
carries its roughness in alpha, which is exact as the source is binary16. Crystal's mip
sizes, spatial weights and duplicate loads are hoisted (`sgl-post-fx` PROVENANCE DFX-70).
Results are unchanged within float rounding. Trade-offs kept: the depth hierarchy and tile
classification stay render passes under `PipelineCompiler` (AR-13) rather than gaining a
compute path for a merge; Crystal's ALU hoisting measured within noise on the M5, where its
passes are bound by memory traffic.
- **D-173 — sgl-2d: page-free flat quads, outlines baked beside their glyphs, partial
texture re-uploads, a one-pass unlit frame and shadow masks four to a pass (#1063,
2026-12-09).** Context: a UI frame alternated between the atlas page of the 1×1 white
texture (rects, borders) and the glyph page (labels), a draw call per change: a panel of
twelve bordered rows with outlined labels was 24 draws and 600 instances, 480 of them the
eight ring copies of each glyph's 1 px outline. Each new glyph premultiplied and uploaded
its whole 512×512 page. A frame with no lights still ran the scene MRT, accumulation,
composite and screen passes over six targets, and `S` shadowed lights took `2S + 1` passes
over one R8 mask rendered and read per light. Decision: (1) A sprite of a 1×1 opaque white
texture is drawn without sampling (`MODE_SOLID` in `sprite.wgsl` ) and, like a shape, joins
the current batch; a batch that has sampled no page takes the page of its first textured
sprite. `UiFrame::rect` and `border` are unchanged and pixel-identical; a single SDF ring
quad for `border` was rejected because a radius-0 shape is not the hard-edged strips (its
corner pixels and fractional positions antialias). (2) An opaque outline no wider than 4
target pixels on unrotated text is composited once, when the glyph is rasterized, into a
coverage cell beside the glyph's: the union `1 − Π(1 − aᵢ)` of the same ring copies, each
moved by the whole pixels `ceil(o − ½)` a copy lands at under 1:1 nearest sampling. The
glyph's quad draws it under the fill through `SpriteInstance::underlay` (a second sample of
the page); a glyph whose outline reaches an earlier glyph's ink box draws it as a quad of
its own before the line's fills, so fills still cover every outline: one quad a glyph, two
for those (three of the five in a 14 px `Label` ). Dropping the second quad was rejected:
the later glyph's outline would darken the edge of the earlier glyph's fill. Translucent,
wider and rotated outlines, and shadows, stay a quad per copy. The page stays white with
straight alpha coverage, so `TextRenderer::end_frame` 's contract and a page drawn as a
plain sprite are unchanged; fill and outline in two channels of one cell was rejected for
breaking both. (3) `TextRenderer::end_frame` copies only the page rect that gained glyphs,
and `SpritePass` keeps the straight-alpha pixels of a texture uploaded twice at one size (up
to 4 MiB) and from then on premultiplies and writes only the rect that differs. Storing
pages premultiplied, or passing the dirty rect, would need a new `Texture` field or upload
call in every game. (4) Under `LightingSpace::Gamma` , a frame with a white
`canvas_modulate` and no lights, or no world sprites, draws the world channel with the
screen pipeline and then the screen channel in one pass on the composited target, byte for
byte what the lit passes composite; the world and light targets are allocated by the first
lit frame. `Linear` keeps the lit passes: its half-float albedo is encoded by the composite.
(5) A light's shadow mask is one channel of a layer of an `Rgba8Unorm` array, written
through a pipeline whose write mask is that channel; a layer's four masks render in one pass
and every light accumulates in one pass (`⌈S / 4⌉ + 1` passes; eight lights 17 → 3). The
array grows a layer when a frame first has more than four shadowed lights. Occluder bounding
boxes are computed once a frame instead of once a light. Trade-offs kept: the shadow masks
take 4 bytes a pixel per four shadowed lights where the shared mask took 1; a baked glyph
takes two cells, each larger than the glyph by the outline's margin, and a second quad where
glyphs touch; on the lit world channel a baked outline writes its coverage to the light mask
once, where nine stacked quads summed theirs, so an outline's antialiased edge takes a
little less light than it did (`a_baked_outline_takes_light_by_its_coverage`); a re-uploaded
texture costs a CPU copy and a comparison per upload; a page's first rewrite is still whole.
- **D-174 — The transparent stage draws a target in one pass, builds the transmission copy's
mips in one compute pass, and copies, orders and uploads only what a frame needs (AR-12,
AR-14, #1060, 2026-12-09).** Context: the stage drew onto a target in four render passes
with the same attachments and depth (masked sprites' colour, blended surfaces and sprites,
glow, mist); built the transmission copy in a render pass a level, eleven at 1920×1080;
copied the whole frame for any heat plume; sorted and uploaded the mist in every frame and
evaluated twelve lattice hashes a mist pixel; listed a sprite batch kept its size on screen
(`SpriteSizing::Fixed`) in every view; and keyed a view's sprite orders on its eye and
facing bit for bit, so a camera recomputed every frame re-sorted them for a change in the
last bit. Decision: (1) One pass a target draws masked sprites' colour, blended surfaces and
sprites, glow and mist, in that order (`stages::transparent::begin`); where the draw copies
the composed frame for transmission, masked sprites' colour has a pass of its own before the
copy, as before. Both are timing group `transparent` ; group `blended` is gone and `sprites`
now holds masked sprites' depth alone. (2) The copy's first level stays one render pass
through `finite_scene_color` , and one compute pass builds every further level: a dispatch
samples the level above its first level at texel centres and reduces that tile in workgroup
memory, as AMD's single-pass downsampler does, writing up to four levels (WebGPU's four
storage textures a stage). A level joins the dispatch of the level above only where that
level's sides are both even: there the 2×2 mean is three.js's bilinear tap exactly and no
tap crosses a tile, so every level holds what three.js's filter gives it, to binary16's
rounding (a joined level is reduced from the tile before it is rounded, not from the stored
level); an odd side starts a dispatch that samples. 1920×1080 takes seven dispatches for ten
levels, a power-of-two frame one for every four. Each binding a dispatch does not write has
a 1×1 stand-in of its own, since WebGPU refuses a dispatch that binds one writable texture
twice. (3) Heat copies the rectangle its plumes read and scissors its draw to the one they
cover (`heat::reach`): the triangles' bounds on the frame, a pixel wider, grown for the copy
by the largest displacement times weight and a texel for the bilinear tap; a triangle with a
vertex at or behind the eye takes the whole frame, and a frame whose heat reaches no pixel
copies and draws nothing. The copy covers every texel a fragment can read, so the shader
needs no clamp. (4) Mist is culled by the sphere about each billboard against the view's
unjittered clip volume widened a pixel, keeps its index in the scene's list for its noise
(#981), and is ordered and uploaded only when the positions, the billboards' size or the
view changed; its buffer grows by powers of two. Its noise is a 512² R8 table of the same
MaterialX gradient noise, 32 lattice cells a side (the finest octave spans 30.1 of a
billboard) at 16 texels a cell, read bilinearly. (5) A batch kept its size on screen is
listed where the box of its sprites' positions, widened in NDC by the most the view can size
them (`view::sprites::fixed_seen`), meets the view; a projection that is not a plain
perspective or orthographic one lists it, as before. (6) A view's sprite and mist orders are
kept while its eye, axes and projection are within four units in the last place of where
they were when ordered (`stages::transparent::steady`); compared with the values at the last
sort, so drift cannot accumulate. Departures from #1060's text, each for what the code and
upstream showed: the mist's noise is 2D gradient noise of twelve hashes a pixel, not 3D
value noise of twenty-four, so the table is that 2D noise, not a 32³ value-noise volume,
which would have changed the look; the copy's filter is three.js's bilinear tap at texel
centres, with no 3×3 tent to preserve; Rgba16Float storage is write-only in WebGPU, so a
dispatch samples the level above and never reads what it writes. The volume layers are not
depth-gated: D-116 removed their test against the opaque depth four days earlier, the layer
is each pass's only depth attachment, so no hardware test is available, and the passes run
no fragment shading to skip. Trade-offs kept: on the M5 the pass timer reads the copy 0.04
ms dearer than eleven small render passes, below what the frame's time resolves; the change
is taken for the passes it removes. The mist's table departs from the evaluated noise by at
most 0.010 of its range of -1 to 1 (measured over 200,000 points; 0.036 at 8 texels a cell).
An order kept under (6) departs from an exact one only between quads whose depths lie within
that rounding.
- **D-175 — Post without a bloom composite pass or target, SMAA's blend to the output, and
motion blur's and depth of field's tiles reduced in one pass each (RD-2, #1059, 2026-12-09;
refines D-117 and D-143).** Context: at 1920×1080 the post chain after the temporal resolve
ran passes and held targets that only moved a picture from one target to the next. Bloom's
composite read the scene and the chain's mip 0 and wrote their mix to a scene-size RGBA16F
target (16.6 MB) that the tone map then read once. SMAA's blend wrote its own scene-size
target, which a copy then moved to the output with its dither, also where the scene was
already the output's size. Wicked's motion blur and depth of field each reduce their tiles
in a horizontal pass to a target of the tile columns' rows and a vertical pass from it. An
`*Srgb` output's dither encoded, added the noise and decoded, two powers a channel a pixel;
auto exposure took two `exp2` of uniforms at every metered pixel; and motion blur's ordered
dither indexed a 64-entry private array. Decision: (1) Bloom's composite pass and target are
deleted. The tone map, and local exposure's build where it runs, take the chain's mip 0
through the composite's own 3×3 tent and blend as they read the scene (`bloom_tent.wgsl`,
`hdr_scene` ); bloom's settings uniform is written when it changes. (2) Where SMAA runs, the
scene is at the output's size and neither sharpening nor a diagnostics capture follows, its
blend writes the output through the tone map's own transfer and dither (`blend_direct`,
`dither.wgsl` , `smaa::Destination::Output` ); its scene-size target is not made then, and
is dropped when a frame stops needing it. (3) An attachment that encodes sRGB itself is
written linear colour moved by the dither times the encoding's slope there (`srgb_step`),
one power a channel: the same dither exactly in the linear toe and within a hundredth of an
8-bit code above it. (4) Colour grading whose sections are all neutral, the default, skips
its arithmetic (`ColorGradingUniform::neutral`); auto exposure's two powers are found once a
frame on the CPU; local exposure's Gaussian weights are constants and its build walk takes
no division. (5) Motion blur's and depth of field's tile passes are one compute pass each, a
workgroup a tile of 32 threads, a tile row each, reduced through workgroup atomics on the
bits of non-negative floats (`motionblur_tileMaxVelocity`, `dof_tiles` ); both tile-column
targets and their passes are deleted. Motion blur's spread is carried from each row's
longest velocity to the tile's once, where the vertical pass carried it across the rows in
turn: still a bound on the tile's velocities about its longest. (6) Depth of field's presort
is the background weight alone in RGBA8Unorm, and a pixel's circle of confusion rides in the
prefilter's alpha, from which the gather finds a tap's alpha and both weights; an early-exit
pixel's radius is `DOF_NO_TAP` , weighing nothing as Wicked's cleared presort does. (7)
Motion blur's 8×8 Bayer value comes from the pixel's bits, equal to the table's 64 entries,
and its passes take each texture's size once. Trade-offs kept: `tone map` now carries the
composite's nine taps, so its group reads higher while the frame is cheaper; a frame that
turns sharpening on or captures with SMAA makes SMAA's target again that frame; the
presort's weight has 8 bits where it had 11; and the tile spread is the two-level bound of
(5), never smaller than the motion it must cover.
- **D-176 — The fused opaque form is a depth prepass, then the fused pass at `Equal` ; the
sky is drawn last; occlusion culling and contact shadows keep the fused form (RD-2, #1051,
2026-12-09).** Context: the fused pass shaded every fragment it drew, so scenes of heavy
overdraw paid full material and lighting cost for hidden surfaces (Intel Sponza with its
lamps spent about 50 ms in it at 1920×1080). Occlusion culling and contact shadows, which
read the depth alone, forced the two-pass form, which evaluates each material twice. A
separate pass drew the sky over the whole screen before the geometry. Decision: where
ray-traced shadows do not run, the opaque stage draws a depth prepass with no colour target
(`depth_vs`: an opaque material's position alone; a masked one's cut-out discarded), then
the fused pass tested `Equal` without depth writes, as Godot b130438's colour pass follows
its prepass (`scene_shader_forward_clustered.cpp` 451–457) and Wicked 4323a33's main pass
its (`wiRenderer.cpp` 2055, 2495–2496). Both passes place a vertex by the same functions
(`object_world_point` and `scene_raster_clip` ) with an `@invariant` position. Occlusion
culling and contact shadows run between the depth parts and the lit pass in either form.
Either form's last pass draws the sky after the surfaces, at `Equal` to the cleared far
depth, as Bevy 9d12036 draws its skybox last (`main_opaque_pass_3d_node.rs` 99–108); the
sky's own pass goes. Ray-traced shadows keep the two-pass form, since their stage reads the
G-buffer's normals and F0 before lighting. Not taken: a full-screen deferred lighting
resolve for ray-traced shadows. The G-buffer holds no base colour or the KHR lobes'
parameters (sheen, transmission, iridescence, a game's surface function), so a resolve would
need a wider G-buffer or would drop S3D-5's lobes; the two-pass lighting pass shades each
pixel once at `Equal` already. The material target stays at its precision (DFX-62), and the
source identity is still written, since the reflection stages read it.
- **D-177 — Dynamic GI ray results hold the frame's rays only, listed in the claim's order;
probe hits find their lights in a world grid (RD-2, AR-12, AR-14, #1055, 2026-12-09; amends
D-169 (2), keeps D-85).** Context: each volume's ray results held a slot for every ray each
probe could trace, `count × (max_rays + 4)` texels of 16 bytes, though a frame traces at
most its budget: 34 MB at `High` and 68 MB at `Ultra` on an 8,192-probe lattice, and on
Apple's 16,384-texel textures D-169 clamped `Ultra` to fewer than 512 rays past about 65,000
probes (`held_rays`: 323 at 102,600). The list placed each probe's rays by atomics in GPU
order, which D-85's word-for-word determinism tests could not hold once the results followed
it. Every probe hit's lights and decals came from one list of all that reach the volumes'
box. Each volume ran its allocation, trace and blends in passes of their own, with copies
between them carrying the counts and the budget a coarser cascade left. Decision: (1) The
ray list and results hold the frame's rays one after another,
`min(count × (max_rays + 4), budget)` texels, and each probe that traces is listed with
where its rays start (`DdgiTracedProbe`); the trace stores a ray's result at its list
position, bounded by the allocation's ray count, and seeds its directions by probe and ray
(`ddgi_ray_seed`), not by position. `held_rays` is removed: `Ultra` takes 512 on every
lattice that `fits` , which now checks only the probe texture, the history's binding and
32-bit ray indices. (2) Placement is deterministic: `claim` , which already grants in a
fixed order, also sums each block's listed rays and probes; `list` scans them in the same
claim order and writes the traced probes, and `list_rays` , a workgroup of 32 lanes per
traced probe as the old allocation wrote a probe's rays, lists each one's rays. (3) A
stack-wide ledger of five words carries the budget a cascade leaves to the next finer one,
replacing the uniform copies; the allocations of every cascade, coarsest first, share one
compute pass, the traces another and the blends a third, in the timing groups
`dynamic GI allocation` , `rays` and `blend` . A paused cascade's trace and blends already
dispatch no workgroups indirectly; its pause is decided on the GPU, so skipping it on the
CPU would need a readback. (4) `Clusters::grid` lists probe hits' lights and decals in a
world-space grid of at most 2,048 cubic cells over the box about the cascades (Godot SDFGI's
cascades bin their lights in world space, practice only), each cell holding the lights whose
range reaches it and the decals whose box overlaps it by a separating-axis test (Gottschalk,
Lin and Manocha 1996; Ericson 4.4.1), its box grown by a thousandth of its side so the
shader's rounding at a face misses none; a point outside the cells takes one more cluster of
all that reach the box, what every hit took before. `ClusterGrid.orthographic` becomes
`kind` (perspective, orthographic, world); the lookup is O(1), and the header and lists
upload in one write. (5) `shade_ray_hit` derives a probe hit's reflectance once for its
shading and its sampled light; `surface_direct_diffuse` evaluates a diffuse-only light's
lobes alone, equal bit for bit to `surface_direct_light` at specular 0 (asserted over
rectangle and point lights, coats, sheens, occlusion and both sides of a transmitting
surface). (6) `update_depth` skips a ray whose cosine to the texel is at or below 0.865,
where its weight `cos⁶⁴` is under 9.3e-5 (the exact 1e-4 is 0.86596), about 93% of a probe's
rays, and raises the cosine to the 64th by six squarings. Departures from #1055's text, each
with its reason: (a) the results are compacted but the list is not removed: the trace and
the blends read a ray's probe, index and fixed cycle from it. (b) A second deterministic
prefix sum, not the atomic order, places the rays, so D-85's tests compare the results word
for word. Writing each block's rays from its scan's workgroup, by a binary search of the
scan, was tried, alone and in slices of 4,096 rays a workgroup: neither beat a workgroup a
probe over the stage, and the slices' 33 workgroups a block cost the allocation 0.128 ms at
8,192 probes against 0.087. (c) Paused cascades are skipped by their zero indirect
dispatches, as above. Trade-offs kept: deterministic placement costs the stage up to 0.04 ms
a cascade a frame (8,192 probes at `High` ), also while it is paused, for the memory and
`Ultra` 's rays above; a probe hit outside the cascades' box keeps one list for all of space
beyond it.
- **D-178 — Source completion samples the deferred dynamic GI light; the sample weighs every
probe before it fetches; ambient occlusion keeps visibility and bent normal in one word
(RD-2, AR-2, AR-9, AR-14, #1054, 2026-12-09; amends D-169 (4) and (5)).** Context: D-169's
`dynamic GI resolve` read the depth, lit colour, normals, anisotropy and ambient visibility
and unprojected each pixel, wrote an `Rgba32Float` light, and completion then read the same
five targets, unprojected again and read the light: 2.07 ms and 16 B/px at 1920×1080 in
Intel Sponza's atrium. The sample fetched every probe's irradiance before crushing its
weight, and encoded the normal's octahedral texel position once a probe. Ambient occlusion's
history kept the visibility and bent normal as `Rgba32Float` twice (32 B/px) though the main
pass gives 8 bits of each, and its working and bent targets were full width though the
checkerboard writes half: 56 B/px. Decision: (1) `stages::opaque::dynamic_gi` is removed.
Completion's `main` computes the light in registers where `gbuffer_deferred` marks the pixel
(`source_deferred_light`), from what it already loads, at the bent normal, and multiplies it
by the response as before (`gbuffer_deferred_ambient`). Its program composes one of two
providers, `source_gi.wgsl` (group 1: the frame uniform, the dynamic GI probes and the baked
sampler, under `Effective::deferred_gi` ) or `source_gi_none.wgsl` , so a view that defers
nothing binds none. Composition reads the deferred pixels' exact sky visibility from an
`R32Float` target `main` writes only while a method's result is composed;
`DiagnosticTarget::DynamicGiLight` is an `Rgba32Float` target `main` writes only under
`Diagnostics::capture_dynamic_gi_light` , as Post keeps `capture_tone_target` ; otherwise
both are 1×1 stand-ins. The environment map and sampler keep group 0's names so
`frame_ambient` reads them. (2) `ddgi_cascade_light` finds every probe's weight in one loop,
with one `inverseSqrt` for the probe's direction and distance and the normal's octahedral
texel offset hoisted (`ddgi_probe_oct_texels`), then fetches irradiance in a second loop
only for probes whose weight is above 10⁻⁵ of the cell's total. `ddgi_probe_stored` 's wrap
is a `select` . `frame_ambient` is skipped where the cascades take the whole share. (3)
Ambient occlusion's output and history visibility is one `R32Uint` word
(`shading/ambient_visibility.wgsl`): 16-bit unorm visibility, and the bent normal octahedral
in 8-bit snorms (`octahedral.wgsl`, moved out of `gbuffer.wgsl` ), x = −128 marking none;
`diagnostics::ambient_visibility` decodes it. The bent normal blends by `max(1/count, 1/8)`
(AO-12). Under the checkerboard the working and bent targets are half width. A view that
does not defer its dynamic GI sample compiles the main and temporal passes without bent
normals (`BENT_NORMALS`) and binds a 1×1 stand-in. Departures from #1054's text, each with
its reason: (a) the probe skip is relative, 10⁻⁵ of the cell's total weight, not an absolute
10⁻⁵, so a cell whose probes are all faint keeps them, and the skipped share is bounded
against what the cell gives. (b) The cascade fade band is not narrowed: its width trades a
visible handover for cost and is the owner's to judge; cascades still switch
deterministically and the emitter scenario's swing stays 0. (c) The issue's 12-bit
visibility and 10+10-bit normal was tried: a 1/32 blend of the last half of an 8-bit step
rounds to nothing at 12 or 14 bits, so the history follows a one-step change late
(`a_still_receiver_follows_one_step_of_visibility_at_the_accumulations_rate`), and the
visibility keeps 16 bits. The normal's 8 bits turn it by under 0.95° (dot ≥ 0.99986, within
the issue's 0.99915), and the floor on its blend keeps its running mean from stalling up to
sixteen steps short. (d) Bent normals are skipped whenever the view does not defer the
sample, not also when the `AmbientOcclusion` diagnostic is requested: nothing requests a
diagnostic target before the frame, and a capture flag for a bent normal no reader uses
would be machinery; the target's documentation says the bent normal is none there. (e) `Low`
, which runs at full rate, takes 32 B/px with bent normals, over the issue's 28: its working
word already uses 18 of its 32 bits, and the history's state word all of its own. (f) The
anisotropy load is not skipped where the cascades take the whole share: completion reads
anisotropy for the specular at every lit pixel, so the light reuses that load. Trade-offs
kept: a `Low` bent normal averages over about eight frames rather than 32; ambient
occlusion's octahedral decode and encode cost about 0.04 ms at 1920×1080 for half its
memory.
- **D-179 — The fog runs after the opaque stage and bounds its froxel columns by the opaque
depth; slice spacing without `pow` ; the sky's atlas follows the sky, not the view's history
(RD-2, AR-12, AR-14, #1058, 2026-12-09; refines D-62).** Context: the fog stage ran before
the opaque stage, Godot's order, and injected, filtered and integrated every froxel (1.04
million at `FogQuality::High` on a 16:9 frame), those behind opaque surfaces included, which
no pixel reads. Its slices were spaced by `pow(unit, detail_spread)` through a uniform that
was always 2, and Henyey–Greenstein took `pow(d, 1.5)` . Under hardware ray-traced shadows
any fog kept the cascades drawn, also where the directional light's `fog_energy` left it out
of the medium. And the sky's environment atlas ran its whole 16-step cycle in every frame
that restarted the view's history: a resize, a cut, a frame after another scene's. Decision:
(1) Volumetric fog is Frame item 6, next after Opaque. No opaque pass samples the volume
(source completion fogs the opaque surfaces and the sky) and every later draw is
depth-tested against the opaque depth, so a pixel reads no slice deeper than its opaque
surface. `bound_columns` gives each froxel column the most slices a pixel under it reads:
through the slice of its farthest opaque depth and `FOG_GUARD_SLICES` (2) more, the slice a
sample there blends with and one for rounding; and every slice where a pixel shows the sky
(reversed-Z 0), lies at or beyond the fog's length, or has no finite depth in front of the
camera. It reads the depth target itself, which every frame has (the depth pyramid exists
only under occlusion culling), and unprojects through the inverse of the view's raster
projection, so a reflected view's oblique clip is followed. `spread_bounds` widens the
bounds to their readers: the integration to a column's eight neighbours (a sample blends
across columns), the injection and the filter to five columns with the filter and two
without (three for the filter's taps, one for the neighbour read, one for a moving camera's
history taps). Past its bound the injection stores an empty froxel, the filter leaves it and
the integration holds its last value. Both passes run at the head of the injection's compute
pass; their loops are capped (AR-12: `FOG_COLUMN_PIXELS` 256 a side, a wider column read
whole, and `FOG_BOUND_REACH` 5), and their textures (three R32Uint of the volume's columns,
under 0.2 MB at High) and bind groups are made once (AR-14). (2) A froxel's history is taken
only where the frame that wrote it lit every froxel the sample touches (`fog_history_holds`,
the register's V-10), so uncovered medium takes the frame's light at once. (3)
`fog_slice_depth` is `length × unit²` and `fog_slice_unit` its square root; `FogLayout`
loses `inverse_detail_spread` and `FroxelVolume` its `detail_spread` ; the phase function
takes `d × sqrt(d)` . (4) Beside traced shadows the cascades are drawn for the fog only
while the directional slot's light's `fog_energy` is above `stages::fog::ENERGY_CUTOFF` , at
which the injection leaves a light out, shadow lookup and all (`effective::shadow_maps`,
`MapReaders::fog_cascades` ). (5) The atlas is the world's sky: `AtlasCycle::plan` runs the
whole cycle on a new atlas and where the game cuts the camera (`FrameInput::camera_cut`)
while the atlas is behind the sky, a cycle under way or the sky-view table computed in that
frame; a cut whose frame was not finished is the next frame's. A resize and every other
restart of the view's history leave the cycle alone (the register's X-5). Departures from
#1058's text, each with its reason: (a) the issue cites Hillaire 2015, Wicked Engine, Godot
and Bevy for the depth bound; all four fill their whole volume. Unreal's volumetric fog
(`r.VolumetricFog.ConservativeDepth`) is the practice followed, from its documentation
alone; the bounds are SGL3D's own on Godot's volume, and no code is ported. (b) `inject`
does not evaluate density before its history fetch: with `temporal_blend` 0 it already
fetches none, and an empty froxel's history must still fade (V-7), so there is no fetch to
skip. (c) The cascades' cutoff is the injection's 0.001, not 0: a light at or below it is
not sampled, so its cascades are not read. (d) A cut in a frame whose sky-view table was
computed runs the whole cycle however small the change: nothing tells a sky that drifts
across a cut from one that jumps with it without a tuned threshold, and a cut to a new sky
must not show the old one for 16 frames (`scenario_sky`). A game whose sun moves every frame
so still pays the cycle at its cuts; a cut under a still sky and every resize pay nothing.
(e) The issue's measurement scenes, the `volumes` and `streaming` examples, run no fog pass;
the Bistro daylight fixture and `planar_reflections --fog` are measured instead. Trade-offs
kept: a view whose columns all hold sky pays the bounds for nothing; a froxel just uncovered
shows one jitter position's light for a frame before the history smooths it (V-10); on Metal
the fog's timing groups read near zero while its passes overlap the opaque stage's, so its
cost shows in the frame's total alone; and the bounds follow the opaque depth, so a draw
that fogged a point behind it, of which there is none, would read the column's last lit
slice.
- **D-180 — Camera geometry stays pulled; a cascade draws static meshes' casters indexed at
any number of instances, batching equal cluster ranges; a quaternion vertex frame; a
fragment of 132 bytes (RD-2, AR-14, #1052, 2026-12-09; amends D-163).** Context: #1052 asked
for hardware-indexed camera draws where nothing reads the primitive index, an end to D-163's
all-or-nothing indexed cascade list (at most 64 capture-visible instances and 8,192 cluster
groups, else none of it), a vertex frame without trigonometry, and a fragment smaller than
its 184 bytes. Decision: (1) The camera stays pulled. An indexed camera pass takes
derivatives, which an indexed draw makes nondeterministic on Apple GPUs in its first frames
(#354, `GeometryPass::pulled` ), and FSR's history keeps the difference. A GPU-built indexed
form would also need either a command a section or a compacted index buffer: wgpu 30's Metal
backend issues `draw_indexed_indirect` one call a command and does nothing for
`multi_draw_indexed_indirect_count` , WebGPU has no multi-draw, and compaction is the 36–39
MB a view #192 refused, whose prototype cost Bistro's cull 1.87 ms (D-163). Bucketing the
pulled sets by fill stays refused on #192's measurement (about 0.01 ms). (2) Cascades
partition their casters instead of choosing one list: a static instance's mesh of more than
one section whose sections do not all pair (`Mesh::indexed_caster`) is an indexed caster,
flagged on its candidate (`CANDIDATE_INDEXED_CASTER`), which a cascade's instance cull
leaves (`CULL_INDEXED_CASTERS`) and its CPU-built list draws from its 16 m clusters in the
same pass; the scene indexes the instances that hold one (`Candidates::indexed_casters`), so
the list walks those alone, instances that draw the same cluster range merge into one
instanced `draw_indexed` , and each set counts the candidates a cascade's cull may take, so
a cascade skips a set of indexed casters alone. A single-section or fully paired mesh stays
on the GPU-built list, which draws it for about a draw call's cost, as do moving and
deforming instances, whose cluster bounds are unposed. The two caps, the fallback, and the
list's moving, deforming and unclustered branches are deleted. GPU-emitted indexed indirect
draws for cascades are refused for (1)'s reasons: a command a mesh instance is a Metal call
each. (3) The vertex frame is a smallest-three unit quaternion in the same 48 bits: three
15-bit components within ±1/√2, the largest's index and the handedness, decoded with one
square root and Filament's `toTangentFrame` products (ef1a133 `shaders/src/common_math.glsl`
159–174), replacing Godot's octahedral axis and 16-bit angle; the round trip over 76,912
frames, ties between components among them, keeps the normal within 0.0059° and the tangent
within 0.0058°. An object record's `OBJECT_MIRRORED` , written with its pose, gives a vertex
its mirroring, and the cofactor normal is computed once a vertex, the tangent taking it. (4)
The fragment carries 132 bytes without a game's shader and 164 with one: the clip positions
as x, y and w, all the motion reads, so still content keeps exactly zero motion (M-20); the
lightmap chart as its flat source word, whose bounds a fragment reads only where the
irradiance atlas lights it; a game's `custom` and instance data only in a game's shader's
programs (`shader_inputs_bound.wgsl`); and the lightmap UV and chart only where the frame
bakes lighting into the irradiance atlas for a static instance. Dropping a clip or deriving
motion from the interpolated world point is refused: either breaks M-20's exact zero. No
program or pipeline variant is added, so the compile tests keep their count.
- **D-181 — World-space rays denoise over a tile list; composition stops at pixels without a
traced lobe; Velvet's chains each run in one pass and its blur chain stops at the levels its
mip level reaches; reflected views take `FogQuality::Low` below `Full` (RD-2, AR-12, AR-14,
#1056, 2026-12-09; supersedes the full-grid denoise decision taken on #223).** Context:
#1056 found reflection overhead in passes that ran over every pixel whatever it held: the
world-space denoiser's three passes over the whole grid in frames that list no ray;
screen-space composition unprojecting, loading and fogging sky, unlit and rough pixels
before finding nothing to add; the probe cull rebuilding each tile's frustum in every thread
and linearizing depth through a 4×4 inverse; Velvet's hi-z and roughness filter as one
compute pass a level, a blur chain to the last level its mip level never reaches, and a 4×4
linearize in its trace; reflected views fogging a picture of half the viewer's side or less
with the viewer's froxel volume. Decision: (1) The classification lists the denoiser's
tiles, as FidelityFX SSSR's `ClassifyTiles` does (`StoreDenoiserTile`): a tile is 8×8
tracing texels, 16×16 pixels, over the full frame; each classification workgroup flags its
tile where it lists a ray; `world_prepare_tiles` , a thread a tile in the same pass, lists
every tile within a tile of a flagged one (the passes read their neighbours), and apart,
marked to retire, each tile whose outputs still hold an earlier frame's work by a per-tile
record of what they hold; `world_prepare_rays` turns the count into the resolve's and
temporal pass's indirect arguments (a workgroup a tile) and the upsample's (four), in rows
of 64, and marks the list's end through its last row (a loop of at most a row, AR-12). The
three passes dispatch indirectly over it; a retiring tile's outputs are cleared, depth 0,
which disocclusion rejects (history register R-32). A frame or region with no world-space
ray dispatches no denoising. The classification dispatches over the tile grid, which covers
an odd side's last pixel column. The resolve variance target is R32Float, not Rgba16Float.
The frame's ray and resolve Sobol offsets and jitter are computed once on the CPU
(`view::sequence::sobol2`, shared with the ray-traced shadows) and carried in `WorldParams`
. The upsample skips its centre tap's duplicate read. (2) Screen-space composition
(`compose_screen_space`) discards a pixel that shows the sky, is unlit or whose traced lobe
the method does not trace, before it unprojects, loads or fogs, and reads probes and the
environment only where the fallback keeps a share; source completion's main entry is
unchanged (D-178). The probe cull builds each 8×8 tile's planes, box and depth range once a
workgroup, in workgroup memory, and linearizes depth with two products and a division from
the unclipped projection (`CullingCamera::depth`). (3) Velvet's hi-z chain and roughness
filter each record their levels as dispatches of one compute pass; the hierarchy keeps every
level for the trace, which reads its level count from the texture, while the blur chain and
history stop at `reachable_mips` , the most levels Godot's mip-level formula reaches below
the roughness cutoff (6 of 11 at 1920×1080); the half-resolution resolve stores nothing at
the sky and past the cutoff before its reads; the trace linearizes with the inverse
projection's z and w rows. The shared temporal reprojection hands the history colour its
luminance was judged by to `temporal_previous_color` instead of sampling it again, and its
vicinity search skips the candidate it has already tested. (4) A reflected view below
`PlanarReflections::Full` takes `FogQuality::Low` , as it takes `ShadowQuality::Low` : the
froxels across a volume do not shrink with the picture, so a quarter- or half-side picture
paid the viewer's whole volume. Departures from #1056's text, each with its reason: (a) No
single-pass SPD hi-z. Godot's hi-z gives a texel of an odd-sized parent its three-texel
footprint, which the trace's `screen_size >> level` cells assume, so a tile-local reduction
needs halos from neighbouring workgroups, and WebGPU has no device-scope coherence for SPD's
last-workgroup tail; the chains are one compute pass each instead, so no dispatch binds two
levels of one texture as storage and #1060's stand-in views are not needed. Mip 0's copy
stays: the trace walks level 0 of the same texture. (b) The mip level stays R32Float and the
world temporal variance Rgba16Float: R8Unorm, R16Float and Rg16Float are not WebGPU core
storage formats, and Rg32Float is the same 8 bytes. (c) Velvet's temporal pass keeps its
texture reads: a 10×10 workgroup cache of the current colours made the pass 0.43 → 0.61 ms
on the water example, the M5's texture cache already serving the nine reads. (d) No
`textureGather` for the depth history: an R32Float texture gathers only through a
non-filtering sampler in an explicit layout, which the pass's automatic layout does not
give, and the duplicate read it would save is gone with (3)'s skip. (e) The inputs pass
keeps every pixel: sky and rough texels' normal and roughness feed the resolve's weights.
The full-resolution resolve already loads once and stores zero at the sky and past the
cutoff. (f) Reflected views share no sky tables: the sky-view table is the mirrored eye's,
the tables are recomputed only when their inputs change, and the environment's refresh runs
a step a frame, so sharing would move ownership for nothing measurable. No static cascade
cache exists to take below `Full` ; reflected views keep `ShadowQuality::Low` 's maps.
Trade-offs kept: a tile whose rays return restarts its history (R-32) where the whole-grid
passes continued over 1e-5; a region within a tile of a ray is denoised whole; the tile
record costs 8 bytes a tile and the list 4 bytes a tile and a row; a quarter- or half-side
planar picture's fog resolves coarser shafts.
- **D-182 — A frame's scene upkeep follows what changed: coalesced record uploads, active
instances, one deform dispatch, no steady-state allocations in the remaining paths, and a
pyramid stand-in per writable binding (AR-12, AR-13, AR-14, #1061, #1067, 2026-12-09).**
Context: #1061 found per-frame costs that grew with the scene rather than with what changed
(every instance, material and parameter block walked twice a frame; a `write_buffer` per
edited instance record, two for a settled rig; two hashed model-BLAS lookups a traced
instance; a local shadow face's draw list walking every instance; a deform dispatch, bind
and barrier per mesh), and steady-state allocations left after D-144 and D-174: each
hardware-traced deforming character's BLAS build collected new lists every frame, a local
shadow eviction collected the evicted lights, and WebGPU FSR pushed and popped an error
scope every frame. #1067: occlusion culling on a view whose pyramid has fewer levels than a
pass writes bound one 1×1 stand-in to every missing level, so one bind group held several
writable views of one texture, which WebGPU refuses. Decision: (1) Object records and shader
data live in a CPU mirror with a dirty list; the frame's prepare (and a probe capture before
it encodes) uploads the dirty ones in runs, records closer than `UPLOAD_GAP` (16) apart in
one write, as `RayInstances` already uploads its entries; the candidates' mirror uses the
same gap. Gaps cost bandwidth where edits are scattered among still records:
`instances --churn 50` uploads 1.2 MB a frame instead of 0.4 MB in 20 writes instead of
1,139, which the frame's CPU time favours. (2) Instances keep an active list: an instance
joins it when edited and leaves it at a finished frame once settled (nothing stale, nothing
rendered uncommitted, its shader data and drawn pose as submitted, its deformation's slots
written), so prepare and finish walk the active ones alone; history semantics M-5, M-9,
M-23, S-30 and S-32 are unchanged, since a settled instance's commit changes nothing.
Instances also keep the moving ones in index order and each model's in index order: local
shadow faces walk the light's reach and the moving list, and named surfaces (screens,
mirrors) the instances of models whose material names one, sorted into the order a full walk
met them. Materials prepare and commit only parameter blocks that changed since they
settled, and sync vertex-frame flags only for materials whose meshes changed. The portable
static BVH is rebuilt on a revision of static edits and of the TLAS's held entries,
replacing a scan of coverage. (3) Model BLASes are indexed by their model's slot. Rewriting
only changed TLAS instances is not done: wgpu-core 30 reads every instance on each TLAS
build whatever changed (`lowest_unmodified` is passed through and unused), so it would save
nothing. (4) The deform stage packs the frame's mesh records with their first workgroups
into one storage list and dispatches once (two dimensions past 65,535 workgroups); an
invocation finds its record by a binary search capped at `DEFORM_SEARCH_STEPS` (32, past any
`u32` count). (5) BLAS builds keep their size, start and geometry-descriptor lists and their
entry list between frames, reusing the allocations of borrowed descriptors through an
in-place collect; local shadow eviction frees in `retain` ; WebGPU FSR pushes an error scope
only at creation and on its first dispatch, later failures reaching `fsr_error` through the
job's error, while native keeps a scope every frame. Plain opaque local-shadow casters keep
one group 2 bound, as cascade casters do (D-180). (6) Each writable pyramid binding past the
pyramid's levels takes its own 1×1 R32Float stand-in, as the transmission copy's levels do.
- **D-183 — The camera's lights and decals are culled on the GPU into tiles of 32 pixels
over the opaque depth, each tile with a depth-masked list and a frustum list; decals by
their own boxes (RD-2, AR-12, AR-14, #1053, 2026-12-09).** The CPU assigned the camera's
lights and decals to Bevy's 12 × 6 × 48 clusters each frame and uploaded every list (70–150
KB a frame), decals as the sphere about their box, which lists a flat marking 59 times its
thickness above and below it. Now prepare lists as candidates the lights and decals whose
bounds reach the camera's frustum, uploaded only when they change, and the light culling
stage (`stages::light_culling`) fills the tiles in one compute pass once the opaque depth is
complete, before the shadow stages and the lighting part, after Wicked Engine 4323a33's
`lightCullingCS.hlsl` : its tile of 32 pixels and 8 × 8 invocations of 4 × 4 pixels each,
its tile's nearest and farthest opaque depth and Harada's 32-slice depth mask, its sphere
about a spot's cone, and a list a tile for opaque surfaces and one for the rest. Where it
differs: the lists are indices in clusters.wgsl's contract (live lights, baked lights,
decals; up to `CLUSTER_MOST_ITEMS` candidates), not a bit an entity; the frustum list has no
far plane, since the fog's froxel columns read deeper than their tile's farthest pixel
(D-179); the lookup chooses by the point, the masked list where its depth falls in an
occupied slice and the frustum list anywhere else, so fog and blended surfaces in front of
the opaque depth, and points behind it, miss nothing; a spot's masked test adds Wronski's
cone test and a rectangle's leaves a box behind its face; a decal is tested as its box,
against each plane and by the separating axis test against the tile's box; and a tile whose
lists overflow the room prepare sized (twice each candidate's on-screen tile footprint)
takes every candidate. The two-pass form's G-buffer pass applies decals before the depth is
complete, so while the scene holds a decal the pass first runs over a depth of the sky
alone, leaving every tile its frustum list. `Clusters::grid` (D-177) and the lists of probe
captures and ray hits are unchanged, the ray hits' decals now tested by their boxes too.
Tile size, against the issue's 16: with one invocation a pixel the 16-pixel pass took 1.49
ms (`torches-1024`), of which 1.04 ms was its setup with no candidate tested; with Wicked's
8 × 8 invocations it took 0.87 ms; at 32 pixels 0.30 ms, while the opaque lighting took 2.47
ms at 16 and 2.49 at 32. Finer tiles bought no lighting time and cost 0.57 ms, so 32,
Wicked's size, stands.
- **D-184 — A stage's run of compute dispatches is one pass in an untimed frame and a pass a
timing group in a timed one; ambient occlusion, the world-space denoise and each ray-traced
shadow filter chain are one pass in either (AR-2, AR-14, #1062, 2026-12-09).** Context:
#1062 counted the compute passes older stages begin around single dispatches, where newer
ones (`cull`, depth of field, local exposure) group theirs. D-177 and D-181 had already
merged the dynamic GI cascades into three passes and Velvet's chains into one each. Left
were: ambient occlusion's four passes in one timing group (two depth-pyramid dispatches, the
horizon integration, the fused denoise and accumulation); the world-space denoiser's three
in one group; the ray-traced shadow denoiser's pass a filter step (four or five a slot-table
word); and, between timing groups, pass boundaries that exist only to carry timestamps:
fog's three groups, Velvet's six or seven, dynamic GI's three, ray-traced shadows' rays,
denoise and upsample, world-space rays and denoise. No encoder command lies between any of
them, and a compute pass's usage scope is each dispatch, so one pass is valid for any such
run. Decision: (1) `view::compute_groups::ComputeGroups` records a stage's run of compute
dispatches that no encoder command divides. A stage asks it for the pass of a timing group
by name; in a frame given a `GpuTiming` it begins a pass at each turn of a group, with that
group's timestamp writes, and in an untimed frame it keeps one pass for the run. Timestamps
stay on pass descriptors: WebGPU has no timestamp write within a pass, and wgpu's is a
native-only feature, so one mechanism serves both targets and every timing group keeps its
name and meaning. Fog, Velvet, dynamic GI, ray-traced shadows and world-space rays with
their denoise record through it. (2) Dispatches that follow one another in one group share
its pass in a timed frame too: the world-space resolve, temporal pass and upsample; each
word's ray-traced shadow filters. (3) Ambient occlusion, one group, begins one pass
(`ambient_occlusion::pass`) that its pyramid, integration and accumulation dispatch into.
(4) A group left set by an earlier dispatch may stay set where a later pipeline's layout
does not name its slot: a dispatch's usage scope holds only the bind groups in slots its
pipeline's layout uses (WebGPU §3.4.4, Usage scopes; implemented in wgpu-core 30.0.1's
`Binder::list_active` and Dawn's `AddDispatchSyncScope` layout mask, which leaves out null
and empty layouts), which is what lets fog's integration, which writes the volume the
injection's lit group 0 samples, share the injection's pass. Departures from #1062's text,
each with its reason: (a) The world-space classification keeps its own pass and the 4-byte
copy of the ray count after it. The trace's compute stage already binds S3D-1's floor of
eight storage buffers (lit group 0 and the scene's group 1), so the count cannot be a ninth
binding; it reaches the trace as a parameter, and the copy is an encoder command. (b) The
ray-traced shadow denoiser keeps its three documented groups (`tile classification`,
`filter` , `upsample` ) and is not folded into one named group: a timed frame begins two
passes a word and one for the upsample, an untimed one none of its own. (c) Timed frames are
not reduced to the untimed count: that needs timestamps within a pass. Trade-offs kept: a
timed frame records more compute passes than the frame a game ships, so its group times
include pass boundaries the untimed frame does not have; an untimed capture shows one pass a
stage, named for the stage, where it showed one a step.
- **D-185 — Standard release arithmetic, automated AR-1 module boundaries, repo-independent
RD validation, and modular specs (2026-12-09).** Context: `[profile.release]` enabled
`overflow-checks = true` while `[profile.web]` and consuming games disabled them, skewing
native vs browser CPU benchmarks and masking release arithmetic semantics; `AR-1` relied
solely on manual LLM review and had already drifted (`shading -> scene`, `shading -> view`
); `RD-3` /`RD-5`/`RD-6` required paired commits in an external game repository
(Hyperdrive); and four monolithic markdown files exceeded 1.57 MB (~400k tokens). Decision:
(1) Set `overflow-checks = false` in `[profile.release]` and `[profile.bench]` (keeping
`overflow-checks = true` in `dev` and `test` , with explicit checked arithmetic at untrusted
boundaries). (2) Enforce `sgl-3d` 's `AR-1` one-way layer DAG, `content` `wgpu`
-independence, and stage-to-stage isolation automatically via the resolved Rust module tree
in `scripts/dependency-boundaries.test.ts` , alongside `sgl-audio` 's Cargo graph
boundaries. (3) Decouple `RD-3` , `RD-5` , and `RD-6` from cross-repo paired commits:
validate SGL changes against in-repo scenario suites and benchmark scenes (`bistro`,
`sponza` , `streaming` ), and migrate consuming games via `D-52` semver and `CHANGELOG.md` .
(4) Split `specs/sgl3d-architecture.md` into `specs/sgl3d/*.md` and `specs/sgl3d-history.md`
into `specs/sgl3d-history/*.md` , archive `D-1..D-150` into `specs/decisions-archive.md` ,
trim `crates/sgl-3d/README.md` to a concise reference, and cap new decision entries at ~10
lines without inline benchmark tables (`RD-7`).
- **D-186 — Escaped sky rays under `WorldSpaceReflections::All`, DDGI tangent-plane and
directional sky-visibility sampling, and cone specular AO (2026-12-09).** Context: on thin
elevated roads straddled by coarse DDGI lattices (#1049), high-variance below-deck probes took
~41% weight, diffuse `a(n)` darkened grazing open-road sky, `All` left escaped rays at `a = 0`,
and `SpecularAO_Lagarde` ignored XeGTAO's open cone. Decision: (1) Under `All`, resolve escaped
rays (`raw.intersection.x == 0`) from the sharp reflection environment scaled by the receiver's
`environment_scale` (`a = 1`, `world.range`), keeping `a = 0` strictly for `Moving` misses and
untraced texels. (2) Fade DDGI probes behind the geometric tangent plane over `0.15 * min_spacing`
to `2^-15` when open front-side probes weigh, and evaluate sky-specular visibility along the
horizon-normalized reflection lobe. (3) Port Filament `ef1a133`'s `SpecularAO_Cones` verbatim (including
its `alpha` `0.01..0.09` smooth-metal fade) for XeGTAO bent normals (`occlusion.wgsl`), computing bent normals in every AO view (superseding `D-178` (3)'s skip).
- **D-187 — Public fallible 3D output readback and standalone `sgl-capture` offline video writer (#899, 2026-12-09).**
  Context: `sgl-3d`'s `diagnostics::read` panicked and required the non-shipping `diagnostics`
  feature, and games had no reusable fixed-rate offline video writer decoupled from GPU/wgpu crates.
  Decision: (1) Export `sgl_3d::readback` (`OutputFrame`, `ReadbackError`,
  `read_output_texture_async`, native `read_output_texture` / `capture_output_texture`, plus
  transfer-aware `View::read_output_async` / `read_output` / `capture_output`) in normal shipping
  builds, converting `Rgba8*`, `Bgra8*`, and `Rgba16Float` (IEC 61966-2-1 when linear) into opaque
  display-referred sRGB RGBA8. (2) Add standalone zero-dependency crate `sgl-capture` (`VideoConfig`,
  `VideoQuality`, `VideoError`, and native `VideoWriter` piping raw RGBA8 into `ffmpeg` `libx264`
  with `+faststart`) so capture loops stay decoupled from encoding and immune to render stalls.
- **D-188 — Baseline irradiance-volume role beneath dynamic GI, sky-gated directional lights, and plateau cell stepping (#1072, 2026-12-10).**
  Context: `IrradianceVolume` previously overrode `DynamicGiVolume` everywhere, forcing games with world-scale streamed light fields to uninstall it when GI was on — exposing 100% open-sky `frame_ambient` outside cascades and in rock-occluded probe cells (`taken == 0`) and letting unloaded distant terrain leak directional sunlight and escaped DDGI sky rays underground.
  Decision: (1) Add `IrradianceVolumeRole::{Override, Baseline}` (default `Override`) and `IrradianceVolume::{role, step, DEFAULT}` (`step` finite in `0.0..=1.0`, packed into `Frame::irradiance_volume_step` with `FRAME_IRRADIANCE_VOLUME_BASELINE = 1024`, 0 B growth; same-lattice re-installs update `role`/`step` in place; actual placement/`role`/`step`/cell changes record `Scene::edited` to wake DDGI while no-ops do not).
  (2) Under `Baseline`, active DDGI leads (`s_gi = gi.share`) with irradiance floored at `field.light * field.share` (after `DYNAMIC_GI_BOUNCE` at probe hits) and sky visibility capped at `mix(1, field.sky_visibility, field.share)`, handing `(1 - s_gi) * field.share` to the irradiance volume in both inline `shade_lit` and deferred `source_gi.wgsl` (binding `irradiance_volume` at group 1 binding 5 via decoupled `AMBIENT_CUBE`).
  (3) Under `Baseline`, gate positive directional-light visibility by `mix(1, smoothstep(0, 0.15, v.sky_visibility), v.share)` across all shading paths and gate escaped DDGI probe rays at the probe (`probe_pos`, zero normal offset); `step > 0` remaps clamped cell coordinates smoothly from trilinear (`0.0`, bit-identical) to sharp cell-edge plateaus (`1.0`).
- **D-189 — Plane-exact grazing AO temporal depth validation and horizon-calibrated cone specular occlusion (2026-12-10).**
  Context: (1) Under TAA/FSR3 subpixel jitter, AO's per-tap `1%` depth check (`AO-5`) rejected all four integer bilinear taps on grazing distant ground (`> 1%/px` perspective slope), resetting `count` to `1` every frame. (2) Filament `ef1a133`'s `SpecularAO_Cones` (`D-186`) divides cap overlap by the full-sphere cone `1 - cos_as` while the upper-hemisphere visibility cap stops at `90°`, causing a `~34–45%` step jump right at `visibility = 1.0` (`65534/65535 -> 1.0`) and crushing unbent grazing road reflections (`v = 0.98`, `nv = 0.04`) below `0.2`, manifesting as distant road speckle and temporal boiling.
  Decision: (1) In `ambient_occlusion/temporal.wgsl` (`AO-5`), validate continuous in-bounds 2×2 reprojection footprints (`min_d > 0 && max_d <= 2 * min_d`) against `expected_depth` via perspective-exact harmonic bilinear depth `1 / dot(weights, 1 / depths)` (`D-152`), falling back to per-tap `1%` rejection across silhouette cliffs and borders. (2) In `shading/occlusion.wgsl` (`specular_ao_cones_horizon`), calibrate the unbent visibility cap radius via the analytic cubic-smoothstep inverse of `specular_ao_lagarde` (`0.5 - sin(asin(1 - 2 * lag) / 3)`) while capping wide rough lobes at tiny pinholes (`r1 < r2`), so unbent grazing surfaces reproduce `specular_ao_lagarde` continuously up to `visibility = 1` without step jumps while retaining full directional opening and occlusion from XeGTAO's bent normal.
- **D-190 — Viewer-distance-attenuated `AmbientFloor` for sky-occluded interiors (#1073, 2026-12-10).**
  Context: Baking a flat dark-adaptation floor into `IrradianceCell.irradiance` illuminates distant unlit cave walls as brightly as nearby walls (flattening underground depth) and injects non-physical bounce energy into DDGI probe hits and static reflection probe captures.
  Decision: (1) Add `sgl_3d::AmbientFloor` on `FrameInput::ambient_floor` (off by default, `intensity: 0.0`, `near_distance: 0.0`, `far_distance: 32.0`, `far_scale: 0.0`), packed into `FrameUniform` (`FRAME_AMBIENT_FLOOR = 2048`; reuses `padding_cell_size` for `ambient_floor_far_scale` + 32 B for pre-multiplied `irradiance / π` colours and distances).
  (2) Evaluate `frame_ambient_floor` (`shading/environment.wgsl`) with `saturate(1 - sky_visibility)` sky-occlusion weighting and smooth camera-distance attenuation (`1` within `near_distance` down to `far_scale` at `far_distance`), strictly in camera views (`!probe_hit && (view.flags & VIEW_PROBE_CAPTURE) == 0u`), identically across inline `surface_irradiance` (under coat) and deferred `source_deferred_light` before material occlusion and XeGTAO.
- **D-191 — Remove 128-texel local soft-shadow slot cutoff (amends D-171, 2026-12-10).**
  Context: D-171 disabled PCSS soft shadows on local lights whose atlas faces were at most `SOFT_SHADOW_LEAST_FACE_TEXELS` (128 texels). At `ShadowQuality::High` only 12 point-light cubes fit in 512/256-texel slots, and lights whose screen coverage crosses `128 / 2048` reallocate between 256- and 128-texel slots every `REALLOCATION_FRAMES` (30 frames). For a light of nonzero radius (e.g. a 0.16 m brazier whose 2.25× capped penumbra reaches 0.36 m vs Castaño '13's 0.029 m at 1 m), that boundary caused visible popping and alternation between wide soft shadows and hard crisp shadows. D-171's own Apple M5 Metal measurement on Sponza `sponza-lamps.json` already showed no speedup from the slot cutoff (`44.97 ms` with it vs `43.21 ms` without it; the win came from the full-shadow reach early-out and `reach <= fixed`).
  Decision: Delete `SOFT_SHADOW_LEAST_FACE_TEXELS` and its face-size gate in `shading/local_shadow.wgsl`, matching Godot (`scene_forward_lights_inc.glsl`) and Wicked Engine (`shadowHF.hlsli`). Keep D-171's full-shadow reach early-out and continuous `reach <= fixed` fixed-filter path (where a light's widest penumbra naturally collapses into Castaño '13 with no discontinuity). Replace `a_light_in_a_small_slot_keeps_the_fixed_filter` with `a_light_in_a_small_slot_keeps_soft_shadows`.
- **D-192 — XeGTAO R16Float depth pyramid, single-word R32Uint temporal chart, and `textureGather` reprojection (amends D-156, D-161, #1077, 2026-12-11).**
  Context: XeGTAO's 5-mip `R32Float` depth pyramid and `Rg32Uint` temporal `depth_chart` (8 scalar `textureLoad`s per moving/jittered pixel) spent heavy memory bandwidth (`28–32 B/px` AO targets).
  Decision: (1) Request `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` in `graphics_device::features` when the adapter supports `R16Float` `STORAGE_BINDING`, using `R16Float` (`DEPTH_BIAS = 0.9992`) for the 5-mip depth pyramid with an `R32Float` (`0.99999`) core-WebGPU fallback. (2) Pack history depth and ReBLUR anti-lag state into one `R32Uint` word (`13`-bit truncated FP16 depth capped at `65280 m`, `7`-bit `fast`, `7`-bit linear `deviation` over `[0, 0.25]` to prevent low-bit EMA decay latching, `5`-bit exact `count - 1` for `1..32`), cutting AO target footprint to `24 B/px` full-rate / `20 B/px` checkerboard. (3) Replace 8 scalar history loads on in-bounds reprojection footprints with 2 `textureGather` calls.
  Trade-off: Stored history depth rounds by up to `0.244%` (still under a quarter of the `1%` `DEPTH_THRESHOLD`), and depths above `65280 m` clamp to `65280 m`.
- **D-193 — Exact rectangle-light horizon pre-cull, early-exit local PCSS pre-check, zero-roundtrip cube lookups, LTC coat split, and filtered moving-caster plans (#1074, 2026-12-11).**
  Context: Local-light shading spent heavy fragment time on back-facing rectangle-light PCF/LTC, redundant cube-shadow depth round-trips, unanimous pre-check taps, LTC coat muxing, and empty moving-caster face copies.
  Decision: (1) Pre-cull `LIGHT_RECT` in `light_reach.wgsl` and `lights.wgsl` (including front/back transmission checks) whenever the rectangle lies wholly below both base and coat horizons (`rect_light_rises`/`rect_light_faces`). (2) Break early on mixed cardinal pre-check taps, skip inner diagonal probes when `reach <= 6` texels, and eliminate per-tap `local_shadow_depth <-> local_shadow_distance` round-trips while retaining 16 blocker taps and the `radius_texels > SOFT_SHADOW_WIDE_START_TEXELS` antipodal ring so wide penumbrae stay unstippled (`D-191`). (3) Replace `surface_rect_light`'s dynamic lobe loop with a direct base lobe plus optional coat lobe. (4) Build `FaceState::moving` directly from `face_moving` and filter non-casting movers so empty faces skip `Work::Moving` after one erasing copy.
  Trade-off: Removing the LTC approximation's trace leak below the geometric horizon changes diffuse by at most `0.003` and rare grazing metallic specular by up to `0.10` of light luminance.
- **D-194 — Ray-traced shadow baked-light slot pruning, workgroup AABB pre-culling, and indirect penumbra-only À-Trous filtering (#1079, 2026-12-11).**
  Context: Lightmapped scenes with many baked fixtures filled all 15 local RT shadow slots and dispatched full-screen 3-pass À-Trous filters across 4 words even where few moving/unbaked receivers were in range and most 8×8 groups were uniformly cleared.
  Decision: (1) Record `Material::is_lightmapped()` and `Mesh::atlas_charted` (`packed_vertex::pack_lightmap_uv != 0`) on CPU and prune baked lights from `SlotLights::fill` when no visible lit opaque/masked receiver that takes baked lights (`takes_baked_lights`, respecting `effective.layers.baked_lighting`) lies in range (`S-39`), keeping the best-ranked light if pruning would empty every slot. (2) Gather a per-workgroup 3D receiver AABB via workgroup atomics in `traced_trace.wgsl` and test all 16 slots in parallel (`traced_group_reached`). (3) Write cleared 8×8 groups directly from tile classification to `history[current]` and `denoised`, and dispatch all À-Trous filter passes via `dispatch_workgroups_indirect` over non-cleared groups only.
  Trade-off: Adds two small per-frame `queue.write_buffer` resets for `filter_tiles`/`filter_groups` and keeps classification at the `D-48` 4-storage-texture cap.
- **D-195 — Dynamic compact G-buffer (`34–36 B/px` color MRTs), `COLOR.a` ambient-split packing, unlit early-out, and fused reflectance deduplication (#1075, 2026-12-11).**
  Context: `Fused` opaque passes wrote 8 MRTs (`60 B/px` color) unconditionally, evaluated full PBR setup on `unlit` surfaces, and duplicated `surface_reflectance`.
  Decision: (1) Narrow `MATERIAL` to `Rg8Unorm` (`2 B/px`: `roughness, f90`) unless `Counts::holds_clearcoat()` (any `clearcoat > 0` or custom `material_surface` shader), widening to `Rgba8Unorm` (`4 B/px`) with zero reader variants via `coat == 0 -> coat_roughness = 0`. (2) Pack `(24 multiscatter shares × 20 albedo states × 64 sky_visibility steps = 30,720)` into `COLOR.a`'s positive normal binary16 codes (`0x0400..=0x7bff`, negated for `deferred_gi`, untouched by `Receivers` which overwrites `MOTION`), letting `AMBIENT` use `Rg11b10Ufloat` (`4 B/px`, falling back to `Rgba16Float` without `RG11B10UFLOAT_RENDERABLE`). (3) Omit `ANISOTROPY` (clamped `1×1` `(0,0,0,1)` stand-in when `!holds_anisotropy()`) and `SOURCE_ID` (`1×1` unless `world_space != Off || frame_probe || Diagnostics::capture_source_id`) via `None` color targets/attachments (`34 B/px` uncoated / `36 B/px` coated), precomputing `fused_fits: [bool; 8]` in `GeometryPipelines::new` (`AR-14`). (4) Add `MATERIAL_UNLIT` early-out (writing geometry normal) across two-pass and fused passes (`AR-3`) and evaluate `surface_reflectance` once in `fused_opaque_fs`.
  Trade-off: `Rg11b10Ufloat` truncates `AMBIENT` by up to 1 ULP (`1/64` R/G, `1/32` B), and `DiagnosticTarget::SourceId` now returns `None` unless `capture_source_id`, `frame_probe`, or world-space reflections is active.
- **D-196 — Reflection fallback deduplication, zero-copy depth ping-pong, and core-WebGPU compute Crystal SSR (#1076, 2026-12-11).**
  Context: `DiligentFX inputs` copied full-res depth/motion/normal-roughness every frame, `complete_source` sampled 3D fog twice and `compose_screen_space` re-evaluated probes/sky/AO/fog, and Crystal SSR ran ~13 separate fragment passes.
  Decision: (1) Fix `source.wgsl` double 3D fog (`if/else`) and sky/unlit loads, replace `deferred_sky` (`R32Float`) with `traced_fallback` (`Rgba16Float`) written by `complete_source`, and let `compose_screen_space` exit on `fb.a <= 0` and return `fb.rgb` on misses/under-receivers with zero G-buffer loads (10 bindings vs 22). (2) Ping-pong `SharedTargets::depth` (swapping only on `settle(true)`), adopt raw infinite reversed-Z `CameraAttribs` with `far_plane_depth` and `motion_scale` in `ScreenSpaceReflectionAttribs`, delete `DiligentFX inputs` (TAA-only frames run zero passes in `PostFx::begin`), and pack `traced_normal_roughness` via compute on Crystal frames. (3) Migrate Crystal SSR in `sgl-post-fx` to compute using core-WebGPU storage formats (`D-48`, `D-181` 2-dispatch depth hierarchy, 3-bit retiring-tile indirect dispatch + `clear_ssr_radiance`, `10×10` temporal LDS, `12×12` bilateral LDS with `DFX-74` `1e-4 * CameraZ` tolerance, FTZ-immune `RoundToBinary16`, homogeneous clip-space reprojection, and `PipelineCompiler::compile_compute` for `AR-13`).
  Trade-off: `sgl-post-fx` callers implementing `PipelineCompiler` must add `compile_compute`, and `ScreenSpaceReflectionAttribs` gains `far_plane_depth` and `motion_scale`.
- **D-197 — DDGI coplanar outgoing backface escape, RTXGI backface radiance exclusion, Turn-1 normalized relocation, active-history seeding, and pre-trilinear back-plane detection (#1084, 2026-12-12).**
  Context: DDGI probe planes coinciding with floors/ceilings self-hit single-sided backfaces on outgoing room rays at `t = -0.0`, cancelling relocation, classifying inactive while committing black `vbbr = 0.003125` / zero-depth history, and exposing transient black ovals once nudged active; blending backface hits as black also darkened nearby active probes, `0.01` first-turn relocation crept at Low ray counts, and post-trilinear `front_open` collapsed below `0.002` on lattice planes (`0.001` trilinear floor).
  Decision: (1) Hoist `scene_ray_after` into `shading/scene_rays_predicate.wgsl` (`AR-2`) and step primary probe rays in `trace.wgsl` past exact `t <= 0` coplanar single-sided back-face ties (`scene_ray_after`, up to `DDGI_MOST_COPLANAR_SKIPS = 2`), keeping front-face `t = 0` hits, positive-distance backfaces (`t > 0` behind unbacked shells), and adjacent walls intact. (2) Skip `ray.backface` in `update_irradiance` radiance accumulation (RTXGI practice) while counting it as sky-occluding in `sky_visibility` (`D-59`) and `0.2 t` in `update_depth`. (3) Gate observed irradiance/depth history blending on `probe.blended && ddgi_probe_active(probe)` (seeding observed texels with `vbbr = 1` without self-filtering, re-seeding `vbbr == 0` texels on first observation, and preserving unobserved texels warm whenever `probe.blended`) and scale Turn-1 relocation by `4 / max(ray_count, 16)` (`G-5`, `G-8`). (4) Evaluate `front_raw / total_raw` in `dynamic_gi_sample.wgsl` before trilinear weighting (`D-186`).
  Trade-off: Adds up to 2 bounded re-traces only on `t = 0` coplanar outgoing single-sided backface ties.
- **D-198 — DDGI convergence and depth reuse (2026-12-12).**
  A dormant volume could pause after 32 frames, before distant fixed rays had classified newly arrived geometry. Start the two variability windows after all probes start and pace them by the slowest probe, including dormant and inactive probes. Frames between turns advance time but contribute no samples. This can delay pausing after edits. Skip ranking paused volumes and reading estimators for probes limited to minimum rays. In Wicked's depth blend, cache normalized depth and relocation push once per ray rather than recomputing depth for every texel; keep the two back-face distances distinct and sum pushes in ray order.
- **D-199 — XeGTAO silhouette sampling and history rejection (2026-12-12).**
  Keep one search per checkerboard pair. Prefer the receiver unable to borrow light from a neighbour, and leave a skipped pixel open if every edge is closed. A mixed-depth corner can interpolate to the depth of a newly revealed surface. Require the reciprocal depths to agree across diagonals within their packing error before accepting the whole footprint (AO-5). This still cannot distinguish a straight depth step from a plane with the same four samples. Mask off-screen taps in the two gathers and blend the four results together. With the equivalent cubic form of Intel's bent-normal integral, High AO on the two-cascade dynamic GI interior measured 1.414 → 1.290 ms median (96 frames, M5 Metal).
- **D-200 — DDGI response to occluder changes and lighting regression scenes (2026-12-12).**
  Closing a door or rebuilding a wall left more than a tenth of the old light after 112 frames at High. Wicked's variance-based blend reduction falls with the recent mean, so darkening can stall. For a long mean still lagging behind the short mean, blend toward that short mean over the two-to-three standard deviation interval from AO-11. Use the EMA variance ratio `a/(2-a)` to account for the short window (G-6). This trades some smoothing for responsiveness on sustained changes. Keep the existing firefly clamp, ray budgets and history. The 1080p interior benchmark measured 0.321 → 0.309 ms median for the blend and 12.332 → 12.170 ms for the whole frame (M5 Metal, 96 frames). Treat the small differences as run-to-run variation.
  Share scripted movement and geometry between native tests, WebGPU, video and timing. Compare receiver radiance with CPU ray integration and paired controls. A snapped grid can enclose a receiver while all its light paths are blocked, so report geometric coverage independently of light. Games still choose their covered region and spacing.
- **D-201 — Respond to edits within the DDGI ray budget (2026-12-12).**
  In the High door and demolition scenes, the centre of the wall retained over 10% of the old light for 97 and 105 frames after closure. Waiting for measured inconsistency stranded available rays and the old brightness cap rejected real lighting changes. For eight submitted frames after edits, request extra turns for visible active probes, sharing rays over each distance period. Lower hysteresis for large changes as in NVIDIA RTXGI's ProbeBlendingCS (practice only). SGL uses RGB distance and the number of contributing rays to respond to colour and intensity changes while retaining firefly rejection. Depth and sky follow observed changes too (G-6, G-8, G-12). Keep ordinary filtering during camera scroll. Share startup samples over a whole grid only when the initial density is sufficient (G-1). Thinner seeds lost narrow emitters on Ultra.
  The same receivers fell below 10% on the closing frame and one frame later. The wall interior's mean fell below 10% on the same frames and reached 90% of its lit value two and five frames after full opening. Motion can now use more of the existing budget. In two paired 96-frame 1080p interior runs on M5 Metal, GPU frame medians went from 12.19–12.36 to 12.48–12.59 ms and p95 from 12.81–12.92 to 13.71–13.80 ms. Median ray tracing went from 0.617–0.618 to 0.705–0.709 ms and blending from 0.309–0.355 to 0.353–0.430 ms. Caching luminance in extra workgroup memory showed no consistent benefit.
- **D-202 — Stabilize DDGI during continuous motion (2026-12-12).**
  The moving box kept D-201's fast response active. With few rays hitting the panel, changing sample directions alone could make a lit patch flash. The earlier spatial test missed this. G-6 now accelerates partial changes when the sample and short mean agree relative to the observed variance, or when many rays supply the light. Near-total switches can still act immediately. Reduce that signal for consecutive scene edits so a brief loss of all hits in a moving shadow is less disruptive. A new static edit or a change to frame lighting still gets full response. This is SGL's adjustment to the Wicked estimator and D-201's RTXGI-inspired hysteresis.
  Across demolition frames 72–143, consecutive strip changes relative to the unobstructed panel fell from 2.78% to 0.70% RMS above the shadow and 3.62% to 1.67% RMS below after subtracting the box shadow. At High the wall mean reached 90% after three frames on removal and fell below 10% one frame after rebuilding. The sliding door took four frames after full opening instead of two, and still darkened on closure. In two paired 1080p M5 Metal replays the median GPU cost during these moving frames was 3.95–3.96 ms before and 3.95 ms after. The whole route's median GI blend was 0.107–0.109 ms before and 0.106–0.109 ms after.
- **D-203 — Repeat probe paths and integrate matching observations (2026-12-12, #1087).**
  A lamp beyond the receiver's range woke the volume and exposed a 76.55% peak-to-peak change on a still wall. Locking a single ray set undersampled narrow emitters. Godot b13043816a `sdfgi_integrate.glsl` interleaves directions and replaces the corresponding lighting history. Use that approach with SGL's triangle tracing so moving doors participate in occlusion. Twelve groups restored the narrow strip at the existing ray budget, at 3,456 bytes per probe. The filter caps isolated hits before accumulation. Confirmed edits retain four turns to preserve the measured door and blackout response. See G-6 to G-9 and G-12.
  A second failure was a late change in probe classification. A moving slab exposed a white sky but the uncovered receiver still read zero after six frames. During occluder edits recheck inactive probes in one fixed set after their startup rest. Each test still counts against the frame budget.
- **D-204 — One diffuse lighting path for static and moving surfaces (2026-12-12).**
  Baked diffuse lighting required separate geometry, scene data, light lists and shadow eligibility across raster and ray shading.
  Retire lightmaps, irradiance atlases, ambient cubes and both roles of the authored irradiance volume (superseding D-56 and D-188). All scene lights can reach both kinds of surface. Use frame ambient and optional dynamic GI for indirect diffuse light. Keep the camera ambient floor, both material UV sets and baked and live specular probes.
  Games must replace authored diffuse data and can no longer supply texel-level indirect lighting. The related shadow history rules S-7 and S-39 are retired.
- **D-205 — Bound the single-ray reflection path (2026-12-12, #1096).**
  Supersedes the Velvet range in D-154. A mirror ray cannot represent a wide specular lobe on rough walls. For Velvet, follow Diligent's Hydrogent roughness limit of 0.4 and fade over the last 0.1. Keep the world reflection beneath that blend. The moving-wall test keeps a glossy doorway reflection as a positive control. Choose a glossy representative separately from the closest blocker. The additional half-resolution depth field costs about 2 MiB at 1080p. Crystal keeps its rough reflection integration.
  **World rays (#1136, 2026-12-17).** Apply the same eligible-pixel rule
  in jitter order so thin glossy strips keep their reflection. Share the
  chosen offset through denoising. Align continuous depth to a fixed grid
  and compare lobe histories as FidelityFX does, using Godot's existing
  edge weights. Accept extra classification reads on blocks without rays
  and extra denoising work on glossy surfaces to keep one ray per block
  and the existing history textures.
- **D-206 — Keep world lighting independent of screen effects and device tier (2026-12-12).**
  Supersedes the tier and bent-normal restrictions in D-31, D-169 and D-178. Both WebGPU binding tiers have room for the probe atlas and sampler. Use the same diffuse transport and receiver normal on each. Apply screen occlusion once to indirect light and keep the bent normal for specular occlusion. Use Bevy’s narrower one-third high-pass cutoff with the natural boost. Dropping three zero-weight mips cuts 15 passes to nine. In an approach to a dark recess, a bright aperture previously lifted even the opposite side of the frame.
- **D-207 — Keep occlusion under local atlas pressure (2026-12-12).**
  Stable placements and lower resolutions come first. Allow outstanding requests to reclaim unused placements. In camera and reflected views an unplaced map cannot establish visibility. Until the light regains its slot, keep only its authored contribution in full shadow. World rays can still establish visibility directly. Live probes share one independent local atlas because the camera may never see their rooms. This replaces reuse of the camera’s local maps.
- **D-208 — Schedule illumination by cell and by actual work (2026-12-12, #1092, #1093).**
  Supersede the global edit acceleration and per-box ray cap of D-203. Track local changes per renderer, including a blocker's old and new bounds and lights it could shadow. Keep a global refresh for global inputs and lost journal entries. Use staggered turns and stable, progressive sphere samples attached to an unwrapped cell. More rays refine a batch without rotating its earlier paths or changing the texture footprint.
- **D-209 — Give each probe texel one estimate (2026-12-12, #1094, #1095, #1088).**
  Supersede D-203's phase ring. The mean, observation count, faster mean and noise estimate govern a single blend. Missing observations do not age the estimate. Store standard deviations in half precision so dim sources retain their uncertainty. Keep placement, active coverage and readiness distinct. New neighbours can take over as their relocated estimates mature. Keep the synchronous start for grids that fit. See G-1 and G-5 through G-12.
- **D-210 — Sample narrow emitters explicitly (2026-12-12, #1090).**
  A small bright panel can go unseen for many batches. Spend part of the existing ray budget sampling simple emissive triangles. Combine both distributions on emitted light using the balance heuristic. A blocker must still win the nearest-hit query. Keep general ray hits for every source outside the bounded list. A fixture paired with an analytic light may opt out per instance while remaining visible and reflective.
- **D-211 — Accept a live light grid independently of diffuse bakes (2026-12-12).**
  D-204 also removed the path for games propagating light as terrain changes.
  Keep the bake removal. Accept one isotropic RGB irradiance / PI and sky
  visibility per cell beneath dynamic GI. A single filtered RGBA16F texel
  replaces six identical faces for this use. Games own propagation. SGL
  samples the same field for moving and static surfaces, even without rays.
- **D-212 — Filter glossy world reflections at material hits (2026-12-15, #1128).**
  Supersedes the zero world reflection spread in D-169 (3). Distant texture
  detail shimmered between GGX samples. Use Wicked Engine 2ff1d9e's squared
  roughness spread above the mirror range, subtracting the squared mirror
  threshold to open continuously from zero. Omit the pixel cone to keep
  mirrors sharp. A full lobe footprint would blur the sampled directions
  again. Accept the cost of mip filtering for glossy hits. Masked visibility,
  escaped sky (D-186) and the independent GI cone are unchanged.
- **D-213 — Trace full-scene hardware reflections directly (2026-12-15, #1129).**
  On M5 Metal skipping Crystal or Velvet saved 1.65–3.12 ms per frame
  even with lit walls entirely on screen. Use Wicked's direct reflection
  approach with the existing classifier and denoiser. Remove the 1 km
  query limit here so distant geometry survives the loss of screen hits.
  Keep the finite sky reprojection distance. Ray visibility now governs
  on-screen hits too. Keep the hybrid path for blended receivers, which
  consume screen radiance, and for moving-only or portable tracing.
- **D-214 — Stabilise recurring subpixel changes after FSR3 upscaling (2026-12-16, #1137).**
  Superseded by D-215.
  A missed strip can leave no local contrast for the SDK's history box.
  A thin cage also changes the sampled depth, costing the light its lock.
  Carry colour across reversals in the antialiasing stage, limiting reuse
  by surface motion, temporal masks and sustained loss of colour support.
  Keep native AA unchanged. Accept one compute pass, 16 bytes per scene
  pixel and some lag on unmarked changes in exchange for steadier edges.
- **D-215 — Use FSR3 output directly (2026-12-16).**
  The second resolve paid for a full scene pass and two more colour images
  while the discontinuity originates in FSR3 history rectification. Remove
  that pass and its history. Keep one temporal reconstruction in the SDK,
  with per-channel limits and protection for high-contrast edges when
  the new sample has little weight (U-48). This reduces flashes without
  extra textures or a camera-still branch. Thin edges can still alias.

- **D-216 — Lighting changes in TAA.** Superseded by D-223.

- **D-217 — Mark vacated mesh bounds in temporal masks (#1138).**
  Amend D-157. A wire can miss a whole jittered footprint, including
  its final draw. FSR retained 0.211 of full scale 12 ticks after removal
  in `scenario_temporal_accuracy`. Retain bounds only, project the
  unjittered rectangle and test its nearest depth in temporal composition.
  Write both masks there. This cleared the residual on every pixel without
  retaining geometry or adding a pass. Empty space within a mesh's box
  can also lose history for a frame. Overflow marks the full view once.

- **D-218 — Clear stale material colours over submitted mesh bounds (#1138).**
  A subpixel lamp switching off can miss the current raster samples.
  In `scenario_temporal_accuracy` the source was uniform on the first
  dark tick but FSR3 still returned 0.776 instead of 0.015625. Filter
  D-217's saved bounds by material for changes to base RGB, emission or
  unlit mode. This costs no additional texture or pass. As for removals,
  gaps inside a projected rectangle can lose history for a frame.

- **D-219 — Preserve constant HDR channels (#1138).** Near the inverse
  tonemap pole, rounding moved a constant 8192 channel to 8164. D-223
  enforces the current linear bounds before and after blending.

- **D-220 — Subtract projected positions in the motion encoder (#1138).**
  Multiplying a projected position back by clip w before subtraction
  wrote a nonzero half-float velocity on a stationary sloped wall.
  As in Wicked Engine's `visibility_velocityCS.hlsl`, divide each
  position by its own w before subtracting. Keep the homogeneous
  calculation for M-1's limit and for points behind the previous camera.

- **D-223 — Continuous native TAA (#1139, #1140).** One fragment pass
  alternates two linear HDR `Rgba16Float` textures. Each observation
  contributes immediately. Use exact texels for integral displacement
  and normalized Karis-weighted bilinear HDR filtering otherwise.
  This kept the required moving contrast and avoided bright-emitter
  leakage seen with hardware interpolation. At every displacement clamp
  history in linear HDR YCoCg relative to the current centre, then clamp to
  the linear RGB bounds. Intersect 1.5σ with the observed YCoCg range. A
  straight 3:6 edge's minority endpoint lies √2σ from its mean. A narrower box
  clips valid coverage; sharper 2:7 or 1:8 diagonal footprints lie 1.87σ–2.83σ
  away and are intentionally tightened by the 1.5σ box. Sequential clamping is
  1-Lipschitz per fixed box, avoiding zero-width-face binary16 flashes without
  bespoke quantization hacks.
  Keep confidence through a complete miss to limit flicker when a thin
  wire reappears. This attenuates detail with no neighbourhood support.
  FSR3 Native AA offers temporal locking for fine detail. Axis-aligned
  supported slats (3:6 footprints within √2σ ≤ 1.5σ) retain coverage with a
  settled step below 0.015 in bounded colour.

  A 0.01–0.10 px/frame smoothstep controls reconstruction, the feedback
  floor, XY-only finite depth rejection and rejection of transported
  marks. Even a partial mark vetoes transport at 0.10 px/frame. Departed
  local marks clear immediately. Both temporal methods share the two
  `R8Unorm` masks. Validate the selected surface against individual
  previous depths. Visibility changes cap reuse without a cut. See the
  [rules](sgl3d-history/taa.md) and [timing and quality comparisons](../crates/sgl-post-fx/PROVENANCE.md#native-taa).

- **D-224 — FSR3 performance and #1138 resolution via `sp-fidelity` 0.3.8.**
  Profiled FSR3 on Apple M5 Metal at 1080p (`streaming -- walk --hardware-ray-tracing`):
  Quality (720p→1080p) took 4.529 ms (7.316 ms total frame, 49% slower than native
  1080p TAA at 4.899 ms) and NativeAA took 6.711 ms, all inside `sp-fidelity`
  0.3.7 (rolled tap loops lacking SDK-P26 unrolling, 40 `sin()` calls per pixel
  in reference Lanczos2 reprojection on 32-lane GPUs, 10× no-op `pow(x, 1.0)`
  per pixel in `ShadingChangePyramid`, and per-frame clear/constant GPU
  allocations). `sp-fidelity` 0.3.8 resolves those bottlenecks and fixes U-39
  (viewport border clamping and previous-extent FP16 reprojection), U-49 (unjittered
  prior luma history reprojection) and U-48 (uniform YCoCg variance scale with
  unconditional observed linear RGB clamping). On the same 1080p walk, FSR3
  Quality drops to 1.572 ms (−65.3%, 4.275 ms total frame — 13% faster than native
  1080p TAA), NativeAA drops to 2.353 ms (−64.9%, 6.525 ms total frame), and
  steady-state GPU buffer creation is zero. SGL un-ignores all three unit
  regressions (U-39, U-48, U-49), aligns `scenario_temporal_accuracy` single-sample
  baselines to each method's render size, and removes the obsolete exact
  sub-render-pixel Quality `#[ignore]` reproductions. See
  [FSR3 history rules](sgl3d-history/fsr3.md).

- **D-225 — FSR3 Quality as the High preset antialiasing default.**
  With `sp-fidelity` 0.3.8 (`D-224`), FSR3 Quality at 1080p runs faster overall
  than native TAA (4.275 vs 4.899 ms total frame on M5 Metal) while retaining
  subpixel detail better in real scenes. `Antialiasing::Preset` now resolves to
  `Antialiasing::Fsr3` (at the existing default `FsrQuality::Quality`) on
  `RenderPreset::High` and stays `Antialiasing::Smaa` on `RenderPreset::Low`.
  Devices created without `graphics_device::fsr_features(&adapter)` or lacking
  FSR3's required features/limits continue to fall back automatically to
  `Antialiasing::Taa` (reported via `View::antialiasing_in_effect` and
  `View::fsr_error`). `graphics_device::fsr_features` remains separate from
  `graphics_device::features` so callers and tests can still request a minimal
  feature set, and games that want native TAA set `Antialiasing::Taa`.

- **D-226 — Budgeted deforming BLAS rebuilds and coherent ray snapshots.**
  `wgpu-core` 30 builds `PreferUpdate` whole, so rebuilding every animated
  character's BLAS every frame made crowds scale linearly in GPU build cost.
  Cap recurring pose-only deformed BLAS rebuilds to `100,000` vertices/frame
  (initial builds and geometry/opacity changes stay immediate), alternating the
  first guaranteed slot under contention between nearest and oldest (`2N`
  fairness) with a 2-frame cadence past 16 bounds diagonals. Keep a 40 B/vertex
  positions+normals snapshot in `scene_instances` (copied only on admitted
  rebuilds) so deferred rays match their BLAS, and track committed BLAS revision
  in `TlasSource` and DDGI. Trade-off: deferred crowd/distant characters may lag
  in RT shadows/reflections/GI while raster animation stays full-rate.

- **D-227 — Integrate offline samples before the display chain (#1106).**
  Extend three.js r187’s MIT `SSAARenderPass` camera offsets to a scrambled
  Sobol raster, thin lens and game-evaluated shutter. Its default additive
  half-float blend gave 2.03125 for successive intensities 0 and 4. Sobol
  with equal weights gave 2 and lower fine-geometry error at 16 samples at the cost
  of a slower resolve and two private RGBA32F targets (RD-2, commit evidence).
  Keep a running mean so constant HDR survives long shots. The final draw
  writes finite RGBA16F before metering, the HDR effect and display. Only
  the dedicated session owns the scene, probes and targets used for capture
  ([frame stages](sgl3d/frame-stages.md), F-18).

- **D-228 — Read-only game fields (#1105).** Follow Bevy 9d12036
  (`examples/shader/storage_buffer.rs`, MIT) in sharing GPU assets by
  handle. Keep SGL's validated composition and submission history.
  Specialise raster group 1 to reclaim fragment slots used for rays,
  keeping map capacity and ordinary draws intact. A producer can alternate
  allocations for motion or explicitly invalidate an overwritten revision.

- **D-229 — Keep GPU sparks in two dense lists (#1112).** Adapt Wicked
  Engine 4323a33's live-list swap and indirect draw. Wicked keeps one
  in-place particle buffer plus dead and dual alive index lists (~72 B per
  slot at 64 B records), which mutates live state on dispatch and cannot
  retry an abandoned submission cleanly. Store whole records in two dense
  lists (128 B per slot; +56 B/slot, ~0.9 MiB extra at 16,384 sparks) so
  even a submitted, unfinished attempt cannot mutate a survivor in the
  committed set, and track a conservative remaining burst lifetime on the
  CPU so fully expired pools stop scheduling simulation, culling, and draw
  work. Separate per-view compaction lets both cameras share a step and
  reuse one scratch buffer. At 16,384 sparks on Apple M5 Metal, uploads
  dropped from 1,114,112 B to 112 B/step and median wall time fell from
  0.919 to 0.568 ms (GPU 0.197 → 0.309 ms); at 64 sparks CPU sprites were
  cheaper. A larger reservation costs storage without increasing dispatch size.

- **D-230 — Local water state (#1107).** Factor the four-neighbour wave
  in three.js r187 (MIT) into horizontal face velocity and height updates
  for small waves at a specified depth. The original fixed-speed recurrence
  cannot distinguish depths. Fix the timestep per field and carry fractional
  time because alternating individually stable steps can amplify a mode.
  Keep the finished state intact across trial substeps and publish one
  surface for all views. Restrict dispatches to the expanding region
  reachable from past inputs. Sparse wakes cost less than
  basin-wide disturbances at both measured resolutions without a GPU scan
  or feedback delay. See [Prepare](sgl3d/frame-stages.md) and M-8b.

- **D-231 — Share the planar picture with transmitting receivers (#1109).**
  As in three.js r187 (456a78f, MIT) `Water2.js`, hide the surface from
  its reflection and divide light once at the interface. SGL already refracts
  opaque colour and evaluates Fresnel, so it needs only the reflected camera.
  Resolve at the displaced surface, rejecting submerged samples and filtering
  rough receivers there. With SSR, nine bytes per pixel let both adapters
  skip complete coverage and trace misses. Fade SSR before compositing the
  picture in the same pass. Without SSR the existing picture pass suffices.
  In the initial `reflections-transparent-fog` run at 960×540 on M5 Metal,
  adding Half water beside the mirror took the median GPU frame from
  4.1 to 4.7 ms. The mirror alone kept its 65 timed passes and identical
  output. See [Reflections](sgl3d/surfaces-and-reflections.md).

- **D-232 — Local fog fields (#1113).** Godot 4.7.2's local texture
  coordinates and additive source enter SGL3D's existing fog integral.
  Pack radiance per metre and density together to fit five boxes on Basic.
  Keep emission independent of density for luminous clear media. Integrate
  the covered fraction of each step to preserve thin slabs without amplifying
  mixed-depth columns, and extend the final slice to `Fog::length`. Spend one
  injection dispatch reusing the previous volume after reprojection so
  arbitrary GPU writes never trail or flush ordinary history. Reuse the
  reach and consumed bounds maps for two reductions to the nearest opaque
  reader. This conservatively clips silhouettes without allocating another
  grid or exceeding Basic's binding budget. In the offscreen scene at
  1080p with High fog on M5 Metal, adding the rotating plume to ordinary
  fog changed median GPU injection from 1.287 to 1.960 ms over 35 timed
  frames, filtering from 0.181 to 0.180 ms and integration from 0.094
  to 0.095 ms.

- **D-233 — Filter ray-visible game emission once per update (#1114).**
  Reuse SGL's area filter and software image record on both tiers. Packing
  two half pairs per texel costs eight bytes per sample across the chain,
  without an extra ray binding or hit word. A moving 508-radiance vein on
  a 127-wide repeat retained 99.994% of the supersampled mean. Use the
  larger texel span for rectangular HDR fields so the single row of a
  512×1 repeat cannot pull its 64-column footprint down to mip 1.5.
  All 16 phases retained the full mean with uninterrupted history. Extending
  local radiance edits by the G-8 angular bound reduced residual red wall
  light from 0.069 to 0.00082 after the offscreen panel turned blue.
  Keep G-10 rechecks for longer paths.

- **D-234 — Water caustics (#1111).** Evan Wallace's WebGL Water
  (`73eda8b`, renderer.js, MIT) estimates compression from projected
  derivatives on a single plane. At a fold the area vanishes and several
  triangles can reach one point. Use independent photon scattering
  (Ray Tracing Gems II, chapter 30, §30.3) with fixed-point area-weighted
  deposits on horizontal slices. This adds overlapping paths without
  dividing by projected area, fits core WebGPU and allows a receiver to
  move in depth without repeating projection. A smooth shoulder deliberately
  loses flux at extreme peaks. No upstream code was copied. See
  [Water caustics](sgl3d/surfaces-and-reflections.md#water-caustics).

- **D-235 — Share model-space positions for displaced rays (#1115).**
  SGL f6322715 already packs ray attributes, inline portable triangles
  and fast-build pose BLASes. Wicked Engine 4323a33c (`wiScene.cpp`
  4215–4256, MIT) updates dirty geometry and can refit it. Reuse SGL's
  builds with one CPU position array instead of reading back a GPU
  deformation or retaining another pose history. Upload 28 bytes per
  changed vertex. Only instances outside the TLAS rebuild inline trees.
  On M5 Metal at 640×360, editing 16 panels of 16 or 256 triangles took
  0.012 or 0.242 ms median CPU tree time. With hardware rays, 16 BLAS
  builds and one TLAS build raised whole-frame median GPU time by 0.030
  or 0.086 ms over unchanged panels. Both budgets matched static pixels.

- **D-236 — Share a spectral sea across views (#1108).** Adapt Wicked
  Engine 4323a33's directional Phillips spectrum and horizontal folding.
  At 1280×720 on Apple M5 Metal a single 64² tile with wrapped neighbour
  differences took 2.020 ms median GPU frame time. Four disjoint bands
  reached 0.5 m wavelengths instead of 8 m and took 2.276 ms. Evolve
  phases in double precision for long game clocks and transform analytic
  derivatives alongside displacement to avoid a third dispatch and
  short-wave slope loss. High took 2.219 ms including 0.022 ms synthesis,
  against 2.041 ms for six vertex Gerstner waves on the same patches.
  Accept the extra cost and 1.516 MiB per sea for filtered pixel detail,
  displaced normals and crest coverage. One buffer per instant leaves
  room for a local wake on Basic. Keep it opt-in. See
  [Prepare](sgl3d/frame-stages.md) and M-8c.

- **D-237 — Resolve one bounded water interval per camera ray (#1110).**
  Evan Wallace's [WebGL Water](https://github.com/evanw/webgl-water/blob/73eda8be832b649367b25ea5690c1f0181bb56ad/renderer.js)
  (MIT) intersects the pool and separates reflection and refraction on
  both sides. Use scene bounds, D-231's displaced receiver, opaque depth
  and the top material's IOR. The D-41 layers alone miss the segment
  before the near clip and submerged hits with no visible interface.
  Classify those against the level plane or local field. Compose air only
  outside the interval and resolve the top once before ordinary transmission.
  The [waterline](sgl3d/surfaces-and-reflections.md#waterline) owns no
  targets in dry views. Temporal views compare finished path classes
  (M-8d) so stable surfaces still accumulate. On M5 Metal at 1080p the
  resolve took 0.475 ms median above the basin and 0.688 ms submerged.
  Default, disabled and behind-camera output matched the parent byte for byte.

- **D-238 — Independent GPU particle pools (#1143).** Keep D-229's dense
  lists and use their two spare words for stable size and brightness.
  Prefix ends per burst let a single dispatch admit an ordered prefix even
  when the live count is GPU-only. Use sprite coverage for both masks and
  an analytic radial profile when there is no image. Draw in pool slot
  order without depth sorting individual particles. Use sprite batches
  for cards that need back-to-front order.

- **D-239 — Raster micro-detail and wetness (#1146).** Specialise the
  material group per draw. Spend Basic's final fragment texture only for
  detail, retaining the ordinary shader input budget elsewhere. Like game
  shaders these modifiers leave secondary hits on the authored material.
  This keeps ray records and mixed-scene draws unchanged. Apply wetness
  before filtering so a smooth film cannot erase subpixel normal variance.

- **D-240 — Ray inputs for programmable surfaces (#1144).** Reuse the
  existing masked predicate and HDR chain. Following the GPU deformation
  before acceleration build order of D-226, run the material vertex function
  itself for rigid meshes without external shader fields. Conservative
  expanded QBVH4 nodes avoid per-level GPU refits at the cost of more
  overlap for large bounds. Only private leaf positions change per frame.

- **D-241 — Procedural sky layers (#1145).** Evaluate the same game
  function in the backdrop and sharp environment capture, following the
  sky and radiance uses of Godot sky shaders. Keep Bevy's atmosphere
  lookup and separate discs. This pays for the function at render
  resolution to preserve small features and retains the bounded D-62
  update schedule for lighting. Layer edits leave atmosphere tables intact.

- **D-242 — Lagoon and open water (#1142).** Extend D-237 with a vertical
  height grid so a clipped top and the visible mesh agree without inverting
  a horizontally folded surface. Reuse the Wicked spectrum and local solver.
  Exact separable squared distances (Felzenszwalb and Huttenlocher,
  [2012](https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf)) cost
  linear work only on mask edits and avoid jump-flood errors near cliffs.
  Keep planar clipping independent of conservative displacement for culling.

- **D-243 — Exact per-pipeline efficiency and work-skipping pass (RD-2, RD-6,
  2026-12-18).** Measured on Apple M5 Metal at 1920×1080 across `sgl-3d`,
  `sgl-post-fx`, `sgl-2d`, and `sgl-physics` with exact visual equivalence
  retained by default. Kept:
  (1) DDGI probe sampling unrolled out of dynamically-indexed local arrays
  (`reflection source completion` 3.03 → 2.21 ms, `-27%`), cached binary16
  max probe inconsistency during `update_irradiance` (`dynamic GI allocation`
  `-11%`), indirect `list_rays`, skipped spherical Sobol generation for
  directed emitter rays (`dynamic GI rays` `-4%`), branchless Hilbert index
  + cached rotation + antipodal Vogel PCSS fusion (`many-lights-pcss`
  `opaque geometry + lighting` `-6.6%`), and shared 1-/2-child BVH fast path
  (`AR-2`).
  (2) Untimed Crystal SSR compute-pass batching (`pass_timestamps` gated on
  `timing.is_some()`), stationary-rejected fragment TAA early-out, Velvet
  14×14 LDS + unrolled Gaussian filter (`-21.5%`) and 6×6 LDS resolve,
  conditional world-reflection miss clears, unified specular lobe helpers
  (`AR-2`), and planar reflector scissor bounds.
  (3) 4-tap grouped bilinear bloom tent (`bloom` `-13%`, `tone map` `-20%`),
  deferred AO target release on committed disable (`F-4`/`AR-14`), froxel
  light gating, metering-weight early-out in exposure, $O(N)$ epoch sprite
  retention, merged 2D screen-channel HUD pass (`2d-ui-panel-text` `-13%`,
  `2d-lit-shadows` CPU `-24%`), and sensor-filtered overlap visitor + linear
  sensor diff (`sim-physics-world` `-9%`).
  (4) Phase 2 work-skipping: single-section direct append + camera-only
  `CullStatistics` atomics + live-range command reset (`cull` `-11%` to
  `-21%`), `OcclusionPlan` (`BuildOnly` skips redundant late pyramid/cull/depth
  on restarts; committed `Off` releases pyramid), 3-pass × 4-storage-texture
  depth pyramid fallback bringing occlusion culling to WebGPU's core floor
  (`D-48`), and exact per-layer directional shadow cascade caching (`S-37`,
  zero extra VRAM; separate 64 MiB static cascade atlas rejected).
  Rejected on M5 measurements and deleted (RD-3): compute TAA with storage
  writes (`+18–22%`, confirming D-159 lossless framebuffer compression),
  interleaved-branch TAA neighbor streaming (`+10 µs`), 3-mip Velvet Hi-Z
  (`0.054 → 0.062 ms` on odd 240×135 mip 2), 5-output AO prefilter + bent-normal
  branching (`+0.5–2%` + R16Float rounding delta), LDS fog volume bitmask
  (`+4%`), and `R8Unorm` DoF presort (`0%` + unsafe adapter feature assumption).

- **D-244 — Three-tier presets, half-resolution Low AO, stabilized outer shadow
  cascades, and selective FP16/LDS specialization (S3D-6, AR-3, D-48, D-52,
  RD-6, 2026-12-18).** Measured on Apple M5 Metal at 1920×1080:
  (1) **Three-tier `RenderPreset` (`Low`, `Medium`, `High` default):** replaces
  the two-tier `Settings::low()` helper with unified `Preset` inheritance across
  `FsrQuality`, `ShadowQuality`, `AnisotropicFiltering`, `FogQuality`,
  `DynamicGiQuality`, `AmbientOcclusionQuality` (opt-in `Off` default), and
  `ScreenSpaceReflections` (opt-in `Off` default); `Antialiasing::Preset`
  resolves to `Fsr3` across all three tiers (with `Taa` fallback where
  unsupported), scaling `FsrQuality` (`Performance`/`Balanced`/`Quality`) and
  `SceneResolution::Preset` caps (`1.0`/`1.5`/`1.75`). Measured monotonic GPU
  scaling on `opaque-hall` (TAA fallback): `Low` **3.836 ms** → `Medium`
  **5.273 ms** → `High` **6.835 ms**. Live probe refreshes preserve the primary
  frame's scene-wide anisotropy so secondary lower-preset views never churn
  material bind groups.
  (2) **Half-resolution bilateral-upsampled `AmbientOcclusionQuality::Low`:**
  evaluates one visible full-resolution receiver per 2×2 block (alternating
  nearest/farthest by fixed block parity, excluding sky) into `ceil(W/2) ×
  ceil(H/2)` targets (18 B/px vs 24 B/px full-rate), fused in a dedicated
  `resolve_from_half` entry point (12×8 raw tile → 3×3 bilateral pre-filter in
  unclamped 0..1.5 range → direct 128-thread 4-tap symmetric view-space
  plane-distance + `max(0, n·n_i)^4` bilateral upsample + affine-invariant
  4-point AO-11 contrast floor + explicit unsupported-receiver history
  rejection). Separating `resolve_from_half` from `resolve_from_working`
  prevents Metal from reserving unused half-res LDS on checkerboard pipelines
  (recovering `+0.25 ms` regression). Measured `preset-low` AO **1.165 ms** vs
  `preset-medium` **1.272 ms** and `preset-high` **1.477 ms** (and stationary
  temporal RMS `0.00229`, matching `High`).
  (3) **Stateless stabilized outer directional shadow cascades (`S-37`):**
  non-reflected camera cascades `index >= 2` under fixed filtering
  (`ShadowFilter::Hardware | ShadowFilter::Gaussian`) reserve their 17-texel
  sampling/rounding margin in the integer cascade diameter, snap X/Y
  independently to an origin-anchored `diameter / 32` whole-texel grid (falling
  back to nearest-texel snapping), and round Z outward on the coarse grid.
  Feeds directly into `S-37` with zero temporal staleness; temporal cascade
  staggering rejected for violating `S-37`. Measured on `shadow-cascades-static`
  (3,200 static casters, moving camera): **5.923 ms** / **25 draws** vs
  `shadow-cascades-static-soft`: **8.944 ms** / **45 draws** (`-44%` draws).
  (4) **Optional `SHADER_F16` (`D-48`) & FP32 in-place Velvet filter:**
  `graphics_device::features` negotiates `SHADER_F16` where supported (matching
  `sgl-webgpu`'s bidirectional `shader-f16` mapping) and `shading::compose_precision`
  narrows bounded workgroup storage (`lpfloat`) in AO `temporal.wgsl` (`-0.8%`
  to `-2.7%` across all scenes) and Velvet `resolve`. Narrowing Velvet
  `filter.wgsl`'s input cache to `f16` was rejected in AR-10 review because
  double-quantizing bilinear HDR samples before `ssr_confidence` degrades
  mixed-colour HDR confidence (`1.0 → 0.14`); replacing `temp_cache` with
  in-place FP32 reuse of `cache` dropped LDS from `4,928 B → 3,136 B` (< 4 KB)
  and achieved **0.465 → 0.313 ms (`-32.7%`)** with bit-exact FP32 precision.
  Rejected/deferred: `MULTI_DRAW_INDIRECT_COUNT` (No-go: draws are already
  batched to ~5–10 indirect commands per cascade and unsupported on Metal/WebGPU,
  `D-180`) and `SUBGROUP` (Defer: `naga 30.0.1` marks `enable subgroups;`
  unimplemented and `sgl-webgpu` omits subgroup mapping).

- **D-245 — Generated audio and clip regions.** A game can synthesize a
  finite buffer or select several hits from one file. Register PCM in the
  same named clip cache as decoded files and select a half-open interval per
  voice. Store time so a browser that resamples a file during decode still
  selects the intended hit. Resolve to the nearest available frame at play
  time. The game supplies the source rate for frame-based cues and owns
  synthesis, randomness and layering. Chromium can interpolate into the next
  hit at fractional rates even with a scheduled end. Isolate partial regions
  in bounded, reusable Web Audio buffers. Native voices share the original PCM.

- **D-246 — Primary directional light on `SurfaceContext` and `EffectContext` (2026-12-19, #1155).**
  Expose `sun_dir: vec3<f32>` and `sun_color: vec3<f32>` on `SurfaceContext` and
  `EffectContext` from one shared 32-byte `PrimarySunUniform` / `PrimarySun`
  composed into both `Frame` and `HdrEffectFrame`, resolved once per view in
  `view::frame_uniform` over the already-packed `directional_lights` array.
  Select the first active directional light in `FrameInput::directional_lights`
  order (`illuminance > 0`, independent of brightness or shadow casting):
  `sun_dir` is the unit world-space vector toward the light, and `sun_color` is
  linear RGB normal-incidence illuminance (`color * illuminance`, already
  attenuated by atmospheric transmittance and visible disc fraction under
  `FrameEnvironment::Sky`; an active black light keeps its direction and returns
  black). When no active directional light reaches the view, both are zero.
  `SkyLayerContext::sun_dir` stays unchanged (above-atmosphere slot-0 direction
  with `+Y` fallback) because sky layers author celestial features independent
  of horizon attenuation. Materials whose `material_surface` reads `sun_dir` or
  `sun_color` (`Shader::reads_sun`) treat any bit change in the view's resolved
  primary sun since the last finished frame as `ShadingChange::Edited` (M-16,
  U-11), and alpha-masked sun-reading casters key directional cascades (S-37)
  and local shadows (S-29, S-30) on those six bits.

- **D-247 — G-buffer normals and `MOTION.a` surface mask payload for HDR effects (2026-12-19, #1149).**
  Expose `effect_normal(uv) -> vec3<f32>` and `effect_mask(uv) -> u32` in
  `hdr_effect_contract.wgsl`, together with `Scene::set_instance_effect_mask(id, mask: u8)`
  carried in the trailing `u32` word of `ObjectUniform` (preserving the 176-byte
  stride, default `0`, written in place with no ray rebuild, material
  invalidation, or temporal footprint). Rather than adding a new render target,
  pass, or MRT byte cost, transport the 8-bit surface mask (`0..=255`) and a
  reserved masked-sprite marker (`MOTION_MASKED_SPRITE_PAYLOAD = 256u`) in
  `MOTION.a` (`Rgba16Float`) using an exact signed binary16 integer encoding
  gated on `FRAME_HDR_EFFECT_MASK` (derived from `Effective::hdr_effect`):
  `1 + payload` when depth motion is valid (`1..=257`, always `> 0`) and
  `-payload` when invalid (`-256..=0`, always `<= 0`, `+0.0` for `0`), leaving
  `MOTION.a` as exact `0.0` / `1.0` when no HDR effect runs and keeping every
  existing temporal consumer's `motion.w > 0.0` validity check intact. Bind the
  existing opaque normal, opaque depth, receiver normal, and motion textures at
  HDR effect group 0 bindings 6–9 (7 built-in sampled textures total, leaving 9
  game texture slots on the 16-texture Basic floor and 41 on the 48-texture
  Extended threshold), sharing one clamped render-size texel helper across all
  geometry accessors so FSR3 render-vs-scene scaling stays aligned. Both
  `effect_normal` and `effect_mask` test reversed-Z surface depth `<= 0` before
  decoding normals and return zero on sky and masked sprites; nearer blended
  reflection receivers supply their traced-lobe normal and receiver mask.

- **D-248 — `VRMC_springBone` 1.0 centre-space history, shared sheet collider intersection, and cone-over-collision precedence (2026-12-19, #1153).**
  Extend SGL3D's CPU spring-bone solver (preserving D-100's fixed-step
  integration, reach-circle collision, length scaling, and Chebyshev-net
  sheets) with one shared compiled representation serving both imported
  `VRMC_springBone` 1.0 descriptors (`Rig::springs` via
  `SpringBones::from_rig`) and manual uniform `Chain` definitions
  (`SpringBones::new`): (1) When a spring names a `center` node (its first
  joint or an ancestor outside any other spring's joint path), both Verlet
  tail samples are stored in that centre node's animated space (sampled before
  spring rotations) and mapped into world space for integration, constraints,
  and sheet rounds before mapping back, so moving the character with its
  centre produces zero inertial lag while motion relative to the centre keeps
  natural lag and `reset()` clears centre history. (2) Each `Sheet` link
  between two endpoint chains collides only against the deduplicated
  intersection of those two chains' effective collider sets in authored order,
  preventing a collider excluded from one chain from pulling the other through
  the link while preserving full-set collisions for manual `SpringBones::new`.
  (3) When a chain or spring sets `max_angle` (`0..=π`), each bounded
  `COLLIDER_ROUNDS` pass alternates collision projection with cone projection
  around the bone's parent-transformed animated direction and ends on the cone
  (including in sheet restoration rounds and interpolated pose output), so
  bone length and `max_angle` take deterministic precedence whenever a
  collider and cone limit conflict.

- **D-249 — Particle appearance and velocity sprites (2026-12-19, #1151).**
  Extend D-238's dense list without increasing bandwidth or losing previous
  positions. Reconstruct independent birth variation only where needed from
  the emission word, never a compacted index. Keep velocity in a separate
  stream so ordinary sprites retain their layout. Project onto the camera
  plane to keep the existing sort order and share the metric intersection
  fade with glow. Use the existing billboard and particle maths on both tiers.

- **D-250 — Programmable glow batches (2026-12-19, #1152).**
  Keep caller-built triangles and metric intersections. Follow Wicked Engine
  4323a33's trail blend choices with SGL's particle states and mask conventions.
  A fragment contract avoids inventing mesh attributes and history for trails.
  Sort whole blended batches alongside sprites, leaving finer splits to games.

- **D-251 — Lit toon materials (2026-12-19, #1148).**
  Adapt Three.js r185's diffuse gradient to incident light after visibility.
  Cap both bands at the physical response to avoid grazing and shadow leaks.
  Spend only remaining diffuse energy on a fixed Fresnel rim under the first
  sun. Split ambient inline for reduced screen AO to preserve map occlusion
  without enlarging the G-buffer. Keep physical DDGI transport so bands
  neither compound across bounces nor bias delayed shadow sampling.

- **D-252 — Material outlines (2026-12-19, #1150).**
  Draw opted-in expanded back faces at the end of camera Opaque, after ambient
  occlusion. Reuse the original geometry and deformation, with separately welded
  extrusion directions and both submitted position slots for motion. This
  preserves depth, fog and temporal processing without adding ink to shadowing or
  ray geometry. Retain the selection overlay for view-local selection and leave
  screen-space creases to HDR effects.
  Adapt Three.js r187 projected back faces and Godot 4.7.2 equal-position
  accumulation with deformation-aware welds and output-pixel clamps.

- **D-253 — Compact static scatter (#1156).** Adopt Godot's affine MultiMesh storage and Wicked
  Engine's GPU distance rejection inside SGL3D's existing draw lists. Spatial chunks bound
  rejection work. Exact-size instanced mesh draws avoid padding every small placement to a
  section. Apply a continuous post-displacement scale about the pivot so depth, masked
  coverage, casters and previous-frame geometry agree without introducing stochastic
  coverage. A batch owns its placements together and excludes ray and probe geometry. Keep
  independently editable objects on the existing instance path.

- **D-254 — Character motion from Option E (2026-12-20).**
  Extract the working 60 Hz motion matching loop from sgl-tech ab71397
  (MIT, Steve Pryde) into SGL3D content. Replace the unreleased neural
  inference and zero-incoming-velocity transition paths. Preserve full
  precision, exhaustive ordered search, discrete two-sample transitions
  and solved-pose feedback together. A single changed winner alters later
  observations. Prioritise identical decisions and displayed movement over
  database compression. Games own intent, collision resolution, rig-specific
  presentation and playback clocks. Clip layers and IK operate on the same
  pose. No renderer change.

- **D-255 — Velox as a separate 3D crate (2026-12-20).** For a game such as
  a coastal exploration game, use the forward renderer proven in the Velox
  Thalassa tour to shade instanced scenery and animated water at native
  resolution without a bake or temporal history. Its light model, material
  programs and costs differ from SGL3D. Selecting a Cargo dependency keeps
  each renderer's settings explicit and avoids silently dropping unsupported
  features. Share wgpu and the game-owned frame boundary. Leave SGL3D,
  the game loop and unrelated crates independent. Both renderers use
  `sgl-wgsl` for the same counted-loop rule on game shaders. Each owns
  its shader interface, error reporting and GPU passes.

- **D-256 — One character tick (2026-12-20).**
  Preserve D-254 arithmetic and move its sequence into CharacterAnimator.
  Replacing the three independently callable phases prevents observing
  ungrounded feet or advancing twice without feedback. A locomotion row and
  an authored action feed the same transition history, world resolution,
  support and observation. Switching sources changes eligibility without
  teleporting the actor. Intent, collisions, authored content, masked
  layers and rig-specific secondary motion stay with the game. Keep the
  original held-out recording, ordered database, character binding and
  independent expected poses in the unpublished test package. Games
  supply their own rigs, knee and shoe axes and compatible motion data.
  Bake searchable rows from the same grounded takes that an actor can
  play. Keep feature calculation in SGL and character authoring outside.

- **D-257 — Indexed character motion and SGMM v1 (2026-12-21).**
  Amend D-254's storage and scoring rules. Keep D-256 tick sequencing.
  Replace float rows with ordered take lengths, original f32 features and
  roots, and block-quantized hips, support and smallest-three rotations.
  Actors decode into two reusable buffers. Weight rows once at load and
  queries once per search before subtracting. Adapt Daniel Holden's MIT
  [Motion-Matching bounds](https://github.com/orangeduck/Motion-Matching/blob/57b7250/database.h)
  to prune only provably losing ranges in source order. Preserve strict
  ties, continuation and exclusions. Require exact held-out selections
  and cuts and measure movement error against the independent capture.
  Re-bake old assets. No alternate format or search setting.

- **D-258 — Adapt the pose after resolution and warp action proposals before it (2026-12-21).**
  Keep four opt-in strengths, one shared pelvis drop and world anchors outside D-256 history.
  Reproject remaining action motion from actual travel so collisions and moving goals compose.
  Retain Blend over [Holden’s Dead Blending](https://theorangeduck.com/page/dead-blending) (22-tick window matched to Blend’s 1% static residual, smoothstep, 5.5-tick velocity half-life).
  Blend → Dead, cuts every 1/2/4/7 ticks, pooled hip X (m) and yaw (rad) RMS third difference 0.01604118 → 0.00245605, peak 0.07191253 → 0.00956011.
  Peak cut velocity error (m, rad per tick) (7.45e-9, 2.38e-7) → (0.0008944, 0.0048714). Both allocated zero.
  ±179°, 180°, ±181° turns peaked at 0.374289 → 0.217016 rad/tick, wrist/ankle acceleration 0.151774/0.023403 → 0.030054/0.004754 m/tick², three reversals each.
  Entry/interrupt/cancel hip steps (mm) 4.000/7.663/−10.457 → 4.228/3.793/−0.796. Settled within 1 mm and 0.01 rad in 17 → 19 ticks, overshoot 10.272 → 0 mm, plant drift 0.02478 → 0.01711 mm.
  Replay matched 600 → 104 rows and 600 → 96 cumulative counts (22 → 27 cuts). Dead missed hip tolerance at tick 32.
  The 84.7% jerk reduction does not justify losing discrete velocity continuity and replay. Delete the candidate and harness.

- **D-259 — Generate biped motion inside the existing character tick (2026-12-22).**
  A small per-skeleton CPU model trades exact recorded selection for continuous
  steering without a resident search database. Keep matching for captured takes.
  Compile joint roles and shoe geometry offline. Reuse D-256 transitions and
  contact solving across refills and actions. Keep game decisions in the caller.

- **D-260 — Share biped controls and group actions by three (2026-12-22).**
  Extract the timing and pose adjustments of sgl-tech b3267c7 (MIT) into
  content/animation. Games can use the 60 Hz controller or compose its
  parts around their own cues. Keep the trained decoder shape and divide
  larger move sets into banks to bound active inference work. Trade extra
  resident weights for preserved performance on the first bank. No new
  rendering pass, history, platform feature or frame allocator.

- **D-261 — Separate moving receivers from structural diffuse transport (2026-12-24).**
  Characters receive dynamic GI without disturbing probe history. Doors and
  other moving blockers opt into transport with `Mobility::MovingStructure`.
  Use purpose masks on existing ray structures and project local shadows
  to limit edit response. Keep one moving population for draws and scheduling.

- **D-262 — Automatic voxel diffuse GI (2026-12-24).**
  Replace DDGI convergence and placement with deterministic camera-following
  voxel cone tracing (Wicked 4323a33, Godot ed1daf0). Keep XeGTAO independent.
  `DynamicGiQuality` defaults to `Off`. `Preset` follows the render tier.
  Low injects direct light and emission into 3 × 32³ cells. Medium (4 × 32³)
  and High (4 × 48³) add a same-frame second bounce. Six diffuse sky axes
  update immediately, even with dynamic GI off. Preserve the emitting area
  of an overlay on dark geometry. When a cell contains two separated
  layers, account for the coverage of the one in front. Overlap signed
  depth samples to stop thin opaque sheets. Reuse unchanged lighting and
  dispatch only occupied faces on a relight.

  Gather radiance, opacity and raw sky visibility once per occupied 2×2
  block. Reconstruct by plane distance and normal agreement. Reuse sky
  visibility within the narrower lobe and trace unsupported samples
  directly. Apply the receiver's roughness, sky scale, light grid and
  ambient floor at full resolution.
  Directly sampled pixels match inline light to half-float rounding.
  Compare reconstruction error to one pixel of inline spatial variation.

  All emissive geometry uses the same cone quadrature. The former DDGI
  path sampled up to 32 panels explicitly with multiple importance sampling.
  High's six cones are less accurate for finite emitters. Against the
  independent polygon and area integrals across still, pan and cut frames,
  peak/RMS relative error reached 0.5426/0.2707 for fissures and
  1.7803/0.9292 for the narrow strip. The measured regression bounds are
  0.56/0.28 and 1.80/0.95 respectively. The square behind glass measured
  0.81784 versus 0.55413 (48% error, 50% bound). The partly visible copy
  measured 0.12057 versus 0.11537. Preserve the 10% partial-visibility
  bound, 1% leakage limits and the motion limits. The strip's largest
  view change was 0.0976 peak and 0.0083 RMS, with zero still-frame swing.
  Step 2 (#1158, Hybrid 3D Radiance Cascades) targets sharper directionality
  for finite emitters.

  Bistro Daylight street, Apple M5, 1920×1080 split, High preset, 60 warmup
  and 60 measured frames per run. Moving uses the same `--motion` pan
  on both backends. GPU medians in ms before → after the receiver and
  transport fixes. A dash means the pass did not run. The deferred
  resolve and surrounding passes overlap. A zero timestamp does not
  mean zero cost. Compare full frames, since pass medians cannot be added.
  The quarter-size gather did not produce a fourfold speedup. Off also
  slowed on both backends. Static High minus Off fell from 15.88 to 14.16
  ms on Metal and rose from 14.94 to 16.12 ms in Chromium. Moving High
  minus Off changed from 21.32 to 21.98 and 21.63 to 21.43 ms respectively.

  | Backend, camera, GI | Frame | Deferred resolve | Source completion | AO | SSR inputs |
  | --- | --- | --- | --- | --- | --- |
  | Metal static Off | 17.34 → 21.03 | – | 0.88 → 0.89 | 1.75 → 1.53 | 0.00 |
  | Metal static Low | 20.56 → 22.39 | 0.00 | 2.52 → 3.32 | 3.77 → 1.99 | 0.00 |
  | Metal static Medium | 25.18 → 27.03 | 0.00 | 1.44 → 4.25 | 5.25 → 3.37 | 2.74 → 0.00 |
  | Metal static High | 33.22 → 35.19 | 0.00 | 7.37 → 5.48 | 7.08 → 4.58 | 0.00 |
  | Metal moving Off | 19.46 → 21.71 | – | 0.89 → 0.90 | 1.54 → 1.50 | 0.00 |
  | Metal moving Low | 23.91 → 26.16 | 0.00 | 0.88 → 3.39 | 3.81 → 1.61 | 1.91 → 0.00 |
  | Metal moving Medium | 28.58 → 31.08 | 0.00 | 0.47 → 1.79 | 5.18 → 6.03 | 3.81 → 2.88 |
  | Metal moving High | 40.77 → 43.69 | 0.00 | 0.50 → 1.98 | 6.98 → 9.03 | 7.29 → 4.05 |
  | Chromium static Off | 13.70 → 14.81 | – | 0.07 → 0.59 | 1.57 → 1.44 | 0.92 → 0.33 |
  | Chromium static Low | 17.96 → 19.60 | 0.00 | 2.23 → 2.49 | 3.54 → 3.74 | 0.00 |
  | Chromium static High | 28.64 → 30.93 | 0.00 | 6.42 → 4.33 | 6.49 → 8.00 | 0.00 → 0.13 |
  | Chromium moving Off | 15.73 → 17.04 | – | 0.00 | 1.25 → 1.57 | 0.92 → 0.98 |
  | Chromium moving Low | 21.23 → 23.13 | 0.00 | 0.72 → 1.38 | 3.34 → 3.67 | 1.84 → 1.38 |
  | Chromium moving High | 37.36 → 38.47 | 0.00 | 7.01 → 4.52 | 3.41 → 7.86 | 0.00 |

  Stationary frames reuse lighting. Moving update timings below exclude
  frames without that pass. Each moving High run had one scroll frame,
  so its compaction and voxelization values each represent a single frame.

  | Moving | Direct | Structural opacity | Filtering | Second bounce | Compact | Voxelize |
  | --- | --- | --- | --- | --- | --- | --- |
  | Metal Low | 0.99 → 0.97 | – | 0.05 | – | – | – |
  | Metal Medium | 0.53 → 0.60 | 0.14 | 0.07 | 0.41 → 0.49 | – | – |
  | Metal High | 1.97 → 2.42 | 0.51 | 0.21 → 0.23 | 2.02 → 2.45 | 0.04 → 0.03 | 10.47 → 10.88 |
  | Chromium Low | 0.92 | – | 0.07 | – | – | – |
  | Chromium High | 1.84 → 2.23 | 0.46 | 0.20 | 2.16 → 2.62 | 0.07 → 0.00 | 18.87 → 19.46 |

  Supersedes the DDGI parts of D-158, D-169, D-177, D-178, D-186,
  D-197 and D-208–210.

- **D-263 — Stylized water controls and presets inside `WaterMedium` (2026-12-26).**
  Extend SGL3D's unified `WaterMedium` and `waterline` resolve with `WaterStyle`
  and `WaterPreset` (`Realistic`, `CelShaded`, `UkiyoE`, `Bioluminescent`,
  `Synthwave`, `Lava`, `Ice`, `Swamp`), adapting the MIT-licensed Wobble FX
  surface styles (`dxu/wobble-fx` `2b83681`, `surface.mjs` and `looks.mjs`) and
  David Hoskins' MIT hash into `shading::water_style` (one 256-byte uniform
  binding, compile-time loop caps per `AR-12`, zero steady-state allocations per
  `AR-14`). Neutral defaults (`WaterStyle::default()`) clear `BASIN_STYLIZED`
  so existing realistic water renders identically while skipping stylized shader
  evaluation, CPU packing, and style uploads (active basins retain one 256-byte
  uniform buffer). Evaluate procedural antialiasing from the analytical
  ray-projected pixel footprint in basin-local XZ (uniform-control-flow safe for
  WebGPU, seam-free at shorelines, and invariant across `Scene::move_origin`).
  Keep screen-space post effects (`pixel_size`, full-scene outlines) out of the
  water pass.
