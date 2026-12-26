# SGL3D surfaces, materials, reflections, and binding tiers

Part of [SGL3D architecture](../sgl3d-architecture.md#designs-that-span-stages).

## Opaque and masked surfaces

The forward pass computes direct light and records ambient light separately.
Where [dynamic GI](gi-fog-and-sky.md#dynamic-diffuse-gi) is deferred, it records
the surface response for source completion. The view gathers voxel radiance, opacity and directional sky
visibility for one opaque receiver per 2×2 block. Completion reconstructs
radiance and opacity with bilateral weights and reuses sky visibility only
for compatible directions and roughness. Evaluate unsupported samples
directly. Apply environment scale, grid and ambient floor per pixel. Completion adds
environment specular and reflections from the G-buffer. It applies ambient
occlusion to the ambient light (environment diffuse, hemisphere fill,
the runtime light grid, dynamic GI and the ambient floor), weighting its diffuse share by the
multi-bounce of the visibility
(below), and the specular multiple
scattering it carries by the base lobe's specular occlusion, as Filament
ef1a133 occludes its energy-compensated specular
(`surface_light_indirect.fs` evaluateIBL), as completion
already occludes environment specular. The visibility it applies is the
lesser of the frame's ambient occlusion and the material's occlusion map,
which the G-buffer's F0 records ([G-buffer](shared-contracts.md)), as
Filament ef1a133 (`surface_light_indirect.fs` evaluateIBL), Bevy 9d12036
(`deferred_lighting.wesl`) and Godot b130438 take `min(ao, ssao)`; a
frame without ambient occlusion takes the material's alone. Bevy, Godot, Filament and Wicked
occlude only indirect light by default (Bevy 9d12036
`pbr_fragment.wesl:538-548`, Godot b130438
`scene_forward_clustered.glsl:2100-2267`, Filament ef1a133
`surface_light_indirect.fs:780-812`, Wicked 4323a33
`lightingHF.hlsli:49-50`), an additive term, so occluding it after shading
equals occluding it in shading; Bevy's deferred path does it in a screen
pass over its G-buffer (`deferred_lighting.wesl:65-77`). Their forward paths
occlude while shading, after a depth prepass; SGL3D draws none, since on the
consumer's route a prepass costs more than it saves (#393). Occluded
ambient diffuse light bounces between
the surfaces that hide it: it takes GTAO's multi-bounce of its visibility
on the surface's diffuse colour (Jimenez et al. 2016; Filament ef1a133
`surface_light_indirect.fs:811`, `multiBounceAO(diffuseAO,
pixel.diffuseColor, Fd)`; Bevy 9d12036 `deferred_lighting.wesl`,
`ssao_multibounce`; Godot's `MULTI_BOUNCE_OCCLUSION_ENABLED`), which
`occlusion_diffuse` in `shading/occlusion.wgsl` alone owns
([D-110](../decisions.md)). The pass applies it on each channel where it
occludes; completion, which has no albedo in the G-buffer, on the one
albedo the pass records in lit colour's alpha
([G-buffer](shared-contracts.md)): the diffuse colour's mean weighted by
the ambient diffuse light it bounces (`occlusion_albedo`), which keeps
the occluded light's luminance where the fit is not clamped. A masked
material is opaque with a discard, applied in every geometry pass, in
shadows and at ray hits: Bevy's `alpha_discard` and its shadow casters'
(`MAY_DISCARD`), after a fragment's last derivative. The portable ray
traversal's one acceptance predicate rejects cut-out texels, so nearest,
any-hit and visibility queries agree.

Both opaque lighting forms evaluate the draw's material at geometry depth. Toon
shading requires no material lookup or G-buffer extension. An opaque toon material
with reduced diffuse screen occlusion takes its indirect light inline and records
only the screen-occludable diffuse share for completion. The remaining diffuse
share takes material occlusion alone. Both shares use the same packed material
visibility, scalar bounce albedo and reconstructed multiple-scattering split as
the unsplit light, so changing the strength with screen AO off preserves colour.
With screen AO on, completion applies its existing G-buffer luminance split to
the remaining ambient light. Specular occlusion and bent normals are unchanged. Blended surfaces, reflected views and probe captures use the same
visible response with their existing visibility inputs. Ordinary draws retain
their existing programs and resource budgets in mixed scenes.

## Water caustics

`Settings::water_caustics` selects Off, Low or High. Each source sample
weights incoming sunlight by projected area relative to a horizontal cell,
`max(dot(n,L),0)/(n.y * L.y)` for unit normal and direction toward the sun.
Limit the ratio to seven at grazing incidence. Subtract Fresnel reflection
and Beer–Lambert absorption along the refracted path. At matching indices
only absorption remains. Integrate the translated subcell footprints over
receiver texels, losing only the portions beyond the walls. Accumulate
overlapping footprints and soften peaks.
Interpolate in depth over the supplied interval below the lowest trough.
Only camera opaque and masked lighting multiplies the selected light's
radiance there. Other lights, ambient, emission, probes and ray hits
are unchanged. This approximates a shallow pool without underwater ray
occlusion or multiple scattering. See [D-234](../decisions.md).

## Blended surfaces

Sorted, in the transparent stage, writing no depth,
motion or G-buffer. They use the same lights, shadows and environment through
the shading library: the camera's lit group 0 (its clusters, the frame's
shadows and the installed probes), with the probe and sky specular captures
and ray hits add, and fog themselves as the stage's other draws do. The
camera's blended population is sorted back to front by the view depth of
each drawn mesh's bounds centre, as Bevy's `Transparent3d` phase sorts, and
drawn before additive effects and mist, by a pass that tests the opaque
depth without writing it and, while the frame has the temporal masks
(Frame item 9), writes the reactive mask
(alpha, at most 0.9 also where draws overlap, as AMD documents) and its
transparency and composition mask (alpha, as AMD's sample writes for
translucency). They blend
premultiplied (one, one minus source alpha), in both of Filament
ef1a133's modes (`Filament.md.html`, Transparency): a material that
`keeps_specular` is Filament's `transparent`, its base colour, diffuse
transmission colour and emission premultiplied by its alpha before it is
shaded, so alpha fades its reflected and transmitted diffuse light and
emitted light alone and its specular, coat and traced reflection keep
their strength; any other is `fade`, glTF's coverage,
which glTF `BLEND` loads (gltfio's mapping), all its light premultiplied
after shading; both fog the covered share alone (`frame_fog_premultiplied`),
which in `fade` departs from Filament, whose fade adds its in-scatter
whole (`surface_main.fs` 83–84), and keeps SGL3D's coverage blend as it
was.
Blended geometry, blended sprites, blended glow and blended particles use
premultiplied alpha over. Mist and additive effects keep their own blending. They
cast no raster shadow
and rays pass through them by default, as Godot leaves alpha-pass materials out of its
shadow passes; probe captures, which run the opaque stage, do not show
them.
*Transmission.* A material with transmission (`KHR_materials_transmission`,
with `KHR_materials_volume` and `KHR_materials_dispersion`) is drawn with
the blended surfaces whatever its alpha mode, its alpha covering as the
mode says (whole where it is opaque, a masked one's cut-out texels
discarded), as three.js r185 puts a transmissive material in its
transparent list (`RenderList.js` 312) and Bevy 9d12036 in its
transmissive phase (`material.rs` 1741–1748), after the opaque frame.
This is an RD-2 departure from both, which write its depth and cast an
opaque shadow: here, as every blended surface, it writes no depth or
G-buffer, takes no ambient occlusion and casts no shadow (coloured and
tinted shadows are not built), rays pass through it, so world-space
reflections, dynamic GI and ray-traced shadows see what lies behind, and
probe captures leave it out; moving glass that is not a receiver has no
motion vectors, so TAA, FSR and motion blur reproject what is seen
through it by what lies behind it, and a game that wants its motion makes
it a `Blend` receiver, which writes depth and motion; and a transmission
map's zeros leave the whole material blended, so glass takes a material
of its own. A volume (thickness above 0) draws its front faces alone, so
water is not seen from below. Its light is three.js r185's
`getIBLVolumeRefraction` (`shading/transmission.wgsl`, after the Khronos
sample viewer): the refracted ray crosses the thickness, scaled by the
instance, and where it leaves the volume, projected through raster's own
clip transform, jitter included, it reads the frame behind, filtered by
N8's mipped bicubic at a level its roughness sets (log2 of the copy's
width times the roughness, by the IOR's share), a whole level read once;
where that exit point does not project in front of the eye (its clip w is
not above 0: a shading normal that faces away from the view, or a
thickness that carries the ray past the eye), or the opaque surface the
copy holds at its texel lies in front of the fragment by more than a
relative 1e-4 of the fragment's view depth (the opaque depth, read
through `view_depth.wgsl`), it reads the frame at the fragment's own
pixel, unrefracted, an RD-2 departure from three.js, which samples
whatever the copy holds there, so an opaque object in front of glass
showed inside it ([D-116](../decisions.md)); its transmittance is the
diffuse colour times Beer-Lambert's attenuation over the ray's length;
`(1 - F)` of it passes, F the split-sum Fresnel at the view; dispersion
traces each channel at its own IOR, (ior - 1) × 0.025 × dispersion either
side of the green's, red clamped to at least 1 (KHR_materials_dispersion
README 135), a loop of exactly three. The transmitted light takes the
share of the diffuse lobes its transmission sets, under the sheen by
`surface_sheen_scaling` and under the coat, and joins after the surface's
fog, the copy already fogged to its depth as the blend's destination is.
That fog scatters its light over the share of the pixel that takes none
from behind, each channel's own: the coverage less what the transmission
passes of that channel, `(1 - F)` times the transmittance, since the
copy's light already holds the fog in front of the surface by exactly
that share, so the fog in front of tinted glass keeps its colour (D-116).
The frame behind is the transmission copy:
on a device of the Extended binding tier, in a frame whose blended list
holds a transmissive material, the draw onto the composed frame first
copies it, in its format (Rgba16Float) at the render size, and builds its
mips to one texel, each the level above sampled bilinearly at its texel
centres, as three.js r185's WebGPU backend builds a framebuffer copy's
mips (`ViewportTextureNode.js`, `WebGPUTexturePassUtils.js`), in one
compute pass where three.js draws a render pass a level (D-174); allocated
in the first frame that needs it and after a resize, as heat
distortion's snapshot is, it keeps no history, and frames without a
transmissive material neither copy nor pay. It holds the opaque frame,
sky and reflections, as three.js's WebGL transmission target holds its
opaque objects alone (`WebGLRenderer.js` 1973): blended surfaces, effects
and other transmissive surfaces behind a transmissive one are not seen
through it. Where the copy holds the frame a transmissive surface covers
its pixel by its coverage; where none does (the Basic tier, and the draw
into the reflection input, which comes before the copy, so screen-space
reflections see this form) it falls back to the specular-preserving
blend, as KHR_materials_transmission advises (README 235): it covers its
pixel by its coverage less the share it transmits, the mean over channels
of `(1 - F)` times the transmittance, so the light behind passes
unrefracted and unblurred, dimmed as the refracted light is (three.js's
`transmittanceFactor` takes the transmittance's mean alone; `(1 - F)` is
an RD-2 departure, which passes what the refracted light carries). Its
fog's in-scatter is over that share, one for every channel as the blend's
is. The reactive mask takes the
share of the pixel's light a blended surface gives itself, which AMD
documents as an alpha-blended surface's alpha: its coverage less what it
transmits, and where it keeps its specular one minus (1 - that) times
(1 - its mean split-sum reflectance, its coat over its base), the share
its unfaded reflection gives where the light behind it is alike; the
transparency and composition mask takes its coverage, the whole pixel of
a transmissive surface, whose refracted light follows no motion vector
(AMD's `super-resolution-upscaler.md` 131–132). Decals project onto a
transmissive surface's diffuse colour, and so tint what it transmits. A
material with a shader drives its transmission per fragment: its surface
function's transmission, thickness, attenuation, IOR and dispersion feed
the one transmitted light, and its IOR and specular strength its
dielectric F0 (`material_surface_f0`); its scene depth, on the Extended
tier, is the opaque depth, which holds no blended surface, receiver or
effect ([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages)).
## Receivers

A blended material the game marks
`AlphaMode::Blend { receives_screen_space_reflections: true, .. }` (glTF
loads blended materials unmarked) receives the frame's screen-space
reflections as the surface at its pixels. The game supplies the receiver
as it supplies any surface: its mesh, the normals it animates (its
material's normal layers, which move with the frame's time and upload
nothing, so a static instance can hold them; or a caller-generated mesh
replaced with `set_model`, or a deforming instance), and its material's
roughness, F0 and coat; simulation, level and animation policy stay in
the game. SGL3D owns the rest. Godot, Bevy, Wicked Engine and Filament
trace opaque surfaces only (Godot b130438 `render_forward_clustered.cpp`, SSR before
the colour passes and none for `RENDER_LIST_ALPHA`; Bevy 9d12036
`ssr/mod.rs`, deferred only; Wicked 4323a33 `objectHF.hlsli`, `texture_ssr`
under `#ifndef TRANSPARENT`, water from a planar `texture_reflection`;
Filament ef1a133 `surface_light_indirect.fs`, `BLEND_MODE_OPAQUE ||
BLEND_MODE_MASKED`, a TODO to ray-march blended surfaces), so SGL3D
follows HDRP's practice for receivers (its `Receive SSR Transparent`
materials write transparent depth and motion vectors, its SSR pass runs
over them, and the transparent forward pass samples the result) with
its own methods, not a second tracer. The transparent stage's receiver
pass draws the blended list's receiver batches through the blended
draw's vertex entry with the frame's jittered projection: the surface
depth, tested strictly nearer and written, the traced lobe (the coat's on a coated
receiver, else the base's; an unlit receiver is never traced) into the
receiver layer, and unjittered motion into the G-buffer's. The screen-space
method then traces the receivers as it traces opaque surfaces, from the
same surface, at the same resolution, with the same cutoff and fade,
through the same accumulation, where HDRP forces its Approximation
algorithm without accumulation and a smooth evaluation on transparent
receivers; if animated normals trail, the fix belongs in the method's
rejection, not in a receiver path (AR-3). Drawing onto the composed frame,
a receiver fragment whose depth equals the surface depth at its pixel (the
vertex entry's `@invariant` position and the blended pipelines' primitive
and depth state, no bias, the same culling and clipping, make the equality
exact; the receiver pass tests strictly nearer where the blended draw
tests nearer or equal) composes the method's result into its traced lobe
by the one lobe formula, in place of that lobe's probe and sky specular,
which is the fallback; every other blended fragment, a receiver
behind it included, takes probe and sky specular as before. Into the
reflection input, the receiver draws as before. The blended pipelines'
group 3 lends the method's result, the surface depth and the method's
cutoff and fade from the effective configuration. The approximation and
its limits: the nearest receiver at a pixel is the surface, and alone
reflects; the receiver's reflection is scaled by its alpha with the rest
of its colour (glTF's coverage blend, as Godot and Bevy blend) unless it
keeps its specular ([Blended surfaces](../sgl3d-architecture.md#designs-that-span-stages)); the
transmitted background is blended under it, undistorted; what is seen
through a receiver reprojects and blurs by the receiver's motion, so a
receiver that moves against its background trails the background, not its
reflection (HDRP leaves that per material; SGL3D decides it once); the
trace sees this frame's reflection input, so a receiver reflected in another shows
its probe specular; world-space rays do not fill a receiver's misses;
glow of either blend, particles and mist never receive. A transmissive receiver (a
`Blend` one) composes both: the method's result into its traced lobe, and
the light transmitted through it from the copy, which under it holds the
opaque surface with its fallback specular. A receiver with a shader is
the surface its vertex function places, its traced lobe the normal and
roughness its surface function gives, and its motion from the vertex
function's two evaluations
([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages)).
## Reflections

Velvet uses one mirror direction per sample. Its spatial filter broadens hits but
cannot recover directions outside the image. Fade its contribution smoothly over
perceptual roughness 0.3–0.4 and stop the trace at 0.4, using DiligentFX Hydrogent's
perceptual limit and Godot's fade width. Trace, history, filter allocation, resolve
and composition share this limit. At half resolution, select the nearest
traceable receiver independently of the nearest blocker (R-23). Resolve only
from traceable taps, retaining misses among those taps to preserve confidence.
Rougher pixels keep the filtered probe and environment lobe. Crystal keeps its own stochastic reconstruction and cutoff. As before,
world rays fill misses within the selected method's range, and planar
pictures use the selected method's cutoff and fade.

Velvet and world rays share
`stages/reflections/temporal_reprojection.wgsl`: both history candidates
address one pixel grid without either frame's jitter, the reflection hit's
through the one matrix `reflection_camera::Camera::reprojection` composes
from the frame's camera and the camera history (D-115); candidates must be in bounds
before luminance chooses between them, and disocclusion compares both depths
in the previous camera's space, the receiver's by the G-buffer's depth
motion, as the ambient occlusion's temporal pass takes it, so a moving
receiver keeps its history as a static one does. Crystal's temporal pass
(`sgl-post-fx`, DFX-63) takes the surface's previous depth from the same
depth motion, the camera's reprojection only where it is invalid, and its
fallback search tries the reprojected position before its neighbours.
Crystal's intersection pass measures motion and previous visibility at the
reflected source. Spatial reconstruction combines that evidence across the
contributing rays. Temporal accumulation uses it with the receiver's motion
to weight the selected history.
`reflections/reprojection.wgsl` owns virtual
hit depth for both traces: extend the normalised view ray by the reflected
hit distance, as AMD FidelityFX Denoiser d7dfecb's
`FFX_DNSR_Reflections_GetHitPositionReprojection` does; Euclidean hit length
is not axial view depth. These corrections remain inside the reflection
stage and do not change its inputs or composition contract.
`reflections/velvet/godot_reflections_tone_map.wgsl` owns the encoding
Velvet's hits are accumulated, filtered and sampled in: Godot's luminance
tone map over the premultiplied radiance and, SGL3D's departure, the
confidence with it, with the weight a stored value carries and the
inverse. The trace writes it, the temporal pass accumulates it, the
roughness filter weighs its taps by the confidence it holds and the
resolve inverts it, so radiance and confidence are averaged by one set of
weights wherever hits and misses mix ([D-120](../decisions.md)). The
accumulated hits are the mip chain's first level: each half of Velvet's
history pair holds the chain in the frame that writes it, and the stage
reads the surface depth itself at full resolution, with no copy of either.
The chain and the history hold the levels Velvet's mip level reaches
below its cutoff (`velvet::targets::reachable_mips`), its hi-z every
level, which the trace walks; each chain records its levels as the
dispatches of one compute pass ([D-181](../decisions.md)).
Environment and probe specular always apply: source
completion adds them to the main view's opaque surfaces from probes culled
per screen tile, and captures, ray hits and blended surfaces add them in
shading from the probes a world grid, built when the probes are installed,
lists for their cell.
The collection lists baked probes first, then live ones
([Scene content](scene-content.md)), in one cube array and one metadata
buffer, whose `counts` hold the total and the baked count. Tile-culled
receivers walk every probe. Receivers without tiles walk their grid
cell's baked probes, then the live probes, at most `MAX_LIVE_PROBES`
(AR-12): the world grid covers baked probes only, so moving a live probe
writes its record and rebuilds nothing. With a live probe the array is
`Rgba16Float`, which the renderer can write, so compressed baked probes
and live ones are refused together. Both share a single binding.
Completion first takes the share of each surface's ambient light that
its visibility, the lesser of its material's occlusion and the frame's
ambient occlusion, hides out of the opaque colour (the diffuse share
by `occlusion_diffuse`, the multiple scattering by `occlusion_multiscatter`),
and occludes the environment and probe specular it adds: whenever XeGTAO
records a valid bent-normal cone (`ambient_occlusion.x < 1` and non-zero
`.yzw`), screen-space occlusion intersects a horizon-calibrated visibility
cone with each specular lobe's reflection cone (`shading/occlusion.wgsl`
`specular_ao_cones_horizon`, built on Filament ef1a133's `SpecularAO_Cones`
and `SpecularAO_Lagarde`, Jimenez et al. 2016 Section 4.2: calibrating the
unbent visibility cap radius via the cubic-smoothstep inverse of
`SpecularAO_Lagarde` so unbent grazing surfaces reproduce `SpecularAO_Lagarde`
continuously up to `visibility = 1` without Filament's full-sphere
`1 - cos_as` horizon-truncation step, while keeping full directional opening
and occlusion from XeGTAO's bent normal and Filament's
`smoothstep(0.01, 0.09, alpha)` fade that leaves mirror lobes at or below
perceptual roughness `0.1` unoccluded by coarse screen-space cones), while
non-directional material occlusion and volume sky visibility (and views
without a bent normal: ambient occlusion off, probe captures, ray hits and
blended surfaces) use `SpecularAO_Lagarde`, with GTAO's `f0` multi-bounce on
the base lobe ([D-186](../decisions.md), [D-189](../decisions.md)); full visibility occludes
nothing. Captures, ray hits and blended surfaces have no ambient
occlusion: `shade_lit` occludes their ambient light and environment
specular by their material's occlusion. Where dynamic GI lights a surface, its
sky visibility also multiplies the non-directional visibility for the sky's
share alone, in completion and inline shading alike
([Dynamic diffuse GI](gi-fog-and-sky.md#dynamic-diffuse-gi)). A
screen-space method traces the surface ([Surface](shared-contracts.md)),
converted at its adapter, and returns premultiplied radiance and
confidence ([D-17](../decisions.md)); world-space rays, from the opaque
surfaces, fill its misses and skip pixels under a receiver. Completion,
which evaluates every lobe's environment and probe specular for the
incident radiance, keeps the traced lobe's on its own at each pixel a
method may trace, fogged, with the fog's transmittance beside it; one
composition adds the opaque lobes over it, evaluating no probe, sky,
occlusion or fog again, and under a receiver gives the opaque
lobe its fallback alone, since the result there is the receiver's.
World-ray accumulation keeps no history at a pixel under a receiver,
whose motion is the receiver's, so the opaque surface a receiver
uncovers starts from its current rays, and the upsample's blur leaves
out a neighbour under a receiver, which holds no rays. The temporal pass
records which half-resolution texels hold rays (the opaque surface
traces and no receiver covers it), and the upsample's reads of them, at
the pixel and at each blur tap, take the hardware's bilinear read where
all four hold rays and otherwise those that do, renormalised as Godot's
half-resolution SSR resolve weights its four, so a pixel beside an
untraced surface or a receiver keeps its whole reflection (#811). Each
side of a silhouette or a crease keeps its own reflection (#815): the
resolve weighs reused rays by Godot's depth term, the temporal pass
records a texel at an edge where a neighbour falls below one half by
Godot's weight taken on its departure from a plane, and the upsample
reads a window holding an edge or a texel without rays by Godot's weights
against the reading pixel, one function owning them all. The
lobes' responses and directions, which lobe is
traced, the method's cutoff test and fade, and the formula response ×
(reflected × fade + fallback × (1 − confidence × fade)) have one owner,
`shading/specular_lobes.wgsl`, and their occlusion another,
`shading/occlusion.wgsl`,
which completion, composition (the first alone), lit shading (probe
captures, ray hits and blended surfaces) and the G-buffer's traced normal and roughness call.
A screen-space method's cutoff has one owner, which its trace, its
temporal pass and composition read.
Every lobe's response takes the reflectance at grazing incidence (F90)
KHR_materials_specular defines, the specular strength mixed toward 1 by
metallic (`surface_f90`), as Filament ef1a133's specular-factor path
defines it (`surface_shading_lit.fs` 81–92) and three.js 0.185.1
(`MeshPhysicalNodeMaterial.setupSpecular`) applies it to its environment,
multiple-scattering and rectangle-light terms (`PhysicalLightingModel`);
direct and rectangle lights take it too; the G-buffer's material target records it for
completion and composition ([G-buffer](shared-contracts.md)). The coat's is
1.
With reflections enabled, a view with prepared hardware rays, `All` and
no blended receiver in its draw list traces opaque lobes directly (D-213).
It omits screen-space traversal, reconstruction, history and incident
radiance. Classification and composition take zero screen radiance and
confidence outside planar pictures. Direct rays retain the selected
method's cutoff and fade their premultiplied radiance and coverage
together into the probe and environment fallback. A camera-visible
instance with `capture_visible = false` is absent from those rays, even
on screen. The hybrid path can still see it through the camera buffer.
`Moving`, portable tracing and views with blended receivers keep the
64-step screen-space path and its world fallback. Turning screen-space
reflections off still turns world rays off.

World-space rays reach what `Settings::world_space_reflections` says:
`Moving`, the moving instances alone (a nearest hit among them, then
static visibility to it, so a static blocker leaves the probes and sky in
charge), the reach the portable BVH affords at half resolution; or `All`,
one nearest hit over both kinds excluding the receiver's own triangle
(`scene_trace_nearest_except_receiver`), static geometry included, so an
off-screen wall reflects as it stands rather than as its probe recorded
it, as Wicked Engine's RT reflections trace the whole scene (2ff1d9e
`rtreflectionCS.hlsl` 74–81, every instance in its reflection mask):
meant for the hardware path ([Hardware ray
tracing](../sgl3d-architecture.md#designs-that-span-stages)) and allowed on the portable one at
the cost its BVH walk takes, every ray walking the static BVH where
`Moving`'s rays walk it, any-hit, only up to a moving hit (#23's
world-ray workload: the
trace 2.2 times `Moving`'s on the portable path, 1.2 times on the
hardware path). Under `All`, a listed ray that misses every scene triangle
within its reach escaped the represented scene. Direct rays query to
the largest finite f32 distance, hybrid rays to `world.range` (1000 m).
Finite hits keep their actual distance for reprojection. On escape, `world_trace_ray` samples
the reflection environment along the ray direction at sharp LOD (`0.0`),
scaled by the receiver's `environment_scale`, and
stores full coverage (`a = 1`) with ray length `world.range`, so virtual hit
depth places the sky reflection at far distance for rotational reprojection
and `compose_screen_space` does not attenuate escaped sky rays by coarse
volume sky visibility ([D-186](../decisions.md)); `Moving` misses and
static-blocked rays, untraced classification texels, retired tiles and
out-of-footprint upsample reads keep `a = 0` and length `0`. Both reaches write the same targets, shade a
hit through the one function and compose by the one formula.
World-space rays are traced only where a tracing pixel needs one, as
AMD FidelityFX SSSR traces its rays (SDK 1.1.4, c6efa6b,
`ffx_sssr_classify_tiles.h` `ClassifyTiles`,
`ffx_sssr_prepare_indirect_args.h`, dispatched as `ffx_sssr.cpp`
684–687) and its Hybrid Reflections sample its hardware rays
(`Intersect.hlsl` 273–300): a classification pass, a workgroup a tile
of 8 by 8 tracing pixels, writes each unlisted tracing pixel's miss (listed
pixels overwrite all three trace targets in `world_trace`). In each 2×2
block it starts at the jittered pixel and lists the first opaque pixel
that needs a ray, as Crystal chooses an eligible pixel (DFX-58, #1136).
The lobe must be traced, its fallback share (1 − confidence × fade) above
0.001 and the pixel uncovered by a blended receiver. The ray list holds
that full-resolution pixel. The tile buffer records its two-bit offset
for the resolve (including reused rays), temporal depth, motion and edge
tests, and bilateral upsampling. Unlisted blocks keep the first pixel
for reconstruction (R-30). History stays on the reduced grid. Continuous
planes use a fixed depth reference within each block (R-28). A change
of reflecting lobe rejects incompatible history locally (R-33). The
slope test interpolates at the selected full-resolution coordinates,
accounting for both axes when neighbouring offsets differ.
One count increment per workgroup reserves the listed rays.
A one-thread dispatch in the same pass turns the
count into the trace's indirect arguments, in rows of 64 workgroups; and
the trace, a compute dispatch, traces the listed rays, a ray a thread. Which
pixels need a ray has one owner, `world_reflections_classify.wgsl`, and
the receiver test, the jitter, the list's packing and its texels one,
`world_reflections_common.wgsl`. The
ray list is a texture and its count reaches the trace through the
stage's parameters, copied after the classification, and the count is
cleared at the start of each frame, since the trace's compute stage
binds S3D-1's floor of storage buffers already (lit group 0 and group
1). The classification also lists the denoiser's tiles, as FidelityFX's
`ClassifyTiles` does (`StoreDenoiserTile`): a tile is 8 by 8 tracing
pixels over the full frame, an odd side's last column included; each
classification workgroup flags its tile where it lists a ray, and a
second dispatch, a thread a tile, lists every tile within a tile of a
flagged one, since the denoise passes read their neighbours, and, marked
to retire, each tile whose outputs still hold an earlier frame's work, by
a record each tile keeps of what they hold. The one-thread dispatch turns
the count into the denoise passes' indirect arguments, a workgroup a tile
for the resolve and the temporal pass and four for the upsample, in rows
of 64, and marks the list's end through its last row. The denoise passes
(resolve, temporal accumulation, upsample) dispatch over the list and
clear a retiring tile's outputs, its depth 0, which disocclusion rejects
(history register, R-32), so a frame or region without world-space rays
denoises nothing. #223 had kept full-grid dispatches on a flag of the
tiles holding a receiver, which cost the classification 0.12–0.14 ms for
0.02 ms saved; a flag of the tiles holding a ray costs it about 0.01 ms
and takes the denoise passes from 0.27 ms to 0.006 at 1920×1080 on a
route that traces no world-space ray ([D-181](../decisions.md)).
A ray's direction, density and material cone spread have one owner,
`world_reflections_lobe.wgsl`. The resolve evaluates the sampled GGX
direction and its density together. Both paths recover the receiver's
eye-facing triangle plane from its raster identity and current ray-source
vertex positions (skipping degenerate rest triangles; custom vertex-shader
displacement follows the ray geometry contract below), snap
below-plane depth-rounded origins back onto that triangle plane, lift by a
tight scale-adaptive ULP offset via `scene_offset_ray_origin` (Falcor
`759aad0`, `computeRayOrigin`), and bounce inward directions off that plane
before tracing (Godot `ed1daf0`, `screen_space_reflection.glsl` 140–143).
Hits, hit decoding and escaped sky use the lifted origin and outgoing
direction (#1135).
For perceptual roughness r the spread in
radians is max(0, r² − 0.05²), zero throughout the mirror range. This
filters detail within each GGX sample while the directions and denoiser
integrate the lobe. For both reaches and tracing paths, `shade_ray_hit`
uses the [shared footprint](shared-contracts.md#ray-source) at the hit
distance. Masked acceptance and escaped sky still sample level 0.
The density is the reflected direction's,
capped at binary16's largest value, which the resolve divides the ray's
BRDF by. The resolve's first tap is the texel's own ray, its others are
scattered about the texel's centre over a footprint that starts at
nothing at roughness 0, and its tone map weighs a ray's coverage with
its radiance ([D-119](../decisions.md)).

A planar reflector's picture is a third method
(`stages/reflections/planar`), in the frames the view shows a reflector
([Frame](frame-stages.md), "Planar reflections"), in two steps about the
screen-space method and before world-space rays ([D-128](../decisions.md)).

**Transmitting planar receivers.** A lit Blend receiver with positive transmission
may name a planar reflector. Its nearest fragments mark the reflector by equal
surface depth. Reflections resolves the picture at the receiver's world position
with its traced normal. A normal within the packed vertex's 0.01° tolerance
of the plane uses the plane normal to avoid a false border fade. Only a
rough receiver expands the footprint, dropping
taps outside the picture or below the local water height. Normalize bilinear
weights over the in-bounds footprint before shoreline rejection and guard-band
fading. With a screen-space method, exclude full coverage from tracing. At
incomplete coverage apply the method's roughness fade to its radiance and
confidence before blending premultiplied planar radiance over it. Probes and the environment
supply missing confidence. Transparent uses the existing receiver lookup and
split-sum response once, with the Extended transmission copy or Basic blend.
There is no second refraction view, simulator, ray requirement or new setting.
Opaque-only views use the original mask, pipeline and bindings. The conditional
work and private targets cease when the last transmitting picture leaves.

**Opaque pictures and shared coverage.** Before the screen-space method's inputs are made, an opaque-only view draws the
opaque sets of the materials that name each shown reflector again, in one pass at
the surface depth, tested equal, into the view's planar coverage mask
(`GeometryPass::PlanarCoverage`, one more fragment entry of the plain geometry
program). When a view shows transmitting planar receivers, it marks those
participating blended batches first, clears marks on coplanar opaque pixels
where surface depth equals opaque depth (so coplanar opaque blockers that lost
the strictly nearer receiver pass never acquire planar coverage), and then marks
any opaque mirrors in a second pass over the same mask: one R8 target at the
render size that holds, at each pixel, the place among the reflectors the view
shows (1 to 255) of the one whose surface is the surface there, and 0 everywhere
else, a nonparticipating blended receiver over a reflector included; a draw's
fragments write 1 and its blend constant scales that to the place, so every
reflector shares one pipeline. `shading::planar_coverage` owns the mask's format,
its encoding and its one WGSL reader. Each screen-space method's adapter
reads the mask (with partial receiver coverage removed when transmitting
pictures are present) and hands its method a covered pixel at a roughness it does
not trace, negative for Crystal and 1 for Velvet
(`post_fx/traced_inputs.wgsl`, `godot_reflections_inputs.wgsl`):
the picture is that pixel's reflection. A view that shows no reflector
lends the adapters a 1×1 mask of zero. After the screen-space method, one
pass draws each reflector's bounds on screen over that method's own
result, in place, and writes, where the mask holds the reflector's
place, the picture's radiance, premultiplied, and its confidence; with no
screen-space method the planar method holds the result itself, cleared
first. So the frame's method result holds the pictures on the reflectors
and the screen-space method's result everywhere else, with no copy of
either, and both are a method's result in the frame that wrote it, never
a history. The lookup has one owner,
`planar.wgsl`: the picture's texel for the surface point holds what the
mirror direction reaches and, in the picture's depth, how far that is,
and the texel sampled is where the traced lobe's own reflected ray
reaches that distance (its direction alone where the picture holds only
the sky), so a normal that is the plane's reads its own texel exactly and
a mapped one bends the picture by the angle it turns the ray, less for
what is near, without an authored scale; a ray the normal turns into the
plane is mirrored back out of it. Its confidence is how far inside the
picture the sampled texel lies: 1 in the picture's interior and falling
to 0, by a smoothstep, across a border at each edge (the outer half of
the picture's guard band, `Crop::fade`, at least a texel), taken as a
share of the same measure at the surface point's own texel. So a lookup
that leaves the picture takes the surface's fallback, never the
picture's clamped edge, and a reflector the mirrored image's own edge
cuts, where the picture has no guard band, is not dimmed along it.
For opaque pictures, the traced lobe takes the result under the selected reflection
method's cutoff and fade (`Effective::trace`) whether or not that method
runs, completion leaving it that lobe's environment specular as it does
for a screen-space method, and world-space rays find the pixel confident
and trace nothing there, and fill what the border's fade leaves. In those frames the surface is marked in the
view's temporal composition mask (`FrameViews::mirrors`, the register's
M-16), its picture moving while its own motion stands still. The opaque picture is not filtered for roughness. Its
group is its own (the mask, the picture, its depth, the G-buffer's
depth, normal and material), the same on both binding
tiers; lit group 0 and group 2 are unchanged. Ray hits, dynamic GI and
probe captures and live probe refreshes (which render no reflected view)
shade a reflector's material as authored, with its fallback; the tile
cull holds for baked and live probes alike, which share the collection.
Another method plugs in beside the existing ones.
## Deformation

Skinned and morphed positions reach every geometry pass the
same way, with the previous frame's positions for motion. Prepare's deform
stage morphs and skins each deforming instance whose deformation changed
since the last submitted frame once, in one compute pass, one vertex an
invocation, every mesh in one dispatch: the frame's meshes are packed
into one storage list of their records, each with its first workgroup,
the workgroups of the records before it, and an invocation finds its
record by a binary search capped at `DEFORM_SEARCH_STEPS` (AR-12), so
the pass places no barrier between meshes (a dispatch past 65,535
workgroups remapped to two dimensions by the cull's `dispatch_side`,
linearised by `num_workgroups.x`, which a direct dispatch reports on
every backend), from its packed
rest pose into its own `f32` vertices in the ray source (Bevy's skinning
and morph math, run once per frame as Wicked Engine's `skinningCS` runs
it, chosen over skinning in every pass's vertex shader by measurement,
#347; normals take the skin's cofactor, `normal_transform.wgsl`'s, which
faces the deformed winding as the kept tangent handedness assumes, not
Bevy's inverse, which a joint scaled to zero on an axis makes NaN and
whose determinant sign is rounding noise there, #572; a morphed normal is
made unit, as Bevy's `mesh_normal_local_to_world` and `skin_normals`
normalise it, and one its morphs cancel keeps its rest normal, #987): its
positions, in the slot that does not hold the last submitted frame's, and
its normals and tangents. A deforming model's rigid meshes are written
only until a submitted frame has written each slot, which then keeps
their rest vertices, so a frame dispatches only the meshes that deform.
Pulled passes read them through the object record, with the
other slot's positions for motion; casters, which read positions from a
vertex buffer for every instance, read its slot. Culling uses each mesh's
skinned bounds (Bevy's `SkinnedMeshBounds`, grown by the weighted morph
displacements). A deforming instance is moving, so no static layer or
probe capture holds it, and the portable path's rays do not see it, as
Bevy's ray-traced scene leaves out meshes with joints; the hardware path builds it a BLAS over its deformed positions under its
recurring vertex budget (retaining the last built BLAS and a matching
ray-geometry snapshot when deferred) so its rays see a coherent pose
([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)). A material's vertex
function then places the deformed vertex, in every pass that draws it
([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages)).

## Ocean geometry

Sample periodic bands at undisplaced positions in the scene's original
world frame. Fade each band continuously to zero before its shortest
wave falls below two samples on the mesh or primary image. Project the
pixel interval onto the horizontal rest plane at each pose, accounting
for grazing incidence. Adjacent patches share edge vertices and sampling
intervals. Use ordinary indexed
geometry and material displacement bounds for camera and caster culling.
Local disturbances add height and gradients before forming the normal.
Rays, transmission and local water are independent.

## Waterline

An opt-in water top uses its displaced receiver depth and normal, and
opaque depth behind it. Clip the ray to the basin sides and bottom. Intersect
the still plane or combined wave grid even where the receiver is clipped.
Walk the same triangles across uncovered strips and behind nearer receivers.
Interpolate unit vertex normals as raster does. Keep wall and open-edge
classification fixed across origin moves. Clamp local samples at basin
walls. Fade local waves and shore influence
over two cells at open edges, leaving continuous vertical ocean swell.
Damp waves near solid cells and use foam coverage on the wet side. Model the
first connected interval per ray. Share its axial endpoints with later
transparent draws, clipping it to each fragment before applying either
medium. Additive light takes transmittance alone. Water contributes
`T = exp(-extinction * length)` and `(1-T) * equilibrium` over that interval
alone. Air uses the current fog volume outside it. On a sky ray the sky's
fog share applies both before basin entry and after exit. At the top,
split reflection and refraction once by dielectric Fresnel. Total internal
reflection passes no light from above: later transparent draws and heat
distortion reject fragments behind a reflecting interface and heat taps never
cross it. Accept only a reconstructed
submerged hit on the reflected ray inside the basin.
Pictures without verifiable hit positions contribute only from the air side.
Extract the air interval before applying the sky fog share. Extended
samples the projected refracted background. Fade uncertain entry hits
at screen edges, shallow contacts and misses toward absorption and
in-scattering over the first connected wet segment of the refracted ray.
An exhausted walk retains only proven wet distance and creates no exit.
A submerged downward miss still excludes the sky when the floor is
closer than the near plane. At the lens a wet film
softens grazing entry reflections over the near interval. Basic uses the
straight sample and keeps the same optical split. This replaces the participating material's ordinary
thickness path. Other transmitting and opaque planar receivers keep D-231.

Optional stylized surface controls (`WaterStyle` and `WaterPreset` on
`WaterMedium`; [D-263](../decisions.md)) extend the same `waterline` top
resolve with five procedural controls (`surface_caustics`, `caustic_jitter`,
`contour_lines`, `emission`, `floating_cover`) and realistic-balance overrides
(`transmission`, `reflection_strength`, `depth_bands`, `flow_speed`, foam
styling) in a 256-byte uniform buffer owned by `shading::water_style`. All
stylized controls default to neutral/off (`WaterPreset::Realistic`), gating the
shader behind a uniform flag so realistic water skips stylized shader work, CPU
style packing, and style uniform uploads (active basins retain one 256-byte
uniform buffer). Procedural patterns evaluate in basin-local XZ coordinates so
`Scene::move_origin` keeps them stationary, use analytical ray-projected pixel
footprints for uniform control flow across all WebGPU backends, and cap every
loop at compile-time constants (`AR-12`). Screen-space post-processing effects
(pixelation, palette dithering, full-scene outlines) stay outside the water pass.

## Programmable surfaces

A shader may read registered resources through SGL-provided accessors.
The game controls writes. SGL tracks the last committed inputs for motion
until `finish_frame` commits their replacements. A first write contributes
no artificial motion. Displaced motion uses the previous submitted state.
When that state is unavailable, reject affected history locally. An
abandoned frame never advances the previous state.

The displacement bound covers every input. Masked casters use the current
field, and input changes advance the affected local shadow revisions.
Resources add no pass and change no ray intersection or ray material.

A game's shader (`Scene::add_shader`; D-35)
is one WGSL module that a material names, which SGL3D composes into its
own programs ([Shader contract](shared-contracts.md)): never a pipeline,
pass or binding of the game's. Godot b130438 splices a material's
`vertex()` and `fragment()` into one forward shader every pass variant
compiles (`scene_forward_clustered.glsl` 448–450 and 1313–1315,
`scene_shader_forward_clustered.cpp` 648–695), Filament ef1a133 calls
`materialVertex()` and `material()` from its one surface program
(`surface_main.vs` 128, `surface_main.fs` 40–134) and Bevy 9d12036 its
material's vertex and fragment shaders (`bevy_pbr/src/material.rs`
147–290); SGL3D follows Godot where they differ. The vertex function runs
in each pass's vertex shader, after the deform stage's skinning and
morphing and before the pose, as all three order it (Filament
`surface_main.vs`, Bevy `render/mesh.wesl` 34–98), in every pass that
rasterises the material: the G-buffer, lighting and fused passes, the
receiver pass, both blended draws, FSR's composition pass, probe-capture
faces, the directional cascades (GPU-built, paired sections included) and
local-light faces (CPU-built, indexed), so colour, depth, shadows, the
surface and motion see one displacement. Not in the deform stage: there
every shaded instance would be a moving one with its own copy of its
vertices, deformed every frame, drawn alone and cached by nothing; in the
vertex shader a water chunk stays a static, instanced instance that costs
no work a frame. Its price is the function once a pass a vertex, twice in
the passes that write motion. Motion: the camera's passes that write it
evaluate the vertex function again at the last submitted frame, with its
time and phase (view history), the material's parameter block and
the instance's data then (scene history) and its previous pose, from that
frame's position (a deforming instance's previous slot) with this frame's
normal and tangent, as Godot's motion-vector variant calls
`vertex_shader()` twice (`scene_forward_clustered.glsl` 776–860); the
blended draws and FSR's composition mask, which write none, skip it
(`motion_vertices`). An instance's data lives beside its object record,
not in it, and only the vertex stage reads it, passing a fragment this
frame's (`fragment_instance`), as Godot's instance records name only
where their uniforms start in its global uniform buffer
(`render_forward_clustered.h` 353): a 32-byte larger record cost the
no-shader water frame's blended pass 0.03 ms at 1080p on Apple M5, a
separate buffer nothing. Bevy has no previous time (`prepass/prepass.wesl`
131–162) and Filament no motion vectors, so both ghost under vertex
animation. The surface function runs where `raster_material` evaluates
the material's record and maps at a fragment, before decals, roughness
filtering and the coat's normal, in every raster pass that builds a
surface (an unlit material's base colour and emission among them), and
for coverage alone in FSR's composition pass and a masked material's
casters. `shading/material_surface_raster.wgsl` owns mapped material and
base-normal evaluation for camera geometry and custom masked casters,
with the same material provider for the device's tier, as Filament runs
`material()` in its masked depth variants
(`surface_depth_main.fs` 21–69). Culling grows the bounds of a shader
material's meshes and their sections, in their space before the pose, by
its displacement bound: the GPU cull by its draw set's, the blended
list's frustum test, a local-light face's caster reach and a static edit's
bounds by their materials', as Godot grows an instance's bounds by its
`extra_cull_margin` (`renderer_scene_cull.cpp` 2010–2081). Scene depth:
on the Extended binding tier the camera's blended draws, which test the
opaque depth read-only, bind it, and a game's shader's programs for those
draws read it (the linear view depth at a pixel, and the distance along
the view ray to the opaque surface behind a fragment); every other pass,
and every pass on Basic, composes the provider that reports none, since
one program's functions serve every entry point that calls them, and a
binding they read is every such entry point's. Scene colour is never
sampled: refraction, blur and Beer-Lambert stay `transmission.wgsl`'s,
over the transmission copy, fed by the function's values, as Godot copies
colour and depth once after its opaque pass and sky
(`render_forward_clustered.cpp` 2451–2512) and Filament's refraction reads
the opaque copy alone (`RendererUtils.cpp` 312–381).
Volume paths ([D-41](../decisions.md)): the same provider gives a blended
draw's surface function the measured length of its view ray inside the
volume its material bounds: `scene_volume_path(ctx)` returns a
`VolumePath`, its `length` in metres along the view ray and its `bound`,
what ends it away from the fragment. A blended or transmissive material
whose shader reads it (`scene_volume_path` reached from
`material_surface`) bounds a volume. In a frame whose effective
configuration has volume paths (`Settings::volume_paths`, Extended tier)
and whose camera blended list holds such a material, the transparent stage
draws the list's batches of those materials, after the receiver pass and
before either blended draw, into three volume layers, depth targets of the
render size in the opaque depth's format, each cleared to the far value,
tested strictly nearer and written, with no colour: the entry layer, the
nearest face at each pixel whose surface context is `front`; the exit
layer, the nearest back face; and the second exit layer, the nearest back
face behind the exit layer's. A layer holds that face whatever opaque
surface lies in front of it, and 0 where there is none: the passes do not
test the opaque depth, and the one reader takes a face only where its
texel is nearer than the opaque depth's, as it did where a layer was a
copy of that depth ([D-116](../decisions.md)). Their passes
(`GeometryPass::VolumeEntry`, `VolumeExit`, `VolumeSecondExit`) are
pulled, test and write as the receiver pass does and draw through the
plain geometry program's vertex entry, so the vertex function places them
and the frame's jittered projection puts them on the blended draws' pixel
lattice; they write no motion, take no layer or lit constants (as
casters), cull the side they do not keep of a single-sided material
(`PipelineKey::cull`: the entry pass its back, as the camera's draw does
at the batch's pose, the exit passes its front), and keep one side by a
fragment entry (`volume_entry_fs`, `volume_exit_fs`,
`volume_second_exit_fs`) that discards the other by `object_front_face`,
the side the surface function's `front` reports, which alone chooses the
side of a double-sided material, whose batches hold poses of either
winding; the second exit's also discards a fragment at or in front
of the exit layer, which it reads at its blended binding (6), its pass
binding a group 3 of the blended pipelines' layout with the opaque depth
in place of the layers it does not read, where the entry and exit passes
bind none; the same triangles rasterised through the same `@invariant`
vertex entry make that comparison exact, as the receivers' is, so the exit
layer's own faces and exits coplanar with them are peeled. Coverage plays
no part: a volume's boundary is its geometry, a masked cut-out included.
The blended draws' group 3 binds the layers on Extended (bindings 5–7),
with `BlendedTrace::volumes` 1 where they hold this frame's; elsewhere it
binds the opaque depth in their place and 0. At a `front` fragment, where
the view ray enters, the path runs to the nearest exit at or behind it
while at most one exit lies in front of it (`VOLUME_EXIT`), else to the
opaque surface: `VOLUME_OPAQUE` where no exit lies between (the volume
meets the opaque surface, or is open), `VOLUME_HIDDEN` where two exits lie
in front of the fragment, which leaves its own unmeasured. At a back
fragment, seen from inside where the ray leaves, it runs from the nearest
entry where that lies in front of it with no other exit between them
(`VOLUME_ENTRY`), else, where neither an entry nor another exit lies in
front of it, from the eye (`VOLUME_EYE`: the camera is inside, or the near
plane cut the entry); where another exit lies in front of it, which leaves
where its own segment starts unmeasured, `VOLUME_HIDDEN`, its length from
the eye, an upper bound. A face within a relative 1e-4 of a fragment's
view depth (`SCENE_VOLUME_SAME_FACE`, clear of float rounding) lies at
the fragment: a back fragment's own face in the exit layer is no other
exit, an exit there ends a front fragment's path and an entry there
starts a back fragment's, each with no length, as where a volume's two
sides meet at its silhouette; two volumes whose faces lie nearer each
other than that are not told apart there. Lengths are measured as
`scene_depth_behind` measures, at most `SCENE_DEPTH_FAR`; `VOLUME_NONE`
and length 0 where no layer is held (every other pass, the Basic tier, the
setting off). The path is a length and its bound, never coverage: SGL3D
derives nothing else from it, and coverage faded by it erases a surface
and its reflection at a finite volume's silhouette, where entry and exit
meet, so coverage takes the opaque depth (`scene_depth_behind`). The
transmission's thickness stays the surface function's
(`MaterialSurface::thickness`, in the mesh's units), which a game supplies
from its own geometry or simulation or from the path, divided by the
instance's scale, exact under a uniform scale. A double-sided volume's
entry and exit fragments are both drawn and both see the path between
them, so a shader that blends both absorbs it at one. The layers keep no
history: they are drawn each frame from that frame's displaced surface,
and motion, receivers and the temporal consumers are unchanged. Materials
whose shader does not read the path, and SGL3D's own volumes
(`KHR_materials_volume`'s authored thickness), draw nothing into the
layers. An opaque object inside a volume, seen from inside it, has no
blended face of the volume in front of it, so nothing absorbs over its
path. For a water basin, use the [waterline](#waterline) instead.
Other media seen from inside still require a game effect. What does not see the shader:
voxelization and rays (world-space reflections and ray-traced shadows) see rest positions unless the instance
supplies [displaced ray positions](rays-and-culling.md#displaced-ray-positions).
In either case hits use the authored shading frame and the plain
record, as no reference engine's rays evaluate a material's functions,
and a masked shader whose coverage differs from its base map's is cut out
of rays by the map; probe captures hold the capture's instant; and a
static instance's local-light shadow layers and directional cascade layers
refresh when its shader inputs (including `Frame::primary_sun` for
sun-reading masked casters) change.

A material may supply [ray emission](scene-content.md#ray-emission).
World reflection hits and GI voxelization use the same submitted radiance,
subject to the existing GI exclusion. It replaces the authored factor and
map before instance additions. Removing it restores authored emission and
invalidates affected lighting. Use the emission binding's coordinates and
wrap, with linear filtering within and between levels selected by the ray cone or voxel footprint. This
does not change raster shading, ray intersection, shadows or screen traces.

## Micro-detail and wetness

A cliff can repeat a second linear normal image independently of stretched
mesh UVs. An asset names its fixed `detail_image`. Its editable
`micro_detail` sets UV0 repeats or world triplanar repeats per metre,
strength and a smooth fade between two eye distances. World coordinates
are relative to the render origin. Sample repeating linear mips at neutral
bias, blend projected perturbations in the tangent plane and combine their
Toksvig variance with the base map's before filtering. On back faces reverse
the perturbation with the base normal for both projections. The normal-map
diagnostic switch covers both. Detail has no effect on the coat.

An optional `wetness` darkens porous dielectric base colour, smooths the
base lobe and shifts IOR towards 1.333 by the wet dielectric fraction,
before variance filtering. Darkening applies to unlit surfaces too.
Dry and fully metallic texels are unchanged.
Both modifiers feed the programmable surface before decals in every raster
evaluation, including captures. Decals have no IOR and remain unchanged.
As for material shaders, secondary hits take the recorded surface.
No new stage, history, vertex interpolant or G-buffer channel.

## Material mip chains

A decoded RGBA8 image (`Image::Rgba8`), or one
the browser decoded (`Image::Browser`, copied into the level on the GPU),
is uploaded as its first level alone. Its texture, with every level down to
one texel, waits in the scene's texture owner (`scene::textures`,
`Chains`) until the mip chain stage (`stages::mip_chains`) builds it: a
render pass a level, drawing the level from the one above in the
texture's own format, as three.js r187
(`WebGPUTexturePassUtils.generateMipmaps`) and Filament ef1a133
(`WebGPURenderPassMipmapGenerator`) build a texture's mips. Textures of
one format and size draw each level together, four to a pass, each into
a colour target of its own (WebGPU's default 32 bytes a sample hold four
RGBA8 targets, at the specification's 8 bytes each, so every device at
S3D-1's floor runs it): a render pass is the costly unit on a tiled GPU's
driver, and a pass a texture made the first build four times as costly
on Metal ([D-78](../decisions.md)). The stage runs in the frame's scene
work, before any view draws, and at the start of a probe capture: the two
paths that sample a material, so no draw sees a texture without its
chain. It submits its passes itself, in an encoder of its own through the
queue, as the scene's content uploads are: an abandoned frame loses no
chain, and a planning pass (`Renderer::compile`) builds waiting chains
once their programs exist. Its passes are timed as one span, timing
group `mip chains`, in the frame's timing (the primary view's) or a live
probe refresh's: a scene's chains can take more passes than a frame
times. A decoded sprite image (`Scene::add_sprite_image`) waits and is
built the same way, and a texture whose material or sprite image is
removed before its chain is built no longer waits. A level's texel is the mean of the texels of
the level above that it covers, weighted by the area it covers of each:
four texels equally where that level is twice its size along both axes,
and along an axis of odd size 2m + 1 the three texels texel i's
footprint spans, weighted (m − i, m, i + 1) / (2m + 1), the area each
covers of it, so no row or column of the level above is left out, as three.js's one bilinear tap
and Godot b130438's `_generate_po2_mipmap` leave one. The shader loads the
texels and weighs them itself: no sampler, and no loop. It loads only
the texels that hold a share, four where both sides of the level above
are even, a choice the level's size alone makes, so a draw's invocations
branch alike. Colour is
averaged in linear light: a colour texture is `Rgba8UnormSrgb`, read and
written through that format, so the device decodes each texel and
encodes the mean. Data and normal maps are `Rgba8Unorm`, averaged as
stored, with no transfer function and no renormalisation. Alpha is
averaged as stored on both, with no correction for a masked material's
coverage. An image sampled as colour and as data is two textures, each
with its chain. Both formats are render targets on every WebGPU device
and every wgpu backend, so the stage has no fallback. Its pipelines (one
texture's and four textures', for each format) are one program set in a
`Compiled` slot the renderer holds ([Program compilation](shared-contracts.md)):
a job of `Renderer::compile` while a chain waits, created in place by the
frame that first builds one otherwise. A caller-prepared chain
(`Image::Rgba8Mips`) and a block-compressed one are uploaded as stored and
never wait. `Rgba8MipChain::new` filters by the same rule on the CPU
(`content::images::mips`), from a 256-entry decoding table and an exact
threshold encoding, for a chain a game prepares itself and for a tool
that compresses levels. Their tests hold each level of either to the
area mean of its own level above, the CPU's to the nearest code and the
stage's within one 8-bit step, the device's rounding; built whole, the
two chains drift apart by that rounding, a few steps at most
([D-78](../decisions.md)).
Native ray views share raster mip chains; only software ray sampling copies
levels into the ray source. Decals still read the first level from the CPU image.
The environment's panorama, which the backdrop samples at its first level
alone, has one level. Both binding tiers build chains alike; the stage
binds four sampled textures to its own fragment stage, within S3D-1's
floor of 16.
## Material samplers

A material samples each map as its slot's
sampler says (glTF 2.0 3.8.4; three.js r187 `GLTFLoader.js` 3376–3383).
One scene-wide cache holds a GPU sampler per state and anisotropy, so
materials of one state share it, as three.js r187's `_samplerCache` does
(`WebGPUTextureUtils.js` 162–207). Group 2 binds one sampler on both
tiers: the state most of the material's bound map bindings take, a
trilinear state (the one kind anisotropic filtering applies to, and the
dearest to sample in the shader) then the earliest binding breaking a
tie. A material whose bound maps share one
state therefore costs no binding, sampler, bind group or pipeline more
than one of the default state. Each map binding's state is a byte of the
record's `map_samplers`, encoded by `shading::samplers` and decoded by
`sampler_state.wgsl`. Raster samples the bindings in another state in the
shader (`material_sampling.wgsl`), with `textureLoad` at the texels and
level that Vulkan's texel filtering and image level selection give, from
the screen-space level of detail (ρmax), the view's mip bias and the
slot's filters and wrapping. They take no anisotropic filtering, and
hardware approximates the same level of detail. Such a material draws
with pipelines keyed by `Variant::shader_sampled`, a bit for each such
binding, which the pipeline constant `material_shader_sampled_maps`
carries; each sample names its binding, so the shader path is compiled
into those bindings' samples alone, and a pipeline grows only by the
maps it samples in the shader ([D-72](../decisions.md)).
`Settings::anisotropic_filtering` applies to the bound sampler where its
magnification, minification and mipmap filters are all linear, as WebGPU
requires and three.js r187 does (`WebGPUTextureUtils.js` 187–193). An
authored nearest or non-mipmapped filter turns it off for that state. A
non-mipmapped minification filter selects level 0 by nearest mip
selection with `lod_max_clamp` 0.25, the Vulkan specification's emulation
of OpenGL's `NEAREST` and `LINEAR` minification (VkSamplerCreateInfo), so
a minified sample still takes the minification filter. Ray hits read each
binding's state from the record. A magnified hit uses the magnification
filter at level 0. A minified hit uses the minification and mipmap filters
on the chain for that map's colour or data. The wrap formula is one
function (`sampler_wrap`) for software ray hits and the shader path alike;
native ray views use the matching hardware address modes, and probe
captures are raster. Both tiers honour every state. A map the Basic tier
does not bind is not sampled at all. The packed occlusion map is read
from the metallic-roughness binding's sample only where its slot is that
map's; any other occlusion map is sampled in its own binding's state.
A render texture in the emission binding (`SurfaceMaterial::emission_render_texture`)
is sampled in that binding's state, as the image it replaces would be:
the authored emission map's sampler, which counts toward the bound state
as any map's does, or without one the bound state; through the bound
sampler or, where the emission binding is shader-sampled, in the shader
from the picture's one level. A screen that must clamp its picture
authors an emission map (a white texel, which rays see in its place)
with a clamping sampler.
## Material map coordinates

A material samples each map at the UV
set its slot names (`asset::MaterialTexture::uv_set`: `Uv0` or `Uv1`,
glTF's `textureInfo.texCoord`, which `KHR_texture_transform`'s `texCoord`
overrides) through the slot's transform (`asset::UvTransform`, the
extension's offset, rotation and scale), the slot's and not the image's:
two maps of one image may differ. Two sets, glTF's floor (3.7.2.1) and
Bevy's, Filament's and Godot's count; a map on a third fails the load.
The transform is `u' = Sx·cos r·u + Sy·sin r·v + Ox`,
`v' = −Sx·sin r·u + Sy·cos r·v + Oy` (translation · rotation · scale), as
the Khronos glTF Sample Renderer ff40317 (`source/gltf/material.js`) and
three.js r187 (`GLTFLoader.js` 2129–2146) compute it and the extension's
prose, its worked example and the Khronos TextureTransformTest's markers
require; the extension README's GLSL listing read as column-major turns
the other way and is not followed. One owner: `shading::map_uvs` builds
the matrix and the record's words, and `map_uv.wgsl` applies it
(`map_uv_transform`) and carries a frame through it (`map_uv_frame`), for
raster and ray hits alike. The record's `map_uv_bits` holds a bit a map
binding (`MATERIAL_SLOT_*`) for the second set in its low half and for a
transform that is not the identity in its high half, for the first
sixteen bindings, and the word of the bindings past them
(`MaterialBindings::more_maps`, [Material records](shared-contracts.md))
those bindings'; the transforms' rows (`MapUv`, 32 bytes a binding) follow in group 2's second uniform
(`MaterialBindings`, binding 7, after the binding flags) and after
the ray record's binding flags word, so `Material` stays 240 bytes. Raster
resolves a binding's coordinates in the fragment stage
(`material_map_uv`), in pipelines keyed by `Variant::uv1` and
`Variant::transformed`, the bindings of each kind a material has, which
a pipeline's key reduces to whether a binding its programs sample is one
(every binding, or a plain masked caster's base map alone) and the
pipeline constants `material_uv1_enabled` and
`material_transforms_enabled` carry; where one is set, each binding's
bit in the record selects. A material on its first set with identity
transforms therefore draws with the same pipelines, bindings and
fragment work as before, a material that uses either draws with one
variant whatever its maps take (a quantised file transforms every map),
and its untransformed maps read one uniform word more
([D-80](../decisions.md)). The fragment carries the second set as one
interpolant more (`Fragment.uv1`), which the vertex stage reads from the
mesh's stream only where `material_uv1_enabled` is set and leaves zero
elsewhere, so a game's shader's `Fragment` uses 13 of WebGPU's 16
inter-stage locations, and a program without a game's shader 11 ([D-180](../decisions.md)), and a
map added later takes none; a plain masked caster instead selects its base map's set in
its vertex stage and transforms it in its fragment stage, carrying
nothing more. A ray hit decodes its triangle's second
set, and its position derivatives along it, only where a binding of its
material samples it (`scene_decode_hit`), and resolves each map with
`scene_map_uv`, which reads a binding's rows only where its bit is set;
the any-hit cut-out test resolves the base map alike. The bound sampler
selects the level from implicit derivatives of the resolved coordinates,
the shader path from `dpdx` and `dpdy` of the same value. A ray hit uses
the cone width, incidence and area spanned by its transformed UV frame.
A ray hit's bump step is a texel along
the bump map's own coordinates. A
relief texel (normal, bump, clearcoat normal) is taken on the frame of
the coordinates it was sampled at: raster's derivative frame from the
resolved coordinates; a ray hit's the dual of its triangle's position
derivatives along the binding's set, carried through its transform; and,
where every mesh drawing the material has a vertex frame (its binding
flags set `MATERIAL_BINDING_VERTEX_FRAMES`, which the scene sets from its
count of the material's meshes, levels of detail included, without one
before anything draws or traces the material, a frame or a probe
capture, so a record it has not reached yet takes the derivative and
triangle frames), that frame for a normal-map binding
(the normal or clearcoat normal map) on the vertex frame's set, and the
derivative or triangle frame of its own coordinates for one on the other
or on a material a mesh without a frame draws. A vertex frame is
authored (`TANGENT`) or, for a glTF primitive without one whose material
has a normal map, anisotropy or a clearcoat normal map on the normal
map's set, generated at import by MikkTSpace (`LoadOptions::tangents`,
`TangentFrames::Generate` by default; glTF 2.0 3.7.2.1 defines absent
tangents so; `content::tangents`, through `bevy_mikktspace`, the
default-on `mikktspace` feature, [D-88](../decisions.md),
[D-97](../decisions.md)) on that set as stored, in the mesh's own space and
winding, once a mesh whichever nodes use it, unless more than
`tangents::MOST_TRIANGLES_AT_A_VERTEX` (1 024) triangles share one of its
vertices (`Ignored::TangentFrames`), then carried through each node as an
authored tangent is; a
vertex whose triangles take different frames (a mirrored seam) is split,
copying its skin influences and morph displacements, and one of
degenerate coordinates alone, where glTF's tangent space is undefined,
takes a frame in its normal's plane. An anisotropic material needs vertex
frames on all its meshes, as before. An authored vertex frame, and a generated one, is
glTF's frame of the normal map's set (the first without a normal map) as
the mesh stores it, before any transform: T along increasing U, and
B = (N × T)·w toward decreasing V, the normal texture's +Y (glTF 2.0
3.7.2.1, 3.9.3). A transform carries it as the coordinates it frames
(`map_uv_authored_frame`): T along increasing U′ and B toward decreasing
V′, through the inverse of the transform's linear part. Each of these
frames is glTF's tangent space, orthonormal: T the surface's ∂p/∂U, unit,
along increasing U, and B = (N × T)·w, unit, toward decreasing V, so a
normal texture's +Y points up its image (glTF 2.0 3.9.3), and one
function builds it from the surface gradients of U and V for the
derivative, triangle and carried authored frames alike
(`map_uv_texel_frame`, [D-83](../decisions.md)), so a flat triangle with
conformant tangents is lit the same on any of them; on a curved mesh the
derivative and triangle frames turn at triangle edges where an authored
frame interpolates (#861). Per triangle it is the frame MikkTSpace builds
(∂p/∂u normalised, its bitangent sign times N × T) and the Khronos glTF
Sample Renderer 0686eb2's derivative fallback takes, which keeps no
handedness; a stretched or sheared unwrap changes neither axis's length
nor their right angle. three.js r187 instead keeps the gradients as they
are, scaled by the longer one's inverse length (`TangentUtils`), so its
derivative frame shades flatter along a less dense axis and leans with
a shear, and takes B along the gradient of V, negating the normal
scale's Y in its glTF loader (`GLTFLoader.js` 3642–3645); here the
shader owns the frame, since only the shader knows which frame a
binding takes and a material built in code passes no loader. No floor
scales a frame: raster's gradients scale with a pixel's area. A bump
map's height has no channel to orient: its gradient is taken from the
position derivatives as they are. The anisotropy direction stays in the
vertex frame. Normal layers scale and scroll the resolved coordinates.
A render texture in the emission binding is sampled at that binding's
resolved coordinates, the authored emission map's. A material
shader's context keeps the first set as interpolated
(`SurfaceContext.uv`). Sets and transforms are fixed when the material is
added, as its maps are. Both tiers honour both on every map they bind,
in every view that draws materials, reflected views and probe captures,
live ones included, among them. A sprite batch is not a material: its
sprites sample their atlas regions of its image through its own sampler
and take no UV set or transform.
## Binding tiers

What a material and the blended pass bind depends on the
device's sampled textures per stage, in two tiers ([D-31](../decisions.md)):
a low minimum at S3D-1's floor, WebGPU's default limits, and a raised
ceiling.
**Selection.** One tier per device, `shading::bind::BindingTier`
(`Basic`, `Extended`), which `graphics_device` re-exports: `Extended`
where the device's `max_sampled_textures_per_shader_stage` is 48 or
more, Dawn's upper tier, else `Basic` (16 to 47). The scene and the
renderer each read it from their device's limits, the only limits they
see, through one crate-private function beside group 2's layout, and
`Renderer::binding_tier` reports it, the one report of it; the renderer
holds it with lit group 0's layout (`shading::bind::LitLayout`), so
every pipeline and program built over that layout takes its tier from
it. It is no setting (S3D-6): what a material and the blended pass bind is
content and the device's capacity, not a trade-off. It is a stage
specialised (AR-3): one stage order and one program per pass, writing
the same targets under the same contract, the tier choosing which
bindings exist and which provider modules a program composes. Bevy
9d12036 chooses its light-probe layout from the device's limits at
runtime (`binding_arrays_are_usable`, `light_probe/mod.rs` 773–795) and
gates its extra material textures behind cargo features for the same
limit (`bevy_pbr/Cargo.toml` 14–19); one SGL3D build serves native and
the browser, so the tier is chosen when the device is.
**The tier table.** Each tiered binding's tier is declared once, beside
its number in `shading::bind`; the layout builder and the group builder
both filter by it, so a layout and the groups bound to it never
disagree. Lit group 0 always binds the directional voxel texture and `linear_sampler`,
using a stand-in when GI is inactive. Group 2's map bindings are one table beside
group 2's layout: each binding's number, whether it is sampled as sRGB
colour, and its tier. The anisotropy map's binding (8), the transmission
and thickness maps' (9–10) and the clearcoat, clearcoat roughness,
clearcoat normal, iridescence and iridescence thickness maps' (11–15),
the sheen and diffuse transmission maps' (16–19) and an occlusion map
of its own's and the specular and specular colour maps' (22–24) are
`Extended`; the rest are `Basic`.
`MaterialMap` (`Base`, `MetallicRoughness`, `PackedOcclusion`,
`Emission`, `Normal`, `Bump`, `Anisotropy`, `Clearcoat`,
`CoatRoughness`, `CoatNormal`, `Iridescence`, `IridescenceThickness`,
`Transmission`, `Thickness`, `SheenColor`, `SheenRoughness`,
`DiffuseTransmission`, `DiffuseTransmissionColor`, `Occlusion`,
`Specular`, `SpecularColor`, with `ALL`) names the maps a
material is authored with: each fills one map binding, whose tier is its
own, and owns one bit in the record's `maps` word
([Material records](shared-contracts.md)); the authored map (image and sampler) and the
ray-source texture word are read through exhaustive matches on it, so a
new map compiles only once every owner takes it. The normal and bump maps
fill one binding, `relief_map`, on both tiers: a bump map shades only where the
material has no normal map (three.js r185's `MaterialNode.NORMAL`), a rule
the maps in effect own, so the binding holds the normal map, else the bump
map, and shading selects the bump map by its bit alone; the ray source
keeps a word for each. An occlusion map whose slot is the
metallic-roughness map's (image, sampler, UV set and transform: ORM
packing) is `PackedOcclusion`, which fills the metallic-roughness binding
on both tiers and is read from that map's sample and ray-source word, so
it costs no sample of its own. Any other occlusion map is `Occlusion`,
in its own binding (22, linear), and `KHR_materials_specular`'s specular
map (`Specular`, its alpha, linear, 23) and specular colour map
(`SpecularColor`, its RGB, sRGB, 24) have one each; a ray hit reads
their texture words only where the record's bit is set. The builders
iterate the bindings, so `relief_map` is bound once. The blended group 3's transmission copy is `Extended`
(`blended::tier`), with a layout-test row for each tier; it is filtered
through lit group 0's trilinear clamp-to-edge sampler, `decal_sampler`,
so the group binds no sampler of its own.
**Maps in effect.** Validation reads the maps as authored, every index
and image, and a material keeps its authored maps for `set_material`'s
checks, so a content error never depends on the device. One list per
material, computed once as it is added, holds its maps in effect: those
authored whose binding's tier the device has, less a bump map beside a
normal map (never shaded), and with an occlusion map as the packed one
where its slot is the metallic-roughness map's, else as its own. It
alone decides which
images are uploaded, what group 2 binds (white for the rest), the
ray-source texture words (zero, which a ray reads as white) and the
record's `maps` bits, so raster, probe captures and ray hits all shade a
dropped map's factor alone (S3D-5), as glTF defines a material without
that texture.
**Fallbacks and reports.** Both tiers honour `Settings::dynamic_gi` with scene ray data.
`Renderer::dynamic_gi_in_effect` reports `Off` when ray data is disabled,
leaving the saved choice unchanged (S3D-6). On `Basic` the Extended maps
give way to their factors, the clearcoat
normal map to the geometry normal, the iridescence thickness map to
the thickest thickness, a separate occlusion map to none (occlusion 1:
ambient and environment light un-occluded and no
micro-shadowing), packed occlusion still shading, and the specular and
specular colour maps to `specular` and `specular_color` alone, as glTF
defines a material without them; and
transmissive surfaces blend the light behind them through, unrefracted
(no copy is bound).
`Renderer::binding_tier` reports the tier, and the package docs list what
each binds. `Basic` keeps the shadows, fog, decals, specular probes,
every reflection method, and the base, metallic-roughness (with packed
occlusion), emission, normal and bump maps in four map bindings. Probe
captures retain the lighting and maps available on the capturing device,
even when installed on a lower tier.
**Providers.** WGSL names a binding only where its tier is in effect:
wgpu checks the bindings an entry point reaches before override
constants apply, so a binding under any branch must be in the layout,
and the tier is a choice of composition, not a constant. Each tiered
group declares its `Basic` bindings in its bind module and the additional
`Extended` ones separately. Each program takes one provider per tiered
group. All surfaces sample dynamic GI through `dynamic_gi_sample.wgsl`.
Inline shading uses group 0 from `bind_lit.wgsl`. The deferred pass and
completion bind the same field in group 1 of `source_gi.wgsl`. `material_maps_extended.wgsl`
samples the Extended maps and `material_maps_basic.wgsl` returns white,
the texel an absent map reads. `transmission_extended.wgsl` reads the
transmission copy where the draw's group holds it
(`BlendedTrace::transmission`) and `transmission_basic.wgsl` holds none.
Within a tier, a material's occlusion map of its own and its specular
and specular colour maps have a pair of their own, chosen by the
pipeline's key, not the tier (`shading::occlusion_specular_provider`):
`material_occlusion_specular.wgsl` samples them where their bits are set,
composed only for a key with `Variant::occlusion_specular` on
`Extended`, and `material_occlusion_specular_none.wgsl` returns their
fallbacks (the metallic-roughness texel for occlusion, white for the
specular maps) and references none of their bindings, so the programs of
every other material are those it had before the maps existed
([D-87](../decisions.md)); `view::pipelines` keeps a program set for each.
The geometry program chooses `shading::material_provider` and
`shading::transmission_provider` by tier. Tracing programs share
the same shaders and layouts across tiers. `MATERIAL_SURFACE_RASTER`
owns raster material evaluation, composed by camera geometry and custom
masked casters with their tier's material provider. Plain casters retain
base-colour-only sampling. White is the neutral of a
multiplicative map; a map whose white texel is not its neutral (a
normal-type map, the anisotropy direction) is gated by its bit on both
the raster and ray paths, which the factor-alone fallback depends on.
The layout test checks lit group 0 and each tier's group 2 layout
against their composed bind modules and validates every composed
program, the geometry program and the world-space and ray-traced shadow
traces on each tier.
**Pipelines.** The tier is fixed for a device (S3D-4: a new device is a
new `Scene` and `Renderer`), so every pipeline a renderer builds shares
it: its lit group 0 layout, its five group-2 pipeline layouts and its
programs are built for the tier once, and no pipeline key holds it. A
per-material choice of layout, as #138's texture-array materials would
be, keys pipelines as `Variant` does; an array map counts one sampled
texture, as a 2D map does, so the tiers hold.
**Budgets.** wgpu sums a stage's sampled textures over a pipeline
layout's groups, and the [Bind groups](shared-contracts.md) row counts
each layout on each tier. The blended layout uses 15 sampled textures on
`Basic` (nine in lit group 0, four material maps and two in group 3), within
S3D-1's floor of 16. `Extended` binds 35 of 48, including lit group
0's nine, nineteen map bindings and group 3's seven (the method's result,
the surface depth, the transmission copy, the opaque depth and the three
volume layers).
**Adding a map** (the recipe #242–#245 follow): its binding in the
table (the group-2 numbers its issue reserves, #243 9–10, #244 11–15
and #245 16–19, so concurrent changes merge without renumbering; its
colour and tier) and a
`MaterialMap` variant with its bit; its `asset::Material` field and the
loader's mapping (the loader stays independent of the device); its
ray-source word and its sampling on ray hits (`surface_ray.wgsl`), so
ray hits shade what raster does (S3D-5); its binding in
`bind_material_extended.wgsl`; its sampling function in both material
providers, called from `SURFACE_RASTER`; and the map on the ceiling
test's materials.
**Tests.** Each writes its limits as its own literals, from S3D-1, or
takes `wgpu::Limits::default()`, which wgpu sets to WebGPU's. The floor
test runs every pipeline on a device of WebGPU's default limits and no
optional feature and exercises dynamic GI on `Basic`: it catches a
binding, storage buffer, storage texture or attachment byte past the
floor, a misselection, or an `Extended` binding composed below 48.
The reported mode must agree with the submitted probes and fall back to
`Off` for an identical volume in a scene without ray data. At those same
limits on a real GPU, an emissive room lights moving and static receivers
and a specular capture. The capture must keep the committed lighting when
a subsequent frame is abandoned.
The ceiling test runs them on a device of those limits but exactly 48
sampled textures a stage, as Chrome's upper tier offers, asserts
`Extended` and dynamic GI at the setting, and draws blended receivers
that between them carry every map (a bump map apart from the normal
map): it catches the wrong limit field, `>` for `>=`, a higher
threshold, or the tier not reaching one of `Scene` and `Renderer`,
which shows as incompatible group-2 layouts at the draw. The fallback
test runs on a device at 47, the highest `Basic` limit: a material
added with an `Extended` map writes the ray-source words and `maps` bits
of the same material without it, and one added with a normal and a bump
map writes those of the material with the normal map alone; it catches
a ray word or `maps` bit not dropped, a threshold below 48, and both
relief maps kept in effect.
**Alternatives.** SGL3D keeps two tiers to match WebGPU device limits
([D-31](../decisions.md)). Other options considered were combining directional
cascades with the local-light atlas as Wicked Engine does, at the atlas's
resolution, dropping emission maps or blended surfaces' screen-space reflections
on `Basic`, repacking a material's
images at load, which costs time and memory and needs matching sizes
and UVs; and bindless binding arrays, which only native ray passes use.

### Blended ray coverage

`SurfaceMaterial::ray_alpha_cutoff` defaults to None. On non-transmitting
Blend, a cutoff in [0, 1] selects the ordinary mask test on authored base,
vertex, map and instance alpha in the ray record alone. Directional rays
still honour the authored caster flag. Raster sorting and coverage stay intact.
