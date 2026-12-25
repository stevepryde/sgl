# SGL3D fog, sky, exposure, and global illumination

Part of [SGL3D architecture](../sgl3d-architecture.md#designs-that-span-stages).

## Fog

One participating medium per frame (`FrameInput::fog`), with the
scene's fog volumes added where they lie (Godot's box `FogVolume`s), fills
a froxel volume over the camera's frustum, as Godot's volumetric fog does
(after Hillaire 2015). The volume holds the fog quality's side across
the geometric mean of the render size's sides, so its froxels are square
and as many as Godot's, each side within 1 and the device's 3D texture
limit (`stages::fog::froxels`); Godot's split (side × r and side / r,
r = width / mean side) leaves its froxels about 8% wider than tall at
16:9 and its height unbounded as the frame narrows, an RD-2 departure.
The fog stage lights each froxel through the shared lighting: the
directional lights with the shared cascade sampling, the camera's
clustered lights through their records and the shared
local-shadow sampling, each froxel a shadow receiver with no side,
each light scaled by its fog energy and skipped at or below 0.001
(Godot's `volumetric_fog_energy` and cutoff) and its shadow taken at the
light's shadow opacity, as surfaces take it (`shading::shadow_sampling`'s
one blend), a spot's cookie sampled at the level of the froxel's extent
across the frame, as Wicked Engine 4323a33's volumetric spot pass masks
its light (Godot's fog ignores projectors), and the ambient fill; a point or spot light's inverse square
there takes the froxel's squared diagonal in its denominator, following
Unreal's volumetric fog practice, while surfaces keep the physical
falloff;
blends it with its reprojection into the stage's last volume, placed
among that volume's slices by the length they covered, so history
carries across a change of `Fog::length`; filters
each slice across x and y (`Settings::fog_filter`), leaving the volume the
next frame reprojects unfiltered; a retry after submission without
`finish_frame` rejects the overwritten filtered volume as history; and
integrates each column along its
view ray. The stage runs after the opaque stage and bounds each column
by the frame's opaque depth ([D-179](../decisions.md)): a pixel reads the
volume no deeper than its opaque surface, since every later draw is
depth-tested against it, so a column's own reach is the most slices any
pixel under it reads, the slice of its farthest opaque depth and two
more (the slice a sample there blends with, and one for rounding), and
every slice where a pixel under it shows the sky, lies at or beyond the
fog's length, or has no finite depth. The depth is unprojected through
the view's raster projection, so a reflected view's oblique clip is
followed. Two dispatches before the injection's, in its timing group, write the bounds
(`bound_columns`, `spread_bounds`): the integration runs a column to the
most of its own reach and its eight neighbours' (a sample blends across
columns), and the injection and the filter to the most within five
columns with the filter, two without (three for the filter's taps, one
for the neighbour read, one for a moving camera's history taps). Past
its bound the injection stores an empty froxel, the filter leaves it,
and the integration holds the last value it stored, to the aerial
slices' end. A froxel's history is taken only where the frame that
wrote it lit every froxel the sample touches, by that frame's bounds,
so medium an occluder uncovers takes the frame's light at once and
never blends with an empty froxel (the register's V-10). The bounds are
SGL3D's own on Godot's volume (RD-2): Godot, Bevy and Wicked Engine fill
theirs whole; Unreal bounds its froxels by the scene's depth
(`r.VolumetricFog.ConservativeDepth`). The frame's medium begins
`Fog::start` metres from the eye:
injection takes its density as zero at a froxel nearer than that, so
nothing nearer is fogged or scatters light, while fog volumes, placed
content, are unaffected; a start is SGL3D's own on this port (Godot's
volumetric fog has none; its depth fog's `fog_depth_begin` and Unreal's
documented start distance are the practice followed). In a planar
reflector's reflected view the medium, fog volumes included, also
begins at the reflector's plane, and the integration removes the aerial
volume's air before it ([Frame](frame-stages.md), "Planar reflections"). The
integrated volume is the frame's one fog: group 0 lends it, with its
layout in `Frame`, to the draws that fog themselves (blended surfaces,
glow and mist) through `shading::fog`, additive glow taking its
transmittance alone ([D-44](../decisions.md)), and source completion samples it
for the opaque surfaces, the sky (by the fog's sky affect) and the
incident radiance, as Godot's
forward pass samples its volume for every material; composition scales
reflections by its transmittance. No pass fogs the composed frame, and
probe captures and ray hits have none. A sampler indexes the integrated
volume at its point's frame UV and planar view depth, never its distance
along the view ray: the slices already hold transmittance and in-scatter
along that ray.

Bounded fields add local extinction, scattering and emission only along
the visible part of the ray inside their bounds. Absent fields preserve
today's fog. Changed or retired fields leave no stale emissive trail.
With atmosphere and `Settings::fog_fields` (allowed by default), a
`FogField` can be the only medium. At the existing fog quality, injection
adds the current fields after ordinary reprojection and before filtering
and the single front-to-back integral (D-232). Only intersecting steps
within the opaque column bounds sample mip zero. Clip against the
oriented box, reflected medium plane and nearest opaque endpoint among
the pixels that can read the step through interpolation and filtering.
At a silhouette this conservatively shortens the medium for adjacent
rays. Weight by the covered fraction of the visible step so interpolation
to the endpoint does not attenuate the contribution twice. Use the
centre ray and interval midpoint except during offline capture (V-9).
Sum extinction, albedo times extinction
under the same lighting, and independent linear emission per metre.
At zero extinction the integrated source is exactly source times length.
Neither GI nor another temporal consumer is enabled. Without fields or
when suspended, no field bindings, uploads, jobs or dispatches are needed.

Under a procedural sky the same volume holds the air's aerial perspective
(`Sky::aerial_perspective`), so distance haze has one owner and no draw
samples a second texture. The sky stage computes an aerial volume over the
camera's frustum (32³, Hillaire 2020's, ported from Bevy 9d12036:
in-scatter and mean transmittance from the camera to each slice, slices
spaced by the square to 32 km as Wicked Engine's, march distances scaled
by the game's strength), and the fog's integration, which then runs
whether or not the fog does, composes the fog over it as Wicked composes
its fog over its aerial perspective: each of the fog's slices holds
`(I_fog + T_fog × I_air, T_fog × T_air)`, and 32 further slices carry the
whole fog over the air from the fog's length to the aerial reach. Where
there are aerial slices a last slice holds the fog alone, which the sky
takes by `Fog::sky_affect`: its sky-view table already holds the air.
`shading/fog.wgsl` owns the layout (`FogLayout`, in `Frame`), the one
function that maps a depth to a slice and the one sample of the volume
(`fog_volume_sample`): a point nearer than the first slice takes its
share of it, view depth over the slice's, linearly, as the aerial volume
fades its own first 31.25 m (Bevy's and Wicked Engine's practice), so
without the fog the near field shows the air as that does (#969). The
aerial volume keeps no history.
Without a sky, or at strength 0, the volume is the fog's alone and the
frame is unchanged. Probe captures and ray hits take no aerial
perspective, as they take no fog. Its transmittance on a horizontal ray at
the ground agrees with the closed form of the sea-level extinction within
1 % (D-64: folded into the fog volume, not Bevy's full-screen pass or
Wicked's per-draw lookup, since Basic's blended stage has no sampled
texture left and one sample a draw is cheaper than two).
## Sky

A frame's environment is nothing, one of the scene's maps or a
procedural sky (`FrameEnvironment`). The procedural sky is Hillaire 2020's,
ported from Bevy 9d12036 (`bevy_pbr/src/atmosphere`): a transmittance table
(256×128), a multiple-scattering table (32×32) and a sky-view table
(400×200), RGBA16F, which the sky stage owns per view and computes in the
frame's Sky item, each only when its inputs change; what a table holds is
recorded when the frame that computed it is finished. The game gives what
and how much: `Sky` (the ground's height, the densities of the air's three
media as scales of Earth's, the ground's albedo and the discs' scale) and
the frame's directional lights, which are the sky's suns as they shine above
the air. How is SGL3D's: the planet's radii, the media's coefficients and
profiles (Hillaire's Earth, as Wicked Engine 4323a33 holds it), the table
sizes and the sample counts are constants of `shading/sky.wgsl`, never
fields. Up is +Y and the camera stands at least 1 m above
`Sky::ground_height`. The transmittance table agrees with the closed-form
zenith optical depth of its medium within 1 %. One resolver
(`view::directional_light`) gives every consumer a directional light as it
reaches the camera: its colour times the air's transmittance toward it from
the camera's height and the share of its disc above the horizon, computed on
the CPU by the Rust twin of the table's integral, so surfaces, shadows, the
fog, probe captures, ray hits and voxel injection take one sun colour
and a light below the horizon is off (D-60: at the camera's height once per
light, not per fragment as Bevy and Wicked sample the table, which would
bind it to every lit fragment stage, and Basic's blended stage has no
binding left). The opaque stage's backdrop draw shows the sky-view table,
bound where a map's panorama is, plus each light's disc at the radiance
`Frame` packs, where the planet does not hide it; its motion is the camera's
rotation alone, and no yaw turns a procedural sky, which its lights place. A
probe capture computes tables of its own for its position. Its environment
light is an atlas the sky stage generates in the format a map supplies
(Three r185's PMREM atlas, cube size 128), which the environment resolver
binds wherever a map's atlas is bound, so specular
environment light, the fog's ambient share,
probe captures' sky, ray hits and source completion's sky read a procedural
sky through the one sampler (`pmrem_sample`) with no branch. Its sharp level
samples the sky-view table and optional layer without the lights' discs, whose reflection is each
light's own highlight; the rest is Three r185's GGX filter. The atlas is
refreshed in place over a 16-step cycle, one step a frame, started when the
sky-view table or layer has changed since the cycle's capture, and whole on a new
atlas and in a frame where the game cuts the camera
(`FrameInput::camera_cut`) to a sky the atlas does not hold (a cycle
under way, or the sky-view table or layer changed in that frame). The atlas is
the world's sky, not the view's picture: a resize or any other restart
of the view's history leaves its cycle as it is, and so does a cut under
the sky it holds ([D-179](../decisions.md)). The
step advances when a frame is finished. Diffuse sky lighting instead projects
the current sky-view table and resolved layer immediately on change,
without sun discs or waiting for any specular filter step. Its aerial perspective, the air's haze over
distance, joins the frame's one fog volume ([Fog](../sgl3d-architecture.md#designs-that-span-stages)).
`View::sky_environment_pending()` reports whether the last submitted frame
left sky filtering unfinished or a newer sky queued behind the current
cycle. Live reflection captures that borrow the filtered sky can refresh
when that work finishes. A view without procedural sky has no pending work.

Apply the optional [sky layer](shared-contracts.md#sky-layer-contract)
to the sampled atmosphere at each backdrop pixel (also in planar views)
before adding light discs, and at each sharp atlas texel before filtering.
Keep X-4 independent. X-5 follows changes to the resolved layer and its
clock as well as the sky-view table. Specular readers retain their
existing angular resolution and refresh cadence. Live probes borrow the
view's atlas and bakes capture their own. With the layer disabled the
ordinary programs require no additional bindings or jobs.

## Temporal

Geometry writes unjittered motion. Jitter is applied to the
projection by the antialiasing in effect, and every history resets together.
Every temporal consumer (the screen-space method's accumulation, TAA,
FSR, motion blur) reads one surface depth and motion
([Surface](shared-contracts.md)), so a receiver's pixels reproject by the
receiver, which the receiver pass draws with the frame's jitter as opaque
geometry is drawn, never by the background behind it; what is seen through
the receiver follows the receiver's motion too. Motion blur reads
them after antialiasing, so it blurs the camera's and moving instances'
motion alike. The motion is in texture space, +x right and +y down: its RG
times a target's size is a pixel displacement, and a point's previous
position is its UV less its motion. FSR is therefore given a
`motionVectorScale` of minus the render size, and a change to the encoding
changes that scale in the same change. The raster jitter is a clip-space
translation by an NDC offset, which the camera history records and the
resolver is told: FSR's pixel offset `(x, y)`, +y down, as
`(2x / width, -2y / height)`, with FSR given `(x, y)`; TAA's sample as NDC
directly. Under TAA a frame whose history restarts renders without jitter.
## Exposure

Lighting stays linear HDR to the tone map. One exposure value,
a 1×1 texture the exposure stage writes and the renderer passes on, feeds
FSR, bloom's first downsample (its Karis weights and floor, D-113) and the
tone map. Automatic exposure keeps its adapted correction as
history, which takes its target when history restarts and when automatic
exposure follows a fixed one; that switch remains pending until
`finish_frame`, so an abandoned encoder cannot consume it. Its weighted log-luminance histogram counts
near-black samples (below 2^-8 after authored stops) in the 10-90%
percentile positions, but excludes their bin from the average. An empty
average takes the minimum log2 luminance, -8 ([D-46](../decisions.md)).
## Ambient floor

A viewer-distance-attenuated perceptual ambient fill for sky-occluded interiors
(`FrameInput::ambient_floor`, `AmbientFloor`, [D-190](../decisions.md)), off by
default (`intensity: 0`). The CPU sanitizes finite nonnegative inputs into
`Frame` (pre-multiplying `sky_color` and `ground_color` by `intensity / π` on
`HemisphereLight`'s irradiance scale, clamping `far_distance >= near_distance`
and `far_scale` to `0..=1`, and setting `FRAME_AMBIENT_FLOOR = 2048` iff any
scaled colour channel is positive). One WGSL function
(`shading/environment.wgsl`'s `frame_ambient_floor`, AR-2) evaluates a
sky/ground hemisphere fill (`pbr_hemisphere`) weighted by
`saturate(1 - sky_visibility)` so open-sky receivers (`sky_visibility == 1`)
take zero contribution and partial-sky transitions interpolate monotonically,
times a smooth camera-distance attenuation from `1` at and within
`near_distance` (`smoothstep(near_distance, far_distance, d)`) down to
`far_scale` at and beyond `far_distance`. It applies solely to camera views
(`(view.flags & VIEW_PROBE_CAPTURE) == 0u`), excluding voxel
injection and reflection probe captures so no non-physical bounce energy
enters probes, and runs identically across inline shading (`surface.wgsl`'s
`surface_irradiance`, under coat) and deferred GI resolve
(`stages/reflections/source_gi.wgsl`'s `source_resolved_light`) before material
occlusion and XeGTAO.

## Dynamic diffuse GI

SGL3D owns a deterministic, camera-following clipmap. No game volume,
placement, history length, ray budget or convergence controls. The primary
view resolves `DynamicGiQuality` (default `Off`). Opting into `Preset` follows
the identically named render tier. Explicit tiers override it. A scene with
`RayData::Disabled` resolves to `Off`. Native and WebGPU share the path.

| Tier | Cells per axis | Cell widths (m) | Diffuse cones × steps | Bounces |
| --- | --- | --- | --- | --- |
| Low | 32 | 0.25, 0.5, 1 | 4 × 6 | 1 |
| Medium | 32 | 0.25, 0.5, 1, 2 | 4 × 6 | 2 |
| High | 48 | 0.1875, 0.375, 0.75, 1.5 | 6 × 8 | 2 |

Snap each cascade in absolute double-precision world space to whole
8³ bricks, preserving integer cells across render-origin changes. Retain
structural data in a torus. Reconstruct every entering brick and every
brick touching old or new changed bounds from **all** intersecting current
sections, including unchanged neighbours. Static and moving structure
contribute. Moving receivers only read. A new scene or lattice, reenable,
lost cache or abandoned writes require a fresh build. A view cut alone
changes no world data. Commit placement and revisions on finish (G-1–5).

Use Schwarz & Seidel (2010) conservative triangle/box coverage in compute
over mesh sections of at most 128 triangles. Clip to each cell for projected
area. Section references retain the original mesh and section indices and select
the current registered displaced vertices independently of ray acceleration.
Bound section and brick batches separately. Accumulate all section batches
before resolving a brick. Unlit surfaces keep coverage and emit their base
plus emission when eligible, with zero diffuse reflectance. Read
current positions and mapped materials from the shared scene source,
with voxel-sized texture footprints. Fixed-point integer sums make collisions order independent. Resolve
to six signed faces (+X, −X, +Y, −Y, +Z, −Z), each with diffuse albedo,
opacity, HDR emission and independent directional-caster opacity. Route a
single-sided surface only to front-facing axes, a double-sided one both
ways. Directional casters block both signs regardless of radiance sidedness.
Non-casters still block local light and contribute bounce. Only
a bounded batch of dirty bricks needs atomic storage.

On resolve retain a packed list of occupied signed faces per toroidal
brick, and retain each face's direct radiance and opacity in a toroidal
direct-radiance buffer. On a structural rebuild scan the brick counts to
place groups of up to 64 faces in logical coordinates for indirect dispatch.
When only inner cascades scroll or local GI-emitting lights change, compact
and relight only the entering bricks and bricks overlapping changed local
light bounds; fall back to relighting all occupied faces on a fresh build,
global lighting/structure/mask/sky/decal/light-grid change, light-edit
journal overflow, or outermost-cascade scroll. Publish the toroidal direct
radiance into the logical direct target (writing zero for empty faces) before
filtering and propagation. Structural publication initializes the second
bounce target. Local lights may opt out of GI injection with
`Light::emits_into_gi = false` (default `true`); opted-out lights never
contribute to voxel lighting or invalidate the cached field. Reuse the
published result without a scene GI dispatch when placement, visibility,
structure, GI-emitting lights (including the local-light enable), environment,
sky layer, decals and light grid are unchanged.

Inject current emission and diffuse direct illumination before shadows
using structural visibility, including directional caster rules. Bias each
visibility walk by one cell along the emitting face normal (and keep
one-cell clearance across coarser handovers) so grazing rays clear the
emitting surface, and test only axes crossed before reaching a local light
so lights mounted near a ceiling or wall do not self-occlude in their own
slice. Share one bounded visibility budget across sky and light rays per
face, treating exhaustion as occlusion. Low averages four 45° hemisphere
rays for sky.
Medium and High first filter structural opacity in the pending output.
Apply sky only to the fraction escaping the same diffuse cones used for
propagation, then overwrite that temporary field with the second bounce.
Use current procedural diffuse axes across the entire coverage fade and
outside it, including with GI off. Publish
premultiplied outgoing radiance and opacity in logical order in one
RGBA16F 3D texture (6N × CN × N for C cascades). Mips 1 through 3 composite
front to back along each face, averaging the four transverse lanes
(Crassin et al. 2011). Medium and High gather once from the first result
and add the reflected contribution to first-bounce radiance into separate
output in the same frame. Never feed last frame's light back.

All emissive surfaces enter the same directional field. Normalize emission
by occupied area up to full coverage, or by emitting area if it exceeds
one cell. A dark backing cannot dilute a coplanar overlay. Keep signed
depth bounds while voxelizing. When the entire non-emitting layer lies
in front of the emitting layer, attenuate by its projected coverage.

Combine opposed signed faces in proportion to occupied projected area.
Use maximum directional opacity so an empty orthogonal face cannot dilute
a sheet. Composite premultiplied surface taps at geometric distances, one
integer mip per step, fading to the next cascade in the common two-cell
ring. Skip repeated sub-cell taps in coarse grids. Keep Godot ed1daf0's
hemisphere quadrature and geometric normal bias without snapped
near-layer overrides that create step discontinuities on flat walls.
Blend a single macro-skipping sky walk along the dominant specular direction
with diffuse escape by roughness for partial coverage, weighting by
`4v(1−v)` for ray visibility `v`. Empty sky returns one and a sealed room
zero regardless of emission. Diffuse escape uses current diffuse sky
projection without a second cosine or π division.

Inline and deferred receivers use the same sample. Direct voxel injection
and receiver diffuse escape gate sky light by `LightGrid` sky visibility
(`1 − field.a`), and direct voxel injection gates directional light by
`grid_sun`, so unloaded exterior geometry cannot leak daylight into
grid-occluded interiors while interior emitters and local lights bounce
normally. Inside coverage take
the componentwise maximum of bounce and `LightGrid` local light. Outside,
use grid light plus ambient times grid visibility. Blend specular visibility
from grid visibility to its minimum with directional GI visibility by
coverage. With no grid use zero local light and full grid visibility.
`AmbientFloor` remains camera-only, weighted by occlusion before material
occlusion and AO, never injected or used in captures.

## Runtime light grid (D-211)

A scene may hold one game-updated `LightGrid`. Content defines its axis-aligned
placement and cells. Scene packs x-fastest boxes off-device and writes them
into one RGBA16F 3D texture (linear irradiance / PI, one minus sky visibility).
Zero means open sky and no local light. Whole-cell moves retain overlap and
clear entering cells. A render-origin move only translates the placement.
Box edits affect current shading and leave geometry and shadows intact.

Lit group 0 and deferred source completion read the same texture with the
existing linear sampler on both tiers. No new pass. Shading samples half a
cell along the geometry normal, with optional plateaus and a one-cell fade
beyond the edge. The field supplies a componentwise minimum for bounced
diffuse light. In uncovered space it supplies local light plus sky-scaled
ambient. It caps environment sky visibility and attenuates directional
light smoothly below 15% visibility. Camera fill remains separate.
No grid leaves the existing lighting unchanged.
