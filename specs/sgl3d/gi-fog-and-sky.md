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
clustered lights (baked ones too) through their records and the shared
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
fog, probe captures, ray hits and the dynamic GI volume take one sun colour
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
binds wherever a map's atlas is bound, so surfaces' diffuse and specular
environment light, the dynamic GI volume's misses, the fog's ambient share,
probe captures' sky, ray hits and source completion's sky read a procedural
sky through the one sampler (`pmrem_sample`) with no branch. Its sharp level
is the sky-view table without the lights' discs, whose reflection is each
light's own highlight; the rest is Three r185's GGX filter. The atlas is
refreshed in place over a 16-step cycle, one step a frame, started when the
sky-view table has changed since the cycle's capture, and whole on a new
atlas and in a frame where the game cuts the camera
(`FrameInput::camera_cut`) to a sky the atlas does not hold (a cycle
under way, or the sky-view table computed in that frame). The atlas is
the world's sky, not the view's picture: a resize or any other restart
of the view's history leaves its cycle as it is, and so does a cut under
the sky it holds ([D-179](../decisions.md)). The
step and the atlas's revision advance when a frame is finished. The dynamic
GI volume takes a changed revision as a changed environment (D-62: one
environment format and a bounded step a frame, not Bevy's second cube format
refiltered whole every frame). Its aerial perspective, the air's haze over
distance, joins the frame's one fog volume ([Fog](../sgl3d-architecture.md#designs-that-span-stages)).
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
## Irradiance volume

Diffuse light the game computes over a lattice of
cells and keeps up by region (a voxel world's propagated sky and block
light at a metre, a level's bake), which every receiver within the lattice
samples by its position: a port of Bevy's irradiance volume (revision
9d12036: `crates/bevy_pbr/src/light_probe/irradiance_volume.rs`, the voxel
texture and its bindings, its layout at 36-57 and its case for ambient
cubes over spherical harmonics at 71-114; `irradiance_volume.wesl`, the
sample, 51-74; `light_probe.wesl`, the containing test and the border
weight, 126-141; `render/pbr_functions.wesl` 683-711, the lightmap, else
the volume, else the environment's diffuse, which SGL3D follows for the
volume, whose share replaces the environment's diffuse, but not for
charts, which add to it where Bevy's lightmap drops it
([D-56](../decisions.md)); `bevy_light/src/probe.rs`
338-363, `IrradianceVolume`). Each cell is an ambient cube, Valve's six
colours along +X, −X, +Y, −Y, +Z and −Z (Mitchell 2006, as Bevy cites
it), the `AmbientCube` a moving instance carries, and a receiver takes the
three faces its normal points to, weighted by the normal's squared
components, as Bevy samples (irradiance_volume.wesl 59-73) and as
`ambient_cube_irradiance` already blends an instance's cube: one formula,
one owner. Taken: Bevy's one 3D texture of the six faces, (Rx, 2Ry, 3Rz),
the negative faces below the positive and the X, Y and Z faces in turn
along z (36-57), filtered by three hardware trilinear taps, which Bevy
chose its cells for over the fetches that packed spherical harmonics need
(84-95); the sample clamped to the edge cells' centres (54-57), so any
filtering sampler serves and `baked_sampler` does; values in irradiance /
PI on the directional lights' scale; and the volume's place between the
charts and the environment's diffuse. Changed, each a decision beside the
port's provenance: a face is one RGBA16F texel, not Bevy's RGB9E5: its rgb
the face's own light (irradiance / PI from the world's emitters, and
whatever bounce the game's field carries) and its a the sky's occlusion
toward that face, one less the share of the frame's ambient (the
environment's diffuse light and the hemisphere fill) that reaches the cell
from that side, so a zero texel is the fallback. The sky changes with the
frame, and a cell that holds it baked, as Bevy's do, rewrites every cell
when it does (78.6 MB over 160 × 128 × 160 m at 1 m in Bevy's format)
where a visibility rewrites none, as Frostbite's baker outputs sky
visibility beside its lightmaps and irradiance volumes (O'Donnell,
Precomputed Global Illumination in Frostbite, GDC 2018, p. 4) and
Unreal's stationary sky light bakes its occlusion as a bent normal so its
colour changes at runtime; the sky-specular occlusion below needs the
visibility apart from the colour; and RGB9E5 has no fourth channel, so a
visibility beside it costs a second texture and binding and either a
second set of taps (a face's visibility, 30 bytes a cell) or its direction
(a cell's, 25 bytes). RGBA16F holds both in one texture at three taps, 48
bytes a cell against Bevy's 24 (157 MB against 79 MB for that volume,
5.3 MB against 2.7 MB for a relight of 27 chunks of 16³), the encoding
every baked irradiance source shares (`irradiance_half`), its 10-bit
mantissa above RGB9E5's 9. RGBA8 in an sRGB encoding under a maximum the
game declares for the volume, Bevy's 24 bytes a cell, keeps the dark
values, the curve spending its codes on them, about two and a half
decades below that maximum; its cost is the maximum itself, a field of
the placement the game must choose and above which light clips, and the
range beneath it, so it is not taken while memory allows and is the
measured fallback should the consumer's route prove memory the limit
(Bevy's case against LDR cells, 84-95, is against a scale per cell, which
breaks the hardware's filter, not against one for the volume). A game
whose bake holds the sky,
as Bevy's Blender bakes do, writes it into rgb at an occlusion of 1 and
has Bevy's volume at a static sky. One volume, an axis-aligned lattice in
the render frame as the dynamic GI volume is, in place of Bevy's eight
transformed cubes blended per fragment: no consumer needs several or a
rotated one, and the determination has one place for it. A scroll
([Scene content](scene-content.md)) copies the cells that stay to their new
texels in place, through a stripe a chunk (16 cells) thick across the
axis, and clears the ones that enter, as Godot's SDFGI scrolls its
cascades' textures and probe history by a copy when its camera crosses a
cell (sdfgi_preprocess.glsl `MODE_SCROLL` 174-183, gi.cpp 2121-2175), in
one command buffer the scene submits at once, so the region writes the
game makes next land on the moved field; the faces share one texture,
whose filter cannot wrap within a slab, so the cells are not stored
toroidally as the dynamic GI volume's probes are, and Bevy's clamp stands.
Considered and not taken: stacking the six faces along y alone, (Rx, 6Ry,
Rz), whose x and z a sampler could repeat so a horizontal scroll moved no
cell; it is taken up only if the example's measurements show the scroll
copy hitching. The volume's share is 1 within the extent, fading to 0 over the one cell
past each face, as the dynamic GI volume's share fades past its edge,
through the one fade function (AR-2), so a receiver hands over to its
fallback without a seam; Bevy's falloff is not taken: its default is 0 and
its ramp lies inside the cube. Before the clamp the position is offset
along the receiver's geometry normal (when nonzero), not its shading normal, by half a
cell, the offset that lands a receiver on a cell face at the adjacent
cell's centre, so a voxel face reads the air cell before it, never the
solid one behind it, and the hardware filter smooths it across the face's
corners; the precedent is Godot's SDFGI `normal_bias` (gi.glsl 195; 1.1
cells by default, environment.h 161), while its VoxelGI's (gi.glsl 538)
defaults to 0 (voxel_gi.h 53). After clamping `stp` to `[0.5, resolution - 0.5]`,
`IrradianceVolume::step` (`0.0..=1.0`, packed in `Frame::irradiance_volume_step`)
continuously shapes the intra-cell coordinate through a smoothstep plateau remap
(following Quilez's smooth bilinear texel remap): `0.0` leaves `stp` bit-identical
to hardware trilinear filtering, intermediate values widen flat plateaus around
each cell centre while smoothing across cell boundaries, and `1.0` sharpens to
cell-edge plateaus without bleeding outside the clamped slab. The faces are blended by the shading
normal, as Bevy's `N` and an instance's cube are. Not taken: Bevy's
`intensity` and `affects_lightmapped_meshes` (a charted receiver keeps its
bake, as with the dynamic GI volume) and its per-view clustering of
volumes. A receiver the volume lights takes a(n) × ambient(n) + rgb(n),
the blended visibility (one less the blended occlusion) and the blended
own light, in place of the environment's diffuse light and the hemisphere
fill, through the one path the dynamic GI volume's irradiance takes,
recorded apart as the ambient that ambient occlusion weights: a(n) scales
both terms of the ambient, of which the environment's keeps the surface's
`environment_scale` and the hemisphere fill has none, and rgb(n) takes no
`environment_scale`, as the dynamic GI volume's irradiance takes none; at
a dynamic GI probe's hit the field is taken whole, `DYNAMIC_GI_BOUNCE`
damping the dynamic GI volume's own share alone. The field holds the
metres-scale visibility of caves and overhangs, the screen-space occlusion
the sub-metre, as Godot occludes its VoxelGI's and SDFGI's ambient by its
AO (scene_forward_clustered.glsl 2141); the rest of its share, at its
border, comes from what follows it in the determination. Under
`IrradianceVolumeRole::Override` (the default), across its extent it covers
the dynamic GI volume and the ambient cubes: authored light wins, an unwritten
cell reading as the frame's ambient whole, and a game that wants the dynamic GI
volume or its cubes in a region leaves that region uncovered. Under
`IrradianceVolumeRole::Baseline` (`FRAME_IRRADIANCE_VOLUME_BASELINE`,
[D-188](../decisions.md)), the irradiance volume sits beneath dynamic GI:
active dynamic GI cascades take share `s_gi = gi.share`, the irradiance volume
takes `s_field = (1 - s_gi) * field.share` (so receivers outside cascades or in
rock-occluded cells with `gi.share == 0` hand over to the volume rather than open
sky), and the remaining `fallback = (1 - s_gi) * (1 - field.share)` falls back
to `frame_ambient` (and a moving instance's ambient cube). Within active GI,
diffuse irradiance is floored at `floor_light = field.light * field.share`
(`max(gi.light, floor_light)`, or `max(gi.light * DYNAMIC_GI_BOUNCE, floor_light)`
at a probe hit so `DYNAMIC_GI_BOUNCE` is not applied twice) and sky visibility is
capped by `sky_cap = mix(1, field.sky_visibility, field.share)`
(`min(gi.sky_visibility, sky_cap)`). Under `Baseline`, directional lights are
also gated by the volume's sky visibility whenever their shadow or ray
visibility is positive across raster, blended, capture, reflection-ray and DDGI
probe-hit shading: `mix(1, smoothstep(0, 0.15, v.sky_visibility), v.share)` for
`v = irradiance_volume_light(origin, geometry_normal, toward_light)`, blocking
sunlight underground when distant shadow casters unload while preserving open
sky. Under `Baseline`, escaped DDGI probe rays (`trace.wgsl`) likewise gate
their open-sky and hemisphere miss radiance at the probe via
`probe_field = irradiance_volume_light(probe_pos, vec3(0), direction)`:
`miss * mix(1, probe_field.sky_visibility, probe_field.share) + probe_field.light * probe_field.share`. The sky's visibility occludes the sky's specular too, as
Frostbite's sky visibility and Unreal's baked sky occlusion occlude their
sky light (O'Donnell p. 4; Unreal's Sky Lights), where Bevy's volume
touches no specular: where the volume lights a receiver, a(n), the
visibility blended at its normal, multiplies the visibility from which
Lagarde's occlusion is derived (Lagarde and de Rousiers 2014; Filament's
`SpecularAO_Lagarde`, `specular_occlusion` in
`shading/occlusion.wgsl`, the one owner of their occlusion, so
completion and `shade_lit` call one function, AR-1), for the sky's share
of a lobe's environment specular alone: a probe captured in the cave
already shows the cave, as Unreal's sky occlusion occludes its sky light
and not its reflection captures, so probe specular keeps the occlusion
completion derives from the ambient visibility. It applies in completion
for the camera's opaque surfaces, which read a(n) from the alpha of the
ambient target ([G-buffer](shared-contracts.md)), in `shade_lit`'s
environment specular for probe captures, world-space ray hits and blended
surfaces, and in the sky's share of a receiver's traced lobe's fallback; a
surface without ambient occlusion (a capture, a hit) takes the sky's
visibility times its material's occlusion. It does not touch what a trace returned (the
screen-space method's radiance, a world-space ray's hit), which the scene
itself occludes, nor direct light from any light, nor emission. It is no
chart: a receiver it lights still takes baked scene lights, so a fixture
the game writes into the field is not also a scene light, or the game
leaves the field's share of it out, as for ambient cubes; and it is
game-authored lighting, which `FrameInput::baked_lighting` turns off with
the charts and cubes. It has no pass and takes no place in the stage
order: region writes go through the queue when the game makes them,
prepare uploads nothing for it, and lit group 0 lends its texture to
every view that shades, so the camera's opaque, masked and blended
surfaces (receivers included), probe captures, world-space ray hits and
the dynamic GI probes' hits sample one field. The fog's ambient share
does not sample it; Godot's volumetric fog takes its VoxelGI and SDFGI
(volumetric_fog_process.glsl 705-760), the practice to follow in a change
of its own. The game owns the field's values, lattice and extent, when it
scrolls and which regions it writes and when; SGL3D owns storage,
encoding, layout, upload, sampling and composition, and nothing about it
is a setting (S3D-6). It costs 48 bytes a cell, three 3D taps per
fragment it lights, each region write's six faces once through the queue
(one write per face slab, packed before the write on the game's thread)
and, on a scroll, two copies of the cells that stay (into the stripe and
out of it), a clear of the ones that enter, and the stripe and a stripe
of zeros, kept once for each axis scrolled along; a frame uploads
nothing. A filtered RGBA16F 3D texture written and copied by region is core WebGPU,
so the browser runs the same volume within its `maxTextureDimension3D`.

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
(`!probe_hit && (view.flags & VIEW_PROBE_CAPTURE) == 0u`), excluding DDGI probe
ray hits and static reflection probe captures so no non-physical bounce energy
enters probes, and runs identically across inline shading (`surface.wgsl`'s
`surface_irradiance`, under coat) and deferred GI resolve
(`stages/reflections/source_gi.wgsl`'s `source_deferred_light`, in both the
`Baseline` and non-`Baseline` branches) before material occlusion and XeGTAO.
## Dynamic diffuse GI

Coloured bounce light from the frame's lights, the
scene's lights, emitters and the sky on static and moving surfaces, from
the volumes of probes the game places, up to four cascades
([Scene content](scene-content.md)), kept up
by rays through the scene's ray source each frame within a budget: a
port of Wicked Engine's DDGI (`ddgi_rayallocationCS`, `ddgi_raytraceCS`,
`ddgi_updateCS`, `ddgi_updateCS_depth`, `ShaderInterop_DDGI.h`, after
Majercik et al. 2019 and 2021). It runs on the Extended binding tier
alone, whose lit group 0 binds its probes; on Basic the renderer builds
none of it and `Settings::dynamic_gi` resolves to `Off`
([Binding tiers](../sgl3d-architecture.md#designs-that-span-stages)). Each probe's irradiance is the bordered octahedral colour map
Wicked stored before it moved to spherical harmonics (revision 95e357f:
`DDGI_COLOR_TEXELS`, `DDGI_COLOR_BORDER_OFFSETS`, `ddgi_probe_color_uv`,
six by six texels and a border, as Godot's SDFGI probes are), its depth
the bordered sixteen-by-sixteen map of mean and squared distance both
revisions keep, each bilinearly filtered through `baked_sampler`; each probe advances
through twelve interleaved groups of Fibonacci rays on its actual turns.
Following Godot b13043816a `sdfgi_integrate.glsl` 180–192 and 323–345, each
group replaces its own prior observation. SGL traces scene triangles,
retains directional texels and repeats both the orientation and light
sampling for a given group. A pause or a skipped turn advances nothing.
The first cycle averages depth and sky from the start on turns with
at least 32 light rays so a grazing miss cannot dominate a new cell for
seconds. Sparse depth estimates keep the ordinary slow blend.

Keep twelve RGB half samples per
directional texel with their valid lengths (3,456 extra bytes per probe).
Average the valid group estimates in float precision. After an edit, a
supported change exceeding the noise threshold on corresponding paths
shortens the average to the last four turns, then it grows back toward
twelve. This preserves multiple observations during a switch (G-6, G-8,
G-12). Rising energy needs at least two contributors to speed up.
An unobserved texel keeps its light and ends the consecutive run.
The first observation after a gap uses the multiscale estimate. Restarted and newly
scrolled probes start with no history. The estimator still drives scheduling.
Depth and sky visibility accelerate only after a potential change to occlusion.
Other scene edits, including material and irradiance writes, conservatively
count as potential occluder changes.
Scrolling alone preserves the retained probes'
filtering. A texel with no contributing ray keeps its moments or irradiance
estimator unchanged; on a probe's first turn an unobserved depth texel
starts at the maximum distance and its square, an irradiance texel at zero.
This departs from Wicked's zero blend (RD-2, #713): its denser rays and
RTXGI's normally cover the texels, whereas four rays on a dormant probe
leave most depth directions unobserved. Preserving them keeps visibility
from eroding without raising the minimum ray cost. Not taken, each for
a reason: the later L1 spherical-harmonic
storage and its dominant-light specular (the specular would count the sky
a second time beside the environment specular, S3D-5); the colour map's
BC6H compression (the sample reads what the blend writes); the direct
light Wicked's rays gather from one static light at the probe itself
(SGL3D's baked lights reach every receiver without baked lighting in the
forward pass, and a light enters the probes through the hits it lights);
and the voxel-grid nudge in relocation (SGL3D has no voxel grid;
relocation follows the ray depths alone). Wicked's 0.95 damping of the
bounce is kept, without df44c3d's further division by π, which dims every
bounce by π: the colour map holds irradiance / π, what a hit reflects per
unit of its diffuse colour, as 95e357f bounces it. The stage runs first
after prepare ([Frame](frame-stages.md)). A surfaced active probe with nonzero inconsistency
asks for its share of the cascade's own budget over its period, rounded
down in buckets of four, at least 32 and capped at its distance maximum.
Inconsistency changes cadence so a light edit need not change the
directions. Other requests retain Wicked's scaling by inconsistency
and frustum, with at least one bucket. A probe entering by a partial
scroll asks for its most. Its most rays fall with the log2 of its distance from the
camera in the least spacing, from the tier's most within one spacing to
an eighth of it at 128, as Wicked's surfels' rays fall by their level
(4323a33c `SURFEL_RAY_BOOST_MAX` to `_MIN`). A frame traces at most the
tier's budget of rays, its fixed rays included: 128 probes at the tier's
most, as Wicked's surfel GI traces at most its `SURFEL_RAY_BUDGET` a
frame, which #120 had left to the per-probe maximum alone. A blended
probe traces on its turn alone, once in a period that grows with that
level, from every frame within one spacing to every eighth at 128 and
doubling beyond to every 32nd, at a phase its hash staggers, as Wicked's
surfels re-trace by their distance level (`SURFEL_RAY_UPDATE_PERIOD_MAX`
and `_CAP`), keeping its light between turns; so a volume whose content
keeps moving costs at most its budget, its near probes keeping up the
most. Three improvements on Wicked (RD-2). Where its requests past the
budget trace nothing in dispatch order, so some may starve, every period
is lengthened by the least power of two (the stride) under which the
blended probes' requests on their turns fit the budget beside the probes
that start, so each probe keeps its turns, near ones the more often; a
probe's phase is Wicked's within its period plus whole periods its hash
chooses, so its turns under a longer stride are among its turns under a
shorter one and a stride that changes from frame to frame skips none
(phases that did not nest starved probes while the stride alternated);
what still exceeds the budget traces nothing, as Wicked's, but the same
requests on every run: Wicked reserves its rays by atomics in the order
the GPU runs its probes, which differs from run to run, so two renderers
given the same frames lit their probes differently ([D-85](../decisions.md)).
The budget is shared out as rooms (the turns', the boundary bin's
starting probes', and the shortened turns' spare, which together never
pass it), and each room by a claim: its probes, in index order from one
a hash of the frame chooses, are granted their rays while those before
them and their own fit, an exclusive prefix sum over each block of 256
probes and the blocks before it (the deterministic form of stream
compaction, Harris, Sengupta and Owens, GPU Gems 3 chapter 39). A claim
past its room traces nothing, nor does a later one in it that frame,
which leaves the room less than one claim's rays. A probe whose
light is changing, its most inconsistent texel above the estimator's
noise (0.2, below which Wicked's estimator catches a texel up at its
least), also takes turns at its period shortened toward one as its
inconsistency rises to one, from the rays the frame's turns and starting
probes leave, so it lengthens no other probe's turns; neither Wicked nor
RTXGI shortens periods (Wicked's inconsistency sets rays per turn, RTXGI
leaves scheduling to the application), so this is SGL3D's own. Counted
toward the stride, those turns doubled every probe's period on
Hyperdrive's course from noise alone (#196). After an edit the G-12
window also lets visible probes use spare turns before inconsistency rises.
On restart or a full scroll, share the cascade's available budget evenly
up to each probe's distance cap if it permits both the farthest-probe
density and at least 36 rays per probe
(one classification set plus one light bucket, all rotated on the first
turn). Otherwise unblended probes start at their most rays, nearest first (a
histogram of their distances in the least spacing), with the budget the
blended probes leave, at least half of it, all of it after a restart,
leaving the shortened turns none while they wait; a probe not yet started
traces nothing and weighs nothing, so its receivers keep their fallback,
and the blends run over the probes that traced, which Wicked's, whose
probes always trace, need not. Each probe's
estimator, depth and offset start afresh when it is first blended, where
Wicked starts them all on the first frame. A scroll moves no probe: each
is stored at its lattice coordinate plus the volume's scroll, wrapping, in
the probe texture and the stage's buffers alike (`ddgi_probe_stored`), and
the frame's data carries the scroll, as RTXGI's infinite scrolling volume
stores its probes by its probe scroll offsets (practice only); a frame
that scrolls first clears the planes that enter, in the allocation's
pass, which then start as probes not yet blended through the ramp, as
RTXGI clears its scrolled planes. Wicked's volume does not scroll. The
rays are traced through `scene_trace_nearest` over both kinds and both
sides of every triangle, which the hardware path replaces
underneath as Wicked's `ddgi_raytraceCS_rtapi` replaces its software
trace ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)). A single-sided
material met from behind (the inside of closed geometry, or the outside
of a shell built to be seen from within) brings no light, is skipped in the
irradiance radiance blend while still occluding sky visibility (as RTXGI's
`ProbeBlendingCS` skips back-face rays in radiance; practice only), and
shortens the ray's depth to a fifth, as Majercik et al. 2021 and RTXGI's probe
trace (practice only) treat back faces, so the probe takes nothing from
behind the surface and receivers beyond it weigh the probe as occluded; a
primary probe ray leaving the front side of a surface the probe sits on (an
exact `t = 0` single-sided back-face tie, where `-0.0 >= 0.0` while front-going
rays also hit `+0.0`) steps to `2^-126` (`scene_ray_after`)
and re-traces up to twice (`DDGI_MOST_COPLANAR_SKIPS`, AR-12) while keeping
front-face hits at `t = 0`, strictly positive back-face distances (`t > 0`,
where the probe lies behind an unbacked shell), and adjacent walls intact
([D-197](../decisions.md));
a double-sided material's back face is a surface, shaded, its depth
pushed in to 0.9 as Wicked pushes it. The fifth is the depth map's
alone: the relocation takes a back face of either kind at Wicked's 0.9
of its distance (`ddgi_ray_keep_depth`), as RTXGI's relocation restores
the distance its trace shortens, so a back face pushes a probe only from
within Wicked's keep distance, scaling the first turn's relocation push by
`4 / max(ray_count, 16)` so coplanar probes clear `DDGI_KEEP_DISTANCE` in one
turn without overshooting before settling at `0.01` a turn, and re-seeding
irradiance and depth estimators whenever an unblended or inactive probe wakes
(G-5, G-8, #954, #1084). A hit is shaded through
`shade_ray_hit` for its diffuse
radiance alone, as the fourth shadow receiver kind, the probe hit: its
direct light is one light drawn from the frame's directional lights and
the volume list's lights the hit takes, each by its share of the
luminance of the diffuse light they give the hit unshadowed (a weighted
reservoir over the lists with one random number, mapped back to [0, 1)
after each light), and returned over that share, so the hit's unshadowed
light is exact whatever the draw, a dim light among bright ones is not
multiplied by their count, and only the drawn light's shadow is sampled
(`probe_hit_light`, [D-168](../decisions.md); uniformly, times their count,
before it), its
visibility one any-hit ray from the hit toward the light (a point's or
spot's position, a directional light's direction, and for a rectangle a
point drawn uniformly on its face, as Wicked draws it), from 0.001 past
the hit to 0.001 short of that point (the light's end of the ray as
ray-traced shadows take it), through the one
acceptance predicate over both kinds and both sides
(`scene_segment_visible`; on the hardware path a query whose traversal
ends at its first accepted hit, `TERMINATE_ON_FIRST_HIT`), a
directional light's ray under `SCENE_SIDES_DIRECTIONAL_BOTH`, which also
passes every triangle of a material that casts no directional shadow
(`asset::Material::casts_directional_shadow` off), as the cascades and
the directional light's ray-traced shadow do, so a ceiling a game marks
so leaves the light under it sunlit for the probes as for the camera
(#1004), and a local light's under `SCENE_SIDES_BOTH`, which stops at it,
as the local atlas does,
as Wicked's `ddgi_raytraceCS` samples one light per hit with one shadow
ray, and never a shadow map, the light and its point drawn by Wicked's
random numbers, seeded by the ray's probe, index and sample group, where Wicked's seed is the ray's place in the frame's list, which
its atomic allocation orders differently on every run
([D-85](../decisions.md)); that visibility takes the light's shadow
opacity through `shadow_opacity_visibility`, and at or below
`SHADOW_OPACITY_CUTOFF`, or for a light that casts no shadow (a scene
light without `casts_shadow`, a directional light without the frame's
cascades), the ray is not cast and the light reaches the hit
unoccluded, as it reaches every other receiver (S3D-5: one lighting
model across GI) and as Godot's VoxelGI traces only a light with a
shadow, so a casting light the camera's atlas has no room for, or that
lies outside the camera's view or its cascades, shadows a hit as any
other and nothing it lights leaks through walls into the probes; its
indirect diffuse by the one determination
([Surface shading](shared-contracts.md)), which gives an unbaked hit the
volume's own last frame, damped, and so bounces without end; and its
emission. A material that does not emit into GI (`emits_into_gi` false,
`MATERIAL_EMITS_INTO_GI` clear: a glowing fixture a scene light stands
for, which the probes would otherwise take twice, from the fixture their
rays meet and through the light) gives a probe hit none of the light it
gives off itself, its emission and an unlit material's whole colour; the
hit still ends the ray and, lit, reflects the light that reaches it. That
is Unity's emission GI flag None (`MaterialGlobalIlluminationFlags.None`,
practice only), which keeps a material's glow out of its GI while the
object stays a GI contributor, the one engine control aimed at a glowing
surface's light. Not taken: Godot's `GeometryInstance3D.gi_mode`, Unity's
Contribute GI and Unreal's Affect Dynamic Indirect Lighting, which take
the whole object out of GI, occluder and bounce surface too, and would let
the probes' rays through a lamp to what lies behind it; the per-light GI
scales (Godot's `Light3D.light_indirect_energy`, Unity's
`Light.bounceIntensity`, Unreal's Indirect Lighting Intensity), which
remove the light's own bounce, the share the probes should keep, and
leave the emitter's duplicate. Wicked's DDGI gathers every hit's emission
(df44c3d `ddgi_raytraceCS.hlsl` 502, under an inclusion mask of 0xFF)
and Bevy Solari's emissive meshes are its lights, so neither has a
control. It is the material's content (S3D-6), as a light's `specular`
pairs with a fixture reflected as an emitter, and `shade_ray_hit` applies
it for the probe-hit receiver alone, so the portable and hardware paths
share it and world-space reflection hits and probe captures show the
fixture glowing. A miss takes the environment's radiance along the ray as the
diffuse environment turns and scales it, plus the hemisphere fill as the
radiance field whose irradiance it is (its sky colour above the horizon
and its ground colour below, times its intensity over π), so a receiver
nothing occludes takes from the volume what the ambient gave it; under
`IrradianceVolumeRole::Baseline`, that miss radiance is scaled by
`mix(1, probe_field.sky_visibility, probe_field.share)` and summed with
`probe_field.light * probe_field.share` from
`irradiance_volume_light(probe_pos, vec3(0), direction)`, so escaped underground
rays do not inject open sky. The
blends then write the probes. The trace binds the volume's lit group 0
and group 1 and takes its ray list and writes its ray results as textures
([Bind groups](shared-contracts.md)); the allocation and the blends bind the
stage's own. The probe texture is the stage's, one RGBA16F texture of
three regions, the irradiance maps, the depth maps (each texel's mean
and mean square ray distance in units of the volume's longest spacing,
where Wicked's are in world units, whose square half precision cannot
hold past a spacing of about 170 m) and one texel per probe of probe
data (its relocated offset as three halves and whether it has been
blended and is active or dormant, RTXGI's probe data), a layer of one
array texture to each cascade, each layer sized for the largest,
and lent through lit group 0 to every view that shades, so the camera's
surfaces, blended surfaces, probe captures, world-space ray hits and the
probes' own hits sample one volume, as Wicked's world-space DDGI applies
in every camera. The sample is Wicked's `ddgi_sample_irradiance`: the
eight probes about the point, weighted trilinearly, by a backface test and
by Chebyshev visibility from the probe's depth moments, reading irradiance
by the surface normal. Improved on Wicked (RD-2) twice. The weights are
RTXGI's (practice only): the backface test is the whole wrap-shading
weight and the weight's floor RTXGI's, where Wicked's hard backface test
and higher floor tie every probe of a receiver facing a nearby wall at the
floor, so it takes the light beyond the wall. Visibility is tested from
the point offset by Majercik et al. 2021's self-shadow bias toward the
viewer and the normal, scaled by the least spacing, in the form of the
paper's reference implementation in G3D (practice only), where Wicked
offsets it a millimetre along the normal, so a surface does not shadow
itself against the probes the wrap weight lets weigh. The receiver's cell
and trilinear weights stay its own position's, where G3D and RTXGI take
them from the offset point, so a surface's light does not shift as its
viewer moves. A receiver nearer a wall than that bias, facing it and seen
head-on, tests visibility from beyond the wall. A near-plane tie steps toward
the receiver's front side in lattice coordinates. Its rounding allowance
follows each local axis, not the distance from the world origin. A probe's trilinear weight
is floored at RTXGI's 0.001 on each axis (practice only), and the cell is
the lattice's last on an axis for a receiver on or past its high face:
the sample skips a probe that lights nothing, and a receiver on a lattice
plane, or in the fade past a face, whose nearest probes are skipped takes
its cell's others, as a receiver within the cell does
([D-108](../decisions.md)). Probes strictly behind the receiver's geometric
tangent plane (`dot(probe_pos - position, plane_normal) < 0`) fade smoothly
over `0.15` of the cascade's least spacing down to `2^-15` whenever open
front-side probes carry a pre-trilinear share of the cell (so receivers on a
lattice plane still suppress behind-plane relocated probes despite the `0.001`
trilinear floor), dropping below-deck probes on
thin elevated structures under the `10^-5` fetch threshold while preserving
behind-receiver room probes whole when front-side probes lie occluded beyond
a nearby wall or inactive ([D-186](../decisions.md), [D-197](../decisions.md)). Each probe is classified,
as RTXGI classifies its probes (practice only): one more than a quarter
of whose fixed rays meet single-sided surfaces from behind, inside
geometry or beyond a wall, is inactive, weighs nothing in the sample and
traces the fewest rays. Its fixed rays are RTXGI's 32 directions spread
evenly and never rotated, unshaded and not blended, as RTXGI blends none,
so its class holds still while what it sees does; where RTXGI traces all
of them every update, a probe's first turn is classified from the share
of its rays that met back faces, its second traces all of them, which
classify it, and its next seven none, so its first turns cost no more
rays than any (all of them on its first turn tripled the probes a moving
camera leaves waiting to start at High, about 6.7 times at Low, the budget leaving starting probes their
share), then it traces four each turn after its others and is
classified again from all of them once a cycle of eight turns (the share
of each frame's rotated rays, even blended over frames, wandered across
the threshold, and a far probe's first turn traces as few as 32, whose
class it had kept for its whole first cycle). During geometry edits an
inactive probe past its initial rest takes all 32 fixed rays on its turn and discards
any partial count. A moving door can uncover a probe in one turn, and
counting back faces from earlier poses then delays the new shadow.
These rays share the same frame budget. Its second phase finds
whether a fixed ray met a front face within the probe's cell, the
spacing about it on each axis. Improved on RTXGI
(RD-2), which deactivates a probe without one for every receiver,
such a probe is dormant: static receivers skip it, so a probe diagonally
beyond the edge or corner of a room of single-sided walls, which sees few
of their backs and so passes the first phase, lights no wall; moving
receivers keep it, so a moving instance in open space is lit from its
first frame, where RTXGI's probes about it wait for their fixed rays to
find it; and it traces the fewest rays, but one whose cell the world
bounds of a drawn moving instance reach into traces as an active probe, so
the light about the instance keeps up with it. The renderer gives the
stage those bounds each frame, at most `DDGI_MOST_MOVING_BOUNDS` (256) of
them, the nearest the camera, the cap on the allocation's walk over them
(AR-12). A static object so small that no probe's fixed rays meet it
within their cells takes its other indirect light, and a probe's class
follows a change in what it sees within a cycle of its turns. A probe not yet blended,
inactive, or dormant for a static receiver weighs nothing, and a receiver
whose eight probes all weigh nothing keeps its fallback; a probe ray's hit
takes the volume's own zero there instead, as Wicked's and RTXGI's hits
sample their volumes, so the probes' bounce starts from their own light
and never from the sky's fallback, which would carry the sky about a
closed room for seconds. A volume whose light has converged pauses, as
RTXGI's sample pauses one whose probe variability (the mean coefficient of
variation of the active probes' irradiance texels) has settled
(RTXGI-DDGI f33e496, samples/test-harness/src/graphics/DDGI_VK.cpp
1629-1637 and DDGI_D3D12.cpp 1239-1246, practice only): it traces
nothing and its probes hold their light while what that light follows
holds still. The volume follows changes to scene content visible to probe
rays, local lights, the irradiance volume (placement, `role`, `step` and
cell writes), and frame lighting. Specular probe changes, including live
cube publication, do not count because diffuse probe hits skip specular.
Transient effects and unchanged values do not count either. Deforming
instances' poses and deformations count only on the hardware path, whose
rays see them. The other inputs are the frame's data but for the camera's cascades and
the clock (whose animation phase counts while an opaque or masked
material's record moves, `Material::record_moves`, which the scene's
materials count; the rays pass through blended ones), the
environment bound, the quality, whether the probe hits' light list takes
the scene's lights (a diagnostic setting) and the placement. Improved on
RTXGI (RD-2), whose sample pauses below a threshold each scene sets,
which SGL3D has no scene to ask for: the volume has converged once the
mean of its variability over a window of 16 turns of the slowest probe
(16 times the longest period including the stride, counting frames between
turns but not startup; dormant and inactive probes also set the pace so
their fixed rays can discover changed geometry before the stack pauses;
each frame's variability weighed by the share of the probes that
blended) falls by less than a tenth from the last window's, the plateau
RTXGI describes, and never while a probe has yet to start. The allocation decides it on the GPU from
the blends' last windows, so nothing is read back, and a paused frame
costs the allocation alone.
*Cascades* ([D-166](../decisions.md)). The scene's volumes are a stack of
up to `DYNAMIC_GI_MAX_CASCADES` (4), WGSL's `DDGI_MAX_CASCADES`, which a
layout test ties, the finest first, each a lattice with its own scroll,
probes and state, as RTXGI blends several volumes by their weights and
Godot's SDFGI nests its cascades (practice only); one volume is a stack
of one and samples as it did. The frame's data carries each cascade's
placement (`DdgiCascade`: origin, spacing, counts, scroll and fade) and
their count, the probe texture a layer to each at the binding the one
volume's took, so a stage binds no more for them, and the sample's loop
over them has the constant for its cap (AR-12). A receiver takes them
finest first, each its share of what the finer ones left: with shares s,
cascade c weighs s_c (1 - s_0) ... (1 - s_(c-1)) and the receiver's
fallback (1 - s_0) ... (1 - s_last), which sum to one, so no light is
counted twice where two cascades cover a point. The last cascade's share
is the volume's, whole within its extent and fading over the spacing
past each face. One a coarser cascade follows hands over inside its
extent: its share is whole from a spacing and a half within each face
and nothing from half a spacing within it, so the planes a scroll brings
in, which light nothing until traced, lie where it has no share, and it
needs five probes on an axis to have a cell that is whole. A cascade
none of whose probes about a receiver weighs takes nothing, and the next
takes what it would have. To keep a cell whose surviving probes are all
Chebyshev-occluded behind walls from renormalizing their `1e-6` weight floor
back to `1.0` and leaking exterior irradiance and sky visibility into sealed
interiors, each cascade tracks the highest raw Chebyshev visibility (before the
floor) among probes surviving `DDGI_LEAST_PROBE_SHARE` selection and maps it
through `smoothstep(0, DDGI_WEIGHT_CRUSH_THRESHOLD, max_visibility)` (`0.2`),
preserving full brightness whenever at least one well-visible probe survives
(including behind-plane room probes preserved by D-186): each active cascade
advances accumulated anti-fallback coverage `covered += (1 - covered) * share`
separately from remaining visible-light capacity `left -= left * share * visibility`,
so a wall-occluded fine cell still allows a visible coarser cascade to light the
receiver while keeping open-sky fallback out even when coarser cascades are
unlit, dormant, or inactive. The light and sky visibility are the mean over
`covered`, and the returned share is `covered`; a probe ray's hit takes the
share their placement gives (`reach`) whatever their probes hold, and the
stack's own zero, under a whole sky, only over the uncovered part `reach - covered`
(keeping sky out of wall-occluded active cascades). The
hand-over is about the origin the game gave, not the probes: the scene
places the probes at the lattice point nearest that origin and the
frame's data carries the rest as the cascade's fade, within half a
spacing on each axis, by which the band is moved, so the band follows a
camera smoothly while the probes move by whole spacings and a scroll
step changes no receiver's light. Not taken: a band fixed to the probes,
which steps a spacing at every scroll, and a game-side snap, which gives
the renderer no origin to fade about. The stage allocates every
cascade's rays, then traces every cascade's, then blends every
cascade's, so each hit takes every cascade's light as the last frame
left it and no pass reads a layer another writes; each cascade has its
own uniform, state buffers and moving bounds, and each blend writes its
layer alone. The frame's budget of rays is the stack's: the finest
cascade holds half of it, each coarser one half of what remains and the
last the same as the one before it, and the allocation runs from the
coarsest to the finest, each taking its own part and what the coarser
ones left of theirs, so the frame never passes the budget, the finest,
about the camera, has the most, and a cascade that restarts starves no
other. A cascade pauses only while every cascade had converged, since
its hits take the others' light: each one's allocation passes the others
whether it had settled, on the GPU. The pause's inputs leave out the
fades, which move with a camera every frame and change no probe's light;
a scroll changes a placement and wakes the stack. The timing groups sum
the cascades' passes, and the observer reports each cascade apart
(`DynamicGiReport::cascade`). A receiver the volume lights takes its
irradiance in place of the environment's diffuse light and the hemisphere
fill, recorded apart as the ambient that ambient occlusion weights; beyond
the volume's extent a receiver keeps its fallback, the volume's share
fading to nothing over the one probe spacing past its edge, as RTXGI's
volume blend weight fades, so no seam shows there. Where a view defers
the sample (`Effective::deferred_gi`: dynamic GI in effect, a volume in
the scene and `DisabledLayers::deferred_gi` clear), the opaque lighting
pass leaves it out at each fragment that no bake or chart lights (and under
`Override`, no irradiance volume share lights; under `Baseline`, every unbaked
static fragment defers without sampling the irradiance volume in the opaque
pass), that is not moving, and whose clearcoat does not map
its own normal (a clearcoat normal map occupies the G-buffer's second normal
slot in place of the unmapped geometry normal, so those fragments sample
inline): it writes the fragment's
diffuse response under any coat to the ambient texel and marks the lit
alpha negative. The reflection stage's completion then samples the
volumes once for each such visible pixel, from the depth, the G-buffer's
normal and environment scale, with the hemisphere fill for the share the
volumes leave (and under `Baseline`, sampling the irradiance volume with the
same floor, sky-visibility cap, and handover formula), at ambient occlusion's bent normal, in registers that it
multiplies by the response, adds and occludes as it does the ambient, so
a fragment the depth test later hides costs no sample
([D-169](../decisions.md)), and no pass or target lies between the sample
and its use ([D-178](../decisions.md)). Its program composes one of two providers
(`stages/reflections/source_gi.wgsl`, whose group 1 binds the frame
uniform, the probes, the baked sampler, the deferred diagnostic output,
and the `irradiance_volume` 3D texture at binding 4, and `source_gi_none.wgsl`), so
a view that defers nothing binds none of them. Completion writes the
traced lobe's fogged environment fallback (including sky-visibility
occlusion) into an `Rgba16Float` `traced_fallback` target only while a
method's result is composed, so composition reads that fallback directly
without re-evaluating probes, sky, AO, or fog; `DiagnosticTarget::DynamicGiLight` is a target
completion writes only under `Diagnostics::capture_dynamic_gi_light`. The
sample finds every probe's weight before it fetches any irradiance and
fetches none for a probe whose weight is under 10⁻⁵ of the cell's. Every other receiver samples inline in
`shade_lit` as before: the Basic tier, probe captures, ray hits,
transparent and moving surfaces (a planar reflection's view defers as
the camera's does, at the plain normal, since it runs no ambient
occlusion); a scenario test
holds the two paths within three half-float roundings with ambient
occlusion off. `DynamicGiQuality::Ultra` is `High` with up to
`DDGI_MOST_RAYS` (512) rays a probe and 65,536 a frame; the ray list and
results hold the frame's rays one after another, at most its budget, so
every lattice that `fits` takes 512 ([D-177](../decisions.md)). Lightmapped and
atlas-charted static receivers keep their bake and the ambient as before,
and a receiver the irradiance volume lights keeps it ([Irradiance
volume](../sgl3d-architecture.md#designs-that-span-stages));
moving instances and other unbaked receivers take the volume where it
lights them. Ambient cubes stay as
the fallback beneath it: the volume takes precedence where it lights a
receiver, and a moving instance's cube covers it elsewhere (no volume,
the setting `Off`, beyond the volume's fade), as Wicked, Godot and Bevy
keep a baked dynamic-object path (Wicked's lightmapped and ambient
surfaces, the tetrahedral set of probes Godot's LightmapGI bakes, Bevy's
irradiance volumes) beside their runtime GI; retiring them is revisited
only with evidence from the consumer's route. Lightmaps and irradiance
atlases stay too: the volume
lights at probe spacing and cannot hold a bake's texel detail; whether a
consumer's atlas still earns its place is settled on its route by the
owner's look (RD-5) against the volume alone and by the per-pass cost and
memory of each (RD-6). Each probe also records the sky's visibility: in
the alpha of each irradiance texel, the share of its rays about that
direction that met nothing, by the weights its irradiance takes, so a
texel under open sky holds 1 and one in a closed room 0. It blends as the
depth moments do, from history the texel's estimator
words hold in their spare half; a probe's first blend takes its turn's
share whole, and a texel no ray contributes to keeps what it holds, 1 on
a first blend. Sky visibility starts with the irradiance weights. At
silhouettes the depth filter can include both a wall and distant misses.
Their large variance makes the exterior appear visible through the wall.
For sky only, SGL3D discounts that evidence using the existing distance
moments. Use one depth-map texel in units of the largest probe spacing
as the footprint. Combine that width and the measured standard deviation
in quadrature, then shift the mean closer by the increase over the
footprint. Apply the cubed Chebyshev falloff beyond that point with
the original footprint as its width. Scale the sky contribution by that confidence.
Normalize with the greater of the confidence and the blocked fraction
along the normal, so an uncertain exterior sample cannot outweigh
evidence of enclosure and an open deck can still reflect the sky.
This correction changes neither diffuse interpolation nor cascade coverage.
Diffuse-only and probe-hit queries evaluate `a(n)` at the
shading normal, while camera and inline lit surfaces evaluate sky-specular
visibility along the primary specular lobe's roughness-weighted dominant
reflection direction (`normalize(mix(lobe_dir, lobe_normal, alpha))`,
clamped above the geometric tangent plane's horizon so grazing normal-mapped
reflections never dip into below-plane ground texels) and normalize by the
upper-half-space cosine horizon factor `mix(0.5 + 0.5 * saturate(dot(sky_dir, plane_normal)), 1.0, alpha)`
([D-186](../decisions.md)). A receiver the volume lights takes that sky
visibility by the volume's share, through the one path the
irradiance volume's takes ([Irradiance
volume](../sgl3d-architecture.md#designs-that-span-stages)): it multiplies the non-directional visibility from
which Lagarde's occlusion of the sky's share of environment specular is
derived, in completion, composition and lit shading alike, and touches neither
probe specular nor what a trace returned (including `WorldSpaceReflections::All`
sky escapes). The volume adds no specular
term of its own. Recording it is SGL3D's own ([D-59](../decisions.md)):
Wicked's DDGI adds a dominant-direction specular and leaves environment
specular unoccluded (4323a33 `shadingHF.hlsli` 180–192), Bevy's volume
and lightmaps replace the environment's diffuse light alone (9d12036
`pbr_functions.wesl` 692–738), and Godot occludes specular by the
luminance of the ambient light a surface receives (b130438
`scene_forward_clustered.glsl` 2260–2267), a threshold in its
exposure-normalised units. A chart or an ambient cube holds no sky
([D-56](../decisions.md)), so a charted receiver's sky specular keeps its
ambient visibility alone, as its sky diffuse does. The volume is
not a cache of static content: a static edit (#19) marks nothing stale,
and the estimator re-converges the probes the change reaches, as its
upstream does; a render origin move translates the placement and nothing
in the probes. Every pass is core WebGPU (compute, indirect dispatch,
storage textures, workgroup reductions in place of wave intrinsics, packed
halves in place of `f16`), so the browser and native run the same volume.
