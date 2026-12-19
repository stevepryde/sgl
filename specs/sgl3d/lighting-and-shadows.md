# SGL3D lighting, decals, and shadows

Part of [SGL3D architecture](../sgl3d-architecture.md#designs-that-span-stages).

## Lights

The `Scene` holds point, spot and rectangle lights as
[scene content](scene-content.md); directional lights and the hemisphere fill
are typed frame input. Scene lights reach static and moving receivers alike. Each scene
light carries a specular scale so a fixture already visible as an emitter
is not highlighted twice. The camera's lights and decals are culled on
the GPU into its screen's tiles of 32 pixels by the light culling stage,
after Wicked Engine 4323a33's tiled culling (`lightCullingCS.hlsl`, its
tile size and thread layout) with Harada's 2.5D depth mask: prepare
lists as candidates those whose bounds reach the camera's frustum, and
sizes the tiles' room from the tiles each one's bounds cover on screen;
once the opaque depth is complete, each tile lists the candidates that
reach its frustum, and of those the ones that reach the box about its
opaque pixels and one of the 32 depth slices between its nearest and
farthest of them that holds one. A spot is bounded by the smaller of
its range's sphere and Wicked's sphere about its cone, and the masked
list also takes Wronski's cone test; a rectangle is left out where the
box lies behind its face. A tile whose lists do not fit takes every
candidate for both ([D-183](../decisions.md)). Captures and ray hits use a
culled list: a capture every light that is on, ray hits the lights that
reach the camera's view, as Wicked Engine's do, and the dynamic GI probe
rays' hits a world-space grid over the box about the volumes' extents
(`Clusters::grid`, at most 2,048 cubic cells): each cell lists the lights
whose range reaches it and the decals whose box overlaps it, and a point
outside the cells takes one more cluster of all that reach the box
([D-177](../decisions.md)).
## Decals

The `Scene` holds decals and the images they project as
[scene content](scene-content.md): each decal's record at its identity's
index in the scene's decal buffer, and its images packed into one atlas of
linear texels with mips, as Godot packs its decal atlas; the atlas holds
the spot lights' cookies too, as Godot's holds its projectors, and its
packing rewrites the cookied lights' records with the decals'. Each
image's border in the atlas holds its nearest edge texel, and its mips
never mix two images' texels; decals and cookies read it through one
function (`decal_atlas_texel`), which clamps the atlas UV half a level-0
texel inside the image. Decals are
clustered with the lights, each by its own box (Ericson's box against a
plane, and the separating axis test against a box): the camera's tiles,
every decal in a probe capture's list, the decals that reach the camera's
view in the ray hits' list and those that overlap a cell of the dynamic GI
grid. Godot's clustered decals change a lit surface's base colour,
normal, roughness and metallic in the shading library, before it is lit, so
every geometry pass (the G-buffer, lighting and fused passes, probe
captures and blended surfaces) and ray hits see them the same way, and
reflections read them from the G-buffer. Raster samples the atlas along
the position's screen derivatives; a ray hit samples its first level, as
its material textures. The anisotropic tangent is derived from the
decal-adjusted base normal in both inline and separate material passes.
Unlit materials take no decals.
## Shadows

Local lights share one 2D depth atlas per view. Rank eligible casting
lights that reach the camera by descending screen coverage, breaking
ties by light index. The traced mask selects from this ranking before
atlas admission. When a map reader exists, place the same candidates
in ranking order, as in Godot's quadrant atlas. Admission considers
the full pass before eviction, including lights lower in the ranking. Under pressure, reclaim
absent lights' slots without waiting for their grace period. Use a free
larger slot before repacking genuinely fragmented runs (S-33). When even
a packed atlas cannot hold a light, count it in `LocalShadowStats::unshadowed`
and withhold the part of its contribution that requires a visibility
test on map receivers. This can dim an open receiver, but a missing
map cannot make light cross an opaque wall. Opaque receivers with
a traced slot still use it. A casting light outside the
camera frustum also lacks a map for secondary receivers. Withhold the
same share from reflected ray hits without counting the light as overflow.
Live probe captures place their own maps by coverage about the probe,
independently of the camera, with the same overflow rule. A point light and a spot wider
than a cube face have six cube
faces, of which a spot draws those its cone reaches; a narrower spot one.
A rectangle has a point shadow from its centre, as Godot shadows area
lights, drawn in the cube faces that see the half-space in front of it. Each face caches its static instances in a
static layer, in a second atlas of the same layout. A frame copies a face's
layer and draws its moving instances over it only when they entered, left,
moved or deformed; it redraws the layer when a static edit's bounds reach
it (its light's range, then its face's frustum), or the visibility mask
or a material's caster values make it stale, or what the shaders of the
static casters that reach it read changed, where a casting material's
shader may change what it casts (`Material::shader_casts`): its parameters' revision, the frame's time where the shader reads it
(`time` or `phase`, found in its module at `Scene::add_shader`, as Godot
b130438's `is_animated()` reads its code), the view's resolved primary sun
bits (`Frame::primary_sun`) where an alpha-masked shader's `material_surface`
reads `sun_dir` or `sun_color` (`Shader::reads_sun`), or a masked shader's mapped
normal scrolls. Custom masked coverage depends on the complete material
record and the diagnostic normal/bump map switches too; changes invalidate
the cached faces. A moving instance's shader
data, and the same reads, redraw its faces alike. It
draws
every caster of a light that moved. What a frame draws becomes reusable at
`finish_frame`. The camera's surfaces sample the frame's atlas; probe
captures and ray hits, which show static content, sample the static
layers. A view's local shadow stage creates its two atlases when a frame
or probe capture first places a shadow, before that frame draws a face or
writes a record that places one, as Godot b130438 creates its shadow
atlas's texture at its first shadow pass (`_update_shadow_atlas`). Until
then group 0 binds, for both, one depth texel of the atlases' format and
dimension, which no record places a shadow in. It keeps them while the
atlas size holds, through frames without a shadowed light, so a light
that leaves and returns finds its static layers. A change of atlas size
releases both, and the next frame that places a shadow creates them at
the new size. The directional
light that casts a shadow has cascades that `view/cascades.rs` splits and
fits from the camera: Godot's default splits, fixed shares of the range
from the camera's near plane to the shadow's distance, and Bevy's
constant-diameter, texel-snapped fit with its near plane Godot's 20 m
pancake toward the light beyond the slice; both are SGL3D's, not the
game's. Camera cascades from index two (excluding planar reflections) using fixed filtering
reserve their sampling and rounding margin in the integer cascade diameter and snap
their centres to a coarser whole-texel grid where the slice and its sampling margin
fit, falling back to nearest-texel snapping otherwise. Their depth interval rounds
outward, retaining at least the directional pancake. The selected projection is shared
by caster culling, rasterization and every receiver. Inner cascades, soft
filtering, planar reflections and probe captures retain their existing fit. Every cascade map size is a power of two, so the texel size, a
whole-metre diameter over it, is exact. Each cascade is a view with its own draw list in one layer of a depth array,
drawing both sides of every caster (`Cull::None` on `DirectionalShadow`,
`PairedShadow`, and `CaptureShadow`, matching DDGI and ray-traced directional
shadows, while `LocalShadow` retains camera culling). A cascade's
casters are culled without its near plane and drawn with unclipped depth
(emulated where the device lacks `DEPTH_CLIP_CONTROL`), so a caster
between the light and the cascade still casts: one within the pancake at
its own depth, one beyond it at the near plane's. The camera's surfaces
take the cascade at their view depth and blend into the next across the
overlap; a probe capture fits its own cascades about its centre, and its
surfaces and ray hits take the first cascade that holds them. Shadow views render through the common draw-list path. `Directional` caches
each cascade's committed depth layer (`stages/shadows/directional/cache.rs`,
`S-37`) and skips list preparation, GPU culling and shadow rasterization when
every depth input matches the last finished frame: scene identity, render-origin
generation, map size, exact IEEE-754 projection bits, visibility mask, material
caster revision, diagnostic map switches, no intersecting pending static edit
against the cascade's five conservative frustum planes (`view::culling`),
matching static custom-shader state (including `Frame::primary_sun` bits for
alpha-masked casters whose `material_surface` reads `sun_dir` or `sun_color`,
with conservative redraw for render-texture-masked custom shaders) and no
intersecting moving or deforming caster. A real redraw clears its layer's committed key immediately (single-buffered
overwrite safety) and commits only at `finish_frame`; real probe captures and
texture replacements invalidate immediately, while planning passes leave
committed state untouched. A move of the render origin
([Scene content](scene-content.md)) leaves every local-light static layer valid:
a layer is depth from its light, and a face's view is rebuilt from the translated
light; directional cascades redraw after an origin move because translated `f32`
poses can round differently even when the origin returns, while still snapping
their texel grid about the frame the scene was created in: the scene's summed
moves are taken into light space in double precision and reduced modulo the texel
size, as Filament computes its snapping reference from its world origin in double,
so a move shifts no shadow texel and the sum's magnitude costs none.

Scatter shadow casting is opt-in and applies to raster maps. Material visibility,
directional casting permission, masked coverage and caster sides retain their ordinary
meanings. The owning camera's distance scale applies identically to its caster geometry. A
view-dependent scatter caster is drawn into the local frame face over the independently
reusable static layer. Its presence, departure and changing depth inputs invalidate the
affected frame face. A directional layer is reusable only while every intersecting scatter
caster's depth inputs remain unchanged. Ray-traced shadows do not trace scatter or cause
an otherwise unused raster map to be drawn.

## Ray-traced shadows

While hardware ray tracing is in effect
([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)) and
`Settings::ray_traced_shadows` resolves on, the camera's opaque surfaces
take their shadows from rays through the scene instead of from the maps:
a port of Wicked Engine's RT shadows (2ff1d9e: `rtshadowCS.hlsl`, which
is `screenspaceshadowCS.hlsl` under `RTSHADOW` and `RTAPI`, 9–14, 45–46,
76–84, 97–210, 215–257, 298–301 and 309–319;
`rtshadow_denoise_tileclassificationCS.hlsl` and
`rtshadow_denoise_filterCS.hlsl`, which include AMD's FidelityFX shadow
denoiser (FidelityFX-Denoiser d7dfecb, `ffx-shadows-dnsr/`
`ffx_denoiser_shadows_tileclassification.h`, `_filter.h` and `_util.h`,
MIT, the licence `sgl-post-fx` already carries for its reflection
denoiser, registered for `sgl-3d` too);
`rtshadow_upsampleCS.hlsl`; `Postprocess_RTShadow` in `wiRenderer.cpp`
15498–15880 with its resources at 15440–15497; and `lightingHF.hlsli`
58–85, where the mask multiplies the light under `SHADOW_MASK_ENABLED`
and never for `TRANSPARENT`). The stage, `stages::shadows::traced`, sits
inside the opaque stage's two-pass form ([Frame](frame-stages.md)): the renderer
encodes the opaque stage's G-buffer parts, per phase, with the cull
stage's late phase and pyramid where occlusion culling runs, then the
traced shadow stage's encode, then the opaque stage's lighting part (the
lighting pass at the G-buffer's depth, then the sky) and its ambient
occlusion; the fused form never carries this mask, since its G-buffer
is written with its lighting, so the setting's cost is the two-pass
form's material evaluation in both passes, where the fused form's depth
prepass places positions alone, beside the trace, measured against the
fused form on the consumer's route (RD-6). It
reads the G-buffer's depth and normals and the surface motion, keeps its
own previous depth at its half resolution for the denoiser's
reprojection (as the world-space reflection
denoiser keeps its own; the two are histories of one depth at two
resolutions, which the renderer may unify later), and writes the
**shadow mask**, a full-resolution
`Rgba8Unorm` storage array of four layers, one 8-bit visibility per
slot, `RT_SHADOW_LIGHTS` (16, Wicked's `MAX_RTSHADOWS`) slots in all (a
core storage format, where Wicked's `R8_UNORM` array is not one in
wgpu 30), and the **slot table**, a uniform naming each slot's light
and whether its history restarts. The stage lends both
to the lighting pass at its group
3 ([Bind groups](shared-contracts.md)); the lighting pass's camera surfaces
take a light's slot visibility in place of its map through the one
shadow-opacity blend ([Lights and shadows](shared-contracts.md)), and the
maps stay for everything else: the fog, blended surfaces, probe captures,
ray hits, the lights the mask does not hold, and the fallback. A frame
draws each map only while something reads it
(`renderer::effective::shadow_maps`, D-132). World-space ray hits,
blended surfaces in the camera's list and materials that pass diffuse
light through require maps. Fog requires the local atlas and, if it takes
the directional light, its cascades. Each eligible light without a slot
also needs its map. When all eligible lights have slots
and no other reader needs the atlas, skip placement and drawing, retain
cached faces (S-36) and record requested maps as unavailable. In this
case `LocalShadowStats::shadowed` counts the traced lights and there is
no overflow. When maps are needed the two counts report atlas admission
and overflow, independently of traced coverage. A planning pass prepares
both kinds of maps. Probe captures place their own maps.

Slot 0 belongs to the directional light with cascades. Slots 1 to 15 go
to eligible local lights with shadow opacity above 0.001. Keep each
light's slot while eligible, even across changes of rank or map availability.
Fill vacant slots lowest first from the highest-ranked lights without
slots. A new occupant restarts only its own history (S-6).
Wicked's slot is the light's index among the first sixteen
of its sorted entity array (76–84); SGL3D's lights have no such order.
The trace runs at half resolution (Wicked's `DOWNSAMPLE` 2) in 8×4
workgroups; each workgroup first gathers a 3D world-space AABB of its
receivers via workgroup atomics and tests up to 16 active slots in
parallel against light range and rectangle half-space
(`traced_group_reached`, #1079), then casts,
per pixel and per surviving slot whose light reaches the surface (a point or spot
within its range, a spot within its cone, every light on the lit side;
97–210), one visibility ray from the surface position with Wicked's
`TMin` of 0.01 to the light (a directional light to infinity, 117), with
no receiver exclusion, since the two-pass form writes the source identity
in the lighting pass, after the trace, and Wicked uses none (its `TMin`
alone keeps a ray from its receiver), under a third side policy,
`SCENE_SIDES_SHADOW` for local lights: a single-sided material occludes only when met
from behind, a double-sided one from either side, which is the local atlas's rule
in a ray's terms (a local shadow map draws a single-sided
caster's front faces from the light, so a ray from the receiver meets
that caster's back) and
Wicked's `RAY_FLAG_CULL_FRONT_FACING_TRIANGLES` (227), applied by the
shared predicate as every side policy is. The directional light's rays
take `SCENE_SIDES_DIRECTIONAL_BOTH`, matching the two-sided cascades and DDGI's
directional visibility rays: both sides of every triangle occlude, while passing every
triangle of a material that casts no directional shadow
(`asset::Material::casts_directional_shadow` off), since the cascades'
lists draw none of its meshes and the rays replace the cascades on the
camera's opaque surfaces; a local light's rays stop at it, as the local
atlas draws it. The scene keeps that choice in the material's ray record
as a binding flag, `MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW`, set when
the material is added, beside the flags no edit of its values rewrites
(#951; Wicked's caster flag is an object's, for every light, in its TLAS
instance mask, 4323a33c `wiScene.cpp` 4766–4773). A ray whose origin lies a
rounding behind its lit face meets that face from behind, which the
policy accepts, so the origin is lifted off the surface by an offset
that grows with the position's magnitude (Falcor's `computeRayOrigin`,
`traced_ray_origin`) on the geometry's side of the ray, along whichever
of the pixel's recorded normals faces the ray (the base, then the coat
or a coatless surface's geometry normal, else the base flipped, which on
a surface with a clearcoat normal map may still lie inside it, where both
lobes' light is near none) (#771), and the `TMin` keeps it
from the rest of its receiver, as in Wicked. A pixel the G-buffer drew nothing lit at (an unlit material)
casts no ray and is the sky to the passes that follow, which keeps its
zero visibility out of its lit neighbours' upsample. The end of the ray
is drawn on the light (Wicked
104–106, 124–127, 153–159, 186–188): a point on the disc of the light's
radius (`LightShape::Point` and `Spot` gain `radius`, metres; Wicked's
`LightComponent::radius`, 0.025) about a point or spot light, the disc
through its centre that faces the receiver, where Wicked's point lies on
the half of the light's sphere facing away and its ray runs up to the
radius behind the centre, through whatever stands there (D-114), a point on
a rectangle's face as the dynamic GI visibility ray draws it (which from
now on draws its end on a point's or spot's radius too, S3D-5), and
within `DirectionalLight::angular_diameter` (radians; the sun's 0.53°,
SGL3D's own where Wicked spreads a directional light by the same
`radius` in direction units) about a directional light's direction, one
draw per pixel per frame from the hash world-space reflections took in
place of Wicked's blue noise, a departure recorded there whose look the
owner judges here too (RD-5); a radius of 0 is a hard shadow. Both fields
are content a light carries, which rays read and which also size its
specular highlights ([Surface shading](shared-contracts.md)). A ray toward a point or
spot light or a rectangle ends its `TMin` short of the point it draws
(`light_visibility_ray`, which the dynamic GI visibility ray shares with
its own 0.001), where Wicked's ends at it (146, 178, 205): a point on a
rectangle's face lies on that light's fixture where a game draws one,
as a ceiling bar's underside carries its light, and a ray closed at the
point meets the fixture at its very end, rounding deciding: on an Apple
M5 a fixture shadowed about a quarter of the floor under its own light,
and left the probes 15–25 % of that light on the portable path and
79–82 % in hardware (#228). Wicked
keeps a light's fixture off its rays by an object flag
(`IsCastingShadow`, the TLAS instance's shadow mask, `wiScene.cpp`);
SGL3D's rays toward a local light have no caster flag, so the ray ends
short, as Bevy Solari's
visibility rays keep their start's clearance at their end (9d12036
`crates/bevy_solari/src/scene/sampling.wesl` 226–241, `dist -
RAY_T_MIN`) and pbrt-v4's shadow rays end a relative `ShadowEpsilon`
short (b4ce968 `src/pbrt/cpu/integrators.h` 52–54); a point within
twice the `TMin` leaves no interval, and the light is unoccluded, where
Bevy's is occluded. An occluder within the `TMin` of the light is so
passed, as one within it of the receiver is. The visibilities pack
into Wicked's 8-bit mask, four slots a word (298–301), with the
8×4-group hit bitmask the tile classification reads (309–319), which
the trace gathers for every slot, a layer a word. Every word of four
slots that holds a light is denoised by AMD's shadow denoiser as Wicked
runs it for its first four lights, a chain of passes a word: tile
classification against the word's previous moments and reprojected
history, then filter passes at step sizes 1, 2 and 4, the last
recovering contrast (`rtshadow_denoise_filterCS.hlsl` 79–82), three at
`Settings::ray_traced_shadow_quality` High and two (steps 1 and 2) at
Low. A chain runs four lanes, a slot each, or one where only the word's
first slot holds a light (slot 0 under the directional light alone);
a word that holds no light runs none. That is a word's shape
(`traced::denoise::Shape`). One port serves every shape: its
lanes, four or one, are the program's (a prelude module that names the
port's lane types), and its steps and last pass are pipeline constants.
During tile classification, 8×8 groups whose lanes are all cleared write
their uniform cleared values directly to the word's history and denoised
output and are omitted from the word's filter list; non-cleared groups
append their coordinates to a stage-level `filter_tiles` buffer and
raise `filter_groups` indirect dispatch arguments so all filter passes
run via `dispatch_workgroups_indirect` solely over penumbra groups
(#1079). The word is a uniform of
the chain's bind groups, not a constant, so one set of programs serves
every word. Every shape of a word shares the word's targets, a lane its
own channel or layer, so a word's first slot's history continues from
a frame of one shape to the next of another, and a slot that joins the
four-lane shape is a newcomer whose restart bit is set; a change of
quality keeps the history, both qualities running the same chain to
different lengths. A word's targets (its metadata, its history and
moments pairs, the moments a layer a moment and a slot a channel, and
the uniform naming it; 80 bytes a tracing texel) are made in a frame it
holds a light and let go once it has held none, the stage running or
not, for 120 frames (`denoise::IDLE_FRAMES`, D-77's keep window), with
the chains' groups that bind them, so a light that leaves the ranking
for a moment reallocates nothing and a view that has stopped using a
word holds none of its memory ([D-146](../decisions.md)); the tile masks, the
half-resolution depth and normals and the denoised visibility, a word
of four slots a texel per word, which each chain's last pass writes and
the upsample reads, are the stage's. They and the shadow mask (about
59 MB at 1920×1080) are made in the first frame the stage runs and let
go, with every group of its own that binds them, once it has not run
for those 120 frames, as the setting turned off or slots that hold no
light leave it; the opaque stage's groups that bind the mask (its
lighting pass's group 3) let it go in any frame that does not take it, so nothing keeps the dropped
targets alive (AR-14, #1019). The next frame that runs the stage makes
them again, a restart. Decision (#204, RD-2/RD-6), measured natively on Metal on an Apple M5 at
1920×1080 on the props, streaming walk and streaming fly routes, median:
slot 0 alone in three passes, where only the directional light held a
slot of the first word, gave four lanes' output within 1/255 at about
0.03% of the pixels, from the order of the filter weight's products, for
1.17 against 1.94 ms; four lanes in two passes, and 4-byte normals with
a pass's apron sized to its step, were measured and not taken (#219).
Wicked's temporal blend (`rtshadow_denoise_temporalCS.hlsl` 101–124: a
3×3 variance clamp, a response from 0.88 to 1 by the change), which
Wicked gives its lights after the first four and SGL3D gave slots 4 to
15 (and 1 to 3 at Low), is not taken ([D-101](../decisions.md)): a soft
local light's penumbra in a slot it filled was grainy and wrong where
the denoised slots' was smooth and right, mean error against the
analytic share 0.109 against 0.064 and grain 0.079 against 0.002 in
`a_soft_light_s_shadow_does_not_depend_on_its_slot`; denoised, the two
slots agree exactly. The denoiser's passes are created without WGSL's
zero-initialisation of workgroup memory, which each of their programs
writes before it reads: on Metal it cost every 8×8 group of a pass
about as much as its filtering, so that a filter pass took 0.45 ms with
nothing to filter. Each word the denoiser filters then costs about
0.5 ms at High and 0.4 ms at Low on the streaming routes, against 1.7
and 1.4 ms with it, so a scene that fills all four words takes the stage
about 3.6 ms at High, where it took 8.5 ms, and 4.2 ms with the blend
([D-146](../decisions.md)). The denoiser
takes a pixel's history only where the stored depth there is its own
surface's: the linear depth its surface is expected to have had from
the last frame's camera, its depth now plus the G-buffer's depth motion
(NRD's `viewZprev = viewZ +
motion.z`, as ambient occlusion and the reflections take it; the
camera's reprojection of its point under an orthographic projection,
whose depth motion is 0; none where the depth motion is invalid), within
AMD's tolerance (`IsDisoccluded`: 1% of it, rising to 10% as the
surface turns edge on, and held there where its shading normal faces
away from the view, which upstream leaves unbounded, D-118). A linear
depth is a depth whatever its sign, as behind an orthographic camera's
plane, where its near plane may lie: no surface is the sky's depth
alone, whether a surface has an expected depth is said apart from it,
the tolerance is a share of its magnitude, and the view its normal is
weighed against runs along the pixel's view ray, the camera's axis under
an orthographic projection, where upstream's lines hold in front of a
perspective camera only (D-134). Under an orthographic projection the
tolerance is that share of the view's extent, the smaller of its width
and height, in the depth's place: the depth there is the distance from
the camera's plane, which the picture does not depend on, and NRD takes
the same extent for such a view's frustum size (D-136). Upstream's denoiser reprojects the point through
the camera alone, which rejects the moments of a surface the camera
follows. The upsample weights the four half-resolution texels by
linear depth against the full-resolution pixel's (`_upsampleCS.hlsl`
35–55) into the mask's layers. The upsample weighs only the texels that
hold a receiver (a depth short of the sky's), and a pixel with none
about it takes 1, the trace's rule for a pixel it casts no ray from, so
a sky or unlit texel's zeros never shadow a thin lit feature beside
them (#771). Each half-resolution texel stands for one pixel of
its 2×2 block, chosen once in the trace and recorded in the fourth
component of its half-resolution normals, which the trace and the
denoiser read through one function (`traced_texel_pixel`):
the even pixel 2q, but where 2q holds no receiver, the block's pixel
that does, and where another pixel of the block holds a receiver nearer
than every even pixel adjacent to it by more than the upsample's
same-surface distance (0.4995 m), a feature in front that no even pixel
samples, that pixel, the nearest of several (#794). Wicked's trace
samples one depth between a block's four pixels and its normals at 2q,
and its upsample weighs the block's farthest depth; AMD's hybrid shadows
sample traces every pixel; neither samples a feature one pixel wide at
an odd column or row. Taking a block's nearest receiver instead gave
every occluder edge's blocks to the occluder. The texel keeps that
pixel's depth and normals in every frame, and casts its rays from each
of the block's pixels of the same surface in turn, one a frame over
four (`traced_block_turn`, S-37, D-145), so its history holds the
block's mean, where one point a block stair-steps a hard edge in
2-pixel blocks and breaks a shadow thinner than a block into dashes
(#939); a restart casts from the pixel it stands for. The upsample keeps its four taps wherever one of
them is the pixel's surface, and only for a pixel none of whose weighed
taps is (the even pixel behind a feature its block's texel took, a
slit) searches the 3×3 texels about its block, a fixed nine, weighing
those that are its surface by the same closeness and by a tent of their
pixels' distance from it. A slit one pixel wide showing a far surface is
not taken: it is the same surface as the pixels about it, so the
denoiser's depth test cannot tell that surface reprojected onto
its texel from a texel standing a pixel off. It takes its surface's
shadow from the nearest texels that hold it, which is right where that
shadow is coherent over the search's reach and not where it varies at
pixel scale; between features wider than about two pixels, beyond that
reach, it keeps their visibility. The denoiser's depth test
separates a taken feature from the surface behind only beyond its
tolerance (1% of the depth, rising to 10% edge on), so a feature nearer
the surface than that shares the test's blind zone, as one at an even
pixel that close does. Changed at the port boundary: the trace reads normals and depth
from the G-buffer at the full-resolution pixel each half-resolution one
stands for, where Wicked's denoiser reads its depth at pixel 2q
(`texture_depth[did * 2]`) and its trace samples depth between four
pixels, and writes that pixel's linear depth and shading normal, the
half-resolution copies the denoiser reads as Wicked's reads its own
(its tile classification still reprojects from the G-buffer's depth);
the filter takes that linear depth as it is, where AMD's linearises a
projected depth through the inverse projection at every tap; AMD's
kernel weights are constants, which its compiler folds; the denoised
result is four words a tracing pixel, which the last filter pass of each
word's chain writes, a word whole and a slot a byte; the upsample
places each texel at its block's centre (2q + 0.5), where the turn's
mean stands, taking Wicked's fractions with taps that agree with them,
where Wicked's taps (p / 2 and the next) do not; the upsample reads each texel once and works on
a word's four slots together, skipping the words and layers whose slots
hold no light, where Wicked's upsample writes the lights of the pixel's
tile; a light's size is scaled by `FrameInput::shadow_softness`, as
the maps' penumbrae are; a light reaches a pixel as the lit library's `light_reach` decides,
a directional light where the base or the coat normal faces any of its
disc (`light_faces`, as a point or spot light's sphere), a coatless
surface's coat normal being its geometry normal where its lighting takes
the base normal alone, so the trace casts a ray wherever lighting
shades the light; where the geometry normal faces a directional light
but both mapped normals of a coated surface face away, the mask holds 0 rather than the
traced visibility, a known difference: the lighting there is zero either
way, and only the denoiser's spread onto neighbouring pixels can differ;
the denoiser's wave reduction takes its own workgroup fallback
(`ffx_denoiser_shadows_tileclassification.h` 28–45), the lanes'
votes bits of one atomic word, subgroups being a measured
specialisation later (AR-3), and its quad reads exchange
through workgroup memory; the trace gathers each 8×4 tile's bits by
workgroup atomics into a storage texture of four layers, a layer a word,
where Wicked ORs them into a buffer, so the trace binds no storage
buffer beyond lit group 0's and group 1's eight; one invocation of each
pass of a word's chain covers the word's slots, a slot a lane, sharing the depth, normals, velocity,
disocclusion and the filters' depth and normal weights, which Wicked's
dispatch for each light computes again, a lane whose tile upstream
would skip taking the skip's values; the first filter pass's
result, which the next frame's tile classification reads, is a pair
alternating with the moments where Wicked keeps one texture, so a frame
rendered again reads its last finished frame's (S-25); the denoiser's
scratch packs its two
halves in a word (`pack2x16float`), a slot a lane, through one pair of
functions both passes share, and its history is
filtered bilinearly by the pass, its motion is the surface's in UV and
its previous depth the stage's own, linear; and the directional light's
rays
ignore the cascades' distance, which bounds the maps alone, so a
ray-traced shadow reaches as far as the scene. The lights in a pixel's
mask, the slots, the filter taps and the upsample's four texels are the
stage's loops, each a constant (AR-12). The history is the stage's
([History](shared-contracts.md)), restarting after a frame in which the
stage did not run. The browser has no ray queries and never runs it; a
device without them, or the setting off, keeps the maps and reports it
(`Renderer::ray_traced_shadows_in_effect`, which reports the setting in
effect: on, with hardware ray tracing in effect). The maps are the
stage's path without hardware ray tracing ([D-30](../decisions.md)): its
rays through the portable walk were measured and not taken (#226), at
1.16 against 0.49 ms with the sun alone over 1000 props and 6.93
against 1.47 ms with fifteen local lights, and 8.5 ms median, 92 ms at
the 95th percentile, on the consumer's route. The effective
configuration's `Effective::ray_traced_shadows` is resolved in two
steps. Before prepare it means the frame traces for the shadows (the
setting on and hardware ray tracing in effect), so prepare builds the
acceleration structures. After prepare the renderer narrows it
(`renderer::effective::shadow_stages`) to whether the stage runs: the
frame's rays trace in hardware and a slot holds a light. Only then does
the opaque stage drop its fused form; a frame whose slots hold no light
keeps the fused pass and the maps. `Settings::ray_traced_shadows`
is a `bool`, off by default and in every preset: a game opts in, as it
opts in to the hardware ray tracing the setting needs, whose ray queries
wgpu marks experimental ([D-28](../decisions.md)).
## Contact shadows

While `Settings::contact_shadows` is not `Off`, a
directional light holds the frame's cascades, the camera's projection is
a perspective one and the ray-traced shadow stage does not run (its rays
already resolve contact), the camera's opaque surfaces take that light's
shadow as the lesser of its cascades' visibility and a screen-space one:
Bend Studio's screen-space shadows (Apache-2.0) as Godot b130438 adapts
them to directional lights (`screen_space_contact_shadows.glsl`;
`ss_effects.cpp` 1794–1876). The stage, `stages::shadows::contact`, is
one compute pass over the opaque depth at the render size, in waves of 64
pixels along the light's direction on screen, each pixel reading the
depth twice a read step and testing against its wave's shared reads, so
a pixel tests 63, 127 or 191 pixels toward the light (`Short`, `Medium`,
`Long`) for two, three or four read steps. It writes the **contact
mask**, the light's visibility in the red channel of a render-size
`Rgba8Unorm` storage texture, lent to the opaque stage's lighting part
(the fused pass, or the two-pass form's lighting pass) at its group 3;
that pass's program composes the contact provider
(`shading/contact_shadow.wgsl`), every other lit program the one that
returns 1, and a lighting program takes one of three: the maps alone, the
ray-traced shadow mask or the contact mask. Blended surfaces, the fog,
probe captures and ray hits keep the maps alone. A read the edge
threshold takes as an edge casts nothing: Bend's `IgnoreEdgePixels`,
which Godot leaves out and SGL3D takes from `bend_sss_gpu.h`, always on,
so a plane seen near edge-on and the frame's outermost pixels, which
read as edges, do not shadow the plane (D-69). The light's rays converge
on its screen position only within 2^20 pixels of the screen's centre,
beyond which they are parallel on screen, and the pixel under the light
is lit, so every pixel the depth holds is written (D-121). The surface
thickness, the edge threshold, that edge rule and the hard and fading
sample counts are Godot's, Bend's and SGL3D's, never the game's, and the
dither turns each frame only while temporal antialiasing resolves it.
The stage keeps no history and holds its mask only while it runs. Only the directional
light takes it: one light is one pass, where each local light would be a
pass and a mask of its own, as Godot leaves positional lights out.
