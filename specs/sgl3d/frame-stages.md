# SGL3D frame and stage order

Part of [SGL3D architecture](../sgl3d-architecture.md#frame).

One frame, as the game sees it: edit the `Scene` ;
`View::resize(output size, scale, settings)` for each view, which does nothing unless they
changed; `Renderer::render(scene, views)` into the game's encoder, each view with its
`FrameInput` , its `Settings` and its output; submit; `Renderer::finish_frame(scene)` .
`FrameInput` holds the
camera, the authored look and per-frame state (time, visibility, lights).
The rendering settings a game chooses are `settings::Settings`, one value the
game stores (S3D-6).
Authored look, such as exposure, bloom, colour grading or fog, is frame input,
not a setting.

Stages run in one order, written in one place in `renderer`:

**Offline capture.** A capture request resolves one output frame from samples at
explicit times and camera offsets. Sample accumulation is private to that request.
Abandoned samples do not advance submitted interactive state. Ordinary views
allocate no capture resources and draw no capture passes.

A game gives `CaptureSession` a dedicated scene. The session owns its renderer,
one offscreen view and the accumulation stage. For each sample the game evaluates
the scene at the requested instant. The session submits the normal stages through
item 9 (including heat) at full output size. In place of temporal reconstruction,
the accumulation stage updates the equal-weight scene-linear mean in alternating
RGBA32F targets. The last sample writes the finite mean directly to RGBA16F.
Item 10 meters that resolve once. Items 12–16 run once using the last sample's
depth, camera, look and selection. No velocity blur runs, and aperture sampling
replaces screen-space depth of field. The game adds its HUD after the submission.
Only the final sample commits persistent state (water, particles and dynamic
GI). The first sample updates GI for the whole request.

`CaptureSession::warmup` runs one single-sample still per supplied time, in
order, into one temporary attachment at the nonzero preview size in the
session format. Empty input does nothing. Success, callback failure and
cancellation all release the attachment and restore the prior size. Completed
steps and scene edits survive. Warmup adds no stage or idle resources.
Dropping the session releases the view, programs, targets and private scene.

**Views of one frame.** Every view of a frame draws the same scene and measures motion from
the same last finished frame, whatever their order. The scene's frame work runs once, in the
stage order of the frame's primary view, the first listed: the mip chains of the decoded
images added since the last frame ([Material mip chains](../sgl3d-architecture.md#designs-that-span-stages)),
prepare's scene part (the scene's uploads, its ray instances under the primary view's
visibility mask, the acceleration structures, prepared from its eye when any view
of the frame traces), the deform pass and the dynamic GI update, which takes the primary
view's lights, environment, time and frustum. The primary view's `Settings` decide what a
scene has one of: `hardware_ray_tracing` , `dynamic_gi` , `anisotropic_filtering` and the
diagnostics layers. Everything else is each view's own, from its own input and settings: its
antialiasing and sizes, shadows and their quality, reflections, ambient occlusion, fog,
exposure, culling and post. A view writes only buffers it owns, so the views of a frame
share one encoder and one submission, and a frame's commands are submitted whole and in
order or not at all. A view's history continues only from the scene's last finished frame,
so a view that a finished frame of its scene did not render restarts, as on a cut: the scene
keeps one frame of motion history, as Bevy's `PreviousGlobalTransform` and Godot's
per-instance previous transform do. A view keeps the fog pipelines and the depth-pyramid and
late-cull pipelines from the first frame that uses their respective stages; each stage
creates its own pipelines before encoding that frame.

**Render textures.** A view draws into a texture of the game's or into a render texture of
the scene (`ViewOutput`). It is the producer of the render texture it draws into and a
consumer of each one a surface in its frustum samples. The order of a frame's views is the
renderer's, whichever is primary: the primary view, still the first listed, runs prepare,
the sky's tables and the scene's GPU work first, so every view sees this frame's
deformations, acceleration structures and probes; then each view runs its remaining stages,
a secondary view all of its own, in the frame's render order, which takes at each step the
first listed view all of whose producers still to render consume it in turn, directly or
through other views: one that waits on no one, or one of a loop of views that feed each
other, once everything the loop samples from outside it has rendered. A consumer rendered
after its producer samples this frame's picture; any other samples the picture the producer
last drew in a submitted frame, black before its first. Views that do not feed each other so
have no latency however they are listed. In a loop, the view listed first samples the
others' last pictures and each later one this frame's of those before it; a view that
samples its own samples its last. Feedback so has one frame of latency without a second
texture or a copy: a producer writes its render texture only in its last passes, post's and
the outline's, and samples it only in earlier ones. A producer renders only for a consumer
that shows it: a frame renders its primary view, every view that draws into the game's
texture, and each producer whose render texture a surface samples within the frustum and
visibility mask of another view the frame renders. That is a test on the CPU
(`renderer::order`), of the bounds of the meshes of visible instances drawn with the
materials that name the texture, with those of their levels of detail, grown by their
shaders' displacement, against each view's frustum widened by a render pixel, more than its
jitter moves it, and against the frustum of each reflected view the view renders ("Planar
reflections"), so a screen seen only in a mirror has its picture and this frame's; occlusion
is not tested. A producer the frame leaves out is not in the frame, as one the game did not
list is not: it draws nothing, begins no history and its render texture keeps its picture,
and its history restarts when it next renders (F-12). A view's stages may so run in two
parts around other views', which a `GpuTiming` given to one view alone spans. Nothing
renders a producer the game did not list. One view produces a render texture in a frame, at
the texture's size and format, which `Renderer::render` asserts. A render texture holds the
picture of the last submitted frame that rendered its producer, finished or not: state
advanced in place, as the exposure's adapted value is. `Scene::set_render_texture` replaces
the texture, and the game sizes the producer view to it. A frame none of whose views draws
into a render texture orders its views as listed and does none of this. Engines leave this
order to the game or take it from a hierarchy: Godot draws child viewports before their
parents, siblings in their order (b130438 `servers/rendering/renderer_viewport.cpp` ,
`_sort_active_viewports` ), Bevy orders cameras by a game-set `Camera::order` , and three.js
and Filament render in the order the caller calls them; ordering by what each view samples
in the frame is SGL3D's own, since its views have no hierarchy. Rendering a producer only
while it is shown follows Godot's default `VIEWPORT_UPDATE_WHEN_VISIBLE` , which takes it
from the frame before's draws (`render_target_was_used`) where SGL3D tests this frame's
bounds ([D-70](../decisions.md)).

**Planar reflections.** A view shows a planar reflector in the frames where
`Settings::planar_reflections` is not `Off` , its eye is in front of the reflector's plane
and a surface whose material names the reflector lies in its visibility mask and in its
frustum, widened by a render pixel: a test on the CPU of the bounds render textures' screens
are tested by (`renderer::reflected`), each reflector once against all its surfaces, which a
frame skips whole where no material of the scene names a reflector or no view's level asks
for a picture. A view whose projection is not a perspective one shows none: the clip and the
lookup take view rays from an eye. Occlusion is not tested, and a view shows the first 255
reflectors that pass, in the scene's order, the places its coverage mask holds
(`shading::planar_coverage`): each one in its frustum costs a reflected view, and which
surfaces are reflectors, and in which views (the visibility mask), is the game's. For each
reflector it shows, the view owns a reflected view: an ordinary `View` at the mirrored eye,
which the frame renders, head and stages, between its consumer's head and its consumer's
remaining stages, so its picture is this frame's and each viewer of a mirror has its own.
A transmitting receiver uses that same camera about its undisplaced plane. Both the
opaque and blended lists omit the reflector's surfaces. Its displaced bounds include
the shader's model-space displacement transformed by the instance pose. For a moving
receiver alone, the oblique near plane retreats by that bound along the plane normal
or by the reflector’s explicit finite nonnegative `clip_margin` in metres,
at most to just in front of the reflected eye. A visible opaque mirror sharing the
picture keeps the original near plane so submerged geometry cannot hide what
it reflects. Only in-view surfaces contribute to these bounds. The receiver
lookup rejects samples below its own height against the reflected view's depth.
In a displaced reflected view (nonzero bound), contributing blended draws write
their nearest depth into the reflected view's depth after colour blending so
submerged blended light is rejected per pixel under wave crests while remaining
visible in shared opaque mirrors and above troughs, with zero extra work in
ordinary views. Fog and reflection still refer to the mean plane.

Its camera is the consumer's mirrored in the plane and flipped left to right, a rigid
transform, so winding, culling and every geometry pipeline are the consumer's; its
projection is the consumer's unjittered one with the flip on both sides, which mirrors its
horizontal offset, cropped to the bounds of the reflector's surfaces on screen and a guard
band about them, and it takes the plane as its near plane after Lengyel's oblique
projection, in its reversed-Z form: with C the plane in the reflected view's space and Q the
far corner (clip z 0) whose x and y take C's signs, the z row is
`row_w − C (row_w · Q) / (C · Q)` , so device depth is 1 on the plane, above 1 behind it,
which raster clips, and no lower than 0 anywhere in the frustum beyond it
(`view::reflected_camera`, the one owner of the camera, the crop and the clip). The clip
changes the z row alone: the view's `projection` , raster and the cull's planes, which so
drop what lies wholly behind the plane, take it, and what takes the frustum's shape or view
depth on the CPU (clusters, cascades, the fog's reach, levels of detail) takes the unclipped
projection the frame input holds. Under it a device depth gives a view depth only with its
pixel, so whatever reads the view's depth takes one of three routes: the full inverse of the
clipped view-projection (lighting, source completion, the backdrop, the picture's lookup,
the fog's column bounds); `shading/view_depth.wgsl` , the one owner of a device depth's view
depth under any projection (`projected_view_depth`), which adds the share the view ray's
direction gives (`view_oblique_depth`, 0 under any unclipped projection; a game shader's
`scene_depth` and `scene_volume_path` , an HDR effect's depth and distance, the glow's soft
fade); or, where bounds are taken over many pixels at once, the unclipped projection's
frustum over its whole depth (the probe tile cull, which
`reflection_camera::Camera::unclipped` tells). Its depth has the resolution of a standard,
not reversed, buffer whose near plane is the eye's distance from the plane, Lengyel's known
cost. The reflected view takes the consumer's frame input, with its camera, and the
consumer's settings with antialiasing, upscaling, sharpening, bloom, depth of field, motion
blur, ambient occlusion, contact and ray-traced shadows, screen-space and world-space
reflections, occlusion culling, heat distortion and planar reflections off, and the shadow
maps of `ShadowQuality::Low` and the froxel volume of `FogQuality::Low` below the `Full`
level, whose picture has at most half the viewer's texels a side while the volume's froxels
across do not shrink with it: it runs prepare, the cull's early phase, the sky's tables, its
own shadows, the opaque stage, fog, source completion and the transparent stage, lit as its
consumer is, and stops there, without heat distortion, exposure, antialiasing, the HDR
effect (its frame input names none), depth of field, motion blur or post. It does not draw
the camera's sets of the materials that name its reflector, which are the mirror itself and
still cast its shadows. Its fog begins at the reflector's plane. Its injection holds no
medium, the frame's or a fog volume's, at a froxel whose sample lies behind the plane, and
does no work for a froxel wholly behind it. Its integration takes the sky's aerial volume
from where each column's ray crosses the plane. So its picture holds what the medium and the
air do between the plane and what the picture shows, and the viewer, whose own fog and air
reach the reflector's surface, adds the stretch from its eye to the surface: each stretch of
the reflected path once. `shading/fog.wgsl` is the one owner of where a reflected view's
medium begins (`fog_in_medium`, `fog_medium_begins` ), from the plane the fog stage takes
from `FrameViews::reflected` . `Fog::start` , measured from the mirrored eye, is measured
along the whole path from the viewer's eye. The sky's own air in the picture (the sky-view
table) is not clipped, and the air of both the sky-view table and the aerial volume is taken
from the mirrored eye's height clamped to 1 m above the sky's ground (`camera_radius`): for
a reflector at ground height seen from h metres up, the reflected stretch's air is evaluated
from about h + 1 m higher than it lies (Mie haze, whose scale height is 1.2 km, is 15%
thinner there at h = 200 m). The slice filter spreads the medium across the plane's edge by
up to three froxels of a slice, which at a shallow plane smears where the medium begins by
metres, as it does at `Fog::start` . Behind the plane the injection does no work for a
froxel wholly behind it, but the slice filter and the integration still visit those froxels
(loads and stores of zero), the injection's workgroups compute the ambient before testing,
the sky's aerial volume marches from the mirrored eye, and the froxel slices between the
mirrored eye and the plane are spent on nothing (22 of 64 for a mirror 4 m away under 32 m
of fog): with fog in the `planar_reflections` example the frame took 0.07 to 0.10 ms less at
every level with two reflectors in view. Following the practice the 4.13 preview notes give
for Unreal's planar reflections, as a user quoted them ("the ray used for computing fog is
first clipped by the reflection plane", for its height fog; Epic forum thread "Requesting
improvements about planar reflections (4.12)", post 43; practice only); three.js r187
(`nodes/fog/Fog.js`, by the rendering camera's view depth) and Wicked Engine 2ff1d9e
(`objectHF.hlsli`, `ApplyFog(length(V))` ) fog the reflected path from the mirrored eye and
the mirror's surface again, which counts that stretch twice (#887). Its composite,
scene-referred linear radiance before exposure and tone mapping, is the picture, and its
depth goes with it; the consumer samples both in its reflection stage
([Reflections](../sgl3d-architecture.md#designs-that-span-stages)) and applies its own exposure and display
transform once. The picture's size is the consumer's render size times the level (`Quarter`,
`Half` , `Full` : a quarter, a half or one texel per render pixel, a side), over the
reflector's bounds and a guard band about them only: each side the needed texels and, on
both sides of them within the mirrored image, a sixteenth of the full side (at least a
texel), which holds what a surface whose normal leans from the plane's reads beside its own
texel and whose outer half the lookup fades across
([Reflections](../sgl3d-architecture.md#designs-that-span-stages), [D-121](../decisions.md) ), rounded up to an eighth
of the full side, grown at once and shrunk when a whole step is spare, so a moving camera
reallocates it rarely; a change of size restarts the reflected view's history as any resize
does. One level deep: a reflected view shows no reflector, so a reflector seen in another's
picture draws with its fallback, and two facing mirrors cost a viewer two reflected views.
Which reflectors a view shows and the reflected views it holds for them are the frame's
composition, the renderer's as its order of views is (`renderer::reflected` beside
`renderer::order` ); the camera, the crop and its steps are `view::reflected_camera` 's and
the picture's composite the reflection stage's. A reflected view lives while its consumer
shows its reflector and for `REFLECTED_VIEW_IDLE_FRAMES` (120) of the consumer's frames
after the last that did, a frame that leaves the consumer out (a view that draws a render
texture no view shows) among them, so a camera sweeping off a mirror and back makes no view,
pipeline, layout or shader module. While kept it renders nothing and holds its programs and
its fixed-size tables: the first frame it is not shown, its picture's targets shrink to one
texel and its shadow maps are released (the cascades to one texel, the local atlases
dropped), and no group its stages or group 0 keep binds what they replace (a `View::resize`
that changes the targets lets go of every stage's groups over them, so a view resized and
not rendered holds no old target either), and the consumer's planar method releases its
targets and keeps its pipelines; the frame the reflector returns makes those targets and
maps again, as a resize does. A kept view is released whole at once where the consumer's
level is `Off` , the scene no longer holds the reflector, or the consumer's render size or
level changed since it was shown, and after the idle frames; the consumer's planar method
goes with its last one. A returning view's history restarts (F-12). The consumer's temporal
masks follow what it shows (F-15), not what it keeps: under TAA, a frame that shows a
picture binds them and one that shows none, with nothing else marking them, does not. A
planning pass (`Renderer::compile`) runs the same path, so it makes and readies the
reflected views of the frame it plans. Its passes are timed in its consumer's `GpuTiming` ,
in the groups of the consumer's own. `View::planar_reflections` reports what a view's last
frame showed. Following three.js r187 (456a78f) `ReflectorNode` (a virtual camera and a
half-float target per viewing camera, the proper camera whose image is the mirror image
flipped, the mirrored view offset, Lengyel's clip, `resolutionScale` , no render behind the
plane, the reflector's material hidden in its own picture) and Wicked Engine 2ff1d9e's
planar reflection pass (`wiRenderPath3D.cpp`: its own light culling, no screen-space
effects, unjittered; it samples the main view's shadow maps, drawn once); the reversed-Z
clip, the crop, the bound of one level, the lookup and the reflected view's own shadows are
SGL3D's own ([D-77](../decisions.md)), as are the guard band, its fade and the coverage mask
([D-128](../decisions.md)).

Primary Prepare synthesises changed ocean bands under `ocean` before
selecting shader inputs. All views and casters share the primary quality,
footprint and instant. Probe bakes and live refreshes synthesise the
requested instant at the probe centre and face resolution before drawing
any faces. Compilation plans the same live capture path. A pause reuses the field. Off binds a flat result,
dispatches nothing and retires private storage on finish. No ocean content
requires no bindings, programs or passes.

In primary Prepare before shader input selection, advance each local water
field once for its queued steps, shared by all views. On installing or
changing a mask, derive exact nearest-solid distances on the GPU before
the field runs, even when paused. Time this under `water shore`. Drop
transform scratch after encoding. Unmasked fields own no shore storage. Keep height and
horizontal face velocities on the GPU. Advance only the region reachable
from impulses, growing by a full stencil radius per substep plus a one-cell
halo for normals. Use one fixed interval per field, at most 10 ms and at
most half a cell of travel at the wave speed. Accept up to eight intervals
per call, report the accepted duration and drop the excess. Carry fractional
time and up to 12 impulses until the next whole interval. Reject a queue
over 64 whole intervals. Planning selects the same trial surfaces and
temporal masks, then discards its snapshots without advancing the fields.
A pause dispatches no simulation. No fields require no programs,
targets or commands. Time active compute under `water field`.

In Opaque, after light culling and shadow masks, project the optional
water field into a receiver volume (`water caustics`) before fused or
separate lighting. Preserve draw order across receiver and ordinary materials.
Cull against the camera list, receiver meshes, basin bounds and stable
frustum widened for jitter, independently of any water draw. Reuse unchanged
lighting across camera movement and foam-only edits. Shadows apply at the receiver, outside that cache.
Keep warm storage across intermittent receiver visibility. A missing source,
light or receiving instance, an omitted view at finish, resize or disable
retires the view's projection. Removing a field evicts its input groups.

1. **Prepare**: upload scene changes (in the frame's primary view).
   Build each jittered camera's CPU draw lists. Cull sprite batches by
   their bounds and sort them by the view depth of the bounds' centre
   (`view::sprites`). Keep blended draws on opposite sides of a blended
   batch's depth separate. The local-light faces plan their own lists in
   the shadow stage. Use the visible blended receivers to select direct
   or hybrid reflections and resolve
   [displaced ray positions](rays-and-culling.md#displaced-ray-positions)
   for the union of tracing views before acceleration selection, portable
   bounds, dynamic GI, reflections and shadow rays. Advance each stepped particle
   pool once for the requested step, even outside all cameras (`particle simulation`).
   With no step or burst there is no simulation dispatch.
   List the lights and decals whose bounds reach the camera's
   frustum as its tiles' candidates, which the light culling stage culls
   in Opaque, and cluster those of probe captures, ray hits and voxel
   injection; deform, in the frame's primary view, in one compute pass before any pass draws scene
   geometry, the instances whose deformation changed since the last
   submitted frame; then, while hardware ray tracing is in effect, the
   primary view copies any admitted deformed BLAS snapshots into ray-instance
   storage, records required BLAS builds and builds the scene's TLAS
   unless its allocation and admitted inputs still match a finished build.
   All views share it. Retry abandoned builds on the next traced frame
   ([Hardware ray tracing](rays-and-culling.md#hardware-ray-tracing)).
   The cull stage's early phase follows for the camera and each directional
   shadow cascade marked for redraw: its candidates,
   then their sections, against its frustum and, the camera's while
   two-phase occlusion culling runs, the last submitted frame's depth pyramid,
   appended to the draws they pass
   ([GPU draw lists](../sgl3d-architecture.md#designs-that-span-stages)).
   Prepare supplies each camera's current and last submitted fade eyes in the current
   render frame. The cull stage builds scatter commands in the same early and late phases
   as ordinary opaque geometry. A reflected camera uses its own eye and clip volume.

2. **Sky**: while the view's frame names a procedural sky, the sky stage's
   tables, each computed only when what it depends on differs from what it
   holds: the transmittance and multiple-scattering tables from the sky's
   medium, and the view's sky-view table from the medium, the frame's
   directional lights and the camera's height. First after prepare, as Bevy
   computes its atmosphere's tables before its main pass: everything that
   lights or draws the environment reads them, and they need no depth,
   shadows or camera pass; and, while aerial perspective is in effect, the
   view's aerial volume; then one step of its environment atlas while that
   is stale.
   Sky prepares the optional layer bindings for sharp atlas capture and
   the opaque backdrop. The backdrop evaluates it at render resolution.
   Probe face draws sample the atlas once without applying the layer again.
   Project diffuse sky immediately on sky-view or layer change. Only
   specular filtering waits for the atlas cycle.
3. **Dynamic GI** runs once for the primary view after sky and before
   shadows. Rebuild dirty structural bricks and compact occupied faces. Reuse the
   committed atlas for unchanged inputs (G-4). Otherwise inject current lighting,
   publish and filter logical faces, then on Medium and High gather and
   publish one further bounce. All views read that result. No shadow map,
   camera depth or previous radiance is needed
   ([Dynamic diffuse GI](gi-fog-and-sky.md#dynamic-diffuse-gi)).
4. **Shadows**: the local-light atlas and the directional cascades marked for
   redraw, each while something in the frame reads it
   ([Ray-traced shadows](../sgl3d-architecture.md#designs-that-span-stages)).
   Enabled scatter casters use the owning camera's distance fade and their light's caster
   frustum. Directional cascades consume their GPU-built scatter commands. Local faces
   select bounded chunk ranges and draw their placements through the common caster
   programs. Probe-capture shadow populations omit scatter.

5. **Opaque**: the sky, the G-buffer and lit colour (direct, emitted and
   ambient light, the ambient light also recorded apart, unoccluded), then
   ambient occlusion over the G-buffer's depth and normals. Its opaque-stage
   owner temporally filters XeGTAO's spatially denoised visibility before
   lighting composition, using DiligentFX's SSAO temporal accumulation
   (f26cfe5). It reads rigid motion and camera history, retaining its own
   visibility, sample count, linear depth and the statistics that restart a
   still receiver's history when its occlusion changes (AO-11) at the render
   size. The visibility it keeps is its output: one R32Uint word a pixel
   (`shading/ambient_visibility.wgsl`) holding the visibility in 0 to 1 in
   16 bits and the world-space bent normal, the mean unoccluded direction of
   XeGTAO's slices, octahedral in the other 16, or none where it has none
   (sky, unsupported reconstruction or degenerate slice sum). When evaluating one pixel
   per horizontal pair, prefer a surface over sky and an isolated receiver over one
   with neighbours. Alternate equal candidates. Reconstruct skipped pixels only along
   connected edges, leaving unsupported pixels open. At Low, for render dimensions
   of at least 16 on both axes, AO evaluates one visible receiver per 2×2 block,
   including partial border blocks. Depth- and normal-aware bilateral reconstruction
   supplies render-size visibility and bent directions before temporal accumulation.
   Unsupported receivers remain open. Medium through Ultra retain horizontal-pair
   evaluation. Smaller targets evaluate every pixel. Completion
   reads it from the half of the history the frame wrote, for cone-based specular occlusion
   and scalar diffuse occlusion after the GI lookup, so no target repeats it
   ([D-110](../decisions.md), [D-178](../decisions.md), [D-186](../decisions.md)). Jitter is
   removed for motion reprojection and the previous jitter restored; depth
   rejection uses the receiver's previous-minus-current view-depth motion,
   including object and camera movement (NRD's 2.5D-motion convention). Camera history
   loss, skipped AO frames, render-size, quality or clamped radius changes restart
   accumulation. This remains within Opaque; no stage order or public
   setting changes. Ambient occlusion runs only under a centred reversed-Z
   perspective projection, finite or infinite: XeGTAO's depth unpack and
   view reconstruction and the temporal filter's linear depth assume it, and
   any other camera leaves it off. Where the device has the colour
   attachments for it and ray-traced shadows do not run, the stage takes
   its **fused form**: a depth prepass with no colour target (an opaque
   material's vertices placed by position alone, `depth_vs`, a masked
   material's cut-out texels discarded), then one fused pass that writes
   the G-buffer and lit colour at that depth, tested `Equal` and not
   written, so each pixel is shaded once whatever the draw order, as Godot
   b130438's colour pass follows its depth prepass
   (`scene_shader_forward_clustered.cpp` 451–457) and Wicked 4323a33's main
   pass its (`wiRenderer.cpp` 2055, 2495–2496) ([D-176](../decisions.md)).
   Both passes place a vertex by the same functions and an `@invariant`
   position, so their depths are equal. Otherwise it takes its
   **two-pass form**: a G-buffer pass, then a lighting pass at its depth,
   which keeps the G-buffer pass's motion; the two forms write the same
   targets. Either form's last pass draws the sky after the surfaces, in
   that pass, where they left the cleared far depth (`Equal` at reversed-Z
   0, not written), as Bevy 9d12036 draws its skybox last in its main
   opaque pass (`main_opaque_pass_3d_node.rs` 99–108), so no pass draws the
   sky alone and no target is stored and loaded between the two. The
   renderer encodes the stage's named parts: the depth part (the prepass,
   or the G-buffer pass), per phase of the camera's draw list; what reads
   its depth; the lighting part (the fused pass, or the lighting pass) once
   over every phase's sets, with the sky; then ambient occlusion. While
   occlusion culling runs, the renderer builds the camera's depth pyramid
   after the depth part for the next frame; when the early phase had a
   committed compatible pyramid to occlude against (`TwoPhase`), it interleaves
   the depth part with the cull stage in either form: the depth part over the
   early set; the cull stage's late phase (the depth pyramid from the early
   opaque depth, then the late cull); the depth part over the late set; and
   the final pyramid build. On restart frames (`BuildOnly`, where early
   occlusion cannot defer geometry), the late phase and late depth pass are
   skipped and the final pyramid is built once from the early opaque depth
   ([GPU draw lists](../sgl3d-architecture.md#designs-that-span-stages)).
   While **ray-traced shadows** run ([Ray-traced shadows](../sgl3d-architecture.md#designs-that-span-stages)),
   whose stage reads the G-buffer's normals and F0 and the motion, the
   stage takes its two-pass form whatever the device, and the renderer
   encodes the ray-traced shadow stage after the G-buffer parts, which
   leave the G-buffer complete (the cull stage's late phase, late G-buffer
   and pyramid included where occlusion culling runs): it traces the
   camera's shadow rays through the hardware ray source from the
   G-buffer's depth and normals, and nothing from the pyramid, denoises
   them and writes the shadow mask, which the lighting part takes for the
   lights it holds; Wicked Engine traces its RT shadows after its depth
   prepass and before the camera's main pass (2ff1d9e `wiRenderPath3D.cpp`
   1050–1065, 1171–1179, 1625–1643). While **contact shadows** run
   ([Contact shadows](../sgl3d-architecture.md#designs-that-span-stages)), whose stage reads the
   depth alone, the renderer encodes it where the ray-traced shadow stage
   would stand, after the depth parts and before the lighting part, in
   either form, and the lighting part takes its mask for the directional
   light with the frame's cascades; Godot b130438 runs its contact shadows
   after its depth prepass and before its opaque pass
   (`render_forward_clustered.cpp` 1715). After the depth parts, before
   either shadow stage and the lighting part, the renderer encodes the
   **light culling** stage, one compute pass over the complete depth that
   fills the camera's tiles from prepare's candidates (Wicked Engine
   4323a33 culls its lights after its depth prepass, `wiRenderPath3D.cpp`
   999–1061;
   [Lights](../sgl3d-architecture.md#designs-that-span-stages), [D-183](../decisions.md)). The
   two-pass form's G-buffer pass applies decals before the depth is
   complete, so while a decal reaches the camera's frustum
   (`Clusters::has_decals`) it first runs once before the G-buffer pass over
   a depth of the sky alone, which leaves every tile its frustum list.
   After ambient occlusion, Opaque draws the camera’s outlined material sets over the
   completed opaque depth. It draws their expanded back faces from the same selected
   geometry and deformation, writing depth, unlit scene colour, motion and the
   corresponding G-buffer values wherever they pass. This work follows the depth
   pyramid, lighting, shadow visibility and ambient occlusion, and precedes fog and the
   receiver copy. Planar reflected views draw it with their own camera and exclusions.
   Shadow and probe captures omit it. An outline contributes no geometry to a ray
   source. Without outlined sets no outline pass runs. Time these draws under `material
   outline`.

   Scatter uses the same depth-producing and lighting passes as opaque and masked
   geometry. The common placement function applies distance scale to the
   material-displaced model-space position about the model origin. Depth, coverage,
   shading and motion use that placement consistently. Distance fade changes neither the
   material's alpha nor its cutoff.

6. **Volumetric fog**: the camera's froxel volume, lit by the frame's lights
   through the shadows, and its integration with the sky's aerial volume
   into the frame's one fog volume. Next after Opaque, whose depth it
   reads, and before every draw or pass that samples the volume (source
   completion, which fogs the opaque surfaces and the sky, and the blended
   draws; no opaque pass samples it): each froxel column is lit, filtered
   and integrated only as far as a pixel of the opaque depth under it can
   read, and a column with sky in it whole ([Fog](../sgl3d-architecture.md#designs-that-span-stages),
   [D-179](../decisions.md)). Godot fills its whole volume before its opaque
   pass; bounding the columns by the scene's depth is Unreal's documented
   practice for its volumetric fog (`r.VolumetricFog.ConservativeDepth`).
   Textured volumes inject into the spare froxels after ordinary history
   and before the optional filter and integration (V-11).
7. **Masked sprites, receivers and volume layers**: while the camera draws a
   masked sprite batch, the transparent stage first draws those batches'
   depth over the opaque depth, tested nearer or equal and written, and
   their unjittered motion into the G-buffer's (encoding the reserved
   `MOTION_MASKED_SPRITE_PAYLOAD = 256` marker in `MOTION.a` when
   `FRAME_HDR_EFFECT_MASK` is set so HDR effects return zero normal and mask
   on masked sprites), so the receiver pass's
   copy, reflections, the temporal consumers and
   every later depth test see a masked sprite as the opaque surface it
   covers; its colour is drawn in item 9. A sprite's motion is the camera's
   reprojection of the point it covers, its corner placed with this frame's
   facing and sizing, as Godot measures a billboard's: exact for one sized
   in metres while the view only translates (M-21 of the history register
   states the rest). Reflections trace the opaque pixels behind a masked sprite
   at the sprite's depth, which its colour then covers whole. Then the transparent stage draws its
   reflective blended receivers' depth and traced lobe over a copy of the
   opaque depth, and their motion (with the receiver instance's `effect_mask`
   when `FRAME_HDR_EFFECT_MASK` is set) into the G-buffer's, so the surface that
   reflections, HDR effects and the temporal consumers see is the nearest reflective
   one, opaque or receiver ([Surface](shared-contracts.md)). It runs only
   while the view shows a transmitting reflector or the scene holds a receiver
   and a screen-space method, TAA, FSR, an HDR effect, depth of field or motion blur runs: with the method off and TAA on, receivers still draw
   depth and motion, so TAA reprojects a marked material by the receiver,
   not by what lies behind it. Then, while volume paths are in effect and
   the camera's blended list holds a material whose shader reads its volume
   path, the stage draws those materials' three volume layers: the nearest
   faces at each pixel where their view ray enters, where it leaves, and
   where it leaves next, each over a depth cleared to the far value, which both
   blended draws read ([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages)).
8. **Reflections**: ambient occlusion of the opaque surfaces' ambient light,
   with, in a view where `Effective::deferred_gi` holds, the dynamic GI
   voxel irradiance and directional sky visibility sampled together
   in a view-owned half-resolution pass before source completion. Choose a
   deferred pixel per 2×2 block. Reconstruct with four bilateral taps, evaluating
   unsupported pixels and views narrower or shorter than 16 pixels at full rate ([Dynamic GI](../sgl3d-architecture.md#designs-that-span-stages)), environment and
   probe specular, the coverage mask of the planar
   reflectors the view shows, the screen-space method over the surface,
   which skips opaque pictures and fully covered transmitting receivers,
   the reflectors' pictures over its
   result, world-space rays from the opaque surfaces (to moving instances, or to
   everything the setting reaches), and their one composition of
   the opaque lobes over the traced lobe's environment and probe specular,
   which completion evaluated. Completion fogs the opaque surfaces and the sky.
   With hardware rays, `All` and no blended receiver in the view, omit the
   screen-space method and its incident draw, keeping planar pictures and
   tracing the remaining opaque reflections directly (D-213).
   In views reaching the water medium, defer camera fog on the composite
   to the waterline resolve. SSR incident radiance keeps its own fog.
   Reflected cameras keep their own plane clipping.

9. **Transparent**: Resolve bounded water after reflections and masked sprite colour, before
   ordinary transmission. Time the fullscreen draw under `waterline`. The
   receiver pass already drew the top on both sides. Omit its finite-volume
   blend. Wet views write the water span in metres of view depth alongside
   colour. Only the wet transparent variants read it and the basin optical
   coefficients through group 0. Skip the resolve and drop private inputs
   when the view cannot reach the displaced basin.

   Reject a particle box outside the view before per-particle culling.
   Once per admitted view, compact live indices against its jittered clip planes
   (`particle culling`). Reuse that list for indirect particle quads beside glow
   in both beauty draws, in scene slot order without sorting within a pool.
   Expand the maximum side by √2 for potentially rotated image particles.
   Glow, particles and soft sprites share the metric opaque-depth fade.
   Clamp the scene minus fragment view depth divided by soft distance to
   [0,1], using one for sky or zero distance. Apply once to alpha before
   premultiplication and fog coverage or additive source-alpha blending.
   Displaced-reflector depth ignores the fade. Apply fog and masks as for sprites
   of the same blend. Displaced reflector depth discards zero coverage. Draw
   blended surfaces, transmissive ones among them,
   additive effects and mist, each fogged where it lies, then distortion. It
   combines the nearest transmitting receiver’s reflected light with transmission
   in the existing blended BRDF. It is drawn onto the composed frame and,
   while a screen-space method traces,
   into the reflection input before tracing, so reflections show it. Onto
   the composed frame, first, on a device of the Extended binding tier in a
   frame whose blended list holds a transmissive material, the stage copies
   the composed frame with its mips, the transmission copy, which
   transmissive surfaces sample ([Blended surfaces](../sgl3d-architecture.md#designs-that-span-stages));
   before that copy, the camera's masked sprite batches' colour, at the
   depth item 7 wrote, tested and not written; blended sprite batches are
   drawn in the pass of the blended surfaces, which is the pass of all the
   stage draws onto a target but for masked sprites' colour ahead of a
   copy (D-174), each batch among the blended surfaces by the
   view depth of its bounds' centre (Bevy's key) and its sprites back to
   front, exact for its parallel quads: along its planes' normal, and for
   an axis-locked batch under a perspective projection by its planes'
   distance from the eye, which a ray meets in that order; each view
   orders a batch for itself and uploads the order only when the batch,
   the normal or, where it decides the order, the eye changed.

   Each view interleaves blended glow batches with blended sprite batches and
   surfaces by the view-space Z of each batch's bounds centre, back to front. Both
   kinds of batch split surface instancing at their depths. Equal depths draw
   sprites, glow batches in submission order, then surfaces. Triangles retain
   submission order within a glow batch. Additive glow follows that population in
   submission order, before particles and mist. Both beauty draws use this order.

   Glow tests opaque depth without writing primary depth or motion. Soft
   intersections scale final opacity by the metric depth separation over the
   submitted soft distance, clamped to 0 through 1. Zero distance or clear depth
   leaves opacity unchanged. Blended glow uses premultiplied alpha over and fogs
   its covered share. Additive glow takes transmittance alone. Displaced reflected
   pictures draw glow depth only at positive profile and shader coverage. Glow
   never receives reflections or participates in probe captures, shadows or ray
   geometry.

   A receiver that is the surface at its pixel composes the method's result
   into its traced lobe. While the temporal antialiasing in effect reads
   them (FSR, and TAA: item 11), the draws onto the composed frame write the
   reactive and transparency and composition masks, which start clear
   there. Each draw's reactivity is capped at AMD's recommended 0.9 and
   draws combine as AMD's sample's union, m (1 - mask) + mask, taken for
   reactivity in units of that cap (`shading/temporal_masks.wgsl`,
   `view::targets::mask_targets`), so a pixel's reactivity never exceeds
   it; transparency and composition combine as AMD's union. Blended
   surfaces, receivers among them, mark reactivity by the share of the
   pixel's light they give themselves (AMD asks alpha-blended objects for
   their alpha whether or not they write motion vectors) and transparency
   and composition by their coverage, as blended sprites mark both by
   their alpha; a masked sprite batch whose look or sprites changed since
   the last submitted frame marks transparency and composition 1 where it
   draws, and one whose sprites changed also over the quads of the last
   submitted frame's sprites that meet the view, cut-out texels included,
   whether or not it draws now, as surfaces whose shading changes are
   marked below; an unchanged one marks nothing; a masked batch a frame
   drew that is removed, or whose look changes, marks the quads it drew
   under its old look in the next frame (the scene keeping their buffers
   until a frame begun after the edit is finished), and nothing view-wide; blended
   glow marks both masks by its final opacity as blended sprites do. Additive glow
   marks reactivity by AMD's particle rule, max(r, g, b) times alpha, of its
   radiance at the frame's
   exposure multiplier, the light it adds to the frame FSR and the tone map
   see (the fixed exposure's, or the one automatic exposure adapted to in
   the last rendered frame, since this frame's is metered from the frame
   glow draws onto); mist marks its alpha as transparency and composition.
   A frame binds those masks only where its antialiasing reads them and a
   writer marks them in it: a TAA or FSR frame whose view's blended list
   holds a surface, whose camera list
   holds a set of a material whose shading changes in this frame, that
   shows a planar reflector's picture, admits a particle box, draws glow, mist or heat, or lists a
   blended sprite batch, a changed masked one, a sprite footprint or an
   instance footprint, settled after prepare from the view's lists
   (`stages::transparent::writers`, the register's F-15). An FSR frame
   that binds none reads AMD's own 1×1 zero default for both. The shared
   targets make them in the first frame that binds them and keep them,
   unbound, while TAA or FSR runs at that size (2 bytes a render pixel), so
   content that marks them now and then makes no targets each time. A TAA
   view's first
   frame, planned (`Renderer::compile`) or not, makes TAA's resolve with
   them and without and, under TAA and FSR, the footprints' programs, so no
   later frame creates one as the masks come and go. First, where the
   view's camera list holds a set of an opaque or masked material whose
   shading changes in this frame (`Scene::shading_changes`: its normal
   layers move, or it has a game's shader or names a render texture, and
   what it reads changed), those sets are drawn again
   at the opaque depth, tested equal, marking the transparency and
   composition mask 1, as AMD's FSR sample marks its animated textures after
   its lighting and before its translucency (SDK 1.1.4
   `AnimatedTexture.hlsl`, `fsrapiconfig.json`). A material's shading
   changes in a frame when its normal layers move, its shader reads the
   frame's time (`Shader::reads_time`), its shader's parameter block or
   the shader data of an instance of a model drawn with it differs from the
   last submitted frame's, or its `material_surface` reads `sun_dir` or
   `sun_color` (`Shader::reads_sun`) and the view's resolved primary sun
   differs in any bit from the view's last submitted frame's; never for
   having a shader alone. A masked
   material changed by such an edit is drawn over its whole footprint at or
   in front of the opaque depth, its cut-out texels included, since the
   edit may have cut out texels that showed in the last submitted frame.
   The same pass, where the view's antialiasing reads the masks and its
   frame continues its history (a reset frame has none for them to
   protect), draws the scene's instance footprints the view lists, which
   give the frame the masks ([Scene content](scene-content.md), "Edits and
   frames"; `view::footprints`, `stages::transparent::footprints`,
   [D-157](../decisions.md)), one pulled draw per mesh, marking transparency and
   composition 1 where each changed live instance stands, from its existing
   object record in `scene_group`, with no depth test, since the camera's cull
   may draw a coarser level whose surface lies on either side of the base
   level's. Drawn at the base level, both faces, cut-out texels included,
   culled to the view's clip volume and to the groups its mask enables,
   without the material's vertex function; a blended or transmissive mesh
   draws none (its draws marked it every frame), nor a mesh whose material is
   marked every frame. This covers identical-depth in-place shading edits
   (material-override hit flashes, equal-luminance hue swaps, patterned tint
   edits) and live arrivals without maintaining a second stood-state geometry
   pipeline; AMD gives this mask to content motion vectors do not describe
   (`super-resolution-upscaler.md` 131, 192–194).
   Hidden or removed instances and emptied models mark both masks over
   their previous mesh bounds (D-217). Edits to base RGB, emission or
   unlit mode use those bounds for the affected meshes (D-218). A live
   specular probe marks its influence bounds when it publishes a cube.
   The same pass draws a triangle
   per visible rectangle with a viewport at its nearest depth. The view
   uses its stable projection so no jitter phase can miss a thin strip.
   Distortion, last, changes what its pixels show while their motion stays
   the surface's behind, so under the draws' condition it marks its weight,
   where it lies in front of the opaque depth, in the transparency and
   composition mask, accumulated as theirs are, and leaves reactivity: AMD
   gives that mask to shading that motion vectors do not follow
   (`super-resolution-upscaler.md` 131).
   Scatter materials participate in the camera list's changing-material composition draws.
   Added, removed or changed scatter populations contribute bounded projected chunk
   footprints under the existing footprint lifetime and overflow rules.

10. **Exposure**: the frame's one exposure, fixed or metered from the complete
   HDR frame at the render size, before both of its readers.
11. **Antialiasing**: TAA or FSR, from render size to scene size, reprojected
   by the surface's depth and motion. FSR reads the exposure.
   Native TAA (`Antialiasing::Taa`, `sgl-post-fx`) resolves at render size
   in one pass on native and WebGPU ([D-223](../decisions.md)). One colour
   attachment alternates between two `Rgba16Float` textures holding linear
   HDR and signed confidence. Until its pipeline is ready, the stage returns
   the composite. A 16-site Sobol net jitters the projection. The resolve
   loads one history texel at integral displacement. Otherwise it
   filters four HDR texels with normalized Karis weights. At every
   displacement it sequentially clamps relative history component-wise in
   linear HDR YCoCg (`1.5σ`) and then to the observed linear RGB bounds.
   The current linear bounds constrain
   history and output (A-22). Depth validation compares the selected
   surface with individual previous depths. The masks from item 9 sign
   confidence. Rejection of marked transport ramps from 0.01 to 0.10
   px/frame and local departures clear immediately. Backdrop edits
   refresh pure sky. Cuts, resizes and frame gaps restart history.
   `rigid_object_motion` (`F-9`, `F-10`, `M-9`) caps confidence at 10
   without resetting it. [The temporal register](../sgl3d-history/taa.md)
   specifies sample placement, feedback, sources and limits.
12. **HDR effect**: while `FrameInput::hdr_effect` names an effect the
   scene holds (`Scene::add_hdr_effect`), the game's function over the
   antialiased frame at the scene size, after TAA or FSR (SMAA, in post,
   follows it) and before depth of field, motion blur, bloom and tone
   mapping, in one fragment pass into one Rgba16Float target the stage
   owns at the scene size, which the stages after read in place of the
   antialiased frame ([HDR effect contract](shared-contracts.md)). It comes
   first in the chain because what it models, a medium or a tint between
   the camera and the surface, changes the light the lens then focuses,
   the shutter smears and the lens scatters, and because its depth is the
   surface's at the pixel, which a pixel no longer has once depth of field
   or motion blur mixed its neighbours into it. three.js r187 composes a
   game's nodes over its scene pass's colour and depth before the output
   transform (`src/renderers/common/RenderPipeline.js` 190–207, `PassNode`
   `getTextureNode` and `getViewZNode`), and Bevy 9d12036 lets a game's
   post-process join `Core3dSystems::PostProcess`, where bloom, depth of
   field and the tone map run, and order itself there
   (`examples/shader_advanced/custom_post_processing.rs` leaves it
   unordered), each leaving the place to the game; Godot b130438 calls its
   last compositor effect before FSR2 and TAA
   (`render_forward_clustered.cpp` 2543), where the frame is jittered and
   at the render size. Its depth, opaque normals, opaque depth, receiver
   normals and motion (carrying the surface mask payload when
   `FRAME_HDR_EFFECT_MASK` is set) are this frame's at the render size,
   jittered under TAA and FSR where the colour is resolved, so at a
   silhouette the texel under a pixel can change from frame to frame; and
   automatic exposure metered the frame before it (Frame item 10's
   exposure), so it does not answer what the effect changes. It keeps no history: a resize remakes its target,
   and a camera cut, a skipped frame and a second view need nothing of it;
   each view runs its own input's effect, a view that draws a render
   texture included. A view that never applies one holds nothing of it;
   a frame without one runs no pass and holds no target or bind group,
   and the view keeps its two uniform buffers and the pipelines of the
   effects the scene still holds. Its pipeline is a `Compiled` slot keyed
   by the effect ([Program compilation](shared-contracts.md)), which
   `Renderer::compile` queues as a job for a frame whose input names it.
13. **Depth of field**: while `Settings::depth_of_field` is not Off and the
   frame's lens (`FrameInput::depth_of_field`) is valid under
   `perspective`'s projection, the effect's frame (else the antialiased
   one) focused through a thin
   lens, at the scene size, after TAA or FSR (SMAA, in post, follows it)
   and before motion blur, bloom and tone mapping, as Wicked Engine
   (4323a33 `wiRenderPath3D.cpp`) runs it after TAA and before motion blur,
   and Filament (3c5ff3a `Renderer.cpp`) after TAA and before bloom;
   Filament's source notes that before TAA would be better, but without a
   temporal pass of depth of field's own (Abadie 2018) its highlights
   flicker there. Each pixel's circle of
   confusion is the thin lens's (Bevy 706fdd9 `dof`): from the surface's
   view depth at the render size (the Surface contract), the focus
   distance, the f-number, and the focal length that the sensor height and
   the projection's vertical field of view give; its radius is capped at
   one 32-pixel tile, which the tile neighbourhood reaches. Wicked Engine's
   gather (after Jimenez 2014) runs over it: tile and tile-neighbourhood
   passes at the scene size, then, at half the scene size, a prepass, the
   near and far gather over the level's rings and a median postfilter, then
   the composite at the scene size; each workgroup takes its tile's
   early-exit, cheap or full form. A circle of confusion under one scene
   pixel of radius is in focus, as Filament's `MAX_IN_FOCUS_COC` is
   (D-112): a tile whose neighbourhood blurs by less exits early and is the
   frame's own, texel for texel, and a pixel's own blur blends into the
   half-size image from that radius to twice it, so a pixel in focus that
   no nearer blur covers is the frame's. It keeps no history: a resize remakes
   its targets, and a camera cut, a skipped frame and a second view need
   nothing of it; a view that draws a render texture focuses its picture
   by its own lens and settings, as any view does. Off, it runs no pass and holds no target; a view keeps
   its pipelines from the first frame that runs it.
14. **Motion blur**: the focused frame blurred along the surface's
   motion, at the scene size, before bloom, SMAA and tone mapping, as Bevy
   and Wicked Engine run it after TAA. Its tile and neighbourhood maximum
   passes are the shared `motion_tiles` module (`shading`, run by
   `view::motion_tiles`).
15. **Post**: bloom uses Bevy's energy-conserving chain with its natural
   low-frequency boost and the narrower one-third frequency cutoff from
   its screen-blur preset. Keep the original eight-level weight coordinate
   and omit the last three levels whose contributions are zero. A bright
   strip retains a local halo without lifting black half a frame away.
   The chain feeds the selected tone mapping, which mixes the
   chain into the scene as it reads it ([D-175](../decisions.md)), with
   exposure and colour grading, dithered to the output. Between bloom and the tone map, while
   `FrameInput::local_exposure` asks for it, post computes the frame's local
   exposure from the image the tone map is about to read, bloom mixed in
   (D-131), at the frame's exposure: a base layer of its log2 luminance in stops about middle grey
   (0.18), 40% from a bilateral grid (64 cells along the frame's longer side
   and square cells along the shorter, 13 slices over ±8 stops, filled from
   every texel and blurred by five taps an axis, nothing past the end
   slices) and 60% from a wide Gaussian of the cells' mean (radius 13
   cells, upsampled four times by a cubic B-spline in four linear
   samples). The tone map multiplies each pixel, after the exposure
   and before grading, by 2^((c − 1) × B), B the base at the pixel and c the
   authored highlight contrast where B is above middle grey and the shadow
   contrast below: the base's contrast is scaled and the detail, the
   pixel's luminance over its base, is kept whole. It keeps no history, and
   at contrasts of 1 it runs no pass, holds no target and takes no sample.
   Each view keeps local exposure's compute pipelines from its first active
   frame. Post also builds each tone-map, copy, resample, EASU and
   sharpening pipeline on its first draw, including capture variants.
   These pipelines survive settings changes and resize for the view's lifetime.
   The post stage owns output encoding:
   floating-point composition textures stay linear on every platform; actual
   surfaces use their configured transfer and capability-dependent Auto
   resolution (browser Auto is sRGB; native Auto RGBA16F is linear when
   supported, else sRGB). Renderer constructors identify texture versus
   surface once and pass that typed boundary to Post. Wide-gamut and PQ/HLG
   spaces and linear transfer with an sRGB attachment are refused. An
   8-bit output in a non-sRGB format, a surface's or a texture's, is
   written sRGB-encoded and dithered in that exact encoding
   (`OUTPUT_ENCODES_SRGB`); an sRGB one is written the dithered linear
   colour its attachment encodes. The first is SDR's presentation path,
   native as in the browser ([D-143](../decisions.md)).
   Where SMAA runs, tone mapping writes the
   scene size, SMAA antialiases that display colour, and its blend writes
   the output, dithered, where the scene is at the output's size and no
   pass follows it, else it is resampled to
   the output and dithered ([D-175](../decisions.md)), as Godot and Bevy run SMAA after tone mapping
   and before upscaling, so its thresholds see what is displayed. Its colour
   detector follows `SMAAColorEdgeDetectionPS`, including centre-to-left-left
   and centre-to-top-top local contrasts; the luma detector's neighbour-to-
   next-neighbour pairs are a different algorithm (see the
   [SMAA provenance](../../crates/sgl-3d/src/stages/post/smaa/README.md)).
   Its scene-size targets are `SMAA.hlsl`'s: RG8 edges, RGBA8 weights and an
   8-bit stencil that edge detection marks and the weight pass runs under,
   held only while SMAA runs ([D-105](../decisions.md)).
   With `Settings::upscaling` set to `Upscaling::On` and a scene smaller
   than the output, the same post stage runs AMD FSR1 EASU on the
   tone-mapped scene, after SMAA when selected: in the final pass where
   nothing sharpens it, else into an output-size target RCAS reads.
   The stage owns its working transfer conversion; shared composition
   textures remain linear. `Off` is the default and keeps linear
   presentation; equal-size presentation bypasses spatial upscaling. The
   game chooses scene resolution and whether to upscale, not filter
   internals. Native FSR's render-to-scene stage remains independent.
   Sharpening is post's alone, and a frame is sharpened once. Where
   `Settings::sharpening` is in effect, the final pass, which also writes
   the output transfer and the dither, runs AMD's RCAS (`FsrRcasF`) over the
   display-referred image at the output size, in gamma 2 as FSR1 requires of
   its input, at `Settings::sharpness` on AMD's scale (2 − 2 × sharpness
   stops of attenuation), with `FSR_RCAS_DENOISE` as AMD's FSR2 and FSR3
   define it ([D-127](../decisions.md)). It reads EASU's output, SMAA's at the
   output size or sampled at the output's pixels from a smaller scene, or
   else the scene tone mapped into an output-size target; the targets
   EASU and tone mapping write for it hold gamma 2 at 10 bits. It runs
   whichever antialiasing completed the frame, and whether EASU, a linear
   resample or nothing brought the scene to the output size. Nothing earlier sharpens: FSR3 is
   dispatched without its RCAS. It follows motion blur, bloom, tone
   mapping, SMAA and EASU and precedes only the output transfer and the
   dither, as AMD places FSR1 after tone mapping and before noise, Bevy its
   sharpening after tone mapping, FXAA and SMAA, and Wicked Engine its
   sharpen filter after tone mapping. It keeps no history. Without it the
   final pass presents as before, and runs EASU itself under spatial
   upscaling.
   Post holds full-size intermediate targets only for their active consumer,
   and releases disabled-path resources rather than retaining them in caches.

16. **Outline**: while `FrameInput::outline` names a selection the scene
   holds (`Scene::add_selection`) with instances and a width above 0, an
   outline of the selected instances' combined silhouette over the view's
   finished output, after post and before the game's HUD. Only the
   selected instances are drawn, through the CPU draw-list builder
   (`Population::Selection`) and the indexed casters' pipelines
   (`GeometryPass::LocalShadow`), depth-only, unjittered, at the output size
   into a mask the stage owns: each at this frame's deformation, a masked
   material's cut-out texels discarded (transmissive or not), a blended
   one's triangles whole, culled and LOD-selected as the camera's blended
   surfaces are. A covered pixel is visible where its depth is at or nearer
   than the farthest of the four opaque-depth texels at the render size
   whose jittered samples surround its centre (less a relative 10⁻⁴), else
   hidden: opaque and alpha-cut surfaces hide the selection, blended ones
   and the sky do not, and the boundary between the two may move by a
   render pixel with the jitter where an occluder's edge crosses the
   selection. Each pixel outside the mask within
   `width + 1` output pixels of a covered pixel's centre is covered by
   `saturate(width + 1 − d)` of the colour of its nearest covered pixel's
   visibility (d the distance between their centres, a pixel in sight
   winning a tie), found by a row pass and a column pass within
   `ceil(width)`, scissored to the projected bounds of the selected
   instances in the clip volume, grown by that reach; the colours are display-referred sRGB with straight alpha,
   blended over the output in its transfer. It follows three.js r187's
   `OutlineNode` (a mask of the selected objects with a depth comparison,
   composited with visible and hidden colours) with the departures of
   [D-79](../decisions.md): the frame's own depth, an exact distance for a
   width in output pixels, and its place after the tone map, where the
   colour is the game's and the width is unchanged by render or scene
   scale. It keeps no history: a resize remakes its targets, and a camera
   cut, a skipped frame and a second view need nothing of it; a view that
   draws a render texture outlines its picture by its own input. A frame
   that names no outline, or draws none of its instances, or whose output
   the device cannot blend into (`Rgba32Float` without
   `FLOAT32_BLENDABLE`), runs no pass and holds no target, buffer or bind
   group of it; its two programs are one `Compiled` slot for the
   view's output format and transfer.

The resolved HDR frame passes through items 12, 13 and 14 and post's bloom
in that order, each at the scene size on the one before's output, after
antialiasing has resolved it and before the tone map: the game's change to
the light reaching the camera, the lens's focus, then the shutter, then
light scattered in the lens. An effect on the
resolved HDR frame takes its place in that chain by editing this list.

Baked and live specular probe captures omit scatter populations and their casters.
Ordinary camera views rendered into textures and planar-reflection views retain scatter.

A new feature takes a place in this list by editing it here. A probe capture
is a `Renderer` operation that runs prepare, shadows and opaque over its own
views. A capture is refused with `ProbeError::InvalidDimensions` before
allocation when its padded RGBA16F readback exceeds `max_buffer_size`; this
is separate from installed probes' texture and payload validation. Each face
renders at 2048 texels a side, or the probe's face size if
larger, in its own submission, and the probe prefilter averages it to the
face size with a uniform box before the solid-angle mips and the GGX levels,
so the probe's mip 0 holds each texel's area-averaged radiance (#263). This
follows Unreal's supersampled reflection captures
(`r.ReflectionCaptureSupersampleFactor`, practice) and Filament cmgen's
area-averaged base level and box mips; Godot renders its probes at their
size with MSAA off. Decision: a fixed angular resolution, not Unreal's fixed
factor, since a thin emitter's stored energy errs by the angular sample
spacing whatever the face size; not MSAA (Wicked's optional 8x, HDRP's frame
settings), which needs a multisampled copy of every pipeline, shades once
per texel and, at WebGPU's 4 samples, still stores a thin strip at a
quarter of a texel. An emitter's width is still quantised to whole samples,
1/2048 of a face's width: unbiased over its positions, and a strip w samples
wide is stored, when caught, at no more than ceil(w)/w of its energy. The
uniform box weighs a texel's samples equally where their solid angles differ
by under 1 %. The capture is asynchronous: it suspends only at its readback,
after every face is submitted, which natively it completes by waiting on the
device and in a browser by awaiting WebGPU's map; its blocking form is a
native wrapper.

**Live probe refresh.** `Renderer::refresh_specular_probe` is the capture
operation kept on the GPU: the same views, shadows, opaque faces and
prefilter, between frames, whose result is copied into the scene's probe
cube array instead of read back. It is explicit: nothing refreshes a probe
the game did not ask for, and a scene with no live probe creates and does
nothing for it. It differs from a bake in what it draws, how it is lit and
how it is paced. It draws moving `capture_visible` instances too, at their
current poses and their deformation as of the last rendered frame; each
face draws its own list, culled to its view as the camera's blended
surfaces are, and leaves out the materials of the probe's `hidden_groups`,
which still cast into its cascades; each face renders at the probe's face
size. Its directional cascades are its own, about its centre, with moving
casters. For local lights the renderer keeps one depth atlas for live
refreshes, allocated on first placement at the selected shadow quality.
Each call drawing faces ranks lights by coverage about the probe, as a
bake does, even before the first camera frame. A changed face draws its
static and moving casters together at the capture time. The refresh reuses
unchanged faces only after submission and invalidates them on any intervening
static edit, including edits retired by a camera frame. It neither reads
nor replaces the camera's local shadow cache. A light that cannot fit
keeps only its unshadowed share (S-33). A
procedural sky is the view's, as its last frame computed it for its camera:
a refresh computes none. Its surfaces take the installed probes' specular,
the probe's own last cube among them, so a refresh holds one more bounce of
the last (the register's X-6). And the game paces it (`ProbeRefreshPace`): a
call renders the faces its pace allows into staging targets the renderer
holds, and the call that completes the filter copies every level and face
into the probe's cube in one run of copies with no draw between them, then
writes the probe's record through the queue ahead of every later
submission, so a frame samples the cube before the refresh or after it and
never between. A refresh latches the probe's centre at its first face, and
its record corrects parallax about that centre; one whose scene moved its
render origin since starts again. One refresh is in flight in a renderer at
a time, and a call for another probe waits (`ProbeRefresh::Waiting`). Until
a live probe's first publication its influence is empty in the collection,
and receivers take the other probes and the sky. The renderer holds the
staging (the face target, the cube the faces resolve into and the
prefiltered cube) and the capture's views (its frame, face and cascade
uniforms, light list, draw instances and lists, and its local shadow atlas and
records) from its first refresh until a frame of a scene without live
probes or a change of scene. Release the faces' bind groups with those resources.
When a frame no longer uses the refresh atlas's shadow quality, release it
and its bindings in every borrowing view, including views omitted from the
frame, without waiting for another refresh. The filter's programs are one `Compiled` slot it holds for every
capture, a bake's too, and keeps. Each call writes those buffers and makes one anew only to grow
it, so a refresh of a warmed probe creates no buffer, texture, layout or
pipeline: each face's lit and unlit group 0 alone, which bind what may
change between calls (the view's shadow maps, the environment, the scene's
probes and lights, the directional voxel texture). A bake fills views of its own
through the same routine, and so does `Renderer::compile`'s planning
capture (Shape), which queues the filter's programs and the geometry
pipeline variants a refresh's faces and cascades draw with as compile
jobs, so a first refresh after them creates none. A refresh takes nothing
from, and commits nothing to, any view's history. It follows Godot b130438's reflection probes
(`RendererSceneCull::render_probes` and `_render_reflection_probe_step`: an
update mode a probe, faces and then the filter spread over frames, one
`UPDATE_ONCE` probe at a time, a cull mask a probe, each face culled to its
view, a shadow atlas of the probes' own) and three.js r187's
`CubeCamera.update` (explicit, six 90° faces, the mips after the last,
`layers` to hide the reflecting object), in practice and no code; Unity's
time slicing and Unreal's scene captures by their documentation. Publishing
whole, where Godot filters a probe in place in its atlas, the face size,
and the shadows are [D-73](../decisions.md).

A stage creates its programs where it first encodes the work that needs
them, through its `Compiled` slot (the Program compilation contract, AR-13):
in a frame in place, unless a compile job made them first. No constructor
creates one: `Renderer::new`, `Scene::new`, `View::new` and `View::resize`
make no shader module and no pipeline, FSR's context apart (Shape). Dynamic
GI asks for its update pipelines when the primary view first enables voxel lighting;
deformation, GPU draw-list culling and local shadow atlas clears and copies
when they first encode the respective work; effects that depend on scene
content at their first applicable frame. TAA asks for its resolves with
the temporal masks and without in its first frame, since any frame may bind
them or not; a view running TAA or FSR asks for the footprints' programs in
its first frame. A stage retains its pipelines
across periods of inactivity and render-target resizes, subject to its
specialization keys.

A stage is one module with one struct. It owns its private pipelines, bind
groups, targets and history, and offers the renderer the same few operations:
create, resize, prepare, encode and reset history, encode in named parts
where the stage order interleaves two stages (the cull stage's early, late
and pyramid; the opaque stage's G-buffer, per phase, lighting and ambient
occlusion, around the ray-traced shadow stage). It states what it reads,
what it writes, which settings it honours and its timing group. Stages meet
only through the shared contracts below and the values the renderer passes
between them; no stage imports another. What two stages share (a port's
context, the geometry pipeline cache, shared targets, group 0) is owned by the
renderer and lent to them.

### Optional ray producers

After Prepare finalizes residency, record one material displacement per
active instance before acceleration builds and one procedural bake per dirty
resident source before ray emission mip refresh. Both precede GI and all views.
Planning queues their programs and cannot commit either result.
