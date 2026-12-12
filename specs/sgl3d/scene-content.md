# SGL3D scene content

Part of [SGL3D architecture](../sgl3d-architecture.md#scene-content).

A `Scene` starts empty. The game adds, edits and removes its content between
frames; its ray-data capability is fixed at creation, but no content capacity
is declared. Existing constructors retain ray data. Explicit
`SceneOptions { ray_data: RayData::Disabled }` omits only ray-exclusive image
payloads, model/instance BVHs and hardware acceleration for that scene's
lifetime. Shared raster geometry, deformation, shadow-map geometry and
material records retain their normal ownership. Prepared models carry the
same capability; a mismatch is rejected before retained mutation. The frame
boundary combines settings, device capabilities and this scene policy when
reporting effective GI, world-space reflections and traced shadows. It does
not silently rewrite saved settings or disable screen-space volume paths.
Buffers grow as content is added, and removed content's records and
buffer ranges are reused, so bounded content keeps bounded resources. Content
that would exceed a device limit is refused with the typed error.

## Retained content kinds

### Shader

A game's WGSL module (`ShaderSource`): `struct ShaderParams` , `material_vertex` and
`material_surface` over the contract's structs, validated when it is added ([Shader
contract](shared-contracts.md)), which materials name (`SurfaceMaterial::shader`, with the
farthest its vertex function moves a vertex), set through `Scene::set_material` once a
material is added: an authored material (`asset::Material`) has none, so games that build
one are unchanged. It cannot be removed while a material names it.

- **`set_…` replaces:** Nothing: a shader is replaced by removing it and adding another.

### HDR effect

A game's WGSL module (`ShaderSource`): `struct EffectParams` and `hdr_effect` over the
[HDR effect contract](shared-contracts.md) , validated when it is added
(`Scene::add_hdr_effect`), which a view's frame applies to its resolved HDR frame with its
parameters for that frame (`FrameInput::hdr_effect`, made by `Scene::hdr_effect` , which
checks their size against `EffectParams` 's layout, `Scene::hdr_effect_parameters_layout` ).
Removing it (`Scene::remove_hdr_effect`) leaves frames that still name it applying none, and
each view drops its pipeline at its next frame.

- **`set_…` replaces:** Nothing: an effect is replaced by removing it and adding another.

### Selection

Instances a view outlines (`Scene::add_selection`), each once, which a view's frame names
with the outline's width and colours (`FrameInput::outline`, Frame item 16); an instance
removed later is no longer outlined.

- **`set_…` replaces:** Its instances (`set_selection`).

### Material

Surface values and the textures they sample. Materials added together share their textures;
a texture lives as long as a material that uses it. An image is decoded RGBA8, whose mip
chain the GPU builds before any draw samples it ([Material mip
chains](../sgl3d-architecture.md#designs-that-span-stages)), an immutable caller-prepared RGBA8 colour/data mip
pair, or a block-compressed BC7, ETC2 RGBA8 or ASTC 4×4 chain, the last two uploaded as
stored, or, in the browser, an image the browser decoded (`Image::Browser`), copied into its
texture on the GPU, whose level 0 the scene copies into the ray source on the GPU; it has no
CPU texels, so decals refuse it; one texture serves a channel that samples it as sRGB colour
and one that samples it as data. ETC2/ASTC images need a caller-prepared RGBA8 level-zero
companion only at ray-enabled material or decal uploads; raster-only material scenes may
omit it. BC7 rays retain their compressed blocks. Missing required companions fail before
retained mutation. Content validates dimensions and byte budgets without depending on wgpu;
the scene checks the matching compression feature before mutating content. Each map is a
slot (`asset::MaterialTexture`): its image and the sampler state it is sampled with
(`asset::Sampler`: magnification, minification and mipmap filters, the last none for glTF's
non-mipmapped minification, and U and V wrapping), as glTF samples each texture ([Material
samplers](../sgl3d-architecture.md#designs-that-span-stages)), and the UV set it samples and the transform it
samples it through (`asset::UvSet`, `asset::UvTransform` ;
[Material map coordinates](../sgl3d-architecture.md#designs-that-span-stages) ).

- **`set_…` replaces:** Its values.

### Model

Geometry: an ordered list of meshes, each with vertices, indices, one material and what
deforms it: a skin (each vertex's joint influences), morph targets, both or neither. A model
with a deforming mesh deforms. Where the device traces rays in hardware, a model that does
not deform also owns a BLAS over its meshes, built before the first hardware-traced frame
that needs it, and a deforming instance one over its deformed positions, built again in
every frame that deforms it ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)).

- **`set_…` replaces:** Its whole geometry, with any vertex and index counts, none included; its BLAS is built again.

### Instance

A model placed in the world: an `InstanceState` , and whether it is static or moving, chosen
when it is added; an instance of a deforming model also has its deformation, its joint
matrices and morph weights. It may have a material override (`MaterialOverride`: a tint, an
alpha and added emission over the materials its model draws with), its own alone ([Scene
records](shared-contracts.md)).

- **`set_…` replaces:** Its state; its deformation (`set_instance_deformation`); its material override (`set_instance_material_override`).

### Light

A point, spot or rectangle light: position, shape (a spot's direction and cone, a
rectangle's facing, width axis and size), colour, intensity, range, whether it is baked, its
specular scale, whether it casts a shadow and, for a spot, the decal image it projects (its
cookie) with the direction of the image's top.

- **`set_…` replaces:** Its description.

### Decal image

An image decals and spot lights' cookies project, kept as texels (a compressed image's level
0 decoded). The scene packs the images its decals and cookied lights use, in the colour
space each samples (a cookie as colour), into one atlas: a decal or light that brings one in
that the atlas lacks places a new layout, and the next frame's prepare, or a probe capture,
packs and uploads it once. It cannot be removed while a decal or light uses it.

- **`set_…` replaces:** Nothing.

### Decal

A box that projects images onto the lit surfaces inside it: its position, orientation and
size, a base colour image, optional normal and metallic-roughness images, a colour, how much
of the base colour it replaces, and its fades.

- **`set_…` replaces:** Its description.

### Environment

An environment map. The frame input names a map, a procedural sky or nothing
(`FrameEnvironment`); with nothing, or an ended identity, no environment lights or shows.

- **`set_…` replaces:** Nothing.

### Planar reflector

A plane that mirrors the scene: a point on it and its normal, toward the reflecting side
(`PlanarReflector`). An opaque or masked material names it
(`SurfaceMaterial::planar_reflector`), set through `Scene::set_material` as a shader is, and
its surfaces, which lie in the plane, then show the scene mirrored in it ([Frame](frame-stages.md),
"Planar reflections"). The scene holds no texture for it: each view that shows it renders
its own picture. It cannot be removed while a material names it.

- **`set_…` replaces:** Its plane.

### Render texture

A picture a view of the scene draws on the GPU for materials to sample: its size in texels
(`RenderTexture`). The scene owns the texture, of `RenderTexture::format` with one level,
black until a view draws into it. A view listed with `ViewOutput::RenderTexture` draws its
frame into it ([Frame](frame-stages.md), "Render textures"), and a material names it as its emission
map (`SurfaceMaterial::emission_render_texture`), set through `Scene::set_material` as a
shader is. It cannot be removed while a material names it.

- **`set_…` replaces:** Its size: a new texture, black until a view draws into it.

### Sprite batch

Textured world-space quads drawn as one instanced draw (`SpriteBatch`): the image it samples
(`SpriteImageId`, added with `Scene::add_sprite_image` , uploaded once as sRGB colour with
its mips, which cannot be removed while a batch names it) with its sampler state
(`asset::Sampler`), its facing (`SpriteFacing::Camera`, in the view's image plane; `Axis` ,
upright along a world axis and turned about it to face the view), its blending (`Blended`,
or `Masked` with a cutoff) and its sizing (`World` in metres, or `Fixed` , the size at 1 m
of view depth at every depth), and its sprites (`Sprite`: the pivot's world position, width
and height, the pivot in the quad, a rotation about it, an image region and a linear tint),
set apart (`Scene::set_sprites`). Unlit, fogged where each lies, casting no shadow; probe
captures do not draw it. An edit of its sprites writes a buffer that neither the last
submitted frame nor a frame rendered and not yet finished drew (two buffers, a third only
for an edit between a frame's submission and its `finish_frame` ), so the last submitted
frame's sprites stay for the temporal masks (Frame item 9); a removed or restyled masked
batch's drawn sprites stay for them likewise, until a frame begun after the edit is
finished. A scene or batch without sprites holds no buffer for them.

- **`set_…` replaces:** Its look (`set_sprite_batch`); its sprites (`set_sprites`), uploaded whole, identical sprites uploading nothing.

### Live specular probe

A specular probe the renderer captures and refreshes on the GPU during play: its placement
(`LiveSpecularProbe`: capture centre, rigid `world_to_local` , influence box, blend,
optional proxy), its face size and the visibility groups its faces leave out. The scene owns
its cube in the probe collection's cube array, beside the baked probes', and whether it
holds a published cube. Until its first publication it weighs nothing. At most 16, all of
one face size, which the baked probes share.

- **`set_…` replaces:** Its placement, written in place; its cube, by `Renderer::refresh_specular_probe`.


Transient geometry (glow, heat, mist) and fog volumes have no identity: each
kind is replaced whole by its own operation. `Scene::update_fog_volumes`,
`Scene::update_mist` and `Scene::update_effects` return `SceneError::DeviceLimit`
without changing retained content when the records exceed `max_buffer_size`,
the fog records exceed `max_storage_buffer_binding_size`, or a record count
cannot fit a u32 draw/index. Glow grows geometrically only up to the device's
buffer limit; mist and fog grow to the requested record count. The scene keeps
the mist as given; each view's transparent stage orders it back to front from
its own eye and uploads it to a buffer of its own in each frame it draws it.
Baked lighting and probes are installed whole and
stay the game's to bake again when its static content changes. The dynamic
GI volumes' placements (`DynamicGiVolume`: its origin, the first probe's
position; its probe spacing on each axis, in metres; and its probe counts,
at least two on each axis) are installed whole too
(`Scene::set_dynamic_gi_volumes`; an empty slice removes them), and refused
with the typed error when a volume's probes would exceed the device's
texture or buffer limits, even when the probe count overflows. A scene
holds up to `DYNAMIC_GI_MAX_CASCADES` (4), its
cascades, the finest first: their longest spacings never fall along the
slice, and one a coarser volume follows has at least five probes on each
axis, or the typed error refuses them. A game that installs none pays
nothing for it. The scene keeps the lattice each volume was installed on,
its spacing and counts: installing a volume of the same spacing and counts
again, at any origin and whichever place it has in the slice, is that
volume moved. Its probes lie at the lattice's point nearest the origin
given, within half a spacing on each axis (RTXGI's scroll anchor). Exact
half-spacing ties choose the higher coordinate regardless of travel direction.
The move scrolls it by whole spacings, the probes that stay keeping their
state and the ones that enter starting afresh, as RTXGI's infinite
scrolling volume keeps its probes; and the scene keeps the origin given,
about which the volume's share fades to the next cascade, and gives it
back (`Scene::dynamic_gi_volumes`). Another spacing or count is another
lattice, whose probes all start afresh while the other volumes keep theirs
([Dynamic diffuse GI](../sgl3d-architecture.md#designs-that-span-stages), [D-166](../decisions.md)).

`DynamicGiVolume::covering(center, half_extent, spacing)` fits an isotropic
grid around a render-space box, reserving half a cell for snapping and one
for the fade on each side. Positive finite sizes and spacing are required.
The count is independent of the centre, so following a camera retains the
lattice. Installation still enforces device limits. `Scene::dynamic_gi_coverage`
returns the index of the finest snapped lattice enclosing a point, or none.
This measures geometric coverage only. It cannot establish probe activity,
visibility through walls or a surface's final share.

The irradiance volume is game-authored diffuse light the game keeps up by
regions ([Irradiance volume](../sgl3d-architecture.md#designs-that-span-stages)). Its placement
(`IrradianceVolume`: its origin, the least corner of its first cell; its
cell size on each axis, in metres; its cell counts, at least one on each
axis; its `role`, `IrradianceVolumeRole::Override` by default or
`IrradianceVolumeRole::Baseline`; and `step`, a finite plateau-filtering
factor in `0.0..=1.0`, `0.0` by default, provided by `IrradianceVolume::DEFAULT`
and `Default`) is installed whole (`Scene::set_irradiance_volume`; `None` removes
it), and refused with `SceneError::InvalidIrradianceVolume` when its lattice is
invalid or `step` is non-finite or outside `0.0..=1.0`, or with
`SceneError::DeviceLimit` when its texture, Bevy's layout of the
six faces (twice the cells on y, three times on z), would exceed the device's
3D texture limit (under WebGPU's default `maxTextureDimension3D` of 2048:
2048 cells on x, 1024 on y, 682 on z); a scene holds one, and a game that installs none pays nothing
for it. Its cells are content the game writes by region
(`Scene::write_irradiance_cells`): a box of cells named by the position of
its least corner, on the lattice within a small tolerance of the cell size,
and its cell counts, with one `IrradianceCell` per cell (its six faces' own
light as an `AmbientCube`, irradiance / PI, finite and nonnegative, and the
sky's visibility toward each face, 0 to 1, both in the cube's face order
+X, −X, +Y, −Y, +Z, −Z, which the type documents), x fastest, then y, then
z; a box that is not on the lattice, lies partly outside the volume or
brings the wrong count or an invalid cell is refused and writes nothing.
The write takes the region prepared: a pure `Send` step
(`PreparedIrradianceRegion`, as `PreparedModel` prepares a model's
geometry, [Prepared geometry](scene-content.md))
validates and packs the cells' faces without a device on whichever thread
the game chooses, and the write only copies them to the queue, so a
relight's packing stays off the render-critical thread. A cell the game has not written reads as the frame's
ambient whole with no light of its own: under `IrradianceVolumeRole::Override`,
where a receiver's fallback is the frame's ambient nothing changes, and where
the dynamic GI volume or an ambient cube would light it the volume covers them
with that ambient, since authored light wins across its extent and a game that
wants the dynamic GI volume or its cubes in a region leaves that region
uncovered; under `IrradianceVolumeRole::Baseline`, dynamic GI runs above the
volume where probes are active and hands over to the volume elsewhere.
The scene keeps the lattice the volume was installed on: installing it again
with the same cell size and counts moves its origin by the whole number of
cells nearest the move, updates `role` and `step` in place (including on a
zero-cell shift without reallocating the 3D texture), and scrolls it when the
shift is nonzero, the cells that stay keeping their
content at their new texels and the ones that enter reading as the fallback
until written, as RTXGI's infinite scrolling volume keeps its probes and
Godot's SDFGI scrolls its cascades; a residual beyond a small
tolerance of the cell size, or another cell size or count, is another
placement, whose cells all read as the fallback. A region write is an edit
under the rule below and not a static edit: it records no bounds, makes no
cache stale and cuts no history; a specular probe capture that showed the
old light is the game's to capture again, as any bake. Placement, `role`, `step`, and cell changes record a scene edit (`Scene::edited`), while no-op and rejected calls do not, so a converged dynamic GI stack wakes only when the field actually changes.

**Identities.** Adding content returns its identity: a typed value
(`ShaderId`, `MaterialId`, `ModelId`, `InstanceId`, `LightId`, `DecalImageId`,
`DecalId`, `EnvironmentId`, `SpriteImageId`, `SpriteBatchId`) holding an
index and a generation. The game never chooses an index, a slot or a key.
Removing content ends its identity for good: its index is reused under a new
generation, so new content never shows earlier content's geometry, record or
motion. An operation given an ended identity, or one another scene issued,
fails and changes nothing. The identity types are plain data declared in
`content`; only the scene issues their values.

**Operations.** Each kind has `add_…`, which returns the identity, `set_…`
where the table lists something to replace, and `remove_…`. Content that other
content uses (a shader by a material; a material by a model; a model by an
instance or as a level of detail; a decal image by a decal; a render texture or a planar
reflector by a material; a sprite image by a sprite batch) cannot be removed, and a model
used as a level of detail cannot be
replaced: the operation fails and changes nothing. Replacing a model's
geometry clears the levels of detail registered on it. A loaded `Asset` is
added whole and returns the identities of its materials and of its model;
procedural geometry is added as a model whose meshes name materials already in
the scene. An asset's own indices do not outlive that call: material edits,
levels of detail, lightmap charts and ambient cubes name content by identity.
Every `Scene` operation that can fail returns the scene's typed error, never a
string or a boxed error. `Scene::set_shader_parameters` replaces a
material's shader parameter block, of its shader's `ShaderParams` size,
zeros when the material gains the shader: an edit under the rule below and
not a static edit, which uploads through the queue, records no bounds and
cuts no history. Its motion is measured from the block of the last
submitted frame, this frame's for a block that was in none, so a material
that gains or changes its shader, which gives it a new block, writes no
motion from its parameters in its first frame.

**Prepared geometry.** A model's geometry reaches `add_model` and
`set_model` prepared, a model at a time, since its BVH's leaves name a mesh
and a triangle across all its meshes. `PreparedModel::new(meshes)` is a pure step that needs
no device and no scene and returns a `Send` value, so the game runs it on
whichever thread it chooses (S3D-1); SGL3D starts no thread. It does every
part of building a model that depends only on its meshes: it validates them
(indices name vertices, positions, UVs and lightmap UVs are finite, the
UVs span a finite rectangle, normals are finite and not zero, a deformation
fits its vertices), records whether each has authored tangent frames,
builds each mesh's culling hierarchy and local-light caster clusters and
the model's BVH, and packs the model's ray-source words (its
mesh records, each mesh's chart table, vertices ([Vertex encoding](shared-contracts.md)),
indices and BVH, and a deforming model's influences and morph targets) and raster
geometry, addressed from zero, each mesh's vertex block starting at a
whole number of eight words, since a BLAS addresses its vertices in whole
32-byte strides ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)).
`PreparedModel::with_shader_data` prepares alike, each mesh with the data
its material's shader reads per vertex, four `f32` a vertex, packed beside
its indices only where it is given ([Vertex encoding](shared-contracts.md));
`add_asset`'s meshes carry none. `add_model` and `set_model` then do only what needs the scene or
the device: check what the prepared model names against the scene (its
materials, an anisotropic material's need for tangents, a deforming model's
static instances) and the device's limits, place its ranges in the ray
source (a model's range at an eight-word boundary, so its vertex blocks
keep theirs) and the geometry buffers ([Raster geometry](shared-contracts.md)), add
each range's start to the words that address it, and copy the result to the
queue; where the device traces rays in hardware, a model that does not
deform is then pending a BLAS, which the scene builds before a
hardware-traced frame. An operation consumes the prepared model; one that fails places
nothing and returns the scene's typed error, and the game prepares again if
it wants another try. `add_asset` prepares the asset's meshes itself once
its materials have identities, as one model, and each of its instanced
meshes (`EXT_mesh_gpu_instancing`, S3D-2) as a model of its own with the
same materials, whose placements the game adds as instances. A prepared model is the only way geometry
enters the scene, and the irradiance volume's cells arrive the same way
([Irradiance volume](../sgl3d-architecture.md#designs-that-span-stages)): a pure `Send` value built
by `new` from plain content data, which the scene operation takes and only
places and copies.

**Instances.** `InstanceState` is one plain struct with named fields: the
model, the pose, `visible` (the main camera draws it) and `capture_visible`
(the other views show it: the shadow views of every light, rays and, for a
static instance, probe captures). `add_instance` and `set_instance` take it
and reading an instance returns it; the scene's motion history is private. An
instance is static or moving, and nothing else distinguishes one piece of
placed geometry from another:

- A **static** instance is expected to stay as it was added. It is what bakes
  and probe captures contain and what shadow slots cache; it takes baked
  diffuse light from its lightmap charts, and where it has none its indirect
  diffuse light from the irradiance volume, else the dynamic GI volume,
  where one lights it, and writes no motion. Changing it in any way is a static edit.
- A **moving** instance is expected to be posed every frame. Nothing caches
  it: a view that shows it draws it every frame. It takes its indirect
  diffuse light from the irradiance volume, else the dynamic GI volume,
  where one lights it, else from the ambient cube the game sets for it, and
  writes motion from its
  pose in the last submitted frame. It has no motion in a frame where that pose
  does not apply: it is new, its state names a different model, or it was not
  `visible` in the last submitted frame. There is no caller key that cuts
  motion; an instance that must not carry it across a change is removed and
  added again.

An instance of a deforming model is moving and keeps its model: the
operations that would make it static or name another model, or a deforming
model a level of detail, fail. Its deformation starts at the bind pose
(identity joint matrices, zero weights) and is posed like its pose: the game
sets it each frame, and its motion is measured from its deformation in the
last submitted frame under the same rule.

**Animation.** Sampling and blending a rig's clips is opt-in CPU code in
content (`animation`), beside the rig it reads. A `Pose` holds each node's
transform relative to its parent and each morph weight, in the rig's order.
`Pose::sample` sets a pose to the rig's rest pose and then sets each channel
of a clip at a time, as
[glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-c-interpolation)
interpolates it: STEP; LINEAR, with rotations by shortest-path spherical
interpolation; CUBICSPLINE, with tangents scaled by the key interval and
rotations normalised. Before a channel's first keyframe it holds the first,
and after its last it holds the last. `Wrap::Loop` first wraps the time into
the clip's duration. A channel the rig cannot take is skipped. `Pose::blend`
mixes toward another pose: translation, scale and morph weights linearly,
rotations by the same shortest-path interpolation. `Pose::add` adds an
additive pose's difference from a reference pose, as three.js r187's
additive mode does. None of it holds time, weights or state between calls,
and none of it allocates once a pose's buffers have their size. Clocks,
transitions, state machines, masks and layer order are the game's.
`Pose::local_matrices` feeds `Rig::joint_matrices`, which composes into a
`JointMatrices` the game keeps (its output and its scratch for node
transforms and ancestor walks), and refuses with a `RigError`, composing
nothing, local matrices that are not one per node or a joint or a parent
above one that names a node the rig lacks. Its matrices and a pose's morph weights
feed `Scene::set_instance_deformation`, whose CPU side reuses the
instance's buffers. None of the path allocates per frame on the CPU once
its buffers have their size, beyond the staging wgpu's
`Queue::write_buffer` makes for the upload.

**Secondary motion.** Hair, tails, straps and loose clothing move by opt-in
CPU code in content (`spring_bones`), beside the rig and pose it reads. A
game names chains of rig nodes and sphere and capsule colliders on other
nodes, and calls `SpringBones::step` once a frame with the pose it sampled,
the instance's world matrix, a world-space force and its `dt`; the step
turns each chain's nodes in that pose and changes nothing else. It ports
Godot 8f2e46b's `SpringBoneSimulator3D`, VRM's spring bone: a Verlet tail
per bone, drawn back to its animated direction, pulled by gravity and the
force, held at its length in the pose and outside every collider: where
restoring the length would put a tail back inside one, the tail goes to the
nearest point where the bone's reach meets the collider's surface, which
the upstreams leave inside (D-100). Bones shorter than a collider is wide
follow its surface; a longer bone's middle cuts through it, and a tail
moving further than a collider's width in one step can pass it. It steps at
a fixed rate inside `step` with a capped number of steps a call, and writes
the pose between its last two states, so motion does not depend on the
frame rate (D-100). It simulates in world space, with the world matrix
interpolated to each step's time, so the instance's own movement moves the
chains. Lengths a game gives (a chain's tip and radius, a collider's
radius) are in their node's space and scale into the world with it and the
instance, as bone lengths do, where Godot keeps them unscaled (D-100). It
is presentation: it holds no authority, a server does not run it, and the
renderer sees only the pose. Substeps, iterations and caps are the module's
constants. Chains that lie side by side can be tied into a sheet (`Sheet`),
open for a cape or closed for a skirt: SGL links each tail to its
neighbours' at the same depth, at the distance the pose gives them, and
each fixed step runs a fixed number of rounds in which the links are put
back to their lengths, their segments are pushed out of the colliders, and
the chains are put back on their bones and out of the colliders (D-100).
Bones and links are the two thread directions of a woven cloth, neither
stretching, with nothing across the diagonals, so a sheet shears and folds.
A sheet is the same solver and still writes only rotations. It has no
self-collision, its rows keep their length (a flared skirt keeps its
flare), a collider narrower than the gap between two chains can pass
between them, and a sheet pushed far enough by a collider slides back off
it, since each bone hangs from the one above and nothing below pulls it
taut.

An instance also carries shader data, four `f32` its materials' shaders
read (`Scene::set_instance_shader_data`, zero when it is added): a wind
phase, a chunk's anchor. Their motion is measured from the data of the last
submitted frame, this frame's for an instance that was in none. For a
static instance a change is a static edit, as its pose's would be, since
its local-light shadow layers hold the displacement its shader gave it.

**Edits and frames.** The game edits the scene before `Renderer::render`,
and not again until that frame's commands are submitted or dropped: an edit
uploads through the queue, so one made in between would change what that
frame draws. `render` records what the frame draws (each instance's pose,
model, visibility and shader data, each deformation, each parameter block,
and the rigid-change, footprint and static-edit marks up to it), and
`finish_frame` commits that record, so an edit made after the submission
and before `finish_frame` belongs to the next frame and changes nothing of
the finished one's.

An edit of a live visible instance that no motion vector describes (adding a
visible one, showing one, giving it another model, moving a static one, moving
a moving one whose last submitted pose does not apply, replacing the geometry
of a model it shows, a material edit that changes what its model draws, or a
material override edit on a live opaque/masked instance) leaves its stand
footprint (`scene::footprints`, the history register's M-23, [D-157](../decisions.md)):
its `InstanceId`, retired when a frame begun after the edit is finished.
Departures (removing or hiding an instance, or emptying a model's geometry)
leave no stood-state copy and defer no scene-source freeing; post-D-151 TAA
neighborhood/hull clipping + depth disocclusion and FSR3's depth/shading-change
disocclusion handle departures natively. A frame without a pending stand
footprint holds and does none of it. Past 1024 footprint draws (one a marked
mesh) or 2²¹ of their triangles, and for a live instance drawn with a shader
that displaces its vertices and is not marked every frame, the edit raises the
rigid-change signal instead (Frame item 11). A frame draws the edited
scene in every view, shadow and ray alike: an edit updates bounds, culling
hierarchies, object records and the ray source together. It uploads what it
changed and, apart from moving content when a buffer grows or the decal atlas
packs anew, nothing else. Its
uploads go through the queue and never through the frame's encoder, so
abandoning a frame loses none. The hardware path's acceleration-structure
builds are frame work in the frame's encoder, whose bookkeeping the scene
commits at `finish_frame`, so an abandoned frame leaves them pending and
the next frame builds them again
([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)).

A static edit (adding, removing or changing a static instance, or replacing
the geometry of a model one uses) also records the world bounds it touched.
The scene keeps each edit's bounds pending until a frame that began after
it is finished, merging
them conservatively (spatial neighbours in pairs) only past a cap far above
a streaming frame's edits. A cache of static content marks what each kept
box reaches as stale, never what a union of them would, in any frame that
shows them to it, whether or not it redraws then, as Godot pairs an
instance with the lights its bounds meet and dirties only the paired
lights' shadows when it changes (b130438 `renderer_scene_cull.cpp`,
`_instance_pair` and `_update_instance`); a cache that was not kept up in a
frame starts over. The static instance BVH, rebuilt whole, counts the edits
instead. Static-edit bounds are the scene's part; what else makes a cache
stale (its light, the visibility mask, a material's caster values, another
`Scene`) is its owner's. A frame that is not finished commits nothing: the
next frame measures motion from the last finished frame and sees the same
pending bounds, with any recorded since.

**Render origin.** Every position at the boundary is `f32` in the scene's
render frame. A game whose world is larger than `f32` renders precisely keeps
its own coordinates and gives the scene its content near an origin it
chooses, chunk-aligned in a streamed world. `Scene::move_origin(to)` moves
that origin to `to`, a finite `Vec3` in the current render frame, applied
exactly as given: every position the scene holds becomes what it was less
`to`, and from then on the game expresses the camera, the frame input and
what it edits in the new frame. It is an edit under the rule above and not
a static edit: it records no bounds, makes no cache stale, writes no motion
and cuts no history. The scene translates every position and transform it
retains, CPU state and GPU mirror alike, and uploads them as an edit does:
each instance's pose and the pose its motion is measured from, its bounds
and the culling hierarchy, the object records, the ray source's instances
and whatever is built over them (the instance BVHs, and the hardware
path's TLAS at its next build), lights, decals, planar reflectors' planes, fog volumes, transient
geometry, the installed probes with their grid, the dynamic GI volume's
origin, the irradiance volume's origin, and the pending static-edit bounds.
A move that would carry any of them past `f32`'s range fails with
`InvalidOrigin` before anything changes: each owner checks what its move
translates, with the move's own arithmetic.
Geometry, deformed vertices and joint matrices are model-local, and an
instance's shader data is the game's, which anchors an effect where the
game puts it and is no position the scene translates; lightmaps,
irradiance atlases and ambient cubes have no position; the irradiance
volume's cells are about its origin; a specular probe's
capture, and a dynamic GI probe's irradiance, depth and offset, are about
its centre: none changes, and a move is not a scroll. An inverse transform (a probe's
`world_to_local`, a shadow face's view) is rebuilt from its translated
centre or light, not translated. A translated position rounds once,
at its magnitude in the new frame, so content keeps the precision it was
added with and equal values stay equal; a chunk that should have a new
origin's full precision is re-posed by the game. The scene keeps where its
origin lies in the frame it was created in, a double-precision sum of its
moves, which the frame's history carries ([History](shared-contracts.md)) and
the cascades snap about ([Shadows](../sgl3d-architecture.md#designs-that-span-stages)). When and
where the origin moves is the game's, like any content, and nothing about it
is a setting (S3D-6); a game that never moves it pays nothing: no pose or
input gains a field, and a frame compares two values.
