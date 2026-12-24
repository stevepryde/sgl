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

### Open water

`Scene::add_ocean` registers a shader input. `set_ocean` replaces its
significant wave height, wind vector, largest repeat length, explicit
seconds (|seconds| ≤ 10¹²) and crest foam choice. Accept heights of
0–100 m, wind speeds of 1–100 m/s and repeats of 16–4096 m. Normalise
the active spectrum at each quality to the requested height before
filtering. Storage is bounded independently of the visible area.
Remove with `remove_shader_resource` after the last consumer
and vertex snapshot release it. No local water field is required.

### Local water

A game adds a square, constant-depth field with a physical side length,
resolution, maximum displacement and optional solid cells. The outer edge
and solids close the flow. The field issues a shader resource handle. Games
own placement, elapsed steps, local height impulses, interactions and
gameplay. Foam is optional. Omitting steps pauses, removing the resource
after detaching consumers releases the solver and both surfaces. Queueing
no probes requires no query resources. A supplied mask owns a sampled
shore texture. Replacing the mask resets the solver. Detach texture
users before clearing the mask. Removing the field retires both.

### Water caustics

`Scene::set_water_caustics` places one square field in the render frame,
naming a lit opaque or masked receiver material, directional light slot,
water optical properties and submerged depth interval. A water handle
selects its current trial surface. A 2D float texture uses the same channels
and reports writes like other shader inputs. Detach before removing either
resource. Moving the render origin translates the placement.

### Water medium

`Scene::set_water_medium` replaces one optional axis-aligned basin in
render coordinates. Its upper Y is the still surface. A lit, transmitting
Blend receiver names its top by material identity and supplies the IOR.
Use that material only for the upward-facing top. RGB extinction per metre
and equilibrium radiance specify the homogeneous medium. An optional
`WaterField` starts at `field_origin` (default minimum XZ) and fits
inside the footprint. Optional `ocean` names a registered sea across it.
Keep their summed displacement bound below the basin depth and within
the receiver shader bound (zero without a shader). Detach before removing
inputs. Origin moves
translate the basin and explicit field origin together.

### Sky layer

`Scene::add_sky_layer(&str)` validates a WGSL module and returns a
`SkyLayerId`. Query `sky_layer_parameters_layout` for its `ShaderParamsLayout`.
`Scene::sky_layer(id, bytes)` requires exactly that size and copies the bytes
into a `SkyLayer` for `Sky::layer` (default `None`). Removal ends the identity.
Stale or foreign values draw the ordinary sky and release layer state on
the next render of that view. Scene operations report `UnknownSkyLayer` or
`SkyLayerParameters` for unknown IDs or wrong byte counts.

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

Surface values and the textures they sample. Materials added together share their textures.
Share immutable material textures and ray records across scene uploads
when dimensions, representation, content and colour/data uses match.
Prepared RGBA8 chains are deterministic from level zero. For compressed
images include every stored level, format and any decoded ray companion.
Browser handles have no CPU content key. Active detail users share one
raster-only linear texture and mip chain per image. The last user disabling
detail or leaving releases both, while materials retain their source for edits.
Removing a material releases only its own references. In particular,
a texture lives as long as a material that uses it. An image is decoded RGBA8, whose mip
chain the GPU builds before any draw samples it ([Material mip
chains](../sgl3d-architecture.md#designs-that-span-stages)), an immutable caller-prepared RGBA8 colour/data mip
pair, or a block-compressed BC7, ETC2 RGBA8 or ASTC 4×4 chain, the last two uploaded as
stored, or, in the browser, an image the browser decoded (`Image::Browser`), copied into its
texture on the GPU, whose level 0 the scene copies into the ray source on the GPU; it has no
CPU texels, so decals refuse it; one texture serves a channel that samples it as sRGB colour
and one that samples it as data. ETC2/ASTC images need a caller-prepared RGBA8 level-zero
companion only at ray-enabled material or decal uploads; raster-only material scenes may
omit it. Ray hits share raster texture views on capable native devices. Only the
[software sampler](shared-contracts.md#ray-source) retains a second copy of BC7 blocks.
Missing required companions fail before retained mutation. Content validates dimensions and byte budgets without depending on wgpu;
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
that needs it, and a deforming instance one over its deformed positions, built on first
admission and updated under the recurring deformed-BLAS budget while retaining
its last built BLAS and matching ray snapshot when deferred
([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)).

A scatter batch keeps its model alive and prevents replacement until removal.

- **`set_…` replaces:** Its whole geometry, with any vertex and index counts, none included; its BLAS is built again.

### Instance

A placed model has an `InstanceState` and a `Mobility` chosen when added.
An instance of a deforming model also has its deformation, its joint
matrices and morph weights. It may have a material override (`MaterialOverride`: a tint, an
alpha, added emission and permission to emit into GI for the materials its model draws with), its own alone ([Scene
records](shared-contracts.md)), and an 8-bit HDR effect mask (`Scene::set_instance_effect_mask`,
default `0`, game-owned bits independent of `visibility_group`, applying to every mesh of the
instance, surviving state, pose, model and material-override edits, discarded on removal and
slot reuse, with no-op on unchanged values and no ray rebuild, material invalidation or
temporal footprint).

- **`set_…` replaces:** Its state; its deformation (`set_instance_deformation`); its material override (`set_instance_material_override`); its HDR effect mask (`set_instance_effect_mask`).

`PreparedModel::with_ray_displacement` retains one CPU template for a
single rigid, ray-enabled mesh with triangles. A ray-visible instance
can supply `Scene::set_instance_ray_positions` with shared, finite model-space
positions in the original vertex order. Identical positions are a no-op.
None, removal or model replacement releases the registration. This does
not change raster positions, motion, shader inputs or emission. The game
updates its vertex shader and displacement bound as usual. Those inputs
continue to invalidate local shadow maps. Only changes to probe-visible ray bounds notify GI.

Alternatively, `Scene::use_material_ray_displacement` selects that mesh's
resource-free material vertex shader and its positive displacement bound.
Replacing the shader restores ordinary geometry until the registered
shader returns or a new one is selected. A CPU position edit replaces this choice, including None to clear.

### Scatter

An immutable population of one rigid model, identified by `ScatterId`. `ScatterBatch::new`
prepares a nonempty slice of `ScatterInstance` values without a scene or device. Each pose
is a finite invertible affine model-to-world transform. Each placement's four finite
shader-data values default to zero. `Scene::add_scatter` consumes the prepared batch.
`Scene::remove_scatter` ends its identity and releases its placement storage.

`distance_fade` defaults to `None`. A supplied range has finite endpoints in metres with
`0 <= start < end`. A placement retains its size through the start, shrinks continuously
about its model origin and is absent from the end onward. `casts_shadows` defaults to
false and permits raster shadow casting subject to the material's existing caster rules.

The model has drawable geometry and only rigid opaque or masked meshes. It uses no blended
or transmitting material, planar-reflector surface, material outline or emission render
texture. A live batch prevents removal or replacement of its model and incompatible
material or level-of-detail edits. Compatible edits maintain conservative bounds, draw
populations and affected history. A refused operation changes nothing.

The scene retains packed placements and spatial chunk records. It allocates no individual
instance identities, object records, ray entries or per-placement motion history. Moving
the render origin translates the chunk anchors and bounds without rewriting the packed
placements or recording a content edit. Anchor-relative offsets must preserve authored
pivots. Temporal marks use local bounds with the anchor as their translation. Meshes
without triangles contribute no scatter draws, bounds or material restrictions.

- **`set_…` replaces:** Nothing. Replace a population by removing it and adding another.

### Light

A point, spot or rectangle light: position, shape (a spot's direction and cone, a
rectangle's facing, width axis and size), colour, intensity, range, its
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
(`PlanarReflector`). An opaque or masked material, or a lit transmitting Blend receiver, names it
(`SurfaceMaterial::planar_reflector`), set through `Scene::set_material` as a shader is, and
its surfaces, which lie in the plane before bounded shader displacement, then show the scene mirrored in it ([Frame](frame-stages.md),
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

### Ray emission

`Scene::add_ray_emission_shader` registers a validated WGSL bake with a
1–512 texel extent per axis and a zeroed parameter block. Attach its handle
with `set_procedural_ray_emission`, update parameters by layout and release
it after detaching. Registration retains the source, extent and parameter bytes on
the CPU. Only changed bytes invalidate the bake. The scene owns mip zero
and its uniforms and bindings only while a reachable consumer needs the
mip chain. Reactivation bakes from the retained parameters.

`Scene::set_ray_emission(queue, material, Some(resource))` selects the
completed mip zero of a registered `ShaderResource::Texture2d` as absolute
scene-linear RGB radiance. Use RGBA16Float or RGBA32Float up to 512 texels
per side, with finite nonnegative RGB in half-float range. Alpha is ignored.
A material holds the resource until replaced, cleared with `None` or removed.
Report in-place writes with `Scene::shader_resource_written`. The producer
must precede render in queue or encoder order. A view producer uses a
separate copy of the last completed picture. A current output may never
alias the source, and naming a render texture alone adds no ray dependency.

### Sprite batch

Textured world-space quads drawn as one instanced draw (`SpriteBatch`): the image it samples
(`SpriteImageId`, added with `Scene::add_sprite_image` , uploaded once as sRGB colour with
its mips, which cannot be removed while a batch names it) with its sampler state
(`asset::Sampler`), its facing (`SpriteFacing::Camera`, in the view's image plane; `Axis` ,
upright along a world axis and turned about it to face the view), its blending (`Blended`,
`Additive` or `Masked` with a cutoff) and its sizing (`World` in metres, or `Fixed` , the size at 1 m
of view depth at every depth), and its sprites (`Sprite`: the pivot's world position, width
and height, the pivot in the quad, a rotation about it, an image region and a linear tint),
set apart (`Scene::set_sprites`). Unlit, fogged where each lies, casting no shadow; probe
captures do not draw it. An edit of its sprites writes a buffer that neither the last
submitted frame nor a frame rendered and not yet finished drew (two buffers, a third only
for an edit between a frame's submission and its `finish_frame` ), so the last submitted
frame's sprites stay for the temporal masks (Frame item 9); a removed or restyled masked
batch's drawn sprites stay for them likewise, until a frame begun after the edit is
finished. A scene or batch without sprites holds no buffer for them.

`SpriteFacing::Velocity { stretch_seconds }` aligns the up axis with the sprite's
world velocity projected onto the view plane, extending height by projected
speed times seconds before pivot rotation and sizing. Zero or effectively
end-on velocity uses camera facing at original size. Velocity defaults to zero
and never moves the pivot. Bound both sizing modes by full speed including
off-centre pivots. Reject nonfinite velocity, dimensions or bounds on upload
or restyle. Stretch and `soft_distance` are finite and nonnegative. Soft distance
defaults to zero and must stay zero on masked batches. Invalid edits are atomic.

- **`set_…` replaces:** Its look (`set_sprite_batch`); its sprites (`set_sprites`), uploaded whole, identical sprites uploading nothing.

### GPU particles

Each `Scene::add_particle_pool` returns a `ParticlePoolId` with its own simulation
box, capacity (within storage, buffer and dispatch limits), lifetime, seed,
gravity, drag, colour, size and soft distance. Retain its optional velocity
volume and sprite image until `remove_particle_pool(id)`. Default to additive
soft radial orbs, zero outside the inscribed circle, with no image allocation.
An image replaces the radial profile with the whole sprite by default. Optional `ParticleAtlas` divides it
into equal cells in top-left row-major order. Require an image, positive
dimensions fitting its base texels and a cell count fitting u32. `RandomCell`
retains a seeded cell from birth. `Flipbook` traverses once over life, clamped
at the last cell. Map endpoints to base texel centres. Initial anticlockwise
rotation (radians), signed angular velocity (radians/s) and their independent
uniform ± birth jitters default to zero. Require finite angular excursion and
nonnegative jitter magnitudes. Optional finite nonnegative linear HDR `color_end`
interpolates RGB over life before brightness jitter, independently of opacity.
`ParticleBlend::Blended` uses alpha over. Fade smoothly over the first and
last 10% and 20% of life by default (zero disables either fade). Linearly
interpolate size multipliers and retain independent seeded fractional size
and brightness jitter from birth. Cull against maximum possible size.

`step_particle_pool(id, seconds, bursts)` queues one interval per pool until
finished. A second pending step fails. Omission pauses. Admit bursts in
slice order up to capacity less the previous live count, without backlog,
then advance births and survivors together. Drop centres outside the box
or at lifetime. Empty slices advance survivors. Advance the random sequence
by the requested count only on finish, including discarded overflow.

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

`Scene::update_effects` replaces all glow batches together. Each `GlowBatch`
contains a complete triangle list in submission order, an additive or blended
composition mode and optionally a registered glow shader with its parameter bytes.
The default is additive with no shader. Each vertex supplies render-frame position,
linear straight RGBA, UV, kind and metric soft distance. A tapered triangle applies
its profile before programmable shading. A line keeps its projected pixel width.
The scene retains the vertices, batch ranges, bounds and parameter values. An empty
list clears them. Invalid triangles, shader identities, parameter sizes or device
limits leave the previous submission intact. Moving the origin translates
positions, line endpoints and bounds.

`Scene::add_glow_shader` registers a validated module under a `GlowShaderId`.
`glow_shader_parameters_layout` reports its uniform layout.
`set_glow_shader_resources` replaces its registered inputs together. A submitted
batch keeps its shader live and the shader keeps its inputs live. Remove the shader
with `remove_glow_shader` once no batch names it.

`Scene::update_fog_fields` atomically replaces up to five textured boxes,
independent of ordinary volumes. Each `FogField` uses a `FogVolume` for
placement, size in metres, density scale, albedo and optional edge fade
(zero gives a hard edge), and a nonnegative linear RGB emission scale.
A registered filterable linear RGBA 3D texture supplies emission in RGB
and relative density in alpha. It stays in use even in a suspended view
until replaced or removed. In-place writes follow `shader_resource_written`.
A stale handle, incompatible texture, invalid box or excess count returns
`SceneError` and leaves the list unchanged. Origin shifts move the boxes.

The scene owns one optional [runtime light grid](gi-fog-and-sky.md#runtime-light-grid-d-211).
The game installs its placement with `Scene::set_light_grid`, packs changed
boxes off-thread with `PreparedLightRegion::new` and uploads them with
`Scene::write_light_cells`. Grid edits affect radiance within the changed
bounds and filter footprint. Whole-cell scrolls retain the overlap.
The game installs baked specular probes as a collection and recaptures
those probes when its static content changes. The dynamic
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

**Identities.** Adding content returns its identity: a typed value
(`ShaderId`, `MaterialId`, `ModelId`, `InstanceId`, `ScatterId`, `LightId`, `DecalImageId`,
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
the scene. An asset's own indices do not outlive that call. Material edits
and levels of detail name content by identity.
Every `Scene` operation that can fail returns the scene's typed error, never a
string or a boxed error. `Scene::set_shader_parameters` replaces a
material's shader parameter block, of its shader's `ShaderParams` size,
zeros when the material gains the shader: an edit under the rule below and
not a static edit, which uploads through the queue, records no bounds and
cuts no history. Its motion is measured from the block of the last
submitted frame, this frame's for a block that was in none, so a material
that gains or changes its shader, which gives it a new block, writes no
motion from its parameters in its first frame.

`asset::Material::outline` and `SurfaceMaterial::outline` default to `None`.
`Scene::add_asset` prepares outline geometry for the materials that request it.
`PreparedModel::with_material_outlines` requests it for the named materials of an
otherwise prepared model. Preparation preserves authored shading frames and generates
shared extrusion directions for coincident vertices of each mesh whose position
deformation agrees. The scene retains this capability across material edits. A material
with an outline requires it on every nonempty mesh and registered alternative it draws.
An incompatible replacement or activation returns `SceneError::MissingOutlineGeometry`
without changing the scene.

Ink is finite nonnegative linear RGB. Width is finite and positive in metres. Pixel
bounds are finite, nonnegative and ordered, with a positive maximum. Blended and
transmissive materials and materials with programmable vertex displacement cannot carry
an outline. A faded opaque instance omits its outline while it draws blended. Masked ink
respects the material’s cut-out coverage.

**Prepared geometry.** A model's geometry reaches `add_model` and
`set_model` prepared, a model at a time. `PreparedModel::new(meshes)` needs
no device and no scene and returns a `Send` value, so the game runs it on
whichever thread it chooses (S3D-1); SGL3D starts no thread. It does every
part of building a model that depends only on its meshes: it validates them
(indices name vertices, positions and both UV sets are finite, each UV set
spans a finite rectangle, normals are finite and not zero, a deformation
fits its vertices), records whether each has authored tangent frames,
builds each mesh's culling hierarchy and local-light caster clusters,
and packs the model's ray-source words (its
mesh records, section tables, vertices ([Vertex encoding](shared-contracts.md)),
indices, and a deforming model's influences and morph targets) and raster
geometry, addressed from zero, each mesh's vertex block starting at a
multiple of seven words, since a BLAS addresses its vertices in whole
28-byte strides ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)).
Preparation builds a separate, zero-based portable QBVH4 only for a rigid model
with `RayData::Enabled`. If any mesh deforms, portable rays skip the whole
model. Its ray-data capability still has to match the scene's.
`PreparedModel::with_shader_data` prepares alike, each mesh with the data
its material's shader reads per vertex, four `f32` a vertex, packed beside
its indices only where it is given ([Vertex encoding](shared-contracts.md));
`add_asset`'s meshes carry none. `add_model` and `set_model` then do only what needs the scene or
the device: check what the prepared model names against the scene (its
materials, an anisotropic material's need for tangents, a deforming model's
static instances) and the device's limits, place its shared geometry on a seven-word boundary in the ray source,
its optional BVH on a sixteen-word boundary in the ray instance buffer,
and its raster ranges in the geometry buffers ([Raster geometry](shared-contracts.md)), add
each range's start to the words that address it, and copy the result to the
queue; where the device traces rays in hardware, a model that does not
deform is then pending a BLAS, which the scene builds before a
hardware-traced frame. An operation consumes the prepared model; one that fails places
nothing in either address space and returns the scene's typed error. The game prepares again if
it wants another try. `add_asset` prepares the asset's meshes itself once
its materials have identities, as one model, and each of its instanced
meshes (`EXT_mesh_gpu_instancing`, S3D-2) as a model of its own with the
same materials, whose placements the game adds as instances. A prepared model is the only way geometry
enters the scene.

**Instances.** `InstanceState` is one plain struct with named fields: the
model, the pose, `visible` (the main camera draws it) and `capture_visible`
(the other views show it in shadows, ray hits and live probe refreshes.
Static instances also appear in baked specular probes). `add_instance` and `set_instance` take it
and reading an instance returns it; the scene's motion history is private. An
instance has one fixed mobility (D-261). Static and `MovingStructure`
placements contribute to dynamic diffuse GI when eligible for probe rays.
`Moving` placements only receive it. Both moving variants share draw batches,
motion, direct shadows, reflections and live captures.

- A **static** instance is expected to stay as it was added. Static shadow
  layers cache it and it writes no motion. Changing it in any way is a static edit.
- A **moving** instance is expected to be posed every frame. A view that
  shows it draws it every frame. It writes motion from its pose in the last
  submitted frame. It has no motion in a frame where that pose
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
content (`animation`), beside the rig it reads. At binding time
`Rig::node_index` resolves a node name to its index. For a given node,
`Rig::morph_index` resolves a target name to its index in the rig's
and pose's flat `morph_weights` arrays. Both lookups are exact and
case-sensitive. Missing or ambiguous names and invalid node indices
return `None`. Games can also bind explicit indices.
A `Pose` holds each node's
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
additive mode does. Both additive methods accept signed finite weights and
leave the pose untouched for non-finite weights. None of it holds time, weights or state between calls,
and none of it allocates once a pose's buffers have their size. Clocks,
state machines and selection of clip layers are the game's. `BoneMask`
scales blend and additive weights per node with an independent morph weight
(zero for subtree masks).

**Character motion (D-254, D-256, D-257, D-258, D-259, D-260).** Option E is the CPU character motion path
in content/animation. It uses the same Pose, IK and secondary motion as
clip playback and adds no stage, renderer state or GPU contract. A game
supplies one desired next world root and three future ground positions
and headings (12, 24 and 36 ticks from the last displayed tick), relative
to the same world as the actual root. The caller advances at 60 Hz,
resolves movement against gameplay constraints and may interpolate for
display. Interpolated poses never drive the search.

A shareable database holds ordered 60 Hz takes, ground root XZ and
continuous yaw, hip XYZ, two contacts and parent-local XYZW rotations
(hips in the moving yaw frame). Keep source order and f32 features and
roots. Derive remaining ticks per row from take lengths. Reject invalid
dimensions, nonfinite data, inconsistent take boundaries and a database
without a searchable frame at load. A binding maps the moving
root, joints, leg chains, knee bend axes and sole geometry to a single
rig. Use a unit rotation to map a shoe (+X across, +Z towards the toes)
into each ankle's local frame. Measure sole offsets in metres relative
to the ankle. Twists between the main joints retain their local pose.
Restore ankle orientation relative to its actual parent after IK.
The game supplies character-specific adjustments, motion assets and
retargeting choices. No character names or model-specific joint order
are built into the library.

The optional [offline compiler](../../scripts/motion_compiler/README.md)
reads a game-owned recipe, audits declared rights before clip loading,
and writes SGMM v1 locomotion and separate SGMT v1 actions with source
credits, provenance and decoded locomotion metrics. An SGMT action carries
the ordered frames, optional contacts and optional warp window for
`MotionTake`. No Python code or source downloads run during playback.

SGMM v1 is little-endian without padding. Write ASCII SGMM, u16 version 1
and positive joint count J, u32 row count N, positive take count T and
zero reserved word, 30 nonnegative f32 multipliers, T positive u32 lengths
summing to N, then N rows of 30 unweighted f32 features. Require finite
inputs and weighted features. Follow with blocks of 256 consecutive rows
across takes (last may be short). Each starts with f32 min/max pairs for
hip XYZ then XYZW per joint, fitted only to retained components (zero
pairs if unused). Per row write f32 X/Z/yaw, u16 hip XYZ, two UNORM16
contacts preserving both strict support comparisons, two bits per joint
for the omitted index (XYZW, low bits first, zero pad to byte), then
three u16 retained components per joint in order. Normalize, omit the
first largest absolute component and flip sign to make it positive.
Quantize linearly to nearest over each range (zero for constant), restore
the positive square root of one minus retained squared length and normalize.
Reject reversed ranges, malformed sizes, padding and squared lengths above
1.0. Decode only the displayed body and cut alignment into reusable
actor storage during playback.

Store distances in metres, angles in radians and rates per second.
For each horizon store X/Z displacement
and sine/cosine of relative yaw. Then store left ankle position and
velocity, right ankle position and velocity, and hip velocity (XYZ
triples). Positions are relative to the ground root. Rotate world
velocities into the current heading frame, retaining root travel.
Finish with pelvis Y and signed knee flexion rates from shortest
rotation differences projected onto the bound axes. Use heading space for
the pelvis, undoing any static parent rotation, and parent space for knees.

Multiply each feature at load and each query component at search time by
its multiplier in f32. Retain only weighted features in memory. Build 30D
boxes at load on searchable rows in 16-row leaves and 256-row parents.
Skip empty boxes and those
whose squared distance reaches the incumbent limit. Clamp the weighted
query into each box and use the same ordered f32 subtraction, square and
sum as row scoring. The result must equal exhaustive weighted search.

A `MotionTake` is a series of `MotionFrame` values with rotations in
binding order. Play it as an authored action or prepare grounded takes
with `MotionDatabase::bake` outside the tick. Return SGMM v1. Take selection,
root extraction, support annotation, retargeting and mirroring belong to
the game. Baking requires planar roots (Y=0)
and both support scores on every sample. Preserve take order and
boundaries. Compute ankle positions by FK on the authored pose without
grounding. Use centred world differences for linear velocity with
one-sided endpoints, preceding-sample differences for angular velocity
(zero first) and clamp each future target at the last sample. Gameplay
has no future pose, so live feedback keeps backward differences.

Fit feature weights over all searchable rows. Divide each group weight
by the mean of its component population standard deviations, using f64
statistics and zero for a constant group. Use 2.2 for trajectory with
an extra 1.25 on planar offsets, 1 for each ankle position triple, 0.7
for each ankle velocity triple, 1 for hip velocity and 0.4 for angular
rates. Compute features before quantizing bodies.

Each actor owns its cursor, steering, transition history, foot plants and
observations. On the first tick score against zero kinematics. Search
every eight ticks or at take exhaustion. Accumulate squared weighted
differences in source order over 12 future ground/facing components,
both ankle positions and velocities, hip velocity and signed pelvis yaw
and knee flexion rates. Use the actual root frame. Candidates need 36
remaining ticks and after startup exclude row distances below 18.
Prefer continuing at 0.83 times current cost minus 1.5 while at least
eight ticks remain. With stride or orientation adaptation, add a nonnegative
cost to cuts for disagreement in each foot's support at alignment and
three ticks later. For each score difference d, add 48 times the square
of max(0, |d| − 0.2). Skip a foot with no floor on its last solve.
If both feet have floor data, favor continuous support at walking pace.
Sample the higher contact score every three ticks through tick 12. Add
48 times the squared shortfall of the lowest such score below 0.65.
Fade this cost linearly from full at 0.9 m/s to zero at 1.2 m/s using
planar speed between the last two predicted targets. Continuation has
no cut cost. The 30D boxes remain lower bounds. Strict improvement wins
in database order. Never read across a take. At a switch the selected
row aligns with the last displayed tick and its successor supplies the
new sample. Seed critically damped translation and shortest-axis
rotation offsets from the two previous blended bodies and this incoming
pair. Fit the offsets at ticks
zero and one to continue outgoing motion, then evaluate at integer ages
starting at one with rate 0.32 per tick. No second smoothing pass.

An actor may bind a shared `MotionTransitionModel` using
`CharacterAnimator::with_transition_model`. SGTN v2 replaces the v1
locomotion-only model and moves ownership from the database to the actor.
Fit missing intervals across the complete rig from separate recorded
takes and retargeted actions. Hold out disjoint intervals or entire clips
with their mirrors. With a verified target rig, fit supporting sole positions
and displacements across each gap. Omit displacement across a change of
pivot or contact. Evaluate the reconstructed points with full forward
kinematics. Validate the model layout, column count and leg binding.
Use the last two actual pre-layer, pre-IK outputs and last support scores
even after a cancellation, posture swap or interruption. On any cut
(including action entry, exit and replacement), infer once for the hip
translation and every rotation in binding order. Work in a quaternion
chart relative to each outgoing joint. Continue its angular velocity on
tick one, join the incoming sample and velocity on the final two ticks
and bound learned deviations between them. Preserve the intervening
authored action arc in proportion to how closely the channel already
matches the incoming pose and velocity. Use up to twelve ticks, limited
by the remaining take. With fewer than five ticks or without weights use
the ordinary two-sample blend. Keep root deltas, contacts, gameplay timing,
layers, IK and observations on their original clock. Discard stale curves
on reset. Allocate scratch at bind time on both native and wasm32.

Steering proposes world movement from captured local displacement and
the next target (62/38, velocity and turn response 0.29). A game may
resolve that proposal before grounding and observation. Rolling support
uses the prior lowest material point, contact hysteresis (0.65/0.32),
three-frame anticipation bounded to the take, softened reach and the
source ankle orientation. Skipping grounding for a tick releases both
anchors. Read back the solved ankles and joint rates
and the world hip from the blended sample after posing. Keep this feedback
separate from the pre-IK transition history. Reset on discontinuities.
Reuse storage across ticks including cuts on native and wasm32.

One `CharacterAnimator::tick` owns an entire character update. Sample
one source, apply the two-sample transition and restore the base pose.
Let the game resolve the proposed displacement once. Apply body layers,
rolling support at each supported foot and world-space hand targets.
Each hand is optional. Ignore a rejected two-bone solve without changing
the pose or interrupting the other hand, presentation or action playback.
Nonpositive or nonfinite weights have no effect. Finite weights above one
give a full grip. Failed grounding still fails the tick.
Run presentation (including secondary motion) before observing the solved
pose. Only the completed pose is exposed to rendering. Hooks run inside
the tick and cannot call individual matching, grounding or observation
passes. The game owns the simulation clock and may supply a recorded
trajectory or predict it from planar velocity and facing.

Two optional, game-held 60 Hz helpers use fixed storage on both platforms.
`MotionIntent` predicts from a normalized world XZ direction and speed in
metres per second. Ease off for sharp turns unless strafing with independent
yaw. Predict the braking and exit travel of a sharp turn at a heading
rate suited to captured pivots. Smooth velocity, brake faster on release
and retain heading at rest.
Invalid direction or speed requests a stop. Ignore invalid yaw overrides.
`MotionLean` takes successive resolved roots and springs toward a bounded
local pitch and bank from acceleration and shortest-arc yaw rate. The first
pair seeds velocity without a jolt. Apply weighted local rotations in
`layers` before contact solving. Ignore missing nodes and nonpositive or
nonfinite weights, and cap weights at one. Reset both on discontinuities.
Recorded targets and authored layers remain under game control.

Use a separate compatible database for a posture with distinct eligible
takes. A change forces a fresh search without losing history. A full-body
action consists of 60 Hz samples in binding order with a root, hip,
rotations and optional foot support. On entry or interruption, align the
selected sample with the preceding tick and continue with its successor.
`play_from` selects any alignment with at least one successor, retaining
original indices for warp windows, contact lookahead and completion.
`play` selects zero. A cold start displays the alignment itself without
displacement or warp. Apply XYZ and yaw deltas relative to the resolved
root. Unsupported phases release anchors and skip floor probes. On completion or
cancellation, resume the bound locomotion source immediately, free of the
old row bias, retaining the outgoing pre-IK pair and actual planar root
velocity. A teleport discards both histories. A game can sample ordinary
clips into separate poses for masked or additive layers. No second
locomotion controller, transition clock or game-specific asset in the
published crate.

Generated locomotion is an alternative source inside the same tick.
Bind a prepared biped to one compatible rig. Check named chains, rest
frames, dimensions and shoe geometry. Order the 22 channels by role
(hips through head, left then right shoulder through hand, left then
right thigh through toes) before training. Share immutable CPU weights,
keep history and scratch per actor. Require no search database. Predict
six ticks at a time with alignment and three contact lookahead ticks.
Refills use the same cut blending but never emit action events. Preserve
support and resolved momentum at action exit. Reset on discontinuities.
A game may plan full-body steps, pivots and flight on its terrain, layer
posture and reach, or decode an action into an ordinary take. The game
selects actions, interruptions, equipment, targets and timing. Keep
training, source rights, inputs and derived assets outside the crate.

A caller can delegate ordinary handoffs to a per-actor biped controller.
Consume movement, crouch and edge-triggered requests at 60 Hz. Buffer one
recent request, honor protected frames, release a jump on supported landing,
and resume from actual travel. Resolve terrain through the caller. Use one
animator tick. Clear queued intent, motion and layer histories on teleport.
Allow custom control loops to reuse the buffer, exit, posture and carry solves.
Apply idle offsets, swing, balance and reach before leg grounding. Anticipate
stairs on the free foot. Stabilize head motion in the body frame and solve
held items after contact, respecting handedness, socket orientation and
clearance against the moving leg. Equipment and rig geometry come from the
caller. The game still owns input mapping, action selection and collisions.

SGBP v2 keeps one ordered list of unique action names. Group these into
independent decoders with up to three actions each, evaluate only the selected
one. Store timing, optional root paths, grip convention and supervised detail
channels with their action. Never apply unsupervised channels. Retain per-source
provenance and training records. Rebuild v1 packages offline.

An action can specify one `MotionWarpWindow` with start < end < sample count.
Reject windowed takes when baking. For start < frame ≤ end, ask
`CharacterHooks::warp_target` for a world root before resolution. Project
the authored endpoint from the previous resolved root and distribute
the remaining position and shortest heading error by remaining smoothstep
weight. Compensate for rotation of the unplayed displacement. Preserve
continuous yaw. Missing or nonfinite targets leave the authored delta
unchanged. Collision resolution has final authority even at the endpoint.

`CharacterAnimator::set_adaptation` takes four independent strengths in
[0,1] (default off, clamp finite values, disable nonfinite values).
After layers, stride and orientation adjust swing offsets about the leg
root by bounded differences between authored and resolved planar travel
smoothed in heading space. Leave held anchors out of swing warping.
Ease travel corrections into each swing as that foot unloads, including
the first stride after flight. With orientation enabled, limit the initial
displacement away from a moving pivot on release. Before an airborne
action interval, spread residual unlocked offsets over the remaining
supported ticks. Ease out pelvis settling once both feet release.
Orientation shifts the horizontal reach limit from a 20 cm circle at the
free ankle toward 70% of usable leg length around the hip. Preserve at
least the authored horizontal extension. With orientation enabled, keep
the two legs on their respective sides of the pelvis while passing,
using shoe dimensions to reserve clearance and preferring the more
strongly supported foot. Apply the adjustment before clearance and
guide knee bend away from the opposite leg. Maintain a loaded shoe's
heading into an action, releasing the bounded twist as the foot lifts.
Ease changes to the sole normal while the current and anticipated
contacts both indicate a loaded foot.
In flight, limit shoe guidance to the ankle displacement needed for leg
separation so a small correction preserves the recorded bend plane.
Retain at least the authored airborne extension when applying reach limits
so turning on knee guidance alone does not shorten the leg.
As travel stops with both feet planted, ease the displayed pelvis back between the
ankles without moving their anchors or the gameplay root. Gather both goals
before moving either leg. Smooth shoe tilt on continuous slopes while
retaining authored roll. Measure clearance and rolling support against
the current plane. Terrain adaptation refines this clearance with point
heights under the transformed heel, ball and toe, including both lateral
edges. Pivot at the contacting edge when only it rests on a ledge.
Ignore missing probes. Recheck the sole if soft reach shifts the ankle.
Probe across the shoe width in the direction of travel up to two shoe
lengths past the projected toe. Reduce anticipation as the foot passes
the hip, rises or approaches contact. Limit changes in terrain offset during
unloading and swing so a transient gap cannot pull a boot down. Keep
direct sole clearance and loaded step descent immediate. With
adaptation enabled, bias the knee bend toward the front of the shoe and soften
extension. Terrain smoothly lowers the pelvis once for the greater bounded
reach deficit, including room for knee flexion. Floor hooks can receive
multiple world samples per foot. Unsupported frames release plants, travel
filters and settling without floor queries. Solve each supported leg once,
restoring the ankle through its actual parent. Keep the blended hip in
the step and feedback. Reset clears playback and adaptation history,
retaining strengths.

Before secondary motion, games can use a reusable
`IkWorkspace` to query asset-space node transforms, solve a two-bone limb
toward a point and pole with a reach limit, or distribute a look target
over a parent-first chain with local yaw and pitch limits in radians.
Limb IK rejects singular or non-uniform scales along the tip's path to the
rig root without changing the pose. Look-at weights the limited yaw and pitch
separately before composition and chooses positive yaw directly behind.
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
game either compiles authored `VRMC_springBone` 1.0 descriptors from
`Rig::springs` (`SpringBones::from_rig`, accepting optional `Sheet`s over
authored spring indices; empty input produces an inert solver) or names manual
uniform chains (`Chain`, with optional `max_angle`) and sphere/capsule/plane
colliders (`SpringBones::new`), both compiling into one solver representation.
Each frame the game calls `SpringBones::step` (uniform force) or
`SpringBones::step_with` (sampling `force(chain_index, animated_world_root_position)`
once per active chain per fixed tick in authored index order before
depth-ordered solving) or `step_with_bones` (sampling each simulated tail's
world position, Verlet velocity and fraction along the chain per tick) with
its sampled pose, the instance's world matrix and `dt`; the step turns each chain's simulated nodes in that pose and changes
nothing else, allocating nothing once constructed. It ports Godot 8f2e46b's
`SpringBoneSimulator3D` (VRM's spring bone): a Verlet tail per simulated bone,
drawn back to its animated direction (composing skipped intermediate nodes
while leaving their animated rotations untouched), pulled by per-joint gravity
and external force, held at its length in the pose, clamped within optional
cone `max_angle` (`0..=π`, `0` locked, `π` unrestricted) around its
parent-transformed animated direction, and kept outside its effective
colliders (all colliders for `new`, deduplicated collider-group colliders in
authored order for `from_rig`, or none when a spring names no groups). Where
restoring length would put a tail back inside a collider, the tail moves onto
the circle where the bone's reach meets the collider's surface (D-100); when
`max_angle` is set, each bounded round alternates collision and cone
projection and ends on the cone so bone length and `max_angle` take precedence
over a conflicting collider (D-248). When a spring names a `center` node (its
first joint or an ancestor outside other springs' joint paths), both Verlet
tail samples live in that centre node's animated space (sampled before spring
rotations), mapping into world space for integration, constraints and sheet
rounds and back afterwards, and `reset()` clears both world-space and
centre-space history (D-248). Non-finite world matrices, non-finite sampled
forces, singular centre transforms, or non-finite intermediates reset motion
and leave the supplied `Pose` untouched. Bones shorter than a collider is wide
follow its surface; a longer bone's middle cuts through it, and a tail moving
further than a collider's width in one step can pass it. It steps at a fixed
rate with a capped number of steps a call and writes the pose between its last
two states through the same collider and cone pass, so motion does not depend
on frame rate (D-100). Lengths (bone offsets, `tip`, radii) scale with their
nodes and instance (D-100). It is presentation: it holds no authority, a
server does not run it, and the renderer sees only the pose. Side-by-side
chains can be tied into a sheet (`Sheet`, open for a cape or closed for a
skirt): each fixed step runs a fixed number of rounds restoring link lengths,
colliding each link segment against the intersection of its two endpoint
chains' effective collider sets (D-248), and restoring each sheet chain root
to tip through length, cone (recomputing parent-transformed animated axes) and
tail colliders (D-100). By default the links form a Chebyshev net. Sheets may add
both diagonals per cell to resist shear and scale each distance correction
by stiffness (0 to 1, default 1). There is no self-collision. Plane normals
point into the allowed half-space and transform by inverse transpose.
Manual planes accept any finite nonzero normal. A tail projected opposite
its animated direction turns the bone by a half-turn, including between ticks.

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
Changing the effective packed toon response, including enabling or disabling it,
marks the submitted opaque and masked mesh bounds that used that material. An
equivalent write marks nothing. A toon-only change alters no coverage, caster
geometry or dynamic GI transport.
Base RGB, emission and unlit mode edits also invalidate the submitted
bounds of the meshes using that material (D-218). They share the same
budget as departures. Hiding, removal and emptying a model keep only the vacated meshes'
bounds, poses and groups for the same frame window (D-217), with their
own 1024-draw budget and one full-view mark on overflow. Geometry is freed
immediately. Past 1024 footprint draws (one a marked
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
what it edits in the new frame. It is an edit under the rule above and not a static edit: it records no bounds,
makes no local-light shadow cache stale, writes no motion and cuts no history
(directional shadow cascade depth reuse keys on the scene's `origin_revision`,
which every nonzero `move_origin` advances, so translated `f32` poses never
reuse pre-move cascade depth). The scene translates every position and transform it
retains, CPU state and GPU mirror alike, and uploads them as an edit does:
each instance's pose and the pose its motion is measured from, its bounds
and the culling hierarchy, the object records, the ray source's instances
and whatever is built over them (the instance BVHs, and the hardware
path's TLAS at its next build), lights, decals, planar reflectors' planes, fog volumes, transient
geometry, the installed probes with their grid, `LightGrid::origin`, the dynamic GI
volume's origin and pending static and local GI edit bounds. The light grid's
texels stay in place when the render origin moves.
A move that would carry any of them past `f32`'s range fails with
`InvalidOrigin` before anything changes: each owner checks what its move
translates, with the move's own arithmetic.
Geometry, deformed vertices and joint matrices are model-local, and an
instance's shader data is the game's, which anchors an effect where the
game puts it. The scene leaves those values alone. A specular probe's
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
