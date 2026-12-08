# SGL3D architecture

SGL3D follows the internal design established on 2026-09-30
([D-18](decisions.md), roadmap 23). The structural migration is implemented;
every change is held to the [rules](#rules) below.
[SGL3D](sgl3d.md) owns the consumer contract, rendering rules and roadmap;
this spec owns the shape of the code.

## Shape

Games use three objects.

- **`Scene`** is retained content: geometry, materials, shaders, textures, instances,
  lights, decals, environments, planar reflectors, baked lighting, probes, the irradiance
  volume and the dynamic GI volumes' placements, with stable identities
  ([Scene content](#scene-content)). It holds the CPU state and the GPU buffers
  that mirror it, and nothing that depends on a camera, an output size or a
  quality setting, with one exception: the hardware path's acceleration
  structures, which the renderer asks it to build for a frame, follow
  `Settings::hardware_ray_tracing` and the camera's distance orders their
  builds ([Hardware ray tracing](#designs-that-span-stages)).
- **`Renderer`** is what every view of a scene shares: the geometry pipelines and the bind group layouts, the mip chain stage, the deform stage, the dynamic GI stage with its probes, the probe prefilter's programs, the device's ray-query form, and the frame boundary. It reads the `Scene` and does not change its content; the mip chains it builds are the levels the scene's decoded images imply ([Material mip chains](#designs-that-span-stages)).
- **`View`** is one camera's frame: its targets and sizes, its stages with their state, group 0's bindings, and every history kept in screen space or fit to a camera. A game creates one for each image of the scene it draws (a window, each half of a split screen, an inset, a rear view, an editor's viewports, a capture beside the main one, the picture on an in-world screen), sizes it with `View::resize` and drops it when it is done; nothing else holds it. It draws into a texture of the game's or into a render texture of the scene (`ViewOutput`). For each planar reflector it shows, it owns a reflected view, a `View` of its own that the renderer makes, renders and drops with it ([Frame](#frame), "Planar reflections").

One `Renderer::render(scene, views)` is one frame of the scene: the scene's own frame work once, then each listed view, in the frame's order ([Frame](#frame), "Render textures"), into the game's encoder. `Renderer::finish_frame(scene)` commits a submitted frame: the `Scene` its record of what the frame drew, the `Renderer` its dynamic GI, and each view the frame rendered its histories (S3D-4). One `render` lists every view of a frame: two renderers drawing one scene in the same frame is not a supported way to draw several views, since the second `render` supersedes the first's frame attempt, so the first renderer's `finish_frame` commits nothing and its views reset every frame (F-12). A renderer shows one scene at a time: another scene specialises its pipelines again and restarts its dynamic GI, so a game that shows two scenes at once holds a renderer for each. Following Filament, whose `View` owns its frame history while views share a scene, and Wicked Engine, where one render path of several updates the scene.

`Renderer::compile(scene, views)` readies, ahead of that frame, the shaders and pipelines `render` would create for the same arguments, each view resized first as before `render`, and those the first refresh of each of the scene's live probes would create (`Renderer::refresh_specular_probe`, [D-90](decisions.md)). One call is one **planning pass**: the frame's own code path, encoded into an encoder of its own that is dropped, so none of the frame's commands is submitted; it is a render that is not finished (history register F-3), and what a frame uploads or submits for the scene itself (its buffers' writes, its ray instances) the pass does too. What a frame needs is found by the code that draws it; there is no second list of variants, and a stage added to the stage order is covered by being in it. In a planning pass a program held in a `Compiled` slot (`view::compile`) is not created where it is missing: the pass queues a compile job for it, leaves the commands that would use it out, and keeps every value it hands other stages, so the rest of the frame asks for exactly what it would have. Where the scene holds live probes, the pass then runs a **planning capture** for each: a refresh's own code (`encode_capture`) through the primary view, with its input and settings, at the probe's centre now and leaving out its hidden groups, all six faces, into the same dropped encoder, and a request for the probe prefilter's programs. It fills capture views, a shadow-record copy and a face target of its own, made for the call and dropped, and changes none of what a refresh keeps (its staging, the refresh in flight and its latched centre, its views' buffers, its copy of the shadow records); the planning frame before it is the view's last prepared frame, as any planning pass is, whose local-light shadow records a refresh copies. A scene without live probes has none. `compile` returns the jobs queued (`CompileJob`: on native the game runs them on threads of its choosing; in the browser each starts the browser's asynchronous creation and returns; the Program compilation contract), how many programs it waits for (one for each job not finished), and the failures of jobs since the last call; while jobs it returned are neither finished nor dropped it runs no pass and only reports them. A pass that finds nothing missing ran the whole frame with every program present, which is the statement that `render` with those arguments creates none, nor does a live probe's refresh through the primary view from where the probe is (one from elsewhere that first shows a material creates its variant, as a frame does whose camera first sees one); a program whose job failed is the exception, reported once and created in place by the frame that draws it. Every shader module and pipeline a frame's stages create is held in a slot (AR-13), so a planning pass creates none on the thread that calls it, and neither does the frame that follows a pass that found nothing missing: all of it compiles in the jobs, in parallel where the game runs them on several threads. The exception is FSR, whose upscaler (`sp-fidelity`) creates its own pipelines inside the port, on the calling thread: its passes' where `View::new` or `View::resize` builds its context (FSR selected, its version changed, or the view's scene size changed), and a few helper pipelines (its clears and packed-texture transfers) where that context first dispatches, the first frame after each such `View::new` or `View::resize`, since a planning pass does not dispatch FSR (history register U-2). A `View` is not `Send` (its FSR context) and will not be made so ([D-92](decisions.md)), so the pass itself runs on the thread that renders the view; it creates nothing there. `render` never waits on `compile`: a slot whose job has not started runs it in place, and on native one a thread is compiling waits for that result, so a frame and a job never compile the same program; in the browser, where a frame cannot wait, it creates the program again in place and the job's result is dropped. A program a stage first uses only once the view has a finished frame (motion blur) is asked for by the pass that plans the frame before it, so the frames after the first create none either. A stage whose programs are missing leaves its commands out of a pass, so a program only its result leads to is asked for by a later pass: `pending` may rise between calls, and only 0 says the frame is ready. `compile` is called between frames, after `finish_frame`: it supersedes a render not yet finished, as a second `render` does, and its uploads are a frame's. Following three.js r187's `Renderer.compileAsync`, which runs its render path for a scene and camera with pipeline creation deferred, and Bevy's `PipelineCache`, which queues a pipeline and compiles it off the render thread; where they leave a draw out until its pipeline is ready, a frame here creates it in place, so drawing without `compile` is unchanged (D-71, D-86, D-89).

The crate is six layers. Each may use the layers before it and none after it.

1. **content**: CPU data and loading: meshes, materials, images, light and
   probe descriptions, glTF and KTX2. No wgpu.
2. **shading**: the shared WGSL library and the Rust layouts that mirror it,
   the programs that rasterise scene geometry (the geometry and caster
   programs, `shading::programs`), which the scene validates a game's
   shader in and the view creates its pipelines from, and that validation
   ([Shader contract](#shared-contracts)).
3. **scene**: `Scene`, its GPU buffers, change tracking, the ray-query
   structures built from its geometry (the portable BVHs and, where the
   device traces rays in hardware, its acceleration structures), and the
   geometry it takes prepared (`PreparedModel`), which needs neither the
   scene nor a device.
4. **view**: a camera with its matrices, jitter and history, and what it sees
   (the types `Renderer` and `View` lend their stages):
   culled draw lists and clusters. The main camera, every shadow
   cascade and local-light shadow face, and every probe-capture face are
   views built by the same code. Clusters list the lights and decals that
   reach each part of a view. The types stages
   share live here: those for drawing scene geometry, and what the renderer
   lends them (the frame context, the effective configuration, sizes and shared
   targets, group 0's bindings, and a port's context that two stages share),
   the geometry pipeline cache among them, with each shader's modules.
5. **stages**: one module per rendering feature.
6. **renderer**: `Renderer` and `View`. It selects and orders the stages from
   the effective configuration, owns what they share, and signals history
   resets.

The SGL effects library (`sgl-post-fx`) and the external AMD ports
(`sp-fidelity` and `sp-fidelity-wgpu`, with versions in the workspace manifest) are separate crates
that know nothing of SGL3D. Adapters live
in SGL3D, in the stage that uses the library, or in `view` when two stages
share its context. `sgl-post-fx` owns its GPU effects and evolves for SGL3D
under RD-2; DiligentFX is its provenance, not a conformance contract.

### FSR upscaler selection

The antialiasing stage owns one FSR adapter and one active FSR3 SDK context per
view, selected by `Antialiasing::Fsr3`; it is mutually exclusive with TAA, SMAA
and Off. `FsrQuality` and `fsr_quality` select its render size. FSR3 does not
sharpen: post sharpens an FSR frame as it does any other (Frame item 15).
Presets keep their existing TAA/SMAA choices. The adapter owns FSR3 dispatch
and its three shared scratch textures; the renderer only orders the existing
stage. Masks, exposure, jitter, history, completion and fallback have one owner
and one path. A failure is remembered for the view's life.
`graphics_device::fsr_features` requests the port's features for the first of
its resource sets the adapter has: the SDK's own, as native adapters do; the
SDK's formats with buffer atomics, which a browser with `texture-formats-tier2`
grants through `sgl-webgpu`; and the core set (core storage formats, buffer
atomics), which any browser can grant. Which runs is the port backend's choice
from the device's features; the stage is the same, and each pass writes what
the SDK's formats would for the permutation it runs (the reduced sets report no
wave lanes, so they take AMD's permutations for hardware without 64-wide waves;
[D-82](decisions.md)). `View::fsr_error` describes the selection from the last
`View::resize`: a device without the core set's feature or FSR3's six storage
textures a stage falls back to TAA. FSR3 here means FSR3.1 upscaling only: FSR
frame generation is unsupported. The consumer owns surface acquisition,
UI composition, queue submission and presentation for native and browser alike.
`View::output_encodes_srgb` exposes the post stage's selected transfer for
consumer UI composition; the transfer-selection formula stays in `post::Output`.

## Scene content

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

| Kind | What it is | What `set_…` replaces |
| --- | --- | --- |
| Shader | A game's WGSL module (`ShaderSource`): `struct ShaderParams`, `material_vertex` and `material_surface` over the contract's structs, validated when it is added ([Shader contract](#shared-contracts)), which materials name (`SurfaceMaterial::shader`, with the farthest its vertex function moves a vertex), set through `Scene::set_material` once a material is added: an authored material (`asset::Material`) has none, so games that build one are unchanged. It cannot be removed while a material names it. | Nothing: a shader is replaced by removing it and adding another. |
| HDR effect | A game's WGSL module (`ShaderSource`): `struct EffectParams` and `hdr_effect` over the [HDR effect contract](#shared-contracts), validated when it is added (`Scene::add_hdr_effect`), which a view's frame applies to its resolved HDR frame with its parameters for that frame (`FrameInput::hdr_effect`, made by `Scene::hdr_effect`, which checks their size against `EffectParams`'s layout, `Scene::hdr_effect_parameters_layout`). Removing it (`Scene::remove_hdr_effect`) leaves frames that still name it applying none, and each view drops its pipeline at its next frame. | Nothing: an effect is replaced by removing it and adding another. |
| Selection | Instances a view outlines (`Scene::add_selection`), each once, which a view's frame names with the outline's width and colours (`FrameInput::outline`, Frame item 16); an instance removed later is no longer outlined. | Its instances (`set_selection`). |
| Material | Surface values and the textures they sample. Materials added together share their textures; a texture lives as long as a material that uses it. An image is decoded RGBA8, whose mip chain the GPU builds before any draw samples it ([Material mip chains](#designs-that-span-stages)), an immutable caller-prepared RGBA8 colour/data mip pair, or a block-compressed BC7, ETC2 RGBA8 or ASTC 4×4 chain, the last two uploaded as stored, or, in the browser, an image the browser decoded (`Image::Browser`), copied into its texture on the GPU, whose level 0 the scene copies into the ray source on the GPU; it has no CPU texels, so decals refuse it; one texture serves a channel that samples it as sRGB colour and one that samples it as data. ETC2/ASTC images need a caller-prepared RGBA8 level-zero companion only at ray-enabled material or decal uploads; raster-only material scenes may omit it. BC7 rays retain their compressed blocks. Missing required companions fail before retained mutation. Content validates dimensions and byte budgets without depending on wgpu; the scene checks the matching compression feature before mutating content. Each map is a slot (`asset::MaterialTexture`): its image and the sampler state it is sampled with (`asset::Sampler`: magnification, minification and mipmap filters, the last none for glTF's non-mipmapped minification, and U and V wrapping), as glTF samples each texture ([Material samplers](#designs-that-span-stages)), and the UV set it samples and the transform it samples it through (`asset::UvSet`, `asset::UvTransform`; [Material map coordinates](#designs-that-span-stages)). | Its values. |
| Model | Geometry: an ordered list of meshes, each with vertices, indices, one material and what deforms it: a skin (each vertex's joint influences), morph targets, both or neither. A model with a deforming mesh deforms. Where the device traces rays in hardware, a model that does not deform also owns a BLAS over its meshes, built before the first hardware-traced frame that needs it, and a deforming instance one over its deformed positions, built again in every frame that deforms it ([Hardware ray tracing](#designs-that-span-stages)). | Its whole geometry, with any vertex and index counts, none included; its BLAS is built again. |
| Instance | A model placed in the world: an `InstanceState`, and whether it is static or moving, chosen when it is added; an instance of a deforming model also has its deformation, its joint matrices and morph weights. It may have a material override (`MaterialOverride`: a tint, an alpha and added emission over the materials its model draws with), its own alone ([Scene records](#shared-contracts)). | Its state; its deformation (`set_instance_deformation`); its material override (`set_instance_material_override`). |
| Light | A point, spot or rectangle light: position, shape (a spot's direction and cone, a rectangle's facing, width axis and size), colour, intensity, range, whether it is baked, its specular scale, whether it casts a shadow and, for a spot, the decal image it projects (its cookie) with the direction of the image's top. | Its description. |
| Decal image | An image decals and spot lights' cookies project, kept as texels (a compressed image's level 0 decoded). The scene packs the images its decals and cookied lights use, in the colour space each samples (a cookie as colour), into one atlas: a decal or light that brings one in that the atlas lacks places a new layout, and the next frame's prepare, or a probe capture, packs and uploads it once. It cannot be removed while a decal or light uses it. | Nothing. |
| Decal | A box that projects images onto the lit surfaces inside it: its position, orientation and size, a base colour image, optional normal and metallic-roughness images, a colour, how much of the base colour it replaces, and its fades. | Its description. |
| Environment | An environment map. The frame input names a map, a procedural sky or nothing (`FrameEnvironment`); with nothing, or an ended identity, no environment lights or shows. | Nothing. |
| Planar reflector | A plane that mirrors the scene: a point on it and its normal, toward the reflecting side (`PlanarReflector`). An opaque or masked material names it (`SurfaceMaterial::planar_reflector`), set through `Scene::set_material` as a shader is, and its surfaces, which lie in the plane, then show the scene mirrored in it ([Frame](#frame), "Planar reflections"). The scene holds no texture for it: each view that shows it renders its own picture. It cannot be removed while a material names it. | Its plane. |
| Render texture | A picture a view of the scene draws on the GPU for materials to sample: its size in texels (`RenderTexture`). The scene owns the texture, of `RenderTexture::format` with one level, black until a view draws into it. A view listed with `ViewOutput::RenderTexture` draws its frame into it ([Frame](#frame), "Render textures"), and a material names it as its emission map (`SurfaceMaterial::emission_render_texture`), set through `Scene::set_material` as a shader is. It cannot be removed while a material names it. | Its size: a new texture, black until a view draws into it. |
| Sprite batch | Textured world-space quads drawn as one instanced draw (`SpriteBatch`): the image it samples (`SpriteImageId`, added with `Scene::add_sprite_image`, uploaded once as sRGB colour with its mips, which cannot be removed while a batch names it) with its sampler state (`asset::Sampler`), its facing (`SpriteFacing::Camera`, in the view's image plane; `Axis`, upright along a world axis and turned about it to face the view), its blending (`Blended`, or `Masked` with a cutoff) and its sizing (`World` in metres, or `Fixed`, the size at 1 m of view depth at every depth), and its sprites (`Sprite`: the pivot's world position, width and height, the pivot in the quad, a rotation about it, an image region and a linear tint), set apart (`Scene::set_sprites`). Unlit, fogged where each lies, casting no shadow; probe captures do not draw it. An edit of its sprites writes a buffer that neither the last submitted frame nor a frame rendered and not yet finished drew (two buffers, a third only for an edit between a frame's submission and its `finish_frame`), so the last submitted frame's sprites stay for the temporal masks (Frame item 9); a removed or restyled masked batch's drawn sprites stay for them likewise, until a frame begun after the edit is finished. A scene or batch without sprites holds no buffer for them. | Its look (`set_sprite_batch`); its sprites (`set_sprites`), uploaded whole, identical sprites uploading nothing. |
| Live specular probe | A specular probe the renderer captures and refreshes on the GPU during play: its placement (`LiveSpecularProbe`: capture centre, rigid `world_to_local`, influence box, blend, optional proxy), its face size and the visibility groups its faces leave out. The scene owns its cube in the probe collection's cube array, beside the baked probes', and whether it holds a published cube. Until its first publication it weighs nothing. At most 16, all of one face size, which the baked probes share. | Its placement, written in place; its cube, by `Renderer::refresh_specular_probe`. |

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
texture limits. A scene holds up to `DYNAMIC_GI_MAX_CASCADES` (4), its
cascades, the finest first: their longest spacings never fall along the
slice, and one a coarser volume follows has at least five probes on each
axis, or the typed error refuses them. A game that installs none pays
nothing for it. The scene keeps the lattice each volume was installed on,
its spacing and counts: installing a volume of the same spacing and counts
again, at any origin and whichever place it has in the slice, is that
volume moved. Its probes lie at the lattice's point nearest the origin
given, within half a spacing on each axis (RTXGI's scroll anchor), so the
move scrolls it by whole spacings, the probes that stay keeping their
state and the ones that enter starting afresh, as RTXGI's infinite
scrolling volume keeps its probes; and the scene keeps the origin given,
about which the volume's share fades to the next cascade, and gives it
back (`Scene::dynamic_gi_volumes`). Another spacing or count is another
lattice, whose probes all start afresh while the other volumes keep theirs
([Dynamic diffuse GI](#designs-that-span-stages), [D-166](decisions.md)).

The irradiance volume is game-authored diffuse light the game keeps up by
regions ([Irradiance volume](#designs-that-span-stages)). Its placement
(`IrradianceVolume`: its origin, the least corner of its first cell; its
cell size on each axis, in metres; and its cell counts, at least one on each
axis) is installed whole (`Scene::set_irradiance_volume`; `None` removes
it), and refused with the typed error when its texture, Bevy's layout of the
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
geometry, [Prepared geometry](#scene-content))
validates and packs the cells' faces without a device on whichever thread
the game chooses, and the write only copies them to the queue, so a
relight's packing stays off the render-critical thread. A cell the game has not written reads as the frame's
ambient whole with no light of its own: where a receiver's fallback is the
frame's ambient nothing changes, and where the dynamic GI volume or an
ambient cube would light it the volume covers them with that ambient, since
authored light wins across its extent and a game that wants the dynamic GI
volume or its cubes in a region leaves that region uncovered.
The scene keeps the lattice the volume was installed on: installing it again
with the same cell size and counts moves its origin by the whole number of
cells nearest the move and scrolls it, the cells that stay keeping their
content at their new texels and the ones that enter reading as the fallback
until written, as RTXGI's infinite scrolling volume keeps its probes and
Godot's SDFGI scrolls its cascades; a residual beyond a small
tolerance of the cell size, or another cell size or count, is another
placement, whose cells all read as the fallback. A region write is an edit
under the rule below and not a static edit: it records no bounds, makes no
cache stale and cuts no history; a specular probe capture that showed the
old light is the game's to capture again, as any bake.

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
instance or as a level of detail; a decal image by a decal; a render texture or a planar reflector by a material; a sprite image by a sprite batch) cannot be removed, and a model used as a level of detail cannot be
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
mesh records, each mesh's chart table, vertices ([Vertex encoding](#shared-contracts)),
indices and BVH, and a deforming model's influences and morph targets) and raster
geometry, addressed from zero, each mesh's vertex block starting at a
whole number of eight words, since a BLAS addresses its vertices in whole
32-byte strides ([Hardware ray tracing](#designs-that-span-stages)).
`PreparedModel::with_shader_data` prepares alike, each mesh with the data
its material's shader reads per vertex, four `f32` a vertex, packed beside
its indices only where it is given ([Vertex encoding](#shared-contracts));
`add_asset`'s meshes carry none. `add_model` and `set_model` then do only what needs the scene or
the device: check what the prepared model names against the scene (its
materials, an anisotropic material's need for tangents, a deforming model's
static instances) and the device's limits, place its ranges in the ray
source (a model's range at an eight-word boundary, so its vertex blocks
keep theirs) and the geometry buffers ([Raster geometry](#shared-contracts)), add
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
([Irradiance volume](#designs-that-span-stages)): a pure `Send` value built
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
footprint (`scene::footprints`, the history register's M-23, [D-157](decisions.md)):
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
([Hardware ray tracing](#designs-that-span-stages)).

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
moves, which the frame's history carries ([History](#shared-contracts)) and
the cascades snap about ([Shadows](#designs-that-span-stages)). When and
where the origin moves is the game's, like any content, and nothing about it
is a setting (S3D-6); a game that never moves it pays nothing: no pose or
input gains a field, and a frame compares two values.

## Frame

One frame, as the game sees it: edit the `Scene`; `View::resize(output size, scale, settings)` for each view, which does nothing unless they changed; `Renderer::render(scene, views)` into the game's encoder, each view with its `FrameInput`, its `Settings` and its output; submit; `Renderer::finish_frame(scene)`. `FrameInput` holds the
camera, the authored look and per-frame state (time, visibility, lights).
The rendering settings a game chooses are `settings::Settings`, one value the
game stores (S3D-6).
Authored look, such as exposure, bloom, colour grading or fog, is frame input,
not a setting.

Stages run in one order, written in one place in `renderer`:

**Views of one frame.** Every view of a frame draws the same scene and measures motion from the same last finished frame, whatever their order. The scene's frame work runs once, in the stage order of the frame's primary view, the first listed: the mip chains of the decoded images added since the last frame ([Material mip chains](#designs-that-span-stages)), prepare's scene part (the scene's uploads, its ray instances under the primary view's visibility mask, the acceleration structures, ordered from its eye and built when any view of the frame traces), the deform pass and the dynamic GI update, which takes the primary view's lights, environment, time and frustum. The primary view's `Settings` decide what a scene has one of: `hardware_ray_tracing`, `dynamic_gi`, `anisotropic_filtering` and the diagnostics layers. Everything else is each view's own, from its own input and settings: its antialiasing and sizes, shadows and their quality, reflections, ambient occlusion, fog, exposure, culling and post. A view writes only buffers it owns, so the views of a frame share one encoder and one submission, and a frame's commands are submitted whole and in order or not at all. A view's history continues only from the scene's last finished frame, so a view that a finished frame of its scene did not render restarts, as on a cut: the scene keeps one frame of motion history, as Bevy's `PreviousGlobalTransform` and Godot's per-instance previous transform do. A view keeps the fog pipelines and the depth-pyramid and late-cull pipelines from the first frame that uses their respective stages; each stage creates its own pipelines before encoding that frame.

**Render textures.** A view draws into a texture of the game's or into a render texture of the scene (`ViewOutput`). It is the producer of the render texture it draws into and a consumer of each one a surface in its frustum samples. The order of a frame's views is the renderer's, whichever is primary: the primary view, still the first listed, runs prepare, the sky's tables and the scene's GPU work first, so every view sees this frame's deformations, acceleration structures and probes; then each view runs its remaining stages, a secondary view all of its own, in the frame's render order, which takes at each step the first listed view all of whose producers still to render consume it in turn, directly or through other views: one that waits on no one, or one of a loop of views that feed each other, once everything the loop samples from outside it has rendered. A consumer rendered after its producer samples this frame's picture; any other samples the picture the producer last drew in a submitted frame, black before its first. Views that do not feed each other so have no latency however they are listed. In a loop, the view listed first samples the others' last pictures and each later one this frame's of those before it; a view that samples its own samples its last. Feedback so has one frame of latency without a second texture or a copy: a producer writes its render texture only in its last passes, post's and the outline's, and samples it only in earlier ones. A producer renders only for a consumer that shows it: a frame renders its primary view, every view that draws into the game's texture, and each producer whose render texture a surface samples within the frustum and visibility mask of another view the frame renders. That is a test on the CPU (`renderer::order`), of the bounds of the meshes of visible instances drawn with the materials that name the texture, with those of their levels of detail, grown by their shaders' displacement, against each view's frustum widened by a render pixel, more than its jitter moves it, and against the frustum of each reflected view the view renders ("Planar reflections"), so a screen seen only in a mirror has its picture and this frame's; occlusion is not tested. A producer the frame leaves out is not in the frame, as one the game did not list is not: it draws nothing, begins no history and its render texture keeps its picture, and its history restarts when it next renders (F-12). A view's stages may so run in two parts around other views', which a `GpuTiming` given to one view alone spans. Nothing renders a producer the game did not list. One view produces a render texture in a frame, at the texture's size and format, which `Renderer::render` asserts. A render texture holds the picture of the last submitted frame that rendered its producer, finished or not: state advanced in place, as the exposure's adapted value is. `Scene::set_render_texture` replaces the texture, and the game sizes the producer view to it. A frame none of whose views draws into a render texture orders its views as listed and does none of this. Engines leave this order to the game or take it from a hierarchy: Godot draws child viewports before their parents, siblings in their order (b130438 `servers/rendering/renderer_viewport.cpp`, `_sort_active_viewports`), Bevy orders cameras by a game-set `Camera::order`, and three.js and Filament render in the order the caller calls them; ordering by what each view samples in the frame is SGL3D's own, since its views have no hierarchy. Rendering a producer only while it is shown follows Godot's default `VIEWPORT_UPDATE_WHEN_VISIBLE`, which takes it from the frame before's draws (`render_target_was_used`) where SGL3D tests this frame's bounds ([D-70](decisions.md)).

**Planar reflections.** A view shows a planar reflector in the frames where `Settings::planar_reflections` is not `Off`, its eye is in front of the reflector's plane and a surface whose material names the reflector lies in its visibility mask and in its frustum, widened by a render pixel: a test on the CPU of the bounds render textures' screens are tested by (`renderer::reflected`), each reflector once against all its surfaces, which a frame skips whole where no material of the scene names a reflector or no view's level asks for a picture. A view whose projection is not a perspective one shows none: the clip and the lookup take view rays from an eye. Occlusion is not tested, and a view shows the first 255 reflectors that pass, in the scene's order, the places its coverage mask holds (`shading::planar_coverage`): each one in its frustum costs a reflected view, and which surfaces are reflectors, and in which views (the visibility mask), is the game's. For each reflector it shows, the view owns a reflected view: an ordinary `View` at the mirrored eye, which the frame renders, head and stages, between its consumer's head and its consumer's remaining stages, so its picture is this frame's and each viewer of a mirror has its own. Its camera is the consumer's mirrored in the plane and flipped left to right, a rigid transform, so winding, culling and every geometry pipeline are the consumer's; its projection is the consumer's unjittered one with the flip on both sides, which mirrors its horizontal offset, cropped to the bounds of the reflector's surfaces on screen and a guard band about them, and it takes the plane as its near plane after Lengyel's oblique projection, in its reversed-Z form: with C the plane in the reflected view's space and Q the far corner (clip z 0) whose x and y take C's signs, the z row is `row_w − C (row_w · Q) / (C · Q)`, so device depth is 1 on the plane, above 1 behind it, which raster clips, and no lower than 0 anywhere in the frustum beyond it (`view::reflected_camera`, the one owner of the camera, the crop and the clip). The clip changes the z row alone: the view's `projection`, raster and the cull's planes, which so drop what lies wholly behind the plane, take it, and what takes the frustum's shape or view depth on the CPU (clusters, cascades, the fog's reach, levels of detail) takes the unclipped projection the frame input holds. Under it a device depth gives a view depth only with its pixel, so whatever reads the view's depth takes one of three routes: the full inverse of the clipped view-projection (lighting, source completion, the backdrop, the picture's lookup, the fog's column bounds); `shading/view_depth.wgsl`, the one owner of a device depth's view depth under any projection (`projected_view_depth`), which adds the share the view ray's direction gives (`view_oblique_depth`, 0 under any unclipped projection; a game shader's `scene_depth` and `scene_volume_path`, an HDR effect's depth and distance, the glow's soft fade); or, where bounds are taken over many pixels at once, the unclipped projection's frustum over its whole depth (the probe tile cull, which `reflection_camera::Camera::unclipped` tells). Its depth has the resolution of a standard, not reversed, buffer whose near plane is the eye's distance from the plane, Lengyel's known cost. The reflected view takes the consumer's frame input, with its camera, and the consumer's settings with antialiasing, upscaling, sharpening, bloom, depth of field, motion blur, ambient occlusion, contact and ray-traced shadows, screen-space and world-space reflections, occlusion culling, heat distortion and planar reflections off, and the shadow maps of `ShadowQuality::Low` and the froxel volume of `FogQuality::Low` below the `Full` level, whose picture has at most half the viewer's texels a side while the volume's froxels across do not shrink with it: it runs prepare, the cull's early phase, the sky's tables, its own shadows, the opaque stage, fog, source completion and the transparent stage, lit as its consumer is, and stops there, without heat distortion, exposure, antialiasing, the HDR effect (its frame input names none), depth of field, motion blur or post. It does not draw the camera's sets of the materials that name its reflector, which are the mirror itself and still cast its shadows. Its fog begins at the reflector's plane. Its injection holds no medium, the frame's or a fog volume's, at a froxel whose sample lies behind the plane, and does no work for a froxel wholly behind it. Its integration takes the sky's aerial volume from where each column's ray crosses the plane. So its picture holds what the medium and the air do between the plane and what the picture shows, and the viewer, whose own fog and air reach the reflector's surface, adds the stretch from its eye to the surface: each stretch of the reflected path once. `shading/fog.wgsl` is the one owner of where a reflected view's medium begins (`fog_in_medium`, `fog_medium_begins`), from the plane the fog stage takes from `FrameViews::reflected`. `Fog::start`, measured from the mirrored eye, is measured along the whole path from the viewer's eye. The sky's own air in the picture (the sky-view table) is not clipped, and the air of both the sky-view table and the aerial volume is taken from the mirrored eye's height clamped to 1 m above the sky's ground (`camera_radius`): for a reflector at ground height seen from h metres up, the reflected stretch's air is evaluated from about h + 1 m higher than it lies (Mie haze, whose scale height is 1.2 km, is 15% thinner there at h = 200 m). The slice filter spreads the medium across the plane's edge by up to three froxels of a slice, which at a shallow plane smears where the medium begins by metres, as it does at `Fog::start`. Behind the plane the injection does no work for a froxel wholly behind it, but the slice filter and the integration still visit those froxels (loads and stores of zero), the injection's workgroups compute the ambient before testing, the sky's aerial volume marches from the mirrored eye, and the froxel slices between the mirrored eye and the plane are spent on nothing (22 of 64 for a mirror 4 m away under 32 m of fog): with fog in the `planar_reflections` example the frame took 0.07 to 0.10 ms less at every level with two reflectors in view. Following the practice the 4.13 preview notes give for Unreal's planar reflections, as a user quoted them ("the ray used for computing fog is first clipped by the reflection plane", for its height fog; Epic forum thread "Requesting improvements about planar reflections (4.12)", post 43; practice only); three.js r187 (`nodes/fog/Fog.js`, by the rendering camera's view depth) and Wicked Engine 2ff1d9e (`objectHF.hlsli`, `ApplyFog(length(V))`) fog the reflected path from the mirrored eye and the mirror's surface again, which counts that stretch twice (#887). Its composite, scene-referred linear radiance before exposure and tone mapping, is the picture, and its depth goes with it; the consumer samples both in its reflection stage ([Reflections](#designs-that-span-stages)) and applies its own exposure and display transform once. The picture's size is the consumer's render size times the level (`Quarter`, `Half`, `Full`: a quarter, a half or one texel per render pixel, a side), over the reflector's bounds and a guard band about them only: each side the needed texels and, on both sides of them within the mirrored image, a sixteenth of the full side (at least a texel), which holds what a surface whose normal leans from the plane's reads beside its own texel and whose outer half the lookup fades across ([Reflections](#designs-that-span-stages), [D-121](decisions.md)), rounded up to an eighth of the full side, grown at once and shrunk when a whole step is spare, so a moving camera reallocates it rarely; a change of size restarts the reflected view's history as any resize does. One level deep: a reflected view shows no reflector, so a reflector seen in another's picture draws with its fallback, and two facing mirrors cost a viewer two reflected views. Which reflectors a view shows and the reflected views it holds for them are the frame's composition, the renderer's as its order of views is (`renderer::reflected` beside `renderer::order`); the camera, the crop and its steps are `view::reflected_camera`'s and the picture's composite the reflection stage's. A reflected view lives while its consumer shows its reflector and for `REFLECTED_VIEW_IDLE_FRAMES` (120) of the consumer's frames after the last that did, a frame that leaves the consumer out (a view that draws a render texture no view shows) among them, so a camera sweeping off a mirror and back makes no view, pipeline, layout or shader module. While kept it renders nothing and holds its programs and its fixed-size tables: the first frame it is not shown, its picture's targets shrink to one texel and its shadow maps are released (the cascades to one texel, the local atlases dropped), and no group its stages or group 0 keep binds what they replace (a `View::resize` that changes the targets lets go of every stage's groups over them, so a view resized and not rendered holds no old target either), and the consumer's planar method releases its targets and keeps its pipelines; the frame the reflector returns makes those targets and maps again, as a resize does. A kept view is released whole at once where the consumer's level is `Off`, the scene no longer holds the reflector, or the consumer's render size or level changed since it was shown, and after the idle frames; the consumer's planar method goes with its last one. A returning view's history restarts (F-12). The consumer's temporal masks follow what it shows (F-15), not what it keeps: under TAA, a frame that shows a picture binds them and one that shows none, with nothing else marking them, does not. A planning pass (`Renderer::compile`) runs the same path, so it makes and readies the reflected views of the frame it plans. Its passes are timed in its consumer's `GpuTiming`, in the groups of the consumer's own. `View::planar_reflections` reports what a view's last frame showed. Following three.js r187 (456a78f) `ReflectorNode` (a virtual camera and a half-float target per viewing camera, the proper camera whose image is the mirror image flipped, the mirrored view offset, Lengyel's clip, `resolutionScale`, no render behind the plane, the reflector's material hidden in its own picture) and Wicked Engine 2ff1d9e's planar reflection pass (`wiRenderPath3D.cpp`: its own light culling, no screen-space effects, unjittered; it samples the main view's shadow maps, drawn once); the reversed-Z clip, the crop, the bound of one level, the lookup and the reflected view's own shadows are SGL3D's own ([D-77](decisions.md)), as are the guard band, its fade and the coverage mask ([D-128](decisions.md)).

1. **Prepare**: upload scene changes (in the frame's primary view); build the views; cull the camera's
   sprite batches against its frustum by their bounds, each placed by the
   view depth of its bounds' centre (`view::sprites`), and its blended list
   on the CPU, which never merges two draws on either side of a blended
   batch's depth (the local-light faces plan theirs in the shadow
   stage); list the lights and decals whose bounds reach the camera's
   frustum as its tiles' candidates, which the light culling stage culls
   in Opaque, and cluster those of probe captures, ray hits and the dynamic
   GI probe rays' grid; deform, in the frame's primary view, in one compute pass before any pass draws scene
   geometry, the instances whose deformation changed since the last
   submitted frame; then, while hardware ray tracing is in effect, the
   frame's acceleration-structure builds in the frame's primary view, the deforming instances' after
   their deform ([Hardware ray tracing](#designs-that-span-stages)); then
   the cull stage's early phase for every GPU-built view: its candidates,
   then their sections, against its frustum and, the camera's while
   occlusion culling runs, the last submitted frame's depth pyramid,
   appended to the draws they pass
   ([GPU draw lists](#designs-that-span-stages)).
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
3. **Dynamic GI**: in the frame's primary view, the update of the scene's dynamic GI volumes, while it holds one
   and the setting runs it: its probes' ray allocation, their rays through
   the scene's ray source, each hit shaded with one light and one visibility
   ray, and the blends of their irradiance and depth with probe relocation
   ([Dynamic diffuse GI](#designs-that-span-stages)). Next after prepare and
   the sky, as Wicked Engine updates DDGI in its scene-update list before any camera
   pass: its hits take their visibility from rays, so it needs nothing of
   the shadows, no depth and no camera pass, and everything that shades
   reads it.
4. **Shadows**: the local-light atlas and the directional cascades, each
   while something in the frame reads it
   ([Ray-traced shadows](#designs-that-span-stages)).
5. **Opaque**: the sky, the G-buffer and lit colour (direct, baked, emitted and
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
   and in every word of a view that does not defer its dynamic GI sample,
   the bent normal's only reader, which then computes none. Completion and
   composition read it from the half of the history the frame wrote
   (`AmbientVisibility`, `view::targets`), so no target repeats it
   ([D-110](decisions.md), [D-178](decisions.md)). Jitter is
   removed for motion reprojection and the previous jitter restored; depth
   rejection uses the receiver's previous-minus-current view-depth motion,
   including object and camera movement (NRD's 2.5D-motion convention). Camera history
   loss, skipped AO frames, render-size, quality or radius changes restart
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
   pass its (`wiRenderer.cpp` 2055, 2495–2496) ([D-176](decisions.md)).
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
   occlusion culling runs, it interleaves the depth part with the cull
   stage in either form: the depth part over the early set; the cull
   stage's late phase (the depth pyramid from the opaque depth, then the
   late cull); the depth part over the late set; the cull stage's pyramid
   again, for the next frame ([GPU draw lists](#designs-that-span-stages)).
   While **ray-traced shadows** run ([Ray-traced shadows](#designs-that-span-stages)),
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
   ([Contact shadows](#designs-that-span-stages)), whose stage reads the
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
   [Lights](#designs-that-span-stages), [D-183](decisions.md)). The
   two-pass form's G-buffer pass applies decals before the depth is
   complete, so while the scene holds a decal it first runs once before the
   G-buffer pass over a depth of the sky alone, which leaves every tile its
   frustum list.
6. **Volumetric fog**: the camera's froxel volume, lit by the frame's lights
   through the shadows, and its integration with the sky's aerial volume
   into the frame's one fog volume. Next after Opaque, whose depth it
   reads, and before every draw or pass that samples the volume (source
   completion, which fogs the opaque surfaces and the sky, and the blended
   draws; no opaque pass samples it): each froxel column is lit, filtered
   and integrated only as far as a pixel of the opaque depth under it can
   read, and a column with sky in it whole ([Fog](#designs-that-span-stages),
   [D-179](decisions.md)). Godot fills its whole volume before its opaque
   pass; bounding the columns by the scene's depth is Unreal's documented
   practice for its volumetric fog (`r.VolumetricFog.ConservativeDepth`).
7. **Masked sprites, receivers and volume layers**: while the camera draws a
   masked sprite batch, the transparent stage first draws those batches'
   depth over the opaque depth, tested nearer or equal and written, and
   their unjittered motion into the G-buffer's, so the receiver pass's
   copy, reflections, the DiligentFX inputs, the temporal consumers and
   every later depth test see a masked sprite as the opaque surface it
   covers; its colour is drawn in item 9. A sprite's motion is the camera's
   reprojection of the point it covers, its corner placed with this frame's
   facing and sizing, as Godot measures a billboard's: exact for one sized
   in metres while the view only translates (M-21 of the history register
   states the rest). Reflections trace the opaque pixels behind a masked sprite
   at the sprite's depth, which its colour then covers whole. Then the transparent stage draws its
   reflective blended receivers' depth and traced lobe over a copy of the
   opaque depth, and their motion into the G-buffer's, so the surface that
   reflections and the temporal consumers see is the nearest reflective
   one, opaque or receiver ([Surface](#shared-contracts)). It runs only
   while the scene holds a receiver and a screen-space method, TAA, FSR,
   depth of field or motion blur runs: with the method off and TAA on, receivers still draw
   depth and motion, so TAA reprojects a marked material by the receiver,
   not by what lies behind it. Then, while volume paths are in effect and
   the camera's blended list holds a material whose shader reads its volume
   path, the stage draws those materials' three volume layers: the nearest
   faces at each pixel where their view ray enters, where it leaves, and
   where it leaves next, each over a depth cleared to the far value, which both
   blended draws read ([Programmable surfaces](#designs-that-span-stages)).
8. **Reflections**: ambient occlusion of the opaque surfaces' ambient light,
   with, in a view where `Effective::deferred_gi` holds, the dynamic GI
   light completion samples once for each visible opaque pixel that
   deferred it ([Dynamic GI](#designs-that-span-stages)), environment and
   probe specular, the coverage mask of the planar
   reflectors the view shows, the screen-space method over the surface,
   which traces nothing the mask covers, the reflectors' pictures over its
   result, world-space rays from the opaque surfaces (to moving instances, or to
   everything the setting reaches), and their one composition of
   the opaque lobes. Completion fogs the opaque surfaces and the sky.
9. **Transparent**: blended surfaces, transmissive ones among them,
   additive effects and mist, each fogged where it lies, then distortion. It
   is drawn onto the composed frame and, while a screen-space method traces,
   into the reflection input before tracing, so reflections show it. Onto
   the composed frame, first, on a device of the Extended binding tier in a
   frame whose blended list holds a transmissive material, the stage copies
   the composed frame with its mips, the transmission copy, which
   transmissive surfaces sample ([Blended surfaces](#designs-that-span-stages));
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
   the normal or, where it decides the order, the eye changed;
   a receiver that is the surface at its pixel composes the method's result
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
   until a frame begun after the edit is finished), and nothing view-wide; glow marks reactivity by AMD's
   particle rule, max(r, g, b) times alpha, of its radiance at the frame's
   exposure multiplier, the light it adds to the frame FSR and the tone map
   see (the fixed exposure's, or the one automatic exposure adapted to in
   the last rendered frame, since this frame's is metered from the frame
   glow draws onto); mist marks its alpha as transparency and composition.
   A frame binds those masks only where its antialiasing reads them and a
   writer marks them in it: a TAA or FSR frame whose view's blended list
   holds a surface, whose camera list
   holds a set of a material whose shading changes in this frame, that
   shows a planar reflector's picture, draws glow, mist or heat, or lists a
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
   frame's time (`Shader::reads_time`), or its shader's parameter block or
   the shader data of an instance of a model drawn with it differs from the
   last submitted frame's; never for having a shader alone. A masked
   material changed by such an edit is drawn over its whole footprint at or
   in front of the opaque depth, its cut-out texels included, since the
   edit may have cut out texels that showed in the last submitted frame.
   The same pass, where the view's antialiasing reads the masks and its
   frame continues its history (a reset frame has none for them to
   protect), draws the scene's instance footprints the view lists, which
   give the frame the masks ([Scene content](#scene-content), "Edits and
   frames"; `view::footprints`, `stages::transparent::footprints`,
   [D-157](decisions.md)), one pulled draw per mesh, marking transparency and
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
   Distortion, last, changes what its pixels show while their motion stays
   the surface's behind, so under the draws' condition it marks its weight,
   where it lies in front of the opaque depth, in the transparency and
   composition mask, accumulated as theirs are, and leaves reactivity: AMD
   gives that mask to shading that motion vectors do not follow
   (`super-resolution-upscaler.md` 131).
10. **Exposure**: the frame's one exposure, fixed or metered from the complete
   HDR frame at the render size, before both of its readers.
11. **Antialiasing**: TAA or FSR, from render size to scene size, reprojected
   by the surface's depth and motion. FSR reads the exposure.
   SGL3D's TAA opts into `sgl-post-fx`'s `MOTION_ADAPTIVE_HISTORY` with
   `TemporalStabilityFactor = 0.88`: Filament's motion-adaptive history
   rectification and feedback (revision
   `35db9f6597d2dfa337245129ee9b684dd03796d9`, Apache-2.0), retaining partial
   rectification at rest and restoring full rejection on camera motion,
   local surface motion, depth disocclusion and invalid history. The effects
   library's other flag combinations retain their existing behavior. Current
   and previous depth neighborhoods bound jitter-explainable depth changes,
   in normalized reversed depth under either projection convention. The
   expected previous depth is the surface's own: history is consistent when
   it matches the camera reprojection or, where its depth motion is valid,
   its view depth plus that motion (the adapter passes the G-buffer's B and A
   as the motion input's Z and W), so a surface whose depth motion is valid
   is not rejected for moving in depth. A
   twelve-frame recovery hold travels in the closest-motion history's B
   channel (RGBA16F instead of RG16F only for this flag: eight extra bytes per
   pixel across the pair); W carries the responsive masks' hold (below),
   initialized to zero. Camera motion rearms the
   whole view: `PostFx::begin` decides it on the CPU from the unjittered
   views and projections of this frame and the last, element by element
   within eight f32 rounding steps of each element's magnitude, and of the
   eye's distance from the render origin for the view's translation, whose
   cancelling sums carry that rounding (`TemporalAntiAliasing::camera_moved`),
   so a camera at rest anywhere from
   the render origin is at rest, and passes it as `camera_motion`.
   `TemporalAntiAliasingAttribs::rigid_object_motion` also rearms the whole
   view, for live changes no motion vector describes that no footprint marks
   (item 9; the scene retains them until a submitted frame): additions,
   showings, model and same-ID geometry replacements, a static instance moved,
   a moving instance moved where its last submitted pose does not apply,
   material overrides, and material edits that change what an instance draws
   (`SurfaceMaterial::draws_other_geometry`), where they would take the
   pending footprints past their cap or change a live instance drawn with a
   game shader that displaces its vertices and is not marked every frame; the
   frame's `FrameInput::visibility_mask` sets it too where it differs from
   the last submitted frame's (the camera history's), whichever materials use
   the groups it switched. Every other live change without a motion vector
   marks where the instance stands through the masks, while departures
   resolve natively through neighborhood/hull clipping and depth disocclusion
   ([D-157](decisions.md)). A moving
   instance moved from its submitted pose, identical state writes and
   procedural material deformation do not set it: their motion vectors arm
   the pixels they cover and leave (the pixel's own motion, the
   closest-motion search and the reach below), which covers what moves up
   to a tile a frame; what moves faster leaves its old outline to the depth
   test and the categorical sky. Local surface motion and depth confidence
   additionally transport recovery without anything moving suppressing
   stabilization throughout the world. The hold never bypasses rejection. Depth's magnitude
   does not select the rejection strength (Filament's sky override is not
   ported, #791); the sky, the far plane's exact depth, is a categorical
   disocclusion in both directions, where a whole 3x3 neighbourhood changes
   to or from it. Content that changes at a pixel with no motion vector of
   its own raises TAA's rejection there. TAA reads the masks of item 9 and
   takes the largest value of either over the pixel's 3x3 neighbourhood, as
   FSR dilates them, so a pixel at the jittered edge of still marked content
   is marked on every frame: while a pixel is marked it rectifies and feeds
   back in proportion to the mask, and for the recovery hold after it is no
   longer marked at full strength, so what the content left behind is
   rejected however dim the content was. It also reads the reach of moving surfaces:
   the largest motion in the tile neighbourhood about the pixel (the
   reduction motion blur uses, run on the frame's motion at the render
   size). Where that is at least the speed its own closest-motion search
   covers (a pixel a frame), it arms the recovery hold, so a pixel a
   surface moving up to a tile (32 pixels) a frame has just left is
   rejected whatever moved it; slower motion is the search's. Reprojection
   and the depth test keep the pixel's own motion. Pixels unmarked and
   beyond the reach keep their resting stability. No new
   full-size history pair or target is allocated; the reach's tile targets,
   1/32 of the render size, are held while TAA runs.
12. **HDR effect**: while `FrameInput::hdr_effect` names an effect the
   scene holds (`Scene::add_hdr_effect`), the game's function over the
   antialiased frame at the scene size, after TAA or FSR (SMAA, in post,
   follows it) and before depth of field, motion blur, bloom and tone
   mapping, in one fragment pass into one Rgba16Float target the stage
   owns at the scene size, which the stages after read in place of the
   antialiased frame ([HDR effect contract](#shared-contracts)). It comes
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
   at the render size. Its depth is this frame's at the render size,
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
   by the effect ([Program compilation](#shared-contracts)), which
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
15. **Post**: bloom's chain, then the selected tone mapping, which mixes the
   chain into the scene as it reads it ([D-175](decisions.md)), with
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
   native as in the browser ([D-143](decisions.md)).
   Where SMAA runs, tone mapping writes the
   scene size, SMAA antialiases that display colour, and its blend writes
   the output, dithered, where the scene is at the output's size and no
   pass follows it, else it is resampled to
   the output and dithered ([D-175](decisions.md)), as Godot and Bevy run SMAA after tone mapping
   and before upscaling, so its thresholds see what is displayed. Its colour
   detector follows `SMAAColorEdgeDetectionPS`, including centre-to-left-left
   and centre-to-top-top local contrasts; the luma detector's neighbour-to-
   next-neighbour pairs are a different algorithm (see the
   [SMAA provenance](../crates/sgl-3d/src/stages/post/smaa/README.md)).
   Its scene-size targets are `SMAA.hlsl`'s: RG8 edges, RGBA8 weights and an
   8-bit stencil that edge detection marks and the weight pass runs under,
   held only while SMAA runs ([D-105](decisions.md)).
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
   define it ([D-127](decisions.md)). It reads EASU's output, SMAA's at the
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
   [D-79](decisions.md): the frame's own depth, an exact distance for a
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
casters. Its local-light shadows are the borrowed view's frame atlas with
the records of that view's last prepared frame, read and not placed or
drawn, so it changes no shadow cache: a refresh binds a copy of those
records that marks every placed shadow as held, since the frame atlas holds
a moved light's casters where its static layers do not (the register's
S-31), and no shadow at all where that frame was of another scene or render
origin; a light the frame gave no shadow casts none in the probe. A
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
uniforms, light list, draw instances and lists, and its copy of the shadow
records) from its first refresh until a frame of a scene without live
probes; the filter's programs are one `Compiled` slot it holds for every
capture, a bake's too, and keeps. Each call writes those buffers and makes one anew only to grow
it, so a refresh of a warmed probe creates no buffer, texture, layout or
pipeline: each face's lit and unlit group 0 alone, which bind what may
change between calls (the view's shadow maps, the environment, the scene's
probes and lights, the dynamic GI volume). A bake fills views of its own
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
and the shadows are [D-73](decisions.md).

A stage creates its programs where it first encodes the work that needs
them, through its `Compiled` slot (the Program compilation contract, AR-13):
in a frame in place, unless a compile job made them first. No constructor
creates one: `Renderer::new`, `Scene::new`, `View::new` and `View::resize`
make no shader module and no pipeline, FSR's context apart (Shape). Dynamic
GI asks for its update pipelines when the primary view first has probe work;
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

## Shared contracts

Each has one definition, which every producer and consumer uses.

| Contract | Definition |
| --- | --- |
| Conventions | Units, axes, depth and colour are S3D-3. |
| View and frame data | `ViewData`, one per view (its `ViewUniform`, WGSL's `View`: matrices, previous matrices, jitter, eye, viewport), and `Frame`, one per frame (time, the material animation's phase, the directional lights with the shadowed light's cascades, the hemisphere fill, the environment's diffuse lighting, reflection sky and backdrop, the fog volume's layout (`FogLayout`) and whether the frame has a fog volume, mist, the visibility mask, the scene's baked-lighting constants: the atlas scale and the lightmap's chart transform, the irradiance volume's placement and whether it lights the frame, and the dynamic GI volume's placement, its scroll and whether it lights the frame), declared with their flag bits in `shading::uniforms`. Named fields; flags are integers with named bits. The renderer packs `Frame` from `FrameInput`'s typed values; no GPU layout is public. The phase is where `FrameInput::elapsed_seconds`, a double, falls within the hour over which material animation repeats exactly, reduced on the CPU, so the GPU's `f32` keeps its precision however long a session runs; Godot rolls its shader time over and Bevy wraps its time at the same hour, each with a jump, which the period's whole repeats avoid ([Material records](#shared-contracts)). `Frame` also holds the last submitted frame's time and phase (`previous_elapsed_seconds`, `previous_animation_phase`, from the camera history), at which materials' vertex functions evaluate the motion they write ([Programmable surfaces](#designs-that-span-stages)): this frame's after a reset and in a frame without history, a probe capture's. It holds the last submitted frame's backdrop yaw (`previous_backdrop_yaw`, from the camera history), from which the sky's motion turns the panorama: this frame's after a reset, where either frame's backdrop is a colour, and in a probe capture. With `FRAME_BACKDROP_SKY`, `Frame` holds the procedural sky's backdrop values (the camera's distance from the planet's centre and each directional light's disc, its radiance and angular radius), and its directional lights are as they reach the camera through the sky's air (`view::directional_light`). |
| Bind groups | For pipelines that draw scene geometry through the shading library. Group 0 has three layouts: lit (view and frame data, lights, decals and the atlas their images and spot lights' cookies are packed in, clusters, shadows, environment, probes, the irradiance volume's cells, the dynamic GI volume's probe texture, lookup tables and the fog volume), unlit (view and frame data, the frame's environment with its backdrop and the fog volume, for the sky, additive effects and mist) and shadow (view and frame data). The fog volume and its sampler are visible to fragment stages only. A view that renders into one of those binds a neutral stand-in for it; ray hits bind the lit layout with their light and decal lists, the local-light atlas's static layers and, as probe captures do, the installed probes; the dynamic GI probe rays' hits bind it with the volume's lists. Group 1: the object records, one storage buffer bound whole that geometry passes read, the geometry buffers ray queries read, and the instances' shader data, which only a game's shader's vertex stage sees (`shader_inputs_bound.wgsl`), so a vertex stage binds 5 storage buffers at most (with a GPU-built cascade's positions slab) and a fragment stage still 8. Group 2: material. Group 3: the stage's own, or a group the scene lends (a GPU-built cascade's casters: their set's positions slab's, which `scene::geometry` builds over `shading::bind::caster_positions`). Ports, full-screen passes, the deform stage and the cull stage lay out their own. Four groups is the limit. Unlit group 0's backdrop binding holds the environment's panorama or, with `FRAME_BACKDROP_SKY`, the view's sky-view table. Lit group 0 and group 1 bind 8 storage buffers to a fragment stage, wgpu's default limit and S3D-1's floor: `graphics_device::limits` requests the adapter's `max_storage_buffers_per_shader_stage`, and the change that adds another states the floor it needs in S3D-1 or folds two buffers into one (the probe collection holds its world grid; the decals' indices share the clusters' lists). Sampled textures follow the binding tiers ([Binding tiers](#designs-that-span-stages)): Basic below 48 sampled textures a stage and Extended at 48 or more, where lit group 0's bindings and group 2's map bindings each have a tier. Lit group 0 binds 13 sampled textures to a fragment stage on Extended (the irradiance volume's cells, the dynamic GI volume's probes and the lightmap's and irradiance atlas's directionality among them) and 10 on Basic, a material's map bindings 19 and 4 (the sheen, diffuse transmission and specular maps and an occlusion map of its own among the Extended tier's), and the blended pipelines' group 3 (the screen-space method's result and the surface depth, and on Extended the transmission copy) three and two more: 35 of the 48 on Extended, and 16 on Basic, S3D-1's floor, so a binding Basic gains displaces another. A compute stage sees lit group 0's twelve on Extended and nine on Basic, the fog volume not among them: the world-space trace binds 18 and 15 to its compute stage (with the receivers' depth, normals, material and F0, their source identities and its ray list) and 3 storage textures (its targets), and its classification, a pass of its own, 4 storage textures (the trace's targets and the ray list), wgpu's default `max_storage_textures_per_shader_stage`, and 1 storage buffer (the rays' count); the dynamic GI trace, on Extended alone, binds 13 (lit group 0's twelve, the irradiance volume's cells, which its hits sample, and the probe texture it samples for the bounce among them, and its ray list), and the ray-traced shadow trace 15 and 12 (lit group 0's and the G-buffer's depth, normals and F0). `graphics_device::limits` requests the adapter's, and the change that adds another states the tier that binds it, with its fallback below that tier, or folds two textures into one (one lookup-table texture holds the rectangle lights' fit and the DFG table, the sheen's albedo in its blue channel; one array texture, a layer to each cascade, holds the dynamic GI volumes' irradiance maps, depth maps and probe data). A stage whose passes bind lit group 0 and group 1 passes its own per-ray or per-probe data as textures, not storage buffers, as the dynamic GI stage does and the world-space reflection trace does (its ray list a texture, its count copied into its parameters); the floor test holds a device to S3D-1's floor, WebGPU's default limits, and the ceiling test one to them but exactly 48 sampled textures a stage. The ray-traced shadow trace writes four storage textures (its visibility words, linear depth, the denoiser's tile masks and its normals), wgpu's default `max_storage_textures_per_shader_stage`; the hardware path it needs is native-only. Ambient occlusion's depth prefilter writes four too (mips 0–3 of its depth pyramid; mip 4 takes a dispatch of its own). Source completion's `main` writes four where its view defers the dynamic GI sample (the completed scene, incident radiance, the kept light and the sky visibility), wgpu's default. The hardware path's TLAS is bound only by the passes that trace through it, in each tracing stage's group 3 at the one entry `scene_rays_hardware.wgsl` declares and `shading::bind::tlas_entry` builds (COMPUTE visible: every pass that traces is a compute pass), lent by the renderer from the scene as the ray-hit group is; group 1 is unchanged ([Hardware ray tracing](#designs-that-span-stages)). The opaque stage's lighting pass, in its two-pass form while ray-traced shadows run, binds the ray-traced shadow stage's mask and slot table at its group 3 (`bind_shadow_mask.wgsl`), one sampled texture more, 15 on Basic and 33 on Extended; every other lit composition binds none, the opaque stage's lighting part binding the contact mask there instead while contact shadows run ([Ray-traced shadows](#designs-that-span-stages)). On Metal, wgpu 30 caps a stage's buffers of every kind (storage, uniform, vertex) and acceleration structures together at 29 (`max_buffers_and_acceleration_structures_per_shader_stage`, checked when a pipeline layout is created), down from 31 per kind in wgpu 29; `graphics_device::limits` requests the adapter's value, and SGL3D's largest stage binds about 15. Group 2 also binds a material's shader's parameter blocks, this frame's and the last submitted frame's (`shader_inputs_bound.wgsl`, bindings 20 and 21), two uniform buffers the vertex and fragment stages see, on both tiers; a material without a shader binds one 16-byte zero block twice, which its programs never read (`shader_inputs_none.wgsl`), so the largest stage binds about 17 of Metal's 29 buffers. Group 2's emission map binding holds the render texture's view where the material names one (`SurfaceMaterial::emission_render_texture`), in place of its emission image's or the white fallback's: the same binding, sampler and shading on both tiers, and no binding more. The picture is sampled in the emission binding's state ([Material samplers](#designs-that-span-stages)), its authored emission map's, else the material's bound state. On the Extended tier the blended pipelines' group 3 also binds the opaque depth (binding 4), which those draws test read-only, as the glow samples it, and a game's shader reads through `shader_scene_depth.wgsl`, and the three volume layers (bindings 5–7), which the same provider reads where `BlendedTrace::volumes` says they hold the frame's: four more, 39 of the 48 sampled textures in all; Basic binds none, still 16. |
| Layout mirroring | A struct shared between Rust and WGSL is declared once in each, side by side in `shading`. A test compares the Rust layout with naga's layout of the composed WGSL. A vertex buffer's layout is derived once from the Rust type it holds, and a test compares it with naga's inputs of the vertex entry points that read it. |
| Vertex encoding | A game gives vertices as `asset::Vertex`, 96 bytes of `f32`; the ray source keeps each in eight words (32 bytes), packed where its model is prepared ([Prepared geometry](#scene-content)). Its UV, colour and lightmap UV follow Godot's attribute compression (b130438 `servers/rendering/rendering_server.cpp`, `_surface_set_data` under `ARRAY_FLAG_COMPRESS_ATTRIBUTES`; decoded by `_unpack_vertex_attributes` in `forward_clustered/scene_forward_clustered.glsl`), extended to SGL3D's attributes; its tangent frame is a unit quaternion, as Filament's (ef1a133 `shaders/src/common_math.glsl`, `toTangentFrame`), kept as its three smallest components ([D-180](decisions.md)). Its layout and its encoding have one owner in each language, `shading::packed_vertex` and `packed_vertex.wgsl`, side by side (AR-2): the layout test ties the struct, and a round trip on the GPU against independent expectations ties the encoder to the decoder. A vertex holds its position as three `f32` (words 0–2); its normal and tangent as the unit quaternion of the rotation that takes x to the tangent and z to the normal, so bitangent = normal × tangent, signed so its largest component is positive (q and −q are one rotation): the other three, each within ±1/√2, as 15-bit symmetric steps (0..=32766, choosing the surrounding lattice corner whose decoded frame lies closest, so 0 and ±1/√2 are exact), two in word 3 with the largest's index in its top two bits and the third in the low half of word 4, whose top bit is the handedness; the decoder restores the largest as √(1 − the others' squares) and rebuilds the normal and tangent with `toTangentFrame`'s products, with no trigonometry (`packed_vertex_frame`); its lightmap chart as a 16-bit index into its mesh's table of distinct chart bounds (high half of word 4), since a chart's bounds repeat on every vertex of it; its UV as two 16-bit unorms across its mesh's UV rectangle (word 5); its colour as RGBA8, the colour sRGB-encoded and the alpha linear, clamped to 0..1 as glTF's `COLOR_0` is (word 6); and its lightmap UV as two 16-bit unorms, a negative one packed as (0, 0), which means unassigned alike (word 7). Each element is a whole number of words, as the geometry buffers' allocator requires ([Raster geometry](#shared-contracts)). The frame is made orthonormal before it is encoded: the tangent is projected onto the normal's plane and normalised, as `pbr_tangent_frame` does at shading; a tangent within 0.02° of its normal, which the projection would leave as rounding, or whose handedness is not ±1, is absent (`asset::tangent_frames`, whose `tangent_off_normal` is also glTF import's rule), and an absent one takes a unit tangent in the normal's plane (turned from Duff et al.'s orthonormal vector, 2017, glam's `any_orthonormal_vector`, to the roll whose 15-bit quaternion decodes closest to the normal), with handedness +1, which SGL3D's own shading does not read (its mesh counts as one without a vertex frame, whose material takes the derivative and triangle frames, and anisotropy refuses it), though `pbr_tangent_frame` gives the same tangent, keeping its handedness, to one that vanishes at shading (skinned or morphed along its normal, or a ray hit's whose vertex tangents all vanish); game shaders see it per the shader contract; Godot's arbitrary tangent (`rendering_server.cpp`, its no-tangent branch) vanishes for a normal along (1, 1, −1). Godot's glTF importer instead leaves a mesh uncompressed when a tangent is not perpendicular to its normal (`modules/gltf/gltf_document.cpp` 1829–1843). Godot's own frame, an octahedral axis and a 16-bit angle (`axis_angle_to_tbn`), which SGL3D kept before, takes a sine, a cosine and an octahedral decode a vertex; the three smallest components fill the same 48 bits, take a square root, and keep every frame within 0.01° ([D-180](decisions.md)). A normal that is zero or not finite has no frame, and its mesh is refused with the typed error, as a position, UV or lightmap UV that is not finite is, and UVs whose rectangle's extent is not finite, which would collapse every UV onto its corner; so is a mesh with more than 65 536 distinct chart bounds, the error naming the mesh's index. Each mesh keeps its own chart table, as it keeps its own UV rectangle, so a model names any number of charts across its meshes, and a chart two meshes name is stored in each, 16 bytes a mesh: one table a model (#136's) refused Hyperdrive's courses, which name over 100 000 charts across their meshes, one a triangle, and at most 18 432 in a mesh (#182); a model-wide table that stores each chart once, each mesh indexing it from its own start, would save only those 16 bytes a shared chart and would need every chart a mesh names to lie within 65 536 entries of that mesh's start; and a wider index would grow the vertex or take its bits from the frame or the lightmap UV. Positions are SGL3D's departure from Godot, which packs them as 16-bit unorms within each surface's box and splits nothing: they stay `f32`, as Bevy keeps them (9d12036 `crates/bevy_mesh/src/mesh.rs`, `ATTRIBUTE_POSITION` as `Float32x3`), because on Hyperdrive's content a 16-bit grid errs by up to 6.25 cm across its 4.5 km environment and 7.8 mm across its 650 m course, tilting its 2 m tunnel panels by about 0.45° against the 0.05° its reflection test holds (#136's review). The ray source therefore keeps exact positions for intersection and for what the scene builds over them, the casters' vertex buffers keep their `f32` positions, and the hardware path (#23) builds its BLAS from them. Every 15-, 16- and 8-bit value is rounded to the nearest step, where Godot's casts truncate (`(uint16_t)CLAMP(v * 65535, 0, 65535)`), an RD-2 improvement: truncation errs by up to a whole step, which puts a normal or tangent 0.0146° off and a UV, colour or lightmap UV a full step off. Tolerances, which the round trip holds: a normal or tangent within 0.01°; a UV within its rectangle's extent over 131 070 per axis, so a mesh tiled across many repeats loses precision with its extent; a colour within half an 8-bit step of its sRGB encoding; a lightmap UV within 1/131 070. Every reader decodes through `packed_vertex.wgsl`: the pulled raster passes (G-buffer, lighting, receiver, blended and probe capture faces) and the GPU-built cascades' pulled casters, a masked material's UV and colour and the positions of a mesh without slab positions ([GPU draw lists](#designs-that-span-stages)); a masked caster's UV and colour; the deform stage's rest normal and tangent, which need nothing of the mesh, so its dispatch is unchanged; the portable traversal's leaf test, for a cut-out's UV and colour; and hit decoding for world-space reflections and dynamic GI probe rays and their visibility rays. A mesh's record in the ray source carries its UV rectangle, the word where its own chart table starts, its bounds, and its section table, each leaf of its range hierarchy's bounds, mesh-relative first index and triangle count, with a bit of the count's word (`SECTION_PAIRED`) where its triangles pair, in the model's range, which the GPU draw lists cull by ([GPU draw lists](#designs-that-span-stages)). Deformed vertices, which the deform stage writes each frame, and morph targets' displacements stay `f32`. A mesh's shader data (`PreparedModel::with_shader_data`), four `f32` words a vertex, follows its indices in its model's range, and its mesh record's twelfth word (`SCENE_MESH_SHADER_DATA`) names where it starts, 0 for a mesh without any, whose vertices read zero (`scene_vertex_shader_data`); a model without any adds only that word a mesh. A mesh whose vertices carry a second UV set (`asset::Vertex::uv1`, any of them not zero) keeps it as a stream after its shader data: its rectangle (`UvRect`, four `f32` words), then one word a vertex, two 16-bit unorms across that rectangle, encoded and decoded as its first set is (`packed_vertex::pack_uv`, `packed_vertex_uv`); its mesh record's thirteenth word (`SCENE_MESH_UV1`) names the rectangle's word, 0 for a mesh without, whose vertices read zero (`scene_vertex_uv1`). The packed vertex is unchanged, so a mesh with one set pays that word a mesh ([Material map coordinates](#designs-that-span-stages)). |
| G-buffer | Motion (`MOTION`, Rgba16Float) stores current-minus-previous unjittered UV in RG, previous-minus-current perspective view depth in B, and depth-motion validity in A. Both clip positions include camera, instance and evaluated deformation; the sky records the camera's rotation and its panorama's turn (M-10 of [SGL3D temporal history](sgl3d-history.md)), with zero depth validity. AO and the ray-traced shadow stage's history tests consume depth motion before transparent receivers replace the motion buffer; TAA's depth test reads the surface's depth motion after the receivers have written theirs; other temporal stages read XY as before. This follows [NRD 2.5D motion](https://github.com/NVIDIA-RTX/NRD#integration). What the opaque stage records for later stages, including the ambient light within lit colour before occlusion. F0 (`F0`, Rgba8Unorm) records the surface's reflectance at normal incidence, its dielectric F0 mixed toward its base by metallic, each under its iridescent film at the camera's view where it has one (`surface_f0`), in rgb, and in alpha one 8-bit code `gbuffer_encode_f0` alone writes: 0 where nothing lit was drawn; on a lit surface, 1 plus its material's occlusion in 126ths (1–127), plus 127 more where it takes the baked scene lights (128–254), as the lighting pass decides it (`takes_baked_lights`), decoded at the midpoints between the two halves and the 0 (`gbuffer_lit`, `gbuffer_takes_baked_lights`, `gbuffer_occlusion`), as Godot b130438 packs a flag beside 7-bit roughness in one 8-bit channel (`scene_forward_clustered.glsl`, `normal_roughness_output_buffer`). The ray-traced shadow trace reads the flags ([Ray-traced shadows](#designs-that-span-stages)) and source completion the occlusion. The normal target (`NORMAL`, Rgba16Float) records the mapped base normal in RG and the coat normal in BA (its clearcoat normal map's, else the geometry normal), both signed octahedral. The material target (`MATERIAL`, Rgba16Float) records the coat's and the base's perceptual roughness, the coat's strength, each with its map, and the base's reflectance at grazing incidence, F90 (`surface_f90`). The anisotropy target (`ANISOTROPY`, Rgba16Float) records the world anisotropy tangent in two signed octahedral channels, as the normals are (0 without anisotropy), its strength, and the material's environment scale, a material value that a device which cannot write the anisotropy target with the others writes in its anisotropy pass (`gbuffer_encode_anisotropy`, `gbuffer_anisotropy`, `gbuffer_environment_scale`), so the per-pixel F90 needs no surface evaluated in that pass. Its normals, roughness, F0, anisotropy and source identity are the opaque surface's for the whole frame, and its depth the opaque surface's until item 7's masked sprites draw over it, after which a masked sprite stands for the surface it covers; its motion is the surface's ([Surface](#shared-contracts)), since nothing reads the opaque surface's motion once the receivers have drawn theirs. One WGSL module defines its targets and encodings with `encode` and `decode`, the receiver layer's included; a port converts at its adapter. The ambient target (`AMBIENT`, Rgba16Float) carries in rgb that ambient light, its diffuse share and the specular multiple scattering it carries together, and in its alpha the sky visibility a(n) at the pixel, the irradiance volume's and the dynamic GI volume's each by its share and 1 in the share neither takes, which completion's occlusion of the sky's specular reads ([Irradiance volume](#designs-that-span-stages)); lit colour's alpha (`COLOR`) holds, at a lit pixel, one half-float code `gbuffer_encode_ambient_split` alone writes, bit for bit: in its low 8 bits the multiple scattering's share of that light by luminance, in 255ths, from which completion parts the two, each of the light's colour, and above them 4 where the surface's occluded diffuse light takes no multi-bounce, else 5 plus the albedo it bounces on in 118ths (`occlusion_albedo`, [D-110](decisions.md)), so every code is a positive, finite, normal half float (0x0400 to 0x7bff) that no backend rounds, and a cleared texel's 0 decodes to share 0 and no albedo (`gbuffer_encode_ambient`, `gbuffer_multiscatter_share`, `gbuffer_ambient`), and completion writes alpha 1 for every opaque pixel, as glTF's OPAQUE and MASK modes ignore a material's alpha. Where source completion lights a lit pixel with the dynamic GI light it samples there (`Effective::deferred_gi`, [Dynamic diffuse GI](#designs-that-span-stages)), lit colour's alpha is instead its split code negated (`gbuffer_encode_deferred_split`, `gbuffer_deferred`), which no split code is; lit colour then leaves out the pixel's indirect diffuse light from the volumes and the hemisphere fill, and the ambient target holds in rgb the surface's response to that light (diffuse and multiple-scattering parts under any coat), which completion multiplies by that light, taking its sky visibility (`gbuffer_deferred_ambient`). Beneath a sheen, F0 and F90 hold the base lobe as its environment lights it at the camera's view, both scaled by what the sheen leaves of the base (`surface_environment_lobe`), so source completion composes the sheen's dimming of the environment, probes and traced reflections exactly with no channel of its own; ambient occlusion's multi-bounce tint reads that F0. The ambient target's diffuse share includes the sheen's indirect lobe, and a transmitting surface's light from its other side lies in lit colour outside it. |
| Surface | The nearest reflective surface at each pixel, opaque or blended receiver, which the screen-space method, world-space rays, composition, TAA, FSR, depth of field and motion blur see: the **surface depth**, a copy of the opaque depth (with any masked sprites, Frame item 7) that the receiver pass draws its receivers over, tested strictly nearer and written, so the nearest receiver wins and one coplanar with opaque geometry leaves it the surface; the **receiver layer**, the traced lobe's normal and perceptual roughness at receiver pixels, in the G-buffer module's encodings; and the G-buffer's motion. A pixel is under a receiver where the surface depth is nearer than the opaque depth; no mask is stored. Each view owns both targets, allocates them at the render size when the scene first holds a receiver, and lends the opaque depth as the surface depth in a frame that draws no receiver, so a game without receivers pays nothing. Each screen-space method's adapter converts the surface: the receiver layer where a receiver is nearer, else the G-buffer, through one accessor the G-buffer module owns, at roughness 1 where a shown planar reflector's surface is the surface (the planar coverage mask, Reflections), and the surface depth; TAA's context, FSR and motion blur read the surface depth and motion; depth of field reads the surface depth. World-space rays and composition read both depths; completion, probe culling, the transparent stage's depth tests and the diagnostics read the opaque depth. |
| Surface shading | One evaluated `Surface` and one set of functions for direct, environment and baked light, and one for the decals that change a lit surface before it is lit. Raster shading, probe captures and ray hits call the same functions (S3D-5). A raster surface's view vector, and source completion's, has one owner, `pbr_view`: toward the eye under a perspective projection and the camera's backward axis under an orthographic one, as Filament's `shading_view` and Bevy's `calculate_view` take it; a ray hit's is the reverse of its ray. A `Surface` holds its mapped normal, which the base lobes use; its coat normal, which the coat follows: its clearcoat normal map's (`KHR_materials_clearcoat`) on the frame of its own coordinates ([Material map coordinates](#designs-that-span-stages)), else the geometry normal, and without a coat the base normal, which no lobe then reads, so that a light reaches it by its base normal alone (`light_faces`), while the G-buffer records the geometry normal there for the ray-traced shadow trace (in raster, only where the material record has no coat either: a coated record whose coat is 0 at a texel keeps its clearcoat normal map's, which the G-buffer records); and its geometry normal, along which shadow lookups offset. Its reflectance at normal incidence has one owner, `surface_f0s`: the dielectric's and the metal's F0, each under its `KHR_materials_iridescence` film where it has one, the film's Fresnel at the view's N·V (Filament ef1a133's `F_Iridescence`, ported in `iridescence.wgsl`) refit to the F0 whose Schlick curve toward 1, the film's reflectance at grazing incidence, passes through it there (Filament's `F_IridescenceToF0`), which the builders evaluate once into the `Surface` (`surface_film`); `surface_f90` mixes the dielectric's F90, its specular strength, toward 1 by the film's strength, so the base lobe's Schlick is `KHR_materials_iridescence`'s mix of the bare dielectric's Fresnel, `KHR_materials_specular`'s weight on it included, and the film's unweighted one, and the G-buffer's F90 records that one scalar, for the dielectric only below metallic 1 and for the metal only above 0; `surface_f0` mixes them by metallic, the environment's weights take each (three.js r185's `computeMultiscattering`), and direct light's diffuse coupling takes the film's share by KHR's `rgb_mix`, 1 less its Fresnel's strongest channel (the Khronos glTF Sample Renderer 0686eb2, `pbr.frag` 385). The film is evaluated once at the view, as Filament, three.js and the Sample Renderer evaluate it, so a lobe takes it through the refit Schlick curve away from the mirror direction, where the Sample Renderer takes the film's value at N·V; a film of no thickness is none, as the Sample Renderer takes it. A material's mapped normal, its normal map or that map's scrolling layers at the frame's animation phase, comes from `shading/material.wgsl`'s functions, which raster's builder (the G-buffer, the receiver layer, lit, blended and capture passes) and ray hits call with their own samples, so every view sees one moving surface. Both builders also take the material's dielectric F0 (`material_dielectric_f0`), its specular strength, from which `surface_f90` takes F90, and its occlusion (`material_occlusion`, from the metallic-roughness texel they sample anyway). `shade_lit` occludes a surface's ambient light (its diffuse share by the multi-bounce of its visibility on its diffuse colour, `occlusion_diffuse`, its specular multiple scattering by the base lobe's specular occlusion) and environment specular by that occlusion in every view but the camera's opaque surfaces, whose source completion occludes them by the lesser of it and the frame's ambient occlusion (`ShadeContext::material_occlusion`); `shading/occlusion.wgsl` owns the visibility, the ambient occlusion and the specular occlusion each calls ([Designs that span stages](#designs-that-span-stages), Reflections). A surface's material occlusion also shadows its direct light: each front lobe `surface_direct_light` takes is scaled by `occlusion_micro_shadow` (`shading/occlusion.wgsl`, Filament ef1a133's `computeMicroShadowing` without its clamp of the occlusion to 0.9999) at the cosine it takes the light at on its own normal, for every light shape and in every view: a punctual or sized light's diffuse and sheen at its centre on the mapped normal, its base specular at its representative point, its coat's on the coat normal; a rectangle's base lobes at the cosine its face lights the mapped normal from on average and its coat's at the coat normal's (`rect_light_cosine`, the middle of the band its vector form factor's sphere shows above that normal's horizon), so a lobe a light reaches is whole as the occlusion reaches 1; the transmitted lobe, lit from the other side, takes none ([D-66](decisions.md), [D-125](decisions.md)). One determination gives a receiver its indirect diffuse light, its baked light added to the frame's ambient (the environment's diffuse light and the hemisphere fill), which only the volumes replace ([D-56](decisions.md)): a charted receiver (its lightmap, else its irradiance atlas chart) takes its chart and the frame's ambient whole, and no volume; any other takes the irradiance volume where it lights the frame and reaches the receiver, by its share, in which a(n) of the frame's ambient comes through, then, in the share that leaves, the dynamic GI volume where it lights the frame, reaches the receiver and has a blended, active probe about it (a moving receiver also a dormant one, with no surface in its cell; a dynamic GI probe ray's hit wherever the volume reaches it, at the volume's own light), by its share, and, in the share both leave, the frame's ambient with a moving instance's ambient cube added to it; each volume also gives its sky visibility a(n) by its share, 1 in the share neither takes; so a bake holds neither the sky nor the fill. The light loop's baked lights and the ambient occlusion's ambient diffuse follow it ([Irradiance volume](#designs-that-span-stages), [Dynamic diffuse GI](#designs-that-span-stages)). Its lighting model is [D-32](decisions.md)'s hybrid of references, each port naming its reference in its source header: glTF 2.0 and its KHR extensions, with Khronos's glTF Sample Renderer, define what a material's values mean (F0, F90, layering order and extension semantics); Filament, ported from Bevy's WGSL where Bevy follows it, defines the shading maths and the energy treatment, under which a white metal conserves a white furnace's energy under direct and environment light alike; three.js r185 defines an extension lobe that Filament lacks or defines differently from KHR; and Bevy and ltc_code define rectangle lights. A point, spot or directional light's size spreads its highlight by Karis's representative point (`pbr_sized_light`, D-32); an anisotropic lobe takes that point on a sphere shrunk by its aspect ratio α_b/α_t, nearest the plain mirror ray, and the rest of the light's cone as widening of both its roughnesses, normalised by the widened areas' ratio ([D-130](decisions.md)). Every indirect irradiance source (the environment's diffuse light, the hemisphere fill, a lightmap, an irradiance atlas chart, an ambient cube and both volumes) lights a surface by one rule, so a material reflects the same irradiance alike whatever holds it. A `Surface` holds `transmission`, the share of its diffuse lobes (direct, `surface_reflectance`, and indirect, `pbr_ibl_weights` through `surface_ibl_weights`) that light transmitted from behind it replaces, which only the camera's blended draw sets, 0 in every other view, none of which shows a transmissive surface; the transmitted light is `shading/transmission.wgsl`'s, three.js r185's `getIBLVolumeRefraction` ([Blended surfaces](#designs-that-span-stages)). A `Surface` also holds KHR_materials_sheen's layer and KHR_materials_diffuse_transmission's share and colour ([D-32](decisions.md)). The sheen (`shading/sheen.wgsl`, Filament's) adds its lobe under every light and its albedo at the view times the irradiance under every indirect source, by the one rule, and scales the base beneath it, the transmitted lobe included, by what that albedo leaves, under lights and the environment alike and beneath the coat; a rectangle takes no sheen. A surface that transmits diffuse light keeps 1 − its share of the light it diffuses and passes the rest through, in its colour, as a Lambertian about its reversed normal coupled at the light's mirror image, at the point its volume's thickness lies behind it along the reversed geometry normal (`transmission_world_thickness`, 0 for a thin wall) and attenuated along that thickness by the volume's Beer–Lambert coefficient: under each light behind it at that point's visibility, and under its other side's indirect light by the one determination there, which no occlusion occludes, so it lies outside the ambient light completion occludes. A dynamic GI probe ray's hit takes diffuse light alone: the transmitted lobe, and neither the sheen nor the coat, nor either's dimming of the base, its indirect light, its lights and its emission alike. In the light loop (`surface_direct_light`), a scene light's `specular` weight (`Light::specular`; a directional light's is 1) scales its specular lobes (the base's, the sheen's and the coat's), and up to 1 the sheen's and the coat's dimming of the base beneath them (`surface_layer_weight`), on both lobes of the base and for every light shape, so a diffuse-only light (0) lights the base whole beneath both layers, in raster and ray hits alike, and a weight above 1 only brightens the lobes, as Godot's `light_specular` scales specular alone. Baked maps and the volumes stay beneath the coat and the sheen. The dielectric's coupling of its diffuse light to its specular takes no weight: it is the core material's own split between its diffuse and specular (glTF 2.0 Appendix B), over which the KHR extension layers lie, and `Light::specular` weights only those layers' dimming. This is SGL3D's rule; Godot's `light_compute` has no layer dimming. |
| Lights and shadows | One light record, at its identity's index in the scene's light buffer, and one accessor for the lights and decals that reach a point: the cluster in a camera view, culled lists elsewhere, a grid of one cluster, or for the dynamic GI probe rays' hits a world grid of cells (`ClusterGrid.kind` `CLUSTER_WORLD`, [D-177](decisions.md)). The camera's clusters are its render's tiles of `CLUSTER_TILE_SIZE` (32) pixels, each with two lists, which the light culling stage fills over the frame's opaque depth from the candidates prepare lists from its unjittered view and projection; a lookup passes its point's world position and its pixel in render-size coordinates, a pass on a target of another size scaling its own to it, and takes the tile's depth-masked list where the point's view depth falls in a slice of the tile that holds an opaque pixel, its frustum list (unbounded in depth) anywhere else. `view::clusters` alone lays out every view's clusters and packs the lists of the others, and the light culling stage alone writes the camera's tiles; each list holds its live lights, then its baked ones, then its decals. The record has eight rows: a point or spot light's shading reads its first four and, for its shadow, its sixth (its shadow opacity, and whether it casts a shadow, a flag a dynamic GI probe hit reads); a rectangle's reads the first six, and `surface_direct_light` integrates its face by linearly transformed cosines, from lit group 0's table, in one loop over its lobes; a spot's cookie reads the last two: its image's place in the decal atlas (offset and size in atlas UV, all zero for a light without one) and its unit right axis with its outer cone's cotangent. A spot's cookie is an image in the light's projector square, which spans twice the outer cone angle about the light's direction (the cone's circle inscribed in it), its top toward the cookie's up and u increasing along right = direction × up: for a point p, x = (p − position)·right, y = (p − position)·(right × direction) and z = (p − position)·direction, u = 0.5 + 0.5x/(z tan outer) and v = 0.5 − 0.5y/(z tan outer), as Bevy 9d12036 projects its spot light textures from the light's own frame. The light's radiance is multiplied by the image's linear RGB times its alpha (sampled as sRGB colour), on both sides of a receiver, independently of its shadow, for every receiver: the camera's opaque and blended surfaces, probe captures, world-space reflection hits on both ray paths, dynamic GI probe hits and the fog, where Godot b130438 projects through a light's shadow matrix and its fog and GI ignore projectors. One owner, `light_cookie` (`shading::light_cookie`), called by `scene_light_sample` once a light reaches a side of the point, before its shadow is looked up, so an out-of-cone point samples nothing and a point its cookie darkens wholly looks up no shadow (D-171); a light without a cookie multiplies by exactly one and samples nothing, and one its cookie darkens wholly does not reach. Its level follows the decals' rule: raster passes the position's screen derivatives under the view's mip bias, a ray hit samples the first level and the fog passes its froxel's extent across the frame at the point's depth; the atlas UV is clamped half a level-0 texel inside the image. A light record's rect always names its image's place in the atlas bound the same frame: a light's edit writes it from the layout the next upload binds, and the upload that packs the atlas anew rewrites every cookied light's record with the decals'. A light's shadow record, at the same index in a buffer the shadow stage writes when a light's record changes (its copy follows the queued writes, which an abandoned frame does not undo), places its faces in the local-light atlas; a light without one is unshadowed. One sampling function per shadow kind, and one set of filters and receiver bias for every 2D shadow map, in `shading::shadow_sampling`: Bevy's Castano '13 kernel, its Jimenez '14 spiral where temporal antialiasing resolves it, its one hardware 2×2 tap for the camera's surfaces at the Low shadow quality (Godot's hard filter; `Settings::shadow_quality` also sets the cascades' and the local-light atlas's sizes, as Godot's desktop and mobile defaults), and for the fog, whose reprojection resolves it, its one hardware 2×2 tap for a local light and Godot's fog tap for the directional cascades (the one cascade at the point's view depth, one linear tap of the occluder's depth, the light fading exponentially with the metres the point lies behind it), chosen by what receives the shadow (a capture's or ray hit's surface, the camera's surface or the fog; a dynamic GI probe ray's hit is a fourth kind that takes no map: its one light's visibility is a ray, [Dynamic diffuse GI](#designs-that-span-stages)), and, but for Godot's fog tap, which takes none, its normal offset scaled by the map's texel size plus a depth offset toward the light. Where `Settings::soft_shadows` is in effect (it resolves on and the temporal filter runs), the camera's surfaces take that spiral at the penumbra's size and never below the fixed filter's: eight taps of the same turned spiral, loaded unfiltered, average the depth of the texels nearer the light than the receiver within a search region (the directional light's disc radius times the receiver's distance from the cascade's near plane, which holds every caster that could hide part of its disc, each cascade from its own near plane, so two cascades blending can find different blockers among several casters; a point or spot light's radius at the receiver, as Godot b130438, Bevy 9d12036 and Filament ef1a133 search, which misses a caster nearer the light than half way to the receiver, whose penumbra reaches beyond it, so that penumbra's lit side is cut off about the radius from its hard edge), and the filter's radius is the penumbra those blockers give: the disc radius times the metres between receiver and blocker for the directional light, as Filament ef1a133 estimates it and as a ray within the disc finds it, and the light's radius times (receiver − blocker) / blocker for a point or spot light, as Godot b130438 does. With no blocker, or a light of no size, it is the fixed filter. A point or spot light's filter is never wider than 2.25 times its radius at the receiver, nor narrower than the fixed filter's radius (its reach): where the search disc and four more taps at the reach are all dark it returns full shadow without the search, and a light whose reach lies within the fixed filter's radius, or whose faces are at most 128 texels across, takes the fixed filter (D-171). A light's shadow is looked up only above a radiance of 2⁻²⁴ at the receiver, the least a half float holds. A loop over a pixel's lights finds what their lookups share (the atlas's size and the soft filter's turn) once (`local_shadow_pixel`). A cube shadow's taps lie in the plane across the direction to its light, each looked up in its own face; a spot's and a cascade's lie on their one map, clamped to it. Every tap of the search and of the filter is compared at the depth the receiver's plane has where it lands (the plane through the offset receiver with its geometry normal), not at the receiver's one depth, so a surface tilted to a large light neither counts its own texels as blockers nor puts its taps beneath itself (#841), and the search's taps no farther from the light than the receiver, so what lies behind it (a ledge below a slope's foot) is no blocker (D-124): Isidoro's receiver plane depth bias (GDC 2006) as Filament 935afa5 applied it in PCSS's search and filter (`computeReceiverPlaneDepthBias`), the slope taken from the normal where Filament takes screen derivatives, since the lookups take a position and a normal and run in light loops and compute programs. The plane is followed no steeper than DiligentFX f26cfe5's clamp, 10 m toward the light per metre across (`receiver_plane_normal`, bounding the plane's steepness at any heading where Diligent clamps along its map's axes), so a receiver nearly edge on to its light keeps an occluder's shadow (#905); a receiver the light grazes within 5.7° of edge on counts some of its own texels as blockers again, as Diligent's does. `shadow_sampling.wgsl` owns the rule (the plane's slope from its normal in a map's space, and the depth a tap is compared at, kept in the map's range); each kind gives its own map's slope, exact across an orthographic cascade and across a spot's perspective face, whose depth is affine in its UV on a plane, and a cube follows the plane along each tap's ray. A cube's penumbra within the fixed filter's radius is the fixed filter, which compares at the one depth, as every fixed filter does. The plane is the receiver's at the pixel, from its interpolated normal, not the triangle drawn into the map: a receiver that curves, ends or meets another surface within the filter (a smooth-shaded low-poly mesh, the ground at a wall's foot) is followed only as far as it is flat. Probe captures, ray hits and the fog keep their filters, and a rectangle's shadow, cast from its centre, keeps the fixed one. The normal offset is along the receiver's geometry normal (the interpolated vertex normal toward the side shaded), never a mapped normal (normal or bump map, the coat's normal map, decals, scrolling layers), so none of them moves a shadow map's lookup, as Filament ef1a133 offsets its spot and cascade shadows along its geometric normal flipped to the side shaded (`surface_getters.fs`, `getWorldGeometricNormalVector`; `surface_shading_parameters.fs`, `shading_geometricNormal`) and Bevy 9d12036 its point, spot and directional shadows along its geometric normal (`pbr_functions.wesl`, `in.world_normal`, which it flips only without tangents or a normal map); Godot b130438 offsets its directional cascades so (`scene_forward_clustered.glsl`, `geo_normal`) but its omni, spot and area lights along the mapped normal, which SGL3D does not follow. Each kernel tap is clamped to the map's rectangle in its texture, as Wicked Engine clamps to a light's atlas rectangle. A light's shadow opacity (Godot's `shadow_opacity`, on scene and directional lights) has one owner, `shading::shadow_sampling`'s `shadow_opacity_visibility` and `SHADOW_OPACITY_CUTOFF`: every receiver's visibility of a light is blended toward unshadowed by it, mix(1, visibility, opacity), and at or below the cutoff no visibility is looked up. The directional cascades and the local-light atlas use them. Every shadow kind culls casters as the camera does, as Bevy's shadow pipelines do and its bias assumes: a single-sided material casts from its front faces, a double-sided one from both. The camera's opaque surfaces have a fifth source while ray-traced shadows run: the ray-traced shadow stage's mask, a light's visibility at the pixel for each light the mask holds, taken through the one shadow-opacity blend in place of that light's map ([Ray-traced shadows](#designs-that-span-stages)); every other receiver, and a light the mask does not hold, keeps the maps. While contact shadows run they have a sixth: the contact shadow stage's mask, the lesser of which and the directional light's cascade visibility goes through the one shadow-opacity blend ([Contact shadows](#designs-that-span-stages)). A surface that transmits diffuse light takes a light behind its normal on its other side: the light reaches it from either side, and its sample (`LightSample`) holds that side's visibility beside its own, looked up from the maps at its transmitted lobe's point along the reversed geometry normal, also where the ray-traced shadows' mask holds the camera surface's own side; a probe hit's one visibility ray leaves from that point toward a light behind it; and a light reaches such a surface where either side sees it. A side no lobe takes a light on looks up no shadow for it: a point, spot or directional light skips a surface's own side where its base and coat normals both face farther from it than its size, a point or spot light's radius over its distance or the directional light's disc radius (`light_faces`), so a point or spot light beyond that lights only the other side of a surface that passes light through, as `light_reach` keeps it from one that passes none. The lighting takes a coatless surface's base normal as its coat normal there (`Surface`); the ray-traced shadow trace's reach test takes the G-buffer's coat normal, a coatless surface's geometry normal, so it is never narrower than the pixel's own lighting, and its texel, carried onto neighbours, reaches as far as the geometry normal. |
| Material records | A material's values reach the GPU as one record, `Material` in `shading/material.wgsl`, mirrored by `MaterialUniform`: named fields, flags as integer `MATERIAL_*` bits (unlit, double-sided, its alpha mode and, for a blended one, whether it receives screen-space reflections and whether it keeps its specular, whether it scrolls its normal map, and whether global illumination gathers the light it gives off itself, `emits_into_gi` ([Dynamic diffuse GI](#designs-that-span-stages)), and whether it is transmissive, `MATERIAL_TRANSMISSIVE`), and its maps in effect as `MATERIAL_MAP_*` bits in a word of their own, `maps`, one bit a `MaterialMap` ([Binding tiers](#designs-that-span-stages)), `MATERIAL_MAP_PACKED_OCCLUSION` among them where its occlusion map is its metallic-roughness map's red channel and `MATERIAL_MAP_OCCLUSION` where it is in its own binding. Beside its factors it holds `occlusion_strength` (glTF's `occlusionTexture.strength`), `specular_f0` (the IOR's F0, ((ior − 1) / (ior + 1))², times the specular colour factor, which the scene computes when it packs the record) and `specular` (the specular strength factor); `material_occlusion` takes the packed map's red or its own map's at the strength, glTF's 1 + strength · (texel − 1), `material_specular` the strength times its specular map's alpha, a dielectric's F90, and `material_dielectric_f0` (`material_surface_f0` for a shader's IOR) `specular_f0` times its specular colour map's RGB, clamped to 1, times that strength (`KHR_materials_specular`), the one place each is evaluated, a map not in effect reading white. Raster samples the occlusion and specular maps only in the programs of `Variant::occlusion_specular` (the provider `material_occlusion_specular.wgsl`, its fallback `material_occlusion_specular_none.wgsl`) and ray hits only while the scene holds one (`LitConstants::occlusion_specular`) and where their bits are set, so a material without them takes no sample for them. After `maps` it holds `coat_normal_scale` (glTF's `clearcoatNormalTexture.scale`) and `KHR_materials_iridescence`'s `iridescence`, `iridescence_ior` and `iridescence_thickness` (the thinnest and the thickest, in nanometres); `material_coat`, `material_coat_roughness`, `material_coat_normal`, `material_iridescence` and `material_iridescence_thickness` evaluate the clearcoat, its roughness and normal and the film's strength and thickness from their maps' texels, white without a map, for raster and ray hits alike. After them, KHR_materials_transmission's, KHR_materials_volume's and KHR_materials_dispersion's values: `attenuation`, Beer-Lambert's coefficient per metre on each channel, -ln(attenuation colour) / attenuation distance, which the scene computes when it packs the record, 0 for an infinite distance and at most `OPAQUE_ATTENUATION` (1e30) for a channel of colour 0, so no infinity or NaN reaches the shader; `transmission`; `thickness`; `ior`, the IOR as KHR_materials_ior writes it, 0 for an infinite one, which refraction alone reads (the shaders never derive F0 from it, which `specular_f0` holds); and `dispersion`. The record is 240 bytes: the 16-byte normal layers, then `maps`, the coat normal's scale and the film's strength and IOR, then its thicknesses, `map_uv_bits` ([Material map coordinates](#designs-that-span-stages)) and padding, then the transmission's two rows, then the sheen's and diffuse transmission's two (#245), then `map_samplers`: each of the first sixteen map bindings' sampler state, a byte by its index in group 2's map bindings ([Material samplers](#designs-that-span-stages)), which raster's shader-sampled maps and ray hits read. The map bindings past those sixteen (an occlusion map of its own and the specular maps, `MATERIAL_FIRST_MORE_SLOT` on) keep their second-set and transform bits and sampler states in one word outside the record (`shading::material::more_maps`, read by material.wgsl's `material_more_map_*`): group 2's `MaterialBindings::more_maps` and the ray record's word after its binding flags, which only those maps' samples read, so the record raster reads and a ray hit decodes is what it was before them. The ray source holds the same record, then its maps' nineteen texture words (none for the transmission map, which rays never read, passing through a transmissive surface; the thickness map's for a ray hit's diffusely transmitted lobe; the occlusion and specular maps' last, which a hit reads only where their bits are set, `scene_material_texture`, the first sixteen with every hit), its binding flags (`MATERIAL_BINDING_*`: whether lightmap charts light it, and whether a mesh drawing it lacks a vertex frame, [Material map coordinates](#designs-that-span-stages)), the word of the map bindings past the sixteen, and its map bindings' nineteen transforms (`MapUv`, eight words each): 233 words a material. A hit decodes its second UV set where one of the first sixteen bindings samples it; a binding past them on that set takes it from the hit's triangle (`scene_hit_uv1`). The scene packs it from the public typed `SurfaceMaterial` (named fields, `bool`s and the `AlphaMode` enum, whose `Blend { receives_screen_space_reflections, keeps_specular }` carries the receiver and specular flags where they apply, and `normal_layers`) and from its maps in effect, which no edit changes; group 2 binds it and the ray source holds the same record. No GPU layout is public. Normal layers are content (S3D-6): two `NormalLayer`s, each the material's repeating normal map at its own scale, moving across the surface at its velocity, its slopes taken at its strength, the two layers' slopes added (Barré-Brisebois and Hill's partial derivative blend), as Wicked Engine's water draws its normal map twice offset by its material's texture animation and Bevy's water example sums octaves of one map scrolled by velocity times time. The record holds each layer's speed as the whole repeats of its map it moves per animation period, rounded from the velocity and scale and at most 2^24, which `f32` holds exactly, so the frame's phase places it and nothing is uploaded per frame; how they move and blend is SGL3D's. A layer's time is the frame's, so a material moves in every view of a frame alike; nothing it changes is static content a cache holds (shadow layers hold depth, and bakes and probe captures stay the game's to take again), so it is no static edit. The sheen's row holds KHR_materials_sheen's colour and perceptual roughness and the diffuse transmission's its colour and share; neither takes a flag, the shading branching on a sheen colour or share above 0. A material's shader (`SurfaceMaterial::shader`) is no part of its record: it chooses the material's programs ([Geometry pipelines](#shared-contracts)), and its displacement bound reaches the GPU in the records of the material's draw sets, which the cull reads (`DrawSet.displacement_bound`). Which frames mark a material in the temporal composition mask is Frame item 9's rule (`Scene::shading_changes`); what rays see of it, the record, moves only by its normal layers (`Material::record_moves`), which the dynamic GI volume's pause follows. A render texture a material names is no part of its record or of the ray source: raster passes, probe captures among them, sample its picture through group 2, and ray hits read the material as authored, its emission factor and its authored emission map. |
| Scene records | An instance has one object record, declared in `shading::uniforms`, at its identity's index in the scene's object buffer, a storage buffer. Its flags are named bits; static or moving is one of them, never a range of indices, and whether its pose mirrors another (`OBJECT_MIRRORED`), written with the pose, so a vertex takes its side and its normal's cofactor sign from the flag rather than a determinant ([D-180](decisions.md)). A deforming instance's record names its deformed vertices this frame and its positions in the last submitted frame. That index is the source identity the G-buffer stores and a ray hit reports; it names an instance within one frame only. Each instance of a draw reaches its record through its draw instance (`shading::vertex::DrawInstance`, a vertex buffer stepped per instance): the record's index, the drawn mesh's record in the ray source, the first index it draws, relative to its mesh as the leaves' ranges are, and its triangle count (a GPU-built draw's vertices past it are dummies), and the base vertex a caster draw of it adds to its vertex indices to reach its positions in their slab (an indexed caster's to its indices, a GPU-built cascade's caster to the vertex index it pulls; `NO_POSITIONS` for a GPU-built draw of a mesh without slab positions) ([Raster geometry](#shared-contracts)), as Bevy's batched draws reach each instance's `MeshUniform`, and its `first_vertex_index`, from its instance index, and its meshlet raster reaches each cluster's instance and meshlet from its slot. A fragment reads the record at the source identity it carries. Instancing renumbers no instance. Beside its record, an instance has its draw candidates, one per mesh, in the scene's candidate buffer, each naming its object record, its mesh's record, its set and its level chain, with the sets they draw in; its `visible`, `capture_visible`, static and deforming bits are the record's, which the cull reads; the scene keeps them up with its edits, as it keeps the records ([GPU draw lists](#designs-that-span-stages)). Beside the records, a second storage buffer holds each instance's shader data (`Scene::set_instance_shader_data`), this frame's and the last submitted frame's, at twice its record's index (group 1 binding 3), which only a game's shader's programs read, in their vertex stage, passing a fragment its instance's as a flat input: a program without a shader reads records of the size it always did, as Godot keeps instance uniforms apart from its instance records ([Programmable surfaces](#designs-that-span-stages)). An instance's material override (`Scene::set_instance_material_override`, [D-109](decisions.md)) is its record's too: the tint with the alpha as applied (clamped to 0..1), the added emission, and two flags, `OBJECT_HAS_OVERRIDE`, without which no reader takes the fields, so a zeroed record is a plain instance's, and `OBJECT_OVERRIDE_BLENDED`, set where the alpha is under 0.999: a fade. One module reads them, `shading/object_override.wgsl`, and every reader of a material's base colour, alpha or emission takes them through it, at one point each: raster's `raster_material`, before the game's surface function, which the camera, the probe captures and the shaded casters all draw through, and the plain masked caster's alpha; a ray hit's `ray_base_color` and `ray_emission`; and the ray predicate's cut-out and its blended test ([Ray source](#shared-contracts)). The base colour and alpha are the material's times the tint and the alpha; the emission is the material's, its map applied, plus the override's. A fade is the instance's, never a material's: its opaque meshes are drawn by the blended pass, their alpha their coverage (`material_blends` in the shaders, `Instance::draws_blended` on the CPU), have no draw candidate, cast no shadow, stop no ray and show no planar reflector's picture (a blended material names none), while its masked meshes stay masked, cut out where their alpha times the override's is under their cutoff. No material, parameter block, set or pipeline is made for an override: overridden instances share their draws, and whatever edits or names a material (`set_material`, `set_shader_parameters`, `set_lightmap`, `Scene::shading_changes`) reaches them as it reaches plain ones. An edit of one rewrites its record, re-places its candidates only where a fade begins or ends, and marks its own pixels and shadow caches (the history register's M-23, S-30 and S-32); `set_instance`, `set_material` and `set_model` leave it in place. |
| Raster geometry | What shadow casters draw from vertex and index buffers (each mesh's positions as `CasterVertex`, its indices, and its local-light caster clusters' indices) lives in shared geometry buffers that the scene suballocates, as Bevy packs meshes into slabs (`bevy_render` b56fc29, `mesh/allocator.rs` over `slab_allocator.rs`): slabs of one element layout each (positions; `u32` indices, which mesh and cluster indices share), whose ranges the scene's range allocator (`scene::ranges`, first fit over its free ranges, merged with their neighbours) hands out in elements. An element is a whole number of 4-byte words, the copy alignment, so any range is written and copied whole; a layout whose element is not would take Bevy's slot, the fewest elements that are (`elements_per_slot`), as its unit. With Bevy's defaults, a slab starts at 1 MiB or its first data, whichever is larger, and grows by half again up to 512 MiB or the device's largest buffer, whichever is smaller; data that fits no slab gets a new one, data of 256 MiB or more a slab of its own, and an emptied slab is released. A slab grows by copying it in its own submission through the queue, as Bevy's `reallocate_slab` and the ray source do; the only difference is that Bevy defers a frame's allocations to one commit, where the scene places a model's ranges at its operation, as every edit uploads at its call. A mesh names its slab and first element for each kind; its indices stay its own, so a caster draw binds a slab's buffers only when they differ from the last draw's and draws its index range offset by the first index of the indices it draws (the mesh's own or its caster clusters'), with the mesh's first vertex as the base vertex; a GPU-built cascade's casters pull a mesh's positions from its positions slab, which they bind whole as storage through the slab's group (`shading::bind::caster_positions`), at the first vertex their draw instance carries, and their indices from the ray source ([GPU draw lists](#designs-that-span-stages)), so a positions slab stays within a storage binding (`max_storage_buffer_binding_size`) as well as the device's largest buffer. A deforming model takes no positions range: its instances' caster draws read their positions from the ray source and their indices from the index slab, with base vertex zero. The draw instance carries the base vertex, which a batch's instances share, as they share their geometry, and which a masked caster, reading the ray source's vertex records by vertex index, subtracts, as Bevy's `morph_vertex` subtracts `MeshUniform::first_vertex_index` (`mesh.wgsl`). Removing or replacing a model frees its ranges for reuse; nothing creates a buffer per mesh, and a steady stream of bounded geometry creates none once the slabs hold its peak. The camera's and probes' pulled passes read vertices and indices from the ray source and bind no geometry buffer. |
| Ray source | Each material, texture and model owns ranges of the ray buffers (its record; its level 0 in its image's format: RGBA8 texels, or a block-compressed image's blocks as stored, which a ray decodes texel by texel as raster's level 0 decodes them; below level 0 its mip chains, one for sRGB colour filtered in linear light and one for linear data, each built by the rule of the texture's own (a BC7 image's stored levels serving both), which a hit samples at the level of detail its ray's cone gives (`ray_cone`, `ray_map_footprint`, `scene_sample_texture`; Akenine-Möller et al., Ray Tracing Gems ch. 20, 2019): a dynamic GI probe ray spreads by sqrt(4π / its probe's rays), and a world reflection ray, a shadow ray and every ray before cones by none, which samples level 0; its vertices, packed ([Vertex encoding](#shared-contracts)), indices and BVH; a deforming model's influences and morph targets), and each deforming instance its joint matrices, morph weights and deformed vertices (`shading::deformation`), written when it is added or replaced and freed for reuse when it is removed. A model's words arrive prepared and addressed from zero ([Prepared geometry](#scene-content)): placing them names each mesh's material record in its mesh record and adds the range's start to every word that addresses the source (its mesh records' vertex and index words, and the words where each one's chart table and section table start, whose section entries' first indices are mesh-relative and need none; its BVH nodes' escape words, walked in their depth-first order, a zero root, a model without triangles, staying zero; and where a deforming model's influences and morph targets start), the rebase split among the owners of each layout (the mesh records' in `scene::rays`, the nodes' in the BVH builder's module beside the builder, a deformation's starts in `scene::deformation`), so no model BVH is built on the thread that places it. Each BVH level is built as Wicked Engine builds its acceleration structures, its TLAS to build fast and a static BLAS to trace fast (4323a33c `wiScene.cpp` 487, `wiScene_Components.cpp` 1392): a model's, built once where it is prepared, by the binned surface area heuristic (Wald 2007), a node of four or fewer a leaf as Embree's Triangle4 builder makes one (Godot b130438's bundled Embree; practice), and the instance BVHs, rebuilt on the render thread, by an equal-counts median split; a leaf names at most four records (`SCENE_BVH_LEAF_PRIMITIVES`). A node is eight words, its bounds, its escape (the word after its subtree) and its shape, a leaf's record count in the low byte and above it the axis an interior node split along; an interior node's first child, the side lower along that axis, follows it, and a leaf's records follow the leaf, so a node stores neither (`scene::rays::bvh`, its WGSL twins tied by `shading::layout_tests`). The walk tests a box by the ray's reciprocal direction, made once a walk, as Wicked Engine's software traversal and PBRT do (2ff1d9e `raytracingHF.hlsli`; 4e §6.8.2): the interval's end is widened so no rounding WGSL allows hides a box the exact slabs meet, and along an axis whose direction is zero, of either sign, or below the least normal float, the box is tested by where the ray lies instead of by a quotient. A nearest-hit walk takes each interior node's nearer child first, by the sign of the ray's direction along the node's split axis as PBRT orders them (4e §7.3.5), and puts off the other on a list of `SCENE_BVH_MOST_DEFERRED` stretches that a ray's instance walk and the model walks inside it share; what it puts off is tested against the nearest hit when reached, and a full list costs only the order, that node's children taken as the escape links give them, so a tree of any depth loses no hit. An any-hit walk keeps the links' order, which needs no list (D-122). Above the model BVHs the source is two-level, as DXR and Vulkan acceleration structures, Bevy's ray-traced scene and Wicked Engine's hardware path are (Wald et al. 2003; Meister et al. 2021, §5.3.3). Each instance has one entry in the instance list at its identity's index, holding what its object record lacks (its model's ray words and its inverse pose), written when what it holds changes (its pose, its model or that model's geometry); a deforming instance's is written as any other's though only the hardware path reads it, whose predicate and hit decode take its positions, normals and tangents through the object record's deformed slot. The list is never rebuilt for a frame, and a hit names the index raster names, whose object record holds its pose, flags and ambient cube. Two instance BVHs, static and moving, bound the capture-visible instances of each kind that do not deform by their posed model bounds, on a hardware-traced frame those the TLAS does not hold alone ([Hardware ray tracing](#designs-that-span-stages)); a leaf names entries. A traversal walks the BVH of the kind it wants, both for all, with the world-space ray, and at a leaf each instance's model BVH with the ray in that model's space, the one acceptance predicate (visibility group, alpha mode and transmission, rays passing blended and transmissive surfaces, side under the ray's side policy, whether its material casts the directional shadow where the ray is a directional light's shadow ray or dynamic GI visibility ray, cut-out texels, the receiver's own triangle and an open end of the interval) deciding each candidate; nothing tests a kind inside a traversal. Camera-origin rays reject single-sided back faces as raster does (`SCENE_SIDES_AS_RASTER`); a dynamic GI probe ray and its visibility ray accept both sides, as Wicked's DDGI trace culls none (`SCENE_SIDES_BOTH`), the visibility ray toward a directional light also passing a material that casts no directional shadow (`SCENE_SIDES_DIRECTIONAL_BOTH`); ray-traced shadow rays take `SCENE_SIDES_SHADOW` and, toward a directional light, `SCENE_SIDES_DIRECTIONAL_SHADOW` ([Ray-traced shadows](#designs-that-span-stages)); the side policy is given beside the receiver. The scene builds both BVHs on the CPU with the model BVHs' builder and node record, into ranges of the source whose roots the header names, each kept by its BVH and reallocated only when it outgrows it: the moving BVH on every traced frame and the static one on the first traced frame after a static edit or a change of the static instances it covers ([Portable coverage](#designs-that-span-stages)), rebuilt rather than refitted, as Bevy and Wicked rebuild their TLAS every frame and NVIDIA and AMD advise; a frame traces when world-space reflections or the dynamic GI stage run. Nothing else is uploaded for unchanged content. The entries and both BVHs are in the object records' space, so a ray from the G-buffer traverses without a transform; a change of that space's origin (#17) is one scene operation that rewrites every entry and rebuilds both BVHs, never a static edit per instance nor a rewrite per frame. The hardware path ([Hardware ray tracing](#designs-that-span-stages)) builds its TLAS over the same entries, each instance naming its model's BLAS as the entry names its BVH, with the index as the instance's custom index and its kind as its mask bit, selected by the ray's cull mask, and judges a hardware hit by the same predicate, so both paths share one list and one hit: the instance index, mesh (the BLAS's geometry index), triangle (its primitive index), distance and barycentrics, decoded once from the entry; the hardware's own front-face flag is never read, since winding conventions differ by backend. The predicate takes a found candidate and the ray in the model's space and decides it (the receiver's own triangle, visibility group, alpha mode, side from the triangle's object-space winding, cut-out texels, the interval and its open end); the triangle solve that finds a candidate belongs to the portable traversal alone, the hardware finding its own. The predicate, the ray's validity test and the side policies (`SCENE_SIDES_*`) move out of the portable module into a shared one, `scene_rays_predicate.wgsl`, which every trace module composes. The validity test admits a ray only if every component is finite, its interval starts at or after zero and ends at or after its start, and its direction is not zero; it tests finiteness from the exponent bits, since a comparison with the largest finite value is one a compiler under fast math (Metal's default) may fold away. Every scene ray goes through one set of functions (`scene_trace_nearest`, `scene_trace_nearest_except_receiver`, which the `All` reach of world-space reflections takes, `scene_segment_visible` and the moving-nearest and static-visibility pair of the `Moving` reach) with one signature and one side policy per ray, defined once in each program: the portable walk itself (`scene_rays_walk.wgsl`, the BVH traversal over the header's roots) is one module, which the portable implementation of the function set (`scene_rays_portable.wgsl`) and the shared hardware module (`scene_rays_hardware.wgsl`, which walks the portable BVHs over the instances the TLAS does not hold and takes the nearer result) both compose, so a program holds one definition of each function; each form's query module (`scene_rays_query_opaque.wgsl`, `scene_rays_query_candidates.wgsl`) is the composition root of the hardware path and depends on the shared module, as the shadow-mask providers depend on what calls them, and the shared module never lists a query module as a dependency, since `shading::compose` recurses forever on a cycle (its `visit`, `shading/mod.rs`); a tracing pipeline composes the root of the form in effect. |
| Program compilation | A shader module and pipeline compiled off the thread that renders lives in a `Compiled<T>` slot (`view::compile`), and every one a frame's stages create does (AR-13). `T` is a stage's program set: its modules, pipelines and the layouts made with them, with what the stage makes once beside them from the device alone (constant buffers, lookup tables, samplers), and it may be the stage's whole lazily made bundle, whose sized targets and bind groups the stage adds where it encodes. Its closure takes a `Creator`, which lends the device and creates its pipelines, and owns everything else it reads (layouts, source text, constants), creates nothing sized by a view, and so runs on any thread. The slot is the one place that chooses between creating in place (a frame), queuing a job (a planning pass, `Renderer::compile`) and joining a running one; the renderer owns the `Compiler` that holds the pass's mode, its queued jobs, its count and its device, and lends it to every stage in `FrameContext::compiler`. `Compiled::get` is the request where a stage encodes: a planning pass that finds the set missing gets none, and the stage leaves its commands out. A set a stage first uses the frame after (one that waits for the view's history) is asked for a frame early, at least in a planning pass; a set a view returns to when what it shows changes back (the reflection source completion it composes with once a planar reflector leaves it) is asked for beside the one the frame uses. A stage whose result selects another stage's programs (the ray-traced shadow mask and the contact shadow mask, which the lighting pipeline is specialised by; the motion tiles' neighbourhood, which TAA's resolve reads) keeps that result's targets outside its slot and hands it on in a planning pass as in a frame, so the stages after it ask for what the frame would. A module shared by pipelines that compile apart is a `SharedModule`, made by the first job that needs it; a cache keyed by a variant (the geometry pipeline cache, the trace paths, the presentation passes, the denoiser's chains) holds a slot for each key. One job per slot, shared by every request for it: a planning pass counts a missing slot once however often it is asked for, hands its job out once and again only after it was dropped, and a frame runs an unstarted job in place and, on native, waits for a running one. A job is labelled with its stage's set (`CompileJob::label`). A job that outlives its slot (the cache dropped the entry) compiles for nothing and is no longer pending once it finishes. On native a job captures its validation and internal errors in error scopes on its own thread, which wgpu keeps per thread, and reports them through `Compilation::errors` under its label; a failed job leaves its slot failed, which a planning pass counts as settled and a frame creates in place, so drawing that variant reports as drawing always has. `sgl-post-fx` knows nothing of this: its techniques ask a `PipelineCompiler` of its own for their pipelines (in place by default) and report readiness as DiligentFX's asynchronous pipelines do, and SGL3D's adapter (`view::post_fx`) implements it over a slot kept in the technique, so a context's, TAA's and Crystal's pipelines are jobs like any other. FSR's are not (`sp-fidelity` creates them inside the port: Shape). A probe capture's programs are slots too: the geometry cache's variants it draws, and the prefilter's program set, one slot the renderer holds and every capture shares. A bake and a refresh create what is missing in place, as a frame does; `compile`'s planning capture (Shape) queues a live probe's, so its first refresh after the jobs creates none ([D-90](decisions.md)). The diagnostics observers (the frame probe and dynamic GI's observer, under the `diagnostics` feature) create theirs in place, in the frame that first runs one. A slot's closure creates its pipelines only through the `Creator` it is lent, and returns a `Creation` of its programs, which a closure that creates several pipelines combines (`map`, `zip`, `array`, `all`); what else it makes (modules, layouts, buffers, samplers, and bind-group caches made from a pipeline's layout, inside `map`) it makes at once. A frame lends a creator that creates at once on either target, and so does a job on native, where a `Creation` is the value itself. In the browser a job's creator starts WebGPU's asynchronous creation (`sgl_webgpu::create_render_pipeline_async` and its compute twin, D-75) inside validation and internal error scopes of its own, so `run` returns at once and the browser compiles without stalling the page or its presentation; the slot settles when the browser resolves the creation and the scopes, its job counted pending until then, and a failure (the pipeline's, or a shader module's from the scopes) is reported in `Compilation::errors` as on native. A frame that meets a job the browser is still compiling cannot wait for it: it calls the closure again with a creator that creates at once, so a slot's closure may run twice, and the job's late result is dropped. `sgl-post-fx`'s `DescribePipeline` hands its descriptor to a sink, which SGL3D's adapter points at its creator. The browser's device must come from `sgl_webgpu::instance` (D-89). |
| Draw lists | Two builders turn a scene and a view into draws, and one executor issues them. The GPU builder ([GPU draw lists](#designs-that-span-stages)) builds the camera's opaque and masked list and each directional cascade's from the scene's candidates: each candidate culled and its level chosen, then each of its sections culled and appended to its set's region of the view's cluster list; one indirect draw per set and phase, whose instances are the sections that passed, and for a cascade one more per opaque set, indexed, of its sections whose triangles pair. The CPU builder walks the instances for the rest: the camera's blended population, over the instances the scene indexes as holding a blended or transmissive mesh or as faded by their material override (Scene records), sorted back to front, whose receiver batches the receiver pass draws, not a second list; the local-light shadow faces, by their caster clusters; a view's outline mask, over its selection's instances alone (Frame item 16); and a probe capture's faces and cascades, unculled. No view is built both ways. In both, a view's population is a filter over instances by their flags (static, `visible`, `capture_visible`) and over materials by the visibility mask and alpha mode, not a walk of named collections; an outline mask's alone walks the game's selection, the one collection a game names for it. The CPU builder culls each instance and selects its level of detail on its own, by its deformed bounds and no level of detail for a deforming instance, and merges its draws into instanced draws of equal geometry (model and mesh, or a deforming instance's own, as that instance deforms it), material, pipeline variant, mobility and index range, as Bevy batches its phases: capture and caster populations wherever they are, in bins ordered by their model's first instance and mesh, so each instance's meshes keep their order; blended ones only where adjacent in their sorted order. A GPU-built draw holds every visible section of its set, whatever its mesh or mobility, in the order they passed. A batch names its instances by index, its geometry by model and mesh, and its material by identity. Every CPU-built list of a frame, or of a probe capture, appends its draw instances to one buffer, which the renderer uploads once every list is built and before any pass draws, as Bevy writes one batched instance buffer for every view; a GPU-built list's are written on the GPU into the view's own cluster list, whose set region the executor binds as the draw-instance buffer. Every geometry pass (G-buffer, lighting, shadow, capture, temporal composition) draws from a draw list through the one executor, which binds a list's pipeline, material, slabs or region and draw instances and issues its draws, direct or indirect; none walks the scene. A pass may issue only the sets of a GPU-built list whose material a predicate holds for: the temporal composition pass issues the camera's sets whose material's shading changes in the frame (`Scene::shading_changes`). Draw statistics count draws and triangles by mobility: a CPU-built draw holds one mobility and counts as it is built; a GPU-built view's are counted on the GPU and read back without blocking, so `View::geometry_stats` describes the most recent completed frame (none before one completes) and `diagnostic_draws` the commands encoded. |
| Geometry pipelines | One cache keyed by pass and by what the material and instance require (face culling; the alpha mode: opaque, masked or blended; for pulled passes whether the instance deforms; and which maps the material samples in the shader, `Variant::shader_sampled`, a bit a map binding, which compiles the shader path in for those bindings alone (`material_shader_sampled_maps`), so other materials and their other maps pay nothing for it, [Material samplers](#designs-that-span-stages); and whether a map it samples takes the second UV set and whether one takes a transform, `Variant::uv1` and `Variant::transformed`, each map's own bit read from its record, [Material map coordinates](#designs-that-span-stages); and whether it samples an occlusion map of its own or a specular or specular colour map, `Variant::occlusion_specular`, kept for the passes that read them, whose pipelines alone are created from programs that compose those maps' sampling provider, each map's own bit read from its record, so a material without them draws with the programs and pipelines it always did, [Binding tiers](#designs-that-span-stages), [D-87](decisions.md)), not a field per variant, and by the lit constants: whether the scene holds a rectangle light, whether it holds a decal, whether it holds a cookied light and whether a material has an iridescent film, a sheen or diffuse transmission, one value (`LitConstants`) that the world-space reflection trace's and dynamic GI trace's pipelines are keyed by too, with whether a material has an occlusion map of its own or a specular map (`occlusion_specular_maps_enabled`), which only those traces read and the geometry pipelines' keys leave out, so a scene without those maps traces what it did before them ([D-87](decisions.md)). A transmissive material, whatever its alpha mode, takes the blended pipelines (`Alpha::of`, from `SurfaceMaterial::blended`), which discard a masked one's cut-out texels by its material flag (an outline mask draws a masked one through the masked casters, a blended one through the plain casters); a transmissive volume (thickness above 0) culls its back faces whatever its side, as KHR_materials_volume says `doubleSided` does not apply to a volume boundary. The blended passes are keyed by whether the scene holds a transmissive material too, which compiles transmission and the masked discard in (`transmission_enabled`) only while it does, so that blended surfaces pay nothing for them otherwise, as the lit constants spare lit fragments a film. A masked material's pipelines discard the texels it cuts out, so opaque ones keep early depth. The CPU and GPU draw executors request the exact key when binding a direct or indirect draw, including a paired shadow draw. As in Bevy’s keyed `SpecializedRenderPipelines` cache (9d12036), only a requested key creates a pipeline. SGL3D creates it on first bind, or in the compile job a planning pass queued for that bind ([Program compilation](#shared-contracts)), and reuses it across frames, views and probe captures. An indirect command needs its pipeline even when GPU culling leaves it empty. The lit constants specialise the lit passes and the world-space reflection trace, so a scene without rectangle lights, decals, cookies, films, sheens or diffuse transmission pays nothing for their shading: they shade rectangles (`rect_lights_enabled`) only while the scene holds one, as Godot specialises its clustered pass on `cluster_has_area_light`, apply decals (`decals_enabled`) only while it holds one, sample spot lights' cookies (`light_cookies_enabled`) only while it holds a cookied light, as Godot specialises on `use_light_projector`, evaluate films (`films_enabled`) and sheens (`sheens_enabled`) only while a material has one, as Filament compiles iridescence and sheen only into a material that has them, and pass diffuse light through (`diffuse_transmission_enabled`: the transmitted lobe, its back-side shadows and indirect light) only while a material does, as Bevy compiles it only into a material that has it. A change of the lit constants, the diagnostics layers or `transmission_enabled` keeps the geometry pipelines of the current and the previous specialisation, so a constant that flips back finds its pipelines cached, and drops those of any older one. The world-space reflection and dynamic GI rendering trace caches likewise keep the current and previous `LitConstants`, including every ray form and (for reflections) reach compiled under them; one retention helper in `view::pipelines` owns their two-slot policy. A pipeline that traces (the world-space trace, the dynamic GI trace, the ray-traced shadow trace) is keyed by the ray form in effect too (portable, hardware baseline or hardware candidates) and composes the portable module, or the shared hardware module with that form's query module ([Hardware ray tracing](#designs-that-span-stages)); the world-space trace is keyed by its reach as well, a pipeline constant (`world_reach_all`) choosing between `Moving`'s pair of functions and `All`'s one. The lit shading library asks one function, `camera_shadow_mask`, for the mask's visibility of a light at the camera's pixel, and two provider modules define it: `shadow_mask.wgsl`, which reads the ray-traced shadow stage's mask and slot table at group 3 and which only the opaque stage's two-pass lighting pipeline composes, and `shadow_mask_none.wgsl`, which reports no slot and which every other lit composition (the fused pass, captures, blended surfaces, ray hits, the fog) composes; a program composes exactly one, which the layout test's validation of every composed program holds. The shadow-mask and contact-mask pipelines stay with their specialisation, since whether they run follows the scene's lights. The cache is keyed by the material's shader too (`PipelineKey::shader`): the pipelines of materials without one are created from SGL3D's program set, and each shader a material names has its own (`view::pipelines::programs`), its geometry program of each form and its caster program (`shading::programs`), each made when a pipeline first needs it, with pipelines for the passes, alpha modes, culls and deformed variants its materials need, all dropped once no material names it. A shader's masked casters draw its shaded masked entries, which carry what its surface function's context reads. A material with a shader keeps its `double_sided` as a volume too: KHR_materials_volume's rule binds glTF's volumes, and a game's shader shades either side by its context's `front`. |
| Sizes | Render size up to antialiasing, scene size after it, output size at presentation. Defined once by the renderer. |
| Scene colour | The composed frame is RGBA16F radiance, unbounded where it is written, so a texel holds +infinity where radiance passed binary16's range on a backend that rounds overflow to infinity. Every pass that reads it after composition, and the transmission copy before the blended draws, reads it at most 65504 in each channel, a finite frame unchanged: TAA and FSR clamp their input in their ports (sgl-post-fx DFX-46, FSR2's `PrepareRgb`), and depth of field, motion blur, post and the copy read it through `shading::scene_color`, the bound's one owner; a filter or blur whose result is not finite, which an infinite or NaN texel makes it, is taken again from bounded texels (`shading::scene_color_filter`, through which post and depth of field's prefilter filter it; motion blur's gather). Composition reads its inputs through the same owner: reflection source completion reads the lit colour and the ambient light within it at most 65504, so an over-range lit, emissive or ambient value composes as that bound, never as NaN through an occlusion share, infinity less infinity or a fog transmittance of 0. The exposure meter counts an infinite luminance in its top bin. Two readers deliberately take it unbounded: heat distortion, whose weight guard keeps infinity from becoming NaN and whose result the readers after it bound, and the frame probe, which classifies non-finite values. The contract bounds infinity only: a NaN texel is a defect of the pass that wrote it, which no single value would correct. |
| History | A stage owns its history, and every condition under which a stage or the renderer discards history, weakens it, withholds jitter or disregards a motion vector is an entry of [SGL3D temporal history](sgl3d-history.md): a rejection that is not listed there is a defect. The receiver pass keeps none: the surface is rebuilt in every frame it runs; nor does the transmission copy, made again in every frame that needs it, or the volume layers, drawn again in every frame that needs them from that frame's geometry. A view issues one reset: for `FrameInput::camera_cut`, for a `View::resize` that changed its targets, and for a frame that does not follow its own last finished frame, which is its first, one of another `Scene`, or one after a finished frame of the scene that did not render it. Content edits, lighting changes and material animation restart no history: each history rejects what changed by reprojection and clamping, as its upstream does (FSR takes a blended surface's changing shading from the reactive and composition masks blended surfaces write, and an opaque or masked surface's moving normal layers from the transparency and composition mask the transparent stage marks over it, and TAA takes them from the same masks and the reach of moving surfaces; an instance's change no motion vector describes, both from the footprints the transparent stage marks where it stood and stands (the register's M-23); elsewhere at rest TAA relaxes its rejection (the Frame's antialiasing item), so a change of lighting alone converges there over tens of frames); the scene's change tracking rebuilds bindings and instance motion and reports static edits to caches of static content ([Scene content](#scene-content)), nothing more. Camera history is the view's (S3D-4): the last submitted camera's unjittered view and projection, from which the `ViewData`'s previous matrices come, the jitter that frame applied, and its visibility mask, against which antialiasing finds groups that appeared or departed; a stage reprojects through them, with the jitter where it reprojects what was rasterized jittered, and keeps no camera of its own. The frame's history carries the scene's render origin, its summed moves as a value ([Scene content](#scene-content)). Each holder of state retained in the render frame records the origin that state is expressed in and, where the frame's differs, translates the state by the difference and records the frame's origin with it: the view its camera history, committed at `finish_frame` as that history is, as Filament keeps its antialiasing history in the user's world across its origin snaps; a stage what it retains (a shadow face's light and the poses of the moving casters it drew), committed as that state is. Repeating the step is idempotent, so an abandoned frame, which commits nothing, translates nothing twice: the next frame compares the same origins. What a stage keeps in screen space (colour, depth, motion, confidence, the fog's volume) needs nothing, and nothing restarts; a reset records the frame's origin with the new history. The dynamic GI stage's probe state is world-space history about each probe's centre and takes no view reset: the stage keys it on the scene identity and the lattice the volume it sees in prepare lies on, restarting when either differs (a scroll keeps the probes that stay, clearing those that enter) and after frames in which it did not run; the placement a frame scrolled to is committed with it. The ray-traced shadow stage's history (its temporal mask pair, and the denoiser's moments and filter history for the slots it denoises) is screen space, reset by the view's one reset, after a frame in which the stage did not run and when `Settings::ray_traced_shadow_quality` changes; a slot whose light changed restarts alone, through the slot table's restart bit, and a move of the render origin touches none of it. The cull stage's history is the camera's depth pyramid, its own last executed build, so it holds the last submitted frame's; the next frame's early phase reads it through the camera history's previous matrices and jitter and the object records' previous poses, and a reset frame, or one whose last submitted frame built none, reads none and culls by frustum alone; a mismatch costs time, not a surface, since the late phase tests again ([GPU draw lists](#designs-that-span-stages)). A material's shader parameter block and an instance's shader data of the last submitted frame are scene history, committed at `finish_frame` and uploaded before the next frame; the last submitted frame's time is view history, beside its camera (`HistoryFrame::previous_elapsed_seconds`), this frame's after a reset. **What a frame commits.** `render` commits nothing: the scene records what the frame draws, and each view and stage what the frame would leave. `finish_frame` commits those records, and nothing the game edited since. A frame rendered and not finished, whether or not its commands were submitted, commits nothing. When it is rendered again as the same frame (the same views, with the same stages in effect), each view's next frame continues every history from its last finished frame: nothing restarts, with two exceptions the register lists. FSR restarts (U-2), because AMD's context advances when a dispatch is recorded and cannot be taken back; and the fog does not reproject for one frame while its slice filter runs (V-5), because a submitted frame's filter overwrote the volume a retry would reproject. An unfinished render that differs in kind from the next is covered more narrowly: a reset holds until a frame is finished, so after an unfinished reset (a cut among them) the next frame resets too, whatever its `camera_cut` says (F-1); and a stage that did not run in the unfinished render restarts on the next frame where that render released its targets, as a finished frame without it would (F-4: the DiligentFX context, Crystal's histories, Velvet and world-space rays release theirs; ambient occlusion, the ray-traced shadows and FSR keep theirs and continue), and TAA and Crystal restart where that render rebuilt their context because its TAA flag differed from the context's (F-5). Otherwise an unfinished frame costs time: its shadow faces, acceleration-structure builds and fresh probes are made again. State a stage advances in place on the GPU (the exposure's adapted value, the dynamic GI probes) may be one submitted step ahead after it, which no frame reads as a discontinuity. Whatever a stage keeps on the CPU to describe its GPU history (its frame count, the half of each pair it wrote, slot assignments, seeds) it keeps as the last finished frame left it (`view::history::Kept`), never as the last render did; a stage whose pairs are indexed by the history's frame count or its kept run reads and writes the same halves when a frame is rendered again. |
| Settings | The renderer resolves requested settings into one effective configuration per frame. Stages read only that, and report why a choice could not run. `Settings::dynamic_gi` (`DynamicGiQuality`: `Off`, `Low`, `High`; `High` by default) is the dynamic GI volume's quality tier: the most rays a probe traces a frame, Wicked's 256 at High; the volume's placement is content, and everything else about it is SGL3D's (S3D-6); it resolves to `Off` on a device of the Basic binding tier, reported by `Renderer::dynamic_gi_in_effect` ([Binding tiers](#designs-that-span-stages)). `Settings::hardware_ray_tracing` (`bool`, `false`: off by default and in every preset, the game opts in, the owner's decision, [D-28](decisions.md)) traces every scene ray through the device's acceleration structures where it has ray queries, else through the portable BVHs; `Settings::ray_traced_shadows` (`bool`, `false`: off by default and in every preset, as hardware ray tracing is, [D-28](decisions.md)) gives the camera's opaque surfaces ray-traced shadows while hardware ray tracing is in effect, reported by `Renderer::ray_traced_shadows_in_effect`, the maps shadowing them without it ([D-30](decisions.md)), and `Settings::ray_traced_shadow_quality` (`RayTracedShadowQuality`: `Preset`, `Low`, `High`; `Preset` by default, Low on `RenderPreset::Low` and High on `RenderPreset::High`, the two tiers) is how far the denoiser filters them while they run, and nothing else, the owner's decision ([D-29](decisions.md)): every slot's light in three filter steps at High and two at Low ([D-101](decisions.md)); `Settings::world_space_reflections` (`WorldSpaceReflections`: `Off`, `Moving`, `All`; `Off`, and no preset turns it on) is what world-space rays fill the screen-space method's misses with, `All` meant for the hardware path and allowed on the portable one ([Reflections](#designs-that-span-stages)). `Renderer::ray_tracing_in_effect` and `ray_tracing_error` report the hardware path as `antialiasing_in_effect` and `fsr_error` report FSR ([Hardware ray tracing](#designs-that-span-stages), [Ray-traced shadows](#designs-that-span-stages)). `Settings::occlusion_culling` (a `bool`, off by default, as Bevy's `OcclusionCulling` is opt-in, until a net saving measured on the consumer's routes records otherwise) runs the two-phase occlusion test between the opaque stage's depth parts, in either form, with its pyramids, a cost that pays only where a frame submits much hidden geometry, which the game knows: on Apple's tile-based GPUs, which discard hidden fragments before shading them, #24's oracle found a saving in a large open view and none on a walk or in a cave, and the real culling cost 0.2–0.5 ms a frame natively on Metal on all three while saving 0.9–1.4 ms in Chrome over a large window seen from the ground; off, the GPU-built views draw everything their frustums hold. Which views build their lists on the GPU is SGL3D's ([GPU draw lists](#designs-that-span-stages)). `Settings::volume_paths` (a `bool`, on by default and in every preset) allows the volume layers: three depth passes over the meshes of the blended materials whose shader reads its volume path, in frames whose blended list holds one, and three depth targets of the render size, held from the first such frame until the setting is off; off, or on a device of the Basic binding tier, reported by `Renderer::volume_paths_in_effect`, no layer is drawn or allocated and `scene_volume_path` reports `VOLUME_NONE`, so those shaders take their own fallback ([Programmable surfaces](#designs-that-span-stages), [D-41](decisions.md)). |
| Timing | Every pass belongs to its stage's timing group. The transparent stage's volume layers are its `volume layers` group. A stage records a run of compute dispatches that no encoder command divides through `view::compute_groups`: in a frame given a `GpuTiming`, a pass for each turn of a timing group, since a pass takes its timestamps from its descriptor and WebGPU writes none within a pass; in an untimed frame, one pass for the run ([D-184](decisions.md)). Volumetric fog, Velvet, the dynamic GI update, ray-traced shadows and world-space reflections' rays and denoise record so; ambient occlusion, one group, is one pass in either. A timed frame therefore records more compute passes than the frame a game ships. |
| Diagnostics | Behind the `diagnostics` feature. Switches are `Settings::diagnostics`, resolved into the effective configuration, never environment variables; observations return to the game, and the library writes no files. Every layer writes to the GPU, creates buffers (with contents or without; creating or growing a geometry slab or the ray source counts as a creation, and its copy as a growth), prepares and places models and builds instance BVHs through `counters`, a leaf module that counts them on the calling thread with the feature (`diagnostics::counters`) and passes straight through without it; `Scene::diagnostic_resources` and `View::diagnostic_draws` report the buffers content holds (the candidates, chains and sets among them) and each view's draws as encoded; the hardware path's BLAS builds, compactions and TLAS builds count through `counters` too, and `diagnostic_resources` reports the BLASes it holds and their triangles: wgpu 30 reports no acceleration structure's size. `geometry_stats_for_model` reads back each candidate's visible sections under this feature. The `culling` layer makes both builders submit every level-selected draw, the GPU's cull accepting every candidate and section. `View::diagnostic_view_times` reports the CPU time each camera and cascade list took to build and to record. `Diagnostics::dynamic_gi` observes the dynamic GI stage: an observed frame traces through the trace's portable program with its BVH walks counted (`ray_observation_enabled`), a pass sums them, and `Renderer::take_dynamic_gi_reports` returns each observed frame's probes, rays, visits, budget stride and what kept the volume awake, numbered by the frames the renderer finished before it, read back without blocking; at most 8 readbacks wait, and the next report counts the observed frames skipped past them. Off, the stage runs its plain trace program and counts nothing. |
| Shader contract | `shading/shader_contract.wgsl` declares what a game's module (`Scene::add_shader`) takes and returns: `MaterialVertex` (position, normal, tangent, UV, colour, the mesh's per-vertex `shader_data`, and `custom`, which the vertex function passes the surface function interpolated; `varying`, WGSL reserves), `VertexContext` (the pose, the instance's data, the time, the phase within the hour material animation repeats over, and whether the evaluation is the last submitted frame's), `MaterialSurface` (base colour with coverage in its alpha, emission, metallic, perceptual roughness, the mapped world normal, occlusion, specular, clearcoat and its roughness, transmission, thickness, attenuation, IOR and dispersion) and `SurfaceContext` (position, geometry normal, view (`pbr_view`), UV, colour, `custom`, the instance's data, the pose and its axis scales, time, phase, front, pixel and view depth). The module defines `struct ShaderParams`, a uniform block of at most `SHADER_PARAMS_MAX_BYTES` (4096), `fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex` and `fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface`, and from `material_surface` may call the scene depth functions (`scene_depth_available`, `scene_depth`, `scene_depth_behind`, and `scene_volume_path`, which returns a `VolumePath`: its `length` and its `bound`, one of the `VOLUME_*` constants the contract declares), and `SCENE_DEPTH_FAR`, what they return at the sky, and `projected_view_depth` from `shading/view_depth.wgsl`, which the HDR effect contract shares; nothing else SGL3D declares is its contract. A program composes exactly one shader provider, `shader_default.wgsl` (functions that return their argument) with `shader_inputs_none.wgsl` (a zero parameter block and zero instance data, no binding, and a `Fragment` without a game's interpolants), or the game's module, last, after `shader_inputs_bound.wgsl` (group 2's two parameter blocks and group 1's instance shader data, and a `Fragment` that carries `custom` and the instance's data), and exactly one scene depth provider, `shader_scene_depth.wgsl` for a game's shader's blended draws on the Extended tier and `shader_scene_depth_none.wgsl` for every other. `shading::programs` composes the geometry program of each `GeometryForm` (plain; the opaque stage's camera lighting's with what it binds at group 3, the shadow mask's or contact mask's provider; a game's shader's blended draws', with scene depth) and the caster program, for `view::pipelines` and `add_shader`'s validation alike. `add_shader` (`shading::shader::validate`) records whether `material_surface` reaches `scene_volume_path`, itself or through a function it calls (the shader reads its volume path, which draws its materials' meshes into the volume layers), and refuses a module with the typed `ShaderError` and adds nothing: a directive; a name SGL3D's programs on either binding tier declare, or a WGSL predeclared type, enumerant or built-in function, which a module-scope declaration would replace in SGL3D's calls (naga resolves the module's own names first); a parse or type error against the contract alone; a module-scope variable, binding, override or entry point; a missing or mis-signed function or `ShaderParams`; `discard`; a scene depth function reached from `material_vertex` (scene depth is the surface function's, and its binding the blended draws' fragment stage's alone); a derivative, or a call of a function that takes one, within control flow or after a `return` within it (`shading::shader::derivatives`: WGSL allows derivatives only in uniform control flow and browsers refuse a program that may take one elsewhere, where naga accepts it, so a conservative form of the rule that needs no uniformity analysis); a loop that is not counted, or a function one call of which makes more than `SHADER_LOOP_BUDGET` (256) iterations (AR-12); parameters over the limit; or any program of the device's tier that naga, with the validation flags wgpu creates modules with and only the capabilities SGL3D's programs need, rejects, so a pipeline later created from an accepted module cannot fail WGSL validation (the programs with the occlusion and specular maps' fallback provider: their sampling provider differs only in function bodies that name SGL3D's own declarations, all reserved, and the layout tests validate it with a game's module). `Scene::shader_parameters_layout` returns naga's layout of `ShaderParams` for the game's Rust mirror ([Programmable surfaces](#designs-that-span-stages)). |
| HDR effect contract | `shading/hdr_effect_contract.wgsl` declares what a game's HDR effect (`Scene::add_hdr_effect`) takes: `EffectContext` (the pixel's `uv` over the frame, `pixel` and the frame's `size` in scene-size pixels, its `view_depth` and its `distance` along the view ray in metres to the surface, the Surface contract's depth, `SCENE_DEPTH_FAR` at the sky, the ray's unit direction `ray` and the `eye` in the render frame, the frame's `exposure` multiplier, `time` and `phase`, as the shader contract's), and the functions it may call, `effect_color`, `effect_view_depth` and `effect_distance` at a `uv`, which SGL3D maps to the antialiased frame (bilinear over texels within `SCENE_COLOR_MAX`, clamped to its edge) and to the render-size depth texel under it (unfiltered), so an effect needs no render scale under FSR. Depth becomes view depth through `projected_view_depth` (`shading/view_depth.wgsl`, any projection), the one owner with `SCENE_DEPTH_FAR` that the shader contract shares; a distance is the view depth over the ray's cosine with the view axis, from the eye under a perspective projection and from the camera's plane under an orthographic one. The module defines `struct EffectParams`, a uniform block of at most `HDR_EFFECT_PARAMS_MAX_BYTES` (256, which `FrameInput::hdr_effect` carries by value), and `fn hdr_effect(color: vec3<f32>, ctx: EffectContext, params: EffectParams) -> vec3<f32>`: `color` and the result are linear scene-referred RGB before exposure, in the lights' units, the result bounded to 0..`SCENE_COLOR_MAX` with a channel that is negative or not finite read as 0, so nothing after it spreads one. The program is `shading/hdr_effect_pass.wgsl`'s pass with the game's module composed last (`shading::hdr_effect::program`), one for both binding tiers. `add_hdr_effect` refuses a module with the typed `ShaderError` and adds nothing on the shader contract's grounds that apply (a directive, a taken name, a parse or type error against the contract alone, a module-scope variable, binding, override or entry point, a missing or mis-signed function or `EffectParams`, `discard`, a derivative outside uniform control flow, a loop that is not counted or a call over `SHADER_LOOP_BUDGET` (AR-12), parameters over the limit, or a program naga rejects), through the one validator the shader contract's modules take (`shading::shader::validate`, a `Contract` each). |

WGSL is composed from named modules by one function, `shading::compose`: each
module declares the modules it uses, and a program is their concatenation in
dependency order, each once, with any `enable` directive a module declares
hoisted to the program's head, where naga alone accepts it. The layout test
also parses and validates every composed program and checks that it holds
exactly the entry points its pipelines are created with: a constant beside
the module that declares each entry point names it, and the pipeline code and
the test use it. A
shader file holds its entry points and its stage's own
code; it does not redeclare a struct, binding or function another module owns.
A game's shader module is no named module: `shading::programs` appends it
last, after everything it may use, and refuses a directive in it.

## Designs that span stages

- **Lights.** The `Scene` holds point, spot and rectangle lights as
  [scene content](#scene-content); directional lights and the hemisphere fill
  are typed frame input. Each scene light says whether it is baked, in which case it
  lights only receivers without baked lighting, as Godot's `BAKE_STATIC`
  lights skip only lightmapped meshes: moving instances, and static receivers
  with no baked map because baked lighting is off, or their material is not
  lightmapped and either no irradiance atlas is installed or their lightmap
  UV is unassigned ((0,0) or negative). A chart's black outside its cropped
  bounds is part of its bake. Baked diffuse makes that determination once,
  per receiver and never from where a fragment falls in its chart, and the
  light loop and any shadow that follows a baked light use it. Each scene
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
  candidate for both ([D-183](decisions.md)). Captures and ray hits use a
  culled list: a capture every light that is on, ray hits the lights that
  reach the camera's view, as Wicked Engine's do, and the dynamic GI probe
  rays' hits a world-space grid over the box about the volumes' extents
  (`Clusters::grid`, at most 2,048 cubic cells): each cell lists the lights
  whose range reaches it and the decals whose box overlaps it, and a point
  outside the cells takes one more cluster of all that reach the box
  ([D-177](decisions.md)).
- **Decals.** The `Scene` holds decals and the images they project as
  [scene content](#scene-content): each decal's record at its identity's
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
- **Shadows.** Local lights share one 2D depth atlas. The casting lights
  that reach the camera's view are placed by screen coverage, as Godot's
  quadrant atlas places them; lights without room are unshadowed and
  counted. A point light and a spot wider than a cube face have six cube
  faces, of which a spot draws those its cone reaches; a narrower spot one.
  A rectangle has a point shadow from its centre, as Godot shadows area
  lights, drawn in the cube faces that see the half-space in front of it. Each face caches its static instances in a
  static layer, in a second atlas of the same layout. A frame copies a face's
  layer and draws its moving instances over it only when they entered, left,
  moved or deformed; it redraws the layer when a static edit's bounds reach
  it (its light's range, then its face's frustum), or the visibility mask
  or a material's caster values make it stale, or what the shaders of the
  static casters that reach it read changed, where a casting material's
  shader may change what it casts (`Material::shader_casts`): its
  parameters' revision, and the frame's time where the shader reads it
  (`time` or `phase`, found in its module at `Scene::add_shader`, as Godot
  b130438's `is_animated()` reads its code), or a masked shader's mapped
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
  game's. Every cascade map size is a power of two, so the texel size, a
  whole-metre diameter over it, is exact. Each
  cascade is a view with its own draw list in one layer of a depth array. A cascade's
  casters are culled without its near plane and drawn with unclipped depth
  (emulated where the device lacks `DEPTH_CLIP_CONTROL`), so a caster
  between the light and the cascade still casts: one within the pancake at
  its own depth, one beyond it at the near plane's. The camera's surfaces
  take the cascade at their view depth and blend into the next across the
  overlap; a probe capture fits its own cascades about its centre, and its
  surfaces and ray hits take the first cascade that holds them. Shadow views
  render through the common draw-list path. A move of the render origin
  ([Scene content](#scene-content)) leaves every static layer valid: a layer
  is depth from its light, and a face's view is rebuilt from the translated
  light; the cascades snap their texel grid about the frame the scene was
  created in: the scene's summed moves are taken into light space in double
  precision and reduced modulo the texel size, as Filament computes its
  snapping reference from its world origin in double, so a move shifts no
  shadow texel and the sum's magnitude costs none.
- **Ray-traced shadows.** While hardware ray tracing is in effect
  ([Hardware ray tracing](#designs-that-span-stages)) and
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
  inside the opaque stage's two-pass form ([Frame](#frame)): the renderer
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
  wgpu 30), and the **slot table**, a uniform naming each slot's light,
  whether its history restarts and whether its light is baked, both lent
  to the lighting pass at its group
  3 ([Bind groups](#shared-contracts)); the lighting pass's camera surfaces
  take a light's slot visibility in place of its map through the one
  shadow-opacity blend ([Lights and shadows](#shared-contracts)), and the
  maps stay for everything else: the fog, blended surfaces, probe captures,
  ray hits, the lights the mask does not hold, and the fallback. A frame
  draws each map only while something in it reads it
  (`renderer::effective::shadow_maps`, D-132): the cascades unless the mask
  holds the directional light and the frame has no fog, no world-space ray
  hits, no blended surface in the camera's list and no material that passes
  diffuse light through; the local atlas's faces on the same terms, where
  the slots hold every light the atlas places (fifteen at most) and the
  scene holds no live probe, whose refresh samples the frame's atlas. A
  frame that leaves the atlas unread still places and ranks its lights,
  which the slots follow, but draws no face and places no shadow in its
  records, and the atlas's cache keeps what the atlas holds (the history
  register's S-36). A planning pass draws both, so their programs are ready
  for a frame that reads them; a probe capture draws its own. Slot 0 is
  the directional light with the frame's cascades; slots 1 to 15 go to the
  casting local lights that reach the camera's view in the local atlas's
  own ranking, a value the renderer passes from the atlas's plan, so a
  light with a slot is one the atlas places too, and a light keeps its slot
  while it is seen, as it keeps its atlas slots, so the slot's history is
  one light's (the slots therefore hold the longest-seen lights, not
  always the highest-ranked: a stable history is worth more than rank); a
  freed slot goes to the highest-ranked light without one
  and restarts. Wicked's slot is the light's index among the first sixteen
  of its sorted entity array (76–84); SGL3D's lights have no such order.
  The trace runs at half resolution (Wicked's `DOWNSAMPLE` 2) and casts,
  per pixel and per slot whose light reaches the surface (a point or spot
  within its range, a spot within its cone, every light on the lit side;
  97–210) and, for a baked light (`Light::baked`), whose surface takes
  baked lights, one visibility ray from the surface position with Wicked's
  `TMin` of 0.01 to the light (a directional light to infinity, 117), with
  no receiver exclusion, since the two-pass form writes the source identity
  in the lighting pass, after the trace, and Wicked uses none (its `TMin`
  alone keeps a ray from its receiver), under a third side policy,
  `SCENE_SIDES_SHADOW`: a single-sided material occludes only when met
  from behind, a double-sided one from either side, which is the maps' rule
  in a ray's terms (a shadow map draws a single-sided caster's front faces
  from the light, so a ray from the receiver meets that caster's back) and
  Wicked's `RAY_FLAG_CULL_FRONT_FACING_TRIANGLES` (227), applied by the
  shared predicate as every side policy is. The directional light's rays
  take it as `SCENE_SIDES_DIRECTIONAL_SHADOW`, which also passes every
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
  zero visibility out of its lit neighbours' upsample. A baked light lights
  only the surfaces that take baked lights, the moving instances and the
  static ones without baked lighting (`takes_baked_lights`, which the
  lighting pass and the dynamic GI volume's probe hits apply), so the
  trace casts no ray toward it at a surface with baked lighting, which on
  the consumer's tunnels was most of the rays (#227): the G-buffer records
  whether a lit surface takes baked lights ([G-buffer](#shared-contracts)),
  from the lighting pass's own function on the same surface, and the slot
  table a bit for each slot whose light is baked, which the slots set each
  frame from the scene's light, a slot whose light turns baked or live
  restarting. Such a slot holds 1 there wherever the light reaches, the
  stage's decision (RD-2): Wicked traces no static light live (every
  static light, directional, point, spot or rectangle, gets a zeroed
  culling sphere, 4323a33 `wiRenderer.cpp` 4785, 4884–4889, 4969 and
  5051, so light culling never lists it, `lightCullingCS.hlsl` 384, and
  its upsample skips static lights, `rtshadow_upsampleCS.hlsl` 91), and
  none of the engines checked (Wicked, Godot) skips a light per receiver
  inside a denoised mask. No lighting at the pixel reads the value, but the
  upsample, which weighs a texel by depth alone, and the denoiser, whose
  tile classification clamps history to a neighbourhood that ignores depth
  and whose filters weigh a similar depth and normal fully, carry it onto
  receivers beside it that do take the light, a moving instance's edges
  over a lightmapped floor or one a few pixels across: 1 there is what most
  of that floor's rays found under the light, where 0 would darken those
  edges and take the light from a small receiver, and a 1 carried onto a
  pixel the light does not reach is multiplied by a lighting term of 0. The
  unlit pixel's treatment, the sky's depth for the passes after, cannot
  serve: depth is one per pixel, and the pixel still takes the directional
  light's and the live lights' slots. Should captures show the fill
  carried visibly, the alternative is to exclude a receiver per slot, its
  flag carried to the upsample and a lane's `IsShadowReciever` in the denoiser's
  port. The end of the ray is drawn on the light (Wicked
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
  specular highlights ([Surface shading](#shared-contracts)). A ray toward a point or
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
  port's lane types), and its steps, its last pass and whether a pass
  writes a cleared tile are pipeline constants (upstream's second pass of
  three alone does not, its target holding the classification's value, so
  that two passes end in one that writes it); the word is a uniform of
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
  word holds none of its memory ([D-146](decisions.md)); the tile masks, the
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
  15 (and 1 to 3 at Low), is not taken ([D-101](decisions.md)): a soft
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
  ([D-146](decisions.md)). The denoiser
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
  ([History](#shared-contracts)), restarting after a frame in which the
  stage did not run. The browser has no ray queries and never runs it; a
  device without them, or the setting off, keeps the maps and reports it
  (`Renderer::ray_traced_shadows_in_effect`, which reports the setting in
  effect: on, with hardware ray tracing in effect). The maps are the
  stage's path without hardware ray tracing ([D-30](decisions.md)): its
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
  wgpu marks experimental ([D-28](decisions.md)).
- **Contact shadows.** While `Settings::contact_shadows` is not `Off`, a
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
- **Opaque and masked surfaces.** Direct, baked and ambient light are computed
  in the forward pass, never from the G-buffer; environment specular and
  reflections are computed from it. Ambient occlusion is applied after the
  forward pass, by source completion, to the ambient light (environment
  diffuse and the hemisphere fill, or the irradiance volume's or the
  dynamic GI volume's irradiance where it stands in for them) that the pass
  records apart: its diffuse share by the multi-bounce of the visibility
  (below), and the specular multiple
  scattering it carries by the base lobe's specular occlusion, as Filament
  ef1a133 occludes its energy-compensated specular
  (`surface_light_indirect.fs` evaluateIBL), as completion
  already occludes environment specular. The visibility it applies is the
  lesser of the frame's ambient occlusion and the material's occlusion map,
  which the G-buffer's F0 records ([G-buffer](#shared-contracts)), as
  Filament ef1a133 (`surface_light_indirect.fs` evaluateIBL), Bevy 9d12036
  (`deferred_lighting.wesl`) and Godot b130438 take `min(ao, ssao)`; a
  frame without ambient occlusion takes the material's alone. The baked
  diffuse light of a lightmap, an atlas chart or a moving instance's
  ambient cube, which the pass adds to the ambient light but records apart from it ([D-56](decisions.md)), the material's occlusion occludes in the pass itself, in
  every view, its multiple scattering by specular occlusion, as three.js 0.185.1 (`NodeMaterial.setupLightMap`,
  `PhysicalLightingModel.ambientOcclusion`) and Godot b130438
  (`scene_forward_clustered.glsl`) occlude a light map by the occlusion map;
  the frame's ambient occlusion does not, a bake holding its own, as Bevy
  9d12036 adds its lightmap unoccluded (`pbr_functions.wesl`). Bevy, Godot, Filament and Wicked
  occlude only indirect light by default (Bevy 9d12036
  `pbr_fragment.wesl:538-548`, Godot b130438
  `scene_forward_clustered.glsl:2100-2267`, Filament ef1a133
  `surface_light_indirect.fs:780-812`, Wicked 4323a33
  `lightingHF.hlsli:49-50`), an additive term, so occluding it after shading
  equals occluding it in shading; Bevy's deferred path does it in a screen
  pass over its G-buffer (`deferred_lighting.wesl:65-77`). Their forward paths
  occlude while shading, after a depth prepass; SGL3D draws none, since on the
  consumer's route a prepass costs more than it saves (#393). Occluded
  ambient diffuse light, the baked diffuse light included, bounces between
  the surfaces that hide it: it takes GTAO's multi-bounce of its visibility
  on the surface's diffuse colour (Jimenez et al. 2016; Filament ef1a133
  `surface_light_indirect.fs:811`, `multiBounceAO(diffuseAO,
  pixel.diffuseColor, Fd)`; Bevy 9d12036 `deferred_lighting.wesl`,
  `ssao_multibounce`; Godot's `MULTI_BOUNCE_OCCLUSION_ENABLED`), which
  `occlusion_diffuse` in `shading/occlusion.wgsl` alone owns
  ([D-110](decisions.md)). The pass applies it on each channel where it
  occludes; completion, which has no albedo in the G-buffer, on the one
  albedo the pass records in lit colour's alpha
  ([G-buffer](#shared-contracts)): the diffuse colour's mean weighted by
  the ambient diffuse light it bounces (`occlusion_albedo`), which keeps
  the occluded light's luminance where the fit is not clamped. A masked
  material is opaque with a discard, applied in every geometry pass, in
  shadows and at ray hits: Bevy's `alpha_discard` and its shadow casters'
  (`MAY_DISCARD`), after a fragment's last derivative. The portable ray
  traversal's one acceptance predicate rejects cut-out texels, so nearest,
  any-hit and visibility queries agree.
- **Blended surfaces.** Sorted, in the transparent stage, writing no depth,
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
  The premultiplied state is the geometry `Blended` passes' alone: mist and
  additive effects keep their own blending. They cast no shadow
  and rays pass through them, as Godot leaves alpha-pass materials out of its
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
  showed inside it ([D-116](decisions.md)); its transmittance is the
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
  effect ([Programmable surfaces](#designs-that-span-stages)).
- **Receivers.** A blended material the game marks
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
  keeps its specular ([Blended surfaces](#designs-that-span-stages)); the
  transmitted background is blended under it, undistorted; what is seen
  through a receiver reprojects and blurs by the receiver's motion, so a
  receiver that moves against its background trails the background, not its
  reflection (HDRP leaves that per material; SGL3D decides it once); the
  trace sees this frame's reflection input, so a receiver reflected in another shows
  its probe specular; world-space rays do not fill a receiver's misses;
  additive effects and mist never receive. A transmissive receiver (a
  `Blend` one) composes both: the method's result into its traced lobe, and
  the light transmitted through it from the copy, which under it holds the
  opaque surface with its fallback specular. A receiver with a shader is
  the surface its vertex function places, its traced lobe the normal and
  roughness its surface function gives, and its motion from the vertex
  function's two evaluations
  ([Programmable surfaces](#designs-that-span-stages)).
- **Reflections.** Velvet and world rays share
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
  weights wherever hits and misses mix ([D-120](decisions.md)). The
  accumulated hits are the mip chain's first level: each half of Velvet's
  history pair holds the chain in the frame that writes it, and the stage
  reads the surface depth itself at full resolution, with no copy of either.
  The chain and the history hold the levels Velvet's mip level reaches
  below its cutoff (`velvet::targets::reachable_mips`), its hi-z every
  level, which the trace walks; each chain records its levels as the
  dispatches of one compute pass ([D-181](decisions.md)).
  Environment and probe specular always apply: source
  completion adds them to the main view's opaque surfaces from probes culled
  per screen tile, and captures, ray hits and blended surfaces add them in
  shading from the probes a world grid, built when the probes are installed,
  lists for their cell.
  The collection lists baked probes first, then live ones
  ([Scene content](#scene-content)), in one cube array and one metadata
  buffer, whose `counts` hold the total and the baked count. Tile-culled
  receivers walk every probe. Receivers without tiles walk their grid
  cell's baked probes, then the live probes, at most `MAX_LIVE_PROBES`
  (AR-12): the world grid covers baked probes only, so moving a live probe
  writes its record and rebuilds nothing. With a live probe the array is
  `Rgba16Float`, which the renderer can write, so compressed baked probes
  and live ones are refused together, and no binding is added: `Basic`
  keeps its 16 sampled textures.
  Completion first takes the share of each surface's ambient light that
  its visibility, the lesser of its material's occlusion and the frame's
  ambient occlusion, hides out of the opaque colour (the diffuse share
  linearly, the multiple scattering by specular occlusion), and occludes the
  specular it adds by the same visibility; full visibility occludes
  nothing. Captures, ray hits and blended surfaces have no ambient
  occlusion: `shade_lit` occludes their ambient light and environment
  specular by their material's occlusion alone. Where the irradiance volume or the dynamic GI volume lights a surface, its sky
  visibility multiplies the visibility that specular occlusion takes, in
  completion and in lit shading's environment specular alike, so captures
  and ray hits take the sky's visibility alone
  ([Irradiance volume](#designs-that-span-stages)). A
  screen-space method traces the surface ([Surface](#shared-contracts)),
  converted at its adapter, and returns premultiplied radiance and
  confidence ([D-17](decisions.md)); world-space rays, from the opaque
  surfaces, fill its misses and skip pixels under a receiver; one
  composition adds the opaque lobes, and under a receiver gives the opaque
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
  which completion and composition, lit shading (probe captures, ray hits
  and blended surfaces) and the G-buffer's traced normal and roughness call.
  A screen-space method's cutoff has one owner, which its trace, its
  temporal pass and composition read.
  Every lobe's response takes the reflectance at grazing incidence (F90)
  KHR_materials_specular defines, the specular strength mixed toward 1 by
  metallic (`surface_f90`), as Filament ef1a133's specular-factor path
  defines it (`surface_shading_lit.fs` 81–92) and three.js 0.185.1
  (`MeshPhysicalNodeMaterial.setupSpecular`) applies it to its environment,
  multiple-scattering and rectangle-light terms (`PhysicalLightingModel`);
  direct and rectangle lights take it too; the G-buffer's material target records it for
  completion and composition ([G-buffer](#shared-contracts)). The coat's is
  1.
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
  tracing](#designs-that-span-stages)) and allowed on the portable one at
  the cost its BVH walk takes, every ray walking the static BVH where
  `Moving`'s rays walk it, any-hit, only up to a moving hit (#23's
  world-ray workload: the
  trace 2.2 times `Moving`'s on the portable path, 1.2 times on the
  hardware path). Both reaches write the same targets, shade a
  hit through the one function and compose by the one formula.
  World-space rays are traced only where a tracing pixel needs one, as
  AMD FidelityFX SSSR traces its rays (SDK 1.1.4, c6efa6b,
  `ffx_sssr_classify_tiles.h` `ClassifyTiles`,
  `ffx_sssr_prepare_indirect_args.h`, dispatched as `ffx_sssr.cpp`
  684–687) and its Hybrid Reflections sample its hardware rays
  (`Intersect.hlsl` 273–300): a classification pass, a workgroup a tile
  of 8 by 8 tracing pixels, writes every tracing pixel's miss, lists those
  whose jittered receiver needs a ray (traced, its fallback taking a share
  of the lobe, 1 − confidence × fade by composition's formula, so a
  confident receiver in the roughness fade still traces, not under a
  blended receiver) in a ray list with one count
  increment a workgroup; a one-thread dispatch in the same pass turns the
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
  route that traces no world-space ray ([D-181](decisions.md)).
  A ray's direction and the density it is drawn with have one owner,
  `world_reflections_lobe.wgsl`: the density is the reflected direction's,
  capped at binary16's largest value, which the resolve divides the ray's
  BRDF by. The resolve's first tap is the texel's own ray, its others are
  scattered about the texel's centre over a footprint that starts at
  nothing at roughness 0, and its tone map weighs a ray's coverage with
  its radiance ([D-119](decisions.md)).
  A planar reflector's picture is a third method
  (`stages/reflections/planar`), in the frames the view shows a reflector
  ([Frame](#frame), "Planar reflections"), in two steps about the
  screen-space method and before world-space rays ([D-128](decisions.md)).
  Before the screen-space method's inputs are converted, one pass draws the
  camera's opaque sets of the materials that name each reflector the view
  shows again, at the surface depth, tested equal, into the view's planar
  coverage mask (`GeometryPass::PlanarCoverage`, one more fragment entry of
  the plain geometry program): one R8 target at the render size that holds,
  at each pixel, the place among the reflectors the view shows (1 to 255)
  of the one whose surface is the surface there, and 0 everywhere else, a
  blended receiver over a reflector included; a draw's fragments write 1
  and its blend constant scales that to the place, so every reflector
  shares one pipeline. `shading::planar_coverage` owns the mask's format,
  its encoding and its one WGSL reader. Each screen-space method's adapter
  reads the mask and hands its method a covered pixel at roughness 1, which
  neither traces (`post_fx_inputs.wgsl`, `godot_reflections_inputs.wgsl`):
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
  Composition and its formula are
  unchanged: the traced lobe takes the result under the selected reflection
  method's cutoff and fade (`Effective::trace`) whether or not that method
  runs, completion leaving it that lobe's environment specular as it does
  for a screen-space method, and world-space rays find the pixel confident
  and trace nothing there, and fill what the border's fade leaves. In those frames the surface is marked in the
  view's temporal composition mask (`FrameViews::mirrors`, the register's
  M-16), its picture moving while its own motion stands still. The picture is not filtered for roughness. Its
  group is its own (the mask, the picture, its depth, the G-buffer's
  depth, normal and material), the same on both binding
  tiers; lit group 0 and group 2 are unchanged. Ray hits, dynamic GI and
  probe captures and live probe refreshes (which render no reflected view)
  shade a reflector's material as authored, with its fallback; the tile
  cull holds for baked and live probes alike, which share the collection.
  Another method plugs in beside the existing ones.
- **Deformation.** Skinned and morphed positions reach every geometry pass the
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
  Bevy's ray-traced scene leaves out meshes with joints; the hardware path
  builds it a BLAS over its deformed positions after each deform, as
  Wicked refits its skinned meshes, so its rays see it
  ([Hardware ray tracing](#designs-that-span-stages)). A material's vertex
  function then places the deformed vertex, in every pass that draws it
  ([Programmable surfaces](#designs-that-span-stages)).
- **Programmable surfaces.** A game's shader (`Scene::add_shader`; D-35)
  is one WGSL module that a material names, which SGL3D composes into its
  own programs ([Shader contract](#shared-contracts)): never a pipeline,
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
  Volume paths ([D-41](decisions.md)): the same provider gives a blended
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
  copy of that depth ([D-116](decisions.md)). Their passes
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
  path; a game that needs it covers it with its own effect, such as a fog
  volume while the camera is inside. What does not see the shader:
  rays (world-space reflections, dynamic GI, ray-traced shadows
  and the hardware path's BLASes) see the rest geometry and the plain
  record, as no reference engine's rays evaluate a material's functions,
  and a masked shader whose coverage differs from its base map's is cut out
  of rays by the map; probe captures hold the capture's instant; and a
  static instance's local-light shadow layers hold the displacement at
  their draw, while the cascades, drawn every frame, animate.
- **Fog.** One participating medium per frame (`FrameInput::fog`), with the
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
  by the frame's opaque depth ([D-179](decisions.md)): a pixel reads the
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
  volume's air before it ([Frame](#frame), "Planar reflections"). The
  integrated volume is the frame's one fog: group 0 lends it, with its
  layout in `Frame`, to the draws that fog themselves (blended surfaces,
  glow and mist) through `shading::fog`, additive glow taking its
  transmittance alone ([D-44](decisions.md)), and source completion samples it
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
- **Sky.** A frame's environment is nothing, one of the scene's maps or a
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
  the sky it holds ([D-179](decisions.md)). The
  step and the atlas's revision advance when a frame is finished. The dynamic
  GI volume takes a changed revision as a changed environment (D-62: one
  environment format and a bounded step a frame, not Bevy's second cube format
  refiltered whole every frame). Its aerial perspective, the air's haze over
  distance, joins the frame's one fog volume ([Fog](#designs-that-span-stages)).
- **Temporal.** Geometry writes unjittered motion. Jitter is applied to the
  projection by the antialiasing in effect, and every history resets together.
  Every temporal consumer (the screen-space method's accumulation, TAA,
  FSR, motion blur) reads one surface depth and motion
  ([Surface](#shared-contracts)), so a receiver's pixels reproject by the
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
- **Exposure.** Lighting stays linear HDR to the tone map. One exposure value,
  a 1×1 texture the exposure stage writes and the renderer passes on, feeds
  FSR, bloom's first downsample (its Karis weights and floor, D-113) and the
  tone map. Automatic exposure keeps its adapted correction as
  history, which takes its target when history restarts and when automatic
  exposure follows a fixed one; that switch remains pending until
  `finish_frame`, so an abandoned encoder cannot consume it. Its weighted log-luminance histogram counts
  near-black samples (below 2^-8 after authored stops) in the 10-90%
  percentile positions, but excludes their bin from the average. An empty
  average takes the minimum log2 luminance, -8 ([D-46](decisions.md)).
- **Irradiance volume.** Diffuse light the game computes over a lattice of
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
  ([D-56](decisions.md)); `bevy_light/src/probe.rs`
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
  ([Scene content](#scene-content)) copies the cells that stay to their new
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
  along the receiver's geometry normal, not its shading normal, by half a
  cell, the offset that lands a receiver on a cell face at the adjacent
  cell's centre, so a voxel face reads the air cell before it, never the
  solid one behind it, and the hardware filter smooths it across the face's
  corners; the precedent is Godot's SDFGI `normal_bias` (gi.glsl 195; 1.1
  cells by default, environment.h 161), while its VoxelGI's (gi.glsl 538)
  defaults to 0 (voxel_gi.h 53). The faces are blended by the shading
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
  border, comes from what follows it in the determination. Across its
  extent it covers the dynamic GI volume and the ambient cubes: authored
  light wins, an unwritten cell reading as the frame's ambient whole, and a
  game that wants the dynamic GI volume or its cubes in a region leaves that
  region uncovered. The sky's visibility occludes the sky's specular too, as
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
  ambient target ([G-buffer](#shared-contracts)), in `shade_lit`'s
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
- **Dynamic diffuse GI.** Coloured bounce light from the frame's lights, the
  scene's lights, emitters and the sky on static and moving surfaces, from
  the volumes of probes the game places, up to four cascades
  ([Scene content](#scene-content)), kept up
  by rays through the scene's ray source each frame within a budget: a
  port of Wicked Engine's DDGI (`ddgi_rayallocationCS`, `ddgi_raytraceCS`,
  `ddgi_updateCS`, `ddgi_updateCS_depth`, `ShaderInterop_DDGI.h`, after
  Majercik et al. 2019 and 2021). It runs on the Extended binding tier
  alone, whose lit group 0 binds its probes; on Basic the renderer builds
  none of it and `Settings::dynamic_gi` resolves to `Off`
  ([Binding tiers](#designs-that-span-stages)). Each probe's irradiance is the bordered octahedral colour map
  Wicked stored before it moved to spherical harmonics (revision 95e357f:
  `DDGI_COLOR_TEXELS`, `DDGI_COLOR_BORDER_OFFSETS`, `ddgi_probe_color_uv`,
  six by six texels and a border, as Godot's SDFGI probes are), its depth
  the bordered sixteen-by-sixteen map of mean and squared distance both
  revisions keep, each bilinearly filtered through `baked_sampler`; Wicked's
  per-texel multiscale mean estimator, depth blend and probe relocation keep
  them up. A texel with no contributing ray keeps its moments or irradiance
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
  after prepare ([Frame](#frame)). Each probe asks for rays as Wicked's
  allocation does: its most rays scaled by its inconsistency, a tenth of
  that outside the camera's frustum, in buckets of four and at least four;
  a probe not yet blended its most, as Wicked serves every probe on the
  first frame after a restart, and a probe that enters by a scroll
  likewise. Its most rays fall with the log2 of its distance from the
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
  given the same frames lit their probes differently ([D-85](decisions.md)).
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
  Hyperdrive's course from noise alone; taken from what is left, they keep
  a moved lamp answered as quickly (in the `dynamic_gi` example, 90% within
  about 100 frames at High, against about 160 without them and 50 tracing
  every probe every frame), and the noise threshold keeps a still scene's
  probes from them (#196). And where Wicked starts every probe of a
  restarted volume in one frame, a hitch on a large volume, probes not yet
  blended start at their most rays, the nearest the camera first (a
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
  trace ([Hardware ray tracing](#designs-that-span-stages)). A single-sided
  material met from behind (the inside of closed geometry, or the outside
  of a shell built to be seen from within) brings no light and shortens
  the ray's depth to a fifth, as Majercik et al. 2021 and RTXGI's probe
  trace (practice only) treat back faces, so the probe takes nothing from
  behind the surface and receivers beyond it weigh the probe as occluded;
  a double-sided material's back face is a surface, shaded, its depth
  pushed in to 0.9 as Wicked pushes it. The fifth is the depth map's
  alone: the relocation takes a back face of either kind at Wicked's 0.9
  of its distance (`ddgi_ray_keep_depth`), as RTXGI's relocation restores
  the distance its trace shortens, so a back face pushes a probe only from
  within Wicked's keep distance (G-8, #954). A hit is shaded through
  `shade_ray_hit` for its diffuse
  radiance alone, as the fourth shadow receiver kind, the probe hit: its
  direct light is one light drawn from the frame's directional lights and
  the volume list's lights the hit takes, each by its share of the
  luminance of the diffuse light they give the hit unshadowed (a weighted
  reservoir over the lists with one random number, mapped back to [0, 1)
  after each light), and returned over that share, so the hit's unshadowed
  light is exact whatever the draw, a dim light among bright ones is not
  multiplied by their count, and only the drawn light's shadow is sampled
  (`probe_hit_light`, [D-168](decisions.md); uniformly, times their count,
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
  random numbers, seeded by the ray's probe and its index among the probe's
  rays, where Wicked's seed is the ray's place in the frame's list, which
  its atomic allocation orders differently on every run
  ([D-85](decisions.md)); that visibility takes the light's shadow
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
  ([Surface shading](#shared-contracts)), which gives an unbaked hit the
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
  nothing occludes takes from the volume what the ambient gave it. The
  blends then write the probes. The trace binds the volume's lit group 0
  and group 1 and takes its ray list and writes its ray results as textures
  ([Bind groups](#shared-contracts)); the allocation and the blends bind the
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
  head-on, tests visibility from beyond the wall. A probe's trilinear weight
  is floored at RTXGI's 0.001 on each axis (practice only), and the cell is
  the lattice's last on an axis for a receiver on or past its high face:
  the sample skips a probe that lights nothing, and a receiver on a lattice
  plane, or in the fade past a face, whose nearest probes are skipped takes
  its cell's others, as a receiver within the cell does
  ([D-108](decisions.md)). Each probe is classified,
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
  class it had kept for its whole first cycle). Its second phase finds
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
  holds still. That is the scene's edits that change what the rays see or
  light (the scene counts them; the transient effects and a value set to
  what it was are none, and a deforming instance's pose and deformation
  are none on the portable path, which never sees it, and edits while
  hardware ray tracing is in effect, whose rays do), the frame's data but for the camera's cascades and
  the clock (whose animation phase counts while an opaque or masked
  material's record moves, `Material::record_moves`, which the scene's
  materials count; the rays pass through blended ones), the
  environment bound, the quality, whether the probe hits' light list takes
  the scene's lights (a diagnostic setting) and the placement. Improved on
  RTXGI (RD-2), whose sample pauses below a threshold each scene sets,
  which SGL3D has no scene to ask for: the volume has converged once the
  mean of its variability over a window of 16 turns of every active probe
  (16 times the longest period among them, the stride included, so the
  slowest has taken 16 turns as RTXGI's every probe has in 16 frames;
  each frame's variability weighed by the share of the probes that
  blended) falls by less than a tenth from the last window's, the plateau
  RTXGI describes, and never while a probe has yet to start. The allocation decides it on the GPU from
  the blends' last windows, so nothing is read back, and a paused frame
  costs the allocation alone.
  *Cascades* ([D-166](decisions.md)). The scene's volumes are a stack of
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
  takes what it would have. The light and sky visibility are the mean over
  what the cascades took, and the share what they took; a probe ray's hit
  takes the share their placement gives whatever their probes hold, and
  the stack's own zero, under a whole sky, where none took it. The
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
  pass leaves it out at each fragment that no bake, chart or irradiance
  volume share lights and that is not moving: it writes the fragment's
  diffuse response under any coat to the ambient texel and marks the lit
  alpha negative. The reflection stage's completion then samples the
  volumes once for each such visible pixel, from the depth, the G-buffer's
  normal and environment scale, with the hemisphere fill for the share the
  volumes leave, at ambient occlusion's bent normal, in registers that it
  multiplies by the response, adds and occludes as it does the ambient, so
  a fragment the depth test later hides costs no sample
  ([D-169](decisions.md)), and no pass or target lies between the sample
  and its use ([D-178](decisions.md)). Its program composes one of two providers
  (`stages/reflections/source_gi.wgsl`, whose group 1 binds the frame
  uniform, the probes and the baked sampler, and `source_gi_none.wgsl`), so
  a view that defers nothing binds none of them. Composition, which occludes
  the traced lobe's sky specular by the sky visibility, reads the deferred
  pixels' from an `R32Float` target completion writes only while a method's
  result is composed; `DiagnosticTarget::DynamicGiLight` is a target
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
  every lattice that `fits` takes 512 ([D-177](decisions.md)). Lightmapped and
  atlas-charted static receivers keep their bake and the ambient as before,
  and a receiver the irradiance volume lights keeps it ([Irradiance
  volume](#designs-that-span-stages));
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
  depth moments do, at their fixed rate, from history the texel's estimator
  words hold in their spare half; a probe's first blend takes its turn's
  share whole, and a texel no ray contributes to keeps what it holds, 1 on
  a first blend. The sample blends it by the weights that blend the
  irradiance, and a receiver the volume lights takes it as its sky
  visibility a(n), by the volume's share, through the one path the
  irradiance volume's takes ([Irradiance
  volume](#designs-that-span-stages)): it multiplies the visibility from
  which Lagarde's occlusion of the sky's share of environment specular is
  derived, in completion and in lit shading alike, and touches neither
  probe specular nor what a trace returned. The volume adds no specular
  term of its own. Recording it is SGL3D's own ([D-59](decisions.md)):
  Wicked's DDGI adds a dominant-direction specular and leaves environment
  specular unoccluded (4323a33 `shadingHF.hlsli` 180–192), Bevy's volume
  and lightmaps replace the environment's diffuse light alone (9d12036
  `pbr_functions.wesl` 692–738), and Godot occludes specular by the
  luminance of the ambient light a surface receives (b130438
  `scene_forward_clustered.glsl` 2260–2267), a threshold in its
  exposure-normalised units. A chart or an ambient cube holds no sky
  ([D-56](decisions.md)), so a charted receiver's sky specular keeps its
  ambient visibility alone, as its sky diffuse does. The volume is
  not a cache of static content: a static edit (#19) marks nothing stale,
  and the estimator re-converges the probes the change reaches, as its
  upstream does; a render origin move translates the placement and nothing
  in the probes. Every pass is core WebGPU (compute, indirect dispatch,
  storage textures, workgroup reductions in place of wave intrinsics, packed
  halves in place of `f16`), so the browser and native run the same volume.
- **Hardware ray tracing.** Where the device has wgpu's
  `EXPERIMENTAL_RAY_QUERY`, the scene keeps acceleration structures beside
  its portable BVHs, and every scene ray traces through them while
  `Settings::hardware_ray_tracing` is on: the world-space trace's queries,
  the dynamic GI probe rays and their visibility rays, and the ray-traced
  shadow rays, through the one set of functions and one hit ([Ray
  source](#shared-contracts)), so the stages that trace do not change.
  Wicked Engine builds its RT reflections, DDGI and RT shadows on one
  `RayQuery` beside its software BVH (2ff1d9e `raytracingHF.hlsli`;
  `rtreflectionCS.hlsl` 74–147; `ddgi_raytraceCS_rtapi.hlsl`), and Bevy
  Solari traces its scene through one `trace_ray` over its TLAS (v0.19.1
  b56fc29 `crates/bevy_solari/src/scene/raytracing_scene_bindings.wgsl`
  96–104, resolving a hit by instance and primitive at 159–162). AR-3: the
  stage specialised on an optional device feature, the portable path its
  fallback where the device lacks the feature or the setting is off,
  reported by `Renderer::ray_tracing_in_effect` and `ray_tracing_error`.
  The setting exists because the trade is real: Metal traces in software
  before M3, and the structures cost memory, so a game chooses. It is off
  by default and no preset turns it on: a game opts in by requesting the
  feature and turning the setting on, the owner's decision
  ([D-28](decisions.md)), which no later change reverses.
  *Without it.* No feature requires hardware ray tracing, the owner's
  rule ([D-30](decisions.md)); each use states its path without it, and a
  new one states it in its design: world-space reflections (`Moving` and
  `All`) and the dynamic GI volume trace the portable BVHs, the same
  stages and functions on the portable path; ray-traced shadows give way
  to the shadow maps, which shadow everything without it, since their
  rays on the portable path cost 3–5 times the hardware's with local
  lights and made the consumer's route unusable (#226; [Ray-traced
  shadows](#designs-that-span-stages)).
  *Device.* wgpu 30 marks the feature experimental: `request_device`
  refuses it unless the descriptor's `experimental_features` is
  `ExperimentalFeatures::enabled()`, an `unsafe` token the game gives
  (S3D-1: the game owns the device), so `graphics_device::features` does
  not include it; `graphics_device::ray_tracing_features(adapter)` returns
  it where the adapter has it, as `fsr_features` is separate, and the
  consumer guide and examples request it with the token.
  `graphics_device::limits` requests the adapter's
  `max_blas_primitive_count`, `max_blas_geometry_count`,
  `max_tlas_instance_count` and `max_acceleration_structures_per_shader_stage`,
  which `Limits::default()` leaves at zero. The adapters: Vulkan with
  `VK_KHR_ray_query` and its acceleration-structure extensions; DX12 at
  ray-tracing tier 1.1 under shader model 6.5, which wgpu's default
  `Dx12Compiler::Auto` reaches through static DXC where the game compiled it
  in or `dxcompiler.dll` beside its executable, and not through FXC, its
  last resort, so the feature is absent until a Windows game ships DXC
  (the README says how; `sgl-3d` enables no `static-dxc`, since Cargo
  feature unification would force it on every game); Metal from macOS 15 on
  a GPU that supports ray tracing from render stages, Apple silicon, in
  hardware from M3; never the browser, whose WebGPU has none. MoltenVK
  offers no ray query, so Vulkan on a Mac has none either.
  *Two forms, one stage.* naga 29's MSL writer could not run a candidate
  loop: it ran one `intersect` at initialisation and emitted nothing for
  `rayQueryConfirmIntersection`. naga 30's lowers the loop through Metal's
  `intersection_query` (`back/msl/ray.rs`: `reset` 363–368, `next` 386–417,
  `commit_triangle_intersection` 472–495): each proceed is one `next()` and
  each confirmation one `commit_triangle_intersection()`, under the
  ray-query initialisation tracking wgpu's checked shaders enable, which
  reads a candidate only after a proceed that returned true and the
  committed hit only once one returned false. naga 30's SPIR-V and HLSL
  writers lower the loop too (`back/spv/ray/query.rs`:
  `OpRayQueryInitializeKHR` with the flags and
  cull mask, `Proceed`, `ConfirmIntersection`, `Terminate`, candidate and
  committed reads at 75–105; `back/hlsl/ray.rs`: `TraceRayInline` with the
  flags and cull mask at 376–380, `Proceed` 424, `CommitNonOpaqueTriangleHit`
  529, `Abort` 547, candidate reads 190–222 and committed reads 86–119).
  The owner's decision: hardware ray tracing works on the Mac in its first
  version, and Vulkan and DX12 are supported as well, with separate code
  where needed. So the hardware path has one **baseline form**, which every
  native backend can run and to which a device falls back, and one
  **candidate form**, a specialisation for the backends whose shader
  writers lower the loop (Vulkan, DX12 and Metal): `RayQueryForm`
  (`Baseline`, `Candidates`), a typed capability the renderer derives once
  from the adapter's backend (`RayQueryForm::of_backend`), selects the
  per-query module a tracing pipeline composes and the geometry flags the
  scene builds with; nothing else branches on it. The form each backend
  runs is a recorded decision kept as a constant beside `RayQueryForm`,
  never a setting (AR-3). Metal runs the candidate form
  (`shading::scene_rays::METAL_FORM`, which records the measurements),
  the owner's choice on #211's measurements on an Apple M5, where it
  matched the CPU oracle and the portable walk over masked content: where
  masked content is traced it costs far less than the portable walk or
  the re-traces it replaces (the tracing passes 30–60 % less), and where
  nothing is masked its larger program costs up to 14 % of the ray-traced
  shadow rays (0.12–0.13 ms; the frame 0.06–0.10 ms more), most of it
  the loop's code rather than traversal without forced opacity. Vulkan
  and DX12 run
  the baseline (`LOWERED_FORM`) until the candidate form's
  benefit is measured on their hardware (RD-6); the owner has no Vulkan
  or DX12 hardware that traces rays. On Metal both forms cost more under
  naga 30 than the baseline did under naga 29 (#221): naga 29 lowered a
  query to Metal's `intersector` with `assume_geometry_type(triangle)`,
  and naga 30's `intersection_query` sets no geometry type. With that one
  hint restored (a measurement-only naga patch), the baseline's cost on
  the streaming example returns to naga 29's for world-space reflection
  rays and most of the way for shadow rays, and the candidate form's does
  not move: its loop keeps it on the general path, which every pixel of a
  tracing pass pays whether or not it traces. The hint is naga's to give;
  SGL3D cannot add it to naga's lowering. Were naga to give it, the
  baseline would cost less than the candidate form where nothing is
  masked, a trade `METAL_FORM` would then take again. Ray-query
  initialisation tracking, which wgpu's checked shaders emit, measured
  within the runs' spread, so SGL3D's tracing programs keep wgpu's
  checked runtime checks: its WGSL meets the rules a program without the
  tracking would have to (initialise before proceeding; read a candidate
  or confirm one only after a proceed that returned true, and the
  committed hit only after one that returned false; no NaN or infinity
  in a ray), and the checks stay as a second guard. Shared by both
  forms, in one hardware module, `scene_rays_hardware.wgsl`: the TLAS
  binding, the query's setup from the ray and its side policy, the
  re-trace, the conversion of a committed hit into the one hit, the
  composition with the portable walk's result and the one per-ray budget;
  and beyond it the instance entries and the one hit decode, the
  acceleration structures with their building, budget, rebuilds and
  compaction, the shared predicate, the settings and reporting, and the
  stage placements. Per form, one function, the query itself, which the
  shared module calls: `scene_rays_query_opaque.wgsl` (baseline) and
  `scene_rays_query_candidates.wgsl` (candidates). It takes the ray, the
  interval's current start, the kinds, whether it asks for any hit, the
  predicate's inputs (receiver, side policy, open end) and the ray's
  budget, and returns a miss, a committed hit for the shared predicate
  and re-trace (`SCENE_HARDWARE_COMMITTED`), or one it accepted itself
  (`SCENE_HARDWARE_ACCEPTED`, a confirmed candidate), so no hit is judged
  twice; the baseline's judges nothing and takes no step.
  *Baseline form.* Every BLAS geometry is `OPAQUE` and a query asks the
  hardware for two things, which every backend enforces, the cull mask
  that selects the kinds (naga 30's MSL passes it to the query's `reset`,
  `back/msl/ray.rs` 365–368; SPIR-V and HLSL pass it) and the interval,
  with opacity forced (`RAY_FLAG_FORCE_OPAQUE`) so that one proceed, never
  looped on, ends the traversal on every backend: forced-opaque geometry
  yields no candidate, so the first proceed (on Metal one
  `intersection_query::next()`, 386–417) completes it, and a proceed that
  reports one anyway reads no committed hit and reports a miss; and for
  nothing else:
  `CULL_BACK_FACING` and `CULL_FRONT_FACING` reach the SPIR-V and HLSL
  queries but naga's MSL writer sets no triangle cull mode, and a global
  cull would be wrong anyway for a mirrored instance, whose world winding
  is reversed, and for a double-sided material, since `TlasInstance`
  carries no per-instance flag to exempt them (Wicked exempts them so,
  `wiScene.cpp` 4782–4791). The shared predicate's checks that need no
  triangle solve judge the committed hit (the visibility group, the alpha
  mode, the side under the ray's policy from the triangle's object-space
  winding, the receiver's own triangle and the interval's open end), and a
  rejected hit **re-traces**: the ray keeps its origin and direction and
  its t_min becomes the next `f32` above the rejected distance (an
  absolute step rounds back to the same distance far from the origin and
  repeats the hit), so t_min rises strictly and the ray ends once t_min
  passes t_max, as Vulkan requires t_min ≤ t_max (a dynamic GI ray's t_max
  is `f32::MAX`). An acceptable triangle at exactly a rejected one's
  distance (back-to-back single-sided quads, coplanar meshes of a hidden
  and a shown group) is skipped, since one opaque query cannot list ties: a
  limitation stated here, which the oracle test pins by accepting either
  triangle of an exactly tied pair, since which one the hardware commits
  is arbitrary. A nearest ray asks
  nearest queries throughout. A visibility ray asks for any hit first
  (`TERMINATE_ON_FIRST_HIT`; Metal's `accept_any_intersection`): an
  accepted hit occludes whatever its order and a miss is unoccluded, each
  one query; a rejected hit carries no order, so the ray then asks nearest
  queries from its original t_min, stepping past each rejected nearest
  hit, so no nearer occluder is skipped. The cost: under
  `SCENE_SIDES_SHADOW` every closed single-sided occluder's entry face is
  rejected, so an occluded shadow ray costs one query when the hardware's
  first hit is the exit face and three when it is the entry face, two on
  average, what nearest queries from the start would cost it (a
  directional light's ray, under `SCENE_SIDES_DIRECTIONAL_SHADOW`, is
  asked again past each triangle it crosses of a material that casts no
  directional shadow, as past a blended mesh of a mixed model); under
  `SCENE_SIDES_BOTH` a rejection is rare (a hidden group, a blended mesh
  of a mixed model), so a dynamic GI visibility ray is one any-hit query
  almost always (toward the directional light, under
  `SCENE_SIDES_DIRECTIONAL_BOTH`, asked again past each triangle it
  crosses of a material that casts no directional shadow), where an all-nearest form would make it a slower nearest
  query; hence the two steps. The two steps lose where an unoccluded ray
  crosses an open single-sided surface that faces the receiver, such as a
  sky dome seen from inside: three queries against two; a game keeps such
  a mesh off rays with `capture_visible = false`. The hardware's `front_face` is never read:
  winding conventions differ by backend, and the predicate derives the
  side from the positions it reads anyway. A mirrored instance (a pose
  with a negative determinant) is in the TLAS as any other, its back faces
  rejected and re-traced; a second BLAS built under a mirror transform
  (`USE_TRANSFORM`) to spare that re-trace is an implementation choice
  measured on a consumer that mirrors much. What the predicate cannot
  judge from a committed hit cheaply is a masked material's cut-out texel,
  which needs the hit's UV and a texture sample per crossing, so, under
  the baseline form, a non-deforming instance whose model has a masked
  mesh is a **predicate instance**, left out of the TLAS and covered by the
  portable walk; a deforming instance has no portable BVH, so its committed
  hits take the cut-out test (the hit's UV from the rest-pose packed
  vertices, which deformation leaves) and re-trace under the budget, and
  masked hair or cloth cuts out under the baseline form too.
  *Portable coverage.* One rule for both forms: on a hardware-traced frame
  the portable walk covers every capture-visible, non-deforming instance
  the TLAS does not hold, the predicate instances, the instances whose
  model's BLAS is pending and the instances left out at the device's
  limits, with no second copy of scene data: the scene builds its two
  instance BVHs over them alone, from the same entries, leaves naming the
  same indices, the moving one every traced frame as before and the static
  one when its set changes (a static edit; a material's alpha mode edited,
  which moves every instance of every model using it between the TLAS, the
  walk and neither, or whether it is drawn blended, its transmission
  edited, so the scene keeps each model's ray class from its meshes'
  alpha modes and transmission and recomputes it for the material's users through
  the material's use list, a cost proportional to its users; a pending
  BLAS built or an instance left out; the form or the setting), the
  header's roots those BVHs' and the walk module composed into the
  hardware module as into the portable one ([Ray source](#shared-contracts)).
  The scene keeps a material's use list of the models that name it and a
  model's list of the instances that name it, or the implementation adds
  them where the scene keeps reference counts alone. During ramp-in the
  static BVH rebuilds every frame as pending BLASes complete, a cost PR 3,
  which restricts the walk to these instances, measures on the streaming
  example. Every ray then takes the nearer of its two results,
  hardware and portable (a visibility ray is occluded by either), and the
  walk keeps its one shared visit budget. An instance whose model has only
  blended or transmissive meshes is in neither: rays pass through blended
  and transmissive surfaces. An instance its material override fades
  (Scene records) keeps its model's ray class and its place in the TLAS or
  the walk: the shared predicate rejects its opaque meshes' triangles by
  its record's flag, as it rejects a mixed model's blended mesh, so a
  fade's start and end move nothing between them.
  *Candidate form.* Where the backend runs it (Metal; Vulkan and DX12
  once it is measured there), a masked mesh's
  geometry is built without `OPAQUE` and its instance joins the TLAS: the
  hardware reports each of its triangles as a candidate, and the per-query
  function's candidate loop (`rayQueryProceed`,
  `rayQueryGetCandidateIntersection`, `rayQueryConfirmIntersection`) runs
  the whole predicate on it, the cut-out test included, confirming an
  accepted candidate, so masked content runs through hardware candidates
  instead of the portable walk, as Wicked's `wiRayQuery` confirms its
  alpha-tested candidates (`rtreflectionCS.hlsl` 82–109;
  `screenspaceshadowCS.hlsl` 232–256) with `FLAG_OPAQUE` on every other
  material (`wiScene.cpp` 4232–4244). Opaque geometry never yields a
  candidate, so the re-trace and the side rules stay as the baseline has
  them; the candidate form does not take the side rules, since Wicked's
  per-instance cull exemptions are not available. The loop stops at the
  budget's cap by returning a miss: every proceed that yields a
  candidate is a step, so a query's proceeds (on Metal, its
  `intersection_query::next()` calls) never pass the ray's remaining
  steps by more than one. A triangle the hardware reports twice (SGL3D's
  BLAS geometries do not set `NO_DUPLICATE_ANY_HIT_INVOCATION`, so Metal
  may report duplicates) is judged the same twice and costs a step. The
  portable walk then
  covers the pending and left-out instances alone. A BLAS is built for
  its geometry and its geometries' opacity under the form in effect, so
  under this form a
  material edit that moves a mesh between masked and not re-pends every
  model using it, rebuilt outside the budget before the next traced frame,
  as Wicked rebuilds (4232–4247), and a deforming instance's BLAS is made
  again with its new flags. The form reaches a device only through error
  scopes (validation and internal) around its module and pipeline
  creation, popped on native by polling, a scope still pending counting as
  a failure, sticky for the renderer's device (`DeviceRayForm`, which
  `TracePaths::pipeline` consults): a failure (a compile or validation
  error; not a wrong result or a driver fault) falls the device back to the
  baseline form, typed in `RayQueryForm`, and `ray_tracing_error` says so
  while `ray_tracing_in_effect` stays true. The frame in which it fails
  finishes on the baseline over structures built for candidates, which the
  baseline traces correctly, since it forces opacity and its committed
  masked hits take the cut-out test and re-trace; the next frame builds for
  the baseline.
  *Budget.* One budget per ray, `SCENE_MOST_HARDWARE_STEPS`, counts every
  query the ray starts and every candidate it examines, nested loops
  sharing it (AR-12); at the cap the query stops by returning and the ray
  reports a miss, or a visibility ray unoccluded, as the portable walk does
  at its visit cap. The constant sits above the most steps a ray took on the
  examples and the consumer's content, counted on the GPU by an
  instrumented build of the hardware module, since the CPU oracle's brute
  force does not reach their scale (grazing rays
  through masked foliage, where the candidate form's candidates are every
  non-opaque triangle crossed; shadow rays through nested closed
  occluders), its reason beside it; the portable walk's visits are not
  that measure. The candidate form's were counted on Metal (#211), the
  worst 84 steps, through dense cut-out foliage; the cap stays 256, its
  evidence beside `SCENE_MOST_HARDWARE_STEPS`.
  *Structures.* A model that does not deform owns one BLAS, one geometry
  per mesh, over the packed vertices' `f32` positions and the mesh indices
  where they lie in the ray source, whose buffer gains `BLAS_INPUT`
  (`Float32x3`, which needs no extended format, at the 32-byte stride;
  `Uint32` indices), as Bevy builds one BLAS per mesh from its mesh
  allocator's slices (`scene/blas.rs` 55–102, 144–171) and Wicked one per
  mesh LOD (`wiScene_Components.cpp` 1372–1421). `first_vertex` counts
  whole strides, so a mesh's vertex block and a model's range start at an
  eight-word boundary ([Prepared geometry](#scene-content); `scene::ranges`
  allocates aligned), which moves the portable path's words and nothing
  else. Flags `PREFER_FAST_TRACE | ALLOW_COMPACTION`, Bevy's (161–162): a
  game changes a rigid model's geometry by replacement, never by refit. A
  deforming instance owns a BLAS of its own over its deformed positions
  (`DEFORMED_POSITION_WORDS`, a 12-byte stride, its range, which its
  position slots start, placed at a three-word boundary) and its model's
  indices, built whole again after
  the deform pass in every frame that deforms it, with `Build` and
  `PREFER_FAST_BUILD` (wgpu 30 builds `PreferUpdate` as a full build,
  `command/ray_tracing.rs` 1106, 1126, so `ALLOW_UPDATE` buys nothing until
  it refits), outside the budget, as Wicked refits its skinned meshes'
  BLASes every frame (`wiScene.cpp` 4246–4252; `wiRenderer.cpp`
  5749–5760): a crowd of 64 instances of the skinned example's model is
  measured in PR 2, and a nearest-first cap that keeps the rest's last
  BLAS is added only if that calls for it. So deforming casters and
  reflectors are in the TLAS as moving instances: a deforming instance's
  entry is written as any instance's is, though only the hardware path
  reads it (its inverse pose and mesh word, for the predicate's
  model-space ray and mesh records), which spares rewriting every one
  when the setting turns on,
  and the predicate and the hit decode take its positions, normals and
  tangents through the object record's deformed slot, as the pulled
  passes read them; the portable path still sees no deforming instance
  ([Deformation](#designs-that-span-stages)). Only models that a
  capture-visible instance names are built, never a level of detail and,
  under the baseline form, never a predicate instance's model. The TLAS is
  built over the capture-visible instances the forms admit (every
  non-deforming instance whose model has a BLAS, less the predicate
  instances under the baseline form and the all-blended ones, plus the
  deforming instances), from their entries: the entry index as the 24-bit
  custom index, the pose as the transform, the kind as the mask (static 1,
  moving 2), where Wicked's masks select by purpose (`wiRenderer.h`
  38–40; `wiScene.cpp` 4749–4794) and Bevy's take every ray (`binder.rs`
  171–176); created with a capacity of at least one, so wgpu builds it
  even when it holds no instance (wgpu-core 30 sizes its scratch from the
  capacity, `device/ray_tracing.rs` 242–255, and skips only a build with
  nothing at all to build, `command/ray_tracing.rs` 303–308), and grown
  with the entry buffer. Builds are frame work: one
  `build_acceleration_structures` call in the frame's encoder, in prepare
  after the deform pass and before the cull stage's early phase, holds the
  frame's pending model BLASes, its deforming instances' BLASes and the
  TLAS, so the TLAS is rebuilt whole every hardware-traced frame, as Bevy
  (`binder.rs` 74–81, 265–267) and Wicked (`wiRenderer.cpp` 5809–5820)
  rebuild theirs, with Bevy's `PREFER_FAST_TRACE`: Wicked's
  `PREFER_FAST_BUILD` (`wiScene.cpp` 487) was measured on Metal and not
  taken (D-122); an abandoned frame marks nothing built in wgpu and the
  scene commits its bookkeeping at `finish_frame`, so the next frame builds
  the same again from the entries, which a render origin move has rewritten.
  A model's BLAS is not built at placement but pending until a
  hardware-traced frame, under a budget of vertices a frame (Bevy's
  compaction budget of 400 000, `blas.rs` 19–21, serves the builds too),
  nearest the camera first, the first pending model always admitted
  whatever its size, so a game whose setting is off builds nothing and pays
  no memory, and one that turns it on, or installs a world, ramps the
  structures in over a few frames rather than one, as the dynamic GI
  volume starts its probes (an RD-2 improvement on Bevy, which builds every
  extracted mesh in the frame it arrives); the portable walk covers an
  instance whose model's BLAS is pending until it is built
  ([Portable coverage](#designs-that-span-stages)). A replaced model
  (`set_model`) and a re-pended one are rebuilt before the next traced
  frame outside the budget, so an edited chunk never drops out of a frame's
  rays. A built BLAS is prepared for compaction and, once ready, compacted
  through the queue under Bevy's budget (`blas.rs` 104–142), the TLAS
  taking the compacted BLAS at its first build after the GPU has finished
  the copy (`Queue::on_submitted_work_done`, asked after a submission that
  holds it), where Bevy's takes it at the next: the TLAS's build and its rays
  reach a BLAS only through its instances, which Metal does not order
  against the copy in the queue's own command buffer (wgpu-hal places no
  acceleration-structure barrier there and makes the BLASes resident
  through a residency set, which tracks no hazards), so a frame's rays could
  cross a BLAS still being written and meet nothing (#790); compaction stays, as Bevy
  keeps it, its cost unmeasured until wgpu can timestamp acceleration-structure
  work: wgpu 30's `build_acceleration_structures` and `Queue::compact_blas`
  take no timestamp writes, and a compaction's copy runs in the queue's own
  submission ahead of the frame's, outside the frame's pass timings. What the device cannot hold
  is left out and counted, never reaching wgpu's validation: a model beyond
  `max_blas_primitive_count` or `max_blas_geometry_count`, or whose indices
  start 4 GiB or more into the ray source (wgpu 30 takes a geometry's index
  offset in `u32` bytes), an instance
  beyond `max_tlas_instance_count` (the farthest from the camera first) or
  past the 24-bit custom index, and a BLAS whose allocation fails under an
  error scope all stay off the TLAS and on the portable walk (a BLAS whose
  compaction fails so stays as built); the one
  allocation no scope reaches is the builds' scratch buffer, which wgpu
  allocates when the game finishes the frame's encoder, so its
  out-of-memory error reaches the game's error handler as any failure of
  its encoder does; and
  `Renderer::ray_tracing_stats`, a plain method as `local_shadow_stats`
  is, counts the instances traced in hardware, on the portable walk and
  left out, so a game without the `diagnostics` feature sees them. The
  scene frees the structures when a frame runs with the setting off and
  builds them again when it turns on. The structures' builds and
  compactions count through `counters` and the BLASes held through
  `diagnostic_resources` ([Diagnostics](#shared-contracts)), and a scene
  on a device without the feature holds none of this.
  *Bindings and composition.* The TLAS is bound only by the passes that
  trace, in each tracing stage's group 3 at one entry
  ([Bind groups](#shared-contracts)); the hardware module declares `enable
  wgpu_ray_query;`, which `shading::compose` hoists to the program's head,
  since naga accepts the directive before any declaration only.
  *Costs.* The structures' memory and build times are unknown until PR 2
  and 3 measure them on the streaming example and at Stevecraft's scale
  (thousands of 16³ chunk models, millions of triangles), beside the ray
  source's 26 to 36 bytes a triangle of portable BVH, which the fallback keeps.
  The ray-source buffer is read at build time only, so its growth, which
  copies it to a new buffer, invalidates no BLAS.
  *Validation.* The first step of the implementation is the baseline form
  on the owner's Mac against the CPU oracle: the ray harness
  (`scene::rays::query`) runs the hardware module against a brute-force
  oracle of f64 world-space planes and edges with the predicate's rules,
  the portable tests' technique (`scene::rays::hardware_tests`), over
  masked, blended, single- and double-sided, mirrored,
  moving and deforming content, the receiver's own triangle, nested closed
  occluders under every side policy and the equal-distance tie, on a
  device with the feature; where the adapter lacks it the test reports
  itself unsupported, never passed. The candidate form runs the same test
  wherever its hardware exists (a device whose backend may run it,
  whatever form the renderer takes there by default), which the owner's
  Mac is (#211); the stages' hardware tests run the form the renderer
  takes and fail if it fell back to the baseline (`ray_tracing_error`),
  and world-space reflections over a masked wall, whose trace runs the
  candidate loop in its own compute program, match the portable walk. No Vulkan
  or DX12 device here traces rays (MoltenVK offers no ray query), so the
  candidate form ships there with less local validation than on Metal, a
  risk recorded here: locally, naga's SPIR-V and HLSL writers write both
  forms' tracing programs as wgpu's Vulkan and DX12 backends do (the
  layout tests); DXC, those drivers and the candidate loop's results
  there are not tested. Per-pass GPU timings of the world-space trace, the
  dynamic GI trace and the ray-traced shadows against the portable path on
  the examples and the consumer's route are the measured record (RD-6).
  The baseline form and its Mac validation landed first (#188); the
  candidate specialisation is a separate change after it.
- **GPU draw lists and occlusion culling.** The camera's opaque and masked
  surfaces and each directional shadow cascade draw from lists the GPU
  builds, in the form of Bevy's meshlet hardware raster (9d12036
  `crates/bevy_pbr/src/meshlet/`: `cull_instances.wesl`, one thread an
  instance, frustum then occlusion, the occluded pushed to a second pass;
  `cull_clusters.wesl`, one thread a cluster, each that passes appended to
  the raster list by an atomic add on the draw's `instance_count` (79-91);
  `visibility_buffer_hardware_raster.wesl`, one `draw_indirect` whose
  instances are the visible clusters and whose vertex entry emits a NaN
  dummy vertex past the cluster's triangles (31-54, 69-83);
  `visibility_buffer_raster_node.rs` 592; `cull_shared.wesl`, the frustum
  test 44-64 and the occlusion test 123-203, which projects with the
  previous view-projection and previous pose in the first pass and the
  current ones in the second, 170-186), with the two-phase culling, the
  previous-frame reprojection, the depth pyramid and its SPD downsample of
  Bevy's GPU preprocessing (`crates/bevy_render/src/batching/gpu_preprocessing.rs`,
  the modes at 148-166 and the device test at 1545-1603;
  `crates/bevy_pbr/src/render/gpu_preprocess.rs`, the pipeline keys 274-322
  and their specialisation 1450-1489, `early_gpu_preprocess` 790,
  `late_gpu_preprocess` 1006; `mesh_preprocess.wesl` 263-349;
  `crates/bevy_render/src/occlusion_culling/mod.rs` 45-61;
  `crates/bevy_core_pipeline/src/mip_generation/experimental/depth.rs`,
  `early_downsample_depth` 64, `late_downsample_depth` 147, the dispatches
  683-698 and the pyramid 557-612; `downsample_depth.wesl`, FidelityFX SPD
  v2.1, MIT), after Haar and Aaltonen's two-pass culling (GPU-Driven
  Rendering Pipelines, SIGGRAPH 2015). Bevy's meshlet raster is taken over
  its batched GPU preprocessing for the draws because of what each costs
  to encode: a batched list is one indirect command per batch, which wgpu
  issues one at a time on Metal (`wgpu-hal/src/metal/command.rs` 1589-1629)
  and WebGPU (`wgpu/src/backend/webgpu.rs` 3725-3753) and validates one at a
  time where its indirect validation is on (wgpu 30 `instance.rs` 268-274,
  on by default in release builds), so at the consumer's scale (#19: every
  chunk its own model) a frame would encode tens of thousands of commands
  across its views, no better than the CPU walk; a cluster draw is one
  command per set on every backend. Its meshlets are its own asset format
  with a visibility buffer and a software rasterizer (`mod.rs` 94-128
  requires 64-bit atomics); SGL3D takes the draw form alone, over its
  existing range hierarchy, into its existing geometry passes. Wicked Engine
  4323a33 culls by frustum on CPU jobs and occludes by a hardware query per
  object, drawn as its box and read back the frames later its buffers allow
  (`wiRenderer.cpp` `UpdateVisibility` 3640-3830, `OcclusionCulling_Render`
  5854-5900; `wiScene.cpp` 218-250, `UpdateOcclusionResult` 9890-9910);
  Godot b130438 rasterizes authored occluder meshes on the CPU through
  Embree into a hierarchical depth buffer its cull loop tests
  (`renderer_scene_occlusion_cull.h` `_is_occluded` 56-158,
  `modules/raycast/raycast_occlusion_cull.cpp`, `renderer_scene_cull.cpp`
  2797-2800 and 2946-2949); Filament ef1a133 culls by frustum alone,
  vectorised on the CPU (`Culler.cpp`, `details/View.cpp` `cullRenderables`
  1356-1385). Bevy's leaves the CPU, culls every object as its own occluder
  and needs no authored occluders, which a streamed world cannot supply.
  **Candidates and sections.** Beside its object records the scene keeps a
  GPU list of draw candidates (Scene records), one per instance and mesh,
  holding its bounds in the model's space (the mesh's, copied when the
  candidate is placed; a deforming instance's deformed bounds, written with
  its deformation), its object record's index, its mesh's record word, its
  set, its mesh's first vertex in its positions slab (Raster geometry;
  none for a deforming model's mesh), and for a mesh with registered
  alternatives its chain: a record per
  model and mesh of each level's bounds, error and mesh word, at most
  `MAX_MESH_LODS` (8) alternatives, so the chain's walk is
  bounded (AR-12) and `set_mesh_lods` refuses more with the typed error;
  the cull tests the chosen level's bounds, the candidate's own where there
  is no chain.
  **Primary ray receivers.** Prepare owns one primary-geometry decision
  (`Effective::base_primary_geometry`): while effective world-space
  reflections run (`Moving` or `All`) or ray-traced shadows are in effect,
  both the GPU camera cull and CPU blended list retain base geometry, and
  the outline's mask, which follows the camera's choice, with them. Their
  source identities then name exactly the triangles the portable BVH and
  hardware BLAS trace; the shared predicate keeps exact-triangle exclusion,
  including grazing reflection and static visibility rays. A ray-traced
  shadow ray leaves no receiver triangle out (its start clearance alone
  keeps it from its surface), so a coarser level drawn inside the base one
  started its rays behind the base level's faces, which the shadow side
  policy stops at: the mesh shadowed its own lit side wherever the levels
  lay further apart than that clearance (#951). Ray-traced shadows count
  from the setting and hardware ray tracing, not from whether a light
  holds a slot that frame, so a light arriving switches no level. With
  neither in effect, both builders select authored primary LODs as before.
  This follows [NVIDIA's matching raster/ray LOD recommendation](https://developer.nvidia.com/blog/best-practices-for-using-nvidia-rtx-ray-tracing-updated/):
  a geometric LOD displacement bound does not bound a grazing ray's travel
  to the base surface. It costs primary raster sections and vertices, not
  additional ray geometry, storage or stages; no identity flag, whole-instance
  exclusion, larger ray epsilon or alternate traversal is introduced.
  Whether an instance is `visible`, `capture_visible`, static or deforming
  are bits of its object record; a material's visibility group and whether
  it casts the directional shadow are its sets' records: an instance edit
  rewrites one record and a material edit its sets', never the candidates.
  A section is a leaf of the mesh's range hierarchy, at most 128 triangles
  in the mesh's own order, and a mesh's section table (each leaf's bounds,
  first index and triangle count) is part of its model's ray words, packed
  by `PreparedModel` and named by its mesh record (Ray source), so the GPU
  culls at the granularity the CPU walk culled at. Blended materials have
  no candidates, nor have the opaque meshes of an instance its material
  override fades, which are drawn blended (Scene records). A set is what draws with one pipeline, one material and one
  positions slab (the pipeline variant: the material's sides and alpha
  mode, a mirroring pose, and whether the instance deforms, since pulled
  passes reach deformed vertices through the object record; the slab its
  meshes' positions lie in, which a cascade's draw of it binds, one in all
  but a scene past a slab's size) and holds, per phase it draws, a
  region of each GPU-built view's cluster list of the capacity its
  candidates' sections sum to (a view culling a late phase keeps a cluster
  list for each phase, the set's region placed alike in both; a cascade's
  cluster list holds a second, paired region per set past the last early
  one, placed alike), each candidate counting the most sections
  among its chain's levels, and one indirect command per region; regions and commands
  are placed by `scene::ranges` and
  re-placed only when a set outgrows its region, so a streaming frame's
  edits touch the candidates and sets they change and nothing else. The
  scene keeps candidates, chains and sets up as its edits change what they
  describe (an instance added, removed, given another model, a pose that
  mirrors where it did not or a material override that fades it where
  none did; a model's geometry replaced; a material's alpha
  mode or sides changed; alternatives registered; a deformation set) and
  uploads what changed as every edit does. The scene also indexes the
  instances that draw a mesh blended (their models hold a blended mesh, or
  their material override fades them), so the CPU builder's blended
  walk is over those alone. The walk that built the camera's and cascades'
  lists on the CPU each frame, and grew with the instances (#19), is gone
  from the frame.
  **The cull stage** (`stages/cull`) owns its pipelines and layouts, its
  bind groups over what the renderer lends it, and the camera's depth
  pyramid, and nothing a pass draws from: each GPU-built view's draw list
  (its lists and their counts, the dispatch buffer that drives its indirect
  dispatches, its cluster regions and commands, its statistics words) is the view's, in the view
  layer, lent to the cull stage to write and to the shadow and opaque
  stages to draw (AR-1). Its layouts and caps have one owner,
  `shading::culling` and `culling.wgsl`, tied by the layout test (AR-2); the
  values Bevy pushes as immediates travel in a uniform, so the browser runs
  it. Three dispatches per view and phase: the instance cull, a finalize
  and the section cull. Producers only bump counts in the view's lists; the
  finalize, one workgroup dispatched directly, derives each indirect
  dispatch's arguments from the final counts, clamped to the lists'
  capacities, into the view's dispatch buffer (the early finalize the early
  section cull's and the late instance cull's, whose list is final after
  the early instance cull; the late finalize the late section cull's),
  which no indirectly dispatched pass binds, since wgpu tracks a buffer
  whole and refuses one dispatch's indirect source as its writable storage
  (`wgpu-core/src/command/compute.rs` 323-333, `track/buffer.rs` 755-767),
  as Bevy's `remap_1d_to_2d_dispatch.wesl` derives its dispatch from a
  count: a dispatch past 65,535 workgroups is remapped to two dimensions
  there, in integers (x the lesser of the count and 65,535, y the count over
  65,535 rounded up, linearised by x, where Bevy takes an inexact
  `ceil(sqrt(f32(count)))`), and the finalize writes the count and x beside
  the count in the lists, from which an invocation linearises its index and
  returns past the count, not from `num_workgroups`, which Bevy reads
  (`visibility_buffer_software_raster.wesl` 36-41) and DX12 reports as zero
  for an indirect dispatch without wgpu's validation (`instance.rs`
  209-215). The instance cull, one invocation per candidate (Bevy's 64 a
  workgroup; the early one dispatched directly, its count and x in the
  uniform from the CPU, the late one from the dispatch buffer), tests the
  population by the object's and the set's bits against
  the view's kind and the frame's mask (the camera: `visible` and the
  material's group enabled; a cascade: `capture_visible` and the material
  casting in its group); where the view chooses a level from the
  candidate's chain, tests the frustum first with the union of the chain's
  levels' bounds (its record's, set with the chain) and the candidate's own,
  so a candidate outside the view walks no chain, every level's bounds
  lying within the union (D-123); chooses the level, the last admissible alternative
  by the projected error bound SGL3D evaluates for the CPU builder, which
  moves to `shading` beside its WGSL twin (Bevy's preprocessing has
  visibility ranges only, `mesh_preprocess.wesl` 212-234; the bound is
  SGL3D's own), a cascade admitting level 0 alone, since shadows keep the
  original geometry; tests the frustum with the view's planes and error
  rows, built pose-free on the CPU in double precision as `view::culling`
  builds them, the GPU applying the pose in `f32` under a margin that covers
  its rounding, so the test stays conservative and a cascade's omits its
  near plane; and, the camera's while occlusion culling runs, Bevy's
  occlusion test, the bounds' screen rectangle and nearest depth against
  the farthest under the rectangle in the pyramid (`cull_shared.wesl`'s
  4×4 texels of the finest level that holds the rectangle; hidden only
  strictly behind it, as Bevy's mesh preprocessing compares, so a surface
  square to the camera is not hidden by its own depth; a box that reaches
  the near plane, or that needs a level the pyramid did not build, kept),
  in the early phase at the object record's previous pose
  through the camera history's previous view-projection with that frame's
  jitter, in the late phase at its pose through the frame's jittered one,
  as Bevy projects with the jittered matrices and re-applies the previous
  jitter to the previous ones (`crates/bevy_render/src/view/mod.rs`
  1214-1226, `crates/bevy_pbr/src/prepass/mod.rs` 782-799). A candidate that
  passes joins the phase's visible list as (candidate, mesh word), the
  chosen level's mesh, one whose level has more than one section from the
  list's front and one of at most one from its back; one the early phase
  finds occluded joins the late list as (candidate, its level's index in
  its chain, or none for its own mesh), which the late instance cull runs
  over, taking that level in O(1) rather than choosing again, which would
  choose the same, since the view and pose are the frame's; each list's
  capacity is the candidate count, and a candidate appends at most once a
  phase, so an append always has a slot and the two ends never meet. The
  section cull takes a mesh's section count and table from the mesh record
  it reads, so it binds no chain. The section cull, by indirect dispatch,
  has two kinds of workgroup: one per visible candidate of more than one
  section, its threads striding the chosen level's sections, then one per
  64 visible candidates of at most one, a thread each, so a single-section
  candidate holds one lane, not a workgroup of 64 with 63 idle (D-123).
  Each thread tests its section's bounds as the instance's were (frustum; the camera's
  phases' occlusion): one that passes has its draw instance (Scene records:
  object, mesh word, mesh-relative first index, triangle count, and the
  candidate's first vertex in its positions slab where it draws the
  candidate's own mesh, as a cascade always does) appended to
  its set's region for the phase (a cascade's section whose triangles
  pair, to the set's paired region and command), at the slot an atomic
  add on the set's command's `instance_count` returns, while that slot is within the region's
  capacity; an append past it subtracts its add back, so the count ends at
  the capacity and the draw stays within its region (wgpu's indirect
  validation zeroes a draw whose instances pass the bound buffer,
  `wgpu-core/src/command/render.rs` 430-460, and without it the next region
  would be overwritten), as Bevy's `cull_clusters.wesl` appends to its
  raster list, adding the section and its triangles to the view's
  statistics by mobility once it is appended within capacity; one the early
  phase finds occluded joins the
  view's late section queue as (its early visible entry, which holds the
  candidate and mesh word, and the section), as Bevy's
  first pass pushes an occluded cluster to
  its second-pass queue (`cull_clusters.wesl` 50-58). A deforming
  candidate's sections are all appended untested, since its leaves' bounds
  are its rest pose's and only its instance bounds are deformed, as the CPU
  builder culls it whole. Each phase's visible list, the late list and the
  late section queue, each with its count, are one buffer of the view's,
  the lists, with capacities that make every append a slot: the candidate
  count, and the queue's the cluster list's length, at least the sum over
  candidates of the most sections among each one's levels, as a region's;
  past a capacity a producer skips its write and the finalize clamps the
  count it reads, so a wrong capacity loses a list entry and never a bound
  (AR-12), except the queue's: an occluded section that finds no slot there
  is appended to the early set, drawn rather than lost. The late section cull is one
  dispatch whose workgroups the late finalize derives from the late
  visible list's two counts and the queue's: the late visible list's as the
  early section cull's, then one per 64 queue entries, a thread each, so no
  invocation walks a mesh's sections serially. The view writes its commands
  whole in its per-frame reset, from the scene's set table, each early,
  late and paired command one five-word `DrawCommand` that reads as either
  indirect form: `SECTION_VERTICES` (384) vertices, first vertex 0, first
  instance 0 and a zero count for a pulled draw, and the same words as 384
  indices, first index 0, base vertex 0 and first instance 0 for a paired
  one, so a reallocated list starts right and the scene writes nothing of
  the view's (AR-1); the reset zeroes the lists' counts too, and
  the dispatch buffer is the finalize's. The
  executor (Draw lists) then issues, per set with candidates and per phase,
  one `draw_indirect`, binding the pipeline, the material and the set's
  region as the draw-instance vertex buffer, so a draw's instances are its
  sections and no builtin carries an offset: `INDIRECT_FIRST_INSTANCE` is
  not needed, the vertex entry reads its draw instance as every geometry
  pass does, and DX12's builtins are right with or without wgpu's indirect
  validation (`instance.rs` 209-215). The frame records one draw per set and
  phase, a cascade one more per opaque set for its paired sections, and
  nothing per instance. The pulled vertex entry takes the
  mesh-relative index from the draw instance's first index plus the vertex
  index, as it takes the vertex index now, so the primitive identity and
  the ray source's rebase are unchanged, and emits a dummy vertex past the
  triangle count: a fixed finite point outside the clip volume, not Bevy's
  NaN, which WGSL leaves indeterminate and Metal's fast math may fold; a
  GPU-built cascade's casters take the same entry's caster form (the
  unclipped-depth variants for a device without `DEPTH_CLIP_CONTROL`): each
  vertex's index from the ray source, as the entry takes it, and its
  position from the positions slab the CPU-built casters draw from
  (Raster geometry), at the draw instance's first vertex, through the
  set's slab group, which the executor binds as group 3 where it changes;
  a deforming instance's from its deformed vertices and a mesh's without
  slab positions (a deforming model's) from the ray source; a masked
  material's texel coordinates and colour from the ray source, as now.
  A cascade's opaque set (its record's `SET_PAIRS`) draws its paired
  sections, those whose triangles pair (Ray source: each even triangle and
  the next are (a, b, c) and (a, c, d), a quad split `[0, 1, 2, 0, 2, 3]`
  in index order and starting on an even triangle, as the examples'
  meshers and Blender's quads give them, a lone last triangle aside), with
  one `draw_indexed_indirect` of its paired command over one fixed index
  buffer (`PAIRED_INDICES`: four slots a pair, drawn (a, b, c), (a, c, d))
  whose instances are its paired region's sections, the paired caster
  entry taking each slot to the corner it stands for, so the
  post-transform cache shades the corners a pair shares once, as the CPU
  builder's indexed draws did; the rest it draws pulled. Opaque casters
  take no screen-space derivatives, so an indexed draw of them is
  deterministic on Apple GPUs (`GeometryPass::pulled`); a masked
  material's casters sample its base map with implicit derivatives
  (`material_base_color`), so a masked set's sections stay pulled, and the
  camera never pairs. Other quad splits (`[0, 1, 2, 2, 3, 0]`),
  cache-optimised index orders and pairs shifted onto odd triangles do not
  pair, and get the slab positions' saving alone.
  **Indexed casters.** A static instance's mesh of more than one section
  whose sections do not all pair (`Mesh::indexed_caster`) is a cascade's
  indexed caster: its candidate carries `CANDIDATE_INDEXED_CASTER`, a
  cascade's instance cull leaves it (`CULL_INDEXED_CASTERS`), and the
  cascade draws it from its CPU-built indexed list
  (`view/draw_list/gpu/indexed.rs`, [D-163](decisions.md)) in the same pass,
  before its GPU-built sets: the mesh's 16 m caster clusters
  (`scene::shadow_clusters`), tested against the cascade's planes by their
  64 m groups first, adjacent visible clusters' index ranges drawn as one
  `draw_indexed` from its positions slab, so each vertex its triangles
  share is shaded once. The scene indexes the instances that hold one
  (`Candidates::indexed_casters`), so the list walks those alone, at any
  number of instances, instances that draw the same cluster range share one
  instanced `draw_indexed`, and a set counts the candidates a cascade's cull
  may take, so a cascade skips a set of indexed casters alone. A mesh of
  one section, or whose sections all pair, keeps the GPU-built list, which
  draws it for about what a draw call costs, and a moving or deforming
  instance's meshes keep it too, their clusters' bounds unposed
  ([D-180](decisions.md)). The camera never draws indexed: its passes
  take derivatives, which an indexed draw makes nondeterministic on Apple
  GPUs (`GeometryPass::pulled`, #354), WebGPU has no multi-draw, and
  wgpu's Metal backend issues an indirect draw a command with no count
  draw, so a section a command would cost a call each and compaction the
  36–39 MB a view #192 refused ([D-180](decisions.md)).
  The depth-only cascades are bound by the bytes their vertices fetch and
  then by their vertex invocations: a slab position is 12 bytes, a ray
  source vertex record 32, and a section's 384 pulled vertices are half as
  many again as an indexed draw shades of its quads (#192, below). Per-pass GPU time and the encode time per
  view on Metal and Chrome are measured against the CPU builder's at #19's
  scale before the CPU builder's camera and cascade populations are deleted,
  and the section cull's one workgroup a candidate, which idles most of its
  lanes on a one-section mesh, against one thread a section (RD-6).
  **Cascade cost (#192).** #190's cascades, pulling 32-byte records 384
  vertices a section, cost 0.22–0.25 ms more than the CPU builder's
  indexed draws on the `streaming` walk and 0.53–0.61 ms more at its
  headroom scale (Apple M5, median of the four cascades' timing groups,
  two runs each). Measured on those routes before choosing among #192's
  candidates: sections are 88–94% full (each mesh's sections are its
  128-triangle runs, only the last partial), and 192 more dummy vertices a
  section cost 0.02–0.06 ms, so commands bucketed by fill would save about
  0.01 ms; the fixed pattern alone, over the records, saved 0.03–0.16 ms,
  dense positions alone 0.13–0.38 ms, and both together 0.20–0.65 ms. The
  routes' meshers emit only paired quads, so every section there pairs.
  As shipped, against main: the walk 0.76 → 0.56–0.57 ms (before #190
  0.50–0.53), headroom 1.88–1.94 → 1.31–1.32 (1.32–1.33), the
  `irradiance_volume` cave 0.32 → 0.26; in Chrome the walk window 0.79 →
  0.59, the headroom window 2.62–2.69 → 1.84–1.90 (#190 measured 0.59 and
  2.03 before it); every final frame identical, bit for bit. On such
  content that restores the CPU builder's cost; on shared-vertex content
  it does in part: across 100 glTF models from the owner's games, sections
  are 87% full, 19% pair (61% of their consecutive triangle pairs match,
  but a section pairs only when all its pairs do), and a section holds
  0.41 distinct vertices a corner, which an indexed draw would shade once
  each, so most of their sections keep the slab positions' saving alone. Pairing is SGL3D's own
  (RD-2): Bevy's meshlets draw 384 pulled vertices a cluster with no
  reuse, and Wihlidal (GDC 2016) keeps reuse in GPU-driven draws by
  writing compacted index buffers each frame. Not taken, on a memory argument and
  a timing estimate rather than a measurement: Wihlidal's compacted index
  buffer written each frame (GDC 2016), which reaches any mesh's reuse
  but would write and read the visible sections' indices again each
  frame, about 36 MB at headroom, which at the M5's bandwidth is about
  what the reuse saves there, and hold an index buffer as large as 384
  indices a region slot, 39 MB a view at headroom. Also not taken: the
  cascades' own occlusion culling, whose two pyramids a 2048-texel cascade
  a frame would cost about 0.2 ms each (#199 measured 0.1 ms for a 1080p
  one), more than its whole regression; and Bevy's software raster of
  small clusters (`visibility_buffer_software_raster.wesl`, 64-texel
  clusters, `cull_clusters.wesl` 77), a second rasterizer with texture
  atomics the measured fix does not need.
  **Two phases.** Prepare runs the early phase for
  every GPU-built view after deform, and the shadow and opaque stages draw
  from its commands. With occlusion culling off, the opaque stage draws the
  one set in the form the device gives it, fused or two-pass. While
  occlusion culling runs, the renderer interleaves the opaque stage's depth
  part with the cull stage in either form: the depth part (the fused
  form's prepass, or the G-buffer pass) over the early set; the cull
  stage's late phase, which builds the pyramid from the
  opaque depth (Bevy's `downsample_depth.wesl`: R32Float, the depth rounded
  down to a power of two, its minimum per texel, the farthest surface in
  reversed-Z, so the test is conservative), runs the late instance cull over
  the late list, its finalize, then the late section cull over the
  candidates it passed and the queue, so a section hidden last frame inside
  an instance that was not is tested again; the depth part over the late
  set, loading the early one's depth (and the G-buffer pass its targets,
  with the anisotropy fallback at `Equal` over both sets where the device
  needs it); the cull stage's pyramid, built again
  from the complete depth for the next frame's early phase, as Bevy
  downsamples after its late prepass; then, while they run, the ray-traced
  or contact shadow stage; and the lighting part (the fused pass, or the
  lighting pass) once over both sets at `Equal`, then the sky, as Bevy's
  main pass draws both sets once
  (`occlusion_culling/mod.rs` 51-61), followed by ambient occlusion; the
  lighting part draws each set's early region then its
  late, in the depth parts' set order. The
  setting's cost is therefore the late depth part's load and store beside
  two pyramid builds and the culls,
  measured against the fused form on both routes (RD-6). Wicked's and
  Godot's culling has no late phase: an object occluded a frame ago shows a
  frame late, which the late phase avoids. Two-phase culling corrects
  itself: an instance or a section the early phase sets aside is tested
  again late against this frame's depth, so a pyramid or history that
  mismatches the frame costs time, never a surface. The per-frame counts and lists are
  zeroed by the frame's encoder before the early phase, so an abandoned
  frame leaves nothing stale; the pyramid is the cull stage's history
  (History), the last executed build's, which an origin move leaves
  untouched (screen-space depth, while the previous poses and matrices the
  early phase projects with are translated, Scene content); a frame whose
  history restarts, or whose last submitted frame built no pyramid, runs
  its early phase by frustum alone, as Bevy's first frame reads a
  zero-initialised pyramid, far in reversed-Z, that culls nothing.
  **Capabilities and fallbacks.** GPU draw lists need what S3D-1 requires
  already: compute and indirect execution, core on every backend and in
  WebGPU; no feature is requested for them and no device draws these views
  another way. Occlusion culling needs the pyramid's six storage textures
  per stage, which `graphics_device::limits` requests from the adapter
  (WebGPU's default is four); a pyramid of fewer levels than a pass writes
  gives each binding past its levels a 1×1 R32Float stand-in of its own,
  as the transmission copy's levels do, since WebGPU refuses a group
  whose writable bindings alias one texture (#1067); a device with fewer
  storage textures culls by frustum alone,
  and the effective configuration reports it
  (`View::occlusion_culling_in_effect`). The cull pipelines bind at
  most seven storage buffers to a compute stage, within S3D-1's floor of
  eight (the instance cull: candidates, chains, the object records, the
  sets, the lists, the statistics; the section cull: the lists, candidates,
  the object records, the ray source, the sets, the cluster regions, the
  commands with the statistics; the finalize: the lists and the dispatch
  buffer). Bevy keeps CPU culling and direct draws on
  WebGPU, whose preprocessing-only mode is gated on `IMMEDIATES`, twelve
  storage textures and ten storage buffers (`gpu_preprocessing.rs`
  1563-1600); SGL3D culls on the GPU there with the same draws as native
  (D-27). wgpu validates indirect draws by a compute pass per render pass
  on native backends unless the game's instance clears
  `InstanceFlags::VALIDATION_INDIRECT_CALL` (not on WebGPU); the draws here
  are few and offset-free, so nothing SGL3D does needs it either way, and
  the package README says what the flag costs. The pyramid's port carries
  Bevy's MIT/Apache-2.0 notice and AMD's MIT notice for SPD in a provenance
  header, since Bevy's file has none.
  **Order and ownership.** GPU-built lists draw their sets in set order and
  a set's sections in the order they passed, which an atomic decides, so two
  coplanar surfaces have no defined winner at equal depth: the CPU builder's
  guarantee that each instance's meshes draw in their model's order is
  withdrawn for the views it no longer builds, with a migration note (a
  coplanar overlay takes a depth offset or a decal). Statistics are per
  view, counted on the GPU (visible sections and their triangles by
  mobility: a cluster draw mixes mobilities, so a GPU-built view counts
  sections where a CPU-built one counts draws, and its draws are the
  commands encoded) and
  read back without blocking, the map requested at `finish_frame`, never
  within `render`: `View::geometry_stats` describes the most recent
  completed frame, with the blended list's CPU counts of that same frame,
  and reports none until a frame completes; `diagnostic_draws` reports the
  commands encoded, synchronously. The `diagnostics` feature also reads back
  each candidate's visible sections. `geometry_stats_by_model` borrows one
  completed report for any number of model lookups after one poll.
  `geometry_stats_for_model` uses the same report for a single model.
  Probe captures touch neither the cull stage nor the pyramid. Its caps
  (AR-12): the frustum's six planes, eight corners, `MAX_MESH_LODS` + 1
  levels of eight corners each, `MAX_MESH_SECTIONS` (65,536) sections a mesh,
  which `PreparedModel` refuses beyond with the typed error, striding 64 a
  workgroup, the queue's 64 entries a workgroup, and the pyramid's fixed
  mips; the finalize's clamp and two-dimensional remap bound every indirect
  dispatch.
  **Not taken**, each for a reason: Bevy's batched GPU preprocessing for the
  draws (above); Wicked's occlusion queries (a query and a draw per object,
  results frames late, the CPU still walking the objects) and Godot's
  authored occluders; reusing Crystal's or Velvet's depth hierarchy, which
  keep each texel's nearest depth for ray marching (`sgl-post-fx`'s
  `SSR_ComputeHierarchicalDepthBuffer.wgsl` `UpdateClosestDepth`;
  `godot_reflections_hiz.wgsl` 24-27, a maximum in reversed-Z) where the
  occlusion test needs the farthest, and are built after the receivers, at
  the trace's resolution, later than the late phase needs one; Bevy's
  single-layout pyramid build of twelve storage textures under immediates
  (`depth.rs` 399-430): SGL3D's two layouts of six, the second sampling mip
  6, and a uniform, so the floor is six; GPU-built lists for the local-light
  faces (their cluster cache draws only the faces that changed, #14), probe
  captures (authoring, unculled) and the blended list (sorted on the CPU, as
  Bevy sorts its transparent phase); and a CPU builder kept as a fallback
  for the GPU-built views, a parallel path AR-3 does not allow and that no
  device needs. The cascades take occlusion culling in a change of its own
  once the camera's is measured on the consumer's route: a pyramid and a
  split depth pass per cascade, which Bevy has only in part (its cascades
  carry `OcclusionCullingSubview`, `light.rs` 2044-2053, with GPU culling
  of shadow passes still a TODO at 2058), so it is SGL3D's design, not a
  port; #192 found its pyramids would cost more than the cascades'
  whole regression on the examples' routes (Cascade cost, above).
- **Material mip chains.** A decoded RGBA8 image (`Image::Rgba8`), or one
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
  on Metal ([D-78](decisions.md)). The stage runs in the frame's scene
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
  `Compiled` slot the renderer holds ([Program compilation](#shared-contracts)):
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
  ([D-78](decisions.md)).
  Rays and the decal atlas read an image's first level from the CPU image.
  The environment's panorama, which the backdrop samples at its first level
  alone, has one level. Both binding tiers build chains alike; the stage
  binds four sampled textures to its own fragment stage, within S3D-1's
  floor of 16.
- **Material samplers.** A material samples each map as its slot's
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
  maps it samples in the shader ([D-72](decisions.md)).
  `Settings::anisotropic_filtering` applies to the bound sampler where its
  magnification, minification and mipmap filters are all linear, as WebGPU
  requires and three.js r187 does (`WebGPUTextureUtils.js` 187–193). An
  authored nearest or non-mipmapped filter turns it off for that state. A
  non-mipmapped minification filter selects level 0 by nearest mip
  selection with `lod_max_clamp` 0.25, the Vulkan specification's emulation
  of OpenGL's `NEAREST` and `LINEAR` minification (VkSamplerCreateInfo), so
  a minified sample still takes the minification filter. Ray hits read each
  binding's state from the record and sample level 0, their one level
  ([D-45](decisions.md)), with its magnification filter and wrapping, as a
  sample at an explicit level of detail 0 does. The wrap formula is one
  function (`sampler_wrap`) for ray hits and the shader path alike; probe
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
- **Material map coordinates.** A material samples each map at the UV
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
  (`MaterialBindings::more_maps`, [Material records](#shared-contracts))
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
  ([D-80](decisions.md)). The fragment carries the second set as one
  interpolant more (`Fragment.uv1`), which the vertex stage reads from the
  mesh's stream only where `material_uv1_enabled` is set and leaves zero
  elsewhere, so a game's shader's `Fragment` uses 13 of WebGPU's 16
  inter-stage locations, and a program without a game's shader 11 ([D-180](decisions.md)), and a
  map added later takes none; a plain masked caster instead selects its base map's set in
  its vertex stage and transforms it in its fragment stage, carrying
  nothing more. A ray hit decodes its triangle's second
  set, and its position derivatives along it, only where a binding of its
  material samples it (`scene_decode_hit`), and resolves each map with
  `scene_map_uv`, which reads a binding's rows only where its bit is set;
  the any-hit cut-out test resolves the base map alike. The sampled level
  follows the resolved coordinates: the bound sampler's from their
  implicit derivatives, the shader path's from `dpdx` and `dpdy` of the
  same value; ray hits sample level 0 ([D-45](decisions.md)), and a ray
  hit's bump step is a texel along the bump map's own coordinates. A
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
  default-on `mikktspace` feature, [D-88](decisions.md),
  [D-97](decisions.md)) on that set as stored, in the mesh's own space and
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
  (`map_uv_texel_frame`, [D-83](decisions.md)), so a flat triangle with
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
  The lightmap chart is not a material UV set: `Vertex::lightmap_uv` and its
  bounds, and for a lightmapped material the first set through the
  lightmap's chart transform, select it, whatever `uv1` holds or the maps
  sample.
- **Binding tiers.** What lit group 0 and a material bind depends on the
  device's sampled textures per stage, in two tiers ([D-31](decisions.md)):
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
  it. It is no setting (S3D-6): what the lights and a material bind is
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
  disagree. Lit group 0's bindings are `Basic` but the lightmap's and
  the irradiance atlas's directionality and the dynamic GI volume's probe
  texture (`group0::tier`). Group 2's map bindings are one table beside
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
  ([Material records](#shared-contracts)); the authored map (image and sampler) and the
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
  **Fallbacks and reports.** On `Basic`: baked light from the lightmap and
  the irradiance atlas is non-directional, the all-zero lobe
  `baked_map_irradiance` already reads as a layer without one, and the
  scene validates a map's directionality but uploads that sentinel in its
  place (`static_lighting`, by its binding's tier); `Settings::dynamic_gi`
  resolves to `Off`, the renderer builds no dynamic GI stage and
  `Renderer::dynamic_gi_in_effect` reports it, the saved choice unchanged
  (S3D-6); and the Extended maps give way to their factors, the clearcoat
  normal map to the geometry normal, the iridescence thickness map to
  the thickest thickness, a separate occlusion map to none (occlusion 1:
  ambient, baked and environment light un-occluded and no
  micro-shadowing), packed occlusion still shading, and the specular and
  specular colour maps to `specular` and `specular_color` alone, as glTF
  defines a material without them; and
  transmissive surfaces blend the light behind them through, unrefracted
  (no copy is bound).
  `Renderer::binding_tier` reports the tier, and the package docs list what
  each binds. `Basic` keeps the shadows, fog, decals, specular probes,
  lightmaps and the irradiance atlas, the irradiance volume, every
  reflection method, and the base, metallic-roughness (with packed
  occlusion), emission, normal and bump maps in four map bindings. Probe
  captures and other bakes are content: one taken on an `Extended` device
  carries what its maps and lights did there, which a `Basic` device's own
  shading lacks, and nothing checks it.
  **Providers.** WGSL names a binding only where its tier is in effect:
  wgpu checks the bindings an entry point reaches before override
  constants apply, so a binding under any branch must be in the layout,
  and the tier is a choice of composition, not a constant. Each tiered
  group declares its `Basic` bindings in its bind module (`bind_lit.wgsl`,
  `bind_material.wgsl`) and its `Extended` ones in a module of their own
  (`bind_lit_extended.wgsl`, `bind_material_extended.wgsl`); two provider
  modules a group, composed roots as the shadow-mask pair is (a program
  composes exactly one), define the same functions. `lit_extended.wgsl`
  reads the baked maps' lobes and, through `dynamic_gi_sample.wgsl`, the
  dynamic GI volume's irradiance; `lit_basic.wgsl` returns the all-zero
  lobe and a volume that lights nothing. `material_maps_extended.wgsl`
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
  ([D-87](decisions.md)); `view::pipelines` keeps a program set for each.
  One function a group chooses a program's
  provider for the tier (`shading::lit_provider`,
  `shading::material_provider`): every program that composes `SURFACE`
  composes the lit one, the geometry program
  (`geometry_program(shadow_mask, tier)`) and the tracing stages' programs
  (`TracePaths`, over the lit layout and its tier) among them, and the
  geometry program the material and transmission ones too
  (`shading::transmission_provider`). The dynamic GI trace binds the
  probes itself and runs on `Extended` alone. `MATERIAL_SURFACE_RASTER`
  owns raster material evaluation, composed by camera geometry and custom
  masked casters with their tier's material provider. Plain casters retain
  base-colour-only sampling. White is the neutral of a
  multiplicative map; a map whose white texel is not its neutral (a
  normal-type map, the anisotropy direction) is gated by its bit on both
  the raster and ray paths, which the factor-alone fallback depends on.
  The layout test checks each tier's lit group 0 and group 2 layouts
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
  layout's groups, and the [Bind groups](#shared-contracts) row counts
  each layout on each tier. `Basic`'s layouts stay within S3D-1's floor,
  its blended layout at it, and `Extended`'s within 48, which the floor
  and ceiling tests hold. `Extended`'s blended layout binds 39: lit group
  0's 13, nineteen map bindings and group 3's seven (the method's result,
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
  optional feature and asserts `Basic` and dynamic GI off: it catches a
  binding, storage buffer, storage texture or attachment byte past the
  floor, a misselection, or an `Extended` binding composed below 48. The
  ceiling test runs them on a device of those limits but exactly 48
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
  **Not taken**, each for a reason: a third tier at 21 that kept today's
  look on devices with 21 to 47 ([D-31](decisions.md)); a ceiling of 31,
  which no backend offers as a tier and which would hold ten new maps
  against #242–#245's fourteen; packing the lightmap's directionality
  with its irradiance (RGBA8 or BC7 against RGBA16F or BC6H,
  `scene/static_lighting.rs`) or the lightmap with the irradiance atlas
  (their pages' sizes differ); the directional cascades in the
  local-light atlas, as Wicked Engine draws them, a larger rework than
  `Basic` needs, at the atlas's resolution; dropping on `Basic` the
  irradiance volume, the game's authored content, the emission map, or
  the blended surfaces' screen-space reflections, each more visible than
  dynamic GI, an optional quality setting already; repacking a material's
  images at load, which costs time and memory and needs matching sizes
  and UVs; and bindless binding arrays, a native specialisation of their
  own that nothing needs yet.

## Rules

1. **AR-1 — One direction.** Dependencies follow the layer order, and a stage
   never reaches into another stage. Cargo checks crate boundaries
   ([testing](testing.md) 6); inside `sgl-3d`, Rust visibility cannot express
   the layer order, so AR-10's review holds it. A layer becomes its own crate
   when a consumer needs it alone or review fails to hold its boundary.
2. **AR-2 — One owner.** Every layout, encoding, formula, constant and binding
   has one definition: one per language where Rust mirrors WGSL, tied by the
   layout test. A second copy is a defect, including a struct redeclared in
   another shader. A port's own upstream helpers are not copies.
3. **AR-3 — One pipeline.** A feature takes a place in the stage order; it does
   not build a path around it. A second implementation of a stage exists only
   as a setting with a real trade-off (S3D-6) or for a benefit measured on the
   consumer's route, and it writes the same targets under the same contract.
   Using an optional device feature where the adapter has it, or a device
   limit above S3D-1's floor (S3D-1), such as subgroup operations or the
   Extended binding tier's bindings, with the portable code or the Basic
   tier as the fallback, is that stage specialised, not a path around it:
   take a measured native speed-up even where the browser cannot have it.
4. **AR-4 — Thin renderer.** `renderer` holds no pipelines, shaders or
   per-feature logic. It selects and orders stages and lends them what they
   share.
5. **AR-5 — Typed boundaries.** Named fields and enums. No positional option
   packs, no floats as flags, no environment variables steering library
   behaviour.
6. **AR-6 — No game in the library.** S3D-2 covers names, constants and special
   cases too. A mechanism only one game could want lives in that game.
7. **AR-7 — Small public surface.** Games use `Scene`, `Renderer`, `View` and the plain
   data they take and return. Everything else is private, and an entry point
   becomes public when a consumer needs it. The values S3D-6 makes settable,
   and the defaults or constructors that build them, are part of that plain
   data whether or not a game uses them.
8. **AR-8 — Cohesion.** A module does one thing. Before adding to a Rust file
   that passes about 600 lines, or to a type that owns resources for two
   concerns, split it by concern; spreading one type's `impl` across files
   does not count. Ports and tests are exempt. WGSL is written one statement
   per line with descriptive names; a port keeps upstream's names and order so
   it can be diffed.
9. **AR-9 — Design before code.** A change that adds or alters a stage, a
   shared contract, a layer boundary or a public type says in its issue or
   change description where it plugs in: its place in the stage order, what it
   reads and writes, the contracts it touches and what it deletes. If it does
   not fit this spec, amend the spec first, in the same change.
10. **AR-10 — Review structure.** A change covered by AR-9 gets an independent
    agent review against this spec, obtained and resolved before it lands. It
    never waits on the owner. Other changes do not need one: the agent that
    lands them reads the diff ([Contributing](../CONTRIBUTING.md#deliver-a-change)).
11. **AR-11 — Leave it cleaner.** RD-3 applies to structure. A change leaves no
    compatibility shim, parallel path or dead option behind. Work that finds a
    breach of these rules in the code it touches fixes it or files the issue.
12. **AR-12 — Loops end.** Every GPU loop (`loop`, `while`, `for`) has an
    explicit upper bound that no data can raise: a named compile-time
    constant, or a product of such constants. A pipeline-overridable
    constant set from a Rust constant counts as one. A count read from a
    buffer is not a bound, nor is one only clamped to a buffer's length,
    which can still mean millions of iterations. The bound counts every
    iteration one invocation makes, nested loops included: walks nested in
    one another share one budget, not caps per level whose product dodges
    the rule. Data may end a loop earlier, never later. This covers BVH traversal, a ray query's candidate loop, ray marching, light, decal and probe
    list walks, particle updates, linked lists, work queues, culling passes
    and anything else whose termination depends on data. Each cap has one
    owner (AR-2), with a Rust twin tied by the layout test where it crosses
    the boundary; it sits generously above the legitimate worst case, with
    the reason beside it, citing engine practice where there is some (AMD's
    FidelityFX SSSR caps a ray's `max_traversal_intersections`). A loop that
    reaches its cap fails safe and defined: a ray reports a miss, a list
    stops. A walk along links also makes strict progress, stopping at a link
    that does not lead forward. Corrupt data then costs a wrong answer,
    never a hung GPU, which freezes the machine's display with it. A
    game's shader module is held to it when it is added
    (`Scene::add_shader`), and so is a game's HDR effect
    (`Scene::add_hdr_effect`), which runs at every pixel: its every loop is a counted loop (a counter of
    `i32` or `u32` that starts at a literal or constant, is tested against
    one before each iteration, or after it in `break if`, and is changed
    only in its `continuing` block by a positive constant step, the test
    and the step each reading the counter in the loop's own test and
    update statements, never a value computed elsewhere, and a `break if`
    loop inside another loop restarting its counter just before it), and
    one
    call of each function makes at most `SHADER_LOOP_BUDGET` (256)
    iterations in all, nested loops' counts multiplied, one loop after
    another's added and a call's callee's counted: the invocation's budget,
    not a cap per nest.
13. **AR-13 — Programs compile in jobs.** A stage creates a shader module or
    a pipeline only through a `Compiled` slot (`view::compile`, the Program
    compilation contract): never with the device directly where it encodes,
    and never in a constructor (`Renderer::new`, `Scene::new`, `View::new`
    and `View::resize` create none). The slot's closure makes the stage's
    program set (its modules, pipelines and layouts, with what the stage
    makes once beside them from the device alone) and nothing sized by a
    view, and owns everything it reads, so it runs on any thread. Where the
    stage encodes it asks the slot through the frame's `Compiler`
    (`FrameContext::compiler`): a frame gets the programs, created in place
    if no job made them; a planning pass (`Renderer::compile`) that finds
    them missing gets none, and the stage leaves that pass's commands out.
    What a stage hands other stages in such a pass selects the programs they
    would select in the frame: a stage whose result selects another's
    programs keeps that result's targets outside the slot and hands it on.
    A program first used the frame after (one that waits for the view's
    history) is asked for in the planning pass of the frame before. A module
    shared by pipelines that compile apart is a `SharedModule`; a cache
    keyed by a variant holds a slot for each key; a program that comes from
    a game (a shader a material or an effect names) is built from source
    text the closure owns. `sgl-post-fx`'s techniques compile through its
    own `PipelineCompiler`, which SGL3D's adapter implements over a slot.
    `sp-fidelity`'s pipelines are the one exception (Shape); the diagnostics
    observers create theirs in place, and a probe capture's are slots that
    `compile`'s planning capture reaches for each live probe and a bake
    reaches in place (the Program compilation contract). The guard is
    `every_stage_compiles_in_jobs_*` (`renderer/compile_tests.rs`): over
    the configurations that exclude one another, wgpu's own count of the
    device's shader modules and pipelines must not change across any
    `compile` call, any of the first three frames or the level's live
    probe's first refresh, the jobs joined in between. A new stage joins it in the change
    that adds it: it turns itself on in the fixture's settings (`every_pass`,
    or the configuration that can run it), adds the content it draws to
    `Level::rich`, and names its jobs' labels in that configuration's
    `reaches`, which fails the guard if the fixture stops running it.
14. **AR-14 — No steady-state per-frame allocations on the render hot path.**
    Once a view has warmed up at a given resolution, feature set, and
    high-water mark of scene content, steady-state rendering (`Renderer::render`,
    `Renderer::finish_frame`, `Scene::prepare`, every stage's `prepare`/`encode`,
    and `sgl-post-fx`'s `execute` — including camera motion, dynamic transforms,
    lights, sprites, and ping-ponging temporal targets) performs **zero SGL-side
    CPU heap allocations** (`Vec::new`, `vec![]`, `.collect()`, `HashMap::new`,
    `String`/`format!()`, `Box::new`, `Arc::new`, `slice::sort_by` merge
    scratch) and **zero GPU resource creations** (`create_buffer`,
    `create_texture`, `create_texture_view`, `create_bind_group`, or extra
    `create_command_encoder` calls). Prefer struct-owned scratch `Vec`s cleared
    with `.clear()` (preserving capacity), fixed-size stack arrays, `sort_unstable_by`
    with deterministic tie-breaks, and cached `BindGroup`s sized for alternating
    parity slots (`[CachedGroup; 2]` where inputs ping-pong). Allowed outside
    steady state: high-water-mark growth when a frame exceeds a prior peak,
    first-frame/cold init, viewport resize, toggling a feature on or off, scene
    asset/material edits, releasing idle resources, and driver/`wgpu`-internal
    allocations SGL does not control. Cached bind groups must drop replaced
    `TextureView` handles on resize or feature disable so pooling never holds
    idle VRAM (#1007). See [D-144](decisions.md).

## Open questions

- None at present.
