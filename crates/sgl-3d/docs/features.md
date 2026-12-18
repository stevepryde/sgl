# SGL3D features

What SGL3D renders, the API to reach for, and where the detail is. The
settings a game chooses are listed in [settings](settings.md).

## Platforms

Native (Metal, Vulkan, DX12) and the browser (WASM + WebGPU) run the same
features, with these exceptions. FSR3 runs in both where the
adapter has `float32-filterable` and six storage textures a stage, as
Chrome's does on Apple silicon. A browser has no texture atomics, so the
port keeps the reconstructed depth's atomics in a buffer; with
`texture-formats-tier2` (Chrome) it keeps the SDK's formats, and without it
it takes WebGPU's core formats for about 1.6 times the memory. Anywhere else
TAA runs in their place and `View::fsr_error` says why. Hardware ray tracing
needs ray queries, which WebGPU does not have: there, as on any device
without them, rays trace the software BVHs. WebGL2 is not a target: SGL3D needs compute.
[Browser](../README.md#browser-wasm--webgpu).

A device takes a binding tier by its sampled textures per shader stage,
which `graphics_device::limits` requests from the adapter:
`BindingTier::Extended` at 48 or more (Metal on macOS and Apple4 and
later, DX12, Chrome's upper tier), `Basic` below, down to WebGPU's default
16 (a browser's default adapter, iOS GPUs older than Apple4 at 23); a
Vulkan driver lands in either, by its `maxPerStageResources`.
`Renderer::binding_tier` reports it. Both tiers support baked and live
specular probes and dynamic GI when scene ray data is enabled
(`Renderer::dynamic_gi_in_effect`). On `Basic`, volume paths are off
(`Renderer::volume_paths_in_effect`), a material's anisotropy, clearcoat,
iridescence, transmission, thickness, sheen, diffuse transmission, specular
and specular colour maps give way to their factors (a clearcoat normal map
to the geometry normal), and an occlusion map in an image of its own to no
occlusion while one packed in the metallic-roughness map still shades, in
raster and rays alike, and transmissive surfaces blend the light behind
them through unrefracted. A probe captured on an
`Extended` device keeps what its maps and lights did there.
[Binding tiers](../README.md#binding-tiers).

## Content

- **glTF 2.0 meshes**: triangles, strips and fans, their attributes floats or
  `KHR_mesh_quantization` integers, their buffers optionally compressed
  with `EXT_meshopt_compression` or `KHR_meshopt_compression`, with
  metallic/roughness, normal and bump maps (a bump usually shows stronger
  in world-space reflections and dynamic GI than to the camera: its
  strength is per pixel in raster, as three.js's, and per metre at ray
  hits, [D-45](../../../specs/decisions.md)), an
  occlusion map, which also shadows direct light (micro-shadowing,
  [D-66](../../../specs/decisions.md)): packed in the metallic-roughness
  image's red channel (ORM, read from that map's sample, no sample of its
  own) on both tiers, in an image of its own on `Extended`,
  `KHR_materials_clearcoat` (its
  clearcoat, roughness and normal maps on the `Extended` binding tier),
  emission, unlit,
  `KHR_materials_anisotropy`, `KHR_materials_iridescence` (a thin film
  over the base, its maps on `Extended`), `KHR_materials_sheen` (cloth) and
  `KHR_materials_diffuse_transmission` (leaves and paper lit from behind),
  their maps on `Extended`, `KHR_materials_ior` and
  `KHR_materials_specular` (a dielectric's F0: water's IOR 1.33 gives
  0.02; the specular strength and colour maps on `Extended`, a metal
  untouched by them), and `KHR_materials_transmission`, `KHR_materials_volume` and
  `KHR_materials_dispersion` (their maps on `Extended`), and
  `KHR_lights_punctual` lights as data (`Asset::lights`), which the game
  places and installs, and `EXT_mesh_gpu_instancing` nodes as one model a
  mesh and its placements (`Asset::instanced`, `AssetIds::instanced`),
  which the game installs as instances. Each map
  (`asset::MaterialTexture`) keeps its
  texture's sampler (nearest or linear filtering, mipmapped or not, and
  repeat, mirror or clamp on each axis), samples the UV set it names,
  `TEXCOORD_0` or `TEXCOORD_1` (two sets; `TEXCOORD_2` on fails the load),
  through its own `KHR_texture_transform`, on both binding tiers, so
  quantised UVs sample at their authored range; a material with a map on
  the second set or transformed draws with pipelines of its own, a second
  set costs its meshes 4 bytes a vertex, and first-set content pays nothing
  ([Material textures](../README.md#material-textures)). `TEXCOORD_1`
  loads as `Vertex::uv1`.
  `asset::load` (a file), `load_slice` (bytes), `load_slice_in_browser`
  (bytes; the browser's way, its images decoded by the browser off the
  page's thread into `Image::Browser`, which decals cannot take),
  `load_with_options` and `load_slice_with_options` (`LoadOptions`: an
  independent checked source/decoded byte caps, an emissive strength cap,
  images the game supplies, which are never decoded,
  a selection of mesh nodes for named rigid parts, and `tangents`), or a
  procedural `asset::Asset` (`asset::Material::default()` is glTF's default
  material). File references are percent-decoded relative regular files
  beneath the glTF's directory, without parent segments or symlinks;
  base64 data URIs and GLB are supported. External buffers must match
  `byteLength`; encoded sources share a default 4 GiB native / 1 GiB browser
  cap. `LoadBudget::new` can explicitly change the source and decoded caps
  without weakening structural validation or changing GPU limits.
  [Loading details](../README.md#asset-and-environment-limits). A file that
  requires an extension SGL3D does not support fails to load; one it only uses is left out and listed in `Asset::ignored`,
  with occlusion maps on `TEXCOORD_2` or above, which load as none, the
  images no sampled map uses, which are
  neither read nor decoded, vertex attributes nothing reads
  (`TEXCOORD_2` on, `COLOR_1` on, `_NAME`), and morph target displacements
  other than position, normal and tangent (`TEXCOORD_n`, `COLOR_n`). A tangent along its normal
  (within 0.02°) is absent except on an anisotropic material, which
  refuses it. A primitive without `TANGENT` whose material has a normal
  map, anisotropy or a clearcoat normal map on the normal map's UV set
  gets MikkTSpace tangents at load, as glTF 2.0 defines absent tangents
  (`LoadOptions::tangents`, `TangentFrames::Generate` by default): about
  0.75 µs a triangle on the CPU, native and in the browser alike (7–16 ms
  for the Khronos assets without tangents; a primitive in which more than
  1 024 triangles share one vertex is listed in `Asset::ignored` and keeps
  the per-triangle frame, since the cost grows with that count's square),
  and splits only where a
  mirrored seam needs two frames (a few vertices). Nothing else pays: a
  primitive with `TANGENT` or a material without those maps runs nothing.
  Export tangents from the authoring tool to skip it, or load with
  `TangentFrames::AuthoredOnly` to keep the milliseconds: such a
  primitive's normal maps then take the frame of each triangle's
  coordinates, which turns at triangle edges where a baked map expects a
  smooth frame, and an anisotropic one fails the load. Building without the
  default `mikktspace` feature drops the generator and its `bevy_mikktspace`
  dependency: such a primitive then takes that triangle frame under either
  setting and is listed in `Asset::ignored`. A material takes
  its meshes' vertex tangents for its normal maps while every mesh drawing
  it has them, and each triangle's frame otherwise. Other
  unsupported features return errors rather
  than partial models. Sparse accessor indices must strictly increase and
  stay below the accessor's count; invalid ones fail the load.
  [Limits](../README.md#asset-and-environment-limits).
  Valid node trees have no depth limit within the asset load budget; roots
  and children load depth-first in declared order, preserved within each batch.
- **Compressed material textures**: a material image is decoded RGBA8, whose
  mips the GPU builds before it is first drawn, caller-prepared colour/data
  RGBA mip chains, or a BC7, ETC2 RGBA8 or ASTC 4×4 mip chain uploaded as stored
  (`asset::Image::Compressed`, read from KTX2 with
  `CompressedImage::from_ktx2`; request the corresponding adapter-supported
  `graphics_device::texture_compression_features`). Games compress
  in their export step and supply the chains while a glTF loads
  (`LoadOptions::images`). Ray hits share raster views on native devices with
  non-uniform binding arrays. The software sampler decodes BC7 blocks
  on WebGPU, on devices without those arrays and for overflow images.
  ETC2/ASTC ray sampling and decals need an explicit decoded companion.
  A no-ray scene can omit that companion for ordinary material textures.
  [Compressed material images](../README.md#compressed-material-images).
- **Skinned meshes and morph targets**: the loader imports skins (four
  influences per vertex), morph targets (up to 256 a mesh), the node
  hierarchy and animation clips as plain data (`deformation`, `Asset::rig`).
  Each skin influence needs finite nonnegative weights with a finite positive
  f32 sum. `animation::Pose` samples a clip at the game's time as glTF
  interpolates it (clamped or looped), crossfades poses and layers additive
  clips against a reference pose, reusing its buffers; the game
  owns clocks, transitions, state machines, masks and layer order, and gives
  each instance its joint matrices and morph weights every frame
  (`Pose::local_matrices`, `Rig::joint_matrices` into a reused
  `JointMatrices`, `Scene::set_instance_deformation`), allocating nothing
  per frame on the CPU once those buffers have their size. SGL3D morphs
  and skins each changed instance once per frame in compute, and every pass
  draws the result: motion from the last submitted frame's pose,
  culling by skinned bounds, shadows in the cascades and the local-light
  atlas. A deforming instance moves and keeps its model; rays see it only
  with hardware ray tracing, which budgets recurring deformed BLAS rebuilds
  while retaining a coherent last-built ray pose snapshot when deferred.
  Identical replayed poses are elided automatically; changed poses deform
  raster geometry at full rate and redraw affected shadow faces. Rigid meshes stay baked at
  their nodes' rest transforms; clips move them only as named rigid parts.
- **Spring bones**: hair, tails, straps and loose clothing swing, settle
  and stay out of the body (`spring_bones`): the game names chains of rig
  nodes (`Chain`: tip length, stiffness, drag, gravity, radius) and sphere
  and capsule colliders on body nodes, and steps them once a frame with the
  sampled pose, the instance's world matrix, a wind force and its `dt`.
  Chains side by side tie into a cape or skirt (`Sheet`, open or closed):
  links at each depth keep the pose's spacing and collide with the
  colliders. Godot's VRM spring bone at a fixed 1/60 s, so the motion does
  not depend on the frame rate; CPU only, writing nothing but the chains'
  rotations.
- **Scene**: starts empty; the game adds, replaces and removes materials,
  models, instances, lights, decals and environments between frames (`add_…`,
  `set_…`, `remove_…`), each named by the identity its addition returned.
  A model arrives as a `PreparedModel`, built from its meshes with
  `PreparedModel::new` on any thread, so geometry made at run time is
  prepared on the game's workers and the scene only places and copies it.
  Each vertex packs into 28 bytes with one UV set. It keeps exact positions,
  normals and tangents within 0.01°, 16-bit UVs across each mesh's UV
  rectangle, and vertex colours
  as 8-bit sRGB clamped to 0..1
  ([limits](../README.md#asset-and-environment-limits)).
  Buffers grow as content is added; content in use cannot be removed.
  [Lifecycle](../README.md#retained-scene-and-frame-lifecycle).
- **Views**: several images of one scene in a frame (a split screen, an
  inset, a rear view, editor viewports): a `View` each, listed in one
  `Renderer::render`, each with its own camera, settings, output, targets
  and temporal history. The first listed steers what the scene has one of
  (dynamic GI, ray tracing, material filtering). A view left out of a
  finished frame restarts its history.
  [Several views](README.md#several-views), `examples/views.rs`.
- **Render textures**: a view's picture on a surface of the scene, live
  (an in-world monitor): the scene owns the texture
  (`Scene::add_render_texture`), a view draws into it
  (`ViewOutput::RenderTexture`) and a material shows it as its emission map
  (`SurfaceMaterial::emission_render_texture`), on both binding tiers and
  in the browser, with no readback. The screen shows this frame's picture
  however the views are listed; a view that shows its own picture shows its
  last. The feed renders only while a view has the screen in its frustum.
  Limits: emission only, no mips, one producer view a texture a frame; rays
  and dynamic GI see the screen's authored emission map.
  [A view on an in-world screen](README.md#a-view-on-an-in-world-screen),
  `examples/monitor.rs`.
- **Planar reflections**: a mirror, a polished floor or moving water that
  shows the scene mirrored in it, what is behind the camera and what moves
  included, with no rays and no bake: add the plane
  (`Scene::add_planar_reflector`) and name it in `SurfaceMaterial::planar_reflector`
  on an opaque or masked surface or a [lit transmitting receiver](README.md#a-mirror-or-a-water-plane). Each view that
  shows the surface renders the scene again from the mirrored eye, over
  the surface's bounds on screen and a guard band about them, at
  `Settings::planar_reflections`
  (`Quarter`, `Half` by default, `Full`; `Off` for none), on both binding
  tiers and in the browser. Out of view it renders nothing, and two
  seconds out of view it holds nothing; every reflector in view costs that
  view a render, occluded or not, up to 255 a view. Normal maps bend the
  picture, which fades to the surface's environment and probe specular
  where they bend it past its guard band or the screen's edge.
  A transmitting receiver filters its picture by roughness. Full coverage
  skips screen-space tracing. Transparent objects below the maximum wave
  height are clipped from the picture. An opaque mirror sharing the picture
  keeps the clip at the mean plane even in troughs. At missing or partial
  coverage the usual reflection chain fills the gap. With SSR, the
  `planar receiver filter`
  pass uses nine extra bytes per render pixel while a receiver is shown.
  Without SSR the filter runs inside `planar reflection`. Opaque pictures
  stay sharp. Only perspective cameras are supported. A mirror in a mirror
  shows its environment specular. The picture has no antialiasing. Fog and aerial
  perspective are taken once along the reflected path, from the eye to the
  mirror and on to what it shows.
  Planar reflections,
  `examples/planar_reflections.rs`.
- **Instances**: model placements (`InstanceState`; `InstanceState::new(model)`
  is at the origin and shown in every view), static or moving. Static
  instances write no motion. Baked specular probes capture static instances.
  Live refreshes also show moving instances. Pose them each frame with
  `Scene::set_instance` and, for deforming models, `set_instance_deformation`.
  They write motion from the last submitted frame.
- **Render origin**: positions are `f32` in the scene's render frame, which
  `Scene::move_origin` moves by an exact delta, so a large or streamed world
  renders near the origin. Motion, local shadow caches and histories carry
  across the move with no history restart (directional shadow cascades redraw
  on the moved frame so translated `f32` poses stay exact).
  [Lifecycle](../README.md#retained-scene-and-frame-lifecycle).
- **Alpha modes** (`AlphaMode`, glTF `alphaMode`): masked materials are cut
  out below their cutoff in every view, shadow and ray; blended ones are lit,
  fogged and drawn back to front over the frame, writing no depth or motion
  unless marked to receive screen-space reflections. They cast no raster
  shadow. Set `SurfaceMaterial::ray_alpha_cutoff` on non-transmitting blends
  to test coverage on rays. Directional rays respect `casts_directional_shadow`.
  Alpha fades all of a blended surface's light, or with `keeps_specular`
  only its reflected and transmitted diffuse light and emission, its
  reflections staying full (glass).
- **[Diving through water](README.md#diving-through-water)**. One optional
  `WaterMedium` partitions camera rays at the displaced top, even inside the
  near clip. A placed local field and an optional ocean share one mesh.
  A mask supplies shore distance for damping and foam, computed only on
  edits under `water shore`. Both tiers apply extinction, in-scattering
  and internal reflection.
  The `waterline` pass uses a colour copy and a depth interval (16 bytes
  per render pixel together). Temporal AA adds two single-byte path images.
  Views missing the basin skip the pass and drop these targets.
- **Transmissive glass and water** (`SurfaceMaterial::transmission`,
  `thickness`, `attenuation_distance`, `attenuation_color`, `dispersion`;
  the IOR refracts): the light behind the surface passes through it,
  refracted, blurred by its roughness, dimmed beneath its sheen and coat,
  tinted by its colour and Beer-Lambert's attenuation across its thickness,
  each colour refracted
  apart by its dispersion; its reflections stay full. Drawn with the
  blended surfaces whatever its alpha mode, so it casts no shadow, takes no
  ambient occlusion, rays pass through it and probe captures leave it out;
  it shows the opaque frame behind it, not other blended or transmissive
  surfaces, nor an opaque object in front of it; a volume draws its front faces alone (water is not seen from
  below); decals tint it. Give glass its own material. On `Extended` the
  frame is copied each frame that shows one; on `Basic`, and in what
  screen-space reflections see of it, the light behind blends through
  unrefracted.
- **Blended receivers** (`AlphaMode::Blend { receives_screen_space_reflections:
  true, .. }`): water or glass, with the normals the game animates, that
  receives the frame's screen-space reflections where it is the nearest
  receiver, and that TAA, FSR and motion blur reproject by its own motion.
  One reflecting layer per pixel; a transmissive receiver refracts too. Move
  water's waves with a shader's vertex function and add their detail with
  scrolling normal layers; a mesh replaced every frame with
  `Scene::set_model` is prepared again, ray BVH included, every frame.
- **Micro-detail and wetness** work on both tiers. Give `asset::Material`
  a linear RGB normal `detail_image` index. Set `micro_detail` to repeat it
  on UV0 or across three world planes. Set `wetness` independently to darken
  porous dielectrics and smooth the base reflection. Neither changes the coat.
  Edit either through `SurfaceMaterial`. Raster captures and game shaders see
  the result. Secondary rays see the underlying material. On Basic, detail
  uses the slot otherwise available to a fragment texture input.
- **Scrolling normal layers** (`asset::Material::normal_layers`,
  `SurfaceMaterial::normal_layers`, `NormalLayer`): a material's repeating
  normal map drawn as two layers, each with its velocity, scale and
  strength, moving with `FrameInput::elapsed_seconds` (an `f64`) in every
  view and ray: water's waves with no per-frame upload, on static instances
  too. Precise however long a session runs. FSR is told where they move,
  opaque surfaces included, as AMD asks for animated textures.
- **Programmable surfaces** (`Scene::add_shader`, `SurfaceMaterial::shader`
  through `Scene::set_material`): the game's WGSL vertex and surface
  functions for a material, run in every pass that rasterises it (G-buffer,
  lighting, receivers, blended draws, FSR's composition pass, captures,
  cascades and local-light faces), with motion and culling that follow
  them: waves on static water chunks, wind on vegetation, glass of varying
  thickness, with no per-frame upload. On `Extended`, a blended draw's
  surface function reads the opaque depth behind it (`scene_depth_behind`)
  and, for a material that bounds a volume, the length of its view ray
  inside that volume and what ends it (`scene_volume_path`: to the exit,
  an opaque object inside, or from the eye inside it), measured each frame
  from depth layers of its deformed geometry (`Settings::volume_paths`),
  for absorption by finite glass or liquid. The game owns the
  [material shader](../README.md#programmable-surfaces).
- **[Water caustics](../README.md#water-caustics)** focus one directional
  light through a simulated or authored surface onto a submerged material.
  The camera can see the receiver alone. Select Low or High per view.
- **[Open water](../README.md#open-water)** (`Scene::add_ocean`) provides
  world-space displacement, displaced normals, slopes, folding and optional
  whitecaps at explicit times (|seconds| ≤ 10¹²).
  Stitched patches and distance filtering cover near and aerial views.
- **[Local water](../README.md#local-water)** (`Scene::add_water_field`)
  propagates wakes across a bounded, constant-depth basin. Closed cells
  reflect ripples. Fixed steps carry fractional time between frames.
  All views share height, slopes and optional foam.
  Floaters can sample the finished surface asynchronously.
- **[Displaced ray geometry](../README.md#displaced-ray-geometry)** lets
  an instance supply model-space positions for world reflections, dynamic GI
  and traced shadows. Prepare updates reachable edits across all views,
  including off-camera casters. `Scene::use_material_ray_displacement` runs
  the material vertex shader on the GPU without per-frame vertex uploads.
  With CPU positions a changed mesh costs a packed vertex upload
  and either a portable triangle BVH rebuild or a hardware BLAS build.
  Unchanged CPU meshes reuse their geometry. Clear with
  `Scene::set_instance_ray_positions(id, None)`.
- **[GPU inputs](../README.md#gpu-inputs-for-shaders-and-hdr-effects)** for
  either program accept float textures (2D, array, 3D) and read-only
  storage buffers. Share a simulation across draws and views. Alternate
  handles to preserve vertex motion without copying the field. Changes to
  shading, including through displaced position or depth, reject local
  history for that frame. Keep view outputs separate from current inputs
  and retained vertex history.
- **[Ray emission](../README.md#ray-emission)** (`Scene::set_ray_emission`)
  shares a completed linear HDR texture with world reflections and dynamic
  GI, including offscreen hits. For a scene-owned procedural bake, use
  `Scene::add_ray_emission_shader` and `Scene::set_procedural_ray_emission`.
  For an external texture, report in-place updates before rendering
  with `Scene::shader_resource_written`. Use `emits_into_gi = false` to keep
  a proxy-lit fixture visible in reflections. Clear with `None`.
- **HDR effects** (`Scene::add_hdr_effect`, `FrameInput::hdr_effect`): the
  game's WGSL function at every pixel of a view's resolved HDR frame, with
  its linear colour before exposure, its view depth and distance along the
  view ray, the camera and the exposure: an underwater colour shift, a tint
  by distance. After TAA or FSR, before depth of field, motion blur, bloom
  and the tone map; per view and per frame, with the game's parameters.
  Effects on the displayed picture (grain, vignette) take the game's own
  pass over the view's output texture instead.
  [HDR effects](../README.md#hdr-effects).
- **Outlines** (`Scene::add_selection`, `FrameInput::outline`): a line a
  stated number of output pixels wide around chosen instances, over the
  view's finished picture before the HUD, in one colour where they are in
  sight and another where opaque surfaces hide them: a targeted block or
  entity, a unit under the cursor. Skinned, morphed and alpha-cut
  instances are outlined as drawn; per view and per frame.
  [Outlines](../README.md#outlines).
- **Decals**: boxes that project the game's images onto the lit surfaces
  inside them, changing base colour and, with their maps, normal, roughness
  and metallic before lighting, so reflections and SSR see them
  (`Scene::add_decal_image`, `add_decal`, `Decal`). Godot's clustered decals:
  clustered with the lights, sampled from one atlas SGL3D packs, which
  spot lights' cookies share; probe
  captures and world-space ray hits take them too. Unlit materials take
  none. Keep boxes shallow: everything inside one takes the decal.
  `Decal::new(image)` has Godot's decal defaults. The lit pipelines apply
  decals only while the scene holds one. After adding the first decal, draws
  compile any missing variants on first use. The atlas is limited to 2 GiB in the browser (one 8192-square
  image is too large) and 8 GiB natively.
- **Material edits** at runtime: `Scene::set_material` (`SurfaceMaterial`,
  whose default is glTF's default material).
- **Instance material overrides**: `Scene::set_instance_material_override`
  (`MaterialOverride`; `None` clears it, `instance_material_override` reads
  it) changes one instance of a model, for hit flashes, team colours and
  fades: a linear `tint` on base colour, an `alpha` on base alpha and
  `emissive` added to the emitted light. The camera, shadows, probe
  captures, reflections and global illumination all show it, and overridden
  instances still share one draw. An `alpha` under `0.999` fades the
  instance: its opaque meshes are drawn blended, cast no shadow and stop no
  ray; a masked mesh stays masked, cut out where its alpha times `alpha` is
  under its cutoff. Set it only when it changes: each change costs
  antialiasing history at that instance's pixels for a few frames.
- **Visibility groups**: `FrameInput::visibility_mask` switches material
  groups on and off per frame, including in probe captures.
- **Culling and LOD**: automatic. The GPU builds the camera's opaque and
  masked draws and each directional cascade's every frame: frustum culling
  of each instance, then of its mesh's 128-triangle sections, one indirect
  draw per material, pose kind and positions slab whatever the instance
  count, on native and in the browser alike; a cascade draws an opaque
  material's sections whose triangles pair as quads a second, indexed
  way, and a static instance's larger meshes whose triangles do not pair
  indexed from their 16 m clusters, at any instance count. A mesh holds at
  most 65,536 sections.
  `Scene::set_mesh_lods` registers up to 8 authored coarser chunks a mesh. While world-space
  reflections run or ray-traced shadows are in effect, primary draws retain
  full detail to match their ray geometry; with both off, primary LOD
  selection returns. Coplanar surfaces of
  different draws have no defined winner at equal depth: give an overlay a
  depth offset or make it a decal. Two-phase occlusion culling of the
  camera's opaque and masked geometry is opt-in
  (`Settings::occlusion_culling`, [settings](settings.md)).
- **Instanced draws**: automatic. In the CPU-built lists (blended surfaces,
  local-light shadows, probe captures), instances that draw the same mesh
  with the same material, face culling and mobility share one draw, each
  keeping its own pose, motion and identity; deforming instances draw alone.

## Lighting and shadows

- **Directional lights**: up to two (`FrameInput::directional_lights`,
  `DirectionalLight`). The first that is on and has a `shadow`
  (`DirectionalShadow`: distance and cascade count;
  `DirectionalShadow::DEFAULT` for a `const`) casts cascaded shadows that
  SGL3D splits and fits from the camera: up to four 2048-texel cascades
  (1024 at the Low `Settings::shadow_quality`, which also halves the
  local-light atlas and takes one hard filter tap), stable
  while the camera moves, blended across their
  overlaps, filtered as Bevy does with Filament sin(θ)-scaled receiver normal bias
  and cast by everything between the light and the view. Directional cascades
  (and directional ray-traced shadows and DDGI visibility rays) draw both sides
  of single- and double-sided casters alike (opt out with
  `Material::casts_directional_shadow`), while local lights keep single-sided
  front-face casting. `fog_energy` scales its light in the
  volumetric fog and `shadow_opacity` how dark its shadow is. A hemisphere
  fill
  (`FrameInput::hemisphere_light`, `HemisphereLight`), plus an optional
  viewer-distance-attenuated ambient floor for sky-occluded interiors
  (`FrameInput::ambient_floor`, `AmbientFloor`, off by default): weighted by
  `saturate(1 - sky_visibility)` and attenuating smoothly from `near_distance`
  down to `far_scale` at `far_distance`, applied solely in camera views
  (excluded from DDGI probe hits and specular probe captures) before material
  occlusion and XeGTAO across inline and deferred GI.
- **Authored glTF lights** (`KHR_lights_punctual`): `Asset::lights` holds
  each light a file defines and each node that places it. `PunctualLight::place`
  makes a `Light` for `Scene::add_light`, or a `DirectionalLight` the game
  may put in one of its two frame slots. Loading installs nothing, and SGL3D
  never picks among authored suns. A light without a range reaches 4096 m.
- **Point, spot and rectangle lights**: scene content (`Scene::add_light`,
  `Light`, `LightShape`), culled on the GPU into 32-pixel screen tiles
  over the opaque depth each frame so each pixel pays only for the lights
  that reach it, up to 8,192 lights and decals in view (a probe capture's cluster is the whole scene, a ray hit's the
  view, a dynamic GI probe ray's the volume). Lights affect static and
  moving receivers. Each light's `specular` scales its
  highlights (0 for a fixture already reflected as an emitter, which also
  lights the base whole beneath a coat or sheen), and
  `fog_energy` its light in the volumetric fog (at most 0.001 leaves it out
  of the fog, which then skips its attenuation and shadow lookup), and
  `shadow_opacity` how dark its shadow is on surfaces and in the fog
  (Godot's; 1 by default). `Light::default()` and
  `DirectionalLight::default()` are Godot's light defaults, with Wicked
  Engine's 2.5 cm light radius and the sun's angular diameter, so a game
  sets only what differs (`..Default::default()`). A point or spot light's
  `radius` and the directional light's `angular_diameter` size their
  highlights (Karis's representative point, within about 20% of the light's
  energy at any angle, and about a third on an anisotropic material, whose
  lobe the light also widens): a large bulb or the sun on water shows a
  broad highlight. They also soften the camera's shadows from the maps
  (`Settings::soft_shadows`): sharp where a caster meets its receiver, wider
  with the distance between them.
  `LightShape::Rect` is a one-sided panel or strip whose face is integrated
  by linearly transformed cosines: soft light and stretched highlights
  nearby, a spot of the same intensity far away. It costs more per pixel
  than a spot (one integral for diffuse, one more per specular lobe); the
  lit pipelines shade rectangles only while the scene holds one.
  A spot's `cookie` (`LightCookie`) projects an image (a window's panes, a
  gobo) from the decal atlas over the square twice its outer angle across,
  its top toward `up`, multiplying the light by the image's colour times
  its alpha (sampled as sRGB) on surfaces, reflections' and GI's ray hits
  and in the fog, whatever its shadow. The lit pipelines sample cookies
  only while the scene holds one.
- **Local-light shadows**: lights with `casts_shadow` share one shadow atlas,
  sized and chosen by screen coverage. Under pressure SGL reclaims absent
  lights' slots and compacts the atlas. Any remaining overflow lights retain
  only their unshadowed fraction (one minus shadow opacity) on map receivers.
  On frames that need maps, `View::local_shadow_stats` counts these as
  unshadowed even if their opaque receivers have traced shadows. When
  rays cover all readers, it counts the traced lights as shadowed and
  skips atlas placement. Each view creates its atlas on first placement.
  A closed or unrepresentably narrow spot cone remains valid scene content
  and releases its shadow slots until its projection is finite. Static casters are
  cached per face, so a frame redraws a light's shadow only where something
  moved or changed in its range, including where a casting shader's
  parameters or bound GPU fields change or, for a shader that reads the time, every frame the
  time advances.
- **Image-based lighting**: environment panoramas with prefiltered atlases
  (`environment::EnvironmentMap`, `Scene::add_environment`);
  `FrameInput::environment` picks the frame's (`FrameEnvironment::Map`), `diffuse_environment` and
  `reflection_environment` (`EnvironmentLight`, unturned at intensity 1 by
  default) turn and scale its diffuse and specular light,
  and `backdrop` (`Backdrop`) shows its panorama or a colour behind
  everything; turning its yaw moves the sky's motion vectors with it. Probe captures whose padded readback exceeds `max_buffer_size`
  return `ProbeError::InvalidDimensions` before rendering.
- **Procedural sky**: `FrameInput::environment = FrameEnvironment::Sky(Sky)`
  in place of a map: a physically based sky (Hillaire 2020) lit by the
  frame's directional lights, which are then their light above the air and
  reach every surface, shadow, the fog and the GI volume reddened by the air
  and off below the horizon; the backdrop shows the sky and the lights'
  discs. It lights the frame as an environment map does (diffuse and
  specular, the GI volume's misses, the fog's ambient share, probe captures),
  following a changing sky within 16 frames for reflections and 31 for
  diffuse light. Distant surfaces take the air's haze (aerial
  perspective, `Sky::aerial_perspective`, 1 by default, 0 none): negligible
  at tens of metres, building over kilometres to 32 km, on opaque and
  blended surfaces, glow and mist through the fog volume, whether or not
  `FrameInput::atmosphere` is on; not in probe captures or ray hits.
  `Sky` scales the air's densities, sets the ground's height and albedo and
  the discs.
- **Sky layers**. Register a [WGSL layer](../README.md#sky-layers) once.
  Set `Sky::layer` with `scene.sky_layer(id, bytes)?` to add clouds,
  a moon or stars to the atmosphere. Camera and planar views evaluate it
  at render resolution. Reflections, probes and GI use the same function
  at environment resolution and follow the refresh schedule above.
  A moving layer can keep `sky_environment_pending()` true continuously.
  Use a cut for an abrupt sky change. Leave the layer unset to skip its
  programs, bindings and uploads.
- **Runtime light grid** (both tiers, independent of ray data). Games that
  propagate light during play install one `LightGrid` with `Scene::set_light_grid`.
  Prepare changed boxes with `PreparedLightRegion::new(corner, cells, values)`
  on any thread. Supply `LightCell` values in x-fastest order, then y, then z,
  with linear RGB irradiance / PI and sky visibility from zero to one. Call
  `Scene::write_light_cells` before rendering. Each cell costs eight bytes.
  Use whole-cell origin changes to retain overlap. Newly exposed cells and
  `LightCell::default()` give open sky and no local light. The grid limits sun
  and sky and sets a floor for indirect light on static and moving objects.
  Keep direct fixture highlights separate from propagated diffuse light.
  Pass `None` to remove the grid.
- **Dynamic diffuse GI** (both tiers with scene ray data): up to four
  volumes of probes the game places, finest first
  (`Scene::set_dynamic_gi_volumes`, `DynamicGiVolume`): a surface takes the
  finest that reaches it and fades to the next over its outermost cells.
  For automatic placement, pass the camera or room centre, the box's half
  extents in metres and the desired spacing to
  `DynamicGiVolume::covering(center, half_extent, spacing)`. It reserves space
  for snapping and fading on all six faces. Keep size and spacing fixed as
  the camera moves. `None` means invalid dimensions or an unrepresentable
  grid. Installation can still return `DeviceLimit`. Query
  `Scene::dynamic_gi_coverage(point)` for the finest enclosing grid index
  after snapping, or `None` outside. Geometry can still block its light.
  The probes are kept up by rays
  through the scene (Wicked Engine's DDGI), near probes every frame and far
  ones in turn, within a per-frame budget of rays: coloured bounce light
  from the frame's and the scene's lights, emitters and the sky, shadowed
  by rays where the lights cast shadows. Both static and moving surfaces
  receive this light in place of the environment's diffuse light and the
  hemisphere fill. The frame's ambient light returns over one probe spacing
  beyond the volume. The runtime grid still gates sky light with GI off.
  Probes strictly behind
  a surface's geometric tangent plane are suppressed when open front-side
  probes exist in its cell, cells whose surviving probes are all wall-occluded
  leave visible-light capacity for coarser cascades while keeping accumulated
  active coverage (blocking open-sky fallback even when coarser cascades are
  unlit, dormant, or inactive), and the probes record directional sky visibility
  evaluated along each surface's reflection lobe to darken the sky's share of
  unresolved environment specular in shade and enclosed spaces without
  bleeding below-deck probes onto thin elevated roads. Near wall edges,
  mixed depths reduce the influence of exterior probes on sky reflections
  without dimming the room's diffuse bounce. On startup or
  teleport, a grid that fits the initial ray budget lights all its cells
  together. Larger grids start nearest the camera first. A volume given
  again at another origin scrolls by whole spacings to the nearest points of
  its lattice, keeping the probes that stay, and its fade to the next volume
  follows the origin given, so it follows a camera without a step. Give the
  unsnapped origin: exact half-spacing ties always select the higher lattice
  coordinate. Cell selection uses local coordinates even far from the render
  origin. Probes on a surface plane step outgoing rays into the open room
  and relocate to their keep distance on their first turn; probes inside geometry or behind walls light
  nothing, cost little, and re-seed light and depth afresh if relocation or a
  moving door uncovers them; those with no
  surface near them light moving instances alone. A sparse turn keeps
  unobserved texels' light and depth history; fresh depth texels start open, and
  single-sided back faces block sky visibility without darkening active probes'
  radiance.
  A converged volume pauses until something it sees changes. A moved
  blocker or edited lamp gives nearby probes priority. Changes to distant
  light paths can still take several turns to reach a surface. Global
  changes such as a new sky affect the whole field. Each cell retains
  its angular sequence across different ray grants and uses one irradiance
  estimate. Screen-space AO modulates diffuse light after sampling and
  its bent normal guides specular occlusion. Reflection probe refreshes
  leave diffuse GI alone.
  New or reawakened probes take over from settled neighbours over four
  confirmed turns. Simple, opaque meshes with constant emission can
  receive direct area samples within the ray budget. Up to 32 triangles
  share this path across the stack. Ordinary rays still see every
  eligible source, including textured emitters.
  An analytic light can represent a luminous fixture. Set `emits_into_gi`
  to false on the material or on the matching instance's `MaterialOverride`
  to keep the fixture from contributing twice. The mesh stays visible in
  reflections and still blocks light.
  `Settings::dynamic_gi` sets its rays and budget.
- **Baked specular probes**: parallax-corrected reflection cubes with blended
  influence boxes (`Scene::set_baked_specular_probes`), captured offline or
  while a level loads with `Renderer::capture_specular_probe_async`, which
  borrows a `View`'s shadow maps (natively also blocking,
  `capture_specular_probe`).
- **Live specular probes**: probes of the same kind that the renderer
  captures and filters on the GPU during play, for what moves: a vehicle's
  surroundings, a room whose contents change (`Scene::add_live_specular_probe`,
  moved with `set_live_specular_probe`). Nothing refreshes one unless the
  game calls `Renderer::refresh_specular_probe`, between frames, as often as
  it chooses; `ProbeRefreshPace` spreads a refresh over one, two or seven
  calls, and the probe shows its last whole cube until the next is
  complete. A refresh shows moving instances and leaves out the probe's
  `hidden_groups` (the reflecting object's), which still cast shadows in
  it. Refreshes share a separate local shadow atlas, allocated on first
  use, so lamps behind the camera still illuminate the room. Up to 16
  probes, sharing the baked probes' face size, which must then be
  uncompressed.

## Reflections

Environment and probe specular always apply. On top of them:

- **Screen-space reflections** with two methods, Crystal and Velvet, which
  combine passes from DiligentFX, AMD FidelityFX, Godot, Wicked Engine and
  Bevy, over opaque surfaces and blended receivers. Crystal runs in SGL's
  `sgl-post-fx` effects library. Half-resolution Crystal traces an eligible
  surface in each quad, so rough or background neighbors do not suppress
  a mirror strip. At half resolution a Crystal mirror pixel
  in a complete 2×2 block reads its own ray; an unpaired final row or column
  clamps to the ray grid. Roughness widens the reconstruction. Crystal keeps
  valid surface history when the reflection's virtual point leaves the previous
  viewport, subject to its depth checks. A moving receiver or reflected
  object reduces the history weight where the earlier pixel no longer covers
  the reflection. Velvet fades the contribution of its single mirror ray
  between perceptual roughness 0.3 and 0.4. Rougher surfaces keep filtered
  probe and sky reflections.
- **World-space reflections** require screen-space reflections enabled.
  With `All` and hardware rays active, a view without blended reflection
  receivers traces opaque reflections directly, including geometry beyond
  1 km. Planar pictures still take priority. The selected method still sets
  the roughness cutoff and fade. Instances with `capture_visible = false`
  stay out of direct reflections even on screen.
  With `Moving`, software rays or a blended receiver in view, screen-space
  hits come first and may include camera-only objects. World rays fill
  opaque misses up to 1 km, reaching moving instances (`Moving`) or both
  static and moving instances (`All`). Both paths trace one world ray per
  2×2 block that needs one. A glossy pixel beside rough grout keeps its
  reflection as the camera moves. Sloped surfaces keep accumulating as
  the ray moves within a block. Switching across a crease or roughness
  boundary discards incompatible history locally. With `All`, escaped rays resolve
  against the sharp reflection environment. A ray lifts off
  its own opaque triangle (using the selected ray-source positions) and bounces off it before tracing if
  directed inward. Glossy hits select
  material mips from the reflecting surface's roughness and the footprint
  at the hit. Mirrors (roughness up to 0.05) and cut-out tests use level zero.
- **Hardware ray tracing** (opt-in): on a device with ray queries and with
  `Settings::hardware_ray_tracing` on, world-space reflections' rays, the
  dynamic GI volume's and ray-traced shadows' trace the scene's
  acceleration structures, built
  on the frames that trace rays, masked models among them on Metal; masked
  models on Vulkan and DX12 and what the device cannot hold stay on the
  software BVHs. Skinned and morphed instances are seen by
  those rays only on this path, and not at all where the device cannot
  hold them. `Renderer::ray_tracing_in_effect` and
  `ray_tracing_error` report it.
  [Hardware ray tracing](../README.md#hardware-ray-tracing).
- **Ray-traced shadows** (opt-in, `Settings::ray_traced_shadows`, which
  needs hardware ray tracing): the camera's opaque surfaces take the
  shadows of the directional light and of up to fifteen casting local
  lights from rays even when their maps do not fit. Lights keep their slots
  while eligible. Larger screen coverage takes priority for free slots.
  Shadows soften with the light's size (a point or spot light's `radius`,
  the directional light's `angular_diameter`). AMD's FidelityFX shadow
  denoiser filters each light, with fewer passes at
  `Settings::ray_traced_shadow_quality` Low. Traced directional shadows
  reach beyond the cascades' distance and respect `casts_directional_shadow`.
  Fog, blended surfaces, diffuse transmission and reflections keep the
  maps. Without hardware ray tracing the maps shadow everything. The
  camera skips maps it doesn't need. Live probes draw their own maps
  during refresh. Meshes with levels of detail draw at full detail while
  ray-traced shadows are in effect.
  `Renderer::ray_traced_shadows_in_effect` reports it.
  [Hardware ray tracing](../README.md#hardware-ray-tracing).
- **Contact shadows** (opt-in, `Settings::contact_shadows`: `Short`,
  `Medium` or `Long`): a screen-space march through the camera's depth
  toward the directional light with cascades, Bend Studio's screen-space
  shadows as Godot runs them, finds the small casters the cascades miss
  (chair legs, kerbs, a scooter's stand) and darkens what they stand on;
  the cascades' shadow and theirs combine at the light's shadow opacity.
  Opaque surfaces of a `perspective` camera only; blended surfaces, the
  fog and reflections keep the maps, local lights take none, and
  ray-traced shadows replace them where they run. A caster's outline
  against a surface well behind it casts none (Bend's `IgnoreEdgePixels`),
  so a floor seen near edge-on and the frame's border do not shadow
  themselves, and a caster only a few pixels wide casts a thinner shadow
  away from where it stands.
  [Settings](settings.md).

## Image quality and post-processing

Pipeline setup follows the enabled effects and scene content: a frame creates
the shaders and pipelines it first needs, on the thread that renders it.
`Renderer::compile` readies them before the frame, behind a loading screen,
every one as a job for the game's worker threads
([Compiling ahead](README.md#compiling-ahead)).

- **Ambient occlusion**: XeGTAO after opaque shading, which occludes ambient
  light (its diffuse share, less on a bright surface, whose neighbours
  bounce light into its creases; and the specular multiple scattering a rough
  metal reflects most of) and directionally occludes environment and probe
  reflections against XeGTAO's bent-normal cone (fading out from roughness
  0.3 to 0.1 so smooth metals do not blotch), while the volumes' sky
  visibility occludes unresolved sky reflections beyond its reach;
  turning it on draws no geometry again. Spatial and AO-owned temporal filtering run
  before lighting composition in every antialiasing mode; depth motion keeps
  moving receivers eligible for history, and a still surface follows an
  occluder that comes or goes within a few frames. XeGTAO uses the frontmost
  visible surfaces, so hidden or off-screen geometry can disappear from its
  search. Thin silhouettes get priority over sky. Changes to the effective
  search radius after clamping restart AO history.
- **Antialiasing**: native TAA in `sgl-post-fx`, SMAA at
  SMAA 2.8's Low, Medium, High or Ultra preset, or AMD FSR3.1 temporal upscaling (no frame generation).
  TAA continuously accumulates jittered HDR samples at render size.
  The 16 jitter positions repeat, and the estimate updates every frame.
  Motion increases the current sample’s weight. History is clipped to
  the current 3×3 neighbourhood, so a wire that falls between all nine
  samples disappears for that frame and can remain faint on later hits.
  For thin detail at full resolution,
  `Antialiasing::Fsr3` with `FsrQuality::NativeAa` provides another option.
  A shadow can lag when its old colour still falls within the current
  range. Backdrop edits refresh pure sky.
  Visibility changes cap reuse across the view without cutting history.
  Both temporal methods read two `R8Unorm` masks. Alpha layers without
  their own motion, transmission and animated shading limit reuse.
  TAA clears a departed mark on the first frame. Rejection of marked
  history moving with a receiver rises from zero at 0.01 px/frame to
  full rejection at 0.10 px/frame.
  TAA and FSR3 both measure motion between unjittered positions. A stationary
  surface writes zero motion even when its depth varies across the screen.
  For both TAA and FSR3, hiding or removing an instance marks its vacated
  mesh bounds for a frame, including gaps within each projected rectangle.
  Changing a material’s base RGB, emission or unlit mode marks those
  bounds for meshes using that material. Publishing a live specular probe
  marks its projected influence bounds for one frame. A probe published
  every frame therefore limits history reuse throughout that region.
  FSR3 limits colour history independently per channel and retains more
  detail on thin edges when the new sample has little weight. SGL uses
  this output directly on native and WebGPU.
- **Sharpening**: AMD's RCAS over the displayed image after tone mapping,
  once, under every antialiasing mode and spatial upscaling; the game turns
  it on or off and sets its strength.
- **Anisotropic texture filtering** of materials, Off to 16×, on maps whose
  sampler filters linearly at every step.
- **Scene resolution** scaling below the output size; the game's UI stays at
  full size.
- **Exposure** (`FrameInput::exposure`): fixed stops, or automatic exposure
  from a log-luminance histogram with a metering mask, a compensation curve,
  separate brightening and darkening speeds and limits. Near-black pixels
  position the outlier filter but do not lower the average. FSR, bloom and
  the tone map take the same exposure.
- **Local exposure** (`FrameInput::local_exposure`): large bright and dark
  regions drawn toward middle grey before the tone map, local detail kept,
  so sunlit and shaded areas stay readable; separate highlight and shadow
  contrasts, off by default.
- **Bloom** (`FrameInput::bloom`): energy-conserving, through a mip chain;
  bright light scatters, with no threshold, and a lone pixel far brighter
  than those around it (a firefly) scatters little, judged as the frame's
  exposure shows it.
- **Depth of field** (`Settings::depth_of_field`,
  `FrameInput::depth_of_field`): the frame focused through a thin lens, for
  dialogue and photo views: the game gives the focus distance, f-number and
  sensor height, and the camera's field of view gives the focal length.
  After TAA or FSR and before motion blur, bloom and SMAA. Wicked Engine's tiled
  gather (Jimenez 2014) at half the scene size: a blurred foreground spreads
  over what lies behind it, and a sharp subject keeps its edge against a
  blurred background. Under one pixel of blur is in focus and left as the
  frame is. Blur radius at most 32 pixels of the scene size;
  blended surfaces take the focus of what lies behind them, receivers of
  screen-space reflections their own. Off by default.
- **Motion blur** (`Settings::motion_blur`, `FrameInput::motion_blur`): the
  camera's and moving instances' motion, over a shutter angle, after
  antialiasing. Wicked Engine's tile-max reconstruction filter: moving edges
  blur over what is behind them, and slower surfaces in front, such as what
  the camera follows, stay sharp.
- **Colour grading** (`FrameInput::color_grading`): white balance, hue, and
  saturation, contrast, gamma, gain and lift for shadows, midtones and
  highlights; adjacent sections crossfade at each end of the midtone range,
  so highlights do not affect the shadows-to-midtones transition. Then
  `Settings::tone_mapping`: Khronos PBR Neutral by default, ACES Filmic or
  AgX (with `AgxLook`: none, punchy or golden), and post-saturation. The output is always dithered
  against 8-bit banding.
- **Volumetric fog** (`FrameInput::fog`, `Fog`): Godot's froxel fog, while
  `FrameInput::atmosphere` is on (off by default, as Godot's fog). The
  frame's medium (density with height falloff, albedo, anisotropy, the
  share of ambient light it scatters, none by default as Godot's) and
  denser boxes of it (`Scene::update_fog_volumes`, `FogVolume`, by default
  Godot's; the first 1,024 that reach the frame), lit by the
  directional lights through their cascades, the clustered point, spot and
  rectangle lights through their shadows, each scaled by its `fog_energy`
  and a spot's by its cookie, and that share of the ambient light, so light
  shafts form where openings let a shadowed light through, or carry a
  cookie's pattern. Opaque surfaces, the sky, blended surfaces,
  glow and mist all fog from one volume (glow dimmed by it, adding none of
  its scattered light), the sky by `Fog::sky_affect`
  (all of it by default, as Godot's). Under a procedural sky the volume also
  carries its aerial perspective, the fog over the air; the sky takes the
  fog alone. `Fog::start` sets where the frame's medium begins (nearer
  is clear; fog volumes are unaffected), `Fog::length` its reach,
  `Settings::fog_quality` its resolution and `Settings::fog_filter` its
  blur; SGL3D spaces its slices and weights its history.
- **Textured fog** uses the same lighting and integral. Register a
  `ShaderResource::Texture3d` with `Scene::add_shader_resource`, then pass
  up to five `FogField::new(id)` values to `Scene::update_fog_fields` on
  either tier. Use `Rgba8Unorm`, `Rgba8Snorm` or `Rgba16Float` with
  `TEXTURE_BINDING`. Linear clamped sampling maps mip zero across the
  rotated `volume` box from local minimum to maximum. Alpha times
  `volume.density` gives extinction per metre. RGB times `emission` gives
  radiance per metre even at zero density. Negative samples clamp to zero.
  Zero `volume.edge_fade` gives hard bounds. Positive fade attenuates both.
  Finish GPU writes before rendering and call `shader_resource_written`
  on in-place updates. Field changes appear without froxel history lag.
  At silhouettes the nearest opaque depth clips all contributing fog
  samples, which can shorten a plume beside a foreground edge.
  Set `Settings::fog_fields = false` to suspend a view and keep ordinary
  fog. Pass `&[]` to retire all fields before unregistering their textures.
  Run `cargo run -p sgl-3d-examples --example offscreen -- --plume --frames 24`.
- **Sprites**: batches of textured world-space quads, one instanced draw
  each (`Scene::add_sprite_batch`, `set_sprites`, `sprite::Sprite`):
  facing the view's image plane or upright along an axis
  (`SpriteFacing`), blended and sorted, additive, or masked with depth and motion
  (`SpriteBlend`), sized in metres or kept on screen (`SpriteSizing`), an
  atlas cell each (`SpriteRegion::cell`, a flipbook the game advances),
  unlit, tinted and fogged.
- **Mist**: positioned billboards, each with its own noise pattern
  (`Scene::update_mist`, their look and drift `FrameInput::mist`, which
  `Mist::default()` hides), while
  `FrameInput::atmosphere` is on.
- **Additive effects**: game-generated glow triangles with soft depth fades
  (`Scene::update_effects`, `effects::Glow`): uniform, tapered by a
  `GlowProfile`, or one-pixel lines (`GlowKind`).
- **Heat shimmer**: screen distortion over game-supplied triangles
  (`Scene::update_heat_distortion`).

Fog volume, mist and glow updates return `Result<(), SceneError>`; handle or
propagate the result (`?`). A submission above the device's buffer limits
(`DeviceLimit`) keeps the previous content. Fog also obeys the storage binding
size, and record counts must fit `u32`.

### GPU particles

Add one pool per look and simulation box. The game owns time and events.
Queue each pool’s bursts once before rendering all cameras. See the
[sprites example](../../../examples/sgl-3d/examples/sprites.rs).

```rust
use sgl_3d::{ParticleBlend, ParticleBurst, ParticlePool, glam::Vec3};

let bounds = [Vec3::splat(-8.), Vec3::splat(8.)];
let sparks = scene.add_particle_pool(ParticlePool::new(4096, bounds))?;
let mist = scene.add_particle_pool(ParticlePool {
    blend: ParticleBlend::Blended,
    image: Some(mist_image), // SpriteImageId from Scene::add_sprite_image
    gravity: Vec3::ZERO,
    size: 0.6,
    size_scale: [0.5, 2.],
    size_jitter: 0.25,
    brightness_jitter: 0.1,
    ..ParticlePool::new(512, bounds)
})?;
let spray = ParticleBurst {
    position: Vec3::ZERO, count: 128, velocity: Vec3::Y * 3., spread: 2.,
};
scene.step_particle_pool(sparks, dt, &[spray, ParticleBurst {
    position: Vec3::X, ..spray
}])?;
scene.step_particle_pool(mist, dt, &[spray])?;
```

- `ParticlePool::new` draws additive white soft radial orbs with a bright
  centre and zero opacity at and beyond the radius. No image is allocated.
  An image replaces the profile with the whole sprite, top left at UV zero,
  multiplied by `color`. Pools draw in scene slot order. For back-to-front
  sorting within a batch use sprites instead.
- `fade_in` and `fade_out` are fractions of lifetime (defaults 0.1 and 0.2).
  Smooth ramps multiply where they overlap. Set either to zero to disable
  it, e.g. `fade_in: 0.` to show a burst at zero elapsed time. Size scales
  linearly between multipliers (default both 1). Jitter values in 0..=1
  give independent ±fractions of size and RGB intensity, fixed at birth.
- Bursts start together. The first particles in slice order fill the slots
  free before the step. Excess is discarded. A seed repeats velocities and
  jitter for the same requests, including discarded counts.
- Each step applies ballistic drift and gravity, then damps velocity by
  `exp(-drag × seconds)`. An optional `ShaderResource::Texture3d` as
  `velocity_field` advects the centre by RGB in m/s at the starting cell,
  mapping the box across mip zero. Finish producer writes before render.
- Pass `&[]` to advance survivors until expiry or exit from the box. Skip a
  pool to pause it. Hidden views never stop time. `move_origin` moves every box.
  Only `finish_frame` consumes steps. Retry after a dropped render or
  `compile` without reissuing them. A second pending step for the same pool
  returns `SceneError::ParticleStepPending`.
- `scene.remove_particle_pool(id)?` releases storage and references to the
  image and field. Active GPU buffers use 132 bytes per slot plus 184 per
  pool. Zero or unsupported capacity returns `SceneError::ParticleCapacity`.
  Both blends use soft intersections, fog and temporal coverage masks.
  Particles cast no shadows and write no motion.

## Tools

- **GPU timing** per pass: `timing::GpuTiming`.
  [Pass timing](../README.md#gpu-pass-timing).
- **Geometry counts**: `View::geometry_stats`, the camera's draws and
  triangles in the most recent completed frame, read back without blocking
  (`None` until one completes), and, with diagnostics,
  `View::geometry_stats_by_model` for several model lookups from one
  completed frame or `View::geometry_stats_for_model` for a single model.
- **CPU rays** against scene triangles: `geometry::triangles` and
  `obstructed_distance`.
- [**Offline stills and video**](README.md#offline-stills-and-video) —
  `CaptureSession` integrates subpixel, shutter and lens samples in linear
  HDR. `warmup` settles probes and simulations at a preview size. Step game
  simulation on `sample.is_first()` or evaluate at `sample.seconds`. SGL commits
  persistent state once on `sample.is_last()`. Use the resolved texture, read
  floating-point RGB or export the finished display frame with optional WAV
  audio via `sgl-capture` on native.
- **Output readback**: `read_output_texture_async` (and natively
  `read_output_texture` and `capture_output_texture`) for `View::new` offscreen
  textures, plus transfer-aware `View::read_output_async` (`View::read_output`,
  `View::capture_output`) for `View::new_surface` surface textures, available in
  normal shipping builds without `diagnostics`, reading `Rgba8*`, `Bgra8*` and
  `Rgba16Float` output textures back as opaque display-referred sRGB RGBA8 for
  screenshots and [`sgl-capture`](../../sgl-capture/README.md) offline video
  (`examples/video_capture.rs`).
- **Diagnostics** feature: `Settings::diagnostics` turns layers off (culling
  among them), runs the frame probe and captures the tone-mapped target;
  `View::diagnostic_target` (among its targets `Antialiased`, the linear
  HDR scene as antialiasing leaves it, and `TemporalComposition`, the local
  R8 history rejection mask when present), `take_frame_probe_reports`,
  `diagnostic_draws` and `diagnostic_view_times` expose view data.
  `diagnostics::read_async` reads a target back (natively
  also blocking, `diagnostics::read`), and `diagnostics::read_map_async` a
  material map's raster and ray texels. Configuration only:
  no environment variables or files. Shipping builds leave it off.

### Diagnostics

Enable `settings.diagnostics.ray_tracing` and drain both queues after
`finish_frame`. Each returns completed reports without waiting. Each holds
eight frames and reports the number skipped when full. Match by `frame`.

- `renderer.take_dynamic_gi_reports(device)` returns probe allocation and
  convergence per cascade. `primary` includes fixed rays and coplanar
  continuations. `visibility` counts the lighting rays. For GI alone use
  `settings.diagnostics.dynamic_gi`.
- `renderer.take_ray_reports(device)` sums observed views by pass.
  `world_reflections` includes static visibility checks for moving hits.
  `traced_shadows` includes all light slots. An absent pass returns `None`.

`RayWork` separates logical rays, hardware queries, rejected committed hits,
actual retries, masked candidates examined and confirmed, and hardware
budget exhaustion from portable queries, node visits and exhausted walks.
A hybrid ray can count in both paths. Maxima are per logical ray. WebGPU
reports portable work only. Disable both switches for production timings.

## Not provided

An animation player, mixer or state machine: `animation::Pose` samples and
blends clips at the times and weights the game gives it, and holds no clock.
Per-vertex cloth: loose clothing moves through bones with `spring_bones`
(D-100). The cloth between a sheet's links does not collide.
DLSS and MetalFX upscaling are [not planned](../../../specs/sgl3d.md#planned).
The directional cascades cull by frustum alone.

Compressed material images are BC7, ETC2 RGBA8 or ASTC 4×4 chains the game
prepares and SGL3D uploads whole; Basis Universal KTX2 is not transcoded at
run time, by decision (D-76, #857): convert it offline with `ktx transcode`
([export recipe](../README.md#compressed-material-images)). Transmissive surfaces
refract on `Extended` and blend through unrefracted on `Basic`. Specular probes
are captured between frames, offline or while a level loads:
`Renderer::capture_specular_probe_async` returns the GGX-prefiltered cube
(`SpecularProbeRadiance`), which the game stores or installs in a
`BakedSpecularProbe` with `Scene::set_baked_specular_probes`, and a probe that must follow
what moves is a live probe, which the
game refreshes when it chooses.

Also not provided: order-independent transparency.
