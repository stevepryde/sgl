# SGL3D shared contracts

Part of [SGL3D architecture](../sgl3d-architecture.md#shared-contracts). Every layout, encoding, formula, and binding below has one owner (`AR-2`).

Each has one definition, which every producer and consumer uses.
## Conventions

Units, axes, depth and colour are S3D-3.

## View and frame data

`ViewData` , one per view (its `ViewUniform` , WGSL's `View` : matrices, previous matrices,
jitter, eye, viewport), and `Frame` , one per frame (time, the material animation's phase,
the directional lights with the shadowed light's cascades, the hemisphere fill, the
viewer-distance-attenuated ambient floor for sky-occluded interiors (`FRAME_AMBIENT_FLOOR = 2048`,
`ambient_floor_sky`, `ambient_floor_ground`, `ambient_floor_near`, `ambient_floor_far`,
`ambient_floor_far_scale`), the
environment's diffuse lighting, reflection sky and backdrop, the fog volume's layout
(`FogLayout`) and whether the frame has a fog volume, mist, the visibility mask,
the runtime light grid's placement and the dynamic GI volume's placement,
its scroll and whether it lights the frame), declared with their flag bits in
`shading::uniforms` . Named fields; flags are integers with named bits. The renderer packs
`Frame` from `FrameInput` 's typed values; no GPU layout is public. The phase is where
`FrameInput::elapsed_seconds` , a double, falls within the hour over which material
animation repeats exactly, reduced on the CPU, so the GPU's `f32` keeps its precision
however long a session runs; Godot rolls its shader time over and Bevy wraps its time at the
same hour, each with a jump, which the period's whole repeats avoid ([Material
records](shared-contracts.md)). `Frame` also holds the last submitted frame's time and phase
(`previous_elapsed_seconds`, `previous_animation_phase` , from the camera history), at which
materials' vertex functions evaluate the motion they write ([Programmable
surfaces](../sgl3d-architecture.md#designs-that-span-stages)): this frame's after a reset and in a frame without
history, a probe capture's. It holds the last submitted frame's backdrop yaw
(`previous_backdrop_yaw`, from the camera history), from which the sky's motion turns the
panorama: this frame's after a reset, where either frame's backdrop is a colour, and in a
probe capture. With `FRAME_BACKDROP_SKY` , `Frame` holds the procedural sky's backdrop
values (the camera's distance from the planet's centre and each directional light's disc,
its radiance and angular radius), and its directional lights are as they reach the camera
through the sky's air (`view::directional_light`). `Frame` also holds `primary_sun`
(`PrimarySun`, `shading::uniforms::PrimarySunUniform` and `shading/primary_sun.wgsl`),
resolved once by `view::frame_uniform` from the already-packed `directional_lights` array:
the first active directional light in slot order (`illuminance > 0`), carrying unit
world-space `sun_dir` toward the light and linear RGB `sun_color` (`color * illuminance`,
already attenuated by atmospheric transmittance and visible disc fraction under a procedural
sky), or zeros for both when no active directional light reaches the view (`D-246`).

## Bind groups

For pipelines that draw scene geometry through the shading library. Group 0 has three
layouts: lit (view and frame data, lights, decals and the atlas their images and spot
lights' cookies are packed in, clusters, shadows, environment, specular probes,
the runtime light grid, dynamic GI probe texture, lookup tables and fog volume),
unlit (view and frame data, the frame's environment with its backdrop and the fog volume,
for the sky, additive effects and mist) and shadow (view and frame data). The fog volume and
its sampler are visible to fragment stages only. A view that renders into one of those binds
a neutral stand-in for it; ray hits bind the lit layout with their light and decal lists,
the local-light atlas's static layers and, as probe captures do, the installed probes; the
dynamic GI probe rays' hits bind it with the volume's lists. Group 1: the object records,
the shared geometry and materials, the ray instance buffer for fragment and compute queries, and
the instances' shader data, which only a game's shader's vertex stage sees
(`shader_inputs_bound.wgsl`). A vertex stage binds at most four storage buffers
(with a GPU-built cascade's positions slab). Group 2: material. Group
3: the stage's own, or a group the scene lends (a GPU-built cascade's casters: their set's
positions slab's, which `scene::geometry` builds over `shading::bind::caster_positions` ).
Ports, full-screen passes, the deform stage and the cull stage lay out their own. Four
groups is the limit. Unlit group 0's backdrop binding holds the environment's panorama or,
with `FRAME_BACKDROP_SKY` , the view's sky-view table. On both tiers, lit group 0 binds five storage buffers.
Group 1 adds three for both lit fragments and the dynamic GI, world
reflection and traced shadow compute passes. The total is eight, wgpu's
default limit and S3D-1's floor. The TLAS counts separately. A dedicated ninth
buffer for the portable walk would exceed that floor. Both levels of the
portable BVH share the ray instance buffer.
`graphics_device::limits` requests the adapter's `max_storage_buffers_per_shader_stage` ,
and the change that adds another states the floor it needs in S3D-1 or folds two buffers
into one (the probe collection holds its world grid; the decals' indices share the clusters'
lists). Sampled textures follow the binding tiers ([Binding
tiers](../sgl3d-architecture.md#designs-that-span-stages)): Basic below 48 sampled textures a stage and Extended at
48 or more. Lit group 0 binds nine sampled textures for fragments on both tiers, including
the runtime light grid and dynamic GI probe texture, filtered with its
`linear_sampler`. Group 2 binds 19 material textures on Extended and four on Basic.
Blended draws add seven and two in group 3 (below), for totals of 35 and 15.
Only opted-in group 2 layouts add a fragment uniform (25) and, for
micro-detail alone or combined with wetness, one linear image (26) and
repeat sampler (27). A material edit checks the combined shader resource
budget before assignment. Detail consumes the optional fragment texture
on Basic. Each combination uses the existing geometry and caster compile
slots on demand. Removing a modifier drops its live bindings. Compiled
programs remain reusable. The common material and ray records are unchanged.
Basic material shaders stay within 16 sampled textures per stage, including
one optional fragment texture input, even if the device offers more.
Compute sees eight textures in lit group 0, since only fragments read fog.
Field injection reuses lit group 0 and the fog injection group with
reversed parity (three sampled textures, two storage buffers and one
storage texture). Only this dispatch adds a uniform and five filterable
3D samples in group 2, for 16 sampled textures and seven storage buffers
on either binding tier. No draw bindings change.
The world-space trace binds 14 to its compute stage (with the receivers'
depth, normals, material and anisotropy/environment scale, their source identities and its ray list) and 3 storage
textures (its targets), and its classification, a pass of its own, 4 storage textures (the
trace's targets and the ray list), wgpu's default `max_storage_textures_per_shader_stage` ,
and 1 storage buffer (the rays' count). The dynamic GI trace
binds nine sampled textures (lit group 0 and its ray list). The ray-traced shadow
trace binds eleven (lit group 0 and the G-buffer's depth, normals and F0).
`graphics_device::limits` requests the adapter's, and the change that adds another states
the tier that binds it, with its fallback below that tier, or folds two textures into one
(one lookup-table texture holds the rectangle lights' fit and the DFG table, the sheen's
albedo in its blue channel; one array texture, a layer to each cascade, holds the dynamic GI
volumes' irradiance maps, depth maps and probe data). A stage whose passes bind lit group 0
and group 1 passes its own per-ray or per-probe data as textures, not storage buffers, as
the dynamic GI stage does and the world-space reflection trace does (its ray list a texture,
its count copied into its parameters); the floor test holds a device to S3D-1's floor,
WebGPU's default limits, and the ceiling test one to them but exactly 48 sampled textures a
stage. The ray-traced shadow trace writes four storage textures (its visibility words,
linear depth, the denoiser's tile masks and its normals), wgpu's default
`max_storage_textures_per_shader_stage` ; the hardware path it needs is native-only. Ambient
occlusion's depth prefilter writes four too (mips 0–3 of its depth pyramid; mip 4 takes a
dispatch of its own). Source completion's `main` writes four where its view defers the
dynamic GI sample (the completed scene, incident radiance, the traced
lobe's fallback and the kept light), wgpu's default. The hardware path's TLAS is bound only by the passes that trace
through it, in each tracing stage's group 3 at the one entry `scene_rays_hardware.wgsl`
declares and `shading::bind::tlas_entry` builds (COMPUTE visible: every pass that traces is
a compute pass), lent by the renderer from the scene as the ray-hit group is; group 1 is
unchanged ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)). The opaque stage's lighting
pass, in its two-pass form while ray-traced shadows run, binds the ray-traced shadow stage's
mask and slot table at its group 3 (`bind_shadow_mask.wgsl`), one sampled texture more, 14
on Basic and 29 on Extended before shader inputs. Contact shadows use a
contact mask there instead ([Ray-traced shadows](lighting-and-shadows.md)).
[Water caustics](#focused-directional-light) add one sampled texture and a
uniform to the receiving draws alone. On Metal, wgpu 30 caps a stage's buffers of every kind
(storage, uniform, vertex) and acceleration structures together at 29
(`max_buffers_and_acceleration_structures_per_shader_stage`, checked when a pipeline layout
is created), down from 31 per kind in wgpu 29; `graphics_device::limits` requests the
adapter's value, and SGL3D's largest stage binds about 15. Group 2 also binds a material's
shader's parameter blocks, this frame's and the last submitted frame's
(`shader_inputs_bound.wgsl`, bindings 20 and 21), two uniform buffers the vertex and
fragment stages see, on both tiers; a material without a shader binds one 16-byte zero block
twice, which its programs never read (`shader_inputs_none.wgsl`), so the largest stage binds
about 17 of Metal's 29 buffers. Group 2's emission map binding holds the render texture's
view where the material names one (`SurfaceMaterial::emission_render_texture`), in place of
its emission image's or the white fallback's: the same binding, sampler and shading on both
tiers, and no binding more. The picture is sampled in the emission binding's state
([Material samplers](../sgl3d-architecture.md#designs-that-span-stages)), its authored emission map's, else the
material's bound state. Both tiers bind the screen-space result and surface depth
in blended group 3. Extended adds the transmission copy, opaque depth (binding 4)
and three volume layers (5–7). A game's shader reads the opaque depth through
`shader_scene_depth.wgsl` and the volume layers where `BlendedTrace::volumes`
says they hold the frame's data.

## Layout mirroring

A struct shared between Rust and WGSL is declared once in each, side by side in `shading` .
A test compares the Rust layout with naga's layout of the composed WGSL. A vertex buffer's
layout is derived once from the Rust type it holds, and a test compares it with naga's
inputs of the vertex entry points that read it.

## Vertex encoding

Material outlines leave the shared packed vertex, mesh record, tangent frame, morph
targets and deformation slots unchanged. Opted-in rigid meshes carry a separate packed
unit extrusion direction per vertex, including in a deforming model. The directory
identifies the representation per mesh. Deforming meshes carry welded incident-triangle
references, shared by their instances. The outline vertex program derives each pose’s
direction from that pose’s position slot, using the same bounded incident list for all
copies of a welded vertex. Degenerate faces contribute nothing. Both rigid and
deforming sums accumulate in local space and zero any component whose magnitude
falls below `1e-12` of the sum of its incident magnitudes
(`shading::material_outline::ZERO_DIRECTION`); a group with no remaining
direction contributes no expansion. `shading::material_outline` owns the stream
layout and its WGSL decoder.

A game gives vertices as `asset::Vertex`, 72 bytes of `f32`. The ray source keeps each in
seven words (28 bytes), packed where its model is prepared ([Prepared
geometry](scene-content.md)). Its UV and colour follow Godot's attribute
compression (b130438 `servers/rendering/rendering_server.cpp` , `_surface_set_data` under
`ARRAY_FLAG_COMPRESS_ATTRIBUTES` ; decoded by `_unpack_vertex_attributes` in
`forward_clustered/scene_forward_clustered.glsl` ), extended to SGL3D's attributes; its
tangent frame is a unit quaternion, as Filament's (ef1a133 `shaders/src/common_math.glsl` ,
`toTangentFrame` ), kept as its three smallest components ([D-180](../decisions.md)). Its
layout and its encoding have one owner in each language, `shading::packed_vertex` and
`packed_vertex.wgsl` , side by side (AR-2): the layout test ties the struct, and a round
trip on the GPU against independent expectations ties the encoder to the decoder. A vertex
holds its position as three `f32` (words 0–2); its normal and tangent as the unit quaternion
of the rotation that takes x to the tangent and z to the normal, so bitangent = normal ×
tangent, signed so its largest component is positive (q and −q are one rotation): the other
three, each within ±1/√2, as 15-bit unorms (choosing the surrounding lattice corner whose
decoded frame lies closest), two in word 3 with the largest's index in its top two bits and
the third in bits 0–14 of word 4, with handedness in bit 15. The decoder restores
the largest as √(1 − the others' squares) and rebuilds the normal and tangent with
`toTangentFrame`'s products, with no trigonometry (`packed_vertex_frame`). Word 5
holds UV as two 16-bit unorms across the mesh's UV rectangle. Word 6 holds RGBA8
colour with sRGB-encoded RGB and linear alpha, clamped to 0..1 as glTF's `COLOR_0` is. Each element
is a whole number of words, as the geometry buffers' allocator requires ([Raster
geometry](shared-contracts.md)). The frame is made orthonormal before it is encoded: the
tangent is projected onto the normal's plane and normalised, as `pbr_tangent_frame` does at
shading; a zero-length tangent, a tangent within 0.02° of its normal (which the projection
would leave as rounding), or one whose handedness is not ±1 is absent (`asset::tangent_frames`,
whose `tangent_off_normal` is also glTF import's rule, so finite zero-length authored tangents
with ±1 handedness are likewise treated as absent for non-anisotropic glTF primitives, while
non-finite components and invalid handedness remain glTF import errors), and an absent one takes a
unit tangent in
the normal's plane, Duff et al.'s orthonormal vector (2017, glam's `any_orthonormal_vector`
), with handedness +1, which SGL3D's own shading does not read (its mesh counts as one
without a vertex frame, whose material takes the derivative and triangle frames, and
anisotropy refuses it), though `pbr_tangent_frame` gives the same tangent, keeping its
handedness, to one that vanishes at shading (skinned or morphed along its normal, or a ray
hit's whose vertex tangents all vanish); game shaders see it per the shader contract;
Godot's arbitrary tangent (`rendering_server.cpp`, its no-tangent branch) vanishes for a
normal along (1, 1, −1). Godot's glTF importer instead leaves a mesh uncompressed when a
tangent is not perpendicular to its normal (`modules/gltf/gltf_document.cpp` 1829–1843).
Godot's own frame, an octahedral axis and a 16-bit angle (`axis_angle_to_tbn`), which SGL3D
kept before, takes a sine, a cosine and an octahedral decode a vertex; the three smallest
components fill the same 48 bits, take a square root, and keep every frame within 0.01°
([D-180](../decisions.md)). A normal that is zero or not finite has no frame, and its mesh is
refused with a typed error. The same applies to non-finite positions or UVs and to a
non-finite extent on either UV set, which would collapse the coordinates onto a corner.
Positions are SGL3D's departure from Godot,
which packs them as 16-bit unorms within each surface's box and splits nothing: they stay
`f32` , as Bevy keeps them (9d12036 `crates/bevy_mesh/src/mesh.rs` , `ATTRIBUTE_POSITION` as
`Float32x3` ), because on Hyperdrive's content a 16-bit grid errs by up to 6.25 cm across
its 4.5 km environment and 7.8 mm across its 650 m course, tilting its 2 m tunnel panels by
about 0.45° against the 0.05° its reflection test holds (#136's review). The ray source
therefore keeps exact positions for intersection and for what the scene builds over them,
the casters' vertex buffers keep their `f32` positions, and the hardware path (#23) builds
its BLAS from them. Every 15-, 16- and 8-bit value is rounded to the nearest step, where
Godot's casts truncate (`(uint16_t)CLAMP(v * 65535, 0, 65535)`), an RD-2 improvement:
truncation errs by up to a whole step, which puts a normal or tangent 0.0146° off and a UV
or colour a full step off. Tolerances, which the round trip holds: a normal or
tangent within 0.01°; a UV within its rectangle's extent over 131 070 per axis, so a mesh
tiled across many repeats loses precision with its extent; a colour within half an 8-bit
step of its sRGB encoding. Every reader decodes through
`packed_vertex.wgsl` : the pulled raster passes (G-buffer, lighting, receiver, blended and
probe capture faces) and the GPU-built cascades' pulled casters, a masked material's UV and
colour and the positions of a mesh without slab positions ([GPU draw
lists](../sgl3d-architecture.md#designs-that-span-stages)); a masked caster's UV and colour; the deform stage's rest
normal and tangent, which need nothing of the mesh, so its dispatch is unchanged; the
portable traversal's leaf test, for a cut-out's UV and colour; and hit decoding for
world-space reflections and dynamic GI probe rays and their visibility rays. A mesh's
12-word record holds vertex and index addresses, a material address, first vertex,
UV rectangle, section table address and count, and shader data and UV1 addresses.
Each section records the leaf's bounds, mesh-relative first index and triangle count,
with a bit of the count's word (`SECTION_PAIRED`) where its
triangles pair, in the model's range, which the GPU draw lists cull by ([GPU draw
lists](../sgl3d-architecture.md#designs-that-span-stages)). Deformed vertices, which the deform stage writes each
frame, and morph targets' displacements stay `f32` . A mesh's shader data
(`PreparedModel::with_shader_data`), four `f32` words a vertex, follows its indices in its
model's range, and its mesh record's eleventh word (`SCENE_MESH_SHADER_DATA`) names where it
starts, 0 for a mesh without any, whose vertices read zero (`scene_vertex_shader_data`); a
model without any adds only that word a mesh. A mesh whose vertices carry a second UV set
(`asset::Vertex::uv1`, any of them not zero) keeps it as a stream after its shader data: its
rectangle (`UvRect`, four `f32` words), then one word a vertex, two 16-bit unorms across
that rectangle, encoded and decoded as its first set is (`packed_vertex::pack_uv`,
`packed_vertex_uv`). Its mesh record's twelfth word (`SCENE_MESH_UV1`) names the
rectangle's word, 0 for a mesh without, whose vertices read zero (`scene_vertex_uv1`). The
packed vertex is unchanged, so a mesh with one set pays that word a mesh ([Material map
coordinates](../sgl3d-architecture.md#designs-that-span-stages)).

## G-buffer

An outline pixel is an unlit opaque pixel with the drawn instance and primitive’s source
identity, a finite geometry normal, neutral material and anisotropy, zero ambient light
and its ink in scene colour. Its raster depth is the expanded back face’s depth. Its
motion uses the current and preceding unjittered expanded positions through the common
velocity encoder. Source completion applies fog as for other unlit opaque surfaces.

Motion (`MOTION`, Rgba16Float) stores current-minus-previous unjittered UV in RG,
previous-minus-current perspective view depth in B, and depth-motion validity by sign in A
(`> 0` valid, `<= 0` invalid; [D-247](../decisions.md)). When `FRAME_HDR_EFFECT_MASK` is clear
(no HDR effect runs in the view), A is `1` when valid and `0` when invalid. When
`FRAME_HDR_EFFECT_MASK` is set, A also carries an exact binary16 integer payload `p` in
`0..=256` (`0..=255` for the instance's `effect_mask`, `MOTION_MASKED_SPRITE_PAYLOAD = 256` for
masked sprites): `1 + p` when valid (`1..=257`, always `> 0`) and `-p` when invalid (`-256..=0`,
always `<= 0`, encoded as `+0.0` for `p = 0`), decoded by `gbuffer_decode_motion_payload`. Both
clip positions include camera, instance and evaluated deformation; the sky records the
camera's rotation and its panorama's turn (M-10 of
[SGL3D temporal history](../sgl3d-history.md) ), with zero in B and A. AO and the
ray-traced shadow stage's history tests consume depth motion before transparent receivers
replace the motion buffer; TAA's depth test reads the surface's depth motion after the
receivers have written theirs; other temporal stages read XY as before. Every depth-motion
consumer tests `motion.w > 0.0`. This follows
[NRD 2.5D motion](https://github.com/NVIDIA-RTX/NRD#integration) . What the opaque stage
records for later stages, including the ambient light within lit colour before occlusion. F0
(`F0`, Rgba8Unorm) records the surface's reflectance at normal incidence, its dielectric F0
mixed toward its base by metallic, each under its iridescent film at the camera's view where
it has one (`surface_f0`), in rgb. `gbuffer_encode_f0` writes alpha code 0 for unlit
pixels and `1 + round(254 × occlusion)` for lit pixels (1–255). The ray-traced shadow
trace tests `gbuffer_lit`. Source completion reads material occlusion through
`gbuffer_occlusion`, so even a fully occluded lit surface remains distinct from an
unlit one. The normal target (`NORMAL`, Rgba16Float) records the mapped base
normal in RG and the coat normal in BA (its clearcoat normal map's, else the geometry
normal), both signed octahedral. The material target (`MATERIAL_BASE`, Rg8Unorm while no
material has a clearcoat or a surface shader that may change its strength,
else `MATERIAL_COATED`, Rgba8Unorm) records the
base's perceptual roughness and reflectance at grazing incidence, F90 (`surface_f90`), in RG,
and when coated the coat's strength and perceptual roughness, each with its map, in BA; when
uncoated, B loads 0 and `gbuffer_material` forces coat roughness to 0. The anisotropy target
(`ANISOTROPY`, Rgba16Float, allocated at the render size and written only while a material in
the scene has anisotropy or a non-unit environment scale, else a 1×1 `(0, 0, 0, 1)` stand-in
loaded clamped through `gbuffer_load_anisotropy`) records the world anisotropy tangent in two
signed octahedral
channels, as the normals are (0 without anisotropy), its strength, and the material's
environment scale, a material value that a device which cannot write the anisotropy target
with the others writes in its anisotropy pass (`gbuffer_encode_anisotropy`,
`gbuffer_anisotropy` , `gbuffer_environment_scale` ), so the per-pixel F90 needs no surface
evaluated in that pass. The source-identity target (`SOURCE_ID`, Rg32Uint) is allocated at the
render size and written only when world-space reflections, `Diagnostics::frame_probe` or
`Diagnostics::capture_source_id` reads it (else 1×1 and omitted from the pass). Its normals, roughness, F0, anisotropy and source identity are the
opaque surface's for the whole frame, and its depth the opaque surface's until item 7's
masked sprites draw over it, after which a masked sprite stands for the surface it covers;
its motion is the surface's ([Surface](shared-contracts.md)), since nothing reads the opaque
surface's motion once the receivers have drawn theirs. One WGSL module defines its targets
and encodings with `encode` and `decode` , the receiver layer's included; a port converts at
its adapter. The ambient target (`ambient_format`, Rg11b10Ufloat where
`RG11B10UFLOAT_RENDERABLE` is supported, else Rgba16Float) carries in rgb that ambient light,
its diffuse share and the specular multiple scattering it carries together; lit colour's alpha
(`COLOR`, Rgba16Float) holds, at a lit pixel, one half-float code
`gbuffer_encode_ambient_split` alone writes across the 30 720 positive, finite, normal half
floats `0x0400..=0x7bff`, bit for bit (`0x0400 + ((sky * 20 + albedo_code) * 24 + share)`):
the multiple scattering's share of that light by luminance in 23rds (24 steps), from which
completion parts the two, each of the light's colour; the albedo its occluded diffuse light
bounces on (`occlusion_albedo`, [D-110](../decisions.md) ), 0 where it takes no multi-bounce
else 1 plus the albedo in 18ths (20 states); and the sky visibility a(n) at the pixel in
63rds (64 steps), with dynamic GI's visibility weighted by its share and 1 in the
remainder. Completion uses this to occlude sky specular. No backend rounds a
normal half float, a cleared texel's 0 decodes to share 0, no albedo and sky visibility 1
(`gbuffer_encode_ambient`, `gbuffer_multiscatter_share` , `gbuffer_decode_ambient_split` ,
`gbuffer_ambient` , `gbuffer_sky_visibility` ), and completion writes alpha 1 into the
composite for every opaque pixel, as glTF's OPAQUE and MASK modes ignore a material's alpha. Where source
completion lights a lit pixel with the dynamic GI light it samples there
(`Effective::deferred_gi`, [Dynamic diffuse GI](../sgl3d-architecture.md#designs-that-span-stages) ), lit colour's
alpha is instead its split code negated (`gbuffer_encode_deferred_split`, `gbuffer_deferred`
), which no split code is; lit colour then leaves out the pixel's indirect diffuse light
from the volumes and the hemisphere fill, and the ambient target holds in rgb the surface's
response to that light (diffuse and multiple-scattering parts under any coat), which
completion multiplies by that light, taking its sky visibility (`gbuffer_deferred_ambient`).
Beneath a sheen, F0 and F90 hold the base lobe as its environment lights it at the camera's
view, both scaled by what the sheen leaves of the base (`surface_environment_lobe`), so
source completion composes the sheen's dimming of the environment, probes and traced
reflections exactly with no channel of its own; ambient occlusion's multi-bounce tint reads
that F0. The ambient target's diffuse share includes the sheen's indirect lobe, and a
transmitting surface's light from its other side lies in lit colour outside it.

## Surface

The nearest reflective surface at each pixel, opaque or blended receiver, which the
screen-space method, world-space rays, composition, TAA, FSR, depth of field and motion blur
see: the **surface depth**, a copy of the opaque depth (with any masked sprites, Frame item
7) that the receiver pass draws its receivers over, tested strictly nearer and written, so
the nearest receiver wins and one coplanar with opaque geometry leaves it the surface; the
**receiver layer**, the traced lobe's normal and perceptual roughness at receiver pixels, in
the G-buffer module's encodings; and the G-buffer's motion. A pixel is under a receiver
where the surface depth is nearer than the opaque depth; no mask is stored. Each view owns
both targets, allocates them at the render size when the scene first holds a receiver, and
lends the opaque depth as the surface depth in a frame that draws no receiver, so a game
without receivers pays nothing. Each screen-space method's adapter converts the surface: the
receiver layer where a receiver is nearer, else the G-buffer, through one accessor the
G-buffer module owns, at a roughness the method does not trace where a shown planar
reflector covers the surface fully (the planar trace exclusion mask, Reflections), and the surface
depth; where TAA or Crystal SSR runs the view keeps the last finished frame's two depths
beside this frame's, which change places each frame (the register's M-18); TAA's context, FSR and
motion blur read the surface depth and motion; depth of field reads the surface depth.
The nearest participating transmitting surface may use its planar picture for the
reflected lobe. Its own normal, depth and motion determine lookup and reprojection.
Fresnel divides reflected and transmitted energy once. Missing coverage falls back
to the existing reflection chain. Opaque mirror behaviour is unchanged.
World-space rays and composition read both depths; completion, probe culling, the
transparent stage's depth tests and the diagnostics read the opaque depth.

## Surface shading

The shared surface library evaluates the optional two-band response on the front
diffuse lobe using the light's incident direction or integrated rectangle and its
existing visibility. A directional rim uses the first active directional light and
remaining diffuse energy. Shadow tint filters the shadowed band and its indirect
diffuse fill. Specular lobes, transmission, emission, light reach, shadow
ownership and coverage retain their existing definitions. World reflection hits
use recorded material values. Dynamic GI probe hits retain the physical diffuse
transport response.

One evaluated `Surface` and one set of functions for direct, environment and dynamic GI light,
and one for the decals that change a lit surface before it is lit. Raster shading, probe
captures and ray hits call the same functions (S3D-5). A raster surface's view vector, and
source completion's, has one owner, `pbr_view` : toward the eye under a perspective
projection and the camera's backward axis under an orthographic one, as Filament's
`shading_view` and Bevy's `calculate_view` take it; a ray hit's is the reverse of its ray. A
`Surface` holds its mapped normal, which the base lobes use; its coat normal, which the coat
follows: its clearcoat normal map's (`KHR_materials_clearcoat`) on the frame of its own
coordinates ([Material map coordinates](../sgl3d-architecture.md#designs-that-span-stages)), else the geometry
normal, and without a coat the base normal, which no lobe then reads, so that a light
reaches it by its base normal alone (`light_faces`), while the G-buffer records the geometry
normal there for the ray-traced shadow trace (in raster, only where the material record has
no coat either: a coated record whose coat is 0 at a texel keeps its clearcoat normal map's,
which the G-buffer records); and its geometry normal, along which shadow lookups offset. Its
reflectance at normal incidence has one owner, `surface_f0s` : the dielectric's and the
metal's F0, each under its `KHR_materials_iridescence` film where it has one, the film's
Fresnel at the view's N·V (Filament ef1a133's `F_Iridescence` , ported in `iridescence.wgsl`
) refit to the F0 whose Schlick curve toward 1, the film's reflectance at grazing incidence,
passes through it there (Filament's `F_IridescenceToF0` ), which the builders evaluate once
into the `Surface` (`surface_film`); `surface_f90` mixes the dielectric's F90, its specular
strength, toward 1 by the film's strength, so the base lobe's Schlick is
`KHR_materials_iridescence` 's mix of the bare dielectric's Fresnel,
`KHR_materials_specular` 's weight on it included, and the film's unweighted one, and the
G-buffer's F90 records that one scalar, for the dielectric only below metallic 1 and for the
metal only above 0; `surface_f0` mixes them by metallic, the environment's weights take each
(three.js r185's `computeMultiscattering` ), and direct light's diffuse coupling takes the
film's share by KHR's `rgb_mix` , 1 less its Fresnel's strongest channel (the Khronos glTF
Sample Renderer 0686eb2, `pbr.frag` 385). The film is evaluated once at the view, as
Filament, three.js and the Sample Renderer evaluate it, so a lobe takes it through the refit
Schlick curve away from the mirror direction, where the Sample Renderer takes the film's
value at N·V; a film of no thickness is none, as the Sample Renderer takes it. A material's
mapped normal, its normal map or that map's scrolling layers at the frame's animation phase,
comes from `shading/material.wgsl` 's functions, which raster's builder (the G-buffer, the
receiver layer, lit, blended and capture passes) and ray hits call with their own samples,
so every view sees one moving surface. Both builders also take the material's dielectric F0
(`material_dielectric_f0`), its specular strength, from which `surface_f90` takes F90, and
its occlusion (`material_occlusion`, from the metallic-roughness texel they sample anyway).
`shade_lit` occludes a surface's ambient light (its diffuse share by the multi-bounce of its
visibility on its diffuse colour, `occlusion_diffuse` , its specular multiple scattering by
the base lobe's specular occlusion) and environment specular by that occlusion in every view
but the camera's opaque surfaces, whose source completion occludes them by the lesser of it
and the frame's ambient occlusion (`ShadeContext::material_occlusion`);
`shading/occlusion.wgsl` owns the visibility, the ambient occlusion and the specular
occlusion each calls ([Designs that span stages](../sgl3d-architecture.md#designs-that-span-stages), Reflections). A
surface's material occlusion also shadows its direct light: each front lobe
`surface_direct_light` takes is scaled by `occlusion_micro_shadow`
(`shading/occlusion.wgsl`, Filament ef1a133's `computeMicroShadowing` without its clamp of
the occlusion to 0.9999) at the cosine it takes the light at on its own normal, for every
light shape and in every view: a punctual or sized light's diffuse and sheen at its centre
on the mapped normal, its base specular at its representative point, its coat's on the coat
normal; a rectangle's base lobes at the cosine its face lights the mapped normal from on
average and its coat's at the coat normal's (`rect_light_cosine`, the middle of the band its
vector form factor's sphere shows above that normal's horizon), so a lobe a light reaches is
whole as the occlusion reaches 1; the transmitted lobe, lit from the other side, takes none
([D-66](../decisions.md), [D-125](../decisions.md) ). One determination gives a receiver its
indirect diffuse light ([D-204](../decisions.md), [D-211](../decisions.md)).
Inline shading and deferred opaque completion both call `grid_indirect`.
In the dynamic GI share, use the greater of each bounced channel and the
[runtime grid](gi-fog-and-sky.md#runtime-light-grid-d-211) channel. Probe
hits damp the bounce by `DYNAMIC_GI_BOUNCE` before this comparison. Moving
receivers may draw on dormant probes. In the remaining share use grid light
plus `frame_ambient` multiplied by grid sky visibility. The sky visibility
for specular and camera fill blends from grid visibility to the lesser of
grid and GI visibility by GI share. Without a grid, use zero local light
and full grid visibility.
In camera views (`!probe_hit && (view.flags & VIEW_PROBE_CAPTURE) == 0u`),
when `FRAME_AMBIENT_FLOOR` is set, `frame_ambient_floor` (`shading/environment.wgsl`) adds a
viewer-distance-attenuated hemisphere fill weighted by `saturate(1 - sky_visibility)` (full at
`d <= near_distance`, smoothly attenuating to `far_scale` at `d >= far_distance`) into the open
indirect irradiance before material occlusion and XeGTAO, identically in inline `surface_irradiance`
(under coat) and deferred `source_deferred_light` (excluded from DDGI probe hits and
specular probe captures, [D-190](../decisions.md)). The lighting model is
[D-32](../decisions.md) 's hybrid of references, each port naming its reference in its source
header: glTF 2.0 and its KHR extensions, with Khronos's glTF Sample Renderer, define what a
material's values mean (F0, F90, layering order and extension semantics); Filament, ported
from Bevy's WGSL where Bevy follows it, defines the shading maths and the energy treatment,
under which a white metal conserves a white furnace's energy under direct and environment
light alike; three.js r185 defines an extension lobe that Filament lacks or defines
differently from KHR; and Bevy and ltc_code define rectangle lights. A point, spot or
directional light's size spreads its highlight by Karis's representative point
(`pbr_sized_light`, D-32); an anisotropic lobe takes that point on a sphere shrunk by its
aspect ratio α_b/α_t, nearest the plain mirror ray, and the rest of the light's cone as
widening of both its roughnesses, normalised by the widened areas' ratio
([D-130](../decisions.md)). Every indirect irradiance source (the environment's diffuse light,
the hemisphere fill, the ambient floor, the runtime light grid and dynamic GI) lights a surface by one rule,
so a material reflects the same irradiance alike
whatever holds it. A `Surface` holds `transmission` , the share of its diffuse lobes
(direct, `surface_reflectance` , and indirect, `pbr_ibl_weights` through
`surface_ibl_weights` ) that light transmitted from behind it replaces, which only the
camera's blended draw sets, 0 in every other view, none of which shows a transmissive
surface; the transmitted light is `shading/transmission.wgsl` 's, three.js r185's
`getIBLVolumeRefraction` ([Blended surfaces](../sgl3d-architecture.md#designs-that-span-stages)). A `Surface` also
holds KHR_materials_sheen's layer and KHR_materials_diffuse_transmission's share and colour
([D-32](../decisions.md)). The sheen (`shading/sheen.wgsl`, Filament's) adds its lobe under
every light and its albedo at the view times the irradiance under every indirect source, by
the one rule, and scales the base beneath it, the transmitted lobe included, by what that
albedo leaves, under lights and the environment alike and beneath the coat; a rectangle
takes no sheen. A surface that transmits diffuse light keeps 1 − its share of the light it
diffuses and passes the rest through, in its colour, as a Lambertian about its reversed
normal coupled at the light's mirror image, at the point its volume's thickness lies behind
it along the reversed geometry normal (`transmission_world_thickness`, 0 for a thin wall)
and attenuated along that thickness by the volume's Beer–Lambert coefficient: under each
light behind it at that point's visibility, and under its other side's indirect light by the
one determination there, which no occlusion occludes, so it lies outside the ambient light
completion occludes. A dynamic GI probe ray's hit takes diffuse light alone: the transmitted
lobe, and neither the sheen nor the coat, nor either's dimming of the base, its indirect
light, its lights and its emission alike. In the light loop (`surface_direct_light`), a
scene light's `specular` weight (`Light::specular`; a directional light's is 1) scales its
specular lobes (the base's, the sheen's and the coat's), and up to 1 the sheen's and the
coat's dimming of the base beneath them (`surface_layer_weight`), on both lobes of the base
and for every light shape, so a diffuse-only light (0) lights the base whole beneath both
layers, in raster and ray hits alike, and a weight above 1 only brightens the lobes, as
Godot's `light_specular` scales specular alone. Indirect diffuse light stays beneath the
coat and the sheen. The dielectric's coupling of its diffuse light to its specular takes no
weight: it is the core material's own split between its diffuse and specular (glTF 2.0
Appendix B), over which the KHR extension layers lie, and `Light::specular` weights only
those layers' dimming. This is SGL3D's rule; Godot's `light_compute` has no layer dimming.

## Lights and shadows

One light record, at its identity's index in the scene's light buffer, and one accessor for
the lights and decals that reach a point: the cluster in a camera view, culled lists
elsewhere, a grid of one cluster, or for the dynamic GI probe rays' hits a world grid of
cells (`ClusterGrid.kind` `CLUSTER_WORLD` , [D-177](../decisions.md) ). The camera's clusters
are its render's tiles of `CLUSTER_TILE_SIZE` (32) pixels, each with two lists, which the
light culling stage fills over the frame's opaque depth from the candidates prepare lists
from its unjittered view and projection; a lookup passes its point's world position and its
pixel in render-size coordinates, a pass on a target of another size scaling its own to it,
and takes the tile's depth-masked list where the point's view depth falls in a slice of the
tile that holds an opaque pixel, its frustum list (unbounded in depth) anywhere else.
`view::clusters` alone lays out every view's clusters and packs the lists of the others, and
the light culling stage alone writes the camera's tiles. Each list holds lights then
decals. Its three-word header gives the first item offset, light count and decal count.
Each tile stores nine words for the depth-masked and frustum headers, slice start,
slices per metre and occupancy mask. A light record has eight rows. A point or spot light's
shading reads its first four and, for its shadow, its sixth (its shadow opacity, and whether
it casts a shadow, a flag a dynamic GI probe hit reads); a rectangle's reads the first six,
and `surface_direct_light` integrates its face by linearly transformed cosines, from lit
group 0's table, in one loop over its lobes; a spot's cookie reads the last two: its image's
place in the decal atlas (offset and size in atlas UV, all zero for a light without one) and
its unit right axis with its outer cone's cotangent. A spot's cookie is an image in the
light's projector square, which spans twice the outer cone angle about the light's direction
(the cone's circle inscribed in it), its top toward the cookie's up and u increasing along
right = direction × up: for a point p, x = (p − position)·right, y = (p − position)·(right ×
direction) and z = (p − position)·direction, u = 0.5 + 0.5x/(z tan outer) and v = 0.5 −
0.5y/(z tan outer), as Bevy 9d12036 projects its spot light textures from the light's own
frame. The light's radiance is multiplied by the image's linear RGB times its alpha (sampled
as sRGB colour), on both sides of a receiver, independently of its shadow, for every
receiver: the camera's opaque and blended surfaces, probe captures, world-space reflection
hits on both ray paths, dynamic GI probe hits and the fog, where Godot b130438 projects
through a light's shadow matrix and its fog and GI ignore projectors. One owner,
`light_cookie` (`shading::light_cookie`), called by `scene_light_sample` once a light
reaches a side of the point, before its shadow is looked up, so an out-of-cone point samples
nothing and a point its cookie darkens wholly looks up no shadow (D-171); a light without a
cookie multiplies by exactly one and samples nothing, and one its cookie darkens wholly does
not reach. Its level follows the decals' rule: raster passes the position's screen
derivatives under the view's mip bias, a ray hit samples the first level and the fog passes
its froxel's extent across the frame at the point's depth; the atlas UV is clamped half a
level-0 texel inside the image. A light record's rect always names its image's place in the
atlas bound the same frame: a light's edit writes it from the layout the next upload binds,
and the upload that packs the atlas anew rewrites every cookied light's record with the
decals'. A light's shadow record, at the same index in a buffer the shadow stage writes when
a light's record changes (its copy follows the queued writes, which an abandoned frame does
not undo), places its faces in the local-light atlas. The record distinguishes
a light with no shadow requested from an unavailable map. The former has
full visibility. A camera surface with a usable traced slot takes its
visibility before consulting the map record. For an unavailable requested
map (overflow, a culled light or an unread atlas), a receiver without a
usable slot takes zero visibility before shadow opacity. This includes the
transmitted side, fog, captures and reflected hits. GI visibility rays
also work independently of map admission. One
sampling function per shadow kind, and one set of filters and receiver bias for every 2D
shadow map, in `shading::shadow_sampling` : Bevy's Castano '13 kernel, its Jimenez '14
spiral where temporal antialiasing resolves it, its one hardware 2×2 tap for the camera's
surfaces at the Low shadow quality (Godot's hard filter; `Settings::shadow_quality` also
sets the cascades' and the local-light atlas's sizes, as Godot's desktop and mobile
defaults), and for the fog, whose reprojection resolves it, its one hardware 2×2 tap for a
local light and Godot's fog tap for the directional cascades (the one cascade at the point's
view depth, one linear tap of the occluder's depth, the light fading exponentially with the
metres the point lies behind it), chosen by what receives the shadow (a capture's or ray
hit's surface, the camera's surface or the fog; a dynamic GI probe ray's hit is a fourth
kind that takes no map: its one light's visibility is a ray,
[Dynamic diffuse GI](../sgl3d-architecture.md#designs-that-span-stages) ), and, but for Godot's fog tap, which takes
none, its normal offset scaled by the map's texel size plus a depth offset toward the light
(local lights along the geometry normal via `shadow_receiver_offset`, directional cascades
scaled by sin θ = |N − L(N·L)| along the geometry normal via `shadow_receiver_offset_directional`
after Filament ef1a133, giving zero normal shift head-on while preserving exact tan θ slope
clearance across all cascades and PCF filters).
Where `Settings::soft_shadows` is in effect (it resolves on and the temporal filter runs),
the camera's surfaces take that spiral at the penumbra's size and never below the fixed
filter's: eight taps of the same turned spiral, loaded unfiltered, average the depth of the
texels nearer the light than the receiver within a search region (the directional light's
disc radius times the receiver's distance from the cascade's near plane, which holds every
caster that could hide part of its disc, each cascade from its own near plane, so two
cascades blending can find different blockers among several casters; a point or spot light's
radius at the receiver, as Godot b130438, Bevy 9d12036 and Filament ef1a133 search, which
misses a caster nearer the light than half way to the receiver, whose penumbra reaches
beyond it, so that penumbra's lit side is cut off about the radius from its hard edge), and
the filter's radius is the penumbra those blockers give: the disc radius times the metres
between receiver and blocker for the directional light, as Filament ef1a133 estimates it and
as a ray within the disc finds it, and the light's radius times (receiver − blocker) /
blocker for a point or spot light, as Godot b130438 does. With no blocker, or a light of no
size, it is the fixed filter. A point or spot light's filter is never wider than 2.25 times
its radius at the receiver, nor narrower than the fixed filter's radius (its reach): where
the search disc and four more taps at the reach are all dark it returns full shadow without
the search, and a light whose reach lies within the fixed filter's radius, or whose faces
are at most 128 texels across, takes the fixed filter (D-171). A light's shadow is looked up
only above a radiance of 2⁻²⁴ at the receiver, the least a half float holds. A loop over a
pixel's lights finds what their lookups share (the atlas's size and the soft filter's turn)
once (`local_shadow_pixel`). A cube shadow's taps lie in the plane across the direction to
its light, each looked up in its own face; a spot's and a cascade's lie on their one map,
clamped to it. Every tap of the search and of the filter is compared at the depth the
receiver's plane has where it lands (the plane through the offset receiver with its geometry
normal), not at the receiver's one depth, so a surface tilted to a large light neither
counts its own texels as blockers nor puts its taps beneath itself (#841), and the search's
taps no farther from the light than the receiver, so what lies behind it (a ledge below a
slope's foot) is no blocker (D-124): Isidoro's receiver plane depth bias (GDC 2006) as
Filament 935afa5 applied it in PCSS's search and filter (`computeReceiverPlaneDepthBias`),
the slope taken from the normal where Filament takes screen derivatives, since the lookups
take a position and a normal and run in light loops and compute programs. The plane is
followed no steeper than DiligentFX f26cfe5's clamp, 10 m toward the light per metre across
(`receiver_plane_normal`, bounding the plane's steepness at any heading where Diligent
clamps along its map's axes), so a receiver nearly edge on to its light keeps an occluder's
shadow (#905); a receiver the light grazes within 5.7° of edge on counts some of its own
texels as blockers again, as Diligent's does. `shadow_sampling.wgsl` owns the rule (the
plane's slope from its normal in a map's space, and the depth a tap is compared at, kept in
the map's range); each kind gives its own map's slope, exact across an orthographic cascade
and across a spot's perspective face, whose depth is affine in its UV on a plane, and a cube
follows the plane along each tap's ray. A cube's penumbra within the fixed filter's radius
is the fixed filter, which compares at the one depth, as every fixed filter does. The plane
is the receiver's at the pixel, from its interpolated normal, not the triangle drawn into
the map: a receiver that curves, ends or meets another surface within the filter (a
smooth-shaded low-poly mesh, the ground at a wall's foot) is followed only as far as it is
flat. Probe captures, ray hits and the fog keep their filters, and a rectangle's shadow,
cast from its centre, keeps the fixed one. The normal offset is along the receiver's
geometry normal (the interpolated vertex normal toward the side shaded), never a mapped
normal (normal or bump map, the coat's normal map, decals, scrolling layers), so none of
them moves a shadow map's lookup, as Filament ef1a133 offsets its spot and cascade shadows
along its geometric normal flipped to the side shaded (`surface_getters.fs`,
`getWorldGeometricNormalVector` ; `surface_shading_parameters.fs` ,
`shading_geometricNormal` ) and Bevy 9d12036 its point, spot and directional shadows along
its geometric normal (`pbr_functions.wesl`, `in.world_normal` , which it flips only without
tangents or a normal map); Godot b130438 offsets its directional cascades so
(`scene_forward_clustered.glsl`, `geo_normal` ) but its omni, spot and area lights along the
mapped normal, which SGL3D does not follow. Each kernel tap is clamped to the map's
rectangle in its texture, as Wicked Engine clamps to a light's atlas rectangle. A light's
shadow opacity (Godot's `shadow_opacity` , on scene and directional lights) has one owner,
`shading::shadow_sampling` 's `shadow_opacity_visibility` and `SHADOW_OPACITY_CUTOFF` :
every receiver's visibility of a light is blended toward unshadowed by it, mix(1,
visibility, opacity), and at or below the cutoff no visibility is looked up. The directional
cascades and the local-light atlas use them. Local-light shadow faces cull casters as the camera
does, as Bevy's shadow pipelines do and its bias assumes (a single-sided material casts from
its front faces, a double-sided one from both); directional cascades (`DirectionalShadow`,
`PairedShadow`, `CaptureShadow`) canonicalize `Cull::None` and draw both sides of every caster
(after Godot b13043816a's `CULL_VARIANT_DOUBLE_SIDED` and Wicked Engine 4323a33c's
`RSTYPE_SHADOW_DOUBLESIDED`), so single-sided room shells and inward-facing roofs block sunlight
coherently across cascades, ray-traced directional shadows and DDGI (`Material::casts_directional_shadow`
opts out). The camera's opaque surfaces have a fifth
source while ray-traced shadows run: the ray-traced shadow stage's mask, a light's
visibility at the pixel for each light the mask holds, taken through the one shadow-opacity
blend in place of that light's map ([Ray-traced shadows](../sgl3d-architecture.md#designs-that-span-stages)); every
other receiver, and a light the mask does not hold, keeps the maps. While contact shadows
run they have a sixth: the contact shadow stage's mask, the lesser of which and the
directional light's cascade visibility goes through the one shadow-opacity blend ([Contact
shadows](../sgl3d-architecture.md#designs-that-span-stages)). A surface that transmits diffuse light takes a light
behind its normal on its other side: the light reaches it from either side, and its sample
(`LightSample`) holds that side's visibility beside its own, looked up from the maps at its
transmitted lobe's point along the reversed geometry normal, also where the ray-traced
shadows' mask holds the camera surface's own side; a probe hit's one visibility ray leaves
from that point toward a light behind it; and a light reaches such a surface where either
side sees it. A side no lobe takes a light on looks up no shadow for it: a point, spot or
directional light skips a surface's own side where its base and coat normals both face
farther from it than its size, a point or spot light's radius over its distance or the
directional light's disc radius (`light_faces`), so a point or spot light beyond that lights
only the other side of a surface that passes light through, as `light_reach` keeps it from
one that passes none. The lighting takes a coatless surface's base normal as its coat normal
there (`Surface`); the ray-traced shadow trace's reach test takes the G-buffer's coat
normal, a coatless surface's geometry normal, so it is never narrower than the pixel's own
lighting, and its texel, carried onto neighbours, reaches as far as the geometry normal.

## Material records

`asset::Material::toon` and `SurfaceMaterial::toon` are `Option<ToonShading>`,
absent by default and on glTF import. `ToonShading` holds linear RGB `shadow_tint`
and `rim_color`, `softness` and `diffuse_ao_strength`, each component finite in
`0..=1`. Their defaults are `[0.7; 3]`, `[0.; 3]`, `0.` and `1.` respectively.
Unlit materials cannot enable toon shading. Invalid values return
`InvalidMaterialFactors` without replacing retained content. The material record
uses `MATERIAL_TOON` and two existing alignment words for the four quantities at
eight-bit normalized precision. Raster and ray-visible material edits share the
packing and layout.

A material's values reach the GPU as one record, `Material` in `shading/material.wgsl` ,
mirrored by `MaterialUniform` : named fields, flags as integer `MATERIAL_*` bits (unlit,
double-sided, its alpha mode and, for a blended one, whether it receives screen-space
reflections and whether it keeps its specular, whether it scrolls its normal map, and
whether global illumination gathers the light it gives off itself, `emits_into_gi` ([Dynamic
diffuse GI](../sgl3d-architecture.md#designs-that-span-stages)), and whether it is transmissive,
`MATERIAL_TRANSMISSIVE` ), and its maps in effect as `MATERIAL_MAP_*` bits in a word of
their own, `maps` , one bit a `MaterialMap` ([Binding tiers](../sgl3d-architecture.md#designs-that-span-stages)),
`MATERIAL_MAP_PACKED_OCCLUSION` among them where its occlusion map is its metallic-roughness
map's red channel and `MATERIAL_MAP_OCCLUSION` where it is in its own binding. Beside its
factors it holds `occlusion_strength` (glTF's `occlusionTexture.strength` ), `specular_f0`
(the IOR's F0, ((ior − 1) / (ior + 1))², times the specular colour factor, which the scene
computes when it packs the record) and `specular` (the specular strength factor);
`material_occlusion` takes the packed map's red or its own map's at the strength, glTF's 1 +
strength · (texel − 1), `material_specular` the strength times its specular map's alpha, a
dielectric's F90, and `material_dielectric_f0` (`material_surface_f0` for a shader's IOR)
`specular_f0` times its specular colour map's RGB, clamped to 1, times that strength
(`KHR_materials_specular`), the one place each is evaluated, a map not in effect reading
white. Raster samples the occlusion and specular maps only in the programs of
`Variant::occlusion_specular` (the provider `material_occlusion_specular.wgsl` , its
fallback `material_occlusion_specular_none.wgsl` ) and ray hits only while the scene holds
one (`LitConstants::occlusion_specular`) and where their bits are set, so a material without
them takes no sample for them. After `maps` it holds `coat_normal_scale` (glTF's
`clearcoatNormalTexture.scale` ) and `KHR_materials_iridescence` 's `iridescence` ,
`iridescence_ior` and `iridescence_thickness` (the thinnest and the thickest, in
nanometres); `material_coat` , `material_coat_roughness` , `material_coat_normal` ,
`material_iridescence` and `material_iridescence_thickness` evaluate the clearcoat, its
roughness and normal and the film's strength and thickness from their maps' texels, white
without a map, for raster and ray hits alike. After them, KHR_materials_transmission's,
KHR_materials_volume's and KHR_materials_dispersion's values: `attenuation` , Beer-Lambert's
coefficient per metre on each channel, -ln(attenuation colour) / attenuation distance, which
the scene computes when it packs the record, 0 for an infinite distance and at most
`OPAQUE_ATTENUATION` (1e30) for a channel of colour 0, so no infinity or NaN reaches the
shader; `transmission` ; `thickness` ; `ior` , the IOR as KHR_materials_ior writes it, 0 for
an infinite one, which refraction alone reads (the shaders never derive F0 from it, which
`specular_f0` holds); and `dispersion` . The record is 240 bytes: the 16-byte normal layers,
then `maps` , the coat normal's scale and the film's strength and IOR, then its thicknesses,
`map_uv_bits` ([Material map coordinates](../sgl3d-architecture.md#designs-that-span-stages)) and padding, then the
transmission's two rows, then the sheen's and diffuse transmission's two (#245), then
`map_samplers` : each of the first sixteen map bindings' sampler state, a byte by its index
in group 2's map bindings ([Material samplers](../sgl3d-architecture.md#designs-that-span-stages)), which raster's
shader-sampled maps and ray hits read. The map bindings past those sixteen (an occlusion map
of its own and the specular maps, `MATERIAL_FIRST_MORE_SLOT` on) keep their second-set and
transform bits and sampler states in one word outside the record
(`shading::material::more_maps`, read by material.wgsl's `material_more_map_*` ): group 2's
`MaterialBindings::more_maps` and the ray record's word after its binding flags, which only
those maps' samples read, so the record raster reads and a ray hit decodes is what it was
before them. The ray source holds the same record, then its maps' nineteen texture words
(none for the transmission map, which rays never read, passing through a transmissive
surface; the thickness map's for a ray hit's diffusely transmitted lobe; the occlusion and
specular maps' last, which a hit reads only where their bits are set,
`scene_material_texture` , the first sixteen with every hit), its binding flags
(`MATERIAL_BINDING_VERTEX_FRAMES` for vertex frames and
`MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW` for the casting opt-out), the word of the map
bindings past the sixteen, and its map bindings' nineteen transforms (`MapUv`, eight words
each): 233 words a material. A hit decodes its second UV set where one of the first sixteen
bindings samples it; a binding past them on that set takes it from the hit's triangle
(`scene_hit_uv1`). The scene packs it from the public typed `SurfaceMaterial` (named fields,
`bool` s and the `AlphaMode` enum, whose
`Blend { receives_screen_space_reflections, keeps_specular }` carries the receiver and
specular flags where they apply, and `normal_layers` ) and from its maps in effect, which no
edit changes; group 2 binds it and the ray source holds the same record. No GPU layout is
public. Normal layers are content (S3D-6): two `NormalLayer` s, each the material's
repeating normal map at its own scale, moving across the surface at its velocity, its slopes
taken at its strength, the two layers' slopes added (Barré-Brisebois and Hill's partial
derivative blend), as Wicked Engine's water draws its normal map twice offset by its
material's texture animation and Bevy's water example sums octaves of one map scrolled by
velocity times time. The record holds each layer's speed as the whole repeats of its map it
moves per animation period, rounded from the velocity and scale and at most 2^24, which
`f32` holds exactly, so the frame's phase places it and nothing is uploaded per frame; how
they move and blend is SGL3D's. A layer's time is the frame's, so a material moves in every
view of a frame alike; nothing it changes is static content a cache holds (shadow layers
hold depth, and specular probe captures stay the game's to take again), so it is no static
edit. The sheen's row holds KHR_materials_sheen's colour and perceptual roughness and the
diffuse transmission's its colour and share; neither takes a flag, the shading branching on
a sheen colour or share above 0. A material's shader (`SurfaceMaterial::shader`) is no part
of its record: it chooses the material's programs ([Geometry pipelines](shared-contracts.md)),
and its displacement bound reaches the GPU in the records of the material's draw sets, which
the cull reads (`DrawSet.displacement_bound`). Which frames mark a material in the temporal
composition mask is Frame item 9's rule (`Scene::shading_changes`); what rays see of it, the
record, moves only by its normal layers (`Material::record_moves`), which the dynamic GI
volume's pause follows. A render texture a material names is no part of its record or of the
ray source: raster passes, probe captures among them, sample its picture through group 2,
and ray hits read the material as authored, its emission factor and its authored emission
map unless it supplies [ray emission](scene-content.md#ray-emission).

## Scene records

An instance has one object record, declared in `shading::uniforms` , at its identity's index
in the scene's object buffer, a storage buffer. Its flags are named bits; static or moving
is one of them, never a range of indices, and whether its pose mirrors another
(`OBJECT_MIRRORED`), written with the pose, so a vertex takes its side and its normal's
cofactor sign from the flag rather than a determinant ([D-180](../decisions.md)). A deforming
instance's record names its deformed vertices this frame and its positions in the last
submitted frame. That index is the source identity the G-buffer stores and a ray hit
reports; it names an instance within one frame only. Each instance of a draw reaches its
record through its draw instance (`shading::vertex::DrawInstance`, a vertex buffer stepped
per instance): the record's index, the drawn mesh's record in the ray source, the first
index it draws, relative to its mesh as the leaves' ranges are, and its triangle count (a
GPU-built draw's vertices past it are dummies), and the base vertex a caster draw of it adds
to its vertex indices to reach its positions in their slab (an indexed caster's to its
indices, a GPU-built cascade's caster to the vertex index it pulls; `NO_POSITIONS` for a
GPU-built draw of a mesh without slab positions) ([Raster geometry](shared-contracts.md)), as
Bevy's batched draws reach each instance's `MeshUniform` , and its `first_vertex_index` ,
from its instance index, and its meshlet raster reaches each cluster's instance and meshlet
from its slot. A fragment reads the record at the source identity it carries. Instancing
renumbers no instance. Beside its record, an instance has its draw candidates, one per mesh,
in the scene's candidate buffer, each naming its object record, its mesh's record, its set
and its level chain, with the sets they draw in; its `visible` , `capture_visible` , static
and deforming bits are the record's, which the cull reads; the scene keeps them up with its
edits, as it keeps the records ([GPU draw lists](../sgl3d-architecture.md#designs-that-span-stages)). Beside the
records, a second storage buffer holds each instance's shader data
(`Scene::set_instance_shader_data`), this frame's and the last submitted frame's, at twice
its record's index (group 1 binding 3), which only a game's shader's programs read, in their
vertex stage, passing a fragment its instance's as a flat input: a program without a shader
reads records of the size it always did, as Godot keeps instance uniforms apart from its
instance records ([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages)). An instance's
material override (`Scene::set_instance_material_override`, [D-109](../decisions.md) ) is its
record's too: the tint with the alpha as applied (clamped to 0..1), the added emission, and
three flags. `OBJECT_NO_GI_EMISSION` suppresses an instance’s own emission only at probe
hits, preserving camera and reflection emission and never enabling emission on a material
which has disabled it. The other two are `OBJECT_HAS_OVERRIDE` , without which no reader takes the fields, so a zeroed
record is a plain instance's, and `OBJECT_OVERRIDE_BLENDED` , set where the alpha is under
0.999: a fade. One module reads them, `shading/object_override.wgsl` , and every reader of a
material's base colour, alpha or emission takes them through it, at one point each: raster's
`raster_material` , before the game's surface function, which the camera, the probe captures
and the shaded casters all draw through, and the plain masked caster's alpha; a ray hit's
`ray_base_color` and `ray_emission` ; and the ray predicate's cut-out and its blended test
([Ray source](shared-contracts.md)). The base colour and alpha are the material's times the
tint and the alpha; the emission is the material's, its map applied, plus the override's. A
fade is the instance's, never a material's: its opaque meshes are drawn by the blended pass,
their alpha their coverage (`material_blends` in the shaders, `Instance::draws_blended` on
the CPU), have no draw candidate, cast no shadow, stop no ray and show no planar reflector's
picture, while its masked meshes stay masked, cut out where
their alpha times the override's is under their cutoff. No material, parameter block, set or
pipeline is made for an override: overridden instances share their draws, and whatever edits
or names a material (`set_material`, `set_shader_parameters`,
`Scene::shading_changes` ) reaches them as it reaches plain ones. An edit of one rewrites
its record, re-places its candidates only where a fade begins or ends, and marks its own
pixels and shadow caches (the history register's M-23, S-30 and S-32); `set_instance` ,
`set_material` and `set_model` leave it in place. Each object record also carries the
instance's 8-bit `effect_mask` (`Scene::set_instance_effect_mask`, in the low 8 bits of the
record's final `u32` word, keeping the 176-byte stride, default `0`), written in place via
`Instances::write` with no ray rebuild, material invalidation or temporal footprint.

A scatter placement occupies three affine `vec4<f32>` rows and one `vec4<f32>` of
immutable shader data. Its translation is relative to its chunk anchor. The scatter
geometry provider reconstructs its authored pose, static and mirrored state and neutral
material override. Both evaluations of `VertexContext.instance` and the interpolated
`SurfaceContext.instance` receive the same placement data. `MaterialVertex.shader_data`
remains the mesh's per-vertex input.

The geometry pipeline key distinguishes ordinary and scatter records. Scatter reuses the
scene group's storage binding budget, the geometry and material evaluators, shader
resource history, coverage, motion and lighting programs. Ordinary draws acquire no
scatter bindings, larger records, additional shader inputs or per-fragment work.

A scatter draw's placement reference is private to its bound population. Its raster source
attachment is `(0, 0)`, denoting no ray receiver identity. No ray-source reader interprets
a placement reference as an ordinary object index.

Scatter draws use the existing draw-list executor and its material predicates. A compacted
draw contains placements of one mesh level, material, handedness and batch, with that
level's actual vertex count. Geometry statistics include submitted scatter triangles in
the static population and attribute them to the retained model. Read back the indirect
counts and multiply in 64 bits. All camera passes draw ordinary geometry then scatter
within each phase, completing early draws before late draws.

## Raster geometry

What shadow casters draw from vertex and index buffers (each mesh's positions as
`CasterVertex` , its indices, and its local-light caster clusters' indices) lives in shared
geometry buffers that the scene suballocates, as Bevy packs meshes into slabs (`bevy_render`
b56fc29, `mesh/allocator.rs` over `slab_allocator.rs` ): slabs of one element layout each
(positions; `u32` indices, which mesh and cluster indices share), whose ranges the scene's
range allocator (`scene::ranges`, first fit over its free ranges, merged with their
neighbours) hands out in elements. An element is a whole number of 4-byte words, the copy
alignment, so any range is written and copied whole; a layout whose element is not would
take Bevy's slot, the fewest elements that are (`elements_per_slot`), as its unit. With
Bevy's defaults, a slab starts at 1 MiB or its first data, whichever is larger, and grows by
half again up to 512 MiB or the device's largest buffer, whichever is smaller; data that
fits no slab gets a new one, data of 256 MiB or more a slab of its own, and an emptied slab
is released. A slab grows by copying it in its own submission through the queue, as Bevy's
`reallocate_slab` and the ray source do; the only difference is that Bevy defers a frame's
allocations to one commit, where the scene places a model's ranges at its operation, as
every edit uploads at its call. A mesh names its slab and first element for each kind; its
indices stay its own, so a caster draw binds a slab's buffers only when they differ from the
last draw's and draws its index range offset by the first index of the indices it draws (the
mesh's own or its caster clusters'), with the mesh's first vertex as the base vertex; a
GPU-built cascade's casters pull a mesh's positions from its positions slab, which they bind
whole as storage through the slab's group (`shading::bind::caster_positions`), at the first
vertex their draw instance carries, and their indices from the ray source ([GPU draw
lists](../sgl3d-architecture.md#designs-that-span-stages)), so a positions slab stays within a storage binding
(`max_storage_buffer_binding_size`) as well as the device's largest buffer. A deforming
model takes no positions range: its instances' caster draws read their positions from the
ray source and their indices from the index slab, with base vertex zero. The draw instance
carries the base vertex, which a batch's instances share, as they share their geometry, and
which a masked caster, reading the ray source's vertex records by vertex index, subtracts,
as Bevy's `morph_vertex` subtracts `MeshUniform::first_vertex_index` (`mesh.wgsl`). Removing
or replacing a model frees its ranges for reuse; nothing creates a buffer per mesh, and a
steady stream of bounded geometry creates none once the slabs hold its peak. The camera's
and probes' pulled passes read vertices and indices from the ray source and bind no geometry
buffer, except the opaque depth prepass (`GeometryPass::Depth`), which binds its mesh's
12-byte positions slab at group 3 (`shading::bind::caster_positions`) for plain rigid
geometry just as a GPU-built cascade's casters do.

## Ray source

A [displaced instance](rays-and-culling.md#displaced-ray-positions) redirects
only its ray entry to a single mesh record and packed vertex block in the
existing geometry binding. Its indices still name the raster triangles,
including receiver exclusion. The material, UV sets and colours are unchanged.
The portable root names displaced inline triangles in the instance binding.
The hardware build reads the same packed positions. Neither adds bindings,
object fields, vertex formats, shaders, passes or history.

Each material, texture and model owns ranges of the ray buffers. A material owns
its record. On native devices with non-uniform texture and sampler binding arrays,
the three tracing passes bind the scene's existing colour and data views and
samplers at group 2, independently of traversal and binding tier. Observed
traces bind one storage texture at group 3 beside their outputs, keeping both
tiers within eight storage buffers. A bound image owns
only its header in the ray source. A zero level count marks the two chain words
as view indices. The registry releases the cached group when a bound slot
changes. Cone LOD and the map's own filters select the level and sampler for
`textureSampleLevel` (Bevy Solari b56fc29, Wicked Engine 2ff1d9e).
On WebGPU, without the features or limits, and for slots beyond capacity,
a texture owns level 0 in its image's format (RGBA8 texels or stored
blocks decoded texel by texel as in raster) and its mip chains for sRGB colour
filtered in linear light and for linear data. Both follow the texture's own
mip rules (a BC7 image's stored levels serve both). A hit samples at the
level of detail its ray's cone gives (`ray_cone`,
`ray_map_footprint`, `scene_sample_texture`, Akenine-Möller et al., Ray Tracing
Gems ch. 20, 2019). A dynamic GI
probe ray spreads by sqrt(4π / its probe's rays). A world reflection hit takes the
[receiver lobe's spread](surfaces-and-reflections.md#reflections). Zero width or
degenerate triangle UVs give level 0. Masked acceptance, including shadow rays,
always uses level 0.

For [ray emission](scene-content.md#ray-emission), the scene mip stage
writes one shared chain per changed source in the frame encoder before
dynamic GI and reflections. It uses the same area weights on linear RGB,
two packed half pairs per texel, down to 1×1. The existing emission image
word addresses this software image on both tiers and traversal paths.
Only traces with reachable HDR emitters specialise for their format, by
GI contribution and reflection reach. For a rectangular field use the
longer texel span of the equivalent square UV footprint for mip selection.
This keeps a one-row field filtered even when the shorter axis collapses.
There are no additional hit words, ray bindings or raster variants. Coalesce writes
within each frame. Only a finished attempt consumes a refresh. Keep no
chain or refresh binding without a contributing material and a consumer.
An active source alternating between two equally sized inputs reuses one
range and caches both refresh bindings. Evict a retired binding at unregister.
Release unused ranges before allocating replacements and return the range
and bindings on last detach or disable. The shared scene allocator keeps
its high-water capacity for all scene content. A chain exceeding the
device's remaining scene storage leaves the authored image in place.

A model owns its [packed vertices](#vertex-encoding), indices, optional portable
BVH and, for deforming models, influences and morph targets. Each deforming
instance owns its joint matrices,
morph weights and deformed vertices (`shading::deformation`), written when it is added
or replaced and freed for reuse when it is removed. A model's words arrive prepared
and addressed from zero ([Prepared
geometry](scene-content.md)). Placement sets each mesh's material record address and
rebases its vertex, index, section table and optional shader data and UV1 addresses.
A section's first index stays mesh-relative. A deforming model has no portable
BVH and its root stays zero after placement. Hardware builds each instance's
BLAS from its deformed positions and the model's indices, using the same mesh
records for hit decoding. The BVH builder rebases child and escape
addresses, and `scene::deformation` rebases the influence and morph target starts. No
model BVH is built on the thread that places it. Each BVH level is built as Wicked Engine
builds its acceleration structures, its TLAS to build fast and a static BLAS to trace fast
(4323a33c `wiScene.cpp` 487, `wiScene_Components.cpp` 1392): a model's, built once where it
is prepared, by the binned surface area heuristic (Wald 2007), a node of four or fewer a
leaf as Embree's Triangle4 builder makes one (Godot b130438's bundled Embree; practice), and
the instance BVHs, rebuilt on the render thread, by an equal-counts median split; a leaf
names at most four records (`SCENE_BVH_LEAF_PRIMITIVES`). Each interior node occupies
16 words aligned to 16 words. Group 1 binding 1 (`scene_source`) keeps
seven-word vertex alignment. Binding 2 (`scene_instances`) has its own
allocator and device binding limit. Word zero names the start of the
slot-indexed instance entries. Other ranges hold model and instance BVHs,
whose absolute word addresses reserve bit 31 for the leaf tag and zero for
an empty root. Only the portable and hybrid walks read those ranges.
The two roots in the source header and the model root in each entry
address binding 2. Mesh and hardware geometry tables stay in binding 1.
Each interior node stores quantized bounds and references
for up to four children and an escape link past its interior subtree. Leaves follow
the interior nodes and store the record count before the records (`scene::rays::bvh`). The walk
tests a box by the ray's reciprocal direction, made once a walk, as Wicked Engine's software
traversal and PBRT do (2ff1d9e `raytracingHF.hlsli` ; 4e §6.8.2): the interval's end is
widened so no rounding WGSL allows hides a box the exact slabs meet, and along an axis whose
direction is zero, of either sign, or below the least normal float, the box is tested by
where the ray lies instead of by a quotient. The instance and model walks share a
bounded stack of node references. On overflow the walk follows escape links through
the subtree, preserving hits. Above the model BVHs the
source is two-level, as DXR and Vulkan acceleration structures, Bevy's ray-traced scene and
Wicked Engine's hardware path are (Wald et al. 2003; Meister et al. 2021, §5.3.3). Each
instance has one entry in the instance list at its identity's index, holding what its object
record lacks (its model's ray words and its inverse pose), written when what it holds
changes (its pose, its model, that model's geometry or its hardware mesh mapping).
The scene writes a deforming instance's entry the same way. Both reflection
paths read the model and inverse pose of a raster receiver. Only the hardware
path traces deforming instances. Each such entry's unused BVH-root and padding
words carry optional snapshot addresses in binding 2 for the positions, normals
and tangents of the last built BLAS. The hardware predicate and hit decode read
that snapshot (falling back to the object record's current deformed slot when
no snapshot is held). The list is never
rebuilt for a frame, and a hit names the index raster names, whose object record holds its
pose, flags and material override. Two instance BVHs, static and moving, bound the
capture-visible instances of each kind that do not deform by their posed model bounds, on a
hardware-traced frame those the TLAS does not hold alone ([Hardware ray
tracing](../sgl3d-architecture.md#designs-that-span-stages)); a leaf names entries. A traversal walks the BVH of the
kind it wants, both for all, with the world-space ray, and at a leaf each instance's model
BVH with the ray in that model's space, the one acceptance predicate (visibility group,
alpha mode and transmission, rays passing ordinary blends and transmissive surfaces, side under the
ray's side policy, whether its material casts the directional shadow where the ray is a
directional light's shadow ray or dynamic GI visibility ray, cut-out texels, the receiver's
own triangle and an open end of the interval) deciding each candidate; nothing tests a kind
inside a traversal. Camera-origin rays reject single-sided back faces as raster does
(`SCENE_SIDES_AS_RASTER`); a dynamic GI probe ray and its visibility ray accept both sides,
as Wicked's DDGI trace culls none (`SCENE_SIDES_BOTH`), the visibility ray toward a
directional light also passing a material that casts no directional shadow
(`SCENE_SIDES_DIRECTIONAL_BOTH`); ray-traced shadow rays take `SCENE_SIDES_SHADOW` for local
lights and `SCENE_SIDES_DIRECTIONAL_BOTH` toward a directional light ([Ray-traced
shadows](../sgl3d-architecture.md#designs-that-span-stages)); the side policy is given beside the receiver. The
scene builds both BVHs on the CPU with the model BVHs' builder and node record, into ranges
of the ray instance buffer whose roots the source header names, each kept by its BVH and reallocated only when
it outgrows it: the moving BVH on every traced frame and the static one on the first traced
frame after a static edit or a change of the static instances it covers ([Portable
coverage](../sgl3d-architecture.md#designs-that-span-stages)), rebuilt rather than refitted, as Bevy and Wicked
rebuild their TLAS every frame and NVIDIA and AMD advise; a frame traces when world-space
reflections or the dynamic GI stage run. Nothing else is uploaded for unchanged content. The
entries and both BVHs are in the object records' space, so a ray from the G-buffer traverses
without a transform; a change of that space's origin (#17) is one scene operation that
rewrites every entry and rebuilds both BVHs, never a static edit per instance nor a rewrite
per frame. The hardware path ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages)) builds its
TLAS over the same entries. A rigid instance names its model's BLAS and a
deforming instance names its own. The entry index is the instance's custom
index. Its TLAS mask encodes mobility for every ray and separately for
directional visibility when any ray-eligible mesh can cast that shadow.
The hardware query selects the requested mobility within one of these
sets. Mixed models still require per-triangle casting decisions. The same
predicate judges hardware hits, so both paths share one list and one hit:
the instance index, original mesh index, triangle (its primitive index),
distance and barycentrics. Hardware geometries omit blended, transmissive
and empty meshes. Before testing a candidate or returning a committed
hit, the hardware query translates its compact geometry index through
the model's table of original mesh indices. An instance entry uses one
padding word for the table address, zero for identity order. Reserve one
word per mesh at the end of a multi-mesh model's range only on a device
with hardware ray data. Material edits update the table and the next
traced frame uses the matching BLAS. The portable BVH, receiver exclusion,
hit decoding and dynamic GI emitters keep the original mesh order.
A consumer may decode only the geometry of an accepted hit.
`shading::scene_rays` resolves distance, triangle identity,
material address and geometric facing once for both partial and full decodes.
Facing uses the traced triangle positions (including the retained ray snapshot
for a deferred deforming instance) and the inverse-transpose of the instance
pose to preserve authored sides under mirroring.
The full decode extends that geometry with the shading frame and interpolated
attributes. The hardware's own front-face flag is never read, since winding
conventions differ by backend. The predicate
takes a found candidate and the ray in the model's space and decides it (the receiver's own
triangle, visibility group, alpha mode, side from the triangle's object-space winding,
cut-out texels, the interval and its open end); the triangle solve that finds a candidate
belongs to the portable traversal alone, the hardware finding its own. The predicate, the
ray's validity test and the side policies (`SCENE_SIDES_*`) move out of the portable module
into a shared one, `scene_rays_predicate.wgsl` , which every trace module composes. The
validity test admits a ray only if every component is finite, its interval starts at or
after zero and ends at or after its start, and its direction is not zero; it tests
finiteness from the exponent bits, since a comparison with the largest finite value is one a
compiler under fast math (Metal's default) may fold away. Every scene ray goes through one
set of functions (`scene_trace_nearest`, `scene_trace_nearest_except_receiver` , which the
`All` reach of world-space reflections takes, `scene_segment_visible` and the moving-nearest
and static-visibility pair of the `Moving` reach) with one signature and one side policy per
ray. `shading::scene_rays` composes the shared ray kinds, observation
declarations and tracing functions once. The portable and hybrid roots
include `scene_rays_walk.wgsl` for BVH traversal. A complete TLAS omits
it, including its stack and root loads. Both hardware roots use
`scene_rays_hardware.wgsl` for the TLAS and re-traces and exactly one
query module, forced opaque or candidates. The hybrid root combines
the hardware result with the walk over the remaining instances.

## Program compilation

A shader module and pipeline compiled off the thread that renders lives in a `Compiled<T>`
slot (`view::compile`), and every one a frame's stages create does (AR-13). `T` is a stage's
program set: its modules, pipelines and the layouts made with them, with what the stage
makes once beside them from the device alone (constant buffers, lookup tables, samplers),
and it may be the stage's whole lazily made bundle, whose sized targets and bind groups the
stage adds where it encodes. Its closure takes a `Creator` , which lends the device and
creates its pipelines, and owns everything else it reads (layouts, source text, constants),
creates nothing sized by a view, and so runs on any thread. The slot is the one place that
chooses between creating in place (a frame), queuing a job (a planning pass,
`Renderer::compile` ) and joining a running one; the renderer owns the `Compiler` that holds
the pass's mode, its queued jobs, its count and its device, and lends it to every stage in
`FrameContext::compiler` . `Compiled::get` is the request where a stage encodes: a planning
pass that finds the set missing gets none, and the stage leaves its commands out. A set a
stage first uses the frame after (one that waits for the view's history) is asked for a
frame early, at least in a planning pass; a set a view returns to when what it shows changes
back (the reflection source completion it composes with once a planar reflector leaves it)
is asked for beside the one the frame uses. A stage whose result selects another stage's
programs (the ray-traced shadow mask and the contact shadow mask, which the lighting
pipeline is specialised by; the motion tiles' neighbourhood, which TAA's resolve reads)
keeps that result's targets outside its slot and hands it on in a planning pass as in a
frame, so the stages after it ask for what the frame would. A module shared by pipelines
that compile apart is a `SharedModule` , made by the first job that needs it; a cache keyed
by a variant (the geometry pipeline cache, the trace paths, the presentation passes, the
denoiser's chains) holds a slot for each key. One job per slot, shared by every request for
it: a planning pass counts a missing slot once however often it is asked for, hands its job
out once and again only after it was dropped, and a frame runs an unstarted job in place
and, on native, waits for a running one. A job is labelled with its stage's set
(`CompileJob::label`). A job that outlives its slot (the cache dropped the entry) compiles
for nothing and is no longer pending once it finishes. On native a job captures its
validation and internal errors in error scopes on its own thread, which wgpu keeps per
thread, and reports them through `Compilation::errors` under its label; a failed job leaves
its slot failed, which a planning pass counts as settled and a frame creates in place, so
drawing that variant reports as drawing always has. `sgl-post-fx` knows nothing of this: its
techniques ask a `PipelineCompiler` of its own for their pipelines (in place by default) and
report readiness as DiligentFX's asynchronous pipelines do, and SGL3D's adapter
(`view::post_fx`) implements it over a slot kept in the technique, so a context's, TAA's and
Crystal's pipelines are jobs like any other. FSR's are not (`sp-fidelity` creates them
inside the port: Shape). A probe capture's programs are slots too: the geometry cache's
variants it draws, and the prefilter's program set, one slot the renderer holds and every
capture shares. A bake and a refresh create what is missing in place, as a frame does;
`compile` 's planning capture (Shape) queues a live probe's, so its first refresh after the
jobs creates none ([D-90](../decisions.md)). The diagnostics frame probe creates
its programs in place. Observed ray variants and reductions use the same
compile jobs as other compute passes. A slot's closure creates its pipelines
only through the `Creator` it is
lent, and returns a `Creation` of its programs, which a closure that creates several
pipelines combines (`map`, `zip` , `array` , `all` ); what else it makes (modules, layouts,
buffers, samplers, and bind-group caches made from a pipeline's layout, inside `map` ) it
makes at once. A frame lends a creator that creates at once on either target, and so does a
job on native, where a `Creation` is the value itself. In the browser a job's creator starts
WebGPU's asynchronous creation (`sgl_webgpu::create_render_pipeline_async` and its compute
twin, D-75) inside validation and internal error scopes of its own, so `run` returns at once
and the browser compiles without stalling the page or its presentation; the slot settles
when the browser resolves the creation and the scopes, its job counted pending until then,
and a failure (the pipeline's, or a shader module's from the scopes) is reported in
`Compilation::errors` as on native. A frame that meets a job the browser is still compiling
cannot wait for it: it calls the closure again with a creator that creates at once, so a
slot's closure may run twice, and the job's late result is dropped. `sgl-post-fx` 's
`DescribePipeline` hands its descriptor to a sink, which SGL3D's adapter points at its
creator. The browser's device must come from `sgl_webgpu::instance` (D-89).

## Draw lists

Two builders turn a scene and a view into draws, and one executor issues them. The GPU
builder ([GPU draw lists](../sgl3d-architecture.md#designs-that-span-stages)) builds the camera's opaque and masked
list and each directional cascade's from the scene's candidates: each candidate culled and
its level chosen, then each of its sections culled and appended to its set's region of the
view's cluster list; one indirect draw per set and phase, whose instances are the sections
that passed, and for a cascade one more per opaque set, indexed, of its sections whose
triangles pair. The CPU builder walks the instances for the rest: the camera's blended
population, over the instances the scene indexes as holding a blended or transmissive mesh
or as faded by their material override (Scene records), sorted back to front, whose receiver
batches the receiver pass draws, not a second list; the local-light shadow faces, by their
caster clusters; a view's outline mask, over its selection's instances alone (Frame item
16); and a probe capture's faces and cascades, unculled. No view is built both ways. In
both, a view's population is a filter over instances by their flags (static, `visible` ,
`capture_visible` ) and over materials by the visibility mask and alpha mode, not a walk of
named collections; an outline mask's alone walks the game's selection, the one collection a
game names for it. The CPU builder culls each instance and selects its level of detail on
its own, by its deformed bounds and no level of detail for a deforming instance, and merges
its draws into instanced draws of equal geometry (model and mesh, or a deforming instance's
own, as that instance deforms it), material, pipeline variant, mobility and index range, as
Bevy batches its phases: capture and caster populations wherever they are, in bins ordered
by their model's first instance and mesh, so each instance's meshes keep their order;
blended ones only where adjacent in their sorted order. A GPU-built draw holds every visible
section of its set, whatever its mesh or mobility, in the order they passed. A batch names
its instances by index, its geometry by model and mesh, and its material by identity. Every
CPU-built list of a frame, or of a probe capture, appends its draw instances to one buffer,
which the renderer uploads once every list is built and before any pass draws, as Bevy
writes one batched instance buffer for every view; a GPU-built list's are written on the GPU
into the view's own cluster list, whose set region the executor binds as the draw-instance
buffer. Every geometry pass (G-buffer, lighting, shadow, capture, temporal composition)
draws from a draw list through the one executor, which binds a list's pipeline, material,
slabs or region and draw instances and issues its draws, direct or indirect; none walks the
scene. A pass may issue only the sets of a GPU-built list whose material a predicate holds
for: the temporal composition pass issues the camera's sets whose material's shading changes
in the frame (`Scene::shading_changes`). Draw statistics count draws and triangles by
mobility: a CPU-built draw holds one mobility and counts as it is built; a GPU-built view's
are counted on the GPU and read back without blocking, so `View::geometry_stats` describes
the most recent completed frame (none before one completes) and `diagnostic_draws` the
commands encoded.

## Geometry pipelines

Only material-outline geometry pipelines bind the outline data at group 3. The mesh
stream is vertex-readable. Ink and width are material data. Ordinary geometry pipelines
acquire no outline binding or variant. The camera executor issues the outlined sets from
its existing indirect lists. The outline keeps CCW raster fronts and rejects the
authored front under either pose winding. It uses the existing attachment-budget
selection and invariant placement for depth-equal replays. An attachment-limited outline
does not change the camera’s ordinary opaque pass selection.

One cache keyed by pass and by what the material and instance require (face culling; the
alpha mode: opaque, masked or blended; for pulled passes whether the instance deforms; and
which maps the material samples in the shader, `Variant::shader_sampled` , a bit a map
binding, which compiles the shader path in for those bindings alone
(`material_shader_sampled_maps`), so other materials and their other maps pay nothing for
it, [Material samplers](../sgl3d-architecture.md#designs-that-span-stages) ; and whether a map it samples takes the
second UV set and whether one takes a transform, `Variant::uv1` and `Variant::transformed` ,
each map's own bit read from its record,
[Material map coordinates](../sgl3d-architecture.md#designs-that-span-stages) ; and whether it samples an occlusion
map of its own or a specular or specular colour map, `Variant::occlusion_specular` , kept
for the passes that read them, whose pipelines alone are created from programs that compose
those maps' sampling provider, each map's own bit read from its record, so a material
without them draws with the programs and pipelines it always did,
[Binding tiers](../sgl3d-architecture.md#designs-that-span-stages) , [D-87](../decisions.md) ), not a field per
variant, and by the lit constants: whether the scene holds any local light, whether it
holds a rectangle light, whether it holds a spot light, whether it holds a decal, whether it
holds a cookied light and whether a material has an iridescent film, a sheen, a clearcoat
(including `may_coat` custom shaders), anisotropy or a non-unit environment scale, or diffuse
transmission, one value (`LitConstants`) that the world-space
reflection trace's and dynamic GI trace's pipelines are keyed by too, with whether a
material has an occlusion map of its own or a specular map
(`occlusion_specular_maps_enabled`), which only those traces read and the geometry
pipelines' keys leave out, so a scene without those maps traces what it did before them
([D-87](../decisions.md)). A transmissive material, whatever its alpha mode, takes the blended
pipelines (`Alpha::of`, from `SurfaceMaterial::blended` ), which discard a masked one's
cut-out texels by its material flag (an outline mask draws a masked one through the masked
casters, a blended one through the plain casters); a transmissive volume (thickness above 0)
culls its back faces whatever its side, as KHR_materials_volume says `doubleSided` does not
apply to a volume boundary. The blended passes are keyed by whether the scene holds a
transmissive material too, which compiles transmission and the masked discard in
(`transmission_enabled`) only while it does, so that blended surfaces pay nothing for them
otherwise, as the lit constants spare lit fragments a film. A masked material's pipelines
discard the texels it cuts out, so opaque ones keep early depth. The CPU and GPU draw
executors request the exact key when binding a direct or indirect draw, including a paired
shadow draw. As in Bevy’s keyed `SpecializedRenderPipelines` cache (9d12036), only a
requested key creates a pipeline. SGL3D creates it on first bind, or in the compile job a
planning pass queued for that bind ([Program compilation](shared-contracts.md)), and reuses it
across frames, views and probe captures. An indirect command needs its pipeline even when
GPU culling leaves it empty. The lit constants specialise the lit passes, world-space
reflection trace and dynamic GI trace, so a scene without local lights, rectangle lights,
spot lights, decals, cookies, films, sheens, clearcoats, anisotropy or diffuse transmission
pays nothing for their shading: they walk local lights (`local_lights_enabled`) only while
the scene holds one (skipping cluster lookup altogether when decals are also absent), shade
rectangles (`rect_lights_enabled`) only while the scene holds one, as Godot specialises its
clustered pass on `cluster_has_area_light` , evaluate spot lights (`spot_lights_enabled`)
only while it holds one, apply decals (`decals_enabled`) only while it holds one, sample spot
lights' cookies (`light_cookies_enabled`) only while it holds a cookied light, as Godot
specialises on `use_light_projector` , evaluate films (`films_enabled`), sheens
(`sheens_enabled`), clearcoats (`clearcoat_enabled`, including Extended clearcoat map
sampling) and anisotropy (`anisotropy_enabled`) only while a material has one, as Filament
compiles iridescence, sheen, clearcoat and anisotropy only into a material that has them, and
pass diffuse light through (`diffuse_transmission_enabled`: the transmitted lobe, its
back-side shadows and indirect light) only while a material does, as Bevy compiles it only
into a material that has it. A
change of the lit constants, the diagnostics layers or `transmission_enabled` keeps the
geometry pipelines of the current and the previous specialisation, so a constant that flips
back finds its pipelines cached, and drops those of any older one. The world-space
reflection and dynamic GI rendering trace caches likewise keep the current and previous
`LitConstants` , including every tracing program and (for reflections) reach compiled under them;
one retention helper in `view::pipelines` owns their two-slot policy. A pipeline that traces
(the world-space trace, the dynamic GI trace, the ray-traced shadow trace) is keyed by the
`view::TracePaths` program key too. The key selects portable tracing or
the prepared frame's hardware query and coverage independently of the
device's BLAS construction form. Each program compiles through a
`Compiled` slot and reuses its stage bindings. A candidate failure
selects the forced-opaque query with the same coverage before dispatch
([Hardware ray tracing](rays-and-culling.md#hardware-ray-tracing)). The world-space trace is keyed by its reach as well, a
pipeline constant (`world_reach_all`) choosing between `Moving` 's pair of functions and
`All` 's one. The lit shading library asks one function, `camera_shadow_mask` , for the
mask's visibility of a light at the camera's pixel, and two provider modules define it:
`shadow_mask.wgsl` , which reads the ray-traced shadow stage's mask and slot table at group
3 and which only the opaque stage's two-pass lighting pipeline composes, and
`shadow_mask_none.wgsl` , which reports no slot and which every other lit composition (the
fused pass, captures, blended surfaces, ray hits, the fog) composes; a program composes
exactly one, which the layout test's validation of every composed program holds. The
shadow-mask and contact-mask pipelines stay with their specialisation, since whether they
run follows the scene's lights. The cache is keyed by the material's shader too
(`PipelineKey::shader`): the pipelines of materials without one are created from SGL3D's
program set, and each shader a material names has its own (`view::pipelines::programs`), its
geometry program of each form and its caster program (`shading::programs`), each made when a
pipeline first needs it, with pipelines for the passes, alpha modes, culls and deformed
variants its materials need, all dropped once no material names it. A shader's masked
casters draw its shaded masked entries, which carry what its surface function's context
reads. A material with a shader keeps its `double_sided` as a volume too:
KHR_materials_volume's rule binds glTF's volumes, and a game's shader shades either side by
its context's `front` .

## Sizes

Render size up to antialiasing, scene size after it, output size at presentation. Defined once by the renderer.

## Scene colour

The composed frame is RGBA16F radiance, unbounded where it is written, so a texel holds
+infinity where radiance passed binary16's range on a backend that rounds overflow to
infinity. Every pass that reads it after composition, and the transmission copy before the
blended draws, reads it at most 65504 in each channel, a finite frame unchanged: TAA and FSR
clamp their input in their ports (sgl-post-fx DFX-46, FSR2's `PrepareRgb` ), and depth of
field, motion blur, post and the copy read it through `shading::scene_color` , the bound's
one owner; a filter or blur whose result is not finite, which an infinite or NaN texel makes
it, is taken again from bounded texels (`shading::scene_color_filter`, through which post
and depth of field's prefilter filter it; motion blur's gather). Composition reads its
inputs through the same owner: reflection source completion reads the lit colour and the
ambient light within it at most 65504, so an over-range lit, emissive or ambient value
composes as that bound, never as NaN through an occlusion share, infinity less infinity or a
fog transmittance of 0. The exposure meter counts an infinite luminance in its top bin. Two
readers deliberately take it unbounded: heat distortion, whose weight guard keeps infinity
from becoming NaN and whose result the readers after it bound, and the frame probe, which
classifies non-finite values. The contract bounds infinity only: a NaN texel is a defect of
the pass that wrote it, which no single value would correct.

## Device requests

`graphics_device::device_descriptor` combines the adapter's renderer limits
and features with supported FSR and texture compression features. It requests
supported ray queries only with an enabled experimental token supplied by the
game. The game still selects hardware tracing in settings.

A stage may specialize bounded local arithmetic and workgroup storage to
enabled `SHADER_F16` support where measured. Both precisions share one shader
algorithm, resource interfaces and history representation. Geometry, depth,
reprojection and unbounded radiance retain FP32 precision. A device without
the feature runs the FP32 program.

## Offline sample and resolve

`CaptureRequest` names an output frame, a nonzero sample count, a game time
and optionally a shutter duration starting there and a circular aperture.
Each callback receives a `CaptureSample` with zero-based index, seconds,
`count()`, `is_first()` and `is_last()`. A single sample is both first and last.
The game advances per-frame simulation before capture or on the first sample.
`view` owns deterministic subpixel and disk offsets, stratified shutter times,
and the stochastic lighting seed. A lens shift translates the eye parallel
to the sensor and shifts the projection back by the projected displacement
at focus. Visibility follows those rays, with base geometry and no previous
occlusion. The game keeps the shot's exposure, lighting configuration and GI
placements coherent across samples. A cut starts a new request.

The session's `Compiled` slot builds both full-screen pipelines on Basic and
Extended, native and WebGPU. Only the last sample records `GpuTiming` passes
(including `capture resolve`), keeping reflected views and large sample budgets
within the 128-pass timestamp window. The resolved texture is scene linear, before exposure, the
HDR effect and display processing. Optional async readback expands its half
floats to f32 without a transfer curve. Display export needs only its usual read.

## History

A stage owns its history, and every condition under which a stage or the renderer discards
history, weakens it, withholds jitter or disregards a motion vector is an entry of
[SGL3D temporal history](../sgl3d-history.md) : a rejection that is not listed there is a
defect. The receiver pass keeps none: the surface is rebuilt in every frame it runs; nor
does the transmission copy, made again in every frame that needs it, or the volume layers,
drawn again in every frame that needs them from that frame's geometry. A view issues one
reset: for `FrameInput::camera_cut` , for a `View::resize` that changed its targets, and for
a frame that does not follow its own last finished frame, which is its first, one of another
`Scene` , or one after a finished frame of the scene that did not render it. Content edits,
lighting changes and material animation restart no history: each history rejects what
changed by reprojection and clamping, as its upstream does (FSR takes a blended surface's
changing shading from the reactive and composition masks blended surfaces write, and an
opaque or masked surface's moving normal layers from the transparency and composition mask
the transparent stage marks over it, and TAA takes them from the same masks and the reach of
moving surfaces; an instance's change no motion vector describes, both from the footprints
the transparent stage marks where it stood and stands (the register's M-23); elsewhere at
rest TAA relaxes its rejection (the Frame's antialiasing item), so a change of lighting
alone converges there over tens of frames); the scene's change tracking rebuilds bindings
and instance motion and reports static edits to caches of static content ([Scene
content](scene-content.md)), nothing more. Camera history is the view's (S3D-4): the last
submitted camera's unjittered view and projection, from which the `ViewData` 's previous
matrices come, the jitter that frame applied, and its visibility mask, against which
antialiasing finds groups that appeared or departed; a stage reprojects through them, with
the jitter where it reprojects what was rasterized jittered, and keeps no camera of its own.
The frame's history carries the scene's render origin, its summed moves as a value ([Scene
content](scene-content.md)). Each holder of state retained in the render frame records the
origin that state is expressed in and, where the frame's differs, translates the state by
the difference and records the frame's origin with it: the view its camera history,
committed at `finish_frame` as that history is, as Filament keeps its antialiasing history
in the user's world across its origin snaps; a stage what it retains (a shadow face's light
and the poses of the moving casters it drew), committed as that state is. Repeating the step
is idempotent, so an abandoned frame, which commits nothing, translates nothing twice: the
next frame compares the same origins. What a stage keeps in screen space (colour, depth,
motion, confidence, the fog's volume) needs nothing, and nothing restarts; a reset records
the frame's origin with the new history. The dynamic GI stage's probe state is world-space
history about each probe's centre and takes no view reset: the stage keys it on the scene
identity and the lattice the volume it sees in prepare lies on, restarting when either
differs (a scroll keeps the probes that stay, clearing those that enter) and after frames in
which it did not run; the placement a frame scrolled to is committed with it. The ray-traced
shadow stage's history (its temporal mask pair, and the denoiser's moments and filter
history for the slots it denoises) is screen space, reset by the view's one reset, after a
frame in which the stage did not run and when `Settings::ray_traced_shadow_quality` changes;
a slot whose light changed restarts alone, through the slot table's restart bit, and a move
of the render origin touches none of it. The cull stage's history is the camera's depth pyramid, its own last executed
build, so it holds the last submitted frame's; the next frame's early phase
reads it through the camera history's previous matrices and jitter and the
object records' previous poses (`TwoPhase`), while a reset frame or one whose
last submitted frame built none runs `BuildOnly` (early frustum culling and a
single final pyramid build, skipping late culling and late depth). A committed
disabled frame releases the pyramid texture and its camera bind group while
retaining compiled pipelines; an abandoned disabled frame preserves the
committed pyramid. Directional shadow cascades keep per-layer committed
descriptions settled at `finish_frame` (`S-37`), clearing overwritten layers
immediately before redraw so abandoned writes cannot leak stale depth. A material's
shader parameter block and an instance's shader data of the last submitted frame are scene
history, committed at `finish_frame` and uploaded before the next frame; the last submitted
frame's time is view history, beside its camera (`HistoryFrame::previous_elapsed_seconds`),
this frame's after a reset. Particle state is scene history.
The 48-byte record keeps previous position and a final word for brightness
bits in ordinary pools. Every pool with the appearance uniform stores
immutable birth identity (seed plus emission index, wrapping at 32 bits)
instead, including colour-only, deterministic rotation and flipbook pools.
Their draw reconstructs brightness from that identity. Shared particle shading owns PCG and the optional 48-byte draw
uniform (group 2 binding 5). Simulation parameters and bursts stay 112 and
32 bytes. Prepare reads the committed dense list and writes the other list and indirect dispatch.
Only the matching finish swaps them and consumes each stepped pool’s bursts and advances its seed. A retry, including
a planning pass, always starts from committed state. Transparent owns visibility
for one view at a time. The pool lends the same scratch indices and indirect
draw arguments to successive views in encoder order, retaining no camera data.

Sprite records stay 64 bytes. Batch uniforms store soft distance and
stretch at bytes 20 and 24. Only velocity batches bind 16-byte velocity records
at group 1 binding 4, including retained masked footprints. Only soft sprite
colour binds read-only opaque depth at group 3 binding 0. Cache by live depth
identity and retire with targets.

**What a frame commits.** `render` commits nothing: the scene
records what the frame draws, and each view and stage what the frame would leave.
`finish_frame` commits those records, and nothing the game edited since. A frame rendered
and not finished, whether or not its commands were submitted, commits nothing. When it is
rendered again as the same frame (the same views, with the same stages in effect), each
view's next frame continues every history from its last finished frame: nothing restarts,
with two exceptions the register lists. FSR restarts (U-2), because AMD's context advances
when a dispatch is recorded and cannot be taken back; and the fog does not reproject for one
frame when field injection or the slice filter overwrote the volume a retry would
reproject (V-5). An unfinished render that differs in kind from the next is
covered more narrowly: a reset holds until a frame is finished, so after an unfinished reset
(a cut among them) the next frame resets too, whatever its `camera_cut` says (F-1); and a
stage that did not run in the unfinished render restarts on the next frame where that render
released its targets, as a finished frame without it would (F-4: the DiligentFX context,
Crystal's histories, Velvet and world-space rays release theirs; ambient occlusion, the
ray-traced shadows and FSR keep theirs and continue), and TAA and Crystal restart where that
render rebuilt their context because its TAA flag differed from the context's (F-5).
Otherwise an unfinished frame costs time: its shadow faces, acceleration-structure builds
and fresh probes are made again. State a stage advances in place on the GPU (the exposure's
adapted value, the dynamic GI probes) may be one submitted step ahead after it, which no
frame reads as a discontinuity. Whatever a stage keeps on the CPU to describe its GPU
history (its frame count, the half of each pair it wrote, slot assignments, seeds) it keeps
as the last finished frame left it (`view::history::Kept`), never as the last render did; a
stage whose pairs are indexed by the history's frame count or its kept run reads and writes
the same halves when a frame is rendered again.

## Settings

The renderer resolves requested settings into one effective configuration per frame. Stages
read only that, and report why a choice could not run. `RenderPreset` has `Low`, `Medium` and
`High` tiers, `High` by default. Each `Preset` choice follows its field's tier mapping before
capability and content resolution; explicit choices survive tier changes, scene-wide choices
(`dynamic_gi`, `anisotropic_filtering`) resolve against the primary view's tier, and at a
common output, device scale and FSR capability, inherited render dimensions never decrease as
the tier rises. `Settings::dynamic_gi`
(`DynamicGiQuality`: `Preset`, `Off`, `Low`, `High`, `Ultra`, `Preset` by default: `Low` on
`Low` and `Medium`, `High` on `High`) is the dynamic GI volume's
quality tier: the most rays a probe traces a frame, Wicked's 256 at High; the volume's
placement is content, and everything else about it is SGL3D's (S3D-6); it resolves to `Off`
when the scene has ray data disabled, reported by `Renderer::dynamic_gi_in_effect`
([Binding tiers](../sgl3d-architecture.md#designs-that-span-stages)). `Settings::hardware_ray_tracing` (`bool`,
`false` : off by default and in every preset, the game opts in, the owner's decision,
[D-28](../decisions.md) ) traces every scene ray through the device's acceleration structures
where it has ray queries, else through the portable BVHs; `Settings::ray_traced_shadows`
(`bool`, `false` : off by default and in every preset, as hardware ray tracing is,
[D-28](../decisions.md) ) gives the camera's opaque surfaces ray-traced shadows while hardware
ray tracing is in effect, reported by `Renderer::ray_traced_shadows_in_effect` , the maps
shadowing them without it ([D-30](../decisions.md)), and `Settings::ray_traced_shadow_quality`
(`RayTracedShadowQuality`: `Preset` , `Low` , `High` ; `Preset` by default, Low on
`RenderPreset::Low` and `RenderPreset::Medium`, High on `RenderPreset::High`) is how far the
denoiser filters them while they run, and nothing else, the owner's decision
([D-29](../decisions.md)): every slot's light in three filter steps at High and two at Low
([D-101](../decisions.md)); `Settings::world_space_reflections` (`WorldSpaceReflections`: `Off`
, `Moving` , `All` ; `Off` , and no preset turns it on) is what world-space rays fill the
screen-space method's misses with, `All` meant for the hardware path and allowed on the
portable one ([Reflections](../sgl3d-architecture.md#designs-that-span-stages)). `Renderer::ray_tracing_in_effect`
and `ray_tracing_error` report the hardware path as `antialiasing_in_effect` and `fsr_error`
report FSR ([Hardware ray tracing](../sgl3d-architecture.md#designs-that-span-stages),
[Ray-traced shadows](../sgl3d-architecture.md#designs-that-span-stages) ). `Settings::occlusion_culling` (a `bool` ,
off by default, as Bevy's `OcclusionCulling` is opt-in, until a net saving measured on the
consumer's routes records otherwise) runs the two-phase occlusion test between the opaque
stage's depth parts, in either form, with its pyramids, a cost that pays only where a frame
submits much hidden geometry, which the game knows: on Apple's tile-based GPUs, which
discard hidden fragments before shading them, #24's oracle found a saving in a large open
view and none on a walk or in a cave, and the real culling cost 0.2–0.5 ms a frame natively
on Metal on all three while saving 0.9–1.4 ms in Chrome over a large window seen from the
ground; off, the GPU-built views draw everything their frustums hold. Which views build
their lists on the GPU is SGL3D's ([GPU draw lists](../sgl3d-architecture.md#designs-that-span-stages)).
`Settings::volume_paths` (a `bool` , on by default and in every preset) allows the volume
layers: three depth passes over the meshes of the blended materials whose shader reads its
volume path, in frames whose blended list holds one, and three depth targets of the render
size, held from the first such frame until the setting is off; off, or on a device of the
Basic binding tier, reported by `Renderer::volume_paths_in_effect` , no layer is drawn or
allocated and `scene_volume_path` reports `VOLUME_NONE` , so those shaders take their own
fallback ([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages), [D-41](../decisions.md) ).

## Timing

Every pass belongs to its stage's timing group. The transparent stage's volume layers are
its `volume layers` group. A stage records a run of compute dispatches that no encoder
command divides through `view::compute_groups` : in a frame given a `GpuTiming` , a pass for
each turn of a timing group, since a pass takes its timestamps from its descriptor and
WebGPU writes none within a pass; in an untimed frame, one pass for the run
([D-184](../decisions.md)). Volumetric fog, Velvet, the dynamic GI update, ray-traced shadows
and world-space reflections' rays and denoise record so; ambient occlusion, one group, is
one pass in either. A timed frame therefore records more compute passes than the frame a
game ships.

## Diagnostics

Behind the `diagnostics` feature. Switches are `Settings::diagnostics` , resolved into the
effective configuration, never environment variables; observations return to the game, and
the library writes no files. Every layer writes to the GPU, creates buffers (with contents
or without; creating or growing a geometry slab or the ray source counts as a creation, and
its copy as a growth), prepares and places models and builds instance BVHs through
`counters` , a leaf module that counts them on the calling thread with the feature
(`diagnostics::counters`) and passes straight through without it;
`Scene::diagnostic_resources` and `View::diagnostic_draws` report the buffers content holds
(the candidates, chains and sets among them) and each view's draws as encoded; the hardware
path's BLAS builds, compactions and TLAS builds count through `counters` too, and
`diagnostic_resources` reports the BLASes it holds and their triangles: wgpu 30 reports no
acceleration structure's size. `geometry_stats_for_model` reads back each candidate's
visible sections under this feature. The `culling` layer makes both builders submit every
level-selected draw, the GPU's cull accepting every candidate and section.
`View::diagnostic_view_times` reports the CPU time each camera and cascade list took to
build and to record.

`Diagnostics::dynamic_gi` adds primary (including fixed rays) and visibility
work to each cascade's `Renderer::take_dynamic_gi_reports` alongside allocation,
hits, convergence and changes. `Diagnostics::ray_tracing` observes all three
stages, with `Renderer::take_ray_reports` returning world reflection and traced
shadow work separately, summed across observed views of a frame. A missing
pass has no record. Both queues number by finished renderer frames and map
only submitted copies, without waiting. Each holds at most eight frames.
A full queue counts skipped submitted observations in its next report.
An abandoned render or planning pass counts nothing.

A logical ray is one valid scene trace (including a moving reflection's
static visibility test and each coplanar probe continuation). Count actual
query starts, the maximum per ray, retries, rejected committed hits, masked
triangle candidates examined and confirmed, and hardware step exhaustion.
Separately count portable queries actually entered, node visits, the maximum
per walk and exhausted walks (including invalid links). A TLAS-only program
never walks. A hybrid visibility hit can finish before the walk. The shared
shading code records these events only under `ray_observation_enabled`.
The same trace, acceptance predicate, budgets, coverage and specialisation
run either way. Observed entry points store workgroup totals. Each stage
reduces them outside its timed trace. Time production with observation off.

### Ocean inputs

An ocean slot provides `shader_vertex_N(ctx, point, spacing)` and
`shader_input_N(point, spacing)` returning `OceanSample`. Point is a
rest position in render space, spacing the mesh sampling interval in
metres (zero for pixel sampling). Displacement is XYZ in metres, slope
is the rest-coordinate XZ height derivative. The world normal is the unit
cross product of displaced Z and X tangents, up at collapsed or inverted
folds and when disabled. Folding is positive horizontal compression
and foam is optional coverage. Each surface uses one read-only storage
binding, with another in vertices for motion. The field is private and
cannot alias an output texture.

## Shader contract

`shading/shader_contract.wgsl` declares what a game's module (`Scene::add_shader`) takes and
returns: `MaterialVertex` (position, normal, tangent, UV, colour, the mesh's per-vertex
`shader_data` , and `custom` , which the vertex function passes the surface function
interpolated; `varying` , WGSL reserves), `VertexContext` (the pose, the instance's data,
the time, the phase within the hour material animation repeats over, and whether the
evaluation is the last submitted frame's), `MaterialSurface` (base colour with coverage in
its alpha, emission, metallic, perceptual roughness, the mapped world normal, occlusion,
specular, clearcoat and its roughness, transmission, thickness, attenuation, IOR and
dispersion) and `SurfaceContext` (position, geometry normal, view (`pbr_view`), UV, colour,
`custom` , the instance's data, the pose and its axis scales, time, phase, front, pixel,
view depth, world position derivatives, and the view's primary directional light `sun_dir`
and `sun_color` from `Frame::primary_sun` (`D-246`)). Before calling the surface function, raster provides
`position_dx` and `position_dy` (world position derivatives under the view
mip bias) and `world_pixel_size` (the larger of their lengths), safe to read
in divergent branches. `sgl_filter_roughness(roughness, normal_variance)`
applies the same GGX alpha-squared variance as `pbr_filtered_roughness`.
The module defines `struct ShaderParams` , a uniform block of at most
`SHADER_PARAMS_MAX_BYTES` (4096),
`fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex`
and
`fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface`
, and from `material_surface` may call the scene depth functions (`scene_depth_available`,
`scene_depth` , `scene_depth_behind` , and `scene_volume_path` , which returns a
`VolumePath` : its `length` and its `bound` , one of the `VOLUME_*` constants the contract
declares), and `SCENE_DEPTH_FAR` , what they return at the sky, and `projected_view_depth`
from `shading/view_depth.wgsl` , which the HDR effect contract shares. Both contracts also
expose [registered shader inputs](#registered-shader-inputs) when declared. A program composes exactly one shader provider,
`shader_default.wgsl` (functions that return their argument) with `shader_inputs_none.wgsl`
(a zero parameter block and zero instance data, no binding, and a `Fragment` without a
game's interpolants), or the game's module, last, after `shader_inputs_bound.wgsl` (group
2's two parameter blocks and group 1's instance shader data, and a `Fragment` that carries
`custom` and the instance's data), and exactly one scene depth provider,
`shader_scene_depth.wgsl` for a game's shader's blended draws on the Extended tier and
`shader_scene_depth_none.wgsl` for every other. `shading::programs` composes the geometry
program of each `GeometryForm` (plain; the opaque stage's camera lighting's with what it
binds at group 3, the optional shadow mask, contact mask or caustics lookup; a game's shader's blended
draws', with scene depth) and the caster program, for `view::pipelines` and `add_shader` 's
validation alike. Validation includes the caustics declarations with the
contact mask, reserving the names of both providers. `add_shader` (`shading::shader::validate`) records whether
`material_surface` reaches `scene_volume_path` , itself or through a function it calls (the
shader reads its volume path, which draws its materials' meshes into the volume layers),
whether any function reads `time` or `phase`, and whether `material_surface` (itself or
through a helper) reads `SurfaceContext::sun_dir` or `SurfaceContext::sun_color`
(`Shader::reads_sun`, for temporal composition and masked shadow-cache invalidation), and
refuses a module with the typed `ShaderError` and adds nothing: a directive; a name SGL3D's
programs on either binding tier declare, or a WGSL predeclared type, enumerant or built-in
function, which a module-scope declaration would replace in SGL3D's calls (naga resolves the
module's own names first); a parse or type error against the contract alone; a module-scope
variable, binding, override or entry point; a missing or mis-signed function or
`ShaderParams` ; `discard` ; a scene depth function reached from `material_vertex` (scene
depth is the surface function's, and its binding the blended draws' fragment stage's alone);
a derivative, or a call of a function that takes one, within control flow or after a
`return` within it (`shading::shader::derivatives`: WGSL allows derivatives only in uniform
control flow and browsers refuse a program that may take one elsewhere, where naga accepts
it, so a conservative form of the rule that needs no uniformity analysis); a loop that is
not counted, or a function one call of which makes more than `SHADER_LOOP_BUDGET` (256)
iterations (AR-12); parameters over the limit; or any program of the device's tier that
naga, with the validation flags wgpu creates modules with and only the capabilities SGL3D's
programs need, rejects, so a pipeline later created from an accepted module cannot fail WGSL
validation (the programs with the occlusion and specular maps' fallback provider: their
sampling provider differs only in function bodies that name SGL3D's own declarations, all
reserved, and the layout tests validate it with a game's module).
`Scene::shader_parameters_layout` returns naga's layout of `ShaderParams` for the game's
Rust mirror ([Programmable surfaces](../sgl3d-architecture.md#designs-that-span-stages)).

### Registered shader inputs

`ShaderSource::with_resources` declares an ordered list of scene handles shared by
the materials of one shader, the batches of one glow shader or one HDR effect.
Register a single-sampled float 2D, array or 3D texture, or a read-only storage
array of float4s. Order writes before rendering and report in-place writes.
`shading` validates the module against isolated accessor signatures and
then its actual programs. `shader_input_N` reads the current element in
the surface or effect. `shader_vertex_N` takes the vertex context first
and selects its frame. Texture loads use clamped integer coordinates at
mip zero and buffer loads use clamped indices. [Ocean inputs](#ocean-inputs)
use filtered periodic world-space sampling. No user bindings or write access. Reject stale, conflicting,
unused or incompatible inputs and over-budget layouts before drawing.
A game-owned view output, view composite or retained temporal composition mask
must not alias a texture read by any view's material,
vertex history, textured fog field, submitted glow shader or HDR effect. Reject
that frame before encoding.
Compilation releases its unsubmitted snapshot without changing history.

Material shaders and effects specialise group 1. Geometry needs object records in
both stages but the source and shader data only at vertices, and no ray
instances. Reserve the largest pass-specific group 3 and the full tier's
map table. Bind prior handles for vertex reads alone. HDR uses a separate
group 1 after its unchanged frame inputs. Cache recurring current and previous
binding combinations across independently alternating fields. Grow on
demand up to 16 groups per program, evicting the least recently selected.
Release groups on resource removal, last use or scene buffer replacement.
Fog injection follows the same limit per view. The scene can evict
retired texture identities even in an idle view. Disabling fields or
dropping a view releases its groups.
Only effects with active caches need retirement at frame finish.
`DiagnosticTarget::TemporalComposition` exposes the local R8 history
rejection mask when present. Geometry
and HDR pipelines use their existing compile slots and pass order.

### Water surface

The registered storage buffer holds one float4 per cell in increasing local
X then Z, at cell centres. X is height in metres, Y and Z the negative
slopes (insert 1 between them and normalise for the up normal), W optional
crest foam or zero. Clamp height to the authored displacement bound. The
game includes this in its material bound. Asynchronous probes copy the
nearest cell from the last finished step into caller-owned readback storage
and report its accumulated simulation time. Completion follows submission
and GPU progress, possibly several display frames later.

`Scene::water_shore` exposes the same grid as an optional R32Float texture.
Read X at integer cell coordinates in metres to the nearest solid centre,
zero on solids and the field diagonal when no cell is solid.
`sgl_water_wave` combines a local sample, vertical sea height and negative
slopes, edge distance in cells and shore distance in metres. Raster and
waterline share it. Use one cell-centred grid continued across the basin,
diagonal from +X to +Z. Without a field use the ocean tile grid at the
basin minimum. With neither, the surface is level.

### Focused directional light

A caustics source reads the water surface encoding above, also accepted
in mip zero of a registered 2D texture. Output alias and lifetime rules
apply to this read too. Only the receiving material specialises camera
lighting group 3 with a uniform and one filtered 3D texture, alongside
the optional shadow mask. This fits the existing Basic reservation of
two sampled textures for group 3. No light, vertex or G-buffer record grows.

### Water paths

At a nearer receiver only, receiver A distinguishes the participating
boundary (+1 entry, −1 exit, zero otherwise). Waterline owns the eye-to-hit
partition for reflection and transparency, including the clipped interval.
Each active view owns its HDR snapshot, RG32Float entry and exit depths
along the view axis (zero for dry pixels), bindings and, with temporal
AA, a pair of path classifications. A negative exit encodes total internal
reflection. Fragments past its absolute depth are discarded, and heat
distortion rejects coverage behind a reflecting interface and taps across
it. Wet transparent shaders bind the interval as a read-only storage texture
and the basin as a uniform in group 0, leaving the Basic tier's sixteenth
sampled texture available for a game shader. Dry shaders keep the ordinary
frame layout and fog provider. No private view is bound to probe captures.

## Glow shader contract

A glow shader defines `struct GlowParams` in uniform layout up to
`SHADER_PARAMS_MAX_BYTES` and `fn glow_fragment(color: vec4f, ctx: GlowContext,
params: GlowParams) -> vec4f`. `color` is interpolated straight linear radiance and
alpha after the built-in profile. The result is straight linear radiance and
coverage before soft intersection, fog and blending. Replace non-finite channels
with zero and clamp returned RGB to 0 through `SCENE_COLOR_MAX` and alpha to 0
through 1. Built-in blended glow and displaced-reflector depth use finite
profile coverage clamped to 0 through 1 before soft fade, treating non-finite
coverage as zero. Built-in additive intensity remains unbounded.

`GlowContext` provides interpolated `uv: vec2f`, target-space `pixel: vec2f`, view
depth in metres `view_depth: f32`, and `time: f32` and `phase: f32` as for
materials. Only current fragment inputs are available through registered
`shader_input_N` accessors. No vertex displacement, previous inputs, material
evaluation or scene-depth functions are provided.

The shared shader validator enforces isolated declarations, reserved names,
signatures, uniform layout, derivative rules, the counted-loop budget and complete
dry and wet programs before registration. Game code cannot discard. Transparent
owns coverage rejection. The program uses unlit group 0, soft-effect depth and
exposure in group 1, batch parameters in group 2 and optional registered inputs in
group 3. Validate the complete layout against the applicable tier. The
displaced-reflector depth entry uses the same coverage provider without binding the
writable depth attachment as an input.

## Sky layer contract

Define `struct SkyLayerParams` (uniform layout, at most 96 bytes) and
`fn sky_layer(base_sky: vec3f, ctx: SkyLayerContext, params: SkyLayerParams) -> vec3f`.
The shader contract's isolated validation, reserved names and counted-loop
budget apply. No globals, textures, derivatives or discard. Validate both
complete programs at registration. The context supplies unit world
`ray_dir`, `sun_dir` toward directional slot zero (+Y when off; above-atmosphere,
independent of `SurfaceContext`/`EffectContext`'s active-light `primary_sun` in `D-246`), and
`time` and `phase` as for materials. Both programs share the view's optional
group 1 (clock and sun, parameter block) and one shading provider. Replace
non-finite channels with zero and clamp linear RGB to 0..65504.

## HDR effect contract

`shading/hdr_effect_contract.wgsl` declares what a game's HDR effect
(`Scene::add_hdr_effect`) takes: `EffectContext` (the pixel's `uv` over the frame, `pixel`
and the frame's `size` in scene-size pixels, its `view_depth` and its `distance` along the
view ray in metres to the surface, the Surface contract's depth, `SCENE_DEPTH_FAR` at the
sky, the ray's unit direction `ray` and the `eye` in the render frame, the frame's
`exposure` multiplier, `time` and `phase` , as the shader contract's, and the view's primary
directional light `sun_dir` and `sun_color`, copied from the view's prepared
`Frame::primary_sun` into `HdrEffectFrame::primary_sun` (`D-246`)), and the functions it
may call, `effect_color` , `effect_view_depth` , `effect_distance` , `effect_normal` and
`effect_mask` at a `uv` , which SGL3D
maps to the antialiased frame (bilinear over texels within `SCENE_COLOR_MAX` , clamped to
its edge) and to the same clamped render-size texel under `uv` (unfiltered, shared by
`effect_render_texel`) across surface depth, opaque depth, opaque normals, receiver normals
and motion, so an effect needs no render scale under FSR. Depth becomes view depth through
`projected_view_depth` (`shading/view_depth.wgsl`, any projection), the one owner with
`SCENE_DEPTH_FAR` that the shader contract shares; a distance is the view depth over the ray's
cosine with the view axis, from the eye under a perspective projection and from the camera's
plane under an orthographic one. `effect_normal(uv)` returns the world-space unit normal of the
surface (a nearer blended reflection receiver's traced-lobe normal via `gbuffer_under_receiver`
and `gbuffer_receiver_lobe`, else the opaque or alpha-masked surface's mapped base normal via
`gbuffer_base_normal`, or shaded-side geometry normal for unlit surfaces) and `effect_mask(uv)`
returns the surface instance's 8-bit game mask (`0..=255`) decoded from `MOTION.a`
(`D-247`); both check reversed-Z surface depth `<= 0` before decoding normals and return zero
(`vec3<f32>(0.0)` / `0u`) at the sky or on a masked sprite (`MOTION_MASKED_SPRITE_PAYLOAD = 256`).
HDR effect group 0 (`shading::hdr_effect::frame_entries`) binds 2 uniform buffers, 1 sampler
and 7 sampled textures (antialiased colour, surface depth, exposure, opaque normals, opaque
depth, receiver normals and motion), leaving 9 game texture slots on the 16-texture Basic floor
and 41 on the 48-texture Extended threshold. The module defines `struct EffectParams` , a uniform block of at most
`HDR_EFFECT_PARAMS_MAX_BYTES` (256, which `FrameInput::hdr_effect` carries by value), and
`fn hdr_effect(color: vec3<f32>, ctx: EffectContext, params: EffectParams) -> vec3<f32>` :
`color` and the result are linear scene-referred RGB before exposure, in the lights' units,
the result bounded to 0..`SCENE_COLOR_MAX` with a channel that is negative or not finite
read as 0, so nothing after it spreads one. The program is `shading/hdr_effect_pass.wgsl` 's
pass with the game's module composed last (`shading::hdr_effect::program`), one for both
binding tiers. `add_hdr_effect` refuses a module with the typed `ShaderError` and adds
nothing on the shader contract's grounds that apply (a directive, a taken name, a parse or
type error against the contract alone, a module-scope variable, binding, override or entry
point, a missing or mis-signed function or `EffectParams` , `discard` , a derivative outside
uniform control flow, a loop that is not counted or a call over `SHADER_LOOP_BUDGET`
(AR-12), parameters over the limit, or a program naga rejects), through the one validator
the shader contract's modules take (`shading::shader::validate`, a `Contract` each).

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

### Ray emission shader

Define `RayEmissionParams` under the material parameter size and layout
rules and `ray_emission(uv: vec2<f32>, ctx: RayEmissionContext, params:
RayEmissionParams) -> vec3<f32>`. UV is the texel centre. Context supplies
primary time and phase. The counted shader loop budget applies. Non-finite
components become zero and finite components saturate to [0, 65504].
