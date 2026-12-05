# SGL3D rendering

SGL3D (`sgl-3d`) is SGL's Rust/wgpu 3D renderer, extracted from Hyperdrive
([D-12](decisions.md)) and imported by games as an ordinary library. Native
and the browser (WASM + WebGPU) are both first-class targets, each in its own
right: each supports everything its platform can do. Native takes every
feature the device supports and is never held back for the web; the web takes
every feature WebGPU supports, and a fallback or nothing only for what the
web platform cannot run ([D-20](decisions.md), [D-27](decisions.md),
[D-48](decisions.md)).
Games keep composition and art direction; it is not an engine. It aims for a
modern-looking, fast game, not equivalence to a reference
([D-14](decisions.md)).

This spec owns the consumer contract, the rendering rules and the roadmap.
[SGL3D architecture](sgl3d-architecture.md) owns the shape of the code,
[Architecture](architecture.md) the package boundaries, the
[package README](../crates/sgl-3d/README.md) API usage and data formats, and
[`crates/sgl-3d/docs/`](../crates/sgl-3d/docs/README.md) the features and
settings SGL3D has today.

## Requirements

1. **S3D-1 — Game ownership.** The game owns its executable, window/event loop,
   input, simulation, networking, camera policy, interpolation, world and asset
   selection, UI, settings storage, process layout, and its threads and job
   scheduling: SGL3D starts no thread, and its work that can leave the render
   thread (loading content, preparing a model's geometry or an irradiance
   region) is a pure step the game runs where it chooses ([architecture](sgl3d-architecture.md#scene-content)). SGL3D consumes ordinary
   Rust render data on a caller-owned wgpu device and queue: native (Metal,
   Vulkan, DX12) or the browser's WebGPU, requested with the adapter's limits
   (`graphics_device::limits`). The device must offer WebGPU's core feature
   level at its default limits (`wgpu::Limits::default()`, which wgpu sets
   to WebGPU's: 16 sampled textures, eight storage buffers and four storage
   textures per shader stage among them): compute shaders, indirect
   dispatch and draw (`DownlevelFlags::INDIRECT_EXECUTION`, which the
   dynamic GI volume's dispatches and the GPU draw lists use), storage
   buffers in vertex and fragment stages and cube-array textures. That
   rules out WebGPU's compatibility mode, which lacks those storage buffers
   and cube arrays, and wgpu's GL and GLES backend: WebGL2 lacks compute,
   and native GL is not a target. WebGPU offers more than its defaults when
   the adapter's limits are requested
   ([package README](../crates/sgl-3d/README.md#browser-wasm--webgpu)).
   Above that floor a device takes one of two binding tiers by its
   `max_sampled_textures_per_shader_stage`
   ([Binding tiers](sgl3d-architecture.md#designs-that-span-stages)):
   Basic below 48, where a few bindings fall back as their features state,
   and Extended at 48 or more, Dawn's upper tier, with every binding;
   `Renderer::binding_tier` reports it, and [D-31](decisions.md) records
   which devices offer which. Mobile GPUs are not targeted and not
   excluded: they take a tier by the same limit. There is no downlevel
   path, and anything a device may lack beyond that is
   optional under S3D-6 (`graphics_device::features` lists what SGL3D uses
   where the adapter has it). Portable spatial upscaling is an opt-in
   post-stage feature on both native and WebGPU devices: scene resolution
   controls its input size, and `Settings::upscaling` controls whether it
   reconstructs that scene to output size, sharpened as
   `Settings::sharpening` chooses. It adds no temporal
   history and does not replace FSR; the default remains linear
   presentation. Its placement and transfer-space owner are defined by the
   [post stage](sgl3d-architecture.md#frame). What the browser cannot do is an input, not a
   platform fork: the game passes bytes rather than paths and the frame
   time rather than a clock, and a readback is awaited, with a blocking
   wrapper natively. SGL3D must not depend on a game crate, or require
   winit, input handling, an editor, an entity system, a gameplay language or
   an application host: it stays usable on its own
   ([D-47](decisions.md)).
2. **S3D-2 — Reusable content.** The renderer accepts caller-supplied meshes,
   materials, instances, environment maps, lights, decals and atmosphere
   inputs, and
   never identifies a game's content by a hardcoded name or path. The glTF
   loader refuses a file that requires an extension SGL3D does not support
   and reports other unsupported visible features with the asset path
   rather than silently returning a partial model; what a file uses without
   requiring it and SGL3D does not render is left out, as glTF lets a
   loader do, and listed with the asset (`Asset::ignored`); file and embedded-byte imports share
   one decoder, which decodes each image a sampled map uses that the game
   does not supply, and never reads one it does or one no sampled map uses.
   In the browser, `asset::load_slice_in_browser` is that decoder with its
   image step specialised: each such image passes the same checks, then
   the browser decodes it off the page's thread without premultiplying its
   alpha or applying its colour profile, and it stays the browser's
   (`Image::Browser`), copied into its texture on the GPU; one the browser
   cannot decode, or whose EXIF orientation the browser would apply, is
   decoded as natively. Its texels equal the native decoder's for PNG; for
   JPEG they differ by at most 6 levels where its chroma is whole, as two
   decoders ITU-T T.83 allows may, and where its chroma is subsampled also
   by how each decoder upsamples it, which JPEG leaves to the decoder.
   A primitive's TRIANGLE_STRIP or TRIANGLE_FAN indices (at least three)
   become the triangle list glTF 2.0 3.7.2.1 defines once at import, after
   the decoded budget is charged for that list, with triangles that repeat
   an index left out; point and line primitives fail the load.
   The integer vertex attributes and morph displacements
   `KHR_mesh_quantization` allows become floats in one step where their
   accessors are read, by the extension's int-to-float equations
   (unnormalized integers keep their values); the dequantisation it puts in
   a node's transform, a skin's inverse bind matrices or a map's
   `KHR_texture_transform` applies where those already apply, once, and bounds come from the decoded vertices, never
   from an accessor's `min` and `max`.
   `EXT_meshopt_compression` and `KHR_meshopt_compression` buffer views
   decode once at import, below every accessor reader, by a port of
   meshoptimizer's decoders: all three modes and every filter each
   extension defines, with KHR's version 1 attribute stream. A buffer only
   compressed views reference, such as a fallback buffer, is never read:
   its views decode into bytes charged to the decoded budget before they
   are allocated. A stream that does not decode to exactly its view's
   `byteLength`, or breaks its extension's rules, fails the load naming
   the view. A file using neither extension reads its buffers as before.
   A file's `KHR_lights_punctual` lights load as CPU data (`Asset::lights`):
   each light it defines, as authored, and each node of the loaded scene
   that places one, with the node's world transform at the scene's authored
   pose. Two nodes may place one definition. `PunctualLight::place` is the
   one conversion into SGL3D's lights. Candela stays candela and lux stays
   lux, and colour is linear RGB. The light shines down its node's local -Z
   axis as the transform carries it, and its position is the transform's
   translation. Scale changes neither range, intensity nor cone. A missing
   range becomes 4096 m. Cone angles carry over, with π/2 held just below
   it. A punctual light has no size. Loading installs nothing: the game adds
   local lights to its `Scene` and chooses which directional lights fill
   `FrameInput::directional_lights`, and SGL3D never chooses between
   authored suns.
   A file's `EXT_mesh_gpu_instancing` nodes load as shared geometry and
   placements (`Asset::instanced`): each glTF mesh an instanced node of the
   loaded scene uses, once, in its own space, and for each such node its
   instances' transforms, the node's world transform at the scene's
   authored pose times the instance's translation, rotation and scale,
   composed once at import. Geometry is never copied per instance or per
   node. `Scene::add_asset` prepares each as its own model
   (`AssetIds::instanced`), and loading installs nothing: the game adds an
   instance per transform it wants, so the scene's batching, culling,
   levels of detail, shadows and rays treat them as any instances. A
   mirrored instance keeps its geometry, and its pose mirrors it. Accessor
   types, counts and quaternions follow the extension, normalized
   rotations dequantised in the one accessor step. An instanced node that
   is skinned or morphed fails the load when the file requires the
   extension, and otherwise loads as an ordinary node, listed in
   `Asset::ignored`.
   Invalid primitive/morph accessor references, animation target nodes or
   paths, and image source variants fail the load with an error naming the
   element before document readers run. Each image has exactly one URI or
   buffer view; a buffer-view image requires a MIME type.
   Referenced buffers and decoded images accept base64 data URIs or
   percent-decoded relative regular files beneath the glTF's directory,
   never schemes, absolute paths, parent segments or symlinks. External
   buffers must match their declared `byteLength`; GLB BIN alignment padding
   remains valid. The document, imported buffers and encoded image bytes
   share a bounded source-read budget (default 4 GiB native, 1 GiB browser),
   checked before allocation; decoded scene data and sampled or supplied
   images share a separate decoded budget with the same default. Explicit
   `LoadBudget` source/decoded caps must each be nonzero and at most the
   target's `isize::MAX`; invalid policies fail rather than clamp. Charges
   use checked arithmetic and reject expansion beyond the remaining cap.
   KTX2 import accepts the same policy. Raising a cap does not change image
   dimensions or device resource limits, or promise available memory.
   Image headers are checked before pixel
   decoding: each side is at most 16384 and the retained RGBA8 bytes are
   charged, with decoder allocation limits set to the available budget. KTX2
   BC7, ETC2 RGBA8 and ASTC 4×4 chains reject malformed data format descriptor blocks with an error
   before parsing, and validate dimensions, mip count and total decoded level bytes
   before expansion. Decoded output length is capped at each expected level
   size plus one sentinel; advertised windows never allocate history, and
   regenerated literals and sequences are bounded by the format's 128 KiB
   block maximum before growth. A decoded level must match its expected size.
   ETC2/ASTC images can omit their decoded companion for raster-only material
   use. Material uploads into a ray-enabled scene and decal uploads require a
   caller-prepared RGBA8 level-zero companion of matching dimensions and
   reject a missing one before retained mutation. The caller
   exports that companion from the decoded compressed image when matching
   raster texels is required. SGL3D validates the structure and byte budget,
   not semantic equality with compressed blocks; it performs no ASTC/ETC2
   runtime decode. Native BC7 ray storage remains compressed. Chunk fetching,
   export recipes and worker preparation remain game-owned.
   Budgets count decoded bytes, with bounded decoder working buffers and
   allocator capacity additional; they are not peak-memory limits.
   Explicit node selection preserves ancestor transforms and rejects an
   empty selection. Node traversal must not grow the call stack with
   hierarchy depth: valid trees within the asset load budget have no depth
   limit. Mesh nodes are visited depth-first, with scene roots and children
   in declared order; batching preserves that order within each batch.
   Every sparse accessor read by a load must have
   strictly increasing indices below its element count, as
   [glTF 2.0 3.6.2.3](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#sparse-accessors)
   requires; invalid indices fail with an error naming the accessor.
   Imported and procedural skin influences must have finite nonnegative
   weights whose f32 sum is finite and positive before normalization.
   Games keep authored sources, export recipes and gameplay RON.
   Scene input validation rejects non-finite material `normal_scale`,
   `coat_normal_scale` and `bump_scale` with `InvalidMaterialFactors`,
   non-finite lightmap `uv_scale_offset` with `InvalidLightmap`, and baked
   ambient-cube channels outside finite `0..=65504` with `InvalidIrradiance`.
   Rejected setters retain the previous content; finite signed scales and
   chart offsets remain valid.
   A game's material shaders (`Scene::add_shader`: WGSL vertex and surface
   functions SGL3D composes into its own programs) are its content, never
   SGL3D's built-in look: SGL3D ships no water, wind or glass equations,
   which live with the game and the examples. They are shading content, not
   gameplay logic, which stays the game's. So is a game's HDR effect
   (`Scene::add_hdr_effect`: a WGSL function SGL3D runs over each view's
   resolved HDR frame, an underwater colour shift): the game supplies it
   and its parameters, SGL3D owns its pass, inputs, target and place.
   Selection policy is the game's too: which instances a view outlines,
   when, its width and colours (`Scene::add_selection`,
   `FrameInput::outline`); SGL3D owns how the outline is drawn.
3. **S3D-3 — Coordinates and state.** The boundary uses metres, +Y up,
   right-handed view/projection matrices, camera-local forward −Z, reversed-Z
   device depth (1 at the near plane, 0 at the far plane; `sgl_3d::perspective`
   builds the infinite-far projection) and column-major matrix arrays. Camera
   and shadow-map depth both clear to 0; nearer surfaces have greater depth.
   Positions are `f32` in the scene's render frame, which the game moves by
   an exact delta (`Scene::move_origin`) to keep what it renders near the
   origin, without a static edit or a history cut
   ([render origin](sgl3d-architecture.md#scene-content)); the game's own
   world coordinates stay its own.
   SGL3D splits and fits a directional light's shadow cascades from the
   camera; the caller supplies only the shadow's distance in metres of view
   depth and its cascade count.
   Point, spot and rectangle
   light intensity is per steradian (candela; a rectangle's along its normal)
   and directional illuminance per square metre (lux), on one scale; a
   light's direction points where it shines. A closed or unrepresentably narrow
   spot cone is valid content and releases its shadow slots until its projection
   is finite.
   Colour inputs state their linear/sRGB interpretation; HDR lighting stays linear
   until presentation. `View::new` writes floating-point composition
   textures in display-referred linear sRGB on both platforms.
   `View::new_surface` takes the actual surface configuration and
   capabilities and owns its display transfer; games never compensate with gamma in materials.
   An 8-bit SDR output, a window's, a canvas's or a texture a game shows or
   captures, takes its non-sRGB format (`Bgra8Unorm`, `Rgba8Unorm`), native
   as in the browser: SGL3D writes it the exact sRGB encoding and dither.
   An `*Srgb` output is accepted and its attachment encodes, which Apple
   GPUs quantise in the dark toe ([D-143](decisions.md)).
   A render texture holds its view's displayed picture, display-referred:
   exposed, tone mapped and graded, stored sRGB-encoded
   (`RenderTexture::format`). The attachment encodes and sampling decodes,
   so a material's emission map reads it as it reads an authored sRGB
   image, linear, scaled by the emission factor; the view that shows the
   surface then applies its own display transform once, as a camera sees a
   lit screen, and nothing is encoded twice.
   A planar reflector's picture is scene-referred instead: its reflected
   view's linear radiance before exposure and tone mapping, which the
   surface that shows it reflects as it reflects any light and the view
   that shows the surface exposes and tone maps once
   ([architecture](sgl3d-architecture.md#frame), "Planar reflections").
   The tone mapper is an explicit artistic choice in `Settings::tone_mapping`:
   Khronos PBR Neutral by default, Three.js ACES Filmic, or Filament AgX with its look.
   Grading adjustments remain neutral by default.
   Games supply final presentation poses and decide when an instance exists; the
   renderer never repeats gameplay interpolation or alters simulation state.
   Instance transforms, including nonuniform and mirrored scale, keep normals and
   front/back sides correct in every pass.
4. **S3D-4 — Resource and frame lifetime.** Static scene resources persist
   across frames, and library-owned methods keep CPU state and GPU resources in
   sync. A typed camera/frame interface owns GPU-layout packing; the caller owns
   submission and presentation. Previous camera/instance data describes the last
   submitted frame: previous camera data is view history, previous instance
   data is scene history, both committed by `Renderer::finish_frame` from what
   the frame drew. Resize, scene replacement and camera cuts invalidate
   affected history. Device-bound resources are recreated when the caller
   replaces the device, and rendering into a caller-provided texture needs no
   window. A view may instead render into a render texture the scene owns,
   which its materials sample: an in-world screen, with no readback
   ([architecture](sgl3d-architecture.md#frame), "Render textures"). Caches become reusable only after the caller submits the frame and
   calls `Renderer::finish_frame`; an abandoned encoder leaves them dirty.
   `Renderer::compile` readies ahead of time the shaders and pipelines a
   frame would create, for the same scene, views, settings, frame inputs
   and output as `Renderer::render`, without submitting the frame's
   commands or committing history. Every one of them is a compile job it
   returns, which the game runs on threads of its choosing on native, and
   in the browser as it comes, each starting WebGPU's asynchronous
   creation, which stalls neither the page nor its presentation;
   neither the call nor the frame it readied creates one on its own
   thread (FSR's upscaler apart, which creates its own pipelines:
   [architecture](sgl3d-architecture.md), Shape). Drawing without it, or
   before it is ready, creates what is missing in place.
5. **S3D-5 — Coherent shading.** One physically based material and lighting
   model serves primary shading, reflections, probes, bakes and GI. Fix a wrong
   result at its cause (units, double-counted energy, broken normals, ownership
   between passes) instead of masking it with a compensating gain, clamp or
   per-content exception. Artistic parameters such as exposure, bloom, emissive
   strength, fog and reflection intensity are legitimate and game-owned. A
   bump map is the recorded exception: per pixel in raster and per metre at
   ray hits, which have no pixel footprint ([D-45](decisions.md)).
6. **S3D-6 — Settings.** SGL3D's settings are what a game specifies about its
   rendering, as one plain value, `settings::Settings`; games persist it, own
   presets and settings UI, and decide which settings, if any, their players
   see. Library preset resolution and capability fallback never rewrite saved
   choices and report the effective result separately. A game controls what
   each image-changing feature does and how much: whether the feature is on,
   and its level: a quality tier, a choice between implementations with a real
   trade-off (AR-3, RD-3) such as the antialiasing method or the standard tone-mapping preset
   (`KhronosPbrNeutral`, `AcesFilmic`, `Agx`), a strength such as
   bloom intensity or a light's share of the fog, or a reach in metres such as
   the shadow distance. The authored look and content (S3D-2, S3D-5) stay the
   game's. That is a `Settings` field when it selects which mode or
   implementation SGL3D uses, or its quality, performance or comfort level, or
   is a diagnostics switch, otherwise a field of `FrameInput` (the per-frame
   look) or of the scene type it belongs to (content). A material's shader
   is content: it changes what a surface is, never how SGL3D renders it,
   and nothing about it is a setting. How a feature is done
   is SGL3D's: its algorithm, kernels, thresholds, history weights and other
   internal parameters are chosen by SGL3D for each level and are never game
   fields. A game need not set any control: a setting defaults as
   `Settings::default()` sets it (the High tier where it follows the tier),
   and any other to the ported engine's as RD-2 or a recorded decision
   adjusted it, or to SGL3D's own where nothing was ported. Each type that
   holds them has `Default`, or a constructor from its required inputs as
   `FrameInput::new` takes the camera, and is not `#[non_exhaustive]`, so code
   that builds one with `..` from that default keeps compiling when a control
   is added. Correctness is not a setting: the shading model and conventions
   (S3D-3, S3D-5) have no controls, and a fix of a wrong result or a
   superseded implementation (RD-3) replaces the old behaviour without a
   control to restore it. Add a setting only for a real trade-off:
   quality/performance, a comfort need, or between implementations or modes
   (AR-3, RD-3); the top tier is the best implemented quality.
   `SceneResolution` Hd/FullHd fit within 1280×720 and 1920×1080 physical
   pixels, preserving aspect ratio without upscaling.
7. **S3D-7 — Existing consumers.** Existing 2D/browser consumers and headless
   core/net builds keep working. SGL3D builds for `wasm32-unknown-unknown` and
   renders on WebGPU in the browser lane, both in the required check
   ([testing](testing.md) 5). SGL3D exposes its math types through
   `sgl_3d::glam`; it shares the workspace glam dependency with `sgl-2d` and
   `sgl-core`, so matching math values cross packages directly. Both renderers
   also use the shared wgpu version so a game can drive them from one device.

## Rendering development

The goal is an image close to the game's concept art within the game's frame
budget. Proving equivalence to a reference implementation is not a goal.
The code's structure follows the
[architecture rules](sgl3d-architecture.md#rules).

1. **RD-1 — Foundations first.** Build in [roadmap](#roadmap) order. Do not start
   a feature before its prerequisites exist (motion vectors, TAA, depth pyramid,
   light culling), and do not build narrow special-purpose mechanisms to
   compensate for a missing foundation.
2. **RD-2 — Port proven code, then improve it.** Follow what other game
   engines do. When a technique already exists in an engine with a compatible
   licence, port it instead of inventing our own; when several exist, port the
   best, chosen by comparing their quality and fit with SGL3D. The rule stops
   SGL3D reinventing what is standard elsewhere; it does not cap SGL3D at what
   the engines do.
   - Port techniques, not architectures: take the shader math and pass
     structure, and write the orchestration natively in SGL3D.
   - For convention choices such as handedness, depth direction, units and
     material inputs, follow the pattern most common among modern open-source
     engines and change SGL3D to match instead of adapting each port. Adapt any remaining difference once at the port boundary.
   - Improve on the port where it is inefficient or falls short: optimise,
     change constants, fix upstream bugs and simplify freely. A departure that
     changes cost or the image is measured against the ported baseline
     (per-pass GPU time under RD-6, the look under RD-5) and recorded as a
     decision with its reason beside the port's provenance; its numbers go in
     the change description. Difference catalogues, line-by-line translation
     rules and equivalence proofs are not required.
   - Record provenance in the ported file's header (project, revision, original
     path). Keep the source's licence text beside the code and register it in
     `licenses/upstreams.json` ([licensing](../docs/licensing.md)). MIT requires
     keeping the notice; Apache-2.0 also requires carrying its NOTICE and marking
     changed files.
   - Allowed: Bevy (MIT/Apache-2.0), Wicked Engine (MIT), Godot (MIT), Three.js
     (MIT), Filament and Diligent (Apache-2.0), O3DE (Apache-2.0 or MIT), AMD
     FidelityFX and Intel XeGTAO (MIT), selfshadow/ltc_code (BSD-2-Clause),
     Eric Bruneton's Precomputed Atmospheric Scattering (BSD-3-Clause), whose
     transmittance mapping Bevy's and Wicked Engine's atmospheres carry, and
     MIT-licensed Unity samples such as VolumetricLighting.
     Bend Studio's screen-space shadows sample (Apache-2.0, Sony Interactive
     Entertainment) is allowed too, credited beside any engine port that
     derives from it.
     Check each file's header: engines embed code from other projects.
   - Prohibited: Unity's Graphics repository (HDRP, URP and SRP Core, under the
     Unity Companion License), Unreal Engine source, GPL/LGPL/AGPL code, The
     Forge's commercial products and unlicensed code. Papers and talks are always
     acceptable as sources of technique.
   - `sgl-post-fx` is SGL's wgpu effects library, initially derived from
     DiligentFX's SSR, TAA and shared context. It follows RD-2 and evolves for
     SGL3D, without an upstream feature-set or 1:1 conformance obligation.
     SSR caps its stored GGX sample PDF at binary16's largest finite value,
     so glossy grazing rays cannot lose their reconstruction weight through
     an infinite PDF on a backend that does not saturate conversion.
     Its `PROVENANCE.md` retains source references and useful algorithm notes;
     an exhaustive difference catalogue is not required. Scene and frame
     integration belongs in SGL3D. TAA's placeholder for a new feature set
     starts history confidence as a reset sample, independently of the input
     colour's alpha; the following resolve ramps up the history weight.
     The shared context reads a caller-supplied
     camera buffer or uploads inline cameras into its own allocation; switching
     sources between frames must never write into the caller’s buffer.
     Its half-resolution SSR reconstructs from
     the ray of the 2×2 block containing each displaced pixel centre; at
     roughness zero each complete block reads only its own ray. An unpaired
     final row or column clamps to the existing ray grid. Full-resolution
     reconstruction keeps its per-pixel ray grid. SSR's virtual-point distance
     is the maximum distance among confirmed hits with non-negligible BRDF
     weight; missed ray endpoints cannot supply it. With no such hit the
     distance is zero and the resolved depth is the reflecting surface's.
     SSR temporal accumulation
     compares only candidates inside the previous viewport: an off-screen or
     behind-camera virtual point cannot discard a valid surface reprojection.
     Existing depth disocclusion and surface-signal rejection still apply.
     A half-resolution block is
     eligible when any sampled pixel meets the full-resolution reflection
     predicate. Its ray starts at an eligible pixel in that quad, preserving
     the preferred stochastic offset when it qualifies; rough or background
     neighbors cannot veto a reflective surface. SSR treats as background
     only depths at or beyond the effect camera's far plane, whatever the
     near plane. Every pass after the full-resolution mask takes a pixel's
     reflection eligibility from that mask, which evaluated the predicate on
     the full-precision roughness, rather than re-testing a stored copy.
   - Exception: the external `sp-fidelity` (FSR2 and FSR3) is a 1:1 port. It diverges
     from upstream only
     where wgpu or WGSL force it, to fix a known upstream bug, or by owner
     decision, each recorded in the crate's `CONFORMANCE.md`, and contains
     nothing else that is not upstream. Integration belongs in SGL3D.
3. **RD-3 — Replace, then delete.** When a new implementation is better at
   comparable cost, remove the old path with its settings, tests, docs and
   records in the same change, and update Hyperdrive in a paired change. A
   changed bake data format regenerates the consumer's baked assets in that
   paired change. Keep an alternative only as a setting with a real
   quality/performance trade-off (S3D-6).
4. **RD-4 — Proportionate checks.** `bun scripts/tasks.ts check` stays the
   required check. Add a test only where it can fail at a real boundary: API
   behaviour, resource and history lifetime, coordinate conventions, or frame
   invariants such as finite output. Automated tests must not depend on
   interpreting images. Rendering behaviour over frames is tested in the
   [scenario harness](testing.md#sgl3d-scenario-harness).
5. **RD-5 — Judge the look in the game.** Iterate with fixed-camera captures and
   short moving sequences from the real consumer, compared with the previous
   build and the concept art. Agents should look at captures to find and fix
   problems and describe what they see plainly, but must not declare materials,
   reflections or motion correct: the owner judges the look and files issues.
   Check temporal features in motion.
6. **RD-6 — Measure per-pass GPU time.** Performance work uses per-pass GPU
   timestamps from release builds on the consumer's moving route, reported as
   median and p95 with resolution and settings. Wall-clock completion time is
   not GPU time. Frame budgets belong to the game.
7. **RD-7 — Lean records.** Specs hold API contracts and decisions. Do not add
   design records, equations, evidence tables or measurement logs to specs or
   docs; usage belongs in the package README and provenance in source headers.
   Bugs and follow-ups go in GitHub issues. Existing component records may be
   deleted with the mechanism they describe. The [audit log](audits.md) is the
   one audit history kept here: a terse entry per audit finding, never a design
   record or a measurement table.

## Roadmap

The status below reflects the `0.4.1` release. Parenthesized numbers
are stable roadmap labels, not GitHub issue numbers. Keep this status current
when a roadmap feature lands. The
[SGL project](https://github.com/users/stevepryde/projects/12) owns priority
and status; link implementation work and follow-ups from
[public issues](https://github.com/stevepryde/sgl/issues). The
[architecture](sgl3d-architecture.md#designs-that-span-stages) owns the designs
that span stages; the [feature guide](../crates/sgl-3d/docs/features.md) owns
current capabilities and limits.

### Implemented

- **Structure (23):** retained `Scene`, frame-owning `Renderer`, and the
  [layered stage architecture](sgl3d-architecture.md#shape).
- **Lighting and shadows:** clustered point and spot lights (5), cascaded
  directional shadows (15), cached local-light shadow atlas (14),
  contact-hardening soft shadows from the maps by the lights' sizes (#824),
  rectangular area lights (16), and screen-space contact shadows for the
  directional light (#825, `Settings::contact_shadows`). See [lights](../crates/sgl-3d/README.md#point-spot-and-rectangle-lights)
  and [shadows](../crates/sgl-3d/README.md#local-light-shadows).
- **Image (6):** tone mapping, exposure, local exposure, colour grading, and bloom.
  Sectional grading blends shadows with midtones around `midtones_start`
  and midtones with highlights around `midtones_end`, over 0.1 either side
  in the exposed RGB mean, or half the midtone range where it is narrower,
  so the two never overlap; highlights never contribute to the dark
  transition.
  Colour grading's hue is a rotation in radians, periodic every 2π in either
  direction, including angles beyond one turn.
  See [image controls](../crates/sgl-3d/README.md#exposure-bloom-and-colour-grading).
- **Content:** alpha-masked and blended materials (17), transmissive glass
  and water (refraction, volume attenuation and dispersion,
  [#243](https://github.com/stevepryde/sgl/issues/243)), skinned meshes and
  morph targets (18), instanced draws (19), compressed material textures
  (20), decals (21), and world-space sprite batches
  ([#868](https://github.com/stevepryde/sgl/issues/868)). See [content support and limits](../crates/sgl-3d/docs/features.md#content).
- **Programmable surfaces
  ([#272](https://github.com/stevepryde/sgl/issues/272), [D-35](decisions.md)):**
  a game's WGSL vertex and surface functions, composed into SGL3D's own
  programs and run in every raster pass, with motion from two evaluations,
  culling grown by a displacement bound and the opaque depth behind a
  blended surface on the Extended tier, and, behind `Settings::volume_paths`,
  the length of a blended volume's view ray inside it, measured from its
  nearest entry and exit faces and the next exit
  ([#283](https://github.com/stevepryde/sgl/issues/283), D-41), as the
  architecture designs them
  ([Programmable surfaces](sgl3d-architecture.md#designs-that-span-stages));
  rays, bakes and static shadow layers see the rest geometry. See
  [programmable surfaces](../crates/sgl-3d/README.md#programmable-surfaces).
- **Effects:** motion blur (9), volumetric fog with light shafts (10),
  depth of field ([#870](https://github.com/stevepryde/sgl/issues/870)) and
  a game's own HDR effect over the resolved scene before them
  ([#871](https://github.com/stevepryde/sgl/issues/871)), and outlines of
  selected instances over the displayed picture
  ([#869](https://github.com/stevepryde/sgl/issues/869)).
  See [motion blur](../crates/sgl-3d/README.md#motion-blur),
  [depth of field](../crates/sgl-3d/README.md#depth-of-field),
  [HDR effects](../crates/sgl-3d/README.md#hdr-effects),
  [outlines](../crates/sgl-3d/README.md#outlines) and
  [fog](../crates/sgl-3d/README.md#volumetric-fog).
- **Procedural sky ([#832](https://github.com/stevepryde/sgl/issues/832)):**
  a physically based sky a game names as its frame's environment in place of
  a map (`FrameEnvironment::Sky`): Hillaire 2020's tables from the frame's
  directional lights, its backdrop, the lights' colour through the air, and
  its environment light, an atlas in a map's format refreshed a step a
  frame ([#833](https://github.com/stevepryde/sgl/issues/833))
  ([Sky](sgl3d-architecture.md#designs-that-span-stages)).
- **Dynamic diffuse GI (11,
  [#21](https://github.com/stevepryde/sgl/issues/21)):** a volume of probes
  the game places lights surfaces with bounce light alongside game-authored
  lightmaps, irradiance atlases and ambient cubes
  ([dynamic GI](../crates/sgl-3d/README.md#dynamic-diffuse-gi)), scrolled
  with the player by whole spacings; its adoption by the consumer remains.
- **Hardware ray-traced reflections and shadows (13,
  [#23](https://github.com/stevepryde/sgl/issues/23)):** behind the opt-in
  `Settings::hardware_ray_tracing` (off by default, [D-28](decisions.md)),
  on a device with ray queries, the scene builds its acceleration
  structures and world-space reflections' and the dynamic GI volume's rays
  trace them; elsewhere they traverse the software BVHs. World-space
  reflections reach static content too where the game chooses
  `WorldSpaceReflections::All`. Metal runs the candidate form, in which
  masked models join the acceleration structures (#211); Vulkan and DX12
  run the baseline, in which the software BVHs trace masked models, until
  the candidate form is measured on their hardware, which it has not run
  on yet. Behind the opt-in
  `Settings::ray_traced_shadows` (off by default, D-28), the camera's
  opaque surfaces take ray-traced shadows of the directional light and up
  to fifteen local lights, soft by the light's size, each denoised by
  AMD's shadow denoiser (in fewer passes at
  `Settings::ray_traced_shadow_quality` Low, [D-101](decisions.md));
  without hardware ray tracing the maps shadow them, since a software trace
  of their rays was too slow to use ([D-30](decisions.md): no feature
  requires hardware ray tracing). The design is settled in the architecture
  ([Hardware ray tracing](sgl3d-architecture.md#designs-that-span-stages),
  [Ray-traced shadows](sgl3d-architecture.md#designs-that-span-stages)):
  acceleration structures beside the portable BVHs behind
  `Settings::hardware_ray_tracing`, a baseline form on every native
  backend and a candidate specialisation where the shader backend lowers
  it, one predicate and one hit for every form, ray-traced shadows between
  the opaque stage's two passes, and world-space reflections that may
  reach everything. While world-space reflections run or ray-traced
  shadows are in effect, prepare keeps both primary raster builders at full
  detail so their receiver triangles match the base geometry rays trace;
  with neither, they retain primary authored LOD selection.
- **GPU-driven culling and occlusion culling (22,
  [#24](https://github.com/stevepryde/sgl/issues/24)):** the camera's
  opaque and masked surfaces and the directional cascades draw from lists
  the GPU builds (frustum, authored mesh LOD and mesh sections, one
  indirect draw per set); blended surfaces, local-light faces and probe
  captures keep CPU-built, instanced lists. The camera's two-phase
  occlusion culling runs behind `Settings::occlusion_culling` (off by
  default), as the architecture designs it
  ([GPU draw lists and occlusion culling](sgl3d-architecture.md#designs-that-span-stages)).
  The cascades' casters read the slabs' 12-byte positions, and opaque
  sections whose triangles pair as quads draw indexed, so on quad
  content like the examples' they cost the GPU what the CPU-built
  indexed draws did ([#192](https://github.com/stevepryde/sgl/issues/192)). The cascades' occlusion culling, a design of its own
  whose pyramids #192 found would cost more than they save on the
  examples' routes, and the consumer's adoption remain.

### Planned

Nothing remains in the roadmap order. DLSS and MetalFX upscaling (12,
[#22](https://github.com/stevepryde/sgl/issues/22)) is not planned
([D-74](decisions.md)): antialiasing and upscaling are TAA, SMAA and FSR.

## Acceptance boundaries

- A game and the examples render caller-created content through `sgl-3d`
  without game-specific code or a duplicated renderer, natively and on the
  browser's WebGPU (`browser_smoke`).
- The required check passes, and the real consumer exercises creation, updates,
  resize, submission and presentation after each integrated change.
