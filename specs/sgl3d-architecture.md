# SGL3D architecture

SGL3D follows the internal design established on 2026-09-30
([D-18](decisions.md), roadmap 23). The structural migration is implemented;
every change is held to the [rules](#rules) below.
[SGL3D](sgl3d.md) owns the consumer contract, rendering rules and roadmap;
this spec owns the shape of the code.

## Shape

Games use three objects.

- **`Scene`** is retained content: geometry, materials, shaders, textures, instances,
  lights, decals, environments, planar reflectors, baked and live specular probes,
  the optional runtime `LightGrid`
  and the dynamic GI volumes' placements, with stable identities
  ([Scene content](#scene-content)). It holds the CPU state and the GPU buffers
  that mirror it, and nothing that depends on a camera, an output size or a
  quality setting, except for ocean storage and ray resource residency.
  Ocean history includes the primary sampling footprint. A [ray emission
  image](sgl3d/scene-content.md#ray-emission) occupies the shared source only
  while a ray consumer needs it. The hardware path's acceleration
  structures, which the renderer asks it to build for a frame, follow
  `Settings::hardware_ray_tracing` and the camera's distance orders their
  builds ([Hardware ray tracing](#designs-that-span-stages)).
-  **`Renderer`** is what every view of a scene shares: the geometry pipelines and the bind
  group layouts, the mip chain stage, the deform stage, the dynamic GI stage with its
  probes, the probe prefilter's programs, the device's ray-query form, and the frame
  boundary. It reads the `Scene` and does not change its content; the mip chains it builds
  come from decoded images and reported HDR emission writes ([Material mip
  chains](#designs-that-span-stages)).
-  **`View`** is one camera's frame: its targets and sizes, its stages with their state,
  group 0's bindings, and every history kept in screen space or fit to a camera. A game
  creates one for each image of the scene it draws (a window, each half of a split screen,
  an inset, a rear view, an editor's viewports, a capture beside the main one, the picture
  on an in-world screen), sizes it with `View::resize` and drops it when it is done; nothing
  else holds it. It draws into a texture of the game's or into a render texture of the scene
  (`ViewOutput`). For each planar reflector it shows, it owns a reflected view, a `View` of
  its own that the renderer makes, renders and drops with it ([Frame](#frame), "Planar
  reflections").

One `Renderer::render(scene, views)` is one frame of the scene: the scene's own frame work
once, then each listed view, in the frame's order ([Frame](#frame), "Render textures"), into
the game's encoder. `Renderer::finish_frame(scene)` commits a submitted frame: the `Scene`
its record of what the frame drew, the `Renderer` its dynamic GI, and each view the frame
rendered its histories (S3D-4). One `render` lists every view of a frame: two renderers
drawing one scene in the same frame is not a supported way to draw several views, since the
second `render` supersedes the first's frame attempt, so the first renderer's `finish_frame`
commits nothing and its views reset every frame (F-12). A renderer shows one scene at a
time: another scene specialises its pipelines again and restarts its dynamic GI, so a game
that shows two scenes at once holds a renderer for each. Following Filament, whose `View`
owns its frame history while views share a scene, and Wicked Engine, where one render path
of several updates the scene.

`Renderer::compile(scene, views)` readies, ahead of that frame, the shaders and pipelines
`render` would create for the same arguments, each view resized first as before `render` ,
and those the first refresh of each of the scene's live probes would create
(`Renderer::refresh_specular_probe`, [D-90](decisions.md) ). One call is one **planning
pass**: the frame's own code path, encoded into an encoder of its own that is dropped, so
none of the frame's commands is submitted; it is a render that is not finished (history
register F-3), and what a frame uploads or submits for the scene itself (its buffers'
writes, its ray instances) the pass does too. What a frame needs is found by the code that
draws it; there is no second list of variants, and a stage added to the stage order is
covered by being in it. In a planning pass a program held in a `Compiled` slot
(`view::compile`) is not created where it is missing: the pass queues a compile job for it,
leaves the commands that would use it out, and keeps every value it hands other stages, so
the rest of the frame asks for exactly what it would have. Where the scene holds live
probes, the pass then runs a **planning capture** for each: a refresh's own code
(`encode_capture`) through the primary view, with its input and settings, at the probe's
centre now and leaving out its hidden groups, all six faces, into the same dropped encoder,
and a request for the probe prefilter's programs. It fills capture views, a local shadow
atlas and a face target of its own, made for the call and dropped. It changes none of
what a refresh keeps (its staging, the refresh in flight and its latched centre, its
views' buffers and its local shadow cache).
A scene without live probes has none. `compile` returns the jobs queued (`CompileJob`: on
native the game runs them on threads of its choosing; in the browser each starts the
browser's asynchronous creation and returns; the Program compilation contract), how many
programs it waits for (one for each job not finished), and the failures of jobs since the
last call; while jobs it returned are neither finished nor dropped it runs no pass and only
reports them. A pass that finds nothing missing ran the whole frame with every program
present, which is the statement that `render` with those arguments creates none, nor does a
live probe's refresh through the primary view from where the probe is (one from elsewhere
that first shows a material creates its variant, as a frame does whose camera first sees
one); a program whose job failed is the exception, reported once and created in place by the
frame that draws it. Every shader module and pipeline a frame's stages create is held in a
slot (AR-13), so a planning pass creates none on the thread that calls it, and neither does
the frame that follows a pass that found nothing missing: all of it compiles in the jobs, in
parallel where the game runs them on several threads. The exception is FSR, whose upscaler
(`sp-fidelity`) creates its own pipelines inside the port, on the calling thread: its
passes' where `View::new` or `View::resize` builds its context (FSR selected, its quality
changed, or the view's scene size changed), and a few helper pipelines (its clears and
packed-texture transfers) where that context first dispatches, the first frame after each
such `View::new` or `View::resize` , since a planning pass does not dispatch FSR (history
register U-2). A `View` is not `Send` (its FSR context) and will not be made so
([D-92](decisions.md)), so the pass itself runs on the thread that renders the view; it
creates nothing there. `render` never waits on `compile` : a slot whose job has not started
runs it in place, and on native one a thread is compiling waits for that result, so a frame
and a job never compile the same program; in the browser, where a frame cannot wait, it
creates the program again in place and the job's result is dropped. A program a stage first
uses only once the view has a finished frame (motion blur) is asked for by the pass that
plans the frame before it, so the frames after the first create none either. A stage whose
programs are missing leaves its commands out of a pass, so a program only its result leads
to is asked for by a later pass: `pending` may rise between calls, and only 0 says the frame
is ready. `compile` is called between frames, after `finish_frame` : it supersedes a render
not yet finished, as a second `render` does, and its uploads are a frame's. Following
three.js r187's `Renderer.compileAsync` , which runs its render path for a scene and camera
with pipeline creation deferred, and Bevy's `PipelineCache` , which queues a pipeline and
compiles it off the render thread; where they leave a draw out until its pipeline is ready,
a frame here creates it in place, so drawing without `compile` is unchanged (D-71, D-86,
D-89).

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
`Antialiasing::Preset` resolves to FSR3 on all three tiers (`Low`, `Medium`,
`High`)—falling back to TAA where the device cannot run FSR3—while
`FsrQuality::Preset` selects `Performance`, `Balanced`, and `Quality`
respectively so inherited render pixel budgets stay monotonically ordered
across tiers (superseding [D-225](decisions.md)'s Low selection). The adapter owns FSR3 dispatch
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

Retained `Scene` content lifetimes, `RayData::Disabled` policy, prepared
geometry, and per-kind `set_…` replacement contracts live in
[sgl3d/scene-content.md](sgl3d/scene-content.md).

## Frame

The single 16-item stage order (`prepare` through `outline`), multi-view rules,
render textures, and planar-reflection views live in
[sgl3d/frame-stages.md](sgl3d/frame-stages.md).

Opaque owns optional water caustics between light visibility and camera
lighting. The scene names the bounded surface and receiver, the view owns
the light volume, and shading owns the directional radiance lookup. See
[Water caustics](sgl3d/surfaces-and-reflections.md#water-caustics).

A participating water boundary uses the receiver pass in item 7 and one
view-local resolve in Transparent (item 9, [D-237](decisions.md)). No
camera-wide underwater switch or second scene render is involved.

## Shared contracts

Single-owner layouts, encodings, and cross-stage interfaces (`ViewData`, bind
groups, packed 28-byte vertices, G-buffer, surface shading, lights/shadows,
material/scene records, ray source, `Compiled` program slots, draw lists,
geometry pipelines, scene colour finiteness, history, settings resolution,
`GpuTiming`, diagnostics, and game shader / HDR effect contracts) live in
[sgl3d/shared-contracts.md](sgl3d/shared-contracts.md).

## Designs that span stages

Load only the subsystem file your change touches:

| Subsystem | Designs covered | Contract file |
| --- | --- | --- |
| Lighting, decals, and shadows | Clustered lights, decals, local shadow atlas, ray-traced shadows, contact shadows | [sgl3d/lighting-and-shadows.md](sgl3d/lighting-and-shadows.md) |
| Surfaces, materials, reflections, and tiers | Opaque/masked, blended, receivers, Crystal/Velvet/world reflections, deformation, programmable surfaces, mip chains, samplers, UV transforms, Basic/Extended binding tiers | [sgl3d/surfaces-and-reflections.md](sgl3d/surfaces-and-reflections.md) |
| Fog, sky, exposure, and diffuse GI | Volumetric fog, procedural sky, temporal jitter/motion conventions, exposure, runtime light grid, cascaded dynamic diffuse GI | [sgl3d/gi-fog-and-sky.md](sgl3d/gi-fog-and-sky.md) |
| Ray tracing and GPU culling | Hardware ray tracing (BLAS/TLAS, baseline vs candidate), GPU draw lists, two-phase occlusion culling | [sgl3d/rays-and-culling.md](sgl3d/rays-and-culling.md) |

## Rules

1. **AR-1 — One direction.** Dependencies follow the layer order (`content → shading → scene → view → stages → renderer`), `content` never depends on `wgpu`, and a stage never reaches into another stage. Cargo checks crate boundaries and the module-tree boundary test checks `sgl-3d`'s layer order and stage isolation automatically ([testing](testing.md) 6, `scripts/dependency-boundaries.test.ts`). A layer becomes its own crate when a consumer needs it alone.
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
   data they take and return. Offline `CaptureSession` takes a dedicated scene
   and owns its renderer, view and sample submissions. The game controls the
   clock and requests each output frame. Everything else is private, and an entry point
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
    (`Scene::add_shader`, `Scene::add_glow_shader`), and so is a game's HDR effect
    (`Scene::add_hdr_effect`), which runs at every pixel: its every loop is a counted loop (a counter of
    `i32` or `u32` that starts at a literal or constant, is tested against
    one before each iteration, or after it in `break if`, and is changed
    only in its `continuing` block by a positive constant step, the test
    and the step each reading the counter in the loop's own test and
    update statements, never a value computed elsewhere, and a `break if`
    loop inside another loop restarting its counter just before it), and
    one call of each function makes at most `SHADER_LOOP_BUDGET` (256)
    iterations in all, nested loops' counts multiplied, one loop after
    another's added and a call's callee's counted: the invocation's budget,
    not a cap per nest. [`sgl-wgsl`](../crates/sgl-wgsl/README.md) owns
    this counting rule for both renderers. SGL3D owns its public shader
    errors and selects the game functions in each contract.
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
    frame probe creates its own in place. Observed ray passes use slots,
    as do the programs of a probe capture that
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
    A new optional effect is inactive for existing content and presets. A game
    can turn it off at runtime independently of unrelated effects. An unused
    feature adds no work to existing draws, no feature-only preparation,
    pipeline compilation, uploads, passes, synchronization, resident GPU
    resources or history. On disable, stop scheduling its work and relinquish
    its private targets and references once in-flight use permits. Resources
    still needed by other consumers stay live. Enabling one effect does not
    implicitly enable the rest.

    Apply this to ordinary materials in mixed scenes too. Do not spend their
    binding slots, widen common vertex or G-buffer records, force a split
    pass, or run extra per-pixel logic for another material's effect. An
    explicit asset or submission can be the opt-in. Keep variants demand-
    driven and bounded. Distinguish retained reusable compiled programs from
    live effect data and report both.

## Open questions

- None at present.
