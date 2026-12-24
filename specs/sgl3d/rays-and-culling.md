# SGL3D hardware ray tracing, GPU draw lists, and occlusion culling

Part of [SGL3D architecture](../sgl3d-architecture.md#designs-that-span-stages).

## Displaced ray positions

Only registered geometry with active consumers requests displaced ray
intersections. Consumers share the same submitted representation and its
bounds. A disabled or unsupported representation reports its fallback.
Rest geometry and uninvolved acceleration structures do not acquire
per-frame update work.

Primary Prepare considers capture visibility, material mask and all views.
Hybrid reflection origins can be anywhere in their widened frustum, so
grow the union of rest and displaced bounds by the ray range before testing.
Use the same blended receiver list as reflection selection. A hardware
view that keeps screen tracing still has finite reach. Test local shadow
casters against both the attenuation range and sampled source extent,
including the frame's sanitized softness for point and spot lights.
Direct rays, GI visibility and a shadow-casting sun can reach arbitrarily
far. Never require camera visibility. All reachable edits take effect
together, bounded by the registered vertex and triangle counts and the
scene allocation limits. The instance reports its selection through
`Scene::ray_displacement`. A refused allocation leaves rest geometry.

For material displacement, evaluate the current vertex function over packed
rest vertices before the BLAS build. Bound each portable triangle once by
its rest box plus the declared displacement in all directions. Update its
inline origin and edges on the GPU from the same positions as hardware.
This trades looser traversal boxes for no bottom-up quantization or readback.
Keep rest attributes and triangle identities. Journal active motion for GI only on probe-visible placements.

Use the existing per-instance fast-build BLAS cache, without pose deferral
or snapshot copies. Only portable coverage requires a private EqualCounts
triangle BVH. Reuse both until geometry changes. Queue writes survive
abandonment and encoded builds become reusable only on finish. Release
private ranges on disable or removal. Retain warmed geometry across
temporary culling and TLAS admission changes while space permits. Reclaim
idle ranges before falling back and retry when coverage or capacity changes.
Retire dependent TLAS bindings with the structure. Keep the common
allocator's high-water storage.

GI uses the selected emitter bounds and the union of rest and displaced
receiver bounds. Only static and moving structural instances request
displacement for GI or report fallback and recovery to settled probes.
Direct shadows and reflections request displacement for both moving kinds.

## Hardware ray tracing

Where the device has wgpu's
`EXPERIMENTAL_RAY_QUERY`, the scene keeps acceleration structures beside
its portable BVHs, and every scene ray traces through them while
`Settings::hardware_ray_tracing` is on: the world-space trace's queries,
the dynamic GI probe rays and their visibility rays, and the ray-traced
shadow rays, through the one set of functions and one hit ([Ray
source](shared-contracts.md)), so the stages that trace do not change.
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
([D-28](../decisions.md)), which no later change reverses.
*Without it.* No feature requires hardware ray tracing, the owner's
rule ([D-30](../decisions.md)); each use states its path without it, and a
new one states it in its design: world-space reflections (`Moving` and
`All`) and the dynamic GI volume trace the portable BVHs, the same
stages and functions on the portable path; ray-traced shadows give way
to the shadow maps, which shadow everything without it, since their
rays on the portable path cost 3–5 times the hardware's with local
lights and made the consumer's route unusable (#226; [Ray-traced
shadows](../sgl3d-architecture.md#designs-that-span-stages)).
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
from the adapter's backend (`RayQueryForm::of_backend`), selects which
models the scene admits and the geometry flags it builds with. The form
each backend runs is a recorded decision kept as a constant beside `RayQueryForm`,
never a setting (AR-3). Metal runs the candidate form
(`shading::scene_rays::METAL_FORM`, which records the measurements),
the owner's choice on #211's measurements on an Apple M5, where it
matched the CPU oracle and the portable walk over masked content: where
masked content is traced it costs far less than the portable walk or
the re-traces it replaces (the tracing passes 30–60 % less). Before
frame specialisation its larger program added up to 14 % to shadow
rays over opaque geometry. Vulkan and DX12 run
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
SGL3D cannot add it to naga's lowering. Ray-query
initialisation tracking, which wgpu's checked shaders emit, measured
within the runs' spread, so SGL3D's tracing programs keep wgpu's
checked runtime checks: its WGSL meets the rules a program without the
tracking would have to (initialise before proceeding; read a candidate
or confirm one only after a proceed that returned true, and the
committed hit only after one that returned false; no NaN or infinity
in a ray), and the checks stay as a second guard. Shared by both
forms, in one hardware module, `scene_rays_hardware.wgsl`: the TLAS
binding, the query's setup from the ray and its side policy, the
re-trace, the conversion of a committed hit into the one hit and
the one per-ray budget;
and beyond it the instance entries and the one hit decode, the
acceleration structures with their building, budget, rebuilds and
compaction, the shared predicate, the settings and reporting, and the
stage placements. Per form, one function, the query itself, which the
shared module calls: `scene_rays_query_opaque.wgsl` (baseline) and
`scene_rays_query_candidates.wgsl` (candidates). It takes the ray, the
interval's current start, the cull mask, whether it asks for any hit, the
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
`SCENE_SIDES_SHADOW` (local-light shadow rays) every closed single-sided occluder's entry face is
rejected, so an occluded shadow ray costs one query when the hardware's
first hit is the exit face and three when it is the entry face, two on
average, what nearest queries from the start would cost it; under
`SCENE_SIDES_BOTH` and `SCENE_SIDES_DIRECTIONAL_BOTH` (dynamic GI visibility rays
and directional ray-traced shadow rays) a rejection is rare (a hidden group
or a non-casting mesh of a mixed model),
so those visibility rays are one any-hit query almost always, where an
all-nearest form would make them a slower nearest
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
header's roots those BVHs' and the walk module composed only where
the frame has portable coverage ([Ray source](shared-contracts.md)).
The scene keeps a material's use list of the models that name it and a
model's list of the instances that name it, or the implementation adds
them where the scene keeps reference counts alone. During ramp-in the
static BVH rebuilds every frame as pending BLASes complete, a cost PR 3,
which restricts the walk to these instances, measures on the streaming
example. Every ray then takes the nearer of its two results,
hardware and portable (a visibility ray is occluded by either), and the
walk keeps its one shared visit budget. An instance whose model has only
ordinary blended or transmissive meshes is in neither. A non-transmitting
blend with a ray cutoff counts as masked in both forms. An instance its material override fades
(Scene records) keeps its model's ray class and its place in the TLAS or
the walk: the shared predicate rejects its opaque meshes' triangles by
its record's flag. A fade never changes BLAS membership.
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
portable walk then covers the pending and left-out instances alone.
The form reaches a device only through error scopes (validation and
internal) around its module and pipeline creation, popped on native by
polling, a scope still pending counting as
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
*Geometry selection (#1121).* Both forms include only meshes with at
least one whole triangle and non-transmitting opaque or masked ray
coverage, including blends with a ray cutoff. When a mesh enters or leaves this set or changes opacity
class, the material's use list identifies the affected models, even
when their overall class stays the same. Rebuild a previously built
model outside the budget before the next traced frame and recreate
affected deforming BLASes even with an unchanged pose, as Wicked
rebuilds on opacity changes (4232–4247). Retry previously excluded
models against the device limits for the new set.
*Structures.* A model that does not deform owns one BLAS, one geometry
per eligible mesh in original order, over the packed vertices' `f32`
positions and the mesh indices where they lie in the ray source,
whose buffer gains `BLAS_INPUT`
(`Float32x3`, which needs no extended format, at the 28-byte stride;
`Uint32` indices), as Bevy builds one BLAS per mesh from its mesh
allocator's slices (`scene/blas.rs` 55–102, 144–171) and Wicked one per
mesh LOD (`wiScene_Components.cpp` 1372–1421). `first_vertex` counts
whole strides, so a mesh's vertex block and a model's range start at a
seven-word boundary ([Prepared geometry](scene-content.md); `scene::ranges`
allocates aligned). Neither level of the portable BVH occupies any of the
4 GiB index-offset space. Ray-enabled scenes retain each rigid model's
prepared BVH on the GPU and reserve instance BVH space as instances are
added. Exceeding either binding limit returns a device-limit error before
replacing live content. No CPU copy or restoration upload is needed for ramp-in,
capacity eviction, a material edit, candidate fallback or turning hardware
tracing off. The scene updates both instance trees for the required
coverage before tracing, even after a frame with a complete TLAS.
Flags `PREFER_FAST_TRACE | ALLOW_COMPACTION`, Bevy's (161–162): a
game changes a rigid model's geometry by replacement, never by refit. A deforming instance owns a BLAS over its deformed positions
(`DEFORMED_POSITION_WORDS`, a 12-byte stride, its range, which its
position slots start, placed at a three-word boundary) and eligible mesh
indices, with the same selection and order. Build it whole after
deformation with `Build` and `PREFER_FAST_BUILD` (wgpu 30 builds
`PreferUpdate` as a full build, `command/ray_tracing.rs` 1106, 1126, so
`ALLOW_UPDATE` buys nothing until it refits). First builds and
incompatible geometry or opacity changes are immediate. Pose-only
rebuilds have an independent eligible-vertex budget. Under contention,
alternate the first admission between nearest and least recently built,
admitting that instance regardless of size, then fill remaining capacity
nearest first. A distant instance (at least 16 posed-bounds diagonals
from the primary eye) may wait one additional submitted traced frame
before becoming eligible. A deferred instance retains its last built
BLAS and matching positions, normals and tangents in a ray-instance
storage snapshot for ray acceptance and hit decoding. Its world
transform remains current. Raster deformation and motion continue
independently. Without storage for a coherent retained pose, rebuild
current geometry immediately. Only submitted traced frames advance
scheduling state. So deforming casters and reflectors are in the TLAS as
moving instances: a deforming instance's entry is written as any
instance's is, though only the hardware path reads it (its inverse pose,
mesh word and optional ray-snapshot addresses), which spares rewriting
every one when the setting turns on, and the predicate and hit decode
take its positions, normals and tangents through its retained ray
snapshot (falling back to the object record's current deformed slot when
no snapshot is held); the portable path still sees no deforming instance
([Deformation](../sgl3d-architecture.md#designs-that-span-stages)). Only models that a
capture-visible instance names are built, never a level of detail and,
under the baseline form, never a predicate instance's model. The TLAS is
built over the capture-visible instances the forms admit (every
non-deforming instance whose model has a BLAS, less the predicate
instances under the baseline form and the all-blended ones, plus the
deforming instances), from their entries: the entry index as the 24-bit
custom index, the pose as the transform and the mask below. The TLAS
is created with a capacity of at least one, so wgpu builds it
even when it holds no instance (wgpu-core 30 sizes its scratch from the
capacity, `device/ray_tracing.rs` 242–255, and skips only a build with
nothing at all to build, `command/ray_tracing.rs` 303–308), and grown
with the entry buffer. After deformation and before early culling, prepare
records at most one `build_acceleration_structures` call for the pending
model and deformed BLASes and any required TLAS build. A BLAS outside
the admitted set can build alone.
*Directional casters (#1122).* Follow Wicked's purpose masks
(`wiRenderer.h` 38–40, `wiScene.cpp` 4749–4794) to avoid intersections
and re-traces through whole non-casters. Each instance carries its
mobility bit (static 1, moving 2). If any eligible mesh's material casts
directional shadows, it also carries the corresponding directional bit
(static 4, moving 8). Static and moving structural instances also carry
the DDGI bit (16) and, for directional casters, its shifted bit (64).
DDGI selects only 16 or 64. Its portable walk visits both roots and skips
leaves without `OBJECT_DDGI` before model traversal, including overflow.
Other queries select just one mobility pair because any overlap
admits an instance. Only `SCENE_SIDES_DIRECTIONAL_BOTH` shifts the requested
kinds left by two, for both query forms and every retry. The portable walk
always takes the original kinds.
Classify this property with the model's eligible meshes on placement,
replacement and alpha or transmission changes. Casting policy belongs
to the authored material. Visibility groups, fades and cut-outs can
remove hits but cannot turn a non-caster into a caster. Keep these
checks and the per-mesh casting test in the shared predicate. Only
mobility counts for static BVH coverage. Keep first-hit termination
(D-160) and judge authored sides in the predicate, including mirrored
and double-sided geometry.
*TLAS reuse (#1125).* Bevy (`binder.rs` 74–81, 265–267) and Wicked
(`wiRenderer.cpp` 5809–5820) rebuild every frame. The scene instead
reuses the last submitted TLAS while its allocation and all admitted
inputs are unchanged. Apply the nearest-first capacity cut every traced
frame. Compare the kept slots in order, including instance identity,
custom index, mask, 3×4 transform (including render origin moves),
referenced BLAS and the deformation revision represented by the admitted
BLAS. An unbuilt pose change alone does not invalidate the TLAS. An
admitted in-place deformation rebuild, replacement or adoption of a
completed compacted copy always invalidates it. A new
allocation needs a build even when empty. Keep `PREFER_FAST_TRACE`
(D-122) and rebuild whole when needed (wgpu 30 implements `PreferUpdate`
as a full build). Only `finish_frame` commits an encoded build for reuse.
Retry abandoned work on the next hardware-traced frame.
A model's BLAS is not built at placement but pending until a
hardware-traced frame, under a budget of eligible vertices a frame (Bevy's
compaction budget of 400 000, `blas.rs` 19–21, serves the builds too),
nearest the camera first, the first pending model always admitted
whatever its size, so a game whose setting is off allocates no BLAS,
and one that turns it on, or installs a world, ramps the
structures in over a few frames rather than one, as the dynamic GI
volume starts its probes (an RD-2 improvement on Bevy, which builds every
extracted mesh in the frame it arrives); the portable walk covers an
instance whose model's BLAS is pending until it is built
([Portable coverage](../sgl3d-architecture.md#designs-that-span-stages)). A replaced model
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
submission ahead of the frame's, outside the frame's pass timings.
What the device cannot hold is left out and counted, never reaching
wgpu's validation: a model whose eligible meshes exceed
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
`diagnostic_resources` ([Diagnostics](shared-contracts.md)), and a scene
on a device without the feature holds none of this.
*Frame specialisation (#1117).* After the capacity cut, the scene reports
whether any admitted instance has masked geometry (including deformed
meshes) and whether any instance remains on the portable walk. A masked
model still pending or left out does not require a candidate loop. With
no masked geometry in the TLAS, even a candidate device uses the
forced-opaque query. Selecting it leaves the device's construction form
and existing BLASes alone. A baseline device and the frame of a candidate
compile failure also use it, retaining committed-hit mask tests.
With zero portable instances the program omits the walk entirely. With
any, it combines the two results under the rules above. Every frame
selects from its own prepared coverage before tracing, including during
ramp-in, eviction, material edits and hardware toggles. All combinations
share the predicate, hit identity, intervals, any-hit policy and
exhaustion rules.
*Bindings and composition.* The TLAS is bound only by the passes that
trace, in each tracing stage's group 3 at one entry
([Bind groups](shared-contracts.md)); the hardware module declares `enable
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
## GPU draw lists and occlusion culling

**Static scatter.** A scatter batch contributes spatial chunks to the camera and opted-in
directional cascade populations. Its immutable placements have no ordinary draw
candidates. The GPU rejects chunks conservatively by the view's clip volume and the
minimum possible pivot distance to the fade eye. Chunk bounds include the placement
pivots, applicable level bounds and the maximum transformed material displacement. A
surviving placement is tested against the distance end and view, and the camera selects
its authored level under the ordinary primary-geometry rule. A placement contributes at
most once to each eligible mesh in a view.

Camera chunks participate in the existing occlusion plan. The early phase may defer a
chunk against the last submitted depth pyramid. The late phase retests precisely the
deferred population against current early depth. A scatter-only camera is a camera with
candidates. Build-only frames defer nothing. Counts and phase state are reset by the frame
encoder. Cascades use the ordinary five-plane caster frustum and no occlusion.

Scatter compaction writes bounded per-view regions and indirect commands with zero first
instance. Every region has capacity for its maximum admitted population. Capacity checks
include all active levels, phases, command storage and the device's dispatch limits. No
invocation walks an unbounded population.

Scatter supplies no software ray-instance entry, hardware acceleration-structure instance,
displaced ray registration or GI emitter. Shared model geometry retains its existing
ownership.

A camera conservatively admits an outlined set’s geometry wherever its maximum projected
ink reach can enter the image or escape occlusion. This applies to chain, candidate and
section bounds and both occlusion phases. It does not change the level-of-detail error,
caster bounds or ray bounds.

The camera's opaque and masked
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
This follows
[NVIDIA's matching raster/ray LOD recommendation](https://developer.nvidia.com/blog/best-practices-for-using-nvidia-rtx-ray-tracing-updated/)
:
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
A single-section mesh's root bounds equal its sole leaf's bounds, so its
invocation appends section 0 directly without repeating the frustum or
occlusion tests that the instance cull already passed (retaining the
zero-section guard). Each multi-section thread tests its section's bounds
as the instance's were (frustum; the camera's phases' occlusion): one that
passes has its draw instance (Scene records:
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
statistics by mobility once it is appended within capacity (camera views
only, gated on `CULL_CAMERA`; cascades never read statistics); one the early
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
invocation walks a mesh's sections serially. The view writes only its live command and statistics prefix in its per-frame
reset (`reset_bytes`), from the scene's set table, each early,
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
(`view/draw_list/gpu/indexed.rs`, [D-163](../decisions.md)) in the same pass,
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
([D-180](../decisions.md)). The camera never draws indexed: its passes
take derivatives, which an indexed draw makes nondeterministic on Apple
GPUs (`GeometryPass::pulled`, #354), WebGPU has no multi-draw, and
wgpu's Metal backend issues an indirect draw a command with no count
draw, so a section a command would cost a call each and compaction the
36–39 MB a view #192 refused ([D-180](../decisions.md)).
The depth-only cascades are bound by the bytes their vertices fetch and
then by their vertex invocations: a slab position is 12 bytes, a ray
source vertex record 28, and a section's 384 pulled vertices are half as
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
0.50–0.53), headroom 1.88–1.94 → 1.31–1.32 (1.32–1.33). In Chrome the walk window 0.79 →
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
**Two phases.** Prepare runs the early phase for the camera and each
directional cascade marked for redraw after deform, skipping GPU cascade
culling where no GPU-drawn set can contribute, and the shadow and opaque
stages draw from their commands. With occlusion culling off, the opaque stage
draws the one set in the form the device gives it, fused or two-pass. While
occlusion culling runs, `Cull` chooses `OcclusionPlan` (`Off`, `BuildOnly`,
`TwoPhase`) before preparing the camera list, keeping late buffers warmed
while enabled (`LatePhase::CapacityOnly` on `BuildOnly`) and setting
`GpuList::late()` only when `TwoPhase` actually executes. On a `TwoPhase`
frame (committed compatible pyramid, previous camera, frustum culling and
candidates), the renderer interleaves the opaque stage's depth part with the
cull stage in either form: the depth part (the fused form's prepass, or the
G-buffer pass) over the early set; the cull stage's late phase, which builds
the pyramid from the opaque depth (Bevy's `downsample_depth.wesl`: R32Float,
the depth rounded down to a power of two, its minimum per texel, the farthest
surface in reversed-Z, so the test is conservative), runs the late instance
cull over the late list, its finalize, then the late section cull over the
candidates it passed and the queue, so a section hidden last frame inside an
instance that was not is tested again; the depth part over the late set,
loading the early one's depth (and the G-buffer pass its targets, with the
anisotropy fallback at `Equal` over both sets where the device needs it); the
cull stage's pyramid, built again from the complete depth for the next
frame's early phase, as Bevy downsamples after its late prepass; then, while
they run, the ray-traced or contact shadow stage; and the lighting part (the
fused pass, or the lighting pass) once over both sets at `Equal`, then the
sky, as Bevy's main pass draws both sets once (`occlusion_culling/mod.rs`
51-61), followed by ambient occlusion; the lighting part draws each set's
early region then its late, in the depth parts' set order. On a `BuildOnly`
frame (first frame, resize, camera cut, or no candidates), early occlusion
cannot defer geometry, so the renderer skips `encode_late`, the late depth
part and late lighting draws, runs any anisotropy fallback after the early
G-buffer pass, and builds the final depth pyramid once for the next frame
(planning passes still discover the late-cull pipeline job under AR-13).
Committed disabled frames release the pyramid texture and its camera bind
group on `finish_frame` while keeping compiled pipelines ready for re-enable
(F-4, AR-14); abandoned disabled frames preserve the committed pyramid.
The setting's cost on continuous frames is therefore the late depth part's
load and store beside two pyramid builds and the culls, measured against the
fused form on both routes (RD-6). Wicked's and Godot's culling has no late
phase: an object occluded a frame ago shows a frame late, which the late
phase avoids. Two-phase culling corrects itself: an instance or a section the
early phase sets aside is tested again late against this frame's depth, so a
pyramid or history that mismatches the frame costs time, never a surface. The
per-frame counts and lists are zeroed by the frame's encoder before the early
phase, so an abandoned frame leaves nothing stale; the pyramid is the cull
stage's history (History), the last executed build's, which an origin move
leaves untouched (screen-space depth, while the previous poses and matrices
the early phase projects with are translated, Scene content).
**Capabilities and fallbacks.** GPU draw lists need what S3D-1 requires
already: compute and indirect execution, core on every backend and in
WebGPU; no feature is requested for them and no device draws these views
another way. Occlusion culling runs on every core WebGPU device (four storage
textures per shader stage, `SUPPORTED_STORAGE_TEXTURES = 4`): devices with
six or more storage textures run the two 6-level SPD passes (mips 1–6, then
7–12 from sampled mip 6); devices with four or five run up to three 4-level
passes (mips 1–4, 5–8 from sampled mip 4, and 9–12 from sampled mip 8) with
identical reduction semantics and `complete_levels` bounds. A pyramid of
fewer levels than a pass writes gives each binding past its levels a 1×1
R32Float stand-in of its own, as the transmission copy's levels do, since
WebGPU refuses a group whose writable bindings alias one texture (#1067); a
device with fewer than four storage textures culls by frustum alone, and the
effective configuration reports it (`View::occlusion_culling_in_effect`). The cull pipelines bind at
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
