# Decisions

Historical rationale, including superseded designs and retired crate names.
Use the [current specs](README.md) for implementation and the
[consumer guide](../docs/README.md) for integration.

- **D-1** SGL is a private library extracted from working games, not a
  shipped product or an application framework.
  Rationale: the four source games already own composition; they need shared
  internals, not a host. The private-distribution framing is superseded by D-24.

- **D-2** The extraction sources are elemental_chaos, shadow-sp, tiny, and
  torchmates. See [architecture](architecture.md).
  Rationale: they were written from scratch with the same under-the-hood
  patterns; consolidating those patterns is the point of SGL.

- **D-3** The game owns composition and gameplay. SGL owns reusable pieces
  extracted from those games.
  Rationale: keep rules and content in the game so SGL stays callable from
  different worlds, tick rates, and process layouts.

- **D-4** 2D rendering is caller-driven wgpu. Games own winit.
  Rationale: every source game already does this; a library loop would fight
  their existing composition.

- **D-5** Networking stops at bounded opaque payloads with reliable-ordered
  and latest-state delivery. The game supplies wire magic, path, and
  subprotocol.
  Rationale: tiny, torchmates, and elemental_chaos already share this seam;
  game messages and identities above it are not reusable.

- **D-6** Prefer one shared implementation over four copies. Extract from
  working game code rather than inventing a layer for a hypothetical consumer.
  Rationale: the source games are the proof a pattern is useful.

- **D-7** Rust 2024, wgpu, and winit are the 2D rendering foundation. Native net
  I/O is synchronous from the game's point of view. Games may keep using RON
  and postcard for their own data and messages.
  Rationale: that is what the source games already run.

- **D-8** The canvas renderer lights and composites in gamma space by default
  for Godot parity; `LightingSpace::Linear` is the opt-in linear contract —
  world sprites are decoded sRGB→linear on sample into an `Rgba16Float`
  albedo, the canvas modulate, light colors, `energy`, and world instance
  colors are taken as linear, the composite encodes to sRGB once, and the
  screen channel, letterbox blit, and scene capture are unchanged.
  Rationale: elemental_chaos was tuned against Godot's gamma-space 2D
  pipeline, while shadow-sp's light/dark tuning is authored in linear, where
  an ambient brightness of 0.003 means something entirely different.

- **D-9** The specs are the contract SGL is tested against. Requirements in
  `core.md`, `client.md`, `rendering.md`, `sgl3d.md`, `netcode.md`, and `content.md` list
  the behaviours games rely on; a behaviour is removed or changed by editing
  the spec first, not by letting a game's breakage report it.
  Rationale: the source games kept SGL honest by accident; a listed contract
  keeps it honest on purpose and lets tests stand in for the games.

- **D-10** Superseded by D-13. Previously selected Three.js/TypeScript
  presentation with Rust/WASM gameplay for browser and Electron clients.

- **D-11** Superseded by D-13. Previously extracted GLB instancing, animation,
  and resource cleanup into the private `@sgl/three` package.

- **D-12** Native 3D clients use Rust/wgpu through `sgl-3d` (SGL3D), extracted
  from Hyperdrive into SGL by owner direction on 2026-09-13. The game owns its
  executable, window/input, simulation, camera policy, art, UI, and persistence.
  SGL retains the proven renderer and imported FidelityFX component, with their
  numerical/reference validation and explicit fidelity settings. Existing 2D
  APIs keep their paths.
  Rationale: share the implemented native rendering boundary while keeping SGL
  a game-composed library. No editor, ECS, separate engine, or new gameplay
  language is part of this decision. See [SGL3D](sgl3d.md). Its platform
  wording is superseded by D-20 and its 2D path clause by D-21.

- **D-13** Remove the Three.js renderer from SGL by owner direction on
  2026-09-13. Delete `@sgl/three`, the Hearthfield browser/Electron demo and
  its Rust simulation/server, their specifications, dependencies, and tooling.
  SGL3D remains the 3D renderer; `sgl-client` and browser transport remain.
  Rationale: retire the Three.js consumer path completely. Native shader ports,
  lookup data, independent rendering references, and their upstream notices
  remain part of SGL3D's numerical validation; they do not provide an SGL
  Three.js renderer or require Three.js in the workspace dependency graph.

- **D-14** Owner course correction, 2026-09-26: SGL3D optimizes for a
  modern-looking, fast game. Its rendering development rules (RD-1–RD-7) and
  roadmap replace the reference-conformance (RC-1–RC-5) and rendering-validation
  (RV-1–RV-4) contracts, the AMD SSSR fidelity contract and per-feature evidence
  records. Work builds foundations first, ports proven permissively licensed
  implementations, deletes superseded paths, and keeps checks proportionate.
  This supersedes the validation clauses of D-12 and D-13.
  Rationale: weeks of conformance work on narrow mechanisms produced little
  visible quality or speed; the missing foundations (light culling, temporal
  anti-aliasing, motion blur, GI) matter more, and proven open-source
  implementations already exist.

- **D-15** Owner decision, 2026-09-28: SGL3D's screen-space reflections are a
  1:1 port of DiligentFX's SSR (`diligentfx`, `sgl-diligentfx`), composited by
  confidence over each receiver's probe and sky specular. The AMD FidelityFX
  SDK port, its wgpu backend, oracle and adapter are removed, superseding the
  FidelityFX clause of D-12. Its tracing remains, inside DiligentFX.
  Rationale: DiligentFX is AMD SSSR with a confidence output and an
  energy-preserving denoiser, and it follows the pipeline the other open-source
  engines share. AMD's denoiser removes bright narrow reflections by design, and
  its output has no confidence to composite over per-pixel probes.

- **D-16** Owner decisions, 2026-09-28, amending D-15: SGL3D itself runs
  DiligentFX's SSR and TAA from the `diligentfx` port. One post-effect context
  serves both, as in Diligent's Hydrogent renderer.
  - SSR is a `PostProcess` setting. The `sgl-diligentfx` adapter and the
    consumer-installed reflection method are removed.
  - TAA is on by default at High, with the frame rendered jittered as
    Hydrogent does. The Stevecraft TAA is removed. TAA rejects history where
    motion changes between frames, as its constant documents and Godot does,
    not by speed as upstream's code does, so fast racing motion keeps its
    history (DFX-14). Amended 2026-10-05 (#93): the 4-pixel limit left the
    near field without history at racing speed, so TAA follows Godot's TAA
    itself. A steady motion difference keeps Godot's history weight, 0.9375
    less 0.01 per pixel beyond 2.5 (0.69 at 27.5 pixels), and history is
    clipped towards the neighbourhood mean within a box of at most 1 standard
    deviation that narrows to none at 2 % of the screen per frame. Fast
    motion looks antialiased and softer, with slightly more trailing at speed
    (about 0.05 % to 0.3 % of the previous frame at 30 and 60 Hz on
    Hyperdrive's route). Still pixels take the same box, at most 1 deviation
    instead of 2.5, which changes D-17's still-pixel history (DFX-19).
  - Probe captures include area-light emitters, as in Frostbite and Wicked.
    Reflections then count a fixture's emission alongside its light's analytic
    highlight.

  Rationale: TAA and SSR are designed to share one context, and on-by-default
  TAA must live in SGL3D. Including emitters in probes keeps SSR hits and
  misses consistent, the choice the documented engines share.

- **D-17** Owner decision, 2026-09-29, amending D-15: screen-space reflections
  are pluggable. `settings::ReflectionMethod` selects DiligentFX's SSR or
  Godot's (4.7.2-stable, ported in `crates/sgl-3d`), and hardware ray tracing
  will be another method. Each returns premultiplied radiance and confidence
  for the same composition.
  - DiligentFX traces each lobe's peak (`GGXImportanceSampleBias` 1) and its
    temporal pass keeps Wicked Engine's 0.95 of history.
  - TAA keeps a longer history at still pixels and does not reject them by
    depth, as Bevy's TAA does (DFX-19). Since D-16's 2026-10-05 amendment,
    that history is clipped within clamp(1188 / height, 0.75, 1) standard
    deviations of the neighbourhood mean: Bevy's 1σ clip up to 1188 rows,
    tighter above (#94).
  - Static probe captures draw only the visibility groups the frame selects,
    as a reflection probe's culling mask does, so a game can leave near
    fixtures out of probes their proxy cannot place. D-16's emitters stay in
    probes whose proxy holds them.
  - Owner request, 2026-09-30: the methods are named Crystal (DiligentFX's)
    and Velvet (Godot's), not after their sources, since each combines
    several; the package README credits them.

  Rationale: one stochastic ray per pixel left blotches on the glossy,
  normal-mapped road that DiligentFX's denoiser held, and TAA's depth test on
  jittered depth made sub-pixel lights blink while stopped. DiligentFX's
  lobe-peak reflections are sharp; Godot's blur with roughness. Both have
  trade-offs, so the game offers both.

- **D-18** Owner decisions, 2026-09-30: with screen-space reflections proven,
  SGL3D fills in its fundamentals, lighting and shadows first. It gets an
  explicit internal architecture ([SGL3D architecture](sgl3d-architecture.md))
  with its AR rules, and the existing code is restructured to it before
  further features. The restructure may reshape the public API: `Scene` keeps
  content and a `Renderer` owns the frame, with the games updated in paired
  changes.
  Rationale: features were added without a design for how they fit together,
  so two large objects each came to own a part of everything; lighting and
  shadows built on that would entrench it.

- **D-19** Owner decision, 2026-09-30, amending D-15: AMD FSR2 is an
  antialiasing choice beside TAA, with the SDK's quality modes. The FidelityFX
  core, SPD, wgpu backend and dev-only oracle are restored as a 1:1 port for
  it; SSSR and its denoiser stay removed.
  Rationale: FSR2 antialiases like TAA while upscaling, which buys frame time
  on every backend.

- **D-20** Owner decision, 2026-10-04: the browser (WASM + WebGPU) is a
  first-class SGL3D target, equal to native. 3D clients use Rust/wgpu through
  `sgl-3d` on either. SGL3D and the ports it runs (`diligentfx`, `fidelityfx`,
  `fidelityfx-backend-wgpu`) build for `wasm32-unknown-unknown` with wgpu's
  WebGPU backend in the required check, and the browser lane, also part of
  the required check, renders SGL3D on
  WebGPU. Platform differences stop at what the browser forces (no clock, no
  file system, no blocking readback), handled by typed inputs and by the
  effective configuration's reported fallbacks. WebGL2 stays unsupported:
  SGL3D requires compute ([S3D-1](sgl3d.md)). This supersedes D-12's
  native-only wording.
  Rationale: SGL3D supported the browser from the start; the native-only
  framing came in with its extraction from Hyperdrive on 2026-09-13 and spread
  through the specs.

- **D-21** Owner decision, 2026-10-04: rename `sgl-client` to `sgl-2d`. It
  renders 2D games and the HUD and UI drawn over an SGL3D scene. This
  supersedes D-12's clause that existing 2D APIs keep their paths. Games
  move to the new name when they next bump their SGL revision; keeping
  `package = "sgl-2d"` under their `sgl-client` dependency key preserves
  their `sgl_client::` paths.
  Rationale: the other packages are named for what they provide, and
  `sgl-3d` is client code too. "Client" read as the legacy 2D path, while
  3D games such as Hyperdrive draw their HUD with it.

- **D-22** Owner decision, 2026-10-04: the FidelityFX FSR2 port leaves this
  repository. Its core, wgpu backend and oracle live in their own repository
  and are published on crates.io as `sp-fidelity` and `sp-fidelity-wgpu`,
  which SGL3D depends on. This supersedes D-19's in-repository port and the
  `fidelityfx` crate names in D-20; FSR2 as an antialiasing choice is
  unchanged.

- **D-23** Owner decision, 2026-10-04: rename `diligentfx` to `sgl-post-fx`
  and maintain it as SGL's effects library in this repository. DiligentFX is
  the origin of its SSR, TAA and shared context, not a feature-set limit or
  1:1 conformance contract. This supersedes D-15's fidelity requirement for
  that code; D-22's external FidelityFX dependency remains unchanged.
  The library follows RD-2, retaining attribution, licences and useful
  algorithm notes in `PROVENANCE.md`. GPU effects remain independent of
  SGL3D; `sgl-3d/src/view/post_fx.rs` owns scene and frame integration for
  Crystal SSR and TAA. Direct consumers use package `sgl-post-fx` and Rust
  path `sgl_post_fx`; SGL3D's rendering behavior and settings are unchanged.
  Rationale: these effects already combine fixes and enhancements from
  multiple implementations. Their development serves SGL3D, and preserving
  upstream equivalence would constrain that work. Separate publication can
  be considered when another consumer needs it.

- **D-24** Owner direction, 2026-10-04: prepare Steve's Game Library (SGL)
  for open-source use, with AI coding agents as its primary consumers and
  authors. Keep the name and game-owned composition. The root README is for
  people; a concise consumer guide routes agents to package docs, examples,
  and contracts. Contribution guidance must work without private games or
  machine-local paths. This supersedes D-1's private-distribution framing;
  Git/local consumption and disabled crates.io publication remain unchanged.
  Rationale: make the reusable library approachable to others while retaining
  the explicit boundaries that let agents build and maintain games with it.

- **D-25** Owner direction, 2026-10-04: publish SGL's current tracked snapshot
  as `stevepryde/sgl` with fresh Git history, retaining all licences and
  provenance. Reset the six library crates to `0.1.0` and prepare them for
  crates.io; the owner performs registry publication. Examples remain
  unpublished. This supersedes D-24's disabled-publication clause. D-68
  supersedes the owner-publishes clause.
  Rationale: give the public library a clean starting point and let games
  consume versioned registry packages as well as Git and local dependencies.

- **D-26** Owner direction, 2026-10-04: SGL evolves for games maintained by
  AI coding agents. Breaking releases are acceptable when they improve the
  library; minimizing consumer edits is not a reason to retain obsolete APIs
  or add compatibility shims. Every consumer-visible update carries actionable
  migration guidance in [CHANGELOG.md](../CHANGELOG.md). Games depend on SGL with
  ordinary version requirements, commit `Cargo.lock`, and move to a new minor
  version deliberately; Git consumers reference a commit `rev`.
  Rationale: agents can migrate game code as the library improves; explicit
  upgrade instructions and opt-in dependency updates make that practical.

- **D-27** Owner direction, 2026-10-05: the browser stays a first-class SGL3D
  target in that it is maintained: SGL3D builds for it and renders on it in
  the required check, and a game runs on it. It is not a feature-parity
  target. Native supports everything the device can do; where a feature or
  speed-up is not feasible in the browser, the browser takes a fallback or
  goes without it, reported through the effective configuration. A native
  feature or optimisation is never held back for browser parity. This
  supersedes D-20's "equal to native" and its limit of platform differences
  to what the browser forces.
  Rationale: the browser is a target to keep working, not a ceiling on
  native.

- **D-28** Owner direction, 2026-10-05: hardware ray tracing is opt-in.
  `Settings::hardware_ray_tracing` is off by default and no preset turns it
  on; a game that wants it requests the device's feature
  (`graphics_device::ray_tracing_features`, with wgpu's experimental token)
  and turns the setting on. This supersedes the default of on in the design
  of roadmap 13 (#174), and later changes keep it. Ray-traced shadows, which
  need it, follow it: `Settings::ray_traced_shadows` is a `bool`, off by
  default and in every preset, superseding the design's `Preset` that would
  have resolved them on at High once their denoiser landed.
  Rationale: wgpu 29 marks its ray queries experimental, so a game takes
  them on deliberately.

- **D-29** Owner direction, 2026-10-06 (#204): the ray-traced shadow
  denoiser's cheaper form is a setting, not the default:
  `Settings::ray_traced_shadow_quality` Low filters the directional light's
  shadow alone, in two passes, and leaves the local lights to the temporal
  blend; High, the default on the High preset, keeps the four denoised
  slots and three passes; the Low preset takes Low unless the game sets
  High. A saving that leaves the image as it was, within one 8-bit step,
  needs no setting: High filters the directional light's alone whenever no
  local light holds a denoised slot.
  Rationale: Low looked nearly as good in the owner's comparison for about
  1 ms a frame less, so a game chooses it, or takes it with the Low
  preset; the High preset keeps the look. Which slots each quality filters
  is superseded by D-101: both filter every slot, Low in fewer passes.

- **D-30** Owner direction, 2026-10-06 (#226): hardware ray tracing is an
  optional luxury, never a requirement. No SGL feature requires it: every
  feature that uses it has a path without it, which its design states.
  Dynamic GI and world-space reflections (`Moving` and `All`) trace the
  portable BVHs without it. Ray-traced shadows' path without it is the
  shadow maps, which then shadow everything: a portable trace of their rays
  was measured and not taken, the owner keeping it only if it was usable.
  On an Apple M5 natively on Metal (release, 1920×1080, the rays at half
  resolution; medians), over 1000 props the portable shadow rays took
  1.16 ms with the sun alone and 2.27, 4.32 and 6.93 ms with 3, 8 and 15
  local lights, against 0.49, 0.70, 1.02 and 1.47 in hardware: about
  0.38 ms a local light against 0.065. The feature then cost 2.6–9.1 ms a
  frame over the maps, against 1.9–3.7 in hardware. On the consumer's
  route (Hyperdrive's Meridian at High, 1721×1080) the portable rays took
  8.5 ms median and 92 ms at the 95th percentile, against 2.1 and 13.6 in
  hardware, and the frame 23.0 and 112 ms against the maps' 13.9 and 15.6.
  The sun alone is the one case that might be usable without hardware
  ray tracing (2.6–2.9 ms over the maps on the props), unmeasured on the
  consumer's route; it is built only if the owner asks.
  Rationale: almost no games use hardware ray tracing, so no feature may
  depend on it; a software path too slow to use adds nothing over the
  fallback a feature already has.

- **D-31** Owner direction, 2026-10-07 (#241, #246): a low minimum and a
  raised ceiling for what SGL3D binds. Asked whether to raise S3D-1's floor
  of sampled textures per stage from 21 to 31 for new material maps: "Can
  we make it optional? Low minimum, raise ceiling?"; then "core should use
  16 texture slots so that it works on more devices" and "or a basic
  option with 16 is fine too". S3D-1's floor becomes WebGPU's default
  limits, 16 sampled textures per stage among them, and a device takes
  one of two binding tiers by its `max_sampled_textures_per_shader_stage`:
  `Basic` below 48, with a basic look, and `Extended` at 48 or more,
  Dawn's upper tier, with every binding
  ([Binding tiers](sgl3d-architecture.md#designs-that-span-stages)),
  reported by `Renderer::binding_tier`. Mobile is neither targeted nor
  excluded: "I don't currently support mobile, though I don't want to
  explicitly not support it either". Mobile GPUs take a tier by the same
  limit, and no mobile-specific work is done.
  Plan: #241's first change (#251) tiered group 2: on `Basic` the
  anisotropy map, and every map #242–#245 add, gives way to its factor.
  Its second change (#246) tiered lit group 0, `Basic` dropping the
  lightmap's and irradiance atlas's directionality and dynamic GI, each
  reported, and moved S3D-1's floor to WebGPU's defaults.
  Rationale: two tiers, not three. Chrome's Dawn offers 16 or 48, so it
  never sits between them; wgpu 30's Metal offers 96 on macOS and Apple6
  and later and 72 on Apple4 and Apple5, and DX12 at resource binding tier
  2 or above, which wgpu requires, is far above 48. The devices between 21
  and 47 are iOS GPUs older than Apple4 (23 in wgpu 30) and Vulkan drivers
  whose `maxPerStageResources`, which wgpu shares among several limits,
  lands there. A middle tier at 21 would keep today's look on those few at
  the cost of a third layout, provider and boundary test, where AR-3 and
  AR-11 favour fewer variants and the owner accepts a basic look at the
  floor.

- **D-32** Owner decision, 2026-10-07 (#248): SGL3D's lighting model is a
  defined hybrid of references, chosen after comparing its shading with
  three.js r185, Filament ef1a133, Bevy 9d12036, Godot b130438, Wicked
  4323a33 and the Khronos glTF Sample Renderer:
  - material meaning (F0, F90, layering order and extension semantics)
    follows glTF 2.0 and its KHR extensions, with Khronos's sample renderer
    as the reference;
  - core shading maths and energy treatment follow Filament, ported from
    Bevy's WGSL where Bevy follows Filament;
  - an extension lobe that Filament lacks, or defines differently from KHR,
    follows three.js r185;
  - rectangle lights follow Bevy and ltc_code.

  Every indirect irradiance source (the environment's diffuse light, the
  hemisphere fill, lightmaps, irradiance atlas charts, ambient cubes and
  both volumes) lights a surface by one rule. Two additions follow the same
  references: glTF's diffuse coupling, which dims a dielectric's diffuse
  under each light by the Fresnel its specular takes, and sized highlights,
  Karis's representative point for a point or spot light's radius and the
  directional light's disc.

  Three departures from those references, each measured against f64
  integrals:
  - Direct light's multiple scattering takes the environment's own gain,
    Fdez-Agüera's 1 / (1 − F_avg (1 − E)) as three.js's
    computeMultiscattering and Khronos's getIBLGGXFresnel apply it, in place
    of Filament's 1 + F0 (1 / E − 1), so direct and environment light agree
    on every channel. The two are equal for a white metal; on coloured rough
    metals Filament's factor reflected up to 19% more than Kulla and Conty's
    (iron at roughness 1, gold's blue up to 16%), where Fdez-Agüera's stays
    within −6% to +4%.
  - The DFG table is Bevy's 64 × 64 one. three.js's 16 × 16 holds no
    roughness above 0.969 or N·V below 0.031, so a white metal under direct
    light reflected only 0.89 of a white furnace at roughness 1; Bevy's
    keeps it within 0.5% up to roughness 0.95 (N·V from 0.05) and within 3%
    at 1.
  - Sized highlights take Karis's representative point and normalisation
    (α/α′)², with the light's cone widening α taken into half-vector space
    by its Jacobian 1 / (4 l·h) (Walter et al. 2007): α′ = α + r / (2d √(l·h)),
    where Karis's α + r/2d holds at normal incidence only. Against f64
    integrals of GGX over the sphere, from roughness 0.045 to 0.5, sizes
    from the sun's to a fifth of the distance and light elevations from 0.2
    to 1.45 rad, the energy a smooth metal reflects is 0.80–1.02 of the
    sphere's with the Jacobian (and 0.50–0.98 of its radiance along the
    mirror of a smooth surface), 0.84–7.3 with Karis's widening (about
    1 / cos of the elevation: 3.7 at 1.3 rad) and 0.51–6.0 with Bevy's full
    function, whose `specular_fix_remap` and solid-angle factor are not
    taken. The directional light's disc is a sphere at unit distance whose
    radius is the disc's: Bevy shades no sun disc, and Filament's and
    Frostbite's, without the normalisation, reflected 4–16 times the sun's
    energy on the smoothest surface.

  Rationale: the three.js-derived direct-light multiple scattering lost
  energy (a rough white metal reflected 0.90, 0.84 and 0.72 of a white
  furnace at roughness 0.5, 0.75 and 1.0) and disagreed with the
  environment's, and indirect diffuse was weighted by its source; one named
  reference per concern fixes them at their cause (S3D-5) and tells later
  changes which engine to port from.

  Sheen and diffuse transmission (#245, Mission Control's decision on its
  design review):
  - KHR_materials_sheen follows Filament ef1a133 whole, which implements
    it: the Charlie distribution with Ashikhmin's (Neubelt's) visibility,
    its directional albedo E in the DFG table's blue channel from
    Filament's own generator (`DFV_Charlie_Uniform`, ported as
    `scripts/sheen-dfg.ts`), and the base scaled by 1 − max3(sheen) E at
    the view under lights and the environment alike, beneath the coat (KHR
    layers the coat over the sheen). three.js r185's lobe is Filament's;
    its analytic E, `IBLSheenBRDF`, is a fit within 0.146 of the
    Charlie–Kulla albedo and 0.24 of the Charlie–Ashikhmin one for N·V and
    roughness from 0.25, and missed them by up to 2.4 below; paired with
    the Ashikhmin lobe, a white sheen over a white Lambertian reflected up
    to 1.24 of a uniform sky of directional lights (3.4 at N·V 0.02 and
    roughness 0.1), so it is not taken. KHR's min of the view's and each
    light's scaling is not taken either: the view's alone keeps lights and
    the environment one model.
  - Three departures: the scaling is clamped to 0–1, since E exceeds 1
    below N·V 0.1 at roughness below 0.3 (to 10.7 at the table's smoothest
    grazing texel), where Filament leaves it unclamped; the indirect lobe
    is the albedo at the view times the irradiance, as three.js r185 lights
    it, where Filament and Khronos's sample renderer take prefiltered
    radiance, so every indirect source lights it by the one rule, it needs
    no G-buffer channel, and ambient occlusion occludes it linearly with
    the diffuse share; and a rectangle light takes no sheen, as three.js
    r185's takes none, Filament having no rectangle lights.
  - Beneath a sheen the G-buffer's F0 and F90 hold the base lobe dimmed at
    the camera's view, which scales the split sum's single scattering
    exactly, so source completion needs no channel for it; ambient
    occlusion's multi-bounce tint reads the dimmed F0.
  - KHR_materials_diffuse_transmission takes KHR's meaning, its colour and
    the dielectric's Fresnel at the light's mirror image (the Khronos
    sample renderer's), where Bevy 9d12036 colours the lobe with the base
    and leaves it uncoupled, and Bevy's back lobe: a Lambertian about the
    reversed normal, each light's shadow looked up on that side, and that
    side's ambient light. Departures: Bevy's opt-in back-side shadow is
    always taken; the back side's ambient light is occluded by neither the
    material's occlusion nor the frame's, as Bevy leaves it, where the
    Khronos sample renderer applies the occlusion map to it; a lightmap
    holds one side's light, so one without directionality, and every
    lightmap on the Basic binding tier, gives the back side the front's;
    and the ray-traced shadows' mask holds the camera surface's own side,
    so the back side takes the maps. With KHR_materials_volume the back
    lobe lies the volume's thickness behind the surface, as Bevy places it,
    the thickness in world metres the mean of the pose's axis scales, as
    the Khronos sample renderer takes it for diffuse transmission, and is
    attenuated over it by Beer-Lambert's law, as that renderer attenuates
    it; each light's direction and fall-off stay the surface's, where Bevy
    takes them at the back lobe's point.

- **D-33** Superseded by D-94. Owner direction, 2026-10-08: SGL has no
  physics engine; games choose their physics. Most games, and especially
  multiplayer ones, use custom arcade physics, in 2D on
  `sgl_core::collision`; a rigid-body engine (Rapier, as the game's own
  dependency) is for games whose play is simulated physics. SGL builds
  physics only where it brings a significant benefit.
  Rationale: Rapier made the owner's driving game handle worse than arcade
  rules; designed handling, prediction and rollback come easier from rules
  written for the game.

- **D-34** Decision, 2026-10-09 (#268): reliable delivery has four
  independent lanes (`RELIABLE_LANES`), each exact and in order, unordered
  across lanes, sharing a connection by weighted deficit round robin only;
  there is no strict priority. Every fragment is charged one fragment,
  since each takes one datagram or frame, so a backlogged lane sends its
  weight in fragments per round and the gap between two of its fragments is
  at most the other lanes' weights. On UDP each lane has its own sequence
  space, window and retransmission, as ENet channels, GameNetworkingSockets
  lanes and QUIC streams do, so loss on one lane never delays another;
  WebSocket lanes share the TCP stream, keep admission per lane and bound
  the application's interleave to one 16 KiB fragment. A long message's
  first fragment declares its total, checked against the cap before
  anything is buffered; there is no reassembly stall timer, since
  keepalives decide liveness, the ARQ progress and the caps memory. Both
  wire formats move to version 2 without negotiation: UDP carries a lane
  acknowledgement mask in the kind byte's high nibble and only the
  acknowledgements that fit, so `MAX_LATEST_STATE_BYTES` stays 1168 while
  reliable fragments shrink to 1150 to carry all four; WebSocket gains flags
  and lane bytes (an 18-byte header) and 16 KiB frames.
  Owner direction, 2026-10-09: the same change adds a third delivery
  class, `Delivery::Unreliable(Lane)`, superseding D-5's two-class scope.
  Unreliable means never retransmitted or fragmented (at most
  `MAX_UNRELIABLE_BYTES`, 1168) and unordered, delivered at most once (UDP
  receivers drop network duplicates by a per-lane sequence and a
  1,024-message window, as ENet's unsequenced packets do). The sending side
  never discards an accepted message of any class while the connection
  lives: overproduction is refused with `WouldBlock` from a bounded
  per-lane queue, an unsent UDP message waits for a later flush, and
  WebSocket sends every unreliable frame in its lane's schedule under the
  existing pacing. A receiver that is not polled drops its oldest unpolled
  unreliable messages, as a full UDP socket buffer does; reliable overflow
  still closes the peer (Mission Control's decision on review, so a slow
  poller is never disconnected for unreliable traffic on any transport). A
  lane's unreliable messages share its quantum, taking turns with its new
  reliable fragments.
  Rationale: the issue requires progress for every lane, which strict
  priority does not give (GameNetworkingSockets documents that lower
  priorities are starved); 8:1 reproduces Stevecraft's scheduler as a game
  setting, not a default. Keeping the latest-state cap avoids breaking games
  that size snapshots to it. Games send position-style data unreliably
  expecting most of it to arrive, as on UDP; dropping it at the sender
  under backpressure would starve them on WebSocket for as long as a
  backlog lasts.
- **D-35** Owner direction, 2026-10-09 (#272): SGL3D extends to what a game's
  surfaces need through the game's own shaders, not a water category or a
  second renderer. A game adds a WGSL module (`Scene::add_shader`) that
  defines a vertex function, a surface function and a parameter block over
  SGL3D's contract; a material names it, and SGL3D composes it into its own
  geometry and caster programs (`shading::programs`), validated when it is
  added so no pipeline created from it later fails. The vertex function runs
  in every raster pass's vertex shader after skinning and morphing, not in
  the deform stage, which would make every shaded instance a moving one
  with its own vertices and no cache (Godot b130438's `vertex()` in every
  pass variant, Filament ef1a133's `materialVertex()`, Bevy 9d12036's
  material vertex shaders); motion comes from a second evaluation with the
  last submitted frame's time, parameters, instance data and pose, as
  Godot's motion-vector variant does; culling grows by a per-material
  displacement bound, as Godot's `extra_cull_margin`; scene colour reaches
  a surface only through SGL3D's one transmission path, which the surface
  function drives per fragment; the opaque depth reaches the blended draws'
  surface functions on the Extended binding tier alone; rays, bakes and
  static shadow layers see the rest geometry and the plain material, as in
  every reference engine; and a game's loops are counted loops within a
  per-call budget, AR-12's form for code SGL3D does not write. SGL3D ships
  no water, wind or glass: those equations are the game's, and the examples
  carry their own. Rationale: one renderer serves every game's surfaces
  without game categories in the library (S3D-2, AR-6), each feature of the
  standard pipeline (shadows, reflections, transmission, temporal
  antialiasing) sees the same surface, and the composition follows the
  reference engines' established practice (RD-2).
- **D-36** Decision, 2026-10-09 (#269): the reliable message cap is a
  setting, `ReliableConfig::max_message_bytes` (default 64 KiB, ceiling
  16 MiB), not a constant; the receiver's cap governs, so both ends set the
  same one. Transports fragment and reassemble: the sender keeps each
  message whole and sends ranges of it, and the receiver checks the declared
  total before buffering and grows its buffer with what arrives (at most
  twice what has arrived), never past the total. Outbound, a lane holding no bytes admits one message of
  any size up to the cap, as a send larger than `SO_SNDBUF` still proceeds
  and GameNetworkingSockets refuses on bytes already queued rather than on
  the message's own size. Inbound, a lane holds one message larger than its
  `inbound_bytes` beside smaller ones, rather than one only when empty: a
  receiver that returns everything a poll completed (the UDP endpoint) or
  cannot stop reading (threaded ingress, the browser) would otherwise close
  a healthy peer whose large message is followed by a small one before the
  next poll. Native WebSocket stops reading a connection whose lane is full
  until `poll` makes room (Mission Control's decision): WebSocket may be
  slower than UDP, never weaker. The browser API has no read backpressure,
  and a receiver-advertised window would change the wire format, so a
  browser game sizes its inbound bounds instead.
- **D-37** Decision, 2026-10-09 (#270 follow-up): `FixedClock` accumulates
  exact `Duration` time with the step `Duration::from_secs_f64(1.0 / hz)`,
  not `f32` seconds. Rationale: a game timing frames with `Duration` must get
  the same tick counts from SGL's clock as from its own integer clock; `f32`
  rounding ran 0 ticks on a first 1/30 s frame at 30 Hz and dropped 141
  steps of a 5 s stall instead of 142. The cross-target clock fixture in
  `tests/sgl-core/tests/parity.rs` was regenerated with whole-nanosecond
  inputs (its final `alpha` changed; the step count did not).
- **D-38** Decision, 2026-10-09: UDP receivers pace a sender instead of
  closing it. A lane that cannot take its next completed message (its
  inbound bounds, or the endpoint's per-poll global message ceiling) keeps
  the fragment that would complete it at the front of its receive window,
  unconsumed and unacknowledged, and reports it held, so the sender's
  window closes and its `send` returns `WouldBlock`. The threaded server
  polls its endpoint within the room its ingress has left, so its worker
  no longer acknowledges past what the caller can hold. The six-byte
  acknowledgement is kept: the window shrinks from 33 fragments in flight
  to `WINDOW` (32), and the freed bit 31 says HELD (UDP version 3). A held
  fragment is neither resent, counted toward retry exhaustion nor timed
  for RTT, and keepalives decide liveness meanwhile, as TCP keeps a
  connection open while a receiver answers its zero-window probes
  (RFC 9293 §3.8.6.1) and QUIC blocks a sender by flow control without
  loss recovery (RFC 9000 §4). The sender's window starts at the
  cumulative acknowledgement, as TCP's SND.UNA does, since a fragment the
  receiver buffered out of order may become the one it holds. Rationale: a
  transport may be slower, never weaker, and a healthy peer is not closed
  for local saturation (D-36's WebSocket read backpressure); on UDP
  `InboundOverflow` now means only the endpoint's global inbound byte
  ceiling.
- **D-39** Decision, 2026-10-09: a UDP flush packs reliable fragments,
  unreliable messages, latest state and acknowledgements into datagrams of
  up to `MAX_DATAGRAM_BYTES`, as ENet packs commands and QUIC frames into
  one packet; the per-item framing already allowed it, so the wire is
  unchanged. Items keep the lane schedule's order and a datagram closes
  only when the next does not fit, so the scheduler still charges each
  item once whatever its size (amending D-34, whose reason was one datagram
  per item): charging items rather than bytes keeps the gap bound in items
  and so in datagrams, and keeps one unit for UDP items, WebSocket frames
  and memory messages; a lane of many small messages beside bulk takes a
  weight for its rate. Latest state leads each flush's first datagram
  instead of reserving one. With a lane's whole window able to ride one
  datagram, a single lost acknowledgement left the sender waiting for the
  receiver's keepalive and inflated its round-trip estimate until the lane
  stalled under 20 % loss, so a lane acknowledges an arrival in the next
  two flushes. The simulator's `lane_loss_per_10k` removes a lane's items
  rather than the datagram, since a bulk fragment can now share one with
  another lane's message.
- **D-40** Decision, 2026-10-09: WebSocket latest state waits only for the
  lane frames flushed with or before it, keeping that order (the state
  never overtakes events the game flushed first) but no longer waiting
  behind frames flushed later. Behind every released lane frame, it never
  left while a producer kept a bulk lane full, and a newer `send` after a
  flush withheld the flushed state. Each released state keeps its flush's
  generation; one with nothing flushed after it is dropped when the next is
  released, so the queue holds at most one state more than the lanes have
  queued generations. It is not a barrier: while it waits, lane frames
  flushed later may leave first, since holding them would make one lane's
  long message hold every lane back by more than one fragment. Within one
  poll a receiver could not see that order anyway: `pop_inbound` returns
  lane messages before the latest state (#311).
- **D-41** Decision, 2026-10-09 (#283): a game's blended volume measures its
  optical path from three depth layers SGL3D draws of the volumes whose
  shader reads it, each over a copy of the opaque depth: the nearest entry
  face, the nearest exit face and the nearest exit behind it at each pixel;
  `scene_volume_path` returns the length along the view ray and what bounds
  it, on the Extended tier behind `Settings::volume_paths` (on by default;
  it costs only frames that draw such a volume: three depth passes over its
  meshes with three copies of the opaque depth, and three render-size depth
  targets held from then until the setting is off). The reference engines
  take a volume's thickness from its material (KHR_materials_volume's factor
  and map, which glTF has rasterisers bake and ray tracers replace by the
  traced distance; Bevy 9d12036, Filament ef1a133 and three.js r185 read it;
  Godot b130438 has none) or measure water below a plane (Wicked 4323a33
  `oceanSurfacePS.hlsl`), which a finite volume is not; the opaque depth
  behind a surface (#272) bounds the path only from above. The exit layer is
  the back-face depth of Wyman's refraction (*An Approximate Image-Space
  Approach for Interactive Refraction*, SIGGRAPH 2005), whose view-ray term
  the path is, as Oliveira and Brauwers apply it to deforming meshes
  (*Real-Time Refraction Through Deformable Objects*, I3D 2007); SGL3D adds
  the entry layer, so a face seen from inside measures from its entry or the
  eye, and one depth peel of the exits (Everitt, *Interactive
  Order-Independent Transparency*, NVIDIA 2001), so a volume behind
  another's far side, or a concave volume's second part, measures its own
  exit; a third crossing, or an exit behind another exit, is reported
  `VOLUME_HIDDEN`, with an upper bound as its length, rather than given that
  bound unmarked. Nearest-face layers need only the depth test, where
  summing signed depths along the ray would count volumes the nearest hides
  and need 32-bit float blending, optional on WebGPU. The passes keep a side
  by discarding the other in a fragment entry, not by culling: a
  double-sided material's batch holds mirrored and unmirrored instances,
  whose sides only the object record's pose tells (`object_front`).
  Rationale: rasterised volumes get the distance a ray tracer measures at
  their first two crossings, following their deformed geometry, and
  materials that do not read it pay nothing. Limits: the path follows the
  view ray, not the refracted one; a nested volume (ice in water) starts or
  ends the outer volume's path at its own faces; an opaque object inside a
  volume, seen from inside it, has no blended face in front of it and is not
  absorbed; a masked cut-out still bounds; rays and probe captures have no
  layers.
- **D-42** Decision, 2026-10-10 (#312): `derive_stream_seed` absorbs its
  base and each component in turn with one `SplitMix64` step apiece,
  replacing rotate-and-XOR into one cursor, whose overlapping bits cancelled
  (chunk `(65536, 0)` and `(0, 1)` shared a stream). Each step is a bijection
  of its input, so one changed component always changes the seed. Every
  derived seed changed; the frozen `derived_seed_is_frozen` value in
  `crates/sgl-core/src/rng.rs` was regenerated and checked against an
  independent model of the construction.
- **D-43** Decision, 2026-10-10 (#303): a UDP fragment's retransmission
  timeout doubles for each resend since the peer last acknowledged
  anything new, up to the 1 s ceiling the measured timeout already has, and
  anything newly acknowledged on any lane returns every lane's fragments to
  the measured timeout. `max_reliable_transmissions` is removed: a peer is
  closed `TimedOut` after `timeout_ms` of silence, or once a lane with an
  unheld fragment in flight has had nothing newly acknowledged for
  2 × (`timeout_ms` + 1 s) since that fragment's first send while the peer
  is still heard. A flat timeout and a
  resend count made liveness twelve round-trip timeouts (600 ms on a LAN),
  so a caller-polled receiver that stalled briefly with data in flight was
  closed long before `timeout_ms`. The doubling is RFC 6298 §5.5's backoff,
  kept per fragment as ENet keeps it per command. The reset is QUIC's,
  which zeroes its probe-timeout backoff on every acknowledgement (RFC 9002
  §6.2.1, Appendix A.7 `OnAckReceived`), per peer as QUIC does it per
  connection: one datagram carries every lane's acknowledgements, so
  random loss on a live path is resent at the measured timeout and a quiet
  lane is not backed off while another is acknowledged (per-fragment
  doubling alone stalled a lane under 50 % loss). The 1 s ceiling bounds
  how long a stalled peer waits after it answers again. The lane bound is
  ENet's, which closes a peer whose oldest unacknowledged reliable command
  outlives a time limit reset by progress, and is as generous as ENet's
  limits: a stall `timeout_ms` tolerates ends within `timeout_ms` of the
  fragment's first send, so the peer then has more than `timeout_ms` + 2 s
  to take it. That covers the next resend (within the 1 s ceiling), lost
  resends and the round trip, which the RTO ceiling does not bound; a
  tighter `timeout_ms` + 2 s left a recovering peer about 1 s. Only a
  peer that keeps answering but never takes a fragment reaches the bound.
  Held fragments (D-38) are exempt: they wait for the receiver's caller.
- **D-44** Decision, 2026-10-11 (#463): additive glow takes the fog's
  transmittance alone, `a × c × T`, not `a × (c × T + S)`. The additive
  blend adds to a background that already holds the in-scattered light `S`
  at that depth, so adding it again let a black glow brighten the fog and N
  overlapping layers add `N × S`, drawing fog-coloured halos around
  effects. Unity's built-in additive shaders fog toward black
  (`UNITY_APPLY_FOG_COLOR` with zero colour), transmittance only; Godot
  (b130438) applies `rgb × fog.a + fog.rgb` to every blend mode, and SGL3D
  departs from it here. Blended surfaces keep `c × T + S` over their
  coverage, which their over blend replaces.
- **D-45** Decision, 2026-10-11 (#542): a bump map's strength stays per
  pixel in raster and per metre at ray hits. Raster follows three.js r185's
  `BumpMapNode`, whose height gradient is a screen-space difference over one
  pixel's UV step; a ray hit has no pixel, so it takes the height gradient
  per metre on its triangle's UV frame. World-space reflections and
  dynamic GI therefore tilt a bump by the pixels a metre covers relative
  to the camera: stronger wherever a camera pixel covers less than a metre
  (probe captures and screen-space reflections are raster, as the camera).
  Matching them needs a ray footprint at the hit,
  such as Wicked Engine's `RayCone` (Akenine-Möller et al., "Improved
  Shader and Texture Level of Detail Using Ray Cones", JCGT 2021), which
  SGL3D lacks: its hits sample textures at LOD 0. Filament and Bevy have
  no bump maps to follow, and a per-metre raster would depart from
  three.js, the port. A ray footprint, which hit mip selection would take
  too, is the foundation that would let the two agree.
- **D-46** Decision, 2026-10-12 (#654): auto exposure's near-black bin
  positions the percentile window but does not enter the average. The
  pinned [Bevy 9d12036 port](https://github.com/bevyengine/bevy/blob/9d120361303727a66b62f31f0d053793af62417a/crates/bevy_post_process/src/auto_exposure/auto_exposure.wesl#L147-L177)
  includes it at minimum luminance; SGL3D departs from it because a frame
  half black and half luminance 1 should meter the lit half, rather than
  boost it by about four stops. [Wicked Engine cee348b](https://github.com/turanszkij/WickedEngine/blob/cee348b7135d4b6369f85a99ed5e9ed222b71bc7/WickedEngine/shaders/luminancePass2CS.hlsl#L26-L29)
  likewise subtracts the near-black bin from its average's denominator.
  SGL3D keeps Bevy's weighted percentile positions and its minimum-luminance
  fallback when no samples remain, so black still rejects bright outliers
  and an all-black or sub-sample window stays finite. This changes only the
  averaging walk, from 64 bins to 63; metering and its GPU pass stay in the
  exposure stage, with no additional resources or passes.

- **D-47** Owner direction, 2026-11-17: SGL is whatever can be reused between
  games, and no kind of capability is excluded in advance. It began as the
  reusable layer lifted out of custom games and stays that: the game provides
  its shell, its logic and its composition, in Rust and, where it chooses, a
  scripting runtime, and builds from SGL's pieces. An entity system, physics
  (a custom layer, or Rapier or Jolt behind one) or a scripting runtime (Nybl
  is the candidate) may join SGL when a game needs it, as a library a game
  can take or leave. What stays fixed is who holds control: the game owns its
  executable and main loop, SGL is never a host that a game scripts, and a
  headless server still builds without what it does not use
  ([architecture](architecture.md) 4). This replaces the categorical
  exclusions `AGENTS.md` and S3D-1 carried, and the reading of D-12's "no
  editor, ECS, separate engine, or new gameplay language" as a rule: it
  described that decision's scope. D-33 remains the guidance for choosing
  physics today, and its condition, physics in SGL where it brings a
  significant benefit, is the rule. None of these is planned yet; each is
  planned through the architect skill when a game needs it.
  Rationale: a fixed list of excluded features ruled out things SGL may
  come to need, to prevent an outcome, SGL becoming an engine, that the
  ownership rule already prevents.

- **D-48** Owner direction, 2026-11-17: the web is a first-class target in
  its own right, through wgpu's WebGPU backend. Each target takes everything
  its own platform can do: native every feature the device supports, the web
  every feature WebGPU supports. Where the web platform cannot run a native
  feature, the web does not use it and takes a fallback or goes without,
  reported through the effective configuration, and no native feature or
  speed-up is held back for it: D-27 stands in that. The tightening is the
  converse: a feature the web can run is supported there, never left
  native-only because native came first, and the web is not judged against
  native but against what its own platform offers. WebGPU only for now;
  WebGL stays unsupported, and if it is ever added it is a minimal fallback,
  not a second full target. This replaces D-27's summary of the browser as
  "maintained" and "not a feature-parity target".
  Rationale: "maintained, not parity" described the web by what it lacks and
  licensed leaving it behind; first class means complete on its own terms.

- **D-49** Owner direction, 2026-11-17: a piece belongs in SGL when it is
  reusable in principle: nothing in it is one game's, so another game could
  use it as it stands. It does not have to be used by several games, or by
  any yet, and it need not be extracted from more than one. This is the test
  behind AR-6 ("a mechanism only one game could want lives in that game")
  and replaces the reading of architecture 2 and 5 ("when those games share
  a pattern", "one good implementation over four variants"), which describe
  how SGL began, and of D-47's "when a game needs it", as a count of
  consumers.
  Rationale: SGL is the reusable layer of the owner's games; waiting for a
  second game before moving a reusable piece into it defeats the point.

- **D-50** Owner direction, 2026-11-17: SGL is written and maintained
  entirely by AI agents. The owner steers and writes none of it, and the same
  holds for the games that use it and for their assets. Architecture,
  workflow and tooling therefore assume an agent on both sides of every
  boundary and never a human author. Everything needed to change or use the
  library is in the repository: contracts, guides and issues, with nothing
  left to a maintainer's memory. Work is planned, implemented, reviewed and
  verified by agents. Verification is something an agent can run and read,
  not something a person looks at; the owner judges the look and steers,
  which is direction, not a step in the work. Authored content is text, code
  or the output of a command an agent runs, never a step in an interactive
  tool. This replaces "primary consumers and authors" in the architecture
  and the contribution guide.
  Rationale: designing for a human contributor who does not exist adds
  ceremony for nobody and leaves gaps where a person was expected to fill
  them in.

- **D-51** Owner direction, 2026-11-17: SGL is public because it depends on
  and borrows from open-source engines and libraries, and making its own
  source available, with the correct attributions, is the right return.
  Nothing taken from another project is claimed as SGL's own. What is SGL's,
  made through AI coding agents, is the assembly: putting those pieces
  together and adapting them into one coherent whole. SGL is run as an
  open-source project that makes no guarantee of correctness or of
  maintenance. Anyone using it does so for their own purposes, with no
  expectation of support, and is encouraged to fork it or copy features into
  a library of their own. This states the posture behind D-24 and D-25, and
  it means that attribution is part of every port, that nothing is designed,
  kept or promised for the sake of outside users, and that a breaking change
  owes them a changelog entry and the version number semver requires, nothing
  more.
  Rationale: the project stands on others' work and should say so exactly;
  it is one person's library, shared, not a product with obligations.

- **D-52** Owner direction, 2026-11-17: SGL follows semver as Cargo reads
  it, so that updating within a version requirement never breaks a game. A
  release is breaking when a game that built and behaved correctly on the
  previous one must change its code, data or settings to do so again; during
  `0.x` that advances the minor version, and a patch release is every other
  kind, additions and fixes alike. Semver is the whole of the release
  discipline: there is no stable line, stabilisation period or release train,
  and a new version need not be large; it is only a version. This replaces
  the rule of 2026-10-13 that fixes are patch releases even when callers
  must change, under which `0.4.1` changed APIs in a patch; the changelog's
  history stands as written. The next release after `0.6.0` holds to it.
  Rationale: the version number exists to keep the owner's games from
  breaking on `cargo update`; a patch that requires caller changes defeats
  that.

- **D-53** Owner direction, 2026-11-17: changes land on `main` directly when
  the landing agent is confident in them, without a pull request, unless one
  adds value. Review is proportionate: an independent agent's review where
  the change alters structure or a contract or carries real consequence or
  uncertainty (AR-10), the landing agent's own reading of the diff
  otherwise. The issue is the plan, the branch is the unit of review, and
  the landing commit's message is the record. `main` keeps its history rule
  (no force-push, no deletion); the rule requiring pull requests is off.
  Rationale: with agents as the only authors and reviewers (D-50), a pull
  request repeats what the issue and the commit already say and costs tokens
  and steps without adding a check.
- **D-54** Owner direction, 2026-11-17: checks are tiered by cost. A change
  is validated by the checks that can fail because of it (formatting, Clippy
  on the crates it touches, the tests of the modules it touches and the
  scenarios it bears on, each by name), and a ticket closes on those. The
  full check (`bun scripts/tasks.ts check`) runs once at a stable boundary:
  before a release, or over a batch of landed changes; never per change, and
  never two long runs at once on one machine. Tests are written to run
  alone, by name, in seconds; one that cannot be made cheap without losing
  its oracle is named `long_…`, marked `#[ignore]` with the reason, and runs
  in the full check only. A failure the full check finds is filed and fixed
  like any defect. This replaces "the required check" on every change.
  Rationale: with several agents working on one machine, each ending its
  change in the whole suite, often twice, the suite ran many times over for
  one batch and a slot waiting on tests was a slot not working; integration
  failures are found as well by one run as by one per change.
- **D-55** Owner direction, 2026-11-17: long tests are capped. A test runs
  alone in seconds, ten at most; a `long_…` test (D-54) takes at most two
  minutes alone, and all of them together at most ten, which the full check
  enforces by stopping its long lane there and failing. A test that needs
  more is split or shortened; the caps are not raised to fit one.
  Rationale: a lane for tests allowed to be long grows until the full check
  takes an hour unless something bounds it, and a bound that only a person
  notices is no bound (D-50).
- **D-56** Owner direction, 2026-11-17: a surface's baked indirect diffuse
  light adds to the frame's ambient (the environment's diffuse light and the
  hemisphere fill); only the volumes replace it. A lightmap or irradiance
  atlas chart adds to the frame's ambient whole, and a moving instance's
  ambient cube adds to it in the share the volumes leave; the irradiance
  volume and the dynamic GI volume alone take the frame's ambient's place,
  each by its share, the irradiance volume letting its sky visibility of it
  through. A game's bake therefore excludes the sky and the hemisphere fill,
  or the game lowers them where its bake holds them: a closed lightmapped
  room under a bright environment takes that environment on its walls unless
  the game manages it through its hemisphere and environment intensities, or
  lights the room from an irradiance volume, whose sky visibility occludes
  the frame's ambient, in place of charts. This differs from Bevy 9d12036,
  whose lightmapped meshes drop the environment's diffuse light
  (`pbr_functions.wesl` 683–711). SGL keeps it because it is what the
  consumers' bakes assume (baked fixtures, the sky as fill) and what an
  ambient cube needs: an unset cube is black, and a moving instance without
  one would otherwise take no indirect light at all.
  Rationale: the code, the tests and the existing bakes were already
  additive, and the records that read as exclusive were wrong (#779).
- **D-57** Owner direction, 2026-11-18 (more than one view a frame is
  required): a game draws several views of one scene in one frame through
  three objects. `Scene` is content. `Renderer` is what every view of a
  scene shares: the geometry pipeline cache and bind group layouts, the
  deform stage, the dynamic GI stage with its probes, the device's ray-query
  form and the frame boundary. `View` is one camera's frame: its targets and
  sizes, its stages with their state, group 0's bindings, and every history
  kept in screen space or fit to a camera (camera history, DiligentFX's
  context, FSR's context, Velvet, world rays, ambient occlusion, ray-traced
  shadows, the local-light shadow atlas, its static layers, cache and
  ranking, the directional cascades, fog, exposure, the cull pyramid and
  draw lists, statistics). One `Renderer::render(scene, &mut [ViewFrame])`
  is one frame of the scene and exactly one frame attempt: there is no
  begin-without-end state, the scene step sees every view (so ray structures
  are built when any view traces), and borrowing makes one view with two
  cameras in a frame unrepresentable; the cost is that a game cannot
  interleave its own passes between views in the encoder. `views[0]` is the
  primary view: its `FrameInput` gives the rays' visibility mask, the eye
  the acceleration-structure builds are ordered from, and dynamic GI's
  lights, environment, time and frustum; its `Settings` give
  `hardware_ray_tracing`, `dynamic_gi`, `anisotropic_filtering` and the
  diagnostics layers, which a secondary view takes from it in place of its
  own. Dynamic GI stays in the stage order and runs in the primary's render
  with its group 0; other views bind its probes. A view's history continues
  only from the scene's last finished frame: a view resets on its first
  frame, on another scene, and after a finished frame of its scene that did
  not render it, since the scene keeps one frame of motion history (a
  skipped view would mix a two-frame camera delta with one-frame object
  motion; per-view object history is built by none of the cited engines); a
  view drawn at half rate therefore has no temporal accumulation and should
  use SMAA or Off. The scene records what a frame draws when `render` begins
  it and commits that record at `finish_frame`, so an edit after the
  submission belongs to the next frame (F-13). `finish_frame(scene)` names
  no views: each render's attempt carries a flag that `finish_frame` sets,
  held by the renderer and by every view the frame rendered with its
  pending frame. A view settles its pending frame as finished at the start
  of its first `&mut self` method after that frame was finished, whatever
  frames followed without it, and as unfinished only when it renders again
  first; a view method called between `render` and `finish_frame` leaves
  the frame pending. Settling at any `&mut self` method, as designed, would
  have restarted TAA every frame for a game that queries or resizes a view
  before finishing. (A single cell holding the last finished attempt, as
  first built, made a view left out of the next finished frame settle its
  own finished frame as unfinished, losing its statistics, probe readbacks,
  culling pyramid, exposure and local-shadow cache commit.) The frame's
  views are listed in one `render`: two renderers drawing one scene in a
  frame is not supported, since the second `render` supersedes the first's
  attempt and the first renderer's views then reset every frame.
  (`finish_frame(scene, views)` was rejected: a view omitted from the list
  would silently restart every frame.) The local shadow atlas, its static
  layers, cache and ranking are per view, placed by each camera's screen
  coverage, as Filament's shadow maps are per view; the cost is atlas memory
  and face draws per view (a shared fixed-size map per light, Bevy's shape,
  would redesign the atlas). Stage pipelines stay with their stage, so per
  view; only the geometry pipeline cache, deform and dynamic GI are shared,
  since splitting about fourteen stages into programs and state is not
  justified by a one-time creation cost (about 22 ms for a second view).
  Rejected: one `Renderer` per view (dynamic GI, deform and the pipeline
  cache need an owner that changes when a renderer is dropped, and
  call-order misuse states appear, a secondary rendered before its primary);
  renderer-held views behind `ViewId`s (ownership and drop become implicit).
  One renderer shows one scene at a time: another scene specialises its
  pipelines again and restarts dynamic GI, so a game showing two scenes at
  once holds a renderer for each. Known limits, no issue filed yet: L1, rays
  see the scene under the primary view's visibility mask (the mask lives in
  the scene's ray source header), and a view's output cannot yet be a scene
  texture; L2, each view compiles its own stage pipelines and holds its own
  local shadow atlases; L3, FSR restarts after an unfinished frame (D-58).
  Rationale: it follows Filament ef1a133 (`FView` owns `FrameHistory`,
  committed per view in `FView::commitFrameHistory`; the scene is shared),
  Wicked 4323a33 (one `RenderPath3D` per view with its own
  `camera_previous`; scene update, acceleration structures and DDGI gated on
  one path), Bevy 9d12036 (global `PreviousGlobalTransform`, per-camera
  `PreviousViewData`) and Godot b130438 (per-instance `prev_transform` keyed
  on the global frame). Before it, one renderer drawing two cameras
  reprojected each through the other's matrices with no reset, and a second
  renderer on one scene saw zero object motion or committed the frame the
  first drew (O-1, 2026-11-18 history audit).
- **D-58** Owner direction, 2026-11-18 (the frame contract): a frame that is
  rendered and not finished, whether or not its commands were submitted,
  commits nothing, and when it is rendered again as the same frame (the
  same views, with the same stages in effect) restarts nothing, with two
  named exceptions. Each
  stage keeps what describes its GPU history (frame counts, the half of each
  pair it writes, slot assignments, seeds) as the last finished frame left
  it (`view::history::Kept`), so a frame rendered again reads and writes the
  same halves. The ray-traced shadow denoiser's filter history, which Wicked
  keeps in one texture, is a pair like its moments, so it needs no exception
  (B-27). `sgl-post-fx`'s TAA and SSR treat an index executed again as a
  repeat of that frame, its reset included: a repeat of a frame that reset
  resets again, and one of a frame that continued reads the same history
  (DFX-12, DFX-50), where DiligentFX restarts on any index that is not the
  last plus one. FSR restarts: AMD's context advances its frame state
  (`first_execution`, its resource frame index, the previous jitter offset
  and its constants) inside dispatch at record time
  (`sp-fidelity-0.3.2/src/fsr2/component.rs:1510, 1669, 1700, 1933`), that
  state is private to sp-fidelity, and AMD's SDK has no snapshot or restore.
  sp-fidelity gains no snapshot API: AMD's SDK has none to follow, it would
  need a cross-repository release and an inventory of FSR3's in-place
  resources, and it buys continuity only on a frame that is already a hitch.
  Filtered fog does not reproject for one frame (V-5): a submitted frame's
  slice filter overwrote the volume a retry would reproject, and SGL cannot
  tell an abandoned frame from a submitted one; a third froxel volume would
  buy one frame of fog history on a hitch.
  Where the unfinished attempt differs in kind from the frame after it,
  the contract is narrower, by owner direction after the independent
  review of the frame contract (2026-11-18). A reset holds until a frame
  is finished: a view whose render was a reset (a cut, a pending resize
  reset, a frame that does not follow its last finished frame) and was not
  finished renders its next frame as a reset too, whatever its
  `camera_cut` says, since the cut was never shown; this extends the
  view's pending reset, which only a finished frame clears, and spares
  `sgl-post-fx` an index gap (the unfinished reset ran at index 0) and the
  retry a continuation from a half the attempt overwrote. A stage that did
  not run in the unfinished render (antialiasing off, a reflection method
  off, another projection) restarts on the next frame where that render
  released its targets, as a finished frame without it would (F-4), and
  TAA and Crystal restart where that render rebuilt their context for a
  different TAA flag (F-5): the release and the rebuild stay at render,
  since moving them to settle time is machinery for a frame that is
  already a hitch.
  Rationale: the History contract already said an abandoned frame commits
  nothing, and engines that record at render and commit at finish
  (Filament's `FrameHistory`, committed per view) do not restart on a
  repeated frame; restarting every temporal stage on a hitch made the hitch
  visible for a second frame (B-4, 2026-11-18 history audit).
- **D-59** Decision, 2026-11-19 (#826): the sky's share of environment
  specular is occluded by a sky visibility the GI volumes record, never by
  normalising it against the indirect diffuse light a surface receives. The
  dynamic GI volume's probes record the share of their rays that reach the
  sky and give a receiver the a(n) the irradiance volume gives. Not taken:
  environment-map normalisation (Lazarov, SIGGRAPH 2013) and Godot's
  occlusion from ambient luminance (b130438 `scene_forward_clustered.glsl`
  2260–2267). Under D-56 a chart adds to the frame's ambient, so its ratio
  to the sky's irradiance never falls below one; in the dynamic GI volume
  the ratio counts bounce as sky, so shade beside a sunlit street keeps the
  sky's reflection; and a luminance threshold has no meaning in light
  exposed after shading. XeGTAO's bent normals are not taken either: they
  act within ambient occlusion's radius, and cost a wider working term, a
  second history and a second specular occlusion formula.
  Rationale: a visibility depends on geometry alone, is the quantity the
  irradiance volume's path already takes, and costs no tap (the alpha of
  the texel the irradiance tap reads) and no memory (the estimator's spare
  half).
- **D-60** Decision, 2026-11-19 (#832): the procedural sky. The frame's
  environment is one enum, `FrameEnvironment` (`None`, `Map(EnvironmentId)`,
  `Sky(Sky)`), not a map field beside an overriding sky field: a frame names
  one thing that surrounds it, and no combination needs a precedence rule.
  The sun's colour through the air is resolved once per light on the CPU, at
  the camera's height, by `view::directional_light` with the Rust twin of
  the transmittance table's integral, not per lit fragment from the table as
  Bevy (`render/pbr_lighting.wesl` 927-945) and Wicked Engine
  (`GetAtmosphericLightTransmittance`) do: sampling the table per fragment
  would bind it to every lit fragment stage, and Basic's blended stage has
  no sampled texture left; resolved once, every consumer of the frame's
  lights (surfaces, shadows, the fog, probe captures, ray hits, the dynamic
  GI volume) takes one sun colour, and a light wholly below the horizon is
  off and casts no shadow. The medium is analytic and its numbers are
  SGL3D's constants (Hillaire's Earth as Wicked Engine 4323a33 holds it),
  with the game's scales of its three densities, not Bevy's medium textures
  or fields a game sets: Bevy 9d12036's `ScatteringMedium::earth` swaps the
  Mie pair and its falloffs are 13.3 km and 2 km. The transmittance integral
  samples uniform steps at their midpoints: Bevy's right-endpoint sum at 0.3
  of each step overstates Earth's transmittance at 40 samples by 0.9, 1.8
  and 4.0 % (red, green, blue) at the zenith and 4.7, 9.1 and 21.3 % at 10°
  elevation; the midpoint form is within 0.10, 0.13 and 0.19 % and 0.42,
  0.51 and 0.78 % (f64, against a 400,000-step integral). No `Settings`
  level: the tables cost nothing per frame once computed (a light or the
  camera's height changing recomputes the sky view, about 0.11 ms on an
  Apple M5), so a quality level would have no trade-off to offer (S3D-6);
  the environment's variant is the on/off control.
- **D-61** Decision, 2026-11-19 (#829): post owns sharpening for every
  antialiasing mode, as one RCAS in its final pass over the display-referred
  image, and FSR2 and FSR3 are dispatched without their own RCAS. Godot
  (b130438, `render_forward_clustered.cpp` 2566) and Wicked Engine (4323a33,
  `wiRenderPath3D.cpp` 2352) pass the sharpness to FSR2's dispatch, which
  sharpens the linear HDR frame before their post chain, and SGL3D departs
  from them: one pass then sharpens TAA, SMAA, unantialiased, FSR and
  spatially upscaled frames alike, a frame cannot be sharpened twice when
  FSR and spatial upscaling both run (which it was before), and RCAS always
  works on the 0..1 perceptual image AMD's FSR1 documentation asks for.
  Bevy (9d12036, `bevy_anti_alias/src/contrast_adaptive_sharpening`) and
  Wicked's own sharpen filter (`wiRenderPath3D.cpp` 2518) sharpen after
  tone mapping likewise. The strength keeps AMD's scale and sample default
  (0.8); Bevy's default 0.6 multiplies the lobe directly, about 0.63 on
  AMD's scale. FSR1's RCAS, fixed at 0.2 stops (Godot's default) until now,
  follows the setting.
- **D-62** Decision, 2026-11-19 (#833): a procedural sky lights the frame
  through an environment atlas in the format a map supplies (Three r185's
  PMREM atlas, CubeUV, cube size 128: 384x512 RGBA16F, ten levels), which
  the environment resolver binds wherever a map's atlas is bound, so every
  consumer reads a sky through `pmrem_sample` with no branch and no binding
  is added on either tier. Not Bevy 9d12036's second format (a 128-texel
  cube refiltered whole every frame and a 32-texel irradiance cube,
  `atmosphere/environment.rs`, `light_probe/generate.rs`), which would put a
  branch in every consumer (AR-2, AR-3), nor an SH or analytic diffuse term,
  since the atlas's roughest level is what a map's diffuse light already
  reads. Its sharp level is the sky-view table toward each texel (Bevy's
  `environment.wesl`) without the lights' discs, whose reflection is each
  light's own highlight (S3D-5); the rest is Three r185's GGX filter
  (`PMREMGenerator._applyGGXFilter`, `_getGGXShader`). It is refreshed in
  place over a 16-step cycle, one step a frame (the capture, level 1 a face
  a step, level 2 three faces a step, levels 3 to 9 a step each; at most
  4,096 texels and 1.05 million samples a step), started when the sky-view
  table has been computed since the last cycle's capture, and whole on a new
  atlas and in a frame that restarts the view's history; the step and the
  atlas's revision advance when a frame is finished (X-5), and the dynamic
  GI volume takes a changed revision as a changed environment. Three filters
  once offline and Bevy every frame; Godot b130438's
  `Sky.PROCESS_MODE_INCREMENTAL` (a roughness layer a frame) is the practice
  followed. Measured on an Apple M5 (release, 1920x1080,
  `Settings::default()`, a shared machine): a step 0.06 to 0.11 ms median
  (0.27 ms p95 at most), the whole cycle in one frame 1.29 ms median (2.06
  ms p95), nothing at rest; in Chrome 149's WebGPU on the same machine, the
  whole cycle 2.36 ms median (3.34 ms p95) and a step below Chrome's 0.066
  ms timestamp quantum at the median (0.20 ms p95).
- **D-63** Decision, 2026-11-19 (#831): local exposure is built from
  published technique, not a port. No engine RD-2 allows has one: Bevy
  9d12036, Godot b130438, Filament ef1a133, Wicked Engine 4323a33, DiligentFX
  f26cfe5 and O3DE hold no local exposure, local tone mapping or bilateral
  grid (file names at those revisions and code search). It follows Jasmin
  Patry, "Real-Time Samurai Cinema: Lighting, Atmosphere, and Tonemapping in
  Ghost of Tsushima" (SIGGRAPH 2021 Advances in Real-Time Rendering, slides
  130 to 146): a bilateral grid of log luminance filled with linear slice
  weights, `Io = c × (B − M) + d × (Ii − B) + M`, and a base of 40%
  bilateral and 60% wide Gaussian (radius 13 on 64 cells, cubic B-spline
  upsample) against the bilateral filter's ringing on smooth gradients. The
  talk does not give its grid's blur or luminance range, so the grid is
  Chen, Paris and Durand's (SIGGRAPH 2007, sections 3.1 and 5.3: sampling
  rates equal to the kernel widths, a five-tap blur an axis) at Durand and
  Dorsey's (SIGGRAPH 2002) sizes: 64 cells for a spatial sigma near 2% of
  the image, slices 4/3 stop apart for a range sigma of 0.4 log10. SGL3D's
  own choices: the ±8 stop range (auto exposure's), middle grey 0.18 after
  exposure as the pivot, detail strength fixed at 1 (the talk used more
  sparingly; Unreal's documentation advises 1), separate highlight and
  shadow contrasts selected by the base's side of the pivot (the talk and
  Unreal's documentation both author the two separately; neither states
  the selection), a Gaussian sigma of a third of the stated radius, and the
  binomial five-tap kernel. Exposure fusion (Wronski 2022, public-domain
  demo; NVIDIA dxvk-remix, MIT) was not taken: three synthetic exposures
  through Laplacian pyramids cost many more passes, and neither source is
  on RD-2's list. Unreal's source was not read. The build departs from the
  plan's one invocation a cell: a workgroup of 32 invocations shares each
  cell and adds their sums in a tree, which took the pass at 1920x1080 on
  an Apple M5 from 0.69 ms to 0.32-0.38 ms (64 invocations gave 0.44 ms,
  128 gave 7.5 ms). D-131 keeps it after bloom, blurs nothing past the end
  slices and ports Godot's four-sample B-spline upsample.
- **D-64** Decision, 2026-11-19 (#834): a procedural sky's aerial
  perspective is folded into the frame's one fog volume, not applied by
  Bevy 9d12036's full-screen pass (`aerial_view_lut.wesl` read by
  `render_sky.wesl`, dual-source blended, which blended surfaces never see)
  or Wicked Engine 4323a33's per-draw lookup of its camera volume
  (`skyAtmosphere.hlsli`, bindless in every forward shader), since Basic's
  blended fragment stage has no sampled texture left and one sample a draw
  is cheaper than two. The sky stage computes the aerial volume (Bevy's,
  32×32×32 RGBA16F over the camera's frustum, ten steps a slice) with
  Wicked's squared slices to 32 km, linear radiance and the mean
  transmittance in alpha, and march distances, positions and steps alike,
  scaled by `Sky::aerial_perspective`: distance scaling, as Unreal documents
  its Aerial Perspective View Distance Scale, so the air at each sample is as
  far and as high as the scaled distance puts it. That departs from Wicked's
  `aerialPerspectiveScale`, which multiplies only each step's optical depth
  (`skyAtmosphere.hlsli` 650) at unscaled positions and so thickens the air
  at the camera's height. The fog's integration composes the
  fog over it, as Wicked's `aerialPerspectiveCS.hlsl` composes its fog over
  its aerial perspective: each fog slice holds `(I_fog + T_fog × I_air,
  T_fog × T_air)`, 32 slices follow from the fog's length to 32 km of view
  depth, spaced by the square, and a last slice holds the fog alone for the
  sky, whose sky-view table already holds the air. Within the fog's length
  this is Wicked's approximation, the fog treated as lying wholly in front
  of the air, where the two share the path: the fog's in-scatter is not
  dimmed by the air in front of it, and the air's in-scatter there is dimmed
  by the whole fog to that depth, a relative error of at most about
  1 - T_air(length), 0.2 to 0.4 % for a fog 100 to 200 m long at strength
  1. A `Fog::start` (#840) puts the fog wholly behind the near air, where
  the error is at most about 1 - T_air(start), about 1 % at a 500 m start.
  That is the same bound taken over the volume's reach instead of its
  length, since a start that leaves any medium lies within that reach (at
  most about 1.5 times `length`, at the frame's corners); it is reached when
  the fog lies far, and is not a new error.
  `shading/fog.wgsl`'s
  `FogLayout` (in `Frame`, `FroxelVolume` and `SourceCamera`) owns the layout
  and the one mapping from a depth to a slice; without aerial slices the
  volume and every frame are as before. With the fog off the integration
  runs alone on a 32×32 volume of those slices, so aerial perspective is
  independent of `Settings::atmosphere` and `FrameInput::atmosphere`.
  Measured on an Apple M5 (release, 1920×1080, `Settings::default()`, a
  procedural sky, a shared machine): `aerial perspective` 0.24 to 0.29 ms
  median (0.49 ms p95); `fog integration` 0.025 ms median alone (0.18 ms
  p95), and with the fog on 0.07 ms median without aerial perspective and
  0.13 ms with it (0.22 and 0.48 ms p95); `blended` and `reflection source
  completion` unchanged within the machine's noise. In Chrome 149's WebGPU
  on the same machine (the 1280×720 browser baseline under the sky):
  `aerial perspective` 0.066 ms median alone and 0.13 ms with the fog (0.13
  and 0.26 ms p95); `fog integration` below Chrome's 0.066 ms timestamp
  quantum alone, and with the fog 0.066 ms median without aerial
  perspective and 0.20 ms with it (0.33 and 0.52 ms p95); `blended` 0.85
  and 1.11 ms median without the fog and with it, either way.
- **D-65** Decision, 2026-11-19 (#830): screen-space indirect light is
  gathered in one frame and added in the next frame's forward shading by
  reprojection, and its sectors take GTAO's slice measure within a hard
  reach. No depth prepass exists to gather before shading (#393), and the
  G-buffer holds no diffuse colour for completion to weight a bounce by,
  with no colour target to spare. The paper's and SSRT3's weight, a uniform
  sector count times two cosines, is made up for by a gain (SSRT3's
  `GIIntensity` defaults to 10), which S3D-5 rules out, and its search has
  no falloff, so a sample beyond the radius is cut, as XeGTAO fades its own.
  The search spans that radius: it projects the radius whole, as Bevy's and
  XeGTAO's searches do, where SSRT3's `_HalfProjScale` halves it, so its
  march spans half its radius across the view; measured on the plane-and-
  wall fixture at a 1 m radius, the halved march leaves the wall's bounce
  short beyond 0.5 m, its High level's light 0.161 from the hemisphere
  integral on average, past the 0.16 budget, against 0.116 with the radius
  whole. Its horizon
  angles take an exact arc cosine, where SSRT3's `GTAOFastAcos` errs by up
  to 0.008 rad, which leaves a receiver's own tangent plane covering a
  sliver of its horizon off the view axis. It is a pass of its own beside
  XeGTAO, whose radius and resolution differ; XeGTAO is not replaced by the
  bitmask search, whose published form does not weight by cosine.
  Rationale: the cheapest arrangement that leaves the fused pass and ambient
  occlusion's visibility untouched, and an estimator whose energy an
  analytic test can hold.
- **D-66** Decision, 2026-11-19 (#827): a material's occlusion also shadows
  direct light. Every light's front lobes are scaled by Filament ef1a133's
  `computeMicroShadowing` (Chan 2018, "Material Advances in Call of Duty:
  WWII"): saturate(N·L / √(1 − occlusion))², on the mapped normal, the share
  of a cosine-weighted cone of that visibility that a light at N·L reaches.
  glTF 2.0 says its occlusion leaves direct lighting alone, and D-32 takes
  material meaning from glTF; this departs from it, as Filament does for its
  glTF materials, because the cavities a normal map draws cast no shadow of
  their own and neither the shadow maps nor a depth march resolve them.
  Filament applies it to directional lights only; SGL3D applies it to every
  light, a rectangle's at the direction to its centre, and in every view
  (raster, probe captures, ray hits, dynamic GI probe hits), so one material
  is lit alike whatever lights or shows it (S3D-5). It is the shading model,
  not a setting (S3D-6): a material without an occlusion map, or with
  `occlusion_strength` 0, takes none. Uncharted 4's form (Brinck and Maximov
  2016, saturate(|N·L| + 2·occlusion² − 1)) was not taken: it is an artist's
  fit that returns N·L itself at an occlusion of 0.71 and black below N·L 0.5
  at 0.5, where Chan's follows from the cone the occlusion value stands for.
  D-125 amends which cosine each lobe takes and drops Filament's clamp.
- **D-67** Decision, 2026-11-19 (#825): Bend Studio's screen-space shadows
  sample joins RD-2's allowed sources. Both its files state Apache-2.0
  (© 2023 Sony Interactive Entertainment), the licence Filament and Diligent
  are ported under. Godot b130438's `screen_space_contact_shadows.glsl`, the
  engine port SGL3D follows, derives from it without carrying its notice, so
  SGL3D credits both. Rationale: attribution is exact (D-51), and an
  engine's file can embed another project's code (RD-2).

- **D-68** Owner direction, 2026-11-20: the agent that cuts a release
  performs all of it: the changelog section, the version, the release commit
  on `main`, the `vX.Y.Z` tag and publication of the six crates to crates.io
  with the publishing machine's Cargo login. The steps are in
  [Contributing](../CONTRIBUTING.md#cut-a-release). This supersedes D-25's
  clause that the owner performs registry publication; `0.9.0` is the first
  release recorded under it. Rationale: agents write and maintain all of SGL
  (D-50), and a release that stops at the tag leaves games on the registry
  waiting on a step with no decision in it.

- **D-69** Decision, 2026-11-20 (#844): SGL3D's contact shadows take Bend
  Studio's `IgnoreEdgePixels` (`bend_sss_gpu.h`, Apache-2.0, D-67), always
  on, where Godot b130438, whose port they are, leaves the option out: a
  depth read the 2% edge test takes as an edge casts nothing. It is the
  stage's own rule, not a setting (S3D-6). Without it a plane seen near
  edge-on (a floor beyond about 33 m from 1.6 m up at 1080 rows and a 55°
  field of view) and the frame's outermost pixels read as edges whose
  unfiltered depths shadow the plane. On an empty level floor from 1.6 m
  up at 480×270 at `Medium`, over 35 suns (3°, 10°, 20°, 35° and 60° up,
  every 30° round from behind the camera to ahead of it), 18 shadowed the
  floor, at up to 21,404 of its 64,800 pixels (10,958 with the sun 20° up
  and 60° off ahead), to a mask of 0; and up to 133 pixels lay shadowed
  along the border of a floor seen from above at `Long`. With it, none
  in either, nor on that floor at 1920×1080. The cost is Bend's "can also
  thin out otherwise valid shadows": a caster's silhouette against a
  receiver more than the threshold deeper casts nothing. Measured at
  `Medium` on that floor at 1920×1080 with a 3 cm post 45 cm tall, over
  eight suns round at 25° and at 50° up, the floor pixels the post shadows
  within reach that the mask finds went from 4,599 to 4,577 and 3,080 to 3,014
  of 5,129 and 3,349 at 3 m, 1,299 to 1,296 and 599 to 576 of 1,574 and
  693 at 6 m, and 74 to 72 and 64 to 32 of 340 and 131 at 12 m, where the
  post is under three pixels wide; the floor pixels clear of the post that
  it darkens went from 55,516–65,173 to 201–1,666 at 25° (the band) and
  from 301–728 to 74–699 at 50°. A caster still casts where it meets its
  receiver, the depths there being within the threshold, and the existing
  fixtures' oracles hold unchanged. The pass costs the same: Apple M5,
  Metal, 1920×1080, Bistro's `bistro-quality` recipe, three runs each,
  medians 2.22–2.49 ms before and 2.22–2.44 after on the street view,
  2.17–2.58 and 2.22–2.28 on the bike view. Bistro's captures do not
  separate the two: they differ by 0.63–0.77 grey levels, mean absolute,
  against 0.54–0.89 between two runs of either. Rationale: the band covers
  open ground at any distance contact shadows no longer resolve, under any
  sun to the side of the view, while the shadow lost is the outer part of
  casters a few pixels wide (RD-2).
- **D-70** Decision, 2026-11-23 (#865): a view's picture as a material
  texture. The scene owns a render texture, a view draws its frame into
  it and a material names it as its emission map; nothing is read back.
  (1) Order: the renderer orders a frame's views, producers before the
  views that show them, whichever view is primary, so a screen shows this
  frame with no rule for the game to follow; the primary view's prepare
  and the scene's GPU work run first, which keeps one primary-view policy.
  Ordering by what each view samples in the frame is SGL3D's own: Godot
  b130438 draws child viewports before their parents
  (`_sort_active_viewports`), a hierarchy SGL3D's views do not have; Bevy
  9d12036 takes a game-set `Camera::order`, and three.js r187 and Filament
  leave it to the caller. (2) Feedback reads the last submitted picture
  from the one texture: a producer writes it only in its last pass, so
  views in a loop, in listed order, need no second texture or copy, at one
  frame of latency for the view listed first. A double-buffered texture
  with one frame of latency everywhere was rejected: a reflected camera
  (#866) cannot lag its consumer. (3) A producer renders only in frames
  where another rendered view's frustum and visibility mask hold a surface
  that samples it, tested on the CPU from this frame's bounds, where
  Godot's default `VIEWPORT_UPDATE_WHEN_VISIBLE` uses the frame before's
  draws: the first frame a screen is in view already has its picture.
  Occlusion is not tested. The game's lever is not listing the view. (4)
  Colour: the texture holds the view's displayed picture, sRGB-encoded,
  because a screen is a display; the emission map decodes it as an
  authored image and the consumer's display transform applies once.
  three.js r187 keeps a render target scene-referred and untonemapped
  (`Renderer.currentToneMapping`), which a mirror or portal needs: that is
  a later field of `RenderTexture` with a default, which is why the format
  is the description's (`RenderTexture::format`) and not a constant; its
  producer then stops before exposure and tone mapping, a branch of the
  view's last stages that #866 owns.
  (5) It fills the emission map's binding, on both tiers, and no other
  map: the base colour's alpha reaches casters and the depth of masked
  surfaces, where a picture drawn this frame has no meaning. (6) Rays and
  dynamic GI read the material as authored, since the ray source holds CPU
  texels; probe captures rasterise and sample the last submitted picture.
  (7) No mip chain: the picture is sampled at one level, as three.js's
  render targets are by default, and minifies with aliasing; mips are a
  per-frame cost a later level control would buy. (8) The picture is
  sampled through the material's one sampler, so it wraps as the material
  was authored: a screen clamps (`Material::wrap`), a video wall may
  repeat. three.js clamps a render target's texture by default; SGL3D's
  wrap belongs to the material until a map has a sampler of its own. (9) A
  scene that holds a screen keeps the temporal masks in every frame, as
  one that holds a shader material does (F-15), which costs a TAA or FSR
  view its composition pass and masked resolve while the picture stands
  still. Measured numbers are in the change that landed it. Amended
  2026-11-23 (#877): a frame binds the masks only where something marks
  them in its view (F-15), so a screen whose picture stands still costs
  neither.

- **D-71** Decision, 2026-11-23 (#851): SGL3D readies a frame's shaders and
  pipelines ahead of it with `Renderer::compile`, a planning pass over the
  frame's own code path whose commands are dropped, and compiles the
  programs held in `Compiled` slots in jobs the game runs on its own
  threads; a frame that meets a missing program still creates it in place.
  The geometry pipeline cache's entries are the slots so far. The basis for
  jobs: on an Apple M5, an ordinary first frame run whole on a worker
  thread created its programs over 4.9 s while a second thread's passes on
  the same device saw a longest gap of 4.6 ms, so wgpu's ordinary creation
  on another thread does not stall the one that presents. As built, the
  block world of the `loading` example needs 39 pipelines for its first
  frame, 7 of them jobs; the other 32 are created by the first `compile`
  call on its own thread, the loading loop's longest gap (2.5 to 5.9 s over
  three starts with a cold driver cache, about 50 to 120 ms warm, against
  about 110 to 260 ms for the ordinary first frame warm), after which the
  first frame creates none. Moving the other stages' programs into slots
  (#879) and a `Send` view, which lets a game run the whole pass on a
  loading thread (#881), close that gap. Alternatives: every stage planning
  into one cache of owned descriptors (Bevy's shape), which restates each
  stage's choices apart from its drawing; a hidden rendered frame, which
  submits work and takes part in history. The browser's remedy is WebGPU's
  asynchronous pipeline creation: in Chromium 149 eight heavy pipelines
  created synchronously stopped the page presenting for 11.3 s while the
  calls themselves returned in 0.1 ms (the stall is in the GPU process, so
  a rendering worker does not move it), one a frame for 1.4 s at a time,
  and asynchronously for 10 ms. wgpu exposes neither call
  (gfx-rs/wgpu#3794) nor the handles to make a wgpu pipeline from a raw
  one, so a job in the browser is synchronous creation that the page paces
  between frames, and takes the asynchronous calls when wgpu has them
  (#880). Creating raw twins first, so that Chromium's deduplication
  answers the synchronous call at once (measured: 0.1 ms), was not taken:
  it rests on one browser's unspecified behaviour and a second copy of
  wgpu's descriptor mapping.
- **D-72** Decision, 2026-11-23 (#859): a material's maps in a sampler
  state other than the one its group 2 sampler binds are sampled in the
  shader (`material_sampling.wgsl`: `textureLoad` at the texels and level
  Vulkan's texel filtering and image level selection give), not through a
  sampler binding per map as three.js r187 (`WebGPUTextureUtils.js`),
  Bevy and Filament bind them. Lit group 0 binds five samplers to a fragment
  stage. A sampler for each map would bind three more to every material on
  Basic and fifteen on Extended, 21 samplers a stage there, past WebGPU's
  and Metal's 16, and default materials would bind them too. Extra sampler
  bindings in the shader-sampled pipelines' layout alone would spare
  default materials, but take a second group 2 layout and pipeline layout
  for every pass, and still hold at most eleven states a material where
  glTF allows sixteen, so the shader path would be needed beside them. With
  one bound sampler, the state most of a material's maps take (a trilinear
  one winning a tie), a material whose maps share a state costs what a
  default one does: group 2 keeps 9 entries on Basic and 21 on Extended,
  one bind group, the same pipelines, and one GPU sampler a state for the
  scene where each material made its own (the irradiance volume example's
  five materials: one sampler, from five). Its record grows 16 bytes (224
  to 240; 77 ray words from 75). The irradiance volume example's walk at
  1920×1080 (Apple M5, Metal, shared machine, provisional), opaque
  geometry and lighting, median / p95 ms: 1.365 / 1.999 before, 1.335 /
  1.964 and 1.336 / 1.967 after; in its cave 1.309 / 1.428 before, 1.304
  / 1.356 and 1.303 / 1.356 after. The dynamic GI example's probe rays,
  whose hits now read each map's state: 0.133 / 0.160 ms before, 0.134 /
  0.163 after. A shader-sampled map takes no anisotropic filtering and up
  to eight texel loads a sample, in pipelines keyed by the bindings it
  samples so (`Variant::shader_sampled`). Its cost, the irradiance volume
  walk with each block material's metallic-roughness map on its base map's
  image, clamped where the base repeats, against both repeating, 300
  frames, two runs each: opaque geometry and lighting 2.329 and 2.366 ms
  median against 1.879 and 1.880. A first form that compiled the shader
  path into every map's sample, switched on one pipeline constant, cost
  3.979 against 1.855: the inlined paths took the whole lighting shader's
  registers, so each pipeline now compiles it into its shader-sampled
  bindings alone.
- **D-73** Decision, 2026-11-23 (#867): live specular probes are refreshed
  by the capture operation kept on the GPU, published whole. (1) One cube
  array: live probes take cubes beside the baked ones in the scene's one
  array, and receivers sample them through the bindings they had. A second
  array was rejected: `Basic` binds exactly its 16 textures, and a scene
  without live probes would pay a binding. The cost is one format, so BC6H
  baked probes and live ones are refused together. (2) Publication: a
  refresh renders and filters into staging the renderer holds and copies
  the finished cube, every level and face, into the scene's array in one
  run of copies. Godot b130438 renders and filters a probe in place in its
  atlas, so a probe in flight shows new faces under old roughness levels;
  the staging costs about 2.3 cubes of memory a renderer and one copy a
  refresh, and no consumer samples a part-updated cube. (3) Face size:
  live faces render at the probe's face size, as Godot's and three.js's
  do, not at the bake's 2048-texel supersample (#263): at 128 texels a
  face that is 1/256 of the bake's fill, and about 2.3 MiB of staging against
  the bake's 80 MB of targets. A thin emitter may alias in one refresh,
  and a bake remains the way to store one exactly; a refresh and a bake of
  a scene of texel-aligned emitters hold the same cube
  (`a_refresh_holds_the_cube_a_bake_of_the_same_scene_returns`). (4)
  Culling: each face draws a list culled to its view, as Godot's
  `_render_reflection_probe_step` culls each face, where a bake draws one
  unculled list six times. (5) Shadows and sky: the directional shadow is
  drawn for the probe, in cascades about its centre, as in a bake.
  Local-light shadows are the borrowed view's frame atlas, with a copy of
  its last frame's records that marks each placed shadow held, so moving
  casters and moving lights (S-31) shadow the probe and nothing is placed
  or drawn. Placing the refresh's own layers in the view's atlas, as a
  bake does, was measured: the next frame drew the six static layers of a
  point light again, 19 draws against none
  (`a_frame_after_a_refresh_renders_as_without_it` with that change); an
  atlas of the probes' own (Godot's `reflection_probe_shadow_atlas`) costs
  its memory and draws for every scene with a live probe. A light the
  view's frame gave no shadow so casts none in the probe. A procedural sky
  is the view's atlas as its last frame left it: a sky stage of the
  refreshes' own, for a probe that follows a vehicle, recomputes the sky
  view and runs the atlas's 16 steps (D-62) at the start of every refresh.
  (6) Hidden groups are the probe's (`LiveSpecularProbe::hidden_groups`,
  Godot's `cull_mask`): faces leave them out and cascades keep them, so a
  reflecting object is not in its own probe and still shadows the ground
  the probe shows, and a refresh takes the frame's own input; three.js's
  way, hiding the object for the capture, loses that shadow. (7) The world
  grid stays over baked probes; live probes are walked after it, at most
  16, so a probe that follows an object writes one 224-byte record a move
  instead of rebuilding 256 KiB of cells. (8) The capture's views
  (uniforms, light list, draw instances, shadow records) are held with the
  staging and written by each call: a refresh of a warmed probe creates no
  buffer, texture, layout or pipeline, only each face's two bind groups
  (`refreshes_read_nothing_back_and_upload_no_texels`); a bake fills views
  of its own through the same routine. Measured on an Apple M5, a
  shared machine (`live_probe --measure`: 1280x720, one 128-texel probe,
  directional shadow of two cascades, medians of GPU pass time): a
  frame without a refresh 2.53 ms in 17 timed passes; a whole refresh 0.44
  ms (cascades 0.09, six faces 0.17, filter 0.18), a frame that does one
  3.06 ms; faces then filter 0.44 ms a refresh, its costlier call 0.27 ms,
  a frame at most 2.85 ms; a face a call 0.92 ms a refresh, since each of
  the six face calls draws the cascades again (0.54 ms of it), its
  costliest call 0.18 ms (the filter's), a frame at most 2.72 ms. The
  probe's cube is 1.0 MiB and the staging 2.3 MiB. In
  Chromium's WebGPU on the same machine (the browser lane's fixture: 64
  texels, no directional shadow; the browser quantises a pass's time to
  0.066 ms): a whole refresh 0.20 ms; faces then filter 0.20 ms, its
  costlier call 0.13 ms; a face a call 0.72 ms over seven calls, its
  costliest 0.26 ms. Frames of a scene
  without a live probe recorded the same device commands on the branch as
  at its base (9e91bc6c), by wgpu's API trace: 34 render and 4 compute passes and the
  same textures, buffers, pipelines and bind groups in the first frame, 28
  render and 4 compute passes a steady frame. A refresh records no texture
  write, no copy between a buffer and a texture and no mappable buffer
  (`refreshes_read_nothing_back_and_upload_no_texels`). Rationale: the
  cheapest design that keeps one capture, one prefilter and one sampling
  path, and never shows a torn probe (RD-2, AR-2).

- **D-74** Owner direction, 2026-11-23 (#22): DLSS and MetalFX upscaling
  are not planned. Neither runs in the browser, where WebGPU has no
  equivalent. Natively each is one more temporal upscaler beside FSR2 and
  FSR3, DLSS on NVIDIA devices and MetalFX on Apple's, adding no capability
  a game lacks; whether either looks or runs better than FSR was not
  measured. Roadmap step 12 is closed without being built; a later case for
  one of them is a new issue with that measured comparison. Rationale:
  rendering effort goes to shader and lighting quality first.


- **D-75** Decision, 2026-11-23 (#882): in the browser SGL runs wgpu on its
  own WebGPU backend, `sgl-webgpu`, a port of wgpu's
  (`wgpu/src/backend/webgpu.rs`, v30.0.2) plugged in through wgpu's
  custom-backend interface. Why: the browser side of wgpu is a translation
  layer whose gaps SGL can close itself, and asynchronous pipeline creation
  had waited on wgpu since 2023 (gfx-rs/wgpu#3794). Every type stays
  `wgpu::*`, so nothing that takes a wgpu device changes, and native stays on
  stock wgpu. Cost: the backend implements wgpu's 29 dispatch traits, which
  change between wgpu's major releases, so a wgpu upgrade ports upstream's
  changes to that file in the same change (`crates/sgl-webgpu/PROVENANCE.md`),
  and a browser game creates its instance with `sgl_webgpu::instance`. wgpu
  declares one of those traits' methods only under its own `webgpu` feature,
  so `sgl-webgpu` enables that feature and wgpu's own backend is compiled
  into a browser build beside it, unused, until wgpu stops gating a
  custom-backend method on it. Not taken: waiting for wgpu; a patched or
  renamed wgpu, which cannot publish to crates.io as a dependency and splits
  `wgpu::Device` from the one `sp-fidelity-wgpu` takes; raw twin pipelines
  (D-71). When wgpu exposes a call this crate added, the crate implements
  wgpu's trait method and its own entry point is deleted.

- **D-76** Owner direction, 2026-11-23: a feature is built, and stays, only
  if a game would plausibly use it and it adds something SGL does not
  already give. A plan says when a game would use the feature and what it
  adds over the ways SGL already reaches the same result; where the honest
  answer is "probably never", or "nothing the existing feature lacks", the
  architect declines it in the issue with that reason, and a landed feature
  that turns out so is removed with its settings, tests and records (RD-3,
  AR-11). Reusable in principle (D-49) is still required and is no longer
  enough: it says where a piece belongs, not whether it is worth having. An
  issue on a milestone is listed work, not the answer to the question.
  First applied the same day: IES light profiles (#872) were removed before
  release (a later case for them is a new issue naming the game and scene
  that needs them), as was Draco loading (#856), since an agent can
  re-export a Draco file or use Meshopt, which SGL loads; DLSS and MetalFX
  were not built (D-74), and planar reflections (#866) were kept because
  they show off-screen and occluded content that screen-space reflections
  cannot. Basis Universal transcoding (#857) was declined under the same
  rule: UASTC with Zstandard ships no fewer bytes than the BC7 with
  Zstandard SGL loads, and most of ETC1S's saving survives converting it
  offline to BC7 (`ktx transcode`), with no transcoder in a browser game's
  download. Rationale: every feature is code in every game's build and a
  surface agents must keep coherent; one no game uses costs that for
  nothing.
- **D-77** Decision, 2026-11-23 (#866): planar reflections. A planar
  reflector is a plane the scene holds and an opaque or masked material
  names; each view that shows one owns a reflected view, an ordinary
  `View` the frame renders before that view's remaining stages, whose
  composite is the picture. (1) Not a render texture (D-70): one material
  would name one texture for every viewer, and a mirror's reflection
  depends on the eye, so the picture is the view's, as three.js r187
  `ReflectorNode` keeps a virtual camera and a target per viewing camera;
  the scene holds only the plane. (2) The camera is three.js's: the
  mirrored eye with a proper, unmirrored view whose image is the mirror
  image flipped left to right (view' = S V R, projection' = S P S, S the x
  flip), so winding, culling and every geometry pipeline are the
  viewer's and no second set of pipelines exists; an engine that mirrors
  the view matrix instead flips its front faces. (3) Lengyel's oblique
  near plane, in SGL3D's reversed-Z form: three.js builds it for a
  0-to-1 depth with a finite far plane (`elements[10] = clipPlane.z`),
  where under `perspective`'s infinite far plane the far corner is a point
  at infinity; `row_z = row_w − C (row_w · Q) / (C · Q)` covers both, and
  costs what Lengyel's does, the depth resolution of a standard buffer
  whose near plane is the eye's distance from the mirror. A fragment
  discard or a clip distance was rejected: the first puts a discard in
  every opaque program, the second is an optional WebGPU feature. (4) The
  picture covers the reflector's bounds on screen only, the projection
  cropped to them, where three.js and Wicked Engine 2ff1d9e render the
  whole screen (Wicked at a quarter of it): in the `planar_reflections`
  example at 1280×720 a wall mirror's picture is 160×135 texels and a
  pond's 400×180 at `Half`, of 640×360. Its size moves in eighths of the
  level's full size with a step of hysteresis, since each change of size
  reallocates the reflected view's targets. (5) One level of recursion,
  where three.js's `bounces` lets reflectors render each other: a
  reflected view shows no reflector, and one seen in it draws with its
  fallback (environment and probes), so two facing mirrors cost a viewer
  two reflected views. Wicked skips reflective objects in its reflection
  pass, which leaves holes. (6) The reflected view runs without
  antialiasing, ambient occlusion, screen-space indirect light, contact
  and ray-traced shadows, screen-space and world-space reflections,
  occlusion culling, heat distortion, motion blur, exposure and post, as
  Wicked's reflection pass runs without its screen-space effects. It
  draws its own shadows, at the viewer's quality at `Full` and at `Low`'s
  sizes below it (a quarter of the cascades' memory: a view holds its
  1024-texel cascades from when it is made, 16 MiB, where `High`'s
  2048-texel ones are 64 MiB), where Wicked samples the main view's shadow
  maps, drawn once (`DrawShadowmaps(visibility_main)`):
  a departure, and the costlier one, because cascades are fit to the
  viewer's frustum and a mirror shows what lies behind the viewer, which
  they do not cover. In the `planar_reflections` example (two cascades) a
  reflected view's cascades are about 0.1 ms of the 0.35 ms it costs
  (Apple M-series GPU, 1280×720, provisional). (7) The surface takes the picture as its traced
  lobe's reflected radiance, through the one composition formula, under
  the selected reflection method's cutoff and fade (Crystal's 0.2,
  Velvet's 0.7) whether or not that method runs, so a reflector looks the
  same with screen-space reflections on or off; Wicked adds the picture
  times Fresnel in place of its environment maps at any roughness. The
  picture is not filtered for roughness (no mip chain: D-70 (7)), which
  Unity's and Unreal's planar reflections prefilter: a later level. (8) A
  mapped normal bends the picture by its own reflected ray: the picture's
  depth at the surface point's texel gives how far the mirror direction
  reaches, and the texel sampled is where the surface's ray reaches that
  distance. Wicked adds the tangent normal's xy to the UV, a shift that
  is the same for a reflection at the waterline and one of the far shore;
  this one is exact for the plane's own normal, needs no authored scale
  and shrinks to nothing where the reflected thing touches the surface.
  Its guard places a marker where a normal leaning 0.03 rad sends the ray
  (`a_leaning_normal_bends_the_reflection`). (9) A reflected view is kept,
  unrendered, for 120 of its viewer's frames after the last that showed
  its reflector (two seconds at 60 Hz, one at 120 Hz: a camera sweep off a
  mirror and back), holding its programs and fixed-size tables, and
  released after them, as #853 keeps a view's local shadow atlases once
  made. Making the view again, as dropping it the first frame out of view
  did, took 8 to 15 ms of CPU per reflector in the frame it returned,
  since a `View` builds its stages' programs when it is made (the
  `planar_reflections` example's `--measure`: `Renderer::render` 0.3 to
  0.7 ms with a mirror and a pond in view, 27 to 34 ms in the frame both
  returned, #888). Its picture's targets (72 bytes a texel: 2.5 MiB for a
  200×180 picture, 40 MiB for 800×720) and shadow maps (16 MiB of `Low`
  cascades below `Full`, the viewer's at `Full`, 64 MiB at `High`), and
  the viewer's planar method's targets (10 bytes a viewer pixel), are
  released while it is kept and made again on return: 0.3 to 0.7 ms for
  the targets and 0.1 to 0.2 ms for the cascades when measured alone, and
  the return frame took 0.7 to 1.6 ms against 0.3 to 0.7 steady, where
  keeping them too gave 0.3 to 0.8 against the same. Kept whole, the
  pair of views would have held 30 to 120 MiB while hidden. `Off`, a
  removed reflector and a change of the viewer's render size or level
  release at once. Apple M-series GPU, 1280×720, shared machine,
  provisional. (10)
  The level's default is `Half`, not `Off`: a reflector is content a game
  adds, and S3D-6 asks that a feature's level need not be set. (11)
  Blended materials cannot name a reflector yet: a receiver's traced lobe
  composes in the transparent stage, a later slice. (12) Nothing caps the
  reflected views a viewer renders: every reflector in its frustum and
  visibility mask whose plane its eye is in front of costs one, occlusion
  untested as for an in-world screen (D-70 (3)) and however few pixels it
  covers. A cutoff by coverage would be a threshold of SGL3D's on the
  game's content; which surfaces are reflectors, and in which views, is
  the game's (the visibility mask). (13) The surface is marked for TAA and
  FSR only in the views and frames that show its picture, so a scene's
  reflectors hold no view's temporal masks while out of view or at `Off`.
  (14) Only a perspective viewer shows a reflector: the clip and the
  lookup take view rays from an eye. (15) The picture's fog and air begin at
  the reflector's plane, and the viewer's own reach the surface, so each
  stretch of the reflected path is fogged once, as Unreal's 4.13 preview
  notes say its height fog's ray is clipped at the reflection plane (as a
  user quoted them on Epic's forum; #887); three.js and Wicked fog the path
  from the mirrored eye and the surface again. As first landed, the
  picture was fogged from the mirrored eye: in a uniform absorbing medium
  of 0.08 per metre the reflection of an emitter 10 m along the path
  measured 1.121 of optical depth (the path's is 0.802, the doubled
  stretch's 1.123), and a fog volume behind the mirror dimmed it to a
  twelfth; with the plane it measures 0.812. The sky-view table is not
  clipped, and the air is taken from the mirrored eye's height clamped
  to 1 m above the ground, which for a reflector at ground height seen
  from h metres up evaluates the reflected air about h + 1 m too high.
  Measured numbers are in the change that landed it.
- **D-78** Decision, 2026-11-23 (#884): SGL3D builds a decoded RGBA8 image's
  mip chain on the GPU, a render pass a level drawn in the texture's own
  format, as three.js r187 (`WebGPUTexturePassUtils`) and Filament ef1a133
  (`WebGPURenderPassMipmapGenerator`) do, in place of a CPU chain built when
  the image was added ([Material mip
  chains](sgl3d-architecture.md#designs-that-span-stages)). Why: the CPU
  chain blocked the thread that adds materials for most of a browser game's
  start. On #852's opening scene (16 materials of 512² PNGs; Apple M5,
  Chromium 149 on `sgl-webgpu`, shared machine, provisional, median of 3,
  main at f386a239 against it with this change) `asset_upload` fell from 465
  to 15 ms cold and 451 to 15 warm, of which `Scene::add_materials` from 453
  to 2.9 ms, and the first visible world from 761 to 301 ms cold and 634 to
  192 warm (three.js r187: 244 to 252 and 206 to 214 in the same runs); the
  first frame's encode stayed 14 ms and its GPU completion, the chains now
  included, went from 110 to 113 ms cold and 27 to 26 warm. The minimal
  scene's `asset_upload` fell from 20 to 6 ms and its first visible world
  from 183 to 170 ms cold and 115 to 99 warm. Natively (Metal, Intel
  Sponza's 80 images at 1024², three runs each, interleaved) `add_materials`
  fell from 748 to 828 ms to 27 to 33; the first frame after it encodes the
  chains, 25 to 31 ms of CPU. That frame's whole encode and GPU wait varied
  too much between runs on the shared machine (35 to 154 ms) to compare with
  main's; the chains took 22 to 24 ms of GPU time, their timing group `mip
  chains`. The filter changes from `image`'s Triangle resize, a tent four
  texels wide at each halving (weights 1, 3, 3, 1 over 8), to the 2×2 mean
  three.js and Filament build at run time by default, Bevy's opt-in
  downsampler takes and Godot's importer takes, weighted along an odd axis
  by the area each texel of the level above covers, which none of them does
  (three.js's and Filament's one bilinear tap and Godot's loop leave part of
  an odd level out): levels are sharper, and a high-frequency pattern
  aliases a little more as it recedes. Against the old chains on six of
  Sponza's textures of each kind (the CPU builder's levels; built whole on
  all 80 images, the GPU's chains differ from the CPU's by at most 3 steps,
  on average 0.02 to 0.17 over colour levels 1 to 10 and 0.04 to 0.41 over
  data levels, their rounding compounding down the chain), the mean
  difference over levels 1 to 10 was 0.5 to 1.9 8-bit steps for colour, 0.7
  to 2.2 for normal maps and 0.6 to 1.8 for data, and the largest 36, 60 and
  70 at hard edges in the first levels, where the tent blurred across them.
  The scenarios that draw minified decoded textures (`scenario_history_taa`
  `a_channel_flat_at_rest_leaves_the_others_alone`,
  `scenario_temporal_antialiasing`
  `scrolling_normals_at_rest_keep_their_motion`) pass before and after; no
  oracle moved, as none pins a level's values. Textures of one format and
  size draw a level together, four to a pass into four targets, as many as
  WebGPU's default 32 bytes a sample hold: on Metal, encoding Sponza's 80
  chains took 93 to 183 ms the first time with a pass a texture, nearly all
  of it the driver's first allocations for each render pass, and 25 to 31 ms
  with four a pass; eight a pass, which needs a raised limit, took 20 to 31,
  within the noise, so one program serves every device. Normal maps are not
  renormalised, as before and as three.js and Filament do not; Godot does at
  import. Alpha coverage of masked materials is not preserved, as before: an
  image is shared by materials of different cutoffs and the correction is
  per cutoff (Godot's `preserve_alpha_test_coverage`, off by default), so it
  would be a choice of the image's, not a free addition.
  `Rgba8MipChain::new` keeps the CPU form of the same filter, from tables
  (2.8 to 3.4 times the old builder's speed natively, and the browser
  baseline's prepared chains 157 to 31 ms), for a tool that compresses
  levels or a game that hands the scene its own chains. Not taken: Bevy's
  single-pass compute downsampler, which binds at least six storage textures
  where WebGPU's default is four and cannot write an sRGB format; a faster
  CPU path alone, which still blocks the thread and uploads a third more; a
  bilinear tap, which drops a row of an odd level.

- **D-79** Decision, 2026-11-23 (#869): selection outlines are composited
  after the tone map, at the output size, from a mask of the selected
  instances drawn unjittered at that size, with the line an exact distance
  within its width (a row and a column pass), not three.js r187
  `OutlineNode`'s half-resolution edge detect and separable blur before the
  output transform. The mask's occlusion reads the frame's own opaque
  depth, not a pre-pass of the other objects. Why: the game states the
  width in output pixels and the colour as displayed; a blur radius is
  neither, a colour before the tone map follows exposure and grading, a
  mask before antialiasing either jitters or is smeared by its history,
  and a pre-pass redraws the scene. Cost: a depth-only pass over the
  selected instances, and two passes of at most 2 × 32 + 1 taps a pixel
  over the selection's projected rectangle; jump flooding, the route to
  wider lines, is not needed at the 32-pixel cap. Not taken: an inverted
  hull (Godot's stencil outline), whose width is in metres and which
  misses cut-outs; outline groups of their own colours in one view, which
  need a stencil or identity target, until a game needs them.
- **D-80** Decision, 2026-11-23 (#858): a material's maps each sample one
  of two UV sets through their own `KHR_texture_transform`, resolved in
  the fragment stage by one function (`material_map_uv`; `scene_map_uv`
  for ray hits) in pipelines keyed by two bits, whether a map the pass
  samples takes the second set and whether one takes a transform
  (`Variant::uv1`, `Variant::transformed`), each map's own bit read from
  the record (`map_uv_bits`). Two sets are glTF's floor and Bevy's,
  Filament's and Godot's count. The second set is a stream a mesh keeps
  only where a vertex has one (4 bytes a vertex and a 16-byte rectangle,
  named by a thirteenth mesh-record word), not a ninth packed word, which
  would grow every vertex by an eighth for content that never reads it,
  and not the lightmap UV's word, which must stay the lightmap's. A
  binding's transform rows (32 bytes) live in group 2's existing second
  uniform and after the ray record, not in `Material`, so the record
  raster and ray code pass by value stays 240 bytes and no binding is
  added. A bit a binding in the key, as D-72 keys its in-shader sampling,
  was built first and dropped on review: a quantised file
  (gltfpack, glTF-Transform) transforms every map, so each pattern of
  textured maps would take pipelines of its own, for code (two dot
  products a map) too small to need it; the two bits keep one variant a
  material, as Filament's gltfio keeps one switch (`hasTextureTransforms`)
  with a matrix a map. Resolving per vertex would need a varying a map.
  Baking a transform into vertices at import cannot keep two maps of one
  set apart. The rotation turns as the Khronos sample renderer and
  three.js r187 turn it and the Khronos TextureTransformTest's markers
  require, not as the extension README's GLSL listing, read column-major,
  does. A normal map's frame is the frame of its sampled coordinates: an
  authored tangent is glTF's frame of the normal map's set as stored
  (B = (N × T)·w toward decreasing V), carried through the inverse of the
  transform's linear part, which the Khronos sample renderer and Filament
  leave unturned. Measured (Apple M5, Metal, shared machine,
  provisional), a probe of 16 textured materials over 7,888 cubes at
  1920×1080: on first-set content the same 16 render and 7 compute
  pipelines, 67 bind groups and 6 shader modules before and after, opaque
  geometry and lighting 2.898 and 2.895 ms median before, 2.900 and 2.893
  after; the dynamic GI example's probe rays 0.119 ms before, 0.115 and
  0.114 after; the browser baseline in Chromium (WebGPU, 0.066 ms
  timestamps) 2.294 / 2.359 ms opaque and 6.291 ms a frame, before and
  after alike. With every material's base and normal maps through a
  transform, 2.936 and 2.929 ms (2.913 with a bit a binding); on the
  second set 3.104 and 3.134, about 0.2 ms; both 3.097 and 3.094. The
  fragment's one interpolant more (`Fragment.uv1`), which pipelines that
  do not read it leave zero, is the cost first-set content keeps, accepted
  as measured above; a second program set without it was not taken for a
  difference the measurements do not show. It leaves the fragment 13 of
  WebGPU's 16 inter-stage locations (`Fragment`, vertex.wgsl).
- **D-81** Decision, 2026-11-23 (#886): in the browser SGL3D has the
  browser decode a glTF's PNG and JPEG images (`createImageBitmap` with
  `premultiplyAlpha: "none"` and `colorSpaceConversion: "none"`, as three.js
  r187's `ImageBitmapLoader` does for its `GLTFLoader`) and copies each
  into its texture on the GPU (`copyExternalImageToTexture`, unpremultiplied,
  sRGB), with no CPU texels; its level 0 reaches the ray source by a GPU
  copy from that texture ([S3D-2](sgl3d.md), `asset::load_slice_in_browser`).
  Natively the `image` crate still decodes, unchanged (D-27). Why: on
  #852's opening scene (16 PNGs at 512², Apple M5, Chromium 149, shared
  machine, provisional) the `image` crate's decode was about 45 of the
  53 ms `load_slice` blocked the page's thread for (7–8 ms glTF parse, the
  rest images); with this change `asset_decode` fell from 57 to 20 ms cold
  and warm (three.js 20 to 21), the longest the page went without an
  animation frame during it from 57 to 12 ms (three.js 8), `asset_upload`
  rose from 14 to 24 ms cold and 21 warm, of which `add_materials`' CPU
  time 2.7 to 3.5 ms and the rest the browser's copies in the queue it
  waits on, and the first visible world fell from 281 to 265 ms
  cold and 176 to 150 warm (median of 2; three.js 236 to 240 and 198 to
  201 in the same runs). The minimal scene (one 256² PNG) moved within
  noise: `asset_decode` 8.4 to 7.5 ms, first visible world 172 to 172 ms
  cold, 99 to 106 warm, the warm difference in phases the change does not
  touch. Measured in Chromium 149: the browser's texels equal the `image`
  crate's for PNG with alpha 0 to 255 and with gamma and chromaticity
  chunks, in `rgba8unorm` and `rgba8unorm-srgb`, where default options
  changed up to 3052 of 4096 bytes; a 4:4:4 JPEG differs by at most 1 and
  a 4:2:0 one from libjpeg-turbo by at most 3. Chromium applies a JPEG's
  EXIF orientation whatever `imageOrientation` asks, so the `image` crate
  decodes an image with one, as it does one the browser refuses or decodes
  to another size; every file a native load accepts then loads, with the
  native texels, and a failing load fails with the native errors, though
  where several images fail it may name a later one.
  Not taken: decoding in the browser and reading the texels back, which a
  2D canvas cannot do exactly for alpha (it stores premultiplied) and which
  adds a copy and a write per image; decoding in a worker, which keeps the
  `image` crate's ~45 ms of work, adds a module instantiation and a
  transfer, and has the game own the worker.
- **D-82** Decision, 2026-11-23 (#803): in the browser SGL3D runs FSR2 and
  FSR3 on `sp-fidelity-wgpu`'s reduced resource sets (0.3.4; the port's
  SDK-P38), and `sgl-webgpu` maps the browser's `texture-formats-tier2` to
  `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` and reports the
  capabilities the two format tiers give each format
  (`crates/sgl-webgpu/PROVENANCE.md`). WebGPU has no texture atomics, so
  the port keeps the reconstructed depth's atomics in a storage buffer and
  runs SPD as two dispatches; with tier2 (Chrome) it keeps the SDK's
  storage formats, without it it takes WebGPU's core formats. Why: FSR is a
  feature WebGPU can run, so it is not left native-only (D-48); every pass
  writes what the SDK's set writes (the port's `storage_tests` and oracle).
  Measured on Apple M5 in Chromium 149 at 1920×1080: tier2's set takes the
  native memory (FSR2 158 MB, FSR3 96 MB, and 8 MB of depth words) where
  the core set takes 258 and 154 MB, and FSR's GPU time on it is the core
  set's or up to 0.13 ms less (FSR2 Native AA 2.56 against 2.62 ms, FSR3
  3.34 against 3.47). Not taken: TAA in FSR's place in a browser (D-48);
  mapping `texture-formats-tier1` to `TEXTURE_FORMAT_16BIT_NORM`, which
  wgpu calls filterable where WebGPU makes `r16snorm` unfilterable;
  subgroups, whose `enable subgroups;` naga 30 does not implement, so the
  browser sets report no wave lanes and run AMD's permutations for hardware
  without 64-wide waves; a `quantizeToF16` or wider float stand-in for the
  narrow formats, which is not exact (SDK-P38).
- **D-83** Decision, 2026-11-24 (#894): SGL3D takes a normal or clearcoat
  normal map's texel in glTF's tangent space on every frame, built by one
  function (`map_uv_texel_frame`) from the coordinates' surface gradients:
  orthonormal, T the unit ∂p/∂U and B = (N × T)·w toward decreasing V
  (glTF 2.0 3.9.3, 3.7.2.1), the frame MikkTSpace builds per triangle and
  the Khronos glTF Sample Renderer's derivative fallback takes, as Filament
  and Bevy shade theirs; the shader owns it, not the importer. Why: the
  derivative and triangle frames took B along the gradient of V, glTF's
  opposite, so every material not using authored tangents was lit with its
  green channel inverted; and they kept three.js r187's proportions
  (`TangentUtils`: the gradients scaled by the longer one's inverse
  length, under a 1e-7 floor of SGL3D's own), which shaded a stretched
  unwrap flatter along its less dense axis, turned a sheared one, and at
  real pixel sizes flattened the map (about 20× at 512 px across 3 m).
  Measured: the Khronos NormalTangentTest and NormalTangentMirrorTest
  within 0.33° of their own geometry (up to 111° before); a stretched and
  sheared plane on glTF's frame (4.1° off before, 15.8° mirrored); against
  the authored tangents the Khronos WaterBottle's and Avocado's maps were
  baked on, the derivative frame at p99 0.54° (1.23° before) and p90 0.27°
  (0.60°). Not taken: three.js's negation of `normalScale.y` in its glTF
  loader, since only the shader knows which frame a binding takes and a
  material built in code passes no loader; three.js's proportions, since
  glTF's frame is unit and square whatever the unwrap. Left to #861: a
  per-triangle frame turns at triangle edges where an authored one
  interpolates, up to 52° off the Avocado's own tangents on its rim.
- **D-84** Decision, 2026-11-24 (#895): the build recipe the guides give a
  browser game, and `measure-browser`'s `web` profile, is fat LTO, one
  codegen unit, `strip = "symbols"` and `opt-level = "s"`, served brotli-
  or gzip-encoded, without `wasm-opt`. Why `"s"`: on `browser_baseline`
  it encoded frames and added assets as fast as opt-level 3 and was 172 KB
  brotli smaller. `"z"` saved another 78 KB but decoded PNGs 15–25% slower
  and added assets about 45% slower (provisional timings on a shared
  machine). `wasm-opt -Oz` shrank raw bytes but not the brotli download.
  In the same change, builds without debug assertions embed SGL's WGSL with
  comments, indentation and trailing whitespace removed at compile time
  (`sgl_post_fx::embed_wgsl!`), every line kept so naga's lines match the
  files. Debug builds embed it whole. Not taken: a build script in each
  crate, with every call site's path changed, and stripping at
  composition, which saves nothing in the binary.
- **D-85** Decision, 2026-11-24 (#890): the dynamic GI volume is
  deterministic: two renderers given the same scene, settings and frames
  hold the same probes, word for word, on one device. Two orders the GPU
  chooses had decided what they held. Each ray's random numbers, which
  draw a probe hit's light and its point on that light, were seeded by the
  ray's place in the frame's list, which an atomic counter fills in
  whatever order the probes' workgroups run, as Wicked Engine seeds them
  (4323a33 `ddgi_raytraceCS.hlsl` 47, `ddgi_rayallocationCS.hlsl` 66);
  they are seeded by the ray's slot, its probe and its index among the
  probe's rays. And the starting probes' room in the boundary bin, the shortened
  turns' spare and the budget were reserved first come, first served; the
  budget is now shared out as rooms that together never pass it, the
  turns' among them, and each room by a claim: its probes, in index order
  from one a hash of the frame chooses, are granted while their rays and
  those before them fit, an exclusive prefix sum over blocks of 256 probes
  (`claim_sums`, `claim`). Why: nothing could compare dynamic GI's output
  across a change (#879's equivalence tests left it out), nor could a game
  reproduce a frame. Measured on Apple M5 (Metal), two renderers at Low:
  before, about 2,000 probe hits' light differed on the first frame under a
  sun and a point light, and the rays of 10 to 28 of 1,024 starting
  probes; now nothing differs, in 20 runs each on the portable and the
  hardware path, with the same state in every run. A converged picture of
  the `dynamic_gi` example differs from the old one's by what two old runs
  differ by (mean 1.29–2.17 and 0.76–1.04 a channel at Low and High,
  against 1.37–1.72 and 0.84–1.19). The two dispatches cost a frame about
  0.015 ms at any size, their latency rather than their work: 0.018 ms
  timed alone; the allocation's group 0.0095–0.025 ms before and
  0.026–0.042 ms after for 320 probes at High over five runs of each,
  alternated (provisional, a shared machine). Not taken, each measured no cheaper: the claim folded into a
  threshold and an allocation each over blocks, which writes the ray list
  from a workgroup a block and cost a 320-probe volume 0.043 ms; a
  threshold over blocks that keeps each probe's claims for a per-probe
  allocation; and the claim's scan with 9 barriers in place of 25.
  Skipping the claim when no room is short, through indirect dispatches of
  no workgroups, would add the pass wgpu runs to validate each indirect
  dispatch. Nor kept: a refused request's rays for a later, smaller one,
  which only a probe-by-probe walk keeps deterministically; the prefix
  leaves a room less than one claim's rays.
- **D-86** Decision, 2026-11-24 (#879): every shader module and pipeline a
  frame's stages create is a compile job (AR-13), which completes D-71:
  after `Renderer::compile` and its jobs, neither a `compile` call nor the
  frames it readied create one on their thread. A stage holds its programs
  in the `Compiled` slot built for the geometry cache, as a set or as its
  whole lazily made bundle, and leaves a planning pass's commands out
  while they are missing; a stage whose result selects another's programs
  keeps that result outside the slot, and a program first used the frame
  after is asked for in the planning pass of the frame before. Not taken:
  splitting every stage's programs from its targets and bind groups,
  which restructures each stage for no gain over the bundle; and a list of
  variants to precompile, which restates the stages' choices apart from
  their drawing (D-71). `sgl-post-fx` gets a `PipelineCompiler` of its
  own, restoring DiligentFX's pending state (PROVENANCE DFX-2), so it
  still knows nothing of SGL3D. `sp-fidelity`'s pipelines stay the port's:
  an FSR view creates its context's (10 for FSR2, 12 for FSR3 at 0.3.3) in
  the `View::new` or `View::resize` that builds the context, and a few
  helpers at that context's first dispatch, in the frame after. A
  planning pass no longer runs FSR: one that did restarted the view's
  accumulation and moved its jitter sequence, so a compiled FSR view's
  frames differed from an ordinary one's. Stages that landed while this
  was built (depth of field, planar reflections, a game's HDR effect, sprites,
  material mip chains, outlines, instance footprints)
  joined the same way. Probe captures, a live probe's
  refresh among them, still create their own programs: `compile` readies
  frames (#889; for live probes, superseded by D-90). A job's body is where #880 starts WebGPU's asynchronous
  creation through `sgl-webgpu` (D-75); `Compilation` and `CompileJob`
  keep their shape.
  As built (Apple M5, Metal; Chromium 149 through `sgl-webgpu`; shared
  machine, provisional), the `loading` example's block world needs 46
  pipelines and 9 shader modules for its first frame, 34 jobs. Warm, from
  the loop's start to the first level frame complete: 76 to 79 ms with
  four or eight job threads (45 to 48 ms compiling) and 117 to 129 ms with
  one, against 112 to 129 ms ordinary, whose first `render` takes 91 to
  105 ms on the loop's thread; the longest gap between loading-screen
  frames is 29 to 32 ms compiled (the planning pass's own frame setup)
  against 118 to 134 ms ordinary. On starts where the driver compiled
  (1.4 to 5.2 s of compiling) the longest gap stayed 29 to 41 ms, where
  D-71's first step stalled 2.5 to 5.9 s. In Chromium, warm, jobs paced on
  the queue's work-done callback: one job a batch, startup 442 to 450 ms
  and a longest gap between animation frames of 23 to 28 ms; four, 275 ms
  and 34 to 37 ms; ordinary, 217 to 225 ms and 156 to 160 ms. Jobs run
  every animation frame without that wait piled up in the browser's GPU
  process: one cold start stalled 5.0 s. The startup comparison's
  prepared path (#852's harness) readies SGL in 109 ms cold and 26 ms
  warm, its longest startup frame gap 15 to 18 ms, where three.js r187's
  `compileAsync` took 330 and 53 ms with a gap of 75 to 84 ms.
- **D-87** Decision, 2026-11-24 (#860): a material's occlusion map in an
  image, sampler, UV set or transform of its own and `KHR_materials_specular`'s
  specular and specular colour maps shade on the Extended binding tier, in
  group 2 bindings of their own (22–24, map slots 16–18); on Basic they give
  way to their factors, and an occlusion map that is the metallic-roughness
  map's slot (ORM) is read from that map's sample on both tiers. glTF 2.0
  (3.9.3) and the extension define them: occlusion 1 + strength · (red − 1);
  a dielectric's F0 min(the IOR's F0 · colour factor · the colour map's
  sRGB-decoded RGB, 1) · strength factor · the specular map's alpha, its F90
  that strength, and a metal untouched; three.js r187 and Filament ef1a133
  read the same channels in the same colour spaces. A material without
  them costs what it cost before, by construction: raster samples them in
  programs that compose their sampling provider, which only a material that
  has one draws with (`Variant::occlusion_specular`, one variant whichever
  it has); every other material's programs compose a fallback that
  references none of their bindings; ray hits sample them behind a lit
  constant only a scene that holds one sets (`LitConstants::occlusion_specular`,
  which the geometry pipelines' keys leave out); and the record keeps its
  layout, the three bindings' sets, transforms and sampler states in one
  word outside it that only their samples read (group 2's `more_maps`, the
  ray record's word after `baked`), a hit on that set taking it from its
  triangle. Compared program by program from wgpu-hal's generated MSL for
  scenes without the maps, against the base: every program but the opaque
  fragment program is the base's but for unused constants and the order of
  two functions, and that one, and the dynamic GI trace, execute the base's
  code but for multiplications by a constant 1 and a mask's value; group 2
  binds three more white textures, which those programs do not reference,
  and its transform rows grow from 528 to 624 bytes, unread. Measured
  (Apple M5, Metal, 1920×1080, alternating before/after pairs under the
  shared lock on a busy machine; a lit scene whose 16 materials sample base,
  metallic-roughness and normal maps; after − before, median and range):
  without the maps, the opaque geometry and lighting −0.10 ms (−0.42 to
  −0.02, six pairs; 3.56 ms against 3.65) and the dynamic GI probe rays
  +0.004 ms (−0.006 to +0.012, six pairs; 0.144 ms against 0.142), each
  inside the pairs' own spread. Packed occlusion draws with those programs.
  With the three maps on every material, as 256² noise images, the opaque
  geometry and lighting take +0.80 ms (+0.66 to +1.26, five pairs; 4.58 ms
  against 3.58), and on one-texel images, which stay in cache, +0.07 ms
  (−0.08 to +0.34): the rest is their texels' memory traffic. Not taken,
  each built and measured first: the sampling gated by the record's bits in
  every program, then by a pipeline
  constant over one program, which left the bindings and dead code in every
  program and cost a material without the maps about 0.03 ms of 3.0 in the
  first measurements; the new slots' bits and sampler states in the
  record's padding, which made every ray hit decode two words more and pass
  the whole record to each map sample, about 0.016 ms of 0.13 on the
  dynamic GI probe rays; a second group 2 layout for materials with them,
  which would double group 2's pipeline layouts for three textures other
  programs never read; and a packed fast path for the two specular maps,
  which neither the extension nor its exporters define. Game shaders are
  validated against the fallback programs only: the sampling provider
  differs in function bodies that name SGL3D's own, reserved declarations.
- **D-88** Decision, 2026-11-24 (#861): a glTF primitive whose material
  takes a vertex tangent frame (a normal map, anisotropy, or a clearcoat
  normal map on the normal map's set) and that carries no `TANGENT` gets
  MikkTSpace's frames at import (`LoadOptions::tangents`,
  `TangentFrames::Generate` by default; `AuthoredOnly` skips it), through
  Bevy's `bevy_mikktspace` 1.0 with its `corrected-edge-sorting` and
  `corrected-vertex-welding` features, once a mesh however many nodes use
  it; and a material takes its meshes' vertex frames for its normal maps
  while every mesh drawing it has one (`MATERIAL_BINDING_VERTEX_FRAMES`,
  which the scene sets before a frame or a probe capture draws it, so a
  record it has not reached takes the derivative and triangle frames),
  those frames otherwise. Why: glTF 2.0 3.7.2.1 defines absent tangents as
  MikkTSpace's, the frame a baked normal map expects. The per-triangle
  frame turns at triangle edges where the bake's turns smoothly: on the
  Khronos Avocado, against its own tangents, it is 22° off at ray hits
  around its cut face (52° on a few pixels of a side view) where generated
  frames are within 2.2°. An anisotropic file without tangents loaded only
  with them. Measured (Apple M5, shared machine, provisional): about 0.75
  µs a triangle, native and wasm32 in V8 alike, but the square of the
  triangles sharing one vertex (fans of 1 000, 4 000 and 8 000 about 6, 84
  and 331 ms: MikkTSpace's grouping compares a vertex's triangles
  pairwise, which `bevy_mikktspace` keeps although no angular threshold
  splits groups here), so a primitive in which more than 1 024 triangles
  share one vertex keeps the per-triangle frame and is reported
  (`Ignored::TangentFrames`, #902): 331 ms / 8 000² ≈ 5.2 ns a pair, so
  the worst case under the cap costs about 5.2 ns × 1 024² ≈ 5.5 ms, while
  a 256-segment disc's centre or cone's tip still generates; an upstream
  change in `bevy_mikktspace` skipping that comparison when no threshold
  is set would make the cap unnecessary. NormalTangentTest 7 ms (about
  35% of its 20 ms native load), DamagedHelmet 12 ms (about 3%),
  AntiqueCamera 16 ms (about 4%); splits add at most 63 vertices (2 KB
  packed). Neither #852's opening scene nor Bistro nor Sponza generates
  (no normal maps, or `TANGENT` on every primitive); the browser module
  grows from 1 344 221 to 1 356 523 B brotli (+12.3 KB, 0.9%) in the `web`
  profile, and the opening scene's first visible world moved within noise
  (319 ms cold with generation, 302 without, three.js 298–306 in the same
  runs). Not byte-exact with mikktspace.c: the corrected features change
  only the last triangle's edge sort and the welding of vertices that
  differ in NaN or in the sign of a zero (compared by `total_cmp` where
  the C compares with `==`); they gave the same tangents as the default
  features on the Khronos NormalTangentMirrorTest (Blender-written, within
  0.028° and every handedness equal), Avocado and WaterBottle, and are
  2–4× faster. The material-level rule reuses the count of frameless
  meshes the scene keeps for anisotropy, with no varying or pipeline key;
  a mesh-level bit would take a varying (14 of 16) or a sentinel in the
  tangent's interpolated handedness. A vertex MikkTSpace leaves without a
  frame (degenerate coordinates alone) takes one in its normal's plane, as
  Bevy takes MikkTSpace's default there, so its mesh keeps its vertex
  frames. Not taken: porting mikktspace.c into `content` as the Meshopt
  decoders were (#854), since Bevy's crate is that port, safe,
  dependency-free and fuzzed against the C original; Bevy's own use, which
  writes each corner's tangent into its shared vertex, so a mirrored seam
  keeps one frame where SGL3D splits.
- **D-89** Decision, 2026-11-24 (#880): in the browser a compile job
  starts WebGPU's asynchronous pipeline creation through `sgl-webgpu`
  (D-75) and returns, so the page keeps presenting while the browser
  compiles. A slot's closure creates its pipelines through the `Creator`
  it is lent and returns a `Creation`, combined with `map`, `zip`, `array`
  and `all`; on native a creation is the value itself, so native creation,
  its timings and a game that never calls `compile` are unchanged. A job
  pushes validation and internal error scopes, runs the closure and pops
  them in one task, and stays pending until the browser resolves its
  creations and scopes; `Compilation` and `CompileJob` keep their shape.
  A frame that meets a job the browser is still compiling cannot wait, so
  it creates the program again in place, as it creates any missing one,
  and drops the job's late result: a closure may run twice. `sgl-post-fx`'s
  `DescribePipeline` hands its descriptor to a sink SGL3D points at its
  creator, so the crate still knows nothing of SGL3D. Not taken: leaving
  the draw out until its pipeline is ready, as Bevy and three.js do, which
  would make drawing without `compile` differ (D-71). Amends #880's plan
  to delete pacing: starting a creation still costs the browser's GPU
  process some work, so a game may start every job at once, ready
  soonest, or a handful a frame, smoothest. As built (Apple M5, Chromium
  149, shared machine, provisional; before is this change with jobs
  creating synchronously, as D-86 left them): the `loading` example's
  block world with every job at once reaches its first level frame in 150
  to 175 ms with a longest gap between animation frames of 67 to 76 ms,
  against 233 to 258 ms and 161 to 180 ms; eight jobs a frame, 192 ms and
  15 ms against 233 to 249 ms and 67 to 68 ms; ordinary, 225 to 242 ms
  and 175 to 184 ms. A cold start compiling for 4.7 s kept its longest gap
  at 76 ms. Bistro readies in 87 ms against 147 ms, its longest gap 14 ms
  either way; the startup comparison's prepared path readies cold in 83
  ms with a longest gap of 20.5 ms against 118 ms and 37.9 ms, and warm
  in 26 to 29 ms with 16 to 19 ms either way. Native, alternating with
  `main` under the same load, did not differ: four job threads 77 to 100
  ms against 91 to 98 ms, ordinary 113 to 179 ms against 110 to 210 ms.
  The asynchronous creation's shape follows gfx-rs/wgpu#10438; the
  creator began on the `t3/evaluate-sgl3d-renderer-alternatives` branch.
- **D-90** Decision, 2026-11-24 (#889): `Renderer::compile` readies the
  first refresh of each of the scene's live probes as well as the frame,
  so after its jobs that refresh creates no shader module or pipeline on
  the thread that calls it. In its planning pass, after the views, it
  runs a planning capture for each live probe: the refresh's own
  `encode_capture`, through the primary view with its input and settings,
  at the probe's centre now and leaving out its hidden groups, all six
  faces, into the dropped encoder, with capture views, a shadow-record
  copy and a face target of its own made for the call. The probe prefilter's
  programs become one `Compiled` slot the renderer holds for every
  capture, a bake's too, kept once made as a stage keeps its programs;
  its sized targets stay in `ProbePrefilter`. A scene without live probes
  plans nothing more, and a game that never calls `compile` creates at its
  first refresh what it did. Not taken: the guide's advice until now, a
  refresh made while the level loads, which compiles the capture's
  programs one after another on the loading thread and publishes a cube
  lit before any frame (no procedural sky, no local-light shadows, which
  a refresh takes from the view's last frame); a planning capture with
  unculled faces or without the probes' hidden groups, which asks for
  variants no refresh draws; planning into the refresh's own staging and
  views, which changes what a refresh in flight keeps; planning only one
  probe, which leaves another's variants (a material only it shows) to
  its first refresh; planning bakes, which `compile` cannot foresee.
  Measured (Apple M5, Metal; Chromium 149 through `sgl-webgpu`; shared
  machine, provisional) on the `loading` example's block world with a
  live probe at the camera's start, warm unless said. Natively, the first
  refresh took 7.9 to 10.6 ms on the calling thread and created 4
  pipelines without `compile`, as on the commit before (7.8 to 8.0 ms,
  4 pipelines), and 623 to 637 ms on a start where the driver compiled;
  after `compile` it took 2.0 to 2.4 ms and created none, on such a start
  too. `compile` ran 42 jobs, against 38 with the probe removed: three are
  the capture's (the prefilter's set of two pipelines, and two geometry
  variants) and one the frames' probe culling; its calls took 1.3 to 2.0
  ms each on the loop's thread with the probe and 2.0 to 3.3 ms without,
  within the machine's noise. In Chromium, with D-89's asynchronous jobs,
  the call took 1.1 to 1.6 ms either way; without `compile` the refresh
  completed on the GPU 23 ms later and held a loading-screen frame 11 to
  12 ms while the browser compiled, and after it 15 to 16 ms later,
  holding none.
- **D-91** Decision, 2026-11-24 (#842, #901): screen-space indirect light
  places a slice's samples at `(k + noise) / n` of the projected radius
  plus XeGTAO's 1.3-pixel floor, evenly as the visibility-bitmask paper
  spaces them (`xegtao_sample_s` in `xegtao_kernels.wgsl`, which ambient
  occlusion shares, squared); it releases its pipelines, programs and bind
  groups with its targets in the first frame no view runs it, and
  `Renderer::compile` readies them again as jobs once it is back on.
  SSRT3's `radius / (steps + 1)` never sampled the last step of the
  radius. `receivers_toward_the_radius_take_coverage` reads `Low` once
  settled (16 frames): `Low`'s one slice a frame is one direction, so a
  single frame shows its noise draw. The steps planned to make `Low` cost
  what ambient occlusion does were dropped: choosing the depth mip by
  distance (XeGTAO's rule) and `Low`'s nearest-texel read showed no
  measurable saving, and `Low` at 5 steps a side, about 0.6 ms on `street`
  and nothing measurable on `bevy`, made the bounce by a wall 38% dimmer.
  The cost target was not reached; the timing was stopped at the owner's
  word after four clean rounds. On an Apple M5 at 1920x1080 on
  `bistro-daylight` (ambient occlusion at Medium, median and range of four
  interleaved runs) `Low` adds 4.1 (3.7–5.1) ms to the frame on `street`
  and 3.8 (3.5–5.2) on `bevy`, `High` 5.4 (5.1–6.2) and 4.6 (4.5–5.4), and
  the spacing fix changed neither measurably. The even spacing is
  superseded by D-103: the samples are squared toward the receiver.
  Rationale: the radius a level uses is the distance out to which it finds
  a surface, and a feature that is off holds nothing.
- **D-92** Decision, 2026-11-24 (#881, closed not planned): a `View` is
  not made `Send`. #881 asked for it so a native game could run
  `Renderer::compile` on a loading thread; since then every stage's
  programs compile in jobs the game runs on threads of its choosing (D-86),
  and `compile` itself only plans. What is left on the thread that owns the
  view is FSR's own pipelines, which `sp-fidelity` creates where
  `View::new` or `View::resize` builds its context, behind the game's
  loading screen, and nothing for a view that does not select FSR. Against
  that, `View: Send` would bind every field of every later stage and
  anything a game hands a view, need a breaking release of the port for its
  shared handles, and hold on native only, since WebGPU's objects do not
  cross threads. If FSR's hold at context creation comes to matter, the
  route is narrower: `sp-fidelity` hands its pipeline creation out as jobs,
  as every stage of SGL3D does (AR-13), which removes the one exception
  without constraining the view. Not built now: no game has shown the hold
  to matter (D-76).
- **D-93** Decision, 2026-11-24 (#905): the soft shadow filter follows a
  receiver's plane no steeper than 10 m toward the light per metre across
  (`receiver_plane_normal`), DiligentFX's default
  `fReceiverPlaneDepthBiasClamp`, which #841 had left out. Unbounded, a
  receiver nearly edge on to its light compared its uphill taps past any
  occluder above it and took up to half the light through it, which
  Sponza's normal-mapped curtains showed as speckles. Known limit, accepted:
  a surface the light grazes within 5.7° of edge on counts some of its own
  texels as blockers again, so open ground under the default 0.53° sun
  keeps 0.91 of its light at 2° high and all of it from 4°, and under a sun
  widened to 6–10° keeps 0.22–0.86 from 2° to 5° high (1 unbounded; the
  fixed filters 0.81–0.89). A light of radius 0.5 m still lights points
  0.3–0.5 m beneath a roof it meets edge on at 0.08–0.17.
  Rationale: a leak of up to half the light through a solid occluder is
  worse than dimmer open ground under a sun below 6°, and the bound is the
  ported reference's own.
- **D-94** Decision, 2026-11-25 (#914): SGL has kinematic physics, in its
  own crate `sgl-physics`, for 2D and 3D: shapes, queries, worlds a game can
  answer for itself (tile and voxel grids among them), a mover, moving
  colliders, triggers and planar bumps. It has no rigid-body simulation: a
  game whose play is stacking, joints or rag dolls adds Rapier itself. The
  crate's state is plain data so that authority, prediction and replay over
  `sgl-net` are a copy and a repeat. Box against box is SGL's own
  closed-form sweep; round and rotated shapes are ported from the collision
  half of Box2D and Box3D (MIT). Porting Jolt, or all of Box2D or Box3D, was
  declined: the owner's games are kinematic, a C or C++ engine fits the Rust
  browser build badly, and whole-world snapshots (experimental in Box2D 3.2,
  not offered for rollback in Box3D) are a heavier way to roll back than
  copying a body. `sgl_core::collision` moves into the crate and is deleted
  from `sgl-core`. Supersedes D-33.
  Rationale: the games had each rewritten the same movement, collision and
  prediction code, and their networking model wants pure functions over
  plain state, identical on native and in the browser.

- **D-95** Decision, 2026-11-25 (#918, owner's direction): the line SGL
  drew at "prediction is the game's" is not a strict boundary. The
  bookkeeping moves into SGL as `sgl_core::prediction`: input history with
  reset and replay, a server input queue, a fading visual correction,
  snapshot interpolation, previous and current samples, and their counters.
  Policy stays the game's: what is predicted, the messages, who has
  authority, and when to snap. The game gives its step and interpolation
  functions; SGL owns no loop, connection or message. A correction fades
  linearly to zero over a time the game chooses, so it reaches zero exactly
  without a hidden snap threshold.
  Rationale: SGL's point is to absorb what several games can reuse, and
  things move into it as they are needed. Policy differs between games;
  the bookkeeping does not. Six of the owner's games wrote it, a hundred or
  two lines a side, and it is where their netcode bugs lived.

- **D-96** Decision, 2026-11-25 (#915): the frozen cross-target digests of
  `tests/sgl-physics/tests/parity.rs` are refrozen by each slice of the
  kinematic physics plan (#914) that adds to their levels, changes a state
  type's encoding or changes a movement rule, until the crate's first
  release. They exist to show that native and `wasm32` agree, which each
  refreeze confirms on both targets, and no game depends on their values
  yet. The commit that changes one says what changed it. #914's review
  fixes changed the collider encoding; #915 added ramps to the levels, the
  cut to the encoding, and the floor rule; #916 grew `Contacts`' encoding
  and added mover walks to the levels, and its review fixes changed the
  mover's velocity rule, floor, step-up and push-out; #924's fixes made
  the mover keep a step's motion as a translation from its start and
  normalise every direction by its largest component first; #920 grew the
  encodings of `Collider` (its velocity and push) and `Contacts` (`crushed`,
  `carried_by`, `pushed_by`), with every body in the existing walks moving
  bit for bit as before, and added a walk among moving colliders; #923
  added the surfaces drive, and made rays exact against balls, capsules,
  polygons and triangles, which changed it and the 2D round slide walk;
  #924's second pass made a planar heading normalised by that same routine,
  which changed the planar pile-up by the last bits of its turned headings;
  #924's close-out normalised a planar heading's turn by that routine too,
  which changed the pile-up's turned headings again in their last bits, and
  measured the push-out's way out of a round or convex collider from the
  collider's own surface, which changed the round walks where they push out.
  After the first release a change to one is a breaking change like any
  other frozen
  value.

- **D-97** Decision, 2026-11-26 (#928): `SnapshotBuffer` keeps two policies
  side by side. `push` and `sample` refuse a snapshot when full or not
  newer, drop what sampling has passed and extrapolate along the last two
  snapshots. `insert_recent` and `sample_with` keep the newest `capacity`
  ticks in tick order, replace a snapshot at a held tick, sample without
  changing the buffer and extrapolate from the newest snapshot alone with
  a function the game gives. Neither replaces the other: the first gives a
  single stream back-pressure and a history that playback consumes, and
  needs no velocity in the state; the second serves a track that fills
  while nothing draws it, that several views draw, or whose snapshots
  carry authoritative velocity, where one snapshot must already move.
  Rationale: the choice is the game's policy for each track (D-95), and
  both share one buffer, one playback setting and one rule for where an
  instant falls, so nothing is implemented twice.

- **D-98** Decision, 2026-11-26 (#927): `bevy_mikktspace` is optional,
  behind `sgl-3d`'s `mikktspace` feature, on by default, and nothing else
  in `content::tangents` depends on it. Without it `TangentFrames::Generate`
  generates nothing: a primitive it would frame takes the per-triangle
  frame (what `AuthoredOnly` gives, and a primitive over the D-88 cap
  takes) and is listed as `Ignored::TangentFrames`, and an anisotropic one
  fails the load, naming the feature. Why: a game whose dependency policy
  excludes Bevy crates (Steveworld's) exports its tangents or builds its
  meshes in code, and needs no generator. Not taken: removing `Generate`
  from the enum without the feature, which would make the same game code
  compile under one feature set and not another; making the default
  `AuthoredOnly` without it, which would make what a load does depend on
  which crate in a build enabled the feature.

- **D-99** Decision, 2026-11-26 (#930): picking is its own query,
  `sgl_physics::ray_spans`, beside the contact ray, not a mode of it. It
  lists every collider whose closed solid a ray touches, with the stretch
  of the ray in each, and leaves `ray`, `cast` and the mover as they were.
  Declined: a flag on `ray` to keep grazes (one function with two meanings
  of "meets", and still no answer for a start inside); growing the shapes
  or the ray by a margin (a ray beside a block would pick it, by a length
  no game chose); and reporting only the first span (a ray that starts in
  one collider could never reach the next, and which of two voxels owns a
  shared face would be SGL's rule). Sensors are listed, as `overlaps`
  lists them, because a pick volume need not block. A 3D convex shape is
  not: a triangle has no solid and `ray` meets it from either side, and a
  hull stores no faces.
  Rationale: a contact needs an approach, so a ray along a face, a tangent
  and a start inside are rightly no contact, and a pick needs all three. A
  voxel game selecting blocks and aiming at a target ball from inside it
  had to keep its own ray tests for those.

- **D-100** Decision, 2026-11-26 (#932): secondary motion is driven
  through bones. Chains of rig nodes are simulated on the CPU and written
  into the pose, ported from Godot's `SpringBoneSimulator3D` (VRM spring
  bone), and reach the frame through the skinning that exists. Per-vertex
  cloth is not built: it needs a new deformation input through the deform
  stage, the ray source and motion vectors, and costs more per character
  than a scene of many players in a browser affords, to gain fine wrinkles
  that bone-driven sheets do without. Revisit it when a game has a garment
  in close-up that bone sheets cannot carry. A rigid-body engine is not
  involved: Rapier has no cloth. Departure from Godot and VRM, which
  integrate once per rendered frame: a fixed 1/60 s step with interpolated
  output, since per-frame drag makes the same hair looser at a higher frame
  rate. Second departure: the upstreams restore a bone's length after
  pushing its tail out of a collider, which leaves it up to 38 mm inside a
  0.10 m sphere in SGL's port; SGL then solves both constraints together on
  the circle where they meet, so a garment does not sink into the body it
  covers. Third departure: bone lengths, tips and radii scale with their
  node and the instance, which Godot leaves unscaled, so a rig authored in
  centimetres under a 0.01-scale root, or an instance a game scales, keeps
  its colliders. Fourth departure (#986): Godot's capsule leaves a point
  past its head unmoved when its segment's squared length is under
  `CMP_EPSILON`, a length under 3.16 mm, while it pushes a point behind
  the head out of the head's sphere; SGL pushes from a short segment as
  from any other, so a capsule a game shrinks to a sphere-like stub keeps
  tails out on both sides.
  Sheets (#933): capes and skirts are chains linked at each depth by
  distance constraints solved by position-based dynamics (Müller 2007;
  Jolt's edge constraint, rigid, five iterations), the bone tails as
  particles. Two departures. No shear links, which Jolt and
  SPCRJointDynamics put across each cell: bones do not stretch, so a cell
  with both diagonals fixed is a rigid plate and a sheet cannot shear (six
  chains in a closed ring under gravity and a level force settle 1.14 rad
  from the direction free chains take with them, within 0.001 rad
  without). Bones and links alone are a Chebyshev net, the kinematic model
  of woven cloth (Mack and Taylor 1956), and each chain's stiffness resists
  shear. Links that act only when stretched were tried and rejected: chains
  pushed the same way pile together (spacing down 93%). Links collide with
  the colliders as segments, as SPCRJointDynamics' do, by position-based
  projection of the contact point, so a collider wider than the gap between
  two chains does not wedge them apart (a 0.07 m sphere driven between two
  chains of an 8-chain skirt stretched their link 56.7% with tails
  colliding alone, 8.2% with links colliding). The nearest points of a
  link and a capsule are Godot's `get_closest_points_between_segments`
  with one change: segments are parallel by their angle, where Godot
  compares a length to the fourth power with a fixed threshold, which took
  every link of a quarter-size character as parallel to the capsule (link
  stretch 22.6% before, 7.9% after). The cloth between links does
  not collide (triangles against spheres and capsules): the spacing rule in
  the package guide avoids it at the chain counts bone skirts use, and the
  triangle tests would be the larger part of a step's cost (#934).

- **D-101** Decision, 2026-12-04 (#937): the ray-traced shadows denoise every
  slot that holds a light with AMD's shadow denoiser, a chain of passes
  for each word of four slots, and Wicked's temporal blend
  (`rtshadow_denoise_temporalCS.hlsl`) is removed. Departure from Wicked
  Engine, which denoises its first four lights and blends the rest.
  `Settings::ray_traced_shadow_quality` keeps D-29's role, with High three
  filter passes and Low two, both over every slot. Why: the blend's 3×3
  clamp and fast response kept a soft light's penumbra grainy and biased,
  and the slot a light lands in follows the atlas's ranking, not the
  light's size, so soft lights (0.22–0.85 m in a consumer's scene) took
  it. Measured in `a_soft_light_s_shadow_does_not_depend_on_its_slot`
  (a 0.5 m point light, 1840 penumbra texels): before, the light in slot 4
  differed from the same light in slot 1 by up to 175 of 255 steps, with
  mean error against the analytic share 0.109 against 0.064 and grain
  0.079 against 0.002; after, the two slots agree exactly. Cost, natively
  on Metal on an Apple M5 at 1920×1080 on the streaming example's routes,
  median ms of the stage's pass groups (rays, tile classification, filter,
  temporal blend, upsample; total):

  | Route, quality | Before | After |
  | --- | --- | --- |
  | walk (one word), High | 0.95, 0.47, 1.39, 0.73, 0.36; 3.90 | 0.99, 0.49, 1.41, –, 0.39; 3.27 |
  | walk (one word), Low | 1.12, 0.40, 0.55, 0.76, 0.45; 3.29 | 0.98, 0.51, 0.94, –, 0.39; 2.82 |
  | torches-1024 (four words), High | 1.21, 0.47, 1.39, 0.78, 0.38; 4.22 | 1.11, 0.89, 6.08, –, 0.42; 8.49 |
  | torches-1024 (four words), Low | 1.25, 0.37, 0.54, 0.80, 0.38; 3.33 | 1.14, 1.32, 4.06, –, 0.42; 6.94 |

  A scene whose lights fit one word saves the blend; each further word
  costs about 1.7 ms at High and 1.4 ms at Low. Each word that holds a
  light keeps its own history and moments, 96 bytes a tracing texel (about
  50 MB at 1920x1080, 200 MB at 3840x2160), from the frame it first holds
  one until the view is resized; the scratch half a word's passes use
  within their own chain is shared. Not taken: keeping the blend
  as Low's path for slots past the first word (a second path for the same
  shadows, with the defect the change removes); a denoiser chain for
  slots 4 to 15 at a fixed reduced quality (the slot would still decide
  how a light looks).
- **D-102** Superseded by D-103. Decision, 2026-12-04 (#936): screen-space
  indirect light does not accumulate what a moving hit covers. The gather tells a hit that
  moves against its receiver from one that does not, by the G-buffer's
  motion (the hit's displacement in the world over the last frame against
  the receiver's, still below `distance * SCREEN_INDIRECT_STILL_TURN`:
  under one of the search's 32 sectors over the history's 16 frames), and
  returns two shares. The accumulated one is the still hits' light and
  coverage, taken as if no moving hit were there, with the moving hits'
  own light; it keeps the 16-frame history. The moving one is the frame's
  own: what the moving hits cover and, as light taken away, the still
  light they hide, under XeGTAO's three-pass denoise. The kept result is
  their sum. Where moving hits cover anything the accumulated coverage's
  history counts for at most `variance / moving²` frames, by a count of
  its own, and takes the three-pass level's coverage by as much, since a
  hit that starts or stops moves its coverage between the shares (SI-7).
  The whole gather was accumulated before, as SSRT3, Godot's SSIL and
  Wicked's SSGI accumulate theirs, and a moving occluder's coverage stayed
  where the occluder had been: a walking character left dark copies of its
  legs on the ground behind it. The band reached as far behind the occluder
  as the search's assumed thickness, 1 m, since ground it had just
  uncovered restarted its history with the occluder beside it. Measured in
  `scenario_screen_space_indirect` (a post walking 0.125 m a frame over a
  lit floor at High, the mean of the ground it left 2 or more frames
  before, against the same ground beside a post standing one frame back):
  under a still camera 0.1350 against 0.1476 before (8.6% dark) and 0.1476
  against 0.1476 after, within the gather's noise (0.0015); under a camera
  that follows the post 0.1307 against 0.1440 before (9.2%) and 0.1455
  against 0.1440 after (noise 0.0021). The ground about the post three
  frames after it stops was 7.8% bright before and is within noise after.
  A moving hit's light stays in the history: taken from the frame alone,
  as its coverage is, a small bright emitter that moves (a glowing
  character) showed its single-sample outliers as sparkles on what stood
  near it, which the history averages; its light therefore trails it as
  any change of light does (SI-5), which the dark wake's cause, coverage,
  no longer does.
  Rejected: gathering in the same frame (no prepass, D-65); clamping the
  history to the frame's neighbourhood, DiligentFX's mean ± γσ, which the
  single-frame gather's noise makes either blind or noisy and which does
  not reach ground uncovered a frame ago; a shorter history, which trades
  the wake's length for noise everywhere. Cost on an Apple M5 at 1920x1080
  on `bistro-daylight` `street` at High, before the light was moved back
  into the history: 1,320 frames took 22.9 s before and 23.1 s after (mean
  of five interleaved runs each, which ranged over 2 s), no difference
  resolved; the per-pass timers do not separate the pass's dispatches on
  Metal. Accepted limits: the moving share has no history, so it is as
  noisy as three denoise passes leave one frame's gather, and it lies one
  frame's motion behind its occluder (SI-2).
  Rationale: a history holds what stays put; an occluder that moves has
  none to keep.
- **D-103** Decision, 2026-12-04 (#936): screen-space indirect light is
  four steps, bounce sources, gather, SVGF's accumulation and its à-trous
  filter, and a history the scene has left behind is restarted by a control
  chart, not split by motion. This supersedes D-102 and D-91's even
  spacing; D-65's arrangement and estimator stand.
  The gather. A slice's 32 sectors are equal shares of the measure GTAO
  integrates in it, the integral of cos α |sin(α + γ)| over the hemisphere,
  γ sin γ + cos γ in all, so every sector weighs the same and a sample sets
  the sectors between its two angles, the bounds rounded by a noise so the
  sectors set are on average the measure covered, however narrow. Nothing
  is cut per slice: one slice may cover more than the hemisphere, the mean
  over slices is exact, and coverage is brought to 1 only where the kept
  result is packed. Against 64-bit quadrature the measure below an angle
  errs by at most 1.5e-7, and its mean over slices is 1.000000 for normals
  tilted 0° to 85° from the view. A sample stands where its depth was read
  (a bounce source keeps the place of what lights it) and its angles are
  measured in its own slice, by exact arc tangents, so a plane's samples lie
  on the plane at any slope: an open plane facing the view gathers exactly
  nothing, and one sloped a coverage of 1.6e-5 at most, the G-buffer's
  16-bit normal. Samples are squared toward the receiver (XeGTAO's and
  Bevy's power 2) and read the level XeGTAO's offset 3.3 gives. That rule
  was measured against the same offset at 2.8 and a level as wide as the
  gap to the next sample: the wall integral's error is the same for all
  three; the gap-wide level flickers a fifth as much at 5 m (0.045 against
  0.226 a texel) and gives two emitters of one power, 0.1 m and 0.4 m
  across, 1.23 and 0.89 of the integral at 1 m where XeGTAO's gives 1.06
  and 1.03, so XeGTAO's stays. On the plane-and-wall fixture at 1 m the
  gather's mean lies 0.032 (Low) and 0.033 (High) from an independent
  hemisphere integral on average, 0.052 and 0.059 at most, and on a floor
  seen at a grazing angle 0.016, 0.035 and 0.027 at most.
  The accumulation. SVGF's, at most 16 frames, with the moments of the
  gathers about each texel. One frame's gather is a few sectors of one or
  two slices, so neither it nor the frame's neighbourhood says whether the
  scene changed; the mean of the receiver's surroundings over the last few
  frames does. That fast mean (ReBLUR's fast history, rate 1/2, over the
  5×5 blocks of 2×2 texels alike the receiver, about a hundred texels,
  the texel's own gather left out) is read against the accumulated mean of
  the same surroundings as an EWMA control chart (Roberts 1959): within 2
  standard deviations the history stands, past 3 it counts for nothing, and
  the distance is the lesser of the Gaussian ratio and the root of the
  Poisson deviance, a gather being a count. A history only counts for less;
  nothing is clamped toward a mean (SI-7). Measured at High and the default
  radius, a post walking 0.125 m a frame over a lit floor, as shares of the
  post's own occlusion at rest: the ground it left is 8% darker than at
  rest under a still camera and 1% under one that follows it, where the
  accumulation alone leaves 51% and 50%; the ground about it three frames
  after it stops is 2% and 10% brighter, against 40% and 48%. Four frames
  after a post vanishes the coverage it left, 0.166, is 0.010 at Low
  (0.126 by the accumulation alone) and 4e-6 at High, and a removed wall's
  bounce is gone four gathers later. A moving emitter leaves 2% of its
  light behind it and its light lags 16% about it. A still emitter 0.1 m
  across at radiance 64 settles at 1.03 (Low) and 1.11 (High) of the
  integral at 1 m and one 0.4 m across of the same power at 0.99 and 1.00;
  the small one flickers 0.19 of its light a texel and 0.08 over its
  region at Low (0.14 and 0.04 by the accumulation alone) and 0.12 and 0.05
  at High.
  The filter. Three à-trous passes guided by depth, normal and the
  accumulated mean of each texel's neighbourhood, by the larger of two
  texels' deviations, so a pair weigh each other alike. SVGF's weight by
  the texel's own light keeps each bright find of a skewed gather where it
  is and out of its neighbours, which loses light and leaves the find to
  flicker; by the means the filter is a mean of the light, and what the
  accumulation holds the kept result holds (SI-8).
  Rejected: D-102's split, which read motion alone, not a light switched
  or an emitter gone, and needed a second sector mask, per-source motion, a
  share with no history and a count of its own; clamping the history
  toward the frame's neighbourhood mean ± γσ, which draws the accumulated
  light toward whatever one frame's neighbourhood found, for a small
  emitter mostly nothing; the chart over the 5×5 texels alone, which read a
  walking occluder later; A-SVGF's temporal gradients (Schied et al. 2018),
  which re-gather with last frame's noise and in a screen-space search read
  the camera's own motion as change; extending a sample half a gap along
  the receiver's tangent plane to weigh features smaller than the gap,
  which no source does.
  Cost on an Apple M5 at 1920x1080 on the plane-and-wall fixture at 5 m,
  300 frames by whole-run wall time: 3.5 ms a frame at Low and 4.2 at High,
  against 2.1 and 3.1 for D-102's pass. Its targets hold 133 bytes a
  half-size texel against 121 (about 33 bytes a render pixel).
  Accepted limits: a sample claims the sectors from the last one claimed up
  to its own angle, so a feature narrower than the gap between samples is
  weighed by where the samples fall, and at the 5 m radius a small emitter
  just above a wall's foot gathers 0.58 to 0.68 of the integral; the chart
  reads a gradual change two or three frames late, so a walking occluder's
  wake is small, not none as D-102 left it; and the pass costs about 1.1 to
  1.4 ms and 10% more memory than D-102's.
  Rationale: an estimator whose every step an analytic test holds, and one
  history rule that reads any change in what a receiver gathers.
- **D-104** Decision, 2026-12-05 (#989): the mover's step-up makes the
  requested move across `up` and no further, and a ball or a capsule whose
  bottom that leaves short of a step's edge then moves on straight across
  the edge (physics.md 17). It replaces the rule that made a round body's
  lifted move longer by a fixed distance, whatever the step's length. Why:
  that distance was meant to carry a round bottom over an edge, but it was
  added along the walk, so a wall the body slid along turned it into a run.
  Measured at 60 steps a second: a capsule of radius 0.5 walking at 1 a
  second into a tall wall at 45 degrees moved 10.40 along it in two
  seconds, with or without room to lift, against 1.41 with no step height,
  and reported a step every time; it now moves 1.41 and reports none. The
  old move also reached across an edge only by its part straight at it:
  at 60 degrees from straight at a step, a ball or a capsule walking at
  1 a second or less never climbed, and at 75 it reported about twenty
  steps while it slid along the riser; both now climb once, at up to 85
  degrees. The move on is against the normals, across `up`, of what
  stands in the body's way, so it has no part along a wall, and a step
  must gain two skins more than `block_epsilon`, so neither the gap a
  plain move stops at nor the sixty-fourth of a skin a round contact
  varies by counts as one.
  Frozen values: the two digests of the round bodies' mover walks in
  `tests/sgl-physics/tests/parity.rs` are refrozen, the same on native and
  `wasm32`; every other digest stands. `sgl-physics` is released, so this
  is the breaking change D-96 says it is: a ball or a capsule with a step
  height ends its steps elsewhere than under 0.14.
  Not taken: keeping only steps that end higher, which refuses a move
  that carries a body over a sill to the same height, and still keeps the
  run where a ramp beside the wall makes the longer move end higher;
  cutting a kept step back to the requested length, which leaves a round
  body on an edge too far back to be its floor, where it has no state to
  finish the climb from; and a larger `block_epsilon` for every body,
  which stops a box that a wall stopped a skin short from reaching it at
  less than a skin a step.
  Cost: a round body's step-up is up to five slides where it was three,
  the two more only when the requested move leaves it no step.
  Accepted limits: the move on is sized for a sharp edge, as the longer
  move was, so a lip rounder or more chamfered than it reaches is climbed
  only by a move long enough to carry the body onto it; and a round body
  can still come to rest beside an edge lower than its bottom's centre
  with no floor, before any step-up runs (#1001). On five stairs 0.15 to
  0.3 high, 2237 of 2400 seeded walks of a capsule and a ball reached the
  top, against 2020 before.
  Rationale: an edge is crossed along its own normal, so what the body
  gains over its request is what the edge needs and is never a run.

- **D-105** Decision, 2026-12-05 (#974): SMAA follows SMAA 2.8's `SMAA.hlsl`
  (iryoku/smaa 27fad0b) in three places where Three.js's port of SMAA 2.7,
  which SGL's began as, differs. `search_length` addresses the centre of its
  texel in the search table, where Three's address returned the right
  searches' first length to a left search that fetched crossing edges at all
  four texels, one pixel too far. The edges, weights, area atlas and search
  table are RG8, RGBA8, RG8 and R8, and an 8-bit stencil that edge detection
  marks masks the weight pass (usage note 9), with Bevy 9d12036's stencil
  states. Neighbourhood blending is `SMAANeighborhoodBlendingPS`: a pixel
  with a line on each of two opposite sides takes from both, in proportion
  to their weights, where Three's took from the heavier side and from the
  upper or left one at equal weights, so a line one pixel wide was smoothed
  on one side only.
  Rejected: discarding again after local contrast adaptation, which no
  reference does and which would mark a few pixels fewer for no change in
  the image; keeping the mask after the weight pass, which a tile-based GPU
  would then store every frame for nothing to read; `Depth24PlusStencil8`,
  three more bytes a pixel for a depth nothing tests.
  Cost on an Apple M5 at 3840x2160, 200 frames by whole-run wall time on
  slanted stripes with edges on about 2% of pixels, each build run alone:
  Medium 1.03 ms a frame against 1.12, Ultra 1.09 against 1.27. The targets
  hold 7 bytes a scene pixel against 16 (58 MB against 133 at that size),
  and the two tables 181 KB against 367. A weight is now one of 256 levels,
  as the reference's is.
  Rationale: each is the reference's own, the first a defect in the port
  and the others what the reference and Bevy do for less memory and work
  and an even result on thin lines.
- **D-106** Decision, 2026-12-05 (#958): ambient occlusion's temporal pass
  restarts a history the scene has left behind by a control chart, as
  screen-space indirect light's does (D-103), beside DiligentFX's gate.
  DiligentFX sets a history aside by `max(1, mf · count)` where it lies
  outside `γσ` of the frame's 3×3 visibility, and its motion factor `mf` is
  1 for a pixel at rest, so at rest the gate changed nothing: a still
  receiver kept an occluder's visibility after the occluder had gone, and
  stayed open after one arrived, a sixteenth less each frame.
  The chart (AO-11) keeps, for each pixel, a fast mean (rate 1/2) and an
  accumulated mean of the eight pixels about it, and one pixel's variance
  about the mean accumulated before each frame, less what the plane through
  the eight explains; from three kept frames it reads the fast mean against
  the accumulated one, standing to 2 standard deviations and restarting
  past 3. The history packs visibility and depth as whole floats and the
  count and the three statistics as half floats in the RGBA32Uint pair that
  replaces the RGBA32Float one, at the same 16 bytes a pixel.
  Rejected: making DiligentFX's gate act at rest (its box is the frame's
  3×3 deviation, which says nothing of how a pixel varies between frames:
  XeGTAO's noise after one spatial denoise varies more between frames than
  across three pixels, and a neighbourhood that flickers as one has no
  deviation at all, so the pass would stop averaging the still noise it
  exists to average, as `temporal_visibility_accumulates_and_rejects_invalid_history`
  holds); clamping the history into that box, for the same reason; a
  variance of the eight about their own mean alone, slope included, which
  left 44% of a box's occlusion on the floor three frames after it had gone
  where the plane's share taken out leaves 4%; reading the chart from the
  first or second kept frame, whose variance is too young: of a still
  scene's 14577 pixels at Low, 254 and 34 were off the mean of their 16
  frames against 8 from the third.
  Measured over the box-on-floor fixture at 260×196, Medium, still camera,
  the floor the box occludes by a tenth or more, three frames after the box
  is hidden or shown: 0.824 of the old occlusion kept before (the
  accumulation's (15/16)³), 0.042 and 0.029 after. Over the plane-and-wall
  fixture at Low, 16 still frames: every pixel holds the mean of its 16
  frames before, and all but 8 of 14577 after. Cost on an Apple M5 at
  1920×1080, the temporal pass alone over noise, 300 frames by whole-run
  wall time, interleaved twice: 0.62 ms a frame before and 0.75 after.
  Accepted limits: a change under about two deviations of the noise about a
  pixel is followed at the accumulation's rate; a history under three
  frames old is not read; beside a silhouette or a hard edge of occlusion
  the eight pixels' spread counts as noise and the chart reads less.
  Not taken: #958's plane-distance or normal test for AO-5's 1% depth test.
  The G-buffer's base normal is the mapped one, whose tilt on grazing
  ground moves a tap off the receiver's tangent plane by more than the
  test allows; a kept normal for the crease needs another history channel;
  and the pass would take the normals and the previous view it does not
  read today. AO-5 stands as DiligentFX's.
  Rationale: one history rule for both screen-space passes, which reads
  what changed and not what moved.
- **D-107** Decision, 2026-12-05 (#991): `planar::advance` bumps a pair that
  overlaps and is closing where it stands, and keeps each pair's answer
  between its searches while neither body changes; a search is not cut
  short at the earliest impact found so far (physics.md 20).
  The bump. A pair whose time of impact answered `Overlapping` was passed
  over and left to the separation at the step's end, so it kept its closing
  speed through the step: a car 2 long with its nose 0.05 into a fixed
  rail 0.2 thick, at 80 a second and 60 steps a second, crossed the rail's
  middle and was pushed out the far side, still at 80. Such a pair (spawned
  overlapping, landing on another as `collide` turns true, left
  overlapping by a cap) is now bumped at that instant with its manifold's
  normal and the point a hit takes, when it approaches there: the car is
  stopped and pushed back out the side it came from. A pair that overlaps
  and is parting, at rest or sliding past is only pushed apart, as before.
  It changes where a step with such a pair ends, so it is breaking in
  D-52's sense, as the mover's changes already under `Unreleased` are.
  Frozen values: none changed; the planar pile-up digest of
  `tests/sgl-physics/tests/parity.rs` stands.
  The kept answers. When a pair meets, where, and whether it approaches
  depend on its two bodies alone, so an answer is kept until either body's
  place, heading, motion over the rest of the step, velocity or spin
  changes in any bit, and reading it gives what searching again would.
  Most of a pile-up's impacts come at one instant, where advancing the
  bodies moves none of them and the bump changes two. Answers are kept
  from a step's second search, so a step without an impact allocates
  nothing more than before. Measured on an Apple M5, release, the best
  mean of five runs of 600 steps of boxes 2 by 1 driven together for two
  seconds: 0.033 ms a step to 0.025 for 12 bodies, 0.21 to 0.13 for 24
  (the worst step 1.7 to 0.9), 1.23 to 0.69 for 48 and 2.65 to 1.70 for
  100, every impact and body bit-equal with and without.
  Accepted limits: a body more than half way through another when a step
  starts has its way out on the far side, is not approaching along it, and
  is pushed out there as before; two balls at one point have no direction
  to be bumped along.
  Not taken: giving a pair's search the earliest fraction found so far as
  its upper bound (#991). Box2D's root finder starts each axis from that
  bound and answers a hit at the bound itself when the pair is within
  tolerance there, so a pair's time changes in its last bits, and a near
  tie changes hands, with whichever pairs were searched before it. Tried,
  it changed the pile-up digest and the impacts of four of those five
  scenes, for 0.22 ms a step to 0.20 at 24 bodies and 1.20 to 1.18 at 48.
  Nor keeping an answer across a move, its fraction rescaled to the rest
  of the step: every body's remaining motion restarts from where it stands
  with its heading blended anew, so a fresh search differs from the kept
  one in bits, and every step with two impacts at different times would
  change.
  Rationale: a bump belongs at the instant a pair is found closing, and
  work is saved only where the answer is provably the same.
- **D-108** Decision, 2026-12-05 (#955): the dynamic GI sample floors a
  probe's trilinear weight at 0.001 on each axis, as RTXGI's does
  (Irradiance.hlsl 118 at f33e496; practice only), and takes the lattice's
  last cell on an axis for a receiver on or past its high face.
  Wicked's weights reach 0, and Wicked weighs every probe. SGL3D's sample
  skips a probe that lights nothing (inactive, not yet blended, or dormant
  for a static receiver), so a receiver whose alpha is exactly 0 on an axis
  (on a lattice plane, and across the whole spacing past a low face, where
  alpha stays 0) and whose own plane's probes were skipped gave its cell's
  other probes no weight and kept its fallback, where a receiver any
  distance into the cell takes them at the volume's whole share. Past a
  high face both of the cell's planes were the face's own, so no other
  probe could weigh there and the faces differed.
  Before and after, over 27 probes written by hand, one plane's lighting
  nothing and the rest holding 0.5: a receiver on that plane, or past it as
  either face, took 0 at share 0, and takes 0.5 at the fade's share
  (`src/stages/dynamic_gi/sample_tests.rs`).
  Cost: the probes a step off a receiver's plane give it at most 0.006 of
  its light beside a probe that sees it (0.001 by the wrap weight's range,
  0.2 to 1.2), and a lattice plane belongs to the cell above it by that
  much.
  With it: a probe at the receiver's own position weighs in the backface
  test as one in its tangent plane, and a probe at its visibility point is
  seen, where the ported sample normalised a vector of no length; and a
  ray's hit is any distance from 0 to every rule that reads it
  (`ddgi_ray_hit`), where Wicked's blend's `ray.depth > 0` took a hit
  stored as 0 for a miss in the depth map, the relocation and the probe's
  class while the sky visibility took it for a hit.
  Rejected: weighing a cell's far probes only where its near ones are
  skipped, which changes a receiver's weights at once when a probe's class
  changes; and RTXGI's `pow(E, 1/5)` irradiance encoding or wider storage
  for half floats' steps: Rgba16Float is already finer than Wicked's
  R11G11B10 irradiance, and no leak was measured, so it is a perceptual
  trade and not a defect.
- **D-109** Decision, 2026-12-05 (#945): an instance's material override
  (`Scene::set_instance_material_override`) is data in its object record,
  applied in the shaders by every reader of a material's base colour, alpha
  and emission, in place of the per-instance copies of its materials that
  0.13.0 made for it.
  The copies were materials the rest of the scene did not know. Rays read a
  model's mesh records, so a faded instance still cast ray-traced shadows
  and stopped reflection and global illumination rays, and a hit showed
  neither tint nor emission. `set_lightmap` and `set_shader_parameters`
  wrote the materials they were given and never the copies, and
  `Scene::shading_changes` named a model's materials where the draws carried
  the copies'. Each overridden instance was a draw set, a parameter block
  and a bind group of its own, and each edit re-armed every local-light
  shadow cache.
  The record holds the tint with the applied alpha and the added emission,
  32 bytes an instance, behind a flag without which no reader takes them;
  one module reads them (`shading/object_override.wgsl`) for raster, the
  casters and ray hits alike ([Scene records](sgl3d-architecture.md#shared-contracts)),
  as Godot's per-instance shader uniforms and Unity's per-instance
  properties keep an instance's values beside an instanced draw
  (documentation; practice only).
  A fade is the instance's: the override's alpha under 0.999 draws its
  opaque meshes blended, where the copies took each material's base alpha
  times it. One flag then decides the instance's draw population without
  its materials and the ray predicate rejects its triangles before it
  samples a texel, and an opaque material's own base alpha stays ignored,
  as glTF's `OPAQUE` has it. The emission is added to the emitted light
  after the material's map, where the copies added it to the factor the map
  scales: a flash is then the same over the whole instance, in raster and
  in a ray hit, whatever the map holds.
  An edit marks antialiasing history at its own instance (M-23), not over
  every surface of its materials as an edit of what a shader reads does
  (M-16): a hit flash on one of many instances of a model costs that one's
  pixels.
  Rejected: keeping the copies and teaching the ray source, lightmaps,
  parameter blocks and shading changes to follow them (four second paths,
  AR-11, and still a draw an instance); a storage buffer of overrides
  beside the records, as shader data has, which only shader programs read:
  every program that reads a material would bind it, against Basic's
  binding budget; an alpha mode per instance in the pipeline key, which
  would split a set by instance.
  Accepted limits: every instance's record is 32 bytes larger; a faded
  instance stays in the ray acceleration structures, so a hardware query
  that meets it is asked again past it, as past a blended mesh of a mixed
  model; an edit on an instance drawn with a displacing shader that reads
  no time re-arms antialiasing across the view (M-9).
  Rationale: one owner of an instance's values, read where each material
  value is read, so no path can see the instance without its override.
- **D-110** Decision, 2026-12-05 (#960): occluded diffuse indirect light
  takes GTAO's multi-bounce, and ambient occlusion's accumulated visibility
  is kept once. Diffuse light that occlusion hides was weighted by the
  visibility alone, as between black surfaces, so the creases of bright
  surfaces were darker and greyer than Filament ef1a133
  (`surface_light_indirect.fs:811`, `multiBounceAO(diffuseAO,
  pixel.diffuseColor, Fd)`), Bevy 9d12036 (`deferred_lighting.wesl`,
  `ssao_multibounce` on the base colour) draw them; only specular occlusion
  took the fit. `occlusion_diffuse` (`shading/occlusion.wgsl`) now gives what a
  visibility lets through of diffuse light: Jimenez et al.'s cubic fit
  (2016, section 5) on the surface's diffuse colour, never above 1, for the
  ambient light, a material's occlusion and the baked diffuse light alike.
  Half-visible, an albedo of 0.05 keeps 0.500 of its light, 0.5 keeps 0.681
  and 0.95 keeps 0.876.
  SGL3D's own, in two places. Completion occludes the camera's opaque
  surfaces from a G-buffer with no albedo and no spare channel, so lit
  colour's alpha, which held the multiple scattering's share alone, holds
  with it one albedo in 118 steps, as a half float's bits (0x0400 to
  0x7bff: positive, finite and normal, which no backend rounds): the
  diffuse colour's mean weighted by the ambient diffuse light's luminance
  in each channel. The fit is linear in the albedo, so that mean keeps the
  occluded light's luminance exactly where the fit is not clamped; the
  bounce's tint, which the engines' per-channel fit gives, is lost there
  and kept wherever the pass itself occludes (other views, baked light).
  And where a pass reads screen-space indirect light's kept result the
  diffuse light takes the visibility alone and no albedo is recorded: that
  light is the same near-field bounce, measured (D-103), and both would
  count it twice. The frame that turns it on has no kept result and still
  takes the fit.
  The accumulation (D-106) kept its visibility in the RGBA32Uint history
  and again, quantised to 8 bits, in the R32Uint target the frame read.
  Each half of the history is now three targets, R32Float visibility,
  R32Float depth and RGBA16Float for the count and the chart's three
  statistics, the same 16 bytes a pixel and the same numbers; the frame
  reads the visibility of the half it wrote (`AmbientVisibility`), and the
  copy is gone: the stage's own targets take 40 bytes a pixel where they
  took 44 (8.3 MB less at 1920×1080, 33 MB at 3840×2160). A tap the depth
  test rejects now loads 4 bytes where it loaded 16. Cost on an Apple M5 at
  1920×1080, the temporal pass alone over noise, 300 frames by whole-run
  wall time, interleaved twice: 0.96 ms a frame before and 0.82 after.
  Rejected: albedo in a G-buffer target of its own (an eighth colour
  attachment is the fused pass's last, and a ninth is past WebGPU's limit);
  a per-channel albedo in lit colour's alpha (15 usable bits, less the
  share's 8); occluding in the forward pass (it runs before ambient
  occlusion, and a depth prepass costs more than it saves, #393); the
  multi-bounce beside screen-space indirect light, scaled by one less its
  coverage (the coverage weights the indirect light that light stands in
  for; no kept value says how much of a receiver's bounce it found); a
  half-float history depth or the #960 audit's RG16Float pair (a half
  float steps by a tenth of the 1% depth test's threshold where #960 keeps
  the depth whole, and RG16Float is no core WebGPU storage format); 8-bit
  chart statistics (an exponential mean stalls
  below half a step); one history depth for both halves (a frame the game
  does not finish would overwrite the depth its last finished frame kept,
  AO-10); shared-memory tiling of the 3×3 denoise (unmeasured, and
  upstream does not tile it).
  Accepted limits: in completion a strongly coloured surface's occluded
  light keeps its luminance and not the bounce's tint; the albedo's 118
  steps move the light kept by at most 0.2% of the unoccluded light; a
  frame's occlusion and the last frame's indirect light are estimates of
  one bounce from different frames.
  Rationale: the engines' occlusion of diffuse light, with the bounce
  counted once.
- **D-111** Decision, 2026-12-05 (#992): `ColliderSet` walks the cells
  along a motion and offers each collider once without a list; `World`
  stays a world that offers everything a region or a sweep meets, in any
  order (physics.md 10).
  The walk. A moving query through a set took `World`'s default, the box
  enclosing the start and the end, so a ray on a diagonal was offered
  everything in a square or a cube of cells, or, past as many cells as
  colliders, every collider was tested against it. The set now cuts the
  motion into the steps `CellWorld` cuts it into (one formula, shared) and
  asks the cells each step's box meets. Each step's box is grown by `8ε` of
  the sweep's largest coordinate, as a query pads its own region: a step's
  end rounds by up to `2.5ε` of it, and can land across a cell's corner
  from where the motion is, leaving out a cell the motion cuts. A collider
  in several cells was collected, sorted and deduplicated, a heap
  allocation a query; it is now offered from one cell only, the lowest
  along every axis that it shares with the cells asked, and, since a
  step's cells never lie behind those of the step before, not at all when
  it met the step before. `set_position` compares the cells a collider
  will meet with those it meets and rewrites its buckets only when they
  differ.
  Cells or a scan. A set asked its cells while they numbered no more than
  its colliders. Asking a cell costs 6 ns empty and about 20 ns with
  colliders to offer; a scanned collider costs 0.6 to 1 ns (one comparison
  of two cell ranges), so a query now asks its cells only while they
  number at most an eighth of the colliders (`CELL_COST`). Results never
  depend on the choice.
  Measured on an Apple M5, release, the best of five passes over 2000
  seeded queries, sets of boxes scattered through 200 x 20 x 200 units in
  2-unit cells, before to after. A ray up to 170 units long: 0.83 to
  0.25 us among 200 colliders, 9.4 to 1.8 among 2000, 74 to 3.6 among
  20 000 (offered 489 colliders a ray, then 29). A box cast as long: 0.84
  to 0.27, 9.9 to 3.3, 95 to 8.0 us. A cast of 0.2 units and one of 5:
  unchanged within noise (75 and 206 ns among 2000). A region 6 units
  across among 200 colliders: 1.1 to 0.13 us. A diagonal ray across a 64 x
  64 lattice: 72 to 5.6 us. `set_position` within a collider's cells: 250
  to 20 ns; across them, unchanged. Every result bit-equal, and the frozen
  fixtures of `tests/sgl-physics/tests/parity.rs` stand.
  Not taken: a ray that tells the world the nearest hit so far, so a
  `TriangleSet` could walk the nearer child first and skip what lies
  behind the hit (#992). On a terrain of 524 288 one-metre triangles, rays
  of 100 to 600 m skimming it or looking down at it were offered 5 to 63
  triangles each, of the 4096 a query may be offered, and took 1.3 to 14
  us; none was unanswered. The same rays in eight pieces, nearest first,
  which a game can already do, took 1.3 to 3 us. So it would save about
  10 us on the longest rays, and for that `World`, which games implement,
  would change for every world; whether a query is `Unanswered` would
  come to depend on where its first hit lies and on the shape of a tree,
  where it depends on the geometry alone; and each query's rule (the
  mover's skin, the kernel's slop, the rounding allowances) would need a
  bound proved never to cut off a contact that wins or ties, on which
  bit-equal answers through every world rest.
  Rationale: a broadphase narrows candidates and never decides a result,
  so it is free to do less work wherever the answer is the same; a
  contract every world shares changes only for a need a game has.
- **D-112** Decision, 2026-12-05 (#978): depth of field takes a circle of
  confusion under one scene pixel of radius as in focus, as Filament's
  `MAX_IN_FOCUS_COC` is (ef1a133 `filament/src/materials/dof/dofUtils.fs`),
  where Wicked Engine's port drew that line at a half-size pixel, twice the
  radius, and blended below it.
  Wicked (4323a33) exits a tile early where its neighbourhood blurs by
  under a half-size pixel: the prepass copies one scene pixel of each four,
  the gather stores that copy with a foreground coverage of 1, and the
  composite takes each pixel to the half-size image by its own circle of
  confusion from 0, or by the neighbourhood's largest where the pixel lies
  a metre behind the neighbourhood's nearest depth, times that coverage.
  Three things followed. A pixel on the plane of focus, behind a part
  blurring by 0.9, took 0.9 of the copy. A plane blurring by 0.95 showed
  95% of the copy, which keeps one pixel in four, and a plane blurring by
  1.05, whose tiles gather, the average: a step between tiles either side
  of the threshold. And the median and the composite's filter carried the
  coverage of 1 into the last column of the gathering tile beside an
  early-exit one, where the neighbourhood's circle of confusion is large,
  so that column was the half-size image.
  Now a tile whose neighbourhood blurs by under one scene pixel exits
  early with a coverage of 0; the postfilter copies it, as Filament's
  median skips its trivial tiles; the composite leaves it the frame's own,
  as Filament's `dofCombine` does; and elsewhere a pixel's own circle of
  confusion enters the composite through Filament's `cocToAlpha`, none
  under one scene pixel and all of the half-size image from two. The reach
  of a blurred foreground over what lies behind it stays Wicked's. A tile
  between the two thresholds, which Wicked copied, now filters and
  averages as any other.
  Before and after, on fixtures of one-pixel squares
  (`src/stages/depth_of_field/tests.rs`): in-focus pixels beside a part
  blurring by 0.9 changed in every column, and in none; the last column of
  a gathering tile beside an early-exit one changed, and does not; a plane
  blurring by 0.325 to 0.975 had a mean of 0.34 down to 0.01 where the
  frame's is 0.5, and holds 0.5 within the prefilter's 1/18; and the step
  from 0.975 to 1.025 was 0.44 of the range, where no step of 0.05 now
  moves a pixel by 0.2.
  Cost on an Apple M5 at 1920x1080, the stage alone over fixture frames,
  300 frames by whole-run wall time, five rounds, the builds alternated: a
  frame all in focus, or blurring by 0.3 throughout, 0.31 ms before and
  0.20 after (0.30 without the postfilter's copy); a third blurring by 8
  and the rest in focus, 0.61 and 0.52; a frame blurring by 0.75
  throughout, every tile between the thresholds, 0.31 and 0.58, the cost
  of filtering what was copied.
  Accepted: a blur under one scene pixel of radius is not shown, and one
  between one and two is weaker than Wicked's blend from 0, as in
  Filament; Wicked's prefilter still gives its centre tap, one scene pixel,
  1/9 of the weight.
  Rejected: a coverage of 0 alone, which leaves the copy shown and the
  step; fading the composite to the frame under a half-size pixel while
  keeping Wicked's threshold, which hides blur up to two scene pixels of
  radius; Filament's clamp of the circle of confusion itself to 0 under
  the threshold, which the tile rule and `cocToAlpha` already make
  invisible. Not taken: merging the two tile passes' reductions, which
  already read each depth once.
  Rationale: what is in focus should be the frame's own pixels, one rule
  should say where focus ends for the tiles and the composite alike, and
  Filament's is that rule in an engine SGL3D already follows.
- **D-113** Decision, 2026-12-05 (#977): bloom's first downsample divides
  its Karis average by the weights it applied, and weighs light as the
  frame's exposure shows it.
  Bevy 9d12036's first downsample (`bloom.wesl`, after LearnOpenGL's
  "Physically Based Bloom") scales each of the 13-tap filter's five blocks
  by its share of the filter, multiplies it by 1 / (1 + luma / 4) of that
  scaled block, and sums them. Karis's average divides by the summed
  weights ("Tone mapping", Graphic Rants, 2013), and without the division
  each block passes under 4, so mip 0 held under 20 whatever the frame: a frame of level 10 everywhere left 6.03,
  one of 100 left 15.83 and one of 10000 left 19.95, and the composite
  darkened such a frame by the bloom's share of the loss. Bevy's luminance
  at that revision is linear, as SGL3D's is, so the port lost what Bevy
  loses.
  The first downsample now weighs each block's mean by Karis's own weight,
  1 / (1 + luma) of the mean in exposed light, and divides the blocks, by
  those weights times the filter's 0.125 and 0.5, by the sum of both: the
  normalisation Filament ef1a133 gives its firefly weights
  (`bloomDownsample2x.mat`). A frame of one level keeps it at any level and
  exposure.
  Measured, the share of a feature's light that reaches mip 0, against the
  filter without weights, computed in f64 from the filter's definition over
  four sub-pixel phases, before and after. From a 1080-row scene, a lone
  texel of level 20, 100 and 1000: 0.74, 0.40 and 0.10 before, 0.49, 0.23
  and 0.10 after; a line one texel wide: 0.63, 0.31 and 0.07 before, 0.53,
  0.38 and 0.31 after; a 16 by 16 block: 0.49, 0.19 and 0.03 before, 0.90,
  0.87 and 0.86 after. From 2160 rows, the lone texel: 0.91, 0.68 and 0.19
  before, 0.34, 0.12 and 0.02 after; the block: 0.50, 0.19 and 0.03 before,
  0.94, 0.93 and 0.92 after. A firefly is held at least as far as it was,
  thin emitters of ordinary level keep about what they kept, and an
  emitter many texels across keeps most of its light where it kept a
  fraction.
  The weights and the floor take the frame's exposure multiplier, the 1×1
  texture FSR and the tone map read, where they took `exp2(Exposure::stops)`
  from a uniform: under automatic exposure the two differ by the adapted
  correction, up to 8 stops either way. Wicked 4323a33c multiplies its
  bloom's input by the adapted exposure before its clamp at 10
  (`bloomseparateCS.hlsl`), and Godot b130438 divides its glow by the auto
  exposure before its luminance cap (`copy.glsl`, `GLOW_USE_AUTO_EXPOSURE`);
  Bevy's bloom sees its camera's exposure and not its auto exposure's.
  Before, in a frame lifted 7 stops, the floor of 0.0001 in scene light
  showed as 0.0128, six 8-bit codes of black lift at the default intensity,
  and a texel 128 times over white weighed as an ordinary one (the pixel
  under a lone texel of 1 held 0.124 where it now holds 0.0074). The
  exposure is taken within 0.0001 / 64512 and its reciprocal, 29 stops
  either side of 1, outside which a frame shows only black or white, so an
  exposure of 0 or infinity leaves the chain finite; and the first
  downsample writes at most 64512, Rg11b10Ufloat's largest finite blue,
  since mip 0 is no longer held under 20 and a write past a format's range
  is infinity on some backends (#464).
  Every pass of the chain is in the `bloom` timing group (2n passes over n
  levels, 16), where only the first downsample and the composite were:
  the architecture's timing contract. An empty High-preset frame times 27
  passes of the 128 a frame may.
  Cost on an Apple M5 at 3840×2160, eight blooms a submission by whole-run
  wall time, medians of 60: 2.14 ms a bloom before; 2.12 and 2.15 after in
  the two quiet runs of five (2.7 to 3.5 in the three that shared the
  machine). The pass takes five weights and one division where it took
  five weights, and one texel load.
  Rejected: #977's formula as written, Bevy's weights over their sum. Those
  weights are of blocks already scaled by their share of the filter, so
  they begin to fall at a block mean of 32 (outer) and 8 (inner), and
  normalised they pass more of a firefly than Bevy's sum did: 0.86, 0.58
  and 0.22 of the 1080-row lone texel. Its floor of 1e-6 under the sum:
  under Karis's weight a bright frame's weights fall below it (a frame of
  20000 exposed by 256 would leave 3906); the weights are positive within
  the exposure's bounds, and a block of infinity gives NaN, which the
  bounded second read already handles. Jimenez's own form, the weighted
  average of the four samples within each block (as he describes it in the
  comments under the talk's page): it holds
  a firefly hardest (0.004 of the lone texel of 1000) and passes 0.15 of a
  one-texel line of level 20, where Bevy's passed 0.63, so signs, lamps and
  track lights a few pixels wide would lose most of their halo.
  Not taken: Filament's rule of no firefly weights under TAA
  (`PostProcessManager.cpp` 2321), left as Bevy's, always on; and #977's
  mip 0 scaled with the resolution, which changes the halo's reach and the
  chain's memory at every size and is not measured here.
  Rationale: the fix is the average's own definition, and the weight and
  the exposure are the ones the references use, chosen by what each form
  passes of a firefly, a thin emitter and a wide one.

- **D-114** Decision, 2026-12-05 (#951): a ray-traced shadow ray toward a
  point or spot light with a size ends on the disc of the light's radius
  through its centre that faces the receiver, where Wicked Engine's ends on
  the half of the light's sphere facing away from the receiver (4323a33c
  `screenspaceshadowCS.hlsl` 126 and 187: `hemispherepoint_cos` about the
  direction from the surface to the light), a departure from the port
  under RD-2. The dynamic GI visibility ray, which draws its end the same
  way (S3D-5), follows.
  Wicked's ray runs up to the radius beyond the centre, so whatever stands
  in that half of the sphere, a bracket, a ceiling panel or the lamp's own
  housing, is met from in front of the light: a closed box is left by a
  back face, which the shadow side policy stops at, and a double-sided
  surface stops the ray on either side. The light's own maps, projected
  from its centre, never show such a caster. A game sets the radius for
  softness and `FrameInput::shadow_softness` scales it, so the sphere is
  often larger than the fixture it sits in.
  Measured on the fixture of `a_box_behind_a_sized_light_does_not_shadow_it`
  (a closed box 0.5 m square whose underside is 0.1 m above the centre of a
  light of radius 0.3 m; Metal's candidate form): 465 of the 588 floor
  texels under the light held it shadowed in one frame before, none in
  three frames after. The rays are as many as before and none is longer.
  The disc is the cosine-weighted hemisphere's own projection, so the
  directions are Wicked's to within the depth its hemisphere adds, and the
  penumbra oracles hold with the disc's points; a ray ends at the centre's
  distance, as the maps' projection does.
  Rejected: the half of the sphere that faces the receiver, the emitter's
  visible side, since from a receiver within the radius of the centre,
  which a scaled radius reaches, its points lie behind the receiver and
  the ray turns away from the light.
  Not taken from the same audit: Wicked's early-out where the drawn
  direction falls below the surface (109–112, 141–144 and 200–203: the
  surface's `NdotL` of the perturbed `L`). SGL3D decides a light's reach
  from its centre with its size as the margin (`light_faces`), never
  narrower than the lighting's, whose sized lights take a representative
  point; counting those rays as shadowed would darken, on every surface,
  the band near the terminator that the lighting still lights, a change of
  look that is the owner's to judge (RD-5). Today they differ from Wicked
  only on open geometry: a closed receiver's own back faces stop them.
  Accepted limits: what stands in the half of the sphere nearer the
  receiver still occludes where the side policy takes it; the directional
  light's draw keeps Wicked's hemisphere, which only narrows its disc, by
  under half a percent at the sun's size.
- **D-115** Decision, 2026-12-05 (#961): Velvet's and world-space rays'
  shared temporal reprojection takes a reflection's hit from this frame's
  camera to the previous frame's without either frame's jitter, where it
  went through both as they rasterized; its bilinear fallback keeps
  Wicked's averaged depth.
  The pass (`stages/reflections/temporal_reprojection.wgsl`, Wicked
  Engine's `ssr_temporalCS`, R-20) reads history at the better of two
  positions: the pixel moved by its motion vector, and the reflection's
  virtual point as the previous camera saw it. SGL3D's motion is unjittered
  (M-20), and so is Wicked's own velocity (4323a33,
  `visibility_velocityCS.hlsl` takes `temporalaa_jitter` and
  `temporalaa_jitter_prev` out of it), but Wicked's
  `CalculateReprojectionBuffer` goes through
  `GetCamera().inverse_view_projection` and `previous_view_projection`,
  which carry each frame's jitter (`wiScene_Components.cpp`,
  `CameraComponent::UpdateCamera`), and the port did the same. For a camera
  at rest the virtual point then lay the change of jitter from its own
  pixel, up to a pixel, where the motion said nothing had moved; the hit's
  candidate wins every tie, so the history was read between pixels each
  frame, and a reflection bled into its neighbours and moved with the
  jitter sequence.
  Now `reflection_camera::Camera::reprojection` composes one matrix from
  this frame's clip position to the previous frame's: this frame's raster
  projection less its jitter, whose z row is the depth buffer's (so a view
  clipped at a planar reflector's plane unprojects the depth it wrote), and
  the previous camera's unjittered view-projection, in double precision,
  rounded once. A stage's history is then one pixel grid for both
  candidates, as Crystal's temporal pass (R-8), TAA and FSR hold theirs,
  and the pass takes that matrix where each stage gave it two.
  Measured on an Apple M5. In each stage's own temporal pass, with the
  stage's own parameters for a camera at rest over nine frames of an
  eight-point Halton jitter and the same rays every frame, texels ended up
  to 0.54 from their own value before (of the 0.75 between Velvet's hit and
  miss, and of world rays' range of 1) and at it after. In the renderer at
  480×320 under TAA, a camera at rest over a smooth metal floor that
  reflects an unlit panel of radiance 4, 16 frames after 40, the HDR
  composite within 8 pixels of the reflected panel's side edges: the mean
  change of luminance from frame to frame, as a share of the reflection's,
  fell from 3.08% to 0.82% for Velvet at full resolution (roughness 0.05),
  from 2.60% to 0.55% at roughness 0.3, from 1.17% to 1.01% at half
  resolution, and from 2.56% to 0.30% for world rays that alone see the
  panel (off screen, reach `All`); the edges' 10 to 90% width went from 7.9
  to 7.4, 14.2 to 13.9, 9.0 to 7.1 and 6.3 to 4.0 pixels. World rays at
  roughness 0.3 stayed at 11.2%, their own rays' noise.
  The #961 audit also proposed weighting the bilinear fallback's four taps
  each by its own depth, as AMD's `FFX_DNSR_Reflections_PickReprojection`
  does (FidelityFX Denoiser d7dfecb and SDK c6efa6b,
  `ffx_denoiser_reflections_reproject.h`: a tap whose own disocclusion
  factor is at most half the threshold, its depth more than 79.9% away,
  takes no part), where Wicked's averages all four (R-21). Declined on a
  brute-force model of the search and both fallbacks over 20,000 random
  straight edges a row, between a receiver plane and another surface. With
  the receiver's depth changing by up to 6% a traced texel the fallback is
  never reached. It is reached in 0.1% of placements within two texels of
  the edge at 12% a texel and in 2% at 25%, a floor's last rows under the
  horizon, and at 25% AMD's weights keep history in 36 to 38% of those
  placements where Wicked's keeps it in 30 to 37%, with at most 1% less of
  the other surface in it. Where the receiver was uncovered between a
  surface nearer by some factor and one farther by the same, the averaged
  depth passes falsely in 16% of placements at a factor of 1.15, 4% at 1.3,
  0.3% at 1.6 and 0.04% at 2, and AMD's weights remove the last of these
  alone. No frame would show that difference, and it would give the pass a
  second upstream.
  Rejected: keeping both jitters and adding their change to the motion's
  candidate, Wicked's convention made whole (the history would then be
  resampled between pixels on every frame of a view at rest); unprojecting
  through the jittered camera and adding this frame's jitter to the result
  (the same to first order, with a second input to the pass); two
  unjittered matrices multiplied in the shader in single precision.
  Accepted limits: the virtual point is unprojected at its pixel's centre
  as the unjittered camera would see it, up to half a pixel beside the
  surface the jittered sample met, so under camera motion it differs from
  that surface's reprojection by the parallax across half a pixel, as
  Crystal's does; the depth history is each frame's jittered raster depth,
  within R-21's 10.54%; a receiver uncovered between two surfaces within
  a factor of about 1.3 of its depth can still take their blended history
  through the fallback, as in Wicked's and AMD's, inside the colour box.
  Rationale: one history grid for both candidates, as the motion already
  addressed it.
- **D-116** Decision, 2026-12-05 (#970): light transmitted through a
  surface is read where it can have come from, its fog is the fog's colour,
  and the volume layers are cleared, culled and compared with a tolerance.
  Four defects and three costs of transmissive glass and water (D-41, the
  transmission copy), each where SGL3D followed three.js r185 or its own
  first form.
  *Foreground.* The copy holds the nearest opaque surface at every texel,
  those in front of the glass included, and three.js samples it where the
  refracted ray leaves the volume without a depth comparison
  (`getIBLVolumeRefraction`), so an opaque object in front of a pane
  showed inside the pane beside its own silhouette: with a pane of IOR 1.5
  and 6 m thick 1 m ahead in a 128-texel frame, over the 16 to 18 texels
  the ray bends by there. `transmission_coordinates` now reads the opaque depth
  at the exit point's texel and, where that surface is nearer than the
  fragment by more than a relative 1e-4 of its view depth
  (`TRANSMISSION_FOREGROUND`, clear of float rounding where the two
  coincide), reads the frame at the fragment's own pixel, as Godot b130438
  falls back to its screen UV where the depth at its refraction offset is
  not behind the fragment (`scene/resources/material.cpp` 1805–1812).
  Godot fades between the two over the first metre behind the fragment;
  that is not taken, since it would unbend whatever lies just behind a
  pane. Each dispersed channel tests
  its own exit.
  *Behind the eye.* An exit point whose clip w is not above 0 (a shading
  normal that faces away from the view, or a thickness beyond the
  surface's distance) mirrored the frame through its centre, or divided by
  0. It reads the fragment's own pixel too, and the exit UV is bounded to
  one frame past each edge, beyond which the clamped sampler returns the
  same texels, so no infinity reaches the filter's weights.
  *Fog.* Where the copy holds the frame, its light already carries the fog
  in front of the surface, by each channel's share of what the surface
  passes, while the surface's own fog was scattered over one share for
  every channel, its coverage less the mean passed. In front of a red
  glass that counted the fog 1 2/3 times in red and 2/3 of once in green
  and blue: a white fog of 0.167 in front of it showed 0.522 in red where
  the frame without the glass holds 0.410.
  `frame_fog_premultiplied` takes the covered share by channel, and a
  transmissive surface gives its coverage less what it passes of each
  (`TransmittedLight.passed`), so the fog in front of it is the fog's:
  0.410 in red and 0.167 in green and blue, to 1%. Where no copy holds the frame the blend passes one
  share of every channel and the fog keeps that one share.
  *Faces at a fragment's depth.* `scene_volume_path` compared a front
  fragment's exit and a back fragment's entry with the fragment's depth
  exactly. Where a volume's two sides meet (a wedge's edge at its
  silhouette, a sheet) the two are equal but for rounding, which fell
  either way by the pose, and the path ran to the opaque surface or from
  the eye. A face within `SCENE_VOLUME_SAME_FACE` (a relative 1e-4, which
  already told a back fragment's own face from another exit) of the
  fragment's depth now lies at the fragment, and the path has no length.
  Two volumes whose faces lie nearer each other than that are not told
  apart there, where before rounding decided it pixel by pixel.
  *Cost.* The three volume layers were each a copy of the opaque depth,
  drawn over with the depth test: at 1920×1080 three copies of 8.3 MB
  read and written a frame. They are cleared to the far value instead and
  hold the nearest face whatever opaque surface lies in front; every
  comparison `scene_volume_path` makes was already against the opaque
  texel, so a face behind an opaque surface counts as the copied depth
  did. The entry and exit passes cull the side they do not keep of a
  single-sided material before raster (`PipelineKey::cull`), where every
  face was rasterised and half discarded; a double-sided material's
  batches hold poses of either winding and keep the discard. And a level
  of detail that is one level of the copy (an IOR of 1, or full
  roughness) is filtered once, four taps, where three.js filters it twice
  and mixes two equal results. No frame time was measured: the layers'
  copies were outside any timed pass, and each saving is below what the
  pass timers resolve on the owner's Mac.
  Kept as three.js has it: a metallic transmissive surface's F0
  (`specularColorBlended`), which passes less than
  `KHR_materials_transmission`'s layering at partial metalness and is
  consistent with the rest of the port; the copy's eleven passes at
  1920×1080; and the copy's filter, whose footprint still mixes a
  foreground object's texels into a sample beside it within about six
  texels at an IOR of 1.5.
  Rationale: what a pane shows is what lies behind it.
- **D-117** Decision, 2026-12-05 (#982): an AgX look saturates about the
  luminance of its slope and power's result, and the dither for an output
  whose attachment encodes sRGB itself is taken through the sRGB transfer.
  Filament ef1a133's `agxLook` (`filament/src/ToneMapper.cpp`) takes the
  luminance it saturates about from its input, before the look's slope and
  power. ASC CDL 1.2 saturates the slope, offset and power's output about
  that output's own Rec. 709 luminance, so a neutral grey stays neutral and
  only the power acts on it; Filament's order pulls a grey toward its value
  before the power. Filament's own C++, evaluated before and after the one
  change: scene grey 1 under `Punchy` gave 0.445 and now gives 0.483, the
  no-look 0.583 to the power 1.35; grey 0.1875 gave 0.102 and now 0.131;
  `Golden` shifts by up to 0.05. The reference table
  (`tone_map/tests.rs`, `FILAMENT_AGX`) is that changed C++'s output.
  Bevy 9d12036 dithers an output whose attachment encodes sRGB in a 2.2
  power (`tonemapping_frag.wesl`). Where the sRGB transfer is linear, below
  linear 0.0031308, the power's half code either way is a fifth (at linear
  0.0001) to two thirds (at 0.001) of half an sRGB code: at 0.0001, a third of a
  code, the dither spanned 0.18 of a code where it now spans 0.82, all of
  its reach above black, and above a code it spans 0.98. It is now encoded,
  offset and decoded through `shading::srgb`, as the path for an output
  that stores what is written already was. Kept: Bevy's uniform dither of
  half a code either way, which the triangular one, a code either way,
  would double in amplitude; and dithering float outputs, whose compositor
  quantises for the display at a depth SGL3D does not see. Apple M-series
  sRGB attachments (measured on an M5) quantise the toe to steps of about
  0.8 of a code before rounding, so there the deepest shadows keep
  hardware banding the dither cannot remove; D-143 presents through a
  non-sRGB format instead.
  Rationale: each is the standard's own definition, one statement each,
  at no cost.

- **D-118** Decision, 2026-12-05 (#952): the ray-traced shadow denoiser's
  disocclusion test holds its depth tolerance at 10% of the depth, and its
  passes read each of a pixel's textures once. Both depart from AMD's
  FidelityFX shadow denoiser (d7dfecb), whose lines Wicked Engine's copy
  (2ff1d9e) keeps as AMD wrote them.
  The tolerance: upstream widens it from 1% to 10% by the eighth power of
  `1 − dot(view, N)` and leaves that term unbounded
  (`ffx_denoiser_shadows_tileclassification.h` 116–117). SGL3D's N is the
  shading normal, as Wicked's, which a normal map tilts away from the view
  on a surface seen at a grazing angle; the term then passes 1, to 2 at
  most, and the tolerance reaches 231% of the depth at a dot of −0.5 and
  23 times the depth at −1, so a surface revealed behind another there
  kept that surface's moments and showed its shadow until the blend wore
  it off. The term is now kept within [0, 1], which is upstream's own
  range wherever the normal faces the view: 10% is its tolerance edge on,
  and nothing about a normal facing further away makes a depth error
  larger. Measured in
  `a_normal_facing_away_from_the_view_widens_the_depth_tolerance_to_a_tenth_and_no_further`
  (a floor whose map tilts its normal 53° away from a camera 53° off it,
  2084 floor texels revealed behind a lid): revealed 12% of its depth
  behind, 1175 texels took the lid's moments before and none after; 50%
  behind, 510 before and none after; 8% behind, within the bound, 1315 of
  the 1316 facing away took them before and after. A sequence of surfaces
  that face the camera is bit for bit as before.
  The loads: upstream hands each callback the pixel, and the callbacks
  SGL3D supplies each read what they need, so the tile classification
  loaded the trace's normals four times a pixel (once for the normal,
  three times for the full-resolution pixel they record), its linear depth
  three times and the G-buffer's motion twice, and a filter thread loaded
  its centre's depth twice more after the group's memory held it
  (`ffx_denoiser_shadows_filter.h` 225 and 229). The classification now
  reads a pixel's surface once (`FFX_DNSR_Shadows_Surface`), ten loads
  become four, the filter takes its centre's depth from the group's
  memory, fourteen become twelve, and one thread of a group reads the
  tile's metadata where all sixty-four did. The denoiser's outputs (the
  mask, the hits and every slot's moments) are bit for bit the same over
  sixteen frames of a moving camera at both qualities, four lanes and
  one. Cost, natively on Metal on an Apple M5 at 1920×1080, over a grate
  that leaves every tile classified, two words' chains at High, medians of
  119 frames in two alternated runs that agree within 0.002 ms: the tile
  classification 2.094 ms before and 2.056 ms after, the filters 2.634 ms
  and 2.611 ms. The gain is small, and the loads are the same work done
  once; not timed on the Bistro, where the difference is below what a run
  resolves.
  With them, the group's shared flags follow WGSL's rules for workgroup
  memory: the all-true vote is an atomic set by `atomicOr`, where every
  thread voting false stored to one plain integer, the metadata has its
  one writer, and no barrier stands before a `workgroupUniformLoad`, which
  synchronises the group itself. None changes the image.
  Rejected: the absolute value of the dot, which gives a normal facing
  away the tolerance of one facing the view as much, near 1% on a grazing
  surface whose map turns its normals away, where the nearest tracing
  texel's depth differs by more and the surface would lose its own
  history.
  Accepted limits: the tolerance follows the shading normal, as upstream's,
  not the geometry's slope that makes the depth error, so a map that tilts
  a grazing surface's normal toward the view keeps it nearer 1%; and both
  passes know a receiver by the linear depth they have read, 0 for none,
  so a receiver exactly on an orthographic camera's own plane reads as
  none, which the filter already gave no weight from the pixels about it.
- **D-119** Decision, 2026-12-05 (#962): world-space rays' resolve departs
  from Wicked Engine's in three places: a ray is stored with the density of
  its reflected direction, where Wicked stores its half vector's; the
  resolve's tone map weighs a ray's coverage with its radiance; and a
  texel's first tap is its own ray, the others scattered about its centre
  over a footprint that starts at nothing.
  The stage is Wicked's RT reflections (2ff1d9e, unchanged in these lines
  at 4323a33): one GGX-sampled ray a tracing pixel, then `ssr_resolveCS`,
  which gives each texel four neighbouring rays weighed by the texel's
  BRDF for the ray over the density the ray was drawn with.
  The density. `ImportanceSampleVisibleGGX` (`stochasticSSRHF.hlsli`
  115-116) returns the visible normals' density of the half vector,
  D_v(h) = G1(v) (v.h) D(h) / n.v, and the resolve divides a ray's BRDF by
  it. The ray is the reflection about h, whose density over directions is
  D_v(h) / (4 v.h) (Heitz 2018, "Sampling the GGX Distribution of Visible
  Normals"; the Jacobian is Walter et al. 2007's), so Wicked's weights are
  out by 4 v.h, each ray by its own: a quarter of the weight at normal
  incidence, 12 times it at a view cosine of 0.02, and since a texel's
  weights are normalised, its rays count against each other by the ratio
  of their v.h, which is far from 1 on a rough receiver seen at a grazing
  angle. DiligentFX's SSR, the same resolve, stores the direction's density
  (`SSR_ComputeIntersection.fx` 269-276 at f26cfe5, Apache-2.0: `G1 * D /
  (4.0 * NdotV + FLT_EPS)`), as Crystal does. SGL3D now stores
  G1(v) D(h) / (4 n.v) in the form Wicked's G1 reduces it to,
  D(h) / (2 (n.v + sqrt(n.v^2 (1 - alpha^2) + alpha^2))), which divides by
  neither cosine: finite at the horizon, where a view under it is read, and
  with D's denominator taken from the half vector's tangent components,
  since 1 - n.h^2 loses its digits beside the normal of a narrow lobe. The
  direction's density passes binary16 where the half vector's did not (its
  peak under 51 000 at the mirror threshold): to 1 / (2 pi roughness^6)
  at the horizon, 9.0 million at roughness 0.051, so below roughness 0.116
  the stored value is capped at 65 504, which a store would otherwise turn
  into +infinity and a weight of 0 where the device rounds to nearest. At
  normal incidence nothing is capped (12 732 at most). A reused ray straight
  back along the receiver's view, which has no half vector, weighs nothing.
  The tone map. The resolve divides each ray's colour by 1 + luminance
  before the weighted mean and multiplies the mean back (`ssr_resolveCS.hlsl`
  136 and 152), which is the mean with each ray's weight divided by
  1 + its luminance: a firefly counts for little. Wicked applies it to
  colour alone, so coverage (the share of rays that hit, by which SGL3D's
  radiance is premultiplied and which leaves the rest to probes and sky)
  kept the plain weights: a texel that read one hit of luminance 143 and
  three misses resolved a coverage of 0.25 around radiance worth 0.0023 of
  its rays, taking a quarter of the fallback off the composite for next to
  nothing. All four channels now take the weight, as Crystal's resolve does
  (DFX-16, DFX-17 in `sgl-post-fx/PROVENANCE.md`).
  The taps. Wicked scatters four Hammersley taps over a square of 2 texels
  at roughness 0 to 8 at 0.2 (`resolveSpatialSizeMinMax`), placed from the
  texel's corner (`int2 neighborCoord = DTid.xy + offset`, 126-128), so the
  square lies half a texel up and left of the texel, a mirror reads the
  texels above and left of it, and at 8 texels the texel's own ray, the one
  drawn for this receiver's view and normal, is seldom among the four.
  SGL3D's first tap is the texel's own ray; the other three are scattered
  about the texel's centre; and the square starts at 0, as DiligentFX's
  radius does (`lerp(0.0, SpatialReconstructionRadius, saturate(5 *
  Roughness))`, `SSR_ComputeSpatialReconstruction.fx` 137-138, with the
  pixel's centre as the origin) and Crystal's with it. A footprint under
  one texel, roughness under 0.025, holds the texel's own ray alone.
  Measured on an Apple M5 in the stage's own passes
  (`stages/reflections/world/tests/resolve.rs`). The density: over 2400
  samples of the lobe's function (roughness 0.051 to 0.7, views from the
  normal to under the horizon) it is the papers' D_v(h) / (4 v.h) to 7
  parts in 10 million, 138 of them capped, the largest of those 7.1
  million; in a frame through the renderer the densities stored for 1536
  rays of a roughness 0.3 floor are within 1.5% of it for the direction
  stored beside each, which binary16 keeps to 1%, and of 912 rays of a
  roughness 0.051 floor seen towards the horizon 123 sit at the cap, where
  Wicked's density reached none. The resolve, over a 32 by 32 tracing grid
  whose rays share one direction and density, so that taps weigh the same:
  a mirror's texel resolved another ray than its own at 1004 of 1024
  texels before (roughness 0) and at none after (0 and 0.02); at roughness
  0.2, of 136 texels that hit among misses, 70 resolved with no ray that
  hit before, their own included, and none after; and among dim hits,
  hits 400 times brighter and misses, coverage now stays within 0.0005 of
  the share of rays the radiance holds, where it was up to 0.73 from it.
  No pass gains a load, a tap or a loop, so the passes were not timed.
  Checked and left as Wicked's: the upsample's blur visits the centre
  pixel once in each of its two directions at weight 1
  (`ssr_upsampleCS.hlsl` 56-97), which is the mean of a horizontal and a
  vertical bilateral blur and no double count.
  Rejected: dividing Wicked's value by 4 max(v.h, 1e-5), the audit's form
  (the same density above 1e-5, 0 below it, where the ray would take the
  resolve's largest weight); storing the density scaled down so that
  nothing is capped (a second meaning for the channel, and a wide lobe's
  smallest densities would fall into binary16's subnormals); a footprint
  held at 0 up to the mirror threshold and raised from there (no engine
  does, and it narrows the footprint between roughness 0.05 and 0.2); keeping
  Wicked's four scattered taps and adding the own ray as a fifth (a
  fifth load a texel for what the first tap gives).
  Accepted limits: where the density is capped (roughness under 0.116,
  towards the horizon, near the lobe's peak) a ray weighs more than its
  BRDF over its density by the ratio of the two, up to 138 at the horizon
  at roughness 0.051, so a near-mirror's resolve there leans to its
  sharpest rays; a mirror between roughness 0.025 and 0.05 still reuses
  rays up to a texel away, weighed by its BRDF; the three scattered taps
  can land on the texel itself, which then counts twice, as any tap could
  repeat before.
  Rationale: the resolve is a ratio estimator, right only when each ray is
  divided by the density it was drawn with and every channel of a sample
  takes the same weight; and the ray drawn for the receiver is the one
  sample that estimator has for it.
- **D-120** Decision, 2026-12-05 (#963): Velvet tone maps a hit's
  confidence with its radiance, a ray that keeps its screen position is a
  miss before the traversal, and the accumulated hits are the mip chain's
  first level.
  Three findings of the #963 audit of Velvet (Godot's screen-space
  reflections, 4.7.2-stable, with Wicked Engine's temporal pass).
  *Confidence.* Godot's trace divides a hit's premultiplied radiance by
  1 + its luminance, filters and samples the result linearly and divides
  by 1 less the result's luminance in the resolve. Since an encoded
  luminance is 1 - w for w = 1 / (1 + luminance), that is the average
  weighted by w (Karis, "Tone mapping", 2013), which holds a firefly to its
  weight. The confidence beside it (alpha) is not encoded, so it is averaged
  unweighted: wherever hits and misses are averaged (the roughness filter's
  mips, the chain's bilinear taps, SGL3D's temporal accumulation) the
  decoded radiance is the weighted sum over the weights of all the samples,
  a miss's being 1, and the confidence the plain share of hits. Hits of
  luminance L beside as many misses decode to a radiance of 2 L / (2 + L),
  and to L / (1 + L) as the misses' share grows: the edge of every blurred
  reflection is darker than the reflection, by more the brighter it is.
  Velvet now encodes the confidence with the radiance, in one module that
  owns the map, the weight a stored value carries and the inverse
  (`godot_reflections_tone_map.wgsl`), which the trace, the filter (whose
  tap weight takes the confidence the encoding holds, Godot's alpha) and
  the resolve share. Both decode by the same weights, so their ratio is a
  weighted mean of the hits' own radiance, and a reflection composed with a
  fallback of its own radiance keeps that radiance at any confidence.
  The weight is 1 less the stored luminance, which RGBA16F holds to one
  step below 1 (2^-11), the whole weight of a hit 2048 times white: Godot's
  inverse, dividing by that difference with a floor of one step (#322),
  resolved radiance above a few hundred in halves and thirds and none above
  2048. The encoded confidence is at most the weight, is stored to
  binary16's relative precision, and is the weight where every sample is a
  full hit, so the weight is taken as the least the stored luminance allows
  (one step under the difference) and no less than the confidence. That is
  exact for full hits however bright, biased by at most a step elsewhere
  (0.05% where the weight is 1, 0.1% where half the samples miss), and
  never gives a confidence above 1 or a radiance above the hits' own.
  Measured on an Apple M5 through the trace, the filter and both resolves
  (`hdr_tests.rs`: a tilted receiver that reflects a nearer wall, whose
  reflection ends in misses), as the resolved radiance over the confidence
  at every pixel whose confidence exceeds 0.1, for a uniform source. At
  roughness 0.5 and full resolution a source of 1 resolved 0.54 to 0.99, of
  4 0.90 to 3.93, of 32 1.12 to 31.3 (mean 17.5), and of 4096 1.16 to 3714
  (mean 1172); each now resolves its source to seven digits (to 0.03% at
  65504). A mirror's source of 4096 resolved 2049 to 4047 and of 65504 2049
  to 19601; each now its source. White with a texel of 65504 every 16 rows
  where the rays land resolved 0.57 to 30.9 times white; now 1.00 to 37.9,
  median 1.13, within the hits' own range, with the fireflies held as
  before. Half resolution is the same to within its bilateral taps.
  Rejected: dividing both by 1 less the stored luminance alone, as Godot
  divides the radiance (measured: a full hit of 4096 resolves at a
  confidence of 0.5 and of 65504 at 0.03, the same error moved into the
  confidence); encoding the share of misses instead, which keeps the
  confidence and leaves the radiance Godot's steps; rounding the weight to
  the confidence only within a step of it, a jump in confidence at the
  step.
  Accepted limits: a partial hit whose weight is under a step (brighter
  than about 2048 over its confidence) decodes towards a full hit of its
  radiance, where Godot's capped the radiance; at a blurred edge the
  confidence is lower than Godot's by what the darkening was, so the
  fallback, world-space rays included, fills more of it. World-space rays'
  own denoiser encodes radiance alone in the same way (#962).
  *A ray that keeps its screen position.* The traversal steps a ray by its
  device depth and divides by its travel across the screen to find the
  screen's edge and each cell's. Godot guards neither a ray along the depth
  planes (SGL3D already made it a miss) nor one that returns along its own
  view ray: a mirror square to an orthographic view at every pixel, and to
  a perspective view's optical axis where a pixel's centre lies on it (an
  odd render size without jitter). There the edge and the first step are
  x / 0, and the hit position, the ray length and the mip level 0 times
  infinity; whether a backend's `clamp` and `pow` absorb the NaN is not
  defined. The M5 absorbs it, and its division leaves the axis pixel a
  travel of rounding size, which the traversal survives, so no frame there
  showed it. A ray whose travel is under a millionth of the screen per unit
  of device depth (`SCREEN_TRAVEL_MIN`), which spans 1, stays in its
  receiver's pixel at any render size, where the depth buffer holds only
  the receiver: it is a miss before the traversal, with no blur and its
  receiver's reprojection depth, as the parallel ray is. Rejected:
  perturbing the direction, which invents a ray; giving the miss the mip
  level of the rays beside it, which Godot marches past the near plane to
  the screen's edge and measures by that length, so the one pixel takes
  mip 0 where its neighbours' misses take a blurred level, and shows none
  of the reflection they blur in.
  *Targets.* The temporal pass wrote its result twice, to `RB_SSR`'s first
  level for the filter and the resolve and to the history for the next
  frame, and at half resolution the inputs pass copied the surface depth
  into an R32F target for the downsample and the resolve. Each half of the
  history pair now holds the mip chain in the frame that writes it: the
  temporal pass writes its first level once, the filter the rest, the
  resolve reads all of them, and the next frame accumulates over the first
  level. The downsample and the half-resolution resolve read the surface
  depth itself, and the inputs pass at half resolution writes no depth
  (a second entry point). At 1920×1080 traced at full resolution that is
  one store of 16.6 MB a frame less and 44.2 MB of colour targets where
  there were 55.3; traced at half resolution 11.1 MB where there were
  13.8, and the 8.3 MB depth copy and its store gone (33 MB at 3840×2160).
  The pass count is unchanged, one per level of each chain (23 at half
  1920×1080, 24 at full, 25 at half 3840×2160): the levels are what Godot's
  hierarchical trace and roughness filter read. No frame time was measured:
  the saving is one store a pixel in a pass of about 0.9 ms for the whole
  stage, below what the pass timers resolve on the owner's Mac (D-116).
  Rationale: one set of weights for everything averaged together, no
  arithmetic left to a backend's NaN rules, and no target that holds what
  another already does.
- **D-121** Decision, 2026-12-05 (#949): SGL3D's contact shadows depart
  from Godot b130438's dispatch (`ss_effects.cpp` 1794–1876, from Bend's
  `BuildDispatchList`) in three degenerate cases, each of which left
  pixels of the mask unwritten, so they kept an earlier frame's value.
  The light's rays converge on its screen position (or diverge from it)
  only where that position lies within 2^20 pixels of the screen's
  centre along either axis; farther, they are parallel on screen. Godot
  takes a clip w above 1e-6, which at a 45° field of view on a 4K screen
  puts the position up to 2.6e9 pixels away: the shader's f32 positions
  then lose the pixel (the waves' i32 offsets overflow past 2^31), and
  with the sun's clip w 1.5e-6, 8,260,080 of the 8,294,400 pixels went
  unwritten; on a 640×360 screen every pixel was written with the
  position 3.5e6 pixels away and half at 3.5e7. Within 2^20 pixels, rays
  across a 4K screen's diagonal differ in direction by at most 4.2e-3
  radians, under a pixel over the 191-pixel reach, so parallel rays
  beyond it are no coarser.
  Parallel rays exactly along a diagonal start the first wave one early
  toward +x, as for any x shorter than y: the shader takes y as the march's
  axis at the tie, which Godot's strict test missed (10,860 of a 640×360
  screen's pixels unwritten).
  The wave at the light's own pixel, which has no march (and divides 0 by
  0 where the light lies on a pixel's centre), writes that pixel lit and
  nothing else: nothing on screen lies between it and the light, and no
  other wave reaches it.
- **D-122** Decision, 2026-12-05 (#965): the portable walk tests boxes by
  a reciprocal direction, takes the nearer child first for a nearest hit,
  and reads eight-word nodes; a BC7 block cache and a fast-build TLAS were
  measured and not taken.
  Before. The walk took every interior node's first child first, whatever
  the ray's direction, by the nodes' escape links, so a ray travelling
  down a split axis met the farthest geometry first and pruned little; it
  divided by the direction six times a node; and a node was twelve words,
  one naming where a leaf's records start, which is the word after the
  leaf, and two of padding.
  Now. A node is eight words (bounds, escape, and a shape word: a leaf's
  count, or an interior node's split axis). A walk makes the ray's
  reciprocal once and multiplies, as Wicked Engine's software traversal
  does (2ff1d9e `raytracingHF.hlsli`, `rcpDirection`) and PBRT (4e
  §6.8.2), with the interval's end widened by 1+2^-20: an endpoint
  carries a difference, a quotient and a product, and WGSL allows the
  quotient 2.5 ULP (§15.7.4.1), so PBRT's bound for correctly rounded
  arithmetic is not enough. An axis whose direction is zero, of either
  sign, or below the least normal float takes no quotient: the box is
  tested by where the ray lies. A nearest-hit walk takes the nearer child
  first by the sign of the direction along the node's split axis, as PBRT
  orders them (4e §7.3.5), over the escape links instead of a node stack:
  in the links' order it needs nothing, and a reversed node puts off its
  first child, and what follows the node, as stretches on a list of 64, at
  most one for each interior node above the walk, shared by the instance
  walk and the model walks inside it. A full list costs the order, never a
  hit: that node's children are taken as the links give them, where
  Wicked's traversal ends a ray whose stack of 32 overflows.
  Measured on an Apple M5 (Metal), 1,048,576 rays from 4 to 12 m above the
  ground in every direction over [0, 1000], the median of seven
  dispatches, the builds alternated twice; before to after, nearest hit
  then any hit, every hit and summed distance equal. A 259,000-triangle
  terrain: 17.1 to 10.8 ms and 11.8 to 7.5; a city of 12,000 boxes
  (144,000 triangles): 76.9 to 19.6 and 16.8 to 10.4; a forest of 3,000
  instances of a 3,000-triangle tree: 360 to 129 and 191 to 100. Nodes
  visited a nearest-hit ray: 23.6 to 21.6, 82.7 to 50.9 and 136.5 to
  97.1; the worst ray's: 460 to 338, 1,700 to 226 and 4,563 to 991. The
  source's words in use fell 15%, 15% and 12%. Of the gain, the
  reciprocal and the smaller node without the order gave 13.3, 64.5 and
  220 ms nearest; eight-word nodes over twelve under the same walk, 0.5%
  to 2.5%.
  Any-hit rays keep the links' order. Ordered, they visited as many nodes
  and took 9.9, 14.4 and 120 ms where the links' order takes 7.5, 10.4
  and 100: the first hit ends the ray, so no farther subtree is pruned.
  The list. 16, 32 and 64 stretches visited the same nodes on these
  scenes and 8 slightly more; 64, PBRT's stack size, holds an instance BVH
  and a model BVH of about 64 levels between them, where Hyperdrive's
  world alone reaches 25.
  Not taken: caching decoded BC7 blocks across a bilinear sample's four
  taps. Over 4.2 million linear samples of a 512 x 512 BC7 image the
  texel-by-texel decode took 6.3 ms; a decode split into a block's header
  and endpoints, shared by the taps of a block, 12.7, and the same split
  decoding all four blocks unconditionally 13.2, each bit-equal: the
  shader compiler does not skip the shared decodes, and the split costs
  more than the one-texel decode's early outs save.
  Not taken: `PREFER_FAST_BUILD` on the TLAS rebuilt every traced frame,
  Wicked's flag (`wiScene.cpp` 487) where Bevy's is `PREFER_FAST_TRACE`.
  On Metal, moving instances of a 3,000-triangle tree, a debug build: at
  4,000 instances the frame's build took 11.2 ms either way; at 30,000,
  88.4 ms against 94.0, and a million rays then took 4 ms longer, 13%.
  Rationale: every traced effect on the software path pays the walk, so
  its order is worth a list; a setting-free change is only taken where
  every case measured gains.
- **D-123** Decision, 2026-12-05 (#985): the cull departs from Bevy
  9d12036's in three places: a candidate with a level chain is tested
  against the frustum by the union of its chain's and its own bounds before
  its level is chosen; the late list carries the level the early phase
  chose, which the late instance cull takes rather than choosing again; and
  a visible candidate of one section takes a thread of the section cull,
  not a workgroup.
  The union. Choosing a level evaluates the projected error bound of up to
  `MAX_MESH_LODS` levels, coarsest first; a candidate outside the view
  then failed the frustum test with its level's bounds anyway. Each chain
  record holds the union of its levels' bounds, set with the chain, and the
  instance cull joins it with the candidate's own and tests it first: every
  level's bounds lie within it, so what it rejects the chosen level's test
  would have rejected (in exact arithmetic the box's reach toward a plane
  and the test's tolerance both grow with the box, and f32 rounding lies
  within that tolerance). The
  chosen level's own test stays, since the union may reach the view where
  that level does not.
  The late level. The late instance cull chose the level again, which
  chooses the same: the view and the pose are the frame's in both phases.
  The late list's second word, the mesh word the late cull never read,
  now holds the level's index in its chain (or none, for the candidate's
  own mesh), from which the late cull reads the level's mesh and bounds in
  O(1).
  The single-section lane. The section cull dispatched a workgroup of 64
  threads per visible candidate, which strided its level's sections, so a
  candidate of one section kept 63 threads idle. The instance cull now
  appends a candidate whose level has at most one section from the back of
  its visible list, and the section cull's dispatch gives those a thread
  each after the workgroups of the others, as the late section cull already
  gives its queue's sections; both reach the same per-section test and
  append, so what is drawn is unchanged. Bevy's `cull_clusters.wesl` takes
  a thread per cluster after a prefix over instances, which a section cull
  that strides a candidate's sections from its mesh record does not need.
  Measured on the owner's Mac with `instances --passes` (camera and two
  cascades, nearly every candidate a single section), interleaved runs of
  the build before and after: the `cull` group from 0.73 to 0.25 ms at
  20,000 props and from 11.9 to 2.7 ms at 100,000, and the whole frame at
  100,000 from 43.4 to 40.7 ms in each of three pairs (at 20,000 the frame's
  total varies by more than the saving). The union and the late level have
  no example with level chains to time them; they remove work without
  adding any for a candidate in view but one frustum test.
  Rationale: the same draws for less GPU work, and no second path.
- **D-124** Decision, 2026-12-05 (#948): the soft shadow filter's blocker
  search compares each tap along the receiver's plane, as #841 made it,
  but no farther from the light than the receiver: on a spot's face or a
  cascade the greater of the plane's reversed-Z depth and the receiver's
  (`shadow_plane_blocker`), and on a cube's tap ray no farther from the
  light than the receiver's distance from it. Filament 935afa5's z_bias,
  which #841 ports, is symmetric, so a downhill tap was compared at the
  plane's extension, beyond the receiver. A point partly lit is occluded
  only by what lies on a segment from it to the light, which is nearer the
  light than the point along a spot's or cascade's depth axis and, the
  light being convex about its centre, in distance from a point light: the
  clamp drops only surfaces that cannot be blockers. Godot and Bevy, which
  compare at the one depth, drop them too. Measured on an Apple M5 (the
  local shadow test of a ledge 0.2 m below a 45° slope's receiver, behind
  it, under lights of radius 1 m): 0.1 m into the lit side of an edge's
  penumbra the ledge raised the visibility from 0.947 to 0.989 (spot) and
  from 0.946 to 0.988 (point light), narrowing the penumbra; it now
  changes nothing. The filter keeps Filament's symmetric plane, so its
  downhill taps still count what lies behind the receiver within the
  penumbra.
  Rejected, measured: the cube's fixed filter following the plane, as a
  spot's does, where a cube's penumbra within the fixed filter's radius
  takes the fixed filter at the one depth: unoccluded planes 45° to 84°
  from the direction to lights 1 to 8.5 m away, of radius 0.05 to 0.5 m,
  read 1 under both, and it would add eight cube lookups to every lit
  pixel of a soft point light, so Wicked's and Bevy's fixed filter stays.
  Turning the search's spiral half the spiral's 45° spacing from the
  filter's: against the analytic visibility of a 4 cm strip 1, 2 and 3 m
  above a floor under lights of radius 0.5 m 4 m up, over 41 receivers each
  averaged over 256 rotations, its mean absolute error was 0.0251, 0.0229
  and 0.0621 for a spot (0.0267, 0.0182 and 0.0579 with one kernel) and
  0.0154, 0.0235 and 0.0551 for a point light (0.0158, 0.0188 and 0.0503):
  worse in four of six, most where the two radii match, where one kernel
  makes the filter miss a thin caster exactly when the search does. Godot
  and Filament share one kernel; so does SGL3D.
  Rationale: the clamp is exact geometry the search had dropped; the other
  two changes showed no defect to fix and cost or lost accuracy.
- **D-125** Decision, 2026-12-05 (#941): micro-shadowing (D-66) scales each
  front lobe at the cosine that lobe takes the light at, on its own normal,
  where Filament ef1a133 scales the whole surface at the base normal's
  cosine toward the light, and it leaves the occlusion unclamped below 1.
  A punctual or sized light's diffuse and sheen take its centre's cosine on
  the mapped normal, its base specular its representative point's
  (`pbr_sized_light`), its coat its cosine on the coat normal. A
  rectangle's base lobes take the cosine its face lights the mapped normal
  from on average, its coat's the coat normal's: the face's vector form
  factor stands for a sphere of angular radius asin(√|F|) about its
  direction, the sphere its integral's horizon clip already takes (Hill
  and Heitz 2016), and the cosine is at the middle of the band of polar
  angles that sphere shows above the normal's horizon, which is the
  vector irradiance's direction for a face whole above it and falls to 0
  as the last of the face sets.
  Why. A light reaches a surface where either normal faces it
  (`light_faces`), and a sized light's specular and a rectangle's face
  can lie above the base's horizon while its centre lies below; Filament
  returns early there, but SGL3D lights a coat that faces it and the part
  of a face that rises. At the base normal's cosine toward the centre,
  clamped to 0, those lobes took 0 at any occlusion below 1 and their
  whole light at 1, a step at an occlusion map's white. Filament's clamp
  of the occlusion to 0.9999 also held the share there up to 1, where
  SGL3D's full visibility returns 1, a step of up to 1 at a cosine below
  0.01 (to a quarter at 0.005); unclamped, 1 − v is at least 2⁻²⁴ below 1,
  so the aperture stays finite and the share tends to 1 with the
  occlusion at every cosine above 0. Chan 2018 and Filament define the
  term for one direction, and neither layers a coat or integrates an area
  light under it, so this extends it rather than departing from a
  reference's layering. Each lobe is lit in proportion to its own cosine,
  so the share now follows the light each lobe takes.
  Rationale: a material is lit continuously as its occlusion nears 1,
  and each lobe is shadowed by the cone about its own normal.
- **D-126** Decision, 2026-12-05 (#979): motion blur departs from Wicked
  Engine's filter (4323a33 `motionblurCS.hlsl` and its tile passes) in
  three places: a tile takes the cheap average only where its
  neighbourhood's blurs agree as vectors, depths compare relative to the
  nearer one, and colour is read bilinearly.
  *Cheap tiles.* Wicked keeps each tile's longest and shortest velocity and
  averages along each pixel's own velocity, without depth, where their
  lengths differ by under a pixel. Blurs of one length that cross, such as
  a foreground edge moving down over a backdrop panning across, pass that
  test, so the backdrop beside the edge averaged along its own motion and
  the edge's blur stopped at its silhouette. The tiles now keep, in place
  of the shortest velocity, a spread: a bound on how far any velocity of
  the tile lies from the longest or its negation, whichever is nearer,
  since the average is mirrored about the pixel and a velocity and its
  negation sample alike. Merging carries the spread across each change of
  longest by the distance between the old longest and the new (a triangle
  inequality that distance keeps), so it is never understated, and it is 0
  where every velocity is one vector or its negation; it bounds the lengths' difference too, so a
  tile is cheap only where it was before. The cheap path is taken where
  the spread is under a pixel. TAA's motion reach reads the longest alone
  and is unchanged.
  *Relative depth.* Wicked's DepthCmp ramps over a metre at any depth, so
  surfaces centimetres apart near the camera blended as one layer while
  the same arrangement far off was hard-edged. Its scale is now the
  reciprocal of the nearer of the two depths: Guertin, McGuire and
  Nowrouzezahrai's relative interval ("A Fast and Stable Feature-Aware
  Motion Blur Filter", NVIDIA NVR-2013-003 and HPG 2014: zCompare =
  clamp(1 - (za - zb) / min(za, zb), 0, 1)), in Jimenez's centred form, so
  the ramp spans the nearer depth and the result does not depend on the
  scene's scale. The issue's 5% of the nearer depth with a 2 cm floor is
  not the paper's and was not taken.
  *Colour.* Wicked point-samples colour, depth and velocity, so an edge's
  blur stepped by a sample's share (1/16) each time a sample crossed a
  texel as the blur lengthened. Colour is now read through an
  edge-clamping linear sampler at each sample's position, as Bevy's
  `bevy_post_process` motion blur does (`motion_blur.wesl`, `pipeline.rs`);
  depth and velocity stay at the texel holding the position, as both do.
  Where a gather is not finite it is taken again through
  `bounded_filter`, the scene colour's bounded bilinear read.
  Measured on an Apple M5 at 1920×1080, the tile passes and the filter,
  50 dispatches a run in wall time, interleaved old and new twice: a
  uniform pan (every tile cheap) took 1.13-1.16 ms a frame before and
  1.01 ms after; a foreground crossing a pan at nearly its speed, whose
  tiles near it now take the weighted filter, 1.16-1.19 ms before and
  1.06-1.08 ms after. The sampler's read costs less than the clamped
  texel load it replaces.
  Rejected: componentwise minimum and maximum velocities, which take all
  four channels and drop the longest velocity the filter and TAA's reach
  read; the smallest cosine between each velocity and the longest, which
  needs the longest before the reduction; a direction test that tells a
  velocity from its negation, which would send collinear blurs, which the
  mirrored average handles, to the weighted filter.
  Accepted limits: the spread may overstate where the longest changes
  often along a curving field, sending such a tile to the weighted
  filter; a bilinear sample beside a silhouette mixes up to a texel of the
  other side's colour under the depth of its own texel.
- **D-127** Decision, 2026-12-05 (#976): post's RCAS defines AMD's
  `FSR_RCAS_DENOISE`, and post's FSR1 passes depart from Godot b130438's
  (`effects/fsr_upscale.glsl`, the schedule D-61 kept) in three places:
  unsharpened EASU runs in the final pass, RCAS samples SMAA's output on a
  smaller scene where it read a resample of it, and the output-size images
  RCAS reads hold FSR1's gamma 2 at 10 bits.
  The denoise. Godot's FSR1 path, which post's RCAS ported, leaves
  `FSR_RCAS_DENOISE` undefined, as `ffx_fsr1.h` does by default; AMD's FSR2
  and FSR3 RCAS (`ffx_fsr2_rcas.h`, `ffx_fsr3upscaler_rcas.h`, SDK 1.1.4)
  define it, and D-61 dispatches them without their RCAS. Post's one RCAS
  now defines it for every mode, as AMD's code has it: the lobe is scaled
  by 1 - nz/2, nz the centre's luma distance from its ring's mean over the
  five taps' luma range through AMD's medium reciprocal, so a lone 1-pixel
  spike is sharpened with half the lobe and an edge or gradient with most
  of it. Where the five lumas are equal nz is 0 times that reciprocal of 0,
  which is finite, so no guard is added. The FSR1 oracle fixture is
  regenerated from AMD's header with the define (testing requirement 4).
  The passes. Unsharpened, EASU wrote gamma 2 into an output-size RGBA16F
  target that a second full-screen pass only squared and dithered; the
  final pass now runs EASU and decodes it (`Final::Upscale`), which holds
  no target. Sharpened over SMAA on a smaller scene, the frame was
  resampled into an output-size RGBA16F target for RCAS to load; RCAS now
  samples SMAA's output linearly at the output pixels' centres, clamped to
  the output's edge as its loads clamp, which is RCAS over that resample
  without it, to within the resample's half-float roundoff.
  The format. EASU's target, read by RCAS, and the sharpening input, which
  tone mapping writes where neither SMAA nor EASU gives RCAS an image, are
  RGB10A2 UNORM in gamma 2, where they were RGBA16F (the sharpening input in
  linear colour). The output is dithered at 8-bit sRGB steps, and a 10-bit
  gamma-2 step is under two fifths of one across 0..1 (2.76 times finer at
  the sRGB curve's linear toe, 4.5 near white), so the format loses nothing
  the dither keeps; it halves the targets' memory and bandwidth, and RCAS
  loads gamma 2 without a square root a tap. Tone mapping's scene-size
  target stays RGBA16F linear, since SMAA reads it. Each FSR1 fragment
  reads the scene's size once, not once a tap.
  Measured on the owner's Mac, post alone at 3840×2160 (a 1920×1080 scene
  where scaled), 60 frames after 5 of warm-up, three rounds, the builds
  before and after run one after the other: EASU unsharpened 2.64 to
  2.12 ms; tone mapping sharpened at the output size (High's default with
  TAA) 1.55–1.68 to 1.45 ms; SMAA on a smaller scene sharpened 2.01–2.25 to
  1.68–1.71 ms; EASU sharpened 2.67–2.73 to 2.63–2.70 ms, its saved
  bandwidth taken by the denoise.
  Rationale: AMD's RCAS as AMD ships it in the upscalers D-61 replaced, and
  the same image from fewer and smaller output-size passes.
- **D-128** Decision, 2026-12-05 (#966): a view marks the planar
  reflectors it shows in one coverage mask before its screen-space method
  runs, that method traces nothing the mask covers, the pictures are
  written over the method's own result, and a picture holds a guard band
  whose outer half its lookup fades across. Amends D-77 (4), (9) and (12).
  Four findings of the #966 audit of the planar method.
  *Wasted traces.* The planar method ran after the screen-space method and
  overwrote its result on every reflector pixel, so Crystal and Velvet
  classified, traced, resolved and accumulated those pixels for nothing: a
  mirror or water plane is the smoothest surface in view, so it was always
  inside either method's cutoff. The mask is now drawn first, and each
  method's input conversion hands it a covered pixel at roughness 1, which
  is outside both cutoffs (Crystal's 0.2, Velvet's 0.7): no ray, no resolve
  tap of its own and no history there (the register's R-6 and R-25, which
  such a pixel now falls under while its reflector shows). Rejected: a
  stencil or a variant of each method's pipelines, which adds programs to
  two ports for what their own roughness test already does; marking after
  the method, which is what was.
  *One mask.* Coverage was drawn per reflector by the temporal
  composition's pipeline, whose signature is two R8 targets (the reactive
  mask and the composition mask), so the method held one R8 target it
  never read, and cleared and redrew the mask for each reflector. The mask
  is one R8 target that holds the reflector's place among those the view
  shows, written in one pass by one pipeline whose fragments write 1 and
  whose blend constant scales it to the place
  (`GeometryPass::PlanarCoverage`, `shading::planar_coverage`). A place is
  1 to 255, so a view shows at most 255 reflectors, the first in the
  scene's order, where D-77 (12) capped nothing; each is a whole render of
  the scene, so the count is past any a frame could draw. An R16 mask was
  rejected for that reason.
  *No copy.* The method held a full-size RGBA16F result, cleared it, copied
  the screen-space method's result into it and drew the pictures over
  that. Neither method's result is a history (Crystal's last pass, the
  bilateral cleanup, clears and writes its output each frame and nothing
  of Crystal reads it; Velvet's `output` is its resolve's, its history a
  separate pair), so the pictures are drawn over it in place,
  the reflector's bounds scissored, the mask selecting the pixels; the
  planar method holds a result of its own only when no screen-space method
  runs. Velvet's resolved target gains the render-attachment usage.
  *Guard band and fade.* A surface whose normal leans from the plane's
  reads the picture away from its own texel (D-77 (8)), and the picture was
  cropped to the reflector's bounds with one texel of padding, so at the
  reflector's edge the lookup left the picture and the sampler clamped it:
  the edge texels smeared inward in streaks, at full confidence. The crop
  now holds a guard band on each side of the bounds, within the mirrored
  image: a sixteenth of the level's full side, half a crop step and at
  least a texel, which is what a lean of about 0.03 rad reads of a distant
  scene under a 60° field of view, and more of a near one. Past it there is
  nothing to show, so the lookup's confidence falls from 1 to 0 by a
  smoothstep across the band's outer half and the surface takes its
  fallback (environment and probe specular, world-space rays where they
  run) for the rest: Godot's screen-edge fade for its screen-space
  reflections (`margin_blend`, a smoothstep over a margin of the screen;
  4.7.2-stable `screen_space_reflection.glsl`, Velvet's trace here), over a
  margin that is the picture's own. Unreal's planar reflection component
  renders extra field of view for the same reason (`ExtraFOV`, documented
  as for normal distortion that reads outside the reflection texture;
  practice only). The band cannot reach past the mirrored image, which is
  the viewer's frustum, so a reflector the screen's edge cuts has none
  there: the confidence is taken as a share of the same measure at the
  surface point's own texel, so a flat mirror at the screen's edge is not
  dimmed along it and only a lookup that moves outward fades. Rejected: a
  wider picture than the mirrored image, which is a second projection and a
  larger target for every reflector; a mirrored or repeating sampler,
  which shows a wrong reflection at full confidence; fading by the
  distance from the reflector's edge on screen, which dims flat mirrors.
  Costs, in the `planar_reflections` example at 1280×720: at `Half` the
  wall mirror's picture is 240×180 texels where it was 160×135 and the
  pond's 400×225 where it was 400×180 (D-77 (4)), and the mirror's
  reflected view makes 6 draws where it made 3, its frustum being wider.
  The viewer's planar targets are 1 byte a viewer pixel beside a
  screen-space method (0.9 MB) and 9 without one, where they were 10
  (9.2 MB; D-77 (9)). The frame's timed passes are 44 where they were 46,
  and their GPU time, the median of 240 frames in each of two interleaved
  runs of the old and the new build without a screen-space method: 4.47
  and 4.52 ms to 3.91 and 3.19 at `Quarter`, 5.89 and 4.19 to 3.61 and
  3.29 at `Half`, 4.20 and 3.49 to 3.48 and 3.50 at `Full`, with `Off` at
  2.82 and 2.74 against 2.80 and 2.73 (Apple M5, shared machine,
  provisional: the runs differ among themselves by as much as the change
  at `Full`, so this shows the larger pictures cost no more than the
  passes saved, not a gain). The screen-space methods' saving is their
  trace over the reflectors' pixels; it was not timed, the example running
  without one.
  Accepted limits: the faded border and a lean past the band show the
  fallback, not a screen-space reflection, since the method no longer
  traces there (D-77 (7): a reflector looks the same with screen-space
  reflections on or off); a flat reflector's picture is larger by its
  band, which it does not read; a view's 256th reflector draws with its
  fallback.
  Rationale: no work for a result that is thrown away, one owner for the
  mask's encoding, and a lookup that says how much of what it read is the
  picture.
- **D-129** Decision, 2026-12-05 (#950): the contact shadow pass tests
  the steps before the first fading one without the fade, and keeps only
  the pixel's own read step past its read loop; neither early out on full
  occlusion is taken.
  Before. Each four-test step of the averaged loop worked out the fade
  and whether a test lay past `SAMPLE_COUNT` for all four tests, though
  only the last three steps hold any (Godot b130438's fade starts 8 tests
  before the reach's end, its two loops one of four tests a step here),
  and four local arrays held every read step's depth, distance and scale,
  of which only the first's were read after the loop.
  Now. The steps up to `FADE_STEP`, the step holding the first fading
  test, take the depth difference alone, and the last three take the fade
  and the end; the first step's values are scalars. The results are the
  same bits: over an analytic street at 1920×1080 (a floor, two walls,
  posts, tables and chairs), every level, four suns (two converging, one
  diverging, one near parallel), dithered and not and two frames, each
  pixel's least and greatest value written, as f32 bits, matched the
  former pass's.
  Measured on an Apple M5 (Metal), the pass dispatched alone fifty times a
  sample over that depth, the median of seven samples, the builds
  alternated each round. Short 1.10–1.16 to 0.95–1.00 ms; Medium
  1.79–1.88 to 1.51–1.58; Long 2.51–2.64 to 2.06–2.16. The scalars alone
  measured 1.08–1.11, 1.84–1.90 and 2.57–2.65, 4% under the former at
  Short and within 1% of it at Medium and Long. Chrome was not measured: the change takes
  arithmetic out of a loop and adds none.
  Not taken: ending a pixel's march once it is fully occluded, by its four
  hard tests (at most 0.5 before the contrast) or by all four buckets
  reaching 0.5 within the averaged loop, which give the same bits. Over the
  two suns that leave 24–31% of the frame's pixels at 0 they gained up
  to 4.3% at Long and lost up to 1.9% at Short; with the sun 80° up,
  which leaves 0.4–18% at 0, they lost 6–9% (Medium 1.51 to 1.64 ms, Long
  2.07 to 2.26): the test each step costs more than the steps it skips.
  Rationale: the same mask for less, and a setting-free change is only
  taken where every case measured gains (RD-2).
- **D-130** Decision, 2026-12-05 (#942): three corrections to D-32's base
  lobe. Under `KHR_materials_iridescence` the film's share of the base
  lobe reflects toward 1 at grazing incidence: the film's Fresnel at the
  view is refit to the F0 whose Schlick curve toward 1 passes through it
  (Filament ef1a133's `F_IridescenceToF0`) and `surface_f90` mixes the
  dielectric's F90, its specular strength, toward 1 by the film's
  strength, so the lobe's Schlick, linear in F0 and F90, is KHR's mix of
  the bare dielectric's Fresnel, `KHR_materials_specular`'s weight on it
  included, and the film's unweighted one (the Khronos glTF Sample
  Renderer's `pbr.frag` mixes `iridescenceFresnel_dielectric` in by
  `iridescenceFactor` alone). The film still lies over the weighted
  dielectric F0, as Filament takes it. A map normal turned onto the
  anisotropy axis's bitangent takes the frame's tangent column as the
  axis's limit. A sized light's highlight on an anisotropic lobe takes
  Karis's representative point on a sphere shrunk by the lobe's aspect
  ratio k = α_b / α_t, nearest the plain mirror ray, and the rest of the
  light's half-vector cone w as widening of both roughnesses, α + w (1 − k),
  normalised by the widened areas' ratio (α_t1 α_b1) / (α_t′ α_b′),
  α′ = α + w; at k = 1 it is D-32's representative point and (α/α′)²
  exactly.
  Why. The film's own Fresnel reaches 1 at grazing incidence whatever the
  specular strength, and KHR does not weight it; refit toward the
  strength, its share stopped there (0.5 for a specular strength of 0.5).
  Both fallbacks of the axis, its projection and the bitangent column's,
  vanish when the map normal lies along that column and the axis along it,
  so it was normalised from zero and NaN reached the lobe. Against the
  energy a point light of the same irradiance reflects (f64, over every
  view; roughness 0.1–0.5, strengths 0.1–1, sphere radii 0.05 and 0.2 of
  the distance, light elevations 0.6–1.3 rad, axes 0–π/2), the isotropic
  normalisation at the point nearest the KHR bent normal's ray kept
  0.003–0.83 of it (Bevy 9d12036 also takes the isotropic factor, and
  Filament's sun disc no normalisation), so the issue's over-brightening
  was a darkening; the α_t α_b factor alone, at the point nearest the
  mirror ray, kept 0.19–0.97, and the point nearest the ray in the lobe's
  own metric 0.30–1.43, since no single point of the sphere stands for a
  lobe much wider along one axis; widening the
  lobe about the light's centre kept 0.68–1.0 but drops the sphere's image
  a mirror-like isotropic surface shows. The hybrid keeps 0.67–1.0
  (0.78–1.0 up to 1.0 rad), meets D-32's 0.80–0.99 at strength 0, and
  costs one lobe evaluation; with the bent normal's ray in place of the
  mirror's it kept as little as 0.28 at strength 0.1, so direct light
  reflects about the plain mirror ray, as Filament's `shading_reflected`
  and Bevy's `R` do; the bent normal stays the environment's.
  Rationale: the base lobe takes the meaning KHR gives a film and a
  sized light's energy on every lobe shape, without NaN at any frame.
- **D-131** Decision, 2026-12-05 (#981): local exposure (D-63) stays after
  bloom, its grid's slice blur takes nothing past the end slices, and its
  Gaussian's upsample is Godot b130438's four linear samples
  (`texture2D_bicubic` in `effects/tonemap.glsl`, which upsamples its glow,
  after Sigg and Hadwiger, GPU Gems 2 chapter 20) in place of sixteen
  loads.
  *Order.* Building the base from the scene before bloom, and mixing bloom
  in after it, was proposed so that a lifted shadow would not lift a halo
  over it. It was not taken. Bloom stands for light scattered in the lens,
  which a camera's local tone mapping sees in its image, so a halo is
  lifted or dimmed with what it lies over and keeps its share of it. Mixed
  in after, a halo would keep its full strength where its source is
  dimmed: a source at V = 8 under highlight contrast 0.5 is dimmed by up
  to 4 stops while its halo would not be. Unreal's
  `r.Bloom.ApplyLocalExposure` (default true) applies local exposure to
  bloom's input for that reason; that order would need the multiplier at
  every tap of bloom's first downsample, or a full-screen pass more, for a
  different look rather than a fix. Patry's talk and Unreal's documentation
  do not place bloom; Unreal's source was not read.
  *End slices.* V is clamped to the range, so no texel lies past slices 0
  and 12, and the grid there is empty (Chen's grid is zero where no texel
  lies). The slice blur clamped its taps to the end slices, which repeated
  an end slice past it: its own texels took 11/16 of the kernel at their
  slice where the binomial kernel gives 6/16, and the normalised lookup
  there leaned toward the range's end (at contrast 0, 0.07 stops for an
  even checker of an end slice and the one in). The blur now takes no tap
  past them; x and y keep the frame's edges clamped.
  *Upsample.* Along each axis, each pair of the B-spline's taps is one
  linear sample at the offset that weighs them as the spline does, through
  an edge-clamping sampler, as the taps were clamped. Measured on an Apple
  M5 with the 64×36 means of a 1920×1080 scene upsampled to 256×144, 2,000
  dispatches a run in wall time, the two forms interleaved over five runs:
  11.7 to 11.8 µs a dispatch before, 2.7 to 2.8 µs after. Against the
  spline in f64, the filtered form's worst error was 0.003 stops over a
  Gaussian of a 16-stop step, the steepest base the means can hold, under
  half the RGBA16F base's step between 4 and 8 stops (0.0039); over uniform
  noise across the range, which the Gaussian never passes on, 0.031 stops.
  The tone map's lookup already reads the base and grid through the same
  filtering.
  Not taken: the build's per-slice sums as fixed-point workgroup atomics.
  WebGPU's atomics are 32-bit integers while the sums are weighted V in
  floating point, and the build is already one SIMD group's tree (D-63).
- **D-132** Decision, 2026-12-05 (#953): a frame draws a shadow map only
  while something in it reads it, where Wicked Engine (4323a33
  `wiRenderPath3D.cpp` 1277–1286, `wiRenderer.cpp` `DrawShadowmaps`)
  draws every shadow map each frame whatever its ray-traced shadows
  replace, since its transparents and volumetrics still read them. While
  ray-traced shadows run, the camera's opaque surfaces take each light the
  mask holds from it, so the maps' readers are the fog, world-space ray
  hits, blended surfaces, the other side of a surface that passes diffuse
  light through, the lights the slots cannot hold and, for the local-light
  atlas, a live probe's refresh, which samples the frame's atlas; a probe
  capture draws its own maps, and a dynamic GI probe hit takes a ray. The
  frame knows each of them before the shadow stage runs
  (`renderer::effective::shadow_maps`): the fog and world-space
  reflections from the effective configuration, blended surfaces from the
  camera's blended list, which prepare builds on the CPU, diffuse
  transmission from the materials the scene holds (the constant that
  compiles the transmitted lobe into the lit programs), live probes and the
  slots from the scene and the atlas's ranking. Where none reads a map, the
  frame skips it: the cascades' passes, and the atlas's faces, whose plan
  still places and ranks the lights the slots follow but draws no face and
  places no shadow in the records, so the atlases are not even created for
  a scene that is never read. The atlas's cache commits no face for such a
  frame, which keeps what the atlas held; the next frame that reads it
  redraws what changed meanwhile (S-36). A planning pass draws both, so the
  maps' programs are planned for the frames that read them. The cascades'
  GPU-built lists are still culled in the cull stage's early phase.
  Rationale: the maps' passes are the shadow stage's whole cost, and on an
  opaque frame under ray-traced shadows nothing sees them.
- **D-133** Decision, 2026-12-05 (#946): a raster fragment takes geometric
  specular antialiasing's kernel (Filament's `normalFiltering`) once,
  from the world-space geometry normal, and filters its base's, coat's and
  sheen's roughness by it; a rectangle light's transmitted lobe takes its
  face's form factor from the world-space vector form factor about the
  reversed normal, as the front's diffuse lobe does (D-125), with no
  frame. The base, metallic-roughness and emission maps stay sampled
  without a test of their bits, and the base and coat specular lobes each
  build their own LTC frame.
  Before. Each of the three lobes took the kernel itself, transforming the
  interpolated normal to view space and taking its derivatives again; the
  transmitted lobe built a frame about the reversed normal and integrated
  the face through an identity matrix.
  Now. The derivatives' squared lengths are the same in any orthonormal
  frame, so the world-space normal serves. A square turned off every axis
  with the camera, its normals turning 2.6 rad across it, wrote the same
  material and lit colour bits with both, and its roughness matches the
  kernel taken in f64 from the geometry's normals to within 2.5e-4. The
  transmitted lobe matches a midpoint quadrature of
  KHR_materials_diffuse_transmission's BTDF to within 0.15% where the
  face is wholly behind the receiver, as the frame's did.
  Measured on an Apple M5 (Metal), Bistro at 1920×1080 with its rectangle
  light, 90 frames (82 timed), the opaque pass's median, builds alternated
  each round. Street: 8.160–8.168 ms before, 8.154–8.156 after; overview:
  7.067–7.074 before, 7.042–7.044 after. Chrome was not measured: the
  change takes arithmetic and a transform out of the fragment shader and
  adds none.
  Not taken: gating each map's sample on its bit in the record's `maps`
  word (a uniform branch, legal in WGSL since each draw binds one record),
  which gives the same bits, white being the fallback's texel. Gating the
  base, metallic-roughness, emission and Extended maps measured 8.341–8.350
  ms in the street view and 7.207–7.209 in the overview, 2% slower; the
  emission map alone, on its bit or on its bit and a nonzero factor,
  8.333–8.355. One branch cost what all of them did, so it is the branch
  in the shader, not the samples, and Bistro's materials nearly all have
  their base and metallic-roughness maps; the Extended maps were already
  sampled only where their factors leave them anything to scale. A render
  texture's picture fills the emission binding without the emission map's
  bit, so an emission gate would also have to set that bit for it. Not
  taken either: sharing the base's LTC frame with the coat where their
  normals coincide, which saves a normalize, a cross product and three
  matrix products on coated surfaces under rectangle lights only, at the
  price of a test on every coated lobe; it was not measured.
  Rationale: the same image for less, and a setting-free change is only
  taken where every case measured gains or holds (RD-2).
- **D-134** Decision, 2026-12-05 (#1006): the ray-traced shadow denoiser
  takes a receiver's linear depth as a depth whatever its sign. It departs
  from AMD's FidelityFX shadow denoiser (d7dfecb) in three lines and from
  the callbacks SGL3D supplies it in two, each of which held only for a
  receiver in front of the camera, as every receiver of a perspective
  projection is. An orthographic camera's near plane may lie behind it
  (the cascades and the clustered lights then start there), and the
  receivers between the plane and the camera hold negative linear depths.
  Before. `FFX_DNSR_Shadows_IsDisoccluded` ended in
  `!(linear_depth > 0) || |stored − expected| / expected >= tolerance`,
  the first term because SGL3D's callback gave 0 for a surface with no
  expected depth (an invalid depth motion) and the second upstream's, so a
  receiver behind the plane was disoccluded in every frame and its moments
  restarted; the filter skipped a neighbour whose depth was at most 0,
  upstream's test of a projected depth carried onto the linear depth
  SGL3D reads, with the sky written as 0, so those receivers took nothing
  from each other either; and the tolerance's view vector ran toward the
  eye (`FFX_DNSR_Shadows_GetEye`), which lies in front of a receiver behind
  the plane, so every normal there read as facing away and the tolerance
  stood at its widest, 10%.
  Now. No surface is the sky's depth alone (`TRACED_SKY_DEPTH`, which the
  trace already recorded and the denoiser's callbacks turned into 0): the
  passes know a receiver by `traced_holds_receiver` of the depth they read,
  the filter's neighbours included. The expected-depth callback returns
  the depth and whether the surface has one
  (`FFX_DNSR_Shadows_PreviousLinearDepth`). The test is
  `|stored − expected| >= tolerance · |expected|`: the tolerance is a share
  of the depth's magnitude, and the two depths are still compared as they
  are, so a surface behind the plane is not taken for one as far in front
  of it. The view vector is the caller's
  (`FFX_DNSR_Shadows_GetViewDirection`): toward the eye where the view rays
  meet there, and along the camera's axis under any other projection,
  whose rays are parallel. D-118's accepted limit, a receiver exactly on
  an orthographic camera's plane reading as none, goes with the encoding.
  Measured in `stages/shadows/traced/tests/history.rs`, 128×128, on an
  Apple M5 (Metal).
  `receivers_behind_an_orthographic_camera_s_plane_are_denoised_as_those_in_front`
  (the floor and the grate, still, under a soft sun and a soft point
  light, six frames, an orthographic camera looking straight down with its
  eye 9 m above the floor and again 20 m below it with its near plane 40 m
  behind, the same picture): before, no texel of 4096 behind the plane
  carried its moments (the highest sample count 0.93) where 4094 in front
  did (5.82), and with the moments alone repaired no texel of a camera
  cut's frame was filtered from its neighbours where 4095 in front were;
  after, 4094 and 4094 for the sun and 4096 and 4096 for the light, the
  same highest counts, 4095 and 4095 filtered (3509 and 3509 for the
  light), and the two views' masks differ at 1 and 2 texels, by at most
  2/255.
  `an_orthographic_camera_s_depth_tolerance_is_a_hundredth_of_the_depth_s_magnitude`
  (a lid over the floor moves away): with the view vector toward the eye,
  the floor revealed 2.55% of its depth behind the lid, 20 m behind the
  plane, took the lid's moments at all 2776 of its texels, and with the
  camera's axis at none; with the plane midway between the lid and the
  floor, depths compared by magnitude would take them at all 2776, and
  compared as they are none does; a lid 0.5% in front is the floor to the
  1%, as under a perspective camera.
  A perspective frame takes the same test with the division multiplied
  through; the stage's other tests, their exact comparisons included, pass
  as they did.
  Not taken: a tolerance scale for orthographic cameras that does not
  depend on the distance from the camera's plane. As it stands the
  tolerance falls to nothing at the plane and the same picture keeps more
  or less history by where along its axis the eye is placed (#1008, with
  its measurement); NRD's frustum size is the reference to port there, and
  it changes the rule for every orthographic camera, not only the
  receivers this decision repairs.
  Rationale: a depth's sign is no fact about whether a surface is there,
  and each of upstream's lines is kept wherever its assumption holds.
- **D-135** Decision, 2026-12-05 (#1003): the 3D convex kernel takes
  every product of two lengths at unit size, so a pair is measured at its
  own size whatever that is, instead of the contract stating a range of
  sizes (physics.md 19).
  Before. `convex/d3` multiplied lengths out at the size they arrived in,
  as Box3D does in metres: a segment's search direction is the product of
  three lengths and was squared and compared with `1000 * FLT_MIN`. The
  sixth power of a pair's size overflows `f32` from about `2.6e6` and falls
  under that threshold below about `1.5e-6`, and either read as overlap:
  `distance` answered 0 with no normal, `cast` missed a collider the body
  reached, and `move_and_collide` held the body still. The triangle's and
  tetrahedron's weights, fourth and third powers of the size, leave `f32`
  a few powers of ten further out.
  Now. The points a product is formed from are first multiplied by the
  power of two that brings their largest component into `[1, 2)`
  (`unit_scale`): the simplex in the three solvers and the search
  direction, the two closest points the progress test compares, and the
  gap whose length is the distance. The power is made from the exponent
  field of the largest component's bits; physics.md 4 now names that
  among what the crate computes with. Scaling by a power of two is exact,
  so every sign, ratio and length is what the unscaled arithmetic gave
  wherever that neither overflowed nor underflowed, and a pair scaled by
  a power of two answers the same to the bit.
  Frozen values: none changed. The six digests of
  `tests/sgl-physics/tests/parity.rs` stand on native and `wasm32`.
  Measured on an Apple M5, release, the best of seven passes over 512
  seeded pairs of a ball or capsule against a hull of 12 points, a capsule
  or a box, three runs each alternated: a `distance` 83 ns before, 99
  after; a `cast` 478 ns before, 605 after. The cost is three scalings a
  GJK iteration.
  Not taken: dividing by the largest component, as `space::normalise` and
  `Edge::between` do and #1003 suggested. It rounds every point, so every
  kernel answer changes in its last bits: tried, it changed two of the six
  frozen digests and the kernel's own bit-equality test. Nor one scale for
  the whole query, taken from both shapes, which would cost less and was
  not tried: a grain beside the corner of a shape a million times its size
  makes a simplex a millionth of that scale across, and its search
  direction, a millionth cubed, would fall under the threshold again. A
  solved simplex's own size is at most the larger of its extent and its
  distance from the origin, so scaled by itself its direction is short
  only when the origin is on it; the kernel's tests hold that pair. Nor stating a range of sizes in the
  contract, which #1003 raised: a space game measuring in metres passes
  `2.6e6` at a few thousand kilometres, and the answer there was a body
  held still or a cast that missed, not an error.
  Accepted limits: coordinates so small that their differences are below
  the smallest normal `f32` (about `1e-38`) lose digits before the kernel
  reads them. The 2D kernel multiplies lengths at the pair's size still
  and misreads pairs outside about `1e-6` to `1e9` (#1009).
  Rationale: `distance`'s contract is the rounding of `f32` at the pair's
  size, and an exact scaling keeps it at every size without moving one
  answer a game already has.
- **D-136** Decision, 2026-12-05 (#1008): under an orthographic projection
  the ray-traced shadow denoiser's depth tolerance is a share of the view's
  extent, the smaller of its width and height in metres, where it was a
  share of the linear depth, AMD's rule (D-134 took its magnitude). A
  perspective frame is unchanged.
  Before. `FFX_DNSR_Shadows_IsDisoccluded` rejected a pixel's moments where
  `|stored − expected| >= mix(0.01, 0.1, z_alignment) · |expected|`. Under
  an orthographic projection the linear depth is the distance from the
  camera's plane, which the picture does not depend on: the eye may stand
  anywhere along the axis, and with a near plane behind it the plane passes
  through what the camera shows. The tolerance fell to nothing at the
  plane, where the depth a moving view's history holds, the depth of the
  texel its reprojection lands in and so of another point of the same
  sloped surface, always exceeded it; and it grew without bound behind a
  camera set far back, where a surface revealed behind a nearer one kept
  that one's moments.
  Now. The tolerance is that share of a length the caller gives for the
  depth (`FFX_DNSR_Shadows_GetDepthToleranceScale`): the depth's magnitude
  where the view rays meet at the eye, and the view's extent
  (`traced_view_extent`) under any other projection, read from the inverse
  view-projection the pass already holds, twice the shorter of its first
  two columns. The fractions stay AMD's, 1% facing the view to 10% edge on
  (D-118), and the two depths are still compared as they are (D-134).
  Why the extent. The error the tolerance absorbs is the surface's slope
  times the reprojection's miss, a fraction of a pixel's span. Under a
  perspective projection that span grows with the depth, so a share of the
  depth is a share of the frustum's size there; under an orthographic one
  it is the same at every depth. NRD writes the rule that way for both: its
  disocclusion threshold is a share of the frustum's size, the frustum's
  smaller side at the pixel's depth under a perspective projection and the
  view's smaller side under an orthographic one (NVIDIA-RTX/NRD 5a28bc7,
  `Shaders/Common.hlsli` `GetFrustumSize` and `GetDisocclusionThreshold`,
  `Source/Sigma.cpp` `gMinRectDimMulUnproject`,
  `Shaders/SIGMA_TemporalStabilization.cs.hlsl` 163–170). NRD's licence is
  NVIDIA's RTX SDKs licence, no source RD-2 ports from: it was read for the
  practice and none of its code is taken. AMD's 1% of the depth is 1% of
  the frustum's size for a camera whose frustum is as wide as it is deep, a
  53° field of view, so an orthographic view takes the tolerance that
  camera has at the depth where it draws the same extent.
  Measured in `stages/shadows/traced/tests/history.rs`, 128×128 but where
  said, on an Apple M5 (Metal).
  `a_panned_orthographic_view_keeps_its_shadow_history_wherever_its_eye_stands`
  (the floor and the grate under a soft sun and a soft point light, a view
  4 m to a side looking 45° down along the bars, panned 0.3 of a tracing
  texel up the screen in each of six frames, which leaves the history's
  depth 0.019 m from the pixel's own; texels carrying their moments in the
  sixth frame, of 4096, the sun's and the light's):

  | Eye | Before | After |
  | --- | --- | --- |
  | 9 m back from the floor at the view's centre | 4096, 4096 | 4096, 4096 |
  | On the floor at the view's centre | 718, 718 | 4096, 4096 |
  | 100 m back | 4096, 4096 | 4096, 4096 |
  | 30 m beyond the floor, every receiver behind the plane | 4096, 4095 | 4096, 4095 |

  The issue's own sequence (a view 9 m to a side panned across the bars)
  carried 128 and 129 texels from the plane against 2591 and 3107 from 9 m
  back under the share of the depth.
  `an_orthographic_camera_s_depth_tolerance_is_a_hundredth_of_its_view_s_smaller_side`
  (a lid over the floor moves away, looking straight down; the floor texels
  that took the lid's moments across the gap between them):

  | View, eye | Gap | Share of the smaller side | Before | After |
  | --- | --- | --- | --- | --- |
  | 9 m, 100 m in front | 0.135 m | 1.5% | 2776 of 2776 | 0 |
  | 9 m, 100 m in front | 0.51 m | 5.7% | 2776 of 2776 | 0 |
  | 9 m, on the floor's plane | 0.045 m | 0.5% | 0 | 2776 of 2776 |
  | 9 m, 20 m behind | 0.135 m | 1.5% | 2776 of 2776 | 0 |
  | 3 m, 9 m in front | 0.045 m | 1.5% | 1536 of 1536 | 0 |
  | 9 m by 3 m (192×64), 9 m in front | 0.045 m | 1.5% | 1536 of 1536 | 0 |
  | 3 m by 9 m (64×192), 9 m in front | 0.045 m | 1.5% | 1664 of 1920 | 0 |

  The other cases hold before and after: a gap of 0.5% of the smaller side
  is the floor's from 100 m, 9 m and 20 m behind and in the three smaller
  views, and gaps of 1.5% from 9 m and on the plane, and of 0.5 m with the
  plane between the lid and the floor, are not. With the larger side, the
  width alone, the height alone, half the extent or a fixed 9 m in the
  extent's place, at least one case fails.
  Not taken: NRD's fractions (2% in its shadow denoiser, 1% over the
  cosine to the view in its others), which would give the two projections
  different rules; the scale computed on the CPU as a field of
  `TracedParams`, when the pass holds the matrix it follows from; and a
  tolerance from the pixel's own span and the surface's slope, which is
  neither engine's and would change a perspective frame too.
  Known limit: the tolerance grows with the view, as a perspective
  camera's does with the distance: a view 100 m to a side takes a surface
  revealed less than a metre behind another for it.
  Rationale: the tolerance follows what its error follows, a pixel's span,
  under both projections, and upstream's line is kept where its assumption
  holds.
- **D-137** Decision, 2026-12-05 (#1001): a ground snap whose probe is
  stopped by a face that is not a floor still finds the floor of a body
  that face is beside (physics.md 13). The body never moves; it is on the
  ground where it already rests on a floor, one its probe would touch
  within twice `skin` along the floor's normal, or, where the face is the
  edge of a floor face (a step's nose, which a whole box reports), on the
  floor under it within `snap_distance`. It amends #915's rule (0.14.0)
  that the probe ended at the first face it met, and keeps what that rule
  was for: a snap never moves a body into a steeper face or past it, and a
  body over a steep slope is not on a floor further down than it rests
  from.
  Before. A move stops only where the shapes would touch, so it can end
  anywhere inside a face's skin having met nothing. Beside a face that
  leans toward `up` and is too steep to stand on, the probe then met that
  face before the ground the body rested on: no floor, so the body stopped
  walking, was offered no step-up, and hung there while it was pushed
  (#1012). Measured at 60 steps a second with a skin of 0.01, 200 walks
  each of a capsule up five stairs at 0 to 60 degrees and 0.25 to 4 a
  second: 42, 13 and 5 ended with no floor at rises of 0.2, 0.25 and 0.3
  under a radius of 0.5, and 18 and 7 at 0.15 and 0.2 under 0.3. It was
  not a round body's defect alone: of 240 walks on level ground into the
  foot of a 50 degree slope, a box lost its floor in 82, a capsule in 72
  and a ball in 65.
  Now. None of those walks is without a floor after any step. The edge
  rule is for a body held further up than it rests: of 120 walks of a
  capsule down a ramp into a low step, up to 12 still ended with no floor
  under the resting rule alone, and none does with both.
  Frozen values: the digest of the 2D round body's mover walk in
  `tests/sgl-physics/tests/parity.rs` is refrozen, the same on native and
  `wasm32`; every other digest stands, the box walks' among them. It is a
  breaking change as D-96 says: a step that ends beside such a face
  reports a floor where it reported none, and the steps after it differ.
  Not taken: looking past any face for a floor within `snap_distance`,
  which stands a body on the ground while a steep chamfer still holds it
  above it; offering the step-up on the next step to a body that lost its
  floor, which needs a state `MoverState` does not carry and still
  reports no floor for a body resting on the ground; sliding the probe
  along the face, which moves a body across `up` in its snap, against its
  walk, and can settle into a cycle that never meets the nose; and a
  resting reach of exactly the skin and its sixty-fourth, which a round
  body's contact against a large collider exceeds (19).
  Cost: one more sweep, on the steps whose probe meets a face that is not
  a floor first.
  Accepted limits: only a whole box reports the edge of its floor face,
  so a step that is a cut box, a convex shape or a surface's triangles
  grounds a body beside its nose only where it rests; a body held at a
  nose it cannot climb is on the floor under it though up to
  `snap_distance` above it; a few walks up low stairs still stop on a
  stair's nose, with their floor (#1011); and a body in the air pushed at
  such a face still hangs (#1012).
- **D-138** Decision, 2026-12-05 (#1009): the 2D convex kernel takes every
  product of two lengths at unit size, as the 3D kernel does (D-135), so
  the contract states no range of sizes in either dimension (physics.md
  19). This ends the 2D limit D-135 accepted.
  Before. D-135 left `convex/d2` as in Box2D, on #1003's word that its
  search direction is linear in the pair's size. It is linear only from a
  vertex: from an edge it is `cross_sv(cross(w1 + w2, e12), e12)`, three
  lengths, squared and compared with `1000 * FLT_MIN` as in 3D, and
  `b2SolveSimplex3`'s triangle weights are four. With a ball over a
  triangle four units wide, `cast` stopped early against a normal that was
  not the surface's at a millionth of a unit to the unit and missed from
  `2.6e6`, and `distance` answered 0 with no normal below `1e-7` and at
  `1e10`; `planar::time_of_impact` reported such bodies overlapping, or
  failed at the start. `b2Normalize` squares a length as it comes, so a
  time of impact's axis between two points, and a bump's normal, were
  zero below about `3e-18` and above about `2e19`.
  Now. `unit_scale` and `unit_sized` move to `convex.rs`, one copy for
  both kernels. In 2D the two solvers read their simplex at unit size; the
  direction a solver returns is worked from the vertex, or the edge's two
  vertices, it kept, at their own unit size (`from_vertex`, `from_edge`);
  `normalize` squares at unit size; and the gap whose length is the
  distance is measured as in 3D. The time of impact needs nothing more:
  beyond the distance query and `normalize` it multiplies a length only
  by a unit axis or a fraction. `Convex::polygon`'s convexity test, a
  product of two lengths that refused a convex polygon under about
  `1e-22` units or over about `1e19`, is taken at unit size too.
  Frozen values: none changed. The six digests of
  `tests/sgl-physics/tests/parity.rs`, the planar pile-up among them,
  stand on native and `wasm32`.
  Measured on an Apple M5, release, the best of seven passes over 512
  seeded pairs of a ball or capsule against a polygon of six points, a
  capsule or a box through `distance` and `cast`, three runs each
  alternated: a `distance` 61 to 71 ns before, 68 to 71 after; a `cast`
  309 to 323 ns before, 344 to 357 after, about a tenth. The sum of every
  answer was the same before and after.
  Not taken: Box3D's shape, a search direction worked after the solve from
  the simplex it left, as `convex/d3` has it. Box2D's solvers return the
  direction, and keeping that leaves each line beside its source. Nor the
  scaling at `normalize`'s callers in the time of impact, with
  `b2Normalize` as in the source: every direction the 2D code normalises
  is a length, and one routine that has no size cannot be called wrongly.
  Accepted limits: coordinates so small that their differences are below
  the smallest normal `f32` lose digits before the kernel reads them, as
  in D-135. `planar::manifold`, a port of Box2D's `manifold.c` and not the
  kernel, still compares lengths with `FLT_EPSILON` and squares them at
  the pair's size: bodies under about a millionth of a unit across can be
  given a neighbouring feature's normal, and bodies beyond about `1e19`
  units are not answered (#1013).
  Rationale: as D-135. A 2D map or space game in metres passes `2.6e6` at
  a few thousand kilometres, and the answer there was a missed cast.
- **D-139** Decision, 2026-12-05 (#1002): a box whose step-up sets it down
  beside the face that stopped it, having climbed nothing, takes no step
  there and moves on across the face, as a ball or a capsule moves on
  across an edge (physics.md 17, D-104). A box's step must gain
  `skin * 65 / 64` more than `block_epsilon` along the requested
  direction, the most a plain move keeps from a face (physics.md 19: a
  box pair keeps the skin, a pair met through the kernel up to a
  sixty-fourth more); one that gains less moves on, still lifted, two
  skins against the normals of what stands in its way (D-104's move on, a
  box having no radius) and settles again, and is kept by D-104's test
  with that gap. A convex body takes the box's rule. It amends D-104,
  under which only a round body moved on and a box moved the requested
  distance only.
  Before. The plain move stops within a skin of a riser. A lifted move
  that ended short of its face (by rounding, when the move reaches exactly
  to it, or by creeping) set the box down in that gap on the floor it left,
  which gained up to a skin, more than `block_epsilon`, and was kept:
  `stepped` with nothing climbed, the box nearer the riser than the skin,
  and `stepped` again on the next step. Measured at 60 steps a second with
  a skin of 0.01, over 108 walks of a box up five stairs 0.25 high (0, 30
  and 60 degrees, 0.1 to 4 a second, six starts each): 6 reported more
  than five steps, 10 false reports in all. A box stopped a skin short and
  then creeping at 0.25, 0.1 or 0.5 of a skin a step reported two steps for
  one riser, at skins of 0.01, 0.02 and 0.005; and one creeping at 0.00005
  a step, under `block_epsilon`, never climbed.
  Now. All 108 walks report five steps, each onto the next stair, and
  every creeping box climbs once, in the step its move first reaches the
  face. 341 of the 540 climbs moved on: every climb by a walk of under a
  skin a step, and at an angle more, as the gain is measured along the
  walk and the gap across the face.
  Frozen values: every digest in `tests/sgl-physics/tests/parity.rs`
  stands, on native and `wasm32`: the seeded box walks take no step the
  rule changes. It is still the breaking change D-96 describes: a box
  with a step height ends such a step two skins further across the face
  than under 0.14, and the steps after it differ.
  Not taken: keeping the move and not calling it a step, which needs the
  same test to tell a climb from a move into the gap, still rests the box
  inside the skin, and leaves a box creeping at under `block_epsilon` a
  step where it is; counting only steps that end higher or on another
  floor, which refuses a sill crossed to the same height (D-104) and takes
  a body that rested lower than its skin to have risen; and asking the
  world how far the box stands from the face, a query more on every
  step-up for a distance the skin already bounds.
  Cost: a box's step-up is up to five slides where it was three, as a
  round body's is, the two more only when the requested move leaves it no
  step: beside a tall wall, each step it presses against it.
  Accepted limits: a climb by a move that gains no more than that gap
  lands two skins further across the face than it asked, where the lifted
  move alone might have landed it on the step; a tread under about two skins deep
  before a taller face may not be climbed by a box that starts nearer its
  riser than the skin; and nothing sizes a move on for a convex body whose
  lowest point trails its leading face, as a radius does for a round one.
  Rationale: one rule for every body. A lifted move that does not carry
  the body past the face is not a step, and the face is crossed along its
  own normal by what the skin needs.
- **D-140** Decision, 2026-12-05 (#1011): a body inside the contact band
  of a round or convex pair meets the collider at `t = 0` only when its
  motion goes into the normal between them by more than a
  hundred-thousandth of its length, or by as much as the gap between
  them; any other motion meets nothing (physics.md 19). It says of the
  kernel's band what physics.md 16 already said of a slide's own faces
  and 22 of a surface's triangle, with the same share, and the two
  sweeps now read it from one routine (`sweep::goes_into`). It ends the
  limit D-137 accepted.
  Before. A move stops only where the shapes would touch, so it can end
  inside the band (0.78 mm at a skin of 0.01) of a collider it did not
  meet. There the kernel answered a contact at `t = 0` for any motion
  whose dot product with the normal was negative. A slide turned its
  motion along the face, rounding left a unit or so in the last place of
  it along the normal, and when that pointed in the face was met again
  on every pass: the slide applied nothing, and the next step was the
  same step. Measured at 60 steps a second with a skin of 0.01: of 200
  walks each of a capsule of radius 0.5 up five stairs, 2, 1, 4 and 2
  stopped for good on a stair's nose at rises of 0.15, 0.2, 0.25 and 0.3;
  of single slides from inside the band of a level floor and of ramps of
  10 to 35 degrees, 102 of 6,900 in 3D and 144 of 10,224 in 2D applied
  nothing; a ball and a capsule walking a 35 degree ramp 800 across
  each stood still for 3,300 of 108,000 steps from a start inside the
  band and about 1,500 from a skin away; and `move_and_collide` stopped the
  issue's motion along a step's nose, 2.3e-10 of it into the nose, at
  `t = 0`.
  Now. None of those walks, slides or steps stops, and none ends inside
  the collider: the plane between two convex shapes stays between them
  while the body moves less than their gap toward it, which is why the
  rule also asks that the motion close the gap, so a long motion along a
  face is not let into it by its share (a hundred-thousandth of 100 is a
  millimetre). A motion plainly into the face is met at `t = 0` as
  before.
  Frozen values: every digest in `tests/sgl-physics/tests/parity.rs`
  stands, on native and `wasm32`: the seeded walks take no step the rule
  changes. It is still the breaking change D-96 describes: a step from
  inside a band that applied nothing now moves, and the steps after it
  differ.
  Sources. None of the engines read stops a body for a motion along a
  shape it starts beside. Box2D's mover cast passes every shape it meets at fraction 0
  (`b2World_CastMover`, "Ignore overlapping shapes") and PhysX's
  character sweep passes a hit at distance 0 or hands it to overlap
  recovery (`CollideGeoms`); both keep the body out with a separate
  solve, which `slide` does not have, so the contact at `t = 0` stays
  here for a motion into the face. Jolt's `CharacterVirtual` gives no
  time of impact to a contact approached at under `1e-6`, or entered by
  under `1e-4`, and Bullet's `btGjkConvexCast` none to a motion that
  approaches the normal by no more than its allowed penetration: bounds
  on the approach, as here, in fixed lengths. Here the bound is a share
  of the motion's length and the pair's own gap, as the kernel reads a
  pair alike at any size (D-135, D-138).
  Not taken: keeping the turned motion out of the face in the slide,
  lifting it by its part into the normal and eight units in the last
  place of its length. It freed the same walks, but `move_and_collide`
  still stopped the issue's motion, as would a game's own slide, and it
  changes where every sliding body goes, a box on a ramp included: the
  digests of the box walks and of the round walks moved. Nor both: with
  the band's rule the slide needs nothing more. Nor the share alone,
  with no gap: a motion of 200 with five millionths of it into a face
  half a millimetre away would enter it. Nor a fixed length in place of
  the share, which is wrong at some size of world.
  Cost: one normalisation of the motion, a square root, for a motion
  from inside a band that goes into the normal by less than the gap;
  every other sweep is as before.
  Accepted limits: a body in a band may close some of its gap by
  motions that each go less than that share into the face, never all of
  it. A motion turned from nearly straight into a wall keeps so little
  of its length that rounding can be more than that share of it: the
  slide meets the wall once more and turns what is left again, which
  takes one of its passes (four in 3D, three in 2D). And a body that
  overlaps a ramp or a round collider is still stopped by a rounding's
  worth of its slide along the way out, a box included, since "never
  deeper" allows no share (#1014).
  Rationale: one meaning of "into a face" for every sweep. What a slide
  turns along a face is not motion into it, whichever sweep reads the
  face next.
- **D-141** Decision, 2026-12-05 (#1012): a slide takes a motion that
  falls and is pushed across `up` into a face tilted toward `up` that is
  not a floor (a slope too steep to stand on, or a step's nose a round
  body meets on its curve) in two parts: the push is stopped as a wall
  stops it, keeping only its part level along the face, and the fall is
  projected onto the face. A body that rests on a floor when it meets
  such a face meets that floor at once too, and the floor takes the fall.
  The velocity's clip follows the same rules (physics.md 16, 17). It ends
  the limit D-137 accepted that a body in the air pushed at such a face
  hangs.
  Before. The slide projected the whole motion onto the face, and where
  that gained height (`push * (normal · up) > fall * |normal across up|`,
  any push over `0.33 * tan(slope)` a second at 60 steps a second and
  gravity 20) `without_climb` took the height back and moved the result
  back onto the face along its level direction: nothing in 2D, the part
  along the face in 3D. The fall went with the climb, the velocity lost it
  alike, and each step started again from one step of gravity. A body in
  the air pushed at such a face hung where it met it, `floor: None`, as
  long as the push lasted.
  Now. The push's part (`reject(motion, up)`) gives exactly what
  `without_climb` gave a level push, the push less its part along the
  face's normal across `up`; the fall's part (`up * (motion · up)`) is
  projected onto the face, `f * (up − (normal · up) normal)`. The two are
  orthogonal, and neither is longer than its part, so the motion never
  grows. A body pressed to such a face in the air comes down it whatever
  the push: with the push across reset every step by the game, its speed
  down builds as `sin² · (v + g dt)` a step. A motion that is not
  falling, or not pushed into the face, is projected whole as before, so
  a fall alone (a step-up's settle) slides down the face, and a push away
  from it keeps its whole length; the split there would add the fall's
  part into the face to a motion already leaving it, and a body sliding
  down a slope gathered speed beyond free fall
  (`a_body_sliding_down_a_steep_slope_is_never_faster_than_free_fall`).
  The floor that holds a fall. Taken apart alone, the fall of a body
  resting at the slope's foot slid it down the slope's face and out a
  little each step whenever its move met the slope before the floor,
  which a move whose fall is longer than the skin does: the body pushed
  at the foot of a 2 in 1 slope in `ramps.rs` moved 0.02 out and back
  every step. So where the push goes into such a face the slide looks
  `2 * skin / normal_threshold` along `-up` past any face that is not a
  floor (`Rule::Floor`, D-137's probe) for a floor the body rests on,
  within twice `skin` along that floor's normal (physics.md 13). Found,
  the push is stopped, the fall is dropped, and the floor is met there
  and then: recorded in the contacts, its rule turning what the face
  left, and kept in the faces the step met, where the velocity's clip
  finds it. Recording it matters: a box that came down to 0.018 above
  the ground beside a 50 degree slope, its fall dropped but no floor
  reported, hovered there with `floor: None`. The clip drops the fall at
  such a face when any face the step met is a floor. A pure fall does
  not look: a step-up's settle that met the slope a little above the
  ground otherwise stood the body on the slope as a step.
  Measured headless at 60 steps a second, gravity 20, skin 0.01, at
  slopes of 50, 63 and 85 degrees: a box, two capsules and a ball, each
  started in the air 0.05 short of the slope and pushed into it at 0.25,
  1, 4 and 10 a second (and in 3D at 0, 30 and 60 degrees across it). Of
  48 walks in 2D, 36 never reached the ground in four seconds before and
  7 more reached it later than the slowest descent the rule allows; of
  144 in 3D, 97 and 25. Now every one is on the ground within that bound
  and then comes to rest at the slope's foot (moving on only along it, in
  3D, by the push's part along it). #1012's box and capsule, which hung
  at x = 1.9268744 and 2.0342762, stand at the foot after 46 and 38
  steps.
  Sources. Jolt's `CharacterVirtual` (`DetermineConstraints`,
  jrouwe/JoltPhysics 864a3d0) gives a contact with a slope too steep to
  stand on a second plane, its normal the contact's across `up`, and its
  solver lets a plane stop only a velocity that approaches it: a push at
  the slope meets that vertical plane and a fall slides on the slope's
  own, which is the split here. Godot's `CharacterBody3D`
  (`_move_and_slide_grounded`, godotengine/godot 099c7c9) with
  `floor_block_on_wall` cancels the motion of a body that was on the
  floor and, for one in the air, "allow[s] sliding when the body falls",
  taking the motion slid along the wall when it still goes down. Quake's
  and Source's `ClipVelocity` project the whole motion onto any face, so
  a push climbs a steep one as far as gravity lets it.
  Unreal's `HandleSlopeBoosting`, read for practice and not ported,
  keeps a deflection from rising above the motion and makes the rest
  level along the face, which is the rule this decision changes. Godot
  keeps a grounded body still at the foot by its floor state, and Jolt
  solves the floor's contact together with the slope's; a slide meets
  faces one at a time and keeps no floor state, so it looks.
  Frozen values: the 2D and 3D round slide walks and the 2D round mover
  walk of `tests/sgl-physics/tests/parity.rs` are refrozen, the same on
  native and `wasm32`; the 3D round mover walk and every box walk keep
  their digests. It is a breaking change as D-96 says: a falling body at
  such a face ends its steps elsewhere, and a body resting on a floor
  there reports that floor.
  Not taken: the issue's split alone, without the floor (the bob above);
  dropping the fall without recording the floor (the hover above);
  projecting the whole motion whenever the result still goes down, as
  before and as Godot does for a body in the air, which lets a push that
  cannot climb slow the fall; and keeping the fall's whole speed in the
  velocity, as Godot's velocity does, which outruns free fall over the
  height lost.
  Cost: one short sweep against floors alone, on a pass whose motion
  falls and is pushed into such a face; every other pass is as before.
  Accepted limits: a body resting within twice the skin of a floor beside
  such a face stays where it is, up to that far above the floor, until
  the snap or a later move closes the gap; and a walking body's floor
  rule keeps no fall in the velocity, so a body that slides down such a
  face and lands in one step keeps none of the slide's speed outward.
  Rationale: the two guarantees the spec states, a push that gains no
  height and a fall that slides down, hold at once when each is kept to
  the part of the motion it is about.
- **D-142** Decision, 2026-12-05 (#1014): a slide lifts its turn along
  the way out of a collider the body overlaps out of that face by what
  rounding left of it going in, until it goes no deeper in exact
  arithmetic (physics.md 13, 19). The overlap's rule is unchanged: it
  still meets any motion into the way out, however little. It ends the
  limit D-140 accepted that a body overlapping a ramp or a round
  collider is stopped by a rounding's worth of its slide.
  Before. A body inside a cut box or a round or convex collider meets
  every motion into the way out at `t = 0` (`CutBox::embedded`,
  `kernel::embedded`). The slide turned the motion along that face, and
  rounding left a few units in the last place of it along the normal,
  into it as often as out; the next pass, from the same place, met that
  again, turned it again and applied nothing, every pass and every step.
  Now. The query tells the slide when the contact is an overlap's way
  out (`Met::inside`). The slide's turn is then nudged out of the face
  on the axis the normal is largest along, by doubling steps from a unit
  in the last place of the motion's largest component, until its dot
  product with the normal, as `f32` sums it, is at least `2ε` times the
  sum of the products' sizes, more than that sum can round by
  (`slide::leaving`). At most 12 nudges, 4,095 such units together; a
  turn they do not lift is handed on as it is, and the sweep stops it
  where it stands, as before. A turn already out of the face, and every
  turn after a contact that is not an overlap's, is untouched, so a body
  within the contact band keeps D-140's rule and its bits.
  Measured headless, `skin` 0.01, `snap_distance` 0.1, `normal_threshold`
  0.7, on #1014's table (a ball of radius 0.3 and a box of half-extents
  0.3, 0.1 mm and 1 mm into ramps of 10, 20 and 35 degrees, slid by
  `(cos h, -1/3, sin h) / 60` at 360 headings): before, at either depth,
  0, 6 and 12 of the ball's slides into the plane and 2, 6 and 8 of the
  box's applied nothing, and at a ball of radius 8 none, 2 and 8 to 14;
  now none, each keeps its run across `up`, and none goes into its way
  out in exact arithmetic. One to four nudges lift nearly every turn,
  eight the hardest in the crate's tests; none reached the cap. A body
  walked 90 steps along a ramp it overlaps leaves it by about 1.4e-9 a
  step, a rounding's worth.
  Frozen values: no digest in `tests/sgl-physics/tests/parity.rs` moved,
  on native and `wasm32`.
  Sources. Godot's `move_and_slide` frees an overlapping body before it
  moves, as `move_and_slide` here does (17); `slide` never pushes out
  (13), so it keeps the rule itself.
  Not taken: a share of the motion's length passed by the overlap's rule,
  as the contact band passes one (D-140), which lets a body in by that
  share each step; passing a motion whose part in is under the rounding
  of the body's position, which the overlap's rule cannot measure (it
  reads the target relative to the body) and which a body sliding for
  long would still sink by; removing the part in once, exactly, on the
  normal's largest axis, which the issue offered: the removal's own
  rounding leaves the sign to chance again, and the nudges settle it;
  and lifting every turn, which D-140 did not take, as it moves every
  walk and the band rule already passes those turns.
  Cost: on a pass that met an overlap's way out, one dot product and the
  sum of its products' sizes, and one to a few nudges when the turn goes
  in; every other pass is as before.
  Accepted limits: `move_and_collide` turns nothing, so a motion a game
  turns along such a face itself is still blocked when rounding leaves
  any of it going in. A turn that kept under about a two-thousandth of
  the motion it came from may not be lifted, and is turned again on the
  next pass. A body whose cores overlap a round or convex collider's
  reads its way out from its motion (physics.md 19), so a lifted turn
  may meet another way out on the next pass.
  Rationale: "never deeper" is a guarantee, so the slide, which makes the
  turn, makes it go no deeper, rather than the overlap's rule allowing a
  little deeper.
- **D-143** Decision, 2026-12-05 (#1005): an SDR window or canvas presents
  SGL3D through its non-sRGB 8-bit format (`Bgra8Unorm` or `Rgba8Unorm`),
  native as in the browser, and an 8-bit texture a game shows or captures
  is likewise non-sRGB, so the tone map's final pass writes the exact sRGB
  encoding and its dither (D-117) and the stored codes are the shader's.
  An `*Srgb` surface or texture is still accepted and its attachment
  encodes, but Apple M-series attachments round linear input to steps of
  about 1/4096 before encoding (#1005's probe on an M5), about 0.8 of a
  code in the dark toe, so the
  deepest shadows band there however the shader dithers. Measured on an
  Apple M5 by
  `a_non_srgb_surface_presents_the_dark_toe_dithered_to_its_exact_codes`
  (a 256-column ramp over codes 0.3 to 6.6, the mean over columns of each
  column's mean error against the exact sRGB codes): `Bgra8Unorm` 0.011 of
  a code, `Bgra8UnormSrgb` with the same dither 0.197, undithered
  rounding 0.264. An sgl-2d HUD loses nothing: SGL3D renders into the
  canvas's `SCENE_FORMAT` (`Rgba8Unorm`, encoded by the shader), and the
  blit to an sRGB swapchain decodes each code and the attachment
  re-encodes it to the same code, all 256 of them on the M5.
  Sources. Godot b130438 picks `B8G8R8A8_UNORM` or `R8G8B8A8_UNORM` in
  `SRGB_NONLINEAR` for an SDR swapchain
  (`drivers/vulkan/rendering_device_driver_vulkan.cpp`,
  `_determine_swap_chain_format`) and encodes and debands in its tone map
  and final blit (`effects/tonemap.glsl`, `blit.glsl`); Filament ef1a133
  encodes in its colour grading and takes an sRGB swapchain only on the
  opt-in `SwapChain::CONFIG_SRGB_COLORSPACE`. Bevy 9d12036 presents
  through sRGB formats and dithers before the attachment's encoding, the
  path that bands here.
  Not taken: rendering through a non-sRGB view of an sRGB swapchain
  (`view_formats`), which needs the game to create its view in the format
  SGL3D chose and an API to say which, for the same stored codes the
  non-sRGB surface gives with none, and which the browser, whose canvases
  are non-sRGB, has no use for; refusing `*Srgb` outputs, which every
  backend encodes correctly within its precision, and which a game may need
  for its own linear-blended passes; and dithering coarser for Apple's
  steps, which a non-sRGB output does not need.
  Cost: none; the same pass writes either format.
  Rationale: one presentation path on every platform, the one the
  engines SGL3D follows take, whose stored codes the shader decides.
- **D-144** Owner direction, 2026-12-05 (#1016, #1017, #1018): render hot
  paths across SGL (`sgl-3d`, `sgl-post-fx`, `sgl-2d`, `sgl-webgpu`) perform
  zero steady-state per-frame allocations — neither SGL-side CPU heap
  allocations (`Vec`, `HashMap`, `String`/`format!`, `Box`, `Arc`,
  `slice::sort_by` merge scratch) nor GPU resource creations (`create_buffer`,
  `create_texture`, `create_texture_view`, `create_bind_group`, or redundant
  `create_command_encoder` calls). Codified as **AR-14** in
  [SGL3D architecture](sgl3d-architecture.md) and requirement 6 in
  [architecture](architecture.md) / requirement 4 in
  [rendering](rendering.md). Reuse struct-owned scratch buffers (`.clear()`),
  fixed-size stack arrays, `sort_unstable_by` with deterministic tie-breaks,
  and cached bind groups sized for ping-pong parity; grow only at high-water
  marks or cold transitions (init, resize, feature toggle, scene edits), and
  always drop replaced `TextureView` handles on resize or feature disable so
  pooling never holds idle VRAM (#1007). Rationale: steady-state per-frame
  allocations hurt frame pacing on both high-refresh native and WASM/WebGPU
  (allocator churn and JS/GPU handle GC pressure) and are almost always
  avoidable with simple reuse.
- **D-145** Decision, 2026-12-05 (#939): a ray-traced
  shadow texel casts its rays from each of its 2×2 block's pixels of its
  surface in turn, one a frame over four, and the upsample places texels
  at their blocks' centres (S-37).
  Before. Each half-resolution texel cast every frame's rays from the one
  pixel it stands for (`traced_block_choice`, #794), so a hard shadow was
  sampled at half resolution: a diagonal edge stair-stepped in 2-pixel
  blocks and a shadow thinner than a block broke into dashes. The
  upsample weighed texels as if each stood at pixel 2q.
  Now. The texel keeps the pixel it stands for as its record (linear
  depth, shading normal and the index the denoiser reads its motion
  through), so the denoiser compares and reprojects the same thing every
  frame. Its rays leave, by the frame count modulo 4, that pixel, then
  the one diagonal to it, beside it in x, beside it in y (XOR 0, 3, 1,
  2 of its index, `TRACED_BLOCK_TURN`); where that pixel is not a
  receiver within the upsample's same-surface distance (0.4995 m), the
  first that is of those beside it in x, beside it in y and diagonal,
  else the pixel it stands for. One, two or four such pixels share the
  frames evenly; three take one twice. The history averages the turn, so
  a texel holds its block's mean, which stands at the block's centre:
  the upsample takes pixel p from texels (p + 1) / 2 − 1 and the next at
  3/4 and 1/4 for an even p, 1/4 and 3/4 for an odd one. A restart
  (count 0) casts from the pixel each texel stands for, so a cut's frame
  matches a fresh renderer's.
  Measured headless (`a_thin_diagonal_shadow_settles_on_its_full_resolution_edge`,
  128×128, a plate 0.09 m wide, 60° to the rows, settled over 40 frames,
  hard sun and hard point light, each row's shadow centroid against the
  analytic edge from 8×8 subsamples a pixel): before, the weakest row
  held 0.36–0.42 of the median row's darkness and the worst row's
  centroid stood up to 1.03 px off; now the weakest holds 0.74–0.95, the
  spread about the mean is 0.06–0.18 px, under the 0.29 px of
  full-resolution point sampling, the worst 0.16–0.37 px still and the
  mean within 0.11 px, perspective and orthographic. Panning at 0.2 px a
  frame keeps the spread (0.17 px) and the rows (0.79–0.83), and the mean
  lags the pan by 0.7–1 px, as before the change (#1015). Still and
  settled, a pixel's mask moves by at most 36 of 255 in a frame, at the
  thin shadow's edges.
  Sources. Kajiya turns the pixel its half-resolution passes take over a
  block's four by the frame's index (EmbarkStudios/kajiya 9fdec0f
  `frame_constants.hlsl` `hi_px_subpixels`, MIT/Apache-2.0), read for
  the practice, no code taken; Wicked traces one point a block and its
  upsample takes the fractions kept here.
  Not taken: Kajiya's turn whatever surface each pixel holds, which gives
  a thin feature's texel the surface behind it (undoing #794) and feeds
  the denoiser's depth test a surface it does not hold; moving the
  record with the turn, which changes the depth, normal and motion the
  denoiser compares and reprojects a texel by every frame; a turn by the frame count
  modulo the number of same-surface pixels, which is not periodic over a
  view's mix of blocks; and a phase free of the stage's count, under
  which a cut's frame differs from a fresh renderer's.
  Cost: up to four more depth and material loads a texel to find the
  frame's pixel; the rays and the denoiser are unchanged.
  Accepted limits: a hard edge crossing a block flickers by the
  history's blend of each ray, a few hundredths of the step and up to
  0.15 at a thin shadow; a surface holding three of a block's pixels
  weighs one twice; a slot restarted alone mid-turn starts from another
  pixel; the upsample's search for a pixel no tap represents still
  measures its tent from the pixel each texel stands for; the pan lag is
  #1015's.
  Rationale: the same rays and denoiser, spread over the block across
  frames, resolve the shadow at full resolution where the scene is still,
  at no cost in history.
- **D-146** Decision, 2026-12-05 (#940): the ray-traced
  shadow denoiser's passes run without WGSL's zero-initialisation of
  workgroup memory; a word of the slot table lets go of its targets once
  it has held no light for 120 frames; its moments are kept a layer a
  moment; and the stage's frames make no bind group and fill the slot
  lights without allocating once warm (AR-14).
  Before. Each word holding a light cost about 1.7 ms at High and 1.4 ms
  at Low (D-101) and kept 96 bytes a tracing texel (about 50 MB at
  1920×1080) until the view was resized. Timed a word at a time on
  `torches-1024`, a filter pass that returned at once still took 0.45 ms,
  and a word whose tiles were all cleared 1.55 ms: the cost was the
  zero-initialisation naga emits for the filter's 7 KB and the
  classification's 3.8 KB of workgroup memory in each of their 8 100
  groups, not the filtering. The moments' pair held four layers, a slot
  each, of which the fourth channel was unused. The trace's group bound the
  half of the depth pair the frame wrote, in a single cached slot, so it
  was made again every frame, and the frame's slot lights were collected
  into a new `Vec`.
  Now. The classification and filter programs write every workgroup
  variable before reading it (their atomics are stored 0 before use, the
  shared input, depth, normals, quad and neighbourhood arrays filled
  whole before a barrier), so their pipelines are created with
  `zero_initialize_workgroup_memory` off; the trace, whose tile atomics
  rely on it, keeps it. A word that holds no light for
  `denoise::IDLE_FRAMES` (120) frames, counting frames the stage does not
  run, drops its metadata, history and moments pairs and word uniform with
  every chain's groups that bind them; a light that takes one of its
  slots again is a newcomer, whose restart bit keeps it from reading
  anything (S-8). The moments are three layers, mean, variance and count,
  a slot a channel: the same half floats as before, 80 bytes a texel. The
  depth pair is one texture of two layers, which the trace writes at
  `TracedParams::current`, so its group binds the same view every frame;
  the slot lights refill storage the stage lends each frame.
  Measured natively on Metal on an Apple M5 at 1920×1080, streaming
  example, 300 frames, median GPU frame time, the old and new builds
  interleaved twice: `torches-1024` (four words) 18.46 → 13.13 ms at High
  and 16.70 → 13.18 ms at Low; `walk` 12.16 → 9.86 ms at High. Pass groups
  on the M5 attribute adjacent dispatches unreliably, so the frame is the
  measure; timed a word at a time, a word's classification and filters
  take about 0.4 and 0.12 ms at High, against 0.45 and 1.38 ms. The last
  frame of each run is byte-identical before and after, at both
  qualities, and every existing oracle test of the stage passes unchanged.
  Low's frame time is now within the noise of High's on both routes.
  Memory at 1920×1080, four words: 199 → 166 MB while they hold lights,
  and nothing for a word 120 frames after its last light leaves.
  Not taken: an explicit list of the tiles a word's lights reach, with
  indirect dispatch. AMD's classification already clears every tile whose
  region no light of the word reaches (its bits are all 0) and its filter
  passes then return at the tile's metadata; with zero-initialisation
  off, a word whose tiles are all cleared takes 0.21 ms (0.075
  classification, 0.14 for three filter passes, which still write the
  cleared values the neighbouring tiles and the next frame read), the most
  such a list could save. Narrower moments (8-bit counts or means), which
  change the result; and releasing the stage's own targets while it does
  not run, which the opaque stage's cached shadow-mask group would keep
  alive regardless (#1019, since taken: the stage lets go of them after
  the same 120 frames without running, and the opaque stage's groups let
  go of the mask in any frame that does not take it).
  Cost: none measured; the one-lane shape stores and loads three texels
  of moments where it took one.
  Rationale: the denoiser's cost now follows the tiles it filters, and its
  memory the words a scene uses.
- **D-147** Decision, 2026-12-05 (#1015): the ray-traced shadow
  denoiser's tile classification reads each lane's previous moments where
  it reads the history, their mean and spread by Catmull-Rom and their
  count bilinearly (S-38).
  Before. AMD's classification, through Wicked's callback, loaded the
  moments at the texel the reprojected point falls in. Under any motion of
  less than half a tracing texel a frame (a pixel at the render size) that
  is the texel itself, so the moments stood still on the screen while the
  history moved with the image, and the variance the edge-stopping filters
  weigh neighbours by trailed the pan: a settled shadow lagged a slowly
  panning camera by about a pixel. The lag was there with the temporal
  blend turned off, and went with the moments read where the history is.
  Now. The mean and the spread (sum of squared deviations over the count,
  within [0, 1/4] for samples of 0 and 1) are read by Catmull-Rom over the
  twelve texels about the point, the 4×4 less its corners, renormalised,
  each clamped to its bound; the count bilinearly from the four about it,
  never ringing across the jump between a cleared tile's count of 1 and
  an accumulated one's thousands; the sum of squared deviations is their
  product. A still view, or a whole-texel move, reads the texel the point
  falls on, as before.
  Measured headless (`a_thin_diagonal_shadow_settles_on_its_full_resolution_edge`
  and the same scene panned at other rates, 128×128, hard sun and hard
  point light, each row's shadow centroid against the analytic strip):
  panning 0.2 px a frame each way, the mean error went from +0.96 and
  −1.06 px (sun) and +0.70 and −0.98 px (point light) to −0.02 and −0.07,
  and −0.03 and −0.16 px, the lag between the two pans from 1.01 and
  0.84 px to 0.02 and 0.06 px; at 0.1 and 0.4 px a frame each way, the
  mean error over frames 16 to 47, +0.23 and +1.10 px (sun) before, is
  within 0.12 px. Still views are unchanged to the third decimal.
  Sources. SVGF reprojects its moments with its colour through a bilinear
  footprint (Schied et al. 2017); temporal antialiasing reads its history
  by Catmull-Rom against bilinear's blur, its corner taps dropped
  (Jimenez, "Filmic SMAA", SIGGRAPH 2016); read for the practice, no code
  taken.
  Not taken: bilinear moments, which followed the pan but, a frame's step
  of a small fraction spreading what they carry to one side, put the
  shadow up to 0.66 px ahead at 0.05 px a frame and 0.47 px at 0.2;
  pooling the four texels' moments as Welford accumulators, or reading
  normalised moments bilinearly, which did no better; a shorter moments
  window (a count held at 8), which ended the lead but changes the
  variance AMD's filters see in every still view; and a Catmull-Rom read
  of the history, which its clamp (S-20) already holds and which measured
  no better.
  Cost: twelve texels of three layers a pixel where AMD loads one; measured
  natively on Metal on an Apple M5 at 1920×1080 (`streaming`, 180 frames,
  median): `torches-1024` (four words) 1.460 → 1.472 ms tile classification
  and 13.024 → 13.014 ms GPU frame; `walk` 0.569 → 0.569 ms and 9.838 →
  9.798 ms (within run-to-run noise).
  Accepted limits: at a twentieth of a pixel a frame the strip still
  stands up to 0.26 px ahead; the moments' Catmull-Rom read carries a
  disoccluded neighbour's moments a texel further than a bilinear one,
  as the history's bilinear read carries its value.
  Rationale: the moments describe the history they sit beside, so they
  move with it.
- **D-148** Decision, 2026-12-05 (#1020), amending D-19 and D-22 under D-76
  and RD-3: `Antialiasing::Fsr2` and `FsrVersion` are removed, leaving
  `Antialiasing::Fsr3` (AMD FSR 3.1 upscaling) as SGL3D's sole FSR upscaler.
  FSR3 runs on every native and WebGPU target with 6+ storage textures per
  stage, uses ~40% less VRAM than FSR2 (96 vs 158 MB native/tier2; 154 vs
  258 MB core WebGPU), and avoids FSR2's narrow 1σ Native AA clamp and
  exposure-lock breaks. Keeping two overlapping AMD FSR versions doubled the
  API, failure-cache, doc, and test surface for a deprecated predecessor.
- **D-149** Decision, 2026-12-05 (#1021): shadow-map and contact-shadow
  filtering are decoupled from TAA and FSR3 and are strictly frame-independent
  (superseding `S-35` in `specs/sgl3d-history.md`). `ShadowFilter::Temporal`
  and `FRAME_TEMPORAL_SHADOW_FILTER` are removed: `ShadowQuality::High`
  without `SoftShadows` always uses static Castaño '13 9-tap Gaussian PCF.
  `ShadowFilter::Soft` (PCSS) replaces the per-frame rotated 8-tap spiral with
  a compile-time-bounded 16-tap Vogel disc rotated by static spatial IGN in
  both blocker search and PCF filter, matching analytic circular-disc penumbra
  visibility within `< 0.06` with exact `max_delta == 0.0` across 16 advancing
  frames. Contact shadows drop per-frame `blur` IGN dither and add
  deterministic converging-wave deduplication (`superseded_by_next_ray`) that
  eliminates a ~24%-pixel `textureStore` race (`94/255 → 0/255` stationary
  mask flicker).
- **D-150** Decision, 2026-12-05 (#1022), amending D-133: base, layered, and
  clearcoat normal maps sample at neutral `0.0` mip bias instead of negative
  temporal `view.mip_bias` (`-0.5` TAA, `-1.0..-2.58` FSR3), and raster PBR
  adds per-lobe Toksvig mip-length normal variance (`2 * scale² * max(0.994 -
  len, 0) / len`, capped at `0.5`, measured before `normal_scale` with a
  `0.994` floor covering worst-case 8-bit UNORM unit-normal quantization
  `0.994031`) plus per-lobe screen-derivative `pbr_kernel_roughness` (base
  normal for base lobe, clearcoat normal for coat lobe). Verified against a
  64×64 `f64` supersampled GGX oracle (100–363× RMS reduction vs unfiltered)
  and GPU scenarios (minified glossy normal-map stationary temporal std `0.21%`
  under TAA, `0.37%` under FSR3; `0.0000` cross-lobe clearcoat bleed).
- **D-151** Decision, 2026-12-05 (#1023): `sgl-post-fx` TAA and `sgl-3d`
  `Antialiasing::Taa` modernize their resolve with jitter-aware 4-term
  Blackman-Harris (`r = 1.0`) current-frame reconstruction at `offset - J_px`,
  enable `YCOCG_COLOR_SPACE` and jitter-centered `GAUSSIAN_WEIGHTING` with
  Filament's `0.002` chroma minimum box half-width and post-YCoCg RGB gamut
  clamp, replace Godot's height-shrinking `1188/height` variance gamma with
  resolution-independent `mix(1.25, 0.75, speed)`, keeps Filament's `0.10`
  resting variance-box strength alongside a contrast-gated `0.50` outer 3×3
  RGB hull clamp (zero effect on stationary edges, silhouettes and speculars;
  clears vacated flat pixels behind departing surfaces), and deletes SGL3D's
  bespoke 63-pixel `TAA motion reach` pass (`stages/antialiasing/reach.rs`,
  `T-23`, saving 3 compute passes per frame) and `sgl-post-fx`'s
  `NeighborhoodMotion`. Verified with signed X/Y linear-ramp reconstruction,
  71× Nyquist suppression on sub-pixel edges, improved strips (`6.84× → 7.90×`)
  and outlines (`4.72× → 6.15×`) coverage RMSE, improved resting silhouettes
  (`std_dev` `0.00686 → 0.00628`), stable minified glossy speculars (`0.27%`
  rel std), and all fast-departure tests clearing to the binary16 floor
  without `motion_reach`.
- **D-152** Decision, 2026-12-05 (#1024): upstream temporal denoisers fix
  stationary jitter and variance under raster jitter: (1) ray-traced shadows
  (`FFX_DNSR_Shadows_IsDisoccluded`) and reflections (`temporal_reprojection`)
  align previous-depth lookups by `jitter_delta` with plane-exact bilinear
  depth over continuous receivers while keeping stable unjittered radiance and
  history grids (`D-115`, `#939`, `#1015`), raising jittered sloped-receiver
  RT shadow history retention from `8.2%` to `94.6%` (`+0.000 px` panning lag)
  and eliminating `317 → 0` failed reflection texels; (2) zero-texture 64×64
  Hilbert-R2 + permuted 2D Sobol sampling replaces `hash33` white noise in RT
  soft shadows (`-41.5%` temporal variance) and world reflections (`-63.1%`
  temporal variance, `0.10%` bias vs 256-spp CPU GGX reference); (3) AO and
  SSIL raise `MAX_HISTORY` from `16` to `32` (`-75%` AO stationary variance to
  `0.593/255`, `-30%..-57%` SSIL region RMS, `< 2.3%` post-removal residual
  after 4 frames).
- **D-153** Decision, 2026-12-05 (#1029): screen-space indirect light
  composes same-frame inside the opaque stage's two-pass form, selects
  bounce-source mips by radial step width with a perspective-correct
  centroid, suppresses HDR fireflies in the first filter pass, and resets
  its fast history on SI-7 rejection.
  Before. Three defects left moving scenes ghosted and floors speckled
  with bright circular dots. (1) Under D-65/SI-2, screen-space indirect
  light ran after opaque lighting and the next frame's fused or lighting
  pass reprojected the previous frame's kept result per fragment. Every
  pixel uncovered by a moving character, limb or weapon failed
  `screen_indirect_similar` against the foreground mesh that hid it last
  frame and fell back to `coverage = 0, light = 0` (SI-4), jumping to 100%
  unoccluded ambient light and stamping a bright cutout silhouette of the
  moving foreground onto the background. (2) Sparse fine-mip sampling
  (`log2(offset) - 3.3`) of unclamped HDR lit colour (`MAX_RGB9E5 = 65408`)
  combined with a mean-guided 3-pass à-trous filter (which does not
  edge-stop against a single tap's own outlier value) spread isolated
  single-texel HDR hits into ~15–25 px glowing circular dots across floors,
  and `merge_sources` snapped high-contrast emitter positions to a single
  corner child. (3) In SI-7 (`temporal`), rejecting stale history reset
  `kept_moments.slow` to the new surroundings mean but left
  `kept_moments.fast` half-way at the old value (unlike AO-11), causing
  the chart to re-trigger on subsequent constant frames and pin `count` at
  1 for 8+ frames after a lighting step.
  Now. (1) While `Settings::screen_space_indirect` is on, the opaque stage
  uses its existing two-pass form (`effective.fused` requires
  `screen_indirect.is_none()`, removing the fused+SSIL pipeline variant):
  G-buffer → traced/contact shadows → depth pyramid & ambient occlusion →
  screen-space indirect light → opaque lighting (which reads this frame's
  `kept[current]` bilaterally in current view space at the fragment's
  current position, zero receiver reprojection) → `capture_radiance`,
  which packs this frame's full-size lit colour (`rgb9e5`) and `f32` view
  depth into a parity-paired `Rg32Uint` target for the next frame's
  `prefilter_sources` and `gather` to reproject through `motion` (rejected
  across a 5% relative view-depth mismatch or off screen). (2) `gather`
  selects source mip `clamp(log2(max(step_width, 1.0)) - 1.0, 0, 4)` so
  sparse steps read area-averaged bounce sources while thin occluders stay
  resolved; `merge_sources` computes the perspective-correct (`1/z`)
  luminance-weighted centroid of bright children (`light >= 0.5 * brightest`),
  keeping sloped planes exact; and `filter_near` clamps each tap's
  luminance (preserving chromaticity, leaving `history_out` unbiased) to
  `other.mean.x + 2.0 * other.deviation.x` before the 3-pass wavelet runs.
  (3) `temporal` resets `fast = mix(fast, wide_mean, rejected)` on SI-7
  rejection, matching AO-11.
  Measured headless:
  - `a_disoccluded_surface_keeps_its_ambient_coverage_with_no_bright_silhouette`
    (256×192, moving foreground blade uncovering occluded floor strip):
    mean error vs standing reference dropped from `+0.1440` (`+0.95×` of
    the wall's occlusion drop; `dyn 0.3072` vs `ref 0.1632`, unoccluded
    `0.3141`) and p95 error `0.1902` (`1.26×` drop) to mean error `-0.0007`
    (`-0.01×` drop; `dyn 0.1825` vs `ref 0.1831`) and p95 error `0.0063`
    (`0.05×` drop).
  - `a_flashing_hdr_emitter_produces_no_bright_dots_on_the_floor` (256×192,
    radiance `[120, 90, 0]` box flashing above diffuse floor, narrow
    equidistant annulus): flash-frame `max/median` dropped from `3.01`
    (with XeGTAO mip offset) to `1.51` (frame 21), `1.60` (frame 22) and
    `1.54` (frame 39 settled).
  - `a_bright_small_emitter_produces_no_firefly_dots_on_the_floor`
    (128×96, 0.1 m radiance-64 patch at 5 m radius): at Low, flash
    `peak/oracle` dropped from `3.06` to `0.92`, settled `peak/oracle`
    from `3.61` to `2.33`, and per-texel settled flicker RMS from `0.258`
    to `0.114` (High: `0.184` → `0.075`) with energy share `0.677` / `0.673`.
  - `a_change_reset_does_not_retrigger_on_the_next_frame`: counts after a
    bright wall turns off went from `[(19, 16.0), (20, 1.0), (21, 1.0), …,
    (27, 1.0)]` to `[(19, 16.0), (20, 1.0), (21, 2.0), (22, 3.0), (23, 4.0),
    (24, 5.0), (25, 6.0), (26, 7.0), (27, 8.0)]`.
  Sources. Godot 4 SSIL (`render_forward_clustered.cpp` / `ssil.glsl`),
  Wicked Engine SSGI (`wiRenderPath3D.cpp` / `ssgiCS.hlsl`) and CDRIN
  SSRT3 (`SSRTCS.compute`) all gather against the current frame's depth
  prepass using last frame's colour and compose indirect light into the
  same frame's lighting pass; `ambient_occlusion/temporal.wgsl` (AO-11)
  already resets its fast history on rejection; read for the practice, no
  code taken.
  Not taken: reprojecting SSIL in post/completion (completion has no
  diffuse albedo to separate indirect diffuse from specular/emissive);
  3×3 rank-order Winsorization in `filter_near` (clipped 23.5% of
  legitimate small-emitter energy at radius 1 m and raised first-frame MAE
  from `0.0312` to `0.0358`); coarser `step_width` offset `0.5` (collapsed
  thin dark post coverage in `a_history_lets_go_of_an_occluder_that_left`
  from `0.119` to `0.037`).
  Cost: takes the opaque stage's two-pass form while SSIL runs (matching
  occlusion culling, traced shadows and contact shadows), adds one
  full-size `capture_radiance` compute dispatch and a parity pair of
  full-size `Rg32Uint` targets (+16 bytes per render pixel, ~49 bytes/pixel
  total while on; freed when off), and drops the fused+SSIL pipeline
  variant.
  Accepted limits: bounce radiance from newly lit or newly revealed
  emitters still lags by one frame because it reads the previous frame's
  captured lit colour; SI-7's fast history (`rate = 0.5`) still takes 1–2
  frames to clear a vacated band behind a walking occluder.
  Rationale: same-frame composition over the two-pass G-buffer is the
  standard engine design that eliminates disocclusion silhouette ghosting
  at its root without inventing heuristics, while step-width mip selection,
  perspective-correct centroids, unbiased first-pass firefly clamping and
  the AO-11 fast-history reset remove the remaining dot and step-change
  artefacts.
- **D-154 — Retain both Crystal and Velvet SSR and eliminate Crystal's stationary jitter under TAA/FSR3 (#1028, 2026-12-05).**
  Context: The 2026-12-05 audit (#1028) questioned whether
  `ReflectionMethod::Crystal` (`sgl-post-fx`) should be removed under D-76 /
  RD-3 because of overlap with `ReflectionMethod::Velvet` and historical
  stationary floor flicker notes (DFX-25), or fixed cleanly.
  Decision: **Keep both `ReflectionMethod::Crystal` and
  `ReflectionMethod::Velvet` permanently** (reaffirming D-17; future audits
  must not re-propose removing either method), and fix Crystal's three
  remaining stationary jitter defects in `sgl-post-fx` (`DFX-68`):
  (1) `SSR_Reprojection.wgsl` adds shared `PreviousDepthDisocclusion`
  (jitter-aligned `PrevPos + (Prev.f2Jitter - Curr.f2Jitter) * NdcToPixels`
  with nearest + plane-exact bilinear perspective device depth, matching
  D-152) and `PreviousSourceDepthDisocclusion` (2×2 bilinear footprint +
  plane-exact bilinear depth for `SourceHistoryWeight` so sub-pixel jitter
  across a stationary reflected silhouette does not falsely zero
  `SourceWeight`), replacing uncompensated `vec2<i32>` depth loads in
  `ComputeReprojection` and `SourceHistoryWeight`;
  (2) `SSR_ComputeSpatialReconstruction.wgsl` holds the Bayer 4×4 spatial
  kernel rotation static (`frame = 0u`, matching D-149) when rays follow the
  deterministic mirror peak (`GGXImportanceSampleBias >= 1.0`, DFX-20);
  (3) `ScreenSpaceReflection::execute` skips dispatching
  `ComputeBlueNoiseTexture` when `ggx_importance_sample_bias >= 1.0`.
  DFX-29's denoiser-tile pass is retained (measured ~2× denoiser speedup on
  Apple M5, `1.62 → 0.66 ms`).
  Visual rationale (owner judgment): Crystal delivers noticeably crisper,
  sharper mirror and glossy reflections than Velvet's softer cone-blurred
  mip chain, whereas Velvet reaches rougher surfaces (up to 0.7 perceptual
  roughness) with distance-widened roughness blur; both approaches serve
  distinct game aesthetics and performance profiles.
  Measured headless (`crystal_stationary_floor_stability_and_departure_under_taa_jitter`,
  192×128 grazing metal floor reflecting three bright pillars, pre-TAA
  `DiagnosticTarget::Composite` over 16 Halton phases):
  - Unjittered glossy (`r = 0.12`, 16 frames): max luminance delta dropped
    from `0.133614` to `0.000000` (exact temporal invariance).
  - TAA jittered mirror (`r = 0.00`, 1336 floor pixels): interior temporal
    RMS dropped from `0.170116` to `0.011848` (`-93.0%`, whole reflective
    floor `0.018136`) and max adjacent-frame step from `2.325968` to
    `0.116256` (`-95.0%`), while hiding the pillars clears the floor from
    `2.5001` to `0.1153` in 2 frames.
  - TAA jittered glossy (`r = 0.12`, 1508 floor pixels): interior temporal
    RMS dropped from `0.052236` to `0.017732` (`-66.1%`, whole reflective
    floor `0.022456`) and max step from `0.623341` to `0.272760`, clearing
    from `1.9795` to `0.1152` in 2 frames after departure.
- **D-155 — Replace 36-load RT shadow moments loop with normalized-spread Jimenez 5-tap hardware Catmull-Rom + 3-load still fast path (#1026, 2026-12-05).**
  Context: D-147 (`S-38`) replaced AMD's single-texel moments load with a
  manual 4×4 nested loop dropping 4 corners (36 `textureLoad`s + 12 `s / count`
  divisions per active pixel, even on still frames) because moments layer 1
  stored unnormalized `s = spread * count`.
  Decision: Store normalized `spread = select(clamp(s / count, 0, 0.25), 0, count <= 0)`
  in `Rgba16Float` layer 1 (`FFX_DNSR_Shadows_WriteMoments`), add one
  persistent linear clamp sampler to `Denoiser` (binding 14, core WebGPU),
  and replace the 36-load loop with:
  (1) an exact 3-`textureLoad` fast path when `all(f == vec2(0.0))` (every
  still pixel and exact integer shift — 12× fewer fetches), and
  (2) Jimenez's standard 5-tap hardware-bilinear Catmull-Rom
  (`BicubicFilterNoCorners`, matching NRD SIGMA and TAA) on mean and spread
  plus 1-tap hardware bilinear on count (11 hardware fetches, 0 divisions,
  0 loops — 3.3× fewer fetches on panning frames, algebraically identical to
  the cornerless 4×4 Catmull-Rom kernel while keeping full 11-bit fp16
  precision for `spread`).
  Also fixed a latent layer-indexing bug in
  `changing_shadow_coverage_keeps_variance_bounded` (`tests/history.rs`),
  which had been reading pre-D-146 channels from layer 0 (always zero)
  instead of layers 1 and 2.
  Alternatives tested headless and rejected (128×128 thin diagonal strip,
  `±0.2 px/frame`, after D-152 jittered depth alignment):
  - Plain 3-tap hardware bilinear: failed the `< 0.1 px` lag oracle
    (`-0.265 px` sun / `-0.379 px` point upwind lead, TAA `+0.2 px/f` offset
    `-0.352 px`) due to O(h²) bilinear diffusion.
  - 2-layer Bernoulli `spread = m * (1 - m)` with 5-tap Catmull-Rom on `m`:
    failed the `< 0.1 px` lag oracle (`-0.278 px` sun / `-0.231 px` point
    upwind lead, TAA `+0.2 px/f` offset `-0.366 px`) because interpolating
    `m` across sharp hard-shadow edges injects spatial-gradient variance on
    the leading side.
  Measured headless with Jimenez 5-tap hardware Catmull-Rom:
  - `a_thin_diagonal_shadow_tracks_still_and_panning_under_taa_jitter`:
    `+0.014 px` panning lag (`+0.2 px/f` offset `-0.051 px`, `-0.2 px/f`
    `-0.079 px`, worst `0.427 px` vs `0.441 px` before).
  - `soft_shadow_sampling_is_unbiased_and_low_variance`: `temporal_rms = 0.01123`
    (vs `0.01122` before), `spatial_rms = 0.15835` (vs `0.15857` before).
  - `subpixel_moments_fetch_tracks_diagonal_strip_across_pan_speeds`
    (`0.1` and `0.4 px/f`): lag `< 0.12 px` at both speeds.
- **D-156 — Simplify AO anti-lag to packed `R32Uint` fast-vs-main history (32 B/px) and retain SSIL `SI-7` (#1027, 2026-12-05).**
  Context: Audit #1027 evaluated replacing SGL3D's custom EWMA control charts in
  AO (`AO-11`, `temporal.wgsl`) and SSIL (`SI-7`, `screen_indirect.wgsl`) with
  simpler standard NRD ReBLUR fast-history anti-lag.
  Decision:
  1. **Ambient occlusion (`AO-11`):** Drop the redundant `slow` channel and
     compare the 8-neighbor `fast` history (`FAST_RATE = 0.5`) directly against
     the main accumulated visibility (`accumulated.x`, ReBLUR-style), packing
     `(fast: 11b, deviation: 10b, count: 11b)` into a single `R32Uint` target
     instead of `Rgba16Float`. Retain the slope-removed 3×3 neighborhood
     variance (`about` with planar slope subtraction). This cuts AO's stage
     target footprint from **40 B/px to 32 B/px (-20% VRAM, -25% temporal
     history bandwidth; saves 16.6 MB at 1080p and 66 MB at 4K)**.
  2. **Screen-space indirect light (`SI-7`):** Retain the unbiased 10×10
     block-pooled Poisson-deviance anti-lag (`5×5` blocks of `2×2` texels)
     unchanged, and fix stale `16 → 32` history-cap prose across the AO/SSIL
     docs and specs.
  Alternatives tested headless and rejected:
  - **AO pure per-pixel temporal variance** (`(curr - ref)²`, dropping the
    3×3 slope-removed variance): failed the 16-frame noise-retention oracles
    (`122/957` synthetic pixels and `479/14577` XeGTAO pixels falsely reset vs
    the `0.27%` `3σ` tail bound) because a 2-DOF Student-t variance estimate
    at frame 3 has heavy false-positive tails.
  - **SSIL 5×5 local ReBLUR fast-history anti-lag** (dropping the 10×10
    `2×2` block reduction and `Moments.w`): failed 4/22 SSIL unit tests
    (`a_history_lets_go_of_an_occluder_that_left` left `0.0223` residual vs
    `0.0027` baseline on Low 1-slice `0.037`-coverage occluder departure;
    `stationary_ssil_has_low_variance_and_fast_post_removal_convergence`
    failed departure; `a_change_reset_does_not_retrigger_on_the_next_frame`
    double-reset `3.15 → 2.52`;
    `a_bright_small_emitter_produces_no_firefly_dots_on_the_floor` spiked to
    `2.12x` over the `2.0x` bound). Furthermore, ReBLUR-style value clamping
    would bias sparse small emitters (`0.1 m @ rad 64`) toward zero.
  Measured headless with packed `R32Uint` AO anti-lag (`31/31` AO tests,
  `22/22` SSIL tests):
  - `the_accumulation_keeps_its_visibility_once`: `bytes_per_pixel = 32` (was `40`).
  - `stationary_ao_has_low_temporal_variance_and_fast_departure`: stationary
    Low temporal RMS `0.002326 (0.593/255)` vs `0.002324 (0.593/255)` baseline,
    1-frame departure reset after 40-frame warmup.
  - `a_still_scenes_own_noise_keeps_its_history`: `31/14577` (`0.21%` < `0.27%`).
  - `a_still_floor_follows_a_box_that_came_or_went`: residual `0.055` left /
    `0.029` came (`< 0.25`).
  - `sloped_occlusion_gradient_keeps_history_and_resets_without_slow_channel`:
    zero false resets on `1/255` nudge across a `6x + 2y` gradient and exact
    1-frame reset on `+40/255` departure.
- **D-157 — Remove stood-state geometry pipeline from `scene::footprints` and keep minimal `stands`-only mark (#1025, 2026-12-05).**
  Context: Audit #1025 evaluated whether `scene::footprints` (`M-23`) was still
  needed after D-151 (`#1023`) added jitter-aware Blackman-Harris
  reconstruction, YCoCg variance clipping, and the outer RGB hull clamp to
  TAA.
  Decision: **Delete the entire stood-state (`Stood`) pipeline** and keep only
  the minimal live-instance `stands`-only mark (`Vec<(Stand, bool)>` drawn
  with one `Always` render pipeline over `scene.scene_group`).
  Removed machinery:
  - `Stood`, `FootprintMesh`, `Records` GPU buffer and second group-1 bind
    group (`scene/footprints.rs`), along with its per-frame `Vec<ObjectUniform>`
    allocation and `queue.write_buffer` in `begin_frame` (AR-14).
  - Deferred `SceneRays::free` (`Footprints::retiring`, `Models::retire`,
    `InstanceDeformation::into_words` / `shown` / `shown_bounds`); removed
    models and deforming instances now free their scene-source words
    immediately.
  - `Instance.captured.{drawn, rendered}`, `Drawn`, `Instance::uncaptured`,
    and `Instance::captured` snapshot bookkeeping (`scene/instances.rs`).
  - `scene/origin.rs` footprint translation hooks (`moves_finitely`,
    `move_origin`).
  - `view::footprints::FootprintList::stood` and the second `GreaterEqual`
    render pipeline in `stages::transparent::footprints`.
  Empirical GPU evidence (headless, TAA + FSR3):
  1. **Departures (`Stood`) are obsolete:** Disabling `scene::footprints`
     completely passes all **8/8 Case 9** tests
     (`appearance_and_departure_at_rest_resolve_within_the_hold`,
     `a_static_instance_moved_at_rest_resolves_within_the_hold`,
     `a_model_swap_at_rest_resolves_within_the_hold`,
     `material_edits_at_rest_resolve_within_the_hold`) under both TAA (0–7
     frames via D-151 clipping + depth disocclusion) and FSR3 (0–5 frames).
     Removals and hidings now create zero footprints and bind no temporal
     masks when no other writer is active.
  2. **Identical-depth in-place shading edits (`Stands`) remain irreducible:**
     Measured on `Scene::set_instance_material_override` at rest (`Δd = 0`):
     - Flat 1-frame hit flash (`0.5 → 2.0 → 0.5`): without `stands`, TAA
       dropped to `f0 = 1.092` (45% swallowed) and `recover_f1 = 0.709`; with
       `stands`, both TAA and FSR3 hit exact `2.000` / `0.500`.
     - Equal-luminance hue swap (`R: 0.50 → 0.05`): without `stands`, TAA
       lagged (`f0 = 0.2069`, 6 frames to settle); with `stands`, both TAA and
       FSR3 hit exact `0.0500` on frame 0.
     - High-contrast striped card tint (`1.0 → 0.5`): without `stands`,
       `local_span` suppresses the outer hull clamp and TAA left `0.1221` max
       error after `HOLD`; with `stands`, max error dropped `3.6×` to `0.0342`
       (guarded by `material_override_flash_and_tint_resolve_at_rest`).
  Accepted limit: removing an instance at sub-threshold depth separation
  (`Δd < 0.001`) directly in front of a high-contrast patterned wall now
  relies on neighborhood/hull clipping and shading-change disocclusion rather
  than a stood-state mask.
- **D-158 — Remove screen-space indirect light (SSIL) and commit to world-space dynamic GI (DDGI) + XeGTAO (2026-12-06).**
  Context: Re-evaluated `Settings::screen_space_indirect` (`ScreenSpaceIndirect`,
  `FrameInput::screen_space_indirect_radius`, `stages/opaque/screen_indirect*`)
  under **D-76** after real-game playtesting and SGL's own Bistro/Sponza
  captures (`bistro-daylight.json`, `BISTRO.md`). Even after D-153 moved
  composition same-frame, SSIL forced the opaque stage into its two-pass form,
  cost ~3.5–4.2 ms/frame plus lighting-pass overhead, added view-dependent
  occlusion shadows behind foreground objects (such as held weapons) and
  darkening/flicker under camera motion, and produced no reliable visual win
  over world-space DDGI (`Settings::dynamic_gi`) paired with XeGTAO
  (`Settings::ambient_occlusion`, which already supplies GTAO diffuse
  multi-bounce occlusion under D-110).
  Decision: **Remove SSIL completely** (settings, frame input, opaque pass,
  group-3 bind layouts and camera geometry shader variants, tests, and the
  `CDRIN SSRT3` upstream notice; superseding D-65, D-103, and D-153).
  Owner direction on GI: SGL will **not** maintain a screen-space GI
  alternative to DDGI. Indirect diffuse illumination investment is focused on
  **world-space dynamic GI (`DDGI`, using hardware ray tracing when available)**
  so that dynamic GI handles scene-wide bounce cleanly and even baked lighting
  becomes obsolete, with XeGTAO handling local contact occlusion.
- **D-159 — TAA fragment resolve optimization via `textureGather`, unrolled statistics, and exact fast paths (RD-2, #1030, 2026-12-06).**
  Context: `sgl-post-fx` `TemporalAntiAliasing` (`TAA_ComputeTemporalAccumulation.wgsl`) took `3.043–3.066 ms` at 1920×1080 on Apple M5 Metal because of redundant scalar `textureLoad`s across depth/responsive/color neighborhoods, transcendental Blackman-Harris/Gaussian loops, and by-value `CameraAttribs` copies. A compute + LDS prototype regressed to `2.19 ms` because adding `TextureUsages::STORAGE_BINDING` to `Rgba16Float` MRT targets disables Apple Silicon TBDR lossless framebuffer compression.
  Decision: Keep the fragment pass, gather 3×3 depth and responsive masks via 4× `textureGather`, add exact single-load `IsStill` history and consistent `AdaptiveDisocclusion` fast paths, unroll 3×3 color statistics with Chebyshev 1-`cos` Blackman-Harris and 3-`exp` separable Gaussian weights, and eliminate `CameraAttribs` by-value copies.
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release, uncontended): `3.043 ms → 0.833 ms` (**3.65× faster**; `3.066 → 0.835 ms` standalone = 3.67×); pixel diff vs baseline `mean = 0.00034` LSB, `max = 2/255`.
- **D-160 — Ray-traced shadows denoiser lane specialization, packed tile classification, and upsample/trace optimization (RD-2, #1032, 2026-12-06).**
  Context: `stages::shadows::traced` took `6.776 ms` under `--max-quality` (where AO overlapped concurrently with filter/upsample under D-146) and `4.253 ms` isolated (`ambient_occlusion: Off`: `rays 2.740`, `tile classification 0.687`, `filter 0.391`, `upsample 0.435`).
  Decision: Specialize single-light (`traced_denoise_lanes_one.wgsl`) vs 4-light (`traced_denoise_lanes_four.wgsl`) denoiser pipelines, tighten `traced_trace.wgsl` register usage and early-outs, optimize `ffx_denoiser_shadows_tileclassification.wgsl` and `ffx_denoiser_shadows_filter.wgsl` with packed reads and uniform-tile skips, and accelerate `traced_upsample.wgsl`. An experimental `scene_rays_hardware.wgsl` change starting shadow rays with `first_hit = false` regressed `rays` from `2.120 → 2.694 ms` (losing `RAY_FLAG_TERMINATE_ON_FIRST_HIT` early-outs on foliage/back-faces) and was rejected.
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release): `--max-quality` total `6.776 ms → 2.823 ms` (**2.40× faster**); isolated (`ambient_occlusion: Off`) `4.253 ms → 2.518–2.806 ms` (**1.69×** total, denoiser+upsample `1.513 → 0.588 ms` = **2.57×**); pixel diff `mean = 0.0003/255`. Remaining `~1.9–2.1 ms` in `rays` is Apple M5 hardware TLAS traversal ceiling.
- **D-161 — Ambient occlusion algebraic horizon integration, lockstep packed-pair checkerboard, and fused LDS denoise+temporal pass (RD-2, #1033, 2026-12-06).**
  Context: Isolated XeGTAO + temporal (`stages::opaque::ambient_occlusion`) took `2.163 / 2.718 / 5.175 ms` (Medium / High / Ultra) at 1080p on Apple M5 Metal due to per-slice `acos`/trig, scalar integer mip loads, full-rate tracing across all quality tiers, and separate denoise and temporal passes.
  Decision: Replace per-slice trigonometry with algebraic `horizon_f` integration and IEEE-754 exponent `depth_mip`, bind a non-filtering point/clamp depth sampler with batched per-slice fetches, run lockstep packed-pair checkerboard tracing on Medium/High/Ultra (targets ≥ 16×16) paired with a fused LDS-tiled `denoise + temporal` pass (`working.wgsl` + `resolve_from_working`), pack history depth+chart into `Rg32Uint` (cutting production AO target footprint from 32 to 28 bytes/pixel), and add a stationary single-tap fast path.
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release, isolated): Medium `2.163 → 1.173 ms` (**1.84×** integrated; `2.00×–2.30×` interleaved standalone), High `2.718 → 1.313 ms` (**2.07×**; `2.29×–2.54×` interleaved), Ultra `5.175 → 2.020 ms` (**2.56×**; `2.63×–2.73×` interleaved); image parity `mean = 0.19–0.26/255`.
- **D-162 — Soft shadows (PCSS) dual-ring hardware PCF pre-check and hoisted invariants (RD-2, #1034, 2026-12-06).**
  Context: Enabling `Settings::soft_shadows` added `+3.005–3.093 ms` to `opaque lighting` at 1080p on Bistro because every fragment ran the full 16-tap blocker search + 16-tap Vogel filter even deep inside uniformly lit or uniformly shadowed regions.
  Decision: Add a dual-ring hardware 2×2 PCF pre-check (`shadow_soft_precheck`, up to 9 taps) with uniform-lit/uniform-shadow early-out and a `blocker >= 0.5 * receiver` perspective local-light guard, short-circuit orthographic cascades where `search <= fixed`, early-out when `camera_contact_shadow == 0`, and hoist `textureDimensions`, Vogel rotation, and orthogonal receiver plane slope outside inner loops.
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release, `--split --no-gi`): PCSS opaque-lighting delta `+3.005–3.093 ms → +1.144 ms` (**2.63×–2.70× faster**); pixel diff vs baseline `mean = 0.0088/255`, `p99 = 0.0`.
- **D-163 — Zero-copy 16 m spatial-cluster hardware-indexed directional shadow cascades and plain caster specialization (RD-2, #1035, 2026-12-06).**
  Context: Directional shadow cascades 0..3 took `3.099–3.197 ms` on Bistro (`street`, 2048² High) because triangulated glTF meshes do not match `SECTION_PAIRED` (0% on Bistro), invoking `caster.wgsl` 3× per triangle via non-indexed vertex pulling with zero post-transform vertex cache reuse. Prototyping per-frame GPU index compaction cut cascades to `1.85 ms` but added `+1.87 ms` to `cull` copying ~18M `u32` indices per frame (net regression, confirming `#192`).
  Decision: For scenes within bounded capture-visible instances (`<= 64`, `<= 8192` static cluster groups), `GpuList::indexed` (`view/draw_list/gpu/indexed.rs`) culls static meshes against each cascade's 5 frustum planes using their already-uploaded 16 m `MeshClusters` and draws coalesced index ranges directly via `GeometryPass::CaptureShadow` (sharing one group 2 binding across plain opaque materials, supporting moving/deforming/mirrored/masked/shaded/unclipped casters, with zero steady-state allocations under AR-14); scenes above 64 capture-visible instances retain the GPU-culled indirect path. Combine with `override caster_has_shader` specialization, right-associative `VP * (M * p)` transforms, and 3-float `MaskedCaster` varyings on `DEPTH_CLIP_CONTROL` devices.
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release, every-frame redraw): cascades 0..3 sum `3.099 → 0.975 ms` (**3.18× faster**; `3.197 → 1.004 ms` interleaved; `cull + cascades` `3.515 → 1.488 ms` = **2.36×**), on both moving and static cameras; `street.png` `max abs diff = 1/255`.
- **D-164 — Portable software ray tracing 64-byte quantized 4-wide QBVH4 and inline leaf triangles (RD-2, #1036, 2026-12-06).**
  Context: Portable software BVH traversal (D-122's 8-word escape-link BVH2 with a 512-byte deferred stack) took `2.538 ms` for `world reflection rays` (All, Velvet, SW) and `2.220 ms` for `dynamic GI rays` (Low, SW) on Bistro (2.83M triangles) due to deep binary trees and 4-hop dependent `leaf -> mesh -> indices -> PackedVertex` cache misses.
  Decision: Replace 8-word BVH2 interior nodes with 64-byte cache-line-aligned quantized 4-wide QBVH4 nodes (Ylitie et al. 2017, HPG 2017; MIT-compatible literature) packing 8-bit CPU-verified conservative child AABBs tested in `vec4<f32>` via `unpack4x8unorm` + FMA, store `(v0, e1, e2, mesh, triangle)` inline in model-BVH leaf records, shrink the fixed traversal stack from 512 B to 128 B (`array<u32, 32>`) with an exact escape-link overflow fallback, and hoist per-tap image/vertex reads in `scene_rays.wgsl`. Rejected: storing `t_near` on the traversal stack (192 B regressed +0.02–0.04 ms) and splitting `count <= 4` leaves via SAH (+0.13 ms GI regression).
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release, `hardware_ray_tracing: false`): `world reflection rays` (All, Velvet) `2.538 → 1.123 ms` (**2.26× faster**; **3.00×** pure traversal above the 0.61 ms HW RT floor), `world reflection rays` (All, Crystal) `1.198 → 0.498 ms` (**2.41×**), `dynamic GI rays` (Low) `2.220 → 1.319 ms` isolated (**1.68×** total, **2.45×** pure traversal above the 0.698 ms HW RT floor; remaining ~0.65 ms is post-hit `shade_ray_hit`/BC7 outside BVH traversal); `street.png` `mean abs diff = 0.000286/255`.
- **D-165 — Screen-space contact shadows 256-pixel multi-pixel waves and sliding 16-sample min/max hierarchy (RD-2, #1037, 2026-12-06).**
  Context: `stages::shadows::contact` (Godot b130438 / Bend SSS 64-pixel wave, 1 pixel/thread) took `2.031 ms` (Medium, 127px) and `2.571–2.588 ms` (Long, 191px) at 1080p on Apple M5 Metal due to 3.31×–4.41× overhang depth overfetch and per-pixel scalar marching across non-occluding spans.
  Decision: Widen waves to `WAVE_SIZE = 256` with `@workgroup_size(64, 1, 1)` (4 consecutive pixels/thread), store 128-bit aligned `DepthData4` quads, elide bounds checks on interior rays, filter sky/OOB/superseded pixels and 4-sample hard shadows before the soft march, keep uniform `light.z == 0` depth thresholds, and build an exact sliding 4-quad (16-sample) min/max skip hierarchy (`QuadMM`/`BlockMM`, neutralising `EDGE_SKIP`) for Medium and Long reaches (compiled out on Short). Preserves full render resolution, exact 63/127/191-pixel reaches, the 3-binding core WebGPU layout, AR-12 compile-time loop bounds, and AR-14 zero steady-state allocations.
  Measured (Bistro `street`, 1920×1080, Apple M5 Metal, Release): standalone isolated Medium `2.031 → 0.854 ms` (**2.38×**), Long `2.571 → 1.020 ms` (**2.52×**); integrated net frame-time delta (overlapping with indexed cascades) Medium `+0.301 ms`, Long `+0.773 ms`; pixel-exact (`<= 1/255`) against an independent brute-force scalar CPU Bend/Godot reference oracle across Short, Medium, and Long (`contact-long` `mean = 0.0157/255`, `p99 = 0.0`).
- **D-166 — Cascaded dynamic diffuse GI with continuous hand-over about the origin given (RD-2, #1038, 2026-12-08).**
  Context: A scene held one dynamic GI volume, so a game chose between probes close enough for a room's detail and a volume large enough for its level; and a volume kept about a camera had to be installed on its lattice (within 1e-3 spacings), any other origin restarting every probe.
  Decision: A scene holds up to `DYNAMIC_GI_MAX_CASCADES` (4) volumes, finest first (`Scene::set_dynamic_gi_volumes` and `Scene::dynamic_gi_volumes` replace the one-volume methods, with no shim), in one probe array texture at the binding the one volume's took. A receiver takes each cascade's share of what the finer ones left, so the weights and the fallback sum to one; a cascade a coarser one follows hands over between half a spacing and a spacing and a half inside each face, where the planes a scroll brings in have no share. `set_dynamic_gi_volumes` accepts any origin for an installed lattice, places the probes at the lattice point nearest it and keeps the remainder (within half a spacing on each axis) as the cascade's fade, about which the hand-over band is measured, so a volume that follows a camera scrolls with no step in any receiver's light and a game no longer snaps origins. The cascades share the tier's ray budget (half to the finest, half of the remainder to each coarser one, the last two alike, allocated coarsest to finest with the spare carried), are allocated, traced and blended in three groups of passes so each hit reads every layer as the last frame left it, and pause only together. Rejected: a band fixed to the probes (a spacing's step at each scroll), a budget per cascade (the frame's cost growing with their count) and a pause per cascade (one's hits take the others' light).
  Measured (Apple M5 Metal, Release, `dynamic_gi` example at 480×320, High, medians of 120 frames): one 8×5×8 volume `allocation 0.016 ms`, `rays 0.090 ms`, `blend 0.090 ms`; with an 8³ volume at half its spacing over it `0.051`, `0.195`, `0.176 ms`, the rays within the one budget of 32,768. A closed furnace across two cascades holds the closed form to within 2.8%, as a single volume does, and the stack's light is within `8e-4` of the coarsest volume's alone; one cascade samples within 2 ulp of the single volume it replaces.
- **D-167 — Screen-space radiance probes over the dynamic GI volumes at `DynamicGiQuality::Ultra` (RD-2, #1039, 2026-12-08; refines D-158; superseded by D-169).**
  Context: D-158 left indirect diffuse light to the dynamic GI volumes and XeGTAO. The volumes' probes stand metres apart, so their sample at a pixel cannot follow what changes within a spacing: under an open sky the light at a wall's foot erred by up to 36% of the sky's radiance, a 0.6 m emitter's light on a table fell by a factor 1.5 from 0.2 m to 1 m where the truth falls by 9.8, and XeGTAO, which hides ambient light by screen-space geometry alone, was the only contact term.
  Decision: `DynamicGiQuality::Ultra` is `High`'s volumes and a screen probe stage over them (`stages::screen_probes`, the architecture's *Screen probes*); `Off`, `Low` and `High` are unchanged and no preset selects `Ultra`. The stage ports AMD FidelityFX Brixelizer GI's screen probe passes (FidelityFX SDK 1.1.4, revision c6efa6bf7f2027b3ec94f28578bb5965eabb9e55, `sdk/include/FidelityFX/gpu/brixelizergi/ffx_brixelizergi_main.h`, MIT, Copyright (C) 2024 Advanced Micro Devices, Inc.; `LICENSE-amd-fidelityfx.txt`, `licenses/upstreams.json`), with the scene's ray source for Brixelizer's distance field and the volumes for its brick cache. Every probe ray is a world ray in this phase: no ray marches the depth buffer or reads the last frame's picture. The camera's opaque lighting passes compile with `screen_probes_enabled`, skip the volumes' sample and write the surface's response to the probes' irradiance in the ambient target, the share negated in lit colour's alpha, so no ninth attachment is needed; source completion adds response × light, exactly nothing where the light is none. The probes' light takes the material's occlusion alone and never XeGTAO, which keeps occluding environment and probe specular. Probe captures, reflected views, blended surfaces, orthographic views, the Basic tier and ray hits keep the volumes' sample. The frame's probes trace `SCREEN_PROBE_RAY_BUDGET` = 32,768 rays at most, the volumes' own budget again. Histories and their rejections are SP-1 to SP-5 of the history register.
  Departures from the upstream, each with its reason: (1) a probe's directions are world directions over the whole sphere in Clarberg's equal-area octahedral map, where Brixelizer GI maps the hemisphere about each probe's normal (`FfxBrixelizerGIUVToHemioct`), so probes whose normals differ exchange radiance texel for texel and every texel covers 4π/64; (2) rays trace the ray source and a hit is shaded with direct light, a visibility ray, emission and the volumes' irradiance, where Brixelizer GI marches its distance field and reads its cache's radiance; (3) a probe traces its share of the budget each frame over the texels above its horizon, drawn by the cosine to its normal within a texel, where Brixelizer GI traces a sixteenth of the probes whole by a checkerboard; (4) a traced texel holds its ray whole, where Brixelizer GI blends a quarter of it into the texel's history: probes that stand elsewhere each frame see a near surface under another direction and solid angle, and the blend spread an emitter's light over a tile or more and lost a third of it; (5) kept radiance reaches a new probe's texel by an atomic minimum over the nearest hit point, then one ordered sum of four kept probes, where Brixelizer GI adds into quantised atomic sums that a bright radiance overflows and whose order follows the threads' (D-85); (6) the kept probes are the four of the last frame's lattice about the probe, where Brixelizer GI takes the 3×3 about the best match, and every tile's pixel is the frame's one lattice offset (the R2 sequence) with border tiles, where Brixelizer GI draws each tile's own; (7) a probe's irradiance is a 3×3 map over the normals about its own, its cosine-share sum and the first order of its change with the normal (the vector irradiance), read by one bilinear sample a probe, where Brixelizer GI projects nine spherical harmonics a pixel reads by thirty-six loads and whose projection loop cost a probe more than its rays; (8) no clip of bright rays toward a probe's mean and no clip of a pixel's history toward the frame's value (`FfxBrixelizerGIClipAABB`), each of which darkened what a small bright source lights; a pixel's light is the mean of at most 32 frames, where Brixelizer GI keeps 64; (9) a pixel's history is rejected by depth motion within a threshold widened by the surface's slant, where Brixelizer GI reads a disocclusion mask; (10) a probe shares a pixel's surface from a weight of 0.05 on in the gather too: G-buffer normals are quantised, a face at a right angle to a probe's kept a cosine of 5e-4, and the weights' sum to one lit a prop's side slivers by 0.06–0.23 of an emitter's radiance where the truth is 0.002; (11) a pixel no probe shares a surface with keeps its history or shows the four probes' light by depth, where Brixelizer GI falls back to its world cache; (12) the volumes' self-shadow bias toward a ray hit's viewer reaches the ray's origin at most, for every ray hit: a probe ray's hit within the bias of the probe's own wall tested the volumes' visibility from behind it, and a room behind a wall 0.1 m thick lit its far side's corners by 5e-4 of a lamp's radiance. Not taken: a screen-space march before the world ray (a later phase, where a measurement earns it), Brixelizer GI's spatial filter, and adaptive probes.
  Measured (oracles, Apple M5 Metal, Release; each test names its plausible defect and takes its expectation from a closed form or an f64 integration, `tests/sgl-3d/tests/scenario_screen_probes.rs` and `crates/sgl-3d/src/stages/screen_probes/`): every map texel's solid angle is 4π/64 and the WGSL map is the f64 map within 2e-6 (`equal_area_octahedral_texels_have_equal_solid_angle`, `the_shaders_map_is_the_basis_map`). A furnace of radiance 0.5 reads 0.49951–0.49976 in its first frame, 0.49976–0.5 where each probe has traced 20 of its 35 texels, and 0.49951 accumulated under jitter, one half-float step (`a_furnace_gathers_its_own_radiance`); with XeGTAO on (visibility down to 0.244) the probes' light and the composite differ by exactly 0 from XeGTAO off (`ambient_occlusion_leaves_the_probes_light_alone`). A closed room of albedo 0.5 emitting 0.2 reads 0.3704–0.3706 against the series' [0.381, 0.4], 2.8% under its damped end, which is the volumes' own furnace deficit (D-166) (`a_reflecting_furnace_stays_within_its_series`). Against the wall's form factor E/πL = (1 + d/√(d²+h²))/2, the error by distance from the wall in tiles, as most/mean of L: 0.05–0.5 tiles 0.082/0.035 (the sub-tile crease figure; the volumes alone 0.361/0.303), 0.5–1 0.023/0.015 (0.232/0.178), 1–2 0.023/0.017 (0.119/0.052), 2–4 0.015/0.009 (0.035/0.025) (`a_wall_occludes_a_floor_by_its_form_factor`). Against a 0.6 × 0.5 m emitter's form factor by Lambert's formula: 0.1–1 tiles 0.071/0.0123 (volumes 0.183/0.0407), 1–2 0.014/0.0015 (0.098/0.0140), 2–4 0.0029/0.0006 (0.015/0.0055), 4–6 0.0017/0.0005 (0.009/0.0027); the light's fall from 0.2 m to 1 m is 7.31 where the truth is 9.78 and the volumes give 1.53 (`an_emissive_patch_lights_by_its_form_factor`). Behind a wall 0.1 m thick the probes' light is at most 2.6e-5 of the lamp's radiance and the picture 1.3e-5, the volumes' 1.4e-5 (`a_thin_wall_leaks_nothing`). A block before a lit table reads exactly 0 on its unlit face and the table about it lies 0.0000 outside the truth's range within a tile (`a_foreground_occluder_casts_no_halo`); two walls a depth edge apart take exactly 0 of each other's light (`a_depth_edge_isolates_two_surfaces`); a card no probe stood on in 6 of 16 frames reads its neighbours' light (`a_pixel_without_a_probe_takes_its_neighbours_light`). A slanted jittered receiver holds 32 frames at every pixel and reads 0.49976 of 0.5 (`a_jittered_sloped_receiver_keeps_its_probe_history`). At rest a pixel leaves its mean by at most 0.0036 L with a deviation of 0.0019 L; an emitter removed leaves 9.2% of its light after 74 frames and 1.2e-5 L after 296; one that appears reads 0 before, 91.8% after 74 frames and 100.8% after 296 (`stationary_probes_have_low_variance_and_fast_departure`, `a_light_that_appears_arrives_within_its_history`). Under a pan of 2.5 pixels a frame with a render-origin move, 235,520 pixel-frames hold 32 frames and err by at most 0.014 L, and newly seen pixels err in the mean by −0.012 to +0.007 L (`a_moving_camera_carries_its_probes_light`). Under a block moving 2 pixels a frame its top reads 1.8e-6 L, its sides 0.0035 L (truth at most 0.0021), the 3,156 pixels it uncovers hold at most one frame, the settled table about it lies within 0.0004 L of the truth's range within a tile, and its trail reads −0.020, −0.007 and −0.004 L in the mean by band (`a_moving_object_leaves_no_trail`). After a cut the first frame errs by at most 0.004 L, after a resize 0.082 L, after a view left out of a frame 0; an unfinished frame costs no history (32 frames kept, light moved by at most 0.004 L) (`a_cut_a_resize_and_a_stopped_view_restart_the_probes_history`, `a_frame_left_unfinished_costs_the_probes_no_history`). A frame's rays never pass the budget in the frames that start, continue and cut 1,156 probes, nor under budgets of 3,000 and 100 (`the_frames_probe_rays_never_pass_their_budget`); two renderers hold every target byte for byte over six moving frames, in software and in hardware (`two_renderers_agree`, `two_renderers_agree_tracing_in_hardware`); a render-origin move leaves fewer than a fiftieth of the probes fresh (`an_origin_move_keeps_the_probes_history`). At 1920×1080 the budget leaves a signed bias of −2.8% and −3.1% of the light 0.3–0.5 m and 0.5–0.8 m from the emitter and −1% beyond, and a relative deviation of 4.2%.
  Measured (mutations: each defect was put into the code by hand, the named oracle run and seen to fail, and the code restored): a map that is not equal-area (texel 0 covers 0.184 of 0.196 sr); the shader's fold sign; no mean for untraced texels (0.31–0.38 of 0.5); a hit's light doubled (0.741 against [0.381, 0.4]); shares without the cosine and rays not drawn by it (wall and emitter bands); no clamp of the volumes' bias (thin wall 0.0049); no plane-distance weight (halo face 0.057, depth edge 1.09); a flat depth threshold (the slope holds 1 frame); a history of 63 frames (departure and arrival) and of 2 (deviation 0.041); fresh probes weighing one share (43,488 rays of 32,768); the same share for every probe withheld under a tight budget (1,156 rays of 3,000); the scatter by `atomicStore` (14 bytes differ between renderers); the origin's shift reversed (1,156 of 1,156 probes fresh); history that ignores motion, depth, a cut or an unfinished frame; any weight sharing in the gather (sides 0.232 against 0.002); XeGTAO times the probes' light (composite differs by 0.189); a texture view made each frame (the AR-14 guard). One oracle was withdrawn because a mutation did not fail it.
  Measured (cost: Intel Sponza, 5.7 M triangles, atrium view, Apple M5 Metal, Release, medians of 150 frames; adjacent compute passes' timestamps are unreliable on Metal, so sums are the figures to trust): the five passes sum to 3.24 ms at 1280×720 with hardware rays (rays 2.10, gather 0.80, integration 0.19, projection 0.15, placement 0.00) and 5.00 ms with software QBVH4 rays (rays 3.86); at 1920×1080 5.55 ms with hardware rays (rays 3.07, gather 1.79, integration 0.42, projection 0.27) and 8.51 ms with software rays (rays 6.03). The volumes' own rays stay 0.45 ms (hardware) and 0.78 ms (software). The opaque pass, which no longer samples the volumes at each fragment, falls from 20.32 to 15.16 ms at 1280×720 and from 27.30 to 19.16 ms at 1920×1080, so the sum of every pass is, `High` → `Ultra`: 26.86 → 24.97 ms (720p, hardware), 27.01 → 26.84 ms (720p, software), 36.31 → 33.79 ms (1080p, hardware), 36.42 → 36.94 ms (1080p, software). The plan's estimate was 2–2.7 ms with hardware rays and 3–4 ms with software rays; the passes cost more than that at 1080p, and the frame less only because this scene's overdraw sheds more in the opaque pass, which a scene with little overdraw will not. The rays' cost is traversal and hit shading: replacing the trace's texel-ordering loop by a table changed nothing. Targets: about 33 bytes a render pixel (68 MB at 1920×1080).
  Trade-offs kept: one probe a tile resolves nothing within a tile (the 0.05–0.5 tile band above); a pixel within a tile of a nearer object's outline extrapolates from the probes on its own side, and the pixels a moving object uncovers keep that in their mean for up to 32 frames (#1041); a newly seen pixel's first frames are noisy, since it starts from one frame's gather; a light's change reaches 90% in about 74 frames; a surface thinner than the lattice may hold no probe in some frames; an instance hidden from the camera but present in the ray source still blocks and bounces light, as it does for the volumes; the camera's meshes draw at their base level while the probes run (M-13).
  Refined by D-168 (#1042): the light a hit draws, the tile's side, a fresh probe's rays and the fill of the texels it holds nothing in, the probe filter and the trace's order; departure (3), "no mean for untraced texels", "fresh probes weighing one share" and the cost above describe the stage before it.
- **D-168 — Screen probes: a hit's light drawn by its share, a tile sized to the budget, the volumes' light for untraced texels, a probe-space filter and an even trace order (RD-2, #1042, 2026-12-08; refines D-167; superseded by D-169 except decision (1), the light a hit draws, which the dynamic GI volumes' hits keep).**
  Context: At 2560×1600 and above, in rooms with several lamps, `Ultra` showed a lattice of coloured blobs a tile across on dark walls, in motion and dimly at rest, which a pixel's 32 frames did not average out. Three causes compounded. (1) A probe hit drew one light uniformly and returned it times the lights' count, so where one of N lights gave a hit nearly all its light, N−1 of N rays held almost nothing and one held N times it. (2) The tile was 16 pixels at every render size against one budget of 32,768 rays: 16,524 probes at 2560×1600 took one ray a frame each and 33,154 at 3840×2160 one every second frame, so a texel kept one ray's radiance for 35 to 70 frames, longer than a pixel accumulates. (3) A fresh probe's untraced texels took the mean of the few it had traced, which spread one bright hit over its hemisphere; the frame's rays started `run × rays` along the order, which skipped unevenly when the rays' count changed; and no probe shared radiance with the probes beside it.
  Decision: (1) `probe_hit_light` draws the light by its share of the luminance of the diffuse light each gives the hit unshadowed, by a weighted reservoir over the directional lights and the cluster's with one random number mapped back to [0, 1) after each light (Chao 1982), casts the one visibility ray toward the light drawn and returns its light over its share: unbiased, one shadow ray a hit as before, no sample's luminance above the hit's whole unshadowed light, and exact where one light lights the hit. The dynamic GI volumes' hits take it too, at every quality. (2) A tile's side is the least, from 16 on, whose lattice with its two tiles of margin a side leaves every probe `SCREEN_PROBE_LEAST_RAYS` = 3 rays of the budget (`screen_probes::tile`, `ScreenProbeParams.tile`): 16 to 1920×1080, 20 at 2560×1600, 24 at 3024×1964, 29 at 3840×2160, so every texel is traced again within fourteen frames at every size. (3) A fresh probe traces every texel over its horizon (40 at most) where the budget holds that beside three rays for each kept probe, as Brixelizer GI traces a new probe whole; the trace stores for each probe the light the volumes and the frame's ambient give its surface (`surface_screen_share_light`, what `High` shades there), and the projection gives it to the texels that hold nothing, in the sum and in its change with the normal. (4) A filter pass between the integration and the projection (`filter.wgsl`, timing group `screen probe filter`) gives each texel the mean of its own and the eight probes' about it, by a 3×3 tent times `screen_probe_weight`, into a target only the projection reads; the history keeps the unfiltered radiance. (5) A frame's rays lie evenly over the probe's order, lane `l` of `L` at place `⌊l × count / L⌋` past the first, which starts one place past the last frame's. D-167's rules stand: a traced texel holds its ray whole, no clip of bright rays in the trace, no clip of a pixel's history; D-85 holds (one fixed order of sums, random numbers from the texel and the stage's frame count); no public API, `Settings` field or G-buffer attachment is added.
  Departures from #1042's text, each with its reason: (a) the filter leaves a neighbour's texel out where the probes stand further apart than `SCREEN_PROBE_PARALLAX` of the nearer of the two texels' hit distances, where the issue tests the neighbour's hit alone: with the one-sided test a probe beside an emitter shared its neighbours' misses while they did not share its hit, an appearing emitter's light settled at 0.35 of its truth, and six of D-167's scenario oracles failed (the appearing light, the wall's occlusion, the emissive patch, the moving camera and object, the cut and resize); (b) a texel the probe itself holds nothing in is left empty by the filter and takes the volumes' fill, not its neighbours' radiance, whose near hits the test would have removed; (c) a lane's place is `⌊l × count / L⌋`, where the issue's `l × ⌈count / rays⌉` wraps onto a texel already taken when `count` is not a multiple (4 texels and 3 rays give places 0, 2, 0); (d) a fresh probe is counted 40 rays at most, the most texels any normal traces, so the kept probes are not left short by rays no probe can trace; (e) the truth oracle's per-pixel bounds are asserted at three rays a probe, not one (below).
  Measured (oracles, Apple M5 Metal; each takes its expectation from a closed form, an f64 integration or the production `High` shading, `crates/sgl-3d/src/shading/probe_hit_light_tests.rs` and `crates/sgl-3d/src/stages/screen_probes/`): *Light pick*, 4,096 draws a case through the production function: one lamp among eight, at list places 0, 3 and 7, gives every draw bit for bit the same and within 1e-4 of the closed form; eight lamps' mean is the eight lamps' light within 1.18, 1.07 and 0.20 standard errors by channel, each lamp drawn within 1.47σ of its share's count; four lamps of which one gives nine tenths of the light, among four that give none, 0.28, 0.49, 0.60 and 0.73σ; eight about a box that shadows three of them, one of which casts no shadow, 0.28, 0.46, 0.58 and 0.83σ; no draw's luminance is above 1.000000 of the hit's unshadowed light. *Tile*: the table above at five render sizes. *Retrace*, at the real sizes over 22 frames: at 2560×1600 (tile 20) every texel over the horizon of every probe that kept its history and normal for 16 frames was traced in them, 98.2% of the probes at rest and 96.4% in a pan, the longest wait 14 frames; at 3840×2160 (tile 29) 98.1% and 97.4%, 14 frames; none traced a texel below its horizon. *Fill*: with a budget of 0 every probe's map is within 0 half-float steps of what `High` shades at the probe's point, normal and view (`surface_irradiance`), over 4 frames, at 3,579 probe-frames wholly inside a volume and 1,045 in its fading border, the light ranging 0.33–0.64, and no ray traced; in the projection alone a furnace held in any part of a probe's texels and given as fill is the furnace within one half-float step on 64 normals, and with a fill unlike it a probe holding every texel is the furnace and one holding none the fill. *Filter*, in isolation: a furnace is itself within one step; a ramp across the lattice keeps its slope at the interior; an impulse of 64 spreads to 16, 8 and 4 and sums to 64; two planes at a right angle and a depth edge apart pass exactly 0; an empty texel gives and takes nothing and misses keep their share (0, 0.25, 0.75, 1 across an edge of hits and misses). *Truth*, a black room whose floor panel (albedo 0.8) eight coloured shadow-casting lamps light, the wall's bounce light against an f64 one-bounce quadrature after 64 frames at 512×512, 135,576 pixels: at three rays a probe, the least any render size leaves, the mean is 0.9809 of the truth's, a pixel deviates by 2.79% (rms) and 8.03% at most, chromaticity is off by 0.0026 over the region and 0.0185 a pixel (rms; 0.073 at most), and a tile's period holds 0.07% and 0.08% of the mean along rows and columns (bounds 3%, 3%, 10%, 0.02, 0.02, 2%); at one ray a probe, which no render size comes to since the tile's side keeps three, the mean is 1.0078, chromaticity over the region 0.0142 and the tile's period 0.09% and 0.21% (asserted), and a pixel deviates by 4.82% (rms) and 17.5% at most with chromaticity 0.037 (rms), which #1042's 3%, 10% and 0.02 do not hold and no test asserts: at one ray a texel waits up to 40 frames for its next and the history's reprojection, D-167's, averages the kept texels of four probes each frame, a spread the filter does not undo. The volumes alone (`High`) err on that wall by −3.7% in the mean, 4.7% rms and 11.9% at most. *Motion*, a camera turning five tiles a frame for five frames at one ray a probe: the 68,750 pixels that hold four frames or fewer read 0.9639 of the truth in the mean and 0.659–1.375 of it each (bounds ±5% and 2×). D-167's sixteen scenario oracles pass with their bands unchanged, and `two_renderers_agree` in software and hardware.
  Measured (mutations: each put in by hand, the named oracles run and seen to fail, the code restored): the pick as it was (uniform, times the count) fails all three light oracles, and in the room gives 4.99% rms, 16.1% at most and 0.895 in motion; uniform weights, the visibility ray toward another light than the one drawn, and a draw not mapped back after a light each fail a light oracle; the light returned without its share fails the room's three; consecutive lanes and `SCREEN_PROBE_LEAST_RAYS` = 1 fail the retrace; no ambient in the fill, the fill without the volumes' share and a black fill fail the fill identity, and a black fill reads 0.17 of the truth in motion; the mean of the traced texels in place of the fill gives a newly seen pixel 14.99 times its truth; the fill left out of the tilt or of the level, the fill in place of the held texels and the fill mixed into them fail the projection's oracles; in the filter the neighbour's hit alone in the test, box weights, no surface weight, a divisor of 16, an off-centre footprint and an empty texel taking its neighbours' each fail an oracle; without the filter the room reads 3.04% rms and 0.0216 chromaticity at three rays, so the filter is about a tenth of the noise there.
  Measured (cost, Apple M5 Metal, Release, medians of 150 frames, the sum of every pass since Metal's timestamps between adjacent compute passes are unreliable; before → after): Intel Sponza's atrium, no local light, `Ultra`: 24.84 → 24.81 ms at 1280×720 with hardware rays and 26.83 → 26.95 ms with software rays; 33.87 → 34.58 ms at 1920×1080 with hardware rays and 36.54 → 37.59 ms with software rays. The filter is 0.10 ms at 1280×720 and 0.2 ms at 1920×1080, where its timestamps were kept; the rest at 1920×1080 is rays, most likely those the old split's whole-ray floor of `budget / (4 fresh + kept)` left untraced (the frame's rays stay within the one budget). Sponza with 22 shadowed point lamps, 1280×720: every light that reaches a hit is now shaded there to draw one, so the volumes' rays pass rises from 0.91 to 1.26 ms (software rays) and the frame at `High` is 77.50 → 77.26 ms (hardware) and 78.93 → 79.14 ms (software), within its noise, and at `Ultra` 80.16 → 81.77 ms and 80.01 → 81.88 ms. The filtered radiance and the fill add 2 bytes a render pixel: about 35 in all at a 16-pixel tile.
  Trade-offs kept: a hit's light costs a shading of each light that reaches it, where it cost one; a hit still returns one light's colour, so a pixel's chromaticity is noisier than its luminance (0.0185 rms above); above 1920×1080 the probes stand further apart in pixels, 29 at 3840×2160, the same lattice in the picture as 16 at 1920×1080 nearly; a probe's first frames show the volumes' light where it has no ray yet, with the volumes' own error; the filter shares radiance only between probes on one surface whose hits both lie beyond ten times their distance apart, so it does nothing in a corner or beside a near emitter.
- **D-169 — Retire the screen probes; `Ultra` is cascaded DDGI at 512 rays, sampled once a visible pixel at XeGTAO's bent normal, its hits filtered by ray cones (RD-2, #1043, 2026-12-08; supersedes D-167 and D-168 but D-168 (1)).**
  Context: On `game-fps`'s benchmark slice at 1920×1080, a lava trench of black basalt with thin veins at emission 12 flashed blotches 16–32 pixels across under `Ultra`'s screen probes while the camera moved and boiled at rest, where `High` showed neither. Three causes: the ray source held level 0 of each image alone, so a probe ray whose cone covered square metres point-sampled the veins and one ray in many returned tens of times the mean; the screen probes' share of the one 32,768-ray budget, about three rays a probe a frame, could not average that out within a pixel's 32 frames; and they cost 5.5–8.5 ms and 73 MB a view while reflections, captures and transparent surfaces still saw the volumes (S3D-5). D-167's own measurement showed that most of `Ultra`'s saving over `High` came from not sampling the volumes at each overdrawn fragment.
  Decision: (1) `stages::screen_probes`, its targets, its history entries (SP-1 to SP-5), `DiagnosticTarget::ScreenProbeLight` and `ScreenProbeHistory`, its timing groups, its G-buffer probe share and its Brixelizer GI notice are removed. (2) `DynamicGiQuality::Ultra` is `High`'s cascaded volumes with up to `DDGI_MOST_RAYS` (512) rays a probe and a budget of 65,536 a frame; `Off`, `Low` and `High` are unchanged. A lattice whose ray results at 512 a probe would pass the device's largest 2D texture takes the most it holds (`held_rays`), never fewer than the 256 `fits` admits, so every lattice `High` accepts `Ultra` accepts. (3) Ray cones (Akenine-Möller et al., Ray Tracing Gems ch. 20, 2019): the ray source keeps two mip chains below each image's level 0, sRGB colour filtered in linear light and linear data, by the rule of the texture's own chain (a BC7 image's stored levels serving both; a decoded RGBA8 image's chains copied from its GPU-built texture, through padded staging rows where a level's row is not 256-byte aligned, since wgpu 30 on Metal misplaces some row copies); the image header grows from 3 to 6 words, up to 15 levels. A hit samples at the level of detail its cone's footprint over the binding's UV area gives, filtered by the sampler's mipmap filter; `shade_ray_hit` takes the cone's spread, sqrt(4π / rays) for a dynamic GI probe ray and 0 for a world reflection ray, which samples level 0 exactly as before. (4) Deferred resolve: where a view defers it (`Effective::deferred_gi`: dynamic GI in effect, a volume in the scene, `DisabledLayers::deferred_gi` clear), a lit opaque fragment that no bake, chart or irradiance volume share lights and that is not moving leaves the volumes' sample and the hemisphere fill out of lit colour, writes its diffuse and multiple-scattering response under any coat to the ambient texel and negates its split code; a compute pass after ambient occlusion (`stages::opaque::dynamic_gi`, `dynamic GI resolve`) samples the volumes once a visible such pixel into an `Rgba32Float` target of light and sky visibility (`DiagnosticTarget::DynamicGiLight`), and completion multiplies it by the response, adds it and occludes it as the ambient. `shade_lit` keeps its inline sample for the Basic tier, probe captures, ray hits, transparent and moving surfaces; a planar reflection's view defers as the camera's does, at the plain normal, since it runs no ambient occlusion. The light target is 32-bit because half floats in both the target and the response gave the parity a one-sided bias. (5) Bent normals: XeGTAO computes its bent normal (`XE_GTAO_COMPUTE_BENT_NORMALS`, Jimenez et al. 2016 Algorithm 2), denoised and temporally accumulated beside the visibility in world space, and the stage's output becomes `Rgba32Float`, visibility in x and the bent normal in yzw (0 where none; the stand-in is (1, 0, 0, 0)); the resolve samples the volumes at `normalize(mix(n, bent, 1 − visibility))` (`occlusion_bent_normal`), and completion's occlusion of the result is unchanged.
  Departures from #1043's text, each with its reason: (a) `Ultra`'s 512 rays are clamped per lattice (`held_rays`) rather than fixed, since a lattice that fits at 256 can pass the largest texture at 512; (b) the resolve's light is `Rgba32Float`, not half float, for the parity above; (c) the emitter scenarios judge the light by what DDGI can resolve: in motion, the departure from a static wide view of the same wall points, and against the f64 truth, the lattice's parallax (the truth at the probes' plane against the wall's) as the bound, since a probe lattice cannot hold the light a wall receives from a strip 0.25 m in front of it.
  Measured (oracles, Apple M5 Metal, Release; RED on a2d6646d's `Ultra` screen probes → GREEN): `a_fissured_floor_lights_a_wall_steadily_in_a_pan_and_a_cut`: in the pan the largest departure 0.66–1.27 → 0.048–0.055 and rms 0.078–0.094 → 0.0025–0.0029, at the cut 1.68 / 0.275 → 0.0021 / 0.0002, error against the truth at most 1.16 → 0.099 (parallax 0.25) and rms → 0.026 (parallax 0.081); `a_narrow_strip_lights_a_wall_steadily_in_a_pan_and_a_cut`: departure 1.85–8.14 → 0.048–0.054, rms 0.18–0.23 → ≤ 0.0029, cut 8.74 / 0.605 → 0.0105 / 0.0004, error against the truth at most 6.58 → 0.588 (parallax 0.74), rms 0.151–0.153 (parallax 0.22); 32 still frames (`…lights_a_still_wall_without_boiling`): swing 0.2467 / 0.5884 → 0 / 0, deviation 0.0223 / 0.0386 → 0 / 0. The remaining departure of 0.05 in motion is DDGI's view-direction bias in the volumes' visibility test at the wall's top. *Parity* (`the_deferred_resolve_lights_every_surface_as_its_fragment_would`, ambient occlusion off, metal, coated, unlit and emissive blocks, a partial volume and an irradiance volume): 36,609 of 36,864 channels within 1e-3 of the inline path, the largest 2.04e-3 within the bound of three half-float roundings. *Furnace* (`a_uniform_sky_lights_every_bent_normal_alike`): under a uniform sky the resolved light departs by at most 2.96e-5 over 796 bent pixels. *Bent normal* (`bent_normals_lean_to_the_open_directions`, `the_bent_normal_turns_the_normal_as_far_as_it_is_occluded`): an open plane's least bent·n 0.99915–0.99917 at Medium, High and Ultra and 0.99028 at Low; at a wall-floor corner every bent normal within 0.25 m leans further to the open diagonal than its normal, least margin 0.043. *Cones* (`scene/rays/cone_tests.rs`): every level of a decoded image's colour chain keeps its mean within 1%, the data chain within one code; probe rays reading the fissured floor from 8 m vary 0% coned against 237% at level 0 with the mean within 0.03%; a cone of 0 is bit for bit level 0. Mutations, each seen to fail its oracle: the resolve without the hemisphere fill (parity), the light multiplied by the visibility (furnace, 0.65).
  Measured (cost, Intel Sponza's atrium with `sponza-gi.json`, no local light, Apple M5 Metal, Release, medians of 150 frames after 180, the sum of every pass; a2d6646d → this): 1280×720, `High` 26.84 → 22.85 ms with hardware rays and 26.89 → 22.87 ms with software rays, `Ultra` 24.91 → 23.30 and 26.88 → 22.92 ms; 1920×1080, `High` 36.79 → 30.90 and 36.39 → 30.87 ms, `Ultra` 34.19 → 30.82 and 37.32 → 30.74 ms. The opaque pass falls from 20.4 to 15.3 ms at 1280×720 and from 27.5 to 19.5 ms at 1920×1080, the resolve takes 0.92 and 2.03 ms, ambient occlusion with bent normals 0.70 → 0.81 and 1.60 → 1.82 ms and completion 0.07 and 0.17 ms more; the screen probes' passes, 2.1–2.3 ms here, are gone. This volume settles and pauses, so `Ultra`'s extra rays show in the `dynamic_gi` example, whose boxes keep it tracing: rays and blend 0.195 → 0.330 ms with software rays and 0.187 → 0.301 ms with hardware rays from `High` to `Ultra`. Memory: the 73 MB of screen probe targets a 1920×1080 view held are gone; the resolve's light takes 16 bytes a render pixel and ambient occlusion's targets 56 in place of 28 (about 33 MB and 58 MB at 1920×1080); the ray source's images grow by their chains, a third for one use and two thirds for both.
  Trade-offs kept: the volumes resolve nothing within a probe spacing that the bent normal does not, so a small emitter's pool of light or a wall's contact shadow are as wide as the lattice and XeGTAO's screen-space horizon allow; a moving surface and every surface the resolve does not reach sample inline at their fragments; an `Ultra` lattice large enough to be clamped traces fewer rays than 512.
- **D-170 — `sgl-webgpu` hands the browser reused JS descriptors and the wasm memory itself (AR-14, #1064, 2026-12-09; extends D-144).**
  Context: D-144 took Rust allocations out of the backend's per-frame calls, but wasm-bindgen's generated glue still built a JS object for every descriptor and dictionary, an array for every slice of handles, a typed-array view for every byte slice, offset slice and label, and a closure and `arguments` object for every `catch` binding: a few to a few dozen JS objects for each pass, buffer write, dynamic-offset bind, encoder and submit, hundreds to thousands a frame for the browser's collector. Upstream also asked the browser for a buffer's size and usage on every `write_buffer_with`, read an encoder's label back at `finish`, and allocated every staging buffer.
  Decision: (1) those calls go through helpers in `ext_bindings.rs`, whose JavaScript is one `inline_js` module, so `webgpu.rs` stays a near-verbatim port; a game serves wasm-bindgen's `snippets/` with its module. (2) `writeBuffer` and dynamic-offset `setBindGroup` read the wasm memory in place, the JS side reading `memory.buffer` at each call and replacing its whole-memory `Uint32Array` when that buffer changes, so a grown memory's detached buffer is never passed; a Rust-side cache keyed on the memory's page count was rejected, since growth from JS by zero pages detaches the buffer without changing the count. (3) Render pass, compute pass, command encoder and command buffer descriptors, eight colour attachments with their clear colours, a depth-stencil attachment, timestamp writes and submit arrays of 0 to 8 command buffers are made once per thread and refilled; every handle a helper stores is cleared as the browser's call returns, so no template keeps a texture view, query set or command buffer alive. More than 8 colour attachments take upstream's mapping, more than 8 command buffers `with_js_slice`. (4) An unlabelled, untimed compute pass, an unlabelled encoder and its `finish` pass no descriptor. (5) Labels cross as JS strings kept per thread, the last 128 matched by their text, not their address, which a formatted label can share with a freed one. (6) `WebBuffer` keeps its size and usage, `WebCommandEncoder` its label, and `WebQueue` up to four staging buffers, taken smallest-fit and returned on drop; wgpu's own boxing of each custom-backend object stays, as wgpu's interface requires it.
  Evidence: the browser lane's backend page (`examples/sgl-webgpu/examples/browser_backend.rs`) writes through `write_buffer` and `write_buffer_with` and binds dynamic offsets in a compute pass, a render pass and render bundles before and right after growing the memory by 16 MiB from JS, and reads back the exact bytes, storage words and column colours; draws a 4x pass of two colour attachments around an empty slot with resolve targets and depth-stencil, then a single loaded target, with no validation error and the second target's texels unchanged by the first's clear; and over five warmed frames of writes, labelled and unlabelled passes, dynamic binds and a submit counts no typed-array `subarray` view and one reused, emptied descriptor, submit array, write source and offsets view of each kind.
- **D-171 — Local-light soft shadows: full shadow decided at the capped penumbra's reach, the fixed filter where the soft one cannot differ or the slot is small, and per-pixel lookup values found once (RD-2, #1050, 2026-12-09; refines D-162).**
  Context: Intel Sponza with `sponza-lamps.json` (22 shadowed point lamps of radius 0.07 m) spent 71.6 ms in `opaque geometry + lighting` at 1280×720 with no shadow face redrawn. D-162's pre-check returned full shadow only where every checked blocker lay at least 0.55 of the way to the receiver (0.5 in D-162, 0.55 since 144522b9), because a nearer caster's penumbra passes the search disc. Lamps sit in fixtures and beside pillars, so that test failed across whole rooms and every fragment behind a wall ran the 16-tap search and up to 32 filter taps to return 0. 144522b9 had meanwhile capped the penumbra at 2.25 times the light's radius at the receiver (`local_soft_penumbra`), which bounds the filter whatever the caster's distance.
  Decision: (1) Full shadow: where the pre-check's nine taps are dark, four more hardware taps at the filter's reach (the cap, never below the fixed filter's radius), along the rotation's axes, decide it; all dark, the filter returns 0. A cube's four are looked up each in its own face, as its filter's taps are, and one in a face not drawn is lit; a spot's are clamped to its face (`shadow_soft_reach_dark`). The blocker-ratio guard, `SOFT_SHADOW_DARK_EARLY_OUT_RATIO` and `local_shadow_cube_safe_dark_tap` are deleted (RD-3). (2) The fixed filter: a light whose reach lies within the fixed filter's radius takes Castaño's kernel outright, where the soft filter could only return that kernel or clip it to the pre-check's 0 or 1; and so does a light whose faces are at most 128 texels across (`SOFT_SHADOW_LEAST_FACE_TEXELS`: the atlas's 128- and 64-texel slots at `ShadowQuality::High`), where the fixed filter's radius is already 2.9 cm a metre from the light. (3) `LocalShadowPixel` holds what a pixel's lookups share (the atlas's size, the kernels' border, the soft filter's turn, found only for a receiver that takes the soft filter); `shade_lit`'s light loop finds it once and passes it through `scene_light_sample_at`, and `scene_light_sample` remains for one light. (4) `scene_light_sample` returns before any lookup for a light that reaches neither side, takes the cookie before the shadow, so a light its cookie darkens wholly looks up none, and looks up a shadow only above a radiance of 2⁻²⁴ (`LIGHT_SHADOW_LEAST_RADIANCE`), the light staying unshadowed below it.
  Departures from #1050's text, each with its reason: (a) four taps do not make the rule exact. A straight shadow edge they miss lies beyond 0.707 of the reach, where at most 0.09 of the filter's disc is lit; simulated over the pixels' rotations with the 16-tap disc the mean visibility loses at most 0.009 of the light, between 0.71 and 0.98 of the reach, and stays monotonic (eight taps would lose 0.0005 for four more taps on every dark fragment). (b) The radiance threshold is 2⁻²⁴, not the suggested 1e-4: #947's `a_receiver_offset_past_the_range_keeps_the_shadow_at_the_range` holds a shadow at a radiance of 4.9e-7, and Godot's `HALF_FLT_MIN` gate (b130438 `scene_forward_lights_inc.glsl` 502, 812) compares attenuation, not radiance. At 2⁻²⁴ it reaches only about the last 0.02% of a light's range (an intensity of 8 reaching 9 m) and measures nothing. (c) The penumbra rule's threshold is the fixed filter's radius (1.86 texels at a shadow softness of 1), not 1.25 or 1.5 texels: the reach is never below that radius, so a smaller constant could not fire at the default softness, and at that radius the rule changes nothing but the pre-check's clipped pixels. (d) Godot b130438 has no `shadow_LOD` and neither it nor Wicked Engine 4323a33 (`shadowHF.hlsli`) lowers a local light's filter by slot size or distance: both rules of (2) and the rule of (1) are SGL's, beyond the engines (RD-2). Wicked samples a light's mask after its shadow; the cookie's order is SGL's too.
  Measured (Apple M5 Metal, Release). Sponza `sponza-lamps.json`, `--view hero --size 1280x720 --frames 240 --warmup 180`, medians of the 60 measured frames, 25cec67b → this: `opaque geometry + lighting` 71.61 → 35.44 ms (p95 74.90 → 36.72), the sum of every pass 82.16 → 44.97 ms; with rule (2)'s slot rule removed 43.21 ms, with rule (1) removed 57.27 ms. The capture differs by a mean of 0.023/255, 0.087% of pixels by more than 8/255. `streaming -- torches-1024 --frames 120` at 1920×1080, two runs each, interleaved: `opaque geometry + lighting` median 3.87 and 3.56 → 2.74 and 2.73 ms, p95 14.07 and 13.72 → 8.51 and 8.43 ms; `GPU frame` median 8.95 and 8.38 → 7.65 and 7.71 ms, p95 19.02 and 18.55 → 13.25 and 13.25 ms.
  Trade-offs kept: the 0.009 of (a), and a lit sliver narrower than the four taps' spacing that lies beyond the search disc can be missed, where the pre-check already could miss one inside it; a large light (radius well above 0.1 m) in a 128- or 64-texel slot loses its penumbra's widening, and a light that changes slot size changes filter with its resolution; fragments in a penumbra, and lit ones, cost what they did.
- **D-172 — Post-effect reprojection and jitter weights computed once a frame; no reprojected-depth pass (RD-2, #1057, 2026-12-09).**
  Context: DiligentFX's context drew a render-size reprojected depth every TAA or Crystal frame that the TAA resolve and SSR's temporal pass each read at one texel, TAA evaluated 18 jitter weights at every pixel though the jitter is the frame's, every TAA-only frame copied SGL3D's motion to NDC in a pass, and Crystal SSR recomputed per pixel or per step what its size and attributes fix.
  Decision: the host composes the current-clip-to-previous-clip transform in double precision (`FrameCameraAttribs`) and the passes reproject a texel's depth with it where they read it (`ReprojectDepth`), keeping DFX-32's near-plane rule and DFX-64's texel centre; the reprojected-depth pass, its target and `HALF_PRECISION_DEPTH` go. TAA's weights are normalized on the host per frame; TAA takes a `motion_scale` so SGL3D binds its G-buffer motion and its inputs pass writes only depth on frames without Crystal; Crystal's normal carries its roughness in alpha, which is exact as the source is binary16. Crystal's mip sizes, spatial weights and duplicate loads are hoisted (`sgl-post-fx` PROVENANCE DFX-70). Results are unchanged within float rounding.
  Measured (streaming example `walk --frames 60`, Apple M5 Metal, Release, medians of two interleaved runs, 25cec67b → this): `DiligentFX reprojected depth` 0.064 ms gone, `TAA` 1.175 → 1.111 ms, `DiligentFX inputs` 0.229 → 0.236 ms, Crystal SSR's passes 0.571 → 0.570 ms in sum, frame 6.03 → 5.92 ms.
  Trade-offs kept: the depth hierarchy and tile classification stay render passes under `PipelineCompiler` (AR-13) rather than gaining a compute path for a merge; Crystal's ALU hoisting measured within noise on the M5, where its passes are bound by memory traffic.
- **D-173 — sgl-2d: page-free flat quads, outlines baked beside their glyphs, partial texture re-uploads, a one-pass unlit frame and shadow masks four to a pass (#1063, 2026-12-09).**
  Context: a UI frame alternated between the atlas page of the 1×1 white texture (rects, borders) and the glyph page (labels), a draw call per change: a panel of twelve bordered rows with outlined labels was 24 draws and 600 instances, 480 of them the eight ring copies of each glyph's 1 px outline. Each new glyph premultiplied and uploaded its whole 512×512 page. A frame with no lights still ran the scene MRT, accumulation, composite and screen passes over six targets, and `S` shadowed lights took `2S + 1` passes over one R8 mask rendered and read per light.
  Decision: (1) A sprite of a 1×1 opaque white texture is drawn without sampling (`MODE_SOLID` in `sprite.wgsl`) and, like a shape, joins the current batch; a batch that has sampled no page takes the page of its first textured sprite. `UiFrame::rect` and `border` are unchanged and pixel-identical; a single SDF ring quad for `border` was rejected because a radius-0 shape is not the hard-edged strips (its corner pixels and fractional positions antialias). (2) An opaque outline no wider than 4 target pixels on unrotated text is composited once, when the glyph is rasterized, into a coverage cell beside the glyph's: the union `1 − Π(1 − aᵢ)` of the same ring copies, each moved by the whole pixels `ceil(o − ½)` a copy lands at under 1:1 nearest sampling. The glyph's quad draws it under the fill through `SpriteInstance::underlay` (a second sample of the page); a glyph whose outline reaches an earlier glyph's ink box draws it as a quad of its own before the line's fills, so fills still cover every outline: one quad a glyph, two for those (three of the five in a 14 px `Label`). Dropping the second quad was rejected: the later glyph's outline would darken the edge of the earlier glyph's fill. Translucent, wider and rotated outlines, and shadows, stay a quad per copy. The page stays white with straight alpha coverage, so `TextRenderer::end_frame`'s contract and a page drawn as a plain sprite are unchanged; fill and outline in two channels of one cell was rejected for breaking both. (3) `TextRenderer::end_frame` copies only the page rect that gained glyphs, and `SpritePass` keeps the straight-alpha pixels of a texture uploaded twice at one size (up to 4 MiB) and from then on premultiplies and writes only the rect that differs. Storing pages premultiplied, or passing the dirty rect, would need a new `Texture` field or upload call in every game. (4) Under `LightingSpace::Gamma`, a frame with a white `canvas_modulate` and no lights, or no world sprites, draws the world channel with the screen pipeline and then the screen channel in one pass on the composited target, byte for byte what the lit passes composite; the world and light targets are allocated by the first lit frame. `Linear` keeps the lit passes: its half-float albedo is encoded by the composite. (5) A light's shadow mask is one channel of a layer of an `Rgba8Unorm` array, written through a pipeline whose write mask is that channel; a layer's four masks render in one pass and every light accumulates in one pass (`⌈S / 4⌉ + 1` passes; eight lights 17 → 3). The array grows a layer when a frame first has more than four shadowed lights. Occluder bounding boxes are computed once a frame instead of once a light.
  Measured: the panel above is 1 draw and 156 instances (`a_ui_panel_of_rects_borders_and_labels_is_one_draw`); an unlit frame is 1 pass over 1 target; baked outlines differ from their ring copies by at most 1/255 (`a_baked_outline_matches_its_ring_copies`, the copies rounding to 8 bits after each of eight blends), which moved 43 pixels of `tests/golden/text.png` by one code, past its 20-pixel budget: the golden is regenerated.
  Trade-offs kept: the shadow masks take 4 bytes a pixel per four shadowed lights where the shared mask took 1; a baked glyph takes two cells, each larger than the glyph by the outline's margin, and a second quad where glyphs touch; on the lit world channel a baked outline writes its coverage to the light mask once, where nine stacked quads summed theirs, so an outline's antialiased edge takes a little less light than it did (`a_baked_outline_takes_light_by_its_coverage`); a re-uploaded texture costs a CPU copy and a comparison per upload; a page's first rewrite is still whole.
- **D-174 — The transparent stage draws a target in one pass, builds the transmission copy's mips in one compute pass, and copies, orders and uploads only what a frame needs (AR-12, AR-14, #1060, 2026-12-09).**
  Context: the stage drew onto a target in four render passes with the same attachments and depth (masked sprites' colour, blended surfaces and sprites, glow, mist); built the transmission copy in a render pass a level, eleven at 1920×1080; copied the whole frame for any heat plume; sorted and uploaded the mist in every frame and evaluated twelve lattice hashes a mist pixel; listed a sprite batch kept its size on screen (`SpriteSizing::Fixed`) in every view; and keyed a view's sprite orders on its eye and facing bit for bit, so a camera recomputed every frame re-sorted them for a change in the last bit.
  Decision: (1) One pass a target draws masked sprites' colour, blended surfaces and sprites, glow and mist, in that order (`stages::transparent::begin`); where the draw copies the composed frame for transmission, masked sprites' colour has a pass of its own before the copy, as before. Both are timing group `transparent`; group `blended` is gone and `sprites` now holds masked sprites' depth alone. (2) The copy's first level stays one render pass through `finite_scene_color`, and one compute pass builds every further level: a dispatch samples the level above its first level at texel centres and reduces that tile in workgroup memory, as AMD's single-pass downsampler does, writing up to four levels (WebGPU's four storage textures a stage). A level joins the dispatch of the level above only where that level's sides are both even: there the 2×2 mean is three.js's bilinear tap exactly and no tap crosses a tile, so every level holds what three.js's filter gives it, to binary16's rounding (a joined level is reduced from the tile before it is rounded, not from the stored level); an odd side starts a dispatch that samples. 1920×1080 takes seven dispatches for ten levels, a power-of-two frame one for every four. Each binding a dispatch does not write has a 1×1 stand-in of its own, since WebGPU refuses a dispatch that binds one writable texture twice. (3) Heat copies the rectangle its plumes read and scissors its draw to the one they cover (`heat::reach`): the triangles' bounds on the frame, a pixel wider, grown for the copy by the largest displacement times weight and a texel for the bilinear tap; a triangle with a vertex at or behind the eye takes the whole frame, and a frame whose heat reaches no pixel copies and draws nothing. The copy covers every texel a fragment can read, so the shader needs no clamp. (4) Mist is culled by the sphere about each billboard against the view's unjittered clip volume widened a pixel, keeps its index in the scene's list for its noise (#981), and is ordered and uploaded only when the positions, the billboards' size or the view changed; its buffer grows by powers of two. Its noise is a 512² R8 table of the same MaterialX gradient noise, 32 lattice cells a side (the finest octave spans 30.1 of a billboard) at 16 texels a cell, read bilinearly. (5) A batch kept its size on screen is listed where the box of its sprites' positions, widened in NDC by the most the view can size them (`view::sprites::fixed_seen`), meets the view; a projection that is not a plain perspective or orthographic one lists it, as before. (6) A view's sprite and mist orders are kept while its eye, axes and projection are within four units in the last place of where they were when ordered (`stages::transparent::steady`); compared with the values at the last sort, so drift cannot accumulate.
  Departures from #1060's text, each for what the code and upstream showed: the mist's noise is 2D gradient noise of twelve hashes a pixel, not 3D value noise of twenty-four, so the table is that 2D noise, not a 32³ value-noise volume, which would have changed the look; the copy's filter is three.js's bilinear tap at texel centres, with no 3×3 tent to preserve; Rgba16Float storage is write-only in WebGPU, so a dispatch samples the level above and never reads what it writes. The volume layers are not depth-gated: D-116 removed their test against the opaque depth four days earlier, the layer is each pass's only depth attachment, so no hardware test is available, and the passes run no fragment shading to skip.
  Measured (Apple M5 Metal, Release, `water -- --run stationary --size 1920x1080 --frames 310`, three interleaved runs each, medians of the two undisturbed ones). Timed passes of the stage a frame: 13 → 4 (`blended` 2 and `transmission copy` 11 → `transparent` 2 and `transmission copy` 2); with masked sprites, glow and mist a target's four passes are one. `transmission copy` 0.103 and 0.105 → 0.144 and 0.145 ms; with the first level in the compute pass too, one pass in all, 0.187 and 0.189 ms, which is why it stays a render pass. `blended` 3.89 and 3.92 → `transparent` 3.81 and 3.86 ms. `GPU frame` 10.98 and 11.18 → 10.98 and 11.14 ms. The `velvet` run's last capture differs from the base's at 0.1% of pixels, by 1/255, all in the transmissive water; two runs of the base are identical.
  Trade-offs kept: on the M5 the pass timer reads the copy 0.04 ms dearer than eleven small render passes, below what the frame's time resolves; the change is taken for the passes it removes. The mist's table departs from the evaluated noise by at most 0.010 of its range of -1 to 1 (measured over 200,000 points; 0.036 at 8 texels a cell). An order kept under (6) departs from an exact one only between quads whose depths lie within that rounding.
- **D-175 — Post without a bloom composite pass or target, SMAA's blend to the output, and motion blur's and depth of field's tiles reduced in one pass each (RD-2, #1059, 2026-12-09; refines D-117 and D-143).**
  Context: at 1920×1080 the post chain after the temporal resolve ran passes and held targets that only moved a picture from one target to the next. Bloom's composite read the scene and the chain's mip 0 and wrote their mix to a scene-size RGBA16F target (16.6 MB) that the tone map then read once. SMAA's blend wrote its own scene-size target, which a copy then moved to the output with its dither, also where the scene was already the output's size. Wicked's motion blur and depth of field each reduce their tiles in a horizontal pass to a target of the tile columns' rows and a vertical pass from it. An `*Srgb` output's dither encoded, added the noise and decoded, two powers a channel a pixel; auto exposure took two `exp2` of uniforms at every metered pixel; and motion blur's ordered dither indexed a 64-entry private array.
  Decision: (1) Bloom's composite pass and target are deleted. The tone map, and local exposure's build where it runs, take the chain's mip 0 through the composite's own 3×3 tent and blend as they read the scene (`bloom_tent.wgsl`, `hdr_scene`); bloom's settings uniform is written when it changes. (2) Where SMAA runs, the scene is at the output's size and neither sharpening nor a diagnostics capture follows, its blend writes the output through the tone map's own transfer and dither (`blend_direct`, `dither.wgsl`, `smaa::Destination::Output`); its scene-size target is not made then, and is dropped when a frame stops needing it. (3) An attachment that encodes sRGB itself is written linear colour moved by the dither times the encoding's slope there (`srgb_step`), one power a channel: the same dither exactly in the linear toe and within a hundredth of an 8-bit code above it. (4) Colour grading whose sections are all neutral, the default, skips its arithmetic (`ColorGradingUniform::neutral`); auto exposure's two powers are found once a frame on the CPU; local exposure's Gaussian weights are constants and its build walk takes no division. (5) Motion blur's and depth of field's tile passes are one compute pass each, a workgroup a tile of 32 threads, a tile row each, reduced through workgroup atomics on the bits of non-negative floats (`motionblur_tileMaxVelocity`, `dof_tiles`); both tile-column targets and their passes are deleted. Motion blur's spread is carried from each row's longest velocity to the tile's once, where the vertical pass carried it across the rows in turn: still a bound on the tile's velocities about its longest. (6) Depth of field's presort is the background weight alone in RGBA8Unorm, and a pixel's circle of confusion rides in the prefilter's alpha, from which the gather finds a tap's alpha and both weights; an early-exit pixel's radius is `DOF_NO_TAP`, weighing nothing as Wicked's cleared presort does. (7) Motion blur's 8×8 Bayer value comes from the pixel's bits, equal to the table's 64 entries, and its passes take each texture's size once.
  Measured (Apple M5 Metal, Release, 1920×1080, medians, 2f16f0a6 → this). `cargo run --release -p sgl-3d-examples --example streaming -- walk --frames 300` (TAA and sharpening): `bloom` 0.389 → 0.220 ms and `tone map` 0.146 → 0.192 ms, together 0.535 → 0.412 ms. The same walk with SMAA through a temporary switch, three runs each: with sharpening, bloom, SMAA, tone map and sharpening sum 0.917 → 0.781 ms; without it, where the blend now writes the output, bloom, SMAA and tone map sum about 1.14 → 0.758 ms. `water --run motion-blur --frames 120`: `motion blur` 1.410 → 1.09 to 1.10 ms. `water --run dof-medium` and `--run dof-high`: 0.932 to 0.959 → 0.918 to 0.928 ms and 1.078 to 1.081 → 1.069 to 1.077 ms, unchanged in time; the tile-column target (about 0.5 MB) is gone and the presort is half its size (about 2 MB less). Not measured apart: (3), (4) and (7), which remove arithmetic and add none.
  Not adopted from #1059's text, each with its reason: `LoadOp::DontCare` needs wgpu's unsafe token, which SGL denies, and WebGPU has no such load; `Clear` stays. Outline's rows as a scissor-bounded compute pass measured 0.161 ms against the fragment pass's 0.061 ms on a dense selection at the default width, and were reverted with the composite's scissor clamp that depended on them. Detecting SMAA's edges on a target the tone map pre-encodes measured `SMAA` 0.229 → 0.238 ms and held 8.3 MB more; the detector keeps encoding its own taps. A cache of the postfilter's taps in depth of field measured 0.04 ms slower. A 16×16-thread tile workgroup measured slower than the two passes it replaced; 32 threads of a row each do not. Auto exposure meters every texel as its contract and tests state, and #235 measured nothing from striding it. Local exposure's targets stay as they are: R16Float is not a core WebGPU storage format, R32Float does not filter without a feature, and the targets total about 9 KB. An R8Unorm presort is not a core storage format; RGBA8Unorm is.
  Trade-offs kept: `tone map` now carries the composite's nine taps, so its group reads higher while the frame is cheaper; a frame that turns sharpening on or captures with SMAA makes SMAA's target again that frame; the presort's weight has 8 bits where it had 11; and the tile spread is the two-level bound of (5), never smaller than the motion it must cover.
- **D-176 — The fused opaque form is a depth prepass, then the fused pass at `Equal`; the sky is drawn last; occlusion culling and contact shadows keep the fused form (RD-2, #1051, 2026-12-09).**
  Context: the fused pass shaded every fragment it drew, so scenes of heavy overdraw paid full material and lighting cost for hidden surfaces (Intel Sponza with its lamps spent about 50 ms in it at 1920×1080). Occlusion culling and contact shadows, which read the depth alone, forced the two-pass form, which evaluates each material twice. A separate pass drew the sky over the whole screen before the geometry.
  Decision: where ray-traced shadows do not run, the opaque stage draws a depth prepass with no colour target (`depth_vs`: an opaque material's position alone; a masked one's cut-out discarded), then the fused pass tested `Equal` without depth writes, as Godot b130438's colour pass follows its prepass (`scene_shader_forward_clustered.cpp` 451–457) and Wicked 4323a33's main pass its (`wiRenderer.cpp` 2055, 2495–2496). Both passes place a vertex by the same functions (`object_world_point` and `scene_raster_clip`) with an `@invariant` position. Occlusion culling and contact shadows run between the depth parts and the lit pass in either form. Either form's last pass draws the sky after the surfaces, at `Equal` to the cleared far depth, as Bevy 9d12036 draws its skybox last (`main_opaque_pass_3d_node.rs` 99–108); the sky's own pass goes. Ray-traced shadows keep the two-pass form, since their stage reads the G-buffer's normals and F0 before lighting.
  Measured (Apple M5 Metal, Release, 1920×1080, a7d73829 → this; the machine was shared, so quiet runs are compared): Sponza lamps hero (240 frames, 180 warm-up) `opaque geometry + lighting` 49.7 → 35.0 ms and the GPU groups' sum 63.5 → 51.4 ms; streaming `walk` opaque stage 1.79 → 1.74 ms; `torches-1024` 4.15 → 4.0 ms; `walk --occlusion` opaque stage 1.88 → 1.58 ms, as occlusion culling now takes the fused form. Metal's per-pass timers fold the prepass into neighbouring groups, so stage sums are compared.
  Not taken: a full-screen deferred lighting resolve for ray-traced shadows. The G-buffer holds no base colour or the KHR lobes' parameters (sheen, transmission, iridescence, a game's surface function), so a resolve would need a wider G-buffer or would drop S3D-5's lobes; the two-pass lighting pass shades each pixel once at `Equal` already. The material target stays at its precision (DFX-62), and the source identity is still written, since the reflection stages read it.
- **D-177 — Dynamic GI ray results hold the frame's rays only, listed in the claim's order; probe hits find their lights in a world grid (RD-2, AR-12, AR-14, #1055, 2026-12-09; amends D-169 (2), keeps D-85).**
  Context: each volume's ray results held a slot for every ray each probe could trace, `count × (max_rays + 4)` texels of 16 bytes, though a frame traces at most its budget: 34 MB at `High` and 68 MB at `Ultra` on an 8,192-probe lattice, and on Apple's 16,384-texel textures D-169 clamped `Ultra` to fewer than 512 rays past about 65,000 probes (`held_rays`: 323 at 102,600). The list placed each probe's rays by atomics in GPU order, which D-85's word-for-word determinism tests could not hold once the results followed it. Every probe hit's lights and decals came from one list of all that reach the volumes' box. Each volume ran its allocation, trace and blends in passes of their own, with copies between them carrying the counts and the budget a coarser cascade left.
  Decision: (1) The ray list and results hold the frame's rays one after another, `min(count × (max_rays + 4), budget)` texels, and each probe that traces is listed with where its rays start (`DdgiTracedProbe`); the trace stores a ray's result at its list position, bounded by the allocation's ray count, and seeds its directions by probe and ray (`ddgi_ray_seed`), not by position. `held_rays` is removed: `Ultra` takes 512 on every lattice that `fits`, which now checks only the probe texture, the history's binding and 32-bit ray indices. (2) Placement is deterministic: `claim`, which already grants in a fixed order, also sums each block's listed rays and probes; `list` scans them in the same claim order and writes the traced probes, and `list_rays`, a workgroup of 32 lanes per traced probe as the old allocation wrote a probe's rays, lists each one's rays. (3) A stack-wide ledger of five words carries the budget a cascade leaves to the next finer one, replacing the uniform copies; the allocations of every cascade, coarsest first, share one compute pass, the traces another and the blends a third, in the timing groups `dynamic GI allocation`, `rays` and `blend`. A paused cascade's trace and blends already dispatch no workgroups indirectly; its pause is decided on the GPU, so skipping it on the CPU would need a readback. (4) `Clusters::grid` lists probe hits' lights and decals in a world-space grid of at most 2,048 cubic cells over the box about the cascades (Godot SDFGI's cascades bin their lights in world space, practice only), each cell holding the lights whose range reaches it and the decals whose box overlaps it by a separating-axis test (Gottschalk, Lin and Manocha 1996; Ericson 4.4.1), its box grown by a thousandth of its side so the shader's rounding at a face misses none; a point outside the cells takes one more cluster of all that reach the box, what every hit took before. `ClusterGrid.orthographic` becomes `kind` (perspective, orthographic, world); the lookup is O(1), and the header and lists upload in one write. (5) `shade_ray_hit` derives a probe hit's reflectance once for its shading and its sampled light; `surface_direct_diffuse` evaluates a diffuse-only light's lobes alone, equal bit for bit to `surface_direct_light` at specular 0 (asserted over rectangle and point lights, coats, sheens, occlusion and both sides of a transmitting surface). (6) `update_depth` skips a ray whose cosine to the texel is at or below 0.865, where its weight `cos⁶⁴` is under 9.3e-5 (the exact 1e-4 is 0.86596), about 93% of a probe's rays, and raises the cosine to the 64th by six squarings.
  Departures from #1055's text, each with its reason: (a) the results are compacted but the list is not removed: the trace and the blends read a ray's probe, index and fixed cycle from it. (b) A second deterministic prefix sum, not the atomic order, places the rays, so D-85's tests compare the results word for word. Writing each block's rays from its scan's workgroup, by a binary search of the scan, was tried, alone and in slices of 4,096 rays a workgroup: neither beat a workgroup a probe over the stage, and the slices' 33 workgroups a block cost the allocation 0.128 ms at 8,192 probes against 0.087. (c) Paused cascades are skipped by their zero indirect dispatches, as above.
  Measured (the `dynamic_gi` example at 480×320, `--frames 240 --timing`, Apple M5 Metal, Release, medians of three interleaved runs each, 5f820f89 → this; allocation, rays, blend in ms, and their sum, since the M5's pass timers do not separate adjacent passes): `High` 320 probes 0.018/0.102/0.093 → 0.028/0.102/0.095, 0.213 → 0.225; `Ultra` 320 probes 0.018/0.182/0.145 → 0.028/0.176/0.144, 0.345 → 0.348; `High` 8,192 probes 0.040/0.501/0.301 → 0.083/0.494/0.304, 0.842 → 0.881; `Ultra` 8,192 probes 0.041/0.933/0.527 → 0.084/0.906/0.519, 1.501 → 1.509. Ray results per volume: 320 probes at `High` 1.3 MB → 512 KB; 8,192 at `High` 34.1 MB → 512 KB and at `Ultra` 67.6 MB → 1 MB; 102,600 at `Ultra` 537 MB (323 rays) → 1 MB at 512. The ray list keeps its 256 KB, 512 KB at `Ultra`; the traced-probe list takes 8 bytes a probe where it took 4. The stage's 71 unit tests, D-85's determinism tests among them, and the dynamic GI scenario files pass with their bands unchanged.
  Trade-offs kept: deterministic placement costs the stage up to 0.04 ms a cascade a frame (8,192 probes at `High`), also while it is paused, for the memory and `Ultra`'s rays above; a probe hit outside the cascades' box keeps one list for all of space beyond it.
- **D-178 — Source completion samples the deferred dynamic GI light; the sample weighs every probe before it fetches; ambient occlusion keeps visibility and bent normal in one word (RD-2, AR-2, AR-9, AR-14, #1054, 2026-12-09; amends D-169 (4) and (5)).**
  Context: D-169's `dynamic GI resolve` read the depth, lit colour, normals, anisotropy and ambient visibility and unprojected each pixel, wrote an `Rgba32Float` light, and completion then read the same five targets, unprojected again and read the light: 2.07 ms and 16 B/px at 1920×1080 in Intel Sponza's atrium. The sample fetched every probe's irradiance before crushing its weight, and encoded the normal's octahedral texel position once a probe. Ambient occlusion's history kept the visibility and bent normal as `Rgba32Float` twice (32 B/px) though the main pass gives 8 bits of each, and its working and bent targets were full width though the checkerboard writes half: 56 B/px.
  Decision: (1) `stages::opaque::dynamic_gi` is removed. Completion's `main` computes the light in registers where `gbuffer_deferred` marks the pixel (`source_deferred_light`), from what it already loads, at the bent normal, and multiplies it by the response as before (`gbuffer_deferred_ambient`). Its program composes one of two providers, `source_gi.wgsl` (group 1: the frame uniform, the dynamic GI probes and the baked sampler, under `Effective::deferred_gi`) or `source_gi_none.wgsl`, so a view that defers nothing binds none. Composition reads the deferred pixels' exact sky visibility from an `R32Float` target `main` writes only while a method's result is composed; `DiagnosticTarget::DynamicGiLight` is an `Rgba32Float` target `main` writes only under `Diagnostics::capture_dynamic_gi_light`, as Post keeps `capture_tone_target`; otherwise both are 1×1 stand-ins. The environment map and sampler keep group 0's names so `frame_ambient` reads them. (2) `ddgi_cascade_light` finds every probe's weight in one loop, with one `inverseSqrt` for the probe's direction and distance and the normal's octahedral texel offset hoisted (`ddgi_probe_oct_texels`), then fetches irradiance in a second loop only for probes whose weight is above 10⁻⁵ of the cell's total. `ddgi_probe_stored`'s wrap is a `select`. `frame_ambient` is skipped where the cascades take the whole share. (3) Ambient occlusion's output and history visibility is one `R32Uint` word (`shading/ambient_visibility.wgsl`): 16-bit unorm visibility, and the bent normal octahedral in 8-bit snorms (`octahedral.wgsl`, moved out of `gbuffer.wgsl`), x = −128 marking none; `diagnostics::ambient_visibility` decodes it. The bent normal blends by `max(1/count, 1/8)` (AO-12). Under the checkerboard the working and bent targets are half width. A view that does not defer its dynamic GI sample compiles the main and temporal passes without bent normals (`BENT_NORMALS`) and binds a 1×1 stand-in.
  Departures from #1054's text, each with its reason: (a) the probe skip is relative, 10⁻⁵ of the cell's total weight, not an absolute 10⁻⁵, so a cell whose probes are all faint keeps them, and the skipped share is bounded against what the cell gives. (b) The cascade fade band is not narrowed: its width trades a visible handover for cost and is the owner's to judge; cascades still switch deterministically and the emitter scenario's swing stays 0. (c) The issue's 12-bit visibility and 10+10-bit normal was tried: a 1/32 blend of the last half of an 8-bit step rounds to nothing at 12 or 14 bits, so the history follows a one-step change late (`a_still_receiver_follows_one_step_of_visibility_at_the_accumulations_rate`), and the visibility keeps 16 bits. The normal's 8 bits turn it by under 0.95° (dot ≥ 0.99986, within the issue's 0.99915), and the floor on its blend keeps its running mean from stalling up to sixteen steps short. (d) Bent normals are skipped whenever the view does not defer the sample, not also when the `AmbientOcclusion` diagnostic is requested: nothing requests a diagnostic target before the frame, and a capture flag for a bent normal no reader uses would be machinery; the target's documentation says the bent normal is none there. (e) `Low`, which runs at full rate, takes 32 B/px with bent normals, over the issue's 28: its working word already uses 18 of its 32 bits, and the history's state word all of its own. (f) The anisotropy load is not skipped where the cascades take the whole share: completion reads anisotropy for the specular at every lit pixel, so the light reuses that load.
  Measured (Intel Sponza's atrium, `sponza-gi.json`, `High`, 1920×1080, Apple M5 Metal, Release, medians of 240 frames after 180, three runs before and two after, interleaved; 01c70380 → this): `dynamic GI resolve` 2.07–2.08 ms → gone; `reflection source completion` 0.75–0.81 → 2.44 ms, so the two fall from 2.85 to 2.44 ms; `ambient occlusion` 1.61 → 1.65 ms; the sum of every pass's median 28.36–28.58 → 28.20–28.24 ms. Memory at 1920×1080: the resolve's 16 B/px (33.2 MB) is gone; ambient occlusion's own targets 56 → 28 B/px at `Medium` to `Ultra` (116.1 → 58.1 MB) and 32 at `Low`, 26 and 28 without bent normals; the sky visibility target adds 4 B/px only where the view defers the sample and composes a method. The dynamic GI cascades scenario's inline parity departs by 2.04 × 10⁻³ of a pixel's radiance (within its 3/1024) and its furnace by 2.96 × 10⁻⁵.
  Trade-offs kept: a `Low` bent normal averages over about eight frames rather than 32; ambient occlusion's octahedral decode and encode cost about 0.04 ms at 1920×1080 for half its memory.
- **D-179 — The fog runs after the opaque stage and bounds its froxel columns by the opaque depth; slice spacing without `pow`; the sky's atlas follows the sky, not the view's history (RD-2, AR-12, AR-14, #1058, 2026-12-09; refines D-62).**
  Context: the fog stage ran before the opaque stage, Godot's order, and injected, filtered and integrated every froxel (1.04 million at `FogQuality::High` on a 16:9 frame), those behind opaque surfaces included, which no pixel reads. Its slices were spaced by `pow(unit, detail_spread)` through a uniform that was always 2, and Henyey–Greenstein took `pow(d, 1.5)`. Under hardware ray-traced shadows any fog kept the cascades drawn, also where the directional light's `fog_energy` left it out of the medium. And the sky's environment atlas ran its whole 16-step cycle in every frame that restarted the view's history: a resize, a cut, a frame after another scene's.
  Decision: (1) Volumetric fog is Frame item 6, next after Opaque. No opaque pass samples the volume (source completion fogs the opaque surfaces and the sky) and every later draw is depth-tested against the opaque depth, so a pixel reads no slice deeper than its opaque surface. `bound_columns` gives each froxel column the most slices a pixel under it reads: through the slice of its farthest opaque depth and `FOG_GUARD_SLICES` (2) more, the slice a sample there blends with and one for rounding; and every slice where a pixel shows the sky (reversed-Z 0), lies at or beyond the fog's length, or has no finite depth in front of the camera. It reads the depth target itself, which every frame has (the depth pyramid exists only under occlusion culling), and unprojects through the inverse of the view's raster projection, so a reflected view's oblique clip is followed. `spread_bounds` widens the bounds to their readers: the integration to a column's eight neighbours (a sample blends across columns), the injection and the filter to five columns with the filter and two without (three for the filter's taps, one for the neighbour read, one for a moving camera's history taps). Past its bound the injection stores an empty froxel, the filter leaves it and the integration holds its last value. Both passes run at the head of the injection's compute pass; their loops are capped (AR-12: `FOG_COLUMN_PIXELS` 256 a side, a wider column read whole, and `FOG_BOUND_REACH` 5), and their textures (three R32Uint of the volume's columns, under 0.2 MB at High) and bind groups are made once (AR-14). (2) A froxel's history is taken only where the frame that wrote it lit every froxel the sample touches (`fog_history_holds`, the register's V-10), so uncovered medium takes the frame's light at once. (3) `fog_slice_depth` is `length × unit²` and `fog_slice_unit` its square root; `FogLayout` loses `inverse_detail_spread` and `FroxelVolume` its `detail_spread`; the phase function takes `d × sqrt(d)`. (4) Beside traced shadows the cascades are drawn for the fog only while the directional slot's light's `fog_energy` is above `stages::fog::ENERGY_CUTOFF`, at which the injection leaves a light out, shadow lookup and all (`effective::shadow_maps`, `MapReaders::fog_cascades`). (5) The atlas is the world's sky: `AtlasCycle::plan` runs the whole cycle on a new atlas and where the game cuts the camera (`FrameInput::camera_cut`) while the atlas is behind the sky, a cycle under way or the sky-view table computed in that frame; a cut whose frame was not finished is the next frame's. A resize and every other restart of the view's history leave the cycle alone (the register's X-5).
  Departures from #1058's text, each with its reason: (a) the issue cites Hillaire 2015, Wicked Engine, Godot and Bevy for the depth bound; all four fill their whole volume. Unreal's volumetric fog (`r.VolumetricFog.ConservativeDepth`) is the practice followed, from its documentation alone; the bounds are SGL3D's own on Godot's volume, and no code is ported. (b) `inject` does not evaluate density before its history fetch: with `temporal_blend` 0 it already fetches none, and an empty froxel's history must still fade (V-7), so there is no fetch to skip. (c) The cascades' cutoff is the injection's 0.001, not 0: a light at or below it is not sampled, so its cascades are not read. (d) A cut in a frame whose sky-view table was computed runs the whole cycle however small the change: nothing tells a sky that drifts across a cut from one that jumps with it without a tuned threshold, and a cut to a new sky must not show the old one for 16 frames (`scenario_sky`). A game whose sun moves every frame so still pays the cycle at its cuts; a cut under a still sky and every resize pay nothing. (e) The issue's measurement scenes, the `volumes` and `streaming` examples, run no fog pass; the Bistro daylight fixture and `planar_reflections --fog` are measured instead.
  Measured (Apple M5 Metal, Release, 01c70380 → this; the machine was shared). `GpuTiming` charges a pass only the time past every earlier timed pass's end, and on Metal the fog's compute passes now end under the opaque stage's fragments: Bistro's `fog injection`, `fog filter` and `fog integration` read 0.201, 0.091 and 0.045 ms before and 0.000 after, which is the timer and not the cost, so whole-frame GPU time (`FrameTime::total_ms`) is compared. Bistro daylight fixture at 1920×1080, 120 frames a view, medians of three interleaved pairs: street 22.38 → 21.23 ms, bike 19.26 → 19.04, overview 20.33 → 20.14, bevy 24.39 → 24.25; runs of one build differ by up to 0.65 ms, so only the street's drop is clearly outside the noise. `planar_reflections --fog --measure` at 1280×720, an open scene where nearly every column holds sky, quietest pair: planar reflections off 2.128 → 2.174 ms, quarter 3.123 → 3.159, half 3.934 → 4.010, full 3.808 → 3.991 (3.803 in another pair): the bounds cost about 0.04 ms a view where they cull nothing. The atlas's steps in a frame that cuts or resizes under the sky it holds: 16 → 0 (`the_atlas_keeps_its_sky_through_cuts_and_resizes_that_leave_the_sky_alone`).
  Trade-offs kept: a view whose columns all hold sky pays the bounds for nothing; a froxel just uncovered shows one jitter position's light for a frame before the history smooths it (V-10); on Metal the fog's timing groups read near zero while its passes overlap the opaque stage's, so its cost shows in the frame's total alone; and the bounds follow the opaque depth, so a draw that fogged a point behind it, of which there is none, would read the column's last lit slice.
- **D-180 — Camera geometry stays pulled; a cascade draws static meshes' casters indexed at any number of instances, batching equal cluster ranges; a quaternion vertex frame; a fragment of 132 bytes (RD-2, AR-14, #1052, 2026-12-09; amends D-163).**
  Context: #1052 asked for hardware-indexed camera draws where nothing reads the primitive index, an end to D-163's all-or-nothing indexed cascade list (at most 64 capture-visible instances and 8,192 cluster groups, else none of it), a vertex frame without trigonometry, and a fragment smaller than its 184 bytes.
  Decision: (1) The camera stays pulled. An indexed camera pass takes derivatives, which an indexed draw makes nondeterministic on Apple GPUs in its first frames (#354, `GeometryPass::pulled`), and FSR's history keeps the difference. A GPU-built indexed form would also need either a command a section or a compacted index buffer: wgpu 30's Metal backend issues `draw_indexed_indirect` one call a command and does nothing for `multi_draw_indexed_indirect_count`, WebGPU has no multi-draw, and compaction is the 36–39 MB a view #192 refused, whose prototype cost Bistro's cull 1.87 ms (D-163). Bucketing the pulled sets by fill stays refused on #192's measurement (about 0.01 ms). (2) Cascades partition their casters instead of choosing one list: a static instance's mesh of more than one section whose sections do not all pair (`Mesh::indexed_caster`) is an indexed caster, flagged on its candidate (`CANDIDATE_INDEXED_CASTER`), which a cascade's instance cull leaves (`CULL_INDEXED_CASTERS`) and its CPU-built list draws from its 16 m clusters in the same pass; the scene indexes the instances that hold one (`Candidates::indexed_casters`), so the list walks those alone, instances that draw the same cluster range merge into one instanced `draw_indexed`, and each set counts the candidates a cascade's cull may take, so a cascade skips a set of indexed casters alone. A single-section or fully paired mesh stays on the GPU-built list, which draws it for about a draw call's cost, as do moving and deforming instances, whose cluster bounds are unposed. The two caps, the fallback, and the list's moving, deforming and unclustered branches are deleted. GPU-emitted indexed indirect draws for cascades are refused for (1)'s reasons: a command a mesh instance is a Metal call each. (3) The vertex frame is a smallest-three unit quaternion in the same 48 bits: three 15-bit components within ±1/√2, the largest's index and the handedness, decoded with one square root and Filament's `toTangentFrame` products (ef1a133 `shaders/src/common_math.glsl` 159–174), replacing Godot's octahedral axis and 16-bit angle; the round trip over 76,912 frames, ties between components among them, keeps the normal within 0.0059° and the tangent within 0.0058°. An object record's `OBJECT_MIRRORED`, written with its pose, gives a vertex its mirroring, and the cofactor normal is computed once a vertex, the tangent taking it. (4) The fragment carries 132 bytes without a game's shader and 164 with one: the clip positions as x, y and w, all the motion reads, so still content keeps exactly zero motion (M-20); the lightmap chart as its flat source word, whose bounds a fragment reads only where the irradiance atlas lights it; a game's `custom` and instance data only in a game's shader's programs (`shader_inputs_bound.wgsl`); and the lightmap UV and chart only where the frame bakes lighting into the irradiance atlas for a static instance. Dropping a clip or deriving motion from the interpolated world point is refused: either breaks M-20's exact zero. No program or pipeline variant is added, so the compile tests keep their count.
  Measured (Apple M5 Metal, Release, 1920×1080 unless stated; interleaved medians; the M5's pass timers do not separate adjacent passes, so whole-run wall time per frame decides): Bistro `street` opaque geometry and lighting 6.50 → 6.16 ms (6.43 before the fragment's change), 2.68 → 2.55 ms at 256×144; Bistro cull 0.29–0.35 → 0.085–0.088 ms, cascade 1 0.38–0.42 → 0.41–0.46, cascade 2 1.14–1.21 → 0.94–1.01, wall 12.28 → 12.19 ms a frame. Bistro with 70 static cubes added, past the old cap: cascade 1 0.73 → 0.42–0.46 ms, cascade 2 1.71–1.74 → 0.96–1.01, wall 13.93–14.94 → 12.57–12.70 ms a frame, what Bistro alone takes. Scattered props (`instances --count 4000 --frames 180 --high --size 1920 1080 --passes` over 432-triangle, 4-section unpaired meshes: 3,000 static and 1,000 spinning instances across three models, 2.27M camera triangles), GPU-built pulled fallback → instanced `IndexedCascade`: `cull` 0.157 → 0.109 ms, `directional shadow cascade 1` 1.285–1.286 → 0.580 ms, `GPU frame` 15.46–15.58 → 14.76–14.79 ms, and CPU recording 0.965–0.971 → 1.406–1.410 ms (+0.44 ms CPU to cull and sort 3,000 static instances across the cascades, coalesced into four instanced `draw_indexed` calls a cascade). `streaming walk` frame 5.81–5.85 → 5.82–5.88 ms and `walk --occlusion` 5.80–5.82 → 5.82–5.84, unchanged: its chunks pair, so it has no indexed casters, and its geometry is light.
- **D-181 — World-space rays denoise over a tile list; composition stops at pixels without a traced lobe; Velvet's chains each run in one pass and its blur chain stops at the levels its mip level reaches; reflected views take `FogQuality::Low` below `Full` (RD-2, AR-12, AR-14, #1056, 2026-12-09; supersedes the full-grid denoise decision taken on #223).**
  Context: #1056 found reflection overhead in passes that ran over every pixel whatever it held: the world-space denoiser's three passes over the whole grid in frames that list no ray; screen-space composition unprojecting, loading and fogging sky, unlit and rough pixels before finding nothing to add; the probe cull rebuilding each tile's frustum in every thread and linearizing depth through a 4×4 inverse; Velvet's hi-z and roughness filter as one compute pass a level, a blur chain to the last level its mip level never reaches, and a 4×4 linearize in its trace; reflected views fogging a picture of half the viewer's side or less with the viewer's froxel volume.
  Decision: (1) The classification lists the denoiser's tiles, as FidelityFX SSSR's `ClassifyTiles` does (`StoreDenoiserTile`): a tile is 8×8 tracing texels, 16×16 pixels, over the full frame; each classification workgroup flags its tile where it lists a ray; `world_prepare_tiles`, a thread a tile in the same pass, lists every tile within a tile of a flagged one (the passes read their neighbours), and apart, marked to retire, each tile whose outputs still hold an earlier frame's work by a per-tile record of what they hold; `world_prepare_rays` turns the count into the resolve's and temporal pass's indirect arguments (a workgroup a tile) and the upsample's (four), in rows of 64, and marks the list's end through its last row (a loop of at most a row, AR-12). The three passes dispatch indirectly over it; a retiring tile's outputs are cleared, depth 0, which disocclusion rejects (history register R-32). A frame or region with no world-space ray dispatches no denoising. The classification dispatches over the tile grid, which covers an odd side's last pixel column. The resolve variance target is R32Float, not Rgba16Float. The frame's ray and resolve Sobol offsets and jitter are computed once on the CPU (`view::sequence::sobol2`, shared with the ray-traced shadows) and carried in `WorldParams`. The upsample skips its centre tap's duplicate read. (2) Screen-space composition (`compose_screen_space`) discards a pixel that shows the sky, is unlit or whose traced lobe the method does not trace, before it unprojects, loads or fogs, and reads probes and the environment only where the fallback keeps a share; source completion's main entry is unchanged (D-178). The probe cull builds each 8×8 tile's planes, box and depth range once a workgroup, in workgroup memory, and linearizes depth with two products and a division from the unclipped projection (`CullingCamera::depth`). (3) Velvet's hi-z chain and roughness filter each record their levels as dispatches of one compute pass; the hierarchy keeps every level for the trace, which reads its level count from the texture, while the blur chain and history stop at `reachable_mips`, the most levels Godot's mip-level formula reaches below the roughness cutoff (6 of 11 at 1920×1080); the half-resolution resolve stores nothing at the sky and past the cutoff before its reads; the trace linearizes with the inverse projection's z and w rows. The shared temporal reprojection hands the history colour its luminance was judged by to `temporal_previous_color` instead of sampling it again, and its vicinity search skips the candidate it has already tested. (4) A reflected view below `PlanarReflections::Full` takes `FogQuality::Low`, as it takes `ShadowQuality::Low`: the froxels across a volume do not shrink with the picture, so a quarter- or half-side picture paid the viewer's whole volume.
  Departures from #1056's text, each with its reason: (a) No single-pass SPD hi-z. Godot's hi-z gives a texel of an odd-sized parent its three-texel footprint, which the trace's `screen_size >> level` cells assume, so a tile-local reduction needs halos from neighbouring workgroups, and WebGPU has no device-scope coherence for SPD's last-workgroup tail; the chains are one compute pass each instead, so no dispatch binds two levels of one texture as storage and #1060's stand-in views are not needed. Mip 0's copy stays: the trace walks level 0 of the same texture. (b) The mip level stays R32Float and the world temporal variance Rgba16Float: R8Unorm, R16Float and Rg16Float are not WebGPU core storage formats, and Rg32Float is the same 8 bytes. (c) Velvet's temporal pass keeps its texture reads: a 10×10 workgroup cache of the current colours made the pass 0.43 → 0.61 ms on the water example, the M5's texture cache already serving the nine reads. (d) No `textureGather` for the depth history: an R32Float texture gathers only through a non-filtering sampler in an explicit layout, which the pass's automatic layout does not give, and the duplicate read it would save is gone with (3)'s skip. (e) The inputs pass keeps every pixel: sky and rough texels' normal and roughness feed the resolve's weights. The full-resolution resolve already loads once and stores zero at the sky and past the cutoff. (f) Reflected views share no sky tables: the sky-view table is the mirrored eye's, the tables are recomputed only when their inputs change, and the environment's refresh runs a step a frame, so sharing would move ownership for nothing measurable. No static cascade cache exists to take below `Full`; reflected views keep `ShadowQuality::Low`'s maps.
  Measured (Apple M5 Metal, Release, 1187c727 → this; the machine was shared with other agents' builds and GPU tests, so only differences well outside run-to-run noise are claimed). `streaming walk --frames 240` at 1920×1080, which traces no world-space ray: world reflection denoise 0.269 → 0.006 ms, classify 0.073 → 0.082, reflection composition 0.242 → 0.112, source completion 0.257 → 0.223, GPU frame 5.77 → 5.46 ms. `water --run velvet --frames 240` at 1920×1080, Velvet's passes: hi-z 0.065 → 0.054 ms, inputs 0.153 → 0.148, main 1.423 → 1.349, resolve 0.090 → 0.087, roughness filter 0.629 → 0.592, temporal 0.426 → 0.409; Godot SSR 2.79 → 2.64 ms, composition 0.188 → 0.117. `planar_reflections --fog --measure --passes` at 1280×720, two reflectors in view, the reflected views' and the viewer's fog injection together: quarter 1.42 → 0.72–0.77 ms, half 1.44 → 0.72–0.88, full unchanged; whole frames were dominated by the shared machine's noise. `ssr` at 960×540 (Crystal; nearly every pixel traced): composition 0.064 → 0.067 ms, unchanged.
  Trade-offs kept: a tile whose rays return restarts its history (R-32) where the whole-grid passes continued over 1e-5; a region within a tile of a ray is denoised whole; the tile record costs 8 bytes a tile and the list 4 bytes a tile and a row; a quarter- or half-side planar picture's fog resolves coarser shafts.
- **D-182 — A frame's scene upkeep follows what changed: coalesced record uploads, active instances, one deform dispatch, no steady-state allocations in the remaining paths, and a pyramid stand-in per writable binding (AR-12, AR-13, AR-14, #1061, #1067, 2026-12-09).**
  Context: #1061 found per-frame costs that grew with the scene rather than with what changed (every instance, material and parameter block walked twice a frame; a `write_buffer` per edited instance record, two for a settled rig; two hashed model-BLAS lookups a traced instance; a local shadow face's draw list walking every instance; a deform dispatch, bind and barrier per mesh), and steady-state allocations left after D-144 and D-174: each hardware-traced deforming character's BLAS build collected new lists every frame, a local shadow eviction collected the evicted lights, and WebGPU FSR pushed and popped an error scope every frame. #1067: occlusion culling on a view whose pyramid has fewer levels than a pass writes bound one 1×1 stand-in to every missing level, so one bind group held several writable views of one texture, which WebGPU refuses.
  Decision: (1) Object records and shader data live in a CPU mirror with a dirty list; the frame's prepare (and a probe capture before it encodes) uploads the dirty ones in runs, records closer than `UPLOAD_GAP` (16) apart in one write, as `RayInstances` already uploads its entries; the candidates' mirror uses the same gap. Gaps cost bandwidth where edits are scattered among still records: `instances --churn 50` uploads 1.2 MB a frame instead of 0.4 MB in 20 writes instead of 1,139, which the frame's CPU time favours. (2) Instances keep an active list: an instance joins it when edited and leaves it at a finished frame once settled (nothing stale, nothing rendered uncommitted, its shader data and drawn pose as submitted, its deformation's slots written), so prepare and finish walk the active ones alone; history semantics M-5, M-9, M-23, S-30 and S-32 are unchanged, since a settled instance's commit changes nothing. Instances also keep the moving ones in index order and each model's in index order: local shadow faces walk the light's reach and the moving list, and named surfaces (screens, mirrors) the instances of models whose material names one, sorted into the order a full walk met them. Materials prepare and commit only parameter blocks that changed since they settled, and sync vertex-frame flags only for materials whose meshes changed. The portable static BVH is rebuilt on a revision of static edits and of the TLAS's held entries, replacing a scan of coverage. (3) Model BLASes are indexed by their model's slot. Rewriting only changed TLAS instances is not done: wgpu-core 30 reads every instance on each TLAS build whatever changed (`lowest_unmodified` is passed through and unused), so it would save nothing. (4) The deform stage packs the frame's mesh records with their first workgroups into one storage list and dispatches once (two dimensions past 65,535 workgroups); an invocation finds its record by a binary search capped at `DEFORM_SEARCH_STEPS` (32, past any `u32` count). (5) BLAS builds keep their size, start and geometry-descriptor lists and their entry list between frames, reusing the allocations of borrowed descriptors through an in-place collect; local shadow eviction frees in `retain`; WebGPU FSR pushes an error scope only at creation and on its first dispatch, later failures reaching `fsr_error` through the job's error, while native keeps a scope every frame. Plain opaque local-shadow casters keep one group 2 bound, as cascade casters do (D-180). (6) Each writable pyramid binding past the pyramid's levels takes its own 1×1 R32Float stand-in, as the transmission copy's levels do.
  Measured (Apple M5 Metal, Release, interleaved runs, 1187c727 → this): `skinned --frames 240` (three characters): `deform` 0.0083–0.0086 → 0.0042–0.0043 ms, `GPU frame` 0.314–0.364 → 0.315–0.344 ms, CPU recording 0.221–0.226 → 0.215–0.219 ms, uploads 26 → 21 writes and 83.7 → 83.4 KB a frame. `instances --count 4000 --churn 50 --frames 180 --high --size 1920 1080 --passes`: uploads 1,139 → 20 writes a frame, 0.40 → 1.21 MB; the frame's CPU time with the game's edits 3.70, 3.72, 3.77, 10.95 → 1.58, 1.60, 1.61, 3.28 ms; CPU recording 1.460–1.464 → 1.422 ms; `GPU frame` 7.890–7.899 → 7.886–7.895 ms (unchanged). `streaming walk --frames 240`: uploads 81 → 27 writes a frame at the same 296 KB, `Renderer::render` 0.249–0.270 → 0.263–0.268 ms and `GPU frame` 5.78–5.81 → 5.78 ms (unchanged). Allocation tests count zero heap blocks over warm frames of four rebuilt deforming BLASes and of alternating local shadow evictions, and the steady-state trace, now with a skinned character and a shadowed light switched every frame, records no GPU object creation.
- **D-183 — The camera's lights and decals are culled on the GPU into tiles of 32 pixels over the opaque depth, each tile with a depth-masked list and a frustum list; decals by their own boxes (RD-2, AR-12, AR-14, #1053, 2026-12-09).**
  The CPU assigned the camera's lights and decals to Bevy's 12 × 6 × 48 clusters each frame and uploaded every list (70–150 KB a frame), decals as the sphere about their box, which lists a flat marking 59 times its thickness above and below it. Now prepare lists as candidates the lights and decals whose bounds reach the camera's frustum, uploaded only when they change, and the light culling stage (`stages::light_culling`) fills the tiles in one compute pass once the opaque depth is complete, before the shadow stages and the lighting part, after Wicked Engine 4323a33's `lightCullingCS.hlsl`: its tile of 32 pixels and 8 × 8 invocations of 4 × 4 pixels each, its tile's nearest and farthest opaque depth and Harada's 32-slice depth mask, its sphere about a spot's cone, and a list a tile for opaque surfaces and one for the rest. Where it differs: the lists are indices in clusters.wgsl's contract (live lights, baked lights, decals; up to `CLUSTER_MOST_ITEMS` candidates), not a bit an entity; the frustum list has no far plane, since the fog's froxel columns read deeper than their tile's farthest pixel (D-179); the lookup chooses by the point, the masked list where its depth falls in an occupied slice and the frustum list anywhere else, so fog and blended surfaces in front of the opaque depth, and points behind it, miss nothing; a spot's masked test adds Wronski's cone test and a rectangle's leaves a box behind its face; a decal is tested as its box, against each plane and by the separating axis test against the tile's box; and a tile whose lists overflow the room prepare sized (twice each candidate's on-screen tile footprint) takes every candidate. The two-pass form's G-buffer pass applies decals before the depth is complete, so while the scene holds a decal the pass first runs over a depth of the sky alone, leaving every tile its frustum list. `Clusters::grid` (D-177) and the lists of probe captures and ray hits are unchanged, the ray hits' decals now tested by their boxes too.
  Tile size, against the issue's 16: with one invocation a pixel the 16-pixel pass took 1.49 ms (`torches-1024`), of which 1.04 ms was its setup with no candidate tested; with Wicked's 8 × 8 invocations it took 0.87 ms; at 32 pixels 0.30 ms, while the opaque lighting took 2.47 ms at 16 and 2.49 at 32. Finer tiles bought no lighting time and cost 0.57 ms, so 32, Wicked's size, stands.
  Measured (Apple M5 Metal, Release, 1920×1080, 240 frames, median / p95; before → after): `streaming -- torches-1024` (954 lights): the clusters' upload 153,378 B in 2.0 writes a frame → 1,213 B in 0.8 writes, bytes uploaded a frame 416,464 → 247,992 B, CPU recording a frame 3.36 → 1.14 ms, `Renderer::render` 1.430 → 0.379 ms, `CommandEncoder::finish` 1.922 → 0.742 ms; GPU frame 7.297 / 12.875 → 7.243 / 12.191 ms, opaque geometry and lighting 2.729 → 2.488 ms, light culling 0.299 ms, the opaque stage with it 2.779 → 2.828 ms, receivers 0.285 → 0.309 ms, transparent 0.092 → 0.089 ms. `streaming -- walk` (85 lights): the clusters' upload 71,360 B in 2.0 writes a frame → none (its candidates did not change), CPU recording a frame 1.66 → 0.93 ms, `Renderer::render` 0.462 → 0.194 ms, `CommandEncoder::finish` 1.203 → 0.726 ms; GPU frame 5.804 / 11.630 → 5.907 / 10.784 ms, opaque geometry and lighting 1.541 → 1.485 ms, light culling 0.201 ms, the opaque stage with it 1.579 → 1.719 ms, receivers 0.366 → 0.254 ms, transparent 0.088 → 0.086 ms. The M5's pass timers do not separate adjacent passes cleanly; these are single runs.
- **D-184 — A stage's run of compute dispatches is one pass in an untimed frame and a pass a timing group in a timed one; ambient occlusion, the world-space denoise and each ray-traced shadow filter chain are one pass in either (AR-2, AR-14, #1062, 2026-12-09).**
  Context: #1062 counted the compute passes older stages begin around single dispatches, where newer ones (`cull`, depth of field, local exposure) group theirs. D-177 and D-181 had already merged the dynamic GI cascades into three passes and Velvet's chains into one each. Left were: ambient occlusion's four passes in one timing group (two depth-pyramid dispatches, the horizon integration, the fused denoise and accumulation); the world-space denoiser's three in one group; the ray-traced shadow denoiser's pass a filter step (four or five a slot-table word); and, between timing groups, pass boundaries that exist only to carry timestamps: fog's three groups, Velvet's six or seven, dynamic GI's three, ray-traced shadows' rays, denoise and upsample, world-space rays and denoise. No encoder command lies between any of them, and a compute pass's usage scope is each dispatch, so one pass is valid for any such run.
  Decision: (1) `view::compute_groups::ComputeGroups` records a stage's run of compute dispatches that no encoder command divides. A stage asks it for the pass of a timing group by name; in a frame given a `GpuTiming` it begins a pass at each turn of a group, with that group's timestamp writes, and in an untimed frame it keeps one pass for the run. Timestamps stay on pass descriptors: WebGPU has no timestamp write within a pass, and wgpu's is a native-only feature, so one mechanism serves both targets and every timing group keeps its name and meaning. Fog, Velvet, dynamic GI, ray-traced shadows and world-space rays with their denoise record through it. (2) Dispatches that follow one another in one group share its pass in a timed frame too: the world-space resolve, temporal pass and upsample; each word's ray-traced shadow filters. (3) Ambient occlusion, one group, begins one pass (`ambient_occlusion::pass`) that its pyramid, integration and accumulation dispatch into. (4) A group left set by an earlier dispatch may stay set where a later pipeline's layout does not name its slot: a dispatch's usage scope holds only the bind groups in slots its pipeline's layout uses (WebGPU §3.4.4, Usage scopes; implemented in wgpu-core 30.0.1's `Binder::list_active` and Dawn's `AddDispatchSyncScope` layout mask, which leaves out null and empty layouts), which is what lets fog's integration, which writes the volume the injection's lit group 0 samples, share the injection's pass.
  Departures from #1062's text, each with its reason: (a) The world-space classification keeps its own pass and the 4-byte copy of the ray count after it. The trace's compute stage already binds S3D-1's floor of eight storage buffers (lit group 0 and the scene's group 1), so the count cannot be a ninth binding; it reaches the trace as a parameter, and the copy is an encoder command. (b) The ray-traced shadow denoiser keeps its three documented groups (`tile classification`, `filter`, `upsample`) and is not folded into one named group: a timed frame begins two passes a word and one for the upsample, an untimed one none of its own. (c) Timed frames are not reduced to the untimed count: that needs timestamps within a pass.
  Measured (Apple M5 Metal, Release, 94e10aae → this, three interleaved rounds, medians; the machine was shared, and CPU times moved by up to 0.5 ms between rounds, so only the counts are exact). Compute passes SGL3D begins a frame, timed / untimed: `streaming walk --frames 240` at 1920×1080 (world-space reflections, no ray listed) 7 / 7 → 5 / 4; the same with `--ray-traced-shadows` (three filters a slot-table word, a second word for half the run) 15 / 15 → 10 / 5; `water --run velvet --frames 240 --size 1920x1080` 11 / 11 → 11 / 6. `CommandEncoder::finish`, untimed: 0.738 → 0.692 ms, 0.873 → 0.774 ms and 0.581 → 0.531 ms; `Renderer::render` unchanged within noise (0.26, 0.31 and 0.16 ms). GPU frame, timed: 5.38 → 5.41 ms, 6.72 → 6.69 ms and 11.28 → 11.30 ms, unchanged within noise; untimed wall time a frame 7.12 → 7.11, 7.21 → 7.16 and 11.50 → 11.50 ms. Not run in those examples, by the code: ambient occlusion 4 → 1 in either; fog with its filter 3 → 3 / 1; the dynamic GI update 3 → 3 / 1; ray-traced shadows with four words at High 18 → 10 / 1.
  Trade-offs kept: a timed frame records more compute passes than the frame a game ships, so its group times include pass boundaries the untimed frame does not have; an untimed capture shows one pass a stage, named for the stage, where it showed one a step.
