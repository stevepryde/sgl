# SGL3D temporal history: FSR3 upscaling

Part of the [SGL3D temporal history register](../sgl3d-history.md).

## FSR3 upscaling

FSR3 keeps its history in AMD's context: the upscaled colour, per-pixel locks and
accumulation counter, all reprojected by the surface depth and motion at the render size. SGL3D restarts it
on the view's one reset, on any frame FSR3 did not see, and on a new render size or scene size;
the other rules follow FidelityFX SDK 1.1.4 with the `sp-fidelity` corrections (U-39, U-48, U-49). A
chase-camera racing game trips most: AMD's reconstructed previous depth marking the followed vehicle's lowest band
disoccluded at speed (U-40), the motion weights that keep moving scenery on a few frames of history (U-47),
FSR3's use of the reactive mask as shading change on glass and glow (U-43), and materials marked
transparency and composition 1 in the frames their shading changes (U-11).

In this section FSR3 velocity is in "4K pixels" (`length(motion_uv × (3840, 2160))`) whatever the display size.
View depth is in metres, SGL3D's world units, with `view_space_to_meters_factor` 1. AMD file names abbreviate
`sp-fidelity: vendor/sdk-1.1.4/sdk/include/FidelityFX/gpu/fsr3upscaler/ffx_fsr3upscaler_<name>.h` as
`fsr3/<name>.h`; the port runs the same algorithms from `sp-fidelity: shaders/wgsl/fsr3upscaler`.

### SGL3D's integration

#### U-1 Reset on the view's history reset

- **Rule.** When the view resets history (`FrameInput::camera_cut`, a `View::resize` that changed the
  targets or restarted FSR, or a different `Scene`), the FSR adapter dispatches with `reset` set, and AMD discards
  every pixel's history, locks and luminance over the whole view (U-38). FSR3 shows two frames without history and
  full weight on the fourth (U-46).
- **Raised by.** Camera cuts, window, scale or settings resizes, scene switches.
- **Stays triggered while.** Nothing: it lasts one frame, unless the game sets `camera_cut` or changes its
  sizes every frame.
- **Source.** SGL3D's own; AMD's documentation asks for a reset on camera jump cuts.
  Code: `crates/sgl-3d/src/renderer/view.rs` (`View::begin_history`), `crates/sgl-3d/src/stages/antialiasing/fsr.rs`
  (`Fsr::prepare`, `Fsr::dispatch`).
- **Guard.** `a_cut_a_resize_and_another_scene_restart_history` (fsr3) in
  `tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`; `restarts::fsr3`
  (`upscaled_restarts`) in `tests/sgl-3d/tests/scenario_fsr_upscaling.rs`.
- **Status.** Rule.

#### U-2 FSR restarts after a frame it did not see, and after one that was not finished

- **Rule.** FSR continues only from the view's last finished frame, and only when FSR ran in it at
  this render size (`Kept<FsrRun>`); otherwise the adapter resets AMD's context for the whole view
  (as U-1). A render that ran FSR and was not finished, whether or not its commands were submitted,
  ends the kept state when it is settled (`Fsr::settle`), so the next frame resets. This is the
  History contract's first exception (D-58): AMD's context advances its own frame state
  (`first_execution`, its resource frame index, the previous jitter offset and its constants) inside
  dispatch, when the commands are recorded (`sp-fidelity/src/fsr3upscaler/component.rs`), that state
  is private to sp-fidelity, and AMD's SDK offers no way to take it back.
  Recovery as U-1. A planning pass (`Renderer::compile`) is the one unfinished render that leaves
  FSR alone: it records no dispatch, leaves no run and draws the jitter the next frame applies
  without advancing the sequence, so compiling neither restarts FSR nor shifts the frames after it
  by a jitter phase.
- **Raised by.** Frames in which FSR did not run (a camera other than `perspective`, U-6; the
  `disable.fsr` diagnostics layer; TAA running in its place); a frame rendered and not finished
  (dropped, rendered again, or `finish_frame` omitted), a planning pass excepted.
- **Stays triggered while.** The game leaves frames unfinished: each restarts FSR once.
- **Source.** SGL3D's own. Code: `crates/sgl-3d/src/stages/antialiasing/fsr.rs` (`Fsr::prepare`,
  `Fsr::settle`), `crates/sgl-3d/src/view/history.rs` (`Kept`).
- **Guard.** `upscaled_restarts` with `Restart::Unfinished`
  (`tests/sgl-3d/tests/scenario_fsr_upscaling.rs`);
  `compiling_leaves_an_fsr_views_accumulation_and_jitter_alone` (`renderer/compile_tests.rs`).
- **Status.** Rule.

#### U-3 A reset ends FSR's history in a frame FSR does not run

- **Rule.** When a frame's history is invalid and FSR does not run in it, that frame leaves FSR no
  kept state, so after it is finished the next FSR frame resets (as U-1). It follows from U-2's rule;
  no separate step drops the history.
- **Raised by.** A reset during a frame whose antialiasing is not FSR.
- **Stays triggered while.** Nothing: U-2 already resets after such a frame.
- **Source.** SGL3D's own. Code: `crates/sgl-3d/src/view/history.rs` (`Kept::settle`).
- **Guard.** None.
- **Status.** Rule.

#### U-4 Reset on a new render size or scene size

- **Rule.** When the render size or the scene size changes, the stage destroys the context and
  creates a new one, whose first dispatch is AMD's first execution, and the view resets every history. The
  context's maximum render size is the render size, as AMD's documentation creates it, so its render-resolution
  targets hold no more texels than the frame renders; a quality change therefore makes a context as a resize
  does (#975: it kept one made for the scene size, whose targets were 2.25 to 9 times too large). Recovery as U-1.
- **Raised by.** `Settings::fsr_quality`, the output size, device scale, `SceneResolution`, the preset's scene
  cap, switching to or from `Antialiasing::Fsr3`.
- **Stays triggered while.** Nothing, unless a game changes resolution every frame: there is no dynamic-resolution
  path, and every render-size change resets.
- **Source.** SGL3D's own, as AMD's sample recreates its context (`UpdateFSRContext`); AMD FidelityFX SDK 1.1.4
  `super-resolution-upscaler.md` (`contextDescription.maxRenderSize` is the render size).
  Code: `crates/sgl-3d/src/stages/antialiasing/mod.rs` (`Antialiasing::resize`),
  `crates/sgl-3d/src/stages/antialiasing/fsr.rs` (`Fsr::new`),
  `crates/sgl-3d/src/renderer/view.rs` (`View::resize`).
- **Guard.** `restarts::fsr3` (`upscaled_restarts`, quality changes) in
  `tests/sgl-3d/tests/scenario_fsr_upscaling.rs`;
  `fsrs_render_targets_follow_the_render_size_through_quality_changes` in
  `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`, which reads the extents of the targets FSR's jobs bind.
- **Status.** Rule.

#### U-5 Failure falls back to TAA

- **Rule.** When FSR3's context creation or a dispatch fails, the stage drops the context and its history and
  remembers the failure for the view's life; that frame presents the render-size composite
  without antialiasing, TAA runs from then on with a new context, and the next `resize` changes the targets and
  resets every history.
- **Raised by.** Device or driver errors.
- **Stays triggered while.** The view lives: FSR3 never runs again in it.
- **Source.** SGL3D's own. Code: `crates/sgl-3d/src/stages/antialiasing/mod.rs` (`Antialiasing::resize`,
  `Antialiasing::encode`), `crates/sgl-3d/src/renderer/effective.rs` (`antialiasing`).
- **Guard.** `a_failed_fsr_dispatch_completes_the_frame_and_taa_takes_over` and
  `fsr_chosen_without_its_features_falls_back_to_taa` in `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`.
- **Status.** Rule.

#### U-6 No FSR and no jitter without a `perspective` camera

- **Rule.** When the camera's projection is not SGL3D's infinite reversed-Z perspective, the effective
  configuration runs neither FSR nor TAA, applies no jitter and presents the render-size frame as it is; the next
  FSR frame resets (U-2).
- **Raised by.** Orthographic, finite-far or off-centre projections.
- **Stays triggered while.** The camera keeps that projection.
- **Source.** SGL3D's own. Code: `crates/sgl-3d/src/renderer/effective.rs` (`resolve`).
- **Guard.** None.
- **Status.** Rule.

#### U-7 FSR never withholds jitter

- **Rule.** FSR jitters every frame, reset frames included, by AMD's sequence (`8 × (display/render)²` phases),
  whose index runs on across resets; TAA's restart frame is unjittered, FSR's is not. AMD's lock lifetimes use the
  phase count, which it snaps on a reset and otherwise moves by one a frame towards a new count.
- **Raised by.** Every FSR frame.
- **Stays triggered while.** Nothing is rejected.
- **Source.** AMD's FSR sample's jitter index, faithful. Code: `crates/sgl-3d/src/stages/antialiasing/fsr.rs`
  (`Fsr::prepare`).
- **Guard.** `jitter_is_sub_pixel_and_never_in_the_motion` (fsr3) in
  `tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`.
- **Status.** Rule.

#### U-8 Motion beyond two screens is off-screen history

- **Rule.** FSR reads the G-buffer motion, current minus previous unjittered UV at the render size, with
  `motionVectorScale` minus the render size and no jitter cancellation; a point whose previous position lies more
  than two screens away or behind the previous camera is written at the two-screen limit, so FSR takes it as a new
  sample (U-39).
- **Raised by.** Scenery passing very close to the camera; content arriving from behind it.
- **Stays triggered while.** Nothing beyond genuinely new content.
- **Source.** See the motion encoding in the frame and motion section; its FSR consequence is AMD's.
  Code: `crates/sgl-3d/src/shading/gbuffer.wgsl` (`gbuffer_encode_motion`),
  `crates/sgl-3d/src/stages/antialiasing/fsr.rs` (`Fsr::dispatch`).
- **Guard.** `motion_vectors_match_the_script` in `tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`.
- **Status.** Rule.

#### U-16 Exposure and frame time

- **Rule.** FSR3 reads the frame's one exposure, the tone map's, with `preExposure` 1 and AMD's automatic exposure
  off. FSR3 multiplies current and previous luma by the current exposure, so an exposure change is no shading change.
  The frame time feeds only AMD's internal automatic exposure, which SGL3D does not bind, and changes no rejection.
  It reaches the dispatch finite and no less than zero: a `FrameInput::frame_time_ms` that is NaN or infinite is
  taken as a 60 Hz frame's, since AMD's clamp to a second passes a NaN on to that blend (#975).
- **Raised by.** Automatic exposure.
- **Stays triggered while.** Nothing is rejected.
- **Source.** SGL3D's own choice of input. Code: `crates/sgl-3d/src/stages/antialiasing/fsr.rs` (`Fsr::dispatch`).
- **Guard.** For the exposure, none beyond every FSR scenario's fixed exposure; for the frame time,
  `fsr_dispatches_a_frame_time_that_is_no_time_as_a_60_hz_frames` and
  `fsrs_frame_time_is_finite_and_never_negative` in `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`.
- **Status.** Rule.

### What the masks do in FSR3

The mask writers and their values are M-11, M-16, M-17 and M-21 to M-23. This group states only how FSR3 uses the
reactive mask and the transparency and composition (T&C) mask. Beware AMD's naming: in FSR3's code the "reactive"
channel holds T&C and motion divergence, and the game's reactive mask feeds the "shading change" channel.

#### U-9 Masks start clear every frame

See M-11, M-16, M-17a to M-17c and M-23 (the first writer of a frame clears both masks). A frame no writer marks
binds none, and FSR3 reads AMD's zero default for both, which is the same input (F-15).

#### U-10 Overlapping writers combine within 0.9

- **Rule.** Every mask writer but the moving-surface pass blends transparency and composition as AMD's sample does,
  `m (1 - mask) + mask`, so overlapping draws raise a pixel towards 1. Reactivity combines as the same union in units
  of AMD's recommended cap: each draw outputs `r` = its value capped at 0.9 and `r / 0.9`
  (`shading/temporal_masks.wgsl`, `temporal_reactive`), and the target blends `r + mask (1 - r / 0.9)`, so
  `1 - mask / 0.9` is the product of each draw's `1 - r / 0.9` and a pixel's reactivity never exceeds 0.9 (two 0.9
  draws give 0.9, two 0.5 draws 0.72 where AMD's union gives 0.75). FSR3 then applies U-43 at that value.
- **Raised by.** Two panes of glass, glass in front of glow.
- **Stays triggered while.** The camera looks through the followed vehicle's rear window at its own exhaust glow.
- **Source.** AMD's FSR sample (`fsrapirendermodule.cpp`, the union, which caps nothing) and FSR documentation
  (`super-resolution-upscaler.md` 180: reactivity near 1 does not give good results, so clamp it to about 0.9),
  applied to the value FSR reads. Code: `crates/sgl-3d/src/view/targets.rs` (`mask_targets`),
  `crates/sgl-3d/src/shading/temporal_masks.wgsl`.
- **Guard.** `overlapping_reactive_writers_stay_within_amds_cap`, `moving_opaque_surfaces_mark_fsrs_composition_mask`,
  `heat_distortion_marks_the_composition_mask` in `crates/sgl-3d/src/stages/transparent/composition_tests.rs`.
- **Status.** Rule.

#### U-11 Surfaces marked T&C 1 while their shading changes

- **Rule.** Opaque and masked materials whose normal layers move or whose shader reads the time are marked T&C 1
  over all their visible pixels every frame, a shader material whose parameters or instances' data were edited
  or whose `material_surface` reads `sun_dir`/`sun_color` when the view's resolved primary sun changed
  in the frame after the change, a material that names a render texture in the frames its picture may have
  changed, and a material that names a planar reflector in the frames the view shows its picture (M-16). FSR3 sets
  its reactive channel to 1: box scale 1 instead of 3, locks drained and none created (U-45). Accumulation weight
  is unchanged.
- **Raised by.** Water, wet or animated road decks, time-reading shaders, edits of a shader's inputs, in-world screens
  whose producer view renders.
- **Stays triggered while.** The layers move or the shader reads the time: a road deck with moving normal layers
  or a time-reading shader has no thin-feature protection and the tightest clamp on the largest surface on screen,
  every frame. A shader that reads no time, with its inputs unedited, is unmarked.
- **Source.** AMD's FSR sample's animated textures (`AnimatedTexture.hlsl`) for normal layers; the shader rule is
  M-16's. Code: `crates/sgl-3d/src/scene/shaders.rs` (`Scene::shading_changes`).
- **Guard.** `moving_opaque_surfaces_mark_fsrs_composition_mask`, `a_material_set_moving_marks_fsrs_composition_mask`,
  `a_shader_surface_marks_composition_only_in_frames_its_shading_changes`,
  `primary_sun_changes_mark_only_reading_materials`,
  `a_shader_reading_the_time_marks_composition_every_frame`
  in `crates/sgl-3d/src/stages/transparent/composition_tests.rs`.
- **Status.** Rule.

#### U-12 Surface-owning blended receivers leave temporal masks clear

-  **Rule.** A blended receiver that owns the surface at its pixel (`blended_surface_depth
  == i.clip.z`) already wrote its own depth and unjittered motion vectors in `receiver_fs`
  (M-12) and writes 0 to both the reactive and transparency-and-composition masks in
  `blended_masked_fs` . Marking reactive up to 0.9 (especially with `keeps_specular` , where
  grazing Fresnel approaches the cap) collapses FSR3's accumulation counter to ~0.037 (U-43,
  U-46) and dilates 3×3 across shorelines, producing permanent Halton-phase jitter across
  stationary water and its shore, while marking T&C interrupts TAA integration (T-3) over
  the same 3×3 footprint. Non-receiver blended surfaces and any receiver behind the nearest
  receiver still mark both masks (M-11). FSR3's automatic shading-change detector and YCoCg
  variance clipping continue to clear departing reflections and refracted changes.
- **Raised by.** Glass, canopies and water made `Blend` receivers (`receives_screen_space_reflections: true`).
- **Stays triggered while.** Nothing: surface-owning receivers accumulate normally like opaque reflective surfaces.
-  **Source.** SGL3D's own, revising the 2026-11-18 O-5 settlement after measuring permanent
  Halton jitter on stationary water and shorelines under FSR3 NativeAa and TAA. Code:
  `crates/sgl-3d/src/shading/geometry.wgsl` (`blended_masked_fs`).
-  **Guard.**
  `a_surface_owning_receiver_leaves_masks_clear_while_receivers_behind_it_mark_them` in
  `crates/sgl-3d/src/stages/transparent/composition_tests.rs` ;
  `blended_receiver_is_temporally_stable_under_fsr3_and_clears_on_departure` in
  `tests/sgl-3d/tests/screen_space_reflections.rs` .
- **Status.** Rule.

#### U-13 Glow reactivity by its displayed light

- **Rule.** Additive glow writes reactivity from its radiance times the frame's exposure multiplier times alpha,
  capped at 0.9 (M-17b), so its value follows what it adds to the displayed frame and not the game's light units;
  FSR3 applies U-43 at that value.
- **Raised by.** Exhaust flames, trails, neon drawn as glow.
- **Stays triggered while.** The glow is on screen; a glow whose displayed brightest channel times alpha reaches 0.9
  sits at the cap.
- **Source.** AMD's FSR sample (`particlerender.hlsl`), at the frame's exposure, modified by the 0.9 cap.
  Code: `crates/sgl-3d/src/stages/transparent/glow.wgsl` (`glow_soft_masked_fs`).
- **Guard.** `glow_marks_reactivity_by_what_it_adds_to_the_displayed_frame` in
  `crates/sgl-3d/src/stages/transparent/composition_tests.rs`; `additive_effects_mark_fsr_reactivity_for_their_frame_only`
  in `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`.
- **Status.** Rule.

#### U-14 Mist marks T&C

See M-17c (mist writes its alpha as T&C and no reactivity; FSR3 uses it as U-45).

#### U-15 Heat distortion marks T&C

See M-17a (heat writes its weight as T&C where it lies in front of the opaque depth, also where its
displacement is zero; FSR3 uses it as U-45).

#### U-43 FSR3: reactivity is shading change

- **Rule.** FSR3 takes the 3×3 maximum of the reactive mask times `ReactivenessScale` and puts
  `max(that, detected shading change (U-44))` in its shading-change channel. That channel scales the accumulation
  counter by `1 − s` every frame (U-46), tightens the box (U-48), narrows the kernel (U-51), drains locks by
  `2 s` a frame (U-50) and multiplies luma instability by `1 − s`. At 0.9 the counter settles at about 0.037,
  about 55 % new frame each frame; at 1 every frame is a sample without history.
- **Raised by.** Blended surfaces and glow (M-11, M-17b).
- **Stays triggered while.** The followed vehicle's glass or exhaust glow is on screen: those pixels and a ring one
  render pixel wide around them keep almost no history every frame.
- **Source.** AMD `fsr3/prepare_reactivity.h` (`DilateReactiveMasks`, `PrepareReactivity`,
  `UpdateAccumulation`); faithful port (`sp-fidelity`).
- **Guard.** None in SGL3D beyond the scenarios' outcomes.
- **Status.** Rule.

#### U-45 FSR3: T&C removes protection

- **Rule.** FSR3 samples the T&C mask bilinearly, undilated, and puts `max(that, motion divergence (U-42))` in its
  "reactive" channel. That channel raises the box's tightening factor to at least its square root (U-48), drains
  locks by twice its value a frame and scales new locks by one minus it (U-50), and multiplies luma instability by
  one minus it. It leaves the accumulation counter alone.
- **Raised by.** U-11, blended coverage, mist, heat, changed instances' footprints (M-11, M-16, M-17a, M-17c, M-23); U-42.
- **Stays triggered while.** Marked materials are in view; the near road at speed (U-42).
- **Source.** AMD `fsr3/prepare_reactivity.h` (`DilateTransparencyAndCompositionMasks`, `PrepareReactivity`),
  `fsr3/accumulate.h` (`RectifyHistory`, `UpdateLockStatus`); faithful port (`sp-fidelity`).
- **Guard.** None in SGL3D beyond the scenarios' outcomes.
- **Status.** Rule.

### AMD FSR3 rules

#### U-38 Reset frame

- **Rule.** On a reset or first execution FSR3 sets its frame index to 0, making every pixel a new sample, and
  clears the previous accumulation counter, its luminance mips and frame information; the first execution also
  clears both counters and both luma buffers. The counter then climbs as U-46: two frames without history, full
  weight on the fourth. Luma history is not cleared, but instability is computed only once the counter exceeds 0.9.
- **Raised by.** U-1 to U-4.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** AMD `ffx_fsr3upscaler.cpp` (dispatch), `fsr3/accumulate.h` (`InitPassData`); faithful port
  (`sp-fidelity: src/fsr3upscaler/component.rs`).
- **Guard.** As U-1.
- **Status.** Rule.

#### U-39 History at the viewport edges

- **Rule.** When a display pixel's reprojected UV lies outside [0, 1], FSR3 takes it as a new sample, reads its
  accumulation counter as 0 (two frames without history, U-46), and computes no shading change or luma instability
  there. Inside the viewport the interpolation kernel must reproduce every texel at
  its centre. At the edges clamp the individual taps to the image extent.
- **Raised by.** Camera motion at the frame's edges; U-8.
- **Stays triggered while.** The camera travels forward: the frame's border every frame.
- **Source.** AMD `fsr3/reproject.h` (`ComputeReprojectedUVs`), `fsr3/prepare_reactivity.h` (`UpdateAccumulation`);
  `fsr3/reproject.h` (`HistorySample`) and `fsr3/sample.h` (`ClampCoord`).
- **Guard.** `upscaled_panning`, `turning` in `tests/sgl-3d/tests/scenario_fsr_upscaling.rs`;
  `fsr_history_preserves_pixel_centres_and_viewport_edges` in `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`
  exercises the published history sampler directly on two ramps and their squares.
- **Status.** Rule. Fixed in `sp-fidelity` (`SDK-P41`, `SDK-P44`): `ClampCoord` clamps
  to `[0, size − 1]`, `HistorySample` / `HistorySample16` clamp the coordinate to the previous
  upscale extent before taking its fractional part, and Lanczos2 reference filtering runs in
  FP32 using exact degree-9/8 Taylor polynomials on `[0, π/4]`.

#### U-40 Previous depth from current depth: nearer scenery marks a surface disoccluded

- **Rule.** FSR3 reconstructs last frame's depth by writing each render pixel's current 3×3-nearest depth at its
  previous position (`uv + motion`, motion below `lerp(0.25, 0.75, saturate(depth / 100 m))` 4K px taken as 0),
  nearest winning, cleared every dispatch. Where scenery is nearer than a surface now and was behind that surface
  on screen a frame ago, its nearer depth lands on the surface, and U-41 marks the surface disoccluded although it
  was visible.
- **Raised by.** Surface depth and motion: anything that overtakes another surface in depth while crossing it on
  screen.
- **Stays triggered while.** A followed vehicle moves fast over a road: the road now between the camera and the
  vehicle was behind the vehicle's lower body a frame ago, so the vehicle's lowest band is disoccluded every frame,
  and barriers, posts and traffic passing nearer than it do the same at its sides; it shows as permanent shimmer
  on a vehicle that looks still. The thresholds assume SGL3D's units are metres.
- **Source.** AMD `fsr3/prepare_inputs.h` (`ReconstructPrevDepth`, `FindDepthExtents`), `fsr3/common.h`
  (`ReconstructedDepthMvPxThreshold`); faithful port (`sp-fidelity`).
- **Guard.** Case U9, `chase::` (`upscaled_chase`) in `tests/sgl-3d/tests/scenario_fsr_upscaling.rs`, guards the
  inputs with its scenery placed outside this geometry; it does not judge the followed shapes' lowest 0.25 m.
- **Status.** Rule.

#### U-41 Disocclusion

- **Rule.** FSR3 compares the current dilated view depth with the reconstructed previous depth (U-40) at the 4
  bilinear taps of `uv + motion` (motion below U-40's threshold taken as 0); only if every counted tap is farther now
  does it compute `1 − mean(saturate(required / difference))` with `required = 1.37e-5 × length(render size / 2) ×
  max(depths)` (about 1.3 % of depth at 1707×960), else 0. Full disocclusion sets the counter to `min(−1/3, it)`
  (two frames without history, U-46), drains locks by twice its value, removes the history's shield by `1 − d`,
  widens the kernel (U-51) and multiplies luma instability by `1 − d`. Full weight returns on the fourth frame.
- **Raised by.** Real disocclusions; U-40.
- **Stays triggered while.** U-40 fires.
- **Source.** AMD `fsr3/prepare_reactivity.h` (`ComputeDisocclusions`); faithful port (`sp-fidelity`).
- **Guard.** `a_disocclusion_recovers` (fsr3) in `tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`;
  `upscaled_disocclusion` in `tests/sgl-3d/tests/scenario_fsr_upscaling.rs`.
- **Status.** Rule.

#### U-42 Motion divergence

- **Rule.** FSR3 compares a pixel's dilated motion with this frame's dilated motion at its reprojected position:
  `(1 − saturate(|there| / |here|)) × (min/max of the two depths) × saturate(4K px / 10)`, into its reactive channel
  (U-45).
- **Raised by.** Pixels whose previous position is now covered by a slower surface; approaching scenery.
- **Stays triggered while.** The camera travels forward: the near road and roadside are marked every frame (about
  0.37 at 3 m, 0.22 at 10 m at 1.6 m a frame), which drains their locks; a followed vehicle's own pixels, at
  near-zero motion, are not.
- **Source.** AMD `fsr3/prepare_reactivity.h` (`ComputeMotionDivergence`); faithful port (`sp-fidelity`).
- **Guard.** None.
- **Status.** Rule.

#### U-44 Detected shading change

- **Rule.** FSR3 compares, per render pixel, a sorted cross of five current luma samples with five from the previous
  frame at the reprojected position, both times the current exposure, takes the smallest signed relative difference
  `1 − min/max`, averages difference and sign over half, quarter and eighth render size, and takes the largest
  `|mean difference × mean sign|` as shading change (times `ShadingChangeScale`), joined with the reactive mask in
  one channel (U-43).
- **Raised by.** Light pools sweeping the road, reflections moving differently from their surface, blinking
  signs, moving normal layers; thin lights appearing and vanishing between jitter phases.
- **Stays triggered while.** A lit road at speed: specular and reflections on the deck and passing headlights keep
  its counter below full every frame, over neighbourhoods of half-resolution pixels and coarser.
- **Source.** AMD `fsr3/shading_change_pyramid.h` (`ComputeMinimumDifference`, `SpdLoadSourceImage`),
  `fsr3/shading_change.h` (`ShadingChange`), `fsr3/prepare_reactivity.h` (`ComputeShadingChange`); faithful port
  (`sp-fidelity`).
- **Guard.** None.
- **Status.** Rule.

#### U-46 Accumulation counter

- **Rule.** FSR3 reads the previous counter at the reprojected position (0 off screen), scales it by
  `1 − shading change`, lowers it towards `min(−1/3, it)` by the disocclusion, sets it to 0 at 0.015 or below, and
  stores `saturate(it + 1/3)`; the counter is the history weight before U-47. At 0 the pixel is an initial sample:
  the 3×3 box centre with no history. A full disocclusion gives two such frames, then 1/3, 2/3 and 1; a steady
  shading change `s` settles the counter at `(1 − s) / (3 s)`.
- **Raised by.** U-39, U-41, U-43, U-44.
- **Stays triggered while.** Glass, glow and the followed vehicle's lowest band at speed never reach full
  accumulation.
- **Source.** AMD `fsr3/prepare_reactivity.h` (`UpdateAccumulation`), `fsr3/upsample.h`
  (`ComputeUpsampledColorAndWeight`), `fsr3/accumulate.h` (`InitPassData`); faithful port (`sp-fidelity`).
- **Guard.** None in SGL3D beyond the scenarios' outcomes.
- **Status.** Rule.

#### U-47 Velocity weight

- **Rule.** FSR3 caps the history weight at `lerp(counter, 0.15, saturate(4K px × VelocityFactor / 0.5))`: full at
  0.5 4K px (about 0.25 display px at 1080p); the new frame's share, `w / (history + w)` with `w` about 0.046, goes
  from about 0.04 at rest to about 0.24 in motion, a window of about four frames. It returns as soon as motion stops.
- **Raised by.** Surface motion.
- **Stays triggered while.** The whole road and scenery at speed; a followed vehicle whenever the chase camera lags
  or the body moves a quarter of a display pixel. It shows as render-resolution aliasing on moving scenery.
- **Source.** AMD `fsr3/accumulate.h` (`ComputeBaseAccumulationWeight`); faithful port (`sp-fidelity`).
- **Guard.** `following::`, `chase::` in `tests/sgl-3d/tests/scenario_fsr_upscaling.rs` (followed shapes at zero
  motion).
- **Status.** Rule. `VelocityFactor`, AMD's control for this trade-off, stays at AMD's 1 and is not exposed: a history
  weight is SGL3D's to choose, never a game field (S3D-6), and zeroing AMD's velocity factor
  in Hyperdrive raised the error on a moving craft's flat regions against a supersampled
  reference from 0.0175 to 0.020, zeroing its shading-change and reactiveness scales as well
  left it there, and with exhaust effects in view all three at zero raised it from 0.018 to
  0.055 (O-6, 2026-11-18).

#### U-48 Rectification

- **Rule.** FSR3 clamps each YCoCg component of history independently to
  `centre ± scale × σ` of the 3×3 current samples (weights
  `exp(−2.3 d²)`, uniform scale across Y, Co and Cg) with `scale = lerp(3, 1, T)`,
  `T = max(saturate(4K px / 20), saturate(0.75 − farthest depth / 20 m), 1 − counter, √reactive channel,
  shading change)`, then clamps the resulting RGB to the observed 3×3 linear RGB bounds
  unconditionally; interior history stays untouched. The history keeps at least
  `max(luma instability, lock contribution) × counter × (1 − disocclusion)` of
  its own value. With valid reprojected history, a second lower bound is the motion-limited history
  weight times `1 − max(reactivity, disocclusion)`, the sample box's luma contrast and the history
  share of the pending blend. This prevents a weak new sample clipping away a thin edge. New pixels
  and uniform samples receive no extra protection.
- **Raised by.** Motion, near depth, a low counter, marks.
- **Stays triggered while.** Anything within 15 m is always clamped tighter than distant scenery (a vehicle 3 m
  ahead at about 1.8 σ at rest); moving content at 1 σ.
- **Source.** AMD `fsr3/accumulate.h` (`RectifyHistory`) with `sp-fidelity` SDK-P39, SDK-P40 and SDK-P43.
  Uniform axis scaling preserves single-chromaticity HDR rays, and unconditional linear RGB clamping
  prevents independent YCoCg bounds from clipping positive mixed-colour channels below observed minimums.
- **Guard.** `at_rest::`, `chase::` in `tests/sgl-3d/tests/scenario_fsr_upscaling.rs`,
  `fsr_keeps_the_hue_of_hdr_filaments` in `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`,
  `fsr_quality_wire`, `fsr_quality_slat`, `fsr_quality_diagonal_convergence` in
  `tests/sgl-3d/tests/scenario_temporal_accuracy.rs`, and
  `stationary_velvet_floor_and_warm_edges_under_fsr3_quality` and
  `fsr_quality_resolves_subpixel_strips_and_bars` in `screen_space_reflections.rs`.
- **Status.** Rule. Fixed in `sp-fidelity` (`SDK-P43`): single-hue HDR filaments keep
  their exact RGB chromaticity ratio and retain bounded width without zeroing channels.

#### U-49 Luma instability

- **Rule.** Where the reprojection is on screen and the counter exceeds 0.9, FSR3 marks a pixel unstable when its
  exposed luma is more similar to an older same-sign entry of its four-frame history than to the last, times
  `(1 − saturate(4K px / 20)) (1 − disocclusion) (1 − reactive channel) (1 − shading change)`; instability shields
  history from U-48.
- **Raised by.** Oscillating luma.
- **Stays triggered while.** Nothing is rejected; moving and marked pixels have no shield.
- **Source.** AMD `fsr3/luma_instability.h` (`LumaInstability`, `ComputeLumaInstabilityFactor`); faithful port
  (`sp-fidelity`).
- **Guard.** `fsr_current_luma_reconstructs_the_affine_ramp` and
  `fsr_prior_luma_reconstructs_the_affine_ramp` in `crates/sgl-3d/src/stages/antialiasing/fsr/tests.rs`
  read the job's four entries directly.
- **Status.** Rule. Fixed in `sp-fidelity` (`SDK-P42`): `LumaInstability` reprojects
  `r_luma_history` on the unjittered grid (`fUv + fDilatedMotionVector`) without adding
  `PreviousFrameJitter()`.

#### U-50 Locks

- **Rule.** FSR3 creates a lock of strength `1 − min/max` of the 3×3 exposed luma at a ridge (no quadrant similar
  within 0.9 of the range), above 0.01, scaled by `1 − reactive channel`; it zeroes the lock for new samples and
  where `uv − motion` leaves the screen, lowers it by `2 × max(shading change, reactive channel, disocclusion)` and
  by `0.1 / phase count` a frame, caps it at 2, and shields history by `saturate(lock − 1)`.
- **Raised by.** U-41, U-42, U-43, U-44, U-45.
- **Stays triggered while.** Marked materials, glass, glow, the near road at speed and the followed vehicle's lowest
  band carry no locks.
- **Source.** AMD `fsr3/prepare_reactivity.h` (`ComputeThinFeatureConfidence`), `fsr3/accumulate.h`
  (`UpdateLockStatus`); faithful port (`sp-fidelity`).
- **Guard.** None.
- **Status.** Rule.

#### U-51 Kernel bias

- **Rule.** FSR3 narrows the current frame's kernel from `min(1.99, display/render)` towards
  `max(1, 0.3 × (1 + that))` as `min(1 − 0.5 × disocclusion, 1 − shading change, saturate(5 × history weight))`
  falls.
- **Raised by.** U-41, U-43, U-44, U-47 (history weight 0.15 gives 0.75).
- **Stays triggered while.** Everything moving.
- **Source.** AMD `fsr3/upsample.h` (`ComputeMaxKernelWeight`, `ComputeUpsampledColorAndWeight`); faithful port
  (`sp-fidelity`).
- **Guard.** None.
- **Status.** Rule.

### Constants and flags left at AMD's defaults

#### U-52 AMD defaults SGL3D keeps

- **Rule.** SGL3D never calls `ffxFsr3UpscalerSetConstant`, so FSR3 runs with `VelocityFactor` 1 (U-47),
  `ReactivenessScale` 1 (U-43), `ShadingChangeScale` 1 (U-44), `AccumulationAddedPerFrame` 1/3 and
  `MinDisocclusionAccumulation` −1/3 (U-46). FSR3 does not set automatic exposure (SGL3D supplies the tone map's,
  U-16), motion-vector jitter cancellation (its motion is unjittered), display-resolution motion vectors, dynamic
  resolution (a constant SDK 1.1.4 does not read; SGL3D resets instead, U-4) or debug checking, and FSR3's
  `DRAW_DEBUG_VIEW` dispatch flag is never set, so AMD's view of motion, locks, depth, disocclusion, shading change
  and reactivity is unavailable.
- **Raised by.** Every FSR frame.
- **Stays triggered while.** Always.
- **Source.** AMD `ffx_fsr3upscaler.h` defaults; faithful port (`sp-fidelity: src/fsr3upscaler/component.rs`).
  Code: `crates/sgl-3d/src/stages/antialiasing/fsr.rs` (`Fsr::new`, `Fsr::dispatch`).
- **Guard.** None.
- **Status.** Rule. The constants and dispatch flags stay at AMD's defaults and none is exposed: thresholds, history
  weights and other internals are SGL3D's to choose, never game fields (S3D-6), and zeroing
  AMD's velocity factor in Hyperdrive raised the error on a moving craft's flat regions
  against a supersampled reference from 0.0175 to 0.020, zeroing its shading-change and
  reactiveness scales as well left it there, and with exhaust effects in view all three at
  zero raised it from 0.018 to 0.055 (O-6, 2026-11-18).
