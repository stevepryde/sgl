# SGL3D temporal history: shadows

Part of the [SGL3D temporal history register](../sgl3d-history.md).

## Shadows

The ray-traced shadow stage keeps a screen-space history: for every word of four slots that holds
a light, the AMD denoiser's moments and filter history ([D-101](../decisions.md)). The
local-light atlas keeps a cache of shadow faces, which it redraws exactly when what a face shows
changes, so its rules cost time rather than history. Shadow-map filtering keeps no history but
relies on the antialiasing to resolve its per-frame rotation. In a continuously running game,
the rules tripped most are the slot restarts of local lights at the frustum's edge (S-6)
and the uniform-tile resets of moving penumbrae (S-23).

### Ray-traced shadows: stage and slot restarts

#### S-1 Renderer reset restarts the stage

- **Rule.** When the frame's history is not valid (the view's one reset: `camera_cut`, a
  resize that changed the targets, another `Scene`), the ray-traced shadow stage sets its frame
  count to 0, so every lane of every word's denoiser chain starts with zero moments and its current
  value as history, over the whole stage, and the trace's turn starts again (S-37). The previous
  frame is forgotten even in a frame the stage does not run. Accumulation resumes the next frame;
  the denoiser's history weight reaches its 0.05 floor after 8 frames (S-22).
- **Raised by.** Camera cuts, resizes, scene switches.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own wiring of Wicked Engine's first-frame clear.
  Code: `src/stages/shadows/traced.rs` (`TracedShadows::encode`).
- **Guard.** `a_slot_whose_light_changed_and_a_camera_cut_restart_its_history`
  (`src/stages/shadows/traced/tests.rs`).
- **Status.** Rule.

#### S-2 A frame the stage did not run restarts it

- **Rule.** When the frame's history count is not one more than that of the last frame the stage
  ran, the stage restarts as in S-1. The stage does not run, and so breaks the sequence, in a frame
  without hardware rays (`ctx.hardware_rays` absent, including a frame whose acceleration
  structures fail to prepare), with `Settings::ray_traced_shadows` off, or whose slots hold no
  light (`renderer::effective::shadow_stages`: no shadowed directional light and no placed casting
  local light). Once it has not run for `denoise::IDLE_FRAMES` (120) frames it lets go of its
  targets and the groups that bind them (#1019), and the next frame that runs it makes them again
  (S-3), a restart all the same.
- **Raised by.** The only casting light's shadow opacity crossing 0.001, toggling the setting,
  acceleration-structure preparation failing.
- **Stays triggered while.** Nothing in steady play; a caster whose shadow opacity flickers about
  0.001, or intermittent preparation failures, restart the stage each time.
- **Source.** SGL3D's own. Code: `src/stages/shadows/traced.rs` (`TracedShadows::encode`),
  `src/renderer/effective.rs` (`shadow_stages`).
- **Guard.** `the_stage_lets_go_of_its_targets_once_it_has_not_run_for_its_idle_frames`
  (`src/stages/shadows/traced/tests/resources.rs`), for the restart after the targets go.
- **Status.** Rule.

#### S-3 Render-size change restarts the stage

- **Rule.** When the render size differs from the size the stage's targets were made at, the stage
  makes new targets, forgets its bind groups and restarts as in S-1.
- **Raised by.** Resize, FSR quality or scene-resolution changes (which also raise the view's reset).
- **Stays triggered while.** Nothing: it needs a size change.
- **Source.** SGL3D's own. Code: `src/stages/shadows/traced.rs` (`TracedShadows::encode`).
- **Guard.** None.
- **Status.** Rule.

#### S-5 Directional slot restart

- **Rule.** When the shadowed directional light's index in `FrameInput::directional_lights` differs
  from the last frame's, or a shadowed directional light returns after a frame without one (its
  `shadow_opacity` at or below 0.001 counts as none), slot 0 sets its restart bit and takes its
  current trace and a denoiser first frame. Recovery as S-1 for that slot.
- **Raised by.** The game reordering or replacing its directional lights; a shadow fading through 0.001.
- **Stays triggered while.** Nothing, unless the game rebuilds its directional light list in a
  varying order every frame.
- **Source.** SGL3D's own; Wicked's slot is a light's index in its sorted entity array.
  Code: `src/stages/shadows/traced/slots.rs` (`Slots::assign`, `SlotLights::fill`).
- **Guard.** `a_light_keeps_its_slot_while_eligible_and_a_freed_slot_goes_to_the_best_ranked`
  (`src/stages/shadows/traced/slots.rs`).
- **Status.** Rule.

#### S-6 A local light that leaves the ranking frees its slot and restarts on return

- **Rule.** When a local light held in slots 1 to 15 is absent from the camera's eligible lights for a
  frame, it frees its slot at once; a light without a slot takes the lowest free slot, sets that
  slot's restart bit and its lane starts with a denoiser first frame (S-16).
  A light returning after a frame away is such a light: it takes its own slot again where no lower
  slot is free. A held light leaves the ranking when its range sphere no longer reaches the
  camera's frustum, or by a change of the game's: it stops casting or is turned off, its range falls
  to the local shadow near plane or its shadow opacity to 0.001. Changes of rank,
  atlas overflow (S-33) and skipped placement (S-36) leave its slot intact.
  A replacement light reusing a scene index is a new occupant.
  A light whose range does not reach the view lights no pixel on
  screen, so every pixel it lights on its return was off screen or hidden the frame before, and its
  slot's history there, whether the slot was left empty or kept tracing it while it was away, is
  another surface's or the screen edge's; after a change of the game's, it records other lighting.
  Recovery as S-1 for that slot.
- **Raised by.** The camera turning so a light's range sphere grazes the frustum edge; a fading
  shadow; the game toggling a light's casting.
- **Stays triggered while.** A swaying chase camera keeps a light at the frustum edge leaving and
  re-entering: each re-entry restarts its slot, which costs the pixels it lights again nothing they
  would not lose as disocclusions. It re-enters the lowest free slot, so where another light took
  its slot meanwhile it may move to another word, which filters it the same way.
- **Source.** SGL3D's own. Godot's shadow atlas (b130438 `light_storage.cpp`,
  `_shadow_atlas_find_shadow`) keeps an absent light's slot until another light needs it, which
  serves its maps, whose contents stay valid while the light is away; a screen-space history does
  not. Measured by the guard below: with the slot kept for the light, traced or empty while it was
  away, and taken back without a restart, the slot it returned to differed from a camera cut's at
  5552 of 16384 pixels; with the restart, at none. Code: `src/stages/shadows/traced/slots.rs`
  (`Slots::assign`), `src/stages/shadows/local/plan.rs` (`gather_candidates`).
- **Guard.** `a_light_absent_for_a_frame_returns_to_the_lowest_free_slot_and_restarts_it`,
  `a_light_keeps_its_slot_while_eligible_and_a_freed_slot_goes_to_the_best_ranked`,
  `more_lights_than_slots_fill_them_in_rank_order` (`src/stages/shadows/traced/slots.rs`);
  `a_light_that_leaves_the_view_restarts_its_slot_when_it_returns`
  (`src/stages/shadows/traced/tests/history.rs`);
  `a_denoised_slot_keeps_its_light_s_history_and_restarts_alone` (`src/stages/shadows/traced/tests.rs`).
- **Status.** Rule. Settled from B-11 (2026-11-18): the restart it described loses no usable history.

S-7 and S-39 were retired by [D-204](../decisions.md).

#### S-8 A word's shape change keeps its first slot

- **Rule.** Each word's chain runs four lanes while any of its slots after the first holds a light,
  one lane (the word's first slot) otherwise, and none while the word holds no light; every shape
  of a word shares the word's targets, so its first slot continues and a light joining a later slot
  is a newcomer with its restart bit (S-6). A word that holds no light keeps its targets for
  `denoise::IDLE_FRAMES` (120) frames, counting frames the stage does not run, then lets go of
  them (D-146); the next light to take one of its slots carries a restart bit, so neither its stale
  moments nor those of targets made again are read. A
  change of `Settings::ray_traced_shadow_quality` changes only the number of filter passes and
  keeps every history.
- **Raised by.** Local lights joining or leaving a word's slots.
- **Stays triggered while.** Nothing beyond S-6.
- **Source.** SGL3D's own (D-101, D-146). Code: `src/stages/shadows/traced/denoise.rs`
  (`Shape::of`, `Targets::hold`, `Targets::idle`), `src/stages/shadows/traced.rs`
  (`TracedShadows::encode`).
- **Guard.** `the_directional_light_keeps_its_history_across_the_denoiser_s_shapes`,
  `a_denoised_slot_keeps_its_light_s_history_and_restarts_alone`
  (`src/stages/shadows/traced/tests.rs`),
  `a_word_lets_go_of_its_targets_once_its_lights_have_been_gone_for_its_idle_frames`
  (`src/stages/shadows/traced/tests/resources.rs`).
- **Status.** Rule.

### Ray-traced shadows: AMD denoiser (every slot holding a light)

#### S-16 A lane's first frame

- **Rule.** When the stage's frame count is 0 or the lane's slot has its restart bit, the tile
  classification reads that lane's previous moments as zero and takes its current value as its
  reprojected history. Recovery as S-22.
- **Raised by.** S-1 to S-6.
- **Stays triggered while.** Nothing: one frame.
- **Source.** Modified: Wicked Engine clears its resources on its first frame; SGL3D restarts per lane.
  Code: `src/stages/shadows/traced/traced_denoise_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_IsFirstFrame`, `FFX_DNSR_Shadows_ReadPreviousMomentsBuffer`).
- **Guard.** `a_slot_whose_light_changed_and_a_camera_cut_restart_its_history`,
  `each_denoised_slot_keeps_its_own_history` (`src/stages/shadows/traced/tests.rs`).
- **Status.** Rule.

#### S-17 Off-screen reprojection is a disocclusion

- **Rule.** When the reprojected UV is not strictly inside (0, 1), the tile classification discards
  the pixel's previous moments (its sample count restarts at 1); the reprojected value is still read
  at the clamped edge and clamped by S-20.
- **Raised by.** Camera motion at the frame's edges.
- **Stays triggered while.** Nothing: edge pixels, one frame each.
- **Source.** AMD FidelityFX Denoiser `ffx_denoiser_shadows_tileclassification.h`
  (`FFX_DNSR_Shadows_IsDisoccluded`), faithful. Code:
  `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl` (`FFX_DNSR_Shadows_IsDisoccluded`).
- **Guard.** None.
- **Status.** Rule.

#### S-18 The denoiser's expected-depth test

- **Rule.** The tile classification compares the stage's stored last-frame linear depth at
  `previous_uv + jitter_delta` (taking the smaller discrepancy between the nearest texel and,
  over four continuous receiver taps, the plane-exact bilinear depth — harmonic under
  perspective, linear under orthographic — while keeping `history_uv = uv - velocity` on the
  stable unjittered grid, D-152, #1024) with the depth the pixel's surface is expected to have had from the last
  frame's camera (its linear depth plus the G-buffer's depth motion, M-2; the camera's
  reprojection of its point under an orthographic projection; none where the depth motion is
  invalid, which the stage says beside the depth). Where it has none, or `|stored − expected|`
  is at least `mix(0.01, 0.1, saturate(1 − dot(view, N))⁸) · scale`, N the tracing pixel's
  shading normal and `view` the unit vector back along its view ray, toward the eye under a
  perspective projection and along the camera's axis under an orthographic one (1% of the
  scale facing the view, 10% edge on and wherever N faces away from the view), it
  discards the previous moments over that tracing pixel, for every lane: the sample count
  becomes 1, the variance is boosted fifteenfold, and the blend takes about 94% of the current
  single ray. Accumulation resumes when the test passes, reaching its 0.05 floor 8 frames
  later. The scale is the length a pixel's span follows. Under a perspective projection it is
  `|expected|`, the depth's magnitude. Under an orthographic one it is the view's extent, the
  smaller of its width and height in metres: the depth there is the distance from the
  camera's plane, which the picture does not depend on, so the tolerance is the same at every
  depth and wherever along its axis the game puts the eye. A linear depth is a depth whatever
  its sign: an orthographic camera's near plane may lie behind it, and the receivers between
  the two hold negative depths. The only depth that is no surface is the sky's
  (`TRACED_SKY_DEPTH`), which a texel the trace found no receiver at stores, and which is
  within no receiver's tolerance.
- **Raised by.** Disocclusions: under a perspective camera, a surface revealed behind one more
  than about 1% of its depth nearer (10% where it is seen edge on or its shading normal faces
  away), and a surface on or behind the previous camera; under an orthographic camera, a
  surface revealed behind one more than 1% of the view's extent nearer (10% likewise), and a
  surface that moves that far along the view axis in a frame; the background at a moving
  occluder's edge (S-19).
- **Stays triggered while.** Nothing in steady play: a vehicle the camera follows and still scenery
  under camera travel keep their moments, and a panned orthographic view keeps them at its
  plane as away from it.
- **Source.** AMD FidelityFX Denoiser `ffx_denoiser_shadows_tileclassification.h`
  (`FFX_DNSR_Shadows_IsDisoccluded`), modified: upstream, and Wicked Engine's
  `rtshadow_denoise_tileclassificationCS.hlsl` through the camera reprojection matrix it supplies,
  reprojects the pixel's current point through the camera, which holds for a still surface alone and
  rejected the moments of a surface the camera follows in every frame it travelled along its view by
  more than about 1% of the surface's depth (a vehicle 5 m ahead at 3 m/s at 60 fps), and Wicked's
  temporal blend, which SGL3D no longer ports (D-101), compared depths against an absolute metre (B-7);
  SGL3D takes the surface's own expected depth, NRD's 2.5D motion, as ambient occlusion and the
  reflections take it, and a surface with none is disoccluded. Upstream also leaves
  `1 − dot(view, N)` unbounded (`ffx_denoiser_shadows_tileclassification.h` 116–117), so a
  shading normal facing away from the view, a normal map's tilt on a surface seen at a grazing
  angle, widened the tolerance to 231% of the depth at a dot of −0.5 and 23 times the depth at −1,
  and a surface revealed there kept the moments of whatever had covered it; SGL3D holds it at
  edge on's 10% ([D-118](../decisions.md)). Upstream divides the difference by the expected depth,
  takes the view vector toward the eye, and SGL3D's callback gave a depth of 0 for none, all of
  which hold only in front of the camera: a receiver behind an orthographic camera's plane never
  kept its moments. SGL3D says whether a surface has an expected depth apart from its value,
  takes the tolerance from its magnitude and the view vector along the pixel's view ray
  ([D-134](../decisions.md)). A share of the depth also holds only where a pixel's span grows with
  it: under an orthographic camera it fell to nothing at the camera's plane, where receivers
  restarted in every frame of a pan, and grew without bound behind a camera set far back, where
  a revealed surface kept what had covered it. SGL3D takes the view's extent there, as NRD takes
  it for such a view's frustum size (NVIDIA-RTX/NRD 5a28bc7 `Shaders/Common.hlsli`
  `GetFrustumSize`, its `SIGMA_TemporalStabilization.cs.hlsl` scaling the disocclusion threshold
  by it; consulted for the practice, no code taken), with AMD's fractions
  ([D-136](../decisions.md)). Code:
  `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_IsDisoccluded`), `src/stages/shadows/traced/traced_denoise_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_GetPreviousLinearDepth`, `FFX_DNSR_Shadows_GetViewDirection`,
  `FFX_DNSR_Shadows_GetDepthToleranceScale`),
  `src/stages/shadows/traced/traced_common.wgsl` (`traced_previous_depth`, `TRACED_SKY_DEPTH`,
  `traced_view_extent`).
- **Guard.** `a_surface_the_camera_follows_keeps_its_shadow_history`,
  `still_scenery_keeps_its_shadow_history_as_the_camera_travels_toward_it`,
  `a_surface_revealed_behind_a_near_one_takes_no_history`
  (`src/stages/shadows/traced/tests/history.rs`), each for slot 0 and slot 4; the tolerance's
  10% bound, `a_normal_facing_away_from_the_view_widens_the_depth_tolerance_to_a_tenth_and_no_further`
  (the same file), for slot 1 and slot 4; behind an orthographic camera's plane,
  `receivers_behind_an_orthographic_camera_s_plane_are_denoised_as_those_in_front` (slots 0 and 1);
  an orthographic camera's scale,
  `an_orthographic_camera_s_depth_tolerance_is_a_hundredth_of_its_view_s_smaller_side` (slot 4)
  and `a_panned_orthographic_view_keeps_its_shadow_history_wherever_its_eye_stands` (slots 0
  and 1, the same file).
- **Status.** Rule.

#### S-19 Velocity of the nearest depth in the quad

- **Rule.** The tile classification reprojects each pixel by the motion of the nearest-depth pixel
  of its 2×2 quad, so at an occluder's edge the background takes the occluder's motion, reads
  another surface's history and usually fails S-18.
- **Raised by.** Edges of moving occluders.
- **Stays triggered while.** Nothing beyond the edge pixels of moving objects.
- **Source.** AMD FidelityFX Denoiser (`FFX_DNSR_Shadows_GetClosestVelocity`), faithful; quad reads
  through workgroup memory. Code: `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_GetClosestVelocity`).
- **Guard.** None.
- **Status.** Rule.

#### S-20 History clamped to ±0.5σ of the local neighbourhood

- **Rule.** For every receiver, the tile classification clamps the reprojected history to the
  mean ± 0.5 deviations of the 17×17 Gaussian neighbourhood of this frame's hit bits
  (`KERNEL_RADIUS` 8), per pixel and lane.
- **Raised by.** Shadow motion and ray noise.
- **Stays triggered while.** Always active; in penumbrae the narrow box keeps the history moving
  with the noise, upstream's intended behaviour.
- **Source.** AMD FidelityFX Denoiser (`FFX_DNSR_Shadows_TileClassification`), faithful. Code:
  `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl` (`FFX_DNSR_Shadows_TileClassification`).
- **Guard.** `every_denoised_slot_matches_a_cpu_oracle_away_from_its_edges`
  (`src/stages/shadows/traced/tests.rs`), indirectly.
- **Status.** Rule.

#### S-21 Sample-count damper

- **Rule.** The tile classification multiplies both the sample count and accumulated squared deviation by `exp(−d² / 20)`, where
  `d = (history − mean) / max(0.5σ, 0.001)` over the same neighbourhood, per pixel and lane.
  Where the neighbourhood is uniform (σ near 0), any history deviation above about 0.003 drives the
  count to nearly 0. The count recovers by 1 a frame.
- **Raised by.** Shadow changes; small differences between a uniform region's history and mean.
- **Stays triggered while.** Mostly hidden: fully uniform tiles are skipped (S-23).
- **Source.** AMD FidelityFX Denoiser, modified to discount the squared-deviation sum with its sample weight. Code:
  `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl` (`FFX_DNSR_Shadows_TileClassification`).
- **Guard.** `changing_shadow_coverage_keeps_variance_bounded` (`src/stages/shadows/traced/tests/history.rs`).
- **Status.** Rule.

#### S-22 History weight and variance boost

- **Rule.** The tile classification blends towards the current value by
  `mix(0.05, 1, sqrt(max(8 − count, 0) / 8))` and boosts the variance by `max(16 − count, 1)` while
  the count is below 16 (variance 1 at count 1). A count below 8 follows the current value quickly;
  from 8 on, 5% of the current value enters each frame.
- **Raised by.** Every restart or rejection above lowers the count.
- **Stays triggered while.** Not a trigger: the ramp lasts 8 frames after each restart.
- **Source.** AMD FidelityFX Denoiser, faithful. Code:
  `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl` (`FFX_DNSR_Shadows_TileClassification`).
- **Guard.** None.
- **Status.** Rule.

#### S-23 Uniform tiles reset their moments

- **Rule.** When an 8×8 group's region of hit masks (three 8×4 tiles across, rows −2 to +3, about
  24×24 tracing pixels) is all lit or all shadowed for a lane, or the group holds no receiver, the
  tile classification writes the tile as cleared: value 0 or 1, variance 0, moments with count 1 for
  a receiver and 0 otherwise. The tile's history is discarded each frame it is uniform; a penumbra
  entering it starts from count 1 (S-22). The filter passes run over the groups with a lane that
  is not cleared alone, which the tile classification lists for their indirect dispatches; a group
  cleared for every lane takes from the classification what those passes wrote it, its value in
  the filtered history the next frame reads and in the denoised visibility, so a listed group's
  neighbours read as they did (#1079).
- **Raised by.** Fully lit or fully shadowed areas; moving shadows entering them.
- **Stays triggered while.** Always in uniform areas, invisibly; a moving penumbra edge entering a
  lit area is noisy for its first frames.
- **Source.** AMD FidelityFX Denoiser (`FFX_DNSR_Shadows_ClearTargets`), faithful; the per-lane vote
  is SGL3D's. Code: `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_TileClassification`, `FFX_DNSR_Shadows_ClearTargets`),
  `src/stages/shadows/traced/traced_denoise_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_WriteMetadata`, `FFX_DNSR_Shadows_WriteClearedResults`),
  `src/stages/shadows/traced/ffx_denoiser_shadows_filter.wgsl` (`FFX_DNSR_Shadows_FilterSoftShadowsPass`),
  `src/stages/shadows/traced/denoise.rs` (`Denoiser::encode`).
- **Guard.** `every_denoised_slot_matches_a_cpu_oracle_away_from_its_edges`
  (`src/stages/shadows/traced/tests.rs`), indirectly.
- **Status.** Rule.

#### S-24 Sample count kept in half precision

- **Rule.** The moments are stored in RGBA16F, so the sample count stops growing near 2048; the
  history weight already floors at count 8, so this changes nothing visible.
- **Raised by.** Long accumulation.
- **Stays triggered while.** Nothing visible.
- **Source.** Modified: Wicked Engine keeps R11G11B10. Code: `src/stages/shadows/traced/denoise.rs`
  (`Targets::new`).
- **Guard.** None.
- **Status.** Rule.

#### S-25 A frame not finished leaves the stage's history as its last finished frame left it

- **Rule.** A frame not finished leaves the stage's history as its last finished frame left it:
  the stage keeps its run (frame count and the half of each pair it writes), its slots' lights
  and its seed as that frame left them
  (`Kept<TracedKept>`), so a frame rendered again assigns the same slots, draws with the same
  seed and reads and writes the same halves. `Slots::assign` works from the kept copy. A stage
  that did not run in the last finished frame keeps nothing and restarts as in S-1. Every GPU
  history the stage keeps is a pair indexed by its run: each word's denoiser moments and filter
  history, which its first filter pass writes and the next frame's tile
  classification reads (`denoise::Targets::history`, where Wicked keeps one texture,
  `rtshadow.scratch[i][1]`), so a frame whose commands were submitted and a frame whose encoder
  was dropped leave the frame rendered again the same history.
- **Raised by.** A game that renders a frame and abandons or re-renders it.
- **Stays triggered while.** Nothing.
- **Source.** SGL3D's own. Code: `src/stages/shadows/traced.rs` (`TracedShadows::encode`,
  `TracedShadows::settle`), `src/stages/shadows/traced/denoise.rs` (`Targets`,
  `Denoiser::encode`), `src/view/history.rs` (`Kept`).
- **Guard.** `the_shadow_mask_survives_an_unfinished_frame` (`src/stages/shadows/traced/tests.rs`,
  its encoder dropped and its commands submitted).
- **Status.** Rule.

#### S-26 Per-frame ray draw

- **Rule.** The trace draws a new point on each light every frame from a 64×64 Hilbert-curve
  spatial R2 Cranley-Patterson shift combined with a permuted 2D Sobol `(0, 2)` sequence in
  the stage's own seed, which advances every frame the stage runs (D-152, #1024). It drops no
  history; it is the noise every rule above must absorb, shown raw wherever S-18 rejects.
- **Raised by.** Every frame.
- **Stays triggered while.** Always.
- **Source.** Low-discrepancy Hilbert-R2 + permuted Sobol2 replacing `hash33_unit` (#1024).
  Code: `src/stages/shadows/traced/traced_trace.wgsl` (`traced_cast`, `traced_random`).
- **Guard.** `soft_shadow_sampling_is_unbiased_and_low_variance`
  (`src/stages/shadows/traced/tests/edges.rs`).
- **Status.** Rule.

#### S-37 A texel's rays turn over its block's pixels

- **Rule.** Each tracing texel stands for one pixel of its 2×2 block (`traced_block_choice`),
  whose linear depth, shading normal and motion the denoiser takes for it in every frame, and
  casts its rays from one pixel of that pixel's surface in the block a frame, its own depth and
  normals: by the stage's frame count modulo 4, the pixel it stands for, then the one diagonal
  to it, the one beside it in x and the one beside it in y; where that pixel is no receiver of
  the same surface (`traced_closeness`, 0.4995 m of linear depth), the first that is of those
  beside it in x, beside it in y and diagonal to it, so a surface that holds two of the block's
  pixels takes each in two frames of four and one that holds three takes one of them twice. A
  pixel of another surface is never the texel's: the upsample's search gives it its own
  surface's shadow (`traced_upsample.wgsl`). It drops no history: what the denoiser compares
  and reprojects is the same in every frame of a turn, and the turn is one more source of the
  per-frame variation S-26 describes, which the history averages, so a texel's history holds
  its block's mean. The history is reprojected from the texel's centre, the block's centre, as
  AMD's classification reprojects it, and the upsample places each texel there (2q + 0.5 in
  pixels: pixel p takes texels (p + 1) / 2 − 1 and the next at 3/4 and 1/4 for an even p, 1/4
  and 3/4 for an odd one). A restart (S-1 to S-6, frame count 0) casts from the pixel each texel
  stands for; a slot restarted alone in a frame whose count is not a multiple of 4 starts from
  another pixel of the turn. A hard edge across a block flickers by the history's blend of each
  frame's ray at the 0.05 floor (S-22), clamped (S-20): settled and still, a pixel's mask moves
  a few hundredths of the step at most (0.15 at a shadow thinner than a block), never most of
  it, as a texel whose history were rejected would.
- **Raised by.** Every frame.
- **Stays triggered while.** Always.
- **Source.** SGL3D's own ([D-145](../decisions.md), #939): Wicked Engine traces one point a block
  every frame, so a hard shadow is sampled at half resolution, its diagonal edges stair-stepping
  in 2-pixel blocks and a shadow thinner than a block breaking into dashes. Kajiya turns the
  pixel its half-resolution passes take over a block's four by the frame's index
  (EmbarkStudios/kajiya 9fdec0f `assets/shaders/inc/frame_constants.hlsl` `hi_px_subpixels`,
  MIT/Apache-2.0; read for the practice, no code taken), whatever surface each holds; SGL3D
  keeps a texel to its surface, so the denoiser's depth test sees one surface a texel. Code:
  `src/stages/shadows/traced/traced_trace.wgsl` (`TRACED_BLOCK_TURN`, `traced_block_turn`,
  `traced_pixel`), `src/stages/shadows/traced/traced_upsample.wgsl`.
- **Guard.** `a_thin_diagonal_shadow_settles_on_its_full_resolution_edge`
  (`src/stages/shadows/traced/tests/edges.rs`, slots 0 and 1, perspective and orthographic,
  still and panning, and how far a still view's mask moves in a frame);
  `the_mask_matches_a_cpu_oracle_of_occlusion` (every block's four pixels
  over a turn) and `history_follows_the_camera_and_odd_pixels_take_the_texels_about_them` (the
  upsample's grid) (`src/stages/shadows/traced/tests.rs`).
- **Status.** Rule.

#### S-38 The previous moments follow the history's point

- **Rule.** The tile classification stores each lane's mean (layer 0), normalized spread
  `clamp(s / count, 0, 0.25)` (layer 1, Popoviciu's bound for binary visibility), and sample
  count (layer 2) in `Rgba16Float` layers, and reads them where it reads the history
  (`history_uv`: the texel's centre less its quad's nearest-depth motion, S-19). At exact
  integer texel centres (still views and whole-texel moves) it takes a 3-`textureLoad` exact
  fast path. Under sub-pixel motion it reads mean and normalized spread via Jimenez's 5-tap
  hardware-bilinear Catmull-Rom filter (algebraically equivalent to the cornerless 4×4
  Catmull-Rom kernel, each clamped to its bound) and count via 1-tap hardware bilinear (11
  hardware-filtered fetches total, zero loops, zero per-tap divisions), reconstructing
  `s = spread * count`. It drops no history: it decides where the kept moments come from.
- **Raised by.** Every frame a receiver keeps its moments (S-17 and S-18 not raised).
- **Stays triggered while.** Always.
- **Source.** Modified ([D-147](../decisions.md), #1015; refined by [D-155](../decisions.md), #1026):
  AMD FidelityFX Denoiser `ffx_denoiser_shadows_tileclassification.h`, through Wicked Engine's
  callback, loads the moments at the texel `history_uv` falls in (`history_pos`), which trails
  slow sub-pixel pans by about a pixel. Plain 3-tap bilinear diffuses moments upwind (`-0.27`
  to `-0.38` px ahead at `0.2 px/f`), and a 2-layer Bernoulli reconstruction
  `spread = m * (1 - m)` injects spatial-gradient variance across hard edges (`-0.23` to
  `-0.28` px ahead). Storing normalized `spread` in layer 1 enables Jimenez's 5-tap
  hardware-bilinear Catmull-Rom ("Filmic SMAA", SIGGRAPH 2016; NRD SIGMA
  `BicubicFilterNoCorners`, read for the practice, no code taken), replacing the 36-load
  nested loop with 3 loads at rest and 11 hardware fetches under sub-pixel motion while
  keeping full 11-bit fp16 precision for `spread`. Code:
  `src/stages/shadows/traced/traced_denoise_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_ReadPreviousMomentsBuffer`, `FFX_DNSR_Shadows_WriteMoments`),
  `src/stages/shadows/traced/denoise.rs` (`Denoiser::linear`),
  `src/stages/shadows/traced/ffx_denoiser_shadows_tileclassification.wgsl`
  (`FFX_DNSR_Shadows_TileClassification`).
- **Guard.** `a_thin_diagonal_shadow_settles_on_its_full_resolution_edge`,
  `a_thin_diagonal_shadow_tracks_still_and_panning_under_taa_jitter` and
  `subpixel_moments_fetch_tracks_diagonal_strip_across_pan_speeds`
  (`src/stages/shadows/traced/tests/edges.rs`); `changing_shadow_coverage_keeps_variance_bounded`
  (`src/stages/shadows/traced/tests/history.rs`); a whole-texel move,
  `history_follows_the_camera_and_odd_pixels_take_the_texels_about_them`
  (`src/stages/shadows/traced/tests.rs`).
- **Status.** Rule.

### Local-light shadow atlas cache

These rules redraw a cached face exactly; they cost time, not history.

#### S-27 Whole cache stale

- **Rule.** When the scene differs, a finished frame's static edits went unexamined (the cache's
  last examined count plus one is below the scene's finished count) or the slot count changes, the
  cache forgets every slot and light view, and every face is redrawn.
- **Raised by.** Scene switches; a finished frame without the shadow plan.
- **Stays triggered while.** Nothing: one frame.
- **Source.** SGL3D's own. Code: `src/stages/shadows/local/cache.rs` (`Cache::begin`).
- **Guard.** `unfinished_frames_leave_nothing_reusable`, `shadow_records_follow_changes_and_dropped_frames`
  (`src/stages/shadows/local/tests.rs`).
- **Status.** Rule.

#### S-28 An unfinished frame's faces are not reusable

- **Rule.** A face drawn in a frame that is not finished holds nothing reusable; the next frame draws it again.
- **Raised by.** Abandoned frames.
- **Stays triggered while.** The game abandons frames.
- **Source.** SGL3D's own. Code: `src/stages/shadows/local/cache.rs` (`Cache::draw`, `Cache::finish`).
- **Guard.** `unfinished_frames_leave_nothing_reusable` (`src/stages/shadows/local/tests.rs`).
- **Status.** Rule.

#### S-29 Static layer key

- **Rule.** A face redraws its static layer when its `FaceKey` differs at all from the one it holds:
  light, `LightView` (position, range, shape), face, visibility mask, the materials' caster revision,
  what the shaders of static casters reaching the face read (the frame's `elapsed_seconds` exactly,
  where a shader reads time, the view's resolved primary sun bits where an alpha-masked shader's
  `material_surface` reads `sun_dir` or `sun_color`, and parameter revisions) and the material-map
  constants.
- **Raised by.** Caster material edits, visibility-mask changes, the clock, and primary directional
  light changes for sun-reading masked casters.
- **Stays triggered while.** Every frame for a face reached by a static caster whose shader reads
  time (cost only).
- **Source.** SGL3D's own, after Unreal's and HDRP's cached shadow maps (documentation only) and
  Godot's `is_animated()`. Code: `src/stages/shadows/local/plan.rs` (`Plan::place`).
- **Guard.** `shader_driven_casters_redraw_when_their_shaders_inputs_change`,
  `casters_whose_shaders_ignore_the_time_keep_their_shadows_as_it_passes`,
  `primary_sun_updates_masked_shadow_coverage` (`src/stages/shadows/local/tests.rs`).
- **Status.** Rule.

#### S-30 Moving casters changed

- **Rule.** A face copies its static layer and redraws its moving casters when its list of moving
  casters differs: one entered or left, its pose (exact matrix equality), geometry, deformation
  revision, or its shaders' inputs (including resolved primary sun bits for sun-reading masked
  casters) and shader data changed, or what its casters take of its
  material override (`Instance::cast_override`): whether it fades it, which takes its opaque
  meshes out of every shadow, and the override itself where its model has a masked mesh, whose
  cut-out takes its alpha.
- **Raised by.** Any moving instance in the light's range that changes pose, or whose material
  override begins or ends a fade.
- **Stays triggered while.** Traffic or any animated moving instance is in range (cost only).
- **Source.** SGL3D's own. Code: `src/stages/shadows/local/plan.rs` (`Plan::place`).
- **Guard.** `point_light_shadows_follow_current_opaque_blockers`,
  `a_frame_in_which_nothing_moved_in_range_draws_no_shadows`,
  `an_instance_its_override_fades_casts_no_shadow_from_its_next_frame` (`src/stages/shadows/local/tests.rs`),
  `a_face_is_drawn_once_to_erase_a_shadow_and_never_for_a_mover_that_casts_none` (`src/stages/shadows/local/plan.rs`),
  `primary_sun_updates_masked_shadow_coverage` (`src/stages/shadows/local/tests.rs`).
- **Status.** Rule.

A frame face also redraws when an eligible scatter range enters or leaves it or its
depth-affecting inputs change. View-dependent scatter contributes to the frame face alone.
Copying the static layer after the last scatter caster leaves erases its old shadow.
Guard: `scatter_local_faces_erase_departed_casters`.

#### S-31 A moved light draws everything and keeps no static layer

- **Rule.** Compare a light's `LightView` with the last finished frame's, even if that
  frame skipped atlas placement (S-36). If it changed, every requested face
  draws every caster into the frame atlas, no static layer is kept, and its shadow record carries
  `layers` 0. A reflection ray hit reads static layers and gets no local shadow
  from that light. A live specular probe refresh draws both kinds of caster
  into its own atlas and marks each placed face held. Static edits stale
  that cache by edit count, including those retired between refreshes. A baked specular
  probe capture plans its own static layers (`Plan::prepare_capture`), independent
  of the frame's moving-light rule. The frame restores a static layer after the
  light stops moving.
- **Raised by.** Lights attached to moving objects; any per-frame rewrite of a light that changes a
  bit of its position, range or direction.
- **Stays triggered while.** The light moves. It costs a redraw every frame.
- **Source.** SGL3D's own. Code: `src/stages/shadows/local/plan.rs` (`Plan::place`, `record`),
  `src/shading/local_shadow.wgsl`.
- **Guard.** `ray_hits_sample_the_static_layers` (`src/stages/shadows/local/tests.rs`), partly.
- **Status.** Rule.

#### S-32 Static edit within a face

- **Rule.** A face's slot is cleared, and its layer redrawn, when a pending static edit's bounds lie
  within its light's range and meet the face's frustum.
- **Raised by.** Static edits, an edit of a static instance's material override that changes what
  its casters cast (`Instance::cast_override`, S-30) among them.
- **Stays triggered while.** Nothing: one frame per edit.
- **Source.** Godot `renderer_scene_cull.cpp` (`_instance_pair`, `_update_instance`), modified.
  Code: `src/stages/shadows/local/plan.rs` (`Plan::mark_static_edits`).
- **Guard.** `static_edits_restale_only_the_faces_they_reach`,
  `an_instance_its_override_fades_casts_no_shadow_from_its_next_frame` (`src/stages/shadows/local/tests.rs`).
- **Status.** Rule.

#### S-33 Atlas reallocation and eviction

- **Rule.** Admit candidates for the whole pass in descending coverage order,
  ties by light index. Count both total faces and complete six-face runs in
  the four quadrants. Protect all admitted lights during eviction. A slot
  size change waits more than 30 frames (`REALLOCATION_FRAMES`) and a
  face-count change is immediate. When placement would fail, reclaim
  absent lights' slots even inside the grace period. Search larger slots
  in increasing size order before displacing any admitted light. Only
  when no suitable run remains, repack in rank order, reserving room for
  the remaining cubes. Cache validity follows the face held at each slot.
  Overflow leaves traced slots intact (S-6). Maps withhold each such light's
  shadow-dependent contribution until readmission. The same holds for eligible
  lights culled outside the camera when a secondary view borrows its maps.
- **Raised by.** Screen coverage crossing a power-of-two boundary, rapid
  camera moves, fragmented cube slots and many casting lights.
- **Stays triggered while.** Normal resize hysteresis applies outside pressure.
  Actual overflow lasts only while the ranked faces cannot fit.
- **Source.** Godot `light_storage.cpp` shadow atlas, with SGL's frame-based
  grace period, pass-wide admission and pressure recovery.
  Code: `src/stages/shadows/local/atlas.rs` (`Atlas::place`).
- **Guard.** `pressure_reclaims_only_absent_lights`, `fragmented_slots_fit_all_admitted_faces`,
  `spill_into_a_larger_quadrant_preserves_resident_faces`
  (`src/stages/shadows/local/atlas/tests.rs`), `atlas_overflow_withholds_shadowed_light_and_recovers`,
  `off_camera_shadow_requests_do_not_leak_into_reflected_hits`
  (`src/stages/shadows/local/tests.rs`),
  `later_slots_trace_point_lights_on_static_and_moving_receivers`
  (`src/stages/shadows/traced/tests.rs`) and
  `a_refresh_shadows_its_room_independently_of_the_camera`
  (`src/renderer/probe_capture/refresh/tests.rs`).
- **Status.** Rule.

#### S-34 Atlas resize forgets everything

- **Rule.** A change of atlas size (from the shadow quality) releases both atlases and forgets every
  placement and static layer; the next frame or probe capture that places a shadow creates them at
  the new size. Nothing else releases them: frames without a shadowed light keep both atlases, every
  placement and every static layer.
- **Raised by.** A shadow-quality change.
- **Stays triggered while.** Nothing: it needs a setting change.
- **Source.** Godot b130438 `light_storage.cpp` (`shadow_atlas_set_size` frees the atlas,
  `_update_shadow_atlas` creates it at the next shadow pass). Code: `src/stages/shadows/local.rs`
  (`Local::resize`, `Local::create_when_placed`).
- **Guard.** `shadows_follow_a_change_of_shadow_quality`,
  `local_atlases_are_created_by_the_first_placed_shadow_at_the_quality_s_size`,
  `local_atlases_and_their_static_layers_outlast_frames_without_a_shadow`
  (`src/stages/shadows/local/tests.rs`); `a_capture_shadows_scene_lights_from_static_layers_it_places`
  (`src/renderer/probe_capture/tests.rs`), a capture that creates them before any frame.
- **Status.** Rule.

#### S-36 A frame that does not read the atlas commits no face

- **Rule.** When the mask covers every eligible light and nothing else reads the local atlas
  (D-132, `renderer::effective::shadow_maps`), rank lights but skip placement, face planning
  and drawing. Mark requested maps unavailable. Commit each candidate's `LightView`
  and no face, so every slot keeps what the atlas
  holds and the next frame that reads the atlas redraws each face whose content changed meanwhile
  (S-29, S-30), everything of a light still moving (S-31). Its static edits are examined and their
  slots cleared, as in any frame (S-32).
- **Raised by.** Ray-traced shadows over an opaque frame with no fog, world-space reflections,
  blended surface or diffuse-transmitting material, and at most fifteen eligible lights.
- **Stays triggered while.** Those hold (cost saved, not history lost).
- **Source.** SGL3D's own. Code: `src/stages/shadows/local/plan.rs` (`Plan::prepare`).
- **Guard.** `the_local_atlas_is_drawn_only_while_something_reads_it`
  (`src/stages/shadows/local/tests.rs`).
- **Status.** Rule.

### Directional shadow cascade cache

#### S-37 Directional cascade layer reuse and invalidation

- **Rule.** Each directional cascade layer is reused without list preparation, GPU culling or
  shadow rasterization when every depth-affecting input matches the last finished frame: scene
  identity, render-origin generation (`Scene::origin_revision`), cascade map size, exact
  IEEE-754 bits of `clip_from_world` (finite), visibility mask, material caster revision,
  diagnostic map switches, no pending static edit intersecting the cascade's five conservative
  frustum planes (no near plane), identical static custom-shader state (including resolved primary
  sun bits for alpha-masked casters whose `material_surface` reads `sun_dir` or `sun_color`, and
  conservative redraw for custom masked shaders backed by `emission_render_texture`), no
  intersecting live
  moving or deforming directional caster, and continuous static-edit examination (`prev + 1 >=
  now`). A real redraw clears its physical layer's committed key immediately and publishes its
  new key only on `finish_frame` (F-4); a real probe capture (`encode_capture`) or allocation
  replacement (`resize`/`release`) invalidates immediately; a disabled frame retires committed
  state only on `finish_frame`; planning passes leave committed state untouched.
  Camera motion alone does not invalidate a layer whose selected finite
  projection remains bit-identical. Every intersecting caster change still
  requires current-frame depth. No cascade has an age allowance or update cadence.
- **Raised by.** Camera or light motion changing cascade projection bits, static edits,
  moving/deforming casters reaching a cascade, render-origin moves, visibility-mask or
  material-caster edits, skipped views, probe captures, quality resizes.
- **Stays triggered while.** The projection changes or a moving caster intersects the layer
  (cost only; one redraw after the last mover leaves restores reuse).
- **Source.** SGL3D's own, matching `local/cache.rs` commit rules. Code:
  `src/stages/shadows/directional/cache.rs` (`Cache::plan`, `Cache::finish`),
  `src/stages/shadows/directional.rs` (`Directional::prepare`, `Directional::encode_capture`).
- **Guard.** `directional_cascade_cache_reuses_and_invalidates_exactly`,
  `directional_cascade_cache_honors_commit_and_planning_safety`,
  `primary_sun_updates_masked_shadow_coverage`
  (`src/stages/shadows/directional/cache_tests.rs`).
- **Status.** Rule.

An intersecting scatter caster's depth inputs include its population revision, material
caster state, shader inputs and the owning camera's fade eye where distance scale can
change. A changed input prevents reuse even at an identical cascade projection. A layer
drawn without a departed caster can become reusable again after submission. Guard:
`scatter_cascade_fade_invalidates_stable_projection`.

### Shadow-map sampling

#### S-35 Temporal shadow filter (removed, #1021, D-149)

- **Status.** Removed. `ShadowQuality::High` without `SoftShadows` always uses static
  Castaño '13 9-tap Gaussian PCF, `ShadowFilter::Soft` (PCSS) uses a frame-independent 16-tap
  Vogel disc rotated by static spatial IGN, and contact shadows run undithered with
  deterministic converging-wave deduplication. Shadow maps and contact shadows no longer
  inject per-frame noise into TAA or FSR3.
