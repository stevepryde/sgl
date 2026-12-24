# SGL3D temporal history: AO, fog, dynamic GI, exposure, and shared signals

Part of the [SGL3D temporal history register](../sgl3d-history.md).

## Ambient occlusion

Ambient occlusion keeps a temporal history at the render size: accumulated visibility and bent
normal in one `R32Uint` word (16-bit visibility, octahedral bent normal in 8 bits an axis,
`shading/ambient_visibility.wgsl`; the normal taking the visibility's taps and weights, a blend
of at least 1/8 (AO-12), then normalized; [D-178](../decisions.md), [D-186](../decisions.md)), a sample count of at most 32, the receiver's linear depth and two anti-lag statistics of the pixels about it
(`fast` and `deviation`, packed with the depth and `count` into one `R32Uint`, AO-11, #1077),
after DiligentFX's SSAO temporal accumulation over XeGTAO's spatially denoised result (or, at `Low`
with render dimensions of at least 16 on both axes, over the depth- and normal-aware bilateral
reconstruction of its 2×2-block half-resolution evaluation).
It reprojects with the G-buffer's motion and tests depth with the receiver's depth motion, so a
surface the camera follows keeps its history. In a continuously running game the motion-scaled
variance gate (AO-8) keeps the count low on streaming scenery, silhouette cliffs reject disoccluded taps
by the 1% depth test while continuous perspective planes validate their harmonic bilinear depth (AO-5), and a still receiver's history restarts when an occluder comes or
goes beside it (AO-11).

### Temporal accumulation

#### AO-1 Stage restart

- **Rule.** When the render size changed, the frame's history is not valid, the history count is not
  one more than the last frame ambient occlusion ran, or its quality or effective search radius differs
  from the last frame's (exact comparison after clamping), the temporal pass takes no history: visibility is the current value and
  the count 1 over the whole view. The count grows by 1 a frame to 32.
- **Raised by.** Camera cuts, resizes, scene switches, a frame with ambient occlusion off, quality or
  radius setting changes.
- **Stays triggered while.** Nothing: it needs an event or a setting change.
- **Source.** DiligentFX `ResetAccumulation`; the continuity, size, quality and radius conditions are
  SGL3D's own. Code: `src/stages/opaque/ambient_occlusion/temporal.rs` (`Temporal::encode`).
- **Guard.** `gtao_temporal_accumulation_restarts_on_camera_cuts`
  (`src/stages/opaque/ambient_occlusion/integration_tests.rs`);
  `temporal_visibility_accumulates_and_rejects_invalid_history`
  (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-2 Sky writes no history

- **Rule.** Where device depth is 0 (sky), the temporal pass writes the current visibility with count
  1 and stored depth 0, so a later frame never takes that texel as a tap.
- **Raised by.** Sky.
- **Stays triggered while.** Always at the sky, invisibly.
- **Source.** Modified: DiligentFX discards background pixels. Code:
  `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve`).
- **Guard.** `temporal_visibility_accumulates_and_rejects_invalid_history`
  (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-3 Invalid depth motion

- **Rule.** When the G-buffer's depth-motion validity (`MOTION.a`) is non-positive (`≤ 0`,
  D-247) or the expected previous depth
  (`linear depth + motion.z`) is not positive, the temporal pass takes no history for that pixel.
- **Raised by.** Surfaces behind the previous camera; anything geometry marks invalid.
- **Stays triggered while.** Nothing in normal play.
- **Source.** SGL3D's own (NRD's 2.5D motion). Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve`).
- **Guard.** `temporal_visibility_accumulates_and_rejects_invalid_history`
  (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-4 Off-screen taps

- **Rule.** A bilinear history tap outside the render size is dropped from the weighted sum.
- **Raised by.** Camera motion at the frame's edges.
- **Stays triggered while.** Nothing: edge pixels only.
- **Source.** Modified: DiligentFX clamps its taps. Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve_samples`).
- **Guard.** `stationary_tap_skip_matches_bilinear_reprojection_across_tile_borders` checks partial footprints at all four corners and edges.
- **Status.** Rule.

#### AO-5 1% depth test with depth motion and perspective plane continuity

- **Rule.** With expected previous depth `expected = linear depth + motion.z`, when all active
  bilinear taps lie in bounds on positive stored depths without a silhouette cliff (`max_d ≤ 2 · min_d`),
  their reciprocal depths are consistent with one plane, and their perspective harmonic bilinear depth `plane = 1 / Σ(w_i / d_i)` satisfies
  `|1 − expected / plane| < 0.01`, the whole planar footprint is kept ([D-152](../decisions.md),
  [D-189](../decisions.md)); otherwise a tap is kept only where its stored depth is positive and
  `|1 − expected / stored depth| < 0.01`, per tap. Depth motion carries both the camera's and the
  surface's movement. On a plane, reciprocal depth is affine in screen coordinates, so the
  sums on opposite diagonals of a 2×2 footprint agree. Allow a difference of up to 0.25% of
  the sum of all four reciprocals for depth packing (AO-11). With only two taps there is
  no independent diagonal test.
- **Raised by.** Disocclusion, including corners whose interpolated depth matches the receiver
  even though none of their surfaces do.
- **Stays triggered while.** The footprint fails the plane test and individual depths differ (AO-6).
- **Source.** DiligentFX `SSAO_ComputeTemporalAccumulation.fx` (`IsCameraZSimilar`, 0.01), modified to
  compare the receiver's previous depth through depth motion instead of the current camera's Z and
  validate continuous perspective footprints by their plane-exact harmonic bilinear depth
  ([D-152](../decisions.md), [D-189](../decisions.md)).
  Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve_samples`).
- **Guard.** `grazing_perspective_plane_keeps_bilinear_history_under_subpixel_jitter`,
  `temporal_visibility_keeps_history_when_the_receiver_follows_the_camera`,
  `temporal_visibility_accumulates_and_rejects_invalid_history` and, for the stored depth's
  rounding, `the_history_s_depth_test_holds_within_its_depth_s_rounding`
  (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-6 Minimum accepted weight

- **Rule.** When the kept taps' weights sum to 0.01 or less, the pixel takes no history.
- **Raised by.** Disocclusion (AO-5).
- **Stays triggered while.** As AO-5.
- **Source.** DiligentFX (`TotalWeight > 0.01`), faithful. Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve`).
- **Guard.** `temporal_visibility_accumulates_and_rejects_invalid_history` (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-7 Count capped at 32

- **Rule.** The sample count is capped at 32, so at least 1/32 of the current visibility enters every frame (D-152, #1024).
- **Raised by.** Long accumulation.
- **Stays triggered while.** Always once converged.
-  **Source.** DiligentFX (`SSAO_MAX_HISTORY_LENGTH`, raised from 16 to 32 alongside AO-11
  departure detection). Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl`
  (`resolve`).
-  **Guard.** `stationary_ao_has_low_temporal_variance_and_fast_departure` ,
  `a_still_receiver_follows_one_step_of_visibility_at_the_accumulations_rate`
  (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-8 Motion-scaled variance gate

- **Rule.** With `mf = clamp(1.025 − |(v.x · aspect, v.y)| · 128, 0, 1)` for the pixel's motion `v`
  in UV and `γ = mix(0.5, 2.5, mf²)`, when the history lies at least `γσ` from the mean of the 3×3
  current visibility, the count becomes `max(1, mf · count)`. `mf` falls below 1 above about 0.2
  pixels of motion a frame at 1080p and reaches 0 at about 8.6 pixels vertically (about 15
  horizontally at 16:9), where the count resets to 1.
- **Raised by.** Screen-space motion.
- **Stays triggered while.** Scenery streams past a moving camera: its count stays low wherever the
  noise puts history outside the box, so its occlusion is noisier than at rest; a followed vehicle
  keeps `mf` 1. At rest `mf` is 1 and the rule does nothing, whatever the box says: a still
  receiver is read by AO-11.
- **Source.** DiligentFX (`SSAO_TEMPORAL_MOTION_VECTOR_DIFF_FACTOR` 128, gamma 0.5 to 2.5), faithful.
  Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve`).
- **Guard.** None.
- **Status.** Rule.

#### AO-9 Noise follows the history count

- **Rule.** XeGTAO's spatio-temporal noise index is the frames since history restarted, so its
  noise pattern restarts with history; it drops no history. At `Low` (2×2 half-resolution blocks),
  the Hilbert LUT is indexed by half-resolution block coordinates; under checkerboard evaluation,
  by horizontal-pair coordinates.
- **Raised by.** Every frame.
- **Stays triggered while.** Always.
- **Source.** XeGTAO (`288 · (NoiseIndex % 64)`), faithful. Code: `src/stages/opaque/mod.rs`
  (`encode_ambient_occlusion`).
- **Guard.** None.
- **Status.** Rule.

#### AO-10 A frame not finished leaves the accumulation as its last finished frame left it

- **Rule.** A frame not finished leaves the stage's history as its last finished frame left it:
  the temporal pass keeps its run (count and the half of its pair it writes), quality and radius
  as that frame left them (`Kept`), so a frame rendered again reads and writes the same halves.
  The visibility a frame keeps is the stage's output, which composition reads from the half the
  frame wrote, so the half the last finished frame wrote is never written before that frame is
  replaced. The pass restarts as in AO-1 when it did not run in that frame, or on a resize or a
  quality or radius change.
- **Raised by.** A game that renders a frame and abandons or re-renders it.
- **Stays triggered while.** Nothing.
- **Source.** SGL3D's own. Code: `src/stages/opaque/ambient_occlusion/temporal.rs`
  (`Temporal::encode`, `Temporal::settle`).
- **Guard.** `accumulated_visibility_survives_an_unfinished_frame`
  (`src/stages/opaque/ambient_occlusion/integration_tests.rs`);
  `the_accumulation_keeps_its_visibility_once`
  (`src/stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### AO-11 A history the scene has left behind restarts

- **Rule.** Beside the visibility the pass keeps, packed with the history depth and `count`
  into one `R32Uint` (from bit 0: 13-bit depth, a half float less its two lowest mantissa bits, 0
  at the sky; 7-bit `fast`; 7-bit linear `deviation` over 0 to 0.25, avoiding low-bit EMA decay
  latching; 5-bit `count` storing `count - 1` in exact one-frame steps from 1 to 32; #1077,
  [D-156](../decisions.md), [D-161](../decisions.md)), a fast mean of the
  eight pixels about each pixel (the pixel's own left out, exponentially weighted at rate 1/2)
  and their slope-removed variance about the accumulated visibility (the plane through the eight
  subtracted, since a contact shadow's slope is not noise). Each frame, where the history counts
  three frames or more, the fast mean is compared directly against the main accumulated visibility
  (`accumulated.x`, ReBLUR-style, with no separate `slow` channel) in standard deviations of their
  difference, `sqrt((variance + (1/255)²) · (1/3 + 1/frames))`: 1/255 is the visibility's 8-bit
  step, below which no variance is known, and the mean of the eight is taken to vary as one of them
  does, since they pass through one spatial denoise. To 2 deviations, the warning limit, the
  history stands. Past 3, the action limit, it counts for nothing: the accumulation restarts from
  the frame's visibility, as on a revealed surface (AO-6), and the fast mean resets toward the
  current eight-neighbor mean; between them the count is scaled linearly. A history only ever
  counts for less. Motion does not enter: the rule holds at rest, where AO-8 does nothing, and
  beside AO-8 under motion.
- **Raised by.** An occluder that comes, goes or moves within the radius of a receiver: whatever
  changes the visibility about a pixel by more than its noise.
- **Stays triggered while.** The visibility about a pixel keeps changing. In a still scene
  XeGTAO's noise stays within the warning limit, so the count reaches 32 as before.
- **Source.** SGL3D's own ([D-106](../decisions.md), simplified to packed `R32Uint` fast-vs-main
  anti-lag in [D-156](../decisions.md)): ReBLUR's fast-history anti-lag (Zhdan 2020; Ray Tracing
  Gems II Ch. 49) with slope-removed 3×3 variance to prevent 2-DOF Student-t false resets on
  early noisy frames. DiligentFX's gate (AO-8) scales the count by a motion factor that is 1 at
  rest, so a still receiver kept an occluder's visibility after it had gone. Code:
  `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`resolve_from_working`, `resolve`).
- **Guard.** `a_still_receiver_lets_go_of_an_occluder_that_came_or_went`,
  `a_still_receiver_keeps_its_history_through_noise_and_lets_go_past_it`,
  `a_still_receiver_follows_one_step_of_visibility_at_the_accumulations_rate`,
  `a_still_scenes_own_noise_keeps_its_history`,
  `stationary_ao_has_low_temporal_variance_and_fast_departure`,
  `sloped_occlusion_gradient_keeps_history_and_resets_without_slow_channel`,
  `the_accumulation_keeps_its_visibility_once` (18 B/px at half-resolution Low on even extents,
  20 under the checkerboard, 24 on tiny full-rate targets), `the_history_s_depth_and_statistics_survive_their_packing` and, for a history under three frames,
  `temporal_visibility_accumulates_and_rejects_invalid_history`
  (`src/stages/opaque/ambient_occlusion/tests.rs`);
  `a_still_floor_follows_a_box_that_came_or_went`
  (`src/stages/opaque/ambient_occlusion/integration_tests.rs`). None guards the rule under
  motion, or that the pixel's own visibility is left out.
- **Status.** Rule. A change that comes all at once and exceeds the noise about the pixel by a
  few deviations is read in its first frame; a smaller one within three frames or, under about
  two deviations, not at all: it is followed at AO-7's rate. A history under three frames old
  is not read, so a second change within two frames of a restart is followed at the count's
  rate. Where the eight pixels do not lie near one plane of visibility (a silhouette, a hard
  edge of occlusion) their spread counts as noise and the chart reads less.

#### AO-12 The bent normal blends at least an eighth a frame

- **Rule.** The accumulated bent normal takes the frame's at `max(1/count, 1/8)` where the
  visibility takes `1/count` (AO-7), then is normalized and kept octahedral in 8 bits an axis.
  The visibility is kept in 16 bits, which follows one 8-bit step of its input at AO-7's rate.
- **Raised by.** A history of more than eight frames.
- **Stays triggered while.** Always once converged.
- **Source.** SGL3D's own ([D-178](../decisions.md)). A running mean stored in steps of 1/127 cannot move by less
  than half a step a frame, so at weight w it holds still up to 1/(254 w) short of its input's
  mean: at 1/32 sixteen steps (about 8 degrees), at 1/8 four (under 2 degrees about the
  normal). XeGTAO keeps its bent normal in 8 bits an axis (`XeGTAO_EncodeVisibilityBentNormal`).
  Code: `src/stages/opaque/ambient_occlusion/temporal.wgsl` (`BENT_LEAST_WEIGHT`, `resolve`).
- **Guard.** `bent_normals_lean_to_the_open_directions`
  (`src/stages/opaque/ambient_occlusion/tests.rs`), whose open plane's bound adds the octahedral
  encoding's 0.95-degree worst case to the accumulation's own lean; it does not isolate the
  weight's floor.
- **Status.** Rule. A Low-quality bent normal, one slice a frame, averages over about eight
  frames rather than 32.

## Volumetric fog

The fog keeps its last froxel volume, unfiltered, in one of two alternating volumes, and blends
each froxel with where it was last frame by a fixed 0.9, after Godot. It has no neighbourhood clamp
or change test, so moving lights and ordinary boxes trail. Textured fields bypass this blend
(V-11). A continuously running
game drops it only by resets, resizes and frames without fog, and in a planar reflector's reflected
view at the froxels wholly behind the reflector's plane (V-6, F-17), and froxel by froxel where the
last frame's opaque depth left the medium unlit (V-10); a changing `Fog::length` keeps it
(V-3), and a moved or changed `Fog::start` trails through the history as a changed density does,
with no restart. Under a procedural sky the integrated volume also holds aerial perspective (the fog over the
air, and the fog alone for the sky); the integration composes it afresh each frame from that
frame's aerial volume, so its aerial slices are never reprojected and only the froxels keep history.

### Froxel history

#### V-1 Renderer reset forgets both volumes

- **Rule.** When the frame's history is not valid, the fog forgets what both volumes hold, even in a
  frame without fog, so the next fog frame does not reproject. A froxel blending 0.9 of its history
  reaches 90% of a steady value in about 22 frames.
- **Raised by.** Camera cuts, resizes, scene switches.
- **Stays triggered while.** Nothing: one frame.
- **Source.** Modified: Godot blends from a cleared volume, so its fog fades in. Code:
  `src/stages/fog/volumes.rs` (`Holds::frame`).
- **Guard.** `a_reset_without_fog_ends_the_froxels_history` (`src/stages/fog/volumes.rs`).
- **Status.** Rule.

#### V-2 A frame without fog ends the history

- **Rule.** A frame reprojects only when the other volume holds the frame whose history count is one
  less, at any length (V-3); otherwise its whole volume takes no history and no jitter.
- **Raised by.** Fog off for a frame: `Settings::atmosphere` or `FrameInput::atmosphere` off; no
  ordinary boxes, active fields or visible frame medium (zero `Fog::density` or `Fog::start` at
  or beyond the corner ray's reach at `length` of view depth); a `Fog::length` that is not positive
  and finite; or a camera without `perspective`'s projection (`renderer/effective.rs`, `fog`).
- **Stays triggered while.** Nothing: one frame.
- **Source.** SGL3D's own. Code: `src/stages/fog/volumes.rs` (`Holds::frame`).
- **Guard.** `a_reset_without_fog_ends_the_froxels_history` (`src/stages/fog/volumes.rs`).
- **Status.** Rule.

#### V-3 A changed fog length reprojects through the last length

- **Rule.** A froxel reprojects into the last frame's volume through the length that volume covered:
  its world point's last view depth is placed among the slices of that length (the stage keeps each
  volume's length with its history count), so `Fog::length` may differ from the last frame's by any
  amount and the frame keeps its history and jitter. Points beyond the last length fall outside the
  last volume and take none (V-6).
- **Raised by.** Nothing: no length drops history. A longer fog leaves its new far slices without
  history for one frame (V-6).
- **Stays triggered while.** Nothing.
- **Source.** Modified from Godot `volumetric_fog_process.glsl`, which divides the previous view depth
  by the current length (`prev_view.z /= -params.fog_frustum_end`) and never restarts on a length
  change, so it reads a stationary medium from the wrong slices while the length changes. Settled
  O-7, 2026-11-18: SGL3D had rejected history at any change of length, so a game computing its length
  with rounding noise never accumulated. Code: `src/stages/fog/volumes.rs` (`Holds::frame`),
  `src/stages/fog.rs` (`VolumetricFog::encode`), `src/stages/fog.wgsl` (`inject`).
- **Guard.** `a_length_with_rounding_noise_accumulates_as_an_unchanged_one` (a length one f32 step
  apart on alternate frames converges as the unchanged length's within ten half-float steps;
  0.021 apart under the old rule, 0 now), `changing_fog_range_keeps_a_stationary_volume_in_place`
  (the box stays at its depth across a doubled or halved length; Godot's lookup through the current
  length reads 0.0100 inside it) (`src/stages/fog/tests.rs`).
- **Status.** Rule.

#### V-4 A new froxel size starts afresh

- **Rule.** When the fog quality or the render size changes the froxel count, the fog makes new
  zeroed volumes and forgets their history. Aerial perspective coming into or out of effect changes
  only the integrated volume's slices: the fog makes that volume anew and keeps its froxels and their
  history.
- **Raised by.** Fog-quality changes, resizes.
- **Stays triggered while.** Nothing: it needs a size or setting change.
- **Source.** SGL3D's own. Code: `src/stages/fog.rs` (`VolumetricFog::prepare`, `froxels`),
  `src/stages/fog/volumes.rs` (`Volumes::resize_integrated`).
- **Guard.** `aerial_perspective_coming_into_effect_keeps_the_froxels_history`
  (`src/stages/fog/tests.rs`), for the integrated volume alone.
- **Status.** Rule.

#### V-5 A retried frame does not reproject scratch

- **Rule.** Field injection and the slice filter overwrite the other volume, which is then recorded as
  holding this frame, so a frame retried after submission without `finish_frame` does not take it as
  its predecessor. This is the History contract's second exception, named in the History contract
  ("What a frame commits").
- **Raised by.** A submitted frame retried without `finish_frame`.
- **Stays triggered while.** Nothing: one frame.
- **Source.** SGL3D's own. Code: `src/stages/fog.rs` (`VolumetricFog::encode`), `src/stages/fog/volumes.rs` (`Holds::overwritten`).
- **Guard.** `a_submitted_filtered_frame_is_not_reprojected_as_previous_on_retry` (`src/stages/fog/tests.rs`).
- **Status.** Rule.

#### V-6 Per-froxel reprojection validity

- **Rule.** When a froxel's world position lies behind the last frame's camera (clip w at most 0) or
  outside the open unit box of the last frame's volume, the injection takes no history for it and
  samples its centre without jitter. In a planar reflector's reflected view, a froxel wholly behind
  the reflector's plane takes no history and stores nothing (F-17).
- **Raised by.** Turning the camera; froxels beyond last frame's frustum or length; a reflected
  view's froxels between its mirrored eye and its reflector's plane.
- **Stays triggered while.** Nothing: the frustum's edges for one frame.
- **Source.** Godot `volumetric_fog_process.glsl`, modified to reproject through the full previous
  view-projection. Code: `src/stages/fog.wgsl` (`inject`).
- **Guard.** `a_still_point_light_holds_its_froxel_steady_over_the_jitter_cycle` (`src/stages/fog/tests.rs`), indirectly.
- **Status.** Rule.

#### V-7 Fixed 0.9 history without clamp

- **Rule.** Where a froxel reprojects, it keeps 0.9 of its history (`TEMPORAL_REPROJECT_AMOUNT`) with
  no neighbourhood clamp, depth test or lighting-change test.
- **Raised by.** Every reprojecting frame.
- **Stays triggered while.** Always: moving lights, lights switched on or off and moving ordinary boxes
  leave trails that fade over 10 to 20 frames.
- **Source.** Godot (`volumetric_fog_temporal_reproject_amount` default 0.9), faithful. Code:
  `src/stages/fog.rs` (`VolumetricFog::encode`), `src/stages/fog.wgsl` (`inject`).
- **Guard.** `field_intersections_are_current_and_leave_ordinary_history_intact` checks the blend
  after a field edit and an extinction change.
- **Status.** Rule.

#### V-8 Non-finite froxels

- **Rule.** A non-finite current froxel takes its history (0 where that is non-finite too); a
  non-finite history leaves the current froxel unblended.
- **Raised by.** Non-finite lighting or density.
- **Stays triggered while.** Nothing in normal play.
- **Source.** SGL3D's own. Code: `src/stages/fog.wgsl` (`inject`).
- **Guard.** None.
- **Status.** Rule.

#### V-9 Jitter follows the history count or capture seed

- **Rule.** A reprojecting froxel samples at Godot's 16-entry Halton offset indexed by the frames
  since history restarted (modulo 16). A capture sample indexes the same table
  by its sample seed and jitters every lit froxel without reading history.
  For textured fields its XY offset selects the ray and Z selects a
  site within each clipped interval. Other non-reprojecting froxels
  sample the centre.
- **Raised by.** Every reprojecting frame and offline sample.
- **Stays triggered while.** Always.
- **Source.** Modified: Godot indexes by the global frame number. Code: `src/stages/fog.rs` (`VolumetricFog::encode`).
- **Guard.** `capture_jitters_across_a_fog_boundary_without_history`,
  `capture_samples_a_depth_ramp_inside_a_clipped_field_step`.
- **Status.** Rule.

#### V-10 History only from froxels the last frame lit

- **Rule.** The stage lights each froxel column only as far as a pixel of the frame's opaque depth
  can read it (the architecture's Fog, [D-179](../decisions.md)); a froxel past its column's bound stores nothing. The
  injection takes a froxel's history only where the frame that wrote it lit every froxel the history
  sample touches: the sample's four columns and its farther slice lie within that frame's injection
  bounds, which each of the two volumes keeps beside it. A froxel that fails takes the frame's medium
  and light whole and samples its centre without jitter, as V-6's. A still camera's froxels reproject
  onto themselves and keep their own history up to the bound.
- **Raised by.** An opaque surface that moved, was hidden or removed, or a camera move, uncovering
  medium the last frame's opaque depth hid.
- **Stays triggered while.** Nothing: the uncovered froxels for one frame. Their light has no
  accumulated history that frame, so one jitter position's noise shows there until V-7 blends it.
- **Source.** SGL3D's own ([D-179](../decisions.md)): Godot fills its whole volume, so every froxel in the last frame's
  frustum is history. Code: `src/stages/fog.wgsl` (`fog_history_holds`, `inject`, `bound_columns`,
  `spread_bounds`), `src/stages/fog/volumes.rs` (`Volumes::bounds`).
- **Guard.** `a_froxel_a_wall_uncovers_takes_the_medium_at_once`,
  `a_wall_bounds_its_columns_and_leaves_the_frame_as_whole_columns_do`
  (`src/stages/fog/tests/bounds.rs`). None guards a moving camera's taps at the bound.
- **Status.** Rule.

#### V-11 Textured fog is current at every intersection

- **Rule.** Only ordinary fog enters V-7. After reprojection, inject current
  field samples into the other volume. Never reproject that result. As
  with V-5, overwriting the previous volume precludes its use on retry.
- **Raised by.** Active fields, including static ones. Edits, movement,
  in-place writes, suspension and retirement leave no field history to
  invalidate and reject no ordinary fog history in a finished sequence.
- **Source.** SGL3D adaptation of Godot's injection (D-232).
- **Guard.** `scenario_fog_fields` compares edited fields with a fresh view.
- **Status.** Rule.

## Dynamic GI

These rules cover structural updates and reuse of an unchanged result.
There is no temporal lighting estimator or random phase. See [Dynamic diffuse GI](../sgl3d/gi-fog-and-sky.md#dynamic-diffuse-gi).

#### G-1 Lattice identity

Rebuild on first use, scene or lattice replacement, lost storage and
reenable. A view cut or render-origin shift alone retains overlap.
Guards: `switching_scene_and_reenabling_discard_the_previous_structure`
and `streaming_teleport`.

#### G-2 Scroll

Keep overlapping world cells and rebuild entering bricks. Publish in
logical order, with unsnapped fades. Guards:
`entering_bricks_wrap_to_a_fresh_logical_atlas` and
`camera_snap_and_cascade_fade_are_continuous_in_both_directions`.

#### G-3 Structural edits

Reconstruct old and new dirty regions from all current contributors.
Guards: `removal_rebuilds_the_remaining_neighbour_then_clears_an_empty_brick`
and `gpu_displacement_moves_structure_without_ray_tracing`.

#### G-4 Lighting

Use current lights, emission and diffuse sky. Reuse a finished atlas only
when placement, structure, mask and lighting inputs remain unchanged.
Bounce two consumes only this frame's first bounce. Guards:
`only_the_same_frame_second_bounce_reaches_behind_the_receiver`,
`sky_colour_changes_immediately_and_only_structural_doors_block_it`
and `sliding_door`.

#### G-5 Frame transaction

Commit on finish. Discarding an encoded update invalidates affected cache
contents even if inputs revert. Secondary views and later offline samples
borrow the primary update. Guards:
`abandoned_structure_never_replaces_the_committed_field`,
`shared_work_runs_once_a_frame` and
`warmed_capture_reuses_gpu_objects_and_shader_edits_across_samples`.

## Exposure and other stages

Automatic exposure keeps its adapted correction as history and snaps to its target only on a
view's reset or a switch from fixed exposure. The other post stages keep no history. Two
signals cross into other areas: the sky's motion and the temporal masks the transparent stage
writes, which TAA and FSR consume. On a still view the exposure moves only as far as the jitter
moves the metered frame, below one output code (E-3).

### Exposure

#### E-1 Reset snaps the correction to its target

- **Rule.** When the frame's history is not valid, automatic exposure sets its correction to this
  frame's target instead of adapting.
- **Raised by.** Camera cuts, resizes, scene switches.
- **Stays triggered while.** Nothing: one frame; a game that sets `camera_cut` often sees an exposure snap each time.
- **Source.** SGL3D's own (Bevy has no reset). Code: `src/stages/exposure.rs` (`Exposure::encode`),
  `src/stages/exposure.wgsl` (`compute_average`).
- **Guard.** `correction_adapts_at_the_authored_speeds_within_its_limits` (`src/stages/exposure/tests.rs`).
- **Status.** Rule.

#### E-2 A switch from fixed exposure snaps, pending until finished

- **Rule.** When automatic exposure follows a frame of fixed exposure, it snaps as in E-1, and the
  switch stays pending until a frame is finished. The adapted value advances in place on the GPU,
  so after a submitted frame that was not finished it may be one step ahead, which the History
  contract ("What a frame commits") names and no frame reads as a discontinuity.
- **Raised by.** The game switching `Exposure::automatic` on.
- **Stays triggered while.** Nothing: until one frame is finished.
- **Source.** SGL3D's own. Code: `src/stages/exposure.rs` (`Exposure::encode`, `Exposure::finish_frame`).
- **Guard.** `abandoned_automatic_exposure_still_snaps_then_adapts_after_finish` (`src/renderer/test_frame.rs`).
- **Status.** Rule.

#### E-3 Adaptation follows a target metered every frame

- **Rule.** Each frame automatic exposure moves its correction towards the target by
  `min(speed · dt, delta · min(speed · dt / 1.5, 1))` (darken and brighten speeds, `dt` from
  `frame_time_ms`, invalid speeds replaced by defaults), then clamps it to the authored correction
  range. The target is metered from the jittered, un-antialiased frame at the render size, through a
  10% to 90% percentile window of a 64-bin histogram (a quarter stop a bin). With an unchanged target
  the correction lands: its step shrinks until it no longer changes the f32. Under jitter the target
  moves only where samples cross a bin inside the window, and the correction follows by a share of
  the move (1/30 a frame brightening, 1/90 darkening, at the default speeds and 60 frames a second).
  Measured on a still jittered 192 by 108 view after settling (2026-11-18): the suites' stage and an
  unjittered frame hold the exposure exactly; a frame filled with stripes 1.5 px wide every 4 px
  moves it at most 0.0005 stops a frame and 0.0009 stops over six jitter cycles turned 0.05 rad off
  the pixel grid (TAA, FSR2 and FSR3 at Native AA), 0.002 to 0.003 stops at FSR3 Performance's
  96 by 54, and, aligned exactly with the pixel columns so every column samples in step, 0.007 to
  0.012 stops a frame and 0.014 to 0.019 stops over the cycles. One 8-bit sRGB output code at
  white is 0.0128 stops. FSR2 kills a lock when its exposed luma drifts by a 1.88x ratio within the
  lock's life (0.91 stops; `ffx_fsr2_postprocess_lock_status.h`, `fLuminanceDiff > 0.1` on the
  sixth root) and lowers its contribution by the sixth root of the ratio, at most 0.2% here; FSR3's
  shading-change, luma-instability and reactivity tests multiply current and previous luma by the
  same current exposure, so a change between frames cancels in them. TAA does not read exposure.
- **Raised by.** Every frame.
- **Stays triggered while.** Always, within the bound above. Fine periodic detail filling most of
  the frame and aligned with the pixel grid, the case that moves it most, can reach about one
  output code at white over a jitter cycle, never in one frame.
- **Source.** Bevy `auto_exposure.wesl`, faithful except that the step stops at the remaining delta.
  Metered before antialiasing because FSR reads the exposure, as Godot meters its jittered internal
  texture under FSR2 and AMD's own FSR auto exposure meters its jittered input (both adapt
  exponentially); Bevy, and Godot under TAA, meter the resolved frame. Settled O-8, 2026-11-18.
  Metering the antialiased frame instead (measured only, not adopted: the exposure stage moved after
  antialiasing, FSR reading the last frame's exposure, a change to the frame order) cut the aligned
  stripes' range to 0.0019 stops and left the turned stripes' at 0.0003 to 0.0006. Code:
  `src/stages/exposure.wgsl`
  (`compute_histogram`, `compute_average`).
- **Guard.** `still_exposure::taa`, `still_exposure::fsr3`
  (`tests/sgl-3d/tests/history_misc.rs`: frame step and range under one output code on the turned
  stripes; with the exponential approach removed they step 0.021 to 0.025 stops and fail);
  `correction_adapts_at_the_authored_speeds_within_its_limits`, `a_long_frame_lands_on_the_target`
  (`src/stages/exposure/tests.rs`).
- **Status.** Rule.

### Signals other areas consume

#### X-1 Sky motion

- **Rule.** The sky writes motion for its direction through both cameras (rotation only), zero where
  the current projection gives the direction no positive w, and no depth motion (validity 0); consumers
  that require depth motion (AO-3) take no history at the sky, and ray-traced shadows treat it as no
  receiver: the trace casts no ray there and the upsample weighs no such texel. The full
  entry is M-10. A procedural sky is not turned (its backdrop yaw is 0 in both
  frames) and its change with the lights writes no motion.
- **Raised by.** Sky pixels.
- **Stays triggered while.** Always at the sky.
- **Source.** Diligent `EnvMap.psh` and Bevy's skybox motion vectors, faithful. Code: `src/shading/sky/backdrop.wgsl` (`sky_motion`).
- **Guard.** None.
- **Status.** Rule.

#### X-2 Temporal masks from the transparent stage

See M-11, M-16 and M-17a to M-17c.

#### X-3 Per-frame noise tied to history

- **Rule.** Ambient occlusion's noise index, the fog's Halton offset and the shadow maps' temporal
  rotation follow the frames since history restarted; the ray-traced shadow seed follows its own counter.
  GI and instant diffuse sky projection have no noise phase. None drops history; each is the variation a temporal
  pass must absorb, so every rejection rule in this file shows it.
  Offline samples (F-18) use the output frame and sample index for screen
  noise and traced shadows. Dynamic GI updates once at the first sample.
- **Raised by.** Every frame.
- **Stays triggered while.** Always.
- **Source.** See AO-9, V-9, S-35, S-26. Code: `src/stages/opaque/mod.rs`, `src/stages/fog.rs`,
  `src/shading/shadow_sampling.wgsl`, `src/stages/shadows/traced.rs`, `src/stages/dynamic_gi.rs`.
- **Guard.** None.
- **Status.** Rule.

#### X-4 Sky tables

-  **Rule.** The sky stage's tables keep no history: each holds a function of its inputs and
  is computed again in any frame whose inputs differ from those it was computed from. What a
  table holds is recorded when the frame that computed it is finished. Each table is one
  copy, which a render overwrites whether or not its frame is finished, so an unfinished
  render that computed a table leaves its contents unknown, and the next frame computes it
  again whatever its inputs, a return to the last finished frame's included.
-  **Raised by.** A change of `Sky` 's medium fields; for the sky-view table also a change
  of a directional light or of the camera's height above `Sky::ground_height` ; for any
  table, an unfinished render that computed it. The layer is evaluated
  after sampling and cannot invalidate an atmosphere table.
- **Stays triggered while.** The inputs keep changing, and until a frame that computed the table is finished.
- **Source.** SGL3D's own; Bevy 9d12036 computes every table every frame (`atmosphere/node.rs`). Code: `src/stages/sky.rs`.
- **Guard.** The stage's encode-count test.
- **Status.** Rule.

#### X-5 Sky environment atlas

A resolved layer identity or parameter byte change (including enabling,
clearing or removal), or elapsed time changing when reachable code reads
time or phase, counts as a changed capture input throughout X-5. None
invalidates X-4. Commit these inputs only on finish. Retry an abandoned
layer capture even if the game restores the old inputs. Changes during
filtering coalesce into the next capture. Diffuse sky projection and GI follow the
current inputs immediately, separately from specular capture. `CaptureSession` uses each sample’s time
and cut. Only the last sample commits, so earlier samples may repeat
uncommitted work. GI still uses the first sample. Covered by `sky_layer_cycle`
and `every_stage_compiles_in_jobs_for_offline_capture`.

-  **Rule.** The sky stage's environment atlas follows the sky-view table over a 16-step
  cycle, one step per finished frame, written in place. A cycle under way runs to its end
  before the next starts, so a change that arrives the frame after a capture reaches the
  sharp level 16 frames later, counting the frame of the change, and the roughest level,
  which rough specular reads, 31 frames later; a change to an idle atlas reaches
  them in that frame and 15 frames later. During a cycle the faces and levels it has
  refiltered come from its capture and the rest from the cycle before, so neighbouring faces
  of a level can be a whole cycle apart; each level is filtered from the level before within
  one cycle, so a level's lineage is consistent. The whole cycle runs in one frame on a new
  atlas (the stage's first sky frame, or the first after a frame without a sky) and in a
  frame where the game cuts the camera (`FrameInput::camera_cut`) while the atlas is behind
  the sky: a cycle under way, or the sky-view table computed in that frame, by however
  little, since a change that continues across a cut cannot be told from one that jumps with
  it. A cut whose frame was not finished is the next frame's (F-1). The atlas is the world's
  sky, not the view's picture, so nothing else of the view's history restarts it
  ([D-179](../decisions.md)): a resize (F-2), another scene's frame between, a skipped frame,
  and a cut under the sky the atlas holds all leave the cycle as it is. A bake's sky stage
  is its own, not a view's, and runs the whole cycle once; a live probe's refresh computes
  no sky and samples the atlas of the view it borrows as that view's last frame left it,
  mid-cycle or not. A frame rendered again runs the same step. An unfinished frame commits
  nothing of the cycle, and a sky-view table it computed is computed again in the next frame
  (X-4), which so starts the cycle that change needs.
  Each level-zero capture attempt gets a unique revision across views.
  Diffuse projection follows the primary inputs even on a view switch.
  Filter steps keep that revision.
  `View::sky_environment_pending` tells a live probe when the requested sky
  still needs work. It stays true while sky or aerial pipelines are missing,
  before the first committed atlas, after an unfinished sky change, and
  through every filter step and queued recapture. A finished frame with
  the current sky fully filtered clears it. No procedural sky needs no wait.
-  **Raised by.** The sky-view table computed since the last cycle's capture (X-4); for the
  whole cycle, a new atlas or a game's cut to a sky the atlas does not hold.
-  **Stays triggered while.** The cycle runs; again while the table keeps changing. A game
  that leaves `camera_cut` set under a sky that changes every frame runs the whole cycle
  every frame.
-  **Source.** SGL3D's own schedule; Godot's incremental sky radiance update is the
  practice. Code: `src/stages/sky/environment.rs` (`AtlasCycle`).
-  **Guard.** `a_cycle_starts_when_the_sky_view_changes_and_idles_after` ,
  `an_unfinished_frame_runs_its_step_again` ,
  `a_cut_runs_the_whole_cycle_only_where_the_atlas_is_behind_the_sky`
  (`src/stages/sky/environment/tests.rs`);
  `the_atlas_keeps_its_sky_through_cuts_and_resizes_that_leave_the_sky_alone`,
  `probe_readiness_waits_for_pipelines_and_a_finished_sky`
  (`src/stages/sky/tests.rs`); `scenario_sky` 's 16-frame and cut scenarios.
- **Status.** Rule.

#### X-6 Live specular probe cubes

-  **Rule.** A live probe's cube is state the scene keeps on the GPU, replaced whole by each
  publication and never part old and part new. A refresh's surfaces take environment
  specular from the installed probes, the probe's own last published cube among them, so
  each refresh holds the last one's light after one more bounce: light reflected between
  surfaces inside a probe builds up over refreshes and, once its source is gone, fades by
  the surfaces' specular reflectance a refresh. Nothing restarts it: a camera cut, a resize
  and a view's history restart leave the cube; removing the probe ends it, a collection
  rebuild copies it, and a render origin move translates the centre it was captured from. A
  publication changes receivers' environment specular in the next frame at once: no view
  history is cut and no temporal mask is marked for it, so temporal antialiasing and the
  reflection denoisers take the new cube over their own histories, as they take any change
  of lighting: in the browser lane's live probe fixture a mirror in a still view still
  showed about a third of the cube before, six frames after a publication.
- **Raised by.** `Renderer::refresh_specular_probe`.
- **Stays triggered while.** The game refreshes the probe.
-  **Source.** SGL3D's own; a bake repeated with its first pass installed is the same
  feedback, and Unity documents it as reflection bounces. Code:
  `src/renderer/probe_capture/refresh.rs` , `src/scene/probes/live.rs` .
-  **Guard.** `a_refresh_in_flight_leaves_the_published_cube_whole` ,
  `a_published_cube_survives_the_collections_changes` ,
  `a_render_origin_move_carries_a_live_probe_and_restarts_its_refresh` ,
  `a_frame_after_a_refresh_renders_as_without_it`
  (`src/renderer/probe_capture/refresh/tests.rs`); the bounce has no guard.
- **Status.** Rule.

### Stages without history

- Ray-traced shadow upsample: reads only this frame's denoised result.
- Bloom: a per-frame mip chain.
- Local exposure: a per-frame grid and blur of the image the tone map reads.
- Tone mapping and deband dither: per frame; the dither is screen-space and static.
- SMAA: three per-frame passes with no temporal state or jitter.
- FSR1 EASU and sharpening (RCAS): per-frame spatial.
- Post inputs and output: bind-group caches only.
- Probe prefilter: one pass per capture.
- Frame probe: diagnostics readback only.
- Backdrop draw: per frame (its motion is X-1).
- Transparent receivers, volume layers, transmission copy and heat snapshot: rebuilt every frame they run.
