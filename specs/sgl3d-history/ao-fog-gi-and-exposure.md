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

The dynamic GI stage keeps world-space probe state: each probe's irradiance estimators, depth
moments, offset and class, stored at its lattice coordinate plus the volume's scroll. It takes no
view reset; it restarts for another scene or lattice and after a finished frame without it,
clears the planes a scroll brings in, and otherwise follows changes through Wicked's multiscale mean
estimator. A scene's volumes are its cascades, each with a lattice and probe state of its own, and
every rule here holds for each. A continuously running game trips its scroll clearing (G-4) while
travelling, and a spacing computed with rounding noise (G-2) restarts a volume every frame.

### Probe state

#### G-1 Restart for another scene or lattice

- **Rule.** When the scene's identity differs from the committed probes', the stage starts fresh
  probes for every volume, all unblended, which light nothing until traced; when an installed
  volume's lattice generation is none of the committed ones, that volume's probes start so and the
  other volumes keep theirs, in whichever place of the stack they now are.
  Choose the initial observation independently of the cascade's share of
  the frame budget. Lattices up to one standalone frame at full density
  (128 probes) start at that density. Larger lattices start with cells that reach
  the frustum and then the remaining cells, nearest first in each set,
  at the larger of the tier’s farthest density and the classification grant, limited by
  distance. On a partial scroll, incoming probes request the full band.
  Always leave at least 32 sphere rays after emitter draws. A complete
  scroll has the same readiness as a cold lattice. A retained cell keeps its integer lattice coordinate
  and both progressive sample counters through scrolls and render-origin moves.
- **Raised by.** Scene switches; a new lattice (G-2).
- **Stays triggered while.** As G-2.
- **Source.** SGL3D's own, after RTXGI's scrolling volume (practice only). Code:
  `src/stages/dynamic_gi.rs` (`DynamicGi::prepare`).
- **Guard.** `the_probes_restart_only_for_another_placement_or_scene_or_a_frame_without_them`
  (`src/stages/dynamic_gi/tests.rs`), `emitter_seeds_survive_tighter_budgets_and_partial_scrolls`
  (`src/stages/dynamic_gi/allocation_tests.rs`).
- **Status.** Rule.

#### G-2 Another spacing or count is a new lattice

- **Rule.** `Scene::set_dynamic_gi_volumes` makes a new lattice for a volume, and so G-1's restart
  of it, when its spacing or probe counts differ at all from every installed volume's. An origin
  anywhere keeps the lattice: the probes lie at its point nearest the origin given, within half a
  spacing on each axis, which scrolls them by whole spacings (G-4), and the rest is the cascade's
  fade ([D-166](../decisions.md)). Exact ties choose the higher lattice coordinate so
  repeatedly supplying the same midpoint never scrolls back and forth.
- **Raised by.** A game computing its spacing with rounding noise, or resizing a volume.
- **Stays triggered while.** The game re-installs a volume of another spacing every frame: its
  probes restart every frame and never light anything.
- **Source.** SGL3D's own (RTXGI's scroll anchor practice). Code: `src/scene/dynamic_gi.rs`
  (`Scene::set_dynamic_gi_volumes`, `InstalledVolume::scrolled_to`).
- **Guard.** `the_probes_restart_only_for_another_placement_or_scene_or_a_frame_without_them`,
  `repeated_half_spacing_placements_keep_the_same_probe_planes`,
  `the_scene_refuses_a_stack_that_is_not_ordered_or_does_not_fit` (`src/stages/dynamic_gi/tests.rs`),
  `adding_or_removing_a_cascade_keeps_the_others_probes` (`src/stages/dynamic_gi/cascade_tests.rs`).
- **Status.** Rule.

#### G-3 A finished frame without the stage restarts it

- **Rule.** When a frame that does not run the stage (dynamic GI off, ray data disabled, no volume
  installed) is finished, the committed probes are dropped and the next frame starts fresh. A frame
  that is not finished commits nothing.
- **Raised by.** Toggling the setting or the volume.
- **Stays triggered while.** Nothing: it needs a setting or content change.
- **Source.** SGL3D's own. Code: `src/stages/dynamic_gi.rs` (`DynamicGi::prepare`, `DynamicGi::finish_frame`).
- **Guard.** `the_probes_restart_only_for_another_placement_or_scene_or_a_frame_without_them` (`src/stages/dynamic_gi/tests.rs`).
- **Status.** Rule.

#### G-4 A scroll clears the planes that enter

- **Rule.** When a volume scrolls by whole spacings, the probes whose lattice coordinates entered
  are reset to fresh, unblended probes and their data texel zeroed before allocation; a move of a
  whole lattice or more clears every probe. The others keep their state, as do the other volumes'.
- **Raised by.** A volume that follows the camera: its origin given passing half a spacing from its
  first probe on an axis.
- **Stays triggered while.** The camera travels: the leading planes are always fresh and light
  nothing until their pose and class are usable (G-5). At speed with a small volume much of it is
  unconverged. The planes of a volume a coarser one follows enter where it has no share, so
  receivers there keep the coarser
  one's light. An origin held at half a spacing from a probe scrolls back and forth and keeps one
  plane fresh.
- **Source.** RTXGI's `DDGIClearScrolledPlane` (practice only). Code: `src/stages/dynamic_gi.rs`
  (`DynamicGi::encode`), `src/stages/dynamic_gi/update.wgsl` (`scroll`, `ddgi_entered`).
- **Guard.** `a_scroll_starts_only_the_probes_that_enter`, `a_scroll_keeps_each_probe_where_it_lies`
  (`src/stages/dynamic_gi/tests.rs`); `scrolling_one_cascade_leaves_the_others_word_for_word`
  (`src/stages/dynamic_gi/cascade_tests.rs`), `a_scroll_step_moves_no_receivers_light`
  (`src/stages/dynamic_gi/cascade_sample_tests.rs`).
- **Status.** Rule.

#### G-5 A probe's first active blend starts afresh

- **Rule.** Seed each observed irradiance texel at its first non-backface result with the weight of that
  observation (G-6). Sky visibility counts all observed rays including sky-blocking backfaces.
  Seed observed depth moments from that turn. A fresh probe or a full spherical grant after
  relocation or inactivity starts missing texels at zero irradiance (age zero), whole sky
  and maximum-distance moments. Sparse inactive probes can keep unobserved history privately
  across four-ray turns (G-7, G-9). They keep their offset and fixed-ray cycle ([D-197](../decisions.md)).
  Confirmation requires an active probe and at least 32 sphere rays, excluding directed
  emitter rays. A complete cold lattice keeps immediate first light. An unpushed first
  observation with no backfaces can also contribute immediately at initial readiness:
  its sample was taken from the final pose. Otherwise, the first turn establishes coverage
  and relocates privately. A subsequent complete observation after fixed classification
  replaces that provisional seed, including depth, and starts visibility age at one.
  An inactive probe waking with a full observation also starts at age one. A sparse
  wake remains provisional until a full observation arrives.
  Give confirmed probes increasing influence over four traced turns (four independent
  estimates would halve the single-estimate standard error). Dormancy leaves a probe
  active for moving receivers, so a confirmed probe keeps its readiness when a surface
  enters or leaves its cell. Readiness controls competition with other estimates and
  never attenuates the only available classified sample. Scrolling retains the count
  wherever it retains the probe. Edits to a lit probe do not restart this ramp.
- **Raised by.** G-1 to G-4, and an inactive probe becoming active after relocation or a geometry edit (G-9).
- **Stays triggered while.** Until classification and while a probe remains inactive.
- **Source.** Modified from Wicked Engine (which starts every probe on frame 1) and RTXGI active-probe
  history practice. Code: `src/stages/dynamic_gi/update.wgsl` (`update_irradiance`, `update_depth`).
- **Guard.** `four_ray_updates_keep_unobserved_depth_and_irradiance_history`,
  `inactive_probes_reseed_light_and_depth_on_waking_and_skip_backface_radiance`,
  `a_new_probe_becomes_ready_only_after_its_fixed_classification`
  (`src/stages/dynamic_gi/update_tests.rs`),
  `provisional_light_waits_for_classification_without_admitting_sky`,
  `a_warming_neighbour_changes_the_mix_without_dimming_an_isolated_cell`
  (`src/stages/dynamic_gi/cascade_sample_tests.rs`),
  `a_cold_stack_fills_a_shadowed_wall_without_a_late_step` and
  `long_a_distant_panel_keeps_its_light_as_cascades_scroll_and_stop`
  (`scenario_dynamic_gi_emitters.rs`).
- **Status.** Rule.

#### G-6 Irradiance history

- **Rule.** Store one full-precision RGB irradiance estimate per directional
  texel. Weigh each batch, including the seed, by min(1, n/32)
  using its effective ray count n. The ordinary gain is this weight divided
  by accumulated weight, capped at 256 observations. Store weight in half
  precision. Very small increments may round away once a history is long,
  but the full-precision RGB mean keeps updating. A confirmed transition or sustained trend
  limits retained weight to the reciprocal of its gain. Retain a fast mean,
  per-ray noise, scheduling inconsistency and the preceding batch's evidence
  of lost light. Only observed texels advance this state.
- **Noise.** For m ≥ 2 contributing directions with cosine weights w, estimate
  variance of the ratio y = ΣwL / Σw by m/(m−1) · Σw²(L−y)² / (Σw)². Add
  the variance of the sum of independently sampled area contributions,
  including misses. Store the standard deviation scaled to one effective ray,
  with effective count n = (Σw)² / Σw², and divide its square by the next
  observation's n. Below two effective rays include inter-turn spread from
  the product of residuals before and after the fast update. Otherwise
  measure spread directly. A changing colour or rising bounce is
  signal and does not enter the noise.
- **Response.** Assess innovation before catch-up, relative to the combined
  errors of new and historical samples. Bound the innovation and lag
  denominators by a binary16 step relative to the long mean (at least
  the smallest subnormal), accounting for fast-mean quantization.
  Preserve the raw radiance of sparse sources. For early observations
  supported by only one ray, cap the ordinary gain at the batch weight
  divided by the fast mean's effective number of full batches. This keeps
  sparse grants proportional even at the cap. Release this bound as the signal
  rises from 1.2 to 2 standard errors, or the ordinary gain drops below it.
- **Evidence.** A two-to-three standard error innovation during an edit
  accelerates the estimate in proportion to the fraction of light replaced.
  A supported onset out of black has no lit history to preserve. For noisy
  changes, use only the displacement independently seen in the current
  batch and the previous fast mean, measured against the uncertainty of
  that mean and the historical three-sigma envelope. Apply the additional
  gain earned by this evidence toward the pooled fast estimate. The fast
  mean takes half the new batch during a full edit and one tenth otherwise.
  Propagate its variance multiplier as (1−a)² times the old multiplier
  plus a²/n, starting at 1/n, with gain a and effective count n.
- **Loss.** Two successive observations of at least four effective rays
  whose upper three-sigma limits fall below history confirm a possible
  loss. Equality never counts (`ddgi_equal_observations_do_not_confirm_blackout`).
  Weigh this evidence by the strongest of edit confidence, historic
  signal strength and sampling density above the maintenance grant. A
  dense batch of 12 effective rays (the expected cosine support of 32
  uniform sphere rays) can thus establish a blackout even
  outside an edit window. A pair of noisy misses on a sparse grant cannot
  by itself extinguish a source. A partial loss takes half the response
  of complete darkness because it needs two observations for support.
- **Scheduling.** Count the excess innovation above two standard errors
  before smoothing at 0.08 per turn. Saturate only after integration so
  a large unexpected change can request a fresh turn immediately.
- **Raised by.** Lighting changes and ray noise.
- **Stays triggered while.** Far probes follow slower because they take turns less often (G-12).
- **Source.** Wicked Engine `ShaderInterop_DDGI.h` (`MultiscaleMeanEstimator`),
  adapted with effective sample counts and a common response for rising and
  falling light. RTXGI `ProbeBlendingCS.hlsl` edit hysteresis (practice only).
  Code: `src/stages/dynamic_gi/common.wgsl` (`multiscale_mean_estimator`).
- **Guard.** `repeated_traces_preserve_the_rooms_rgb_channels`,
  `a_single_bright_hit_does_not_get_a_panels_edit_response`,
  `sub_texel_changes_accumulate_and_repeated_darkness_extinguishes_a_noisy_light`,
  `reflected_light_tracks_a_colour_switch_dimming_and_blackout`,
  `sliding_door` and `demolition_and_rebuild` in `scenario_lighting`,
  `the_bounce_carries_light_between_the_walls_damped` and `scenario_dynamic_gi_emitters`.
- **Status.** Rule.

#### G-7 An unobserved texel keeps its history

- **Rule.** A texel to which no ray contributes (weight at most 1e-4) keeps its estimator, sky
  visibility or depth moments unchanged, where Wicked and RTXGI blend zero.
  The next observation continues at the same confidence, except when a new pose or
  wake replaces the entire seed under G-5. A gap cannot shorten the history or
  promote a subsequent pair of noisy samples.
- **Raised by.** Few rays on dormant or inactive probes.
- **Stays triggered while.** Not a rejection.
- **Source.** SGL3D's own. Code: `src/stages/dynamic_gi/update.wgsl` (`update_irradiance`, `update_depth`).
- **Guard.** `four_ray_updates_keep_unobserved_depth_and_irradiance_history`,
  `backface_gaps_preserve_a_converged_estimate_across_sparse_turns` (`src/stages/dynamic_gi/update_tests.rs`).
- **Status.** Rule.

#### G-8 Depth, sky visibility and relocation blends

- **Rule.** Depth moments and sky visibility blend at the reciprocal of the turn number
  during the first cycle on turns with at least 32 light rays (G-5).
  Sparse and later turns normally blend at 0.02.
  During the affected probe's G-12 geometry edit window raise the depth weight to at least the change in mean
  distance divided by maximum distance. Raise sky weight to at least the absolute
  change in open fraction scaled by the observed ray count up to 32 rays.
  A local blocker can also change sky visibility beyond the stored depth.
  Keep a sky update pending for three observed turns within the radius where
  the moved bounding sphere can cover at least 1/32 of a cosine-weighted
  hemisphere. Mix toward the observed fraction using its effective count
  (sum of cosine weights)² / sum of squared weights, with four samples of
  prior weight and at most half of the new observation per turn. Do not
  amplify an unrelated volume on every frame a prop moves.
  The probe offset moves by `4 / max(ray_count, 16)` of the turn's pushes on its first turn
  (`!probe.blended`, stepping full `DDGI_KEEP_DISTANCE` off a coplanar plane without overshooting reach)
  and blends toward the turn's pushes at 0.01 a turn thereafter, clamped to half a spacing; none has a
  rejection. Each ray whose depth, less 0.01, is under 0.1 of the volume's longest ray distance (0.15
  spacings) pushes the probe back along it by the difference. A back face's depth there is 0.9 of its
  distance, for a single-sided material as for a double-sided one, not the fifth a single-sided one's
  ray holds for the depth map, so a back face pushes from within 0.17 spacings. A primary ray leaving the
  front side of a coplanar single-sided surface (an exact `t = 0` back-face tie) steps to `2^-126`
  (`scene_ray_after`, `DDGI_MOST_COPLANAR_SKIPS = 2`), keeping strictly positive back-face distances and
  front-face hits at 0 as hits to the depth map, sky visibility, relocation and class (G-9) alike
  ([D-197](../decisions.md)).
- **Raised by.** Every turn.
- **Stays triggered while.** During the edit window, only for observed directions.
- **Source.** Wicked Engine `ddgi_updateCS.hlsl` and, for a back face's 0.9, `ddgi_raytraceCS.hlsl`,
  modified on the first turn's ray-count-normalized relocation step and coplanar outgoing backface skip
  ([D-197](../decisions.md)). Sky visibility and the edit response are SGL3D's own (D-59, D-201).
  Code: `src/stages/dynamic_gi/trace.wgsl` (`ddgi_trace_ray`), `src/stages/dynamic_gi/update.wgsl`
  (`update_irradiance`, `update_depth`), `src/stages/dynamic_gi/common.wgsl` (`ddgi_ray_keep_depth`, `ddgi_ray_hit`).
- **Guard.** `four_ray_updates_keep_unobserved_depth_and_irradiance_history`
  (`src/stages/dynamic_gi/update_tests.rs`), which holds the sky visibility's blend to 0.02 a turn;
  `a_ray_that_meets_a_surface_at_no_distance_is_a_hit_to_every_rule` (the same file);
  `a_probe_records_the_share_of_its_rays_that_reach_the_sky`,
  `a_distant_shutter_exposes_half_the_sky_without_a_long_tail`,
  `a_back_face_beyond_wickeds_reach_moves_no_probe`,
  `a_back_face_within_wickeds_reach_pushes_its_probe_as_wickeds_does`,
  `coplanar_probes_on_a_backed_surface_relocate_and_light_without_dark_discs`
  (`src/stages/dynamic_gi/tests.rs`).
- **Status.** Rule.

#### G-9 Probe classification

- **Rule.** A probe is inactive (weighs nothing) when more than 0.25 of its rays meet back faces,
  and dormant (lights moving receivers alone) when no fixed ray meets a front face within its cell;
  the class is set from its first turn's rays, then from its 32 fixed rays over each cycle of 8 turns.
  During a geometry edit in its reach, an inactive probe checks the complete
  fixed set in a single turn and discards partial counts from earlier poses.
  Inactivation removes the probe immediately. A newly eligible probe enters at the readiness
  G-5 gives it. Ordinary moving receivers do not affect classification.
  A dormant probe may still light moving surfaces, even while paused
  (`ddgi_moving_receiver_samples_a_paused_volume`).
- **Raised by.** Geometry about the probe.
- **Stays triggered while.** A probe whose backface share sits near 0.25 can change class once per cycle.
- **Source.** RTXGI `ProbeClassificationCS.hlsl` (practice only), modified. Code:
  `src/stages/dynamic_gi/update.wgsl` (`update_depth`), `src/stages/dynamic_gi/common.wgsl` (`ddgi_probe_active`).
- **Guard.** `a_retained_cascade_rechecks_a_door_that_moved_before_a_rebase`,
  `opening_a_door_restores_sky_light_before_the_shadow_can_pop`,
  `a_probes_class_holds_still_while_what_it_sees_does` (`src/stages/dynamic_gi/tests.rs`);
  `a_ray_that_meets_a_surface_at_no_distance_is_a_hit_to_every_rule`
  (`src/stages/dynamic_gi/update_tests.rs`), for a front face at the probe itself.
- **Status.** Rule.

#### G-10 Convergence pause and its change detection

- **Rule.** A volume pauses (traces nothing, its probes holding their light) once the mean
  active-probe variability over a window of 16 turns of its slowest probe falls by less than a tenth from
  the last window's, every probe has started and nothing changed, and every other volume of the
  scene had settled so too, since its hits take their light. Windows start after ramp-up,
  count time between scheduled turns, and include dormant and inactive probes in the
  longest period so classification can catch up after edits. Changes affecting the volume,
  including local occluder or light edits in its reach,
  structural deformation edits and adopted hardware ray-geometry updates on the
  hardware path, the frame data other than the shadow cascades, the clock
  and the volumes' fades, the bound environment, a procedural sky's sharp capture revision
  (X-5), the ray budget or the local-lights switch, or a restart, reset the window. A scroll
  changes a volume's placement in the frame data and resets it; a fade, which moves with a camera
  every frame between scrolls, does not. Runtime grid changes and ray-emission changes (including procedural parameter or clock edits) reach the
  convergence check through local radiance edits. A ray field change or removal
  follows the GI-visible meshes even after a trial frame freed their chain.
  A masked or untraced mesh emits no edit. Ignore the grid placement
  in the global frame comparison so rebasing alone never changes lighting.
  Rigid mover and light edits outside the
  cascade's reach leave its running window intact. Since probe rays can also meet
  distant surfaces, wake a paused cascade for ordinary revalidation on such an
  edit. Keep at least one slowest-probe period for rechecks after the last
  distant edit before finishing the window. Distant edits preserve an
  active window's sums and invalidate its comparison baseline. Require
  a fresh full comparison window after these rechecks before pausing.
- **Raised by.** A probe-visible edit, including a moving structure's pose.
  Ignore ordinary moving receivers, their emission, deformation and animated records.
  Edits to a model or material used only by such receivers or hidden from
  captures leave the volume paused.
  Publishing or moving a specular probe leaves diffuse hits unchanged. Under a procedural sky,
  the frame capturing level zero (X-5), including the cycle a change of the camera's
  height starts, whose own backdrop values in the frame data (`Inputs::of` zeroes them) the window
  ignores.
- **Stays triggered while.** Local structural edits keep affected cascades awake. Distant activity can cause ordinary rechecks, without dropping history.
- **Source.** RTXGI sample's pause (practice only), modified. Code: `src/stages/dynamic_gi/inputs.rs`
  (`Inputs::advance`), `src/stages/dynamic_gi/allocate.wgsl` (`ddgi_paused`),
  `src/stages/dynamic_gi/update.wgsl` (`settle`).
- **Guard.** `ddgi_ordinary_motion_preserves_a_settled_volume`,
  `ddgi_shared_edits_follow_capture_visible_contributors`,
  `ddgi_moving_receiver_samples_a_paused_volume`,
  `ddgi_ordinary_deformation_does_not_wake_probes`,
  `ddgi_ordinary_animated_records_do_not_advance_lighting`,
  `ddgi_ordinary_emission_does_not_light_the_room`,
  `ddgi_rays_skip_ordinary_movers_but_other_rays_hit_them`,
  `ddgi_directional_visibility_respects_structure_and_material`,
  `a_converged_volume_traces_nothing_until_what_its_light_follows_changes`,
  `distant_motion_and_light_edits_leave_a_sealed_rooms_history_alone`,
  `a_render_origin_move_translates_the_volume_and_keeps_its_probes`,
  `distant_dormant_probes_find_a_new_floor_before_pausing`,
  `the_clock_changes_the_probes_inputs_only_where_a_surface_moves`,
  `a_sky_atlas_refreshing_under_held_lights_changes_the_probes_environment`
  (`src/stages/dynamic_gi/tests.rs`).
- **Status.** Rule.

#### G-11 A ray-budget change keeps the probes

- **Rule.** A change of `Settings::dynamic_gi` (the most rays a probe traces) rebuilds the ray
  textures and keeps every probe's state.
- **Raised by.** A settings change.
- **Stays triggered while.** Not applicable.
- **Source.** SGL3D's own. Code: `src/stages/dynamic_gi.rs` (`DynamicGi::prepare`).
- **Guard.** None.
- **Status.** Rule.

#### G-12 Turn periods

- **Rule.** A probe traces once in a period that grows with its distance from the camera (up to
  `DDGI_PERIOD_CAP` frames), shortened while its light is inconsistent beyond 0.2, and lengthened by a
  power of two when requests exceed the budget; between turns it keeps its light. Where a room of the
  budget still holds less than its probes ask (the boundary bin's starting probes, the shortened
  turns' spare, or the turns at the longest stride), the probes that trace are those whose claims fit
  in a claim order fixed by the frame alone ([D-85](../decisions.md)), so the same frames update the same
  probes on every run.
  Active surface probes request their distance band's density while
  warming, edited, inconsistent, near a moving receiver or on a one-frame
  period. Settled surfaces elsewhere use sixteen maintenance rays in view,
  eight outside. Camera visibility limits maintenance alone. A provisional
  active probe, or an inactive one affected by geometry, gets at least
  32 sphere rays on its next turn. Other idle probes request four. The ledger and stride
  schedule these actual requests. Separate 16-bit sphere and emitter
  counters advance by the granted groups of four only. Each sphere
  group stratifies the sphere. Per lattice cell a sample keeps its direction
  and light draw across changes in batch size and timing. The tier
  determines the material footprint. Classification rays remain separate.
  A local edit requests four traced turns of response. A skipped probe
  keeps the edit until it receives a grant. An inactive probe that is
  still blocked after a complete classification can retire the geometry
  edit early. Global changes retain eight submitted frames of response.
  Frame lighting and local light changes affect radiance only. A moving
  rigid structure affects geometry in its swept bounds plus the probe's
  depth and classification reach. Also update radiance within the projected shadow of the sweep
  clipped to each local light and cascade reach and along the
  directional shadow. For local and directional lights include front hits
  within the maximum world-space diffuse transmission thickness of a
  shadowed back point, even when that point lies outside the clip.
  A lamp or decal affects its old and new bounds.
  Runtime grid writes raise only local `light_turns` in the written box plus
  its sampling footprint. A grid scroll affects only departing and entering
  slabs. Replacement or a change of filtering affects the old and new bounds.
  None of these changes starts a geometry or global lighting edit window.
  Local overrides update radiance and also geometry if coverage changes.
  Model replacements and transport material writes retain the volume-wide
  geometry response only for models with a capture-visible static or moving
  structure placement. Traced structural deformation also retains it.
  A quality change, a scroll or a specular probe refresh alone starts
  neither edit window.
- **Raised by.** Distance and the ray budget.
- **Stays triggered while.** Not a rejection: far probes answer a lighting change later.
- **Source.** Wicked Engine surfel GI ray budget and periods, modified (Wicked reserves rays by
  atomics in dispatch order). Code: `src/stages/dynamic_gi/allocate.wgsl` (`ddgi_period`,
  `ddgi_turn`, `ddgi_shortened_period`, `claim`).
- **Guard.** `ddgi_shared_edits_follow_capture_visible_contributors`,
  `ddgi_shadow_covers_front_hit_of_thick_receiver`,
  `ddgi_local_shadow_bounds_cover_occluded_receivers`,
  `ddgi_local_shadow_bounds_leave_unrelated_cells_alone`,
  `ddgi_shadow_projection_handles_parallel_and_oversized_sources`,
  `active_probes_use_their_turns_in_a_mostly_dormant_volume`,
  `light_ray_prefixes_survive_scroll_and_different_grants`,
  `requests_past_the_budget_lengthen_every_period_and_starve_none`,
  `two_runs_trace_the_same_probes_where_their_requests_pass_the_budget`
  (`src/stages/dynamic_gi/allocation_tests.rs`);
  `two_renderers_given_the_same_frames_hold_the_same_probes` and its `_tracing_in_hardware` twin
  (`src/stages/dynamic_gi/tests.rs`).
- **Status.** Rule.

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
  rotation follow the frames since history restarted; the ray-traced shadow seed and the dynamic GI
  ray rotation follow the stages' own counters. None drops history; each is the variation a temporal
  pass must absorb, so every rejection rule in this file shows it.
  Offline samples (F-18) use the output frame and sample index for screen
  noise and traced shadows. Dynamic GI updates once at the first sample.
- **Raised by.** Every frame.
- **Stays triggered while.** Always.
- **Source.** See AO-9, V-9, S-35, S-26, G-12. Code: `src/stages/opaque/mod.rs`, `src/stages/fog.rs`,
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
filtering coalesce into the next capture. Only sharp recapture wakes
dynamic GI for a layer edit. `CaptureSession` uses each sample’s time
and cut. Only the last sample commits, so earlier samples may repeat
uncommitted work. GI still uses the first sample. Covered by `sky_layer_cycle`
and `every_stage_compiles_in_jobs_for_offline_capture`.

-  **Rule.** The sky stage's environment atlas follows the sky-view table over a 16-step
  cycle, one step per finished frame, written in place. A cycle under way runs to its end
  before the next starts, so a change that arrives the frame after a capture reaches the
  sharp level 16 frames later, counting the frame of the change, and the roughest level,
  which diffuse environment light reads, 31 frames later; a change to an idle atlas reaches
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
  GI follows the primary view's sharp revision, even when another view's
  atlas has completed the same number of cycles (`sky_layer_primary_view_switch`).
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
