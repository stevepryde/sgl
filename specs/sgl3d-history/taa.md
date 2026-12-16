# SGL3D temporal history: temporal antialiasing (TAA)

Part of the [SGL3D temporal history register](../sgl3d-history.md).

## Temporal antialiasing (TAA)

TAA keeps one accumulated colour history with a confidence in its alpha, and a
closest-motion history whose B and A channels carry two recovery holds. SGL3D runs it
with `BICUBIC_FILTER | MOTION_ADAPTIVE_HISTORY` and `TemporalStabilityFactor` 0.88, so
history at rest is only lightly rectified and is pulled back to full strength by the
camera, motion, depth disocclusion, the scene's signal and the responsive masks. A
continuously running game most often trips the shader-material composition mark (T-29),
the masks' hold (T-25), a pixel's own sub-pixel motion (T-22) and the reach of
anything moving (T-23): each keeps pixels at full strength in a picture that looks
still. The view-wide signals (T-20, T-21) need the camera to move beyond f32 rounding,
or content to change with no motion vector and no footprint (M-9, F-10); an instance
spawned, removed, hidden or swapped arms the pixels it marks (M-23).

### Resting and full strength

Every adaptive rule acts through one strength `s` in [0, 1] per pixel
(`ComputeTemporalAccumulationPS`):

- **At rest** (`s = 0`): box strength 0.1 (history moves a tenth of the way to its
  clipped value), current weight 0.12 × 0.3 = 0.036, so history keeps at most 0.964.
- **Full strength** (`s = 1`): box strength 1 (history fully clipped), current weight
  0.12, so history keeps at most 0.88.
- **Hold.** A recovery hold is 12 frames. The motion hold (B channel) ramps strength
  linearly from 1 to 0 over its 12 frames; the mask hold (A channel) keeps full strength
  for all 12 frames.

In the entries below, "full strength" means `s = 1` and "arms the hold" means the
pixel's motion hold is set to 12.

### History restarts

#### T-1 Accumulation reset

- **Rule.** When the effect has no previous frame (first execution, or buffers just
  recreated), or `FrameDesc::index` is not the previous executed index plus one
  (wrapping), or `TemporalAntiAliasingAttribs::reset_accumulation` is non-zero, the
  resolve writes the current colour with confidence 0.5, arms the hold and clears the
  mask hold, over the whole view. Accumulation recovers through the confidence ramp
  (T-26): history weight 0.88 after about 7 frames, 0.964 after about 26.
- **Raised by.** SGL3D's reset decision (T-4), which passes the camera history's frame
  count as the index.
- **Stays triggered while.** Nothing: it lasts one frame, unless T-4 fires again.
- **Source.** DiligentFX `TemporalAntiAliasing.cpp` (`UpdateConstantBuffer`), faithful
  but for "no history" as `None` rather than `~0u` (DFX-50).
  Code: `crates/sgl-post-fx/src/temporal_anti_aliasing.rs` (`AccumulationBufferInfo::update_constant_buffer`).
- **Guard.** `taa_feature_change_restarts_confidence_and_convergence`
  (`tests/sgl-post-fx/tests/execute.rs`); `a_cut_a_resize_and_another_scene_restart_history`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-2 Buffers recreated on a size or motion-format change

- **Rule.** When the render size changes, or `MOTION_ADAPTIVE_HISTORY` is toggled (the
  closest-motion format changes between RG16F and RGBA16F), the effect recreates its
  accumulated and closest-motion buffers cleared to zero and forgets its last frame, so
  the next frame is a T-1 reset over the whole view.
- **Raised by.** Window resize, render-scale or FSR quality change; a flag change by a
  direct `sgl-post-fx` caller.
- **Stays triggered while.** Nothing: it needs a setting change.
- **Source.** DiligentFX `AccumulationBufferInfo::Prepare`, modified so recreation resets
  (DFX-53); the format check is SGL's own.
  Code: `crates/sgl-post-fx/src/temporal_anti_aliasing.rs` (`AccumulationBufferInfo::prepare`).
- **Guard.** `taa_a_resize_resets_accumulation` (`tests/sgl-post-fx/tests/execute.rs`);
  `taa_adaptive_format_switch_resets_at_same_extent_in_both_directions`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`).
- **Status.** Rule.

#### T-3 Placeholder frame and withheld jitter

- **Rule.** When no resolve pipeline exists yet for the frame's feature flags and depth
  convention at `prepare_resources` (the first frame of a `TemporalAntiAliasing`, and the
  first after any feature-flag change), the effect writes the placeholder instead of
  resolving: current colour, confidence 0.5, the raw (not closest) motion, the hold
  armed and the mask hold cleared, over the whole view; `get_jitter_offset` returns zero
  for that frame. Accumulation recovers as after T-1.
- **Raised by.** Creation of SGL3D's post-effect context (T-6), always together with a
  T-4 reset. SGL3D's flags stay constant. The first frame that binds a different
  mask count creates the matching resolve and continues the existing history.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** DiligentFX's placeholder (DFX-2), modified to load the colour as the
  resolve does and to start confidence at 0.5 (DFX-47).
  Code: `crates/sgl-post-fx/src/temporal_anti_aliasing.rs` (`prepare_resources`,
  `compute_placeholder_texture`); `TAA_ComputeTemporalAccumulation.wgsl` (`ComputePlaceholderPS`).
- **Guard.** `taa_first_frame_takes_an_unfilterable_colour`,
  `taa_feature_change_restarts_confidence_and_convergence`
  (`tests/sgl-post-fx/tests/execute.rs`).
- **Status.** Rule.

#### T-4 SGL3D's reset decision

- **Rule.** When the view's history is not valid (T-5), or the DiligentFX context
  did not run in the view's last finished frame (its kept frame index is not this
  frame's `HistoryFrame::frames` less one, or none), `PostFx::prepare` asks TAA (and
  Crystal SSR) to reset (T-1), renders the frame without jitter, clears the previous
  effect depth to the far plane and uses the current camera as the previous one, over
  the whole view. A frame rendered again reads and writes the same halves: its
  `frames` is the first rendering's, and the halves follow its parity. TAA's own rule
  (`sgl-post-fx`, DFX-12, DFX-50) repeats a repeated index's reset, and the frame after an
  unfinished reset is a reset again (F-1), so it repeats index 0 rather than meeting
  the index gap from the unfinished reset's 0 to its own.
- **Raised by.** Camera cuts, resizes and scene changes (T-5); a frame after one in
  which the context did not run (F-4, F-5).
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own, after Hydrogent's `HnPostProcessTask::Prepare`.
  Code: `crates/sgl-3d/src/view/post_fx.rs` (`PostFx::prepare`, `PostFx::settle`),
  `crates/sgl-post-fx/src/temporal_anti_aliasing.rs` (`update_constant_buffer`).
- **Guard.** `a_cut_a_resize_and_another_scene_restart_history`,
  `an_unfinished_frame_restarts_nothing`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `consecutive_frames_continue_across_the_frame_count_s_wrap`
  (`crates/sgl-3d/src/view/history.rs`); `a_repeated_frame_index_keeps_history`
  (`tests/sgl-post-fx/tests/execute.rs`).
- **Status.** Rule.

#### T-5 Renderer resets

- **Rule.** When `FrameInput::camera_cut` is set, a `View::resize` changed the targets
  (any size, the High preset's bloom targets, or FSR started, stopped or recreated), or
  the scene differs from the last finished frame's, the frame's history is not valid and
  TAA resets through T-4 (the sources are F-1 and F-2) over the whole view.
- **Raised by.** Camera cuts, window and setting changes, scene switches.
- **Stays triggered while.** Nothing: each is one frame. A preset change between Low and
  High resets TAA even at an unchanged size.
- **Source.** SGL3D's own.
  Code: `crates/sgl-3d/src/renderer/view.rs` (`View::resize`, `View::begin_history`).
- **Guard.** `a_cut_a_resize_and_another_scene_restart_history`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-6 TAA dropped with the post-effect context

- **Rule.** When a frame runs neither TAA nor Crystal SSR, the view drops its
  post-effect context; when the frame's TAA choice differs from the context's, it
  recreates it. Either discards TAA's history over the whole view; the new context
  starts with T-3 and T-4.
- **Raised by.** Switching antialiasing; an FSR failure handing over to TAA; a frame whose
  projection is not SGL3D's infinite reversed-Z perspective (`p[3][3] == 0`,
  `p[2][3] == -1`, `p[2][2] == 0`, `p[3][2] > 0`), for which SMAA replaces TAA.
- **Stays triggered while.** Nothing: it needs a setting or camera-kind change. A game
  that alternates camera kinds (an orthographic cutscene) restarts TAA at each switch.
- **Source.** SGL3D's own.
  Code: `crates/sgl-3d/src/renderer/view_stages.rs` (frame setup of `post_fx`);
  `crates/sgl-3d/src/renderer/effective.rs` (`post_fx_camera`).
- **Guard.** None.
- **Status.** Rule.

### Reprojection

#### T-7 Reprojection outside the screen

- **Rule.** When a pixel's position less its closest motion lies outside the viewport,
  the resolve writes the current colour with confidence 0.5, arms the hold and clears
  the mask hold, for that pixel. It recovers through the confidence ramp and the hold.
- **Raised by.** Screen edges during camera motion; objects entering; surfaces behind the
  previous camera, whose G-buffer motion is set to the two-screen limit.
- **Stays triggered while.** Nothing beyond the band entering the view.
- **Source.** DiligentFX, faithful, using the closest motion (DFX-13).
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** `taa_border_pixels_take_the_screens_motion`,
  `taa_surfaces_behind_the_previous_camera_take_no_history`
  (`tests/sgl-post-fx/tests/execute.rs`).
- **Status.** Rule.

#### T-9 Closest motion

- **Rule.** Every pixel takes the motion of the nearest-depth texel in its 3x3
  neighbourhood (clamped to the screen), which drives reprojection (from 0.01 pixels a
  frame; a still pixel reads its own history, T-11), motion-difference
  rejection, the stillness test, the motion amount, the box width and the depth test's
  tolerance, over a 1-pixel band at depth edges.
- **Raised by.** Depth edges: a background pixel beside a moving foreground takes the
  foreground's motion, reads history from where the foreground came from and arms the
  hold (T-22).
- **Stays triggered while.** A moving object is in view: its 1-pixel outline band.
- **Source.** Godot `taa_resolve.glsl` (`get_closest_pixel_velocity_3x3`) with DiligentFX's
  `ComputeClosestMotion.fx` search (DFX-13), clamped as Godot and Bevy clamp (DFX-42).
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`SampleClosestMotion`).
- **Guard.** `taa_closest_motion_is_the_nearest_depth_in_3x3`,
  `taa_border_pixels_take_the_screens_motion` (`tests/sgl-post-fx/tests/execute.rs`).
- **Status.** Rule.

#### T-27 Bicubic history fetch

- **Rule.** Under `BICUBIC_FILTER` the resolve reads history colour and confidence with a
  five-tap Catmull-Rom filter through a linear clamp sampler, floored at zero. Its lobes
  overshoot at edges, which the box (T-13) bounds; a low-confidence neighbour lowers the
  confidence read by the pixels beside it, over a 4x4 texel footprint. A still pixel
  (T-11) reads at its own centre, where the filter returns its texel exactly; at rest
  the box applies a tenth of its clip, so a fetch a fraction of a texel off every frame
  would accumulate its overshoot.
- **Raised by.** Always.
- **Stays triggered while.** Nothing beyond a reset's ramp spreading about a pixel
  further.
- **Source.** DiligentFX (Jimenez, Filmic SMAA), faithful; Filament's deringing of the
  fetch is not ported.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`SamplePrevColorCatmullRom`).
- **Guard.** `taa_reprojecting_a_step_by_a_fraction_of_a_pixel_stays_within_its_levels`
  (`tests/sgl-post-fx/tests/execute.rs`); `moving_the_origin_during_a_pan_changes_nothing`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-34 Motion and depth-motion inputs

- **Rule.** See M-1, M-2, M-12, M-18 and M-20: TAA reprojects
  with the G-buffer's unjittered motion (a receiver's where one is the surface), takes
  depth motion as usable only where its validity W is above 0 (never for the sky), and
  treats only depth 0, the sky's, as sky.
- **Status.** Rule.

### Rejection terms

#### T-10 Motion-difference rejection

- **Rule.** When a pixel's closest motion differs from the previous frame's closest motion
  at its reprojected position by more than 2.5 pixels, the resolve moves 0.01 of the
  frame's weight per further pixel from history to the current frame, for that pixel
  (none left about 100 pixels beyond the threshold). It applies under every flag,
  subtracted from the history weight before the confidence cap (T-26). It recovers the
  next frame without the difference, then through the confidence ramp.
- **Raised by.** Motion changing between frames at a pixel: acceleration, an object
  crossing a differently moving background, camera shake.
- **Stays triggered while.** Continuous strong camera shake; nothing in a still picture.
- **Source.** Godot `taa_resolve.glsl` (`get_factor_disocclusion`) and `taa.cpp`
  (`disocclusion_threshold`), combined with DiligentFX's confidence (DFX-14); keeping it
  under the Filament-derived adaptive path is SGL3D's own.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`);
  constants in `TemporalAntiAliasingStructures.wgsl`.
- **Guard.** `taa_rejects_history_gradually_by_motion_change_not_speed`
  (`tests/sgl-post-fx/tests/execute.rs`).
- **Status.** Rule.

#### T-13 Variance box, min/max box, jitter-aware reconstruction and clip

- **Rule.** The current frame sample is reconstructed from its 3×3 neighbourhood by an exact
  4-term Blackman-Harris window (`r = 1.0`) evaluated at `d = offset − J_px` in tone-mapped
  `c / (1 + c)` RGB space, clamped to the 3×3 RGB min/max range and converted to YCoCg
  (`YCOCG_COLOR_SPACE`, `GAUSSIAN_WEIGHTING` centered at the same unjittered `d`). Every
  pixel's history is clipped towards its 3×3 neighbourhood mean (clamped into the box) within
  a resolution-independent box of `mix(1.25, 0.75, smoothstep(0, 0.02, speed))` standard
  deviations (closest motion in UV units), intersected with the min/max box halfway between
  the cross's and the 3×3's, floored on YCoCg chroma axes `(Co, Cg)` by Filament's
  `0.002` minimum box half-width (`TAA_MIN_CHROMA_BOX_HALF_WIDTH`), and clamped back to the
  3×3 RGB min/max range after `YCoCgToRGB`. The adaptive path keeps Filament's `0.1`
  resting box strength for the tight variance box and applies a contrast-gated `0.50` outer
  3×3 RGB hull clamp when history sits more than `1.25×` the local RGB span outside
  `[RGBMin, RGBMax]`. The largest absolute RGB excursion gives its direction.
  The clamp acts at the current adaptive strength until the two preceding
  samples exceeded the full rounding margin on the same side as the
  current excursion. Negative values in `ClosestMotion.w`
  record one (−1 down, −2 up) or at least two (−3 down, −4 up) consecutive
  excursions. An active mask hold takes priority. The legacy path uses the
  variance clip fully.
- **Raised by.** Any neighbourhood variation. A flat luma neighbourhood gives
  a zero-width luma box while chroma keeps its floor.
- **Stays triggered while.** A consistent excursion persists. Motion, masks
  and disocclusion raise rejection immediately in proportion to strength.
- **Source.** Filament `taa.mat` (jitter-aware reconstruction, min/max box intersection,
  `kMinBoxHalfWidth` on chroma), Karis 2014 (Blackman-Harris `r = 1.0` in tone-mapped space),
  and Godot `clip_aabb` (`D-151`, #1023).
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`BlackmanHarris1D`,
  `ComputePixelStatisticYCoCgSDR`, `ComputeVarianceGamma`, `ClipToAABB`).
- **Guard.** `taa_jitter_reconstruction_recovers_signed_linear_ramp_both_axes`,
  `taa_resolves_subpixel_strips_and_bars` in `screen_space_reflections.rs`,
  `taa_subpixel_edge_nyquist_suppression_and_coverage_convergence`,
  `taa_ycocg_hdr_impulse_energy_and_flat_chroma_stability`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`);
  `taa_reprojecting_a_step_by_a_fraction_of_a_pixel_stays_within_its_levels`
  (`tests/sgl-post-fx/tests/execute.rs`); `a_channel_flat_at_rest_leaves_the_others_alone`
  (`tests/sgl-3d/tests/scenario_history_taa.rs`).
- **Status.** Rule.

#### T-26 Confidence ramp

- **Rule.** The resolve keeps at most `min(confidence read, 1 − current weight − T-10's
  rejection)` of history, times `1 − disocclusion` under `MOTION_ADAPTIVE_HISTORY`
  (T-18), and stores `min(cap, 1 / (2 − weight kept))` as the next
  confidence; the cap is 0.964 under `MOTION_ADAPTIVE_HISTORY` and
  `TemporalStabilityFactor` (0.985 for still pixels) otherwise. From a reset's 0.5 the
  weight rises as k/(k+1): 0.88 after about 7 frames, 0.964 after about 26. After a
  period at full strength (confidence 0.893) it takes about 18 frames to climb back to
  0.964, overlapping the 12-frame hold ramp, so full rest arrives a few frames after the
  hold ends. Scope: pixel.
- **Raised by.** Resets, holds, rejection and disocclusion.
- **Stays triggered while.** Nothing of its own; it lengthens every recovery slightly.
- **Source.** DiligentFX `ComputeCorrectedAlpha`, with the adaptive cap from Filament's
  feedback; combining DiligentFX's ramp with Filament's hold is SGL3D's own.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeMaxAlpha`, `ComputeCorrectedAlpha`).
- **Guard.** `taa_feature_change_restarts_confidence_and_convergence`,
  `taa_rejects_history_gradually_by_motion_change_not_speed`
  (`tests/sgl-post-fx/tests/execute.rs`);
  `taa_adaptive_a_whole_disocclusion_restarts_the_running_mean`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`), the ramp from 0.5 as an
  equal-weight mean.
- **Status.** Rule.

#### T-8 SkipRejection

- **Rule.** When `skip_rejection` is non-zero, the resolve blends unclipped history at its
  stored confidence over the whole view and arms the hold every frame, so turning it off
  starts a 12-frame ramp from full strength.
- **Raised by.** A direct `sgl-post-fx` caller; SGL3D never sets it.
- **Stays triggered while.** Nothing in SGL3D.
- **Source.** DiligentFX, faithful.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** None.
- **Status.** Rule.

### Legacy flags (not used by SGL3D)

#### T-11 Still pixels

- **Rule.** A pixel whose closest motion is under 0.01 pixels on both axes is still.
  Under every flag a still pixel reads its own history: its previous position is its own
  centre for every history read (colour and confidence, the previous closest motion
  and, under `MOTION_ADAPTIVE_HISTORY`, both holds and the adaptive depth history
  position, which keeps its jitter alignment), so the bicubic fetch lands on its texel
  and returns it (T-27). Its motion is projection and interpolation residue, not
  movement. Without `MOTION_ADAPTIVE_HISTORY` a still pixel also keeps up to 0.985 of
  history and skips the depth test (T-12). Under `MOTION_ADAPTIVE_HISTORY` stillness
  also decides T-22, and the legacy depth test is computed but unused.
- **Raised by.** Classification only.
- **Stays triggered while.** Nothing. A surface moving slower than 0.01 pixels a frame
  keeps its history unmoved: after `n` frames its history lies `n` times its speed
  behind it, and the box (T-13) bounds what that lag leaves, as the relaxed blend does
  for any slow change at rest.
- **Source.** Bevy `taa.wesl` (`MIN_HISTORY_BLEND_RATE`), with SGL's 0.01-pixel threshold
  (DFX-19); reading a still pixel's own history is SGL3D's own (2026-11-18 history
  audit, B-12): reprojected by residue, the Catmull-Rom fetch sat a fraction of a texel
  off and its small over- and undershoot accumulated under the relaxed rectification at
  rest, taking an outline 0.4% below the sky with a camera 100 m sideways of the origin.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`, `ComputeMaxAlpha`).
- **Guard.** `at_rest_taa_holds_silhouettes_still_far_from_the_origin`
  (`at_100_m`, `at_100_m_along_the_forward_axis`)
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`), the read position;
  `taa_adaptive_static_projection_residue_is_not_surface_motion`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`).
- **Status.** Rule.

#### T-12 Legacy depth disocclusion

- **Rule.** Without `MOTION_ADAPTIVE_HISTORY`, when the largest of
  `exp(−|z_reprojected − z_previous| / max(z_reprojected, z_previous))` over the previous
  3x3 neighbourhood (linear depths through the previous projection) is at most 0.9, or the
  reprojected depth lies at or nearer than the previous camera's near plane, the pixel
  keeps no history and its confidence restarts at 0.5. It recovers through the
  confidence ramp.
- **Raised by.** Depth changes of about 10.5% or more; surfaces behind the previous
  camera.
- **Stays triggered while.** Nothing in SGL3D, which does not use these flags.
- **Source.** DiligentFX, faithful, with DFX-32, DFX-42 and DFX-43.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeDepthDisocclusion`);
  `PostFX_Common.wgsl` (`ReprojectDepth`, near-plane sentinel).
- **Guard.** `taa_surfaces_behind_the_previous_camera_take_no_history`,
  `taa_a_changed_near_plane_keeps_history` (`tests/sgl-post-fx/tests/execute.rs`).
- **Status.** Rule.

### Motion-adaptive strength and depth disocclusion

#### T-14 Strength

- **Rule.** Each pixel's strength is the largest of its motion amount (T-24), its motion
  hold over 12 (T-19) and its mask strength (T-25). Box strength is
  `max(mix(0.1, 1, s), disocclusion)` (with T-13's contrast-gated `0.50` outer-hull clamp for
  vacated background and T-35's coherent 5-tap cross shading-change pull for textured
  lighting changes), alpha strength `max(mix(0.3, 1, s), disocclusion)`
  and current weight `0.12 × alpha strength`. Every other adaptive rule acts through it.
- **Raised by.** The rules that feed it.
- **Stays triggered while.** Any of its inputs does.
- **Source.** Filament `taa.mat` (`rawMotionAmount`, `historyBoxStrength`,
  `historyAlphaStrength`); Filament's sky override (`farness`) is not ported, and the
  mask strength is SGL3D's own.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** `taa_adaptive_retains_periodic_subpixel_geometry_without_disabling_rejection`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`); `at_rest_taa_holds_edges_between_surfaces_still`,
  `at_rest_taa_holds_silhouettes_against_the_sky_still`,
  `at_rest_taa_holds_silhouettes_against_a_far_surface_still`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-24 Motion amount

- **Rule.** A pixel's motion amount is `clamp((closest motion in pixels / 1)², 0, 1)`:
  1% at 0.1 pixels a frame, 25% at 0.5, full at 1. Because any motion of 0.01 pixels or
  more already arms the hold (T-22), a moving pixel is at full strength whatever its
  speed, and the amount matters only for motion under 0.01 pixels.
- **Raised by.** Pixel motion.
- **Stays triggered while.** Nothing of its own.
- **Source.** Filament `taa.mat` (`motionAmount`), faithful; T-22 removes Filament's
  gradual sub-pixel response.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** None specific.
- **Status.** Rule.

#### T-15 No usable expected depth

- **Rule.** When a pixel's camera-reprojected depth is at or nearer than the previous
  camera's near plane, and its depth motion is invalid (W at most 0, or the previous
  clip w not positive), disocclusion is 1: history is replaced by the current colour,
  strength is full and the hold is armed, for that pixel.
- **Raised by.** A camera moving forward past surfaces; surfaces behind the previous
  camera.
- **Stays triggered while.** Nothing in a still picture.
- **Source.** SGL3D's own, adapting Filament's expected depth with DFX-32's sentinel and
  NRD's 2.5D depth motion.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`AdaptiveDisocclusion`,
  `AdaptiveMotionExpectedDepth`).
- **Guard.** `taa_adaptive_keeps_history_of_surfaces_moving_in_depth`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`).
- **Status.** Rule.

#### T-16 Categorical sky

- **Rule.** Depth normalized so the near plane is 1 and the far plane 0. When a pixel is
  sky (exactly 0) and no texel of the previous 3x3 neighbourhood (about its
  jitter-aligned history position) was, or its current 3x3 neighbourhood holds no sky and
  every previous texel was sky, disocclusion is 1 for that pixel, however small the
  depth difference.
- **Raised by.** An object leaving or covering the sky, whose depth under SGL3D's infinite
  reversed-Z projection is exactly 0 and no surface's is.
- **Stays triggered while.** Nothing.
- **Source.** SGL3D's own (#791), replacing Filament's `farness` override.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`AdaptiveDisocclusion`).
- **Guard.** `taa_adaptive_sky_and_a_far_surface_replacing_each_other_reject_history`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`);
  `the_sky_a_far_surface_leaves_is_a_disocclusion`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-17 Two-sided depth evidence

- **Rule.** History depth is read at the previous position shifted by the jitter
  difference. For each usable expected depth E (the camera reprojection, and the
  surface's own depth from its depth motion where W > 0), evidence is
  `min(|history − E| − tolerance, max(E − previous 3x3 max, previous 3x3 min − E))`,
  where tolerance is the current raw 3x3 depth range times
  `1 − smoothstep(1, 2, closest motion in pixels)`. The smaller evidence counts, and
  disocclusion is `smoothstep(0, 0.001, max(0, evidence))` in normalized depth, for that
  pixel. A step of `dz` metres at distance `z` exceeds 0.001 only when roughly
  `near × dz / z² > 0.001` (at a 0.1 m near plane: 1 m at 10 m, 100 m at 100 m), so
  disocclusions among distant scenery are not detected by depth. The camera
  reprojection is of the surface the pixel's depth texel holds: its centre unprojected
  through the current camera's jittered matrices with no further shift, projected by
  the previous camera (DFX-64).
- **Raised by.** Real disocclusions; silhouettes of anything moving more than 1 to 2
  pixels a frame.
- **Stays triggered while.** Nothing for still content: the tolerance bounds jitter
  exactly.
- **Source.** Filament `taa.mat` (`depthDisocclusion`, `jitterCorrection`,
  `depthNeighborhoodRange`, `disocclusionHistoryNeighborhood`, the 1-to-2-texel fade),
  modified: Filament skips the test where an object moves; SGL3D keeps it with the
  surface's own expected depth.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`AdaptiveDisocclusion`, `AdaptiveEvidence`);
  `PostFX_Common.wgsl` (`ReprojectDepth`).
- **Guard.** `taa_adaptive_depth_disocclusion_rearms_zero_motion_background`,
  `taa_adaptive_border_depth_alignment_keeps_valid_stable_history`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`);
  `reprojected_depth_is_of_the_surface_a_jittered_texel_holds`
  (`tests/sgl-post-fx/tests/execute.rs`); `a_disocclusion_recovers`,
  `depth_disocclusion_rejects_beyond_the_reach`,
  `a_surface_the_camera_follows_keeps_its_history`,
  `a_surface_moving_along_the_view_keeps_its_history`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-18 Applying disocclusion

- **Rule.** A pixel's disocclusion is the share of its history rejected: the weight
  its rectified history keeps (T-26) is multiplied by `1 − disocclusion`, once, and the
  confidence stored counts only the history kept. It also raises box and alpha strength
  to at least it and arms the hold at `disocclusion × 12` frames. A whole disocclusion
  therefore writes the current colour with confidence 0.5, as a reset does (T-1, T-7),
  and the frames after it average with it equally: `k` frames on, the resolve is the
  mean of the `k + 1` samples since (in `c / (1 + c)`, while the box holds it), until
  T-26's cap takes over.
- **Raised by.** T-15, T-16, T-17.
- **Stays triggered while.** A partial disocclusion `d` repeated at a pixel every frame
  settles the weight its history keeps at the smaller of the cap times `1 − d` and
  `1 − √d` (0.9 at 0.01, 0.5 at 0.25). Still content has none (T-17).
- **Source.** DiligentFX `TAA_ComputeTemporalAccumulation.fx`
  (`Alpha = RGBHDRPrevColor.a * MotionFactor * DepthFactor`, the confidence corrected
  from the weight kept), applied to Filament `taa.mat`'s continuous disocclusion.
  Filament keeps no confidence: it blends disoccluded history towards the current
  colour at its fixed feedback, which SGL3D did until #972 while leaving DiligentFX's
  confidence as it was, so the frame after a whole disocclusion kept 0.887 of that one
  sample (`sgl-post-fx` PROVENANCE.md, "Disocclusion and confidence"). Arming the hold
  continuously is SGL3D's own.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** `taa_adaptive_a_whole_disocclusion_restarts_the_running_mean`,
  `taa_adaptive_a_partial_disocclusion_scales_the_history_kept_once`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`); and as T-17.
- **Status.** Rule.

#### T-35 Coherent shading-change rejection

- **Rule.** On pixels whose current `3×3` normalized depth neighbourhood lies on a
  continuous surface (`depth_max > 0` and `depth_min ≥ 0.75 × depth_max` in
  `AdaptiveDepth`, skipping sky pixels and silhouettes across depth discontinuities),
  each diameter's opposite depth samples must also average to the centre
  within eight binary32 roundoff units, since raster depth varies linearly
  across a planar surface. The adaptive resolve compares the SDR RGB envelope (5-tap `+` cross with
  second-derivative-gated linear-ramp jitter compensation, bounded outward by the full
  `3×3` `RGBMax` for darkening's upper bound and `RGBMin` for brightening's lower bound so
  tilted sub-pixel strips present in the `3×3` corners are not mistaken for a drop or rise)
  against the previous frame's 5-tap `+` cross SDR RGB min/max envelope around the
  reprojected history pixel. When both `min` and `max` shift in the same direction by more
  than `0.004` SDR and `10%..40%` relative to `max(prev, curr, 0.02)` (separately for
  darkening and brightening), the resolve sets `shading_down` / `shading_up` in `[0, 1]`.
  At rest (`hold == 0` and unmarked), confirmation requires two consecutive frames of
  the same sign (encoded in `ClosestMotion.z` as `[-2, -1)` for darkening and `[-3, -2)`
  for brightening). The resolve blends that confirmation toward the current
  evidence in proportion to adaptive strength. Marked pixels respond immediately.
  Colour excursions outside the neighbourhood have separate evidence (T-13).
  Where local texture contrast suppressed `hull_outlier` (`residual = max(confirmed_shading
  − confirmed_outlier, 0)`), history is pulled toward the reconstructed current pixel by
  `0.55 × residual` and temporal weight `Alpha` is scaled by `1 − 0.50 × residual`. Scope:
  per pixel; does not arm the 12-frame hold.
- **Raised by.** Sudden local illumination changes (flickering lights, moving shadows)
  across textured or high-contrast surfaces (e.g. bright tiles with dark mortar grout).
- **Stays triggered while.** Both min and max of a continuous surface pixel's envelope keep
  shifting in the same direction by more than 10% relative; stationary silhouettes, tilted
  sub-pixel strips/wires, grout lines under steady light, and linear ramps have `0` shift.
- **Source.** SGL's own, complementing D-151's contrast-gated outer-hull clamp (#1065, #1066).
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputePixelStatisticYCoCgSDR`,
  `ComputeTemporalAccumulationPS`).
- **Guard.** `taa_adaptive_textured_tile_and_dark_grout_dim_and_flicker_without_contrast_inversion`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`);
  `a_flickering_light_over_a_high_contrast_floor_at_rest_never_inverts_grout_and_keeps_unlit_edges_still`,
  `at_rest_taa_holds_silhouettes_against_the_sky_still`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `a_changed_instance_keeps_the_rest_of_the_views_history`
  (`tests/sgl-3d/tests/scenario_history_masks.rs`);
  `removing_a_masked_batch_keeps_the_rest_of_the_views_history`
  (`tests/sgl-3d/tests/scenario_sprites.rs`).
- **Status.** Rule.

#### T-36 Constant HDR channels

- **Rule.** When the current 3×3 RGB range collapses to the bounded
  history value in one channel, preserve that channel from the current
  HDR input. Other channels, confidence, holds and masks are unchanged.
- **Raised by.** A bright component shared by contrasting surfaces.
  Near one, inverting a rounded bounded colour magnifies the error.
- **Stays triggered while.** That channel agrees across history and
  the whole neighbourhood. With distinct HDR values that round to
  the same bounded f32, the current sample wins.
- **Source.** D-219, preservation of a constant by a normalized filter.
- **Guard.** `taa_constant_hdr_channel_at_depth_edges` in
  `scenario_temporal_accuracy`.
- **Status.** Rule.

### Recovery hold

#### T-19 Carrying the hold

- **Rule.** Every adaptive frame, a pixel's motion hold is the larger of the hold read at
  its reprojected position less one (at least 0) and `disocclusion × 12`, then 12 where
  T-20 to T-23 arm it; strength is at least the hold over 12. It is stored per pixel in
  the closest-motion history's B channel and travels with the reprojection. Recovery is
  12 frames after the last arming, plus T-26's lag.
- **Raised by.** T-18, T-20 to T-23, and every reset path (T-1, T-3, T-7, T-8).
- **Stays triggered while.** Any arming rule fires.
- **Source.** Filament `PostProcessManager.cpp` (`motionHoldRemaining`), modified: Filament
  holds one value per frame; SGL3D stores and transports it per pixel.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** `the_hold_lasts_its_frames_after_a_camera_step`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `taa_adaptive_camera_stop_holds_recovery_then_stabilizes`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`).
- **Status.** Rule.

#### T-20 Camera moved

- **Rule.** Each frame `PostFx::begin` decides on the CPU whether the camera moved
  (`TemporalAntiAliasing::camera_moved`) from the cameras it gives the effects, this
  frame's and the last finished frame's: each projection with its jitter removed
  (`(f2Jitter, 0, 0) × column.w` subtracted from every column), then the views and the
  unjittered projections compared element by element in f32, never their products.
  Elements `a` and `b` agree when `|a − b| ≤ 8 × f32::EPSILON × max(1, m)`: eight
  rounding steps of the magnitude `m` the element's rounding scales with. For rotation
  and projection elements `m` is `max(|a|, |b|)`. For the view's translation elements it
  is also the eye's distance from the render origin (the largest absolute component of
  either camera's eye, derived from its view): a translation element is
  `−dot(axis, eye)`, a sum of terms of the eye's magnitude that may cancel to near zero,
  so its noise is steps of the eye's magnitude however small it is (Hyperdrive's chase
  camera at rest 100 m from the origin: an element of 0.024 changing by 7.6e-6 to
  1.5e-5 between frames). When any element of
  either matrix disagrees, `camera_motion` is set and the resolve arms the hold at every
  pixel. A reset frame compares a camera with itself and reports no motion. Recovery is
  12 frames after the last frame the camera moved.
- **Raised by.** Any change of view or projection beyond that rounding: translation,
  rotation, field of view (a speed or boost FOV), aspect, near plane. Not by a camera at
  rest whose matrices are recomputed each frame from float state, anywhere from the
  render origin (a composed view accumulates a few half-steps per term), nor by the
  frame after a render-origin move, whose previous view is re-expressed in double
  precision and rounded once (F-11).
- **Stays triggered while.** The camera genuinely moves: the whole view, a followed craft
  still on screen included, stays at full strength. A camera that drifts by more than
  rounding every frame (smoothing that never converges, interpolation between physics
  ticks that leaves a residue) moves.
- **Known limits.** The tolerance scales with the distance from the origin, so far from
  it it admits a small real translation: up to eight steps of the eye's magnitude, about
  0.1 mm at 100 m (73 µm with the eye's largest component 76.5 m) and 4 to 5 mm at
  5 km. That is safe for the view-wide signal because a camera change that moves a pixel
  by 0.01 px or more arms that pixel through its own motion (T-22): at 1080 rows and a
  one-radian field 73 µm moves only surfaces within about 7 m by 0.01 px or more, and
  4.8 mm only those within about 475 m, and those pixels arm themselves. Rotation
  elements are below 1 in magnitude, so a turn of a hundredth of a pixel's angle at that
  view (1e-5 rad) moves the camera anywhere.
- **Source.** Filament `PostProcessManager.cpp` (`kCameraStaticThreshold` 1e-6 on the
  unjittered `projection * view`), modified: Filament compares double-precision matrices
  on the CPU with an absolute threshold; SGL3D compares f32 views and projections on the
  CPU with a tolerance relative to the magnitude each element's rounding scales with,
  since an absolute 1e-6 on f32 is a single rounding step at 16 (2026-11-18 history
  audit, B-2).
  Code: `crates/sgl-post-fx/src/temporal_anti_aliasing.rs`
  (`TemporalAntiAliasing::camera_moved`, `CAMERA_REST_STEPS`);
  `crates/sgl-3d/src/view/post_fx.rs` (`PostFx::begin`, `camera_attribs`);
  `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** `a_camera_at_rest_with_rounding_noise_has_not_moved`,
  `the_smallest_real_camera_changes_move_it`,
  `far_from_the_origin_a_translation_within_the_rounding_bound_is_left_to_the_pixels`,
  `a_view_rebuilt_from_a_rounded_eye_has_not_moved`,
  `at_100_m_a_translation_beyond_the_eyes_rounding_moves_the_camera`
  (`crates/sgl-post-fx/src/temporal_anti_aliasing.rs`);
  `a_camera_step_rearms_the_whole_view`,
  `the_hold_lasts_its_frames_after_a_camera_step`,
  `at_rest_taa_holds_silhouettes_still_far_from_the_origin`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `taa_adaptive_translated_camera_does_not_mistake_jitter_for_motion`,
  `taa_adaptive_camera_stop_holds_recovery_then_stabilizes`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`).
- **Status.** Rule.

#### T-21 Rigid-object and visibility signal

- **Rule.** When `TemporalAntiAliasingAttribs::rigid_object_motion` is non-zero, the
  resolve arms the hold at every pixel. SGL3D sets it to the scene's rigid-change signal
  (M-9) or a changed visibility mask (F-10), held until the frame is finished: changes
  no motion vector describes that no footprint marks. Recovery is 12 frames after the
  last frame that raised it. A change an instance's footprints mark (M-23) does not
  raise it: the pixels where the changed live instance stands arm their mask holds (T-25,
  T-28). Nor does a moving instance moved from its submitted pose: the pixels it covers
  and leaves arm their own holds (T-22, T-9, T-23).
- **Raised by.** See M-9 and F-10: more live additions, showings, model swaps,
  static moves, geometry replacements, material overrides or drawing-changing
  material edits before a frame than the footprints' cap allows; any of them on
  a live instance drawn with a displacing shader that reads no time; and a
  changed `FrameInput::visibility_mask`.
- **Stays triggered while.** The game keeps making such changes: toggling visibility
  groups, streaming more than the cap allows every few frames, changing instances drawn
  with a displacing shader. Spawning, despawning and swapping within the cap, and moving
  instances posed every frame, traffic and other craft included, do not keep it raised.
- **Known limits.** What a moving instance leaves faster than the motion reach covers
  (more than about a 32-pixel tile a frame) has only the depth test and the categorical
  sky (T-17, T-16), as for deformation (T-23).
- **Source.** Filament `PostProcessManager.cpp` (`taa`, re-arm when `objectMotionVectors`
  exists) with `View.cpp`, modified: Filament re-arms for renderables in its culled
  visible set whose transform changed, because its hold is one value a frame; SGL3D's
  hold is per pixel and armed by motion, its reach and the masks, so it re-arms the
  view only for changes without a motion vector that its footprints do not mark (#892),
  and for mask changes.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`);
  `crates/sgl-3d/src/stages/antialiasing/mod.rs` (`Antialiasing::encode`).
- **Guard.** `taa_adaptive_resting_thin_occluder_departure_does_not_leave_a_ghost`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`), the resolve's response to the flag;
  `past_the_cap_or_under_a_displacing_shader_a_change_rearms_the_view`
  (`crates/sgl-3d/src/scene/footprints_tests.rs`), what raises it;
  `appearance_and_departure_at_rest_resolve_within_the_hold` (its masking events)
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-22 Pixel not still

- **Rule.** When a pixel's closest motion is 0.01 pixels or more on either axis, the
  resolve arms its hold and reprojects its history reads by that motion; under it, the
  pixel is still, reads its own history (T-11) and arms nothing. Recovery is 12 frames
  after it last moved.
- **Raised by.** Any motion of 0.01 pixels a frame or more: moving objects and
  deformation, the sky under camera rotation, and motion-vector residue above that size.
- **Stays triggered while.** A surface keeps any visible or invisible motion (idle bob,
  vertex-function sway, a followed craft with small noise in its pose relative to the
  camera): those pixels never relax.
- **Source.** SGL3D's own: DFX-19's threshold applied to Filament's hold.
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`ComputeTemporalAccumulationPS`).
- **Guard.** `taa_adaptive_static_projection_residue_is_not_surface_motion`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`);
  `at_rest_taa_holds_silhouettes_still_far_from_the_origin`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-23 Motion reach (removed, #1023, D-151)

- **Status.** Removed. With jitter-aware Blackman-Harris reconstruction, YCoCg variance
  clipping and T-13's contrast-gated outer-hull clamp, vacated pixels behind fast-moving
  surfaces converge to the binary16 floor within the hold without a 32-pixel tile blast
  pass; `stages/antialiasing/reach.rs` and `sgl-post-fx`'s `NeighborhoodMotion` are deleted.

### Responsive masks

#### T-25 Mask strength and mask hold

- **Rule.** A pixel's mask value `m` is the largest value of the two temporal masks over
  its 3x3 neighbourhood, clamped to the screen (R8, so anything under 1/510 reads 0).
  While `m > 0`, strength is at least `m` and the mask hold is set to 12; once
  unmarked, the hold read at its reprojected position counts down by one per frame and
  strength is full while it is above 0. A pixel at the jittered edge of still marked
  content is marked through the neighbour the content covers on every phase, so it
  stays at strength `m`, and the hold begins once the content has left its
  neighbourhood. Scope: the pixel and its 3x3 neighbourhood. Recovery: 12 frames after
  the content last lay in the neighbourhood.
- **Raised by.** The mask writers (T-28).
- **Stays triggered while.** Marked content stays in the neighbourhood: those pixels
  hold strength `m`. Content narrower than a pixel that no sample of the neighbourhood
  hits on some jitter phases (the end of a sub-pixel glow line) leaves those phases
  unmarked, at full strength with a box that holds none of it, so they clip it away as
  T-13 does any sub-pixel feature at full strength: at the end of a half-pixel glow
  line of 0.05 over 0.1, a step of 0.0128 in v / (1 + v) against 0.0074 at the mask's
  strength. Mist whose drifting noise drives alpha to 0 in moving cells is content
  changing, and holds as it leaves.
- **Source.** SGL3D's own, with AMD FSR's reactive and transparency-and-composition masks
  as inputs and FSR's 3x3 dilation of them (FidelityFX SDK 1.1.4,
  `ffx_fsr3upscaler_prepare_reactivity.h` `DilateReactiveMasks`; 2026-11-18 history
  audit, B-15: read per pixel, the edge of still marked content alternated between `m`
  and full, at 2.7 times the temporal deviation of the mask's strength for a glow of
  0.05).
  Code: `TAA_ComputeTemporalAccumulation.wgsl` (`SampleResponsiveMask`,
  `ComputeTemporalAccumulationPS`).
- **Guard.** `taa_adaptive_a_marked_pixel_follows_a_step_at_full_feedback`,
  `taa_adaptive_a_pixel_marked_content_left_holds_at_full_strength`,
  `taa_adaptive_a_pixel_at_the_jittered_edge_of_still_marked_content_keeps_its_strength`
  (`tests/sgl-post-fx/tests/support/adaptive_taa.rs`);
  `marked_content_at_rest_responds_and_leaves_no_trail`,
  `at_rest_taa_holds_silhouettes_beside_marked_content_still`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### T-28 How TAA uses each mask writer

- **Rule.** TAA does not distinguish the reactive mask from the transparency and
  composition mask: it takes the larger over the pixel's 3x3 neighbourhood as `m`
  (T-25), so each writer's mark reaches a pixel beyond what it covers. The writers (M-11, M-16, M-17a to M-17c, M-21, M-22, M-23) give:
  - Blended and transmissive surfaces (M-11): reactive up to 0.9 (also where they
    overlap), composition up to their coverage (1 for a transmissive non-blended one),
    so a near-opaque blended surface holds full or near-full strength on and through it
    every frame.
  - Opaque or masked materials whose shading changes (M-16): composition 1, so those
    pixels are at full strength in every frame their shading changes (see T-29).
  - Glow (M-17b): reactive up to 0.9 by `max(r, g, b) × alpha` of its light at the
    frame's exposure, so a glow's strength is its displayed brightness and its faint
    tails arm the mask hold.
  - Mist (M-17c): composition equal to its alpha, which drifts with time, so pixels
    whose neighbourhood the drifting noise leaves unmarked are held.
  - Heat distortion (M-17): composition equal to its weight where it lies in front of
    the opaque depth, including where its displacement is zero.
  - Masked sprites (M-21): composition 1 over a changed batch's sprites and, where its
    sprites changed, over where they stood in the last submitted frame, and for one frame
    over what a removed or restyled batch drew; nothing over an unchanged batch, whose
    depth and motion are then an opaque surface's.
  - Blended sprites (M-22): as blended surfaces, reactive and composition their alpha.
  - Changed live instances (M-23): composition 1, for the frame after the change, where a
    changed live instance stands, so those pixels and their neighbourhood are at full strength
    that frame and the 12 of the mask hold after it, and nothing else in the view is.

  The masks are bound only in frames a writer marks them in the view (F-15); without
  them `m` is 0 and the mask hold decays.
- **Raised by.** Blended or transmissive materials, materials whose shading changes, glow,
  mist, heat and sprites in view; instances changed without a motion vector.
- **Stays triggered while.** Any of them is in view, moving or not.
- **Source.** AMD FidelityFX SDK 1.1.4 (FSR's reactive and composition masks) for the
  values; their use as TAA strength is SGL3D's own.
  Code: `crates/sgl-3d/src/view/post_fx.rs` (`PostFx::temporal_anti_aliasing`);
  `crates/sgl-3d/src/renderer/effective.rs` (`temporal_masks`).
- **Guard.** `marked_content_at_rest_responds_and_leaves_no_trail`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `a_game_shader_binds_the_masks_only_in_frames_its_shading_changes`
  (`crates/sgl-3d/src/stages/transparent/writers_tests.rs`);
  `a_changed_instance_keeps_the_rest_of_the_views_history`
  (`tests/sgl-3d/tests/scenario_history_masks.rs`).
- **Status.** Rule.

#### T-29 Shader materials held at full strength while their shading changes

- **Rule.** See M-16. An opaque or masked material with a game shader is marked
  composition 1 in the frames its shading changes: every frame while its module reads
  the time, else the frame after an edit of its parameters or of an instance's shader
  data. TAA then holds its pixels at full strength for those frames and the hold after
  them (T-25), and a shader that reads no time and whose inputs stay the same reaches
  resting stability. A material that names a render texture is marked the same way in
  the frames its picture may have changed (M-16), and rests while its producer does
  not render. A material that names a planar reflector is marked in every frame
  of a view that shows its picture (M-16), so its surface does not reach resting
  stability there: its reflection is as responsive as water's.
- **Raised by.** Time-reading shaders; edits of shader parameters or instance data; an
  in-world screen whose producer view renders; a mirror or water plane that names a
  planar reflector.
- **Stays triggered while.** The shader reads the time, or the game edits its inputs every frame.
- **Source.** See M-16.
- **Guard.** `a_still_shader_surface_holds_taas_resting_bound`
  (`tests/sgl-3d/tests/scenario_history_masks.rs`); the dissolve cases of
  `scenario_temporal_antialiasing.rs`.
- **Status.** Rule.

### How the rules combine

- T-20 and T-21 both arm the hold at every pixel; either alone keeps the whole view at
  full strength. Neither is raised by a camera at rest within f32 rounding, by moving
  instances posed from their submitted pose, or by instance changes within the
  footprints' cap (M-23), which arm only their own pixels through T-25.
- T-22 makes T-24's gradual sub-pixel response moot; T-22, T-9 and T-23 together cover
  what anything with a motion vector leaves, up to about 32 pixels a frame.
- T-17 cannot see disocclusions among distant scenery, while identical-depth edits and live
  arrivals mark where the instance stands (M-23, D-157) and departures also mark
  the vacated bounds (M-23, D-217); T-21 stays view-wide for live changes
  footprints cannot mark; what moves faster than T-23's reach shares that limit.
- T-25's dilation keeps the jittered edges of still marked content at `m`; only content
  narrower than a pixel that a whole neighbourhood misses on some phases still meets
  T-25's plateau at full strength, and T-13 clips it then.
- T-26's ramp lengthens every hold's recovery by a few frames.
- T-4 with T-1 makes an abandoned or re-rendered frame a full reset for TAA.
