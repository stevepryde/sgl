# SGL3D temporal history: reflections

Part of the [SGL3D temporal history register](../sgl3d-history.md).

## Reflections

Three reflection paths keep temporal history: Crystal (DiligentFX screen-space reflections in
`sgl-post-fx`, driven through the post-effect context), Velvet (Godot's screen-space
reflections with Wicked Engine's temporal pass) and world-space rays (Wicked's RT reflection
denoiser). Velvet and world rays accumulate through one shared temporal reprojection. No
reflection path reads a frame-wide or scene-wide motion signal: whole-view restarts come only
from the view's reset, a frame the stage did not run in, a resize or a settings change. A continuously
running game trips the per-pixel rules: Crystal's reduced history weight where the receiver or the reflected source moves
(R-9), roughness-cutoff re-entry under jitter (R-6, R-25), world rays filling in where the
screen-space method lets go (R-30), and the variance resets that keep a blur on wherever a
rejection repeats (R-16, R-29).

### Crystal screen-space reflections

#### R-1 Crystal restarts on the view's reset

- **Rule.** When `HistoryFrame::valid` is false (a camera cut, a `View::resize` that
  changed the targets, FSR starting or stopping, or a different `Scene`), `PostFx::prepare`
  raises `reset_accumulation`; `ScreenSpaceReflection::reset_history` clears the radiance
  histories to 0 and the variance ones to 1 and the temporal pass (`g_HistoryReset` = 1) outputs this frame's
  resolved radiance and variance 1 at every pixel. `PostFx::begin` clears the previous depth to
  the far plane and uses this frame's camera as the previous one; with TAA the frame is
  unjittered. Over the whole view. Accumulation resumes the next frame at weight 0.95.
- **Raised by.** `FrameInput::camera_cut`, resizes that change the targets, FSR start/stop,
  switching scene.
- **Stays triggered while.** Nothing: it lasts one frame (the blur it starts lasts longer, R-16).
- **Source.** SGL3D's own: DiligentFX SSR has no reset; the rule is DiligentFX TAA's
  `AccumulationBufferInfo::UpdateConstantBuffer` (DFX-12, DFX-49). Code:
  `sgl-3d/src/view/post_fx.rs` (`PostFx::prepare`, `PostFx::begin`),
  `sgl-post-fx/src/screen_space_reflection.rs` (`reset_history`).
- **Guard.** `camera_cut_restarts_history` (`tests/sgl-3d/tests/screen_space_reflections.rs`);
  `a_reset_frame_takes_the_current_radiance` (`sgl-post-fx/src/ssr_temporal_neighborhood_tests.rs`).
- **Status.** Rule.

#### R-2 Crystal restarts after a frame it did not run in

- **Rule.** When the stage did not run in the view's last finished frame (`PostFx::prepare`
  against its kept frame index), Crystal resets exactly as R-1. In `sgl-post-fx`,
  `ScreenSpaceReflection::reset_history` resets when the frame index is not the last one plus
  one (`last_frame_idx`, `None` before the first execution), except that a repeated index
  repeats that frame, its reset included. A frame rendered again reads and writes the same
  halves: its index is the first rendering's.
- **Raised by.** A frame without Crystal (including direct hardware reflections, D-213, F-4, F-6),
  a render that rebuilt the post-effect context because its TAA flag changed (F-5),
  the view's reset (F-1).
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own (DFX-12, DFX-49). Code: `sgl-3d/src/view/post_fx.rs`
  (`PostFx::prepare`, `PostFx::settle`), `sgl-post-fx/src/screen_space_reflection.rs` (`reset_history`).
- **Guard.** `a_reset_frame_takes_the_current_radiance` (frames 0, 1, 3);
  `a_repeated_frame_index_keeps_history` (`sgl-post-fx`, `ssr_temporal_neighborhood_tests.rs`);
  `crystal_keeps_its_history_across_an_unfinished_frame`
  (`tests/sgl-3d/tests/screen_space_reflections.rs`).
- **Status.** Rule.

#### R-3 Crystal recreates its histories on a size, half-resolution or depth-convention change

- **Rule.** When the render size changes, `FeatureFlags::HALF_RESOLUTION` toggles or reversed
  depth toggles, `ScreenSpaceReflection::prepare_resources` recreates every history and
  sets `last_frame_idx` to `None`, so the next execution resets as R-1; SGL3D's view
  recreates its depths, the frame's and the previous one, on a size change (M-18). Whole stage; one frame.
- **Raised by.** Resizes; `Settings::screen_space_reflections` Half <-> Full.
- **Stays triggered while.** Nothing: it needs a setting change or resize.
- **Source.** DiligentFX recreates on size; the reset on recreation is SGL3D's (DFX-49, DFX-59).
  Code: `sgl-post-fx/src/screen_space_reflection.rs` (`prepare_resources`),
  `sgl-post-fx/src/post_fx_context.rs` (`prepare_resources`).
- **Guard.** `resize_restarts_at_the_new_size` (`tests/sgl-3d/tests/screen_space_reflections.rs`);
  `a_reset_frame_takes_the_current_radiance` (half-resolution frame).
- **Status.** Rule.

#### R-4 Crystal is dropped with its context

- **Rule.** When the effective method is not Crystal or screen-space reflections are off, the
  view drops Crystal (`PostFx::release_screen_space_reflections`); when `effective.post_fx`
  (TAA or Crystal) turns off or `effective.taa` differs from the living context's, the view
  recreates the whole `PostFx`. Either way Crystal's next frame has no history (R-2). Whole
  stage; one frame.
- **Raised by.** Changing the reflection method, turning SSR off, switching antialiasing between
  TAA and SMAA, Off or FSR (including the effective fallback to TAA when FSR does not run).
- **Stays triggered while.** Nothing: it needs a setting change. A game sees reflections restart
  when the player changes antialiasing, although Crystal's history does not depend on TAA.
- **Source.** SGL3D's own. Code: `sgl-3d/src/renderer/prepare_view.rs` (`begin_view`),
  `sgl-3d/src/view/post_fx.rs` (`PostFx::new`, `release_screen_space_reflections`).
- **Guard.** `switching_off_discards_history` (`tests/sgl-3d/tests/screen_space_reflections.rs`).
  The TAA toggle: None.
- **Status.** Rule.

#### R-5 Crystal has no transition fade

- **Rule.** The post-effect context is created with `transition_duration` 0, so
  `get_transition_alpha` returns 1 and `AlphaInterpolation` never fades Crystal's output in
  after creation or a reset, where DiligentFX fades it over 1 s.
- **Raised by.** Nothing: always in effect.
- **Stays triggered while.** Nothing: it withholds no history.
- **Source.** Modified from DiligentFX (DFX-2, DFX-24). Code: `sgl-3d/src/view/post_fx.rs`
  (`PostFx::new`), `sgl-post-fx/src/post_fx_context.rs` (`get_transition_alpha`).
- **Guard.** None.
- **Status.** Rule.

#### R-6 Pixels leaving and re-entering the reflection mask

- **Rule.** A pixel is in the mask when its traced lobe's perceptual roughness is at most
  `RoughnessThreshold` (0.2) and its depth is not background (`IsReflectionSample`). The
  temporal pass stores radiance 0 and variance 1 at a pixel outside the mask in the tiles it
  works on, and every other tile holds them already (R-7), so such a pixel holds no history. A pixel that re-enters reprojects bilinearly into those
  zero texels; if its depth test passes, the zero history is accepted, clamped up to
  mean − 2σ (R-15), and variance 1 starts the cleanup blur (R-16). Per pixel (2×2 footprint).
  Radiance recovers with time constant 20 frames, variance in about 65. An opaque planar pixel or
  fully covered transmitting planar pixel is outside the mask whatever its roughness: SGL3D's
  inputs give it a negative roughness (the planar coverage mask, D-128), its reflection being
  the reflector's picture, which keeps no history (F-17). Incomplete transmitting
  coverage leaves the pixel eligible for Crystal. The roughness fade and
  filtered picture affect only its resolved output, never its history.
- **Raised by.** Roughness textures or animation near 0.2, receivers appearing or leaving,
  sky silhouettes of moving objects; a planar reflector's surface under the threshold in the
  frame its view stops showing the picture (the eye crosses its plane, the level turns `Off`,
  the reflector is removed), which re-enters, and in the frame it shows it
  again, which leaves.
- **Stays triggered while.** Textured roughness straddling 0.2 under TAA or FSR jitter puts
  pixels in and out of the mask from frame to frame, each exit zeroing their history: in a
  jittered still view of a mirror floor whose roughness alternates 0.1 and 0.3 or varies
  0.1–0.3, 4–20 % of its pixels re-entered every frame. Composition fades the method out over
  the last 0.05 below the cutoff (R-25's `specular_trace_fade`, Bevy's), so a pixel near the
  cutoff shows little of it; measured through SGL3D's composite under TAA, keeping a pixel's
  history across its exit instead flickered as much or more (mean second difference 0.024 and
  0.028, 0.023 and 0.028, 0.051 and 0.104 on three roughness textures, zeroed and kept): the
  flicker that remains is the jittered roughness crossing the fade, which TAA resolves.
  A reflector's surface re-enters once, when its picture stops showing, not from frame to
  frame: the mask is drawn from the frame's own geometry at the surface depth, so jitter moves
  its edge with the surface's own.
- **Source.** Threshold faithful to DiligentFX and AMD SSSR; the per-frame clear is SGL3D's
  (DFX-51) in place of upstream's stale history, equivalent to AMD's environment history for
  pixels without a ray (premultiplied radiance 0 is the environment in composition); eligibility
  decided once (DFX-62). Wicked passes untraced pixels through as zero with no fade; Bevy and
  Godot, which keep no reflection history, fade at the cutoff as SGL3D does. Code:
  `sgl-post-fx/shaders/wgsl/PostProcess/ScreenSpaceReflection/private/SSR_ComputeStencilMaskAndExtractRoughness.wgsl`,
  `sgl-post-fx/src/screen_space_reflection.rs` (`compute_temporal_accumulation`),
  `sgl-3d/src/shading/specular_lobes.wgsl` (`specular_trace_fade`),
  `sgl-3d/src/view/post_fx/traced_inputs.wgsl` and `sgl-3d/src/shading/planar_coverage.wgsl` (a reflector's surface).
- **Guard.** `pixels_returning_to_the_mask_keep_no_old_radiance`
  (`sgl-post-fx/src/ssr_temporal_neighborhood_tests.rs`); `texels_outside_the_mask_do_not_change_their_neighbours`;
  `reflections_are_continuous_across_the_roughness_cutoff` (`tests/sgl-3d/tests/screen_space_reflections.rs`, the fade);
  `a_screen_space_method_leaves_a_reflectors_surface_untraced` (`sgl-3d/src/renderer/planar_reflection_tests.rs`).
- **Status.** Rule.

#### R-7 Denoiser tiles without a confident hit

- **Rule.** When no ray with confidence above 0 lies within `DenoiserReach` of an 8×8 tile
  (clamp(ceil(`SpatialReconstructionRadius`), 0, 8) plus 1 pixel at full resolution or 2 at
  half, plus 1 for the temporal neighbourhood, plus clamp(i32(2 × `BilateralCleanupSpatialSigmaFactor`), 0, 2);
  with SGL3D's attributes one tile of dilation), the tile holds radiance history 0 and
  variance history 1: in the first frame it stops being active, and in the next for the other
  half of the histories, the passes write them there once, and then no pass visits it (DFX-73). The radiance equals what the box clamp gives; the variance starts
  the cleanup blur (R-16) when hits return, about 65 frames.
- **Raised by.** Reflections leaving the screen, the edge vignette, thin reflected objects whose
  hits come and go.
- **Stays triggered while.** Sparse hits that flicker in and out of a tile under jitter (thin
  distant emitters) reset its variance each time, keeping the blur on there.
- **Source.** SGL3D's own module after AMD SSSR `ClassifyTiles` (DFX-29); unlike AMD, skipped
  tiles' histories are written. Code: `SSR_ComputeDenoiserTiles.wgsl`
  (`ClassifyDenoiserTilesCS`, `DilateDenoiserTilesCS`), `SSR_ComputeTemporalAccumulation.wgsl`.
- **Guard.** `skipping_tiles_without_hits_changes_no_radiance`, `tiles_that_stop_hitting_keep_no_history`
  (`sgl-post-fx/src/ssr_temporal_neighborhood_tests.rs`).
- **Status.** Rule.

#### R-8 Choice between the surface and the reflection-hit history

- **Rule.** The temporal pass reads history either at the incident point (this pixel moved by
  its motion vector) or at the reflection's virtual point (the hit distance beyond the surface
  along the view ray, projected through the previous camera alone; a point on or behind the
  previous camera's plane goes a viewport off screen). An off-screen candidate loses; otherwise
  the candidate whose confidence-premultiplied luminance is nearer the current pixel wins,
  with ties going to the hit. The history lookups use stable pixel coordinates. Motion
  validation compares camera and surface positions on the previous raster grid, including
  the change of jitter.
  Per pixel, every frame.
- **Raised by.** Any motion or jitter.
- **Stays triggered while.** Nothing by itself: it selects, it does not reject (R-9 and R-10 do).
- **Source.** Wicked Engine `ssr_temporalCS` and SEED DD18 through DiligentFX, faithful;
  modified by DFX-57 (in-bounds first), DFX-25 (AMD virtual point) and DFX-31 (behind-camera).
  Code: `SSR_Reprojection.wgsl` and `SSR_ComputeTemporalAccumulation.wgsl`.
- **Guard.** `offscreen_candidates_cannot_discard_valid_reflection_history`,
  `reflection_hits_behind_the_previous_camera_take_no_history`,
  `resolved_depth_is_the_virtual_point_along_the_view_ray`
  (`sgl-post-fx/src/ssr_temporal_neighborhood_tests.rs`).
- **Status.** Rule.

#### R-9 Reflection history follows the moving receiver and reflected source

- **Rule.** Judge how much of a previous pixel can represent this reflection using the overlap
  of two unit pixel footprints. Coincident centres have full overlap. A one-pixel separation
  along either axis leaves none. At the receiver, compare the observed surface motion with
  camera-only motion and with the virtual-point reprojection. Their greater overlap gives the
  support available from either explanation. If the virtual point supplied the history,
  the previous geometry depth at the accepted raster address, including the fallback
  search offset, gives another estimate of the reflecting plane.
  Translating a plane along its normal moves a stationary object's mirror image by twice
  that distance. A tangential translation leaves it in place.
  At each confirmed source hit, motion XY and valid depth motion reconstruct the source's
  previous position. Without depth motion its previous camera-space depth comes from the
  camera. Previous depth agreement is tested across the previous jittered depth buffer's 2×2
  bilinear footprint (plus plane-exact bilinear device depth on continuous non-background
  surfaces, DFX-68 / D-154) so sub-pixel jitter across a stationary silhouette does not
  falsely zero source support; background or a depth mismatch across that footprint removes
  that ray's history support.
  Otherwise Crystal reflects the source displacement across the receiver's tangent plane
  and measures overlap in the previous camera's image. Reconstruction averages this evidence
  over the contributing measured rays with the same BRDF, tone-map and confidence weights.
  Receiver and source support scale the radiance weight. R-10 still tests the receiver depth.
- **Raised by.** A reflector moving independently of the camera where the reflection has its
  own parallax, or a reflected object moving independently at the hit. A change in incident
  light on a stationary surface can retain history even when the local spatial variance is zero.
- **Stays triggered while.** The motion leaves the two footprints disjoint. The next frame
  measures its own overlap.
- **Source.** Crystal's temporal pass and hit validation. The distinction between motion of
  the reflector and motion of the reflected object also underlies Microsoft's animated planar
  reflection example.
  [DirectX ray-tracing sample](https://github.com/microsoft/DirectX-Graphics-Samples/tree/master/Samples/Desktop/D3D12Raytracing/src/D3D12RaytracingRealTimeDenoisedAmbientOcclusion)
  .
- **Guard.** `a_reflected_highlight_moves_by_its_own_parallax`,
  `a_slowly_moving_mirror_keeps_history_as_the_light_changes`,
  `a_mirror_sliding_in_its_plane_keeps_the_stationary_lights_history`,
  `a_moving_panel_reveals_the_reflected_background`,
  `a_wall_appearing_over_infinite_sky_lights_its_reflection` and
  `a_sign_moving_along_the_sightline_moves_in_the_floor_mirror` in `sgl-post-fx`, plus
  `crystal_stationary_floor_stability_and_departure_under_taa_jitter` in
  `tests/sgl-3d/tests/screen_space_reflections.rs`.
- **Status.** Rule. The rejected surface-history workaround and the comparison with AMD’s
  denoiser are recorded in the [port notes](../../crates/sgl-post-fx/PROVENANCE.md#crystal-reflection-history-819).

#### R-10 Disocclusion by the surface's own previous depth

- **Rule.** The temporal pass keeps history only when
  exp(−|Ze − Zp| / max(Ze, Zp)) > `SSR_DISOCCLUSION_THRESHOLD` (0.9), a relative depth
  difference under 10.54 %, where Zp is evaluated in the previous frame's jittered depth
  buffer at `PrevPos + (Prev.f2Jitter - Curr.f2Jitter) * NdcToPixels` (`PreviousDepthDisocclusion`,
  DFX-68 / D-154: taking the higher agreement of the nearest non-background tap and, where all
  four bilinear taps are continuous within 2× depth, the plane-exact bilinear device depth),
  while radiance history stays on the unjittered `PrevPos` grid; and
  Ze is the surface's expected depth in the previous camera (`LoadExpectedPrevDepth`). Where the
  motion input's W is above 0, Ze is the surface's camera Z now plus the depth motion in Z
  (previous minus current camera Z, NRD's viewZprev = viewZ + motion.z), which holds the
  surface's own motion and the camera's; a surface that was on or behind the previous camera's
  plane takes that camera's near-plane depth (R-13). Where W is non-positive (`≤ 0`, D-247), Ze is this frame's point
  projected through the previous camera alone (`ReprojectDepth`, DFX-70: the surface the
  depth texel holds, with no jitter shift, DFX-64). Both are linearised
  with the previous projection (R-14). On failure R-11's search runs; if that fails, all history
  is discarded (radiance current, variance 1). Per pixel, one frame.
- **Raised by.** Real disocclusion and silhouettes. Static surfaces the camera approaches,
  surfaces the camera follows, and sloped receivers under raster jitter all pass. A surface
  without valid depth motion (behind the previous camera, or a depth change beyond 65504 m)
  is judged as static.
- **Stays triggered while.** Nothing in ordinary motion.
- **Source.** DiligentFX (`ScreenSpaceReflection.cpp` binds `GetReprojectedDepth`), modified
  (DFX-63, DFX-68, with DFX-43's projection fix): the surface's own depth, as AMD's reflection denoiser
  and Wicked compare history with this frame's depth, taken from depth motion as TAA's adaptive
  test (T-3, `overlap`) and the shared reprojection (R-21) take it, with
  D-152's jitter-aligned plane-exact previous-depth lookup.
  Code: `SSR_Reprojection.wgsl` (`PreviousDepthDisocclusion`), `SSR_ComputeTemporalAccumulation.wgsl`
  (`LoadExpectedPrevDepth`, `ComputeReprojection`), `sgl-post-fx/shaders/wgsl/Common/public/PostFX_Common.wgsl` (`ReprojectDepth`).
- **Guard.** `a_surface_the_camera_follows_keeps_its_reflection_history` and
  `a_sloped_glossy_receiver_keeps_its_history_under_raster_jitter`
  (`sgl-post-fx/src/ssr_followed_surface_tests.rs`);
  `a_changed_near_plane_keeps_history`, `surfaces_behind_the_previous_camera_take_no_history`
  (`sgl-post-fx/src/ssr_temporal_neighborhood_tests.rs`).
- **Status.** Rule.

#### R-11 Fallback search from the reprojected position outwards

- **Rule.** When R-10's test fails, the pass searches nine positions around the candidate: the
  candidate itself, then its four edge neighbours (up, left, right, down), then its four
  corners, weighting each position's four bilinear taps by `PreviousDepthDisocclusion` at each
  tap's jitter-aligned depth coordinate > 0.45
  (relative difference under 79.9 %). A position replaces the best so far only with a strictly
  greater total weight, so ties keep the nearer position, and the search stops once the best
  exceeds 0.9. It succeeds when the best exceeds 0.1 and reads radiance from that position's
  weighted taps and variance there. On a uniform surface the candidate itself wins. Beyond
  79.9 % at every tap it fails and discards all history.
- **Raised by.** Silhouettes where the point-sampled test misses; depths 10.5–79.9 % from the
  expected depth.
- **Stays triggered while.** A silhouette the motion keeps in place: the history read there moves
  at most a pixel toward the side that matches, bounded by the 2σ clamp.
- **Source.** DiligentFX's weighted taps and thresholds, modified (DFX-63): the order of AMD's
  `FFX_DNSR_Reflections_PickReprojection` and Wicked's `ssr_temporalCS` (kept in R-21), which
  start at the reprojected position and move only to a strictly better weight. Code:
  `SSR_ComputeTemporalAccumulation.wgsl` (`ComputeReprojection`).
- **Guard.** `the_fallback_search_keeps_a_followed_surfaces_history_in_place`
  (`sgl-post-fx/src/ssr_followed_surface_tests.rs`: a uniform plane whose test fails at every
  position reads its own pixel's history).
- **Status.** Rule.

#### R-12 Off-screen history and hits behind the previous camera

- **Rule.** When the chosen previous position lies outside the viewport, or the virtual point
  lies on or behind the previous camera's plane (clip w ≤ 0, placed a viewport off screen), the
  temporal pass discards all history at the pixel. One frame per pixel.
- **Raised by.** Camera motion bringing content in at the screen edges; motion vectors limited
  to two screens for points behind the previous camera.
- **Stays triggered while.** Nothing beyond the edge band a moving camera uncovers.
- **Source.** DiligentFX faithful, plus SGL3D's behind-camera guard (DFX-31). Code:
  `SSR_ComputeTemporalAccumulation.wgsl` (`ComputeReflectionHitPosition`, `ComputeReprojection`).
- **Guard.** `reflection_hits_behind_the_previous_camera_take_no_history`,
  `offscreen_candidates_cannot_discard_valid_reflection_history`.
- **Status.** Rule.

#### R-13 Surfaces at or nearer than the previous near plane

- **Rule.** A surface on or behind the previous camera's plane has the previous camera's
  near-plane depth as its expected depth (R-10): `LoadExpectedPrevDepth` writes it where the
  depth motion puts the surface there, and `ReprojectDepth` where W is non-positive (`≤ 0`, D-247) and the camera
  does. The temporal pass discards all history where the expected depth is at or nearer than
  that plane (`IsAtOrNearerThanNearPlane`). One frame per pixel.
- **Raised by.** A camera that moves and turns so a surface was behind it last frame.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own (DFX-32). Code: `PostFX_Common.wgsl` (`ReprojectDepth`),
  `SSR_ComputeTemporalAccumulation.wgsl` (`ComputeReprojection`).
- **Guard.** `surfaces_behind_the_previous_camera_take_no_history`.
- **Status.** Rule.

#### R-14 Near-plane changes keep history

- **Rule.** The temporal pass linearises both the reprojected and the previous depth with the
  previous camera's projection, so a change of near or far plane between frames rejects nothing.
- **Raised by.** Nothing: it removes a rejection.
- **Stays triggered while.** Nothing.
- **Source.** SGL3D fix of DiligentFX (DFX-43). Code: `SSR_ComputeTemporalAccumulation.wgsl`
  (`ComputeReprojection`).
- **Guard.** `a_changed_near_plane_keeps_history`.
- **Status.** Rule.

#### R-15 Crystal's box clamp and history weights

- **Rule.** Every accepted history is clamped to the 3×3 mean ± 2σ (`SSR_TEMPORAL_VARIANCE_GAMMA`)
  of this frame's resolved radiance, per channel including confidence, then mixed at
  up to `TemporalRadianceStabilityFactor` 0.95, scaled by the receiver and source
  support in R-9. Variance mixes at `TemporalVarianceStabilityFactor` 0.9.
  The first supported history after a reset can already weigh 0.95. Neighbours
  outside the mask or in skipped tiles contribute 0 to the box.
- **Raised by.** Every frame.
- **Stays triggered while.** Reprojection succeeds. At mask edges the zero neighbours
  can admit a darker history into the box.
- **Source.** Wicked `ssr_temporalCS` constants through DiligentFX (DFX-23, DFX-25, DFX-49).
  Code: `SSR_ComputeTemporalAccumulation.wgsl` (`ComputePixelStatistic`).
- **Guard.** `departed_reflections_cannot_support_current_dark_history`.
- **Status.** Rule.

#### R-16 Variance reset holds the cleanup blur on

- **Rule.** Every path that keeps no history writes variance 1. Bilateral cleanup blurs a pixel
  with radius mix(0, 2, saturate(8 × roughness)) while its variance exceeds 0.001
  (`SSS_BILATERAL_VARIANCE_ESTIMATE_THRESHOLD`) and runs at all above 0.00005, truncated to
  i32(min(2σ, radius)), so 3×3 at perceptual roughness 1/16 or more. Variance decays by 0.9 a
  frame: about 65 frames.
- **Raised by.** R-1, R-2, R-6, R-7, R-10/R-11 failures, R-12, R-13.
- **Stays triggered while.** Any of those repeats at a pixel: the blur never turns off there,
  read as softness or shimmer rather than rejection.
- **Source.** DiligentFX faithful (`Output.Variance = 1.0f`). Code:
  `SSR_ComputeTemporalAccumulation.wgsl`, `SSR_ComputeBilateralCleanup.wgsl`
  (`ComputeBilateralCleanupCS`).
- **Guard.** `offscreen_candidates_cannot_discard_valid_reflection_history` (variance shows retained history).
- **Status.** Rule.

#### R-17 Crystal hit confidence

- **Rule.** A ray's confidence is 0 when its hit lies outside the viewport, on the origin texel,
  within 2 pixels of its origin on both axes on a coplanar surface (`dot(HitNormalWS, ReceiverNormalWS) > 0.9`, DFX-69),
  on background, on a back face (at mip 0 `HierarchicalRaymarch` passes through back-facing cells
  within the traversal budget, DFX-69), or it ran out of lookups, left the
  viewport or reached the far plane (DFX-22, DFX-26, DFX-38, DFX-61), or its normal's squared
  length is more than 0.1 from 1 (DFX-52). Otherwise it is
  (1 − smoothstep(0, `DepthBufferThickness` 0.025, distance / view z))² times an edge vignette
  over 5 % of the screen on each side. Confidence premultiplies the ray's radiance and decides
  tile activity (R-7); the temporal pass sees a drop as a darker current sample. Per ray, per frame.
- **Raised by.** Hits crossing the vignette band as the camera moves; thin geometry under jitter.
- **Stays triggered while.** Hits that sit in the vignette or thickness band fluctuate under
  jitter, and the box clamp follows them.
- **Source.** AMD SSSR `ValidateHit` through DiligentFX, faithful, plus DFX-18, 22, 26, 38, 41,
  52, 58, 61, 69. Code: `SSR_ComputeIntersection.wgsl` (`ValidateHit`, `HierarchicalRaymarch`, `ComputeIntersectionCS`).
- **Guard.** `rays_that_run_out_of_lookups_miss`, `zero_normals_report_a_miss`,
  `half_resolution_keeps_one_pixel_mirror_strips_beside_rough_surfaces`,
  `crystal_reflects_shoreline_contact_and_stepped_terraces_without_gaps`.
- **Status.** Rule.

#### R-18 Screen-space traces read this frame's radiance

- **Rule.** Neither screen-space method reads the previous frame's radiance: Crystal never sets
  `FeatureFlags::PREVIOUS_FRAME`, and Velvet's trace reprojection is the identity. Rays read the
  incident radiance source completion wrote this frame.
- **Raised by.** Nothing: always in effect.
- **Stays triggered while.** Nothing: it withholds no history.
- **Source.** SGL3D's own. Code: `sgl-3d/src/view/post_fx.rs` (`screen_space_reflections`),
  `sgl-3d/src/stages/reflections/velvet.rs` (`Velvet::encode`).
- **Guard.** None.
- **Status.** Rule.

### Shared temporal reprojection

#### R-19 Invalid depth motion and the previous near plane

- **Rule.** When the G-buffer motion's w is at most 0 (previous clip w ≤ 0, or a depth change
  beyond 65504 m) or the receiver's previous view depth, its depth now plus the depth motion,
  is at most the previous near plane, `temporal_accumulate` returns this frame's value with no
  history. Per pixel, one frame.
- **Raised by.** Surfaces behind the previous camera.
- **Stays triggered while.** Nothing in ordinary motion.
- **Source.** SGL3D's own (NRD's `viewZprev = viewZ + motion.z`, as ambient occlusion takes it).
  Code: `sgl-3d/src/stages/reflections/temporal_reprojection.wgsl` (`temporal_accumulate`).
- **Guard.** `hits_behind_the_previous_camera_take_no_history`,
  `a_receiver_the_camera_follows_keeps_its_history` (`sgl-3d/src/stages/reflections/velvet/temporal_tests.rs`).
- **Status.** Rule.

#### R-20 In-bounds candidates and the dual reprojection

- **Rule.** `temporal_accumulate` reprojects by the motion vector and by the reflection's virtual
  point through the previous camera alone (`temporal_reprojection_uv`, w ≤ 0 off screen). Both
  address the stage's history on one pixel grid, without either frame's jitter: the motion is
  unjittered (M-20), and the virtual point goes from this frame's camera less its jitter to the
  previous camera less its own (`reflection_camera::Camera::reprojection`), as Crystal's does
  (R-8), so a camera at rest takes every pixel to itself whatever the two jitters. When
  both lie off screen it keeps no history; otherwise the in-bounds candidate whose luminance is
  nearer the 3×3 mean wins, and history is mixed only if the position after the vicinity search
  lies on screen. This selection uses its own depth and signal checks (compare Crystal, R-9). Per pixel.
- **Raised by.** Screen-edge disocclusion; hits behind the previous camera.
- **Stays triggered while.** Nothing beyond the edge band a moving camera uncovers.
- **Source.** Wicked `ssr_temporalCS`, faithful selection, modified: in-bounds first, the
  w guard, and the virtual point's reprojection without jitter, where Wicked's
  `CalculateReprojectionBuffer` goes through its jittered camera matrices while its velocity
  removes both frames' jitter ([D-115](../decisions.md)). Code: `temporal_reprojection.wgsl`
  (`temporal_accumulate`, `temporal_reprojection_uv`), `view/reflection_camera.rs`
  (`Camera::reprojection`).
- **Guard.** `an_offscreen_candidate_cannot_discard_valid_history`,
  `a_view_at_rest_keeps_each_pixels_history_as_its_jitter_changes` (`velvet/temporal_tests.rs`);
  `a_view_at_rest_accumulates_the_same_whatever_its_jitter` (`world/tests.rs`);
  `a_camera_at_rest_takes_every_pixel_to_itself_whatever_the_jitters`,
  `a_point_goes_where_the_previous_unjittered_camera_saw_it`,
  `a_clipped_view_reprojects_the_depth_its_clipped_projection_wrote`
  (`view/reflection_camera.rs`).
- **Status.** Rule.

#### R-21 Depth disocclusion by depth motion

- **Rule.** History is kept when exp(−|lin(history) − previous_depth| / previous_depth) > 0.9,
  a relative difference under 10.54 % of the receiver's previous view depth (its depth now plus
  its depth motion), against the stage's own depth history at its traced size sampled at
  `uv + jitter_delta` (exact nearest-tap when `jitter_delta == 0`, or the better of nearest-tap
  and plane-exact bilinear reversed-Z depth over continuous receiver taps when `jitter_delta != 0`,
  D-152, #1024), linearised with the near plane it was written under, while radiance candidates
  stay on the unjittered grid (D-115). Below that the pass searches the 3×3
  texels for a strictly better weight from the centre, then a four-tap bilinear fallback with
  averaged depth; still below 0.9, no history. Per pixel, one frame.
- **Raised by.** Real disocclusion and silhouettes. Static surfaces the camera approaches,
  sloped glossy receivers under raster jitter, and surfaces the camera follows all pass.
- **Stays triggered while.** Nothing.
- **Source.** Wicked `GetDisocclusion` and `SamplePreviousColor`, faithful constants and search;
  modified to compare depth motion, align depth lookups by `jitter_delta` (#1024), and clamp
  edge reads. The fallback keeps Wicked's
  averaged depth: the per-tap occlusion weights of AMD's `FFX_DNSR_Reflections_PickReprojection`
  were modelled and declined ([D-115](../decisions.md)). Code: `temporal_reprojection.wgsl`
  (`temporal_disocclusion`, `temporal_history_disocclusion`, `temporal_previous_color`).
- **Guard.** `a_camera_dolly_keeps_a_stationary_planes_history`,
  `a_receiver_the_camera_follows_keeps_its_history`, `the_left_edge_fallback_reads_the_edge_texel`,
  `a_changed_near_plane_keeps_history`, `a_sloped_glossy_receiver_keeps_its_history_under_raster_jitter`
  (`velvet/temporal_tests.rs`), `changing_offsets_keep_a_sloped_planes_history_in_place`
  (`world/tests.rs`).
- **Status.** Rule.

#### R-22 Shared box clamp and fixed response

- **Rule.** Every accepted history is clamped to the 3×3 mean ± 2σ (`TEMPORAL_SCALE`), all
  four channels, and mixed at `TEMPORAL_RESPONSE` 0.95, with no sample-count ramp after a
  reset; callers clamp the result at 0. Continuous, time constant 20 frames.
- **Raised by.** Every frame.
- **Stays triggered while.** It always applies; it attenuates, it does not reject.
- **Source.** Wicked `ssr_temporalCS`, faithful. Code: `temporal_reprojection.wgsl`
  (`temporal_accumulate`).
- **Guard.** `jittered_hits_settle_and_a_reset_passes_through` (`velvet/temporal_tests.rs`).
- **Status.** Rule.

### Velvet

#### R-23 Half resolution takes depth and motion from one pixel

- **Rule.** At half resolution Velvet's downsample keeps, for each 2×2 block (3×3 at an odd
  edge), the nearest traceable full-resolution receiver. Its depth, normal-roughness
  and motion (including depth motion and validity) stay together for R-21. A block
  with no receiver keeps the nearest pixel and takes R-25. Independently, the depth
  hierarchy always keeps the nearest surface in the block, including rough occluders.
  Half resolution uses one extra R32Float target for receiver depth, written by the
  same dispatch, within the four storage texture limit. Full resolution uses level
  zero of the hierarchy for both purposes.
- **Raised by.** Nothing beyond R-21: a silhouette is judged as the nearer surface's interior is.
- **Stays triggered while.** Nothing.
- **Source.** Godot's downsample (`screen_space_reflection_downsample.glsl`), which picks the
  pixel, modified to carry SGL3D's motion with it and prefer eligible pixels as in
  Crystal (DFX-58). World rays likewise read one pixel's depth and motion (R-28). Code: `sgl-3d/src/stages/reflections/velvet/godot_reflections_downsample.wgsl`,
  `godot_reflections_temporal.wgsl`, `velvet.rs` (`Velvet::encode`), `velvet/targets.rs`
  (`motion_half`).
- **Guard.** `a_straddling_block_takes_depth_and_motion_from_one_pixel`
  (`sgl-3d/src/stages/reflections/velvet/history_tests.rs`: a craft the camera follows
  over static background the camera approaches, with the silhouette inside a block, keeps history
  at every texel; with motion from the block's last pixel the straddling column, 32 texels, kept
  none). `half_resolution_retains_a_glossy_strip_beside_a_rough_occluder` checks
  receiver selection, occlusion and resolve across a material boundary.
- **Status.** Rule.

#### R-24 Velvet restarts

- **Rule.** When Velvet's targets are reallocated (render size or half resolution changed),
  when `HistoryFrame::valid` is false, when the stage did not run in the view's last finished
  frame, or after the stage was dropped (method not Velvet, SSR off or direct hardware
  reflections, D-213), its count is 0 and the temporal pass writes this frame's trace
  to its history. Whole stage; accumulation
  resumes the next frame at 0.95. A frame rendered again reads and writes the same halves.
  The history is the first level of the mip chain the roughness filter builds and the resolve
  reads: each half of the pair holds the chain in the frame that writes it, and the next frame
  accumulates over that half's first level alone ([D-120](../decisions.md)). What is accumulated
  is the trace's encoding, premultiplied radiance and confidence under one luminance tone map
  (`godot_reflections_tone_map.wgsl`), so the mix and the clamp (R-22) weigh both alike.
- **Raised by.** The view's reset, frames without screen-space reflections, setting changes,
  resizes.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own, the DiligentFX TAA continuity rule. Code:
  `sgl-3d/src/stages/reflections/velvet.rs` (`Velvet::encode`), `velvet/targets.rs`
  (`history`, `history_mips`), `sgl-3d/src/view/history.rs` (`StageHistory`),
  `sgl-3d/src/stages/reflections/mod.rs` (`Reflections::resolve`), `godot_reflections_temporal.wgsl`.
- **Guard.** `jittered_hits_settle_and_a_reset_passes_through`; `resize_restarts_at_the_new_size`,
  `content_edits_keep_history` (`tests/sgl-3d/tests/screen_space_reflections.rs`, both methods);
  `velvet_keeps_its_history_across_an_unfinished_frame`.
- **Status.** Rule.

#### R-25 Untraced pixels pass through

- **Rule.** Where the traced-size depth is 0 (sky) or perceptual roughness is at least
  `ROUGHNESS_CUTOFF` (0.4), Velvet's temporal pass writes this frame's value (0) to its
  history. A pixel that becomes traceable reprojects into that zero; depth is stored for every
  pixel, so the depth test can pass and the zero is accepted, clamped up to mean − 2σ. Per pixel;
  time constant 20 frames. An opaque planar pixel or fully covered transmitting planar pixel
  is untraced whatever its roughness: Velvet's input conversion gives it roughness 1 (the planar
  coverage mask, D-128), and the planar method writes its picture over Velvet's resolved
  result, which is not the history. At incomplete transmitting coverage Velvet
  remains eligible and the picture blends by confidence over its result
  after the usual roughness fade.
- **Raised by.** Roughness textures or animation near 0.4; sky silhouettes; a planar
  reflector's surface under the cutoff in the frame its view stops showing the picture, which
  becomes traceable, and in the frame it shows it again (R-6 lists the causes).
- **Stays triggered while.** Textured roughness straddling 0.4 under jitter alternates pixels
  between pass-through and accumulation. Composition fades Velvet out over 0.3–0.4.
  Earlier measurements through SGL3D's composite under TAA at the old 0.7 cutoff
  showed that keeping history across the
  exit instead flickered as much or more (mean second difference 0.0179 and 0.0271, 0.0152 and
  0.0156, 0.0154 and 0.0159, passed through and kept). R-6 has Crystal's measurement.
- **Source.** Wicked's pass-through where no reflection is needed; the fade is Godot's
  (`scene_forward_clustered.glsl`) with DiligentFX Hydrogent's perceptual limit
  (`HnPostProcessTask.hpp`, f26cfe5). Code: `godot_reflections_temporal.wgsl`,
  `godot_reflections_cutoff.wgsl`, `godot_reflections_trace.wgsl`,
  `sgl-3d/src/shading/specular_lobes.wgsl` (`specular_trace_fade`),
  `godot_reflections_inputs.wgsl` and `sgl-3d/src/shading/planar_coverage.wgsl` (a reflector's
  surface).
- **Guard.** `pixels_returning_to_the_traced_set_keep_no_old_radiance`
  (`sgl-3d/src/stages/reflections/velvet/history_tests.rs`: two runs that differ only in the
  history before half the plane leaves the traced set for a frame give equal output where it
  returns; with the old history kept, all 480 checked pixels differed);
  `rough_wall_keeps_its_light_as_a_bright_opening_leaves_the_screen` (jitter and pan);
  `a_screen_space_method_leaves_a_reflectors_surface_untraced`
  (`sgl-3d/src/renderer/planar_reflection_tests.rs`).
- **Status.** Rule.

#### R-26 Velvet hit validity

- **Rule.** A ray's validity is 0 when it runs along the depth planes or crosses under a
  millionth of the screen over the whole depth range (`SCREEN_TRAVEL_MIN`: a surface that
  reflects straight back along its own view ray, which stays in its receiver's pixel), both
  before the traversal, with no blur; when it did not descend below the finest level, reached the
  screen edge (`t >= t_max`), hit depth 0, or, within 2 pixels of its origin, met a normal facing
  along it; otherwise (1 − smoothstep(0, `DEPTH_TOLERANCE` 0.5 m, delta))² times a margin blend
  over 5 % of (width + height) and the ray-length fade (`FADE_IN` 0.15, `FADE_OUT` 2.0) within
  `MAX_STEPS` 64. A miss's reprojection depth is the receiver's own. Per ray, per frame.
- **Raised by.** Rays near the screen margin, the step budget or thin geometry.
- **Stays triggered while.** Rays in the margin or tolerance band fluctuate under jitter; the box
  clamp follows them.
- **Source.** Godot `screen_space_reflection.glsl`, faithful, except that an unfinished ray is a
  miss (as DFX-38) and that the two rays its depth parameter cannot step are misses, where it
  divides by their zero depth or screen travel ([D-120](../decisions.md)). Code:
  `godot_reflections_trace.wgsl` (`main`), `velvet.rs` (constants).
- **Guard.** `tests/sgl-3d/tests/godot_traversal_budget.rs`; `trace_numerical_boundaries`
  (`tests/sgl-3d/tests/godot_trace_numerics.rs`: the parallel and the facing ray never reach
  the traversal); `an_orthographic_view_into_a_facing_mirror_is_a_finite_miss`,
  `a_ray_back_along_the_optical_axis_is_a_finite_miss`
  (`sgl-3d/src/stages/reflections/velvet/trace_tests.rs`).
- **Status.** Rule.

### World-space rays

#### R-27 World-ray restarts, and settings that do not restart them

- **Rule.** When the render size changes, `HistoryFrame::valid` is false, the stage did not run
  in the view's last finished frame (including frames with screen-space reflections disabled
  in settings), or `Settings::world_space_reflections` was Off, the stage's count is 0: its
  temporal pass stores this frame's resolve and its current variance, and its jitter and hashes
  restart. A change in reach (`Moving` / `All`), hardware availability or direct versus
  hybrid tracing since the last finished frame also restarts accumulation (D-213).
  A Crystal / Velvet change alone retains world history, subject to R-28.
  Even on a restart the write goes to the other half, so an unfinished switch
  leaves the last finished frame's mode and samples intact.
- **Raised by.** The view's reset, resizes, changing ray reach or backend, toggling
  SSR or world rays, or a blended receiver entering or leaving a direct view.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own; Wicked writes only colour on its first frame. Code:
  `sgl-3d/src/stages/reflections/world.rs` (`WorldReflections::encode`),
  `world/world_reflections_denoise.wgsl` (`world_temporal`).
- **Guard.** `world_history_restarts_after_discontinuities`, `world_history_restarts_when_ray_sources_change`,
  `world_frames_after_a_resize_equal_a_new_effect`, `consecutive_world_frames_keep_accumulation`,
  `world_reflections_keep_their_history_across_an_unfinished_frame`
  (`tests/sgl-3d/tests/world_reflections.rs`).
- **Status.** Rule.

#### R-28 Texels without rays and under blended receivers

- **Rule.** A texel takes its surface, depth and motion from the full-resolution pixel
  selected for its ray (R-30), or the block's first pixel if unlisted. The history
  address stays on the reduced grid (R-20). On a continuous plane R-21 compares
  depth at the block's first pixel in both frames, so moving the ray within the
  block never moves the radiance lookup. Align each axis only when a third
  collinear pixel and the reference have positive depth and the absolute
  second difference in device depth is at most ln(2)/2048. Otherwise keep
  the selected coordinate there. Where the selected lobe is not traced (depth 0, unlit, or
  roughness at or above the method's cutoff) or a blended receiver covers it, the temporal pass
  writes this frame's value with variance 0 and keeps no history; a covered texel stores depth 0,
  so the surface it uncovers fails disocclusion once and starts from its current rays.
- **Raised by.** Blended receivers moving over glossy opaque surfaces; roughness crossing the cutoff.
- **Stays triggered while.** A receiver moves: its edge leaves a one-frame no-history trail every frame.
- **Source.** SGL3D's own after Wicked's pass-through where no reflection is needed. Code:
  `world_reflections_denoise.wgsl` (`world_resolve`, `world_temporal`),
  `world_reflections_common.wgsl` (`world_receiver`, `world_under_receiver`).
- **Guard.** `portable_glossy_columns_keep_their_reflection` and
  `hardware_glossy_columns_keep_their_reflection` (`world/tests/striped_floor.rs`),
  `texels_a_receiver_uncovers_take_their_current_rays_whole` (`sgl-3d/src/stages/reflections/world/tests.rs`).
- **Status.** Rule.

#### R-33 World history across a change of reflecting surface

- **Rule.** After R-21, discard colour and reset variance (R-29) at this texel
  if a contributing history tap has no rays or its normal and perceptual
  roughness weight falls below ½ (Godot resolve terms, depth checked by R-21).
  This is 32 × (1 − clamped normal dot product) + 16 × absolute roughness
  difference above ln(2).
- **Raised by.** A ray switching sides of a crease or a material boundary.
- **Stays triggered while.** The selected lobe changes across that boundary.
  Accumulation resumes on the first compatible frame.
- **Source.** FidelityFX reflection reprojection compares previous normals and
  roughness. World rays apply the existing spatial edge criterion per colour tap
  in `world_reflections_denoise.wgsl`.
- **Guard.** `changing_receivers_keep_only_compatible_history` (`world/tests.rs`).
- **Status.** Rule.

#### R-29 World variance reset holds the upsample blur on

- **Rule.** When R-21 or R-33 rejects or the history position lies off screen, the world temporal pass
  writes variance 1 with no history response; otherwise it mixes variance at 0.9. The upsample
  blurs with radius up to 2 where variance exceeds 0.015 and runs at all above 0.005. From 1 the
  variance falls below 0.015 in about 40 frames.
- **Raised by.** A rejected reprojection or a change of reflecting lobe.
- **Stays triggered while.** A rejection repeats at a texel (edges of moving objects, R-28
  trails): the blur stays on there.
- **Source.** Wicked `ssr_temporalCS` (`varianceTemporalResponse` 0.9, white variance on
  disocclusion), faithful. Code: `world_reflections_denoise.wgsl` (`world_temporal`, `world_upsample`).
- **Guard.** `changing_receivers_keep_only_compatible_history` (`world/tests.rs`).
- **Status.** Rule.

#### R-30 Traced texels without a listed ray accumulate what their resolve borrows

- **Rule.** Starting at the jittered pixel of each 2×2 block, classification lists one ray
  at the first traced lobe where the screen-space result leaves the fallback a share
  above 0.001 and no blended receiver covers the pixel. It skips the block if none qualifies.
  Direct hardware rays take zero screen confidence except where a planar picture contributes (D-213).
  Finite hits use the actual ray length even beyond 1000 m (R-21). Unlisted texels are cleared
  to unresolved (`a = 0`, length `0`) by classification, whereas listed rays overwrite all three
  trace targets—keeping `a = 0` under `Moving` on misses and resolving sharp sky radiance
  (`a = 1`, length `world.range`) under `All` (D-186).
  The resolve gives neighbours without a ray no weight, so a texel without its own ray takes the
  rays of listed neighbours within its reconstruction reach, and writes 1e-5 where none has one;
  the temporal pass accumulates either as a valid sample wherever the lobe is traced, in the
  tiles the denoise passes run over (R-32); beyond them a texel keeps nothing. When the
  screen-space method then lets go of the texel, world rays start over that history and fill in
  over up to about 45 frames.
- **Raised by.** Screen-space confidence dropping: reflections leaving the screen, the vignette
  band, thin occluders.
- **Stays triggered while.** Nothing: each texel fills in once. Measured in SGL3D's renderer
  (a floor at roughness 0.05 reflecting a bright panel, world rays `All`, 240×160): with the
  screen-space method confident, 6 of 19808 lit pixels resolved no world ray at all, so the
  1e-5 history is rare. After a tilt that put the panel's top off screen while its reflection
  stayed, the composite over the bright region was off its converged value by 0.312 on average
  the first frame, 0.118 by the twelfth and 0.020 by the forty-fifth. Keeping no history where
  the texel's own ray was not listed, so the first rays stand whole, changed that to 0.283,
  0.133 and 0.022; listing a ray at every traced texel, so history was warm, to 0.117, 0.062
  and 0.018. The fill-in is the cost of the rays the classification saves where the
  screen-space method is confident, as a disocclusion's is.
- **Source.** SGL3D's own interaction; AMD SSSR's classification writes environment radiance for
  pixels without a ray, which is what premultiplied 0 composes to here. Code:
  `world_reflections_classify.wgsl` (`world_needs_ray`), `world_reflections_denoise.wgsl`
  (`world_resolve`, `world_temporal`).
- **Guard.** `confident_receivers_in_the_roughness_fade_still_trace_world_rays`
  (`sgl-3d/src/stages/reflections/world/tests.rs`: the gate lists rays wherever the screen-space
  method leaves a share);
  `an_elevated_road_above_below_deck_probes_reflects_a_uniform_open_sky`,
  `a_covered_tunnel_darkens_sky_specular_while_all_resolves_its_open_portal`
  (`tests/sgl-3d/tests/world_reflections.rs`).
- **Status.** Rule.

#### R-32 Tiles beyond a tile of any ray keep nothing

- **Rule.** The denoise passes run over the classification's tile list: every tile of 8×8
  texels (16×16 pixels) within a tile, diagonals included, of one where a ray is listed this
  frame. The first frame a tile is out of the list, its outputs that hold an earlier frame's
  work are cleared: the resolve's, the temporal pass's colour, variance and depth (0) in the
  half that frame writes, and the upsample's pixels, each half once, as a per-tile record of
  what the outputs hold tells. While out, nothing touches it. Where rays return, the temporal
  pass reads depth 0 there, which R-21's disocclusion rejects, and starts from its current
  rays with variance 1 (R-29), as a texel a receiver uncovers does (R-28); traced texels there
  had accumulated R-30's 1e-5 when the passes ran over the whole grid, which the box clamp
  held at the same value. Composition finds no world-space rays at a tile out of the list: 0,
  where the whole-grid upsample wrote 0 or 1e-5.
- **Raised by.** World rays leaving a region: the screen-space method becoming confident,
  receivers turning rough or leaving, the camera turning away.
- **Stays triggered while.** Nothing: a returning tile restarts once.
- **Source.** FidelityFX SSSR's denoiser tile list (`ffx_sssr_classify_tiles.h`
  `StoreDenoiserTile`), dilated by a tile since SGL3D's passes read their neighbours; the record
  and the clearing are SGL3D's own. Code: `world_reflections_classify.wgsl` (`world_classify`,
  `world_prepare_tiles`), `world_reflections_denoise.wgsl` (`world_resolve`, `world_temporal`,
  `world_upsample`).
- **Guard.** `a_region_whose_rays_stop_keeps_no_old_reflection`
  (`sgl-3d/src/stages/reflections/world/tests.rs`).
- **Status.** Rule.

### Receivers

#### R-31 Receivers replace the surface's depth and motion

- **Rule.** When receivers are in effect and the blended list holds one, the receiver pass
  writes, where a receiver is nearer than the opaque surface, the surface depth and the
  receiver's full velocity (screen motion, depth motion and validity) over the G-buffer's
  motion. Crystal's and Velvet's histories there follow the receiver; the opaque surface's
  reflection history beneath is not kept (world rays: R-28). A receiver appearing or leaving
  changes the surface depth, and the depth tests reject there for one frame. Masked
  sprites (M-21) write the opaque depth and motion before the receiver pass copies it, so
  the same holds where one covers an opaque surface: the reflection histories there follow
  the sprite, and the surface beneath keeps none.
- **Raised by.** Blended receivers and masked sprites in view and their motion.
- **Stays triggered while.** Nothing beyond the edges a moving receiver uncovers.
- **Source.** SGL3D's own, after HDRP's transparent depth prepass and motion vectors. Code:
  `sgl-3d/src/stages/transparent/mod.rs` (`Transparent::encode_receivers`),
  `sgl-3d/src/shading/geometry.wgsl` (`receiver_fs`).
- **Guard.** `a_receiver_writes_its_motion_and_the_surface_depth_not_the_opaque_depth`
  (`sgl-3d/src/stages/transparent/receiver_tests.rs`).
- **Status.** Rule.

### Stages without history

- Source completion and probe culling (`stages/reflections/source.*`, `probe_culling.*`): rebuilt every frame.
- Velvet's trace, the mip chain's filtered levels and resolve: per frame; only its temporal
  pass keeps history, the chain's first level (R-24).
- The receiver pass: the surface is rebuilt in every frame it runs.

### Waterline (M-8d)

A participating receiver takes the current resolved picture or traced
light. Its refraction, internal reflection and medium are composed after
SSR, outside Crystal and Velvet history. The receiver still owns motion.
Local and ocean inputs use their respective finished and trial slots.
An edited shore mask invalidates its consumers as a shader input write.
Lens coverage is instantaneous and keeps no additional history.
