# Native temporal antialiasing

[History register](../sgl3d-history.md) · [D-223](../decisions.md) ·
[Sources and measurements](../../crates/sgl-post-fx/PROVENANCE.md#native-taa)

`sgl_post_fx::TemporalAntiAliasing` owns two render-size `Rgba16Float` textures
per accumulation index (16 B/px total). One fragment pass writes one attachment
on native and WebGPU. RGB holds linear HDR in [0, 65504]. Alpha holds signed
confidence. The SGL3D stage reads RGB directly. [FSR3](fsr3.md) owns its
history separately. T-1 through T-7 are rules. They adapt Bevy feedback,
Salvi variance statistics, and Playdead's YCoCg transform with SGL's
component-wise 1.5σ linear-HDR clamping to SGL motion, depth and masks.

## T-1 Sampling and frame identity

SGL3D applies a centred 16-site 2D Sobol net to the projection, with zero
jitter on restart (F-7). XY motion excludes jitter (D-220). The frame index
selects write parity. Retrying the index reads the same previous image and
preserves a requested reset. First use, resize, index gaps and explicit
resets (F-1) write the current centre with initial confidence one before
masking (T-7). Pending compilation advances no history. The stage returns
the composite until the pipeline is ready.

**Guards** include `jitter_covers_every_dyadic_pixel_partition` and
`retries_cuts_index_gaps_and_resizes_never_leak_a_sample` in
[the effect tests](../../tests/sgl-post-fx/tests/support/temporal_aa.rs).

## T-2 Visibility and backdrop edits

`rigid_object_motion` (F-9, F-10, M-9) caps confidence at ten across the
view for that frame. History can still contribute up to 90% before HDR
weighting. `background_changed` (M-10b) refreshes only pixels whose nine
depth taps are clear. Panorama yaw uses motion (M-10). Confidence resumes
growing on the following frame.

**Guards** include `rigid_object_motion_caps_reuse_without_discarding_history`
and the backdrop and moving-sun cases in `scenario_history_taa`.

## T-3 Motion and viewport

Choose the closest depth in the current 3×3, respecting depth order.
Break ties in favour of the centre, then axes, then diagonals. Subtract
that texel's XY motion in pixels from the output pixel centre, snapping
still motion to zero (T-4). Outside the half-open viewport [0, size),
write the current centre with initial confidence one before masking.

**Guards** include `near_surface_owns_motion_at_a_depth_edge` and
`whole_pixel_tracks_cross_parities_and_stop_at_the_viewport`.

## T-4 History transport and feedback

Let `t = smoothstep(0.01, 0.10, max(abs(dx), abs(dy)))` for screen motion
in pixels per frame. At rest (`t = 0`) use the jittered centre and a single
history texel. Any whole-pixel displacement also loads a single history texel.
For fractional motion, filter four border-clamped linear HDR texels. Divide
each bilinear weight by `1 + max(rgb)` and normalize by the weight sum
(Karis). Interpolate confidence
magnitude from the nearest tap to the minimum over taps of positive weight.
Ramp the current sample from the centre to bilinear jitter compensation
using `t` and reciprocal-brightness weights.

- Grow confidence by one, capped at `1 / mix(0.015, 0.10, t)` and by T-2.
  For offset `f` from the nearest history texel centre, set the current
  weight to the larger of reciprocal confidence and
  `t * (1 - (1 - abs(f.x)) * (1 - abs(f.y)))`.
- Any active negative tap, even from 1/255 coverage, raises transport
  rejection from zero at 0.01 px to one at 0.10 px using `t`. A departed
  mark at the output pixel clears immediately while that history still
  contributes. Combine transport and T-6 depth rejection by maximum.
  Interpolate stored confidence towards one by this rejection.
- Use the larger of this rejection and current mask coverage to interpolate
  the current weight towards one. Apply T-7 to the stored confidence.

**Guards** include `slow_motion_changes_feedback_continuously`,
`fractional_motion_reconstructs_the_surface_at_the_pixel_centre`,
`half_pixel_transport_preserves_mixed_hues_and_suppresses_bright_emitters`,
`diagonal_detail_in_motion_and_on_the_first_frame_after_stopping` and
`bright_emitter_does_not_bleed_across_fractional_motion`.

## T-5 Radiance, clipping and lighting

Map negative inputs and NaNs to zero and positive infinity to 65504 before
arithmetic. Reuse the nine scene samples for reconstruction and channel
bounds (A-22).

- At every displacement, express the nine linear HDR RGB colours relative
  to the centre and transform the differences to YCoCg. Intersect the
  mean ± 1.5 standard deviations with the observed YCoCg bounds and
  include the centre. Apply sequential component-wise clamping: first clamp
  the relative history in YCoCg to that box, convert back to linear RGB
  relative to the centre, and then clamp to the observed linear 3×3 RGB
  bounds. Each clamp is 1-Lipschitz for a fixed box, keeping valid mixed-hue
  HDR blends stable and preventing binary16 rounding on zero-width faces
  (such as iso-Y or constant-channel edges) from causing history wipes. The
  final RGB clamp guarantees containment in the observed RGB box and keeps
  constant RGB channels exact (which can shift an out-of-box point slightly
  off a flat YCoCg plane).
- Blend the clamped history with the current sample in linear HDR using
  Karis weights proportional to each sample's share divided by `1 + max(rgb)`.
  Clamp again to the linear 3×3 bounds before the binary16 store. This keeps
  constant channels exact even when the dominant channel changes.
- Clipping changes colour only. A uniform neighbourhood forces its
  current colour on the first frame and preserves the age from T-4.
  A jitter phase that misses an isolated wire entirely therefore clears
  its colour. A subsequent hit contributes at the usual feedback rate.
  Such detail can become faint. Where multiple layers vanish together,
  the range can change abruptly enough to cause a visible flash. For
  thin detail requiring temporal locking, consider FSR3 Native AA.
- With both sides of a stationary edge present at every phase, the
  settled slat test requires a bounded step below 0.015 and coverage
  within one jitter stratum. A change of lighting within the neighbourhood
  bounds can lag, while a colour outside both endpoints can clip to the
  current observation.

**Guards** include `constant_channel_preserved_across_multi_hue_hdr_blend`,
`staggered_depth_layers_preserve_hue_and_clear_on_a_miss`,
`a_uniform_replacement_clears_colour_without_restarting_confidence`,
`mature_red_history_clears_on_a_stationary_greyscale_checkerboard`,
`a_moving_shadow_leaves_no_bright_afterimage` and
`brightness_and_hue_fades_follow_the_light_on_both_sides_of_an_edge`.

## T-6 Selected-surface depth validation

Validate for non-still XY, camera view or focal/depth projection changes,
or nonzero depth motion. Use Z only with four channels and positive W.
At rest also check a solid sky/surface change when the previous centre
disagrees with an all-sky or all-surface footprint. Jitter alone leaves
stationary finite depths untested.

Reproject the selected texel using its motion and the previous minus
current jitter. Predict positive previous view depth from valid Z motion,
otherwise from that texel's clip position and the previous camera. Reject
points behind the eye. Compare the previous centre first, then the eight
neighbours if needed. Clear depth matches only sky. A solid sky/surface
switch with no matching previous tap rejects fully. For a mixed silhouette
over previous sky, rejection is `smoothstep(0.05, 1.0, length(motion_px))`.

Use the smallest gap to an individual finite depth. Allow 0.5% of predicted
depth plus a slope margin. Along the selected row and column require three
finite samples with device-depth second difference at most 0.5% of the
mean step magnitude. Sum the qualifying middle-to-selected view-depth
differences and fade this allowance out between 1 and 2 px/frame. A
discontinuity elsewhere in the footprint supplies no slope. Separate
surfaces within tolerance or aligned like a plane can still match.

Rejection rises smoothly from the tolerance to full rejection another 2%
of predicted depth beyond it. Scale this finite-gap rejection by T-4's
`t` for XY-only motion. Camera changes and valid nonzero Z use full strength.

**Guards** include `two_channel_motion_uses_the_previous_eye`,
`stationary_depth_ignores_invalid_motion_but_rejects_solid_sky_changes`,
`previous_depth_and_motion_are_sampled_in_their_own_coordinates` and
`absent_intermediate_layer_is_rejected_between_two_depths`.

## T-7 Responsive and composition masks

Take the maximum red value across the clamped 3×3 of up to two masks
(four gathers each). SGL3D uses `R8Unorm` reactive and composition inputs
(M-11, M-16, M-23). For positive coverage `r`, store
`-max(confidence * (1 - r), 1/1024)`, including fresh writes. The floor
distinguishes full coverage from negative zero. At rest a persistent mark
uses the magnitude. When the mark leaves, T-4 clears its contribution in
one frame and accumulation resumes from the clean background.

**Guards** include `partial_coverage_marks_only_the_unreliable_area`,
`reactive_departure_clears_over_a_striped_wall`, `scenario_history_masks`
and `taa_fractional_wall_motion_cannot_pick_up_a_foreground_strand`.
