# Native temporal antialiasing

The effect in `sgl-post-fx` owns sampling and integration. The SGL3D view
supplies the [frame and surface inputs](frame-and-motion.md). FSR3 has a
[separate history](fsr3.md). See D-221 and D-222.

## T-1 Frame identity

* The current and previous images and their integration state alternate
  by submitted frame index. A retry replaces the same output from the same
  prior state. A cut, skipped index, scene switch, resize or newly allocated
  history consumes no old samples. An abandoned render does not advance time.
* On a restart return the current finite input. A placeholder while compiling
  cannot seed a complete integration period. The first unjittered frame is
  not one of the period's strata.
* The effect uses the existing pipeline jobs and caches its inputs for both
  parities. Replacing targets releases their bindings. No warm allocations.

## T-2 Sampling and reconstruction

* One raster sample per pixel per frame. Keep the sample within its pixel.
  The jitter is a projection translation in NDC. In screen pixels positive Y
  points down. Motion excludes jitter. Raster depth and colour share a grid.
* A pixel track with matching sample footprints integrates a period of 16
  observations. All phases contribute equally in bounded HDR. Normalizing
  by the accumulated reciprocal brightness keeps the result within the
  observed channel range and preserves constant channels, even in HDR.
* Before a first period completes, use the samples acquired so far. While a
  complete estimate is available, gather the next period independently.
  Identical ordered periods on the same track therefore resolve identically,
  including the same storage rounding. There is no test for a still camera.
* This guarantees an integral of the samples, not exact continuous coverage.
  A feature between every sample location contributes no signal. The
  geometry scenarios also measure area, centroid and retained contrast.

## T-3 History validity

* Use current-minus-previous motion and the surface's depth motion to
  find a previous sample. Reject off-screen or incompatible surfaces. Depth
  support includes neighbouring samples so a jittered silhouette does not
  by itself disprove the correspondence.
* Keep one visibility bit per jitter site with the estimate and sample
  sum. A silhouette sampled at that site must have depth support on each
  return. A formerly covered foreground still at the centre can fill
  the neighbourhood as the last background sample leaves. A thin
  surface can leave the raster between those observations.
  A disappearance without a motion vector or mask is detectable by the
  next missing observation. Look for former foreground coverage during
  initial acquisition too. Carry evidence of a foreground patch through
  a partial footprint only while its nearest sample is supported at the
  corresponding prior location. A different layer entering a neighbour
  must not be mistaken for that patch. All three targets share the resolve pass.
* A fractional reprojection resamples previous colour. Bound it by current
  colour support, and reconstruct the current value at the pixel centre.
  Do not combine partial sums from unrelated sample tracks. When matching
  resumes, only the inherited colour needs spatial clipping. Use the
  same support on both sides of the pixel during that transition as in
  motion. A complete period of fresh observations stands on its own.
  A uniform replacement of a previously constant track during
  acquisition discards that track.
* Responsive coverage and scene edits (M-9, M-11, M-16, M-23) can change
  colour with no velocity. They limit reuse in the footprint of the filter
  and interrupt integration. TAA must also respond to changes of illumination
  without requiring a camera cut. A moving feature must not disable unrelated
  tracks elsewhere in the view.
  Alpha alone describes coverage. Integrate a plain
  unchanged layer with the surface beneath it (M-11). Its prior and new
  coverage must be invalidated on change, including a move or a removal
  that leaves no velocity (M-23).
* A mixed pixel's mean can be far from either surface. Judge a change of
  exposure against the whole preceding period's brightness range. Crossing
  a quantization boundary by one half-float step cannot invalidate a
  stationary stroke. The lower endpoint zero denotes actual black, so
  a very dark sample cannot hide a later blackout. A change more than one
  stop beyond the range supported by other pixels on both spatial axes can invalidate it
  even without motion or a mask. A single new extreme contributes its own
  sample weight. At a depth edge, the two footprints can overlap while the
  centre samples see different surfaces. This can happen even when the
  previous period was uniform. A jump between those samples cannot
  establish that the whole pixel changed illumination.
* Keep track of whether a plain alpha layer contributed to a pixel's
  history. Its colour cannot move to another pixel with the opaque
  surface behind it. Check the support of fractional reprojection
  before sampling. If it includes a foreground layer, reuse only
  history from the same pixel. If a marked aligned sample sees a
  uniform replacement, begin the new integral without inherited colour.
  With two masks, an optional second channel of the reactive mask
  supplies this information (M-11). It does not increase reactivity.
  Motion within one sampling stratum over the whole period preserves
  the sample track, subject to the precision of the motion input.
* A grating with one pixel per repeat can look uniform in every individual
  raster. A single flat neighbourhood cannot disprove its integrated colour.
  The view supplies changes in backdrop colour, brightness, map or sky
  inputs from the last finished TAA frame (M-10b). Invalidate the affected background samples
  directly, including at silhouettes. A change of yaw alone reprojects.

## Evidence

The isolated post-effect tests check individual transitions on known input
textures, including lighting precision at a mixed edge.
`scenario_temporal_accuracy` checks a lit panel through display encoding,
compares each sample to geometric membership, integrates projected coverage
independently and checks repeated display cycles, motion and departures. `scenario_temporal_antialiasing`
exercises the same rules across views, cuts, animation, masks and lighting.
