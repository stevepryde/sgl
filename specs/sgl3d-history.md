# SGL3D temporal history

Every rule in SGL3D that discards temporal history, weakens it, withholds
jitter, restarts a stage, or zeroes, replaces or disregards a motion vector.
The [History contract](sgl3d-architecture.md#shared-contracts) says who owns
history and when a view resets it; this register lists what each owner
then does with it, rule by rule, so that an artefact can be traced to the rule
behind it and no rule exists only in code.

A rule is in one of three states:

- **Rule.** Intended behaviour. The entry is its specification, including
  behaviour SGL3D ships faithfully from an upstream engine.
- **Defect B-n.** Behaviour that is not intended. It stays listed, described as
  it is today, until its fix lands; the fix replaces the entry with the rule
  that is intended and removes the row from [Defects](#defects). A defect that
  a measurement shows to be a trade-off with no better alternative becomes a
  rule that states the trade-off.
- **Open question O-n.** Behaviour that is undecided or unmeasured. It is
  settled by a decision or a measurement, and then becomes a rule or a defect.

## Keeping this register

1. A change that adds, removes or alters a condition under which history or a
   motion vector is rejected updates its entry here in the same change, and
   adds one for a new condition. A rejection that is not in this register is a
   defect, whatever it does.
2. An entry states the trigger with its thresholds and units, what is rejected
   and over what scope, what restores accumulation and when, what in a game
   raises it, and what keeps it raised in a picture that looks still.
3. Scope is as narrow as the cause. A rule whose cause is local (a pixel, a
   surface, a light) does not reject across the view, the stage or the scene.
   A view-wide or stage-wide rule names why no narrower signal can carry it.
4. A threshold is stated in the units of what it measures and holds at any
   distance from the render origin, any frame rate and any render size the
   stage supports; where it does not, the entry says where it stops holding.
5. A rule ported from an engine names the source and says whether it is
   faithful. A faithful limitation is still listed, with what a game sees.
6. Every rule a game can raise without changing a setting has a guard: a test
   or a scenario that fails when the rule changes, under
   [Testing](testing.md). "None" in an entry's guard is work owed.

Identifiers are stable. Their prefixes: `F` the frame, the renderer and its views, `M` motion
vectors and the temporal masks' writers, `T` temporal antialiasing, `U` FSR
upscaling, `R` reflections, `S` shadows, `AO` ambient occlusion, `SI`
`V` volumetric fog, `G` voxel GI placement and structural cache (no radiance history), `E` exposure, `X` other
stages.

## What a game does to keep history

The rules below that a game most often raises without meaning to, as the
contract a game follows:

- Render each frame of a scene with one `Renderer::render` call that lists
  every view drawn in it, and call `Renderer::finish_frame` once for every
  frame it renders and submits (F-3, F-12, F-13). A frame rendered and not
  finished, then rendered again as the same frame, restarts FSR (U-2) and
  leaves filtered or textured fog unreprojected for one frame (V-5).
  Every other history continues. A cut in an unfinished frame holds until a frame is
  finished (F-1); a stage switched off in it restarts where it released its
  targets (F-4, F-5). Render
  every view that keeps
  temporal history in every frame of its scene: a view left out of a finished
  frame restarts (F-1, F-12). Edit the scene before `render` or after the
  submission, never in between; an edit made after the submission and before
  `finish_frame` belongs to the next frame (F-13).
- Set `FrameInput::camera_cut` when the camera jumps, and only then (F-1).
- Give moving objects `Mobility::Moving` and pose them every frame; a static
  instance that is moved writes no motion and holds antialiasing at full
  strength where it stands (M-4, M-5, M-6, M-23).
- Spawning, showing, hiding, removing and swapping models, replacing a model's
  geometry, material edits that change what is drawn or the packed toon response,
  changes to outline ink or reach (including the previous rim),
  publishing a live specular probe, and edits of a live instance's material override cost history
  where the live instances or vacated bounds stand (M-23). Past 1024 footprint
  draws (one a mesh) pending before a frame, or for a live instance drawn with
  a shader that displaces its vertices and reads no time, they
  cap native TAA confidence at ten across the view (M-9, T-2). Change
  `FrameInput::visibility_mask` only when the content changes: each change
  re-arms antialiasing across the view (F-10).
- Expect surfaces under non-receiver blended materials, blended sprites, glow, mist,
  heat distortion and
  materials whose normal layers move or whose shader reads the time never to
  reach antialiasing's resting stability: they are marked as changing every
  frame (M-11, M-16, M-17a to M-17c, M-22). Blended receivers that own the
  surface depth and motion at their pixel (`M-12`) leave both temporal masks
  unmarked (U-12). Use final faded coverage for soft sprites and animated particles (M-22, M-17b).
  Velocity facing affects masked footprints, never simulation. Set a masked sprite batch's
  sprites only when they change (M-21). Set a shader's parameters and an
  instance's shader data only when they change: each change marks the
  material's surfaces for that frame (M-16); writing the values in effect
  marks nothing. Changes to the view's resolved primary directional light
  similarly mark materials whose `material_surface` reads `sun_dir` or
  `sun_color` (M-16) and redraw affected sun-reading masked shadow casters
  (S-29, S-30, S-37).

Immutable scatter placements still write motion from camera movement, shader
displacement and distance fade (M-4).

## Defects

None is open as of the fixes of the 2026-11-18 history audit
([audit log](audits.md)). A defect found later is listed here, with the
entries that describe it, until its fix lands.

## Open questions

None is open as of the fixes of the 2026-11-18 history audit. A question
found later is listed here, with the entries it concerns, until a decision or
a measurement settles it.

## Register by area

Read and update only the area file touched by your change:

| Prefixes | Area | Register file |
| --- | --- | --- |
| `F-*`, `M-*` | Frame/view resets, camera history, motion vectors, and temporal masks | [sgl3d-history/frame-and-motion.md](sgl3d-history/frame-and-motion.md) |
| `T-*` | Native temporal antialiasing | [sgl3d-history/taa.md](sgl3d-history/taa.md) |
| `U-*` | FSR 3.1 temporal upscaling | [sgl3d-history/fsr3.md](sgl3d-history/fsr3.md) |
| `R-*` | Crystal SSR, Velvet SSR, world-space reflections, and receivers | [sgl3d-history/reflections.md](sgl3d-history/reflections.md) |
| `S-*` | Ray-traced shadow denoiser and local-light shadow atlas cache | [sgl3d-history/shadows.md](sgl3d-history/shadows.md) |
| `AO-*`, `V-*`, `G-*`, `E-*`, `X-*` | Ambient occlusion, volumetric fog, dynamic GI, auto exposure, and cross-stage signals | [sgl3d-history/ao-fog-gi-and-exposure.md](sgl3d-history/ao-fog-gi-and-exposure.md) |
