# SGL3D temporal history: frame, renderer, and motion vectors

Part of the [SGL3D temporal history register](../sgl3d-history.md).

## Frame and renderer

Each view keeps its camera history (`View`, `view/history.rs` , `CameraHistory` ): its last
finished frame's unjittered view and projection, its jitter, its time, its visibility mask,
the render origin it is expressed in, and the frames since the last reset. It issues the one
reset every one of its stages follows, and each stage keeps what describes its GPU history
as the view's last finished frame left it (`view::history::Kept`), so a stage restarts when
it did not run in that frame and a frame rendered again continues as the first rendering
did. The scene keeps the motion history (submitted poses, deformation slots, shader data,
parameter blocks), the instance footprints and the rigid-change signal, committed by
`Renderer::finish_frame` . A continuously running game most often trips the visibility-mask
signal (F-10), and the footprints of what it spawns, overrides or swaps (M-23), view-wide
only past their cap or under a displacing shader (M-9); a frame that was rendered but not
finished, then rendered again, restarts FSR (F-3, U-2) and leaves fog unreprojected
for one frame after filtering or textured fog field injection (V-5).

### Signals

| Signal | Raised by | When | Cleared / committed | Consumed by |
|---|---|---|---|---|
| `HistoryFrame::valid` (false is a reset) | `View::begin_history` (`renderer/view.rs`), `CameraHistory::begin` | `FrameInput::camera_cut`; a pending reset, from `View::resize` or from a reset the view rendered and did not finish; a frame that does not follow the view's last finished frame (its first, another scene's, or one after a finished frame of the scene that did not render it) | advanced only when a frame of the view is finished: the next frame is valid unless raised again | DiligentFX context (TAA, Crystal SSR), FSR, exposure, motion blur, world-space reflections, ray-traced shadows, ambient occlusion's temporal filter, fog, the cull stage's early phase |
| `HistoryFrame::frames` (frames since the reset) | `CameraHistory` | advanced only when a frame of the view is finished (`View::settle` after `Renderer::finish_frame`) | 0 on a reset | the DiligentFX context's frame index (its pairs' halves by parity, and its continuity test against the last finished frame's), fog; also noise seeds (shadow filter, ambient occlusion, motion blur, fog) |
| `HistoryFrame::previous_camera` and `previous` | `CameraHistory::begin` | none, and previous = this frame's view-projection, after a reset; otherwise translated by any render-origin move | committed at `finish_frame` | the view's `previous_view_projection` (all motion), the DiligentFX previous camera, Velvet, world-space reflections, ray-traced shadows, ambient occlusion, fog, the cull stage's early phase |
| `HistoryFrame::previous_elapsed_seconds` | `CameraHistory::begin` | this frame's time after a reset | committed at `finish_frame` | `Frame.previous_elapsed_seconds` and `previous_animation_phase`, at which vertex functions evaluate motion |
| `HistoryFrame::visibility_changed` | `CameraHistory::begin` | `FrameInput::visibility_mask` differs from the last finished frame's and history is valid | when a frame with the new mask is finished | TAA's `rigid_object_motion` only; FSR never sees it |
| `Scene::rigid_objects_changed()` | `Scene::footprint_stands` (`Instances::raise_view_wide`), for a live change its footprints cannot mark | see M-9 | a finished frame, for what was raised before it began (`Scene::finish_frame`) | TAA's `rigid_object_motion` only; FSR never sees it |
| Instance footprints (`Scene::footprints`) | `Scene::add_instance`, `set_instance`, `set_model`, `set_material`, `set_instance_material_override` | see M-23 | a finished frame begun after the edit (`Footprints::finish_frame`) | the transparent stage's temporal composition, into the temporal masks |
| G-buffer motion: UV motion RG, depth motion B, its validity A | geometry passes, the sky, masked sprites' depth pass (M-21), the receiver pass | every pixel, every frame | per frame | TAA (scaled to NDC as it reads it, M-18), FSR, motion blur, ambient occlusion, the reflection methods |
| Temporal masks: reactive, transparency and composition | the transparent stage's draws (M-11, M-16, M-17a–c, M-21, M-22, M-23) | while `Effective::temporal_masks` | cleared by the first writer each frame | FSR always; TAA's responsive masks |
| Jitter (`HistoryFrame::camera.jitter`) | the DiligentFX context's `prepare` (TAA) or FSR's `prepare` | TAA: zero on its reset frames; FSR: every frame | committed with the camera at `finish_frame` | raster, the DiligentFX previous camera, the cull stage's pyramid reprojection |

#### F-18 Offline capture isolates a frame

Every capture sample starts with invalid screen history. TAA, FSR and occlusion
reuse are off. The sample seed varies lighting without accepting any history.
Only the first sample updates dynamic GI, whose result the remaining samples
share. No live probe refresh runs. Automatic exposure takes its target once
from the mean. Only submission of the final sample finishes the private frame.
A callback error or dropped request leaves the display untouched and discards
private GI if an intermediate submission updated it in place. The next request
starts a new mean at sample zero, even after a cut or resize.
Each warmup step is a separate finished frame. Restoring the output size
resets size-dependent history and preserves committed dynamic GI.
No capture borrows the interactive scene, renderer or view.
Guard: `video_capture` compares cancellation with uninterrupted rendering.

### Camera history and resets

#### F-1 A view's one reset

-  **Rule.** When `FrameInput::camera_cut` is set, a reset is pending (from `View::resize` ,
  F-2, or because the view's last render was a reset that was not finished), or the frame
  does not follow the view's last finished frame (its first frame, a frame of another
  `Scene` , or one after a finished frame of the scene that did not render the view, F-12),
  the view's camera history begins without a previous frame: no previous camera, `valid`
  false, `frames` 0, the previous view-projection equal to this frame's, the previous time
  equal to this frame's, `visibility_changed` false. Every stage of the view that reads
  `valid` or `frames` restarts over the whole view. The frame after the next finished frame
  continues normally. A reset holds until a frame is finished: a view whose render was a
  reset and was not finished renders its next frame as a reset too, whatever that frame's
  `camera_cut` says, since the cut was never shown and so has not happened yet; the next
  frame therefore never continues from a half an unfinished reset overwrote (`View::settle`
  raises the pending reset, which only a finished frame clears).
-  **Raised by.** A cut flag, a target-changing resize, the view's first frame, a different
  `Scene` , a finished frame of the scene without the view, a frame after an unfinished
  reset.
-  **Stays triggered while.** The game leaves `camera_cut` set, alternates two scenes
  through one view, or leaves the view out of every other frame: every frame of it resets.
-  **Source.** SGL3D's own (S3D-4). Code: `renderer/view.rs` (`View::begin_history`,
  `View::settle` ), `view/history.rs` (`CameraHistory::begin`), `scene/mod.rs`
  (`Scene::last_finished`).
-  **Guard.** `a_cut_a_resize_and_another_scene_restart_history` ,
  `an_unfinished_cut_holds_until_a_frame_is_finished`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `a_view_that_skips_a_frame_restarts` (`tests/sgl-3d/tests/scenario_views.rs`);
  `a_moved_origin_reprojects_the_same_world_point` (`view/history.rs`);
  `a_camera_cut_frame_is_not_blurred` (`stages/motion_blur/tests.rs`).
- **Status.** Rule.

#### F-2 Pending reset from `View::resize`

-  **Rule.** When `View::resize` recreates or drops the view's FSR context (FSR selected
  with no context, a context of another display size, render size or version, or FSR
  deselected while one exists), or when the view's render, scene or output size changes, or
  bloom's target size changes (`RenderPreset::Low` against `Medium` or `High` ), the view recreates its
  shared targets and raises a pending reset (F-1) for every one of its stages; other views
  are untouched. The pending reset clears only when a frame rendered with the current
  targets is finished.
- **Raised by.** Window resizes, device scale, `SceneResolution`, FSR mode, version or quality, the preset.
-  **Stays triggered while.** Nothing: it needs a size or setting change. A preset change at
  an unchanged render size restarts every history although no stage's history lives in the
  shared targets.
- **Source.** SGL3D's own. Code: `renderer/view.rs` (`View::resize`, `View::settle`), `stages/antialiasing/mod.rs` (`Antialiasing::resize`).
-  **Guard.** `resize_between_render_and_finish_restarts_history`
  (`renderer/size_tests.rs`); `upscaled_restarts`
  (`tests/sgl-3d/tests/scenario_fsr_upscaling.rs`);
  `a_cut_a_resize_and_another_scene_restart_history` ;
  `a_view_keeps_its_history_while_another_appears_resizes_and_leaves`
  (`tests/sgl-3d/tests/scenario_views.rs`).
- **Status.** Rule.

#### F-3 A frame rendered again as the same frame restarts nothing but FSR

-  **Rule.** When a frame is rendered and `finish_frame` does not follow, the scene commits
  nothing, and the next render begins with the same `frames` , previous camera and previous
  time. Where that render is the same frame again (the same views, with the same stages in
  effect), every stage continues from the state its last finished frame left
  (`view::history::Kept`): the DiligentFX context (TAA, Crystal SSR) from its last finished
  frame index, Velvet, world-space rays, ambient occlusion's temporal pass and the
  ray-traced shadows from their kept run (frame count and the half of each pair it writes),
  the shadows' slots and seed too. A frame rendered again therefore reads and writes the
  same halves of every pair as the first rendering did. Two exceptions: FSR restarts (U-2),
  and fog does not reproject for one frame after filtering or textured fog field
  injection (V-5). Where the unfinished render differs in kind from the next, the contract
  is narrower: an unfinished reset holds, so the
  next render resets too (F-1); and a stage that did not run in the unfinished render
  restarts on the next where that render released its targets (F-4), as do TAA and Crystal
  where that render rebuilt their context for a different TAA flag (F-5). Each view settles
  every stage's kept state once per render (`View::settle`): finished at the view's first
  `&mut self` method after `Renderer::finish_frame` committed that frame (each render holds
  its attempt's own flag, which `finish_frame` sets, so a view left out of later frames
  still settles its own as finished), unfinished when the view renders again first. A view
  method called between `render` and `finish_frame` leaves the render pending.
-  **Raised by.** Dropping an encoded frame; rendering a frame twice; omitting
  `finish_frame` ; `Renderer::compile` , whose every planning pass is a render of its views
  that is not finished and whose commands are never submitted. FSR does not run in a
  planning pass (U-2), so `compile` does not restart it.
- **Stays triggered while.** The game never finishes: camera motion is always zero and nothing accumulates.
-  **Source.** SGL3D's own (S3D-4; the History contract's "What a frame commits"). Code:
  `view/history.rs` (`Kept`, `StageHistory` ), `renderer/view.rs` (`View::settle`).
-  **Guard.** `an_unfinished_frame_restarts_nothing` ,
  `an_unfinished_cut_holds_until_a_frame_is_finished`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`),
  `kept_state_survives_an_unfinished_frame_and_ends_when_the_stage_skips_one`
  (`view/history.rs`), and the stages' own:
  `crystal_keeps_its_history_across_an_unfinished_frame` ,
  `velvet_keeps_its_history_across_an_unfinished_frame` ,
  `world_reflections_keep_their_history_across_an_unfinished_frame` ,
  `accumulated_visibility_survives_an_unfinished_frame` ,
  `the_shadow_mask_survives_an_unfinished_frame` ,
  `the_kept_result_survives_an_unfinished_frame` .
- **Status.** Rule.

#### F-4 A frame in which a stage did not run restarts it

-  **Rule.** When the view's last finished frame did not run a stage (the DiligentFX
  context, FSR, Velvet, world-space rays, ambient occlusion's temporal pass, the ray-traced
  shadows), the stage's kept state is none and it resets its history over the whole view; a
  reset in a frame the stage does not run needs nothing more, since after that frame is
  finished the stage keeps none. Accumulation resumes on the next frame. A frame that is not
  finished changes nothing kept, but a render in which a stage does not run releases some
  stages' GPU history at render, as a finished frame without them would, and those restart
  on the next frame although the render was not finished: the DiligentFX context (TAA and
  Crystal SSR) when the render ran neither TAA nor Crystal, and Crystal's histories alone
  when it ran TAA without Crystal (`renderer/prepare_view.rs`, `begin_view` ); Velvet and
  world-space rays when their method was off (`Reflections::resolve`). Whether or not they
  ran, the whole DiligentFX context, Crystal's histories with it, is rebuilt at any render,
  finished or not, whose TAA flag differs from the context's (F-5): after a finished frame
  with TAA and Crystal, an unfinished render with antialiasing off or SMAA and Crystal on
  rebuilds it, the retry with TAA on rebuilds it again, and Crystal restarts although it ran
  in both. Stages that keep their objects across a render without them continue from their
  kept run: ambient occlusion's temporal pass and the ray-traced shadows; FSR too, since
  `Fsr::settle` ends its kept state only after an unfinished render that ran it (U-2). This
  follows the stages' own rule that a method that does not run keeps no history; moving the
  release to settle time would add machinery for a frame that is already a hitch.
-  **Raised by.** A frame, finished or not, with a projection other than `perspective` 's
  infinite reversed-Z (TAA, Crystal SSR and FSR then do not run), diagnostics layers that
  disable TAA or FSR, a setting that switches the stage off for a frame.
- **Stays triggered while.** Nothing: it lasts one frame after each gap.
-  **Source.** DiligentFX (DFX-12), applied to the last finished frame; the FSR side is
  SGL3D's adaptation of AMD's reset guidance. Code: `view/history.rs` (`Kept::settle`,
  `StageHistory::begin` ), `view/post_fx.rs` (`PostFx::prepare`),
  `stages/antialiasing/fsr.rs` (`Fsr::prepare`).
-  **Guard.** `kept_state_survives_an_unfinished_frame_and_ends_when_the_stage_skips_one`
  (`view/history.rs`) guards the kept run; none guards which stages release their targets in
  an unfinished render.
- **Status.** Rule.

### Antialiasing context and jitter

#### F-5 The DiligentFX context follows the TAA flag

-  **Rule.** When `Effective::taa` changes, the view creates a new DiligentFX context, which
  starts without history; when neither TAA nor Crystal SSR runs it drops the context. A new
  context discards TAA's accumulation history, its previous depth and
  Crystal SSR's histories, and its first frame is unjittered (F-7). TAA and Crystal SSR ramp
  up from the next frame.
-  **Raised by.** The antialiasing setting, TAA taking over while FSR is chosen but not
  running or after an FSR failure, a non-`perspective` projection, the TAA diagnostics
  layer.
-  **Stays triggered while.** Nothing: it needs a setting or projection change. Turning TAA
  on or off also restarts Crystal SSR, whose inputs did not change.
-  **Source.** SGL3D's own (one context shared as in Hydrogent). Code:
  `renderer/prepare_view.rs` (`begin_view`), `view/post_fx.rs` (`PostFx::new`).
- **Guard.** None.
- **Status.** Rule.

#### F-6 Crystal SSR is released when Crystal is not the method

-  **Rule.** When a frame's screen-space method is not Crystal (SSR off, Velvet chosen, or a
  non-`perspective` projection), the DiligentFX context drops its SSR effect; the next
  Crystal frame starts a new effect with no history.
- **Raised by.** Settings, projection changes.
- **Stays triggered while.** Nothing: it needs a setting or projection change.
-  **Source.** SGL3D's own; a new effect resets as DFX-49 describes. Code:
  `renderer/prepare_view.rs` (`begin_view`), `view/post_fx.rs`
  (`PostFx::release_screen_space_reflections`).
- **Guard.** None.
- **Status.** Rule.

#### F-7 TAA withholds jitter on its reset frames

-  **Rule.** When the DiligentFX context resets its accumulation (F-1, F-4, F-5),
  `PostFx::prepare` returns zero jitter, so that frame rasterizes unjittered (TAA's mip bias
  of -0.5 still applies) and the camera history records zero jitter. FSR jitters every
  frame, reset or not. Jitter resumes on the next frame.
- **Raised by.** Any TAA reset.
- **Stays triggered while.** Nothing beyond the resets that cause it.
-  **Source.** Hydrogent `HnPostProcessTask::Prepare` , faithful. Code: `view/post_fx.rs`
  (`PostFx::prepare`), `renderer/prepare_view.rs` (`begin_view`).
- **Guard.** `taa_convergence` checks the first frame against unjittered point samples.
- **Status.** Rule.

#### F-8 Reset flags handed to FSR

-  **Rule.** FSR resets when the frame's history is invalid, when it did not run in the
  view's last finished frame, when a render that ran it was not finished (U-2), when the
  render size differs from that frame's, or when its context is new. FSR receives neither
  `rigid_objects_changed` nor `visibility_changed` . See U-1 to U-4 for what FSR does with
  the reset.
- **Raised by.** F-1 to F-4, a change of FSR quality.
- **Stays triggered while.** The game leaves frames unfinished (U-2).
- **Source.** AMD FSR integration guidance (reset on cuts). Code: `stages/antialiasing/fsr.rs` (`Fsr::prepare`, `Fsr::settle`).
- **Guard.** `upscaled_restarts` (`tests/sgl-3d/tests/scenario_fsr_upscaling.rs`).
- **Status.** Rule.

#### F-9 TAA's view-wide confidence re-arm signal

-  **Rule.** TAA's `rigid_object_motion` is the scene's rigid-change signal (M-9) or a
  changed visibility mask (F-10), held until the frame is finished: the changes of the frame
  that no motion vector describes and no footprint marks (M-23). TAA clamps history
  confidence at ten (at least 10% current weight, T-2) without discarding
  settled history. Camera motion comes from the surface vectors.
- **Raised by.** See M-9 and F-10.
- **Stays triggered while.** See M-9 and F-10.
-  **Source.** SGL3D's own. Code: `stages/antialiasing/mod.rs` (`Antialiasing::encode`),
  `view/post_fx.rs` (`PostFx::temporal_anti_aliasing`).
- **Guard.** As M-9 and F-10.
- **Status.** Rule.

### Scene signals handed to TAA

#### F-10 A changed visibility mask re-arms TAA across the view

-  **Rule.** When `FrameInput::visibility_mask` differs in any of its 32 bits from the last
  finished frame's and history is valid, `HistoryFrame::visibility_changed` is true and
  TAA's `rigid_object_motion` is raised for the whole view, whether or not any drawn
  material uses the switched bits. It stays true on every frame until a frame with the new
  mask is finished; a reset frame reports false. TAA caps confidence at ten
  (at least 10% current weight, T-2) while 3×3 clipping and depth disocclusion update changed pixels.
- **Raised by.** A game switching visibility groups: interior and exterior sets, toggled props, signs blinking by group.
-  **Stays triggered while.** The game changes a bit every frame or every few frames,
  including a bit no material uses: the whole view never reaches TAA's resting stability.
-  **Source.** SGL3D's own. Code: `view/history.rs` (`CameraHistory::begin`,
  `CameraHistory::finish` ), `stages/antialiasing/mod.rs` (`Antialiasing::encode`).
- **Guard.** `a_changed_visibility_mask_is_reported_until_a_frame_is_finished` (`view/history.rs`).
- **Status.** Rule.

#### F-11 A render-origin move translates history and resets nothing

-  **Rule.** When `Scene::move_origin` moves the origin by a non-zero vector,
  `CameraHistory::begin` translates the previous camera by the difference in double
  precision, and the scene translates each instance's pose and submitted pose together, so
  no history restarts and no motion is written beyond rounding (about the last half-float
  step of motion). Instance shader data and material parameters are not translated.
- **Raised by.** Streaming worlds that keep the origin near the camera.
-  **Stays triggered while.** Nothing. A game that anchors an effect in render-frame
  coordinates through instance shader data gets one frame of vertex-function motion on each
  move unless it sets the data again.
-  **Source.** SGL3D's own (as Filament keeps antialiasing history across origin snaps).
  Code: `view/history.rs` (`CameraFrame::translated`), `scene/origin.rs`
  (`Scene::move_origin`), `scene/instances.rs` (`Instances::move_origin`).
-  **Guard.** `a_moved_origin_reprojects_the_same_world_point` (`view/history.rs`);
  `a_move_translates_records_and_keeps_their_motion` ,
  `a_still_camera_sees_no_motion_across_a_move` (`scene/origin_tests.rs`);
  `a_render_origin_move_moves_no_surface` (`renderer/shader_tests.rs`);
  `moving_the_origin_during_a_pan_changes_nothing`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

### More than one view

#### F-12 A view's history follows its scene's frames

-  **Rule.** A `View` holds one camera history and a `Scene` one motion history. A frame's
  views all measure object motion from the scene's last finished frame. A view continues
  only when that frame rendered it; otherwise F-1 resets it. A planar reflector's reflected
  view is a view its consumer owns, rendered in the frames the consumer shows the reflector
  (the architecture's Frame, "Planar reflections") and held by the same rule; one whose
  consumer did not show the reflector in the last finished frame no longer exists. The scene
  records what a frame draws once, when `Renderer::render` begins its frame
  (`Scene::begin_frame`), and commits that record at `finish_frame` (F-13). Each render's
  attempt carries a flag that `finish_frame` sets, which the renderer and every view the
  frame rendered hold: a view settles its last render by that flag, so a view left out of
  the next finished frame still settles its own frame as finished and commits its
  statistics, frame-probe readback, culling pyramid, exposure, local shadow cache
  and directional shadow cascade cache. The
  frame's views are listed in one `Renderer::render` ; two renderers drawing one scene in
  the same frame is not a supported way to draw several views: the second renderer's
  `render` begins a new attempt of the scene, superseding the first's, so only the attempt
  begun last can be committed: called after both renders, the first renderer's
  `finish_frame` commits nothing and its views reset every frame; called after each render,
  both commit, the scene commits twice a frame and both renderers' views reset every frame.
  A listed view that draws a render texture no other rendered view shows is left out of the
  frame by the renderer ([architecture](../sgl3d/frame-stages.md), "Render textures")
  exactly as a view the game did not list: it begins no history, and resets when it next
  renders.
-  **Raised by.** A view rendered less often than its scene; a view shown again after being
  left out; an in-world screen coming back into a view after frames in which none showed it
  (its producer view resets, not the view that shows it); a planar reflector coming back
  into a view after frames in which that view did not show it (its reflected view, which was
  dropped, is made again and resets, not the view that shows it); a second renderer drawing
  the same scene in a frame (every view of the first resets, and of both when each renderer
  finishes before the next renders).
-  **Stays triggered while.** The view skips frames: it never accumulates. Two renderers
  draw one scene every frame: the first's views, or both's, never accumulate.
-  **Source.** Filament (per-view history, `FView::commitFrameHistory` ), Bevy and Godot
  (one-frame scene history: `PreviousGlobalTransform` , the per-instance previous
  transform). Code: `renderer/mod.rs` (`Renderer::render`, `Renderer::finish_frame` ),
  `renderer/view.rs` (`View::settle`, `View::begin_history` ), `scene/mod.rs`
  (`Scene::begin_frame`, `Scene::finish_frame` , `Scene::last_finished` ).
-  **Guard.** `views_match_their_solo_runs` , `a_view_that_skips_a_frame_restarts`
  (`tests/sgl-3d/tests/scenario_views.rs`); `finish_frame_of_another_scene_commits_nothing`
  , `a_view_used_between_render_and_finish_keeps_its_history` ,
  `a_view_left_out_of_a_frame_reads_back_its_own_finished_frame` (`renderer/view_tests.rs`);
  `a_producer_left_out_of_a_frame_restarts_when_it_returns`
  (`renderer/render_texture_tests.rs`) and `a_producer_no_view_shows_does_not_render`
  (`tests/sgl-3d/tests/scenario_render_textures.rs`) for the producer the renderer leaves
  out. `a_reflected_view_restarts_when_its_reflector_returns`
  (`renderer/planar_reflection_tests.rs`) for a reflected view.
- **Status.** Rule.

#### F-13 Commit takes what the frame drew

-  **Rule.** `render` records what the frame draws (`Scene::begin_frame`, which returns the
  frame's attempt id): each instance's pose, model, visibility and shader data, each
  deformation's slot and revision, each material's shader parameter block,
  registered shader input identities (M-8a), and the
  rigid-change signal's, the instance footprints' and static edits' marks up to it.
  `finish_frame` commits that record, and only for the attempt the scene last began and has
  not finished (`Scene::finish_frame(attempt)`); an instance added or a block created since
  the frame began commits nothing. An edit made after the frame's commands are submitted and
  before `finish_frame` belongs to the next frame: the next frame measures motion from what
  the finished frame drew, a deformation set since is written in it, and the footprints,
  rigid-change signal and static-edit bounds made since stay pending for it. Whether such an
  edit leaves a stand footprint is judged against what the next frame follows: the frame
  being finished as much as the last finished frame (M-23). An edit between `render` and the
  submission uploads through the queue before the frame's commands run, so it changes what
  the frame draws, and is not allowed.
- **Raised by.** A loop that renders and submits, updates the scene, then calls `finish_frame`: it loses nothing.
- **Stays triggered while.** Nothing: no history is rejected.
-  **Source.** SGL3D's own (S3D-4: the caller's `finish_frame` says the frame was
  submitted), recording at the frame's scene step as engines capture "previous" there:
  Wicked Engine 4323a33's `Scene::Update` (`wiScene.cpp:4711`), Bevy 9d12036's
  `PreviousGlobalTransform` (`crates/bevy_pbr/src/prepass/mod.rs`). Code: `scene/mod.rs`
  (`Scene::begin_frame`, `Scene::finish_frame` ), `scene/instances.rs`
  (`Instances::prepare_frame`, `Instances::finish_frame` ), `scene/deformation.rs`
  (`InstanceDeformation::finish`), `scene/materials/params.rs` (`ParamBlock::prepare_frame`,
  `ParamBlock::finish_frame` ), `scene/static_edits.rs` (`StaticEdits::begin_frame`,
  `StaticEdits::finish` ).
-  **Guard.** `edits_after_submission_belong_to_the_next_frame`
  (`tests/sgl-3d/tests/scenario_views.rs`); `a_frame_commits_what_it_drew` ,
  `an_unfinished_frame_commits_nothing` ,
  `an_edit_in_the_window_is_judged_against_the_frame_it_follows` (`scene/content_tests.rs`).
- **Status.** Rule.

#### F-17 A reflected view keeps no screen-space history

-  **Rule.** A planar reflector's reflected view (the architecture's Frame, "Planar
  reflections") runs without antialiasing, screen-space reflections, ambient occlusion,
  occlusion culling and motion blur, so it accumulates nothing in screen space and its
  picture is each frame's own: nothing of it is rejected or restored. It is not jittered.
  What it does keep is a view's: its camera history (F-1), from which its G-buffer writes
  motion nothing reads, its local-light shadow cache and, while the frame's fog runs, the
  fog's froxel history (V-2 to V-8), all of which restart with it. It restarts, as any view
  (F-1, F-2, F-12): with its consumer's `camera_cut` , which its frame input carries; when
  its picture's size changes, the reflector's bounds on screen, with their guard band
  (D-128), having crossed a step of an eighth of the level's full size or the consumer
  having been resized or the level changed; and when its consumer shows the reflector again
  after a finished frame in which it did not, since the reflected view was dropped with
  everything it held. Its fog's medium begins at the reflector's plane (#887): a froxel
  wholly behind the plane (its box's farthest corner behind it, `fog_froxel_behind` ) stores
  nothing and takes no history (V-6), and a froxel whose jittered sample lies behind it
  takes no medium at that sample but blends its history as any froxel does, so a froxel the
  plane crosses takes its share through the temporal blend, as at `Fog::start` . A froxel
  that crosses from wholly behind to in front, as the viewer or the reflector moves the
  plane through the reflected view's froxel grid, starts from that zero and fades its medium
  in over the blend (V-7), with no rejection; the slice filter spreads the medium across the
  plane's edge by up to three froxels of the slice, which at a shallow plane (water seen
  from low) smears where the medium begins by metres, as it does at `Fog::start` .
-  **Raised by.** Turning away from a mirror and back (a reflected view kept while its
  reflector is away renders nothing and restarts when it returns, F-12, whether it was kept
  or made again: kept, it releases its targets and shadow maps the first frame it is not
  shown, and its local-light shadow cache and fog history with them); walking toward or away
  from one (a crop step); crossing its plane; changing `Settings::planar_reflections` ; a
  camera cut; and, with fog, any motion of the viewer or the reflector, which moves the
  plane through the reflected view's froxel grid (the edge froxels re-converge over the
  blend).
-  **Stays triggered while.** The mirror's size on screen keeps crossing steps (walking
  toward or away from it): each restart redraws the local-light shadow cache's static
  layers, a cost, and, with fog, begins the froxel history again, so the fog seen in the
  mirror is that frame's unfiltered froxels until it accumulates (V-2). Without fog nothing
  visible: the picture itself has no history to lose.
-  **Source.** SGL3D's own; three.js r187 `ReflectorNode` and Wicked Engine 2ff1d9e render
  their planar reflections without temporal accumulation. Code: `renderer/reflected.rs`
  (`settings`, `keep` ), `renderer/frame.rs` , `view/reflected_camera.rs` (`crop`),
  `stages/fog.wgsl` (`inject`, `integrate` ), `shading/fog.wgsl` (`fog_in_medium`,
  `fog_froxel_behind` , `fog_medium_begins` ).
-  **Guard.** `a_reflection_is_fogged_once_along_its_path` ,
  `a_fog_volume_behind_the_mirror_does_not_fog_its_reflection` ,
  `a_reflection_takes_the_air_once_along_its_path`
  (`tests/sgl-3d/tests/scenario_planar_reflections.rs`) and
  `a_froxel_is_behind_the_plane_exactly_where_all_its_corners_are`
  (`shading/fog_plane_tests.rs`) for the fog; the fade of froxels the plane uncovers is
  V-7's, under its guard. `a_reflected_view_restarts_when_its_reflector_returns` ,
  `a_view_holds_a_reflected_view_only_while_it_shows_the_reflector` ,
  `a_reflector_that_returns_within_the_idle_period_makes_nothing` ,
  `a_reflector_away_past_the_idle_period_is_released`
  (`renderer/planar_reflection_tests.rs`); `a_reflector_out_of_view_has_no_reflected_view` ,
  `the_eye_crosses_the_plane` , `the_picture_follows_the_level_and_a_resize`
  (`tests/sgl-3d/tests/scenario_planar_reflections.rs`);
  `a_crop_holds_what_is_needed_in_eighths` ,
  `a_crop_holds_a_guard_band_within_the_image_and_fades_its_outer_half`
  (`view/reflected_camera.rs`).
- **Status.** Rule.

### Culling and targets

#### F-14 The occlusion pyramid is read only after a continuous frame

-  **Rule.** When the camera history has no previous camera (a reset), the last finished
  frame built no depth pyramid, the pyramid was recreated for a new render size, frustum
  culling is off, or there are no candidates, the cull stage chooses `BuildOnly`: its early
  phase tests the frustum alone, the late phase and late depth pass are skipped (since early
  occlusion cannot defer geometry), and the final pyramid is built once for the next frame.
  When a committed compatible pyramid and previous camera are available (`TwoPhase`), early
  culling tests occlusion against the previous pyramid and the late phase retests deferred
  geometry against this frame's depth. A committed disabled frame (`Off`) releases the pyramid
  texture and its camera bind group on `finish_frame` while keeping compiled pipelines ready;
  an abandoned disabled frame preserves the committed pyramid.
- **Raised by.** Resets, `Settings::occlusion_culling` toggles, resizes, empty scenes.
- **Stays triggered while.** Nothing visible.
- **Source.** Bevy's two-phase culling; `BuildOnly` skip and committed disable release are
  SGL3D's own. Code: `stages/cull.rs` (`Cull::plan_occlusion`, `Cull::encode_early`,
  `Cull::finish_frame`).
-  **Guard.** `an_object_that_comes_into_view_is_drawn_in_that_frame` ,
  `sections_behind_a_wall_are_culled_and_drawn_again_when_it_moves` ,
  `occlusion_plan_skips_late_on_restart_and_releases_pyramid_on_committed_disable`
  (`stages/cull/occlusion_tests.rs`);
  `an_abandoned_frame_reports_nothing_and_the_next_reports_its_own`
  (`stages/cull/tests.rs`).
- **Status.** Rule.

Scatter chunks count as candidates. Their early and late visibility follows the same
committed pyramid, reset and abandoned-frame rules as ordinary camera candidates.

#### F-15 The temporal masks are bound only in frames a writer marks them

-  **Rule.** A view's frame binds the reactive and transparency-and-composition masks (R8,
  render size) when TAA or FSR runs and a writer marks them in that frame for that view
  (`Effective::temporal_masks`, settled after prepare from the view's lists,
  `stages::transparent::writers` ): its view reaches a water medium (M-8d); its blended list holds a surface (M-11); its camera list
  holds a set of a material whose shading changes in this frame, or it shows a planar
  reflector's picture (M-16); it admits a particle box for transparent quads or draws glow,
  mist or heat (M-17a–c); it lists a blended
  sprite batch, a masked one that changed, or the footprint of one (M-21, M-22); or it lists
  an instance footprint (M-23), which it builds whenever TAA or FSR runs and the frame
  continues its history. Only a frame that binds them runs the temporal composition pass and
  TAA's resolve with them. An FSR frame that binds none names none to its dispatch, for
  which AMD's context binds its own 1×1 zero texture as both
  (`ffxFsr3UpscalerContextDispatch`: a null reactive or transparency-and-composition
  resource takes `INTERNAL_DEFAULT_REACTIVITY` ), so FSR upscales as with masks cleared and
  nothing drawn into them, and the frame makes no targets and runs no pass to clear them
  (#975). TAA applies marks to the current blend and stores their sign in
  history so the next frame can clear a departed mark even with no masks bound (T-7).
  The targets are made in the view's first frame that binds them and kept, unbound, while
  TAA or FSR runs at that render size: 2 bytes a render pixel, 1.8 MB at 1280×720 and 16.6
  MB at 3840×2160. They are released when neither runs or a resize replaces the targets. The
  masks keep no history: the first writer of each frame that binds them clears them. A TAA
  view's first frame, planned (`Renderer::compile`) or not, makes its resolve with the masks
  and without, and, for TAA and FSR alike, the footprints' programs, so no later frame
  creates a program as the masks come and go.
- **Raised by.** What the view's frame draws.
- **Stays triggered while.** Nothing: no history lives in the masks.
-  **Known limits.** The camera list is culled on the GPU, so a material whose shading
  changes counts in every view whose visibility mask enables it, in its frustum or not;
  glow batches, mist and heat count wherever the scene holds them, since the view
  does not cull them.
-  **Source.** AMD's FSR sample for formats and blends; when they are bound and kept is
  SGL3D's own (#877, and #975 for FSR, which bound them in every frame before). Code:
  `stages/transparent/mod.rs` (`writers`, `Transparent::encode` ), `renderer/effective.rs`
  (`temporal_masks`), `renderer/prepare_view.rs` (`begin_view`), `view/targets.rs`
  (`SharedTargets::set_temporal_masks`), `stages/antialiasing/fsr.rs` (`Fsr::dispatch`).
-  **Guard.** `a_game_shader_binds_the_masks_only_in_frames_its_shading_changes` ,
  `moving_normal_layers_bind_the_masks_and_still_ones_do_not` ,
  `a_blended_surface_binds_the_masks_only_while_the_view_draws_it`
  (`stages/transparent/writers_tests.rs`), each reading per frame whether it binds the
  masks, runs the temporal composition pass and holds the targets;
  `sprites_bind_the_masks_only_in_frames_they_mark` (`stages/transparent/sprites_tests.rs`);
  `a_screen_is_marked_in_the_frames_its_producer_draws_and_the_next`
  (`renderer/render_texture_tests.rs`);
  `a_view_holds_a_reflected_view_only_while_it_shows_the_reflector`
  (`renderer/planar_reflection_tests.rs`);
  `a_changed_instance_marks_where_it_stands_and_nothing_else`
  (`stages/transparent/footprints_tests.rs`), a TAA or FSR frame without a change binding
  none; `the_frame_wide_writers_bind_the_masks_only_where_they_draw`
  (`renderer/effective.rs`); `temporal_masks_are_kept_once_made_and_bound_per_frame`
  (`view/targets.rs`); `the_mask_targets_are_made_once_however_often_spawns_come_and_go` ,
  `a_compiled_level_whose_masks_come_and_go_creates_no_program` ,
  `a_compiled_level_whose_masks_follow_its_footprints_creates_no_program_as_they_come_and_go`
  (`renderer/compile_tests.rs`); `fsrs_masks_start_clear_each_frame_with_moving_surfaces`
  (`stages/transparent/composition_tests.rs`);
  `an_fsr_frame_nothing_marks_binds_no_masks_and_upscales_as_with_clear_ones` , which reads
  the masks FSR's jobs bind, the passes the GPU ran and the upscaled image beside that of
  clear masks, and `additive_effects_mark_fsr_reactivity_for_their_frame_only`
  (`stages/antialiasing/fsr/tests.rs`).
- **Status.** Rule.

#### F-16 Settings changes that restart history

-  **Rule.** A change of antialiasing choice, FSR quality, scene resolution or preset
  restarts every history (F-2); turning TAA on or off restarts TAA and Crystal SSR (F-5);
  leaving Crystal restarts Crystal SSR (F-6); `occlusion_culling` affects only the cull
  stage's early phase (F-14); turning world-space reflections on, or ray-traced shadows
  where hardware ray tracing is in effect, clears the camera cull's LOD selection and the
  blended list's, switching geometry to its base level with no history signal (M-13).
  Ray-traced shadow quality restarts nothing: it sets only how many filter passes the
  denoiser runs (S-8).
- **Raised by.** A settings menu.
- **Stays triggered while.** Nothing: each needs a setting change.
-  **Source.** SGL3D's own. Code: `renderer/view.rs` (`View::resize`),
  `renderer/prepare_view.rs` (`begin_view`), `stages/prepare.rs` (`Prepare::run_view`).
- **Guard.** As listed under F-2, F-5, F-6, F-14.
- **Status.** Rule.

### Stages without history

- Receiver pass: rebuilds the surface every frame it runs.
- Transmission copy and volume layers: made again every frame that needs them.
- Temporal masks: cleared by the first writer of every frame that binds them (F-15).
- Motion blur: keeps only the frame count for its noise.
- Sky: draws colour and motion from the frame's camera alone.
- Aerial volume: computed whole every frame it is in effect, so a cut, a resize, a new device or an
  unfinished frame needs nothing of it.

## Motion vectors

Geometry, the sky and blended receivers write unjittered motion into the G-buffer's motion
target: current minus previous UV (+y down) in RG, previous minus current view depth in B
and its validity in A. Motion is measured against the scene's motion history (each moving
instance's pose, deformation slot and shader data in the last finished frame, each
material's parameter block then) and each view's camera and time history. Where content
changes without a motion vector, the transparent stage writes the reactive and
transparency-and-composition masks instead. A continuously running game most often trips the
footprints of what it spawns, hides or swaps (M-23), the composition mark on materials whose
shading changes (M-16), and the per-pixel marks of blended surfaces and effects (M-11,
M-17a–c).

### Encoding

#### M-1 Motion is limited to two screens

-  **Rule.** When a point's previous clip position has w ≤ 0, or its motion's longer axis
  exceeds 2 screens in UV (`GBUFFER_MOTION_LIMIT` = 2), `gbuffer_encode_motion` replaces the
  motion with one 2 screens long along its direction (`(2, 0)` for a point straight behind
  the previous camera), so every consumer reprojects off screen and takes no history at that
  pixel. The next frame's motion is measured afresh.
- **Raised by.** Fast camera turns, points crossing behind the camera, teleports without `camera_cut`, time jumps through vertex functions.
- **Stays triggered while.** Nothing: it lasts one frame.
-  **Source.** Wicked Engine 4323a33 `visibility_velocityCS.hlsl` (positive previous w
  only); Wicked clamps to one screen, SGL3D to two. Code: `shading/gbuffer.wgsl`
  (`gbuffer_encode_motion`).
- **Guard.** `a_turn_past_the_view_moves_every_pixel_off_screen_along_the_turn` (`stages/opaque/tests.rs`).
- **Status.** Rule.

#### M-2 Depth motion and its validity

-  **Rule.** `gbuffer_encode_velocity` writes previous minus current view depth (clip w) in
  B and a positive alpha in A (`1 + payload`) only when the previous w is above 0 and the
  depth change is at most 65504 m; otherwise B is 0 and A is non-positive (`-payload`, encoded
  as `+0.0` for payload 0). When no HDR effect runs in the view (`FRAME_HDR_EFFECT_MASK` clear),
  payload is 0 so A is exact `1` (valid) or `0` (invalid); when an HDR effect runs, payload is
  the instance's 8-bit `effect_mask` (`0..=255`) or `256` for masked sprites (`D-247`), exact
  in binary16 across `-256..=257`. Every temporal consumer tests validity by sign (`motion.w > 0`).
  The sky always writes 0 and 0. Ambient occlusion rejects its history where A is `<= 0`;
  TAA's depth test then uses the camera reprojection alone. An orthographic camera gives B 0
  and positive A, and no consumer of depth motion runs with one.
- **Raised by.** Points behind the previous camera, the sky.
- **Stays triggered while.** On the sky, every frame, by design.
-  **Source.** NRD's 2.5D motion convention. Code: `shading/gbuffer.wgsl`
  (`gbuffer_encode_velocity`), `shading/sky/backdrop.wgsl` (`sky_motion`, `backdrop_fs` ,
  `backdrop_lighting_fs` , `backdrop_fused_fs` ).
- **Guard.** `temporal_visibility_accumulates_and_rejects_invalid_history` (`stages/opaque/ambient_occlusion/tests.rs`).
- **Status.** Rule.

#### M-20 Motion is unjittered

-  **Rule.** Every frame, geometry measures motion between `stable_view_projection` (this
  frame's unjittered view-projection) and `previous_view_projection` (the last finished
  frame's, unjittered); jitter is applied only to the raster position, as a clip-space
  offset of 2 × jitter × w. Consumers that reproject rasterized data re-apply jitter
  themselves (the DiligentFX previous camera, the cull pyramid). Reflection history is
  addressed without jitter, by the motion and by the reflection hit alike (R-8, R-20).
- **Raised by.** Every frame.
-  **Stays triggered while.** Nothing. The current and previous clip positions are evaluated
  in the same order (the view-projection times the pose-transformed position), so an
  unchanged camera and pose write exactly zero motion at any distance from the origin; until
  the 2026-11-18 audit's B-12 the previous one was
  `(previous view-projection × previous model) × position` , which wrote 1.9e-4 px of motion
  100 m sideways of the origin. Both reach the fragment as x, y and w, all the motion reads
  (`fragment_velocity`), so it encodes the values the vertex stage computed
  ([D-180](../decisions.md)). Subtract the two projected coordinates directly for
  motion within M-1's limit. Multiplying a projected coordinate back by clip w
  can leave a nonzero remainder even for identical positions.
  Motion goes through a precomposed projection-times-view while
  raster positions apply view then projection, so the raster position and the motion differ
  by rounding far from the origin.
-  **Source.** Diligent `TemporalAntiAliasing::GetJitteredProjMatrix` and AMD's FSR jitter
  documentation. Code: `stages/prepare.rs` (`Prepare::run_view`), `shading/vertex.wgsl`
  (`scene_raster_clip`), `shading/material_shader.wgsl` (`vertex`), `shading/geometry.wgsl`
  (`fragment_velocity`).
-  **Guard.** `motion_vectors_match_the_script` ,
  `a_still_scene_far_from_the_origin_writes_no_motion` ,
  `oblique_wall_writes_exactly_zero_motion_through_a_jitter_cycle` ,
  `jitter_is_sub_pixel_and_never_in_the_motion`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

#### M-3 A reset frame drops camera and time motion only

-  **Rule.** On a reset frame (F-1) the previous view-projection and previous time equal
  this frame's, so camera motion and the time term of vertex functions are zero, while
  instance pose, deformation, instance-data and parameter changes since the last finished
  frame still write motion. Every temporal consumer resets on that frame; motion blur skips
  it (M-15).
- **Raised by.** Resets.
- **Stays triggered while.** Nothing: it lasts one frame.
- **Source.** SGL3D's own. Code: `view/history.rs` (`CameraHistory::begin`).
- **Guard.** `a_camera_cut_frame_is_not_blurred` (`stages/motion_blur/tests.rs`).
- **Status.** Rule.

### Instances

#### M-4 Static instances write no motion

-  **Rule.** A `Mobility::Static` instance's record measures motion from its current pose,
  so it writes no object motion, even in the frame `set_instance` moves it; that move
  uncovers its old footprint with no motion vector, which the next frame marks with where it
  now stands (M-23).
- **Raised by.** Moving a static instance.
- **Stays triggered while.** The game moves a static instance every frame, which also marks its footprints every frame (M-23).
- **Source.** SGL3D's own. Code: `scene/instances.rs` (`Instance::previous_pose`).
- **Guard.** `static_instances_write_no_motion_and_moving_ones_measure_from_the_last_submitted_frame` (`scene/content_tests.rs`).
- **Status.** Rule.

An immutable scatter placement uses the same authored pose and placement data for both
evaluations. Its previous vertex uses the last submitted material inputs and the distance
scale from that view's last submitted eye, translated into the current render frame. Its
current vertex uses this frame's inputs and eye. On a history reset the previous eye is
the current eye. Camera motion, shader displacement and changing distance scale therefore
contribute directly to motion. A render-origin translation alone contributes none. Guard:
`scatter_motion_tracks_camera_fade_and_wind` and
`scatter_origin_and_retry_preserve_motion`.

#### M-5 A moving instance has no motion where its last pose does not apply

-  **Rule.** A moving instance measures motion from its pose in the last finished frame only
  when it was `visible` then and its model is the same; a new instance, one whose state
  names another model, one hidden in the last finished frame and one at a reused index write
  no object motion for that frame. Motion resumes the next frame.
- **Raised by.** Spawns, model swaps, showing a hidden instance.
- **Stays triggered while.** Nothing: it lasts one frame. Each of these also leaves footprints (M-23).
- **Source.** SGL3D's own. Code: `scene/instances.rs` (`Instance::previous_pose`, `Instances::finish_frame`).
-  **Guard.** `instance_motion_uses_last_submitted_model_after_abandoned_updates` ,
  `static_instances_write_no_motion_and_moving_ones_measure_from_the_last_submitted_frame` ,
  `reused_indices_show_no_earlier_geometry_record_or_motion` (`scene/content_tests.rs`).
- **Status.** Rule.

#### M-6 A moving instance not posed again stops moving

-  **Rule.** When a moving instance's pose changed in the last finished frame and
  `set_instance` is not called again before the next frame, `Instances::prepare_frame`
  rewrites its record with the previous pose equal to the current, so it writes no motion
  that frame.
- **Raised by.** Movers updated at a lower rate than the frame rate (motion alternates between a double step and zero, correct per frame).
- **Stays triggered while.** Nothing: it follows the game's updates.
- **Source.** SGL3D's own. Code: `scene/instances.rs` (`Instances::finish_frame`, `Instances::prepare_frame`).
- **Guard.** `static_instances_write_no_motion_and_moving_ones_measure_from_the_last_submitted_frame` (`scene/content_tests.rs`).
- **Status.** Rule.

#### M-7 Deformation motion only from a visible last frame

Material outline motion evaluates the welded extrusion at each position slot and pose,
projected by the corresponding unjittered camera. A held deformation reuses its
directions. A first or newly visible deformation uses current positions for both
evaluations. Camera resets follow M-3. No outline history advances separately from the
scene.

Resubmitting the same joint matrices and morph weights keeps the current
deformation and skips exchanging position slots.

-  **Rule.** A deforming instance's previous positions are the position slot it showed in
  the last finished frame only while it was `visible` then; in its first frame or after a
  hidden frame, previous positions equal current ones and deformation writes no motion that
  frame. Deformation never raises the rigid-change signal or leaves footprints (M-23).
- **Raised by.** Spawns, showing a hidden deforming instance.
- **Stays triggered while.** Nothing: it lasts one frame.
-  **Source.** SGL3D's own (two position slots). Code: `scene/deformation.rs`
  (`InstanceDeformation::prepare`, `InstanceDeformation::finish` ),
  `shading/vertex_pull.wgsl` (`scene_source_vertex`).
-  **Guard.** `position_only_morph_turns_ink_at_fixed_xy_and_joint_motion_adds_to_it`
  checks both slots, a discarded submission and a held pose in
  `scenario_material_outlines`. `a_moving_joint_writes_its_screen_displacement_as_motion`
  (`scene/deformation/tests.rs`) covers motion being written; the first-frame zero is
  unguarded. `a_deforming_models_rigid_mesh_is_written_once_into_each_slot`
  also checks that a held pose dispatches no deformation.
- **Status.** Rule.

#### M-8 Vertex-function motion and the parameter block's first frame

-  **Rule.** Passes that write motion evaluate the material's vertex function twice: at this
  frame and at the last finished frame's time, phase, parameter block, instance shader data
  and pose. An instance's shader data with no finished frame yet takes this frame's as
  previous (no motion). A parameter block that has been in no finished frame takes this
  frame's as previous, as an instance's shader data does, so a material that gains a shader,
  or changes it, which gives it a new block, writes no motion from its parameters in its
  first frame. The next frame measures from the block the first frame drew.
- **Raised by.** Adding a material with a game shader mid-session, or changing a material's shader.
- **Stays triggered while.** Nothing: the parameters' motion resumes in the block's second frame.
-  **Source.** Godot's motion-vector variant (`scene_forward_clustered.glsl`,
  `vertex_shader()` called twice). Code: `shading/material_shader.wgsl` (`vertex`,
  `material_vertex_context` ), `scene/materials/params.rs` (`ParamBlock::set`,
  `ParamBlock::finish_frame` ), `scene/instances.rs` (`Instance::shader_record`).
-  **Guard.** `a_material_that_gains_a_shader_writes_no_parameter_motion_in_its_first_frame`
  (`tests/sgl-3d/tests/scenario_views.rs`); `a_frame_commits_what_it_drew`
  (`scene/content_tests.rs`); `motion_follows_the_shaders_time_and_parameters`
  (`renderer/shader_tests.rs`).
- **Status.** Rule.

#### M-8a Registered vertex fields

- **Rule.** All views take the same scene input snapshot (F-12, F-13).
  A vertex reads the handle committed at finish, or the current one on
  each material's first use of that shader, even when another material has
  committed it. Rebinding retains the old handle without copying its data.
  Detaching its last committed material retires that snapshot, even if a
  new material has joined. Discarding an attempt preserves the committed
  snapshot. A notified overwrite of a committed field makes its old
  revision unavailable.
  Use current data only for each lost slot, retaining previous bindings for
  every intact slot. Mark only the affected material in temporal composition
  (M-16), including vacated bounds of displaced or masked meshes (M-23).
  Surface reads and vertex reads that
  can change more than position mark coverage when their handles change.
  A position-only swap also marks coverage if the surface reads displaced
  `position`, `view_depth`, `position_dx`, `position_dy` or `world_pixel_size`,
  including through helpers, or active triplanar detail samples the
  displaced world point. This dependency belongs to each material using
  the shader. Otherwise intact
  displacement needs motion alone. Treat uncertain outputs as shading
  changes. A finished replacement restores history. HDR effects read
  current inputs only.
- **Raised by.** Rewriting a field still needed for motion or changing a shading input.
- **Stays triggered while.** The game repeats those changes every frame.
- **Source.** SGL scene submission contract, as for M-8.
- **Guard.** `scenario_shader_resources`,
  `shader_displacement_marks_only_triplanar_users` and
  `a_new_material_does_not_pin_the_departed_materials_vertex_history`.
- **Status.** Rule.

#### M-8b Local water displacement

- **Rule.** A scene field keeps its simulation across cuts, missing views
  and resizes. Only a finished attempt consumes queued inputs and promotes
  its trial state. Retries replay from the same committed state. All views
  see the same surface paired with the previous finished surface (M-8a).
  An explicit reset discards queued steps, fractional time and impulses,
  restarts flat and invalidates prior displacement for that field alone
  until the next finish. Even a submitted reset leaves the finished state
  and surface intact until promotion. Clear retired storage before sparse
  reuse. A paused surface measures against itself.
- Caustics use this trial's slopes. They have no motion or temporal history.
  A projection written by an unfinished attempt cannot satisfy a later
  cache hit. A planning pass never publishes a projection.
- **Guard.** `scenario_water_field` checks depth and motion across two views,
  retries, pause, cuts, unfinished resets and two-field displacement.

#### M-8c Ocean displacement

- **Rule.** Only finish promotes the ocean instant and the primary
  footprint used to filter it. Motion compares against the last finished
  field, translated into the current render frame, even after a submitted
  retry, a plan, a probe capture or a quality change. Each pose uses its own
  footprint projected onto the horizontal rest plane. Time is explicit. Off is flat.
  Surface changes follow M-8a. Cuts reset view history only.
- **Guard.** `scenario_ocean` measures depth and motion across views,
  pauses, grazing incidence, origin shifts and abandoned attempts.
  `ocean_probe_before_a_frame_uses_requested_time_without_stealing_motion`
  compares captured heights with frame depth and motion.

#### M-8d Waterline crossings

- **Rule.** A change of wet coverage, side at the near plane,
  crossing direction, total internal reflection, or committed `WaterStyle` on
  an air-side water top marks composition 1 and
  maximum reactive weight, even on a surface-owning receiver (exception
  to M-11). Compare against the last finished classification and committed style. Only finish
  promotes the trial image and committed style. Planning and abandoned frames preserve the
  committed paths, style and TAA continuity, as does changing the reflection method.
  Cuts, target resizes and gaps between finished frames invalidate them.
  Leaving the basin's reach or detaching it restarts accumulation on the
  dry draw since no pass remains to mark departures. Only a finished dry
  frame releases the committed images. This departure alone never raises
  F-1's pending reset on a retry.
- **Guard.** `scenario_underwater_waterline` and the renderer waterline tests.

#### M-9 The scene's rigid-change signal

-  **Rule.** The scene raises `rigid_objects_changed` for a live change no motion vector
  describes that its footprints (M-23) cannot mark: one that would take the pending
  footprints past 1024 draws (`MAX_FOOTPRINT_DRAWS`, one for each marked mesh of each
  pending stand) or past 2²¹ triangles (`MAX_FOOTPRINT_TRIANGLES`); or a change of a live
  instance one of whose opaque or masked meshes has a material whose game shader displaces
  its vertices (`MaterialShader::displacement_bound` above 0) and is not marked in every
  frame (its shader reads no time and its normal layers stand still: M-16), whose footprint,
  drawn without the shader, would not lie where its triangles were drawn. The change then
  leaves no footprint (removing any prior pending stand for that instance). A finished frame
  clears what was raised before it rendered (`Scene::begin_frame` records the count raised,
  `Scene::finish_frame` commits it); what is raised after a frame began stays raised for the
  next. While it is raised, TAA's `rigid_object_motion` clamps the view's
  confidence at ten (at least 10% current weight, T-2). Past the cap,
  drawing every footprint would cost more than the frame it protects; a displaced mesh's
  footprint is not where it was drawn; and an in-place change has no motion of its own and
  its previous neighbourhood may already hold it, so neither the depth test nor any
  per-pixel rule can reliably detect it.
-  **Raised by.** Spawning, showing or swapping more than the cap allows before one frame (a
  level or a wide area streamed in or out at once, a game's first frame of a large scene);
  an edit of a material more visible instances draw with than the cap allows; any live
  change M-23 lists of an instance drawn with a displacing shader that reads no time.
-  **Stays triggered while.** The game makes such changes every frame or every few frames:
  the whole view never reaches TAA's resting stability.
-  **Source.** Filament's global rigid-object signal (`PostProcessManager.cpp` `taa` ,
  re-arm when objects moved), narrowed by SGL3D to changes without a motion vector
  (2026-11-18 history audit, B-1), to those its footprints cannot mark (#892), and to live
  stands ([D-157](../decisions.md)). Departures use their own bounded mask
  fallback for both resolves (D-217). Code: `scene/footprints.rs` (`Scene::footprint_stands`,
  `Scene::need` ), `scene/instances.rs` (`Instances::raise_view_wide`,
  `Scene::rigid_objects_changed` ), `stages/antialiasing/mod.rs` (`Antialiasing::encode`).
-  **Guard.** `past_the_cap_or_under_a_displacing_shader_a_change_rearms_the_view` ,
  `follow_up_edits_escalate_deduplicate_and_release_cap_on_removal`
  (`scene/footprints_tests.rs`);
  `rigid_object_motion_caps_reuse_without_discarding_history`
  (`tests/sgl-post-fx/tests/support/temporal_aa.rs`).
- **Status.** Rule.

#### M-13 LOD switches change geometry without a signal

-  **Rule.** The camera's GPU cull and the blended list choose each candidate's level every
  frame, the coarsest whose projected error is at most 0.5 px (`LOD_PIXELS`), with no
  hysteresis; a switch changes the triangles drawn while motion is measured on the new
  level, and raises neither the rigid-change signal nor a mask. While world-space
  reflections run or ray-traced shadows are in effect (`Effective::base_primary_geometry`),
  both use the base level only; a light taking or leaving a ray-traced shadow slot switches
  none.
-  **Raised by.** Camera distance or field-of-view changes, moving objects, toggling
  world-space reflections, ray-traced shadows or the hardware ray tracing they need.
-  **Stays triggered while.** An object or camera holds near a threshold distance and flips
  level every frame; the change is bounded to half a pixel of error.
-  **Source.** SGL3D's own error metric over Bevy's meshlet culling form. Code:
  `stages/cull.wgsl` (`cull_level`), `view/lod.rs` (`LodSelector`), `stages/prepare.rs`
  (`Prepare::run_view`), `view/effective.rs` (`Effective::base_primary_geometry`).
-  **Guard.** `gpu_lod_is_never_coarser_than_the_cpu_admits` (`stages/cull/tests.rs`) guards
  selection only; `portable_primary_lod_matches_world_reflection_geometry` and
  `hardware_primary_lod_matches_world_reflection_geometry`
  (`scene/rays/lod_receiver_tests.rs`) and
  `a_far_mesh_with_levels_of_detail_does_not_shadow_itself`
  (`stages/shadows/traced/tests/casters.rs`) guard which settings keep the base level.
- **Status.** Rule.

### Sky and views without motion

#### M-10 Sky motion is the camera's rotation and the panorama's turn

-  **Rule.** The sky writes the motion of its direction at infinity through both cameras
  (rotation only, camera translation ignored), encoded as M-1, with depth validity 0; where
  the current camera gives a direction no positive w (an orthographic camera) it writes zero
  motion. Where the frame and the last submitted frame both show a panorama
  (`Backdrop::Environment`), the previous direction is this frame's turned about +Y by the
  last frame's yaw less this frame's (`Frame::previous_backdrop_yaw`, from the camera
  history, F-1): the direction the same point of the panorama lay in, as an object's
  previous pose carries its vertices. After a reset (F-1), or where either frame's backdrop
  is a colour, nothing turns. Scope: every sky pixel.
- **Raised by.** Every frame; a game turning `Backdrop::Environment::yaw` adds the turn.
-  **Stays triggered while.** Nothing. A turning panorama is motion, as a turning camera is:
  TAA reprojects it (T-3). FSR and motion blur follow it.
-  **Known limits.** The turn is the f32 difference of the two yaws: a yaw the game lets
  grow without wrapping loses precision in the panorama's sampling and its motion alike.
-  **Source.** Diligent's `EnvMap.psh` `GetMotionVector` , Bevy's background motion vectors
  (`background_motion_vectors.wesl`) for the camera's rotation; neither turns its
  environment (Diligent's `g_EnvironmentRotation` , Bevy's `Skybox::rotation` ) in the
  motion, which is SGL3D's own (2026-11-18 history audit, O-11). Code:
  `shading/sky/backdrop.wgsl` (`sky_motion`); `view/history.rs`
  (`CameraHistory::set_backdrop`); `renderer/view.rs` (`View::begin_history`), with
  `view::backdrop_yaw` , which takes a procedural sky as yaw 0.
-  **Guard.** `a_turn_past_the_view_moves_every_pixel_off_screen_along_the_turn` ,
  `an_orthographic_camera_records_finite_motion` (`stages/opaque/tests.rs`);
  `motion_vectors_match_the_script`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`);
  `a_turning_backdrop_moves_the_sky` (`tests/sgl-3d/tests/scenario_history_taa.rs`): a still
  camera under a turning panorama, a camera turning with it, a cut, and a colour replaced by
  a panorama, against the script.
- **Status.** Rule.

#### M-10b A backdrop's brightness, colour or environment changes without motion or mask

- **Rule.** TAA compares the visible backdrop with the previous finished
  frame. Colour, map identity (including a map ending), brightness, the
  atmosphere, eye altitude and the lights above the atmosphere affect the
  sky independently of its motion. Include the resolved layer and its
  animation clock as in X-5, immediately, without waiting for the atlas.
  Layer animation has no motion of its own (guard: `sky_layer_temporal`). Reset pure-sky pixels (`f.near == sky`)
  immediately (T-2) without disturbing opaque silhouettes against the sky.
  Turning a panorama alone is motion (M-10). FSR uses
  its own luminance and shading change detection.
- **Raised by.** A game editing, fading or swapping the backdrop, or
  moving a sun.
- **Stays triggered while.** A visible source changes between frames.
- **Source.** `view::post_fx`, `shading/sky/backdrop.wgsl` and the
  sky-view inputs. Neither sky motion nor the two masks describe these edits.
- **Guard.** `a_backdrop_edit_is_visible_on_its_first_frame` and
  `a_moving_sun_updates_sky_without_resetting_opaque_detail` in
  `scenario_history_taa`.
- **Status.** Rule.

#### M-19 Probe captures and shadow views carry no motion

-  **Rule.** A probe-capture face's previous view-projection is its view-projection and its
  frame data's previous time is its own; shadow views have none. These views write no camera
  or time motion.
- **Raised by.** Probe captures and shadow passes.
- **Stays triggered while.** Nothing.
- **Source.** SGL3D's own. Code: `view/mod.rs` (`ViewData::probe_face`, `frame_uniform`).
- **Guard.** None.
- **Status.** Rule.

### Surfaces that write no motion of their own, and the masks they write

#### M-12 Receivers write their own motion

-  **Rule.** When the scene holds a blended receiver of screen-space reflections, a
  screen-space method, TAA, FSR, depth of field, motion blur or an HDR effect runs, and the camera's
  blended list holds receivers, the receiver pass draws them strictly nearer than the opaque
  depth and replaces the G-buffer's motion (RG, B and A, including the HDR effect mask payload
  when an HDR effect runs, replacing any opaque or masked-sprite payload) at their pixels with the
  receiver's unjittered motion; what is seen through a receiver then reprojects by the receiver.
  A transmitting planar receiver also runs this pass with screen-space tracing
  off. Its displaced vertices use the same last submitted shader inputs. The
  planar picture is rebuilt each frame and owns no history. Receding coverage
  restores the exposed surface's depth and motion on that frame.
- **Raised by.** Glass, water and other blended receivers.
- **Stays triggered while.** Nothing.
-  **Source.** HDRP's transparent depth prepass and motion vectors. Code:
  `stages/transparent/mod.rs` (`Transparent::encode_receivers`), `shading/geometry.wgsl`
  (`receiver_fs`).
- **Guard.** `a_receiver_writes_its_motion_and_the_surface_depth_not_the_opaque_depth` (`stages/transparent/receiver_tests.rs`).
- **Status.** Rule.

#### M-11 Blended surfaces write masks, not motion

-  **Rule.** Blended and transmissive surfaces that are not receivers write no depth and no
  motion, so their pixels reproject by the opaque surface behind. While the frame has the
  temporal masks, each non-receiver blended draw—and any receiver behind the nearest
  receiver at its pixel (`blended_surface_depth != i.clip.z`)—writes reactive = its own
  share capped at 0.9, where its own share is its coverage less what it transmits and, for a
  material that keeps its specular, 1 − (1 − that) × (1 − its mean split-sum reflectance);
  and transparency and composition = its coverage (its alpha when blended, the whole pixel
  when transmissive). A blended receiver that owns the surface at its pixel already wrote
  its own depth and unjittered motion in `receiver_fs` (M-12) and writes 0 to both masks
  (U-12). Transparency and composition accumulate as m × (1 − mask) + mask; reactivity as
  the same union in units of the cap, r + mask × (1 − r / 0.9), so a pixel's reactivity
  never exceeds 0.9 (U-10). The masks are cleared in each frame that binds them (F-15).
-  **Raised by.** Every non-receiver blended or transmissive surface drawn, moving or not,
  the opaque meshes of an instance its material override fades among them
  (`Scene::set_instance_material_override`), and any receiver drawn behind a nearer
  receiver.
-  **Stays triggered while.** The surface is on screen: a still non-receiver window is
  marked every frame. Native TAA reduces reuse in proportion to the marks
  (T-7) and rejects marked transport progressively over 0.01–0.10 px/frame
  (T-4). FSR follows U-10 and U-12.
-  **Source.** AMD FidelityFX SDK 1.1.4 FSR documentation (reactive mask: alpha for
  alpha-blended objects without their own motion, at most about 0.9) and sample
  (`translucencyps.hlsl`; the union, `fsrapirendermodule.cpp` ), Filament's blending;
  surface-owning receiver exemption per U-12. Code: `shading/geometry.wgsl`
  (`blended_color`, `blended_masked_fs` ), `shading/temporal_masks.wgsl`
  (`temporal_reactive`), `view/targets.rs` (`mask_targets`).
-  **Guard.** `blended_surfaces_leave_depth_and_motion_unchanged` ,
  `blended_surfaces_write_fsrs_masks` (`stages/transparent/blended_tests.rs`);
  `overlapping_reactive_writers_stay_within_amds_cap` ,
  `a_surface_owning_receiver_leaves_masks_clear_while_receivers_behind_it_mark_them`
  (`stages/transparent/composition_tests.rs`).
- **Status.** Rule.

#### M-16 Surfaces whose shading changes where they stand still are marked 1

-  **Rule.** In a frame whose view's camera list holds a set of an opaque or masked material
  whose shading changes in this frame (one whose shading may change where its geometry
  stands still: its normal layers move, it has a game shader, or it names a render texture),
  or that shows a planar reflector's picture, which so has the temporal masks (F-15), the
  transparent stage first clears the masks and then marks transparency and composition 1,
  leaving reactivity, over the camera's sets of the materials whose shading changes in this
  frame (`Scene::shading_changes`). This mark applies to opaque and masked
  surfaces. A blended planar receiver that owns the surface writes depth and
  motion and leaves both masks clear (U-12). A material's shading changes in a frame when: its normal
  layers move (`Material::record_moves`), every frame; its shader's module reads the frame's
  time or phase anywhere (`Shader::reads_time`, which covers the surface function and,
  through `custom` , what the vertex function passes it), every frame; or its shader
  parameter block differs from the last submitted frame's (`Material::parameters_changed`; a
  block that was in no finished frame has none and counts as unchanged, as an instance's
  data does, its users' footprints (M-23) covering the edit that gave the material its
  shader), or the shader data of an instance of a model drawn with it differs from that
  instance's in the last submitted frame (`Instances::shader_data_edited`), or its
  `material_surface` reads `sun_dir` or `sun_color` (`Shader::reads_sun`) and the view's
  resolved primary sun (`Frame::primary_sun`) differs in any bit from the view's last
  submitted frame's (`CameraHistory::set_primary_sun`), in that frame
  alone; a shading input changes (including vertex varyings) or a vertex input loses history (M-8a);
  or it names a render texture (`SurfaceMaterial::emission_render_texture`) whose
  picture may differ from the one its surfaces showed in the last finished frame
  (`RenderTextures::changed`): a render since that frame drew into the texture or
  `Scene::set_render_texture` replaced it, or the same held for that frame, whose consumers
  may have sampled the texture before its producer drew (feedback), so every frame while its
  producer renders and the frame after it stops, and never while the picture stands still.
  Never for having a shader alone; a write of the values already in effect is no change. An
  instance's data edit marks the material, so every instance drawn with it, not that
  instance alone. The sets are drawn at the opaque depth, tested equal, a masked material's
  cut-out texels discarded; but a masked material changed by an edit is drawn over its whole
  footprint at or in front of the opaque depth, its cut-out texels included, since the edit
  may have cut out texels that showed in the last submitted frame and the frame before
  marked nothing there. Scope: the material's pixels. Recovery: the frame after the change
  (TAA resumes harmonic accumulation under T-7).
-  **Raised by.** Water and scrolling normal layers; a game shader that reads `ctx.time` or
  `ctx.phase` ; a game editing a shader's parameters or an instance's shader data; a primary
  directional light change on a shader whose `material_surface` reads `ctx.sun_dir` or
  `ctx.sun_color` ; an
  in-world screen whose producer view renders; a mirror or water plane whose material names
  a planar reflector (`SurfaceMaterial::planar_reflector`), in the views and frames that
  show its picture (`FrameViews::mirrors`, the architecture's Frame, "Planar reflections"):
  the picture is the scene mirrored, which moves with the viewer and the scene while its
  surface's motion vectors stand still. A view that does not show the reflector (it is out
  of the frustum or the mask, the eye is behind its plane, or the level is `Off` ) does not
  mark it, and a scene's reflectors alone hold no view's masks.
-  **Stays triggered while.** Normal layers move or the shader reads the time (also where it
  reads it without changing what it draws: the test is of the module's code), or the game
  changes the parameters or instance data every frame, or a screen's producer renders every
  frame (also where the picture it draws does not change: the test is of the producer
  rendering, not of its texels), or a view shows a planar reflector's picture (also where
  nothing in the picture moves: the test is of the view showing it).
-  **Source.** AMD FidelityFX SDK 1.1.4 sample animated textures (`AnimatedTexture.hlsl`,
  transparency and composition 1) and FSR documentation (`super-resolution-upscaler.md` 131,
  192: the mask is for shading that motion vectors do not follow); the time test is Godot
  b130438's `is_animated()` reading of a material's code; the edit test and the footprint of
  an edited masked material are SGL3D's own, from the scene's history of parameter blocks
  and instance data; a render texture is AMD's animated texture, its change taken from the
  frames that drew it. Code: `scene/shaders.rs` (`Scene::shading_changes`,
  `ShadingChanges::of` ), `scene/render_textures.rs` (`RenderTextures::changed`),
  `scene/materials/params.rs` (`ParamBlock::changed`), `scene/instances.rs`
  (`Instances::shader_data_edited`), `stages/transparent/mod.rs`
  (`Transparent::encode_composition`), `view/pipelines/pass.rs`
  (`GeometryPass::TemporalComposition`), `shading/geometry.wgsl`
  (`temporal_composition_fs`), `view/targets.rs` (`composition_targets`).
-  **Guard.** `moving_opaque_surfaces_mark_fsrs_composition_mask` ,
  `a_material_set_moving_marks_fsrs_composition_mask` ,
  `a_shader_surface_marks_composition_only_in_frames_its_shading_changes` ,
  `primary_sun_changes_mark_only_reading_materials` ,
  `an_overridden_instance_follows_its_materials_shader_edits_and_is_marked_by_them` ,
  `a_shader_reading_the_time_marks_composition_every_frame`
  (`stages/transparent/composition_tests.rs`);
  `a_screen_counts_as_changing_while_its_picture_changes`
  (`scene/render_textures/tests.rs`),
  `a_screen_is_marked_in_the_frames_its_producer_draws_and_the_next`
  (`renderer/render_texture_tests.rs`);
  `a_reflectors_surface_is_marked_while_its_picture_shows` ,
  `a_view_holds_a_reflected_view_only_while_it_shows_the_reflector`
  (`renderer/planar_reflection_tests.rs`); `a_still_shader_surface_holds_taas_resting_bound`
  (`tests/sgl-3d/tests/scenario_history_masks.rs`);
  `a_dissolve_by_shader_parameters_at_rest_resolves_within_the_hold` ,
  `a_dissolve_by_instance_data_at_rest_resolves_within_the_hold`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

Scatter draws take the same changing-material composition marks as ordinary draws of their
materials. Immutable placement data and distance scale alone raise no permanent
composition mark. Guard: `scatter_composition_follows_material_changes`.

#### M-17a Heat distortion marks composition

-  **Rule.** While the frame has the temporal masks, heat distortion writes transparency and
  composition = its vertex weight where the weight is above 0, the heat lies in front of the
  opaque depth and its displacement is not zero, and writes nothing elsewhere (#971: such a
  fragment is discarded, so it neither marks the masks nor replaces an earlier plume's
  warp), accumulated as the blended draws accumulate theirs; it writes no reactivity. Its
  pixels keep the motion of the surface behind.
- **Raised by.** Heat distortion geometry with `Settings::heat_distortion` on.
- **Stays triggered while.** The heat geometry is on screen, every frame by design.
-  **Source.** AMD FidelityFX SDK 1.1.4 `super-resolution-upscaler.md` (transparency and
  composition for shading motion vectors do not follow). Code:
  `stages/transparent/heat.wgsl` (`fs_masked`).
- **Guard.** `heat_distortion_marks_the_composition_mask` (`stages/transparent/composition_tests.rs`).
- **Status.** Rule.

#### M-17b Particle coverage and glow reactivity

-  **Rule.** GPU particles write no primary depth or motion. Both blends mark
  reactive (capped at 0.9) and composition by final opacity, including profile
  or image (including the rotated atlas cell), lifetime opacity and soft intersection.
  Zero coverage leaves both masks alone. Only displaced reflector pictures
  receive particle depth at positive profile or image and lifetime opacity.
  Current and previous centres stay relative to the same simulation box, which
  moves with the origin. Steps continue independently of cuts, resizes and
  visibility. Only a finished step replaces both positions (F-13).
  Glow writes no primary depth or motion. Blended glow marks reactive by final
  opacity capped at 0.9 and transparency and composition by final opacity,
  including vertex alpha, profile, programmable coverage and soft intersection. It
  marks covered pixels every frame, including stationary ones. Zero coverage
  contributes nothing. Reprojection follows the underlying surface. Removing or
  moving a batch needs no additional rejection beyond the marked pixels of its
  preceding frames (T-7). Both blends use the common mask accumulation (M-11).
  While the frame has the temporal masks, additive glow writes reactive = max(r,
  g, b) × a, capped at 0.9, of its soft-faded radiance times the frame's exposure
  multiplier, and transparency and composition 0, accumulated as the blended draws
  accumulate theirs (M-11). The multiplier is the one the tone map and FSR apply: the fixed
  exposure's in a frame of fixed exposure; with automatic exposure, the one the last
  rendered frame adapted to, since this frame's is metered from the frame the glow is drawn
  onto (it differs by one frame's adaptation step, and in a view's first frame of automatic
  exposure it is 0, so that frame's glow marks nothing; that frame restarts history anyway).
- **Raised by.** Glow and particles (`Scene::update_effects`, `Scene::step_particle_pool`), unless the effects diagnostics layer is off.
-  **Stays triggered while.** Particles or glow are on screen each frame; a glow whose
  displayed light, brightest channel times alpha, reaches 0.9 marks its pixels at the cap.
-  **Source.** AMD FidelityFX SDK 1.1.4 sample `particlerender.hlsl` 249–254 (reactivity
  max(r, g, b) × alpha of its particle colour, at the sample's exposure of 1); FSR
  multiplies its input by the exposure before every comparison (`ffx_fsr2_common.h`
  `PrepareRgb` ); the 0.9 cap per AMD's documentation. Code: `stages/transparent/particles.wgsl` (sprite coverage), `shading/glow.wgsl`
  (`glow_soft_masked_fs`), `stages/transparent/effects.rs` (`Effects::depth_group`),
  `stages/exposure.rs` (`Exposure::view`).
-  **Guard.** `particles_mark_both_masks_by_coverage` and
  `particles_compaction_survives_planning_and_releases_its_buffers`
  (`renderer/compile_tests.rs`), `scenario_gpu_particles`,
  `blended_glow_marks_coverage_without_motion`,
  `a_moving_blended_ribbon_leaves_no_trail`,
  `glow_marks_reactivity_by_what_it_adds_to_the_displayed_frame`
  (`stages/transparent/composition_tests.rs`);
  `additive_effects_mark_fsr_reactivity_for_their_frame_only`
  (`stages/antialiasing/fsr/tests.rs`).
- **Status.** Rule.

#### M-17c Mist marks composition by alpha

-  **Rule.** While the frame has the temporal masks, ground mist writes reactive 0 and
  transparency and composition = its alpha, accumulated as the blended draws accumulate
  theirs.
- **Raised by.** Mist positions (`Scene::update_mist`) in a frame with atmosphere.
- **Stays triggered while.** The mist is on screen, every frame by design.
-  **Source.** AMD FidelityFX SDK 1.1.4 sample `translucencyps.hlsl` (translucent
  materials). Code: `stages/transparent/mist.wgsl` (`mist_masked_fs`).
- **Guard.** None.
- **Status.** Rule.

#### M-21 Masked sprites write depth and the camera's motion, and mark what changed

-  **Rule.** A masked sprite batch's sprites (`SpriteBlend::Masked`) write the opaque depth
  and the G-buffer's motion at Frame item 7, before the receiver pass, Crystal SSR
  and TAA read them (encoding `MOTION_MASKED_SPRITE_PAYLOAD = 256` in `MOTION.a` while
  `FRAME_HDR_EFFECT_MASK` is set, preserving the `> 0` validity sign, so HDR effects return
  zero normal and mask unless a nearer blended receiver overwrites the pixel; `D-247`). Their motion is the camera's reprojection of the point a sprite covers
  this frame (the corner placed with this frame's facing and sizing, by the last submitted
  frame's unjittered view-projection): exact for a still sprite sized in metres while the
  view only translates; off by the facing's turn while the view rotates, and for a sprite
  kept on screen (`SpriteSizing::Fixed`) by its scaling with view depth while the view moves
  along it, both sub-pixel at a walking camera's speed, which TAA's rectification absorbs;
  velocity facing only places corners. Retain the old velocity stream and stretch
  for previous and departed masked footprints. Motion never integrates sprite
  velocity. While the frame has the temporal masks, a batch whose look or sprites changed since the last submitted
  frame, or that no submitted frame drew, marks transparency and composition 1, leaving
  reactivity, over its sprites where they pass the cutoff; and a masked batch whose sprites
  changed marks it over the whole quads of the last submitted frame's sprites where they
  meet the view, cut-out texels included, at or in front of the opaque depth, whether or not
  it draws now (cleared, or moved out of view). The batch keeps those sprites for it: an
  edit writes a buffer neither the last submitted frame nor a frame rendered and not yet
  finished drew. An unchanged batch marks nothing and accumulates as opaque geometry does.
  Removing a masked batch a submitted or rendered frame drew with sprites, or changing its
  look (its facing, sizing, cutoff or image may move or cut out what it showed), marks the
  whole quads it drew under its old look the same way (`Sprites::departed`: the scene keeps
  their own placement buffers across all later edits and removals, shifting their
  records and bounds with the render origin, until a
  frame begun after the edit is finished, then frees them), and raises nothing view-wide.
  Scope: the batch's pixels, this frame's and the last's. Recovery: the frame after the
  batch stops changing, TAA clears the vacated pixels on the next frame (T-7).
-  **Raised by.** A game moving, adding, removing, clearing or animating (a flipbook's
  `region` ) masked sprites; restyling or removing a masked batch.
-  **Stays triggered while.** The game calls `Scene::set_sprites` with different sprites
  every frame (identical sprites change nothing), or `set_sprite_batch` with a different
  look every frame (a dissolve by cutoff marks the batch's pixels each frame).
-  **Source.** Godot b130438 billboards measure motion with this frame's billboard
  placement; AMD FidelityFX SDK 1.1.4 sample animated textures (transparency and composition
  1 for shading motion vectors do not follow) and the footprint of an edited masked material
  (M-16). Code: `stages/transparent/sprites.rs` (`Sprites::encode_depth`,
  `Sprites::encode_masked` ), `stages/transparent/sprites.wgsl` , `view/sprites.rs`
  (`SpriteList::footprints`), `scene/sprites.rs` (`Batch::changed`, `Batch::previous` ,
  `Batch::writable` , `Scene::set_sprite_batch` , `Scene::remove_sprite_batch` ).
-  **Guard.** `a_masked_sprite_writes_the_motion_of_its_own_point` ,
  `sprites_mark_the_temporal_masks_as_they_change` ,
  `a_changed_masked_batch_marks_where_its_sprites_stood` ,
  `velocity_restyle_keeps_old_masked_footprints_and_rejects_overflow`,
  `departed_masked_quads_follow_the_origin_even_after_removal`,
  `an_edit_before_finish_frame_keeps_what_the_frame_drew_for_the_marks` ,
  `removing_or_restyling_a_masked_batch_marks_what_it_drew_and_nothing_else`
  (`stages/transparent/sprites_tests.rs`);
  `a_moving_sprite_shows_itself_and_leaves_no_ghost` ,
  `removing_a_masked_batch_keeps_the_rest_of_the_views_history`
  (`tests/sgl-3d/tests/scenario_sprites.rs`).
- **Status.** Rule.

#### M-22 Blended sprites write masks, not motion

-  **Rule.** Blended and additive sprites write no depth or motion. Their
  pixels reproject by what lies behind them. Alpha includes the texture,
  tint and soft fade. While the frame has the temporal masks, each
  writes reactive = its alpha, capped at 0.9, and transparency and composition = its alpha,
  accumulated as the blended draws accumulate theirs (M-11). Moving, removing or restyling a
  blended batch needs nothing more: every frame that drew a pixel of it marked that pixel,
  reducing TAA's confidence there so vacated pixels clear on departure (T-7).
- **Raised by.** Every blended sprite drawn, moving or not.
- **Stays triggered while.** The sprite is on screen, every frame by design.
-  **Source.** As M-11 (AMD FidelityFX SDK 1.1.4: alpha as reactivity for alpha-blended
  objects, the translucent sample's alpha as transparency and composition). Code:
  `stages/transparent/sprites.wgsl` (`sprite_blended_masked_fs`).
-  **Guard.** `sprites_mark_the_temporal_masks_as_they_change` and
  `soft_sprite_masks_use_final_coverage`
  (`stages/transparent/sprites_tests.rs`);
  `a_moving_sprite_shows_itself_and_leaves_no_ghost`
  (`tests/sgl-3d/tests/scenario_sprites.rs`).
- **Status.** Rule.

#### M-23 Changed instances mark live and vacated coverage

Enabling, disabling or changing material ink or its width marks the affected meshes’
live and vacated projected bounds, padded by each recorded outline’s maximum output-
pixel reach converted to the mask’s resolution. A model replacement, visibility change,
removal or transition to or from blended drawing preserves the previous coverage’s
reach. Resolve live bounds from the pose and deformation of each frame attempt.
Coincident submitted and live rim bounds with the same reach and group count once.
These marks use the existing depth test, overflow policy and finished-frame
retirement. Repeating identical values marks nothing. Outline-only edits do not
invalidate shadow caches.

-  **Rule.** A change of a live visible instance that no motion vector describes leaves a
  stand footprint ([D-157](../decisions.md)): an instance added visible, shown, given another
  model, a static instance moved, a moving one moved where its last submitted pose does not
  apply (M-5), the geometry of a model it shows replaced (`Scene::set_model`), an edit of a
  material its model draws with that changes what is drawn
  (`SurfaceMaterial::draws_other_geometry`), or its material override set, changed or
  cleared (`Scene::set_instance_material_override`), which changes its shading at identical
  depth (hit flashes, equal-luminance hue swaps, patterned tint edits) or returns its opaque
  meshes to opaque depth when a fade ends. Hiding or removing a visible instance and replacing its model with
  empty geometry also mark the vacated opaque and masked bounds (D-217).
  Changes to a material's base RGB, emission, unlit mode or effective
  wetness or micro-detail mark the same bounds for opaque and masked meshes
  that drew with that material (D-218). Zero level or strength counts as
  off. Plain unlit surfaces use only wet darkening. A solid metal without
  a metallic map ignores wetness.
  Changing the effective packed toon response, including enabling or disabling it,
  marks the submitted opaque and masked mesh bounds that used that material. An
  equivalent write marks nothing. A toon-only change alters no coverage, caster
  geometry or dynamic GI transport.
  These changes can occur without a depth or motion change. A repeated
  write of the same values marks nothing.
  Publishing a live reflection cube can also replace a receiver's light at
  unchanged depth. Mark its influence box once on publication, using the
  same depth-tested projection and retirement as a changed mesh. Capturing
  individual faces leaves the displayed cube and its history intact. The
  browser smoke test checks the last published colour under each refresh pace.
  Sample bounds and visibility groups with the submitted and in-flight poses,
  so an intervening material, model or deformation edit cannot redirect an old
  footprint. Keep the vacated mesh bounds, transform and group until a frame
  begun after the change finishes. In temporal composition, mark the outward
  rounded stable projection at its nearest reversed depth where it passes
  the opaque depth test, with composition 1 and maximum reactive weight.
  Keep up to 1024 such marks per frame window. On overflow one full-view
  mark invalidates both masks, including for FSR which does not read M-9. Faded meshes
  mark themselves as blended surfaces (M-11). Every view whose antialiasing
  reads the masks (TAA or FSR) and whose frame continues its history lists the pending
  stands, which gives its frame the masks (F-15), and draws them in the transparent stage's
  temporal composition pass, beside M-16's marks (a frame that restarts the view's history,
  F-1, draws none), marking transparency and composition 1 and leaving reactivity: each
  changed live instance's opaque and masked meshes as this frame draws them, from its
  existing object record in `scene_group` , with no depth test, since the camera's cull may
  draw a coarser level whose surface lies on either side of the base level's. Drawn at the
  base level of detail, which a drawn level differs from by at most half a pixel (M-13),
  both faces, cut-out texels included, culled to the view's clip volume and to the
  visibility groups its mask enables, without the material's vertex function. Blended and
  transmissive meshes leave none (M-11), nor does a mesh whose material is marked in every
  frame it is drawn (M-16). An override edit marks its own instance alone (unlike M-16's
  material-wide mark). A change that would take the pending footprints past 1024 draws or
  2²¹ triangles, or of a live instance drawn with a shader that displaces its vertices and
  is not marked every frame, leaves none and raises the view-wide signal instead (M-9). Each
  stand is kept once per frame window and retired when a frame begun after the edit is
  finished. Scope: the live or vacated pixels and TAA's 3x3 neighbourhood
  of them. TAA clears marked pixels and resumes harmonic accumulation after the mark (T-7); FSR
  removes its locks and tightens its box there in that frame (U-26, U-45).
-  **Raised by.** Spawns, showings, hidings, removals, model swaps, moving a static instance, geometry
  replacement, drawing-changing material edits, and material override edits (hit flashes,
  team colours, fade ends).
-  **Stays triggered while.** The game changes the same live instance every frame: its
  pixels stay at full strength while the rest of the view rests.
-  **Known limits.** Where an instance stands is marked whatever lies in front of it, so one
  that appears behind a surface marks that surface's pixels it projects to. A vacated
  mesh marks the whole projected rectangle, including holes and gaps, but
  skips pixels in front of its nearest depth. Moving opaque surfaces
  reproject by motion and depth (T-3). FSR3 reads the mask undilated (U-45).
-  **Source.** Live stands ([D-157](../decisions.md)) and submitted bounds
  for departures and material changes (D-217, D-218).
  AMD FidelityFX SDK 1.1.4
  `super-resolution-upscaler.md` 131 and 192–194 (transparency and composition mask for
  content motion vectors do not describe). Code: `scene/footprints.rs` (`Footprints`,
  `Scene::footprint_stands` , `Scene::footprint_model_stands` ), `scene/instances.rs`
  (`Scene::add_instance`, `Scene::set_instance` , `Scene::set_instance_material_override` ),
  `scene/models.rs` (`Scene::set_model`), `scene/materials/edits.rs`
  (`Scene::set_material`), `view/footprints.rs` (`FootprintList::build`),
  `stages/transparent/footprints.rs` , `stages/transparent/footprints.wgsl` .
-  **Guard.** `ink_edits_keep_vacated_reach_through_a_discarded_frame`
  in `scenario_material_outlines` checks local rim coverage and retirement.
  `a_changed_instance_marks_where_it_stands_and_nothing_else` ,
  `a_departure_marks_both_masks_except_in_front_of_the_card` ,
  `departures_use_submitted_geometry_after_intervening_edits` ,
  `departure_overflow_marks_one_fsr_frame` ,
  `stationary_wetness_edits_clear_subpixel_colour` (`scenario_specular_aa.rs`),
  `colour_changes_mark_only_the_affected_mesh` ,
  `changing_alpha_tracking_spares_opaque_siblings_in_fsr` ,
  `an_override_edit_marks_its_instance_and_a_fade_marks_its_coverage` ,
  `footprints_follow_depth_cut_outs_and_deformation_where_instances_stand`
  (`stages/transparent/footprints_tests.rs`);
  `taa_extinguished_strips` and `fsr_quality_extinguished_strips`
  (`scenario_temporal_accuracy.rs`),
  `an_override_edit_marks_where_its_instance_stands_and_updates_casters`
  (`scene/material_override_tests.rs`);
  `footprints_track_stands_until_a_frame_is_finished_and_ignore_unchanged_poses` ,
  `static_departure_follows_the_last_completed_frame` ,
  `footprints_leave_moves_with_motion_to_the_pixels` ,
  `material_edits_that_change_what_is_drawn_leave_footprints_until_a_frame_is_finished` ,
  `past_the_cap_or_under_a_displacing_shader_a_change_rearms_the_view` ,
  `an_instance_needing_no_footprint_is_marked_once_an_edit_makes_it_need_one`
  (`scene/footprints_tests.rs`); `a_frame_commits_what_it_drew` ,
  `an_unfinished_frame_commits_nothing` ,
  `an_edit_in_the_window_is_judged_against_the_frame_it_follows` (`scene/content_tests.rs`);
  `a_changed_instance_keeps_the_rest_of_the_views_history`
  (`tests/sgl-3d/tests/scenario_history_masks.rs`);
  `appearance_and_departure_at_rest_resolve_within_the_hold` ,
  `a_static_instance_moved_at_rest_resolves_within_the_hold` ,
  `a_model_swap_at_rest_resolves_within_the_hold` ,
  `material_edits_at_rest_resolve_within_the_hold` ,
  `material_override_flash_and_tint_resolve_at_rest`
  (`tests/sgl-3d/tests/scenario_temporal_antialiasing.rs`).
- **Status.** Rule.

Adding or removing a scatter batch, or changing a material in a way that changes its
covered or shaded surfaces, marks the affected conservative chunk bounds and visibility
groups. Retain vacated bounds independently of released placement storage until a frame
begun after the edit finishes. The existing bounds budget and overflow behavior apply.
Guard: `scatter_departures_survive_submission_edits` and `scatter_rebased_edits_share_footprints`.

### Consumers' own thresholds

#### M-15 Motion blur's thresholds

-  **Rule.** Motion blur does not run on a reset frame (its moving instances' motion reaches
  back past the reset) or without a positive shutter; it copies a tile whose neighbourhood's
  largest blur is under 1 px, averages along the pixel's own motion where every blur in the
  neighbourhood lies within 1 px of the longest or its negation (its tile spread, which
  bounds the difference of lengths and of directions, a blur and its negation alike), and
  clamps each blur vector to 64 px (2 tiles). Its weighted filter compares depths relative
  to the nearer one (D-126).
- **Raised by.** Resets, slow or uniform motion.
- **Stays triggered while.** Nothing.
-  **Source.** Wicked Engine 4323a33 `motionblurCS.hlsl` (early-exit and cheap variants),
  clamp after McGuire et al. 2012, relative depth after Guertin et al. 2014; the reset skip
  and the spread are SGL3D's own (D-126). Code: `stages/motion_blur.rs`
  (`MotionBlur::encode`), `stages/motion_blur.wgsl` (`motionblur`),
  `shading/motion_tiles.wgsl` (`motion_tile_merge`).
-  **Guard.** `a_moving_square_blurs_over_the_shutters_share_of_its_motion` ,
  `a_static_frame_is_unchanged_by_motion_blur` , `a_camera_cut_frame_is_not_blurred` ,
  `crossing_blurs_take_the_weighted_filter` ,
  `tile_spread_bounds_every_velocity_in_the_neighbourhood` ,
  `soft_depth_comparison_is_relative_to_depth` (`stages/motion_blur/tests.rs`).
- **Status.** Rule.

#### M-18 The effects' depth, motion and far plane

- **Rule.** TAA and Crystal SSR read the frame's own targets, converted by no pass: the
  surface's infinite reversed-Z depth, whose sky is exactly 0, under the camera as it
  rasterized, and the G-buffer's motion, its RG made NDC by each effect's `motion_scale`
  (2, −2), depth motion and validity sign (`> 0` valid, `<= 0` invalid; M-2, `D-247`) as they are (`sgl-post-fx` PROVENANCE DFX-70, DFX-71).
  The previous depth is the depth the last finished frame drew, its surface's where its
  receivers drew one: where the DiligentFX context runs, the view holds two of each depth and
  a finished frame's change places with the next frame's (`SharedTargets::begin_depth`), so
  none is copied. A frame rendered again, or planned, draws over its own last try. A reset
  clears the previous depth to the far plane. Surfaces at and beyond 10 000 m (`FAR_PLANE`)
  are background to Crystal SSR alone, at any near plane, in this frame's depth and the
  last's. Only a frame Crystal SSR runs in holds and packs one more input, the traced lobe's
  normal with its perceptual roughness in alpha, at binary16 and negative where the method
  traces nothing: the sky, an unlit surface, a planar reflector's (R-6).
- **Raised by.** Every TAA or Crystal frame; scenery beyond 10 km.
- **Stays triggered while.** Scenery beyond 10 km is on screen: Crystal SSR neither traces nor
  reflects it. TAA treats it as any surface.
- **Source.** SGL3D's adapter; the previous depth as Hydrogent swaps its two depth buffers; the
  far plane per `sgl-post-fx` PROVENANCE DFX-33. Code: `view/targets.rs`
  (`SharedTargets::begin_depth`, `finish_depth`), `view/post_fx.rs` (`PostFx::begin`),
  `view/post_fx/traced_inputs.wgsl`.
- **Guard.** `the_previous_depth_is_the_one_the_last_finished_frame_drew`,
  `only_a_frame_crystal_ssr_runs_in_holds_its_inputs`,
  `the_packed_lobe_is_untraced_where_crystal_must_not_trace` (`view/post_fx/tests.rs`);
  `reflects_a_distant_emitter_up_to_the_far_plane_whatever_the_near_plane`
  (`tests/sgl-3d/tests/screen_space_reflections.rs`);
  `whole_pixel_tracks_cross_parities_and_stop_at_the_viewport`
  (`tests/sgl-post-fx/tests/support/temporal_aa.rs`),
  `motion_in_uv_with_its_scale_reflects_as_in_ndc` (`sgl-post-fx/src/ssr_intersection_tests.rs`).
- **Status.** Rule.
