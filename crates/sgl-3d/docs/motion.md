# Character motion

A `CharacterAnimator` owns one biped's pose, locomotion source, action
playback, transition history and contacts. Games supply input, collision
resolution and character-specific layers. Use the same actor through
turns, posture changes, jumps and landings. Run its simulation at 60 Hz
on native or WebAssembly.

For a new rig, follow the [character recipe](character-recipe.md) to
measure the feet, prepare motion, train in-betweens and test recovery.

## Player and NPC controls

Use the [training recipe](character-recipe.md#generate-motion-instead-of-searching)
and [runnable example](../../../examples/sgl-3d/examples/generated_biped.rs).
Keep one loaded model per compatible rig and one controller per actor.

```rust
let model = biped::Model::from_bytes(package)?;
let mut player = biped::Controller::new(&model, &rig, spawn)?;
// Once per 60 Hz tick. Trigger buttons on press.
player.move_towards(direction, speed);
player.set_crouch(held);
if jump_pressed { player.jump()?; }
if punch_pressed { player.perform("punch")?; }
let step = player.tick(&rig, &terrain)?;
let pose = player.pose();
```

Directions are world XZ, speed is m/s. Use `face(Some(yaw))` to strafe and
`face(None)` to turn with travel. `pivot()` requests a half-turn. `steps(n)`
plans a series, released at double support on changed input. The newest tap
wins. A tap stays buffered for 280 ms, or 1.25 s when leaving a step sequence.
A named move with an exit can yield once past it and grounded. A jump can
yield during supported recovery. The controller uses actual resolved
momentum. Call `reset(spawn)` after teleporting and resend held inputs.
Use `busy()` for queued or playing moves and `step.source` for impact events.
Planning allocates on entry. Ordinary warmed gait ticks reuse scratch.

Implement `biped::Terrain` for ground height, walkable footprints, path height
and collision-constrained travel in `guide`. Use `()` on a flat test floor.
Gait and steps use path height. Named actions retain XYZ travel through
`guide`, so resolve their height there for uneven ground.
Use `perform_at(name, Some(root))` for a world target inside a trained warp
window. The game owns collision sweeps, speed limits, equipment and combat rules.
Keep two completed roots and poses to interpolate for rendering.

### Character layers and held equipment

- `set_layers(NaturalLayers { .. })` controls shoulder counter-swing, arm
  smoothing, balance, gaze and stair anticipation. All start enabled.
  `set_idle(&rig, Some(clip_index))?` adds breathing and posture changes from
  the character's idle relative to its first frame. Omit for a rig without one.
- Feed `set_gesture(Some(planner.sample(goals, seed, phase)))` each tick
  while reaching. Clear with `None`. Standstill shifts wait for both feet.
- Call `equip(Some(Equipment::new(hand, wrist_from_item, below, radius)))`
  on equip and `equip(None)` on removal. Mount the mesh on the same wrist.
  Supply the item's rest rotation relative to that wrist, +Y along the shaft,
  length below the wrist and radius in metres. Set `pitch` for an angled
  carry, `clearance` for wider clothes, `inset` for a recessed grip and
  `support` for an optional second grip offset from the wrist in item axes.
  The solve respects arm reach, follows the torso and angles the lower end
  clear of the leg. If a second grip cannot be reached safely, the primary
  hand keeps the item and `Carry::solve` returns `false`. The solver uses
  a shaft and leg segments as collision proxies. Check the actual mesh
  including free-hand overlap, blade tips and interpolated poses.
- For custom inputs, special casts or cameras use the components directly.
  `ActionBuffer`, `Crouch` and `Handoff::finish` handle controls and exits.
  Apply `NaturalMotion` and `IdleOffset` before grounding, use `StairClearance`
  on floor probes, then stabilize the head and call `Carry::solve` after
  contact and before springs. Reset histories on cuts. Select grip and
  detail samples by `MotionSource::Action.frame`, including warm starts.
  A masked action can use `actions.sample(name,phase,context)?` and
  `sample.apply_details(&mut overlay)` without replacing a full-body plan.

## Generated locomotion

Prepare a [biped package](character-recipe.md#generate-motion-instead-of-searching)
once per compatible skeleton. Load the bytes once and bind for each actor.

```rust
let model = biped::Model::from_bytes(package)?;
let (mut actor, body) = model.bind(&rig)?;
let mut intent = MotionIntent::new(root.yaw);
let path = intent.update(root, direction, speed, facing);
root = actor.tick(&rig, root, path, &mut hooks)?.root;
```

The actor steers every tick. Six-tick predictions overlap by one alignment
sample and look ahead three contacts. A refill may set `changed`, and
always reports `MotionSource::Generated`. Only a real action reports
`Action { frame, last }`. Use `CharacterHooks::path_height` for uphill
stride anticipation. Resolve the proposed root once. Call `body.crouch`
or `body.reach` in `layers`, before support solving. A gesture provides
shoulder-relative targets for both hands. The game can use the right
target with `hands` or to control an attached prop.

Get independent optional planners from `model.footwork()`, `model.actions(&rig)?`
and `model.gestures()`. Plan a take at action entry and pass it to
`play`. Plan construction allocates. Gait refills reuse per-actor memory.
After a landing call `recover_gait` with the resolved planar velocity, or
zero to settle. Other exits resume on the outgoing contacts. Use `reset`
for teleports. Reset the game's intent and layered state too.
`set_locomotion` switches to matching with a compatible database.

## Bind once

A character supplies its own rig, ordered joint mapping, foot geometry
and prepared motion. Share the same immutable takes among actors with
compatible anatomy and local axes. Different proportions or a different
rest pose generally require retargeting the samples and rebuilding their
search features offline. Use `MotionDatabase::bake` to compute those features for a new rig.
Retargeting is a separate authoring step.

```rust
let neutral = MotionDatabase::from_bytes(bytes, joints.len())?;
let mut actor = CharacterAnimator::new(&neutral, &rig, &joints, feet)?;
```

Map distinct rig node indices in database column order, hips first.
Use `rig.node_index("Hips")` for a named bone. Bind a morph on the
node that owns the mesh, then keep its index for `pose.morph_weights`.

```rust
let face = rig.node_index("Face").ok_or("expected one Face node")?;
let blink = rig.morph_index(face, "Blink").ok_or("expected one Blink target on Face")?;
```

Both lookups are case-sensitive and return `None` for missing or duplicate
names in their scope. A mesh shared by two nodes gives each node its own
weights. The glTF loader reads `mesh.extras.targetNames` when it has one
string per target. For unnamed or ambiguous targets, use explicit indices.
When building a rig, give each `MorphWeight` a `name` such as
`Some("Blink".into())` or `None`.

Use metres, +Y up, +Z forward and continuous yaw. Keep hip ancestors at
rest and leg chains at positive uniform scale. Intermediate nodes such
as shin twists retain their local poses. Supply two `MotionFoot` values,
left then right.

- `leg` is a `TwoBoneIk` chain through thigh, knee and ankle.
- `knee_axis` is the unit direction of signed knee flexion in the knee
  parent's coordinates. Use the same direction to prepare the database.
- `ankle_from_shoe` rotates shoe vectors into the ankle's local frame.
  Use identity for ankles with +X across the shoe, +Y up and +Z forward.
- Supply heel, ball and toe points in those shoe coordinates relative to
  the ankle, the half width and the desired ground clearance in metres.

Keep the same rig and joint order for the actor, all postures and actions.
The loader checks dimensions and sample values. Only the content author
knows whether columns with the same count refer to the same joints.

## Advance at 60 Hz

```rust
// Once per simulation tick, using the previous resolved world root.
let targets = MotionTrajectory::from_velocity(root, world_velocity, facing);
let step = actor.tick(&rig, root, targets, &mut hooks)?;
root = step.root;
let pose = actor.pose();
```

`from_velocity` predicts level travel in world metres per second and a
short turn toward a heading in radians. Face independently to strafe.
Choose speeds the recordings support. For walls, curved paths or replay,
supply `MotionTrajectory { next, future }` directly or constrain its
targets. Predict 12, 24 and 36 ticks from the **previous** instant. At
startup use the starting root as the next recorded target. Hold the
last target past the end of a finite path.

### Live controls and torso lean

Keep a `MotionIntent::new(root.yaw)` per actor. For keyboard or stick
input, replace the `from_velocity` call above with this prediction.

```rust
let targets = intent.update(root, direction, speed, strafe_yaw);
```

Supply a world direction and speed in m/s. Put stick strength in speed
because the direction is normalized on XZ. With `None` the actor brakes
into sharp turns and faces travel. The search predicts the turn and
push-off while steering responds to input on the current tick.
`Some(yaw)` allows full-speed strafing
and turning in place. Release direction to brake and keep the last heading.
`velocity()` reports filtered intent before collision. Use resolved root
displacement for actual travel. Keep recorded paths unfiltered.

For torso inertia, store a `MotionLean::new()` in your hooks. In `resolve`,
call `self.lean.advance(previous, resolved)` once after collision. In
`layers`, split its rotation across joints with local +Y up and +Z forward.

```rust
self.lean.apply(pose, spine, 0.6);
self.lean.apply(pose, chest, 0.4);
```

Skip the layer and reset lean when a full-body action supplies its own
pitch and bank. On teleport call `intent.reset(root.yaw)` and `lean.reset()`
alongside the animator reset.

### Tick hooks

Pass `&mut ()` for a flat floor at zero. Otherwise implement the relevant
methods on `CharacterHooks`. One tick calls them in this order.

1. `warp_target` optionally supplies the desired world root at the end
   of an active action window. Skip this hook for ordinary playback.
2. `resolve` receives the proposed movement. Return the actual world root
   after gameplay constraints. Matched movement combines source travel and
   steering. An action supplies relative XYZ and yaw deltas. Games can
   carry momentum or own gravity here. This runs once even during a warp.
3. `layers` receives the sampled body on the rest pose. For a gesture,
   sample a `Clip` into a scratch `Pose` and use `blend_masked` or
   `add_masked` with a `BoneMask`. Keep the mask off the legs for a
   wave that preserves footwork.
4. `floor_height` supplies world Y at a world position. Terrain and slope
   can request multiple points per foot each tick. Return the height at
   the requested point. SGL checks the heel, ball and toe across the
   width of the shoe after correcting the foot position. Return `None` for a
   missing surface. A missing ankle sample releases that foot. Missing
   probes give no information about a riser or incline.
5. `hands` supplies up to two world-space wrist targets and elbow poles.
   Fade each grip from zero to one. The actor skips an invalid or
   unsolvable target without losing the other grip or resetting motion.
   Nonpositive and nonfinite weights disable a grip. Finite weights
   above one give full strength.
6. `secondary` runs gaze, facial morphs and springs after limb placement.
   Keep solved limbs and their ancestors intact.

The animator observes the solved ankles and joint rates after these
callbacks. Hip velocity uses the blended hip in the resolved root frame.
The two-sample transition retains its own pre-IK history. Applying a
second body crossfade or feeding a display pose into the simulation
changes later matches.

Use `Pose::local_matrices`, `Rig::joint_matrices` and the regular instance
deformation path for rendering. At other refresh rates interpolate copies
of the last two completed poses and roots. On a teleport call `reset()`
and reset game-owned secondary motion. A hook that returns invalid
movement or breaks the pose layout can fail the tick and reset history.

## Learned in-betweens

```rust
let model = MotionTransitionModel::from_bytes(weights)?;
let mut actor = CharacterAnimator::new(&neutral, &rig, &joints, feet)?
    .with_transition_model(&model)?;
```

Bind once before the first tick. Share the model across actors using
the same rig, rest axes and column order. Binding checks joint count and
the six leg columns. Rest axes and the identity of other joints are the
caller’s responsibility. Retrain SGTN v1 assets with the
[SGTN v2 trainer](../../../scripts/motion_compiler/README.md#train-in-betweens).
When training with action libraries, the target rig lets the trainer fit
heel, ball and toe motion during stance. This uses the same v2 weights
layout and adds no inference work.

On a match, posture change, action entry, replacement or exit, the CPU
evaluates the network once. It sees the last two actual pre-IK poses,
the final two incoming poses and support at both ends. It generates a
hip path and all mapped rotations over up to twelve ticks. Each joint
uses an outgoing-relative rotation vector. The first tick continues
outgoing velocity and the final two ticks use the incoming performance
exactly. A new cut can interrupt this path immediately.

For actions, channels that already line up retain more of the recorded
arc, including a movement that goes out and back inside the gap. The
network shapes the transition between poses. It does not generate
gameplay root motion, choose actions, enforce anatomical limits or solve
collisions. Layers, grounding and leg separation still run afterwards.
Without weights or with fewer than five ticks remaining, the actor
uses ordinary two-sample blending. Reset clears history and keeps the model.

## Terrain and travel

All four strengths default to zero. Finite values clamp to 0..=1 and
nonfinite values disable that adjustment. On uneven paths, enable the adjustments that suit the performance.

```rust
actor.set_adaptation(MotionAdaptation {
    terrain: 1., slope: 1., stride: 0.6, orientation: 0.5,
});
```

Terrain looks ahead across the width of a swinging shoe. It accounts for
how fast the ankle is already rising and shortens the lookahead as the
foot passes the hip. An unloading boot eases over gaps at a ledge. A loaded foot
can still follow a step down immediately.
Terrain also lowers the pelvis to keep the knees flexed at full stride.
Slope smooths shoe tilt while clearance follows the current support plane.
Stride scales longitudinal swing and orientation turns it toward actual
travel. Both use smoothed travel in heading space and fade at contact
and low speeds. Enabling either also favors locomotion matches with
the same supporting foot and the same upcoming takeoff or landing.
At walking pace, the search also favors steps that keep at least one
foot down. Orientation lets the foot pivot within reach of the hip.
Nonzero orientation also checks both rotated soles together before IK,
moves the less loaded leg first, guides knee bend away from the other
leg and resists twisting a planted shoe into an action. While the boot
continues to carry weight, its tilt eases into the action until the
upcoming toe-off. At rest, orientation shifts the displayed pelvis over
the planted feet. Set shoe
dimensions for the actual footwear. This uses the rig and shoe geometry,
so it cannot guarantee clearance for arbitrary outfits or acrobatics.
These adjustments leave root movement to the game.
`step.hip` remains the blended value. Read the finished pose for the
settled pelvis. Airborne samples release the plants and terrain history.
Leg separation stays active and any twist correction fades in flight.
In the air, knee guidance scales with the actual ankle correction to
preserve the recorded bend. If the airborne leg is already straighter
than its IK reach limit, separation can retain that extension.
Each stride takes up travel adjustments as that foot unloads. When an
action starts mid-stride, released feet shed the remaining horizontal
offsets over the last supported ticks before takeoff.
`reset()` clears all history and cancels playback, retaining the strengths.

## Postures and actions

Use `set_locomotion(&crouched)` to change the eligible takes, including
during an action. A different database triggers a fresh search on the
next locomotion tick. Reusing the same database keeps the cursor.

Prepare a full-body performance once with
`MotionTake::new(&frames, &rotations)`. Supply at least two 60 Hz
`MotionFrame`s, each with the authored world root, heading-relative hip
and optional foot scores. Flatten one unit quaternion per mapped joint
per frame. Use heading space for the hips and parent space elsewhere.
An airborne or suspended sample uses `contacts: None` to release both
feet and skip all floor queries. `Some([0., 0.])` still prevents penetration.

To meet a ledge or moving platform, mark the approach on the take.

```rust
let climb = climb.with_warp_window(MotionWarpWindow { start: 0, end: 18 })?;
actor.play(&climb)?;
```

Use `start < end < frames.len()`. Only action playback accepts windows.
For each sample after start through end, return
`Some(MotionWarpTarget { root: destination })` from `warp_target`.
Supply the desired **endpoint** in world space. The animator redistributes
the remaining error from the last resolved root, including the short yaw
correction. A missing or nonfinite target uses that tick's authored delta.
Collision resolution can still stop the action short. Subsequent samples
continue relative to the resolved endpoint.

Call `play(&action)` once to start or interrupt at sample zero.
Use `play_from(&action, alignment)` for any sample with a successor.
For example, alignment 18 on a running actor displays frame 19 next,
applying travel from 18 to 19. An actor with no history displays frame
18 at its supplied root. Warp windows and callbacks retain the original
indices. An invalid alignment leaves the current action intact. Check `MotionStep::source`
for the current sample and the last action frame. Completion and
`cancel_action()` resume matching from the solved body, retaining the
outgoing velocity without resuming the pre-action row. See
[the playable regression test](../../../tests/sgl-3d/fixtures/character/README.md)
for a complete binding, original replay, live controls and action examples.
The test rig, clips, database, controls and renderer all live in the
unpublished test package.

## Offline motion compiler

Use SGL's [offline compiler](../../../scripts/motion_compiler/README.md)
to retarget licensed GLB or BVH clips and prepare commercial game assets.
The game owns its recipe, source rights and distribution notices. From
the SGL root, build the [Kaze example](../../../scripts/motion_compiler/example_kaze_manifest.json)
with Python 3.11+, curl and uv.

```sh
python3 scripts/motion_compiler/fetch_100style.py
uv run --with numpy --with scipy python scripts/motion_compiler/compile.py scripts/motion_compiler/example_kaze_manifest.json
```

The fetcher checks pinned SHA-256 hashes for Ian Mason's
[100STYLE](https://zenodo.org/records/8127870) Neutral BVHs and cuts,
including cache hits. Use `--cache DIR` to change `target/mocap` and
adjust the recipe paths. Compilation itself reads only local files.
From a game root, invoke SGL's `compile.py` by path with the game's
manifest. Recipe paths use the working directory or `--base-dir DIR`.
An explicit `--out DIR` overrides `output` relative to the caller.

The [JSON recipe](../../../scripts/motion_compiler/README.md#recipe)
names the target rig, ordered joints, mirror pairs, ankle indices, knee
axes and sole probes. Declare each source's rights, notices, clip labels
and optional donor mapping. The compiler checks declarations before
loading clips. List separate actions in `actions` with optional warp
and airborne intervals. Remaining clips and their mirrors enter the
locomotion search.

The example writes these files under `target/motion/kaze/`.

- Load `locomotion.sgmm` ([SGMM v1](#database-format)) with
  `MotionDatabase::from_bytes`.
- Read each action such as `cast.sgmt` using the
  [SGMT v1 layout](../../../scripts/motion_compiler/README.md#sgmt-v1-action-layout).
  Pass frames and rotations to `MotionTake::new` and apply
  `with_warp_window` if present. See the [Rust reader](../../../scripts/motion_compiler/sgmt.rs).
- Inspect `qa_report.json` for decoded stance slip, penetration,
  angular rates, speed and turn coverage.
- Ship `ATTRIBUTION.txt` and `provenance.json` with derived motion.
  Preserve credits, source links, licences and change descriptions,
  including [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  for 100STYLE. See [distribution guidance](../../../docs/licensing.md).

## Prepare another character

Use `Pose::sample` on a rig's existing `Clip` at 60 Hz or supply samples
from your own authoring tool. For each sample choose the ground root and
continuous heading, then read the global hip from the sampled pose and
remove that movement. Keep other rotations parent-local. For example,
inside a sampling loop with a game-supplied `root` and support scores, the loop body can use this code.

```rust
pose.sample(&rig, clip, time, Wrap::Clamp);
let hips = pose.node_global(&rig, joints[0], &mut workspace).unwrap();
let (_, rotation, translation) = hips.to_scale_rotation_translation();
let inv = root.rotation().inverse();
frames.push(MotionFrame {
    root,
    hip: inv * (translation - root.pos),
    contacts: Some(support),
});
rotations.push((inv * rotation).normalize());
rotations.extend(joints[1..].iter().map(|&i| pose.nodes[i].rotation.normalize()));
```

For in-place clips, keep the local hip motion in place and supply a
separate travel path. Use the above subtraction only for clips that
already contain the travel. Non-hip translations, scales and morph
tracks stay on the rig or in game-applied pose layers.

```rust
let walk = MotionTake::new(&frames, &rotations)?;
let bytes = MotionDatabase::bake(&rig, &joints, feet, &[idle, walk, run])?;
// Save the bytes with the rig, or use them immediately.
let database = MotionDatabase::from_bytes(&bytes, joints.len())?;
```

Bake outside the frame loop. Supply a level root at Y=0 and both foot
scores on every frame. Include at least one take of 37 frames or longer.
The baker measures the posed ankles, hips and joint rates, derives
trajectory features and fits the weights. Include mirrors explicitly if
appropriate. Play airborne actions directly with `play`.

## Database format

Re-bake previous float databases from the original takes. Direct action
playback still borrows the authored samples. Locomotion keeps f32 roots
and search features, and compresses the body after feature calculation.

Compilers write SGMM v1 in little-endian order without padding.

| Byte offset | Contents |
| --- | --- |
| 0 | Four ASCII bytes `SGMM` |
| 4 | u16 version 1, u16 positive joint count J |
| 8 | u32 row count N, u32 positive take count T, u32 reserved zero |
| 20 | 30 nonnegative f32 multipliers |
| 140 | T positive u32 take lengths summing to N, at least one ≥ 37 |
| 140 + 4T | N rows of 30 unweighted f32 features, in take order |
| 140 + 4T + 120N | Playback blocks |

Write finite values, including after weighting. The 30 features in order are

| Values | Contents |
| --- | --- |
| 12 | For each horizon, heading-local X/Z displacement and sine/cosine of the change in yaw |
| 12 | Left ankle position and velocity, then right, XYZ each |
| 3 | Hip velocity XYZ |
| 3 | Pelvis yaw in the heading frame and left/right knee flexion in parent space, all signed rates in radians per second |

Group consecutive rows in blocks of 256 across take boundaries. The last
block can be shorter. Start each block with f32 (minimum, maximum) pairs
for hip XYZ and then XYZW for each joint in binding order. Fit only the
components stored in that block. Write (0, 0) for unused components.
Follow with these fields per sample.

| Type | Contents |
| --- | --- |
| 3 f32 | Ground root X, Z and continuous yaw in radians |
| 3 u16 | Hip XYZ in the moving heading frame |
| 2 u16 | Left and right support, UNORM16 |
| ceil(J / 4) bytes | Two-bit omitted indices, first joint in low bits, unused high bits zero |
| 3 u16 per joint | Remaining quaternion components in XYZW order |

Hips rotate in the heading frame and other joints in parent space.
Normalize each quaternion. Omit the first largest absolute component
(X=0 through W=3), negating all four if that component is negative.
For hips and retained components pack `round(65535 * (x - min) / (max - min))`,
or zero for a constant range. Decode as `min + (max - min) * (u / 65535)`.
Recover the positive omitted component from the unit length and normalize.
The loader rejects retained squared lengths above 1.0. For support
round to nearest, moving one step if needed to preserve both `> 0.32`
and `> 0.65` decisions.

Express ankle positions relative to the root. Rotate world velocities
into the current heading frame, retaining world travel. Compute each
take independently, including mirrored takes. Each candidate needs 36
following ticks. Keep the tail for playback and contact prediction.
The loader multiplies each feature by its multiplier and builds search
bounds in memory. The matcher weights the query once and sums squared
differences in component order using f32. It skips a group only if no
eligible row can beat the current limit. Reordering tied candidates can
change later poses.

To reproduce the Option E preparation, compute world velocities with
centred differences at 60 Hz, one-sided at each end. Use the preceding
sample for shortest-axis rotation rates and zero on the first row.
Fit the 30 multipliers on rows with at least 36 ticks remaining, after
mirroring. For each group, divide its weight by the mean of the columns’
population standard deviations. The weights in order are 2.2 for all
12 trajectory values, 1 for each ankle position triple, 0.7 for each
ankle velocity triple, 1 for hip velocity and 0.4 for the three angular
rates together. Multiply the X/Z trajectory multipliers by another 1.25.
Give a constant group zero weight if its deviation is zero.
