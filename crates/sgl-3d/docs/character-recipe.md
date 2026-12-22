# Build a playable biped

Start with a skinned GLB, continuous locomotion and actions that include the
return to balance. This recipe builds a searchable movement database, separate
action takes and a small network that fills gaps between full-body poses.
Training runs offline. The game runs inference on the CPU when the pose
source changes. The game owns decisions about movement, interruptions and props.

## Run a complete example

Use an SGL checkout, Rust, Python 3.11+, curl and uv. Extract Quaternius's
[Universal Animation Library 1](https://quaternius.itch.io/universal-animation-library)
and [Library 2](https://quaternius.itch.io/universal-animation-library-2)
Standard packs (CC0) into `target/mocap/ual1` and `target/mocap/ual2`.
Each directory needs `License.txt` and the matching pair under `Unreal-Godot/`,
such as `UAL1_Standard.glb` for the rest pose and `UAL1_Standard_RM.glb`
for motion with root travel. The first pack also supplies the target rig.

From the SGL root, fetch Ian Mason's [100STYLE](https://zenodo.org/records/8127870)
Neutral takes, compile the [manifest](../../../scripts/motion_compiler/example_biped_manifest.json),
train and play two exits on flat ground.

```sh
tools=scripts/motion_compiler
out=target/motion/biped
python3 "$tools/fetch_100style.py"
uv run --with numpy --with scipy python "$tools/compile.py" "$tools/example_biped_manifest.json"
uv run --with numpy --with scipy python "$tools/train_transitions.py" \
  "$out/locomotion.sgmm" \
  --actions UAL1 UAL2 --hold-out Jump Punch Farm Slide Sword \
  --out "$out/transition.sgtn"
cargo run --locked --release -p sgl-3d-examples --example biped -- \
  target/mocap/ual1/Unreal-Godot/UAL1_Standard.glb target/motion/biped 0.055
```

[The headless example](../../../examples/sgl-3d/examples/biped.rs) starts both
trials walking, plays a strike and follows it with its recorded recovery.
With input released, both feet settle. With forward input, the right foot
bears weight while the left swings forward into the next stride. Compare the
exit frames, left/right support, solved hip height and subsequent travel.
The last argument is shoe **half-width** in metres.

## Generate motion instead of searching

Continue from the compiled example above. The game chooses the requested
movements. The networks synthesize each stride, predict support, generate
whole steps and decode the requested action. Training and retargeting
stay offline. The generated actor loads a GLB and one SGBP v2 file.

```sh
uv run --with numpy --with scipy python "$tools/controllers.py" "$out"
uv run --with numpy --with scipy python "$tools/footwork.py" "$out" --fetch
uv run --with numpy --with scipy python "$tools/gestures.py" "$out"
uv run --with numpy --with scipy python "$tools/train_actions.py" "$out" punch roll strike recover
uv run --with numpy --with scipy python "$tools/pack_biped.py" "$out" --include footwork gestures actions
cargo run --locked --release -p sgl-3d-examples --example generated_biped -- \
  target/mocap/ual1/Unreal-Godot/UAL1_Standard.glb "$out/biped.sgbp"
```

The [unarmed example](../../../examples/sgl-3d/examples/generated_biped.rs)
crouches while moving, jumps into a run, attacks, pivots and recovers.
[Use the same controller](motion.md#player-and-npc-controls) for a player or NPC.
Share the loaded model across clothing variants with the same skeleton.
Retrain for changed bone lengths, rest frames or action sets. Binding checks
the names, hierarchy and global rest transforms. The supported topology
has 22 directly linked motion roles. Additional leaf nodes are fine.

The gait and transition network are required. Omit an optional trainer
and its `--include` entry together. Add `refine` for the matching path's
upper-body denoiser. Give the trainer any number of unique
action names. Each names a compiled SGMT. Group related moves together.
The fourth action starts another small network. Runtime inference selects
one network per action. For custom names, release windows, signed root
travel, equipment, fingers or expressions see [named actions](../../../scripts/motion_compiler/README.md#named-actions).
Keep gameplay decisions and equipment geometry in the game.

The footwork trainer uses the [pinned 100STYLE inputs](../../../scripts/motion_compiler/footwork_sources.json).
Pass `--fetch` only to download missing files, with the same attribution and
CC BY 4.0 terms as the Neutral set. Retain the emitted attribution, provenance
and included trainers' JSON reports with the package. Compare support error,
landing displacement and held-out control error before reviewing the result
on the actual mesh, including transitions.

## Fit another character

Copy the manifest into the game. Resolve paths from the working directory
used for compilation and training. Give each rig its own output directory.

1. **Map the skeleton.** Add the target GLB to `sources` with its path and
   [rights record](../../../scripts/motion_compiler/README.md#rights-and-distribution).
   Set `target` to its name. Before editing `joint_names`, save the original
   list as `maps.ual` and set `"map": "ual"` on both Quaternius sources.
   Replace the target names. Put hips first, then direct child chains with
   parents before children. Bake control or twist chains to a compatible
   export skeleton if needed. Use metres, +Y up, +Z forward, positive
   uniform scales and unique names.
2. **Keep columns aligned.** For each target column, supply the equivalent
   joint in every donor map, including the BVH map. In `biped`, give the
   six spine columns (hips through head), shoulder through hand on each
   side, then thigh through toe on each side. The compiler reorders every
   map into that role order and derives mirror pairs, feet and loss groups.
   Omit `--legs` for this recipe. For ordinary search-only recipes update
   `mirror_pairs`, `ankles` and `--legs` together. The six zero-based leg columns are thigh,
   shin, ankle on the left, then the right. The [Kaze fixture](../../../scripts/motion_compiler/example_kaze_manifest.json)
   has the same joint count but uses `14 15 16 18 19 20`. Check both knee
   bends and a mirrored step. Measure each signed `knee_axes` direction in
   the knee parent's frame. The example assumes the ankle's parent is
   the shin and its grandparent is the thigh.
3. **Scale travel.** Start with the ratio of target to donor thigh-plus-shin
   lengths, measured at rest in the same units. Here the BVH scale is
   `0.830 / 0.870 ≈ 0.954`. Check the resulting speed and stride at foot
   contact. The compiler scales hip translation and root travel together.
4. **Measure the actual footwear.** Find heel, ball and toe on the underside
   of the mesh relative to the ankle, plus the widest half-width. Use a
   shoe frame with +X across, +Y up and +Z forward. For this mannequin the
   ball is about `[0, -0.103, 0.186]` metres in that frame. Measure each
   rest rotation in the same model frame. Compute
   `ankle_from_shoe = inverse(model_from_ankle) * model_from_shoe`.
   Rotate the three offsets by it for the manifest's ankle-local `sole`.
   [MotionFoot](motion.md#bind-once) takes the original shoe-space offsets,
   that rotation, half-width and a clearance margin. The example assumes
   straight, symmetric shoes. Supply the measured shoe orientation for
   turned-out feet. The generated recipe accepts separate left and right probes.
   Omit both `sole` and `biped.half_width` to measure footwear automatically.
5. **Rebuild the set.** Retain accurate credits for every input and update
   the descriptions of changes. Compile and train again for this binding.
   For generated play, run the trainers and packer above and bind the GLB and SGBP.
   For search, load the corresponding rig, SGMM, [SGMT actions](../../../scripts/motion_compiler/sgmt.rs)
   and SGTN weights together. Adapt action filenames and the exit decision
   to the performance. An equal joint count cannot detect swapped columns.

## Choose what to record, train and play

- **Travel and pivots.** Keep continuous starts, stops, reversals, sidesteps
  and turns with their approach and push-off. The Neutral TR1 recording
  supplies transitions. Look for the pelvis turning over a loaded heel or
  ball and the other leg taking the next step. If a source lacks that
  movement, add a take. Smoothing a spinning root cannot supply the step.
- **Actions.** Keep committed moves out of locomotion search with `actions`.
  Pair `Sword_Regular_A` with `Sword_Regular_A_Rec` so a lunge has a way
  back up. Mark actual flight intervals and warp endpoints after resampling
  at 60 Hz. The roll releases both feet on frames 7–46. Zero support with
  floor queries enabled still constrains the feet.
- **Training.** `--actions` names credited GLB sources. The trainer reads
  eligible clips across those libraries, mirrors them and uses the target
  feet to fit support position and motion. Without action sources it fits
  pose alone. Reserve whole families and their mirrors, keeping those clips
  out of locomotion too. Here the playable sword pair is reserved. Compare
  [held-out reconstruction](../../../scripts/motion_compiler/README.md#train-in-betweens)
  with cubic interpolation in `transition.json`. Test actual interruptions
  separately, since the training gaps come from continuous performances.

## Fix timing in the source

Inspect the root, hips and support together before changing the blend.
Two adjustments from Kaze transfer to other performances.

- **A planted foot snaps into a lunge.** If the foot has too little time
  to unload and swing, stretch just the lead-in. For a plant at tick `P`
  and `E` extra ticks, sample the original at
  `t - E * smoothstep(0, P + E, t)` through tick `P + E`. Interpolate
  translation and support linearly and slerp local rotations. Continue at
  the original rate from the plant. Move later gameplay events by the
  same number of ticks. Choose the stretch from the observed swing.
- **A straight roll stops instantly.** Give root speed a short linear
  ramp at both ends. Integrate speed and divide by the total area to get
  the fraction of the original path travelled each tick. This keeps the
  duration, flight interval, warp endpoint and landing tick. Check the
  new travel against the foot plants.

For repeated velocity jumps from resampling, try a symmetric 1–2–1 filter
on hip translation. For each local rotation, slerp the neighbours halfway,
then slerp the centre halfway toward that result. Read from an unchanged
copy and keep both endpoints. Recheck fast impacts and support after each
pass. Apply these edits once during preparation or loading.

## Keep one moving body

Use one [animator and intent](motion.md#advance-at-60-hz) per actor. Each
60 Hz tick, update intent even during actions, resolve the proposed movement
against the world and feed the returned root into the next tick. Interpolate
copies of completed poses and roots for display. Reset history on teleport.

- Start an action once with `play`, or choose an alignment with
  [`play_from`](motion.md#postures-and-actions). Interrupt the current actor
  directly. The [network](motion.md#learned-in-betweens) continues the outgoing
  velocity and meets the incoming motion over up to twelve ticks. A second
  whole-body fade obscures contact timing.
- For separate takes, start recovery after the strike's last sample. Check
  the hips even when both roots match. Independent floor alignment can
  shift one take vertically. For a fixed pair sharing a lunge, another
  option is to align the roots, keep the shared sample once and smooth
  across the join offline.
- Give each action a safe exit after its impact or landing. With movement
  held, call `cancel_action` as the body rises into a step. The example
  watches for one supported foot and a free foot whose three-tick lookahead
  predicts contact. Its thresholds describe this recovery. Without input,
  let the take finish. Keep gestures that preserve the stride on an
  upper-body mask.
- Enable [terrain and travel adjustments](motion.md#terrain-and-travel)
  explicitly. Orientation helps separate rotated boots, favouring the
  weight-bearing foot. Return floor height at each requested point across
  the shoe. Apply torso lean from resolved travel only when the performance
  leaves room for it.
- Use [tick hooks](motion.md#tick-hooks) for equipment. Bind a staff to
  the closed hand. Plan the wrist target and elbow pole in the turning
  body's frame, convert to world space for arm IK and angle the far end
  clear of the coat and advancing knee. Carry it alongside the legs in a roll.
  Check the entire shaft through the swing, roll and rise, including
  interpolated frames. The network has no prop geometry or joint limits.

## Find the first bad frame

Replay the same inputs at normal speed and in slow motion from the side,
front and closest gameplay camera. Include both lead feet, a sudden reversal,
a slope, a landing and interruptions during wind-up, impact and recovery.
Use the [playable Kaze fixture](../../../tests/sgl-3d/fixtures/character/README.md#play-the-test)
as a separate visual example and [its player](../../../tests/sgl-3d/examples/character/player.rs)
for live integration. Render the new character with its own shoes and props.

| Where the defect first appears | What to inspect or change |
| --- | --- |
| Inside an uninterrupted take | Compare the source and retargeted joints at the same time. Check travel scale, cadence and the sole offsets. `qa_report.json` measures decoded locomotion. Inspect actions separately. |
| Only on a cut | Compare the same cut with and without weights. Inspect outgoing velocity, incoming support, root alignment and the recovery phase. Check for repeated starts or history resets. |
| After grounding | Track the same loaded heel, ball or toe in world space until it unloads. A pivot moves the ankle. Check clearance across both edges of the sole, knee direction, leg separation in the pelvis frame and reachable stride on slopes. |
| Only with equipment or at render time | Inspect the solved pose, then the interpolated pose. Sweep the prop against clothing and limbs. Check that the rendered root and joints come from the same pair of ticks. |

For a snap, rank frames by ankle deviation from the midpoint of its two
neighbours, `length(p[t] - (p[t-1] + p[t+1]) / 2)`, in world millimetres
at 60 Hz. Inspect peaks alongside support and the source frame. Genuine
impacts can also score high. Compare the same replay after each change.

Ship `ATTRIBUTION.txt`, `provenance.json` and the training record
`transition.json` with the derived assets and [distribution notices](../../../docs/licensing.md#instructions-for-game-agents).
Keep Ian Mason's credit, source, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
licence and description of modifications. Apply no additional restrictions.
