# Character motion

Option E matches a biped's movement to a desired path. Supply a recorded
path for playback or predict it from live input. The matcher picks poses
from the available performances. Use takes covering the speeds, directions
and turns the game needs.

## Bind once

Load one `MotionDatabase::from_bytes(bytes, joints.len())` per set of
retargeted takes. Pass it to `MotionMatcher::new(&db, &rig, &joints, feet)`
for each actor. The joint indices must follow the database column order,
hips first. Retarget in metres with +Y up and +Z forward, continuous yaw
and knee flexion about parent-local X. Keep hip ancestors at rest and
leg chains at positive uniform scale. The ankle must be a child of the
knee. Supply two `MotionFoot` values, left then right, each with a
`TwoBoneIk` chain, heel/ball/toe points measured from the ankle, half
the shoe width and the desired clearance. Keep the rig and mapping
unchanged for the actor's lifetime.

## Advance at 60 Hz

Each simulation tick begins at the previous resolved world root. Supply
the desired next root plus world targets 12, 24 and 36 ticks from **that
previous instant**. At startup use the starting root as the next root.
For finite paths, hold the final target past the end.

```rust
pose.nodes.copy_from_slice(&base.nodes);
pose.morph_weights.copy_from_slice(&base.morph_weights);
let step = actor.step(root, MotionTrajectory { next, future }, &mut pose)?;
root = resolve_collisions(root, step.root);
// Apply any masked body layers here.
actor.ground(&rig, &mut pose, root, floor_y)?;
// Apply look-at and spring motion here.
actor.observe(&rig, &pose, root)?;
```

The proposed root carries movement from the selected take and a correction
toward the next target. The game owns collision resolution. Grounding uses
a horizontal world plane and the resolved root. It preserves ankle rotation
while rolling the foot from heel to toe. Skip grounding for an unsupported
tick to release both anchors. Observation reads back the solved
ankles, pelvis rotation and knee rotations. The hip velocity comes from
the blended hip in the resolved root frame. Cut smoothing keeps its own
pre-IK history. Applying another smoothing pass changes the motion.

Use `Pose::local_matrices`, `Rig::joint_matrices` and the normal instance
deformation path for display. Interpolate between completed simulation
poses at other refresh rates. Call `reset()` after a teleport or a seek.

## Prepare the database

Write little-endian f32 values, with no padding. Begin with 30 feature
multipliers, then concatenate takes in a stable order. Each 60 Hz row
contains the following values.

| Values | Contents |
| --- | --- |
| 1 | Remaining ticks in this take, counting down to zero |
| 12 | For each horizon, heading-local X/Z displacement and sine/cosine of the change in yaw |
| 12 | Left ankle position and velocity, then right, XYZ each |
| 3 | Hip velocity XYZ |
| 3 | Pelvis yaw in the heading frame and left/right knee flexion in parent space, all signed rates in radians per second |
| 3 | Ground root X, Z and continuous yaw in radians |
| 3 | Hip translation in the moving heading frame |
| 2 | Left and right support scores in [0, 1] |
| 4 per joint | Unit XYZW rotations, hips in the heading frame and other joints parent-local |

Express ankle positions relative to the root. Rotate world velocities
into the current heading frame, retaining world travel. Compute each
take independently, including mirrored takes. Each candidate needs 36
following ticks. Keep the tail for playback and contact prediction.
The matcher multiplies each raw difference by its feature multiplier
before squaring. Fit those multipliers to the prepared takes and retain
them with the data. Reordering tied candidates can change later poses.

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
