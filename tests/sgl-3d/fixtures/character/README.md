# Character motion tests

The Kaze visual test and held-out replay read these files directly
from a checkout. They are separate from the published SGL crates.
A game using another skeleton needs its own joint mapping, sole geometry
and retargeted motion. See [the distribution credits](ATTRIBUTION.txt).

## Play the test

From an SGL checkout, run the native [visual test](../../examples/character/main.rs).

```sh
cargo run --locked --release -p sgl-3d-tests --example character
cargo run --locked --release -p sgl-3d-tests --example character -- --replay
cargo run --locked --release -p sgl-3d-tests --example character -- --demo --record target/actions.mp4
```

| Control | Effect |
| --- | --- |
| WASD, Shift | Walk, run |
| Drag, left/right arrows | Orbit the camera, turn the character |
| Alt + WASD, C | Strafe with fixed facing, hold to crouch |
| Space, R | Jump, forward roll |
| E | Climb when facing the low wall within reach |
| F, V, B | Punch, wave, dance |
| Backspace, Escape | Return to the lower terrace, exit |

`--replay` feeds in the ten-second Option E path with adaptation off.
Live play and the demo enable terrain, stride, orientation and slope. `--demo` sends key
presses and releases through the live controls. Append
`--record FILE.mp4` to either mode for an offline 60 fps recording with
`sgl-capture` and FFmpeg. Playing and testing require no encoder or download.

The [player](../../examples/character/player.rs) chooses actions. The
[fixture adapter](../../examples/character/actions.rs) decodes them and
poses the hand. [Kaze](kaze.rs) binds the skeleton by node name and the
facial targets by their names on the `Face` node at load time.
The climb targets the ledge at frame 18 using the recorded approach
offset and an action window starting at frame zero. The fixture bytes
are unchanged.
Run the climb, jump and gesture tests with
`cargo test --locked -p sgl-3d-tests --example character`.

`cargo test --locked --release -p sgl-3d-tests --test character_motion`
compares every selection, cut, root, contact, ankle, local transform and
morph against an independent capture of the original implementation.
All 600 selections and 22 cuts must match. Hip and ankle components
must stay within 0.1 mm and support within one UNORM16 step. Compare unit
rotations in either hemisphere to within 0.01° (hair 0.05°). Measure the
hidden lantern links by endpoint displacement below 1 µm at their actual scale.
A second test bakes 256 original walk samples, compares all 30 features on
the 220 rows with complete lookahead and checks group weights against
the original compiler's feature statistics. Release builds replay the result.
To run that test under Node, set
`CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner`
and add `--target wasm32-unknown-unknown` to the test command.

## Locomotion

**The 100STYLE Dataset – Ian Mason.** [Source and credit](https://www.ianxmason.com/100style/),
[original BVH archive](https://zenodo.org/records/8127870),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep this credit, licence link and change description with distributed derivatives.

- `transition.sgtn` and `transition.json` are the trained weights and
  source record from [Kaze's compiled Neutral database](https://github.com/stevepryde/sgl-tech/blob/c6321fa631a8c512698668c748b479a0ee788947cd45c07771f6b22a896a6c01/assets/kaze/locomotion.sgmm).
  Run the [trainer](../../../../scripts/motion_compiler/README.md#train-in-betweens)
  from sgl-tech with that database, its provenance, both Quaternius libraries,
  `--legs 14 15 16 18 19 20 --actions UAL1 UAL2 --hold-out Jump Punch Farm Slide Sword`.
  The trainer fits full-body poses and supporting heel, ball and toe
  motion. Live play uses it across postures and actions. At 33 seconds the demo
  interrupts the dance with a punch. The reference replay excludes
  it because the training corpus also includes the replay interval.
- `mm_db.bin` contains 77,718 samples in the [SGL motion format](../../../../crates/sgl-3d/docs/motion.md).
  The 22 joint names in [kaze.rs](kaze.rs)
  are the rotation column order. The original sgl-tech compiler at
  `ab71397` (`art/motion_ml/build_mm_db.py`) trimmed the Neutral ID, FW, FR,
  BW, BR, SW, SR and TR1 takes with Frame_Cuts.csv, scaled and retargeted
  them to Kaze, aligned feet, mirrored each span and computed search features.
- `bake_samples.bin` contains the unquantized source samples from rows
  1800–2055 of that compiler output. Each has 96 little-endian f32 values
  (X/Z/yaw, hip XYZ, two support scores and 22 XYZW rotations).
- `path.bin` holds only the 600 desired world roots (little-endian f32
  X, Z, yaw). These come from raw TR1 frames 1838 to 2437 inclusive.
  The compiler split the sequence **before** deriving the searchable
  spans, their mirrors, velocities or future features.
- [The expected output](option_e.bin)
  was captured from the original sgl-tech `motion_compare` Option E loop,
  before migration to SGL. Each tick records the selected row and cumulative
  cuts (two little-endian u32), then f32 world root XYZ and yaw, current
  and anticipated support pairs, world hip XYZ, two world ankle XYZ and
  XYZW rotations, 278 local translation/rotation/scale transforms and
  57 morph weights. This is test data only. Preserve it independently of
  changes to the animator.
- `crouch.bin` contains 6,400 separately searchable samples derived
  from Neutral ID, FW, BW, SW and TR1, including mirrors. The crouched
  variation lowers the hips 27.5 cm, inclines the torso, re-solves the legs
  to the recorded ankle paths and recomputes the search features.

Both locomotion files were converted to SGMM v1 from those original
float samples. They retain the original feature rows, weights, root motion
and take order. Hips, contacts and rotations use block compression.

## Actions

[Quaternius](https://quaternius.com/), Universal Animation Library 1
and 2 Standard, [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
The root motion editions supplied `Jump_Start` and `Jump_Land` (jump),
`Roll`, `Punch_Cross` (attack), `Dance_Loop` and `ClimbUp_1m` (climb).
These takes are retargeted to Kaze, timed at 60 Hz and edited for her
reach, stride, flight, recovery and the 90 cm ledge. Jump and roll include
mirrored left-foot variants. The wave and fist are posed on the rig.

Each action file has 96 little-endian f32 values per frame, with no
header. Read root XYZ, local hip XYZ, two foot scores and 22 XYZW
rotations in the same order as locomotion. All face +Z. Two scores of
-1 mean neither foot has support. This is the test's packing of
[`MotionTake`](../../../../crates/sgl-3d/docs/motion.md#postures-and-actions).

## Character

`kaze.glb` and the test's character-specific presentation come from
sgl-tech `ab71397ca046fdff9653533b706ca9cfd0b58f9f1846c165d2e13031a5159a35`,
© 2026 Steve Pryde ([MIT](../../../../crates/sgl-3d/src/content/animation/motion/LICENSE-sgl-tech.txt)).
The same revision supplied the comparison's matching and foot placement
source in `src/bin/motion_compare`, the test's cel, noise, sky, foliage
and stone shaders, courtyard details, `mountains.glb` and `sakura_tree.glb`.
`MotionIntent` and `MotionLean` derive from sgl-tech `c6321fa`
(`src/bin/kaze/{camera,motion}.rs`, same MIT notice).
The [offline compiler](../../../../scripts/motion_compiler/README.md)
derives from sgl-tech `398b2a0` (same MIT notice). Its example uses
the full TR1 take, including this fixture's held-out replay.
The model uses a [Mazat](https://mazat.maravilla.fun/) base by Maravilla Labs
([MIT](LICENSE-mazat.txt)), original field gear and retargeted motions
from Quaternius Universal Animation Library 1 Standard
([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).
