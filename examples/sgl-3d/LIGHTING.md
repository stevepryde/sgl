# Lighting regression suite

Run from the workspace root on an Extended-tier GPU. All five scenes use
the same geometry, camera motion and edits in [native tests](../../tests/sgl-3d/tests/scenario_lighting.rs),
[WebGPU](examples/browser_smoke.rs) and [replay](examples/lighting.rs).
Each scene runs 272 frames at a fixed 60 Hz. No game assets are needed.

```sh
SGL_REQUIRE_GPU=1 cargo test -p sgl-3d-tests --test scenario_lighting --test scenario_dynamic_gi_cascades --test scenario_dynamic_gi_emitters -- --test-threads=1
bun scripts/tasks.ts check-browser
```

Native scenarios sample checkpoints and every eighth frame. WebGPU samples
checkpoints including both sides of the world swap. The browser report names
each completed route. Basic devices skip the DDGI routes. Use the native
replay for a required Extended-tier run with every frame measured.

## Reproduce a failure

```sh
cargo build --release -p sgl-3d-examples --example lighting
target/release/examples/lighting --output target/lighting
target/release/examples/lighting --hardware-ray-tracing --output target/lighting-rt
target/release/examples/lighting --video --output target/lighting-replay
target/release/examples/lighting --timing --output target/lighting
```

Add `--route door`, `floors`, `tunnel`, `demolition` or `streaming` to isolate
one scene. The hardware option requires native ray queries and fails if
software traversal runs instead. The default uses portable software rays.

- The default run records linear RGB, exposure, AO visibility, reflection
  and surface coverage in `<route>.json` at 96×64. Software tracing also
  records per-cascade ray counts, unblended probes, scrolling and pauses.
  The process fails on a violated bound or exhausted traversal. Inspect
  the failing frame and adjacent samples to separate transients from bias.
- `--video` uses FFmpeg to write 576×384 MP4s and samples on the native
  scenario schedule. The videos illustrate the edits. The numerical
  checks use the linear scene before display processing.
- `--timing` needs timestamp queries. It measures 1920×1080 with two frames
  in flight, without texture readback or probe counters. Inspect frame
  times and the sample count, median, p95 and maximum per GPU group in
  `<route>-timings.json`. Keep the startup and edit frames in the trace.
  Compare the same device, backend, resolution and ray path. For a steady
  interior comparison use `bun scripts/tasks.ts bench --suite 3d --case dynamic-gi-interior --output target/after.json --compare target/before.json`
  with a previous run saved using `--output target/before.json`.

## What counts as a regression

The [measurement code](examples/support/lighting/measure.rs) selects the
receiver by raster instance ID and projected position. It rejects missing
receivers, invalid light or exposure, and missing contact occlusion.
Depth reconstruction counts visible surfaces outside the installed grids.
Only the tunnel intentionally extends past the camera's covered region.

| Scene | Independent signal |
| --- | --- |
| Door | A CPU ray integral predicts the colour reflected from a rectangular emitter. Closed leakage must settle below 1% of open red. Open RGB must be within one stop per channel, with at most 10% red drift over the late open samples. |
| Demolition | Remove and rebuild a static wall while a prop moves. Both rooms must start responding on opening and reach 90% of the late open wall mean within six frames of full opening. At most 10% of the light may remain six frames after closure. |
| Floors | The dark storey must receive at most 1% of the unobstructed direct red signal. Native controls move the lattice relative to slabs 1–25 cm thick, then remove each slab to prove the lower floor can receive light. |
| Tunnel | The road brightens as it leaves the roof shadow and exposure falls. Separate controls compare direct light with the Lambertian prediction and isolate the metallic reflection with the sun disabled. |
| Streaming | Follow two grids, unload a red room, shift the origin by 32,768 m and load a blue room at frame 160. The correct colour must reach the wall on the first frame of each room. |

For the two reference rooms, `wall_mean` and `wall_deviation` measure red
light across the wall interior, leaving half a metre clear of its edges.
Divide each sample by the exact parallel rectangle form factor times
albedo and emitted red radiance. A uniform response to the unobstructed
panel gives a ratio of one. For spatial error, subtract the visible fraction
of the panel at each point. The demolition scene calculates this by tracing
16×16 weighted segments against the box. The standard deviation of the
remaining error must stay below 20% of the measured mean after opening.
This catches patches even when the centre is correct.

The demolition replay also records `upper_wall`, the normalized red
brightness in three one-metre strips of the upper wall. The moving box
cannot shadow them. On frames 72–143 measure every consecutive pair
before tone mapping. In each strip, allow 1% RMS variation and no single
jump over 5% of the unobstructed reference. Below these strips the box
casts a moving shadow. Subtract the expected visible fraction and allow
at most a 10% jump in the remaining error (`lower_error`). Spatial error
alone can miss a patch that flickers in place.

The room reference projects uniform disk samples onto a cosine-weighted
hemisphere. Rays intersect the full door thickness and emitter in double
precision. The cutaway lining contributes no bounced light. A separate
half-open measurement must be closer to the partial integral than either
endpoint on each available ray path. Additional controls isolate all four
XeGTAO levels under uniform light and read the post-TAA wall across an
odd-sized resize and a camera cut.

## Using the same placement in a game

Pass the unsnapped centre in render coordinates. Choose half extents for
the playable region, keep spacing and dimensions fixed as it moves, and
install the finest grid first. For example, with a known finite centre,

```rust
let fine = DynamicGiVolume::covering(center, Vec3::new(2., 1.5, 2.), 0.5).unwrap();
let coarse = DynamicGiVolume::covering(center, Vec3::new(6., 3., 6.), 1.).unwrap();
scene.set_dynamic_gi_volumes(device, &[fine, coarse])?;
```

Handle invalid game-provided bounds and device limits at setup.
`scene.dynamic_gi_coverage(point)` returns the first enclosing snapped grid.
Visibility, probe startup and occlusion still determine how much light arrives.
For teleports, mark the camera cut and provide direct light or an appropriate
fill if the new surroundings must be visible from the first frame. A game
can also prepare its lighting before revealing the scene.

When a game exposes a new defect, reduce it to the smallest geometry and
movement that show it. Preserve the failing frame and a physical prediction
or a matched control in the shared route. These bounds cover the cases
above. They cannot guarantee every possible material, layout or device.
