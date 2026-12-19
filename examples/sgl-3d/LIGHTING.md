# Lighting regression suite

Five self-contained 272-frame (60 Hz) scenes exercising dynamic GI, cascades, emitters, AO, and `move_origin` across native tests ([scenario_lighting.rs](../../tests/sgl-3d/tests/scenario_lighting.rs)), WebGPU ([browser_smoke.rs](examples/browser_smoke.rs)), and native replay ([lighting.rs](examples/lighting.rs)). No external assets required.

## Run checks & reproduce failures

```sh
# Regression tests (native + browser):
SGL_REQUIRE_GPU=1 cargo test -p sgl-3d-tests --test scenario_lighting --test scenario_dynamic_gi_cascades --test scenario_dynamic_gi_emitters -- --test-threads=1
bun scripts/tasks.ts check-browser

# Native replay / profiling / video:
cargo build --release -p sgl-3d-examples --example lighting
target/release/examples/lighting --output target/lighting                       # 96x64 JSON metrics + bounds checks
target/release/examples/lighting --hardware-ray-tracing --output target/lighting-rt
target/release/examples/lighting --video --output target/lighting-replay        # 576x384 FFmpeg MP4s
target/release/examples/lighting --timing --output target/lighting              # 1080p GPU timestamps
```

Filter one scene with `--route door|floors|tunnel|demolition|streaming`. For steady interior GI timings, compare `bun scripts/tasks.ts bench --suite 3d --case dynamic-gi-interior --output target/after.json --compare target/before.json`.

## Regression oracles

Measurement code: [`examples/support/lighting/measure.rs`](examples/support/lighting/measure.rs). Checks linear pre-tone-map RGB, exposure, AO visibility, reflections, and surface coverage (fails on violated bounds or exhausted ray traversals):

| Route | Independent oracle |
| --- | --- |
| `door` | Exact double-precision CPU hemisphere ray integral of a rectangular emitter: closed leakage `< 1%` of open red; open RGB within 1 stop/channel (`<= 10%` late red drift); half-open strictly closer to partial integral than either endpoint. |
| `demolition` | Static wall removal/rebuild + moving blocker: rooms reach `>= 90%` of late open mean within 6 frames of opening and `<= 10%` within 6 frames of closing; spatial std-dev `< 20%`; unshadowed `upper_wall` strips `<= 1%` RMS / `<= 5%` jump; shadowed `lower_error` `<= 10%` jump. |
| `floors` | Dark storey receives `<= 1%` unobstructed direct red across 1–25 cm slabs (control removes slabs to verify light arrives). |
| `tunnel` | Road brightens and exposure drops exiting roof shadow; separate controls check direct Lambertian response and sun-off metallic reflection. |
| `streaming` | Unload red room, `move_origin` by 32,768 m, load blue room at frame 160; correct bounce colour arrives on frame 1 of each room. |

Additional controls test all 4 XeGTAO levels and post-TAA stability across odd-sized resize and camera cut.

## Recommended game GI placement

Install finest cascade first with fixed extents/spacing and unsnapped render-space centres:

```rust,ignore
let fine = DynamicGiVolume::covering(center, Vec3::new(2., 1.5, 2.), 0.5).unwrap();
let coarse = DynamicGiVolume::covering(center, Vec3::new(6., 3., 6.), 1.).unwrap();
scene.set_dynamic_gi_volumes(device, &[fine, coarse])?;
```

Check `scene.dynamic_gi_coverage(point)`, mark teleports with `camera_cut`, and keep direct light or fill available on first frame after a cut.
