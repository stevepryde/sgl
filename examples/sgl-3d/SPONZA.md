# Intel Sponza with Colorful Curtains

Optional, local-only 5.74M-triangle lighting workload combining Intel's Sponza base scene and Colorful Curtains add-on via the shared native `bistro` example and `measure-browser` runner. Never commit downloads, prepared files, or captures.

## Setup & preparation

Requires [repo setup](../../CONTRIBUTING.md#setup), Python 3, and `curl` (~4.45 GiB downloads + ~7.8 GiB extracted in ignored `.cache/sponza/`, plus several GiB RAM at render time):

```sh
bun scripts/prepare-sponza.ts                          # fetch, verify SHA-256, export 512 px GLB
bun scripts/prepare-sponza.ts --fetch-only             # download only
bun scripts/prepare-sponza.ts --offline --max-texture 1024  # re-export from cache
bun scripts/prepare-sponza.ts --cache /abs/path --max-texture 512
```

Preparation merges both archives into one GLB, resizes colour/emission in linear premultiplied light, keeps data maps linear, and flips Intel's DirectX green-down normals to OpenGL green-up. Verify prep tooling without downloading via `bun test scripts/prepare-sponza*.test.ts` and `cargo test -p sgl-3d-examples --example sponza_prepare --example sponza_environment`.

## Sunlit courtyard & lamps recipes

Prepare 1024 px textures + the included CC0 `kloppenheim_05_4k.hdr` sky (sun lobe removed into an analytic directional light, rotated 3.58 rad; requires Chromium WebGPU for Three's PMREM bake):

```sh
bun scripts/prepare-sponza.ts --offline --max-texture 1024
bun scripts/prepare-sponza-lighting.ts
bun scripts/tasks.ts measure-browser \
  --fixture examples/sgl-3d/fixtures/sponza-sunlit.json \
  --asset-dir .cache/sponza/prepared --view hero \
  --size 1920x1080 --frames 60 --warmup 720 \
  --capture .cache/sponza/captures/sunlit/hero.png \
  --output .cache/sponza/captures/sunlit/hero.json
```

- **`sponza-sunlit.json`:** `hero`, `balcony`, `curtains` views; +2.1 EV, ACES, local exposure (`0.75` highlight / `0.45` shadow), TAA, High AO, High GI (4,095 probes at 2 m spacing enclosing the full building `[-18,-2,-11]..[22,22,17]`), 3 High cascades, 16× AF, Full res.
- **`sponza-lamps.json`:** adds 22 shadow-casting warm point lights at source lamp positions (16 cd, 6 m range, 0.07 m radius).
- **Native match:** run `cargo run --release -p sgl-3d-examples --example bistro -- --asset .cache/sponza/prepared/Sponza.glb --fixture examples/sgl-3d/fixtures/sponza-sunlit.json --view hero --size 1920x1080 --frames 780 --warmup 720 --output ...` (native `--frames` is total frames; add `--split` to isolate split depth/lighting passes).

## Covered-gallery reflections

Dynamic GI sky-visibility occlusion darkens sky specular inside the covered galleries, so 9 wing-fitted 64 px HDR local reflection probes ([`sponza-gallery-probes.json`](fixtures/sponza-gallery-probes.json)) are captured natively and written with derived `.cache/sponza/prepared/sponza-gallery.json`:

```sh
bun scripts/prepare-sponza-gallery.ts
bun scripts/tasks.ts measure-browser \
  --fixture .cache/sponza/prepared/sponza-gallery.json \
  --asset-dir .cache/sponza/prepared --view hero \
  --size 1920x1080 --frames 60 --warmup 720 \
  --capture .cache/sponza/captures/gallery/hero.png \
  --output .cache/sponza/captures/gallery/hero.json
```

Re-run deliberately after scene or lighting edits (not calibrated for `sponza-lamps.json`).

## Neutral baselines

`sponza-daylight.json` (`ray_data: "disabled"`) and `sponza-gi.json` (952-probe atrium GI; use `--warmup 180`) use a uniform 0.125 neutral environment with zero HDR download:

```sh
cargo run --release -p sgl-3d-examples --example bistro -- --asset .cache/sponza/prepared/Sponza.glb --fixture examples/sgl-3d/fixtures/sponza-daylight.json --view all --size 1280x720 --frames 120 --warmup 60 --output .cache/sponza/captures/native-daylight
bun scripts/tasks.ts measure-browser --fixture examples/sgl-3d/fixtures/sponza-daylight.json --asset-dir .cache/sponza/prepared --view atrium --size 1280x720 --frames 60 --warmup 60 --capture .cache/sponza/captures/browser-daylight/atrium.png --output .cache/sponza/captures/browser-daylight/atrium.json
```

Use `--observe-gi` only in separate diagnostic runs.

## Sources and licence caution

- **Intel Sample Library** ([page](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html)): [base scene](https://cdrdv2.intel.com/v1/dl/getContent/830833) and [Colorful Curtains](https://cdrdv2.intel.com/v1/dl/getContent/726650) (pinned SHA-256s in [`scripts/sponza-sources.json`](../../scripts/sponza-sources.json)). Credits: Frank Meinl, Anton Kaplanyan, and the Sponza Addon Package Crew. Original `credits_license.txt` files are retained verbatim as `BASE-LICENSE.txt` and `CURTAINS-LICENSE.txt`.
- **Caution:** archives carry CC BY 4.0 alongside a restrictive preamble limiting personal/educational and commercial use. For local evaluation only—clarify terms with Intel before redistributing and never commit assets to Git, published crates, or hosted demos.
- **Sky:** [Kloppenheim 05](https://polyhaven.com/a/kloppenheim_05) by Greg Zaal / Poly Haven, CC0.
