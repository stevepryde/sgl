# Velox examples

Run from the SGL workspace root. The [native example](examples/velox_offscreen.rs)
uses only a GPU and a small in-memory scene. It writes a PNG, moves the
foreground out of view and reads back the result. The [browser example](examples/velox_browser.rs)
uses the same public API on `sgl-webgpu` in the [browser lane](../../specs/testing.md).

```sh
cargo run --locked -p sgl-velox-examples --example velox_offscreen
bun scripts/tasks.ts check-browser
```

## Thalassa

The [tour](examples/thalassa/main.rs) builds a scene, sets its
[style](examples/thalassa/style.wgsl) and drives [`sgl-velox`](../../crates/sgl-velox/README.md)
through a 48-second camera path. The native example owns asset loading,
capture, GPU timing and movie export. Only this example needs the Thalassa
assets. The renderer builds independently of both source repositories.

For a matching run, extract the versioned scene and reference art from a
local checkout of `stevepryde/sgl-tech`. The paths below assume a sibling
checkout. Alternatively, pass `--assets /path/to/assets/thalassa` directly.

```sh
mkdir -p target/thalassa
git -C ../sgl-tech archive e54a88d077ed53481c57767fc363ab71a90182237b7dca6ab2026fa2ebb57d97 \
  assets/thalassa art/thalassa.jpg | tar -x -C target/thalassa
cargo build --locked --release -p sgl-velox-examples --example thalassa
target/release/examples/thalassa --out target/tour --width 3840 --height 2160 --stills
target/release/examples/thalassa --out target/tour --width 3840 --height 2160 --film
target/release/examples/thalassa --out target/tour --bench
```

- `--still 25.333334` writes one PNG. Repeat the option for more times.
  `--stills` writes six views and uses FFmpeg on `PATH` to make a side-by-side
  if `art/thalassa.jpg` is present. The default extent is 1920 × 1080.
- `--film` pipes 1,440 native frames at 30 fps to FFmpeg with libx264 and AAC.
  It uses `score.wav` from the asset directory and writes a BT.709
  `thalassa_velox.mp4` and `film_timings.csv`. Use even dimensions.
- `--bench` needs GPU timestamp queries. At 1080p and 720p it warms each of
  the six views once and records 12 samples per view in `bench.csv`. It skips
  pixel readback and encoding. Wall time includes synchronization.

Use a fresh output directory to retain previous captures. Without `--out`,
the host creates a new directory under `target/runs`. See the
[source credits](../../crates/sgl-velox/PROVENANCE.md) and [MIT notice](LICENSE-Thalassa).
