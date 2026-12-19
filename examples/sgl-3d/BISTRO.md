# Amazon Lumberyard Bistro in SGL

Local-only native and WebGPU rendering benchmark using the Amazon Lumberyard Bistro exterior. All downloaded/prepared assets stay in ignored `target/`; never commit them.

## Quick start (native)

Requires [repo setup](../../CONTRIBUTING.md#setup) and Khronos [KTX-Software](https://github.com/KhronosGroup/KTX-Software/releases) `ktx` (tested 4.4.2; pass `--ktx /abs/path/to/ktx` if not on `PATH`). Downloads ~545 MiB from [qian-o/GLTF-Assets](https://github.com/qian-o/GLTF-Assets/tree/816a1d6533c55787b3fabc9b75660c0d0c57ebc6/Bistro) and prepares ~545 MiB + 96 MiB PMREM into `target/bistro/prepared/`:

```sh
bun scripts/prepare-bistro.ts
cargo run --release -p sgl-3d-examples --example bistro
```

- **Conversion fixes:** decodes Basis/UASTC to PNG (default max 1024 px; `--max-texture 2048` needs several GiB RAM), moves `*_Specular` green/blue channels to `metallicRoughnessTexture` (leaving zeroed red unused), reconstructs Z on XY-only normals, flips DirectX green-down maps to OpenGL green-up (preserving the 12 already-green-up sources in `GREEN_UP_SOURCES`), and bakes `san_giuseppe_bridge_4k.hdr` via Three's WebGPU `PMREMGenerator`. Optional `--occlusion derived` integrates periodic height-field horizon occlusion into ORM red on tiled power-of-two materials.
- **Native CLI flags:** `--asset FILE`, `--output DIR` (default `target/bistro/captures/`), `--view all|street|bike|overview|bevy|<fixture-cam>`, `--size WxH`, `--frames N` (total frames, `> 8`), `--warmup N`, `--exposure STOPS`, `--cascades 1..4`, `--aa taa|fsr3|smaa|off`, `--rect-light`, `--no-normal-maps`, `--no-gi`, `--no-ray-shadows`, `--no-cookies`, `--split`, `--settings FILE`, `--gi-volume FILE`, `--fixture FILE`, `--capture-probe FILE`, `--max-quality`.
- **`--max-quality`:** example bundle enabling Full res, FSR Native AA, 16× AF, Ultra AO, Full Velvet SSR, `All` WSR, HWRT, High RT shadows, 4 High cascades, bloom, and High GI (2,584 probes at 2 m spacing when no fixture supplies a volume; use `--frames >= 300`). Incompatible with `--settings` or `ray_data: "disabled"`.
- **Rough Bevy reference:** `--view bevy --max-quality --size 1280x766 --frames 90` (leave `--rect-light` off) approximates Bevy 0.19's Solari framing for visual comparison.

## Browser WebGPU benchmark & packages

Prepare a 512 px browser package (fits the 1 GiB browser load budget) and run Chromium WebGPU:

```sh
bun scripts/prepare-bistro.ts --max-texture 512 --output target/bistro-512
bun scripts/package-bistro-browser.ts --prepared target/bistro-512/prepared --environment target/bistro-512/prepared --output target/bistro-browser-512
bun scripts/tasks.ts measure-browser --bistro --frames 180 --view street --capture target/bistro-web/street.png --output target/bistro-web/street.json
```

- **Note on frame counts:** native `--frames` is *total* frames (including `--warmup`); browser `--frames` is *measured* frames *after* `--warmup` (so native `--frames 480 --warmup 360` matches browser `--warmup 360 --frames 120`).
- **Browser CLI flags:** `--asset-dir DIR`, `--fixture FILE`, `--compressed-manifest NAME`, `--ray-data disabled`, `--view`, `--size`, `--warmup`, `--frames`, `--exposure`, `--cascades`, `--aa taa|smaa|fsr3|off`, `--rect-light`, `--no-cookies`, `--no-normal-maps`, `--settings FILE`, `--skip-build`, `--observe-gi` (separate diagnostic run—adds overhead), `--split`, `--motion` (1/60 s sine X pan), `--sequence DIR` (32 PNGs over 192 frames), `--capture FILE`, `--output FILE`.
- **Generic fixtures:** `--fixture FILE` accepts any schema-1 descriptor (e.g., `fixtures/metal-rough-spheres.json`) with optional keys: `scale`, `compressed_images` (`bc7`/`etc2`/`astc4x4`), `ray_data`, `load_budget`, `dynamic_gi_volume`, `specular_probes`, `point_lights`, `spot_lights` (+ `cookie`), `rect_lights`, `fog_volumes`, `sky`, `local_exposure`, `transmissive_materials`, `diffuse_transmission_materials`, `ssr_receiver_materials`, `decals` (`"puddle"`), and per-camera `fog`, `sun.shadow`, `ambient_occlusion_radius`, `reflection_environment_intensity`.

### Quality & lean BC7 packages

Prepare `target/bistro-quality` (1024 px BC7 + sun-reduced HDRI) for `fixtures/bistro-quality.json` (1080p, TAA, 16× AF, Medium AO, 4 cascades, 2,592-probe Low GI, Medium contact shadows, 111 unshadowed point lights, ACES +0.6 EV):

```sh
bun scripts/prepare-bistro.ts --max-texture 1024 --output target/bistro-1024
python3 -m venv target/bistro-export-tools
target/bistro-export-tools/bin/python -m pip install numpy pillow opencv-python texture2ddecoder==1.0.6
target/bistro-export-tools/bin/python scripts/bistro-sun-reduced-environment.py --source target/bistro-1024/source/san_giuseppe_bridge_4k.hdr --original-environment target/bistro-1024/prepared --output target/bistro-derived-environment
bun scripts/bistro-environment.ts target/bistro-derived-environment/sun-reduced/san_giuseppe_bridge_4k-sun-reduced.hdr target/bistro-derived-environment/sun-reduced/pmrem-bake
target/bistro-export-tools/bin/python scripts/bistro-sun-reduced-environment.py --output target/bistro-derived-environment --finalize-pmrem
bun scripts/package-bistro-browser.ts --prepared target/bistro-1024/prepared --environment target/bistro-derived-environment/sun-reduced --output target/bistro-1024-rgba --deduplicate-images
cargo build --release -p sgl-3d-examples --example bistro_compress_mips
bun scripts/compress-bistro-browser.ts --prepared target/bistro-1024/prepared --rgba-package target/bistro-1024-rgba --output target/bistro-quality --ktx "$(command -v ktx)" --mips-tool target/release/examples/bistro_compress_mips --python target/bistro-export-tools/bin/python --format bc7 --threads 2
bun scripts/tasks.ts measure-browser --fixture examples/sgl-3d/fixtures/bistro-quality.json --asset-dir target/bistro-quality --view bevy --frames 120 --capture target/bistro-quality-runs/hero.png --output target/bistro-quality-runs/hero.json
```

For `target/bistro-lean` (512 px, `ray_data: "disabled"`, GI/contact shadows off), re-export 512 px via `cargo run --release -p sgl-3d-examples --example bistro_prepare -- --source target/bistro-1024/source --output target/bistro-512/prepared --max-texture 512` and repeat packaging/compression against `fixtures/bistro-lean.json`. Use `--format astc4x4` or `--format etc2` in a separate output for non-BC adapters.

### Authored recipes

- **Shadowed practical lights:** generate a separate recipe converting the 8 bulb materials to dielectric glass (`transmission = 1`, `metallic = 0`) with all 111 lights casting shadows (drops static probes):
  ```sh
  bun scripts/prepare-bistro-practical-lights.ts
  ```
- **Bistro Noir (`fixtures/bistro-noir.json`):** nighttime relight of `bike` (moonlight, warm rect strip, rim spot + fog volume, window-cookie spot). Toggle cookies with `--no-cookies`.

### Bistro Daylight

`fixtures/bistro-daylight.json` relights `bistro-quality` with a 78° sun (azimuth 220°, env yaw 3.0696), distance-started haze (`fog.start = 40 m`, `density = 0.004`, `length = 100 m`), diffuse transmission on 5 foliage materials, High soft shadows, sharpening, and a raised `overview` camera (`[-12, 16, 12]`). Contact shadows, local exposure, procedural sky, and glass SSR receivers are left off based on matched visual/timing A/B runs (`bistro-quality` remains the control):

```sh
cargo run --release -p sgl-3d-examples --example bistro -- --asset target/bistro-quality/BistroExterior.glb --fixture examples/sgl-3d/fixtures/bistro-daylight.json --view all --size 1920x1080 --frames 840 --warmup 720 --output target/bistro-daylight/daylight
bun scripts/tasks.ts measure-browser --fixture examples/sgl-3d/fixtures/bistro-daylight.json --asset-dir target/bistro-quality --view street --size 1920x1080 --warmup 720 --frames 120 --capture target/bistro-daylight/web/street.png --output target/bistro-daylight/web/street.json
```

### Bistro Daylight reflections

Uses half-resolution Crystal SSR and 4 local reflection probes (`street`, `terrace`, `arch`, `facades`, 2 m blend; `street` excludes the scooter). Probe payloads are generated content—capture natively and copy into `target/bistro-quality/` (recapture after changing probes, sun/lighting, or decals):

```sh
cargo run --release -p sgl-3d-examples --example bistro -- --asset target/bistro-quality/BistroExterior.glb --fixture examples/sgl-3d/fixtures/bistro-daylight.json --capture-probe examples/sgl-3d/fixtures/bistro-daylight.json --view street --size 1920x1080 --frames 840 --warmup 720 --output target/bistro-daylight/probes
cp target/bistro-daylight/probes/bistro-daylight-*-probe.rgba16 target/bistro-quality/
```

## Attribution and distribution

- **Amazon Lumberyard Bistro** (Amazon Lumberyard, July 2017, [NVIDIA ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro)), **CC BY 4.0**; glTF conversion by `qian-o/GLTF-Assets`. Preparation retains `LICENSE.txt`, `README.md`, and `SGL-ATTRIBUTION.txt`, and copies notices beside captures. Prepared assets remain CC BY 4.0.
- **San Giuseppe Bridge** ([Poly Haven](https://polyhaven.com/a/san_giuseppe_bridge), Greg Zaal), **CC0**. Three.js export tool is MIT (`THREE-LICENSE.txt`); Khronos `ktx` is an external tool.
