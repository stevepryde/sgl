# SGL render showcase — capture notes & credits

The [showcase website](https://sgl.inspiredjourneys.dev) hosts these renders and interactive A/B comparisons on Cloudflare; render binaries and third-party scene assets are not tracked in Git. See [showcase/README.md](../../showcase/README.md) to build or refresh captures.

Every still is an unretouched SGL3D capture—no AI generation, compositing, or post-capture colour grading. Images reflect authored scenes and settings, not library defaults or universal device performance claims.

## Thalassa Sanctum

Original procedural showcase built in Rust with SGL3D (native Metal on Apple Silicon), featuring Blender 5.2 assets, custom WGSL shaders, and synthesized 48 kHz spatial audio. First-party showcase material; original SGL demonstration scene.

## Bistro

- **Overview ([bistro-sunlit-4k.png](https://sgl.inspiredjourneys.dev/renders/bistro-sunlit-4k.png)):** 3840 × 2160 WebGPU capture (`bevy` camera in [bistro-quality.json](../../examples/sgl-3d/fixtures/bistro-quality.json), 720 warmup frames), 1024 px BC7 textures, TAA, 16× AF, Medium AO, four High cascades, 2,592-probe Low dynamic GI, ACES +0.6 EV, and 111 unshadowed local lights (no HWRT/SSR/WSR).
- **Current showcase captures:** [bistro-daylight.json](../../examples/sgl-3d/fixtures/bistro-daylight.json) (`bevy` and `bike` views, 78° sun, translucent foliage, 4 local reflection probes) with the showcase still-quality overlay (Ultra AO, Ultra GI, High soft shadows, 16× AF, sharpening, Long contact shadows, full-res Crystal SSR, `All` WSR). Each capture's JSON report records exact requested and effective settings.
- **Run it:** [Bistro example guide](../../examples/sgl-3d/BISTRO.md).
- **Credits & licence:** **Amazon Lumberyard Bistro** by Amazon, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([source conversion](https://github.com/qian-o/GLTF-Assets/tree/816a1d6533c55787b3fabc9b75660c0d0c57ebc6/Bistro); retained [BISTRO-LICENSE.txt](BISTRO-LICENSE.txt)). Environment: [San Giuseppe Bridge](https://polyhaven.com/a/san_giuseppe_bridge) by Greg Zaal / Poly Haven, CC0 (rotated and sun-reduced).

## Sponza

- **Overview ([sponza.png](https://sgl.inspiredjourneys.dev/renders/sponza.png)):** 1920 × 1080 full-resolution WebGPU capture (720 warmup + 60 measured frames), ACES +2.1 EV, 4,095 diffuse GI probes, and a locally captured HDR reflection probe for the covered gallery.
- **Run it:** [Sponza example guide](../../examples/sgl-3d/SPONZA.md).
- **Credits & licence:** **Frank Meinl and Anton Kaplanyan (2022), Intel Sample Library** ([source](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html)), with Sponza Addon Package Crew (Katica Putica, Cristiano Siqueira, Timothy Heath, Justin Prazen, Sebastian Herholz, Bruce Cherniak, Anton Kaplanyan) and reference photo by Katica Putica / Princino.photo. Retained [SPONZA-LICENSE.txt](SPONZA-LICENSE.txt) (CC BY 4.0 + Intel preamble). Environment: [Kloppenheim 05](https://polyhaven.com/a/kloppenheim_05) by Greg Zaal / Poly Haven, CC0.

*Third-party scene licences are separate from SGL's source-code licence.*
