# SGL render showcase

Static gallery for [sgl.inspiredjourneys.dev](https://sgl.inspiredjourneys.dev) hosting unretouched SGL3D captures, 4K stills, interactive split/toggle A/B comparisons, capture reports, and scene licences. It runs with zero runtime dependencies or backend on Cloudflare Workers Static Assets ([wrangler.jsonc](wrangler.jsonc)).

## Build and develop

From the repo root (requires Bun and Wrangler):

```sh
bun install --frozen-lockfile
bun scripts/showcase-build.ts
wrangler dev --config showcase/wrangler.jsonc
```

`showcase-build.ts` writes `target/showcase/site/` from [catalog.json](catalog.json). Site-only builds reuse currently published captures and cache historical renders in `.cache/showcase/` (both ignored by Git).

## Capture and build

Requires the [browser setup](../CONTRIBUTING.md#setup), `cwebp`, prepared [Bistro](../examples/sgl-3d/BISTRO.md) assets at `target/bistro-quality` (including its [Bistro Daylight](../examples/sgl-3d/BISTRO.md#bistro-daylight) [local reflection probes](../examples/sgl-3d/BISTRO.md#bistro-daylight-reflections)), and prepared [Sponza](../examples/sgl-3d/SPONZA.md) assets at `.cache/sponza/prepared` (with `sponza-gallery.json` and gallery probes from `bun scripts/prepare-sponza-gallery.ts`).

```sh
bun scripts/showcase-capture.ts
```

Pass `--bistro-assets DIR` and `--sponza-assets DIR` to override paths. The harness builds the release WebGPU example, applies a single still-quality overlay (Ultra AO, Ultra GI, High soft shadows, 16× AF, sharpening, Long contact shadows, full-res Crystal SSR, and `All` world-space reflections) to each baseline and A/B comparison (720 warmup + 60 measured frames at 1080p, plus a 4K Bistro overview), and writes PNGs, WebP thumbnails, and JSON reports to `target/showcase/site/renders/current/`. Failed runs keep logs in `target/showcase/capture-*/`.

## Add a scene or comparison

1. Prepare an explicitly licensed glTF scene outside Git ([Bistro](../examples/sgl-3d/BISTRO.md) or [Sponza](../examples/sgl-3d/SPONZA.md) workflow) and keep original licences under `assets/showcase/`.
2. Add the fixture, asset path, and camera to [scripts/showcase-capture.ts](../scripts/showcase-capture.ts) (all compared features must be on in the baseline; `shadow_quality` has no `Off`).
3. Register the scene in [catalog.json](catalog.json) with `/renders/current/<scene>/` media/report paths and add a credits page under `showcase/credits/`.
4. Run the harness, inspect PNGs and JSON reports (keep PNGs below Cloudflare's [Static Assets file size limit](https://developers.cloudflare.com/workers/platform/limits/#static-assets) without silently degrading quality), and run `bun test scripts/showcase.test.ts`.

## Publish

Requires `spdeploy`, Bun, `curl`, and authenticated Wrangler (never commit plaintext tokens or `.env` files):

```sh
spdeploy --operation deploy --no-ui           # website-only (reuses published captures)
spdeploy --operation refresh --dry-run --no-ui # preview full capture + deploy
spdeploy --operation refresh --no-ui           # recapture and publish (optional --var bistro_assets=… --var sponza_assets=…)
```

Keep historical render URLs in `catalog.json`'s `retainedRenders` so existing links (including README image URLs) never break. Git tracks site source, metadata, and licences; Cloudflare hosts the binaries.
