import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { beforeAll, expect, test } from "bun:test";

import {
  buildFeatures,
  cargoMetadata,
  checkSgl3dLayerBoundaries,
  duplicateVersions,
  hostTriple,
  normalDependencies,
  type ResolvedMetadata,
} from "./dependency-boundaries";

const GPU = ["wgpu", "winit", "sgl-webgpu"];
const SGL = [
  "sgl-core",
  "sgl-capture",
  "sgl-physics",
  "sgl-net",
  "sgl-2d",
  "sgl-audio",
  "sgl-input",
  "sgl-3d",
  "sgl-velox",
  "sgl-wgsl",
  "sgl-post-fx",
];
const NET_IO = ["tungstenite", "getrandom", "mio", "socket2", "web-sys"];

// What each crate must never link, on any target. Every entry is a spec
// requirement: architecture.md 3-4, netcode.md acceptance, rendering.md
// acceptance, core.md 1, physics.md 1, and D-75 for sgl-webgpu.
const forbidden: Record<string, string[]> = {
  "sgl-core": ["sgl-net", "sgl-2d", "sgl-audio", ...GPU, ...NET_IO, "image", "fontdue"],
  "sgl-capture": [
    "sgl-core",
    "sgl-physics",
    "sgl-net",
    "sgl-2d",
    "sgl-audio",
    "sgl-input",
    "sgl-3d",
    "sgl-post-fx",
    ...GPU,
    ...NET_IO,
    "image",
    "fontdue",
  ],
  "sgl-physics": [
    "sgl-net",
    "sgl-2d",
    "sgl-audio",
    "sgl-input",
    "sgl-3d",
    "sgl-post-fx",
    ...GPU,
    ...NET_IO,
    "image",
    "fontdue",
  ],
  "sgl-net": ["sgl-2d", "sgl-core", "sgl-audio", ...GPU, "image", "fontdue"],
  "sgl-2d": ["sgl-net", "tungstenite"],
  "sgl-audio": [
    "sgl-net",
    "sgl-2d",
    "sgl-physics",
    "sgl-input",
    "sgl-3d",
    "sgl-post-fx",
    ...GPU,
    "tungstenite",
    "mio",
    "socket2",
    "image",
    "fontdue",
  ],
  "sgl-direct-game": ["sgl-net"],
  "sgl-3d": ["sgl-velox"],
  "sgl-wgsl": [...GPU, "sgl-3d", "sgl-velox"],
  "sgl-velox": ["sgl-3d", "sgl-2d", "sgl-input", "sgl-net", "sgl-audio", "sgl-physics", "winit"],
  "sgl-webgpu": SGL,
  "sgl-post-fx": ["sgl-webgpu"],
};

let host: ResolvedMetadata;
let wasm: ResolvedMetadata;

beforeAll(async () => {
  [host, wasm] = await Promise.all([
    hostTriple().then(cargoMetadata),
    cargoMetadata("wasm32-unknown-unknown"),
  ]);
});

for (const [crate, banned] of Object.entries(forbidden)) {
  test(`${crate} links none of ${banned.join(", ")} on native or wasm32`, () => {
    for (const [platform, metadata] of [
      ["native", host],
      ["wasm32", wasm],
    ] as const) {
      const reached = normalDependencies(metadata, crate);
      const hits = banned.filter((name) => reached.has(name));
      expect(hits, `${crate} on ${platform}`).toEqual([]);
    }
  });
}

test("sgl-net on wasm32 links no native socket or entropy crates", () => {
  const reached = normalDependencies(wasm, "sgl-net");
  expect(["tungstenite", "getrandom"].filter((n) => reached.has(n))).toEqual([]);
});

// SGL3D, Velox and the 2D client share one wgpu device API and one set of
// browser bindings; a second version of either would not interoperate.
test("the workspace resolves one version of wgpu and wasm-bindgen", () => {
  const dupes = duplicateVersions(host);
  expect(["wgpu", "wasm-bindgen"].filter((n) => dupes.has(n))).toEqual([]);
});

// The checker must be able to see a real edge, or the tests above would pass
// on an empty graph. sgl-2d links wgpu natively by design (stack.md).
test("the checker sees sgl-2d's wgpu edge", () => {
  expect(normalDependencies(host, "sgl-2d").has("wgpu")).toBe(true);
  expect(normalDependencies(wasm, "sgl-2d").has("web-sys")).toBe(true);
});

// D-75: wgpu's `custom` feature costs native wgpu its devirtualised dispatch,
// so only the browser build, where sgl-webgpu plugs in, may enable it.
test("wgpu has its custom-backend feature on wasm32 only", async () => {
  const [native, browser] = await Promise.all([
    hostTriple().then((triple) => buildFeatures("wgpu", triple)),
    buildFeatures("wgpu", "wasm32-unknown-unknown"),
  ]);
  expect(native.has("custom"), "native").toBe(false);
  expect(browser.has("custom"), "wasm32").toBe(true);
});

// AR-1 (sgl3d-architecture.md): content -> shading -> scene -> view -> stages -> renderer,
// content links no wgpu, and no stage reaches into another stage.
test("sgl-3d obeys AR-1 one-way layer order and stage isolation", () => {
  const srcRoot = resolve(import.meta.dir, "../crates/sgl-3d/src");
  const report = checkSgl3dLayerBoundaries(srcRoot);
  expect(report.violations).toEqual([]);
  // Non-vacuity: verify the module-tree walker sees every downward layer step.
  for (const edge of [
    "renderer->stages",
    "stages->view",
    "view->scene",
    "scene->shading",
    "shading->content",
  ]) {
    expect(report.layerEdges.has(edge), `expected edge ${edge}`).toBe(true);
  }
});

test("sgl-3d AR-1 checker catches upward layer, cross-stage, re-export, and content-wgpu breaches", () => {
  const dir = mkdtempSync(join(tmpdir(), "sgl3d-ar1-"));
  try {
    mkdirSync(join(dir, "stages"), { recursive: true });
    writeFileSync(
      join(dir, "lib.rs"),
      `
      mod content;
      mod shading;
      mod scene;
      mod view;
      mod stages;
      mod renderer;
      pub use renderer::Renderer;
      `,
    );
    writeFileSync(join(dir, "content.rs"), `pub fn bad(d: &wgpu::Device) {}`);
    writeFileSync(
      join(dir, "shading.rs"),
      `
      use crate::scene::SceneThing;
      use crate::Renderer;
      #[cfg(test)]
      mod tests { use crate::renderer::Renderer; }
      `,
    );
    writeFileSync(join(dir, "scene.rs"), `pub struct SceneThing;`);
    writeFileSync(join(dir, "view.rs"), ``);
    writeFileSync(join(dir, "stages", "mod.rs"), `pub mod fog; pub mod post;`);
    writeFileSync(join(dir, "stages", "fog.rs"), `use super::post::PostThing;`);
    writeFileSync(join(dir, "stages", "post.rs"), `pub struct PostThing;`);
    writeFileSync(join(dir, "renderer.rs"), `pub struct Renderer;`);

    const { violations } = checkSgl3dLayerBoundaries(dir);
    expect(violations.some((v) => v.includes("content.rs") && v.includes("wgpu"))).toBe(true);
    expect(violations.some((v) => v.includes("shading -> scene"))).toBe(true);
    expect(violations.some((v) => v.includes("shading -> renderer"))).toBe(true);
    expect(violations.some((v) => v.includes("stages::fog -> stages::post"))).toBe(true);
    // The #[cfg(test)] block inside shading.rs must only produce the non-test violation once.
    expect(violations.filter((v) => v.includes("shading -> renderer")).length).toBe(1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
