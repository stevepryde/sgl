# Agent instructions

SGL (Steve's Game Library) is written, maintained, and consumed solely by AI
coding agents; the owner steers and writes none of it (`D-50`). Never assume a
person authors code, assets, or interactive tool outputs, or performs manual
checks. Keep APIs explicit, docs short and navigable, and examples runnable
without access to consuming games or a maintainer's machine.

SGL is offered as-is with no guarantee of correctness or maintenance and no
support (`D-51`); add no promises or process for outside users.

## Core boundary

- **Library, never an engine.** A game imports SGL crates and owns its
  executable, window/canvas, event loop, composition, Rust gameplay logic, and
  RON data. Do not call SGL an engine or build an engine host on top of it.
- **Plausible game use required (`D-47`, `D-49`, `D-76`).** Any reusable
  capability may join SGL once planned by `sgl-architect`, provided a game would
  plausibly use it and it adds something SGL lacks. Decline or delete features
  whose honest game use is "probably never".
- **Native and browser (`wasm32` + WebGPU) are both first-class (`D-27`, `D-48`).**
  Native takes every feature the device supports and is never held back for the
  web; the web takes every feature WebGPU supports (`sgl-webgpu`) and falls back
  or omits only what WebGPU cannot run — never leave a portable feature
  native-only for convenience. `sgl-2d` renders 2D games and HUDs/UI over 3D.

## Model routing

- **GPT-6.3 Astra** (`gpt-6.3-astra`) handles architecture planning (`Mode 1`),
  design decisions (`specs/decisions.md`), spec amendments (`AR-9`), and
  independent architecture reviews (`AR-10`, `Mode 2`).
- **Gemini 4 Neon (`gemini-4-neon`)** or **Claude Fable 5.2 (`claude-fable-5-2`)**
  provides the second opinion on architecture plans, and **Gemini 4 Neon**
  handles implementation, bug fixes, tests, doc updates, and bounded refactors
  from a settled plan or issue.
- Use the `sgl-architect` skill for change plans and architecture passes.
  Send planning and review requests to Astra, and get a second opinion from
  Neon or Fable.

## Read by task

| Task | Read |
| --- | --- |
| Plan a feature/setting/API/stage/crate/port/refactor, or run an architecture pass | [`sgl-architect` skill](.agents/skills/sgl-architect/SKILL.md), [audit log](specs/audits.md) |
| Change SGL | [Contributing](CONTRIBUTING.md), [architecture](specs/architecture.md), owning contract in [spec index](specs/README.md) |
| Touch temporal history, reprojection, or motion vectors | [Temporal history register](specs/sgl3d-history.md) (update affected entry in the same change) |
| Build or update a consuming game | [Consumer guide](docs/README.md), [SGL3D agent guide](crates/sgl-3d/docs/README.md), [CHANGELOG.md](CHANGELOG.md) |

## Workflow, checks, and workspace rules

- **Test each feature in layers.** Follow [independent checks](specs/testing.md#independent-checks).
  Start with the smallest separately observable operation. For stateful
  algorithms, check each transition and output one tick at a time. For
  rendering, check individual rays and pixels before filtering or reduction.
  Game captures help reproduce defects. Correctness must be testable without a game.
- **Tiered checks (`D-54`, [Contributing](CONTRIBUTING.md#validate)):** run only
  checks that can fail from your change, by name (`cargo fmt --check`,
  `cargo clippy -p <crate> --all-targets -- -D warnings`, targeted module and
  scenario tests, plus `wasm32` check or `bun scripts/tasks.ts check-browser`
  when browser code is affected). Never run `bun scripts/tasks.ts check` per
  change (batch/release only), and never run two heavy test runs concurrently on
  this shared machine.
- **Test budgets:** every ordinary test runs alone by name in `<10s`. Tests that
  cannot be made cheap without losing their oracle are named `long_…` with
  `#[ignore = "long: <why>, about <time>"]` (capped at 2 min each, 10 min total
  in the full check; split or shorten rather than raising caps).
- **Delivery:** close tickets when focused checks pass; never gate on owner
  sign-off. Keep result reports and inventories out of `docs/`. Land directly on
  `main` as one linear commit per issue after proportional review
  ([Contributing](CONTRIBUTING.md#deliver-a-change)); open a PR only when it
  adds value.
- **Workspace manifests:** all ten library crates share
  `workspace.package.version` and inherit dependencies from root
  `[workspace.dependencies]` (`workspace = true`). Keep `wgpu`, `naga`,
  `wasm-bindgen*`, `js-sys`, and `web-sys` as caret ranges; keep diagnostics
  self dev-dependencies path-only; keep integration tests and examples in
  unpublished `tests/<crate>` and `examples/<crate>` packages. Do not duplicate
  current dependency versions in prose.
- **Prepared assets:** reflection probe captures and prepared exports are explicit
  content. Never add source/lockfile hashes, fingerprints, or automatic
  staleness rejection; runtime checks stop at format version and structural
  compatibility.

## Compatibility, docs, and licensing

- **Coherence over compatibility:** break APIs, behavior, and formats cleanly;
  never add compatibility shims, parallel paths, or dead options.
- **Same-change updates:** update the owning spec, package `README.md`,
  `crates/sgl-3d/docs/` (for any SGL3D feature, setting, default, preset, or
  frame-workflow change), and affected examples together.
- **Changelog:** add one terse bullet under `Unreleased` in
  [CHANGELOG.md](CHANGELOG.md) for every consumer-visible API, behavior,
  default, format, or `GpuTiming` group change (`crate`/symbol, old → new in a
  clause, 1-line migration or `"No game-code changes are needed."`). Omit
  rationale, timings, sources, and internal-only refactors/speedups.
- **Semver & releases (`D-52`, `D-68`, [Contributing](CONTRIBUTING.md#cut-a-release)):**
  during `0.x`, changes requiring game code/data/settings edits advance minor;
  all other additions and fixes advance patch. Consuming games pin one shared
  version + `Cargo.lock` (or one Git `rev`).
- **Licensing (`D-51`, [docs/licensing.md](docs/licensing.md)):** code stays
  MIT-compatible with exact attribution. Preserve original copyright notices and
  provenance headers. When updating a port, update `licenses/upstreams.json` to
  the actual revision and run `bun scripts/refresh-licenses.ts` (never replace a
  retained licence merely because upstream `main` changed). When dependencies or
  ports change, run
  `bun scripts/distribution-notices.ts DISTRIBUTION_NOTICES.txt --workspace --all-features`.
  Consuming games follow [game-agent rules](docs/licensing.md#instructions-for-game-agents).

## Rendering and GPU rules (`sgl-3d`, `sgl-post-fx`, `sgl-2d`, `sgl-webgpu`)

- **Zero steady-state frame allocations (`AR-14`, `D-144`):** once warmed up at a
  resolution, feature set, and high-water mark, render hot paths perform zero
  SGL-side CPU heap allocations (`Vec`, `HashMap`, `String`/`format!`, `Box`,
  `Arc`, `slice::sort_by` scratch) and zero GPU resource, view, or bind-group
  creations. Reuse `.clear()` scratch buffers, stack arrays, and parity-cached
  bind groups; drop replaced GPU views on resize or feature disable.
- **Bounded WGSL loops (`AR-12`):** every GPU `loop`, `while`, and `for` must
  have a named compile-time iteration cap that buffer data/lengths cannot raise
  (nested walks share one invocation budget), with its margin explained and a
  safe fallback on exhaustion.
- **SGL3D architecture ([`specs/sgl3d-architecture.md`](specs/sgl3d-architecture.md), `AR-1`–`AR-14`):**
  one-way layers (`content → shading → scene → view → stages → renderer`), one
  stage order, thin `renderer`, one owner per layout/encoding/formula,
  `Compiled` pipeline job slots (`AR-13`), typed boundaries, nothing
  game-specific. State architectural fit before coding; if a change alters a
  stage, shared contract, layer boundary, or public type (`AR-9`), amend the
  spec first and resolve an independent GPT-6.3 Astra review (`AR-10`).
- **Settings (`S3D-6`):** games choose *what* and *how much* (on/off and level,
  with defaults), never *how* (algorithms and internal thresholds stay in
  SGL3D). Correctness fixes and shading conventions are never settings.
- **Port proven code, never guess (`RD-1`–`RD-7` in [`specs/sgl3d.md`](specs/sgl3d.md)):**
  build in roadmap order. Before changing rendering, check vendored upstreams
  (DiligentFX, FidelityFX) and permissive engines (Wicked, Bevy, Godot,
  Filament, Diligent, XeGTAO) plus papers and GPU vendor docs. Never copy from
  Unity's Graphics repository, Unreal, or GPL sources, and never tune constants
  to pass tests. Measure improvements against the ported baseline (per-pass
  `GpuTiming` + independent mathematical/scenario oracles, never
  image-interpretation tests; the owner judges look), record a decision, and
  delete superseded paths.
- **Effect crates:** `crates/sgl-post-fx` evolves under `RD-2` with no SGL3D
  dependency and records provenance in `PROVENANCE.md`. FSR3 upscaling comes
  from published `sp-fidelity` crates in `[workspace.dependencies]`; fix
  integration in SGL3D's stage.
