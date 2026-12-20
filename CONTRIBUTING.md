# Contributing to SGL

AI coding agents author, review, and maintain SGL under the owner's direction. Every change should serve a plausible game need while preserving explicit game ownership, small public APIs, and runnable examples.

Read [AGENTS.md](AGENTS.md), the owning [spec](specs/README.md), and the package README before editing. Building a game instead? Start at [docs/README.md](docs/README.md).

## Setup

Run commands from the repo root. Install Rust via `rustup` ([rust-toolchain.toml](rust-toolchain.toml) selects Rust, Clippy, rustfmt, and `wasm32-unknown-unknown`), plus Bun and Node.js:

```sh
bun install --frozen-lockfile
bunx playwright install chromium
cargo install wasm-bindgen-cli --version VERSION --locked  # exact version from Cargo.lock
```

Node.js runs pure WASM tests; Playwright Chromium + a WebGPU-capable GPU run the browser lane. Linux native builds also need `winit` window-system development libraries and `libudev` (for Gilrs).

## Make a change

- **Scope & planning:** confirm a real game need ([D-76](specs/decisions.md)) and respect the game/library boundary ([specs/architecture.md](specs/architecture.md)). Plan new features, settings, public types, ports, or refactors with [`.agents/skills/sgl-architect/SKILL.md`](.agents/skills/sgl-architect/SKILL.md) (GPT-6.3 Astra, with Gemini 4 Neon or Claude Fable as second opinion) and record the architecture fit in the issue.
- **Breaking changes:** prefer clean APIs over compatibility shims. Add a terse migration bullet under `Unreleased` in [CHANGELOG.md](CHANGELOG.md) for every consumer-visible change (including behaviour or default changes that still compile).
- **Same-change updates:** update the owning spec, package docs, `crates/sgl-3d/docs/` (for SGL3D changes), and affected examples together. Keep current docs separate from the historical [decision log](specs/decisions.md).
- **SGL3D rules:** follow [specs/sgl3d-architecture.md](specs/sgl3d-architecture.md) and [rendering development rules](specs/sgl3d.md#rendering-development). Keep licences and provenance with ported code, and add or extend the relevant [scenario suite](specs/testing.md#sgl3d-scenario-harness) for features and defect fixes.
- **Lints & tests:** crates inherit root `[workspace.lints]` (except documented exemptions in `sgl-input`, `sgl-webgpu`, `sgl-3d`, and `sgl-post-fx`; see [specs/stack.md](specs/stack.md)). Follow [specs/testing.md](specs/testing.md): test independent observable behaviour, not source text or duplicated logic.

## Validate

Checks are tiered by cost ([D-54](specs/decisions.md)); never run two heavy test runs concurrently on a shared machine.

**Per change** — run only what your change can break, sequentially:

```sh
cargo fmt --check
cargo clippy -p <crate> --all-targets -- -D warnings
cargo test -p <crate> --lib -- <module>
cargo test -p <crate>-tests --test <suite> -- <case>
```

For browser-facing changes, also run:

```sh
cargo check -p <crate> --target wasm32-unknown-unknown
bun scripts/tasks.ts check-browser
```

**Full check** — run once per release or landed batch (never per change):

```sh
bun scripts/tasks.ts check
```

This runs licence checks, formatting, Clippy, all native and `long_…` tests, release-mode net/shader tests, tooling tests, WASM builds/tests, and the browser lane.

- **Test budgets:** ordinary tests must run alone in `<10s`. Unavoidably slow tests use `long_…` + `#[ignore = "long: <why>, about <time>"]` (capped at 2 min each, 10 min total).
- **GPU tests:** required on macOS; set `SGL_REQUIRE_GPU=1` on other GPU hosts. Never report skipped checks as passing.
- **Benchmarks** (sequential, outside `check`; write reports only to ignored paths like `target/`, never `docs/`):

```sh
bun scripts/tasks.ts bench --output target/bench-before.json
bun scripts/tasks.ts bench --output target/bench-after.json --compare target/bench-before.json
```

Use `--suite 3d|2d|sim|browser`, `--case <substring>`, `--browser`, or `--compare <before.json> <after.json>`. Run `cargo doc --workspace --no-deps` for API docs.

## Deliver a change

Agents plan, implement, review, and land directly on `main` ([D-50](specs/decisions.md), [D-53](specs/decisions.md)). Open a PR only when it adds value (e.g., owner review requested or unfinished work needing visibility).

1. **Plan:** Astra with Neon or Fable second opinion; record in the issue.
2. **Implement:** branch from `origin/main`, run focused checks on the final commit, push, and report changes, checks run, and commit SHA.
3. **Review:** changes touching a stage, shared contract, layer boundary, or public type (`AR-9`) get an independent GPT-6.3 Astra review (`AR-10`); localized changes get the landing agent's diff review.
4. **Land:** rebase onto `origin/main`, re-run invalidated checks, fast-forward push one linear commit (`Closes #n` + summary, evidence, review, limits), and delete the branch. Never force-push `main`.

## Cut a release

Versioning follows [D-52](specs/decisions.md) (during `0.x`: breaking advances minor, non-breaking advances patch) and [D-68](specs/decisions.md):

1. **Check:** ensure `bun scripts/tasks.ts check` passed on the release contents (plus focused checks for any later commits that cannot invalidate it).
2. **Prepare** on a branch from `origin/main`: move `Unreleased` entries in [CHANGELOG.md](CHANGELOG.md) into `## X.Y.Z — YYYY-MM-DD` (with an opening note on whether game code/data/settings must change), bump `workspace.package.version` and every internal dependency in root `Cargo.toml`, and run `cargo update --workspace`.
3. **Package:** verify `cargo publish --workspace --dry-run`.
4. **Land:** fast-forward push one commit (`Release SGL X.Y.Z`).
5. **Tag:** create and push annotated tag `vX.Y.Z` (`SGL X.Y.Z`).
6. **Publish:** from a clean checkout of that tag, run `cargo publish --workspace` (using the machine's Cargo login; never commit tokens).

Never replace a published version or edit released changelog sections.

## Licensing

First-party code uses [MIT OR Apache-2.0](LICENSE). Ported third-party code keeps its original licence, headers, and entry in [licenses/upstreams.json](licenses/upstreams.json); refresh notices with `bun scripts/refresh-licenses.ts` and `bun scripts/distribution-notices.ts DISTRIBUTION_NOTICES.txt --workspace --all-features` per [docs/licensing.md](docs/licensing.md).
