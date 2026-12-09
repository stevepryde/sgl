# Contributing to SGL

AI coding agents write and maintain all of SGL and are its consumers; the
owner steers. A useful change
makes a concrete game task easier while preserving explicit ownership,
small public boundaries, and examples an agent can adapt.

Read [AGENTS.md](AGENTS.md), then the relevant [spec](specs/README.md) and
package guide. For game integration rather than library changes, start with
[Building games with SGL](docs/README.md).

## Setup

Run commands from the repository root. Install Rust through rustup, Bun,
and Node.js. [rust-toolchain.toml](rust-toolchain.toml) selects Rust, Clippy,
rustfmt, and the `wasm32-unknown-unknown` target.

```sh
bun install --frozen-lockfile
bunx playwright install chromium
```

Install the matching CLI with
`cargo install wasm-bindgen-cli --version VERSION --locked`, replacing
`VERSION` with the `wasm-bindgen` version locked in [Cargo.lock](Cargo.lock):
the CLI must match it exactly. It provides both
`wasm-bindgen` and `wasm-bindgen-test-runner`. Node.js runs the pure WASM tests. Playwright's
Chromium and a WebGPU-capable GPU run the browser lane. Native examples and
GPU tests need a supported graphics driver; Linux also needs the development
libraries used by winit and Gilrs, including the applicable window-system
libraries and libudev.

## Make a change

- Start with the existing implementation and a concrete consumer need:
  say when a game would use the change and what it adds over what SGL
  already gives ([D-76](specs/decisions.md)). A feature no game would
  plausibly use is not built.
  Preserve the game/library boundary in [architecture](specs/architecture.md).
  Plan a feature, setting, public type, port or refactor with the
  [architect skill](.claude/skills/sgl-architect/SKILL.md) before building it,
  and put its architecture fit in the issue.
- Breaking changes are an expected part of SGL's evolution. Prefer a clear
  API over compatibility shims, and give consumer agents actionable migration
  instructions in [CHANGELOG.md](CHANGELOG.md). Every consumer-visible change
  belongs under `Unreleased`, including behavior changes that still compile.
- Change the owning spec when behavior changes. Update package docs, agent
  guidance, and affected examples in the same change. Keep current guidance
  separate from the historical [decision log](specs/decisions.md).
- For SGL3D, follow its [architecture](specs/sgl3d-architecture.md) and
  [rendering development rules](specs/sgl3d.md#rendering-development).
  Keep licences and provenance with ported code. A change to a rendering
  feature lands with that feature's
  [scenario suite](specs/testing.md#sgl3d-scenario-harness) or extends it,
  and a suite says which situations it does not cover. A fix for a rendering
  defect adds the scenario that fails without it, at the lowest boundary that
  shows it: the frame when only the frame shows it.
- Library crates take the root `[workspace.lints]`. `sgl-input` and
  `sgl-webgpu` mirror its clippy table because they need `unsafe_code` denied
  rather than forbidden; `sgl-webgpu`'s port of wgpu's backend allows the
  pedantic group to keep upstream's code as written. `sgl-3d` and `sgl-post-fx` are exempt from clippy's pedantic
  group, as their manifests record; unsafe-code levels follow
  [stack](specs/stack.md).
- Add tests only for plausible defects with independent observable results.
  Follow [testing](specs/testing.md); source-text assertions and duplicated
  implementation logic do not establish correctness.

## Validate

Checks are tiered by cost ([D-54](specs/decisions.md)): several agents share
one machine, and a change that ends in the whole suite holds everyone up.

**For a change**, run what can fail because of it, by name, one run at a time:

```sh
cargo fmt --check
cargo clippy -p <crate you touched> --all-targets -- -D warnings
cargo test -p sgl-3d --lib -- <module path>      # e.g. stages::shadows::traced
cargo test -p sgl-3d-tests --test <suite> -- <scenario name>
```

Add `cargo check -p <crate> --target wasm32-unknown-unknown` for code the
browser runs, and the browser lane alone for a change about the browser:

```sh
bun scripts/tasks.ts check-browser
```

Say in the report exactly what was run. Repeat a run only if a later edit
could have invalidated it.

**The full check** runs once, before a release or over a batch of landed
changes, by whoever cuts the release or lands the batch, never per change:

```sh
bun scripts/tasks.ts check
```

It is licence notices, formatting, Clippy, every native test including the
long ones, release-mode networking and SGL3D shader tests, repository tooling tests, WASM
builds and tests, and the browser lane. A failure it finds is filed and
fixed like any defect.

Write tests to be cheap alone: each runs by name in seconds, ten at most.
A test that cannot be made cheap without losing its oracle is named
`long_…` and marked `#[ignore = "long: <why>, about <time>"]`; the full
check runs those. Long tests are capped at two minutes each alone and ten
minutes together: the full check stops the long lane at ten minutes and
fails. Split or shorten a test that needs more; do not raise the caps.

GPU tests are required on macOS. On other GPU-equipped hosts, set
`SGL_REQUIRE_GPU=1` when running checks. Report a missing tool, unavailable GPU,
or failing check precisely; do not describe skipped work as passing.
Mutation testing is a separate periodic audit, described in
[testing](specs/testing.md), not an extra submission gate.

For short, deterministic before/after performance measurements across 3D, 2D,
simulation, and optional browser WebGPU (outside `check`, run sequentially per
[D-54](specs/decisions.md)):

```sh
bun scripts/tasks.ts bench --output target/bench-before.json
bun scripts/tasks.ts bench --output target/bench-after.json --compare target/bench-before.json
```

Use `--suite 3d|2d|sim|browser`, `--case <substring>`, `--browser`, or
`--compare <before.json> <after.json>` to narrow runs or diff saved reports.
Write JSON reports only to ignored paths such as `target/`, never `docs/`.

For API documentation, run `cargo doc --workspace --no-deps`. Runnable entry
points are linked from the [consumer guide](docs/README.md).

## Deliver a change

Agents plan, implement, review and land every change ([D-50](specs/decisions.md),
[D-53](specs/decisions.md)). There is no pull request by default: open one
only where it adds something, such as work that needs a visible home while
unfinished, or a change the owner has asked to see before it lands.

1. **Plan.** The issue holds the plan and stays the record of why.
2. **Implement.** Work on a branch from the tip of `origin/main`. Run the
   focused checks ([Validate](#validate)) on the final commit, push the
   branch, and report what changed, the evidence, what was run, anything not
   done, and the commit.
3. **Review, in proportion.** A change that adds or alters a stage, a shared
   contract, a layer boundary or a public type (AR-9), and any other whose
   consequence or uncertainty warrants it, gets an independent agent's review
   of the pushed branch against the contracts (AR-10). A localized change
   that follows established patterns gets the landing agent's own reading of
   the diff. Findings are resolved on the branch.
4. **Land.** Merge `main` into the branch, repeat the checks that could have
   been invalidated, then put the change on `main` as one commit by
   fast-forward push. Its message is the record: what was wrong or wanted,
   what changed and why, the evidence, how it was reviewed, known limits, and
   `Closes #n`. Delete the branch. Never force-push `main`.

Keep result reports out of `docs/`; that directory holds maintained consumer
guidance.

## Cut a release

When the owner asks for a release, the agent does all of it, registry
publication included ([D-68](specs/decisions.md)). The version follows
[D-52](specs/decisions.md): breaking advances the minor version during `0.x`,
anything else the patch.

1. **Check.** The full check ([Validate](#validate)) has passed over what the
   release holds. Commits landed since that cannot have invalidated it need
   only their own focused checks.
2. **Prepare**, on a branch from the tip of `origin/main`. In
   [CHANGELOG.md](CHANGELOG.md), move the `Unreleased` entries into a
   `## X.Y.Z — YYYY-MM-DD` section under an empty `Unreleased`, merging
   entries that changed the same symbol, with an opening paragraph that says
   whether game code, data or settings must change. Set
   `workspace.package.version` and the nine internal requirements in the root
   `Cargo.toml`, then run `cargo update --workspace`: the lockfile changes
   only the workspace's own versions.
3. **Package.** `cargo publish --workspace --dry-run` passes on that tree.
4. **Land** it as one commit, `Release SGL X.Y.Z`, by fast-forward push. Its
   message says why the release is breaking or not and what was run.
5. **Tag** that commit `vX.Y.Z`, annotated `SGL X.Y.Z`, and push the tag.
6. **Publish** from that commit in a clean checkout:
   `cargo publish --workspace`. Cargo orders the nine crates and skips the
   unpublished companions. It uses the publishing machine's own Cargo login;
   never put a token in the repository.

A published version cannot be replaced. A defect found afterwards is fixed in
a new version, with its correction under `Unreleased`; released changelog
sections stay as written.

First-party changes use the repository's [MIT OR Apache-2.0 terms](LICENSE).
Third-party code keeps its original licence and attribution; follow
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) and the owning package's
provenance instructions. The notices cover copied/ported code and bundled
assets, not dependencies fetched separately by Cargo. When adding or removing
bundled material, update `licenses/upstreams.json` and run
`bun scripts/refresh-licenses.ts`. Preserve the original licence files and source
headers. Dependency/port changes also refresh the distribution bundle; follow
[the licensing workflow](docs/licensing.md).
