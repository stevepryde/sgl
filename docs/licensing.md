# Shipping licence notices

MIT and Apache-2.0 allow closed-source commercial games, provided applicable licence texts and distinct copyright notices are preserved in the distributed build (normally as a text file, not an on-screen credit or source disclosure). See [MIT](https://opensource.org/license/mit) and [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Generate notices for a game

[DISTRIBUTION_NOTICES.txt](../DISTRIBUTION_NOTICES.txt) is a snapshot for SGL's own workspace only. Generate a game-specific bundle from the game's locked dependencies, features, and target triples:

```sh
# Install once (dev tool, not a game dependency):
cargo install cargo-about --features cli --locked

# Run from the game directory using the matching SGL checkout:
bun /path/to/sgl/scripts/distribution-notices.ts THIRD_PARTY_NOTICES.txt \
  --manifest-path Cargo.toml --target x86_64-pc-windows-msvc
```

- Pass the exact release `--target` triple(s) and `--features` / `--no-default-features` flags (use the game's manifest, not `--workspace`, and set `publish = false` on private game crates). The script reads `Cargo.lock` without modifying it.
- The helper resolves transitive Cargo licences via [cargo-about](https://embarkstudios.github.io/cargo-about/), deduplicates identical texts, includes crate `NOTICE`/`COPYRIGHT` files and SGL's bundled-code notices, excludes dev-only crates, and retains build dependencies conservatively.
- If a crate's licence is unresolved or lacks a copyright holder, verify it from upstream source and clarify via cargo-about `--config` or SGL's pinned [licenses/supplemental-notices.json](../licenses/supplemental-notices.json). Never invent copyright holders, suppress missing notices, or copy another package's notice (e.g., `dispatch` retains its MIT terms and author credit without fabricating a missing copyright line).

## Instructions for game agents

Carry these rules into the consuming game's `AGENTS.md` and packaging pipeline:

1. **Generate per release target:** regenerate notices from the game's locked dependencies whenever crates, copied code, or shipped assets change.
2. **Track non-Cargo assets separately:** maintain a separate asset-notices file for fonts, artwork, audio, native SDKs, JS packages, and copied/generated code so regeneration never wipes them; append or ship it beside the generated file.
3. **Ship in the distribution:** place the notice file(s) inside native archives/installers and publish them on browser deployments with a visible licence link. Confirm presence in the final packaged artifact—repo-only files do not satisfy redistribution terms.
4. **Honour licence-specific terms:** notices do not replace extra obligations (e.g., MPL file-level source availability, modification notices, or Reserved Font Name rules). Do not add branding, splash screens, or source-disclosure clauses the licences do not require.

## Maintaining SGL notices

- [THIRD_PARTY_NOTICES.txt](../THIRD_PARTY_NOTICES.txt) tracks code and assets copied into SGL (mirrored into `sgl-3d`, `sgl-physics`, `sgl-post-fx`, and `sgl-webgpu` for crates.io).
- [licenses/upstreams.json](../licenses/upstreams.json) pins each vendored licence's upstream revision and SGL provenance prefix. When updating a port, update its pinned revision alongside the code (retain older notices if older code remains; never overwrite a retained licence just because upstream `main` changed).
- Refresh vendored/source notices and the workspace convenience bundle:

```sh
bun scripts/refresh-licenses.ts
bun scripts/distribution-notices.ts DISTRIBUTION_NOTICES.txt --workspace --all-features
```

Record any changed consumer obligations in [CHANGELOG.md](../CHANGELOG.md).
