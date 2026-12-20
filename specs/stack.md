# Stack

- Rust 2024, with overflow checks enabled in `dev` and `test` profiles and
  standard release arithmetic in `release`, `web`, and `bench` profiles.
  Existing core/net/2D workspace crates forbid
  unsafe code. SGL3D denies unsafe by default, retaining narrowly reviewed
  experimental GPU/shader opt-ins. `sgl-post-fx`, `sgl-velox` and `sgl-wgsl`
  forbid it.
  `sgl-input` denies unsafe except in its macOS FFI module. `sgl-webgpu`
  denies unsafe except where wgpu's backend interface requires it (unsafe
  trait methods, the canvas behind a raw window handle, mapped buffer
  ranges).
- wgpu and winit for the caller-driven client renderer. Dependency versions
  are defined in the root [workspace manifest](../Cargo.toml); package manifests
  inherit them and select features and target conditions. In the browser wgpu
  runs on `sgl-webgpu`, SGL's port of wgpu's WebGPU backend; SGL does not use
  wgpu's own, though `sgl-webgpu` must enable its feature
  ([D-75](decisions.md)).
- Native transports: `std` UDP, polled from the caller's thread or owned by a
  bounded worker; tungstenite WebSocket, served by one I/O worker thread per
  server or client over nonblocking sockets with mio readiness. Browser
  transports: `web-sys` WebSocket.
- BLAKE3 where hashing or transport cookies need it.
- serde and serde_json in `sgl-2d` for the Aseprite JSON sheet loader.
- 3D presentation: Rust/wgpu through `sgl-3d` or `sgl-velox`, native or on the browser's
  WebGPU, with game-owned window or canvas and input handling. Use SGL3D's
  `glam` re-export for its math types. SGL3D, 2D and core share the workspace
  glam dependency; matching math types cross their boundaries directly.
- SGL library crates support crates.io publication, starting at 0.1.0;
  Git and local checkout dependencies remain supported. Each crate's
  `include` list publishes its sources, data, guides and licences; examples,
  tests, fixtures and unused vendored references stay in the repository.
  Bun runs repository tooling and the Playwright browser tests of the
  transport, audio, SGL3D, Velox and `sgl-webgpu`.

Games commonly use glam, `image` (PNG), fontdue, RON, and postcard. Those
belong in SGL when extracted code needs them, not before.

The [SGL3D](sgl3d.md) and [Velox](velox.md) contracts define each 3D path. The
existing 2D renderer and browser WebSocket transport remain available.
