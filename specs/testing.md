# Testing

The specs in this directory are the anchor: tests enforce them so a feature a
game relies on is not dropped or changed by accident. A change runs the
tests that can fail because of it; `bun scripts/tasks.ts check` is the full
check, run once before a release or over a batch of landed changes
([D-54](decisions.md), [Contributing](../CONTRIBUTING.md#validate)).

## Requirements

1. A test exists only if it can fail when the implementation is wrong, and its
   expected value comes from a spec requirement, an external reference (RFC,
   published algorithm, hand-computed pixel), a brute-force model, or a
   roundtrip identity — never from the constant, formula, or source text under
   test. Do not assert a constant against itself, scan source for strings, or
   duplicate implementation logic in a test.
2. Prefer, in order: pure unit and property tests; deterministic integration
   (`SimulatedNetwork`, `memory_duplex`, headless `wgpu`); real I/O smoke
   (loopback sockets, threads, browser) with bounded deadlines and never as the
   only coverage of a state machine.
3. Tests are deterministic: seeds are fixed (property tests run from a
   fixed seed; `PROPTEST_CASES` widens a local run), time is virtual outside
   the real I/O tier, and nothing sleeps outside the real I/O tier.
4. Frozen values (digests, RNG streams, pixel bytes, golden images) are
   contracts. Changing one requires a `decisions.md` entry. SGL3D fixtures that
   pin the output of a rendering implementation being replaced are deleted or
   regenerated with it under [RD-3](sgl3d.md#rendering-development) instead.
   Tests read tracked fixtures and never write them; diagnostic output goes
   to the ignored `.cache/` or `target/`.
5. Pure tests run on native and `wasm32` (Node) by using
   `#[wasm_bindgen_test(unsupported = test)]`; native-only tests keep
   `#[test]` under a `not(target_arch = "wasm32")` gate. GPU tests must run, not skip,
   on any host with a wgpu adapter: `check` sets `SGL_REQUIRE_GPU=1` on macOS
   and honours it elsewhere, turning a missing adapter into a failure.
   The browser WebSocket client (`websocket/browser.rs`),
   Web Audio sample output (`browser_audio`), SGL3D on WebGPU (the
   `browser_smoke` example, which also requests `sgl-2d`'s canvas device and
   draws its HUD over an SGL3D view on one device), Velox on WebGPU
   (`velox_browser`, including placement changes and output encoding), and the `sgl-webgpu`
   backend checks SGL3D does not reach (`browser_backend`) run in headless
   Chromium under Playwright via
   the browser lane (never through WebDriver or chromedriver;
   `bunx playwright install chromium` fetches the pinned browser). SGL3D's
   test launches the `chromium` channel, the full browser in its new
   headless mode, which exposes the GPU's WebGPU adapter; the default
   headless shell exposes none on macOS. It fails on any WebGPU error and on
   a pixel result reasoned from the scene's geometry. Its debug build links
   half the wasm32 default stack (`SMOKE_STACK_BYTES` in
   `scripts/tasks.ts`), so SGL3D's deepest path traps there ("memory access
   out of bounds") before it leaves a game less than half (#893). The full `check`
   runs the browser lane after its native and WASM steps, and
   `bun scripts/tasks.ts check-browser` runs it alone. It needs Playwright's
   browser build and a GPU.
6. Crate dependency boundaries ([architecture](architecture.md)) are checked
   from the resolved cargo graph (`cargo metadata`), and SGL3D's internal
   one-way layer order and stage isolation ([AR-1](sgl3d-architecture.md#rules))
   from the resolved Rust module tree (`scripts/dependency-boundaries.test.ts`).
7. Mutation testing (`bun scripts/tasks.ts mutants`, needs `cargo-mutants`)
   is the periodic audit for tests that cannot fail; it is not part of
   `check`.
8. A test is cheap alone: it runs by name in seconds, ten at most, on the
   smallest fixture and fewest frames that still let its oracle
   discriminate, and one test covers one concern, so a change reruns only
   what it bears on. A test that cannot be made cheap without losing its
   oracle is named `long_…` and marked `#[ignore = "long: <why>, about
   <time>"]`; the full check runs those and nothing else does. Long tests
   are capped: two minutes each alone, and ten minutes together, at which
   the full check stops the long lane and fails
   (`LONG_TESTS_CAP_MINUTES`, `scripts/tasks.ts`). A test that needs more
   is split or shortened; the caps are not raised to fit one.

## Independent checks

For every feature, identify the inputs, intermediate results and state transitions
that can fail independently. Start with the smallest example whose answer can
be calculated without the implementation. Supply known inputs directly to each
operation, then test the connections between operations and the public result.
An error in one stage can cancel an error in another.

- Derive expected results from geometry, conservation laws, hand calculations,
  an independent solver or an authoritative reference. A second run of the
  same code establishes repeatability alone.
- Step a fixed script one tick at a time. Check the output and the state that
  determines the next tick, including the transition into and out of a change.
  Report the first discrepancy with its tick, input, expected and observed values.
- Use small complete domains. Check every ray in a fixture before averaging
  lighting, and each pixel and channel before reducing an image to a score.
  Include misses, boundaries, occlusion, motion and removal where applicable.
  For random sampling, test individual draws against their geometric contracts
  separately from the estimator against its expected integral.
- Use exact comparison where the result is representable. For rounding,
  quantization or sampling error, derive the allowed interval independently
  and state its units. Keep approximation error against the ideal separate
  from disagreement with the algorithm. A mean, screenshot or visually
  acceptable game run cannot establish individual correctness.

### Temporal accuracy

Run the GPU regressions for native TAA without a game or its assets.

```sh
SGL_REQUIRE_GPU=1 cargo test --locked -p sgl-post-fx-tests --test execute -- temporal_aa:: --test-threads=1
SGL_REQUIRE_GPU=1 cargo test --locked -p sgl-3d --lib -- stages::transparent::footprints_tests:: --test-threads=1
SGL_REQUIRE_GPU=1 cargo test --locked -p sgl-3d-tests --test scenario_temporal_accuracy -- taa_ --test-threads=1
```

The effect tests supply textures directly. Check individual transitions:
jitter stratification, retries/resizes/cuts, `rigid_object_motion` confidence
clamping, half-open viewport reprojection, fractional transport beside
bright emitters without linear HDR bleed, constant-channel HDR preservation (`A-22`), consistent-surface
depth disocclusion (including rejecting an absent intermediate layer between
two depths), smooth lighting/hue fades, moving shadows, stochastic noise, and
1-frame clearing of reactive departures over striped walls. The scenario tests
then exercise projection through display encoding, including FSR3 Quality
wires, slats, diagonal openings and ribs against render-size single-sample
baselines.

The script draws unlit wires and slats at sixteen subpixel offsets,
pans a quarter pixel per frame, reverses, then hides the strips.
Every tick checks each sample's colour and reverse depth, and after
the first frame, its motion. Check the reset resolve separately against
point sampling (TAA) or a Gaussian integral (FSR3 Quality). Later frames measure
each channel against exact area in bounded colour. For native TAA compare
settled slat error with unfiltered samples at each pixel and with centre
sampling on every scanline. A wire narrower than one pixel must contribute
on hits, clear on complete misses and stay within the two radiances.
Check the pan centroid separately so frozen history cannot pass. Limit
repeated display swings to one quarter of the unfiltered reset frame's
measured contrast and like-phase drift to one display code.

Set `SGL_SCENARIO_DUMP=target/results` to inspect any tick under
`tests/sgl-3d/target/results/temporal_accuracy_*`. Each entry in
`metrics.json` names the tick and phase. Its matching `.f32` files are
row-major native-endian floats. Depth (R), motion and composite each
have four values per render pixel (192×12 or 128×8 at Quality). Resolved
colour has four per display pixel (192×12). The ideal is one 192-value
row repeated vertically, in the grey fixture's `c / (1 + c)` space.

On the lit panel and thin-strip scenarios, verify the point samples against
projected boundaries, require zero motion at rest, and compare against
independent pre-AA coverage integrals in double precision. Require
less than a quarter of the raw temporal modulation energy on mixed
strokes. With both surfaces present at every phase, require 15/16 to
17/16 of the integrated signal above the panel. With complete misses,
a single isolated observation can contribute just the resting feedback
floor. Check at least 1% of the integrated signal in that case. Limit
the same-site display change after a 1/512 lighting edit to one code. In the stage tests, settled edges retaining their
endpoints must change by less than 0.015 in bounded colour per frame.
Where a strip end disappears from a whole footprint, compare its step and
standard deviation to raw jitter. On strips with coloured bevels, require
less than half the raw temporal modulation energy, check solid bars
separately, and check the vacated panel radiances on the first frame.

The diagonal case uses a 24×12 view of a three-quarter-pixel opening.
Its input oracle intersects each jittered point with the two sloping
edges. The output reference clips the opening to each pixel. Changing
only the backdrop to the panels' colour must clear all residual light
within the reflected-pillar test's six frames. The diagonal dump holds
the full 24×12 lit reference, as well as each tick's composite (16×8 at
Quality) and resolved image. The dark reference is uniform.

The 24×18 rib case puts three bright strips just over one render pixel
apart at Quality. A single phase can put the entire 3×3 input on the
strips or between them. The ordinary tests check every input colour and
depth, then retirement of the strips. The convergence cases also compare
each row against its geometric coverage. TAA must reduce squared error
on supported rows. For rows that lose all support, compare with the
larger error of erased detail and jittered point samples, and check
display modulation. FSR3's width oracle uses a full cycle of samples.
The dump contains 18 fractions in `coverage.f32` and per-tick colour,
depth and resolve images.

For an unstable edge, isolate the first discrepancy before changing the
resolve. Compare projected sample positions and visibility with geometry,
then shading, motion, depth and masks, then reconstruction and history
validation. Replay identical inputs through the upstream implementation
and the port where possible. Vary one decision in isolation and check its
predicted effect on the final pixels. [Yang et al. §6.3](https://www.leiy.cc/publications/TAA/TemporalAA.pdf#page=11)
illustrate why disabling history rectification is useful as a control.
Always measure lighting changes, motion and removal alongside stability.

## SGL3D scenario harness

`tests/sgl-3d` holds SGL3D's scenario harness (`tests/scenario/`): scripted,
deterministic multi-frame scenes rendered through the public API on a real
device and judged by numbers read from the frame's targets. It protects
rendering behaviour without a game or a person looking at it.

1. A scenario is a fixture whose truth is known by construction, a script of
   camera and object motion by frame index, the settings under test, and
   assertions. It uses only the public API and the `diagnostics` feature.
2. An assertion names its oracle: analytic (computed from the fixture and
   script), reference (the frame supersampled with the temporal feature under
   test off), equivalence (two scripts a contract says look the same), bound
   (finite, non-negative, within the fixture's radiance range, energy not
   created), or a number a spec states. Requirement 1 applies: no stored
   image, no threshold fitted to the current output, no interpretation of the
   picture. A threshold is comparative where a comparison states the
   requirement, and otherwise says where it comes from.
3. A change to a rendering feature in the feature guide lands with that
   feature's suite, or extends it. A suite covers the feature at rest, under
   camera translation and rotation, with an object moving across and along
   the view, with an object the camera follows, across an appearance and a
   departure, a camera cut and a resize, and at each of its settings levels,
   and says which of these cannot affect the feature and which it does not
   cover yet.
4. A fix for a rendering defect adds the scenario that fails without it, at
   the lowest boundary that shows it: the frame when only the frame shows it.
5. Scenarios run on the native lane, each alone by name (requirement 8
   above), and write nothing but an opt-in dump under an ignored directory,
   on which nothing asserts.

The harness is test-support modules that each scenario binary includes: the
rig, the fixtures and readback (`rig`), the analytic truth (`geometry`), the
regions and metrics (`image`), and the temporal antialiasing suites' shared
stage, scripts and oracles (`temporal`). A suite is a `tests/scenario_<feature>.rs`
binary; `scenario_geometry` tests the analytic truth against values computed
by hand. With `SGL_SCENARIO_DUMP` naming a directory (for example
`SGL_SCENARIO_DUMP=.cache/scenarios`), the scenarios that dump, which each
suite names, write their frames as PNG and their metrics as JSON under
`<dir>/<scenario>/`.

The lighting suite shares deterministic geometry and frame scripts with the
`lighting` example and WebGPU. Compare linear radiance on known receivers
against independent CPU ray intersections, including occlusion, before
tone mapping. Separate light transport, contact occlusion, direct shadows
and reflections with matched feature controls. Measure wall-wide response
and spatial variation during edits. At High in the small reference rooms
target 90% removal of old light within 100 ms at 60 Hz, including the
one-frame rebuild. Measure frame-to-frame flicker across both demolition wall
regions against the unobstructed panel while the receive-only box moves. Time the same
routes without diagnostic readbacks, comparing
like devices and settings only. A missing optional hardware path is not a
measurement of that path.

## Mathematical and signal-processing oracles

Whole-frame visual checks and end-to-end screenshots are brittle: coupled passes
can mask defects (for example, blur hiding jitter, or a loose threshold fitted
to a buggy formula passing forever). Whenever a rendering stage, filter,
shading approximation or temporal denoiser implements a mathematical or
signal-processing contract, prefer isolated mathematical oracles at the lowest
GPU or CPU boundary that prove the contract directly:

1. **Analytic ramp and phase-shift identities.** Feed an exact linear ramp
   `f(x, y) = a·x + b·y + c` shifted by a known sub-pixel offset or jitter into
   a reconstruction or reprojection pass and verify recovery of `f(x, y)` on
   both axes. A sign flip or mis-scaling on either axis fails immediately
   (example: `fractional_motion_reconstructs_the_surface_at_the_pixel_centre`
   in `tests/sgl-post-fx`).
2. **Moving contrast paired with analytic coverage.** Measure both
   Fourier components of a moving diagonal grating against its
   closed-form pixel integral. Check squared error, the first stopped
   frame and settled coverage separately. See
   `diagonal_detail_in_motion_and_on_the_first_frame_after_stopping`.
3. **Exact temporal invariance and closed-form physical oracles.** On a
   stationary view with advancing `frame_count`, assert zero frame-to-frame
   variation (`max_delta == 0`) for passes that must be temporally invariant —
   which catches both unintended per-frame noise and non-deterministic GPU
   write races — alongside closed-form physical integrals such as circular-disc
   penumbra visibility `0.5 + (u·√(1 − u²) + asin(u)) / π` (examples:
   `stationary_shadow_maps_are_temporally_invariant_across_jittered_frames`,
   `soft_pcss_penumbra_matches_analytic_disc_and_widens_monotonically`,
   `contact_shadows_are_temporally_invariant_across_jittered_frames`).
4. **Dense CPU `f64` microfacet / integral ground truths.** Validate analytic
   BRDF and mip-filtering approximations (such as Toksvig normal-map variance
   and per-lobe roughness filtering) against a densely supersampled `f64` CPU
   reference (`64×64` or `128×128` sub-pixel evaluations), checking energy
   conservation, quantization floors, and zero cross-lobe bleed (examples:
   `shading::specular_aa_tests`, `tests/sgl-3d/tests/scenario_specular_aa.rs`).
5. **Exact disocclusion, unbiasedness, and paired stability/impulse-response
   curves.** For temporal denoisers:
   - Rasterize a continuous stationary sloped plane under full jitter and assert
     zero false disocclusions (`a_jittered_sloped_receiver_keeps_its_shadow_history`,
     `a_sloped_glossy_receiver_keeps_its_history_under_raster_jitter`).
   - Verify low-discrepancy samplers are both *unbiased* against a dense or
     analytic reference and have strictly lower variance at the same ray budget
     (`soft_shadow_sampling_is_unbiased_and_low_variance`,
     `rough_floor_world_reflections_are_unbiased_and_low_variance`).
   - Always pair settled stationary temporal RMS with an instantaneous
     step-change (departing occluder, emitter, card, or equal-luma colour step)
     measuring convergence time so stability never silently trades off into
     ghosting (`stationary_ao_has_low_temporal_variance_and_fast_departure`,
     `stationary_ssil_has_low_variance_and_fast_post_removal_convergence`).

## Repository tooling

Run `bun install` at the repository root for the Playwright dependency used by
the browser lane. The required `check` runs the repository's Bun tooling tests
alongside the native and WASM Rust checks and the browser lane. SGL3D rendering
checks follow [its development rules](sgl3d.md#rendering-development).
