//! A tile's side at each render size: no GPU, so the browser runs it too.
use super::tile;
use wasm_bindgen_test::wasm_bindgen_test;

// Plausible defect: a tile's side leaves a lattice more probes than the
// budget holds three rays for (its two tiles of margin a side uncounted,
// the least rays taken as one), so a probe with history waits longer than
// sixteen frames for a texel's next ray, or is larger than it need be. The
// oracle is #1042's table of the side at each render size.
#[wasm_bindgen_test(unsupported = test)]
fn a_tile_is_the_least_side_that_leaves_every_probe_three_rays() {
    for (size, side) in [
        ([1280, 720], 16),
        ([1920, 1080], 16),
        ([2560, 1600], 20),
        ([3024, 1964], 24),
        ([3840, 2160], 29),
    ] {
        assert_eq!(tile(size), side, "{size:?}");
    }
}
