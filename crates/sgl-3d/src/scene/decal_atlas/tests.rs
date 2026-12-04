//! The atlas's placement judged geometrically.
use super::*;
use wasm_bindgen_test::wasm_bindgen_test;

// Plausible defects: a skyline that takes an item's height at one column
// short of its width, or raises the wrong columns after placing it, so two
// images (with their borders) overlap; an image's cells too few for its
// texels and border (Godot's sizing, for a side more than half a cell past
// whole cells); an atlas cut short of an item; a size that is not a power
// of two, so a mip does not halve it. The oracle is rectangle overlap of
// every pair, in grid cells, and each image's extent in texels.
#[wasm_bindgen_test(unsupported = test)]
fn placed_images_and_their_borders_never_overlap() {
    let mut state = 0x9e37_79b9u32;
    let mut next = |below: u32| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) % below
    };
    let mut items: Vec<Item> = (0..60)
        .map(|index| {
            Item::new(
                (DecalImageId::issue(index, 1), Sampling::Color),
                [1 + next(700), 1 + next(300)],
            )
        })
        .collect();
    let size = place(&mut items);
    assert!(size[0].is_power_of_two() && size[1].is_power_of_two());
    assert!(size[0] >= 8 * BORDER && size[1] >= 2 * BORDER);
    let cells = size.map(|side| side / BORDER);
    for (index, item) in items.iter().enumerate() {
        let [x, y] = item.position;
        assert!(
            x + item.size[0] <= cells[0] && y + item.size[1] <= cells[1],
            "image {index} leaves the atlas"
        );
        // Its texels and half a cell of border on each side, a texel at the
        // last mip, fit its cells.
        assert!(item.pixel_size[0] + BORDER <= item.size[0] * BORDER);
        assert!(item.pixel_size[1] + BORDER <= item.size[1] * BORDER);
        for other in &items[index + 1..] {
            let [ox, oy] = other.position;
            let apart = x + item.size[0] <= ox
                || ox + other.size[0] <= x
                || y + item.size[1] <= oy
                || oy + other.size[1] <= y;
            assert!(apart, "two images overlap");
        }
    }
}

// Plausible defects: an atlas whose build is more than the target can
// allocate passes `place`, so `fill` panics allocating its first level: no
// bound on the build, a byte count that wraps (a 32768-square level's bytes
// wrap `u32` to 0), or a bound that leaves out bytes of a texel. The oracle
// is the atlas each image needs (a side and its border in whole cells,
// doubled to a power of two, as Godot sizes it) against what the target can
// allocate: a wasm32 allocation is under 2 GiB, so an atlas whose first
// level is 2 GiB (16384 square at 8 bytes a texel) cannot be built there;
// natively one is, and a 4096-square image's 8192-square atlas is
// everywhere. `limit` admits every side here, so only the build refuses.
#[wasm_bindgen_test(unsupported = test)]
fn an_atlas_too_large_to_build_is_refused_before_it_is_built() {
    let key = (DecalImageId::issue(0, 1), Sampling::Color);
    let layout = |side: u32| AtlasLayout::place(&[(key, [side, side])], 32768);
    assert!(matches!(layout(16384), Err(SceneError::DeviceLimit)));
    let large = layout(8192);
    if cfg!(target_arch = "wasm32") {
        assert!(matches!(large, Err(SceneError::DeviceLimit)));
    } else {
        assert_eq!(large.unwrap().size, [16384, 16384]);
    }
    assert_eq!(layout(4096).unwrap().size, [8192, 8192]);
}

// Plausible defect: an image wider than any atlas the device allows is
// packed before it is refused, on a grid as wide as the image, whose width
// in texels can wrap `u32` to an atlas that passes the side check. This
// one's 2^27 cells fill its grid in one scan and then wrap to 0. The oracle
// is the requirement that no atlas exceeds `limit` on a side.
#[wasm_bindgen_test(unsupported = test)]
fn an_image_wider_than_the_device_allows_is_refused_before_it_is_packed() {
    let key = (DecalImageId::issue(0, 1), Sampling::Color);
    assert!(matches!(
        AtlasLayout::place(&[(key, [u32::MAX - 31, 1])], 16384),
        Err(SceneError::DeviceLimit)
    ));
}

// Plausible defects: a wrong exponent bias or subnormal scale in the decode
// each mip is filtered through, darkening or brightening every mip. The
// oracle is IEEE 754 binary16's encodings.
#[wasm_bindgen_test(unsupported = test)]
fn half_value_decodes_binary16() {
    for (bits, value) in [
        (0x0000, 0.),
        (0x0001, 1. / 16_777_216.),
        (0x03ff, 1023. / 16_777_216.),
        (0x0400, 1. / 16384.),
        (0x3555, 1365. / 4096.),
        (0x3800, 0.5),
        (0x3bff, 2047. / 2048.),
        (0x3c00, 1.),
    ] {
        assert_eq!(half_value(bits), value, "{bits:#06x}");
    }
}

// Plausible defects: an image's border left transparent, or holding
// anything but the image's own edge, so a bilinear tap at the image's edge
// blends it with transparency or another image (half of a flat normal
// texel blended with zero decodes as a 45° tilt); a gutter filled at level
// 0 only one texel deep, so a coarser mip's edge texel averages in what
// lies beyond it; a mip that mixes two images' cells; an image row or
// column written off by one. The oracle is the sampler's footprint and the
// definition of an image's mips clamped to its edge: a bilinear tap at any
// point of an image's rect, clamped half a level-0 texel inside it as
// `decal_atlas_texel` clamps it, reads mip m's texels whose centres lie
// within one texel of the point; each such texel must be the mean over
// the 2^m-square block of level 0 it covers of the image extended past its
// edges by its nearest edge texel, computed here in f64 from the image
// alone. Images of random texels and sizes (1 texel, under a cell, not
// a multiple of the coarsest mip's texel, several cells) are packed side by
// side, so a neighbour's or the padding's texels in any footprint stray far
// from the oracle; the tolerance is five binary16 roundings at 1.
#[wasm_bindgen_test(unsupported = test)]
fn every_mip_an_image_is_sampled_at_holds_only_its_own_clamped_texels() {
    let mut state = 0x2545_f491u32;
    let mut next = |below: u32| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) % below
    };
    let mut sizes = vec![[1, 1], [5, 3], [16, 16], [33, 17], [40, 70], [130, 9]];
    sizes.extend((0..14).map(|_| [1 + next(90), 1 + next(90)]));
    let images: Vec<(AtlasKey, image::RgbaImage)> = sizes
        .iter()
        .enumerate()
        .map(|(index, &[width, height])| {
            let texels = image::RgbaImage::from_fn(width, height, |_, _| {
                image::Rgba([0; 4].map(|_| next(256) as u8))
            });
            ((DecalImageId::issue(index, 1), Sampling::Data), texels)
        })
        .collect();
    let layout = AtlasLayout::place(
        &images
            .iter()
            .map(|(key, texels)| (*key, [texels.width(), texels.height()]))
            .collect::<Vec<_>>(),
        16384,
    )
    .unwrap();
    let levels = levels(&layout, |key| {
        images
            .iter()
            .find(|(image, _)| *image == key)
            .map(|(_, texels)| texels)
    });
    assert_eq!(levels.len(), MIPS as usize);
    let atlas = layout.size.map(f64::from);
    let mut checked = 0;
    for (key, texels) in &images {
        let [width, height] = [texels.width(), texels.height()].map(i64::from);
        let rect = layout.rect(*key).unwrap();
        let corner = [rect[0] as f64 * atlas[0], rect[1] as f64 * atlas[1]].map(|t| t as i64);
        let clamped = |x: i64, y: i64, channel: usize| {
            let x = (x - corner[0]).clamp(0, width - 1) as u32;
            let y = (y - corner[1]).clamp(0, height - 1) as u32;
            f64::from(texels.get_pixel(x, y)[channel]) / 255.
        };
        for (mip, level) in levels.iter().enumerate() {
            let side = 1i64 << mip;
            let level_width = (layout.size[0] >> mip) as usize;
            // The texels whose centres lie within one of the rect's span,
            // inset half a level-0 texel, along an axis.
            let reach = |start: i64, length: i64| {
                let first = ((start as f64 + 0.5) / side as f64 - 0.5).floor() as i64;
                let last = ((start + length) as f64 - 0.5) / side as f64 - 0.5;
                first..=last.floor() as i64 + 1
            };
            for y in reach(corner[1], height) {
                for x in reach(corner[0], width) {
                    let at = (y as usize * level_width + x as usize) * TEXEL_BYTES;
                    for channel in 0..4 {
                        let mut sum = 0.;
                        for v in y * side..(y + 1) * side {
                            for u in x * side..(x + 1) * side {
                                sum += clamped(u, v, channel);
                            }
                        }
                        let expected = sum / (side * side) as f64;
                        let got = f64::from(half_value(u16::from_le_bytes([
                            level[at + channel * 2],
                            level[at + channel * 2 + 1],
                        ])));
                        assert!(
                            (got - expected).abs() <= 5. / 2048.,
                            "{width}x{height} image at {corner:?}, mip {mip} texel ({x}, {y}) \
                             channel {channel}: {got}, expected {expected}"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 10_000, "checked {checked} texels");
}
