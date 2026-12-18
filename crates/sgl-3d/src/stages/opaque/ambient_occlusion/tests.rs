//! Numerical acceptance is declared in ambient_occlusion/README.md before execution.
use crate::stages::opaque::test_geometry::wall_visibility;

#[test]
fn ambient_occlusion_matches_independent_hemisphere_integral() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    pollster::block_on(async {
        let mut ao =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now();
        for (size, wall, rotated) in [
            ([129, 113], false, false),
            ([129, 113], true, false),
            ([129, 113], true, true),
            ([17, 19], false, false),
        ] {
            let projection =
                crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
            let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
            // Rotate the camera and physical scene together by 180 degrees about Y.
            // The projected geometry is identical, but the supplied world normals change.
            view.view = if rotated {
                glam::Mat4::from_diagonal(glam::Vec4::new(-1.0, 1.0, -1.0, 1.0)).to_cols_array_2d()
            } else {
                glam::Mat4::IDENTITY.to_cols_array_2d()
            };
            view.projection = projection.to_cols_array_2d();
            let (depth, normals) =
                analytic_geometry(&device, &queue, size, projection, wall, rotated, None);
            let mut encoder = device.create_command_encoder(&Default::default());
            let result = ao.encode(
                &device,
                &queue,
                &mut encoder,
                &depth,
                &normals,
                &view,
                crate::settings::AmbientOcclusionQuality::Ultra,
                1.0,
                0,
                None,
            );
            queue.submit([encoder.finish()]);
            let data = crate::test_support::read(&device, &queue, result.texture(), 4);
            let values: Vec<_> = data
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(
                values.iter().all(|&v| v <= 255),
                "visibility escaped 8-bit range"
            );
            if !wall {
                // The whole open surface, including final row/column of odd extents,
                // is physically unoccluded; missing writes produce black, not a pass.
                let error = values.iter().map(|&v| 1.0 - v as f64 / 255.0).sum::<f64>()
                    / values.len() as f64;
                println!("XeGTAO open plane {size:?}: mean absolute error {error:.6}");
                assert!(error <= 0.025, "open plane error {error}");
                assert!(
                    values.iter().all(|&v| v >= 240),
                    "unoccluded pixels darkened or unwritten"
                );
            } else {
                // Ultra's checkerboard pairs: a word at (x >> 1, y), whose
                // active pixel (bit 24) holds the evaluated visibility.
                let raw_texture = ao.raw().unwrap().texture();
                let raw_width = raw_texture.width();
                let raw: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::test_support::read(
                    &device,
                    &queue,
                    raw_texture,
                    4,
                ));
                let raw_at = |x: u32, y: u32| {
                    let word = raw[(y * raw_width + x / 2) as usize];
                    ((word >> 24) & 1 == x & 1).then(|| f64::from(word & 255) / 255.0 * 1.5)
                };
                let mut errors = Vec::new();
                let mut raw_errors = Vec::new();
                let mut noop_errors = Vec::new();
                for y in [40, 56, 72] {
                    for x in (35..size[0] - 20).step_by(3) {
                        let px = ((x as f64 + 0.5) / size[0] as f64 * 2.0 - 1.0) * 3.0
                            / projection.x_axis.x as f64;
                        let distance = 0.6 - px;
                        if !(0.08..=0.95).contains(&distance) {
                            continue;
                        }
                        let expected = wall_visibility(distance, 1.0);
                        let measured = values[(y * size[0] + x) as usize] as f64 / 255.0;
                        errors.push((measured - expected).abs());
                        if let Some(raw) = raw_at(x, y) {
                            raw_errors.push((raw.min(1.0) - expected).abs());
                        }
                        noop_errors.push(1.0 - expected);
                    }
                }
                assert!(!errors.is_empty());
                let mean = errors.iter().sum::<f64>() / errors.len() as f64;
                let maximum = errors.iter().copied().fold(0f64, f64::max);
                println!(
                    "XeGTAO wall hemisphere integral (rotated={rotated}): samples={} MAE={mean:.6} max={maximum:.6}",
                    errors.len()
                );
                let raw_mean = raw_errors.iter().sum::<f64>() / raw_errors.len() as f64;
                let raw_max = raw_errors.iter().copied().fold(0f64, f64::max);
                let noop_mean = noop_errors.iter().sum::<f64>() / noop_errors.len() as f64;
                let noop_max = noop_errors.iter().copied().fold(0f64, f64::max);
                println!(
                    "XeGTAO raw MAE={raw_mean:.6} max={raw_max:.6}; unoccluded negative control MAE={noop_mean:.6} max={noop_max:.6}"
                );
                assert!(
                    noop_mean > 0.16 && noop_max > 0.30,
                    "fixture must reject no-op against both declared budgets"
                );
                assert!(mean <= 0.16, "wall mean error {mean}");
                assert!(maximum <= 0.30, "wall maximum error {maximum}");
            }
        }
    });
}

// Defect: the denoiser loses the edges the main pass found (the working
// word drops them), so it blurs across a depth discontinuity. Oracle: a plate facing the camera 1 m away is
// unoccluded, as the open plane is (visibility at least 240/255), where
// nothing lies within the 1 m radius (1.457 m reach) of it: up to its
// silhouette over the wall junction, which lies at least 1.6 m behind it
// there and is measurably darker, so blurring it into the plate darkens
// the plate's silhouette.
#[test]
fn an_unoccluded_plate_stays_unoccluded_up_to_its_silhouette() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [129, 113];
    let plate = 50..65;
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = analytic_geometry(
        &device,
        &queue,
        size,
        projection,
        true,
        false,
        Some(plate.clone()),
    );
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut encoder = device.create_command_encoder(&Default::default());
    let result = ao.encode(
        &device,
        &queue,
        &mut encoder,
        &depth,
        &normals,
        &view,
        crate::settings::AmbientOcclusionQuality::Ultra,
        1.0,
        0,
        None,
    );
    queue.submit([encoder.finish()]);
    let values: Vec<u32> = crate::test_support::read(&device, &queue, result.texture(), 4)
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let at = |x: u32, y: u32| values[(y * size[0] + x) as usize];
    // The columns where the floor (3 m away) or the wall (x = 0.6 m) lies at
    // least 1.6 m behind the plate.
    let columns: Vec<u32> = (0..size[0])
        .filter(|&x| {
            let ray_x = ((x as f32 + 0.5) / size[0] as f32 * 2.0 - 1.0) / projection.x_axis.x;
            let behind = if ray_x > 0.0 {
                (0.6 / ray_x).min(3.0)
            } else {
                3.0
            };
            behind - 1.0 >= 1.6
        })
        .collect();
    // The junction beside the plate, two rows above and below it.
    let beside = columns
        .iter()
        .flat_map(|&x| [at(x, plate.start - 2), at(x, plate.end + 1)])
        .min()
        .unwrap();
    assert!(
        beside < 200,
        "the junction beside the plate is not dark: {beside}"
    );
    for y in plate {
        for &x in &columns {
            assert!(
                at(x, y) >= 240,
                "plate pixel ({x}, {y}) darkened to {}",
                at(x, y)
            );
        }
    }
}

// Defects: the main pass searches the sky as if it were a surface, with
// whatever normal the G-buffer holds there, and the denoiser's leak (up to a
// third of each neighbour across three or four edges) blends that into the
// silhouette's pixels beside it. Oracle: a surface facing the camera 1 m
// away with only sky about it has nothing within its search radius, so it
// is unoccluded, as the open plane is (at least 240/255): a lone pixel (four
// edges), a one-pixel-wide pole's tip (three) and the pole below it (two).
// Nothing at the sky is occluded either, so it is wholly visible (255). The
// sky's normal, which means nothing, changes neither.
#[test]
fn the_sky_is_unoccluded_and_a_silhouette_takes_nothing_from_it() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [33, 29];
    let lone = [8, 14];
    let (pole, tip) = (24, 10);
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut results = Vec::new();
    // The sky's normal: world up, the clear value's (+Z), facing away from
    // the camera, and edge on.
    for sky_normal in ["0.,1.,0.", "0.,0.,1.", "0.,0.,-1.", "1.,0.,0."] {
        // Reversed-Z infinite depth: device depth is near / view depth, 0 at
        // the sky.
        let fragment = format!(
            "let x=u32(pixel.x); let y=u32(pixel.y); \
             let surface=(x=={lx}u&&y=={ly}u)||(x=={pole}u&&y>={tip}u); \
             let n=select(vec3({sky_normal}),vec3(0.,0.,1.),surface); \
             var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth=select(0.,{near},surface); return o;",
            lx = lone[0],
            ly = lone[1],
            near = projection.w_axis.z,
        );
        let (depth, normals) = rasterize(&device, &queue, size, &fragment);
        let mut encoder = device.create_command_encoder(&Default::default());
        let result = ao.encode(
            &device,
            &queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            crate::settings::AmbientOcclusionQuality::Ultra,
            1.0,
            0,
            None,
        );
        queue.submit([encoder.finish()]);
        let values: Vec<u32> = crate::test_support::read(&device, &queue, result.texture(), 4)
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let at = |x: u32, y: u32| values[(y * size[0] + x) as usize];
        for y in 0..size[1] {
            for x in 0..size[0] {
                if [x, y] == lone || (x == pole && y >= tip) {
                    assert!(
                        at(x, y) >= 240,
                        "sky normal ({sky_normal}): surface pixel ({x}, {y}) darkened to {}",
                        at(x, y)
                    );
                } else {
                    assert_eq!(
                        at(x, y),
                        255,
                        "sky normal ({sky_normal}): sky pixel ({x}, {y}) occluded"
                    );
                }
            }
        }
        results.push(values);
    }
    assert!(
        results.windows(2).all(|pair| pair[0] == pair[1]),
        "the sky's normal changed the visibility"
    );
}

// Defect: the denoiser, two pixels an invocation, gives the pair's second
// pixel another pixel's edges or visibility, so odd and even columns filter
// differently. Oracle: the filter is the same at every pixel, so moving its
// input one column right moves its output one column right, away from the
// image's clamped left and right borders.
#[test]
fn denoising_an_image_moved_one_column_moves_the_result() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [37, 11];
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    // A frame at this size writes the parameters the denoiser reads.
    let (depth, normals) = analytic_geometry(
        &device,
        &queue,
        size,
        crate::perspective(1.0, 1.0, 0.1),
        false,
        false,
        None,
    );
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = crate::perspective(1.0, 1.0, 0.1).to_cols_array_2d();
    let mut encoder = device.create_command_encoder(&Default::default());
    ao.encode(
        &device,
        &queue,
        &mut encoder,
        &depth,
        &normals,
        &view,
        crate::settings::AmbientOcclusionQuality::Low,
        1.0,
        0,
        None,
    );
    queue.submit([encoder.finish()]);
    // Arbitrary working words: visibility and edges in their low 16 bits.
    let mut state = 0x2545_f491_u32;
    let words: Vec<u32> = (0..size[0] * size[1])
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state & 0xffff
        })
        .collect();
    let moved: Vec<u32> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| (y, x.saturating_sub(1))))
        .map(|(y, x)| words[(y * size[0] + x) as usize])
        .collect();
    let (original, result) = (
        denoise(&device, &queue, &mut ao, size, &words),
        denoise(&device, &queue, &mut ao, size, &moved),
    );
    for y in 0..size[1] {
        for x in 1..size[0] - 2 {
            let at = |x: u32| (y * size[0] + x) as usize;
            assert_eq!(
                result[at(x + 1)],
                original[at(x)],
                "pixel ({x}, {y}) moved to ({}, {y}) denoised otherwise",
                x + 1
            );
        }
    }
}

/// XeGTAO's spatial denoise of `words`, a working image of `size`, with the
/// parameters `ao`'s last frame at that size wrote.
fn denoise(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ao: &mut super::AmbientOcclusion,
    size: [u32; 2],
    words: &[u32],
) -> Vec<u32> {
    let texture = |usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("AO denoise fixture"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage,
            view_formats: &[],
        })
    };
    let working = texture(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    queue.write_texture(
        working.as_image_copy(),
        bytemuck::cast_slice(words),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 4),
            rows_per_image: None,
        },
        working.size(),
    );
    let output = texture(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let mut encoder = device.create_command_encoder(&Default::default());
    super::encode_denoise(
        &ao.denoise,
        &ao.params,
        &mut ao.groups[3],
        device,
        &mut super::pass(&mut encoder, None),
        &working.create_view(&Default::default()),
        &output.create_view(&Default::default()),
        size,
    );
    queue.submit([encoder.finish()]);
    crate::test_support::read(device, queue, &output, 4)
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

// Defect: the denoiser's leak (up to a third of each neighbour across three
// or four edges) blends the sky into a surface pixel beside it, or a
// surface into the sky. Oracle: a surface pixel with only sky about it has
// no neighbour of its kind, so it keeps its own visibility, its working
// term at the working scale of 1.5 (as the raw image reads); and the sky,
// which nothing occludes, stays wholly visible (255) among surfaces however
// dark. The sky's working word is the main pass's own.
#[test]
fn the_denoiser_keeps_the_sky_and_a_surface_apart() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [12, 7];
    let projection = crate::perspective(1.0, size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = rasterize(
        &device,
        &queue,
        size,
        "var o:Output; o.normal=gbuffer_encode_normals(vec3(0.,0.,1.),vec3(0.,0.,1.)); o.depth=0.; return o;",
    );
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut encoder = device.create_command_encoder(&Default::default());
    ao.encode(
        &device,
        &queue,
        &mut encoder,
        &depth,
        &normals,
        &view,
        crate::settings::AmbientOcclusionQuality::Low,
        1.0,
        0,
        None,
    );
    queue.submit([encoder.finish()]);
    let sky = u32::from_le_bytes(
        crate::test_support::read(&device, &queue, ao.raw().unwrap().texture(), 4)[..4]
            .try_into()
            .unwrap(),
    );
    // A dark surface word, no edges: the most a pixel leaks.
    const DARK: u32 = 40;
    let index = |x: u32, y: u32| (y * size[0] + x) as usize;
    let mut words = vec![sky; (size[0] * size[1]) as usize];
    let lone = [3, 3];
    words[index(lone[0], lone[1])] = DARK;
    // A sky pixel ringed by dark surface pixels.
    let island = [8, 3];
    for y in island[1] - 1..=island[1] + 1 {
        for x in island[0] - 1..=island[0] + 1 {
            if [x, y] != island {
                words[index(x, y)] = DARK;
            }
        }
    }
    let result = denoise(&device, &queue, &mut ao, size, &words);
    assert_eq!(
        result[index(lone[0], lone[1])],
        (f64::from(DARK) / 255.0 * 1.5 * 255.0).round() as u32,
        "the lone surface pixel took the sky's visibility"
    );
    assert_eq!(
        result[index(island[0], island[1])],
        255,
        "the sky took the surface's visibility"
    );
}

// Defect: the Hilbert index table the main pass's noise reads (XeGTAO.h
// HilbertIndex) misses or repeats a cell, or jumps between cells, so the
// slices' and steps' noise loses its low-discrepancy order across the
// 64x64 tile. Oracle: a Hilbert curve visits every cell of its tile once,
// each cell beside the one before.
#[test]
fn hilbert_indices_walk_the_tile_one_neighbouring_cell_at_a_time() {
    let width = super::HILBERT_WIDTH;
    let mut cells = vec![None; (width * width) as usize];
    for y in 0..width {
        for x in 0..width {
            let index = super::hilbert_index(x, y) as usize;
            assert!(
                cells.get(index).is_some_and(Option::is_none),
                "({x}, {y}) has index {index}, outside the tile or taken"
            );
            cells[index] = Some((x, y));
        }
    }
    for (index, pair) in cells.windows(2).enumerate() {
        let ((ax, ay), (bx, by)) = (pair[0].unwrap(), pair[1].unwrap());
        assert_eq!(
            ax.abs_diff(bx) + ay.abs_diff(by),
            1,
            "index {index} at ({ax}, {ay}) is not beside the next at ({bx}, {by})"
        );
    }
}

/// View depth at the image's origin in metres, and its rise per pixel
/// across and down: unequal, so a mip that swaps axes or blocks is off.
const LINEAR_DEPTH: f64 = 2.0;
const LINEAR_GRADIENT: [f64; 2] = [0.011, 0.017];

// Defect: the depth prefilter (XeGTAO_PrefilterDepths16x16, one group to a
// 16x16 tile) filters a texel from a block other than its own children (a
// wrong tile origin, stride or axis), leaves texels unwritten where the
// target is not a multiple of 16, or clamps a one-texel-wide mip's children otherwise than texture
// loads clamp. Oracle: at a 10000 m radius every child lies in the
// filter's full-weight band, so each mip texel is its children's mean; over
// a view depth linear in the pixel position, that mean is the depth at the
// mean of their pixel centres. A mip is the one before's extent halved,
// rounded down, and at least one texel, as texture mip extents are, and a
// child beyond it clamps to its last texel, as loads do. A half float adds
// its own rounding each time a depth is stored, which WGSL leaves to the
// device: up to its whole step, 2^-10 of the depth. Mip 4 is filtered from
// stored depths, so it takes two. The full floats of a device that cannot
// store half floats hold the mean itself.
#[test]
fn depth_mips_hold_the_linear_depth_at_their_childrens_centre() {
    let Some(half) = crate::test_support::device() else {
        return;
    };
    let full = crate::test_support::device_without(
        wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
    )
    .expect("device available");
    assert_eq!(
        super::depth_format(&full.0),
        wgpu::TextureFormat::R32Float,
        "core WebGPU stores no half floats"
    );
    for (device, queue) in [half, full] {
        depth_mips_hold_the_linear_depth(&device, &queue);
    }
}

fn depth_mips_hold_the_linear_depth(device: &wgpu::Device, queue: &wgpu::Queue) {
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(device), queue).now();
    for size in [[129, 113], [37, 5], [3, 1]] {
        let projection =
            crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
        let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
        view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
        view.projection = projection.to_cols_array_2d();
        // Reversed-Z infinite depth: device depth is near / view depth.
        let fragment = format!(
            "let z={LINEAR_DEPTH}+{gx}*pixel.x+{gy}*pixel.y; var o:Output; o.normal=gbuffer_encode_normals(vec3(0.,0.,1.),vec3(0.,0.,1.)); o.depth={near}/z; return o;",
            gx = LINEAR_GRADIENT[0],
            gy = LINEAR_GRADIENT[1],
            near = projection.w_axis.z,
        );
        let (depth, normals) = rasterize(device, queue, size, &fragment);
        let mut encoder = device.create_command_encoder(&Default::default());
        ao.encode(
            device,
            queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            crate::settings::AmbientOcclusionQuality::Low,
            10000.0,
            0,
            None,
        );
        queue.submit([encoder.finish()]);
        let pyramid = ao.depth_pyramid().unwrap();
        for mip in 0..pyramid.mip_level_count() {
            let stride = (pyramid.width() >> mip).max(1);
            let texels = read_mip(device, queue, pyramid, mip);
            let rounding = match (pyramid.format(), mip) {
                (wgpu::TextureFormat::R32Float, _) => 0.,
                (_, 4) => 2. / 1024.,
                _ => 1. / 1024.,
            };
            let extent = size.map(|extent| (extent >> mip).max(1));
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let expected = LINEAR_DEPTH
                        + LINEAR_GRADIENT[0] * centre(x, mip, size[0])
                        + LINEAR_GRADIENT[1] * centre(y, mip, size[1]);
                    let measured = f64::from(texels[(y * stride + x) as usize]);
                    assert!(
                        (measured - expected).abs() <= 1e-4 + rounding * expected,
                        "{:?} {size:?} mip {mip} texel ({x}, {y}): {measured} m, expected {expected} m",
                        pyramid.format()
                    );
                }
            }
        }
    }
}

/// The mean pixel centre, along one axis of `extent` pixels, of the
/// full-resolution pixels a texel of `mip` filters.
fn centre(texel: u32, mip: u32, extent: u32) -> f64 {
    if mip == 0 {
        return f64::from(texel) + 0.5;
    }
    let children = (extent >> (mip - 1)).max(1);
    let second = (2 * texel + 1).min(children - 1);
    (centre(2 * texel, mip - 1, extent) + centre(second, mip - 1, extent)) / 2.0
}

/// One mip level of the depth pyramid, row-major at the level's extent, in
/// either of its formats.
fn read_mip(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip: u32,
) -> Vec<f32> {
    let bytes = crate::test_support::read_mip(device, queue, texture, mip);
    match texture.format() {
        wgpu::TextureFormat::R16Float => bytes
            .chunks_exact(2)
            .map(crate::test_support::half)
            .collect(),
        wgpu::TextureFormat::R32Float => bytemuck::pod_collect_to_vec(&bytes),
        format => unreachable!("a {format:?} depth pyramid"),
    }
}

/// The shared plane-and-wall fixture's depth and normals
/// (`test_geometry::plane_and_wall`), unlit.
fn analytic_geometry(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 2],
    projection: glam::Mat4,
    wall: bool,
    rotated: bool,
    plate: Option<std::ops::Range<u32>>,
) -> (wgpu::TextureView, wgpu::TextureView) {
    use crate::stages::opaque::test_geometry::{PlaneAndWall, Wall, plane_and_wall};
    let fixture = PlaneAndWall {
        wall: wall.then_some(Wall::Facing([0.; 3])),
        rotated,
        plate,
        ..PlaneAndWall::plane()
    };
    let [depth, normals, _] = plane_and_wall(device, queue, size, projection, &fixture);
    (depth, normals)
}

/// The depth and normal targets a full-screen triangle writes
/// (`test_geometry::rasterize`).
fn rasterize(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 2],
    fragment: &str,
) -> (wgpu::TextureView, wgpu::TextureView) {
    let [depth, normals, _] =
        crate::stages::opaque::test_geometry::rasterize(device, queue, size, fragment);
    (depth, normals)
}

// Retained resources must keep the actual GPU groups; new input identities must
// replace only their users. A fresh stage is the roundtrip oracle for avoiding
// stale bindings, including replacement views of the same size and texture.
#[test]
fn bind_groups_reuse_resources_and_follow_replaced_inputs() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    let size = [129, 113];
    let projection = crate::perspective(1.0, size[0] as f32 / size[1] as f32, 0.1);
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = analytic_geometry(&device, &queue, size, projection, false, false, None);
    let encode = |ao: &mut super::AmbientOcclusion,
                  depth: &wgpu::TextureView,
                  normals: &wgpu::TextureView,
                  quality,
                  radius| {
        let mut encoder = device.create_command_encoder(&Default::default());
        let output = ao.encode(
            &device,
            &queue,
            &mut encoder,
            depth,
            normals,
            &view,
            quality,
            radius,
            0,
            None,
        );
        queue.submit([encoder.finish()]);
        let pixels = crate::test_support::read(&device, &queue, output.texture(), 4);
        let groups = std::array::from_fn::<_, 4, _>(|i| ao.groups[i].cached().unwrap().clone());
        (groups, pixels)
    };
    let quality = crate::settings::AmbientOcclusionQuality::High;
    let (first, initial) = encode(&mut ao, &depth, &normals, quality, 1.0);
    let (same, repeated) = encode(&mut ao, &depth, &normals, quality, 1.0);
    assert_eq!(first, same, "unchanged resources allocated new groups");
    assert_eq!(initial, repeated);
    let (changed_params, _) = encode(
        &mut ao,
        &depth,
        &normals,
        crate::settings::AmbientOcclusionQuality::Ultra,
        0.5,
    );
    assert_eq!(
        first, changed_params,
        "uniform contents changed group identity"
    );

    let (wall_depth, wall_normals) =
        analytic_geometry(&device, &queue, size, projection, true, false, None);
    let (new_depth, wall) = encode(&mut ao, &wall_depth, &normals, quality, 1.0);
    assert_ne!(
        first[0], new_depth[0],
        "same-size replacement depth was ignored"
    );
    assert_eq!(first[1..], new_depth[1..]);
    assert_ne!(initial, wall, "fixture must expose stale depth bindings");
    let (new_normals, result) = encode(&mut ao, &wall_depth, &wall_normals, quality, 1.0);
    for i in [0, 1, 3] {
        assert_eq!(new_depth[i], new_normals[i]);
    }
    assert_ne!(
        new_depth[2], new_normals[2],
        "replacement normals were ignored"
    );
    let mut fresh =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let (_, expected) = encode(&mut fresh, &wall_depth, &wall_normals, quality, 1.0);
    assert_eq!(result, expected, "replacement inputs used stale bindings");

    let depth_view = wall_depth.texture().create_view(&Default::default());
    let (new_view, result) = encode(&mut ao, &depth_view, &wall_normals, quality, 1.0);
    assert_ne!(new_normals[0], new_view[0], "new view identity was ignored");
    assert_eq!(new_normals[1..], new_view[1..]);
    assert_eq!(result, expected);

    let (small_depth, small_normals) =
        analytic_geometry(&device, &queue, [17, 19], projection, false, false, None);
    let (resized, result) = encode(&mut ao, &small_depth, &small_normals, quality, 1.0);
    for i in 0..4 {
        assert_ne!(new_view[i], resized[i], "resize retained stale group {i}");
    }
    let (_, expected) = encode(&mut fresh, &small_depth, &small_normals, quality, 1.0);
    assert_eq!(result, expected, "resize used stale bindings");
    let (same, _) = encode(&mut ao, &small_depth, &small_normals, quality, 1.0);
    assert_eq!(resized, same);
    println!(
        "XeGTAO groups: first frame 4; retained frame 0; depth replacement 1; normals replacement 1; replacement depth view 1; resize 4"
    );
}

// A depth texel belongs to the ray that rasterized it, including TAA/FSR's
// subpixel offset. The oracle is an inverse homogeneous projection, not a
// second copy of XeGTAO's reconstruction. A front-facing plane keeps its
// depth under jitter while its view-space XY moves with the raster ray.
#[test]
fn jittered_depth_reconstructs_its_raster_ray() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [17, 19];
    for projection in [
        crate::perspective(1.0, size[0] as f32 / size[1] as f32, 0.1),
        // The renderer accepts finite reversed-Z perspective too. Forward-Z
        // and orthographic cameras do not enable XeGTAO.
        glam::camera::rh::proj::directx::perspective(
            1.0,
            size[0] as f32 / size[1] as f32,
            100.,
            0.1,
        ),
    ] {
        for jitter_pixels in [[0., 0.], [0.3, -0.45], [-0.3, 0.45]] {
            let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
            view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
            view.projection = projection.to_cols_array_2d();
            view.jitter = [
                jitter_pixels[0] / size[0] as f32,
                jitter_pixels[1] / size[1] as f32,
            ];
            let raster = glam::Mat4::from_translation(glam::Vec3::new(
                2. * view.jitter[0],
                2. * view.jitter[1],
                0.,
            )) * projection;
            let (depth, normals) =
                analytic_geometry(&device, &queue, size, raster, false, false, None);
            let mut ao =
                super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                    .now();
            let mut encoder = device.create_command_encoder(&Default::default());
            ao.encode(
                &device,
                &queue,
                &mut encoder,
                &depth,
                &normals,
                &view,
                crate::settings::AmbientOcclusionQuality::High,
                1.,
                0,
                None,
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("XeGTAO raster-ray observation"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{}\n{}",
                        crate::shading::compose(&[&super::XE_GTAO]),
                        r#"
@group(1) @binding(0) var<storage, read_write> rays:array<vec4<f32>>;
@compute @workgroup_size(8,8)
fn observe(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.size) { return; }
    let uv=(vec2<f32>(id.xy)+0.5)*p.pixel_size;
    rays[id.y*p.size.x+id.x]=vec4(position(uv,view_depth(id.xy)),1.);
}
"#,
                    )
                    .into(),
                ),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("XeGTAO raster-ray observation"),
                layout: None,
                module: &module,
                entry_point: Some("observe"),
                compilation_options: Default::default(),
                cache: None,
            });
            let output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("XeGTAO reconstructed rays"),
                size: u64::from(size[0] * size[1]) * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("XeGTAO raster-ray inputs"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ao.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth),
                    },
                ],
            });
            let outputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("XeGTAO raster-ray outputs"),
                layout: &pipeline.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: output.as_entire_binding(),
                }],
            });
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &inputs, &[]);
                pass.set_bind_group(1, &outputs, &[]);
                pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
            }
            queue.submit([encoder.finish()]);
            let words = crate::test_support::read_words(&device, &queue, &output);
            let inverse = raster.inverse();
            let device_depth = (raster * glam::Vec4::new(0., 0., -3., 1.)).z / 3.;
            for (pixel, words) in words.chunks_exact(4).enumerate() {
                let x = (pixel % size[0] as usize) as f32 + 0.5;
                let y = (pixel / size[0] as usize) as f32 + 0.5;
                let h = inverse
                    * glam::Vec4::new(
                        2. * x / size[0] as f32 - 1.,
                        1. - 2. * y / size[1] as f32,
                        device_depth,
                        1.,
                    );
                let expected = h.truncate() / h.w;
                let expected = glam::Vec3::new(expected.x, expected.y, -expected.z);
                let observed = glam::Vec3::new(
                    f32::from_bits(words[0]),
                    f32::from_bits(words[1]),
                    f32::from_bits(words[2]),
                );
                assert!(
                    observed.distance(expected) < 0.00001,
                    "pixel {pixel}: AO reconstructed {observed:?}, raster ray was {expected:?}"
                );
            }
        }
    }
}

/// An accumulated visibility's texels, row-major, in the 255ths XeGTAO's
/// own output steps by, each rounded to the nearest.
fn visibility_steps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    visibility: &wgpu::TextureView,
) -> Vec<u32> {
    visibility_values(device, queue, visibility)
        .into_iter()
        .map(|value| (value * 255.).round() as u32)
        .collect()
}

/// An accumulated visibility's texels, row-major, as it keeps them.
fn visibility_values(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    visibility: &wgpu::TextureView,
) -> Vec<f32> {
    visibility_texels(device, queue, visibility.texture())
        .into_iter()
        .map(|texel| texel[0])
        .collect()
}

/// An ambient visibility target's texels, row-major: visibility, then the
/// world-space bent normal (`diagnostics::ambient_visibility`).
fn visibility_texels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Vec<[f32; 4]> {
    assert_eq!(
        texture.format(),
        crate::view::targets::AMBIENT_VISIBILITY_FORMAT
    );
    let words: Vec<u32> =
        bytemuck::pod_collect_to_vec(&crate::test_support::read(device, queue, texture, 4));
    words
        .into_iter()
        .map(crate::diagnostics::ambient_visibility)
        .collect()
}

// Defects: temporal pass-through, stale history across disocclusion/reset,
// or camera translation mistaken for disocclusion. Feed a scalar visibility
// signal with known mean over an independently rasterized plane; inspect the
// numerical AO buffer, not the appearance of the lit image.
#[test]
fn temporal_visibility_accumulates_and_rejects_invalid_history() {
    use crate::{
        settings::AmbientOcclusionQuality as Quality,
        view::history::{CameraFrame, CameraHistory},
    };
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [17, 19];
    for projection in [
        crate::perspective(60f32.to_radians(), 17.0 / 19.0, 0.1),
        glam::camera::rh::proj::directx::perspective(60f32.to_radians(), 17.0 / 19.0, 10.0, 0.1),
    ] {
        let make = |label, format| crate::view::targets::target(&device, label, size, format);
        let ao = make("noisy scalar visibility", wgpu::TextureFormat::R32Uint);
        let motion = make("plane velocity", wgpu::TextureFormat::Rgba16Float);
        let write = |view: &wgpu::TextureView, bytes: &[u8], bpp| {
            queue.write_texture(
                view.texture().as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size[0] * bpp),
                    rows_per_image: None,
                },
                view.texture().size(),
            )
        };
        write(
            &motion,
            bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
            8,
        );
        let plane = |distance: f32| {
            rasterize(
                &device,
                &queue,
                size,
                &format!(
                    "var o:Output; o.normal=vec4(0.); o.depth={}; return o;",
                    projection
                        .project_point3(glam::Vec3::new(0., 0., -distance))
                        .z
                ),
            )
            .0
        };
        let depth = plane(3.0);
        let closer = plane(2.5);
        let disoccluded = plane(6.0);
        let mut temporal =
            super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
        let mut camera_history = CameraHistory::default();
        let mut camera = CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection,
            jitter: [0.; 2],
        };
        let mut render = |value: u32,
                          depth: &wgpu::TextureView,
                          camera: CameraFrame,
                          reset: bool,
                          skip: bool,
                          quality,
                          radius| {
            write(
                &ao,
                bytemuck::cast_slice(&vec![value; (size[0] * size[1]) as usize]),
                4,
            );
            let history = camera_history.begin(camera, reset, glam::DVec3::ZERO, 0.0, 0);
            if !skip {
                let mut encoder = device.create_command_encoder(&Default::default());
                temporal.encode(
                    &device,
                    &queue,
                    &mut encoder,
                    &ao,
                    depth,
                    &motion,
                    history,
                    quality,
                    radius,
                    None,
                );
                queue.submit([encoder.finish()]);
            }
            camera_history.finish(history);
            temporal.settle(true);
            if skip {
                return Vec::new();
            }
            visibility_steps(&device, &queue, temporal.output().unwrap())
        };
        let mut settled = Vec::new();
        for frame in 0..16 {
            settled = render(
                if frame % 2 == 0 { 51 } else { 204 },
                &depth,
                camera,
                frame == 0,
                false,
                Quality::Medium,
                1.0,
            );
        }
        // Equal numbers of 0.2 and 0.8 visibility samples have mean 0.5.
        assert!(
            settled.iter().all(|&v| (v as f32 - 127.5).abs() < 2.0),
            "AO did not accumulate the signal's known mean"
        );
        camera.view = glam::Mat4::from_translation(glam::Vec3::new(0., 0., 0.5));
        // The old plane depth is 3m; the new camera sees it at 2.5m.
        write(
            &motion,
            bytemuck::cast_slice(&vec![
                [0u16, 0, 0x3800, 0x3c00];
                (size[0] * size[1]) as usize
            ]),
            8,
        );
        let moved = render(204, &closer, camera, false, false, Quality::Medium, 1.0);
        write(
            &motion,
            bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
            8,
        );
        assert!(
            moved.iter().all(|&v| v < 150),
            "camera motion discarded valid plane history"
        );
        let revealed = render(
            255,
            &disoccluded,
            camera,
            false,
            false,
            Quality::Medium,
            1.0,
        );
        assert!(
            revealed.iter().all(|&v| v == 255),
            "newly revealed depth inherited old occlusion"
        );
        let cut = render(51, &depth, camera, true, false, Quality::Medium, 1.0);
        assert!(
            cut.iter().all(|&v| v == 51),
            "camera cut retained old visibility"
        );
        render(51, &depth, camera, false, true, Quality::Medium, 1.0);
        let resumed = render(204, &depth, camera, false, false, Quality::Medium, 1.0);
        assert!(
            resumed.iter().all(|&v| v == 204),
            "disabled AO retained history"
        );
        let radius = render(51, &depth, camera, false, false, Quality::Medium, 2.0);
        assert!(
            radius.iter().all(|&v| v == 51),
            "new radius retained old visibility"
        );
        let quality = render(204, &depth, camera, false, false, Quality::High, 2.0);
        assert!(
            quality.iter().all(|&v| v == 204),
            "new quality retained old visibility"
        );
        for (first, second) in [(0.01, -1.0), (f32::NAN, f32::NAN), (10000., f32::INFINITY)] {
            render(51, &depth, camera, true, false, Quality::High, first);
            let mean = render(204, &depth, camera, false, false, Quality::High, second);
            assert!(
                mean.iter().all(|&v| (v as f32 - 127.5).abs() < 2.0),
                "equivalent radii {first} and {second} discarded the first sample"
            );
        }
    }
}

// A chase camera and the observed plane translate together: the plane's
// raster coverage and view depth are unchanged even though its world pose
// changes. Its AO history must survive just as it does at rest.
#[test]
fn temporal_visibility_keeps_history_when_the_receiver_follows_the_camera() {
    use crate::{
        settings::AmbientOcclusionQuality as Quality,
        view::history::{CameraFrame, CameraHistory},
    };
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [17, 19];
    let make = |label, format| crate::view::targets::target(&device, label, size, format);
    let ao = make("receiver scalar visibility", wgpu::TextureFormat::R32Uint);
    let motion = make("receiver velocity", wgpu::TextureFormat::Rgba16Float);
    let write = |view: &wgpu::TextureView, bytes: &[u8], bpp| {
        queue.write_texture(
            view.texture().as_image_copy(),
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * bpp),
                rows_per_image: None,
            },
            view.texture().size(),
        )
    };
    write(
        &motion,
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        8,
    );
    let (depth, _) = rasterize(
        &device,
        &queue,
        size,
        "var o:Output; o.normal=vec4(0.); o.depth=0.1/3.0; return o;",
    );
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut temporal =
        super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
    let mut camera_history = CameraHistory::default();
    for frame in 0..16 {
        let value = if frame % 2 == 0 { 51u32 } else { 204 };
        write(
            &ao,
            bytemuck::cast_slice(&vec![value; (size[0] * size[1]) as usize]),
            4,
        );
        // The receiver stays three metres ahead of this translating camera.
        let camera = CameraFrame {
            view: glam::Mat4::from_translation(glam::Vec3::new(0., 0., frame as f32 * 0.5)),
            projection,
            jitter: [0.; 2],
        };
        let history = camera_history.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
        let mut encoder = device.create_command_encoder(&Default::default());
        temporal.encode(
            &device,
            &queue,
            &mut encoder,
            &ao,
            &depth,
            &motion,
            history,
            Quality::Medium,
            1.0,
            None,
        );
        queue.submit([encoder.finish()]);
        camera_history.finish(history);
        temporal.settle(true);
    }
    let measured = visibility_steps(&device, &queue, temporal.output().unwrap());
    assert!(
        measured.iter().all(|&v| (v as f32 - 127.5).abs() < 2.0),
        "co-moving receiver lost its visibility history: {}",
        measured[0]
    );
}

// Plausible defects (AO-5, D-189): testing each integer bilinear tap against
// `expected_depth` within 1% rejects every tap on a grazing perspective plane
// (> 1%/px slope) under subpixel TAA/FSR3 jitter, resetting AO history to
// `count = 1` every jittered frame; or accepting discontinuous 2x2 footprints
// bleeds foreground occlusion across a > 2x silhouette cliff.
#[test]
fn grazing_perspective_plane_keeps_bilinear_history_under_subpixel_jitter() {
    use crate::{
        settings::AmbientOcclusionQuality as Quality,
        view::history::{CameraFrame, CameraHistory},
    };
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [17, 19];
    let make = |label, format| crate::view::targets::target(&device, label, size, format);
    let ao = make("jittered grazing visibility", wgpu::TextureFormat::R32Uint);
    let motion = make("stationary velocity", wgpu::TextureFormat::Rgba16Float);
    let write = |view: &wgpu::TextureView, bytes: &[u8], bpp| {
        queue.write_texture(
            view.texture().as_image_copy(),
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * bpp),
                rows_per_image: None,
            },
            view.texture().size(),
        )
    };
    write(
        &motion,
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        8,
    );
    // Rows u.y < 5 are a near silhouette cliff (z = 2 m, device depth 0.05);
    // rows u.y >= 5 are a grazing perspective plane whose 1/Z is affine in
    // screen coordinates and whose depth varies ~6-15% per row (> 1% per tap).
    let scene_depth = |shift: [f32; 2]| {
        rasterize(
            &device,
            &queue,
            size,
            &format!(
                "let uy=pixel.y+{sy:.6}; var o:Output; o.normal=vec4(0.); \
                 o.depth=select(0.002+0.0003*(uy-5.0),0.05,uy<5.0); \
                 if pixel.x<3. && pixel.y<3. {{
                     let corner = pixel.x>2. && pixel.y>2.;
                     o.depth=select(0.1/select(4.,6.,corner),0.1/(48./11.),{sy:.6}>0.);
                 }} return o;",
                sy = shift[1],
            ),
        )
        .0
    };
    let depth_even = scene_depth([0.0, 0.0]);
    let depth_odd = scene_depth([0.5, 0.5]);
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut temporal =
        super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
    let mut camera_history = CameraHistory::default();
    let mut cliff_frame1 = 0u32;
    for frame in 0..16 {
        let odd = frame % 2 == 1;
        // On frame 0, paint the near cliff dark (20) and the grazing plane
        // bright (204); on frame 1 (shifted +0.5 px down so row 4 lands on the
        // disoccluded grazing plane while its bilinear footprint straddles row
        // 4's old cliff depth 2 m and row 5's plane depth 33 m), row 4 must
        // reject the > 2x cliff tap rather than blending the cliff's 20.
        let mut texels = vec![if odd { 204u32 } else { 51 }; (size[0] * size[1]) as usize];
        if frame == 0 {
            for x in 0..size[0] as usize {
                for y in 0..5 {
                    texels[y * size[0] as usize + x] = 20;
                }
                for y in 5..size[1] as usize {
                    texels[y * size[0] as usize + x] = 51;
                }
            }
        }
        write(&ao, bytemuck::cast_slice(&texels), 4);
        let jitter = if odd {
            [-1.0 / size[0] as f32, 1.0 / size[1] as f32]
        } else {
            [0.0, 0.0]
        };
        let camera = CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection,
            jitter,
        };
        let history = camera_history.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
        let mut encoder = device.create_command_encoder(&Default::default());
        temporal.encode(
            &device,
            &queue,
            &mut encoder,
            &ao,
            if odd { &depth_odd } else { &depth_even },
            &motion,
            history,
            Quality::Medium,
            1.0,
            None,
        );
        queue.submit([encoder.finish()]);
        camera_history.finish(history);
        temporal.settle(true);
        if frame == 1 {
            let step1 = visibility_steps(&device, &queue, temporal.output().unwrap());
            cliff_frame1 = step1[4 * size[0] as usize + 8];
            // The newly visible 48/11 m surface has no tap at its depth.
            // Three 4 m samples and one 6 m sample only average to it.
            assert_eq!(
                step1[size[0] as usize + 1],
                204,
                "a disocclusion inherited darkness from a nonplanar corner"
            );
        }
    }
    // At frame 1, row 4 (`uy = 5.0`, expected depth 50 m) straddled old row 4
    // (cliff 2 m, visibility 20) and old row 5 (plane 44.4 m, > 1% away): both
    // plane_valid (`max_d > 2 * min_d`) and per-tap 1% reject the 2 m cliff tap,
    // leaving row 4 at frame 1's pure 204 rather than blending 20.
    assert!(
        cliff_frame1 >= 200,
        "2x2 plane check leaked foreground cliff occlusion across >2x depth step: {cliff_frame1}"
    );
    let measured = visibility_steps(&device, &queue, temporal.output().unwrap());
    // Interior grazing-plane rows (`y = 7..16`, ~6-15%/px depth slope) must
    // accumulate across all 16 subpixel-jittered frames (~127.5 mean) instead of
    // resetting to frame 15's raw 204.
    for y in 7..16 {
        let v = measured[y * size[0] as usize + 8];
        assert!(
            (v as f32 - 127.5).abs() < 4.0,
            "grazing row {y} dropped bilinear AO history under subpixel jitter: {v}"
        );
    }
}

/// A still camera before a still plane 3 m away: the temporal pass alone,
/// fed each frame's visibility as numbers, its accumulated visibility read
/// back as numbers.
struct StillReceiver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    size: [u32; 2],
    visibility: wgpu::TextureView,
    depth: wgpu::TextureView,
    motion: wgpu::TextureView,
    temporal: super::temporal::Temporal,
    cameras: crate::view::history::CameraHistory,
    frames: u32,
}
impl StillReceiver {
    fn new(size: [u32; 2]) -> Option<Self> {
        let (device, queue) = crate::test_support::device()?;
        let make = |label, format| crate::view::targets::target(&device, label, size, format);
        let visibility = make("still receiver visibility", wgpu::TextureFormat::R32Uint);
        // No motion, and a valid depth motion of none.
        let motion = make("still receiver motion", wgpu::TextureFormat::Rgba16Float);
        queue.write_texture(
            motion.texture().as_image_copy(),
            bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 8),
                rows_per_image: None,
            },
            motion.texture().size(),
        );
        let (depth, _) = rasterize(
            &device,
            &queue,
            size,
            "var o:Output; o.normal=vec4(0.); o.depth=0.1/3.0; return o;",
        );
        let temporal =
            super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
        Some(Self {
            device,
            queue,
            size,
            visibility,
            depth,
            motion,
            temporal,
            cameras: Default::default(),
            frames: 0,
        })
    }
    /// Accumulates one frame of `visibility` (0 to 255 a pixel, row-major)
    /// and returns the accumulated visibility, likewise.
    fn frame(&mut self, visibility: &[u32]) -> Vec<u32> {
        self.queue.write_texture(
            self.visibility.texture().as_image_copy(),
            bytemuck::cast_slice(visibility),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.size[0] * 4),
                rows_per_image: None,
            },
            self.visibility.texture().size(),
        );
        let camera = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(
                60f32.to_radians(),
                self.size[0] as f32 / self.size[1] as f32,
                0.1,
            ),
            jitter: [0.; 2],
        };
        let history = self
            .cameras
            .begin(camera, self.frames == 0, glam::DVec3::ZERO, 0.0, 0);
        self.frames += 1;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.temporal.encode(
            &self.device,
            &self.queue,
            &mut encoder,
            &self.visibility,
            &self.depth,
            &self.motion,
            history,
            crate::settings::AmbientOcclusionQuality::Medium,
            1.0,
            None,
        );
        self.queue.submit([encoder.finish()]);
        self.cameras.finish(history);
        self.temporal.settle(true);
        visibility_steps(&self.device, &self.queue, self.temporal.output().unwrap())
    }
    fn pixels(&self) -> usize {
        (self.size[0] * self.size[1]) as usize
    }
    /// Moves the receiver to `distance` metres from the camera, without
    /// motion: what the next frame finds there is another surface.
    fn stand_at(&mut self, distance: f32) {
        (self.depth, _) = rasterize(
            &self.device,
            &self.queue,
            self.size,
            &format!(
                "var o:Output; o.normal=vec4(0.); o.depth={:?}; return o;",
                0.1 / distance
            ),
        );
    }
}

// Defect: the history's depth kept so coarsely that its rounding, not the
// surface, decides the 1% test that says whether a history belongs to it
// (DiligentFX's, AO-5). Oracle: the threshold less what the kept depth may
// be off by (0.25%, `pack_depth_chart`). A surface whose depth lies 0.74%
// from the one its pixel kept keeps that history, and after two frames holds
// the mean of the two visibilities it was given, 0.2 and 0.8, to one 8-bit
// step; one 1.26% away restarts and holds the second alone. The kept depths
// lie just above 2 m, where a half float's step is the greatest part of the
// depth, 0.4, 0.6 and 0.98 of the way between two codes 1/128 m apart:
// rounded down, rounded up, and where one bit fewer would be 0.38% off.
#[test]
fn the_history_s_depth_test_holds_within_its_depth_s_rounding() {
    let Some(mut receiver) = StillReceiver::new([9, 7]) else {
        return;
    };
    let pixels = receiver.pixels();
    for part in [0.4, 0.6, 0.98] {
        let kept = 2. + part / 128.;
        for toward in [1., -1.] {
            for (apart, stands) in [(0.0074, true), (0.0126, false)] {
                // The first frame of a run takes no history.
                receiver.frames = 0;
                receiver.stand_at(kept);
                receiver.frame(&vec![51; pixels]);
                receiver.stand_at(kept * (1. + toward * apart));
                let seen = receiver.frame(&vec![204; pixels]);
                let expected = if stands { 127.5 } else { 204. };
                assert!(
                    seen.iter()
                        .all(|&value| (value as f32 - expected).abs() <= 1.),
                    "kept at {kept} m and {apart} of it {toward:+}: {:?}, history standing {stands}",
                    &seen[..3]
                );
            }
        }
    }
}

// Defects: a field of the history's depth and statistics word
// (`pack_depth_chart`, #1077) spilling into its neighbour; a depth whose
// code is infinity, or zero, which is the sky's; a depth further off than a
// quarter of the 1% test it feeds; or a frame count whose steps are so
// coarse that one frame more rounds back to the same code, so the history
// never reaches 32 frames. The shader's own functions run on the GPU, every
// field changing at once. Oracles: the values given, to the precision the
// word states for each field, and AO-7's count, one more a frame up to 32.
#[test]
fn the_history_s_depth_and_statistics_survive_their_packing() {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    // The depths the renderer meets, then a sweep of them, 1.5% apart.
    let depths = [0.0, 0.05, 1.0, 10.0, 500.0, 65504.0]
        .into_iter()
        .chain((0..900).map(|step| 0.05 * 1.015_f32.powi(step)));
    let given: Vec<[f32; 4]> = depths
        .enumerate()
        .map(|(i, depth)| {
            [
                depth,
                ((i * 37) % 128) as f32 / 127.,
                ((i * 11) % 101) as f32 / 400.,
                (1 + (i * 7) % 32) as f32,
            ]
        })
        .collect();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("AO history word round trip"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "{}\n{}",
                crate::shading::compose(&[&super::temporal::TEMPORAL_MODULE]),
                r#"
@group(0) @binding(20) var<storage, read> given: array<vec4<f32>>;
@group(0) @binding(21) var<storage, read_write> kept: array<vec4<f32>>;
@group(0) @binding(22) var<storage, read_write> counts: array<f32, 32>;
@compute @workgroup_size(1)
fn observe(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = given[id.x];
    let word = pack_depth_chart(v.x, v.y, v.z, v.w);
    kept[id.x] = vec4(chart_depth(word), chart_state(word));
    if id.x == 0u {
        // The count as `resolve_samples` carries it from frame to frame.
        var count = 1.0;
        for (var frame = 0u; frame < 32u; frame++) {
            let stored = chart_state(pack_depth_chart(1.0, 0.5, 0.1, count)).z;
            counts[frame] = stored;
            count = min(stored + 1.0, MAX_HISTORY);
        }
    }
}
"#,
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("AO history word round trip"),
        layout: None,
        module: &module,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("AO history values"),
        contents: bytemuck::cast_slice(&given),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = |size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AO history values read back"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let (kept, counts) = (output(input.size()), output(32 * 4));
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("AO history word round trip"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[(20, &input), (21, &kept), (22, &counts)].map(|(binding, buffer)| {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }),
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        super::dispatch(&mut pass, &pipeline, &group, [given.len() as u32, 1]);
    }
    queue.submit([encoder.finish()]);
    let read = |buffer| -> Vec<f32> {
        crate::test_support::read_words(&device, &queue, buffer)
            .into_iter()
            .map(f32::from_bits)
            .collect()
    };
    for (&[depth, fast, deviation, count], kept) in given.iter().zip(read(&kept).chunks_exact(4)) {
        // The farthest depths, past the greatest finite code, take it.
        let off = if depth > 65280. { 0.0035 } else { 0.0025 };
        assert!(
            (kept[0] - depth).abs() <= off * depth,
            "depth {depth} m kept as {} m",
            kept[0]
        );
        assert!(
            (kept[1] - fast).abs() <= 1e-6,
            "fast {fast} kept as {}",
            kept[1]
        );
        assert!(
            (kept[2] - deviation).abs() <= 0.125 / 127. + 1e-6,
            "deviation {deviation} kept as {}",
            kept[2]
        );
        assert!(
            (kept[3] - count).abs() <= 1e-6,
            "count {count} kept as {}",
            kept[3]
        );
    }
    let counts = read(&counts);
    for (frame, &count) in counts.iter().enumerate() {
        let frames = (frame + 1) as f32;
        assert!(
            (count - frames).abs() <= 1e-6 && (frame == 0 || count > counts[frame - 1]),
            "after {frames} frames the history counts {count}: {counts:?}"
        );
    }
    assert_eq!(counts[31], 32., "the count stalled short of its cap");
}

// Defects: the accumulation keeping its visibility twice, in its history
// and in a copy the frame reads (four bytes a pixel, sgl#960), a wider
// history (the Rgba32Float visibility and bent normal took 56 B/px before
// D-178 packed them into one R32Uint word), working and bent targets at
// full width under the checkerboard, which writes half of them, or a frame
// that writes the half the next frame reads from.
// Oracles: the budget the stage states (README, Temporal filtering): of its
// own targets XeGTAO's working word and bent normal take 4 bytes each a
// pixel at full rate (Low) and 2 under the checkerboard (Medium), and each
// half of the history 8, a word of visibility and bent normal and a word of
// depth and anti-lag statistics: 24 and 20 bytes a pixel; and the
// History contract's pair: the visibility a frame gives its readers is the
// half it wrote, the next frame's is the other, and what the first frame
// kept is still there, untouched, after the second.
#[test]
fn the_accumulation_keeps_its_visibility_once() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    // Even, so the checkerboard's pairs fill its width.
    let size = [34, 17];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = analytic_geometry(&device, &queue, size, projection, true, false, None);
    let motion = crate::view::targets::target(
        &device,
        "still scene motion",
        size,
        wgpu::TextureFormat::Rgba16Float,
    );
    queue.write_texture(
        motion.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: None,
        },
        motion.texture().size(),
    );
    let quality = crate::settings::AmbientOcclusionQuality::Low;
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut cameras = crate::view::history::CameraHistory::default();
    let camera = crate::view::history::CameraFrame {
        view: glam::Mat4::IDENTITY,
        projection,
        jitter: [0.; 2],
    };
    let mut frames = Vec::new();
    for frame in 0..2 {
        let mut encoder = device.create_command_encoder(&Default::default());
        ao.encode(
            &device,
            &queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            quality,
            1.0,
            frame,
            None,
        );
        let history = cameras.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
        ao.resolve(
            &device,
            &queue,
            &crate::view::compile::Compiler::new(&device),
            &mut super::pass(&mut encoder, None),
            &depth,
            &normals,
            &motion,
            history,
            quality,
            1.0,
        );
        queue.submit([encoder.finish()]);
        cameras.finish(history);
        ao.settle(true);
        let output = ao.output().expect("it resolved a frame");
        frames.push((output.clone(), visibility_values(&device, &queue, output)));
    }
    let half_expected = 16.
        + 8. * f64::from(size[0].div_ceil(2) * size[1].div_ceil(2)) / f64::from(size[0] * size[1]);
    assert_eq!(ao.bytes_per_pixel(), Some(half_expected));
    let [(first_view, first), (second_view, second)] = &frames[..] else {
        unreachable!()
    };
    assert!(first_view != second_view, "one target both frames wrote");
    // XeGTAO's noise differs between the frames, so the second's holds
    // another value somewhere; the first's still holds its own.
    assert!(first != second, "the fixture's frames must differ");
    let kept: Vec<f32> = visibility_texels(&device, &queue, first_view.texture())
        .into_iter()
        .map(|texel| texel[0])
        .collect();
    assert!(&kept == first, "the second frame wrote the first's half");
    let mut encoder = device.create_command_encoder(&Default::default());
    let checkerboard = crate::settings::AmbientOcclusionQuality::Medium;
    ao.encode(
        &device,
        &queue,
        &mut encoder,
        &depth,
        &normals,
        &view,
        checkerboard,
        1.0,
        2,
        None,
    );
    queue.submit([encoder.finish()]);
    assert_eq!(ao.bytes_per_pixel(), Some(20.));
}

/// The pixels whose accumulated visibility is not the mean of the `frames`
/// inputs summed in `sums`, to within one 8-bit step: those whose history
/// did not stand through all of them.
fn set_aside(seen: &[u32], sums: &[u32], frames: u32) -> usize {
    seen.iter()
        .zip(sums)
        .filter(|&(&value, &sum)| (value as f32 - sum as f32 / frames as f32).abs() > 1.0)
        .count()
}

/// The share of a normal variable's readings that pass three standard
/// deviations, the chart's action limit (AO-11): the most pixels of a
/// still receiver that the chart may set a history aside for.
const ACTION_LIMIT_TAIL: f32 = 0.0027;

/// Visibility about `mean` (0 to 255), each pixel of each frame within
/// `spread` of it by a fixed pseudo-random sequence of its own.
fn noisy_visibility(state: &mut u32, pixels: usize, mean: u32, spread: u32) -> Vec<u32> {
    (0..pixels)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 17;
            *state ^= *state << 5;
            mean - spread + *state % (2 * spread + 1)
        })
        .collect()
}

// Defect (#958): at a still receiver the temporal pass never set its history
// aside (DiligentFX's variance gate scales the count by a motion factor that
// is 1 at rest), so an occluder that came or went beside it stayed in the
// accumulated visibility, a sixteenth less each frame: 82% of it after three
// frames. Oracle: a history set aside restarts from the frame's own
// visibility (AO-1's restart), so in the first frame of a change no noise
// could make, and in every frame after it, the accumulated visibility is
// that of the frames since: exactly theirs where they all agree.
#[test]
fn a_still_receiver_lets_go_of_an_occluder_that_came_or_went() {
    let Some(mut receiver) = StillReceiver::new([17, 19]) else {
        return;
    };
    let pixels = receiver.pixels();
    let (open, occluded) = (vec![204u32; pixels], vec![51u32; pixels]);
    for _ in 0..20 {
        receiver.frame(&open);
    }
    // The occluder arrives.
    for frame in 1..=3 {
        let seen = receiver.frame(&occluded);
        assert!(
            seen.iter().all(|&v| v == 51),
            "{frame} frames after an occluder came, the receiver holds visibility {} of 51",
            seen.iter().max().unwrap()
        );
    }
    for _ in 0..20 {
        receiver.frame(&occluded);
    }
    // It leaves.
    for frame in 1..=3 {
        let seen = receiver.frame(&open);
        assert!(
            seen.iter().all(|&v| v == 204),
            "{frame} frames after an occluder left, the receiver holds visibility {} of 204",
            seen.iter().min().unwrap()
        );
    }
}

// Defects: the chart (AO-11) reads a still receiver's own noise as change,
// so it accumulates fewer frames than DiligentFX's pass does at rest; it
// reads a change well beyond that noise late, or follows it part of the
// way; or it sets the new history aside again in the frames after, for the
// change its fast history still holds. Each pixel's visibility is its own
// noise within `spread`/255 of a mean, wide and narrow against the change.
// Oracle: an accumulation counts 1, 2, ... 16 frames from a restart (AO-1,
// AO-7), so that many frames after one it is the arithmetic mean of the
// inputs since: after the first 16 still frames, and in each of the six
// frames after a change of 102/255, five times the wide noise's whole
// range, which restarts it in the change's first frame. A chart whose
// variance is a few frames old may read noise as change at no more pixels
// than its action limit's share of a normal variable.
#[test]
fn a_still_receiver_keeps_its_history_through_noise_and_lets_go_past_it() {
    for spread in [20, 3] {
        let Some(mut receiver) = StillReceiver::new([33, 29]) else {
            return;
        };
        let pixels = receiver.pixels();
        let allowed = (ACTION_LIMIT_TAIL * pixels as f32) as usize;
        let mut state = 0x9e37_79b9_u32;
        // Each pixel's inputs summed over the frames since a restart.
        let mut sums = vec![0u32; pixels];
        let mut frame = |receiver: &mut StillReceiver, mean, sums: &mut [u32]| {
            let inputs = noisy_visibility(&mut state, pixels, mean, spread);
            for (sum, value) in sums.iter_mut().zip(&inputs) {
                *sum += value;
            }
            receiver.frame(&inputs)
        };
        let mut seen = Vec::new();
        for _ in 0..16 {
            seen = frame(&mut receiver, 178, &mut sums);
        }
        let lost = set_aside(&seen, &sums, 16);
        assert!(
            lost <= allowed,
            "noise within {spread}: {lost} of {pixels} pixels do not hold the mean of their 16 still frames"
        );
        // More still frames, so the change meets a history at its full count.
        for _ in 0..16 {
            frame(&mut receiver, 178, &mut sums);
        }
        sums.fill(0);
        for since in 1..=6 {
            let seen = frame(&mut receiver, 76, &mut sums);
            let lost = set_aside(&seen, &sums, since);
            assert!(
                lost <= allowed,
                "noise within {spread}: {since} frames after the change {lost} of {pixels} pixels do not hold the mean of the frames since"
            );
        }
    }
}

// Defect: the chart reads less than the visibility's 8 bits can tell apart
// as change (a variance of exactly zero over a flat neighbourhood, which
// any rounding lies outside), so a flat region restarts on nothing.
// Oracle: one 8-bit step is the least change the input can make, and no
// frame's noise is known to be smaller, so it is followed at the
// accumulation's rate (AO-7, MAX_HISTORY = 32): a thirty-second of the step
// a frame leaves the 8-bit result at the old level until (31/32)^k falls
// below a half, at the twenty-second frame, where a restart would show the
// new level at once.
#[test]
fn a_still_receiver_follows_one_step_of_visibility_at_the_accumulations_rate() {
    let Some(mut receiver) = StillReceiver::new([17, 19]) else {
        return;
    };
    let pixels = receiver.pixels();
    for _ in 0..36 {
        receiver.frame(&vec![204; pixels]);
    }
    for frame in 1..=21 {
        let seen = receiver.frame(&vec![205; pixels]);
        assert!(
            seen.iter().all(|&v| v == 204),
            "{frame} frames after one step of visibility the receiver holds {}",
            seen.iter().max().unwrap()
        );
    }
    let seen = receiver.frame(&vec![205; pixels]);
    assert!(
        seen.iter().all(|&v| v == 205),
        "the receiver never followed the step: {}",
        seen[0]
    );
}

// Defect: the chart reads XeGTAO's own noise, which the spatial denoise
// leaves alike between neighbours, as change, and sets a still scene's
// history aside: the stationary noise the temporal pass exists to average
// returns. The whole stage runs over the plane-and-wall fixture at its
// noisiest level, the noise index advancing as the renderer advances it.
// Oracle: at rest the accumulation counts 1, 2, ... 16 frames (AO-1, AO-7),
// so after 16 frames a pixel whose history stood is the arithmetic mean of
// the 16 denoised frames it was given; no more pixels than the chart's
// action limit's share of a normal variable may hold anything else.
#[test]
fn a_still_scenes_own_noise_keeps_its_history() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [129, 113];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = analytic_geometry(&device, &queue, size, projection, true, false, None);
    let motion = crate::view::targets::target(
        &device,
        "still scene motion",
        size,
        wgpu::TextureFormat::Rgba16Float,
    );
    queue.write_texture(
        motion.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: None,
        },
        motion.texture().size(),
    );
    let quality = crate::settings::AmbientOcclusionQuality::Low;
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut single_ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut cameras = crate::view::history::CameraHistory::default();
    let mut single_cameras = crate::view::history::CameraHistory::default();
    let camera = crate::view::history::CameraFrame {
        view: glam::Mat4::IDENTITY,
        projection,
        jitter: [0.; 2],
    };
    let mut sums = vec![0u32; (size[0] * size[1]) as usize];
    let mut changed = vec![false; sums.len()];
    let mut first = Vec::new();
    for frame in 0..16 {
        let mut encoder = device.create_command_encoder(&Default::default());
        single_ao.encode(
            &device,
            &queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            quality,
            1.0,
            frame,
            None,
        );
        let single_history = single_cameras.begin(camera, true, glam::DVec3::ZERO, 0.0, 0);
        single_ao.resolve(
            &device,
            &queue,
            &crate::view::compile::Compiler::new(&device),
            &mut super::pass(&mut encoder, None),
            &depth,
            &normals,
            &motion,
            single_history,
            quality,
            1.0,
        );
        ao.encode(
            &device,
            &queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            quality,
            1.0,
            frame,
            None,
        );
        let history = cameras.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
        ao.resolve(
            &device,
            &queue,
            &crate::view::compile::Compiler::new(&device),
            &mut super::pass(&mut encoder, None),
            &depth,
            &normals,
            &motion,
            history,
            quality,
            1.0,
        );
        queue.submit([encoder.finish()]);
        single_cameras.finish(single_history);
        single_ao.settle(true);
        cameras.finish(history);
        ao.settle(true);
        let given = visibility_steps(&device, &queue, single_ao.output().unwrap());
        if frame == 0 {
            first = given.clone();
        }
        for (pixel, &value) in given.iter().enumerate() {
            sums[pixel] += value;
            changed[pixel] |= value != first[pixel];
        }
    }
    // The fixture must be noisy, or it could not show the defect.
    let noisy = changed.iter().filter(|&&c| c).count();
    assert!(
        noisy * 4 > changed.len(),
        "only {noisy} of {} pixels vary between frames",
        changed.len()
    );
    let seen = visibility_steps(&device, &queue, ao.output().unwrap());
    let set_aside = set_aside(&seen, &sums, 16);
    println!(
        "XeGTAO still noise: {noisy} of {} pixels vary; {set_aside} hold other than their 16 frames' mean",
        seen.len()
    );
    assert!(
        set_aside as f32 <= ACTION_LIMIT_TAIL * seen.len() as f32,
        "{set_aside} of {} pixels lost history to the scene's own noise",
        seen.len()
    );
}

// Measures stationary temporal RMS of XeGTAO at Low quality after history
// settles (64 warmup frames + 32 measured frames), and verifies that raising
// MAX_HISTORY keeps AO-11 departure convergence fast (<= 1 frame for a clear
// step) while reducing stationary temporal variance.
#[test]
fn stationary_ao_has_low_temporal_variance_and_fast_departure() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [129, 113];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = analytic_geometry(&device, &queue, size, projection, true, false, None);
    let motion = crate::view::targets::target(
        &device,
        "still ao variance motion",
        size,
        wgpu::TextureFormat::Rgba16Float,
    );
    queue.write_texture(
        motion.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: None,
        },
        motion.texture().size(),
    );
    let quality = crate::settings::AmbientOcclusionQuality::Low;
    let mut ao =
        super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue).now();
    let mut cameras = crate::view::history::CameraHistory::default();
    let camera = crate::view::history::CameraFrame {
        view: glam::Mat4::IDENTITY,
        projection,
        jitter: [0.; 2],
    };
    const WARMUP: u32 = 64;
    const MEASURED: usize = 32;
    let mut frames: Vec<Vec<f32>> = Vec::with_capacity(MEASURED);
    for frame in 0..(WARMUP + MEASURED as u32) {
        let mut encoder = device.create_command_encoder(&Default::default());
        ao.encode(
            &device,
            &queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            quality,
            1.0,
            frame,
            None,
        );
        let history = cameras.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
        ao.resolve(
            &device,
            &queue,
            &crate::view::compile::Compiler::new(&device),
            &mut super::pass(&mut encoder, None),
            &depth,
            &normals,
            &motion,
            history,
            quality,
            1.0,
        );
        queue.submit([encoder.finish()]);
        cameras.finish(history);
        ao.settle(true);
        if frame >= WARMUP {
            frames.push(visibility_values(&device, &queue, ao.output().unwrap()));
        }
    }
    let pixels = (size[0] * size[1]) as usize;
    let mut var_sum = 0.0f64;
    let mut active = 0usize;
    for p in 0..pixels {
        let mean = frames.iter().map(|f| f64::from(f[p])).sum::<f64>() / MEASURED as f64;
        // Measure pixels in the occluded crease/corner where XeGTAO varies.
        if (0.05..=0.95).contains(&mean) {
            let v = frames
                .iter()
                .map(|f| (f64::from(f[p]) - mean).powi(2))
                .sum::<f64>()
                / MEASURED as f64;
            var_sum += v;
            active += 1;
        }
    }
    let temporal_rms = (var_sum / active.max(1) as f64).sqrt();
    eprintln!(
        "AO stationary temporal RMS ({active} active px, Low): {temporal_rms:.6} ({:.3} / 255)",
        temporal_rms * 255.0
    );
    assert!(active > 1000, "expected active AO pixels, got {active}");
    assert!(
        temporal_rms < 0.0035,
        "AO stationary temporal RMS too high: {temporal_rms:.6}"
    );
    // Also verify fast post-removal departure after a full 40-frame warmup
    // (past MAX_HISTORY = 32): AO-11 must reset immediately when a blocker
    // leaves or arrives.
    let mut receiver = StillReceiver::new([17, 19]).expect("device available");
    let count = receiver.pixels();
    let (open, occluded) = (vec![204u32; count], vec![51u32; count]);
    for _ in 0..40 {
        receiver.frame(&occluded);
    }
    let after_leave = receiver.frame(&open);
    assert!(
        after_leave.iter().all(|&v| v == 204),
        "AO-11 failed to reset immediately after 40-frame history: min={}",
        after_leave.iter().min().unwrap()
    );
}

// Defect (#1027, D-156): comparing the 8-neighbor fast history directly
// against the pixel's own accumulated visibility (without a separate `slow`
// channel) or quantizing the packed statistics (7/7/5 bits) could
// introduce bias or drift across a sloped contact-shadow gradient, causing
// either spurious resets at rest or sluggish departure when an occluder
// lifts.
// Oracle: on a linear visibility plane v(x, y) = 40 + 6x + 2y, the 8-neighbor
// mean equals the center identically and the slope-removed variance is zero.
// After 36 still frames (past MAX_HISTORY = 32), a 1-step perturbation (+1)
// must follow the 32-frame EMA without resetting (staying at the old 8-bit
// value for 21 frames), while a +40/255 step (occluder departing across the
// slope) must reset every interior pixel on frame 1.
#[test]
fn sloped_occlusion_gradient_keeps_history_and_resets_without_slow_channel() {
    let size = [25u32, 25];
    let Some(mut receiver) = StillReceiver::new(size) else {
        return;
    };
    let ramp = |offset: u32| -> Vec<u32> {
        let mut out = Vec::with_capacity((size[0] * size[1]) as usize);
        for y in 0..size[1] {
            for x in 0..size[0] {
                out.push((40 + 6 * x + 2 * y + offset).min(255));
            }
        }
        out
    };
    let base = ramp(0);
    for _ in 0..36 {
        receiver.frame(&base);
    }
    // One-step shift (+1/255) on the sloped gradient: must not falsely trigger
    // anti-lag on any interior pixel, following the 32-frame EMA instead.
    let nudged = ramp(1);
    let after_nudge = receiver.frame(&nudged);
    for y in 2..(size[1] - 2) {
        for x in 2..(size[0] - 2) {
            let idx = (y * size[0] + x) as usize;
            assert_eq!(
                after_nudge[idx], base[idx],
                "sloped pixel ({x},{y}) falsely reset on a 1/255 nudge: got {}, expected {}",
                after_nudge[idx], base[idx]
            );
        }
    }
    // Re-stabilize and apply a genuine +40/255 occluder departure across the
    // slope: every interior pixel must reset immediately on frame 1.
    for _ in 0..36 {
        receiver.frame(&base);
    }
    let lifted = ramp(40);
    let after_lift = receiver.frame(&lifted);
    for y in 2..(size[1] - 2) {
        for x in 2..(size[0] - 2) {
            let idx = (y * size[0] + x) as usize;
            assert_eq!(
                after_lift[idx], lifted[idx],
                "sloped pixel ({x},{y}) failed to reset on +40/255 departure: got {}, expected {}",
                after_lift[idx], lifted[idx]
            );
        }
    }
}

// Verifies that the minimax algebraic horizon integration in `ambient_occlusion.wgsl`
// (`horizon_f(c) = acos(c) - c * sqrt(1 - c^2)`, zero cos/sin/acos calls) matches
// the exact trigonometric XeGTAO formula `0.25 * (cos(n) + 2*h*sin(n) - cos(2*h - n))`
// summed over both horizon sides to within 1e-5 across all valid angles (n, c0, c1).
#[test]
fn algebraic_horizon_integral_matches_trigonometric_formula() {
    fn horizon_f(c: f32) -> f32 {
        let x = c.abs().min(1.0);
        let u = 1.0 - x;
        let poly = ((0.0112143 * x - 0.0518781) * x + 0.3558676) * x + 1.5708018;
        let fx = u * u.sqrt() * poly;
        if c >= 0.0 {
            fx
        } else {
            std::f32::consts::PI - fx
        }
    }
    let mut max_err = 0.0f32;
    let half_pi = std::f32::consts::FRAC_PI_2;
    for ni in -40..=40 {
        let n = (ni as f32 / 40.0) * (half_pi - 1e-4);
        let cos_n = n.cos();
        let sin_n = n.sin();
        // Low clamps: cos(n + pi/2) = -sin(n) for h1, cos(n - pi/2) = +sin(n) for h0.
        assert!(((-sin_n) - (n + half_pi).cos()).abs() < 1e-6);
        assert!((sin_n - (n - half_pi).cos()).abs() < 1e-6);
        for i0 in 0..=40 {
            let c0 = sin_n + (1.0 - sin_n) * (i0 as f32 / 40.0);
            let h0 = -c0.clamp(-1.0, 1.0).acos();
            for i1 in 0..=40 {
                let c1 = (-sin_n) + (1.0 + sin_n) * (i1 as f32 / 40.0);
                let h1 = c1.clamp(-1.0, 1.0).acos();
                let exact = 0.25 * (cos_n + 2.0 * h0 * sin_n - (2.0 * h0 - n).cos())
                    + 0.25 * (cos_n + 2.0 * h1 * sin_n - (2.0 * h1 - n).cos());
                let algebraic = 0.5
                    * (cos_n * (2.0 - c0 * c0 - c1 * c1) + sin_n * (horizon_f(c1) - horizon_f(c0)));
                max_err = max_err.max((exact - algebraic).abs());
            }
        }
    }
    assert!(
        max_err < 1e-5,
        "algebraic horizon integral diverged from exact trig formula: max_err={max_err:.8}"
    );
}

// Verifies checkerboard evaluation + fused `resolve_from_working` temporal
// stability across Medium, High, and Ultra quality tiers: low false anti-lag
// resets (<= ACTION_LIMIT_TAIL), low settled temporal RMS (< 0.0035), and
// identical denoised output between standalone `denoise` and fused
// `resolve_from_working`.
#[test]
fn checkerboard_tiers_keep_history_and_low_temporal_variance() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [129, 113];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();
    let (depth, normals) = analytic_geometry(&device, &queue, size, projection, true, false, None);
    let motion = crate::view::targets::target(
        &device,
        "checkerboard still motion",
        size,
        wgpu::TextureFormat::Rgba16Float,
    );
    queue.write_texture(
        motion.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: None,
        },
        motion.texture().size(),
    );
    let words = |texture: &wgpu::Texture| -> Vec<u32> {
        crate::test_support::read(&device, &queue, texture, 4)
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let camera = crate::view::history::CameraFrame {
        view: glam::Mat4::IDENTITY,
        projection,
        jitter: [0.; 2],
    };
    for quality in [
        crate::settings::AmbientOcclusionQuality::Medium,
        crate::settings::AmbientOcclusionQuality::High,
        crate::settings::AmbientOcclusionQuality::Ultra,
    ] {
        let mut ao =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now();
        let mut cameras = crate::view::history::CameraHistory::default();
        let pixels = (size[0] * size[1]) as usize;
        let mut sums = vec![0u32; pixels];
        const WARMUP: u32 = 64;
        const MEASURED: usize = 32;
        let mut settled_frames: Vec<Vec<f32>> = Vec::with_capacity(MEASURED);
        for frame in 0..(WARMUP + MEASURED as u32) {
            let mut encoder = device.create_command_encoder(&Default::default());
            let denoised = ao
                .encode(
                    &device,
                    &queue,
                    &mut encoder,
                    &depth,
                    &normals,
                    &view,
                    quality,
                    1.0,
                    frame,
                    None,
                )
                .clone();
            let history = cameras.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
            ao.resolve(
                &device,
                &queue,
                &crate::view::compile::Compiler::new(&device),
                &mut super::pass(&mut encoder, None),
                &depth,
                &normals,
                &motion,
                history,
                quality,
                1.0,
            );
            queue.submit([encoder.finish()]);
            cameras.finish(history);
            ao.settle(true);
            if frame == 0 {
                // Frame 0 has reset=1, so fused `resolve_from_working` must match
                // standalone `denoise` across every pixel (including tile borders
                // and odd 129x113 edges), allowing at most 1 LSB at exact 0.5
                // rounding boundaries across distinct shader pipelines.
                let standalone = words(denoised.texture());
                let fused = visibility_steps(&device, &queue, ao.output().unwrap());
                let max_diff = standalone
                    .iter()
                    .zip(&fused)
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                let diffs = standalone
                    .iter()
                    .zip(&fused)
                    .filter(|&(a, b)| a != b)
                    .count();
                assert!(
                    max_diff <= 1 && diffs * 1000 < standalone.len(),
                    "{quality:?} frame 0 fused resolve_from_working diverged from standalone denoise: max_diff={max_diff}, diffs={diffs}/{}",
                    standalone.len()
                );
            }
            if frame < 16 {
                let given = words(denoised.texture());
                for (sum, &value) in sums.iter_mut().zip(&given) {
                    *sum += value;
                }
                if frame == 15 {
                    let seen = visibility_steps(&device, &queue, ao.output().unwrap());
                    let lost = set_aside(&seen, &sums, 16);
                    eprintln!(
                        "AO checkerboard {quality:?}: {lost} of {pixels} pixels set aside (limit {:.1})",
                        ACTION_LIMIT_TAIL * pixels as f32
                    );
                    assert!(
                        lost as f32 <= ACTION_LIMIT_TAIL * pixels as f32,
                        "{quality:?}: {lost} of {pixels} pixels lost history to checkerboard noise"
                    );
                }
            }
            if frame >= WARMUP {
                settled_frames.push(visibility_values(&device, &queue, ao.output().unwrap()));
            }
        }
        let mut var_sum = 0.0f64;
        let mut active = 0usize;
        for p in 0..pixels {
            let mean = settled_frames.iter().map(|f| f64::from(f[p])).sum::<f64>()
                / settled_frames.len() as f64;
            if (0.05..=0.95).contains(&mean) {
                let v = settled_frames
                    .iter()
                    .map(|f| (f64::from(f[p]) - mean).powi(2))
                    .sum::<f64>()
                    / settled_frames.len() as f64;
                var_sum += v;
                active += 1;
            }
        }
        let temporal_rms = (var_sum / active.max(1) as f64).sqrt();
        eprintln!(
            "AO checkerboard {quality:?} settled temporal RMS ({active} active px): {temporal_rms:.6}"
        );
        assert!(active > 1000, "{quality:?}: expected active AO pixels");
        let max_rms = match quality {
            crate::settings::AmbientOcclusionQuality::Medium => 0.0045,
            crate::settings::AmbientOcclusionQuality::High => 0.0030,
            _ => 0.0015,
        };
        assert!(
            temporal_rms < max_rms,
            "{quality:?}: stationary temporal RMS too high: {temporal_rms:.6} (limit {max_rms})"
        );
    }
}

// Verifies that the stationary single-tap fast path (`f == (0, 0)` in
// `temporal.wgsl`) matches subpixel 4-tap bilinear reprojection in the
// limit `jitter_delta -> 0`, and handles odd/non-multiple-of-16 dimensions
// cleanly across tile borders.
#[test]
fn stationary_tap_skip_matches_bilinear_reprojection_across_tile_borders() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [35u32, 29];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let (depth, _) = rasterize(
        &device,
        &queue,
        size,
        &format!(
            "var o:Output; o.normal=vec4(0.); o.depth={:?}; return o;",
            0.1 / 3.0
        ),
    );
    let motion = crate::view::targets::target(
        &device,
        "tap skip motion",
        size,
        wgpu::TextureFormat::Rgba16Float,
    );
    queue.write_texture(
        motion.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: None,
        },
        motion.texture().size(),
    );
    let vis_tex =
        crate::view::targets::target(&device, "tap skip vis", size, wgpu::TextureFormat::R32Uint);
    let frame0: Vec<u32> = (0..(size[0] * size[1]))
        .map(|i| 60 + ((i % size[0]) * 3 + (i / size[0]) * 2) % 140)
        .collect();
    let frame1: Vec<u32> = frame0.iter().map(|&v| (v + 12).min(255)).collect();
    let run_with_jitter = |offset: [f32; 2]| -> Vec<f32> {
        let mut temporal =
            super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
        let mut cameras = crate::view::history::CameraHistory::default();
        for (idx, (data, jitter)) in [(&frame0, [0.0f32; 2]), (&frame1, offset)]
            .into_iter()
            .enumerate()
        {
            queue.write_texture(
                vis_tex.texture().as_image_copy(),
                bytemuck::cast_slice(data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size[0] * 4),
                    rows_per_image: None,
                },
                vis_tex.texture().size(),
            );
            let camera = crate::view::history::CameraFrame {
                view: glam::Mat4::IDENTITY,
                projection,
                jitter,
            };
            let history = cameras.begin(camera, idx == 0, glam::DVec3::ZERO, 0.0, 0);
            let mut encoder = device.create_command_encoder(&Default::default());
            temporal.encode(
                &device,
                &queue,
                &mut encoder,
                &vis_tex,
                &depth,
                &motion,
                history,
                crate::settings::AmbientOcclusionQuality::Medium,
                1.0,
                None,
            );
            queue.submit([encoder.finish()]);
            cameras.finish(history);
            temporal.settle(true);
        }
        visibility_values(&device, &queue, temporal.output().unwrap())
    };
    let fast_path = run_with_jitter([0.0, 0.0]);
    // 1e-6 NDC jitter forces f != 0 (entering the 4-tap gather) while
    // keeping sample weights within 1e-4 of the integer tap. Each direction
    // makes the pixel's own texel another tap of the four, so a gathered tap
    // out of place reads a neighbour's visibility, at least 2/255 away.
    for jitter in [[1e-6, -1e-6], [1e-6, 1e-6], [-1e-6, -1e-6], [-1e-6, 1e-6]] {
        let four_tap = run_with_jitter(jitter);
        let max_diff = fast_path
            .iter()
            .zip(&four_tap)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "stationary single-tap fast path diverged from 4-tap bilinear reprojection at {jitter:?}: max_diff={max_diff:.6}"
        );
    }
    // At 0.95 px beyond both edges only 0.25% of the footprint remains.
    // The corner must restart, but its adjacent edges still have 5% coverage.
    for (x, dx) in [(0, 1.), (size[0] - 1, -1.)] {
        for (y, dy) in [(0, -1.), (size[1] - 1, 1.)] {
            let shifted = run_with_jitter([dx * 1.9 / size[0] as f32, dy * 1.9 / size[1] as f32]);
            let delta = |x: u32, y: u32| {
                let index = (y * size[0] + x) as usize;
                frame1[index] as f32 - shifted[index] * 255.
            };
            assert!(delta(x, y).abs() < 0.5, "clamped history at ({x}, {y})");
            assert!(delta(x, 8) > 4. && delta(8, y) > 4., "lost edge history");
        }
    }
}

// Verifies that the branch-free IEEE-754 exponent `depth_mip(r_px)` matches
// `round(clamp(log2(r_px) - 3.30, 0.0, 4.0))` across the full sample-radius
// domain without calling SFU `log2`.
#[test]
fn depth_mip_exponent_matches_log2_across_radii() {
    fn depth_mip(r_px: f32) -> u32 {
        let scaled = r_px * 0.071793647f32;
        let exp = ((scaled.to_bits() >> 23) & 255) as i32 - 126;
        exp.clamp(0, 4) as u32
    }
    for i in 13..=100_000 {
        let r_px = i as f32 * 0.1;
        let expected_f = (r_px.log2() - 3.30).clamp(0.0, 4.0);
        // Avoid exact 0.5 boundary rounding sensitivity at 2^(k + 3.8).
        if (expected_f - expected_f.round()).abs() > 0.4995 {
            continue;
        }
        let expected = expected_f.round() as u32;
        assert_eq!(
            depth_mip(r_px),
            expected,
            "depth_mip mismatch at r_px={r_px}: expected {expected}"
        );
    }
}

// Verifies that `pack_checker_pair` / `unpack_checker_side` in `working.wgsl`
// losslessly roundtrips every combination of visibility, edges, parity, and
// sky flags for both active and skipped sides of a horizontal pixel pair.
#[test]
fn packed_checker_pair_roundtrips_all_states() {
    const WORKING_EDGES_SHIFT: u32 = 8;
    const WORKING_SKY: u32 = 1 << 16;
    const WORKING_UNSET: u32 = 1 << 17;
    const SKY_VIS: u32 = 170; // working_visibility(1.0)
    let pack_pair = |active: u32, skip: u32, parity: u32| -> u32 {
        let active_sky = (active >> 16) & 1;
        let skip_sky = (skip >> 16) & 1;
        let skip_edges = (skip >> WORKING_EDGES_SHIFT) & 255;
        (active & 0xffff)
            | (skip_edges << 16)
            | (parity << 24)
            | (active_sky << 25)
            | (skip_sky << 26)
    };
    let unpack_side = |pair: u32, side: u32| -> u32 {
        let is_active = side == ((pair >> 24) & 1);
        if is_active {
            let sky = (pair >> 25) & 1;
            (pair & 0xffff) | (sky << 16)
        } else {
            let skip_sky = (pair >> 26) & 1;
            let skip_edges = (pair >> 16) & 255;
            if skip_sky != 0 {
                SKY_VIS | WORKING_SKY
            } else {
                (skip_edges << WORKING_EDGES_SHIFT) | WORKING_UNSET
            }
        }
    };
    for parity in 0..=1u32 {
        for active_sky in [false, true] {
            for skip_sky in [false, true] {
                for vis in [0u32, 1, 85, 170, 255] {
                    for active_edges in [0u32, 0x55, 0xaa, 0xff] {
                        for skip_edges in [0u32, 0x3c, 0xc3, 0xff] {
                            let active_word = if active_sky {
                                SKY_VIS | WORKING_SKY
                            } else {
                                vis | (active_edges << WORKING_EDGES_SHIFT)
                            };
                            let skip_word = if skip_sky {
                                SKY_VIS | WORKING_SKY
                            } else {
                                (skip_edges << WORKING_EDGES_SHIFT) | WORKING_UNSET
                            };
                            let pair = pack_pair(active_word, skip_word, parity);
                            assert_eq!(unpack_side(pair, parity), active_word);
                            assert_eq!(unpack_side(pair, 1 - parity), skip_word);
                        }
                    }
                }
            }
        }
    }
}

// Defects: the bent normal leaves an unoccluded receiver's normal (a slice
// frame, view-to-world transform or sign off), turns toward an occluder
// rather than away, stops short of a contact (the denoiser blends the other
// face's across the edge), or reaches the output as NaN. Oracles, from the
// cosine-weighted mean of the visible directions (Jimenez et al. 2016,
// Algorithm 2): an open plane's whole hemisphere is visible, so its mean is
// its normal; at the fixture's 90-degree wall-floor corner each face's
// visible directions near the contact line are the quarter-space between the
// two faces, so its mean leans to the open quadrant's diagonal (exactly the
// diagonal at contact) and away from the other face. Each holds full-rate
// (Low) and checkerboard (Ultra), with world normals both ways round (the
// rotated camera), through the temporal accumulation. The sky holds the
// stand-in (1, 0, 0, 0).
#[test]
fn bent_normals_lean_to_the_open_directions() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    use crate::settings::AmbientOcclusionQuality as Quality;
    let size = [129u32, 113];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let motion = crate::view::targets::target(
        &device,
        "still scene motion",
        size,
        wgpu::TextureFormat::Rgba16Float,
    );
    queue.write_texture(
        motion.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: None,
        },
        motion.texture().size(),
    );
    let run = |quality,
               rotated: bool,
               depth: &wgpu::TextureView,
               normals: &wgpu::TextureView,
               frames: u32| {
        let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
        let turn = if rotated {
            glam::Mat4::from_diagonal(glam::Vec4::new(-1.0, 1.0, -1.0, 1.0))
        } else {
            glam::Mat4::IDENTITY
        };
        view.view = turn.to_cols_array_2d();
        view.projection = projection.to_cols_array_2d();
        let mut ao =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now();
        let mut cameras = crate::view::history::CameraHistory::default();
        let camera = crate::view::history::CameraFrame {
            view: turn,
            projection,
            jitter: [0.; 2],
        };
        for frame in 0..frames {
            let mut encoder = device.create_command_encoder(&Default::default());
            ao.encode(
                &device,
                &queue,
                &mut encoder,
                depth,
                normals,
                &view,
                quality,
                1.0,
                frame,
                None,
            );
            let history = cameras.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
            ao.resolve(
                &device,
                &queue,
                &crate::view::compile::Compiler::new(&device),
                &mut super::pass(&mut encoder, None),
                depth,
                normals,
                &motion,
                history,
                quality,
                1.0,
            );
            queue.submit([encoder.finish()]);
            cameras.finish(history);
            ao.settle(true);
        }
        let output = ao.output().expect("it resolved a frame");
        visibility_texels(&device, &queue, output.texture())
    };
    let dot = |a: [f32; 4], n: glam::Vec3| glam::Vec3::new(a[1], a[2], a[3]).dot(n);
    for quality in [Quality::Low, Quality::Medium, Quality::High, Quality::Ultra] {
        for rotated in [false, true] {
            // The fixture's world normals: the camera's turn flips x and z.
            let flip = if rotated { -1.0 } else { 1.0 };
            let floor = glam::Vec3::new(0., 0., flip);
            let wall = glam::Vec3::new(-flip, 0., 0.);
            let diagonal = (floor + wall).normalize();
            let (depth, normals) =
                analytic_geometry(&device, &queue, size, projection, false, rotated, None);
            let open = run(quality, rotated, &depth, &normals, 32);
            let least = open
                .iter()
                .map(|&texel| dot(texel, floor))
                .fold(f32::INFINITY, f32::min);
            let error = open.iter().map(|t| 1. - t[0]).sum::<f32>() / open.len() as f32;
            println!(
                "{quality:?} rotated={rotated}: open plane least bent.n {least:.6}, visibility error {error:.4}"
            );
            for (i, texel) in open.iter().enumerate() {
                assert!(
                    texel.iter().all(|c| c.is_finite()),
                    "open texel {i} {texel:?}"
                );
            }
            // The open-plane budget (README.md); Low takes one slice a frame,
            // so only its accumulation averages the slice's direction away.
            // The kept bent normal is octahedral in 8 bits an axis, whose
            // rounding turns a unit vector by under 0.95 degrees anywhere
            // on the sphere, on top of the accumulation's own lean.
            assert!(error <= 0.025, "open plane occluded: {error}");
            let lean = if quality == Quality::Low {
                0.99f32
            } else {
                0.999
            };
            let bound = (lean.acos() + 0.95f32.to_radians()).cos();
            assert!(least > bound, "open plane's bent normal leaves it: {least}");

            let (depth, normals) =
                analytic_geometry(&device, &queue, size, projection, true, rotated, None);
            let corner = run(quality, rotated, &depth, &normals, 32);
            assert!(
                corner.iter().flatten().all(|c| c.is_finite()),
                "NaN at the corner"
            );
            // Each row's floor (x < 0.6 m on the plane) and wall pixels by
            // the fixture's own ray, within 0.25 m of the contact line.
            let (mut floor_least, mut wall_least) = (f32::INFINITY, f32::INFINITY);
            let mut contacts = Vec::new();
            for y in 8..size[1] - 8 {
                let mut last_floor = None;
                let mut first_wall = None;
                for x in 0..size[0] {
                    let ray_x = ((x as f32 + 0.5) / size[0] as f32 * 2. - 1.) / projection.x_axis.x;
                    let texel = corner[(y * size[0] + x) as usize];
                    let on_wall = ray_x > 0. && 0.6 / ray_x < 3.;
                    if on_wall {
                        first_wall.get_or_insert(texel);
                        // The wall point's height above the floor.
                        let above = 3. - 0.6 / ray_x;
                        if above <= 0.25 {
                            wall_least = wall_least.min(dot(texel, diagonal) - wall.dot(diagonal));
                        }
                    } else {
                        last_floor = Some(texel);
                        if 0.6 - 3. * ray_x <= 0.25 {
                            floor_least =
                                floor_least.min(dot(texel, diagonal) - floor.dot(diagonal));
                        }
                    }
                }
                let (floor_contact, wall_contact) = (last_floor.unwrap(), first_wall.unwrap());
                contacts.push([dot(floor_contact, diagonal), dot(wall_contact, diagonal)]);
            }
            let contact_least = contacts
                .iter()
                .flatten()
                .copied()
                .fold(f32::INFINITY, f32::min);
            println!(
                "{quality:?} rotated={rotated}: corner bent.diagonal - n.diagonal floor {floor_least:.4} wall {wall_least:.4}; contact pixels' least bent.diagonal {contact_least:.4} (normal's {:.4})",
                floor.dot(diagonal)
            );
            assert!(floor_least > 0., "a floor bent normal leans to the wall");
            assert!(wall_least > 0., "a wall bent normal leans to the floor");
            assert!(
                contact_least > floor.dot(diagonal) && contact_least > 0.25,
                "a contact pixel's bent normal stops short: {contact_least}"
            );
        }
    }

    // A one-pixel face has an open hemisphere against sky or a distant
    // wall outside the search radius. Its direction must survive a cut.
    for background in ["0.", "0.01"] {
        let fragment = format!(
            "let face=all(vec2u(pixel.xy)==vec2u(65,56));
             let n=select(vec3(1.,0.,0.),vec3(0.,0.,1.),face);
             var o:Output; o.normal=gbuffer_encode_normals(n,n);
             o.depth=select({background},0.1,face); return o;"
        );
        let (depth, normals) = rasterize(&device, &queue, size, &fragment);
        let texels = run(Quality::High, false, &depth, &normals, 1);
        let face = texels[56 * size[0] as usize + 65];
        assert!(
            face[0] >= 240. / 255. && dot(face, glam::Vec3::Z) > 0.99,
            "lone face against depth {background} lost its hemisphere: {face:?}"
        );
    }

    // The sky above a plane's lower half: (1, 0, 0, 0) there, no NaN.
    let fragment = format!(
        "let sky=pixel.y<{half}.; let n=vec3(0.,0.,1.); \
         var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth=select({near}/3.,0.,sky); return o;",
        half = size[1] / 2,
        near = projection.w_axis.z,
    );
    let (depth, normals) = rasterize(&device, &queue, size, &fragment);
    for quality in [Quality::Low, Quality::Ultra] {
        let texels = run(quality, false, &depth, &normals, 4);
        for (i, texel) in texels.iter().enumerate() {
            assert!(texel.iter().all(|c| c.is_finite()), "texel {i} {texel:?}");
            if (i as u32) < size[0] * (size[1] / 2) {
                assert_eq!(*texel, [1., 0., 0., 0.], "{quality:?}: sky texel {i}");
            }
        }
    }
}

// Half-resolution Low AO must isolate depth cliffs, opposing normals at equal
// depth, lone sky-ringed pixels, odd borders, tiny full-rate targets, and
// reset temporal history on Low <-> Medium switches without leaking.
#[test]
fn half_res_low_ao_respects_cliffs_normals_sky_tiny_and_mode_switches() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    use crate::settings::AmbientOcclusionQuality as Quality;
    let compiler = crate::view::compile::Compiler::new(&device);
    let make_motion = |size: [u32; 2]| {
        let motion = crate::view::targets::target(
            &device,
            "half-res AO test motion",
            size,
            wgpu::TextureFormat::Rgba16Float,
        );
        queue.write_texture(
            motion.texture().as_image_copy(),
            bytemuck::cast_slice(&vec![[0u16, 0, 0, 0x3c00]; (size[0] * size[1]) as usize]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 8),
                rows_per_image: None,
            },
            motion.texture().size(),
        );
        motion
    };

    // 1. Depth cliff on odd 129x113: foreground plate at 1 m must receive zero
    // bleed from the dark floor-wall junction >= 1.6 m behind it (beyond the
    // 1.457 m search reach), matching an identical plate with no wall behind it
    // bit-for-bit on every silhouette row.
    {
        let size = [129, 113];
        let plate = 50..65;
        let projection =
            crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
        let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
        view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
        view.projection = projection.to_cols_array_2d();
        let motion = make_motion(size);
        let run_plate = |wall: bool| {
            let (depth, normals) = analytic_geometry(
                &device,
                &queue,
                size,
                projection,
                wall,
                false,
                Some(plate.clone()),
            );
            let mut ao =
                super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                    .now();
            let mut cameras = crate::view::history::CameraHistory::default();
            let camera = crate::view::history::CameraFrame {
                view: glam::Mat4::IDENTITY,
                projection,
                jitter: [0.; 2],
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            ao.encode(
                &device,
                &queue,
                &mut encoder,
                &depth,
                &normals,
                &view,
                Quality::Low,
                1.0,
                0,
                None,
            );
            let history = cameras.begin(camera, true, glam::DVec3::ZERO, 0.0, 0);
            ao.resolve(
                &device,
                &queue,
                &compiler,
                &mut super::pass(&mut encoder, None),
                &depth,
                &normals,
                &motion,
                history,
                Quality::Low,
                1.0,
            );
            queue.submit([encoder.finish()]);
            cameras.finish(history);
            ao.settle(true);
            visibility_steps(&device, &queue, ao.output().unwrap())
        };
        let with_wall = run_plate(true);
        let without_wall = run_plate(false);
        let at = |values: &[u32], x: u32, y: u32| values[(y * size[0] + x) as usize];
        let columns: Vec<u32> = (0..size[0])
            .filter(|&x| {
                let ray_x = ((x as f32 + 0.5) / size[0] as f32 * 2.0 - 1.0) / projection.x_axis.x;
                let behind = if ray_x > 0.0 {
                    (0.6 / ray_x).min(3.0)
                } else {
                    3.0
                };
                behind - 1.0 >= 1.6
            })
            .collect();
        let beside = columns
            .iter()
            .flat_map(|&x| {
                [
                    at(&with_wall, x, plate.start - 2),
                    at(&with_wall, x, plate.end + 1),
                ]
            })
            .min()
            .unwrap();
        assert!(
            beside < 200,
            "junction beside plate not dark at Low: {beside}"
        );
        for y in plate {
            for &x in &columns {
                assert_eq!(
                    at(&with_wall, x, y),
                    at(&without_wall, x, y),
                    "Low half-res plate pixel ({x}, {y}) bled across depth cliff"
                );
            }
        }
    }

    // 2. Synthetic half-res bilateral upsample: equal-depth opposing normals
    // must not bleed visibility or bent normals across the seam, while smooth
    // pixels interpolate known working visibility and unsupported pixels stay open.
    {
        let size = [32, 32];
        let half = [16, 16];
        let projection = crate::perspective(60f32.to_radians(), 1.0, 0.1);
        let fragment = format!(
            "let right=pixel.x>=16.; \
             let n=select(vec3(0.,0.,1.),vec3(0.,0.,-1.),right); \
             var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth={near}/2.; return o;",
            near = projection.w_axis.z,
        );
        let (depth, normals) = rasterize(&device, &queue, size, &fragment);
        let motion = make_motion(size);
        let working = crate::view::targets::target(
            &device,
            "synthetic half working",
            half,
            wgpu::TextureFormat::R32Uint,
        );
        let bent = crate::view::targets::target(
            &device,
            "synthetic half bent",
            half,
            wgpu::TextureFormat::R32Uint,
        );
        // Left half: working visibility 0.3 / 1.5 -> 51, bent (+Z);
        // Right half: working visibility 0.9 / 1.5 -> 153, bent (-Z).
        let pack_snorm = |v: [f32; 3]| -> u32 {
            let b = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
            u32::from_le_bytes([b(v[0]), b(v[1]), b(v[2]), 0])
        };
        let mut work_words = vec![0u32; (half[0] * half[1]) as usize];
        let mut bent_words = vec![0u32; (half[0] * half[1]) as usize];
        for hy in 0..half[1] {
            for hx in 0..half[0] {
                let idx = (hy * half[0] + hx) as usize;
                if hx < 8 {
                    work_words[idx] = 51; // rep offset (0,0), visibility ~0.3
                    bent_words[idx] = pack_snorm([0.0, 0.0, 1.0]);
                } else {
                    work_words[idx] = 153; // rep offset (0,0), visibility ~0.9
                    bent_words[idx] = pack_snorm([0.0, 0.0, -1.0]);
                }
            }
        }
        for (view, data) in [(&working, &work_words), (&bent, &bent_words)] {
            queue.write_texture(
                view.texture().as_image_copy(),
                bytemuck::cast_slice(data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(half[0] * 4),
                    rows_per_image: None,
                },
                view.texture().size(),
            );
        }
        let mut temporal =
            super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
        let cameras = crate::view::history::CameraHistory::default();
        let camera = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection,
            jitter: [0.; 2],
        };
        let history = cameras.begin(camera, true, glam::DVec3::ZERO, 0.0, 0);
        let mut encoder = device.create_command_encoder(&Default::default());
        temporal.encode_from_working(
            &device,
            &queue,
            &compiler,
            &mut super::pass(&mut encoder, None),
            &working,
            &bent,
            &depth,
            &normals,
            &motion,
            history,
            Quality::Low,
            1.0,
        );
        queue.submit([encoder.finish()]);
        let texels = visibility_texels(&device, &queue, temporal.output().unwrap().texture());
        // Seam pixels at x=15 (left, +Z normal) and x=16 (right, -Z normal):
        // zero bleeding across equal-depth opposing normals.
        for y in 4..28 {
            let left = texels[(y * size[0] + 15) as usize];
            let right = texels[(y * size[0] + 16) as usize];
            assert!(
                (left[0] - 0.3).abs() <= 0.01 && left[3] > 0.99,
                "left seam ({y}) bled from opposing normal: {left:?}"
            );
            assert!(
                (right[0] - 0.9).abs() <= 0.01 && right[3] < -0.99,
                "right seam ({y}) bled from opposing normal: {right:?}"
            );
        }
    }

    // 3. Isolated 1-pixel surface in sky on odd 33x29 + Low <-> Medium switch
    // resets history + even 32x32 byte count (18 B/px vs 20 B/px) + tiny 12x7 (24 B/px).
    {
        let size = [33, 29];
        let lone = [8, 14];
        let projection =
            crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
        let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
        view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
        view.projection = projection.to_cols_array_2d();
        let fragment = format!(
            "let x=u32(pixel.x); let y=u32(pixel.y); \
             let surface=(x=={lx}u&&y=={ly}u); \
             let n=vec3(0.,0.,1.); \
             var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth=select(0.,{near},surface); return o;",
            lx = lone[0],
            ly = lone[1],
            near = projection.w_axis.z,
        );
        let (depth, normals) = rasterize(&device, &queue, size, &fragment);
        let motion = make_motion(size);
        let mut ao =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now();
        let mut cameras = crate::view::history::CameraHistory::default();
        let camera = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection,
            jitter: [0.; 2],
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        ao.encode(
            &device,
            &queue,
            &mut encoder,
            &depth,
            &normals,
            &view,
            Quality::Low,
            1.0,
            0,
            None,
        );
        let history = cameras.begin(camera, true, glam::DVec3::ZERO, 0.0, 0);
        ao.resolve(
            &device,
            &queue,
            &compiler,
            &mut super::pass(&mut encoder, None),
            &depth,
            &normals,
            &motion,
            history,
            Quality::Low,
            1.0,
        );
        queue.submit([encoder.finish()]);
        cameras.finish(history);
        ao.settle(true);
        let texels = visibility_texels(&device, &queue, ao.output().unwrap().texture());
        let lone_texel = texels[(lone[1] * size[0] + lone[0]) as usize];
        assert!(
            lone_texel[0] >= 240. / 255.,
            "isolated 1px receiver in sky lost at Low: {lone_texel:?}"
        );
        assert_eq!(texels[0], [1., 0., 0., 0.], "sky pixel must remain open");

        // Even 32x32: Low = 18 B/px, Medium = 20 B/px, Low again = 18 B/px;
        // Tiny 12x7: Low = 24 B/px.
        for (test_size, quality, expected_bpp) in [
            ([32, 32], Quality::Low, 18.0),
            ([32, 32], Quality::Medium, 20.0),
            ([32, 32], Quality::Low, 18.0),
            ([12, 7], Quality::Low, 24.0),
        ] {
            let proj = crate::perspective(
                60f32.to_radians(),
                test_size[0] as f32 / test_size[1] as f32,
                0.1,
            );
            view.projection = proj.to_cols_array_2d();
            let (d, n) = analytic_geometry(&device, &queue, test_size, proj, false, false, None);
            let m = make_motion(test_size);
            let mut enc = device.create_command_encoder(&Default::default());
            ao.encode(
                &device, &queue, &mut enc, &d, &n, &view, quality, 1.0, 0, None,
            );
            let hist = cameras.begin(
                crate::view::history::CameraFrame {
                    view: glam::Mat4::IDENTITY,
                    projection: proj,
                    jitter: [0.; 2],
                },
                false,
                glam::DVec3::ZERO,
                0.0,
                0,
            );
            ao.resolve(
                &device,
                &queue,
                &compiler,
                &mut super::pass(&mut enc, None),
                &d,
                &n,
                &m,
                hist,
                quality,
                1.0,
            );
            queue.submit([enc.finish()]);
            cameras.finish(hist);
            ao.settle(true);
            assert_eq!(
                ao.bytes_per_pixel(),
                Some(expected_bpp),
                "{test_size:?} {quality:?}"
            );
        }
    }
    // 4. Low <-> Medium mode-switch history reset parity + settle(false) commit
    // safety: switched frames must equal a fresh accumulation with identical
    // inputs, and an abandoned switched frame must leave committed history intact.
    {
        let size = [48, 48];
        let proj = crate::perspective(60f32.to_radians(), 1.0, 0.1);
        let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
        view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
        view.projection = proj.to_cols_array_2d();
        let (d, n) = analytic_geometry(&device, &queue, size, proj, true, false, None);
        let m = make_motion(size);
        let cam = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection: proj,
            jitter: [0.; 2],
        };
        let step = |ao: &mut super::AmbientOcclusion,
                    cams: &mut crate::view::history::CameraHistory,
                    quality: Quality,
                    frame: u32,
                    cut: bool,
                    commit: bool| {
            let mut enc = device.create_command_encoder(&Default::default());
            ao.encode(
                &device, &queue, &mut enc, &d, &n, &view, quality, 1.0, frame, None,
            );
            let hist = cams.begin(cam, cut, glam::DVec3::ZERO, 0.0, 0);
            ao.resolve(
                &device,
                &queue,
                &compiler,
                &mut super::pass(&mut enc, None),
                &d,
                &n,
                &m,
                hist,
                quality,
                1.0,
            );
            queue.submit([enc.finish()]);
            if commit {
                cams.finish(hist);
            }
            ao.settle(commit);
            visibility_texels(&device, &queue, ao.output().unwrap().texture())
        };
        let mut ao =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now();
        let mut cams = crate::view::history::CameraHistory::default();
        for f in 0..4u32 {
            step(&mut ao, &mut cams, Quality::Low, f, f == 0, true);
        }
        // Switch Low -> Medium without a camera cut: must reset and match a fresh Medium frame.
        let switched_med = step(&mut ao, &mut cams, Quality::Medium, 4, false, true);
        let mut fresh_med =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(&device), &queue)
                .now();
        let mut fresh_cams = crate::view::history::CameraHistory::default();
        let expected_med = step(
            &mut fresh_med,
            &mut fresh_cams,
            Quality::Medium,
            4,
            true,
            true,
        );
        assert_eq!(
            switched_med, expected_med,
            "Low -> Medium switch did not reset history identically to a fresh accumulation"
        );
        // Abandon a Medium -> Low switch with settle(false), then resume Medium:
        // must match uninterrupted Medium accumulation bit-for-bit.
        let _abandoned = step(&mut ao, &mut cams, Quality::Low, 5, false, false);
        let resumed = step(&mut ao, &mut cams, Quality::Medium, 6, false, true);
        let uninterrupted = step(
            &mut fresh_med,
            &mut fresh_cams,
            Quality::Medium,
            6,
            false,
            true,
        );
        assert_eq!(
            resumed, uninterrupted,
            "abandoned Medium -> Low switch corrupted committed Medium history"
        );
    }

    // 5. Unsupported Low receiver rejects stale 32-frame occluded history & bent
    // normal immediately instead of retaining prior occlusion, and jittered
    // grazing planes stay bilaterally coherent under half-NDC jitter.
    {
        let size = [32, 32];
        let half = [16, 16];
        let proj = crate::perspective(60f32.to_radians(), 1.0, 0.1);
        let fragment_front = format!(
            "let n=vec3(0.,0.,1.); var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth={z}; return o;",
            z = proj.w_axis.z / 3.0,
        );
        let (depth, normals) = rasterize(&device, &queue, size, &fragment_front);
        // Opposing normal on the exact same depth: breaks bilateral support cleanly.
        let fragment_opp = format!(
            "let n=vec3(0.,0.,-1.); var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth={z}; return o;",
            z = proj.w_axis.z / 3.0,
        );
        let (_, opp_normals) = rasterize(&device, &queue, size, &fragment_opp);
        let motion = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let valid_motion =
            vec![[0u16, 0, 0, crate::test_support::to_half(1.0)]; (size[0] * size[1]) as usize];
        queue.write_texture(
            motion.texture().as_image_copy(),
            bytemuck::cast_slice(&valid_motion),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 8),
                rows_per_image: Some(size[1]),
            },
            motion.texture().size(),
        );
        let mut temporal =
            super::temporal::Temporal::new(&crate::view::compile::Creator::now(&device)).now();
        let mut cameras = crate::view::history::CameraHistory::default();
        let cam = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection: proj,
            jitter: [0.; 2],
        };
        let pack_bent_cpu = |v: glam::Vec3| -> u32 {
            let b = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
            u32::from_le_bytes([b(v.x), b(v.y), b(v.z), 0])
        };
        let pack_word = |vis: f32, off: u32| -> u32 {
            ((vis / 1.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u32 | ((off & 3) << 8)
        };
        let make_half = |words: &[u32], bents: &[u32]| {
            let mk = |data: &[u32]| {
                let t = device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: half[0],
                        height: half[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Uint,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                queue.write_texture(
                    t.as_image_copy(),
                    bytemuck::cast_slice(data),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(half[0] * 4),
                        rows_per_image: Some(half[1]),
                    },
                    t.size(),
                );
                t.create_view(&Default::default())
            };
            (mk(words), mk(bents))
        };
        let n_bent = pack_bent_cpu(glam::Vec3::Z);
        let (occ_w, occ_b) = make_half(
            &vec![pack_word(0.3, 0); (half[0] * half[1]) as usize],
            &vec![n_bent; (half[0] * half[1]) as usize],
        );
        // Accumulate 2 frames (strictly below ANTILAG_MIN_FRAMES = 3 so ordinary
        // anti-lag is inactive) of occluded visibility (0.3) and +Z bent normal.
        for frame in 0..2u32 {
            let hist = cameras.begin(cam, frame == 0, glam::DVec3::ZERO, 0.0, 0);
            let mut enc = device.create_command_encoder(&Default::default());
            temporal.encode_from_working(
                &device,
                &queue,
                &compiler,
                &mut super::pass(&mut enc, None),
                &occ_w,
                &occ_b,
                &depth,
                &normals,
                &motion,
                hist,
                Quality::Low,
                1.0,
            );
            queue.submit([enc.finish()]);
            cameras.finish(hist);
            temporal.settle(true);
        }
        // On frame 2 (count = 2 < ANTILAG_MIN_FRAMES), mark every half-res tap
        // sky (no bilateral support for any surface pixel) while keeping
        // stationary depth & valid motion: explicit `supported == false`
        // rejection must reset immediately to open visibility (1.0) and zero bent.
        let (sky_w, sky_b) = make_half(
            &vec![(1u32 << 16) | 170u32; (half[0] * half[1]) as usize],
            &vec![0u32; (half[0] * half[1]) as usize],
        );
        let hist = cameras.begin(cam, false, glam::DVec3::ZERO, 0.0, 0);
        let mut enc = device.create_command_encoder(&Default::default());
        temporal.encode_from_working(
            &device,
            &queue,
            &compiler,
            &mut super::pass(&mut enc, None),
            &sky_w,
            &sky_b,
            &depth,
            &opp_normals,
            &motion,
            hist,
            Quality::Low,
            1.0,
        );
        queue.submit([enc.finish()]);
        cameras.finish(hist);
        temporal.settle(true);
        let texels = visibility_texels(&device, &queue, temporal.output().unwrap().texture());
        let center = texels[(16 * size[0] + 16) as usize];
        assert!(
            (center[0] - 1.0).abs() <= 1e-3
                && center[1].abs() <= 1e-3
                && center[2].abs() <= 1e-3
                && center[3].abs() <= 1e-3,
            "unsupported Low receiver retained stale occluded history or bent normal: {center:?}"
        );

        // 6. Jittered steep grazing plane (78° tilt under full-NDC TAA jitter)
        // with distinguishable neighboring half-res values (0.25 vs 0.85) read
        // at a non-representative pixel (17, 17): exact half-NDC jitter matches
        // `ray_reconstruction` so bilateral plane distances stay zero.
        let tilt = 78f32.to_radians();
        let gn = glam::Vec3::new(tilt.sin(), 0.0, tilt.cos()).normalize();
        let jx_ndc = 0.75 / 16.0;
        // Plane with RH normal `(nx, 0, nz)` (positive-depth normal `(nx, 0, -nz)`)
        // passing through `(0, 0, -3)` satisfies `nx * rx * z - nz * z = -3 * nz`.
        let frag_grazing = format!(
            "let uv = (pixel.xy) / vec2(32.0, 32.0); \
             let ndc_x = uv.x * 2.0 - 1.0 - {jx}; \
             let rx = ndc_x / {px}; \
             let z = 3.0 * {nz} / ({nz} - {nx} * rx); \
             let n = vec3({nx}, 0.0, {nz}); \
             var o:Output; o.normal=gbuffer_encode_normals(n,n); o.depth={near}/z; return o;",
            jx = jx_ndc,
            px = proj.x_axis.x,
            nx = gn.x,
            nz = gn.z,
            near = proj.w_axis.z,
        );
        let (g_depth, g_norm) = rasterize(&device, &queue, size, &frag_grazing);
        let g_cam = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection: proj,
            jitter: [jx_ndc, 0.0],
        };
        let mut g_words = vec![0u32; (half[0] * half[1]) as usize];
        for hy in 0..half[1] {
            for hx in 0..half[0] {
                // Distinct left/right visibility around x=17 (between hx=8 and hx=9),
                // with rep offset (0, 0) so (17, 17) is a non-representative receiver.
                let v = if hx <= 8 { 0.25 } else { 0.85 };
                g_words[(hy * half[0] + hx) as usize] = pack_word(v, 0);
            }
        }
        let (g_w, g_b) = make_half(
            &g_words,
            &vec![pack_bent_cpu(gn); (half[0] * half[1]) as usize],
        );
        let hist = cameras.begin(g_cam, true, glam::DVec3::ZERO, 0.0, 0);
        let mut enc = device.create_command_encoder(&Default::default());
        temporal.encode_from_working(
            &device,
            &queue,
            &compiler,
            &mut super::pass(&mut enc, None),
            &g_w,
            &g_b,
            &g_depth,
            &g_norm,
            &motion,
            hist,
            Quality::Low,
            1.0,
        );
        queue.submit([enc.finish()]);
        cameras.finish(hist);
        temporal.settle(true);
        let g_texels = visibility_texels(&device, &queue, temporal.output().unwrap().texture());
        let g_non_rep = g_texels[(17 * size[0] + 17) as usize];
        // At (17, 17), f.x = 0.25 between 3x3-filtered hx=8 (~0.417) and hx=9
        // (~0.683), so exact plane-distance reconstruction yields ~0.483.
        assert!(
            (g_non_rep[0] - 0.4833).abs() <= 0.015,
            "jittered grazing plane non-representative pixel (17,17) corrupted under TAA jitter: {g_non_rep:?}"
        );

        // 7. Linear visibility gradient across alternating irregular representative
        // x-offsets (0, 3, 1, 2): both the affine-invariant contrast and the
        // receiver-centered 3x3 stencil give zero spurious variance, so even a
        // modest +0.08 departure at fractional offset f.x = 0.25 (x = 17) rejects
        // promptly within 3 frames.
        let grad_words = |offset_bias: f32| -> Vec<u32> {
            let mut out = Vec::with_capacity((half[0] * half[1]) as usize);
            for hy in 0..half[1] {
                for hx in 0..half[0] {
                    let off = (hx + hy) & 1;
                    let rep_x = (hx * 2 + off) as f32;
                    let vis = (0.2 + 0.015 * rep_x + offset_bias).clamp(0.05, 0.95);
                    out.push(pack_word(vis, off));
                }
            }
            out
        };
        let (grad_w, grad_b) = make_half(
            &grad_words(0.0),
            &vec![n_bent; (half[0] * half[1]) as usize],
        );
        for frame in 0..16u32 {
            let hist = cameras.begin(cam, frame == 0, glam::DVec3::ZERO, 0.0, 0);
            let mut enc = device.create_command_encoder(&Default::default());
            temporal.encode_from_working(
                &device,
                &queue,
                &compiler,
                &mut super::pass(&mut enc, None),
                &grad_w,
                &grad_b,
                &depth,
                &normals,
                &motion,
                hist,
                Quality::Low,
                1.0,
            );
            queue.submit([enc.finish()]);
            cameras.finish(hist);
            temporal.settle(true);
        }
        let before_jump = visibility_texels(&device, &queue, temporal.output().unwrap().texture());
        let base_at_17 = before_jump[(16 * size[0] + 17) as usize][0];
        // Modest +0.08 visibility jump on the steep linear ramp at x=17 (f.x=0.25):
        // without receiver-centered statistics, slope variance would mask this.
        let (jump_w, jump_b) = make_half(
            &grad_words(0.08),
            &vec![n_bent; (half[0] * half[1]) as usize],
        );
        for _ in 0..3u32 {
            let hist = cameras.begin(cam, false, glam::DVec3::ZERO, 0.0, 0);
            let mut enc = device.create_command_encoder(&Default::default());
            temporal.encode_from_working(
                &device,
                &queue,
                &compiler,
                &mut super::pass(&mut enc, None),
                &jump_w,
                &jump_b,
                &depth,
                &normals,
                &motion,
                hist,
                Quality::Low,
                1.0,
            );
            queue.submit([enc.finish()]);
            cameras.finish(hist);
            temporal.settle(true);
        }
        let after_jump = visibility_texels(&device, &queue, temporal.output().unwrap().texture());
        let expected_after = base_at_17 + 0.08;
        let measured_after = after_jump[(16 * size[0] + 17) as usize][0];
        assert!(
            (measured_after - expected_after).abs() <= 0.025,
            "linear gradient at fractional offset delayed Low anti-lag rejection: got {measured_after}, expected ~{expected_after}"
        );
    }
}

#[test]
fn shader_f16_matches_fp32_fallback() {
    let Some((f16_device, f16_queue)) = crate::test_support::device() else {
        return;
    };
    if !f16_device.features().contains(wgpu::Features::SHADER_F16) {
        return;
    }
    let Some((f32_device, f32_queue)) =
        crate::test_support::device_without(wgpu::Features::SHADER_F16)
    else {
        return;
    };
    assert!(
        !f32_device.features().contains(wgpu::Features::SHADER_F16),
        "fallback device must not enable SHADER_F16"
    );
    let size = [96, 80];
    let projection = crate::perspective(60f32.to_radians(), size[0] as f32 / size[1] as f32, 0.1);
    let mut view: crate::shading::uniforms::ViewUniform = bytemuck::Zeroable::zeroed();
    view.view = glam::Mat4::IDENTITY.to_cols_array_2d();
    view.projection = projection.to_cols_array_2d();

    let run = |device: &wgpu::Device,
               queue: &wgpu::Queue,
               quality: crate::settings::AmbientOcclusionQuality| {
        let mut ao =
            super::AmbientOcclusion::new(&crate::view::compile::Creator::now(device), queue).now();
        let compiler = crate::view::compile::Compiler::new(device);
        let (depth, normals) =
            analytic_geometry(device, queue, size, projection, true, false, None);
        let motion = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut cameras = crate::view::history::CameraHistory::default();
        let camera = crate::view::history::CameraFrame {
            view: glam::Mat4::IDENTITY,
            projection,
            jitter: [0.; 2],
        };
        for frame in 0..4u32 {
            let mut encoder = device.create_command_encoder(&Default::default());
            ao.encode(
                device,
                queue,
                &mut encoder,
                &depth,
                &normals,
                &view,
                quality,
                1.0,
                frame,
                None,
            );
            let history = cameras.begin(camera, frame == 0, glam::DVec3::ZERO, 0.0, 0);
            ao.resolve(
                device,
                queue,
                &compiler,
                &mut super::pass(&mut encoder, None),
                &depth,
                &normals,
                &motion,
                history,
                quality,
                1.0,
            );
            queue.submit([encoder.finish()]);
            cameras.finish(history);
            ao.settle(true);
        }
        visibility_texels(device, queue, ao.output().unwrap().texture())
    };

    for quality in [
        crate::settings::AmbientOcclusionQuality::Low,
        crate::settings::AmbientOcclusionQuality::Medium,
    ] {
        let a = run(&f16_device, &f16_queue, quality);
        let b = run(&f32_device, &f32_queue, quality);
        let mut max_vis_diff = 0.0f32;
        let mut sum_vis_diff = 0.0f64;
        let mut max_bent_diff = 0.0f32;
        for (pa, pb) in a.iter().zip(&b) {
            let dv = (pa[0] - pb[0]).abs();
            max_vis_diff = max_vis_diff.max(dv);
            sum_vis_diff += f64::from(dv);
            for c in 1..4 {
                max_bent_diff = max_bent_diff.max((pa[c] - pb[c]).abs());
            }
        }
        let mean_vis_diff = sum_vis_diff / a.len() as f64;
        assert!(
            max_vis_diff <= 2.0 / 255.0 && mean_vis_diff <= 1e-3,
            "{quality:?} f16 vs f32 visibility drift: max={max_vis_diff} mean={mean_vis_diff}"
        );
        assert!(
            max_bent_diff <= 0.02,
            "{quality:?} f16 vs f32 bent-normal drift: {max_bent_diff}"
        );
    }
}
