//! Exercises the production trace, RGBA16F storage, roughness mip filter and
//! both resolve pipelines. GPU readback is linear f32, so Inf cannot be hidden
//! by presentation or a normalized output format.
use super::*;
use glam::camera;
use wgpu::util::DeviceExt;
const FULL: [u32; 2] = [128, 128];

/// The radiance the rays reflect: the case's own everywhere, in rows two
/// texels high that alternate with white, or with a texel of binary16's
/// largest value every 16 rows of the target's first column, where the rays
/// land.
#[derive(Clone, Copy, PartialEq)]
enum Pattern {
    Uniform,
    Striped,
    Fireflies,
}
/// Rec. 709 luminance.
fn luminance(c: &[f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

pub(super) fn texture(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    levels: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
pub(super) fn upload(queue: &wgpu::Queue, texture: &wgpu::Texture, data: &[u8], stride: u32) {
    queue.write_texture(
        texture.as_image_copy(),
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * stride),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}
pub(super) fn dispatch(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    entries: &[(u32, wgpu::BindingResource<'_>)],
    size: [u32; 2],
) {
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries
            .iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: resource.clone(),
            })
            .collect::<Vec<_>>(),
    });
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
}
pub(super) use crate::test_support::read_view as read;

#[test]
fn finite_hdr_survives_trace_filter_storage_and_both_resolves() {
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    eprintln!("GPU: {:?}", adapter.get_info());
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let pipeline = Velvet::new(&crate::view::compile::Creator::now(&device)).now();
    let projection = Mat4::from_scale(glam::Vec3::new(1., -1., 1.))
        * camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 10., 0.1);
    queue.write_buffer(
        &pipeline.scene_data,
        0,
        bytemuck::bytes_of(&SceneData {
            projection: projection.to_cols_array_2d(),
            inv_projection: projection.inverse().to_cols_array_2d(),
            reprojection: Mat4::IDENTITY.to_cols_array_2d(),
            eye_offset: [0.; 4],
        }),
    );
    let mut results = Vec::new();
    let mut filter_results = Vec::new();
    let mut firefly_results = Vec::new();
    for half in [false, true] {
        let view = wgpu::BindingResource::TextureView;
        let size = FULL.map(|v| if half { v / 2 } else { v });
        let levels = size[0].ilog2() + 1;
        let full_normal = texture(&device, FULL, wgpu::TextureFormat::Rgba16Float, 1);
        let depth = texture(&device, size, wgpu::TextureFormat::R32Float, levels);
        let depth_views = targets::mip_views(&depth, levels);
        let depth_view = depth.create_view(&Default::default());
        let normal = texture(&device, size, wgpu::TextureFormat::Rgba16Float, 1);
        let normal_view = normal.create_view(&Default::default());
        let radiance = texture(&device, FULL, wgpu::TextureFormat::Rgba16Float, 1);
        let source = radiance.create_view(&Default::default());
        let ssr = texture(&device, size, wgpu::TextureFormat::Rgba16Float, levels);
        let ssr_views = targets::mip_views(&ssr, levels);
        let ssr_view = ssr.create_view(&Default::default());
        let mip = texture(&device, size, wgpu::TextureFormat::R32Float, 1)
            .create_view(&Default::default());
        let reprojection = texture(&device, size, wgpu::TextureFormat::R32Float, 1)
            .create_view(&Default::default());
        let output = texture(&device, FULL, wgpu::TextureFormat::Rgba16Float, 1)
            .create_view(&Default::default());
        let selected = texture(&device, size, wgpu::TextureFormat::R32Float, 1)
            .create_view(&Default::default());
        let receiver_depth = if half { &selected } else { &depth_views[0] };
        let full_normal_view = full_normal.create_view(&Default::default());
        // The downsample carries motion the trace does not read.
        let full_motion = texture(&device, FULL, wgpu::TextureFormat::Rgba16Float, 1)
            .create_view(&Default::default());
        let motion = texture(&device, size, wgpu::TextureFormat::Rgba16Float, 1)
            .create_view(&Default::default());
        // A tilted receiver reflects a nearer opaque target. The same geometry
        // is supplied at full size and downsampled by the actual half pass.
        let make_depth = |size: [u32; 2]| -> Vec<f32> {
            (0..size[1])
                .flat_map(|_| {
                    (0..size[0]).map(|x| {
                        projection
                            .project_point3(glam::Vec3::new(
                                0.,
                                0.,
                                if x < size[0] / 2 { -5. } else { -4. },
                            ))
                            .z
                    })
                })
                .collect()
        };
        let full_depth_view =
            crate::test_support::depth_texture(&device, &queue, FULL, &make_depth(FULL));
        upload(&queue, &depth, bytemuck::cast_slice(&make_depth(size)), 4);
        queue.write_buffer(
            &pipeline.trace_params,
            0,
            bytemuck::bytes_of(&TraceParams {
                screen_size: size.map(|v| v as i32),
                mipmaps: levels as i32,
                num_steps: 128,
                distance_fade: 0.,
                curve_fade_in: 0.,
                depth_tolerance: 0.5,
                orthogonal: 1,
            }),
        );
        // IEEE binary16 encodings of authored linear HDR radiance.
        for (brightness, bits, roughness, pattern) in [
            ([1f32; 3], [0x3c00u16; 3], 0., Pattern::Uniform),
            ([4.; 3], [0x4400; 3], 0., Pattern::Uniform),
            ([32.; 3], [0x5000; 3], 0., Pattern::Uniform),
            ([4096.; 3], [0x6c00; 3], 0., Pattern::Uniform),
            ([65504.; 3], [0x7bff; 3], 0., Pattern::Uniform),
            ([1.; 3], [0x3c00; 3], 0.375, Pattern::Uniform),
            ([4.; 3], [0x4400; 3], 0.375, Pattern::Uniform),
            ([32.; 3], [0x5000; 3], 0.375, Pattern::Uniform),
            ([4096.; 3], [0x6c00; 3], 0.375, Pattern::Uniform),
            ([65504.; 3], [0x7bff; 3], 0.375, Pattern::Uniform),
            (
                [65504., 4096., 32.],
                [0x7bff, 0x6c00, 0x5000],
                0.,
                Pattern::Uniform,
            ),
            (
                [65504., 4096., 32.],
                [0x7bff, 0x6c00, 0x5000],
                0.375,
                Pattern::Uniform,
            ),
            ([4.; 3], [0x4400; 3], 0.375, Pattern::Striped),
            // +infinity: radiance above binary16's range (#464).
            ([f32::INFINITY; 3], [0x7c00; 3], 0., Pattern::Uniform),
            ([f32::INFINITY; 3], [0x7c00; 3], 0.375, Pattern::Uniform),
            // White with a texel at binary16's largest value every 16 rows
            // where the rays land: hits of it beside hits of white, and both
            // beside the misses past the reflection's edges.
            ([1.; 3], [0x3c00; 3], 0.375, Pattern::Fireflies),
        ] {
            let make_normals = |size: [u32; 2]| -> Vec<[u16; 4]> {
                (0..size[1])
                    .flat_map(|_| {
                        (0..size[0]).map(|x| {
                            if x < size[0] / 2 {
                                [
                                    0x3a00,
                                    0x3800,
                                    0x3c00,
                                    crate::test_support::to_half(roughness),
                                ]
                            } else {
                                [0x3800, 0x3800, 0, 0]
                            }
                        })
                    })
                    .collect()
            };
            upload(
                &queue,
                &full_normal,
                bytemuck::cast_slice(&make_normals(FULL)),
                8,
            );
            upload(
                &queue,
                &normal,
                bytemuck::cast_slice(&make_normals(size)),
                8,
            );
            let colors: Vec<[u16; 4]> = (0..FULL[1])
                .flat_map(|y| {
                    (0..FULL[0]).map(move |x| {
                        let rgb = match pattern {
                            Pattern::Striped if (y / 2) % 2 == 0 => [0x3c00; 3],
                            Pattern::Fireflies if x == FULL[0] / 2 && y % 16 == 8 => [0x7bff; 3],
                            _ => bits,
                        };
                        [rgb[0], rgb[1], rgb[2], 0x3c00]
                    })
                })
                .collect();
            upload(&queue, &radiance, bytemuck::cast_slice(&colors), 8);
            let mut encoder = device.create_command_encoder(&Default::default());
            if half {
                dispatch(
                    &device,
                    &mut encoder,
                    &pipeline.downsample,
                    &[
                        (0, view(&full_depth_view)),
                        (1, view(&full_normal_view)),
                        (2, view(&depth_views[0])),
                        (3, view(&normal_view)),
                        (4, view(&full_motion)),
                        (5, view(&motion)),
                        (6, view(receiver_depth)),
                    ],
                    size,
                );
            }
            for m in 1..levels {
                dispatch(
                    &device,
                    &mut encoder,
                    &pipeline.hiz,
                    &[
                        (0, view(&depth_views[m as usize - 1])),
                        (1, view(&depth_views[m as usize])),
                    ],
                    size.map(|v| (v >> m).max(1)),
                );
            }
            dispatch(
                &device,
                &mut encoder,
                &pipeline.trace,
                &[
                    (0, view(&source)),
                    (1, view(&depth_view)),
                    (2, view(&normal_view)),
                    (3, view(&ssr_views[0])),
                    (4, view(&mip)),
                    (5, pipeline.scene_data.as_entire_binding()),
                    (6, pipeline.trace_params.as_entire_binding()),
                    (7, wgpu::BindingResource::Sampler(&pipeline.linear)),
                    (8, view(&reprojection)),
                    (9, view(receiver_depth)),
                ],
                size,
            );
            for m in 1..levels {
                let filtered_size = size.map(|v| (v >> m).max(1));
                let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::bytes_of(&FilterParams {
                        screen_size: filtered_size.map(|v| v as i32),
                        mip_level: m,
                        pad: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                dispatch(
                    &device,
                    &mut encoder,
                    &pipeline.filter,
                    &[
                        (0, view(&ssr_views[m as usize - 1])),
                        (1, view(&ssr_views[m as usize])),
                        (2, parameters.as_entire_binding()),
                        (3, wgpu::BindingResource::Sampler(&pipeline.linear)),
                    ],
                    filtered_size,
                );
            }
            let mut entries = vec![
                (4, view(&ssr_view)),
                (5, view(&mip)),
                (6, view(&output)),
                (7, wgpu::BindingResource::Sampler(&pipeline.linear)),
            ];
            if half {
                entries.extend([
                    (0, view(&full_depth_view)),
                    (1, view(&full_normal_view)),
                    (2, view(receiver_depth)),
                    (3, view(&normal_view)),
                ]);
            }
            dispatch(
                &device,
                &mut encoder,
                if half {
                    &pipeline.resolve_half
                } else {
                    &pipeline.resolve_full
                },
                &entries,
                FULL,
            );
            queue.submit([encoder.finish()]);
            let resolved = read(&device, &queue, &output, FULL);
            let traced = read(&device, &queue, &ssr_views[0], size);
            let filtered = read(&device, &queue, &ssr_views[1], size.map(|v| v / 2));
            let center = (FULL[1] / 2 * FULL[0] + FULL[0] / 4) as usize;
            let nonfinite = resolved
                .iter()
                .chain(&traced)
                .chain(&filtered)
                .flatten()
                .filter(|v| !v.is_finite())
                .count();
            let hit_count = resolved.iter().filter(|c| c[3] > 0.1).count();
            // The trace reads radiance above binary16's range as its largest
            // value.
            let source = brightness.map(|v| v.min(65504.));
            let energy_error = resolved
                .iter()
                .filter(|c| c[3] > 0.1)
                .flat_map(|c| {
                    (0..3).map(move |channel| {
                        (c[channel] - source[channel] * c[3]).abs() / source[channel]
                    })
                })
                .fold(0f32, f32::max);
            let mut radiance: Vec<f32> = resolved
                .iter()
                .filter(|c| c[3] > 0.1)
                .map(|c| luminance(c) / c[3])
                .collect();
            radiance.sort_by(f32::total_cmp);
            let hit_luminance = radiance.iter().sum::<f32>() / hit_count.max(1) as f32;
            let most_confidence = resolved.iter().map(|c| c[3]).fold(0f32, f32::max);
            eprintln!(
                "half={half} HDR={brightness:?} roughness={roughness} striped={}: resolved={:?} trace={:?} nonfinite={nonfinite} hits={hit_count} energy_error={energy_error} luminance={hit_luminance} radiance={:?}..{:?} confidence<={most_confidence}",
                pattern == Pattern::Striped,
                resolved[center],
                traced[(size[1] / 2 * size[0] + size[0] / 4) as usize],
                radiance.first(),
                radiance.last()
            );
            assert!(
                most_confidence <= 1.,
                "half={half} HDR={brightness:?} roughness={roughness}: confidence {most_confidence} above 1"
            );
            if pattern == Pattern::Fireflies {
                assert_eq!(nonfinite, 0, "half={half}: fireflies must resolve finite");
                firefly_results.push((half, radiance));
            } else if pattern == Pattern::Striped {
                let column = |pixels: &[[f32; 4]], size: [u32; 2]| -> Vec<f32> {
                    (size[1] / 4..size[1] * 3 / 4)
                        .map(|y| {
                            let c = pixels[(y * size[0] + size[0] / 4) as usize];
                            c[0] / c[3]
                        })
                        .collect()
                };
                filter_results.push((
                    half,
                    column(&traced, size),
                    column(&filtered, size.map(|v| v / 2)),
                ));
            } else {
                results.push((
                    half,
                    brightness,
                    roughness,
                    nonfinite,
                    hit_count,
                    energy_error,
                    hit_luminance,
                ));
            }
        }
    }
    // The filter and the resolve average hits with the misses beside them,
    // and the confidence is averaged by the weights the radiance is (D-120):
    // what resolves is the source's radiance times the confidence, the
    // reflection of a uniform source at any confidence, which with a
    // fallback of that radiance composes to it. Each value stored on the
    // way, the encoded radiance and confidence at the mip levels the
    // resolve reads, is within one binary16 step of its own size (2^-10),
    // and the filter's levels and the resolve's taps keep the ratio of the
    // two, so 2% is ten such steps on each. Godot's linear confidence left
    // a reflection of radiance L beside as many misses 2 / (2 + L) of it.
    let ordinary = |brightness: [f32; 3]| brightness.iter().all(|&v| v <= 32.);
    for &(half, brightness, roughness, nonfinite, hits, error, luminance) in &results {
        assert_eq!(
            nonfinite, 0,
            "half={half} HDR={brightness:?} roughness={roughness}: HDR must resolve finite"
        );
        assert!(hits > 0, "fixture must exercise real hits");
        assert!(
            error <= 0.02,
            "half={half} HDR={brightness:?} roughness={roughness}: resolved radiance is {error} of the source's away from the source's times the confidence"
        );
        // A mirror hit's tone map and inverse round-trip within one binary16
        // step (2^-11 below 1.0) of the stored value t = L / (1 + L), which
        // the inverse scales by (1 + L)^2.
        if roughness == 0. && ordinary(brightness) {
            let bound = (1. + brightness[0]).powi(2) / brightness[0] / 2048.;
            assert!(
                error <= bound,
                "half={half} HDR={brightness:?} roughness={roughness}: HDR energy error {error} above {bound}"
            );
        }
        // A brighter source never reflects darker than an ordinary one.
        if !ordinary(brightness) {
            let reference = results
                .iter()
                .find(|r| r.0 == half && r.1 == [32.; 3] && r.2 == roughness)
                .unwrap()
                .6;
            assert!(
                luminance >= reference,
                "half={half} HDR={brightness:?} roughness={roughness}: luminance {luminance} below the 32 source's {reference}"
            );
        }
    }
    // What resolves beside a firefly, or beside a miss, is a weighted mean
    // of the hits in reach: no darker than white, the darkest of them, and
    // no brighter than the firefly. The weights are Godot's, which hold a
    // firefly to a share of the mean 32753 times smaller than a white
    // texel's ((1 + 65504) / (1 + 1)), so most of the reflection stays near
    // white, where a plain mean over the 16 rows between fireflies would be
    // thousands of times white.
    for (half, radiance) in firefly_results {
        let (least, most) = (radiance[0], radiance[radiance.len() - 1]);
        let median = radiance[radiance.len() / 2];
        eprintln!(
            "half={half} fireflies: radiance {least}..{most}, median {median}, {} hits",
            radiance.len()
        );
        assert!(
            least >= 0.98 && most <= 65504. * 1.02,
            "half={half}: resolved radiance {least}..{most} leaves the hits' own 1..65504"
        );
        assert!(
            median <= 2.,
            "half={half}: the fireflies spread to a median radiance of {median}"
        );
    }
    for (half, raw, filtered) in filter_results {
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let spread = |v: &[f32]| {
            v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                - v.iter().copied().fold(f32::INFINITY, f32::min)
        };
        eprintln!(
            "half={half} stripe raw mean={} spread={}, filtered mean={} spread={}",
            mean(&raw),
            spread(&raw),
            mean(&filtered),
            spread(&filtered)
        );
        // Both mips hold tone-mapped radiance; the ratio needs raw contrast.
        assert!(
            spread(&filtered) < spread(&raw) * 0.5,
            "roughness filtering must reduce high-frequency contrast"
        );
    }
}

// At a material boundary an untraced block supplies no evidence, whereas a
// traced miss must still lower confidence. A rough foreground pixel beside a
// glossy strip also has to remain a blocker in the depth hierarchy.
#[test]
fn half_resolution_retains_a_glossy_strip_beside_a_rough_occluder() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let velvet = Velvet::new(&crate::view::compile::Creator::now(&device)).now();
    let full = [8, 2];
    let half = [4, 1];
    let target = targets::Targets::new(&device, full, true);
    let depth = crate::test_support::depth_texture(
        &device,
        &queue,
        full,
        &[0.25, 0.25, 0.25, 0.5, 0.25, 0.25, 0.25, 0.25].repeat(2),
    );
    let rgba = |size, data: &[[f32; 4]]| {
        let tex = texture(&device, size, wgpu::TextureFormat::Rgba16Float, 1);
        let bits: Vec<_> = data
            .iter()
            .copied()
            .map(|c| c.map(crate::test_support::to_half))
            .collect();
        upload(&queue, &tex, bytemuck::cast_slice(&bits), 8);
        tex.create_view(&Default::default())
    };
    // The strip (column 2) and its left neighbour straddle the cutoff.
    // The last four columns are one smooth mirror.
    let normals = rgba(
        full,
        &[0.41, 0.41, 0.39, 0.41, 0.05, 0.05, 0.05, 0.05]
            .map(|r| [0.5, 0.5, 1., r])
            .repeat(2),
    );
    let motion = rgba(full, &[[0.; 4]; 16]);
    let selected = target.receiver_depth_half.as_ref().unwrap();
    let normal_half = target.normal_roughness_half.as_ref().unwrap();
    let view = wgpu::BindingResource::TextureView;
    let mut encoder = device.create_command_encoder(&Default::default());
    dispatch(
        &device,
        &mut encoder,
        &velvet.downsample,
        &[
            (0, view(&depth)),
            (1, view(&normals)),
            (2, view(&target.hiz_mips[0])),
            (3, view(normal_half)),
            (4, view(&motion)),
            (5, view(target.motion_half.as_ref().unwrap())),
            (6, view(selected)),
        ],
        half,
    );
    // Supply exact encoded unit hits for the strip and the left mirror ray,
    // no sample at the rough block and a true miss for the right mirror ray.
    let hits = rgba(half, &[[0.; 4], [0.5; 4], [0.5; 4], [0.; 4]]);
    let mip = texture(&device, half, wgpu::TextureFormat::R32Float, 1);
    upload(&queue, &mip, bytemuck::cast_slice(&[0_f32; 4]), 4);
    dispatch(
        &device,
        &mut encoder,
        &velvet.resolve_half,
        &[
            (0, view(&depth)),
            (1, view(&normals)),
            (2, view(selected)),
            (3, view(normal_half)),
            (4, view(&hits)),
            (5, view(&mip.create_view(&Default::default()))),
            (6, view(&target.output)),
            (7, wgpu::BindingResource::Sampler(&velvet.linear)),
        ],
        full,
    );
    queue.submit([encoder.finish()]);
    let blockers = read(&device, &queue, &target.hiz_mips[0], half);
    let receivers = read(&device, &queue, selected, half);
    let output = read(&device, &queue, &target.output, full);
    assert_eq!(blockers[1][0], 0.5, "the foreground still occludes rays");
    assert_eq!(receivers[1][0], 0.25, "the glossy strip owns the receiver");
    assert_eq!(
        output[3], [0.; 4],
        "rough foreground cannot inherit the hit"
    );
    assert!(
        output[2][3] > 0.99,
        "untraced neighbour diluted the strip: {:?}",
        output[2]
    );
    // Column 5 is one quarter of the way between the two mirror ray centres.
    assert!(
        (output[5][3] - 0.75).abs() < 0.001,
        "a traced miss must reduce confidence: {:?}",
        output[5]
    );
}
