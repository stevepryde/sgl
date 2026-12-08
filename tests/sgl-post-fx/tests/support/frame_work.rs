//! #973 (PROVENANCE.md DFX-65) and #1057 (DFX-70): the work a frame of the
//! context and TAA does, and that TAA's result is unchanged by doing less of
//! it: the passes drawn, the textures held, the previous depth read from the
//! caller's buffer, and the 3x3 neighbourhoods loaded once.
use super::*;
use std::cell::RefCell;

/// One frame's inputs to TAA.
struct Frame<'a> {
    color: &'a wgpu::TextureView,
    motion: &'a wgpu::TextureView,
    depth: &'a wgpu::TextureView,
    previous_depth: &'a wgpu::TextureView,
}

/// TAA's accumulated frame after `frames`, indexed from 0 and executed in
/// order by one context and effect over the still `camera`: the first
/// copies its input (DFX-2), the others resolve.
fn resolve(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &CameraAttribs,
    context_flags: post_fx_context::FeatureFlags,
    taa_flags: temporal_anti_aliasing::FeatureFlags,
    frames: &[Frame<'_>],
) -> Vec<[f32; 4]> {
    resolve_with(
        device,
        queue,
        camera,
        (context_flags, taa_flags),
        &TemporalAntiAliasingAttribs::default(),
        frames,
    )
}

/// `resolve` with `taa_attribs`.
fn resolve_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &CameraAttribs,
    (context_flags, taa_flags): (
        post_fx_context::FeatureFlags,
        temporal_anti_aliasing::FeatureFlags,
    ),
    taa_attribs: &TemporalAntiAliasingAttribs,
    frames: &[Frame<'_>],
) -> Vec<[f32; 4]> {
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    for (index, frame) in frames.iter().enumerate() {
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &FrameDesc {
                index: index as u32,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            context_flags,
        );
        taa.prepare_resources(device, &mut encoder, &context, taa_flags, 0);
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            prev_depth_buffer_srv: frame.previous_depth,
            curr_camera: camera,
            prev_camera: camera,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: frame.color,
            depth_buffer_srv: frame.depth,
            motion_vectors_srv: frame.motion,
            responsive_masks: &[],
            taa_attribs,
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
    }
    read_rgba16f(device, queue, taa.get_accumulated_frame_srv(false, 0))
}

/// The device depth of view depth `z` under `camera`'s projection.
fn depth_at(camera: &CameraAttribs, z: f32) -> f32 {
    camera.m_proj[10] + camera.m_proj[14] / z
}

fn texel(x: u32, y: u32) -> usize {
    (y * SIZE[0] + x) as usize
}

/// The motion of a pan of 1.28 pixels a frame along x (0.04 NDC over 64
/// pixels): well past the still threshold, so the depth test runs, and the
/// same every frame, so the motion rejection (DFX-14) takes nothing.
const PAN_PIXELS: f32 = 1.28;
fn pan(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    texture(
        device,
        queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[PAN_PIXELS * 2.0 / SIZE[0] as f32, 0.0]),
    )
}

/// The confidence a pixel stores after its first resolve with all of its
/// history kept: the placeholder's 0.5 is the weight, and DiligentFX stores
/// 1 / (2 - weight).
const FIRST_RESOLVE_CONFIDENCE: f32 = 1.0 / 1.5;

// Defect: a frame draws passes nothing reads. Before #973 the context copied
// the previous depth buffer into a texture of its own and drew the blue
// noise every frame, which only SSR's rays read; before #1057 it drew a
// reprojected depth the resolve and SSR's temporal pass can compute where
// they read it. Oracle, from the requirement: a frame of TAA alone draws
// the resolve, and nothing else; a frame with SSR also draws the noise, once,
// before the intersection that reads it. The passes are those the effects
// ask the profiling hook to time, one call per pass drawn.
#[test]
fn a_frame_draws_only_the_passes_its_effects_read() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let depth_buffer = depth(&device, &mut encoder, 0.05);
    queue.submit([encoder.finish()]);
    let color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[1.0, 1.0, 1.0, 1.0]),
    );
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, 0.0, 1.0]),
    );
    let normal = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, -1.0, 0.0]),
    );
    let material = texture(
        &device,
        &queue,
        wgpu::TextureFormat::R32Float,
        &0.0f32.to_le_bytes(),
    );
    let camera = camera(true, 0);
    for with_ssr in [false, true] {
        let mut context = PostFXContext::new(
            &device,
            &queue,
            post_fx_context::CreateInfo {
                transition_duration: 0.0,
            },
        );
        let mut taa = TemporalAntiAliasing::new(&device);
        let mut ssr = with_ssr.then(|| ScreenSpaceReflection::new(&device));
        let drawn = RefCell::new(Vec::new());
        // The second frame: the first only seeds TAA's history.
        for index in 0..2u32 {
            drawn.borrow_mut().clear();
            let record = |pass: &'static str| -> Option<wgpu::RenderPassTimestampWrites<'_>> {
                drawn.borrow_mut().push(pass);
                None
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            context.prepare_resources(
                &FrameDesc {
                    index,
                    width: SIZE[0],
                    height: SIZE[1],
                    output_width: SIZE[0],
                    output_height: SIZE[1],
                },
                post_fx_context::FeatureFlags::REVERSED_DEPTH,
            );
            taa.prepare_resources(
                &device,
                &mut encoder,
                &context,
                temporal_anti_aliasing::FeatureFlags::NONE,
                0,
            );
            if let Some(ssr) = &mut ssr {
                ssr.prepare_resources(&device, &mut encoder, &mut context, FeatureFlags::NONE);
            }
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                prev_depth_buffer_srv: &depth_buffer,
                curr_camera: &camera,
                prev_camera: &camera,
            });
            if let Some(ssr) = &mut ssr {
                ssr.execute(&mut screen_space_reflection::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &color,
                    depth_buffer_srv: &depth_buffer,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &ScreenSpaceReflectionAttribs::default(),
                    pass_timestamps: Some(&record),
                    reset_accumulation: index == 0,
                    frame_time: 1.0 / 60.0,
                });
            }
            taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                post_fx_context: &mut context,
                color_buffer_srv: &color,
                depth_buffer_srv: &depth_buffer,
                motion_vectors_srv: &motion,
                responsive_masks: &[],
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: Some(&record),
            });
            queue.submit([encoder.finish()]);
        }
        let drawn = drawn.into_inner();
        if with_ssr {
            let position = |pass: &str| drawn.iter().position(|&drawn| drawn == pass);
            let noise = drawn
                .iter()
                .filter(|&&pass| pass == "ComputeBlueNoiseTexture")
                .count();
            assert_eq!(noise, 1, "a frame with SSR draws the noise once: {drawn:?}");
            assert!(
                position("ComputeBlueNoiseTexture") < position("ComputeIntersection"),
                "the noise is drawn before the rays that read it: {drawn:?}"
            );
            assert!(
                !drawn.contains(&"ComputePreviousDepth"),
                "the previous depth is the caller's buffer: {drawn:?}"
            );
        } else {
            assert_eq!(drawn, ["TemporalAccumulation"], "a frame of TAA alone");
        }
    }
}

// Defect: the context keeps a render-size copy of the previous depth (before
// #973, and upstream) or a reprojected depth (before #1057). Oracle: wgpu's
// own count of the device's textures (`wgpu::Instance::generate_report`)
// does not rise when the context prepares a frame's resources: the previous
// depth is the caller's buffer, and the effects reproject depth where they
// read it.
#[test]
fn the_context_holds_no_render_size_texture() {
    let instance = wgpu::Instance::default();
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error) => {
            assert!(
                !required,
                "SGL_REQUIRE_GPU is set but no adapter exists: {error}"
            );
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let textures = || {
        let report = instance.generate_report().unwrap();
        report.hub_report().textures.num_allocated
    };
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let before = textures();
    context.prepare_resources(
        &FrameDesc {
            index: 0,
            width: SIZE[0],
            height: SIZE[1],
            output_width: SIZE[0],
            output_height: SIZE[1],
        },
        post_fx_context::FeatureFlags::REVERSED_DEPTH,
    );
    assert_eq!(textures(), before, "no texture of the frame's size");
}

// DFX-65. Defect: TAA's depth test reading another texture than the caller's
// previous depth buffer, or other texels of it, now that it binds that
// buffer itself. Oracle, analytic, under both depth conventions: every pixel
// shows a plane 2 m ahead and pans 1.28 pixels a frame, so pixel x was at
// x + 0.5 - 1.28 a frame ago, in texel x - 1, and DiligentFX's test keeps
// its history where any previous depth within one texel of that (columns
// x - 2 to x) is the plane's. The previous depth buffer holds the plane in
// columns 0 to 31 and a surface 1 m ahead from column 32 (a depth half the
// plane's, well past the test's 10.5%). So columns 1 to 33 keep their
// history, stored as 1 / (2 - 0.5); columns from 34 lose it and store a
// reset pixel's 0.5; and column 0, which came from off screen, resets too.
#[test]
fn taa_reads_the_callers_previous_depth_texel_for_texel() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [true, false] {
        let camera = camera(reversed, 0);
        let (plane, nearer) = (depth_at(&camera, 2.0), depth_at(&camera, 1.0));
        let previous: Vec<f32> = (0..SIZE[1])
            .flat_map(|_| (0..SIZE[0]).map(|x| if x < 32 { plane } else { nearer }))
            .collect();
        let mut encoder = device.create_command_encoder(&Default::default());
        let depth_buffer = depth(&device, &mut encoder, plane);
        let previous_depth = depth_values(&device, &queue, &mut encoder, &previous);
        queue.submit([encoder.finish()]);
        let color = texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&[4.0, 2.0, 1.0, 1.0]),
        );
        let motion = pan(&device, &queue);
        let frame = Frame {
            color: &color,
            motion: &motion,
            depth: &depth_buffer,
            previous_depth: &previous_depth,
        };
        let texels = resolve(
            &device,
            &queue,
            &camera,
            if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            },
            temporal_anti_aliasing::FeatureFlags::NONE,
            &[
                Frame {
                    previous_depth: &depth_buffer,
                    ..frame
                },
                frame,
            ],
        );
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let confidence = texels[texel(x, y)][3];
                if (1..=33).contains(&x) {
                    assert!(
                        (confidence - FIRST_RESOLVE_CONFIDENCE).abs() < 1e-3,
                        "reversed {reversed}: ({x}, {y}) stores confidence {confidence}, \
                         not kept history's {FIRST_RESOLVE_CONFIDENCE}"
                    );
                } else {
                    assert_eq!(
                        confidence, 0.5,
                        "reversed {reversed}: ({x}, {y}) kept history it has none of"
                    );
                }
            }
        }
    }
}

impl Clone for Frame<'_> {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for Frame<'_> {}

// DFX-70. Defect: `motion_scale` applied to some of the resolve's motion
// reads and not others (the pixel's, the closest depth's, the placeholder's
// it stores for the next frame), or with another sign. Oracle: the motion
// given as SGL3D gives it, current - previous UV (+y down), with the scale
// [2, -2] is the motion given in NDC (+y up) with the default scale, so TAA
// resolves both alike, texel for texel, over a pan of 2 pixels right and 3
// up a frame, with motion-adaptive history, which reads the depth motion
// unscaled too. Every motion is exact in binary16 and its scaling exact in
// binary32.
#[test]
fn taa_motion_in_uv_with_its_scale_resolves_as_in_ndc() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let depth_buffer = depth(&device, &mut encoder, 0.05);
    queue.submit([encoder.finish()]);
    let pictures: Vec<_> = (0..3)
        .map(|frame| {
            colors(&device, &queue, move |x, y| {
                [
                    ((x + 2 * frame) % 7) as f32 * 0.25,
                    ((y + 48 - 3 * frame) % 5) as f32 * 0.5,
                    1.0,
                ]
            })
        })
        .collect();
    let ndc = [4.0 / SIZE[0] as f32, 6.0 / SIZE[1] as f32];
    let motion = |xy: [f32; 2]| {
        texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&[xy[0], xy[1], 0.25, 1.0]),
        )
    };
    let in_ndc = motion(ndc);
    let in_uv = motion([ndc[0] / 2.0, ndc[1] / -2.0]);
    let run = |motion: &wgpu::TextureView, motion_scale: [f32; 2]| {
        let frames: Vec<_> = pictures
            .iter()
            .map(|color| Frame {
                color,
                motion,
                depth: &depth_buffer,
                previous_depth: &depth_buffer,
            })
            .collect();
        resolve_with(
            &device,
            &queue,
            &camera(true, 0),
            (
                post_fx_context::FeatureFlags::REVERSED_DEPTH,
                temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER
                    | temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY,
            ),
            &TemporalAntiAliasingAttribs {
                motion_scale,
                ..Default::default()
            },
            &frames,
        )
    };
    let from_ndc = run(&in_ndc, [1.0, 1.0]);
    let from_uv = run(&in_uv, [2.0, -2.0]);
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            assert_eq!(
                from_uv[texel(x, y)],
                from_ndc[texel(x, y)],
                "({x}, {y}) resolves otherwise from UV motion"
            );
        }
    }
}

/// A colour texture of `rgb` per texel, row-major.
fn colors(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgb: impl Fn(u32, u32) -> [f32; 3],
) -> wgpu::TextureView {
    let values: Vec<f32> = (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let [r, g, b] = rgb(x, y);
            [r, g, b, 1.0]
        })
        .collect();
    texels(
        device,
        queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&values),
    )
}

/// A still frame's motion: none, with no depth motion (W 0).
fn still(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    texture(
        device,
        queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, 0.0, 0.0]),
    )
}

// DFX-65: the resolve takes the pixel's own colour from the neighbourhood's
// loads. Defect: another texel of the nine taken as the pixel's own (the
// loop's order or the centre's test wrong), which shifts the picture. Oracle,
// identity: a still picture under a still camera resolves to itself, under
// the legacy and the adaptive resolve. Each texel's colour is its own
// (steps of 1/64 in red along x and 1/48 in green along y, over 1% of the
// value), every texel lies within its neighbourhood's box, and a frame's
// two half-float stores round by 0.1%.
#[test]
fn taa_a_still_picture_resolves_to_itself() {
    let Some((device, queue)) = device() else {
        return;
    };
    let picture = |x: u32, y: u32| {
        [
            0.25 + x as f32 / SIZE[0] as f32,
            0.25 + y as f32 / SIZE[1] as f32,
            0.5,
        ]
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let depth_buffer = depth(&device, &mut encoder, 0.05);
    queue.submit([encoder.finish()]);
    let color = colors(&device, &queue, picture);
    let motion = still(&device, &queue);
    let frame = Frame {
        color: &color,
        motion: &motion,
        depth: &depth_buffer,
        previous_depth: &depth_buffer,
    };
    for flags in [
        temporal_anti_aliasing::FeatureFlags::NONE,
        temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER
            | temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY,
    ] {
        let texels = resolve(
            &device,
            &queue,
            &camera(true, 0),
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
            flags,
            &[frame; 4],
        );
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let (resolved, expected) = (texels[texel(x, y)], picture(x, y));
                for channel in 0..3 {
                    assert!(
                        (resolved[channel] - expected[channel]).abs() < 3e-3 * expected[channel],
                        "{flags:?}: ({x}, {y}) resolves to {resolved:?}, not its own {expected:?}"
                    );
                }
            }
        }
    }
}

// DFX-65: the colour neighbourhood is loaded once, for the pixel's own
// colour and the box that clips its history. Defect: a neighbour dropped
// from the statistics, counted twice or taken from another texel. Oracle, by
// hand from the resolve's rules. The history is white (the first frame's
// input); the next frame is black but for one white texel, and nothing
// moves. In the blend space c / (1 + c) white is s = 0.5. A pixel whose 3x3
// neighbourhood holds that texel has eight samples of 0 and one of s: mean
// s / 9, standard deviation s 2 sqrt(2) / 9, so its 1.25-sigma variance box
// reaches s (1 + 2.5 sqrt(2)) / 9 = 0.50395 s, intersected with Filament's
// soft min/max box mix(CrossMax, BoxMax, 0.5): s on the pixel and its four
// edge neighbours (leaving 0.50395 s), and 0.5 s on the four diagonal
// corners (clamping to 0.5 s). The first resolve keeps half of its history
// (confidence 0.5): the eight neighbours blend 0 with it and the texel
// itself blends s. Every other pixel's neighbourhood is black, which clips
// its history to black. The stores round by 0.05% each.
#[test]
fn taa_clips_history_to_the_3x3_neighbourhoods_box() {
    let Some((device, queue)) = device() else {
        return;
    };
    let lit = [20u32, 20];
    let mut encoder = device.create_command_encoder(&Default::default());
    let depth_buffer = depth(&device, &mut encoder, 0.05);
    queue.submit([encoder.finish()]);
    let white = colors(&device, &queue, |_, _| [1.0; 3]);
    let one_texel = colors(&device, &queue, |x, y| {
        if [x, y] == lit { [1.0; 3] } else { [0.0; 3] }
    });
    let motion = still(&device, &queue);
    let frame = |color| Frame {
        color,
        motion: &motion,
        depth: &depth_buffer,
        previous_depth: &depth_buffer,
    };
    let texels = resolve(
        &device,
        &queue,
        &camera(true, 0),
        post_fx_context::FeatureFlags::REVERSED_DEPTH,
        temporal_anti_aliasing::FeatureFlags::NONE,
        &[frame(&white), frame(&one_texel)],
    );
    let s = 0.5f64;
    let clipped_cross = s * (1.0 + 2.5 * 2f64.sqrt()) / 9.0;
    let clipped_corner = clipped_cross.min(0.5 * s);
    let linear = |blend: f64| (blend / (1.0 - blend)) as f32;
    let beside_cross = linear(0.5 * clipped_cross);
    let beside_corner = linear(0.5 * clipped_corner);
    let own = linear(0.5 * (s + clipped_cross));
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let resolved = texels[texel(x, y)];
            let dx = x.abs_diff(lit[0]);
            let dy = y.abs_diff(lit[1]);
            let reach = dx.max(dy);
            let expected = match (reach, dx + dy) {
                (0, _) => own,
                (1, 1) => beside_cross,
                (1, 2) => beside_corner,
                _ => 0.0,
            };
            for value in &resolved[..3] {
                assert!(
                    (value - expected).abs() <= 2e-3 * expected,
                    "({x}, {y}), {reach} from the lit texel, resolves to {resolved:?}, \
                     not {expected}"
                );
            }
        }
    }
}
