//! Independent signals: a projected periodic surface, a moving camera which
//! stops, and an occluder revealing a different-depth surface. The current
//! sample positions and camera matrices carry the same real Halton jitter.
use super::*;

const ADAPTIVE: temporal_anti_aliasing::FeatureFlags =
    temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY;

fn jittered_camera(reversed: bool, index: u32, jitter: [f32; 2], pan: f32) -> CameraAttribs {
    let mut c = camera(reversed, index);
    let j = [
        2. * jitter[0] / SIZE[0] as f32,
        -2. * jitter[1] / SIZE[1] as f32,
    ];
    c.f2_jitter = j;
    c.m_proj[8] = j[0];
    c.m_proj[9] = j[1];
    c.m_proj_inv[12] = -j[0] / c.m_proj[0];
    c.m_proj_inv[13] = -j[1] / c.m_proj[5];
    c.m_view_proj = c.m_proj;
    c.m_view_proj_inv = c.m_proj_inv;
    // Pan measured in pixels on the plane at view Z=2, independent of
    // renderer implementation. The projection above maps that plane's
    // world x into screen pixels by width * sx / (2 * z).
    let camera_x = pan * 4. / (SIZE[0] as f32 * c.m_proj[0]);
    c.m_view[12] = -camera_x;
    c.m_view_inv[12] = camera_x;
    c.f4_position[0] = camera_x;
    c.m_view_proj[12] = -c.m_proj[0] * camera_x;
    for column in 0..4 {
        c.m_view_proj_inv[column * 4] += camera_x * c.m_proj_inv[column * 4 + 3];
    }
    c
}

fn halton(base: u32, mut i: u32) -> f32 {
    let mut f = 1.;
    let mut value = 0.;
    while i > 0 {
        f /= base as f32;
        value += f * (i % base) as f32;
        i /= base;
    }
    value - 0.5
}

#[derive(Clone, Copy)]
enum Signal {
    Periodic,
    TranslatedPeriodic,
    MotionResidue,
    Border,
    CameraStop,
    Reveal,
    /// A far surface at rest until frame 40, then the sky.
    RevealSky,
    /// The sky until frame 40, then a far surface at rest.
    CoverSky,
    Toggle,
}

/// The far surface of `RevealSky` and `CoverSky`, at view Z 90 under the
/// camera's 100 m far plane.
const FAR_SURFACE_Z: f32 = 90.;

// The stripes have a one-pixel period and 35% coverage on the plane at Z=2.
// A whole 3x3 current neighborhood can therefore miss their bright faces
// together. Point sampling exactly reproduces the reported aliasing boundary;
// constant depth and camera-consistent zero motion rule out lighting/network
// changes. The independent spatial coverage mean is .35*.22 + .65*.05.
fn sequence(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    reversed: bool,
    adaptive: bool,
    signal: Signal,
) -> Vec<(f32, f32)> {
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    let mut previous_camera = jittered_camera(reversed, 0, [0.; 2], 0.);
    let mut previous_depth = None;
    let mut previous_pan = 0.;
    let mut samples = Vec::new();
    for index in 0u32..96 {
        let jitter = [halton(2, index % 16 + 1), halton(3, index % 16 + 1)];
        let pan = if matches!(signal, Signal::CameraStop) && (24..32).contains(&index) {
            (index - 23) as f32 * 2.
        } else if matches!(signal, Signal::CameraStop) && index >= 32 {
            16.
        } else {
            0.
        };
        let mut curr = jittered_camera(reversed, index, jitter, pan);
        if matches!(signal, Signal::TranslatedPeriodic) {
            // A translated stationary camera must not become camera motion
            // when jitter is cancelled after a rounded VP multiplication.
            let world = [42.4976, -0.3901, 16.926];
            for row in 0..4 {
                curr.m_view_proj[12 + row] = curr.m_proj[12 + row]
                    - curr.m_proj[row] * world[0]
                    - curr.m_proj[4 + row] * world[1]
                    - curr.m_proj[8 + row] * world[2];
            }
            for (axis, coordinate) in world.into_iter().enumerate() {
                curr.m_view[12 + axis] = -coordinate;
                curr.m_view_inv[12 + axis] = coordinate;
                curr.f4_position[axis] = coordinate;
                for column in 0..4 {
                    curr.m_view_proj_inv[column * 4 + axis] = curr.m_proj_inv[column * 4 + axis]
                        + coordinate * curr.m_proj_inv[column * 4 + 3];
                }
            }
        }
        let occluded = match signal {
            Signal::Reveal | Signal::RevealSky => index < 40,
            Signal::CoverSky => index >= 40,
            _ => false,
        };
        let color_value = if occluded {
            0.8
        } else if (0.5 - jitter[0] + pan).rem_euclid(1.) < 0.35 {
            0.22
        } else {
            0.05
        };
        let color = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&[color_value, color_value, color_value, 1.]),
        );
        // Every surface here keeps its view depth (the camera pans across
        // the plane, the occluder rests): depth motion zero and valid.
        // Frame 0, which only the placeholder reads, carries poison in Z:
        // the placeholder must initialize its own recovery hold rather than
        // copy the caller's channel, or the following frames would hold full
        // rejection for about 88 frames and fail the stabilization checks.
        let depth_motion = if index == 0 { 100. } else { 0. };
        let motion = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&[
                -2. * (pan - previous_pan
                    + if matches!(signal, Signal::MotionResidue) {
                        0.000043
                    } else {
                        0.
                    })
                    / SIZE[0] as f32,
                0.,
                depth_motion,
                1.,
            ]),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let sky = matches!(signal, Signal::RevealSky | Signal::CoverSky) && !occluded;
        let z = match signal {
            _ if !occluded => 2.,
            Signal::RevealSky | Signal::CoverSky => FAR_SURFACE_Z,
            _ => 0.4,
        };
        let clip_depth = if sky {
            curr.f_far_plane_depth
        } else {
            curr.m_proj[10] + curr.m_proj[14] / z
        };
        let current_depth = depth(device, &mut encoder, clip_depth);
        let flags = if adaptive && !(matches!(signal, Signal::Toggle) && (32..48).contains(&index))
        {
            ADAPTIVE
        } else {
            temporal_anti_aliasing::FeatureFlags::NONE
        };
        context.prepare_resources(
            device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            },
        );
        taa.prepare_resources(device, &mut encoder, &context, flags, 0);
        let prev_depth = previous_depth.as_ref().unwrap_or(&current_depth);
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: prev_depth,
            curr_camera: Some(&curr),
            prev_camera: Some(&previous_camera),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &current_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                camera_motion: u32::from(TemporalAntiAliasing::camera_moved(
                    &curr,
                    &previous_camera,
                )),
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        let frame = read_rgba16f(device, queue, taa.get_accumulated_frame_srv(false, 0));
        let pixel = if matches!(signal, Signal::Border) {
            0
        } else {
            (SIZE[0] * SIZE[1] / 2 + SIZE[0] / 2) as usize
        };
        let output = frame[pixel][0];
        assert!(
            output.is_finite() && (0.0..=1.).contains(&output),
            "frame {index}: {output}"
        );
        samples.push((output, color_value));
        previous_camera = curr;
        previous_depth = Some(current_depth);
        previous_pan = pan;
    }
    samples
}

fn variance(samples: &[(f32, f32)]) -> f32 {
    let mean = samples.iter().map(|s| s.0).sum::<f32>() / samples.len() as f32;
    samples.iter().map(|s| (s.0 - mean).powi(2)).sum::<f32>() / samples.len() as f32
}

#[test]
fn taa_adaptive_retains_periodic_subpixel_geometry_without_disabling_rejection() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let legacy = sequence(&device, &queue, reversed, false, Signal::Periodic);
        let adaptive = sequence(&device, &queue, reversed, true, Signal::Periodic);
        let a = &adaptive[64..96];
        let mean = a.iter().map(|s| s.0).sum::<f32>() / a.len() as f32;
        assert!(
            variance(a) < variance(&legacy[64..96]) * 0.25,
            "reversed={reversed}: legacy variance {}, adaptive {}",
            variance(&legacy[64..96]),
            variance(a)
        );
        assert!((mean - 0.1095).abs() < 0.035, "coverage lost: {mean}");
    }
}

#[test]
fn taa_adaptive_camera_stop_holds_recovery_then_stabilizes() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let frames = sequence(&device, &queue, reversed, true, Signal::CameraStop);
        // Recovery must continue after motion ends, even though every current
        // velocity is now zero. The reference hold ramps rather than plateaus.
        let settled = sequence(&device, &queue, reversed, true, Signal::Periodic);
        let error = |f: &[(f32, f32)]| f.iter().map(|(a, b)| (a - b).abs()).sum::<f32>();
        assert!(
            error(&frames[32..40]) < error(&settled[32..40]) * 0.7,
            "camera stop did not restore rejection: recovering {}, settled {}",
            error(&frames[32..40]),
            error(&settled[32..40])
        );
        // With calibrated resting box_strength = 0.50, settled variance drops
        // by >2.5x from the recovery window (vs >4x at the old 0.10 floor).
        assert!(
            variance(&frames[64..96]) < variance(&frames[32..40]) * 0.5,
            "reversed={reversed}: settled variance {} did not drop below 0.5x recovery {}",
            variance(&frames[64..96]),
            variance(&frames[32..40])
        );
    }
}

// The revealed background supplies valid depth motion (zero: it rests), which
// places its previous surface at its own depth, not the occluder's that the
// previous depth buffer holds. Defect: trusting valid depth motion by
// skipping the depth test, as Filament skips it on object motion.
#[test]
fn taa_adaptive_depth_disocclusion_rearms_zero_motion_background() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let frames = sequence(&device, &queue, reversed, true, Signal::Reveal);
        let (output, current) = frames[40];
        assert!(
            (output - current).abs() < 0.002,
            "occluder ghost on first revealed background: {output}/{current}"
        );
        let settled = sequence(&device, &queue, reversed, true, Signal::Periodic);
        let error = |f: &[(f32, f32)]| f.iter().map(|(a, b)| (a - b).abs()).sum::<f32>();
        assert!(
            error(&frames[40..48]) < error(&settled[40..48]) * 0.7,
            "departure did not hold rejection: recovering {}, settled {}",
            error(&frames[40..48]),
            error(&settled[40..48])
        );
        assert!(
            variance(&frames[64..96]) < variance(&frames[40..48]) * 0.35,
            "reversed={reversed}: settled variance {} did not drop below 0.35x recovery {}",
            variance(&frames[64..96]),
            variance(&frames[40..48])
        );
    }
}

// #791: the sky is categorical in the adaptive depth test. The far surface
// lies at normalized depth 0.1 (100 - 90) / (90 * 99.9) = 1.1e-4, a ninth of
// the depth threshold 0.001, so its depth difference from the sky rejects
// only smoothstep(0, 0.001, 1.1e-4) = 0.034 of history. Defect: a far
// surface leaving the sky behind it, or appearing over it, with no motion
// and no camera change keeps most of the old colour. Oracle: the first
// changed frame's disocclusion is whole, so the resolve is that frame's own
// colour, within the stores the Reveal test allows.
#[test]
fn taa_adaptive_sky_and_a_far_surface_replacing_each_other_reject_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        for signal in [Signal::RevealSky, Signal::CoverSky] {
            let frames = sequence(&device, &queue, reversed, true, signal);
            let (output, current) = frames[40];
            assert!(
                (output - current).abs() < 0.002,
                "reversed={reversed}: the old colour stayed where the sky and a far surface swapped: {output}/{current}"
            );
        }
    }
}

#[test]
fn taa_adaptive_format_switch_resets_at_same_extent_in_both_directions() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let frames = sequence(&device, &queue, reversed, true, Signal::Toggle);
        for index in [32, 48] {
            let (output, current) = frames[index];
            assert!(
                (output - current).abs() < 0.002,
                "feature change retained incompatible history: {output}/{current}"
            );
        }
        assert!(variance(&frames[64..96]) < variance(&frames[32..48]) * 0.25);
    }
}

#[test]
fn taa_adaptive_translated_camera_does_not_mistake_jitter_for_motion() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let origin = sequence(&device, &queue, reversed, true, Signal::Periodic);
        let translated = sequence(&device, &queue, reversed, true, Signal::TranslatedPeriodic);
        assert!(
            variance(&translated[64..96]) < variance(&origin[64..96]) * 1.2,
            "translated-camera variance {} vs origin {}",
            variance(&translated[64..96]),
            variance(&origin[64..96])
        );
    }
}

#[test]
fn taa_adaptive_static_projection_residue_is_not_surface_motion() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let origin = sequence(&device, &queue, reversed, true, Signal::Periodic);
        let residue = sequence(&device, &queue, reversed, true, Signal::MotionResidue);
        assert!(
            variance(&residue[64..96]) < variance(&origin[64..96]) * 1.2,
            "captured 0.000043-pixel projection residue prevented stabilization"
        );
    }
}

#[test]
fn taa_adaptive_border_depth_alignment_keeps_valid_stable_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let interior = sequence(&device, &queue, reversed, true, Signal::Periodic);
        let border = sequence(&device, &queue, reversed, true, Signal::Border);
        assert!(
            variance(&border[64..96]) < variance(&interior[64..96]) * 1.2,
            "jitter-aligned depth tap off the raw grid flashed a valid border history pixel"
        );
    }
}
// A resting thin foreground strip can vacate a pixel with zero current AND
// previous local velocity. Its old neighborhood still contains background,
// so the two-sided depth test alone is not evidence that history is safe.
#[test]
fn taa_adaptive_resting_thin_occluder_departure_does_not_leave_a_ghost() {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = device() else {
        return;
    };
    for report_motion in [false, true] {
        for reversed in [false, true] {
            let mut context = PostFXContext::new(&device, &queue, Default::default());
            let mut taa = TemporalAntiAliasing::new(&device);
            let c = camera(reversed, 0);
            let front = c.m_proj[10] + c.m_proj[14] / 0.4;
            let back = c.m_proj[10] + c.m_proj[14] / 2.;
            let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:Some("thin occluder geometry"),
            source:wgpu::ShaderSource::Wgsl("override depth:f32=0.5; @vertex fn vs(@location(0) xy:vec2<f32>)->@builtin(position) vec4<f32>{return vec4(xy,depth,1.);} @fragment fn fs(){}".into()),
        });
            let constants = [("depth", f64::from(front))];
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("thin occluder depth"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        }],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            let mut prev_camera = jittered_camera(reversed, 0, [0.; 2], 0.);
            let mut prev_depth = None;
            for index in 0u32..40 {
                let jitter = [halton(2, index % 16 + 1), halton(3, index % 16 + 1)];
                let left = if index < 32 { 24.25 } else { 32.25 };
                let moved = index == 32;
                // Poison in frame 0's Z, which only the placeholder reads.
                let depth_motion = if index == 0 { 100. } else { 0. };
                let lo = left + jitter[0];
                let hi = lo + 2.;
                let mut color = Vec::new();
                let mut motion = Vec::new();
                for _y in 0..SIZE[1] {
                    for x in 0..SIZE[0] {
                        let covered = (x as f32 + 0.5) >= lo && (x as f32 + 0.5) < hi;
                        let value = if covered { 0.8 } else { 0.05 };
                        color.extend_from_slice(&[value, value, value, 1.]);
                        motion.extend_from_slice(&[
                            if covered && moved {
                                16. / SIZE[0] as f32
                            } else {
                                0.
                            },
                            0.,
                            depth_motion,
                            1.,
                        ]);
                    }
                }
                let color = texels(
                    &device,
                    &queue,
                    wgpu::TextureFormat::Rgba16Float,
                    &half(&color),
                );
                let motion = texels(
                    &device,
                    &queue,
                    wgpu::TextureFormat::Rgba32Float,
                    bytemuck::cast_slice(&motion),
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                let current_depth = depth(&device, &mut encoder, back);
                let x0 = 2. * lo / SIZE[0] as f32 - 1.;
                let x1 = 2. * hi / SIZE[0] as f32 - 1.;
                let vertices = [
                    [x0, -1.],
                    [x1, -1.],
                    [x0, 1.],
                    [x0, 1.],
                    [x1, -1.],
                    [x1, 1.],
                ];
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("resting thin strip"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &current_depth,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.draw(0..6, 0..1);
                }
                let curr = jittered_camera(reversed, index, jitter, 0.);
                context.prepare_resources(
                    &device,
                    &FrameDesc {
                        index,
                        width: SIZE[0],
                        height: SIZE[1],
                        output_width: SIZE[0],
                        output_height: SIZE[1],
                    },
                    if reversed {
                        post_fx_context::FeatureFlags::REVERSED_DEPTH
                    } else {
                        post_fx_context::FeatureFlags::NONE
                    },
                );
                taa.prepare_resources(&device, &mut encoder, &context, ADAPTIVE, 0);
                context.execute(&mut RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &current_depth,
                    prev_depth_buffer_srv: prev_depth.as_ref().unwrap_or(&current_depth),
                    curr_camera: Some(&curr),
                    prev_camera: Some(&prev_camera),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &color,
                    depth_buffer_srv: &current_depth,
                    motion_vectors_srv: &motion,
                    responsive_masks: &[],
                    taa_attribs: &TemporalAntiAliasingAttribs {
                        temporal_stability_factor: 0.88,
                        rigid_object_motion: u32::from(report_motion && moved),
                        ..Default::default()
                    },
                    accumulation_buffer_idx: 0,
                    pass_timestamps: None,
                });
                queue.submit([encoder.finish()]);
                let output = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
                if index >= 32 && report_motion {
                    let red = output[(24 * SIZE[0] + 25) as usize][0];
                    assert!(
                        (red - 0.05).abs() < 0.02,
                        "resting strip left background ghost: reversed={reversed}, frame={index}, red={red}"
                    );
                }
                if index == 32 && !report_motion {
                    let red = output[(24 * SIZE[0] + 25) as usize][0];
                    // At calibrated resting box_strength = 0.50, frame 32 without
                    // rigid-motion signal still leaves ~0.30 (6x the 0.05 background).
                    assert!(
                        red > 0.25,
                        "negative control no longer exercises missing rigid-motion evidence: {red}"
                    );
                }
                prev_depth = Some(current_depth);
                prev_camera = curr;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum DepthMotion {
    /// The camera moves 0.5 forward a frame and the plane, which it follows,
    /// stays 2 ahead: zero screen and depth motion, while a static point 2
    /// ahead was 2.5 ahead of the previous camera.
    FollowedByCamera,
    /// A still camera, and a plane whose points move along their own view
    /// rays between 2 and 2.5 ahead: zero screen motion, depth motion ±0.5
    /// (exact in half precision).
    AlongViewRays,
}

/// The centre pixel's resolved colour, the colour drawn there, and the colour
/// drawn there the previous frame, per frame. Columns alternate between 0.8
/// and 0.05 and swap every frame, so each 3x3 neighbourhood holds both values
/// and the variance box does not clip a temporal blend away.
fn depth_motion_sequence(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    reversed: bool,
    case: DepthMotion,
) -> Vec<(f32, f32, f32)> {
    const FORWARD: f32 = 0.5;
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    let mut previous_camera = jittered_camera(reversed, 0, [0.; 2], 0.);
    let mut previous_depth = None;
    let mut previous_z = 2.;
    let value = |x: u32, index: u32| {
        if (x + index).is_multiple_of(2) {
            0.8
        } else {
            0.05
        }
    };
    let mut samples = Vec::new();
    for index in 0u32..48 {
        let jitter = [halton(2, index % 16 + 1), halton(3, index % 16 + 1)];
        let mut curr = jittered_camera(reversed, index, jitter, 0.);
        let z = match case {
            DepthMotion::FollowedByCamera => {
                curr = moved(curr, [0., 0., FORWARD * index as f32], 0.);
                2.
            }
            DepthMotion::AlongViewRays => {
                if index.is_multiple_of(2) {
                    2.
                } else {
                    2.5
                }
            }
        };
        let colour: Vec<f32> = (0..SIZE[1])
            .flat_map(|_| (0..SIZE[0]).flat_map(move |x| [value(x, index); 4]))
            .collect();
        let color = texels(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&colour),
        );
        // Previous minus current view depth, valid.
        let motion = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&[0f32, 0., previous_z - z, 1.]),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(device, &mut encoder, curr.m_proj[10] + curr.m_proj[14] / z);
        context.prepare_resources(
            device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            },
        );
        taa.prepare_resources(device, &mut encoder, &context, ADAPTIVE, 0);
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: previous_depth.as_ref().unwrap_or(&current_depth),
            curr_camera: Some(&curr),
            prev_camera: Some(&previous_camera),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &current_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                camera_motion: u32::from(TemporalAntiAliasing::camera_moved(
                    &curr,
                    &previous_camera,
                )),
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        let frame = read_rgba16f(device, queue, taa.get_accumulated_frame_srv(false, 0));
        let (x, y) = (SIZE[0] / 2, SIZE[1] / 2);
        samples.push((
            frame[(y * SIZE[0] + x) as usize][0],
            value(x, index),
            value(x, index + 1),
        ));
        previous_camera = curr;
        previous_depth = Some(current_depth);
        previous_z = z;
    }
    samples
}

/// Defect: the adaptive depth test expecting the previous depth a static
/// point would have had, so a surface whose view depth changed differently
/// (one the camera follows, one moving along the view axis) is rejected as
/// disoccluded every frame and resolves to the current frame alone. Oracle:
/// TAA blends in x/(1+x) space, and with history weight h a two-valued
/// alternation settles h/(1+h) of the way to the other value: 0.468 at the
/// moving camera's full-strength 0.88, 0.49 at the still camera's relaxed
/// 0.964. A rejected history leaves 0.
#[test]
fn taa_adaptive_keeps_history_of_surfaces_moving_in_depth() {
    let Some((device, queue)) = device() else {
        return;
    };
    let sdr = |v: f32| v / (1. + v);
    for case in [DepthMotion::FollowedByCamera, DepthMotion::AlongViewRays] {
        for reversed in [false, true] {
            let frames = depth_motion_sequence(&device, &queue, reversed, case);
            for (index, &(output, current, other)) in frames.iter().enumerate().skip(24) {
                let share = (sdr(output) - sdr(current)) / (sdr(other) - sdr(current));
                assert!(
                    (0.4..0.6).contains(&share),
                    "{case:?}, reversed={reversed}, frame {index}: output {output} is {share} of \
                     the way from the current {current} to the previous {other}"
                );
            }
        }
    }
}

/// What a step sequence gives the resolve beside its colour.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Responsive {
    /// Nothing.
    None,
    /// One responsive mask holding this value everywhere.
    Mask(u8),
    /// Two masks, the first 0 and the second this value: the larger counts.
    SecondMask(u8),
    /// One mask holding this value everywhere before the step and 0 from
    /// it: the content that marked the pixel leaves as the value steps.
    MaskUntilStep(u8),
    /// The pixel at the jittered edge of still content marked this value:
    /// the content wholly covers the pixel to its left, marked on every
    /// frame, and covers part of the pixel, whose sample hits it on the
    /// frames `edge_hit` names, when it shows `AFTER` and is marked too,
    /// and `BEFORE` and unmarked on the others. No step.
    JitteredEdge(u8),
}

/// The frames whose jittered sample hits the content beside a
/// `Responsive::JitteredEdge` pixel: 5 of every 16 phases, irregularly, as
/// a 16-phase sequence hits a pixel the content covers 5/16 of.
fn edge_hit(index: u32) -> bool {
    (index * 7) % 16 < 5
}

/// The checkerboard's radiances, and the centre pixel's before and after
/// its step. Around the centre the board's 3x3 neighbourhood spans both
/// board values, so its variance box (one standard deviation about the
/// mean at this height, DFX-14) holds every blend of the two centre
/// values: rectification leaves the history alone and only feedback acts.
const BOARD: [f32; 2] = [0.8, 0.05];
const BEFORE: f32 = 0.15;
const AFTER: f32 = 0.35;
const STEP_FRAME: u32 = 40;

/// The centre pixel's resolved value per frame, of a still, unjittered
/// camera on a plane at Z = 2 showing a checkerboard whose centre pixel
/// steps from `BEFORE` to `AFTER` at `STEP_FRAME`, with `responsive`.
fn step_sequence(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    reversed: bool,
    responsive: Responsive,
) -> Vec<f32> {
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    let camera = jittered_camera(reversed, 0, [0.; 2], 0.);
    let centre = [SIZE[0] / 2, SIZE[1] / 2];
    let r8 = |value: u8| texture(device, queue, wgpu::TextureFormat::R8Unorm, &[value]);
    let masks: Vec<wgpu::TextureView> = match responsive {
        Responsive::Mask(value) => vec![r8(value)],
        Responsive::SecondMask(value) => vec![r8(0), r8(value)],
        Responsive::MaskUntilStep(value) => vec![r8(value), r8(0)],
        Responsive::JitteredEdge(value) => {
            let marked = |pixels: &[[u32; 2]]| {
                let data: Vec<u8> = (0..SIZE[1])
                    .flat_map(|y| (0..SIZE[0]).map(move |x| [x, y]))
                    .map(|p| if pixels.contains(&p) { value } else { 0 })
                    .collect();
                texels(device, queue, wgpu::TextureFormat::R8Unorm, &data)
            };
            let left = [centre[0] - 1, centre[1]];
            vec![marked(&[left]), marked(&[left, centre])]
        }
        _ => Vec::new(),
    };
    let mask_views: Vec<&wgpu::TextureView> = masks.iter().collect();
    // The mask of each frame: before the step and from it.
    let until_step = |index: u32| -> Vec<&wgpu::TextureView> {
        match responsive {
            Responsive::MaskUntilStep(_) => vec![&masks[usize::from(index >= STEP_FRAME)]],
            Responsive::JitteredEdge(_) => vec![&masks[usize::from(edge_hit(index))]],
            _ => mask_views.clone(),
        }
    };
    let mut previous_depth = None;
    let mut out = Vec::new();
    for index in 0u32..STEP_FRAME + 24 {
        let mut colour = Vec::new();
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let value = if [x, y] == centre {
                    let after = match responsive {
                        Responsive::JitteredEdge(_) => edge_hit(index),
                        _ => index >= STEP_FRAME,
                    };
                    if after { AFTER } else { BEFORE }
                } else {
                    BOARD[((x + y) % 2) as usize]
                };
                colour.extend_from_slice(&[value, value, value, 1.]);
            }
        }
        let color = texels(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&colour),
        );
        let motion = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(
            device,
            &mut encoder,
            camera.m_proj[10] + camera.m_proj[14] / 2.,
        );
        context.prepare_resources(
            device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            },
        );
        taa.prepare_resources(device, &mut encoder, &context, ADAPTIVE, 0);
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: previous_depth.as_ref().unwrap_or(&current_depth),
            curr_camera: Some(&camera),
            prev_camera: Some(&camera),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &current_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &until_step(index),
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        let frame = read_rgba16f(device, queue, taa.get_accumulated_frame_srv(false, 0));
        out.push(frame[(centre[1] * SIZE[0] + centre[0]) as usize][0]);
        previous_depth = Some(current_depth);
    }
    out
}

/// The share of the step from `BEFORE` to `AFTER` each frame from the step
/// on has made, in the blend space x / (1 + x): the first after one
/// resolve of the new value.
fn step_shares(values: &[f32]) -> Vec<f32> {
    let sdr = |v: f32| v / (1. + v);
    values[STEP_FRAME as usize..]
        .iter()
        .map(|&v| (sdr(v) - sdr(BEFORE)) / (sdr(AFTER) - sdr(BEFORE)))
        .collect()
}

/// #795. Defect: content the caller marks as changing without a motion
/// vector (a responsive mask) is resolved at rest with the relaxed blend,
/// or the mask changes an unmarked pixel. Oracle, by hand from the spec's
/// blend (Frame item 11): at rest after the hold, with the history inside
/// the variance box, a pixel takes 1 - 0.88 x 0.3 = 0.036 of the current
/// frame unmarked, so n frames after a step it has made 1 - 0.964^n of it;
/// fully marked it takes 0.12, and has made 1 - 0.88^n, whichever of two
/// masks marks it; marked 0.5 (128 of 255), in proportion,
/// 0.12 (0.3 + 0.7 x 128 / 255). Each frame's store rounds to half
/// precision: a step of the value, about 0.002 of the step's share here,
/// over the frames. A mask of zero changes nothing: the same values as no
/// mask.
#[test]
fn taa_adaptive_a_marked_pixel_follows_a_step_at_full_feedback() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let unmarked = step_sequence(&device, &queue, reversed, Responsive::None);
        for (n, share) in step_shares(&unmarked).into_iter().enumerate() {
            let expected = 1. - 0.964f32.powi(n as i32 + 1);
            assert!(
                (share - expected).abs() < 0.01,
                "reversed={reversed}: unmarked, {} resolves into the step it made {share}, not {expected}",
                n + 1
            );
        }
        assert_eq!(
            step_sequence(&device, &queue, reversed, Responsive::Mask(0)),
            unmarked,
            "reversed={reversed}: a zero mask changed the resolve"
        );
        for (responsive, mask) in [
            (Responsive::Mask(255), 1.),
            (Responsive::SecondMask(255), 1.),
            (Responsive::Mask(128), 128. / 255.),
        ] {
            let marked = step_sequence(&device, &queue, reversed, responsive);
            let kept: f32 = 1. - 0.12 * (0.3 + 0.7 * mask);
            for (n, share) in step_shares(&marked).into_iter().enumerate() {
                let expected = 1. - kept.powi(n as i32 + 1);
                assert!(
                    (share - expected).abs() < 0.01,
                    "reversed={reversed}, {responsive:?}: {} resolves into the step it made {share}, not {expected}",
                    n + 1
                );
            }
        }
    }
}

/// #795. Defect: a pixel whose content has just left it relaxes at once, or
/// holds only in proportion to the mask it had, so dim content leaves a
/// trail. Oracle, by hand from the spec's rule (Frame item 11): a marked
/// pixel arms the twelve-frame hold in full, and once it is no longer
/// marked the hold's remaining frames are at full strength, whatever its
/// mask was; with the history inside the variance box only feedback acts,
/// 0.12 of the current frame, so n frames after content marked 0.5 left as
/// the value stepped the pixel has made 1 - 0.88^n of the step, as a fully
/// marked one (judged over six frames, well within the hold).
#[test]
fn taa_adaptive_a_pixel_marked_content_left_holds_at_full_strength() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let left = step_sequence(&device, &queue, reversed, Responsive::MaskUntilStep(128));
        for (n, share) in step_shares(&left).into_iter().enumerate().take(6) {
            let expected = 1. - 0.88f32.powi(n as i32 + 1);
            assert!(
                (share - expected).abs() < 0.01,
                "reversed={reversed}: {} resolves after the content left it made {share}, not {expected}",
                n + 1
            );
        }
    }
}

/// B-15 (2026-11-18 history audit, O-2). Defect: a pixel at the jittered
/// edge of still marked content, which its own sample hits on some phases
/// only, is unmarked on the others and runs at full strength through the
/// mask hold, so it alternates between its mask's strength and full and
/// never relaxes, though its content has not changed. Rule (T-25): the
/// resolve takes the masks' largest value over the pixel's 3x3
/// neighbourhood, as AMD's FSR dilates them, so content wholly covering a
/// neighbour marks the pixel on every phase. Oracle, by hand from the
/// spec's blend: with the history inside the variance box (the board's,
/// as `taa_adaptive_a_marked_pixel_follows_a_step_at_full_feedback`), only
/// feedback acts, so once confidence has reached its cap each resolve moves
/// the pixel 0.12 (0.3 + 0.7 x 128 / 255) of the way from its last output
/// to the current sample in the blend space x / (1 + x), whatever that
/// sample is, within the half-float rounding of the two stores (the
/// current colour and the output). Full strength would move it 0.12 of the
/// way: 0.0030 off the model here without the rule.
#[test]
fn taa_adaptive_a_pixel_at_the_jittered_edge_of_still_marked_content_keeps_its_strength() {
    let Some((device, queue)) = device() else {
        return;
    };
    let sdr = |v: f32| v / (1. + v);
    let weight = 0.12 * (0.3 + 0.7 * 128. / 255.);
    for reversed in [false, true] {
        let values = step_sequence(&device, &queue, reversed, Responsive::JitteredEdge(128));
        // The reset's hold ends at frame 12, and confidence climbs from 0.893
        // to its cap over the 18 frames after it. The largest excess over
        // the rounding, with its frame, distance and rounding.
        let mut worst = (f32::NEG_INFINITY, 0, 0., 0.);
        for index in 36..values.len() {
            let current = if edge_hit(index as u32) {
                AFTER
            } else {
                BEFORE
            };
            let last = sdr(values[index - 1]);
            let expected = last + weight * (sdr(current) - last);
            let off = (sdr(values[index]) - expected).abs();
            let rounding = 2. * values[index].max(current) / 1024.;
            if off - rounding > worst.0 {
                worst = (off - rounding, index, off, rounding);
            }
        }
        let (excess, frame, off, rounding) = worst;
        eprintln!(
            "reversed={reversed}: largest distance from the mask's feedback {off} at frame {frame} (rounding {rounding})"
        );
        assert!(
            excess <= 0.,
            "reversed={reversed}, frame {frame}: {off} off the mask's feedback in the blend \
             space, above the rounding {rounding}"
        );
    }
}

/// One frame of `confidence_sequence`: the screen's and the centre pixel's
/// colour, both in the blend space x / (1 + x), and the screen's depth,
/// normalized so the near plane is 1 and the far plane 0.
#[derive(Clone, Copy)]
struct ConfidenceFrame {
    screen: f32,
    centre: f32,
    depth: f32,
}

/// The centre pixel's resolve in the blend space x / (1 + x) and its stored
/// confidence, per frame, of a still, unjittered camera with zero motion and
/// a uniform depth. Only the centre pixel differs from the screen, so its
/// 3x3 neighbourhood holds the screen's colour eight times in nine and its
/// box (one standard deviation about the mean at this height, within the
/// neighbourhood's range) reaches from the screen's colour 0.42 of the way
/// to the centre's: a history that close to the screen's colour is left
/// alone, and only the blend's weight acts.
fn confidence_sequence(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    reversed: bool,
    frames: &[ConfidenceFrame],
) -> Vec<[f32; 2]> {
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    let camera = camera(reversed, 0);
    let centre = [SIZE[0] / 2, SIZE[1] / 2];
    let hdr = |sdr: f32| sdr / (1. - sdr);
    let motion = texture(
        device,
        queue,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
    );
    let mut previous_depth = None;
    let mut out = Vec::new();
    for (index, frame) in (0u32..).zip(frames) {
        let colour: Vec<f32> = (0..SIZE[1])
            .flat_map(|y| (0..SIZE[0]).map(move |x| [x, y]))
            .flat_map(|p| {
                let value = hdr(if p == centre {
                    frame.centre
                } else {
                    frame.screen
                });
                [value, value, value, 1.]
            })
            .collect();
        let color = texels(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&colour),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(
            device,
            &mut encoder,
            camera.f_far_plane_depth
                + frame.depth * (camera.f_near_plane_depth - camera.f_far_plane_depth),
        );
        context.prepare_resources(
            device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            },
        );
        taa.prepare_resources(device, &mut encoder, &context, ADAPTIVE, 0);
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: previous_depth.as_ref().unwrap_or(&current_depth),
            curr_camera: Some(&camera),
            prev_camera: Some(&camera),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &current_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        let texel = read_rgba16f(device, queue, taa.get_accumulated_frame_srv(false, 0))
            [(centre[1] * SIZE[0] + centre[0]) as usize];
        out.push([texel[0] / (1. + texel[0]), texel[3]]);
        previous_depth = Some(current_depth);
    }
    out
}

/// #972. Defect: a whole disocclusion replaces a pixel's history with the
/// frame's one sample but leaves its confidence as it was, so the next
/// frames keep up to 0.887 of that sample where a pixel with no history
/// keeps a half, and the uncovered surface converges as slowly as settled
/// history changes. Oracle, by hand from the confidence ramp (T-26: from a
/// reset's 0.5 the weight history keeps is k / (k + 1), an equal-weight
/// mean): the frame that uncovers a surface stores confidence 0.5, a reset
/// pixel's, and k frames later the resolve is the mean of the k + 1 samples
/// since, in the blend space x / (1 + x), with confidence (k + 1) / (k + 2).
/// Ten frames of an occluder (normalized depth 0.9) build confidence 10/11,
/// above the 0.88 a pixel at full strength keeps; then a surface at 0.2
/// shows 0.2, and its centre pixel 0.3, 0.4, 0.5 and 0.6 in the four frames
/// after: means 0.25, 0.3, 0.35 and 0.4, each within the box (0.42 of the
/// way from 0.2 to the frame's sample). Keeping the old confidence gives
/// 0.211 for the first. Each store rounds to half precision, a step of at
/// most 0.0005 here.
#[test]
fn taa_adaptive_a_whole_disocclusion_restarts_the_running_mean() {
    let Some((device, queue)) = device() else {
        return;
    };
    let frame = |screen, centre, depth| ConfidenceFrame {
        screen,
        centre,
        depth,
    };
    let mut frames = vec![frame(0.7, 0.7, 0.9); 10];
    frames.push(frame(0.2, 0.2, 0.2));
    frames.extend([0.3, 0.4, 0.5, 0.6].map(|centre| frame(0.2, centre, 0.2)));
    for reversed in [false, true] {
        let resolved = confidence_sequence(&device, &queue, reversed, &frames);
        let [covered, confidence] = resolved[9];
        assert!(
            (covered - 0.7).abs() < 0.002 && (confidence - 10. / 11.).abs() < 0.002,
            "reversed={reversed}: before the disocclusion {covered} at confidence {confidence}"
        );
        let mut sum = 0.;
        for (k, &[value, confidence]) in resolved[10..].iter().enumerate() {
            sum += frames[10 + k].centre;
            let mean = sum / (k + 1) as f32;
            let expected = (k + 1) as f32 / (k + 2) as f32;
            assert!(
                (value - mean).abs() < 0.003,
                "reversed={reversed}: {k} frames after the disocclusion the resolve is {value}, not the mean {mean} of the samples since"
            );
            assert!(
                (confidence - expected).abs() < 0.002,
                "reversed={reversed}: {k} frames after the disocclusion the confidence is {confidence}, not {expected}"
            );
        }
    }
}

/// #972. Defect: a partial disocclusion scaling the history a pixel keeps
/// twice (once in the history's colour, once in its weight), or not
/// counting in its confidence. Oracle, by hand: disocclusion is the share
/// of history rejected (T-18), and the confidence stored is 1 / (2 - the
/// weight kept) (T-26). Three frames after a reset the confidence is 3/4.
/// The depth then steps by 0.0005 of the normalized range, half the depth
/// threshold, where the threshold's smoothstep is a half by symmetry: the
/// pixel keeps 3/4 x 1/2 = 3/8 of its history (0.2 under a sample of 0.4:
/// 0.325) and stores 1 / (2 - 3/8) = 8/13, which is what the next frame,
/// its depth unchanged, keeps (0.325 under a sample of 0.6: 0.431). Scaled
/// twice the first frame keeps 3/16 (0.3625); uncounted, the next keeps 4/5
/// (0.38).
#[test]
fn taa_adaptive_a_partial_disocclusion_scales_the_history_kept_once() {
    let Some((device, queue)) = device() else {
        return;
    };
    let frame = |centre, depth| ConfidenceFrame {
        screen: 0.2,
        centre,
        depth,
    };
    let frames = [
        frame(0.2, 0.5),
        frame(0.2, 0.5),
        frame(0.2, 0.5),
        frame(0.4, 0.5005),
        frame(0.6, 0.5005),
    ];
    for reversed in [false, true] {
        let resolved = confidence_sequence(&device, &queue, reversed, &frames);
        let expected = [
            [0.2, 0.75],
            [0.4 - 0.375 * 0.2, 8. / 13.],
            [0.6 - 8. / 13. * 0.275, 13. / 18.],
        ];
        for (index, (&[value, confidence], [expected_value, expected_confidence])) in
            (2..).zip(resolved[2..].iter().zip(expected))
        {
            assert!(
                (value - expected_value).abs() < 0.003
                    && (confidence - expected_confidence).abs() < 0.003,
                "reversed={reversed}, frame {index}: {value} at confidence {confidence}, not {expected_value} at {expected_confidence}"
            );
        }
    }
}

const FULL_MODERN_TAA: temporal_anti_aliasing::FeatureFlags = temporal_anti_aliasing::FeatureFlags(
    temporal_anti_aliasing::FeatureFlags::GAUSSIAN_WEIGHTING.0
        | temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER.0
        | temporal_anti_aliasing::FeatureFlags::YCOCG_COLOR_SPACE.0
        | temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY.0,
);

/// Independent mathematical verification (#1023): signed X/Y analytic linear
/// ramp reconstruction.
/// Feeds f(x, y) = c + a*x + b*y (in SDR blend space s / (1 - s)) shifted in
/// +y-down pixel space by J_px = (f2Jitter.x * 0.5 * W, -f2Jitter.y * 0.5 * H),
/// so texel (x, y) stores f(x - J_px.x, y - J_px.y). With
/// TemporalStabilityFactor = 0 and CameraMotion = 1 (Alpha = 0), the resolve
/// outputs the reconstructed current pixel directly. Verifies that:
/// 1) On both X and Y axes, for positive and negative jitter phases, the
///    reconstructed pixel moves strictly toward the true unjittered f(x, y)
///    compared to the jittered center texel (inverting either X or Y jitter
///    sign moves away from truth and fails immediately).
/// 2) The reconstructed value matches the analytic 2D Blackman-Harris (r = 1)
///    weighted average within binary16 store rounding.
#[test]
fn taa_jitter_reconstruction_recovers_signed_linear_ramp_both_axes() {
    let Some((device, queue)) = device() else {
        return;
    };
    let sdr = |v: f32| v / (1. + v);
    let hdr = |s: f32| s / (1. - s);
    let bh = |dist: f32| -> f32 {
        if dist >= 1.0 {
            return 0.0;
        }
        let x = 1.0 - dist;
        (0.35875 - 0.48829 * (std::f32::consts::PI * x).cos()
            + 0.14128 * (2.0 * std::f32::consts::PI * x).cos()
            - 0.01168 * (3.0 * std::f32::consts::PI * x).cos())
        .clamp(0.0, 1.0)
    };
    let cases: [(&str, f32, f32, [f32; 2]); 6] = [
        ("X ramp, +jitter", 0.01, 0.0, [0.42, 0.0]),
        ("X ramp, -jitter", 0.01, 0.0, [-0.42, 0.0]),
        ("Y ramp, +jitter", 0.0, 0.01, [0.0, 0.42]),
        ("Y ramp, -jitter", 0.0, 0.01, [0.0, -0.42]),
        ("XY ramp, (+,+)", 0.008, 0.008, [0.375, 0.35]),
        ("XY ramp, (-,+)", 0.008, -0.008, [-0.375, 0.35]),
    ];
    let (cx, cy) = (SIZE[0] / 2, SIZE[1] / 2);
    for (name, ax, by, jitter_px) in cases {
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut taa = TemporalAntiAliasing::new(&device);
        let base_c = 0.25f32;
        let eval_sdr = |x: f32, y: f32| base_c + ax * (x - cx as f32) + by * (y - cy as f32);
        let motion = texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
        );
        let mut prev_cam = jittered_camera(true, 0, [0.; 2], 0.);
        let mut prev_depth = None;
        for index in 0..2u32 {
            let j = if index == 0 { [0., 0.] } else { jitter_px };
            let curr = jittered_camera(true, index, j, 0.);
            let colour: Vec<f32> = (0..SIZE[1])
                .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
                .flat_map(|(x, y)| {
                    let s = eval_sdr(x as f32 - j[0], y as f32 - j[1]).clamp(0.02, 0.85);
                    let v = hdr(s);
                    [v, v, v, 1.0]
                })
                .collect();
            let color = texels(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&colour),
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            let current_depth = depth(
                &device,
                &mut encoder,
                curr.m_proj[10] + curr.m_proj[14] / 2.0,
            );
            context.prepare_resources(
                &device,
                &FrameDesc {
                    index,
                    width: SIZE[0],
                    height: SIZE[1],
                    output_width: SIZE[0],
                    output_height: SIZE[1],
                },
                post_fx_context::FeatureFlags::REVERSED_DEPTH,
            );
            taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: &current_depth,
                prev_depth_buffer_srv: prev_depth.as_ref().unwrap_or(&current_depth),
                curr_camera: Some(&curr),
                prev_camera: Some(&prev_cam),
                camera_attribs_cb: None,
                pass_timestamps: None,
            });
            taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                post_fx_context: &mut context,
                color_buffer_srv: &color,
                depth_buffer_srv: &current_depth,
                motion_vectors_srv: &motion,
                responsive_masks: &[],
                taa_attribs: &TemporalAntiAliasingAttribs {
                    // Force Alpha = 0 on frame 1 so the output is the exact
                    // jitter-reconstructed current sample.
                    temporal_stability_factor: 0.0,
                    camera_motion: u32::from(index == 1),
                    ..Default::default()
                },
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
            queue.submit([encoder.finish()]);
            if index == 1 {
                let frame = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
                let out_sdr = sdr(frame[(cy * SIZE[0] + cx) as usize][0]);
                let truth_sdr = eval_sdr(cx as f32, cy as f32);
                let raw_center_sdr = eval_sdr(cx as f32 - j[0], cy as f32 - j[1]);
                // Analytic Blackman-Harris r = 1.0 expected value.
                let mut sum_v = 0.0f32;
                let mut sum_w = 0.0f32;
                for ox in -1..=1 {
                    for oy in -1..=1 {
                        let dx = ox as f32 - j[0];
                        let dy = oy as f32 - j[1];
                        let w = bh(dx.hypot(dy));
                        sum_v += w * eval_sdr(cx as f32 + dx, cy as f32 + dy);
                        sum_w += w;
                    }
                }
                let expected_sdr = sum_v / sum_w;
                let raw_err = (raw_center_sdr - truth_sdr).abs();
                let recon_err = (out_sdr - truth_sdr).abs();
                let kernel_err = (out_sdr - expected_sdr).abs();
                eprintln!(
                    "ramp {name}: truth={truth_sdr:.5}, raw_center={raw_center_sdr:.5} (err={raw_err:.5}), \
                     recon={out_sdr:.5} (err={recon_err:.5}), expected={expected_sdr:.5} (diff={kernel_err:.6})"
                );
                assert!(
                    kernel_err < 1.5e-3,
                    "{name}: reconstructed {out_sdr} differs from analytic Blackman-Harris {expected_sdr} by {kernel_err}"
                );
                assert!(
                    recon_err < raw_err * 0.80,
                    "{name}: reconstructed error {recon_err} did not beat raw jittered error {raw_err} (check jitter sign!)"
                );
            }
            prev_cam = curr;
            prev_depth = Some(current_depth);
        }
    }
}

/// Independent mathematical verification (#1023): Nyquist (30 Hz) temporal
/// oscillation suppression and analytic coverage convergence on a tilted
/// sub-pixel edge over 3 Halton(2, 3) cycles (48 frames).
#[test]
fn taa_subpixel_edge_nyquist_suppression_and_coverage_convergence() {
    let Some((device, queue)) = device() else {
        return;
    };
    let sdr = |v: f32| v / (1. + v);
    let hdr = |s: f32| s / (1. - s);
    let (low, high) = (0.05f32, 0.50f32);
    // Tilted edge: x - 0.25 * y < 26.3
    let inside = |x: f32, y: f32| x - 0.25 * y < 26.3;
    // Analytic 16x16 supersampled reference coverage in SDR blend space, plus
    // single unjittered center sample.
    let mut edge_pixels = Vec::new();
    let mut truth_sdr = vec![0.0f32; (SIZE[0] * SIZE[1]) as usize];
    let mut single_sdr = vec![0.0f32; (SIZE[0] * SIZE[1]) as usize];
    for y in 4..SIZE[1] - 4 {
        for x in 4..SIZE[0] - 4 {
            let mut hits = 0u32;
            for sy in 0..16 {
                for sx in 0..16 {
                    let px = x as f32 + (sx as f32 + 0.5) / 16.0;
                    let py = y as f32 + (sy as f32 + 0.5) / 16.0;
                    if inside(px, py) {
                        hits += 1;
                    }
                }
            }
            let cov = hits as f32 / 256.0;
            let idx = (y * SIZE[0] + x) as usize;
            truth_sdr[idx] = sdr(low) + cov * (sdr(high) - sdr(low));
            single_sdr[idx] = if inside(x as f32 + 0.5, y as f32 + 0.5) {
                sdr(high)
            } else {
                sdr(low)
            };
            if hits > 0 && hits < 256 {
                edge_pixels.push(idx);
            }
        }
    }
    assert!(!edge_pixels.is_empty());

    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
    );
    let mut prev_cam = jittered_camera(true, 0, [0.; 2], 0.);
    let mut prev_depth = None;
    let total_frames = 48u32; // 3 full 16-phase Halton cycles
    let mut history_taa: Vec<Vec<f32>> = vec![Vec::new(); edge_pixels.len()];
    let mut history_raw: Vec<Vec<f32>> = vec![Vec::new(); edge_pixels.len()];
    for index in 0..total_frames {
        let j = if index == 0 {
            [0.0, 0.0]
        } else {
            [halton(2, index % 16 + 1), halton(3, index % 16 + 1)]
        };
        let curr = jittered_camera(true, index, j, 0.);
        let mut colour = Vec::with_capacity((SIZE[0] * SIZE[1] * 4) as usize);
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let v = if inside(x as f32 + 0.5 - j[0], y as f32 + 0.5 - j[1]) {
                    high
                } else {
                    low
                };
                colour.extend_from_slice(&[v, v, v, 1.0]);
            }
        }
        let color = texels(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&colour),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(
            &device,
            &mut encoder,
            curr.m_proj[10] + curr.m_proj[14] / 2.0,
        );
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: prev_depth.as_ref().unwrap_or(&current_depth),
            curr_camera: Some(&curr),
            prev_camera: Some(&prev_cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &current_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
        if index >= 16 {
            for (slot, &px_idx) in edge_pixels.iter().enumerate() {
                history_taa[slot].push(sdr(out[px_idx][0]));
                history_raw[slot].push(sdr(colour[px_idx * 4]));
            }
        }
        prev_cam = curr;
        prev_depth = Some(current_depth);
    }

    // Coverage RMSE on final frame (linear space, matching scenario harness).
    let last = history_taa[0].len() - 1;
    let taa_rmse = (edge_pixels
        .iter()
        .enumerate()
        .map(|(slot, &px_idx)| (hdr(history_taa[slot][last]) - hdr(truth_sdr[px_idx])).powi(2))
        .sum::<f32>()
        / edge_pixels.len() as f32)
        .sqrt();
    let single_rmse = (edge_pixels
        .iter()
        .map(|&px_idx| (hdr(single_sdr[px_idx]) - hdr(truth_sdr[px_idx])).powi(2))
        .sum::<f32>()
        / edge_pixels.len() as f32)
        .sqrt();

    // Nyquist (30 Hz) temporal oscillation amplitude and max adjacent-frame delta.
    let spectral_stats = |series: &[Vec<f32>]| -> (f32, f32, f32) {
        let mut max_nyquist = 0.0f32;
        let mut max_delta = 0.0f32;
        let mut mean_std = 0.0f32;
        for s in series {
            let n = s.len() as f32;
            let nyq = s
                .iter()
                .enumerate()
                .map(|(t, &v)| if t % 2 == 0 { v } else { -v })
                .sum::<f32>()
                .abs()
                / n;
            max_nyquist = max_nyquist.max(nyq);
            for w in s.windows(2) {
                max_delta = max_delta.max((w[1] - w[0]).abs());
            }
            let mean = s.iter().sum::<f32>() / n;
            let std = (s.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / n).sqrt();
            mean_std += std;
        }
        (max_nyquist, max_delta, mean_std / series.len() as f32)
    };
    let (taa_nyq, taa_delta, taa_std) = spectral_stats(&history_taa);
    let (raw_nyq, raw_delta, raw_std) = spectral_stats(&history_raw);
    let ratio = single_rmse / taa_rmse;
    eprintln!(
        "subpixel edge ({} px): RMSE {taa_rmse:.5} vs single {single_rmse:.5} ({ratio:.2}x below); \
         Nyquist amp {taa_nyq:.5} (raw {raw_nyq:.5}), max_delta {taa_delta:.5} (raw {raw_delta:.5}), \
         mean_std {taa_std:.5} (raw {raw_std:.5})",
        edge_pixels.len()
    );
    assert!(
        ratio >= 4.0,
        "analytic coverage RMSE ratio {ratio:.2}x did not beat sqrt(16) = 4.0"
    );
    assert!(
        taa_nyq < raw_nyq * 0.15 && taa_nyq < 0.015,
        "Nyquist 30 Hz oscillation {taa_nyq} not strongly suppressed vs raw {raw_nyq}"
    );
    assert!(
        taa_delta < raw_delta * 0.10 && taa_delta < 0.025,
        "max adjacent-frame delta {taa_delta} too large vs raw {raw_delta}"
    );
}

/// Independent mathematical verification (#1023):
///
/// 1. Thin HDR emitter impulse (20.0 nit over 0.05 nit) under YCoCg, Gaussian
///    weighting, and jitter reconstruction: finite, non-negative, bounded
///    within neighborhood gamut (no SDRToHDR pole overflow or NaN), with
///    positive conserved 3x3 energy.
/// 2. Flat-chroma greyscale high-contrast HDR edge in YCoCg: kMinBoxHalfWidth
///    prevents flat-chroma collapse from causing chroma drift or negative RGB.
#[test]
fn taa_ycocg_hdr_impulse_energy_and_flat_chroma_stability() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
    );
    let (ix, iy) = (20u32, 24u32); // 1-pixel HDR emitter
    let bg = 0.05f32;
    let emitter = 20.0f32;
    let edge_high = 4.0f32;
    let mut prev_cam = jittered_camera(true, 0, [0.; 2], 0.);
    let mut prev_depth = None;
    let mut settled_edge = Vec::new();
    for index in 0..48u32 {
        let j = if index == 0 {
            [0.0, 0.0]
        } else {
            [halton(2, index % 16 + 1), halton(3, index % 16 + 1)]
        };
        let curr = jittered_camera(true, index, j, 0.);
        let mut colour = Vec::with_capacity((SIZE[0] * SIZE[1] * 4) as usize);
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let rgb = if x == ix && y == iy {
                    // Saturated warm HDR emitter to stress YCoCg gamut bounds.
                    [emitter, 0.5 * emitter, 0.1 * emitter]
                } else if (x as f32 + 0.5 - j[0]) > 42.35 {
                    // Flat-chroma greyscale high-contrast HDR edge (Co = Cg = 0).
                    [edge_high, edge_high, edge_high]
                } else {
                    [bg, bg, bg]
                };
                colour.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 1.0]);
            }
        }
        let color = texels(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&colour),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(
            &device,
            &mut encoder,
            curr.m_proj[10] + curr.m_proj[14] / 2.0,
        );
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: prev_depth.as_ref().unwrap_or(&current_depth),
            curr_camera: Some(&curr),
            prev_camera: Some(&prev_cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &current_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
        // Every pixel must stay finite, non-negative, and bounded by emitter peak.
        for (p_idx, px) in out.iter().enumerate() {
            for (c, &v) in px[..3].iter().enumerate() {
                assert!(
                    v.is_finite() && v >= 0.0 && v <= emitter + 0.1,
                    "frame {index}, pixel {p_idx}, ch {c}: out-of-range value {v}"
                );
            }
        }
        // Check 3x3 integrated energy around the thin HDR emitter (both linear
        // HDR survival and tonemapped SDR energy conservation).
        let bg_sdr = bg / (1.0 + bg);
        let impulse_sdr_excess = emitter / (1.0 + emitter) - bg_sdr;
        let mut energy_r = 0.0f32;
        let mut energy_sdr_excess = 0.0f32;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let p = out[((iy as i32 + dy) as u32 * SIZE[0] + (ix as i32 + dx) as u32) as usize];
                energy_r += p[0];
                energy_sdr_excess += p[0] / (1.0 + p[0]) - bg_sdr;
            }
        }
        assert!(
            energy_r > 2.0 && energy_r <= emitter * 9.0,
            "frame {index}: thin HDR emitter 3x3 red energy {energy_r} collapsed or blew up"
        );
        assert!(
            energy_sdr_excess > impulse_sdr_excess * 0.65
                && energy_sdr_excess < impulse_sdr_excess * 1.5,
            "frame {index}: thin HDR emitter SDR 3x3 energy excess {energy_sdr_excess} vs single impulse {impulse_sdr_excess}"
        );
        // Check flat-chroma greyscale edge stays strictly neutral (Co = Cg = 0).
        let edge_px = out[(24 * SIZE[0] + 42) as usize];
        let chroma_err = (edge_px[0] - edge_px[1])
            .abs()
            .max((edge_px[1] - edge_px[2]).abs());
        assert!(
            chroma_err < 2e-3 * edge_px[0].max(1.0),
            "frame {index}: flat-chroma greyscale edge drifted into chroma: {edge_px:?}"
        );
        if index >= 16 {
            let s = edge_px[0] / (1.0 + edge_px[0]);
            settled_edge.push(s);
        }
        prev_cam = curr;
        prev_depth = Some(current_depth);
    }
    let mean = settled_edge.iter().sum::<f32>() / settled_edge.len() as f32;
    let std = (settled_edge
        .iter()
        .map(|&v| (v - mean).powi(2))
        .sum::<f32>()
        / settled_edge.len() as f32)
        .sqrt();
    eprintln!("flat-chroma HDR edge (0.05..4.0) settled SDR mean={mean:.4}, std_dev={std:.5}");
    assert!(
        std < 0.015,
        "flat-chroma YCoCg edge temporal std_dev {std} too noisy"
    );
}

/// Independent mathematical verification:
///
/// 1. A stationary sub-pixel sky sliver hitting only the centre texel of a
///    far-surface silhouette (all 8 neighbours remain on the surface, so
///    `current_max > 0`) must NOT trigger categorical sky disocclusion: the
///    comment on `AdaptiveDisocclusion` requires the whole 3x3 neighbourhood
///    (`current_max == 0 && history_min > 0`). With the centre-only check
///    (`depths.Center == 0`), a single jittered sky texel wiped 100% of
///    history and armed a 12-frame hold.
///    Oracle: on the sliver frame, history keeps Filament's resting weight
///    (`alpha = 1 - 0.12 * 0.3 = 0.964`) so SDR radiance drops by at most
///    `1 - 0.964 = 3.6%` of the step (plus Blackman-Harris reconstruction
///    blend with the surrounding surface).
/// 2. When the ENTIRE 3x3 turns to sky (`current_max == 0 && history_min > 0`),
///    categorical disocclusion still fires at 1.0 and resolves to the sky
///    colour on that frame within binary16 rounding (`< 0.002`).
#[test]
fn taa_adaptive_subpixel_sky_sliver_at_rest_does_not_disocclude() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (cx, cy) = (SIZE[0] / 2, SIZE[1] / 2);
    let centre_idx = (cy * SIZE[0] + cx) as usize;
    let surface_val = 0.8f32;
    let sky_val = 0.05f32;
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
    );
    let mut surface_rgba = Vec::with_capacity((SIZE[0] * SIZE[1] * 4) as usize);
    let mut sliver_rgba = Vec::with_capacity((SIZE[0] * SIZE[1] * 4) as usize);
    let mut sky_rgba = Vec::with_capacity((SIZE[0] * SIZE[1] * 4) as usize);
    for idx in 0..(SIZE[0] * SIZE[1]) as usize {
        surface_rgba.extend_from_slice(&[surface_val, surface_val, surface_val, 1.0]);
        let s = if idx == centre_idx {
            sky_val
        } else {
            surface_val
        };
        sliver_rgba.extend_from_slice(&[s, s, s, 1.0]);
        sky_rgba.extend_from_slice(&[sky_val, sky_val, sky_val, 1.0]);
    }
    let surface_color = texels(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&surface_rgba),
    );
    let sliver_color = texels(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&sliver_rgba),
    );
    let sky_color = texels(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&sky_rgba),
    );

    for reversed in [false, true] {
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut taa = TemporalAntiAliasing::new(&device);
        let base_cam = jittered_camera(reversed, 0, [0.; 2], 0.);
        let surf_d = base_cam.m_proj[10] + base_cam.m_proj[14] / FAR_SURFACE_Z;
        let sky_d = base_cam.f_far_plane_depth;

        let mut enc = device.create_command_encoder(&Default::default());
        let surface_depth = depth(&device, &mut enc, surf_d);
        let mut sliver_depths = vec![surf_d; (SIZE[0] * SIZE[1]) as usize];
        sliver_depths[centre_idx] = sky_d;
        let sliver_depth = depth_values(&device, &queue, &mut enc, &sliver_depths);
        let sky_depth = depth(&device, &mut enc, sky_d);
        queue.submit([enc.finish()]);

        let ctx_flags = if reversed {
            post_fx_context::FeatureFlags::REVERSED_DEPTH
        } else {
            post_fx_context::FeatureFlags::NONE
        };
        let mut prev_cam = base_cam;
        let mut prev_is_sliver = false;
        let mut sliver_out = 0.0f32;
        let mut whole_sky_out = 0.0f32;

        // Frames 0..24 settle surface; frame 24 hits a 1-texel sky sliver at
        // centre; frames 25..28 restore surface; frame 29 reveals whole sky.
        for index in 0..30u32 {
            let curr = jittered_camera(reversed, index, [0.; 2], 0.);
            let (col, dep, is_sliver) = match index {
                24 => (&sliver_color, &sliver_depth, true),
                29 => (&sky_color, &sky_depth, false),
                _ => (&surface_color, &surface_depth, false),
            };
            let prev_dep = if index == 0 {
                &surface_depth
            } else if prev_is_sliver {
                &sliver_depth
            } else {
                &surface_depth
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            context.prepare_resources(
                &device,
                &FrameDesc {
                    index,
                    width: SIZE[0],
                    height: SIZE[1],
                    output_width: SIZE[0],
                    output_height: SIZE[1],
                },
                ctx_flags,
            );
            taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: dep,
                prev_depth_buffer_srv: prev_dep,
                curr_camera: Some(&curr),
                prev_camera: Some(&prev_cam),
                camera_attribs_cb: None,
                pass_timestamps: None,
            });
            taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                post_fx_context: &mut context,
                color_buffer_srv: col,
                depth_buffer_srv: dep,
                motion_vectors_srv: &motion,
                responsive_masks: &[],
                taa_attribs: &TemporalAntiAliasingAttribs {
                    temporal_stability_factor: 0.88,
                    ..Default::default()
                },
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
            queue.submit([encoder.finish()]);
            if index == 24 {
                let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
                sliver_out = out[centre_idx][0];
            } else if index == 29 {
                let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
                whole_sky_out = out[centre_idx][0];
            }
            prev_cam = curr;
            prev_is_sliver = is_sliver;
        }

        // Closed-form SDR check on the 1-texel sky sliver frame:
        // Without disocclusion, alpha = 1 - 0.12 * 0.3 = 0.964, so even if
        // current reconstruction were pure sky (0.05), SDR retains at least
        // 96.4% of (sdr(0.8) - sdr(0.05)). A false disocclusion drops to 0%.
        let sdr = |v: f32| v / (1.0 + v);
        let retained = (sdr(sliver_out) - sdr(sky_val)) / (sdr(surface_val) - sdr(sky_val));
        assert!(
            retained >= 0.95,
            "reversed={reversed}: 1-texel stationary sky sliver triggered disocclusion \
             (out={sliver_out}, retained={retained:.4} < 0.95)"
        );
        // Whole-3x3 sky reveal still disoccludes immediately in 1 frame.
        assert!(
            (whole_sky_out - sky_val).abs() < 0.002,
            "reversed={reversed}: whole-3x3 sky reveal failed to disocclude \
             (out={whole_sky_out}, expected {sky_val})"
        );
    }
}

/// Independent mathematical verification:
///
/// 1. When a stationary sub-pixel HDR emitter (5.6 nit over 0.09 nit wall)
///    misses the entire 3x3 neighbourhood on a single Halton phase at rest
///    (`hold == 0`), two-frame confirmation suppresses the 0.50 outer-hull
///    clamp and applies Filament's `TAA_ADAPTIVE_BOX_STRENGTH = 0.10` once
///    (not twice).
///    Closed-form oracle in `HDRToSDR` space (`v / (1 + v)`):
///    `history_clamped = mix(H, C, 0.10) = C + 0.90 * (H - C)`
///    `out_sdr = mix(C, history_clamped, 0.964) = C + 0.8676 * (H - C)`
///    So retained SDR fraction is `0.8676` (vs `0.4338` with zero-hysteresis
///    hull clamp and `0.7808` with double-applied `box_strength`).
/// 2. When the emitter genuinely departs at identical depth for 12 consecutive
///    frames (`HOLD = 12`), confirmation engages from the second frame onward
///    (`0.8676 * 0.4338^11 ≈ 7.8e-5` residual) and clears within `< 0.001`.
#[test]
fn taa_adaptive_single_frame_subpixel_miss_keeps_filament_box_and_departure_clears() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (cx, cy) = (SIZE[0] / 2, SIZE[1] / 2);
    let centre_idx = (cy * SIZE[0] + cx) as usize;
    let emitter_val = 5.6f32;
    let wall_val = 0.09f32;
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&[0f32, 0., 0., 1.]),
    );
    let emitter_color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[emitter_val, emitter_val, emitter_val, 1.0]),
    );
    let wall_color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[wall_val, wall_val, wall_val, 1.0]),
    );
    let base_cam = jittered_camera(true, 0, [0.; 2], 0.);
    let mut enc = device.create_command_encoder(&Default::default());
    let const_depth = depth(
        &device,
        &mut enc,
        base_cam.m_proj[10] + base_cam.m_proj[14] / 2.0,
    );
    queue.submit([enc.finish()]);

    let mut prev_cam = base_cam;
    let mut single_miss_out = 0.0f32;
    let mut departure_out = 0.0f32;
    // Frames 0..32: settle emitter (5.6);
    // Frame 32: 1-frame full-3x3 miss (0.09);
    // Frames 33..48: emitter returns (5.6);
    // Frames 48..60: permanent departure (0.09) for 12 frames (HOLD).
    for index in 0..60u32 {
        let curr = jittered_camera(true, index, [0.; 2], 0.);
        let col = if index == 32 || index >= 48 {
            &wall_color
        } else {
            &emitter_color
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &const_depth,
            prev_depth_buffer_srv: &const_depth,
            curr_camera: Some(&curr),
            prev_camera: Some(&prev_cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: col,
            depth_buffer_srv: &const_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        if index == 32 {
            let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
            single_miss_out = out[centre_idx][0];
        } else if index == 59 {
            let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
            departure_out = out[centre_idx][0];
        }
        prev_cam = curr;
    }

    let sdr = |v: f32| v / (1.0 + v);
    let retained = (sdr(single_miss_out) - sdr(wall_val)) / (sdr(emitter_val) - sdr(wall_val));
    let expected = 0.964 * 0.90; // alpha = 1 - 0.12 * 0.3, single Filament box_strength = 0.10
    assert!(
        (retained - expected).abs() < 0.015,
        "1-frame miss retained SDR fraction {retained:.4} (out={single_miss_out:.3}) \
         differs from exact single-box Filament retention {expected:.4}"
    );
    assert!(
        (departure_out - wall_val).abs() < 0.001,
        "12-frame identical-depth departure left residual {:.6} (out={departure_out:.6} vs {wall_val})",
        (departure_out - wall_val).abs()
    );
}

/// Helper: upload row-major texels at an arbitrary extent `[width, height]`.
fn texels_sized(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    data: &[u8],
) -> wgpu::TextureView {
    use wgpu::util::DeviceExt;
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            data,
        )
        .create_view(&Default::default())
}

/// Helper: create a cleared Depth32Float buffer at an arbitrary extent `[width, height]`.
fn depth_sized(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    size: [u32; 2],
    clear_depth: f32,
) -> wgpu::TextureView {
    let view = device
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
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear_depth),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    view
}

/// Helper: read back an RGBA16F texture of arbitrary extent `[width, height]`.
fn read_rgba16f_sized(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    size: [u32; 2],
) -> Vec<[f32; 4]> {
    let row_bytes = size[0] * 8;
    let padded_row =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(padded_row) * u64::from(size[1]),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        view.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();
    let half_to_f32 = |h: u16| {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((h >> 10) & 0x1f);
        let mantissa = f32::from(h & 0x3ff);
        if exponent == 0 {
            sign * mantissa * 2f32.powi(-24)
        } else if exponent == 0x1f {
            if mantissa == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        } else {
            sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
        }
    };
    let mapped = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((size[0] * size[1]) as usize);
    for row in mapped.chunks_exact(padded_row as usize) {
        for px in row[..row_bytes as usize].chunks_exact(8) {
            let mut rgba = [0.0f32; 4];
            for (c, bytes) in px.chunks_exact(2).enumerate() {
                rgba[c] = half_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            }
            out.push(rgba);
        }
    }
    drop(mapped);
    buffer.unmap();
    out
}

/// Helper: jittered reversed-Z camera at an arbitrary extent `[width, height]`.
fn camera_sized(size: [u32; 2], index: u32, jitter_px: [f32; 2]) -> CameraAttribs {
    let far = 100.0f32;
    let near = 0.1f32;
    let aspect = size[0] as f32 / size[1] as f32;
    let y = 1.0 / (0.5f32).tan();
    let m22 = near / (near - far);
    let m32 = -far * near / (near - far);
    let j = [
        2.0 * jitter_px[0] / size[0] as f32,
        -2.0 * jitter_px[1] / size[1] as f32,
    ];
    let proj = [
        y / aspect,
        0.,
        0.,
        0.,
        0.,
        y,
        0.,
        0.,
        j[0],
        j[1],
        m22,
        1.,
        0.,
        0.,
        m32,
        0.,
    ];
    let proj_inv = [
        aspect / y,
        0.,
        0.,
        0.,
        0.,
        1. / y,
        0.,
        0.,
        0.,
        0.,
        0.,
        1. / m32,
        -j[0] * aspect / y,
        -j[1] / y,
        1.,
        -m22 / m32,
    ];
    let ident = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let mut c = CameraAttribs {
        f4_viewport_size: [
            size[0] as f32,
            size[1] as f32,
            1.0 / size[0] as f32,
            1.0 / size[1] as f32,
        ],
        ui_frame_index: index,
        f2_jitter: j,
        m_view: ident,
        m_proj: proj,
        m_view_proj: proj,
        m_view_inv: ident,
        m_proj_inv: proj_inv,
        m_view_proj_inv: proj_inv,
        ..Default::default()
    };
    c.set_clip_planes(far, near);
    c
}

/// Mathematical boundary test (#1030): at an odd, non-multiple-of-8 resolution
/// (37x29), every pixel — including tile-seam coordinates (7, 8, 15, 16, 23, 24)
/// and all four screen edges/corners — matches the exact closed-form clamped
/// 3x3 Blackman-Harris reconstruction of a jittered linear ramp with zero seam
/// discontinuities.
#[test]
fn taa_odd_resolution_and_tile_borders_match_analytic_reconstruction() {
    let Some((device, queue)) = device() else {
        return;
    };
    let size = [37u32, 29u32];
    let sdr = |v: f32| v / (1.0 + v);
    let hdr = |s: f32| s / (1.0 - s);
    let bh = |r: f32| -> f32 {
        if r >= 1.0 {
            return 0.0;
        }
        let x = 1.0 - r;
        (0.35875 - 0.48829 * (std::f32::consts::PI * x).cos()
            + 0.14128 * (2.0 * std::f32::consts::PI * x).cos()
            - 0.01168 * (3.0 * std::f32::consts::PI * x).cos())
        .clamp(0.0, 1.0)
    };
    let eval_sdr = |x: f32, y: f32| (0.15 + 0.011 * x + 0.013 * y).clamp(0.05, 0.85);
    let jitter = [0.31f32, -0.27f32];

    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let motion_data: Vec<f32> = [0.0f32, 0.0, 0.0, 1.0]
        .into_iter()
        .cycle()
        .take((size[0] * size[1] * 4) as usize)
        .collect();
    let motion = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&motion_data),
    );

    let mut prev_cam = camera_sized(size, 0, [0.0, 0.0]);
    let mut prev_depth = None;
    for index in 0..2u32 {
        let j = if index == 0 { [0.0, 0.0] } else { jitter };
        let curr = camera_sized(size, index, j);
        let mut color_f = Vec::with_capacity((size[0] * size[1] * 4) as usize);
        for y in 0..size[1] {
            for x in 0..size[0] {
                let s = eval_sdr(x as f32 - j[0], y as f32 - j[1]);
                let h = hdr(s);
                color_f.extend_from_slice(&[h, h, h, 1.0]);
            }
        }
        let color = texels_sized(
            &device,
            &queue,
            size,
            wgpu::TextureFormat::Rgba16Float,
            &half(&color_f),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let curr_depth = depth_sized(
            &device,
            &mut encoder,
            size,
            curr.m_proj[10] + curr.m_proj[14] / 2.0,
        );
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: size[0],
                height: size[1],
                output_width: size[0],
                output_height: size[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &curr_depth,
            prev_depth_buffer_srv: prev_depth.as_ref().unwrap_or(&curr_depth),
            curr_camera: Some(&curr),
            prev_camera: Some(&prev_cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &color,
            depth_buffer_srv: &curr_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.0,
                camera_motion: u32::from(index == 1),
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        if index == 1 {
            let out = read_rgba16f_sized(
                &device,
                &queue,
                taa.get_accumulated_frame_srv(false, 0),
                size,
            );
            let mut max_err = 0.0f32;
            let mut worst = (0u32, 0u32);
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let mut sum_v = 0.0f32;
                    let mut sum_w = 0.0f32;
                    for oy in -1i32..=1 {
                        for ox in -1i32..=1 {
                            let sx = (x as i32 + ox).clamp(0, size[0] as i32 - 1);
                            let sy = (y as i32 + oy).clamp(0, size[1] as i32 - 1);
                            let dx = ox as f32 - j[0];
                            let dy = oy as f32 - j[1];
                            let w = bh(dx.hypot(dy));
                            sum_v += w * eval_sdr(sx as f32 - j[0], sy as f32 - j[1]);
                            sum_w += w;
                        }
                    }
                    let expected_sdr = sum_v / sum_w;
                    let got_sdr = sdr(out[(y * size[0] + x) as usize][0]);
                    let err = (got_sdr - expected_sdr).abs();
                    if err > max_err {
                        max_err = err;
                        worst = (x, y);
                    }
                }
            }
            assert!(
                max_err < 1.5e-3,
                "37x29 odd-extent / tile-border reconstruction max error {max_err:.6} at {worst:?}"
            );
        }
        prev_cam = curr;
        prev_depth = Some(curr_depth);
    }
}

/// Mathematical identity test (#1030): at pixel center (`IsStill` ->
/// `PrevPosition == Position`), the single-load `IsStill` fast path is
/// mathematically identical to Catmull-Rom at `F == (0, 0)` even on a sharp
/// high-contrast 1-pixel impulse where any sub-texel offset would ring.
#[test]
fn taa_is_still_fast_path_matches_catmull_rom_at_pixel_center() {
    let Some((device, queue)) = device() else {
        return;
    };
    let sdr = |v: f32| v / (1.0 + v);
    let hdr = |s: f32| s / (1.0 - s);

    // Sharp alternating stripes + isolated bright impulse at (16, 16) on frame 0;
    // uniform gray on frame 1 with SkipRejection = 1 so the exact blended output
    // depends only on PrevColor fetched at PixelCoord and CurrColor.
    let mut frame0 = vec![0.0f32; (SIZE[0] * SIZE[1] * 4) as usize];
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let idx = ((y * SIZE[0] + x) * 4) as usize;
            let v = if x == 16 && y == 16 {
                12.0
            } else if (x + y) % 2 == 0 {
                0.05
            } else {
                1.5
            };
            frame0[idx..idx + 4].copy_from_slice(&[v, v * 0.5, v * 0.25, 1.0]);
        }
    }
    let curr_val = [0.3f32, 0.2, 0.4];
    let frame1_color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[curr_val[0], curr_val[1], curr_val[2], 1.0]),
    );
    let frame0_color = texels(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&frame0),
    );
    let zero_motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&[0.0f32, 0.0, 0.0, 1.0]),
    );

    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let flags = temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER
        | temporal_anti_aliasing::FeatureFlags::YCOCG_COLOR_SPACE
        | temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY;
    let mut encoder = device.create_command_encoder(&Default::default());
    let const_depth = depth(&device, &mut encoder, 0.5);
    queue.submit([encoder.finish()]);

    for index in 0..2u32 {
        let cam = camera(true, index);
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, flags, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &const_depth,
            prev_depth_buffer_srv: &const_depth,
            curr_camera: Some(&cam),
            prev_camera: Some(&cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: if index == 0 {
                &frame0_color
            } else {
                &frame1_color
            },
            depth_buffer_srv: &const_depth,
            motion_vectors_srv: &zero_motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                skip_rejection: u32::from(index == 1),
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
    }

    // Frame 0 stores (frame0_color, alpha = 0.5). With SkipRejection = 1 and
    // zero motion, Catmull-Rom at pixel center equals frame0[x, y] identically,
    // so frame 1 must equal SDRToHDR(0.5 * HDRToSDR(curr) + 0.5 * HDRToSDR(prev)).
    let out = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
    for &(x, y) in &[
        (0u32, 0u32),
        (15, 16),
        (16, 16),
        (17, 16),
        (SIZE[0] - 1, SIZE[1] - 1),
    ] {
        let px_idx = (y * SIZE[0] + x) as usize;
        for c in 0..3 {
            let prev = frame0[px_idx * 4 + c];
            let expected = hdr(0.5 * sdr(curr_val[c]) + 0.5 * sdr(prev));
            let got = out[px_idx][c];
            let tol = (expected * 2e-3).max(2e-3);
            assert!(
                (got - expected).abs() < tol,
                "IsStill center mismatch at ({x}, {y}) ch {c}: got {got:.5}, expected {expected:.5}"
            );
        }
    }
}

/// Boundary test (#1030): responsive mask 3x3 dilation via hardware
/// `textureGather` across tile boundaries (7|8, 15|16) and opposite corners
/// (0, 0) / (36, 28) at an odd resolution (37x29), combining both Mask0 and Mask1.
#[test]
fn taa_responsive_mask_dilation_across_tile_boundaries_and_odd_extent() {
    let Some((device, queue)) = device() else {
        return;
    };
    let size = [37u32, 29u32];
    let marks0 = [(7u32, 7u32), (16u32, 15u32)];
    let marks1 = [(8u32, 8u32), (0u32, 0u32), (36u32, 28u32)];
    let mut m0_bytes = vec![0u8; (size[0] * size[1]) as usize];
    let mut m1_bytes = vec![0u8; (size[0] * size[1]) as usize];
    for &(mx, my) in &marks0 {
        m0_bytes[(my * size[0] + mx) as usize] = 255;
    }
    for &(mx, my) in &marks1 {
        m1_bytes[(my * size[0] + mx) as usize] = 255;
    }
    let mask0 = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::R8Unorm,
        &m0_bytes,
    );
    let mask1 = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::R8Unorm,
        &m1_bytes,
    );
    let zero_mask = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::R8Unorm,
        &vec![0u8; (size[0] * size[1]) as usize],
    );
    let motion_data: Vec<f32> = [0.0f32, 0.0, 0.0, 1.0]
        .into_iter()
        .cycle()
        .take((size[0] * size[1] * 4) as usize)
        .collect();
    let motion = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&motion_data),
    );
    let fill_color = |v: f32| {
        let vals: Vec<f32> = [v, v, v, 1.0]
            .into_iter()
            .cycle()
            .take((size[0] * size[1] * 4) as usize)
            .collect();
        texels_sized(
            &device,
            &queue,
            size,
            wgpu::TextureFormat::Rgba16Float,
            &half(&vals),
        )
    };
    let dark = fill_color(0.1);
    let bright = fill_color(0.6);

    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let const_depth = depth_sized(&device, &mut encoder, size, 0.5);
    queue.submit([encoder.finish()]);

    // Settle for 20 frames (past the 12-frame initial hold) on `dark`, then step
    // to `bright` on frame 20 with both responsive masks active.
    for index in 0..=20u32 {
        let cam = camera_sized(size, index, [0.0, 0.0]);
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: size[0],
                height: size[1],
                output_width: size[0],
                output_height: size[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &const_depth,
            prev_depth_buffer_srv: &const_depth,
            curr_camera: Some(&cam),
            prev_camera: Some(&cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        let masks: [&wgpu::TextureView; 2] = if index == 20 {
            [&mask0, &mask1]
        } else {
            [&zero_mask, &zero_mask]
        };
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: if index == 20 { &bright } else { &dark },
            depth_buffer_srv: &const_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &masks,
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
    }

    // With stability = 0.88 and flat history 0.1 stepping to 0.6:
    // - Marked pixels (within 3x3 of any mark in Mask0 or Mask1): box_strength = 1.0,
    //   history clamps to 0.6, so output equals 0.6 exactly.
    // - Unmarked resting pixels: hold == 0, single-frame hull_outlier is unconfirmed,
    //   box_strength = 0.10, alpha = 0.964 -> output stays near 0.14.
    let out = read_rgba16f_sized(
        &device,
        &queue,
        taa.get_accumulated_frame_srv(false, 0),
        size,
    );
    let all_marks: Vec<(u32, u32)> = marks0.into_iter().chain(marks1).collect();
    for y in 0..size[1] {
        for x in 0..size[0] {
            let in_3x3 = all_marks
                .iter()
                .any(|&(mx, my)| x.abs_diff(mx) <= 1 && y.abs_diff(my) <= 1);
            let got = out[(y * size[0] + x) as usize][0];
            if in_3x3 {
                assert!(
                    (got - 0.6).abs() < 5e-3,
                    "marked 3x3 pixel ({x}, {y}) did not dilate across boundary: got {got:.4}"
                );
            } else {
                assert!(
                    got < 0.25,
                    "unmarked pixel ({x}, {y}) leaked responsive mask dilation: got {got:.4}"
                );
            }
        }
    }
}

/// Mathematical boundary test (#1030): verifies that `AdaptiveDisocclusion`'s
/// single-load fast path and 4-`textureGather` slow path agree with the exact
/// 3x3 previous-depth contract — rescuing a pixel whose matching depth lies on
/// a 3x3 neighbor while rejecting a genuine depth disocclusion.
#[test]
fn taa_adaptive_disocclusion_fast_path_and_gather_neighbor_rescue() {
    let Some((device, queue)) = device() else {
        return;
    };
    let size = [37u32, 29u32];
    let far_d = 0.2f32;

    // Tiny depth writer writing 0.8 at scissored 1x1 pixels.
    let depth_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("write_near_depth"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                return vec4<f32>(p[i], 0.8, 1.0);
            }
            @fragment fn fs() {}
            "#
            .into(),
        ),
    });
    let depth_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("write_near_depth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &depth_shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &depth_shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let write_depth = |encoder: &mut wgpu::CommandEncoder, near_pixels: &[(u32, u32)]| {
        let view = depth_sized(&device, encoder, size, far_d);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&depth_pipe);
        for &(nx, ny) in near_pixels {
            pass.set_scissor_rect(nx, ny, 1, 1);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        view
    };

    // Rescue pixel (15, 14): frame 0 has near_d at its 3x3 neighbor (16, 15) ONLY
    // (across the 15|16 boundary), while frame 1 has near_d at (15, 14).
    // Disoccluded pixel (28, 14): frame 0 has far_d everywhere in its 3x3, while
    // frame 1 has near_d at (28, 14).
    // Fast-path interior pixel (6, 14): far_d on both frames.
    let rescue = (15u32, 14u32);
    let disoccluded = (28u32, 14u32);
    let interior = (6u32, 14u32);

    let mut enc = device.create_command_encoder(&Default::default());
    let depth_f0 = write_depth(&mut enc, &[(16, 15)]);
    // For disoccluded pixel, fill a 3x3 block of near_d on frame 1 so its own
    // current_min == current_max == near_d (jitter_explainable == 0) AND it
    // has no far_d in its current neighborhood, forcing genuine disocclusion.
    let mut f1_near = vec![rescue];
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            f1_near.push((
                (disoccluded.0 as i32 + dx) as u32,
                (disoccluded.1 as i32 + dy) as u32,
            ));
        }
    }
    let depth_f1 = write_depth(&mut enc, &f1_near);
    queue.submit([enc.finish()]);

    let fill_color = |v: f32| {
        let vals: Vec<f32> = [v, v, v, 1.0]
            .into_iter()
            .cycle()
            .take((size[0] * size[1] * 4) as usize)
            .collect();
        texels_sized(
            &device,
            &queue,
            size,
            wgpu::TextureFormat::Rgba16Float,
            &half(&vals),
        )
    };
    // Invalid depth motion (W = 0) so only camera_expected governs disocclusion.
    let motion_data: Vec<f32> = [0.0f32, 0.0, 0.0, 0.0]
        .into_iter()
        .cycle()
        .take((size[0] * size[1] * 4) as usize)
        .collect();
    let motion = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&motion_data),
    );
    let color0 = fill_color(0.2);
    let color1 = fill_color(0.8);

    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);

    // Run 20 frames on (depth_f0, color0) to settle history past the initial hold,
    // then frame 20 switches to (depth_f1, color1).
    for index in 0..=20u32 {
        let cam = camera_sized(size, index, [0.0, 0.0]);
        let curr_d = if index == 20 { &depth_f1 } else { &depth_f0 };
        let prev_d = &depth_f0;
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: size[0],
                height: size[1],
                output_width: size[0],
                output_height: size[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: curr_d,
            prev_depth_buffer_srv: prev_d,
            curr_camera: Some(&cam),
            prev_camera: Some(&cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: if index == 20 { &color1 } else { &color0 },
            depth_buffer_srv: curr_d,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
    }

    let out = read_rgba16f_sized(
        &device,
        &queue,
        taa.get_accumulated_frame_srv(false, 0),
        size,
    );
    let px = |p: (u32, u32)| out[(p.1 * size[0] + p.0) as usize];

    // Disoccluded pixel: disocclusion == 1.0 -> Alpha == 0 -> confidence resets to 0.5
    // and output equals current color (0.8).
    let d_px = px(disoccluded);
    assert!(
        (d_px[0] - 0.8).abs() < 5e-3 && (d_px[3] - 0.5).abs() < 5e-3,
        "genuinely disoccluded pixel should reset to (0.8, alpha=0.5), got {d_px:?}"
    );

    // Rescue pixel: h0 == far_d (so fast path is skipped), but slow 4-gather path
    // finds near_d at neighbor (16, 15) -> disocclusion == 0 -> retains resting history
    // identically to the fast-path interior pixel!
    let r_px = px(rescue);
    let i_px = px(interior);
    assert!(
        (r_px[0] - i_px[0]).abs() < 5e-3 && (r_px[3] - i_px[3]).abs() < 5e-3,
        "3x3 neighbor rescue pixel {r_px:?} should match fast-path interior {i_px:?}"
    );
    assert!(
        i_px[0] < 0.35 && i_px[3] > 0.9,
        "fast-path interior pixel should keep settled resting history, got {i_px:?}"
    );
}

/// Guards T-35 coherent 5-tap '+' cross shading-change rejection on textured
/// surfaces at rest: a 32x32 floor of 6x6 bright tiles (`HDR 1.40`) separated
/// by 1 px dark grout lines (`HDR 0.45`) settles past the 12-frame hold, then
/// undergoes a 5x light dropout (`Tile -> 0.28`, `Grout -> 0.09`) followed by
/// rapid ON/OFF flickering, all with zero camera/object motion and constant
/// depth. Without coherent envelope rejection, `local_span` suppresses
/// `hull_outlier` on grout lines so grout stays near `~0.34` while tiles drop
/// to `~0.29`, inverting the grout into a glowing grid. With T-35:
/// 1. Every grout pixel stays strictly darker than every tile interior pixel
///    on every single frame (zero contrast inversion).
/// 2. Within 3 frames of the dim, both tile interior and grout converge within
///    `0.03` SDR of their dimmed targets.
#[test]
fn taa_adaptive_textured_tile_and_dark_grout_dim_and_flicker_without_contrast_inversion() {
    let Some((device, queue)) = device() else {
        return;
    };
    let size = [32u32, 32u32];
    let tile_base = 1.40f32;
    let grout_base = 0.45f32;
    let is_grout = |x: u32, y: u32| x.is_multiple_of(7) || y.is_multiple_of(7);
    let make_floor = |scale: f32| {
        let mut vals = Vec::with_capacity((size[0] * size[1] * 4) as usize);
        for y in 0..size[1] {
            for x in 0..size[0] {
                let v = if is_grout(x, y) {
                    grout_base * scale
                } else {
                    tile_base * scale
                };
                vals.extend_from_slice(&[v, v, v, 1.0]);
            }
        }
        texels_sized(
            &device,
            &queue,
            size,
            wgpu::TextureFormat::Rgba16Float,
            &half(&vals),
        )
    };
    let lit_floor = make_floor(1.0);
    let dim_floor = make_floor(0.20);
    let motion_data: Vec<f32> = [0.0f32, 0.0, 0.0, 1.0]
        .into_iter()
        .cycle()
        .take((size[0] * size[1] * 4) as usize)
        .collect();
    let motion = texels_sized(
        &device,
        &queue,
        size,
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&motion_data),
    );
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let const_depth = depth_sized(&device, &mut encoder, size, 0.5);
    queue.submit([encoder.finish()]);

    // 32 frames lit (settle well past 12-frame hold), 6 frames dim,
    // 2 frames lit, 2 frames dim, 4 frames lit.
    let schedule: Vec<bool> = (0..32)
        .map(|_| true)
        .chain((0..6).map(|_| false))
        .chain((0..2).map(|_| true))
        .chain((0..2).map(|_| false))
        .chain((0..4).map(|_| true))
        .collect();

    let sdr = |v: f32| v / (1.0 + v);
    let tile_interior = (10u32, 10u32);
    let grout_h = (10u32, 14u32);
    let grout_v = (14u32, 10u32);

    let mut prev_cam = camera_sized(size, 0, [halton(2, 1), halton(3, 1)]);
    for (frame, &is_lit) in schedule.iter().enumerate() {
        let index = frame as u32;
        let jitter = [halton(2, (index % 16) + 1), halton(3, (index % 16) + 1)];
        let cam = camera_sized(size, index, jitter);
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: size[0],
                height: size[1],
                output_width: size[0],
                output_height: size[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        taa.prepare_resources(&device, &mut encoder, &context, FULL_MODERN_TAA, 0);
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &const_depth,
            prev_depth_buffer_srv: &const_depth,
            curr_camera: Some(&cam),
            prev_camera: Some(&prev_cam),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: if is_lit { &lit_floor } else { &dim_floor },
            depth_buffer_srv: &const_depth,
            motion_vectors_srv: &motion,
            responsive_masks: &[],
            taa_attribs: &TemporalAntiAliasingAttribs {
                temporal_stability_factor: 0.88,
                ..Default::default()
            },
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
        prev_cam = cam;

        if frame >= 31 {
            let out = read_rgba16f_sized(
                &device,
                &queue,
                taa.get_accumulated_frame_srv(false, 0),
                size,
            );
            let at = |(x, y): (u32, u32)| out[(y * size[0] + x) as usize][0];
            let tile_v = at(tile_interior);
            let grout_v_max = at(grout_h).max(at(grout_v));
            assert!(
                grout_v_max < tile_v,
                "frame {frame} (lit={is_lit}): grout inverted brighter than tile ({grout_v_max:.4} >= {tile_v:.4})"
            );
            if frame == 35 {
                let tile_err = (sdr(tile_v) - sdr(tile_base * 0.20)).abs();
                let grout_err = (sdr(grout_v_max) - sdr(grout_base * 0.20)).abs();
                assert!(
                    tile_err < 0.03 && grout_err < 0.03,
                    "3 frames after dim, tile ({tile_v:.4}, err={tile_err:.4}) and grout ({grout_v_max:.4}, err={grout_err:.4}) must both converge"
                );
            }
        }
    }
}
