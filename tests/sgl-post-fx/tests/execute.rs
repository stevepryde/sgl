//! Every feature permutation of each effect builds its pipelines, binds its
//! resources and executes on a real device (wgpu's validation panics on a
//! WGSL or binding error), and its output stays finite over frames.
#![cfg(not(target_arch = "wasm32"))]
use sgl_post_fx::post_fx_context::{self, FrameDesc, PostFXContext, RenderAttributes};
use sgl_post_fx::screen_space_reflection::{self, FeatureFlags, ScreenSpaceReflection};
use sgl_post_fx::temporal_anti_aliasing::{self, TemporalAntiAliasing};
use sgl_post_fx::{CameraAttribs, ScreenSpaceReflectionAttribs, TemporalAntiAliasingAttribs};

const SIZE: [u32; 2] = [64, 48];

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    match pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())) {
        Ok(adapter) => {
            Some(pollster::block_on(adapter.request_device(&Default::default())).unwrap())
        }
        Err(error) => {
            assert!(
                !required,
                "SGL_REQUIRE_GPU is set but no adapter exists: {error}"
            );
            None
        }
    }
}

fn texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    texel: &[u8],
) -> wgpu::TextureView {
    let data: Vec<u8> = texel
        .iter()
        .copied()
        .cycle()
        .take(texel.len() * (SIZE[0] * SIZE[1]) as usize)
        .collect();
    texels(device, queue, format, &data)
}

/// A texture of `data`, row-major texels.
fn texels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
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
                    width: SIZE[0],
                    height: SIZE[1],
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

/// A depth buffer cleared to `depth`: depth formats accept no texel uploads.
fn depth(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    depth: f32,
) -> wgpu::TextureView {
    let view = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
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
                load: wgpu::LoadOp::Clear(depth),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    view
}

fn half(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| {
            // f32 to IEEE binary16 for the values used here (normal range).
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mantissa = ((bits >> 13) & 0x3ff) as u16;
            let h = if *v == 0.0 {
                sign
            } else {
                sign | ((exponent as u16) << 10) | mantissa
            };
            h.to_le_bytes()
        })
        .collect()
}

/// A camera 2 m from a plane it faces, reversed or conventional depth.
fn camera(reversed: bool, frame_index: u32) -> CameraAttribs {
    camera_with_near(reversed, frame_index, 0.1)
}

/// `camera` with its near plane at `near`.
fn camera_with_near(reversed: bool, frame_index: u32, near: f32) -> CameraAttribs {
    let far = 100.0f32;
    let aspect = SIZE[0] as f32 / SIZE[1] as f32;
    let y = 1.0 / (0.5f32).tan();
    // Left-handed perspective, column-vector convention, columns listed.
    let (m22, m32) = if reversed {
        (near / (near - far), -far * near / (near - far))
    } else {
        (far / (far - near), -far * near / (far - near))
    };
    let proj = [
        y / aspect,
        0.,
        0.,
        0.,
        0.,
        y,
        0.,
        0.,
        0.,
        0.,
        m22,
        1.,
        0.,
        0.,
        m32,
        0.,
    ];
    let identity = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let inverse = |m: [f32; 16]| {
        // Inverse of the perspective above.
        let mut inv = [0.0f32; 16];
        inv[0] = 1.0 / m[0];
        inv[5] = 1.0 / m[5];
        inv[11] = 1.0 / m[14];
        inv[14] = 1.0;
        inv[15] = -m[10] / m[14];
        inv
    };
    let mut attribs = CameraAttribs {
        f4_viewport_size: [
            SIZE[0] as f32,
            SIZE[1] as f32,
            1.0 / SIZE[0] as f32,
            1.0 / SIZE[1] as f32,
        ],
        ui_frame_index: frame_index,
        m_view: identity,
        m_proj: proj,
        m_view_proj: proj,
        m_view_inv: identity,
        m_proj_inv: inverse(proj),
        m_view_proj_inv: inverse(proj),
        ..Default::default()
    };
    if reversed {
        attribs.set_clip_planes(far, near);
    } else {
        attribs.set_clip_planes(near, far);
    }
    attribs
}

fn finite_output(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView) -> bool {
    let texture = view.texture();
    let stride = (SIZE[0] * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * SIZE[1]),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.get_mapped_range(..).unwrap();
    bytes.chunks_exact(2).all(|h| {
        let bits = u16::from_le_bytes([h[0], h[1]]);
        bits & 0x7c00 != 0x7c00
    })
}

#[test]
fn every_feature_permutation_executes() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        for flags in [
            FeatureFlags::NONE,
            FeatureFlags::PREVIOUS_FRAME,
            FeatureFlags::HALF_RESOLUTION,
            FeatureFlags::PREVIOUS_FRAME | FeatureFlags::HALF_RESOLUTION,
        ] {
            let mut context = PostFXContext::new(&device, &queue, Default::default());
            let mut ssr = ScreenSpaceReflection::new(&device);
            let color = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[4.0, 2.0, 1.0, 1.0]),
            );
            let normal = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0.0, 0.6, -0.8, 0.0]),
            );
            let material = texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[40]);
            let motion = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0.01, 0.0, 0.0, 1.0]),
            );
            let context_flags = if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            let plane = if reversed { 0.05 } else { 0.95 };
            let current_depth = depth(&device, &mut encoder, plane);
            let previous_depth = depth(&device, &mut encoder, plane);
            for index in 0..3 {
                context.prepare_resources(
                    &device,
                    &FrameDesc {
                        index,
                        width: SIZE[0],
                        height: SIZE[1],
                        output_width: SIZE[0],
                        output_height: SIZE[1],
                    },
                    context_flags,
                );
                ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
                let curr = camera(reversed, index);
                let prev = camera(reversed, index.saturating_sub(1));
                context.execute(&mut RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &current_depth,
                    prev_depth_buffer_srv: &previous_depth,
                    curr_camera: Some(&curr),
                    prev_camera: Some(&prev),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                let status = ssr.execute(&mut screen_space_reflection::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &color,
                    depth_buffer_srv: &current_depth,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &ScreenSpaceReflectionAttribs::default(),
                    pass_timestamps: None,
                    reset_accumulation: false,
                    frame_time: 1.0 / 60.0,
                });
                assert_eq!(
                    status,
                    screen_space_reflection::PostFxExecutionStatus::Ready
                );
                queue.submit([std::mem::replace(
                    &mut encoder,
                    device.create_command_encoder(&Default::default()),
                )
                .finish()]);
            }
            assert!(
                finite_output(&device, &queue, ssr.get_ssr_radiance_srv()),
                "non-finite output, reversed {reversed}, flags {flags:?}"
            );
        }
    }
}

#[test]
fn every_taa_feature_permutation_executes() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        for bits in 0..16 {
            let flags = temporal_anti_aliasing::FeatureFlags(bits);
            let mut context = PostFXContext::new(&device, &queue, Default::default());
            let mut taa = TemporalAntiAliasing::new(&device);
            // A constant image: the clip direction is zero in every channel.
            let color = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[4.0, 2.0, 1.0, 1.0]),
            );
            // Valid, zero depth motion in ZW for MOTION_ADAPTIVE_HISTORY.
            let motion = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0.01, 0.0, 0.0, 1.0]),
            );
            let context_flags = if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            let plane = if reversed { 0.05 } else { 0.95 };
            let current_depth = depth(&device, &mut encoder, plane);
            let previous_depth = depth(&device, &mut encoder, plane);
            for index in 0..4 {
                context.prepare_resources(
                    &device,
                    &FrameDesc {
                        index,
                        width: SIZE[0],
                        height: SIZE[1],
                        output_width: SIZE[0],
                        output_height: SIZE[1],
                    },
                    context_flags,
                );
                taa.prepare_resources(&device, &mut encoder, &context, flags, 0);
                let curr = camera(reversed, index);
                let prev = camera(reversed, index.saturating_sub(1));
                context.execute(&mut RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &current_depth,
                    prev_depth_buffer_srv: &previous_depth,
                    curr_camera: Some(&curr),
                    prev_camera: Some(&prev),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                let status = taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &color,
                    depth_buffer_srv: &current_depth,
                    motion_vectors_srv: &motion,
                    responsive_masks: &[],
                    neighborhood_motion: None,
                    taa_attribs: &TemporalAntiAliasingAttribs::default(),
                    accumulation_buffer_idx: 0,
                    pass_timestamps: None,
                });
                // Upstream copies the input until a frame's resources were
                // prepared with the pipeline already created.
                if index > 0 {
                    assert_eq!(
                        status,
                        screen_space_reflection::PostFxExecutionStatus::Ready
                    );
                }
                queue.submit([std::mem::replace(
                    &mut encoder,
                    device.create_command_encoder(&Default::default()),
                )
                .finish()]);
            }
            assert!(
                finite_output(&device, &queue, taa.get_accumulated_frame_srv(false, 0)),
                "non-finite output, reversed {reversed}, flags {flags:?}"
            );
        }
    }
}

/// Texels of an RGBA16F view.
fn read_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
) -> Vec<[f32; 4]> {
    let texture = view.texture();
    let stride = (SIZE[0] * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * SIZE[1]),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.get_mapped_range(..).unwrap();
    let half = |h: u16| {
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
    (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (y * stride + x * 8) as usize))
        .map(|at| {
            std::array::from_fn(|c| {
                half(u16::from_le_bytes([
                    bytes[at + 2 * c],
                    bytes[at + 2 * c + 1],
                ]))
            })
        })
        .collect()
}

// PROVENANCE.md DFX-14: history survives fast motion that is consistent
// between frames (upstream rejects any pixel moving faster than 1/256 of the
// viewport height per frame) and, as Godot's TAA, loses it gradually as the
// motion changes by more than 2.5 pixels between frames. The output's alpha
// is DiligentFX's accumulated confidence, 1 / (2 - the history weight the
// frame used) below the cap: 0.5 for a pixel without history
// (`ResetAccumulation`'s value, and `ComputeCorrectedAlpha(0)`).
#[test]
fn taa_rejects_history_gradually_by_motion_change_not_speed() {
    let Some((device, queue)) = device() else {
        return;
    };
    // Even frames move by `even`, odd ones by `odd`, in NDC x: 32 pixels per
    // unit across 64 pixels.
    let motions = |even: f32, odd: f32| {
        [even, odd].map(|x| {
            texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rg16Float,
                &half(&[x, 0.0]),
            )
        })
    };
    let alpha = |even: f32, odd: f32| {
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut taa = TemporalAntiAliasing::new(&device);
        let color = texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&[4.0, 2.0, 1.0, 1.0]),
        );
        let motion = motions(even, odd);
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(&device, &mut encoder, 0.05);
        let previous_depth = depth(&device, &mut encoder, 0.05);
        let camera = camera(true, 0);
        for index in 0..8u32 {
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
            taa.prepare_resources(
                &device,
                &mut encoder,
                &context,
                temporal_anti_aliasing::FeatureFlags::NONE,
                0,
            );
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: &current_depth,
                prev_depth_buffer_srv: &previous_depth,
                curr_camera: Some(&camera),
                prev_camera: Some(&camera),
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
                motion_vectors_srv: &motion[index as usize % 2],
                responsive_masks: &[],
                neighborhood_motion: None,
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
            queue.submit([std::mem::replace(
                &mut encoder,
                device.create_command_encoder(&Default::default()),
            )
            .finish()]);
        }
        let texels = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
        texels[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize][3]
    };
    // 1.28 pixels per frame, over five times upstream's speed limit.
    let consistent = alpha(0.04, 0.04);
    assert!(
        consistent > 0.5,
        "consistent fast motion lost its history (weight {consistent})"
    );
    // A change of 2.24 pixels per frame, within Godot's threshold.
    let within = alpha(0.04, -0.03);
    assert_eq!(
        within, consistent,
        "a motion change within 2.5 pixels lost history"
    );
    // Changes of 25.6 and 51.2 pixels per frame keep less history the larger
    // they are, but some, short of the 100 pixels that reject it all.
    let moderate = alpha(0.4, -0.4);
    let large = alpha(0.8, -0.8);
    assert!(
        0.5 < large && large < moderate && moderate < consistent,
        "history weights {large} and {moderate} for motion changes of 51.2 and \
         25.6 pixels are not between none (0.5) and consistent motion's ({consistent})"
    );
    // Once settled, the history weight is Godot's: 1 less its current weight,
    // 1/16 plus 0.01 per pixel of change beyond 2.5 (taa_resolve.glsl RPC_16
    // and DISOCCLUSION_SCALE, taa.cpp disocclusion_threshold), not compounded
    // by the confidence.
    for (alpha, change) in [(moderate, 25.6f32), (large, 51.2)] {
        let godot = 1.0 - (1.0 / 16.0 + (change - 2.5) * 0.01);
        let weight = 2.0 - 1.0 / alpha;
        assert!(
            (weight - godot).abs() < 2e-3,
            "a motion change of {change} pixels settled at history weight {weight}, \
             not Godot's {godot}"
        );
    }
}

/// TAA's accumulated frame after three frames of the same depths, NDC motion
/// (two values per texel) and colour under a still camera: the first frame
/// copies its input (DFX-2), the next two resolve.
fn taa_still_frames(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    reversed: bool,
    depths: &[f32],
    motion: &[f32],
) -> Vec<[f32; 4]> {
    let motion = texels(device, queue, wgpu::TextureFormat::Rg16Float, &half(motion));
    let color = texture(
        device,
        queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[4.0, 2.0, 1.0, 1.0]),
    );
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let current_depth = depth_values(device, queue, &mut encoder, depths);
    let previous_depth = depth_values(device, queue, &mut encoder, depths);
    let camera = camera(reversed, 0);
    let context_flags = if reversed {
        post_fx_context::FeatureFlags::REVERSED_DEPTH
    } else {
        post_fx_context::FeatureFlags::NONE
    };
    for index in 0..3u32 {
        context.prepare_resources(
            device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            context_flags,
        );
        taa.prepare_resources(
            device,
            &mut encoder,
            &context,
            temporal_anti_aliasing::FeatureFlags::NONE,
            0,
        );
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: &previous_depth,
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
            neighborhood_motion: None,
            taa_attribs: &TemporalAntiAliasingAttribs::default(),
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([std::mem::replace(
            &mut encoder,
            device.create_command_encoder(&Default::default()),
        )
        .finish()]);
    }
    read_rgba16f(device, queue, taa.get_accumulated_frame_srv(false, 0))
}

/// Defect: TAA's closest-motion search (PROVENANCE.md DFX-13) reading the
/// depth convention backwards, searching less than the 3×3 neighbourhood, or
/// picking the farthest depth instead of the nearest. Oracle: a pixel's
/// closest motion is the motion of the nearest depth within Chebyshev
/// distance 1 (DiligentFX's `ComputeClosestMotion.fx`). One near texel whose
/// motion reprojects off screen therefore resets exactly the 3×3 block
/// around it (alpha 0.5, the off-screen reset), while pixels two or more
/// away keep the same confidence as an unaffected still pixel, under
/// reversed and conventional depth alike. The three frames do not fully
/// converge: the placeholder starts at reset confidence (DFX-47).
#[test]
fn taa_closest_motion_is_the_nearest_depth_in_3x3() {
    let Some((device, queue)) = device() else {
        return;
    };
    let near_texel = [20u32, 20u32];
    let at = |x: u32, y: u32| (y * SIZE[0] + x) as usize;
    for reversed in [true, false] {
        let (near, background) = if reversed { (0.5, 0.05) } else { (0.5, 0.95) };
        let mut depths = vec![background; (SIZE[0] * SIZE[1]) as usize];
        depths[at(near_texel[0], near_texel[1])] = near;
        // Four NDC units, two screens: off screen from every pixel.
        let mut motion = vec![0.0f32; 2 * (SIZE[0] * SIZE[1]) as usize];
        motion[2 * at(near_texel[0], near_texel[1])] = 4.0;
        let texels = taa_still_frames(&device, &queue, reversed, &depths, &motion);
        let still_confidence = texels[at(0, 0)][3];
        assert!(still_confidence > 0.5, "a still pixel must retain history");
        for y in near_texel[1] - 3..=near_texel[1] + 3 {
            for x in near_texel[0] - 3..=near_texel[0] + 3 {
                let within = x.abs_diff(near_texel[0]) <= 1 && y.abs_diff(near_texel[1]) <= 1;
                let alpha = texels[at(x, y)][3];
                if within {
                    assert_eq!(
                        alpha, 0.5,
                        "reversed {reversed}: ({x}, {y}) beside the near texel kept history"
                    );
                } else {
                    assert!(
                        (alpha - still_confidence).abs() < 1e-3,
                        "reversed {reversed}: ({x}, {y}), two or more from the near texel, \
                         has history weight {alpha}, not the still pixel's {still_confidence}"
                    );
                }
            }
        }
    }
}

/// PROVENANCE.md DFX-42: the closest-motion search clamps its neighbours to
/// the screen, so under conventional depth, where the zero an out-of-bounds
/// load returns is the nearest depth, a border pixel still takes its own
/// motion. Every pixel moves off screen (a pan of two screens), so every
/// pixel resets (alpha 0.5); a border pixel that read zero motion would keep
/// a still pixel's history.
#[test]
fn taa_border_pixels_take_the_screens_motion() {
    let Some((device, queue)) = device() else {
        return;
    };
    let pixels = (SIZE[0] * SIZE[1]) as usize;
    for reversed in [false, true] {
        let depths = vec![0.5; pixels];
        let motion: Vec<f32> = (0..pixels).flat_map(|_| [4.0, 0.0]).collect();
        let texels = taa_still_frames(&device, &queue, reversed, &depths, &motion);
        let kept: Vec<_> = texels
            .iter()
            .enumerate()
            .filter(|(_, texel)| texel[3] != 0.5)
            .map(|(i, texel)| (i as u32 % SIZE[0], i as u32 / SIZE[0], texel[3]))
            .collect();
        assert!(
            kept.is_empty(),
            "reversed {reversed}: {} pixels kept history, e.g. {:?}",
            kept.len(),
            &kept[..kept.len().min(4)]
        );
    }
}

/// The product `a b` of column-major matrices.
fn multiply(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    std::array::from_fn(|i| (0..4).map(|k| a[k * 4 + i % 4] * b[i / 4 * 4 + k]).sum())
}

/// `camera` standing at `eye` in its own view space, turned by `yaw` radians
/// about its vertical axis, which takes +z toward +x.
fn moved(camera: CameraAttribs, eye: [f32; 3], yaw: f32) -> CameraAttribs {
    let (sin, cos) = yaw.sin_cos();
    let world_from_view = [
        cos, 0., -sin, 0., 0., 1., 0., 0., sin, 0., cos, 0., eye[0], eye[1], eye[2], 1.,
    ];
    let view_from_world = inverse(world_from_view);
    let view_proj = multiply(camera.m_proj, view_from_world);
    CameraAttribs {
        f4_position: [eye[0], eye[1], eye[2], 1.],
        m_view: view_from_world,
        m_view_inv: world_from_view,
        m_view_proj: view_proj,
        m_view_proj_inv: inverse(view_proj),
        ..camera
    }
}

/// Defect: TAA comparing a surface that was behind the previous camera with
/// the previous depth buffer (PROVENANCE.md DFX-32). Reprojected with its
/// negative clip w, its depth mirrors to as far in front of that camera,
/// where a surface the previous camera saw can match it. Oracle: a surface
/// the previous camera could not see has no history (alpha 0.5, as
/// `ResetAccumulation` leaves a pixel), whatever its motion. Seven frames of
/// a still camera and consistent motion build history; then the camera is
/// found to have stood 2.08 m further forward the frame before, turned 15°,
/// so the plane 1.96 m ahead lay 0.11 m behind it, while the surfaces it saw
/// lay 0.104 m ahead: within TAA's depth tolerance of both the mirrored
/// depth and that camera's 0.1 m near plane.
#[test]
fn taa_surfaces_behind_the_previous_camera_take_no_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    // 1.28 pixels a frame, every frame: history survives it (DFX-14).
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[0.04, 0.0]),
    );
    let color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[4.0, 2.0, 1.0, 1.0]),
    );
    let camera = camera(true, 0);
    let previous = moved(camera, [0., 0., 2.08], 15f32.to_radians());
    // A surface's device depth at camera z `z`: the z row of the
    // projection's columns 2 and 3, over w = z.
    let depth_at = |z: f32| camera.m_proj[10] + camera.m_proj[14] / z;
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let current_depth = depth(&device, &mut encoder, 0.05);
    let previous_depth = depth(&device, &mut encoder, depth_at(0.104));
    let mut alphas = Vec::new();
    for index in 0..8u32 {
        let moved = index == 7;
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
        taa.prepare_resources(
            &device,
            &mut encoder,
            &context,
            temporal_anti_aliasing::FeatureFlags::NONE,
            0,
        );
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: if moved {
                &previous_depth
            } else {
                &current_depth
            },
            curr_camera: Some(&camera),
            prev_camera: Some(if moved { &previous } else { &camera }),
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
            neighborhood_motion: None,
            taa_attribs: &TemporalAntiAliasingAttribs::default(),
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([std::mem::replace(
            &mut encoder,
            device.create_command_encoder(&Default::default()),
        )
        .finish()]);
        let texels = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
        alphas.push(texels[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize][3]);
    }
    // Per frame, for the message: the still frames' history, then none.
    assert_eq!(
        alphas[7], 0.5,
        "a surface behind the previous camera kept history: {alphas:?}"
    );
}

/// PROVENANCE.md DFX-43: the reprojected depth is the previous camera's, so
/// TAA linearises it with the previous projection. A camera whose near plane
/// moves from 0.5 to 0.1 between two frames of a still plane 2 m away, moving
/// 1.28 pixels a frame so the depth test applies (DFX-19), keeps the history
/// it keeps when the near plane stays.
#[test]
fn taa_a_changed_near_plane_keeps_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[0.04, 0.0]),
    );
    let color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[4.0, 2.0, 1.0, 1.0]),
    );
    let camera = camera(true, 0);
    // A camera's device depth at camera z 2: the z row of its projection's
    // columns 2 and 3, over w = z.
    let depth_at = |camera: &CameraAttribs| camera.m_proj[10] + camera.m_proj[14] / 2.0;
    let mut kept = Vec::new();
    for near in [0.1f32, 0.5] {
        let previous = camera_with_near(true, 0, near);
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut taa = TemporalAntiAliasing::new(&device);
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(&device, &mut encoder, depth_at(&camera));
        let previous_depth = depth(&device, &mut encoder, depth_at(&previous));
        for index in 0..8u32 {
            let changed = index == 7;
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
            taa.prepare_resources(
                &device,
                &mut encoder,
                &context,
                temporal_anti_aliasing::FeatureFlags::NONE,
                0,
            );
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: &current_depth,
                prev_depth_buffer_srv: if changed {
                    &previous_depth
                } else {
                    &current_depth
                },
                curr_camera: Some(&camera),
                prev_camera: Some(if changed { &previous } else { &camera }),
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
                neighborhood_motion: None,
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
            queue.submit([std::mem::replace(
                &mut encoder,
                device.create_command_encoder(&Default::default()),
            )
            .finish()]);
        }
        kept.push(read_rgba16f(
            &device,
            &queue,
            taa.get_accumulated_frame_srv(false, 0),
        ));
    }
    let differ = kept[0]
        .iter()
        .zip(&kept[1])
        .filter(|(a, b)| a[3] != b[3])
        .count();
    let centre = kept[0][(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize][3];
    assert!(
        centre > 0.5,
        "the unchanged camera kept no history: {centre}"
    );
    assert_eq!(
        differ, 0,
        "{differ} pixels' history weight changed with the near plane"
    );
}

/// A depth buffer of per-texel `values`, row-major, written by a full-screen
/// pass: depth formats accept no texel uploads.
fn depth_values(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    values: &[f32],
) -> wgpu::TextureView {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source = texels(device, queue, wgpu::TextureFormat::R32Float, &bytes);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var values: texture_2d<f32>;
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 4.0 - 1.0, 0.0, 1.0);
             }
             @fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
                 return textureLoad(values, vec2<i32>(p.xy), 0).x;
             }"
            .into(),
        ),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&source),
        }],
    });
    let view = depth(device, encoder, 1.0);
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
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.draw(0..3, 0..1);
    drop(pass);
    view
}

/// Inverse of a 4x4 matrix (Gauss-Jordan with partial pivoting).
fn inverse(m: [f32; 16]) -> [f32; 16] {
    let mut a: Vec<[f64; 8]> = (0..4)
        .map(|r| {
            std::array::from_fn(|c| {
                if c < 4 {
                    f64::from(m[r * 4 + c])
                } else {
                    f64::from(u8::from(c - 4 == r))
                }
            })
        })
        .collect();
    for c in 0..4 {
        let pivot = (c..4)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, pivot);
        let p = a[c][c];
        a[c].iter_mut().for_each(|v| *v /= p);
        for r in (0..4).filter(|&r| r != c) {
            let f = a[r][c];
            let row = a[c];
            a[r].iter_mut().zip(row).for_each(|(v, s)| *v -= f * s);
        }
    }
    std::array::from_fn(|i| a[i / 4][4 + i % 4] as f32)
}

/// One SSR execution with the default attributes, in the camera's depth
/// convention, over a still frame of `SIZE` texels: depths, Rgba16Float world
/// normals, R8 roughness and Rgba16Float colour. Returns the SSR radiance.
fn ssr_radiance(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &CameraAttribs,
    depths: &[f32],
    normals: &[u8],
    roughness: &[u8],
    color: &[u8],
) -> Vec<[f32; 4]> {
    ssr_radiance_with_flags(
        device,
        queue,
        camera,
        depths,
        normals,
        roughness,
        color,
        FeatureFlags::NONE,
    )
}

#[allow(clippy::too_many_arguments)]
fn ssr_radiance_with_flags(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &CameraAttribs,
    depths: &[f32],
    normals: &[u8],
    roughness: &[u8],
    color: &[u8],
    flags: FeatureFlags,
) -> Vec<[f32; 4]> {
    ssr_radiance_with_material(
        device,
        queue,
        camera,
        depths,
        normals,
        (wgpu::TextureFormat::R8Unorm, roughness),
        color,
        flags,
    )
}

/// `ssr_radiance_with_flags` with roughness texels of any `material` format.
#[allow(clippy::too_many_arguments)]
fn ssr_radiance_with_material(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &CameraAttribs,
    depths: &[f32],
    normals: &[u8],
    material: (wgpu::TextureFormat, &[u8]),
    color: &[u8],
    flags: FeatureFlags,
) -> Vec<[f32; 4]> {
    let mut encoder = device.create_command_encoder(&Default::default());
    let current_depth = depth_values(device, queue, &mut encoder, depths);
    let previous_depth = depth(device, &mut encoder, 1.0);
    let normal = texels(device, queue, wgpu::TextureFormat::Rgba16Float, normals);
    let material = texels(device, queue, material.0, material.1);
    let color = texels(device, queue, wgpu::TextureFormat::Rgba16Float, color);
    // A still scene: no motion, and valid unchanged depth.
    let motion = texture(
        device,
        queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, 0.0, 1.0]),
    );
    // No fade-in: one execution, whose transition alpha would otherwise be
    // 0 (DFX-24), as SGL3D configures the context.
    let mut context = PostFXContext::new(
        device,
        queue,
        post_fx_context::CreateInfo {
            transition_duration: 0.0,
        },
    );
    let mut ssr = ScreenSpaceReflection::new(device);
    context.prepare_resources(
        device,
        &FrameDesc {
            index: 0,
            width: SIZE[0],
            height: SIZE[1],
            output_width: SIZE[0],
            output_height: SIZE[1],
        },
        if camera.f_near_plane_depth > camera.f_far_plane_depth {
            post_fx_context::FeatureFlags::REVERSED_DEPTH
        } else {
            post_fx_context::FeatureFlags::NONE
        },
    );
    ssr.prepare_resources(device, &mut encoder, &mut context, flags);
    context.execute(&mut RenderAttributes {
        device,
        queue,
        device_context: &mut encoder,
        curr_depth_buffer_srv: &current_depth,
        prev_depth_buffer_srv: &previous_depth,
        curr_camera: Some(camera),
        prev_camera: Some(camera),
        camera_attribs_cb: None,
        pass_timestamps: None,
    });
    ssr.execute(&mut screen_space_reflection::RenderAttributes {
        device,
        queue,
        device_context: &mut encoder,
        post_fx_context: &mut context,
        color_buffer_srv: &color,
        depth_buffer_srv: &current_depth,
        normal_buffer_srv: &normal,
        material_buffer_srv: &material,
        motion_vectors_srv: &motion,
        ssr_attribs: &ScreenSpaceReflectionAttribs::default(),
        pass_timestamps: None,
        reset_accumulation: true,
        frame_time: 1.0 / 60.0,
    });
    queue.submit([encoder.finish()]);
    read_rgba16f(device, queue, ssr.get_ssr_radiance_srv())
}

// PROVENANCE.md DFX-15: under a projection with off-centre terms (TAA
// jitter) each ray reads the texel its reflection hits. A mirror floor at
// y=-1, seen from the origin looking along +z, reflects a wall at z=8. Each
// texel's colour is its own coordinates, so the output names the texel each
// floor pixel's ray read; the expected texel is the mirror image projected
// with the jittered projection. Upstream reconstructs view space without the
// off-centre terms, which bends every screen-space ray by the jitter scaled
// by the ray's length (several texels here).
#[test]
fn ssr_hits_the_mirror_image_under_a_jittered_projection() {
    let Some((device, queue)) = device() else {
        return;
    };
    const WALL: f64 = 8.0;
    let [width, height] = SIZE.map(f64::from);
    let jitter = [6.0 / width, -4.0 / height];
    let mut curr = camera(false, 0);
    curr.m_proj[8] = jitter[0] as f32;
    curr.m_proj[9] = jitter[1] as f32;
    curr.m_view_proj = curr.m_proj;
    curr.m_proj_inv = inverse(curr.m_proj);
    curr.m_view_proj_inv = curr.m_proj_inv;
    curr.f2_jitter = jitter.map(|j| j as f32);
    let p = curr.m_proj.map(f64::from);
    let (a, b, m22, m32) = (p[0], p[5], p[10], p[14]);
    // The surface seen through each pixel centre: floor or wall.
    let pixels: Vec<_> = (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
        .map(|(x, y)| {
            let ndc = [
                (f64::from(x) + 0.5) / width * 2.0 - 1.0,
                1.0 - (f64::from(y) + 0.5) / height * 2.0,
            ];
            let ray = [(ndc[0] - jitter[0]) / a, (ndc[1] - jitter[1]) / b, 1.0];
            let floor_z = if ray[1] < 0.0 {
                -1.0 / ray[1]
            } else {
                f64::INFINITY
            };
            let z = floor_z.min(WALL);
            ((x, y), ray.map(|r| r * z), floor_z < WALL)
        })
        .collect();
    let depth_of = |z: f64| ((z * m22 + m32) / z) as f32;
    let mut normals = Vec::new();
    let mut roughness = Vec::new();
    let mut color = Vec::new();
    let mut depths = Vec::new();
    for &((x, y), point, floor) in &pixels {
        normals.extend(half(if floor {
            &[0.0, 1.0, 0.0, 0.0]
        } else {
            &[0.0, 0.0, -1.0, 0.0]
        }));
        roughness.push(if floor { 0 } else { 255 });
        color.extend(half(&[x as f32, y as f32, 0.0, 1.0]));
        depths.push(depth_of(point[2]));
    }
    let output = ssr_radiance(
        &device, &queue, &curr, &depths, &normals, &roughness, &color,
    );
    let mut checked = 0;
    for (&(_, point, floor), read) in pixels.iter().zip(&output) {
        if !floor || read[3] == 0.0 {
            continue;
        }
        // The mirror ray from the floor point to the wall, projected.
        let length = point.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mirror = [point[0] / length, -point[1] / length, point[2] / length];
        let s = (WALL - point[2]) / mirror[2];
        let hit: [f64; 3] = std::array::from_fn(|i| point[i] + s * mirror[i]);
        let expected = [
            ((hit[0] * a / hit[2] + jitter[0]) + 1.0) / 2.0 * width,
            (1.0 - (hit[1] * b / hit[2] + jitter[1])) / 2.0 * height,
        ]
        .map(f64::floor);
        // Radiance is premultiplied by confidence (DFX-17).
        let texel = [read[0] / read[3], read[1] / read[3]].map(f64::from);
        let error = [texel[0] - expected[0], texel[1] - expected[1]];
        assert!(
            error.iter().all(|e| e.abs() <= 1.0),
            "floor point {point:?} read texel {texel:?}, its mirror image is texel {expected:?}"
        );
        checked += 1;
    }
    assert!(
        checked > 200,
        "only {checked} floor pixels reflected the wall"
    );
}

// #644: a mirror floor at y=-1 reflects a wall split at world x=0 in red
// and y=2/3 in green. Reflection leaves x/z unchanged, so red's edge is at
// the viewport centre, column 32. The wall distance makes green's mirror
// image project to row 40. Both edges lie on 2x2 block boundaries; upstream
// advances them to odd column 31 and row 39. This exercises actual tracing,
// reconstruction and denoising, with expected edges derived from geometry.
#[test]
fn half_resolution_mirror_keeps_the_reflected_edge_in_its_block() {
    let Some((device, queue)) = device() else {
        return;
    };
    let camera = camera(false, 0);
    let [width, height] = SIZE.map(f64::from);
    let p = camera.m_proj.map(f64::from);
    // The mirror image of y=2/3 is y=-8/3. At this wall distance it
    // projects to NDC y=-2/3, exactly row 40.
    let wall_z = p[5] * height / 12.0;
    let mut depths = Vec::new();
    let mut normals = Vec::new();
    let mut roughness = Vec::new();
    let mut color = Vec::new();
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let ray_y = (1.0 - (f64::from(y) + 0.5) / height * 2.0) / p[5];
            let floor_z = if ray_y < 0.0 {
                -1.0 / ray_y
            } else {
                f64::INFINITY
            };
            let floor = floor_z < wall_z;
            let z = floor_z.min(wall_z);
            depths.push((p[10] + p[14] / z) as f32);
            normals.extend(half(if floor {
                &[0.0, 1.0, 0.0, 0.0]
            } else {
                &[0.0, 0.0, -1.0, 0.0]
            }));
            roughness.push(if floor { 0 } else { 255 });
            let world_x_sign = (f64::from(x) + 0.5) / width * 2.0 - 1.0;
            let value = f32::from(u8::from(world_x_sign >= 0.0));
            let green = f32::from(u8::from(ray_y * z >= 2.0 / 3.0));
            color.extend(half(&[value, green, 0.0, 1.0]));
        }
    }
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        let radiance = ssr_radiance_with_flags(
            &device, &queue, &camera, &depths, &normals, &roughness, &color, flags,
        );
        // These rows are well inside the floor; the reflected wall is visible
        // and far from the confidence fade at the viewport boundary.
        for y in 34..42 {
            let row = &radiance[(y * SIZE[0]) as usize..((y + 1) * SIZE[0]) as usize];
            assert!(
                row[30..34].iter().all(|v| v[3] > 0.1),
                "{flags:?} row {y}: reflected wall has insufficient confidence"
            );
            let edge = row.iter().position(|v| v[3] > 0.1 && v[0] / v[3] > 0.5);
            assert_eq!(
                edge,
                Some(32),
                "{flags:?} row {y}: mirror edge left its geometric column"
            );
        }
        for x in 28..36 {
            let edge = (32..44).find(|&y| {
                let v = radiance[(y * SIZE[0] + x) as usize];
                v[3] > 0.1 && v[1] / v[3] > 0.5
            });
            assert_eq!(
                edge,
                Some(40),
                "{flags:?} column {x}: mirror edge left its geometric row"
            );
        }
    }
}

// #647: one-pixel mirrors beside rough surfaces must retain their reflected
// wall at half resolution. Constant wall radiance makes the analytic reflected
// color independent of which row/column in an eligible quad supplies the ray.
// This exercises the real mask, intersection, reconstruction and denoiser.
#[test]
fn half_resolution_keeps_one_pixel_mirror_strips_beside_rough_surfaces() {
    let Some((device, queue)) = device() else {
        return;
    };
    let camera = camera(false, 0);
    let p = camera.m_proj.map(f64::from);
    let height = f64::from(SIZE[1]);
    const WALL_Z: f64 = 8.0;
    let mut depths = Vec::new();
    let mut normals = Vec::new();
    let mut color = Vec::new();
    for y in 0..SIZE[1] {
        for _ in 0..SIZE[0] {
            let ray_y = (1.0 - (f64::from(y) + 0.5) / height * 2.0) / p[5];
            let floor_z = if ray_y < 0.0 {
                -1.0 / ray_y
            } else {
                f64::INFINITY
            };
            let floor = floor_z < WALL_Z;
            depths.push((p[10] + p[14] / floor_z.min(WALL_Z)) as f32);
            normals.extend(half(if floor {
                &[0.0, 1.0, 0.0, 0.0]
            } else {
                &[0.0, 0.0, -1.0, 0.0]
            }));
            color.extend(half(&[1.0, 0.5, 0.25, 1.0]));
        }
    }
    // Both parities and both axes exercise choosing an eligible pixel instead
    // of the stochastic choice when it lands on the rough neighbor.
    for (vertical, strip) in [(true, 31), (true, 32), (false, 36), (false, 37)] {
        let roughness: Vec<_> = (0..SIZE[1])
            .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
            .map(|(x, y)| {
                if (if vertical { x } else { y }) == strip {
                    0
                } else {
                    255
                }
            })
            .collect();
        let full = ssr_radiance_with_flags(
            &device,
            &queue,
            &camera,
            &depths,
            &normals,
            &roughness,
            &color,
            FeatureFlags::NONE,
        );
        let half = ssr_radiance_with_flags(
            &device,
            &queue,
            &camera,
            &depths,
            &normals,
            &roughness,
            &color,
            FeatureFlags::HALF_RESOLUTION,
        );
        let pixels: Vec<_> = if vertical {
            (34..42).map(|y| (strip, y)).collect()
        } else {
            (26..38).map(|x| (x, strip)).collect()
        };
        for (x, y) in pixels {
            let i = (y * SIZE[0] + x) as usize;
            for (name, sample) in [("full", full[i]), ("half", half[i])] {
                assert!(
                    sample[3] > 0.1,
                    "{name} strip ({x}, {y}) lost the reflected wall: {sample:?}"
                );
                for (channel, expected) in [1.0, 0.5, 0.25].into_iter().enumerate() {
                    assert!(
                        (sample[channel] / sample[3] - expected).abs() < 0.01,
                        "{name} strip ({x}, {y}) does not reflect the constant wall: {sample:?}"
                    );
                }
            }
            // Near the viewport center confidence is stable across the quad;
            // tolerate the half-texel origin shift and binary16 stores.
            for channel in 0..4 {
                assert!(
                    (half[i][channel] - full[i][channel]).abs() < 0.03,
                    "strip ({x}, {y}) differs between full {:?} and half {:?}",
                    full[i],
                    half[i]
                );
            }
        }
        // Rough surfaces themselves remain outside the full-resolution mask.
        let rough_pixel = (36 * SIZE[0] + if vertical { strip + 1 } else { 10 }) as usize;
        if vertical {
            assert_eq!(
                half[rough_pixel], [0.0; 4],
                "rough neighbor gained a reflection"
            );
        }
    }
}

// PROVENANCE.md DFX-62: a texel outside the full-resolution mask cannot
// change any other pixel's reflection through its roughness. A mirror floor
// at roughness 0.15 reflects a wall whose colour is its texel coordinates;
// four isolated floor texels, one at each position of a 2x2 block, are
// 0.2005 in one run and 0.3 in the other. Both exceed the 0.2 threshold, so
// both are outside the mask, and every other pixel's output must be
// identical in the two runs. The defect: later passes re-tested eligibility
// on the 8-bit roughness copy, where 0.2005 rounds to 51/255 = 0.2 and
// passes, so bilateral cleanup averaged the texel's empty result into its
// neighbours and the half-resolution pass could trace from it.
#[test]
fn texels_outside_the_mask_do_not_change_their_neighbours() {
    let Some((device, queue)) = device() else {
        return;
    };
    const ODD: [(u32, u32); 4] = [(20, 36), (27, 36), (34, 37), (41, 37)];
    for reversed in [false, true] {
        let camera = camera(reversed, 0);
        let [width, height] = SIZE.map(f64::from);
        let p = camera.m_proj.map(f64::from);
        const WALL_Z: f64 = 8.0;
        let mut depths = Vec::new();
        let mut normals = Vec::new();
        let mut floor_roughness = Vec::new();
        let mut color = Vec::new();
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let ray_y = (1.0 - (f64::from(y) + 0.5) / height * 2.0) / p[5];
                let floor_z = if ray_y < 0.0 {
                    -1.0 / ray_y
                } else {
                    f64::INFINITY
                };
                let floor = floor_z < WALL_Z;
                depths.push((p[10] + p[14] / floor_z.min(WALL_Z)) as f32);
                normals.extend(half(if floor {
                    &[0.0, 1.0, 0.0, 0.0]
                } else {
                    &[0.0, 0.0, -1.0, 0.0]
                }));
                floor_roughness.push(if floor { 0.15f32 } else { 1.0 });
                color.extend(half(&[
                    f64::from(x) as f32 / width as f32,
                    f64::from(y) as f32 / height as f32,
                    0.25,
                    1.0,
                ]));
            }
        }
        let run = |odd: f32, flags: FeatureFlags| {
            let mut roughness = floor_roughness.clone();
            for (x, y) in ODD {
                roughness[(y * SIZE[0] + x) as usize] = odd;
            }
            let bytes: Vec<u8> = roughness.iter().flat_map(|r| r.to_le_bytes()).collect();
            ssr_radiance_with_material(
                &device,
                &queue,
                &camera,
                &depths,
                &normals,
                (wgpu::TextureFormat::R32Float, &bytes),
                &color,
                flags,
            )
        };
        for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
            let [near_threshold, rough] = [0.2005, 0.3].map(|odd| run(odd, flags));
            let floor_reflects = near_threshold
                .iter()
                .skip((36 * SIZE[0]) as usize)
                .filter(|v| v[3] > 0.1)
                .count();
            assert!(
                floor_reflects > 200,
                "reversed {reversed} {flags:?}: only {floor_reflects} floor pixels reflect the wall"
            );
            let differing: Vec<_> = (0..SIZE[0] * SIZE[1])
                .filter(|&i| !ODD.contains(&(i % SIZE[0], i / SIZE[0])))
                .filter(|&i| near_threshold[i as usize] != rough[i as usize])
                .map(|i| (i % SIZE[0], i / SIZE[0]))
                .collect();
            assert!(
                differing.is_empty(),
                "reversed {reversed} {flags:?}: {} pixels changed with a texel outside the mask, first {:?}",
                differing.len(),
                &differing[..differing.len().min(8)]
            );
        }
    }
}

// PROVENANCE.md DFX-39: a wall mirror half a metre in front of a camera that
// looks slightly down reflects the floor between them. Its rays head back
// towards the camera, so a unit ray ends behind it, and each mirror pixel
// still reads the floor texel its mirror ray meets.
#[test]
fn ssr_a_near_mirror_reflects_the_floor_in_front_of_it() {
    let Some((device, queue)) = device() else {
        return;
    };
    // View space of a camera 0.3 above the floor, pitched 0.3 rad down, a
    // wall 0.5 ahead: dot(p, n) = -distance on each plane.
    const PITCH: f64 = 0.3;
    const FLOOR: f64 = 0.3;
    const WALL: f64 = 0.5;
    let (s, c) = PITCH.sin_cos();
    let floor_normal = [0.0, c, -s];
    let wall_normal = [0.0, -s, -c];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // The nearest plane a ray from `o` along `d` meets, and whether it is the floor.
    let trace = |o: [f64; 3], d: [f64; 3]| {
        let meet = |n: [f64; 3], k: f64| {
            let t = (k - dot(o, n)) / dot(d, n);
            (dot(d, n) < 0.0 && t > 1e-9).then_some(t)
        };
        let (t, floor) = match (meet(floor_normal, -FLOOR), meet(wall_normal, -WALL)) {
            (Some(f), Some(w)) => (f.min(w), f < w),
            (Some(f), None) => (f, true),
            (None, Some(w)) => (w, false),
            (None, None) => return None,
        };
        Some((std::array::from_fn::<f64, 3, _>(|i| o[i] + t * d[i]), floor))
    };
    let curr = camera(false, 0);
    let p = curr.m_proj.map(f64::from);
    let (a, b, m22, m32) = (p[0], p[5], p[10], p[14]);
    let [width, height] = SIZE.map(f64::from);
    let pixels: Vec<_> = (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
        .map(|(x, y)| {
            let ndc = [
                (f64::from(x) + 0.5) / width * 2.0 - 1.0,
                1.0 - (f64::from(y) + 0.5) / height * 2.0,
            ];
            let ray = [ndc[0] / a, ndc[1] / b, 1.0];
            let (point, floor) = trace([0.0; 3], ray).unwrap();
            (ray, point, floor)
        })
        .collect();
    let mut normals = Vec::new();
    let mut roughness = Vec::new();
    let mut color = Vec::new();
    let mut depths = Vec::new();
    for (i, &(_, point, floor)) in pixels.iter().enumerate() {
        let normal = if floor { floor_normal } else { wall_normal };
        normals.extend(half(&[
            normal[0] as f32,
            normal[1] as f32,
            normal[2] as f32,
            0.0,
        ]));
        roughness.push(if floor { 255 } else { 0 });
        let texel = [i as u32 % SIZE[0], i as u32 / SIZE[0]];
        color.extend(half(&[texel[0] as f32, texel[1] as f32, 0.0, 1.0]));
        depths.push(((point[2] * m22 + m32) / point[2]) as f32);
    }
    let output = ssr_radiance(
        &device, &queue, &curr, &depths, &normals, &roughness, &color,
    );
    let mut checked = 0;
    for (&(ray, point, floor), read) in pixels.iter().zip(&output) {
        if floor || read[3] == 0.0 {
            continue;
        }
        let length = dot(ray, ray).sqrt();
        let view = ray.map(|r| r / length);
        let mirror: [f64; 3] =
            std::array::from_fn(|i| view[i] - 2.0 * dot(view, wall_normal) * wall_normal[i]);
        let (hit, hit_floor) = trace(point, mirror).unwrap();
        let expected = [
            (hit[0] * a / hit[2] + 1.0) / 2.0 * width,
            (1.0 - hit[1] * b / hit[2]) / 2.0 * height,
        ]
        .map(f64::floor);
        // A mirror ray that leaves the screen within a texel of its edge may
        // take the edge texel's surface.
        if expected[0] < 1.0
            || expected[1] < 1.0
            || expected[0] > width - 2.0
            || expected[1] > height - 2.0
        {
            continue;
        }
        // Radiance is premultiplied by confidence (DFX-17).
        let texel = [read[0] / read[3], read[1] / read[3]].map(f64::from);
        // Spatial reconstruction blends in neighbouring rays, whose hits lie
        // a texel apart along the grazing floor.
        let error = [texel[0] - expected[0], texel[1] - expected[1]];
        assert!(
            hit_floor && mirror[2] < 0.0 && error.iter().all(|e| e.abs() <= 1.5),
            "mirror point {point:?} read texel {texel:?}, its mirror ray meets {hit:?}, texel {expected:?}"
        );
        checked += 1;
    }
    assert!(
        checked > 100,
        "only {checked} mirror pixels reflected the floor"
    );
}

// PROVENANCE.md DFX-54: SSR finds surfaces past a depth-hierarchy mip's
// last texel where the viewport is not a multiple of its cell. SIZE's height,
// 48, gives mip 5 one texel row; addressed as 1.5 rows of 32-pixel cells,
// rows 32-47 loaded a second row past the texture, which reads as the far
// plane under reversed depth, so a ray that had climbed to mip 5 skipped them.
// A mirror ceiling strip near the camera reflects a floor strip seen in
// exactly those rows; between them the rays pass in front of a far wall, so
// they climb to mip 5 before they reach the floor.
#[test]
fn ssr_finds_surfaces_past_a_mips_last_whole_cell() {
    let Some((device, queue)) = device() else {
        return;
    };
    // View-space planes, dot(p, n) = -distance, each up to `end` ahead: the
    // mirror ceiling 0.5 above, the floor 1 below (rows 32-47), a wall at 50.
    const CEILING: usize = 0;
    const FLOOR: usize = 1;
    const PLANES: [([f64; 3], f64, f64); 3] = [
        ([0.0, -1.0, 0.0], 0.5, 1.8),
        ([0.0, 1.0, 0.0], 1.0, 5.5),
        ([0.0, 0.0, -1.0], 50.0, f64::INFINITY),
    ];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // The nearest plane a ray from `o` along `d` meets, and which.
    let trace = |o: [f64; 3], d: [f64; 3]| {
        PLANES
            .iter()
            .enumerate()
            .filter_map(|(i, &(n, distance, end))| {
                let t = (-distance - dot(o, n)) / dot(d, n);
                let point: [f64; 3] = std::array::from_fn(|j| o[j] + t * d[j]);
                (dot(d, n) < 0.0 && t > 1e-9 && point[2] <= end).then_some((t, point, i))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, point, i)| (point, i))
    };
    let curr = camera(true, 0);
    let p = curr.m_proj.map(f64::from);
    let (a, b, m22, m32) = (p[0], p[5], p[10], p[14]);
    let [width, height] = SIZE.map(f64::from);
    let pixels: Vec<_> = (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
        .map(|(x, y)| {
            let ndc = [
                (f64::from(x) + 0.5) / width * 2.0 - 1.0,
                1.0 - (f64::from(y) + 0.5) / height * 2.0,
            ];
            let ray = [ndc[0] / a, ndc[1] / b, 1.0];
            let (point, plane) = trace([0.0; 3], ray).unwrap();
            (ray, point, plane)
        })
        .collect();
    let mut normals = Vec::new();
    let mut roughness = Vec::new();
    let mut color = Vec::new();
    let mut depths = Vec::new();
    for (i, &(_, point, plane)) in pixels.iter().enumerate() {
        let normal = PLANES[plane].0;
        normals.extend(half(&[
            normal[0] as f32,
            normal[1] as f32,
            normal[2] as f32,
            0.0,
        ]));
        roughness.push(if plane == CEILING { 0 } else { 255 });
        let texel = [i as u32 % SIZE[0], i as u32 / SIZE[0]];
        color.extend(half(&[texel[0] as f32, texel[1] as f32, 0.0, 1.0]));
        depths.push(((point[2] * m22 + m32) / point[2]) as f32);
    }
    let output = ssr_radiance(
        &device, &queue, &curr, &depths, &normals, &roughness, &color,
    );
    let mut checked = 0;
    for (&(ray, point, plane), read) in pixels.iter().zip(&output) {
        if plane != CEILING || read[3] == 0.0 {
            continue;
        }
        let length = dot(ray, ray).sqrt();
        let view = ray.map(|r| r / length);
        let normal = PLANES[CEILING].0;
        let mirror: [f64; 3] =
            std::array::from_fn(|i| view[i] - 2.0 * dot(view, normal) * normal[i]);
        let (hit, hit_plane) = trace(point, mirror).unwrap();
        let expected = [
            (hit[0] * a / hit[2] + 1.0) / 2.0 * width,
            (1.0 - hit[1] * b / hit[2]) / 2.0 * height,
        ]
        .map(f64::floor);
        // Radiance is premultiplied by confidence (DFX-17).
        let texel = [read[0] / read[3], read[1] / read[3]].map(f64::from);
        // Spatial reconstruction blends in neighbouring rays, as in DFX-39's test.
        let error = [texel[0] - expected[0], texel[1] - expected[1]];
        assert!(
            hit_plane == FLOOR && error.iter().all(|e| e.abs() <= 1.5),
            "ceiling point {point:?} read texel {texel:?}, its mirror ray meets {hit:?}, texel {expected:?}"
        );
        checked += 1;
    }
    assert!(
        checked > 200,
        "only {checked} ceiling pixels reflected the floor"
    );
}

// PROVENANCE.md DFX-39: a ray towards the camera from a surface nearer than
// its unit length, which ends behind the camera, is traced along its own
// projection: the screen-space direction runs the way a point stepped a
// little along the ray projects, not mirrored, also with the near plane left
// at 0. A ray away from the camera keeps that direction too.
#[test]
fn ssr_rays_towards_the_camera_are_projected_in_front_of_it() {
    let Some((device, queue)) = device() else {
        return;
    };
    let origin = [0.1f32, -0.05, 0.5];
    let normalize = |v: [f32; 3]| {
        let length = v.iter().map(|c| c * c).sum::<f32>().sqrt();
        v.map(|c| c / length)
    };
    let rays = [[0.3f32, 0.2, -1.0], [0.3, 0.2, 1.0]].map(normalize);
    for reversed in [false, true] {
        let camera = camera(reversed, 0);
        let m = camera.m_proj;
        // Column-vector perspective (columns listed), D3D texture UV.
        let project = |p: [f32; 3]| {
            let clip: [f32; 4] = std::array::from_fn(|r| {
                m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]
            });
            [
                0.5 + 0.5 * clip[0] / clip[3],
                0.5 - 0.5 * clip[1] / clip[3],
                clip[2] / clip[3],
            ]
        };
        let wgsl = |v: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", v[0], v[1], v[2]);
        let matrix = m.map(|v| format!("{v:?}")).join(", ");
        let mut source = sgl_post_fx::shaders::shader_source("PostFX_Common.fxh", &[]);
        source.push_str(&format!(
            "@group(0) @binding(0) var<storage, read_write> results: array<vec4<f32>>;
@compute @workgroup_size(1) fn main() {{
    let proj = mat4x4<f32>({matrix});
    let origin = {origin};
    let origin_ss = ProjectPosition(origin, proj);
    results[0] = vec4<f32>(ProjectDirection(origin, {towards}, origin_ss, proj, {near:?}), 0.0);
    results[1] = vec4<f32>(ProjectDirection(origin, {away}, origin_ss, proj, {near:?}), 0.0);
    results[2] = vec4<f32>(ProjectDirection(origin, {towards}, origin_ss, proj, 0.0), 0.0);
}}
",
            origin = wgsl(origin),
            towards = wgsl(rays[0]),
            away = wgsl(rays[1]),
            near = camera.f_near_plane_z,
        ));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 48,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: output.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 48);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = readback.get_mapped_range(..).unwrap();
        let result: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        let start = project(origin);
        // The third is the first with the near plane left at 0.
        for (ray, traced) in [rays[0], rays[1], rays[0]].iter().zip(result) {
            // A point 1 mm along the ray, in front of the camera.
            let step = project(std::array::from_fn(|i| origin[i] + 1e-3 * ray[i]));
            let expected = normalize(std::array::from_fn(|i| step[i] - start[i]));
            let traced = normalize([traced[0], traced[1], traced[2]]);
            let cosine: f32 = (0..3).map(|i| expected[i] * traced[i]).sum();
            assert!(
                cosine > 0.999,
                "reversed {reversed}, ray {ray:?}: traced {traced:?}, its projection runs {expected:?}"
            );
        }
    }
}

// PROVENANCE.md DFX-40: a roughness-0 surface reflects along the mirror
// direction with a finite PDF, including at the blue noise's largest value
// (unorm 1.0) and where its mapped normal faces away from the viewer; a
// rough surface seen exactly along its normal at that value samples a
// finite ray too.
#[test]
fn ssr_roughness_zero_reflection_rays_are_finite() {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = device() else {
        return;
    };
    let normalize = |v: [f32; 3]| {
        let length = v.iter().map(|c| c * c).sum::<f32>().sqrt();
        v.map(|c| c / length)
    };
    // The direction to the viewer, and a normal facing it and one facing away.
    let view = normalize([0.1, 0.2, -1.0]);
    let normals = [normalize([0.3, -0.2, -1.0]), normalize([0.2, 0.1, 1.0])];
    let mut source = sgl_post_fx::shaders::shader_source(
        "SSR_ComputeIntersection.fx",
        &[
            ("SUPPORTED_SHADER_SRV", "1"),
            ("SSR_OPTION_INVERTED_DEPTH", "0"),
            ("SSR_OPTION_PREVIOUS_FRAME", "0"),
            ("SSR_OPTION_HALF_RESOLUTION", "0"),
        ],
    );
    let wgsl = |v: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", v[0], v[1], v[2]);
    source.push_str(&format!(
        "@group(0) @binding(8) var<storage, read_write> results: array<vec4<f32>>;
@compute @workgroup_size(1) fn main() {{
    results[0] = SampleReflectionVector({view}, {facing}, 0.0, vec2<i32>(0));
    results[1] = SampleReflectionVector({view}, {away}, 0.0, vec2<i32>(0));
    results[2] = SampleReflectionVector(vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, -1.0), 0.5, vec2<i32>(0));
}}
",
        view = wgsl(view),
        facing = wgsl(normals[0]),
        away = wgsl(normals[1]),
    ));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // An unbiased sample, so the noise's second value reaches the sampler.
    let attribs = ScreenSpaceReflectionAttribs {
        ggx_importance_sample_bias: 0.0,
        ..Default::default()
    };
    let attribs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&attribs),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // The blue noise's format, at its largest second value.
    let noise = texture(&device, &queue, wgpu::TextureFormat::Rg8Unorm, &[128, 255]);
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 48,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 48,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 1,
                resource: attribs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&noise),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 48);
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = readback.get_mapped_range(..).unwrap();
    let result: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    for (case, ray) in ["facing", "facing away", "rough, along its normal"]
        .iter()
        .zip(result)
    {
        assert!(
            ray.iter().all(|v| v.is_finite()),
            "{case}: direction and PDF {ray:?}"
        );
    }
    // The mirror direction about the facing normal.
    let n_dot_v: f32 = (0..3).map(|i| normals[0][i] * view[i]).sum();
    let mirror: [f32; 3] = std::array::from_fn(|i| 2.0 * n_dot_v * normals[0][i] - view[i]);
    let ray = result[0];
    assert!(
        (0..3).all(|i| (ray[i] - mirror[i]).abs() < 1e-4),
        "roughness 0 traced {ray:?}, its mirror direction is {mirror:?}"
    );
}

/// IEEE binary16 +infinity: a scene texel brighter than the format holds.
/// Defect (#792): a resolve that creates radiance at an edge in motion. The
/// bicubic history fetch's negative lobes over- and undershoot a step read
/// between texels, and the variance box it is then clipped to can extend
/// past the neighbourhood's levels, so the overshoot survives. Oracle: the
/// convexity of a resolve over its samples. A step of two levels, still
/// for its first frame (the placeholder copies it, DFX-47) and then
/// reprojected by 0.37 of a pixel a frame, gives the resolve nothing but
/// those two levels, in its history and in its current frame alike, so
/// every output lies between them, within its own half-float store (one
/// step), under both rectifications that read history bicubically.
#[test]
fn taa_reprojecting_a_step_by_a_fraction_of_a_pixel_stays_within_its_levels() {
    let Some((device, queue)) = device() else {
        return;
    };
    // The levels as the RGBA16F colour stores them (`half` truncates).
    let [low, high] = [0.05f32, 0.5].map(|v| f32::from_bits(v.to_bits() & !0x1fff));
    let colour: Vec<u8> = (0..SIZE[0] * SIZE[1])
        .flat_map(|i| {
            let v = if i % SIZE[0] < SIZE[0] / 2 { low } else { high };
            half(&[v, v, v, 1.0])
        })
        .collect();
    // 0.37 of a pixel a frame in NDC x (two units across the width).
    let shift = 2. * 0.37 / SIZE[0] as f32;
    let step = 2f32.powi(-10);
    let mut failures = Vec::new();
    for flags in [
        temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER,
        temporal_anti_aliasing::FeatureFlags(
            temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER.0
                | temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY.0,
        ),
    ] {
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut taa = TemporalAntiAliasing::new(&device);
        let color = texels(&device, &queue, wgpu::TextureFormat::Rgba16Float, &colour);
        // No depth motion, and valid (Z and W), which the adaptive flag reads.
        let motions = [0., shift].map(|x| {
            texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[x, 0.0, 0.0, 1.0]),
            )
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(&device, &mut encoder, 0.05);
        let previous_depth = depth(&device, &mut encoder, 0.05);
        let camera = camera(true, 0);
        let mut extremes = [f32::MAX, f32::MIN];
        for index in 0..4u32 {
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
                curr_depth_buffer_srv: &current_depth,
                prev_depth_buffer_srv: &previous_depth,
                curr_camera: Some(&camera),
                prev_camera: Some(&camera),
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
                motion_vectors_srv: &motions[usize::from(index > 0)],
                responsive_masks: &[],
                neighborhood_motion: None,
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
            queue.submit([std::mem::replace(
                &mut encoder,
                device.create_command_encoder(&Default::default()),
            )
            .finish()]);
            for texel in read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0)) {
                for &c in &texel[..3] {
                    extremes = [extremes[0].min(c), extremes[1].max(c)];
                }
            }
        }
        if extremes[0] < low * (1. - step) || extremes[1] > high * (1. + step) {
            failures.push(format!(
                "flags {flags:?}: the resolve ranged over {extremes:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "outside the step's levels {low}..={high}:\n{}",
        failures.join("\n")
    );
}

const HALF_INFINITY: [u8; 2] = 0x7c00u16.to_le_bytes();

// PROVENANCE.md DFX-46: TAA reads a scene texel of +infinity as binary16's
// largest finite value, so its tone map (`HDRToSDR`, c / (1 + c)) yields no
// inf / inf, and every output stays finite, the first frame's placeholder
// (DFX-2, DFX-47), which history then reads, included.
#[test]
fn taa_infinite_input_texel_keeps_its_output_finite() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut colour: Vec<u8> = half(&[4.0, 2.0, 1.0, 1.0])
        .into_iter()
        .cycle()
        .take(8 * (SIZE[0] * SIZE[1]) as usize)
        .collect();
    let bright = 8 * (SIZE[0] * (SIZE[1] / 2) + SIZE[0] / 2) as usize;
    for channel in 0..3 {
        colour[bright + 2 * channel..bright + 2 * channel + 2].copy_from_slice(&HALF_INFINITY);
    }
    for bits in 0..8 {
        let flags = temporal_anti_aliasing::FeatureFlags(bits);
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut taa = TemporalAntiAliasing::new(&device);
        let color = texels(&device, &queue, wgpu::TextureFormat::Rgba16Float, &colour);
        let motion = texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rg16Float,
            &half(&[0.01, 0.0]),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(&device, &mut encoder, 0.95);
        let previous_depth = depth(&device, &mut encoder, 0.95);
        for index in 0..4 {
            context.prepare_resources(
                &device,
                &FrameDesc {
                    index,
                    width: SIZE[0],
                    height: SIZE[1],
                    output_width: SIZE[0],
                    output_height: SIZE[1],
                },
                post_fx_context::FeatureFlags::NONE,
            );
            taa.prepare_resources(&device, &mut encoder, &context, flags, 0);
            let curr = camera(false, index);
            let prev = camera(false, index.saturating_sub(1));
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: &current_depth,
                prev_depth_buffer_srv: &previous_depth,
                curr_camera: Some(&curr),
                prev_camera: Some(&prev),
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
                neighborhood_motion: None,
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
            queue.submit([std::mem::replace(
                &mut encoder,
                device.create_command_encoder(&Default::default()),
            )
            .finish()]);
            assert!(
                finite_output(&device, &queue, taa.get_accumulated_frame_srv(false, 0)),
                "non-finite output at frame {index}, flags {flags:?}"
            );
        }
    }
}

// PROVENANCE.md DFX-47: the first frame's placeholder reads the colour as the
// resolve does, so a colour format that is not filterable (RGBA32F without
// FLOAT32_FILTERABLE, as on WebGPU by default) binds on every frame.
#[test]
fn taa_first_frame_takes_an_unfilterable_colour() {
    let Some((device, queue)) = device() else {
        return;
    };
    assert!(
        !device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE),
        "the device must leave RGBA32F unfilterable"
    );
    let colour: Vec<u8> = [4.0f32, 2.0, 1.0, 1.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let color = texture(&device, &queue, wgpu::TextureFormat::Rgba32Float, &colour);
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[0.0, 0.0]),
    );
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let current_depth = depth(&device, &mut encoder, 0.95);
    let previous_depth = depth(&device, &mut encoder, 0.95);
    for index in 0..2 {
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::NONE,
        );
        taa.prepare_resources(
            &device,
            &mut encoder,
            &context,
            temporal_anti_aliasing::FeatureFlags::NONE,
            0,
        );
        let curr = camera(false, index);
        let prev = camera(false, index.saturating_sub(1));
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: &previous_depth,
            curr_camera: Some(&curr),
            prev_camera: Some(&prev),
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
            neighborhood_motion: None,
            taa_attribs: &TemporalAntiAliasingAttribs::default(),
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([std::mem::replace(
            &mut encoder,
            device.create_command_encoder(&Default::default()),
        )
        .finish()]);
        if let Some(error) = pollster::block_on(validation.pop()) {
            panic!("frame {index}: {error}");
        }
    }
}

// The placeholder is a new history sample, independent of input colour alpha.
// Compare a feature change against the existing explicit-reset lifecycle, then
// change the colour so the next resolve must actually blend that sample.
#[test]
fn taa_feature_change_restarts_confidence_and_convergence() {
    let Some((device, queue)) = device() else {
        return;
    };
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[0.0, 0.0]),
    );
    let checker: Vec<[f32; 4]> = (0..SIZE[1])
        .flat_map(|y| {
            (0..SIZE[0]).map(move |x| {
                let value = if (x + y) % 2 == 0 { 0.25 } else { 0.75 };
                [value, value, value, 1.0]
            })
        })
        .collect();
    let changed_colour = texels(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(checker.as_flattened()),
    );
    for input_alpha in [0.125, 1.0] {
        let initial_colour = texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&[0.5, 0.5, 0.5, input_alpha]),
        );
        let mut effects = [
            TemporalAntiAliasing::new(&device),
            TemporalAntiAliasing::new(&device),
        ];
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(&device, &mut encoder, 0.95);
        let previous_depth = depth(&device, &mut encoder, 0.95);
        for index in 0..6 {
            context.prepare_resources(
                &device,
                &FrameDesc {
                    index,
                    width: SIZE[0],
                    height: SIZE[1],
                    output_width: SIZE[0],
                    output_height: SIZE[1],
                },
                post_fx_context::FeatureFlags::NONE,
            );
            let curr = camera(false, index);
            let prev = camera(false, index.saturating_sub(1));
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: &current_depth,
                prev_depth_buffer_srv: &previous_depth,
                curr_camera: Some(&curr),
                prev_camera: Some(&prev),
                camera_attribs_cb: None,
                pass_timestamps: None,
            });
            for (track, taa) in effects.iter_mut().enumerate() {
                // Control creates this pipeline during warm-up; the other
                // track first creates it at the feature change on frame 4.
                let flags = if track == 0 || index >= 4 {
                    temporal_anti_aliasing::FeatureFlags::BICUBIC_FILTER
                } else {
                    temporal_anti_aliasing::FeatureFlags::NONE
                };
                taa.prepare_resources(&device, &mut encoder, &context, flags, 0);
                let attribs = TemporalAntiAliasingAttribs {
                    reset_accumulation: u32::from(track == 0 && index == 4),
                    ..Default::default()
                };
                let status = taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: if index == 5 {
                        &changed_colour
                    } else {
                        &initial_colour
                    },
                    depth_buffer_srv: &current_depth,
                    motion_vectors_srv: &motion,
                    responsive_masks: &[],
                    neighborhood_motion: None,
                    taa_attribs: &attribs,
                    accumulation_buffer_idx: 0,
                    pass_timestamps: None,
                });
                if index == 4 {
                    assert_eq!(
                        status,
                        if track == 0 {
                            screen_space_reflection::PostFxExecutionStatus::Ready
                        } else {
                            screen_space_reflection::PostFxExecutionStatus::Pending
                        },
                        "the changed feature must exercise the placeholder"
                    );
                }
                // Queue writes update each effect's uniforms separately;
                // submit before the shared context is updated next frame.
                queue.submit([std::mem::replace(
                    &mut encoder,
                    device.create_command_encoder(&Default::default()),
                )
                .finish()]);
            }
            if index >= 4 {
                let reset = read_rgba16f(
                    &device,
                    &queue,
                    effects[0].get_accumulated_frame_srv(false, 0),
                );
                let changed = read_rgba16f(
                    &device,
                    &queue,
                    effects[1].get_accumulated_frame_srv(false, 0),
                );
                for (pixel, (expected, actual)) in reset.iter().zip(&changed).enumerate() {
                    for component in 0..4 {
                        assert!(
                            (expected[component] - actual[component]).abs() < 0.001,
                            "frame {index}, input alpha {input_alpha}, pixel {pixel}: explicit reset {expected:?}, feature change {actual:?}"
                        );
                    }
                    if index == 4 {
                        assert_eq!(&actual[..3], &[0.5; 3], "placeholder keeps RGB");
                    } else {
                        assert!(
                            actual[0] > 0.25 && actual[0] < 0.75 && (actual[0] - 0.5).abs() > 0.01,
                            "the resumed resolve must blend old and new colour: {actual:?}"
                        );
                        assert!(actual[3] > 0.5 && actual[3] < 0.9);
                    }
                }
            }
        }
    }
}

// PROVENANCE.md DFX-53: recreating TAA's accumulation buffers on a resize
// resets accumulation, so the next frame, though its index follows the last,
// takes the current colour (alpha 0.5) rather than resolving it against the
// zeroed history. The resolve round-trips the colour through its SDR tone map,
// which bright HDR texels do not survive at binary16 precision.
#[test]
fn taa_a_resize_resets_accumulation() {
    let Some((device, queue)) = device() else {
        return;
    };
    let colours = [
        [4.0f32, 2.0, 1.0, 1.0],
        [0.25, 0.5, 0.125, 1.0],
        [30000.0, 12000.0, 6000.0, 1.0],
    ];
    let pixels = (SIZE[0] * SIZE[1]) as usize;
    let input: Vec<[f32; 4]> = (0..pixels).map(|i| colours[i % colours.len()]).collect();
    let color = texels(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(input.as_flattened()),
    );
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[0.0, 0.0]),
    );
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let current_depth = depth(&device, &mut encoder, 0.95);
    let previous_depth = depth(&device, &mut encoder, 0.95);
    let camera = camera(false, 0);
    // Frame 1 at the full size follows frame 0 at half of it.
    for (index, [width, height]) in [(0, SIZE.map(|v| v / 2)), (1, SIZE)] {
        let frame = FrameDesc {
            index,
            width,
            height,
            output_width: width,
            output_height: height,
        };
        context.prepare_resources(&device, &frame, post_fx_context::FeatureFlags::NONE);
        taa.prepare_resources(
            &device,
            &mut encoder,
            &context,
            temporal_anti_aliasing::FeatureFlags::NONE,
            0,
        );
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: &previous_depth,
            curr_camera: Some(&camera),
            prev_camera: Some(&camera),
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
            neighborhood_motion: None,
            taa_attribs: &TemporalAntiAliasingAttribs::default(),
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([std::mem::replace(
            &mut encoder,
            device.create_command_encoder(&Default::default()),
        )
        .finish()]);
    }
    let output = read_rgba16f(&device, &queue, taa.get_accumulated_frame_srv(false, 0));
    let differing = output
        .iter()
        .zip(&input)
        .filter(|&(out, &[r, g, b, _])| *out != [r, g, b, 0.5])
        .count();
    assert_eq!(
        differing, 0,
        "{differing} of {pixels} pixels after the resize are not the current colour"
    );
}

// PROVENANCE.md DFX-46: SSR reads a reflected scene texel of +infinity as
// binary16's largest finite value, so spatial reconstruction's tone map
// (DFX-16, c / (1 + luminance)) yields no inf / inf and its inverse stays
// within the RGBA16F targets. A mirror floor and a glossy one at y=-1, seen
// from the origin looking along +z, reflect a wall at z=8 that is +infinity
// in every texel.
#[test]
fn ssr_infinite_reflected_texels_keep_its_output_finite() {
    let Some((device, queue)) = device() else {
        return;
    };
    const WALL: f64 = 8.0;
    let [width, height] = SIZE.map(f64::from);
    let curr = camera(false, 0);
    let p = curr.m_proj.map(f64::from);
    let (a, b, m22, m32) = (p[0], p[5], p[10], p[14]);
    let mut floors = Vec::new();
    let mut normals = Vec::new();
    let mut color = Vec::new();
    let mut depths = Vec::new();
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let ndc = [
                (f64::from(x) + 0.5) / width * 2.0 - 1.0,
                1.0 - (f64::from(y) + 0.5) / height * 2.0,
            ];
            let ray = [ndc[0] / a, ndc[1] / b];
            let floor_z = if ray[1] < 0.0 {
                -1.0 / ray[1]
            } else {
                f64::INFINITY
            };
            let floor = floor_z < WALL;
            let z = floor_z.min(WALL);
            floors.push(floor);
            if floor {
                normals.extend(half(&[0.0, 1.0, 0.0, 0.0]));
                color.extend(half(&[0.5, 0.5, 0.5, 1.0]));
            } else {
                normals.extend(half(&[0.0, 0.0, -1.0, 0.0]));
                color.extend(HALF_INFINITY.repeat(3));
                color.extend(half(&[1.0]));
            }
            depths.push(((z * m22 + m32) / z) as f32);
        }
    }
    // Perceptual roughness 0 (a mirror, one ray per pixel) and 40/255, which
    // reconstruction averages over neighbouring rays.
    for floor_roughness in [0, 40] {
        let roughness: Vec<u8> = floors
            .iter()
            .map(|&floor| if floor { floor_roughness } else { 255 })
            .collect();
        let output = ssr_radiance(
            &device, &queue, &curr, &depths, &normals, &roughness, &color,
        );
        let hits = floors
            .iter()
            .zip(&output)
            .filter(|&(&floor, read)| floor && read[3] > 0.0)
            .count();
        assert!(
            hits > 200,
            "roughness {floor_roughness}: only {hits} floor pixels reflected the wall"
        );
        let bad = output
            .iter()
            .filter(|read| read.iter().any(|v| !v.is_finite()))
            .count();
        assert_eq!(
            bad, 0,
            "roughness {floor_roughness}: {bad} non-finite pixels"
        );
    }
}

/// A device that renders to R16Unorm, as `HALF_PRECISION_DEPTH` requires,
/// or `None` when the adapter cannot (or, as `device`, when none exists).
fn half_precision_depth_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    let adapter =
        match pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())) {
            Ok(adapter) => adapter,
            Err(error) => {
                assert!(
                    !required,
                    "SGL_REQUIRE_GPU is set but no adapter exists: {error}"
                );
                return None;
            }
        };
    let features = wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
        | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    let renders = adapter
        .get_texture_format_features(wgpu::TextureFormat::R16Unorm)
        .allowed_usages
        .contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
    if !adapter.features().contains(features) || !renders {
        eprintln!("skipped: the adapter cannot render to R16Unorm");
        return None;
    }
    Some(
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        }))
        .unwrap(),
    )
}

#[test]
fn toggling_half_precision_depth_recreates_the_depths() {
    let Some((device, queue)) = half_precision_depth_device() else {
        return;
    };
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let reversed = post_fx_context::FeatureFlags::REVERSED_DEPTH;
    let half = reversed | post_fx_context::FeatureFlags::HALF_PRECISION_DEPTH;
    // The flag turns on at a constant size, the frame resizes, then the flag
    // turns off at the new size.
    for (index, (flags, width, height)) in [
        (reversed, SIZE[0], SIZE[1]),
        (half, SIZE[0], SIZE[1]),
        (half, 80, 60),
        (reversed, 80, 60),
    ]
    .into_iter()
    .enumerate()
    {
        let index = index as u32;
        let mut encoder = device.create_command_encoder(&Default::default());
        let current_depth = depth(&device, &mut encoder, 0.05);
        let previous_depth = depth(&device, &mut encoder, 0.05);
        context.prepare_resources(
            &device,
            &FrameDesc {
                index,
                width,
                height,
                output_width: width,
                output_height: height,
            },
            flags,
        );
        let expected = if flags.contains(post_fx_context::FeatureFlags::HALF_PRECISION_DEPTH) {
            wgpu::TextureFormat::R16Unorm
        } else {
            wgpu::TextureFormat::R32Float
        };
        for (name, view) in [
            ("reprojected", context.get_reprojected_depth()),
            ("previous", context.get_previous_depth()),
        ] {
            assert_eq!(
                view.texture().format(),
                expected,
                "frame {index}: {name} depth"
            );
        }
        let curr = camera(true, index);
        let prev = camera(true, index.saturating_sub(1));
        // wgpu's validation panics if a pipeline targets another format.
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: &previous_depth,
            curr_camera: Some(&curr),
            prev_camera: Some(&prev),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        queue.submit([encoder.finish()]);
    }
}

// Camera source changes must bind that frame's cameras without ever writing
// inline cameras into a caller's allocation. Validation exposes a write into
// a read-only caller buffer; readback exposes silent writes into a writable one.
fn context_alternates_camera_sources(caller_usage: wgpu::BufferUsages) {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = device() else {
        return;
    };
    let identity = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let curr = CameraAttribs {
        m_view_proj_inv: identity,
        m_view_proj: identity,
        ..camera(false, 0)
    };
    let original = [curr, curr];
    let caller = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("caller camera buffer"),
        contents: bytemuck::cast_slice(&original),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC | caller_usage,
    });
    let bytes = size_of_val(&original) as u64;
    let caller_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let depth_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let sampled_depth = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var depth: texture_2d<f32>;
            @group(0) @binding(1) var<storage, read_write> output: f32;
            @compute @workgroup_size(1)
            fn main() { output = textureLoad(depth, vec2<i32>(32, 24), 0).r; }
        "#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    // Orthographic identity reconstruction makes a surface at z=.25. The
    // inline previous camera translates it by +.5 or -.125; the caller's
    // camera does not move it. These are geometric depths, not buffer contents.
    for (index, offset) in [None, Some(0.5), None, Some(-0.125)]
        .into_iter()
        .enumerate()
    {
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());
        let depth = depth(&device, &mut encoder, 0.25);
        let mut prev = curr;
        prev.m_view_proj[14] = offset.unwrap_or(0.0);
        context.prepare_resources(
            &device,
            &FrameDesc {
                index: index as u32,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::NONE,
        );
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &depth,
            prev_depth_buffer_srv: &depth,
            curr_camera: Some(&curr),
            prev_camera: Some(&prev),
            camera_attribs_cb: offset.is_none().then_some(&caller),
            pass_timestamps: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(context.get_reprojected_depth()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sampled_depth.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&sampled_depth, 0, &depth_readback, 0, 4);
        encoder.copy_buffer_to_buffer(&caller, 0, &caller_readback, 0, bytes);
        queue.submit([encoder.finish()]);
        if let Some(error) = pollster::block_on(validation.pop()) {
            panic!("camera source frame {index}: {error}");
        }
        depth_readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        caller_readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        {
            let read = depth_readback.get_mapped_range(..).unwrap();
            let z = f32::from_le_bytes(read[..4].try_into().unwrap());
            assert!(
                (z - [0.25, 0.75, 0.25, 0.125][index]).abs() < 1e-5,
                "frame {index} reprojected depth is {z}"
            );
            let read = caller_readback.get_mapped_range(..).unwrap();
            assert!(
                &*read == bytemuck::cast_slice(&original),
                "frame {index} changed caller cameras"
            );
        }
        depth_readback.unmap();
        caller_readback.unmap();
    }
}

#[test]
fn context_alternates_read_only_caller_and_inline_cameras() {
    context_alternates_camera_sources(wgpu::BufferUsages::empty());
}

#[test]
fn context_alternates_writable_caller_and_inline_cameras() {
    context_alternates_camera_sources(wgpu::BufferUsages::COPY_DST);
}

// Defect: the unchanged render-size fast path leaves the previous output
// dimensions visible to callers. An output-only resize must be reported
// immediately while preserving the render-size depth resources.
#[test]
fn context_tracks_output_only_resizes_without_rebuilding_depths() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let first = FrameDesc {
        index: 7,
        width: SIZE[0],
        height: SIZE[1],
        output_width: 128,
        output_height: 96,
    };
    let flags = post_fx_context::FeatureFlags::TEMPORAL_UPSCALING;
    context.prepare_resources(&device, &first, flags);
    let depth = context.get_reprojected_depth().clone();
    let previous = context.get_previous_depth().clone();
    let resized = FrameDesc {
        index: 8,
        output_width: 192,
        output_height: 108,
        ..first
    };
    context.prepare_resources(&device, &resized, flags);
    assert_eq!(*context.get_frame_desc(), resized);
    assert_eq!(
        context.get_reprojected_depth(),
        &depth,
        "output resize keeps the render-size depth resource"
    );
    assert_eq!(
        context.get_previous_depth(),
        &previous,
        "output resize keeps the render-size previous depth resource"
    );
}

/// PROVENANCE.md DFX-64. Defect: the reprojected depth of a texel taken at a
/// point beside the surface the texel holds. The matrices carry their
/// frame's jitter, so a depth texel's centre unprojects to its own surface;
/// upstream shifts it by the jitter first. Oracle, analytic: the current
/// camera stands at the origin looking along +z with a jitter of (0.5,
/// -0.25) pixels, and every texel holds a plane 2 m ahead, so pixel (x, y)
/// holds the point whose sideways view position is its NDC x less the
/// jitter's, times 2 m over the projection's scale. The previous camera
/// stood 0.3 m to the side and 0.5 m back, turned 20 degrees about the
/// vertical: the point's distance along its axis, which its height does
/// not change, gives the depth its projection writes. The context's f32
/// path agrees within a few rounding steps of a depth (under 2e-6); with
/// the shift the turn takes the half-pixel offset into depth, 1e-4 to
/// 2.5e-4 off across the screen.
#[test]
fn reprojected_depth_is_of_the_surface_a_jittered_texel_holds() {
    let Some((device, queue)) = device() else {
        return;
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var depth: texture_2d<f32>;
             @group(0) @binding(1) var<storage, read_write> output: array<f32>;
             @compute @workgroup_size(8, 8)
             fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                 let size = textureDimensions(depth);
                 output[id.y * size.x + id.x] = textureLoad(depth, id.xy, 0).r;
             }"
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = u64::from(SIZE[0] * SIZE[1] * 4);
    const PLANE: f64 = 2.;
    const EYE: [f32; 3] = [0.3, 0., -0.5];
    let yaw = 20f32.to_radians();
    for reversed in [false, true] {
        let mut curr = camera(reversed, 1);
        let jitter = [2. * 0.5 / SIZE[0] as f32, -2. * -0.25 / SIZE[1] as f32];
        curr.f2_jitter = jitter;
        curr.m_proj[8] = jitter[0];
        curr.m_proj[9] = jitter[1];
        curr.m_proj_inv = inverse(curr.m_proj);
        curr.m_view_proj = curr.m_proj;
        curr.m_view_proj_inv = curr.m_proj_inv;
        let prev = moved(camera(reversed, 0), EYE, yaw);
        let depth_at = |z: f64| f64::from(curr.m_proj[10]) + f64::from(curr.m_proj[14]) / z;

        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        let plane = depth(&device, &mut encoder, depth_at(PLANE) as f32);
        context.prepare_resources(
            &device,
            &FrameDesc {
                index: 1,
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
        context.execute(&mut RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &plane,
            prev_depth_buffer_srv: &plane,
            curr_camera: Some(&curr),
            prev_camera: Some(&prev),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        let sampled = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(context.get_reprojected_depth()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sampled.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(SIZE[0] / 8, SIZE[1] / 8, 1);
        }
        encoder.copy_buffer_to_buffer(&sampled, 0, &readback, 0, bytes);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let read = readback.get_mapped_range(..).unwrap();
        let reprojected: &[f32] = bytemuck::cast_slice(&read);

        let (sin, cos) = f64::from(yaw).sin_cos();
        // The pixel furthest from its analytic depth, with both depths.
        let mut worst = (0f64, [0u32; 2], 0f32, 0f64);
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let ndc_x = 2. * (f64::from(x) + 0.5) / f64::from(SIZE[0]) - 1.;
                let side = (ndc_x - f64::from(jitter[0])) * PLANE / f64::from(curr.m_proj[0]);
                let along = sin * (side - f64::from(EYE[0])) + cos * (PLANE - f64::from(EYE[2]));
                let expected = depth_at(along);
                let got = reprojected[(y * SIZE[0] + x) as usize];
                let off = (f64::from(got) - expected).abs();
                if off > worst.0 {
                    worst = (off, [x, y], got, expected);
                }
            }
        }
        let (off, pixel, got, expected) = worst;
        assert!(
            off < 2e-6,
            "reversed={reversed}: pixel {pixel:?} reprojects to depth {got}, not its surface's {expected}"
        );
    }
}

#[path = "support/adaptive_taa.rs"]
mod adaptive_taa;

/// TAA's output after each of `frames`, each an index and a uniform
/// colour, executed and submitted in order by one effect over a still
/// camera.
fn taa_run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frames: &[(u32, [f32; 4])],
) -> Vec<Vec<[f32; 4]>> {
    let motion = texture(
        device,
        queue,
        wgpu::TextureFormat::Rg16Float,
        &half(&[0.0, 0.0]),
    );
    let mut context = PostFXContext::new(device, queue, Default::default());
    let mut taa = TemporalAntiAliasing::new(device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let current_depth = depth(device, &mut encoder, 0.95);
    let previous_depth = depth(device, &mut encoder, 0.95);
    let mut outputs = Vec::new();
    for &(index, colour) in frames {
        let color = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&colour),
        );
        let camera = camera(false, index);
        let frame = FrameDesc {
            index,
            width: SIZE[0],
            height: SIZE[1],
            output_width: SIZE[0],
            output_height: SIZE[1],
        };
        context.prepare_resources(device, &frame, post_fx_context::FeatureFlags::NONE);
        taa.prepare_resources(
            device,
            &mut encoder,
            &context,
            temporal_anti_aliasing::FeatureFlags::NONE,
            0,
        );
        context.execute(&mut RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &current_depth,
            prev_depth_buffer_srv: &previous_depth,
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
            neighborhood_motion: None,
            taa_attribs: &TemporalAntiAliasingAttribs::default(),
            accumulation_buffer_idx: 0,
            pass_timestamps: None,
        });
        queue.submit([std::mem::replace(
            &mut encoder,
            device.create_command_encoder(&Default::default()),
        )
        .finish()]);
        outputs.push(read_rgba16f(
            device,
            queue,
            taa.get_accumulated_frame_srv(false, 0),
        ));
    }
    outputs
}

// PROVENANCE.md DFX-12, DFX-50. Plausible defects: an index executed again
// restarts history (SGL3D renders a frame again with the same index when
// the one before was not finished), the repeat takes the first execution's
// output as its history, or a repeat of a frame that reset continues from
// the history the reset discarded. The oracle is equivalence: a run that
// executes an index twice, the first time with another colour, equals
// exactly the run that executes it once, from the repeat on; frames 0, 1
// and 3 are each a different colour, so history shows.
#[test]
fn a_repeated_frame_index_keeps_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    let [a, b, c, d, stray] = [
        [1.0f32, 0.5, 0.25, 1.0],
        [0.25, 1.0, 0.5, 1.0],
        [0.5, 0.25, 1.0, 1.0],
        [0.75, 0.75, 0.25, 1.0],
        [8.0, 8.0, 8.0, 1.0],
    ];
    // Frame 2 is the first to continue; frame 4 follows a skipped index 3,
    // so it resets, and so does its repeat.
    let once = taa_run(&device, &queue, &[(0, a), (1, b), (2, c), (4, d), (5, a)]);
    let twice = taa_run(
        &device,
        &queue,
        &[
            (0, a),
            (1, b),
            (2, stray),
            (2, c),
            (4, stray),
            (4, d),
            (5, a),
        ],
    );
    // A reset frame takes the current colour (alpha 0.5, as in
    // `taa_a_resize_resets_accumulation`): frame 2 must not, frame 4 must.
    let current = |colour: [f32; 4]| [colour[0], colour[1], colour[2], 0.5];
    assert!(
        once[2].iter().all(|&texel| texel != current(c)),
        "frame 2 must take history"
    );
    assert!(
        once[3].iter().all(|&texel| texel == current(d)),
        "frame 4 follows a skipped index and must reset"
    );
    for (index, once, twice) in [
        (2, &once[2], &twice[3]),
        (4, &once[3], &twice[5]),
        (5, &once[4], &twice[6]),
    ] {
        let differing = once.iter().zip(twice).filter(|(a, b)| a != b).count();
        assert_eq!(
            differing, 0,
            "frame {index}: {differing} pixels differ from the run without the repeat"
        );
    }
}
