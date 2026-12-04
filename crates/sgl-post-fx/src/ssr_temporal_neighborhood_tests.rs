//! #314: production reconstruction/temporal passes must not treat skipped
//! pixels from an older frame as current evidence. Ray radiance is supplied
//! at the reconstruction boundary, independent of traversal and hit geometry.
use super::*;
use crate::{CameraAttribs, post_fx_context::FrameDesc};
pub(super) const SIZE: [u32; 2] = [64, 48];
pub(super) fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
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

pub(super) fn texture(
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
pub(super) fn texels(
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
pub(super) fn depth(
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

pub(super) fn half(values: &[f32]) -> Vec<u8> {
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
pub(super) fn camera(reversed: bool, frame_index: u32) -> CameraAttribs {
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

/// The product `a b` of column-major matrices.
fn multiply(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    std::array::from_fn(|i| (0..4).map(|k| a[k * 4 + i % 4] * b[i / 4 * 4 + k]).sum())
}

/// A turn by `yaw` radians about the vertical axis, which takes +z toward
/// +x, then a move by `offset`: column-major.
fn rigid(yaw: f32, offset: [f32; 3]) -> [f32; 16] {
    let (sin, cos) = yaw.sin_cos();
    [
        cos, 0., -sin, 0., 0., 1., 0., 0., sin, 0., cos, 0., offset[0], offset[1], offset[2], 1.,
    ]
}

/// Where the previous frame's camera stood: at `eye` in this frame's view
/// space, turned by `yaw` from this frame's camera, with its near plane at
/// `near`, `depth` throughout its depth buffer, and `motion` (NDC x) and
/// `depth_motion` (previous minus current camera Z, `None` where invalid,
/// as for a surface behind the previous camera) throughout this frame's
/// motion vectors.
#[derive(Clone, Copy)]
struct Previous {
    eye: [f32; 3],
    yaw: f32,
    near: f32,
    depth: f32,
    motion: f32,
    depth_motion: Option<f32>,
}

/// `camera` standing at `previous.eye`, turned by `previous.yaw`.
fn moved(camera: CameraAttribs, previous: Previous) -> CameraAttribs {
    let world_from_view = rigid(previous.yaw, previous.eye);
    let view_from_world = multiply(
        rigid(-previous.yaw, [0.; 3]),
        rigid(0., previous.eye.map(|c| -c)),
    );
    CameraAttribs {
        f4_position: [previous.eye[0], previous.eye[1], previous.eye[2], 1.],
        m_view: view_from_world,
        m_view_inv: world_from_view,
        m_view_proj: multiply(camera.m_proj, view_from_world),
        m_view_proj_inv: multiply(world_from_view, camera.m_proj_inv),
        ..camera
    }
}

/// `camera` with its projection jittered by `jitter` (NDC), as a jittered
/// frame rasterizes: the matrices carry the jitter and `f2_jitter` states
/// it.
pub(super) fn jittered(camera: CameraAttribs, jitter: [f32; 2]) -> CameraAttribs {
    let shift = |by: [f32; 2]| {
        let mut m = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        m[12] = by[0];
        m[13] = by[1];
        m
    };
    let proj = multiply(shift(jitter), camera.m_proj);
    let proj_inv = multiply(camera.m_proj_inv, shift(jitter.map(|j| -j)));
    CameraAttribs {
        f2_jitter: jitter,
        m_proj: proj,
        m_proj_inv: proj_inv,
        m_view_proj: multiply(proj, camera.m_view),
        m_view_proj_inv: multiply(camera.m_view_inv, proj_inv),
        ..camera
    }
}

/// `camera` standing at `eye` in the current view, facing the same way.
pub(super) fn standing_at(camera: CameraAttribs, eye: [f32; 3]) -> CameraAttribs {
    moved(
        camera,
        Previous {
            eye,
            yaw: 0.,
            near: 0.,
            depth: 0.,
            motion: 0.,
            depth_motion: None,
        },
    )
}

pub(super) fn read_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
) -> Vec<[f32; 4]> {
    let texture = view.texture();
    // Rgba16Float, or Rg16Float with its other channels read as zero.
    let channels = usize::from(texture.format().components());
    let texel_bytes = 2 * channels as u32;
    let stride =
        (texture.width() * texel_bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * texture.height()),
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
        } else if exponent == 31 {
            if mantissa == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        } else {
            sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
        }
    };
    (0..texture.height())
        .flat_map(|y| (0..texture.width()).map(move |x| (y * stride + x * texel_bytes) as usize))
        .map(|at| {
            std::array::from_fn(|c| {
                if c < channels {
                    half(u16::from_le_bytes([
                        bytes[at + 2 * c],
                        bytes[at + 2 * c + 1],
                    ]))
                } else {
                    0.0
                }
            })
        })
        .collect()
}

pub(super) fn depth_values(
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

#[test]
fn departed_reflections_cannot_support_current_dark_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    let normal = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, -1.0, 0.0]),
    );
    // One-pixel horizontal surface reprojection. Constant depth and bright
    // history permit valid history; this must not become a history-reset fix.
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[2.0 / 64.0, 0.0, 0.0, 1.0]),
    );
    let mut failures = Vec::new();
    for background in [false, true] {
        for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
            let mut ssr = ScreenSpaceReflection::new(&device);
            let mut context = PostFXContext::new(&device, &queue, Default::default());
            let mut previous_depth = {
                let mut encoder = device.create_command_encoder(&Default::default());
                let result = depth(&device, &mut encoder, 0.95);
                queue.submit([encoder.finish()]);
                result
            };
            // Start dark, establish a bright silhouette, retain valid moving
            // history, then remove the silhouette twice at different borders.
            for index in 0..7 {
                let boundary = if index == 6 { 24 } else { 32 };
                let departed = matches!(index, 0 | 4 | 6);
                let bright = matches!(index, 1 | 2 | 5);
                let supported_history = index == 3;
                let mut encoder = device.create_command_encoder(&Default::default());
                let scene_depth = depth_values(
                    &device,
                    &queue,
                    &mut encoder,
                    &(0..48)
                        .flat_map(|_| {
                            (0..64).map(|x| {
                                if background && departed && x >= boundary {
                                    1.0
                                } else {
                                    0.95
                                }
                            })
                        })
                        .collect::<Vec<_>>(),
                );
                let material = texels(
                    &device,
                    &queue,
                    wgpu::TextureFormat::R8Unorm,
                    &(0..48)
                        .flat_map(|_| {
                            (0..64).map(|x| {
                                if !background && departed && x >= boundary {
                                    230
                                } else {
                                    0
                                }
                            })
                        })
                        .collect::<Vec<_>>(),
                );
                context.prepare_resources(
                    &device,
                    &FrameDesc {
                        index,
                        width: 64,
                        height: 48,
                        output_width: 64,
                        output_height: 48,
                    },
                    post_fx_context::FeatureFlags::NONE,
                );
                ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
                ssr.prepare_shaders_and_pso(&device);
                let current_camera = camera(false, index);
                let previous_camera = camera(false, index.saturating_sub(1));
                context.execute(&mut post_fx_context::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &scene_depth,
                    prev_depth_buffer_srv: &previous_depth,
                    curr_camera: Some(&current_camera),
                    prev_camera: Some(&previous_camera),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                // Intersections at this boundary are exact black/white samples.
                // Zero ray length makes reconstruction's minimum weight apply;
                // no duplicated BRDF, clamp, reprojection, or variance math.
                let ray_width = if flags == FeatureFlags::NONE { 64 } else { 32 };
                let ray_height = if flags == FeatureFlags::NONE { 48 } else { 24 };
                let input = (0..ray_height)
                    .flat_map(|_| {
                        (0..ray_width).flat_map(|x| {
                            let value =
                                if bright || (supported_history && x != (31 * ray_width / 64)) {
                                    1.0
                                } else {
                                    0.0
                                };
                            half(&[value, value, value, 1.0])
                        })
                    })
                    .collect::<Vec<_>>();
                use wgpu::util::DeviceExt;
                ssr.resources.as_mut().unwrap().radiance = device
                    .create_texture_with_data(
                        &queue,
                        &wgpu::TextureDescriptor {
                            label: None,
                            size: wgpu::Extent3d {
                                width: ray_width,
                                height: ray_height,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba16Float,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        },
                        wgpu::util::TextureDataOrder::LayerMajor,
                        &input,
                    )
                    .create_view(&Default::default());
                let attribs = ScreenSpaceReflectionAttribs {
                    temporal_radiance_stability_factor: 0.95,
                    ..Default::default()
                };
                let mut render = RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &normal,
                    depth_buffer_srv: &scene_depth,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &attribs,
                    pass_timestamps: None,
                    reset_accumulation: false,
                    frame_time: 1.0 / 60.0,
                };
                ssr.update_constant_buffer(&render, false);
                ssr.compute_stencil_mask_and_extract_roughness(&mut render);
                ssr.compute_downsampled_stencil_mask(&mut render);
                ssr.classify_denoiser_tiles(&mut render);
                ssr.compute_spatial_reconstruction(&mut render);
                ssr.compute_temporal_accumulation(&mut render);
                queue.submit([encoder.finish()]);
                let resolved = read_rgba16f(&device, &queue, &ssr.resources().resolved_radiance);
                let temporal = read_rgba16f(
                    &device,
                    &queue,
                    &ssr.resources().radiance_history[(index & 1) as usize],
                );
                let edge = (24 * 64 + boundary - 1) as usize;
                println!(
                    "background={background} {flags:?} frame={index}: active resolved={} inactive neighbor={} temporal edge={}",
                    resolved[edge][0],
                    resolved[edge + 1][0],
                    temporal[edge][0]
                );
                if departed && temporal[edge][0].abs() > 0.001 {
                    failures.push(format!(
                        "{background} {flags:?} frame{index}: dark edge retains {}",
                        temporal[edge][0]
                    ));
                }
                // Sample inside the black ray's footprint. A half-resolution
                // ray covers two full-size pixels; its center differs from the
                // full-resolution silhouette boundary checked above.
                let history_pixel = if flags == FeatureFlags::HALF_RESOLUTION {
                    24 * 64 + 30
                } else {
                    edge
                };
                if supported_history
                    && temporal[history_pixel][0] <= resolved[history_pixel][0] + 0.01
                {
                    failures.push(format!(
                        "valid moving history lost: resolved={} temporal={}",
                        resolved[history_pixel][0], temporal[history_pixel][0]
                    ));
                }
                previous_depth = scene_depth;
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Texels of an R16Float or R32Float view (normal and zero halves only).
pub(super) fn read_scalar(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
) -> Vec<f32> {
    let texture = view.texture();
    let texel_bytes = if texture.format() == wgpu::TextureFormat::R32Float {
        4
    } else {
        2
    };
    let stride = (SIZE[0] * texel_bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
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
    (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (y * stride + x * texel_bytes) as usize))
        .map(|at| {
            if texel_bytes == 4 {
                return f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            }
            let h = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            let exponent = i32::from((h >> 10) & 0x1f);
            let mantissa = f32::from(h & 0x3ff);
            if exponent == 0 {
                mantissa * 2f32.powi(-24)
            } else {
                (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
            }
        })
        .collect()
}

// PROVENANCE.md DFX-25: the resolved depth the temporal pass reprojects by is
// the depth of the reflection's virtual point, the hit distance beyond the
// surface along the view ray (AMD's FFX_DNSR_Reflections_GetHitPositionReprojection).
// The oracle builds that point with vector maths and projects it through the
// camera's matrix; upstream's formula, which took the camera-to-surface
// distance plus the hit distance as camera Z, lands about 30 % further at the
// 41° off-axis pixel checked here.
#[test]
fn resolved_depth_is_the_virtual_point_along_the_view_ray() {
    let Some((device, queue)) = device() else {
        return;
    };
    // Reuse the effect across convention changes at unchanged dimensions.
    // At 50 m, conventional binary16 device depth loses metres. The expected
    // virtual point comes from the plane/ray geometry, independent of the
    // format and the production shader's depth conversion.
    let mut ssr = ScreenSpaceReflection::new(&device);
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        for (index, reversed) in [false, true, false].into_iter().enumerate() {
            let (plane_z, hit_distance) = (50.0f32, 4.0f32);
            let camera = camera(reversed, index as u32);
            let proj = camera.m_proj;
            // Column-vector convention, columns listed: clip = proj * (v, 1).
            let project = |v: [f32; 3]| -> f32 {
                let clip = |row: usize| {
                    proj[row] * v[0] + proj[4 + row] * v[1] + proj[8 + row] * v[2] + proj[12 + row]
                };
                clip(2) / clip(3)
            };
            let pixel = [62u32, 46u32];
            // The pixel centre's view ray, through UV (x + 0.5) / size, NDC y up.
            let ndc = [
                2.0 * (pixel[0] as f32 + 0.5) / SIZE[0] as f32 - 1.0,
                1.0 - 2.0 * (pixel[1] as f32 + 0.5) / SIZE[1] as f32,
            ];
            let surface = [
                ndc[0] * plane_z / proj[0],
                ndc[1] * plane_z / proj[5],
                plane_z,
            ];
            let distance = surface.iter().map(|c| c * c).sum::<f32>().sqrt();
            let virtual_point = surface.map(|c| c + hit_distance * c / distance);
            let expected_z = virtual_point[2];
            // The mirror direction at that pixel off the plane (normal -z), so the
            // reconstruction's BRDF weight is well above its 1e-6 floor.
            let mirror = [surface[0], surface[1], -surface[2]].map(|c| c / distance);
            let normal = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0.0, 0.0, -1.0, 0.0]),
            );
            let motion = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0.0, 0.0, 0.0, 1.0]),
            );
            let material = texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[26]);
            let mut encoder = device.create_command_encoder(&Default::default());
            let scene_depth = depth(&device, &mut encoder, project(surface));
            context.prepare_resources(
                &device,
                &FrameDesc {
                    index: index as u32,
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
            ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
            ssr.prepare_shaders_and_pso(&device);
            context.execute(&mut post_fx_context::RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: &scene_depth,
                prev_depth_buffer_srv: &scene_depth,
                curr_camera: Some(&camera),
                prev_camera: Some(&camera),
                camera_attribs_cb: None,
                pass_timestamps: None,
            });
            // The rays' direction scaled by their length, PDF 1, at the
            // reconstruction boundary.
            ssr.resources.as_mut().unwrap().ray_direction_pdf = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[
                    mirror[0] * hit_distance,
                    mirror[1] * hit_distance,
                    mirror[2] * hit_distance,
                    1.0,
                ]),
            );
            // Confident hits: DFX-29 reconstructs only tiles with one.
            ssr.resources.as_mut().unwrap().radiance = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[1.0, 1.0, 1.0, 1.0]),
            );
            let attribs = ScreenSpaceReflectionAttribs::default();
            let mut render = RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                post_fx_context: &mut context,
                color_buffer_srv: &normal,
                depth_buffer_srv: &scene_depth,
                normal_buffer_srv: &normal,
                material_buffer_srv: &material,
                motion_vectors_srv: &motion,
                ssr_attribs: &attribs,
                pass_timestamps: None,
                reset_accumulation: false,
                frame_time: 1.0 / 60.0,
            };
            ssr.update_constant_buffer(&render, false);
            ssr.compute_stencil_mask_and_extract_roughness(&mut render);
            ssr.compute_downsampled_stencil_mask(&mut render);
            ssr.classify_denoiser_tiles(&mut render);
            ssr.compute_spatial_reconstruction(&mut render);
            ssr.compute_temporal_accumulation(&mut render);
            queue.submit([encoder.finish()]);
            let resolved = read_scalar(&device, &queue, &ssr.resources().resolved_depth)
                [(pixel[1] * SIZE[0] + pixel[0]) as usize];
            // Unproject the readback using double precision so the oracle does not
            // repeat the shader's f32 cancellation. Both finite depth conventions use
            // the same perspective relationship z = m32 / (device_depth - m22).
            let resolved_z = f64::from(proj[14]) / (f64::from(resolved) - f64::from(proj[10]));
            assert!(
                (resolved_z - f64::from(expected_z)).abs() <= 0.1,
                "{flags:?}, reversed={reversed}: resolved {resolved_z} m, virtual point {expected_z} m"
            );
        }
    }
}

// #645: a miss stores its traced endpoint, including HALF_MAX past the far
// plane. That endpoint must not move a real reflection's virtual point.
// Inputs are supplied at the intersection/reconstruction boundary, then the
// production stencil and reconstruction passes execute on the GPU. The
// oracle projects a geometric point, without reproducing the shader's depth
// formula or Poisson sampling/BRDF weights.
#[test]
fn missed_rays_do_not_move_the_reflections_virtual_point() {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = device() else {
        return;
    };
    let camera = camera(true, 0);
    let project = |point: [f32; 3]| {
        let clip = |row: usize| {
            camera.m_proj[row] * point[0]
                + camera.m_proj[4 + row] * point[1]
                + camera.m_proj[8 + row] * point[2]
                + camera.m_proj[12 + row]
        };
        clip(2) / clip(3)
    };
    let normal = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0., 0., -1., 0.]),
    );
    let material = texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[50]);
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0., 0., 0., 1.]),
    );
    let reconstruct = |flags: FeatureFlags, confidence: f32, miss_distance: f32| {
        let mut ssr = ScreenSpaceReflection::new(&device);
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        let scene_depth = depth(&device, &mut encoder, project([0., 0., 2.]));
        context.prepare_resources(
            &device,
            &FrameDesc {
                index: 0,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
        ssr.prepare_shaders_and_pso(&device);
        context.execute(&mut post_fx_context::RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &scene_depth,
            prev_depth_buffer_srv: &scene_depth,
            curr_camera: Some(&camera),
            prev_camera: Some(&camera),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        let [width, height] = if flags.contains(FeatureFlags::HALF_RESOLUTION) {
            [SIZE[0] / 2, SIZE[1] / 2]
        } else {
            SIZE
        };
        let rays = |radiance: bool| {
            let data: Vec<u8> = (0..height)
                .flat_map(|_| {
                    (0..width).flat_map(|x| {
                        // Alternating ray columns provide mixed neighbourhoods at
                        // both resolutions. Every hit reflected the same white
                        // surface 3 m away, with premultiplied confidence (DFX-17).
                        let hit = x % 2 == 0 && confidence > 0.;
                        let value = if radiance {
                            if hit { [confidence; 4] } else { [0.; 4] }
                        } else {
                            [0., 0., -if hit { 3. } else { miss_distance }, 1.]
                        };
                        half(&value)
                    })
                })
                .collect();
            device
                .create_texture_with_data(
                    &queue,
                    &wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &data,
                )
                .create_view(&Default::default())
        };
        ssr.resources.as_mut().unwrap().ray_direction_pdf = rays(false);
        ssr.resources.as_mut().unwrap().radiance = rays(true);
        let attribs = ScreenSpaceReflectionAttribs::default();
        let mut render = RenderAttributes {
            device: &device,
            queue: &queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &normal,
            depth_buffer_srv: &scene_depth,
            normal_buffer_srv: &normal,
            material_buffer_srv: &material,
            motion_vectors_srv: &motion,
            ssr_attribs: &attribs,
            pass_timestamps: None,
            reset_accumulation: false,
            frame_time: 1. / 60.,
        };
        ssr.update_constant_buffer(&render, false);
        ssr.compute_stencil_mask_and_extract_roughness(&mut render);
        ssr.compute_downsampled_stencil_mask(&mut render);
        // An active tile can contain a pixel whose complete sample kernel
        // missed. Exercise its fallback independently of tile skipping.
        ssr.resources.as_mut().unwrap().denoiser_tiles =
            texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[255]);
        ssr.compute_spatial_reconstruction(&mut render);
        queue.submit([encoder.finish()]);
        (
            read_scalar(&device, &queue, &ssr.resources().resolved_depth),
            read_rgba16f(&device, &queue, &ssr.resources().resolved_radiance),
        )
    };
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        for confidence in [1., 0.25] {
            let (short_depth, short_radiance) = reconstruct(flags, confidence, 8.);
            let (far_depth, far_radiance) = reconstruct(flags, confidence, 65504.);
            let mut mixed = 0;
            for y in 8..SIZE[1] - 8 {
                for x in 8..SIZE[0] - 8 {
                    let at = (y * SIZE[0] + x) as usize;
                    let alpha = far_radiance[at][3];
                    if alpha <= 0.001 || alpha >= confidence - 0.001 {
                        continue;
                    }
                    mixed += 1;
                    let surface = [
                        (2. * (x as f32 + 0.5) / SIZE[0] as f32 - 1.) * 2. / camera.m_proj[0],
                        (1. - 2. * (y as f32 + 0.5) / SIZE[1] as f32) * 2. / camera.m_proj[5],
                        2.,
                    ];
                    let distance = surface.iter().map(|c| c * c).sum::<f32>().sqrt();
                    let expected = project(surface.map(|c| c + 3. * c / distance));
                    for actual in [short_depth[at], far_depth[at]] {
                        assert!(
                            (actual - expected).abs() < 0.01 * expected,
                            "{flags:?}, confidence {confidence}, ({x}, {y}): depth {actual}, hit virtual point {expected}"
                        );
                    }
                    for channel in 0..4 {
                        assert!(
                            (short_radiance[at][channel] - far_radiance[at][channel]).abs() < 0.001,
                            "{flags:?}: changing a miss endpoint changed reflected radiance at ({x}, {y})"
                        );
                    }
                    // All hits are white; varying miss share may lower
                    // confidence but cannot change radiance/confidence.
                    for color in &far_radiance[at][..3] {
                        assert!(
                            (*color - alpha).abs() < 0.001,
                            "{flags:?}: reflected white light lost premultiplied confidence"
                        );
                    }
                }
            }
            assert!(
                mixed > 500,
                "{flags:?}: only {mixed} mixed hit/miss pixels exercised"
            );
        }
        let (no_hit_depth, no_hit_radiance) = reconstruct(flags, 0., 65504.);
        for (depth, radiance) in no_hit_depth.iter().zip(no_hit_radiance) {
            assert!(
                (*depth - project([0., 0., 2.])).abs() < 0.001,
                "{flags:?}: an all-miss kernel must reproject the surface, got {depth}"
            );
            assert!(
                radiance.iter().all(|c| c.abs() < 0.001),
                "{flags:?}: a miss supplied radiance"
            );
        }
    }
}

// PROVENANCE.md DFX-66: a mirror's spatial reconstruction is its own ray
// texel. Every ray texel here differs from its neighbours in radiance,
// confidence, source disagreement and length, and the production stencil
// and reconstruction passes run over a mirror plane at the perceptual
// roughnesses below the mirror threshold (0 and 2/255) and both radii,
// at full and half resolution. Each pixel must resolve exactly its own
// texel (its 2×2 block's at half resolution): that radiance, no variance,
// that disagreement where it hit, and the depth of the virtual point its
// ray length places along its view ray.
#[test]
fn a_mirror_reconstructs_its_own_ray_texel() {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = device() else {
        return;
    };
    let camera = camera(true, 0);
    let project = |point: [f32; 3]| {
        let clip = |row: usize| {
            camera.m_proj[row] * point[0]
                + camera.m_proj[4 + row] * point[1]
                + camera.m_proj[8 + row] * point[2]
                + camera.m_proj[12 + row]
        };
        clip(2) / clip(3)
    };
    let surface = |x: u32, y: u32| {
        [
            (2. * (x as f32 + 0.5) / SIZE[0] as f32 - 1.) * 2. / camera.m_proj[0],
            (1. - 2. * (y as f32 + 0.5) / SIZE[1] as f32) * 2. / camera.m_proj[5],
            2.,
        ]
    };
    let normal = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0., 0., -1., 0.]),
    );
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0., 0., 0., 1.]),
    );
    // Values exact in binary16; a quarter of the rays missed (confidence 0).
    let confidence = |x: u32, y: u32| [1., 0.5, 0.25, 0.][((5 * x + 3 * y) % 4) as usize];
    let radiance = |x: u32, y: u32| {
        let a = confidence(x, y);
        [
            ((7 * x + 13 * y) % 16) as f32 / 8. * a,
            ((3 * x + 5 * y) % 11) as f32 / 4. * a,
            ((x + 2 * y) % 5) as f32 / 2. * a,
            a,
        ]
    };
    let length = |x: u32, y: u32| 1. + ((x + 3 * y) % 7) as f32 * 0.5;
    let disagreement = |x: u32, y: u32| ((11 * x + 7 * y) % 256) as u8;
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        let scale = if flags.contains(FeatureFlags::HALF_RESOLUTION) {
            2
        } else {
            1
        };
        let [width, height] = SIZE.map(|side| side / scale);
        let grid = |texel: &dyn Fn(u32, u32) -> Vec<u8>| -> Vec<u8> {
            (0..height)
                .flat_map(|y| (0..width).flat_map(move |x| texel(x, y)))
                .collect()
        };
        let ray_texture = |format: wgpu::TextureFormat, data: &[u8]| {
            device
                .create_texture_with_data(
                    &queue,
                    &wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d {
                            width,
                            height,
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
        };
        // Each ray leaves its texel's first pixel in the mirror direction
        // off the plane (normal -z), PDF 1.
        let rays = grid(&|x, y| {
            let point = surface(x * scale, y * scale);
            let distance = point.iter().map(|c| c * c).sum::<f32>().sqrt();
            let mirror = [point[0], point[1], -point[2]].map(|c| c / distance);
            half(&[
                mirror[0] * length(x, y),
                mirror[1] * length(x, y),
                mirror[2] * length(x, y),
                1.,
            ])
        });
        for roughness in [0u8, 2] {
            for radius in [4., 8.] {
                let mut ssr = ScreenSpaceReflection::new(&device);
                let mut context = PostFXContext::new(&device, &queue, Default::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                let plane_depth = project([0., 0., 2.]);
                let scene_depth = depth(&device, &mut encoder, plane_depth);
                let material = texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[roughness]);
                context.prepare_resources(
                    &device,
                    &FrameDesc {
                        index: 0,
                        width: SIZE[0],
                        height: SIZE[1],
                        output_width: SIZE[0],
                        output_height: SIZE[1],
                    },
                    post_fx_context::FeatureFlags::REVERSED_DEPTH,
                );
                ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
                ssr.prepare_shaders_and_pso(&device);
                context.execute(&mut post_fx_context::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &scene_depth,
                    prev_depth_buffer_srv: &scene_depth,
                    curr_camera: Some(&camera),
                    prev_camera: Some(&camera),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                let resources = ssr.resources.as_mut().unwrap();
                resources.ray_direction_pdf = ray_texture(wgpu::TextureFormat::Rgba16Float, &rays);
                resources.radiance = ray_texture(
                    wgpu::TextureFormat::Rgba16Float,
                    &grid(&|x, y| half(&radiance(x, y))),
                );
                resources.source_motion_disagreement = ray_texture(
                    wgpu::TextureFormat::R8Unorm,
                    &grid(&|x, y| vec![disagreement(x, y)]),
                );
                resources.denoiser_tiles =
                    texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[255]);
                let attribs = ScreenSpaceReflectionAttribs {
                    spatial_reconstruction_radius: radius,
                    ..Default::default()
                };
                let mut render = RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &normal,
                    depth_buffer_srv: &scene_depth,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &attribs,
                    pass_timestamps: None,
                    reset_accumulation: false,
                    frame_time: 1. / 60.,
                };
                ssr.update_constant_buffer(&render, false);
                ssr.compute_stencil_mask_and_extract_roughness(&mut render);
                ssr.compute_spatial_reconstruction(&mut render);
                queue.submit([encoder.finish()]);
                let r = ssr.resources();
                let resolved = read_rgba16f(&device, &queue, &r.resolved_radiance);
                let variance = read_rgba16f(&device, &queue, &r.resolved_variance);
                let depths = read_scalar(&device, &queue, &r.resolved_depth);
                let case = format!("{flags:?}, roughness {roughness}/255, radius {radius}");
                for (x, y) in (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| (x, y))) {
                    let at = (y * SIZE[0] + x) as usize;
                    let (tx, ty) = (x / scale, y / scale);
                    let hit = confidence(tx, ty) > 0.;
                    assert_eq!(
                        resolved[at],
                        radiance(tx, ty),
                        "{case}: ({x}, {y}) did not resolve its own ray texel"
                    );
                    let expected_disagreement = if hit {
                        f32::from(disagreement(tx, ty)) / 255.
                    } else {
                        0.
                    };
                    assert!(
                        variance[at][0] == 0.
                            && (variance[at][1] - expected_disagreement).abs() < 1e-3,
                        "{case}: ({x}, {y}) variance and disagreement {:?}, expected 0 and {expected_disagreement}",
                        &variance[at][..2]
                    );
                    let expected_depth = if hit {
                        let point = surface(x, y);
                        let distance = point.iter().map(|c| c * c).sum::<f32>().sqrt();
                        project(point.map(|c| c + length(tx, ty) * c / distance))
                    } else {
                        plane_depth
                    };
                    assert!(
                        (depths[at] - expected_depth).abs() < 0.01 * expected_depth,
                        "{case}: ({x}, {y}) depth {}, its ray's virtual point {expected_depth}",
                        depths[at]
                    );
                }
            }
        }
    }
}

/// The SSR textures one denoised frame leaves, row-major at full size.
struct Denoised {
    output: Vec<[f32; 4]>,
    /// The frame's spatial reconstruction, which the temporal pass reads.
    resolved_radiance: Vec<[f32; 4]>,
    radiance_history: Vec<[f32; 4]>,
    variance_history: Vec<f32>,
}

/// One frame of SSR's denoiser over rays supplied at the reconstruction
/// boundary: a ray at `(x, y)` of the ray grid where `hit` holds found a
/// white surface with full confidence; every other ray missed. `filter`
/// gives the reconstruction radius and the bilateral sigma. With
/// `all_tiles`, every denoiser tile is active, as before DFX-29. With
/// `previous`, the previous frame's camera stood elsewhere and the surface
/// moved two screens since, as a surface behind the previous camera does;
/// without, the camera stands still.
#[allow(clippy::too_many_arguments)]
fn denoise_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ssr: &mut ScreenSpaceReflection,
    context: &mut PostFXContext,
    flags: FeatureFlags,
    filter: [f32; 2],
    index: u32,
    all_tiles: bool,
    previous: Option<Previous>,
    hit: impl Fn(u32, u32) -> bool,
) -> Denoised {
    denoise_frame_over(
        device,
        queue,
        ssr,
        context,
        flags,
        filter,
        index,
        all_tiles,
        previous,
        hit,
        |_, _| true,
    )
}

/// `denoise_frame` over a plane that is glossy where `glossy` holds and
/// rough (perceptual roughness 1, outside the reflection mask) elsewhere.
#[allow(clippy::too_many_arguments)]
fn denoise_frame_over(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ssr: &mut ScreenSpaceReflection,
    context: &mut PostFXContext,
    flags: FeatureFlags,
    filter: [f32; 2],
    index: u32,
    all_tiles: bool,
    previous: Option<Previous>,
    hit: impl Fn(u32, u32) -> bool,
    glossy: impl Fn(u32, u32) -> bool,
) -> Denoised {
    use wgpu::util::DeviceExt;
    let mut encoder = device.create_command_encoder(&Default::default());
    // A glossy plane facing the camera (perceptual roughness 0.196, which
    // gives spatial reconstruction nearly its full radius), standing still.
    let scene_depth = depth(device, &mut encoder, 0.95);
    let normal = texture(
        device,
        queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, -1.0, 0.0]),
    );
    let roughness: Vec<u8> = (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
        .map(|(x, y)| if glossy(x, y) { 50 } else { 255 })
        .collect();
    let material = texels(device, queue, wgpu::TextureFormat::R8Unorm, &roughness);
    // Motion in NDC: 4 is two screens. A still camera's surface keeps its
    // depth, validly.
    let (motion, depth_motion) = previous.map_or((0.0, Some(0.0)), |p| (p.motion, p.depth_motion));
    let motion = texture(
        device,
        queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[
            motion,
            0.0,
            depth_motion.unwrap_or(0.0),
            f32::from(u8::from(depth_motion.is_some())),
        ]),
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
        post_fx_context::FeatureFlags::NONE,
    );
    ssr.prepare_resources(device, &mut encoder, context, flags);
    ssr.prepare_shaders_and_pso(device);
    let camera = camera(false, index);
    let previous_depth = depth(device, &mut encoder, previous.map_or(0.95, |p| p.depth));
    let previous = previous.map_or(camera, |previous| {
        moved(camera_with_near(false, index, previous.near), previous)
    });
    context.execute(&mut post_fx_context::RenderAttributes {
        device,
        queue,
        device_context: &mut encoder,
        curr_depth_buffer_srv: &scene_depth,
        prev_depth_buffer_srv: &previous_depth,
        curr_camera: Some(&camera),
        prev_camera: Some(&previous),
        camera_attribs_cb: None,
        pass_timestamps: None,
    });
    let [width, height] = if flags.contains(FeatureFlags::HALF_RESOLUTION) {
        [SIZE[0] / 2, SIZE[1] / 2]
    } else {
        SIZE
    };
    let rays = |texel: &dyn Fn(u32, u32) -> [f32; 4]| {
        let data: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| half(&texel(x, y))))
            .collect();
        device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &data,
            )
            .create_view(&Default::default())
    };
    let resources = ssr.resources.as_mut().unwrap();
    // Rays 1 m long back towards the camera, PDF 1, so every sample weighs.
    resources.ray_direction_pdf = rays(&|_, _| [0.0, 0.0, -1.0, 1.0]);
    resources.radiance = rays(&|x, y| {
        if hit(x, y) { [1.0; 4] } else { [0.0; 4] }
    });
    let attribs = ScreenSpaceReflectionAttribs {
        temporal_radiance_stability_factor: 0.95,
        spatial_reconstruction_radius: filter[0],
        bilateral_cleanup_spatial_sigma_factor: filter[1],
        ..Default::default()
    };
    let mut render = RenderAttributes {
        device,
        queue,
        device_context: &mut encoder,
        post_fx_context: context,
        color_buffer_srv: &normal,
        depth_buffer_srv: &scene_depth,
        normal_buffer_srv: &normal,
        material_buffer_srv: &material,
        motion_vectors_srv: &motion,
        ssr_attribs: &attribs,
        pass_timestamps: None,
        reset_accumulation: false,
        frame_time: 1.0 / 60.0,
    };
    ssr.update_constant_buffer(&render, false);
    // DFX-12: the first frame and a frame after skipped ones reset the
    // histories, as `execute` does.
    ssr.reset_history(&mut render);
    ssr.compute_stencil_mask_and_extract_roughness(&mut render);
    ssr.compute_downsampled_stencil_mask(&mut render);
    if all_tiles {
        ssr.resources.as_mut().unwrap().denoiser_tiles =
            texture(device, queue, wgpu::TextureFormat::R8Unorm, &[255]);
    } else {
        ssr.classify_denoiser_tiles(&mut render);
    }
    ssr.compute_spatial_reconstruction(&mut render);
    ssr.compute_temporal_accumulation(&mut render);
    ssr.compute_bilateral_cleanup(&mut render);
    queue.submit([encoder.finish()]);
    let r = ssr.resources();
    let current = (index & 1) as usize;
    Denoised {
        output: read_rgba16f(device, queue, &r.output),
        resolved_radiance: read_rgba16f(device, queue, &r.resolved_radiance),
        radiance_history: read_rgba16f(device, queue, &r.radiance_history[current]),
        variance_history: read_scalar(device, queue, &r.variance_history[current]),
    }
}

/// The default reconstruction radius and bilateral sigma.
const DEFAULT_FILTER: [f32; 2] = [4.0, 0.9];
/// The widest reconstruction radius and a bilateral sigma of 2: hits reach
/// past the neighbouring tile.
const WIDE_FILTER: [f32; 2] = [8.0, 2.0];

/// The ray grid's columns that cover pixels `first` and `last`, the first
/// and last of the third denoiser tile: rays along them hit.
fn hit_columns(flags: FeatureFlags) -> impl Fn(u32, u32) -> bool {
    let scale = if flags.contains(FeatureFlags::HALF_RESOLUTION) {
        2
    } else {
        1
    };
    move |x, _| x == 16 / scale || x == 23 / scale
}

/// A checkerboard of hits and misses over the whole ray grid.
fn checkerboard(x: u32, y: u32) -> bool {
    (x + y).is_multiple_of(2)
}

/// The pixel indices of the denoiser tiles three or more from the hit
/// columns' tile, beyond the reach of these filters.
fn far_from_hit_columns() -> impl Iterator<Item = usize> {
    (0..(SIZE[0] * SIZE[1]) as usize).filter(|pixel| pixel % SIZE[0] as usize / 8 >= 5)
}

// PROVENANCE.md DFX-29: skipping the tiles where every ray in reach missed
// changes no radiance, for any reconstruction radius and bilateral sigma.
// Two frames of a checkerboard of hits fill the histories with uneven
// radiance, so the bilateral filter and the history clamp work at the tiles'
// edges; then only the first and last ray columns of one tile hit, reaching
// into the tiles on both sides. Denoising every tile is the reference. The
// wide filter reaches two tiles, which a fixed one-tile margin would miss.
#[test]
fn skipping_tiles_without_hits_changes_no_radiance() {
    let Some((device, queue)) = device() else {
        return;
    };
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        for filter in [DEFAULT_FILTER, WIDE_FILTER] {
            let run = |all_tiles| {
                let mut ssr = ScreenSpaceReflection::new(&device);
                // No fade-in, so the first frame's output is the denoised radiance.
                let mut context = PostFXContext::new(
                    &device,
                    &queue,
                    post_fx_context::CreateInfo {
                        transition_duration: 0.0,
                    },
                );
                let columns = hit_columns(flags);
                (0..3)
                    .map(|index| {
                        denoise_frame(
                            &device,
                            &queue,
                            &mut ssr,
                            &mut context,
                            flags,
                            filter,
                            index,
                            all_tiles,
                            None,
                            |x, y| {
                                if index < 2 {
                                    checkerboard(x, y)
                                } else {
                                    columns(x, y)
                                }
                            },
                        )
                    })
                    .last()
                    .unwrap()
            };
            let (skipped, reference) = (run(false), run(true));
            assert_eq!(
                skipped.output, reference.output,
                "{flags:?} {filter:?}: skipping tiles changed the denoised radiance"
            );
            assert_eq!(
                skipped.radiance_history, reference.radiance_history,
                "{flags:?} {filter:?}: skipping tiles changed the radiance history"
            );
            // The hits reach the neighbouring tiles, and with the wide filter
            // the tiles beyond them, so the checks above bite.
            let reach = if filter == WIDE_FILTER { 2 } else { 1 };
            for tile in [2 - reach, 2 + reach] {
                assert!(
                    (0..(SIZE[0] * SIZE[1]) as usize)
                        .filter(|pixel| pixel % SIZE[0] as usize / 8 == tile)
                        .any(|pixel| reference.output[pixel][3] > 0.0),
                    "{flags:?} {filter:?}: the hits must reach tile {tile} for this check to bite"
                );
            }
            for pixel in far_from_hit_columns() {
                assert_eq!(
                    skipped.variance_history[pixel], 1.0,
                    "{flags:?} {filter:?}: pixel {pixel} of a tile without hits was denoised"
                );
            }
        }
    }
}

// PROVENANCE.md DFX-29: a tile whose rays all start to miss keeps no older
// reflection. Two frames of hits everywhere fill both radiance histories;
// then only one tile's edge columns hit, and the histories of the tiles out
// of their reach hold zero radiance and variance 1 after each frame.
#[test]
fn tiles_that_stop_hitting_keep_no_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        let mut ssr = ScreenSpaceReflection::new(&device);
        // No fade-in, so the first frame's output is the denoised radiance.
        let mut context = PostFXContext::new(
            &device,
            &queue,
            post_fx_context::CreateInfo {
                transition_duration: 0.0,
            },
        );
        let columns = hit_columns(flags);
        for index in 0..4 {
            let frame = denoise_frame(
                &device,
                &queue,
                &mut ssr,
                &mut context,
                flags,
                DEFAULT_FILTER,
                index,
                false,
                None,
                |x, y| index < 2 || columns(x, y),
            );
            for pixel in far_from_hit_columns() {
                if index < 2 {
                    assert!(
                        frame.radiance_history[pixel][3] > 0.5,
                        "{flags:?} frame {index}: pixel {pixel} must accumulate the hits"
                    );
                } else {
                    assert_eq!(
                        (
                            frame.radiance_history[pixel],
                            frame.variance_history[pixel],
                            frame.output[pixel]
                        ),
                        ([0.0; 4], 1.0, [0.0; 4]),
                        "{flags:?} frame {index}: pixel {pixel} kept an older reflection"
                    );
                }
            }
        }
    }
}

// PROVENANCE.md DFX-51: a pixel that leaves the reflection mask keeps no
// radiance for when it returns. The plane's right half (x >= 32) is glossy
// for two frames, rough for three, then glossy again. Before it leaves,
// every ray hits white in one run and misses in the other; while it is out,
// every ray misses; when it returns, a checkerboard of hits gives the
// neighbourhood a box wide enough to admit the old white. The returning
// frame's histories and output must not depend on the radiance from before
// the pixels left.
#[test]
fn pixels_returning_to_the_mask_keep_no_old_radiance() {
    let Some((device, queue)) = device() else {
        return;
    };
    let run = |hit_before_leaving: bool| {
        let mut ssr = ScreenSpaceReflection::new(&device);
        let mut context = PostFXContext::new(
            &device,
            &queue,
            post_fx_context::CreateInfo {
                transition_duration: 0.0,
            },
        );
        let mut frames = (0..6).map(|index| {
            denoise_frame_over(
                &device,
                &queue,
                &mut ssr,
                &mut context,
                FeatureFlags::NONE,
                DEFAULT_FILTER,
                index,
                false,
                None,
                |x, y| match index {
                    0 | 1 => hit_before_leaving,
                    2..=4 => false,
                    _ => checkerboard(x, y),
                },
                |x, _| x < 32 || !(2..=4).contains(&index),
            )
        });
        let before_leaving = frames.nth(1).unwrap();
        (before_leaving, frames.last().unwrap())
    };
    let (white_before, white) = run(true);
    let (black_before, black) = run(false);
    let right = |pixel: &usize| pixel % SIZE[0] as usize >= 32;
    for pixel in (0..(SIZE[0] * SIZE[1]) as usize).filter(right) {
        assert!(
            white_before.radiance_history[pixel][3] > black_before.radiance_history[pixel][3] + 0.5,
            "pixel {pixel} must hold the white hits before leaving"
        );
    }
    let differ = |a: &[[f32; 4]], b: &[[f32; 4]]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let radiance = differ(&white.radiance_history, &black.radiance_history);
    let output = differ(&white.output, &black.output);
    assert_eq!(
        (radiance, output),
        (0, 0),
        "the radiance from before leaving reached {radiance} history and {output} output pixels"
    );
}

// PROVENANCE.md DFX-49: a reset history is no history. A still glossy plane
// reflects a checkerboard of hits, whose uneven neighbourhoods clamp a zeroed
// history towards zero. The first frame and a frame after skipped ones
// (DFX-12), and a consecutive frame that switches to half resolution, whose
// histories are recreated, write the current frame's radiance, the spatial
// reconstruction's, and variance 1, as where reprojection finds no history;
// frame 1 accumulates history.
#[test]
fn a_reset_frame_takes_the_current_radiance() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut ssr = ScreenSpaceReflection::new(&device);
    let mut context = PostFXContext::new(
        &device,
        &queue,
        post_fx_context::CreateInfo {
            transition_duration: 0.0,
        },
    );
    for (index, flags) in [
        (0, FeatureFlags::NONE),
        (1, FeatureFlags::NONE),
        (3, FeatureFlags::NONE),
        (4, FeatureFlags::HALF_RESOLUTION),
    ] {
        let frame = denoise_frame(
            &device,
            &queue,
            &mut ssr,
            &mut context,
            flags,
            DEFAULT_FILTER,
            index,
            false,
            None,
            checkerboard,
        );
        let lit = frame
            .resolved_radiance
            .iter()
            .filter(|r| r[3] > 0.0)
            .count();
        assert!(lit > 0, "frame {index}: the reconstruction found no hits");
        let differ = frame
            .radiance_history
            .iter()
            .zip(&frame.resolved_radiance)
            .filter(|(history, current)| history != current)
            .count();
        if index == 1 {
            assert!(differ > 0, "frame {index} took no history");
        } else {
            assert_eq!(
                differ, 0,
                "frame {index}: {differ} pixels differ from the current radiance"
            );
            let untaken = frame.variance_history.iter().filter(|v| **v != 1.0).count();
            assert_eq!(
                untaken, 0,
                "frame {index}: {untaken} pixels' variance is not 1"
            );
        }
    }
}

// PROVENANCE.md DFX-12. Plausible defects: an index executed again resets
// the histories (SGL3D renders a frame again with the same index when the
// one before was not finished), the repeat takes the first execution's
// radiance as its history, or a repeat of a frame that reset continues from
// the histories the reset cleared. The oracle is equivalence: a run that
// executes an index twice, the first time with every ray hitting, equals
// exactly the run that executes it once, from the repeat on, in output,
// radiance and variance; the frames' hits alternate between a checkerboard
// and its inverse, so history shows.
#[test]
fn a_repeated_frame_index_keeps_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    let inverse = |x: u32, y: u32| !checkerboard(x, y);
    let pattern = |which: u8| {
        move |x: u32, y: u32| match which {
            0 => checkerboard(x, y),
            1 => inverse(x, y),
            _ => true,
        }
    };
    let run = |frames: &[(u32, u8)]| {
        let mut ssr = ScreenSpaceReflection::new(&device);
        let mut context = PostFXContext::new(
            &device,
            &queue,
            post_fx_context::CreateInfo {
                transition_duration: 0.0,
            },
        );
        frames
            .iter()
            .map(|&(index, which)| {
                denoise_frame(
                    &device,
                    &queue,
                    &mut ssr,
                    &mut context,
                    FeatureFlags::NONE,
                    DEFAULT_FILTER,
                    index,
                    false,
                    None,
                    pattern(which),
                )
            })
            .collect::<Vec<_>>()
    };
    // Frame 2 is the first to continue; frame 4 follows a skipped index 3,
    // so it resets, and so does its repeat.
    let once = run(&[(0, 0), (1, 1), (2, 0), (4, 1), (5, 0)]);
    let twice = run(&[(0, 0), (1, 1), (2, 2), (2, 0), (4, 2), (4, 1), (5, 0)]);
    let took_history = |frame: &Denoised| {
        frame
            .radiance_history
            .iter()
            .zip(&frame.resolved_radiance)
            .any(|(history, current)| history != current)
    };
    assert!(took_history(&once[2]), "frame 2 must take history");
    assert!(!took_history(&once[3]), "frame 4 must reset");
    for (index, once, twice) in [
        (2, &once[2], &twice[3]),
        (4, &once[3], &twice[5]),
        (5, &once[4], &twice[6]),
    ] {
        let differ =
            |a: &[[f32; 4]], b: &[[f32; 4]]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        let variance = once
            .variance_history
            .iter()
            .zip(&twice.variance_history)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            (
                differ(&once.output, &twice.output),
                differ(&once.radiance_history, &twice.radiance_history),
                variance
            ),
            (0, 0, 0),
            "frame {index}: pixels of output, radiance and variance that differ from the run without the repeat"
        );
    }
}

// PROVENANCE.md DFX-31: a reflection's virtual point on or behind the
// previous camera's plane was nowhere on its screen. One frame of hits
// everywhere fills the histories with white; then the camera is found to
// have stood 2.5 m further forward the frame before, facing back: between
// the plane 2 m ahead, which lay in front of it, and its pixels' virtual
// points a metre beyond the plane, which lay behind it, where dividing by
// their negative clip w would mirror them onto the screen. The surface
// moved two screens, as a surface behind the previous camera does. With
// neither reprojection valid, every pixel keeps no history: its variance
// is 1.
#[test]
fn reflection_hits_behind_the_previous_camera_take_no_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut ssr = ScreenSpaceReflection::new(&device);
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    for index in 0..2 {
        let frame = denoise_frame(
            &device,
            &queue,
            &mut ssr,
            &mut context,
            FeatureFlags::NONE,
            DEFAULT_FILTER,
            index,
            false,
            (index == 1).then_some(Previous {
                eye: [0., 0., 2.5],
                yaw: std::f32::consts::PI,
                near: 0.1,
                depth: 0.95,
                motion: 4.0,
                depth_motion: None,
            }),
            |x, y| index == 0 || checkerboard(x, y),
        );
        if index == 1 {
            for (pixel, variance) in frame.variance_history.iter().enumerate() {
                assert_eq!(
                    *variance, 1.0,
                    "pixel {pixel} took history from behind the previous camera"
                );
            }
        }
    }
}

// PROVENANCE.md DFX-32: a surface on or behind the previous camera's plane
// was not in that camera's depth buffer. One frame of hits everywhere fills
// the histories with white; then the camera is found to have stood 2.5 m
// further forward the frame before, turned 15°: the plane 2 m ahead lay
// behind it, while some of its pixels' virtual points, a metre beyond the
// plane, lay ahead of it on its screen. The surface moved two screens.
// Reprojected with the negative w, the plane's depth mirrors to about half a
// metre ahead of the previous camera, near enough to the previous frame's
// surfaces, 2 m or 0.2 m away, for the hit reprojection's fallback search to
// accept them; the previous camera's near plane, 0.1 m ahead, is near enough
// the closer one. Every pixel must keep no history: its variance is 1.
#[test]
fn surfaces_behind_the_previous_camera_take_no_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    // A surface's device depth at camera z `z` (column-major: z row of
    // columns 2 and 3, over w = z).
    let proj = camera(false, 0).m_proj;
    for previous_z in [1.96f32, 0.2] {
        let mut ssr = ScreenSpaceReflection::new(&device);
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        for index in 0..2 {
            let frame = denoise_frame(
                &device,
                &queue,
                &mut ssr,
                &mut context,
                FeatureFlags::NONE,
                DEFAULT_FILTER,
                index,
                false,
                (index == 1).then_some(Previous {
                    eye: [0., 0., 2.5],
                    yaw: 15f32.to_radians(),
                    near: 0.1,
                    depth: proj[10] + proj[14] / previous_z,
                    motion: 4.0,
                    depth_motion: None,
                }),
                |x, y| index == 0 || checkerboard(x, y),
            );
            if index == 1 {
                for (pixel, variance) in frame.variance_history.iter().enumerate() {
                    assert_eq!(
                        *variance, 1.0,
                        "previous surfaces {previous_z} m away: pixel {pixel} took history"
                    );
                }
            }
        }
    }
}

// PROVENANCE.md DFX-43: the reprojected depth is the previous camera's, so it
// is linearised with the previous projection. A still camera whose near plane
// moves from 1.0 to 0.1 between two frames of a still scene keeps every
// pixel's history, as it does when the near plane stays.
#[test]
fn a_changed_near_plane_keeps_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    let current = camera(false, 0).m_proj;
    // The plane's camera z, from its depth 0.95 under the current camera.
    let z = current[14] / (0.95 - current[10]);
    let mut histories = Vec::new();
    for near in [0.1f32, 1.0] {
        let previous = camera_with_near(false, 0, near).m_proj;
        let mut ssr = ScreenSpaceReflection::new(&device);
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        for index in 0..2 {
            let frame = denoise_frame(
                &device,
                &queue,
                &mut ssr,
                &mut context,
                FeatureFlags::NONE,
                DEFAULT_FILTER,
                index,
                false,
                (index == 1).then_some(Previous {
                    eye: [0.; 3],
                    yaw: 0.,
                    near,
                    depth: previous[10] + previous[14] / z,
                    motion: 0.,
                    depth_motion: Some(0.),
                }),
                |_, _| true,
            );
            if index == 1 {
                histories.push(frame.variance_history);
            }
        }
    }
    let untaken = histories[0].iter().filter(|v| **v >= 1.0).count();
    assert_eq!(
        untaken, 0,
        "{untaken} pixels took no history with the near plane unchanged"
    );
    let differ = histories[0]
        .iter()
        .zip(&histories[1])
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differ, 0,
        "{differ} pixels' history changed with the near plane"
    );
}

// DFX-57: the production temporal pass sees two frames at its reconstruction
// boundary. Interior history is 0.75, while the border is 0.5: a clamp-to-edge
// sample is closer to the new checkerboard's mean and used to win even when
// its projected coordinate was outside the previous camera's viewport.
#[test]
fn offscreen_candidates_cannot_discard_valid_reflection_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    for candidate in ["behind-camera hit", "offscreen hit", "offscreen surface"] {
        let behind = candidate == "behind-camera hit";
        let offscreen_surface = candidate == "offscreen surface";
        for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
            let mut ssr = ScreenSpaceReflection::new(&device);
            let mut context = PostFXContext::new(&device, &queue, Default::default());
            let current = camera(false, 0);
            let surface_z = current.m_proj[14] / (0.95 - current.m_proj[10]);
            let previous = Previous {
                eye: if behind {
                    [0., 0., 2.5]
                } else if offscreen_surface {
                    [0.; 3]
                } else {
                    [10., 0., 0.]
                },
                yaw: if behind {
                    std::f32::consts::PI
                } else if offscreen_surface {
                    0.
                } else {
                    -(10. / surface_z).atan()
                },
                near: 0.1,
                depth: 0.95,
                motion: 0.,
                depth_motion: None,
            };
            let previous_camera = moved(current, previous);
            // The previous camera faces the surface at the centre. Its depth
            // is the projection of that same point, independently of the hit.
            let previous_surface_z = if behind {
                2.5 - surface_z
            } else if offscreen_surface {
                surface_z
            } else {
                (100. + surface_z * surface_z).sqrt()
            };
            let previous_depth_value = current.m_proj[10] + current.m_proj[14] / previous_surface_z;
            // Behind: the virtual point at z=4 is behind the turned camera.
            // Otherwise it is at z=20, far to the right of that camera's view.
            let virtual_z = if behind {
                4.
            } else if offscreen_surface {
                surface_z
            } else {
                20.
            };
            let virtual_depth = current.m_proj[10] + current.m_proj[14] / virtual_z;
            for index in 0..2 {
                let mut encoder = device.create_command_encoder(&Default::default());
                let scene_depth = depth(&device, &mut encoder, 0.95);
                let previous_depth = depth(&device, &mut encoder, previous_depth_value);
                let normal = texture(
                    &device,
                    &queue,
                    wgpu::TextureFormat::Rgba16Float,
                    &half(&[0., 0., -1., 0.]),
                );
                let material = texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[0]);
                // Project the still plane into the previous camera to supply
                // its actual NDC and depth motion (clip w is camera Z). The
                // third case deliberately supplies a surface that moved two
                // screens at its depth, leaving the hit valid.
                let motion_data: Vec<u8> = (0..SIZE[1])
                    .flat_map(|y| {
                        (0..SIZE[0]).flat_map(move |x| {
                            if offscreen_surface {
                                return half(&[4., 0., 0., 1.]);
                            }
                            let ndc = [
                                2. * (x as f32 + 0.5) / SIZE[0] as f32 - 1.,
                                1. - 2. * (y as f32 + 0.5) / SIZE[1] as f32,
                            ];
                            let point = [
                                ndc[0] * surface_z / current.m_proj[0],
                                ndc[1] * surface_z / current.m_proj[5],
                                surface_z,
                                1.,
                            ];
                            let clip: [f32; 4] = std::array::from_fn(|row| {
                                (0..4)
                                    .map(|column| {
                                        previous_camera.m_view_proj[column * 4 + row]
                                            * point[column]
                                    })
                                    .sum()
                            });
                            half(&[
                                ndc[0] - clip[0] / clip[3],
                                ndc[1] - clip[1] / clip[3],
                                clip[3] - surface_z,
                                1.,
                            ])
                        })
                    })
                    .collect();
                let motion = texels(
                    &device,
                    &queue,
                    wgpu::TextureFormat::Rgba16Float,
                    &motion_data,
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
                    post_fx_context::FeatureFlags::NONE,
                );
                ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
                ssr.prepare_shaders_and_pso(&device);
                context.execute(&mut post_fx_context::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &scene_depth,
                    prev_depth_buffer_srv: &previous_depth,
                    curr_camera: Some(&current),
                    prev_camera: Some(&previous_camera),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                let input: Vec<u8> = (0..SIZE[1])
                    .flat_map(|y| {
                        (0..SIZE[0]).flat_map(move |x| {
                            let value = if index == 0 {
                                if x == 0 || y == 0 || x + 1 == SIZE[0] || y + 1 == SIZE[1] {
                                    0.5
                                } else {
                                    0.75
                                }
                            } else if checkerboard(x, y) {
                                1.
                            } else {
                                0.
                            };
                            half(&[value, value, value, 1.])
                        })
                    })
                    .collect();
                let resources = ssr.resources.as_mut().unwrap();
                resources.resolved_radiance =
                    texels(&device, &queue, wgpu::TextureFormat::Rgba16Float, &input);
                resources.resolved_variance = texture(
                    &device,
                    &queue,
                    wgpu::TextureFormat::R16Float,
                    &half(&[0.25]),
                );
                resources.resolved_depth = texture(
                    &device,
                    &queue,
                    wgpu::TextureFormat::R16Float,
                    &half(&[virtual_depth]),
                );
                resources.denoiser_tiles =
                    texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[255]);
                let attribs = ScreenSpaceReflectionAttribs::default();
                let mut render = RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &normal,
                    depth_buffer_srv: &scene_depth,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &attribs,
                    pass_timestamps: None,
                    reset_accumulation: false,
                    frame_time: 1. / 60.,
                };
                ssr.update_constant_buffer(&render, false);
                ssr.reset_history(&mut render);
                ssr.compute_stencil_mask_and_extract_roughness(&mut render);
                ssr.compute_temporal_accumulation(&mut render);
                queue.submit([encoder.finish()]);
                if index == 1 {
                    let radiance =
                        read_rgba16f(&device, &queue, &ssr.resources().radiance_history[1]);
                    let variance =
                        read_scalar(&device, &queue, &ssr.resources().variance_history[1]);
                    for y in 23..25 {
                        for x in 31..33 {
                            let pixel = (y * SIZE[0] + x) as usize;
                            assert!(
                                variance[pixel] < 0.99,
                                "candidate={candidate}, flags={flags:?}, ({x},{y}) discarded valid surface history: {}",
                                variance[pixel]
                            );
                            assert!(
                                (0.5..0.9).contains(&radiance[pixel][0]),
                                "candidate={candidate}, flags={flags:?}, ({x},{y}) did not blend the interior history: {:?}",
                                radiance[pixel]
                            );
                        }
                    }
                }
            }
        }
    }
}
