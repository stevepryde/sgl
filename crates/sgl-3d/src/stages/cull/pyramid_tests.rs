//! The pyramid's passes as a backend that reads zero out of bounds runs
//! them, over depths of every shape.
use super::*;
use crate::stages::cull::occlusion_tests::read_level;
use crate::view::compile::Creator;

/// Where a backend reads zero for a `textureLoad` outside its texture (DX12,
/// Vulkan with robust image access), and counts each such load in group 1.
/// Metal clamps the coordinates instead (wgpu-hal's
/// `BoundsCheckPolicy::Restrict`), so on it the real shader cannot show a
/// load past mip 6; this stands in for the zeroing backends.
const ROBUST_ZERO_LOAD: &str = "
@group(1) @binding(0) var<storage,read_write> outside:atomic<u32>;
fn robust_zero_load(at:vec2<u32>,level:i32)->vec4<f32> {
 if any(at>=textureDimensions(mip_6_input)) {
  atomicAdd(&outside,1u);
  return vec4(0.0);
 }
 return textureLoad(mip_6_input,at,level);
}
";

/// The pyramid's builder with every load of mip 6 made through
/// `ROBUST_ZERO_LOAD`, a group for its counter, and the counter.
fn robust_zero_builder(
    device: &wgpu::Device,
    wide: bool,
) -> (Builder, wgpu::BindGroup, wgpu::Buffer) {
    let source = crate::shading::compose(&[&PYRAMID]);
    let load = "textureLoad(mip_6_input,";
    assert!(source.contains(load), "the second pass loads mip 6");
    let source = source.replace(load, "robust_zero_load(") + ROBUST_ZERO_LOAD;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("depth pyramid, zero out of bounds"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let entries = if wide {
        [DOWNSAMPLE_DEPTH_FIRST_ENTRY, DOWNSAMPLE_DEPTH_SECOND_ENTRY]
    } else {
        [
            DOWNSAMPLE_DEPTH_FIRST_FOUR_ENTRY,
            DOWNSAMPLE_DEPTH_NEXT_FOUR_ENTRY,
        ]
    };
    let pipelines = entries.map(|entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let counter = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loads outside mip 6"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let probe = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loads outside mip 6"),
        layout: &pipelines[1].get_bind_group_layout(1),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: counter.as_entire_binding(),
        }],
    });
    let real = Builder::new_with_mode(&Creator::now(device), wide).now();
    let builder = Builder {
        layouts: pipelines
            .each_ref()
            .map(|pipeline| pipeline.get_bind_group_layout(0)),
        pipelines,
        ..real
    };
    (builder, probe, counter)
}

/// The 4-byte `buffer`'s word.
fn read_word(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> u32 {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loads outside mip 6"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, 4);
    queue.submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    bytemuck::pod_read_unaligned(&staging.get_mapped_range(..).unwrap()[..4])
}

// Plausible defect: the second pass reduces 64×64 texels of mip 6, more
// than a level narrower than that holds (every pyramid below 2048 texels a
// side, and every non-square one), and a load past the level reads zero,
// the farthest depth, on DX12 and robust Vulkan, which then reaches every
// level whose reduction takes it: the 1×1 level at 16:9, the 4×1 level the
// cull samples at 8:1, mip 7 itself where mip 6 is one texel tall. The
// oracle is the depth's: a uniform depth of 0.5 has 0.5 under every texel
// of every level, so each texel's minimum is exactly 0.5; and a load inside
// the level reads zero nowhere, so the counter of loads outside it stays at
// zero whatever the shape. Sizes: 16:9 at two scales, 8:1, odd sides, and
// tall and wide extremes (mip 6 one texel tall, and two texels wide).
#[test]
fn every_level_of_a_uniform_depth_holds_it_where_loads_past_mip_6_read_zero() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let supports_wide =
        device.limits().max_storage_textures_per_shader_stage >= WIDE_STORAGE_TEXTURES;
    let modes: &[bool] = if supports_wide {
        &[true, false]
    } else {
        &[false]
    };
    for &wide in modes {
        let (builder, probe, counter) = robust_zero_builder(&device, wide);
        for size in [
            [1280, 720],
            [2560, 1440],
            [2048, 256],
            [1001, 333],
            [4095, 17],
            [65, 3001],
            [4096, 64],
        ] {
            let depth = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("uniform depth"),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::shading::gbuffer::DEPTH,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let mut pyramid = Builder::pyramid(&device, size);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&counter, 0, None);
            drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uniform depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.5),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            }));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(1, &probe, &[]);
                builder.record(&device, &mut pass, &mut pyramid, &depth);
            }
            queue.submit([encoder.finish()]);
            let texture = pyramid.texture();
            for level in 0..pyramid.complete() {
                let (texels, [width, height]) = read_level((&device, &queue), texture, level);
                let wrong: Vec<_> = texels
                    .iter()
                    .enumerate()
                    .filter(|&(_, &texel)| texel != 0.5)
                    .map(|(at, &texel)| (at as u32 % width, at as u32 / width, texel))
                    .take(4)
                    .collect();
                assert!(
                    wrong.is_empty(),
                    "wide={wide} {size:?}: level {level} ({width}×{height}) holds {wrong:?}, not 0.5"
                );
            }
            assert_eq!(
                read_word(&device, &queue, &counter),
                0,
                "wide={wide} {size:?}: continuation pass loaded outside its input mip"
            );
        }
    }
}

#[test]
fn no_two_writable_bindings_of_a_pass_share_a_subresource() {
    let Some((device, _queue)) = crate::test_support::device() else {
        return;
    };
    let supports_wide =
        device.limits().max_storage_textures_per_shader_stage >= WIDE_STORAGE_TEXTURES;
    let modes: &[bool] = if supports_wide {
        &[true, false]
    } else {
        &[false]
    };
    for &wide in modes {
        let builder = Builder::new_with_mode(&Creator::now(&device), wide).now();
        for side in (0..14).map(|power| 1u32 << power) {
            let pyramid = Builder::pyramid(&device, [side, side.div_ceil(2).max(1)]);
            let texture = pyramid.all.texture();
            for (pass, written) in builder.pass_written(&pyramid).iter().enumerate() {
                // A pyramid level is its texture and its level; anything else
                // is a whole texture of its own.
                let subresource = |view: &wgpu::TextureView| {
                    let level = pyramid.mips.iter().position(|mip| mip == view);
                    assert_eq!(level.is_some(), view.texture() == texture);
                    (view.texture().clone(), level)
                };
                let bound: Vec<_> = written.iter().map(|view| subresource(view)).collect();
                for (i, a) in bound.iter().enumerate() {
                    for b in &bound[i + 1..] {
                        assert!(
                            a != b,
                            "wide={wide}: a {side}-texel pyramid of {} levels binds one subresource twice in pass {pass}",
                            pyramid.mips.len()
                        );
                    }
                }
            }
        }
    }
}

/// Requests a real device clamped to WebGPU's four-storage-texture floor,
/// verifies occlusion culling stays supported, and checks exact bit-for-bit
/// parity between the 4-output and 6-output pyramid builders across edge sizes
/// (1×1, 4/5 and 8/9 level boundaries, odd rectangular, 1080p, >12 levels).
#[test]
fn four_storage_texture_pyramid_matches_wide_variant_on_webgpu_floor_device() {
    let Some((wide_device, wide_queue)) = crate::test_support::device() else {
        return;
    };
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    let mut floor_limits = wgpu::Limits::default().using_resolution(adapter.limits());
    floor_limits.max_storage_textures_per_shader_stage = SUPPORTED_STORAGE_TEXTURES;
    let (floor_device, floor_queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("webgpu-floor-4-storage"),
            required_features: wgpu::Features::empty(),
            required_limits: floor_limits,
            ..Default::default()
        }))
        .expect("adapter supports WebGPU 4-storage-texture floor");
    assert!(
        crate::stages::cull::Cull::new(&floor_device).occlusion_supported(),
        "4-storage-texture WebGPU floor supports occlusion culling"
    );
    let supports_wide =
        wide_device.limits().max_storage_textures_per_shader_stage >= WIDE_STORAGE_TEXTURES;
    let wide_builder =
        supports_wide.then(|| Builder::new_with_mode(&Creator::now(&wide_device), true).now());
    let floor_builder = Builder::new(&Creator::now(&floor_device)).now();
    assert!(!floor_builder.wide, "floor device selects 4-output builder");

    // Gradient depth shader so every texel has a distinct finite reversed-Z depth.
    let make_gradient = |device: &wgpu::Device| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gradient depth"),
            source: wgpu::ShaderSource::Wgsl(
                "
                @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                    let x = select(-1.0, 3.0, i == 1u);
                    let y = select(-1.0, 3.0, i == 2u);
                    return vec4(x, y, 0.5, 1.0);
                }
                @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
                    let h = fract(sin(pos.x * 12.9898 + pos.y * 78.233) * 43758.5453);
                    return 0.05 + 0.9 * h;
                }
                "
                .into(),
            ),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gradient depth"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::shading::gbuffer::DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let wide_grad = make_gradient(&wide_device);
    let floor_grad = make_gradient(&floor_device);

    let run = |device: &wgpu::Device,
               queue: &wgpu::Queue,
               grad: &wgpu::RenderPipeline,
               builder: &Builder,
               size: [u32; 2]| {
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::shading::gbuffer::DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut pyramid = Builder::pyramid(device, size);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gradient depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(grad);
            pass.draw(0..3, 0..1);
        }
        builder.encode(device, &mut encoder, &mut pyramid, &depth, None);
        queue.submit([encoder.finish()]);
        let levels: Vec<_> = (0..pyramid.complete())
            .map(|level| read_level((device, queue), pyramid.texture(), level))
            .collect();
        (pyramid.complete(), levels)
    };

    for size in [
        [1, 1],
        [8, 1],
        [16, 16],
        [31, 17],
        [128, 128],
        [256, 256],
        [333, 199],
        [1920, 1080],
        [4096, 64],
    ] {
        let (floor_complete, floor_levels) = run(
            &floor_device,
            &floor_queue,
            &floor_grad,
            &floor_builder,
            size,
        );
        assert!(
            floor_levels
                .iter()
                .all(|(texels, _)| texels.iter().all(|&v| (0.05..=0.95).contains(&v))),
            "{size:?}: floor pyramid texels out of gradient depth range"
        );
        if let Some(wide_builder) = &wide_builder {
            let (wide_complete, wide_levels) =
                run(&wide_device, &wide_queue, &wide_grad, wide_builder, size);
            assert_eq!(wide_complete, floor_complete, "{size:?} complete levels");
            for (level, (w, f)) in wide_levels.iter().zip(&floor_levels).enumerate() {
                assert_eq!(w.1, f.1, "{size:?} level {level} dims");
                assert_eq!(
                    w.0, f.0,
                    "{size:?} level {level} texels differ between 6-output and 4-output pyramid builders"
                );
            }
        }
    }
}
