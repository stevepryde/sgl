//! Regression for #313: real mask passes must use this frame's materials.
//! Read the mask and the lists of the rays' tiles rather than duplicating
//! extraction or classification shader math.
use super::temporal_neighborhood_tests::{half as half_floats, read_floats, sized_texels};
use super::*;
use crate::post_fx_context::FrameDesc;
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

/// The bytes of `size` bytes `copy` copies into a buffer.
fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u64,
    copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
) -> Vec<u8> {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    copy(&mut encoder, &buffer);
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    buffer.get_mapped_range(..).unwrap().to_vec()
}

/// The eligible pixels of the mask.
fn read_mask(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView) -> Vec<bool> {
    // Four bytes a texel at this width needs no row padding.
    let stride = SIZE[0] * 4;
    read(
        device,
        queue,
        u64::from(stride * SIZE[1]),
        |encoder, buffer| {
            encoder.copy_texture_to_buffer(
                view.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: None,
                    },
                },
                view.texture().size(),
            );
        },
    )
    .chunks_exact(4)
    .map(|texel| texel[1] != 0)
    .collect()
}

/// The tiles of a list, in order, and its dispatch.
fn read_tiles(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    list: &TileList,
) -> (Vec<[u32; 2]>, Vec<u32>) {
    let words = |buffer: &wgpu::Buffer| -> Vec<u32> {
        bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            buffer.size(),
            |encoder, destination| {
                encoder.copy_buffer_to_buffer(buffer, 0, destination, 0, buffer.size());
            },
        ))
    };
    let tiles = words(&list.tiles);
    let mut listed: Vec<_> = tiles[1..][..tiles[0] as usize]
        .iter()
        .map(|tile| [tile & 0xffff, tile >> 16])
        .collect();
    listed.sort_unstable();
    (listed, words(&list.dispatch))
}

/// The tiles of columns `0..columns` and rows `0..rows`, in order.
fn all_tiles(columns: u32, rows: u32) -> Vec<[u32; 2]> {
    (0..columns)
        .flat_map(|x| (0..rows).map(move |y| [x, y]))
        .collect()
}

#[test]
fn current_materials_control_the_mask_and_the_rays_tiles() {
    let Some((device, queue)) = device() else {
        return;
    };
    // A background pixel beside a foreground pixel in every fourth block,
    // plus a background-only strip. Depth is fixed while materials move.
    let mut encoder = device.create_command_encoder(&Default::default());
    let scene_depth = depth(&device, &mut encoder, 1.0);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "

        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
            return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
        }
        @fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
            return select(0.5, 1.0, u32(p.x) % 8u == 7u || p.y >= 32.0);
        }"
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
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
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &scene_depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let mut failures = Vec::new();
    for flags in [FeatureFlags::NONE, FeatureFlags::HALF_RESOLUTION] {
        let mut ssr = ScreenSpaceReflection::new(&device);
        let mut context = PostFXContext::new(&device, &queue, Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        context.prepare_resources(
            &FrameDesc {
                index: 0,
                width: 64,
                height: 48,
                output_width: 64,
                output_height: 48,
            },
            post_fx_context::FeatureFlags::NONE,
        );
        ssr.prepare_resources(&device, &mut encoder, &mut context, flags);
        ssr.prepare_shaders_and_pso(&device);
        queue.submit([encoder.finish()]);
        let half = flags == FeatureFlags::HALF_RESOLUTION;
        let rays = if half { [32, 24] } else { SIZE };
        // Where the surface is, its tiles: pixels above row 32, rays above
        // row 16 at half resolution.
        let surface = if half {
            all_tiles(4, 2)
        } else {
            all_tiles(8, 4)
        };
        let mut held = Vec::new();
        // Independent scene expectations: rough materials reject; background
        // never becomes a ray, and a tile with one glossy pixel is traced.
        for (name, roughness, full_expected, tiles) in [
            (
                "initially rough",
                (|_, _| 230) as fn(usize, usize) -> u8,
                0,
                vec![],
            ),
            ("glossy warmup", |_, _| 25, 1792, surface.clone()),
            (
                "mixed after glossy",
                |x, _| [25, 25, 230, 230, 25, 230, 25, 230][x % 8],
                1024,
                surface.clone(),
            ),
            (
                "boundary moved",
                |x, _| [230, 230, 25, 25, 230, 25, 25, 230][x % 8],
                1024,
                surface.clone(),
            ),
            (
                "one pixel",
                |x, y| if (x, y) == (21, 13) { 25 } else { 230 },
                1,
                vec![if half { [1, 0] } else { [2, 1] }],
            ),
            ("rough after motion", |_, _| 230, 0, vec![]),
        ] {
            let data: Vec<u8> = (0..48)
                .flat_map(|y| (0..64).map(move |x| roughness(x, y)))
                .collect();
            let material = texels(&device, &queue, wgpu::TextureFormat::R8Unorm, &data);
            // Rays a frame traced everywhere, of which the pass clears those
            // of the tiles it stops tracing.
            ssr.resources.as_mut().unwrap().radiance = sized_texels(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                rays,
                &half_floats(&[1.; 4]).repeat((rays[0] * rays[1]) as usize),
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            let attribs = ScreenSpaceReflectionAttribs::default();
            let mut render = RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                post_fx_context: &mut context,
                color_buffer_srv: &material,
                depth_buffer_srv: &scene_depth,
                normal_buffer_srv: &material,
                material_buffer_srv: &material,
                motion_vectors_srv: &material,
                ssr_attribs: &attribs,
                pass_timestamps: None,
                reset_accumulation: false,
                frame_time: 1.0 / 60.0,
            };
            ssr.update_constant_buffer(&render, false);
            ssr.clear_tile_lists(&mut render);
            ssr.compute_stencil_mask_and_extract_roughness(&mut render, &mut ComputeRun::default());
            ssr.list_half_resolution_ray_tiles(&mut render, &mut ComputeRun::default());
            queue.submit([encoder.finish()]);
            let full = read_mask(&device, &queue, &ssr.resources().mask);
            let full_count = full.iter().filter(|&&v| v).count();
            if full.iter().enumerate().any(|(i, &active)| {
                let (x, y) = (i % 64, i / 64);
                active != (y < 32 && x % 8 != 7 && roughness(x, y) == 25)
            }) || full_count != full_expected
            {
                failures.push(format!(
                    "{flags:?} {name}: {full_count} eligible pixels, expected {full_expected}"
                ));
            }
            let (listed, dispatch) = read_tiles(&device, &queue, &ssr.resources().ray_tiles);
            let count = tiles.len() as u32;
            let groups = if count == 0 {
                [0, 0, 0]
            } else {
                // At most 64 tiles: one row of the dispatch.
                [count, 1, 1]
            };
            if listed != tiles || dispatch != groups {
                failures.push(format!(
                    "{flags:?} {name}: tiles {listed:?} dispatched as {dispatch:?}, expected {tiles:?}"
                ));
            }
            // A tile that was traced and no longer is holds no ray.
            let radiance = read_floats(&device, &queue, &ssr.resources().radiance);
            for (i, ray) in radiance.iter().enumerate() {
                let at = [i as u32 % rays[0], i as u32 / rays[0]];
                let tile = at.map(|side| side / TILE_SIZE);
                let expected = if held.contains(&tile) && !tiles.contains(&tile) {
                    [0.; 4]
                } else {
                    [1.; 4]
                };
                if *ray != expected {
                    failures.push(format!(
                        "{flags:?} {name}: ray {at:?} holds {ray:?}, expected {expected:?}"
                    ));
                    break;
                }
            }
            held = tiles;
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
