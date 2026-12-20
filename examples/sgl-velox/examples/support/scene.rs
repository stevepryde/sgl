//! Asset-free geometry and readback shared by the native and WebGPU examples.
use sgl_velox::{Batch, Instance, Material, Mesh, Scene, Settings, Vertex};
use wgpu::{Device, Queue, TextureFormat, TextureView, util::DeviceExt};

pub fn solid(device: &Device, queue: &Queue, format: TextureFormat, texel: [u8; 4]) -> TextureView {
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("solid texel"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::default(),
            &texel,
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// A matte panel in the XY (standing) or XZ (overhead) plane.
pub fn panel(
    device: &Device,
    queue: &Queue,
    center: [f32; 3],
    half_size: [f32; 2],
    horizontal: bool,
    color: [u8; 4],
) -> Batch {
    let [cx, cy, cz] = center;
    let [half_width, half_height] = half_size;
    let vertices = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]].map(|[u, v]| {
        let dx = (2. * u - 1.) * half_width;
        let dy = (1. - 2. * v) * half_height;
        Vertex {
            position: if horizontal {
                [cx + dx, cy, cz - dy]
            } else {
                [cx + dx, cy + dy, cz]
            },
            normal: if horizontal {
                [0., 1., 0.]
            } else {
                [0., 0., 1.]
            },
            tangent: [1., 0., 0., 1.],
            uv: [u, v],
            color: [u16::MAX; 4],
        }
    });
    let mesh = Mesh {
        vertices: vertices.to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: Material::default(),
        textures: [
            solid(device, queue, TextureFormat::Rgba8UnormSrgb, color),
            solid(
                device,
                queue,
                TextureFormat::Rgba8Unorm,
                [128, 128, 255, 255],
            ),
            solid(device, queue, TextureFormat::Rgba8Unorm, [255, 235, 0, 255]),
        ],
    };
    Batch {
        meshes: vec![mesh],
        instances: vec![Instance::default()],
        ..Batch::default()
    }
}

pub fn red_card(device: &Device, queue: &Queue) -> Scene<'static> {
    Scene {
        batches: vec![panel(
            device,
            queue,
            [0., 0., -4.],
            [1.2, 0.9],
            false,
            [224, 36, 20, 255],
        )],
        ..Scene::default()
    }
}

pub fn offscreen() -> Instance {
    let mut instance = Instance::default();
    instance.transform[3][0] = 40.;
    instance
}

pub fn target(device: &Device, settings: Settings) -> TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen target"),
            size: wgpu::Extent3d {
                width: settings.width,
                height: settings.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: settings.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Append a readback and submit the game-owned encoder. Return tightly packed
/// bytes in the target's native channel order, including on odd widths.
pub async fn read(
    device: &Device,
    queue: &Queue,
    mut encoder: wgpu::CommandEncoder,
    view: &TextureView,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let texture = view.texture();
    let row = texture.width() * 4;
    let pitch = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen readback"),
        size: u64::from(pitch) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                bytes_per_row: Some(pitch),
                ..wgpu::TexelCopyBufferLayout::default()
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    let (sender, receiver) = futures_channel::oneshot::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::PollType::wait_indefinitely())?;
    receiver.await??;
    let mut pixels = Vec::with_capacity(row as usize * texture.height() as usize);
    {
        let mapped = buffer.slice(..).get_mapped_range()?;
        for line in mapped.chunks_exact(pitch as usize) {
            pixels.extend_from_slice(&line[..row as usize]);
        }
    }
    buffer.unmap();
    Ok(pixels)
}
