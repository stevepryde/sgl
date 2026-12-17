//! A plume curling around its local Y axis, with a luminous core.
use sgl_3d::{FogField, Scene, SceneError, ShaderResource, glam::Vec3};

pub fn plume(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
) -> Result<FogField, SceneError> {
    const SIDE: u32 = 32;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("plume"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: SIDE,
        },
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        mip_level_count: 1,
        sample_count: 1,
        view_formats: &[],
    });
    let axis = |i: u32| (i as f32 + 0.5) / SIDE as f32 - 0.5;
    let mut data = Vec::with_capacity(SIDE.pow(3) as usize);
    for z in 0..SIDE {
        for y in 0..SIDE {
            let h = axis(y);
            let (s, c) = (12. * h).sin_cos();
            for x in 0..SIDE {
                let r2 = (axis(x) - 0.19 * c).powi(2) + (axis(z) - 0.19 * s).powi(2);
                let density = (-38. * r2).exp() * (1. - 4. * h * h);
                let core = (255. * density * density) as u8;
                data.push([core, core, core, (255. * density) as u8]);
            }
        }
    }
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * SIDE),
            rows_per_image: Some(SIDE),
        },
        texture.size(),
    );
    let mut field = FogField::new(scene.add_shader_resource(ShaderResource::Texture3d(texture))?);
    field.volume.center = Vec3::new(1.8, 1.6, 0.);
    field.volume.size = Vec3::new(2., 3.2, 2.);
    field.emission = [0.15, 0.7, 1.5];
    Ok(field)
}
