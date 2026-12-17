//! The game owns one row of HDR texels. Its raster shader and both
//! ray consumers share this allocation, including after in-place edits.
use sgl_3d::{
    MaterialId, MaterialShader, Scene, SceneError, ShaderResource, ShaderResourceId, ShaderSource,
};

pub struct Stripe {
    texture: wgpu::Texture,
    id: ShaderResourceId,
}

const WIDTH: usize = 128;

impl Stripe {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        material: MaterialId,
    ) -> Result<Self, SceneError> {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stripe"),
            size: wgpu::Extent3d {
                width: WIDTH as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
            sample_count: 1,
            mip_level_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let id = scene.add_shader_resource(ShaderResource::Texture2d(texture.clone()))?;
        let shader = scene.add_shader(
            ShaderSource {
                label: "stripe".into(),
                wgsl: r#"
struct ShaderParams { width:f32 }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.emission=shader_input_0(vec2u(u32(ctx.uv.x*p.width),0u)).rgb;
 return out;
}"#
                .into(),
            }
            .with_resources([id]),
        )?;
        let mut values = scene.material(material)?;
        values.shader = Some(MaterialShader {
            shader,
            displacement_bound: 0.,
        });
        scene.set_material(queue, material, values)?;
        scene.set_shader_parameters(queue, material, bytemuck::bytes_of(&(WIDTH as f32)))?;
        scene.set_ray_emission(queue, material, Some(id))?;
        Ok(Self { texture, id })
    }

    pub fn update(
        &self,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        phase: f32,
    ) -> Result<(), SceneError> {
        let center = 0.5 + 0.36 * phase.sin();
        let red = 0.5 + 0.5 * phase.cos();
        let pixels: [[f32; 4]; WIDTH] = std::array::from_fn(|x| {
            let distance = ((x as f32 + 0.5) / WIDTH as f32 - center).abs();
            let power = 24. * (1. - 12. * distance).max(0.);
            [power * red, power * 0.05, power * (1. - red), 1.]
        });
        queue.write_texture(
            self.texture.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout::default(),
            self.texture.size(),
        );
        scene.shader_resource_written(self.id)
    }
}
