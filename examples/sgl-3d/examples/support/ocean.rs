use super::{
    Error, InstanceState, MaterialShader, Mobility, PreparedModel, Scene, ShaderSource,
    SurfaceMaterial, material,
};
use sgl_3d::{Ocean, PreparedModelOptions, ShaderResourceId, settings::OceanQuality};

pub fn sea(seconds: f64) -> Ocean {
    Ocean {
        height: 4.5,
        wind: sgl_3d::glam::Vec2::new(8., 3.),
        foam: true,
        seconds,
        ..Ocean::default()
    }
}

pub fn add(
    scene: &mut Scene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    quality: OceanQuality,
    patches: &mut Vec<sgl_3d::ModelId>,
) -> Result<ShaderResourceId, Box<dyn Error>> {
    let sea = sea(0.);
    let id = scene.add_ocean(sea)?;
    let shader = scene.add_shader(
        ShaderSource {
            label: "sea".into(),
            wgsl: include_str!("ocean.wgsl").into(),
        }
        .with_resources([id]),
    )?;
    let m = scene.add_materials(
        device,
        queue,
        &[material("sea", [0.018, 0.115, 0.14, 1.], 0.12)],
        &[],
    )?[0];
    scene.set_material(
        queue,
        m,
        SurfaceMaterial {
            shader: Some(MaterialShader {
                shader,
                displacement_bound: sea.displacement_bound(),
            }),
            ..scene.material(m)?
        },
    )?;
    let options = PreparedModelOptions {
        ray_data: scene.ray_data(),
    };
    for mesh in sea.patches(m, quality) {
        let model = scene.add_model(
            device,
            queue,
            PreparedModel::with_options(vec![mesh], options)?,
        )?;
        patches.push(model);
        scene.add_instance(device, queue, InstanceState::new(model), Mobility::Static)?;
    }
    Ok(id)
}
