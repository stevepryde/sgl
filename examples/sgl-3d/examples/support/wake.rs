//! Static lake grid. The example owns the wake track and the conversion
//! from the posts' world coordinates to solid cells.
use super::{
    Error, InstanceState, Material, MaterialShader, Mobility, ModelMesh, POSTS, PreparedModel,
    Scene, ShaderSource, SurfaceMaterial, Vertex,
};
use sgl_3d::{ShaderResourceId, WaterField, WaterImpulse};

pub fn swell(seconds: f64) -> sgl_3d::Ocean {
    sgl_3d::Ocean {
        seconds,
        height: 0.5,
        extent: 64.,
        foam: true,
        ..Default::default()
    }
}

pub fn add(
    scene: &mut Scene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    water: Material,
    n: u32,
    ocean: Option<ShaderResourceId>,
) -> Result<(ShaderResourceId, sgl_3d::MaterialId), Box<dyn Error>> {
    let field = WaterField {
        extent: 64.,
        resolution: n,
        foam: true,
        ..Default::default()
    };
    let spacing = field.extent / n as f32;
    let mut vertices = Vec::new();
    let mut mask = Vec::new();
    let border = if ocean.is_some() { n.div_ceil(4) } else { 0 };
    let width = n + 2 * border;
    for j in 0..width {
        for i in 0..width {
            let u = i as f32 + 0.5 - border as f32;
            let v = j as f32 + 0.5 - border as f32;
            let x = u * spacing - 32.;
            let z = v * spacing - 56.;
            let half = 0.15f32.max(spacing * 0.5);
            if u > 0. && v > 0. && u < n as f32 && v < n as f32 {
                mask.push(
                    POSTS
                        .iter()
                        .any(|&(px, pz)| (x - px).abs() <= half && (z - pz).abs() <= half),
                );
            }
            vertices.push(Vertex {
                position: [x, 0., z],
                normal: [0., 1., 0.],
                tangent: [1., 0., 0., 1.],
                uv: [u / n as f32, v / n as f32],
                uv1: [0.; 2],
                color: [1.; 4],
            });
        }
    }
    let id = scene.add_water_field(field, &mask)?;
    let shore = scene.water_shore(id)?.unwrap();
    let (shader, planar_reflector) = if let Some(sea) = ocean {
        let mut plane = sgl_3d::PlanarReflector::new(super::Vec3::ZERO, super::Vec3::Y);
        plane.clip_margin = Some(0.05);
        (
            scene.add_shader(
                ShaderSource {
                    label: "lagoon".into(),
                    wgsl: include_str!("lagoon.wgsl").into(),
                }
                .with_resources([id, sea, shore]),
            )?,
            Some(scene.add_planar_reflector(plane)?),
        )
    } else {
        (
            scene.add_shader(
                ShaderSource {
                    label: "wake".into(),
                    wgsl: include_str!("wake.wgsl").into(),
                }
                .with_resources([id, shore]),
            )?,
            None,
        )
    };
    let material = scene.add_materials(
        device,
        queue,
        &[Material {
            thickness: 2.,
            ..water
        }],
        &[],
    )?[0];
    scene.set_material(
        queue,
        material,
        SurfaceMaterial {
            planar_reflector,
            shader: Some(MaterialShader {
                shader,
                displacement_bound: field.displacement_bound
                    + ocean.map_or(0., |_| swell(0.).displacement_bound()),
            }),
            ..scene.material(material)?
        },
    )?;
    scene.set_shader_parameters(
        queue,
        material,
        bytemuck::bytes_of(&[n as f32, spacing, 0., 0.]),
    )?;
    let n = width;
    let indices = (0..n - 1)
        .flat_map(|z| (0..n - 1).map(move |x| z * n + x))
        .flat_map(|a| [a, a + n, a + 1, a + 1, a + n, a + n + 1])
        .collect();
    let mesh = ModelMesh {
        vertices,
        indices,
        material,
        deformation: Default::default(),
    };
    let model = scene.add_model(device, queue, PreparedModel::new(vec![mesh])?)?;
    scene.add_instance(device, queue, InstanceState::new(model), Mobility::Static)?;
    Ok((id, material))
}

pub fn advance(
    scene: &mut Scene,
    id: ShaderResourceId,
    frame: usize,
    rain: bool,
) -> Result<(), Box<dyn Error>> {
    let impulse = |center, height| WaterImpulse {
        center,
        radius: 0.7,
        height,
    };
    let t = frame as f32 / 60.;
    if rain {
        let drops = std::array::from_fn::<_, 12, _>(|i| {
            let k = (frame * 12 + i) as f32;
            impulse(
                [32. + 31. * (k * 4.1).sin(), 32. + 31. * (k * 2.3).cos()],
                -0.08,
            )
        });
        scene.advance_water(id, 1. / 60., &drops)?;
    } else {
        // Move past the jetty, then let the wake travel on its own.
        let x = 23. + 9. * t;
        let wake = [impulse([x, 44.], 0.065), impulse([x - 0.8, 44.], -0.065)];
        scene.advance_water(id, 1. / 60., if t < 1.5 { &wake } else { &[] })?;
    }
    Ok(())
}
