//! Lighting materials and stone edges adapted from Kaze, sgl-tech ab71397
//! (MIT, Steve Pryde). These models are scenery. All floor heights come
//! from the same terrace dimensions the example uses for collision.
use super::{
    asset,
    kaze::Result,
    player::{END, HEIGHT, LIP, WIDTH},
    render::Gpu,
};
use sgl_3d::{
    asset::{Material, Vertex},
    glam::{Mat4, Quat, Vec3},
    *,
};

fn shader(scene: &mut Scene, label: &str, source: &str) -> Result<ShaderId> {
    Ok(scene.add_shader(ShaderSource {
        label: label.into(),
        wgsl: format!("{}\n{source}", include_str!("noise.wgsl")),
    })?)
}
fn paint(
    scene: &mut Scene,
    gpu: &Gpu,
    id: MaterialId,
    shader: ShaderId,
    unlit: bool,
    displacement_bound: f32,
) -> Result<()> {
    let m = SurfaceMaterial {
        unlit,
        shader: Some(MaterialShader {
            shader,
            displacement_bound,
        }),
        ..scene.material(id)?
    };
    scene.set_material(&gpu.queue, id, m)?;
    Ok(())
}
fn moving(gpu: &Gpu, scene: &mut Scene, model: ModelId) -> Result<InstanceId> {
    Ok(scene.add_instance(
        &gpu.device,
        &gpu.queue,
        InstanceState::new(model),
        Mobility::Moving,
    )?)
}
pub fn add_hero(gpu: &Gpu, scene: &mut Scene, mut asset: asset::Asset) -> Result<InstanceId> {
    let mut paints = Vec::new();
    for (index, m) in asset.materials.iter_mut().enumerate() {
        // RGB is the pigment fill, W selects the hair, glass or eye treatment.
        let wash: [f32; 4] = match m.name.as_str() {
            "hero_face" | "hero_skin" => [0.71, 0.59, 0.59, 0.],
            "hero_iris" => [0.18, 0.23, 0.2, 4.],
            "hero_white" | "hero_mouth" | "hero_brow" | "hero_lashes" => [0., 0., 0., 3.],
            "hero_highlight" => [0.24, 0.22, 0.17, 3.],
            "hero_hair" | "hero_hair_cap" => [0.33, 0.46, 0.53, 1.],
            "hero_crystal" => [0., 0., 0., 2.],
            "hero_scarf" => [0.53, 0.34, 0.42, 0.],
            "hero_leather" | "hero_metal" | "hero_boots" | "hero_cuffs" | "hero_gloves" => {
                [0.46, 0.37, 0.42, 0.]
            }
            "hero_tunic" | "hero_shorts" | "hero_coat" | "hero_cream" => [0.39, 0.36, 0.48, 0.],
            "" => continue, // glTF fallback material
            name => return Err(format!("Unknown hero material {name}").into()),
        };
        paints.push((index, wash));
        if wash[3] >= 2. {
            m.specular = 0.;
            continue;
        }
        let skin = matches!(m.name.as_str(), "hero_face" | "hero_skin");
        let hair = wash[3] == 1.;
        let gain = if skin {
            [1.05, 1., 1.]
        } else {
            [1.31, 1.29, 1.32]
        };
        m.base[..3].copy_from_slice(&gain);
        m.specular = if skin { 0.035 } else { 0.14 };
        m.toon = Some(if skin {
            ToonShading {
                shadow_tint: [0.97, 0.79, 0.78],
                softness: 0.19,
                diffuse_ao_strength: 0.065,
                rim_color: [0.58, 0.32, 0.19],
            }
        } else if hair {
            ToonShading {
                shadow_tint: [0.39, 0.59, 0.84],
                softness: 0.045,
                diffuse_ao_strength: 0.18,
                rim_color: [1., 0.67, 0.29],
            }
        } else {
            ToonShading {
                shadow_tint: [0.62, 0.69, 1.],
                softness: 0.05,
                diffuse_ao_strength: 0.31,
                rim_color: [1., 0.71, 0.32],
            }
        });
        if !skin {
            m.outline = Some(MaterialOutline {
                color: if m.name == "hero_tunic" {
                    [0.025, 0.085, 0.23]
                } else {
                    [0.045, 0.055, 0.085]
                },
                width: if hair { 0.0017 } else { 0.0018 },
                min_pixels: 0.38,
                max_pixels: if hair { 1.2 } else { 1.45 },
            });
        }
    }
    let ids = scene.add_asset(&gpu.device, &gpu.queue, asset)?;
    let toon = shader(scene, "Cel", include_str!("toon_hero.wgsl"))?;
    for (index, wash) in paints {
        let id = ids.materials[index];
        paint(scene, gpu, id, toon, wash[3] >= 2., 0.)?;
        scene.set_shader_parameters(&gpu.queue, id, bytemuck::bytes_of(&wash))?;
    }
    moving(gpu, scene, ids.model)
}
const STONE: Vec3 = Vec3::new(0.64, 0.51, 0.36);
const PALE: Vec3 = Vec3::new(0.83, 0.73, 0.55);
const INK: Vec3 = Vec3::new(0.055, 0.13, 0.16);
const JADE: Vec3 = Vec3::new(0.035, 0.32, 0.34);
const GOLD: Vec3 = Vec3::new(0.91, 0.49, 0.08);
#[derive(Default)]
struct Mason {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}
impl Mason {
    fn face(&mut self, points: [Vec3; 4], color: Vec3) {
        let [a, b, _, d] = points;
        let tangent = (b - a).normalize();
        let normal = tangent.cross(d - a).normalize();
        let base = self.vertices.len() as u32;
        for p in points {
            self.vertices.push(Vertex {
                position: p.to_array(),
                normal: normal.to_array(),
                tangent: tangent.extend(1.).to_array(),
                color: color.extend(1.).to_array(),
                uv: [0.; 2],
                uv1: [0.; 2],
            });
        }
        self.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    // Four mitred bevel faces catch the sun on the top arris.
    fn stone(&mut self, c: Vec3, size: Vec3, color: Vec3) {
        let h = size * 0.5;
        let b = (h.min_element() * 0.24).min(0.018);
        let corners = |y, inset| {
            [(-1., -1.), (-1., 1.), (1., 1.), (1., -1.)]
                .map(|(x, z)| c + Vec3::new(x * (h.x - inset), y, z * (h.z - inset)))
        };
        let bot = corners(-h.y, 0.);
        let mid = corners(h.y - b, 0.);
        let top = corners(h.y, b);
        self.face(top, color);
        self.face([bot[3], bot[2], bot[1], bot[0]], color);
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.face([bot[i], bot[j], mid[j], mid[i]], color);
            self.face([mid[i], mid[j], top[j], top[i]], color * 1.1);
        }
    }
    fn install(self, gpu: &Gpu, scene: &mut Scene, shader: ShaderId) -> Result<()> {
        let material = scene.add_materials(
            &gpu.device,
            &gpu.queue,
            &[Material {
                roughness: 0.86,
                metallic: 0.,
                base: [1.; 4],
                ..Default::default()
            }],
            &[],
        )?[0];
        paint(scene, gpu, material, shader, false, 0.)?;
        scene.set_shader_parameters(&gpu.queue, material, bytemuck::bytes_of(&[0f32; 4]))?;
        let model = scene.add_model(
            &gpu.device,
            &gpu.queue,
            PreparedModel::new(vec![ModelMesh {
                vertices: self.vertices,
                indices: self.indices,
                material,
                deformation: Default::default(),
            }])?,
        )?;
        scene.add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState::new(model),
            Mobility::Static,
        )?;
        Ok(())
    }
}

pub fn build(gpu: &Gpu, scene: &mut Scene) -> Result<()> {
    let mut tiles = Mason::default();
    let v = Vec3::new;
    let grass = v(0.22, 0.47, 0.092);
    tiles.stone(v(0., -0.36, 3.), v(105., 0.4, 105.), grass);
    tiles.stone(v(0., -0.14, 3.), v(WIDTH * 2., 0.08, 23.), INK);
    for x in -(WIDTH as i32)..WIDTH as i32 {
        let cx = x as f32 + 0.5;
        for z in -8..=END as i32 {
            let high = z as f32 > LIP;
            let h = if high { HEIGHT } else { 0. };
            let tint = 0.92 + 0.08 * ((x * 31 + z * 17) as f32).sin();
            let edge = cx.abs() > WIDTH - 1. || z == -8 || z == END as i32;
            let col = if edge {
                INK
            } else {
                STONE.lerp(PALE, 0.38) * tint
            };
            tiles.stone(v(cx, h - 0.052, z as f32), v(0.991, 0.104, 0.991), col);
        }
        tiles.stone(v(cx, 0.35, LIP + 4.5), v(0.995, 0.89, 8.97), STONE * 0.8);
        for (y, h, c) in [(0.69, 0.16, JADE), (0.78, 0.025, GOLD), (0.58, 0.025, GOLD)] {
            tiles.stone(v(cx, y, LIP + 0.012), v(0.993, h, 0.046), c);
        }
    }
    for side in [-1., 1.] {
        for (offset, w, col) in [(0.86, 0.072, GOLD), (0.5, 0.48, JADE), (0.14, 0.03, GOLD)] {
            for (lo, hi, h) in [(-8.5, LIP, 0.), (LIP, END + 0.5, HEIGHT)] {
                tiles.stone(
                    v(side * (WIDTH - offset), h, (lo + hi) * 0.5),
                    v(w, 0.008, hi - lo),
                    col,
                );
            }
        }
    }
    let stone = shader(scene, "Terrace", include_str!("stone.wgsl"))?;
    tiles.install(gpu, scene, stone)?;
    let trees = shader(scene, "Cherry blossom", include_str!("leaves.wgsl"))?;
    for (name, program, count) in [("mountains.glb", stone, 4), ("sakura_tree.glb", trees, 28)] {
        let data = asset::load(&asset(name))?;
        let kind: Vec<_> = data
            .materials
            .iter()
            .map(|m| match m.name.as_str() {
                "mountain" | "sakura" => 1f32,
                _ => 0.,
            })
            .collect();
        let ids = scene.add_asset(&gpu.device, &gpu.queue, data)?;
        for (id, k) in ids.materials.into_iter().zip(kind) {
            paint(
                scene,
                gpu,
                id,
                program,
                false,
                if program == trees { 0.16 } else { 0. },
            )?;
            scene.set_shader_parameters(&gpu.queue, id, bytemuck::bytes_of(&[k, 0., 0., 0.]))?;
        }
        for i in 0..count {
            let a = i as f32 * std::f32::consts::TAU / count as f32;
            let r = 13. + 3.4 * (11. * a).sin();
            let (p, s) = if program == stone {
                (v(0., -13., 3.), 0.82)
            } else {
                (
                    v(a.cos() * (r + 2.), -0.16, a.sin() * (r + 5.) + 3.),
                    0.89 + 0.21 * (a * 7.).cos(),
                )
            };
            let pose = Mat4::from_scale_rotation_translation(
                Vec3::splat(s),
                Quat::from_rotation_y(a * 9.),
                p,
            );
            scene.add_instance(
                &gpu.device,
                &gpu.queue,
                InstanceState {
                    pose,
                    ..InstanceState::new(ids.model)
                },
                Mobility::Static,
            )?;
        }
    }
    Ok(())
}
