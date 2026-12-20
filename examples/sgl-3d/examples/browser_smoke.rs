//! Browser lane smoke test (testing.md 5): SGL3D on the browser's WebGPU.
//! Built for wasm32 as a `cdylib`, bound with `wasm-bindgen --target web`,
//! and driven by Playwright from `browser/sgl3d.test.ts` via
//! `bun scripts/tasks.ts check-browser`.
//!
//! First, on a device of its own, it loads a GLB of PNG and JPEG images
//! with the browser's decoder and compares their texels with the `image`
//! crate's (`images`, `support/browser_images.rs`). Then it creates a
//! device with the adapter's limits, builds a scene and renders
//! a few frames of it under several settings into an offscreen target. The
//! scene holds a textured ground, its map on its second UV set through a
//! transform; a box that shades part of it from a
//! shadowed sun, its occlusion and specular maps in an image of their own;
//! a masked grate and a blended pane that receives
//! screen-space reflections; a skinned and morphed box; point, spot and
//! rectangle lights; a decal; a baked specular probe; a dynamic GI volume
//! over the ground; glow, heat shimmer and mist; a fog volume; a glass pane whose
//! thickness varies across it through a game's shader
//! (`support/glass.wgsl`, composed and validated through naga in the
//! browser); a closed glass box whose shader reads its volume path
//! (`support/volume_glass.wgsl`), so the volume layers draw where the tier
//! is `Extended`; and an environment. Where the device has BC, the
//! grate's image and the probe are block-compressed, as a game ships them.
//! Each configuration reports `ok` or `FAIL`: WebGPU validation, out-of-memory and
//! internal errors fail it, and so does a ground pixel in the box's shadow
//! that is not clearly darker than one the sun reaches. That expectation comes
//! from the geometry alone: the box stands between the sun and the shadowed
//! point, and nothing stands between it and the lit one. Frames are read
//! back through the library's `diagnostics::read_async`. Before the scene,
//! it captures a specular probe inside an enclosure of uniform emission,
//! after dropping one capture part-way, and every texel must hold the
//! emission (`probe_capture`). Then a screen shows the picture a second
//! view draws into a render texture: its centre must hold the colour the
//! source has in that frame, and the report gives the frame's GPU time
//! against the same two views drawing into separate textures (`monitor`).
//! Then a game's HDR effect, compiled ahead, attenuates a near and a far
//! panel of one radiance by distance: the far one must show darker than
//! the near one, which it does not without the effect (`hdr_effect`).
//! Then an outline, compiled ahead, rings a selected panel half behind an
//! occluder: beside its sight the visible colour, beside its hidden part
//! the hidden one, and nothing farther than its width (`outline`).
//! Then a mirror shows a live specular probe refreshed under each pace: its
//! centre must hold the colour of the last published cube in every frame,
//! and the report gives the refresh passes' GPU time (`live_probe`).
//! Then a level is compiled ahead, its jobs creating with WebGPU's
//! asynchronous calls: in the task that ran them every one is still
//! pending, and its first frame, and one drawn while they compiled, match
//! an ordinary level's bytes (`asynchronous compile jobs`).
//! Then a mirror shows a source behind the viewer through a planar
//! reflector: its centre must hold the colour the source has in that
//! frame, at each level and in fog, and the report gives the frame's GPU
//! time at two levels, in fog and without the picture, and what the
//! reflected view draws (`mirror`).
//! Last, on devices of their own requested through sgl-2d, a limit above
//! the default the device must report and one beyond the adapter it must refuse
//! (`canvas_device_request`), and an SGL3D view rendered into sgl-2d's
//! canvas with a HUD drawn over it (`hud_over_view`).
#![cfg(target_arch = "wasm32")]
#![allow(clippy::future_not_send)]

#[path = "support/browser_images.rs"]
mod browser_images;
#[path = "support/lighting/mod.rs"]
mod lighting;

use sgl_3d::glam::camera;
use sgl_3d::{
    AlphaMode, Backdrop, BakedSpecularProbe, Camera, Decal, DirectionalLight, DirectionalShadow,
    DynamicGiVolume, EnvironmentId, Fog, FogVolume, FrameInput, HemisphereLight, InstanceId,
    InstanceState, Light, LightShape, MaterialShader, Mist, Mobility, ModelMesh, Outline,
    PreparedModel, RenderTexture, Renderer, Scene, ShaderSource, SpecularProbeBox,
    SpecularProbeRadiance, SpecularProbeTexels, SurfaceMaterial, View, ViewFrame, ViewOutput,
    asset::{
        Asset, CompressedImage, CpuMesh, Image, Material, MaterialTexture, Sampler, TextureFilter,
        TextureWrap, UvSet, UvTransform, Vertex,
    },
    deformation::{
        Influence, Joint, MeshDeformation, MorphDelta, MorphTarget, MorphWeight, Node, Rig,
        Transform,
    },
    effects::Glow,
    environment::{EnvironmentMap, PmremAtlas},
    glam::{Mat4, Vec3, Vec4},
    heat_distortion::HeatDistortion,
    settings::{
        AmbientOcclusionQuality, Antialiasing, ContactShadows, DepthOfField, DynamicGiQuality,
        FsrQuality, MotionBlur, ReflectionMethod, RenderPreset, ScreenSpaceReflections, Settings,
        WorldSpaceReflections,
    },
    timing::GpuTiming,
};
#[path = "support/fog_plume.rs"]
mod fog_plume;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use wasm_bindgen::prelude::*;

const SIZE: [u32; 2] = [256, 192];
const FRAMES: u32 = 4;
/// The sun shines down and along +X, so the box's shadow falls on +X of it.
const SUN: Vec3 = Vec3::new(1., -1., 0.);
/// On the ground's top face (y = 0): back towards the sun it passes through
/// the box (x and z within ±0.5, y within 0..2) at y = 1.5.
const SHADOWED: Vec3 = Vec3::new(1.5, 0., 0.);
/// Beside it, beyond the box's depth, so nothing stands towards the sun.
const LIT: Vec3 = Vec3::new(1.5, 0., 2.);

fn material(base: [f32; 4], metallic: f32, roughness: f32) -> Material {
    Material {
        name: "smoke surface".into(),
        base,
        metallic,
        roughness,
        coat_roughness: 0.3,
        ..Default::default()
    }
}

fn cuboid(center: Vec3, size: Vec3, material: usize) -> CpuMesh {
    let half = size * 0.5;
    let mut mesh = CpuMesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        material,
        deformation: Default::default(),
    };
    for (normal, u, v) in [
        (Vec3::X, -Vec3::Z, Vec3::Y),
        (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, -Vec3::Z),
        (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, -Vec3::X, Vec3::Y),
    ] {
        let start = mesh.vertices.len() as u32;
        for [s, t] in [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]] {
            mesh.vertices.push(Vertex {
                // A second UV set, which the ground's base map samples
                // (`world`).
                uv1: [(t + 1.) * 0.5, (s + 1.) * 0.5],
                tangent: [u.x, u.y, u.z, 1.],
                position: (center + (normal + u * s + v * t) * half).to_array(),
                normal: normal.to_array(),
                uv: [(s + 1.) * 0.5, (t + 1.) * 0.5],
                color: [1.; 4],
            });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
    }
    mesh
}

/// A double-sided quad at `center` spanning `u` and `v` (half extents).
fn panel(center: Vec3, u: Vec3, v: Vec3, material: usize) -> CpuMesh {
    let normal = u.cross(v).normalize();
    CpuMesh {
        vertices: [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
            .map(|[s, t]| Vertex {
                uv1: [0.0; 2],
                tangent: [u.x, u.y, u.z, 1.],
                position: (center + u * s + v * t).to_array(),
                normal: normal.to_array(),
                uv: [(s + 1.) * 0.5, (1. - t) * 0.5],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
        deformation: Default::default(),
    }
}

/// A map of image 0 in a second sampler state, nearest and clamped, which
/// the shader samples beside a map in glTF's default state, under a black
/// emission factor, so it changes no pixel: the material draws through the
/// pipelines that sample a map in the shader.
fn black_emission_map() -> Option<MaterialTexture> {
    Some(MaterialTexture {
        sampler: Sampler {
            mag_filter: TextureFilter::Nearest,
            min_filter: TextureFilter::Nearest,
            mipmap_filter: None,
            wrap: [TextureWrap::ClampToEdge; 2],
        },
        ..MaterialTexture::new(0)
    })
}

/// The textured ground and the box that shadows it. The ground's base
/// texture is a uniform light grey, so its texels do not vary between the
/// measured points: it samples the mesh's second UV set through a rotating
/// and tiling transform, which draws the ground through the pipelines that
/// resolve a map's coordinates. Its black emission map is sampled in the
/// shader (`black_emission_map`). The box takes the same grey as an
/// occlusion map of its own and as its specular and specular colour maps,
/// which the `Extended` tier binds and samples beside its other maps.
fn world() -> Asset {
    let mut ground = material([1.; 4], 0., 0.8);
    ground.base_texture = Some(MaterialTexture {
        uv_set: UvSet::Uv1,
        transform: UvTransform {
            offset: [0.25, 0.5],
            rotation: 0.6,
            scale: [4., 4.],
        },
        ..MaterialTexture::new(0)
    });
    ground.emissive_texture = black_emission_map();
    let mut shade = material([0.6, 0.3, 0.2, 1.], 0., 0.5);
    shade.occlusion_texture = Some(MaterialTexture::new(0));
    shade.specular_texture = Some(MaterialTexture::new(0));
    shade.specular_color_texture = Some(MaterialTexture::new(0));
    Asset {
        meshes: vec![
            cuboid(Vec3::new(0., -0.2, 0.), Vec3::new(14., 0.4, 14.), 0),
            cuboid(Vec3::new(0., 1., 0.), Vec3::new(1., 2., 1.), 1),
        ],
        materials: vec![ground, shade],
        images: vec![Image::Rgba8(image::RgbaImage::from_pixel(
            8,
            8,
            image::Rgba([200, 200, 200, 255]),
        ))],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// A masked grate (the BC7 `grate.ktx2` where the device has BC, else an
/// RGBA8 lattice), whose black emission map is sampled in the shader
/// (`black_emission_map`), and a blended pane that receives screen-space
/// reflections, both behind the box from the camera.
fn alpha_content(bc: bool) -> Result<Asset, String> {
    let image = if bc {
        Image::Compressed(
            CompressedImage::from_ktx2(include_bytes!("grate.ktx2"))
                .map_err(|e| format!("grate.ktx2: {e}"))?,
        )
    } else {
        Image::Rgba8(image::RgbaImage::from_fn(32, 32, |x, y| {
            let bar = x % 8 < 2 || y % 8 < 2;
            image::Rgba([150, 150, 160, if bar { 255 } else { 0 }])
        }))
    };
    let mut bars = material([0.6, 0.6, 0.62, 1.], 0.8, 0.35);
    bars.base_texture = Some(MaterialTexture::new(0));
    bars.emissive_texture = black_emission_map();
    bars.double_sided = true;
    bars.outline = Some(Default::default());
    bars.alpha = AlphaMode::Mask { cutoff: 0.5 };
    let mut glass = material([0.2, 0.5, 1., 0.4], 0., 0.05);
    glass.double_sided = true;
    glass.alpha = AlphaMode::Blend {
        receives_screen_space_reflections: true,
        keeps_specular: false,
    };
    Ok(Asset {
        meshes: vec![
            panel(Vec3::new(-3., 1.5, -3.), Vec3::X, Vec3::Y, 0),
            panel(Vec3::new(-1., 1., -3.5), Vec3::X * 0.8, Vec3::Y * 0.8, 1),
        ],
        materials: vec![bars, glass],
        images: vec![image],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    })
}

/// A BC6H block in mode 11 (one region, 10-bit endpoints) with both
/// endpoints `endpoint` and every index 0: per the D3D11 format each texel
/// decodes to ((endpoint << 16) + 0x8000) >> 10, finished as (x * 31) >> 6,
/// a binary16 value (400 gives 0x307F, about 0.14).
fn bc6h_block(endpoint: u16) -> [u8; 16] {
    let mut block = 0b00011u128;
    for channel in 0..3 {
        block |= u128::from(endpoint) << (5 + 10 * channel);
        block |= u128::from(endpoint) << (35 + 10 * channel);
    }
    block.to_le_bytes()
}

/// A dim, uniform probe whose influence covers the scene, with a proxy box
/// for parallax: BC6H blocks where the device has BC, else RGBA16F.
fn probe(bc: bool) -> BakedSpecularProbe {
    const FACE: u32 = 64;
    let texels = if bc {
        let blocks: usize = (0..7)
            .map(|level| (FACE >> level).div_ceil(4).pow(2) as usize * 6)
            .sum();
        SpecularProbeTexels::Bc6hUfloat(bc6h_block(400).repeat(blocks))
    } else {
        let texels: usize = (0..7)
            .map(|level| (FACE >> level).pow(2) as usize * 6)
            .sum();
        SpecularProbeTexels::Rgba16Float([0x307f, 0x307f, 0x307f, 0x3c00].repeat(texels))
    };
    BakedSpecularProbe {
        center: Vec3::new(0., 1., 0.),
        world_to_local: Mat4::IDENTITY,
        influence: SpecularProbeBox {
            min: Vec3::new(-7., -1., -7.),
            max: Vec3::new(7., 4., 7.),
        },
        blend: Vec3::ONE,
        proxy: Some(SpecularProbeBox {
            min: Vec3::new(-7., 0., -7.),
            max: Vec3::new(7., 5., 7.),
        }),
        radiance: SpecularProbeRadiance {
            face_size: FACE,
            texels,
        },
    }
}

/// A box skinned to one joint, with one morph target that lifts its top
/// face, away from the measured points.
fn deforming() -> Asset {
    let mut mesh = cuboid(Vec3::new(0., 0.4, 0.), Vec3::splat(0.8), 0);
    let deltas = mesh
        .vertices
        .iter()
        .map(|vertex| MorphDelta {
            position: if vertex.position[1] > 0.5 {
                [0., 0.3, 0.]
            } else {
                [0.; 3]
            },
            normal: [0.; 3],
            tangent: [0.; 3],
        })
        .collect();
    mesh.deformation = MeshDeformation {
        influences: vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.],
            };
            mesh.vertices.len()
        ],
        morph_targets: vec![MorphTarget { weight: 0, deltas }],
    };
    Asset {
        meshes: vec![mesh],
        materials: vec![Material {
            outline: Some(Default::default()),
            ..material([0.3, 0.6, 0.3, 1.], 0., 0.4)
        }],
        images: Vec::new(),
        rig: Rig {
            nodes: vec![Node {
                name: None,
                parent: None,
                rest: Transform::IDENTITY,
            }],
            joints: vec![Joint {
                node: 0,
                inverse_bind: Mat4::IDENTITY,
            }],
            morph_weights: vec![MorphWeight {
                node: 0,
                name: None,
                rest: 0.,
            }],
            clips: Vec::new(),
            springs: Default::default(),
        },
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// A constant radiance field: 16-pixel cube faces in a 336×64 cube-UV atlas,
/// RGBA16F texels of (1/32, 1/32, 1/32, 1).
fn environment() -> EnvironmentMap {
    EnvironmentMap {
        panorama: image::RgbaImage::from_pixel(4, 2, image::Rgba([50, 50, 50, 255])),
        filtered: PmremAtlas {
            width: 336,
            height: 64,
            rgba16: [0x2800u16, 0x2800, 0x2800, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .cycle()
                .take(336 * 64 * 8)
                .collect(),
        },
    }
}

/// What the frames name of the scene's content.
#[derive(Clone, Copy)]
struct Content {
    environment: EnvironmentId,
    deforming: InstanceId,
}

/// A transmissive glass pane beside the deforming box, away from the
/// measured points, whose thickness its shader (`support/glass.wgsl`)
/// takes from each vertex's data: 20 cm at its foot, 1 cm at its top.
fn add_glass(device: &wgpu::Device, queue: &wgpu::Queue, scene: &mut Scene) -> Result<(), String> {
    let shader = scene
        .add_shader(ShaderSource {
            wgsl: include_str!("support/glass.wgsl").into(),
            label: "tinted glass".into(),
        })
        .map_err(|e| format!("add_shader: {e}"))?;
    let glass = Material {
        base: [1.; 4],
        metallic: 0.,
        roughness: 0.05,
        transmission: 1.,
        thickness: 0.1,
        double_sided: true,
        casts_directional_shadow: false,
        ..Default::default()
    };
    let glass = scene
        .add_materials(device, queue, &[glass], &[])
        .map_err(|e| format!("add_materials: {e}"))?[0];
    // A material names its shader once added.
    let values = SurfaceMaterial {
        shader: Some(MaterialShader {
            shader,
            displacement_bound: 0.,
        }),
        ..scene
            .material(glass)
            .map_err(|e| format!("material: {e}"))?
    };
    scene
        .set_material(queue, glass, values)
        .map_err(|e| format!("set_material: {e}"))?;
    // The block `tint` mirrors: glass.wgsl's ShaderParams, one vec4.
    let tint = [0.4f32, 0.8, 0.6, 1.].map(|color| -color.ln() / 0.1);
    let layout = scene
        .shader_parameters_layout(shader)
        .map_err(|e| format!("shader_parameters_layout: {e}"))?;
    if layout.size as usize != size_of_val(&tint) || layout.fields.len() != 1 {
        return Err(format!("glass: ShaderParams is not one vec4: {layout:?}"));
    }
    scene
        .set_shader_parameters(queue, glass, bytemuck::bytes_of(&tint))
        .map_err(|e| format!("set_shader_parameters: {e}"))?;
    let corners = [(-0.6, 0.), (0.6, 0.), (0.6, 1.2), (-0.6, 1.2)];
    let mesh = ModelMesh {
        vertices: corners
            .map(|(x, y)| Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                position: [x - 1.2, y, 3.5],
                normal: [0., 0., 1.],
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: glass,
        deformation: Default::default(),
    };
    let thickness = corners
        .map(|(_, y)| [0.2 - 0.19 * y / 1.2, 0., 0., 0.])
        .to_vec();
    let model = PreparedModel::with_shader_data(vec![mesh], vec![thickness])
        .map_err(|e| format!("PreparedModel: {e}"))?;
    let model = scene
        .add_model(device, queue, model)
        .map_err(|e| format!("add_model: {e}"))?;
    scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .map_err(|e| format!("add_instance: {e}"))?;
    Ok(())
}

/// A closed, double-sided glass box beside the pane, away from the measured
/// points, whose shader (`support/volume_glass.wgsl`) absorbs over its
/// volume path: the volume layers' passes and programs run where the tier
/// is `Extended`, and the shader takes its authored 40 cm elsewhere.
fn add_volume_glass(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
) -> Result<(), String> {
    let shader = scene
        .add_shader(ShaderSource {
            wgsl: include_str!("support/volume_glass.wgsl").into(),
            label: "volume glass".into(),
        })
        .map_err(|e| format!("add_shader: {e}"))?;
    let glass = Material {
        base: [1.; 4],
        metallic: 0.,
        roughness: 0.05,
        transmission: 1.,
        alpha: AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
        double_sided: true,
        casts_directional_shadow: false,
        ..Default::default()
    };
    let glass = scene
        .add_materials(device, queue, &[glass], &[])
        .map_err(|e| format!("add_materials: {e}"))?[0];
    let values = SurfaceMaterial {
        shader: Some(MaterialShader {
            shader,
            displacement_bound: 0.,
        }),
        ..scene
            .material(glass)
            .map_err(|e| format!("material: {e}"))?
    };
    scene
        .set_material(queue, glass, values)
        .map_err(|e| format!("set_material: {e}"))?;
    // volume_glass.wgsl's ShaderParams, two vec4s: the absorption per metre
    // with the authored thickness, and no wobble.
    let tint = [0.5f32, 0.8, 0.7].map(|color| -color.ln() / 0.4);
    let params = [[tint[0], tint[1], tint[2], 0.4], [0.; 4]];
    let layout = scene
        .shader_parameters_layout(shader)
        .map_err(|e| format!("shader_parameters_layout: {e}"))?;
    if layout.size as usize != size_of_val(&params) || layout.fields.len() != 2 {
        return Err(format!(
            "volume glass: ShaderParams is not two vec4s: {layout:?}"
        ));
    }
    scene
        .set_shader_parameters(queue, glass, bytemuck::bytes_of(&params))
        .map_err(|e| format!("set_shader_parameters: {e}"))?;
    let mesh = cuboid(Vec3::new(-1.2, 0.3, 4.6), Vec3::splat(0.4), 0);
    let mesh = ModelMesh {
        vertices: mesh.vertices,
        indices: mesh.indices,
        material: glass,
        deformation: Default::default(),
    };
    let model = PreparedModel::new(vec![mesh]).map_err(|e| format!("PreparedModel: {e}"))?;
    let model = scene
        .add_model(device, queue, model)
        .map_err(|e| format!("add_model: {e}"))?;
    scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .map_err(|e| format!("add_instance: {e}"))?;
    Ok(())
}

fn add_content(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
) -> Result<Content, String> {
    let bc = device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    for (asset, emitter) in [(world(), Some(1)), (alpha_content(bc)?, None)] {
        let ids = scene
            .add_asset(device, queue, asset)
            .map_err(|e| format!("add_asset: {e}"))?;
        if let Some(index) = emitter {
            let pose =
                Mat4::from_translation(Vec3::new(3., 0., -2.)) * Mat4::from_scale(Vec3::splat(0.1));
            let mut batch =
                sgl_3d::ScatterBatch::new(ids.model, &[sgl_3d::ScatterInstance::new(pose)])
                    .map_err(|e| e.to_string())?;
            batch.casts_shadows = true;
            scene
                .add_scatter(device, queue, batch)
                .map_err(|e| e.to_string())?;
            // Exercise linear HDR mip generation in the low GI configuration.
            // Keep the stripe on the box narrow beside the shadow control.
            use wgpu::util::DeviceExt;
            let mut row = [[0f32; 4]; 63];
            row[31] = [2., 0., 0., 1.];
            let image = device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("browser ray emission"),
                    size: wgpu::Extent3d {
                        width: 63,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    sample_count: 1,
                    mip_level_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::default(),
                bytemuck::cast_slice(&row),
            );
            let id = scene
                .add_shader_resource(sgl_3d::ShaderResource::Texture2d(image))
                .map_err(|e| e.to_string())?;
            scene
                .set_ray_emission(queue, ids.materials[index], Some(id))
                .map_err(|e| e.to_string())?;
        }
        scene
            .add_instance(
                device,
                queue,
                InstanceState::new(ids.model),
                Mobility::Static,
            )
            .map_err(|e| format!("add_instance: {e}"))?;
    }
    // Local lights away from the measured points, on the far side of the box.
    for light in [
        Light {
            position: Vec3::new(-3., 1.5, -1.),
            shape: LightShape::Point {
                radius: LightShape::DEFAULT_RADIUS,
            },
            color: [0.4, 0.6, 1.],
            intensity: 2.,
            range: 6.,
            specular: 1.,
            casts_shadow: true,
            ..Default::default()
        },
        Light {
            position: Vec3::new(-2., 3., -2.),
            shape: LightShape::Spot {
                direction: Vec3::NEG_Y,
                inner_angle: 0.3,
                outer_angle: 0.5,
                radius: LightShape::DEFAULT_RADIUS,
            },
            color: [1., 0.8, 0.6],
            intensity: 10.,
            range: 5.,
            specular: 1.,
            casts_shadow: true,
            ..Default::default()
        },
        Light {
            position: Vec3::new(-4., 1., 0.),
            shape: LightShape::Rect {
                direction: Vec3::X,
                width_axis: Vec3::Z,
                width: 1.,
                height: 0.3,
            },
            color: [0.7, 0.9, 1.],
            intensity: 3.,
            range: 4.,
            specular: 1.,
            casts_shadow: false,
            ..Default::default()
        },
    ] {
        scene
            .add_light(device, queue, light)
            .map_err(|e| format!("add_light: {e}"))?;
    }
    add_glass(device, queue, scene)?;
    add_volume_glass(device, queue, scene)?;
    let paint = scene
        .add_decal_image(Image::Rgba8(image::RgbaImage::from_pixel(
            8,
            8,
            image::Rgba([230, 170, 20, 255]),
        )))
        .map_err(|e| format!("add_decal_image: {e}"))?;
    scene
        .add_decal(
            device,
            queue,
            Decal {
                position: Vec3::new(-2., 0., 2.),
                size: Vec3::new(1., 0.3, 1.),
                normal_fade: 0.5,
                ..Decal::new(paint)
            },
        )
        .map_err(|e| format!("add_decal: {e}"))?;
    let model = scene
        .add_asset(device, queue, deforming())
        .map_err(|e| format!("add_asset: {e}"))?
        .model;
    let deforming = scene
        .add_instance(
            device,
            queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(-2.5, 0., 2.5)),
                ..InstanceState::new(model)
            },
            Mobility::Moving,
        )
        .map_err(|e| format!("add_instance: {e}"))?;
    // Scroll a brush profile along caller-authored UVs on the frame clock.
    let shader = scene
        .add_glow_shader(ShaderSource {
            label: "scrolling glow".into(),
            wgsl: include_str!("support/glow.wgsl").into(),
        })
        .map_err(|e| format!("add_glow_shader: {e}"))?;
    let vertices = [[-3., 0.5, -1.], [-2.5, 1.2, -1.], [-2., 0.5, -1.]].map(|position| Glow {
        position,
        uv: [position[0] + 3., position[1]],
        color: [1., 0.5, 0.2, 0.8],
        soft_distance: 0.2,
        ..Default::default()
    });
    scene
        .update_effects(
            device,
            queue,
            &[sgl_3d::effects::GlowBatch {
                vertices: &vertices,
                blend: sgl_3d::effects::GlowBlend::Blended,
                shader: Some(sgl_3d::effects::GlowShader {
                    shader,
                    parameters: bytemuck::bytes_of(&[0.25f32, 0.]),
                }),
            }],
        )
        .map_err(|e| format!("update_effects: {e}"))?;
    let heat = |position: [f32; 3], weight: f32| HeatDistortion {
        position,
        displacement: [4., -2.],
        weight,
    };
    scene
        .update_heat_distortion(
            queue,
            &[
                heat([-3., 1.5, -1.], 0.),
                heat([-2., 1.5, -1.], 0.),
                heat([-2.5, 2.2, -1.], 1.),
            ],
        )
        .map_err(|e| format!("update_heat_distortion: {e}"))?;
    scene
        .update_mist(device, &[[-3., 0.3, 1.], [-2.5, 0.3, 1.5]])
        .map_err(|e| format!("update_mist: {e}"))?;
    scene
        .update_fog_volumes(
            device,
            queue,
            &[FogVolume {
                center: Vec3::new(-3., 1., -2.),
                density: 0.1,
                albedo: [0.9, 0.95, 1.],
                edge_fade: 0.5,
                ..Default::default()
            }],
        )
        .map_err(|e| format!("update_fog_volumes: {e}"))?;
    let plume = fog_plume::plume(device, queue, scene).map_err(|e| e.to_string())?;
    scene
        .update_fog_fields(&[plume])
        .map_err(|e| e.to_string())?;
    scene
        .set_baked_specular_probes(device, queue, &[probe(bc)])
        .map_err(|e| format!("set_baked_specular_probes: {e}"))?;
    // Probes a metre apart over the ground around the box.
    scene
        .set_dynamic_gi_volumes(
            device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., 0.25, -4.),
                spacing: Vec3::ONE,
                probes: [9, 3, 9],
            }],
        )
        .map_err(|e| format!("set_dynamic_gi_volumes: {e}"))?;
    let environment = scene
        .add_environment(device, queue, &environment())
        .map_err(|e| format!("add_environment: {e}"))?;
    Ok(Content {
        environment,
        deforming,
    })
}

fn camera() -> Camera {
    let eye = Vec3::new(5., 6., 7.);
    Camera {
        view: camera::rh::view::look_at_mat4(eye, Vec3::new(0.5, 0., 0.5), Vec3::Y),
        projection: sgl_3d::perspective(50f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1),
        eye,
    }
}

/// The output pixel `point` projects to: clip space to NDC, NDC's +Y up to
/// the texture's rows down.
fn pixel(camera: &Camera, point: Vec3) -> [u32; 2] {
    let clip = camera.projection * camera.view * Vec4::new(point.x, point.y, point.z, 1.);
    let ndc = clip / clip.w;
    [
        ((ndc.x * 0.5 + 0.5) * SIZE[0] as f32) as u32,
        ((0.5 - ndc.y * 0.5) * SIZE[1] as f32) as u32,
    ]
}

/// Rec. 709 luma of the output's linear light, on a 0 to 255 scale,
/// averaged over the 3×3 pixels around `at`: the output holds sRGB-encoded
/// bytes, which the sRGB transfer function (IEC 61966-2-1) decodes.
fn luma(pixels: &[u8], at: [u32; 2]) -> f32 {
    let linear = |code: u8| {
        let encoded = f32::from(code) / 255.;
        255. * if encoded <= 0.04045 {
            encoded / 12.92
        } else {
            ((encoded + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut sum = 0.;
    for y in at[1] - 1..=at[1] + 1 {
        for x in at[0] - 1..=at[0] + 1 {
            let p = &pixels[((y * SIZE[0] + x) * 4) as usize..][..3];
            sum += 0.2126 * linear(p[0]) + 0.7152 * linear(p[1]) + 0.0722 * linear(p[2]);
        }
    }
    sum / 9.
}

/// Radiance every inner face of the probe enclosure emits: powers of two,
/// which binary16 holds exactly.
const ENCLOSURE_EMISSION: [f32; 3] = [1., 0.5, 0.25];

/// Captures a specular probe at the centre of a closed box whose inner
/// faces emit `ENCLOSURE_EMISSION` and reflect nothing: they are black, with
/// no light, environment or probe to reflect. Every direction from the
/// centre meets an inner face, so the radiance about it is the emission
/// whichever way it looks, and every texel of every level must hold it: the
/// face average, the mip chain and the GGX prefilter each average copies of
/// it with weights that sum to one, whose float32 error (a few parts in
/// 2^24) is far below half a binary16 step (a part in 2^11), so rounding to
/// the capture's Rgba16Float gives the emission exactly. First a capture is
/// dropped at its readback, its only suspension, which a browser cannot
/// pass before control returns to the page; the renderer must capture
/// again after it.
async fn probe_capture(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    const FACE_SIZE: u32 = 64;
    let mut wall = material([0., 0., 0., 1.], 0., 1.);
    wall.emissive = ENCLOSURE_EMISSION;
    wall.double_sided = true;
    let mut scene = Scene::new(device, queue);
    let enclosure = Asset {
        meshes: vec![cuboid(Vec3::ZERO, Vec3::splat(4.), 0)],
        materials: vec![wall],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let model = scene
        .add_asset(device, queue, enclosure)
        .map_err(|e| format!("add_asset: {e}"))?
        .model;
    scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .map_err(|e| format!("add_instance: {e}"))?;
    let settings = Settings::default();
    let mut renderer = Renderer::new(device);
    let mut scene_view = View::new(
        &renderer,
        device,
        queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &settings,
    )
    .map_err(|e| format!("View::new: {e}"))?;
    let input = FrameInput::new(camera());
    {
        let mut abandoned = std::pin::pin!(renderer.capture_specular_probe_async(
            device,
            queue,
            &mut scene,
            &mut scene_view,
            &input,
            &settings,
            Vec3::ZERO,
            FACE_SIZE,
        ));
        let poll = abandoned
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        if poll.is_ready() {
            return Err("a capture finished before control returned to the page".into());
        }
    }
    let radiance = renderer
        .capture_specular_probe_async(
            device,
            queue,
            &mut scene,
            &mut scene_view,
            &input,
            &settings,
            Vec3::ZERO,
            FACE_SIZE,
        )
        .await
        .map_err(|e| format!("capture after an abandoned one: {e}"))?;
    let SpecularProbeTexels::Rgba16Float(texels) = radiance.texels else {
        return Err("a capture returned texels other than RGBA16F".into());
    };
    let texel_count = texels.len() / 4;
    if texel_count < 6 * (FACE_SIZE * FACE_SIZE) as usize {
        return Err(format!("the capture holds only {texel_count} texels"));
    }
    for (index, texel) in texels.chunks_exact(4).enumerate() {
        let rgb: [f32; 3] =
            std::array::from_fn(|c| sgl_3d::diagnostics::half(&texel[c].to_le_bytes()));
        if rgb != ENCLOSURE_EMISSION {
            return Err(format!(
                "texel {index} of {texel_count} holds {rgb:?}, not the enclosure's emission \
                 {ENCLOSURE_EMISSION:?}"
            ));
        }
    }
    Ok(format!(
        "{texel_count} texels at {FACE_SIZE} a face equal the enclosure's emission"
    ))
}

/// What one configuration rendered.
struct Rendered {
    pixels: Vec<u8>,
    antialiasing: Antialiasing,
    fsr_error: Option<String>,
    volume_paths: bool,
    timed_frames: usize,
    /// The compile jobs run before the first frame, where it was compiled
    /// ahead.
    compiled_jobs: Option<usize>,
}

/// Whether a configuration's first frame creates its programs, or
/// `Renderer::compile` readied them before it.
#[derive(Clone, Copy, PartialEq)]
enum Programs {
    Ordinary,
    Compiled,
}

/// Renders `FRAMES` frames under `settings` with a new renderer, inside
/// error scopes, and reports what ran and the measured luma.
#[allow(clippy::too_many_arguments)]
async fn configuration(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    content: Content,
    timing: &mut Option<GpuTiming>,
    settings: &Settings,
    atmosphere: bool,
    fsr_requested: bool,
    programs: Programs,
) -> Result<String, String> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let rendered = render(
        device, queue, scene, content, timing, settings, atmosphere, programs,
    )
    .await;
    let errors = [
        ("internal", internal.pop()),
        ("out-of-memory", memory.pop()),
        ("validation", validation.pop()),
    ];
    for (kind, error) in errors {
        if let Some(error) = error.await {
            return Err(format!("{kind} error: {error}"));
        }
    }
    let rendered = rendered?;
    let camera = camera();
    let lit = luma(&rendered.pixels, pixel(&camera, LIT));
    let shadowed = luma(&rendered.pixels, pixel(&camera, SHADOWED));
    // Luma is read from bytes, so it is never NaN.
    if lit <= 2. * shadowed + 10. {
        return Err(format!(
            "the sunlit ground (luma {lit:.1}) is not clearly brighter than the shadowed ground ({shadowed:.1})"
        ));
    }
    // FSR runs on a device requested with its features, and otherwise
    // reports why not: a fallback there, or a silent one anywhere, fails.
    let chosen = settings.antialiasing.resolve(settings.preset);
    if chosen == Antialiasing::Fsr3
        && ((rendered.antialiasing == chosen) == rendered.fsr_error.is_some()
            || (fsr_requested && rendered.antialiasing != chosen))
    {
        return Err(format!(
            "FSR chosen{}: {:?} in effect with reason {:?}",
            if fsr_requested {
                " on a device with its features"
            } else {
                ""
            },
            rendered.antialiasing,
            rendered.fsr_error
        ));
    }
    let mut report = format!(
        "antialiasing {:?}, volume paths {}, lit luma {lit:.1}, shadowed {shadowed:.1}",
        rendered.antialiasing,
        if rendered.volume_paths { "on" } else { "off" }
    );
    if let Some(reason) = rendered.fsr_error {
        let _ = write!(report, ", FSR off: {reason}");
    }
    if timing.is_some() {
        let _ = write!(report, ", {} timed frames read", rendered.timed_frames);
    }
    // The scene draws geometry, whose pipelines are compile jobs.
    match rendered.compiled_jobs {
        Some(0) => return Err("compiling ahead ran no job".into()),
        Some(jobs) => {
            let _ = write!(report, ", {jobs} compile jobs run ahead");
        }
        None => {}
    }
    Ok(report)
}

/// Resolves at the page's next animation frame, letting the browser run
/// what it has queued meanwhile.
async fn next_frame() -> Result<(), String> {
    let window = web_sys::window().ok_or("no window")?;
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        let _ = window.request_animation_frame(&resolve);
    });
    wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map(|_| ())
        .map_err(|error| format!("requestAnimationFrame: {error:?}"))
}

/// The page's count of `GPUDevice`'s pipeline creation calls so far,
/// synchronous then asynchronous (`createRenderPipelineAsync`,
/// `createComputePipelineAsync`), counted by wrapping the browser's own
/// methods the first time it is asked.
fn creation_calls() -> Result<[f64; 2], String> {
    let calls = js_sys::Function::new_no_args(
        "if (!globalThis.__sglCreations) {
           const calls = globalThis.__sglCreations = [0, 0];
           const device = GPUDevice.prototype;
           for (const [name, kind] of [['createRenderPipeline', 0], ['createComputePipeline', 0],
               ['createRenderPipelineAsync', 1], ['createComputePipelineAsync', 1]]) {
             const create = device[name];
             device[name] = function (...args) { calls[kind] += 1; return create.apply(this, args); };
           }
         }
         return globalThis.__sglCreations;",
    )
    .call0(&wasm_bindgen::JsValue::NULL)
    .map_err(|error| format!("counting creation calls: {error:?}"))?;
    let calls = js_sys::Array::from(&calls);
    Ok([0, 1].map(|kind| calls.get(kind).as_f64().unwrap_or(f64::NAN)))
}

/// How long a compile may stay pending before a check fails, in ms.
const COMPILE_TIMEOUT: f64 = 30_000.;

/// Calls `compile` until it reports ready, running every job as it comes and
/// letting the page run between calls: in the browser a job's creation
/// resolves after `run` returns. A failed job fails it. Returns the jobs run
/// and the time taken, in ms.
async fn until_ready(
    mut compile: impl FnMut() -> sgl_3d::Compilation,
) -> Result<(usize, f64), String> {
    let started = js_sys::Date::now();
    let mut jobs = 0;
    loop {
        let compilation = compile();
        if let Some(error) = compilation.errors.first() {
            return Err(format!("compile job: {error}"));
        }
        if compilation.ready() {
            return Ok((jobs, js_sys::Date::now() - started));
        }
        if js_sys::Date::now() - started > COMPILE_TIMEOUT {
            return Err(format!(
                "{} programs still pending after {COMPILE_TIMEOUT} ms",
                compilation.pending
            ));
        }
        jobs += compilation.jobs.len();
        compilation
            .jobs
            .into_iter()
            .for_each(sgl_3d::CompileJob::run);
        next_frame().await?;
    }
}

/// The world under the shadowed sun, with its own scene, renderer and view
/// (`compiled_ahead`), so each level draws its first frame from nothing.
/// Boxed, so the three a check holds do not grow its future past the stack
/// a debug build moves that through.
struct CompileLevel {
    scene: Scene,
    renderer: Renderer,
    view: View,
    output: wgpu::Texture,
    input: FrameInput,
    settings: Settings,
}

impl CompileLevel {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Box<Self>, String> {
        let mut scene = Scene::new(device, queue);
        let ids = scene
            .add_asset(device, queue, world())
            .map_err(|e| format!("add_asset: {e}"))?;
        let model = ids.model;
        let field = scene
            .add_water_field(Default::default(), &[])
            .map_err(|e| e.to_string())?;
        scene
            .advance_water(
                field,
                0.01,
                &[sgl_3d::WaterImpulse {
                    center: [15., 16.],
                    radius: 1.,
                    height: 0.25,
                }],
            )
            .map_err(|e| e.to_string())?;
        scene
            .set_water_caustics(Some(sgl_3d::WaterCaustics::new(
                field,
                ids.materials[0],
                Vec3::new(-16., 2., -16.),
                32.,
                [0.5, 2.5],
            )))
            .map_err(|e| e.to_string())?;
        scene
            .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
            .map_err(|e| format!("add_instance: {e}"))?;
        // Exercise indirect particle dispatch and glow on WebGPU both
        // with and without ahead-of-time pipeline jobs.
        let mut sparks = sgl_3d::ParticlePool::new(8, [Vec3::splat(-5.), Vec3::splat(5.)]);
        let sheet = scene
            .add_sprite_image(
                device,
                queue,
                &Image::Rgba8(image::RgbaImage::from_pixel(2, 2, image::Rgba([255; 4]))),
            )
            .map_err(|e| e.to_string())?;
        let batch = scene
            .add_sprite_batch(&sgl_3d::sprite::SpriteBatch {
                facing: sgl_3d::sprite::SpriteFacing::Velocity {
                    stretch_seconds: 0.2,
                },
                soft_distance: 0.25,
                ..sgl_3d::sprite::SpriteBatch::new(sheet)
            })
            .map_err(|e| e.to_string())?;
        let streak = sgl_3d::sprite::Sprite {
            velocity: Vec3::X,
            ..sgl_3d::sprite::Sprite::new(Vec3::Y, sgl_3d::glam::Vec2::splat(0.1))
        };
        scene
            .set_sprites(device, queue, batch, &[streak])
            .map_err(|e| e.to_string())?;
        sparks.size = 0.3;
        sparks.image = Some(sheet);
        sparks.atlas = Some(sgl_3d::ParticleAtlas {
            columns: 2,
            rows: 2,
            mode: sgl_3d::ParticleAtlasMode::RandomCell,
        });
        sparks.rotation_jitter = 1.;
        sparks.angular_velocity = 2.;
        sparks.color_end = Some([1., 0., 0.]);
        let id = scene.add_particle_pool(sparks).map_err(|e| e.to_string())?;
        scene
            .step_particle_pool(
                id,
                0.1,
                &[sgl_3d::ParticleBurst {
                    count: 1,
                    position: Vec3::Y * 1.5,
                    velocity: Vec3::Y,
                    spread: 0.,
                }],
            )
            .map_err(|e| e.to_string())?;
        let settings = Settings {
            water_caustics: sgl_3d::settings::CausticsQuality::Low,
            ..Settings::default()
        };
        let renderer = Renderer::new(device);
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("compile level output"),
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = View::new(
            &renderer,
            device,
            queue,
            output.format(),
            SIZE,
            1.,
            &settings,
        )
        .map_err(|e| format!("View::new: {e}"))?;
        let mut input = FrameInput::new(camera());
        input.camera_cut = true;
        input.directional_lights[0] = Some(DirectionalLight {
            direction: SUN.normalize(),
            color: [1., 1., 1.],
            illuminance: 3.,
            shadow: Some(DirectionalShadow {
                distance: 20.,
                cascades: 2,
            }),
            ..Default::default()
        });
        Ok(Box::new(Self {
            scene,
            renderer,
            view,
            output,
            input,
            settings,
        }))
    }

    fn compile(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> sgl_3d::Compilation {
        self.view.resize(device, SIZE, 1., &self.settings);
        let target = self.output.create_view(&Default::default());
        self.renderer.compile(
            device,
            queue,
            &mut self.scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input: &self.input,
                settings: &self.settings,
                output: ViewOutput::Texture(&target),
                timing: None,
            }],
        )
    }

    /// Encodes and submits the first frame, then reads it back.
    async fn render(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
        self.view.resize(device, SIZE, 1., &self.settings);
        let target = self.output.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        self.renderer.render(
            device,
            queue,
            &mut encoder,
            &mut self.scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input: &self.input,
                settings: &self.settings,
                output: ViewOutput::Texture(&target),
                timing: None,
            }],
        );
        queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
        sgl_3d::diagnostics::read_async(device, queue, &self.output, 4).await
    }
}

// Compiling ahead in the browser (the architecture's Program compilation),
// where a job starts WebGPU's asynchronous creation and its slot settles
// when the browser resolves it. Plausible defects: a job's pipeline never
// reaches its slot, so `compile` never reports ready, or differs from the
// one a frame creates; a frame that meets a job still compiling waits,
// draws without it, or leaves it counted; its late result replaces the
// frame's, is reported, or releases the job a second time. The fixture:
// the world under the shadowed sun, drawn by three levels of their own:
// ordinarily; after compiling until ready, the page running between calls;
// and in the same task that started its jobs. Beside it, the browser's own
// count of its creation calls while the early level's jobs run: a job that
// fell back to synchronous creation calls `createRenderPipeline` or
// `createComputePipeline`. The oracle is equivalence
// with ordinary rendering on the same inputs, as the native compile tests'
// (`compiled_and_ordinary_frames_are_the_same`): the same bytes, and the
// contract's counts, `pending` 0 and no errors once the jobs settled. The
// early level's late results cannot be observed; its `compile` is called
// after twice the time the compiled level's jobs took to settle, for the
// same pipelines, and half a second at least.
async fn compiled_ahead(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    let ordinary = CompileLevel::new(device, queue)?
        .render(device, queue)
        .await;
    let mut compiled = CompileLevel::new(device, queue)?;
    let (jobs, settled) = until_ready(|| compiled.compile(device, queue))
        .await
        .map_err(|error| format!("compiled level: {error}"))?;
    if jobs == 0 {
        return Err("compiled level: compiling ran no job".into());
    }
    if compiled.render(device, queue).await != ordinary {
        return Err("the compiled level's first frame differs from the ordinary one".into());
    }

    let mut early = CompileLevel::new(device, queue)?;
    let compilation = early.compile(device, queue);
    let early_jobs = compilation.jobs.len();
    if early_jobs == 0 || compilation.pending != early_jobs || !compilation.errors.is_empty() {
        return Err(format!(
            "early level: {early_jobs} jobs, {} pending, errors {:?}",
            compilation.pending, compilation.errors
        ));
    }
    // The browser's own count of the creation calls the jobs make: every
    // pipeline asynchronous, none synchronous.
    let before = creation_calls()?;
    compilation
        .jobs
        .into_iter()
        .for_each(sgl_3d::CompileJob::run);
    let after = creation_calls()?;
    let (synchronous, asynchronous) = (after[0] - before[0], after[1] - before[1]);
    if synchronous != 0. || asynchronous < early_jobs as f64 {
        return Err(format!(
            "the early level's {early_jobs} jobs called the browser's synchronous creation \
             {synchronous} times and its asynchronous creation {asynchronous} times"
        ));
    }
    // Each job started the browser's asynchronous creation and returned: in
    // this task none has resolved, so every one is still pending. A job
    // that created synchronously would be finished, and not pending.
    let racing = early.compile(device, queue);
    if racing.pending != early_jobs || !racing.jobs.is_empty() {
        return Err(format!(
            "early level right after its jobs ran: {} of {early_jobs} pending and {} jobs \
             offered, where asynchronous creation leaves them all pending",
            racing.pending,
            racing.jobs.len()
        ));
    }
    // Encoded in this task: no job's creation has resolved yet.
    if early.render(device, queue).await != ordinary {
        return Err(
            "the first frame drawn while its jobs compiled differs from the ordinary one".into(),
        );
    }
    // The frame drew everything the jobs make, so once their late results
    // settle the level is ready without another job or a failure.
    let waiting = js_sys::Date::now();
    loop {
        let after = early.compile(device, queue);
        if !after.jobs.is_empty() || !after.errors.is_empty() {
            return Err(format!(
                "early level while its jobs settled: {} jobs offered, errors {:?}",
                after.jobs.len(),
                after.errors
            ));
        }
        if after.ready() {
            break;
        }
        if js_sys::Date::now() - waiting > COMPILE_TIMEOUT {
            return Err(format!(
                "early level: {} programs still pending after {COMPILE_TIMEOUT} ms",
                after.pending
            ));
        }
        next_frame().await?;
    }
    Ok(format!(
        "{jobs} jobs settled in {settled:.0} ms; the compiled first frame and one drawn while \
         {early_jobs} jobs compiled match the ordinary one's {} bytes",
        ordinary.len()
    ))
}

#[allow(clippy::too_many_arguments)]
async fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    content: Content,
    timing: &mut Option<GpuTiming>,
    settings: &Settings,
    atmosphere: bool,
    programs: Programs,
) -> Result<Rendered, String> {
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("smoke output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    let mut renderer = Renderer::new(device);
    let mut scene_view = View::new(
        &renderer,
        device,
        queue,
        output.format(),
        SIZE,
        1.,
        settings,
    )
    .map_err(|e| format!("View::new: {e}"))?;
    let mut frame = FrameInput::new(camera());
    frame.environment = sgl_3d::FrameEnvironment::Map(content.environment);
    frame.atmosphere = atmosphere;
    frame.directional_lights[0] = Some(DirectionalLight {
        direction: SUN.normalize(),
        color: [1., 1., 1.],
        illuminance: 3.,
        shadow: Some(DirectionalShadow {
            distance: 20.,
            cascades: 2,
        }),
        ..Default::default()
    });
    frame.hemisphere_light = HemisphereLight {
        sky_color: [0.2, 0.3, 0.5],
        ground_color: [0.05, 0.03, 0.02],
        intensity: 0.2,
    };
    if atmosphere {
        frame.mist = Mist {
            thin_color: [0.6, 0.65, 0.7],
            dense_color: [0.8, 0.85, 0.9],
            opacity: 0.5,
            height: 0.5,
            ..Default::default()
        };
        frame.fog = Fog {
            density: 0.02,
            height: 1.,
            height_falloff: 0.5,
            length: 30.,
            ..Fog::default()
        };
    }
    // Compiled ahead: the first frame's programs are readied by planning
    // passes, whose commands are dropped, and the jobs they return, run
    // here as a page runs them between animation frames.
    let mut compiled_jobs = None;
    if programs == Programs::Compiled {
        frame.camera_cut = true;
        let (jobs, _) = until_ready(|| {
            renderer.compile(
                device,
                queue,
                scene,
                &mut [ViewFrame {
                    view: &mut scene_view,
                    input: &frame,
                    settings,
                    output: ViewOutput::Texture(&view),
                    timing: None,
                }],
            )
        })
        .await?;
        compiled_jobs = Some(jobs);
    }
    let mut timed_frames = 0;
    for index in 0..FRAMES {
        if let Some(timing) = timing.as_mut() {
            timed_frames += timing.begin_frame(device, queue).count();
        }
        let phase = index as f32 / FRAMES as f32;
        scene
            .set_instance_deformation(
                queue,
                content.deforming,
                &[Mat4::from_rotation_y(phase)],
                &[phase],
            )
            .map_err(|e| format!("set_instance_deformation: {e}"))?;
        frame.camera_cut = index == 0;
        frame.elapsed_seconds = index as f64 / 60.;
        scene_view.resize(device, SIZE, 1., settings);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            device,
            queue,
            &mut encoder,
            scene,
            &mut [ViewFrame {
                view: &mut scene_view,
                input: &frame,
                settings,
                output: ViewOutput::Texture(&view),
                timing: timing.as_ref(),
            }],
        );
        queue.submit([encoder.finish()]);
        if let Some(timing) = timing.as_mut() {
            timing.submitted(queue);
        }
        renderer.finish_frame(scene);
    }
    Ok(Rendered {
        pixels: sgl_3d::diagnostics::read_async(device, queue, &output, 4).await,
        antialiasing: scene_view.antialiasing_in_effect(settings),
        fsr_error: scene_view.fsr_error().map(str::to_owned),
        volume_paths: renderer.volume_paths_in_effect(settings),
        timed_frames,
        compiled_jobs,
    })
}

// A game's HDR effect on the browser's WebGPU (the architecture's Frame,
// item 12), its pipeline compiled ahead as a job. Plausible defects there:
// the effect's program refused by the browser's WGSL compiler after naga
// accepted it, its depth binding rejected by Dawn, or its pass not
// reaching the picture. The fixture: two unlit panels of one radiance
// filling the view's halves, the left 2 m ahead and the right 10 m, under
// an effect that keeps exp(-0.15 d) of the light d metres along the ray.
// The oracle is the geometry: without the effect both halves show alike;
// with it the far half keeps at most exp(-0.15 × 8) = 0.3 of what the near
// one keeps, before a tone map that preserves order.
async fn hdr_effect(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    const WGSL: &str = "struct EffectParams { coefficient:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let n=effect_normal(ctx.uv);
 let mask=effect_mask(ctx.uv);
 let expected=select(0u,0x55u,ctx.uv.x>=0.5);
 let ok=select(0.,1.,mask==expected && n.z>0.9);
 return color*exp(-params.coefficient.xyz*ctx.distance*shader_input_0(0u).x*ok);
}";
    let mut scene = Scene::new(device, queue);
    // Start both panels at two metres. The far panel reaches ten
    // metres only if vertex texture reads work on the browser device.
    use wgpu::util::DeviceExt;
    let depth = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("panel displacement"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::default(),
        bytemuck::bytes_of(&8f32),
    );
    let depth = scene
        .add_shader_resource(sgl_3d::ShaderResource::Texture2d(depth))
        .map_err(|e| e.to_string())?;
    // A failed FFT or binding leaves the second panel at the near depth.
    let ocean = scene
        .add_ocean(Default::default())
        .map_err(|e| e.to_string())?;
    const SHIFT: &str = "struct ShaderParams {unused:vec4f}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var o=v;
 let sea=shader_vertex_1(ctx,vec3f(0.,-2.,-4.),0.);
 if abs(sea.displacement.y)>0.001 {
  o.position.z-=shader_vertex_0(ctx,vec2u()).x;
 }
 return o;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var o=s;
 o.base_color=vec4f(vec3f(shader_input_0(vec2u()).x/16.),1.);
 return o;
}";
    let mut far_panel = None;
    let shift = scene
        .add_shader(
            ShaderSource {
                label: "far panel".into(),
                wgsl: SHIFT.into(),
            }
            .with_resources([depth, ocean]),
        )
        .map_err(|e| e.to_string())?;
    for (center, half) in [
        (Vec3::new(-10., 0., -2.), 10.),
        (Vec3::new(50., 0., -2.), 50.),
    ] {
        let ids = scene
            .add_asset(
                device,
                queue,
                Asset {
                    meshes: vec![panel(center, Vec3::X * half, Vec3::Y * half, 0)],
                    // Unlit: its radiance is its base colour.
                    materials: vec![Material {
                        unlit: true,
                        double_sided: true,
                        ..material([0.5, 0.5, 0.5, 1.], 0., 1.)
                    }],
                    images: Vec::new(),
                    rig: Default::default(),
                    ignored: Vec::new(),
                    lights: Default::default(),
                    instanced: Vec::new(),
                },
            )
            .map_err(|e| format!("add_asset: {e}"))?;
        if center.x > 0. {
            let id = ids.materials[0];
            let mut material = scene.material(id).map_err(|e| e.to_string())?;
            far_panel = Some(id);
            material.shader = Some(MaterialShader {
                shader: shift,
                displacement_bound: 8.,
            });
            scene
                .set_material(queue, id, material)
                .map_err(|e| e.to_string())?;
        }
        let instance = scene
            .add_instance(
                device,
                queue,
                InstanceState::new(ids.model),
                Mobility::Static,
            )
            .map_err(|e| format!("add_instance: {e}"))?;
        if center.x > 0. {
            scene
                .set_instance_effect_mask(instance, 0x55)
                .map_err(|e| format!("set_instance_effect_mask: {e}"))?;
        }
    }
    // If the GPU field is unavailable or substituted with black, the
    // two panels stay equally bright and the attenuation oracle fails.
    // Drive the attenuation with the first crest of an otherwise
    // paused field. The browser must compile the producer as a job,
    // retain its result across renderers and map the same surface.
    let field = scene
        .add_water_field(Default::default(), &[])
        .map_err(|e| e.to_string())?;
    scene
        .advance_water(
            field,
            0.01,
            &[sgl_3d::WaterImpulse {
                center: [0.125, 0.125],
                radius: 0.5,
                height: 0.5,
            }],
        )
        .map_err(|e| e.to_string())?;
    let effect = scene
        .add_hdr_effect(
            ShaderSource {
                wgsl: WGSL.into(),
                label: "attenuation".into(),
            }
            .with_resources([field]),
        )
        .map_err(|e| format!("add_hdr_effect: {e}"))?;
    let coefficient = [0.3f32, 0.3, 0.3, 0.];
    let applied = scene
        .hdr_effect(
            effect,
            &coefficient
                .iter()
                .flat_map(|c| c.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| format!("hdr_effect: {e}"))?;
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("HDR effect fixture output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = output.create_view(&Default::default());
    let settings = Settings {
        ocean: sgl_3d::settings::OceanQuality::High,
        ..Default::default()
    };
    let mut lumas = Vec::new();
    let mut jobs = 0;
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for (effect, dive) in [(None, false), (Some(applied), false), (None, true)] {
        if dive {
            // Exercise the wet blend with a real fragment texture input.
            let id = far_panel.expect("fixture has a far panel");
            let mut panel_material = scene.material(id).map_err(|e| e.to_string())?;
            panel_material.alpha = sgl_3d::AlphaMode::Blend {
                receives_screen_space_reflections: false,
                keeps_specular: false,
            };
            scene
                .set_material(queue, id, panel_material)
                .map_err(|e| e.to_string())?;
            // The same white panels now straddle a waterline just above
            // the lower rays at near clip. Only the lower half darkens.
            let ids = scene
                .add_asset(
                    device,
                    queue,
                    Asset {
                        meshes: vec![panel(Vec3::ZERO, Vec3::X * 16., -Vec3::Z * 16., 0)],
                        materials: vec![Material {
                            alpha: sgl_3d::AlphaMode::Blend {
                                receives_screen_space_reflections: true,
                                keeps_specular: true,
                            },
                            ior: 1.,
                            transmission: 1.,
                            ..material([1.; 4], 0., 0.)
                        }],
                        images: Vec::new(),
                        rig: Default::default(),
                        ignored: Vec::new(),
                        lights: Default::default(),
                        instanced: Vec::new(),
                    },
                )
                .map_err(|e| e.to_string())?;
            scene
                .add_instance(
                    device,
                    queue,
                    InstanceState::new(ids.model),
                    Mobility::Static,
                )
                .map_err(|e| e.to_string())?;
            scene
                .set_water_medium(Some(sgl_3d::WaterMedium {
                    field_origin: None,
                    ocean: None,
                    surface: ids.materials[0],
                    bounds: [Vec3::splat(-16.), Vec3::new(16., 0., 16.)],
                    extinction: Vec3::splat(0.4),
                    in_scattering: Vec3::ZERO,
                    field: None,
                }))
                .map_err(|e| e.to_string())?;
        }
        let mut renderer = Renderer::new(device);
        let mut view = View::new(
            &renderer,
            device,
            queue,
            output.format(),
            SIZE,
            1.,
            &settings,
        )
        .map_err(|e| format!("View::new: {e}"))?;
        let mut input = FrameInput::new(Camera {
            eye: Vec3::ZERO,
            view: Mat4::IDENTITY,
            projection: sgl_3d::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, 0.1),
        });
        if dive {
            input.camera.eye.y = 0.01;
            input.camera.view = Mat4::from_translation(-input.camera.eye);
        }
        input.hdr_effect = effect;
        input.camera_cut = true;
        let (ran, _) = until_ready(|| {
            renderer.compile(
                device,
                queue,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(&target),
                    timing: None,
                }],
            )
        })
        .await?;
        if effect.is_some() {
            jobs += ran;
        }
        for index in 0..FRAMES {
            input.camera_cut = index == 0;
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                device,
                queue,
                &mut encoder,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(&target),
                    timing: None,
                }],
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
        }
        let pixels = sgl_3d::diagnostics::read_async(device, queue, &output, 4).await;
        if dive {
            let x = 3 * SIZE[0] / 4;
            let above = luma(&pixels, [x, SIZE[1] / 4]);
            let below = luma(&pixels, [x, 3 * SIZE[1] / 4]);
            if above < 20. || below >= above * 0.5 {
                return Err(format!("waterline far panel above {above}, below {below}"));
            }
            continue;
        }
        let row = SIZE[1] / 2;
        lumas.push([
            luma(&pixels, [SIZE[0] / 4, row]),
            luma(&pixels, [3 * SIZE[0] / 4, row]),
        ]);
    }
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("browser floaters"),
        size: 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let (send, receive) = futures_channel::oneshot::channel();
    let mut encoder = device.create_command_encoder(&Default::default());
    scene
        .sample_water(
            field,
            &[[0.125, 0.125], [0.375, 0.125]],
            &mut encoder,
            &readback,
            move |_, samples| {
                let _ = send.send(samples.map(|s| [s[0].height, s[1].height]));
            },
        )
        .map_err(|e| e.to_string())?;
    queue.submit([encoder.finish()]);
    let [crest, flank] = receive
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if (crest - 0.5).abs() > 1e-5 || (flank - 0.25).abs() > 1e-5 {
        return Err(format!(
            "water probes {crest}, {flank} missed the cosine crest"
        ));
    }
    if let Some(error) = validation.pop().await {
        return Err(format!("validation error: {error}"));
    }
    let [[near, far], [near_affected, far_affected]] = [lumas[0], lumas[1]];
    if (near - far).abs() > 2. || near < 20. {
        return Err(format!(
            "without the effect the panels show {near:.1} and {far:.1}, not one emission"
        ));
    }
    if far_affected >= 0.6 * near_affected || near_affected >= near {
        return Err(format!(
            "with the effect the near panel shows {near_affected:.1} and the far one {far_affected:.1}, of {near:.1}"
        ));
    }
    Ok(format!(
        "near luma {near_affected:.1}, far {far_affected:.1}, {near:.1} without; {jobs} compile jobs"
    ))
}

// An outline on the browser's WebGPU (the architecture's Frame, item 16),
// its programs compiled ahead as a job. Plausible defects there: its
// program or its R8Uint rows target refused by Dawn, the mask's depth
// read rejected, or its pass not reaching the picture. The fixture: under
// a camera at the origin looking down -Z, an unlit black panel 4 m ahead
// spanning x and y of +-1 and +-0.75 m, whose picture is pixels 84.1 to
// 171.9 across and 63.1 to 128.9 down of 256 by 192, and an unlit black
// occluder 3 m ahead from x = 0.2 m rightward, whose picture starts at
// pixel 139.7 and covers the frame's height, over a black backdrop; the
// panel is outlined 3 pixels wide, red in sight and green hidden. The
// oracle is that geometry: the pixel 3 to the left of the panel's left
// column is red, 3 to the right of its right column green, both whole;
// one 14 pixels out and one inside the panel stay black.
async fn outline(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    let mut scene = Scene::new(device, queue);
    let mut add = |mesh: CpuMesh| {
        let ids = scene.add_asset(
            device,
            queue,
            Asset {
                meshes: vec![mesh],
                materials: vec![Material {
                    unlit: true,
                    double_sided: true,
                    ..material([0., 0., 0., 1.], 0., 1.)
                }],
                images: Vec::new(),
                rig: Default::default(),
                ignored: Vec::new(),
                lights: Default::default(),
                instanced: Vec::new(),
            },
        )?;
        scene.add_instance(
            device,
            queue,
            InstanceState::new(ids.model),
            Mobility::Static,
        )
    };
    let panel_id = add(panel(Vec3::new(0., 0., -4.), Vec3::X, Vec3::Y * 0.75, 0))
        .map_err(|e| format!("panel: {e}"))?;
    add(panel(
        Vec3::new(1.6, 0., -3.),
        Vec3::X * 1.4,
        Vec3::Y * 3.,
        0,
    ))
    .map_err(|e| format!("occluder: {e}"))?;
    let selection = scene
        .add_selection(&[panel_id])
        .map_err(|e| format!("add_selection: {e}"))?;
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("outline fixture output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = output.create_view(&Default::default());
    let settings = Settings::default();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = Renderer::new(device);
    let mut view = View::new(
        &renderer,
        device,
        queue,
        output.format(),
        SIZE,
        1.,
        &settings,
    )
    .map_err(|e| format!("View::new: {e}"))?;
    let mut input = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: Mat4::IDENTITY,
        projection: sgl_3d::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, 0.1),
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.outline = Some(Outline {
        width: 3.,
        visible_color: [1., 0., 0., 1.],
        hidden_color: [0., 1., 0., 1.],
        ..Outline::new(selection)
    });
    let (jobs, _) = until_ready(|| {
        renderer.compile(
            device,
            queue,
            &mut scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(&target),
                timing: None,
            }],
        )
    })
    .await?;
    for index in 0..FRAMES {
        input.camera_cut = index == 0;
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            device,
            queue,
            &mut encoder,
            &mut scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(&target),
                timing: None,
            }],
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
    }
    let pixels = sgl_3d::diagnostics::read_async(device, queue, &output, 4).await;
    if let Some(error) = validation.pop().await {
        return Err(format!("validation error: {error}"));
    }
    let at = |x: u32, y: u32| {
        let index = ((y * SIZE[0] + x) * 4) as usize;
        [pixels[index], pixels[index + 1], pixels[index + 2]]
    };
    let row = SIZE[1] / 2;
    let checks = [
        ("left of the panel", at(81, row), [255, 0]),
        ("right of the panel, hidden", at(174, row), [0, 255]),
        ("beyond the width", at(70, row), [0, 0]),
        ("inside the panel", at(100, row), [0, 0]),
    ];
    for (name, [r, g, b], [want_r, want_g]) in checks {
        if r.abs_diff(want_r) > 3 || g.abs_diff(want_g) > 3 || b > 3 {
            return Err(format!(
                "{name}: ({r}, {g}, {b}), expected ({want_r}, {want_g}, 0)"
            ));
        }
    }
    Ok(format!(
        "red beside the panel, green beside its hidden part; {jobs} compile jobs"
    ))
}

/// Resolves once the GPU has run everything submitted so far, which lets
/// the page deliver a frame's timestamp readback.
async fn completed(queue: &wgpu::Queue) -> Result<(), String> {
    let (send, receive) = futures_channel::oneshot::channel();
    queue.on_submitted_work_done(move || {
        let _ = send.send(());
    });
    receive.await.map_err(|e| e.to_string())
}

/// An unlit black panel that emits `emission` times its emission map: a
/// white texel (image 0, `white`) until a render texture takes its place,
/// clamped at its edges by the map's sampler, which the picture is sampled
/// with.
fn emitter(emission: [f32; 3]) -> Material {
    Material {
        emissive: emission,
        emissive_texture: Some(MaterialTexture {
            sampler: Sampler {
                wrap: [TextureWrap::ClampToEdge; 2],
                ..Sampler::default()
            },
            ..MaterialTexture::new(0)
        }),
        unlit: true,
        double_sided: true,
        ..material([0., 0., 0., 1.], 0., 1.)
    }
}

// A screen that shows a second view's picture on the browser's WebGPU (the
// architecture's Frame, "Render textures"). Plausible defects there: Dawn
// refuses a render texture sampled by one view and drawn by another in one
// command buffer; the views render as listed, so the main view, listed
// first, shows the picture of the frame before. The fixture: a main view
// before a screen, and far along +X a feed view before a source that fills
// it, whose colour changes every frame; the screen shows the render
// texture the feed draws. The oracle is the frames' known colours: the
// strong channel at the screen's centre is this frame's. The report adds
// the frame's GPU time with the render texture and with the same two views
// drawing into separate textures, where the device has timestamp queries.
async fn monitor(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    const MAIN: [u32; 2] = [640, 360];
    const FEED: [u32; 2] = [256, 144];
    const WARM_UP: u64 = 8;
    const MEASURED: u64 = 24;
    let far = Vec3::new(100., 0., 0.);
    let mut scene = Scene::new(device, queue);
    let white = Image::Rgba8(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
    let asset = |mesh: CpuMesh, material: Material| Asset {
        meshes: vec![mesh],
        materials: vec![material],
        images: vec![white.clone()],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let add = |scene: &mut Scene, asset: Asset| -> Result<sgl_3d::MaterialId, String> {
        let ids = scene
            .add_asset(device, queue, asset)
            .map_err(|e| format!("add_asset: {e}"))?;
        scene
            .add_instance(
                device,
                queue,
                InstanceState::new(ids.model),
                Mobility::Static,
            )
            .map_err(|e| format!("add_instance: {e}"))?;
        Ok(ids.materials[0])
    };
    let screen = add(
        &mut scene,
        asset(
            panel(Vec3::new(0., 0., -4.), Vec3::X * 1.6, Vec3::Y * 0.9, 0),
            emitter([1.; 3]),
        ),
    )?;
    let source = add(
        &mut scene,
        asset(
            panel(far + Vec3::new(0., 0., -8.), Vec3::X * 12., Vec3::Y * 7., 0),
            emitter([0.; 3]),
        ),
    )?;
    let picture = scene
        .add_render_texture(device, RenderTexture::new(FEED))
        .map_err(|e| format!("add_render_texture: {e}"))?;
    let show = |scene: &mut Scene, shown: bool| -> Result<(), String> {
        let values = scene.material(screen).map_err(|e| e.to_string())?;
        scene
            .set_material(
                queue,
                screen,
                SurfaceMaterial {
                    emission_render_texture: shown.then_some(picture),
                    ..values
                },
            )
            .map_err(|e| format!("set_material: {e}"))
    };
    show(&mut scene, true)?;
    let target = |size: [u32; 2], format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("monitor fixture output"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let main_output = target(MAIN, wgpu::TextureFormat::Rgba8Unorm);
    let feed_output = target(FEED, RenderTexture::new(FEED).format());
    let [main_target, feed_target] =
        [&main_output, &feed_output].map(|texture| texture.create_view(&Default::default()));
    let settings = Settings::default();
    let mut renderer = Renderer::new(device);
    let view = |format, size| {
        View::new(&renderer, device, queue, format, size, 1., &settings)
            .map_err(|e| format!("View::new: {e}"))
    };
    let mut main_view = view(main_output.format(), MAIN)?;
    let mut feed_view = view(RenderTexture::new(FEED).format(), FEED)?;
    let input = |eye: Vec3, size: [u32; 2]| {
        FrameInput::new(Camera {
            eye,
            view: camera::rh::view::look_at_mat4(eye, eye - Vec3::Z, Vec3::Y),
            projection: sgl_3d::perspective(1., size[0] as f32 / size[1] as f32, 0.1),
        })
    };
    let [main_input, feed_input] = [input(Vec3::ZERO, MAIN), input(far, FEED)];
    let mut timing = GpuTiming::new(device, queue);
    // The frames rendered, and each measured frame's GPU time by whether
    // the feed drew the render texture.
    let mut frames = 0u64;
    let mut times: [Vec<f64>; 2] = Default::default();
    let colours = [[0.6, 0.02, 0.02], [0.02, 0.6, 0.02], [0.02, 0.02, 0.6]];
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for (separate, count) in [
        (false, WARM_UP + MEASURED),
        (true, WARM_UP + MEASURED),
        (false, 12),
    ] {
        show(&mut scene, !separate)?;
        let first = frames + WARM_UP;
        for index in 0..count {
            if let Some(timing) = timing.as_mut() {
                for timed in timing.begin_frame(device, queue) {
                    // `GpuTiming` counts frames from 1.
                    let frame = timed.frame - 1;
                    for (kind, start) in [(0, WARM_UP), (1, 2 * WARM_UP + MEASURED)] {
                        if (start..start + MEASURED).contains(&frame) {
                            times[kind].push(timed.total_ms);
                        }
                    }
                }
            }
            let colour = (frames % 3) as usize;
            let values = scene.material(source).map_err(|e| e.to_string())?;
            scene
                .set_material(
                    queue,
                    source,
                    SurfaceMaterial {
                        emission: colours[colour],
                        ..values
                    },
                )
                .map_err(|e| format!("set_material: {e}"))?;
            main_view.resize(device, MAIN, 1., &settings);
            feed_view.resize(device, FEED, 1., &settings);
            let mut encoder = device.create_command_encoder(&Default::default());
            // The main view is listed first, the primary; the renderer
            // draws the feed before it.
            renderer.render(
                device,
                queue,
                &mut encoder,
                &mut scene,
                &mut [
                    ViewFrame {
                        view: &mut main_view,
                        input: &main_input,
                        settings: &settings,
                        output: ViewOutput::Texture(&main_target),
                        timing: timing.as_ref(),
                    },
                    ViewFrame {
                        view: &mut feed_view,
                        input: &feed_input,
                        settings: &settings,
                        output: if separate {
                            ViewOutput::Texture(&feed_target)
                        } else {
                            ViewOutput::RenderTexture(picture)
                        },
                        timing: timing.as_ref(),
                    },
                ],
            );
            queue.submit([encoder.finish()]);
            if let Some(timing) = timing.as_mut() {
                timing.submitted(queue);
            }
            completed(queue).await?;
            renderer.finish_frame(&mut scene);
            frames += 1;
            // The first frames of the first arrangement: the screen holds
            // this frame's colour.
            if !separate && frames <= 3 && first == WARM_UP {
                let pixels = sgl_3d::diagnostics::read_async(device, queue, &main_output, 4).await;
                let at = ((MAIN[1] / 2 * MAIN[0] + MAIN[0] / 2) * 4) as usize;
                let texel = &pixels[at..at + 3];
                let strongest = (0..3).max_by_key(|&c| texel[c]).unwrap();
                let others = (0..3).filter(|&c| c != strongest).map(|c| texel[c]).max();
                if strongest != colour
                    || u16::from(texel[strongest]) < 2 * u16::from(others.unwrap())
                {
                    return Err(format!(
                        "frame {index}: the screen's centre holds {texel:?}, not this frame's colour {colour}"
                    ));
                }
            }
        }
    }
    if let Some(error) = validation.pop().await {
        return Err(format!("validation error: {error}"));
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied()
    };
    let [with, without] = times.each_mut().map(median);
    Ok(match (with, without) {
        (Some(with), Some(without)) => format!(
            "this frame's colour in 3 frames; GPU median {with:.3} ms with the render texture, {without:.3} ms with separate views ({MEASURED} frames each, main {}x{}, feed {}x{})",
            MAIN[0], MAIN[1], FEED[0], FEED[1]
        ),
        _ => "this frame's colour in 3 frames; no GPU timestamps".into(),
    })
}

// A live specular probe on the browser's WebGPU (the architecture's Frame,
// "Live probe refresh"). Plausible defects there: Dawn refuses the cube
// array sampled by a refresh's faces and written by its publication, or a
// copy between cube arrays; a probe in flight shows a face of its next
// cube. The fixture: a mirror before the camera, in a group the probe
// hides, and behind the camera a moving emitter that fills the mirror's
// reflection and changes colour before each refresh. Screen-space
// reflections miss it, so the mirror's centre shows the probe, through the
// camera's tile-culled probes. The oracle is the colours, by the mirror's
// strongest channel: nothing before the first publication; in every call
// of a refresh spread over calls, the colour of the last published cube;
// and the new colour some frames after each publication, once the frame's
// temporal filters have mostly taken it. The
// report adds the refresh passes' GPU time under each pace, where the
// device has timestamp queries.
async fn live_probe(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    use sgl_3d::{LiveSpecularProbe, ProbeRefresh, ProbeRefreshPace};
    const SIZE: [u32; 2] = [320, 180];
    const FACE_SIZE: u32 = 64;
    const MIRROR_GROUP: u32 = 1;
    /// Refreshes measured under each pace, after one that warms it up.
    const MEASURED: usize = 5;
    /// Frames after a publication before the mirror is read.
    const SETTLE: usize = 8;
    let mut scene = Scene::new(device, queue);
    let add = |scene: &mut Scene, mesh: CpuMesh, material: Material| {
        let asset = Asset {
            meshes: vec![mesh],
            materials: vec![material],
            images: Vec::new(),
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        };
        let ids = scene
            .add_asset(device, queue, asset)
            .map_err(|e| format!("add_asset: {e}"))?;
        scene
            .add_instance(
                device,
                queue,
                InstanceState::new(ids.model),
                Mobility::Moving,
            )
            .map_err(|e| format!("add_instance: {e}"))?;
        Ok::<_, String>(ids.materials[0])
    };
    add(
        &mut scene,
        panel(Vec3::new(0., 0., -4.), Vec3::X * 1.6, Vec3::Y * 0.9, 0),
        Material {
            double_sided: true,
            visibility_group: MIRROR_GROUP,
            ..material([1.; 4], 1., 0.)
        },
    )?;
    let source = add(
        &mut scene,
        panel(Vec3::new(0., 0., 8.), Vec3::X * 12., Vec3::Y * 7., 0),
        // An unlit black panel that emits the colour each refresh sets.
        Material {
            unlit: true,
            double_sided: true,
            ..material([0., 0., 0., 1.], 0., 1.)
        },
    )?;
    let center = Vec3::new(0., 0., -3.);
    let probe = scene
        .add_live_specular_probe(
            device,
            queue,
            LiveSpecularProbe {
                center,
                world_to_local: Mat4::from_translation(-center),
                influence: SpecularProbeBox {
                    min: Vec3::splat(-2.),
                    max: Vec3::splat(2.),
                },
                blend: Vec3::ZERO,
                proxy: None,
                face_size: FACE_SIZE,
                hidden_groups: MIRROR_GROUP,
            },
        )
        .map_err(|e| format!("add_live_specular_probe: {e}"))?;
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("live probe fixture output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = output.create_view(&Default::default());
    let settings = Settings::default();
    let mut renderer = Renderer::new(device);
    let mut view = View::new(
        &renderer,
        device,
        queue,
        output.format(),
        SIZE,
        1.,
        &settings,
    )
    .map_err(|e| format!("View::new: {e}"))?;
    let mut input = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: camera::rh::view::look_at_mat4(Vec3::ZERO, -Vec3::Z, Vec3::Y),
        projection: sgl_3d::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, 0.1),
    });
    // Frames, and so the probe's refreshes, show the mirror's group.
    input.visibility_mask = MIRROR_GROUP;
    let mut timing = GpuTiming::new(device, queue);
    let colours = [[0.6, 0.02, 0.02], [0.02, 0.6, 0.02], [0.02, 0.02, 0.6]];
    let paces = [
        ProbeRefreshPace::Whole,
        ProbeRefreshPace::FacesThenFilter,
        ProbeRefreshPace::FacePerCall,
    ];
    /// A rendered frame: its call, if it made one (its pace and whether it
    /// published), and its refresh passes' GPU time once its timestamps
    /// arrive.
    struct Frame {
        call: Option<(usize, bool)>,
        refresh_ms: Option<f64>,
    }
    let mut frames: Vec<Frame> = Vec::new();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    // The colour of the last published cube, and the frames since.
    let mut shown: Option<usize> = None;
    let mut settled = SETTLE;
    let mut round = 0;
    // One frame before any refresh; each pace's refreshes, each followed by
    // frames that let the picture settle; frames for the last timestamps.
    let mut plan: Vec<Option<usize>> = vec![None];
    for pace in 0..paces.len() {
        plan.extend(std::iter::repeat_n(Some(pace), MEASURED + 1));
    }
    plan.extend([None; 4]);
    for refresh in plan {
        // The source takes the next colour before each refresh.
        let mut pending = None;
        if refresh.is_some() {
            round += 1;
            let colour = round % 3;
            let values = scene.material(source).map_err(|e| e.to_string())?;
            scene
                .set_material(
                    queue,
                    source,
                    SurfaceMaterial {
                        emission: colours[colour],
                        ..values
                    },
                )
                .map_err(|e| format!("set_material: {e}"))?;
            pending = Some(colour);
        }
        let mut remaining = SETTLE;
        loop {
            if let Some(timing) = timing.as_mut() {
                for timed in timing.begin_frame(device, queue) {
                    // `GpuTiming` counts frames from 1.
                    if let Some(frame) = frames.get_mut(timed.frame as usize - 1) {
                        frame.refresh_ms = Some(
                            timed
                                .passes
                                .iter()
                                .filter(|group| group.name.starts_with("probe refresh"))
                                .map(|group| group.ms)
                                .sum(),
                        );
                    }
                }
            }
            view.resize(device, SIZE, 1., &settings);
            let mut call = None;
            if let (Some(pace), Some(colour)) = (refresh, pending) {
                // Between frames, with the frame's own input.
                let published = renderer
                    .refresh_specular_probe(
                        device,
                        queue,
                        &mut scene,
                        &mut view,
                        &input,
                        &settings,
                        timing.as_ref(),
                        probe,
                        paces[pace],
                    )
                    .map_err(|e| format!("refresh_specular_probe: {e}"))?
                    == ProbeRefresh::Published;
                call = Some((pace, published));
                if published {
                    shown = Some(colour);
                    settled = 0;
                    pending = None;
                }
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                device,
                queue,
                &mut encoder,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(&target),
                    timing: timing.as_ref(),
                }],
            );
            queue.submit([encoder.finish()]);
            if let Some(timing) = timing.as_mut() {
                timing.submitted(queue);
            }
            completed(queue).await?;
            renderer.finish_frame(&mut scene);
            frames.push(Frame {
                call,
                refresh_ms: None,
            });
            settled += 1;
            // The mirror's centre, once the frames since the last
            // publication have settled: nothing before the first cube,
            // then the colour of the last one published, whole, in the
            // calls of a refresh still in flight too.
            if settled > SETTLE {
                let pixels = sgl_3d::diagnostics::read_async(device, queue, &output, 4).await;
                let at = ((SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) * 4) as usize;
                let texel = &pixels[at..at + 3];
                let correct = match shown {
                    None => texel.iter().all(|&channel| channel < 16),
                    // Its channel leads the others by a quarter at least:
                    // the frame's temporal filters still hold some of the
                    // cube before.
                    Some(colour) => (0..3).all(|c| {
                        c == colour || 4 * u16::from(texel[colour]) >= 5 * u16::from(texel[c])
                    }),
                };
                if !correct {
                    return Err(format!(
                        "frame {}: the mirror's centre holds {texel:?}, not the published cube's colour {shown:?}",
                        frames.len()
                    ));
                }
            }
            if pending.is_none() {
                // A refresh is followed by frames that settle its picture.
                if refresh.is_none() || remaining == 0 {
                    break;
                }
                remaining -= 1;
            }
        }
    }
    if let Some(error) = validation.pop().await {
        return Err(format!("validation error: {error}"));
    }
    // Each pace's refreshes after its first: the calls of each, the time of
    // its refresh passes and of its costliest call.
    let mut detail = String::new();
    for (pace, name) in ["whole", "faces then filter", "face per call"]
        .iter()
        .enumerate()
    {
        let mut refreshes: Vec<(usize, f64, f64)> = Vec::new();
        let mut open = (0, 0., 0f64);
        let mut timed = true;
        for frame in &frames {
            let Some((_, published)) = frame.call.filter(|call| call.0 == pace) else {
                continue;
            };
            timed &= frame.refresh_ms.is_some();
            let ms = frame.refresh_ms.unwrap_or(0.);
            open = (open.0 + 1, open.1 + ms, open.2.max(ms));
            if published {
                refreshes.push(open);
                open = (0, 0., 0.);
            }
        }
        if refreshes.len() != MEASURED + 1 {
            return Err(format!(
                "{name}: {} refreshes published, not {}",
                refreshes.len(),
                MEASURED + 1
            ));
        }
        let median = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        };
        let measured = &refreshes[1..];
        let _ = write!(detail, "; {name}: {} calls", measured[0].0);
        if timed {
            let _ = write!(
                detail,
                ", GPU median {:.3} ms a refresh, {:.3} ms its costliest call",
                median(&mut measured.iter().map(|r| r.1).collect()),
                median(&mut measured.iter().map(|r| r.2).collect()),
            );
        }
    }
    Ok(format!(
        "the published cube's colour in {} frames, faces {FACE_SIZE}x{FACE_SIZE}{detail}{}",
        frames.len(),
        if timing.is_some() {
            ""
        } else {
            "; no GPU timestamps"
        }
    ))
}

// A mirror that shows what is behind the viewer on the browser's WebGPU
// (the architecture's Frame, "Planar reflections"). Plausible defects
// there: Dawn refuses the reflected view's composite or depth sampled by
// the viewer's reflections in the same command buffer; the reflected view
// renders after the view that shows it, so the mirror shows the frame
// before's picture. The fixture: a view before a mirror, and behind the
// viewer a source that fills the mirror, whose colour changes every frame.
// The oracle is the frames' known colours: the strong channel at the
// mirror's centre is this frame's. The report adds the frame's GPU time at
// `Half`, at `Full` and with the level `Off`, where the device has
// timestamp queries, and what the reflected view drew.
async fn mirror(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<String, String> {
    use sgl_3d::settings::PlanarReflections;
    const MAIN: [u32; 2] = [640, 360];
    const WARM_UP: u64 = 8;
    const MEASURED: u64 = 24;
    let mut scene = Scene::new(device, queue);
    let asset = |mesh: CpuMesh, material: Material| Asset {
        meshes: vec![mesh],
        materials: vec![material],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let add = |scene: &mut Scene, asset: Asset| -> Result<sgl_3d::MaterialId, String> {
        let ids = scene
            .add_asset(device, queue, asset)
            .map_err(|e| format!("add_asset: {e}"))?;
        scene
            .add_instance(
                device,
                queue,
                InstanceState::new(ids.model),
                Mobility::Static,
            )
            .map_err(|e| format!("add_instance: {e}"))?;
        Ok(ids.materials[0])
    };
    // A metal of roughness 0, 4 m ahead, facing the viewer.
    let centre = Vec3::new(0., 0., -4.);
    let glass = add(
        &mut scene,
        asset(
            panel(centre, Vec3::X * 1.6, Vec3::Y * 0.9, 0),
            material([1.; 4], 1., 0.),
        ),
    )?;
    let reflector = scene
        .add_planar_reflector(sgl_3d::PlanarReflector::new(centre, Vec3::Z))
        .map_err(|e| format!("add_planar_reflector: {e}"))?;
    let values = scene.material(glass).map_err(|e| e.to_string())?;
    scene
        .set_material(
            queue,
            glass,
            SurfaceMaterial {
                planar_reflector: Some(reflector),
                ..values
            },
        )
        .map_err(|e| format!("set_material: {e}"))?;
    // Behind the viewer, outside its frustum: an unlit panel of one
    // emitted colour.
    let source = add(
        &mut scene,
        asset(
            panel(Vec3::new(0., 0., 6.), Vec3::X * 12., Vec3::Y * 7., 0),
            Material {
                unlit: true,
                double_sided: true,
                ..material([0., 0., 0., 1.], 0., 1.)
            },
        ),
    )?;
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mirror fixture output"),
        size: wgpu::Extent3d {
            width: MAIN[0],
            height: MAIN[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = output.create_view(&Default::default());
    let mut settings = Settings::default();
    let mut renderer = Renderer::new(device);
    let mut view = View::new(
        &renderer,
        device,
        queue,
        output.format(),
        MAIN,
        1.,
        &settings,
    )
    .map_err(|e| format!("View::new: {e}"))?;
    let mut input = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: camera::rh::view::look_at_mat4(Vec3::ZERO, -Vec3::Z, Vec3::Y),
        projection: sgl_3d::perspective(1., MAIN[0] as f32 / MAIN[1] as f32, 0.1),
    });
    let mut timing = GpuTiming::new(device, queue);
    let mut frames = 0u64;
    // Each level, and `Half` in a thin absorbing fog, which the reflected
    // view takes from the mirror's plane on.
    let levels = [
        (PlanarReflections::Half, false),
        (PlanarReflections::Full, false),
        (PlanarReflections::Half, true),
        (PlanarReflections::Off, false),
        (PlanarReflections::Half, false),
    ];
    let mut times: [Vec<f64>; 4] = Default::default();
    let mut pictures = [String::new(), String::new()];
    let colours = [[0.6, 0.02, 0.02], [0.02, 0.6, 0.02], [0.02, 0.02, 0.6]];
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for (kind, (level, fog)) in levels.into_iter().enumerate() {
        settings.planar_reflections = level;
        input.atmosphere = fog;
        input.fog = sgl_3d::Fog {
            density: if fog { 0.03 } else { 0. },
            albedo: [0.; 3],
            ..sgl_3d::Fog::default()
        };
        // After the timed mirror runs, exercise the transmitting
        // receiver pipelines on WebGPU with the same off-camera source.
        let water = kind == 4;
        if water {
            settings.screen_space_reflections = sgl_3d::settings::ScreenSpaceReflections::Full;
            scene
                .set_material(
                    queue,
                    glass,
                    SurfaceMaterial {
                        planar_reflector: Some(reflector),
                        alpha: sgl_3d::AlphaMode::Blend {
                            receives_screen_space_reflections: true,
                            keeps_specular: true,
                        },
                        metallic: 0.,
                        roughness: 0.14,
                        transmission: 1.,
                        ior: 1.5,
                        ..values
                    },
                )
                .map_err(|e| e.to_string())?;
        }
        for index in 0..if water {
            3
        } else {
            WARM_UP + MEASURED + if kind == 3 { 12 } else { 0 }
        } {
            if let Some(timing) = timing.as_mut() {
                for timed in timing.begin_frame(device, queue) {
                    // `GpuTiming` counts frames from 1.
                    let frame = timed.frame - 1;
                    let (arrangement, within) = (
                        (frame / (WARM_UP + MEASURED)) as usize,
                        frame % (WARM_UP + MEASURED),
                    );
                    if arrangement < 4 && within >= WARM_UP {
                        times[arrangement].push(timed.total_ms);
                    }
                }
            }
            let colour = (frames % 3) as usize;
            let values = scene.material(source).map_err(|e| e.to_string())?;
            scene
                .set_material(
                    queue,
                    source,
                    SurfaceMaterial {
                        // Compensate for the dielectric's 4% normal reflectance.
                        emission: colours[colour].map(|v| if water { v * 25. } else { v }),
                        ..values
                    },
                )
                .map_err(|e| format!("set_material: {e}"))?;
            view.resize(device, MAIN, 1., &settings);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                device,
                queue,
                &mut encoder,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &input,
                    settings: &settings,
                    output: ViewOutput::Texture(&target),
                    timing: timing.as_ref(),
                }],
            );
            queue.submit([encoder.finish()]);
            if let Some(timing) = timing.as_mut() {
                timing.submitted(queue);
            }
            completed(queue).await?;
            renderer.finish_frame(&mut scene);
            frames += 1;
            let shown = view.planar_reflections(device);
            if (level == PlanarReflections::Off) != shown.is_empty() {
                return Err(format!(
                    "{level:?}, frame {index}: the view shows {} reflectors",
                    shown.len()
                ));
            }
            // The first frames of each level with a picture: the mirror
            // holds this frame's colour.
            if level != PlanarReflections::Off && index < 3 {
                let pixels = sgl_3d::diagnostics::read_async(device, queue, &output, 4).await;
                let at = ((MAIN[1] / 2 * MAIN[0] + MAIN[0] / 2) * 4) as usize;
                let texel = &pixels[at..at + 3];
                let strongest = (0..3).max_by_key(|&c| texel[c]).unwrap();
                let others = (0..3).filter(|&c| c != strongest).map(|c| texel[c]).max();
                if strongest != colour
                    || u16::from(texel[strongest]) < 2 * u16::from(others.unwrap())
                {
                    return Err(format!(
                        "{level:?}, frame {index}: the mirror's centre holds {texel:?}, not this frame's colour {colour}"
                    ));
                }
            }
            if let (Some(stats), Some(picture)) = (shown.first(), pictures.get_mut(kind)) {
                let drawn = stats.geometry.map_or(String::new(), |geometry| {
                    format!(
                        ", {} draws of {} triangles",
                        geometry.static_instances.0 + geometry.moving_instances.0,
                        geometry.static_instances.1 + geometry.moving_instances.1
                    )
                });
                *picture = format!("{}x{} picture{drawn}", stats.size[0], stats.size[1]);
            }
        }
    }
    if let Some(error) = validation.pop().await {
        return Err(format!("validation error: {error}"));
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied()
    };
    let [half, full, fogged, off] = times.each_mut().map(median);
    let [half_picture, full_picture] = pictures;
    Ok(match (half, full, fogged, off) {
        (Some(half), Some(full), Some(fogged), Some(off)) => format!(
            "this frame's colour in 3 frames on mirror, fogged mirror and water; GPU median {half:.3} ms at Half ({half_picture}), {full:.3} ms at Full ({full_picture}), {fogged:.3} ms at Half in fog, {off:.3} ms at Off ({MEASURED} frames each, view {}x{})",
            MAIN[0], MAIN[1]
        ),
        _ => format!(
            "this frame's colour in 3 frames on mirror and water; Half {half_picture}, Full {full_picture}; no GPU timestamps"
        ),
    })
}

// Exercise the public constructors on real browser WebGPU. Defects: float
// textures encoded as canvases, actual canvas transfer omitted, or changing
// Settings::tone_mapping not reaching the GPU. The oracle is independently
// evaluated upstream tone-map output plus the IEC sRGB transfer, observed
// after the game samples the float target into its presentation attachment.
async fn color_outputs(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    let size = [16, 16];
    let output = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("colour boundary fixture"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let float = output(wgpu::TextureFormat::Rgba16Float);
    let float_view = float.create_view(&Default::default());
    // Exercise a batch boundary, both running-mean parities and float readback.
    // The time average of 4t over [0,1] is 2, above the display range.
    {
        let mut session = sgl_3d::CaptureSession::new(
            device,
            queue,
            Scene::new(device, queue),
            float.format(),
            size,
            &Settings {
                preset: RenderPreset::Low,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let request = sgl_3d::CaptureRequest {
            shutter: Some(std::time::Duration::from_secs(1)),
            ..sgl_3d::CaptureRequest::still(3, 0., 8.try_into().unwrap())
        };
        // Drop a request at the real WebGPU pacing yield. Its outstanding
        // callback must not resume or contaminate the replacement shot.
        {
            let mut abandoned =
                std::pin::pin!(session.capture(request, &float_view, None, |_, _| {
                    let mut input = FrameInput::new(camera());
                    input.backdrop = Backdrop::Color([100.; 3]);
                    Ok::<_, String>(input)
                }));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            if std::future::Future::poll(abandoned.as_mut(), &mut cx).is_ready() {
                return Err("capture finished before the WebGPU batch yield".into());
            }
        }
        let frame = session
            .capture(request, &float_view, None, |_, sample| {
                let mut input = FrameInput::new(camera());
                input.backdrop = Backdrop::Color([4. * sample.seconds as f32, 0.5, 0.125]);
                Ok::<_, String>(input)
            })
            .await?;
        let hdr = frame.read_hdr_async().await.map_err(|e| e.to_string())?;
        if let Some(pixel) = hdr.rgb.iter().find(|p| **p != [2., 0.5, 0.125]) {
            return Err(format!("capture shutter mean {pixel:?}"));
        }
    }
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format: float.format(),
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: size[0],
        height: size[1],
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::Opaque,
        view_formats: vec![],
    };
    // These fixture capabilities describe the browser's sRGB Auto contract.
    // This exercises equivalent output configuration on WebGPU, not a DOM canvas.
    let capabilities = wgpu::SurfaceCapabilities {
        formats: vec![float.format()],
        format_capabilities: vec![wgpu::SurfaceFormatCapabilities {
            format: float.format(),
            color_spaces: wgpu::SurfaceColorSpaces::SRGB,
        }],
        present_modes: vec![wgpu::PresentMode::Fifo],
        alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
        usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
    };
    let mut settings = Settings {
        preset: RenderPreset::Low,
        antialiasing: Antialiasing::Off,
        ..Default::default()
    };
    let mut renderer = Renderer::new(device);
    let mut texture_view = View::new(
        &renderer,
        device,
        queue,
        float.format(),
        size,
        1.,
        &settings,
    )
    .map_err(|e| e.to_string())?;
    let mut surface_view = View::new_surface(
        &renderer,
        device,
        queue,
        &config,
        &capabilities,
        1.,
        &settings,
    )
    .map_err(|e| e.to_string())?;
    let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor { label:Some("game composition fixture"),source:wgpu::ShaderSource::Wgsl("
        @group(0) @binding(0) var source:texture_2d<f32>;
        @vertex fn vs(@builtin(vertex_index) id:u32)->@builtin(position) vec4<f32> {
          var p=vec2(-1.,-1.); if id==1u {p=vec2(3.,-1.);} if id==2u {p=vec2(-1.,3.);} return vec4(p,0.,1.);
        }
        @fragment fn fs(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32> {return textureLoad(source,vec2<i32>(p.xy),0);}
    ".into()) });
    let mut scene = Scene::new(device, queue);
    let mut frame = FrameInput::new(camera());
    // Original Three.js r185, Khronos 180b1a7 and Filament ef1a133 results
    // respectively for exact binary16 grey 0.1875 and linear unit red.
    for (mapper, expected) in [
        (
            sgl_3d::ToneMapping::default(),
            [[0.1475; 3], [0.88, 0.0155599, 0.0155599]],
        ),
        (
            sgl_3d::ToneMapping::AcesFilmic,
            [
                [0.2241933, 0.2241933, 0.2241910],
                [0.9573335, 0.0053237, 0.0071577],
            ],
        ),
        (
            sgl_3d::ToneMapping::Agx,
            [
                [0.221852, 0.221866, 0.221870],
                [0.716378, 0.107100, 0.067093],
            ],
        ),
    ] {
        settings.tone_mapping = mapper;
        for (patch, expected) in [[0.1875; 3], [1., 0., 0.]].into_iter().zip(expected) {
            frame.backdrop = sgl_3d::Backdrop::Color(patch);
            for (name, scene_view, format) in [
                (
                    "offscreen float",
                    &mut texture_view,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                ),
                (
                    "browser Auto float surface",
                    &mut surface_view,
                    wgpu::TextureFormat::Rgba8Unorm,
                ),
            ] {
                let sink = output(format);
                let sink_view = sink.create_view(&Default::default());
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("game composition fixture"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("game float input"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&float_view),
                    }],
                });
                scene_view.resize(device, size, 1., &settings);
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.render(
                    device,
                    queue,
                    &mut encoder,
                    &mut scene,
                    &mut [ViewFrame {
                        view: scene_view,
                        input: &frame,
                        settings: &settings,
                        output: ViewOutput::Texture(&float_view),
                        timing: None,
                    }],
                );
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("game float composition"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &sink_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.draw(0..3, 0..1);
                }
                queue.submit([encoder.finish()]);
                renderer.finish_frame(&mut scene);
                let pixels = sgl_3d::diagnostics::read_async(device, queue, &sink, 4).await;
                for pixel in pixels.chunks_exact(4) {
                    for channel in 0..3 {
                        let linear: f64 = expected[channel];
                        let encoded = if linear <= 0.0031308 {
                            12.92 * linear
                        } else {
                            1.055 * linear.powf(1. / 2.4) - 0.055
                        };
                        if (f64::from(pixel[channel]) - 255. * encoded).abs() > 2. {
                            return Err(format!(
                                "{name} {mapper:?} {patch:?}: channel {channel}, code {}, expected {}",
                                pixel[channel],
                                255. * encoded
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Exercise compressed material upload through the real public scene path,
/// comparing its unlit raster output against its known decoded RGBA8 map.
/// Both levels and companion are prepared by the caller, as offline assets are.
async fn compressed_materials(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<String, String> {
    use sgl_3d::asset::CompressedFormat;
    let mut detail = String::new();
    for format in [CompressedFormat::Etc2Rgba8, CompressedFormat::Astc4x4] {
        if !device
            .features()
            .contains(sgl_3d::graphics_device::compressed_image_feature(format))
        {
            let _ = write!(detail, "{format:?} unsupported; ");
            continue;
        }
        // ETC2 individual mode: table 0's +2 applied to RGB nibbles.
        // ASTC UNORM16 void extent: constant colour, no software decoder.
        let pixel = [36, 70, 104, 255];
        let block = |pixel: [u8; 4]| match format {
            CompressedFormat::Etc2Rgba8 => vec![
                255,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                ((pixel[0] - 2) / 17) * 17,
                ((pixel[1] - 2) / 17) * 17,
                ((pixel[2] - 2) / 17) * 17,
                0,
                0,
                0,
                0,
                0,
            ],
            CompressedFormat::Astc4x4 => {
                let mut block = vec![0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
                for byte in pixel {
                    block.extend_from_slice(&(u16::from(byte) * 257).to_le_bytes());
                }
                block
            }
            _ => unreachable!(),
        };
        let lower_pixel = [104, 36, 70, 255];
        let decoded = image::RgbaImage::from_pixel(4, 4, image::Rgba(pixel));
        let compressed = Image::Compressed(CompressedImage {
            format,
            width: 4,
            height: 4,
            levels: vec![block(pixel), block(lower_pixel), block(lower_pixel)],
            decoded_level_0: Some(decoded.clone()),
        });
        // High UV gradients force the last stored mip, whose RGB differs
        // from level 0. A regenerated/omitted chain cannot pass both cases.
        for (uv_scale, expected) in [(1., pixel), (128., lower_pixel)] {
            let mut outputs = Vec::new();
            let reference = image::RgbaImage::from_pixel(4, 4, image::Rgba(expected));
            for image in [compressed.clone(), Image::Rgba8(reference)] {
                let mut scene = Scene::new(device, queue);
                let mut mesh = panel(Vec3::ZERO, Vec3::X * 2., Vec3::Y * 2., 0);
                for vertex in &mut mesh.vertices {
                    vertex.uv = vertex.uv.map(|value| value * uv_scale);
                }
                let asset = Asset {
                    meshes: vec![mesh],
                    materials: vec![Material {
                        base_texture: Some(MaterialTexture::new(0)),
                        unlit: true,
                        double_sided: true,
                        ..Default::default()
                    }],
                    images: vec![image],
                    rig: Default::default(),
                    ignored: Vec::new(),
                    lights: Default::default(),
                    instanced: Vec::new(),
                };
                let ids = scene
                    .add_asset(device, queue, asset)
                    .map_err(|e| e.to_string())?;
                scene
                    .add_instance(
                        device,
                        queue,
                        InstanceState {
                            model: ids.model,
                            pose: Mat4::IDENTITY,
                            visible: true,
                            capture_visible: true,
                        },
                        Mobility::Static,
                    )
                    .map_err(|e| e.to_string())?;
                let size = [32, 32];
                let target = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("compressed material browser fixture"),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let settings = Settings {
                    preset: RenderPreset::Low,
                    antialiasing: Antialiasing::Off,
                    ..Default::default()
                };
                let mut renderer = Renderer::new(device);
                let mut scene_view = View::new(
                    &renderer,
                    device,
                    queue,
                    target.format(),
                    size,
                    1.,
                    &settings,
                )
                .map_err(|e| e.to_string())?;
                let eye = Vec3::new(0., 0., 3.);
                let frame = FrameInput::new(Camera {
                    eye,
                    view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
                    projection: sgl_3d::perspective(50f32.to_radians(), 1., 0.1),
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.render(
                    device,
                    queue,
                    &mut encoder,
                    &mut scene,
                    &mut [ViewFrame {
                        view: &mut scene_view,
                        input: &frame,
                        settings: &settings,
                        output: ViewOutput::Texture(&target.create_view(&Default::default())),
                        timing: None,
                    }],
                );
                queue.submit([encoder.finish()]);
                renderer.finish_frame(&mut scene);
                outputs.push(sgl_3d::diagnostics::read_async(device, queue, &target, 4).await);
            }
            let reference = &outputs[1];
            let center = (16 * 32 + 16) * 4;
            if reference[center..center + 3].iter().all(|&v| v < 4) {
                return Err(format!("{format:?}: reference panel did not render"));
            }
            if outputs[0]
                .iter()
                .zip(reference)
                .any(|(&a, &b)| a.abs_diff(b) > 2)
            {
                return Err(format!(
                    "{format:?}: compressed material differs from its known decoded map"
                ));
            }
        }
        let _ = write!(
            detail,
            "{format:?} stored mips and material sampling passed; "
        );
    }
    Ok(detail)
}

/// The browser's image decoding (`support/browser_images.rs`), on a
/// device of its own. The page calls it before `run`, so the `image`
/// crate's decodes it compares with run on a shallow stack, not under the
/// smoke test's futures.
#[wasm_bindgen]
pub async fn images() -> String {
    console_error_panic_hook::set_once();
    let checked = async {
        let adapter = sgl_webgpu::instance(&wgpu::InstanceDescriptor::new_without_display_handle())
            .request_adapter(&Default::default())
            .await
            .map_err(|e| format!("no WebGPU adapter: {e}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("SGL3D browser images"),
                required_features: sgl_3d::graphics_device::features(&adapter),
                required_limits: sgl_3d::graphics_device::limits(&adapter),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device: {e}"))?;
        let uncaptured = Arc::new(Mutex::new(Vec::<String>::new()));
        device.on_uncaptured_error(Arc::new({
            let uncaptured = uncaptured.clone();
            move |error| uncaptured.lock().unwrap().push(error.to_string())
        }));
        let detail = browser_images::check(&device, &queue).await?;
        let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
        if errors.is_empty() {
            Ok(detail)
        } else {
            Err(format!("uncaptured {errors:?}"))
        }
    };
    match checked.await {
        Ok(detail) => format!("ok browser image decode: {detail}\n"),
        Err(error) => format!("FAIL browser image decode: {error}\n"),
    }
}

#[wasm_bindgen]
pub async fn run() -> String {
    console_error_panic_hook::set_once();
    let mut report = String::new();
    // Run each device separately so FSR shader validation on the second
    // device doesn't sit under the first device's stack frame. Box the
    // device futures so wasm-bindgen doesn't copy their state onto the
    // debug stack. Each case still holds its scenes and views by value (#893).
    let result = match Box::pin(smoke(&mut report)).await {
        Ok(()) => Box::pin(core_set(&mut report)).await,
        Err(error) => Err(error),
    };
    if let Err(error) = result {
        let _ = writeln!(report, "FAIL setup: {error}");
    }
    // Each on a device of its own, requested through sgl-2d.
    let _ = match Box::pin(canvas_device_request()).await {
        Ok(detail) => writeln!(report, "ok 2D canvas device request: {detail}"),
        Err(error) => writeln!(report, "FAIL 2D canvas device request: {error}"),
    };
    let _ = match Box::pin(hud_over_view()).await {
        Ok(detail) => writeln!(report, "ok 2D HUD over the 3D view: {detail}"),
        Err(error) => writeln!(report, "FAIL 2D HUD over the 3D view: {error}"),
    };
    report
}

async fn lighting_routes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    report: &mut String,
) -> Result<(), String> {
    let mut renderer = Renderer::new(device);
    let mut config = lighting::settings();
    lighting::instrument(&mut config);
    for route in lighting::ROUTES {
        let mut stage =
            lighting::Stage::new(device, queue, &renderer, route, lighting::SIZE, config);
        let mut samples = Vec::new();
        for frame in 0..lighting::FRAMES {
            stage.draw(&mut renderer, frame, None);
            if lighting::checkpoint(route, frame) {
                samples.push(stage.measure(frame).await?);
            }
        }
        lighting::validate(route, &samples)?;
        let _ = writeln!(
            report,
            "ok lighting {route:?}, final receiver {:?}",
            samples.last().unwrap().rgb
        );
    }
    Ok(())
}

async fn smoke(report: &mut String) -> Result<(), String> {
    let adapter = sgl_webgpu::instance(&wgpu::InstanceDescriptor::new_without_display_handle())
        .request_adapter(&Default::default())
        .await
        .map_err(|e| format!("no WebGPU adapter: {e}"))?;
    let limits = adapter.limits();
    let _ = writeln!(
        report,
        "ok adapter: {:?}, {} sampled textures and {} storage buffers per stage, features {:?}",
        adapter.get_info(),
        limits.max_sampled_textures_per_shader_stage,
        limits.max_storage_buffers_per_shader_stage,
        adapter.features()
    );
    let fsr_requested = !sgl_3d::graphics_device::fsr_features(&adapter).is_empty();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("SGL3D browser smoke"),
            required_features: sgl_3d::graphics_device::features(&adapter)
                | sgl_3d::graphics_device::fsr_features(&adapter)
                | sgl_3d::graphics_device::texture_compression_features(&adapter)
                | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY),
            required_limits: sgl_3d::graphics_device::limits(&adapter),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("request_device: {e}"))?;
    // Which of the port's resource sets FSR runs on this device: the
    // lane asserts it, since a device that silently fell to the core set
    // would still pass every check below.
    let _ = writeln!(
        report,
        "ok FSR resource set: {:?}",
        sp_fidelity_wgpu::resource_set(device.features())
    );
    let uncaptured = Arc::new(Mutex::new(Vec::<String>::new()));
    device.on_uncaptured_error(Arc::new({
        let uncaptured = uncaptured.clone();
        move |error| uncaptured.lock().unwrap().push(error.to_string())
    }));
    color_outputs(&device, &queue).await?;
    let _ = writeln!(
        report,
        "ok float composition and canvas output configuration: all tone mappers"
    );
    let compressed = compressed_materials(&device, &queue).await?;
    let _ = writeln!(
        report,
        "ok browser compressed material formats: {compressed}"
    );

    let probe = probe_capture(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match probe {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(report, "FAIL specular probe capture: uncaptured {errors:?}");
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok specular probe capture: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL specular probe capture: {error}");
        }
    }
    let shown = monitor(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match shown {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(report, "FAIL render texture: uncaptured {errors:?}");
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok render texture: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL render texture: {error}");
        }
    }
    let affected = hdr_effect(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match affected {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(report, "FAIL HDR effect: uncaptured {errors:?}");
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok HDR effect: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL HDR effect: {error}");
        }
    }
    let outlined = outline(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match outlined {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(report, "FAIL outline: uncaptured {errors:?}");
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok outline: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL outline: {error}");
        }
    }
    let refreshed = live_probe(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match refreshed {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(report, "FAIL live specular probe: uncaptured {errors:?}");
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok live specular probe: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL live specular probe: {error}");
        }
    }
    let compiled = compiled_ahead(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match compiled {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(
                report,
                "FAIL asynchronous compile jobs: uncaptured {errors:?}"
            );
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok asynchronous compile jobs: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL asynchronous compile jobs: {error}");
        }
    }
    let mirrored = mirror(&device, &queue).await;
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    match mirrored {
        Ok(_) if !errors.is_empty() => {
            let _ = writeln!(report, "FAIL planar reflection: uncaptured {errors:?}");
        }
        Ok(detail) => {
            let _ = writeln!(report, "ok planar reflection: {detail}");
        }
        Err(error) => {
            let _ = writeln!(report, "FAIL planar reflection: {error}");
        }
    }
    Box::pin(lighting_routes(&device, &queue, report)).await?;
    let mut timing = GpuTiming::new(&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let content = add_content(&device, &queue, &mut scene)?;
    let high = Settings {
        antialiasing: Antialiasing::Taa,
        screen_space_reflections: ScreenSpaceReflections::Full,
        ambient_occlusion: AmbientOcclusionQuality::High,
        ..Settings::default()
    };
    let configurations = [
        // Contact shadows' compute pass and the lighting pass that takes
        // its mask, under the shadowed sun and the perspective camera, with
        // TAA turning their dither.
        (
            "high, Crystal SSR, TAA, contact shadows",
            Settings {
                contact_shadows: ContactShadows::Medium,
                ..high
            },
            false,
            Programs::Ordinary,
        ),
        // The same settings with the first frame's programs compiled
        // ahead (`Renderer::compile`): the planning passes' dropped
        // commands raise no WebGPU error, the jobs run, and the frames
        // pass the checks the ordinary configuration passes.
        (
            "high, Crystal SSR, TAA, contact shadows, compiled ahead",
            Settings {
                contact_shadows: ContactShadows::Medium,
                ..high
            },
            false,
            Programs::Compiled,
        ),
        (
            "high, Velvet and world-space reflections, fog, mist, depth of field, motion blur, heat",
            Settings {
                screen_space_reflections: ScreenSpaceReflections::Half,
                reflection_method: ReflectionMethod::Velvet,
                world_space_reflections: WorldSpaceReflections::Moving,
                depth_of_field: DepthOfField::High,
                motion_blur: MotionBlur::Full,
                heat_distortion: true,
                ..high
            },
            true,
            Programs::Ordinary,
        ),
        // FSR at Native AA, where it only antialiases, and at a quality
        // that upscales.
        (
            "FSR3 Native AA",
            Settings {
                antialiasing: Antialiasing::Fsr3,
                fsr_quality: FsrQuality::NativeAa,
                ..high
            },
            false,
            Programs::Ordinary,
        ),
        (
            "FSR3 Quality",
            Settings {
                antialiasing: Antialiasing::Preset,
                fsr_quality: FsrQuality::Quality,
                ..high
            },
            false,
            Programs::Ordinary,
        ),
        (
            "low, SMAA, low dynamic GI",
            Settings {
                preset: RenderPreset::Low,
                antialiasing: Antialiasing::Smaa,
                dynamic_gi: DynamicGiQuality::Low,
                ..Settings::default()
            },
            false,
            Programs::Ordinary,
        ),
    ];
    for (name, settings, atmosphere, programs) in configurations {
        let result = configuration(
            &device,
            &queue,
            &mut scene,
            content,
            &mut timing,
            &settings,
            atmosphere,
            fsr_requested,
            programs,
        )
        .await;
        let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
        match result {
            Ok(_) if !errors.is_empty() => {
                let _ = writeln!(report, "FAIL {name}: uncaptured {errors:?}");
            }
            Ok(detail) => {
                let _ = writeln!(report, "ok {name}: {detail}");
            }
            Err(error) => {
                let _ = writeln!(report, "FAIL {name}: {error}");
            }
        }
    }
    Ok(())
}

/// FSR on the port's core resource set, which a browser without
/// `texture-formats-tier2` runs: a second device, requested
/// with FSR's features less that one, renders FSR3 at Quality and
/// passes the same checks.
async fn core_set(report: &mut String) -> Result<(), String> {
    let adapter = sgl_webgpu::instance(&wgpu::InstanceDescriptor::new_without_display_handle())
        .request_adapter(&Default::default())
        .await
        .map_err(|e| format!("no second WebGPU adapter: {e}"))?;
    let fsr = sgl_3d::graphics_device::fsr_features(&adapter);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("SGL3D browser smoke, FSR's core set"),
            required_features: (sgl_3d::graphics_device::features(&adapter) | fsr)
                - wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            required_limits: wgpu::Limits {
                max_sampled_textures_per_shader_stage: 16,
                ..sgl_3d::graphics_device::limits(&adapter)
            },
            ..Default::default()
        })
        .await
        .map_err(|e| format!("request_device without tier2: {e}"))?;
    let _ = writeln!(
        report,
        "ok FSR resource set without tier2: {:?}",
        sp_fidelity_wgpu::resource_set(device.features())
    );
    let uncaptured = Arc::new(Mutex::new(Vec::<String>::new()));
    device.on_uncaptured_error(Arc::new({
        let uncaptured = uncaptured.clone();
        move |error| uncaptured.lock().unwrap().push(error.to_string())
    }));
    let detail = hdr_effect(&device, &queue).await?;
    let _ = writeln!(
        report,
        "ok waterline at {} sampled textures per stage: {detail}",
        device.limits().max_sampled_textures_per_shader_stage
    );
    let mut timing = None;
    let mut scene = Scene::new(&device, &queue);
    let content = add_content(&device, &queue, &mut scene)?;
    for (name, antialiasing) in [("FSR3 Quality, core set", Antialiasing::Fsr3)] {
        let settings = Settings {
            screen_space_reflections: ScreenSpaceReflections::Full,
            ambient_occlusion: AmbientOcclusionQuality::High,
            antialiasing,
            fsr_quality: FsrQuality::Quality,
            ..Settings::default()
        };
        let result = configuration(
            &device,
            &queue,
            &mut scene,
            content,
            &mut timing,
            &settings,
            false,
            !fsr.is_empty(),
            Programs::Ordinary,
        )
        .await;
        let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
        match result {
            Ok(_) if !errors.is_empty() => {
                let _ = writeln!(report, "FAIL {name}: uncaptured {errors:?}");
            }
            Ok(detail) => {
                let _ = writeln!(report, "ok {name}: {detail}");
            }
            Err(error) => {
                let _ = writeln!(report, "FAIL {name}: {error}");
            }
        }
    }
    Ok(())
}

/// sgl-2d's canvas device, requested by the game through the browser's
/// WebGPU (#925). A request for the adapter's 2D texture limit, above
/// wgpu's default, yields a device that reports it, which it does not if the
/// request is ignored. (A limit below the default cannot show this here:
/// WebGPU never grants a device less than its default limits.) A request
/// one above the adapter's limit is refused with `GpuError::NoDevice`, not
/// a panic or a hang.
async fn canvas_device_request() -> Result<String, String> {
    let default = wgpu::Limits::default().max_texture_dimension_2d;
    let mut requested = 0;
    let gpu = sgl_2d::canvas::Gpu::headless_with_async(|adapter| {
        requested = adapter.limits().max_texture_dimension_2d;
        wgpu::DeviceDescriptor {
            label: Some("sgl-2d canvas, the adapter's 2D texture limit"),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: requested,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }
    })
    .await
    .map_err(|e| format!("Gpu::headless_with_async: {e}"))?;
    if requested <= default {
        return Err(format!(
            "the adapter's 2D texture limit {requested} is not above the default {default}, \
             so a granted request looks like an ignored one"
        ));
    }
    let reported = gpu.device.limits().max_texture_dimension_2d;
    if reported != requested {
        return Err(format!(
            "requested max_texture_dimension_2d {requested}, the device reports {reported}"
        ));
    }
    // One above the adapter's own limit: refused for that, where `u32::MAX`
    // is refused as unrepresentable before the adapter is asked.
    let beyond = requested + 1;
    let refused = sgl_2d::canvas::Gpu::headless_with_async(|_| wgpu::DeviceDescriptor {
        label: Some("sgl-2d canvas, beyond the adapter"),
        required_limits: wgpu::Limits {
            max_texture_dimension_2d: beyond,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    })
    .await;
    match refused {
        Err(sgl_2d::canvas::GpuError::NoDevice(reason)) => Ok(format!(
            "max_texture_dimension_2d {reported} as requested (default {default}); {beyond} refused ({})",
            reason.lines().next().unwrap_or_default()
        )),
        Err(other) => Err(format!("{beyond} refused as {other}, not NoDevice")),
        Ok(_) => Err(format!(
            "a device with max_texture_dimension_2d {beyond}, above the adapter's {requested}, was granted"
        )),
    }
}

/// One device, requested through sgl-2d with SGL3D's limits and features
/// (#925), runs both renderers (#926): an SGL3D view renders into the
/// sgl-2d canvas target, then `render_screen` draws an opaque HUD rectangle
/// over it, and both are read back with `read_scene_async`. The oracle is
/// the HUD's geometry and colour: a fresh canvas reads back black, so the
/// view's picture reached it if it does not; afterwards every pixel inside
/// the rectangle is the HUD colour and every pixel outside it is byte for
/// byte what the view drew (fails if the screen pass clears, composites,
/// misplaces or skips the HUD).
async fn hud_over_view() -> Result<String, String> {
    use sgl_2d::canvas::{DrawList, Overlay, Rect, blit::SCENE_FORMAT};
    const CANVAS: [u32; 2] = [128, 72];
    /// Columns 40..72 and rows 20..40: over the panel's corner and the
    /// backdrop.
    const HUD: [u32; 4] = [40, 20, 32, 20];
    const HUD_COLOR: [u8; 4] = [0, 255, 0, 255];
    let gpu = sgl_2d::canvas::Gpu::headless_with_async(|adapter| wgpu::DeviceDescriptor {
        label: Some("sgl-2d canvas and SGL3D"),
        required_features: sgl_3d::graphics_device::features(adapter),
        required_limits: sgl_3d::graphics_device::limits(adapter),
        ..Default::default()
    })
    .await
    .map_err(|e| format!("Gpu::headless_with_async: {e}"))?;
    let (device, queue) = (&gpu.device, &gpu.queue);
    let uncaptured = Arc::new(Mutex::new(Vec::<String>::new()));
    device.on_uncaptured_error(Arc::new({
        let uncaptured = uncaptured.clone();
        move |error| uncaptured.lock().unwrap().push(error.to_string())
    }));
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    // A red clear, so a screen pass that clears or composites shows.
    let mut canvas = Box::new(sgl_2d::canvas::Renderer::headless(
        &gpu,
        CANVAS[0],
        CANVAS[1],
        [1., 0., 0.],
        sgl_2d::canvas::LightingSpace::Gamma,
    ));
    let mut scene = Box::new(Scene::new(device, queue));
    let ids = scene
        .add_asset(
            device,
            queue,
            Asset {
                meshes: vec![panel(Vec3::new(0., 0., -4.), Vec3::X, Vec3::Y * 0.75, 0)],
                materials: vec![Material {
                    unlit: true,
                    double_sided: true,
                    ..material([0.8, 0.3, 0.1, 1.], 0., 1.)
                }],
                images: Vec::new(),
                rig: Default::default(),
                ignored: Vec::new(),
                lights: Default::default(),
                instanced: Vec::new(),
            },
        )
        .map_err(|e| format!("add_asset: {e}"))?;
    scene
        .add_instance(
            device,
            queue,
            InstanceState::new(ids.model),
            Mobility::Static,
        )
        .map_err(|e| format!("add_instance: {e}"))?;
    let settings = Settings {
        preset: RenderPreset::Low,
        ..Settings::default()
    };
    let mut renderer = Box::new(Renderer::new(device));
    let mut view = Box::new(
        View::new(
            &renderer,
            device,
            queue,
            SCENE_FORMAT,
            CANVAS,
            1.,
            &settings,
        )
        .map_err(|e| format!("View::new: {e}"))?,
    );
    let mut input = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: Mat4::IDENTITY,
        projection: sgl_3d::perspective(1., CANVAS[0] as f32 / CANVAS[1] as f32, 0.1),
    });
    input.backdrop = Backdrop::Color([0.1, 0.2, 0.4]);
    input.camera_cut = true;
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        &mut scene,
        &mut [ViewFrame {
            view: &mut view,
            input: &input,
            settings: &settings,
            output: ViewOutput::Texture(canvas.scene_view()),
            timing: None,
        }],
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(&mut scene);
    let before = canvas
        .read_scene_async(&gpu)
        .await
        .map_err(|e| format!("read_scene_async before the HUD: {e}"))?;
    if before.chunks_exact(4).all(|px| px == [0, 0, 0, 255]) {
        return Err("the canvas is black after the SGL3D view rendered into it".into());
    }
    let mut assets = sgl_2d::assets::Assets::new();
    let white = canvas.white_texture(&gpu, &mut assets);
    let mut list = DrawList::new();
    Overlay {
        color: HUD_COLOR.map(|c| f32::from(c) / 255.),
        ..Overlay::new(white)
    }
    .fill_rect(
        &mut list.screen,
        Rect::new(HUD[0] as f32, HUD[1] as f32, HUD[2] as f32, HUD[3] as f32),
    );
    canvas.render_screen(&gpu, &mut list);
    let after = canvas
        .read_scene_async(&gpu)
        .await
        .map_err(|e| format!("read_scene_async after the HUD: {e}"))?;
    if let Some(error) = validation.pop().await {
        return Err(format!("validation error: {error}"));
    }
    let errors = std::mem::take(&mut *uncaptured.lock().unwrap());
    if !errors.is_empty() {
        return Err(format!("uncaptured {errors:?}"));
    }
    let (mut inside, mut outside) = (0, 0);
    for (index, (was, is)) in before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .enumerate()
    {
        let (x, y) = (index as u32 % CANVAS[0], index as u32 / CANVAS[0]);
        let in_hud =
            (HUD[0]..HUD[0] + HUD[2]).contains(&x) && (HUD[1]..HUD[1] + HUD[3]).contains(&y);
        let expected = if in_hud { &HUD_COLOR[..] } else { was };
        if is != expected {
            return Err(format!(
                "({x}, {y}) {} the HUD: {is:?}, expected {expected:?}",
                if in_hud { "inside" } else { "outside" }
            ));
        }
        if in_hud {
            inside += 1;
        } else {
            outside += 1;
        }
    }
    Ok(format!(
        "{inside} pixels the HUD colour, {outside} the view's picture unchanged"
    ))
}
