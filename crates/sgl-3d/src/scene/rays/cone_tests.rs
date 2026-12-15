//! A ray hit's texture level of detail from its ray's cone (surface_ray.wgsl,
//! ray_cone and ray_map_footprint; scene_rays.wgsl, scene_sample_texture):
//! the chains below level 0 the ray source holds, and the level a footprint
//! takes under each mipmap filter.
use super::tests::triangle;
use crate::Scene;
use crate::asset::{
    self, Asset, CompressedFormat, CompressedImage, Image, Material, MaterialTexture, Sampler,
    TextureFilter,
};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::Settings;
use crate::stages::mip_chains::MipChains;
use crate::test_support;
use crate::view::compile::Compiler;

/// The fissure map's side in texels and the share of its texels that are
/// fissures.
const FISSURE_SIDE: u32 = 256;
const FISSURES: f64 = 0.15;

/// A map of thin bright fissures on black: the `FISSURES` share of its
/// texels nearest the borders of a periodic Voronoi tiling of 24 cells
/// white (sRGB 255, linear 1), the rest black, so its linear mean, and its
/// mean as stored, is exactly that share. A fixed scatter of sites (a
/// linear congruential sequence) makes it the same on every run.
fn fissures() -> image::RgbaImage {
    let side = FISSURE_SIDE as usize;
    let mut state = 0x2545_f491_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let sites: Vec<[f64; 2]> = (0..24).map(|_| [next(), next()]).collect();
    let border: Vec<f64> = (0..side * side)
        .map(|at| {
            let p = [
                ((at % side) as f64 + 0.5) / side as f64,
                ((at / side) as f64 + 0.5) / side as f64,
            ];
            let mut nearest = [f64::INFINITY; 2];
            for site in &sites {
                for dy in [-1., 0., 1.] {
                    for dx in [-1., 0., 1.] {
                        let d =
                            ((p[0] - site[0] - dx).powi(2) + (p[1] - site[1] - dy).powi(2)).sqrt();
                        if d < nearest[0] {
                            nearest = [d, nearest[0]];
                        } else if d < nearest[1] {
                            nearest[1] = d;
                        }
                    }
                }
            }
            nearest[1] - nearest[0]
        })
        .collect();
    let mut sorted = border.clone();
    sorted.sort_by(f64::total_cmp);
    let threshold = sorted[(FISSURES * (side * side) as f64).round() as usize - 1];
    image::RgbaImage::from_fn(FISSURE_SIDE, FISSURE_SIDE, |x, y| {
        let code = if border[y as usize * side + x as usize] <= threshold {
            255
        } else {
            0
        };
        image::Rgba([code, code, code, 255])
    })
}

/// The sRGB transfer's decode of an 8-bit code.
fn srgb_linear(code: u8) -> f64 {
    let c = f64::from(code) / 255.;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// A cube whose material samples `image` as its base colour (sRGB) under
/// `sampler` and as its metallic-roughness data, both its uses.
fn textured_cube(image: image::RgbaImage, sampler: Sampler) -> Asset {
    let mut model = test_support::cube();
    model.materials[0].base = [1.; 4];
    model.materials[0].base_texture = Some(MaterialTexture {
        sampler,
        ..MaterialTexture::new(0)
    });
    model.materials[0].mr_texture = Some(MaterialTexture::new(0));
    model.images = vec![Image::Rgba8(image)];
    model
}

/// A scene of `model`, placed static, its decoded images' mip chains built
/// on the GPU and copied into the ray source, as a frame's first stage
/// builds them.
fn chained_scene(device: &wgpu::Device, queue: &wgpu::Queue, model: Asset) -> Scene {
    let mut scene = Scene::new(device, queue);
    test_support::add_static(device, queue, &mut scene, model);
    MipChains::default().build(
        &Compiler::new(device),
        (device, queue),
        scene.materials.chains(),
        &scene.rays,
        None,
    );
    scene
}

/// The levels below the first of the image record at `image_word` in the
/// ray source `words`: `[colour, data]`, each as RGBA8 levels, as its
/// header says they lie (scene_source.wgsl, `SCENE_IMAGE_*`).
fn ray_chains(words: &[u32], image_word: u32) -> [Vec<image::RgbaImage>; 2] {
    let header = &words[image_word as usize..][..6];
    let [width, height, format, levels, color, data] = header.try_into().unwrap();
    assert_eq!(format, 0, "an RGBA8 record");
    [color, data].map(|chain| {
        assert!(chain != 0, "the use has its chain");
        let mut at = (image_word + chain) as usize;
        (1..levels)
            .map(|level| {
                let [w, h] = [(width >> level).max(1), (height >> level).max(1)];
                let texels = &words[at..][..(w * h) as usize];
                at += (w * h) as usize;
                image::RgbaImage::from_raw(w, h, bytemuck::cast_slice(texels).to_vec()).unwrap()
            })
            .collect()
    })
}

// Plausible defects: a decoded image's colour chain averaged as stored
// codes, not in linear light, or its colour and data chains swapped,
// either of which shifts a binary map's mean at every level below the
// first; a level copied into the ray source at the wrong offset or with
// its rows misaligned (a level narrower than 64 texels copies row by
// row); the header naming no chain, so rays keep level 0 alone. The
// oracle is the fissure map's mean, exactly `FISSURES` by construction,
// which an area filter holds at every level: in linear light for the
// colour chain, within 1%, and as stored for the data chain, within a code,
// the rounding of its few texels' 8-bit codes at its last levels. A chain
// averaged in the other space is off by far more (a 2x2 block of one
// fissure texel averages to 0.25 in linear light, 0.05 as sRGB codes).
#[test]
fn a_decoded_image_s_ray_chains_keep_its_mean_at_every_level() {
    let Some((device, queue)) = test_support::device_without(wgpu::Features::TEXTURE_BINDING_ARRAY)
    else {
        return;
    };
    let scene = chained_scene(
        &device,
        &queue,
        textured_cube(fissures(), Sampler::default()),
    );
    let words = test_support::read_words(&device, &queue, scene.rays.source());
    let image_word = scene.materials.texture(0).ray.start;
    let [color, data] = ray_chains(&words, image_word);
    assert_eq!(color.len(), 8, "levels 1 to 8 of a 256-texel side");
    let stored = |code: u8| f64::from(code) / 255.;
    for (name, chain, decode, bound) in [
        (
            "colour",
            &color,
            srgb_linear as fn(u8) -> f64,
            0.01 * FISSURES,
        ),
        ("data", &data, stored, 1. / 255.),
    ] {
        for (index, level) in chain.iter().enumerate() {
            let mean = level.pixels().map(|p| decode(p.0[0])).sum::<f64>()
                / f64::from(level.width() * level.height());
            assert!(
                (mean - FISSURES).abs() < bound,
                "level {} of the {name} chain: mean {mean} for {FISSURES}",
                index + 1,
            );
        }
    }
}

// Plausible defects: the GPU-built levels copied into the ray source out of
// order, a level's rows packed at the texture's 256-byte row pitch, or an
// odd side's level sized differently from the texture's. The oracle is the
// CPU's area filter (`content::images::rgba8_levels`), which the mip chain
// stage's shader follows (stages/mip_chains.wgsl), on a noise image of
// sides that halve to odd sizes, within one code.
#[test]
fn a_decoded_image_s_ray_chains_are_the_area_filtered_levels() {
    let Some((device, queue)) = test_support::device_without(wgpu::Features::TEXTURE_BINDING_ARRAY)
    else {
        return;
    };
    let image = crate::content::images::noise(200, 120, 7);
    let scene = chained_scene(
        &device,
        &queue,
        textured_cube(image.clone(), Sampler::default()),
    );
    let words = test_support::read_words(&device, &queue, scene.rays.source());
    let rays = ray_chains(&words, scene.materials.texture(0).ray.start);
    for (chain, srgb) in rays.iter().zip([true, false]) {
        let expected = crate::content::images::rgba8_levels(&image, srgb);
        assert_eq!(chain.len(), expected.len() - 1);
        for (level, (ray, cpu)) in chain.iter().zip(&expected[1..]).enumerate() {
            assert_eq!(ray.dimensions(), cpu.dimensions(), "level {}", level + 1);
            let worst = ray
                .as_raw()
                .iter()
                .zip(cpu.as_raw())
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            assert!(
                worst <= 1,
                "level {} (srgb {srgb}) differs by {worst} codes",
                level + 1
            );
        }
    }
}

/// Each level's code, the red of a BC7 image whose levels are each one
/// colour, so a sample tells which levels it took and in what shares.
const LEVEL_CODES: [u8; 6] = [20, 60, 100, 140, 180, 220];
/// That image's side at level 0.
const LEVEL_SIDE: u32 = 32;

/// Samples each probe's material's base map at a footprint (scene_sample_map
/// with `srgb` false, which reads stored values).
const FOOTPRINTS: &str = r#"
struct Probe { material:u32, footprint:f32, uv:vec2<f32> }
@group(0) @binding(0) var<storage,read> probes:array<Probe>;
@group(0) @binding(1) var<storage,read_write> colors:array<vec4<f32>>;
@compute @workgroup_size(1) fn sample(@builtin(global_invocation_id) id:vec3<u32>) {
 let probe=probes[id.x];
 let m=scene_material(probe.material);
 colors[id.x]=scene_sample_map(m.values.map_samplers,m.textures[SCENE_TEXTURE_BASE],MATERIAL_SLOT_BASE,probe.uv,false,probe.footprint);
}
"#;

// Plausible defects: the level of detail taken from the footprint's side
// rather than its area, or from its texels with the wrong power; a level
// below the first read at another level's offset; a mipmap filter of none
// or nearest blending levels, or linear not blending them; the level of
// detail not clamped to the chain, reading past its last level; a sample
// at level of detail 0 or below, or with no footprint, minified. The image
// holds six stored BC7 levels of one colour each (`LEVEL_CODES`); the
// footprint is the share of the UV square that makes the level of detail
// exactly λ, 4^λ texels. The oracle is Vulkan's texel filtering (1.3,
// "Texel Filtering"): λ ≤ 0 magnifies level 0; none takes level 0; nearest
// takes level ceil(λ + 0.5) - 1; linear blends floor(λ) and the level below
// by λ's fraction, λ clamped to the last level.
#[test]
fn a_footprint_takes_the_level_each_mipmap_filter_gives() {
    let block =
        |code: u8| test_support::bc7_mode_6([[code >> 1, 0, 0, 127]; 2], [0; 2], [0; 16]).to_vec();
    let levels: Vec<Vec<u8>> = LEVEL_CODES
        .iter()
        .enumerate()
        .map(|(level, &code)| {
            let side = (LEVEL_SIDE >> level).max(1).div_ceil(4) as usize;
            block(code).repeat(side * side)
        })
        .collect();
    let image = Image::Compressed(CompressedImage {
        format: CompressedFormat::Bc7,
        decoded_level_0: None,
        width: LEVEL_SIDE,
        height: LEVEL_SIDE,
        levels,
    });
    let filters = [
        None,
        Some(TextureFilter::Nearest),
        Some(TextureFilter::Linear),
    ];
    let materials = filters
        .map(|mipmap_filter| Material {
            base_texture: Some(MaterialTexture {
                sampler: Sampler {
                    mipmap_filter,
                    ..Sampler::default()
                },
                ..MaterialTexture::new(0)
            }),
            ..Default::default()
        })
        .to_vec();
    let asset = Asset {
        meshes: vec![triangle(0., 0., false, 0)],
        materials,
        images: vec![image],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    };
    let lods = [-1., 0.25, 0.6, 1., 1.5, 2.75, 4.2, 5., 7.];
    let texels = f64::from(LEVEL_SIDE * LEVEL_SIDE);
    let mut probes: Vec<(usize, f32)> = (0..filters.len())
        .flat_map(|material| lods.map(|lod: f64| (material, (4f64.powf(lod) / texels) as f32)))
        .collect();
    probes.extend((0..filters.len()).map(|material| (material, 0.)));
    let Some(colors) = super::sampler_tests::run(
        &asset,
        &crate::shading::SCENE_RAYS,
        FOOTPRINTS,
        |fixture| {
            probes
                .iter()
                .flat_map(|&(material, footprint)| {
                    [
                        fixture.materials[0][material],
                        footprint.to_bits(),
                        0.3f32.to_bits(),
                        0.6f32.to_bits(),
                    ]
                })
                .collect()
        },
        probes.len(),
    ) else {
        return;
    };
    let code = |level: usize| f64::from(LEVEL_CODES[level]) / 255.;
    let last = (LEVEL_CODES.len() - 1) as f64;
    for (&(material, footprint), color) in probes.iter().zip(&colors) {
        let lod = if footprint > 0. {
            0.5 * (f64::from(footprint) * texels).log2()
        } else {
            0.
        };
        let expected = if lod <= 0. {
            code(0)
        } else {
            let lod = lod.min(last);
            match filters[material] {
                None => code(0),
                Some(TextureFilter::Nearest) => code(((lod + 0.5).ceil() - 1.) as usize),
                Some(TextureFilter::Linear) => {
                    let upper = lod.floor() as usize;
                    let lower = (upper + 1).min(LEVEL_CODES.len() - 1);
                    code(upper) + (code(lower) - code(upper)) * lod.fract()
                }
            }
        };
        assert!(
            (f64::from(color[0]) - expected).abs() < 1e-4,
            "mipmap filter {:?} at λ {lod}: {} for {expected}",
            filters[material],
            color[0]
        );
    }
}

/// The floor's side and its fissure map's repeats per metre: texels of
/// 5.2 mm, as the dynamic GI emitter scenario's floor has.
const FLOOR_HALF: f32 = 20.;
const REPEATS_PER_METRE: f32 = 0.75;
/// How far above the floor the rays start, and how many there are: a
/// probe's rays at High's 256 (`DynamicGiQuality`).
const HEIGHT: f32 = 8.;
const RAYS: usize = 256;

// Plausible defects: a probe ray's hit reading level 0 whatever its cone
// (a thin bright detail decides a ray's whole value, which the probe's
// irradiance then holds), or reading a chain level that lost or gained
// energy, or a ray with no cone not reading level 0 exactly as before cones
// existed. `RAYS` rays fall straight down from `HEIGHT` onto the fissure
// floor at scattered points, each with the cone of one of `RAYS` probe
// rays, sqrt(4π / RAYS). The oracles: the map's linear mean, `FISSURES`,
// which the coned rays' mean holds within 1% and from which each ray
// deviates by under 5% of it, where rays with no cone deviate by over 200%
// (a binary map's sqrt((1 - share) / share), 2.38); and a ray with no cone
// under a nearest magnification filter reads bit for bit level 0's texel
// at its UV (scene_texel).
#[test]
fn probe_rays_read_the_fissure_floor_at_their_cones_level_of_detail() {
    let Some((device, queue)) = test_support::device_without(wgpu::Features::TEXTURE_BINDING_ARRAY)
    else {
        return;
    };
    let sampler = Sampler {
        mag_filter: TextureFilter::Nearest,
        ..Sampler::default()
    };
    let mut model = textured_cube(fissures(), sampler);
    model.meshes[0].vertices = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .map(|(x, z)| {
            let [x, z]: [f32; 2] = [x * FLOOR_HALF, z * FLOOR_HALF];
            asset::Vertex {
                uv1: [0.; 2],
                tangent: [0.; 4],
                position: [x, 0., z],
                normal: [0., 1., 0.],
                uv: [x * REPEATS_PER_METRE, z * REPEATS_PER_METRE],
                color: [1.; 4],
            }
        })
        .to_vec();
    model.meshes[0].indices = vec![0, 2, 1, 0, 3, 2];
    let mut scene = chained_scene(&device, &queue, model);
    let settings = Settings::default();
    let mut renderer = TestRenderer::for_test(&device, &queue, [16, 16], &settings);
    let input = crate::FrameInput::new(crate::Camera {
        view: glam::Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: glam::Vec3::ZERO,
    });
    let spread = (4. * std::f32::consts::PI / RAYS as f32).sqrt();
    let observation = format!(
        r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 for (var i=0u;i<{RAYS}u;i++) {{
  let at=fract(vec2(f32(i)*.6180339887,f32(i)*.7548776662))*{span}-{half};
  let origin=vec3(at.x,{HEIGHT},at.y);
  let direction=vec3(0.,-1.,0.);
  let hit=scene_decode_hit(scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,100.)),SCENE_SIDES_AS_RASTER),origin,direction);
  let m=scene_material(hit.material_word);
  let coned=ray_base_color(hit,m,ray_cone(hit,-direction,{spread})).r;
  let bare=ray_base_color(hit,m,ray_cone(hit,-direction,0.)).r;
  let texel=scene_texel(m.textures[SCENE_TEXTURE_BASE],vec2<i32>(floor(hit.uv*{FISSURE_SIDE}.)),0u,true).r;
  output[i]=vec4(coned,bare,texel,select(0.,1.,hit.hit));
 }}
}}
"#,
        span = FLOOR_HALF,
        half = FLOOR_HALF * 0.5,
    );
    let rows = test_support::observe_ray_hits(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &observation,
        RAYS,
    );
    assert!(
        rows.iter().all(|row| row[3] == 1.),
        "every ray hits the floor"
    );
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row[1].to_bits(),
            row[2].to_bits(),
            "ray {index} with no cone: {} where level 0 holds {}",
            row[1],
            row[2]
        );
    }
    let deviation = |values: Vec<f64>| {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        (mean, variance.sqrt() / FISSURES)
    };
    let (coned_mean, coned) = deviation(rows.iter().map(|row| f64::from(row[0])).collect());
    let (_, bare) = deviation(rows.iter().map(|row| f64::from(row[1])).collect());
    assert!(
        (coned_mean / FISSURES - 1.).abs() < 0.01,
        "the coned rays' mean {coned_mean} for {FISSURES}"
    );
    assert!(
        coned < 0.05 && bare > 2.,
        "rays deviate by {coned} of the mean with their cones, {bare} without"
    );
}
