//! What of a material's maps a device of the Basic binding tier puts in
//! effect.
use crate::asset::Image;
use crate::{Scene, test_support};

/// The most sampled textures per shader stage of a device S3D-1 gives the
/// Basic binding tier.
const BASIC_SAMPLED_TEXTURES: u32 = 47;

// Plausible defects: a map the device does not bind keeps its ray-source
// texture word or its `maps` bit, so ray hits shade it where raster gives
// way to its factor (S3D-5); the Extended tier starts below 48; a bump map
// beside a normal map stays in effect, so the relief binding may take the
// wrong one; or packed occlusion, which Basic binds, is dropped with an
// occlusion map of its own, which it does not. The oracle is the same
// material added without that map on the same device: on a device of 47
// sampled textures a stage, the record of a material with the Extended
// tier's maps (anisotropy, clearcoat, clearcoat roughness and normal,
// iridescence and its thickness, transmission and volume thickness, sheen
// colour and roughness, diffuse transmission and its colour, an occlusion
// map in an image of its own, specular and specular colour) holds the
// words of the same material without them, and that of a material with a
// normal and a bump map the words of the material with the normal map
// alone; a material whose occlusion map is its metallic-roughness map
// holds other words than the same material without the occlusion map.
#[test]
fn a_basic_device_records_a_material_as_without_the_maps_it_drops() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let mut limits = crate::graphics_device::limits(&adapter);
    if limits.max_sampled_textures_per_shader_stage < BASIC_SAMPLED_TEXTURES {
        eprintln!(
            "skipping: the adapter binds fewer than {BASIC_SAMPLED_TEXTURES} sampled textures"
        );
        return;
    }
    limits.max_sampled_textures_per_shader_stage = BASIC_SAMPLED_TEXTURES;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: crate::graphics_device::features(&adapter),
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    let mut scene = Scene::new(&device, &queue);
    let images: Vec<_> = [
        [200, 90, 40, 255],
        [128, 128, 255, 255],
        [60; 4],
        [255, 128, 0, 255],
        [128, 0, 0, 255],
        [0, 128, 0, 255],
    ]
    .map(|texel| Image::Rgba8(image::RgbaImage::from_pixel(4, 4, image::Rgba(texel))))
    .into();
    let plain = crate::asset::Material {
        base_texture: Some(crate::asset::MaterialTexture::new(0)),
        anisotropy_strength: 0.5,
        bump_scale: 1.,
        transmission: 0.5,
        thickness: 0.1,
        ..test_support::cube().materials[0].clone()
    };
    let materials = [
        crate::asset::Material {
            anisotropy_texture: Some(crate::asset::MaterialTexture::new(3)),
            clearcoat_texture: Some(crate::asset::MaterialTexture::new(3)),
            coat_roughness_texture: Some(crate::asset::MaterialTexture::new(3)),
            coat_normal_texture: Some(crate::asset::MaterialTexture::new(1)),
            iridescence_texture: Some(crate::asset::MaterialTexture::new(3)),
            iridescence_thickness_texture: Some(crate::asset::MaterialTexture::new(3)),
            transmission_texture: Some(crate::asset::MaterialTexture::new(4)),
            thickness_texture: Some(crate::asset::MaterialTexture::new(5)),
            sheen_color_texture: Some(crate::asset::MaterialTexture::new(0)),
            sheen_roughness_texture: Some(crate::asset::MaterialTexture::new(3)),
            diffuse_transmission_texture: Some(crate::asset::MaterialTexture::new(3)),
            diffuse_transmission_color_texture: Some(crate::asset::MaterialTexture::new(0)),
            occlusion_texture: Some(crate::asset::MaterialTexture::new(4)),
            specular_texture: Some(crate::asset::MaterialTexture::new(3)),
            specular_color_texture: Some(crate::asset::MaterialTexture::new(0)),
            ..plain.clone()
        },
        plain.clone(),
        crate::asset::Material {
            normal_texture: Some(crate::asset::MaterialTexture::new(1)),
            bump_texture: Some(crate::asset::MaterialTexture::new(2)),
            ..plain.clone()
        },
        crate::asset::Material {
            normal_texture: Some(crate::asset::MaterialTexture::new(1)),
            ..plain.clone()
        },
        crate::asset::Material {
            mr_texture: Some(crate::asset::MaterialTexture::new(4)),
            occlusion_texture: Some(crate::asset::MaterialTexture::new(4)),
            ..plain.clone()
        },
        crate::asset::Material {
            mr_texture: Some(crate::asset::MaterialTexture::new(4)),
            ..plain
        },
    ];
    let ids = scene
        .add_materials(&device, &queue, &materials, &images)
        .unwrap();
    let words = test_support::storage_words(&device, &queue, scene.rays.source());
    let record = |index: usize| {
        let range = scene.materials.get(ids[index]).unwrap().record.clone();
        words[range.start as usize..range.end as usize].to_vec()
    };
    assert_eq!(record(0), record(1), "the Extended tier's maps on Basic");
    assert_eq!(record(2), record(3), "a bump map beside a normal map");
    assert_ne!(record(4), record(5), "packed occlusion on Basic");
}

// AR-14. A second material must not grow the original GPU allocations
// or the ray-source stride specified in Shared contracts, Material. Turning
// detail off before drawing also has to cancel its unbuilt mip chain.
#[test]
fn shader_modifiers_leave_the_ordinary_gpu_records_and_bindings_alone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    let plain = asset.materials[0].clone();
    test_support::add_detail(&mut asset);
    let ids = scene
        .add_materials(
            &device,
            &queue,
            &[plain, asset.materials.remove(0)],
            &asset.images,
        )
        .unwrap();
    for id in &ids {
        let m = scene.materials.get(*id).unwrap();
        assert_eq!(m.uniform_buffer().size(), 240);
        assert_eq!(m.record.len(), 233);
    }
    let original = scene.materials.get(ids[0]).unwrap().group.clone();
    assert!(!scene.materials.chains().is_empty());
    let mut edit = scene.material(ids[1]).unwrap();
    let enabled = edit;
    edit.micro_detail = None;
    scene.set_material(&queue, ids[1], edit).unwrap();
    assert!(scene.materials.chains().is_empty());
    assert!(
        scene
            .materials
            .get(ids[1])
            .unwrap()
            .bound
            .modifiers
            .is_none()
    );
    scene.set_material(&queue, ids[1], enabled).unwrap();
    assert!(!scene.materials.chains().is_empty());
    assert_eq!(scene.materials.get(ids[0]).unwrap().group, original);
    scene.remove_material(ids[1]).unwrap();
    assert!(scene.materials.chains().is_empty());
}

// A shared detail map has one upload and one pending mip chain even if
// the two materials arrive in separate batches. The inactive material
// keeps enough source data to recreate it after eviction.
#[test]
fn shader_detail_shares_one_texture_until_the_last_user_leaves() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    test_support::add_detail(&mut asset);
    let pair = [asset.materials[0].clone(), asset.materials[0].clone()];
    let ids = scene
        .add_materials(&device, &queue, &pair, &asset.images)
        .unwrap();
    let (a, b) = (ids[0], ids[1]);
    let texture = |scene: &Scene, id| {
        scene
            .materials
            .get(id)
            .unwrap()
            .bound
            .modifiers
            .as_ref()
            .unwrap()
            .detail
            .as_ref()
            .unwrap()
            .texture()
            .clone()
    };
    let original = texture(&scene, a);
    assert_eq!(texture(&scene, b), original);
    let enabled = scene.material(a).unwrap();
    let mut off = enabled;
    off.micro_detail = None;
    scene.set_material(&queue, a, off).unwrap();
    assert_eq!(
        scene.materials.chains().take().0,
        std::slice::from_ref(&original)
    );
    let survivor = texture(&scene, b);
    let Image::Rgba8(source) = &asset.images[0] else {
        unreachable!()
    };
    assert_eq!(
        &test_support::read(&device, &queue, &survivor, 4),
        source.as_raw()
    );
    scene.remove_material(b).unwrap();
    scene.set_material(&queue, a, enabled).unwrap();
    assert_ne!(texture(&scene, a), original);
    let c = scene
        .add_materials(&device, &queue, &asset.materials, &asset.images)
        .unwrap()[0];
    assert_eq!(texture(&scene, a), texture(&scene, c));
    scene.remove_material(a).unwrap();
    assert!(!scene.materials.chains().is_empty());
    scene.set_material(&queue, c, off).unwrap();
    assert!(scene.materials.chains().is_empty());
    scene.set_material(&queue, c, enabled).unwrap();
    assert!(!scene.materials.chains().is_empty());
}

#[test]
fn basic_shader_texture_and_detail_exceed_the_limit_in_either_order() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let mut scene = Scene::new(&device, &queue);
    let (input, _) = test_support::emission_field(&device, [1, 1], &mut scene);
    let shader = scene
        .add_shader(
            crate::ShaderSource {
                label: "one sampled texture".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex { return v; }
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.emission=shader_input_0(vec2u()).rgb;
 return out;
}"#
                .into(),
            }
            .with_resources([input]),
        )
        .unwrap();
    let mut asset = test_support::cube();
    test_support::add_detail(&mut asset);
    let detail = asset.materials[0].micro_detail.take();
    let id = scene
        .add_materials(&device, &queue, &asset.materials, &asset.images)
        .unwrap()[0];
    let plain = scene.material(id).unwrap();
    let mut shaded = plain;
    shaded.shader = Some(crate::MaterialShader {
        shader,
        displacement_bound: 0.,
    });
    let mut detailed = plain;
    detailed.micro_detail = detail;
    let both = crate::SurfaceMaterial {
        micro_detail: detail,
        ..shaded
    };
    for first in [shaded, detailed] {
        scene.set_material(&queue, id, first).unwrap();
        assert!(matches!(
            scene.set_material(&queue, id, both),
            Err(crate::SceneError::Shader(
                crate::shader::ShaderError::Limit {
                    resource: "sampled textures per stage",
                    required: 17,
                    limit: 16,
                }
            ))
        ));
        assert_eq!(scene.material(id).unwrap(), first);
        scene.set_material(&queue, id, plain).unwrap();
    }
}
