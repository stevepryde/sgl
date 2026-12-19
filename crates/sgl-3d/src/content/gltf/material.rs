//! glTF materials and the material extensions SGL3D supports.
use super::super::asset::{Material, MaterialTexture, Result};
use super::super::material::AlphaMode;
use super::Ignored;

mod diffuse_transmission;
mod sheen;
mod texture_info;
mod transmission;
use diffuse_transmission::read_diffuse_transmission;
use sheen::read_sheen;
use texture_info::{TRANSFORM, extension_texture};
use transmission::{read_dispersion, read_transmission, read_volume};

/// The properties every material extension object takes from glTF 2.0's
/// glTFProperty, beside its own (Khronos glTF
/// specification/2.0/schema/glTFProperty.schema.json).
const GLTF_PROPERTY_KEYS: [&str; 2] = ["extensions", "extras"];

/// glTF material `index`, adding what SGL3D leaves out of it to `ignored`.
pub(super) fn read_material(
    material: gltf::Material<'_>,
    document: &gltf::Document,
    index: usize,
    ignored: &mut Vec<Ignored>,
) -> Result<Material> {
    let name = material.name().unwrap_or("unnamed/default");
    // glTF 2.0 (3.9.5): alphaCutoff applies only in MASK mode, defaults to
    // 0.5 and must not be negative. BLEND's alpha is coverage, which fades
    // the specular too (Khronos glTF acfcbe65,
    // KHR_materials_transmission/README.md 58–61, 130), as Filament ef1a133's
    // gltfio loads it as `fade` (libs/gltfio/src/JitShaderProvider.cpp
    // 562–564).
    let alpha = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Blend => AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
        gltf::material::AlphaMode::Mask => {
            let cutoff = material.alpha_cutoff().unwrap_or(0.5);
            if !(cutoff.is_finite() && cutoff >= 0.) {
                return Err(format!(
                    "material {name}: alphaCutoff must be a finite nonnegative number"
                )
                .into());
            }
            AlphaMode::Mask { cutoff }
        }
    };
    let clearcoat = read_clearcoat(&material, document)?;
    let iridescence = read_iridescence(&material, document)?;
    let sheen = read_sheen(&material, document)?;
    let diffuse = read_diffuse_transmission(&material, document)?;
    let (anisotropy_strength, anisotropy_rotation, anisotropy_texture) =
        read_anisotropy(&material, document)?;
    let ior = read_ior(&material)?;
    let transmission = read_transmission(&material, document)?;
    let volume = read_volume(&material, document)?;
    let dispersion = read_dispersion(&material)?;
    let specular = read_specular(&material, document)?;
    let pbr = material.pbr_metallic_roughness();
    // A core textureInfo `what` as a map: its texture, the UV set it names
    // and its KHR_texture_transform.
    let texture_slot = |info: gltf::texture::Info<'_>, what: &str| -> Result<MaterialTexture> {
        texture_info::map(
            info.texture(),
            u64::from(info.tex_coord()),
            info.extension_value(TRANSFORM),
            &|message| format!("material {name}: {what} {message}"),
        )
    };
    let mr_texture = pbr
        .metallic_roughness_texture()
        .map(|info| texture_slot(info, "metallicRoughnessTexture"))
        .transpose()?;
    let occlusion = read_occlusion(&material, index, ignored)?;
    let normal_texture = material
        .normal_texture()
        .map(|info| {
            texture_info::map(
                info.texture(),
                u64::from(info.tex_coord()),
                info.extension_value(TRANSFORM),
                &|message| format!("material {name}: normalTexture {message}"),
            )
        })
        .transpose()?;
    let bump = material.extension_value("EXT_materials_bump");
    let bump_texture = bump
        .map(|bump| {
            extension_texture(bump, "bumpTexture", document, &|message| {
                format!("material {name}: bump {message}")
            })
        })
        .transpose()?
        .flatten();
    // The core factors the scene refuses (`validate_core`), which the gltf
    // crate does not check: base colour RGB and emission finite and
    // nonnegative (either may exceed glTF's 1 for HDR), base alpha in 0..1,
    // and KHR_materials_emissive_strength's emissiveStrength finite and
    // nonnegative.
    let nonnegative = |value: &f32| value.is_finite() && *value >= 0.;
    let base = pbr.base_color_factor();
    if !(base[..3].iter().all(nonnegative) && (0.0..=1.0).contains(&base[3])) {
        return Err(format!(
            "material {name}: baseColorFactor must have finite nonnegative RGB and an alpha in 0..1"
        )
        .into());
    }
    let strength = material.emissive_strength().unwrap_or(1.0);
    if !nonnegative(&strength) {
        return Err(format!(
            "material {name}: emissiveStrength must be a finite nonnegative number"
        )
        .into());
    }
    let emissive = material.emissive_factor();
    if !emissive.iter().all(nonnegative) {
        return Err(format!(
            "material {name}: emissiveFactor must be three finite nonnegative numbers"
        )
        .into());
    }
    let emissive = emissive.map(|value| value * strength);
    if !emissive.iter().all(nonnegative) {
        return Err(format!(
            "material {name}: emissiveFactor times emissiveStrength must be finite"
        )
        .into());
    }
    Ok(Material {
        name: name.to_owned(),
        visibility_group: 0,
        casts_directional_shadow: true,
        base,
        emissive,
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        ior,
        specular: specular.factor,
        specular_color: specular.color,
        specular_texture: specular.texture,
        specular_color_texture: specular.color_texture,
        clearcoat: clearcoat.factor,
        coat_roughness: clearcoat.roughness,
        clearcoat_texture: clearcoat.texture,
        coat_roughness_texture: clearcoat.roughness_texture,
        coat_normal_texture: clearcoat.normal_texture,
        coat_normal_scale: clearcoat.normal_scale,
        iridescence: iridescence.factor,
        iridescence_ior: iridescence.ior,
        iridescence_thickness: iridescence.thickness,
        iridescence_texture: iridescence.texture,
        iridescence_thickness_texture: iridescence.thickness_texture,
        sheen_color: sheen.color,
        sheen_roughness: sheen.roughness,
        sheen_color_texture: sheen.color_texture,
        sheen_roughness_texture: sheen.roughness_texture,
        diffuse_transmission: diffuse.factor,
        diffuse_transmission_color: diffuse.color,
        diffuse_transmission_texture: diffuse.texture,
        diffuse_transmission_color_texture: diffuse.color_texture,
        anisotropy_strength,
        anisotropy_rotation,
        anisotropy_texture,
        base_texture: pbr
            .base_color_texture()
            .map(|info| texture_slot(info, "baseColorTexture"))
            .transpose()?,
        mr_texture,
        occlusion_texture: occlusion.texture,
        occlusion_strength: occlusion.strength,
        emissive_texture: material
            .emissive_texture()
            .map(|info| texture_slot(info, "emissiveTexture"))
            .transpose()?,
        normal_texture,
        normal_scale: material.normal_texture().map_or(1.0, |t| t.scale()),
        normal_layers: None,
        detail_image: None,
        micro_detail: None,
        wetness: None,
        bump_texture,
        // Authority: EXT_materials_bump's schema (KhronosGroup/glTF#2339):
        // bumpFactor in 0..100, default 1.
        bump_scale: bump
            .map(|b| {
                scalar(b, "bumpFactor", 1.0, 0.0..=100.0, |message| {
                    format!("material {name}: bump {message}")
                })
            })
            .transpose()?
            .unwrap_or(1.0),
        transmission: transmission.factor,
        transmission_texture: transmission.texture,
        thickness: volume.thickness,
        thickness_texture: volume.thickness_texture,
        attenuation_distance: volume.attenuation_distance,
        attenuation_color: volume.attenuation_color,
        dispersion,
        double_sided: material.double_sided(),
        unlit: material.unlit(),
        toon: None,
        outline: None,
        // glTF has no such property: whether a light stands for a surface
        // is the game's.
        emits_into_gi: true,
        alpha,
    })
}

// Authority: Khronos glTF acfcbe65e40c53d6d3aa55a7299982bf2c01c75d,
// extensions/2.0/Khronos/KHR_materials_anisotropy/README.md and schema.
fn read_anisotropy(
    material: &gltf::Material<'_>,
    document: &gltf::Document,
) -> Result<(f32, f32, Option<MaterialTexture>)> {
    let Some(value) = material.extension_value("KHR_materials_anisotropy") else {
        return Ok((0.0, 0.0, None));
    };
    let name = material.name().unwrap_or("unnamed/default");
    let error = |message: &str| format!("material {name}: anisotropy {message}");
    let object = value
        .as_object()
        .ok_or_else(|| error("extension must be an object"))?;
    if material.unlit() {
        return Err(error("cannot be combined with KHR_materials_unlit").into());
    }
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "anisotropyStrength" | "anisotropyRotation" | "anisotropyTexture"
        ) && !GLTF_PROPERTY_KEYS.contains(&key.as_str())
        {
            return Err(error(&format!("unsupported property {key}")).into());
        }
    }
    let number = |key: &str, default: f64| -> Result<f64> {
        value.get(key).map_or(Ok(default), |number| {
            number
                .as_f64()
                .filter(|v| (*v as f32).is_finite())
                .ok_or_else(|| error(&format!("{key} must be a finite number")).into())
        })
    };
    let strength = number("anisotropyStrength", 0.0)?;
    if !(0.0..=1.0).contains(&strength) {
        return Err(error("anisotropyStrength must be in 0..1").into());
    }
    let rotation = number("anisotropyRotation", 0.0)?;
    let texture = extension_texture(value, "anisotropyTexture", document, &error)?;
    Ok((strength as f32, rotation as f32, texture))
}

/// A material's clearcoat layer (KHR_materials_clearcoat).
struct Clearcoat {
    factor: f32,
    roughness: f32,
    texture: Option<MaterialTexture>,
    roughness_texture: Option<MaterialTexture>,
    normal_texture: Option<MaterialTexture>,
    normal_scale: f32,
}

// Authority: Khronos glTF KHR_materials_clearcoat/README.md and schema:
// clearcoatFactor and clearcoatRoughnessFactor in 0..1, default 0; its
// three textureInfos, clearcoatNormalTexture's scale defaulting to 1.
fn read_clearcoat(material: &gltf::Material<'_>, document: &gltf::Document) -> Result<Clearcoat> {
    let mut clearcoat = Clearcoat {
        factor: 0.,
        roughness: 0.,
        texture: None,
        roughness_texture: None,
        normal_texture: None,
        normal_scale: 1.,
    };
    let Some(value) = material.extension_value("KHR_materials_clearcoat") else {
        return Ok(clearcoat);
    };
    let name = material.name().unwrap_or("unnamed/default");
    let error = |message: &str| format!("material {name}: clearcoat {message}");
    let object = value
        .as_object()
        .ok_or_else(|| error("extension must be an object"))?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "clearcoatFactor"
                | "clearcoatRoughnessFactor"
                | "clearcoatTexture"
                | "clearcoatRoughnessTexture"
                | "clearcoatNormalTexture"
        ) && !GLTF_PROPERTY_KEYS.contains(&key.as_str())
        {
            return Err(error(&format!("unsupported property {key}")).into());
        }
    }
    clearcoat.factor = scalar(value, "clearcoatFactor", 0.0, 0.0..=1.0, error)?;
    clearcoat.roughness = scalar(value, "clearcoatRoughnessFactor", 0.0, 0.0..=1.0, error)?;
    clearcoat.texture = extension_texture(value, "clearcoatTexture", document, &error)?;
    clearcoat.roughness_texture =
        extension_texture(value, "clearcoatRoughnessTexture", document, &error)?;
    clearcoat.normal_texture =
        extension_texture(value, "clearcoatNormalTexture", document, &error)?;
    if let Some(scale) = value
        .get("clearcoatNormalTexture")
        .and_then(|info| info.get("scale"))
    {
        clearcoat.normal_scale = scale
            .as_f64()
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| error("clearcoatNormalTexture.scale must be a finite number"))?;
    }
    Ok(clearcoat)
}

/// A material's thin film (KHR_materials_iridescence).
struct Iridescence {
    factor: f32,
    ior: f32,
    /// Its thinnest and thickest, in nanometres.
    thickness: [f32; 2],
    texture: Option<MaterialTexture>,
    thickness_texture: Option<MaterialTexture>,
}

// Authority: Khronos glTF KHR_materials_iridescence/README.md and schema:
// iridescenceFactor in 0..1, default 0; iridescenceIor at least 1, default
// 1.3; iridescenceThicknessMinimum and Maximum nonnegative nanometres,
// default 100 and 400; iridescenceTexture and iridescenceThicknessTexture.
fn read_iridescence(
    material: &gltf::Material<'_>,
    document: &gltf::Document,
) -> Result<Iridescence> {
    let mut iridescence = Iridescence {
        factor: 0.,
        ior: 1.3,
        thickness: [100., 400.],
        texture: None,
        thickness_texture: None,
    };
    let Some(value) = material.extension_value("KHR_materials_iridescence") else {
        return Ok(iridescence);
    };
    let name = material.name().unwrap_or("unnamed/default");
    let error = |message: &str| format!("material {name}: iridescence {message}");
    let object = value
        .as_object()
        .ok_or_else(|| error("extension must be an object"))?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "iridescenceFactor"
                | "iridescenceTexture"
                | "iridescenceIor"
                | "iridescenceThicknessMinimum"
                | "iridescenceThicknessMaximum"
                | "iridescenceThicknessTexture"
        ) && !GLTF_PROPERTY_KEYS.contains(&key.as_str())
        {
            return Err(error(&format!("unsupported property {key}")).into());
        }
    }
    let number = |key: &str, default: f32, least: f32| -> Result<f32> {
        value.get(key).map_or(Ok(default), |number| {
            number
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v >= least)
                .ok_or_else(|| {
                    error(&format!(
                        "{key} must be a finite number of at least {least}"
                    ))
                    .into()
                })
        })
    };
    iridescence.factor = number("iridescenceFactor", 0., 0.)?;
    if iridescence.factor > 1. {
        return Err(error("iridescenceFactor must be in 0..1").into());
    }
    iridescence.ior = number("iridescenceIor", 1.3, 1.)?;
    iridescence.thickness = [
        number("iridescenceThicknessMinimum", 100., 0.)?,
        number("iridescenceThicknessMaximum", 400., 0.)?,
    ];
    iridescence.texture = extension_texture(value, "iridescenceTexture", document, &error)?;
    iridescence.thickness_texture =
        extension_texture(value, "iridescenceThicknessTexture", document, &error)?;
    Ok(iridescence)
}

/// Property `key` of `value`, a number in `0..=1`; `default` where absent,
/// none where it is not such a number.
fn unit_factor(value: &serde_json::Value, key: &str, default: f32) -> Option<f32> {
    value.get(key).map_or(Some(default), |number| {
        number
            .as_f64()
            .map(|v| v as f32)
            .filter(|v| (0.0..=1.0).contains(v))
    })
}

/// `value` as a colour factor: three finite numbers from 0 to `most`.
fn color_factor(value: &serde_json::Value, most: f32) -> Option<[f32; 3]> {
    let channels = value.as_array().filter(|channels| channels.len() == 3)?;
    let mut color = [0.; 3];
    for (channel, value) in color.iter_mut().zip(channels) {
        *channel = value
            .as_f64()
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && (0.0..=most).contains(v))?;
    }
    Some(color)
}

/// A material's occlusion map (glTF 2.0 `occlusionTexture`).
struct Occlusion {
    /// Its slot, where it lies on `TEXCOORD_0` or `TEXCOORD_1`.
    texture: Option<MaterialTexture>,
    /// glTF's `strength`, in `0..=1`; 1 without a map.
    strength: f32,
}

/// Material `index`'s occlusion map. A map on a UV set past the second,
/// which SGL3D has no input for, is left out and listed in `ignored`: glTF
/// lets a client leave occlusion out, where every other map on such a set
/// fails the load.
fn read_occlusion(
    material: &gltf::Material<'_>,
    index: usize,
    ignored: &mut Vec<Ignored>,
) -> Result<Occlusion> {
    let Some(occlusion) = material.occlusion_texture() else {
        return Ok(Occlusion {
            texture: None,
            strength: 1.,
        });
    };
    let strength = occlusion.strength();
    if !(0.0..=1.0).contains(&strength) {
        let name = material.name().unwrap_or("unnamed/default");
        return Err(format!("material {name}: occlusionTexture.strength must be in 0..1").into());
    }
    let name = material.name().unwrap_or("unnamed/default");
    let error = |message: &str| format!("material {name}: occlusionTexture {message}");
    let transform = occlusion.extension_value(TRANSFORM);
    let set = texture_info::tex_coord(u64::from(occlusion.tex_coord()), transform, &error)?;
    let texture = if set < 2 {
        Some(texture_info::map(
            occlusion.texture(),
            set,
            transform,
            &error,
        )?)
    } else {
        None
    };
    if texture.is_none() {
        ignored.push(Ignored::OcclusionMap { material: index });
    }
    Ok(Occlusion { texture, strength })
}

// Authority: Khronos glTF KHR_materials_ior/README.md: ior defaults to 1.5,
// and is at least 1 or 0, which stands for an infinite IOR.
fn read_ior(material: &gltf::Material<'_>) -> Result<f32> {
    let ior = material
        .extension_value("KHR_materials_ior")
        .and_then(|value| value.get("ior"))
        .map_or(Some(1.5), serde_json::Value::as_f64);
    match ior {
        Some(0.) => Ok(f32::INFINITY),
        Some(ior) if ior >= 1. && (ior as f32).is_finite() => Ok(ior as f32),
        _ => {
            let name = material.name().unwrap_or("unnamed/default");
            Err(format!("material {name}: ior must be 0 or a number of at least 1").into())
        }
    }
}

/// A material's specular strength and colour (KHR_materials_specular).
struct Specular {
    factor: f32,
    color: [f32; 3],
    texture: Option<MaterialTexture>,
    color_texture: Option<MaterialTexture>,
}

// Authority: Khronos glTF 5b00b91, KHR_materials_specular/README.md and
// schema: specularFactor in 0..1, default 1; specularColorFactor linear
// RGB, nonnegative, default white; specularTexture (its alpha) and
// specularColorTexture (its RGB, sRGB), each multiplying its factor.
fn read_specular(material: &gltf::Material<'_>, document: &gltf::Document) -> Result<Specular> {
    let Some(value) = material.extension_value("KHR_materials_specular") else {
        return Ok(Specular {
            factor: 1.,
            color: [1.; 3],
            texture: None,
            color_texture: None,
        });
    };
    let name = material.name().unwrap_or("unnamed/default");
    let error = |message: &str| format!("material {name}: specular {message}");
    let factor = value
        .get("specularFactor")
        .map_or(Some(1.), |v| v.as_f64().filter(|v| (0.0..=1.0).contains(v)));
    let factor = factor.ok_or_else(|| error("specularFactor must be a number in 0..1"))?;
    let color = match value.get("specularColorFactor") {
        None => [1.; 3],
        Some(color) => color
            .as_array()
            .filter(|channels| channels.len() == 3)
            .and_then(|channels| {
                let channels: Option<Vec<f32>> = channels
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .map(|v| v as f32)
                            .filter(|v| v.is_finite() && *v >= 0.)
                    })
                    .collect();
                channels.map(|c| [c[0], c[1], c[2]])
            })
            .ok_or_else(|| error("specularColorFactor must be three finite nonnegative numbers"))?,
    };
    Ok(Specular {
        factor: factor as f32,
        color,
        texture: extension_texture(value, "specularTexture", document, &error)?,
        color_texture: extension_texture(value, "specularColorTexture", document, &error)?,
    })
}

/// The number `key` in `range`, `default` when absent.
fn scalar(
    value: &serde_json::Value,
    key: &str,
    default: f32,
    range: std::ops::RangeInclusive<f64>,
    error: impl Fn(&str) -> String,
) -> Result<f32> {
    match value.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|v| range.contains(v))
            .map(|v| v as f32)
            .ok_or_else(|| {
                error(&format!(
                    "{key} must be a number in {}..{}",
                    range.start(),
                    range.end()
                ))
                .into()
            }),
    }
}
