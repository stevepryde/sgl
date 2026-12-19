//! What a material's values may be: the checks `Scene::add_materials` and
//! `Scene::set_material` make before they change anything.
use super::maps::{authored, normal_wrap};
use crate::asset;
use crate::asset::{Image, Material as AuthoredMaterial, TextureWrap};
use crate::content::material::{AlphaMode, NormalLayer, SurfaceMaterial};
use crate::scene::SceneError;
use crate::scene::planar_reflectors::PlanarReflectors;
use crate::scene::render_textures::RenderTextures;
use crate::scene::shaders::Shaders;
use crate::scene::textures;
use crate::shading::bind::group2::MaterialMap;
use crate::shading::material::{MAX_LAYER_CYCLES, layer_cycles};

/// Validates `materials` and the images they were authored with, on every
/// binding tier alike, without uploading (`Scene::add_materials`).
pub(super) fn validate_authored(
    device: &wgpu::Device,
    materials: &[AuthoredMaterial],
    images: &[Image],
) -> Result<(), SceneError> {
    for material in materials {
        for map in MaterialMap::ALL {
            if let Some(texture) = authored(material, map) {
                let image = images.get(texture.image).ok_or(SceneError::MissingImage)?;
                textures::validate(device, image)?;
                validate_uv_transform(&texture.transform)?;
            }
        }
        if let Some(index) = material.detail_image {
            textures::validate(device, images.get(index).ok_or(SceneError::MissingImage)?)?;
        } else if material.micro_detail.is_some() {
            return Err(SceneError::MissingImage);
        }
        let values = SurfaceMaterial::authored(material);
        validate_values(&values, 0, normal_wrap(material))?;
    }
    Ok(())
}

/// What `values` names, before the material it is for is looked up
/// (`Scene::set_material`): a shader (`validate_shader`), a render texture
/// and a planar reflector of the scene's or none, and only eligible
/// transmitting receivers among blended surfaces.
pub(super) fn validate_references(
    values: &SurfaceMaterial,
    (shaders, render_textures, planar_reflectors): (&Shaders, &RenderTextures, &PlanarReflectors),
) -> Result<(), SceneError> {
    validate_shader(values, shaders)?;
    if let Some(texture) = values.emission_render_texture {
        render_textures.get(texture)?;
    }
    if let Some(reflector) = values.planar_reflector {
        planar_reflectors.get(reflector)?;
        if values.blended()
            && !(values.transmissive()
                && values.receives_screen_space_reflections()
                && !values.unlit)
        {
            return Err(SceneError::BlendedPlanarReflector);
        }
    }
    Ok(())
}

/// The values a material may take, added or edited, on meshes of which
/// `untangented` lack authored tangent frames, added with a normal map
/// wrapped by `normal_wrap` (none without one), in the order a failure is
/// reported.
pub(super) fn validate_values(
    values: &SurfaceMaterial,
    untangented: u32,
    normal_wrap: Option<[TextureWrap; 2]>,
) -> Result<(), SceneError> {
    validate_core(values)?;
    validate_anisotropy(values, untangented)?;
    validate_alpha(values)?;
    validate_reflectance(values)?;
    validate_iridescence(values)?;
    validate_transmission(values)?;
    validate_sheen(values)?;
    validate_diffuse_transmission(values)?;
    validate_normal_layers(values, normal_wrap)
}

/// The core values `values` may take, as glTF 2.0 and KHR_materials_
/// clearcoat bound them: a metallic, roughness, clearcoat and clearcoat
/// roughness and base alpha in `0..=1`; a finite nonnegative base colour
/// and emission, which may exceed 1 (an unlit HDR surface, an emissive
/// strength applied); a finite nonnegative environment scale; and finite
/// normal, coat-normal and bump scales (signed scales are allowed).
fn validate_core(values: &SurfaceMaterial) -> Result<(), SceneError> {
    let unit = |value: f32| (0.0..=1.0).contains(&value);
    let nonnegative = |value: &f32| value.is_finite() && *value >= 0.;
    if let Some(ink) = values.outline {
        if !(ink.color.iter().all(nonnegative)
            && ink.width.is_finite()
            && ink.width > 0.
            && nonnegative(&ink.min_pixels)
            && ink.max_pixels.is_finite()
            && ink.max_pixels > 0.
            && ink.min_pixels <= ink.max_pixels)
        {
            return Err(SceneError::InvalidMaterialFactors);
        }
        if values.blended() || values.shader.is_some_and(|s| s.displacement_bound > 0.) {
            return Err(SceneError::IncompatibleOutline);
        }
    }
    if values.toon.is_none_or(|t| {
        !values.unlit
            && t.shadow_tint.into_iter().all(unit)
            && t.rim_color.into_iter().all(unit)
            && unit(t.softness)
            && unit(t.diffuse_ao_strength)
    }) && unit(values.metallic)
        && unit(values.roughness)
        && unit(values.clearcoat)
        && unit(values.coat_roughness)
        && values.base[..3].iter().all(nonnegative)
        && unit(values.base[3])
        && values.emission.iter().all(nonnegative)
        && nonnegative(&values.environment_scale)
        && values.normal_scale.is_finite()
        && values.coat_normal_scale.is_finite()
        && values.bump_scale.is_finite()
        && values.micro_detail.is_none_or(|d| {
            d.scale.is_finite()
                && d.scale > 0.
                && nonnegative(&d.strength)
                && nonnegative(&d.fade_start)
                && d.fade_end.is_finite()
                && d.fade_end > d.fade_start
        })
        && values
            .wetness
            .is_none_or(|w| unit(w.level) && unit(w.porosity))
    {
        Ok(())
    } else {
        Err(SceneError::InvalidMaterialFactors)
    }
}

/// A map's transform: its offset, rotation and scale finite
/// (`asset::UvTransform`), as KHR_texture_transform's numbers are.
fn validate_uv_transform(transform: &asset::UvTransform) -> Result<(), SceneError> {
    let asset::UvTransform {
        offset,
        rotation,
        scale,
    } = transform;
    if offset
        .iter()
        .chain(scale)
        .chain([rotation])
        .all(|v| v.is_finite())
    {
        Ok(())
    } else {
        Err(SceneError::InvalidMaterialFactors)
    }
}

/// Anisotropy `values` may take on meshes of which `untangented` lack
/// authored tangent frames.
fn validate_anisotropy(values: &SurfaceMaterial, untangented: u32) -> Result<(), SceneError> {
    if !asset::valid_anisotropy(values.anisotropy_strength, values.anisotropy_rotation) {
        return Err(SceneError::InvalidAnisotropy);
    }
    if values.anisotropy_strength > 0. && untangented > 0 {
        return Err(SceneError::MissingAnisotropyTangents);
    }
    Ok(())
}

/// A masked material's cutoff, as glTF bounds `alphaCutoff`: finite and
/// nonnegative. A NaN cutoff would cut out nothing.
fn validate_alpha(values: &SurfaceMaterial) -> Result<(), SceneError> {
    if values
        .ray_alpha_cutoff
        .is_some_and(|c| !(0.0..=1.0).contains(&c))
    {
        return Err(SceneError::InvalidAlphaCutoff);
    }
    match values.alpha {
        AlphaMode::Mask { cutoff } if !(cutoff.is_finite() && cutoff >= 0.) => {
            Err(SceneError::InvalidAlphaCutoff)
        }
        _ => Ok(()),
    }
}

/// The dielectric reflectance and occlusion `values` may take: an IOR of at
/// least 1, infinity included (KHR_materials_ior; F0 is defined for none
/// below), a specular strength and an occlusion strength in `0..=1`, as glTF
/// bounds them, and a finite nonnegative specular colour.
fn validate_reflectance(values: &SurfaceMaterial) -> Result<(), SceneError> {
    if !(values.ior >= 1.
        && (0.0..=1.0).contains(&values.specular)
        && values
            .specular_color
            .iter()
            .all(|channel| channel.is_finite() && *channel >= 0.))
    {
        return Err(SceneError::InvalidReflectance);
    }
    if !(0.0..=1.0).contains(&values.occlusion_strength) {
        return Err(SceneError::InvalidOcclusion);
    }
    Ok(())
}

/// The thin film `values` may take (KHR_materials_iridescence): a strength
/// in `0..=1`, a finite IOR of at least 1, and finite nonnegative
/// thicknesses, the thinnest above the thickest allowed as glTF allows it.
fn validate_iridescence(values: &SurfaceMaterial) -> Result<(), SceneError> {
    if (0.0..=1.0).contains(&values.iridescence)
        && values.iridescence_ior.is_finite()
        && values.iridescence_ior >= 1.
        && values
            .iridescence_thickness
            .iter()
            .all(|thickness| thickness.is_finite() && *thickness >= 0.)
    {
        Ok(())
    } else {
        Err(SceneError::InvalidIridescence)
    }
}

/// The transmission and volume `values` may take, as KHR_materials_
/// transmission, KHR_materials_volume and KHR_materials_dispersion bound
/// them: a transmission in `0..=1`, and none on an unlit material, which
/// takes no light; a finite nonnegative thickness and dispersion; a positive
/// attenuation distance, infinity included; and an attenuation colour in
/// `0..=1`.
fn validate_transmission(values: &SurfaceMaterial) -> Result<(), SceneError> {
    let unit = |value: f32| (0.0..=1.0).contains(&value);
    let nonnegative = |value: f32| value.is_finite() && value >= 0.;
    if unit(values.transmission)
        && !(values.unlit && values.transmission > 0.)
        && nonnegative(values.thickness)
        && nonnegative(values.dispersion)
        && values.attenuation_distance > 0.
        && values
            .attenuation_color
            .iter()
            .all(|&channel| unit(channel))
    {
        Ok(())
    } else {
        Err(SceneError::InvalidTransmission)
    }
}

/// The sheen `values` may take (KHR_materials_sheen): a colour and a
/// roughness in `0..=1`, as glTF bounds them.
fn validate_sheen(values: &SurfaceMaterial) -> Result<(), SceneError> {
    let unit = |value: &f32| (0.0..=1.0).contains(value);
    if values.sheen_color.iter().all(unit) && unit(&values.sheen_roughness) {
        Ok(())
    } else {
        Err(SceneError::InvalidSheen)
    }
}

/// The diffuse transmission `values` may take
/// (KHR_materials_diffuse_transmission): a share in `0..=1` and a finite
/// nonnegative colour, as its schema bounds them.
fn validate_diffuse_transmission(values: &SurfaceMaterial) -> Result<(), SceneError> {
    if (0.0..=1.0).contains(&values.diffuse_transmission)
        && values
            .diffuse_transmission_color
            .iter()
            .all(|channel| channel.is_finite() && *channel >= 0.)
    {
        Ok(())
    } else {
        Err(SceneError::InvalidDiffuseTransmission)
    }
}

/// Normal layers `values` may take on a material added with a normal map
/// wrapped by `normal_wrap`, none without one: they scroll its normal map,
/// which must be there and repeat on both axes, at finite velocities and
/// strengths, positive finite scales, and speeds whose whole repeats per
/// period the record holds exactly.
fn validate_normal_layers(
    values: &SurfaceMaterial,
    normal_wrap: Option<[TextureWrap; 2]>,
) -> Result<(), SceneError> {
    let Some(layers) = values.normal_layers else {
        return Ok(());
    };
    let valid = |layer: &NormalLayer| {
        layer.velocity.iter().all(|speed| speed.is_finite())
            && layer.scale.is_finite()
            && layer.scale > 0.
            && layer.strength.is_finite()
            && layer_cycles(layer)
                .iter()
                .all(|cycles| cycles.abs() <= MAX_LAYER_CYCLES)
    };
    if normal_wrap == Some([TextureWrap::Repeat; 2]) && layers.iter().all(valid) {
        Ok(())
    } else {
        Err(SceneError::InvalidNormalLayers)
    }
}

/// The shader `values` names: one of the scene's, `shaders`, with a finite
/// nonnegative displacement bound.
fn validate_shader(values: &SurfaceMaterial, shaders: &Shaders) -> Result<(), SceneError> {
    let Some(shader) = values.shader else {
        return Ok(());
    };
    shaders.get(shader.shader)?;
    if !(shader.displacement_bound.is_finite() && shader.displacement_bound >= 0.) {
        return Err(SceneError::InvalidDisplacementBound);
    }
    Ok(())
}
