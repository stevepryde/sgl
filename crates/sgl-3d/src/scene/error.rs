//! Why a `Scene` operation refused its input. A refused operation changes
//! nothing.
use crate::baked_specular_probe::ProbeError;

/// A `Scene` operation's refusal.
#[derive(Debug)]
pub enum SceneError {
    /// The material was removed, or another scene issued its identity.
    UnknownMaterial,
    /// The model was removed, or another scene issued its identity.
    UnknownModel,
    /// The instance was removed, or another scene issued its identity.
    UnknownInstance,
    /// The light was removed, or another scene issued its identity.
    UnknownLight,
    /// The environment was removed, or another scene issued its identity.
    UnknownEnvironment,
    /// The decal was removed, or another scene issued its identity.
    UnknownDecal,
    /// The decal image was removed, or another scene issued its identity.
    UnknownDecalImage,
    /// A model's mesh uses the material.
    MaterialInUse,
    /// An instance uses the model, or it is a level of detail of a mesh.
    ModelInUse,
    /// A decal uses the decal image, or a light projects it as its cookie.
    DecalImageInUse,
    /// The sprite image was removed, or another scene issued its identity;
    /// or a batch names such an image.
    UnknownSpriteImage,
    /// The sprite batch was removed, or another scene issued its identity.
    UnknownSpriteBatch,
    /// A sprite batch shows the sprite image.
    SpriteImageInUse,
    /// A sprite or a sprite batch has a value outside its documented range.
    InvalidSprite,
    /// A material names an image index beyond the images added with it.
    MissingImage,
    /// An asset's mesh names a material index beyond the asset's materials.
    MissingMaterial,
    /// The model has no mesh at that index.
    MissingMesh,
    /// An image has no texels.
    EmptyImage,
    /// An image has no CPU texels where they are needed: an ETC2/ASTC
    /// image without its decoded level 0, for material ray sampling or the
    /// CPU decal atlas, or a browser image (`asset::Image::Browser`) for
    /// the decal atlas.
    MissingDecodedImage,
    /// A prepared model's ray-data capability differs from this scene's.
    RayDataMismatch,
    /// A compressed image's sides are not multiples of its block size or
    /// exceed 16384, or it holds no level, more than a full chain, or a level
    /// of the wrong size; an ETC2/ASTC decoded companion must match level 0,
    /// whereas BC7 must not carry a companion.
    InvalidCompressedImage,
    /// A compressed image that materials sample as both sRGB colour and
    /// linear data needs `DownlevelFlags::VIEW_FORMATS`, which wgpu's GL
    /// backend lacks.
    CompressedImageViews,
    /// A mesh index names no vertex of its mesh.
    IndexOutOfRange,
    /// A vertex position, UV or lightmap UV is not finite, a mesh's UVs span
    /// more than `f32` holds, or a vertex normal is zero or not finite.
    NonFiniteGeometry,
    /// A mesh's vertices name more than 65,536 distinct lightmap chart
    /// bounds (`Vertex::lightmap_bounds`). `mesh` is its index among the
    /// model's meshes, an asset's mesh index through `Scene::add_asset`.
    TooManyLightmapCharts { mesh: usize },
    /// A pose is not finite or not invertible.
    InvalidPose,
    /// A material's metallic, roughness, clearcoat, clearcoat roughness or
    /// base alpha is outside 0..=1, or a channel of its base colour or
    /// emission or its environment scale is negative or not finite.
    /// Also returned for a non-finite normal, coat-normal or bump scale, or
    /// a map's transform (`asset::UvTransform`) that is not finite.
    InvalidMaterialFactors,
    /// Anisotropy strength is outside 0..=1 or its rotation is not finite.
    InvalidAnisotropy,
    /// A mesh lacks tangent frames that its material needs: an anisotropic
    /// material's, or a level of detail of a mesh whose material every mesh
    /// gives a frame (`Scene::set_mesh_lods`).
    MissingAnisotropyTangents,
    /// A masked material's alpha cutoff is not finite and nonnegative.
    InvalidAlphaCutoff,
    /// A material's IOR is below 1 or NaN, its specular strength outside
    /// 0..=1, or a channel of its specular colour not finite and
    /// nonnegative.
    InvalidReflectance,
    /// A material's occlusion strength is outside 0..=1.
    InvalidOcclusion,
    /// A material's iridescence is outside 0..=1, its film's IOR below 1 or
    /// not finite, or a film thickness negative or not finite.
    InvalidIridescence,
    /// A material's transmission is outside 0..=1 or set on an unlit
    /// material, its thickness or dispersion is negative or not finite, its
    /// attenuation distance is not positive, or an attenuation colour
    /// channel is outside 0..=1.
    InvalidTransmission,
    /// A material's sheen colour or sheen roughness is outside 0..=1.
    InvalidSheen,
    /// A material's diffuse transmission is outside 0..=1, or its colour is
    /// negative or not finite.
    InvalidDiffuseTransmission,
    /// A material's normal layers have a velocity, scale or strength that is
    /// not finite, a scale that is not positive or a speed beyond 2^24
    /// repeats of the map per hour, or the material has no normal map that
    /// repeats on both axes for them to scroll.
    InvalidNormalLayers,
    /// A level of detail's error is not finite and nonnegative.
    InvalidLod,
    /// A mesh is given more alternatives than `lod::MAX_MESH_LODS`.
    TooManyLods,
    /// A mesh holds more than 65,536 sections of 128 triangles (8,388,608
    /// triangles), the most a GPU-built draw list culls a mesh by.
    TooManySections,
    /// A level of detail names a mesh of the model it details, which draws
    /// all its meshes.
    LodInSameModel,
    /// An ambient cube was given to a static instance, which takes baked
    /// diffuse light from lightmap charts and the irradiance atlas.
    StaticInstance,
    /// A light's position, colour, intensity, range or specular scale is
    /// not finite, or not positive where it must be, its shadow opacity is
    /// outside 0..=1, a spot's direction is zero or its angles are not
    /// `0 <= inner <= outer < π/2`, or it has a cookie but is not a spot of
    /// a positive outer angle, or the cookie's `up` has no finite part
    /// across the spot's direction.
    InvalidLight,
    /// A decal's position, rotation or size is not finite, its size not
    /// positive, or its colour, mix or fades outside their ranges.
    InvalidDecal,
    /// A PMREM atlas's texels do not match its dimensions.
    InvalidEnvironmentMap,
    /// A lightmap's texels do not match its size, or its UV scale/offset is
    /// not finite.
    InvalidLightmap,
    /// Directionality neither is empty nor matches its chart with finite
    /// [0, 1] lobes, or it holds a lobe that rounds to the reserved all-zero
    /// RGBA8 lobe.
    InvalidDirectionality,
    /// An irradiance atlas's layers do not match its size (for a compressed
    /// atlas, nonzero multiples of 4).
    InvalidIrradianceAtlas,
    /// Irradiance outside the finite nonnegative RGBA16F range, or a
    /// compressed atlas's scale that is not finite and nonnegative.
    InvalidIrradiance,
    /// The device lacks the image format’s BC, ETC2 or ASTC compression feature.
    CompressionUnsupported,
    /// Heat geometry is not a triangle list of at most
    /// `heat_distortion::MAX_VERTICES` vertices.
    HeatVertexCount,
    /// A heat vertex's position is not finite, its displacement not within
    /// `heat_distortion::MAX_DISPLACEMENT_PIXELS` or its weight not in 0..=1.
    InvalidHeatVertex,
    /// A fog volume's centre, rotation or size is not finite, its rotation is
    /// zero, its size not positive, or its density, albedo or edge fade
    /// negative or not finite.
    InvalidFogVolume,
    /// A mesh's influences or morph targets do not match its vertices, a
    /// vertex's weights are not finite and nonnegative with a finite positive sum,
    /// a displacement is not finite, a joint or morph weight index is above
    /// 65535, or the mesh has more than 256 morph targets.
    InvalidDeformation,
    /// The instance's model does not deform, or its joint matrices or morph
    /// weights are fewer than its model takes, or not finite.
    DeformationMismatch,
    /// A deforming model's instances move and keep their model, and it
    /// takes no part in levels of detail.
    DeformingModel,
    /// A render origin (`Scene::move_origin`) is not finite, or would carry
    /// a position the scene holds past `f32`'s range.
    InvalidOrigin,
    /// A dynamic GI volume's origin or spacing is not finite, its spacing
    /// not positive, or it has fewer than two probes along an axis.
    InvalidDynamicGiVolume,
    /// An irradiance volume's origin or cell size is not finite, its cell
    /// size not positive, or it has no cell along an axis.
    InvalidIrradianceVolume,
    /// A prepared irradiance region's corner is not finite, it has no cell
    /// along an axis, its values are not one per cell, or a value's light is
    /// not finite, nonnegative and within RGBA16F range or its sky
    /// visibility not within 0..=1.
    InvalidIrradianceRegion,
    /// No irradiance volume is installed, or an irradiance region's corner
    /// is off its lattice or the region not wholly within it.
    IrradianceRegionOutside,
    /// The shader was removed, or another scene issued its identity; or a
    /// material names such a shader.
    UnknownShader,
    /// A material names the shader.
    ShaderInUse,
    /// The render texture was removed, or another scene issued its
    /// identity; or a material names such a render texture.
    UnknownRenderTexture,
    /// A material names the render texture.
    RenderTextureInUse,
    /// The planar reflector was removed, or another scene issued its
    /// identity; or a material names such a reflector.
    UnknownPlanarReflector,
    /// A material names the planar reflector.
    PlanarReflectorInUse,
    /// A planar reflector's origin is not finite or its normal has no
    /// direction.
    InvalidPlanarReflector,
    /// A blended or transmissive material names a planar reflector, which
    /// opaque and masked materials alone show.
    BlendedPlanarReflector,
    /// The live specular probe was removed, or another scene issued its
    /// identity.
    UnknownLiveSpecularProbe,
    /// `Scene::set_shader_parameters` was given `given` bytes for a
    /// material whose shader's `ShaderParams` takes `expected`, 0 for a
    /// material without a shader.
    ShaderParameters { expected: u32, given: u32 },
    /// `Scene::add_shader` or `Scene::add_hdr_effect` refused the module.
    Shader(crate::shader::ShaderError),
    /// The HDR effect was removed, or another scene issued its identity.
    UnknownHdrEffect,
    /// The selection was removed, or another scene issued its identity.
    UnknownSelection,
    /// `Scene::hdr_effect` was given `given` bytes for an effect whose
    /// `EffectParams` takes `expected`.
    HdrEffectParameters { expected: u32, given: u32 },
    /// A material's shader's displacement bound is not finite and
    /// nonnegative.
    InvalidDisplacementBound,
    /// Mesh `mesh`'s shader data is neither empty nor one entry per vertex,
    /// or no data was given for it (`PreparedModel::with_shader_data`).
    ShaderDataLength { mesh: usize },
    /// The content would exceed a limit of the device.
    DeviceLimit,
    /// The specular probe collection was refused.
    Probe(ProbeError),
}

impl std::fmt::Display for SceneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::UnknownMaterial => "the material is not in this scene",
            Self::UnknownModel => "the model is not in this scene",
            Self::UnknownInstance => "the instance is not in this scene",
            Self::UnknownLight => "the light is not in this scene",
            Self::UnknownEnvironment => "the environment is not in this scene",
            Self::UnknownDecal => "the decal is not in this scene",
            Self::UnknownDecalImage => "the decal image is not in this scene",
            Self::MaterialInUse => "a model's mesh uses the material",
            Self::ModelInUse => "an instance uses the model, or it is a level of detail",
            Self::DecalImageInUse => "a decal or a light's cookie uses the decal image",
            Self::UnknownSpriteImage => "the sprite image is not in this scene",
            Self::UnknownSpriteBatch => "the sprite batch is not in this scene",
            Self::SpriteImageInUse => "a sprite batch shows the sprite image",
            Self::InvalidSprite => {
                "a sprite's position, size, pivot, rotation and region must be finite, its size and tint nonnegative and its alpha in 0..1; a batch's axis finite and nonzero and its cutoff in 0..1"
            }
            Self::MissingImage => "a material names an image that was not added with it",
            Self::MissingMaterial => "a mesh names a material the asset does not have",
            Self::MissingMesh => "the model has no mesh at that index",
            Self::EmptyImage => "an image has no texels",
            #[cfg(not(target_arch = "wasm32"))]
            Self::MissingDecodedImage => "ETC2/ASTC material rays and decals need a matching decoded level 0 companion",
            #[cfg(target_arch = "wasm32")]
            Self::MissingDecodedImage => "ETC2/ASTC material rays and decals need a matching decoded level 0 companion, and decals decoded texels, which a browser image lacks",
            Self::RayDataMismatch => "the prepared model and scene must use the same ray-data capability",
            Self::CompressedImageViews => {
                "a compressed image sampled as both colour and data needs DownlevelFlags::VIEW_FORMATS"
            }
            Self::InvalidCompressedImage => {
                "a compressed image needs sides that are multiples of its block size, at most 16384, and one to a full chain of levels, each of its size; any ETC2/ASTC decoded companion must match level 0, BC7 needs none"
            }
            Self::IndexOutOfRange => "a mesh index names no vertex",
            Self::NonFiniteGeometry => {
                "vertex positions, UVs and lightmap UVs must be finite, a mesh's UVs span a finite extent, and normals finite and not zero"
            }
            Self::TooManyLightmapCharts { mesh } => {
                return write!(
                    f,
                    "mesh {mesh}'s vertices may name at most 65536 distinct lightmap chart bounds"
                );
            }
            Self::InvalidPose => "a pose must be finite and invertible",
            Self::InvalidMaterialFactors => {
                "metallic, roughness, clearcoat, clearcoat roughness and base alpha must be in 0..1, base colour, emission and environment scale finite and nonnegative, and normal, coat-normal and bump scales and map transforms finite"
            }
            Self::InvalidAnisotropy => {
                "anisotropy strength must be finite in 0..1 and rotation finite"
            }
            Self::MissingAnisotropyTangents => {
                "a mesh lacks tangent frames its material needs: anisotropy, or the frames its other meshes and levels of detail have"
            }
            Self::InvalidAlphaCutoff => "an alpha cutoff must be finite and nonnegative",
            Self::InvalidReflectance => {
                "IOR must be at least 1 (infinity allowed), specular in 0..1 and specular colour finite and nonnegative"
            }
            Self::InvalidOcclusion => "occlusion strength must be in 0..1",
            Self::InvalidIridescence => {
                "iridescence must be in 0..1, its film IOR finite and at least 1 and its thicknesses finite and nonnegative"
            }
            Self::InvalidTransmission => {
                "transmission must be in 0..1 on a lit material, thickness and dispersion finite and nonnegative, attenuation distance positive and attenuation colour in 0..1"
            }
            Self::InvalidSheen => "sheen colour and sheen roughness must be in 0..1",
            Self::InvalidDiffuseTransmission => {
                "diffuse transmission must be in 0..1 and its colour finite and nonnegative"
            }
            Self::InvalidNormalLayers => {
                "normal layers need finite velocities and strengths, positive finite scales, at most 2^24 repeats per hour and a normal map that repeats on both axes"
            }
            Self::InvalidLod => "LOD error must be finite and nonnegative",
            Self::TooManyLods => "a mesh takes at most 8 levels of detail",
            Self::TooManySections => "a mesh holds at most 65,536 sections of 128 triangles",
            Self::LodInSameModel => "a level of detail must be a mesh of another model",
            Self::StaticInstance => {
                "a static instance takes baked light from charts, not an ambient cube"
            }
            Self::InvalidLight => {
                "a light needs a finite position, nonnegative colour, intensity and specular scale, a shadow opacity in 0..=1, a positive range, a spot a nonzero direction with 0 <= inner <= outer < pi/2, and a cookie a spot of positive outer angle and an up not parallel to its direction"
            }
            Self::InvalidDecal => {
                "a decal needs a finite pose, a positive size, and colour, mix and fades in range"
            }
            Self::InvalidEnvironmentMap => {
                "PMREM atlas dimensions do not match its RGBA16F data"
            }
            Self::InvalidLightmap => "static lightmap dimensions do not match its texels or its UV scale/offset is not finite",
            Self::InvalidDirectionality => {
                "directionality must be empty or match the chart with finite [0,1] lobes; a lobe that rounds to all-zero RGBA8 is reserved"
            }
            Self::InvalidIrradianceAtlas => {
                "irradiance atlas layers do not match its size; compressed sizes are nonzero multiples of 4"
            }
            Self::InvalidIrradiance => {
                "irradiance and its scale must be finite, nonnegative and within RGBA16F range"
            }
            Self::CompressionUnsupported => {
                "compressed content needs its matching BC, ETC2 or ASTC device feature"
            }
            Self::HeatVertexCount => {
                "heat geometry must be a triangle list of at most 6144 vertices"
            }
            Self::InvalidHeatVertex => {
                "heat vertices require finite positions, displacement within +/-32 pixels and weight in 0..=1"
            }
            Self::InvalidFogVolume => {
                "fog volumes require a finite centre and rotation, a positive size and finite nonnegative density, albedo and edge fade"
            }
            Self::InvalidDeformation => {
                "influences and morph targets must match their mesh's vertices, with finite nonnegative weights of finite positive sum, finite displacements, indices of at most 65535 and at most 256 morph targets a mesh"
            }
            Self::DeformationMismatch => {
                "a deformation needs a deforming instance and at least as many finite joint matrices and morph weights as its model takes"
            }
            Self::DeformingModel => {
                "a deforming model's instances move and keep their model, and it takes no part in levels of detail"
            }
            Self::InvalidOrigin => "a render origin must be finite and keep every position the scene holds finite",
            Self::InvalidDynamicGiVolume => {
                "a dynamic GI volume needs a finite origin, a finite positive spacing and at least two probes along each axis"
            }
            Self::InvalidIrradianceVolume => {
                "an irradiance volume needs a finite origin, a finite positive cell size and at least one cell along each axis"
            }
            Self::InvalidIrradianceRegion => {
                "an irradiance region needs a finite corner, at least one cell along each axis and one valid cell value per cell: finite nonnegative light within RGBA16F range and sky visibility in 0..=1"
            }
            Self::IrradianceRegionOutside => {
                "an irradiance region must lie on the installed irradiance volume's lattice and wholly within it"
            }
            Self::UnknownShader => "the shader is not in this scene",
            Self::ShaderInUse => "a material names the shader",
            Self::UnknownRenderTexture => "the render texture is not in this scene",
            Self::RenderTextureInUse => "a material names the render texture",
            Self::UnknownPlanarReflector => "the planar reflector is not in this scene",
            Self::PlanarReflectorInUse => "a material names the planar reflector",
            Self::InvalidPlanarReflector => {
                "a planar reflector needs a finite origin and a normal with a direction"
            }
            Self::BlendedPlanarReflector => {
                "only opaque and masked materials name a planar reflector"
            }
            Self::UnknownLiveSpecularProbe => "the live specular probe is not in this scene",
            Self::ShaderParameters { expected, given } => {
                return write!(
                    f,
                    "the material's shader parameters take {expected} bytes, not {given}"
                );
            }
            Self::Shader(error) => return error.fmt(f),
            Self::UnknownHdrEffect => "the HDR effect is not in this scene",
            Self::UnknownSelection => "the selection is not in this scene",
            Self::HdrEffectParameters { expected, given } => {
                return write!(
                    f,
                    "the HDR effect's parameters take {expected} bytes, not {given}"
                );
            }
            Self::InvalidDisplacementBound => {
                "a shader's displacement bound must be finite and nonnegative"
            }
            Self::ShaderDataLength { mesh } => {
                return write!(
                    f,
                    "mesh {mesh}'s shader data must be empty or one entry per vertex"
                );
            }
            Self::DeviceLimit => "the content exceeds a limit of the device",
            Self::Probe(error) => return error.fmt(f),
        })
    }
}

impl std::error::Error for SceneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Probe(error) => Some(error),
            Self::Shader(error) => Some(error),
            _ => None,
        }
    }
}

impl From<crate::shader::ShaderError> for SceneError {
    fn from(error: crate::shader::ShaderError) -> Self {
        Self::Shader(error)
    }
}

impl From<ProbeError> for SceneError {
    fn from(error: ProbeError) -> Self {
        Self::Probe(error)
    }
}
