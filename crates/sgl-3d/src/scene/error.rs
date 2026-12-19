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
    /// The batch was removed or belongs to another scene.
    UnknownScatter,
    /// Empty population or geometry, incompatible material, invalid data or fade.
    InvalidScatter,
    /// The light was removed, or another scene issued its identity.
    UnknownLight,
    /// The environment was removed, or another scene issued its identity.
    UnknownEnvironment,
    /// The decal was removed, or another scene issued its identity.
    UnknownDecal,
    /// The decal image was removed, or another scene issued its identity.
    UnknownDecalImage,
    /// Invalid water bounds, coefficients, field or top material.
    InvalidWaterMedium,
    /// A mesh or water medium uses the material.
    MaterialInUse,
    /// An instance or scatter batch uses the model, or it is a mesh level of detail.
    ModelInUse,
    /// A decal uses the decal image, or a light projects it as its cookie.
    DecalImageInUse,
    /// The sprite image was removed, or another scene issued its identity;
    /// or a batch or pool names such an image.
    UnknownSpriteImage,
    /// The sprite batch was removed, or another scene issued its identity.
    UnknownSpriteBatch,
    /// A sprite batch or particle pool shows the sprite image.
    SpriteImageInUse,
    /// A sprite or a sprite batch has a value outside its documented range.
    InvalidSprite,
    /// Particle storage or indirect dispatch would exceed the device limit.
    ParticleCapacity,
    /// Invalid particle box, appearance, step or burst.
    InvalidParticle,
    /// The pool was removed or belongs to another scene.
    MissingParticlePool,
    /// Finish the requested step before requesting another.
    ParticleStepPending,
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
    /// Requires a ray-visible single rigid mesh prepared for ray displacement
    /// and either a bounded resource-free shader or one position per vertex.
    InvalidRayDisplacement,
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
    /// A vertex position or UV is not finite, a mesh's UVs span
    /// more than `f32` holds, or a vertex normal is zero or not finite.
    NonFiniteGeometry,
    /// A pose is not finite or not invertible.
    InvalidPose,
    /// A material's metallic, roughness, clearcoat, clearcoat roughness or
    /// base alpha is outside 0..=1, or a channel of its base colour or
    /// emission or its environment scale is negative or not finite.
    /// Also returned for a non-finite normal, coat-normal or bump scale, or
    /// a map's transform (`asset::UvTransform`) that is not finite.
    /// Also returned for invalid detail scale, strength, fade or wetness,
    /// toon components outside 0..=1 or toon shading on an unlit material.
    /// Also covers invalid outline colour, width or pixel limits.
    InvalidMaterialFactors,
    /// A nonempty mesh or one of its alternatives lacks extrusion data.
    MissingOutlineGeometry,
    /// Blending, transmission or programmable displacement prevents outlining.
    IncompatibleOutline,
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
    /// negative or not finite, or its emission scale is invalid.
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
    /// Invalid placement, cell dimensions, counts or plateau strength.
    InvalidLightGrid,
    /// Invalid box, number of cells or light values.
    InvalidLightRegion,
    /// No grid installed, or the region is outside or off its lattice.
    LightRegionOutside,
    /// The shader was removed, or another scene issued its identity; or a
    /// material names such a shader.
    UnknownShader,
    /// Missing or foreign resource handle.
    UnknownShaderResource,
    /// A current input or submitted vertex history needs the resource.
    ShaderResourceInUse,
    /// A GPU allocation already has a handle. Reuse it to track writes.
    ShaderResourceAlias,
    /// Unsupported resource shape or access.
    InvalidShaderResource(&'static str),
    /// An edit must replace the whole list.
    ShaderInputCount { expected: usize, given: usize },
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
    /// A blended material naming a reflector must be a lit transmitting receiver.
    BlendedPlanarReflector,
    /// The live specular probe was removed, or another scene issued its
    /// identity.
    UnknownLiveSpecularProbe,
    /// A material or glow batch supplied a block of the wrong size.
    ShaderParameters { expected: u32, given: u32 },
    /// A game shader, sky layer or HDR effect failed validation.
    Shader(crate::shader::ShaderError),
    /// The HDR effect was removed, or another scene issued its identity.
    UnknownHdrEffect,
    /// The shader was removed or belongs to another scene.
    UnknownGlowShader,
    /// A submitted batch names this shader.
    GlowShaderInUse,
    /// Incomplete, non-finite or inconsistent triangles.
    InvalidGlow,
    /// A removed or foreign procedural sky layer.
    UnknownSkyLayer,
    /// The byte count differs from the registered SkyLayerParams layout.
    SkyLayerParameters { expected: u32, given: u32 },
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
            Self::UnknownScatter => "the scatter batch is not in this scene",
            Self::InvalidScatter => "invalid scatter population, material or distance fade",
            Self::UnknownInstance => "the instance is not in this scene",
            Self::UnknownLight => "the light is not in this scene",
            Self::UnknownEnvironment => "the environment is not in this scene",
            Self::UnknownDecal => "the decal is not in this scene",
            Self::UnknownDecalImage => "the decal image is not in this scene",
            Self::InvalidWaterMedium => "invalid water bounds, optics, field or transmitting receiver",
            Self::MaterialInUse => "a mesh or water medium uses the material",
            Self::ModelInUse => "an instance uses the model, or it is a level of detail",
            Self::DecalImageInUse => "a decal or a light's cookie uses the decal image",
            Self::UnknownSpriteImage => "the sprite image is not in this scene",
            Self::UnknownSpriteBatch => "the sprite batch is not in this scene",
            Self::SpriteImageInUse => "a sprite batch or particle pool shows the sprite image",
            Self::ParticleCapacity => "particle capacity must be positive and fit the device storage and dispatch limits",
            Self::InvalidParticle => "invalid particle pool, time step or burst",
            Self::MissingParticlePool => "the particle pool is not in this scene",
            Self::ParticleStepPending => "the previous particle step has not finished",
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
            Self::InvalidRayDisplacement => "ray displacement needs one opted-in rigid ray-visible mesh and either one position per vertex or a bounded material shader without resources",
            Self::RayDataMismatch => "the prepared model and scene must use the same ray-data capability",
            Self::CompressedImageViews => {
                "a compressed image sampled as both colour and data needs DownlevelFlags::VIEW_FORMATS"
            }
            Self::InvalidCompressedImage => {
                "a compressed image needs sides that are multiples of its block size, at most 16384, and one to a full chain of levels, each of its size; any ETC2/ASTC decoded companion must match level 0, BC7 needs none"
            }
            Self::IndexOutOfRange => "a mesh index names no vertex",
            Self::NonFiniteGeometry => {
                "vertex positions and UVs must be finite, a mesh's UVs span a finite extent, and normals finite and not zero"
            }
            Self::InvalidPose => "a pose must be finite and invertible",
            Self::MissingOutlineGeometry => "prepare outline geometry for all drawn levels",
            Self::IncompatibleOutline => "outlines require opaque or masked materials without vertex displacement",
            Self::InvalidMaterialFactors => {
                "metallic, roughness, clearcoat, clearcoat roughness and base alpha must be in 0..1, base colour, emission and environment scale finite and nonnegative, normal, coat-normal and bump scales and map transforms finite, detail scale positive, strength nonnegative, fade distances nonnegative and increasing, wetness, porosity and toon components in 0..=1, toon shading requires a lit material, ink needs nonnegative RGB, positive width and ordered nonnegative pixel bounds with positive maximum"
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
            Self::InvalidLight => {
                "a light needs a finite position, nonnegative colour, intensity and specular scale, a shadow opacity in 0..=1, a positive range, a spot a nonzero direction with 0 <= inner <= outer < pi/2, and a cookie a spot of positive outer angle and an up not parallel to its direction"
            }
            Self::InvalidDecal => {
                "a decal needs a finite pose, a positive size, and colour, mix and fades in range"
            }
            Self::InvalidEnvironmentMap => {
                "PMREM atlas dimensions do not match its RGBA16F data"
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
                "fog volumes require a finite centre and rotation, a positive size and finite nonnegative density, albedo, emission and edge fade"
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
            Self::InvalidLightGrid => "invalid light grid placement or step",
            Self::InvalidLightRegion => "invalid light region extent or cell data",
            Self::LightRegionOutside => "light region does not fit the installed grid",
            Self::InvalidDynamicGiVolume => {
                "a dynamic GI volume needs a finite origin, a finite positive spacing and at least two probes along each axis"
            }
            Self::UnknownShaderResource => "the shader resource is not in this scene",
            Self::ShaderResourceInUse => "a shader, effect, particle pool, fog field or submitted vertex field still needs the resource",
            Self::ShaderResourceAlias => "reuse the existing handle for this GPU allocation",
            Self::InvalidShaderResource(reason) => reason,
            Self::ShaderInputCount { expected, given } => {
                return write!(f, "expected {expected} shader inputs, got {given}");
            }
            Self::UnknownShader => "the shader is not in this scene",
            Self::ShaderInUse => "a material names the shader",
            Self::UnknownRenderTexture => "the render texture is not in this scene",
            Self::RenderTextureInUse => "a material names the render texture",
            Self::UnknownPlanarReflector => "the planar reflector is not in this scene",
            Self::PlanarReflectorInUse => "a material names the planar reflector",
            Self::InvalidPlanarReflector => {
                "a planar reflector needs a finite origin, a nonzero normal and a finite nonnegative clip margin"
            }
            Self::BlendedPlanarReflector => {
                "a blended planar reflector requires a lit Blend receiver with positive transmission"
            }
            Self::UnknownLiveSpecularProbe => "the live specular probe is not in this scene",
            Self::ShaderParameters { expected, given } => {
                return write!(
                    f,
                    "the shader parameters take {expected} bytes, not {given}"
                );
            }
            Self::Shader(error) => return error.fmt(f),
            Self::UnknownSkyLayer => "the sky layer is not in this scene",
            Self::SkyLayerParameters { expected, given } => {
                return write!(
                    f,
                    "the sky layer takes {expected} parameter bytes, received {given}"
                );
            }
            Self::UnknownGlowShader => "the glow shader is not in this scene",
            Self::GlowShaderInUse => "a submitted glow batch still uses this shader",
            Self::InvalidGlow => "glow needs complete finite triangles with consistent kind, profile and nonnegative soft distance",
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
