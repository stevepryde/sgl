//! The G-buffer's target formats; `gbuffer.wgsl` owns their encodings.
use wgpu::TextureFormat;

/// Lit colour, linear HDR; at a lit pixel its alpha holds the split of the
/// ambient light and the volumes' sky visibility
/// (`gbuffer_encode_ambient_split`), which source completion and composition
/// read.
pub(crate) const COLOR: TextureFormat = TextureFormat::Rgba16Float;

/// Lit colour's alpha for a fixture that writes lit colour itself: the half
/// float whose code holds `share` 23rds (`0..=23`) of multiple scattering, an
/// albedo of `albedo` 18ths (`0..=18`) or none, and `sky` 63rds (`0..=63`) of
/// sky visibility (`gbuffer_encode_ambient_split`).
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn ambient_split(share: u8, albedo: Option<u8>, sky: u8) -> f32 {
    let albedo_code = albedo.map_or(0, |albedo| 1 + u16::from(albedo));
    let code = 0x0400 + ((u16::from(sky) * 20 + albedo_code) * 24 + u16::from(share));
    debug_assert!((0x0400..=0x7bff).contains(&code));
    crate::test_support::half(&code.to_le_bytes())
}

/// Decodes a lit pixel's sky visibility from lit colour's binary16 alpha word
/// (`gbuffer_decode_ambient_split`), negated or not.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn decode_sky_visibility(bits: u16) -> f32 {
    let code = bits & 0x7fff;
    if !(0x0400..=0x7bff).contains(&code) {
        return 1.0;
    }
    let packed = code - 0x0400;
    let sky = packed / (20 * 24);
    f32::from(sky) / 63.0
}

/// Packs a synthetic material texel in `gbuffer_encode_material`'s channel
/// order (`roughness, f90, coat, coat_roughness`).
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn encode_material(
    coat_roughness: f32,
    roughness: f32,
    coat: f32,
    f90: f32,
) -> [f32; 4] {
    [roughness, f90, coat, coat_roughness]
}

/// Unoccluded ambient light (its diffuse share and the specular multiple
/// scattering it carries), strictly non-negative linear HDR: `Rg11b10Ufloat`
/// where the device renders to it, else `Rgba16Float`.
pub(crate) const AMBIENT_COMPACT: TextureFormat = TextureFormat::Rg11b10Ufloat;
pub(crate) const AMBIENT_FALLBACK: TextureFormat = TextureFormat::Rgba16Float;

pub(crate) fn ambient_format(device: &wgpu::Device) -> TextureFormat {
    if device
        .features()
        .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
    {
        AMBIENT_COMPACT
    } else {
        AMBIENT_FALLBACK
    }
}

/// Signed octahedral base and coat normals.
pub(crate) const NORMAL: TextureFormat = TextureFormat::Rgba16Float;
/// Base roughness and F90 when no material in the scene has a clearcoat.
pub(crate) const MATERIAL_BASE: TextureFormat = TextureFormat::Rg8Unorm;
/// Base roughness, F90, coat strength and coat roughness when a material has a
/// clearcoat.
pub(crate) const MATERIAL_COATED: TextureFormat = TextureFormat::Rgba8Unorm;

pub(crate) fn material_format(coated: bool) -> TextureFormat {
    if coated {
        MATERIAL_COATED
    } else {
        MATERIAL_BASE
    }
}

/// F0, with whether the surface is lit and takes baked scene lights and its
/// material occlusion, one 8-bit code (`gbuffer_encode_f0`).
pub(crate) const F0: TextureFormat = TextureFormat::Rgba8Unorm;
/// World anisotropy tangent, signed octahedral, its strength and the
/// environment scale.
pub(crate) const ANISOTROPY: TextureFormat = TextureFormat::Rgba16Float;
/// RG: current minus previous unjittered UV. B: previous-minus-current
/// perspective view depth. A: whether that depth motion is valid.
pub(crate) const MOTION: TextureFormat = TextureFormat::Rgba16Float;
/// The receiver layer: a receiver's traced lobe's normal and roughness.
pub(crate) const RECEIVER: TextureFormat = TextureFormat::Rgba16Float;
/// Reversed-Z depth.
pub(crate) const DEPTH: TextureFormat = TextureFormat::Depth32Float;
/// Each pixel's raster source and primitive.
pub(crate) const SOURCE_ID: TextureFormat = TextureFormat::Rg32Uint;

/// Which optional G-buffer channels and targets a frame writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct GBufferTargets {
    /// A material in the scene has `clearcoat > 0`: `MATERIAL` takes
    /// `Rgba8Unorm` (`MATERIAL_COATED`) instead of `Rg8Unorm`
    /// (`MATERIAL_BASE`).
    pub coated: bool,
    /// A material in the scene has anisotropy or a non-unit environment
    /// scale: the opaque stage writes `ANISOTROPY` at the render size.
    pub anisotropy: bool,
    /// World-space reflections, `frame_probe` or `capture_source_id` reads
    /// `SOURCE_ID`: the lighting or fused pass writes it at the render size.
    pub source_id: bool,
}

impl GBufferTargets {
    /// Every optional channel and target active.
    #[cfg(test)]
    pub const ALL: Self = Self {
        coated: true,
        anisotropy: true,
        source_id: true,
    };

    pub fn of(scene: &crate::Scene, source_id: bool) -> Self {
        let counts = &scene.materials.counts;
        Self {
            coated: counts.holds_clearcoat(),
            anisotropy: counts.holds_anisotropy(),
            source_id,
        }
    }

    /// Dense index `0..8` for precomputed tables (e.g. `GeometryPipelines::fused_fits`).
    pub const fn slot(self) -> usize {
        (self.coated as usize)
            | ((self.anisotropy as usize) << 1)
            | ((self.source_id as usize) << 2)
    }

    pub const fn from_slot(slot: usize) -> Self {
        Self {
            coated: (slot & 1) != 0,
            anisotropy: (slot & 2) != 0,
            source_id: (slot & 4) != 0,
        }
    }
}
