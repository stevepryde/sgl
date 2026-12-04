//! The G-buffer's target formats; `gbuffer.wgsl` owns their encodings.
use wgpu::TextureFormat;

/// Lit colour, linear HDR; at a lit pixel its alpha holds the split of the
/// ambient light (`gbuffer_encode_ambient_split`), which source completion
/// reads.
pub(crate) const COLOR: TextureFormat = TextureFormat::Rgba16Float;
/// Lit colour's alpha for a fixture that writes lit colour itself: the half
/// float whose code holds `share` 255ths of multiple scattering and an
/// albedo of `albedo` 118ths, or none (`gbuffer_encode_ambient_split`).
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn ambient_split(share: u8, albedo: Option<u8>) -> f32 {
    let level = 4 + albedo.map_or(0, |albedo| 1 + u16::from(albedo));
    crate::test_support::half(&((level << 8) | u16::from(share)).to_le_bytes())
}
/// Unoccluded ambient light (its diffuse share and the specular multiple
/// scattering it carries), linear HDR, and the volumes' sky visibility.
pub(crate) const AMBIENT: TextureFormat = TextureFormat::Rgba16Float;
/// Signed octahedral base and coat normals.
pub(crate) const NORMAL: TextureFormat = TextureFormat::Rgba16Float;
/// Coat and base roughness, coat strength and the base's F90.
pub(crate) const MATERIAL: TextureFormat = TextureFormat::Rgba16Float;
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
