//! Content: the CPU data a game authors or loads and hands to a `Scene`:
//! meshes, materials and images (glTF), rigs, the sampling and blending
//! of their animation clips and the secondary motion of their chains, the
//! identities a scene issues for them, instance states, lights, decals, environments,
//! specular probes, dynamic GI volumes, mesh alternatives, material shaders,
//! render textures' sizes, selections' outlines and transient geometry;
//! and the frame's lights and authored look it describes in `FrameInput`.
//! Plain data and its validation; nothing here touches the GPU.
pub mod animation;
pub mod asset;
pub mod baked_specular_probe;
pub(crate) mod decal;
pub mod deformation;
pub(crate) mod dynamic_gi;
pub mod environment;
pub mod geometry;
mod gltf;
pub(crate) mod hdr_effect;
pub(crate) mod identity;
pub(crate) mod images;
pub(crate) mod instance;
pub(crate) mod light;
pub(crate) mod light_grid;
pub(crate) mod lighting;
pub(crate) mod live_specular_probe;
pub(crate) mod load_budget;
pub mod lod;
pub(crate) mod material;
mod material_texture;
pub(crate) mod model;
pub(crate) mod ocean;
pub(crate) mod outline;
pub(crate) mod particles;
pub(crate) mod planar_reflector;
pub(crate) mod render_texture;
pub mod shader;
pub mod spring_bones;
pub(crate) mod sprite;
pub(crate) mod srgb;
pub(crate) mod tangents;
pub(crate) mod transient;

mod meshopt;
mod zstandard;

pub(crate) mod scatter;

/// Little-endian IEEE binary16, including subnormals and signed zero.
pub(crate) fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u16::from_le_bytes(bytes);
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let fraction = (bits & 1023) as f32;
    sign * if exponent == 0 {
        fraction * 2f32.powi(-24)
    } else if exponent == 31 {
        if fraction == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15)
    }
}
