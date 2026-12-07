//! The Rust side of dynamic_gi.wgsl: a cascade as the frame holds it, the
//! probe texture's format and size, which the dynamic GI stage allocates and
//! lit group 0 binds, and the constants both languages lay it out by.
use crate::scene::dynamic_gi::ProbePlacement;

/// `DdgiCascade` in dynamic_gi.wgsl: one cascade of the frame's.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CascadeUniform {
    pub origin: [f32; 3],
    /// WGSL aligns each `vec3` to 16 bytes.
    pub padding_origin: f32,
    pub spacing: [f32; 3],
    pub padding_spacing: f32,
    pub probes: [u32; 3],
    pub padding_probes: u32,
    pub scroll: [u32; 3],
    pub padding_scroll: u32,
    pub fade: [f32; 3],
    pub padding_fade: f32,
}

impl CascadeUniform {
    pub fn of(placement: &ProbePlacement) -> Self {
        Self {
            origin: placement.volume.origin.to_array(),
            padding_origin: 0.,
            spacing: placement.volume.spacing.to_array(),
            padding_spacing: 0.,
            probes: placement.volume.probes,
            padding_probes: 0,
            scroll: placement.scroll,
            padding_scroll: 0,
            fade: placement.fade.to_array(),
            padding_fade: 0.,
        }
    }
}

/// Each probe's irradiance map: 6×6 texels and a one-texel border
/// (`DDGI_COLOR_RESOLUTION`, `DDGI_COLOR_TEXELS`).
pub(crate) const COLOR_RESOLUTION: u32 = 6;
pub(crate) const COLOR_TEXELS: u32 = COLOR_RESOLUTION + 2;
/// Each probe's depth map: 16×16 texels and a one-texel border
/// (`DDGI_DEPTH_RESOLUTION`, `DDGI_DEPTH_TEXELS`).
pub(crate) const DEPTH_RESOLUTION: u32 = 16;
pub(crate) const DEPTH_TEXELS: u32 = DEPTH_RESOLUTION + 2;
/// The data region's slabs of the lattice to a row (`DDGI_DATA_SLABS`).
pub(crate) const DATA_SLABS: u32 = DEPTH_TEXELS;
/// The probe texture's format: RGBA16F, which filters and stores from
/// compute on every device.
pub(crate) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The most rays a probe traces a frame at any quality: Wicked Engine's
/// default `DDGI_RAYCOUNT` (df44c3d wiRenderer.cpp 143), High's
/// (`DDGI_MOST_RAYS`).
pub(crate) const MOST_RAYS: u32 = 256;
/// The fixed rays each probe traces a frame beside its others, which
/// classify it and are not blended (`DDGI_FIXED_RAYS_PER_FRAME`).
pub(crate) const FIXED_RAYS_PER_FRAME: u32 = 4;
/// Texels to a row of the ray list and ray results (`DDGI_RAY_ROW`). The
/// list holds the frame's rays one after another; in the results a probe's
/// rays, `max_rays` and its fixed rays, follow one another from texel
/// `probe * ray_stride(max_rays)`.
pub(crate) const RAY_ROW: u32 = 2048;
/// The bytes each probe's blend history takes in the dynamic GI stage's
/// buffers: its irradiance estimator (six words per irradiance texel), its
/// depth moments (a word per depth texel) and its offset and state (four
/// words).
pub(crate) const HISTORY_BYTES: u64 = 4
    * (6 * (COLOR_RESOLUTION * COLOR_RESOLUTION) + DEPTH_RESOLUTION * DEPTH_RESOLUTION + 4) as u64;

/// The ray texels each probe takes at `max_rays` (`ddgi_ray_slot`): its
/// rays and its fixed rays. Every tier's `max_rays` leaves room for the
/// turn that traces all of a probe's fixed rays (asserted in the dynamic GI
/// stage's buffers).
pub(crate) const fn ray_stride(max_rays: u32) -> u32 {
    max_rays + FIXED_RAYS_PER_FRAME
}

/// The width and height a lattice of `probes` takes of its layer of the
/// probe texture: the depth region's tiles, then the irradiance region's,
/// two slabs to a band, then the data region's rows (dynamic_gi.wgsl).
pub(crate) fn texture_size(probes: [u32; 3]) -> [u64; 2] {
    let [x, y, z] = probes.map(u64::from);
    [
        x * y * u64::from(DEPTH_TEXELS),
        z * u64::from(DEPTH_TEXELS)
            + z.div_ceil(2) * u64::from(COLOR_TEXELS)
            + z.div_ceil(u64::from(DATA_SLABS)),
    ]
}

/// The ray list's or ray results' width and height for `rays` texels.
pub(crate) fn ray_texture_size(rays: u64) -> [u64; 2] {
    [u64::from(RAY_ROW), rays.div_ceil(u64::from(RAY_ROW)).max(1)]
}

/// Whether a lattice of `probes` fits `limits`: its probe texture and its
/// rays at `MOST_RAYS` within the largest 2D texture, and its history
/// within one storage binding.
pub(crate) fn fits(probes: [u32; 3], limits: &wgpu::Limits) -> bool {
    let count = probes.iter().map(|&n| u64::from(n)).product::<u64>();
    let largest = u64::from(limits.max_texture_dimension_2d);
    let binding = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let textures = [
        texture_size(probes),
        ray_texture_size(count * u64::from(ray_stride(MOST_RAYS))),
    ];
    textures
        .iter()
        .all(|size| size.iter().all(|&side| side <= largest))
        && count * HISTORY_BYTES <= binding
        && count * u64::from(ray_stride(MOST_RAYS)) <= u64::from(u32::MAX)
}

/// The layout this module mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<super::layout_tests::Mirror> {
    use super::layout_tests::mirror;
    vec![mirror!(
        "geometry",
        "DdgiCascade",
        CascadeUniform,
        [origin, spacing, probes, scroll, fade]
    )]
}

#[cfg(test)]
pub(crate) fn constants() -> Vec<super::layout_tests::Constant> {
    use super::layout_tests::Constant;
    [
        ("DDGI_MAX_CASCADES", crate::DYNAMIC_GI_MAX_CASCADES as u32),
        ("DDGI_COLOR_RESOLUTION", COLOR_RESOLUTION),
        ("DDGI_COLOR_TEXELS", COLOR_TEXELS),
        ("DDGI_DEPTH_RESOLUTION", DEPTH_RESOLUTION),
        ("DDGI_DEPTH_TEXELS", DEPTH_TEXELS),
        ("DDGI_DATA_SLABS", DATA_SLABS),
        ("DDGI_RAY_ROW", RAY_ROW),
        ("DDGI_MOST_RAYS", MOST_RAYS),
        ("DDGI_FIXED_RAYS_PER_FRAME", FIXED_RAYS_PER_FRAME),
    ]
    .into_iter()
    .map(|(name, value)| Constant::new("geometry", name, naga::Literal::U32(value)))
    .collect()
}
