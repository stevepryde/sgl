//! Raw GPU observations for renderer integration tests and diagnostics
//! (feature `diagnostics`): the frame's intermediate targets and readback,
//! and what the library counted on this thread (`counters`): its uploads by
//! call site, buffers created, build steps' times, ray-source growths,
//! static-edit boxes and acceleration-structure builds.
use crate::InstanceId;
use crate::content::identity::Identity;
pub use crate::counters::{BuildStep, Counters, StepTime, UploadSite};
pub use crate::scene::SceneResources;
pub use crate::stages::dynamic_gi::DynamicGiChanges;

/// What the library counted on this thread since it started. Take two and
/// `Counters::since` for what a frame or an operation cost.
///
/// It counts `sgl-3d`'s own uploads and buffers only: the constant and
/// staging buffers `sgl-post-fx` and the FSR port (`sp-fidelity`) write
/// for their passes are not included.
pub fn counters() -> Counters {
    crate::counters::snapshot()
}

/// Per-model geometry from one completed camera frame. The view owns the
/// report, and the borrow keeps it fixed while the caller looks up models.
#[cfg(feature = "diagnostics")]
pub struct ModelGeometryStats<'view> {
    pub(crate) by_model: &'view rustc_hash::FxHashMap<crate::ModelId, (usize, u64)>,
}

#[cfg(feature = "diagnostics")]
impl ModelGeometryStats<'_> {
    /// Submitted opaque and masked sections and blended draws, and their
    /// triangles, for `model`. A model absent from this report has zero.
    pub fn for_model(&self, model: crate::ModelId) -> (usize, u64) {
        self.by_model.get(&model).copied().unwrap_or_default()
    }
}

/// The draws the last frame's camera and directional-cascade views encoded
/// (`View::diagnostic_draws`): one per instanced draw call of the
/// CPU-built blended list, and one per set and phase of the GPU-built
/// lists, an indirect draw of the sections the GPU appended, with a
/// cascade's second per opaque set, the indexed draw of its sections whose
/// triangles pair. Local-light shadow faces, probe captures and full-screen
/// passes are not counted; the local-light shadow atlas's draws are
/// `LocalShadowStats::draws`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViewDraws {
    /// The camera's opaque and masked surfaces, and its blended ones.
    pub camera: usize,
    pub blended: usize,
    /// Each directional shadow cascade, nearest first.
    pub cascades: Vec<usize>,
}

/// The CPU time the last frame's camera and directional-cascade views took
/// (`View::diagnostic_view_times`): the camera's opaque and masked draw
/// list, and each cascade's, nearest first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewTimes {
    pub camera: ViewTime,
    pub cascades: Vec<ViewTime>,
}

/// One view's CPU time in a frame, in milliseconds: building its GPU-built
/// draw list (preparing its cull and encoding its reset and cull
/// dispatches), and recording its passes' draws from it into the game's
/// encoder, from each pass's start to its end. On WebGPU, recording issues each command to the
/// browser; natively, wgpu validates and encodes a pass's commands when the
/// game finishes the encoder, which this does not include.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewTime {
    pub build_ms: f64,
    pub encode_ms: f64,
}

/// Work actually performed by one tracing pass. A hybrid ray can use both
/// structures. Hardware counters describe shader-visible queries and
/// candidates, never the acceleration structure's internal node visits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayWork {
    /// Valid scene traces, including visibility and coplanar continuations.
    pub rays: u64,
    pub hardware_queries: u64,
    pub rejected_hits: u64,
    /// Hardware queries started after the first for the same ray.
    pub retries: u64,
    /// Masked triangle candidates examined and confirmed, respectively.
    pub candidates: u64,
    pub confirmed: u64,
    pub hardware_exhausted: u64,
    pub most_hardware_queries: u32,
    pub portable_queries: u64,
    /// Portable BVH nodes visited.
    pub visits: u64,
    /// Portable walks stopped by the visit budget or an invalid link.
    pub walk_exhausted: u64,
    pub most_visits: u32,
}

/// Work across the observed views of one finished renderer frame.
/// An absent pass did not run. A pass can run and trace no rays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayReport {
    pub frame: u64,
    pub skipped: u32,
    pub world_reflections: Option<RayWork>,
    pub traced_shadows: Option<RayWork>,
}

/// One cascade's frame of the dynamic GI stage, observed
/// (`Diagnostics::dynamic_gi`, `Renderer::take_dynamic_gi_reports`): an
/// observed frame brings one for each of the scene's dynamic GI volumes. A
/// probe's rays are those its irradiance takes; its fixed rays classify it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicGiReport {
    /// The frame's number: the frames the renderer finished before it.
    pub frame: u64,
    /// Which of the scene's dynamic GI volumes it reports, the finest
    /// being 0.
    pub cascade: u32,
    /// The observed frames skipped since the last report, while 8 frames'
    /// readbacks waited to be taken; none where reports are taken each
    /// frame once its work has completed.
    pub skipped: u32,
    /// The volume's probes, those that traced rays, and those not yet
    /// blended.
    pub probes: u32,
    pub traced_probes: u32,
    pub unblended_probes: u32,
    /// The rays, fixed rays included, the blended probes asked for on
    /// their turns at their own periods, and the stride the frame
    /// lengthened every period by so they fit the frame's budget beside the
    /// probes that start.
    pub blended_requests: u32,
    pub stride: u32,
    /// The probes that traced, by how many rays each traced beside its
    /// fixed rays: 4, 5–8, 9–16, 17–32, 33–64, 65–128, 129–255 and 256.
    pub probes_by_rays: [u32; 8],
    /// The rays and fixed rays traced, and those of them that hit.
    pub rays: u32,
    pub fixed_rays: u32,
    pub hits: u32,
    /// Primary (including fixed) and direct-light visibility work.
    pub primary: RayWork,
    pub visibility: RayWork,
    /// Whether the volume paused, tracing nothing, every volume having
    /// converged while what their light follows held still, and whether it
    /// has converged after the frame.
    pub paused: bool,
    pub converged: bool,
    /// What its light follows that changed since the last frame that ran
    /// it.
    pub changes: DynamicGiChanges,
    /// The whole spacings it scrolled by since that frame.
    pub scrolled: [i32; 3],
    /// The moving instances' bounds about which its probes trace as active
    /// ones.
    pub moving_bounds: u32,
}

/// The value `DiagnosticTarget::SourceId`'s R channel holds for `instance`'s
/// pixels in a frame rendered while the scene had it.
pub fn source_id(instance: InstanceId) -> u32 {
    instance.index() as u32 + 1
}

/// The perceptual roughness above which `ReflectionMethod::Crystal` traces no
/// ray; its reflections fade out over the 0.05 below it.
pub fn crystal_roughness_threshold() -> f32 {
    crate::view::post_fx::ssr_attribs().roughness_threshold
}

/// An intermediate target of the last rendered frame
/// (`View::diagnostic_target`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticTarget {
    /// Depth32Float, reversed-Z.
    Depth,
    /// Rgba16Float: signed octahedral world-space base normal in RG and coat
    /// normal in BA.
    Normal,
    /// Rgba16Float: RG is current minus previous unjittered UV, +y down;
    /// B is previous-minus-current perspective view depth in metres; A is
    /// positive (`> 0`) when depth motion is valid and `<= 0` when invalid
    /// (sky or a previous point behind the camera). Without an active HDR
    /// effect, A is `1` (valid) or `0` (invalid); with an active HDR effect,
    /// A encodes `1 + payload` when valid and `-payload` when invalid for
    /// surface mask payloads `0..=255` and masked sprites (`256`).
    Motion,
    /// R8Unorm local temporal history rejection, absent without writers.
    TemporalComposition,
    /// Rg32Uint: each pixel's raster source in R (0 none, else the
    /// instance's [`source_id`]) and primitive in G, when the frame wrote it
    /// (world-space reflections, `Diagnostics::frame_probe` or
    /// `Diagnostics::capture_source_id`).
    SourceId,
    /// The linear HDR scene after reflections and transparent effects.
    Composite,
    /// R32Uint: the frame's accumulated XeGTAO visibility and world-space
    /// bent normal, one word a pixel, which [`ambient_visibility`] decodes,
    /// when ambient occlusion ran. The bent normal is none (`[0.0; 3]`) where
    /// XeGTAO found none (the sky or a degenerate horizon sum).
    AmbientOcclusion,
    /// Rgba16Float at the output size: the tone-mapped scene before
    /// presentation, when the frame captured it
    /// (`Diagnostics::capture_tone_target` or `frame_probe`).
    ToneMapped,
    /// R32Float, 1×1: the frame's exposure multiplier, which the tone map
    /// and FSR read.
    Exposure,
    /// Rgba16Float: the completed linear HDR scene as antialiasing leaves
    /// it, before the HDR effect, depth of field, motion blur, bloom and
    /// tone mapping: TAA's or FSR's output at the scene size, else the
    /// composite at the render size.
    Antialiased,
    /// Rgba16Float at the scene size: the antialiased scene after the
    /// frame's HDR effect (`FrameInput::hdr_effect`), before depth of
    /// field, motion blur, bloom and tone mapping, when an effect ran.
    HdrEffect,
    /// Rgba16Float at the scene size: the antialiased scene focused by depth
    /// of field, before motion blur, bloom and tone mapping, when depth of
    /// field ran.
    DepthOfField,
    /// Rgba32Float: the dynamic GI light reflection source completion
    /// computes once a pixel, when it kept it
    /// (`Diagnostics::capture_dynamic_gi_light`, in a frame that leaves the
    /// sample to it, so not with `DisabledLayers::deferred_gi`): at each lit
    /// opaque pixel the camera's lighting left it to, in RGB the irradiance
    /// the cascades and, in the share they leave, the frame's ambient give
    /// it about its bent base normal over π, which is the radiance of a
    /// uniform surrounding, and in A the sky's visibility there; 0
    /// elsewhere.
    DynamicGiLight,
}

/// An `AmbientOcclusion` word's visibility, 0 to 1, and world-space unit
/// bent normal, 0 where it has none: 16-bit unorm visibility in the low
/// half, and above it the bent normal's signed octahedral coordinates as
/// two 8-bit snorms, x first, 0x80 in x where it has none
/// (shading/ambient_visibility.wgsl).
pub fn ambient_visibility(word: u32) -> [f32; 4] {
    let visibility = (word & 0xffff) as f32 / 65535.;
    if word & 0x00ff_0000 == 0x0080_0000 {
        return [visibility, 0., 0., 0.];
    }
    let [x, y] = [16, 24].map(|shift| (f32::from((word >> shift) as u8 as i8) / 127.).max(-1.));
    // octahedral_decode (shading/octahedral.wgsl).
    let z = 1. - x.abs() - y.abs();
    let t = (-z).clamp(0., 1.);
    let fold = |v: f32| if v >= 0. { v - t } else { v + t };
    let n = glam::Vec3::new(fold(x), fold(y), z).normalize();
    [visibility, n.x, n.y, n.z]
}

/// `texture`'s rows, `bpp` bytes a texel, without row padding, once the GPU
/// copy of it completes. Natively it waits on the device before it awaits,
/// so any executor finishes it; in a browser the page maps the copy once
/// control returns to it. Panics if the copy cannot be mapped.
pub async fn read_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bpp: u32,
) -> Vec<u8> {
    let size = texture.size();
    let row = (size.width * bpp).div_ceil(256) * 256;
    let buffer = crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("frame evidence"),
            size: u64::from(row * size.height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    if let Err(e) = crate::readback::map_read(device, &buffer).await {
        panic!("frame evidence readback: {e}");
    }
    let mapped = buffer.get_mapped_range(..).expect("mapped readback");
    let mut pixels = Vec::new();
    for line in mapped.chunks(row as usize) {
        pixels.extend_from_slice(&line[..(size.width * bpp) as usize]);
    }
    pixels
}

/// A material map `read_map_async` reads: one sampled as sRGB colour and
/// one sampled as linear data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticMap {
    BaseColor,
    MetallicRoughness,
}

/// A material map's level 0 as the scene holds it, RGBA8 row by row
/// without padding (`read_map_async`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapTexels {
    /// In the texture the map samples.
    pub texture: Vec<u8>,
    /// Sampled by rays, from the same texture on devices with binding
    /// arrays or from the ray source. `None` where the
    /// scene keeps no ray data.
    pub rays: Option<Vec<u8>>,
}

/// `material`'s `map`'s level 0, once the GPU copies of it complete;
/// `None` where the material has no such map or its image is
/// block-compressed. With the `diagnostics` feature, material textures can
/// be copied from for it. Panics if a copy cannot be mapped.
pub async fn read_map_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &crate::Scene,
    material: crate::MaterialId,
    map: DiagnosticMap,
) -> Result<Option<MapTexels>, crate::SceneError> {
    use crate::shading::bind::group2::MaterialMap;
    let map = match map {
        DiagnosticMap::BaseColor => MaterialMap::Base,
        DiagnosticMap::MetallicRoughness => MaterialMap::MetallicRoughness,
    };
    let Some((texture, ray)) = scene.materials.map_texture(material, map)? else {
        return Ok(None);
    };
    if !matches!(
        texture.format(),
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb
    ) {
        return Ok(None);
    }
    let texels = read_async(device, queue, texture, 4).await;
    let rays = if ray.is_empty() {
        None
    } else if crate::scene::rays::SceneRays::image_uses_views(&ray) {
        Some(texels.clone())
    } else {
        let bytes = crate::scene::rays::SceneRays::image_texel_bytes(
            &ray,
            [texture.width(), texture.height()],
        );
        let buffer = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("ray image evidence"),
                size: bytes.end - bytes.start,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            scene.rays.source(),
            bytes.start,
            &buffer,
            0,
            bytes.end - bytes.start,
        );
        queue.submit([encoder.finish()]);
        if let Err(e) = crate::readback::map_read(device, &buffer).await {
            panic!("ray image evidence readback: {e}");
        }
        let mapped = buffer.get_mapped_range(..).expect("mapped readback");
        Some(mapped.to_vec())
    };
    Ok(Some(MapTexels {
        texture: texels,
        rays,
    }))
}

/// [`read_async`], blocking until it completes. Native-only: a browser
/// cannot block on WebGPU, and awaits `read_async`.
#[cfg(not(target_arch = "wasm32"))]
pub fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bpp: u32,
) -> Vec<u8> {
    pollster::block_on(read_async(device, queue, texture, bpp))
}

pub fn half(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let fraction = (bits & 1023) as f32;
    sign * if exponent == 0 {
        fraction * 2f32.powi(-24)
    } else if exponent == 31 {
        if fraction == 0. {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1. + fraction / 1024.) * 2f32.powi(exponent - 15)
    }
}
