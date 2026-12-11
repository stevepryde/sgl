//! DiligentFX's inputs converted from SGL3D's surface (`post_fx_inputs.wgsl`):
//! their targets at one render size and the pass's program, which
//! `PostFx::begin` draws: the depth every frame, and the normal with the
//! roughness and the motion only in a frame Crystal SSR runs in. TAA reads
//! the G-buffer's motion itself.
use crate::shading;

/// SGL3D's G-buffer as DiligentFX's inputs.
pub(crate) static INPUTS: shading::Module = shading::Module {
    name: "post_fx_inputs",
    source: sgl_post_fx::embed_wgsl!("../post_fx_inputs.wgsl"),
    deps: &[
        &shading::GBUFFER,
        &shading::PLANAR_COVERAGE,
        &shading::FULLSCREEN_VS,
    ],
};
/// The entry points the inputs' pipelines are created with, beside
/// `shading::FULLSCREEN_VS_ENTRY`: a frame Crystal SSR runs in, and one it
/// does not.
pub(crate) const FS_MAIN_ENTRY: &str = "fs_main";
pub(crate) const FS_TEMPORAL_ENTRY: &str = "fs_temporal";

/// DiligentFX's inputs converted from SGL3D's G-buffer, at one render size.
pub(super) struct Inputs {
    pub size: [u32; 2],
    /// Depth under the effect camera's finite-far projection, alternating by
    /// frame index as Hydrogent swaps its two depth buffers: the frame's is
    /// `pDepthBufferSRV`, the other the previous
    /// frame's, `pPrevDepthBufferSRV`.
    pub depth: [wgpu::TextureView; 2],
    /// What Crystal SSR reads beside them, held only while it runs: TAA
    /// reads neither.
    pub traced: Option<Traced>,
}

/// The surface Crystal SSR traces from, and its motion in NDC.
pub(super) struct Traced {
    /// The world normal in RGB and the perceptual roughness in A: SSR's
    /// normal and material inputs both.
    pub normal: wgpu::TextureView,
    pub motion: wgpu::TextureView,
}

fn target(
    device: &wgpu::Device,
    size: [u32; 2],
    label: &str,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl Inputs {
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        Self {
            size,
            depth: std::array::from_fn(|_| {
                target(
                    device,
                    size,
                    "DiligentFX input depth",
                    wgpu::TextureFormat::Depth32Float,
                )
            }),
            traced: None,
        }
    }
}

impl Traced {
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        Self {
            normal: target(
                device,
                size,
                "DiligentFX input normal and roughness",
                NORMAL_FORMAT,
            ),
            motion: target(
                device,
                size,
                "DiligentFX input motion vectors",
                MOTION_FORMAT,
            ),
        }
    }
}

/// The normal, and the roughness, kept at binary16 so DiligentFX's traced
/// test (roughness <= threshold, made once by its mask for every pass,
/// DFX-62) sees the G-buffer's 8-bit unorm or the receiver layer's binary16
/// roughness without a second 8-bit quantization.
pub(super) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Screen motion in RG and the G-buffer's depth motion in BA, which SSR's
/// temporal pass reads.
pub(super) const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
