//! Port of DiligentFX `PostProcess/ScreenSpaceReflection/{interface/ScreenSpaceReflection.hpp,
//! src/ScreenSpaceReflection.cpp}` (revision
//! f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright 2023-2026 Diligent
//! Graphics LLC, licensed under the Apache License, Version 2.0
//! (vendor/DiligentFX/License.txt). Modified: rewritten in Rust over wgpu;
//! origins and implementation notes are recorded in PROVENANCE.md.
//!
//! Implements [screen-space reflection post-process effect](https://github.com/DiligentGraphics/DiligentFX/tree/master/PostProcess/ScreenSpaceReflection).
use crate::post_fx_context::{self, BlueNoiseDimension, PostFXContext, TextureOperationAttribs};
use crate::render_technique::{
    DepthStencilStateDesc, InPlace, KeptBindGroups, Pipelines, PostFXRenderTechnique, Resource,
    create_shader,
};
use crate::structures::ScreenSpaceReflectionAttribs;
use std::collections::HashMap;
use std::sync::Arc;

/// Maximum mip level of depth buffer used in the Hi-Z tracing
/// (`SSR_DEPTH_HIERARCHY_MAX_MIP`).
pub const SSR_DEPTH_HIERARCHY_MAX_MIP: u32 = 6;

/// `ScreenSpaceReflection::FEATURE_FLAGS`: flags that control the behavior of
/// the effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FeatureFlags(pub u32);

impl FeatureFlags {
    /// No feature flags are set.
    pub const NONE: Self = Self(0);
    /// When using this flag, you only need to pass the color buffer of the previous frame.
    /// We find the intersection using the depth buffer of the current frame, and when an intersection is found,
    /// we make the corresponding offset by the velocity vector at the intersection point, for sampling from the color buffer.
    pub const PREVIOUS_FRAME: Self = Self(1 << 0);
    /// When this flag is used, ray tracing step is executed at half resolution
    pub const HALF_RESOLUTION: Self = Self(1 << 1);

    pub fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 != 0
    }
}

impl std::ops::BitOr for FeatureFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// `POST_FX_EXECUTION_STATUS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostFxExecutionStatus {
    Ready,
    Pending,
}

/// Render attributes. The device context is the encoder the passes record
/// into and the queue that uploads constants.
pub struct RenderAttributes<'a, 'p> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub device_context: &'a mut wgpu::CommandEncoder,
    /// PostFX context
    pub post_fx_context: &'a mut PostFXContext,
    /// Shader resource view of the source color
    pub color_buffer_srv: &'a wgpu::TextureView,
    /// Shader resource view of the source depth (a depth texture).
    pub depth_buffer_srv: &'a wgpu::TextureView,
    /// Shader resource view of the source normal buffer
    pub normal_buffer_srv: &'a wgpu::TextureView,
    /// Shader resource view of the source roughness buffer
    pub material_buffer_srv: &'a wgpu::TextureView,
    /// Shader resource view of the motion vectors, in four channels (such
    /// as `Rgba16Float`): NDC motion (current − previous) in XY, Z the
    /// surface's previous minus current camera-space Z (the cameras' view
    /// units, positive in front), motion of the surface and the camera
    /// included, and W its validity (above 0 valid, 0 where there is none).
    /// The temporal pass compares history with the depth that motion gives
    /// (PROVENANCE.md DFX-63), and with the camera's reprojection where W
    /// is 0; it panics on fewer channels.
    pub motion_vectors_srv: &'a wgpu::TextureView,
    /// SSR settings
    pub ssr_attribs: &'a ScreenSpaceReflectionAttribs,
    /// Per-pass timestamps (the upstream debug groups), when profiling.
    pub pass_timestamps: Option<&'a post_fx_context::PassTimestamps<'p>>,
    /// Discard the radiance and variance history this frame, as
    /// `TemporalAntiAliasingAttribs::ResetAccumulation` does for TAA (not in
    /// upstream SSR; PROVENANCE.md DFX-12).
    pub reset_accumulation: bool,
    /// Seconds since the previous execution, which time the transition
    /// alpha instead of a clock (not in upstream; PROVENANCE.md DFX-24).
    pub frame_time: f32,
}

// The upstream RENDER_TECH_COMPUTE_* names.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RenderTech {
    ComputeHierarchicalDepthBuffer,
    ComputeStencilMaskAndExtractRoughness,
    ComputeDownsampledStencilMask,
    ComputeIntersection,
    ClassifyDenoiserTiles,
    DilateDenoiserTiles,
    ComputeSpatialReconstruction,
    ComputeTemporalAccumulation,
    ComputeBilateralCleanup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RenderTechniqueKey {
    render_tech: RenderTech,
    feature_flags: FeatureFlags,
    use_reverse_depth: bool,
}

/// The shaders' `SSR_DEPTH_HIERARCHY_MIPS`: the most mips the depth
/// hierarchy has.
const DEPTH_HIERARCHY_MIPS: usize = SSR_DEPTH_HIERARCHY_MAX_MIP as usize + 1;

/// The shaders' `SSRConstants` (PROVENANCE.md DFX-70): the attributes, and
/// what is computed from them and the frame's size once on the host rather
/// than at each pixel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SsrConstants {
    attribs: ScreenSpaceReflectionAttribs,
    /// Per mip of the depth hierarchy: its size in texels and that size's
    /// reciprocal; zero past its top mip.
    depth_hierarchy_mips: [[f32; 4]; DEPTH_HIERARCHY_MIPS],
    /// The bilateral cleanup's `exp(-0.5 r² / σ²)` at the squared tap
    /// distances 0, 1, 2, 4, 5 and 8, its kernel's (`SSR_BILATERAL_MAX_RADIUS`
    /// 2); the last two entries unused.
    bilateral_spatial_weights: [f32; 8],
    depth_hierarchy_top_mip: u32,
    padding: [u32; 3],
}

const _: () = assert!(size_of::<SsrConstants>().is_multiple_of(16));

impl SsrConstants {
    fn new(attribs: ScreenSpaceReflectionAttribs, width: u32, height: u32, mip_count: u32) -> Self {
        let mut depth_hierarchy_mips = [[0.0; 4]; DEPTH_HIERARCHY_MIPS];
        for (mip, entry) in depth_hierarchy_mips
            .iter_mut()
            .enumerate()
            .take(mip_count as usize)
        {
            // DFX-54: a mip's size as the texture's, at least one texel.
            let size = [(width >> mip).max(1) as f32, (height >> mip).max(1) as f32];
            *entry = [size[0], size[1], 1.0 / size[0], 1.0 / size[1]];
        }
        let sigma = f64::from(attribs.bilateral_cleanup_spatial_sigma_factor);
        let mut bilateral_spatial_weights = [0.0; 8];
        for (weight, distance_sq) in bilateral_spatial_weights
            .iter_mut()
            .zip([0.0_f64, 1.0, 2.0, 4.0, 5.0, 8.0])
        {
            *weight = (-0.5 * distance_sq / (sigma * sigma)).exp() as f32;
        }
        Self {
            attribs,
            depth_hierarchy_mips,
            bilateral_spatial_weights,
            depth_hierarchy_top_mip: mip_count.saturating_sub(1),
            padding: [0; 3],
        }
    }
}

const DEPTH_HIERARCHY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const ROUGHNESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// DFX-29: the side of a denoiser tile in pixels, the shaders'
/// `SSR_DENOISER_TILE_SIZE`, as the macro gives it (DFX-67: no string is
/// made per frame). The classification marks blocks of half that side
/// (`SSR_DENOISER_BLOCK_SIZE`).
const DENOISER_TILE_SIZE_MACRO: &str = "8";
const DENOISER_TILE_SIZE: u32 = match u32::from_str_radix(DENOISER_TILE_SIZE_MACRO, 10) {
    Ok(size) => size,
    Err(_) => panic!("SSR_DENOISER_TILE_SIZE is a number"),
};
const DENOISER_BLOCK_SIZE: u32 = DENOISER_TILE_SIZE / 2;
const DENOISER_TILE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const DEPTH_STENCIL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
const RADIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const RESOLVED_VARIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const VARIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// `RESOURCE_IDENTIFIER_*` internal resources, created by `prepare_resources`.
struct Resources {
    depth_hierarchy: wgpu::TextureView,
    depth_stencil_mask: wgpu::TextureView,
    depth_stencil_mask_half_res: Option<wgpu::TextureView>,
    roughness: wgpu::TextureView,
    radiance: wgpu::TextureView,
    ray_direction_pdf: wgpu::TextureView,
    source_motion_disagreement: wgpu::TextureView,
    /// DFX-29: per 4×4 block of pixels, whether a ray in it found a
    /// confident hit.
    denoiser_hits: wgpu::TextureView,
    /// DFX-29: per denoiser tile, whether it or a neighbour has a hit.
    denoiser_tiles: wgpu::TextureView,
    resolved_radiance: wgpu::TextureView,
    resolved_variance: wgpu::TextureView,
    resolved_depth: wgpu::TextureView,
    radiance_history: [wgpu::TextureView; 2],
    variance_history: [wgpu::TextureView; 2],
    output: wgpu::TextureView,
}

/// PROVENANCE.md DFX-66, DFX-67: each pass's bind groups, kept across
/// executions while what they bind is unchanged, as Diligent's shader
/// resource bindings outlive frames.
#[derive(Default)]
struct BindGroups {
    /// Per mip of the depth hierarchy from 1, each reading the one before.
    hierarchical_depth: [KeptBindGroups; SSR_DEPTH_HIERARCHY_MAX_MIP as usize],
    stencil_mask: KeptBindGroups,
    downsampled_stencil_mask: KeptBindGroups,
    intersection: KeptBindGroups,
    classify_tiles: KeptBindGroups,
    dilate_tiles: KeptBindGroups,
    spatial_reconstruction: KeptBindGroups,
    temporal_accumulation: KeptBindGroups,
    bilateral_cleanup: KeptBindGroups,
}

impl BindGroups {
    /// The kept groups.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn groups(&self) -> impl Iterator<Item = &wgpu::BindGroup> {
        self.hierarchical_depth
            .iter()
            .chain([
                &self.stencil_mask,
                &self.downsampled_stencil_mask,
                &self.intersection,
                &self.classify_tiles,
                &self.dilate_tiles,
                &self.spatial_reconstruction,
                &self.temporal_accumulation,
                &self.bilateral_cleanup,
            ])
            .flat_map(KeptBindGroups::groups)
    }
}

pub struct ScreenSpaceReflection {
    render_tech: HashMap<RenderTechniqueKey, PostFXRenderTechnique>,
    bind_groups: BindGroups,
    /// Who creates the techniques' pipelines.
    pipelines: Pipelines,
    constants: SsrConstants,
    constant_buffer: wgpu::Buffer,
    resources: Option<Resources>,
    hierarchical_depth_mip_map_rtv: Vec<wgpu::TextureView>,
    hierarchical_depth_mip_map_srv: Vec<wgpu::TextureView>,

    back_buffer_width: u32,
    back_buffer_height: u32,

    feature_flags: FeatureFlags,
    use_reverse_depth: bool,

    /// Seconds since the transition restarted, summed from
    /// `RenderAttributes::frame_time` (`m_FrameTimer`; PROVENANCE.md
    /// DFX-24); `None` before the first execution.
    frame_timer: Option<f32>,
    linear_clamp: wgpu::Sampler,
    /// The frame index of the last execution, as
    /// `TemporalAntiAliasing::AccumulationBufferInfo::LastFrameIdx`; `None`
    /// before the first and after the histories are recreated, where
    /// upstream's `!0` would collide with a frame index of `u32::MAX`.
    last_frame_idx: Option<u32>,
    /// Whether this frame's histories were reset (PROVENANCE.md DFX-12),
    /// and the temporal pass's uniform that holds it as 1 or 0 (DFX-49).
    history_reset: bool,
    history_reset_buffer: wgpu::Buffer,
}

/// `ComputeMipLevelsCount(Width, Height)`.
fn compute_mip_levels_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).leading_zeros()
}

fn texture_2d(
    device: &wgpu::Device,
    name: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    mip_levels: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(name),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // BIND_SHADER_RESOURCE | BIND_RENDER_TARGET (or BIND_DEPTH_STENCIL);
        // COPY_SRC lets callers capture the intermediate results.
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// The resources `prepare_resources` created. A free function, so a pass
/// can borrow them beside its kept bind groups (DFX-66).
fn prepared(resources: &Option<Resources>) -> &Resources {
    resources
        .as_ref()
        .expect("ScreenSpaceReflection::PrepareResources")
}

fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&Default::default())
}

fn texture(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

/// The depth-stencil view of a pass: cleared to 0.0 and written, or read-only.
enum DepthStencil<'a> {
    Clear(&'a wgpu::TextureView),
    ReadOnly(&'a wgpu::TextureView),
}

/// One draw of a technique into `rtvs` (each cleared to its colour in
/// `clear`, when given) and an optional depth-stencil view: upstream's
/// `SetRenderTargets`, clears, `SetPipelineState`, `CommitShaderResources`
/// and `Draw`.
#[allow(clippy::too_many_arguments)]
fn draw_pass(
    device_context: &mut wgpu::CommandEncoder,
    label: &str,
    rtvs: &[&wgpu::TextureView],
    clear: Option<&[wgpu::Color]>,
    dsv: Option<DepthStencil<'_>>,
    tech: &PostFXRenderTechnique,
    group: &wgpu::BindGroup,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    assert!(
        rtvs.len() <= post_fx_context::MAX_RENDER_TARGETS,
        "{label}: too many targets"
    );
    // On the stack (PROVENANCE.md DFX-67).
    let attachments: [_; post_fx_context::MAX_RENDER_TARGETS] = std::array::from_fn(|index| {
        rtvs.get(index).map(|view| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: clear.map_or(wgpu::LoadOp::Load, |colors| {
                    wgpu::LoadOp::Clear(colors[index])
                }),
                store: wgpu::StoreOp::Store,
            },
        })
    });
    let mut pass = device_context.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments[..rtvs.len()],
        depth_stencil_attachment: dsv.map(|dsv| match dsv {
            DepthStencil::Clear(view) => wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            },
            DepthStencil::ReadOnly(view) => wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: None,
                stencil_ops: None,
            },
        }),
        timestamp_writes,
        ..Default::default()
    });
    pass.set_pipeline(tech.pso.as_ref().expect("initialized technique"));
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

impl ScreenSpaceReflection {
    /// Creates a new instance of the ScreenSpaceReflection class.
    pub fn new(device: &wgpu::Device) -> Self {
        let constants = SsrConstants::new(ScreenSpaceReflectionAttribs::default(), 0, 0, 0);
        let constant_buffer = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ScreenSpaceReflection::ConstantBuffer"),
                contents: bytemuck::bytes_of(&constants),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        Self {
            render_tech: HashMap::new(),
            bind_groups: BindGroups::default(),
            pipelines: Arc::new(InPlace),
            constants,
            constant_buffer,
            resources: None,
            hierarchical_depth_mip_map_rtv: Vec::new(),
            hierarchical_depth_mip_map_srv: Vec::new(),
            back_buffer_width: 0,
            back_buffer_height: 0,
            feature_flags: FeatureFlags::NONE,
            use_reverse_depth: false,
            frame_timer: None,
            last_frame_idx: None,
            history_reset: false,
            // A u32 in a buffer of 16 bytes, the uniform size every backend
            // accepts.
            history_reset_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ScreenSpaceReflection::HistoryReset"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            linear_clamp: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Sam_LinearClamp"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    /// Gives the effect's techniques another pipeline compiler than
    /// `InPlace` (`render_technique::PipelineCompiler`), before its first
    /// `execute`.
    pub fn set_pipeline_compiler(&mut self, pipelines: Pipelines) {
        self.pipelines = pipelines;
    }

    /// Prepares resources for the effect.
    pub fn prepare_resources(
        &mut self,
        device: &wgpu::Device,
        device_context: &mut wgpu::CommandEncoder,
        post_fx_context: &mut PostFXContext,
        feature_flags: FeatureFlags,
    ) {
        let frame_desc = *post_fx_context.get_frame_desc();
        let use_reverse_depth = post_fx_context
            .get_feature_flags()
            .contains(post_fx_context::FeatureFlags::REVERSED_DEPTH);
        if self.feature_flags != feature_flags || self.use_reverse_depth != use_reverse_depth {
            if self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION)
                != feature_flags.contains(FeatureFlags::HALF_RESOLUTION)
                || self.use_reverse_depth != use_reverse_depth
            {
                self.back_buffer_width = 0;
                self.back_buffer_height = 0;
            }

            self.feature_flags = feature_flags;
            self.use_reverse_depth = use_reverse_depth;
        }

        if self.back_buffer_width == frame_desc.width
            && self.back_buffer_height == frame_desc.height
        {
            return;
        }

        self.back_buffer_width = frame_desc.width;
        self.back_buffer_height = frame_desc.height;
        // DFX-49: the histories created below hold no history, so the next
        // execution is a reset, as the first is.
        self.last_frame_idx = None;
        // DFX-66, DFX-67: no kept group binds what is created below, nor
        // the caller's views of the old size; release what they hold.
        self.forget_inputs();

        let (width, height) = (self.back_buffer_width, self.back_buffer_height);
        let half_res = feature_flags.contains(FeatureFlags::HALF_RESOLUTION);
        // DFX-45: at least one texel, however thin the frame.
        let (trace_width, trace_height) = if half_res {
            ((width / 2).max(1), (height / 2).max(1))
        } else {
            (width, height)
        };

        let depth_hierarchy_mip_count = SSR_DEPTH_HIERARCHY_MAX_MIP + 1;
        let depth_hierarchy = texture_2d(
            device,
            "ScreenSpaceReflection::DepthHierarchy",
            width,
            height,
            DEPTH_HIERARCHY_FORMAT,
            compute_mip_levels_count(width, height).min(depth_hierarchy_mip_count),
        );
        let mip_view = |mip_level| {
            depth_hierarchy.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        // TextureSubresourceViews: one render target and one shader resource
        // view per mip.
        self.hierarchical_depth_mip_map_rtv = (0..depth_hierarchy.mip_level_count())
            .map(mip_view)
            .collect();
        self.hierarchical_depth_mip_map_srv = (0..depth_hierarchy.mip_level_count())
            .map(mip_view)
            .collect();

        let mut history = |name| {
            let history_texture =
                view(&texture_2d(device, name, width, height, RADIANCE_FORMAT, 1));
            post_fx_context.clear_render_target(
                &mut TextureOperationAttribs {
                    device,
                    device_context,
                    timestamp_writes: None,
                },
                &history_texture,
                [0.0, 0.0, 0.0, 0.0],
            );
            history_texture
        };
        let radiance_history = [
            history("ScreenSpaceReflection::RadianceHistory"),
            history("ScreenSpaceReflection::RadianceHistory"),
        ];
        let variance_history = std::array::from_fn(|_| {
            let history_texture = view(&texture_2d(
                device,
                "ScreenSpaceReflection::VarianceHistory",
                width,
                height,
                VARIANCE_FORMAT,
                1,
            ));
            post_fx_context.clear_render_target(
                &mut TextureOperationAttribs {
                    device,
                    device_context,
                    timestamp_writes: None,
                },
                &history_texture,
                [0.0, 0.0, 0.0, 0.0],
            );
            history_texture
        });
        let output = view(&texture_2d(
            device,
            "ScreenSpaceReflection::Output",
            width,
            height,
            RADIANCE_FORMAT,
            1,
        ));
        post_fx_context.clear_render_target(
            &mut TextureOperationAttribs {
                device,
                device_context,
                timestamp_writes: None,
            },
            &output,
            [0.0, 0.0, 0.0, 0.0],
        );

        self.resources = Some(Resources {
            depth_hierarchy: view(&depth_hierarchy),
            roughness: view(&texture_2d(
                device,
                "ScreenSpaceReflection::Roughness",
                width,
                height,
                ROUGHNESS_FORMAT,
                1,
            )),
            depth_stencil_mask: view(&texture_2d(
                device,
                "ScreenSpaceReflection::DepthStencilMask",
                width,
                height,
                DEPTH_STENCIL_FORMAT,
                1,
            )),
            depth_stencil_mask_half_res: half_res.then(|| {
                view(&texture_2d(
                    device,
                    "ScreenSpaceReflection::DepthStencilMaskHalfRes",
                    trace_width,
                    trace_height,
                    DEPTH_STENCIL_FORMAT,
                    1,
                ))
            }),
            radiance: view(&texture_2d(
                device,
                "ScreenSpaceReflection::Radiance",
                trace_width,
                trace_height,
                RADIANCE_FORMAT,
                1,
            )),
            ray_direction_pdf: view(&texture_2d(
                device,
                "ScreenSpaceReflection::RayDirectionPDF",
                trace_width,
                trace_height,
                RADIANCE_FORMAT,
                1,
            )),
            source_motion_disagreement: view(&texture_2d(
                device,
                "ScreenSpaceReflection::SourceMotionDisagreement",
                trace_width,
                trace_height,
                wgpu::TextureFormat::R8Unorm,
                1,
            )),
            denoiser_hits: view(&texture_2d(
                device,
                "ScreenSpaceReflection::DenoiserHits",
                width.div_ceil(DENOISER_BLOCK_SIZE),
                height.div_ceil(DENOISER_BLOCK_SIZE),
                DENOISER_TILE_FORMAT,
                1,
            )),
            denoiser_tiles: view(&texture_2d(
                device,
                "ScreenSpaceReflection::DenoiserTiles",
                width.div_ceil(DENOISER_TILE_SIZE),
                height.div_ceil(DENOISER_TILE_SIZE),
                DENOISER_TILE_FORMAT,
                1,
            )),
            resolved_radiance: view(&texture_2d(
                device,
                "ScreenSpaceReflection::ResolvedRadiance",
                width,
                height,
                RADIANCE_FORMAT,
                1,
            )),
            resolved_variance: view(&texture_2d(
                device,
                "ScreenSpaceReflection::ResolvedVariance",
                width,
                height,
                RESOLVED_VARIANCE_FORMAT,
                1,
            )),
            resolved_depth: view(&texture_2d(
                device,
                "ScreenSpaceReflection::ResolvedDepth",
                width,
                height,
                self.resolved_depth_format(),
                1,
            )),
            radiance_history,
            variance_history,
            output,
        });
    }

    /// Lets go of the kept bind groups, and so of the caller's views they
    /// bind (PROVENANCE.md DFX-67). A caller whose views are replaced (a
    /// resize) and that may not execute again soon calls this so they are
    /// freed; the next `execute` makes its groups again.
    /// `prepare_resources` does it when it recreates the resources.
    pub fn forget_inputs(&mut self) {
        self.bind_groups = BindGroups::default();
    }

    /// Executes the screen-space reflection effect.
    pub fn execute(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
    ) -> PostFxExecutionStatus {
        let ssr_ready = self.prepare_shaders_and_pso(render_attribs.device);
        let copy_ready = render_attribs
            .post_fx_context
            .prepare_copy_texture_depth(render_attribs.device, DEPTH_HIERARCHY_FORMAT);
        let all_psos_ready =
            ssr_ready && copy_ready && render_attribs.post_fx_context.is_psos_ready();
        self.update_constant_buffer(render_attribs, !all_psos_ready);
        self.reset_history(render_attribs);
        if all_psos_ready {
            self.compute_hierarchical_depth_buffer(render_attribs);
            self.compute_stencil_mask_and_extract_roughness(render_attribs);
            self.compute_downsampled_stencil_mask(render_attribs);
            // PROVENANCE.md DFX-65: the intersection's rays are the noise's
            // only reader, and full importance-sample bias traces the
            // deterministic mirror peak without sampling it (DFX-20).
            if render_attribs.ssr_attribs.ggx_importance_sample_bias < 1.0 {
                render_attribs.post_fx_context.compute_blue_noise_texture(
                    &mut TextureOperationAttribs {
                        device: render_attribs.device,
                        device_context: render_attribs.device_context,
                        timestamp_writes: render_attribs
                            .pass_timestamps
                            .and_then(|timestamps| timestamps("ComputeBlueNoiseTexture")),
                    },
                );
            }
            self.compute_intersection(render_attribs);
            self.classify_denoiser_tiles(render_attribs);
            self.compute_spatial_reconstruction(render_attribs);
            self.compute_temporal_accumulation(render_attribs);
            self.compute_bilateral_cleanup(render_attribs);
        } else {
            self.compute_placeholder_texture(render_attribs);
        }

        if all_psos_ready {
            PostFxExecutionStatus::Ready
        } else {
            PostFxExecutionStatus::Pending
        }
    }

    /// Returns the shader resource view of the screen-space reflection texture.
    pub fn get_ssr_radiance_srv(&self) -> &wgpu::TextureView {
        &self.resources().output
    }

    fn resources(&self) -> &Resources {
        prepared(&self.resources)
    }

    // DFX-59: conventional device depths cluster near 1, where binary16
    // loses metres of precision. The temporal pass loads this texture without
    // filtering, so R32Float needs no optional WebGPU features.
    fn resolved_depth_format(&self) -> wgpu::TextureFormat {
        if self.use_reverse_depth {
            wgpu::TextureFormat::R16Float
        } else {
            wgpu::TextureFormat::R32Float
        }
    }

    fn render_technique(&mut self, render_tech: RenderTech) -> &mut PostFXRenderTechnique {
        let key = self.technique_key(render_tech);
        self.render_tech.entry(key).or_default()
    }

    fn technique_key(&self, render_tech: RenderTech) -> RenderTechniqueKey {
        RenderTechniqueKey {
            render_tech,
            feature_flags: self.feature_flags,
            use_reverse_depth: self.use_reverse_depth,
        }
    }

    fn prepare_shaders_and_pso(&mut self, device: &wgpu::Device) -> bool {
        let pipelines = self.pipelines.clone();
        // Ready once every technique has its pipeline (PROVENANCE DFX-2).
        let mut ready = true;
        let flag = |set: bool| if set { "1" } else { "0" };
        let macros = [
            // TextureSubresourceViews
            ("SUPPORTED_SHADER_SRV", "1"),
            ("SSR_OPTION_INVERTED_DEPTH", flag(self.use_reverse_depth)),
            (
                "SSR_OPTION_PREVIOUS_FRAME",
                flag(self.feature_flags.contains(FeatureFlags::PREVIOUS_FRAME)),
            ),
            (
                "SSR_OPTION_HALF_RESOLUTION",
                flag(self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION)),
            ),
            ("SSR_DENOISER_TILE_SIZE", DENOISER_TILE_SIZE_MACRO),
        ];

        // We clear depth to 0.0 and then write 1.0 to mask pixels with reflection.
        let triangle_depth_05 = [("TRIANGLE_DEPTH", "0.5")];
        let triangle_depth_10 = [("TRIANGLE_DEPTH", "1.0")];
        let vs = |macros: &[(&str, &str)]| {
            create_shader("FullScreenTriangleVS.fx", "FullScreenTriangleVS", macros)
        };
        let ps = |file: &str, entry: &'static str| create_shader(file, entry, &macros);

        {
            let tech = self.render_technique(RenderTech::ComputeHierarchicalDepthBuffer);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeHierarchicalDepthBuffer",
                    &vs(&[]),
                    &ps(
                        "SSR_ComputeHierarchicalDepthBuffer.fx",
                        "ComputeHierarchicalDepthBufferPS",
                    ),
                    &[(0, Resource::Texture)],
                    &[DEPTH_HIERARCHY_FORMAT],
                    None,
                    DepthStencilStateDesc::DisableDepth,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        {
            let tech = self.render_technique(RenderTech::ComputeStencilMaskAndExtractRoughness);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeStencilMaskAndExtractRoughness",
                    &vs(&triangle_depth_10),
                    &ps(
                        "SSR_ComputeStencilMaskAndExtractRoughness.fx",
                        "ComputeStencilMaskAndExtractRoughnessPS",
                    ),
                    &[
                        (0, Resource::ConstantBuffer),
                        (1, Resource::Texture),
                        (2, Resource::DepthTexture),
                    ],
                    &[ROUGHNESS_FORMAT],
                    Some(DEPTH_STENCIL_FORMAT),
                    DepthStencilStateDesc::WriteAlways,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        {
            let tech = self.render_technique(RenderTech::ComputeDownsampledStencilMask);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeDownsampledStencilMask",
                    &vs(&triangle_depth_10),
                    &ps(
                        "SSR_ComputeDownsampledStencilMask.fx",
                        "ComputeDownsampledStencilMaskPS",
                    ),
                    // DFX-62: the full-resolution eligibility mask.
                    &[(1, Resource::DepthTexture)],
                    &[],
                    Some(DEPTH_STENCIL_FORMAT),
                    DepthStencilStateDesc::WriteAlways,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        {
            let layout = [
                (0, Resource::ConstantBuffer),
                (1, Resource::ConstantBuffer),
                (2, Resource::Texture),
                (3, Resource::Texture),
                (4, Resource::Texture),
                (5, Resource::Texture),
                (6, Resource::Texture),
                (7, Resource::Texture),
                // DFX-65: the caller's previous depth buffer.
                (9, Resource::DepthTexture),
                // DFX-62: the full-resolution eligibility mask, at half
                // resolution only.
                (8, Resource::DepthTexture),
            ];
            let layout = if self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION) {
                &layout[..]
            } else {
                &layout[..layout.len() - 1]
            };
            let tech = self.render_technique(RenderTech::ComputeIntersection);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeIntersection",
                    &vs(&triangle_depth_05),
                    &ps("SSR_ComputeIntersection.fx", "ComputeIntersectionPS"),
                    layout,
                    &[
                        RADIANCE_FORMAT,
                        RADIANCE_FORMAT,
                        wgpu::TextureFormat::R8Unorm,
                    ],
                    Some(DEPTH_STENCIL_FORMAT),
                    DepthStencilStateDesc::EnableDepthNoWrites,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        {
            let classify: &[_] = &[
                (1, Resource::FilterableTexture),
                (3, Resource::Sampler { filtering: true }),
            ];
            let dilate: &[_] = &[
                (0, Resource::ConstantBuffer),
                (2, Resource::FilterableTexture),
                (3, Resource::Sampler { filtering: true }),
            ];
            for (render_tech, entry, layout) in [
                (
                    RenderTech::ClassifyDenoiserTiles,
                    "ClassifyDenoiserTilesPS",
                    classify,
                ),
                (
                    RenderTech::DilateDenoiserTiles,
                    "DilateDenoiserTilesPS",
                    dilate,
                ),
            ] {
                let tech = self.render_technique(render_tech);
                if !tech.is_initialized_pso() {
                    tech.initialize_pso(
                        &*pipelines,
                        device,
                        "ScreenSpaceReflection::DenoiserTiles",
                        &vs(&[]),
                        &ps("SSR_ComputeDenoiserTiles.fx", entry),
                        layout,
                        &[DENOISER_TILE_FORMAT],
                        None,
                        DepthStencilStateDesc::DisableDepth,
                    );
                }
                ready &= tech.is_initialized_pso();
            }
        }
        {
            let resolved_depth_format = self.resolved_depth_format();
            let tech = self.render_technique(RenderTech::ComputeSpatialReconstruction);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeSpatialReconstruction",
                    &vs(&triangle_depth_05),
                    &ps(
                        "SSR_ComputeSpatialReconstruction.fx",
                        "ComputeSpatialReconstructionPS",
                    ),
                    &[
                        (0, Resource::ConstantBuffer),
                        (1, Resource::ConstantBuffer),
                        (2, Resource::Texture),
                        (3, Resource::Texture),
                        (4, Resource::DepthTexture),
                        (5, Resource::Texture),
                        (6, Resource::Texture),
                        (7, Resource::Texture),
                        (8, Resource::Texture),
                    ],
                    &[
                        RADIANCE_FORMAT,
                        RESOLVED_VARIANCE_FORMAT,
                        resolved_depth_format,
                    ],
                    Some(DEPTH_STENCIL_FORMAT),
                    DepthStencilStateDesc::EnableDepthNoWrites,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        {
            let tech = self.render_technique(RenderTech::ComputeTemporalAccumulation);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeTemporalAccumulation",
                    &vs(&triangle_depth_05),
                    &ps(
                        "SSR_ComputeTemporalAccumulation.fx",
                        "ComputeTemporalAccumulationPS",
                    ),
                    &[
                        (0, Resource::ConstantBuffer),
                        (1, Resource::ConstantBuffer),
                        (2, Resource::Texture),
                        (3, Resource::Texture),
                        (5, Resource::Texture),
                        (6, Resource::Texture),
                        // DFX-65: the caller's previous depth buffer.
                        (7, Resource::DepthTexture),
                        (8, Resource::FilterableTexture),
                        (9, Resource::FilterableTexture),
                        (10, Resource::Sampler { filtering: true }),
                        (11, Resource::Sampler { filtering: true }),
                        (12, Resource::Texture),
                        (13, Resource::ConstantBuffer),
                        (14, Resource::DepthTexture),
                        (15, Resource::Texture),
                    ],
                    &[RADIANCE_FORMAT, VARIANCE_FORMAT],
                    Some(DEPTH_STENCIL_FORMAT),
                    DepthStencilStateDesc::EnableDepthNoWrites,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        {
            let tech = self.render_technique(RenderTech::ComputeBilateralCleanup);
            if !tech.is_initialized_pso() {
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "ScreenSpaceReflection::ComputeBilateralCleanup",
                    &vs(&triangle_depth_05),
                    &ps(
                        "SSR_ComputeBilateralCleanup.fx",
                        "ComputeBilateralCleanupPS",
                    ),
                    &[
                        (0, Resource::ConstantBuffer),
                        (1, Resource::ConstantBuffer),
                        (2, Resource::DepthTexture),
                        (3, Resource::Texture),
                        (4, Resource::Texture),
                        (5, Resource::Texture),
                        (6, Resource::Texture),
                        (7, Resource::Texture),
                        // DFX-62: the eligibility mask, also the read-only
                        // depth attachment.
                        (8, Resource::DepthTexture),
                    ],
                    &[RADIANCE_FORMAT],
                    Some(DEPTH_STENCIL_FORMAT),
                    DepthStencilStateDesc::EnableDepthNoWrites,
                );
            }
            ready &= tech.is_initialized_pso();
        }
        ready
    }

    /// DFX-12: DiligentFX's TAA rule for when history is invalid
    /// (`TemporalAntiAliasing::AccumulationBufferInfo::UpdateConstantBuffer`),
    /// applied to SSR's histories by clearing them as `PrepareResources`
    /// does when it creates them. DFX-49: the frame's temporal pass then
    /// takes the current frame, as TAA's resolve does on a reset.
    fn reset_history(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let current_frame_idx = render_attribs.post_fx_context.get_frame_desc().index;
        // No history on the first frame or after the histories were
        // recreated (None); reset if frames were skipped. A repeated index
        // repeats that frame, its reset included (`history_reset`, the last
        // execution's): the reset cleared the histories it would read.
        let reset_accumulation = match self.last_frame_idx {
            Some(last) if current_frame_idx == last => self.history_reset,
            Some(last) => current_frame_idx != last.wrapping_add(1),
            None => true,
        } || render_attribs.reset_accumulation; // Reset history if requested
        self.last_frame_idx = Some(current_frame_idx);
        if reset_accumulation != self.history_reset {
            self.history_reset = reset_accumulation;
            render_attribs.queue.write_buffer(
                &self.history_reset_buffer,
                0,
                bytemuck::bytes_of(&u32::from(reset_accumulation)),
            );
        }
        if !reset_accumulation {
            return;
        }
        let r = self.resources();
        for history in r.radiance_history.iter().chain(&r.variance_history) {
            render_attribs.post_fx_context.clear_render_target(
                &mut TextureOperationAttribs {
                    device: render_attribs.device,
                    device_context: render_attribs.device_context,
                    timestamp_writes: None,
                },
                history,
                [0.0, 0.0, 0.0, 0.0],
            );
        }
    }

    fn update_constant_buffer(
        &mut self,
        render_attribs: &RenderAttributes<'_, '_>,
        reset_timer: bool,
    ) {
        let elapsed = match self.frame_timer {
            Some(elapsed) if !reset_timer => elapsed + render_attribs.frame_time,
            _ => 0.0,
        };
        self.frame_timer = Some(elapsed);

        let alpha = render_attribs.post_fx_context.get_transition_alpha(elapsed);
        let mut attribs = *render_attribs.ssr_attribs;
        attribs.alpha_interpolation = alpha;
        // DFX-52: at most the depth hierarchy's top mip.
        let mip_count = self.hierarchical_depth_mip_map_srv.len() as u32;
        attribs.most_detailed_mip = attribs.most_detailed_mip.min(mip_count.saturating_sub(1));
        // DFX-70: the hierarchy's mips and the cleanup's spatial weights
        // change only with the frame's size and the attributes.
        let constants = SsrConstants::new(
            attribs,
            self.back_buffer_width,
            self.back_buffer_height,
            mip_count,
        );
        let update_required = bytemuck::bytes_of(&constants) != bytemuck::bytes_of(&self.constants);
        if update_required {
            self.constants = constants;
            render_attribs.queue.write_buffer(
                &self.constant_buffer,
                0,
                bytemuck::bytes_of(&self.constants),
            );
        }
    }

    fn compute_hierarchical_depth_buffer(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        // CopyDepthToColor is false on wgpu: the context copies with a draw.
        render_attribs.post_fx_context.copy_texture_depth(
            &mut TextureOperationAttribs {
                device: render_attribs.device,
                device_context: render_attribs.device_context,
                timestamp_writes: render_attribs
                    .pass_timestamps
                    .and_then(|timestamps| timestamps("ComputeHierarchicalDepthBuffer")),
            },
            render_attribs.depth_buffer_srv,
            &self.hierarchical_depth_mip_map_rtv[0],
            DEPTH_HIERARCHY_FORMAT,
        );

        let tech =
            &self.render_tech[&self.technique_key(RenderTech::ComputeHierarchicalDepthBuffer)];
        for mip_level in 1..self.hierarchical_depth_mip_map_rtv.len() {
            let group = self.bind_groups.hierarchical_depth[mip_level - 1].get(
                render_attribs.device,
                tech,
                "ComputeHierarchicalDepthBuffer",
                &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: texture(&self.hierarchical_depth_mip_map_srv[mip_level - 1]),
                }],
            );
            draw_pass(
                render_attribs.device_context,
                "ComputeHierarchicalDepthBuffer",
                &[&self.hierarchical_depth_mip_map_rtv[mip_level]],
                None,
                None,
                tech,
                group,
                render_attribs
                    .pass_timestamps
                    .and_then(|timestamps| timestamps("ComputeHierarchicalDepthBuffer")),
            );
        }
    }

    fn compute_stencil_mask_and_extract_roughness(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
    ) {
        let tech = &self.render_tech
            [&self.technique_key(RenderTech::ComputeStencilMaskAndExtractRoughness)];
        let r = prepared(&self.resources);
        let group = self.bind_groups.stencil_mask.get(
            render_attribs.device,
            tech,
            "ComputeStencilMaskAndExtractRoughness",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.constant_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: texture(render_attribs.material_buffer_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: texture(render_attribs.depth_buffer_srv),
                },
            ],
        );
        // The shader writes current roughness for every pixel and a 0/1
        // reflection eligibility depth mask (DFX-21).
        draw_pass(
            render_attribs.device_context,
            "ComputeStencilMaskAndExtractRoughness",
            &[&r.roughness],
            None,
            Some(DepthStencil::Clear(&r.depth_stencil_mask)),
            tech,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("ComputeStencilMaskAndExtractRoughness")),
        );
    }

    fn compute_downsampled_stencil_mask(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        if !self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION) {
            return;
        }

        let tech =
            &self.render_tech[&self.technique_key(RenderTech::ComputeDownsampledStencilMask)];
        let r = prepared(&self.resources);
        let group = self.bind_groups.downsampled_stencil_mask.get(
            render_attribs.device,
            tech,
            "ComputeDownsampledStencilMask",
            &[wgpu::BindGroupEntry {
                binding: 1,
                resource: texture(&r.depth_stencil_mask),
            }],
        );
        // Clear depth to 0.0. Pixels that are not discarded write 1.0.
        draw_pass(
            render_attribs.device_context,
            "ComputeDownsampledStencilMask",
            &[],
            None,
            Some(DepthStencil::Clear(
                r.depth_stencil_mask_half_res.as_ref().unwrap(),
            )),
            tech,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("ComputeDownsampledStencilMask")),
        );
    }

    fn compute_intersection(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeIntersection)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        // On the stack (DFX-67), the full-resolution mask last: it is bound
        // at half resolution only.
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ctx.get_camera_attribs_cb().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: self.constant_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: texture(render_attribs.color_buffer_srv),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: texture(render_attribs.normal_buffer_srv),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: texture(&r.roughness),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: texture(render_attribs.motion_vectors_srv),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: texture(ctx.get_2d_blue_noise_srv(BlueNoiseDimension::Xy)),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: texture(&r.depth_hierarchy),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: texture(ctx.get_previous_depth()),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: texture(&r.depth_stencil_mask),
            },
        ];
        let entries = if self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION) {
            &entries[..]
        } else {
            &entries[..entries.len() - 1]
        };
        let group = self.bind_groups.intersection.get(
            render_attribs.device,
            tech,
            "ComputeIntersection",
            entries,
        );
        let dsv = if self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION) {
            r.depth_stencil_mask_half_res.as_ref().unwrap()
        } else {
            &r.depth_stencil_mask
        };
        draw_pass(
            render_attribs.device_context,
            "ComputeIntersection",
            &[
                &r.radiance,
                &r.ray_direction_pdf,
                &r.source_motion_disagreement,
            ],
            Some(&[wgpu::Color::TRANSPARENT; 3]),
            Some(DepthStencil::ReadOnly(dsv)),
            tech,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("ComputeIntersection")),
        );
    }

    /// DFX-29: the tiles the denoiser passes work on, as AMD's ClassifyTiles
    /// lists them. Timed with spatial reconstruction, the first pass to use
    /// them.
    fn classify_denoiser_tiles(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let r = prepared(&self.resources);
        let sampler = wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::Sampler(&self.linear_clamp),
        };
        let classify = &self.render_tech[&self.technique_key(RenderTech::ClassifyDenoiserTiles)];
        let group = self.bind_groups.classify_tiles.get(
            render_attribs.device,
            classify,
            "DenoiserTiles",
            &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: texture(&r.radiance),
                },
                sampler.clone(),
            ],
        );
        draw_pass(
            render_attribs.device_context,
            "DenoiserTiles",
            &[&r.denoiser_hits],
            None,
            None,
            classify,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("SpatialReconstruction")),
        );
        let dilate = &self.render_tech[&self.technique_key(RenderTech::DilateDenoiserTiles)];
        let group = self.bind_groups.dilate_tiles.get(
            render_attribs.device,
            dilate,
            "DenoiserTiles",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.constant_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: texture(&r.denoiser_hits),
                },
                sampler,
            ],
        );
        draw_pass(
            render_attribs.device_context,
            "DenoiserTiles",
            &[&r.denoiser_tiles],
            None,
            None,
            dilate,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("SpatialReconstruction")),
        );
    }

    fn compute_spatial_reconstruction(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeSpatialReconstruction)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        let group = self.bind_groups.spatial_reconstruction.get(
            render_attribs.device,
            tech,
            "SpatialReconstruction",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ctx.get_camera_attribs_cb().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.constant_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: texture(&r.roughness),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: texture(render_attribs.normal_buffer_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: texture(render_attribs.depth_buffer_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: texture(&r.ray_direction_pdf),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: texture(&r.radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: texture(&r.denoiser_tiles),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: texture(&r.source_motion_disagreement),
                },
            ],
        );
        draw_pass(
            render_attribs.device_context,
            "SpatialReconstruction",
            &[
                &r.resolved_radiance,
                &r.resolved_variance,
                &r.resolved_depth,
            ],
            // DFX-23: temporal neighbourhood statistics read outside the
            // active mask, so skipped pixels must contain this frame's zero.
            Some(&[wgpu::Color::TRANSPARENT; 3]),
            Some(DepthStencil::ReadOnly(&r.depth_stencil_mask)),
            tech,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("SpatialReconstruction")),
        );
    }

    fn compute_temporal_accumulation(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        // DFX-63: a two-channel view reads as Z = 0, W = 1 in WGSL: valid,
        // unmoving depth, which would be wrong rather than absent.
        let motion_format = render_attribs.motion_vectors_srv.texture().format();
        assert!(
            motion_format.components() == 4,
            "SSR's temporal pass reads depth motion from the motion vectors' Z and W, \
             which {motion_format:?} lacks"
        );
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeTemporalAccumulation)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        let frame_index = ctx.get_frame_desc().index;
        let curr_frame_idx = (frame_index & 0x01) as usize;
        let prev_frame_idx = (frame_index.wrapping_add(1) & 0x01) as usize;
        let group = self.bind_groups.temporal_accumulation.get(
            render_attribs.device,
            tech,
            "ComputeTemporalAccumulation",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ctx.get_camera_attribs_cb().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.constant_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: texture(render_attribs.motion_vectors_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: texture(&r.resolved_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: texture(&r.resolved_radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: texture(&r.resolved_variance),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: texture(ctx.get_previous_depth()),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: texture(&r.radiance_history[prev_frame_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: texture(&r.variance_history[prev_frame_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.linear_clamp),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::Sampler(&self.linear_clamp),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: texture(&r.denoiser_tiles),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.history_reset_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: texture(render_attribs.depth_buffer_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: texture(render_attribs.normal_buffer_srv),
                },
            ],
        );
        draw_pass(
            render_attribs.device_context,
            "ComputeTemporalAccumulation",
            &[
                &r.radiance_history[curr_frame_idx],
                &r.variance_history[curr_frame_idx],
            ],
            // DFX-51: pixels outside the mask hold no history, zero radiance
            // and variance 1, as DFX-29's skipped tiles do, so the next
            // frame's bilinear reprojection reads no radiance they kept from
            // the last frame they were in the mask.
            Some(&[wgpu::Color::TRANSPARENT, wgpu::Color::WHITE]),
            Some(DepthStencil::ReadOnly(&r.depth_stencil_mask)),
            tech,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("ComputeTemporalAccumulation")),
        );
    }

    fn compute_bilateral_cleanup(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeBilateralCleanup)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        let curr_frame_idx = (ctx.get_frame_desc().index & 0x1) as usize;
        let group = self.bind_groups.bilateral_cleanup.get(
            render_attribs.device,
            tech,
            "ComputeBilateralCleanup",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ctx.get_camera_attribs_cb().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.constant_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: texture(render_attribs.depth_buffer_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: texture(render_attribs.normal_buffer_srv),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: texture(&r.roughness),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: texture(&r.radiance_history[curr_frame_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: texture(&r.variance_history[curr_frame_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: texture(&r.denoiser_tiles),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: texture(&r.depth_stencil_mask),
                },
            ],
        );
        draw_pass(
            render_attribs.device_context,
            "ComputeBilateralCleanup",
            &[&r.output],
            Some(&[wgpu::Color::TRANSPARENT]),
            Some(DepthStencil::ReadOnly(&r.depth_stencil_mask)),
            tech,
            group,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("ComputeBilateralCleanup")),
        );
    }

    fn compute_placeholder_texture(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let output = &self.resources().output;
        render_attribs.post_fx_context.clear_render_target(
            &mut TextureOperationAttribs {
                device: render_attribs.device,
                device_context: render_attribs.device_context,
                timestamp_writes: None,
            },
            output,
            [0.0, 0.0, 0.0, 0.0],
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "ssr_roughness_tests.rs"]
mod roughness_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "ssr_temporal_neighborhood_tests.rs"]
mod temporal_neighborhood_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "ssr_followed_surface_tests.rs"]
mod followed_surface_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "ssr_surface_discard_tests.rs"]
mod surface_discard_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "ssr_intersection_tests.rs"]
mod intersection_tests;
