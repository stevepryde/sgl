//! Port of DiligentFX `PostProcess/ScreenSpaceReflection/{interface/ScreenSpaceReflection.hpp,
//! src/ScreenSpaceReflection.cpp}` (revision
//! f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright 2023-2026 Diligent
//! Graphics LLC, licensed under the Apache License, Version 2.0
//! (vendor/DiligentFX/License.txt). Modified: rewritten in Rust over wgpu;
//! origins and implementation notes are recorded in PROVENANCE.md.
//!
//! Implements [screen-space reflection post-process effect](https://github.com/DiligentGraphics/DiligentFX/tree/master/PostProcess/ScreenSpaceReflection).
use crate::post_fx_context::{
    self, BlueNoiseDimension, ComputeRun, PostFXContext, TextureOperationAttribs, Workgroups,
};
use crate::render_technique::{
    InPlace, KeptBindGroups, Pipelines, PostFXRenderTechnique, Resource, create_shader,
};
use crate::structures::{CameraAttribs, ScreenSpaceReflectionAttribs};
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
    /// Shader resource view of the source roughness buffer. A negative
    /// roughness marks a pixel the effect leaves out: it traces no ray and
    /// its reflection is zero (PROVENANCE.md DFX-71).
    pub material_buffer_srv: &'a wgpu::TextureView,
    /// Shader resource view of the motion vectors, in four channels (such
    /// as `Rgba16Float`): NDC motion (current − previous) in XY, or motion
    /// `ScreenSpaceReflectionAttribs::motion_scale` scales to it, Z the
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
    /// The depth hierarchy's mips 1 to 3 (mip 0 is the scene depth buffer).
    ComputeHierarchicalDepthBuffer,
    /// Its mips 4 to 6.
    ComputeHierarchicalDepthBufferTail,
    ComputeStencilMaskAndExtractRoughness,
    ListHalfResolutionRayTiles,
    ComputeIntersection,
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
    /// `attribs.far_plane_depth`'s plane in the previous camera's device
    /// depth (DFX-71).
    prev_far_plane_depth: f32,
    padding: [u32; 2],
}

const _: () = assert!(size_of::<SsrConstants>().is_multiple_of(16));

impl SsrConstants {
    fn new(
        attribs: ScreenSpaceReflectionAttribs,
        width: u32,
        height: u32,
        mip_count: u32,
        prev_far_plane_depth: f32,
    ) -> Self {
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
            prev_far_plane_depth,
            padding: [0; 2],
        }
    }
}

/// PROVENANCE.md DFX-71: the plane `far_plane_depth` short of the depth
/// buffer's own far plane under `curr`, likewise under `prev`.
fn previous_far_plane_depth(
    far_plane_depth: f32,
    curr: &CameraAttribs,
    prev: &CameraAttribs,
    reverse_depth: bool,
) -> f32 {
    // The depth buffer's own far plane is every camera's.
    if far_plane_depth <= 0.0 {
        return 0.0;
    }
    let short_of_far = |depth: f64| if reverse_depth { depth } else { 1.0 - depth };
    let element = |camera: &CameraAttribs, index: usize| f64::from(camera.m_proj[index]);
    // DepthToCameraZ and CameraZToDepth (ShaderUtilities.wgsl).
    let depth = short_of_far(f64::from(far_plane_depth));
    let camera_z = (element(curr, 14) - depth * element(curr, 15))
        / (depth * element(curr, 11) - element(curr, 10));
    let prev_depth = (element(prev, 10) * camera_z + element(prev, 14))
        / (element(prev, 11) * camera_z + element(prev, 15));
    short_of_far(prev_depth).max(0.0) as f32
}

const DEPTH_HIERARCHY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// DFX-29, DFX-73: the side of a tile in pixels, the shaders'
/// `SSR_TILE_SIZE`, as the macro gives it (DFX-67: no string is made per
/// frame).
const TILE_SIZE_MACRO: &str = "8";
const TILE_SIZE: u32 = match u32::from_str_radix(TILE_SIZE_MACRO, 10) {
    Ok(size) => size,
    Err(_) => panic!("SSR_TILE_SIZE is a number"),
};
const RADIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compact storage formats (`Rg8Unorm` mask, `R8Unorm` source motion
/// disagreement, `R16Float` hardware-filterable variance history) when the
/// device grants `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, else core
/// WebGPU storage formats (`Rgba8Unorm`, `R32Float`, `R32Float`).
#[derive(Clone, Copy)]
struct CompactFormats {
    enabled: bool,
    mask: wgpu::TextureFormat,
    source_motion_disagreement: wgpu::TextureFormat,
    variance: wgpu::TextureFormat,
}

impl CompactFormats {
    fn for_device(device: &wgpu::Device) -> Self {
        if device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            Self {
                enabled: true,
                mask: wgpu::TextureFormat::Rg8Unorm,
                source_motion_disagreement: wgpu::TextureFormat::R8Unorm,
                variance: wgpu::TextureFormat::R16Float,
            }
        } else {
            Self {
                enabled: false,
                mask: wgpu::TextureFormat::Rgba8Unorm,
                source_motion_disagreement: wgpu::TextureFormat::R32Float,
                variance: wgpu::TextureFormat::R32Float,
            }
        }
    }
}

/// A list of 8x8 tiles and the arguments of a dispatch of a workgroup a
/// tile (PROVENANCE.md DFX-73), which a pass writes (`ListTile`,
/// SSR_TileLists.wgsl) after `clear`.
struct TileList {
    tiles: wgpu::Buffer,
    dispatch: wgpu::Buffer,
}

/// The size of a dispatch's arguments: three counts.
const DISPATCH_ARGUMENTS_SIZE: u64 = 12;

impl TileList {
    fn new(device: &wgpu::Device, name: &str, capacity: u32) -> Self {
        Self {
            // The count, then the tiles.
            tiles: tile_buffer(device, name, capacity + 1),
            dispatch: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: DISPATCH_ARGUMENTS_SIZE,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        }
    }

    /// Empties the list: no tile, and a dispatch of no workgroup.
    fn clear(&self, device_context: &mut wgpu::CommandEncoder) {
        device_context.clear_buffer(&self.tiles, 0, Some(size_of::<u32>() as u64));
        device_context.clear_buffer(&self.dispatch, 0, None);
    }
}

/// A storage buffer of `words` `u32`s, zero at first. COPY_SRC lets tests
/// read the lists, as callers may the textures.
fn tile_buffer(device: &wgpu::Device, name: &str, words: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size: u64::from(words) * size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// `DenoiserTilesConstants` (SSR_ComputeDenoiserTiles.wgsl).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DenoiserTilesConstants {
    tiles: [i32; 2],
    history: u32,
    padding: u32,
}

/// `RESOURCE_IDENTIFIER_*` internal resources, created by `prepare_resources`.
struct Resources {
    depth_hierarchy: wgpu::TextureView,
    /// A view per stored mip (logical mips 1..DEPTH_HIERARCHY_MIPS), then a
    /// dummy texture for each mip the frame size lacks: WebGPU binds no texture
    /// at two writable bindings.
    depth_hierarchy_mips: [wgpu::TextureView; DEPTH_HIERARCHY_MIPS - 1],
    /// The roughness and the eligibility mask (DFX-72).
    mask: wgpu::TextureView,
    radiance: wgpu::TextureView,
    ray_direction_pdf: wgpu::TextureView,
    source_motion_disagreement: wgpu::TextureView,
    /// DFX-73: the tiles of rays that hold a pixel to trace.
    ray_tiles: TileList,
    /// Per tile of rays, whether `radiance` and `ray_direction_pdf` hold
    /// anything but zeros in it.
    ray_tiles_held: wgpu::Buffer,
    /// DFX-29: per denoiser tile, whether a ray in it found a confident hit.
    denoiser_tile_hits: wgpu::Buffer,
    /// DFX-29: the tiles a hit reaches, and those retiring (DFX-73).
    denoiser_tiles: TileList,
    /// Per denoiser tile, which textures hold an active frame's contents.
    denoiser_tiles_held: wgpu::Buffer,
    /// `DenoiserTilesConstants` for each half of the histories.
    denoiser_tiles_constants: [wgpu::Buffer; 2],
    resolved_radiance: wgpu::TextureView,
    /// The variance, the source's motion disagreement and the resolved depth.
    resolved_variance_depth: wgpu::TextureView,
    radiance_history: [wgpu::TextureView; 2],
    variance_history: [wgpu::TextureView; 2],
    output: wgpu::TextureView,
}

impl Resources {
    /// No history: what an inactive tile holds, zero radiance and variance
    /// 1 (DFX-51), which a tile that stays inactive is never written.
    fn clear_histories(
        &self,
        post_fx_context: &PostFXContext,
        attribs: &mut TextureOperationAttribs<'_, '_>,
    ) {
        for history in &self.radiance_history {
            post_fx_context.clear_render_target(attribs, history, [0.0; 4]);
        }
        for history in &self.variance_history {
            post_fx_context.clear_render_target(attribs, history, [1.0; 4]);
        }
    }
}

/// PROVENANCE.md DFX-66, DFX-67: each pass's bind groups, kept across
/// executions while what they bind is unchanged, as Diligent's shader
/// resource bindings outlive frames.
#[derive(Default)]
struct BindGroups {
    hierarchical_depth: KeptBindGroups,
    hierarchical_depth_tail: KeptBindGroups,
    stencil_mask: KeptBindGroups,
    half_resolution_ray_tiles: KeptBindGroups,
    intersection: KeptBindGroups,
    dilate_tiles: KeptBindGroups,
    spatial_reconstruction: KeptBindGroups,
    temporal_accumulation: KeptBindGroups,
    bilateral_cleanup: KeptBindGroups,
}

impl BindGroups {
    /// The kept groups.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn groups(&self) -> impl Iterator<Item = &wgpu::BindGroup> {
        [
            &self.hierarchical_depth,
            &self.hierarchical_depth_tail,
            &self.stencil_mask,
            &self.half_resolution_ray_tiles,
            &self.intersection,
            &self.dilate_tiles,
            &self.spatial_reconstruction,
            &self.temporal_accumulation,
            &self.bilateral_cleanup,
        ]
        .into_iter()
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
    depth_hierarchy_mip_count: u32,

    back_buffer_width: u32,
    back_buffer_height: u32,

    feature_flags: FeatureFlags,
    use_reverse_depth: bool,
    formats: CompactFormats,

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
    extra_usage: wgpu::TextureUsages,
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
        // BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
        // COPY_SRC lets callers capture the intermediate results.
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | extra_usage,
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

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

impl ScreenSpaceReflection {
    /// Creates a new instance of the ScreenSpaceReflection class.
    pub fn new(device: &wgpu::Device) -> Self {
        let constants = SsrConstants::new(ScreenSpaceReflectionAttribs::default(), 0, 0, 0, 0.0);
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
            depth_hierarchy_mip_count: 0,
            back_buffer_width: 0,
            back_buffer_height: 0,
            feature_flags: FeatureFlags::NONE,
            use_reverse_depth: false,
            formats: CompactFormats::for_device(device),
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

        let mip_count = compute_mip_levels_count(width, height).min(DEPTH_HIERARCHY_MIPS as u32);
        self.depth_hierarchy_mip_count = mip_count;
        // Mip 0 is read directly from the scene depth buffer; the hierarchy
        // texture stores only mips 1..mip_count.
        let stored_mips = mip_count.saturating_sub(1);
        let depth_hierarchy = texture_2d(
            device,
            "ScreenSpaceReflection::DepthHierarchy",
            (width >> 1).max(1),
            (height >> 1).max(1),
            DEPTH_HIERARCHY_FORMAT,
            stored_mips.max(1),
            wgpu::TextureUsages::empty(),
        );
        // TextureSubresourceViews: index k is logical mip k + 1.
        let depth_hierarchy_mips = std::array::from_fn(|k| {
            let level = k as u32;
            if level < stored_mips {
                depth_hierarchy.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            } else {
                view(&texture_2d(
                    device,
                    "ScreenSpaceReflection::AbsentDepthHierarchyMip",
                    1,
                    1,
                    DEPTH_HIERARCHY_FORMAT,
                    1,
                    wgpu::TextureUsages::empty(),
                ))
            }
        });

        let storage = |name, (width, height), format| {
            view(&texture_2d(
                device,
                name,
                width,
                height,
                format,
                1,
                wgpu::TextureUsages::empty(),
            ))
        };
        // Cleared by a render pass: `reset_history`,
        // `compute_placeholder_texture`.
        let cleared = |name, format| {
            view(&texture_2d(
                device,
                name,
                width,
                height,
                format,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ))
        };
        let full = (width, height);
        let trace = (trace_width, trace_height);
        let ray_tile_count = trace_width.div_ceil(TILE_SIZE) * trace_height.div_ceil(TILE_SIZE);
        let tiles = [width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE)];
        let tile_count = tiles[0] * tiles[1];
        let resources = Resources {
            depth_hierarchy: view(&depth_hierarchy),
            depth_hierarchy_mips,
            mask: storage("ScreenSpaceReflection::Mask", full, self.formats.mask),
            radiance: storage("ScreenSpaceReflection::Radiance", trace, RADIANCE_FORMAT),
            ray_direction_pdf: storage(
                "ScreenSpaceReflection::RayDirectionPDF",
                trace,
                RADIANCE_FORMAT,
            ),
            source_motion_disagreement: storage(
                "ScreenSpaceReflection::SourceMotionDisagreement",
                trace,
                self.formats.source_motion_disagreement,
            ),
            ray_tiles: TileList::new(device, "ScreenSpaceReflection::RayTiles", ray_tile_count),
            ray_tiles_held: tile_buffer(
                device,
                "ScreenSpaceReflection::RayTilesHeld",
                ray_tile_count,
            ),
            denoiser_tile_hits: tile_buffer(
                device,
                "ScreenSpaceReflection::DenoiserTileHits",
                tile_count,
            ),
            denoiser_tiles: TileList::new(
                device,
                "ScreenSpaceReflection::DenoiserTiles",
                tile_count,
            ),
            denoiser_tiles_held: tile_buffer(
                device,
                "ScreenSpaceReflection::DenoiserTilesHeld",
                tile_count,
            ),
            denoiser_tiles_constants: [0, 1].map(|history| {
                use wgpu::util::DeviceExt;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ScreenSpaceReflection::DenoiserTilesConstants"),
                    contents: bytemuck::bytes_of(&DenoiserTilesConstants {
                        tiles: tiles.map(|count| count as i32),
                        history,
                        padding: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            }),
            resolved_radiance: storage(
                "ScreenSpaceReflection::ResolvedRadiance",
                full,
                RADIANCE_FORMAT,
            ),
            resolved_variance_depth: storage(
                "ScreenSpaceReflection::ResolvedVarianceDepth",
                full,
                self.resolved_variance_depth_format(),
            ),
            radiance_history: std::array::from_fn(|_| {
                cleared("ScreenSpaceReflection::RadianceHistory", RADIANCE_FORMAT)
            }),
            variance_history: std::array::from_fn(|_| {
                cleared(
                    "ScreenSpaceReflection::VarianceHistory",
                    self.formats.variance,
                )
            }),
            output: cleared("ScreenSpaceReflection::Output", RADIANCE_FORMAT),
        };
        let mut attribs = TextureOperationAttribs {
            device,
            device_context,
            timestamp_writes: None,
        };
        resources.clear_histories(post_fx_context, &mut attribs);
        post_fx_context.clear_render_target(&mut attribs, &resources.output, [0.0; 4]);
        self.resources = Some(resources);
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
        let all_psos_ready = ssr_ready && render_attribs.post_fx_context.is_psos_ready();
        self.update_constant_buffer(render_attribs, !all_psos_ready);
        self.reset_history(render_attribs);
        if all_psos_ready {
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
            self.clear_tile_lists(render_attribs);
            // DFX-72: every pass below is a dispatch of one run.
            let run = &mut ComputeRun::default();
            self.compute_hierarchical_depth_buffer(render_attribs, run);
            self.compute_stencil_mask_and_extract_roughness(render_attribs, run);
            self.list_half_resolution_ray_tiles(render_attribs, run);
            self.compute_intersection(render_attribs, run);
            self.classify_denoiser_tiles(render_attribs, run);
            self.compute_spatial_reconstruction(render_attribs, run);
            self.compute_temporal_accumulation(render_attribs, run);
            self.compute_bilateral_cleanup(render_attribs, run);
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

    /// Clears the texture `get_ssr_radiance_srv` gives, before `execute`:
    /// for a caller that drew over the last result. `execute` writes only
    /// the tiles that hold a reflection or held one of its own (DFX-73), so
    /// what a caller drew elsewhere would stay. After `prepare_resources`.
    pub fn clear_ssr_radiance(
        &self,
        post_fx_context: &PostFXContext,
        attribs: &mut TextureOperationAttribs<'_, '_>,
    ) {
        post_fx_context.clear_render_target(attribs, &self.resources().output, [0.0; 4]);
    }

    fn resources(&self) -> &Resources {
        prepared(&self.resources)
    }

    // DFX-59: conventional device depths cluster near 1, where binary16
    // loses metres of precision. The temporal pass loads this texture without
    // filtering, so Rgba32Float needs no optional WebGPU features.
    fn resolved_variance_depth_format(&self) -> wgpu::TextureFormat {
        if self.use_reverse_depth {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba32Float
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
        let half_resolution = self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION);
        let resolved_variance_depth_format = self.resolved_variance_depth_format();
        // Ready once every technique has its pipeline (PROVENANCE DFX-2).
        let mut ready = true;
        let flag = |set: bool| if set { "1" } else { "0" };
        let formats = self.formats;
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
            ("SSR_OPTION_COMPACT_FORMATS", flag(formats.enabled)),
            ("SSR_TILE_SIZE", TILE_SIZE_MACRO),
        ];

        let written = |format| Resource::StorageTexture { format };
        let listed = Resource::StorageBuffer { read_only: true };
        let listing = Resource::StorageBuffer { read_only: false };
        let filtered = Resource::Sampler { filtering: true };
        // A list's tiles and dispatch, what its textures hold, and those.
        let ray_tiles = [
            (4, listing),
            (5, listing),
            (6, listing),
            (7, written(RADIANCE_FORMAT)),
            (8, written(RADIANCE_FORMAT)),
        ];
        let mips: [_; 3] = std::array::from_fn(|i| (3 + i as u32, written(DEPTH_HIERARCHY_FORMAT)));

        let mut initialize = |render_tech: RenderTech,
                              name: &'static str,
                              file: &str,
                              entry_point: &'static str,
                              defines: &[(&str, &str)],
                              layout: &[&[(u32, Resource)]]| {
            let tech = self.render_technique(render_tech);
            if !tech.is_initialized_pso() {
                tech.initialize_compute_pso(
                    &*pipelines,
                    device,
                    name,
                    &create_shader(file, entry_point, &[&macros, defines].concat()),
                    &layout.concat(),
                );
            }
            ready &= tech.is_initialized_pso();
        };
        initialize(
            RenderTech::ComputeHierarchicalDepthBuffer,
            "ScreenSpaceReflection::ComputeHierarchicalDepthBuffer",
            "SSR_ComputeHierarchicalDepthBuffer.fx",
            "ComputeHierarchicalDepthBufferCS",
            &[("SSR_HIERARCHY_FIRST", "1")],
            &[
                &[(0, Resource::ConstantBuffer), (1, Resource::DepthTexture)],
                &mips,
            ],
        );
        initialize(
            RenderTech::ComputeHierarchicalDepthBufferTail,
            "ScreenSpaceReflection::ComputeHierarchicalDepthBufferTail",
            "SSR_ComputeHierarchicalDepthBuffer.fx",
            "ComputeHierarchicalDepthBufferCS",
            &[],
            &[
                &[(0, Resource::ConstantBuffer), (1, Resource::Texture)],
                &mips,
            ],
        );
        let mask = [
            (0, Resource::ConstantBuffer),
            (1, Resource::Texture),
            (2, Resource::DepthTexture),
            (3, written(formats.mask)),
        ];
        // DFX-73: at half resolution a pass of its own lists the rays' tiles.
        initialize(
            RenderTech::ComputeStencilMaskAndExtractRoughness,
            "ScreenSpaceReflection::ComputeStencilMaskAndExtractRoughness",
            "SSR_ComputeStencilMaskAndExtractRoughness.fx",
            "ComputeStencilMaskAndExtractRoughnessCS",
            &[],
            &[&mask, if half_resolution { &[] } else { &ray_tiles }],
        );
        if half_resolution {
            initialize(
                RenderTech::ListHalfResolutionRayTiles,
                "ScreenSpaceReflection::ListHalfResolutionRayTiles",
                "SSR_ComputeStencilMaskAndExtractRoughness.fx",
                "ListHalfResolutionRayTilesCS",
                &[("SSR_LISTS_HALF_RESOLUTION", "1")],
                &[
                    &[(0, Resource::FilterableTexture), (1, filtered)],
                    &ray_tiles,
                ],
            );
        }
        initialize(
            RenderTech::ComputeIntersection,
            "ScreenSpaceReflection::ComputeIntersection",
            "SSR_ComputeIntersection.fx",
            "ComputeIntersectionCS",
            &[],
            &[&[
                (0, Resource::ConstantBuffer),
                (1, Resource::ConstantBuffer),
                (2, Resource::Texture),
                (3, Resource::Texture),
                (4, Resource::Texture),
                (5, Resource::Texture),
                (6, Resource::Texture),
                (7, Resource::Texture),
                (8, listed),
                // DFX-65: the caller's previous depth buffer.
                (9, Resource::DepthTexture),
                (10, written(RADIANCE_FORMAT)),
                (11, written(RADIANCE_FORMAT)),
                (12, written(formats.source_motion_disagreement)),
                (13, Resource::DepthTexture),
                (14, listing),
            ]],
        );
        initialize(
            RenderTech::DilateDenoiserTiles,
            "ScreenSpaceReflection::DilateDenoiserTiles",
            "SSR_ComputeDenoiserTiles.fx",
            "DilateDenoiserTilesCS",
            &[],
            &[&[
                (0, Resource::ConstantBuffer),
                (1, Resource::ConstantBuffer),
                (2, listed),
                (3, listing),
                (4, listing),
                (5, listing),
            ]],
        );
        initialize(
            RenderTech::ComputeSpatialReconstruction,
            "ScreenSpaceReflection::ComputeSpatialReconstruction",
            "SSR_ComputeSpatialReconstruction.fx",
            "ComputeSpatialReconstructionCS",
            &[],
            &[&[
                (0, Resource::ConstantBuffer),
                (1, Resource::ConstantBuffer),
                (2, Resource::Texture),
                (3, Resource::Texture),
                (4, Resource::DepthTexture),
                (5, Resource::Texture),
                (6, Resource::Texture),
                (7, listed),
                (8, Resource::Texture),
                (9, written(RADIANCE_FORMAT)),
                (10, written(resolved_variance_depth_format)),
            ]],
        );
        initialize(
            RenderTech::ComputeTemporalAccumulation,
            "ScreenSpaceReflection::ComputeTemporalAccumulation",
            "SSR_ComputeTemporalAccumulation.fx",
            "ComputeTemporalAccumulationCS",
            &[],
            &[&[
                (0, Resource::ConstantBuffer),
                (1, Resource::ConstantBuffer),
                (2, Resource::Texture),
                (3, Resource::Texture),
                (4, Resource::Texture),
                (5, Resource::Texture),
                // DFX-65: the caller's previous depth buffer.
                (7, Resource::DepthTexture),
                (8, Resource::FilterableTexture),
                (
                    9,
                    if formats.enabled {
                        Resource::FilterableTexture
                    } else {
                        Resource::Texture
                    },
                ),
                (10, filtered),
                (12, listed),
                (13, Resource::ConstantBuffer),
                (14, Resource::DepthTexture),
                (15, Resource::Texture),
                (16, written(RADIANCE_FORMAT)),
                (17, written(formats.variance)),
            ]],
        );
        initialize(
            RenderTech::ComputeBilateralCleanup,
            "ScreenSpaceReflection::ComputeBilateralCleanup",
            "SSR_ComputeBilateralCleanup.fx",
            "ComputeBilateralCleanupCS",
            &[],
            &[&[
                (0, Resource::ConstantBuffer),
                (1, Resource::ConstantBuffer),
                (2, Resource::DepthTexture),
                (3, Resource::Texture),
                (4, Resource::Texture),
                (5, Resource::Texture),
                (6, Resource::Texture),
                (7, listed),
                (8, written(RADIANCE_FORMAT)),
            ]],
        );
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
        self.resources().clear_histories(
            render_attribs.post_fx_context,
            &mut TextureOperationAttribs {
                device: render_attribs.device,
                device_context: render_attribs.device_context,
                timestamp_writes: None,
            },
        );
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
        let mip_count = self.depth_hierarchy_mip_count;
        attribs.most_detailed_mip = attribs.most_detailed_mip.min(mip_count.saturating_sub(1));
        // DFX-70: the hierarchy's mips and the cleanup's spatial weights
        // change only with the frame's size and the attributes.
        let constants = SsrConstants::new(
            attribs,
            self.back_buffer_width,
            self.back_buffer_height,
            mip_count,
            previous_far_plane_depth(
                attribs.far_plane_depth,
                render_attribs.post_fx_context.get_curr_camera(),
                render_attribs.post_fx_context.get_prev_camera(),
                self.use_reverse_depth,
            ),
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

    /// Empties the lists and hit flags the passes fill, before their compute
    /// run: a pass clears no buffer.
    fn clear_tile_lists(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let r = prepared(&self.resources);
        r.ray_tiles.clear(render_attribs.device_context);
        r.denoiser_tiles.clear(render_attribs.device_context);
        render_attribs
            .device_context
            .clear_buffer(&r.denoiser_tile_hits, 0, None);
    }

    /// DFX-72: the depth hierarchy's mips 1..top_mip in two dispatches (mip 0
    /// is read directly from the scene depth buffer): mips 1 to 3 from depth,
    /// then mips 4 to 6 from mip 3.
    fn compute_hierarchical_depth_buffer(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        if self.depth_hierarchy_mip_count <= 1 {
            return;
        }
        const NAME: &str = "ComputeHierarchicalDepthBuffer";
        let r = prepared(&self.resources);
        let mips = &r.depth_hierarchy_mips;
        // A workgroup outputs 8x8 texels of its first output level (mip 1 or 4).
        let workgroups = |mip: u32| {
            Workgroups::Direct(
                (self.back_buffer_width >> mip).max(1).div_ceil(8),
                (self.back_buffer_height >> mip).max(1).div_ceil(8),
            )
        };
        let tech =
            &self.render_tech[&self.technique_key(RenderTech::ComputeHierarchicalDepthBuffer)];
        let group = self.bind_groups.hierarchical_depth.get(
            render_attribs.device,
            tech,
            NAME,
            &[
                entry(0, self.constant_buffer.as_entire_binding()),
                entry(1, texture(render_attribs.depth_buffer_srv)),
                entry(3, texture(&mips[0])),
                entry(4, texture(&mips[1])),
                entry(5, texture(&mips[2])),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            workgroups(1),
        );
        if self.depth_hierarchy_mip_count <= 4 {
            return;
        }
        let tech =
            &self.render_tech[&self.technique_key(RenderTech::ComputeHierarchicalDepthBufferTail)];
        let group = self.bind_groups.hierarchical_depth_tail.get(
            render_attribs.device,
            tech,
            NAME,
            &[
                entry(0, self.constant_buffer.as_entire_binding()),
                entry(1, texture(&mips[2])),
                entry(3, texture(&mips[3])),
                entry(4, texture(&mips[4])),
                entry(5, texture(&mips[5])),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            workgroups(4),
        );
    }

    /// The mask and roughness of every pixel (DFX-21, DFX-72), and at full
    /// resolution the list of the rays' tiles (DFX-73).
    fn compute_stencil_mask_and_extract_roughness(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        const NAME: &str = "ComputeStencilMaskAndExtractRoughness";
        let tech = &self.render_tech
            [&self.technique_key(RenderTech::ComputeStencilMaskAndExtractRoughness)];
        let r = prepared(&self.resources);
        // On the stack (DFX-67), the rays' tiles last: the pass lists them
        // at full resolution only.
        let entries = [
            entry(0, self.constant_buffer.as_entire_binding()),
            entry(1, texture(render_attribs.material_buffer_srv)),
            entry(2, texture(render_attribs.depth_buffer_srv)),
            entry(3, texture(&r.mask)),
            entry(4, r.ray_tiles.tiles.as_entire_binding()),
            entry(5, r.ray_tiles.dispatch.as_entire_binding()),
            entry(6, r.ray_tiles_held.as_entire_binding()),
            entry(7, texture(&r.radiance)),
            entry(8, texture(&r.ray_direction_pdf)),
        ];
        let entries = if self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION) {
            &entries[..4]
        } else {
            &entries[..]
        };
        let group = self
            .bind_groups
            .stencil_mask
            .get(render_attribs.device, tech, NAME, entries);
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            Workgroups::Direct(
                self.back_buffer_width.div_ceil(TILE_SIZE),
                self.back_buffer_height.div_ceil(TILE_SIZE),
            ),
        );
    }

    /// DFX-73: the list of the rays' tiles at half resolution, in place of
    /// upstream's half-resolution mask (`ComputeDownsampledStencilMask`).
    fn list_half_resolution_ray_tiles(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        if !self.feature_flags.contains(FeatureFlags::HALF_RESOLUTION) {
            return;
        }
        const NAME: &str = "ComputeDownsampledStencilMask";
        let tech = &self.render_tech[&self.technique_key(RenderTech::ListHalfResolutionRayTiles)];
        let r = prepared(&self.resources);
        let group = self.bind_groups.half_resolution_ray_tiles.get(
            render_attribs.device,
            tech,
            NAME,
            &[
                entry(0, texture(&r.mask)),
                entry(1, wgpu::BindingResource::Sampler(&self.linear_clamp)),
                entry(4, r.ray_tiles.tiles.as_entire_binding()),
                entry(5, r.ray_tiles.dispatch.as_entire_binding()),
                entry(6, r.ray_tiles_held.as_entire_binding()),
                entry(7, texture(&r.radiance)),
                entry(8, texture(&r.ray_direction_pdf)),
            ],
        );
        let rays = r.radiance.texture().size();
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            Workgroups::Direct(
                rays.width.div_ceil(TILE_SIZE),
                rays.height.div_ceil(TILE_SIZE),
            ),
        );
    }

    fn compute_intersection(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        const NAME: &str = "ComputeIntersection";
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeIntersection)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        let group = self.bind_groups.intersection.get(
            render_attribs.device,
            tech,
            NAME,
            &[
                entry(0, ctx.get_camera_attribs_cb().as_entire_binding()),
                entry(1, self.constant_buffer.as_entire_binding()),
                entry(2, texture(render_attribs.color_buffer_srv)),
                entry(3, texture(render_attribs.normal_buffer_srv)),
                entry(4, texture(&r.mask)),
                entry(5, texture(render_attribs.motion_vectors_srv)),
                entry(
                    6,
                    texture(ctx.get_2d_blue_noise_srv(BlueNoiseDimension::Xy)),
                ),
                entry(7, texture(&r.depth_hierarchy)),
                entry(8, r.ray_tiles.tiles.as_entire_binding()),
                entry(9, texture(ctx.get_previous_depth())),
                entry(10, texture(&r.radiance)),
                entry(11, texture(&r.ray_direction_pdf)),
                entry(12, texture(&r.source_motion_disagreement)),
                entry(13, texture(render_attribs.depth_buffer_srv)),
                entry(14, r.denoiser_tile_hits.as_entire_binding()),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            Workgroups::Indirect(&r.ray_tiles.dispatch),
        );
    }

    /// DFX-29: dilates the per-tile hit flags written by `ComputeIntersection`
    /// into the denoiser's indirect tile list. Timed with spatial
    /// reconstruction, the first pass to use them.
    fn classify_denoiser_tiles(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        const NAME: &str = "DenoiserTiles";
        let r = prepared(&self.resources);
        let history = (render_attribs.post_fx_context.get_frame_desc().index & 0x01) as usize;
        let constants = &r.denoiser_tiles_constants[history];
        // An invocation a tile, 8x8 a workgroup.
        let workgroups = Workgroups::Direct(
            self.back_buffer_width.div_ceil(TILE_SIZE).div_ceil(8),
            self.back_buffer_height.div_ceil(TILE_SIZE).div_ceil(8),
        );
        let dilate = &self.render_tech[&self.technique_key(RenderTech::DilateDenoiserTiles)];
        let group = self.bind_groups.dilate_tiles.get(
            render_attribs.device,
            dilate,
            NAME,
            &[
                entry(0, constants.as_entire_binding()),
                entry(1, self.constant_buffer.as_entire_binding()),
                entry(2, r.denoiser_tile_hits.as_entire_binding()),
                entry(3, r.denoiser_tiles.tiles.as_entire_binding()),
                entry(4, r.denoiser_tiles.dispatch.as_entire_binding()),
                entry(5, r.denoiser_tiles_held.as_entire_binding()),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            "SpatialReconstruction",
            dilate,
            group,
            workgroups,
        );
    }

    fn compute_spatial_reconstruction(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        const NAME: &str = "SpatialReconstruction";
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeSpatialReconstruction)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        let group = self.bind_groups.spatial_reconstruction.get(
            render_attribs.device,
            tech,
            NAME,
            &[
                entry(0, ctx.get_camera_attribs_cb().as_entire_binding()),
                entry(1, self.constant_buffer.as_entire_binding()),
                entry(2, texture(&r.mask)),
                entry(3, texture(render_attribs.normal_buffer_srv)),
                entry(4, texture(render_attribs.depth_buffer_srv)),
                entry(5, texture(&r.ray_direction_pdf)),
                entry(6, texture(&r.radiance)),
                entry(7, r.denoiser_tiles.tiles.as_entire_binding()),
                entry(8, texture(&r.source_motion_disagreement)),
                entry(9, texture(&r.resolved_radiance)),
                entry(10, texture(&r.resolved_variance_depth)),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            Workgroups::Indirect(&r.denoiser_tiles.dispatch),
        );
    }

    fn compute_temporal_accumulation(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        const NAME: &str = "ComputeTemporalAccumulation";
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
            NAME,
            &[
                entry(0, ctx.get_camera_attribs_cb().as_entire_binding()),
                entry(1, self.constant_buffer.as_entire_binding()),
                entry(2, texture(render_attribs.motion_vectors_srv)),
                entry(3, texture(&r.resolved_variance_depth)),
                entry(4, texture(&r.mask)),
                entry(5, texture(&r.resolved_radiance)),
                entry(7, texture(ctx.get_previous_depth())),
                entry(8, texture(&r.radiance_history[prev_frame_idx])),
                entry(9, texture(&r.variance_history[prev_frame_idx])),
                entry(10, wgpu::BindingResource::Sampler(&self.linear_clamp)),
                entry(12, r.denoiser_tiles.tiles.as_entire_binding()),
                entry(13, self.history_reset_buffer.as_entire_binding()),
                entry(14, texture(render_attribs.depth_buffer_srv)),
                entry(15, texture(render_attribs.normal_buffer_srv)),
                entry(16, texture(&r.radiance_history[curr_frame_idx])),
                entry(17, texture(&r.variance_history[curr_frame_idx])),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            Workgroups::Indirect(&r.denoiser_tiles.dispatch),
        );
    }

    fn compute_bilateral_cleanup(
        &mut self,
        render_attribs: &mut RenderAttributes<'_, '_>,
        run: &mut ComputeRun,
    ) {
        const NAME: &str = "ComputeBilateralCleanup";
        let tech = &self.render_tech[&self.technique_key(RenderTech::ComputeBilateralCleanup)];
        let r = prepared(&self.resources);
        let ctx = &*render_attribs.post_fx_context;
        let curr_frame_idx = (ctx.get_frame_desc().index & 0x1) as usize;
        let group = self.bind_groups.bilateral_cleanup.get(
            render_attribs.device,
            tech,
            NAME,
            &[
                entry(0, ctx.get_camera_attribs_cb().as_entire_binding()),
                entry(1, self.constant_buffer.as_entire_binding()),
                entry(2, texture(render_attribs.depth_buffer_srv)),
                entry(3, texture(render_attribs.normal_buffer_srv)),
                entry(4, texture(&r.mask)),
                entry(5, texture(&r.radiance_history[curr_frame_idx])),
                entry(6, texture(&r.variance_history[curr_frame_idx])),
                entry(7, r.denoiser_tiles.tiles.as_entire_binding()),
                entry(8, texture(&r.output)),
            ],
        );
        run.dispatch(
            render_attribs.device_context,
            render_attribs.pass_timestamps,
            NAME,
            tech,
            group,
            Workgroups::Indirect(&r.denoiser_tiles.dispatch),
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
