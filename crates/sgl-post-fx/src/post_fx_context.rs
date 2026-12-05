//! Port of DiligentFX `PostProcess/Common/{interface/PostFXContext.hpp,
//! src/PostFXContext.cpp}` (revision
//! f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright 2024-2026 Diligent
//! Graphics LLC, licensed under the Apache License, Version 2.0
//! (vendor/DiligentFX/License.txt). Modified: rewritten in Rust over wgpu;
//! origins and implementation notes are recorded in PROVENANCE.md.
//!
//! Per-frame resources shared by the post effects: the camera constant buffer,
//! the blue-noise textures, the depth reprojected into the previous frame and
//! the previous frame's depth, which is the caller's buffer (PROVENANCE.md
//! DFX-65). TAA finds the closest motion vectors itself (PROVENANCE.md
//! DFX-13).
use crate::render_technique::{
    DepthStencilStateDesc, InPlace, KeptBindGroups, Pipelines, PostFXRenderTechnique, Resource,
    Shader, create_shader,
};
use crate::structures::CameraAttribs;
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// `PostFXContext::FEATURE_FLAGS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FeatureFlags(pub u32);

impl FeatureFlags {
    pub const NONE: Self = Self(0);
    pub const REVERSED_DEPTH: Self = Self(1 << 0);
    /// An R16Unorm reprojected depth, to whose steps the effects round the
    /// previous depth they load (PROVENANCE.md DFX-65). The device needs
    /// `TEXTURE_FORMAT_16BIT_NORM`, `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`
    /// and an adapter that renders to R16Unorm.
    pub const HALF_PRECISION_DEPTH: Self = Self(1 << 1);
    pub const TEMPORAL_UPSCALING: Self = Self(1 << 2);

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

/// `PostFXContext::FrameDesc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameDesc {
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub output_width: u32,
    pub output_height: u32,
}

/// Timestamp writes for a pass, by the name of the `ScopedDebugGroup` that
/// wraps it upstream: where a profiler reads per-pass GPU time.
pub type PassTimestamps<'a> =
    dyn Fn(&'static str) -> Option<wgpu::RenderPassTimestampWrites<'a>> + 'a;

/// `PostFXContext::RenderAttributes`. The device context is the encoder the
/// passes record into and the queue that uploads constants.
pub struct RenderAttributes<'a, 'p> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub device_context: &'a mut wgpu::CommandEncoder,
    pub curr_depth_buffer_srv: &'a wgpu::TextureView,
    /// The previous frame's depth buffer, a depth-format view the effects
    /// bind as it is (PROVENANCE.md DFX-65): its contents must stay the
    /// previous frame's until the effects that follow this `execute` have
    /// run.
    pub prev_depth_buffer_srv: &'a wgpu::TextureView,
    pub curr_camera: Option<&'a CameraAttribs>,
    pub prev_camera: Option<&'a CameraAttribs>,
    /// Two `CameraAttribs`, current then previous, used instead of
    /// `curr_camera` and `prev_camera`. The context only reads this buffer;
    /// subsequent frames may switch back to inline cameras.
    pub camera_attribs_cb: Option<&'a wgpu::Buffer>,
    /// Per-pass timestamps (the upstream debug groups), when profiling.
    pub pass_timestamps: Option<&'a PassTimestamps<'p>>,
}

/// `PostFXContext::TextureOperationAttribs`.
pub struct TextureOperationAttribs<'a, 'p> {
    pub device: &'a wgpu::Device,
    pub device_context: &'a mut wgpu::CommandEncoder,
    /// Timestamp writes for the operation's pass, when profiling (the
    /// caller's debug group).
    pub timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'p>>,
}

/// `PostFXContext::BLUE_NOISE_DIMENSION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlueNoiseDimension {
    Xy = 0,
    Zw = 1,
}

/// `PostFXContext::SupportedDeviceFeatures`: fixed for wgpu (PROVENANCE.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupportedDeviceFeatures {
    pub transition_subresources: bool,
    pub texture_subresource_views: bool,
    pub copy_depth_to_color: bool,
    /// Indicates whether the Base Vertex is added to the VertexID in the vertex shader.
    pub shader_base_vertex_offset: bool,
}

/// `PostFXContext::CreateInfo`. `EnableAsyncCreation` and `PackMatrixRowMajor`
/// have no wgpu counterpart (PROVENANCE.md).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreateInfo {
    pub transition_duration: f32,
}

impl Default for CreateInfo {
    fn default() -> Self {
        Self {
            transition_duration: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RenderTech {
    ComputeBlueNoiseTexture,
    ComputeReprojectedDepth,
    CopyDepth,
    CopyColor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RenderTechniqueKey {
    render_tech: RenderTech,
    feature_flags: FeatureFlags,
    texture_format: Option<wgpu::TextureFormat>,
}

/// `Sobol_256d` of DiligentFX's
/// `SamplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp.cpp`,
/// an Owen-scrambled Sobol sequence of 256 samples of 256 dimensions, as
/// `scripts/blue-noise-tables.ts` writes it from the vendored source.
const SOBOL_256D: &[u8; 256] = include_bytes!("blue_noise/sobol_256d.bin");

/// `ScramblingTile` of the same source: 128 × 128 pixels of an 8-byte key.
const SCRAMBLING_TILE: &[u8; 128 * 128 * 8] = include_bytes!("blue_noise/scrambling_tile.bin");

pub struct PostFXContext {
    settings: CreateInfo,
    supported_features: SupportedDeviceFeatures,
    frame_desc: FrameDesc,
    feature_flags: FeatureFlags,
    pso_ready: bool,
    render_tech: HashMap<RenderTechniqueKey, PostFXRenderTechnique>,
    /// Who creates the techniques' pipelines.
    pipelines: Pipelines,
    vs_copy_texture: Shader,

    sobol_buffer: wgpu::TextureView,
    scrambling_tile_buffer: wgpu::TextureView,
    blue_noise_textures: [wgpu::TextureView; 2],
    /// Whether the blue-noise textures hold the frame's noise: drawn where
    /// an effect first asks for it after `execute` (PROVENANCE.md DFX-65).
    blue_noise_computed: bool,
    owned_constant_buffer: Option<wgpu::Buffer>,
    caller_constant_buffer: Option<wgpu::Buffer>,
    reprojected_depth: Option<wgpu::TextureView>,
    /// The caller's previous depth buffer of the latest `execute`.
    previous_depth: Option<wgpu::TextureView>,
    point_clamp: wgpu::Sampler,
    linear_clamp: wgpu::Sampler,
    /// The passes' kept bind groups (PROVENANCE.md DFX-67): the blue
    /// noise's, the reprojected depth's, and the copies', by technique.
    blue_noise_groups: KeptBindGroups,
    reprojected_depth_groups: KeptBindGroups,
    copy_groups: HashMap<RenderTechniqueKey, KeptBindGroups>,
}

fn texture_2d(
    device: &wgpu::Device,
    name: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(name),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&Default::default())
}

impl PostFXContext {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, ci: CreateInfo) -> Self {
        let upload = |name, width, height, data: &[u8]| {
            // We use RESOURCE_DIM_TEX_2D, because WebGL doesn't support glTexStorage1D()
            view(&device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some(name),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Uint,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                data,
            ))
        };
        let blue_noise = || {
            view(&texture_2d(
                device,
                "PostFXContext::BlueNoiseTexture",
                128,
                128,
                wgpu::TextureFormat::Rg8Unorm,
            ))
        };
        let sampler = |name, filter, mipmap_filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(name),
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter,
                ..Default::default()
            })
        };
        Self {
            settings: ci,
            // wgpu transitions resources itself, always has texture
            // subresource views, cannot copy depth to color and adds the base
            // vertex to vertex_index.
            supported_features: SupportedDeviceFeatures {
                transition_subresources: false,
                texture_subresource_views: true,
                copy_depth_to_color: false,
                shader_base_vertex_offset: true,
            },
            frame_desc: FrameDesc::default(),
            feature_flags: FeatureFlags::NONE,
            pso_ready: false,
            render_tech: HashMap::new(),
            pipelines: Arc::new(InPlace),
            vs_copy_texture: create_shader("PostFXContext_ScreenTriangleVS", "main", &[]),
            sobol_buffer: upload("PostFXContext::SobolBuffer", 256, 1, SOBOL_256D),
            scrambling_tile_buffer: upload(
                "PostFXContext::ScramblingTileBuffer",
                128 * 4,
                128 * 2,
                SCRAMBLING_TILE,
            ),
            blue_noise_textures: [blue_noise(), blue_noise()],
            blue_noise_computed: false,
            owned_constant_buffer: None,
            caller_constant_buffer: None,
            reprojected_depth: None,
            previous_depth: None,
            point_clamp: sampler(
                "Sam_PointClamp",
                wgpu::FilterMode::Nearest,
                wgpu::MipmapFilterMode::Nearest,
            ),
            linear_clamp: sampler(
                "Sam_LinearClamp",
                wgpu::FilterMode::Linear,
                wgpu::MipmapFilterMode::Linear,
            ),
            blue_noise_groups: KeptBindGroups::default(),
            reprojected_depth_groups: KeptBindGroups::default(),
            copy_groups: HashMap::new(),
        }
    }

    /// Gives the effect's techniques another pipeline compiler than
    /// `InPlace` (`render_technique::PipelineCompiler`), before its first
    /// `execute`.
    pub fn set_pipeline_compiler(&mut self, pipelines: Pipelines) {
        self.pipelines = pipelines;
    }

    /// Records the latest frame description, rebuilding the render-size
    /// reprojected depth only when its dimensions or format change.
    pub fn prepare_resources(
        &mut self,
        device: &wgpu::Device,
        desc: &FrameDesc,
        feature_flags: FeatureFlags,
    ) {
        self.feature_flags = feature_flags;

        let depth_format = if feature_flags.contains(FeatureFlags::HALF_PRECISION_DEPTH) {
            wgpu::TextureFormat::R16Unorm
        } else {
            wgpu::TextureFormat::R32Float
        };
        // Upstream compares only the size; a toggled HALF_PRECISION_DEPTH
        // must recreate the depth too, or the pipeline keyed by the new
        // flags targets the old format (PROVENANCE.md DFX-1).
        let resources_match = self.frame_desc.width == desc.width
            && self.frame_desc.height == desc.height
            && self
                .reprojected_depth
                .as_ref()
                .is_some_and(|depth| depth.texture().format() == depth_format);
        // Output-only changes describe this frame without changing the
        // render-size resources (unlike upstream's early return).
        self.frame_desc = *desc;
        if resources_match {
            return;
        }
        // PROVENANCE.md DFX-67: the caller's buffers of another size go
        // with the groups that bind them.
        self.forget_inputs();

        let (width, height) = (self.frame_desc.width, self.frame_desc.height);
        self.reprojected_depth = Some(view(&texture_2d(
            device,
            "PostFXContext::ReprojectedDepth",
            width,
            height,
            depth_format,
        )));
    }

    pub fn execute(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        self.caller_constant_buffer = render_attribs.camera_attribs_cb.cloned();
        if self.caller_constant_buffer.is_none() {
            let curr = render_attribs
                .curr_camera
                .expect("RenderAttribs.pCurrCamera must not be null");
            let prev = render_attribs
                .prev_camera
                .expect("RenderAttribs.pPrevCamera must not be null");
            let buffer = self.owned_constant_buffer.get_or_insert_with(|| {
                render_attribs
                    .device
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("PostFXContext::CameraAttibsConstantBuffer"),
                        size: 2 * size_of::<CameraAttribs>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
            });
            render_attribs
                .queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&[*curr, *prev]));
        }

        // PROVENANCE.md DFX-65: the effects read the caller's previous depth
        // buffer, and the frame's blue noise is drawn where an effect asks
        // for it (`compute_blue_noise_texture`).
        self.previous_depth = Some(render_attribs.prev_depth_buffer_srv.clone());
        self.blue_noise_computed = false;

        self.pso_ready = self.prepare_shaders_and_pso(render_attribs.device, self.feature_flags);

        if self.pso_ready {
            self.compute_reprojected_depth(render_attribs);
        }
    }

    pub fn is_psos_ready(&self) -> bool {
        self.pso_ready
    }

    /// Lets go of what the context holds of the caller's (PROVENANCE.md
    /// DFX-67): the kept bind groups that bind its buffers, its previous
    /// depth buffer and its camera buffer. A caller whose buffers are
    /// replaced (a resize) and that may not execute again soon calls this
    /// so they are freed; the next `execute` makes what it needs again.
    /// `prepare_resources` does it when the render size changes.
    pub fn forget_inputs(&mut self) {
        self.reprojected_depth_groups.clear();
        self.copy_groups.clear();
        self.previous_depth = None;
        self.caller_constant_buffer = None;
    }

    pub fn get_transition_alpha(&self, elapsed_time: f32) -> f32 {
        if self.settings.transition_duration <= 0.0 {
            return 1.0;
        }

        (elapsed_time / self.settings.transition_duration).clamp(0.0, 1.0)
    }

    /// The blue noise of the frame `compute_blue_noise_texture` last drew.
    pub fn get_2d_blue_noise_srv(&self, dimension: BlueNoiseDimension) -> &wgpu::TextureView {
        &self.blue_noise_textures[dimension as usize]
    }

    pub fn get_reprojected_depth(&self) -> &wgpu::TextureView {
        self.reprojected_depth.as_ref().expect("prepared resources")
    }

    /// The previous frame's depth: the latest `execute`'s
    /// `prev_depth_buffer_srv` itself, a depth texture (PROVENANCE.md
    /// DFX-65).
    pub fn get_previous_depth(&self) -> &wgpu::TextureView {
        self.previous_depth.as_ref().expect("executed context")
    }

    pub fn get_camera_attribs_cb(&self) -> &wgpu::Buffer {
        self.caller_constant_buffer
            .as_ref()
            .or(self.owned_constant_buffer.as_ref())
            .expect("executed context")
    }

    pub fn get_supported_features(&self) -> &SupportedDeviceFeatures {
        &self.supported_features
    }

    pub fn get_feature_flags(&self) -> FeatureFlags {
        self.feature_flags
    }

    /// The description from the latest `prepare_resources` call, including
    /// output dimensions when the render dimensions have not changed.
    pub fn get_frame_desc(&self) -> &FrameDesc {
        &self.frame_desc
    }

    pub fn clear_render_target(
        &self,
        attribs: &mut TextureOperationAttribs<'_, '_>,
        texture: &wgpu::TextureView,
        clear_color: [f32; 4],
    ) {
        let [r, g, b, a] = clear_color.map(f64::from);
        attribs
            .device_context
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("PostFXContext::ClearRenderTarget"),
                timestamp_writes: attribs.timestamp_writes.take(),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: texture,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
    }

    pub fn copy_texture_depth(
        &mut self,
        attribs: &mut TextureOperationAttribs<'_, '_>,
        srv: &wgpu::TextureView,
        rtv: &wgpu::TextureView,
        rtv_format: wgpu::TextureFormat,
    ) {
        self.copy_texture(attribs, RenderTech::CopyDepth, srv, rtv, rtv_format);
    }

    pub fn copy_texture_color(
        &mut self,
        attribs: &mut TextureOperationAttribs<'_, '_>,
        srv: &wgpu::TextureView,
        rtv: &wgpu::TextureView,
        rtv_format: wgpu::TextureFormat,
    ) {
        self.copy_texture(attribs, RenderTech::CopyColor, srv, rtv, rtv_format);
    }

    fn copy_texture(
        &mut self,
        attribs: &mut TextureOperationAttribs<'_, '_>,
        tech: RenderTech,
        srv: &wgpu::TextureView,
        rtv: &wgpu::TextureView,
        rtv_format: wgpu::TextureFormat,
    ) {
        let depth = tech == RenderTech::CopyDepth;
        let key = RenderTechniqueKey {
            render_tech: tech,
            feature_flags: FeatureFlags::NONE,
            texture_format: Some(rtv_format),
        };
        let vs_copy_texture = &self.vs_copy_texture;
        let pipelines = self.pipelines.clone();
        let render_tech = self.render_tech.entry(key).or_default();
        if !render_tech.is_initialized_pso() {
            let ps = create_shader(
                "PostFXContext_CopyTexturePS",
                "main",
                &[("COPY_TEXTURE_DEPTH", if depth { "1" } else { "0" })],
            );
            render_tech.initialize_pso(
                &*pipelines,
                attribs.device,
                if depth {
                    "PostFXContext::CopyTextureDepth"
                } else {
                    "PostFXContext::CopyTextureColor"
                },
                vs_copy_texture,
                &ps,
                &[
                    (
                        0,
                        if depth {
                            Resource::DepthTexture
                        } else {
                            Resource::FilterableTexture
                        },
                    ),
                    (1, Resource::Sampler { filtering: !depth }),
                ],
                &[rtv_format],
                None,
                DepthStencilStateDesc::DisableDepth,
            );
        }
        // Its pipeline is still compiling: the copy is left out.
        if !render_tech.is_initialized_pso() {
            return;
        }
        let group = self.copy_groups.entry(key).or_default().get(
            attribs.device,
            render_tech,
            "PostFXContext::CopyTexture",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(srv),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(if depth {
                        &self.point_clamp
                    } else {
                        &self.linear_clamp
                    }),
                },
            ],
        );
        draw(
            attribs.device_context,
            "PostFXContext::CopyTexture",
            &[rtv],
            render_tech,
            group,
            0..3,
            attribs.timestamp_writes.take(),
        );
    }

    fn render_technique(
        &mut self,
        render_tech: RenderTech,
        feature_flags: FeatureFlags,
    ) -> &mut PostFXRenderTechnique {
        self.render_tech
            .entry(RenderTechniqueKey {
                render_tech,
                feature_flags,
                texture_format: None,
            })
            .or_default()
    }

    fn prepare_shaders_and_pso(
        &mut self,
        device: &wgpu::Device,
        feature_flags: FeatureFlags,
    ) -> bool {
        let pipelines = self.pipelines.clone();
        let vs = || create_shader("FullScreenTriangleVS.fx", "FullScreenTriangleVS", &[]);
        {
            let tech = self.render_technique(RenderTech::ComputeBlueNoiseTexture, feature_flags);
            if !tech.is_initialized_pso() {
                let ps = create_shader(
                    "ComputeBlueNoiseTexture.fx",
                    "ComputeBlueNoiseTexturePS",
                    &[],
                );
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "PreparePostFX::ComputeBlueNoiseTexture",
                    &vs(),
                    &ps,
                    &[(0, Resource::UintTexture), (1, Resource::UintTexture)],
                    &[wgpu::TextureFormat::Rg8Unorm, wgpu::TextureFormat::Rg8Unorm],
                    None,
                    DepthStencilStateDesc::DisableDepth,
                );
            }
        }
        // The target's format, as upstream reads it from the texture.
        let reprojected_depth_format = self.get_reprojected_depth().texture().format();
        {
            let tech = self.render_technique(RenderTech::ComputeReprojectedDepth, feature_flags);
            if !tech.is_initialized_pso() {
                let ps = create_shader(
                    "ComputeReprojectedDepth.fx",
                    "ComputeReprojectedDepthPS",
                    &[],
                );
                tech.initialize_pso(
                    &*pipelines,
                    device,
                    "PreparePostFX::ComputeReprojectedDepth",
                    &vs(),
                    &ps,
                    &[(0, Resource::ConstantBuffer), (1, Resource::DepthTexture)],
                    &[reprojected_depth_format],
                    None,
                    DepthStencilStateDesc::DisableDepth,
                );
            }
        }
        // Ready once every technique has its pipeline (PROVENANCE DFX-2).
        [
            RenderTech::ComputeBlueNoiseTexture,
            RenderTech::ComputeReprojectedDepth,
        ]
        .into_iter()
        .all(|tech| {
            self.render_technique(tech, feature_flags)
                .is_initialized_pso()
        })
    }

    /// Draws the frame's blue noise (`get_2d_blue_noise_srv`), once a frame
    /// however many effects ask: an effect that reads the noise calls this
    /// after `execute` and before its own passes (PROVENANCE.md DFX-65).
    /// Nothing is drawn until the context's pipelines are ready
    /// (`is_psos_ready`). `attribs.timestamp_writes` times the pass (the
    /// `ComputeBlueNoiseTexture` debug group) where it is drawn.
    pub fn compute_blue_noise_texture(&mut self, attribs: &mut TextureOperationAttribs<'_, '_>) {
        if !self.pso_ready || std::mem::replace(&mut self.blue_noise_computed, true) {
            return;
        }
        let device = attribs.device;
        let tech = &self.render_tech[&RenderTechniqueKey {
            render_tech: RenderTech::ComputeBlueNoiseTexture,
            feature_flags: self.feature_flags,
            texture_format: None,
        }];
        let group = self.blue_noise_groups.get(
            device,
            tech,
            "ComputeBlueNoiseTexture",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.sobol_buffer),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.scrambling_tile_buffer),
                },
            ],
        );
        draw(
            attribs.device_context,
            "ComputeBlueNoiseTexture",
            &[&self.blue_noise_textures[0], &self.blue_noise_textures[1]],
            tech,
            group,
            blue_noise_vertices(self.frame_desc.index),
            attribs.timestamp_writes.take(),
        );
    }

    fn compute_reprojected_depth(&mut self, render_attribs: &mut RenderAttributes<'_, '_>) {
        let device = render_attribs.device;
        let tech = &self.render_tech[&RenderTechniqueKey {
            render_tech: RenderTech::ComputeReprojectedDepth,
            feature_flags: self.feature_flags,
            texture_format: None,
        }];
        let camera_attribs_cb = self
            .caller_constant_buffer
            .as_ref()
            .or(self.owned_constant_buffer.as_ref())
            .expect("executed context");
        let group = self.reprojected_depth_groups.get(
            device,
            tech,
            "ComputeReprojectedDepth",
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_attribs_cb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        render_attribs.curr_depth_buffer_srv,
                    ),
                },
            ],
        );
        draw(
            render_attribs.device_context,
            "ComputeReprojectedDepth",
            &[self.reprojected_depth.as_ref().expect("prepared resources")],
            tech,
            group,
            0..3,
            render_attribs
                .pass_timestamps
                .and_then(|timestamps| timestamps("ComputeReprojectedDepth")),
        );
    }
}

/// The most render targets a pass of the effects draws to.
pub(crate) const MAX_RENDER_TARGETS: usize = 3;

/// `SetRenderTargets`, `SetPipelineState`, `CommitShaderResources` and `Draw`
/// without a depth-stencil view, for a draw that covers its targets and
/// discards nothing: one render pass that clears them first, so a tiled
/// renderer loads none of the contents the draw replaces (PROVENANCE.md
/// DFX-65).
pub(crate) fn draw(
    device_context: &mut wgpu::CommandEncoder,
    label: &str,
    rtvs: &[&wgpu::TextureView],
    tech: &PostFXRenderTechnique,
    group: &wgpu::BindGroup,
    vertices: std::ops::Range<u32>,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    assert!(
        rtvs.len() <= MAX_RENDER_TARGETS,
        "{label}: too many targets"
    );
    // On the stack (PROVENANCE.md DFX-67).
    let attachments: [_; MAX_RENDER_TARGETS] = std::array::from_fn(|index| {
        rtvs.get(index).map(|view| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })
    });
    let mut pass = device_context.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments[..rtvs.len()],
        timestamp_writes,
        ..Default::default()
    });
    pass.set_pipeline(tech.pso.as_ref().expect("initialized technique"));
    pass.set_bind_group(0, group, &[]);
    pass.draw(vertices, 0..1);
}

/// The frame indices the blue noise draws cycle through (PROVENANCE.md
/// DFX-44): the period the shader's 2D sequence already has (`& 0xFF`), so
/// its R2 sequence's `f32(Index)` keeps its precision, and the last frame's
/// three vertices fit in `u32`.
const BLUE_NOISE_FRAME_PERIOD: u32 = 256;

/// The blue-noise triangle's vertices for frame `index`
/// (`ShaderBaseVertexOffset`): the frame index reaches the shader as
/// `VertexId / 3`.
fn blue_noise_vertices(index: u32) -> std::ops::Range<u32> {
    let start = 3 * (index % BLUE_NOISE_FRAME_PERIOD);
    start..start + 3
}

#[cfg(test)]
mod tests {
    use super::{SCRAMBLING_TILE, SOBOL_256D, blue_noise_vertices};

    /// The table `name` of the vendored DiligentFX source, parsed from its
    /// text: `static const uint8_t NAME[A * B * ...] = {v, v, ...};`, as many
    /// bytes as it declares.
    fn source_table(name: &str) -> Vec<u8> {
        const SOURCE: &str = include_str!(
            "../vendor/DiligentFX/PostProcess/Common/src/SamplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp.cpp"
        );
        let declaration = format!("static const uint8_t {name}[");
        let start = SOURCE.find(&declaration).expect("table declared") + declaration.len();
        let rest = &SOURCE[start..];
        let size: usize = rest[..rest.find(']').unwrap()]
            .split('*')
            .map(|factor| factor.trim().parse::<usize>().unwrap())
            .product();
        let body = &rest[rest.find('{').unwrap() + 1..rest.find('}').unwrap()];
        let values: Vec<u8> = body
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| value.parse().expect("a byte"))
            .collect();
        assert_eq!(values.len(), size, "{name} holds its declared size");
        values
    }

    // #895: the tables the context uploads are generated bytes in place of
    // the source text it parsed. Plausible defects: the generator drops,
    // reorders, truncates or wraps a value, or writes one table in the
    // other's file. The oracle is the vendored upstream text, parsed here
    // independently of the generator: every entry, exactly.
    #[test]
    fn blue_noise_tables_hold_the_vendored_sources_values() {
        for (name, table) in [
            ("Sobol_256d", SOBOL_256D.as_slice()),
            ("ScramblingTile", SCRAMBLING_TILE.as_slice()),
        ] {
            let expected = source_table(name);
            assert_eq!(table.len(), expected.len(), "{name}");
            if let Some(at) = (0..table.len()).find(|&at| table[at] != expected[at]) {
                panic!(
                    "{name}[{at}] is {}, the source's {}",
                    table[at], expected[at]
                );
            }
        }
    }

    // #346: the frame indices at which `3 × index` wraps to just below
    // `u32::MAX` or past it, and the last index.
    #[test]
    fn blue_noise_draws_three_vertices_at_every_frame_index() {
        for index in [0, 1, 1_431_655_765, 2_863_311_530, u32::MAX] {
            let vertices = blue_noise_vertices(index);
            assert_eq!(vertices.len(), 3, "frame {index}: {vertices:?}");
            // The shader's frame index keeps the frame's low bits.
            assert_eq!((vertices.start / 3) & 0xFF, index & 0xFF, "frame {index}");
        }
        // The period: frame 2^20 draws as frame 2^20 mod 256.
        assert_eq!(
            blue_noise_vertices(1 << 20),
            blue_noise_vertices((1 << 20) % 256)
        );
    }
}
