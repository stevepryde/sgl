//! Offscreen scene targets + sprite/light/composite passes + letterbox blit
//! (PR-1, PR-4, AR-6).
//!
//! One frame is now (R-6):
//!
//! 1. **scene pass** — the world-channel sprites into three MRT targets at
//!    the fixed logical resolution: **albedo** (the base scene, full-bright),
//!    a screen-space **normal** target and a **light-mask** target (see
//!    `sprite.wgsl`).
//! 2. **light passes** — a shadow-mask pass per four shadowed lights, then
//!    one additive accumulation pass over every light (see
//!    [`render::light`](crate::canvas::light)).
//! 3. **composite** — `albedo × (canvas_modulate + light_accum)` into the
//!    **composited** target (Godot add-mode; the identity when unlit).
//! 4. **screen pass** — the screen-channel sprites (UI/HUD) drawn over the
//!    composited target, bypassing lighting entirely.
//! 5. **letterbox blit** — the composited target scaled to the window inside
//!    an aspect-preserving viewport (nearest sampling, fractional scale
//!    allowed; the bars come from the swapchain clear outside the viewport).
//!
//! [`Renderer::render_lit`] runs all five; [`Renderer::render_scene`] runs
//! 1–4. An **unlit frame** under [`LightingSpace::Gamma`] (a white
//! `canvas_modulate` and no lights, or nothing in the world channel) would
//! composite the albedo unchanged, so 1–4 are one pass for it: the world
//! channel and then the screen channel, straight onto the composited
//! target, with the same pixels. A game that produces the canvas picture itself (an SGL3D view, its
//! own passes) renders it into [`Renderer::scene_view`] in place of 1–3,
//! then runs 4 with [`Renderer::render_screen`] and 5 with
//! [`Renderer::blit_scene`], or records both into its own encoder with
//! [`Renderer::encode_screen`] and [`Renderer::encode_blit_scene`] to submit
//! the whole frame once.
//!
//! **Color space** ([`LightingSpace`]): the **composited** target always
//! holds sRGB-encoded 8-bit values ([`SCENE_FORMAT`]), so the screen pass,
//! the blit (which decodes for an sRGB swapchain or copies for a unorm one)
//! and [`Renderer::capture_scene`] never depend on the mode. What differs:
//! - **Gamma** (default, Godot parity — D-8): the albedo target is 8-bit
//!   gamma too, sprites are sampled raw, and the composite multiply-add runs
//!   on gamma values and stores the result unchanged.
//! - **Linear**: the scene pass decodes sprite texels to linear into a
//!   half-float albedo ([`LINEAR_ALBEDO_FORMAT`]), the clear color is
//!   converted to linear, the modulate / light colors are taken as linear,
//!   and the composite multiplies in linear then sRGB-encodes exactly once
//!   into the composited target.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::assets::{Assets, Handle, Texture};
use crate::canvas::camera::Camera;
use crate::canvas::draw::DrawList;
use crate::canvas::gpu::{Context, Frame, Gpu};
use crate::canvas::letterbox::fit_fractional;
use crate::canvas::light::{LightFrame, LightPass};
use crate::canvas::sprite::{MASK_FORMAT, NORMAL_FORMAT, SpritePass, TextureError};
use crate::canvas::{LightingSpace, linear_to_srgb, srgb_to_linear};

/// Format of the composited target (both modes) and of the albedo target
/// under [`LightingSpace::Gamma`]. **Not** `*_Srgb`: the stored bytes are
/// the sRGB-encoded values themselves (Godot's framebuffer, D-8); the blit
/// decodes them for an sRGB swapchain.
pub const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Albedo target format under [`LightingSpace::Linear`]. Half-float rather
/// than 8-bit because linear values need far more precision in the darks
/// than sRGB-encoded ones: sRGB's sixty darkest 8-bit codes decode to
/// linear `0..0.045`, which an 8-bit linear target would collapse into
/// eleven steps — visible posterization once the composite scales it by a
/// dim ambient (shadow-sp's Dark ambient brightness is `0.003`) and the
/// result is re-encoded for display.
pub const LINEAR_ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The albedo target format for a lighting space.
fn albedo_format(space: LightingSpace) -> wgpu::TextureFormat {
    match space {
        LightingSpace::Gamma => SCENE_FORMAT,
        LightingSpace::Linear => LINEAR_ALBEDO_FORMAT,
    }
}

/// The [`LightingSpace::Linear`] composite for one pixel, mirroring
/// `fs_main_linear` in `composite.wgsl`: `albedo × (modulate + accum)` in
/// linear, clamped to `[0, 1]`, then sRGB-encoded once for the 8-bit
/// composited target. (The gamma composite is the same multiply-add stored
/// without encoding.)
#[must_use]
pub fn composite_linear(albedo: [f32; 3], modulate: [f32; 3], accum: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0; 3];
    for i in 0..3 {
        let combined = (albedo[i] * (modulate[i] + accum[i])).clamp(0.0, 1.0);
        out[i] = linear_to_srgb(combined);
    }
    out
}

/// Owns the offscreen targets, the sprite + light passes, the composite, and
/// the letterbox blit.
///
/// The composited target exists from construction. The world channel's MRT
/// targets (albedo, normal, light mask) and the light targets (accumulation,
/// shadow masks) are allocated by the first frame that needs the lit passes,
/// so a renderer that only draws unlit frames (see the module docs), or the
/// screen channel over a game's own picture
/// ([`render_screen`](Self::render_screen)), never holds them.
///
/// **Per-scene resolution (D-26)**: game scenes render at the fixed logical
/// resolution and letterbox-blit up (PR-1, parity-locked). The editor scene
/// calls [`set_target_size`](Self::set_target_size) with the surface size
/// (native-res render; the blit becomes a 1:1 copy) and
/// [`set_ui_scale`](Self::set_ui_scale) so the screen channel lays out in
/// UI points (`physical / ui_scale`, see [`ui_size`](Self::ui_size)). Both
/// default to the game behavior.
pub struct Renderer {
    logical_width: u32,
    logical_height: u32,
    /// The size last asked of [`set_target_size`](Self::set_target_size)
    /// (the window), before the target-size policy: the screen channel
    /// lays out over it even when the target is scaled down.
    requested_size: (u32, u32),
    /// The device's max 2D texture side, captured at init — the hard cap
    /// [`set_target_size`](Self::set_target_size) clamps against.
    max_texture_dim: u32,
    /// Physical pixels per screen-channel layout unit (1.0 = game scenes).
    ui_scale: f32,
    /// The color space the world channel is lit and composited in.
    lighting_space: LightingSpace,
    /// The scene clear color in the albedo target's space (as given in
    /// `Gamma`, converted to linear in `Linear`).
    clear_color: wgpu::Color,
    /// The world channel's MRT targets, from the first lit frame.
    world: Option<WorldTargets>,
    /// Lit scene + UI; what the blit and [`Self::capture_scene`] read.
    composited_texture: wgpu::Texture,
    composited_view: wgpu::TextureView,
    sprites: SpritePass,
    lights: LightPass,
    composite: CompositePass,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_bind_group: wgpu::BindGroup,
}

/// The world channel's MRT targets at one pixel size.
struct WorldTargets {
    /// Base scene target (world channel, full-bright — PR-4).
    albedo: wgpu::TextureView,
    normal: wgpu::TextureView,
    mask: wgpu::TextureView,
}

/// A `width × height` render target, also bindable, with `extra` usages.
fn scene_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | extra,
        view_formats: &[],
    })
}

/// The composited target (lit scene + UI) at `width × height`. Screenshot
/// readback happens from it (AR-9).
fn composited_target(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    scene_target(
        device,
        width,
        height,
        "composited target (sRGB-encoded)",
        SCENE_FORMAT,
        wgpu::TextureUsages::COPY_SRC,
    )
}

/// The world channel's MRT targets at `width × height`; the albedo target
/// takes the lighting `space`'s format.
fn world_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    space: LightingSpace,
) -> WorldTargets {
    let view = |label: &str, format: wgpu::TextureFormat| {
        scene_target(
            device,
            width,
            height,
            label,
            format,
            wgpu::TextureUsages::empty(),
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
    };
    WorldTargets {
        albedo: view("scene albedo target", albedo_format(space)),
        normal: view("scene normal target", NORMAL_FORMAT),
        mask: view("scene light-mask target", MASK_FORMAT),
    }
}

/// Scene-readback failures ([`Renderer::read_scene_async`],
/// [`Renderer::capture_scene`]).
#[derive(Debug)]
pub enum CaptureError {
    /// The GPU readback failed (map/poll error).
    Readback(String),
    /// Encoding or writing the PNG failed.
    Encode(image::ImageError),
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Readback(msg) => write!(f, "scene readback: {msg}"),
            Self::Encode(e) => write!(f, "png encode: {e}"),
        }
    }
}

impl std::error::Error for CaptureError {}

/// The lighting composite: `albedo × (canvas_modulate + light_accum)` over a
/// fullscreen triangle into the composited target, with the fragment entry
/// point of the renderer's [`LightingSpace`] (see `composite.wgsl`).
struct CompositePass {
    pipeline: wgpu::RenderPipeline,
    /// The `vec4` canvas modulate.
    uniform: wgpu::Buffer,
    /// Layout of `bind_group` (kept for [`CompositePass::rebind`]).
    bgl: wgpu::BindGroupLayout,
    /// Uniform + albedo + light accumulation, once the world targets exist.
    bind_group: Option<wgpu::BindGroup>,
}

/// The composite's group-0 bind group over the given albedo/accum views.
fn composite_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    albedo_view: &wgpu::TextureView,
    accum_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(albedo_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(accum_view),
            },
        ],
    })
}

impl CompositePass {
    /// Build the composite pipeline for `space` (its albedo format is read
    /// with `textureLoad`, so one bind group layout — `Float { filterable }`
    /// covers both `Rgba8Unorm` and the filterable `Rgba16Float` — serves
    /// both modes). [`rebind`](Self::rebind) binds its inputs.
    fn new(device: &wgpu::Device, space: LightingSpace) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite uniform"),
            size: size_of::<[f32; 4]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite pipeline layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(match space {
                    LightingSpace::Gamma => "fs_main",
                    LightingSpace::Linear => "fs_main_linear",
                }),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            uniform,
            bgl,
            bind_group: None,
        }
    }

    /// Bind freshly (re)created albedo/accum views.
    fn rebind(
        &mut self,
        device: &wgpu::Device,
        albedo_view: &wgpu::TextureView,
        accum_view: &wgpu::TextureView,
    ) {
        self.bind_group = Some(composite_bind_group(
            device,
            &self.bgl,
            &self.uniform,
            albedo_view,
            accum_view,
        ));
    }

    /// Upload the canvas modulate (as given — sRGB in `Gamma`, linear in
    /// `Linear`).
    fn set_modulate(&self, queue: &wgpu::Queue, modulate: [f32; 4]) {
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&modulate));
    }

    /// Encode the composite into `target` (fully overwritten) and invoke
    /// `after` inside the same render pass (e.g., screen-channel UI draws) to
    /// avoid a tile store/reload on TBDR GPUs. Returns `false` before
    /// [`rebind`](Self::rebind).
    fn run_with(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        after: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) -> bool {
        let Some(bind_group) = &self.bind_group else {
            return false;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("composite pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // Fully overwritten by the fullscreen triangle.
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
        after(&mut pass);
        true
    }

    /// Encode the composite into `target` (fully overwritten); nothing
    /// before [`rebind`](Self::rebind).
    #[cfg(test)]
    fn run(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        self.run_with(encoder, target, |_| {});
    }
}

/// Pixel-area budget for the offscreen scene targets (16.7 Mpx = 4096²).
/// A renderer that lights the world channel owns six full-size targets
/// (albedo/normal/mask/composited at 4 B/px — the albedo 8 B/px under
/// `LightingSpace::Linear` — fp16 light accumulation at 8 B/px, the RGBA8
/// shadow masks at 4 B/px per four shadowed lights — ~32–40 B/px total; one
/// that never draws a lit frame owns the composited target alone), so
/// unbounded native-res rendering scales quadratically:
/// a 5K surface (~14.7 Mpx, ~470–590 MiB) still fits the budget, an 8K one
/// (~33 Mpx, over 1 GiB) does not. See [`clamp_target_size`].
const MAX_TARGET_AREA: u64 = 4096 * 4096;

/// Defensive size policy for [`Renderer::set_target_size`]. Today its only
/// callers pass either the fixed logical size or the device-validated
/// surface size, so this is normally the identity — but a future caller
/// (supersampling, an 8K surface) must degrade gracefully instead of
/// tripping wgpu's max-texture validation or allocating ~1 GiB of targets:
///
/// 1. zero-guard each axis to at least 1 px;
/// 2. above [`MAX_TARGET_AREA`], apply a proportional render scale-down
///    (aspect preserved; the letterbox blit upscales the smaller target to
///    the full surface, so the frame stays correct, just softer);
/// 3. when either axis exceeds the device's max 2D texture dimension
///    (a wgpu validation failure, not a soft error), scale both axes by
///    `max_dim / max(width, height)` so the aspect is preserved and the
///    screen channel keeps laying out over the requested size.
fn clamp_target_size(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let (width, height) = (width.max(1), height.max(1));
    let max_dim = max_dim.max(1);
    let area = u64::from(width) * u64::from(height);
    // One combined scale, floored once, so the two limits never compound
    // rounding error into the aspect.
    let area_scale = ((MAX_TARGET_AREA as f64) / (area as f64)).sqrt();
    let dim_scale = f64::from(max_dim) / f64::from(width.max(height));
    let scale = area_scale.min(dim_scale);
    if scale >= 1.0 {
        return (width, height);
    }
    let axis = |len: u32| ((f64::from(len) * scale) as u32).clamp(1, max_dim);
    (axis(width), axis(height))
}

/// The screen channel's layout for a `target` the window's `requested` size
/// was scaled to: `(layout size in UI points, target pixels per point)`.
/// The blit letterboxes the target into the window by
/// `fit = min(requested / target)` per axis (`fit_fractional`), so a point
/// that covers `ui_scale / fit` target pixels lands on `ui_scale` window
/// pixels. Exactly `target / ui_scale` and `ui_scale` when the target is the
/// requested size.
fn ui_layout(requested: (u32, u32), target: (u32, u32), ui_scale: f32) -> (glam::Vec2, f32) {
    let fit = (requested.0 as f32 / target.0 as f32).min(requested.1 as f32 / target.1 as f32);
    let px_per_point = ui_scale / fit;
    let size = glam::Vec2::new(target.0 as f32, target.1 as f32) / px_per_point;
    (size, px_per_point)
}

impl Renderer {
    /// Build the composited target (`logical_width × logical_height`, under
    /// the same size policy as [`set_target_size`](Self::set_target_size);
    /// the world and light targets follow on the first world frame),
    /// the sprite/light passes, the composite, and the blit pipeline
    /// targeting `ctx`'s swapchain format, lit in the default gamma space
    /// ([`LightingSpace::Gamma`], Godot parity). `clear_color_srgb` is the
    /// scene clear color in sRGB (e.g. PR-1's `[0.3, 0.3, 0.3]`).
    pub fn new(
        ctx: &Context,
        logical_width: u32,
        logical_height: u32,
        clear_color_srgb: [f32; 3],
    ) -> Self {
        Self::with_lighting(
            ctx,
            logical_width,
            logical_height,
            clear_color_srgb,
            LightingSpace::Gamma,
        )
    }

    /// [`new`](Self::new) with an explicit [`LightingSpace`]. The space is
    /// fixed for the renderer's lifetime (it selects pipelines and the
    /// albedo target format); `clear_color_srgb` is always given in sRGB
    /// and converted to the albedo target's space here.
    pub fn with_lighting(
        ctx: &Context,
        logical_width: u32,
        logical_height: u32,
        clear_color_srgb: [f32; 3],
        lighting_space: LightingSpace,
    ) -> Self {
        Self::build(
            ctx,
            ctx.surface_format,
            logical_width,
            logical_height,
            clear_color_srgb,
            lighting_space,
        )
    }

    /// A renderer with no window: it uploads, renders the offscreen scene
    /// ([`render_scene`](Self::render_scene)) and reads it back
    /// ([`read_scene`](Self::read_scene) / [`capture_scene`](Self::capture_scene))
    /// over a [`Gpu::headless`] device. Only [`render`](Self::render),
    /// [`render_lit`](Self::render_lit) and [`blit_scene`](Self::blit_scene),
    /// which blit to a swapchain, need a [`Context`].
    pub fn headless(
        gpu: &Gpu,
        logical_width: u32,
        logical_height: u32,
        clear_color_srgb: [f32; 3],
        lighting_space: LightingSpace,
    ) -> Self {
        // The blit pipeline is built but never run; any sRGB format will do.
        Self::build(
            gpu,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            logical_width,
            logical_height,
            clear_color_srgb,
            lighting_space,
        )
    }

    fn build(
        gpu: &Gpu,
        surface_format: wgpu::TextureFormat,
        logical_width: u32,
        logical_height: u32,
        clear_color_srgb: [f32; 3],
        lighting_space: LightingSpace,
    ) -> Self {
        let device = &gpu.device;
        // The same target-size policy as `set_target_size`: a zero or
        // oversized logical size would otherwise fail texture validation.
        let requested_size = (logical_width.max(1), logical_height.max(1));
        let max_texture_dim = device.limits().max_texture_dimension_2d;
        let (logical_width, logical_height) =
            clamp_target_size(logical_width, logical_height, max_texture_dim);

        let composited_texture = composited_target(device, logical_width, logical_height);
        let composited_view =
            composited_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let sprites = SpritePass::new(
            device,
            &gpu.queue,
            albedo_format(lighting_space),
            SCENE_FORMAT,
            lighting_space,
        );
        let lights = LightPass::new(device, &gpu.queue);
        let composite = CompositePass::new(device, lighting_space);

        // --- Letterbox blit.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("blit.wgsl").into()),
        });

        // Nearest sampling keeps the logical image crisp (PR-1).
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit sampler (nearest)"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&composited_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if surface_format.is_srgb() {
                    "fs_main"
                } else {
                    "fs_main_unorm"
                }),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // The albedo target's space: raw sRGB in Gamma (the target holds
        // gamma-space values, D-8), decoded to linear in Linear.
        let channel = |c: f32| match lighting_space {
            LightingSpace::Gamma => f64::from(c),
            LightingSpace::Linear => f64::from(srgb_to_linear(c)),
        };
        Self {
            logical_width,
            logical_height,
            requested_size,
            max_texture_dim,
            ui_scale: 1.0,
            lighting_space,
            clear_color: wgpu::Color {
                r: channel(clear_color_srgb[0]),
                g: channel(clear_color_srgb[1]),
                b: channel(clear_color_srgb[2]),
                a: 1.0,
            },
            world: None,
            composited_texture,
            composited_view,
            sprites,
            lights,
            composite,
            blit_pipeline,
            blit_bgl: bind_group_layout,
            blit_sampler: sampler,
            blit_bind_group,
        }
    }

    /// The color space the world channel is lit and composited in.
    pub fn lighting_space(&self) -> LightingSpace {
        self.lighting_space
    }

    /// A view of the composited scene target (lit scene + UI), for extra
    /// passes (dev overlay, R-11+) to render into between the composite and
    /// the blit, and for a game's own scene producer to render the canvas
    /// picture into before [`render_screen`](Self::render_screen). A render
    /// attachment of [`target_size`](Self::target_size) pixels in
    /// [`SCENE_FORMAT`], holding sRGB-encoded values in a unorm target.
    /// [`set_target_size`](Self::set_target_size) replaces the view when the
    /// size changes: fetch it again after a resize.
    pub fn scene_view(&self) -> &wgpu::TextureView {
        &self.composited_view
    }

    /// The offscreen target size in pixels.
    pub fn target_size(&self) -> (u32, u32) {
        (self.logical_width, self.logical_height)
    }

    /// Resize the offscreen scene targets to a caller-selected resolution.
    /// No-op when the size is unchanged. Uploaded sprite
    /// pages, light cookies, and every pipeline survive — only the render
    /// targets the renderer holds and their bind groups are rebuilt.
    ///
    /// Requested dimensions pass through the target-size policy (device
    /// max-texture clamp + proportional scale-down above the pixel-area
    /// budget); the letterbox blit absorbs any difference, and the screen
    /// channel keeps laying out over the requested size
    /// ([`ui_size`](Self::ui_size)), so UI points still match the window.
    pub fn set_target_size(&mut self, gpu: &Gpu, width: u32, height: u32) {
        self.requested_size = (width.max(1), height.max(1));
        let (width, height) = clamp_target_size(width, height, self.max_texture_dim);
        if (width, height) == (self.logical_width, self.logical_height) {
            return;
        }
        let device = &gpu.device;
        let composited_texture = composited_target(device, width, height);
        let composited_view =
            composited_texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&composited_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });
        self.composited_texture = composited_texture;
        self.composited_view = composited_view;
        self.logical_width = width;
        self.logical_height = height;
        if self.world.is_some() {
            self.attach_world_targets(device);
        }
    }

    /// Allocate the world channel's MRT targets and the light targets at the
    /// target size, replacing any earlier ones, and bind them to the light
    /// pass and the composite.
    fn attach_world_targets(&mut self, device: &wgpu::Device) {
        let (width, height) = (self.logical_width, self.logical_height);
        let world = world_targets(device, width, height, self.lighting_space);
        self.lights
            .set_targets(device, &world.normal, &world.mask, width, height);
        if let Some(accum_view) = self.lights.accum_view() {
            self.composite.rebind(device, &world.albedo, accum_view);
        }
        self.world = Some(world);
    }

    /// Set the physical-pixels-per-UI-point factor for the screen channel
    /// (D-26). At scale `s` the screen channel lays out over a
    /// `requested size / s` point space ([`ui_size`](Self::ui_size)); `1.0`
    /// (the default, and the game scenes' value) reproduces the pre-scale
    /// behavior bit-for-bit. Scales below `0.25` raise to it; a non-finite
    /// scale is ignored, keeping the current one.
    pub fn set_ui_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.ui_scale = scale.max(0.25);
        }
    }

    /// Sample sprite pages with linear filtering instead of the default
    /// nearest. Painted art and UI drawn at a window-dependent scale look
    /// smooth; pixel-art scenes keep the default. Takes effect immediately
    /// for every uploaded page.
    pub fn set_sprite_filter(&mut self, gpu: &Gpu, linear: bool) {
        self.sprites.set_filter(&gpu.device, linear);
    }

    /// The screen channel's layout size in UI points: the size requested of
    /// [`set_target_size`](Self::set_target_size) over the UI scale, so a
    /// window's logical size even when the target is scaled down. Lay the
    /// UI out over this, not [`target_size`](Self::target_size).
    #[must_use]
    pub fn ui_size(&self) -> glam::Vec2 {
        self.ui_layout().0
    }

    /// Target pixels per UI point: the UI scale, raised when a very large
    /// target is rendered scaled down. Set the text raster scale
    /// (`TextRenderer::set_pixel_scale`) to this so glyphs rasterize at the
    /// target's density.
    #[must_use]
    pub fn ui_pixel_scale(&self) -> f32 {
        self.ui_layout().1
    }

    fn ui_layout(&self) -> (glam::Vec2, f32) {
        ui_layout(
            self.requested_size,
            (self.logical_width, self.logical_height),
            self.ui_scale,
        )
    }

    /// Upload a decoded texture to the sprite pass under its asset `handle`
    /// (atlas-packed when small). Call once per texture after loading,
    /// before it appears in a [`DrawList`]. Uploading a handle that is
    /// already on the GPU replaces its pixels as [`Self::replace_texture`]
    /// does, so a texture changed under its handle (a glyph page from
    /// `TextRenderer::end_frame`) reaches the GPU without a new texture.
    /// An invalid texture (empty, larger than the device allows, or with an
    /// `rgba` length that does not match its dimensions) is refused with a
    /// [`TextureError`].
    pub fn upload_texture(
        &mut self,
        gpu: &Gpu,
        handle: Handle<Texture>,
        tex: &Texture,
    ) -> Result<(), TextureError> {
        self.sprites.upload(&gpu.device, &gpu.queue, handle, tex)
    }

    /// Replace a sprite texture's GPU pixels while keeping its asset `handle`
    /// valid for existing draw data; `Ok(false)` when the handle is unknown
    /// and a [`TextureError`], changing nothing, for an invalid texture.
    /// Follows [`SpritePass::replace`](super::sprite::SpritePass::replace):
    /// equal dimensions update in place, while changed dimensions relocate
    /// the texture and detach its normal map, which
    /// [`Self::upload_normal_map`] registers again.
    pub fn replace_texture(
        &mut self,
        gpu: &Gpu,
        handle: Handle<Texture>,
        tex: &Texture,
    ) -> Result<bool, TextureError> {
        self.sprites.replace(&gpu.device, &gpu.queue, handle, tex)
    }

    /// The shared 1×1 white texture, registered in `assets` and uploaded to
    /// the sprite pass, ready to appear in a [`DrawList`].
    ///
    /// Idempotent, and the same handle [`crate::assets::white_texture`] and
    /// `Ui::new` resolve — so a renderer-only consumer (an overlay, a screen
    /// fade) gets the flat-quad texture without hand-inserting one and
    /// without a second atlas entry. Pass the game's own texture cache: the
    /// renderer keys textures by handle, and a second cache's handles collide
    /// with it.
    pub fn white_texture(&mut self, gpu: &Gpu, assets: &mut Assets<Texture>) -> Handle<Texture> {
        let handle = crate::assets::white_texture(assets);
        if !self.sprites.has_texture(handle)
            && let Some(tex) = assets.get(handle)
        {
            self.sprites
                .upload(&gpu.device, &gpu.queue, handle, tex)
                .expect("the shared white texture is a valid 1x1 texture");
        }
        handle
    }

    /// Register `normal` as the companion normal map of the already-uploaded
    /// `diffuse` texture (R-6, PR-4). Sprites then opt in by setting their
    /// `normal` field to this handle. A different `normal` replaces the
    /// diffuse's current normal map; the same one again changes nothing.
    /// The normal map must match the diffuse's dimensions, and the diffuse
    /// must be uploaded, or a [`TextureError`] refuses it. Follows
    /// [`SpritePass::upload_normal`](super::sprite::SpritePass::upload_normal).
    pub fn upload_normal_map(
        &mut self,
        gpu: &Gpu,
        diffuse: Handle<Texture>,
        normal: Handle<Texture>,
        tex: &Texture,
    ) -> Result<(), TextureError> {
        self.sprites
            .upload_normal(&gpu.device, &gpu.queue, diffuse, normal, tex)
    }

    /// Upload a light-cookie texture (PR-4 `assets/lights/*.png`) for use by
    /// [`PointLight`](crate::canvas::light::PointLight)s. Idempotent per
    /// handle; lights referencing an unregistered cookie are skipped. An
    /// invalid texture is refused with a [`TextureError`].
    pub fn upload_light_cookie(
        &mut self,
        gpu: &Gpu,
        handle: Handle<Texture>,
        tex: &Texture,
    ) -> Result<(), TextureError> {
        self.lights
            .upload_cookie(&gpu.device, &gpu.queue, handle, tex)
    }

    /// Render one frame **unlit**: identity lighting (white modulate, no
    /// lights), so the scene passes through unchanged — menus and demos
    /// without lighting call this. See [`render_lit`](Self::render_lit).
    pub fn render(&mut self, ctx: &Context, frame: &Frame, list: &mut DrawList, camera: &Camera) {
        self.render_lit(ctx, Some(frame), list, camera, &LightFrame::default());
    }

    /// Render one frame (R-6): the world channel into the albedo/normal/mask
    /// targets through `camera`, the light passes from `lighting`, the
    /// composite (`albedo × (modulate + lights)`), the screen channel (UI —
    /// unlit) on top, then the letterbox blit into the swapchain `frame`
    /// (bars are the swapchain clear, black). An unlit frame (see the
    /// module docs) draws both channels in one pass instead, to the same
    /// result. Sorts `list` by z (AR-6/PR-2).
    /// Submits to `ctx`'s queue; the caller presents.
    ///
    /// `frame` is `None` when no swapchain texture is available (e.g. the
    /// window is occluded): the offscreen scene still renders — so
    /// [`capture_scene`](Self::capture_scene) stays fresh — and only the
    /// final blit is skipped.
    pub fn render_lit(
        &mut self,
        ctx: &Context,
        frame: Option<&Frame>,
        list: &mut DrawList,
        camera: &Camera,
        lighting: &LightFrame,
    ) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        self.encode_scene(ctx, &mut encoder, list, camera, lighting);
        // Skipped when no swapchain frame is available.
        if let Some(frame) = frame {
            self.encode_blit(&mut encoder, &frame.view, ctx.size());
        }
        ctx.queue.submit(Some(encoder.finish()));
    }

    /// Draw `list`'s screen channel (UI/HUD) over what the composited
    /// target already holds — typically a picture the game rendered into
    /// [`scene_view`](Self::scene_view) — and submit. No clear, scene pass,
    /// lights or composite: the world channel is ignored (not sorted,
    /// converted, uploaded or drawn). Lays out like
    /// [`render_scene`](Self::render_scene)'s screen channel. Sorts `list`'s
    /// screen channel by z. Needs no window; present with
    /// [`blit_scene`](Self::blit_scene) or read back with
    /// [`read_scene_async`](Self::read_scene_async). A game that already
    /// records the frame into its own encoder uses
    /// [`encode_screen`](Self::encode_screen) instead and submits once.
    pub fn render_screen(&mut self, gpu: &Gpu, list: &mut DrawList) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("screen encoder"),
            });
        self.encode_screen(gpu, &mut encoder, list);
        gpu.queue.submit(Some(encoder.finish()));
    }

    /// [`render_screen`](Self::render_screen) into the game's `encoder`,
    /// without submitting: a game drawing a HUD over an SGL3D view records
    /// the view, this and [`encode_blit_scene`](Self::encode_blit_scene)
    /// into one encoder and submits once. The screen channel's instances
    /// are written to `gpu`'s queue now, so submit `encoder` before the next
    /// call that prepares sprites.
    pub fn encode_screen(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        list: &mut DrawList,
    ) {
        list.sort_screen();
        let (screen_vp, ui_scale) = self.screen_view_proj();
        self.sprites.prepare_channels(
            &gpu.device,
            &gpu.queue,
            list,
            None,
            screen_vp,
            (self.logical_width, self.logical_height),
            ui_scale,
        );
        self.encode_screen_pass(encoder);
    }

    /// The letterbox blit of the composited target into the swapchain
    /// `frame`, as [`render_lit`](Self::render_lit) ends: bars cleared
    /// black, the target scaled into an aspect-preserving viewport.
    /// Submits to `ctx`'s queue; the caller presents.
    pub fn blit_scene(&self, ctx: &Context, frame: &Frame) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("blit encoder"),
            });
        self.encode_blit_scene(ctx, &mut encoder, frame);
        ctx.queue.submit(Some(encoder.finish()));
    }

    /// [`blit_scene`](Self::blit_scene) into the game's `encoder`, without
    /// submitting (see [`encode_screen`](Self::encode_screen)).
    pub fn encode_blit_scene(
        &self,
        ctx: &Context,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
    ) {
        self.encode_blit(encoder, &frame.view, ctx.size());
    }

    /// Render the offscreen scene only — every pass of
    /// [`render_lit`](Self::render_lit) except the letterbox blit — and
    /// submit it. Needs no window: a [`headless`](Self::headless) renderer
    /// draws this way and reads the result with [`read_scene`](Self::read_scene).
    /// Sorts `list` by z.
    pub fn render_scene(
        &mut self,
        gpu: &Gpu,
        list: &mut DrawList,
        camera: &Camera,
        lighting: &LightFrame,
    ) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene encoder"),
            });
        self.encode_scene(gpu, &mut encoder, list, camera, lighting);
        gpu.queue.submit(Some(encoder.finish()));
    }

    /// Whether the lit passes would composite this frame's world channel
    /// unchanged, so it can be drawn straight to the composited target. The
    /// composite is `albedo × (canvas_modulate + lights)`: with a white
    /// modulate that is the albedo wherever no light adds to it, which is
    /// everywhere without lights, and with nothing in the world channel for
    /// them to light (the background takes none). Only under
    /// [`LightingSpace::Gamma`], where the albedo target holds what the
    /// composited one does; a linear albedo is encoded by the composite.
    fn is_unlit(&self, list: &DrawList, lighting: &LightFrame) -> bool {
        self.lighting_space == LightingSpace::Gamma
            && lighting.canvas_modulate[..3] == [1.0; 3]
            && (lighting.lights.is_empty() || list.world.is_empty())
    }

    /// Encode an [unlit](Self::is_unlit) frame: the world channel and then
    /// the screen channel in one pass on the composited target. The world
    /// and light targets are neither needed nor allocated.
    fn encode_unlit(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("unlit scene pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.composited_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // Opaque, like the composite's output.
                    load: wgpu::LoadOp::Clear(self.clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.sprites.draw_world_unlit(&mut pass);
        self.sprites.draw_screen(&mut pass);
    }

    /// Encode the scene, light, composite and screen passes into `encoder`,
    /// or the one pass of an [unlit](Self::is_unlit) frame.
    fn encode_scene(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        list: &mut DrawList,
        camera: &Camera,
        lighting: &LightFrame,
    ) {
        list.sort();
        let world_vp = camera.view_proj();
        let (screen_vp, ui_scale) = self.screen_view_proj();
        // The world channel and lights are laid out in the camera's units
        // (pixels unless `Camera::with_units`); the screen channel is pixels.
        let world_units = camera.units();
        self.sprites.prepare(
            &gpu.device,
            &gpu.queue,
            list,
            world_vp,
            world_units,
            screen_vp,
            (self.logical_width, self.logical_height),
            ui_scale,
        );
        if self.is_unlit(list, lighting) {
            self.encode_unlit(encoder);
            return;
        }
        if self.world.is_none() {
            self.attach_world_targets(&gpu.device);
        }
        self.lights.prepare(
            &gpu.device,
            &gpu.queue,
            world_vp,
            world_units,
            lighting,
            (self.logical_width, self.logical_height),
        );
        // CanvasModulate uploads as given: sRGB under Gamma (Godot authors
        // it in sRGB and composites in gamma space, D-8 / R-13 parity),
        // linear under Linear.
        self.composite
            .set_modulate(&gpu.queue, lighting.canvas_modulate);

        // --- Scene pass (world channel, MRT): albedo + normal + mask.
        if let Some(world) = &self.world {
            fn attachment(
                view: &wgpu::TextureView,
                clear: wgpu::Color,
            ) -> wgpu::RenderPassColorAttachment<'_> {
                wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                }
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene pass (MRT)"),
                color_attachments: &[
                    Some(attachment(&world.albedo, self.clear_color)),
                    // Flat +Z normal encoding under everything.
                    Some(attachment(
                        &world.normal,
                        wgpu::Color {
                            r: 0.5,
                            g: 0.5,
                            b: 1.0,
                            a: 0.0,
                        },
                    )),
                    // The background receives no light and has no normal map.
                    Some(attachment(&world.mask, wgpu::Color::TRANSPARENT)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.sprites.draw_world(&mut pass);
        }

        // --- Light accumulation (+ per-light shadow masks).
        self.lights.run(encoder);

        // --- Composite: albedo × (modulate + light accumulation), encoded
        // to sRGB once here under Linear, followed by the screen-channel UI
        // inside the same render pass when compositing runs.
        if !self
            .composite
            .run_with(encoder, &self.composited_view, |pass| {
                self.sprites.draw_screen(pass);
            })
        {
            self.encode_screen_pass(encoder);
        }
    }

    /// The screen channel's view-projection and clip scale. It lays out in
    /// UI points (`ui_size`); game scenes run at scale 1.0 on an unscaled
    /// target where `x / 1.0 == x` exactly — the matrix and scissors are
    /// bit-identical to the fixed-logical path.
    fn screen_view_proj(&self) -> (glam::Mat4, f32) {
        let (ui_size, ui_scale) = self.ui_layout();
        (Camera::screen_view_proj_size(ui_size), ui_scale)
    }

    /// Encode the prepared screen channel (UI/HUD) over the composited
    /// target's contents — bypasses lighting. Skips the pass when no screen
    /// sprites were prepared.
    fn encode_screen_pass(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.sprites.has_screen_draws() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("screen sprite pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.composited_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.sprites.draw_screen(&mut pass);
    }

    /// Encode the letterbox blit of the composited target into `target`
    /// (`size` pixels, the blit pipeline's format): bars cleared black, the
    /// viewport limiting the blit.
    fn encode_blit(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        let letterbox = fit_fractional(size.0, size.1, self.logical_width, self.logical_height);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("letterbox blit pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // The bars: cleared black; the viewport limits the blit.
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            letterbox.x,
            letterbox.y,
            letterbox.width,
            letterbox.height,
            0.0,
            1.0,
        );
        pass.set_pipeline(&self.blit_pipeline);
        pass.set_bind_group(0, &self.blit_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Read the composited scene target (lit scene + UI) back as tightly
    /// packed, fully opaque RGBA8 rows — the sRGB-encoded bytes the
    /// swapchain shows, in either lighting space. Reflects the last
    /// submitted frame. Natively it waits on the device before it awaits, so
    /// any executor finishes it; in a browser the page maps the copy once
    /// control returns to it.
    pub async fn read_scene_async(&self, gpu: &Gpu) -> Result<Vec<u8>, CaptureError> {
        let (w, h) = (self.logical_width, self.logical_height);
        let unpadded = 4 * w;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT; // 256
        let padded = unpadded.div_ceil(align) * align;

        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene capture buffer"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene capture encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.composited_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));

        map_read(&gpu.device, &buffer)
            .await
            .map_err(CaptureError::Readback)?;

        // Strip row padding; opaque alpha.
        let data = buffer
            .slice(..)
            .get_mapped_range()
            .expect("mapped readback buffer");
        let mut pixels = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            for px in data[start..start + unpadded as usize].chunks_exact(4) {
                pixels.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        drop(data);
        buffer.unmap();
        Ok(pixels)
    }

    /// [`read_scene_async`](Self::read_scene_async), blocking until it
    /// completes. Native-only: a browser cannot block on WebGPU, and awaits
    /// the asynchronous form.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_scene(&self, gpu: &Gpu) -> Result<Vec<u8>, CaptureError> {
        pollster::block_on(self.read_scene_async(gpu))
    }

    /// [`read_scene`](Self::read_scene) written to `path` as a PNG (AR-9:
    /// the visual-parity screenshot harness, AC-PR-1). Native-only: a
    /// browser has no file system, and encodes or sends
    /// [`read_scene_async`](Self::read_scene_async)'s bytes itself.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_scene(&self, gpu: &Gpu, path: &Path) -> Result<(), CaptureError> {
        let (w, h) = (self.logical_width, self.logical_height);
        let pixels = self.read_scene(gpu)?;
        image::save_buffer(path, &pixels, w, h, image::ExtendedColorType::Rgba8)
            .map_err(CaptureError::Encode)
    }

    /// The GPU allocations that must persist across frames (rendering.md
    /// 4): the sprite instance buffer and shadow vertex buffer grow only
    /// past their capacity, and texture pages only open for new uploads.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn resource_stats(&self) -> ResourceStats {
        ResourceStats {
            instance_capacity: self.sprites.instance_capacity(),
            sprite_pages: self.sprites.page_count(),
            shadow_capacity: self.lights.shadow_capacity(),
        }
    }
}

/// See [`Renderer::resource_stats`].
#[cfg(all(test, not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResourceStats {
    pub instance_capacity: u64,
    pub sprite_pages: usize,
    pub shadow_capacity: u64,
}

/// Maps `buffer`, whose copy the caller has submitted, for reading.
/// Natively it first waits on `device`, so the map has completed before it
/// awaits and the future finishes under any executor, a bare `block_on`
/// included. In a browser it only awaits: the page maps the buffer once
/// control returns to it.
async fn map_read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<(), String> {
    use std::sync::{Arc, Mutex, PoisonError};
    use std::task::{Poll, Waker};
    #[derive(Default)]
    struct Map {
        result: Option<Result<(), wgpu::BufferAsyncError>>,
        waker: Option<Waker>,
    }
    let map = Arc::new(Mutex::new(Map::default()));
    let mapped = Arc::clone(&map);
    // Whichever thread's poll runs the callback, the result lands here.
    buffer.map_async(wgpu::MapMode::Read, .., move |result| {
        let mut map = mapped.lock().unwrap_or_else(PoisonError::into_inner);
        map.result = Some(result);
        if let Some(waker) = map.waker.take() {
            waker.wake();
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("poll: {e}"))?;
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    std::future::poll_fn(|context| {
        let mut map = map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(result) = map.result.take() {
            Poll::Ready(result.map_err(|e| format!("map: {e}")))
        } else {
            map.waker = Some(context.waker().clone());
            Poll::Pending
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Every size the current callers actually pass — the fixed logical
    /// target, common desktop surfaces, and 5K native — is inside both
    /// limits, so the clamp is the identity there (D-26: today the policy
    /// is defensive only).
    #[wasm_bindgen_test(unsupported = test)]
    fn clamp_target_size_passes_real_surfaces_through() {
        for (w, h) in [
            (960, 540),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (5120, 2880), // 5K native: ~14.7 Mpx, still under the budget.
        ] {
            assert_eq!(clamp_target_size(w, h, 8192), (w, h), "{w}x{h}");
        }
    }

    /// Above the pixel-area budget the size scales down proportionally:
    /// area lands at (or just under) the budget and the aspect ratio is
    /// preserved — an 8K surface renders smaller and blits up rather than
    /// allocating ~1 GiB of offscreen targets.
    #[wasm_bindgen_test(unsupported = test)]
    fn clamp_target_size_scales_down_above_the_area_budget() {
        let (w, h) = clamp_target_size(7680, 4320, 16_384);
        let area = u64::from(w) * u64::from(h);
        assert!(area <= MAX_TARGET_AREA, "area over budget: {area}");
        assert!(
            area > MAX_TARGET_AREA * 95 / 100,
            "scaled far below the budget: {area}"
        );
        let aspect = f64::from(w) / f64::from(h);
        assert!(
            (aspect - 16.0 / 9.0).abs() < 0.01,
            "aspect not preserved: {aspect}"
        );
    }

    /// A target over the device's max texture dimension shrinks to it on
    /// its long axis even when the area budget allows the request (a
    /// 20000×100 request on an 8192-limit device would otherwise fail wgpu
    /// validation), and the short axis shrinks with it so the aspect holds.
    #[wasm_bindgen_test(unsupported = test)]
    fn clamp_target_size_respects_the_device_dimension_limit() {
        assert_eq!(clamp_target_size(20_000, 100, 8192), (8192, 40));
        assert_eq!(clamp_target_size(100, 20_000, 8192), (40, 8192));
    }

    /// #433: a triple-4K span (and its tall equivalent) over an 8192-limit
    /// device keeps the window's 16:3 aspect, so the screen channel still
    /// lays out over the window's logical size instead of letterboxing.
    #[wasm_bindgen_test(unsupported = test)]
    fn clamping_to_the_device_limit_keeps_the_window_aspect() {
        for requested in [(11_520, 2160), (2160, 11_520)] {
            let target = clamp_target_size(requested.0, requested.1, 8192);
            assert!(target.0 <= 8192 && target.1 <= 8192, "{target:?}");
            let aspect = |(w, h): (u32, u32)| f64::from(w) / f64::from(h);
            assert!(
                (aspect(target) / aspect(requested) - 1.0).abs() < 0.005,
                "{requested:?} -> {target:?}"
            );
            let (layout, _) = ui_layout(requested, target, 1.0);
            let window = Vec2::new(requested.0 as f32, requested.1 as f32);
            assert!(
                (layout - window).abs().max_element() < 1.0,
                "{requested:?} lays out over {layout}"
            );
        }
    }

    /// #326: an 8K window at UI scale 2 renders into a scaled-down target,
    /// yet the UI still lays out over the window's 3840×2160 points, and a
    /// widget drawn at a point is under the pointer at that point after the
    /// letterbox blit (pointer points are window pixels / UI scale).
    #[wasm_bindgen_test(unsupported = test)]
    fn scaled_down_target_keeps_the_window_ui_layout() {
        let requested = (7680, 4320);
        let target = clamp_target_size(requested.0, requested.1, 16384);
        assert!(target.0 < requested.0, "the target is scaled down");
        let ui_scale = 2.0;
        let (layout, scale) = ui_layout(requested, target, ui_scale);
        assert!(
            (layout - Vec2::new(3840.0, 2160.0)).abs().max_element() < 0.5,
            "{layout}"
        );

        let letterbox = fit_fractional(requested.0, requested.1, target.0, target.1);
        let blit = letterbox.width / target.0 as f32;
        for point in [
            Vec2::new(0.0, 0.0),
            Vec2::new(1000.0, 500.0),
            Vec2::new(3839.0, 2159.0),
        ] {
            let window = Vec2::new(letterbox.x, letterbox.y) + point * scale * blit;
            let pointer = window / ui_scale;
            assert!(
                (pointer - point).abs().max_element() < 0.5,
                "{point} -> {pointer}"
            );
        }
    }

    /// Degenerate inputs stay valid: zero axes become 1 px and a bogus
    /// zero device limit never produces a zero-sized texture.
    #[wasm_bindgen_test(unsupported = test)]
    fn clamp_target_size_never_returns_zero() {
        assert_eq!(clamp_target_size(0, 0, 8192), (1, 1));
        assert_eq!(clamp_target_size(0, 540, 8192), (1, 540));
        let (w, h) = clamp_target_size(960, 540, 0);
        assert!(w >= 1 && h >= 1);
    }

    /// Hand-derived linear composites (IEC 61966-2-1 encode):
    /// - albedo 0.5 under a white modulate → `1.055·0.5^(1/2.4) − 0.055`
    ///   = `1.055·0.749154 − 0.055` ≈ `0.735357`;
    /// - albedo 0.5 × (modulate 0.2 + accum 0.3) = 0.25 →
    ///   `1.055·0.561231 − 0.055` ≈ `0.537099`;
    /// - shadow-sp's Dark ambient red channel: `#8A` = 138/255 decodes to
    ///   linear `0.254131`, × brightness 0.003 = `0.000762` on a white
    ///   albedo stays on the linear toe → `× 12.92` ≈ `0.009850`;
    /// - an over-bright sum clamps to white before encoding (`1.055 − 0.055`
    ///   is one f32 ulp under 1, hence the tolerance); nothing goes below
    ///   black.
    #[wasm_bindgen_test(unsupported = test)]
    fn composite_linear_matches_hand_values() {
        let [r, _, _] = composite_linear([0.5; 3], [1.0; 3], [0.0; 3]);
        assert!((r - 0.735_357).abs() < 1e-4, "{r}");

        let [r, _, _] = composite_linear([0.5; 3], [0.2; 3], [0.3; 3]);
        assert!((r - 0.537_099).abs() < 1e-4, "{r}");

        let [r, _, _] = composite_linear([1.0; 3], [0.254_131 * 0.003; 3], [0.0; 3]);
        assert!((r - 0.009_850).abs() < 1e-5, "{r}");

        let white = composite_linear([1.0; 3], [1.0; 3], [5.0; 3]);
        assert!(
            white.iter().all(|c| (c - 1.0).abs() < 1e-6),
            "clamps to white: {white:?}"
        );
        assert_eq!(
            composite_linear([0.5; 3], [-1.0; 3], [0.0; 3]),
            [0.0; 3],
            "clamps to black"
        );
    }
}

/// Headless GPU tests: the real composite pipelines over 1×1 inputs.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_tests {
    use super::*;
    use crate::assets::Assets;
    use crate::canvas::draw::SpriteInstance;
    use crate::canvas::light::ACCUM_FORMAT;
    use crate::canvas::light::PointLight;
    use crate::canvas::sprite::MAX_ATLAS_DIM;
    use crate::canvas::test_gpu::{device, gpu, read_texture};
    use crate::canvas::{Overlay, Rect, WorldUnits};
    use glam::Vec2;
    use std::path::PathBuf;
    use wgpu::util::DeviceExt;

    fn flat(size: u32, rgba: [u8; 4]) -> Texture {
        Texture {
            width: size,
            height: size,
            rgba: rgba.repeat((size * size) as usize),
        }
    }

    /// rendering.md 4: pipelines, pages and buffers persist across frames.
    /// Identical frames leave every allocation alone; a frame past the
    /// instance capacity grows the buffer once and later, smaller frames
    /// never shrink it; a small upload packs into the open atlas page and
    /// only an oversized one opens another.
    #[test]
    fn allocations_persist_across_frames_and_grow_only_when_exceeded() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 32, 32, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(&gpu, &mut assets);
        let camera = Camera::new(32, 32);
        let frame = |sprites: usize| {
            let mut list = DrawList::new();
            for i in 0..sprites {
                list.push(SpriteInstance::new(white, Vec2::new((i % 32) as f32, 8.0)));
            }
            list
        };
        let lighting = LightFrame {
            lights: vec![PointLight {
                shadows: true,
                ..PointLight::analytic(Vec2::new(16.0, 16.0), 20.0, 1.0)
            }],
            occluders: vec![vec![
                Vec2::new(10.0, 20.0),
                Vec2::new(14.0, 20.0),
                Vec2::new(14.0, 24.0),
                Vec2::new(10.0, 24.0),
            ]],
            ..LightFrame::default()
        };

        renderer.render_scene(&gpu, &mut frame(10), &camera, &lighting);
        let baseline = renderer.resource_stats();
        assert_eq!(
            baseline.sprite_pages, 1,
            "the white pixel opens one atlas page"
        );
        for _ in 0..100 {
            renderer.render_scene(&gpu, &mut frame(10), &camera, &lighting);
        }
        assert_eq!(
            renderer.resource_stats(),
            baseline,
            "identical frames reallocated"
        );

        let over = usize::try_from(baseline.instance_capacity).unwrap() + 1;
        renderer.render_scene(&gpu, &mut frame(over), &camera, &lighting);
        let grown = renderer.resource_stats();
        assert!(
            grown.instance_capacity >= over as u64,
            "buffer too small for the frame"
        );
        assert!(grown.instance_capacity > baseline.instance_capacity);
        for sprites in [over, over, 3, 0, over] {
            renderer.render_scene(&gpu, &mut frame(sprites), &camera, &lighting);
        }
        assert_eq!(
            renderer.resource_stats(),
            grown,
            "buffer churned after growing"
        );

        let small = assets.insert(PathBuf::from("small.png"), flat(8, [255, 0, 0, 255]));
        renderer
            .upload_texture(&gpu, small, assets.get(small).unwrap())
            .unwrap();
        assert_eq!(renderer.resource_stats().sprite_pages, grown.sprite_pages);
        let big = assets.insert(
            PathBuf::from("big.png"),
            flat(MAX_ATLAS_DIM + 1, [0, 255, 0, 255]),
        );
        renderer
            .upload_texture(&gpu, big, assets.get(big).unwrap())
            .unwrap();
        assert_eq!(
            renderer.resource_stats().sprite_pages,
            grown.sprite_pages + 1
        );
    }

    /// #995: the initial size passes the same policy as `set_target_size`.
    /// A zero size and one past the device's texture limit build, render and
    /// read back without a validation error, at a clamped target, while the
    /// UI still lays out over the size asked for. Unclamped, both fail
    /// texture creation.
    #[test]
    fn initial_target_size_is_clamped_like_a_resize() {
        let Some(gpu) = gpu() else { return };
        let max = gpu.device.limits().max_texture_dimension_2d;
        for requested in [(0, 0), (max + 64, 8)] {
            let target = clamp_target_size(requested.0, requested.1, max);
            assert!(target.0 <= max && target.1 >= 1, "{target:?}");
            let validation = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut renderer = Renderer::headless(
                &gpu,
                requested.0,
                requested.1,
                [0.0; 3],
                LightingSpace::Gamma,
            );
            renderer.render_scene(
                &gpu,
                &mut DrawList::new(),
                &Camera::new(target.0, target.1),
                &LightFrame::default(),
            );
            let pixels = renderer.read_scene(&gpu).unwrap();
            assert!(pollster::block_on(validation.pop()).is_none());
            assert_eq!(renderer.target_size(), target, "{requested:?}");
            assert_eq!(pixels.len(), (target.0 * target.1 * 4) as usize);
            let want = Vec2::new(requested.0.max(1) as f32, requested.1.max(1) as f32);
            assert!(
                (renderer.ui_size() - want).abs().max_element() < 1e-3 * want.max_element(),
                "{requested:?}: UI laid out over {:?}",
                renderer.ui_size()
            );
        }
    }

    /// Non-finite UI and text raster scales are ignored: the layout and the
    /// glyph raster keep the previous scale's values.
    #[test]
    fn non_finite_scales_keep_the_current_scale() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 64, 32, [0.0; 3], LightingSpace::Gamma);
        renderer.set_ui_scale(2.0);
        for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            renderer.set_ui_scale(scale);
            assert_eq!(renderer.ui_size(), Vec2::new(32.0, 16.0), "{scale}");
            assert_eq!(renderer.ui_pixel_scale(), 2.0, "{scale}");
        }
    }

    /// `read_scene_async` drives the device itself natively, so a single
    /// poll with a waker that does nothing finishes it: nothing else maps
    /// the buffer. Defect: it awaits the map without polling the device,
    /// which stays pending here (and hangs a `block_on` forever). The bytes
    /// are the clear colour, which gamma space stores unchanged under the
    /// default canvas modulate of one.
    #[test]
    fn read_scene_async_finishes_without_an_outside_poll() {
        use std::task::{Context, Poll, Waker};
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 8, 4, [1.0, 0.0, 0.0], LightingSpace::Gamma);
        renderer.render_scene(
            &gpu,
            &mut DrawList::new(),
            &Camera::new(8, 4),
            &LightFrame::default(),
        );
        let mut read = std::pin::pin!(renderer.read_scene_async(&gpu));
        let Poll::Ready(pixels) = read.as_mut().poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("the readback waited for someone else to poll the device");
        };
        assert_eq!(pixels.unwrap(), [255, 0, 0, 255].repeat(8 * 4));
    }

    /// #384: text that rasterizes a new glyph every frame keeps one asset and
    /// one GPU texture per glyph page, and each frame's new glyph still
    /// reaches the GPU.
    #[test]
    fn glyph_pages_update_in_place_across_frames() {
        use crate::canvas::text::{TextChannel, TextRenderer, TextStyle};
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 64, 64, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let mut text = TextRenderer::new(include_bytes!(
            "../../tests/fixtures/IBMPlexSans-Regular.ttf"
        ))
        .expect("test font should parse");
        let camera = Camera::new(64, 64);
        let style = TextStyle::new(32.0, [1.0; 4]);
        let mut handles = std::collections::HashSet::new();
        let mut pages = None;
        for c in 'A'..='Z' {
            let mut list = DrawList::new();
            let glyph = c.to_string();
            text.draw(
                &glyph,
                Vec2::new(16.0, 8.0),
                &style,
                0.0,
                TextChannel::Screen,
            );
            let changed = text.end_frame(&mut assets, &mut list);
            assert_eq!(changed.len(), 1, "{c} is a new glyph");
            for &page in changed {
                handles.insert(page);
                renderer
                    .upload_texture(&gpu, page, assets.get(page).unwrap())
                    .unwrap();
            }
            renderer.render_scene(&gpu, &mut list, &camera, &LightFrame::default());
            let sprite_pages = renderer.resource_stats().sprite_pages;
            assert_eq!(
                *pages.get_or_insert(sprite_pages),
                sprite_pages,
                "{c} opened another GPU texture"
            );
            let pixels = renderer.read_scene(&gpu).unwrap();
            assert!(
                pixels.chunks(4).any(|p| p[..3].iter().all(|&v| v > 200)),
                "{c} did not reach the GPU"
            );
        }
        assert_eq!(text.page_count(), 1);
        assert_eq!(handles.len(), 1, "the glyph page took more than one asset");
    }

    fn texture_1x1(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        data: &[u8],
    ) -> wgpu::Texture {
        device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("composite test input"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            data,
        )
    }

    /// Run `space`'s composite over a 1×1 albedo (`albedo` bytes in that
    /// space's albedo format), a 1×1 accumulation (`accum` as `Rgba16Float`
    /// bytes) and `modulate`; return the composited rgba8 pixel. `None`
    /// when the host has no adapter.
    fn composite_1x1(
        space: LightingSpace,
        albedo: &[u8],
        accum: &[u8],
        modulate: [f32; 4],
    ) -> Option<[u8; 4]> {
        let (device, queue) = device()?;
        let albedo = texture_1x1(&device, &queue, albedo_format(space), albedo)
            .create_view(&wgpu::TextureViewDescriptor::default());
        let accum = texture_1x1(&device, &queue, ACCUM_FORMAT, accum)
            .create_view(&wgpu::TextureViewDescriptor::default());
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("composite test target"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut composite = CompositePass::new(&device, space);
        composite.rebind(&device, &albedo, &accum);
        composite.set_modulate(&queue, modulate);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        composite.run(
            &mut encoder,
            &target.create_view(&wgpu::TextureViewDescriptor::default()),
        );
        queue.submit(Some(encoder.finish()));
        let bytes = read_texture(&device, &queue, &target, 1, 1, 4);
        Some([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// binary16 1.0 (`0x3C00`), 0.5 (`0x3800`), 0.3 (`0x34CD`: exponent
    /// 2⁻² with mantissa 205/1024 → 0.300049) and 0, little-endian.
    const F16_ONE: [u8; 2] = 0x3C00u16.to_le_bytes();
    const F16_HALF: [u8; 2] = 0x3800u16.to_le_bytes();
    const F16_0_3: [u8; 2] = 0x34CDu16.to_le_bytes();
    const F16_ZERO: [u8; 2] = [0, 0];

    fn rgba16f(r: [u8; 2], g: [u8; 2], b: [u8; 2], a: [u8; 2]) -> Vec<u8> {
        [r, g, b, a].concat()
    }

    /// The linear composite encodes once: a linear-0.5 albedo under a white
    /// modulate reads back as `linear_to_srgb(0.5) × 255 = 187.5` (187 or
    /// 188), and adding light in linear (albedo 0.5 × (0.2 + 0.3) = 0.25)
    /// reads `0.5371 × 255 ≈ 137`.
    #[test]
    fn linear_composite_encodes_to_srgb_once() {
        let Some(px) = composite_1x1(
            LightingSpace::Linear,
            &rgba16f(F16_HALF, F16_HALF, F16_HALF, F16_ONE),
            &rgba16f(F16_ZERO, F16_ZERO, F16_ZERO, F16_ZERO),
            [1.0, 1.0, 1.0, 1.0],
        ) else {
            return;
        };
        for c in &px[..3] {
            assert!((f32::from(*c) - 187.5).abs() <= 1.0, "{px:?}");
        }
        assert_eq!(px[3], 255);

        let Some(px) = composite_1x1(
            LightingSpace::Linear,
            &rgba16f(F16_HALF, F16_HALF, F16_HALF, F16_ONE),
            &rgba16f(F16_0_3, F16_0_3, F16_0_3, F16_ZERO),
            [0.2, 0.2, 0.2, 1.0],
        ) else {
            return;
        };
        for c in &px[..3] {
            assert!((f32::from(*c) - 137.0).abs() <= 1.0, "{px:?}");
        }
    }

    /// #324: a world-channel overlay fill under a 32 px/unit, y-up camera
    /// covers its rect in world units. The camera centers (1, 1) in a 64 px
    /// view, so world `(x, y)` lands at pixel `(32 + 32(x - 1), 32 - 32(y - 1))`
    /// and the rect `x ∈ [0.25, 1.25], y ∈ [0.5, 1.25]` covers columns
    /// 8..40 and rows 24..48.
    #[test]
    fn world_overlay_fill_spans_world_units() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 64, 64, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(&gpu, &mut assets);
        let units = WorldUnits {
            pixels_per_unit: 32.0,
            y_up: true,
        };
        let mut camera = Camera::new(64, 64).with_units(units);
        camera.center = Vec2::ONE;
        let mut list = DrawList::new();
        Overlay {
            color: [1.0, 0.0, 0.0, 1.0],
            units,
            ..Overlay::new(white)
        }
        .fill_rect(&mut list.world, Rect::new(0.25, 0.5, 1.0, 0.75));
        renderer.render_scene(&gpu, &mut list, &camera, &LightFrame::default());
        let pixels = renderer.read_scene(&gpu).expect("scene readback");
        let red: Vec<(usize, usize)> = pixels
            .chunks_exact(4)
            .enumerate()
            .filter(|(_, p)| p[0] > 128)
            .map(|(i, _)| (i % 64, i / 64))
            .collect();
        let columns = red.iter().map(|p| p.0);
        let rows = red.iter().map(|p| p.1);
        assert_eq!(red.len(), 32 * 24, "covered pixels");
        assert_eq!((columns.clone().min(), columns.max()), (Some(8), Some(39)));
        assert_eq!((rows.clone().min(), rows.max()), (Some(24), Some(47)));
    }

    /// The scene a test renders into the canvas itself: `(0.2, 0.4, 0.6)`,
    /// exact in 8 bits.
    const SUPPLIED: [u8; 4] = [51, 102, 153, 255];
    /// The HUD rectangle's colour: opaque green.
    const HUD: [u8; 4] = [0, 255, 0, 255];

    /// A headless `size` canvas (clear colour red) holding a scene the test
    /// clears to [`SUPPLIED`] with its own pass, then `render_screen` over a
    /// list with an opaque [`HUD`] fill over `hud` on the screen channel and
    /// a white fill over the whole canvas on the world channel.
    fn compose(gpu: &Gpu, size: (u32, u32), hud: Rect) -> Renderer {
        compose_with(gpu, size, hud, false)
    }

    /// [`compose`], with the scene pass and the HUD recorded into one
    /// encoder through `encode_screen` and submitted once when
    /// `one_encoder`.
    fn compose_with(gpu: &Gpu, size: (u32, u32), hud: Rect, one_encoder: bool) -> Renderer {
        let mut renderer =
            Renderer::headless(gpu, size.0, size.1, [1.0, 0.0, 0.0], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(gpu, &mut assets);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("supplied scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: renderer.scene_view(),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.2,
                        g: 0.4,
                        b: 0.6,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let mut list = DrawList::new();
        Overlay {
            color: [0.0, 1.0, 0.0, 1.0],
            ..Overlay::new(white)
        }
        .fill_rect(&mut list.screen, hud);
        Overlay::new(white).fill_rect(
            &mut list.world,
            Rect::new(0.0, 0.0, size.0 as f32, size.1 as f32),
        );
        if one_encoder {
            renderer.encode_screen(gpu, &mut encoder, &mut list);
            gpu.queue.submit(Some(encoder.finish()));
        } else {
            gpu.queue.submit(Some(encoder.finish()));
            renderer.render_screen(gpu, &mut list);
        }
        renderer
    }

    /// A frame of lighting that takes the lit passes and adds nothing to
    /// the picture: a white modulate and one light far outside any test
    /// canvas, which the light pass culls.
    fn inert_lighting() -> LightFrame {
        LightFrame {
            lights: vec![PointLight::analytic(Vec2::splat(-1.0e6), 1.0, 0.0)],
            ..LightFrame::default()
        }
    }

    /// #996 (rendering.md 8), #1063: a renderer that only draws the screen
    /// channel or unlit frames holds no world or light target. wgpu's own
    /// live-texture count does not move across `render_screen` frames or
    /// unlit `render_scene` frames; the first lit frame adds the five world
    /// and light targets, and later frames of either kind add none.
    #[test]
    fn unlit_and_screen_only_frames_allocate_no_world_or_light_targets() {
        let Some(gpu) = gpu() else { return };
        let textures = || gpu.device.get_internal_counters().hal.textures.read();
        let mut renderer = compose(&gpu, (64, 32), Rect::new(8.0, 4.0, 20.0, 12.0));
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(&gpu, &mut assets);
        let screen_only = textures();
        let mut hud = DrawList::new();
        for _ in 0..3 {
            renderer.render_screen(&gpu, &mut hud);
        }
        assert_eq!(textures(), screen_only, "render_screen allocated a texture");
        let camera = Camera::new(64, 32);
        let mut world = DrawList::new();
        Overlay::new(white).fill_rect(&mut world.world, Rect::new(0.0, 0.0, 8.0, 8.0));
        renderer.render_scene(&gpu, &mut world, &camera, &LightFrame::default());
        assert_eq!(
            textures(),
            screen_only,
            "an unlit frame allocated a texture"
        );
        renderer.render_scene(&gpu, &mut world, &camera, &inert_lighting());
        let lit = textures();
        assert_eq!(lit - screen_only, 5, "the first lit frame's targets");
        renderer.render_scene(&gpu, &mut world, &camera, &inert_lighting());
        renderer.render_scene(&gpu, &mut world, &camera, &LightFrame::default());
        assert_eq!(textures(), lit, "a later frame allocated");
    }

    /// #996: world and light targets allocated after `set_target_size`
    /// take the current size, and resize with it once they exist: each
    /// frame shows the world fill (white) over the left `w / 2` columns
    /// and the red clear elsewhere, at the size last set.
    #[test]
    fn world_targets_take_the_current_target_size() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 16, 16, [1.0, 0.0, 0.0], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(&gpu, &mut assets);
        renderer.render_screen(&gpu, &mut DrawList::new());
        for (w, h) in [(24, 10), (8, 12)] {
            renderer.set_target_size(&gpu, w, h);
            let mut list = DrawList::new();
            Overlay::new(white).fill_rect(
                &mut list.world,
                Rect::new(0.0, 0.0, (w / 2) as f32, h as f32),
            );
            renderer.render_scene(&gpu, &mut list, &Camera::new(w, h), &inert_lighting());
            let pixels = renderer.read_scene(&gpu).unwrap();
            assert_eq!(pixels.len(), (w * h * 4) as usize);
            for (i, px) in pixels.chunks_exact(4).enumerate() {
                let x = i as u32 % w;
                let expected = if x < w / 2 {
                    [255, 255, 255, 255]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(px, expected, "{w}x{h} pixel {x},{}", i as u32 / w);
            }
        }
    }

    /// #926: `render_screen` draws the screen channel over the picture the
    /// canvas already holds. Every pixel is the HUD colour inside its
    /// rectangle (columns 8..28, rows 4..16) and the supplied scene outside,
    /// so neither the renderer's red clear (a clear or composite) nor the
    /// world channel's white fill appears; and the world channel was never
    /// prepared. #1016: recording the scene and `encode_screen` into one
    /// encoder and submitting once gives the same picture.
    #[test]
    fn render_screen_draws_the_hud_over_a_supplied_scene() {
        let Some(gpu) = gpu() else { return };
        for one_encoder in [false, true] {
            let renderer =
                compose_with(&gpu, (64, 32), Rect::new(8.0, 4.0, 20.0, 12.0), one_encoder);
            assert_eq!(renderer.sprites.draw_stats().world.instances, 0);
            let pixels = renderer.read_scene(&gpu).expect("scene readback");
            for (i, px) in pixels.chunks_exact(4).enumerate() {
                let (x, y) = (i % 64, i / 64);
                let inside = (8..28).contains(&x) && (4..16).contains(&y);
                let expected = if inside { HUD } else { SUPPLIED };
                assert_eq!(px, expected, "({x}, {y}), one encoder: {one_encoder}");
            }
        }
    }

    /// #926: the blit letterboxes the composed canvas. A 32×32 canvas (HUD
    /// over columns and rows 8..16) fits both a 96×48 and a 48×96 target at
    /// scale 1.5, as 48×48 centred at x 24..72 and y 24..72 respectively.
    /// Bars are black; canvas pixel (24, 24) lands 36 px into the image and
    /// is the supplied scene; canvas pixel (12, 12) lands 18 px in and is the
    /// HUD. The target is the headless blit's `Bgra8UnormSrgb`, read back
    /// BGRA; its sRGB store re-encodes, hence ±1.
    #[test]
    fn blit_letterboxes_the_composed_canvas() {
        let Some(gpu) = gpu() else { return };
        let renderer = compose(&gpu, (32, 32), Rect::new(8.0, 8.0, 8.0, 8.0));
        let black = [0, 0, 0, 255];
        let cases = [
            ((96, 48), [(4, 24), (90, 24)], (60, 36), (42, 18)),
            ((48, 96), [(24, 4), (24, 90)], (36, 60), (18, 42)),
        ];
        for (size, bars, scene, hud) in cases {
            let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blit test target"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.encode_blit(
                &mut encoder,
                &target.create_view(&wgpu::TextureViewDescriptor::default()),
                size,
            );
            gpu.queue.submit(Some(encoder.finish()));
            let bytes = read_texture(&gpu.device, &gpu.queue, &target, size.0, size.1, 4);
            let check = |(x, y): (u32, u32), expected: [u8; 4]| {
                let i = ((y * size.0 + x) * 4) as usize;
                let rgba = [bytes[i + 2], bytes[i + 1], bytes[i], bytes[i + 3]];
                assert!(
                    rgba.iter().zip(expected).all(|(&a, b)| a.abs_diff(b) <= 1),
                    "{size:?} at ({x}, {y}): {rgba:?}, expected {expected:?}"
                );
            };
            for bar in bars {
                check(bar, black);
            }
            check(scene, SUPPLIED);
            check(hud, HUD);
        }
    }

    /// The gamma composite stores the multiply-add unchanged: an 8-bit 128
    /// albedo under a white modulate reads back 128 — the same inputs the
    /// linear mode maps to 187/188 — and adding gamma-space light
    /// (128/255 × (0.2 + 0.3) = 0.251 → 64) is a plain product.
    #[test]
    fn gamma_composite_stores_the_product_unencoded() {
        let Some(px) = composite_1x1(
            LightingSpace::Gamma,
            &[128, 128, 128, 255],
            &rgba16f(F16_ZERO, F16_ZERO, F16_ZERO, F16_ZERO),
            [1.0, 1.0, 1.0, 1.0],
        ) else {
            return;
        };
        for c in &px[..3] {
            assert!((f32::from(*c) - 128.0).abs() <= 1.0, "{px:?}");
        }
        assert_eq!(px[3], 255);

        let Some(px) = composite_1x1(
            LightingSpace::Gamma,
            &[128, 128, 128, 255],
            &rgba16f(F16_0_3, F16_0_3, F16_0_3, F16_ZERO),
            [0.2, 0.2, 0.2, 1.0],
        ) else {
            return;
        };
        for c in &px[..3] {
            assert!((f32::from(*c) - 64.0).abs() <= 1.0, "{px:?}");
        }
    }

    /// An off-center world rect rendered through a `+π/2` rotated camera lands
    /// at its exact rotated screen pixel position and not its unrotated one.
    #[test]
    fn rotated_camera_places_world_rect_at_rotated_screen_position() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 64, 64, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(&gpu, &mut assets);
        let mut camera = Camera::new(64, 64);
        camera.rotation = std::f32::consts::FRAC_PI_2;

        // Centered at (32, 48) — 16 px below camera center (32, 32). Under a
        // +90 deg CW camera rotation, world +y maps to screen +x, so the 8×8
        // rect lands centered at (48, 32): columns 44..52, rows 28..36.
        let mut list = DrawList::new();
        Overlay {
            color: [1.0, 0.0, 0.0, 1.0],
            ..Overlay::new(white)
        }
        .fill_rect(&mut list.world, Rect::new(28.0, 44.0, 8.0, 8.0));

        renderer.render_scene(&gpu, &mut list, &camera, &LightFrame::default());
        let pixels = renderer.read_scene(&gpu).expect("scene readback");
        let px = |x: usize, y: usize| {
            let i = (y * 64 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(px(48, 32), [255, 0, 0, 255], "rotated position must be red");
        assert_eq!(
            px(32, 48),
            [0, 0, 0, 255],
            "unrotated position must stay black"
        );
        for y in 0..64 {
            for x in 0..64 {
                let inside = (44..52).contains(&x) && (28..36).contains(&y);
                let expected = if inside {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 0, 255]
                };
                assert_eq!(px(x, y), expected, "pixel ({x}, {y})");
            }
        }
    }

    /// Normal-mapped 2D lighting is invariant under camera rotation because
    /// both `normal_axes` and `light.wgsl`'s light vector live in the unrotated
    /// world-aligned y-down frame.
    #[test]
    fn rotated_camera_preserves_normal_mapped_lighting() {
        let Some(gpu) = gpu() else { return };
        // Odd target size (65×65) so pixel (32, 32) has its fragment center at
        // exact camera center (32.5, 32.5) and samples the same world point at
        // every rotation angle.
        let mut renderer = Renderer::headless(&gpu, 65, 65, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();

        let diffuse = assets.insert(PathBuf::from("diff.png"), flat(8, [255, 255, 255, 255]));
        // Normal tilted toward +X (right, toward the light at x = 48.5).
        let n_right = assets.insert(PathBuf::from("n_right.png"), flat(8, [255, 128, 255, 255]));
        // Normal tilted toward -X (left, away from the light).
        let n_left = assets.insert(PathBuf::from("n_left.png"), flat(8, [0, 128, 255, 255]));

        renderer
            .upload_texture(&gpu, diffuse, assets.get(diffuse).unwrap())
            .unwrap();
        renderer
            .upload_normal_map(&gpu, diffuse, n_right, assets.get(n_right).unwrap())
            .unwrap();

        let lighting = LightFrame {
            canvas_modulate: [0.0, 0.0, 0.0, 1.0],
            lights: vec![PointLight {
                height: 16.0,
                ..PointLight::analytic(Vec2::new(48.5, 32.5), 64.0, 0.0)
            }],
            occluders: Vec::new(),
        };

        let sample_center = |renderer: &mut Renderer, normal: Handle<Texture>, rot: f32| {
            let mut camera = Camera::new(65, 65);
            camera.rotation = rot;
            let mut list = DrawList::new();
            list.push(SpriteInstance {
                normal: Some(normal),
                ..SpriteInstance::new(diffuse, Vec2::new(32.5, 32.5))
            });
            renderer.render_scene(&gpu, &mut list, &camera, &lighting);
            let pixels = renderer.read_scene(&gpu).expect("scene readback");
            let i = (32 * 65 + 32) * 4;
            pixels[i]
        };

        let unrotated = sample_center(&mut renderer, n_right, 0.0);
        let rotated = sample_center(&mut renderer, n_right, std::f32::consts::FRAC_PI_2);
        assert!(
            unrotated > 150,
            "expected bright lit center, got {unrotated}"
        );
        assert!(
            rotated.abs_diff(unrotated) <= 1,
            "lighting changed under camera rotation: {unrotated} vs {rotated}"
        );

        renderer
            .upload_normal_map(&gpu, diffuse, n_left, assets.get(n_left).unwrap())
            .unwrap();
        let away = sample_center(&mut renderer, n_left, std::f32::consts::FRAC_PI_2);
        assert!(
            away < rotated / 2,
            "away-facing normal should be much dimmer: away={away}, toward={rotated}"
        );
    }

    /// Rotated text (`+π/2`) renders ink along the rotated vertical axis around
    /// the pivot and leaves the unrotated horizontal strip empty.
    #[test]
    fn rotated_text_renders_along_rotated_axis() {
        use crate::canvas::text::{TextChannel, TextRenderer, TextStyle};

        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 128, 128, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let mut text = TextRenderer::new(include_bytes!(
            "../../tests/fixtures/IBMPlexSans-Regular.ttf"
        ))
        .expect("test font should parse");
        let camera = Camera::new(128, 128);
        let style = TextStyle::new(24.0, [1.0; 4]);
        let pivot = Vec2::new(64.0, 20.0);

        let mut list = DrawList::new();
        text.draw_rotated(
            "HHHH",
            pivot,
            pivot,
            std::f32::consts::FRAC_PI_2,
            &style,
            0.0,
            TextChannel::Screen,
        );
        for &page in text.end_frame(&mut assets, &mut list) {
            renderer
                .upload_texture(&gpu, page, assets.get(page).unwrap())
                .unwrap();
        }
        renderer.render_scene(&gpu, &mut list, &camera, &LightFrame::default());
        let pixels = renderer.read_scene(&gpu).expect("scene readback");

        let has_ink = |xs: std::ops::Range<usize>, mut ys: std::ops::Range<usize>| {
            ys.any(|y| {
                xs.clone().any(|x| {
                    let i = (y * 128 + x) * 4;
                    pixels[i] > 128
                })
            })
        };
        assert!(
            has_ink(30..64, 60..110),
            "expected rotated text ink along the vertical axis below pivot"
        );
        assert!(
            !has_ink(70..128, 15..55),
            "unrotated horizontal region should have no ink"
        );
    }
    fn plex() -> crate::canvas::text::TextRenderer {
        crate::canvas::text::TextRenderer::new(include_bytes!(
            "../../tests/fixtures/IBMPlexSans-Regular.ttf"
        ))
        .expect("test font should parse")
    }

    /// Flush `text`'s frame into `list`, upload the glyph pages it
    /// republished, render `list` unlit and read the canvas back.
    fn render_text(
        gpu: &Gpu,
        renderer: &mut Renderer,
        assets: &mut Assets<Texture>,
        text: &mut crate::canvas::text::TextRenderer,
        list: &mut DrawList,
    ) -> Vec<u8> {
        let unlit = LightFrame::default();
        render_text_lit(gpu, renderer, assets, text, list, &unlit)
    }

    /// [`render_text`] under `lighting`.
    fn render_text_lit(
        gpu: &Gpu,
        renderer: &mut Renderer,
        assets: &mut Assets<Texture>,
        text: &mut crate::canvas::text::TextRenderer,
        list: &mut DrawList,
        lighting: &LightFrame,
    ) -> Vec<u8> {
        for &page in text.end_frame(assets, list) {
            renderer
                .upload_texture(gpu, page, assets.get(page).unwrap())
                .unwrap();
        }
        let (width, height) = renderer.target_size();
        let camera = Camera::new(width, height);
        renderer.render_scene(gpu, list, &camera, lighting);
        renderer.read_scene(gpu).expect("scene readback")
    }

    /// #1063: a UI rect or border samples no texture page, so it draws in
    /// the same call as the glyph-page text it is interleaved with. Twelve
    /// rows of a filled rect, a border and an outlined label (36 widgets)
    /// are one draw of at most two quads a glyph, and each row still shows
    /// its fill, its border, the label's ink and the label's outline.
    #[test]
    fn a_ui_panel_of_rects_borders_and_labels_is_one_draw() {
        use crate::canvas::text::{HAlign, TextStyle, VAlign};
        use crate::ui::{Ui, UiInput};
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 128, 256, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let mut ui = Ui::new(&mut assets);
        let white = ui.white_texture();
        renderer
            .upload_texture(&gpu, white, assets.get(white).unwrap())
            .unwrap();
        let mut text = plex();
        let mut list = DrawList::new();
        let style = TextStyle::new(14.0, [1.0; 4]).with_outline(1.0);
        let row = |i: u32| Rect::new(8.0, 8.0 + 20.0 * i as f32, 112.0, 16.0);
        let input = UiInput::default();
        let mut frame = ui.begin(&mut text, &mut list, &input);
        for i in 0..12 {
            frame.rect(row(i), [0.2, 0.4, 0.6, 1.0]);
            frame.border(row(i), 1.0, [1.0, 0.0, 0.0, 1.0]);
            frame.label(row(i), "Label", &style, HAlign::Center, VAlign::Center);
        }
        frame.end();
        let pixels = render_text(&gpu, &mut renderer, &mut assets, &mut text, &mut list);
        // A rect, four border strips and five glyphs a row, each glyph one
        // quad, or two where its outline touches the glyph before it.
        let stats = renderer.sprites.draw_stats().screen;
        assert_eq!(stats.draws, 1);
        assert!(
            (12 * (1 + 4 + 5)..=12 * (1 + 4 + 2 * 5)).contains(&stats.instances),
            "{} instances",
            stats.instances
        );

        let at = |x: u32, y: u32| {
            let i = ((y * 128 + x) * 4) as usize;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        for i in 0..12 {
            let top = 8 + 20 * i;
            // Left of the centered label: the fill, its border, the clear.
            assert_eq!(at(12, top + 8), [51, 102, 153, 255], "row {i} fill");
            assert_eq!(at(7, top + 8), [255, 0, 0, 255], "row {i} border");
            assert_eq!(at(5, top + 8), [0, 0, 0, 255], "row {i} outside");
            let inside = || (top..top + 16).flat_map(|y| (8..120).map(move |x| at(x, y)));
            assert!(
                inside().any(|p| p[..3].iter().all(|&v| v > 200)),
                "row {i} label ink"
            );
            assert!(
                inside().any(|p| p[..3].iter().all(|&v| v < 30)),
                "row {i} label outline"
            );
        }
    }

    /// #1063: a glyph page that gains one glyph uploads that glyph's cell,
    /// not the page. The page's first rewrite is whole and leaves the pass
    /// a copy to compare against; the next one, a frame that adds `C`,
    /// writes a rect inside the page rect `C`'s quad samples, and the
    /// canvas matches a fresh renderer given the whole page once.
    #[test]
    fn a_glyph_page_that_gains_a_glyph_uploads_only_its_cell() {
        use crate::canvas::text::{TextChannel, TextStyle};
        let Some(gpu) = gpu() else { return };
        let headless = || Renderer::headless(&gpu, 96, 48, [0.0; 3], LightingSpace::Gamma);
        let mut renderer = headless();
        let mut assets: Assets<Texture> = Assets::new();
        let mut text = plex();
        let style = TextStyle::new(32.0, [1.0; 4]);
        let mut frames = Vec::new();
        for line in ["A", "AB", "ABC"] {
            let mut list = DrawList::new();
            text.draw(line, Vec2::new(4.0, 4.0), &style, 0.0, TextChannel::Screen);
            let pixels = render_text(&gpu, &mut renderer, &mut assets, &mut text, &mut list);
            frames.push((list, pixels, renderer.sprites.last_write()));
        }
        let (mut list, incremental, written) = frames.pop().unwrap();
        let (_, before, whole) = frames.pop().unwrap();
        assert_eq!(whole, Some([0, 0, 512, 512]), "the first rewrite");
        assert!(incremental != before, "the new glyph is not drawn");

        let cell = list.screen.last().unwrap().src.expect("a glyph quad");
        let [x, y, w, h] = written.expect("the page was written").map(|v| v as f32);
        assert!(w > 0.0 && h > 0.0);
        assert!(
            x >= cell.min.x && y >= cell.min.y && x + w <= cell.max.x && y + h <= cell.max.y,
            "wrote {written:?}, outside the new glyph's cell {cell:?}"
        );

        let mut fresh = headless();
        let page = list.screen[0].texture;
        fresh
            .upload_texture(&gpu, page, assets.get(page).unwrap())
            .unwrap();
        fresh.render_scene(
            &gpu,
            &mut list,
            &Camera::new(96, 48),
            &LightFrame::default(),
        );
        assert!(
            incremental == fresh.read_scene(&gpu).unwrap(),
            "the partly uploaded page draws differently from a whole one"
        );
    }

    /// #1063: a thin opaque outline is baked beside each glyph and drawn
    /// under it by the glyph's own quad. The picture is that of the copies
    /// it replaces: each glyph quad at the eight ring offsets in the outline
    /// color, under the fills. Where no outline reaches a neighbour's ink
    /// the line is one quad per glyph; where one does (`AV`), that outline
    /// is a quad of its own and still lies under the neighbour's fill. The
    /// same holds through each pipeline that draws it: the screen channel
    /// and the lit world channel, in both lighting spaces. The world cases
    /// are lit over an opaque backdrop on the text's light layer, so every
    /// pixel takes the light whole: on their own, nine stacked quads sum
    /// their coverage on the light mask where one quad has its true
    /// coverage (`a_baked_outline_takes_light_by_its_coverage`).
    #[test]
    fn a_baked_outline_matches_its_ring_copies() {
        use crate::canvas::text::{Outline, TextChannel, TextStyle};
        use LightingSpace::{Gamma, Linear};
        use TextChannel::{Screen, World};
        let Some(gpu) = gpu() else { return };
        let outline_color = [0.1, 0.0, 0.6, 1.0];
        // (line, size, outline width, pixel scale, fill alpha, kerned into
        // each other, lighting space, channel)
        for (line, px, width, scale, alpha, touching, space, channel) in [
            ("Hi Ho", 24.0, 1.0, 1.0, 1.0, false, Gamma, Screen),
            ("Hi Ho", 24.0, 1.0, 1.0, 0.5, false, Gamma, Screen),
            ("Hi Ho", 16.0, 1.0, 2.0, 1.0, false, Gamma, Screen),
            ("Hi Ho", 24.0, 2.0, 1.0, 1.0, false, Gamma, Screen),
            ("AVAT", 40.0, 2.0, 1.0, 0.5, true, Gamma, Screen),
            ("Hi Ho", 24.0, 1.0, 1.0, 0.5, false, Gamma, World),
            ("Hi Ho", 24.0, 1.0, 1.0, 0.5, false, Linear, Screen),
            ("Hi Ho", 24.0, 1.0, 1.0, 0.5, false, Linear, World),
        ] {
            let case =
                format!("{line:?} {px} px, outline {width}, scale {scale}, {space:?} {channel:?}");
            let (w, h) = ((120.0 * scale) as u32, (56.0 * scale) as u32);
            let mut renderer = Renderer::headless(&gpu, w, h, [0.2, 0.5, 0.3], space);
            renderer.set_ui_scale(scale);
            // The world channel under a light that reaches every pixel.
            let lighting = LightFrame {
                lights: vec![PointLight {
                    energy: 0.5,
                    ..PointLight::analytic(Vec2::new(60.0, 28.0), 400.0, 0.0)
                }],
                ..LightFrame::default()
            };
            let world = channel == World;
            let quads = |list: &DrawList| -> Vec<SpriteInstance> {
                if world {
                    list.world.clone()
                } else {
                    list.screen.clone()
                }
            };
            let mut assets: Assets<Texture> = Assets::new();
            let white = renderer.white_texture(&gpu, &mut assets);
            let backdrop = SpriteInstance {
                scale: Vec2::new(w as f32, h as f32),
                color: [0.3, 0.3, 0.3, 1.0],
                z: -1.0,
                ..SpriteInstance::new(white, Vec2::new(w as f32, h as f32) * 0.5)
            };
            let mut text = plex();
            text.set_pixel_scale(scale);
            let fill = TextStyle::new(px, [1.0, 0.9, 0.2, alpha]);
            let outlined = TextStyle {
                outline: Some(Outline {
                    width,
                    color: outline_color,
                }),
                ..fill
            };
            let at = Vec2::new(8.0, 6.0);

            let mut render = |text: &mut crate::canvas::text::TextRenderer, list: &mut DrawList| {
                if world {
                    list.push(backdrop);
                }
                render_text_lit(&gpu, &mut renderer, &mut assets, text, list, &lighting)
            };
            let mut baked = DrawList::new();
            text.draw(line, at, &outlined, 0.0, channel);
            let picture = render(&mut text, &mut baked);

            let mut fills = DrawList::new();
            text.draw(line, at, &fill, 0.0, channel);
            let plain = render(&mut text, &mut fills);
            let fills: Vec<SpriteInstance> = quads(&fills)
                .into_iter()
                .filter(|quad| quad.texture != white)
                .collect();
            let mut copies = DrawList::new();
            let mut push = |glyph: SpriteInstance| {
                if world {
                    copies.push(glyph);
                } else {
                    copies.push_screen(glyph);
                }
            };
            for k in 0..8 {
                let offset = Vec2::from_angle(std::f32::consts::TAU * k as f32 / 8.0) * width;
                for glyph in &fills {
                    push(SpriteInstance {
                        pos: glyph.pos + offset,
                        color: outline_color,
                        ..*glyph
                    });
                }
            }
            for glyph in &fills {
                push(*glyph);
            }
            let expected = render(&mut text, &mut copies);

            let baked = quads(&baked).len() - usize::from(world);
            let glyphs = fills.len();
            if touching {
                assert!(
                    baked > glyphs && baked <= 2 * glyphs,
                    "{case}: {baked} quads for {glyphs} glyphs"
                );
            } else {
                assert_eq!(baked, glyphs, "{case}: quads");
            }
            assert!(picture != plain, "{case}: no outline drawn");
            // The copies round to 8 bits after each of eight blends, the
            // baked outline once: up to half a step apart per blend.
            let worst = picture
                .iter()
                .zip(&expected)
                .map(|(a, b)| a.abs_diff(*b))
                .max();
            assert!(worst <= Some(4), "{case}: {worst:?} steps from the copies");
        }
    }

    /// #1063: a baked outline is lit by its own coverage. World text with
    /// an outline, over a background no light reaches, under one white
    /// light: a pixel the outline alone covers whole shows the outline
    /// color unlit, and under the light that color times `1 + energy ×
    /// attenuation` there.
    #[test]
    fn a_baked_outline_takes_light_by_its_coverage() {
        use crate::canvas::light::analytic_attenuation;
        use crate::canvas::text::{Outline, TextChannel, TextStyle};
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 120, 56, [0.0; 3], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let mut text = plex();
        let style = TextStyle {
            outline: Some(Outline {
                width: 2.0,
                color: [0.2, 0.4, 0.6, 1.0],
            }),
            ..TextStyle::new(24.0, [1.0; 4])
        };
        let (center, radius, energy) = (Vec2::new(60.0, 28.0), 400.0, 0.5);
        let lit = LightFrame {
            lights: vec![PointLight {
                energy,
                ..PointLight::analytic(center, radius, 0.0)
            }],
            ..LightFrame::default()
        };
        let mut frame = |lighting: &LightFrame| {
            let mut list = DrawList::new();
            text.draw(
                "Hi Ho",
                Vec2::new(8.0, 6.0),
                &style,
                0.0,
                TextChannel::World,
            );
            render_text_lit(
                &gpu,
                &mut renderer,
                &mut assets,
                &mut text,
                &mut list,
                lighting,
            )
        };
        let unlit = frame(&LightFrame::default());
        let lit = frame(&lit);
        let solid: Vec<usize> = unlit
            .chunks_exact(4)
            .enumerate()
            .filter(|(_, p)| *p == [51, 102, 153, 255])
            .map(|(i, _)| i)
            .collect();
        assert!(!solid.is_empty(), "no pixel is outline alone");
        for i in solid {
            let at = Vec2::new((i % 120) as f32 + 0.5, (i / 120) as f32 + 0.5);
            let gain = 1.0 + energy * analytic_attenuation(at.distance(center), radius, 0.0);
            for (channel, base) in [51.0, 102.0, 153.0].into_iter().enumerate() {
                let got = f32::from(lit[i * 4 + channel]);
                assert!(
                    (got - base * gain).abs() <= 1.5,
                    "pixel {at}: channel {channel} is {got}, lit {base} is {}",
                    base * gain
                );
            }
        }
    }

    /// #1063: an unlit frame draws both channels in one pass on the
    /// composited target and shows what the lit passes show for the same
    /// list: translucent, textured, rotated and rounded sprites in the
    /// world under a translucent HUD rect, compared byte for byte with the
    /// frame the scene, light and composite passes make of it under a light
    /// that reaches nothing.
    #[test]
    fn an_unlit_frame_matches_the_lit_passes_pixel_for_pixel() {
        use crate::canvas::draw::Shape;
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::headless(&gpu, 64, 32, [0.3, 0.55, 0.8], LightingSpace::Gamma);
        let mut assets: Assets<Texture> = Assets::new();
        let white = renderer.white_texture(&gpu, &mut assets);
        let checker = assets.insert(
            PathBuf::from("checker.png"),
            Texture {
                width: 2,
                height: 2,
                rgba: [
                    [255, 0, 0, 255],
                    [0, 255, 0, 128],
                    [0, 0, 255, 64],
                    [9, 9, 9, 0],
                ]
                .concat(),
            },
        );
        renderer
            .upload_texture(&gpu, checker, assets.get(checker).unwrap())
            .unwrap();
        let mut list = DrawList::new();
        list.push(SpriteInstance {
            scale: Vec2::new(30.0, 20.0),
            color: [0.9, 0.4, 0.1, 0.6],
            ..SpriteInstance::new(white, Vec2::new(20.0, 14.0))
        });
        list.push(SpriteInstance {
            scale: Vec2::splat(9.0),
            rot: 0.4,
            color: [1.0, 1.0, 1.0, 0.8],
            ..SpriteInstance::new(checker, Vec2::new(30.3, 15.7))
        });
        list.push(SpriteInstance {
            scale: Vec2::new(22.0, 14.0),
            color: [0.1, 0.8, 0.7, 0.7],
            shape: Some(Shape {
                radius: 5.0,
                border: 2.0,
                border_color: [1.0, 1.0, 0.0, 0.5],
            }),
            ..SpriteInstance::new(white, Vec2::new(44.5, 18.0))
        });
        list.push_screen(SpriteInstance {
            scale: Vec2::new(40.0, 6.0),
            color: [0.0, 0.0, 0.0, 0.5],
            ..SpriteInstance::new(white, Vec2::new(32.0, 26.0))
        });
        let camera = Camera::new(64, 32);

        renderer.render_scene(&gpu, &mut list, &camera, &LightFrame::default());
        let unlit = renderer.read_scene(&gpu).unwrap();
        assert!(
            renderer.world.is_none(),
            "the unlit frame took the lit passes"
        );
        renderer.render_scene(&gpu, &mut list, &camera, &inert_lighting());
        let lit = renderer.read_scene(&gpu).unwrap();
        assert!(
            renderer.world.is_some(),
            "the lit frame took the unlit pass"
        );
        assert!(unlit == lit, "the unlit pass and the lit passes differ");
        // The clear, and something drawn over it.
        assert_eq!(unlit[..4], [77, 140, 204, 255]);
        assert!(unlit.chunks_exact(4).any(|p| p != [77, 140, 204, 255]));
    }
}
