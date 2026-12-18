//! Instanced sprite pipeline (AR-6): premultiplied alpha, nearest sampling,
//! z-sorted [`DrawList`] batched into per-page instance runs.
//!
//! Pages hold **premultiplied** texels: uploads take the game's
//! straight-alpha pixels and premultiply them on the way in, so linear
//! filtering ([`SpritePass::set_filter`]) averages coverage-weighted colors
//! and a transparent texel never puts a dark fringe on its neighbour.
//!
//! One static unit-quad vertex buffer + one growable per-frame instance
//! buffer. Small textures (≤ [`MAX_ATLAS_DIM`] px) are shelf-packed into
//! shared 1024×1024 atlas **pages**; larger ones (512×512 light cookies,
//! the 1920×1080 title, PR-11) get standalone pages. Either way a page is
//! one bind group, and the draw walks the pre-sorted list batching adjacent
//! same-page instances — atlasing keeps the common case at one draw call.
//!
//! Atlas placement is invisible to the game: instances address sprites by
//! asset [`Handle`] + pixel `src` rect; [`SpritePass::upload`] records the
//! page + pixel offset and UVs are adjusted at draw. Uploading or
//! [`replacing`](SpritePass::replace) a texture under a handle already on
//! the GPU updates its pixels in place, so the pass lives as long as the
//! game's renderer and glyph pages from `TextRenderer::end_frame` are
//! re-uploaded under their stable handles.
//!
//! **Shapes**: an instance with a [`Shape`] is an anti-aliased rounded rect
//! evaluated in the same shader (see `sprite.wgsl`), so it z-sorts, clips
//! and batches with sprites; it never samples its page and so joins the
//! current batch's page rather than opening a new draw.
//!
//! **Flat quads**: a sprite of a 1×1 opaque white texture (the shared
//! `white_texture` every UI rect, overlay line and fade scales up) is the
//! instance color alone, so it is drawn without sampling and joins the
//! current batch's page the same way. A run of such page-free instances
//! that opens a batch takes the page of the first textured sprite after it,
//! so UI rects interleaved by z with glyph-page text stay one draw.
//!
//! **In-place updates**: a texture uploaded again under its handle at the
//! same size keeps a CPU copy from then on, and each later upload writes
//! only the rows and columns that differ from it. A glyph page that gained
//! one glyph uploads that glyph, not the page.
//!
//! [`SpritePass::draw_stats`] reports the draws the last `prepare` set up
//! per channel ([`SpriteDrawStats`]).
//!
//! **Normal maps (R-6)**: a texture may register a companion normal map
//! ([`SpritePass::upload_normal`]) which is written into the page's parallel
//! **normal page** at the *same placement* as the diffuse — so a sprite's
//! normal shares its UVs and no extra per-instance rect is needed. Normal
//! pages are linear (`Rgba8Unorm` — normal data must not be sRGB-decoded)
//! and bound alongside the diffuse (a shared 1×1 dummy where a page has no
//! normals). Instances flag `has_normal` only when their `normal` handle
//! matches the registered companion.
//!
//! **Two pipelines** over the same shader/vertex state (R-6):
//! - the **scene** pipeline (world channel): MRT — albedo + screen-space
//!   normal + light-mask targets (see `sprite.wgsl` `fs_scene`);
//! - the **screen** pipeline (UI/HUD channel): single target, drawn after
//!   the lighting composite so it bypasses lighting entirely.
//!
//! **Color space** (R-13 parity, D-11): Godot blends all 2D in sRGB
//! ("gamma") space, so by default this pipeline does too — pages are plain
//! `Rgba8Unorm` holding `c × a` (sampled raw, no sRGB decode), modulate
//! colors pass through untouched (Godot multiplies modulates in sRGB), and
//! all blending happens on gamma-space values in the scene target (the
//! swapchain blit is the only place any transfer-function conversion occurs
//! — see `render::blit`). Under [`LightingSpace::Linear`] pages are
//! `Rgba8UnormSrgb` holding the linear premultiplied color re-encoded,
//! `encode(decode(c) × a)`: the hardware decodes each texel to linear before
//! it filters, and the **scene** pipeline blends the linear sample into a
//! half-float linear albedo, taking the modulate as linear. The screen
//! pipeline stays gamma in both modes (the UI), re-encoding a linear page's
//! sample first. Its `screen_format` may be an sRGB format, in which case it
//! writes linear values for the target to encode.

use std::ops::Range;
use std::sync::OnceLock;

use glam::{Affine2, Mat4, Vec2};
use wgpu::util::DeviceExt;

use crate::assets::{Handle, Texture};
use crate::canvas::atlas::ShelfPacker;
use crate::canvas::camera::WorldUnits;
use crate::canvas::draw::{DrawList, Rect, Shape, SpriteInstance};
use crate::canvas::light::mask_bits;
use crate::canvas::{LightingSpace, linear_to_srgb, srgb_to_linear};

/// Textures with both dimensions at or under this many pixels go into shared
/// atlas pages; anything larger stays standalone (AR-6: the game's sprites
/// are ≤ 384 px; the 512×512 lights and 1920×1080 title are not atlased).
pub const MAX_ATLAS_DIM: u32 = 384;

/// Atlas page size in pixels (square). Holds every small sprite of the game
/// with room to spare; more pages open if one fills.
pub const ATLAS_PAGE_SIZE: u32 = 1024;

/// The scene pass's screen-space **normal** target format. Linear (normals
/// are data, not color); rgb = encoded normal premultiplied by sprite alpha.
pub const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The scene pass's **light-mask** target format: rgb = light-layer coverage
/// (layers 1/2/4), a = normal-map weight.
pub const MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Per-instance GPU data. Matches `InstanceInput` in `sprite.wgsl`.
///
/// `model_*` + `translation` pack a 2×3 affine (rotation·size columns +
/// translation, in the channel's camera coordinates — see
/// [`sprite_affine`]). UVs are normalized page coords with flips already
/// folded in (swapped endpoints).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    model_x: [f32; 2],
    model_y: [f32; 2],
    translation: [f32; 2],
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    color: [f32; 4],
    /// rgb = light-mask layer bits, w = has-normal-map flag (R-6).
    misc: [f32; 4],
    /// `x` selects what the fragment draws. `x > 0`: a shape, with half
    /// size, corner radius and border width in local pixels. `0`: a textured
    /// sprite. [`MODE_UNDERLAY`]: a textured sprite over an underlay, `yz`
    /// the underlay's page-UV offset. [`MODE_SOLID`]: the color alone, the
    /// page not sampled.
    shape: [f32; 4],
    /// Shape border or underlay RGBA (straight alpha).
    border_color: [f32; 4],
    /// Where the normal map's +X and +Y point in the normal target
    /// ([`normal_axes`]), xy and zw.
    normal_axes: [f32; 4],
    // Pad the stride to 16-byte alignment.
    _pad: [f32; 2],
}

/// `InstanceRaw::shape.x` of a sprite drawn over an [`Underlay`]
/// (`sprite.wgsl` tests the same value).
///
/// [`Underlay`]: crate::canvas::draw::Underlay
const MODE_UNDERLAY: f32 = -1.0;

/// `InstanceRaw::shape.x` of a sprite whose texture is one opaque white
/// texel: the fragment uses white in place of the page sample.
const MODE_SOLID: f32 = -2.0;

/// Largest texture, in RGBA bytes, the pass keeps a CPU copy of once it is
/// uploaded a second time (a 1024×1024 page). Larger ones are written whole
/// on every upload.
const RETAINED_MAX_BYTES: usize = 4 << 20;

/// One GPU texture page (a shared atlas or a standalone texture): its
/// diffuse texture + optional companion normal page, the bind group, and
/// its pixel size (for UV normalization).
struct Page {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// Companion normal page (same size/placement as the diffuse), created
    /// lazily on the first normal upload targeting this page.
    normal: Option<wgpu::Texture>,
    bind_group: wgpu::BindGroup,
    size: Vec2,
}

/// An atlas page's packer state (indexes into `pages`).
struct AtlasPage {
    page: usize,
    packer: ShelfPacker,
}

/// Where a texture handle's pixels live: which page, at what pixel offset.
struct Entry {
    page: usize,
    offset: Vec2,
    /// The source texture's own size in pixels (full-texture src default).
    size: Vec2,
    /// The registered companion normal-map handle, if any (R-6).
    normal: Option<Handle<Texture>>,
    /// The texture is one opaque white texel, so a sprite of it needs no
    /// page ([`MODE_SOLID`]).
    solid: bool,
    /// The straight-alpha pixels last written to this placement, kept from
    /// the texture's second upload on so later ones write only what changed.
    retained: Option<Vec<u8>>,
}

/// Whether `tex` is a single opaque white texel.
fn is_solid_white(tex: &Texture) -> bool {
    tex.width == 1 && tex.height == 1 && tex.rgba == [255; 4]
}

/// A batched draw run: `count` instances starting at `first`, all on `page`,
/// through camera `camera` (0 = world, 1 = screen), scissored to `scissor`
/// (target pixels; `None` = the full target).
struct Batch {
    camera: usize,
    page: usize,
    first: u32,
    count: u32,
    scissor: Option<[u32; 4]>,
    /// No instance so far samples the page: the first that does may choose it.
    page_free: bool,
}

/// The draws [`SpritePass::draw_world`] and [`SpritePass::draw_screen`]
/// encode for the most recent [`SpritePass::prepare`], per [`DrawList`]
/// channel ([`SpritePass::draw_stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpriteDrawStats {
    pub world: ChannelDrawStats,
    pub screen: ChannelDrawStats,
}

/// One channel's encoded draw work. Both counts are after `prepare`'s
/// culling: an instance whose texture was never uploaded, or whose clip
/// covers no target pixel, is in neither; a partly clipped instance counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChannelDrawStats {
    /// Instanced draw calls: one per run of z-order-adjacent instances that
    /// share a texture page (an atlas page or a standalone texture) and a
    /// clip, so a texture-page or clip change starts another. Shapes and
    /// sprites of the 1×1 white texture sample no page and never start one.
    /// Zero when the channel has nothing to draw, in which case it encodes
    /// no commands.
    pub draws: u32,
    /// Sprite instances (quads) across those draws.
    pub instances: u32,
}

/// Clamp a logical-pixel clip rect to a `target`-sized render target,
/// returning integer `[x, y, w, h]` scissor bounds — or `None` when the
/// clip covers nothing (fully off-target or empty). Pure; unit-tested.
pub fn scissor_px(clip: &Rect, target: (u32, u32)) -> Option<[u32; 4]> {
    let x0 = clip.min.x.floor().max(0.0) as u32;
    let y0 = clip.min.y.floor().max(0.0) as u32;
    let x1 = (clip.max.x.ceil().max(0.0) as u32).min(target.0);
    let y1 = (clip.max.y.ceil().max(0.0) as u32).min(target.1);
    if x0 >= x1 || y0 >= y1 {
        None
    } else {
        Some([x0, y0, x1 - x0, y1 - y0])
    }
}

/// One camera slot: uniform buffer + bind group.
struct CameraSlot {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// A texture or normal map an upload refused, uploading and changing nothing
/// ([`SpritePass::upload`], [`SpritePass::replace`],
/// [`SpritePass::upload_normal`] and the light-cookie upload).
/// [`Texture`]'s fields are public, so a procedurally built texture can
/// break its invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextureError {
    /// `width` or `height` is zero.
    Empty { width: u32, height: u32 },
    /// `rgba` is not `width × height × 4` bytes.
    DataLength { expected: u64, actual: usize },
    /// A side exceeds the device's `max_texture_dimension_2d`.
    TooLarge { width: u32, height: u32, max: u32 },
    /// A normal map's `(width, height)` differs from its diffuse's.
    SizeMismatch {
        expected: (u32, u32),
        actual: (u32, u32),
    },
    /// A normal map named a diffuse texture that has not been uploaded.
    DiffuseNotUploaded,
}

impl std::fmt::Display for TextureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty { width, height } => write!(f, "empty {width}x{height} texture"),
            Self::DataLength { expected, actual } => {
                write!(f, "texture has {actual} RGBA bytes, expected {expected}")
            }
            Self::TooLarge { width, height, max } => {
                write!(
                    f,
                    "{width}x{height} texture exceeds the device's {max} px limit"
                )
            }
            Self::SizeMismatch { expected, actual } => write!(
                f,
                "normal map is {}x{}, its diffuse {}x{}",
                actual.0, actual.1, expected.0, expected.1
            ),
            Self::DiffuseNotUploaded => {
                write!(f, "normal map's diffuse texture is not uploaded")
            }
        }
    }
}

impl std::error::Error for TextureError {}

impl TextureError {
    /// The first invariant `tex` breaks on `device`, if any.
    pub(crate) fn check(device: &wgpu::Device, tex: &Texture) -> Result<(), Self> {
        let (width, height) = (tex.width, tex.height);
        if width == 0 || height == 0 {
            return Err(Self::Empty { width, height });
        }
        let max = device.limits().max_texture_dimension_2d;
        if width > max || height > max {
            return Err(Self::TooLarge { width, height, max });
        }
        let expected = u64::from(width) * u64::from(height) * 4;
        if tex.rgba.len() as u64 != expected {
            return Err(Self::DataLength {
                expected,
                actual: tex.rgba.len(),
            });
        }
        Ok(())
    }
}

/// The instanced sprite pipelines + texture pages + instance buffer.
fn sprite_sampler(device: &wgpu::Device, linear: bool) -> wgpu::Sampler {
    let filter = if linear {
        wgpu::FilterMode::Linear
    } else {
        wgpu::FilterMode::Nearest
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(if linear {
            "sprite sampler (linear)"
        } else {
            "sprite sampler (nearest)"
        }),
        mag_filter: filter,
        min_filter: filter,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    })
}

pub struct SpritePass {
    /// World-channel MRT pipeline (albedo + normal + mask).
    scene_pipeline: wgpu::RenderPipeline,
    /// Screen-channel single-target pipeline (post-composite, unlit).
    screen_pipeline: wgpu::RenderPipeline,
    quad_vb: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: u64,
    /// `[world, screen]` camera uniforms (group 0).
    cameras: [CameraSlot; 2],
    texture_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Shared 1×1 dummy normal view for pages without normal maps.
    default_normal_view: wgpu::TextureView,
    pages: Vec<Page>,
    atlases: Vec<AtlasPage>,
    /// Standalone page indices a resized texture released, reused before a
    /// new page is opened.
    free_pages: Vec<usize>,
    /// Each uploaded texture's placement, at its handle's index.
    entries: Vec<Option<Entry>>,
    /// Scratch reused every frame.
    raw: Vec<InstanceRaw>,
    batches: Vec<Batch>,
    /// Premultiplied texels on their way to a page, reused by every write.
    premultiplied: Vec<u8>,
    /// Render-target size in pixels (set by `prepare`; used to reset the
    /// scissor for unclipped batches).
    target_size: (u32, u32),
    /// The space pages store and sample in (their format and premultiply).
    space: LightingSpace,
    /// The page-pixel rect `[x, y, w, h]` of the latest diffuse write.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    last_write: Option<[u32; 4]>,
}

/// The static unit quad: two triangles spanning `[0,1]²`.
const QUAD_VERTS: &[[f32; 2]] = &[
    [0.0, 0.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
];

const INITIAL_INSTANCE_CAP: u64 = 256;

impl SpritePass {
    /// Build the pipelines: the scene MRT pipeline targeting
    /// `[albedo_format, NORMAL_FORMAT, MASK_FORMAT]`, blending in `space`,
    /// and the screen pipeline targeting `screen_format` alone (the
    /// renderer's composited `render::blit::SCENE_FORMAT`, or a game's own
    /// target). The screen channel is gamma either way: onto an sRGB
    /// `screen_format` it writes linear values the target encodes back, so
    /// opaque pixels match the unorm target's bytes while translucent ones
    /// blend in linear, as that target does. `queue` seeds the shared 1×1
    /// default normal texture.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        albedo_format: wgpu::TextureFormat,
        screen_format: wgpu::TextureFormat,
        space: LightingSpace,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sprite.wgsl").into()),
        });

        // --- Camera uniforms (group 0): world + screen slots.
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite camera bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_slot = |label: &str| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size_of::<[[f32; 4]; 4]>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &camera_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            CameraSlot { buffer, bind_group }
        };
        let cameras = [camera_slot("world camera"), camera_slot("screen camera")];

        // --- Texture page + sampler + companion normal page (group 1).
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite page bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // Nearest sampling for crisp pixel art (AR-6, PR: no mipmaps);
        // `set_filter` switches to linear for scaled, painted art.
        let sampler = sprite_sampler(device, false);

        // Shared dummy normal (flat +Z) for pages without normal maps; only
        // ever sampled with a zero has-normal flag.
        let default_normal = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("default normal (1x1 flat)"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: NORMAL_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[128, 128, 255, 255],
        );
        let default_normal_view =
            default_normal.create_view(&wgpu::TextureViewDescriptor::default());

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprite pipeline layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&texture_bgl)],
            immediate_size: 0,
        });

        let quad_vb_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<[f32; 2]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
        };
        let instance_vb_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<InstanceRaw>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                1 => Float32x2, // model_x
                2 => Float32x2, // model_y
                3 => Float32x2, // translation
                4 => Float32x2, // uv_min
                5 => Float32x2, // uv_max
                6 => Float32x4, // color
                7 => Float32x4, // misc (mask bits + has_normal)
                8 => Float32x4, // shape (half size, radius, border)
                9 => Float32x4, // shape border color
                10 => Float32x4, // normal axes
            ],
        };

        // Premultiplied-alpha blend (AR-6); the MRT targets premultiply their
        // payloads in-shader too, so one blend state serves all targets.
        let premul = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let target = |format: wgpu::TextureFormat| {
            Some(wgpu::ColorTargetState {
                format,
                blend: Some(premul),
                write_mask: wgpu::ColorWrites::ALL,
            })
        };

        let make_pipeline = |label: &str,
                             entry: &str,
                             targets: &[Option<wgpu::ColorTargetState>],
                             constants: &[(&str, f64)]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[
                        Some(quad_vb_layout.clone()),
                        Some(instance_vb_layout.clone()),
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets,
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                // No depth buffer: painter's order via the z-sorted DrawList.
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        // The scene pipeline is the same in both spaces: a linear page's
        // sRGB view hands it linear texels.
        let scene_pipeline = make_pipeline(
            "sprite scene pipeline (MRT)",
            "fs_scene",
            &[
                target(albedo_format),
                target(NORMAL_FORMAT),
                target(MASK_FORMAT),
            ],
            &[],
        );
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let screen_pipeline = make_pipeline(
            "sprite screen pipeline",
            "fs_main",
            &[target(screen_format)],
            &[
                ("PAGE_LINEAR", flag(space == LightingSpace::Linear)),
                ("TARGET_SRGB", flag(screen_format.is_srgb())),
            ],
        );

        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("unit quad VB"),
            contents: bytemuck::cast_slice(QUAD_VERTS),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sprite instance buffer"),
            size: INITIAL_INSTANCE_CAP * size_of::<InstanceRaw>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            scene_pipeline,
            screen_pipeline,
            quad_vb,
            instance_buffer,
            instance_capacity: INITIAL_INSTANCE_CAP,
            cameras,
            texture_bgl,
            sampler,
            default_normal_view,
            pages: Vec::new(),
            atlases: Vec::new(),
            free_pages: Vec::new(),
            entries: Vec::new(),
            raw: Vec::new(),
            batches: Vec::new(),
            premultiplied: Vec::new(),
            target_size: (0, 0),
            space,
            #[cfg(all(test, not(target_arch = "wasm32")))]
            last_write: None,
        }
    }

    /// Whether `handle` has been uploaded already.
    pub fn has_texture(&self, handle: Handle<Texture>) -> bool {
        self.entry(handle).is_some()
    }

    /// `handle`'s placement, once uploaded.
    fn entry(&self, handle: Handle<Texture>) -> Option<&Entry> {
        self.entries.get(handle.index())?.as_ref()
    }

    /// Record `entry` as `handle`'s placement.
    fn set_entry(&mut self, handle: Handle<Texture>, entry: Entry) {
        let index = handle.index();
        if index >= self.entries.len() {
            self.entries.resize_with(index + 1, || None);
        }
        self.entries[index] = Some(entry);
    }

    /// Upload a decoded texture to the GPU under its asset `handle`:
    /// shelf-packed into a shared atlas page when small (≤ [`MAX_ATLAS_DIM`]),
    /// standalone otherwise. A handle already uploaded with `upload` has its
    /// pixels replaced as [`replace`](Self::replace) does, so a texture
    /// changed under its handle (a glyph page returned by
    /// `TextRenderer::end_frame`) reaches the GPU without recreating the
    /// pass. Upload a texture again only when its pixels change: each call
    /// writes them. A handle known only as a normal map gains a diffuse
    /// upload here; use [`replace`](Self::replace) to update its normal-map
    /// pixels. An empty texture, or one whose `rgba` length does not match
    /// its dimensions, is refused with a [`TextureError`].
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        handle: Handle<Texture>,
        tex: &Texture,
    ) -> Result<(), TextureError> {
        if self.has_texture(handle) {
            return self.replace(device, queue, handle, tex).map(drop);
        }
        TextureError::check(device, tex)?;
        let entry = self.place(device, queue, tex);
        self.set_entry(handle, entry);
        Ok(())
    }

    /// Replace a texture's GPU pixels under its existing asset `handle`, so
    /// draw data that already names the handle draws the new pixels from the
    /// next [`prepare`](Self::prepare). The handle may be an ordinary
    /// diffuse upload, a normal map registered with
    /// [`upload_normal`](Self::upload_normal) for one or more diffuse
    /// textures, or both; every role is updated. Returns `Ok(false)`,
    /// uploading nothing, when the handle is unknown in either role
    /// ([`upload`](Self::upload) adds it instead), and a [`TextureError`],
    /// changing nothing, for an invalid texture.
    ///
    /// - **Same dimensions** write into the existing placement: no texture,
    ///   page or bind group is created, and a registered normal map stays
    ///   associated. From the second such write on, only the pixels that
    ///   changed since the last one are uploaded (textures up to 4 MiB of
    ///   RGBA, of which the pass keeps a copy).
    /// - **Changed dimensions** move the texture to a new placement, because
    ///   atlas placements have fixed extents; crossing [`MAX_ATLAS_DIM`]
    ///   moves it between a shared atlas page and a standalone page in
    ///   either direction. Its registered normal map is detached: register a
    ///   matching one again. A standalone page the texture had to itself is
    ///   reused or freed, so repeated resizes do not grow the pass; space in
    ///   a shared atlas page is not reused until the pass is dropped. An
    ///   explicit [`SpriteInstance::src`] must stay within the new
    ///   dimensions.
    /// - **A normal-map handle** writes into each diffuse association of the
    ///   same dimensions and detaches each of different dimensions.
    pub fn replace(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        handle: Handle<Texture>,
        tex: &Texture,
    ) -> Result<bool, TextureError> {
        TextureError::check(device, tex)?;
        let size = Vec2::new(tex.width as f32, tex.height as f32);
        let mut found = false;

        if let Some(entry) = self.entry(handle) {
            found = true;
            if entry.size == size {
                self.rewrite_diffuse(queue, handle, tex);
            } else {
                let old = entry.page;
                self.release_if_exclusive(device, handle, old, tex);
                let entry = self.place(device, queue, tex);
                self.set_entry(handle, entry);
            }
        }

        // Snapshot the owners first: creating a page's lazy normal texture
        // mutates `self`, and one normal handle may serve several diffuses.
        let owners: Vec<_> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(diffuse, entry)| {
                let entry = entry.as_ref()?;
                (entry.normal == Some(handle)).then_some((
                    diffuse,
                    entry.page,
                    entry.offset,
                    entry.size,
                ))
            })
            .collect();
        found |= !owners.is_empty();
        for (diffuse, page, offset, diffuse_size) in owners {
            if diffuse_size != size {
                self.entries[diffuse]
                    .as_mut()
                    .expect("normal owner came from entries")
                    .normal = None;
                continue;
            }
            self.ensure_page_normal(device, page);
            let normal = self.pages[page]
                .normal
                .as_ref()
                .expect("ensure_page_normal just created it");
            write_pixels(queue, normal, offset.x as u32, offset.y as u32, tex);
        }
        Ok(found)
    }

    /// Before `handle` (on page `page`) is placed again for `tex`: when `page`
    /// is a standalone page no other texture uses, put it on the free list
    /// for [`place`](Self::place) to rebuild, freeing its textures now if
    /// `tex` will go to an atlas instead. Indices stay valid for batches
    /// already prepared.
    fn release_if_exclusive(
        &mut self,
        device: &wgpu::Device,
        handle: Handle<Texture>,
        page: usize,
        tex: &Texture,
    ) {
        let shared = self.atlases.iter().any(|atlas| atlas.page == page)
            || self.entries.iter().enumerate().any(|(other, entry)| {
                other != handle.index() && entry.as_ref().is_some_and(|e| e.page == page)
            });
        if shared {
            return;
        }
        if tex.width <= MAX_ATLAS_DIM && tex.height <= MAX_ATLAS_DIM {
            self.pages[page] = self.new_page(device, 1, 1, "released sprite page");
        }
        self.free_pages.push(page);
    }

    /// Allocate a GPU placement for `tex`, upload its pixels, and return the
    /// unassociated entry. Existing handle ownership is managed by callers.
    fn place(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, tex: &Texture) -> Entry {
        let (w, h) = (tex.width, tex.height);
        if w <= MAX_ATLAS_DIM && h <= MAX_ATLAS_DIM {
            let (page, x, y) = self.atlas_spot(device, w, h);
            self.write_diffuse(queue, page, x, y, tex);
            Entry {
                page,
                offset: Vec2::new(x as f32, y as f32),
                size: Vec2::new(w as f32, h as f32),
                normal: None,
                solid: is_solid_white(tex),
                retained: None,
            }
        } else {
            let label = "standalone sprite page";
            let page = if let Some(page) = self.free_pages.pop() {
                self.pages[page] = self.new_page(device, w, h, label);
                page
            } else {
                self.create_page(device, w, h, label)
            };
            self.write_diffuse(queue, page, 0, 0, tex);
            Entry {
                page,
                offset: Vec2::ZERO,
                size: Vec2::new(w as f32, h as f32),
                normal: None,
                solid: false,
                retained: None,
            }
        }
    }

    /// Write `tex`'s straight-alpha pixels into diffuse page `page` at
    /// `(x, y)`, premultiplied for the page's space.
    /// The premultiplied copy goes through the pass's scratch, which grows
    /// only to the largest texture written (D-144: a glyph page republished
    /// each time new glyphs land allocates nothing).
    fn write_diffuse(&mut self, queue: &wgpu::Queue, page: usize, x: u32, y: u32, tex: &Texture) {
        self.premultiplied.clear();
        self.premultiplied.extend_from_slice(&tex.rgba);
        self.write_premultiplied(queue, page, [x, y, tex.width, tex.height]);
    }

    /// Premultiply the straight-alpha pixels gathered in the scratch for
    /// the page's space and write them to page-pixel `rect` (`[x, y, w, h]`)
    /// of diffuse page `page`.
    fn write_premultiplied(&mut self, queue: &wgpu::Queue, page: usize, rect: [u32; 4]) {
        premultiply(self.space, &mut self.premultiplied);
        write_rgba(queue, &self.pages[page].texture, rect, &self.premultiplied);
        #[cfg(all(test, not(target_arch = "wasm32")))]
        {
            self.last_write = Some(rect);
        }
    }

    /// Write `tex` into `handle`'s existing placement of the same size. The
    /// first such write keeps a copy of the pixels (up to
    /// [`RETAINED_MAX_BYTES`]); each later one uploads only the rectangle
    /// that differs from the copy, and nothing when none does.
    fn rewrite_diffuse(&mut self, queue: &wgpu::Queue, handle: Handle<Texture>, tex: &Texture) {
        let index = handle.index();
        let entry = self.entries[index]
            .as_mut()
            .expect("the caller found the entry");
        let (page, x, y) = (entry.page, entry.offset.x as u32, entry.offset.y as u32);
        entry.solid = is_solid_white(tex);
        let mut retained = entry.retained.take();
        if let Some(previous) = &mut retained {
            if let Some([x0, y0, x1, y1]) = changed_rect(previous, &tex.rgba, tex.width) {
                self.premultiplied.clear();
                for row in y0..y1 {
                    let start = ((row * tex.width + x0) * 4) as usize;
                    let end = start + ((x1 - x0) * 4) as usize;
                    self.premultiplied.extend_from_slice(&tex.rgba[start..end]);
                    previous[start..end].copy_from_slice(&tex.rgba[start..end]);
                }
                self.write_premultiplied(queue, page, [x + x0, y + y0, x1 - x0, y1 - y0]);
            }
        } else {
            self.write_diffuse(queue, page, x, y, tex);
            if tex.rgba.len() <= RETAINED_MAX_BYTES {
                retained = Some(tex.rgba.clone());
            }
        }
        self.entries[index]
            .as_mut()
            .expect("the caller found the entry")
            .retained = retained;
    }

    /// Register `normal_handle`/`tex` as the companion normal map of the
    /// already-uploaded `diffuse` texture (R-6): the normal pixels are
    /// written into the page's normal companion at the diffuse's placement,
    /// so instances sample it with the same UVs. The map is tangent-space
    /// XYZ in RGB, +X toward the image's right and +Y toward its top
    /// (green up, as glTF and SGL3D read them); lighting turns it with the
    /// sprite's rotation and mirrors it with its flips and a negative
    /// scale. A different
    /// `normal_handle` replaces the diffuse's current normal map, pixels and
    /// handle; the same handle again changes nothing (use
    /// [`replace`](Self::replace) to update its pixels). An invalid texture,
    /// a new normal map whose dimensions differ from the diffuse's, and a
    /// call before `diffuse`'s [`upload`](Self::upload)
    /// ([`TextureError::DiffuseNotUploaded`]) are refused with a
    /// [`TextureError`].
    pub fn upload_normal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        diffuse: Handle<Texture>,
        normal_handle: Handle<Texture>,
        tex: &Texture,
    ) -> Result<(), TextureError> {
        TextureError::check(device, tex)?;
        let Some(entry) = self.entry(diffuse) else {
            return Err(TextureError::DiffuseNotUploaded);
        };
        if entry.normal == Some(normal_handle) {
            return Ok(());
        }
        if entry.size != Vec2::new(tex.width as f32, tex.height as f32) {
            return Err(TextureError::SizeMismatch {
                expected: (entry.size.x as u32, entry.size.y as u32),
                actual: (tex.width, tex.height),
            });
        }
        let page = entry.page;
        let (x, y) = (entry.offset.x as u32, entry.offset.y as u32);
        self.ensure_page_normal(device, page);
        let normal_tex = self.pages[page]
            .normal
            .as_ref()
            .expect("ensure_page_normal just created it");
        write_pixels(queue, normal_tex, x, y, tex);
        self.entries[diffuse.index()]
            .as_mut()
            .expect("entry checked above")
            .normal = Some(normal_handle);
        Ok(())
    }

    /// Choose how pages are sampled when a sprite is drawn larger or smaller
    /// than its texels: nearest (the default, crisp pixel art) or linear
    /// (smooth, for painted art and UI that scales with the window). Rebuilds
    /// every page's bind group; uploaded textures are untouched.
    pub fn set_filter(&mut self, device: &wgpu::Device, linear: bool) {
        self.sampler = sprite_sampler(device, linear);
        for i in 0..self.pages.len() {
            let normal_view = self.pages[i]
                .normal
                .as_ref()
                .map(|n| n.create_view(&wgpu::TextureViewDescriptor::default()));
            let bind_group = self.page_bind_group(
                device,
                &self.pages[i].view,
                normal_view.as_ref().unwrap_or(&self.default_normal_view),
                "sprite page (refiltered)",
            );
            self.pages[i].bind_group = bind_group;
        }
    }

    /// Create the page's companion normal texture (zero-initialized) and
    /// rebuild the page bind group to bind it. No-op if it already exists.
    fn ensure_page_normal(&mut self, device: &wgpu::Device, page: usize) {
        if self.pages[page].normal.is_some() {
            return;
        }
        let size = self.pages[page].size;
        let normal = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sprite page normal companion"),
            size: wgpu::Extent3d {
                width: size.x as u32,
                height: size.y as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Linear: normal maps are data, never sRGB-decoded.
            format: NORMAL_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let normal_view = normal.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.page_bind_group(
            device,
            &self.pages[page].view,
            &normal_view,
            "sprite page (with normals)",
        );
        self.pages[page].bind_group = bind_group;
        self.pages[page].normal = Some(normal);
    }

    /// Build a page bind group from its diffuse + normal views.
    fn page_bind_group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        normal_view: &wgpu::TextureView,
        label: &str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.texture_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
            ],
        })
    }

    /// Find (or open) an atlas page with room for `w × h`; returns
    /// `(page index, x, y)`.
    fn atlas_spot(&mut self, device: &wgpu::Device, w: u32, h: u32) -> (usize, u32, u32) {
        for atlas in &mut self.atlases {
            if let Some((x, y)) = atlas.packer.insert(w, h) {
                return (atlas.page, x, y);
            }
        }
        let page = self.create_page(
            device,
            ATLAS_PAGE_SIZE,
            ATLAS_PAGE_SIZE,
            "sprite atlas page",
        );
        let mut packer = ShelfPacker::new(ATLAS_PAGE_SIZE, ATLAS_PAGE_SIZE);
        let (x, y) = packer
            .insert(w, h)
            .expect("fresh atlas page must fit a <=MAX_ATLAS_DIM sprite");
        self.atlases.push(AtlasPage { page, packer });
        (page, x, y)
    }

    /// Create an empty page and return its index.
    fn create_page(&mut self, device: &wgpu::Device, w: u32, h: u32, label: &str) -> usize {
        let page = self.new_page(device, w, h, label);
        self.pages.push(page);
        self.pages.len() - 1
    }

    /// An empty page texture + bind group, without a normal companion.
    fn new_page(&self, device: &wgpu::Device, w: u32, h: u32, label: &str) -> Page {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Gamma: raw (no sRGB decode), as 2D blending runs in gamma
            // space like Godot (module docs / D-11). Linear: decoded before
            // filtering.
            format: match self.space {
                LightingSpace::Gamma => wgpu::TextureFormat::Rgba8Unorm,
                LightingSpace::Linear => wgpu::TextureFormat::Rgba8UnormSrgb,
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.page_bind_group(device, &view, &self.default_normal_view, label);
        Page {
            texture,
            view,
            normal: None,
            bind_group,
            size: Vec2::new(w as f32, h as f32),
        }
    }

    /// Convert a **pre-sorted** [`DrawList`] into batched GPU instances and
    /// upload them (one buffer write) together with the camera uniforms.
    /// `target_size` is the render target's pixel size — per-instance
    /// `clip` rects are scaled by `clip_scale` (layout units → target
    /// pixels; `1.0` when the target IS the layout space), clamped to the
    /// target and become per-batch scissors; fully clipped-out instances
    /// are dropped here. World-channel instances are laid out in the world
    /// camera's `world_units` (their `pos`/`scale` are pixels by default);
    /// the screen channel is always y-down logical pixels. Call once per
    /// frame; [`draw_world`](Self::draw_world) and
    /// [`draw_screen`](Self::draw_screen) then encode the batches into
    /// their passes. Instances whose texture was never uploaded are skipped.
    /// The instance buffer holds at most the device's `max_buffer_size`
    /// worth of instances (about 3.3 million at wgpu's default 256 MiB);
    /// the first that many in draw order (world, then screen) are drawn and
    /// the rest are dropped, as [`draw_stats`](Self::draw_stats) reports.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &DrawList,
        world_vp: Mat4,
        world_units: WorldUnits,
        screen_vp: Mat4,
        target_size: (u32, u32),
        clip_scale: f32,
    ) {
        self.prepare_channels(
            device,
            queue,
            list,
            Some((world_vp, world_units)),
            screen_vp,
            target_size,
            clip_scale,
        );
    }

    /// [`prepare`](Self::prepare) with the world channel optional: `None`
    /// prepares the screen channel alone, leaving the world channel's
    /// instances unconverted and unuploaded, so
    /// [`draw_world`](Self::draw_world) encodes nothing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_channels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &DrawList,
        world: Option<(Mat4, WorldUnits)>,
        screen_vp: Mat4,
        target_size: (u32, u32),
        clip_scale: f32,
    ) {
        // --- Convert + batch. Scratch vectors persist across frames.
        self.raw.clear();
        self.batches.clear();
        self.target_size = target_size;
        // The most instances one buffer the device accepts can hold.
        let max_instances = device.limits().max_buffer_size / size_of::<InstanceRaw>() as u64;
        let world_channel = world.map(|(_, units)| (0usize, &list.world, units));
        let channels =
            world_channel
                .into_iter()
                .chain([(1usize, &list.screen, WorldUnits::default())]);
        'convert: for (camera, channel, units) in channels {
            for inst in channel {
                if self.raw.len() as u64 >= max_instances {
                    break 'convert; // over the device's buffer limit: drop the rest
                }
                let Some(entry) = self
                    .entries
                    .get(inst.texture.index())
                    .and_then(Option::as_ref)
                else {
                    continue; // never uploaded — skip, never panic mid-frame
                };
                let scissor = match &inst.clip {
                    // `x * 1.0 == x` exactly: the game path (scale 1) is
                    // bit-identical to the pre-scale behavior (D-11).
                    Some(clip) => match scissor_px(
                        &Rect {
                            min: clip.min * clip_scale,
                            max: clip.max * clip_scale,
                        },
                        target_size,
                    ) {
                        Some(s) => Some(s),
                        None => continue, // clip covers nothing — cull
                    },
                    None => None,
                };
                // The page the instance samples; `None` for a shape or a
                // flat white quad, which sample none and so never split a
                // run of draws.
                let (page, raw) = match &inst.shape {
                    None => {
                        let raw = to_raw(inst, entry, self.pages[entry.page].size, units);
                        ((raw.shape[0] != MODE_SOLID).then_some(entry.page), raw)
                    }
                    Some(shape) => {
                        let Some(raw) = shape_raw(inst, shape, entry, units) else {
                            continue; // empty box — nothing to draw
                        };
                        (None, raw)
                    }
                };
                let index = self.raw.len() as u32;
                self.raw.push(raw);
                match self.batches.last_mut() {
                    Some(b)
                        if b.camera == camera
                            && b.scissor == scissor
                            && page.is_none_or(|page| b.page_free || b.page == page) =>
                    {
                        // A run that has sampled no page yet takes this one.
                        if let Some(page) = page {
                            b.page = page;
                            b.page_free = false;
                        }
                        b.count += 1;
                    }
                    _ => self.batches.push(Batch {
                        camera,
                        page: page.unwrap_or(entry.page),
                        first: index,
                        count: 1,
                        scissor,
                        page_free: page.is_none(),
                    }),
                }
            }
        }
        if self.raw.is_empty() {
            return;
        }

        // --- Upload cameras + instances (grow the buffer as needed).
        if let Some((world_vp, _)) = world {
            queue.write_buffer(
                &self.cameras[0].buffer,
                0,
                bytemuck::cast_slice(&world_vp.to_cols_array()),
            );
        }
        queue.write_buffer(
            &self.cameras[1].buffer,
            0,
            bytemuck::cast_slice(&screen_vp.to_cols_array()),
        );
        let needed = self.raw.len() as u64;
        if needed > self.instance_capacity {
            let new_cap = needed.next_power_of_two().min(max_instances);
            self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sprite instance buffer"),
                size: new_cap * size_of::<InstanceRaw>() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_capacity = new_cap;
        }
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.raw));
    }

    /// What the most recent [`prepare`](Self::prepare) set up for
    /// [`draw_world`](Self::draw_world) and
    /// [`draw_screen`](Self::draw_screen) to encode, whether or not they are
    /// called (see [`ChannelDrawStats`]). These are encoded commands, not GPU
    /// work: an unclipped sprite outside the target still counts.
    pub fn draw_stats(&self) -> SpriteDrawStats {
        let mut stats = SpriteDrawStats::default();
        for batch in &self.batches {
            let channel = if batch.camera == 0 {
                &mut stats.world
            } else {
                &mut stats.screen
            };
            channel.draws += 1;
            channel.instances += batch.count;
        }
        stats
    }

    /// Instance-buffer capacity in instances; grows only past it.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn instance_capacity(&self) -> u64 {
        self.instance_capacity
    }

    /// The page-pixel rect `[x, y, w, h]` of the latest diffuse write.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn last_write(&self) -> Option<[u32; 4]> {
        self.last_write
    }

    /// Texture pages (shared atlas + standalone) opened so far.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Encode the world-channel batches into the scene MRT pass.
    pub fn draw_world(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_channel(pass, &self.scene_pipeline, 0);
    }

    /// Whether the prepared frame has any screen-channel batches to draw.
    pub fn has_screen_draws(&self) -> bool {
        self.batches.iter().any(|b| b.camera == 1)
    }

    /// Encode the screen-channel batches into the (post-composite,
    /// single-target) UI pass.
    pub fn draw_screen(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_channel(pass, &self.screen_pipeline, 1);
    }

    /// Encode the world-channel batches into a single `screen_format`
    /// target: the albedo alone, with no normal or light-mask output. Under
    /// [`LightingSpace::Gamma`] the screen pipeline's color is the scene
    /// pipeline's albedo, so an unlit frame drawn this way holds the pixels
    /// the lit passes would composite from an identity `LightFrame`.
    pub(crate) fn draw_world_unlit(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_channel(pass, &self.screen_pipeline, 0);
    }

    fn draw_channel(
        &self,
        pass: &mut impl PassEncoder,
        pipeline: &wgpu::RenderPipeline,
        camera: usize,
    ) {
        if !self.batches.iter().any(|b| b.camera == camera) {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(0, self.quad_vb.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        pass.set_bind_group(0, &self.cameras[camera].bind_group);
        let (tw, th) = self.target_size;
        let mut scissor_active = false;
        for batch in self.batches.iter().filter(|b| b.camera == camera) {
            match batch.scissor {
                Some([x, y, w, h]) => {
                    pass.set_scissor_rect(x, y, w, h);
                    scissor_active = true;
                }
                None if scissor_active => {
                    pass.set_scissor_rect(0, 0, tw, th);
                    scissor_active = false;
                }
                None => {}
            }
            pass.set_bind_group(1, &self.pages[batch.page].bind_group);
            pass.draw(
                0..QUAD_VERTS.len() as u32,
                batch.first..batch.first + batch.count,
            );
        }
        if scissor_active {
            pass.set_scissor_rect(0, 0, tw, th);
        }
    }
}

/// The render-pass commands the sprite pass encodes: a [`wgpu::RenderPass`]
/// in use; the GPU tests record them to observe the encoded draws.
trait PassEncoder {
    fn set_pipeline(&mut self, pipeline: &wgpu::RenderPipeline);
    fn set_vertex_buffer(&mut self, slot: u32, slice: wgpu::BufferSlice<'_>);
    fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup);
    fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32);
    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>);
}

impl PassEncoder for wgpu::RenderPass<'_> {
    fn set_pipeline(&mut self, pipeline: &wgpu::RenderPipeline) {
        wgpu::RenderPass::set_pipeline(self, pipeline);
    }
    fn set_vertex_buffer(&mut self, slot: u32, slice: wgpu::BufferSlice<'_>) {
        wgpu::RenderPass::set_vertex_buffer(self, slot, slice);
    }
    fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup) {
        wgpu::RenderPass::set_bind_group(self, index, group, &[]);
    }
    fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        wgpu::RenderPass::set_scissor_rect(self, x, y, width, height);
    }
    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        wgpu::RenderPass::draw(self, vertices, instances);
    }
}

/// Write a decoded texture's pixels into `texture` at `(x, y)` as given.
fn write_pixels(queue: &wgpu::Queue, texture: &wgpu::Texture, x: u32, y: u32, tex: &Texture) {
    write_rgba(queue, texture, [x, y, tex.width, tex.height], &tex.rgba);
}

/// Write tightly packed `rgba` into `texture`'s pixel rect `[x, y, w, h]`.
fn write_rgba(queue: &wgpu::Queue, texture: &wgpu::Texture, rect: [u32; 4], rgba: &[u8]) {
    let [x, y, width, height] = rect;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// The smallest pixel rect `[x0, y0, x1, y1)` holding every pixel at which
/// `previous` and `current` (RGBA8 images `width` pixels wide, of equal
/// length) differ; `None` when they are equal.
fn changed_rect(previous: &[u8], current: &[u8], width: u32) -> Option<[u32; 4]> {
    let width = width as usize;
    let rows = || {
        previous
            .chunks_exact(width * 4)
            .zip(current.chunks_exact(width * 4))
    };
    let top = rows().position(|(a, b)| a != b)?;
    let bottom = rows().rposition(|(a, b)| a != b)?;
    // Each row narrows the search: only pixels left of `x0` can lower it and
    // only pixels from `x1` on can raise it.
    let (mut x0, mut x1) = (width, 0);
    for (a, b) in rows().take(bottom + 1).skip(top) {
        let pixels = |from: usize, to: usize| {
            a[from * 4..to * 4]
                .chunks_exact(4)
                .zip(b[from * 4..to * 4].chunks_exact(4))
        };
        if let Some(first) = pixels(0, x0).position(|(p, q)| p != q) {
            x0 = first;
        }
        if let Some(last) = pixels(x1, width).rposition(|(p, q)| p != q) {
            x1 += last + 1;
        }
    }
    Some([x0 as u32, top as u32, x1 as u32, bottom as u32 + 1])
}

/// Premultiply straight-alpha RGBA8 `rgba` in place for a page in `space`,
/// alpha kept: gamma pages hold `c × a`, linear pages the linear
/// premultiplied color re-encoded, `encode(decode(c) × a)`, which their sRGB
/// view decodes to `decode(c) × a`. Both round to the nearest byte, so
/// opaque and fully transparent texels are exact.
fn premultiply(space: LightingSpace, rgba: &mut [u8]) {
    let out = rgba;
    match space {
        LightingSpace::Gamma => {
            for px in out.chunks_exact_mut(4) {
                let a = u32::from(px[3]);
                for c in &mut px[..3] {
                    // Exact rounding: `c·a / 255` is never a half (255 is odd).
                    *c = u8::try_from((u32::from(*c) * a + 127) / 255).expect("≤ 255");
                }
            }
        }
        LightingSpace::Linear => {
            let lut = linear_premultiply_lut();
            for px in out.chunks_exact_mut(4) {
                let row = &lut[usize::from(px[3])];
                for c in &mut px[..3] {
                    *c = row[usize::from(*c)];
                }
            }
        }
    }
}

/// `encode(decode(c / 255) × a / 255)` as a byte, indexed `[a][c]`: the
/// linear premultiply per byte pair, built once (64 KiB) so a glyph page
/// upload costs a lookup per channel rather than two `powf`.
fn linear_premultiply_lut() -> &'static [[u8; 256]] {
    static LUT: OnceLock<Box<[[u8; 256]]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = vec![[0u8; 256]; 256].into_boxed_slice();
        for (a, row) in (0..=255u8).zip(lut.iter_mut()) {
            for (c, out) in (0..=255u8).zip(row.iter_mut()) {
                let linear = srgb_to_linear(f32::from(c) / 255.0) * f32::from(a) / 255.0;
                // In [0, 255] after rounding: the cast cannot truncate.
                *out = (linear_to_srgb(linear) * 255.0).round() as u8;
            }
        }
        lut
    })
}

/// The 2×3 affine placing a sprite's unit quad in its camera's coordinates:
/// the `x`/`y` columns are the quad's texture-right and texture-down axes
/// (rotated, sized) and the translation is the unit quad's `(0,0)` corner —
/// the texture's top-left texel. `size_px` is the source rect size times
/// the instance scale, in pixels; the quad spans `size_px /
/// pixels_per_unit` in `units`, centered on `pos`.
///
/// `rot` is the standard rotation in world axes — on screen that reads
/// **clockwise** under the y-down pixel convention (Godot) and
/// **counter-clockwise** when `y_up`. When `y_up` the texture-down axis is
/// negated so the top row lands at the larger world y (the screen top)
/// instead of the sprite rendering upside-down. Flips are not applied here
/// (they fold into the UVs). Pure; unit-tested. The default units multiply
/// and divide by `1.0` only — exact, so the pixel path is bit-identical.
pub fn sprite_affine(pos: Vec2, rot: f32, size_px: Vec2, units: WorldUnits) -> Affine2 {
    let quad = size_px / units.pixels_per_unit;
    let (sin, cos) = rot.sin_cos();
    let col_x = Vec2::new(cos, sin) * quad.x;
    let col_y = Vec2::new(-sin, cos) * quad.y * units.screen_y_sign();
    // `pos` is the sprite center; the unit quad's origin is its corner.
    let translation = pos - (col_x + col_y) * 0.5;
    Affine2::from_cols(col_x, col_y, translation)
}

/// Convert one [`SpriteInstance`] to GPU form: build the centered 2×3 affine
/// ([`sprite_affine`] in `units`), resolve the src rect against the page
/// placement, fold flips into the UV endpoints, and pass the modulate color
/// through.
fn to_raw(inst: &SpriteInstance, entry: &Entry, page_size: Vec2, units: WorldUnits) -> InstanceRaw {
    let src = inst
        .src
        .unwrap_or(Rect::new(0.0, 0.0, entry.size.x, entry.size.y));
    let affine = sprite_affine(inst.pos, inst.rot, src.size() * inst.scale, units);

    // Page UVs; swapping an axis's endpoints flips it. The fragment stage
    // keeps samples half a texel inside this rect (`sprite.wgsl`), so linear
    // sampling never blends in the neighbouring atlas entry.
    let mut uv_min = (entry.offset + src.min) / page_size;
    let mut uv_max = (entry.offset + src.max) / page_size;
    if inst.flip_x {
        std::mem::swap(&mut uv_min.x, &mut uv_max.x);
    }
    if inst.flip_y {
        std::mem::swap(&mut uv_min.y, &mut uv_max.y);
    }

    // R-6: the instance samples the page's normal companion only when its
    // normal handle is the page's registered companion for this diffuse.
    let has_normal = inst.normal.is_some() && inst.normal == entry.normal;
    let bits = mask_bits(inst.light_mask);

    let (shape, border_color) = if let Some(underlay) = inst.underlay {
        let offset = underlay.offset / page_size;
        ([MODE_UNDERLAY, offset.x, offset.y, 0.0], underlay.color)
    } else if entry.solid
        && !has_normal
        && inst
            .src
            .is_none_or(|src| src.min.cmpge(Vec2::ZERO).all() && src.max.cmple(entry.size).all())
    {
        // Every sample of a white texel is white: the page is not needed.
        ([MODE_SOLID, 0.0, 0.0, 0.0], [0.0; 4])
    } else {
        ([0.0; 4], [0.0; 4])
    };

    InstanceRaw {
        model_x: affine.matrix2.x_axis.to_array(),
        model_y: affine.matrix2.y_axis.to_array(),
        translation: affine.translation.to_array(),
        uv_min: uv_min.to_array(),
        uv_max: uv_max.to_array(),
        // Modulate passes through raw — Godot multiplies modulates on
        // sRGB values and the pipeline blends in gamma space (D-11).
        color: inst.color,
        misc: [
            bits[0],
            bits[1],
            bits[2],
            if has_normal { 1.0 } else { 0.0 },
        ],
        shape,
        border_color,
        normal_axes: normal_axes(affine, inst.flip_x, inst.flip_y, units),
        _pad: [0.0; 2],
    }
}

/// Where a sprite's normal map's +X (its image's right) and +Y (its image's
/// up, toward its top row) point in the normal target, whose space is the
/// unrotated world-aligned y-down frame in world units: unit vectors, xy and
/// zw. They are the quad's texture-right and texture-up axes as `affine`
/// (from [`sprite_affine`]) places them, a negative scale's mirror included,
/// reversed where the sprite is flipped, with world y turned y-down by
/// `units`, matching how `light.wgsl` builds its light vector (`lv`). Because
/// both the stored normal and `light.wgsl`'s light vector stay in this
/// unrotated world-aligned y-down frame, `dot(N, L)` is invariant under
/// [`Camera::rotation`](crate::canvas::camera::Camera::rotation) and no
/// camera rotation needs to be applied to either vector. Godot b130438 turns
/// a `CanvasItem`'s normal similarly (`servers/rendering/renderer_rd/shaders/
/// canvas.glsl` 653–661, 708–712: x and y reversed by a flipped source
/// rect's sign, then the item's normalized world axes).
fn normal_axes(affine: Affine2, flip_x: bool, flip_y: bool, units: WorldUnits) -> [f32; 4] {
    let screen = |axis: Vec2| Vec2::new(axis.x, axis.y * units.screen_y_sign()).normalize_or_zero();
    let flipped = |flip: bool| if flip { -1.0 } else { 1.0 };
    let right = screen(affine.matrix2.x_axis) * flipped(flip_x);
    let up = -screen(affine.matrix2.y_axis) * flipped(flip_y);
    [right.x, right.y, up.x, up.y]
}

/// How far, in local pixels, a shape's quad extends past its box so the
/// outer half of the anti-aliasing ramp is rasterized (enough down to half
/// a target pixel per local pixel; rotated edges need it most).
const SHAPE_MARGIN: f32 = 1.0;

/// Convert a [`Shape`] instance to GPU form: the box is the natural size
/// times `scale` (as for [`to_raw`]); the quad grows by [`SHAPE_MARGIN`] on
/// every side and its UV rect carries the local pixel extent instead of
/// page coordinates. `None` for an empty (or NaN) box.
fn shape_raw(
    inst: &SpriteInstance,
    shape: &Shape,
    entry: &Entry,
    units: WorldUnits,
) -> Option<InstanceRaw> {
    let natural = inst.src.map_or(entry.size, |src| src.size());
    let half = (natural * inst.scale).abs() * 0.5;
    if !(half.x > 0.0 && half.y > 0.0) {
        return None;
    }
    let extent = half + Vec2::splat(SHAPE_MARGIN);
    let affine = sprite_affine(inst.pos, inst.rot, extent * 2.0, units);
    let bits = mask_bits(inst.light_mask);
    Some(InstanceRaw {
        model_x: affine.matrix2.x_axis.to_array(),
        model_y: affine.matrix2.y_axis.to_array(),
        translation: affine.translation.to_array(),
        uv_min: (-extent).to_array(),
        uv_max: extent.to_array(),
        color: inst.color,
        misc: [bits[0], bits[1], bits[2], 0.0],
        shape: [half.x, half.y, shape.radius, shape.border.max(0.0)],
        border_color: shape.border_color,
        // A shape writes the flat normal.
        normal_axes: [0.0; 4],
        _pad: [0.0; 2],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Logical clip rects clamp to the target and round outward; empty or
    /// fully off-target clips yield `None` (the instance is culled).
    #[wasm_bindgen_test(unsupported = test)]
    fn scissor_px_clamps_and_culls() {
        let target = (960, 540);
        assert_eq!(
            scissor_px(&Rect::new(10.5, 20.5, 100.0, 50.0), target),
            Some([10, 20, 101, 51])
        );
        // Clamped to the target edges.
        assert_eq!(
            scissor_px(&Rect::new(-50.0, -50.0, 2000.0, 2000.0), target),
            Some([0, 0, 960, 540])
        );
        // Fully off-target or empty → None.
        assert_eq!(
            scissor_px(&Rect::new(1000.0, 0.0, 50.0, 50.0), target),
            None
        );
        assert_eq!(
            scissor_px(&Rect::new(-100.0, 0.0, 50.0, 50.0), target),
            None
        );
        assert_eq!(scissor_px(&Rect::new(10.0, 10.0, 0.0, 0.0), target), None);
    }

    fn assert_close(a: Vec2, b: Vec2) {
        assert!((a - b).length() < 1e-4, "expected {b:?}, got {a:?}");
    }

    /// Pixel convention: a 32×16 px sprite centered at (100, 50) has its
    /// texture top-left at (84, 42) and spans +32 right, +16 down. A
    /// quarter-turn (positive) sends the texture-right axis **down** the
    /// screen — clockwise in y-down space (Godot).
    #[wasm_bindgen_test(unsupported = test)]
    fn sprite_affine_pixels_are_y_down_clockwise() {
        let units = WorldUnits::default();
        let a = sprite_affine(Vec2::new(100.0, 50.0), 0.0, Vec2::new(32.0, 16.0), units);
        assert_eq!(a.matrix2.x_axis, Vec2::new(32.0, 0.0));
        assert_eq!(a.matrix2.y_axis, Vec2::new(0.0, 16.0));
        assert_eq!(a.translation, Vec2::new(84.0, 42.0));
        assert_eq!(a.transform_point2(Vec2::ONE), Vec2::new(116.0, 58.0));

        let turned = sprite_affine(
            Vec2::ZERO,
            std::f32::consts::FRAC_PI_2,
            Vec2::new(32.0, 16.0),
            units,
        );
        assert_close(turned.matrix2.x_axis, Vec2::new(0.0, 32.0));
        assert_close(turned.matrix2.y_axis, Vec2::new(-16.0, 0.0));
    }

    /// At 32 px/unit, y-up, a 32×32 src at scale 1 spans exactly 1×1 units:
    /// the texture's top row sits at `pos.y + 0.5` (the larger world y) and
    /// its bottom row at `pos.y - 0.5`. A positive quarter-turn sends the
    /// texture-right axis to +y world — **up** the screen, counter-clockwise.
    #[wasm_bindgen_test(unsupported = test)]
    fn sprite_affine_units_y_up_spans_one_unit_top_up() {
        let units = WorldUnits {
            pixels_per_unit: 32.0,
            y_up: true,
        };
        let pos = Vec2::new(3.0, -2.0);
        let a = sprite_affine(pos, 0.0, Vec2::new(32.0, 32.0), units);
        assert_eq!(a.matrix2.x_axis, Vec2::new(1.0, 0.0));
        assert_eq!(a.matrix2.y_axis, Vec2::new(0.0, -1.0));
        // Corner (0,0) = texture top-left; (1,1) = texture bottom-right.
        assert_eq!(a.transform_point2(Vec2::ZERO), Vec2::new(2.5, -1.5));
        assert_eq!(a.transform_point2(Vec2::ONE), Vec2::new(3.5, -2.5));

        let turned = sprite_affine(pos, std::f32::consts::FRAC_PI_2, Vec2::splat(32.0), units);
        assert_close(turned.matrix2.x_axis, Vec2::new(0.0, 1.0));
        assert_close(turned.matrix2.y_axis, Vec2::new(1.0, 0.0));
    }

    /// Units without the flip scale only: at 32 px/unit y-down, a 64×32 src
    /// at scale (1, 2) is a 2×2 unit quad whose texture-down axis still
    /// points to +y, top-left at `pos - (1, 1)`.
    #[wasm_bindgen_test(unsupported = test)]
    fn sprite_affine_units_y_down_scales_only() {
        let units = WorldUnits {
            pixels_per_unit: 32.0,
            y_up: false,
        };
        let a = sprite_affine(
            Vec2::new(10.0, 20.0),
            0.0,
            Vec2::new(64.0, 32.0) * Vec2::new(1.0, 2.0),
            units,
        );
        assert_eq!(a.matrix2.x_axis, Vec2::new(2.0, 0.0));
        assert_eq!(a.matrix2.y_axis, Vec2::new(0.0, 2.0));
        assert_eq!(a.translation, Vec2::new(9.0, 19.0));
    }

    /// Premultiplying on upload leaves every opaque texel's bytes as the
    /// game gave them in both spaces (the linear premultiply's sRGB round
    /// trip included) and zeroes every fully transparent texel's color.
    #[wasm_bindgen_test(unsupported = test)]
    fn premultiply_keeps_opaque_texels_and_clears_transparent_ones() {
        let premultiplied = |space, rgba: &[u8]| {
            let mut out = rgba.to_vec();
            premultiply(space, &mut out);
            out
        };
        let opaque: Vec<u8> = (0..=255u8).flat_map(|c| [c, 255 - c, c / 2, 255]).collect();
        let clear: Vec<u8> = (0..=255u8).flat_map(|c| [c, 255 - c, c / 2, 0]).collect();
        let cleared: Vec<u8> = clear.chunks_exact(4).flat_map(|_| [0; 4]).collect();
        for space in [LightingSpace::Gamma, LightingSpace::Linear] {
            assert_eq!(premultiplied(space, &opaque), opaque, "{space:?}");
            assert_eq!(premultiplied(space, &clear), cleared, "{space:?}");
        }
    }
}

/// Headless GPU tests: the real scene pipelines over a 4×4 target.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_tests {
    use super::*;
    use crate::assets::Assets;
    use crate::canvas::camera::Camera;
    use crate::canvas::test_gpu::{device, read_texture, rgba16f_to_f32};
    use crate::canvas::text::GLYPH_PAGE_SIZE;

    const SIZE: u32 = 4;

    fn flat(width: u32, height: u32, rgba: [u8; 4]) -> Texture {
        Texture {
            width,
            height,
            rgba: rgba.repeat((width * height) as usize),
        }
    }

    /// Draw `list` through `pass` and return raw albedo and normal targets.
    fn draw_targets(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut SpritePass,
        list: &DrawList,
        albedo_format: wgpu::TextureFormat,
        bytes_per_pixel: u32,
    ) -> (Vec<u8>, Vec<u8>) {
        draw_targets_in(
            device,
            queue,
            pass,
            list,
            albedo_format,
            bytes_per_pixel,
            WorldUnits::default(),
        )
    }

    /// [`draw_targets`] through a world camera in `units`.
    fn draw_targets_in(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut SpritePass,
        list: &DrawList,
        albedo_format: wgpu::TextureFormat,
        bytes_per_pixel: u32,
        units: WorldUnits,
    ) -> (Vec<u8>, Vec<u8>) {
        let world = Camera::new(SIZE, SIZE).with_units(units).view_proj();
        let screen = Camera::new(SIZE, SIZE).view_proj();
        pass.prepare(device, queue, list, world, units, screen, (SIZE, SIZE), 1.0);

        let target = |format: wgpu::TextureFormat, extra: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene test target"),
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | extra,
                view_formats: &[],
            })
        };
        let albedo = target(albedo_format, wgpu::TextureUsages::COPY_SRC);
        let normal = target(NORMAL_FORMAT, wgpu::TextureUsages::COPY_SRC);
        let mask = target(MASK_FORMAT, wgpu::TextureUsages::empty());
        let views: Vec<_> = [&albedo, &normal, &mask]
            .into_iter()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()))
            .collect();
        let attachments: Vec<_> = views
            .iter()
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene test pass"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.draw_world(&mut rp);
        }
        queue.submit(Some(encoder.finish()));
        (
            read_texture(device, queue, &albedo, SIZE, SIZE, bytes_per_pixel),
            read_texture(device, queue, &normal, SIZE, SIZE, 4),
        )
    }

    fn draw_albedo(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut SpritePass,
        list: &DrawList,
        albedo_format: wgpu::TextureFormat,
        bytes_per_pixel: u32,
    ) -> Vec<u8> {
        draw_targets(device, queue, pass, list, albedo_format, bytes_per_pixel).0
    }

    /// Draw one `texel`-colored 1×1 sprite scaled over the whole 4×4 target
    /// through `space`'s scene pipeline and read the albedo target back
    /// (raw bytes in that space's albedo format). `None` without an adapter.
    fn scene_albedo(space: LightingSpace, texel: [u8; 4]) -> Option<Vec<u8>> {
        let (device, queue) = device()?;
        let (albedo_format, bytes_per_pixel) = match space {
            LightingSpace::Gamma => (wgpu::TextureFormat::Rgba8Unorm, 4),
            LightingSpace::Linear => (wgpu::TextureFormat::Rgba16Float, 8),
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            albedo_format,
            wgpu::TextureFormat::Rgba8Unorm,
            space,
        );
        let mut assets = Assets::<Texture>::new();
        let handle = assets.insert(
            "texel.png".into(),
            Texture {
                width: 1,
                height: 1,
                rgba: texel.to_vec(),
            },
        );
        pass.upload(
            &device,
            &queue,
            handle,
            assets.get(handle).expect("inserted"),
        )
        .unwrap();

        let mut list = DrawList::new();
        list.push(SpriteInstance {
            scale: Vec2::splat(SIZE as f32),
            ..SpriteInstance::new(handle, Vec2::splat(SIZE as f32 / 2.0))
        });
        Some(draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            albedo_format,
            bytes_per_pixel,
        ))
    }

    /// Replacing texture pixels preserves the draw handle. Equal dimensions
    /// update the existing placement and keep its compatible normal map;
    /// changed dimensions relocate the diffuse and disable the stale normal.
    #[test]
    fn replacement_updates_pixels_and_detaches_incompatible_normal() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let diffuse = assets.insert("diffuse.png".into(), flat(1, 1, [220, 30, 20, 255]));
        let normal = assets.insert("normal.png".into(), flat(1, 1, [128, 128, 255, 255]));
        pass.upload(&device, &queue, diffuse, assets.get(diffuse).unwrap())
            .unwrap();
        pass.upload_normal(
            &device,
            &queue,
            diffuse,
            normal,
            assets.get(normal).unwrap(),
        )
        .unwrap();

        let mut list = DrawList::new();
        list.push(SpriteInstance {
            scale: Vec2::splat(SIZE as f32),
            normal: Some(normal),
            ..SpriteInstance::new(diffuse, Vec2::splat(SIZE as f32 / 2.0))
        });

        assert!(
            pass.replace(&device, &queue, diffuse, &flat(1, 1, [20, 210, 40, 255]),)
                .unwrap()
        );
        let pixels = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [20, 210, 40, 255]),
            "same-size replacement did not reach the GPU: {:?}",
            &pixels[..4]
        );
        assert_eq!(pass.raw[0].misc[3], 1.0, "compatible normal was detached");

        let resized = Texture {
            width: 2,
            height: 1,
            rgba: [30, 50, 230, 255, 230, 180, 20, 255].to_vec(),
        };
        assert!(pass.replace(&device, &queue, diffuse, &resized).unwrap());
        let mut resized_list = DrawList::new();
        resized_list.push(SpriteInstance {
            scale: Vec2::new(2.0, SIZE as f32),
            normal: Some(normal),
            ..SpriteInstance::new(diffuse, Vec2::splat(SIZE as f32 / 2.0))
        });
        let pixels = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &resized_list,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        for row in pixels.chunks_exact((SIZE * 4) as usize) {
            assert_eq!(&row[..8], [30, 50, 230, 255, 30, 50, 230, 255]);
            assert_eq!(&row[8..], [230, 180, 20, 255, 230, 180, 20, 255]);
        }
        assert_eq!(
            pass.raw[0].misc[3], 0.0,
            "resized diffuse kept an incompatible normal association"
        );

        let never_uploaded = assets.insert("unused.png".into(), flat(1, 1, [0, 0, 0, 255]));
        assert!(
            !pass
                .replace(
                    &device,
                    &queue,
                    never_uploaded,
                    assets.get(never_uploaded).unwrap(),
                )
                .unwrap()
        );
    }

    /// A normal-map handle is replaceable even when it has no diffuse entry.
    /// Every diffuse that shares it observes the new pixels. If the same
    /// handle later gains a diffuse role, one replacement updates both roles;
    /// a size mismatch detaches every incompatible owner.
    #[test]
    fn normal_replacement_updates_every_owner_and_an_optional_diffuse_role() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let left = assets.insert("left.png".into(), flat(1, 1, [255; 4]));
        let right = assets.insert("right.png".into(), flat(1, 1, [255; 4]));
        let normal = assets.insert("shared-normal.png".into(), flat(1, 1, [255, 128, 128, 255]));
        for diffuse in [left, right] {
            pass.upload(&device, &queue, diffuse, assets.get(diffuse).unwrap())
                .unwrap();
            pass.upload_normal(
                &device,
                &queue,
                diffuse,
                normal,
                assets.get(normal).unwrap(),
            )
            .unwrap();
        }
        assert!(
            !pass.has_texture(normal),
            "normal unexpectedly had a diffuse role"
        );

        let mut owners = DrawList::new();
        for (diffuse, x) in [(left, 1.0), (right, 3.0)] {
            owners.push(SpriteInstance {
                scale: Vec2::new(2.0, SIZE as f32),
                normal: Some(normal),
                ..SpriteInstance::new(diffuse, Vec2::new(x, 2.0))
            });
        }
        let new_normal = flat(1, 1, [128, 255, 128, 255]);
        assert!(pass.replace(&device, &queue, normal, &new_normal).unwrap());
        let (_, normal_pixels) = draw_targets(
            &device,
            &queue,
            &mut pass,
            &owners,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            normal_pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [128, 0, 128, 255]),
            "shared companion pixels were not replaced for both owners"
        );

        pass.upload(&device, &queue, normal, &flat(1, 1, [10, 20, 30, 255]))
            .unwrap();
        let both_roles = flat(1, 1, [240, 30, 60, 255]);
        assert!(pass.replace(&device, &queue, normal, &both_roles).unwrap());
        let mut diffuse_draw = DrawList::new();
        diffuse_draw.push(SpriteInstance {
            scale: Vec2::splat(SIZE as f32),
            ..SpriteInstance::new(normal, Vec2::splat(2.0))
        });
        let diffuse_pixels = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &diffuse_draw,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            diffuse_pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [240, 30, 60, 255]),
            "the handle's diffuse role was not replaced"
        );
        let (_, normal_pixels) = draw_targets(
            &device,
            &queue,
            &mut pass,
            &owners,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            normal_pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [240, 225, 60, 255]),
            "the handle's companion roles were not replaced"
        );

        assert!(
            pass.replace(&device, &queue, normal, &flat(2, 1, [70, 80, 90, 255]),)
                .unwrap()
        );
        let (_, normal_pixels) = draw_targets(
            &device,
            &queue,
            &mut pass,
            &owners,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            normal_pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [128, 128, 255, 255]),
            "mismatched shared normal remained associated"
        );
    }

    /// #592: a different normal handle for a diffuse that already has one
    /// replaces its pixels and association; a mis-sized replacement is
    /// refused and keeps the current map; a call before the diffuse's upload
    /// is an error.
    #[test]
    fn a_second_normal_map_replaces_the_first() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let diffuse = assets.insert("diffuse.png".into(), flat(1, 1, [255; 4]));
        let first = assets.insert("first.png".into(), flat(1, 1, [128, 255, 128, 255]));
        let second = assets.insert("second.png".into(), flat(1, 1, [240, 30, 60, 255]));
        let wide = assets.insert("wide.png".into(), flat(2, 1, [70, 80, 90, 255]));

        assert_eq!(
            pass.upload_normal(&device, &queue, diffuse, first, assets.get(first).unwrap()),
            Err(TextureError::DiffuseNotUploaded)
        );
        pass.upload(&device, &queue, diffuse, assets.get(diffuse).unwrap())
            .unwrap();
        for normal in [first, second] {
            pass.upload_normal(
                &device,
                &queue,
                diffuse,
                normal,
                assets.get(normal).unwrap(),
            )
            .unwrap();
        }
        assert_eq!(
            pass.upload_normal(&device, &queue, diffuse, wide, assets.get(wide).unwrap()),
            Err(TextureError::SizeMismatch {
                expected: (1, 1),
                actual: (2, 1)
            })
        );

        let drawn_with = |normal| {
            let mut list = DrawList::new();
            list.push(SpriteInstance {
                scale: Vec2::splat(SIZE as f32),
                normal: Some(normal),
                ..SpriteInstance::new(diffuse, Vec2::splat(2.0))
            });
            list
        };
        let (_, normal_pixels) = draw_targets(
            &device,
            &queue,
            &mut pass,
            &drawn_with(second),
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            normal_pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [240, 225, 60, 255]),
            "the second normal map did not replace the first: {:?}",
            &normal_pixels[..4]
        );
        let (_, normal_pixels) = draw_targets(
            &device,
            &queue,
            &mut pass,
            &drawn_with(first),
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(
            normal_pixels
                .chunks_exact(4)
                .all(|pixel| pixel == [128, 128, 255, 255]),
            "the replaced handle still lights the diffuse"
        );
    }

    /// A normal-mapped sprite's normal target holds its map's +X along its
    /// image's right and its +Y up its image, as the sprite shows on the
    /// screen (y down), as Godot b130438 turns a `CanvasItem`'s normal
    /// (canvas.glsl 653–661, 708–712). Plausible defects: the map read as
    /// if every sprite were upright and unflipped, so a flipped sprite is lit
    /// from the wrong side and a turned one along the wrong axis; a y-up
    /// camera's world y taken as the screen's. The oracle is each sprite's
    /// placement as `SpriteInstance` documents it: a flip or a negative
    /// scale mirrors the image, a rotation turns it clockwise on the screen
    /// under the pixel convention and anticlockwise under a y-up camera.
    #[test]
    fn a_sprites_normal_map_turns_with_its_flips_rotation_and_camera() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let diffuse = assets.insert("diffuse.png".into(), flat(1, 1, [255; 4]));
        // Tilted along +X and +Y: (0.6, 0.302, 0.741).
        let texel = [204u8, 166, 222];
        let normal = assets.insert(
            "normal.png".into(),
            flat(1, 1, [texel[0], texel[1], texel[2], 255]),
        );
        pass.upload(&device, &queue, diffuse, assets.get(diffuse).unwrap())
            .unwrap();
        pass.upload_normal(
            &device,
            &queue,
            diffuse,
            normal,
            assets.get(normal).unwrap(),
        )
        .unwrap();
        let [x, y, z] = texel.map(|c| f32::from(c) / 255.0 * 2.0 - 1.0);
        let pixels = WorldUnits::default();
        let y_up = WorldUnits {
            y_up: true,
            ..WorldUnits::default()
        };
        let quarter = std::f32::consts::FRAC_PI_2;
        let plain = SpriteInstance {
            scale: Vec2::splat(SIZE as f32),
            normal: Some(normal),
            ..SpriteInstance::new(diffuse, Vec2::splat(2.0))
        };
        // Each sprite, its camera's units, and the screen (y-down) normal
        // its image's right (R) and up (U) give: R·x + U·y.
        let cases = [
            ("upright", plain, pixels, [x, -y]),
            (
                "flipped in x",
                SpriteInstance {
                    flip_x: true,
                    ..plain
                },
                pixels,
                [-x, -y],
            ),
            (
                "flipped in y",
                SpriteInstance {
                    flip_y: true,
                    ..plain
                },
                pixels,
                [x, y],
            ),
            (
                "scaled by -1 in x",
                SpriteInstance {
                    scale: Vec2::new(-(SIZE as f32), SIZE as f32),
                    ..plain
                },
                pixels,
                [-x, -y],
            ),
            // Clockwise: R down the screen, U to its right.
            (
                "turned a quarter",
                SpriteInstance {
                    rot: quarter,
                    ..plain
                },
                pixels,
                [y, x],
            ),
            ("upright, y up", plain, y_up, [x, -y]),
            // Anticlockwise: R up the screen, U to its left.
            (
                "turned a quarter, y up",
                SpriteInstance {
                    rot: quarter,
                    ..plain
                },
                y_up,
                [-y, -x],
            ),
        ];
        let encode = |value: f32| (value * 0.5 + 0.5) * 255.0;
        for (label, sprite, units, [nx, ny]) in cases {
            let mut list = DrawList::new();
            list.push(sprite);
            let (_, normal_pixels) = draw_targets_in(
                &device,
                &queue,
                &mut pass,
                &list,
                wgpu::TextureFormat::Rgba8Unorm,
                4,
                units,
            );
            for pixel in normal_pixels.chunks_exact(4) {
                let held = [nx, ny, z]
                    .iter()
                    .zip(pixel)
                    .all(|(&value, &byte)| (encode(value) - f32::from(byte)).abs() <= 1.0);
                assert!(
                    held && pixel[3] == 255,
                    "{label}: normal target {pixel:?}, expected {:?}",
                    [nx, ny, z].map(encode)
                );
            }
        }
    }

    /// #320: an empty, short or oversized texture through `upload` or
    /// `replace`, and a mis-sized normal map, are refused without panicking
    /// and leave the existing pixels drawing.
    #[test]
    fn invalid_textures_are_refused_without_changes() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let empty = assets.insert("empty.png".into(), flat(0, 4, [0; 4]));
        assert_eq!(
            pass.upload(&device, &queue, empty, assets.get(empty).unwrap()),
            Err(TextureError::Empty {
                width: 0,
                height: 4
            })
        );
        assert!(!pass.has_texture(empty));

        let handle = assets.insert("kept.png".into(), flat(1, 1, [10, 20, 30, 255]));
        pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
            .unwrap();
        assert_eq!(
            pass.replace(&device, &queue, handle, &flat(4, 0, [0; 4])),
            Err(TextureError::Empty {
                width: 4,
                height: 0
            })
        );
        assert_eq!(
            pass.upload(&device, &queue, handle, &flat(0, 0, [0; 4])),
            Err(TextureError::Empty {
                width: 0,
                height: 0
            })
        );
        let short = Texture {
            width: 2,
            height: 2,
            rgba: vec![255; 4],
        };
        assert_eq!(
            pass.replace(&device, &queue, handle, &short),
            Err(TextureError::DataLength {
                expected: 16,
                actual: 4
            })
        );
        let max = device.limits().max_texture_dimension_2d;
        let wide = Texture {
            width: max + 1,
            height: 1,
            rgba: Vec::new(),
        };
        assert_eq!(
            pass.replace(&device, &queue, handle, &wide),
            Err(TextureError::TooLarge {
                width: max + 1,
                height: 1,
                max
            })
        );
        let normal = assets.insert("normal.png".into(), flat(2, 2, [128, 128, 255, 255]));
        assert_eq!(
            pass.upload_normal(&device, &queue, handle, normal, assets.get(normal).unwrap()),
            Err(TextureError::SizeMismatch {
                expected: (1, 1),
                actual: (2, 2)
            })
        );

        let mut list = DrawList::new();
        list.push(SpriteInstance {
            scale: Vec2::splat(SIZE as f32),
            ..SpriteInstance::new(handle, Vec2::splat(2.0))
        });
        let pixels = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(pixels.chunks_exact(4).all(|p| p == [10, 20, 30, 255]));
    }

    /// Crossing the atlas threshold in either direction produces a valid new
    /// placement under the original handle and renders the replacement data.
    #[test]
    fn replacement_crosses_between_atlas_and_standalone() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let handle = assets.insert("threshold.png".into(), flat(1, 1, [10, 20, 30, 255]));
        pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
            .unwrap();
        assert_eq!(pass.page_count(), 1);

        let standalone = flat(MAX_ATLAS_DIM + 1, 1, [25, 75, 225, 255]);
        assert!(pass.replace(&device, &queue, handle, &standalone).unwrap());
        assert_eq!(pass.page_count(), 2, "standalone page was not allocated");
        let mut list = DrawList::new();
        list.push(SpriteInstance {
            src: Some(Rect::new(0.0, 0.0, 1.0, 1.0)),
            scale: Vec2::splat(SIZE as f32),
            ..SpriteInstance::new(handle, Vec2::splat(2.0))
        });
        let pixels = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(pixels.chunks_exact(4).all(|p| p == [25, 75, 225, 255]));

        assert!(
            pass.replace(&device, &queue, handle, &flat(1, 1, [210, 45, 15, 255]),)
                .unwrap()
        );
        assert_eq!(
            pass.page_count(),
            2,
            "returning to the atlas unnecessarily opened another page"
        );
        let pixels = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        );
        assert!(pixels.chunks_exact(4).all(|p| p == [210, 45, 15, 255]));
    }

    /// Draw `list`'s screen channel 1:1 into a cleared `width × height`
    /// `Rgba8Unorm` target and read it back.
    fn draw_screen_target(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut SpritePass,
        list: &DrawList,
        size: (u32, u32),
    ) -> Vec<u8> {
        draw_screen_scaled(device, queue, pass, list, size, 1)
    }

    /// Draw `list`'s screen channel laid out over a `logical` view into a
    /// cleared `Rgba8Unorm` target `scale` times its size — the renderer's
    /// scaled-UI path, one logical pixel per `scale × scale` target pixels.
    fn draw_screen_scaled(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut SpritePass,
        list: &DrawList,
        logical: (u32, u32),
        scale: u32,
    ) -> Vec<u8> {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let clear = wgpu::Color::TRANSPARENT;
        draw_screen_into(device, queue, pass, list, (logical, scale), format, clear)
    }

    /// [`draw_screen_scaled`] into a target of `format`, cleared to `clear`.
    fn draw_screen_into(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut SpritePass,
        list: &DrawList,
        (logical, scale): ((u32, u32), u32),
        format: wgpu::TextureFormat,
        clear: wgpu::Color,
    ) -> Vec<u8> {
        let (width, height) = (logical.0 * scale, logical.1 * scale);
        pass.prepare(
            device,
            queue,
            list,
            Mat4::IDENTITY,
            WorldUnits::default(),
            Camera::screen_view_proj(logical.0, logical.1),
            (width, height),
            scale as f32,
        );
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screen test target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.draw_screen(&mut rp);
        }
        queue.submit(Some(encoder.finish()));
        read_texture(device, queue, &target, width, height, 4)
    }

    /// A 2×2 opaque texture whose four texels are `texels` in row order.
    fn quad_texels(texels: [[u8; 3]; 4]) -> Texture {
        Texture {
            width: 2,
            height: 2,
            rgba: texels
                .iter()
                .flat_map(|t| [t[0], t[1], t[2], 255])
                .collect(),
        }
    }

    /// A 2×2 sprite drawn 1:1 with its top-left texel at target pixel `x, 0`.
    fn at_x(handle: Handle<Texture>, x: f32) -> SpriteInstance {
        SpriteInstance::new(handle, Vec2::new(x + 1.0, 1.0))
    }

    /// The 4×2 capture of `left` and `right` 2×2 textures side by side.
    fn side_by_side(left: &Texture, right: &Texture) -> Vec<u8> {
        let row = |tex: &Texture, y: usize| tex.rgba[y * 8..y * 8 + 8].to_vec();
        (0..2)
            .flat_map(|y| [row(left, y), row(right, y)].concat())
            .collect()
    }

    /// #271: draw data that names a handle draws the pixels most recently
    /// written through the public `replace` or `upload` from the next
    /// frame, and the atlas neighbour packed beside it keeps its own.
    #[test]
    fn public_updates_reach_a_drawn_handle_and_spare_its_neighbour() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let left = assets.insert(
            "neighbour.png".into(),
            quad_texels([[200, 10, 10], [10, 200, 10], [10, 10, 200], [90, 90, 90]]),
        );
        // Uploaded second, so it sits away from the atlas origin.
        let right = assets.insert(
            "updated.png".into(),
            quad_texels([[1, 2, 3], [40, 50, 60], [70, 80, 90], [250, 240, 230]]),
        );
        let (neighbour, first) = (assets.get(left).unwrap(), assets.get(right).unwrap());
        pass.upload(&device, &queue, left, neighbour).unwrap();
        pass.upload(&device, &queue, right, first).unwrap();
        let mut list = DrawList::new();
        list.push_screen(at_x(left, 0.0));
        list.push_screen(at_x(right, 2.0));
        assert_eq!(
            draw_screen_target(&device, &queue, &mut pass, &list, (4, 2)),
            side_by_side(neighbour, first)
        );

        let replaced = quad_texels([[33, 66, 99], [120, 0, 7], [5, 180, 5], [0, 0, 0]]);
        let pages = pass.page_count();
        assert!(pass.replace(&device, &queue, right, &replaced).unwrap());
        assert_eq!(
            draw_screen_target(&device, &queue, &mut pass, &list, (4, 2)),
            side_by_side(neighbour, &replaced),
            "replace did not reach the drawn handle, or touched its neighbour"
        );

        let uploaded = quad_texels([[9, 8, 7], [6, 5, 4], [3, 2, 1], [222, 111, 0]]);
        pass.upload(&device, &queue, right, &uploaded).unwrap();
        assert_eq!(pass.page_count(), pages, "a same-size update opened a page");
        assert_eq!(
            draw_screen_target(&device, &queue, &mut pass, &list, (4, 2)),
            side_by_side(neighbour, &uploaded),
            "uploading a known handle did not replace its pixels"
        );
    }

    /// #271: a glyph page already drawn gains a glyph; uploading the handle
    /// `end_frame` returns updates the pass in place, so the page's texels
    /// on the GPU match the republished asset while an unrelated sprite in
    /// the same capture is unchanged.
    #[test]
    fn a_republished_glyph_page_reaches_the_existing_pass() {
        use crate::canvas::text::{TextChannel, TextRenderer, TextStyle};
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let icon = assets.insert(
            "icon.png".into(),
            quad_texels([[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]]),
        );
        pass.upload(&device, &queue, icon, assets.get(icon).unwrap())
            .unwrap();
        let icon_texels = assets.get(icon).unwrap().rgba.clone();
        let mut text = TextRenderer::new(include_bytes!(
            "../../tests/fixtures/IBMPlexSans-Regular.ttf"
        ))
        .expect("test font should parse");
        let style = TextStyle::new(24.0, [1.0; 4]);

        // Frame 1: draw text through the pass.
        let mut list = DrawList::new();
        text.draw("A", Vec2::new(4.0, 4.0), &style, 0.0, TextChannel::Screen);
        let changed = text.end_frame(&mut assets, &mut list);
        let [page] = changed[..] else {
            panic!("expected one new page, got {changed:?}")
        };
        pass.upload(&device, &queue, page, assets.get(page).unwrap())
            .unwrap();
        draw_screen_target(&device, &queue, &mut pass, &list, (64, 64));
        let before = assets.get(page).unwrap().rgba.clone();

        // Frame 2: new glyphs dirty the same page.
        list.clear();
        text.draw("Wq", Vec2::new(4.0, 4.0), &style, 0.0, TextChannel::Screen);
        let changed = text.end_frame(&mut assets, &mut list);
        assert_eq!(changed, [page], "the page kept its handle");
        let republished = assets.get(page).unwrap();
        let pages = pass.page_count();
        pass.upload(&device, &queue, page, republished).unwrap();
        assert_eq!(pass.page_count(), pages, "the page update opened a page");

        // Probe: the page's packed region 1:1, the icon below it.
        let (w, h) = list.screen.iter().fold((0, 0), |(w, h), quad| {
            let src = quad.src.expect("glyph quads carry a src rect");
            (w.max(src.max.x as u32), h.max(src.max.y as u32))
        });
        let mut probe = DrawList::new();
        probe.push_screen(SpriteInstance {
            src: Some(Rect::new(0.0, 0.0, w as f32, h as f32)),
            ..SpriteInstance::new(page, Vec2::new(w as f32, h as f32) * 0.5)
        });
        probe.push_screen(SpriteInstance::new(icon, Vec2::new(1.0, h as f32 + 1.0)));
        let pixels = draw_screen_target(&device, &queue, &mut pass, &probe, (w, h + 2));

        // Premultiplied page texels, row by row.
        let page_row = |rgba: &[u8], y: u32| -> Vec<u8> {
            let start = (y * GLYPH_PAGE_SIZE * 4) as usize;
            rgba[start..start + (w * 4) as usize]
                .chunks_exact(4)
                .flat_map(|t| {
                    let a = u32::from(t[3]);
                    let pm = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
                    [pm(t[0]), pm(t[1]), pm(t[2]), t[3]]
                })
                .collect()
        };
        let stride = (w * 4) as usize;
        let mut changed_rows = 0;
        for y in 0..h {
            let got = &pixels[y as usize * stride..(y as usize + 1) * stride];
            assert_eq!(got, page_row(&republished.rgba, y), "page row {y}");
            changed_rows += usize::from(got != page_row(&before, y));
        }
        assert!(
            changed_rows > 0,
            "frame 2 added no ink to the probed region"
        );
        for y in 0..2 {
            let row = &pixels[(h + y) as usize * stride..][..8];
            assert_eq!(row, &icon_texels[y as usize * 8..][..8], "icon row {y}");
        }
    }

    /// #271: resizing a standalone texture through `upload`, again and again
    /// and through an atlas size, keeps reusing its page, and the last
    /// resize's texels are what is drawn.
    #[test]
    fn standalone_resizes_reuse_their_page() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let other = assets.insert(
            "other.png".into(),
            flat(MAX_ATLAS_DIM + 1, 1, [9, 9, 9, 255]),
        );
        let resized = assets.insert("resized.png".into(), flat(MAX_ATLAS_DIM + 1, 1, [1; 4]));
        for handle in [other, resized] {
            pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
                .unwrap();
        }
        let pages = pass.page_count();
        // Texel (x, y) of the last texture is (x, y, x + y, 255).
        let pattern = |w: u32, h: u32| Texture {
            width: w,
            height: h,
            rgba: (0..h)
                .flat_map(|y| (0..w).flat_map(move |x| [x as u8, y as u8, (x + y) as u8, 255]))
                .collect(),
        };
        for step in 0..8 {
            let tex = flat(MAX_ATLAS_DIM + 2 + step, 1 + step % 3, [step as u8; 4]);
            pass.upload(&device, &queue, resized, &tex).unwrap();
        }
        // Into the atlas (opening it) and back out.
        pass.upload(&device, &queue, resized, &flat(2, 2, [7; 4]))
            .unwrap();
        let with_atlas = pass.page_count();
        assert_eq!(with_atlas, pages + 1, "the atlas page");
        pass.upload(&device, &queue, resized, &pattern(MAX_ATLAS_DIM + 5, 3))
            .unwrap();
        assert_eq!(
            pass.page_count(),
            with_atlas,
            "standalone resizes opened pages"
        );

        let mut list = DrawList::new();
        list.push_screen(SpriteInstance {
            src: Some(Rect::new(0.0, 0.0, 4.0, 3.0)),
            ..SpriteInstance::new(resized, Vec2::new(2.0, 1.5))
        });
        let pixels = draw_screen_target(&device, &queue, &mut pass, &list, (4, 3));
        assert_eq!(pixels, pattern(4, 3).rgba);

        // The other standalone texture kept its page and pixels.
        let mut list = DrawList::new();
        list.push_screen(SpriteInstance {
            src: Some(Rect::new(0.0, 0.0, 1.0, 1.0)),
            scale: Vec2::splat(2.0),
            ..SpriteInstance::new(other, Vec2::splat(1.0))
        });
        let pixels = draw_screen_target(&device, &queue, &mut pass, &list, (2, 2));
        assert!(pixels.chunks_exact(4).all(|p| p == [9, 9, 9, 255]));
    }

    /// Records the commands the pass encodes: the observation point for
    /// draw statistics.
    #[derive(Default)]
    struct Recorder {
        page: Option<wgpu::BindGroup>,
        scissor: Option<[u32; 4]>,
        /// Each draw's instance range, bound page and scissor.
        draws: Vec<(Range<u32>, wgpu::BindGroup, Option<[u32; 4]>)>,
    }

    impl PassEncoder for Recorder {
        fn set_pipeline(&mut self, _: &wgpu::RenderPipeline) {}
        fn set_vertex_buffer(&mut self, _: u32, _: wgpu::BufferSlice<'_>) {}
        fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup) {
            if index == 1 {
                self.page = Some(group.clone());
            }
        }
        fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
            self.scissor = Some([x, y, width, height]);
        }
        fn draw(&mut self, _: Range<u32>, instances: Range<u32>) {
            let page = self.page.clone().expect("draw without a page bound");
            self.draws.push((instances, page, self.scissor));
        }
    }

    impl Recorder {
        fn observed(&self) -> ChannelDrawStats {
            ChannelDrawStats {
                draws: self.draws.len() as u32,
                instances: self.draws.iter().map(|(r, ..)| r.len() as u32).sum(),
            }
        }

        /// Distinct page bind groups the draws used.
        fn pages(&self) -> usize {
            let mut pages: Vec<&wgpu::BindGroup> = Vec::new();
            for (_, page, _) in &self.draws {
                if !pages.contains(&page) {
                    pages.push(page);
                }
            }
            pages.len()
        }
    }

    /// #1063: a sprite of a 1×1 opaque white texture samples no page, so it
    /// never starts a draw: it joins the run before it, and a run that opens
    /// with such sprites is drawn with the page of the first textured sprite
    /// after them. The list below is three draws, where a draw per page
    /// change (white and `a` on the atlas, `big` alone) would be four.
    #[test]
    fn flat_white_quads_never_start_a_draw() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let grey = [128, 128, 128, 255];
        let mut assets = Assets::<Texture>::new();
        let white = assets.insert("white.png".into(), flat(1, 1, [255; 4]));
        let a = assets.insert("a.png".into(), flat(1, 1, grey));
        let big = assets.insert("big.png".into(), flat(MAX_ATLAS_DIM + 1, 1, grey));
        for handle in [white, a, big] {
            pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
                .unwrap();
        }
        let mut list = DrawList::new();
        for texture in [white, white, big, white, a, white, big] {
            list.push_screen(SpriteInstance::new(texture, Vec2::splat(4.0)));
        }
        pass.prepare(
            &device,
            &queue,
            &list,
            Mat4::IDENTITY,
            WorldUnits::default(),
            Mat4::IDENTITY,
            (64, 32),
            1.0,
        );
        let mut screen = Recorder::default();
        pass.draw_channel(&mut screen, &pass.screen_pipeline, 1);
        let runs: Vec<usize> = screen.draws.iter().map(|(r, ..)| r.len()).collect();
        // [white, white, big, white], [a, white], [big].
        assert_eq!(runs, [4, 2, 1]);
        assert_eq!(pass.draw_stats().screen, screen.observed());
        assert_eq!(screen.draws[0].1, screen.draws[2].1, "big's page");
        assert_ne!(screen.draws[0].1, screen.draws[1].1, "the atlas page");
    }

    /// #271: the reported draws equal the draw calls observed on the pass,
    /// and both match the counts that follow from this list's construction
    /// across two texture pages, clipped content, culled and unknown
    /// sprites, and both channels.
    #[test]
    fn draw_stats_match_the_encoded_draws() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        // Not white: a 1×1 white texture samples no page and so never
        // starts a draw (`flat_white_quads_never_start_a_draw`).
        let grey = [128, 128, 128, 255];
        let mut assets = Assets::<Texture>::new();
        let a = assets.insert("a.png".into(), flat(1, 1, grey));
        let b = assets.insert("b.png".into(), flat(1, 1, grey));
        let big = assets.insert("big.png".into(), flat(MAX_ATLAS_DIM + 1, 1, grey));
        let missing = assets.insert("missing.png".into(), flat(1, 1, grey));
        for handle in [a, b, big] {
            pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
                .unwrap();
        }

        let target = (64, 32);
        let clip_one = Rect::new(2.0, 3.0, 10.0, 5.0); // px [2, 3, 10, 5]
        let clip_two = Rect::new(20.5, 0.0, 4.0, 4.0); // px [20, 0, 5, 4]
        let off_target = Rect::new(100.0, 0.0, 8.0, 8.0);
        let sprite = |texture, clip: Option<Rect>| SpriteInstance {
            clip,
            ..SpriteInstance::new(texture, Vec2::splat(4.0))
        };
        let mut list = DrawList::new();
        for instance in [
            sprite(a, None), // draw 1: the atlas page, three instances
            sprite(b, None),
            sprite(a, None),
            sprite(big, None),         // draw 2: the standalone page
            sprite(a, None),           // draw 3: back on the atlas page
            sprite(missing, None),     // never uploaded: skipped
            sprite(a, Some(clip_one)), // draw 4: two instances under clip one
            sprite(b, Some(clip_one)),
            sprite(a, Some(clip_two)),   // draw 5: clip two
            sprite(a, Some(off_target)), // clipped to nothing: culled
            sprite(a, None),             // draw 6: unclipped again, two
            sprite(missing, None),       // instances across a skipped one
            sprite(a, None),
        ] {
            list.push_screen(instance);
        }
        list.push(sprite(a, None)); // world draw 1
        list.push(sprite(b, None));
        list.push(sprite(big, None)); // world draw 2
        pass.prepare(
            &device,
            &queue,
            &list,
            Mat4::IDENTITY,
            WorldUnits::default(),
            Mat4::IDENTITY,
            target,
            1.0,
        );

        let mut screen = Recorder::default();
        pass.draw_channel(&mut screen, &pass.screen_pipeline, 1);
        let mut world = Recorder::default();
        pass.draw_channel(&mut world, &pass.scene_pipeline, 0);
        let stats = pass.draw_stats();
        assert_eq!(
            stats.screen,
            screen.observed(),
            "screen: reported vs encoded"
        );
        assert_eq!(stats.world, world.observed(), "world: reported vs encoded");
        assert_eq!(
            stats.screen,
            ChannelDrawStats {
                draws: 6,
                instances: 10
            }
        );
        assert_eq!(
            stats.world,
            ChannelDrawStats {
                draws: 2,
                instances: 3
            }
        );
        assert_eq!((screen.pages(), world.pages()), (2, 2));
        let scissors: Vec<_> = screen.draws.iter().map(|d| d.2).collect();
        assert_eq!(scissors[3], Some([2, 3, 10, 5]), "clip one");
        assert_eq!(scissors[4], Some([20, 0, 5, 4]), "clip two");
        assert_eq!(scissors[5], Some([0, 0, 64, 32]), "unclipped after a clip");

        // Statistics describe the latest prepare only.
        pass.prepare(
            &device,
            &queue,
            &DrawList::new(),
            Mat4::IDENTITY,
            WorldUnits::default(),
            Mat4::IDENTITY,
            target,
            1.0,
        );
        let mut empty = Recorder::default();
        pass.draw_channel(&mut empty, &pass.screen_pipeline, 1);
        assert_eq!(pass.draw_stats(), SpriteDrawStats::default());
        assert!(empty.draws.is_empty());
    }

    /// A pass with a 1×1 white texture from `assets` uploaded, and its handle.
    fn white_pass(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets: &mut Assets<Texture>,
    ) -> (SpritePass, Handle<Texture>) {
        let mut pass = SpritePass::new(
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let white = assets.insert("white.png".into(), flat(1, 1, [255; 4]));
        pass.upload(device, queue, white, assets.get(white).unwrap())
            .unwrap();
        (pass, white)
    }

    /// A 24×24 logical rounded rect (radius 8, 2 px blue border, red fill)
    /// centered in a 32×32 view drawn at UI scale 2: the fill and border
    /// are their exact colors, the box corner outside the radius is
    /// untouched, the curved edge is partially covered, and a straight
    /// edge resolves within one *target* pixel (a ramp one logical pixel
    /// wide would leave both pixels beside the edge partial). Drawn after
    /// a sprite on another page, the shape joins that page's draw.
    #[test]
    fn rounded_rect_fills_borders_and_antialiases_per_target_pixel() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut assets = Assets::<Texture>::new();
        let (mut pass, white) = white_pass(&device, &queue, &mut assets);
        let big = assets.insert(
            "big.png".into(),
            flat(MAX_ATLAS_DIM + 1, 1, [0, 255, 0, 255]),
        );
        pass.upload(&device, &queue, big, assets.get(big).unwrap())
            .unwrap();

        let mut list = DrawList::new();
        // A green 1×1-logical sprite in the far corner, on a standalone page.
        list.push_screen(SpriteInstance {
            scale: Vec2::new(1.0 / (MAX_ATLAS_DIM + 1) as f32, 1.0),
            ..SpriteInstance::new(big, Vec2::new(31.5, 31.5))
        });
        list.push_screen(SpriteInstance {
            scale: Vec2::splat(24.0),
            color: [1.0, 0.0, 0.0, 1.0],
            shape: Some(Shape {
                radius: 8.0,
                border: 2.0,
                border_color: [0.0, 0.0, 1.0, 1.0],
            }),
            ..SpriteInstance::new(white, Vec2::splat(16.0))
        });
        let px = draw_screen_scaled(&device, &queue, &mut pass, &list, (32, 32), 2);
        assert_eq!(pass.draw_stats().screen.draws, 1, "shape joined the batch");
        let at = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            px[i..i + 4].try_into().unwrap()
        };
        assert_eq!(at(63, 63), [0, 255, 0, 255], "the preceding sprite");
        // Box spans logical 4..28 = target 8..56; border band target 8..12.
        eprintln!("ROW {:?}", (0..20).map(|x| at(x, 32)).collect::<Vec<_>>());
        assert_eq!(at(32, 32), [255, 0, 0, 255], "fill");
        assert_eq!(at(10, 32), [0, 0, 255, 255], "border band");
        assert_eq!(at(8, 32), [0, 0, 255, 255], "first pixel inside the edge");
        assert_eq!(at(7, 32), [0; 4], "first pixel outside the edge");
        // Corner arc centered at target (24, 24), radius 16 target px.
        assert_eq!(at(10, 10), [0; 4], "box corner outside the radius");
        let edge = at(12, 12);
        assert!(
            edge[3] > 0 && edge[3] < 255,
            "curved edge is partial: {edge:?}"
        );
    }

    /// Rotation turns the box about its center: a 24×8 bar rotated 90°
    /// covers a pixel above its center that the unrotated bar misses, and
    /// misses one to the side that the unrotated bar covers.
    #[test]
    fn rotated_rounded_rect_turns_about_its_center() {
        let Some((device, queue)) = device() else {
            return;
        };
        let (mut pass, white) = white_pass(&device, &queue, &mut Assets::new());
        let bar = |rot: f32| SpriteInstance {
            scale: Vec2::new(24.0, 8.0),
            rot,
            shape: Some(Shape {
                radius: 2.0,
                ..Shape::default()
            }),
            ..SpriteInstance::new(white, Vec2::splat(16.0))
        };
        let mut alpha_at = |rot: f32, x: usize, y: usize| {
            let mut list = DrawList::new();
            list.push_screen(bar(rot));
            let px = draw_screen_target(&device, &queue, &mut pass, &list, (32, 32));
            px[(y * 32 + x) * 4 + 3]
        };
        let quarter = std::f32::consts::FRAC_PI_2;
        assert_eq!(alpha_at(0.0, 16, 7), 0);
        assert_eq!(alpha_at(quarter, 16, 7), 255);
        assert_eq!(alpha_at(0.0, 7, 16), 255);
        assert_eq!(alpha_at(quarter, 7, 16), 0);
    }

    /// Under linear sampling a 4×4 texture drawn at native size reproduces
    /// every texel, its edge rows and columns included — the UV rect is not
    /// shrunk, so no column is compressed away.
    #[test]
    fn linear_native_size_sprite_is_texel_exact() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut assets = Assets::<Texture>::new();
        let (mut pass, _) = white_pass(&device, &queue, &mut assets);
        pass.set_filter(&device, true);
        // Distinct edge ring (red), interior texels each their own grey.
        let mut rgba = Vec::new();
        for y in 0..4u8 {
            for x in 0..4u8 {
                let edge = x == 0 || y == 0 || x == 3 || y == 3;
                rgba.extend(if edge {
                    [255, 0, 0, 255]
                } else {
                    [60 * x, 60 * y, 100, 255]
                });
            }
        }
        let expected = rgba.clone();
        let tex = Texture {
            width: 4,
            height: 4,
            rgba,
        };
        let handle = assets.insert("ring.png".into(), tex);
        pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
            .unwrap();
        let mut list = DrawList::new();
        list.push_screen(SpriteInstance::new(handle, Vec2::splat(2.0)));
        assert_eq!(
            draw_screen_target(&device, &queue, &mut pass, &list, (4, 4)),
            expected
        );
    }

    /// Under linear sampling a 2×2 sheet frame drawn 3× shows only its own
    /// color on every covered pixel, edges included: no trace of the
    /// saturated red frame beside it, nor of the transparent padding below.
    #[test]
    fn linear_scaled_sprite_never_bleeds_its_neighbour() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut assets = Assets::<Texture>::new();
        let (mut pass, _) = white_pass(&device, &queue, &mut assets);
        pass.set_filter(&device, true);
        // A 4×2 sheet: red frame at x 0..2, blue frame at x 2..4.
        let sheet = Texture {
            width: 4,
            height: 2,
            rgba: [
                [255, 0, 0, 255],
                [255, 0, 0, 255],
                [0, 0, 255, 255],
                [0, 0, 255, 255],
            ]
            .repeat(2)
            .concat(),
        };
        let handle = assets.insert("sheet.png".into(), sheet);
        pass.upload(&device, &queue, handle, assets.get(handle).unwrap())
            .unwrap();
        let mut list = DrawList::new();
        list.push_screen(SpriteInstance {
            src: Some(Rect::new(2.0, 0.0, 2.0, 2.0)),
            scale: Vec2::splat(3.0),
            ..SpriteInstance::new(handle, Vec2::splat(3.0))
        });
        let px = draw_screen_target(&device, &queue, &mut pass, &list, (6, 6));
        assert_eq!(px, [0, 0, 255, 255].repeat(36));
    }

    /// A pass in `space` (screen target `screen_format`, half-float albedo
    /// in linear) with `tex` uploaded and linear filtering on, and the
    /// texture's handle.
    fn filtered_pass(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        space: LightingSpace,
        screen_format: wgpu::TextureFormat,
        tex: Texture,
    ) -> (SpritePass, Handle<Texture>) {
        let albedo_format = match space {
            LightingSpace::Gamma => wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Linear => wgpu::TextureFormat::Rgba16Float,
        };
        let mut pass = SpritePass::new(device, queue, albedo_format, screen_format, space);
        pass.set_filter(device, true);
        let mut assets = Assets::<Texture>::new();
        let handle = assets.insert("tex.png".into(), tex);
        pass.upload(device, queue, handle, assets.get(handle).unwrap())
            .unwrap();
        (pass, handle)
    }

    /// A 2×1 `[left, right]` texture stretched over the 4×4 target: the
    /// columns sample texel x 0.5, 0.75, 1.25 and 1.5 (half a texel inside
    /// its edges), weighting `right` 0, ¼, ¾ and 1.
    fn stretched_pair(handle: Handle<Texture>, screen: bool) -> DrawList {
        let sprite = SpriteInstance {
            scale: Vec2::new(SIZE as f32 / 2.0, SIZE as f32),
            ..SpriteInstance::new(handle, Vec2::splat(SIZE as f32 / 2.0))
        };
        let mut list = DrawList::new();
        if screen {
            list.push_screen(sprite);
        } else {
            list.push(sprite);
        }
        list
    }

    fn pair(left: [u8; 4], right: [u8; 4]) -> Texture {
        Texture {
            width: 2,
            height: 1,
            rgba: [left, right].concat(),
        }
    }

    /// The weight of `right` in each column of [`stretched_pair`].
    const PAIR_WEIGHTS: [f32; 4] = [0.0, 0.25, 0.75, 1.0];

    /// #995: linear filtering between an opaque white texel and a
    /// transparent black one fades the white out instead of darkening it.
    /// Pages are premultiplied, so on the screen channel (both spaces) and
    /// the linear scene albedo every pixel is premultiplied white, rgb =
    /// alpha, with alpha the filter weight. Straight-alpha pages filtered
    /// the black in: rgb = alpha², a dark fringe.
    #[test]
    fn linear_filtering_fades_edges_without_a_dark_fringe() {
        let Some((device, queue)) = device() else {
            return;
        };
        let tex = || pair([255; 4], [0; 4]);
        for space in [LightingSpace::Gamma, LightingSpace::Linear] {
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let (mut pass, handle) = filtered_pass(&device, &queue, space, format, tex());
            let list = stretched_pair(handle, true);
            let px = draw_screen_target(&device, &queue, &mut pass, &list, (SIZE, SIZE));
            for (i, p) in px.chunks_exact(4).enumerate() {
                let a = 255.0 * (1.0 - PAIR_WEIGHTS[i % 4]);
                assert!(
                    (f32::from(p[3]) - a).abs() <= 1.0
                        && p[..3].iter().all(|&c| c.abs_diff(p[3]) <= 1),
                    "{space:?} screen pixel {i}: {p:?}, want premultiplied white at {a}"
                );
            }
        }
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (mut pass, handle) =
            filtered_pass(&device, &queue, LightingSpace::Linear, format, tex());
        let list = stretched_pair(handle, false);
        let bytes = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            wgpu::TextureFormat::Rgba16Float,
            8,
        );
        for (i, p) in rgba16f_to_f32(&bytes).chunks_exact(4).enumerate() {
            let a = 1.0 - PAIR_WEIGHTS[i % 4];
            assert!(
                (p[3] - a).abs() < 2e-3 && p[..3].iter().all(|c| (c - p[3]).abs() < 2e-3),
                "linear albedo pixel {i}: {p:?}, want premultiplied white at {a}"
            );
        }
    }

    /// #995: under linear lighting the hardware decodes texels before it
    /// filters, so a filter between opaque white and black reads the
    /// weighted mean of 1 and 0 in linear: 0.25 and 0.75 in the middle
    /// columns. Decoding after a gamma-space filter read 0.0508 and 0.5225.
    #[test]
    fn linear_lighting_filters_texels_in_linear() {
        let Some((device, queue)) = device() else {
            return;
        };
        let tex = pair([255; 4], [0, 0, 0, 255]);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (mut pass, handle) = filtered_pass(&device, &queue, LightingSpace::Linear, format, tex);
        let list = stretched_pair(handle, false);
        let bytes = draw_albedo(
            &device,
            &queue,
            &mut pass,
            &list,
            wgpu::TextureFormat::Rgba16Float,
            8,
        );
        for (i, p) in rgba16f_to_f32(&bytes).chunks_exact(4).enumerate() {
            let want = 1.0 - PAIR_WEIGHTS[i % 4];
            assert!(
                p[..3].iter().all(|c| (c - want).abs() < 2e-3) && (p[3] - 1.0).abs() < 1e-3,
                "pixel {i}: {p:?}, want {want}"
            );
        }
    }

    /// The screen channel stays gamma under linear lighting: drawn 1:1, a
    /// straight-alpha texel `(c, a)` from a linear (sRGB, linear
    /// premultiplied) page lands as the gamma premultiplied `c × a / 255`,
    /// ±1 for the page's 8-bit rounding, from opaque down to nearly clear.
    #[test]
    fn linear_lighting_screen_channel_stays_gamma() {
        let Some((device, queue)) = device() else {
            return;
        };
        let texels: [[u8; 4]; 4] = [
            [200, 100, 50, 128],
            [255, 0, 90, 255],
            [10, 200, 30, 3],
            [90, 90, 90, 0],
        ];
        let tex = Texture {
            width: 4,
            height: 1,
            rgba: texels.concat(),
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (mut pass, handle) = filtered_pass(&device, &queue, LightingSpace::Linear, format, tex);
        let mut list = DrawList::new();
        list.push_screen(SpriteInstance::new(handle, Vec2::new(2.0, 0.5)));
        let px = draw_screen_target(&device, &queue, &mut pass, &list, (4, 1));
        for (texel, got) in texels.iter().zip(px.chunks_exact(4)) {
            let a = f32::from(texel[3]) / 255.0;
            let ok = texel[..3]
                .iter()
                .zip(got)
                .all(|(&c, &g)| (f32::from(c) * a - f32::from(g)).abs() <= 1.0);
            assert!(ok && got[3] == texel[3], "{texel:?} drew {got:?}");
        }
    }

    /// #995: onto an sRGB screen target the pass writes linear values the
    /// store encodes back. An opaque texel lands as its own bytes (written
    /// raw it would be encoded a second time: 128 → 188), and a half-alpha
    /// white over opaque black blends in linear, storing
    /// `encode(128 / 255) = 188` (±1).
    #[test]
    fn srgb_screen_target_encodes_once() {
        let Some((device, queue)) = device() else {
            return;
        };
        let tex = pair([128, 64, 200, 255], [255, 255, 255, 128]);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let (mut pass, handle) = filtered_pass(&device, &queue, LightingSpace::Gamma, format, tex);
        let mut list = DrawList::new();
        list.push_screen(SpriteInstance::new(handle, Vec2::new(1.0, 0.5)));
        let px = draw_screen_into(
            &device,
            &queue,
            &mut pass,
            &list,
            ((2, 1), 1),
            format,
            wgpu::Color::BLACK,
        );
        let blend = (crate::canvas::linear_to_srgb(128.0 / 255.0) * 255.0).round() as u8;
        let close =
            |got: &[u8], want: [u8; 4]| got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1);
        assert!(
            close(&px[..4], [128, 64, 200, 255]),
            "opaque {:?}",
            &px[..4]
        );
        assert!(
            close(&px[4..], [blend, blend, blend, 255]),
            "blend {:?} want {blend}",
            &px[4..]
        );
    }

    /// #995: a source rect narrower than a texel samples only the texels
    /// it touches under linear filtering. In a red | green | blue strip, a
    /// rect inside the green texel (x 1.0–1.25) draws pure green, and one
    /// centered on the red/green boundary (x 0.75–1.25) their even mix.
    /// The empty half-texel clamp used to read x 0.75 for both: a quarter
    /// red, and three quarters red.
    #[test]
    fn sub_texel_source_rect_samples_only_the_texels_it_touches() {
        let Some((device, queue)) = device() else {
            return;
        };
        let strip = Texture {
            width: 3,
            height: 1,
            rgba: [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]].concat(),
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (mut pass, handle) =
            filtered_pass(&device, &queue, LightingSpace::Gamma, format, strip);
        for (x, want) in [(1.0, [0, 255, 0, 255]), (0.75, [128, 128, 0, 255])] {
            let mut list = DrawList::new();
            list.push_screen(SpriteInstance {
                src: Some(Rect::new(x, 0.0, 0.25 + (1.0 - x), 1.0)),
                scale: Vec2::new(SIZE as f32 / (1.25 - x), SIZE as f32),
                ..SpriteInstance::new(handle, Vec2::splat(SIZE as f32 / 2.0))
            });
            let px = draw_screen_target(&device, &queue, &mut pass, &list, (SIZE, SIZE));
            for p in px.chunks_exact(4) {
                assert!(
                    p.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1),
                    "src x {x}: {p:?}, want {want:?}"
                );
            }
        }
    }

    /// The linear scene pipeline decodes the page texel: an sRGB 128
    /// (0.50196) lands in the half-float albedo as
    /// `((0.50196 + 0.055) / 1.055)^2.4 ≈ 0.2159`, opaque, on every pixel.
    #[test]
    fn linear_scene_pass_decodes_srgb_texels() {
        let Some(bytes) = scene_albedo(LightingSpace::Linear, [128, 128, 128, 255]) else {
            return;
        };
        let px = rgba16f_to_f32(&bytes);
        for p in px.chunks_exact(4) {
            for c in &p[..3] {
                assert!((c - 0.2159).abs() < 2e-3, "{p:?}");
            }
            assert!((p[3] - 1.0).abs() < 1e-3, "{p:?}");
        }
    }

    /// The gamma scene pipeline stores the texel raw: sRGB 128 stays 128.
    #[test]
    fn gamma_scene_pass_stores_texels_raw() {
        let Some(bytes) = scene_albedo(LightingSpace::Gamma, [128, 128, 128, 255]) else {
            return;
        };
        for p in bytes.chunks_exact(4) {
            assert_eq!(p, [128, 128, 128, 255], "{p:?}");
        }
    }

    /// #437: a frame with more instances than one buffer the device accepts
    /// can hold draws the first that many and drops the rest, with no
    /// validation error. The oracle is the device's own validation at a
    /// small `max_buffer_size`: growing to the next power of two (512
    /// instances for 400) would create a buffer past it.
    #[test]
    fn instances_past_the_device_buffer_limit_are_dropped() {
        // `device()` reports (or, under SGL_REQUIRE_GPU, fails on) a host
        // without an adapter; this test needs its own limits.
        if device().is_none() {
            return;
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("an adapter, as device() found one");
        let max_instances = 300u64;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_buffer_size: max_instances * size_of::<InstanceRaw>() as u64,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))
        .unwrap();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut pass = SpritePass::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            LightingSpace::Gamma,
        );
        let mut assets = Assets::<Texture>::new();
        let white = assets.insert("white.png".into(), flat(1, 1, [255; 4]));
        pass.upload(&device, &queue, white, assets.get(white).unwrap())
            .unwrap();
        // 400 one-pixel sprites, one per pixel of a 20 × 20 target in row
        // order: the first 300 fill rows 0..15.
        let side = 20u32;
        let mut list = DrawList::new();
        for i in 0..side * side {
            let (x, y) = ((i % side) as f32, (i / side) as f32);
            list.push_screen(SpriteInstance::new(white, Vec2::new(x + 0.5, y + 0.5)));
        }
        let pixels = draw_screen_target(&device, &queue, &mut pass, &list, (side, side));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(error) = pollster::block_on(validation.pop()) {
            panic!("{error}");
        }
        assert_eq!(pass.draw_stats().screen.instances, max_instances as u32);
        for (i, p) in pixels.chunks_exact(4).enumerate() {
            let expected = if (i as u64) < max_instances {
                [255; 4]
            } else {
                [0; 4]
            };
            assert_eq!(p, expected, "pixel {i}");
        }
    }
}
