//! Velvet's targets, as `SSEffects::ssr_allocate_buffers` allocates them,
//! with SGL3D's full-resolution inputs and the temporal pass's history,
//! whose two halves take the place of Godot's one `RB_SSR`.
use super::FilterParams;

/// One view of each of `texture`'s first `mips` levels.
pub(super) fn mip_views(texture: &wgpu::Texture, mips: u32) -> Vec<wgpu::TextureView> {
    (0..mips)
        .map(|mip| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            })
        })
        .collect()
}

/// `SSEffects::ssr_allocate_buffers`, with SGL3D's full-resolution inputs.
pub(super) struct Targets {
    pub(super) full: [u32; 2],
    pub(super) half: bool,
    /// The traced size: full, or half with `half`.
    pub(super) size: [u32; 2],
    pub(super) mipmaps: u32,
    /// Godot's normal-roughness buffer at full resolution. Its depth there
    /// is SGL3D's surface depth, which the passes read as it is.
    pub(super) normal_roughness: wgpu::TextureView,
    /// `RB_NORMAL_ROUGHNESS` at half size.
    pub(super) normal_roughness_half: Option<wgpu::TextureView>,
    /// SGL3D's motion at half size, of the pixel each texel's depth and
    /// normal-roughness come from.
    pub(super) motion_half: Option<wgpu::TextureView>,
    /// `RB_HIZ`: all mips, and one view per mip.
    pub(super) hiz: wgpu::TextureView,
    pub(super) hiz_mips: Vec<wgpu::TextureView>,
    pub(super) filter_params: Vec<wgpu::Buffer>,
    /// `RB_MIP_LEVEL`.
    pub(super) mip_level: wgpu::TextureView,
    /// The resolved reflections at full resolution (`RB_FINAL`), which the
    /// resolve writes whole every frame.
    pub(super) output: wgpu::TextureView,
    /// This frame's traced hits, before temporal accumulation.
    pub(super) traced: wgpu::TextureView,
    /// The depth of each receiver's reflected point, for hit reprojection.
    pub(super) reprojection: wgpu::TextureView,
    /// Accumulated hits, alternating between frames, each `RB_SSR` in the
    /// frame that writes it: the temporal pass writes its first level, the
    /// roughness filter the rest, and the resolve reads all of them. The
    /// next frame accumulates over the first level.
    pub(super) history: [wgpu::TextureView; 2],
    pub(super) history_mips: [Vec<wgpu::TextureView>; 2],
    /// The receiver depth the accumulated hits were stored with.
    pub(super) depth_history: [wgpu::TextureView; 2],
}

impl Targets {
    pub(super) fn new(device: &wgpu::Device, full: [u32; 2], half: bool) -> Self {
        let size = if half {
            full.map(|v| (v / 2).max(1))
        } else {
            full
        };
        let mut mipmaps = 1;
        let [mut width, mut height] = size;
        while width > 1 && height > 1 {
            width /= 2;
            height /= 2;
            mipmaps += 1;
        }
        let texture = |label, size: [u32; 2], format, mips| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
        };
        let view = |texture: wgpu::Texture| texture.create_view(&Default::default());
        // The planar method writes its pictures into the resolved
        // reflections, in place (`stages::reflections::planar`).
        let resolved = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Godot SSR resolved"),
            size: wgpu::Extent3d {
                width: full[0],
                height: full[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::shading::gbuffer::COLOR,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let normal_roughness_format = wgpu::TextureFormat::Rgba16Float;
        let hiz = texture(
            "Godot SSR hi-z",
            size,
            wgpu::TextureFormat::R32Float,
            mipmaps,
        );
        let history = [0, 1].map(|_| {
            texture(
                "Godot SSR history",
                size,
                crate::shading::gbuffer::COLOR,
                mipmaps,
            )
        });
        Self {
            full,
            half,
            size,
            mipmaps,
            normal_roughness: view(texture(
                "Godot SSR normal roughness",
                full,
                normal_roughness_format,
                1,
            )),
            normal_roughness_half: half.then(|| {
                view(texture(
                    "Godot SSR half normal roughness",
                    size,
                    normal_roughness_format,
                    1,
                ))
            }),
            motion_half: half.then(|| {
                view(texture(
                    "Godot SSR half motion",
                    size,
                    crate::shading::gbuffer::MOTION,
                    1,
                ))
            }),
            hiz_mips: mip_views(&hiz, mipmaps),
            hiz: view(hiz),
            filter_params: (0..mipmaps)
                .map(|m| {
                    crate::counters::buffer_init(
                        device,
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("Godot SSR filter parameters"),
                            contents: bytemuck::bytes_of(&FilterParams {
                                screen_size: size.map(|v| (v >> m).max(1) as i32),
                                mip_level: m,
                                pad: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        },
                    )
                })
                .collect(),
            mip_level: view(texture(
                "Godot SSR mip level",
                size,
                wgpu::TextureFormat::R32Float,
                1,
            )),
            output: view(resolved),
            traced: view(texture(
                "Godot SSR traced",
                size,
                crate::shading::gbuffer::COLOR,
                1,
            )),
            reprojection: view(texture(
                "Godot SSR reprojection",
                size,
                wgpu::TextureFormat::R32Float,
                1,
            )),
            history_mips: history
                .each_ref()
                .map(|texture| mip_views(texture, mipmaps)),
            history: history.map(view),
            depth_history: [0, 1].map(|_| {
                view(texture(
                    "Godot SSR depth history",
                    size,
                    wgpu::TextureFormat::R32Float,
                    1,
                ))
            }),
        }
    }
}
