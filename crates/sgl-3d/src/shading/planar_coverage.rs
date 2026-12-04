//! The planar coverage mask: per render pixel, which planar reflector's
//! surface is the surface there (the architecture's Reflections, "Planar
//! reflections"). One R8 target a view holds while it shows a reflector,
//! drawn once a frame before the screen-space method (`stages::reflections::
//! planar`, `view::pipelines::GeometryPass::PlanarCoverage`): the method's
//! inputs read it to leave a reflector's surface untraced, and the planar
//! method to place each picture. `planar_coverage.wgsl` reads it.

/// One channel, eight bits: a place among the reflectors a view shows.
pub(crate) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// How many reflectors a view shows in a frame: the places the mask's
/// channel holds beside 0, no reflector.
pub(crate) const PLACES: usize = 255;

/// The mask's target in the pass that marks it: the fragment's 1 scaled by
/// the draw's blend constant, the value of its reflector's place (`place`),
/// so one pipeline per material marks every reflector.
pub(crate) fn target() -> Option<wgpu::ColorTargetState> {
    let scaled = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Constant,
        dst_factor: wgpu::BlendFactor::Zero,
        operation: wgpu::BlendOperation::Add,
    };
    Some(wgpu::ColorTargetState {
        format: FORMAT,
        blend: Some(wgpu::BlendState {
            color: scaled,
            alpha: scaled,
        }),
        write_mask: wgpu::ColorWrites::RED,
    })
}

/// The blend constant that marks the surfaces of the reflector at `index`
/// (below `PLACES`) among those a view shows: its place, `index + 1`, over
/// 255, which an R8 target stores exactly.
pub(crate) fn place(index: usize) -> wgpu::Color {
    debug_assert!(index < PLACES);
    let value = (index + 1) as f64 / 255.;
    wgpu::Color {
        r: value,
        g: value,
        b: value,
        a: value,
    }
}

/// The mask of a view that shows no reflector: one texel that marks none,
/// which a reader's lookup stays within (`planar_coverage.wgsl`).
pub(crate) fn none(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    crate::counters::texture_init(
        device,
        queue,
        &wgpu::TextureDescriptor {
            label: Some("no planar coverage"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &[0],
    )
    .create_view(&Default::default())
}
