//! The pass dispatched alone, as the stage dispatches it, over a depth that
//! is near everywhere, into a mask cleared to transparent: each pixel is
//! one a wave must write, and a written pixel's alpha is 1, so a pixel left
//! at alpha 0 is one no wave reached.
use super::{ContactShadowStage, ENTRY, MEDIUM, Params, WAVE_SIZE};
use crate::{shading, test_support};
use glam::{DMat4, DVec4};

/// The depth everywhere: nearer than the far plane, so every pixel is
/// shaded.
const DEPTH: f32 = 0.5;

/// What the pass leaves on a screen of `size` toward a light whose
/// direction clip space takes to `projected`: the mask, four bytes a pixel.
fn mask(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    size: [u32; 2],
    projected: DVec4,
) -> Vec<u8> {
    let stage = ContactShadowStage::new(device);
    let extent = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let texture = |label, format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    };
    let depth = texture(
        "contact dispatch depth",
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let mask = texture(
        "contact dispatch mask",
        super::FORMAT,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let depth_view = depth.create_view(&Default::default());
    let mask_view = mask.create_view(&Default::default());
    let (params, waves) = Params::new(projected, size, false, 0);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("contact dispatch parameters"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&params));
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(MEDIUM.name),
        source: wgpu::ShaderSource::Wgsl(shading::compose(&[&MEDIUM]).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(MEDIUM.name),
        layout: Some(&stage.pipeline_layout),
        module: &shader,
        entry_point: Some(ENTRY),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("contact dispatch"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("contact dispatch clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &mask_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(DEPTH),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        if waves.iter().all(|&count| count > 0) {
            pass.dispatch_workgroups(WAVE_SIZE as u32, waves[0], waves[1]);
        }
    }
    queue.submit([encoder.finish()]);
    let error = pollster::block_on(validation.pop());
    assert!(error.is_none(), "{error:?}");
    test_support::read(device, queue, &mask, 4)
}

/// The pixels of `mask` on a screen of `size` that no wave wrote.
fn unwritten(mask: &[u8], [width, height]: [u32; 2]) -> Vec<[u32; 2]> {
    let row = (width * 4).div_ceil(256) * 256;
    (0..height)
        .flat_map(|y| (0..width).map(move |x| [x, y]))
        .filter(|&[x, y]| mask[(y * row + x * 4 + 3) as usize] == 0)
        .collect()
}

/// SGL's perspective at a vertical field of view of `fov_y` degrees on a
/// screen of `size`.
fn projection(fov_y: f32, [width, height]: [u32; 2]) -> DMat4 {
    crate::perspective(fov_y.to_radians(), width as f32 / height as f32, 0.1).as_dmat4()
}

/// The light pixel `light` names on a screen of `size`, as SGL's clip
/// space puts it there with w `w`: x and y over w are its NDC, y up.
fn toward_pixel([x, y]: [f64; 2], [width, height]: [u32; 2], w: f64) -> DVec4 {
    DVec4::new(
        (x / f64::from(width) * 2. - 1.) * w,
        (1. - y / f64::from(height) * 2.) * w,
        0.,
        w,
    )
}

/// A sun almost square to a 45° view of a 4K frame, its clip w between
/// 1e-6, from which Godot's rays converge on (or diverge from) its screen
/// position, and 1e-2, either side of the camera: that position lies up
/// to 1.4e9 pixels off the screen, far past where f32 holds a pixel. Every
/// pixel is still written, as with the sun anywhere else. With Godot's
/// rule, at 1.5e-6, 8,260,080 of the 8,294,400 went unwritten.
#[test]
fn a_sun_almost_square_to_the_view_reaches_every_pixel_of_a_4k_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [3840, 2160];
    let projection = projection(45., size);
    for w in [1.5e-6, 1e-5, 1e-4, 1e-3, 1e-2] {
        for side in [1., -1.] {
            let projected = projection * DVec4::new(0.6, 0.8, -w * side, 0.);
            let unwritten = unwritten(&mask(gpu, size, projected), size);
            assert!(
                unwritten.is_empty(),
                "with the sun's clip w {:e}, {} pixels are unwritten, first {:?}",
                w * side,
                unwritten.len(),
                unwritten.first()
            );
        }
    }
}

/// Rays parallel on screen (clip w 0) exactly along a diagonal, where
/// neither axis is the longer: the waves step one pixel along both, the
/// light's x and y being equal in size, and every pixel is written, for
/// each of the four diagonals. With Godot's rule, which starts the first
/// wave one early only where x is strictly the shorter, the shader taking
/// y as the march's axis at the tie, 10,860 pixels at the left were
/// unwritten toward (1, 1).
#[test]
fn the_exact_diagonal_parallel_light_reaches_every_pixel() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [640, 360];
    let [width, height] = size.map(f64::from);
    for (x, y) in [(1., 1.), (1., -1.), (-1., 1.), (-1., -1.)] {
        // The light's screen direction is (x * width, -y * height) / 2.
        let projected = DVec4::new(x * height, -y * width, 0., 0.);
        let unwritten = unwritten(&mask(gpu, size, projected), size);
        assert!(
            unwritten.is_empty(),
            "toward ({x}, {y}) on screen, {} pixels are unwritten, first {:?}",
            unwritten.len(),
            unwritten.first()
        );
    }
}

/// The pixel under the sun (and under the point opposite it, behind the
/// camera) has no march toward the light on screen: nothing on screen lies
/// between it and the light, so it is lit, 1, and every other pixel is
/// written too. With Godot's waves, the wave at the light's own pixel
/// interpolated over no distance: at a light position on a pixel's centre
/// (100.5) it divided 0 by 0, and that pixel was never written.
#[test]
fn the_pixel_under_the_light_is_lit() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let size: [u32; 2] = [512, 256];
    let row = (size[0] * 4).div_ceil(256) * 256;
    for light in [[100.5, 100.5], [100.25, 100.75], [100.75, 100.25]] {
        for w in [1., -1.] {
            let mask = mask(gpu, size, toward_pixel(light, size, w));
            let unwritten = unwritten(&mask, size);
            assert!(
                unwritten.is_empty(),
                "with the light at {light:?} and w {w}, {} pixels are unwritten, first {:?}",
                unwritten.len(),
                unwritten.first()
            );
            let at = (100 * row + 100 * 4) as usize;
            assert_eq!(
                mask[at..at + 4],
                [255, 0, 0, 255],
                "the pixel under the light at {light:?}, w {w}, is lit"
            );
        }
    }
}
