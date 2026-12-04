//! Sparse probe updates at the production blend boundary. Four rays toward
//! +Z leave the opposite octahedral hemisphere unobserved; its existing
//! light, visibility and sky visibility must remain, rather than treating no
//! sample as zero, and a fresh probe's must start at max-distance moments,
//! no light and the whole sky (G-7). The four rays hit, so the texels they
//! reach see no sky: a fresh probe takes that share whole (G-5). Rays that
//! meet a surface at no distance are hits to every rule that reads them.
use super::buffers::{Convergence, VolumeUniform};
use super::pipelines::UPDATE;
use super::volume::{Layouts, texture};
use crate::{shading, test_support};
use wgpu::util::DeviceExt;

fn half2(a: f32, b: f32) -> u32 {
    u32::from(test_support::to_half(a)) | (u32::from(test_support::to_half(b)) << 16)
}

/// What one probe of a lattice of one holds after a turn.
struct Turn {
    /// Its depth moments' history, a word a texel.
    depths: Vec<u32>,
    /// Its irradiance estimators, six words a texel.
    variance: Vec<u32>,
    /// The probe texture's texels, 18 to a row.
    pixels: Vec<u8>,
}

impl Turn {
    fn texel(&self, x: usize, y: usize) -> [u16; 4] {
        let at = (y * 18 + x) * 8;
        std::array::from_fn(|channel| {
            u16::from_le_bytes([
                self.pixels[at + channel * 2],
                self.pixels[at + channel * 2 + 1],
            ])
        })
    }
}

/// One turn's blends of a probe, of spacing 1 and longest ray 1.5, that
/// traced four of `ray` (a packed `DdgiRay`), from `old_depth` in every
/// depth texel, `old_variance` in every irradiance texel, and a state that
/// has been `blended` or has not.
fn turn(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ray: [u32; 4],
    old_depth: u32,
    old_variance: [u32; 6],
    blended: bool,
) -> Turn {
    let layouts = Layouts::new(device);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layouts.update)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(shading::compose(&[&UPDATE]).into()),
    });
    let pipeline = |entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let irradiance = pipeline("update_irradiance");
    let depth = pipeline("update_depth");
    let storage = |bytes: &[u8]| {
        crate::scene::buffer(
            device,
            "sparse probe history",
            bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
    };
    let rays: Vec<u32> = ray.into_iter().cycle().take(4 * 4).collect();
    let ray_texture = device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 4,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&rays),
        )
        .create_view(&Default::default());
    let uniform = VolumeUniform {
        max_distance: 1.5,
        spacing: [1.; 3],
        max_rays: 4,
        probes: [1; 3],
        probe_count: 1,
        traced: 1,
        ..bytemuck::Zeroable::zeroed()
    };
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let ray_counts = storage(bytemuck::cast_slice(&[4u32]));
    let traced = storage(bytemuck::cast_slice(&[0u32]));
    let convergence = storage(&[0; std::mem::size_of::<Convergence>()]);
    let depths = storage(bytemuck::cast_slice(&[old_depth; 16 * 16]));
    let variance_words: Vec<u32> = old_variance.into_iter().cycle().take(6 * 6 * 6).collect();
    let variance = storage(bytemuck::cast_slice(&variance_words));
    let state = [0, half2(0., if blended { 1. } else { 0. }), 0, 1 << 25];
    let states = storage(bytemuck::cast_slice(&state));
    let output = texture(
        device,
        "sparse probe output",
        [18, 27],
        wgpu::TextureFormat::Rgba16Float,
    );
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layouts.update,
        entries: &[
            entry(0, uniform.as_entire_binding()),
            entry(1, ray_counts.as_entire_binding()),
            entry(2, wgpu::BindingResource::TextureView(&ray_texture)),
            entry(3, variance.as_entire_binding()),
            entry(4, depths.as_entire_binding()),
            entry(5, states.as_entire_binding()),
            entry(6, wgpu::BindingResource::TextureView(&output)),
            entry(7, traced.as_entire_binding()),
            entry(8, convergence.as_entire_binding()),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for pipeline in [&irradiance, &depth] {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    Turn {
        depths: test_support::read_words(device, queue, &depths),
        variance: test_support::read_words(device, queue, &variance),
        // The texture and its copied borders are what receivers sample.
        pixels: test_support::read(device, queue, output.texture(), 8),
    }
}

/// Every irradiance texel's estimator before the turn: 1 throughout, the
/// inconsistency too, and a sky visibility of 0.25 in the spare half.
fn old_variance() -> [u32; 6] {
    let ones = half2(1., 1.);
    [ones, ones, ones, ones, ones, half2(1., 0.25)]
}

#[test]
fn four_ray_updates_keep_unobserved_depth_and_irradiance_history() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    // Four rays hit a bright surface half a spacing away along +Z. Exact
    // axis directions give an independently known unsampled -Z hemisphere.
    let ray = [0, half2(1., 0.5), half2(2., 2.), half2(2., 0.)];
    for blended in [true, false] {
        // Both cases start with deliberately nonzero old data, so a fresh
        // probe must also replace any previous occupant's unsampled texels.
        let old_depth = half2(1., 1.);
        let old_variance = old_variance();
        let turn = turn(&device, &queue, ray, old_depth, old_variance, blended);
        let (depths, variance) = (&turn.depths, &turn.variance);
        // Octahedral corner texels point toward -Z (|x|+|y|>1).
        // They receive none of the four +Z rays in either blend's kernel.
        for index in [0, 15, 240, 255] {
            assert_eq!(
                depths[index],
                if blended { old_depth } else { half2(1.5, 2.25) },
                "blended={blended}, depth corner {index}"
            );
        }
        for index in [0, 5, 30, 35] {
            let words = &variance[index * 6..(index + 1) * 6];
            if blended {
                assert_eq!(
                    words, old_variance,
                    "irradiance corner {index} changed without a sample"
                );
            } else {
                assert_eq!(
                    words[..5],
                    [0; 5],
                    "fresh irradiance corner {index} retained old light"
                );
                assert_eq!(
                    words[5] >> 16,
                    u32::from(test_support::to_half(1.)),
                    "fresh irradiance corner {index} retained old sky visibility"
                );
            }
        }
        // The texture and its copied borders are what receivers sample;
        // preserving only the CPU-readable history buffer is insufficient.
        let texel = |x, y| turn.texel(x, y);
        let expected_depth =
            if blended { [1., 1.] } else { [1.5, 2.25] }.map(test_support::to_half);
        for [x, y] in [[1, 1], [16, 16], [0, 17], [17, 0]] {
            assert_eq!(
                texel(x, y)[..2],
                expected_depth,
                "unobserved depth texture ({x},{y})"
            );
        }
        let expected_color = test_support::to_half(if blended { 1. } else { 0. });
        let expected_sky = test_support::to_half(if blended { 0.25 } else { 1. });
        for [x, y] in [[1, 19], [6, 24], [0, 25], [7, 18]] {
            assert_eq!(
                texel(x, y),
                [expected_color, expected_color, expected_color, expected_sky],
                "unobserved irradiance texture ({x},{y})"
            );
        }
        // The central +Z texels do receive rays and still update: the sky
        // visibility toward the fresh probe's hits is 0, and a blended
        // probe's falls from 0.25 at the depth maps' rate, 0.02 a turn.
        assert_ne!(depths[7 * 16 + 7], old_depth);
        let central = (2 * 6 + 2) * 6;
        assert_ne!(variance[central], old_variance[0]);
        let sky = test_support::half(&(variance[central + 5] >> 16).to_le_bytes()[..2]);
        let expected = if blended { 0.25 * 0.98 } else { 0. };
        assert!(
            (sky - expected).abs() <= 1e-3,
            "blended={blended}, central sky visibility {sky}"
        );
        let [_, _, _, alpha] = texel(3, 21);
        assert_eq!(
            alpha,
            test_support::to_half(sky),
            "blended={blended}, central sky visibility in the texture"
        );
    }
}

/// A ray's depth is -1 where it missed, so one that met a front face at no
/// distance (a hit nearer than a half float's least value is stored as 0)
/// is a hit to every rule: the depth map holds the surface at the probe,
/// not the longest ray's distance; the sky visibility holds none; the probe
/// has a surface in its cell, so it lights every receiver (G-9); and the
/// relocation moves it back along the rays (G-8).
#[test]
fn a_ray_that_meets_a_surface_at_no_distance_is_a_hit_to_every_rule() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    // Four rays along +Z that meet a front face at distance 0.
    let ray = [0, half2(1., 0.), half2(2., 2.), half2(2., 0.)];
    let turn = turn(&device, &queue, ray, half2(1., 1.), old_variance(), false);
    // The depth texel about +Z holds a mean distance and a mean square of
    // 0, where a miss holds the longest ray's 1.5 and its square.
    assert_eq!(
        turn.depths[7 * 16 + 7],
        half2(0., 0.),
        "the depth moments toward the surface"
    );
    // The irradiance texel about +Z sees no sky.
    let central = (2 * 6 + 2) * 6;
    assert_eq!(
        turn.variance[central + 5] >> 16,
        u32::from(test_support::to_half(0.)),
        "the sky visibility toward the surface"
    );
    // The probe's data texel, under its depth map and its irradiance map:
    // its offset in half spacings, and 1 where it lights every receiver
    // (0.5 where no front face lies in its cell).
    let [_, _, offset, lights] = turn
        .texel(0, 26)
        .map(|half| test_support::half(&half.to_le_bytes()));
    assert_eq!(
        lights, 1.,
        "a front face in the probe's cell makes it light static receivers"
    );
    // Each of the four rays pushes the probe back by the 0.15 it keeps
    // from surfaces (a tenth of the longest ray), the offset takes 0.01 of
    // the sum, and half a spacing is 0.5: -4 * 0.15 * 0.01 / 0.5.
    assert!(
        (offset - -0.012).abs() <= 1e-4,
        "the surface at the probe moved it {offset} half spacings along +Z"
    );
}
