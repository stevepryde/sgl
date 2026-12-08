//! The projection's fill alone (project.wgsl): its production shader run
//! over probes written by hand, some of whose texels hold radiance and the
//! rest of which take the light the probe was given for them.
use super::{Basis, PROJECT, PROJECT_ENTRY, Params, basis};
use crate::{shading, test_support};
use glam::Vec3;

/// The lattice's probes a side, and an irradiance map's texels a side
/// (common.wgsl's SCREEN_PROBE_MAP_SIDE).
const PROBES: usize = 8;
const MAP_SIDE: usize = 3;
/// The furnace: its radiance, and the share of it that misses give.
const FURNACE: [f32; 4] = [0.75, 0.5, 0.25, 0.375];
/// A texel that holds nothing (common.wgsl's SCREEN_PROBE_NONE).
const NONE: [f32; 4] = [0., 0., 0., -1.];

/// Probe `probe`'s normal: the lattice's probes spread over the sphere (a
/// Fibonacci lattice).
fn normal(probe: usize) -> Vec3 {
    let z = 1. - (2. * probe as f32 + 1.) / (PROBES * PROBES) as f32;
    let turn = probe as f32 * 2.399_963_1;
    let radius = (1. - z * z).sqrt();
    Vec3::new(radius * turn.cos(), radius * turn.sin(), z)
}

/// Whether probe `probe`'s texel `texel` holds radiance: none of the first
/// probes' texels, all of the last ones', and a scattered share of those
/// between.
fn holds(probe: usize, texel: usize) -> bool {
    (probe * 7 + texel * 13) % 9 < probe * 10 / (PROBES * PROBES)
}

/// Every probe's irradiance map as the projection writes it where the held
/// texels hold the furnace and each probe is given `fill` for the rest, and
/// the texels each probe holds.
fn projected(fill: [f32; 4]) -> Option<(Vec<u8>, Vec<usize>)> {
    let (device, queue) = test_support::device()?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("screen probe projection"),
        source: wgpu::ShaderSource::Wgsl(shading::compose(&[&PROJECT]).into()),
    });
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let uniform = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let read = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: false },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, uniform),
            entry(1, uniform),
            entry(2, read),
            entry(3, read),
            entry(4, read),
            entry(
                5,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            ),
            entry(6, read),
        ],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
        ),
        module: &module,
        entry_point: Some(PROJECT_ENTRY),
        compilation_options: Default::default(),
        cache: None,
    });
    let tiles = [PROBES as u32; 2];
    let buffer = |bytes: &[u8]| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        buffer
    };
    let params = buffer(bytemuck::bytes_of(&Params {
        tiles,
        ..bytemuck::Zeroable::zeroed()
    }));
    let directions = buffer(bytemuck::bytes_of(&Basis {
        directions: basis::cosine_directions(),
    }));
    let texture = |size: [u32; 2], format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screen probe projection case"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let input = |size: [u32; 2], texels: &[[f32; 4]]| {
        let texture = texture(
            size,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 16),
                rows_per_image: None,
            },
            texture.size(),
        );
        texture.create_view(&Default::default())
    };
    let probes = PROBES * PROBES;
    let positions = vec![[0., 0., 0., 10.]; probes];
    let normals: Vec<[f32; 4]> = (0..probes)
        .map(|probe| {
            let [x, y] = test_support::octahedral(normal(probe));
            [x, y, 0., 1.]
        })
        .collect();
    let atlas = PROBES * basis::SIDE;
    let mut filtered = vec![NONE; atlas * atlas];
    let mut held = vec![0; probes];
    for (probe, held) in held.iter_mut().enumerate() {
        for texel in 0..basis::TEXELS {
            if holds(probe, texel) {
                let [x, y] = [
                    probe % PROBES * basis::SIDE + texel % basis::SIDE,
                    probe / PROBES * basis::SIDE + texel / basis::SIDE,
                ];
                filtered[y * atlas + x] = FURNACE;
                *held += 1;
            }
        }
    }
    assert!(held.contains(&0) && held.contains(&basis::TEXELS));
    assert!(held.iter().filter(|&&held| (8..56).contains(&held)).count() > probes / 2);
    let output = texture(
        tiles.map(|side| side * MAP_SIDE as u32),
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let views = [
        (2, input(tiles, &positions)),
        (3, input(tiles, &normals)),
        (4, input([atlas as u32; 2], &filtered)),
        (5, output.create_view(&Default::default())),
        (6, input(tiles, &vec![fill; probes])),
    ];
    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: params.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: directions.as_entire_binding(),
        },
    ];
    entries.extend(views.iter().map(|(binding, view)| wgpu::BindGroupEntry {
        binding: *binding,
        resource: wgpu::BindingResource::TextureView(view),
    }));
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    Some((test_support::read(&device, &queue, &output, 8), held))
}

/// The half floats of the map texel `texel`.
fn halves(texel: &[u8]) -> [u16; 4] {
    std::array::from_fn(|channel| u16::from_le_bytes([texel[channel * 2], texel[channel * 2 + 1]]))
}

/// The probe that holds the map texel `at` of the maps' picture.
fn probe_of(at: usize) -> usize {
    let width = PROBES * MAP_SIDE;
    at / width / MAP_SIDE * PROBES + at % width / MAP_SIDE
}

// Plausible defects: the texels that hold nothing weigh as black in the
// probe's own light or in its change over the normals about it (a slope no
// ray measured, toward the side whose texels the probe has traced), or the
// light they take is weighed by the held texels' weights. The oracle is a
// furnace: where every held texel holds one radiance and the probe is given
// the same light for the rest, every texel of its irradiance map holds
// that radiance and share of misses within a step of a half float, whatever
// the probe's normal and whichever of its texels hold: none, all or any
// part of them.
#[test]
fn a_furnace_held_in_part_and_filled_is_a_furnace_on_every_normal() {
    let Some((maps, held)) = projected(FURNACE) else {
        return;
    };
    for (at, texel) in maps.chunks_exact(8).enumerate() {
        let probe = probe_of(at);
        for (channel, read) in halves(texel).into_iter().enumerate() {
            let furnace = FURNACE[channel];
            assert!(
                read.abs_diff(test_support::to_half(furnace)) <= 1,
                "the probe of normal {:?} holding {} texels: a texel of its map holds {} in \
                 channel {channel}, not {furnace}",
                normal(probe),
                held[probe],
                test_support::half(&read.to_le_bytes())
            );
        }
    }
}

// Plausible defects: the fill replaces what a probe holds, or is mixed into
// a probe that holds every texel, or a probe that holds none keeps some
// other light. The oracle needs no weight: given a fill unlike the furnace,
// a probe holding every texel is the furnace in every texel of its map, a
// probe holding none is the fill in every one, and the middle texel of any
// other, the probe's own light, lies between the two.
#[test]
fn the_fill_takes_only_the_texels_a_probe_does_not_hold() {
    const FILL: [f32; 4] = [0.125, 1.5, 0.75, 0.875];
    let Some((maps, held)) = projected(FILL) else {
        return;
    };
    for (at, texel) in maps.chunks_exact(8).enumerate() {
        let probe = probe_of(at);
        let width = PROBES * MAP_SIDE;
        let middle = at % width % MAP_SIDE == 1 && at / width % MAP_SIDE == 1;
        for (channel, read) in halves(texel).into_iter().enumerate() {
            let [furnace, fill] =
                [FURNACE, FILL].map(|light| test_support::to_half(light[channel]));
            let [low, high] = [furnace.min(fill), furnace.max(fill)];
            let within = match held[probe] {
                0 => read.abs_diff(fill) <= 1,
                basis::TEXELS => read.abs_diff(furnace) <= 1,
                _ => !middle || (low - 1..=high + 1).contains(&read),
            };
            assert!(
                within,
                "the probe of normal {:?} holding {} texels: a texel of its map holds {} in \
                 channel {channel}",
                normal(probe),
                held[probe],
                test_support::half(&read.to_le_bytes())
            );
        }
    }
}
