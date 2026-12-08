//! The filter's arithmetic alone (filter.wgsl): its production shader run
//! over lattices of probes written by hand, whose shared radiance is known
//! in closed form from the tent's weights and the tests of what two probes
//! share.
use super::{FILTER, FILTER_ENTRY, Params, basis};
use crate::{shading, test_support};
use glam::{DVec3, Vec3};

/// The lattice's probes a side, and the way between two in metres.
const PROBES: usize = 8;
const APART: f32 = 0.125;
/// A probe's view depth, and a hit far enough that every probe beside one
/// sees it under the same direction (a tenth of it is more than the way to
/// a diagonal neighbour).
const DEPTH: f32 = 10.;
const FAR: f32 = 10.;
/// A miss's distance (common.wgsl's SCREEN_PROBE_SKY).
const SKY: f32 = 30_000.;

#[derive(Clone, Copy)]
struct Probe {
    position: Vec3,
    normal: Vec3,
    valid: bool,
}

/// A lattice of probes and their radiance: rgb and the hit's distance, 0 a
/// texel that holds nothing.
struct Lattice {
    probes: Vec<Probe>,
    radiance: Vec<[f32; 4]>,
}

impl Lattice {
    /// Probes on the plane z = 0 facing +Z, each texel of probe [x, y]
    /// holding `held(x, y)`.
    fn flat(held: impl Fn(usize, usize) -> [f32; 4]) -> Self {
        let mut lattice = Self {
            probes: (0..PROBES * PROBES)
                .map(|at| Probe {
                    position: Vec3::new((at % PROBES) as f32, (at / PROBES) as f32, 0.) * APART,
                    normal: Vec3::Z,
                    valid: true,
                })
                .collect(),
            radiance: vec![[0.; 4]; PROBES * PROBES * basis::TEXELS],
        };
        for at in 0..PROBES * PROBES {
            for texel in 0..basis::TEXELS {
                lattice.set(at, texel, held(at % PROBES, at / PROBES));
            }
        }
        lattice
    }

    /// Where probe `probe`'s texel `texel` lies in the atlas.
    fn at(probe: usize, texel: usize) -> usize {
        let [x, y] = [
            probe % PROBES * basis::SIDE + texel % basis::SIDE,
            probe / PROBES * basis::SIDE + texel / basis::SIDE,
        ];
        y * PROBES * basis::SIDE + x
    }

    fn set(&mut self, probe: usize, texel: usize, held: [f32; 4]) {
        self.radiance[Self::at(probe, texel)] = held;
    }

    /// Whether probe `probe` traces its texel `texel`: the texel's centre
    /// lies above the sine 0.15 below its tangent plane (common.wgsl's
    /// SCREEN_PROBE_HORIZON), and none of these lattices' lies within a
    /// hundredth of it.
    fn traces(&self, probe: usize, texel: usize) -> bool {
        let centre = DVec3::from_array(basis::direction(basis::texel_centre(texel)));
        let above = centre.dot(self.probes[probe].normal.as_dvec3());
        assert!((above + 0.15).abs() > 0.01, "texel {texel}: {above}");
        above > -0.15
    }
}

fn texture(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screen probe filter case"),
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
}

/// `lattice` through the filter: each atlas texel's shared radiance and
/// its alpha, or `None` without a device.
fn filtered(lattice: &Lattice) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = test_support::device()?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("screen probe filter"),
        source: wgpu::ShaderSource::Wgsl(shading::compose(&[&FILTER]).into()),
    });
    let read = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            read(1),
            read(2),
            read(3),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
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
        entry_point: Some(FILTER_ENTRY),
        compilation_options: Default::default(),
        cache: None,
    });
    let tiles = [PROBES as u32; 2];
    let atlas = tiles.map(|side| side * basis::SIDE as u32);
    let params = Params {
        tiles,
        ..bytemuck::Zeroable::zeroed()
    };
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&params));
    let input = |size: [u32; 2], texels: &[[f32; 4]]| {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let texture = texture(&device, size, wgpu::TextureFormat::Rgba32Float, usage);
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
    let positions: Vec<[f32; 4]> = lattice
        .probes
        .iter()
        .map(|probe| [probe.position.x, probe.position.y, probe.position.z, DEPTH])
        .collect();
    let normals: Vec<[f32; 4]> = lattice
        .probes
        .iter()
        .map(|probe| {
            let [x, y] = test_support::octahedral(probe.normal);
            [x, y, 0., if probe.valid { 1. } else { 0. }]
        })
        .collect();
    let output = texture(
        &device,
        atlas,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let views = [
        input(tiles, &positions),
        input(tiles, &normals),
        input(atlas, &lattice.radiance),
        output.create_view(&Default::default()),
    ];
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: buffer.as_entire_binding(),
    }];
    entries.extend(
        views
            .iter()
            .zip(1..)
            .map(|(view, binding)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }),
    );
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
        pass.dispatch_workgroups(tiles[0], tiles[1], 1);
    }
    queue.submit([encoder.finish()]);
    let bytes = test_support::read(&device, &queue, &output, 8);
    Some(
        bytes
            .chunks_exact(8)
            .map(|texel| std::array::from_fn(|channel| test_support::half(&texel[channel * 2..])))
            .collect(),
    )
}

/// What a texel that holds nothing reads (common.wgsl's SCREEN_PROBE_NONE).
const NONE: [f32; 4] = [0., 0., 0., -1.];

/// Requires each probe's texels it traces to hold `expected(probe, texel)`
/// to the bit, and the others nothing.
fn expect(
    what: &str,
    lattice: &Lattice,
    filtered: &[[f32; 4]],
    expected: impl Fn(usize, usize) -> Option<[f32; 4]>,
) {
    for probe in 0..PROBES * PROBES {
        for texel in 0..basis::TEXELS {
            let read = filtered[Lattice::at(probe, texel)];
            let traced = lattice.probes[probe].valid && lattice.traces(probe, texel);
            let expected = if traced {
                expected(probe, texel)
            } else {
                Some(NONE)
            };
            if let Some(expected) = expected {
                assert_eq!(
                    read,
                    expected,
                    "{what}: probe {:?}, texel {texel}",
                    [probe % PROBES, probe / PROBES]
                );
            }
        }
    }
}

// Plausible defects: the weights' sum the filter divides by is not the sum
// of the weights it added (a constant 16, so a probe at the lattice's edge
// or beside a probe it shares nothing with darkens), or a texel a probe
// does not trace takes a value. The oracle is the furnace: every probe
// holding one radiance, whatever its hits' distances, each traced texel
// holds exactly it, at the lattice's edges and corners too, and each other
// texel nothing; where every hit is a miss the share of misses is 1, and 0
// where none is.
#[test]
fn a_furnace_is_shared_whole() {
    for (what, distance, misses) in [("hits", [3., 7.5, 40.], 0.), ("misses", [SKY; 3], 1.)] {
        let lattice = Lattice::flat(|x, y| [0.75, 0.5, 0.25, distance[(x + 2 * y) % 3]]);
        let Some(filtered) = filtered(&lattice) else {
            return;
        };
        let traced = (0..basis::TEXELS)
            .filter(|&texel| lattice.traces(0, texel))
            .count();
        assert!((32..56).contains(&traced), "a probe traces {traced} texels");
        expect(what, &lattice, &filtered, |_, _| {
            Some([0.75, 0.5, 0.25, misses])
        });
    }
}

// Plausible defect: the footprint is not centred on the probe (its offset
// left out, or taken from the lattice's corner), or its weights are not
// symmetric about it. The oracle is a ramp: radiance linear in the probe's
// place is its own mean under any symmetric footprint, so each probe with
// all eight neighbours holds exactly what it held.
#[test]
fn a_ramp_keeps_its_slope() {
    let ramp = |x: usize, y: usize| {
        [
            8. + x as f32 + 2. * y as f32,
            100. - 3. * x as f32,
            y as f32,
        ]
    };
    let lattice = Lattice::flat(|x, y| {
        let [r, g, b] = ramp(x, y);
        [r, g, b, FAR]
    });
    let Some(filtered) = filtered(&lattice) else {
        return;
    };
    expect("a ramp", &lattice, &filtered, |probe, _| {
        let [x, y] = [probe % PROBES, probe / PROBES];
        let inner = |at: usize| (1..PROBES - 1).contains(&at);
        (inner(x) && inner(y)).then(|| {
            let [r, g, b] = ramp(x, y);
            [r, g, b, 0.]
        })
    });
}

// Plausible defects: the weights are not the tent's (a box, which leaves a
// texel's own ray a ninth), or are normalised so that light is made or
// lost between probes. The oracle is an impulse: one texel of one probe
// holding 64 among probes holding none, the texel holds a quarter of it,
// the four probes beside it an eighth each and the four diagonal ones a
// sixteenth, which sum to 64, and every other texel nothing.
#[test]
fn an_impulse_is_spread_whole_by_the_tent() {
    const AT: [usize; 2] = [4, 3];
    let mut lattice = Lattice::flat(|_, _| [0., 0., 0., FAR]);
    let texel = (0..basis::TEXELS)
        .find(|&texel| lattice.traces(0, texel))
        .unwrap();
    lattice.set(AT[1] * PROBES + AT[0], texel, [64., 32., 16., FAR]);
    let Some(filtered) = filtered(&lattice) else {
        return;
    };
    let share = |probe: usize, at: usize| {
        let away = [probe % PROBES, probe / PROBES]
            .iter()
            .zip(AT)
            .map(|(&place, impulse)| place.abs_diff(impulse))
            .collect::<Vec<_>>();
        if at != texel || away[0] > 1 || away[1] > 1 {
            return 0.;
        }
        [0.25, 0.125, 0.0625][away[0] + away[1]]
    };
    expect("an impulse", &lattice, &filtered, |probe, at| {
        let share = share(probe, at);
        Some([64. * share, 32. * share, 16. * share, 0.])
    });
    let sum: f32 = (0..PROBES * PROBES)
        .map(|probe| filtered[Lattice::at(probe, texel)][0])
        .sum();
    assert_eq!(sum, 64.);
    assert_eq!(filtered[Lattice::at(AT[1] * PROBES + AT[0], texel)][0], 16.);
}

// Plausible defects: light crosses between two surfaces (the surface weight
// left out of the filter, or a weight below the least that shares counted),
// a probe takes a neighbour's hit so near that the two see it under other
// directions, or, the test being the neighbour's distance alone, a probe
// with a near hit takes its neighbours' far ones while they leave its own,
// so an emitter's light beside it is lost (the defect that left the
// scenario suite's appearing patch at 0.35 of its light). The oracle is
// each lattice's own light: of two halves, one lit to 1 and one dark, on
// planes a metre apart, on normals at a right angle, and where the dark
// half's hits lie half a metre off, each probe holds exactly its own half's
// light, 1 or 0.
#[test]
fn an_edge_passes_exactly_nothing() {
    let lit = |x: usize| if x < PROBES / 2 { 1. } else { 0. };
    let halves = |distance: [f32; 2]| {
        Lattice::flat(|x, _| {
            let light = lit(x);
            [light, light, light, distance[usize::from(x >= PROBES / 2)]]
        })
    };
    let mut depth = halves([FAR; 2]);
    let mut normal = halves([FAR; 2]);
    for probe in 0..PROBES * PROBES {
        if probe % PROBES >= PROBES / 2 {
            depth.probes[probe].position.z = 1.;
            normal.probes[probe].normal = Vec3::X;
        }
    }
    for (what, lattice) in [
        ("planes a metre apart", depth),
        ("normals at a right angle", normal),
        ("the lit half's hits near", halves([0.5, FAR])),
        ("the dark half's hits near", halves([FAR, 0.5])),
    ] {
        let Some(filtered) = filtered(&lattice) else {
            return;
        };
        expect(what, &lattice, &filtered, |probe, _| {
            let light = lit(probe % PROBES);
            Some([light, light, light, 0.])
        });
    }
}

// Plausible defects: a texel that holds nothing is shared as black (its
// neighbours darken), an invalid tile's stale radiance is shared, or a
// texel its probe has not traced takes its neighbours' light for its own
// (which the projection would then not fill from the volume, project.wgsl).
// The oracle: in a furnace of 0.5 with one probe that holds nothing and one
// invalid tile holding 1,000, those two hold nothing and every other probe
// exactly 0.5. Then, the left half's hits and the right half's misses: the
// share of misses a probe reads is the tent's weight of the columns that
// miss, 0, a quarter, three quarters and 1 across the edge.
#[test]
fn empty_texels_give_and_take_nothing_and_misses_keep_their_share() {
    const EMPTY: usize = 3 * PROBES + 3;
    const INVALID: usize = 5 * PROBES + 5;
    let mut lattice = Lattice::flat(|_, _| [0.5, 0.5, 0.5, FAR]);
    for texel in 0..basis::TEXELS {
        lattice.set(EMPTY, texel, [0.; 4]);
        lattice.set(INVALID, texel, [1000., 1000., 1000., FAR]);
    }
    lattice.probes[INVALID].valid = false;
    let Some(holes) = filtered(&lattice) else {
        return;
    };
    expect("a furnace with holes", &lattice, &holes, |probe, _| {
        Some(if probe == EMPTY {
            NONE
        } else {
            [0.5, 0.5, 0.5, 0.]
        })
    });

    let lattice = Lattice::flat(|x, _| [1., 1., 1., if x < PROBES / 2 { FAR } else { SKY }]);
    let Some(shares) = filtered(&lattice) else {
        return;
    };
    expect("hits beside misses", &lattice, &shares, |probe, _| {
        let misses = match probe % PROBES {
            x if x + 1 < PROBES / 2 => 0.,
            x if x + 1 == PROBES / 2 => 0.25,
            x if x == PROBES / 2 => 0.75,
            _ => 1.,
        };
        Some([1., 1., 1., misses])
    });
}
