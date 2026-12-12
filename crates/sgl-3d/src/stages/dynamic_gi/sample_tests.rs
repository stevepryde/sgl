//! The dynamic GI sample (`dynamic_gi_irradiance`) over probes written by
//! hand, where no frame decides what they hold: a receiver on a lattice
//! plane, on a lattice line or at a lattice point, and one in the fade past
//! a face of the volume, low or high, takes the other probes of its cell
//! when those nearest it light nothing, yet a probe that lights keeps the
//! receivers on its plane; a probe at the receiver's own position weighs as
//! one in its tangent plane, and one at its visibility point is seen.
//!
//! Every probe sees eight spacings in every direction, so none is occluded,
//! and holds one light in every direction. Where the probes that weigh hold
//! the same light the sample is that light, whatever their weights.
use crate::content::dynamic_gi::{DYNAMIC_GI_MAX_CASCADES, DynamicGiVolume};
use crate::scene::dynamic_gi::ProbePlacement;
use crate::shading::{self, dynamic_gi as layout, uniforms};
use crate::test_support;
use glam::Vec3;
use wgpu::util::DeviceExt;

/// A lattice of three probes an axis, apart by a different spacing on each,
/// so an axis taken for another shows.
const PROBES: [u32; 3] = [3; 3];
const ORIGIN: Vec3 = Vec3::new(-3., -1., 5.);
const SPACING: Vec3 = Vec3::new(2., 1., 4.);

/// What one probe holds.
#[derive(Clone, Copy)]
pub(super) struct Probe {
    /// Its irradiance / PI, in every direction and channel.
    pub light: f32,
    /// Its sky visibility, in every direction.
    pub sky: f32,
    /// The receivers it lights (dynamic_gi.wgsl's data region).
    pub class: Class,
    /// Its relocated offset, in half spacings.
    pub offset: [f32; 3],
    /// The depth in every direction, in the cascade's depth unit.
    pub depth: f32,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Class {
    /// Not yet blended, or inactive: it lights nothing.
    Unlit,
    /// No surface in its cell: it lights moving receivers alone.
    Dormant,
    /// A fresh probe seeds light but has not been classified yet.
    Provisional,
    /// A classified probe part-way through its first observations.
    HalfReady,
    Active,
}

/// One cascade of a hand-written stack: where it lies, and what its probe
/// at each lattice coordinate holds.
pub(super) struct Cascade<'a> {
    pub placement: ProbePlacement,
    pub probe: &'a dyn Fn([u32; 3]) -> Probe,
}

/// A light no sample may show: an unlit probe's.
pub(super) const UNLIT: Probe = Probe {
    light: 64.,
    sky: 0.,
    class: Class::Unlit,
    offset: [0.; 3],
    depth: 8.,
};

pub(super) fn lit(light: f32, sky: f32) -> Probe {
    Probe {
        light,
        sky,
        class: Class::Active,
        offset: [0.; 3],
        depth: 8.,
    }
}

/// The probe texture of `cascades`, a layer to each as large as the
/// largest's, each laid out as dynamic_gi.wgsl's head states it: a probe's
/// texels are at its lattice coordinate plus its cascade's scroll, wrapping.
fn probe_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cascades: &[Cascade<'_>],
) -> wgpu::TextureView {
    let sizes = cascades
        .iter()
        .map(|cascade| layout::texture_size(cascade.placement.volume.probes));
    let [width, height] = sizes
        .reduce(|size, other| [size[0].max(other[0]), size[1].max(other[1])])
        .expect("a cascade")
        .map(|side| side as u32);
    let layer = (width * height) as usize;
    let mut texels = vec![[0u16; 4]; layer * cascades.len()];
    for (cascade, layer) in cascades.iter().zip(texels.chunks_exact_mut(layer)) {
        let [nx, ny, nz] = cascade.placement.volume.probes;
        let scroll = cascade.placement.scroll;
        let mut put = |x: u32, y: u32, texel: [f32; 4]| {
            layer[(y * width + x) as usize] = texel.map(test_support::to_half);
        };
        for lattice_z in 0..nz {
            for lattice_y in 0..ny {
                for lattice_x in 0..nx {
                    let Probe {
                        light,
                        sky,
                        class,
                        offset,
                        depth,
                    } = (cascade.probe)([lattice_x, lattice_y, lattice_z]);
                    let x = (lattice_x + scroll[0]) % nx;
                    let y = (lattice_y + scroll[1]) % ny;
                    let z = (lattice_z + scroll[2]) % nz;
                    for v in 0..18 {
                        for u in 0..18 {
                            put(
                                (x + y * nx) * 18 + u,
                                z * 18 + v,
                                [depth, depth * depth, 0., 1.],
                            );
                        }
                    }
                    let column = ((z % 2) * nx * ny + x + y * nx) * 8;
                    let row = 18 * nz + (z / 2) * 8;
                    for v in 0..8 {
                        for u in 0..8 {
                            put(column + u, row + v, [light, light, light, sky]);
                        }
                    }
                    let lights = match class {
                        Class::Unlit => 0.,
                        Class::Dormant => 0.5,
                        Class::Provisional => 0.75,
                        Class::HalfReady => 0.875,
                        Class::Active => 1.,
                    };
                    put(
                        (z % 18) * nx * ny + x + y * nx,
                        18 * nz + 8 * nz.div_ceil(2) + z / 18,
                        [offset[0], offset[1], offset[2], lights],
                    );
                }
            }
        }
    }
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("hand-written dynamic GI probes"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: cascades.len() as u32,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: layout::FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        )
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
}

/// A receiver: where it lies, its normal, the direction toward its viewer,
/// whether it is on a moving instance, and whether it is a probe ray's hit.
#[derive(Clone, Copy)]
pub(super) struct Receiver {
    pub position: Vec3,
    pub normal: Vec3,
    pub view: Vec3,
    pub moving: bool,
    pub probe_hit: bool,
}

/// A static receiver at lattice coordinate `cells` (in spacings from the
/// volume's first probe), seen along its normal.
fn at(cells: [f32; 3], normal: Vec3) -> Receiver {
    Receiver {
        position: ORIGIN + Vec3::from(cells) * SPACING,
        normal,
        view: normal,
        moving: false,
        probe_hit: false,
    }
}

/// What the cascades give a receiver.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    pub light: f32,
    pub sky: f32,
    pub share: f32,
}

/// `dynamic_gi_irradiance` at each of `receivers`, over the one unscrolled
/// volume whose probes `probe` gives.
fn sample(probe: impl Fn([u32; 3]) -> Probe, receivers: &[Receiver]) -> Option<Vec<Sample>> {
    let placement = ProbePlacement {
        volume: DynamicGiVolume {
            origin: ORIGIN,
            spacing: SPACING,
            probes: PROBES,
        },
        scroll: [0; 3],
        fade: Vec3::ZERO,
    };
    sample_stack(
        &[Cascade {
            placement,
            probe: &probe,
        }],
        receivers,
    )
}

/// `dynamic_gi_irradiance` at each of `receivers`, over `cascades`, the
/// finest first.
pub(super) fn sample_stack(
    cascades: &[Cascade<'_>],
    receivers: &[Receiver],
) -> Option<Vec<Sample>> {
    let (device, queue) = test_support::device()?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dynamic GI sample"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"{library}
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var dynamic_gi_probes:texture_2d_array<f32>;
@group(0) @binding(2) var linear_sampler:sampler;
struct Query {{ position:vec4<f32>, geometry_normal:vec4<f32>, normal:vec4<f32>, view:vec4<f32>, answer:vec4<f32> }}
@group(0) @binding(3) var<storage,read_write> queries:array<Query>;
@compute @workgroup_size(1) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {{
 let query=queries[id.x];
 let light=dynamic_gi_irradiance(query.position.xyz,query.geometry_normal.xyz,query.normal.xyz,query.view.xyz,0.,query.normal.w>0.,query.position.w>0.);
 queries[id.x].answer=vec4(light.light.g,light.sky_visibility,light.share,0.);
}}
"#,
                library = shading::compose(&[&shading::UNIFORMS, &shading::DYNAMIC_GI_SAMPLE]),
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dynamic GI sample"),
        layout: None,
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut packed = [bytemuck::Zeroable::zeroed(); DYNAMIC_GI_MAX_CASCADES];
    for (packed, cascade) in packed.iter_mut().zip(cascades) {
        *packed = cascade.placement.uniform();
    }
    let frame = uniforms::FrameUniform {
        flags: uniforms::FRAME_DYNAMIC_GI,
        dynamic_gi_cascades: packed,
        dynamic_gi_cascade_count: cascades.len() as u32,
        ..bytemuck::Zeroable::zeroed()
    };
    let frame = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&frame),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let probes = probe_texture(&device, &queue, cascades);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let words: Vec<f32> = receivers
        .iter()
        .flat_map(|receiver| {
            [
                receiver
                    .position
                    .extend(f32::from(u8::from(receiver.moving)))
                    .to_array(),
                receiver.normal.extend(0.).to_array(),
                receiver
                    .normal
                    .extend(f32::from(u8::from(receiver.probe_hit)))
                    .to_array(),
                receiver.view.extend(0.).to_array(),
                [0.; 4],
            ]
        })
        .flatten()
        .collect();
    let queries = crate::scene::buffer(
        &device,
        "dynamic GI sample queries",
        bytemuck::cast_slice(&words),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&probes),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: queries.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(receivers.len() as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let words = test_support::read_words(&device, &queue, &queries);
    Some(
        words
            .chunks_exact(20)
            .map(|query| Sample {
                light: f32::from_bits(query[16]),
                sky: f32::from_bits(query[17]),
                share: f32::from_bits(query[18]),
            })
            .collect(),
    )
}

/// Normals along and against each axis, and one off them all.
pub(super) fn normals() -> [Vec3; 7] {
    [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1., 2., -3.).normalize(),
    ]
}

/// The light and sky visibility every probe that lights holds in the
/// fixtures below whose probes all hold the same.
const LIGHT: f32 = 0.5;
const SKY: f32 = 0.25;

/// Asserts that each of `samples` is `LIGHT` and `SKY` at `share`.
fn assert_lit(samples: &[Sample], receivers: &[Receiver], shares: &[f32], what: &str) {
    for ((sample, receiver), &share) in samples.iter().zip(receivers).zip(shares) {
        let cells = (receiver.position - ORIGIN) / SPACING;
        assert!(
            (sample.light - LIGHT).abs() <= 1e-5
                && (sample.sky - SKY).abs() <= 1e-5
                && (sample.share - share).abs() <= 1e-5,
            "{what}: the receiver at lattice coordinate {cells} facing {} took {sample:?}, \
             not light {LIGHT} and sky {SKY} at share {share}",
            receiver.normal
        );
    }
}

/// A receiver whose alpha is exactly 0 on an axis gives the probes one step
/// along it no trilinear weight. Where its own probes light nothing those
/// are the only probes of its cell that light, and it takes their light at
/// the volume's whole share, as a receiver any distance into the cell does:
/// not its fallback.
#[test]
fn a_receiver_on_a_lattice_plane_takes_its_cells_other_probes_when_its_own_light_nothing() {
    // On the plane x = 1 between its probes, on the lattice lines through
    // it, and at its lattice points, the probes themselves.
    let receivers: Vec<Receiver> = [
        [1., 0.5, 0.5],
        [1., 1.25, 0.75],
        [1., 1., 0.5],
        [1., 0.5, 1.],
        [1., 1., 1.],
        [1., 0., 0.],
    ]
    .into_iter()
    .flat_map(|cells| normals().map(|normal| at(cells, normal)))
    .collect();
    let shares = vec![1.; receivers.len()];
    for class in [Class::Unlit, Class::Dormant] {
        let Some(samples) = sample(
            |[x, _, _]| {
                if x == 1 {
                    Probe { class, ..UNLIT }
                } else {
                    lit(LIGHT, SKY)
                }
            },
            &receivers,
        ) else {
            return;
        };
        assert_lit(
            &samples,
            &receivers,
            &shares,
            "the probes of the plane x = 1 light no static receiver",
        );
    }
}

/// The trilinear floor is RTXGI's 0.001 on an axis, and the other weights
/// of two probes that see the receiver differ by at most 6 times (the wrap
/// weight's 0.2 to 1.2), so the probes one step off a receiver's plane give
/// it at most 0.006 of its light: under a hundredth.
#[test]
fn a_probe_that_lights_keeps_the_receivers_on_its_plane() {
    let receivers: Vec<Receiver> = [[1., 0.5, 0.5], [1., 1.25, 0.75], [1., 1., 1.]]
        .into_iter()
        .flat_map(|cells| normals().map(|normal| at(cells, normal)))
        .collect();
    let Some(samples) = sample(
        |[x, _, _]| lit(if x == 1 { 1. } else { 0. }, SKY),
        &receivers,
    ) else {
        return;
    };
    for (sample, receiver) in samples.iter().zip(&receivers) {
        assert!(
            sample.light >= 0.99 && sample.light <= 1. + 1e-5 && sample.share == 1.,
            "the receiver at {} facing {} took {sample:?} on a plane of probes that hold 1 \
             between planes that hold 0",
            receiver.position,
            receiver.normal
        );
    }
}

/// The volume's share fades over the one spacing past each face
/// (volume_share.wgsl): linearly, and by the product where a receiver is
/// past two. Past a face whose probes light nothing, low or high, a
/// receiver takes the next plane's light at that share, as it does a step
/// inside the face: no seam at the face, and neither face unlike the other.
#[test]
fn a_receiver_past_a_face_takes_its_cells_other_probes_when_the_faces_light_nothing() {
    for (face, sign) in [(0, 1.), (2, -1.)] {
        // Steps past the face on x: on it, and a quarter, a half and
        // nearly a whole step out; then a corner, half a step past the low
        // face on y too.
        let face_cell = face as f32;
        let places = [
            ([face_cell, 0.5, 0.5], 1.),
            ([face_cell - sign * 0.25, 0.5, 1.5], 0.75),
            ([face_cell - sign * 0.5, 1.25, 0.75], 0.5),
            ([face_cell - sign * 0.875, 1., 1.], 0.125),
            ([face_cell - sign * 0.5, -0.5, 0.5], 0.25),
        ];
        let receivers: Vec<Receiver> = places
            .iter()
            .flat_map(|&(cells, _)| normals().map(|normal| at(cells, normal)))
            .collect();
        let shares: Vec<f32> = places.iter().flat_map(|&(_, share)| [share; 7]).collect();
        let Some(samples) = sample(
            |[x, _, _]| if x == face { UNLIT } else { lit(LIGHT, SKY) },
            &receivers,
        ) else {
            return;
        };
        assert_lit(
            &samples,
            &receivers,
            &shares,
            &format!("the probes of the face x = {face} light nothing"),
        );
    }
}

/// One volume, the last of its stack, samples as the single volume did
/// before a scene held cascades: its fade, which only a cascade a coarser
/// one follows takes, plays no part; its probes are found where its scroll
/// stores them; and taking its share of the whole and dividing by what was
/// taken leaves the light and sky visibility every probe holds, and the
/// volume's share by where the receiver lies, within two units in the last
/// place. The receivers are those past a face whose probes light nothing,
/// and within the volume.
#[test]
fn one_cascade_samples_as_the_single_volume_did() {
    let placement = ProbePlacement {
        volume: DynamicGiVolume {
            origin: ORIGIN,
            spacing: SPACING,
            probes: PROBES,
        },
        scroll: [2, 1, 2],
        fade: Vec3::new(0.25, -0.5, 0.375),
    };
    for (face, sign) in [(0, 1.), (2, -1.)] {
        let face_cell = face as f32;
        let places = [
            ([1.5, 0.5, 0.5], 1.),
            ([face_cell, 0.5, 0.5], 1.),
            ([face_cell - sign * 0.25, 0.5, 1.5], 0.75),
            ([face_cell - sign * 0.5, 1.25, 0.75], 0.5),
            ([face_cell - sign * 0.875, 1., 1.], 0.125),
            ([face_cell - sign * 0.5, -0.5, 0.5], 0.25),
        ];
        let receivers: Vec<Receiver> = places
            .iter()
            .flat_map(|&(cells, _)| normals().map(|normal| at(cells, normal)))
            .collect();
        let shares = places.iter().flat_map(|&(_, share)| [share; 7]);
        let Some(samples) = sample_stack(
            &[Cascade {
                placement,
                probe: &|[x, _, _]| if x == face { UNLIT } else { lit(LIGHT, SKY) },
            }],
            &receivers,
        ) else {
            return;
        };
        let ulps = |sample: f32, expected: f32| sample.to_bits().abs_diff(expected.to_bits());
        for ((sample, receiver), share) in samples.iter().zip(&receivers).zip(shares) {
            assert!(
                ulps(sample.light, LIGHT) <= 2
                    && ulps(sample.sky, SKY) <= 2
                    && ulps(sample.share, share) <= 2,
                "the receiver at {} facing {} took {sample:?}, not light {LIGHT} and sky {SKY} \
                 at share {share}",
                receiver.position,
                receiver.normal
            );
        }
    }
}

/// The two probes of the cell about (1.5, 1.5, 1.5) that light: one moved
/// from (1, 1, 1) by `offset` half spacings, holding 1, and the one at
/// (2, 2, 2), holding 0, so the sample is the first's share of the weight.
fn two_probes(offset: [f32; 3]) -> impl Fn([u32; 3]) -> Probe {
    move |coord| match coord {
        [1, 1, 1] => Probe {
            offset,
            ..lit(1., SKY)
        },
        [2, 2, 2] => lit(0., SKY),
        _ => UNLIT,
    }
}

/// A probe at the receiver's own position has no direction from it, so the
/// backface test's cosine is 0, a probe's in the receiver's tangent plane:
/// the receiver takes the same light with the probe on it as with the probe
/// moved off it along a tangent, which changes no other weight (the
/// trilinear weights are from the rest positions, and nothing is occluded).
#[test]
fn a_probe_at_the_receiver_weighs_as_one_in_its_tangent_plane() {
    // The probe moved half a spacing on every axis lies at lattice
    // coordinate (1.5, 1.5, 1.5), where the receiver is; moved a quarter of
    // a spacing on x alone it lies half a metre from it along -X.
    let receivers: Vec<Receiver> = [Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z]
        .map(|normal| at([1.5; 3], normal))
        .to_vec();
    let Some(on) = sample(two_probes([1.; 3]), &receivers) else {
        return;
    };
    let Some(beside) = sample(two_probes([0.5, 1., 1.]), &receivers) else {
        return;
    };
    for ((on, beside), receiver) in on.iter().zip(&beside).zip(&receivers) {
        assert!(
            on.share == 1. && beside.share == 1.,
            "facing {}: {on:?}, {beside:?}",
            receiver.normal
        );
        if receiver.normal.y > 0. || receiver.normal.z > 0. {
            assert!(
                beside.light > 0.05 && beside.light < 0.95,
                "facing {}: both probes lie on or before the tangent plane, yet the receiver took {beside:?}",
                receiver.normal
            );
        } else {
            assert!(
                beside.light > 0.999,
                "facing {}: the probe behind the tangent plane still weighed in {beside:?}",
                receiver.normal
            );
        }
        assert!(
            (on.light - beside.light).abs() <= 1e-5 && (on.sky - SKY).abs() <= 1e-5,
            "facing {}: the receiver took {on:?} with the probe on it and {beside:?} with the \
             probe beside it in its tangent plane",
            receiver.normal
        );
    }
}

/// The visibility test is taken from the receiver's position moved by the
/// self-shadow bias, 0.75 of the least spacing times 0.3 toward a viewer
/// along the normal. A probe exactly there is no distance from that point,
/// so no depth is nearer than it and it is seen: where it is the only probe
/// that lights, the receiver takes its light at the volume's whole share.
/// (Metal gives this without the sample's guard, sampling the depth map in
/// a direction that is not one; the guard is for a backend whose normalize
/// of no length gives NaN, and this holds a zero distance to "seen".)
#[test]
fn a_probe_at_the_receivers_visibility_point_is_seen() {
    // The probe at (1, 1, 1) lies at height 0, so a receiver this far
    // below it has it at its visibility point, exactly: the product is
    // exact in f32.
    let bias = 0.75 * 0.3;
    let receivers = [Receiver {
        position: ORIGIN + SPACING - Vec3::Y * bias,
        normal: Vec3::Y,
        view: Vec3::Y,
        moving: false,
        probe_hit: false,
    }];
    let Some(samples) = sample(
        |coord| {
            if coord == [1; 3] {
                lit(LIGHT, SKY)
            } else {
                UNLIT
            }
        },
        &receivers,
    ) else {
        return;
    };
    assert_lit(
        &samples,
        &receivers,
        &[1.],
        "the one probe that lights is at the visibility point",
    );
}

#[test]
fn translating_a_room_does_not_move_receivers_into_the_next_cell() {
    let probe = |coord: [u32; 3]| {
        if coord[1] == 0 {
            lit(LIGHT, SKY)
        } else {
            UNLIT
        }
    };
    for shift in [Vec3::ZERO, Vec3::X * 65536., Vec3::Y * 65536.] {
        let cascade = Cascade {
            placement: ProbePlacement {
                volume: DynamicGiVolume {
                    origin: ORIGIN + shift,
                    spacing: SPACING,
                    probes: PROBES,
                },
                scroll: [0; 3],
                fade: Vec3::ZERO,
            },
            probe: &probe,
        };
        let mut receiver = at([0.5, 0.75, 0.5], Vec3::Y);
        receiver.position += shift;
        let Some(samples) = sample_stack(&[cascade], &[receiver]) else {
            return;
        };
        assert_lit(
            &samples,
            &[receiver],
            &[1.],
            "only the lower plane lights the room",
        );
    }
}

/// A static wall, ceiling, or 2-axis/3-axis room corner sitting on an interior
/// probe lattice plane (`k = 1` facing `+Z`, or `k = 2` facing `-Z`) with only
/// dormant/unlit void probes behind it and unlit probes on the wall plane itself
/// must deterministically step into its interior cell across floating-point
/// depth-reconstruction jitter (`±1e-6` cells) and even under a 75° tilted
/// normal map / bent normal (so deferred and inline GI never crawl with
/// `(0, 0, 0)` dropouts as the camera pans).
#[test]
fn a_wall_on_an_interior_lattice_plane_with_void_behind_it_takes_its_interior_cell_across_float_jitter()
 {
    let (device, queue) = match test_support::device() {
        Some(gpu) => gpu,
        None => return,
    };
    let placement = ProbePlacement {
        volume: DynamicGiVolume {
            origin: ORIGIN,
            spacing: SPACING,
            probes: PROBES,
        },
        scroll: [0; 3],
        fade: Vec3::ZERO,
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dynamic GI plane tie-break"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"{library}
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var dynamic_gi_probes:texture_2d_array<f32>;
@group(0) @binding(2) var linear_sampler:sampler;
struct Query {{ position:vec4<f32>, geometry_normal:vec4<f32>, normal:vec4<f32>, view:vec4<f32>, answer:vec4<f32> }}
@group(0) @binding(3) var<storage,read_write> queries:array<Query>;
@compute @workgroup_size(1) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {{
 let query=queries[id.x];
 let light=dynamic_gi_irradiance(query.position.xyz,query.geometry_normal.xyz,query.normal.xyz,query.view.xyz,0.,false,false);
 queries[id.x].answer=vec4(light.light.g,light.sky_visibility,light.share,0.);
}}
"#,
                library = shading::compose(&[&shading::UNIFORMS, &shading::DYNAMIC_GI_SAMPLE]),
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dynamic GI plane tie-break"),
        layout: None,
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut packed = [bytemuck::Zeroable::zeroed(); DYNAMIC_GI_MAX_CASCADES];
    packed[0] = placement.uniform();
    let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&uniforms::FrameUniform {
            flags: uniforms::FRAME_DYNAMIC_GI,
            dynamic_gi_cascades: packed,
            dynamic_gi_cascade_count: 1,
            ..bytemuck::Zeroable::zeroed()
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let run = |probe_fn: &dyn Fn([u32; 3]) -> Probe,
               cases: &[(&str, [f32; 3], Vec3, Vec3, Vec3)]| {
        let probes = probe_texture(
            &device,
            &queue,
            &[Cascade {
                placement,
                probe: probe_fn,
            }],
        );
        let words: Vec<f32> = cases
            .iter()
            .flat_map(|&(_, cells, geom_n, shade_n, view)| {
                let pos = ORIGIN + Vec3::from(cells) * SPACING;
                [
                    pos.extend(0.).to_array(),
                    geom_n.normalize().extend(0.).to_array(),
                    shade_n.normalize().extend(0.).to_array(),
                    view.normalize().extend(0.).to_array(),
                    [0.; 4],
                ]
            })
            .flatten()
            .collect();
        let queries = crate::scene::buffer(
            &device,
            "plane tie-break queries",
            bytemuck::cast_slice(&words),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&probes),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: queries.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cases.len() as u32, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let out = test_support::read_words(&device, &queue, &queries);
        for (&(label, cells, _, _, _), chunk) in cases.iter().zip(out.as_chunks::<20>().0) {
            let light = f32::from_bits(chunk[16]);
            let sky = f32::from_bits(chunk[17]);
            let share = f32::from_bits(chunk[18]);
            assert!(
                (light - LIGHT).abs() <= 1e-5
                    && (sky - SKY).abs() <= 1e-5
                    && (share - 1.).abs() <= 1e-5,
                "{label} at cells {cells:?}: expected ({LIGHT}, {SKY}, 1.0), got ({light}, {sky}, {share})"
            );
        }
    };

    // Case 1: +Z wall on plane z = 1; void behind (z = 0 dormant), wall plane (z = 1) unlit,
    // interior room slab (z = 2) active lit. Also tests a 3-axis room corner at (1, 2, 1)
    // and a 75°-tilted normal map / bent normal pointing almost parallel to the wall.
    let tilted_pos_z = Vec3::new(0.9659, 0.0, 0.2588); // 75 deg off +Z
    let dormant = Probe {
        class: Class::Dormant,
        ..lit(0.0, 0.0)
    };
    run(
        &|coord| {
            if coord[2] == 2 && coord[0] >= 1 && coord[1] <= 2 {
                lit(LIGHT, SKY)
            } else if coord[2] == 0 {
                dormant
            } else {
                UNLIT
            }
        },
        &[
            (
                "+Z wall -1e-6",
                [1.5, 1.5, 1.0 - 1e-6],
                Vec3::Z,
                Vec3::Z,
                Vec3::Z,
            ),
            ("+Z wall exact", [1.5, 1.5, 1.0], Vec3::Z, Vec3::Z, Vec3::Z),
            (
                "+Z wall +1e-6",
                [1.5, 1.5, 1.0 + 1e-6],
                Vec3::Z,
                Vec3::Z,
                Vec3::Z,
            ),
            (
                "+Z wall 75deg bent/mapped normal",
                [1.5, 1.5, 1.0 - 1e-6],
                Vec3::Z,
                tilted_pos_z,
                Vec3::new(0.5, -0.3, 0.8),
            ),
            (
                "+Z 3-axis corner seam",
                [1.0 - 1e-6, 2.0 + 1e-6, 1.0 - 1e-6],
                Vec3::Z,
                Vec3::Z,
                Vec3::new(0.5, -0.5, 0.7),
            ),
        ],
    );

    // Case 2: -Z wall on plane z = 2; void behind (z = 3 dormant), wall plane (z = 2) unlit,
    // interior room slab (z = 1) active lit. Even with exact z = 2.0 (zero float jitter),
    // raw `floor(2.0) == 2` previously fell into the void cell [2, 3] and went pitch black!
    let tilted_neg_z = Vec3::new(0.9659, 0.0, -0.2588);
    run(
        &|coord| {
            if coord[2] == 1 {
                lit(LIGHT, SKY)
            } else if coord[2] == 3 {
                dormant
            } else {
                UNLIT
            }
        },
        &[
            (
                "-Z wall -1e-6",
                [1.5, 1.5, 2.0 - 1e-6],
                Vec3::NEG_Z,
                Vec3::NEG_Z,
                Vec3::NEG_Z,
            ),
            (
                "-Z wall exact",
                [1.5, 1.5, 2.0],
                Vec3::NEG_Z,
                Vec3::NEG_Z,
                Vec3::NEG_Z,
            ),
            (
                "-Z wall +1e-6",
                [1.5, 1.5, 2.0 + 1e-6],
                Vec3::NEG_Z,
                Vec3::NEG_Z,
                Vec3::NEG_Z,
            ),
            (
                "-Z wall 75deg bent/mapped normal",
                [1.5, 1.5, 2.0 + 1e-6],
                Vec3::NEG_Z,
                tilted_neg_z,
                Vec3::new(-0.4, 0.2, -0.9),
            ),
        ],
    );
}

/// On an exact lattice plane (`cells.y = 1.0`, facing `-Y`), interior room
/// probes at `y = 0` carry `DDGI_TRILINEAR_FLOOR = 0.001`. Evaluating
/// `front_raw / total_raw` before trilinear weighting (`D-197`) keeps
/// `front_open == 1` so probes on `y = 1` that relocated behind the ceiling
/// (`+0.4` half-spacings = `+0.2` spacings) are suppressed even with open
/// depth moments, while still preserving behind-plane probes whole when the
/// front-side `y = 0` probes are Chebyshev-occluded behind a wall (`D-186`).
#[test]
fn lattice_plane_suppresses_behind_plane_probes_when_front_side_is_open_and_keeps_them_when_occluded()
 {
    let view = Vec3::new(0.6, -0.5, 0.6).normalize();
    let receivers: Vec<Receiver> = [[1.5, 1.0, 1.5], [1.0, 1.0, 1.0]]
        .into_iter()
        .map(|cells| Receiver {
            position: ORIGIN + Vec3::from(cells) * SPACING,
            normal: Vec3::NEG_Y,
            view,
            moving: false,
            probe_hit: false,
        })
        .collect();

    // Case 1: open interior y = 0 probes hold (LIGHT, SKY); y = 1 probes
    // relocated behind the ceiling (+0.4 half-spacings = +0.2 spacings) hold
    // (0, 0) with open depth. Pre-trilinear front_open must suppress y = 1.
    let Some(open_samples) = sample(
        |[_, y, _]| {
            if y == 1 {
                Probe {
                    offset: [0., 0.4, 0.],
                    ..lit(0., 0.)
                }
            } else {
                lit(LIGHT, SKY)
            }
        },
        &receivers,
    ) else {
        return;
    };
    for (sample, receiver) in open_samples.iter().zip(&receivers) {
        assert!(
            (sample.light - LIGHT).abs() <= 0.05 * LIGHT
                && (sample.sky - SKY).abs() <= 0.05 * SKY
                && (sample.share - 1.).abs() <= 1e-5,
            "open interior y = 0 at {}: expected ({LIGHT}, {SKY}, 1.0) within 5%, got {sample:?}",
            receiver.position
        );
    }

    // Case 2 (D-186): y = 0 probes are Chebyshev-occluded behind a wall
    // (depth = 0.05), so behind-plane y = 1 probes must stay preserved whole.
    const BEHIND_LIGHT: f32 = 0.8;
    const BEHIND_SKY: f32 = 0.6;
    let Some(occluded_samples) = sample(
        |[_, y, _]| {
            if y == 1 {
                Probe {
                    offset: [0., 0.4, 0.],
                    ..lit(BEHIND_LIGHT, BEHIND_SKY)
                }
            } else {
                Probe {
                    depth: 0.05,
                    ..lit(LIGHT, SKY)
                }
            }
        },
        &receivers,
    ) else {
        return;
    };
    for (sample, receiver) in occluded_samples.iter().zip(&receivers) {
        assert!(
            (sample.light - BEHIND_LIGHT).abs() <= 0.01 * BEHIND_LIGHT
                && (sample.sky - BEHIND_SKY).abs() <= 0.01 * BEHIND_SKY
                && (sample.share - 1.).abs() <= 1e-5,
            "occluded y = 0 at {}: expected behind-plane ({BEHIND_LIGHT}, {BEHIND_SKY}, 1.0), got {sample:?}",
            receiver.position
        );
    }
}
