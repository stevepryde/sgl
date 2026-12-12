//! The ray allocation's passes (allocate.wgsl) on probes the test lays out:
//! which probes trace in each frame, with how many rays, against the frame's
//! budget. The probes' states and inconsistencies are set directly, so the
//! frames' requests are known from the spec's distance periods and rays
//! (the architecture's Dynamic diffuse GI): every frame within a spacing of
//! the camera, every eighth at 128 spacings, with an eighth of the tier's
//! most rays there.
use super::DynamicGi;
use super::buffers::{
    Allocation, CLAIM_THREADS, Convergence, STRIDES, VolumeUniform, allocation_bytes, budget,
    dispatch,
};
use super::frame::frustum;
use super::pipelines::{ALLOCATE, Pipelines, TRACE};
use crate::shading::dynamic_gi as layout;
use crate::{DynamicGiVolume, test_support};
use glam::{Mat4, Vec3};

const MOST_RAYS: u32 = layout::MOST_RAYS;

/// A blended probe at rest, active and with a surface in its cell, as
/// `ddgi_pack_probe` packs it: no offset, blended, no back faces, surfaced.
fn surfaced_probe() -> [u32; 4] {
    [
        0,
        (layout::VISIBILITY_WARMUP + 1) << 16,
        0,
        (1 << 24) | (4 << 13),
    ]
}

/// One frame's allocation: the rays each probe traces beside its fixed
/// rays, by its index, and every ray the frame traces.
struct Frame {
    rays: Vec<u32>,
    traced: u32,
}

/// Runs the allocation for `frames` frames of `placement`'s probes, every
/// one blended, active and surfaced, the most inconsistent texel of probe
/// `index` at `inconsistency(index)`, seen from `eye` looking along -Z at
/// High, with what they follow changing so the volume never pauses.
fn allocate(
    placement: DynamicGiVolume,
    eye: Vec3,
    inconsistency: impl Fn(usize) -> f32,
    frames: u32,
) -> Option<Vec<Frame>> {
    allocate_from(placement, eye, inconsistency, surfaced_probe(), frames)
}

/// `allocate`, with every probe in `state` (`ddgi_pack_probe`'s words).
fn allocate_from(
    placement: DynamicGiVolume,
    eye: Vec3,
    inconsistency: impl Fn(usize) -> f32,
    state: [u32; 4],
    frames: u32,
) -> Option<Vec<Frame>> {
    allocate_turns(
        placement,
        |_| eye,
        inconsistency,
        |_| state,
        frames,
        (MOST_RAYS, budget(MOST_RAYS)),
        |_| {},
    )
}

fn allocate_turns(
    placement: DynamicGiVolume,
    eye: impl Fn(u32) -> Vec3,
    inconsistency: impl Fn(usize) -> f32,
    state: impl Fn(usize) -> [u32; 4],
    frames: u32,
    (max_rays, ray_budget): (u32, u32),
    configure: impl Fn(&mut VolumeUniform),
) -> Option<Vec<Frame>> {
    let (device, queue) = test_support::device()?;
    let stage = DynamicGi::new(&device);
    let pipelines =
        Pipelines::new(&crate::view::compile::Creator::now(&device), &stage.layouts).now();
    let count = placement.probes.iter().product::<u32>();
    let storage = |label, contents: &[u8]| {
        crate::scene::buffer(
            &device,
            label,
            contents,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )
    };
    let texels = (layout::COLOR_RESOLUTION * layout::COLOR_RESOLUTION) as usize;
    let mut variance = vec![0u32; count as usize * texels * layout::VARIANCE_WORDS];
    for probe in 0..count as usize {
        for texel in 0..texels {
            variance[(probe * texels + texel) * layout::VARIANCE_WORDS + 5] =
                u32::from(test_support::to_half(inconsistency(probe)));
        }
    }
    let variance = storage("variance", bytemuck::cast_slice(&variance));
    let states: Vec<_> = (0..count as usize).map(state).collect();
    let states = storage("probe states", bytemuck::cast_slice(&states));
    let ray_counts = storage("ray counts", &vec![0; count as usize * 4]);
    let traced_probes = storage("traced probes", &vec![0; count as usize * 8]);
    // One cascade: nothing carried.
    let ledger = storage("ledger", &[0; super::buffers::LEDGER_BYTES as usize]);
    let allocation = storage(
        "allocation",
        &vec![0; allocation_bytes(u64::from(count)) as usize],
    );
    let convergence = storage("convergence", &[0; std::mem::size_of::<Convergence>()]);
    let volume = crate::scene::buffer(
        &device,
        "volume",
        &[0; std::mem::size_of::<VolumeUniform>()],
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    // No instance moves: the count is 0.
    let moving_bounds = storage("moving bounds", &[0; 32]);
    let list = super::volume::texture(
        &device,
        "ray list",
        layout::ray_texture_size(u64::from(ray_budget)),
        wgpu::TextureFormat::Rg32Uint,
    );
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &stage.layouts.allocate,
        entries: &[
            entry(0, volume.as_entire_binding()),
            entry(1, variance.as_entire_binding()),
            entry(2, states.as_entire_binding()),
            entry(3, ray_counts.as_entire_binding()),
            entry(4, allocation.as_entire_binding()),
            entry(5, wgpu::BindingResource::TextureView(&list)),
            entry(6, traced_probes.as_entire_binding()),
            entry(7, moving_bounds.as_entire_binding()),
            entry(8, convergence.as_entire_binding()),
            entry(9, ledger.as_entire_binding()),
        ],
    });
    let projection = crate::perspective(2.5, 1., 0.1);
    let results = (0..frames)
        .map(|frame| {
            let eye = eye(frame);
            let view = Mat4::from_translation(-eye);
            let mut uniform = VolumeUniform {
                origin: placement.origin.to_array(),
                max_distance: 1.,
                spacing: placement.spacing.to_array(),
                max_rays,
                probes: placement.probes,
                probe_count: count,
                frustum: frustum(projection * view),
                eye: eye.to_array(),
                frame,
                budget: ray_budget,
                moving_count: 0,
                changed: 1,
                edit_frames: 0,
                scroll: [0; 3],
                cascade: 0,
                scrolled: [0; 3],
                geometry_frames: 0,
                edit_count: 0,
                padding_edit_count: 0,
                padding_edits: [0; 2],
                settled: [1; 4],
                sampling_origin: [0; 4],
                emitter_info: [0; 4],
                emitters: [[0; 4]; super::buffers::MOST_EMITTERS],
            };
            configure(&mut uniform);
            queue.write_buffer(&volume, 0, bytemuck::bytes_of(&uniform));
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&allocation, 0, None);
            encoder.clear_buffer(&convergence, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &group, &[]);
                pass.set_pipeline(&pipelines.rank);
                pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
                pass.set_pipeline(&pipelines.threshold);
                pass.dispatch_workgroups(1, 1, 1);
                let [x, y] = dispatch(count.div_ceil(CLAIM_THREADS));
                pass.set_pipeline(&pipelines.claim_sums);
                pass.dispatch_workgroups(x, y, 1);
                pass.set_pipeline(&pipelines.claim);
                pass.dispatch_workgroups(x, y, 1);
                pass.set_pipeline(&pipelines.list);
                pass.dispatch_workgroups(x, y, 1);
            }
            queue.submit([encoder.finish()]);
            Frame {
                rays: test_support::read_words(&device, &queue, &ray_counts),
                traced: test_support::read_words(&device, &queue, &allocation)
                    [std::mem::offset_of!(Allocation, rays) / 4],
            }
        })
        .collect();
    Some(results)
}

/// `probes` probes one metre apart about `centre`.
fn block(centre: Vec3, probes: [u32; 3]) -> DynamicGiVolume {
    let extent = Vec3::from_array(probes.map(|n| n as f32)) - 1.;
    DynamicGiVolume {
        origin: centre - extent * 0.5,
        spacing: Vec3::ONE,
        probes,
    }
}

// A High stack's second cascade, with 500 surfaced probes in a slab
// through a 3,200-cell volume. The camera moves two metres toward two
// warming neighbours within the same distance band. A per-box share
// used to cap one at 32 rays and reduce its zero-variance neighbour to
// four. Settled walls should now cost less without starving new light
// behind the camera, including a formerly buried probe beside a door.
#[test]
fn active_probes_use_their_turns_in_a_mostly_dormant_volume() {
    let volume = DynamicGiVolume {
        origin: Vec3::new(-10., -4., -10.),
        spacing: Vec3::ONE,
        probes: [20, 8, 20],
    };
    let centre = 10 * 20 * 8 + 4 * 20 + 10;
    // Another nearby surface stays behind the camera even at its
    // closest approach. A full grant here would crowd out visible work.
    let behind = 18 * 20 * 8 + 4 * 20 + 10;
    let Some(frames) = allocate_turns(
        volume,
        |f| Vec3::Z * (5. - f as f32 / 32.),
        |i| {
            if i == behind + 3 {
                1.
            } else if i.is_multiple_of(2) {
                0.
            } else {
                0.015625
            }
        },
        |i| {
            let mut state = surfaced_probe();
            if i == centre || i == centre + 1 {
                state[3] = (1 << 24) | (1 << 13); // Warming.
            } else if i == behind + 1 {
                state[3] |= 4 << 19; // Local light change.
            } else if i == behind + 2 {
                state[1] |= 512 << 20; // Half the rays hit back faces.
                state[3] = 2 << 29; // Local geometry change.
            } else if i != behind && i != behind + 3 && !(1440..1940).contains(&i) {
                state[3] = 4 << 13; // Dormant, already confirmed.
            }
            state
        },
        64,
        (256, 8192),
        |u| u.emitter_info[0] = 1,
    ) else {
        return;
    };
    let mut density = None;
    for probe in [centre, centre + 1] {
        let samples: Vec<_> = frames
            .iter()
            .map(|f| f.rays[probe])
            .filter(|&n| n > 0)
            .collect();
        assert!(samples.len() >= 2, "starved probe {probe}: {samples:?}");
        for &rays in &samples {
            assert!(rays >= 128, "probe {probe}: {samples:?}");
            assert_eq!(
                rays,
                *density.get_or_insert(rays),
                "probe {probe}: {samples:?}"
            );
        }
    }
    for probe in [centre + 2, behind] {
        assert!(frames.iter().any(|f| f.rays[probe] > 0));
        assert!(
            frames.iter().all(|f| f.rays[probe] <= 16),
            "settled {probe}"
        );
    }
    for probe in [behind + 1, behind + 2, behind + 3] {
        // At least 32 sphere rays and 8 emitter draws even on a wake.
        assert!(
            frames.iter().any(|f| f.rays[probe] >= 40),
            "starved {probe}"
        );
    }
    for frame in frames {
        assert!(frame.traced <= 8192, "{} rays", frame.traced);
    }
}

// Adding another cascade changes how many cells start, never which
// initial sample a cell takes. A new scroll plane has its own full
// distance grant, including when the cold seed would fit only 28 sphere
// rays after emitter draws.
#[test]
fn emitter_seeds_survive_tighter_budgets_and_partial_scrolls() {
    let volume = block(Vec3::new(0., 0., -5.), [8, 4, 8]);
    let run = |limit, scroll: bool| {
        allocate_turns(
            volume,
            |_| Vec3::ZERO,
            |_| 0.,
            |i| {
                if !scroll || i % 8 == 0 {
                    [0; 4]
                } else {
                    [0, 13 << 16, 0, 4 << 13]
                }
            },
            1,
            (128, limit),
            |u| {
                u.emitter_info[0] = 1;
                if scroll {
                    u.frame = 1;
                    u.scrolled[0] = 1;
                    u.scroll[0] = 1;
                }
            },
        )
    };
    let Some(full) = run(16384, false) else {
        return;
    };
    let tight = run(4096, false).unwrap();
    let partial = run(16384, true).unwrap();
    assert!(tight[0].rays.contains(&0));
    assert!(tight[0].rays.iter().any(|&n| n > 0));
    for (i, &rays) in full[0].rays.iter().enumerate() {
        assert!(rays >= 40, "cold cell {i}: {rays}");
        if tight[0].rays[i] > 0 {
            assert_eq!(tight[0].rays[i], rays, "stack changed seed {i}");
        }
        if i % 8 == 0 {
            assert!(partial[0].rays[i] > rays, "scroll cell {i}");
        }
    }
}

// 4,000 probes 125 to 136 spacings from the camera, all in its view, take
// their turns every eighth frame with at most an eighth of the most rays,
// 32 at High. Half are changing (their most inconsistent texel at 1), the
// other half settled. Their ordinary turns ask for about half of
// the frame's budget, but the changing half tracing every frame would ask
// for more than it holds. A changing probe's shortened turns take only what
// the others' turns leave, so every settled probe still takes its turn in
// every 8 frames, where shortened turns that counted toward the stride
// lengthened every period fourfold; the changing ones trace their eighth
// of the most rays, and take more turns than their distance gives them.
#[test]
fn shortened_turns_take_only_what_the_distance_turns_leave() {
    let changing = |index: usize| index.is_multiple_of(2);
    let Some(frames) = allocate(
        block(Vec3::new(0., 0., -130.), [40, 10, 10]),
        Vec3::ZERO,
        |index| if changing(index) { 1. } else { 0. },
        32,
    ) else {
        return;
    };
    let probes = frames[0].rays.len();
    for frame in &frames {
        assert!(frame.traced <= budget(MOST_RAYS), "{} rays", frame.traced);
        for (index, &rays) in frame.rays.iter().enumerate() {
            let expected = if changing(index) { MOST_RAYS / 8 } else { 16 };
            assert!(rays == 0 || rays == expected, "probe {index}: {rays}");
        }
    }
    for window in frames.chunks_exact(8) {
        for index in (0..probes).filter(|&index| !changing(index)) {
            assert!(
                window.iter().any(|frame| frame.rays[index] > 0),
                "settled probe {index} took no turn in 8 frames"
            );
        }
    }
    let turns: usize = frames
        .iter()
        .map(|frame| {
            (0..probes)
                .filter(|&index| changing(index) && frame.rays[index] > 0)
                .count()
        })
        .sum();
    let distance_turns = probes / 2 * frames.len() / 8;
    assert!(turns > distance_turns, "{turns} turns");
}

// 4,000 changing probes 8 to 25 spacings from the camera ask on their
// turns for several times the frame's budget. Every probe's period
// lengthens so their requests fit, and none starves: each traces within 64
// frames, where requests past the budget tracing nothing in dispatch order
// would leave the last probes dark, and no frame passes the budget.
#[test]
fn requests_past_the_budget_lengthen_every_period_and_starve_none() {
    let Some(frames) = allocate(
        block(Vec3::new(0., 0., -12.), [40, 10, 10]),
        Vec3::ZERO,
        |_| 1.,
        64,
    ) else {
        return;
    };
    for frame in &frames {
        assert!(frame.traced <= budget(MOST_RAYS), "{} rays", frame.traced);
    }
    let starved: Vec<usize> = (0..frames[0].rays.len())
        .filter(|&index| frames.iter().all(|frame| frame.rays[index] == 0))
        .collect();
    assert!(starved.is_empty(), "{} probes starved", starved.len());
}

// A probe takes one turn in every period of frames, its period lengthened
// by the frame's stride, and its turns under a stride are among its turns
// under every shorter one, so a stride that changes from frame to frame
// never skips its turns. (Phases that did not nest let probes miss every
// turn while the stride alternated between two values near the budget: on
// Hyperdrive at Low with the camera still, 2.2k rays a frame where their
// turns take 8.5k.) Checked over whole cycles of the longest stride
// for 256 probes and a spread of periods.
#[test]
fn a_probes_turns_under_a_stride_are_among_its_turns_under_every_shorter_one() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const PROBES: u32 = 256;
    const PERIODS: [u32; 6] = [1, 2, 3, 5, 8, 32];
    let frames = 32 << (STRIDES - 1);
    let source = format!(
        "{}
@group(1) @binding(0) var<storage,read_write> test_turns:array<u32>;
const TEST_PERIODS=array<u32,{}>({});
@compute @workgroup_size(64)
fn test_turn(@builtin(global_invocation_id) id:vec3<u32>) {{
 var strides=0u;
 for (var stride=0u;stride<DDGI_STRIDES;stride++) {{
  if ddgi_turn(id.z,TEST_PERIODS[id.y],stride,id.x) {{
   strides|=1u<<stride;
  }}
 }}
 test_turns[(id.z*{}u+id.y)*{frames}u+id.x]=strides;
}}",
        crate::shading::compose(&[&ALLOCATE]),
        PERIODS.len(),
        PERIODS.map(|period| format!("{period}u")).join(","),
        PERIODS.len(),
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dynamic GI turns"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dynamic GI turns"),
        layout: None,
        module: &module,
        entry_point: Some("test_turn"),
        compilation_options: Default::default(),
        cache: None,
    });
    let words = (PROBES * PERIODS.len() as u32 * frames) as usize;
    let turns = crate::scene::buffer(
        &device,
        "dynamic GI turns",
        &vec![0; words * 4],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: turns.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(1, &group, &[]);
        pass.dispatch_workgroups(frames / 64, PERIODS.len() as u32, PROBES);
    }
    queue.submit([encoder.finish()]);
    let turns = test_support::read_words(&device, &queue, &turns);
    for probe in 0..PROBES as usize {
        for (index, period) in PERIODS.into_iter().enumerate() {
            let at = (probe * PERIODS.len() + index) * frames as usize;
            let strides = &turns[at..at + frames as usize];
            for stride in 0..STRIDES {
                let length = (period << stride) as usize;
                let frames_taken: Vec<usize> = (0..strides.len())
                    .filter(|&frame| strides[frame] & 1 << stride != 0)
                    .collect();
                assert!(
                    frames_taken.first().is_some_and(|&first| first < length)
                        && frames_taken
                            .windows(2)
                            .all(|pair| pair[1] - pair[0] == length),
                    "probe {probe}, period {period}, stride {stride}: {frames_taken:?}"
                );
            }
            for (frame, &taken) in strides.iter().enumerate() {
                // Each stride's turns among the shorter's: no bit set above
                // a clear one.
                assert_eq!(
                    taken & (taken + 1),
                    0,
                    "probe {probe}, period {period}, frame {frame}: strides {taken:#b}"
                );
            }
        }
    }
}

// Two runs of the allocation over the same probes and frames trace the
// same probes with the same rays, while the rays they ask for pass what
// each pool may take: 4,000 probes not yet blended, all over 1,000 spacings
// away, so in the ramp's last bin, each starting with 32 rays at High, and
// 4,000 changing probes whose shortened turns ask for more than the
// distance turns leave. (Reserved first come, first served, which probes
// took the starting room and the spare followed the order the GPU ran
// them in, which differs between runs.) The starting probes fill the
// budget exactly: their claims are equal, so each frame starts as many as
// it holds, 1,024.
#[test]
fn two_runs_trace_the_same_probes_where_their_requests_pass_the_budget() {
    let far = block(Vec3::new(0., 0., -1100.), [40, 10, 10]);
    let starting = || allocate_from(far, Vec3::ZERO, |_| 0., [0; 4], 4);
    let changing = || {
        allocate(
            block(Vec3::new(0., 0., -12.), [40, 10, 10]),
            Vec3::ZERO,
            |_| 1.,
            8,
        )
    };
    let (Some(first), Some(second)) = (starting(), starting()) else {
        return;
    };
    for (frame, (first, second)) in first.iter().zip(&second).enumerate() {
        let started = first.rays.iter().filter(|&&rays| rays > 0).count();
        assert_eq!(started, 1024, "frame {frame}: {started} started");
        assert!(
            first
                .rays
                .iter()
                .all(|&rays| rays == 0 || rays == MOST_RAYS / 8)
        );
        assert_eq!(first.traced, budget(MOST_RAYS), "frame {frame}");
        assert!(
            first.rays == second.rays,
            "frame {frame}: the starting probes differ"
        );
    }
    let (Some(first), Some(second)) = (changing(), changing()) else {
        return;
    };
    for (frame, (first, second)) in first.iter().zip(&second).enumerate() {
        assert!(first.traced <= budget(MOST_RAYS), "frame {frame}");
        assert!(
            first.rays == second.rays,
            "frame {frame}: the probes that trace differ"
        );
    }
}

// A retained cell gets the same 256 sphere directions, footprints and
// reservoir draws in one grant as in 22 turns sharing work with emitters.
// Its emitter sequence must likewise survive splitting the grant. A
// Fibonacci lattice scaled by the grant rotated even the common prefix.
// Integrating the sphere's first moments also catches repeating a tiny
// direction set in every bucket or collapsing into one hemisphere.
#[test]
fn light_ray_prefixes_survive_scroll_and_different_grants() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let source = crate::shading::compose(&[&TRACE, crate::shading::ray_trace_root(None)])
        + r#"
@group(0) @binding(40) var<storage,read_write> measured:array<vec4<u32>>;
@compute @workgroup_size(64)
fn measure_rays(@builtin(global_invocation_id) id:vec3<u32>) {
 let split=id.y==1u;
 let scroll=select(0u,3u,split);
 // The last batch crosses the counter wrap at different turn boundaries.
 let base=select(id.z*4096u,65520u,id.z==3u);
 // Each 16-ray turn advances the sphere by 12 and the emitter by 4.
 var state=ddgi_fresh_probe();
 state.buckets=ddgi_advance_buckets(vec2(base),(id.x/12u)*16u,1u);
 let retained=ddgi_unpack_probe(ddgi_pack_probe(state));
 let count=select(256u,16u,split);
 let ray=select(id.x,id.x%12u,split);
 let bucket=select(base,retained.buckets.x,split);
 let entry=ddgi_unpack_ray_entry(ddgi_pack_ray_entry(DdgiRayEntry(7u,ray,count,0u,bucket)));
 let lattice=ddgi_probe_lattice(vec3(7u,0u,0u),vec3(8u),vec3(scroll,0u,0u));
 // Third pass wrapped all the way around to another occupant of slot 7.
 let origin=vec4(select(scroll,8u,id.y==2u),0u,0u,42u);
 let s=ddgi_light_sample(entry,lattice,origin,256u);
 let rng=ddgi_rng_init(s.seed,ddgi_sample_index(entry,0u));
 // In one 512-ray grant or 32 short turns, compare all 128 emitter draws.
 state.buckets=ddgi_advance_buckets(vec2(base),(id.x/4u)*16u,1u);
 let directed=ddgi_unpack_probe(ddgi_pack_probe(state));
 let first=select(384u,12u,split);
 let emitter=DdgiRayEntry(7u,first+select(id.x,id.x%4u,split),select(512u,16u,split),0u,select(base,directed.buckets.y,split));
 let ordinal=ddgi_sample_index(ddgi_unpack_ray_entry(ddgi_pack_ray_entry(emitter)),first);
 let index=2u*(256u*(id.z*3u+id.y)+id.x);
 measured[index]=bitcast<vec4<u32>>(vec4(s.direction,s.spread));
 measured[index+1u]=vec4(rng.s,select(0u,ordinal,id.x<128u),0u);
}
"#;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dynamic GI light rays"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dynamic GI light rays"),
        layout: None,
        module: &module,
        entry_point: Some("measure_rays"),
        compilation_options: Default::default(),
        cache: None,
    });
    const WORDS: usize = 8;
    const BLOCK: usize = WORDS * 256;
    let results = crate::scene::buffer(
        &device,
        "light rays",
        &vec![0; 4 * 3 * BLOCK * 4],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 40,
            resource: results.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(4, 3, 4);
    }
    queue.submit([encoder.finish()]);
    let words = test_support::read_words(&device, &queue, &results);
    for (block, turns) in words.chunks_exact(3 * BLOCK).enumerate() {
        let (first, rest) = turns.split_at(BLOCK);
        let (short, wrapped) = rest.split_at(BLOCK);
        assert_eq!(first, short, "block {block}");
        assert_ne!(&first[..3], &wrapped[..3], "repeated the evicted cell");
        if block > 0 {
            assert_ne!(&first[..3], &words[..3], "block {block} did not advance");
        }
        let mut first_moment = Vec3::ZERO;
        let mut second_moment = Vec3::ZERO;
        for bucket in first.chunks_exact(4 * WORDS) {
            let mut sum = Vec3::ZERO;
            for sample in bucket.chunks_exact(WORDS) {
                let d = Vec3::from_array(std::array::from_fn(|i| f32::from_bits(sample[i])));
                sum += d;
                second_moment += d * d;
            }
            // Even a minimum grant should integrate a linear gradient
            // more evenly than taking all light from one hemisphere
            // (whose mean direction has length 1/2).
            assert!(sum.length() < 2., "block {block}: clumped quartet {sum}");
            first_moment += sum;
        }
        // The unit sphere has zero mean and second moment 1/3 on
        // every axis. Demand agreement to a few samples' solid angle.
        assert!(first_moment.length() < 4., "block {block}: {first_moment}");
        assert!(
            (second_moment - Vec3::splat(256. / 3.)).abs().max_element() < 4.,
            "block {block}: {second_moment}"
        );
    }
}
