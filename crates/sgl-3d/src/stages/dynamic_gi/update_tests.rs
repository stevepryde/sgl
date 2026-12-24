//! Sparse probe updates at the production blend boundary. Four rays toward
//! +Z leave the opposite octahedral hemisphere unobserved; its existing
//! light, visibility and sky visibility must remain, rather than treating no
//! sample as zero, and a fresh probe's must start at max-distance moments,
//! no light and the whole sky (G-7). The four rays hit, so the texels they
//! reach see no sky: a fresh probe takes that share whole (G-5). Rays that
//! meet a surface at no distance are hits to every rule that reads them.
//! The blends split their work among their lanes: every texel and both
//! maps' borders take every ray whichever lane loads it, and the probe's
//! relocation and class take each of the rays that bear on them once.
use super::buffers::{Convergence, VolumeUniform};
use super::pipelines::UPDATE;
use super::volume::{Layouts, texture};
use crate::settings::DynamicGiQuality;
use crate::shading::dynamic_gi::VARIANCE_WORDS;
/// The most rays a probe traces at High, which these blends take.
const MOST_RAYS: u32 = match DynamicGiQuality::High.rays() {
    Some(rays) => rays,
    None => 0,
};
use crate::{shading, test_support};
use wgpu::util::DeviceExt;

/// Binary16 of `value`, signed, truncated as `test_support::to_half` is.
fn signed_half(value: f32) -> u16 {
    if value.is_sign_negative() {
        0x8000 | test_support::to_half(-value)
    } else {
        test_support::to_half(value)
    }
}

fn half2(a: f32, b: f32) -> u32 {
    u32::from(signed_half(a)) | (u32::from(signed_half(b)) << 16)
}

/// The value a ray's field takes once packed as a half.
fn as_half(value: f32) -> f32 {
    test_support::half(&signed_half(value).to_le_bytes())
}

/// A packed `DdgiRay` along `direction` that met a surface `depth` away, or
/// missed at -1, with `radiance` in every channel.
fn ray(direction: [f32; 3], depth: f32, radiance: f32, backface: bool) -> [u32; 4] {
    [
        half2(direction[0], direction[1]),
        half2(direction[2], depth),
        half2(radiance, radiance),
        half2(radiance, if backface { 1. } else { 0. }),
    ]
}

const MISS: f32 = -1.;

/// A packed `DdgiProbe`: its counts, the share of back faces that classify
/// it, and whether it has been blended.
#[derive(Clone, Copy)]
struct State {
    blended: bool,
    cursor: u32,
    backfaces: f32,
    fixed_backfaces: u32,
    fixed_nearby: u32,
    confirmed: u32,
    fixed_frames: u32,
    surfaced: bool,
    fixed_rest: u32,
}

impl State {
    fn pack(self) -> [u32; 4] {
        let counts = self.fixed_backfaces
            | (self.fixed_nearby << 8)
            | (self.confirmed << 13)
            | (self.fixed_frames << 16)
            | (u32::from(self.surfaced) << 24)
            | (self.fixed_rest << 25);
        [
            0,
            ((u32::from(self.blended) * (1 + self.cursor)) << 16)
                | (((self.backfaces * 1024.).round() as u32) << 20),
            0,
            counts,
        ]
    }

    fn unpack(words: &[u32]) -> Self {
        Self {
            blended: (words[1] >> 16) & 15 != 0,
            cursor: ((words[1] >> 16) & 15).saturating_sub(1),
            backfaces: (words[1] >> 20) as f32 / 1024.,
            fixed_backfaces: words[3] & 0xff,
            fixed_nearby: (words[3] >> 8) & 0x1f,
            confirmed: (words[3] >> 13) & 7,
            fixed_frames: (words[3] >> 16) & 7,
            surfaced: (words[3] >> 24) & 1 != 0,
            fixed_rest: (words[3] >> 25) & 0xf,
        }
    }

    /// A probe the blends have not yet seen.
    fn fresh() -> Self {
        Self {
            blended: false,
            cursor: shading::dynamic_gi::VISIBILITY_WARMUP,
            backfaces: 0.,
            fixed_backfaces: 0,
            fixed_nearby: 0,
            confirmed: 0,
            fixed_frames: 0,
            surfaced: false,
            fixed_rest: 0,
        }
    }
}

/// One probe of a lattice of one, of spacing 1 and longest ray 1.5, before
/// a turn: the rays it traced, as the list placed them from the ray
/// results' first texel, the first `ray_count` the ones it blends and the
/// rest its fixed rays, `old_depth` in every depth texel,
/// `old_variance` in every irradiance texel, and its state.
struct Probe {
    rays: Vec<[u32; 4]>,
    ray_count: u32,
    old_depth: u32,
    old_variance: [u32; VARIANCE_WORDS],
    state: State,
}

/// What the probe holds after a turn.
struct Turn {
    /// Its depth moments' history, a word a texel.
    depths: Vec<u32>,
    /// Its irradiance estimators, eight words a texel.
    variance: Vec<u32>,
    /// Its state.
    state: State,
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

    /// Channel `channel` of the texel at (`x`, `y`).
    fn value(&self, x: usize, y: usize, channel: usize) -> f32 {
        test_support::half(&self.texel(x, y)[channel].to_le_bytes())
    }

    /// The probe's data texel, under its depth map and its irradiance map:
    /// offset in half spacings and class with readiness. Provisional
    /// surfaced probes start at 0.75, dormant ones at 0.25.
    fn data(&self) -> [f32; 4] {
        std::array::from_fn(|channel| self.value(0, 26, channel))
    }

    /// Half of word `word` of the irradiance texel `texel`'s estimator.
    fn estimator(&self, texel: usize, word: usize, high: bool) -> f32 {
        let bits = self.variance[texel * VARIANCE_WORDS + word] >> if high { 16 } else { 0 };
        test_support::half(&(bits as u16).to_le_bytes())
    }
}

/// The production blends' pipelines.
struct Blends {
    emitters: u32,
    edit_frames: u32,
    layouts: Layouts,
    irradiance: wgpu::ComputePipeline,
    depth: wgpu::ComputePipeline,
}

impl Blends {
    fn new(device: &wgpu::Device) -> Self {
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
        Self {
            emitters: 0,
            edit_frames: 0,
            irradiance: pipeline("update_irradiance"),
            depth: pipeline("update_depth"),
            layouts,
        }
    }

    /// One turn's blends of `probe`.
    fn turn(&self, device: &wgpu::Device, queue: &wgpu::Queue, probe: &Probe) -> Turn {
        let old_depths = [probe.old_depth; 16 * 16];
        let old_variance: Vec<u32> = probe
            .old_variance
            .into_iter()
            .cycle()
            .take(6 * 6 * VARIANCE_WORDS)
            .collect();
        self.turn_with_history(
            device,
            queue,
            &probe.rays,
            probe.ray_count,
            &old_depths,
            &old_variance,
            probe.state,
        )
    }

    /// One turn's blends starting from full per-texel depth and irradiance
    /// history buffers (e.g. a previous turn's output).
    #[allow(clippy::too_many_arguments)]
    fn turn_with_history(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &[[u32; 4]],
        ray_count: u32,
        old_depths: &[u32],
        old_variance: &[u32],
        state: State,
    ) -> Turn {
        let storage = |bytes: &[u8]| {
            crate::scene::buffer(
                device,
                "probe history",
                bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
        };
        let ray_texture = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: rays.len() as u32,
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
                bytemuck::cast_slice(rays),
            )
            .create_view(&Default::default());
        let uniform = VolumeUniform {
            // Model a probe entering an existing lattice, not synchronous
            // initialization of the entire volume on frame zero.
            frame: 1,
            edit_frames: self.edit_frames,
            emitter_info: [self.emitters, 0, 0, 0],
            max_distance: 1.5,
            spacing: [1.; 3],
            max_rays: ray_count.max(MOST_RAYS),
            probes: [1; 3],
            probe_count: 1,
            ..bytemuck::Zeroable::zeroed()
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ray_counts = storage(bytemuck::cast_slice(&[ray_count]));
        // Probe 0, its rays from the first texel.
        let traced = storage(bytemuck::cast_slice(&[0u32, 0]));
        // The allocation's words: one probe traces.
        let mut allocation = [0u32; 8];
        allocation[(super::buffers::ALLOCATION_TRACED / 4) as usize] = 1;
        let allocation = storage(bytemuck::cast_slice(&allocation));
        let convergence = storage(&[0; std::mem::size_of::<Convergence>()]);
        let depths = storage(bytemuck::cast_slice(old_depths));
        let variance = storage(bytemuck::cast_slice(old_variance));
        let probe_inconsistency = storage(&[0u8; 4]);
        let states = storage(bytemuck::cast_slice(&state.pack()));
        let output = texture(
            device,
            "probe output",
            [18, 27],
            wgpu::TextureFormat::Rgba16Float,
        );
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layouts.update,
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
                entry(9, allocation.as_entire_binding()),
                entry(10, probe_inconsistency.as_entire_binding()),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for pipeline in [&self.irradiance, &self.depth] {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let variance_words = test_support::read_words(device, queue, &variance);
        let expected_max = (0..(crate::shading::dynamic_gi::COLOR_RESOLUTION
            * crate::shading::dynamic_gi::COLOR_RESOLUTION)
            as usize)
            .map(|texel| {
                let word = variance_words[texel * VARIANCE_WORDS + 5];
                test_support::half(&word.to_le_bytes()[..2]).max(0.0)
            })
            .fold(0.0f32, f32::max);
        let cached_max =
            f32::from_bits(test_support::read_words(device, queue, &probe_inconsistency)[0]);
        assert_eq!(
            cached_max.to_bits(),
            expected_max.to_bits(),
            "cached probe inconsistency must match the exact binary16 max across all 36 texels"
        );
        Turn {
            depths: test_support::read_words(device, queue, &depths),
            variance: variance_words,
            state: State::unpack(&test_support::read_words(device, queue, &states)),
            // The texture and its copied borders are what receivers sample.
            pixels: test_support::read(device, queue, output.texture(), 8),
        }
    }
}

/// One turn's blends of a probe that traced four of `ray`, from `old_depth`
/// in every depth texel, `old_variance` in every irradiance texel, and a
/// state that has been `blended` or has not.
fn turn(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ray: [u32; 4],
    old_depth: u32,
    old_variance: [u32; VARIANCE_WORDS],
    blended: bool,
) -> Turn {
    let probe = Probe {
        rays: vec![ray; 4],
        ray_count: 4,
        old_depth,
        old_variance,
        state: State {
            blended,
            confirmed: if blended { 4 } else { 0 },
            fixed_rest: 1,
            ..State::fresh()
        },
    };
    Blends::new(device).turn(device, queue, &probe)
}

/// A single hot pixel and a newly opened luminous panel return the
/// same total energy here. An edit must not give the outlier the fast
/// response of the panel. Read the texel a receiver actually samples.
#[test]
fn a_single_bright_hit_does_not_get_a_panels_edit_response() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut blends = Blends::new(&device);
    blends.edit_frames = 1;
    let history = [half2(1., 1.); 16 * 16];
    let response = |rays: &[[u32; 4]], observations| {
        let variance = estimate(0., observations, 0.).repeat(36);
        let turn = blends.turn_with_history(
            &device,
            &queue,
            rays,
            rays.len() as u32,
            &history,
            &variance,
            State {
                blended: true,
                confirmed: 4,
                fixed_rest: 1,
                ..State::fresh()
            },
        );
        turn.value(3, 21, 0)
    };
    let mut spike = vec![ray([0., 0., 1.], 0.5, 0., false); 32];
    spike[0] = ray([0., 0., 1.], 0.5, 32., false);
    // Both batches estimate the same radiance from one hot ray. After
    // a recent edit the shorter grant must still carry less evidence.
    let mut sparse = spike[..8].to_vec();
    sparse[0] = ray([0., 0., 1.], 0.5, 8., false);
    let short = response(&sparse, 1.);
    let full = response(&spike, 1.);
    assert!(short > 0. && short < full, "short {short}, full {full}");
    let single = response(&spike, 64.);
    let panel = response(&[ray([0., 0., 1.], 0.5, 1., false); 32], 64.);
    // One near-normal return among many nearly grazing dark returns.
    // Treating their cosines and radiance as independent overstates the
    // evidence of a change. Exercise both early and settled light.
    let mut grazing = vec![ray([0.95, 0., 0.31225], 0.5, 0., false); 80];
    grazing.push(ray([0., 0., 1.], 0.5, 7., false));
    for observations in [1., 64.] {
        let outlier = response(&grazing, observations);
        assert!(
            outlier > 0. && outlier < 0.1 * panel,
            "grazing {outlier}, panel {panel}"
        );
    }
    assert!(
        single > 0. && single < 0.1 * panel && panel > 0.1,
        "isolated {single}, panel {panel}"
    );
}

/// A steady, low-contrast increase in a noisy room can be less than
/// half an atlas step per turn. It must still reach the receiver. On a
/// blackout, yesterday's wide distribution cannot keep the room glowing.
#[test]
fn sub_texel_changes_accumulate_and_repeated_darkness_extinguishes_a_noisy_light() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut blends = Blends::new(&device);
    for (light, deviation, turns, edit_frames) in [
        (1.0625, 1., 6, 0),
        (0., 8., 3, 1),
        (0., 8., 3, 0),
        (4., 1., 1, 0),
    ] {
        let mut state = State {
            blended: true,
            confirmed: 4,
            fixed_rest: 7,
            ..State::fresh()
        };
        let mut variance = estimate(1., 256., deviation).repeat(36);
        let mut depths = vec![half2(1., 1.); 16 * 16];
        blends.edit_frames = edit_frames;
        let rays: [_; 32] = std::array::from_fn(|i| {
            let direction = if light == 0. {
                fibonacci(i, 32)
            } else {
                [0., 0., 1.]
            };
            ray(direction, 0.5, light, false)
        });
        let mut wall = 1.;
        for _ in 0..turns {
            let turn =
                blends.turn_with_history(&device, &queue, &rays, 32, &depths, &variance, state);
            wall = turn.value(3, 21, 0);
            variance = turn.variance;
            depths = turn.depths;
            state = turn.state;
        }
        if light == 4. {
            // A distant indirect pulse has no edit flag. The first turn
            // must leave enough evidence to leave maintenance cadence.
            let at = (2 * 6 + 2) * VARIANCE_WORDS + 5;
            let inconsistency = test_support::half(&variance[at].to_le_bytes()[..2]);
            assert!(
                inconsistency > 0.2,
                "unexpected change stayed at maintenance cadence: {inconsistency}"
            );
        } else if light > 0. {
            assert!(
                wall > 1. && wall <= light,
                "sub-texel rise was lost: {wall}"
            );
        } else {
            assert!(
                wall < 0.05,
                "blackout with edit_frames={edit_frames} left {wall}"
            );
        }
    }
}

/// Neither a missing hemisphere nor sparse samples after it are a lighting
/// change. Reuse the GPU's history and the receiver-facing atlas, including
/// after an observation gap. A two-turn restart would jump to 0.25 here.
#[test]
fn backface_gaps_preserve_a_converged_estimate_across_sparse_turns() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let blends = Blends::new(&device);
    let mut state = State {
        blended: true,
        confirmed: 4,
        fixed_rest: 7,
        ..State::fresh()
    };
    let mut depths = vec![half2(1., 1.); 16 * 16];
    // Four rays per earlier observation. The next grant of eight cannot
    // retroactively reduce the uncertainty of those four-ray turns.
    let mut variance = estimate(0.2, 128., 0.).repeat(36);
    for (count, light, backface) in [(4, 0., true), (4, 0.05, false), (8, 0.45, false)] {
        let rays = vec![ray([0., 0., 1.], 1., light, backface); count];
        let turn = blends.turn_with_history(
            &device,
            &queue,
            &rays,
            count as u32,
            &depths,
            &variance,
            state,
        );
        let actual = turn.value(3, 21, 0);
        // Same 2% settled-wall excursion budget as the emitter scenario.
        assert!(
            (actual - 0.2).abs() <= 0.004,
            "input {light}, wall {actual}"
        );
        state = turn.state;
        depths = turn.depths;
        variance = turn.variance;
    }
}

// A steady four-ray grant (fast mean variance multiplier 1/76).
fn estimate(mean: f32, observations: f32, deviation: f32) -> [u32; VARIANCE_WORDS] {
    [
        mean.to_bits(),
        mean.to_bits(),
        mean.to_bits(),
        half2(mean, mean),
        half2(mean, observations),
        0,
        half2(deviation, deviation),
        half2(deviation, 1. / 76.),
    ]
}

/// Every irradiance texel's estimator before the turn: 1 throughout, the
/// inconsistency too, and a sky visibility of 0.25 in the spare half.
fn old_variance() -> [u32; VARIANCE_WORDS] {
    let mut words = estimate(1., 1., 1.);
    words[5] = half2(1., 0.25);
    words
}

#[test]
fn panel_samples_do_not_erase_an_unobserved_hemisphere() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut blends = Blends::new(&device);
    blends.emitters = 1;
    // Four sphere rays and four directed rays, all facing +Z. The last
    // observation of -Z is still valid. Treating the panel allocation as
    // an observation of that hemisphere would incorporate a black sample.
    let probe = Probe {
        rays: vec![ray([0., 0., 1.], 0.5, 2., false); 8],
        ray_count: 8,
        old_depth: half2(1., 1.),
        old_variance: old_variance(),
        state: State {
            blended: true,
            confirmed: 4,
            fixed_rest: 1,
            ..State::fresh()
        },
    };
    let result = blends.turn(&device, &queue, &probe);
    assert_eq!(&result.variance[..VARIANCE_WORDS], &probe.old_variance);
    assert!(result.value(3, 21, 0) > 1.);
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
            let words = &variance[index * VARIANCE_WORDS..(index + 1) * VARIANCE_WORDS];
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
        let central = (2 * 6 + 2) * VARIANCE_WORDS;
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
/// has a surface in its cell, so it provisionally covers static receivers (G-9); and the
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
    let central = (2 * 6 + 2) * VARIANCE_WORDS;
    assert_eq!(
        turn.variance[central + 5] >> 16,
        u32::from(test_support::to_half(0.)),
        "the sky visibility toward the surface"
    );
    // The probe's data texel, under its depth map and its irradiance map:
    // its offset in half spacings and provisional surface class. A
    // first-turn estimate must not yet contribute to incident light.
    let [_, _, offset, lights] = turn
        .texel(0, 26)
        .map(|half| test_support::half(&half.to_le_bytes()));
    assert_eq!(
        lights, 0.75,
        "a front face in the probe's cell covers static receivers pending classification"
    );
    // Each of the four rays pushes the probe back by the 0.15 it keeps
    // from surfaces (a tenth of the longest ray), the first turn takes
    // 4 / max(ray_count, 16) = 0.25 of the sum (G-8), and half a spacing
    // is 0.5: -4 * 0.15 * 0.25 / 0.5 = -0.3.
    assert!(
        (offset - -0.3).abs() <= 1e-3,
        "the surface at the probe moved it {offset} half spacings along +Z"
    );
}

/// Whether the irradiance blend's lane that loads the ray in `slot` into
/// its cache, one of 8×8 taking each 64 rays in turn, lies outside the 6×6
/// texels the blend computes.
fn border_lane(slot: usize) -> bool {
    let lane = slot % 64;
    lane % 8 >= 6 || lane / 8 >= 6
}

/// The irradiance blend's 8×8 lanes load a probe's rays 64 at a time, the
/// 28 about the 6×6 texels too, though they blend no texel. A probe traces
/// the most rays, all along +Z: of its last 64, the 28 in the slots border
/// lanes load miss with sky of 4, and every other ray meets light of 1.
/// Each texel facing +Z takes every ray at one weight, so a fresh probe's
/// mean is the rays' mean, (228 + 28 × 4) / 256, and its sky visibility the
/// misses' share, 28 / 256.
#[test]
fn every_texel_takes_the_rays_border_lanes_load() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let rays: Vec<_> = (0..MOST_RAYS as usize)
        .map(|slot| {
            if slot >= 192 && border_lane(slot) {
                ray([0., 0., 1.], MISS, 4., false)
            } else {
                ray([0., 0., 1.], 0.5, 1., false)
            }
        })
        .collect();
    let probe = Probe {
        rays,
        ray_count: MOST_RAYS,
        old_depth: half2(1., 1.),
        old_variance: old_variance(),
        state: State::fresh(),
    };
    let turn = Blends::new(&device).turn(&device, &queue, &probe);
    let (mean, sky) = (340. / 256., 28. / 256.);
    let mut facing = 0;
    for y in 0..6 {
        for x in 0..6 {
            // Texels at or near the octahedral map's equator weigh +Z at
            // little or nothing.
            let [u, v] = [x, y].map(|i| (i as f32 + 0.5) / 3. - 1.);
            if u.abs() + v.abs() >= 0.9 {
                continue;
            }
            facing += 1;
            let texel = x + y * 6;
            let held = [
                f32::from_bits(turn.variance[texel * VARIANCE_WORDS]),
                turn.estimator(texel, 5, true),
            ];
            let stored = [0, 3].map(|channel| turn.value(1 + x, 19 + y, channel));
            for (what, [red, visibility]) in [("estimator", held), ("texture", stored)] {
                assert!(
                    (red - mean).abs() <= 2e-3 && (visibility - sky).abs() <= 2e-4,
                    "texel ({x},{y})'s {what} holds a mean of {red} and sky of \
                     {visibility}, not {mean} and {sky}"
                );
            }
        }
    }
    assert_eq!(facing, 12);
}

/// A probe's ray along the `i`th of `n` spherical Fibonacci directions.
fn fibonacci(i: usize, n: usize) -> [f32; 3] {
    let z = 1. - (2. * i as f32 + 1.) / n as f32;
    let r = (1. - z * z).sqrt();
    let phi = std::f32::consts::PI * (3. - 5f32.sqrt()) * i as f32;
    [r * phi.cos(), r * phi.sin(), z]
}

/// The interior texel that border texel (`x`, `y`) of a tile of `n`×`n`
/// texels in a one-texel border repeats, so a bilinear sample across an
/// octahedral map's folded seam reads the texels the seam joins: an edge's
/// border holds the edge's texels mirrored along it, a corner's the
/// opposite corner.
fn border_source(n: usize, x: usize, y: usize) -> Option<[usize; 2]> {
    let side = |i: usize| if i == 0 { 1 } else { n };
    let corner = |i: usize| if i == 0 { n } else { 1 };
    match (x == 0 || x == n + 1, y == 0 || y == n + 1) {
        (true, true) => Some([corner(x), corner(y)]),
        (false, true) => Some([n + 1 - x, side(y)]),
        (true, false) => Some([side(x), n + 1 - y]),
        (false, false) => None,
    }
}

/// Every border texel of both maps holds the interior texel the octahedral
/// seam joins it to, which the blends copy once the texels they cover are
/// done. 64 rays in every direction, each at its own depth and light, give
/// the interiors texels that differ, so a misplaced copy shows.
#[test]
fn the_maps_borders_repeat_the_texels_their_seams_join() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let rays = (0..64)
        .map(|i| {
            ray(
                fibonacci(i, 64),
                0.1 + 0.02 * i as f32,
                (i % 7) as f32,
                false,
            )
        })
        .collect();
    let probe = Probe {
        rays,
        ray_count: 64,
        old_depth: half2(1., 1.),
        old_variance: old_variance(),
        state: State::fresh(),
    };
    let turn = Blends::new(&device).turn(&device, &queue, &probe);
    // The depth map's tile at the texture's origin, the irradiance map's
    // below it.
    for (n, [left, top]) in [(16, [0, 0]), (6, [0, 18])] {
        let interior: std::collections::HashSet<_> = (1..=n)
            .flat_map(|y| (1..=n).map(move |x| [x, y]))
            .map(|[x, y]| turn.texel(left + x, top + y))
            .collect();
        assert!(
            interior.len() >= 2 * n,
            "{} distinct texels in the {n}×{n} interior",
            interior.len()
        );
        for y in 0..n + 2 {
            for x in 0..n + 2 {
                let Some([sx, sy]) = border_source(n, x, y) else {
                    continue;
                };
                assert_eq!(
                    turn.texel(left + x, top + y),
                    turn.texel(left + sx, top + sy),
                    "border ({x},{y}) of the {n}×{n} map against ({sx},{sy})"
                );
            }
        }
    }
}

/// A fresh probe's first turn classifies it from the rays it blends and
/// moves it from the surfaces they meet, whichever lanes load them. Its
/// first 128 rays miss; the next meet front faces along +Z, and the last
/// single-sided surfaces from behind along -Y a tenth of a spacing away,
/// which the depth map holds at a fifth. Wicked keeps a probe 0.15 from
/// surfaces, a tenth of the longest ray, and takes a back face at 0.9 of
/// its distance, each less 0.01: a back face pushes the probe
/// 0.15 - (0.09 - 0.01) along +Y and a front face at no distance 0.15
/// along -Z. The first turn's offset takes 4 / max(ray_count, 16) of the
/// sum (G-8), in half spacings of 0.5. A
/// quarter of back faces leaves the probe active (RTXGI's threshold), one
/// more makes it inactive, and front faces beyond its cell, a spacing
/// along an axis, leave it dormant.
#[test]
fn a_first_turn_classifies_and_moves_a_probe_by_every_ray_it_blends() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let blends = Blends::new(&device);
    let back_depth = 0.02;
    let back_push = 0.15 - (0.9 * as_half(back_depth) / 0.2 - 0.01);
    // At High's rays, and Ultra's, which the depth blend's lanes load in
    // two passes. (front faces' depth, back faces, light it gives,
    // surfaced)
    for (most, (front_depth, quarter, lights, surfaced)) in
        [DynamicGiQuality::High, DynamicGiQuality::Ultra]
            .map(|quality| quality.rays().unwrap())
            .into_iter()
            .flat_map(|most| {
                [
                    (0., 0, 0.75, true),
                    (0., 1, 0., true),
                    (1.25, 0, 0.25, false),
                ]
                .map(|case| (most, case))
            })
    {
        let backfaces = most as usize / 4 + quarter;
        let rays: Vec<_> = (0..most as usize)
            .map(|slot| {
                if slot >= most as usize - backfaces {
                    ray([0., -1., 0.], back_depth, 1., true)
                } else if slot >= 128 {
                    ray([0., 0., 1.], front_depth, 1., false)
                } else {
                    ray([1., 0., 0.], MISS, 1., false)
                }
            })
            .collect();
        let fronts = most as usize - backfaces - 128;
        let probe = Probe {
            rays,
            ray_count: most,
            old_depth: half2(1., 1.),
            old_variance: old_variance(),
            state: State::fresh(),
        };
        let turn = blends.turn(&device, &queue, &probe);
        let case = format!("{backfaces} of {most} back faces, front faces at {front_depth}");
        assert_eq!(
            turn.state.backfaces,
            backfaces as f32 / most as f32,
            "{case}: the share of back faces"
        );
        assert_eq!(turn.state.surfaced, surfaced, "{case}: surfaced");
        let [x, y, z, light] = turn.data();
        assert_eq!(light, lights, "{case}: the receivers it lights");
        let front_push = if front_depth == 0. { 0.15 } else { 0. };
        let step = 4. / most.max(16) as f32;
        let expected = [
            0.,
            backfaces as f32 * back_push * step / 0.5,
            -(fronts as f32) * front_push * step / 0.5,
        ];
        for (axis, (actual, expected)) in [x, y, z].into_iter().zip(expected).enumerate() {
            assert!(
                // The state holds the offset at half precision.
                (actual - expected).abs() <= f32::max(3e-4, expected.abs() / 1024.),
                "{case}: offset axis {axis} {actual}, expected {expected}"
            );
        }
    }
}

/// After its first turn a probe is classified by its fixed rays alone, over
/// a cycle of 8 turns; the rays it blends, here all back faces, count for
/// nothing. On its second turn it traces all 32 fixed rays, a whole cycle,
/// so 8 back faces among them (a quarter) leave it active, 9 make it
/// inactive, and it is dormant unless one met a front face within its cell.
/// On a later turn its 4 fixed rays add to the cycle's counts, and the
/// cycle's last turn classifies it from all 32.
#[test]
fn a_blended_probe_is_classified_by_its_fixed_rays_alone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let blends = Blends::new(&device);
    // Far enough that no relocation follows.
    let back = ray([-1., 0., 0.], 1.4, 1., true);
    let near = ray([1., 0., 0.], 0.5, 1., false);
    let miss = ray([0., 1., 0.], MISS, 1., false);
    let earlier = State {
        blended: true,
        backfaces: 0.5,
        ..State::fresh()
    };
    struct Case {
        before: State,
        fixed: Vec<[u32; 4]>,
        after: State,
        lights: f32,
    }
    // A second turn's 32 fixed rays: `backfaces` back faces, last, after
    // `nearby` front faces within the cell.
    let second = |backfaces: usize, nearby: usize, lights: f32| {
        let mut fixed = vec![miss; 32];
        fixed[32 - backfaces..].fill(back);
        fixed[..nearby].fill(near);
        Case {
            before: State {
                fixed_rest: 8,
                ..earlier
            },
            fixed,
            after: State {
                backfaces: backfaces as f32 / 32.,
                surfaced: nearby > 0,
                fixed_rest: 7,
                ..earlier
            },
            lights,
        }
    };
    let cases = [
        second(8, 1, 0.75),
        second(9, 1, 0.),
        second(8, 0, 0.25),
        // Mid-cycle: the counts grow, the class holds.
        Case {
            before: State {
                fixed_backfaces: 5,
                fixed_nearby: 1,
                fixed_frames: 2,
                ..earlier
            },
            fixed: vec![back, near, back, miss],
            after: State {
                fixed_backfaces: 7,
                fixed_nearby: 2,
                fixed_frames: 3,
                ..earlier
            },
            lights: 0.,
        },
        // The cycle's last turn: 8 of 32 back faces, one front face near.
        Case {
            before: State {
                fixed_backfaces: 6,
                fixed_frames: 7,
                ..earlier
            },
            fixed: vec![miss, back, near, back],
            after: State {
                backfaces: 0.25,
                surfaced: true,
                ..earlier
            },
            lights: 0.75,
        },
    ];
    for (index, case) in cases.into_iter().enumerate() {
        let mut rays = vec![back; 4];
        rays.extend(&case.fixed);
        let probe = Probe {
            rays,
            ray_count: 4,
            old_depth: half2(1., 1.),
            old_variance: old_variance(),
            state: case.before,
        };
        let turn = blends.turn(&device, &queue, &probe);
        let (actual, expected) = (turn.state, case.after);
        assert_eq!(
            [
                actual.fixed_backfaces,
                actual.fixed_nearby,
                actual.fixed_frames,
                actual.fixed_rest,
            ],
            [
                expected.fixed_backfaces,
                expected.fixed_nearby,
                expected.fixed_frames,
                expected.fixed_rest,
            ],
            "case {index}: the cycle's counts"
        );
        assert_eq!(
            (actual.backfaces, actual.surfaced, actual.blended),
            (expected.backfaces, expected.surfaced, true),
            "case {index}: the class"
        );
        assert_eq!(
            turn.data()[3],
            case.lights,
            "case {index}: the receivers it lights"
        );
    }
}

/// An inactive probe waking to active (G-5, D-197) re-seeds its irradiance
/// estimator (with the new sample weight, without self-filtering) and depth moments directly
/// from the waking turn's rays instead of blending against dark/zero-depth
/// inactive history; a previously unobserved (`observations == 0`) texel on an active
/// probe likewise seeds directly on its first non-backface ray; and
/// single-sided backface rays are skipped in the irradiance radiance blend
/// while still occluding `sky_visibility` (D-59).
#[test]
fn inactive_probes_reseed_light_and_depth_on_waking_and_skip_backface_radiance() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let blends = Blends::new(&device);
    let back_dark = |dir: [f32; 3]| ray(dir, 0., 0., true);
    let front_dark = |dir: [f32; 3]| ray(dir, 0., 0., false);
    let front_bright = |dir: [f32; 3]| ray(dir, 1.2, 2., false);
    let back_near = |dir: [f32; 3]| ray(dir, 0.02, 0., true);
    let sky_bright = |dir: [f32; 3]| ray(dir, MISS, 2., false);

    // Turn A: fresh probe traces > 25% single-sided backfaces (12/16 = 0.75)
    // plus dark front hits at depth 0, classifying INACTIVE (`lights == 0.0`)
    // and committing dark irradiance and zero depth history.
    let mut turn_a_rays = Vec::with_capacity(16);
    turn_a_rays.extend(std::iter::repeat_n(back_dark([0., 0., 1.]), 6));
    turn_a_rays.extend(std::iter::repeat_n(front_dark([0., 0., 1.]), 4));
    turn_a_rays.extend(std::iter::repeat_n(back_dark([0., 0., -1.]), 6));
    let turn_a = blends.turn(
        &device,
        &queue,
        &Probe {
            rays: turn_a_rays,
            ray_count: 16,
            old_depth: half2(1., 1.),
            old_variance: old_variance(),
            state: State::fresh(),
        },
    );
    assert!(turn_a.state.blended, "Turn A marks probe blended");
    assert_eq!(turn_a.state.backfaces, 12. / 16.);
    assert_eq!(turn_a.data()[3], 0., "Turn A classifies INACTIVE");
    assert_eq!(turn_a.depths[7 * 16 + 7], half2(0., 0.));

    // Turn B: a full waking observation after many inactive turns.
    // 16 front hits on +Z and 8 sky misses plus 8 backfaces on -Z.
    let mut turn_b_rays = Vec::with_capacity(32 + 32);
    turn_b_rays.extend(std::iter::repeat_n(front_bright([0., 0., 1.]), 16));
    turn_b_rays.extend(std::iter::repeat_n(sky_bright([0., 0., -1.]), 8));
    turn_b_rays.extend(std::iter::repeat_n(back_near([0., 0., -1.]), 8));
    // 32 fixed rays: 1 near front face (surfaced) + 31 sky misses (0 backfaces).
    turn_b_rays.push(ray([1., 0., 0.], 0.5, 0., false));
    turn_b_rays.extend(std::iter::repeat_n(ray([0., 1., 0.], MISS, 0., false), 31));
    let turn_b = blends.turn_with_history(
        &device,
        &queue,
        &turn_b_rays,
        32,
        &turn_a.depths,
        &turn_a.variance,
        State {
            cursor: shading::dynamic_gi::VISIBILITY_WARMUP,
            ..turn_a.state
        },
    );
    assert_eq!(
        turn_b.state.cursor, 1,
        "a wake inherited the old visibility age"
    );
    assert!(
        turn_b.data()[3] > 0.75 && turn_b.data()[3] < 1.,
        "full fixed-ray wake must contribute immediately, with partial readiness"
    );

    // +Z central texel (2, 2): wakes directly to radiance 2.0 (not stale
    // black), sky = 0.0, and depth (7, 7) wakes directly to 1.19
    // (not 0.02 * 1.19 blended from Turn A's zero depth).
    let plus_z_mean = turn_b.value(1 + 2, 19 + 2, 0);
    let plus_z_sky = turn_b.value(1 + 2, 19 + 2, 3);
    let plus_z_depth = turn_b.value(1 + 7, 1 + 7, 0);
    assert!(
        (plus_z_mean - 2.).abs() <= 1e-2,
        "waking +Z radiance should seed to 2.0, got {plus_z_mean}"
    );
    assert!(
        plus_z_sky <= 1e-3,
        "waking +Z sky visibility should be 0.0, got {plus_z_sky}"
    );
    assert!(
        (plus_z_depth - 1.19).abs() <= 2e-2,
        "waking +Z depth should seed directly to ~1.19, got {plus_z_depth}"
    );

    // -Z corner texel (0, 0): 4 sky misses (radiance 2.0) + 4 backfaces
    // (radiance 0.0). Backfaces must NOT dilute radiance (mean ≈ 2.0, not 1.0)
    // yet MUST occlude sky visibility (sky ≈ 0.5, not 1.0).
    let minus_z_mean = turn_b.value(1, 19, 0);
    let minus_z_sky = turn_b.value(1, 19, 3);
    assert!(
        (minus_z_mean - 2.).abs() <= 1e-2,
        "backface hits must not dilute -Z radiance: expected ~2.0, got {minus_z_mean}"
    );
    assert!(
        (minus_z_sky - 0.5).abs() <= 1e-2,
        "backface hits must still occlude -Z sky visibility: expected ~0.5, got {minus_z_sky}"
    );

    // Active probe whose -Z texel only saw backfaces on Turn 1 (`observations == 0`)
    // must seed directly on Turn 2's first non-backface hits, with backfaces
    // still keeping sky_visibility == 0.0 and not diluting radiance.
    let front_in_cell = |dir: [f32; 3]| ray(dir, 0.5, 2., false);
    let mut active_t1_rays = Vec::with_capacity(16);
    active_t1_rays.extend(std::iter::repeat_n(front_in_cell([0., 0., 1.]), 12));
    active_t1_rays.extend(std::iter::repeat_n(back_near([0., 0., -1.]), 4));
    let active_t1 = blends.turn(
        &device,
        &queue,
        &Probe {
            rays: active_t1_rays,
            ray_count: 16,
            old_depth: half2(1., 1.),
            old_variance: old_variance(),
            state: State::fresh(),
        },
    );
    assert_eq!(
        active_t1.data()[3],
        0.75,
        "Turn 1 active with 25% backfaces"
    );
    assert_eq!(
        active_t1.estimator(0, 4, true),
        0.,
        "backface-only -Z texel starts with observations == 0"
    );
    assert_eq!(
        active_t1.value(1, 19, 3),
        0.,
        "backface-only -Z texel occludes sky to 0"
    );

    let mut active_t2_rays = Vec::with_capacity(16 + 32);
    active_t2_rays.extend(std::iter::repeat_n(front_bright([0., 0., -1.]), 12));
    active_t2_rays.extend(std::iter::repeat_n(back_near([0., 0., -1.]), 4));
    active_t2_rays.push(ray([1., 0., 0.], 0.5, 0., false));
    active_t2_rays.extend(std::iter::repeat_n(ray([0., 1., 0.], MISS, 0., false), 31));
    let active_t2 = blends.turn_with_history(
        &device,
        &queue,
        &active_t2_rays,
        16,
        &active_t1.depths,
        &active_t1.variance,
        active_t1.state,
    );
    let seeded_mean = active_t2.value(1, 19, 0);
    let seeded_sky = active_t2.value(1, 19, 3);
    assert!(
        (seeded_mean - 2.).abs() <= 1e-2,
        "observations == 0 texel must seed directly to ~2.0 without backface dilution, got {seeded_mean}"
    );
    assert!(
        seeded_sky <= 1e-3,
        "front + backface hits with no misses must keep sky_visibility == 0.0, got {seeded_sky}"
    );

    // 4-ray waking turn (`allocate.wgsl` gives `DDGI_RAY_BUCKET_COUNT = 4`
    // blended rays to an inactive probe on the turn its fixed rays wake it):
    // observed +Z texels must seed directly while unobserved -Z depth and
    // irradiance/sky texels stay warm (never wiped to open 1.5 depth or 1.0 sky).
    let mut sparse_t1_rays = Vec::with_capacity(16);
    sparse_t1_rays.extend(std::iter::repeat_n(back_dark([0., 0., 1.]), 12));
    // -Z holds a real indoor wall at depth 0.26 -> clamped 0.25, radiance 0.4, sky 0.0.
    sparse_t1_rays.extend(std::iter::repeat_n(ray([0., 0., -1.], 0.26, 0.4, false), 4));
    let sparse_t1 = blends.turn(
        &device,
        &queue,
        &Probe {
            rays: sparse_t1_rays,
            ray_count: 16,
            old_depth: half2(1., 1.),
            old_variance: old_variance(),
            state: State::fresh(),
        },
    );
    assert_eq!(sparse_t1.data()[3], 0., "sparse Turn 1 inactive");
    let wall_depth = sparse_t1.depths[0];
    assert!(
        (sparse_t1.value(1, 1, 0) - 0.25).abs() <= 2e-3,
        "warm -Z wall depth {}",
        sparse_t1.value(1, 1, 0)
    );

    let mut sparse_wake_rays = Vec::with_capacity(4 + 32);
    // Only 4 blended rays along +Z (leaving -Z completely unobserved on this waking turn).
    sparse_wake_rays.extend(std::iter::repeat_n(front_bright([0., 0., 1.]), 4));
    sparse_wake_rays.push(ray([1., 0., 0.], 0.5, 0., false));
    sparse_wake_rays.extend(std::iter::repeat_n(ray([0., 1., 0.], MISS, 0., false), 31));
    let sparse_woken = blends.turn_with_history(
        &device,
        &queue,
        &sparse_wake_rays,
        4,
        &sparse_t1.depths,
        &sparse_t1.variance,
        sparse_t1.state,
    );
    assert_eq!(
        sparse_woken.data()[3],
        0.75,
        "classification alone exposed a four-ray wake with stale depth"
    );
    assert!(
        (sparse_woken.value(1 + 2, 19 + 2, 0) - 2.).abs() <= 1e-2
            && (sparse_woken.value(1 + 7, 1 + 7, 0) - 1.19).abs() <= 2e-2,
        "observed +Z seeds directly on 4-ray waking turn"
    );
    for corner in [0, 15, 240, 255] {
        assert_eq!(
            sparse_woken.depths[corner], wall_depth,
            "unobserved -Z depth corner {corner} wiped wall occlusion on 4-ray waking turn"
        );
    }
    for [x, y] in [[1, 19], [6, 24]] {
        assert!(
            (sparse_woken.value(x, y, 0) - 0.4).abs() <= 1e-2
                && sparse_woken.value(x, y, 3) <= 1e-3,
            "unobserved -Z irradiance/sky ({x},{y}) wiped warm state on 4-ray waking turn: mean={}, sky={}",
            sparse_woken.value(x, y, 0),
            sparse_woken.value(x, y, 3)
        );
    }
}

/// A just-seeded, bright panel must not arrive at full weight in one
/// transfer. Drive the actual packed state across its relocation and
/// fixed-ray classification, then until it earns its whole contribution.
#[test]
fn a_new_probe_becomes_ready_only_after_its_fixed_classification() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let blends = Blends::new(&device);
    let hit = ray([0., 0., 1.], 0., 1., false);
    let first = Probe {
        rays: vec![hit; 32],
        ray_count: 32,
        old_depth: 0,
        old_variance: [0; VARIANCE_WORDS],
        state: State::fresh(),
    };
    let mut turn = blends.turn(&device, &queue, &first);
    let mut alpha = turn.data()[3];
    assert!(
        turn.value(3, 21, 0) > 0.99 && alpha == 0.75,
        "seed must stay private before fixed rays: {alpha}"
    );
    // The seed at the wall pushed away from it. From the new pose
    // the first sample sees a dark surface at 0.75. No light or depth
    // measured at the unrelocated position can survive this turn.
    assert!(turn.data()[2] < 0.);
    let dark = ray([0., 0., 1.], 0.75, 0., false);
    for observation in 1..=4 {
        let rays = [dark; 64];
        turn = blends.turn_with_history(
            &device,
            &queue,
            &rays[..if observation == 1 { 64 } else { 32 }],
            32,
            &turn.depths,
            &turn.variance,
            turn.state,
        );
        if observation == 1 {
            assert!(turn.value(3, 21, 0) < 1e-4, "private seed leaked light");
            assert!(
                (turn.value(8, 8, 0) - 0.74).abs() < 0.002,
                "stale depth after relocation"
            );
        }
        let ready = turn.data()[3];
        assert!(
            ready > alpha && (observation == 4 || ready < 1.),
            "confirmed observation {observation}: {alpha} → {ready}"
        );
        alpha = ready;
    }
    assert_eq!(alpha, 1., "a classified probe never reached full strength");

    // A complete open-air observation needs no relocation. Blocking the
    // sky for another turn would create a dark band during staggered startup.
    let open = blends.turn(
        &device,
        &queue,
        &Probe {
            rays: vec![ray([0., 0., 1.], MISS, 1., false); 32],
            ..first
        },
    );
    // Normalizing cosine weights can round down one half-float step.
    assert!(
        open.data()[3] > 0.25
            && open.data()[3] <= 0.5
            && (open.value(3, 21, 3) - 1.).abs() <= 1. / 2048.,
        "open air probe {:?} sky {}",
        open.data(),
        open.value(3, 21, 3)
    );
}

// An unchanged batch must not supply the first of the two observations
// needed for blackout. A single subsequent miss must preserve some light.
#[test]
fn ddgi_equal_observations_do_not_confirm_blackout() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let blends = Blends::new(&device);
    let mut state = State {
        blended: true,
        confirmed: 4,
        fixed_rest: 7,
        ..State::fresh()
    };
    let mut variance = estimate(1., 256., 8.).repeat(36);
    let mut depths = vec![half2(1., 1.); 16 * 16];
    for (index, light) in [1., 0., 0.].into_iter().enumerate() {
        let rays = [ray([0., 0., 1.], 0.5, light, false); 32];
        let turn = blends.turn_with_history(&device, &queue, &rays, 32, &depths, &variance, state);
        let wall = turn.value(3, 21, 0);
        if index < 2 {
            assert!(wall > 0.5, "turn {index}: {wall}");
        } else {
            assert!(wall < 0.2, "two losses left {wall}");
        }
        variance = turn.variance;
        depths = turn.depths;
        state = turn.state;
    }
}
