use super::super::inputs::Inputs;
use super::*;
use crate::stages::post::tests::exposure_texture;
use crate::test_support::{half, hdr_texture, read, read_mip, to_half};

/// The scene with bloom as the tone map reads it: its `hdr_scene`
/// (`tone_map.wgsl`) of `completed` and bloom's `halo`, by the blend
/// `inputs`' uniform holds, at each texel of an RGBA16F target of
/// `completed`'s size. The composite is the tone map's own read of the
/// scene, so its oracles read it there, before the curve.
pub(in crate::stages::post) fn composited(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    inputs: &Inputs,
    completed: &wgpu::TextureView,
    halo: &wgpu::TextureView,
) -> wgpu::TextureView {
    static READ: crate::shading::Module = crate::shading::Module {
        name: "tone_map_scene_read",
        source: "@fragment fn read_scene(i:Output)->@location(0) vec4<f32> {\n \
                 return vec4(hdr_scene(i.uv),1.);\n}\n",
        deps: &[&crate::stages::post::tone_map::TONE_MAP],
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("the tone map's scene read"),
        source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&READ]).into()),
    });
    let pipeline = pipeline(
        &crate::view::compile::Creator::now(device),
        &[Some(inputs.layout())],
        &shader,
        "read_scene",
        &[HDR],
        (None, &[]),
    )
    .now();
    let size = completed.texture().size();
    let combined =
        crate::view::targets::target(device, "scene with bloom", [size.width, size.height], HDR);
    let mut encoder = device.create_command_encoder(&Default::default());
    super::super::inputs::draw(
        &mut encoder,
        &pipeline,
        &inputs.group(device, completed, halo),
        &combined,
        "the tone map's scene read",
        None,
    );
    queue.submit([encoder.finish()]);
    combined
}

/// Rec. 709 luminance summed over an RGBA16F readback.
fn total_luminance(texels: &[u8]) -> f64 {
    texels
        .chunks_exact(8)
        .map(|texel| {
            0.2126 * f64::from(half(texel))
                + 0.7152 * f64::from(half(&texel[2..]))
                + 0.0722 * f64::from(half(&texel[4..]))
        })
        .sum()
}

// Defects: an additive composite or upsample where the blend must replace a
// share of the finer level, filter weights that do not sum to one, a mip
// chain that loses or gains light at its edges, or a composite that changes
// the scene at intensity 0. Energy-conserving bloom only moves light: the
// image's total luminance is the input's, judged against the input itself.
// The input is dim noise, of which the Karis average, which leans toward
// the darker of the filter's blocks, keeps all but a share of the bounds
// below. Both chain formats run: the device's own and RGBA16F without it.
#[test]
fn energy_conserving_bloom_keeps_the_scenes_total_luminance() {
    for without in [
        wgpu::Features::empty(),
        wgpu::Features::RG11B10UFLOAT_RENDERABLE,
    ] {
        let Some((device, queue)) = crate::test_support::device_without(without) else {
            return;
        };
        conserves(&device, &queue);
    }
}

fn conserves(device: &wgpu::Device, queue: &wgpu::Queue) {
    // Mip 0 at 512 texels high is then the scene's size.
    let size = [1024, 512];
    let mut state = 0x2545_f491_u32;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        f32::from(state as u16) / f32::from(u16::MAX) * 0.05
    };
    let texels: Vec<_> = (0..size[0] * size[1])
        .map(|_| [random(), random(), random(), 1.])
        .collect();
    let scene = hdr_texture(device, queue, size, &texels);
    let exposure = exposure_texture(device, queue, 1.);
    let inputs = Inputs::new(device);
    let mut bloom = Bloom::new(device, size, true);
    // The scene as the texture holds it.
    let input: Vec<u8> = texels
        .iter()
        .flatten()
        .flat_map(|&value| to_half(value).to_le_bytes())
        .collect();
    let expected = total_luminance(&input);
    let natural = BloomParameters::default();
    let scattered = BloomParameters { intensity: 1. };
    let none = BloomParameters { intensity: 0. };
    for parameters in [natural, scattered, none] {
        queue.write_buffer(
            &inputs.settings,
            0,
            bytemuck::bytes_of(&settings(&parameters)),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        bloom.encode(
            (device, &crate::view::compile::Compiler::new(device)),
            &mut encoder,
            &inputs,
            &scene,
            &exposure,
            &parameters,
            None,
        );
        queue.submit([encoder.finish()]);
        let combined = composited(device, queue, &inputs, &scene, bloom.halo());
        let actual = read(device, queue, combined.texture(), 8);
        if parameters.intensity == 0. {
            assert_eq!(actual, input, "intensity 0 must leave the scene unchanged");
            continue;
        }
        let ratio = total_luminance(&actual) / expected;
        eprintln!(
            "bloom {:?} {parameters:?}: total luminance ratio {ratio}",
            bloom.format
        );
        // With the Karis average's share, RGBA16F's 10-bit mantissas lose
        // under 1% over the chain (measured 0.4% on the M5 when
        // all light scatters); Rg11b10Ufloat's 6- and 5-bit ones, as Bevy
        // chose for bandwidth, lose up to 5% then (measured 4.5%).
        let bound = if bloom.format == HDR { 0.01 } else { 0.05 };
        assert!(
            (ratio - 1.).abs() < bound,
            "{parameters:?} changed the total luminance by a factor {ratio}"
        );
    }
}

/// The count of non-finite channels in a readback of the chain's `format`:
/// a binary16 or packed float channel whose exponent bits are all set.
fn non_finite_channels(bytes: &[u8], format: wgpu::TextureFormat) -> usize {
    if format == HDR {
        return crate::stages::post::tests::non_finite_halves(bytes);
    }
    // Rg11b10Ufloat: red and green 6-bit mantissas then 5-bit exponents,
    // blue a 5-bit mantissa then a 5-bit exponent.
    bytes
        .chunks_exact(4)
        .map(|texel| {
            let bits = u32::from_le_bytes(texel.try_into().unwrap());
            [6, 17, 27]
                .into_iter()
                .filter(|shift| (bits >> shift) & 31 == 31)
                .count()
        })
        .sum()
}

/// Rec. 709 luminance of texel `index` of a chain readback of `format`.
fn chain_luminance(bytes: &[u8], format: wgpu::TextureFormat, index: usize) -> f64 {
    let [r, g, b] = if format == HDR {
        [0, 2, 4].map(|offset| f64::from(half(&bytes[index * 8 + offset..])))
    } else {
        let bits = u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        // Each channel's mantissa width and lowest bit.
        [(6, 0), (6, 11), (5, 22)].map(|(mantissa_bits, shift)| {
            let mantissa = f64::from((bits >> shift) & ((1 << mantissa_bits) - 1));
            let exponent = (bits >> (shift + mantissa_bits)) & 31;
            let scale = f64::from(1 << mantissa_bits);
            if exponent == 0 {
                mantissa / scale * 2f64.powi(-14)
            } else {
                (1. + mantissa / scale) * 2f64.powi(exponent as i32 - 15)
            }
        })
    };
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

// Plausible defect: one completed-scene texel of +infinity, which RGBA16F
// holds where radiance passed its range on a backend that rounds overflow
// to infinity (#464) and which reaches bloom unclamped when neither TAA nor
// FSR ran, becoming NaN in the first downsample's Karis average (infinity
// times 1 / (1 + infinity)) or spreading as infinity or NaN through the
// filtered taps, every mip, the upsamples and the composite; or the hot
// texel scattering nothing where NaN is clamped away. Oracles: RD-4's
// finite-output invariant at every mip and in the combined scene, and the
// Karis average growing with its input, so mip 0 is brighter at the
// infinite block than at an ordinary texel. Both chain formats run.
#[test]
fn infinite_texels_leave_every_mip_finite() {
    for without in [
        wgpu::Features::empty(),
        wgpu::Features::RG11B10UFLOAT_RENDERABLE,
    ] {
        let Some((device, queue)) = crate::test_support::device_without(without) else {
            return;
        };
        let size = crate::stages::post::tests::INFINITE_SCENE;
        let scene = hdr_texture(
            &device,
            &queue,
            size,
            &crate::stages::post::tests::infinite_scene(),
        );
        let exposure = exposure_texture(&device, &queue, 1.);
        let inputs = Inputs::new(&device);
        let mut bloom = Bloom::new(&device, size, true);
        let parameters = BloomParameters::default();
        queue.write_buffer(
            &inputs.settings,
            0,
            bytemuck::bytes_of(&settings(&parameters)),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        bloom.encode(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &mut encoder,
            &inputs,
            &scene,
            &exposure,
            &parameters,
            None,
        );
        queue.submit([encoder.finish()]);
        let combined = composited(&device, &queue, &inputs, &scene, bloom.halo());
        let mut failures = Vec::new();
        for (mip, view) in bloom.targets.mips.iter().enumerate() {
            let size = view
                .texture()
                .size()
                .mip_level_size(mip as u32, wgpu::TextureDimension::D2);
            let bytes = read_mip(&device, &queue, view.texture(), mip as u32);
            let count = non_finite_channels(&bytes, bloom.format);
            if count > 0 {
                failures.push(format!("mip {mip}: {count} non-finite channels"));
            }
            if mip == 0 {
                // Where mip 0 holds the all-infinite block's centre, and an
                // ordinary corner of the scene: the Karis average grows with
                // its input, so the hottest light is the brightest there.
                let luminance = |[x, y]: [f32; 2]| {
                    let texel = (y * size.height as f32) as u32 * size.width
                        + (x * size.width as f32) as u32;
                    chain_luminance(&bytes, bloom.format, texel as usize)
                };
                let scene = crate::stages::post::tests::INFINITE_SCENE.map(|v| v as f32);
                let hot = luminance([9. / scene[0], 9. / scene[1]]);
                let ordinary = luminance([60. / scene[0], 44. / scene[1]]);
                if hot.is_nan() || hot <= ordinary {
                    failures.push(format!(
                        "mip 0: the infinite block's luminance {hot} is not above an ordinary texel's {ordinary}"
                    ));
                }
            }
        }
        let count = non_finite_channels(&read(&device, &queue, combined.texture(), 8), HDR);
        if count > 0 {
            failures.push(format!("combined: {count} non-finite channels"));
        }
        assert!(failures.is_empty(), "{:?}: {failures:?}", bloom.format);
    }
}

/// A scene as wide and high as its bloom's mip 0, so each tap of the first
/// downsample reads one scene texel: the texel under the one it writes, and
/// those one and two texels from it.
const SCENE: [u32; 2] = [64, MAX_MIP_DIMENSION];

/// Bloom at the default intensity on one device, of scenes of `SCENE`.
struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    inputs: Inputs,
    bloom: Bloom,
    compiler: crate::view::compile::Compiler,
}

/// What one bloom left.
struct Bloomed {
    /// Luminance of mip 0's texels, rows top to bottom: what the first
    /// downsample wrote, with the coarser levels blended into it.
    mip0: Vec<f64>,
    /// Luminance of the combined scene's.
    combined: Vec<f64>,
    /// Non-finite channels in every mip and the combined scene.
    non_finite: usize,
}

/// The least and greatest of `values`.
fn range(values: &[f64]) -> [f64; 2] {
    values
        .iter()
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], &value| {
            [low.min(value), high.max(value)]
        })
}

impl Rig {
    /// A rig on each chain format: the device's own and RGBA16F without it.
    fn each() -> Vec<Self> {
        [
            wgpu::Features::empty(),
            wgpu::Features::RG11B10UFLOAT_RENDERABLE,
        ]
        .into_iter()
        .filter_map(crate::test_support::device_without)
        .map(Self::on)
        .collect()
    }

    fn on((device, queue): (wgpu::Device, wgpu::Queue)) -> Self {
        let inputs = Inputs::new(&device);
        let parameters = BloomParameters::default();
        queue.write_buffer(
            &inputs.settings,
            0,
            bytemuck::bytes_of(&settings(&parameters)),
        );
        Self {
            bloom: Bloom::new(&device, SCENE, true),
            compiler: crate::view::compile::Compiler::new(&device),
            inputs,
            device,
            queue,
        }
    }

    /// The scene holding `texel(x, y)`.
    fn scene(&self, texel: impl Fn(u32, u32) -> [f32; 3]) -> wgpu::TextureView {
        let size = self.bloom.scene_size;
        let texels: Vec<_> = (0..size[1])
            .flat_map(|y| (0..size[0]).map(move |x| (x, y)))
            .map(|(x, y)| {
                let [r, g, b] = texel(x, y);
                [r, g, b, 1.]
            })
            .collect();
        hdr_texture(&self.device, &self.queue, size, &texels)
    }

    /// Bloom of the scene holding `texel(x, y)`, in a frame the tone map
    /// exposes by `exposure`, timed where `timing` is given: the scene with
    /// it, as the tone map reads it.
    fn encode(
        &mut self,
        texel: impl Fn(u32, u32) -> [f32; 3],
        exposure: f32,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> wgpu::TextureView {
        let scene = self.scene(texel);
        let exposure = exposure_texture(&self.device, &self.queue, exposure);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.bloom.encode(
            (&self.device, &self.compiler),
            &mut encoder,
            &self.inputs,
            &scene,
            &exposure,
            &BloomParameters::default(),
            timing,
        );
        self.queue.submit([encoder.finish()]);
        composited(
            &self.device,
            &self.queue,
            &self.inputs,
            &scene,
            self.bloom.halo(),
        )
    }

    /// The luminance the first downsample alone writes to mip 0 at the
    /// texels `offsets` from `texel`, for the scene black but for `texel`,
    /// which holds `level`, exposed by `exposure`: the stage's own pass
    /// into mip 0, with none of the upsamples that then blend the coarser
    /// levels into it.
    fn first_downsample<const N: usize>(
        &mut self,
        texel: [u32; 2],
        level: f32,
        exposure: f32,
        offsets: [[i32; 2]; N],
    ) -> [f64; N] {
        let scene = self.scene(|x, y| [if [x, y] == texel { level } else { 0. }; 3]);
        let exposure = exposure_texture(&self.device, &self.queue, exposure);
        // The stage's pipelines, made by a bloom of that scene.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.bloom.encode(
            (&self.device, &self.compiler),
            &mut encoder,
            &self.inputs,
            &scene,
            &exposure,
            &BloomParameters::default(),
            None,
        );
        let exposure = self.bloom.exposure(&self.device, &exposure);
        let targets = &self.bloom.targets;
        let group = self.inputs.group(&self.device, &scene, &scene);
        pass(
            &mut encoder,
            None,
            "bloom first downsample",
            &self.bloom.pipelines.ready().unwrap().downsample_first,
            &[&group, &exposure],
            &targets.mips[0],
            None,
        );
        self.queue.submit([encoder.finish()]);
        let bytes = read_mip(&self.device, &self.queue, targets.mips[0].texture(), 0);
        offsets.map(|[dx, dy]| {
            let [x, y] = [texel[0] as i32 + dx, texel[1] as i32 + dy];
            chain_luminance(
                &bytes,
                self.bloom.format,
                (y * SCENE[0] as i32 + x) as usize,
            )
        })
    }

    /// What `encode` leaves of that scene at that exposure.
    fn run(&mut self, texel: impl Fn(u32, u32) -> [f32; 3], exposure: f32) -> Bloomed {
        let combined = self.encode(texel, exposure, None);
        let (device, queue) = (&self.device, &self.queue);
        let format = self.bloom.format;
        let mut non_finite = 0;
        let mut mip0 = Vec::new();
        for (mip, view) in self.bloom.targets.mips.iter().enumerate() {
            let bytes = read_mip(device, queue, view.texture(), mip as u32);
            non_finite += non_finite_channels(&bytes, format);
            if mip == 0 {
                mip0 = (0..(SCENE[0] * SCENE[1]) as usize)
                    .map(|index| chain_luminance(&bytes, format, index))
                    .collect();
            }
        }
        let bytes = read(device, queue, combined.texture(), 8);
        non_finite += non_finite_channels(&bytes, HDR);
        Bloomed {
            mip0,
            combined: (0..(SCENE[0] * SCENE[1]) as usize)
                .map(|index| chain_luminance(&bytes, HDR, index))
                .collect(),
            non_finite,
        }
    }
}

/// How far a value a chain format stores may lie from the one written to
/// it: two steps of Rg11b10Ufloat's 6-bit mantissa, which a backend may
/// round to nearest or toward zero; RGBA16F's are 16 times finer.
const STORED: f64 = 2. / 64.;

/// An aperture at the edge used to lift black in the middle of the image.
/// Keep a visible halo just outside the aperture while the middle remains
/// within one linear 8-bit display step near black (sRGB's linear segment).
#[test]
fn a_bright_strip_retains_a_local_halo_without_washing_out_the_frame() {
    for mut rig in Rig::each() {
        for size in [SCENE, [960, 600], [320, 200]] {
            rig.bloom.resize(&rig.device, size, true);
            let strip = size[1] / 16;
            let black = rig.encode(|_, _| [0.; 3], 1., None);
            let lit = rig.encode(|_, y| if y < strip { [10.; 3] } else { [0.; 3] }, 1., None);
            let [black, lit] = [black, lit].map(|v| read(&rig.device, &rig.queue, v.texture(), 8));
            let gain = |row: u32| {
                let i = (row * size[0] + size[0] / 2) as usize;
                chain_luminance(&lit, HDR, i) - chain_luminance(&black, HDR, i)
            };
            let step = 1. / (255. * 12.92);
            assert!(
                gain(strip + size[1] / 128) > step,
                "lost the halo at {size:?}"
            );
            assert!(gain(size[1] / 2).abs() < step, "raised black at {size:?}");
        }
    }
}

// Plausible defect: a first downsample that weighs light by Karis weights
// and does not divide by the weights it applied, as Bevy 9d12036's and
// LearnOpenGL's do, so the brighter a region the less of it reaches the
// chain: a frame of level 100 at every texel left 15.83 in mip 0 and a
// frame of any level under 20, and the combined scene lost the bloom's
// share of that. Oracle: a weighted average of equal samples is the sample
// (Karis, "Tone mapping", 2013), whatever the weights and so at any
// exposure, and energy-conserving bloom of one level everywhere is that
// level everywhere. The levels are ones both chain formats hold exactly.
#[test]
fn uniform_light_keeps_its_level_through_the_first_downsample() {
    for mut rig in Rig::each() {
        for level in [0.5_f32, 100., 8192.] {
            for exposure in [1. / 64., 1., 128.] {
                let bloomed = rig.run(|_, _| [level; 3], exposure);
                let level = f64::from(level);
                for (name, values) in [("mip 0", &bloomed.mip0), ("combined", &bloomed.combined)] {
                    let [low, high] = range(values);
                    assert!(
                        low >= level * (1. - STORED) && high <= level * (1. + STORED),
                        "{:?}, level {level} exposed by {exposure}: {name} holds {low} to {high}",
                        rig.bloom.format
                    );
                }
            }
        }
    }
}

// Plausible defects: the Karis average dropped with its normalisation, so
// one texel far brighter than its neighbours (a firefly) blooms at its
// whole energy; the weights taken from each block's share of the filter, as
// Bevy's are, or from each sample, either of which changes what a lone
// texel leaves; or a block's samples paired wrongly. Oracle, by hand from
// the published definitions: Jimenez's 13 taps are five blocks of four
// samples, the four outer ones at 0.125 each and the inner one at 0.5
// ([COD] slide 153), and Karis's weighted average of them weighs each by
// 1 / (1 + luminance) of its mean, over the weights' sum. A texel of level
// h among black ones is one of four samples of the blocks it lies in,
// whose mean is h / 4 and weight w = 4 / (4 + h), the others' being 0 and
// 1. It is the centre tap of the pixel it lies under (in all four outer
// blocks) and an inner tap of its four diagonal neighbours (in the inner
// block), which hold
//   0.5 w (h / 4) / (0.5 w + 0.5) = h / (8 + h);
// an edge tap of the pixels two texels along an axis (two outer blocks),
//   0.25 w (h / 4) / (0.25 w + 0.75) = h / (16 + 3h);
// a corner tap of those two texels along both (one outer block),
//   0.125 w (h / 4) / (0.125 w + 0.875) = h / (32 + 7h);
// and under no tap of the other pixels, which hold the floor, Bevy's
// 0.0001. However bright the texel, those are under 1, 1/3 and 1/7, where
// the filter without weights gives 0.125 h under it: 125 for h = 1000.
#[test]
fn a_lone_bright_texel_blooms_by_its_blocks_karis_weights() {
    // h, h / (8 + h), h / (16 + 3h) and h / (32 + 7h).
    let cases = [
        (10_f32, [0.555_556, 0.217_391, 0.098_039]),
        (1000., [0.992_063, 0.331_565, 0.142_207]),
        (60000., [0.999_867, 0.333_304, 0.142_846]),
    ];
    // Where from the texel, and which of those it holds.
    let places = [
        ([0, 0], Some(0)),
        ([1, 1], Some(0)),
        ([-1, 1], Some(0)),
        ([1, -1], Some(0)),
        ([-1, -1], Some(0)),
        ([2, 0], Some(1)),
        ([-2, 0], Some(1)),
        ([0, 2], Some(1)),
        ([0, -2], Some(1)),
        ([2, 2], Some(2)),
        ([-2, 2], Some(2)),
        ([2, -2], Some(2)),
        ([-2, -2], Some(2)),
        ([1, 0], None),
        ([0, -1], None),
        ([2, 1], None),
        ([3, 0], None),
    ];
    for mut rig in Rig::each() {
        for (level, held) in cases {
            let written =
                rig.first_downsample([30, 200], level, 1., places.map(|(place, _)| place));
            for ((place, tap), actual) in places.into_iter().zip(written) {
                let expected = tap.map_or(0.0001, |tap| held[tap]);
                assert!(
                    (actual / expected - 1.).abs() <= STORED,
                    "{:?}, a texel of {level}: mip 0 {place:?} from it holds {actual}, not {expected}",
                    rig.bloom.format
                );
            }
        }
    }
}

// Plausible defect: the Karis weights taken from the scene's own values, or
// from the authored stops alone, while automatic exposure shows the frame
// far brighter or darker: lifted 7 stops, a texel shown 128 times over
// white among black ones would weigh as an ordinary one and bloom 15 times
// what a firefly may. Oracle, by hand as above with the luminance the
// frame shows, h e for a texel of h exposed by e: the pixel under the texel
// holds h / (8 + h e), so for h = 1 it is 1 / 136 at e = 128, 1 / 9 at 1
// and 64 / 513 at 1 / 64.
#[test]
fn the_karis_average_weighs_light_as_the_frame_exposes_it() {
    for mut rig in Rig::each() {
        for (exposure, expected) in [(128_f32, 1. / 136.), (1., 1. / 9.), (1. / 64., 64. / 513.)] {
            let [actual] = rig.first_downsample([30, 200], 1., exposure, [[0, 0]]);
            assert!(
                (actual / expected - 1.).abs() <= STORED,
                "{:?}, exposed by {exposure}: mip 0 under the texel holds {actual}, not {expected}",
                rig.bloom.format
            );
        }
    }
}

// Plausible defect: a floor fixed in scene units, or scaled by the authored
// stops alone: where automatic exposure lifts a dark frame 7 stops, a floor
// of 0.0001 in the scene is 0.0128 shown, and the bloom's share of it lifts
// black by six 8-bit codes. Oracle: the floor is Bevy's 0.0001 of the light
// the frame shows, so a black frame's mip 0 times the exposure is 0.0001 at
// any exposure. Darkened frames, whose floors both chain formats hold as
// normal numbers, are judged both ways; the 7-stop lift, whose floor
// Rg11b10Ufloat holds as its smallest step or as 0, from above.
#[test]
fn the_floor_is_one_level_of_the_light_the_frame_shows() {
    for mut rig in Rig::each() {
        for exposure in [1. / 64., 0.25, 1., 128.] {
            let bloomed = rig.run(|_, _| [0.; 3], exposure);
            let [low, high] = range(&bloomed.mip0).map(|value| value * f64::from(exposure));
            assert!(
                high <= 0.0001 * 1.25 && (exposure > 1. || low >= 0.0001 * 0.9),
                "{:?}, exposed by {exposure}: a black frame's mip 0 shows {low} to {high}",
                rig.bloom.format
            );
        }
    }
}

// Plausible defects: an exposure of 0 (a frame faded out by its stops)
// dividing the floor to infinity, or an infinite one times a black texel
// making the Karis weight NaN, either spreading through the chain into the
// combined scene; or a frame at the top of the scene colour's range written
// past the chain format's own, which a backend that rounds such a write to
// infinity (#464) would spread likewise and an upsample's blend turn to
// NaN. Oracles: RD-4's finite-output invariant in every mip and the
// combined scene; the largest finite value Rg11b10Ufloat's blue holds, 1.96875 ×
// 2^15 = 64512 (the least of both chain formats' ranges), which mip 0 never
// passes; and, the weighted average of equal samples being the sample at
// any weights, a level frame's mip 0 unchanged where the exposure is so
// great that every weight is all but nothing.
#[test]
fn the_chain_stays_finite_and_in_range_at_any_exposure() {
    let scene = |x: u32, y: u32| match (x % 8, y % 8) {
        (0, 0) => [60000.; 3],
        (4, _) => [0.; 3],
        _ => [0.3, 0.2, 0.1],
    };
    for mut rig in Rig::each() {
        for exposure in [0_f32, f32::MIN_POSITIVE, 1e30, f32::INFINITY] {
            let bloomed = rig.run(scene, exposure);
            assert_eq!(
                bloomed.non_finite, 0,
                "{:?}, exposed by {exposure}",
                rig.bloom.format
            );
            let [low, high] = range(&rig.run(|_, _| [0.5; 3], exposure).mip0);
            assert!(
                if exposure > 1. {
                    low >= 0.5 * (1. - STORED) && high <= 0.5 * (1. + STORED)
                } else {
                    high <= 64512.
                },
                "{:?}, exposed by {exposure}: a frame of 0.5 leaves mip 0 at {low} to {high}",
                rig.bloom.format
            );
        }
        let top = rig.run(|_, _| [65504.; 3], 1.);
        let [low, high] = range(&top.mip0);
        assert!(
            top.non_finite == 0 && low >= 64512. * (1. - STORED) && high <= 64512.,
            "{:?}: a frame at the scene colour's bound leaves mip 0 at {low} to {high}, {} non-finite",
            rig.bloom.format,
            top.non_finite
        );
    }
}

// Plausible defect: a pass of the chain left out of the `bloom` timing
// group, as every downsample after the first and every upsample was, so
// the group reported the first downsample alone and the rest of bloom's
// GPU time fell between the frame's groups. Oracle: the architecture's
// timing contract (every pass belongs to its stage's group) and the passes
// the algorithm makes over a chain of n levels: one write of each level
// going down and one of each but the coarsest coming back up, 2n - 1; the
// composite is the tone map's read of the scene, not a pass.
#[test]
fn every_pass_of_the_chain_is_in_the_bloom_timing_group() {
    let Some(gpu) = crate::test_support::device_choosing(|adapter| {
        crate::graphics_device::features(adapter)
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY)
    }) else {
        return;
    };
    let mut rig = Rig::on(gpu);
    let Some(mut timing) = crate::timing::GpuTiming::new(&rig.device, &rig.queue) else {
        eprintln!("skipping: the adapter has no timestamp queries");
        return;
    };
    let levels = rig.bloom.targets.mips.len() as u32;
    let _ = timing.begin_frame(&rig.device, &rig.queue);
    rig.encode(|_, _| [0.5; 3], 1., Some(&timing));
    timing.submitted(&rig.queue);
    // The frame's timings are read back once it completes, a resolve and a
    // map later, within a few polls.
    for _ in 0..8 {
        rig.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        if let Some(frame) = timing.begin_frame(&rig.device, &rig.queue).next_back() {
            let timed: Vec<_> = frame
                .passes
                .iter()
                .map(|group| (group.name, group.passes))
                .collect();
            assert_eq!(timed, [("bloom", 2 * levels - 1)]);
            return;
        }
    }
    panic!("the frame's timings did not complete");
}
