use super::*;
use crate::stages::post::inputs::pipeline;
use crate::stages::post::tests::exposure_texture;
use crate::test_support::{half, hdr_texture, read};

/// The looks `FILAMENT_AGX` gives outputs for, in its order.
const LOOKS: [AgxLook; 3] = [AgxLook::None, AgxLook::Punchy, AgxLook::Golden];

/// Linear sRGB inputs and Filament ef1a133's AgX of them with each of
/// `LOOKS` (`AgxLook::NONE`, `PUNCHY`, `GOLDEN`), as its FColorGrading
/// applies a custom `ToneMapper` with no adjustments on its non-FILMIC path
/// (`details/ColorGrading.cpp` 743-755 and 1068-1088: sRGB to Rec. 2020,
/// `AgxToneMapper`, Rec. 2020 to sRGB, saturate). Printed by a driver
/// compiled against Filament's own `filament/src/ToneMapper.cpp` and
/// `ColorSpaceUtils.h`, not by SGL3D's port, with its `agxLook` taking the
/// luminance its saturation pivots on after the slope and power instead of
/// before them, as ASC CDL 1.2 does (D-117); the same driver against the
/// unchanged file prints the previous table. `None` is Filament's
/// unchanged. Inputs are exact in binary16.
pub(in crate::stages::post) const FILAMENT_AGX: [([f32; 3], [[f32; 3]; 3]); 14] = [
    (
        [0., 0., 0.],
        [
            [0.000003, 0.000003, 0.000003],
            [0., 0., 0.],
            [0.000045, 0.000026, 0.],
        ],
    ),
    (
        [0.1875, 0.1875, 0.1875],
        [
            [0.221852, 0.221866, 0.221870],
            [0.130991, 0.130981, 0.130982],
            [0.404443, 0.237136, 0.001582],
        ],
    ),
    (
        [1., 1., 1.],
        [
            [0.582851, 0.582942, 0.582951],
            [0.482550, 0.482597, 0.482599],
            [0.875897, 0.513604, 0.003429],
        ],
    ),
    (
        [0.0078125, 0.0078125, 0.0078125],
        [
            [0.003786, 0.003785, 0.003785],
            [0.000538, 0.000538, 0.000538],
            [0.015579, 0.009133, 0.000061],
        ],
    ),
    (
        [4., 4., 4.],
        [
            [0.848942, 0.849088, 0.849087],
            [0.801719, 0.801821, 0.801800],
            [1., 0.693891, 0.004631],
        ],
    ),
    (
        [16., 16., 16.],
        [
            [0.960219, 0.960433, 0.960422],
            [0.946733, 0.946944, 0.946901],
            [1., 0.765781, 0.005111],
        ],
    ),
    (
        [1., 0., 0.],
        [
            [0.716378, 0.107100, 0.067093],
            [0.820679, 0.000791, 0.],
            [1., 0.092358, 0.],
        ],
    ),
    (
        [0., 1., 0.],
        [
            [0.236793, 0.577799, 0.131953],
            [0.041808, 0.525517, 0.],
            [0.424303, 0.544965, 0.],
        ],
    ),
    (
        [0., 0., 1.],
        [
            [0.034411, 0.135925, 0.721746],
            [0., 0.060527, 0.972835],
            [0.158834, 0.168556, 0.177463],
        ],
    ),
    (
        [0.5, 0.25, 0.0625],
        [
            [0.436684, 0.269598, 0.119957],
            [0.376712, 0.161227, 0.018846],
            [0.686601, 0.264453, 0.],
        ],
    ),
    (
        [0.03125, 0.3125, 2.5],
        [
            [0.218974, 0.443889, 0.877349],
            [0.036681, 0.338871, 1.],
            [0.446873, 0.430662, 0.107651],
        ],
    ),
    (
        [8., 3., 0.5],
        [
            [0.964025, 0.812540, 0.626392],
            [1., 0.746125, 0.442459],
            [1., 0.660255, 0.],
        ],
    ),
    (
        [0.0625, 0.0625, 0.375],
        [
            [0.083936, 0.121252, 0.397486],
            [0.015760, 0.054326, 0.407211],
            [0.211857, 0.148653, 0.081133],
        ],
    ),
    (
        [96., 64., 16.],
        [
            [0.960785, 0.961000, 0.961025],
            [0.947485, 0.947697, 0.947722],
            [1., 0.766142, 0.005120],
        ],
    ),
];

// Defects: a transposed or wrong AgX or colour-space matrix, a wrong log2
// range or sigmoid coefficient, a missing primaries conversion, an exposure
// applied after the curve instead of before it, a neutral grading that is
// not neutral, a look's wrong slope, power or saturation, a look applied
// outside the curve's output or a look sent as another, and a look's
// saturation pivoting on the luminance before its slope and power, which
// darkens or lightens a neutral grey. The oracle is Filament's own C++
// evaluated on the same inputs with each look; the second pass scales the
// inputs by 4 and exposes them by 1/4, which must tone map identically.
// Independently of that table: AgX keeps a neutral grey neutral (its inset,
// outset and primaries matrices' rows each sum to 1), so with the
// saturation pivoting on the graded grey itself, Punchy's slope of 1 and
// power of 1.35 leave the neutral output the no-look output to the power
// 1.35 (2.2 × 1.35 = 1.35 × 2.2 through the curve's linearisation).
#[test]
fn tone_maps_as_filaments_agx_with_each_look_after_the_exposure() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [FILAMENT_AGX.len() as u32, 1];
    let inputs = Inputs::new(&device);
    let mut tone_map = ToneMap::new(&device, &inputs, super::super::Output::texture(HDR), size);
    let output = target(&device, "tone map fixture output", size, HDR);
    let unread_bloom = target(&device, "tone map fixture bloom", [1, 1], HDR);
    let mut no_look = Vec::new();
    for (look_index, look) in LOOKS.into_iter().enumerate() {
        let grading = ColorGrading {
            agx_look: look,
            ..Default::default()
        };
        for (scale, multiplier) in [(1., 1.), (4., 0.25)] {
            let texels: Vec<_> = FILAMENT_AGX
                .iter()
                .map(|([r, g, b], _)| [r * scale, g * scale, b * scale, 1.])
                .collect();
            let hdr = hdr_texture(&device, &queue, size, &texels);
            let exposure = exposure_texture(&device, &queue, multiplier);
            let mut encoder = device.create_command_encoder(&Default::default());
            tone_map.encode(
                (&device, &crate::view::compile::Compiler::new(&device)),
                &queue,
                &mut encoder,
                &inputs,
                &hdr,
                &unread_bloom,
                &exposure,
                &grading,
                ToneMapping::Agx,
                Destination::Output {
                    capture: true,
                    output: &output,
                },
                None,
            );
            queue.submit([encoder.finish()]);
            let actual = read(&device, &queue, tone_map.tone_mapped().texture(), 8);
            if look == AgxLook::None {
                no_look = actual.clone();
            }
            if look == AgxLook::Punchy {
                for (index, (input, _)) in FILAMENT_AGX.iter().enumerate() {
                    if input[0] != input[1] || input[1] != input[2] {
                        continue;
                    }
                    for channel in 0..3 {
                        let value = half(&actual[index * 8 + channel * 2..]);
                        let neutral = half(&no_look[index * 8 + channel * 2..]).powf(1.35);
                        // Binary16 rounding of both outputs.
                        assert!(
                            (value - neutral).abs() <= 1.5e-3,
                            "Punchy grey {input:?}: channel {channel} is {value}, the no-look output to the power 1.35 {neutral}"
                        );
                    }
                }
            }
            for (index, (input, expected)) in FILAMENT_AGX.iter().enumerate() {
                let expected = expected[look_index];
                for channel in 0..3 {
                    let value = half(&actual[index * 8 + channel * 2..]);
                    // Binary16 output rounding plus single-precision evaluation.
                    assert!(
                        (value - expected[channel]).abs() <= 1.5e-3,
                        "{look:?} {input:?} x{scale} at exposure {multiplier}: channel {channel} is {value}, Filament {}",
                        expected[channel]
                    );
                }
            }
        }
    }
}

// Defect: the shadows-to-midtones crossfade uses highlights instead of
// shadows, producing a bright band when shadows have zero gain. The oracle
// is the section contract: a dark transition lies between black and neutral,
// and highlights cannot affect it. The same highlight change must brighten
// a highlight pixel, so the fixture also detects an ignored highlights gain.
// These comparisons exercise the real GPU pass without duplicating its
// weight formula or tone curve.
#[test]
fn dark_transition_blends_shadows_with_midtones_without_highlights() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    // Binary16-exact greys around both ends of the default dark crossfade,
    // plus a midtone and a highlight outside either crossfade.
    let greys = [
        0.,
        0.0625,
        0.099609375,
        0.10058594,
        0.15,
        0.2,
        0.2998047,
        0.30078125,
        0.5,
        0.875,
    ];
    let size = [greys.len() as u32, 1];
    let texels: Vec<_> = greys.iter().map(|&grey| [grey, grey, grey, 1.]).collect();
    let hdr = hdr_texture(&device, &queue, size, &texels);
    let inputs = Inputs::new(&device);
    let mut tone_map = ToneMap::new(&device, &inputs, super::super::Output::texture(HDR), size);
    let output = target(&device, "sectional grading output", size, HDR);
    let unread_bloom = target(&device, "sectional grading bloom", [1, 1], HDR);
    let exposure = exposure_texture(&device, &queue, 1.);
    let mut render = |grading: &ColorGrading| {
        let mut encoder = device.create_command_encoder(&Default::default());
        tone_map.encode(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &queue,
            &mut encoder,
            &inputs,
            &hdr,
            &unread_bloom,
            &exposure,
            grading,
            ToneMapping::Agx,
            Destination::Output {
                capture: true,
                output: &output,
            },
            None,
        );
        queue.submit([encoder.finish()]);
        read(&device, &queue, tone_map.tone_mapped().texture(), 8)
    };
    let neutral = render(&ColorGrading::default());
    let mut grading = ColorGrading::default();
    grading.shadows.gain = 0.;
    let darkened = render(&grading);
    grading.highlights.gain = 2.;
    let boosted_highlights = render(&grading);
    for channel in 0..3 {
        let value = |pixels: &[u8], index: usize| half(&pixels[index * 8 + channel * 2..]);
        let black = value(&neutral, 0);
        let transition = value(&darkened, 4);
        let midtones_only = value(&neutral, 4);
        assert!(
            transition > black + 0.01 && transition < midtones_only - 0.01,
            "channel {channel}: grey 0.15 must lie between shadow output {black} and midtone output {midtones_only}, got {transition}"
        );
        for (index, grey) in greys.iter().enumerate().take(9) {
            assert!(
                (value(&darkened, index) - value(&boosted_highlights, index)).abs() < 1.5e-3,
                "channel {channel}: highlights changed dark/midtone grey {grey}"
            );
        }
        // A sub-0.001 input change across a boundary must not cause the
        // visible output jump a wrong section introduces.
        for (below, above) in [(2, 3), (6, 7)] {
            assert!(
                (value(&darkened, above) - value(&darkened, below)).abs() < 0.005,
                "channel {channel}: grading jumps across greys {} and {}",
                greys[below],
                greys[above]
            );
        }
        assert!(
            value(&boosted_highlights, 9) > value(&darkened, 9) + 0.05,
            "channel {channel}: highlight gain must brighten the highlight pixel"
        );
    }
}

// Defects: a midtone range narrower than the two crossfades' 0.2, whose
// crossfades then overlap, so highlights' weight jumps from 0 to a half at
// `midtones_end` (a highlight gain of 2 brightens a grey a quarter at once
// there); and a section's gamma of 0, whose exponent 1 / gamma is infinite:
// a graded 1 then reads NaN where pow is exp2 of y × log2 x (0 × infinity;
// Metal's pow gives 1, so there only a backend's own pow exposes the
// missing floor on gamma), and a graded 2 infinity, which the curves turn
// into NaN on every backend. The oracles are continuity, and
// the ASC CDL's limit as gamma falls to 0: (colour × gain + lift)^(1 /
// gamma) of a lift of 1 with no gain stays 1, and of a lift of 2 grows past
// any bound, which the tone map shows as the scene's brightest value, as it
// does an infinite scene texel. Steps of 0.35 / 256 in grey change a
// continuously graded output by under 0.01 here.
#[test]
fn narrow_midtones_blend_continuously_and_a_zero_gamma_is_its_limit() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    const SWEEP: usize = 256;
    let mut greys: Vec<f32> = (0..SWEEP)
        .map(|index| 0.3 + 0.35 * index as f32 / SWEEP as f32)
        .collect();
    // A shadow grey, then the references: 1 and the scene's bound.
    greys.extend([0.03125, 1., 65504.]);
    let size = [greys.len() as u32, 1];
    let texels: Vec<_> = greys.iter().map(|&grey| [grey, grey, grey, 1.]).collect();
    let hdr = hdr_texture(&device, &queue, size, &texels);
    let inputs = Inputs::new(&device);
    let mut tone_map = ToneMap::new(&device, &inputs, super::super::Output::texture(HDR), size);
    let output = target(&device, "narrow midtones output", size, HDR);
    let unread_bloom = target(&device, "narrow midtones bloom", [1, 1], HDR);
    let exposure = exposure_texture(&device, &queue, 1.);
    let mut render = |grading: &ColorGrading| {
        let mut encoder = device.create_command_encoder(&Default::default());
        tone_map.encode(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &queue,
            &mut encoder,
            &inputs,
            &hdr,
            &unread_bloom,
            &exposure,
            grading,
            ToneMapping::KhronosPbrNeutral,
            Destination::Output {
                capture: true,
                output: &output,
            },
            None,
        );
        queue.submit([encoder.finish()]);
        read(&device, &queue, tone_map.tone_mapped().texture(), 8)
    };
    let value =
        |pixels: &[u8], index: usize, channel: usize| half(&pixels[index * 8 + channel * 2..]);

    let mut narrow = ColorGrading::default();
    narrow.global.midtones_start = 0.4;
    narrow.global.midtones_end = 0.5;
    narrow.highlights.gain = 2.;
    let graded = render(&narrow);
    let neutral = render(&ColorGrading::default());
    for channel in 0..3 {
        for index in 1..SWEEP {
            let step = (value(&graded, index, channel) - value(&graded, index - 1, channel)).abs();
            assert!(
                step < 0.03,
                "channel {channel}: narrow midtones jump {step} between greys {} and {}",
                greys[index - 1],
                greys[index]
            );
        }
        // The highlight gain still acts above the range.
        assert!(
            value(&graded, SWEEP - 1, channel) > value(&neutral, SWEEP - 1, channel) + 0.05,
            "channel {channel}: highlight gain must brighten grey {}",
            greys[SWEEP - 1]
        );
    }

    let (shadow, one, bound) = (SWEEP, SWEEP + 1, SWEEP + 2);
    for (lift, reference) in [(1., one), (2., bound)] {
        let mut zero_gamma = ColorGrading::default();
        zero_gamma.shadows.gamma = 0.;
        zero_gamma.shadows.gain = 0.;
        zero_gamma.shadows.lift = lift;
        let graded = render(&zero_gamma);
        for channel in 0..3 {
            let (actual, expected) = (
                value(&graded, shadow, channel),
                value(&neutral, reference, channel),
            );
            assert!(
                (actual - expected).abs() <= 1.5e-3,
                "channel {channel}: a zero shadow gamma with lift {lift} gives {actual}, grey {} {expected}",
                greys[reference]
            );
        }
    }
}

/// The 8-bit sRGB code value, unrounded, of linear `value`, by the sRGB
/// transfer function.
fn srgb_code(value: f64) -> f64 {
    let encoded = if value <= 0.0031308 {
        12.92 * value
    } else {
        1.055 * value.powf(1. / 2.4) - 0.055
    };
    255. * encoded.clamp(0., 1.)
}

// Defects: no dither, so a gradient bands, every pixel of a column rounding
// alike; a dither too strong, that strays more than a code value; and a
// dither only the direct or only the captured path applies; and an output
// whose format stores what is written (a browser canvas's `Rgba8Unorm`)
// given linear colour, dark and crushed. The oracle is the undithered
// tone-mapped scene the capture writes and the sRGB transfer function, at
// the GPU's 8-bit sRGB encoding or as stored: for an sRGB and a plain
// 8-bit output alike, on both paths each output code stays within a code
// value and a half of its exact code, and down each column of a horizontal
// gradient the outputs average to that exact code, not to its rounding as
// undithered output does.
#[test]
fn dithering_breaks_8_bit_banding_into_bounded_noise() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
    ] {
        dithers_into(&device, &queue, format);
    }
}

/// `dithering_breaks_8_bit_banding_into_bounded_noise` for an output of
/// `format`.
fn dithers_into(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) {
    let (device, queue) = (device.clone(), queue.clone());
    let size = [256, 64];
    let inputs = Inputs::new(&device);
    let mut tone_map = ToneMap::new(
        &device,
        &inputs,
        super::super::Output::texture(format),
        size,
    );
    let unread_bloom = target(&device, "dither fixture bloom", [1, 1], HDR);
    let exposure = exposure_texture(&device, &queue, 1.);
    // Mid greys spanning about eight codes, so most columns fall between two.
    let texels: Vec<_> = (0..size[1])
        .flat_map(|_| {
            (0..size[0]).map(|x| {
                let grey = 0.18 + 0.04 * x as f32 / size[0] as f32;
                [grey, grey, grey, 1.]
            })
        })
        .collect();
    let hdr = hdr_texture(&device, &queue, size, &texels);
    let mut undithered = Vec::new();
    let mut present = |capture: bool| {
        let output = target(&device, "dither fixture output", size, format);
        let mut encoder = device.create_command_encoder(&Default::default());
        tone_map.encode(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &queue,
            &mut encoder,
            &inputs,
            &hdr,
            &unread_bloom,
            &exposure,
            &ColorGrading::default(),
            ToneMapping::default(),
            Destination::Output {
                capture,
                output: &output,
            },
            None,
        );
        queue.submit([encoder.finish()]);
        if capture {
            undithered = read(&device, &queue, tone_map.tone_mapped().texture(), 8);
        }
        read(&device, &queue, output.texture(), 4)
    };
    let outputs = [("captured", present(true)), ("direct", present(false))];
    assert!(
        tone_map.tone_mapped.is_none(),
        "direct presentation releases capture"
    );
    let exact: Vec<f64> = undithered
        .chunks_exact(8)
        .flat_map(|texel| (0..3).map(|channel| srgb_code(f64::from(half(&texel[channel * 2..])))))
        .collect();
    let width = size[0] as usize;
    let rows = f64::from(size[1]);
    // The mean over the columns and channels of each column's mean error.
    let banding = |error: &dyn Fn(usize) -> f64| {
        let mut columns = vec![0.; width * 3];
        for index in 0..exact.len() {
            let (pixel, channel) = (index / 3, index % 3);
            columns[pixel % width * 3 + channel] += error(index) / rows;
        }
        columns.iter().map(|mean| mean.abs()).sum::<f64>() / columns.len() as f64
    };
    let rounded = banding(&|index| exact[index].round() - exact[index]);
    for (path, output) in &outputs {
        let code = |index: usize| f64::from(output[index / 3 * 4 + index % 3]);
        for (index, exact) in exact.iter().enumerate() {
            assert!(
                (code(index) - exact).abs() < 1.5,
                "{format:?} {path}: pixel {} channel {}: code {} for exact {exact}",
                index / 3,
                index % 3,
                code(index)
            );
        }
        let dithered = banding(&|index| code(index) - exact[index]);
        eprintln!(
            "{format:?} {path}: mean column error dithered {dithered}, rounded {rounded} code values"
        );
        assert!(
            dithered < 0.25 * rounded,
            "{format:?} {path}: columns average {dithered} code values from exact, rounding {rounded}"
        );
    }
}

// Defects: a dither for an output whose attachment encodes sRGB itself
// taken through a 2.2 power instead of the sRGB transfer, which in the dark
// toe, where the transfer is linear (12.92 × the colour), shrinks half a
// code either way to a fifth to two thirds of that, so shadows band; and
// one that strays past half a code. The oracle is the sRGB transfer
// function applied, in f64, to the undithered tone-mapped scene the
// capture writes and to the dithered linear colour handed to the
// attachment: each pixel's dither is at most half a code either way, and
// down each column of a dark gradient it spans nearly a whole code. A float
// output takes the shader's branch for an attachment that encodes sRGB
// (its stored values are linear), so it exposes the colour such an
// attachment receives before its own encoding and rounding: an 8-bit sRGB
// readback cannot, as Apple's M-series attachments encode the toe in steps
// of about 0.8 of a code (measured on an M5).
#[test]
fn hardware_srgb_dither_spans_half_a_code_either_way_in_the_dark_toe() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [256, 64];
    let inputs = Inputs::new(&device);
    let mut tone_map = ToneMap::new(&device, &inputs, super::super::Output::texture(HDR), size);
    let unread_bloom = target(&device, "dark dither bloom", [1, 1], HDR);
    let exposure = exposure_texture(&device, &queue, 1.);
    // Greys the default curve (Khronos PBR Neutral, 6.25 × the grey squared
    // below 0.08) takes to display-linear 0.0001 to 0.002, codes 0.3 to 6.6.
    let texels: Vec<_> = (0..size[1])
        .flat_map(|_| {
            (0..size[0]).map(|x| {
                let grey = 0.004 + 0.0139 * x as f32 / size[0] as f32;
                [grey, grey, grey, 1.]
            })
        })
        .collect();
    let hdr = hdr_texture(&device, &queue, size, &texels);
    let output = target(&device, "dark dither output", size, HDR);
    let mut encoder = device.create_command_encoder(&Default::default());
    tone_map.encode(
        (&device, &crate::view::compile::Compiler::new(&device)),
        &queue,
        &mut encoder,
        &inputs,
        &hdr,
        &unread_bloom,
        &exposure,
        &ColorGrading::default(),
        ToneMapping::default(),
        Destination::Output {
            capture: true,
            output: &output,
        },
        None,
    );
    queue.submit([encoder.finish()]);
    let undithered = read(&device, &queue, tone_map.tone_mapped().texture(), 8);
    let dithered = read(&device, &queue, output.texture(), 8);
    let code = |texels: &[u8], index: usize| {
        srgb_code(f64::from(half(&texels[index / 3 * 8 + index % 3 * 2..])))
    };
    let width = size[0] as usize;
    // Each column's least and greatest dither, by channel.
    let mut spans = vec![(f64::INFINITY, f64::NEG_INFINITY); width * 3];
    for index in 0..undithered.len() / 8 * 3 {
        let exact = code(&undithered, index);
        let dither = code(&dithered, index) - exact;
        // Binary16 rounding of both colours: under 0.007 of a code up to
        // linear 0.002, half a binary16 step being 2^-20 there.
        assert!(
            dither.abs() <= 0.507,
            "pixel {} channel {}: dithered {dither} codes from exact {exact}",
            index / 3,
            index % 3
        );
        let span = &mut spans[index / 3 % width * 3 + index % 3];
        *span = (span.0.min(dither), span.1.max(dither));
    }
    for (column, (low, high)) in spans.iter().enumerate() {
        let exact = code(&undithered, column);
        // A colour under half a code dithers down to 0 at most.
        let reach = if exact < 0.5 { exact + 0.5 } else { 1. };
        assert!(
            high - low >= 0.9 * reach,
            "column {} channel {}: dither spans {} codes about exact {exact}",
            column / 3,
            column % 3,
            high - low
        );
    }
}

// Defects: an SDR surface in its non-sRGB 8-bit format (D-143's
// presentation path) given linear colour, so it shows dark and crushed;
// given encoded colour undithered, so the dark toe bands; or dithered
// outside the exact sRGB encoding, so the bands stay. The oracle is the sRGB
// transfer function applied, in f64, to the undithered tone-mapped scene the
// capture writes: over a dark ramp of codes 0.3 to 6.6, every stored code is
// within a code of exact, and down each column the codes average to exact
// within 0.05 of a code, a fifth of the 0.26 undithered rounding averages.
// An Apple M5 measures 0.011 there, where its `Bgra8UnormSrgb` surface,
// whose attachment encodes the toe in steps of about 0.8 of a code, averages
// 0.20 with the same dither (#1005); that one is printed, not asserted, as
// other GPUs encode it exactly.
#[test]
fn a_non_srgb_surface_presents_the_dark_toe_dithered_to_its_exact_codes() {
    use super::super::Output;
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [256, 64];
    let surface = |format| wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: size[0],
        height: size[1],
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::Opaque,
        view_formats: vec![],
    };
    // What a macOS window's surface lists for its 8-bit formats.
    let formats = [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ];
    let capabilities = wgpu::SurfaceCapabilities {
        formats: formats.to_vec(),
        format_capabilities: formats
            .iter()
            .map(|&format| wgpu::SurfaceFormatCapabilities {
                format,
                color_spaces: wgpu::SurfaceColorSpaces::SRGB,
            })
            .collect(),
        present_modes: vec![wgpu::PresentMode::Fifo],
        alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
        usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
    };
    let backend = device.adapter_info().backend;
    let inputs = Inputs::new(&device);
    let unread_bloom = target(&device, "dark toe bloom", [1, 1], HDR);
    let exposure = exposure_texture(&device, &queue, 1.);
    // Greys the default curve (Khronos PBR Neutral, 6.25 × the grey squared
    // below 0.08) takes to display-linear 0.0001 to 0.002, codes 0.3 to 6.6.
    let texels: Vec<_> = (0..size[1])
        .flat_map(|_| {
            (0..size[0]).map(|x| {
                let grey = 0.004 + 0.0139 * x as f32 / size[0] as f32;
                [grey, grey, grey, 1.]
            })
        })
        .collect();
    let hdr = hdr_texture(&device, &queue, size, &texels);
    let width = size[0] as usize;
    let rows = f64::from(size[1]);
    // The mean over the columns and channels of each column's mean error,
    // and the stored codes, of a surface of `format`.
    let present = |format| {
        let output = Output::surface(&surface(format), &capabilities, backend)
            .expect("an 8-bit surface in sRGB is supported");
        let mut tone_map = ToneMap::new(&device, &inputs, output, size);
        let stored = target(&device, "dark toe surface", size, format);
        let mut encoder = device.create_command_encoder(&Default::default());
        tone_map.encode(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &queue,
            &mut encoder,
            &inputs,
            &hdr,
            &unread_bloom,
            &exposure,
            &ColorGrading::default(),
            ToneMapping::default(),
            Destination::Output {
                capture: true,
                output: &stored,
            },
            None,
        );
        queue.submit([encoder.finish()]);
        let exact: Vec<f64> = read(&device, &queue, tone_map.tone_mapped().texture(), 8)
            .chunks_exact(8)
            .flat_map(|texel| {
                (0..3).map(|channel| srgb_code(f64::from(half(&texel[channel * 2..]))))
            })
            .collect();
        // BGRA in memory.
        let codes: Vec<f64> = read(&device, &queue, stored.texture(), 4)
            .chunks_exact(4)
            .flat_map(|texel| [texel[2], texel[1], texel[0]].map(f64::from))
            .collect();
        let banding = |error: &dyn Fn(usize) -> f64| {
            let mut columns = vec![0.; width * 3];
            for index in 0..exact.len() {
                columns[index / 3 % width * 3 + index % 3] += error(index) / rows;
            }
            columns.iter().map(|mean| mean.abs()).sum::<f64>() / columns.len() as f64
        };
        (
            banding(&|index| codes[index] - exact[index]),
            banding(&|index| exact[index].round() - exact[index]),
            codes
                .iter()
                .zip(&exact)
                .map(|(code, exact)| (code - exact).abs())
                .fold(0., f64::max),
        )
    };
    let (dithered, rounded, worst) = present(wgpu::TextureFormat::Bgra8Unorm);
    let (hardware, ..) = present(wgpu::TextureFormat::Bgra8UnormSrgb);
    eprintln!(
        "{backend:?} {}: dark toe's mean column error: Bgra8Unorm {dithered}, \
         Bgra8UnormSrgb {hardware}, undithered rounding {rounded} code values",
        device.adapter_info().name
    );
    assert!(
        worst < 1.,
        "a stored code strays {worst} code values from exact"
    );
    assert!(
        dithered < 0.05 && dithered < 0.2 * rounded,
        "columns average {dithered} code values from exact, rounding {rounded}"
    );
}

// Defects: a negative remainder passed to HSV-to-RGB, limiting the public
// angle to one turn, or silently skipping hue rotation. The oracle is the
// HSV colour wheel: rotating red by -4 radians gives (0, 1, 0.180281366),
// with cyclic channel permutations for green and blue; grey stays grey.
// Values independently evaluated with Python's standard-library colorsys
// (rgb_to_hsv, then hsv_to_rgb at (h - 4 / math.tau) % 1).
// Rendering these known colours with zero hue retains the actual tone-map
// curve without copying its formula or pinning its implementation's output.
#[test]
fn negative_hue_rotations_wrap_like_positive_and_multiple_turns() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let original = [
        [1., 0., 0., 1.],
        [0., 1., 0., 1.],
        [0., 0., 1., 1.],
        [0.5, 0.5, 0.5, 1.],
    ];
    let rotated = [
        [0., 1., 0.18028137, 1.],
        [0.18028137, 0., 1., 1.],
        [1., 0.18028137, 0., 1.],
        [0.5, 0.5, 0.5, 1.],
    ];
    let size = [original.len() as u32, 1];
    let inputs = Inputs::new(&device);
    let mut tone_map = ToneMap::new(&device, &inputs, super::super::Output::texture(HDR), size);
    let output = target(&device, "hue fixture output", size, HDR);
    let unread_bloom = target(&device, "hue fixture bloom", [1, 1], HDR);
    let exposure = exposure_texture(&device, &queue, 1.);
    let mut observe = |texels: &[[f32; 4]], hue| {
        let hdr = hdr_texture(&device, &queue, size, texels);
        let mut grading = ColorGrading::default();
        grading.global.hue = hue;
        let mut encoder = device.create_command_encoder(&Default::default());
        tone_map.encode(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &queue,
            &mut encoder,
            &inputs,
            &hdr,
            &unread_bloom,
            &exposure,
            &grading,
            ToneMapping::default(),
            Destination::Output {
                capture: true,
                output: &output,
            },
            None,
        );
        queue.submit([encoder.finish()]);
        read(&device, &queue, tone_map.tone_mapped().texture(), 8)
    };
    let expected = observe(&rotated, 0.);
    let tau = std::f32::consts::TAU;
    let positive = observe(&original, tau - 4.);
    let assert_matches = |hue, actual: &[u8], reference: &[u8]| {
        for (pixel, input) in original.iter().enumerate() {
            for channel in 0..3 {
                let offset = pixel * 8 + channel * 2;
                let value = half(&actual[offset..]);
                let reference = half(&reference[offset..]);
                // Binary16 input/output rounding and f32 angle evaluation.
                assert!(
                    (value - reference).abs() <= 1.5e-3,
                    "hue {hue}, {input:?}, channel {channel}: {value}, expected {reference}"
                );
            }
        }
    };
    assert_matches(tau - 4., &positive, &expected);
    for hue in [-4., -4. - 4. * tau, -4. + 4. * tau] {
        assert_matches(hue, &observe(&original, hue), &positive);
    }
}

/// Three.js r185's GLSL ACESFilmicToneMapping and Khronos 180b1a7's original
/// PBRNeutralToneMapping, compiled unchanged as C++ with vector/matrix
/// arithmetic adapters (column-major matrices), exposure 1. Inputs are
/// exactly representable in binary16. Outputs: ACES, then Khronos.
const REFERENCE_TONE_MAPS: [([f32; 3], [[f32; 3]; 2]); 14] = [
    ([0., 0., 0.], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    (
        [0.1875, 0.1875, 0.1875],
        [[0.2241933, 0.2241933, 0.224191], [0.1475, 0.1475, 0.1475]],
    ),
    (
        [1., 1., 1.],
        [
            [0.7633975, 0.7633975, 0.7633898],
            [0.8690909, 0.8690909, 0.8690909],
        ],
    ),
    (
        [0.0078125, 0.0078125, 0.0078125],
        [
            [0.0016362, 0.0016362, 0.0016362],
            [0.0003815, 0.0003815, 0.0003815],
        ],
    ),
    (
        [4., 4., 4.],
        [
            [0.9522368, 0.9522368, 0.9522272],
            [0.9832557, 0.9832557, 0.9832557],
        ],
    ),
    (
        [16., 16., 16.],
        [[1.0, 1.0, 1.0], [0.9962693, 0.9962693, 0.9962693]],
    ),
    (
        [1., 0., 0.],
        [
            [0.9573335, 0.0053237, 0.0071577],
            [0.88, 0.0155599, 0.0155599],
        ],
    ),
    (
        [0., 1., 0.],
        [
            [0.2933593, 0.7746073, 0.0994339],
            [0.0155599, 0.88, 0.0155599],
        ],
    ),
    (
        [0., 0., 1.],
        [[0.0, 0.0, 0.7728295], [0.0155599, 0.0155599, 0.88]],
    ),
    (
        [0.5, 0.25, 0.0625],
        [
            [0.569051, 0.320237, 0.0755992],
            [0.4619141, 0.2119141, 0.0244141],
        ],
    ),
    (
        [0.03125, 0.3125, 2.5],
        [
            [0.2203957, 0.4095683, 0.9335145],
            [0.1806332, 0.270622, 0.9705349],
        ],
    ),
    (
        [8., 3., 0.5],
        [
            [1.0, 0.9370266, 0.7615185],
            [0.9922581, 0.6875009, 0.5351223],
        ],
    ),
    (
        [0.0625, 0.0625, 0.375],
        [
            [0.0455845, 0.0476884, 0.4286713],
            [0.0244141, 0.0244141, 0.3369141],
        ],
    ),
    (
        [96., 64., 16.],
        [[1.0, 1.0, 1.0], [0.9993965, 0.9775342, 0.9447407]],
    ),
];

// Defects: wrong default transform, transposed ACES matrix, missing ACES
// viewing scale, incorrect Khronos highlight knee/desaturation, nonneutral
// grading, and exposure applied twice or after mapping. Independent upstream
// GLSL outputs expose those errors; Rust types cannot establish GPU colours.
#[test]
fn aces_and_default_khronos_match_original_upstream_glsl() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [REFERENCE_TONE_MAPS.len() as u32, 1];
    let inputs = Inputs::new(&device);
    let mut mapper = ToneMap::new(&device, &inputs, super::super::Output::texture(HDR), size);
    let output = target(&device, "reference tone-map output", size, HDR);
    let bloom = target(&device, "unused reference bloom", [1, 1], HDR);
    for (index, mapping) in [ToneMapping::AcesFilmic, ToneMapping::default()]
        .into_iter()
        .enumerate()
    {
        for (scale, multiplier) in [(1., 1.), (4., 0.25)] {
            let texels: Vec<_> = REFERENCE_TONE_MAPS
                .iter()
                .map(|(v, _)| [v[0] * scale, v[1] * scale, v[2] * scale, 1.])
                .collect();
            let hdr = hdr_texture(&device, &queue, size, &texels);
            let exposure = exposure_texture(&device, &queue, multiplier);
            let mut encoder = device.create_command_encoder(&Default::default());
            mapper.encode(
                (&device, &crate::view::compile::Compiler::new(&device)),
                &queue,
                &mut encoder,
                &inputs,
                &hdr,
                &bloom,
                &exposure,
                &ColorGrading::default(),
                mapping,
                Destination::Output {
                    capture: true,
                    output: &output,
                },
                None,
            );
            queue.submit([encoder.finish()]);
            let actual = read(&device, &queue, mapper.tone_mapped().texture(), 8);
            for (pixel, (input, expected)) in REFERENCE_TONE_MAPS.iter().enumerate() {
                for channel in 0..3 {
                    let value = half(&actual[pixel * 8 + channel * 2..]);
                    assert!(
                        (value - expected[index][channel]).abs() <= 1.5e-3,
                        "{mapping:?} {input:?} x{scale}, exposure {multiplier}: channel {channel} {value}, upstream {}",
                        expected[index][channel]
                    );
                }
            }
        }
    }
}

// Defects: browser offscreen floats encoded as canvas pixels (double transfer
// during composition), float canvas outputs missing transfer, or explicit sRGB
// versus linear surface spaces ignored. Independent IEC 61966-2-1 encoding of
// known display-linear patches and the GPU sRGB attachment are the oracle.
#[test]
fn float_composition_and_surface_outputs_apply_one_display_transfer() {
    use super::super::Output;
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let patches = [
        [0., 0., 0., 1.],
        [0.1875, 0.1875, 0.1875, 1.],
        [1., 1., 1., 1.],
        [0.5, 0.125, 0.03125, 1.],
        [0.03125, 0.5, 0.125, 1.],
        [0.125, 0.03125, 0.5, 1.],
    ];
    let size = [patches.len() as u32, 1];
    let inputs = Inputs::new(&device);
    let bloom = target(&device, "unused transfer bloom", [1, 1], HDR);
    let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label:Some("composition samples unchanged"),
        source:wgpu::ShaderSource::Wgsl((crate::shading::compose(&[&inputs::INPUTS])+
            "\n@fragment fn composite(i:Output)->@location(0) vec4<f32> {return textureLoad(scene,vec2<i32>(i.position.xy),0);}").into()),
    });
    let surface = |space| wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format: HDR,
        color_space: space,
        width: size[0],
        height: size[1],
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::Opaque,
        view_formats: vec![],
    };
    let capabilities = |spaces| wgpu::SurfaceCapabilities {
        formats: vec![HDR],
        format_capabilities: vec![wgpu::SurfaceFormatCapabilities {
            format: HDR,
            color_spaces: spaces,
        }],
        present_modes: vec![wgpu::PresentMode::Fifo],
        alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
        usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
    };
    let linear_caps = capabilities(
        wgpu::SurfaceColorSpaces::SRGB | wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
    );
    let srgb_caps = capabilities(wgpu::SurfaceColorSpaces::SRGB);
    // The sink's format follows the compositor's documented transfer, never
    // the encoding flag returned by the implementation under test.
    for (name, boundary, sink_format) in [
        (
            "float texture",
            Output::texture(HDR),
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ),
        (
            "native Auto float",
            Output::surface(
                &surface(wgpu::SurfaceColorSpace::Auto),
                &linear_caps,
                wgpu::Backend::Metal,
            )
            .unwrap(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ),
        (
            "native Auto float sRGB fallback",
            Output::surface(
                &surface(wgpu::SurfaceColorSpace::Auto),
                &srgb_caps,
                wgpu::Backend::Vulkan,
            )
            .unwrap(),
            wgpu::TextureFormat::Rgba8Unorm,
        ),
        (
            "browser Auto float",
            Output::surface(
                &surface(wgpu::SurfaceColorSpace::Auto),
                &linear_caps,
                wgpu::Backend::BrowserWebGpu,
            )
            .unwrap(),
            wgpu::TextureFormat::Rgba8Unorm,
        ),
        (
            "explicit sRGB float",
            Output::surface(
                &surface(wgpu::SurfaceColorSpace::Srgb),
                &linear_caps,
                wgpu::Backend::Metal,
            )
            .unwrap(),
            wgpu::TextureFormat::Rgba8Unorm,
        ),
        (
            "explicit extended sRGB",
            Output::surface(
                &surface(wgpu::SurfaceColorSpace::ExtendedSrgb),
                &linear_caps,
                wgpu::Backend::BrowserWebGpu,
            )
            .unwrap(),
            wgpu::TextureFormat::Rgba8Unorm,
        ),
        (
            "explicit linear float",
            Output::surface(
                &surface(wgpu::SurfaceColorSpace::ExtendedSrgbLinear),
                &linear_caps,
                wgpu::Backend::Metal,
            )
            .unwrap(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ),
    ] {
        let mut mapper = ToneMap::new(&device, &inputs, boundary, size);
        mapper.hold_capture(&device);
        queue.write_texture(
            mapper.tone_mapped().texture().as_image_copy(),
            &patches
                .iter()
                .flat_map(|p| {
                    p.iter()
                        .flat_map(|v| crate::test_support::to_half(*v).to_le_bytes())
                })
                .collect::<Vec<_>>(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 8),
                rows_per_image: Some(1),
            },
            mapper.tone_mapped().texture().size(),
        );
        let intermediate = target(&device, name, size, HDR);
        let sink = target(&device, "composition surface sink", size, sink_format);
        let composite = pipeline(
            &crate::view::compile::Creator::now(&device),
            &[Some(inputs.layout())],
            &shader,
            "composite",
            &[sink_format],
            (None, &[]),
        )
        .now();
        let mut encoder = device.create_command_encoder(&Default::default());
        mapper.present_output(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &mut encoder,
            &inputs,
            &bloom,
            &intermediate,
            None,
        );
        let group = inputs.group(&device, &intermediate, &bloom);
        draw(
            &mut encoder,
            &composite,
            &group,
            &sink,
            "float composed to display",
            None,
        );
        queue.submit([encoder.finish()]);
        let actual = read(&device, &queue, sink.texture(), 4);
        for (pixel, patch) in patches.iter().enumerate() {
            for channel in 0..3 {
                let expected = srgb_code(f64::from(patch[channel]));
                assert!(
                    (f64::from(actual[pixel * 4 + channel]) - expected).abs() <= 1.5,
                    "{name}: patch {patch:?} channel {channel}: code {}, IEC sRGB {expected}",
                    actual[pixel * 4 + channel]
                );
            }
        }
    }
}
