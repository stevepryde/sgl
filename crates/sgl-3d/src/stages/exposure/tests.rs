use super::*;
use crate::frame_input::CompensationCurve;
use crate::test_support::{hdr_texture, read};

/// The histogram `exposure` accumulated, read without averaging it.
fn histogram_of(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    exposure: &mut Exposure,
    frame: &wgpu::TextureView,
    automatic: &AutoExposure,
) -> Vec<u32> {
    let meter = exposure
        .metering
        .get(
            &crate::view::compile::Compiler::new(device),
            "auto exposure",
            || Meter::new,
        )
        .unwrap();
    meter.upload(
        queue,
        Metering {
            automatic,
            stops: 0.,
            delta_time: 0.,
            reset: true,
        },
    );
    let group = meter.group(device, frame, &exposure.exposure_view);
    let size = frame.texture().size();
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("histogram readback"),
        size: 64 * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &group, &[]);
        pass.set_pipeline(&meter.histogram_pipeline);
        pass.dispatch_workgroups(
            size.width.div_ceil(HISTOGRAM_TILE_SIZE),
            size.height.div_ceil(HISTOGRAM_TILE_SIZE),
            1,
        );
    }
    encoder.copy_buffer_to_buffer(&meter.histogram, 0, &readback, 0, 64 * 4);
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    bytemuck::cast_slice(&readback.get_mapped_range(..).unwrap()).to_vec()
}

/// One frame of auto exposure of `frame`; returns the correction in stops.
fn adapt(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    exposure: &mut Exposure,
    frame: &wgpu::TextureView,
    metering: Metering<'_>,
) -> f32 {
    let mut encoder = device.create_command_encoder(&Default::default());
    exposure.meter(
        (device, &crate::view::compile::Compiler::new(device)),
        queue,
        &mut encoder,
        frame,
        metering,
        None,
    );
    queue.submit([encoder.finish()]);
    let multiplier: f32 = bytemuck::pod_read_unaligned(&read(device, queue, &exposure.exposure, 4));
    multiplier.log2() - metering.stops
}

/// Half a histogram bin in stops, the most a uniform frame's metered average
/// may miss its luminance by, with room for f32 rounding.
const HALF_BIN: f32 = (MAX_LOG_LUMINANCE - MIN_LOG_LUMINANCE) / 62. / 2. + 1e-4;

/// The log2 luminance at the middle of in-range bin `bin` (1 to 62), from
/// the histogram's layout: 62 equal bins over the range above the near-black
/// bin 0.
fn bin_middle(bin: u32) -> f32 {
    MIN_LOG_LUMINANCE + (MAX_LOG_LUMINANCE - MIN_LOG_LUMINANCE) * (bin as f32 - 0.5) / 62.
}

/// A grey frame of `luminance`.
fn grey(device: &wgpu::Device, queue: &wgpu::Queue, luminance: f32) -> wgpu::TextureView {
    hdr_texture(
        device,
        queue,
        [64, 64],
        &[[luminance, luminance, luminance, 1.]; 64 * 64],
    )
}

// Defect: counting near-black pixels at the histogram minimum pulls the
// average down and overexposes the lit half by about four stops. The oracle
// is the remaining half's physical luminance, 1 (log2 0), within a bin.
#[test]
fn near_black_pixels_do_not_pull_down_the_lit_average() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let automatic = AutoExposure::default();
    for dark in [0., 1. / 1024.] {
        let texels: Vec<_> = (0..64 * 64)
            .map(|i| {
                let luminance = if i < 64 * 32 { dark } else { 1. };
                [luminance, luminance, luminance, 1.]
            })
            .collect();
        let frame = hdr_texture(&device, &queue, [64, 64], &texels);
        let correction = adapt(
            &device,
            &queue,
            &mut exposure,
            &frame,
            Metering {
                automatic: &automatic,
                stops: 0.,
                delta_time: 0.,
                reset: true,
            },
        );
        assert!(
            correction.abs() <= HALF_BIN,
            "half luminance {dark}, half luminance 1 should meter near 0 stops: {correction}"
        );
    }
}

// Defect: removing black samples before computing the percentile window
// admits bright outliers. Half this frame is black, 40% is luminance 1,
// and the brightest 10% is luminance 16: the 10-90% window keeps only the
// luminance-1 samples after black is excluded from its average.
#[test]
fn black_pixels_still_position_the_percentile_window() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let automatic = AutoExposure::default();
    let texels: Vec<_> = (0..100)
        .map(|i| {
            let luminance = match i {
                0..50 => 0.,
                50..90 => 1.,
                _ => 16.,
            };
            [luminance, luminance, luminance, 1.]
        })
        .collect();
    let frame = hdr_texture(&device, &queue, [10, 10], &texels);
    let correction = adapt(
        &device,
        &queue,
        &mut exposure,
        &frame,
        Metering {
            automatic: &automatic,
            stops: 0.,
            delta_time: 0.,
            reset: true,
        },
    );
    assert!(
        correction.abs() <= HALF_BIN,
        "black positions the window so the bright 10% is excluded: {correction}"
    );
}

// Defect: excluding bin 0 can leave no samples and divide by zero. The
// documented fallback is log2 luminance -8 (correction +8): all black,
// an empty mask, or a percentile window smaller than one weighted sample.
#[test]
fn empty_averages_use_the_finite_minimum_luminance() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let defaults = AutoExposure::default();
    let masked_out = AutoExposure {
        metering_mask: MeteringMask {
            weights: [[0; 16]; 16],
        },
        ..defaults
    };
    let single_sample = AutoExposure {
        metering_mask: MeteringMask {
            weights: [[16; 16]; 16],
        },
        ..defaults
    };
    for (frame, automatic) in [
        (grey(&device, &queue, 0.), &defaults),
        (grey(&device, &queue, 1.), &masked_out),
        (
            hdr_texture(&device, &queue, [1, 1], &[[1., 1., 1., 1.]]),
            &single_sample,
        ),
    ] {
        let correction = adapt(
            &device,
            &queue,
            &mut exposure,
            &frame,
            Metering {
                automatic,
                stops: 0.,
                delta_time: 0.,
                reset: true,
            },
        );
        assert!(
            (correction - 8.).abs() < 1e-4,
            "an empty average uses the minimum luminance: {correction}"
        );
    }
}

// Defects: workgroups that add bins they do not own (Bevy adds 256
// invocations' worth into 64 bins), lost atomics or barriers, partial
// workgroups at the frame's edges counted or dropped wrongly, a mask read
// flipped or scaled, or luminance binned on the wrong scale. The oracle is a
// CPU histogram of a frame whose every pixel was built in the middle of a
// known bin of the 64-bin log2 histogram, weighted by its mask cell.
#[test]
fn histogram_counts_each_pixel_in_its_bin_by_its_mask_weight() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let automatic = AutoExposure {
        metering_mask: MeteringMask {
            weights: std::array::from_fn(|row| {
                std::array::from_fn(|column| ((row * 31 + column * 17) % 256) as u8)
            }),
        },
        ..Default::default()
    };
    let (min, max) = (MIN_LOG_LUMINANCE, MAX_LOG_LUMINANCE);
    // Cover partial single-workgroup sizes, sizes crossing the 64×64 tile
    // boundary, and both per-pixel varying bins and long same-bin runs
    // (exercising register run-length coalescing, bank reduction, and
    // zero-weight mask skipping).
    for (size, run_pattern) in [
        ([19usize, 13], false),
        ([37, 29], false),
        ([65, 65], false),
        ([131, 77], true),
    ] {
        let mut expected = vec![0u32; 64];
        let mut texels = Vec::with_capacity(size[0] * size[1]);
        for y in 0..size[1] {
            for x in 0..size[0] {
                let bin = if run_pattern {
                    ((x / 32) * 5 + (y / 32) * 11) % 64
                } else {
                    (x * 7 + y * 13) % 64
                };
                let log_luminance = match bin {
                    0 => min - 2.,
                    63 => max + 1.,
                    _ => min + (max - min) * (bin as f32 - 0.5) / 62.,
                };
                let luminance = log_luminance.exp2();
                texels.push([luminance, luminance, luminance, 1.]);
                let weight = automatic.metering_mask.weights[y * 16 / size[1]][x * 16 / size[0]];
                expected[bin] += (f32::from(weight) / 255. * 16.) as u32;
            }
        }
        let frame = hdr_texture(&device, &queue, size.map(|v| v as u32), &texels);
        let mut exposure = Exposure::new(&device);
        let actual = histogram_of(&device, &queue, &mut exposure, &frame, &automatic);
        assert_eq!(actual, expected, "size {size:?}, run_pattern={run_pattern}");
    }
}

// Defects: adaptation at the wrong speed or in the wrong direction's speed,
// a correction that ignores its limits or its compensation curve (points
// unpacked out of order or off by one), or a history reset that does not
// take the target. The oracle is the authored behaviour: steps of speed ×
// time while far from the target, convergence to the correction that brings
// the metered average to 1, the compensation curve's stops linearly
// interpolated between its points (within half a quarter-stop bin), and the
// limits.
#[test]
fn correction_adapts_at_the_authored_speeds_within_its_limits() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let dim = grey(&device, &queue, 1.);
    let bright = grey(&device, &queue, 16.);
    let automatic = AutoExposure {
        speed_brighten: 2.,
        speed_darken: 0.5,
        ..Default::default()
    };
    let frame = |reset| Metering {
        automatic: &automatic,
        stops: 0.,
        delta_time: 0.1,
        reset,
    };
    let bin = HALF_BIN;
    let start = adapt(&device, &queue, &mut exposure, &dim, frame(true));
    assert!(
        start.abs() <= bin,
        "a reset takes the target, 0 stops: {start}"
    );
    // The scene brightens by 4 stops: 0.2 stops a frame until within 1.5.
    let mut correction = start;
    for step in 0..10 {
        let next = adapt(&device, &queue, &mut exposure, &bright, frame(false));
        assert!(
            (next - correction + 0.2).abs() < 1e-4,
            "brightening step {step}: {correction} to {next}"
        );
        correction = next;
    }
    for _ in 0..200 {
        correction = adapt(&device, &queue, &mut exposure, &bright, frame(false));
    }
    assert!(
        (correction + 4.).abs() <= bin,
        "converges to -4 stops: {correction}"
    );
    // Back to the dim scene: 0.05 stops a frame.
    for step in 0..10 {
        let next = adapt(&device, &queue, &mut exposure, &dim, frame(false));
        assert!(
            (next - correction - 0.05).abs() < 1e-4,
            "darkening step {step}: {correction} to {next}"
        );
        correction = next;
    }
    // The authored stops are metered and corrected for: the multiplier is
    // unchanged by them while the correction is unlimited.
    let shifted = Metering {
        stops: 1.,
        ..frame(true)
    };
    let corrected = adapt(&device, &queue, &mut exposure, &bright, shifted);
    assert!(
        (corrected + 1. + 4.).abs() <= bin,
        "1 authored stop is corrected: {corrected}"
    );
    let limited = AutoExposure {
        correction_min: -1.,
        correction_max: 1.,
        ..automatic
    };
    let limited_frame = Metering {
        automatic: &limited,
        ..frame(true)
    };
    // Three points, two to a vector: each metered average takes the stops
    // interpolated on its own segment.
    let points = [[-4., -1.], [0., -3.], [4., -2.]];
    let curved = AutoExposure {
        compensation: CompensationCurve::new(&points).unwrap(),
        ..automatic
    };
    for log_luminance in [-2f32, 2.] {
        let segment = points
            .windows(2)
            .find(|pair| pair[1][0] >= log_luminance)
            .unwrap();
        let t = (log_luminance - segment[0][0]) / (segment[1][0] - segment[0][0]);
        let stops = segment[0][1] + (segment[1][1] - segment[0][1]) * t;
        let scene = grey(&device, &queue, log_luminance.exp2());
        let corrected = adapt(
            &device,
            &queue,
            &mut exposure,
            &scene,
            Metering {
                automatic: &curved,
                ..frame(true)
            },
        );
        assert!(
            (corrected - (stops - log_luminance)).abs() <= bin,
            "average 2^{log_luminance} compensated by {stops} stops: {corrected}"
        );
    }
    let darkest = adapt(&device, &queue, &mut exposure, &bright, limited_frame);
    assert_eq!(darkest, -1., "the correction stops at its lower limit");
    let brightest = adapt(
        &device,
        &queue,
        &mut exposure,
        &grey(&device, &queue, 1. / 64.),
        limited_frame,
    );
    assert_eq!(brightest, 1., "the correction stops at its upper limit");
}

// Defects: the average taking bin i's samples at i / 63 of the range (Bevy's),
// which pulls them toward mid-range, an eighth of a stop too bright at the
// bottom and too dark at the top; at the bin's lower edge, (i - 1) / 62, an
// eighth of a stop too bright everywhere; or the saturated top bin taken
// past the range's top. Oracle: the histogram's layout, 62 equal bins
// between the range's ends: a uniform frame anywhere in a bin meters at
// that bin's middle, so a correction that is minus it, and a frame above
// the range at the range's top.
#[test]
fn a_uniform_frame_meters_at_the_middle_of_its_bin() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let automatic = AutoExposure::default();
    let bin_width = (MAX_LOG_LUMINANCE - MIN_LOG_LUMINANCE) / 62.;
    let meter = |exposure: &mut Exposure, log_luminance: f32| {
        let luminance = log_luminance.exp2();
        let frame = hdr_texture(
            &device,
            &queue,
            [4, 4],
            &[[luminance, luminance, luminance, 1.]; 16],
        );
        adapt(
            &device,
            &queue,
            exposure,
            &frame,
            Metering {
                automatic: &automatic,
                stops: 0.,
                delta_time: 0.,
                reset: true,
            },
        )
    };
    // The lowest, middle and highest in-range bins, each at its middle and
    // 0.4 of a bin either side of it, clear of the edges by more than the
    // texture's half-float rounding.
    for bin in [1, 32, 62] {
        let middle = bin_middle(bin);
        for offset in [-0.4, 0., 0.4] {
            let log_luminance = middle + offset * bin_width;
            let correction = meter(&mut exposure, log_luminance);
            assert!(
                (correction + middle).abs() < 1e-4,
                "luminance 2^{log_luminance} in bin {bin} meters at its middle 2^{middle}: \
                 correction {correction}"
            );
        }
    }
    for log_luminance in [MAX_LOG_LUMINANCE + 0.05, MAX_LOG_LUMINANCE + 1.] {
        let correction = meter(&mut exposure, log_luminance);
        assert!(
            (correction + MAX_LOG_LUMINANCE).abs() < 1e-4,
            "luminance 2^{log_luminance} above the range meters at its top: {correction}"
        );
    }
}

// Defect: a long frame (a 3 s hitch) within the transition distance scales
// the remaining delta by speed × time, so the correction lands stops past
// its target, or oscillates around it at low frame rates. The oracle is the
// target a history reset takes on the same frame: one long frame one stop
// off, in either direction, ends on it, not past it.
#[test]
fn a_long_frame_lands_on_the_target() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let automatic = AutoExposure::default();
    let frame = |delta_time, reset| Metering {
        automatic: &automatic,
        stops: 0.,
        delta_time,
        reset,
    };
    let dim = grey(&device, &queue, 1.);
    let bright = grey(&device, &queue, 2.);
    let dim_target = adapt(&device, &queue, &mut exposure, &dim, frame(0., true));
    let bright_target = adapt(&device, &queue, &mut exposure, &bright, frame(0., true));
    for (scene, target, direction) in [
        (&dim, dim_target, "darker"),
        (&bright, bright_target, "brighter"),
    ] {
        let landed = adapt(&device, &queue, &mut exposure, scene, frame(3., false));
        assert!(
            (landed - target).abs() < 1e-4,
            "one stop {direction} over 3 s: {landed}, target {target}"
        );
    }
}

// Defect: a NaN speed reaches the shader and makes the stored correction
// NaN until history restarts; a negative one walks it away from its target.
// The oracle is `AutoExposure`'s documented fallback: the default speeds.
#[test]
fn invalid_speeds_take_the_defaults() {
    let defaults = AutoExposure::default();
    let uniform = AutoExposureUniform::new(
        &AutoExposure {
            speed_brighten: f32::NAN,
            speed_darken: -2.,
            ..defaults
        },
        0.,
        1. / 60.,
        false,
    );
    assert_eq!(uniform.speed_up, defaults.speed_brighten);
    assert_eq!(uniform.speed_down, defaults.speed_darken);
}

// Defect: an unbounded frame time reaches the shader, where a speed of 0
// times it is NaN, so the correction moves (or turns NaN) instead of
// holding. The oracle is the documented speed: 0 holds the correction at
// the target it took on the previous scene, however long the frame.
#[test]
fn a_zero_speed_holds_over_an_unbounded_frame() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut exposure = Exposure::new(&device);
    let automatic = AutoExposure {
        speed_brighten: 0.,
        speed_darken: 0.,
        ..Default::default()
    };
    let frame = |delta_time, reset| Metering {
        automatic: &automatic,
        stops: 0.,
        delta_time,
        reset,
    };
    let dim = grey(&device, &queue, 1.);
    let held = adapt(&device, &queue, &mut exposure, &dim, frame(0., true));
    for scene in [grey(&device, &queue, 2.), grey(&device, &queue, 0.5)] {
        let after = adapt(
            &device,
            &queue,
            &mut exposure,
            &scene,
            frame(f32::INFINITY, false),
        );
        assert_eq!(after, held, "a speed of 0 over an unbounded frame");
    }
}

// Plausible defect: the meter turning a scene texel of +infinity, which
// RGBA16F holds where radiance passed its range on a backend that rounds
// overflow to infinity (#464), into NaN: a NaN luminance's bin index is
// undefined, corrupting the histogram, and the exposure multiplier every
// later pass reads would follow. Oracles: an infinite luminance lies above
// the histogram's range, so each such texel counts in the top bin as any
// luminance above the range does (Bevy's saturate), at the uniform mask's
// full weight; and RD-4's finite output, the multiplier.
#[test]
fn infinite_texels_meter_in_the_top_bin_and_keep_the_exposure_finite() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let inf = f32::INFINITY;
    let infinite = [
        [inf, inf, inf],
        [inf, 0.5, 0.25],
        [0.25, inf, 0.5],
        [0.5, 0.25, inf],
    ];
    let texels: Vec<_> = (0..64 * 64)
        .map(|index| match infinite.get(index % 97) {
            Some(&[r, g, b]) => [r, g, b, 1.],
            None => [1., 1., 1., 1.],
        })
        .collect();
    let infinite_count = texels
        .iter()
        .filter(|texel| texel[..3].contains(&inf))
        .count() as u32;
    let frame = hdr_texture(&device, &queue, [64, 64], &texels);
    let automatic = AutoExposure::default();
    let mut exposure = Exposure::new(&device);
    let histogram = histogram_of(&device, &queue, &mut exposure, &frame, &automatic);
    // Luminance 1, log2 0, in the bin the histogram's scale puts it.
    let grey_bin =
        ((0. - MIN_LOG_LUMINANCE) / (MAX_LOG_LUMINANCE - MIN_LOG_LUMINANCE) * 62. + 1.) as usize;
    let mut expected = vec![0u32; 64];
    expected[grey_bin] = (64 * 64 - infinite_count) * 16;
    expected[63] = infinite_count * 16;
    assert_eq!(histogram, expected);
    let correction = adapt(
        &device,
        &queue,
        &mut exposure,
        &frame,
        Metering {
            automatic: &automatic,
            stops: 0.,
            delta_time: 0.,
            reset: true,
        },
    );
    assert!(
        correction.is_finite(),
        "the exposure correction is {correction}"
    );
}

// Plausible defect: a NaN texel from a broken writer passing the meter's
// near-black test (a NaN compares false) and counting in whichever bin its
// undefined index lands in, often bin 1 or the top one, moving the window
// and the average. Oracles: the near-black bin 0 takes it, so the
// histogram holds the NaN texels there and every other texel in the grey's
// bin, at the uniform mask's full weight; the NaN texels, under the 10% the
// window drops from the bottom, leave the average at the grey's bin, as a
// frame without them meters; and RD-4's finite output.
#[test]
fn nan_texels_meter_in_the_near_black_bin_and_keep_the_exposure_finite() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let nan = f32::NAN;
    let poisoned = [
        [nan, nan, nan],
        [nan, 0.5, 0.25],
        [0.25, nan, 0.5],
        [0.5, 0.25, nan],
    ];
    let texels: Vec<_> = (0..64 * 64)
        .map(|index| match poisoned.get(index % 97) {
            Some(&[r, g, b]) => [r, g, b, 1.],
            None => [1., 1., 1., 1.],
        })
        .collect();
    let nan_count = texels
        .iter()
        .filter(|texel| texel[..3].iter().any(|v| v.is_nan()))
        .count() as u32;
    let frame = hdr_texture(&device, &queue, [64, 64], &texels);
    let automatic = AutoExposure::default();
    let mut exposure = Exposure::new(&device);
    let histogram = histogram_of(&device, &queue, &mut exposure, &frame, &automatic);
    // Luminance 1, log2 0, in the bin the histogram's scale puts it.
    let grey_bin =
        ((0. - MIN_LOG_LUMINANCE) / (MAX_LOG_LUMINANCE - MIN_LOG_LUMINANCE) * 62. + 1.) as usize;
    let mut expected = vec![0u32; 64];
    expected[0] = nan_count * 16;
    expected[grey_bin] = (64 * 64 - nan_count) * 16;
    assert_eq!(histogram, expected);
    let reset = Metering {
        automatic: &automatic,
        stops: 0.,
        delta_time: 0.,
        reset: true,
    };
    let correction = adapt(&device, &queue, &mut exposure, &frame, reset);
    let unpoisoned = adapt(
        &device,
        &queue,
        &mut exposure,
        &grey(&device, &queue, 1.),
        reset,
    );
    assert!(
        correction.is_finite() && (correction - unpoisoned).abs() < 1e-5,
        "the exposure correction is {correction}, without the NaN texels {unpoisoned}"
    );
}
