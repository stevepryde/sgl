use super::*;
use crate::{
    Ocean,
    content::ocean::{MAX_BANDS, Spectrum},
    test_support,
};
use glam::{Mat4, Vec3};
use std::f64::consts::TAU;

// Feed the actual inverse transform just one non-axis-aligned wave
// from the spectrum. Compare all eight real outputs at every texel to
// a travelling cosine at the wavelength implied by its lattice point.
#[test]
fn single_mode_dispersion_displacement_slopes_and_jacobian() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut sea = Ocean::default();
    scene.add_ocean(sea).unwrap();
    let camera = Camera {
        eye: Vec3::ZERO,
        projection: Mat4::IDENTITY,
        view: Mat4::IDENTITY,
    };
    scene.prepare_oceans(&device, OceanQuality::High, (&camera, [192, 108]));
    let gpu = scene.oceans[0].gpu.as_mut().unwrap();
    let compiler = Compiler::new(&device);
    let mut slot = Compiled::default();
    let programs = slot.get(&compiler, LABEL, || Programs::new).unwrap();
    programs.groups(&device, gpu);
    let mut spectrum = Spectrum::default();
    let index = 4 * MODES + 3;
    let [a, b, _, _] = spectrum.at(sea, 1)[index];
    let amplitude = f64::from(a).hypot(b.into());
    assert!(amplitude > 1e-4);
    let phase = f64::from(b).atan2(a.into());
    let k = 5. * TAU / sea.extent as f64;
    let mut worst = 0f64;
    for seconds in [0., 0.75, 19.] {
        sea.seconds = seconds;
        let mut modes = vec![[0.; 4]; MODES * MODES];
        modes[index] = spectrum.at(sea, 1)[index];
        queue.write_buffer(&gpu.modes, 0, bytemuck::cast_slice(&modes));
        let mut encoder = device.create_command_encoder(&Default::default());
        programs.dispatch(&mut encoder, gpu, 0, 1, None);
        queue.submit([encoder.finish()]);
        let field = test_support::read_words(&device, &queue, &gpu.surfaces[0]);
        for (i, cell) in field[12..].chunks_exact(8).take(SIDE * SIDE).enumerate() {
            let angle = phase + TAU * (3 * (i % SIDE) + 4 * (i / SIDE)) as f64 / SIDE as f64
                - (9.81 * k).sqrt() * seconds;
            let h = amplitude * angle.cos();
            let q = -amplitude * angle.sin();
            let expected = [
                0.6 * q,
                h,
                0.8 * q,
                k * 0.6 * q,
                k * 0.8 * q,
                -0.36 * k * h,
                -0.48 * k * h,
                -0.64 * k * h,
            ];
            for (&word, reference) in cell.iter().zip(expected) {
                let error = (f32::from_bits(word) as f64 - reference).abs();
                assert!(error < 1e-5, "cell {i}, error {error}");
                worst = worst.max(error);
            }
        }
    }
    println!("single-mode maximum absolute error {worst:e}");
}

// Parseval's identity relates the integrated height variance of the
// independent rings to the requested significant wave height.
#[test]
fn spectrum_energy_is_conserved_in_space_and_time() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut sea = Ocean::default();
    let id = scene.add_ocean(sea).unwrap();
    let mut stage = Synthesis::default();
    let compiler = Compiler::new(&device);
    let camera = Camera {
        eye: Vec3::ZERO,
        projection: Mat4::IDENTITY,
        view: Mat4::IDENTITY,
    };
    use OceanQuality::{High, Low, Medium};
    let light_wind = Ocean {
        extent: 4096.,
        wind: glam::Vec2::new(3., 0.),
        ..sea
    };
    // Hold time fixed on the downshift. Copying the high-quality prefix
    // instead of resynthesising it loses almost the entire spectrum.
    for (state, seconds, quality, bands) in [
        (sea, 0., High, MAX_BANDS),
        (sea, 1.25, High, MAX_BANDS),
        (sea, 12345678., High, MAX_BANDS),
        (light_wind, 0., High, 4),
        (light_wind, 0., Medium, 3),
        (light_wind, 0., Low, 2),
    ] {
        sea = Ocean { seconds, ..state };
        scene.set_ocean(id, sea).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        stage.encode(
            &compiler,
            (&device, &queue, &mut encoder),
            &mut scene,
            quality,
            (&camera, [192, 108]),
            None,
        );
        queue.submit([encoder.finish()]);
        scene.test_frame(&device, &queue);
        let f = &scene.oceans[0];
        let words = test_support::read_words(
            &device,
            &queue,
            &f.gpu.as_ref().unwrap().surfaces[f.current - 1],
        );
        let mut energy = 0.;
        for band in words[12..].chunks_exact(SIDE * SIDE * 8).take(bands) {
            let power = band
                .chunks_exact(8)
                .map(|c| (f32::from_bits(c[1]) as f64).powi(2))
                .sum::<f64>()
                / (SIDE * SIDE) as f64;
            if state.extent == Ocean::default().extent {
                assert!(power > 0.);
            }
            energy += power;
        }
        let measured = 4. * energy.sqrt();
        println!(
            "{quality:?} wind={:?} t={seconds} s Hs={measured} m",
            sea.wind
        );
        assert!((measured - sea.height as f64).abs() < 1e-5);
    }
}
