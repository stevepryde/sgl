//! Specular antialiasing end-to-end GPU scenarios (#1022):
//!
//! 1. Minified glossy normal-mapped plane at rest under TAA and FSR3 over 16
//!    stationary jitter phases: verifies low temporal shimmer and specular
//!    energy tracking against an independent 64×64 f64 supersampled GGX oracle.
//! 2. Per-lobe normal filtering: a high-frequency base normal map filters the
//!    base lobe without roughening a smooth clearcoat (verified via physical
//!    clearcoat specular peak radiance), and a high-frequency clearcoat normal
//!    map filters the coat lobe without roughening a smooth base.
//! 3. Neutral `0.0` mip bias for base and clearcoat normal maps under TAA
//!    (`view.mip_bias = -0.5`): an alternating checkerboard normal map whose
//!    mip 0 has `|n.x| = 0.7` and mip 1 cancels to `n.x = 0`, drawn at nominal
//!    LOD ~1.19, samples mip 1 (`|n.x| ≈ 0`) under both AA Off and TAA.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::rig::{Gpu, fixture_settings, fsr_gpu, gpu};
use sgl_3d::asset::{
    Asset, CpuMesh, Image, Material, MaterialTexture, Sampler, TextureFilter, TextureWrap, Vertex,
};
use sgl_3d::diagnostics::{self, DiagnosticTarget};
use sgl_3d::glam::{Mat4, Vec3};
use sgl_3d::settings::{Antialiasing, FsrQuality, Settings};
use sgl_3d::{
    Backdrop, Camera, DirectionalLight, Exposure, FrameInput, InstanceState, Mobility, Renderer,
    Scene, View, ViewFrame, ViewOutput, perspective,
};
use std::f64::consts::PI;

const SIZE: [u32; 2] = [128, 128];
const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn quantize_normal(n: [f64; 3]) -> [u8; 4] {
    [
        ((n[0] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((n[1] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((n[2] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
        255,
    ]
}

/// High-frequency 2D isotropic Gaussian-slope normal map (`res × res`,
/// per-axis slope std dev `sigma`) using a deterministic hash + Box-Muller,
/// uploaded as `Image::Rgba8` so the GPU mip-chain stage builds its linear
/// box-averaged mips. Every pixel footprint samples a smooth isotropic normal
/// distribution whose ground-truth pixel-integrated GGX radiance is known
/// exactly by averaging over the mip-0 texels.
fn gaussian_normal_map(res: u32, sigma: f64) -> image::RgbaImage {
    image::RgbaImage::from_fn(res, res, |x, y| {
        // Deterministic two-channel uniform hash in (0, 1).
        let h1 =
            (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663)).wrapping_mul(2_654_435_761);
        let h2 =
            (x.wrapping_mul(83_492_791) ^ y.wrapping_mul(29_712_150)).wrapping_mul(2_246_822_519);
        let u1 = (f64::from(h1) + 0.5) / (f64::from(u32::MAX) + 1.0);
        let u2 = (f64::from(h2) + 0.5) / (f64::from(u32::MAX) + 1.0);
        let r = (-2.0 * u1.max(1e-9).ln()).sqrt() * sigma;
        let phi = 2.0 * PI * u2;
        let sx = r * phi.cos();
        let sy = r * phi.sin();
        let inv = 1.0 / (sx * sx + sy * sy + 1.0).sqrt();
        image::Rgba(quantize_normal([sx * inv, sy * inv, inv]))
    })
}

/// High-frequency 2D sinusoidal normal map (`res × res`, `cycles` periods per
/// side, peak slope `slope`), uploaded as `Image::Rgba8` so the renderer's
/// mip-chain stage builds its linear box-averaged mips on the GPU.
fn sinusoidal_normal_map(res: u32, cycles: f64, slope: f64) -> image::RgbaImage {
    image::RgbaImage::from_fn(res, res, |x, y| {
        let u = (f64::from(x) + 0.5) / f64::from(res);
        let v = (f64::from(y) + 0.5) / f64::from(res);
        let sx = slope * (2.0 * PI * cycles * u).cos() * (2.0 * PI * cycles * v).sin();
        let sy = slope * (2.0 * PI * cycles * u).sin() * (2.0 * PI * cycles * v).cos();
        let inv = 1.0 / (sx * sx + sy * sy + 1.0).sqrt();
        image::Rgba(quantize_normal([sx * inv, sy * inv, inv]))
    })
}

fn quad_asset(material: Material, images: Vec<Image>, uv_tile: f32) -> Asset {
    // Faces +Z at z = -4, filling the 128x128 view (fov_y = 1 rad -> half extent ~ 2.185).
    let half = 2.4_f32;
    let vertices = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        .map(|[u, v]| Vertex {
            position: [(u * 2. - 1.) * half, (v * 2. - 1.) * half, -4.0],
            normal: [0., 0., 1.],
            tangent: [1., 0., 0., 1.],
            uv: [u * uv_tile, (1. - v) * uv_tile],
            uv1: [0., 0.],
            color: [1.; 4],
        })
        .to_vec();
    Asset {
        meshes: vec![CpuMesh {
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            material: 0,
            deformation: Default::default(),
        }],
        materials: vec![material],
        images,
        rig: Default::default(),
        ignored: vec![],
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

fn output_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("specular aa test output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OUTPUT_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn read_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Vec<[f32; 4]> {
    let bytes = diagnostics::read(device, queue, texture, 8);
    bytes
        .chunks_exact(8)
        .map(|p| {
            [
                diagnostics::half(p),
                diagnostics::half(&p[2..]),
                diagnostics::half(&p[4..]),
                diagnostics::half(&p[6..]),
            ]
        })
        .collect()
}

fn d_ggx_f64(alpha: f64, ndoth: f64) -> f64 {
    let a = ndoth * alpha;
    let k = alpha / ((1.0 - ndoth * ndoth) + a * a);
    k * k / PI
}

fn v_smith_f64(alpha: f64, ndotv: f64, ndotl: f64) -> f64 {
    let a2 = alpha * alpha;
    let lv = ndotl * ((ndotv - a2 * ndotv) * ndotv + a2).sqrt();
    let ll = ndotv * ((ndotl - a2 * ndotl) * ndotl + a2).sqrt();
    0.5 / (lv + ll).max(1e-6)
}

/// Independent f64 supersampled GGX direct specular radiance over every mip-0
/// texel of `normal_map` (white metal, F0 = 1, F90 = 1, unit directional
/// illuminance along `light_dir` toward the light, viewed along `view_dir`).
fn supersampled_map_ggx_f64(
    normal_map: &image::RgbaImage,
    rough: f64,
    view_dir: [f64; 3],
    light_dir: [f64; 3],
) -> f64 {
    let alpha = rough * rough;
    let h = [
        view_dir[0] + light_dir[0],
        view_dir[1] + light_dir[1],
        view_dir[2] + light_dir[2],
    ];
    let hlen = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    let h = [h[0] / hlen, h[1] / hlen, h[2] / hlen];
    let mut sum = 0.0;
    let count = (normal_map.width() * normal_map.height()) as f64;
    for p in normal_map.pixels() {
        let rx = f64::from(p.0[0]) / 255.0 * 2.0 - 1.0;
        let ry = f64::from(p.0[1]) / 255.0 * 2.0 - 1.0;
        let rz = f64::from(p.0[2]) / 255.0 * 2.0 - 1.0;
        let len = (rx * rx + ry * ry + rz * rz).sqrt();
        let n = [rx / len, ry / len, rz / len];
        let nv = (n[0] * view_dir[0] + n[1] * view_dir[1] + n[2] * view_dir[2]).max(0.0);
        let nl = (n[0] * light_dir[0] + n[1] * light_dir[1] + n[2] * light_dir[2]).max(0.0);
        if nv <= 0.0 || nl <= 0.0 {
            continue;
        }
        let nh = (n[0] * h[0] + n[1] * h[1] + n[2] * h[2]).max(0.0);
        sum += d_ggx_f64(alpha, nh) * v_smith_f64(alpha, nv, nl) * nl;
    }
    sum / count
}

fn fixed_exposure() -> Exposure {
    Exposure {
        stops: 0.0,
        automatic: None,
    }
}

fn make_view(gpu: &Gpu, renderer: &Renderer, settings: &Settings) -> View {
    View::new(
        renderer,
        &gpu.device,
        &gpu.queue,
        OUTPUT_FORMAT,
        SIZE,
        1.0,
        settings,
    )
    .expect("valid test view")
}

fn run_minified_glossy_stationary_case(gpu: &Gpu, method: Antialiasing) {
    let sigma = 0.25_f64;
    let raw_rough = 0.12_f32;
    let map = gaussian_normal_map(128, sigma);
    let material = Material {
        base: [1.0, 1.0, 1.0, 1.0],
        metallic: 1.0,
        roughness: raw_rough,
        normal_texture: Some(MaterialTexture {
            image: 0,
            sampler: Sampler {
                mag_filter: TextureFilter::Linear,
                min_filter: TextureFilter::Linear,
                mipmap_filter: Some(TextureFilter::Linear),
                wrap: [TextureWrap::Repeat; 2],
            },
            ..MaterialTexture::new(0)
        }),
        ..Default::default()
    };
    // 128 texels tiled 6x across ~140 screen pixels -> ~5.5 texels/pixel (mip ~2.45).
    let asset = quad_asset(material, vec![Image::Rgba8(map.clone())], 6.0);

    let mut scene = Scene::new(&gpu.device, &gpu.queue);
    let model = scene
        .add_asset(&gpu.device, &gpu.queue, asset)
        .unwrap()
        .model;
    scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState::new(model),
            Mobility::Static,
        )
        .unwrap();

    let mut settings = Settings {
        fsr_quality: FsrQuality::NativeAa,
        ..fixture_settings(method)
    };
    settings.antialiasing = method;
    let mut renderer = Renderer::new(&gpu.device);
    let mut view = make_view(gpu, &renderer, &settings);
    let out = output_texture(&gpu.device);
    let out_view = out.create_view(&Default::default());

    let camera = Camera {
        eye: Vec3::ZERO,
        view: Mat4::IDENTITY,
        projection: perspective(1.0, 1.0, 0.1),
    };
    // Light 10° off-axis, zero ambient hemisphere so only direct specular is measured.
    let light_toward = Vec3::new(0.1736, 0.0, 0.9848).normalize();
    let mut input = FrameInput::new(camera);
    input.backdrop = Backdrop::Color([0.0; 3]);
    input.exposure = fixed_exposure();
    input.hemisphere_light.intensity = 0.0;
    input.directional_lights[0] = Some(DirectionalLight {
        direction: -light_toward,
        color: [1.0; 3],
        illuminance: 1.0,
        shadow: None,
        ..Default::default()
    });

    // Settle before recording 16 stationary jitter phases: FSR3 Native AA
    // settles within 12 frames (8-phase jitter), whereas continuous TAA caps
    // confidence at 66⅔ on sample 67 (T-4) so 64 frames (four 16-phase Sobol
    // cycles) reaches a near-settled stationary window.
    let settle: u32 = if method == Antialiasing::Taa { 64 } else { 12 };
    const PHASES: usize = 16;
    let mut centre_frames: Vec<Vec<f32>> = Vec::with_capacity(PHASES);

    for frame in 0..(settle + PHASES as u32) {
        input.camera_cut = frame == 0;
        input.elapsed_seconds = f64::from(frame) / 60.0;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &mut scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(&out_view),
                timing: None,
            }],
        );
        gpu.queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);

        if frame >= settle {
            let aa = read_rgba16f(
                &gpu.device,
                &gpu.queue,
                view.diagnostic_target(DiagnosticTarget::Antialiased)
                    .unwrap()
                    .texture(),
            );
            let mut region = Vec::with_capacity(32 * 32);
            for y in 48..80 {
                for x in 48..80 {
                    let c = aa[(y * SIZE[0] + x) as usize];
                    region.push((c[0] + c[1] + c[2]) / 3.0);
                }
            }
            centre_frames.push(region);
        }
    }

    let n_pix = centre_frames[0].len();
    let mut mean_radiance = 0.0_f64;
    let mut rms_temporal_std = 0.0_f64;
    let mut max_temporal_delta = 0.0_f32;
    for p in 0..n_pix {
        let mean = centre_frames.iter().map(|f| f64::from(f[p])).sum::<f64>() / PHASES as f64;
        mean_radiance += mean;
        let var = centre_frames
            .iter()
            .map(|f| {
                let d = f64::from(f[p]) - mean;
                d * d
            })
            .sum::<f64>()
            / PHASES as f64;
        rms_temporal_std += var;
        for t in 1..PHASES {
            max_temporal_delta =
                max_temporal_delta.max((centre_frames[t][p] - centre_frames[t - 1][p]).abs());
        }
    }
    mean_radiance /= n_pix as f64;
    rms_temporal_std = (rms_temporal_std / n_pix as f64).sqrt();

    let reference = supersampled_map_ggx_f64(
        &map,
        f64::from(raw_rough),
        [0.0, 0.0, 1.0],
        [
            f64::from(light_toward.x),
            f64::from(light_toward.y),
            f64::from(light_toward.z),
        ],
    );
    let rel_temporal_std = rms_temporal_std / mean_radiance.max(1e-4);

    eprintln!(
        "{method:?} minified glossy plane: mean_radiance={mean_radiance:.4}, \
         128x128_f64_ref={reference:.4}, ratio={:.3}, rms_temporal_std={rms_temporal_std:.6} \
         (rel={rel_temporal_std:.4}), max_frame_delta={max_temporal_delta:.6}",
        mean_radiance / reference
    );

    assert!(
        rel_temporal_std < 0.02,
        "{method:?}: stationary minified glossy normal map shimmers (relative temporal std {rel_temporal_std:.4}, max delta {max_temporal_delta:.6})"
    );
    assert!(
        max_temporal_delta < 0.05 * mean_radiance.max(0.1) as f32,
        "{method:?}: stationary frame-to-frame shimmer spike {max_temporal_delta:.6} (mean {mean_radiance:.4})"
    );
    // Filtered specular energy must match the 128x128 supersampled GGX
    // reference closely (unfiltered mip-averaged GGX is off by >20x).
    let ratio = mean_radiance / reference;
    assert!(
        (0.65..=1.5).contains(&ratio),
        "{method:?}: mean specular radiance {mean_radiance:.4} drifted from 128x128 f64 reference {reference:.4} (ratio {ratio:.3})"
    );
}

#[test]
fn minified_glossy_normal_map_stable_under_taa() {
    let Some(gpu) = gpu() else { return };
    run_minified_glossy_stationary_case(&gpu, Antialiasing::Taa);
}

#[test]
fn minified_glossy_normal_map_stable_under_fsr3() {
    let Some(gpu) = fsr_gpu() else { return };
    run_minified_glossy_stationary_case(&gpu, Antialiasing::Fsr3);
}

// Plausible defects: sharing the base normal's screen-derivative kernel or
// Toksvig variance with the clearcoat lobe (roughening a smooth clearcoat over
// a bumpy base), or failing to apply Toksvig + screen-derivative filtering to
// the clearcoat lobe when it has its own high-frequency clearcoat normal map.
// The oracle is the on-axis specular peak radiance: a sharp clearcoat at
// `coat_roughness = 0.08` over a black non-specular base produces an exact,
// tall GGX peak that matches the unmapped clearcoat reference within 1% even
// when a high-frequency minified base normal map is attached; attaching that
// same normal map to `coat_normal_texture` widens the coat lobe and drops its
// peak by >10x.
#[test]
fn per_lobe_filtering_isolates_base_and_clearcoat_normal_maps() {
    let Some(gpu) = gpu() else { return };
    let map = sinusoidal_normal_map(128, 16.0, 0.45);
    let sampler = Sampler {
        mag_filter: TextureFilter::Linear,
        min_filter: TextureFilter::Linear,
        mipmap_filter: Some(TextureFilter::Linear),
        wrap: [TextureWrap::Repeat; 2],
    };
    let tex = || MaterialTexture {
        image: 0,
        sampler,
        ..MaterialTexture::new(0)
    };

    let render_centre_peak = |material: Material| -> f32 {
        let asset = quad_asset(material, vec![Image::Rgba8(map.clone())], 4.0);
        let mut scene = Scene::new(&gpu.device, &gpu.queue);
        let model = scene
            .add_asset(&gpu.device, &gpu.queue, asset)
            .unwrap()
            .model;
        scene
            .add_instance(
                &gpu.device,
                &gpu.queue,
                InstanceState::new(model),
                Mobility::Static,
            )
            .unwrap();
        let settings = fixture_settings(Antialiasing::Off);
        let mut renderer = Renderer::new(&gpu.device);
        let mut view = make_view(&gpu, &renderer, &settings);
        let out = output_texture(&gpu.device);
        let out_view = out.create_view(&Default::default());
        let mut input = FrameInput::new(Camera {
            eye: Vec3::ZERO,
            view: Mat4::IDENTITY,
            projection: perspective(1.0, 1.0, 0.1),
        });
        input.camera_cut = true;
        input.backdrop = Backdrop::Color([0.0; 3]);
        input.exposure = fixed_exposure();
        input.hemisphere_light.intensity = 0.0;
        // Straight on-axis directional light along +Z (toward the eye): peak GGX.
        input.directional_lights[0] = Some(DirectionalLight {
            direction: -Vec3::Z,
            color: [1.0; 3],
            illuminance: 1.0,
            shadow: None,
            ..Default::default()
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &mut scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(&out_view),
                timing: None,
            }],
        );
        gpu.queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);

        let hdr = read_rgba16f(
            &gpu.device,
            &gpu.queue,
            view.diagnostic_target(DiagnosticTarget::Composite)
                .unwrap()
                .texture(),
        );
        // Mean over the central 4x4 pixels (view vector ~ (0, 0, 1)).
        let mut sum = 0.0_f64;
        for y in 62..66 {
            for x in 62..66 {
                sum += f64::from(hdr[(y * SIZE[0] + x) as usize][0]);
            }
        }
        (sum / 16.0) as f32
    };

    // 1. Isolate clearcoat lobe (black base with specular=0, clearcoat=1, coat_rough=0.08).
    let coat_only = |base_mapped: bool, coat_mapped: bool| Material {
        base: [0.0, 0.0, 0.0, 1.0],
        metallic: 0.0,
        roughness: 0.08,
        specular: 0.0,
        clearcoat: 1.0,
        coat_roughness: 0.08,
        normal_texture: base_mapped.then(tex),
        coat_normal_texture: coat_mapped.then(tex),
        ..Default::default()
    };
    let smooth_coat_peak = render_centre_peak(coat_only(false, false));
    let coat_over_bumpy_base_peak = render_centre_peak(coat_only(true, false));
    let bumpy_coat_peak = render_centre_peak(coat_only(false, true));

    eprintln!(
        "clearcoat peaks: smooth={smooth_coat_peak:.4}, over_bumpy_base={coat_over_bumpy_base_peak:.4}, bumpy_coat={bumpy_coat_peak:.4}"
    );
    assert!(
        smooth_coat_peak > 5.0,
        "expected sharp clearcoat specular peak > 5.0, got {smooth_coat_peak}"
    );
    assert!(
        (coat_over_bumpy_base_peak - smooth_coat_peak).abs() <= 0.01 * smooth_coat_peak,
        "high-frequency base normal map roughened the smooth clearcoat! peak dropped from {smooth_coat_peak} to {coat_over_bumpy_base_peak}"
    );
    assert!(
        bumpy_coat_peak < smooth_coat_peak * 0.1,
        "high-frequency coat normal map did not filter clearcoat lobe: peak {bumpy_coat_peak} vs smooth {smooth_coat_peak}"
    );

    // 2. Isolate base lobe (glossy white metal, no clearcoat) vs bumpy base normal map.
    let metal = |base_mapped: bool| Material {
        base: [1.0, 1.0, 1.0, 1.0],
        metallic: 1.0,
        roughness: 0.08,
        normal_texture: base_mapped.then(tex),
        ..Default::default()
    };
    let smooth_base_peak = render_centre_peak(metal(false));
    let bumpy_base_peak = render_centre_peak(metal(true));
    eprintln!("base metal peaks: smooth={smooth_base_peak:.4}, bumpy_base={bumpy_base_peak:.4}");
    assert!(
        bumpy_base_peak < smooth_base_peak * 0.1,
        "high-frequency base normal map did not filter base lobe: peak {bumpy_base_peak} vs smooth {smooth_base_peak}"
    );
}

// Plausible defect: passing `view.mip_bias` (negative -0.5 under TAA) into
// base or clearcoat normal map sampling, pushing normal maps onto a sharper
// mip level than the pixel footprint supports. The oracle is a 1-texel
// alternating checkerboard of opposing tilted normals (+0.7, 0, z) and
// (-0.7, 0, z) uploaded as `Image::Rgba8`: mip 0 has `|n.x| = 0.7`, while the
// GPU-built mip 1 box average cancels X to `0`. Drawn at nominal LOD ~1.19
// with trilinear filtering, neutral mip bias (`0.0`) reads mip 1..2 (`n.x = 0`)
// under both AA Off and TAA, whereas `-0.5` bias drops to LOD ~0.69 and pulls
// mip 0's tilted normal (`|n.x| > 0.15`).
#[test]
fn normal_maps_sample_at_neutral_mip_bias_under_taa() {
    let Some(gpu) = gpu() else { return };
    let z = (1.0_f64 - 0.7 * 0.7).sqrt();
    let pos = quantize_normal([0.7, 0.0, z]);
    let neg = quantize_normal([-0.7, 0.0, z]);
    let checker = image::RgbaImage::from_fn(128, 128, |x, y| {
        if (x + y) % 2 == 0 {
            image::Rgba(pos)
        } else {
            image::Rgba(neg)
        }
    });

    // At z = -4, fov_y = 1 rad, half_extent = 4 * tan(0.5) ≈ 2.1852.
    // Quad spans [-2.4, 2.4] = 4.8 m -> ~140.6 pixels across 128x128.
    // With uv_tile = 2.5, 128 * 2.5 = 320 texels / 140.6 px ≈ 2.28 texels/px
    // -> nominal LOD = log2(2.28) ≈ 1.19 (mip 1 at bias 0, mip 0.69 at bias -0.5).
    let sampler = Sampler {
        mag_filter: TextureFilter::Linear,
        min_filter: TextureFilter::Linear,
        mipmap_filter: Some(TextureFilter::Linear),
        wrap: [TextureWrap::Repeat; 2],
    };
    let material = Material {
        base: [0.5, 0.5, 0.5, 1.0],
        metallic: 0.0,
        roughness: 0.5,
        clearcoat: 1.0,
        coat_roughness: 0.2,
        normal_texture: Some(MaterialTexture {
            image: 0,
            sampler,
            ..MaterialTexture::new(0)
        }),
        coat_normal_texture: Some(MaterialTexture {
            image: 0,
            sampler,
            ..MaterialTexture::new(0)
        }),
        ..Default::default()
    };

    for method in [Antialiasing::Off, Antialiasing::Taa] {
        let asset = quad_asset(material.clone(), vec![Image::Rgba8(checker.clone())], 2.5);
        let mut scene = Scene::new(&gpu.device, &gpu.queue);
        let model = scene
            .add_asset(&gpu.device, &gpu.queue, asset)
            .unwrap()
            .model;
        scene
            .add_instance(
                &gpu.device,
                &gpu.queue,
                InstanceState::new(model),
                Mobility::Static,
            )
            .unwrap();
        let settings = fixture_settings(method);
        let mut renderer = Renderer::new(&gpu.device);
        let mut view = make_view(&gpu, &renderer, &settings);
        let out = output_texture(&gpu.device);
        let out_view = out.create_view(&Default::default());
        let mut input = FrameInput::new(Camera {
            eye: Vec3::ZERO,
            view: Mat4::IDENTITY,
            projection: perspective(1.0, 1.0, 0.1),
        });
        input.camera_cut = true;
        input.exposure = fixed_exposure();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &mut scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(&out_view),
                timing: None,
            }],
        );
        gpu.queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);

        let normals = read_rgba16f(
            &gpu.device,
            &gpu.queue,
            view.diagnostic_target(DiagnosticTarget::Normal)
                .unwrap()
                .texture(),
        );
        let decode_oct = |x: f32, y: f32| -> Vec3 {
            let mut n = Vec3::new(x, y, 1.0 - x.abs() - y.abs());
            if n.z < 0.0 {
                n.x = (1.0 - y.abs()) * x.signum();
                n.y = (1.0 - x.abs()) * y.signum();
            }
            n.normalize()
        };
        let mut max_base_x = 0.0_f32;
        let mut max_coat_x = 0.0_f32;
        for y in 48..80 {
            for x in 48..80 {
                let p = normals[(y * SIZE[0] + x) as usize];
                max_base_x = max_base_x.max(decode_oct(p[0], p[1]).x.abs());
                max_coat_x = max_coat_x.max(decode_oct(p[2], p[3]).x.abs());
            }
        }
        eprintln!(
            "{method:?} LOD~1.19: max |base.x|={max_base_x:.4}, max |coat.x|={max_coat_x:.4}"
        );
        assert!(
            max_base_x < 0.05,
            "{method:?}: base normal map bled into mip 0 (|n.x|={max_base_x}); mip bias must be 0"
        );
        assert!(
            max_coat_x < 0.05,
            "{method:?}: coat normal map bled into mip 0 (|n.x|={max_coat_x}); mip bias must be 0"
        );
    }
}

// A front-facing cliff at z=-4. Its U spans only 1/1000 of a tile.
// One world metre subtends 16 pixels at the initial pose, so equal
// half-tile X tilts must alternate every eight pixels, independently
// of the stretched UVs. The final mip has no resolved X tilt. A missing
// variance term there would make a nearly perfect mirror under the sun.
fn cliff_case(gpu: &Gpu) {
    use sgl_3d::{DetailProjection, MicroDetail};
    let map = image::RgbaImage::from_fn(8, 8, |x, _| {
        image::Rgba(quantize_normal([if x < 4 { 0.6 } else { -0.6 }, 0., 0.8]))
    });
    let detail = MicroDetail {
        projection: DetailProjection::Triplanar,
        scale: 1.,
        strength: 1.,
        fade_start: 5.,
        fade_end: 7.,
    };
    let mut asset = quad_asset(
        Material {
            base: [1.; 4],
            metallic: 1.,
            roughness: 0.1,
            detail_image: Some(0),
            micro_detail: Some(detail),
            ..Default::default()
        },
        vec![Image::Rgba8(map)],
        1.,
    );
    for v in &mut asset.meshes[0].vertices {
        v.uv[0] = 0.25 + v.uv[0] * 0.001;
    }
    let mut scene = Scene::new(&gpu.device, &gpu.queue);
    let ids = scene.add_asset(&gpu.device, &gpu.queue, asset).unwrap();
    scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState::new(ids.model),
            Mobility::Static,
        )
        .unwrap();
    let settings = fixture_settings(Antialiasing::Off);
    let mut renderer = Renderer::new(&gpu.device);
    let mut view = make_view(gpu, &renderer, &settings);
    let out = output_texture(&gpu.device).create_view(&Default::default());
    let mut draw = |scene: &mut Scene, eye: Vec3, target| {
        let mut input = FrameInput::new(Camera {
            eye,
            view: Mat4::from_translation(-eye),
            projection: perspective(std::f32::consts::FRAC_PI_2, 1., 0.1),
        });
        input.backdrop = Backdrop::Color([0.; 3]);
        input.exposure = fixed_exposure();
        input.hemisphere_light.intensity = 0.;
        input.directional_lights[0] = Some(DirectionalLight {
            direction: -Vec3::Z,
            color: [1.; 3],
            illuminance: 1.,
            shadow: None,
            ..Default::default()
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(&out),
                timing: None,
            }],
        );
        gpu.queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        read_rgba16f(
            &gpu.device,
            &gpu.queue,
            view.diagnostic_target(target).unwrap().texture(),
        )
    };
    let sample = |texels: &[[f32; 4]], x: usize| texels[64 * 128 + x][0];
    let near = draw(&mut scene, Vec3::ZERO, DiagnosticTarget::Normal);
    for i in 0..8 {
        let signed = sample(&near, 36 + 8 * i) * if i % 2 == 0 { 1. } else { -1. };
        assert!(signed > 0.3, "missing half-tile {i}: {signed}");
    }
    let shifted = draw(&mut scene, Vec3::X * 0.25, DiagnosticTarget::Normal);
    for x in 40..88 {
        assert!(
            (sample(&shifted, x - 4) - sample(&near, x)).abs() < 0.01,
            "world phase drift at {x}"
        );
    }
    let middle = draw(&mut scene, Vec3::Z * 2., DiagnosticTarget::Normal);
    let far = draw(&mut scene, Vec3::Z * 4., DiagnosticTarget::Normal);
    assert!(
        (0.15..0.28).contains(&sample(&middle, 66)),
        "half fade {}",
        sample(&middle, 66)
    );
    assert!(sample(&far, 66).abs() < 0.001);
    let id = ids.materials[0];
    let mut values = scene.material(id).unwrap();
    values.micro_detail = Some(MicroDetail {
        scale: 16.,
        ..detail
    });
    scene.set_material(&gpu.queue, id, values).unwrap();
    let mut peaks = Vec::new();
    for phase in 0..6 {
        let hdr = draw(
            &mut scene,
            Vec3::X * (phase as f32 / 96.),
            DiagnosticTarget::Composite,
        );
        peaks.push(sample(&hdr, 64));
    }
    let min = peaks.iter().copied().fold(f32::INFINITY, f32::min);
    let max = peaks.iter().copied().fold(0., f32::max);
    assert!(
        min > 0.05 && max < 1. && max - min < 0.01,
        "unresolved specular {peaks:?}"
    );
    // UV projection must stay on the same positive tilt across the
    // stretched wall, even where world projection gave a negative one.
    values.micro_detail = Some(MicroDetail {
        projection: DetailProjection::Uv,
        ..detail
    });
    scene.set_material(&gpu.queue, id, values).unwrap();
    let uv = draw(&mut scene, Vec3::ZERO, DiagnosticTarget::Normal);
    for x in 36..96 {
        assert!(sample(&uv, x) > 0.3, "UV tilt at {x}: {}", sample(&uv, x));
    }
    values.micro_detail = None;
    scene.set_material(&gpu.queue, id, values).unwrap();
    let plain = draw(&mut scene, Vec3::ZERO, DiagnosticTarget::Composite);
    assert!(
        sample(&plain, 64) > max * 10.,
        "unfiltered peak {}",
        sample(&plain, 64)
    );
}

#[test]
fn moving_cliff_detail_at_the_webgpu_floor() {
    if let Some(gpu) = scenario::rig::floor_gpu() {
        cliff_case(&gpu);
    }
}

#[test]
fn moving_cliff_detail_at_adapter_limits() {
    if let Some(gpu) = gpu() {
        cliff_case(&gpu);
    }
}

// At rest, TAA integrates the tilted 0.4-pixel strips across jitter
// phases. On each wet/dry edit even a missed strip must lose its old
// contribution. The current raster is the one-frame colour oracle.
#[test]
fn stationary_wetness_edits_clear_subpixel_colour() {
    use scenario::geometry::Pose;
    use scenario::rig::Rig;
    use scenario::temporal::{DEPTH, SETTLE, VIEW, grating};
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, 0.);
    let (_, materials) = rig.add_placed_as(
        &grating(),
        Pose::at(Vec3::NEG_Z * DEPTH),
        0,
        false,
        Mobility::Static,
    );
    let centre = || (50..58).flat_map(|y| (86..106).map(move |x| [x, y]));
    let film = sgl_3d::Wetness {
        level: 1.,
        porosity: 1.,
    };
    let mut frame = 0;
    for wetness in [Some(film), None] {
        for _ in 0..SETTLE {
            rig.render(frame);
            frame += 1;
        }
        let history = rig.read(DiagnosticTarget::Antialiased);
        let before = rig.read(DiagnosticTarget::Composite);
        assert!(
            centre().any(|p| (history.at(p)[0] - before.at(p)[0]).abs() > 0.005),
            "expected subpixel accumulation"
        );
        // Material zero is the backing card. Only edit the strips.
        for &id in &materials[1..] {
            let mut values = rig.scene.material(id).unwrap();
            values.wetness = wetness;
            rig.scene.set_material(&gpu.queue, id, values).unwrap();
        }
        rig.render(frame);
        frame += 1;
        let current = rig.read(DiagnosticTarget::Composite);
        let resolved = rig.read(DiagnosticTarget::Antialiased);
        let peak = centre().map(|p| current.at(p)[0]).fold(0., f32::max);
        let expected = if wetness.is_some() { 0.15 } else { 0.5 };
        assert!((peak - expected).abs() < 0.001, "strip radiance {peak}");
        for p in centre() {
            assert_eq!(
                resolved.at(p)[..3],
                current.at(p)[..3],
                "{wetness:?} at {p:?}"
            );
        }
    }
}
