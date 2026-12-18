//! Independent mathematical oracles for normal-map specular antialiasing
//! (`pbr_toksvig_variance` and `pbr_filtered_roughness` in `pbr.wgsl`):
//!
//! 1. 64×64 f64 supersampled GGX ground-truth integration across sinusoidal,
//!    checkerboard, and isotropic Gaussian normal distributions, verifying
//!    that `2 * scale² * shortfall / len` added to `alpha²` tracks the true
//!    convolved lobe energy and width closely (and outperforms both no AA and
//!    a 1× factor).
//! 2. Exhaustive 8-bit UNORM hemisphere quantization check, verifying that the
//!    `0.994` length floor eliminates roughness stippling on un-minified
//!    smooth normal maps while preserving variance on minified mips, and that
//!    measuring length before `normal_scale` gives zero false variance for
//!    `normal_scale != 1`.
//! 3. Direct GPU execution of the production `shading::PBR` WGSL functions
//!    against the f64 formulas, including two-step additive composition.
use super::*;
use std::f64::consts::PI;
use wgpu::util::DeviceExt;

const TOKSVIG_LENGTH_FLOOR: f64 = 0.994;
const TOKSVIG_MAX_VARIANCE: f64 = 0.5;
const MIN_PERCEPTUAL_ROUGHNESS: f64 = 0.045;

fn d_ggx_f64(alpha: f64, ndoth: f64) -> f64 {
    let one_minus = 1.0 - ndoth * ndoth;
    let a = ndoth * alpha;
    let k = alpha / (one_minus + a * a);
    k * k / PI
}

fn v_smith_f64(alpha: f64, ndotv: f64, ndotl: f64) -> f64 {
    let a2 = alpha * alpha;
    let lv = ndotl * ((ndotv - a2 * ndotv) * ndotv + a2).sqrt();
    let ll = ndotv * ((ndotl - a2 * ndotl) * ndotl + a2).sqrt();
    0.5 / (lv + ll).max(1e-6)
}

fn eval_ggx_radiance(n: [f64; 3], v: [f64; 3], l: [f64; 3], alpha: f64) -> f64 {
    let nv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).max(0.0);
    let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
    if nv <= 0.0 || nl <= 0.0 {
        return 0.0;
    }
    let h = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
    let hlen = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    let nh = ((n[0] * h[0] + n[1] * h[1] + n[2] * h[2]) / hlen).max(0.0);
    d_ggx_f64(alpha, nh) * v_smith_f64(alpha, nv, nl) * nl
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn toksvig_variance_f64(raw: [f64; 3], scale: f64) -> f64 {
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
        .sqrt()
        .clamp(0.01, 1.0);
    let shortfall = (TOKSVIG_LENGTH_FLOOR - len).max(0.0);
    (2.0 * scale * scale * shortfall / len).min(TOKSVIG_MAX_VARIANCE)
}

fn filtered_roughness_f64(rough: f64, variance: f64) -> f64 {
    let perceptual = rough.clamp(MIN_PERCEPTUAL_ROUGHNESS, 1.0);
    let alpha = perceptual * perceptual;
    let alpha2 = (alpha * alpha + variance).clamp(0.0, 1.0);
    alpha2.sqrt().sqrt()
}

/// Stratified 64×64 sub-pixel normal field for a named micro-geometry pattern.
fn subpixel_normals(kind: &str, slope: f64) -> Vec<[f64; 3]> {
    const N: usize = 64;
    let mut normals = Vec::with_capacity(N * N);
    for j in 0..N {
        let v = (j as f64 + 0.5) / N as f64;
        for i in 0..N {
            let u = (i as f64 + 0.5) / N as f64;
            let n = match kind {
                "sin2d" => {
                    let nx = slope * (2.0 * PI * u).cos() * (2.0 * PI * v).sin();
                    let ny = slope * (2.0 * PI * u).sin() * (2.0 * PI * v).cos();
                    normalize3([nx, ny, 1.0])
                }
                "checker" => {
                    let sx = if i < N / 2 { 1.0 } else { -1.0 };
                    let sy = if j < N / 2 { 1.0 } else { -1.0 };
                    normalize3([slope * sx, slope * sy, 1.0])
                }
                "gaussian" => {
                    // Stratified inverse-CDF radial/azimuthal 2D isotropic
                    // Gaussian slope field with per-axis std dev `slope / sqrt(2)`.
                    let sigma = slope / 2.0_f64.sqrt();
                    let r = (-2.0 * (1.0 - v).max(1e-9).ln()).sqrt() * sigma;
                    let phi = 2.0 * PI * u;
                    normalize3([r * phi.cos(), r * phi.sin(), 1.0])
                }
                other => panic!("unknown field {other}"),
            };
            normals.push(n);
        }
    }
    normals
}

// Plausible defects: dropping the factor of 2 when converting Toksvig's
// Blinn-Phong variance `(1 - L) / L` to GGX `alpha²` (`s = 2 / alpha²`),
// adding variance to perceptual roughness `r` instead of `alpha²`, or leaving
// minified normals unfiltered so specular highlights spike when normals cancel.
// The oracle is exact 64×64 f64 supersampled GGX radiance averaged over light
// directions sweeping 0°..60° from normal incidence.
#[test]
fn toksvig_ggx_tracks_supersampled_f64_oracle_across_normal_distributions() {
    let view = [0.0, 0.0, 1.0];
    let angles: Vec<f64> = (0..=30).map(|k| (k as f64 * 2.0).to_radians()).collect();

    for kind in ["gaussian", "sin2d", "checker"] {
        for slope in [0.20, 0.40, 0.65] {
            let normals = subpixel_normals(kind, slope);
            let inv_n = 1.0 / normals.len() as f64;
            let mean_raw = normals.iter().fold([0.0; 3], |acc, n| {
                [
                    acc[0] + n[0] * inv_n,
                    acc[1] + n[1] * inv_n,
                    acc[2] + n[2] * inv_n,
                ]
            });
            let len =
                (mean_raw[0] * mean_raw[0] + mean_raw[1] * mean_raw[1] + mean_raw[2] * mean_raw[2])
                    .sqrt();
            let mean_n = [mean_raw[0] / len, mean_raw[1] / len, mean_raw[2] / len];

            for rough in [0.08, 0.15, 0.30] {
                let alpha = rough * rough;
                let mut gt_curve = Vec::with_capacity(angles.len());
                for &theta in &angles {
                    // Azimuth-averaged ground truth over 4 symmetric angles.
                    let mut sum = 0.0;
                    for a in 0..4 {
                        let phi = a as f64 * (PI * 0.5);
                        let l = [
                            theta.sin() * phi.cos(),
                            theta.sin() * phi.sin(),
                            theta.cos(),
                        ];
                        sum += normals
                            .iter()
                            .map(|&n| eval_ggx_radiance(n, view, l, alpha))
                            .sum::<f64>()
                            * inv_n;
                    }
                    gt_curve.push(sum * 0.25);
                }

                let rms = |filtered_alpha: f64| -> f64 {
                    let mut err = 0.0;
                    let mut wsum = 0.0;
                    for (&theta, &gt) in angles.iter().zip(&gt_curve) {
                        let l = [theta.sin(), 0.0, theta.cos()];
                        let pred = eval_ggx_radiance(mean_n, view, l, filtered_alpha);
                        let w = theta.sin().max(0.01);
                        err += w * (pred - gt) * (pred - gt);
                        wsum += w;
                    }
                    (err / wsum).sqrt()
                };

                let rms_unfiltered = rms(alpha);
                let var_2x = toksvig_variance_f64(mean_raw, 1.0);
                let var_1x = (var_2x * 0.5).min(TOKSVIG_MAX_VARIANCE);
                let r_2x = filtered_roughness_f64(rough, var_2x);
                let r_1x = filtered_roughness_f64(rough, var_1x);
                let rms_2x = rms(r_2x * r_2x);
                let rms_1x = rms(r_1x * r_1x);

                eprintln!(
                    "oracle {kind:8} slope={slope:.2} r={rough:.2} L={len:.4}: rms none={rms_unfiltered:.3} 1x={rms_1x:.3} 2x={rms_2x:.3}"
                );
                // Toksvig must drastically cut specular aliasing error vs unfiltered:
                // >5x on isotropic Gaussian normals across all tested slopes and
                // roughnesses, and >35% even on the mildest non-Gaussian bimodal wave.
                let max_ratio = if kind == "gaussian" { 0.20 } else { 0.65 };
                assert!(
                    rms_2x < rms_unfiltered * max_ratio,
                    "{kind} slope={slope} r={rough}: 2x Toksvig rms {rms_2x} did not beat {max_ratio}x unfiltered {rms_unfiltered}"
                );
                // On smooth isotropic Gaussian & sinusoidal distributions, 2x is
                // the exact GGX variance factor and strictly beats 1x.
                if kind == "gaussian" || kind == "sin2d" {
                    assert!(
                        rms_2x < rms_1x,
                        "{kind} slope={slope} r={rough}: expected 2x ({rms_2x}) to beat 1x ({rms_1x})"
                    );
                }
            }
        }
    }
}

// Plausible defects: omitting the 8-bit quantization floor so smooth un-minified
// tilted normal maps stipple into rough patches; or measuring `length()` after
// scaling xy by `normal_scale`, which falsely shrinks `length` on a constant
// tilted normal when `normal_scale < 1`.
#[test]
fn quantization_floor_and_normal_scale_preserve_smooth_eight_bit_normals() {
    let mut min_quantized_len = 1.0_f64;
    for iz in 1..=100 {
        let z = iz as f64 / 100.0;
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        for deg in 0..360 {
            let phi = (deg as f64).to_radians();
            let n = [r_xy * phi.cos(), r_xy * phi.sin(), z];
            let q = n.map(|c| ((c * 0.5 + 0.5) * 255.0).round() / 255.0);
            let raw = q.map(|c| c * 2.0 - 1.0);
            let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            min_quantized_len = min_quantized_len.min(len);
            for scale in [0.0, 0.25, 0.5, 1.0, 2.0] {
                let var = toksvig_variance_f64(raw, scale);
                assert_eq!(
                    var, 0.0,
                    "constant 8-bit unit normal {n:?} (len={len}) with scale={scale} produced false Toksvig variance {var}"
                );
            }
        }
    }
    assert!(
        min_quantized_len >= TOKSVIG_LENGTH_FLOOR,
        "worst 8-bit unit normal len {min_quantized_len} fell below floor {TOKSVIG_LENGTH_FLOOR}"
    );

    // Genuine minified 8-bit opposing slopes must produce monotonically
    // increasing Toksvig variance, and zero when normal_scale == 0.
    let mut prev_var = 0.0;
    for slope in [0.15, 0.25, 0.40, 0.60] {
        let inv = 1.0 / (slope * slope + 1.0_f64).sqrt();
        let q1 = [slope * inv, 0.0, inv].map(|c| ((c * 0.5 + 0.5) * 255.0).round());
        let q2 = [-slope * inv, 0.0, inv].map(|c| ((c * 0.5 + 0.5) * 255.0).round());
        let qm = [0, 1, 2].map(|k| ((q1[k] + q2[k]) * 0.5).round() / 255.0);
        let raw = qm.map(|c| c * 2.0 - 1.0);
        let var = toksvig_variance_f64(raw, 1.0);
        assert!(
            var > prev_var,
            "minified 8-bit slope {slope}: variance {var} not greater than previous {prev_var}"
        );
        assert_eq!(toksvig_variance_f64(raw, 0.0), 0.0);
        assert!(
            (toksvig_variance_f64(raw, 0.5) - var * 0.25).abs() < 1e-12
                || var * 0.25 >= TOKSVIG_MAX_VARIANCE
        );
        prev_var = var;
    }
}

// Plausible defects: WGSL `pbr_toksvig_variance` or `pbr_filtered_roughness`
// diverging from the f64 specification, dividing by zero on a degenerate
// `(0.5, 0.5, 0.5)` normal texel, or losing additive variance equivalence when
// Toksvig is applied in `raster_material` before `pbr_kernel_roughness` in
// `raster_surface`.
#[test]
fn gpu_pbr_toksvig_and_filtered_roughness_match_f64_oracle() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Case {
        raw: [f32; 3],
        scale: f32,
        rough: f32,
        kernel: f32,
        _pad: [f32; 2],
    }

    let cases = [
        // Flat normal (128, 128, 255) with various normal_scale values.
        Case {
            raw: [1.0 / 255.0, 1.0 / 255.0, 1.0],
            scale: 1.0,
            rough: 0.1,
            kernel: 0.0,
            _pad: [0.0; 2],
        },
        Case {
            raw: [1.0 / 255.0, 1.0 / 255.0, 1.0],
            scale: 0.5,
            rough: 0.1,
            kernel: 0.0,
            _pad: [0.0; 2],
        },
        // Worst-case 8-bit quantized unit normal (227, 197, 164).
        Case {
            raw: [
                227.0 / 255.0 * 2.0 - 1.0,
                197.0 / 255.0 * 2.0 - 1.0,
                164.0 / 255.0 * 2.0 - 1.0,
            ],
            scale: 1.0,
            rough: 0.05,
            kernel: 0.0,
            _pad: [0.0; 2],
        },
        // Minified normals of decreasing length.
        Case {
            raw: [0.0, 0.0, 0.98],
            scale: 1.0,
            rough: 0.1,
            kernel: 0.02,
            _pad: [0.0; 2],
        },
        Case {
            raw: [0.0, 0.0, 0.95],
            scale: 1.0,
            rough: 0.1,
            kernel: 0.05,
            _pad: [0.0; 2],
        },
        Case {
            raw: [0.0, 0.0, 0.90],
            scale: 0.5,
            rough: 0.15,
            kernel: 0.03,
            _pad: [0.0; 2],
        },
        Case {
            raw: [0.0, 0.0, 0.90],
            scale: -1.0,
            rough: 0.15,
            kernel: 0.03,
            _pad: [0.0; 2],
        },
        Case {
            raw: [0.0, 0.0, 0.85],
            scale: 0.0,
            rough: 0.1,
            kernel: 0.01,
            _pad: [0.0; 2],
        },
        Case {
            raw: [0.0, 0.0, 0.70],
            scale: 1.5,
            rough: 0.2,
            kernel: 0.1,
            _pad: [0.0; 2],
        },
        // Degenerate zero normal (0.5, 0.5, 0.5) must clamp safely to max variance.
        Case {
            raw: [0.0, 0.0, 0.0],
            scale: 1.0,
            rough: 0.1,
            kernel: 0.0,
            _pad: [0.0; 2],
        },
    ];

    let shader_source = format!(
        "{}\n{}",
        compose(&[&shader::SHADER_CONTRACT]),
        r#"
struct Case {
 raw:vec3<f32>,
 scale:f32,
 rough:f32,
 kernel:f32,
 _pad:vec2<f32>,
}
@group(0) @binding(0) var<storage,read> cases:array<Case>;
@group(0) @binding(1) var<storage,read_write> out:array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 if id.x>=arrayLength(&cases) {return;}
 let c=cases[id.x];
 let tok=pbr_toksvig_variance(c.raw,c.scale);
 let combined=pbr_filtered_roughness(c.rough,tok+c.kernel);
 let step1=select(c.rough,pbr_filtered_roughness(c.rough,tok),tok>0.);
 let two_step=pbr_filtered_roughness(step1,c.kernel);
 out[id.x]=vec4(tok,combined,two_step,sgl_filter_roughness(c.rough,tok+c.kernel));
}
"#
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("specular aa oracle"),
        source: wgpu::ShaderSource::Wgsl(shader_source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("specular aa oracle"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let byte_size = (cases.len() * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: byte_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: byte_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, byte_size);
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let results: Vec<[f32; 4]> =
        bytemuck::pod_collect_to_vec(&readback.get_mapped_range(..).unwrap());

    for (index, (case, res)) in cases.iter().zip(&results).enumerate() {
        let raw_f64 = case.raw.map(f64::from);
        let expected_tok = toksvig_variance_f64(raw_f64, f64::from(case.scale));
        let expected_rough =
            filtered_roughness_f64(f64::from(case.rough), expected_tok + f64::from(case.kernel));
        assert_eq!(
            res[3].to_bits(),
            res[1].to_bits(),
            "public roughness helper"
        );
        assert!(res[0].is_finite() && res[1].is_finite() && res[2].is_finite());
        assert!(
            (f64::from(res[0]) - expected_tok).abs() < 1e-5,
            "case {index}: GPU toksvig {} != expected {expected_tok}",
            res[0]
        );
        assert!(
            (f64::from(res[1]) - expected_rough).abs() < 1e-5,
            "case {index}: GPU combined roughness {} != expected {expected_rough}",
            res[1]
        );
        assert!(
            (res[1] - res[2]).abs() < 1e-5,
            "case {index}: single-step roughness {} != two-step roughness {}",
            res[1],
            res[2]
        );
    }
}
