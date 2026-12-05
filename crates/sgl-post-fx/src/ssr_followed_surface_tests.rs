//! PROVENANCE.md DFX-63: Crystal's production temporal pass over a plane the
//! camera follows along its view axis, as a chase camera follows a craft.
//! The plane keeps its view depth while the camera travels, so its motion
//! carries no screen motion and no depth motion, and the previous frame's
//! depth buffer holds the plane at the same depth. Reprojecting its current
//! point through the previous camera alone places it the camera's travel
//! further away.
use super::temporal_neighborhood_tests::{
    SIZE, camera, depth, depth_values, device, half, jittered, read_rgba16f, read_scalar,
    standing_at, texels, texture,
};
use super::*;
use crate::{CameraAttribs, post_fx_context::FrameDesc};

/// The device depth of camera Z `z` under `camera`'s projection, either
/// convention (column-major: the z row of columns 2 and 3, over w = z).
fn device_depth(camera: &CameraAttribs, z: f32) -> f32 {
    camera.m_proj[10] + camera.m_proj[14] / z
}

/// A glossy plane `z` m ahead of the camera, and the previous frame.
pub(super) struct Followed {
    pub reversed: bool,
    pub z: f32,
    /// The previous eye in current view space, with unchanged orientation.
    pub previous_eye: [f32; 3],
    /// Camera Z of the virtual reflection image.
    pub virtual_z: f32,
    /// The previous and this frame's projection jitter (NDC).
    pub jitter: [[f32; 2]; 2],
    /// The motion texel everywhere: NDC motion, depth motion, validity.
    pub motion: [f32; 4],
    /// The history radiance (grey) at pixel `(x, y)`, which frame 0 stores.
    pub history: fn(u32, u32) -> f32,
    /// This frame's resolved radiance (grey) at pixel `(x, y)`.
    pub current: fn(u32, u32) -> f32,
}

/// Two frames of the production temporal pass, every denoiser tile active:
/// frame 0 resets and stores `history`; at frame 1 the camera had stood
/// at `previous_eye`, with the plane `z` m ahead of it in both frames.
/// Returns frame 1's radiance and variance histories.
pub(super) fn followed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    f: &Followed,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let mut ssr = ScreenSpaceReflection::new(device);
    let mut context = PostFXContext::new(device, queue, Default::default());
    let context_flags = if f.reversed {
        post_fx_context::FeatureFlags::REVERSED_DEPTH
    } else {
        post_fx_context::FeatureFlags::NONE
    };
    let current = jittered(camera(f.reversed, 0), f.jitter[1]);
    let plane = device_depth(&current, f.z);
    let mut histories = None;
    for index in 0..2 {
        let previous = if index == 0 {
            current
        } else {
            jittered(
                standing_at(camera(f.reversed, 0), f.previous_eye),
                f.jitter[0],
            )
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let scene_depth = depth(device, &mut encoder, plane);
        let previous_depth = depth(device, &mut encoder, plane);
        let normal = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&[0., 0., -1., 0.]),
        );
        let material = texture(device, queue, wgpu::TextureFormat::R8Unorm, &[0]);
        let motion = texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba16Float,
            &half(&f.motion),
        );
        context.prepare_resources(
            device,
            &FrameDesc {
                index,
                width: SIZE[0],
                height: SIZE[1],
                output_width: SIZE[0],
                output_height: SIZE[1],
            },
            context_flags,
        );
        ssr.prepare_resources(device, &mut encoder, &mut context, FeatureFlags::NONE);
        ssr.prepare_shaders_and_pso(device);
        context.execute(&mut post_fx_context::RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            curr_depth_buffer_srv: &scene_depth,
            prev_depth_buffer_srv: &previous_depth,
            curr_camera: Some(&current),
            prev_camera: Some(&previous),
            camera_attribs_cb: None,
            pass_timestamps: None,
        });
        let radiance = if index == 0 { f.history } else { f.current };
        let input: Vec<u8> = (0..SIZE[1])
            .flat_map(|y| {
                (0..SIZE[0]).flat_map(move |x| {
                    let value = radiance(x, y);
                    half(&[value, value, value, 1.])
                })
            })
            .collect();
        let resources = ssr.resources.as_mut().unwrap();
        resources.resolved_radiance =
            texels(device, queue, wgpu::TextureFormat::Rgba16Float, &input);
        resources.resolved_variance =
            texture(device, queue, wgpu::TextureFormat::R16Float, &half(&[0.25]));
        resources.resolved_depth = texture(
            device,
            queue,
            wgpu::TextureFormat::R32Float,
            &device_depth(&current, f.virtual_z).to_le_bytes(),
        );
        resources.denoiser_tiles = texture(device, queue, wgpu::TextureFormat::R8Unorm, &[255]);
        let attribs = ScreenSpaceReflectionAttribs::default();
        let mut render = RenderAttributes {
            device,
            queue,
            device_context: &mut encoder,
            post_fx_context: &mut context,
            color_buffer_srv: &normal,
            depth_buffer_srv: &scene_depth,
            normal_buffer_srv: &normal,
            material_buffer_srv: &material,
            motion_vectors_srv: &motion,
            ssr_attribs: &attribs,
            pass_timestamps: None,
            reset_accumulation: false,
            frame_time: 1. / 60.,
        };
        ssr.update_constant_buffer(&render, false);
        ssr.reset_history(&mut render);
        ssr.compute_stencil_mask_and_extract_roughness(&mut render);
        ssr.compute_temporal_accumulation(&mut render);
        queue.submit([encoder.finish()]);
        let r = ssr.resources();
        let slot = (index & 1) as usize;
        histories = Some((
            read_rgba16f(device, queue, &r.radiance_history[slot]),
            read_scalar(device, queue, &r.variance_history[slot]),
        ));
    }
    histories.unwrap()
}

pub(super) fn checkerboard(x: u32, y: u32) -> f32 {
    ((x + y) % 2) as f32
}

/// A grey that rises by `RAMP` a pixel to the right.
const RAMP: f32 = 0.01;
fn ramp(x: u32, _: u32) -> f32 {
    0.25 + RAMP * x as f32
}

// Plausible defect: the disocclusion test compares the history's depth with
// the surface's current point reprojected through the previous camera, which
// holds only for a surface at rest. The plane is 2 m ahead now and was 2 m
// ahead of the previous camera, which stood 10 m further back; its current
// point lies 12 m from that camera, a relative difference of 10/12 from the
// 2 m history, beyond what the fallback search accepts (79.9 %), so no
// position supplies history. A uniform 0.75 history under a checkerboard of
// 0 and 1, whose 3x3 box (mean ± 2σ) holds 0.75 at every pixel, must carry
// over: radiance 0.05 × current + 0.95 × 0.75 and variance
// 0.1 × 0.25 + 0.9 × 1 = 0.925 (the reset frame's variance is 1), under
// both depth conventions. A pixel that keeps no history stores the current
// radiance and variance 1.
#[test]
fn a_surface_the_camera_follows_keeps_its_reflection_history() {
    let Some((device, queue)) = device() else {
        return;
    };
    for reversed in [false, true] {
        let (radiance, variance) = followed(
            &device,
            &queue,
            &Followed {
                reversed,
                z: 2.,
                previous_eye: [0., 0., -10.],
                virtual_z: 2.,
                jitter: [[0.; 2]; 2],
                motion: [0., 0., 0., 1.],
                history: |_, _| 0.75,
                current: |x, y| checkerboard(x, y),
            },
        );
        let mut lost = 0;
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let pixel = (y * SIZE[0] + x) as usize;
                let expected = 0.05 * checkerboard(x, y) + 0.95 * 0.75;
                // Binary16 steps at these values are under 0.001.
                if (radiance[pixel][0] - expected).abs() > 0.002
                    || (variance[pixel] - 0.925).abs() > 0.002
                {
                    lost += 1;
                }
            }
        }
        assert_eq!(
            lost, 0,
            "reversed={reversed}: {lost} pixels of the followed plane lost their history"
        );
    }
}

// Plausible defect: when the depth test fails at the reprojected position,
// the fallback search takes the first neighbour that passes, rows from -1
// and columns from -1, so on a uniform surface it reads history one pixel
// up and left, and a surface whose test fails every frame drifts. The plane
// is 8 m ahead now and was 8 m ahead of the previous camera, 2 m further
// back, and its motion carries no valid depth motion (W = 0), so the test
// takes the camera's reprojection: 10 m against the 8 m history, which fails
// at every position (exp(-0.2) < 0.9) and passes the search's halved
// threshold at every one. History and current radiance are the same ramp in
// x, so the incident point (this pixel) agrees with its neighbourhood and
// the camera-reprojected hit, nearer the centre, does not. Read at its own
// position the history gives the ramp at that pixel back; read one pixel to
// the left it is 0.95 × RAMP lower, which the 3x3 box (± 1.63 × RAMP)
// admits. Checked in the interior, at least 4 pixels from the centre column
// where the hit reprojection lands within 0.8 pixel of the pixel itself,
// within 0.4 × RAMP.
#[test]
fn the_fallback_search_keeps_a_followed_surfaces_history_in_place() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (radiance, variance) = followed(
        &device,
        &queue,
        &Followed {
            reversed: false,
            z: 8.,
            previous_eye: [0., 0., -2.],
            virtual_z: 8.,
            jitter: [[0.; 2]; 2],
            motion: [0., 0., 0., 0.],
            history: ramp,
            current: ramp,
        },
    );
    let mut drifted = Vec::new();
    for y in 1..SIZE[1] - 1 {
        for x in 1..SIZE[0] - 1 {
            if (x as f32 + 0.5 - SIZE[0] as f32 / 2.).abs() < 4. {
                continue;
            }
            let pixel = (y * SIZE[0] + x) as usize;
            assert!(
                variance[pixel] < 1.,
                "({x},{y}) kept no history: the search should accept the plane"
            );
            if (radiance[pixel][0] - ramp(x, y)).abs() > 0.4 * RAMP {
                drifted.push((x, y, ramp(x, y), radiance[pixel][0]));
            }
        }
    }
    assert!(
        drifted.is_empty(),
        "{} pixels read history from another position, first (x, y, expected, got): {:?}",
        drifted.len(),
        drifted.first()
    );
}

// Plausible defect: ComputeReprojection compares the current jittered pixel's
// expected previous depth against `g_TexturePrevDepth` at unjittered integer
// `vec2<i32>(PrevPos)`, omitting the previous-minus-current jitter delta and
// plane-exact bilinear interpolation. On a steep sloped plane under 0.9 px
// Halton jitter, linear depth changes by 12%..40% per texel, causing false
// primary disocclusion; on a fractional tangential pan (0.5 px along the
// constant-depth axis), the unaligned 9-position fallback search shifts to the
// adjacent depth-gradient neighbor (swapping the modulo-3 pattern).
// Oracle: perspective device depth is strictly affine in unjittered screen
// coordinates on any 3D plane, in both standard-Z and reversed-Z. Testing both
// Y-sloped and X-sloped planes under +/-0.45 px jitter (at rest and with 0.5 px
// tangential motion) proves the jitter-delta sign on both axes: every interior
// pixel must keep its exact unshifted blend `0.95 * prev + 0.05 * curr` and
// `variance == 0.925` within binary16 rounding (0.004).
#[test]
fn a_sloped_glossy_receiver_keeps_its_history_under_raster_jitter() {
    let Some((device, queue)) = device() else {
        return;
    };
    let pattern = |hi: f32, lo: f32| -> Vec<u8> {
        (0..SIZE[1])
            .flat_map(|y| {
                (0..SIZE[0]).flat_map(move |x| {
                    let v = if (x + y).is_multiple_of(3) { hi } else { lo };
                    half(&[v, v, v, 1.])
                })
            })
            .collect()
    };
    let pattern0 = pattern(0.85, 0.50);
    let pattern1 = pattern(0.80, 0.30);

    for reversed in [false, true] {
        for axis in [0usize, 1usize] {
            let mut ssr = ScreenSpaceReflection::new(&device);
            let mut context = PostFXContext::new(&device, &queue, Default::default());
            let context_flags = if reversed {
                post_fx_context::FeatureFlags::REVERSED_DEPTH
            } else {
                post_fx_context::FeatureFlags::NONE
            };
            let jitters = if axis == 1 {
                [
                    [0.0f32, 2.0 * 0.45 / SIZE[1] as f32],
                    [0.0, -2.0 * 0.45 / SIZE[1] as f32],
                ]
            } else {
                [
                    [2.0 * 0.45 / SIZE[0] as f32, 0.0f32],
                    [-2.0 * 0.45 / SIZE[0] as f32, 0.0],
                ]
            };
            let sloped_depth = |ndc_jitter: [f32; 2]| -> Vec<f32> {
                let mut out = vec![0f32; (SIZE[0] * SIZE[1]) as usize];
                for y in 0..SIZE[1] {
                    for x in 0..SIZE[0] {
                        let coord = if axis == 1 {
                            (y as f32 + 0.5) / SIZE[1] as f32 + 0.5 * ndc_jitter[1]
                        } else {
                            (x as f32 + 0.5) / SIZE[0] as f32 - 0.5 * ndc_jitter[0]
                        };
                        let d = if reversed {
                            (0.002 + 0.40 * coord).max(0.001)
                        } else {
                            (0.998 - 0.40 * coord).min(0.999)
                        };
                        out[(y * SIZE[0] + x) as usize] = d;
                    }
                }
                out
            };

            let d0 = sloped_depth(jitters[0]);
            let d1 = sloped_depth(jitters[1]);
            let cam0 = jittered(camera(reversed, 0), jitters[0]);
            let cam1 = jittered(camera(reversed, 1), jitters[1]);
            let normal = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0., 0., -1., 0.]),
            );
            let material = texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[0]);
            let motion = texture(
                &device,
                &queue,
                wgpu::TextureFormat::Rgba16Float,
                &half(&[0., 0., 0., 1.]),
            );
            let attribs = ScreenSpaceReflectionAttribs::default();
            let mut result = None;

            for index in 0..2u32 {
                let mut encoder = device.create_command_encoder(&Default::default());
                let curr_vals = if index == 0 { &d0 } else { &d1 };
                let prev_vals = &d0;
                let scene_depth = depth_values(&device, &queue, &mut encoder, curr_vals);
                let prev_depth = depth_values(&device, &queue, &mut encoder, prev_vals);
                let (curr_cam, prev_cam) = if index == 0 {
                    (&cam0, &cam0)
                } else {
                    (&cam1, &cam0)
                };
                context.prepare_resources(
                    &device,
                    &FrameDesc {
                        index,
                        width: SIZE[0],
                        height: SIZE[1],
                        output_width: SIZE[0],
                        output_height: SIZE[1],
                    },
                    context_flags,
                );
                ssr.prepare_resources(&device, &mut encoder, &mut context, FeatureFlags::NONE);
                ssr.prepare_shaders_and_pso(&device);
                context.execute(&mut post_fx_context::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    curr_depth_buffer_srv: &scene_depth,
                    prev_depth_buffer_srv: &prev_depth,
                    curr_camera: Some(curr_cam),
                    prev_camera: Some(prev_cam),
                    camera_attribs_cb: None,
                    pass_timestamps: None,
                });
                let resources = ssr.resources.as_mut().unwrap();
                resources.resolved_radiance = texels(
                    &device,
                    &queue,
                    wgpu::TextureFormat::Rgba16Float,
                    if index == 0 { &pattern0 } else { &pattern1 },
                );
                resources.resolved_variance = texture(
                    &device,
                    &queue,
                    wgpu::TextureFormat::R16Float,
                    &half(&[0.25]),
                );
                let depth_bytes: Vec<u8> = curr_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                resources.resolved_depth =
                    texels(&device, &queue, wgpu::TextureFormat::R32Float, &depth_bytes);
                resources.denoiser_tiles =
                    texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[255]);
                let mut render = RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &normal,
                    depth_buffer_srv: &scene_depth,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &attribs,
                    pass_timestamps: None,
                    reset_accumulation: false,
                    frame_time: 1. / 60.,
                };
                ssr.update_constant_buffer(&render, false);
                ssr.reset_history(&mut render);
                ssr.compute_stencil_mask_and_extract_roughness(&mut render);
                ssr.compute_temporal_accumulation(&mut render);
                queue.submit([encoder.finish()]);
                if index == 1 {
                    let r = ssr.resources();
                    result = Some((
                        read_rgba16f(&device, &queue, &r.radiance_history[1]),
                        read_scalar(&device, &queue, &r.variance_history[1]),
                    ));
                }
            }
            let (radiance, variance) = result.unwrap();
            let mut failed = 0usize;
            let mut worst_rad = 0f32;
            let mut worst_var = 0f32;
            for y in 2..(SIZE[1] - 2) {
                for x in 2..(SIZE[0] - 2) {
                    let pixel = (y * SIZE[0] + x) as usize;
                    let expected = if (x + y).is_multiple_of(3) {
                        0.95 * 0.85 + 0.05 * 0.80
                    } else {
                        0.95 * 0.50 + 0.05 * 0.30
                    };
                    let rad_err = (radiance[pixel][0] - expected).abs();
                    let var_err = (variance[pixel] - 0.925).abs();
                    if rad_err > 0.004 || var_err > 0.004 {
                        failed += 1;
                    }
                    worst_rad = worst_rad.max(rad_err);
                    worst_var = worst_var.max(var_err);
                }
            }
            assert_eq!(
                failed, 0,
                "reversed={reversed} axis={axis}: {failed} sloped pixels disoccluded or shifted under jitter (worst_rad={worst_rad:.5}, worst_var={worst_var:.5})"
            );
        }
    }
}
