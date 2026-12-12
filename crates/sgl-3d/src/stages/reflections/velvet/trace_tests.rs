//! The production trace on rays that never leave their receiver's pixel: a
//! mirror that faces the camera, on the optical axis under a perspective
//! projection and everywhere under an orthographic one. Read back as f32.
use super::hdr_tests::{dispatch, read, texture, upload};
use super::*;
use glam::Vec3;

/// Odd, so pixel `SIZE / 2` has its centre on the optical axis:
/// (32 + 0.5) / 65 is 0.5 in binary32, by division and by reciprocal.
const SIZE: u32 = 65;
const AXIS: usize = (SIZE / 2 * SIZE + SIZE / 2) as usize;
/// The mirror's view depth.
const MIRROR: f32 = -5.;

/// The trace's colour, mip level (as stored, over 14) and reprojection
/// depth for a mirror of `roughness` that fills the view at `MIRROR` and
/// faces the camera, with shading normal `normal` (view space), and the
/// mirror's device depth.
fn traced(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    orthographic: bool,
    normal: Vec3,
    roughness: f32,
) -> Traced {
    let velvet = Velvet::new(&crate::view::compile::Creator::now(device)).now();
    let size = [SIZE; 2];
    let targets = Targets::new(device, size, false);
    let projection = Mat4::from_diagonal(Vec4::new(1., -1., 1., 1.))
        * if orthographic {
            glam::camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 10., 0.1)
        } else {
            crate::perspective(1., 1., 0.1)
        };
    queue.write_buffer(
        &velvet.scene_data,
        0,
        bytemuck::bytes_of(&SceneData {
            projection: projection.to_cols_array_2d(),
            inv_projection: projection.inverse().to_cols_array_2d(),
            reprojection: Mat4::IDENTITY.to_cols_array_2d(),
            eye_offset: [0.; 4],
        }),
    );
    queue.write_buffer(
        &velvet.trace_params,
        0,
        bytemuck::bytes_of(&TraceParams {
            screen_size: size.map(|v| v as i32),
            mipmaps: targets.mipmaps as i32,
            num_steps: MAX_STEPS,
            distance_fade: FADE_OUT,
            curve_fade_in: FADE_IN,
            depth_tolerance: DEPTH_TOLERANCE,
            orthogonal: u32::from(orthographic),
        }),
    );
    let mirror = projection.project_point3(Vec3::new(0., 0., MIRROR)).z;
    let depth = texture(device, size, wgpu::TextureFormat::R32Float, targets.mipmaps);
    let depth_mips = targets::mip_views(&depth, targets.mipmaps);
    upload(
        queue,
        &depth,
        bytemuck::cast_slice(&vec![mirror; (SIZE * SIZE) as usize]),
        4,
    );
    let normals = texture(device, size, wgpu::TextureFormat::Rgba16Float, 1);
    let packed = [
        normal.x * 0.5 + 0.5,
        normal.y * 0.5 + 0.5,
        normal.z * 0.5 + 0.5,
        roughness,
    ]
    .map(crate::test_support::to_half);
    upload(
        queue,
        &normals,
        bytemuck::cast_slice(&vec![packed; (SIZE * SIZE) as usize]),
        8,
    );
    let radiance = texture(device, size, wgpu::TextureFormat::Rgba16Float, 1);
    upload(
        queue,
        &radiance,
        bytemuck::cast_slice(&vec![
            [crate::test_support::to_half(1.); 4];
            (SIZE * SIZE) as usize
        ]),
        8,
    );
    let view = wgpu::BindingResource::TextureView;
    let mut encoder = device.create_command_encoder(&Default::default());
    for m in 1..targets.mipmaps as usize {
        dispatch(
            device,
            &mut encoder,
            &velvet.hiz,
            &[(0, view(&depth_mips[m - 1])), (1, view(&depth_mips[m]))],
            size.map(|v| (v >> m).max(1)),
        );
    }
    dispatch(
        device,
        &mut encoder,
        &velvet.trace,
        &[
            (0, view(&radiance.create_view(&Default::default()))),
            (1, view(&depth.create_view(&Default::default()))),
            (2, view(&normals.create_view(&Default::default()))),
            (3, view(&targets.traced)),
            (4, view(&targets.mip_level)),
            (5, velvet.scene_data.as_entire_binding()),
            (6, velvet.trace_params.as_entire_binding()),
            (7, wgpu::BindingResource::Sampler(&velvet.linear)),
            (8, view(&targets.reprojection)),
            (9, view(&depth_mips[0])),
        ],
        size,
    );
    queue.submit([encoder.finish()]);
    let scalar = |view| -> Vec<f32> {
        read(device, queue, view, size)
            .iter()
            .map(|c| c[0])
            .collect()
    };
    (
        read(device, queue, &targets.traced, size),
        scalar(&targets.mip_level),
        scalar(&targets.reprojection),
        mirror,
    )
}

/// What `traced` returns.
type Traced = (Vec<[f32; 4]>, Vec<f32>, Vec<f32>, f32);

/// Nothing the trace wrote is NaN or infinite, and each of `texels`, whose
/// ray keeps its screen position, is a miss with its receiver's own
/// reprojection depth and a mip level the chain has; where the ray's travel
/// is `exactly` zero, no blur at all.
fn assert_clean_miss(case: &str, texels: &[usize], exactly: bool, result: &Traced) {
    let (color, mip, reprojection, mirror) = result;
    let nonfinite = color
        .iter()
        .flatten()
        .chain(mip)
        .chain(reprojection)
        .filter(|v| !v.is_finite())
        .count();
    assert_eq!(nonfinite, 0, "{case}: the trace wrote non-finite values");
    // The trace stores the mip level over 14; 65 texels make 7 levels.
    let coarsest = 6. / 14.;
    for &texel in texels {
        assert_eq!(color[texel], [0.; 4], "{case}: texel {texel} is a miss");
        assert!(
            (0. ..=coarsest).contains(&mip[texel]) && (!exactly || mip[texel] == 0.),
            "{case}: texel {texel} takes mip level {} of 14",
            mip[texel]
        );
        // A miss reprojects with its receiver, whose depth the fixture set.
        assert!(
            (reprojection[texel] - mirror).abs() <= mirror * 1e-5,
            "{case}: texel {texel} reprojects at {}, its receiver is at {mirror}",
            reprojection[texel]
        );
    }
}

// Plausible defect: the traversal divides by a ray's travel across the
// screen, so a ray that returns along its own view ray gives x / 0 and
// 0 * infinity, which reach the mip level the resolve samples at. Under a
// perspective projection that ray is the optical axis's, where a pixel's
// centre lies at an odd render size. A GPU's division need not put it there
// exactly (the Apple M5 leaves the ray a travel its rounding made, which
// Godot's traversal survives), so this holds either way: whatever the
// trace writes there is finite and a miss.
#[test]
fn a_ray_back_along_the_optical_axis_is_a_finite_miss() {
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    // The mirror's own normal, and a grazing shading normal, whose ray into
    // the surface the trace bounces off the geometry: both return along the
    // axis. Mirror-smooth, and rough enough to take the blur's cone.
    for normal in [Vec3::Z, Vec3::X] {
        for roughness in [0., 0.375] {
            let result = traced(&device, &queue, false, normal, roughness);
            assert_clean_miss(
                &format!("perspective, normal {normal}, roughness {roughness}"),
                &[AXIS],
                false,
                &result,
            );
        }
    }
}

// The same ray at every pixel, and exactly: an orthographic view's rays are
// parallel, so a mirror square to it returns each along its own pixel, and
// the two ends of the ray project through one position.
#[test]
fn an_orthographic_view_into_a_facing_mirror_is_a_finite_miss() {
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let all: Vec<usize> = (0..(SIZE * SIZE) as usize).collect();
    for roughness in [0., 0.375] {
        let result = traced(&device, &queue, true, Vec3::Z, roughness);
        assert_clean_miss(
            &format!("orthographic, roughness {roughness}"),
            &all,
            true,
            &result,
        );
    }
}
