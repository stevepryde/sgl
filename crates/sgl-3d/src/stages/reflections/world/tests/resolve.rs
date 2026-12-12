//! The density a world-space ray is drawn with, as the lobe's functions
//! return it and as a real frame's trace stores it, and the resolve that
//! divides a reused ray by it, tone maps it and scatters its taps (D-119).
use super::{mirror_settings, plane, traced_pixels, wall};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::WorldSpaceReflections::Moving;
use crate::settings::{self, Settings};
use crate::{Backdrop, Camera, FrameInput, InstanceState, Mobility, Scene, test_support};
use glam::{DVec3, Mat4, Vec3};

/// The largest finite binary16 value, which the trace's Rgba16Float
/// direction target can hold (IEEE 754-2008, binary16: (2 − 2⁻¹⁰) × 2¹⁵).
const HALF_MAX: f32 = 65504.;

/// The density, over solid angle, of the direction a view `v` reflects
/// about the half vector `h`, in the tangent space of a GGX lobe of `alpha`
/// (z its normal): the visible normals' density D_v(h) = G1(v) max(0, v·h)
/// D(h) / v.z over the reflection's Jacobian 4 v·h (Heitz 2018, "Sampling
/// the GGX Distribution of Visible Normals"), with G1 = 1 / (1 + Λ) and
/// Λ = (−1 + √(1 + α² tan²θ)) / 2 (Heitz 2014, "Understanding the
/// Masking-Shadowing Function in Microfacet-Based BRDFs"), and GGX's
/// D = α² / (π (α² cos²θ + sin²θ)²) (Walter et al. 2007). Neither vector
/// need be unit; `v` lies above the horizon and `h` on the view's side.
fn reflected_density(alpha: f64, v: DVec3, h: DVec3) -> f64 {
    let (v, h) = (v.normalize(), h.normalize());
    let alpha2 = alpha * alpha;
    let sine2 = h.x * h.x + h.y * h.y;
    let d = alpha2 / (std::f64::consts::PI * (alpha2 * h.z * h.z + sine2).powi(2));
    let tangent2 = (v.x * v.x + v.y * v.y) / (v.z * v.z);
    let lambda = (-1. + (1. + alpha2 * tangent2).sqrt()) / 2.;
    let visible = v.dot(h).max(0.) * d / ((1. + lambda) * v.z);
    visible / (4. * v.dot(h))
}

/// Runs `entry` of `module`, which reads the vectors at group 0's binding
/// 90 and writes one at binding 91 for each of `count` cases.
fn evaluate(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    module: &'static crate::shading::Module,
    entry: &str,
    cases: &[[f32; 4]],
    count: usize,
) -> Vec<[f32; 4]> {
    let inputs = wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("cases"),
            contents: bytemuck::cast_slice(cases),
            usage: wgpu::BufferUsages::STORAGE,
        },
    );
    let outputs = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("results"),
        size: 16 * count as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[module]).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 90,
                resource: inputs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 91,
                resource: outputs.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count.div_ceil(64) as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    test_support::read_words(device, queue, &outputs)
        .chunks_exact(4)
        .map(|words| std::array::from_fn(|i| f32::from_bits(words[i])))
        .collect()
}

/// `world_sample_visible_ggx` of each case: the tangent-space view in its
/// first vector, the disk sample and perceptual roughness in its second.
static LOBE_SAMPLES: crate::shading::Module = crate::shading::Module {
    name: "world_lobe_samples_test",
    source: "@group(0) @binding(90) var<storage,read> lobe_cases:array<vec4<f32>>;\n@group(0) @binding(91) var<storage,read_write> lobe_samples:array<vec4<f32>>;\n@compute @workgroup_size(64) fn lobe_samples_of(@builtin(global_invocation_id) id:vec3<u32>) {\n if id.x<arrayLength(&lobe_samples) {\n  let view=lobe_cases[2u*id.x];\n  let disk=lobe_cases[2u*id.x+1u];\n  lobe_samples[id.x]=world_sample_visible_ggx(disk.xy,disk.z,view.xyz);\n }\n}\n",
    deps: &[&super::super::LOBE],
};

// Plausible defects: the density stored with a ray is the half vector's
// (Wicked's, which the resolve then divides the ray's BRDF by as though it
// were the ray's: wrong by 4 v·h, a factor of 4 at normal incidence and of
// 1/12 at a view cosine of 0.02); the reflected direction's density, which
// a narrow lobe takes far past binary16 towards the horizon (to 1 / (2 π
// roughness⁶), 9 million at roughness 0.051), stored uncapped, so the
// target holds +infinity and the ray weighs nothing; a view exactly at the
// horizon dividing 0 by 0, or one under it (a normal turned from the
// camera) returning a negative or unbounded density. Oracle: analytic, the
// papers' D_v(h) / (4 v·h) evaluated in f64 from the half vector the
// function returned, in another form than the shader's closed one; at the
// horizon, that formula's limit, taken a billionth above it. The sweep
// covers roughness from just above the mirror threshold (0.051) to the
// traced cutoff, views from the normal to under the horizon, and disk
// samples out to the importance bias's limit (radius² 0.9). 0.001 is some
// thousand times f32's rounding of the function's dozen operations and a
// fortieth of the least the half vector's density differs by wherever v·h
// lies outside 0.24 to 0.26.
#[test]
fn a_rays_density_is_its_reflected_directions_and_fits_binary16() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut cases = Vec::new();
    for roughness in [0.051f32, 0.08, 0.2, 0.45, 0.7] {
        for cosine in [1f64, 0.8, 0.5, 0.25, 0.1, 0.02, 0., -0.3] {
            for azimuth in [0.7f64, 4.] {
                let sine = (1. - cosine * cosine).sqrt();
                let view = [sine * azimuth.cos(), sine * azimuth.sin(), cosine].map(|c| c as f32);
                for radius2 in [0.02f64, 0.2, 0.45, 0.7, 0.9] {
                    for turn in 0..6 {
                        let angle = std::f64::consts::TAU * (f64::from(turn) + 0.25) / 6.;
                        let disk = [angle.cos(), angle.sin()].map(|c| (radius2.sqrt() * c) as f32);
                        cases.push((roughness, view, disk));
                    }
                }
            }
        }
    }
    let vectors = cases
        .iter()
        .flat_map(|&(roughness, [x, y, z], [u, v])| [[x, y, z, 0.], [u, v, roughness, 0.]])
        .collect::<Vec<_>>();
    let samples = evaluate(
        (&device, &queue),
        &LOBE_SAMPLES,
        "lobe_samples_of",
        &vectors,
        cases.len(),
    );
    let (mut capped, mut largest, mut worst) = (0, 0f64, 0f64);
    for (&(roughness, view, _), sample) in cases.iter().zip(&samples) {
        let density = sample[3];
        assert!(
            density.is_finite() && density > 0. && density <= HALF_MAX,
            "roughness {roughness}, view {view:?}: density {density} is not a positive binary16 value"
        );
        if view[2] < 0. {
            continue;
        }
        let alpha = f64::from(roughness).powi(2);
        let [x, y, z] = view.map(f64::from);
        let h = DVec3::from_array(std::array::from_fn(|i| f64::from(sample[i])));
        let uncapped = reflected_density(alpha, DVec3::new(x, y, z.max(1e-9)), h);
        let expected = uncapped.min(f64::from(HALF_MAX));
        capped += usize::from(uncapped > f64::from(HALF_MAX));
        largest = largest.max(uncapped);
        let error = (f64::from(density) - expected).abs() / expected;
        worst = worst.max(error);
        assert!(
            error < 0.001,
            "roughness {roughness}, view {view:?}, half vector {h:?}: density {density}, where the reflected direction's is {expected}"
        );
    }
    eprintln!(
        "{} lobe samples; {capped} past binary16, the largest {largest:.0}; worst relative error {worst:.2e}",
        cases.len()
    );
    assert!(
        capped > 0,
        "the sweep must reach densities binary16 cannot hold"
    );
}

/// A ray a real frame's trace stored: its receiver's view and its direction
/// in the receiver's tangent space (z the floor's normal), and the density
/// stored with it.
struct StoredRay {
    view: DVec3,
    direction: DVec3,
    density: f32,
}

/// The rays the trace stores on the first frame of a camera 2 m above a
/// metal floor of perceptual `roughness`, looking along `look` at nothing
/// else (a black sky, which the screen-space method misses, so every floor
/// tracing pixel lists a world ray; the method is Velvet, which traces
/// lobes to roughness 0.4; the moving cube `Moving` reaches lies behind the
/// camera), and the tracing grid's pixel count. Each ray's view is its
/// traced pixel's (`traced_pixels`), from the camera's matrices.
fn stored_rays(
    gpu: (&wgpu::Device, &wgpu::Queue),
    roughness: f32,
    look: Vec3,
) -> (Vec<StoredRay>, usize) {
    let (device, queue) = gpu;
    let size = [96, 64];
    let settings = Settings {
        reflection_method: settings::ReflectionMethod::Velvet,
        ..mirror_settings(Moving)
    };
    let mut renderer = TestRenderer::for_test(device, queue, size, &settings);
    let mut scene = Scene::new(device, queue);
    test_support::add_static(
        device,
        queue,
        &mut scene,
        plane([-500., 500.], [-500., 500.], 0., 1., 1., roughness),
    );
    let model = scene.add_asset(device, queue, wall()).unwrap().model;
    scene
        .add_instance(
            device,
            queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(0., 1., 50.)),
                ..InstanceState::new(model)
            },
            Mobility::Moving,
        )
        .unwrap();
    let eye = Vec3::new(0., 2., 0.);
    let camera = Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, eye + look, Vec3::Y),
        projection: crate::perspective(1., size[0] as f32 / size[1] as f32, 0.1),
        eye,
    };
    let mut input = FrameInput::new(camera);
    input.backdrop = Backdrop::Color([0.; 3]);
    input.camera_cut = true;
    let output = crate::view::targets::target(
        device,
        "world reflection densities",
        size,
        crate::shading::gbuffer::COLOR,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        &mut scene,
        &input,
        &settings,
        &output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(&mut scene);
    let stored = renderer
        .world_reflections()
        .expect("the frame ran world-space reflections")
        .test_direction_pdf();
    let texels = test_support::read(device, queue, stored.texture(), 8);
    let pixels = traced_pixels(gpu, size, 0);
    let unprojection = (camera.projection * camera.view).as_dmat4().inverse();
    // The floor's tangent space: its normal, +Y, as z.
    let tangent = |v: DVec3| DVec3::new(v.x, v.z, v.y);
    let rays = texels
        .chunks_exact(8)
        .zip(&pixels)
        .filter_map(|(texel, pixel)| {
            let [x, y, z, density] =
                std::array::from_fn(|c| test_support::half(&texel[c * 2..c * 2 + 2]));
            if density == 0. {
                return None;
            }
            let ndc = DVec3::new(
                (f64::from(pixel[0]) + 0.5) / f64::from(size[0]) * 2. - 1.,
                1. - (f64::from(pixel[1]) + 0.5) / f64::from(size[1]) * 2.,
                0.5,
            );
            let towards = unprojection.project_point3(ndc) - eye.as_dvec3();
            Some(StoredRay {
                view: tangent(-towards.normalize()),
                direction: tangent(Vec3::new(x, y, z).as_dvec3().normalize()),
                density,
            })
        })
        .collect();
    (rays, pixels.len())
}

// Plausible defect: the trace stores another density than the lobe's
// function returns for the ray it traces (the half vector's, or one drawn
// for another view or normal than the receiver's), which the function's
// own test cannot see. Oracle: analytic, at the real boundary: a frame
// through the renderer, the density in the trace's target against the
// papers' D_v(h) / (4 v·h) for the direction stored beside it, the view of
// the pixel that traced it and the floor's normal. Roughness 0.3 (alpha
// 0.09), where the stored direction says enough: binary16 keeps each of
// its components to a step of 2⁻¹¹ (a store that truncates loses a whole
// one), which turns the direction by at most 7e-4 rad, the half vector by
// half that, and the density, at its steepest (2 / alpha a radian), by
// 0.8%; the G-buffer's normal may be as far out, and the stored density a
// step of its own, 0.1%. 0.04 is twice their sum. The half vector's
// density differs from it by 4 v·h, more than 0.04 wherever v·h lies
// outside 0.24 to 0.26, as for nearly every ray of views whose cosines
// span 0.28 to 0.96.
#[test]
fn a_traced_rays_stored_density_is_its_directions() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (rays, tracing) = stored_rays((&device, &queue), 0.3, Vec3::new(0., -1., -1.));
    assert_eq!(
        rays.len(),
        tracing,
        "every tracing pixel looks at the floor and lists a ray"
    );
    let mut worst = 0f64;
    for ray in &rays {
        let expected = reflected_density(0.09, ray.view, ray.direction + ray.view);
        let error = (f64::from(ray.density) - expected).abs() / expected;
        worst = worst.max(error);
        assert!(
            error < 0.04,
            "view {:?}, ray {:?}: stored density {}, where the direction's is {expected}",
            ray.view,
            ray.direction,
            ray.density
        );
    }
    eprintln!(
        "{} stored rays; worst relative error {worst:.2e}",
        rays.len()
    );
}

// Plausible defect: the density a near-mirror's rays are stored with
// towards the horizon is not the reflected direction's, or is not a
// binary16 value. Oracle: bound, at the real boundary. A floor of roughness
// 0.051 under a camera looking 6° below the horizon has view cosines from
// about 0.004 (its far edge, 500 m away) up, and where the cosine is under
// 0.18 the density's peak, D(n) G1 / (4 n·v) with D(n) = 1 / (π alpha²) =
// 47 052, is past binary16's 65 504: every stored density is positive and
// finite, and some sit exactly at the cap. The half vector's density
// (Wicked's) peaks under 51 000 here and reaches no cap. A store of a
// larger value than the cap is +infinity where the device rounds it to
// nearest; this Apple device's stores truncate to the cap itself, so here
// the function's own test alone sees a missing cap.
#[test]
fn a_near_mirrors_grazing_densities_are_stored_finite() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (rays, _) = stored_rays((&device, &queue), 0.051, Vec3::new(0., -0.1, -1.));
    let grazing = rays.iter().filter(|ray| ray.view.z < 0.18).count();
    assert!(
        grazing > 100,
        "{grazing} of {} rays leave the floor at a view cosine under 0.18",
        rays.len()
    );
    let mut capped = 0;
    for ray in &rays {
        assert!(
            ray.density.is_finite() && ray.density > 0. && ray.density <= HALF_MAX,
            "view {:?}: stored density {}",
            ray.view,
            ray.density
        );
        capped += usize::from(ray.density == HALF_MAX);
    }
    eprintln!(
        "{} stored rays, {grazing} under a view cosine of 0.18, {capped} at binary16's largest value",
        rays.len()
    );
    assert!(
        capped > 0,
        "no density reached binary16's largest value, which the reflected direction's passes here"
    );
}

/// `world_ray_weight` of each case: the ray's direction and density in its
/// first vector, the view and perceptual roughness in its second, the
/// normal in its third.
static RAY_WEIGHTS: crate::shading::Module = crate::shading::Module {
    name: "world_ray_weights_test",
    source: "@group(0) @binding(90) var<storage,read> weight_cases:array<vec4<f32>>;\n@group(0) @binding(91) var<storage,read_write> ray_weights:array<vec4<f32>>;\n@compute @workgroup_size(64) fn ray_weights_of(@builtin(global_invocation_id) id:vec3<u32>) {\n if id.x<arrayLength(&ray_weights) {\n  let ray=weight_cases[3u*id.x];\n  let view=weight_cases[3u*id.x+1u];\n  let normal=weight_cases[3u*id.x+2u].xyz;\n  ray_weights[id.x]=vec4(world_ray_weight(ray.xyz,ray.w,view.xyz,normal,view.w,clamp(dot(normal,view.xyz),0.,1.)));\n }\n}\n",
    deps: &[&super::super::DENOISE],
};

// Plausible defect: a reused ray that points straight back along the
// receiver's view has no half vector, and the weight is taken at whatever
// normalising the zero sum returns: NaN where that divides 0 by 0, which
// poisons the texel's resolve and, through the history, the frames after;
// on a device that returns something finite, a weight for a ray no
// microfacet reflects. Oracle: bound; such a ray weighs nothing, since it
// leaves under the surface the view sees (n·l = −n·v) or, where the normal
// is turned from the view and n·l is above 0, the view sees no facet of
// it. Views and normals are axes, exact in f32; a normal opposite the view
// is the case whose n·l is 1.
#[test]
fn a_ray_straight_back_along_the_view_weighs_nothing() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let axes = [[1f32, 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let mut cases = Vec::new();
    for roughness in [0.045f32, 0.2, 0.7] {
        for [x, y, z] in axes {
            for sign in [1f32, -1.] {
                for [nx, ny, nz] in axes.map(|axis| axis.map(|c| c * sign)) {
                    cases.push([[-x, -y, -z, 1.], [x, y, z, roughness], [nx, ny, nz, 0.]]);
                }
            }
        }
    }
    let weights = evaluate(
        (&device, &queue),
        &RAY_WEIGHTS,
        "ray_weights_of",
        cases.as_flattened(),
        cases.len(),
    );
    for (case, weight) in cases.iter().zip(&weights) {
        assert_eq!(
            weight[0], 0.,
            "view and roughness {:?}, normal {:?}",
            case[1], case[2]
        );
    }
}

/// The side of the resolve fixture's full-resolution frame, and of its
/// tracing grid.
const RESOLVE_SIZE: u32 = 64;
const RESOLVE_REDUCED: u32 = RESOLVE_SIZE / super::super::DOWNSCALE;

/// The production resolve's colour over a lit, traced plane of perceptual
/// `roughness` facing the camera 10 m away, whose tracing pixel (x, y)
/// traced a ray of radiance and coverage `rays(x, y)`. Every ray has the
/// same direction, density and length, and every receiver the same depth,
/// so the taps a texel resolves all weigh the same: its resolve is the mean
/// of the rays its taps read, as the tone map weighs them.
fn resolved_rays(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    roughness: f32,
    rays: impl Fn(u32, u32) -> [f32; 4],
) -> Vec<[f32; 4]> {
    use wgpu::util::DeviceExt;
    let size = [RESOLVE_SIZE; 2];
    let reduced = [RESOLVE_REDUCED; 2];
    let texels = (size[0] * size[1]) as usize;
    let traced = (reduced[0] * reduced[1]) as usize;
    let normal = test_support::hdr_texture(device, queue, size, &vec![[0.; 4]; texels]);
    let material = test_support::hdr_texture(
        device,
        queue,
        size,
        &vec![crate::shading::gbuffer::encode_material(0., roughness, 0., 1.); texels],
    );
    let f0 = test_support::hdr_texture(device, queue, size, &vec![[1.; 4]; texels]);
    let indirect = test_support::hdr_texture(
        device,
        queue,
        reduced,
        &(0..reduced[1])
            .flat_map(|y| (0..reduced[0]).map(move |x| (x, y)))
            .map(|(x, y)| rays(x, y))
            .collect::<Vec<_>>(),
    );
    let direction =
        test_support::hdr_texture(device, queue, reduced, &vec![[0., 0., 1., 1.]; traced]);
    let target =
        |label, format, usage| super::super::texture(device, label, reduced, format, usage);
    let hdr = crate::shading::gbuffer::COLOR;
    let r32 = wgpu::TextureFormat::R32Float;
    let written = wgpu::TextureUsages::STORAGE_BINDING;
    let length = target("ray lengths", r32, wgpu::TextureUsages::COPY_DST);
    queue.write_texture(
        length.texture().as_image_copy(),
        bytemuck::cast_slice(&vec![10f32; traced]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(reduced[0] * 4),
            rows_per_image: Some(reduced[1]),
        },
        length.texture().size(),
    );
    let resolve = target("resolve", hdr, written | wgpu::TextureUsages::COPY_SRC);
    let variance = target("resolve variance", r32, written);
    let reprojection = target("hit depth", r32, written);
    let depth = crate::view::targets::target(
        device,
        "receiver depth",
        size,
        crate::shading::gbuffer::DEPTH,
    );
    let [w, h] = size.map(|side| side as f32);
    let [rw, rh] = reduced.map(|side| side as f32);
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&super::super::Params {
            inverse_view_projection: crate::perspective(std::f32::consts::FRAC_PI_2, 1., 0.1)
                .inverse()
                .to_cols_array_2d(),
            reprojection: Mat4::IDENTITY.to_cols_array_2d(),
            eye: [0., 0., 0., 0.1],
            full: [w, h, 1. / w, 1. / h],
            reduced: [rw, rh, 1. / rw, 1. / rh],
            frame: 0,
            rays: traced as u32,
            traced: 0.49,
            range: super::super::RANGE,
            previous_near: 0.1,
            fade: 0.1,
            jitter_delta: [0.; 2],
            ..super::super::Params::sequenced(0)
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("world reflection resolve"),
        source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&super::super::DENOISE]).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("world reflection resolve"),
        layout: None,
        module: &shader,
        entry_point: Some(super::super::WORLD_RESOLVE_ENTRY),
        compilation_options: Default::default(),
        cache: None,
    });
    let (tiles, groups) = super::every_tile(device, size, 1);
    let bind = |index, entries: &[(u32, &wgpu::TextureView)], buffer: (u32, &wgpu::Buffer)| {
        let mut entries = entries
            .iter()
            .map(|&(binding, view)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect::<Vec<_>>();
        entries.push(wgpu::BindGroupEntry {
            binding: buffer.0,
            resource: buffer.1.as_entire_binding(),
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(index),
            entries: &entries,
        })
    };
    let inputs = bind(
        0,
        &[
            (10, &indirect),
            (11, &direction),
            (12, &length),
            (20, &resolve),
            (21, &variance),
            (22, &reprojection),
        ],
        (60, &tiles),
    );
    let receivers = bind(
        3,
        &[(0, &depth), (1, &normal), (2, &material), (3, &f0)],
        (4, &params),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.01),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &inputs, &[]);
        pass.set_bind_group(3, &receivers, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], 1);
    }
    queue.submit([encoder.finish()]);
    test_support::read(device, queue, resolve.texture(), 8)
        .chunks_exact(8)
        .map(|texel| std::array::from_fn(|c| test_support::half(&texel[c * 2..c * 2 + 2])))
        .collect()
}

/// A number in 0..`range` for tracing pixel (x, y), with no pattern the
/// resolve's taps could follow.
fn scattered(x: u32, y: u32, range: u32) -> u32 {
    let mut h = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    h % range
}

/// The fixture's rays where a firefly lies among dim hits and misses: a
/// third miss, a third hit something dim and red, a third hit something
/// 400 times brighter and green, each hit with whole coverage.
const DIM: f32 = 0.5;
const FIREFLY: f32 = 200.;
fn firefly_rays(x: u32, y: u32) -> [f32; 4] {
    match scattered(x, y, 3) {
        0 => [0.; 4],
        1 => [DIM, 0., 0., 1.],
        _ => [0., FIREFLY, 0., 1.],
    }
}

// Plausible defect: the resolve's tone map weighs a ray's radiance by
// 1 / (1 + luminance) and its coverage not at all (Wicked's), so beside a
// firefly the resolved coverage says the bright hit covers its plain share
// of the lobe while the resolved radiance holds a hundredth of it: the
// composite takes that share off the probe and sky and puts next to
// nothing in its place. Oracle: analytic, with no model of the taps. Every
// ray of the fixture satisfies coverage = red / 0.5 + green / 200 (a miss 0
// = 0, either hit 1 = 1), a linear relation any one set of weights over
// whole samples preserves, so the resolve satisfies it at every texel
// exactly when coverage takes the weights radiance takes. The plane's
// roughness is 0.2, where the resolve reuses rays from its widest
// footprint. 0.002 is eight binary16 steps of a coverage of 1, for the
// three stored channels the relation reads; weighed plainly, a texel that
// reads one firefly and three misses is 0.24 from it.
#[test]
fn a_bright_hit_covers_as_little_of_the_lobe_as_it_adds_to_it() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let colours = resolved_rays((&device, &queue), 0.2, firefly_rays);
    let (mut mixed, mut worst) = (0, (0f32, 0, [0f32; 4]));
    for (index, colour) in colours.iter().enumerate() {
        let [red, green, _, coverage] = *colour;
        let apart = (coverage - (red / DIM + green / FIREFLY)).abs();
        if apart > worst.0 {
            worst = (apart, index, *colour);
        }
        // A firefly and a miss among the taps, whose weights differ most.
        mixed += usize::from(green > 0.001 && coverage < 0.9);
    }
    eprintln!(
        "{mixed} of {} texels resolve a firefly beside a miss; coverage is at most {} from its radiance's share",
        colours.len(),
        worst.0
    );
    assert!(
        mixed > 100,
        "{mixed} texels resolve a firefly beside a miss"
    );
    assert!(
        worst.0 < 0.002,
        "texel {} resolves {:?}: its coverage is {} from the share of rays its radiance holds",
        worst.1,
        worst.2,
        worst.0
    );
}

// Plausible defects: a mirror's resolve reuses its neighbours' rays (a
// footprint of two texels at roughness 0, Wicked's), which blurs a mirror
// reflection over the tracing texels beside it; or the footprint lies
// about the texel's corner (Wicked's), so even one narrower than a texel
// reads the texels up and left of it. Oracle: analytic. A footprint under
// one texel wide (roughness under 0.025: 0 here, and 0.02, whose footprint
// of 0.8 texels is not 0) holds the texel's own ray alone, so each texel
// resolves the ray its texture holds, hit or miss, to one binary16 step
// (at most 2⁻¹⁰ of the value, which a store that truncates loses to the
// tone map's round trip). A resolved miss holds the floor the pass writes,
// 0.00001.
#[test]
fn a_mirror_resolves_its_own_ray_alone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let rays = |x: u32, y: u32| {
        if scattered(x, y, 3) == 0 {
            [0.; 4]
        } else {
            super::resolved(x, y, 0, false)
        }
    };
    for roughness in [0., 0.02] {
        let colours = resolved_rays((&device, &queue), roughness, rays);
        let mut blurred = Vec::new();
        for (index, colour) in colours.iter().enumerate() {
            let (x, y) = (
                index as u32 % RESOLVE_REDUCED,
                index as u32 / RESOLVE_REDUCED,
            );
            let own = rays(x, y)
                .map(|channel| test_support::half(&test_support::to_half(channel).to_le_bytes()));
            if (0..4).any(|c| (colour[c] - own[c]).abs() > 0.0001 + 0.001 * own[c]) {
                blurred.push(((x, y), *colour, own));
            }
        }
        eprintln!(
            "roughness {roughness}: {} of {} texels resolve another ray than their own",
            blurred.len(),
            colours.len()
        );
        assert!(
            blurred.is_empty(),
            "roughness {roughness}: {} texels resolve another ray than their own: {:?}",
            blurred.len(),
            &blurred[..blurred.len().min(4)]
        );
    }
}

// Plausible defect: a rough receiver's four taps are all scattered over its
// footprint (Wicked's), eight texels wide at roughness 0.2, where they
// seldom land on the texel itself: the one ray drawn for this receiver's
// own view and normal is left out of its resolve, which then holds its
// neighbours' rays alone. Oracle: analytic. The first tap is the texel's
// own ray and the fixture's taps weigh the same, so with black hits (which
// the tone map leaves at weight 1) scattered over an eighth of the texels,
// a texel that hit resolves a coverage of at least a quarter, and one that
// missed at most three quarters, wherever the other three land (fewer
// count at the grid's edge, which only widens the own ray's share). 0.001
// is four binary16 steps of 1.
#[test]
fn a_rough_receivers_own_ray_is_a_quarter_of_its_resolve() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let hit = |x: u32, y: u32| scattered(x, y, 8) == 0;
    let colours = resolved_rays((&device, &queue), 0.2, |x, y| {
        [0., 0., 0., f32::from(u8::from(hit(x, y)))]
    });
    let (mut hits, mut left_out, mut taken_in) = (0, Vec::new(), Vec::new());
    for (index, colour) in colours.iter().enumerate() {
        let (x, y) = (
            index as u32 % RESOLVE_REDUCED,
            index as u32 / RESOLVE_REDUCED,
        );
        let coverage = colour[3];
        if hit(x, y) {
            hits += 1;
            if coverage < 0.25 - 0.001 {
                left_out.push(((x, y), coverage));
            }
        } else if coverage > 0.75 + 0.001 {
            taken_in.push(((x, y), coverage));
        }
    }
    eprintln!(
        "{hits} texels hit; {} of them resolve under a quarter coverage; {} texels that missed resolve over three quarters",
        left_out.len(),
        taken_in.len()
    );
    assert!(hits > 100, "{hits} texels hit");
    assert!(
        left_out.is_empty(),
        "{} of {hits} texels that hit resolve without their own ray: {:?}",
        left_out.len(),
        &left_out[..left_out.len().min(4)]
    );
    assert!(
        taken_in.is_empty(),
        "{} texels that missed resolve without their own ray: {:?}",
        taken_in.len(),
        &taken_in[..taken_in.len().min(4)]
    );
}
