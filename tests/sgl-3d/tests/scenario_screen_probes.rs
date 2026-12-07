//! Screen probes (`DynamicGiQuality::Ultra`, the architecture's Screen
//! probes) in the scenario harness (`specs/testing.md`, "SGL3D scenario
//! harness"): the light they gather against closed forms, what they must
//! not leak or smear, and what their history keeps and drops. Each test
//! runs alone by name.
//!
//! The scenes are lit by surfaces of known radiance (unlit quads, a uniform
//! hemisphere light) and seen on lit grey receivers. The probes' light is
//! read where the stage leaves it (`DiagnosticTarget::ScreenProbeLight`):
//! the irradiance about a pixel's normal over π, which a uniform
//! surrounding of radiance L makes L. The picture is read from the linear
//! scene before tone mapping (`DiagnosticTarget::Composite`).
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::{Pose, View};
use scenario::image::{Image, Region};
use scenario::rig::{Gpu, Quad, Rig, Shape, gpu};
use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
use sgl_3d::diagnostics::{self, DiagnosticTarget};
use sgl_3d::glam::{DVec3, Vec3};
use sgl_3d::settings::{AmbientOcclusionQuality, Antialiasing, DynamicGiQuality};
use sgl_3d::{DynamicGiVolume, HemisphereLight, InstanceId, InstanceState, Mobility};

/// A closed box about `centre`, `size` metres across, lit, rough and
/// dielectric, of `albedo`, emitting `emission`, its faces seen from
/// outside.
fn slab(centre: Vec3, size: Vec3, albedo: f32, emission: f32) -> Asset {
    let half = size * 0.5;
    let faces = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y, Vec3::X),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (normal, right, up) in faces {
        let first = vertices.len() as u32;
        for (u, v) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
            vertices.push(Vertex {
                uv1: [0.; 2],
                position: (centre + (normal + right * u + up * v) * half).to_array(),
                normal: normal.to_array(),
                uv: [0.; 2],
                color: [1.; 4],
                tangent: [1., 0., 0., 1.],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
            });
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|corner| first + corner));
    }
    Asset {
        meshes: vec![CpuMesh {
            vertices,
            indices,
            material: 0,
            deformation: Default::default(),
        }],
        materials: vec![Material {
            name: "screen probe fixture".into(),
            base: [albedo, albedo, albedo, 1.],
            emissive: [emission; 3],
            metallic: 0.,
            roughness: 1.,
            // No specular lobe: the surface's response to its irradiance
            // over π is its albedo, at a ray's hit and in the picture.
            specular: 0.,
            ..Material::default()
        }],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// The receivers' diffuse reflectance.
const ALBEDO: f32 = 0.5;

/// A rig of one view through `lens` from `eye` looking along -Z, under a
/// black sky with no fill, with dynamic GI at `quality` over a volume of
/// probes a metre apart about the origin.
fn rig(gpu: &Gpu, lens: View, eye: Vec3, quality: DynamicGiQuality) -> Rig {
    rig_with(gpu, lens, eye, quality, Antialiasing::Off)
}

fn rig_with(
    gpu: &Gpu,
    lens: View,
    eye: Vec3,
    quality: DynamicGiQuality,
    antialiasing: Antialiasing,
) -> Rig {
    let mut rig = Rig::new(gpu, lens, antialiasing, 0.);
    for view in &mut rig.views {
        view.settings.dynamic_gi = quality;
    }
    surround(&mut rig, 0.);
    rig.look(Pose::at(eye));
    let volume = DynamicGiVolume {
        origin: Vec3::splat(-3.),
        spacing: Vec3::ONE,
        probes: [7; 3],
    };
    rig.scene
        .set_dynamic_gi_volumes(&rig.gpu.device, &[volume])
        .expect("the volume");
    rig
}

/// Surrounds the scene with `radiance` from every direction: what a ray
/// that leaves the scene returns.
fn surround(rig: &mut Rig, radiance: f32) {
    for view in &mut rig.views {
        // A hemisphere light's radiance is its colour times its intensity
        // over π.
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [1.; 3],
            ground_color: [1.; 3],
            intensity: radiance * std::f32::consts::PI,
        };
    }
}

/// Adds `asset` as a static instance where it was modelled.
fn place(rig: &mut Rig, asset: Asset) -> InstanceId {
    let Gpu { device, queue } = &rig.gpu;
    let model = rig.scene.add_asset(device, queue, asset).unwrap().model;
    rig.scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .unwrap()
}

/// Adds an unlit quad of `radiance` between `corners`, seen from both
/// sides.
fn panel(rig: &mut Rig, corners: [Vec3; 4], radiance: f32) -> InstanceId {
    let shape = Shape {
        quads: vec![Quad { corners, radiance }],
        blend: None,
    };
    rig.add_static(&shape, Pose::at(Vec3::ZERO), 0)
}

/// The pixels of the last frame that show `instance`, `inset` pixels inside
/// its outline.
fn seen(rig: &Rig, instance: InstanceId, inset: u32) -> Region {
    rig.read(DiagnosticTarget::SourceId)
        .region_of(diagnostics::source_id(instance))
        .eroded(inset)
}

/// The least and the most of `image`'s red, green and blue over `region`.
fn range(image: &Image, region: &Region) -> [f32; 2] {
    assert!(!region.is_empty(), "no pixel to read");
    region
        .iter()
        .fold([f32::INFINITY, 0.], |[low, high], pixel| {
            let [r, g, b, _] = image.at(pixel);
            [low.min(r.min(g).min(b)), high.max(r.max(g).max(b))]
        })
}

/// The furnace's view: 96 pixels square, six probe tiles a side.
const FURNACE: View = View {
    size: [96, 96],
    fov_y: 1.,
    near: 0.05,
};

/// A wall facing the camera a metre ahead, meeting an unlit floor of
/// `radiance` below the view's middle, under a surrounding of `radiance`:
/// every ray a probe on the wall traces returns `radiance`. Returns the rig
/// and the wall.
fn furnace(
    gpu: &Gpu,
    radiance: f32,
    antialiasing: Antialiasing,
    occlusion: AmbientOcclusionQuality,
) -> (Rig, InstanceId) {
    let mut rig = rig_with(
        gpu,
        FURNACE,
        Vec3::ZERO,
        DynamicGiQuality::Ultra,
        antialiasing,
    );
    rig.views[0].settings.ambient_occlusion = occlusion;
    surround(&mut rig, radiance);
    let wall = place(
        &mut rig,
        slab(Vec3::new(0., 0., -1.1), Vec3::new(6., 6., 0.2), ALBEDO, 0.),
    );
    // The floor meets the wall in a crease the view holds, which ambient
    // occlusion darkens.
    let floor = [
        Vec3::new(-3., -0.3, -1.),
        Vec3::new(3., -0.3, -1.),
        Vec3::new(3., -0.3, 1.),
        Vec3::new(-3., -0.3, 1.),
    ];
    panel(&mut rig, floor, radiance);
    (rig, wall)
}

/// Plausible defect: the probes' light is not the irradiance its rays
/// carry: the octahedral texels' weights do not sum to the cosine lobe's
/// integral, a texel below a probe's horizon dims it, the interpolation's
/// weights do not sum to one, or the completion scales the light again.
/// The fixture: a wall whose every probe ray returns radiance L, from an
/// unlit floor or from the surrounding. Closed-form oracle: the irradiance
/// over π of a uniform surrounding is L, so the probes' light reads L at
/// every lit pixel, within a thousandth in the first frame, whose probes
/// trace every texel, and in a larger view's, whose probes trace half of
/// theirs, and within a hundredth after the lattice has moved through a
/// jitter cycle under TAA. With L = 0 the picture is exactly black.
#[test]
fn a_furnace_gathers_its_own_radiance() {
    let Some(gpu) = gpu() else { return };
    let radiance = 0.5;
    let (mut rig, wall) = furnace(
        &gpu,
        radiance,
        Antialiasing::Off,
        AmbientOcclusionQuality::Off,
    );
    rig.render(0);
    let lit = seen(&rig, wall, 0);
    assert!(lit.len() > 4000, "the wall covers {} pixels", lit.len());
    let [low, high] = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
    eprintln!("first frame: {low}..={high} of {radiance}");
    assert!(
        (low / radiance - 1.).abs() <= 1e-3 && (high / radiance - 1.).abs() <= 1e-3,
        "the first frame's light is {low}..={high}, not {radiance}"
    );
    let picture = range(&rig.read(DiagnosticTarget::Composite), &lit);
    assert!(picture[0] > 0.1 * radiance, "the wall shows {picture:?}");

    // A view six times the size, whose 1,444 probes trace 20 rays each in
    // their first frame, of the 35 or so texels over a probe's horizon: the
    // texels a probe has not traced take the mean of those it has.
    let (mut rig, wall) = furnace(
        &gpu,
        radiance,
        Antialiasing::Off,
        AmbientOcclusionQuality::Off,
    );
    rig.views[0].lens = FURNACE.scaled(6);
    rig.render(0);
    let lit = seen(&rig, wall, 0);
    let [low, high] = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
    eprintln!("first frame, a ray for every other texel: {low}..={high} of {radiance}");
    assert!(
        (low / radiance - 1.).abs() <= 1e-3 && (high / radiance - 1.).abs() <= 1e-3,
        "the larger view's first frame's light is {low}..={high}, not {radiance}"
    );

    let (mut rig, wall) = furnace(
        &gpu,
        radiance,
        Antialiasing::Taa,
        AmbientOcclusionQuality::Off,
    );
    for frame in 0..48 {
        rig.render(frame);
        let lit = seen(&rig, wall, 1);
        let [low, high] = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
        assert!(
            (low / radiance - 1.).abs() <= 1e-2 && (high / radiance - 1.).abs() <= 1e-2,
            "frame {frame}: the jittered light is {low}..={high}, not {radiance}"
        );
        if frame == 47 {
            eprintln!("jittered and accumulated: {low}..={high} of {radiance}");
        }
    }

    let (mut rig, wall) = furnace(&gpu, 0., Antialiasing::Off, AmbientOcclusionQuality::Off);
    rig.render(0);
    let lit = seen(&rig, wall, 0);
    let dark = range(&rig.read(DiagnosticTarget::Composite), &lit);
    assert_eq!(dark, [0.; 2], "an unlit furnace's wall");
}

/// Plausible defect: ambient occlusion darkens the probes' light, which
/// already holds the occlusion its rays met: the completion multiplies the
/// two, as it does a volume's light. The fixture: the furnace, whose wall
/// meets its floor in a crease ambient occlusion darkens. Oracle: the same
/// frames with ambient occlusion on and off hold the same light and the
/// same picture on the wall, while the occlusion itself reads under 0.9
/// there.
#[test]
fn ambient_occlusion_leaves_the_probes_light_alone() {
    let Some(gpu) = gpu() else { return };
    let radiance = 0.5;
    let [with, without] =
        [AmbientOcclusionQuality::High, AmbientOcclusionQuality::Off].map(|occlusion| {
            let (mut rig, wall) = furnace(&gpu, radiance, Antialiasing::Off, occlusion);
            for frame in 0..8 {
                rig.render(frame);
            }
            let lit = seen(&rig, wall, 0);
            (rig, lit)
        });
    let occlusion = with.0.read(DiagnosticTarget::AmbientOcclusion);
    let least = with
        .1
        .iter()
        .map(|pixel| occlusion.at(pixel)[0])
        .fold(1., f32::min);
    assert!(least < 0.9, "the crease's occlusion is {least}");
    assert_eq!(with.1, without.1);
    for target in [
        DiagnosticTarget::ScreenProbeLight,
        DiagnosticTarget::Composite,
    ] {
        let [on, off] = [&with, &without].map(|(rig, _)| rig.read(target));
        let most = with
            .1
            .iter()
            .map(|pixel| {
                let (a, b) = (on.at(pixel), off.at(pixel));
                (0..3).map(|c| (a[c] - b[c]).abs()).fold(0., f32::max)
            })
            .fold(0., f32::max);
        eprintln!("{target:?}: differs by at most {most} with occlusion at least {least}");
        assert!(most == 0., "{target:?} differs by {most} under occlusion");
    }
}

/// Renders `frames` frames from `first`.
fn frames(rig: &mut Rig, first: u32, frames: u32) {
    for frame in first..first + frames {
        rig.render(frame);
    }
}

/// The frames a scene's light takes to settle in the volume's probes, each
/// bounce a turn of every probe, and then in the screen probes' history.
const SETTLE: u32 = 240;

/// Plausible defect: the probes' rays lose or invent energy at a lit hit:
/// a hit's bounce counted twice (the volume's light and the screen
/// probes'), its albedo dropped, or its emission. The fixture: a closed
/// room of walls of albedo ρ that emit E, seen from inside. Closed-form
/// oracle: every wall's radiance is the series E (1 + ρ + ρ² + …), which
/// the volume's probes damp by 0.95 a bounce, so the light a wall gathers
/// lies between E / (1 - 0.95 ρ) and E / (1 - ρ), less what the volume's
/// own probes settle under it (a few hundredths, D-158's furnace).
#[test]
fn a_reflecting_furnace_stays_within_its_series() {
    let Some(gpu) = gpu() else { return };
    let (albedo, emission) = (0.5, 0.2);
    let mut rig = rig(
        &gpu,
        FURNACE,
        Vec3::new(0., 0., 1.5),
        DynamicGiQuality::Ultra,
    );
    // The room is 4.8 m across inside walls 0.4 m thick.
    let mut back = None;
    for axis in 0..3 {
        for side in [-1., 1.] {
            let mut centre = Vec3::ZERO;
            centre[axis] = side * 2.6;
            let mut size = Vec3::splat(5.6);
            size[axis] = 0.4;
            let wall = place(&mut rig, slab(centre, size, albedo, emission));
            if axis == 2 && side < 0. {
                back = Some(wall);
            }
        }
    }
    frames(&mut rig, 0, SETTLE);
    let lit = seen(&rig, back.unwrap(), 0);
    assert!(
        lit.len() > 8000,
        "the back wall covers {} pixels",
        lit.len()
    );
    let [low, high] = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
    let series = [emission / (1. - 0.95 * albedo), emission / (1. - albedo)];
    eprintln!("the room's light: {low}..={high} within {series:?}");
    assert!(
        low >= series[0] * 0.96 && high <= series[1],
        "the room's light is {low}..={high}, outside {series:?}"
    );
}

/// The share of the cosine-weighted hemisphere about `normal` at `point`
/// that the polygon `corners` fills, none of it below the point's horizon:
/// its form factor, by Lambert's formula, the sum over the polygon's edges
/// of the angle each subtends times the cosine between `normal` and the
/// normal of the plane through `point` and the edge, over 2π.
fn form_factor(point: DVec3, normal: DVec3, corners: &[DVec3]) -> f64 {
    let sum: f64 = (0..corners.len())
        .map(|corner| {
            let from = (corners[corner] - point).normalize();
            let to = (corners[(corner + 1) % corners.len()] - point).normalize();
            from.dot(to).clamp(-1., 1.).acos() * from.cross(to).normalize().dot(normal)
        })
        .sum();
    (sum / std::f64::consts::TAU).abs()
}

/// The table's view: 128 pixels square, eight probe tiles a side, from
/// three metres above a receiver in the plane z = 0, which a pixel spans
/// 2 cm of and a tile 32 cm.
const TABLE: View = View {
    size: [128, 128],
    fov_y: 0.8,
    near: 0.05,
};
const ABOVE: Vec3 = Vec3::new(0., 0., 3.);

/// A rig over the table at `quality`, and the table.
fn table(gpu: &Gpu, quality: DynamicGiQuality) -> (Rig, InstanceId) {
    let mut rig = rig(gpu, TABLE, ABOVE, quality);
    let table = place(
        &mut rig,
        slab(Vec3::new(0., 0., -0.1), Vec3::new(8., 8., 0.2), ALBEDO, 0.),
    );
    (rig, table)
}

/// Where the centre of `pixel` of the table's view lies on the table.
fn on_table(pixel: [u32; 2]) -> DVec3 {
    on_table_from(TABLE, ABOVE, pixel)
}

/// Where the centre of `pixel` of a square view through `lens`, looking
/// down from `eye`, lies on the table.
fn on_table_from(lens: View, eye: Vec3, pixel: [u32; 2]) -> DVec3 {
    let tan = f64::from(lens.fov_y * 0.5).tan();
    let size = f64::from(lens.size[0]);
    let ndc = |at: u32| (f64::from(at) + 0.5) / size * 2. - 1.;
    let depth = f64::from(eye.z);
    DVec3::new(
        f64::from(eye.x) + ndc(pixel[0]) * tan * depth,
        f64::from(eye.y) - ndc(pixel[1]) * tan * depth,
        0.,
    )
}

/// The metres a probe tile spans on the table.
fn tile_metres() -> f64 {
    2. * f64::from(ABOVE.z) * f64::from(TABLE.fov_y * 0.5).tan() / f64::from(TABLE.size[0]) * 16.
}

/// The table's light at each pixel of `region` under `quality`, once
/// settled: the screen probes' own at Ultra, and at High what the picture
/// shows over the table's response to light, which `response` holds for
/// each pixel (the picture of a table lit by a uniform surrounding of
/// radiance 1).
fn table_light(
    gpu: &Gpu,
    quality: DynamicGiQuality,
    stage: &dyn Fn(&mut Rig),
    response: Option<&Image>,
) -> (Image, Region) {
    let (mut rig, table) = table(gpu, quality);
    stage(&mut rig);
    frames(&mut rig, 0, SETTLE);
    let lit = seen(&rig, table, 0);
    let image = match response {
        None => rig.read(DiagnosticTarget::ScreenProbeLight),
        Some(response) => {
            let mut picture = rig.read(DiagnosticTarget::Composite);
            for (texel, response) in picture.texels.iter_mut().zip(&response.texels) {
                for channel in 0..3 {
                    texel[channel] /= response[channel].max(1e-6);
                }
            }
            picture
        }
    };
    (image, lit)
}

/// The picture of the bare table lit by a uniform surrounding of radiance
/// 1: at each pixel the table's response to its light (D-32's one rule,
/// which the volumes' light and the screen probes' share).
fn table_response(gpu: &Gpu) -> Image {
    let (mut rig, table) = table(gpu, DynamicGiQuality::Ultra);
    surround(&mut rig, 1.);
    frames(&mut rig, 0, 4);
    let lit = seen(&rig, table, 0);
    let light = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
    assert!(
        (light[0] - 1.).abs() < 2e-3 && (light[1] - 1.).abs() < 2e-3,
        "the bare table's light is {light:?}"
    );
    rig.read(DiagnosticTarget::Composite)
}

/// The largest and the mean absolute error of `light` against `truth` over
/// the pixels of `region` that `includes` takes.
fn errors(
    light: &Image,
    region: &Region,
    truth: &dyn Fn([u32; 2]) -> f64,
    includes: &dyn Fn([u32; 2]) -> bool,
) -> (f64, f64) {
    let errors: Vec<f64> = region
        .iter()
        .filter(|&pixel| includes(pixel))
        .map(|pixel| (f64::from(light.value(pixel)) - truth(pixel)).abs())
        .collect();
    assert!(!errors.is_empty(), "no pixel to compare");
    (
        errors.iter().copied().fold(0., f64::max),
        errors.iter().sum::<f64>() / errors.len() as f64,
    )
}

/// The wall's bands, in tiles from it, and the most the screen probes' light
/// may err by in each, of the surrounding's radiance. Under half a tile the
/// light varies faster than the probes' spacing resolves; beyond, what
/// remains is the 8×8 map's texels at a probe's horizon, which the wall's
/// top edge cuts (D-167).
const WALL_BANDS: [(f64, f64, f64); 4] = [
    (0.05, 0.5, 0.15),
    (0.5, 1., 0.03),
    (1., 2., 0.03),
    (2., 4., 0.02),
];

/// Plausible defect: the probes' light does not fall off toward an
/// occluder as the solid angle it hides: the cosine lobe is evaluated about
/// the wrong normal, the tilt to a pixel's normal has the wrong sign, rays
/// start inside the occluder, or the interpolation takes a probe across it. The
/// fixture: a table under a uniform surrounding of radiance L and a black
/// unlit wall half a metre high standing on it, eight metres long.
/// Closed-form oracle (f64): the table's irradiance over π at a point is L
/// (1 - F), F the wall's form factor there by Lambert's formula, which for
/// an endless wall h high at the distance d is (1 - d / √(d² + h²)) / 2,
/// so E / πL = (1 + d / √(d² + h²)) / 2. Measured from under a tile of the
/// wall to several tiles away. Comparative: the error is below the volume's
/// alone (High) in every band.
#[test]
fn a_wall_occludes_a_floor_by_its_form_factor() {
    let Some(gpu) = gpu() else { return };
    let (radiance, height, at) = (0.5f32, 0.5, -0.6);
    let wall = [
        DVec3::new(at, -4., 0.),
        DVec3::new(at, 4., 0.),
        DVec3::new(at, 4., height),
        DVec3::new(at, -4., height),
    ];
    // The reference against the endless wall's closed form.
    for d in [0.05, 0.3, 1., 2.5] {
        let long = [-1e7, 1e7, 1e7, -1e7];
        let corners: Vec<DVec3> = (0..4)
            .map(|corner| DVec3::new(at, long[corner], wall[corner].z))
            .collect();
        let closed = (1. - d / (d * d + height * height).sqrt()) / 2.;
        let reference = form_factor(DVec3::new(at + d, 0., 0.), DVec3::Z, &corners);
        assert!(
            (reference - closed).abs() < 1e-8,
            "{reference} for {closed}"
        );
    }
    let stage = |rig: &mut Rig| {
        surround(rig, radiance);
        panel(rig, wall.map(|corner| corner.as_vec3()), 0.);
    };
    let response = table_response(&gpu);
    let (probes, lit) = table_light(&gpu, DynamicGiQuality::Ultra, &stage, None);
    let (volume, _) = table_light(&gpu, DynamicGiQuality::High, &stage, Some(&response));
    let truth = |pixel| f64::from(radiance) * (1. - form_factor(on_table(pixel), DVec3::Z, &wall));
    let tile = tile_metres();
    let mut failures = Vec::new();
    for (near, far, bound) in WALL_BANDS {
        let band = |pixel: [u32; 2]| {
            let d = (on_table(pixel).x - at) / tile;
            d >= near && d < far && (48..80).contains(&pixel[1])
        };
        let (most, mean) = errors(&probes, &lit, &truth, &band);
        let (volume_most, volume_mean) = errors(&volume, &lit, &truth, &band);
        eprintln!(
            "{near} to {far} tiles from the wall: screen probes err by at most {:.4} \
             (mean {:.4}) of L, the volume alone by {:.4} (mean {:.4})",
            most / f64::from(radiance),
            mean / f64::from(radiance),
            volume_most / f64::from(radiance),
            volume_mean / f64::from(radiance),
        );
        if !(most < bound * f64::from(radiance) && most < volume_most && mean < volume_mean) {
            failures.push(format!(
                "{near} to {far} tiles: {most} against {volume_most}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The patch's bands, in tiles before it, and the most the screen probes'
/// light may err by in each, of the patch's radiance. Under a tile from the
/// patch the light varies faster than the probes' spacing resolves; beyond,
/// what remains is an 8×8 map's error for a source near the horizon, each
/// texel's one ray standing for its whole solid angle (D-167).
const PATCH_BANDS: [(f64, f64, f64); 4] = [
    (0.1, 1., 0.1),
    (1., 2., 0.015),
    (2., 4., 0.005),
    (4., 6., 0.005),
];

/// Plausible defect: an emitter's light on a receiver has the wrong size or
/// is spread over the probes' spacing: a ray's radiance weighed by the
/// wrong solid angle, or the light blurred between tiles. The fixture: a
/// table under a black surrounding and an unlit patch of radiance L, 0.6 m
/// by 0.5 m, standing on edge above it. Closed-form oracle (f64): the
/// table's irradiance over π at a point is L F, F the patch's form factor
/// there by Lambert's formula. Comparative: the error, and the error of the
/// light's fall from 0.2 m (under a tile) to 1 m before the patch, are
/// below the volume's alone (High); the fall is within a factor e^0.4 of
/// the truth's.
#[test]
fn an_emissive_patch_lights_by_its_form_factor() {
    let Some(gpu) = gpu() else { return };
    let (radiance, at) = (1f32, -0.6);
    let patch = [
        DVec3::new(at, -0.3, 0.1),
        DVec3::new(at, 0.3, 0.1),
        DVec3::new(at, 0.3, 0.6),
        DVec3::new(at, -0.3, 0.6),
    ];
    let stage = |rig: &mut Rig| {
        panel(rig, patch.map(|corner| corner.as_vec3()), radiance);
    };
    let response = table_response(&gpu);
    let (probes, lit) = table_light(&gpu, DynamicGiQuality::Ultra, &stage, None);
    let (volume, _) = table_light(&gpu, DynamicGiQuality::High, &stage, Some(&response));
    let truth = |pixel| f64::from(radiance) * form_factor(on_table(pixel), DVec3::Z, &patch);
    let tile = tile_metres();
    let mut failures = Vec::new();
    for (near, far, bound) in PATCH_BANDS {
        let band = |pixel: [u32; 2]| {
            let d = (on_table(pixel).x - at) / tile;
            d >= near && d < far
        };
        let (most, mean) = errors(&probes, &lit, &truth, &band);
        let (volume_most, volume_mean) = errors(&volume, &lit, &truth, &band);
        eprintln!(
            "{near} to {far} tiles before the patch: screen probes err by at most {most:.4} \
             (mean {mean:.5}) of L, the volume alone by {volume_most:.4} (mean {volume_mean:.5})"
        );
        if !(most < bound && most < volume_most && mean < volume_mean) {
            failures.push(format!(
                "{near} to {far} tiles: {most} against {volume_most}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    // The fall of the light along the patch's axis.
    let pixel_at = |x: f64| {
        let column = (0..TABLE.size[0])
            .min_by(|&a, &b| {
                let distance = |column| (on_table([column, 64]).x - x).abs();
                distance(a).total_cmp(&distance(b))
            })
            .unwrap();
        [column, 64]
    };
    let [near, far] = [at + 0.2, at + 1.].map(pixel_at);
    let fall = |light: &dyn Fn([u32; 2]) -> f64| light(near) / light(far).max(1e-9);
    let falls = [
        fall(&truth),
        fall(&|pixel| f64::from(probes.value(pixel))),
        fall(&|pixel| f64::from(volume.value(pixel))),
    ];
    eprintln!(
        "its fall from 0.2 m to 1 m: {:.3} in truth, {:.3} by screen probes, {:.3} by the volume",
        falls[0], falls[1], falls[2]
    );
    let sharpness = |fall: f64| (fall / falls[0]).ln().abs();
    assert!(
        sharpness(falls[1]) < 0.4 && sharpness(falls[1]) < sharpness(falls[2]),
        "the light falls {falls:?}"
    );
}

/// The frames a pixel's light accumulates at most
/// (`SCREEN_PROBE_MAX_HISTORY`, SP-4).
const HISTORY: f32 = 32.;

/// The frames each pixel's light has accumulated as of the last frame: the
/// top six bits of `DiagnosticTarget::ScreenProbeHistory`'s word, which the
/// harness's float keeps whole.
fn history(rig: &Rig) -> Image {
    let mut image = rig.read(DiagnosticTarget::ScreenProbeHistory);
    for texel in &mut image.texels {
        texel[0] = (texel[0] / 67_108_864.).floor();
    }
    image
}

/// The pixels within `reach` pixels of `region` (a square), itself
/// included.
fn about(region: &Region, reach: u32) -> Region {
    let reach = i64::from(reach);
    Region::from_fn(region.size, |[x, y]| {
        (-reach..=reach).any(|dy| {
            (-reach..=reach).any(|dx| {
                let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
                nx >= 0
                    && ny >= 0
                    && nx < i64::from(region.size[0])
                    && ny < i64::from(region.size[1])
                    && region.contains([nx as u32, ny as u32])
            })
        })
    })
}

/// Plausible defect: light crosses a wall thinner than the volume's probe
/// spacing: a screen probe's ray starts behind the wall it stands on, a
/// probe's history is taken across it, or a ray's hit takes the volume's
/// light from the wall's other side. The fixture: a closed room divided by a
/// wall 0.1 m thick, a lamp of radiance 10 in one half and none in the
/// other, which is seen from inside. Physical oracle: no light reaches the
/// dark half at all, so its brightest pixel's light is under a thousandth
/// (with the lamp at 0 it is exactly 0). Comparative: the picture there is
/// no brighter than with the volume alone (High).
#[test]
fn a_thin_wall_leaks_nothing() {
    let Some(gpu) = gpu() else { return };
    let lamp = 10.;
    let [probes, volume] = [DynamicGiQuality::Ultra, DynamicGiQuality::High].map(|quality| {
        let mut rig = rig(&gpu, FURNACE, Vec3::new(1.5, 0., 1.5), quality);
        // The room is 4.8 m across inside walls 0.4 m thick.
        for axis in 0..3 {
            for side in [-1., 1.] {
                let mut centre = Vec3::ZERO;
                centre[axis] = side * 2.6;
                let mut size = Vec3::splat(5.6);
                size[axis] = 0.4;
                place(&mut rig, slab(centre, size, ALBEDO, 0.));
            }
        }
        // The divider, between two planes of the volume's probes.
        place(
            &mut rig,
            slab(Vec3::new(0.5, 0., 0.), Vec3::new(0.1, 5., 5.), ALBEDO, 0.),
        );
        let lit = [
            Vec3::new(-1., -0.5, -0.5),
            Vec3::new(-1., 0.5, -0.5),
            Vec3::new(-1., 0.5, 0.5),
            Vec3::new(-1., -0.5, 0.5),
        ];
        panel(&mut rig, lit, lamp);
        frames(&mut rig, 0, SETTLE);
        let picture = rig.read(DiagnosticTarget::Composite);
        let all = Region::from_fn(FURNACE.size, |_| true);
        let light = (quality == DynamicGiQuality::Ultra)
            .then(|| range(&rig.read(DiagnosticTarget::ScreenProbeLight), &all)[1]);
        (range(&picture, &all)[1], light)
    });
    let light = probes.1.unwrap();
    eprintln!(
        "the dark half: screen probes' light at most {light}, the picture at most {} against \
         the volume alone's {}",
        probes.0, volume.0
    );
    assert!(light < 1e-3, "the dark half's light is {light}");
    assert!(
        probes.0 <= volume.0 + 1e-6,
        "the dark half shows {} with screen probes and {} without",
        probes.0,
        volume.0
    );
}

/// The patch the table's scenes are lit by: an unlit quad of radiance L,
/// 0.6 m by 0.5 m, standing on edge above the table.
const PATCH_AT: f64 = -0.6;
fn patch() -> [DVec3; 4] {
    [
        DVec3::new(PATCH_AT, -0.3, 0.1),
        DVec3::new(PATCH_AT, 0.3, 0.1),
        DVec3::new(PATCH_AT, 0.3, 0.6),
        DVec3::new(PATCH_AT, -0.3, 0.6),
    ]
}

/// Plausible defect: an object before a surface changes the surface's light
/// about its outline: a pixel of the surface takes the light of probes that
/// stand on the object, or the object's pixels the surface's. The fixture:
/// the table lit by the patch (L = 1), and a lit block 0.3 m across floating
/// a metre before the camera, whose seen face looks away from every light
/// and which hides nothing of the patch from the table about its outline.
/// Closed-form oracle (f64): the block's face reads under a thousandth of
/// L; within 24 pixels of the block's outline a pixel of the table reads
/// L F, the patch's form factor, of a point of the table within a tile of
/// it, within the bounds the table holds without the block: the probes a
/// pixel beside the outline is left with stand to one side of it, so it
/// reads the table's light up to a tile aside (D-167), and never the
/// block's, which is none.
#[test]
fn a_foreground_occluder_casts_no_halo() {
    let Some(gpu) = gpu() else { return };
    let patch = patch();
    let stage = |rig: &mut Rig| {
        panel(rig, patch.map(|corner| corner.as_vec3()), 1.);
    };
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    stage(&mut rig);
    let block = place(
        &mut rig,
        slab(
            Vec3::new(-0.05, 0., 1.9),
            Vec3::new(0.3, 0.3, 0.2),
            ALBEDO,
            0.,
        ),
    );
    frames(&mut rig, 0, SETTLE);
    let light = rig.read(DiagnosticTarget::ScreenProbeLight);
    let face = seen(&rig, block, 0);
    assert!(face.len() > 1500, "the block covers {} pixels", face.len());
    let ring = seen(&rig, table, 0).and(&about(&face, 24));
    assert!(ring.len() > 3000, "{} pixels about the block", ring.len());
    let dark = range(&light, &face)[1];
    eprintln!("the block's face reads at most {dark}");
    assert!(dark < 1e-3, "the block's face reads {dark}");

    let truth = |pixel| form_factor(on_table(pixel), DVec3::Z, &patch);
    // How far a pixel's light lies outside what the table's points within a
    // tile of it hold in truth.
    const TILE: i64 = 16;
    let outside = |pixel: [u32; 2]| {
        let mut least = f64::INFINITY;
        let mut most = 0f64;
        for y in -TILE..=TILE {
            for x in -TILE..=TILE {
                let at = [i64::from(pixel[0]) + x, i64::from(pixel[1]) + y];
                if at[0] < 0
                    || at[1] < 0
                    || at[0] >= i64::from(TABLE.size[0])
                    || at[1] >= i64::from(TABLE.size[1])
                {
                    continue;
                }
                let value = truth([at[0] as u32, at[1] as u32]);
                least = least.min(value);
                most = most.max(value);
            }
        }
        let value = f64::from(light.value(pixel));
        (least - value).max(value - most).max(0.)
    };
    let tile = tile_metres();
    let mut failures = Vec::new();
    for (near, far, bound) in PATCH_BANDS {
        let band = |pixel: [u32; 2]| {
            let d = (on_table(pixel).x - PATCH_AT).abs() / tile;
            d >= near && d < far
        };
        if !ring.iter().any(band) {
            continue;
        }
        let (most, mean) = errors(&light, &ring, &truth, &band);
        let beyond = ring
            .iter()
            .filter(|&pixel| band(pixel))
            .map(outside)
            .fold(0., f64::max);
        eprintln!(
            "{near} to {far} tiles from the patch, about the block: errs by at most {most:.4} \
             (mean {mean:.5}) of L, and lies at most {beyond:.4} outside the table's light \
             within a tile"
        );
        // A NaN fails too.
        if beyond.partial_cmp(&bound) != Some(std::cmp::Ordering::Less) {
            failures.push(format!("{near} to {far} tiles: {beyond}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Plausible defect: a surface's history is dropped where it is seen at a
/// slant: the depth a jittered frame samples a pixel's part aside differs
/// from the last frame's by more than the rejection's threshold, so the
/// light starts over and flickers. The fixture: the furnace under TAA, and
/// a lit slab turned 70° from facing the camera, whose depth changes by 3%
/// from one pixel to the next. Oracle: once the slab's pixels have
/// accumulated their most, every one of them holds it through two jitter
/// cycles, and reads the furnace's radiance within a hundredth.
#[test]
fn a_jittered_sloped_receiver_keeps_its_probe_history() {
    let Some(gpu) = gpu() else { return };
    let radiance = 0.5;
    let mut rig = rig_with(
        &gpu,
        FURNACE,
        Vec3::ZERO,
        DynamicGiQuality::Ultra,
        Antialiasing::Taa,
    );
    surround(&mut rig, radiance);
    let slope = rig.add_model(
        slab(Vec3::ZERO, Vec3::new(3., 3., 0.2), ALBEDO, 0.),
        Pose {
            position: Vec3::new(0., 0., -2.),
            yaw: 70f32.to_radians(),
        },
    );
    frames(&mut rig, 0, 64);
    let mut least = HISTORY;
    let mut span = [f32::INFINITY, 0f32];
    for frame in 64..96 {
        rig.render(frame);
        let lit = seen(&rig, slope, 2);
        assert!(lit.len() > 1500, "the slope covers {} pixels", lit.len());
        let counts = history(&rig);
        least = lit
            .iter()
            .map(|pixel| counts.at(pixel)[0])
            .fold(least, f32::min);
        let [low, high] = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
        span = [span[0].min(low), span[1].max(high)];
    }
    eprintln!("the slope's least history is {least} frames, its light {span:?} of {radiance}");
    assert!(
        least == HISTORY,
        "a pixel of the slope holds {least} frames"
    );
    assert!(
        (span[0] / radiance - 1.).abs() < 1e-2 && (span[1] / radiance - 1.).abs() < 1e-2,
        "the slope's light is {span:?}"
    );
}

/// The frames a pixel's light takes to fall to a tenth once its probes'
/// light has gone: a running mean of `HISTORY` frames keeps (1 - 1 /
/// HISTORY) of itself a frame, and the probes' own texels take the frames
/// before to trace again.
fn departure(refresh: u32) -> u32 {
    refresh + (0.1f32.ln() / (1. - 1. / HISTORY).ln()).ceil() as u32
}

/// Plausible defect: the probes' light at rest shimmers (a pixel's history
/// too short for the rays it gets, or rejected each frame), or stays after
/// its source has gone (a history never replaced). The fixture: the table
/// lit by the patch, at rest, and then with the patch taken away. Oracle:
/// over 32 frames at rest each pixel's light from a tile to six tiles
/// before the patch stays within a hundredth of L of its mean, and its
/// standard deviation under a four-hundredth; with the patch away, the
/// light there falls under a tenth of what it was within the frames the
/// running mean takes, and under a thousandth of L within four times that.
#[test]
fn stationary_probes_have_low_variance_and_fast_departure() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    let lamp = panel(&mut rig, patch().map(|corner| corner.as_vec3()), 1.);
    frames(&mut rig, 0, SETTLE);
    let tile = tile_metres();
    let lit = seen(&rig, table, 0);
    let band: Vec<[u32; 2]> = lit
        .iter()
        .filter(|&pixel| {
            let d = (on_table(pixel).x - PATCH_AT) / tile;
            (1. ..6.).contains(&d)
        })
        .collect();
    let mut series = vec![Vec::new(); band.len()];
    for frame in 0..32 {
        rig.render(SETTLE + frame);
        let light = rig.read(DiagnosticTarget::ScreenProbeLight);
        for (series, &pixel) in series.iter_mut().zip(&band) {
            series.push(f64::from(light.value(pixel)));
        }
    }
    let (mut most, mut deviation, mut total) = (0f64, 0f64, 0.);
    for series in &series {
        let mean = series.iter().sum::<f64>() / series.len() as f64;
        total += mean;
        let square = series.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / series.len() as f64;
        deviation = deviation.max(square.sqrt());
        most = series
            .iter()
            .fold(most, |most, v| most.max((v - mean).abs()));
    }
    let lit_mean = total / series.len() as f64;
    eprintln!(
        "at rest: a pixel leaves its mean by at most {most:.5} of L, deviates by {deviation:.5}; \
         the band's mean is {lit_mean:.5}"
    );
    assert!(most < 0.01 && deviation < 0.0025, "{most}, {deviation}");

    // Removed: a hidden instance still stops rays (`capture_visible`).
    rig.remove(lamp);
    let mean = |rig: &Rig| {
        let light = rig.read(DiagnosticTarget::ScreenProbeLight);
        let sum: f64 = band
            .iter()
            .map(|&pixel| f64::from(light.value(pixel)))
            .sum();
        (sum / band.len() as f64, range(&light, &lit)[1])
    };
    // Every texel of the view's probes is within a frame's ray budget.
    let tenth = departure(1);
    let mut first = SETTLE + 32;
    frames(&mut rig, first, tenth);
    first += tenth;
    let (after, _) = mean(&rig);
    frames(&mut rig, first, 3 * tenth);
    let (_, last) = mean(&rig);
    eprintln!(
        "the patch away: {after:.6} of {lit_mean:.6} after {tenth} frames, at most {last:.6} \
         after {}",
        4 * tenth
    );
    assert!(after < 0.1 * lit_mean, "{after} remains of {lit_mean}");
    assert!(last < 1e-3, "{last} remains");
}

/// Plausible defect: light crosses a depth edge between two surfaces that
/// face the same way: a pixel takes the probes of the surface beside it, by
/// their normals alone, or its history from across the edge as the edge
/// moves under a jittered frame. The fixtures, under TAA: a near wall over
/// the view's left half a metre before the camera and a far wall three
/// metres before it, lit in turn so that one of the two receives no light
/// at all: by a lamp hidden behind the near wall, which lights the far one,
/// and by a lamp standing on the near wall, which the near wall's unlit
/// black back hides from the far one. Physical oracle: through a jitter
/// cycle the unlit wall's brightest pixel is under a thousandth of the lit
/// wall's mean light.
#[test]
fn a_depth_edge_isolates_two_surfaces() {
    let Some(gpu) = gpu() else { return };
    for near_lit in [false, true] {
        let mut rig = rig_with(
            &gpu,
            TABLE,
            ABOVE,
            DynamicGiQuality::Ultra,
            Antialiasing::Taa,
        );
        let far = place(
            &mut rig,
            slab(Vec3::new(0., 0., -0.1), Vec3::new(8., 8., 0.2), ALBEDO, 0.),
        );
        let near = place(
            &mut rig,
            slab(Vec3::new(-1.5, 0., 1.9), Vec3::new(3., 6., 0.2), ALBEDO, 0.),
        );
        if near_lit {
            // The lamp stands on the near wall; the near wall's back and
            // edge are black to the far wall's rays.
            let lamp = [
                Vec3::new(-0.25, -0.3, 2.),
                Vec3::new(-0.25, 0.3, 2.),
                Vec3::new(-0.25, 0.3, 2.3),
                Vec3::new(-0.25, -0.3, 2.3),
            ];
            panel(&mut rig, lamp, 1.);
            let back = [
                Vec3::new(-3., -3., 1.79),
                Vec3::new(0.005, -3., 1.79),
                Vec3::new(0.005, 3., 1.79),
                Vec3::new(-3., 3., 1.79),
            ];
            panel(&mut rig, back, 0.);
            let edge = [
                Vec3::new(0.005, -3., 1.79),
                Vec3::new(0.005, 3., 1.79),
                Vec3::new(0.005, 3., 2.),
                Vec3::new(0.005, -3., 2.),
            ];
            panel(&mut rig, edge, 0.);
        } else {
            let lamp = [
                Vec3::new(-1.5, -1., 1.),
                Vec3::new(-0.1, -1., 1.),
                Vec3::new(-0.1, 1., 1.),
                Vec3::new(-1.5, 1., 1.),
            ];
            panel(&mut rig, lamp, 1.);
        }
        frames(&mut rig, 0, 96);
        let mut worst = 0f32;
        let mut lit_mean = 0f32;
        for frame in 96..128 {
            rig.render(frame);
            let light = rig.read(DiagnosticTarget::ScreenProbeLight);
            let [near, far] = [near, far].map(|wall| seen(&rig, wall, 0));
            assert!(near.len() > 4000 && far.len() > 4000);
            let (lit, unlit) = if near_lit { (near, far) } else { (far, near) };
            let sum: f32 = lit.iter().map(|pixel| light.value(pixel)).sum();
            lit_mean = sum / lit.len() as f32;
            worst = worst.max(range(&light, &unlit)[1] / lit_mean);
        }
        eprintln!(
            "the {} wall lit to a mean of {lit_mean}: the other reads at most {worst} of it",
            if near_lit { "near" } else { "far" }
        );
        assert!(lit_mean > 0.02, "the lit wall's mean light is {lit_mean}");
        assert!(worst < 1e-3, "the unlit wall reads {worst} of the lit one");
    }
}

/// Plausible defect: a pixel no probe shares a surface with shows light
/// that is not its neighbours': the fallback's weights do not sum to one,
/// or it reads a probe that holds nothing. The fixture: the furnace, and a
/// lit card 3 cm across before its wall, smaller than a probe tile, backed
/// by an unlit card of the furnace's radiance. Closed-form oracle: on each
/// of the first frames every pixel of the card reads the furnace's radiance
/// within a thousandth, whether a probe stood on it or not; on at least one
/// of them no probe did (its pixels hold no history).
#[test]
fn a_pixel_without_a_probe_takes_its_neighbours_light() {
    let Some(gpu) = gpu() else { return };
    let radiance = 0.5;
    let (mut rig, _) = furnace(
        &gpu,
        radiance,
        Antialiasing::Off,
        AmbientOcclusionQuality::Off,
    );
    let card = place(
        &mut rig,
        slab(
            Vec3::new(0.1, 0.1, -0.5),
            Vec3::new(0.03, 0.03, 0.01),
            ALBEDO,
            0.,
        ),
    );
    let back = [
        Vec3::new(0.08, 0.08, -0.51),
        Vec3::new(0.12, 0.08, -0.51),
        Vec3::new(0.12, 0.12, -0.51),
        Vec3::new(0.08, 0.12, -0.51),
    ];
    panel(&mut rig, back, radiance);
    let mut without = 0;
    for frame in 0..16 {
        rig.render(frame);
        let lit = seen(&rig, card, 0);
        assert!(lit.len() >= 16, "the card covers {} pixels", lit.len());
        let counts = history(&rig);
        if lit.iter().all(|pixel| counts.at(pixel)[0] == 0.) {
            without += 1;
        }
        let [low, high] = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
        assert!(
            (low / radiance - 1.).abs() <= 1e-3 && (high / radiance - 1.).abs() <= 1e-3,
            "frame {frame}: the card's light is {low}..={high}, not {radiance}"
        );
    }
    eprintln!("no probe stood on the card in {without} of 16 frames");
    assert!(without > 0, "a probe stood on the card in every frame");
}

/// Plausible defect: a moving camera's probes lose their light or carry it
/// to the wrong place: a pixel's history is taken where the pixel is now
/// and not where its surface was, the probes' kept radiance is not seen
/// from where they now stand, a render origin's move is applied backwards,
/// or the pixels that enter the view start dark. The fixture: the table lit
/// by the patch (L = 1), the camera panning 2.5 pixels a frame toward the
/// patch for 40 frames, the scene's render origin moved halfway.
/// Closed-form oracle (f64): L F, the patch's form factor at the point a
/// pixel shows. In every frame each pixel before the patch that has been in
/// view for a history's frames has accumulated them all and reads L F
/// within one and a half times its band's bound at rest (a light left
/// behind on the screen would lag 2.5 pixels a frame, a tile in seven
/// frames); the pixels that entered the view since, noisier for the frames
/// they lack, read it in the mean within the band's bound at rest, those in
/// their first frame too.
#[test]
fn a_moving_camera_carries_its_probes_light() {
    let Some(gpu) = gpu() else { return };
    let patch = patch();
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    panel(&mut rig, patch.map(|corner| corner.as_vec3()), 1.);
    let step = 2.5 * TABLE.pixel_metres(ABOVE.z);
    let eye = |frame: u32| ABOVE + Vec3::new(1.6 - step * frame as f32, 0., 0.);
    rig.look(Pose::at(eye(0)));
    frames(&mut rig, 0, SETTLE);
    // By band: the settled pixels' largest error, and the sum of the signed
    // errors and the count of the pixels in their first frame and of the
    // other new ones.
    let mut settled = [0f64; 4];
    let mut entering = [[(0f64, 0u32); 4]; 2];
    let mut held = 0;
    for frame in 1..=40 {
        if frame == 20 {
            rig.move_origin(Vec3::new(5., -3., 2.));
        }
        rig.look(Pose::at(eye(frame)));
        rig.render(SETTLE + frame);
        let light = rig.read(DiagnosticTarget::ScreenProbeLight);
        let counts = history(&rig);
        let lit = seen(&rig, table, 0);
        for pixel in lit.iter() {
            let at = on_table_from(TABLE, eye(frame), pixel);
            let tiles = (at.x - PATCH_AT) / tile_metres();
            let count = counts.at(pixel)[0];
            // The view's new pixels enter at its left: one that has been in
            // view for a history's frames lies this far in. The patch,
            // which stands on the table, uncovers none before it.
            if tiles > 0.1 && pixel[0] >= (2.5 * HISTORY).ceil() as u32 + 2 {
                held += 1;
                assert!(
                    count == HISTORY,
                    "frame {frame}: pixel {pixel:?} holds {count} frames"
                );
            }
            let band = PATCH_BANDS
                .iter()
                .position(|(near, far, _)| tiles >= *near && tiles < *far);
            let Some(band) = band else { continue };
            let error = f64::from(light.value(pixel)) - form_factor(at, DVec3::Z, &patch);
            if count == HISTORY {
                settled[band] = settled[band].max(error.abs());
            } else {
                let class = &mut entering[usize::from(count > 1.)][band];
                *class = (class.0 + error, class.1 + 1);
            }
        }
    }
    let means = entering.map(|class| class.map(|(sum, count)| sum / f64::from(count.max(1))));
    eprintln!(
        "in motion: {held} pixels held their history; by band the settled pixels err by at most \
         {settled:.4?} of L, those in their first frame by {:.4?} in the mean and the other new \
         ones by {:.4?}",
        means[0], means[1]
    );
    assert!(
        held > 200_000,
        "{held} pixels in view for a history's frames"
    );
    for (band, (near, far, bound)) in PATCH_BANDS.into_iter().enumerate() {
        assert!(
            settled[band] < 1.5 * bound,
            "{near} to {far} tiles from the patch: {}",
            settled[band]
        );
        for (class, means) in entering.iter().zip(means) {
            assert!(
                band == 3 || class[band].1 > 1000,
                "{near} to {far} tiles from the patch: {} new pixels",
                class[band].1
            );
            assert!(
                means[band].abs() < bound,
                "{near} to {far} tiles from the patch: new pixels err by {} in the mean",
                means[band]
            );
        }
    }
}

/// How far `light` at `pixel` of the table's view through `lens` from `eye`
/// lies outside what the table's points within a tile of it hold in truth,
/// `truth` each point's.
fn beyond_a_tile(
    light: &Image,
    pixel: [u32; 2],
    (lens, eye): (View, Vec3),
    truth: &dyn Fn(DVec3) -> f64,
) -> f64 {
    const TILE: i64 = 16;
    let mut least = f64::INFINITY;
    let mut most = 0f64;
    for y in -TILE..=TILE {
        for x in -TILE..=TILE {
            let at = [i64::from(pixel[0]) + x, i64::from(pixel[1]) + y];
            if at[0] < 0
                || at[1] < 0
                || at[0] >= i64::from(lens.size[0])
                || at[1] >= i64::from(lens.size[1])
            {
                continue;
            }
            let value = truth(on_table_from(lens, eye, [at[0] as u32, at[1] as u32]));
            least = least.min(value);
            most = most.max(value);
        }
    }
    let value = f64::from(light.value(pixel));
    (least - value).max(value - most).max(0.)
}

/// The part of the polygon `corners` on the side of the plane through
/// `point` that `normal` points to.
fn above(corners: &[DVec3], point: DVec3, normal: DVec3) -> Vec<DVec3> {
    let mut kept = Vec::new();
    for (index, &from) in corners.iter().enumerate() {
        let to = corners[(index + 1) % corners.len()];
        let (a, b) = ((from - point).dot(normal), (to - point).dot(normal));
        if a >= 0. {
            kept.push(from);
        }
        if (a >= 0.) != (b >= 0.) {
            kept.push(from + (to - from) * (a / (a - b)));
        }
    }
    kept
}

/// The light, of L, that the patch gives a surface point at `point` of
/// normal `normal` above the table, in f64: its form factor there, and the
/// table's first bounce of it, the sum over the table's 5 cm cells of the
/// cell's form factor at the point times `ALBEDO` times the patch's at the
/// cell.
fn patch_and_table_light(point: DVec3, normal: DVec3) -> f64 {
    let patch = patch();
    let seen = |point: DVec3, normal: DVec3, corners: &[DVec3]| {
        let part = above(corners, point, normal);
        if part.len() < 3 {
            0.
        } else {
            form_factor(point, normal, &part)
        }
    };
    const CELL: f64 = 0.05;
    let mut light = seen(point, normal, &patch);
    for row in -80..80 {
        for column in -80..80 {
            let (x, y) = (f64::from(column) * CELL, f64::from(row) * CELL);
            let cell = [
                DVec3::new(x, y, 0.),
                DVec3::new(x + CELL, y, 0.),
                DVec3::new(x + CELL, y + CELL, 0.),
                DVec3::new(x, y + CELL, 0.),
            ];
            let centre = DVec3::new(x + CELL / 2., y + CELL / 2., 0.);
            light +=
                f64::from(ALBEDO) * seen(centre, DVec3::Z, &patch) * seen(point, normal, &cell);
        }
    }
    light
}

/// Plausible defect: a moving object leaves a trail: the pixels it
/// uncovers keep the light it had, the pixels it covers keep the
/// surface's, or its own pixels take their history from where they are on
/// the screen and not from where the object was. The fixture: the table lit
/// by the patch (L = 1), and the halo's block, which reads no light on the
/// face the camera sees, crossing the view 2 pixels a frame for 36 frames.
/// Oracles, in every frame: the block's face reads under a thousandth of L,
/// and the side of it the camera sees, a pixel or two wide, on which a
/// probe seldom stands, at most three times the most the patch and the
/// table's first bounce give a side (f64), where the table's probes below
/// it, at a right angle to it, hold thirty times that;
/// each pixel of the table the block uncovered in the frame holds a frame
/// of history at most; and within 24 pixels of the block each pixel of the
/// table that holds a full history reads L F, the patch's form factor
/// (f64) of a point of the table within a tile of it, within its band's
/// bound at rest, while those the block uncovered since read their own L F
/// in the mean within that bound: a pixel beside the block's outline reads
/// the table's light up to a tile aside, the side its probes are left on
/// (D-167), and keeps that in its mean for the frames a history holds.
#[test]
fn a_moving_object_leaves_no_trail() {
    let Some(gpu) = gpu() else { return };
    let patch = patch();
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    panel(&mut rig, patch.map(|corner| corner.as_vec3()), 1.);
    let step = 2. * TABLE.pixel_metres(1.);
    let at = |frame: u32| Vec3::new(-0.05, step * frame as f32 - 0.24, 1.9);
    let block = rig.add_model(
        slab(Vec3::ZERO, Vec3::new(0.3, 0.3, 0.2), ALBEDO, 0.),
        Pose::at(at(0)),
    );
    frames(&mut rig, 0, SETTLE);
    let truth = |at: DVec3| form_factor(at, DVec3::Z, &patch);
    let mut face = seen(&rig, block, 0);
    let (mut dark, mut sides, mut uncovered) = (0f32, 0f32, 0);
    // By band, about the block: how far the settled pixels lie outside
    // their light within a tile at most, and the sum of the signed errors
    // and the count of the pixels the block uncovered within a history.
    let mut beyond = [0f64; 4];
    let mut trail = [(0f64, 0u32); 4];
    for frame in 1..=36 {
        let state = InstanceState {
            pose: Pose::at(at(frame)).matrix(),
            ..*rig.scene.instance(block).unwrap()
        };
        rig.scene
            .set_instance(&rig.gpu.queue, block, state)
            .expect("the block's pose");
        rig.render(SETTLE + frame);
        let light = rig.read(DiagnosticTarget::ScreenProbeLight);
        let counts = history(&rig);
        let now = seen(&rig, block, 0);
        let lit = seen(&rig, table, 0);
        // The face the camera looks down on, whose normal the block's
        // middle pixel holds: the camera also sees a side of the block, a
        // pixel or two wide, which the patch and the table light.
        let normals = rig.read(DiagnosticTarget::Normal);
        let middle = {
            let (sum, count) = now.iter().fold(([0; 2], 0), |(sum, count), [x, y]| {
                ([sum[0] + x, sum[1] + y], count + 1)
            });
            normals.at([sum[0] / count, sum[1] / count])
        };
        let top = Region::from_fn(now.size, |pixel| {
            now.contains(pixel) && normals.at(pixel) == middle
        });
        assert!(
            top.len() > 1500,
            "the block's face covers {} pixels",
            top.len()
        );
        dark = dark.max(range(&light, &top)[1]);
        let side = now.and(&top.not());
        if !side.is_empty() {
            sides = sides.max(range(&light, &side)[1]);
        }
        for pixel in face.and(&lit).iter() {
            uncovered += 1;
            assert!(
                counts.at(pixel)[0] <= 1.,
                "frame {frame}: pixel {pixel:?}, uncovered, holds {} frames",
                counts.at(pixel)[0]
            );
        }
        for pixel in lit.and(&about(&now, 24)).iter() {
            let tiles = (on_table(pixel).x - PATCH_AT) / tile_metres();
            let band = PATCH_BANDS
                .iter()
                .position(|(near, far, _)| tiles >= *near && tiles < *far);
            let Some(band) = band else { continue };
            if counts.at(pixel)[0] == HISTORY {
                beyond[band] =
                    beyond[band].max(beyond_a_tile(&light, pixel, (TABLE, ABOVE), &truth));
            } else {
                let error = f64::from(light.value(pixel)) - truth(on_table(pixel));
                trail[band] = (trail[band].0 + error, trail[band].1 + 1);
            }
        }
        face = now;
    }
    let means = trail.map(|(sum, count)| sum / f64::from(count.max(1)));
    eprintln!(
        "the moving block's face reads at most {dark}, its sides {sides}; it uncovered \
         {uncovered} pixels; by band the settled table about it lies at most {beyond:.4?} of L \
         outside its light within a tile, and its trail errs by {means:.4?} in the mean over \
         {:?} pixels",
        trail.map(|(_, count)| count)
    );
    assert!(dark < 1e-3, "the block's face reads {dark}");
    // A side faces along the block's path, from 0.09 m to 0.39 m off the
    // patch's middle plane: the light at its corners, edges' middles and
    // middle, at each end of the path.
    let most = [-1., 1.]
        .into_iter()
        .flat_map(|side: f64| {
            [0.16, 0.24].into_iter().flat_map(move |along| {
                [-0.2, -0.05, 0.1].into_iter().flat_map(move |x| {
                    [1.8, 1.9, 2.0].into_iter().map(move |z| {
                        patch_and_table_light(
                            DVec3::new(x, side * (along - 0.15), z),
                            DVec3::new(0., -side, 0.),
                        )
                    })
                })
            })
        })
        .fold(0., f64::max);
    eprintln!("a side of the block takes at most {most:.5} of L in truth");
    assert!(
        f64::from(sides) < 3. * most,
        "the block's sides read {sides}, where the patch and the table give at most {most}"
    );
    assert!(uncovered > 2000, "the block uncovered {uncovered} pixels");
    for (band, (near, far, bound)) in PATCH_BANDS.into_iter().enumerate() {
        assert!(
            beyond[band] < bound && means[band].abs() < bound,
            "{near} to {far} tiles from the patch: {}, {}",
            beyond[band],
            means[band]
        );
    }
}

/// Plausible defect: a light that appears takes longer to arrive than the
/// history that holds it, or overshoots. The fixture: the table at rest in
/// the dark, and then the patch (L = 1). Closed-form oracle (f64): the mean
/// over the table from a tile to six tiles before the patch of L F, the
/// patch's form factor. The light there is none before the patch appears,
/// at least nine tenths of that mean within the frames the running mean
/// takes (`departure`), and within a hundredth of it, relatively, after
/// four times as many.
#[test]
fn a_light_that_appears_arrives_within_its_history() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    frames(&mut rig, 0, 40);
    let lit = seen(&rig, table, 0);
    let band: Vec<[u32; 2]> = lit
        .iter()
        .filter(|&pixel| {
            let d = (on_table(pixel).x - PATCH_AT) / tile_metres();
            (1. ..6.).contains(&d)
        })
        .collect();
    let patch = patch();
    let truth = band
        .iter()
        .map(|&pixel| form_factor(on_table(pixel), DVec3::Z, &patch))
        .sum::<f64>()
        / band.len() as f64;
    let mean = |rig: &Rig| {
        let light = rig.read(DiagnosticTarget::ScreenProbeLight);
        band.iter()
            .map(|&pixel| f64::from(light.value(pixel)))
            .sum::<f64>()
            / band.len() as f64
    };
    let before = mean(&rig);
    panel(&mut rig, patch.map(|corner| corner.as_vec3()), 1.);
    let tenth = departure(1);
    frames(&mut rig, 40, tenth);
    let arrived = mean(&rig);
    frames(&mut rig, 40 + tenth, 3 * tenth);
    let settled = mean(&rig);
    eprintln!(
        "the patch's light: {before} before it, {:.4} of its {truth:.5} after {tenth} frames, \
         {:.4} after {}",
        arrived / truth,
        settled / truth,
        4 * tenth
    );
    assert!(before == 0., "the dark table's light is {before}");
    assert!(
        arrived > 0.9 * truth && arrived < 1.01 * truth,
        "{arrived} of {truth} after {tenth} frames"
    );
    assert!(
        (settled / truth - 1.).abs() < 0.01,
        "{settled} of {truth} after {} frames",
        4 * tenth
    );
}

/// The table's view from `eye` through `lens` in its first frame after its
/// history restarted: every pixel of the table holds a frame of history at
/// most, some hold one, and each reads L F, the patch's form factor (f64),
/// or nothing where `patch` is none, within `FIRST_FRAME` of L. Returns the
/// largest error.
fn restarted(
    rig: &Rig,
    table: InstanceId,
    (lens, eye): (View, Vec3),
    patch: Option<&[DVec3; 4]>,
    what: &str,
) -> f64 {
    let lit = seen(rig, table, 0);
    assert!(
        lit.len() > 4000,
        "{what}: the table covers {} pixels",
        lit.len()
    );
    let counts = history(rig);
    let most = lit
        .iter()
        .map(|pixel| counts.at(pixel)[0])
        .fold(0., f32::max);
    assert!(most == 1., "{what}: a pixel holds {most} frames");
    let light = rig.read(DiagnosticTarget::ScreenProbeLight);
    let worst = lit
        .iter()
        .map(|pixel| {
            let truth = patch.map_or(0., |patch| {
                form_factor(on_table_from(lens, eye, pixel), DVec3::Z, patch)
            });
            (f64::from(light.value(pixel)) - truth).abs()
        })
        .fold(0., f64::max);
    assert!(worst < FIRST_FRAME, "{what}: the light errs by {worst}");
    worst
}

/// The most a pixel's light errs by, of L, in the first frame of a
/// history, a tile or more from the patch: one frame's rays, a ray a texel.
const FIRST_FRAME: f64 = 0.1;

/// Plausible defect: a history outlives what it describes: a camera cut, a
/// resize or a view that stopped running its probes keeps the last
/// picture's light, which shows where the new picture's differs. The
/// fixture: the table lit by the patch (L = 1), settled, seen from above the
/// patch's lit side. Then, in turn: a cut to a view three metres aside,
/// where the patch's light is a fiftieth of what the first view showed at
/// the same pixels; a resize of that view; a frame at High in which the
/// patch is taken away, and the view back at Ultra. Oracles: the first
/// frame after each holds a frame of history at most in every pixel, and
/// reads the light the view has in truth (f64, the patch's form factor;
/// none once the patch is gone) within `FIRST_FRAME`.
#[test]
fn a_cut_a_resize_and_a_stopped_view_restart_the_probes_history() {
    let Some(gpu) = gpu() else { return };
    let patch = patch();
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    let lamp = panel(&mut rig, patch.map(|corner| corner.as_vec3()), 1.);
    // From a tile before the patch on.
    let near = ABOVE + Vec3::new(1., 0., 0.);
    rig.look(Pose::at(near));
    frames(&mut rig, 0, SETTLE);
    let lit = seen(&rig, table, 0);
    let last = range(&rig.read(DiagnosticTarget::ScreenProbeLight), &lit);
    assert!(last[1] > 0.1, "the first view's light is {last:?}");

    let aside = near + Vec3::new(3., 0., 0.);
    rig.look(Pose::at(aside));
    rig.views[0].input.camera_cut = true;
    rig.render(SETTLE);
    let cut = restarted(&rig, table, (TABLE, aside), Some(&patch), "the cut");

    frames(&mut rig, SETTLE + 1, 8);
    let larger = View {
        size: [192, 192],
        ..TABLE
    };
    rig.views[0].lens = larger;
    rig.look(Pose::at(near));
    rig.render(SETTLE + 9);
    let resized = restarted(&rig, table, (larger, near), Some(&patch), "the resize");

    frames(&mut rig, SETTLE + 10, 8);
    rig.views[0].settings.dynamic_gi = DynamicGiQuality::High;
    rig.remove(lamp);
    // The volume's probes let the patch's light go.
    frames(&mut rig, SETTLE + 18, SETTLE);
    rig.views[0].settings.dynamic_gi = DynamicGiQuality::Ultra;
    rig.render(2 * SETTLE + 18);
    let stopped = restarted(&rig, table, (larger, near), None, "the stopped view");
    eprintln!(
        "the first frame errs by at most {cut:.4} of L after the cut, {resized:.4} after the \
         resize and {stopped:.6} after the view stopped; the first view's light was up to {}",
        last[1]
    );
}

/// Plausible defect: a frame rendered and not finished advances the
/// probes' history: the next frame continues from what the abandoned frame
/// wrote, or restarts. The fixture: the table lit by the patch, settled;
/// then a frame from three metres aside that is rendered and never
/// finished, its encoder dropped or its commands submitted, and the settled
/// view again. Oracle (F-4): the settled view's frame continues the last
/// finished frame's history, so every pixel of the table before the patch
/// still holds a full history, and reads what it read before the abandoned
/// frame within the most a settled pixel moves in a frame.
#[test]
fn a_frame_left_unfinished_costs_the_probes_no_history() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, table) = table(&gpu, DynamicGiQuality::Ultra);
    panel(&mut rig, patch().map(|corner| corner.as_vec3()), 1.);
    frames(&mut rig, 0, SETTLE);
    let lit = seen(&rig, table, 0);
    let before: Vec<[u32; 2]> = lit
        .iter()
        .filter(|&pixel| on_table(pixel).x - PATCH_AT > 0.1 * tile_metres())
        .collect();
    let mut frame = SETTLE;
    for submitted in [false, true] {
        let settled = rig.read(DiagnosticTarget::ScreenProbeLight);
        rig.look(Pose::at(ABOVE + Vec3::new(3., 0., 0.)));
        if submitted {
            rig.render_unfinished(frame);
        } else {
            rig.render_unsubmitted(frame);
        }
        rig.look(Pose::at(ABOVE));
        rig.render(frame + 1);
        frame += 2;
        let counts = history(&rig);
        let light = rig.read(DiagnosticTarget::ScreenProbeLight);
        let least = before
            .iter()
            .map(|&pixel| counts.at(pixel)[0])
            .fold(HISTORY, f32::min);
        let moved = before
            .iter()
            .map(|&pixel| (light.value(pixel) - settled.value(pixel)).abs())
            .fold(0., f32::max);
        eprintln!(
            "after a frame left unfinished (submitted: {submitted}): the least history is \
             {least} frames, the light moved by at most {moved}"
        );
        assert!(least == HISTORY, "a pixel holds {least} frames");
        assert!(moved < 0.01, "the light moved by {moved}");
    }
}
