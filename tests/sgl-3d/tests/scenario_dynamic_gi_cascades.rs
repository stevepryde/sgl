//! Cascaded dynamic GI (`Scene::set_dynamic_gi_volumes`, the architecture's
//! Dynamic diffuse GI) in the scenario harness (`specs/testing.md`, "SGL3D
//! scenario harness"): what a finer volume inside a coarser one is for, and
//! what it must not cost. Each test runs alone by name.
//!
//! Unless otherwise stated, an emitting card lights a receiver through the
//! probes alone, with no sun, no fill and a black sky. Frames are read from
//! the linear scene before tone mapping
//! (`DiagnosticTarget::Composite`).
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::{Pose, View};
use scenario::image::{Image, pixels};
use scenario::rig::{Gpu, Rig, gpu};
use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
use sgl_3d::diagnostics::DiagnosticTarget;
use sgl_3d::glam::{Vec2, Vec3};
use sgl_3d::settings::{self, Antialiasing};
use sgl_3d::{AmbientFloor, DynamicGiVolume, HemisphereLight, InstanceState, Mobility};

/// A closed box about `centre`, `size` metres across, grey and rough, its
/// faces seen from outside.
fn slab(centre: Vec3, size: Vec3) -> Asset {
    slab_of(
        centre,
        size,
        Material {
            name: "cascade fixture".into(),
            base: [ALBEDO, ALBEDO, ALBEDO, 1.],
            metallic: 0.,
            roughness: 1.,
            ..Material::default()
        },
    )
}

/// A closed box about `centre`, `size` metres across, of `material`, its
/// faces seen from outside.
fn slab_of(centre: Vec3, size: Vec3, material: Material) -> Asset {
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
        materials: vec![material],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// The slabs' diffuse reflectance.
const ALBEDO: f32 = 0.7;

/// A rig of one view through `lens` from `eye` looking along -Z, under a
/// black sky with no fill, with dynamic GI at High over `volumes`.
fn rig(gpu: &Gpu, lens: View, eye: Vec3, volumes: &[DynamicGiVolume]) -> Rig {
    let mut rig = Rig::new(gpu, lens, Antialiasing::Off, 0.);
    for view in &mut rig.views {
        view.settings.dynamic_gi = settings::DynamicGiQuality::High;
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [0.; 3],
            ground_color: [0.; 3],
            intensity: 0.,
        };
    }
    rig.look(Pose::at(eye));
    rig.scene
        .set_dynamic_gi_volumes(&rig.gpu.device, volumes)
        .expect("the cascades");
    rig
}

/// Adds `asset` as a static instance where it was modelled.
fn place(rig: &mut Rig, asset: Asset) {
    let Gpu { device, queue } = &rig.gpu;
    let model = rig.scene.add_asset(device, queue, asset).unwrap().model;
    rig.scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .unwrap();
}

/// `probes` probes an axis, `spacing` apart, about `centre`.
fn about(centre: Vec3, spacing: f32, probes: u32) -> DynamicGiVolume {
    DynamicGiVolume {
        origin: centre - Vec3::splat((probes - 1) as f32 * spacing * 0.5),
        spacing: Vec3::splat(spacing),
        probes: [probes; 3],
    }
}

/// The frames a scene's light takes to settle, with a margin: each bounce a
/// turn of every probe, at most eight frames apart.
const SETTLE: u32 = 240;

fn settled(rig: &mut Rig) -> Image {
    for frame in 0..SETTLE {
        rig.render(frame);
    }
    rig.read(DiagnosticTarget::Composite)
}

/// The mean and the most of `image`'s radiance over the pixels `includes`.
fn radiance(image: &Image, includes: impl Fn([u32; 2]) -> bool) -> (f32, f32) {
    let values: Vec<f32> = pixels(image.size)
        .filter(|&pixel| includes(pixel))
        .map(|pixel| image.value(pixel))
        .collect();
    assert!(!values.is_empty());
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    (mean, values.iter().copied().fold(0., f32::max))
}

/// The alcove's coarse volume: probes four metres apart, none within three
/// metres of the alcove.
fn coarse() -> DynamicGiVolume {
    about(Vec3::ZERO, 4., 4)
}

/// An alcove a metre across, open toward +Z, a lamp against one of its
/// walls, seen from its mouth: the back wall fills the view. Returns the back wall's
/// mean radiance once the light of `volumes` has settled.
fn alcove(gpu: &Gpu, volumes: &[DynamicGiVolume]) -> f32 {
    let lens = View {
        size: [64, 64],
        fov_y: 0.5,
        near: 0.05,
    };
    let mut rig = rig(gpu, lens, Vec3::new(0., 0., 1.2), volumes);
    // Walls a quarter metre thick about the cubic metre at the origin.
    for (centre, size) in [
        (Vec3::new(0., 0., -0.625), Vec3::new(1.5, 1.5, 0.25)),
        (Vec3::new(-0.625, 0., 0.), Vec3::new(0.25, 1.5, 1.)),
        (Vec3::new(0.625, 0., 0.), Vec3::new(0.25, 1.5, 1.)),
        (Vec3::new(0., 0.625, 0.), Vec3::new(1., 0.25, 1.)),
        (Vec3::new(0., -0.625, 0.), Vec3::new(1., 0.25, 1.)),
    ] {
        place(&mut rig, slab(centre, size));
    }
    // The lamp stands against the wall toward -X, facing across the alcove.
    let across = Pose {
        position: Vec3::new(-0.45, 0., 0.),
        yaw: std::f32::consts::FRAC_PI_2,
    };
    rig.add_emissive(Vec2::splat(0.6), [4.; 3], across);
    let image = settled(&mut rig);
    // The middle of the back wall, clear of the lamp and the side walls.
    radiance(&image, |[x, y]| {
        (24..40).contains(&x) && (28..44).contains(&y)
    })
    .0
}

/// Plausible defect: a finer volume inside a coarser one gives its
/// receivers nothing, or the coarser one's light: the finer layer never
/// sampled, its probes never traced, or its share lost where the two hand
/// over. The fixture: an alcove a metre across, narrower than the coarse
/// volume's four-metre spacing, so no coarse probe is inside it; a lamp
/// against one of its walls lights its back wall, which only probes inside the
/// alcove see lit. Comparative oracle: with a volume of probes a quarter
/// metre apart about the alcove under the coarse one, the back wall is at
/// least three times as bright as with the coarse volume alone, and as
/// bright as with the fine volume alone, whose probes are the same.
#[test]
fn a_fine_cascade_lights_an_alcove_the_coarse_one_cannot() {
    let Some(gpu) = gpu() else { return };
    let fine = about(Vec3::ZERO, 0.25, 8);
    let [one, two, alone] =
        [&[coarse()][..], &[fine, coarse()], &[fine]].map(|volumes| alcove(&gpu, volumes));
    eprintln!(
        "the alcove's back wall: {one} coarse alone, {two} with the fine volume, {alone} fine alone"
    );
    assert!(
        two > 3. * one && two > 0.05,
        "the back wall reads {two} with two cascades and {one} with the coarse one alone"
    );
    assert!(
        (two / alone - 1.).abs() < 0.02,
        "the back wall reads {two} with two cascades and {alone} with the fine one alone"
    );
}

/// The divider's faces' radiance: the lit face's mean, and the most of the
/// dark face, once the light of `volumes` has settled.
fn divider(gpu: &Gpu, volumes: &[DynamicGiVolume]) -> (f32, f32) {
    // The dark face from three and a half metres: five metres of it across.
    let lens = View {
        size: [64, 64],
        fov_y: 1.287,
        near: 0.05,
    };
    let mut faces = [Vec3::new(0., 0., 3.5), Vec3::new(0., 0., -3.5)].map(|eye| {
        let mut rig = rig(gpu, lens, eye, volumes);
        // Eight metres across and 0.3 thick, between the probes' planes.
        place(&mut rig, slab(Vec3::ZERO, Vec3::new(8., 8., 0.3)));
        // A lamp a metre and a half before the face toward -Z, facing it.
        rig.add_emissive(Vec2::splat(1.), [4.; 3], Pose::at(Vec3::new(0., 0., -1.5)));
        if eye.z < 0. {
            // Seen from behind the lamp, looking back along +Z.
            rig.look(Pose {
                position: eye,
                yaw: std::f32::consts::PI,
            });
        }
        settled(&mut rig)
    });
    let [dark, lit] = &mut faces;
    // The lit face about the lamp's card, which hides its middle.
    let (lit, _) = radiance(lit, |[x, y]| (4..20).contains(&x) && (24..40).contains(&y));
    let (_, dark) = radiance(dark, |_| true);
    (lit, dark)
}

/// Plausible defect: light crosses an opaque wall where two volumes hand
/// over: a receiver takes a coarser volume's probes from the wall's other
/// side at the share the finer one left it, or a probe ray's hit takes
/// light from behind the surface it struck. The fixture: a divider 0.3 m
/// thick with a lamp on one side and nothing on the other, so no light
/// reaches its far face at all, across a fine volume's core, its fade and
/// the coarse volume beyond. Physical oracle: the far face's brightest
/// pixel is under a thousandth of the lit face's radiance. Comparative: it
/// is no brighter than under the coarse volume alone.
#[test]
fn an_opaque_divider_between_cascades_leaks_nothing() {
    let Some(gpu) = gpu() else { return };
    let coarse = about(Vec3::ZERO, 2., 4);
    let fine = about(Vec3::ZERO, 0.5, 8);
    let (lit, dark) = divider(&gpu, &[fine, coarse]);
    let (lit_alone, dark_alone) = divider(&gpu, &[coarse]);
    eprintln!(
        "the divider: lit face {lit}, dark face at most {dark}; coarse alone {lit_alone}, {dark_alone}"
    );
    assert!(lit > 0.05, "the lit face reads {lit}");
    assert!(
        dark < 1e-3 * lit,
        "the dark face reads {dark} beside a lit face of {lit}"
    );
    assert!(
        dark <= dark_alone + 1e-6,
        "the dark face reads {dark} with two cascades and {dark_alone} with one"
    );
}

/// The deferred light's largest relative departure from inline sampling
/// the parity test allows: the deferring view stores its response in
/// `AMBIENT` (`Rg11b10Ufloat`, up to 1 ULP = 1/32 on B, 1/64 on R/G; D-195),
/// plus two half-precision roundings (each <= 1/1024) on each view's
/// completed scene, and nothing else.
const PARITY: f32 = 1. / 32. + 2. / 1024.;

/// Plausible defect: the deferred dynamic GI light lights a surface
/// otherwise than its own fragment would: the cascades sampled at another
/// point or normal, the frame's ambient missing or counted twice in the
/// share they leave, a coat's or metal's response lost, or a surface that
/// keeps its own light (unlit or emissive) lit again
/// by completion. The fixture: under a sky fill, a lamp lights a floor
/// and a wall half inside a volume of probes and half beyond it, through
/// its fade, with a metal, a coated, an unlit and an emissive block on the
/// floor. Comparative oracle:
/// two views of the same frame from the same eye, one deferring and one
/// with the deferral switched off (`DisabledLayers::deferred_gi`), so that
/// every fragment samples the cascades itself, agree to `PARITY` of each
/// pixel's radiance (of 0.001 at the least), ambient occlusion off. The deferring view's completion
/// lights the surfaces in the volume, so the comparison is not vacuous.
#[test]
fn the_deferred_resolve_lights_every_surface_as_its_fragment_would() {
    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [128, 96],
        fov_y: 1.,
        near: 0.05,
    };
    let eye = Vec3::new(0., 1.6, 3.);
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    rig.add_view(lens, Antialiasing::Off);
    for (index, view) in rig.views.iter_mut().enumerate() {
        view.settings.dynamic_gi = settings::DynamicGiQuality::High;
        view.settings.diagnostics.disable.deferred_gi = index == 1;
        view.settings.diagnostics.capture_dynamic_gi_light = true;
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [0.3, 0.35, 0.4],
            ground_color: [0.1, 0.08, 0.06],
            intensity: 1.,
        };
    }
    for index in 0..2 {
        rig.look_view(index, Pose::at(eye));
    }
    // The volume covers the scene's left half; its fade crosses the middle.
    let volume = DynamicGiVolume {
        origin: Vec3::new(-4., -0.5, -3.),
        spacing: Vec3::splat(0.5),
        probes: [9, 8, 9],
    };
    rig.scene
        .set_dynamic_gi_volumes(&rig.gpu.device, &[volume])
        .expect("the volume");
    let grey = |base: f32| Material {
        name: "parity fixture".into(),
        base: [base, base, base, 1.],
        roughness: 0.8,
        ..Material::default()
    };
    place(
        &mut rig,
        slab_of(Vec3::new(0., -0.1, -1.), Vec3::new(8., 0.2, 6.), grey(0.6)),
    );
    place(
        &mut rig,
        slab_of(Vec3::new(0., 2., -3.1), Vec3::new(8., 4., 0.2), grey(0.5)),
    );
    let blocks = [
        (
            -2.2,
            Material {
                metallic: 1.,
                roughness: 0.4,
                ..grey(0.9)
            },
        ),
        (
            -0.8,
            Material {
                clearcoat: 1.,
                coat_roughness: 0.1,
                base: [0.7, 0.2, 0.1, 1.],
                ..grey(0.)
            },
        ),
        (
            0.4,
            Material {
                unlit: true,
                ..grey(0.4)
            },
        ),
        (
            1.5,
            Material {
                emissive: [1.5, 0.8, 0.2],
                ..grey(0.3)
            },
        ),
    ];
    for (x, material) in blocks {
        place(
            &mut rig,
            slab_of(Vec3::new(x, 0.4, -1.2), Vec3::splat(0.8), material),
        );
    }
    rig.add_emissive(
        Vec2::splat(1.),
        [6.; 3],
        Pose {
            position: Vec3::new(-3.5, 1.5, -1.),
            yaw: std::f32::consts::FRAC_PI_2,
        },
    );
    for frame in 0..SETTLE {
        rig.render(frame);
    }
    let resolved = rig.read_view(0, DiagnosticTarget::DynamicGiLight);
    let lit = pixels(resolved.size)
        .filter(|&pixel| resolved.at(pixel)[..3].iter().any(|&c| c > 0.))
        .count();
    let [deferred, inline] = [0, 1].map(|index| rig.read_view(index, DiagnosticTarget::Composite));
    let mut most = (0f32, [0; 2]);
    let mut peak = 0f32;
    let mut within = [0usize; 2];
    for pixel in pixels(deferred.size) {
        let [d, i] = [deferred.at(pixel), inline.at(pixel)];
        for c in 0..3 {
            peak = peak.max(i[c]);
            let departure = (d[c] - i[c]).abs() / i[c].abs().max(1e-3);
            within[usize::from(departure <= 1e-3)] += 1;
            if departure > most.0 {
                most = (departure, pixel);
            }
        }
    }
    eprintln!(
        "{lit} pixels deferred; {} of {} channels within 1e-3; the views depart by at most {} \
         of a pixel's radiance at {:?} (deferred {:?}, inline {:?}); the brightest reads {peak}",
        within[1],
        within[0] + within[1],
        most.0,
        most.1,
        deferred.at(most.1),
        inline.at(most.1)
    );
    assert!(
        lit > (lens.size[0] * lens.size[1] / 4) as usize,
        "completion lit {lit} pixels"
    );
    assert!(
        most.0 <= PARITY,
        "the deferred view departs from the inline one by {} at {:?}",
        most.0,
        most.1
    );
}

/// Plausible defect: completion's deferred light occludes the light it gathers
/// along a bent normal, which source completion occludes again, or loses
/// it where ambient occlusion has no bent normal to give: an occluded
/// corner then takes less light than the open floor from a sky that is the
/// same in every direction. The fixture: a corner of a floor and two walls
/// under a uniform sky fill and no other light, ambient occlusion at High,
/// beyond a volume of probes, so every pixel's light is the frame's
/// ambient gathered along its bent normal. Furnace oracle: completion
/// gives every surface it lights the same light, to 1e-4 of it, in the
/// open and deep in the corner; ambient occlusion bends the normals there,
/// so the comparison is not vacuous.
#[test]
fn a_uniform_sky_lights_every_bent_normal_alike() {
    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [96, 96],
        fov_y: 1.,
        near: 0.05,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    for view in &mut rig.views {
        view.settings.dynamic_gi = settings::DynamicGiQuality::High;
        view.settings.ambient_occlusion = settings::AmbientOcclusionQuality::High;
        view.settings.diagnostics.capture_dynamic_gi_light = true;
        view.input.diffuse_environment.intensity = 0.;
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [0.4; 3],
            ground_color: [0.4; 3],
            intensity: 1.,
        };
    }
    rig.look(Pose::at(Vec3::new(1.2, 1.2, 1.8)));
    // The probes stand twenty metres away.
    rig.scene
        .set_dynamic_gi_volumes(&rig.gpu.device, &[about(Vec3::splat(20.), 1., 4)])
        .expect("the volume");
    for (centre, size) in [
        (Vec3::new(0., -0.1, 0.), Vec3::new(6., 0.2, 6.)),
        (Vec3::new(-1.1, 1., 0.), Vec3::new(0.2, 2., 6.)),
        (Vec3::new(0., 1., -1.1), Vec3::new(6., 2., 0.2)),
    ] {
        place(&mut rig, slab(centre, size));
    }
    for frame in 0..32 {
        rig.render(frame);
    }
    let occlusion = rig.read(DiagnosticTarget::AmbientOcclusion);
    let light = rig.read(DiagnosticTarget::DynamicGiLight);
    let lit: Vec<_> = pixels(light.size)
        .filter(|&pixel| light.at(pixel)[0] > 0.)
        .collect();
    let bent = lit
        .iter()
        .filter(|&&pixel| {
            let [visibility, x, y, z] = occlusion.at(pixel);
            visibility < 0.8 && Vec3::new(x, y, z).length() > 0.5
        })
        .count();
    let mean = lit.iter().map(|&pixel| light.at(pixel)[0]).sum::<f32>() / lit.len() as f32;
    let most = lit
        .iter()
        .map(|&pixel| {
            let [r, g, b, _] = light.at(pixel);
            [r, g, b]
                .iter()
                .map(|&c| (c / mean - 1.).abs())
                .fold(0., f32::max)
        })
        .fold(0., f32::max);
    eprintln!(
        "{} pixels deferred, {bent} of them occluded and bent; light {mean}, departing by at most {most}",
        lit.len()
    );
    assert!(
        lit.len() > 96 * 96 / 2,
        "completion lit {} pixels",
        lit.len()
    );
    assert!(bent > 100, "ambient occlusion bent {bent} normals");
    assert!(most <= 1e-4, "the light departs from its mean by {most}");
}

/// A room whose six inward-facing single-sided walls lie directly on interior
/// probe planes of a larger DDGI volume (so probes on the walls themselves
/// become inactive and probes behind the walls are dormant void) must never
/// drop out to pitch black when panning across the walls or 3-axis corners,
/// under either deferred GI (depth-reconstructed `world`) or inline shading.
#[test]
fn panning_across_walls_coincident_with_interior_probe_planes_produces_no_black_dropouts() {
    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [96, 72],
        fov_y: 75f32.to_radians(),
        near: 0.1,
    };
    // 5x5x5 volume, spacing 2 m, planes at -4, -2, 0, +2, +4 on every axis.
    // Room walls lie strictly on interior planes -2 and +2; -4 and +4 are void.
    let volume = about(Vec3::ZERO, 2.0, 5);
    let mut rig = rig(&gpu, lens, Vec3::new(0.2, 0.1, 0.3), &[volume]);
    for view in &mut rig.views {
        view.settings.ambient_occlusion = settings::AmbientOcclusionQuality::High;
        view.input.diffuse_environment.intensity = 0.;
    }
    // Six inward-facing single-sided walls at ±2 on X, Y, Z (CCW: right × up == normal).
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let faces = [
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),     // +X wall facing -X
        (Vec3::X, Vec3::NEG_Z, Vec3::Y),     // -X wall facing +X
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),     // +Y ceiling facing -Y
        (Vec3::Y, Vec3::X, Vec3::NEG_Z),     // -Y floor facing +Y
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y), // +Z wall facing -Z
        (Vec3::Z, Vec3::X, Vec3::Y),         // -Z wall facing +Z
    ];
    for (normal, right, up) in faces {
        let first = vertices.len() as u32;
        let centre = -normal * 2.0;
        for (u, v) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
            vertices.push(Vertex {
                uv1: [0.; 2],
                position: (centre + (right * u + up * v) * 2.0).to_array(),
                normal: normal.to_array(),
                uv: [(u + 1.) * 0.5, (v + 1.) * 0.5],
                color: [1.; 4],
                tangent: [right.x, right.y, right.z, 1.],
            });
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|c| first + c));
    }
    place(
        &mut rig,
        Asset {
            meshes: vec![CpuMesh {
                vertices,
                indices,
                material: 0,
                deformation: Default::default(),
            }],
            materials: vec![Material {
                name: "room walls".into(),
                base: [ALBEDO, ALBEDO, ALBEDO, 1.],
                metallic: 0.,
                roughness: 1.,
                ..Material::default()
            }],
            images: Vec::new(),
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        },
    );
    // Internal emissive cube lighting the room strictly via DDGI bounce.
    place(
        &mut rig,
        slab_of(
            Vec3::new(0., -1.3, 0.),
            Vec3::splat(0.6),
            Material {
                name: "lamp".into(),
                base: [1.; 4],
                emissive: [18., 14., 10.],
                roughness: 1.,
                ..Material::default()
            },
        ),
    );

    let eye = Vec3::new(0.15, 0.25, 0.2);
    let orient = |yaw_deg: f32| Pose {
        position: eye,
        yaw: yaw_deg.to_radians(),
    };

    rig.look(orient(0.));
    let mut frame = 0u32;
    for _ in 0..20 {
        rig.render(frame);
        frame += 1;
    }

    // Pan 360° across all walls (+Z, -Z, +X, -X), ceiling (+Y), and 3-axis corners.
    let yaws = [0.0_f32, 22., 45., 90., 135., 180., 225., 270., 315.];
    for &yaw in &yaws {
        rig.look(orient(yaw));
        rig.render(frame);
        frame += 1;
        let composite = rig.read(DiagnosticTarget::Composite);
        let mut min_luma = f32::INFINITY;
        let mut sum_luma = 0.0_f32;
        let mut black_count = 0usize;
        let total = (composite.size[0] * composite.size[1]) as usize;
        for pixel in pixels(composite.size) {
            let [r, g, b, _] = composite.at(pixel);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            min_luma = min_luma.min(luma);
            sum_luma += luma;
            if luma < 1e-4 {
                black_count += 1;
            }
        }
        let mean_luma = sum_luma / total as f32;
        assert!(
            mean_luma > 0.05 && black_count == 0 && min_luma > mean_luma * 0.05,
            "yaw={yaw}: deferred GI dropped out on probe-aligned wall (black={black_count}/{total}, min={min_luma:.5}, mean={mean_luma:.5})"
        );
    }
}

/// Mean RGB over the pixels matching `includes`.
fn mean_rgb(image: &Image, includes: impl Fn([u32; 2]) -> bool) -> [f32; 3] {
    let mut sum = [0f32; 3];
    let mut count = 0usize;
    for pixel in pixels(image.size).filter(|&p| includes(p)) {
        let rgb = image.at(pixel);
        for c in 0..3 {
            sum[c] += rgb[c];
        }
        count += 1;
    }
    assert!(count > 0);
    sum.map(|v| v / count as f32)
}

/// Dynamic GI probes inside a sealed corridor see no sky. The ambient floor
/// lights the wall there, darkens with distance from `near_distance` toward
/// `far_scale` at `far_distance`, adds zero where `sky_visibility == 1`, and
/// injects zero bounce energy into DDGI probes.
#[test]
fn ambient_floor_attenuates_with_distance_respects_sky_visibility_and_injects_no_ddgi_bounce() {
    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [64, 48],
        fov_y: 0.5,
        near: 0.05,
    };
    let floor = AmbientFloor {
        sky_color: [0.4, 0.5, 0.7],
        ground_color: [0.1, 0.15, 0.2],
        intensity: 1.8,
        near_distance: 4.,
        far_distance: 20.,
        far_scale: 0.2,
    };
    // DDGI cascade covers the sealed cave end around x = -8, z in [-30, -22].
    let ddgi = DynamicGiVolume {
        origin: Vec3::new(-11., -3., -30.),
        spacing: Vec3::splat(2.),
        probes: [4, 4, 5],
    };
    let mut rig = rig(&gpu, lens, Vec3::new(-8., 0., -26.6), &[ddgi]);
    rig.views[0].input.diffuse_environment.intensity = 0.;
    rig.views[0].input.ambient_floor = floor;

    // Sealed corridor along Z at x = -8, interior x in [-11, -5], y in [-3, 3], z in [-29.6, 1.6].
    for (centre, size) in [
        (Vec3::new(-8., 0., -29.8), Vec3::new(6.8, 6.8, 0.4)), // back wall, front face at z = -29.6
        (Vec3::new(-8., 0., 1.8), Vec3::new(6.8, 6.8, 0.4)),   // front cap
        (Vec3::new(-11.2, 0., -14.), Vec3::new(0.4, 6.8, 32.)), // left wall
        (Vec3::new(-4.8, 0., -14.), Vec3::new(0.4, 6.8, 32.)), // right wall
        (Vec3::new(-8., 3.2, -14.), Vec3::new(6.8, 0.4, 32.)), // ceiling
        (Vec3::new(-8., -3.2, -14.), Vec3::new(6.8, 0.4, 32.)), // floor
    ] {
        place(&mut rig, slab(centre, size));
    }
    // Identical matte wall outside DDGI coverage, with unobstructed sky.
    place(
        &mut rig,
        slab(Vec3::new(8., 0., -10.), Vec3::new(6., 6., 0.4)),
    );

    for frame in 0..60 {
        rig.render(frame);
    }
    let sample = |rig: &mut Rig, eye: Vec3, frame| {
        rig.look(Pose::at(eye));
        rig.render(frame);
        mean_rgb(&rig.read(DiagnosticTarget::Composite), |[x, y]| {
            (30..34).contains(&x) && (22..26).contains(&y)
        })
    };
    let eye = |distance: f32| Vec3::new(-8., 0., -29.6 + distance);
    let near_high = sample(&mut rig, eye(3.), 60);
    let mid1_high = sample(&mut rig, eye(8.), 61);
    let mid2_high = sample(&mut rig, eye(14.), 62);
    let far_high = sample(&mut rig, eye(24.), 63);
    let open_high = sample(&mut rig, Vec3::new(8., 0., -6.8), 64);
    // The floor must not feed back into the probes during the warmup.
    rig.views[0].input.ambient_floor = AmbientFloor::DEFAULT;
    let probes_only = sample(&mut rig, eye(3.), 65);
    // All views share the same GI field. Disable it on the primary view
    // for a separate frame to measure the fallback at the same wall.
    rig.views[0].input.ambient_floor = floor;
    rig.views[0].settings.dynamic_gi = settings::DynamicGiQuality::Off;
    let near_off = sample(&mut rig, eye(3.), 66);

    let max_ch = |c: [f32; 3]| c[0].max(c[1]).max(c[2]);
    // 1. Only the view with dynamic GI can see that the sky is occluded.
    assert!(
        near_high[2] > 0.10,
        "near occluded wall was not illuminated by AmbientFloor: high={near_high:?}, off={near_off:?}"
    );
    // 2. Monotonic distance attenuation matching smoothstep(4, 20, d) down to far_scale = 0.2.
    for c in 0..3 {
        assert!(
            near_high[c] > mid1_high[c]
                && mid1_high[c] > mid2_high[c]
                && mid2_high[c] > far_high[c]
                && far_high[c] > 0.,
            "AmbientFloor channel {c} did not darken monotonically with distance: \
             near={}, mid1={}, mid2={}, far={}",
            near_high[c],
            mid1_high[c],
            mid2_high[c],
            far_high[c]
        );
        let r_mid1 = mid1_high[c] / near_high[c];
        let r_mid2 = mid2_high[c] / near_high[c];
        let r_far = far_high[c] / near_high[c];
        assert!(
            (r_mid1 - 0.875).abs() < 0.015,
            "channel {c} mid1 ratio {r_mid1} expected ~0.875"
        );
        assert!(
            (r_mid2 - 0.453125).abs() < 0.015,
            "channel {c} mid2 ratio {r_mid2} expected ~0.453125"
        );
        assert!(
            (r_far - floor.far_scale).abs() < 0.015,
            "channel {c} far ratio {r_far} expected ~{}",
            floor.far_scale
        );
    }
    for (name, rgb) in [
        ("open sky", open_high),
        ("no GI field", near_off),
        ("probes alone", probes_only),
    ] {
        assert!(
            max_ch(rgb) < 1e-5,
            "unexpected ambient light with {name}: {rgb:?}"
        );
    }
}

/// Deferred (`source_gi.wgsl`) vs inline (`DisabledLayers::deferred_gi`) parity
/// with active `AmbientFloor` within `PARITY` (AO off).
#[test]
fn the_deferred_resolve_matches_inline_with_ambient_floor() {
    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [128, 96],
        fov_y: 1.,
        near: 0.05,
    };
    let eye = Vec3::new(0., 1.6, 3.);
    let floor = AmbientFloor {
        sky_color: [0.35, 0.45, 0.6],
        ground_color: [0.15, 0.12, 0.08],
        intensity: 1.5,
        near_distance: 2.5,
        far_distance: 6.5,
        far_scale: 0.15,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    rig.add_view(lens, Antialiasing::Off);
    for (index, view) in rig.views.iter_mut().enumerate() {
        view.settings.dynamic_gi = settings::DynamicGiQuality::High;
        view.settings.diagnostics.disable.deferred_gi = index == 1;
        view.settings.diagnostics.capture_dynamic_gi_light = true;
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [0.3, 0.35, 0.5],
            ground_color: [0.1, 0.08, 0.06],
            intensity: 1.,
        };
        view.input.ambient_floor = floor;
    }
    for index in 0..2 {
        rig.look_view(index, Pose::at(eye));
    }
    // DDGI covers the left half; fade crosses the middle.
    let ddgi = DynamicGiVolume {
        origin: Vec3::new(-4., -0.5, -3.),
        spacing: Vec3::splat(0.5),
        probes: [9, 8, 9],
    };
    rig.scene
        .set_dynamic_gi_volumes(&rig.gpu.device, &[ddgi])
        .unwrap();
    let grey = |base: f32| Material {
        name: "ambient floor parity".into(),
        base: [base, base, base, 1.],
        metallic: 0.,
        roughness: 0.8,
        ..Material::default()
    };
    place(
        &mut rig,
        slab_of(Vec3::new(0., -0.1, -1.), Vec3::new(8., 0.2, 6.), grey(0.6)),
    );
    place(
        &mut rig,
        slab_of(Vec3::new(0., 2., -3.1), Vec3::new(8., 4., 0.2), grey(0.5)),
    );
    for (x, material) in [
        (
            -2.2,
            Material {
                metallic: 1.,
                roughness: 0.4,
                ..grey(0.9)
            },
        ),
        (
            -0.8,
            Material {
                clearcoat: 1.,
                coat_roughness: 0.1,
                base: [0.7, 0.2, 0.1, 1.],
                ..grey(0.)
            },
        ),
        (
            0.4,
            Material {
                unlit: true,
                ..grey(0.4)
            },
        ),
        (
            1.5,
            Material {
                emissive: [1.5, 0.8, 0.2],
                ..grey(0.3)
            },
        ),
    ] {
        place(
            &mut rig,
            slab_of(Vec3::new(x, 0.4, -1.2), Vec3::splat(0.8), material),
        );
    }
    rig.add_emissive(
        Vec2::splat(1.),
        [6.; 3],
        Pose {
            position: Vec3::new(-3.5, 1.5, -1.),
            yaw: std::f32::consts::FRAC_PI_2,
        },
    );

    for frame in 0..140 {
        rig.render(frame);
    }
    let resolved = rig.read_view(0, DiagnosticTarget::DynamicGiLight);
    let lit = pixels(resolved.size)
        .filter(|&pixel| resolved.at(pixel)[..3].iter().any(|&c| c > 0.))
        .count();
    let [deferred, inline] = [0, 1].map(|index| rig.read_view(index, DiagnosticTarget::Composite));
    let mut most = (0f32, [0; 2]);
    for pixel in pixels(deferred.size) {
        let [d, i] = [deferred.at(pixel), inline.at(pixel)];
        for c in 0..3 {
            let departure = (d[c] - i[c]).abs() / i[c].abs().max(1e-3);
            if departure > most.0 {
                most = (departure, pixel);
            }
        }
    }
    eprintln!(
        "AmbientFloor parity: {lit} pixels deferred; max departure {} at {:?} \
         (deferred {:?}, inline {:?}, resolved {:?})",
        most.0,
        most.1,
        deferred.at(most.1),
        inline.at(most.1),
        resolved.at(most.1)
    );
    assert!(
        lit > (lens.size[0] * lens.size[1] / 4) as usize,
        "AmbientFloor must defer opaque pixels (deferred {lit})"
    );
    assert!(
        most.0 <= PARITY,
        "AmbientFloor deferred vs inline departed by {} at {:?}",
        most.0,
        most.1
    );
}

/// At grazing angles a probe outside a thin shell can see both the wall and
/// the sky beyond its silhouette in one depth footprint. The closed room has
/// no light path to the sky. Remove one wall and the same floor strip's
/// reflected rays go straight through the opening. Only the environment's
/// specular lobe carries blue. This isolates a settled camera at High.
#[test]
fn a_sealed_corner_reflects_the_sky_only_with_an_open_wall() {
    use sgl_3d::environment::{EnvironmentMap, PmremAtlas};

    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [160, 100],
        fov_y: 1.,
        near: 0.05,
    };
    let eye = Vec3::new(-1.08, 1.6, -3.36);
    let pose = Pose {
        position: eye,
        yaw: 1.47,
    };
    let camera = lens.camera(pose);
    let spacing = Vec3::new(1.9, 1.15, 1.9);
    let env = EnvironmentMap {
        panorama: image::RgbaImage::from_pixel(4, 2, image::Rgba([0, 0, 255, 255])),
        filtered: PmremAtlas {
            width: 336,
            height: 64,
            rgba16: [0u16, 0, 0x3c00, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .cycle()
                .take(336 * 64 * 8)
                .collect(),
        },
    };
    let mat = Material {
        name: "neutral".into(),
        base: [0.5, 0.5, 0.5, 1.],
        metallic: 0.,
        roughness: 0.42,
        double_sided: false,
        ..Material::default()
    };
    // Project the same strip on both sides of the comparison. From y=1.6,
    // the reflection rises <0.22 m before crossing the missing wall at z=-1.67.
    let strip: Vec<_> = pixels(lens.size)
        .filter(|&p| {
            let ray = lens.ray(&camera, scenario::image::centre(p));
            if ray.y >= 0. {
                return false;
            }
            let floor = eye - ray * (eye.y / ray.y);
            (-9.0..-5.8).contains(&floor.x)
                && (-1.87..-1.67).contains(&floor.z)
                && floor.x + (-1.67 - floor.z) * ray.x / ray.z > -10.
        })
        .collect();
    let measure = |phase: f32, opening: bool| {
        let volume = DynamicGiVolume {
            origin: (Vec3::new(-6., -1., -5.) + Vec3::splat(phase)) * spacing,
            spacing,
            probes: [8, 5, 7],
        };
        let mut r = rig(&gpu, lens, eye, &[volume]);
        let sky = r
            .scene
            .add_environment(&gpu.device, &gpu.queue, &env)
            .unwrap();
        let view = &mut r.views[0];
        view.input.environment = sgl_3d::FrameEnvironment::Map(sky);
        view.input.diffuse_environment.intensity = 0.;
        view.input.reflection_environment.intensity = 1.;
        view.settings.diagnostics.capture_dynamic_gi_light = true;
        let mut slab = |centre, size| place(&mut r, slab_of(centre, size, mat.clone()));
        for y in [-0.12, 2.37] {
            slab(Vec3::new(-5., y, -4.17), Vec3::new(10.28, 0.24, 5.28));
        }
        for x in [-10.07, 0.07] {
            slab(Vec3::new(x, 1.125, -4.17), Vec3::new(0.14, 2.25, 5.));
        }
        slab(Vec3::new(-5., 1.125, -6.74), Vec3::new(10.28, 2.25, 0.14));
        if !opening {
            slab(Vec3::new(-5., 1.125, -1.6), Vec3::new(10.28, 2.25, 0.14));
        }
        r.look(pose);
        for i in 0..72 {
            r.render(i);
        }
        let sky = r.read(DiagnosticTarget::DynamicGiLight);
        let frame = r.read(DiagnosticTarget::Composite);
        let peak = |image: &Image, channel: usize| {
            strip
                .iter()
                .map(|&p| image.at(p)[channel])
                .fold(0f32, f32::max)
        };
        // An enclosed room also has no path to the sky at the wall ends
        // or along the ceiling. Include those edges in the rendered result.
        let blue = if opening {
            // The open reflection spans the strip. A lone bright pixel
            // must not pass even if it is brighter than the sealed room.
            let lit = strip.iter().filter(|&&p| frame.at(p)[2] > 0.).count();
            assert!(
                lit > strip.len() / 2,
                "only {lit}/{} open pixels reflect the sky at phase {phase}",
                strip.len()
            );
            peak(&frame, 2)
        } else {
            pixels(lens.size)
                .map(|p| frame.at(p)[2])
                .fold(0f32, f32::max)
        };
        (peak(&sky, 3), blue)
    };
    for phase in [0., 0.5] {
        let closed = measure(phase, false);
        let open = measure(phase, true);
        eprintln!(
            "Phase {phase}: sky visibility and reflected blue closed={closed:?}, open={open:?}"
        );

        // The same 1% open-sky leak budget as the inward-facing room.
        // Require real reflected light through the aperture independently.
        assert!(
            open.0 > 0. && open.1 > 0.,
            "no sky through the opening: {open:?}"
        );
        assert!(
            closed.0 < 0.01 * open.0 && closed.1 < 0.01 * open.1,
            "floor seam at phase {phase}: closed={closed:?}, open={open:?}"
        );
    }
}
