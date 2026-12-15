//! Dynamic GI at Ultra and High lighting a wall from emitters
//! that only its world rays see, in the scenario harness (`specs/testing.md`,
//! "SGL3D scenario harness"): a floor of thin bright fissures on black
//! basalt, a narrow untextured strip and a distant panel. Compare the wall
//! against f64 quadrature and polygon integrals in motion, after a cut and
//! at rest.
//! Each test runs alone by name.
//!
//! Nothing lights these scenes but the emitter: no lamp, no fill, a black
//! sky, a black floor. The wall's light is read from the linear scene before
//! tone mapping (`DiagnosticTarget::Composite`): a rough dielectric wall
//! without a specular lobe shows its albedo times its irradiance over π, and
//! the black floor returns none of the wall's light, so the one bounce from
//! the emitter to the wall is the whole truth.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::{Pose, View};
use scenario::image::{Image, Region};
use scenario::rig::{Gpu, Rig, gpu};
use sgl_3d::asset::{self, Asset, CpuMesh, Material, MaterialTexture, Vertex};
use sgl_3d::diagnostics::{self, DiagnosticTarget};
use sgl_3d::glam::{DVec3, Mat4, Vec3};
use sgl_3d::settings::{Antialiasing, DynamicGiQuality};
use sgl_3d::{DynamicGiVolume, HemisphereLight, InstanceId, InstanceState, Mobility};

/// The emitters' linear radiance at full strength: a molten fissure's.
const EMISSIVE: [f32; 3] = [12., 5.4, 1.2];
/// The wall's diffuse reflectance: dark stone.
const WALL_ALBEDO: [f32; 3] = [0.25, 0.22, 0.2];
/// The wall's plane, facing +Z, and its extent.
const WALL_Z: f64 = -2.;
const WALL_HALF_WIDTH: f32 = 4.;
const WALL_HEIGHT: f32 = 4.;
/// The floor: 8 m across X, 4 m deep in Z, its top at y = 0, the wall
/// standing on its far edge.
const FLOOR_HALF: [f64; 2] = [4., 2.];
/// The fissure map's side in texels, its repeats across the floor (6 along
/// X, 3 along Z: square texels of 5.2 mm) and the share of its texels that
/// are fissures.
const MAP: usize = 256;
const REPEATS: [f64; 2] = [6., 3.];
const FISSURES: f64 = 0.15;
/// The view: 512 pixels square, from 4.6 m before the wall at a standing
/// eye's height.
const LENS: View = View {
    size: [512, 512],
    fov_y: 1.,
    near: 0.05,
};
const EYE: Vec3 = Vec3::new(0., 1.6, 2.6);
/// The frames the emitter's light takes to settle in the probes (each
/// bounce a turn of every probe) and the frames a pixel accumulates at most.
const SETTLE: u32 = 240;
/// The pixels compared lie this far above the floor and below the wall's
/// top: within a decimetre of the crease the light changes faster than any
/// probe spacing resolves.
const LOWEST: f64 = 0.3;
const HIGHEST: f64 = 3.9;

/// One quad of `material` between `corners` (counter-clockwise seen from its
/// front), with `uv` at each corner.
fn quad(
    corners: [Vec3; 4],
    uv: [[f32; 2]; 4],
    material: Material,
    images: Vec<asset::Image>,
) -> Asset {
    let normal = (corners[1] - corners[0])
        .cross(corners[2] - corners[0])
        .normalize();
    let tangent = (corners[1] - corners[0]).normalize();
    let vertices = (0..4)
        .map(|corner| Vertex {
            uv1: [0.; 2],
            position: corners[corner].to_array(),
            normal: normal.to_array(),
            uv: uv[corner],
            color: [1.; 4],
            tangent: [tangent.x, tangent.y, tangent.z, 1.],
        })
        .collect();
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
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// A closed box about `centre`, `size` metres across, rough and dielectric
/// with no specular lobe, of `albedo`, its faces seen from outside.
fn slab(centre: Vec3, size: Vec3, albedo: [f32; 3]) -> Asset {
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
        materials: vec![stone(albedo)],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// A rough dielectric of `albedo` without a specular lobe: its response to
/// its irradiance over π is its albedo.
fn stone(albedo: [f32; 3]) -> Material {
    Material {
        name: "emitter fixture".into(),
        base: [albedo[0], albedo[1], albedo[2], 1.],
        metallic: 0.,
        roughness: 1.,
        specular: 0.,
        ..Material::default()
    }
}

/// Black basalt emitting `EMISSIVE` times its emission map's (or 1 without
/// one).
fn basalt(map: Option<asset::Image>) -> (Material, Vec<asset::Image>) {
    let textured = map.is_some();
    (
        Material {
            emissive: EMISSIVE,
            emissive_texture: textured.then(|| MaterialTexture::new(0)),
            ..stone([0.; 3])
        },
        map.into_iter().collect(),
    )
}

/// The fissure map: thin cracks along the borders of a periodic Voronoi
/// tiling of 24 cells, the `FISSURES` share of its texels nearest a border,
/// white (sRGB 255, linear 1) on black (0), so its linear mean is exactly
/// that share. Returns the image and each texel's linear value, row by row.
fn fissures() -> (image::RgbaImage, Vec<f64>) {
    // A fixed scatter of cell sites in the unit square (a linear
    // congruential sequence, so the map is the same on every run).
    let mut state = 0x2545_f491_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let sites: Vec<[f64; 2]> = (0..24).map(|_| [next(), next()]).collect();
    // Each texel's distance to the border of its cell: half the difference
    // of its two nearest sites' distances, over the tiling's period.
    let border: Vec<f64> = (0..MAP * MAP)
        .map(|at| {
            let p = [
                ((at % MAP) as f64 + 0.5) / MAP as f64,
                ((at / MAP) as f64 + 0.5) / MAP as f64,
            ];
            let mut nearest = [f64::INFINITY; 2];
            for site in &sites {
                for dy in [-1., 0., 1.] {
                    for dx in [-1., 0., 1.] {
                        let d =
                            ((p[0] - site[0] - dx).powi(2) + (p[1] - site[1] - dy).powi(2)).sqrt();
                        if d < nearest[0] {
                            nearest = [d, nearest[0]];
                        } else if d < nearest[1] {
                            nearest[1] = d;
                        }
                    }
                }
            }
            (nearest[1] - nearest[0]) * 0.5
        })
        .collect();
    let mut sorted = border.clone();
    sorted.sort_by(f64::total_cmp);
    let count = (FISSURES * (MAP * MAP) as f64).round() as usize;
    let threshold = sorted[count - 1];
    let linear: Vec<f64> = border
        .iter()
        .map(|&d| if d <= threshold { 1. } else { 0. })
        .collect();
    let image = image::RgbaImage::from_fn(MAP as u32, MAP as u32, |x, y| {
        let lit = linear[y as usize * MAP + x as usize] > 0.;
        let code = if lit { 255 } else { 0 };
        image::Rgba([code, code, code, 255])
    });
    (image, linear)
}

/// The scene's emitter.
#[derive(Clone, Copy, PartialEq)]
enum Emitter {
    /// The whole floor, `EMISSIVE` times the fissure map.
    Fissures,
    /// A strip on the black floor 0.24 m deep and 4 m wide, a metre before
    /// the wall.
    Strip,
}

/// The strip's corners (`Emitter::Strip`), counter-clockwise from above.
const STRIP: [[f64; 2]; 2] = [[-2., 2.], [-1.12, -0.88]];
/// How far above the floor the strip lies, so its light is its own.
const STRIP_LIFT: f32 = 0.002;

/// The view that stays still at `REFERENCE_EYE`, ten and a half metres
/// before the wall, which it shows whole.
const REFERENCE: usize = 1;
const REFERENCE_EYE: Vec3 = Vec3::new(0., 2., 8.5);

/// A rig of one view at `EYE` and the still `REFERENCE` view, each looking
/// along -Z, under a black sky with no fill or lamp, with dynamic GI at
/// `quality` over a volume of probes half a metre apart about the floor and
/// the wall, and the wall, the floor and `emitter`. Returns the rig and the
/// wall.
fn rig(gpu: &Gpu, quality: DynamicGiQuality, emitter: Emitter) -> (Rig, InstanceId) {
    let mut rig = Rig::new(gpu, LENS, Antialiasing::Off, 0.);
    rig.add_view(LENS, Antialiasing::Off);
    rig.look_view(REFERENCE, Pose::at(REFERENCE_EYE));
    for view in &mut rig.views {
        view.settings.dynamic_gi = quality;
        view.settings.diagnostics.capture_source_id = true;
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [0.; 3],
            ground_color: [0.; 3],
            intensity: 0.,
        };
    }
    rig.look(Pose::at(EYE));
    let volume = DynamicGiVolume {
        origin: Vec3::new(-4.25, -0.25, -2.25),
        spacing: Vec3::splat(0.5),
        probes: [18, 10, 10],
    };
    rig.scene
        .set_dynamic_gi_volumes(&rig.gpu.device, &[volume])
        .expect("the volume");
    let wall = place(
        &mut rig,
        slab(
            Vec3::new(0., WALL_HEIGHT * 0.5, WALL_Z as f32 - 0.1),
            Vec3::new(WALL_HALF_WIDTH * 2., WALL_HEIGHT, 0.2),
            WALL_ALBEDO,
        ),
    );
    // The floor's body, black, beneath its top.
    let [hx, hz] = FLOOR_HALF.map(|half| half as f32);
    place(
        &mut rig,
        slab(
            Vec3::new(0., -0.101, 0.),
            Vec3::new(hx * 2., 0.2, hz * 2.),
            [0.; 3],
        ),
    );
    let top = |[x0, x1]: [f32; 2], [z0, z1]: [f32; 2], y: f32| {
        [
            Vec3::new(x0, y, z1),
            Vec3::new(x1, y, z1),
            Vec3::new(x1, y, z0),
            Vec3::new(x0, y, z0),
        ]
    };
    match emitter {
        Emitter::Fissures => {
            let (map, _) = fissures();
            let (material, images) = basalt(Some(asset::Image::Rgba8(map)));
            let [u, v] = REPEATS.map(|repeats| repeats as f32);
            place(
                &mut rig,
                quad(
                    top([-hx, hx], [-hz, hz], 0.),
                    [[0., v], [u, v], [u, 0.], [0., 0.]],
                    material,
                    images,
                ),
            );
        }
        Emitter::Strip => {
            place(
                &mut rig,
                quad(
                    top([-hx, hx], [-hz, hz], 0.),
                    [[0.; 2]; 4],
                    stone([0.; 3]),
                    Vec::new(),
                ),
            );
            let (material, images) = basalt(None);
            let [[x0, x1], [z0, z1]] = STRIP.map(|side| side.map(|at| at as f32));
            place(
                &mut rig,
                quad(
                    top([x0, x1], [z0, z1], STRIP_LIFT),
                    [[0.; 2]; 4],
                    material,
                    images,
                ),
            );
        }
    }
    (rig, wall)
}

/// Adds `asset` as a static instance where it was modelled.
fn place(rig: &mut Rig, asset: Asset) -> InstanceId {
    let Gpu { device, queue } = &rig.gpu;
    let model = rig.scene.add_asset(device, queue, asset).unwrap().model;
    rig.scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .unwrap()
}

/// The form factor from a point with unit `normal` to a planar polygon, by
/// Lambert's formula: E / (π L) of a lambertian polygon of radiance L.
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

/// The emitter's irradiance over π at the wall's point `(x, y)`, per unit
/// of `EMISSIVE`, tabulated on a grid of `TRUTH_STEP` metres and read
/// bilinearly between its points.
struct Truth {
    xs: Vec<f64>,
    ys: Vec<f64>,
    values: Vec<f64>,
}

const TRUTH_STEP: f64 = 0.1;

impl Truth {
    fn new(emitter: Emitter) -> Truth {
        Truth::on_plane(emitter, WALL_Z)
    }

    /// The emitter's light, as `new` gives it, on the plane `z` before the
    /// wall facing +Z: where the probes in front of the wall stand.
    fn on_plane(emitter: Emitter, z: f64) -> Truth {
        let xs: Vec<f64> = (0..=72).map(|i| -3.6 + f64::from(i) * TRUTH_STEP).collect();
        let ys: Vec<f64> = (0..=39).map(|i| 0.2 + f64::from(i) * TRUTH_STEP).collect();
        let at = |x: f64, y: f64| -> f64 {
            let point = DVec3::new(x, y, z);
            match emitter {
                Emitter::Strip => {
                    let [[x0, x1], [z0, z1]] = STRIP;
                    let lift = f64::from(STRIP_LIFT);
                    let corners = [
                        DVec3::new(x0, lift, z1),
                        DVec3::new(x1, lift, z1),
                        DVec3::new(x1, lift, z0),
                        DVec3::new(x0, lift, z0),
                    ];
                    form_factor(point, DVec3::Z, &corners)
                }
                Emitter::Fissures => fissure_quadrature(point),
            }
        };
        let values = ys
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| (x, y)))
            .map(|(x, y)| at(x, y))
            .collect();
        Truth { xs, ys, values }
    }

    fn at(&self, x: f64, y: f64) -> f64 {
        let cell = |grid: &[f64], v: f64| {
            let f = ((v - grid[0]) / TRUTH_STEP).clamp(0., (grid.len() - 2) as f64 + 0.999_999);
            (f.floor() as usize, f.fract())
        };
        let (i, fx) = cell(&self.xs, x);
        let (j, fy) = cell(&self.ys, y);
        let w = self.xs.len();
        let v = |i: usize, j: usize| self.values[j * w + i];
        let low = v(i, j) * (1. - fx) + v(i + 1, j) * fx;
        let high = v(i, j + 1) * (1. - fx) + v(i + 1, j + 1) * fx;
        low * (1. - fy) + high * fy
    }
}

/// The fissured floor's irradiance over π at the wall's `point`, per unit
/// of `EMISSIVE`: the sum over the floor of the map's linear value times
/// cos θ cos θ' / (π r²), by the midpoint rule over cells of 4 × 4 texels
/// (2.1 cm), each its texels' exact mean, which a wall point at least 0.2 m
/// above the floor sees as a point to better than a part in a thousand.
fn fissure_quadrature(point: DVec3) -> f64 {
    thread_local! {
        static CELLS: Vec<f64> = {
            let (_, linear) = fissures();
            const BLOCK: usize = 4;
            let side = MAP / BLOCK;
            (0..side * side)
                .map(|at| {
                    let (bx, by) = (at % side, at / side);
                    let mut sum = 0.;
                    for y in 0..BLOCK {
                        for x in 0..BLOCK {
                            sum += linear[(by * BLOCK + y) * MAP + bx * BLOCK + x];
                        }
                    }
                    sum / (BLOCK * BLOCK) as f64
                })
                .collect()
        };
    }
    CELLS.with(|cells| {
        let side = MAP / 4;
        let [cx, cz] = REPEATS.map(|repeats| (repeats * side as f64) as usize);
        let [dx, dz] = [
            2. * FLOOR_HALF[0] / cx as f64,
            2. * FLOOR_HALF[1] / cz as f64,
        ];
        let mut sum = 0.;
        for k in 0..cz {
            // V runs from 0 at the floor's far edge (z = -2) to 3 at its
            // near edge, as the quad's corners map it.
            let z = -FLOOR_HALF[1] + (k as f64 + 0.5) * dz;
            let row = (k % side) * side;
            let along = z - point.z;
            for i in 0..cx {
                let value = cells[row + i % side];
                if value == 0. {
                    continue;
                }
                let x = -FLOOR_HALF[0] + (i as f64 + 0.5) * dx;
                let r2 = (x - point.x).powi(2) + point.y * point.y + along * along;
                sum += value * along * point.y / (r2 * r2);
            }
        }
        sum * dx * dz / std::f64::consts::PI
    })
}

/// Where the centre of `pixel` of a view at `eye` meets the wall's plane.
fn on_wall(eye: Vec3, pixel: [u32; 2]) -> DVec3 {
    let tan = f64::from(LENS.fov_y * 0.5).tan();
    let ndc = |at: u32, size: u32| (f64::from(at) + 0.5) / f64::from(size) * 2. - 1.;
    let aspect = f64::from(LENS.size[0]) / f64::from(LENS.size[1]);
    let eye = eye.as_dvec3();
    let depth = eye.z - WALL_Z;
    DVec3::new(
        eye.x + ndc(pixel[0], LENS.size[0]) * tan * aspect * depth,
        eye.y - ndc(pixel[1], LENS.size[1]) * tan * depth,
        WALL_Z,
    )
}

/// The wall's pixels of the last frame, two pixels inside its outline, whose
/// point on the wall lies between `LOWEST` and `HIGHEST`.
fn compared(rig: &Rig, wall: InstanceId, eye: Vec3) -> Region {
    let seen = rig
        .read(DiagnosticTarget::SourceId)
        .region_of(diagnostics::source_id(wall))
        .eroded(2);
    Region::from_fn(seen.size, |pixel| {
        let y = on_wall(eye, pixel).y;
        seen.contains(pixel) && (LOWEST..=HIGHEST).contains(&y)
    })
}

/// The light `image` of the still `REFERENCE` view shows at the wall's
/// `point`, read bilinearly between its pixels' centres, where all four lie
/// on the wall (`wall`, the view's wall pixels).
fn reference_light(image: &Image, wall: &Region, point: DVec3) -> Option<f64> {
    let tan = f64::from(LENS.fov_y * 0.5).tan();
    let aspect = f64::from(LENS.size[0]) / f64::from(LENS.size[1]);
    let eye = REFERENCE_EYE.as_dvec3();
    let depth = eye.z - WALL_Z;
    let at = |ndc: f64, size: u32| (ndc + 1.) * 0.5 * f64::from(size) - 0.5;
    let x = at((point.x - eye.x) / (tan * aspect * depth), LENS.size[0]);
    let y = at((eye.y - point.y) / (tan * depth), LENS.size[1]);
    let [x0, y0] = [x.floor(), y.floor()];
    let [fx, fy] = [x - x0, y - y0];
    let pixel = |dx: f64, dy: f64| [(x0 + dx) as u32, (y0 + dy) as u32];
    let corners = [pixel(0., 0.), pixel(1., 0.), pixel(0., 1.), pixel(1., 1.)];
    if x0 < 0. || y0 < 0. || !corners.iter().all(|&corner| wall.contains(corner)) {
        return None;
    }
    let [a, b, c, d] = corners.map(|corner| light(image, corner));
    Some((a * (1. - fx) + b * fx) * (1. - fy) + (c * (1. - fx) + d * fx) * fy)
}

/// A pixel's light over its truth: the mean over red, green and blue of the
/// picture over the wall's albedo and the emitter's radiance.
fn light(image: &Image, pixel: [u32; 2]) -> f64 {
    let texel = image.at(pixel);
    (0..3)
        .map(|c| f64::from(texel[c]) / f64::from(WALL_ALBEDO[c] * EMISSIVE[c]))
        .sum::<f64>()
        / 3.
}

/// The largest and the root-mean-square relative error of the wall's light
/// in `image`, seen from `eye`, against the truth.
fn spatial(image: &Image, region: &Region, eye: Vec3, truth: &Truth) -> (f64, f64) {
    assert!(
        region.len() > 10_000,
        "the wall shows {} pixels",
        region.len()
    );
    let (most, squares) = region.iter().fold((0f64, 0f64), |(most, squares), pixel| {
        let point = on_wall(eye, pixel);
        let error = light(image, pixel) / truth.at(point.x, point.y) - 1.;
        (most.max(error.abs()), squares + error * error)
    });
    (most, (squares / region.len() as f64).sqrt())
}

/// The largest and the root-mean-square relative departure of the wall's
/// light in `image`, seen from `eye`, from the light the still `REFERENCE`
/// view's `reference` shows at the same points.
fn motion(
    image: &Image,
    (reference, wall): (&Image, &Region),
    region: &Region,
    eye: Vec3,
) -> (f64, f64) {
    let errors: Vec<f64> = region
        .iter()
        .filter_map(|pixel| {
            let still = reference_light(reference, wall, on_wall(eye, pixel))?;
            Some(light(image, pixel) / still - 1.)
        })
        .collect();
    assert!(
        errors.len() > 10_000,
        "the still view shows {} of the pixels",
        errors.len()
    );
    let most = errors
        .iter()
        .fold(0f64, |most, error| most.max(error.abs()));
    (
        most,
        (errors.iter().map(|error| error * error).sum::<f64>() / errors.len() as f64).sqrt(),
    )
}

/// The largest and the root-mean-square relative change of the emitter's
/// light over `region`, seen from `eye`, between the wall (`truth`) and
/// the plane its nearest probes stand on (`probes`): what the volume's
/// lattice cannot resolve, since a probe measures the light where it stands.
fn parallax(truth: &Truth, probes: &Truth, region: &Region, eye: Vec3) -> (f64, f64) {
    let (most, squares) = region.iter().fold((0f64, 0f64), |(most, squares), pixel| {
        let point = on_wall(eye, pixel);
        let change = probes.at(point.x, point.y) / truth.at(point.x, point.y) - 1.;
        (most.max(change.abs()), squares + change * change)
    });
    (most, (squares / region.len() as f64).sqrt())
}

/// The settled view's frames, `SETTLE` of them at `EYE`.
fn settle(rig: &mut Rig) {
    for frame in 0..SETTLE {
        rig.render(frame);
    }
}

/// The most a pixel's light may depart, relative to it, from the light the
/// still view shows at the same point of the wall, and the root-mean-square
/// departure over the wall, in any frame of a pan or the first after a cut.
/// The volume's light at a point is the same from every view but for its
/// visibility test's offset toward the viewer (`ddgi_cascade_light`'s
/// self-shadow bias, Majercik et al. 2019), which moves it by up to 5%
/// where the wall's top meets the probes above it.
const MOST_MOTION: f64 = 0.1;
const RMS_MOTION: f64 = 0.01;

/// Plausible defect: the wall's light, which the emitter reaches through
/// world rays alone, is noise under motion: a few rays a frame hitting thin
/// bright fissures (or missing a narrow strip) decide a probe's whole light,
/// and newly seen pixels or a cut show it as blotches. The fixture: the wall
/// facing `emitter`, settled, then a pan up and to the left of 6 frames
/// without a cut, then a cut to another viewpoint, beside a view that
/// stays still. Oracles, in each frame: motion adds nothing, the wall's
/// light departing from the still view's at the same points by at most
/// `MOST_MOTION` at any pixel and `RMS_MOTION` over the wall; and against
/// the f64 quadrature of the emitter's light on the wall (`Truth`), it
/// errs by no more, at most and in root mean square, than that light
/// itself changes between the wall and the plane of the probes before it
/// (`parallax`), which the lattice cannot resolve.
fn steady_in_a_pan_and_a_cut(emitter: Emitter) {
    let Some(gpu) = gpu() else { return };
    let truth = Truth::new(emitter);
    let probes = Truth::on_plane(emitter, WALL_Z + PROBE_GAP);
    let (mut rig, wall) = rig(&gpu, DynamicGiQuality::Ultra, emitter);
    settle(&mut rig);
    let pan = Vec3::new(-0.08, 0.05, 0.);
    let mut eyes: Vec<(String, Vec3)> = (1..=6)
        .map(|step| (format!("pan frame {step}"), EYE + pan * step as f32))
        .collect();
    eyes.push((
        "first frame after a cut".into(),
        EYE + Vec3::new(0.9, -0.4, -0.5),
    ));
    let mut failures = Vec::new();
    for (frame, (name, eye)) in (SETTLE..).zip(eyes) {
        rig.look(Pose::at(eye));
        if name.contains("cut") {
            rig.views[0].input.camera_cut = true;
        }
        rig.render(frame);
        let region = compared(&rig, wall, eye);
        let image = rig.read(DiagnosticTarget::Composite);
        let reference = rig.read_view(REFERENCE, DiagnosticTarget::Composite);
        let still_wall = rig
            .read_view(REFERENCE, DiagnosticTarget::SourceId)
            .region_of(diagnostics::source_id(wall));
        let (most, rms) = spatial(&image, &region, eye, &truth);
        let (moved, moved_rms) = motion(&image, (&reference, &still_wall), &region, eye);
        let (most_parallax, rms_parallax) = parallax(&truth, &probes, &region, eye);
        eprintln!(
            "{name}: the wall's light departs from the still view's by at most {moved:.4} and \
             {moved_rms:.4} rms, and errs from its truth by at most {most:.4} and {rms:.4} rms \
             (the lattice's parallax: {most_parallax:.4} and {rms_parallax:.4})"
        );
        if moved > MOST_MOTION || moved_rms > RMS_MOTION {
            failures.push(format!(
                "{name}: moved {moved:.4} at most, {moved_rms:.4} rms"
            ));
        }
        if most > most_parallax || rms > rms_parallax {
            failures.push(format!("{name}: erred {most:.4} at most, {rms:.4} rms"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// How far before the wall the nearest probes that light it stand: half the
/// volume's spacing (those half a spacing behind it see none of the light).
const PROBE_GAP: f64 = 0.25;

/// The frames a still view's pixel is read over.
const STILL_FRAMES: u32 = 32;
/// The most a pixel's light may move over them, relative to its mean, and
/// the mean over the wall of its frame-to-frame deviation: a settled scene
/// at rest shows the same light from frame to frame, up to what each
/// frame's new rays add to probes that keep 97% of what they held.
const MOST_SWING: f64 = 0.02;
const MEAN_DEVIATION: f64 = 0.002;

/// Plausible defect: a settled still view boils: each frame's few rays on
/// thin bright fissures or a narrow strip move the light the wall shows.
/// The fixture: the wall facing `emitter`, settled, then 32 frames at rest.
/// Oracle: unchanging light. Each pixel's light moves by at most
/// `MOST_SWING` of its mean, the wall's pixels deviate from their means by
/// `MEAN_DEVIATION` on average, and the frames' mean errs from the truth by
/// no more, in root mean square, than the lattice's parallax.
fn still_without_boiling(emitter: Emitter, refresh: bool) {
    let Some(gpu) = gpu() else { return };
    let truth = Truth::new(emitter);
    let (mut rig, wall) = rig(&gpu, DynamicGiQuality::Ultra, emitter);
    settle(&mut rig);
    // Capture near the observer. The wall lies outside the reflection box,
    // so a published cube cannot change the wall's reflected or diffuse light.
    let probe = refresh.then(|| {
        let probe = sgl_3d::LiveSpecularProbe {
            center: EYE,
            world_to_local: sgl_3d::glam::Mat4::from_translation(-EYE),
            influence: sgl_3d::baked_specular_probe::SpecularProbeBox {
                min: Vec3::splat(-1.),
                max: Vec3::splat(1.),
            },
            blend: Vec3::ZERO,
            proxy: None,
            face_size: 64,
            hidden_groups: 0,
        };
        rig.scene
            .add_live_specular_probe(&rig.gpu.device, &rig.gpu.queue, probe)
            .unwrap()
    });
    let mut published = false;
    let frames: Vec<Image> = (SETTLE..SETTLE + STILL_FRAMES)
        .map(|frame| {
            if let Some(id) = probe {
                let view = &mut rig.views[0];
                let progress = rig
                    .renderer
                    .refresh_specular_probe(
                        &rig.gpu.device,
                        &rig.gpu.queue,
                        &mut rig.scene,
                        &mut view.view,
                        &view.input,
                        &view.settings,
                        None,
                        id,
                        sgl_3d::ProbeRefreshPace::FacePerCall,
                    )
                    .unwrap();
                published |= matches!(progress, sgl_3d::ProbeRefresh::Published);
            }
            rig.render(frame);
            rig.read(DiagnosticTarget::Composite)
        })
        .collect();
    assert!(
        !refresh || published,
        "no live reflection reached the scene"
    );
    let region = compared(&rig, wall, EYE);
    let (mut most_swing, mut deviations, mut mean_error) = (0f64, 0f64, 0f64);
    for pixel in region.iter() {
        let values: Vec<f64> = frames.iter().map(|frame| light(frame, pixel)).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let [low, high] = values.iter().fold([f64::INFINITY, 0.], |[low, high], &v| {
            [low.min(v), high.max(v)]
        });
        let deviation =
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt();
        most_swing = most_swing.max((high - low) / mean);
        deviations += deviation / mean;
        let point = on_wall(EYE, pixel);
        mean_error += (mean / truth.at(point.x, point.y) - 1.).powi(2);
    }
    let pixels = region.len() as f64;
    let (mean_deviation, rms) = (deviations / pixels, (mean_error / pixels).sqrt());
    let probes = Truth::on_plane(emitter, WALL_Z + PROBE_GAP);
    let (_, parallax) = parallax(&truth, &probes, &region, EYE);
    eprintln!(
        "over {STILL_FRAMES} still frames a pixel's light moves by at most {most_swing:.4} of its \
         mean, deviates by {mean_deviation:.5} of it on average, and the mean errs by {rms:.4} rms \
         (the lattice's parallax: {parallax:.4})"
    );
    assert!(
        most_swing <= MOST_SWING && mean_deviation <= MEAN_DEVIATION && rms <= parallax,
        "swing {most_swing}, deviation {mean_deviation}, error {rms}"
    );
}

#[test]
fn a_fissured_floor_lights_a_wall_steadily_in_a_pan_and_a_cut() {
    steady_in_a_pan_and_a_cut(Emitter::Fissures);
}

#[test]
fn a_fissured_floor_lights_a_still_wall_without_boiling() {
    still_without_boiling(Emitter::Fissures, false);
}

#[test]
fn a_narrow_strip_lights_a_wall_steadily_in_a_pan_and_a_cut() {
    steady_in_a_pan_and_a_cut(Emitter::Strip);
}

#[test]
fn a_narrow_strip_lights_a_still_wall_without_boiling() {
    still_without_boiling(Emitter::Strip, false);
}

/// Refreshing a reflection cube can spuriously accelerate diffuse GI as
/// though a lamp switched, amplifying individual hits on the strip.
#[test]
fn a_still_wall_stays_steady_as_live_reflections_refresh() {
    still_without_boiling(Emitter::Strip, true);
}

/// A pulsing lamp inside the grid reaches neither the strip nor the wall.
/// A global edit may wake the probes, but it cannot alter the wall's light.
/// Measure adjacent strips separately so equal and opposite flashes count.
#[test]
fn a_lamp_out_of_reach_does_not_make_a_still_wall_flash() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, wall) = rig(&gpu, DynamicGiQuality::High, Emitter::Strip);
    let mut lamp = sgl_3d::Light {
        position: Vec3::new(0., 2., 1.),
        range: 1.,
        ..Default::default()
    };
    let id = rig.scene.add_light(&gpu.device, &gpu.queue, lamp).unwrap();
    settle(&mut rig);
    let region = compared(&rig, wall, EYE);
    let strips = |image: Image| {
        let mut sums = [0.; 4];
        for pixel in region.iter() {
            sums[(pixel[0] * 4 / LENS.size[0]) as usize] += light(&image, pixel);
        }
        sums
    };
    let mut previous = strips(rig.read(DiagnosticTarget::Composite));
    let reference = previous;
    assert!(
        reference.iter().all(|&v| v > 0.),
        "unlit wall {reference:?}"
    );
    let mut peak = 0f64;
    let mut squares = [0.; 4];
    // A patch can drift over seconds while strip averages barely change.
    // Track every visible wall pixel across multiple cycles of the remote
    // light. Its range reaches no receiver, so the same steady-wall limit
    // as the constant scene applies, even though GI keeps waking up.
    const FRAMES: u32 = 4 * STILL_FRAMES;
    let mut ranges = vec![(f64::INFINITY, 0f64, 0f64); region.len()];
    for frame in 0..FRAMES {
        if frame % 16 == 0 {
            lamp.intensity = if frame % 32 == 0 { 0. } else { 10. };
            rig.scene.set_light(&gpu.queue, id, lamp).unwrap();
        }
        rig.render(SETTLE + frame);
        let image = rig.read(DiagnosticTarget::Composite);
        for (pixel, (lo, hi, sum)) in region.iter().zip(&mut ranges) {
            let v = light(&image, pixel);
            *lo = lo.min(v);
            *hi = hi.max(v);
            *sum += v;
        }
        let current = strips(image);
        for i in 0..4 {
            let jump = (current[i] - previous[i]) / reference[i];
            squares[i] += jump * jump;
            peak = peak.max(jump.abs());
        }
        previous = current;
    }
    let swing = ranges
        .into_iter()
        .map(|(lo, hi, sum)| (hi - lo) * f64::from(FRAMES) / sum.max(f64::EPSILON))
        .fold(0., f64::max);
    eprintln!("largest wall pixel excursion {swing:.5}");
    assert!(swing <= MOST_SWING, "wall pixel excursion {swing}");
    // The same temporal limits as the steady wall in scenario_lighting.
    let rms = (squares.into_iter().fold(0., f64::max) / f64::from(FRAMES)).sqrt();
    eprintln!("peak {peak:.5}, rms {rms:.5}");
    assert!(peak <= 0.05 && rms <= 0.01, "peak {peak}, rms {rms}");
}

/// A carried object receives indirect light without appearing in probe
/// rays. Its cell is clear of the floor and wall. With the object held
/// still, only sampling error can change the light on its face.
#[test]
fn a_moving_receiver_held_still_in_open_space_does_not_flash() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, _) = rig(&gpu, DynamicGiQuality::High, Emitter::Fissures);
    let panel = slab(
        Vec3::new(0., EYE.y, 1.),
        Vec3::new(0.6, 0.6, 0.1),
        WALL_ALBEDO,
    );
    let model = rig
        .scene
        .add_asset(&gpu.device, &gpu.queue, panel)
        .unwrap()
        .model;
    rig.scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState {
                capture_visible: false,
                ..InstanceState::new(model)
            },
            Mobility::Moving,
        )
        .unwrap();
    settle(&mut rig);
    let mut lo = f64::INFINITY;
    let mut hi = 0f64;
    for frame in SETTLE..SETTLE + 4 * STILL_FRAMES {
        rig.render(frame);
        let image = rig.read(DiagnosticTarget::Composite);
        let value = light(&image, LENS.size.map(|s| s / 2));
        lo = lo.min(value);
        hi = hi.max(value);
    }
    assert!(
        lo > 0. && hi - lo <= MOST_SWING * lo,
        "stationary panel {lo}..{hi}"
    );
}

/// #1090. Same view, different paths to it. Only rays that see the small
/// panel behind the camera can light the wall. Lambert's polygon integral
/// fixes the absolute signal, so two black or equally biased runs cannot
/// pass just because their images agree.
#[test]
#[ignore = "long: four scrolling volumes, three paths and a moving shutter, about 30s"]
fn long_a_distant_panel_keeps_its_light_as_cascades_scroll_and_stop() {
    let Some(gpu) = gpu() else { return };
    rolling_panel(&gpu, false);
}

#[test]
#[ignore = "long: the same three paths using hardware ray queries where supported, about 30s"]
fn long_a_distant_panel_keeps_its_light_with_hardware_ray_queries() {
    let Some(gpu) = scenario::rig::ray_gpu() else {
        return;
    };
    if gpu
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        rolling_panel(&gpu, true);
    } else {
        eprintln!("unsupported: hardware ray queries");
    }
}

fn rolling_panel(gpu: &Gpu, hardware: bool) {
    const START: Vec3 = Vec3::new(34.605, 1.605, -38.514);
    const STOP: Vec3 = Vec3::new(35.248, 1.605, -27.673);
    const PANEL: [Vec3; 4] = [
        Vec3::new(37.5, 1., -40.833),
        Vec3::new(39.167, 1., -40.833),
        Vec3::new(39.167, 2.75, -40.833),
        Vec3::new(37.5, 2.75, -40.833),
    ];
    const SOURCE: [f32; 3] = [4.2, 3.864, 3.024];
    const POINTS: [Vec3; 3] = [
        Vec3::new(36.6, 0.5, -22.5),
        Vec3::new(35.5, 1.2, -22.5),
        Vec3::new(34.5, 2.3, -22.5),
    ];
    const LENS: View = View {
        size: [128, 96],
        fov_y: 1.2,
        near: 0.05,
    };
    let expected =
        POINTS.map(|p| form_factor(p.as_dvec3(), DVec3::NEG_Z, &PANEL.map(|v| v.as_dvec3())));
    let volumes = |eye| {
        let following = |xz, y| {
            let spacing = Vec3::new(xz, y, xz);
            DynamicGiVolume {
                origin: eye - spacing * Vec3::new(9.5, 3.5, 9.5),
                spacing,
                probes: [20, 8, 20],
            }
        };
        [
            following(0.4, 0.4),
            following(0.9, 0.7),
            following(1.5, 1.15),
            DynamicGiVolume {
                origin: Vec3::new(25., -3., -45.),
                spacing: Vec3::new(2., 1.5, 2.),
                probes: [11, 7, 15],
            },
        ]
    };
    let mut stops = Vec::new();
    for (start, walk) in [
        (START, true),
        (START, false),
        (START + Vec3::splat(0.17), true),
    ] {
        let mut rig = Rig::new(gpu, LENS, Antialiasing::Off, 0.);
        let view = &mut rig.views[0];
        view.settings.dynamic_gi = DynamicGiQuality::High;
        view.settings.hardware_ray_tracing = hardware;
        // The shifted walk also measures the allocation and blend work.
        // Keep both matching-lattice histories on the normal trace path.
        let observe = start != START && !hardware;
        view.settings.diagnostics.dynamic_gi = observe;
        view.input.hemisphere_light = HemisphereLight {
            sky_color: [0.; 3],
            ground_color: [0.; 3],
            intensity: 0.,
        };
        place(
            &mut rig,
            slab(
                Vec3::new(36., 2., -22.4),
                Vec3::new(14., 8., 0.2),
                WALL_ALBEDO,
            ),
        );
        place(
            &mut rig,
            quad(
                PANEL,
                [[0.; 2]; 4],
                Material {
                    emissive: SOURCE,
                    ..stone([0.; 3])
                },
                Vec::new(),
            ),
        );
        // Move a persistent blocker. Recreating a static slab would
        // exercise a global reset and hide stale local visibility.
        let shutter = if walk {
            None
        } else {
            let asset = slab(Vec3::new(38., 1.8, -40.5), Vec3::new(5., 6., 0.1), [0.; 3]);
            let model = rig
                .scene
                .add_asset(&gpu.device, &gpu.queue, asset)
                .unwrap()
                .model;
            let mut open = InstanceState::new(model);
            open.pose = sgl_3d::glam::Mat4::from_translation(10. * Vec3::X);
            let id = rig
                .scene
                .add_instance(&gpu.device, &gpu.queue, open, Mobility::Moving)
                .unwrap();
            Some((id, open))
        };
        let mut frame = 0;
        let mut advance = |rig: &mut Rig, eye: Vec3, count: u32| {
            let pose = Pose {
                position: eye,
                yaw: std::f32::consts::PI,
            };
            rig.look(pose);
            rig.scene
                .set_dynamic_gi_volumes(&gpu.device, &volumes(eye))
                .unwrap();
            for _ in 0..count {
                rig.render(frame);
                frame += 1;
            }
            let image = rig.read(DiagnosticTarget::Composite);
            let camera = LENS.camera(pose);
            std::array::from_fn::<_, 3, _>(|i| {
                let (p, _) = LENS.project(&camera, POINTS[i]).unwrap();
                // Interpolate at the projected world point. Nearest-pixel
                // sampling would quantize a moving camera into visible steps.
                let q = p - 0.5;
                let [x, y] = q.floor().as_uvec2().to_array();
                let d = q - q.floor();
                let row = |y| {
                    let pixel = |x| Vec3::from_array(image.at([x, y])[..3].try_into().unwrap());
                    pixel(x).lerp(pixel(x + 1), d.x)
                };
                let rgb = row(y).lerp(row(y + 1), d.y);
                let scale = Vec3::from_array(SOURCE) * Vec3::from_array(WALL_ALBEDO);
                f64::from((rgb / scale).element_sum()) / (3. * expected[i])
            })
        };
        let mut last = advance(&mut rig, start, if walk { 480 } else { 1 });
        assert_eq!(
            rig.renderer
                .ray_tracing_in_effect(&rig.views[0].settings, &rig.scene),
            hardware
        );
        let mut peak = 0f64;
        let mut drift = 0f64;
        let mut error = 0f64;
        let mut arrived = [0.; 3];
        let mut work = [0_u64; 4];
        if observe {
            // Discard warm-up reports before measuring the approach.
            let _ = rig.renderer.take_dynamic_gi_reports(&gpu.device);
        }
        for tick in 1..=490 {
            let eye = if walk && tick < 125 {
                start.lerp(STOP, tick as f32 / 125.)
            } else {
                STOP
            };
            let now = advance(&mut rig, eye, 1);
            if observe && tick <= 125 {
                for report in rig.renderer.take_dynamic_gi_reports(&gpu.device) {
                    work[0] += u64::from(report.blended_requests);
                    work[1] += u64::from(report.rays);
                    work[2] += u64::from(report.fixed_rays);
                    work[3] += u64::from(report.traced_probes);
                }
            }
            if tick == 125 {
                arrived = now;
            }
            if walk || tick > 365 {
                for i in 0..3 {
                    peak = peak.max((now[i] - last[i]).abs());
                    error = error.max((now[i] - 1.).abs());
                    if tick >= 125 {
                        drift = drift.max((now[i] - arrived[i]).abs());
                    }
                }
            }
            last = now;
        }
        stops.push(last);
        if observe {
            eprintln!(
                "approach per frame [ray requests, light rays, fixed rays, probe blends] {:?}",
                work.map(|n| n as f64 / 125.)
            );
        }
        eprintln!(
            "panel {start} walk={walk} arrival {arrived:?}, stop {last:?}, largest step {peak:.3}, drift {drift:.3}, error {error:.3}"
        );
        // With 2 m between coarse probes and 18 m to the source, one
        // whole spacing in depth changes the inverse-square signal by
        // less than 30%. An approach must not lose the light, or settle
        // again by even half that much once the camera stops.
        assert!(error < 0.3 && peak < MOST_MOTION && drift < 0.15);
        if walk {
            for tick in 1..=125 {
                let back = advance(&mut rig, STOP.lerp(start, tick as f32 / 125.), 1);
                assert!(
                    back.iter().all(|v| (v - 1.).abs() < 0.3),
                    "return frame {tick}: {back:?}"
                );
            }
        } else {
            let (id, open) = shutter.unwrap();
            rig.scene
                .set_instance(&gpu.queue, id, InstanceState::new(open.model))
                .unwrap();
            let blocked = advance(&mut rig, STOP, 365);
            rig.scene.set_instance(&gpu.queue, id, open).unwrap();
            let reopened = advance(&mut rig, STOP, 365);
            assert!(
                blocked.iter().all(|v| *v < 0.05) && reopened.iter().all(|v| (v - 1.).abs() < 0.3),
                "shutter closed {blocked:?}, reopened {reopened:?}"
            );
        }
    }
    for pair in stops.windows(2) {
        for (a, b) in pair[0].iter().zip(pair[1]) {
            assert!(
                (a - b).abs() < 0.15,
                "different histories at rest: {stops:?}"
            );
        }
    }
}

/// #1088. A cold stack fills from the eye outward. A broad source behind
/// the camera lights a near pillar and the back wall, partly screened by a
/// black hanging baffle. Both patches have constant, nonzero form factors.
/// In either patch a late classification change must not replay startup.
#[test]
fn a_cold_stack_fills_a_shadowed_wall_without_a_late_step() {
    let Some(gpu) = gpu() else { return };
    let lens = View {
        size: [96, 64],
        fov_y: 1.,
        near: 0.05,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    rig.views[0].settings.dynamic_gi = DynamicGiQuality::High;
    rig.views[0].settings.diagnostics.dynamic_gi = true;
    rig.views[0].input.hemisphere_light = HemisphereLight {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
    };
    let volumes = [0.4, 0.9, 1.5].map(|spacing| DynamicGiVolume {
        origin: -Vec3::new(9.5, 3.5, 9.5) * spacing,
        spacing: Vec3::splat(spacing),
        probes: [20, 8, 20],
    });
    rig.scene
        .set_dynamic_gi_volumes(&gpu.device, &volumes)
        .unwrap();
    place(
        &mut rig,
        slab(
            Vec3::new(0., 0., -12.1),
            Vec3::new(16., 10., 0.2),
            WALL_ALBEDO,
        ),
    );
    place(
        &mut rig,
        slab(
            Vec3::new(-1., 0., -2.1),
            Vec3::new(0.8, 3., 0.2),
            WALL_ALBEDO,
        ),
    );
    place(
        &mut rig,
        slab(Vec3::new(0., 2.6, -9.), Vec3::new(16., 4., 0.2), [0.; 3]),
    );
    let corners = [(-8., -6.), (-8., 6.), (8., 6.), (8., -6.)].map(|(x, y)| Vec3::new(x, y, 2.));
    place(
        &mut rig,
        quad(
            corners,
            [[0.; 2]; 4],
            Material {
                emissive: [1.; 3],
                ..stone([0.; 3])
            },
            Vec::new(),
        ),
    );
    let mut history = Vec::new();
    for frame in 0..480 {
        rig.render(frame);
        let image = rig.read(DiagnosticTarget::Composite);
        let patch = |x| -> f32 {
            (30..34)
                .flat_map(|y| (x..x + 4).map(move |x| [x, y]))
                .map(|p| image.value(p))
                .sum::<f32>()
                / 16.
        };
        let mut fixed = [0; 3];
        for report in rig.renderer.take_dynamic_gi_reports(&gpu.device) {
            fixed[report.cascade as usize] = report.fixed_rays;
        }
        history.push(([patch(17), patch(58)], fixed));
    }
    for (i, name) in ["near", "far"].into_iter().enumerate() {
        let settled = history[420..].iter().map(|h| h.0[i]).sum::<f32>() / 60.;
        let (step, frame) = (128..history.len())
            .map(|f| ((history[f].0[i] - history[f - 1].0[i]).abs(), f))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let (level, fixed) = history[frame];
        eprintln!(
            "{name} settled {settled}, peak {step} at {frame}: {level:?}, fixed rays {fixed:?}"
        );
        // The same five-percent peak criterion used for steady walls.
        assert!(
            settled > 0.001 && step < 0.05 * settled,
            "{name} jumped at {frame}: {step} of {settled}"
        );
    }
}

/// A square as wide as twice its distance has comparable proposal
/// densities at its centre. Dropping either branch, or adding the full
/// emission twice, disagrees with the polygon integral. Then veto just
/// its GI contribution while keeping its geometry registered.
#[test]
fn overlapping_area_and_sphere_samples_count_a_panel_once() {
    let Some(gpu) = gpu() else { return };
    panel_integral(&gpu, false);
}

#[test]
fn overlapping_area_and_sphere_samples_count_a_panel_once_in_a_mixed_blas() {
    let Some(gpu) = scenario::rig::ray_gpu() else {
        return;
    };
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("unsupported: hardware ray queries");
        return;
    }
    panel_integral(&gpu, true);
}

fn panel_integral(gpu: &Gpu, hardware: bool) {
    let mut rig = Rig::new(
        gpu,
        View {
            size: [48, 48],
            fov_y: 0.5,
            near: 0.05,
        },
        Antialiasing::Off,
        0.,
    );
    rig.look(Pose::at(Vec3::ZERO));
    rig.views[0].settings.dynamic_gi = DynamicGiQuality::High;
    rig.views[0].settings.hardware_ray_tracing = hardware;
    rig.views[0].input.hemisphere_light = HemisphereLight {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
    };
    let point = Vec3::new(0., 0., -2.);
    rig.scene
        .set_dynamic_gi_volumes(
            &gpu.device,
            &[DynamicGiVolume {
                origin: point - Vec3::splat(0.35),
                spacing: Vec3::splat(0.1),
                probes: [8; 3],
            }],
        )
        .unwrap();
    place(
        &mut rig,
        slab(Vec3::new(0., 0., -2.1), Vec3::new(4., 4., 0.2), WALL_ALBEDO),
    );
    let corners = [(-3., -3.), (-3., 3.), (3., 3.), (3., -3.)].map(|(x, y)| Vec3::new(x, y, 1.));
    let mut emitter = quad(
        corners,
        [[0.; 2]; 4],
        Material {
            emissive: EMISSIVE,
            ..stone([0.; 3])
        },
        Vec::new(),
    );
    // The panel is mesh 1 but hardware geometry 0. Its glass cover
    // transmits GI rays and must never take the panel's emitter identity.
    let mut cover = emitter.meshes[0].clone();
    cover.material = 1;
    for vertex in &mut cover.vertices {
        vertex.position[2] -= 0.25;
    }
    emitter.materials.push(Material {
        transmission: 1.,
        ..stone([0.; 3])
    });
    emitter.meshes.insert(0, cover);
    let panel = place(&mut rig, emitter);
    let expected = form_factor(point.as_dvec3(), DVec3::Z, &corners.map(|v| v.as_dvec3()));
    let sample = |rig: &mut Rig, from| {
        for frame in from..from + 160 {
            rig.render(frame);
        }
        let image = rig.read(DiagnosticTarget::Composite);
        (22..26)
            .flat_map(|y| (22..26).map(move |x| [x, y]))
            .map(|pixel| light(&image, pixel))
            .sum::<f64>()
            / 16.
    };
    let lit = sample(&mut rig, 0);
    if hardware {
        assert_eq!(rig.renderer.ray_tracing_stats().hardware, 2);
    }
    rig.scene
        .set_instance_material_override(
            &gpu.queue,
            panel,
            Some(sgl_3d::MaterialOverride {
                emits_into_gi: false,
                ..Default::default()
            }),
        )
        .unwrap();
    let dark = sample(&mut rig, 160);
    eprintln!("panel expected {expected}, lit {lit}, excluded {dark}");
    assert!((lit / expected - 1.).abs() < 0.1 && dark < 0.01 * expected);

    // The excluded panel still blocks the left half of a mirrored copy
    // twice as far away. A directed ray hitting the nearer instance must
    // contribute nothing, even when its mesh and primitive indices match.
    let mut copy = InstanceState::new(rig.scene.instance(panel).unwrap().model);
    copy.pose =
        Mat4::from_translation(Vec3::new(6., 0., 2.)) * Mat4::from_scale(Vec3::new(-2., 2., 2.));
    let moving = rig
        .scene
        .add_instance(&gpu.device, &gpu.queue, copy, Mobility::Moving)
        .unwrap();
    rig.scene
        .set_instance_material_override(
            &gpu.queue,
            moving,
            Some(sgl_3d::MaterialOverride {
                emissive: EMISSIVE,
                ..Default::default()
            }),
        )
        .unwrap();
    // The override doubles the radiance of the visible half, x = 6..12.
    let visible = [(6., -6.), (6., 6.), (12., 6.), (12., -6.)].map(|(x, y)| DVec3::new(x, y, 4.));
    let expected = 2. * form_factor(point.as_dvec3(), DVec3::Z, &visible);
    let partial = sample(&mut rig, 320);
    assert!(
        (partial / expected - 1.).abs() < 0.1,
        "partial panel {partial}, expected {expected}"
    );
}
