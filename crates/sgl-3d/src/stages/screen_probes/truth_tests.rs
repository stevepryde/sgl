//! The screen probes' light at their least rays, a ray a probe a frame,
//! against a room whose light is known: a diffusing panel under eight
//! coloured lamps that cast shadows, before a black wall, with nothing else
//! that reflects. The wall's light is then one bounce, which `truth`
//! integrates over the panel in f64 from each lamp's closed form; the frames
//! are the renderer's own.
use super::tests::{render, settings};
use crate::renderer::test_frame::TestRenderer;
use crate::{
    Backdrop, Camera, DynamicGiVolume, FrameInput, HemisphereLight, InstanceState, Light,
    LightShape, Mobility, Scene, test_support,
};
use glam::{DMat3, DVec3, Mat4, Vec3};
use std::f64::consts::PI;

/// The render size (`tests::render`'s) and the camera's vertical field of
/// view in radians.
const SIZE: usize = 512;
const FOV: f64 = 1.;
/// A tile's side in pixels at that size.
const TILE: usize = 16;
/// Where the camera stands.
const EYE: DVec3 = DVec3::new(0., 1.9, 0.6);
/// The wall's face: the plane z = `WALL`, facing +Z.
const WALL: f64 = -3.75;
/// The panel's top: the plane y = 0 over these x and z, of this base colour,
/// a dielectric of F0 0.04.
const PANEL: [[f64; 2]; 2] = [[-5., 5.], [-3.5, -0.5]];
const ALBEDO: f64 = 0.8;
/// A black box on the panel, which shadows it and hides it from the wall:
/// its centre and half its sides.
const BLOCK: [[f64; 3]; 2] = [[0.8, 0.35, -2.2], [0.3, 0.35, 0.3]];
/// The lamps' range.
const RANGE: f64 = 10.;
/// The lamps, at a ceiling's height over the panel: where each stands, its
/// colour and its candela.
const LAMPS: [([f64; 3], [f64; 3], f64); 8] = [
    ([-3.6, 2.4, -1.4], [1., 0.1, 0.1], 100.),
    ([-2.5, 3., -2.6], [0.1, 1., 0.1], 187.5),
    ([-1.4, 2.2, -1.2], [0.1, 0.1, 1.], 250.),
    ([-0.4, 2.7, -2.9], [1., 1., 1.], 50.),
    ([0.6, 3.2, -1.5], [1., 1., 0.1], 137.5),
    ([1.7, 2.3, -2.4], [0.1, 1., 1.], 37.5),
    ([2.6, 2.9, -1.], [1., 0.1, 1.], 162.5),
    ([3.7, 2.5, -2.7], [1., 0.5, 0.1], 75.),
];
/// The wall's part the tests measure: above the box's shadow on the view
/// and within the volume's whole share, and as far aside as the panel.
const REGION_Y: [f64; 2] = [0.75, 3.25];
const REGION_X: f64 = 5.;

/// Whether the segment from `from` to `to` passes through the box.
fn blocked(from: [f64; 3], to: [f64; 3]) -> bool {
    let (mut near, mut far) = (0f64, 1f64);
    for axis in 0..3 {
        let (start, along) = (from[axis] - BLOCK[0][axis], to[axis] - from[axis]);
        let half = BLOCK[1][axis];
        if along.abs() < 1e-12 {
            if start.abs() > half {
                return false;
            }
            continue;
        }
        let (a, b) = ((-half - start) / along, (half - start) / along);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    near < far
}

/// A cell of the panel's quadrature: its centre's x and z, and for each
/// lamp the unit direction toward it and the radiance the cell would
/// diffuse of it were its diffuse coupling whole.
struct Cell {
    at: [f64; 2],
    lamps: [([f64; 3], [f64; 3]); 8],
}

/// The side of a cell: a tenth of a metre, under an eighth of the way to
/// the nearest point the tests measure.
const CELL: f64 = 0.1;

/// The panel in cells. A lamp's radiance at a cell is its candela over the
/// squared distance, windowed to nothing at its range (`Light`'s falloff),
/// times the cosine and the panel's base colour over PI, over the share of
/// the cell the lamp sees past the box (four points of it).
fn cells() -> Vec<Cell> {
    let count = PANEL.map(|[least, most]| ((most - least) / CELL).round() as usize);
    let mut cells = Vec::with_capacity(count[0] * count[1]);
    for index in 0..count[0] * count[1] {
        let at = [
            PANEL[0][0] + ((index % count[0]) as f64 + 0.5) * CELL,
            PANEL[1][0] + ((index / count[0]) as f64 + 0.5) * CELL,
        ];
        let lamps = LAMPS.map(|(position, color, intensity)| {
            let to = [position[0] - at[0], position[1], position[2] - at[1]];
            let distance = to.iter().map(|part| part * part).sum::<f64>().sqrt();
            let toward = to.map(|part| part / distance);
            let seen = [[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]]
                .iter()
                .filter(|within| {
                    let point = [at[0] + within[0] * CELL, 0., at[1] + within[1] * CELL];
                    !blocked(point, position)
                })
                .count() as f64
                / 4.;
            let window = (1. - (distance / RANGE).powi(4)).clamp(0., 1.).powi(2);
            let radiance =
                intensity * window / (distance * distance) * toward[1] * ALBEDO / PI * seen;
            (toward, color.map(|channel| channel * radiance))
        });
        cells.push(Cell { at, lamps });
    }
    cells
}

/// The wall's light at `point` of its face: its irradiance over PI from
/// the panel, each cell's radiance toward the point by the two cosines over
/// the squared distance, where the box does not stand between. A cell
/// diffuses each lamp's light by glTF 2.0's dielectric BRDF (Appendix B: the
/// Lambertian base under the specular layer's Fresnel at V.H), as a probe
/// ray's hit shades it (surface_ray.wgsl's probe_hit_light, which
/// `shading::probe_hit_light_tests` holds to this form).
fn light_at(cells: &[Cell], point: [f64; 3]) -> [f64; 3] {
    let mut sum = [0.; 3];
    for cell in cells {
        let to = [point[0] - cell.at[0], point[1], point[2] - cell.at[1]];
        let squared = to[0] * to[0] + to[1] * to[1] + to[2] * to[2];
        let distance = squared.sqrt();
        let view = [to[0] / distance, to[1] / distance, to[2] / distance];
        // The cosines at the panel, which faces +Y, and at the wall, +Z.
        let (leaving, arriving) = (view[1], -view[2]);
        if leaving <= 0. || arriving <= 0. || blocked([cell.at[0], 0., cell.at[1]], point) {
            continue;
        }
        let geometry = leaving * arriving / squared * (CELL * CELL) / PI;
        for (toward, radiance) in &cell.lamps {
            let half = [
                view[0] + toward[0],
                view[1] + toward[1],
                view[2] + toward[2],
            ];
            let length = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
            let vh = ((view[0] * half[0] + view[1] * half[1] + view[2] * half[2]) / length)
                .clamp(0., 1.);
            let coupled = (1. - (0.04 + 0.96 * (1. - vh).powi(5))) * geometry;
            for channel in 0..3 {
                sum[channel] += radiance[channel] * coupled;
            }
        }
    }
    sum
}

/// Where the centre of pixel `pixel` sees the wall's face from a camera
/// turned `yaw` radians about +Y.
fn wall_point(pixel: [f64; 2], yaw: f64) -> DVec3 {
    let reach = (FOV / 2.).tan();
    let ray = DMat3::from_rotation_y(yaw)
        * DVec3::new(
            ((pixel[0] + 0.5) / SIZE as f64 * 2. - 1.) * reach,
            (1. - (pixel[1] + 0.5) / SIZE as f64 * 2.) * reach,
            -1.,
        );
    EYE + ray * ((WALL - EYE.z) / ray.z)
}

/// The pixels between the truth's nodes, a side: the wall's light is
/// integrated at every eighth pixel's centre each way and read between them
/// bilinearly, its features being the panel's and the box's, metres across.
const NODE: usize = 8;

/// The wall's light in truth at each pixel of the view turned `yaw` whose
/// point of the wall lies in the measured region, and `None` at the others.
fn truth(yaw: f64) -> Vec<Option<DVec3>> {
    let side = SIZE / NODE;
    let cells = cells();
    let nodes: Vec<Option<DVec3>> = std::thread::scope(|scope| {
        let cells = &cells;
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let rows: Vec<usize> = (0..side).collect();
        let workers: Vec<_> = rows
            .chunks(side.div_ceil(threads))
            .map(|rows| {
                let rows = rows.to_vec();
                scope.spawn(move || {
                    let mut lights = Vec::new();
                    for row in rows {
                        for column in 0..side {
                            let pixel = [column, row].map(|at| (at * NODE + NODE / 2) as f64);
                            let point = wall_point(pixel, yaw);
                            // A node's margin about the region, for the
                            // pixels at its edge.
                            let near = point.y > REGION_Y[0] - 0.25
                                && point.y < REGION_Y[1] + 0.25
                                && point.x.abs() < REGION_X + 0.5;
                            lights.push(
                                near.then(|| DVec3::from_array(light_at(cells, point.to_array()))),
                            );
                        }
                    }
                    lights
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect()
    });
    (0..SIZE * SIZE)
        .map(|at| {
            let pixel = [at % SIZE, at / SIZE];
            let point = wall_point(pixel.map(|at| at as f64), yaw);
            let inside = point.y >= REGION_Y[0]
                && point.y <= REGION_Y[1]
                && point.x.abs() <= REGION_X
                && pixel
                    .iter()
                    .all(|&at| (NODE / 2..SIZE - NODE / 2).contains(&at));
            if !inside {
                return None;
            }
            let [x, y] = pixel.map(|at| (at - NODE / 2) as f64 / NODE as f64);
            let [column, row] = [x, y].map(|at| (at.floor() as usize).min(side - 2));
            let [across, down] = [x - column as f64, y - row as f64];
            let node = |column: usize, row: usize| nodes[row * side + column];
            Some(
                (node(column, row)? * (1. - across) + node(column + 1, row)? * across)
                    * (1. - down)
                    + (node(column, row + 1)? * (1. - across)
                        + node(column + 1, row + 1)? * across)
                        * down,
            )
        })
        .collect()
}

/// The room, and its frames' input but for the camera.
fn room(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, FrameInput) {
    let mut scene = Scene::new(device, queue);
    let span = |[least, most]: [f64; 2]| ((least + most) / 2., most - least);
    let (panel_x, panel_width) = span(PANEL[0]);
    let (panel_z, panel_depth) = span(PANEL[1]);
    let [block, half] = BLOCK.map(DVec3::from_array);
    for (centre, size, base) in [
        (
            DVec3::new(panel_x, -0.05, panel_z),
            DVec3::new(panel_width, 0.1, panel_depth),
            ALBEDO,
        ),
        (
            DVec3::new(0., 2., WALL - 0.05),
            DVec3::new(24., 8., 0.1),
            0.,
        ),
        (block, half * 2., 0.),
    ] {
        let mut cube = test_support::cube();
        let base = base as f32;
        cube.materials[0].base = [base, base, base, 1.];
        cube.materials[0].metallic = 0.;
        cube.materials[0].roughness = 1.;
        let model = scene.add_asset(device, queue, cube).unwrap().model;
        scene
            .add_instance(
                device,
                queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(centre.as_vec3())
                        * Mat4::from_scale(size.as_vec3()),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
    }
    for (position, color, intensity) in LAMPS {
        scene
            .add_light(
                device,
                queue,
                Light {
                    position: DVec3::from_array(position).as_vec3(),
                    shape: LightShape::Point {
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    color: color.map(|channel| channel as f32),
                    intensity: intensity as f32,
                    range: RANGE as f32,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    // The volume holds the wall's measured part whole and none of the
    // panel, a step of its lattice below it: a ray's hit on the panel then
    // takes the lamps' light alone, and the wall's light is one bounce.
    scene
        .set_dynamic_gi_volumes(
            device,
            &[DynamicGiVolume {
                origin: Vec3::new(-5.5, 0.5, -4.),
                spacing: Vec3::splat(0.5),
                probes: [23, 7, 5],
            }],
        )
        .unwrap();
    let mut input = FrameInput::new(camera(0.));
    input.backdrop = Backdrop::Color([0.; 3]);
    input.hemisphere_light = HemisphereLight {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
    };
    (scene, input)
}

/// The camera at `EYE`, turned `yaw` radians about +Y from facing the wall.
fn camera(yaw: f64) -> Camera {
    Camera {
        view: Mat4::from_rotation_y(-yaw as f32) * Mat4::from_translation(-EYE.as_vec3()),
        projection: crate::perspective(FOV as f32, 1., 0.1),
        eye: EYE.as_vec3(),
    }
}

/// Rec. 709's luminance.
fn luminance(light: DVec3) -> f64 {
    light.dot(DVec3::new(0.2126, 0.7152, 0.0722))
}

/// The last frame's light at each pixel, and the frames each has
/// accumulated.
fn seen(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
) -> (Vec<DVec3>, Vec<u32>) {
    let probes = renderer.test_screen_probes();
    let light = probes
        .test_target(device, queue, "light")
        .chunks_exact(8)
        .map(|texel| {
            DVec3::from_array(std::array::from_fn(|channel| {
                f64::from(test_support::half(&texel[channel * 2..]))
            }))
        })
        .collect();
    // The frame count: the state's top six bits (common.wgsl's
    // screen_probe_pack_state).
    let counts = bytemuck::cast_slice::<u8, u32>(&probes.test_target(device, queue, "pixel state"))
        .iter()
        .map(|state| state >> 26)
        .collect();
    (light, counts)
}

/// Starts the room's frames at `rays` rays a probe a frame: a first frame,
/// then a cut under a budget of as many rays as the lattice has tiles,
/// `rays` times.
fn start(
    gpu: (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &mut FrameInput,
    rays: u32,
) {
    let settings = settings(false);
    render(gpu, renderer, scene, input, &settings);
    let probes = renderer.test_screen_probes();
    let tiles = probes.test_tiles();
    assert_eq!(probes.test_tile() as usize, TILE);
    probes.test_set_budget(tiles[0] * tiles[1] * rays);
    input.camera_cut = true;
    render(gpu, renderer, scene, input, &settings);
    input.camera_cut = false;
}

/// The rays the last frame traced, and its probes.
fn rays_and_probes(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
) -> [usize; 2] {
    let probes = renderer.test_screen_probes();
    let serial = probes.test_serial();
    let rays = probes.test_target(device, queue, "rays");
    let normals = probes.test_target(device, queue, "normals");
    [
        bytemuck::cast_slice::<u8, u32>(&rays)
            .chunks_exact(4)
            .filter(|ray| ray[2] == serial)
            .count(),
        normals
            .chunks_exact(8)
            .filter(|texel| test_support::half(&texel[6..]) > 0.)
            .count(),
    ]
}

/// The amplitude of the period `TILE` pixels in `ratio`, a block of `rows`
/// rows of `SIZE` pixels, along its rows and along its columns: each line's
/// Fourier amplitude at that period, in the root mean square over the
/// lines.
fn tile_amplitude(ratio: &[f64], rows: usize) -> [f64; 2] {
    let line = |length: usize, at: &dyn Fn(usize) -> f64| {
        let (mut real, mut imaginary) = (0., 0.);
        for index in 0..length {
            let phase = 2. * PI * index as f64 / TILE as f64;
            real += at(index) * phase.cos();
            imaginary -= at(index) * phase.sin();
        }
        (real * real + imaginary * imaginary) * 4. / (length * length) as f64
    };
    let along: f64 = (0..rows)
        .map(|row| line(SIZE, &|x| ratio[row * SIZE + x]))
        .sum::<f64>()
        / rows as f64;
    let down: f64 = (0..SIZE)
        .map(|x| line(rows, &|row| ratio[row * SIZE + x]))
        .sum::<f64>()
        / SIZE as f64;
    [along.sqrt(), down.sqrt()]
}

/// The wall's light after 64 frames at `rays` rays a probe a frame, against
/// the truth over the measured part.
struct Settled {
    /// The light's mean over the truth's.
    mean: f64,
    /// A pixel's luminance over its own truth's, less 1: its root mean
    /// square and its most.
    deviation: f64,
    most: f64,
    /// A chromaticity is each channel's share of the three. The most a
    /// channel's is off by, of the region's summed light, and of a pixel's
    /// in the root mean square and at most.
    region_chromaticity: f64,
    chromaticity: f64,
    most_chromaticity: f64,
    /// The amplitude of a tile's period in the ratio of the light to the
    /// truth, of its mean, along the rows and the columns.
    amplitude: [f64; 2],
}

fn settled(rays: u32) -> Option<Settled> {
    let (device, queue) = test_support::device()?;
    let gpu = (&device, &queue);
    let settings = settings(false);
    let (mut scene, mut input) = room(&device, &queue);
    let mut renderer = TestRenderer::for_test(&device, &queue, [SIZE as u32; 2], &settings);
    start(gpu, &mut renderer, &mut scene, &mut input, rays);
    for _ in 0..64 {
        render(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    let [traced, probes] = rays_and_probes(gpu, &mut renderer);
    assert!(
        probes > 1000
            && traced <= probes * rays as usize
            && traced > probes * rays as usize * 9 / 10,
        "{traced} rays of {probes} probes"
    );
    let (light, _) = seen(gpu, &mut renderer);
    let truth = truth(0.);
    let measured: Vec<(DVec3, DVec3)> = truth
        .iter()
        .zip(&light)
        .filter_map(|(truth, light)| Some((*light, (*truth)?)))
        .collect();
    let pixels = measured.len() as f64;
    assert!(measured.len() > 100_000, "{pixels} pixels");
    let (all, all_truth) = measured
        .iter()
        .fold((DVec3::ZERO, DVec3::ZERO), |(light, truth), pixel| {
            (light + pixel.0, truth + pixel.1)
        });
    let mean = luminance(all) / luminance(all_truth);
    let off = |(light, truth): &(DVec3, DVec3)| luminance(*light) / luminance(*truth) - 1.;
    let shares = |light: DVec3| light / light.element_sum();
    let hue =
        |(light, truth): &(DVec3, DVec3)| (shares(*light) - shares(*truth)).abs().max_element();
    // The region's whole rows, a count of whole tiles of them, less the
    // four columns at each side that lie outside the truth's nodes.
    let rows: Vec<usize> = (0..SIZE)
        .filter(|row| (4..SIZE - 4).all(|x| truth[row * SIZE + x].is_some()))
        .collect();
    let block = rows.len() / TILE * TILE;
    assert!(block >= 6 * TILE, "{} whole rows", rows.len());
    let ratio: Vec<f64> = rows[..block]
        .iter()
        .flat_map(|row| (0..SIZE).map(move |x| row * SIZE + x.clamp(4, SIZE - 5)))
        .map(|at| luminance(light[at]) / luminance(truth[at].unwrap()))
        .collect();
    let settled = Settled {
        mean,
        deviation: (measured.iter().map(|pixel| off(pixel).powi(2)).sum::<f64>() / pixels).sqrt(),
        most: measured
            .iter()
            .map(|pixel| off(pixel).abs())
            .fold(0., f64::max),
        region_chromaticity: (shares(all) - shares(all_truth)).abs().max_element(),
        chromaticity: (measured.iter().map(|pixel| hue(pixel).powi(2)).sum::<f64>() / pixels)
            .sqrt(),
        most_chromaticity: measured.iter().map(hue).fold(0., f64::max),
        amplitude: tile_amplitude(&ratio, block).map(|amplitude| amplitude / mean),
    };
    eprintln!(
        "{rays} rays a probe ({traced} rays, {probes} probes), 64 frames, {pixels} pixels: the \
         light's mean is {:.4} of the truth's; a pixel's luminance deviates by {:.4} (rms) and \
         {:.4} at most; chromaticity is off by {:.5} over the region, and a pixel's by {:.4} \
         (rms) and {:.4} at most; a tile's period holds {:.4?} of the mean along rows and \
         columns",
        settled.mean,
        settled.deviation,
        settled.most,
        settled.region_chromaticity,
        settled.chromaticity,
        settled.most_chromaticity,
        settled.amplitude
    );
    Some(settled)
}

// Plausible defects, each of which #1042 showed where a probe traces a few
// rays a frame: a hit draws its light uniformly, so a texel holds none of
// the light or N times one lamp's, in that lamp's colour; a texel's one ray
// stands as a blob a tile across; the order returns to a texel too late.
// The oracle is the room's one bounce (`truth`, f64). At the stage's least
// rays, three a probe a frame, which every render size's probes take
// (`screen_probes::tile`), after 64 frames over the wall's measured part:
// the light's mean is the truth's within 3%; a pixel's luminance deviates
// from its own truth by 3% in the root mean square and 10% at most; the
// region's chromaticity is the truth's within 0.02, and a pixel's in the
// root mean square; and the ratio of the light to the truth holds no more
// than 2% of its mean at a tile's period, along the rows or the columns. A
// pixel's chromaticity at most is not bounded so: a hit's one visibility
// ray gives it one lamp's colour (the only unbiased draw that returns no
// negative light), and eight saturated lamps leave single pixels 0.1 off.
#[test]
fn eight_lamps_bounce_light_is_the_rooms_at_the_least_rays() {
    let Some(settled) = settled(3) else {
        return;
    };
    assert!((settled.mean - 1.).abs() <= 0.03, "{}", settled.mean);
    assert!(settled.deviation <= 0.03, "{}", settled.deviation);
    assert!(settled.most <= 0.1, "{}", settled.most);
    assert!(settled.region_chromaticity <= 0.02);
    assert!(settled.chromaticity <= 0.02, "{}", settled.chromaticity);
    assert!(settled.amplitude.iter().all(|&amplitude| amplitude <= 0.02));
}

// As above at a ray a probe a frame, a third of the least the stage gives a
// probe, where a texel waits forty frames for its next ray and each frame's
// reprojection between the lattice's places moves what it holds: the
// light's mean stays the truth's within 3%, the region's chromaticity
// within 0.02, and a tile's period within 2% of the mean. A pixel's own
// deviation there is what the rays give it, about 5% in the root mean
// square, and is not bounded.
#[test]
fn eight_lamps_bounce_light_keeps_its_mean_at_a_ray_a_probe() {
    let Some(settled) = settled(1) else {
        return;
    };
    assert!((settled.mean - 1.).abs() <= 0.03, "{}", settled.mean);
    assert!(settled.region_chromaticity <= 0.02);
    assert!(settled.amplitude.iter().all(|&amplitude| amplitude <= 0.02));
}

/// The camera's turn a frame in `a_turning_camera_s_new_pixels_take_no_more_than_their_light`:
/// five tiles at the view's middle, whose pixels lie 256 / tan(`FOV` / 2)
/// pixels from the eye.
fn turn() -> f64 {
    (5. * TILE as f64 / (SIZE as f64 / 2. / (FOV / 2.).tan())).atan()
}

// Plausible defects: a probe that found no history gives its tile the mean
// of the one or four rays it traced (#1042: its pixels then read several
// times their light, or none, until their history averaged it away), takes
// nothing for the texels it has no ray for, or takes the volume's light at
// another place than its own. The oracle is the room's one bounce
// (`truth`). The camera, settled at a ray a probe, turns five tiles a frame
// for five frames along the wall; the pixels that then hold four frames of
// history or fewer, which the turn brought into view, read the truth
// within 5% in their mean, and none reads more than twice its own.
#[test]
fn a_turning_camera_s_new_pixels_take_no_more_than_their_light() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let settings = settings(false);
    let (mut scene, mut input) = room(&device, &queue);
    let mut renderer = TestRenderer::for_test(&device, &queue, [SIZE as u32; 2], &settings);
    const TURNS: u32 = 5;
    let first = -turn() * f64::from(TURNS) / 2.;
    input.camera = camera(first);
    start(gpu, &mut renderer, &mut scene, &mut input, 1);
    for _ in 0..64 {
        render(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    let mut yaw = first;
    for _ in 0..TURNS {
        yaw += turn();
        input.camera = camera(yaw);
        render(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    let (light, counts) = seen(gpu, &mut renderer);
    let truth = truth(yaw);
    let young: Vec<(DVec3, DVec3)> = (0..SIZE * SIZE)
        .filter(|&at| counts[at] <= 4)
        .filter_map(|at| Some((light[at], truth[at]?)))
        .collect();
    let settled = (0..SIZE * SIZE)
        .filter(|&at| counts[at] > 4 && truth[at].is_some())
        .count();
    assert!(
        young.len() > 40_000 && settled > 10_000,
        "{} new pixels, {settled} others",
        young.len()
    );
    let sum = |of: &dyn Fn(&(DVec3, DVec3)) -> f64| young.iter().map(of).sum::<f64>();
    let mean = sum(&|(light, _)| luminance(*light)) / sum(&|(_, truth)| luminance(*truth));
    let ratios = young
        .iter()
        .map(|(light, truth)| luminance(*light) / luminance(*truth));
    let most = ratios.clone().fold(0., f64::max);
    let least = ratios.fold(f64::MAX, f64::min);
    eprintln!(
        "after {TURNS} frames turning {:.4} rad a frame: {} pixels hold four frames or fewer; \
         their light's mean is {mean:.4} of the truth's, and a pixel's from {least:.3} to \
         {most:.3} of its own",
        turn(),
        young.len()
    );
    assert!((mean - 1.).abs() <= 0.05, "the new pixels' mean is {mean}");
    assert!(most <= 2., "a new pixel reads {most} of its light");
}
