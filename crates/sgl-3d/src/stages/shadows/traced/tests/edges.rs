//! Where a settled ray-traced shadow lies at full resolution: the trace
//! runs at half the render size, one ray a light a 2×2 block, so a thin or
//! diagonal shadow keeps its full-resolution shape only where each block's
//! history holds every pixel of it (#939, the register's S-37). Each case
//! is a thin diagonal strip of shadow, the sun's in slot 0 and a point
//! light's in slot 1, against the strip the geometry casts.
use super::*;

/// The height of the plate that casts the strips, in metres: above every
/// camera here, behind it, so that no camera draws it and nothing covers
/// its shadows on the floor.
const PLATE_HEIGHT: f64 = 12.;

/// The plate: centred at `centre` (at `PLATE_HEIGHT`), its long side
/// `half_length` metres to each side of it along `angle` radians about +Y
/// from +X, `half_width` across.
#[derive(Clone, Copy)]
struct Plate {
    centre: DVec3,
    half_length: f64,
    half_width: f64,
    angle: f64,
}

impl Plate {
    /// The plate's instance pose, a 1 cm slab.
    fn pose(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::new(
                2. * self.half_length as f32,
                0.01,
                2. * self.half_width as f32,
            ),
            Quat::from_rotation_y(self.angle as f32),
            self.centre.as_vec3(),
        )
    }

    /// Whether the ray from floor point `floor` toward `light` meets the
    /// plate, taken at its height.
    fn shadows(self, floor: DVec3, light: Toward) -> bool {
        let at = match light {
            Toward::Direction(to_light) => {
                floor + to_light * ((PLATE_HEIGHT - floor.y) / to_light.y)
            }
            Toward::Point(position) => {
                floor + (position - floor) * ((PLATE_HEIGHT - floor.y) / (position.y - floor.y))
            }
        };
        let offset = at - self.centre;
        let (sin, cos) = self.angle.sin_cos();
        // Quat::from_rotation_y turns +X to (cos, 0, -sin) and +Z to (sin,
        // 0, cos).
        let along = offset.x * cos - offset.z * sin;
        let across = offset.x * sin + offset.z * cos;
        along.abs() < self.half_length && across.abs() < self.half_width
    }
}

/// Where a light's rays go from a floor point: along a direction, or to a
/// point.
#[derive(Clone, Copy)]
enum Toward {
    Direction(DVec3),
    Point(DVec3),
}

/// The subsamples a side of a pixel the analytic coverage takes.
const SUBSAMPLES: u32 = 8;

/// The analytic share of each pixel of `size` under `camera` (unjittered)
/// that `plate` shadows from `light` on the floor (height 0), from an 8×8
/// grid of points over the pixel, by rows; none where a point's view ray
/// does not cross the floor's plane.
fn coverage(camera: &Camera, size: [u32; 2], plate: Plate, light: Toward) -> Vec<Option<f64>> {
    let inverse = (camera.projection.as_dmat4() * camera.view.as_dmat4()).inverse();
    let [width, height] = size.map(f64::from);
    let floor_point = |x: f64, y: f64| {
        let ndc = [x / width * 2. - 1., 1. - y / height * 2.];
        let [a, b] = [0.25, 0.75].map(|z| {
            let h: DVec4 = inverse * DVec4::new(ndc[0], ndc[1], z, 1.);
            h.truncate() / h.w
        });
        (a.y != b.y).then(|| a + (b - a) * (a.y / (a.y - b.y)))
    };
    (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
        .map(|[x, y]| {
            let mut shadowed = 0;
            for i in 0..SUBSAMPLES {
                for j in 0..SUBSAMPLES {
                    let point = floor_point(
                        f64::from(x) + (f64::from(i) + 0.5) / f64::from(SUBSAMPLES),
                        f64::from(y) + (f64::from(j) + 0.5) / f64::from(SUBSAMPLES),
                    )?;
                    shadowed += u32::from(plate.shadows(point, light));
                }
            }
            Some(f64::from(shadowed) / f64::from(SUBSAMPLES * SUBSAMPLES))
        })
        .collect()
}

/// How a slot's settled strip lies against the analytic one, over the rows
/// of the strip's middle: per row, the darkness `1 − mask` summed across a
/// window about the analytic strip, and its centroid, the darkness-weighted
/// mean column, each against the analytic coverage's.
struct Strip {
    rows: usize,
    /// The rows' centroid errors, in pixels: their mean, signed; their root
    /// mean square about that mean; and the largest distance of one from
    /// that mean.
    offset: f64,
    spread: f64,
    worst: f64,
    /// The least of the rows' summed darkness over the analytic sum, as a
    /// share of the median row's: near 0 where a row of the strip broke
    /// away, a dash's gap.
    weakest_row: f64,
}

/// The pixels about the analytic strip a row's sums take, each side.
const WINDOW: i64 = 10;
/// The rows at each end of the strip's middle left out, where its shadow
/// fades over the texels about its end.
const END: u32 = 6;

fn strip(observed: &Observed, slot: usize, analytic: &[Option<f64>]) -> Strip {
    let [width, height] = observed.size;
    let at = |x: u32, y: u32| analytic[(y * width + x) as usize];
    // The denoiser's reach of the frame's edges, whose texels its filters
    // and neighbourhood repeat.
    let margin = i64::from(2 * DENOISER_REACH);
    let mut rows = Vec::new();
    for y in 0..height {
        if i64::from(y) < margin || i64::from(y) >= i64::from(height) - margin {
            continue;
        }
        let covered: Vec<u32> = (0..width)
            .filter(|&x| at(x, y).is_some_and(|share| share > 0.))
            .collect();
        let (Some(&first), Some(&last)) = (covered.first(), covered.last()) else {
            continue;
        };
        let (from, to) = (i64::from(first) - WINDOW, i64::from(last) + WINDOW);
        if from < margin || to >= i64::from(width) - margin {
            continue;
        }
        // Darkness and its first moment, analytic and observed.
        let mut sums = [[0.; 2]; 2];
        let whole = (from as u32..=to as u32).all(|x| {
            let Some(share) = at(x, y) else {
                return false;
            };
            let dark = 1. - f64::from(observed.mask(slot, [x, y])) / 255.;
            let centre = f64::from(x) + 0.5;
            sums[0][0] += share;
            sums[0][1] += share * centre;
            sums[1][0] += dark;
            sums[1][1] += dark * centre;
            true
        });
        if whole {
            rows.push((y, sums));
        }
    }
    // The strip's middle: the rows within a fifth of the median row's
    // analytic darkness, less `END` at each end.
    let mut analytic_sums: Vec<f64> = rows.iter().map(|(_, sums)| sums[0][0]).collect();
    analytic_sums.sort_by(f64::total_cmp);
    let median = analytic_sums[analytic_sums.len() / 2];
    rows.retain(|(_, sums)| (sums[0][0] - median).abs() < 0.2 * median);
    let first = rows.first().map_or(0, |(y, _)| *y);
    let last = rows.last().map_or(0, |(y, _)| *y);
    rows.retain(|(y, _)| *y >= first + END && *y + END <= last);
    let errors: Vec<f64> = rows
        .iter()
        .map(|(_, [analytic, observed])| {
            observed[1] / observed[0].max(1e-9) - analytic[1] / analytic[0]
        })
        .collect();
    let mut ratios: Vec<f64> = rows
        .iter()
        .map(|(_, [analytic, observed])| observed[0] / analytic[0])
        .collect();
    ratios.sort_by(f64::total_cmp);
    let count = errors.len() as f64;
    let offset = errors.iter().sum::<f64>() / count;
    Strip {
        rows: rows.len(),
        offset,
        spread: (errors.iter().map(|e| (e - offset).powi(2)).sum::<f64>() / count).sqrt(),
        worst: errors
            .iter()
            .fold(0., |most, e| (e - offset).abs().max(most)),
        weakest_row: ratios[0] / ratios[ratios.len() / 2],
    }
}

// Plausible defects: every frame's rays from the same pixel of each 2×2
// block, so a thin diagonal shadow is sampled at half resolution, its
// edges stair-stepping in 2-pixel blocks and a strip thinner than a block
// breaking into dashes where the pixels it samples miss it (#939); the
// blocks' pixels turned but not all of them; history that the turn makes
// the denoiser reject; and the upsample placing each texel at its block's
// even pixel when the texel holds the block's mean, which moves the image
// half a pixel down and to the right, and this strip's rows 0.79 of a
// pixel; and a denoiser whose history or moments do not follow a motion of
// a fraction of a texel a frame, which leaves the strip behind a pan
// (#1015). The oracle is the geometry: the strip a plate casts on the floor
// from the sun and a point light, both hard, each pixel's analytic share
// of it from 8×8 points of the pixel, in f64. Once settled, each row of
// the strip's middle carries its shadow (no row's darkness under half the
// median row's, each as a share of its analytic darkness: a gap holds
// next to none) where the geometry puts it, its centroid within what
// sampling every pixel's centre would leave: a root mean square of the
// error about its mean under 1/√12 ≈ 0.29 of a pixel (a uniform error
// over a pixel's width), and none half a pixel from that mean. The
// denoiser's clamp keeps a strip this thin fainter than the geometry
// (S-20) and changes how faint along it, so darkness is compared row
// against row, not against the geometry's own. Four views: a perspective
// camera looking down at 66°, still and panning a fifth of a pixel a frame
// across the strip each way, and an orthographic one looking straight
// down. Still, the mean error is under 0.15 of a pixel, below what a
// misplaced texel grid moves it, and no pixel's mask moves by a quarter of
// a step (64) in the next frame, where a texel whose history the turn made
// the denoiser reject would take most of its single ray (S-18) and swing
// by most of a step across an edge. Panning, each pan's mean error is under 0.2 of a
// pixel, and its lag, half the difference between the two pans' means of
// a light, which the still view's offset does not enter, under 0.1: where
// the denoiser's moments stood still under a motion of less than half a
// texel a frame (S-38), the strip lagged each pan by 0.7 to 1.1 pixels, a
// lag of about a pixel.
#[test]
fn a_thin_diagonal_shadow_settles_on_its_full_resolution_edge() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    // The sun's strip falls about the origin, the point light's about
    // (-1.7, 0, 0.9), about 1.3 and 1.9 pixels wide, 60° from the rows.
    let direction = Vec3::new(0.1, -1., -0.05);
    let plate = Plate {
        centre: DVec3::new(-1.2, PLATE_HEIGHT, 0.6),
        half_length: 2.5,
        half_width: 0.045,
        angle: 1.05,
    };
    let point = Light {
        position: Vec3::new(0., 40., 0.),
        shape: LightShape::Point { radius: 0. },
        intensity: 4000.,
        range: 100.,
        casts_shadow: true,
        ..Light::default()
    };
    let sun = DirectionalLight {
        direction,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let looking = |eye: Vec3, target: Vec3, up: Vec3, projection: Mat4| Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, target, up),
        projection,
        eye,
    };
    let perspective = crate::perspective(0.9, 1., 0.1);
    // A fifth of a pixel of the floor at the view's centre, 9.85 m away.
    let pan = 0.2 * 2. * 9.85 * (0.45f32).tan() / size[0] as f32;
    let eye = Vec3::new(0., 9., 4.);
    type View = Box<dyn Fn(u32) -> Camera>;
    // The camera moving `pan` a frame along +X times `sign`.
    let panning = move |sign: f32| -> View {
        Box::new(move |frame| {
            let across = Vec3::X * (sign * pan * frame as f32);
            looking(eye + across, across, Vec3::Y, perspective)
        })
    };
    let views: [(&str, bool, View); 4] = [
        (
            "perspective, still",
            true,
            Box::new(move |_| looking(eye, Vec3::ZERO, Vec3::Y, perspective)),
        ),
        ("perspective, panning to +X", false, panning(1.)),
        ("perspective, panning to -X", false, panning(-1.)),
        (
            "orthographic, still",
            true,
            Box::new(move |_| {
                let over = Vec3::new(-0.8, 0., 0.4);
                let projection = super::history::orthographic(4., 0.1, 100.);
                looking(over + Vec3::Y * 9., over, Vec3::NEG_Z, projection)
            }),
        ),
    ];
    let settings = settings(true);
    let mut measures = Vec::new();
    // Each panning view's mean error of each light, by the light's name.
    let mut pans: Vec<(&str, f64)> = Vec::new();
    for (label, still, camera) in &views {
        let (mut scene, ids) = scene(gpu, 8., &[], &[point]);
        let cube = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model;
        let plate_state = InstanceState {
            pose: plate.pose(),
            ..InstanceState::new(cube)
        };
        scene
            .add_instance(&device, &queue, plate_state, Mobility::Static)
            .unwrap();
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        const FRAMES: u32 = 40;
        for frame in 0..FRAMES - 1 {
            let mut input = input(camera(frame), Some(sun));
            input.camera_cut = frame == 0;
            advance(gpu, &mut renderer, &mut scene, &input, &settings);
        }
        let last = camera(FRAMES - 1);
        let observed = render(
            gpu,
            &mut renderer,
            &mut scene,
            &input(last, Some(sun)),
            &settings,
        );
        // Still, the frame after: how far a pixel's mask moves in a frame.
        let next = still.then(|| {
            render(
                gpu,
                &mut renderer,
                &mut scene,
                &input(last, Some(sun)),
                &settings,
            )
        });
        let lights = [
            (
                SHADOW_MASK_DIRECTIONAL,
                Toward::Direction(-direction.as_dvec3().normalize()),
                "sun",
            ),
            (
                ids[0].index() as u32,
                Toward::Point(point.position.as_dvec3()),
                "point light",
            ),
        ];
        for (key, light, name) in lights {
            let slot = observed.slot(key);
            let strip = strip(&observed, slot, &coverage(&last, size, plate, light));
            let moved = next.as_ref().map_or(0, |next| {
                (0..size[1])
                    .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
                    .map(|pixel| observed.mask(slot, pixel).abs_diff(next.mask(slot, pixel)))
                    .max()
                    .unwrap_or(0)
            });
            if !still {
                pans.push((name, strip.offset));
            }
            let settled = strip.rows > 30
                && strip.spread < 0.29
                && strip.weakest_row > 0.5
                && strip.worst < 0.5
                && if *still {
                    strip.offset.abs() < 0.15 && moved < 64
                } else {
                    strip.offset.abs() < 0.2
                };
            measures.push((
                settled,
                format!(
                    "{label}, {name} in slot {slot}: over {} rows the centroid is {:.3} px off on average, {:.3} about that root mean square and {:.3} at worst; the weakest row holds {:.2} of the median's darkness; a pixel moves by up to {moved} in the next frame",
                    strip.rows, strip.offset, strip.spread, strip.worst, strip.weakest_row
                ),
            ));
        }
    }
    // Half the difference between the two pans' mean errors of a light.
    for name in ["sun", "point light"] {
        let [plus, minus] = [0, 1].map(|pan| {
            pans.iter()
                .filter(|(held, _)| *held == name)
                .nth(pan)
                .map(|(_, offset)| *offset)
                .expect("each pan measures each light")
        });
        let lag = (plus - minus) / 2.;
        measures.push((
            lag.abs() < 0.1,
            format!("panning, the {name}'s strip lags the motion by {lag:.3} px"),
        ));
    }
    assert!(
        measures.iter().all(|(settled, _)| *settled),
        "{measures:#?}"
    );
}

// Same thin diagonal shadow strip under TAA raster jitter: stationary and
// slowly panning ±0.2 px/frame must preserve #939's full-resolution shape
// and #1015's <0.1 px pan tracking lag.
#[test]
fn a_thin_diagonal_shadow_tracks_still_and_panning_under_taa_jitter() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let direction = Vec3::new(0.1, -1., -0.05);
    let plate = Plate {
        centre: DVec3::new(-1.2, PLATE_HEIGHT, 0.6),
        half_length: 2.5,
        half_width: 0.045,
        angle: 1.05,
    };
    let sun = DirectionalLight {
        direction,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let looking = |eye: Vec3, target: Vec3, up: Vec3, projection: Mat4| Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, target, up),
        projection,
        eye,
    };
    let perspective = crate::perspective(0.9, 1., 0.1);
    let pan = 0.2 * 2. * 9.85 * (0.45f32).tan() / size[0] as f32;
    let eye = Vec3::new(0., 9., 4.);
    type View = Box<dyn Fn(u32) -> Camera>;
    let panning = move |sign: f32| -> View {
        Box::new(move |frame| {
            let across = Vec3::X * (sign * pan * frame as f32);
            looking(eye + across, across, Vec3::Y, perspective)
        })
    };
    let views: [(&str, bool, View); 3] = [
        (
            "TAA perspective, still",
            true,
            Box::new(move |_| looking(eye, Vec3::ZERO, Vec3::Y, perspective)),
        ),
        ("TAA perspective, panning +0.2px/frame", false, panning(1.)),
        ("TAA perspective, panning -0.2px/frame", false, panning(-1.)),
    ];
    let mut settings = settings(true);
    settings.antialiasing = settings::Antialiasing::Taa;
    let mut pan_offsets = Vec::new();
    for (label, still, camera) in &views {
        let (mut scene, _) = scene(gpu, 8., &[], &[]);
        let cube = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model;
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: plate.pose(),
                    ..InstanceState::new(cube)
                },
                Mobility::Static,
            )
            .unwrap();
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        const FRAMES: u32 = 40;
        for frame in 0..FRAMES - 1 {
            let mut input = input(camera(frame), Some(sun));
            input.camera_cut = frame == 0;
            advance(gpu, &mut renderer, &mut scene, &input, &settings);
        }
        let last = camera(FRAMES - 1);
        let observed = render(
            gpu,
            &mut renderer,
            &mut scene,
            &input(last, Some(sun)),
            &settings,
        );
        let slot = observed.slot(SHADOW_MASK_DIRECTIONAL);
        let strip = strip(
            &observed,
            slot,
            &coverage(
                &last,
                size,
                plate,
                Toward::Direction(-direction.as_dvec3().normalize()),
            ),
        );
        eprintln!(
            "{label}: rows={}, offset={:+.3}px, spread={:.3}px, worst={:.3}px, weakest={:.2}",
            strip.rows, strip.offset, strip.spread, strip.worst, strip.weakest_row
        );
        assert!(
            strip.rows > 30 && strip.spread < 0.29 && strip.weakest_row > 0.5 && strip.worst < 0.5,
            "{label}: strip quality degraded"
        );
        if *still {
            assert!(
                strip.offset.abs() < 0.15,
                "{label}: offset {:.3}",
                strip.offset
            );
        } else {
            assert!(
                strip.offset.abs() < 0.2,
                "{label}: offset {:.3}",
                strip.offset
            );
            pan_offsets.push(strip.offset);
        }
    }
    let lag = (pan_offsets[0] - pan_offsets[1]) / 2.;
    eprintln!("TAA panning lag: {lag:+.3} px");
    assert!(lag.abs() < 0.1, "TAA panning lag too large: {lag:+.3} px");
}

// Guards D-155 / S-38 across slow (0.1 px/frame) and moderate (0.4 px/frame)
// sub-pixel pan speeds: Jimenez's 5-tap hardware-bilinear Catmull-Rom moments
// fetch must keep lag below 0.12 px at both speeds where plain bilinear leads
// by > 0.25 px and nearest-texel lags by ~1 px.
#[test]
fn subpixel_moments_fetch_tracks_diagonal_strip_across_pan_speeds() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [96, 96];
    let direction = Vec3::new(0.1, -1., -0.05);
    let plate = Plate {
        centre: DVec3::new(-1.2, PLATE_HEIGHT, 0.6),
        half_length: 2.5,
        half_width: 0.045,
        angle: 1.05,
    };
    let sun = DirectionalLight {
        direction,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let perspective = crate::perspective(0.9, 1., 0.1);
    let eye = Vec3::new(0., 9., 4.);
    let pixel_world = 2. * 9.85 * (0.45f32).tan() / size[0] as f32;
    let settings = settings(true);

    for speed_px in [0.1f32, 0.4] {
        let mut offsets = [0.0f64; 2];
        for (dir_idx, sign) in [1.0f32, -1.0].into_iter().enumerate() {
            let (mut scene, _) = scene(gpu, 8., &[], &[]);
            let cube = scene
                .add_asset(&device, &queue, test_support::cube())
                .unwrap()
                .model;
            scene
                .add_instance(
                    &device,
                    &queue,
                    InstanceState {
                        pose: plate.pose(),
                        ..InstanceState::new(cube)
                    },
                    Mobility::Static,
                )
                .unwrap();
            let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
            const FRAMES: u32 = 32;
            let cam = |frame: u32| {
                let across = Vec3::X
                    * (sign * speed_px * pixel_world * (frame as f32 - (FRAMES / 2) as f32));
                Camera {
                    view: glam::camera::rh::view::look_at_mat4(eye + across, across, Vec3::Y),
                    projection: perspective,
                    eye: eye + across,
                }
            };
            for frame in 0..FRAMES - 1 {
                let mut inp = input(cam(frame), Some(sun));
                inp.camera_cut = frame == 0;
                advance(gpu, &mut renderer, &mut scene, &inp, &settings);
            }
            let last = cam(FRAMES - 1);
            let observed = render(
                gpu,
                &mut renderer,
                &mut scene,
                &input(last, Some(sun)),
                &settings,
            );
            let slot = observed.slot(SHADOW_MASK_DIRECTIONAL);
            let s = strip(
                &observed,
                slot,
                &coverage(
                    &last,
                    size,
                    plate,
                    Toward::Direction(-direction.as_dvec3().normalize()),
                ),
            );
            assert!(
                s.rows > 20 && s.spread < 0.30 && s.weakest_row > 0.5,
                "speed={speed_px} sign={sign}: strip degraded (rows={}, spread={:.3}, weakest={:.2})",
                s.rows,
                s.spread,
                s.weakest_row
            );
            offsets[dir_idx] = s.offset;
        }
        let lag = (offsets[0] - offsets[1]) / 2.;
        eprintln!(
            "pan speed {speed_px:.2} px/f: +X={:+.3} px, -X={:+.3} px, lag={lag:+.3} px",
            offsets[0], offsets[1]
        );
        assert!(
            lag.abs() < 0.12,
            "pan speed {speed_px:.2} px/f lag too large: {lag:+.3} px"
        );
    }
}
