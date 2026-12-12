use super::*;
use sgl_3d::diagnostics::{self, DiagnosticTarget as Target};

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub frame: u32,
    pub rgb: Vec3,
    pub exposure: f32,
    pub mirror_red: f32,
    pub least_visibility: f32,
    pub receiver_mean: f32,
    /// Red relative to the unobstructed panel at each interior wall point.
    pub wall_mean: f32,
    pub wall_deviation: f32,
    /// Normalized red in three strips above the box's entire shadow.
    pub upper_wall: Vec3,
    /// The corresponding lower strips, minus the visible panel fraction.
    pub lower_error: Vec3,
    pub outside: usize,
    pub surfaces: usize,
}

pub fn instrument(settings: &mut Settings) {
    settings.diagnostics.capture_source_id = true;
}

impl Stage<'_> {
    async fn bytes(&self, target: Target, stride: u32) -> Vec<u8> {
        let texture = self
            .view
            .diagnostic_target(target)
            .unwrap_or_else(|| panic!("missing {target:?}"));
        diagnostics::read_async(self.device, self.queue, texture.texture(), stride).await
    }

    pub async fn measure(&self, frame: u32) -> Result<Sample, String> {
        let rgb = self.bytes(Target::Composite, 8).await;
        let ids = self.bytes(Target::SourceId, 8).await;
        let depths = self.bytes(Target::Depth, 4).await;
        let ao = if self.settings.ambient_occlusion != AmbientOcclusionQuality::Off {
            Some(self.bytes(Target::AmbientOcclusion, 4).await)
        } else {
            None
        };
        let exposure = if self.input.exposure.automatic.is_some() {
            f32::from_le_bytes(self.bytes(Target::Exposure, 4).await.try_into().unwrap())
        } else {
            self.input.exposure.stops.exp2()
        };
        let camera = self.input.camera;
        let project = camera.projection * camera.view;
        let inverse = project.inverse();
        let width = self.output.texture().width() as usize;
        let height = self.output.texture().height() as usize;
        let size = sgl_3d::glam::Vec2::new(width as f32, height as f32);
        let sign = sgl_3d::glam::Vec2::new(1., -1.);
        let focus = (project.project_point3(self.point).truncate() * sign + 1.) * size * 0.5;
        let mirror = self.mirror.map(diagnostics::source_id);
        let receiver = diagnostics::source_id(self.receiver);
        let mut sum = Vec3::ZERO;
        let mut count = 0;
        let mut outside = 0;
        let mut surfaces = 0;
        let mut least_visibility = 1f32;
        let mut mirror_red = 0.;
        let mut mirror_count = 0;
        let mut receiver_total = 0.;
        let mut receiver_pixels = 0;
        let mut wall_samples = 0.;
        let mut wall_light = 0.;
        let mut residual = 0.;
        let mut squares = 0.;
        let mut upper = Vec3::ZERO;
        let mut upper_counts = Vec3::ZERO;
        let mut lower = Vec3::ZERO;
        let mut lower_counts = Vec3::ZERO;
        let blocker = self
            .prop
            .filter(|_| (OPEN..CLOSE).contains(&frame))
            .map(|id| self.scene.instance(id).unwrap().pose.w_axis.truncate());
        let word = |source: &[u8], offset| {
            u32::from_le_bytes(source[offset..offset + 4].try_into().unwrap())
        };
        for (index, texel) in rgb.chunks_exact(8).enumerate() {
            let color = Vec3::new(
                diagnostics::half(texel),
                diagnostics::half(&texel[2..]),
                diagnostics::half(&texel[4..]),
            );
            if !color.is_finite() || color.min_element() < 0. {
                return Err(format!(
                    "{:?} frame {frame} texel {index} invalid linear RGB {color:?}",
                    self.route
                ));
            }
            let depth = f32::from_bits(word(&depths, index * 4));
            if depth == 0. {
                continue;
            }
            let xy = sgl_3d::glam::Vec2::new((index % width) as f32, (index / width) as f32) + 0.5;
            let world = inverse.project_point3(((xy * 2. / size - 1.) * sign).extend(depth));
            surfaces += 1;
            outside += usize::from(self.scene.dynamic_gi_coverage(world).is_none());
            let id = word(&ids, index * 8);
            if Some(id) == mirror {
                mirror_red += color.x;
                mirror_count += 1;
            }
            if id == receiver {
                // This entire wall faces the new emitter. A neutral tile
                // away from the centre exposes an unseeded patch of probes.
                if self.route == Route::Streaming
                    && ((frame == 0 && color.x <= color.z)
                        || (frame == CLOSE && color.z <= color.x))
                {
                    return Err(format!(
                        "Streaming frame {frame} unlit wall at {world:?}: {color:?}"
                    ));
                }
                // Keep half a metre clear of contact occlusion at the edges.
                if matches!(self.route, Route::Door | Route::Demolition)
                    && world.y.abs() < 1.
                    && world.z.abs() < 1.5
                {
                    let value = f64::from(color.x) / open_wall_red(world);
                    // From y >= 0 even a ray to the panel bottom (y = -1)
                    // reaches the far side of the box by y = -0.44. Its
                    // top is at -0.7. A moving shadow cannot explain
                    // changes here. Keep strips separate to catch patches.
                    let strip = usize::from(world.z >= -0.5) + usize::from(world.z >= 0.5);
                    if world.y >= 0. {
                        upper[strip] += value as f32;
                        upper_counts[strip] += 1.;
                    }
                    // Measure response everywhere. For spatial variation
                    // subtract the physical shadow as well as panel falloff.
                    let error = value - blocker.map_or(1., |center| visible_share(world, center));
                    if world.y < 0. {
                        lower[strip] += error as f32;
                        lower_counts[strip] += 1.;
                    }
                    wall_samples += 1.;
                    wall_light += value;
                    residual += error;
                    squares += error * error;
                }
                receiver_total += color.y;
                receiver_pixels += 1;
                if (xy - focus).abs().max_element() <= height as f32 / 32. {
                    count += 1;
                    sum += color;
                }
            }
            if let Some(ao) = &ao {
                let visibility = diagnostics::ambient_visibility(word(ao, index * 4))[0];
                least_visibility = least_visibility.min(visibility);
            }
        }
        if count == 0
            || (matches!(self.route, Route::Door | Route::Demolition)
                && upper_counts.min(lower_counts).min_element() == 0.)
            || !exposure.is_finite()
            || exposure <= 0.
            || self.scene.dynamic_gi_coverage(self.point).is_none()
        {
            return Err(format!(
                "{:?} frame {frame} receiver {:?} at {focus:?}, {count} pixels, exposure {exposure}, coverage {:?}",
                self.route,
                self.point,
                self.scene.dynamic_gi_coverage(self.point)
            ));
        }
        let n = f64::max(wall_samples, 1.);
        Ok(Sample {
            wall_mean: (wall_light / n) as f32,
            upper_wall: upper / upper_counts.max(Vec3::ONE),
            lower_error: lower / lower_counts.max(Vec3::ONE),
            wall_deviation: (squares / n - (residual / n).powi(2)).max(0.).sqrt() as f32,
            frame,
            rgb: sum / count as f32,
            exposure,
            mirror_red: mirror_red / mirror_count.max(1) as f32,
            least_visibility,
            outside,
            surfaces,
            receiver_mean: receiver_total / receiver_pixels as f32,
        })
    }
}

// Fraction of direct panel irradiance visible around the moving box.
// Clip each segment to its x slab, then intersect the remaining segment
// with y and z. Parallel surfaces give a cos²/r² weight proportional to
// 1/r⁴. Each midpoint represents a 12.5 cm by 20 cm patch of the panel.
fn visible_share(point: Vec3, center: Vec3) -> f64 {
    let lo = (center - PROP_SIZE * 0.5).as_dvec3();
    let hi = (center + PROP_SIZE * 0.5).as_dvec3();
    let p = point.as_dvec3();
    let near = (p.x - hi.x) / 5.;
    let far = (p.x - lo.x) / 5.;
    if p.y + (-1. - p.y) * far > hi.y {
        return 1.;
    }
    let mut total = 0.;
    let mut visible = 0.;
    for i in 0..16 {
        let dy = (i as f64 + 0.5) / 8. - 1. - p.y;
        for j in 0..16 {
            let dz = (j as f64 + 0.5) / 5. - 1.6 - p.z;
            let weight = 1. / (25. + dy * dy + dz * dz).powi(2);
            total += weight;
            let mut enter = near;
            let mut exit = far;
            for (origin, delta, min, max) in [(p.y, dy, lo.y, hi.y), (p.z, dz, lo.z, hi.z)] {
                if delta == 0. {
                    if origin < min || origin > max {
                        exit = -1.;
                    }
                } else {
                    let a = (min - origin) / delta;
                    let b = (max - origin) / delta;
                    enter = enter.max(a.min(b));
                    exit = exit.min(a.max(b));
                }
            }
            if enter > exit {
                visible += weight;
            }
        }
    }
    visible / total
}

// Differential surface to parallel rectangle form factor. Integrate
// cos(theta)^2 / (pi r^2) over the panel by inclusion-exclusion, so
// natural falloff toward corners doesn't count as uneven lighting.
fn open_wall_red(point: Vec3) -> f64 {
    let corner = |y: f64, z: f64| {
        let a = (25. + y * y).sqrt();
        let b = (25. + z * z).sqrt();
        y / a * (z / a).atan() + z / b * (y / b).atan()
    };
    let y = f64::from(point.y);
    let z = f64::from(point.z);
    let integral = corner(1. - y, 1.6 - z) - corner(-1. - y, 1.6 - z) - corner(1. - y, -1.6 - z)
        + corner(-1. - y, -1.6 - z);
    f64::from(LIGHT[0] * ALBEDO) * integral / std::f64::consts::TAU
}

// Offline cosine-weighted ray trace. Uniform area on a disk projects to
// the Lambertian distribution on the hemisphere. The emitter and receiver
// are parallel. Black surroundings absorb every other path in the open room.
pub fn reference(slide: f64) -> Vec3 {
    panel_radiance(1., Some(slide))
}

// The upper storey has a square emitter. With the floor removed this
// counts the direct path only, before any extra bounces from walls.
pub fn open_storey() -> Vec3 {
    panel_radiance(1.6, None)
}

fn panel_radiance(half_height: f64, slide: Option<f64>) -> Vec3 {
    let mut hit = 0;
    let mut rays = 0;
    for row in 0..256 {
        for col in 0..256 {
            let y = (row as f64 + 0.5) / 128. - 1.;
            let z = (col as f64 + 0.5) / 128. - 1.;
            let length = 1. - y * y - z * z;
            if length <= 0. {
                continue;
            }
            rays += 1;
            let dx = length.sqrt();
            let at_light = 5. / dx;
            if (at_light * y).abs() > half_height || (at_light * z).abs() > 1.6 {
                continue;
            }
            // Trace through the full thickness of the sliding slab.
            if let Some(slide) = slide {
                let near = z * 2.44 / dx + slide;
                let far = z * 2.56 / dx + slide;
                if near.min(far) <= 2.1 && near.max(far) >= -2.1 {
                    continue;
                }
            }
            hit += 1;
        }
    }
    Vec3::from_array(LIGHT) * (ALBEDO * hit as f32 / rays as f32)
}

// After the opening transient, while the box moves across the room.
const MOVING_BOX: std::ops::Range<u32> = 72..144;

pub fn checkpoint(route: Route, frame: u32) -> bool {
    if route == Route::Demolition && MOVING_BOX.contains(&frame) {
        return true;
    }
    matches!(
        frame,
        0 | 1
            | 2
            | 47
            | 48..=54
            | 64
            | 70
            | 96
            | 128
            | 136
            | 143
            | 159
            | 160..=166
            | 168
            | 176
            | 208
            | 240
            | 255
            | 271
    )
}

pub fn validate(route: Route, samples: &[Sample]) -> Result<(), String> {
    let at = |frame| {
        samples
            .iter()
            .find(|s| s.frame == frame)
            .copied()
            .expect("script checkpoint")
    };
    let before = at(OPEN - 1);
    let lit = at(143);
    let after = at(FRAMES - 1);
    let fail = |why: &str| {
        Err(format!(
            "{route:?} {why}: before {before:?}, lit {lit:?}, final {after:?}"
        ))
    };
    match route {
        Route::Door | Route::Demolition => {
            let truth = reference(4.2);
            let ratio = lit.rgb / truth;
            // A full stop of error changes exposure by a factor of two.
            // Neither loss of a channel nor a doubled contribution is OK.
            if ratio.min_element() <= 0.5 || ratio.max_element() >= 2. {
                return fail(&format!("open room outside one stop of {truth:?}"));
            }
            // Allow 100 ms at 60 Hz after the aperture fully opens or
            // closes. The moving door takes 16 frames to open.
            let opened = if route == Route::Door { 64 } else { OPEN };
            let early = at(opened + 6);
            if at(opened).wall_mean <= 0. || early.wall_mean < 0.9 * lit.wall_mean {
                return fail(&format!("slow response to opening at {early:?}"));
            }
            if route == Route::Demolition {
                // Spatial spread within a frame misses a whole patch
                // flashing. Measure consecutive frames in each strip.
                let mut squares = Vec3::ZERO;
                let mut previous = at(MOVING_BOX.start);
                for frame in MOVING_BOX.skip(1) {
                    let current = at(frame);
                    let delta = current.upper_wall - previous.upper_wall;
                    let shadow = current.lower_error - previous.lower_error;
                    if delta.abs().max_element() > 0.05 || shadow.abs().max_element() > 0.1 {
                        return fail(&format!(
                            "wall flash at frame {frame}: upper {delta:?}, lower error {shadow:?}"
                        ));
                    }
                    squares += delta * delta;
                    previous = current;
                }
                let rms = (squares.max_element() / (MOVING_BOX.len() - 1) as f32).sqrt();
                if rms > 0.01 {
                    return fail(&format!("upper wall flicker RMS {rms}"));
                }
            }
            // Normalise against the panel's spatial falloff. Even if
            // the centre looks correct, a dark patch raises the spread.
            for s in samples
                .iter()
                .filter(|s| (opened + 6..=143).contains(&s.frame))
            {
                if s.wall_deviation > 0.2 * s.wall_mean {
                    return fail(&format!("uneven open wall at {s:?}"));
                }
            }
            if before.rgb.max_element() > truth.x * 0.01 || after.rgb.max_element() > truth.x * 0.01
            {
                return fail("light through closed divider");
            }
            for s in samples.iter().filter(|s| s.frame >= CLOSE + 6) {
                if s.wall_mean > lit.wall_mean * 0.1 || s.rgb.x > lit.rgb.x * 0.1 {
                    return fail(&format!("slow response to closing at {s:?}"));
                }
            }
            for sample in samples.iter().filter(|s| (128..=143).contains(&s.frame)) {
                if (sample.rgb.x - lit.rgb.x).abs() > lit.rgb.x * 0.1 {
                    return fail(&format!("unstable open room at {sample:?}"));
                }
            }
        }
        Route::Floors => {
            let limit = open_storey().x * 0.01;
            if let Some(bad) = samples.iter().find(|s| s.rgb.max_element() > limit) {
                return fail(&format!("light leaked through a solid storey at {bad:?}"));
            }
        }
        Route::Tunnel => {
            if after.rgb.y <= 2. * before.rgb.y
                || after.exposure >= before.exposure
                || after.mirror_red <= 0.
            {
                return fail("sunlight or adaptation lost at tunnel exit");
            }
        }
        Route::Streaming => {
            // After the teleport all coloured light comes from blue.
            for sample in samples {
                if sample.rgb.min_element() <= 0.
                    || (sample.frame >= CLOSE && sample.rgb.x > sample.rgb.z)
                {
                    return fail(&format!("blackout or stale red lighting at {sample:?}"));
                }
            }
            if at(0).rgb.x <= 2. * at(0).rgb.z
                || before.rgb.x <= 2. * before.rgb.z
                || at(CLOSE).rgb.z <= 2. * at(CLOSE).rgb.x
                || after.rgb.z <= 2. * after.rgb.x
                || after.receiver_mean <= 0.
            {
                return fail("wrong chunk colour after teleport");
            }
            for sample in samples
                .iter()
                .filter(|s| s.frame >= OPEN && s.frame < CLOSE)
            {
                if sample.rgb.x < before.rgb.x * 0.5 {
                    return fail(&format!("scroll dropout at {sample:?}"));
                }
            }
        }
    }
    if route != Route::Tunnel && samples.iter().any(|s| s.outside > 0) {
        return fail("visible geometry outside the installed grid");
    }
    if !samples
        .iter()
        .any(|s| s.surfaces > 0 && s.least_visibility < 1.)
    {
        return fail("no contact occlusion in a scene with corners");
    }
    Ok(())
}
