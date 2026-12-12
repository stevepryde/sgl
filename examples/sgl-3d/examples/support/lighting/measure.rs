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
        Ok(Sample {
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

pub fn checkpoint(frame: u32) -> bool {
    matches!(
        frame,
        0 | 1
            | 2
            | 47
            | 64
            | 96
            | 128
            | 136
            | 143
            | 159
            | 160
            | 161
            | 162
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
            // Initial isolation and 90% recovery within the 112-frame
            // observation window (GI scheduling, moved-light response).
            if before.rgb.max_element() > truth.x * 0.01
                || after.rgb.max_element() > lit.rgb.x * 0.1
            {
                return fail("light through closed divider");
            }
            if at(96).rgb.x <= before.rgb.x || at(208).rgb.x >= lit.rgb.x {
                return fail("no response to an edit within 48 frames");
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
            // During startup only the neutral fill may be visible. Once
            // teleported, all non-neutral incident light comes from blue.
            for sample in samples {
                if sample.rgb.min_element() <= 0.
                    || (sample.frame >= CLOSE && sample.rgb.x > sample.rgb.z)
                {
                    return fail(&format!("blackout or stale red lighting at {sample:?}"));
                }
            }
            if before.rgb.x <= 2. * before.rgb.z
                || at(176).rgb.z <= 2. * at(176).rgb.x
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
