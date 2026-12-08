//! The one light a probe ray's hit draws (surface_ray.wgsl's
//! `probe_hit_light`), observed on the GPU through the production function
//! against each light's closed form in f64: the hit's light is every
//! light's, whichever one a draw takes, and no draw returns more than all
//! of them give together.
use super::lighting_model_tests::{dark_input, grid_wgsl, quiet_settings};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{ScreenSpaceReflections, Settings, WorldSpaceReflections};
use crate::{InstanceState, Light, LightShape, Mobility, Scene, test_support};
use glam::{DVec3, Mat4, Vec3};
use std::f64::consts::PI;

/// The hit: where it lies, its normal, the direction it is seen from and
/// its base colour, a dielectric's of F0 0.04.
const HIT: DVec3 = DVec3::new(0., 0., -3.);
const NORMAL: DVec3 = DVec3::Z;
const VIEW: DVec3 = DVec3::new(0.3, 0.2, 1.);
const BASE: f64 = 0.8;
/// The draws of a case: 64 threads' 64 each.
const DRAWS: usize = 4096;
/// Rec. 709's luminance.
fn luminance(light: DVec3) -> f64 {
    light.dot(DVec3::new(0.2126, 0.7152, 0.0722))
}

/// A point light of a case: where it stands from the hit (`toward`, unit,
/// times `distance`), its colour, candela and range, and whether it casts a
/// shadow.
#[derive(Clone, Copy, Debug)]
struct Lamp {
    toward: DVec3,
    distance: f64,
    color: DVec3,
    intensity: f64,
    range: f64,
    casts_shadow: bool,
}

impl Lamp {
    fn position(&self) -> DVec3 {
        HIT + self.toward * self.distance
    }

    /// The light the hit diffuses from this lamp, unshadowed, in closed
    /// form: its candela over the squared distance, windowed to nothing at
    /// its range (Filament's punctual falloff, `Light`'s doc), times the
    /// cosine and glTF 2.0's dielectric BRDF's diffuse term (Appendix B: a
    /// Lambertian base under the specular layer's Fresnel at V.H).
    fn light(&self) -> DVec3 {
        let cosine = NORMAL.dot(self.toward);
        if cosine <= 0. || self.distance >= self.range {
            return DVec3::ZERO;
        }
        let view = VIEW.normalize();
        let vh = view.dot((view + self.toward).normalize()).clamp(0., 1.);
        let fresnel = 0.04 + 0.96 * (1. - vh).powi(5);
        let window = (1. - (self.distance / self.range).powi(4))
            .clamp(0., 1.)
            .powi(2);
        self.color * self.intensity * window / self.distance.powi(2)
            * (BASE / PI * (1. - fresnel) * cosine)
    }
}

/// The unit direction `elevation` radians above the hit's plane at
/// `azimuth` radians about its normal.
fn toward(elevation: f64, azimuth: f64) -> DVec3 {
    DVec3::new(
        elevation.cos() * azimuth.cos(),
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
    )
}

/// A box that shadows: its centre and half its sides.
#[derive(Clone, Copy)]
struct Block {
    centre: DVec3,
    half: DVec3,
}

/// Whether the segment from the hit to `to` passes through `block` grown by
/// `margin` a side (the slab test).
fn blocked(block: &Block, to: DVec3, margin: f64) -> bool {
    let (mut near, mut far) = (0f64, 1f64);
    for axis in 0..3 {
        let (from, along) = (HIT[axis] - block.centre[axis], to[axis] - HIT[axis]);
        let half = block.half[axis] + margin;
        if along.abs() < 1e-12 {
            if from.abs() > half {
                return false;
            }
            continue;
        }
        let (a, b) = ((-half - from) / along, (half - from) / along);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    near < far
}

/// Every draw of `lamps` at the hit, about `block`: `probe_hit_light`'s
/// light for 4,096 random triples drawn as a dynamic GI probe's ray draws
/// its own (stages/dynamic_gi/trace.wgsl), `seed` standing for the frame.
fn draws(lamps: &[Lamp], block: Option<&Block>, seed: u32) -> Option<Vec<DVec3>> {
    let (device, queue) = test_support::device()?;
    // World-space reflections' frames cull the scene's lights for ray hits
    // (stages/prepare.rs), which the observation reads.
    let settings = Settings {
        screen_space_reflections: ScreenSpaceReflections::Full,
        world_space_reflections: WorldSpaceReflections::All,
        ..quiet_settings()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, [16, 16], &settings);
    let mut scene = Scene::new(&device, &queue);
    for lamp in lamps {
        scene
            .add_light(
                &device,
                &queue,
                Light {
                    position: lamp.position().as_vec3(),
                    shape: LightShape::Point {
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    color: lamp.color.as_vec3().to_array(),
                    intensity: lamp.intensity as f32,
                    range: lamp.range as f32,
                    casts_shadow: lamp.casts_shadow,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    if let Some(block) = block {
        let model = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model;
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(block.centre.as_vec3())
                        * Mat4::from_scale((block.half * 2.).as_vec3()),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
    }
    let view = VIEW.normalize().as_vec3();
    let hit: Vec3 = HIT.as_vec3();
    let observation = format!(
        r#"{}
{}
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(64) fn observe(@builtin(local_invocation_index) thread:u32) {{
 var s=case_surface(vec3({:?},{:?},{:?}),.5,vec3({BASE:?}),0.);
 s.position=vec3({:?},{:?},{:?});
 s.lightmap_uv=vec2(-1.);
 let list=cluster_range(s.position,vec2(0.));
 for (var draw=0u;draw<64u;draw++) {{
  let random=hash33_unit(vec3(draw,thread,{seed}u^0x9e3779b9u));
  output[thread*64u+draw]=vec4(probe_hit_light(s,list,random),0.);
 }}
}}
"#,
        grid_wgsl(),
        super::HASH.source,
        view.x,
        view.y,
        view.z,
        hit.x,
        hit.y,
        hit.z,
    );
    let rows = test_support::observe_ray_hits(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &dark_input(),
        &settings,
        &observation,
        DRAWS,
    );
    Some(
        rows.iter()
            .map(|row| DVec3::new(row[0] as f64, row[1] as f64, row[2] as f64))
            .collect(),
    )
}

/// A lamp that lights the hit: `elevation` and `azimuth` in degrees.
fn lamp(elevation: f64, azimuth: f64, distance: f64, color: [f64; 3], intensity: f64) -> Lamp {
    Lamp {
        toward: toward(elevation.to_radians(), azimuth.to_radians()),
        distance,
        color: DVec3::from_array(color),
        intensity,
        range: 10.,
        casts_shadow: true,
    }
}

/// Seven lamps that give the hit nothing: three behind its plane, two out
/// of their range and two of no colour.
fn idle() -> [Lamp; 7] {
    let behind = |azimuth: f64| Lamp {
        toward: toward(-0.5, azimuth),
        ..lamp(0., 0., 1.5, [1., 0.9, 0.8], 30.)
    };
    let out_of_range = |azimuth: f64| Lamp {
        range: 2.,
        ..lamp(50., azimuth, 2.5, [0.9, 1., 0.8], 30.)
    };
    let dark = |azimuth: f64| lamp(40., azimuth, 1.5, [0.; 3], 30.);
    [
        behind(0.3),
        out_of_range(100.),
        dark(200.),
        behind(2.),
        dark(20.),
        out_of_range(300.),
        behind(4.),
    ]
}

// Plausible defects: the draw is uniform among a cluster's lights (the
// defect #1042 reports: with one light of N lighting a hit, N - 1 draws of N
// return nothing and one N times the light, which a probe's ray holds
// raw), or the weight a draw returns is not the sum over the drawn
// light's luminance (N, or the count of lights that passed). The oracle is
// the light's closed form: with one lamp of eight lighting the hit,
// wherever it stands in the scene's list, every one of 4,096 draws returns
// that lamp's light, the same bits each, within f32 of the closed form.
#[test]
fn one_light_among_eight_is_every_draw() {
    let only = lamp(55., 70., 1.8, [1., 0.6, 0.3], 25.);
    let expected = only.light();
    assert!(expected.min_element() > 0.1);
    for place in [0, 3, 7] {
        let mut lamps = idle().to_vec();
        lamps.insert(place, only);
        let Some(draws) = draws(&lamps, None, 11 + place as u32) else {
            return;
        };
        let first = draws[0];
        assert!(
            (first - expected).abs().max_element() <= 1e-4 * expected.max_element(),
            "the lamp at {place}: {first:?}, not {expected:?}"
        );
        let differ = draws.iter().filter(|&&draw| draw != first).count();
        assert_eq!(differ, 0, "the lamp at {place}: {differ} draws differ");
    }
}

/// What a case's draws must be, given each lamp's closed-form light and
/// whether it is `lit` (not behind the block): each draw the light of one
/// lamp over its probability, its luminance all the lamps' together, or
/// nothing where that lamp is shadowed; each lamp drawn as often as its
/// luminance's share, within four deviations of 4,096 draws' count; and the
/// draws' mean the lit lamps' light, channel by channel, within three
/// deviations of the mean of 4,096 (the estimator's variance in closed
/// form).
fn check(what: &str, lamps: &[Lamp], lit: &[bool], draws: &[DVec3]) {
    let lights: Vec<DVec3> = lamps.iter().map(Lamp::light).collect();
    let weights: Vec<f64> = lights.iter().map(|&light| luminance(light)).collect();
    let total: f64 = weights.iter().sum();
    let n = draws.len() as f64;
    let mut counts = vec![0usize; lamps.len()];
    let mut dark = 0usize;
    let mut most = 0f64;
    for draw in draws {
        most = most.max(luminance(*draw));
        if *draw == DVec3::ZERO {
            dark += 1;
            continue;
        }
        let drawn = (0..lamps.len()).find(|&at| {
            let outcome = lights[at] * (total / weights[at].max(1e-30));
            lit[at]
                && weights[at] > 0.
                && (*draw - outcome).abs().max_element() <= 1e-4 * outcome.max_element()
        });
        let Some(drawn) = drawn else {
            panic!("{what}: a draw of {draw:?} is no lamp's light over its probability");
        };
        counts[drawn] += 1;
    }
    assert!(
        most <= total * (1. + 1e-4),
        "{what}: a draw's luminance is {most}, all the lamps' {total}"
    );
    let deviations = |count: usize, share: f64| {
        (count as f64 - n * share) / (n * share * (1. - share)).sqrt().max(1e-9)
    };
    let mut shadowed = 0.;
    let mut worst = 0f64;
    for at in 0..lamps.len() {
        let share = weights[at] / total;
        if !lit[at] {
            shadowed += share;
            continue;
        }
        if share == 0. {
            assert_eq!(counts[at], 0);
            continue;
        }
        let off = deviations(counts[at], share);
        worst = worst.max(off.abs());
        assert!(
            off.abs() < 4.,
            "{what}: lamp {at} drawn {} times of {n}, its share {share}",
            counts[at]
        );
    }
    if shadowed > 0. {
        let off = deviations(dark, shadowed);
        worst = worst.max(off.abs());
        assert!(
            off.abs() < 4.,
            "{what}: {dark} draws of {n} dark, the shadowed lamps' share {shadowed}"
        );
    } else {
        assert_eq!(dark, 0, "{what}: {dark} draws returned nothing");
    }
    let mean = draws.iter().sum::<DVec3>() / n;
    let mut expected = DVec3::ZERO;
    let mut square = DVec3::ZERO;
    for at in 0..lamps.len() {
        if lit[at] && weights[at] > 0. {
            expected += lights[at];
            square += lights[at] * lights[at] * (total / weights[at]);
        }
    }
    let deviation = (square - expected * expected)
        .max(DVec3::ZERO)
        .map(f64::sqrt);
    let off = (mean - expected).abs();
    let bound = deviation * (3. / n.sqrt()) + expected * 1e-4;
    eprintln!(
        "{what}: the draws' mean {mean:.5?} of {expected:.5?} (a draw deviates by \
         {deviation:.4?}), off by {:.2?} deviations of the mean; the lamps' counts are off by \
         at most {worst:.2} deviations; a draw's luminance is at most {:.6} of the lamps'",
        off / (deviation / n.sqrt()).max(DVec3::splat(1e-12)),
        most / total
    );
    assert!(
        off.cmple(bound).all(),
        "{what}: the mean {mean:?} is not {expected:?} within {bound:?}"
    );
}

/// Eight coloured lamps about the hit, at two elevations and their own
/// distances and strengths.
fn eight() -> [Lamp; 8] {
    [
        lamp(35., 0., 1.6, [1., 0.1, 0.1], 12.),
        lamp(60., 45., 2.2, [0.1, 1., 0.1], 30.),
        lamp(35., 90., 1.4, [0.1, 0.1, 1.], 40.),
        lamp(60., 135., 1.9, [1., 1., 1.], 6.),
        lamp(35., 180., 2.4, [1., 1., 0.1], 18.),
        lamp(60., 225., 1.5, [0.1, 1., 1.], 3.),
        lamp(35., 270., 2., [1., 0.1, 1.], 24.),
        lamp(60., 315., 1.7, [1., 0.5, 0.1], 9.),
    ]
}

// Plausible defects: a draw takes a light with a probability other than its
// luminance's share (uniform, or by a sum that leaves the first light out),
// returns it over another probability, or maps its random number back
// wrongly after a light is passed over, so later lights are drawn too often
// or never. The oracle is each lamp's closed form (`check`): with eight
// coloured lamps lighting the hit, and with four of which one gives nine
// tenths of the light among four that give none, the draws are those
// lamps' lights over their shares, as often as their shares, and their mean
// is all the lamps' light.
#[test]
fn the_draws_mean_is_every_lights_light() {
    let eight = eight();
    let Some(draws_of_eight) = draws(&eight, None, 3) else {
        return;
    };
    check("eight lamps", &eight, &[true; 8], &draws_of_eight);

    let idle = idle();
    let four = [
        idle[0],
        lamp(70., 30., 1., [1., 0.9, 0.7], 40.),
        idle[1],
        lamp(30., 150., 2.5, [0.2, 0.4, 1.], 8.),
        lamp(45., 250., 2.5, [1., 0.2, 0.2], 6.),
        idle[2],
        lamp(40., 330., 2.8, [0.3, 1., 0.3], 5.),
        idle[3],
    ];
    let weights: Vec<f64> = four.iter().map(|lamp| luminance(lamp.light())).collect();
    let share = weights[1] / weights.iter().sum::<f64>();
    assert!(share > 0.85, "the strong lamp gives {share} of the light");
    let Some(draws_of_four) = draws(&four, None, 4) else {
        return;
    };
    check(
        "four lamps, one strong, among four idle",
        &four,
        &[true; 8],
        &draws_of_four,
    );
}

// Plausible defect: the visibility ray goes toward another light than the
// one drawn (the last one the loop shaded), or a light that casts no shadow
// is shadowed. The oracle is the geometry: a box stands between the hit and
// three of the eight lamps (the segment test, with a margin either way for
// the lamps' 2.5 cm), one of which casts no shadow; the draws of the two
// that do return nothing, and the mean is the other six's light (`check`).
#[test]
fn a_shadowed_light_is_dark_when_drawn() {
    let mut lamps = eight();
    lamps[4].casts_shadow = false;
    // Between the hit and the lamps at 135, 180 and 225 degrees.
    let block = Block {
        centre: HIT + DVec3::new(-0.7, 0., 0.75),
        half: DVec3::new(0.6, 0.5, 0.12),
    };
    let behind: Vec<bool> = lamps
        .iter()
        .map(|lamp| blocked(&block, lamp.position(), -0.08))
        .collect();
    assert_eq!(
        behind,
        [false, false, false, true, true, true, false, false]
    );
    // None passes within 8 cm of the box's faces.
    for (lamp, &behind) in lamps.iter().zip(&behind) {
        assert_eq!(blocked(&block, lamp.position(), 0.08), behind);
    }
    let lit: Vec<bool> = lamps
        .iter()
        .zip(&behind)
        .map(|(lamp, &behind)| !(behind && lamp.casts_shadow))
        .collect();
    let Some(draws) = draws(&lamps, Some(&block), 5) else {
        return;
    };
    check("eight lamps about a box", &lamps, &lit, &draws);
}
