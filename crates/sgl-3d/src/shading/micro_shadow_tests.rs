//! Micro-shadowing: a material's occlusion shadows its direct light where
//! the light arrives outside the cone that occlusion leaves open
//! (occlusion.wgsl's occlusion_micro_shadow, applied by surface.wgsl's
//! surface_direct_light, D-66). Each observes the production lobes on the
//! GPU, under lights alone: no environment or hemisphere light.
use super::lighting_model_tests::grid_wgsl;
use crate::{Light, LightShape, Scene, test_support};
use glam::Vec3;

/// The `outputs` rows `observation`, one invocation over the lighting
/// model tests' surfaces, writes.
fn observe(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &Scene,
    observation: &str,
    outputs: usize,
) -> Vec<[f32; 4]> {
    test_support::observe_surface(
        device,
        queue,
        scene,
        bytemuck::cast_slice(&[[0f32; 4]]),
        &format!("{}\n{observation}", grid_wgsl()),
        1,
        outputs,
    )
}

/// A rough dielectric under a white coat and sheen, its mapped normal +Z
/// and its geometry normal tilted off it, seen off its normal, of material
/// occlusion `occlusion`: every front lobe a light takes (base diffuse and
/// specular, sheen, coat).
const LAYERED: &str = r#"
fn layered(occlusion:f32)->Surface {
 var s=case_surface(normalize(vec3(-.3,.2,.9)),.5,vec3(.8,.5,.2),0.);
 s.geometry_normal=normalize(vec3(.4,.2,1.));
 s.coat=1.;
 s.coat_roughness=.3;
 s.sheen=vec3(.5);
 s.sheen_roughness=.5;
 s.occlusion=occlusion;
 return s;
}
"#;

// Plausible defects: the term left off direct light, applied to some
// lobes only (the base and not the sheen or coat), at the geometry normal
// or the view in place of the light, without its square, or Uncharted 4's
// fit (saturate(N·L + 2v² − 1)) in place of Chan's. The oracle is Chan's
// formula, saturate(N·L / √(1 − v))², computed by hand: a surface of
// occlusion v under a directional light at angle θ from its normal takes
// that share of what it takes at occlusion 1, in every channel. The bound
// is f32 rounding.
#[test]
fn micro_shadowing_follows_the_cone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let scene = Scene::new(&device, &queue);
    // (occlusion, degrees from the normal, Chan's share by hand).
    let cases = [
        (0.5, 30., 1.),
        (0.5, 60., 0.5),
        (0.5, 80., 0.060_307_38),
        (0.9, 80., 0.301_536_9),
        (0., 60., 0.25),
    ];
    let shade: String = cases
        .iter()
        .enumerate()
        .map(|(index, (occlusion, degrees, _))| {
            let (sin, cos) = f32::to_radians(*degrees).sin_cos();
            let occlusion = *occlusion as f32;
            format!(
                r#"
 {{
  let light=LightSample(vec3({sin:?},0.,{cos:?}),vec3(1.),1.,0.,1.,NO_RECT_LIGHT,0.);
  let open=layered(1.);
  let occluded=layered({occlusion:?});
  result[{open}u]=vec4(surface_direct_light(open,case_reflectance(open),light),0.);
  result[{occluded}u]=vec4(surface_direct_light(occluded,case_reflectance(occluded),light),0.);
 }}"#,
                open = 2 * index,
                occluded = 2 * index + 1,
            )
        })
        .collect();
    let observation = format!(
        r#"{LAYERED}
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{{shade}
}}
"#
    );
    let rows = observe((&device, &queue), &scene, &observation, 2 * cases.len());
    for (index, (occlusion, degrees, share)) in cases.iter().enumerate() {
        let (open, occluded) = (rows[2 * index], rows[2 * index + 1]);
        for channel in 0..3 {
            assert!(open[channel] > 1e-3, "{open:?}");
            let observed = occluded[channel] / open[channel];
            assert!(
                (observed - share).abs() <= 1e-5 + 1e-5 * share,
                "occlusion {occlusion} at {degrees}°: channel {channel} keeps {observed}, Chan {share}"
            );
        }
    }
}

/// The largest f32 below 1: the occlusion nearest full visibility.
const NEAR_ONE: f32 = 1. - f32::EPSILON / 2.;

/// Chan's share, saturate(N·L / √(1 − v))², by hand, in f64.
fn chan(nl: f64, occlusion: f64) -> f64 {
    (nl / (1. - occlusion).sqrt()).clamp(0., 1.).powi(2)
}

/// A WGSL unit vector in the XZ plane `degrees` from +Z toward +X.
fn tilted(degrees: f64) -> String {
    let (sin, cos) = degrees.to_radians().sin_cos();
    format!("vec3({:?},0.,{:?})", sin as f32, cos as f32)
}

/// What `light(s)` (a WGSL expression of the surface `s` that the WGSL
/// `surface` function builds at an occlusion, giving surface_direct_light)
/// brings at each of `occlusions`, one row each.
fn shade_at(
    gpu: (&wgpu::Device, &wgpu::Queue),
    scene: &Scene,
    surface: &str,
    light: &str,
    occlusions: &[f32],
) -> Vec<[f32; 4]> {
    let shade: String = occlusions
        .iter()
        .enumerate()
        .map(|(row, occlusion)| {
            format!(
                "\n {{\n  let s=surface({occlusion:?});\n  result[{row}u]=vec4(surface_direct_light(s,case_reflectance(s),{light}),0.);\n }}"
            )
        })
        .collect();
    let observation = format!(
        r#"{surface}
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{{shade}
}}
"#
    );
    observe(gpu, scene, &observation, occlusions.len())
}

// Plausible defects: Filament's clamp of the occlusion to 0.9999, which
// holds the share at its 0.9999 value up to full visibility and then
// jumps to 1, or darkens a surface at full visibility under grazing light
// where the term is evaluated there; and one cosine, the base normal's
// toward the light's centre, for every lobe, which leaves a coat that
// faces a light below the base's horizon, or the representative point of
// a sized light's specular lobe above it, dark at any occlusion below 1
// and whole at 1. The oracle is Chan's formula by hand at each lobe's own
// cosine, saturate(N·L / √(1 − v))², which tends to 1 as v does at every
// N·L above 0: a lobe that takes a light at full visibility is shadowed
// less as the occlusion nears 1 and is whole at the largest f32 below it.
// Each case's lit lobes share one cosine, so it keeps Chan's share of what
// it gives at occlusion 1 in every channel. The sized light's
// representative point has no hand value, so it is held to the limit and
// to growing with the occlusion. The bound is f32 rounding.
#[test]
fn micro_shadowing_is_continuous_as_occlusion_nears_one() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let scene = Scene::new(&device, &queue);
    let occlusions = [0.99, 0.9999, NEAR_ONE, 1.];
    // A layered surface (base, sheen and coat about +Z) under a light
    // N·L 0.005 above its horizon; a coat tilted 5.73° toward a light 0.05
    // below the base's horizon, 0.05 above the coat's: (surface, light,
    // the lit lobes' cosine).
    let below = f64::acos(-0.05).to_degrees();
    let coat_normal = tilted(below - f64::acos(0.05).to_degrees());
    let coat_facing = format!(
        r#"fn surface(occlusion:f32)->Surface {{
 var s=case_surface(normalize(vec3(-.3,.2,.9)),.5,vec3(.8,.5,.2),0.);
 s.coat=1.;
 s.coat_roughness=.3;
 s.coat_normal={coat_normal};
 s.occlusion=occlusion;
 return s;
}}"#
    );
    let grazing =
        format!("{LAYERED}\nfn surface(occlusion:f32)->Surface {{ return layered(occlusion); }}");
    let cases = [
        (
            grazing,
            format!(
                "LightSample({},vec3(1.),1.,0.,1.,NO_RECT_LIGHT,0.)",
                tilted(f64::acos(0.005).to_degrees())
            ),
            0.005,
        ),
        (
            coat_facing,
            format!(
                "LightSample({},vec3(1.),1.,0.,1.,NO_RECT_LIGHT,0.)",
                tilted(below)
            ),
            0.05,
        ),
    ];
    for (surface, light, cosine) in &cases {
        let rows = shade_at((&device, &queue), &scene, surface, light, &occlusions);
        let open = rows[occlusions.len() - 1];
        for (row, occlusion) in occlusions.iter().enumerate() {
            let share = chan(*cosine, f64::from(*occlusion)) as f32;
            for channel in 0..3 {
                assert!(open[channel] > 1e-4, "{open:?}");
                let observed = rows[row][channel] / open[channel];
                assert!(
                    (observed - share).abs() <= 2e-5,
                    "N·L {cosine} at occlusion {occlusion}: channel {channel} keeps {observed}, Chan {share}"
                );
            }
        }
    }
    // A smooth surface seen 80° off +Z, under a sphere of radius 0.3 rad
    // whose centre lies 0.02 below its horizon toward its reflection: only
    // the specular lobe, at the representative point above the horizon,
    // takes it.
    let sized = r#"fn surface(occlusion:f32)->Surface {
 var s=case_surface(normalize(vec3(-.98480775,0.,.17364818)),.2,vec3(.8,.5,.2),0.);
 s.occlusion=occlusion;
 return s;
}"#;
    let light = format!(
        "LightSample({},vec3(1.),1.,0.,1.,NO_RECT_LIGHT,.3)",
        tilted(f64::acos(-0.02).to_degrees())
    );
    let occlusions = [0.5, 0.99, 0.9999, NEAR_ONE, 1.];
    let rows = shade_at((&device, &queue), &scene, sized, &light, &occlusions);
    let open = rows[occlusions.len() - 1];
    for channel in 0..3 {
        assert!(open[channel] > 1e-4, "{open:?}");
        let shares: Vec<f32> = rows
            .iter()
            .map(|row| row[channel] / open[channel])
            .collect();
        assert!(
            shares[0] > 0.,
            "the sized light at occlusion 0.5: {shares:?}"
        );
        assert!(
            shares.windows(2).all(|pair| pair[0] <= pair[1] + 1e-6),
            "the sized light's share falls as occlusion rises: {shares:?}"
        );
        assert!(
            (shares[3] - 1.).abs() <= 1e-5,
            "the sized light at the largest occlusion below 1 keeps {}",
            shares[3]
        );
    }
}

// Plausible defect: the coat's lobe shadowed at the base normal's cosine,
// as Filament scales the whole surface, or the base's at the coat's. The
// oracle is Chan's formula by hand at each lobe's own cosine: at occlusion
// 0.5 a coated surface under a light at N·L 0.3 on its base normal and 0.6
// on its coat normal (and the reverse) gives its base lobes' light at
// occlusion 1 times 0.18 and its coat's times 0.72 (0.72 and 0.18). The
// coat's light alone is the same surface's with no base (no diffuse colour
// and no specular reflectance), which the coat's lobe does not read; the
// base's is the rest. The bound is f32 rounding.
#[test]
fn each_lobe_takes_it_at_its_own_normal() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let scene = Scene::new(&device, &queue);
    for (base_cosine, coat_cosine) in [(0.3, 0.6), (0.6, 0.3)] {
        let light_degrees = f64::acos(base_cosine).to_degrees();
        let coat_normal = tilted(light_degrees - f64::acos(coat_cosine).to_degrees());
        let surface = format!(
            r#"fn coated(occlusion:f32,base:f32)->Surface {{
 var s=case_surface(normalize(vec3(-.3,.2,.9)),.5,vec3(.8,.5,.2)*base,0.);
 s.dielectric_f0*=base;
 s.specular=base;
 s.coat=1.;
 s.coat_roughness=.3;
 s.coat_normal={coat_normal};
 s.occlusion=occlusion;
 return s;
}}
fn surface(occlusion:f32)->Surface {{
 if occlusion<0. {{
  return coated(1.,0.);
 }}
 return coated(occlusion,1.);
}}"#
        );
        let light = format!(
            "LightSample({},vec3(1.),1.,0.,1.,NO_RECT_LIGHT,0.)",
            tilted(light_degrees)
        );
        // Occlusion 0.5, 1, and the coat alone at 1.
        let rows = shade_at((&device, &queue), &scene, &surface, &light, &[0.5, 1., -1.]);
        let (occluded, open, coat) = (rows[0], rows[1], rows[2]);
        let (base_share, coat_share) = (chan(base_cosine, 0.5), chan(coat_cosine, 0.5));
        for channel in 0..3 {
            let (open, coat) = (f64::from(open[channel]), f64::from(coat[channel]));
            let bound = 1e-5 * open;
            // One cosine for both lobes would miss by the coat's light
            // times the shares' difference, well past the bound.
            assert!(
                coat * (coat_share - base_share).abs() > 20. * bound,
                "{rows:?}"
            );
            let expected = (open - coat) * base_share + coat * coat_share;
            let observed = f64::from(occluded[channel]);
            assert!(
                (observed - expected).abs() <= bound,
                "base N·L {base_cosine}, coat N·L {coat_cosine}: channel {channel} {observed}, by lobe {expected}"
            );
        }
    }
}

// Plausible defects: a rectangle's light left unshadowed (the function's
// other branch), or shadowed at another direction than the one its face
// lights the surface from on average, which a face square to the
// direction to its centre and whole above the horizon takes along that
// direction, by symmetry. The oracle is the same formula at the centre's
// cosine: a rectangle whose centre lies 60° from the normal lights a
// surface of occlusion 0.5 with saturate(0.5 / √0.5)² = 0.5 of what it
// gives at occlusion 1, by hand.
// The bound is f32 rounding.
#[test]
fn a_rectangle_takes_it_at_its_centre() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let centre = Vec3::new(60f32.to_radians().sin(), 0., 60f32.to_radians().cos()) * 3.;
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: centre,
                shape: LightShape::Rect {
                    direction: -centre.normalize(),
                    width_axis: Vec3::Y,
                    width: 1.,
                    height: 0.5,
                },
                color: [1.; 3],
                intensity: 2.,
                range: 100.,
                specular: 1.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let observation = format!(
        r#"{LAYERED}
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 let open=layered(1.);
 let occluded=layered(.5);
 let light=scene_light_sample(0u,open.position,open.normal,open.coat_normal,open.geometry_normal,vec2(0.),SHADOW_RECEIVER_CAMERA,false,open.position,0.,vec3(0.),vec3(0.));
 result[0]=vec4(surface_direct_light(open,case_reflectance(open),light),f32(light.rect));
 result[1]=vec4(surface_direct_light(occluded,case_reflectance(occluded),light),0.);
}}
"#
    );
    let rows = observe((&device, &queue), &scene, &observation, 2);
    let (open, occluded) = (rows[0], rows[1]);
    assert_eq!(open[3], 0., "the sample names the rectangle");
    for channel in 0..3 {
        assert!(open[channel] > 1e-3, "{open:?}");
        let observed = occluded[channel] / open[channel];
        assert!(
            (observed - 0.5).abs() <= 1e-5,
            "a rectangle at 60° on occlusion 0.5: channel {channel} keeps {observed}, Chan 0.5"
        );
    }
}

/// What a rectangle `width` by `height` metres whose centre lies at
/// `centre`, its face toward the origin, brings to the surface the WGSL
/// `surface` function builds there at each of `occlusions`, one row each.
fn rect_shade_at(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    surface: &str,
    centre: Vec3,
    (width, height): (f32, f32),
    occlusions: &[f32],
) -> Vec<[f32; 4]> {
    let mut scene = Scene::new(device, queue);
    scene
        .add_light(
            device,
            queue,
            Light {
                position: centre,
                shape: LightShape::Rect {
                    direction: -centre.normalize(),
                    width_axis: Vec3::Y,
                    width,
                    height,
                },
                color: [1.; 3],
                intensity: 2.,
                range: 100.,
                specular: 1.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let light = "scene_light_sample(0u,s.position,s.normal,s.coat_normal,s.geometry_normal,vec2(0.),SHADOW_RECEIVER_CAMERA,false,s.position,0.,vec3(0.),vec3(0.))";
    shade_at((device, queue), &scene, surface, light, occlusions)
}

/// The XZ-plane point `distance` metres along `degrees` from +Z toward +X.
fn toward(degrees: f32, distance: f32) -> Vec3 {
    let (sin, cos) = degrees.to_radians().sin_cos();
    Vec3::new(sin, 0., cos) * distance
}

// Plausible defect: a rectangle shadowed at the direction to its centre,
// which leaves a face whose centre lies below the horizon and whose top
// rises above it dark at any occlusion below 1 and lit at 1. The oracle is
// Chan's formula and the face's geometry: no direction the face's visible
// part lights the surface from lies nearer its normal than the face's
// nearest point, the middle of its top edge, 80.96° off the normal for a
// face 1.5 m tall whose centre lies 3 m away 95° off it (95° less
// atan(0.75 / 3)), so at occlusion 0.5 the face keeps more than none and
// at most Chan's share there, saturate(cos 80.96° / √0.5)² = 0.0493; and
// its share grows with the occlusion to 1 at the largest f32 below 1,
// where every cosine above 1/4096 is whole. The bound is f32 rounding.
#[test]
fn a_rectangle_rising_above_the_horizon_takes_what_it_shows() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let surface = r#"fn surface(occlusion:f32)->Surface {
 var s=case_surface(normalize(vec3(-.3,.2,.9)),.5,vec3(.8,.5,.2),0.);
 s.occlusion=occlusion;
 return s;
}"#;
    let occlusions = [0.5, 0.99, 0.9999, NEAR_ONE, 1.];
    let rows = rect_shade_at(
        (&device, &queue),
        surface,
        toward(95., 3.),
        (2., 1.5),
        &occlusions,
    );
    let nearest = (95f64 - (0.75f64 / 3.).atan().to_degrees())
        .to_radians()
        .cos();
    let bound = chan(nearest, 0.5) as f32;
    let open = rows[occlusions.len() - 1];
    for channel in 0..3 {
        assert!(open[channel] > 1e-4, "{open:?}");
        let shares: Vec<f32> = rows
            .iter()
            .map(|row| row[channel] / open[channel])
            .collect();
        assert!(
            shares[0] > 0. && shares[0] <= bound * (1. + 1e-4),
            "a face rising 9° above the horizon at occlusion 0.5 keeps {}, at most {bound}",
            shares[0]
        );
        assert!(
            shares.windows(2).all(|pair| pair[0] <= pair[1] + 1e-6),
            "the face's share falls as occlusion rises: {shares:?}"
        );
        assert!(
            (shares[3] - 1.).abs() <= 1e-5,
            "the face at the largest occlusion below 1 keeps {}",
            shares[3]
        );
    }
}

// Plausible defect: a coat facing a rectangle that lies wholly below its
// base's horizon shadowed at the base normal, so dark at any occlusion
// below 1. The oracle is Chan's formula by hand at the coat's cosine: a
// face 1 by 0.5 m square to the direction to its centre, 3 m away, is
// symmetric about that direction, so lights the coat from it on average;
// that direction lies 105° off the base normal, below its horizon with
// the whole face (within 10.5° of it), and 60° off a coat normal tilted
// 45°, so at occlusion 0.5 the coat keeps saturate(0.5 / √0.5)² = 0.5 of
// its light at 1. The surface has no base (no diffuse colour and no
// specular reflectance), so the coat's lobe is all it shows. The bound is
// f32 rounding and the arc functions'.
#[test]
fn a_coat_takes_a_rectangle_at_its_own_normal() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let surface = format!(
        r#"fn surface(occlusion:f32)->Surface {{
 var s=case_surface(normalize(vec3(.3,.2,.9)),.5,vec3(0.),0.);
 s.dielectric_f0=vec3(0.);
 s.specular=0.;
 s.coat=1.;
 s.coat_roughness=.3;
 s.coat_normal={};
 s.occlusion=occlusion;
 return s;
}}"#,
        tilted(45.)
    );
    let rows = rect_shade_at(
        (&device, &queue),
        &surface,
        toward(105., 3.),
        (1., 0.5),
        &[0.5, 1.],
    );
    let (occluded, open) = (rows[0], rows[1]);
    for channel in 0..3 {
        assert!(open[channel] > 1e-4, "{open:?}");
        let observed = occluded[channel] / open[channel];
        assert!(
            (observed - 0.5).abs() <= 1e-4,
            "a coat 60° from a rectangle on occlusion 0.5: channel {channel} keeps {observed}, Chan 0.5"
        );
    }
}

// Plausible defect: the transmitted lobe shadowed too, at the cosine of a
// light behind the surface, which leaves a leaf lit from behind dark. The
// oracle is the rule: light reaching a surface's other side does not
// arrive through the cavities its front's occlusion stands for, so a leaf
// that passes its diffuse light through, lit from behind, gives the same at
// occlusion 0.5 as at 1. The bound is f32 rounding.
#[test]
fn the_other_side_takes_none() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let scene = Scene::new(&device, &queue);
    let observation = r#"
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
fn leaf(occlusion:f32)->Surface {
 var s=case_surface(normalize(vec3(.8,0.,.6)),.5,vec3(.3,.6,.2),0.);
 s.diffuse_transmission=1.;
 s.diffuse_transmission_color=vec3(.4,.8,.3);
 s.occlusion=occlusion;
 return s;
}
@compute @workgroup_size(1) fn observe() {
 let behind=normalize(vec3(-.5,.3,-.8));
 let light=LightSample(behind,vec3(1.),1.,1.,1.,NO_RECT_LIGHT,0.);
 let open=leaf(1.);
 let occluded=leaf(.5);
 result[0]=vec4(surface_direct_light(open,case_reflectance(open),light),0.);
 result[1]=vec4(surface_direct_light(occluded,case_reflectance(occluded),light),0.);
}
"#;
    let rows = observe((&device, &queue), &scene, observation, 2);
    let (open, occluded) = (rows[0], rows[1]);
    for channel in 0..3 {
        assert!(open[channel] > 1e-3, "{open:?}");
        assert!(
            (occluded[channel] - open[channel]).abs() <= 1e-6 * open[channel],
            "a leaf lit from behind at occlusion 0.5: {occluded:?}, at 1 {open:?}"
        );
    }
}
