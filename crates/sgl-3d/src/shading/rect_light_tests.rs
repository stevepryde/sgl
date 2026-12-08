//! Rectangle lights' shading judged by an independent numerical integration:
//! the production light a surface takes from a scene light
//! (`scene_light_sample` and `surface_direct_light`, from the scene's light
//! record and the LTC table on the GPU, unshadowed) against a midpoint
//! quadrature, in f64, of Lambert diffuse coupled to the specular by glTF's
//! dielectric Fresnel at V.H and GGX with height-correlated Smith masking
//! and Schlick Fresnel (the BRDF selfshadow/ltc_code fits), the base lobe
//! scaled by the surface's multiple-scattering gain, layered under a coat as
//! `surface_direct_brdf` layers it, and a diffusely transmitting surface's
//! Lambertian about its reversed normal under the same Fresnel at the
//! mirrored light, over the rectangle the light's
//! description gives and faded by its range window. It uses no LTC table,
//! fitted matrix or edge formula.
use crate::{Light, LightShape, Scene};
use glam::{DVec3, Vec3};
use std::f64::consts::PI;

/// One receiver: where it is, how it faces and what it reflects.
#[derive(Clone, Copy, Debug)]
struct Receiver {
    light: usize,
    position: DVec3,
    normal: DVec3,
    view: DVec3,
    /// Perceptual roughness.
    rough: f64,
    f0: f64,
    diffuse: f64,
    /// The coat's strength and perceptual roughness, and its Fresnel toward
    /// the view, which takes from the base.
    coat: f64,
    coat_rough: f64,
    coat_fresnel: f64,
    /// The share of its diffuse light it passes to its other side, in its
    /// transmitted lobe (SurfaceReflectance.transmitted); 0 for none.
    transmitted: f64,
}

/// The multiple-scattering gain the observation gives each surface's base
/// lobe (SurfaceReflectance.multiscatter), so that one the rectangle drops
/// shows.
const GAIN: f64 = 1.25;

/// The rectangle `light` describes: its centre, unit normal, and half
/// extents along two unit axes in its plane.
fn rectangle(light: &Light) -> (DVec3, DVec3, DVec3, DVec3) {
    let LightShape::Rect {
        direction,
        width_axis,
        width,
        height,
    } = light.shape
    else {
        unreachable!()
    };
    let normal = direction.as_dvec3().normalize();
    let width_axis = width_axis.as_dvec3();
    let across = (width_axis - normal * normal.dot(width_axis)).normalize();
    let up = normal.cross(across);
    (
        light.position.as_dvec3(),
        normal,
        across * (width as f64 / 2.),
        up * (height as f64 / 2.),
    )
}

/// `light`'s area in square metres.
fn area(light: &Light) -> f64 {
    let LightShape::Rect { width, height, .. } = light.shape else {
        unreachable!()
    };
    width as f64 * height as f64
}

/// The light `light` brings to `receiver`, per unit of its colour: its
/// luminance (intensity over area) times the BRDF and the cosine at the
/// receiver, integrated over its face by `steps`² midpoints.
fn reference(light: &Light, receiver: &Receiver, steps: usize) -> f64 {
    let (center, light_normal, half_width, half_height) = rectangle(light);
    let area = area(light);
    let luminance = light.intensity as f64 / area;
    let (n, v) = (receiver.normal, receiver.view);
    let nv = n.dot(v);
    // GGX with height-correlated Smith and Schlick Fresnel, over N.L.
    let ggx = |rough: f64, f0: f64, l: DVec3| {
        let alpha = rough * rough;
        let a2 = alpha * alpha;
        let lambda = |cosine: f64| {
            let tan2 = (1. - cosine * cosine).max(0.) / (cosine * cosine);
            ((1. + a2 * tan2).sqrt() - 1.) / 2.
        };
        let h = (v + l).normalize();
        let nh = n.dot(h);
        let d = a2 / (PI * (1. + (a2 - 1.) * nh * nh).powi(2));
        let g = 1. / (1. + lambda(nv) + lambda(n.dot(l)));
        let fresnel = f0 + (1. - f0) * (1. - v.dot(h)).clamp(0., 1.).powi(5);
        d * g * fresnel / (4. * nv)
    };
    // Bevy's range window at the distance to the centre.
    let factor = (center - receiver.position).length_squared() / (light.range as f64).powi(2);
    let window = (1. - factor * factor).clamp(0., 1.).powi(2);
    let mut sum = 0.;
    for i in 0..steps {
        for j in 0..steps {
            let s = (i as f64 + 0.5) / steps as f64 * 2. - 1.;
            let t = (j as f64 + 0.5) / steps as f64 * 2. - 1.;
            let point = center + half_width * s + half_height * t;
            let offset = point - receiver.position;
            let distance2 = offset.length_squared();
            let l = offset / distance2.sqrt();
            let emitted = (-l).dot(light_normal);
            let nl = n.dot(l);
            if emitted <= 0. {
                continue;
            }
            let solid_angle = emitted * (area / (steps * steps) as f64) / distance2;
            if nl <= 0. {
                // KHR_materials_diffuse_transmission's diffuse BTDF: a
                // Lambertian about the reversed normal, under the
                // dielectric's Fresnel at V.H for the light mirrored to the
                // receiver's side.
                let mirrored = l - n * (2. * nl);
                let h = (receiver.view + mirrored).normalize();
                let coupling = 1.
                    - (receiver.f0
                        + (1. - receiver.f0) * (1. - receiver.view.dot(h)).clamp(0., 1.).powi(5));
                sum += receiver.transmitted / PI * -nl * coupling * solid_angle;
                continue;
            }
            // glTF's dielectric BRDF: the diffuse base under the specular
            // layer's Fresnel at V.H, its F0 the receiver's and F90 1.
            let h = (receiver.view + l).normalize();
            let coupling = 1.
                - (receiver.f0
                    + (1. - receiver.f0) * (1. - receiver.view.dot(h)).clamp(0., 1.).powi(5));
            let base =
                receiver.diffuse / PI * nl * coupling + ggx(receiver.rough, receiver.f0, l) * GAIN;
            let layered = if receiver.coat > 0. {
                base * (1. - receiver.coat_fresnel)
                    + receiver.coat * ggx(receiver.coat_rough, 0.04, l)
            } else {
                base
            };
            sum += layered * solid_angle;
        }
    }
    sum * luminance * window
}

/// Unit `direction` turned `angle` radians from `normal` toward `toward`.
fn tilted(normal: DVec3, toward: DVec3, angle: f64) -> DVec3 {
    let across = (toward - normal * normal.dot(toward)).normalize();
    (normal * angle.cos() + across * angle.sin()).normalize()
}

/// The light each receiver takes, through the production scene-light
/// sample and direct light, with no shadow.
fn observe(lights: &[Light], receivers: &[Receiver]) -> Option<Vec<f64>> {
    let (device, queue) = crate::test_support::device()?;
    let mut scene = Scene::new(&device, &queue);
    for light in lights {
        scene.add_light(&device, &queue, *light).unwrap();
    }
    let cases: Vec<[[f32; 4]; 5]> = receivers
        .iter()
        .map(|r| {
            [
                r.normal.as_vec3().extend(r.rough as f32).to_array(),
                r.view.as_vec3().extend(r.coat_rough as f32).to_array(),
                r.position.as_vec3().extend(r.light as f32).to_array(),
                [r.f0, r.diffuse, r.coat, r.coat_fresnel].map(|value| value as f32),
                [r.transmitted as f32, 0., 0., 0.],
            ]
        })
        .collect();
    let observation = r#"
struct Case { n:vec4<f32>,v:vec4<f32>,p:vec4<f32>,f:vec4<f32>,t:vec4<f32> }
@group(0) @binding(3) var<storage,read> cases:array<Case>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(64) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {
 if id.x>=arrayLength(&cases) { return; }
 let c=cases[id.x];
 let index=u32(c.p.w);
 var surface:Surface;
 surface.position=c.p.xyz;
 surface.normal=c.n.xyz;
 surface.geometry_normal=c.n.xyz;
 surface.coat_normal=c.n.xyz;
 surface.view=c.v.xyz;
 surface.roughness=c.n.w;
 surface.coat=c.f.z;
 surface.coat_roughness=c.v.w;
 surface.dielectric_f0=vec3(c.f.x);
 surface.specular=1.;
 surface.occlusion=1.;
 surface.diffuse_transmission=select(0.,1.,c.t.x>0.);
 var reflectance:SurfaceReflectance;
 reflectance.transmitted=vec3(c.t.x);
 reflectance.diffuse=vec3(c.f.y);
 reflectance.f0=vec3(c.f.x);
 reflectance.f90=1.;
 reflectance.multiscatter=vec3(1.25);
 reflectance.coat_fresnel=c.f.w;
 let light=scene_light_sample(index,c.p.xyz,c.n.xyz,c.n.xyz,c.n.xyz,vec2(0.),SHADOW_RECEIVER_CAMERA,surface_transmits(surface),c.p.xyz,0.,vec3(0.),vec3(0.));
 result[id.x]=vec4(surface_direct_light(surface,reflectance,light),0.);
}
"#;
    let rows = crate::test_support::observe_surface(
        &device,
        &queue,
        &scene,
        bytemuck::cast_slice(&cases),
        observation,
        cases.len().div_ceil(64) as u32,
        cases.len(),
    );
    Some(rows.iter().map(|row| row[0] as f64).collect())
}

/// A white rectangle light of `intensity` candela.
fn rect(position: Vec3, direction: Vec3, width_axis: Vec3, width: f32, height: f32) -> Light {
    Light {
        position,
        shape: LightShape::Rect {
            direction,
            width_axis,
            width,
            height,
        },
        color: [1.; 3],
        intensity: width * height * 3.,
        range: 100.,
        baked: false,
        specular: 1.,
        casts_shadow: false,
        ..Default::default()
    }
}

#[test]
fn rect_lights_match_numerical_integration() {
    let lights = [
        // A panel overhead, its width along x.
        rect(Vec3::new(0., 3., 0.), Vec3::NEG_Y, Vec3::X, 2., 0.5),
        // A tilted strip, its width axis given off its plane.
        rect(
            Vec3::new(0.4, 2.5, -0.3),
            Vec3::new(0.3, -1., 0.2),
            Vec3::new(0.1, 0.2, 1.),
            4.,
            0.3,
        ),
        // A large panel close by.
        rect(
            Vec3::new(0., 1.2, 0.),
            Vec3::new(0., -1., 0.1),
            Vec3::Z,
            3.,
            3.,
        ),
    ];
    let mut receivers = Vec::new();
    for light in 0..lights.len() {
        for position in [DVec3::ZERO, DVec3::new(1.5, 0., 0.8)] {
            // Facing up, and tilted far enough that the horizon clips the
            // nearer lights.
            for tilt in [0., 0.5, 1.2] {
                let normal = tilted(DVec3::Y, DVec3::new(1., 0., 0.3), tilt);
                // Views along the normal and toward grazing.
                for view_angle in [0., 0.6, 1.2] {
                    let view = tilted(normal, DVec3::new(-0.4, 0., 1.), view_angle);
                    for (rough, f0, diffuse, coat) in [
                        (0.35, 0.04, 0.8, 0.),
                        (0.6, 0.9, 0., 0.),
                        (0.9, 0.04, 0.5, 0.),
                        (0.6, 0.04, 0.5, 1.),
                        (0.6, 0.9, 0., 1.),
                    ] {
                        receivers.push(Receiver {
                            light,
                            position,
                            normal,
                            view,
                            rough,
                            f0,
                            diffuse,
                            coat,
                            coat_rough: 0.3,
                            coat_fresnel: 0.05,
                            transmitted: 0.,
                        });
                    }
                }
            }
        }
    }
    // Behind each face, turned partly toward it: the face is one-sided and
    // lights none.
    let behind = receivers.len();
    for (light, description) in lights.iter().enumerate() {
        let LightShape::Rect { direction, .. } = description.shape else {
            unreachable!()
        };
        let facing = direction.as_dvec3().normalize();
        let normal = tilted(facing, facing.any_orthonormal_vector(), 1.2);
        receivers.push(Receiver {
            light,
            position: description.position.as_dvec3() - facing,
            normal,
            view: normal,
            rough: 0.5,
            f0: 0.04,
            diffuse: 0.8,
            coat: 0.,
            coat_rough: 0.3,
            coat_fresnel: 0.,
            transmitted: 0.,
        });
    }
    let Some(observed) = observe(&lights, &receivers) else {
        return;
    };
    // The fit's accuracy: within 4% where the face is above a dielectric
    // receiver's horizon and the view is away from grazing, and everywhere
    // within 30% plus 1% of the face's luminance, which takes the fit's
    // grazing glossy tails and the sphere that stands in for the horizon's
    // clipping.
    let mut worst = [0f64; 2];
    for (receiver, &observed) in receivers[behind..].iter().zip(&observed[behind..]) {
        assert_eq!(observed, 0., "{receiver:?}: lit from behind the face");
    }
    for (receiver, observed) in receivers[..behind].iter().zip(observed) {
        let light = &lights[receiver.light];
        let expected = reference(light, receiver, 160);
        let error = (observed - expected).abs();
        let luminance = light.intensity as f64 / area(light);
        let ordinary = receiver.normal.angle_between(DVec3::Y) < 0.6
            && receiver.view.angle_between(receiver.normal) < 0.7
            && receiver.f0 < 0.5;
        let bounds = [
            if ordinary {
                0.04 * expected
            } else {
                f64::INFINITY
            },
            0.3 * expected + 0.01 * luminance,
        ];
        for (worst, bound) in worst.iter_mut().zip(bounds) {
            *worst = worst.max(error / bound);
        }
        assert!(
            error <= bounds[0] && error <= bounds[1],
            "{receiver:?}: observed {observed}, expected {expected}"
        );
    }
    eprintln!("rect lights: worst error over its bounds {worst:?}");
}

// Plausible defects: the transmitted lobe of a surface that passes diffuse
// light to its other side clips the face at the front normal's horizon, or
// takes its form factor with the sign of the front's, so a face behind the
// surface lights it not at all, or lights the wrong side; or it loses the
// part of the face a tilted receiver still sees above its back's horizon.
// The oracle is the same midpoint quadrature as the front's, of Lambert
// about the reversed normal under the dielectric's Fresnel at the mirrored
// light, the BRDF KHR_materials_diffuse_transmission defines, with no LTC
// table or form-factor formula. Unlike the front's, the lobe takes no fit
// but the horizon's, so its bounds are tighter: 1% where the face lies
// wholly behind the receiver and the view is away from grazing (the
// Fresnel is taken toward the face's centre alone), else 10% plus 0.2% of
// the face's luminance for the sphere that stands in for the horizon's
// clipping.
#[test]
fn rect_lights_transmit_as_integrated_through_the_reversed_normal() {
    let lights = [
        rect(Vec3::new(0., 3., 0.), Vec3::NEG_Y, Vec3::X, 2., 0.5),
        rect(
            Vec3::new(0.4, 2.5, -0.3),
            Vec3::new(0.3, -1., 0.2),
            Vec3::new(0.1, 0.2, 1.),
            4.,
            0.3,
        ),
        rect(
            Vec3::new(0., 1.2, 0.),
            Vec3::new(0., -1., 0.1),
            Vec3::Z,
            3.,
            3.,
        ),
    ];
    let mut receivers = Vec::new();
    for light in 0..lights.len() {
        for position in [DVec3::ZERO, DVec3::new(1.5, 0., 0.8)] {
            // Facing away from the faces overhead, and tilted until a face
            // rises over the back's horizon into the front's.
            for tilt in [0., 0.5, 1.2] {
                let normal = tilted(DVec3::NEG_Y, DVec3::new(1., 0., 0.3), tilt);
                for view_angle in [0., 0.6, 1.2] {
                    receivers.push(Receiver {
                        light,
                        position,
                        normal,
                        view: tilted(normal, DVec3::new(-0.4, 0., 1.), view_angle),
                        rough: 0.5,
                        f0: 0.04,
                        diffuse: 0.8,
                        coat: 0.,
                        coat_rough: 0.3,
                        coat_fresnel: 0.,
                        transmitted: 0.6,
                    });
                }
            }
        }
    }
    let Some(observed) = observe(&lights, &receivers) else {
        return;
    };
    let mut worst = [0f64; 2];
    let mut behind = 0;
    for (receiver, observed) in receivers.iter().zip(observed) {
        let light = &lights[receiver.light];
        let expected = reference(light, receiver, 160);
        let (center, _, half_width, half_height) = rectangle(light);
        let wholly_behind = [(1., 1.), (1., -1.), (-1., 1.), (-1., -1.)]
            .into_iter()
            .all(|(s, t)| {
                let corner = center + half_width * s + half_height * t;
                receiver.normal.dot(corner - receiver.position) < 0.
            });
        behind += usize::from(wholly_behind);
        let error = (observed - expected).abs();
        let luminance = light.intensity as f64 / area(light);
        let bounds = [
            if wholly_behind && receiver.view.angle_between(receiver.normal) < 0.7 {
                0.01 * expected
            } else {
                f64::INFINITY
            },
            0.1 * expected + 0.002 * luminance,
        ];
        for (worst, bound) in worst.iter_mut().zip(bounds) {
            *worst = worst.max(error / bound);
        }
        assert!(expected > 0., "{receiver:?}: the face lights the receiver");
        assert!(
            error <= bounds[0] && error <= bounds[1],
            "{receiver:?}: observed {observed}, expected {expected}"
        );
    }
    assert!(behind > 0, "some face lies wholly behind a receiver");
    eprintln!(
        "transmitted rect lights: {behind} wholly behind, worst error over its bounds {worst:?}"
    );
}

// Plausible defect: a diffuse-only rectangle (`Light::specular` 0) dims a
// coated base by a coat whose lobe it does not light. The oracle is the
// bare base: a coated receiver takes exactly what the same receiver without
// its coat does. The bound is f32 rounding.
#[test]
fn a_diffuse_only_rect_lights_a_coated_base_whole() {
    let light = Light {
        specular: 0.,
        ..rect(Vec3::new(0., 3., 0.), Vec3::NEG_Y, Vec3::X, 2., 0.5)
    };
    let mut receivers: Vec<Receiver> = [0., 1.]
        .into_iter()
        .map(|coat| Receiver {
            light: 0,
            position: DVec3::ZERO,
            normal: DVec3::Y,
            view: tilted(DVec3::Y, DVec3::Z, 1.),
            rough: 0.5,
            f0: 0.04,
            diffuse: 0.8,
            coat,
            coat_rough: 0.3,
            coat_fresnel: 0.2 * coat,
            transmitted: 0.,
        })
        .collect();
    // Facing away from the face, passing its diffuse light through: the
    // transmitted lobe alone (surface_rect_light_transmitted).
    let behind = receivers.len();
    receivers.extend([0., 1.].map(|coat| Receiver {
        normal: DVec3::NEG_Y,
        view: tilted(DVec3::NEG_Y, DVec3::Z, 1.),
        diffuse: 0.,
        coat,
        transmitted: 0.8,
        ..receivers[0]
    }));
    let Some(observed) = observe(&[light], &receivers) else {
        return;
    };
    for (side, at) in [("front", 0), ("behind", behind)] {
        let (bare, coated) = (observed[at], observed[at + 1]);
        assert!(bare > 0., "{side}: the rectangle lights the base: {bare}");
        assert!(
            (coated - bare).abs() <= 1e-5 * bare,
            "{side}: coated {coated}, {bare} without its coat"
        );
    }
}

// Plausible defect: a probe hit's diffuse-only light (surface_direct_diffuse,
// which surface_ray.wgsl's probe_hit_light takes) drifting from the light
// every receiver takes at LightSample.specular 0 (surface_direct_light):
// a rectangle's form factor, horizon clip or micro-shadow, a transmitted
// lobe or a layer's dimming taken differently. The oracle is
// surface_direct_light itself, which the probe hit's light must equal
// exactly, over rectangle and point lights, both sides of a transmitting
// surface, coats, sheens and occlusion.
#[test]
fn a_diffuse_only_light_is_the_direct_light_without_its_specular() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let lights = [
        rect(Vec3::new(0., 3., 0.), Vec3::NEG_Y, Vec3::X, 2., 0.5),
        rect(
            Vec3::new(0.4, 2.5, -0.3),
            Vec3::new(0.3, -1., 0.2),
            Vec3::new(0.1, 0.2, 1.),
            4.,
            0.3,
        ),
        rect(
            Vec3::new(0., 1.2, 0.),
            Vec3::new(0., -1., 0.1),
            Vec3::Z,
            3.,
            3.,
        ),
        Light {
            position: Vec3::new(-0.5, 2., 0.4),
            shape: LightShape::Point { radius: 0.2 },
            intensity: 40.,
            range: 100.,
            casts_shadow: false,
            ..Default::default()
        },
    ];
    let mut scene = Scene::new(&device, &queue);
    for light in lights {
        scene.add_light(&device, &queue, light).unwrap();
    }
    let mut cases: Vec<[[f32; 4]; 5]> = Vec::new();
    for light in 0..lights.len() {
        for position in [Vec3::ZERO, Vec3::new(1.5, 0., 0.8)] {
            // Facing the lights, tilted toward their horizon, and away from
            // them.
            for normal in [
                Vec3::Y,
                tilted(DVec3::Y, DVec3::new(1., 0., 0.3), 1.2).as_vec3(),
                Vec3::NEG_Y,
            ] {
                let view = tilted(normal.as_dvec3(), DVec3::new(-0.4, 0., 1.), 0.6).as_vec3();
                for (coat, transmitted, occlusion, sheen) in [
                    (0., 0., 1., 0.),
                    (1., 0., 0.5, 0.),
                    (0., 0.8, 1., 0.),
                    (1., 0.8, 0.5, 0.6),
                    (0., 0., 0.7, 0.6),
                ] {
                    cases.push([
                        normal.extend(0.6).to_array(),
                        view.extend(0.3).to_array(),
                        position.extend(light as f32).to_array(),
                        [0.04, 0.8, coat, 0.05],
                        [transmitted, occlusion, sheen, 0.],
                    ]);
                }
            }
        }
    }
    let observation = r#"
struct Case { n:vec4<f32>,v:vec4<f32>,p:vec4<f32>,f:vec4<f32>,t:vec4<f32> }
@group(0) @binding(3) var<storage,read> cases:array<Case>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(64) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {
 if id.x>=arrayLength(&cases) { return; }
 let c=cases[id.x];
 var surface:Surface;
 surface.position=c.p.xyz;
 surface.normal=c.n.xyz;
 surface.geometry_normal=c.n.xyz;
 surface.coat_normal=c.n.xyz;
 surface.view=c.v.xyz;
 surface.roughness=c.n.w;
 surface.coat=c.f.z;
 surface.coat_roughness=c.v.w;
 surface.dielectric_f0=vec3(c.f.x);
 surface.specular=1.;
 surface.occlusion=c.t.y;
 surface.sheen=vec3(c.t.z);
 surface.sheen_roughness=.5;
 surface.base=vec4(vec3(c.f.y),1.);
 surface.diffuse_transmission=c.t.x;
 surface.diffuse_transmission_color=vec3(1.);
 let reflectance=surface_reflectance(surface,surface_dfg(specular_nv(surface.normal,surface.view),surface.roughness));
 var light=scene_light_sample(u32(c.p.w),c.p.xyz,c.n.xyz,c.n.xyz,c.n.xyz,vec2(0.),SHADOW_RECEIVER_PROBE_HIT,surface_transmits(surface),c.p.xyz,0.,vec3(0.),vec3(0.));
 light.specular=0.;
 result[2u*id.x]=vec4(surface_direct_diffuse(surface,reflectance,light),0.);
 result[2u*id.x+1u]=vec4(surface_direct_light(surface,reflectance,light),0.);
}
"#;
    let rows = crate::test_support::observe_surface(
        &device,
        &queue,
        &scene,
        bytemuck::cast_slice(&cases),
        observation,
        cases.len().div_ceil(64) as u32,
        2 * cases.len(),
    );
    let mut lit = 0;
    for (case, pair) in cases.iter().zip(rows.chunks(2)) {
        let (diffuse, direct) = (pair[0], pair[1]);
        assert_eq!(
            diffuse.map(f32::to_bits),
            direct.map(f32::to_bits),
            "{case:?}: {diffuse:?} against {direct:?}"
        );
        lit += usize::from(direct[1] > 0.);
    }
    // Most cases face a light or pass one's light through, so the
    // comparison is not of zeros.
    assert!(lit >= cases.len() / 2, "only {lit} of {} lit", cases.len());
}
