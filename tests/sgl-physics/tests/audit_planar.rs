//! Audit of planar bumps (#924, physics.md 20), written from the contract:
//! typed outcomes checked against the shapes' own definitions sampled
//! along the motion the contract describes, `advance` against the physical
//! laws and the shapes in `f64`, and hostile bodies. Every expected value
//! comes from geometry worked here or a sentence of the contract, never
//! from the crate. Runs natively and in a wasm runtime.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines
)]

mod audit_support;

use audit_support::Rng;
use audit_support::flat::{self, P, Placed, length, place, separation};
use sgl_core::math::Vec2;
use sgl_physics::planar::{self, Body, Contact, Motion, Settings, Toi};
use sgl_physics::{Convex, Shape};
use wasm_bindgen_test::wasm_bindgen_test;

fn v2(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

/// A random 2D shape of play size: a box, a ball, a capsule turned any
/// way, or a convex polygon of three to eight vertices.
fn shape(rng: &mut Rng) -> Shape<Vec2> {
    match rng.below(4) {
        0 => Shape::Box {
            half: v2(rng.range(0.3, 1.5), rng.range(0.3, 1.0)),
        },
        1 => Shape::Ball {
            radius: rng.range(0.2, 1.0),
        },
        2 => Shape::Capsule {
            half_axis: v2(rng.range(-0.8, 0.8), rng.range(-0.8, 0.8)),
            radius: rng.range(0.1, 0.5),
        },
        _ => {
            let count = rng.int(3, 8) as usize;
            let radius = rng.range(0.4, 1.0);
            let step = core::f32::consts::TAU / count as f32;
            let points: Vec<Vec2> = (0..count)
                .map(|i| {
                    let angle = step * (i as f32 + rng.range(0.0, 0.45));
                    v2(angle.cos(), angle.sin()) * radius
                })
                .collect();
            Shape::Convex(Convex::polygon(&points, 1.0, 0.0))
        }
    }
}

fn heading(rng: &mut Rng) -> Vec2 {
    let angle = rng.range(-3.1, 3.1);
    v2(angle.cos(), angle.sin())
}

/// A free body of unit-order mass, with the inertia of its enclosing box.
fn body(rng: &mut Rng, id: u64, at: Vec2) -> Body {
    let shape = shape(rng);
    let mass = rng.range(0.5, 3.0);
    Body {
        id,
        shape,
        position: at,
        heading: heading(rng),
        velocity: rng.vector(-12.0, 12.0),
        spin: rng.range(-4.0, 4.0),
        inverse_mass: 1.0 / mass,
        inverse_inertia: planar::box_inverse_inertia(mass, shape.half_extents()),
    }
}

/// The unit rotation a heading names, in `f64` (physics.md 20: normalised
/// before use).
fn unit(h: Vec2) -> P {
    let q = flat::p(h);
    let l = length(q);
    (q.0 / l, q.1 / l)
}

/// The contract's turn of a heading by `angle` (physics.md 20, Turning):
/// `Box2D`'s normalised first-order step.
fn turned(q: P, angle: f64) -> P {
    let (c, s) = (q.0 - angle * q.1, q.1 + angle * q.0);
    let l = (c * c + s * s).sqrt();
    (c / l, s / l)
}

/// Where a body is at `t` of a motion, by the contract: its centre moves
/// straight, its heading is the normalised blend of its start and end.
fn at(body: &Body, motion: Motion, t: f64) -> Placed {
    let q0 = unit(body.heading);
    let q1 = turned(q0, f64::from(motion.turn));
    let blend = flat::add(flat::scale(q0, 1.0 - t), flat::scale(q1, t));
    let l = length(blend);
    let centre = flat::add(
        flat::p(body.position),
        flat::scale(flat::p(motion.translation), t),
    );
    place(&body.shape, centre, (blend.0 / l, blend.1 / l))
}

/// The contract's slop for a pair (physics.md 19 and 20): a hundredth of
/// the smaller shape's extent (its largest half-extent), at most a quarter
/// of the smaller radius. The rounding floor is far below it at these
/// sizes.
fn slop(a: &Shape<Vec2>, b: &Shape<Vec2>) -> f64 {
    let extent = |s: &Shape<Vec2>| {
        let h = s.half_extents();
        f64::from(h.x.max(h.y))
    };
    let radius = |s: &Shape<Vec2>| match *s {
        Shape::Ball { radius } | Shape::Capsule { radius, .. } => f64::from(radius),
        _ => 0.0,
    };
    let mut out = extent(a).min(extent(b)) / 100.0;
    for r in [radius(a), radius(b)] {
        if r > 0.0 {
            out = out.min(r / 4.0);
        }
    }
    out
}

/// Defect: a heading of a sound direction that the planar functions take
/// for none, so the body is left out of every impact (or one whose length
/// overflows read as unsound), because its length is found by squaring
/// first. Oracle: physics.md 12 (every direction is normalised by
/// dividing by its largest component before squaring, so neither
/// underflow nor overflow occurs) and 20 (a heading is normalised before
/// use; only one with no direction occupies nothing). A heading scaled by
/// any finite factor names the same direction: a scene whose car heads
/// along `(1e-30, 0)`, `(2, 0)` or `(3e38, 0)` moves as the one heading
/// along `(1, 0)`, and one heading along `(3e38, 3e38)` or `(1e-30,
/// 1e-30)` as the one heading along `(1, 1)`, bit for bit, impacts
/// included.
#[wasm_bindgen_test(unsupported = test)]
fn a_heading_of_any_finite_length_is_a_direction() {
    let car = |heading: Vec2| Body {
        id: 1,
        shape: Shape::Box { half: v2(2.0, 1.0) },
        position: v2(0.0, 0.0),
        heading,
        velocity: v2(30.0, 0.0),
        spin: 0.5,
        inverse_mass: 1.0 / 1200.0,
        inverse_inertia: planar::box_inverse_inertia(1200.0, v2(2.0, 1.0)),
    };
    let parked = Body {
        id: 2,
        shape: Shape::Box { half: v2(2.0, 1.0) },
        position: v2(5.0, 0.5),
        heading: v2(1.0, 0.0),
        velocity: Vec2::ZERO,
        spin: 0.0,
        inverse_mass: 1.0 / 1500.0,
        inverse_inertia: planar::box_inverse_inertia(1500.0, v2(2.0, 1.0)),
    };
    let run = |heading: Vec2| {
        let mut bodies = [car(heading), parked];
        let impacts = planar::advance(&mut bodies, 0.1, &Settings::new(0.3, 0.5), |_, _| true);
        let toi = planar::time_of_impact(
            &car(heading),
            Motion::of(&car(heading), 0.1),
            &parked,
            Motion::of(&parked, 0.1),
        );
        // The heading out is normalised and turned: compare its direction.
        let out = bodies.map(|b| (b.position, unit(b.heading), b.velocity, b.spin));
        format!("{out:?} {impacts:?} {toi:?}")
    };
    let along_x = run(v2(1.0, 0.0));
    assert!(
        along_x.contains("Impact"),
        "the scene has an impact: {along_x}"
    );
    for scaled in [v2(1e-30, 0.0), v2(2.0, 0.0), v2(3e38, 0.0)] {
        assert_eq!(run(scaled), along_x, "heading {scaled}");
    }
    let diagonal = run(v2(1.0, 1.0));
    for scaled in [v2(3e38, 3e38), v2(1e-30, 1e-30)] {
        assert_eq!(run(scaled), diagonal, "heading {scaled}");
    }
}

/// Defect: a typed outcome that hides a contact: `Separated` for bodies
/// that come within the band, a `Hit` whose bodies are not within the
/// band at its fraction or that passed a deeper contact before it, a
/// `Failed` not clear before its fraction, or `Overlapping` for bodies
/// apart. Oracle: the shapes' own definitions in `f64` sampled along the
/// motion the contract describes (physics.md 20: the centre moves
/// straight, the heading is the normalised blend of its start and end,
/// turned by `Box2D`'s step), and its sentences: contact is the surfaces
/// within 0.75 to 1.25 slops; bodies within 1.25 slops at the start hit
/// at zero; a contact deeper than half a slop is found; `Failed` is clear
/// up to its fraction; `Overlapping` is cores or surfaces overlapping at
/// the start. 300 seeded pairs of every shape, moving up to 12 units and
/// turning up to 1.5 radians each.
#[wasm_bindgen_test(unsupported = test)]
fn a_time_of_impact_never_hides_a_contact() {
    const SAMPLES: usize = 400;
    let mut rng = Rng::new(0x0924_2001);
    let mut kinds = [0usize; 4];
    for case in 0..300 {
        let (at_a, at_b) = (rng.vector(-3.0, 3.0), rng.vector(-3.0, 3.0));
        let a = body(&mut rng, 1, at_a);
        let b = body(&mut rng, 2, at_b);
        let motion = |rng: &mut Rng| Motion {
            translation: rng.vector(-12.0, 12.0),
            turn: rng.range(-1.5, 1.5),
        };
        let (ma, mb) = (motion(&mut rng), motion(&mut rng));
        let slop = slop(&a.shape, &b.shape);
        // f32 positions and headings round at about 1e-6 here.
        let tol = 2e-5;
        let gap = |t: f64| separation(&at(&a, ma, t), &at(&b, mb, t));
        let least_before = |end: f64| {
            (0..=SAMPLES)
                .map(|i| end * i as f64 / SAMPLES as f64)
                .map(gap)
                .fold(f64::INFINITY, f64::min)
        };
        let start = gap(0.0);
        let found = planar::time_of_impact(&a, ma, &b, mb);
        let why = || format!("case {case}: {a:?} {ma:?} {b:?} {mb:?}: {found:?}, start {start}");
        match found {
            Toi::Separated => {
                kinds[0] += 1;
                assert!(start > 1.25 * slop - tol, "{}", why());
                assert!(least_before(1.0) > 0.25 * slop, "{}", why());
            }
            Toi::Hit { fraction, contact } => {
                kinds[1] += 1;
                let t = f64::from(fraction);
                assert!((0.0..=1.0).contains(&t), "{}", why());
                let there = gap(t);
                assert!(
                    there > 0.75 * slop - tol && there < 1.25 * slop + tol,
                    "{}: {there} apart, slop {slop}",
                    why()
                );
                assert!(least_before(t) > 0.25 * slop - tol, "{}", why());
                assert!(
                    (length(flat::p(contact.normal)) - 1.0).abs() < 1e-5,
                    "{}",
                    why()
                );
            }
            Toi::Failed { fraction, .. } => {
                kinds[2] += 1;
                assert!(least_before(f64::from(fraction)) > -tol, "{}", why());
            }
            Toi::Overlapping => {
                kinds[3] += 1;
                assert!(start < tol, "{}", why());
            }
        }
        if start < -tol {
            assert_eq!(found, Toi::Overlapping, "{}", why());
        }
    }
    assert!(
        kinds[0] >= 30 && kinds[1] >= 30 && kinds[3] >= 10,
        "outcomes (separated, hit, failed, overlapping): {kinds:?}"
    );
}

/// Kinetic energy, linear momentum and mass-weighted position of free
/// bodies, in `f64`.
fn totals(bodies: &[Body]) -> (f64, P, P) {
    let mut energy = 0.0;
    let mut momentum = (0.0, 0.0);
    let mut weighted = (0.0, 0.0);
    for b in bodies {
        let m = 1.0 / f64::from(b.inverse_mass);
        let i = 1.0 / f64::from(b.inverse_inertia);
        let v = flat::p(b.velocity);
        let w = f64::from(b.spin);
        energy += 0.5 * m * flat::dot(v, v) + 0.5 * i * w * w;
        momentum = flat::add(momentum, flat::scale(v, m));
        weighted = flat::add(weighted, flat::scale(flat::p(b.position), m));
    }
    (energy, momentum, weighted)
}

/// A random scene of `n` free bodies scattered over a small arena, so
/// several meet within a step.
fn scene(rng: &mut Rng, n: u64) -> Vec<Body> {
    (0..n)
        .map(|id| {
            let at = rng.vector(-6.0, 6.0);
            body(rng, id * 3 + 1, at)
        })
        .collect()
}

/// Defect: an `advance` that makes or loses momentum (an impulse applied
/// to one body only, or twice), that adds energy, or whose separation is
/// not split by inverse mass, so the pile drifts. Oracle: the physical
/// laws in `f64` and physics.md 20 (only bumps change velocities, each
/// keeping momentum and never adding energy at restitution at most 1;
/// keeping it at 1 without friction; the separation is split by inverse
/// mass). So over a step: total momentum is kept, kinetic energy never
/// grows (and is kept at restitution 1 without friction), and the
/// mass-weighted centre moves by the total momentum times the step,
/// whatever the impacts and pushes. 40 seeded scenes of eight bodies.
#[wasm_bindgen_test(unsupported = test)]
fn advance_keeps_momentum_and_the_centre_of_mass_and_adds_no_energy() {
    let mut rng = Rng::new(0x0924_2002);
    let mut bumped = 0;
    for case in 0..40 {
        let mut bodies = scene(&mut rng, 8);
        let elastic = case % 3 == 0;
        let settings = if elastic {
            Settings::new(1.0, 0.0)
        } else {
            Settings::new(rng.range(0.0, 1.0), rng.range(0.0, 1.2))
        };
        let dt = 0.25;
        let (e0, p0, x0) = totals(&bodies);
        let impacts = planar::advance(&mut bodies, dt, &settings, |_, _| true);
        bumped += impacts.len();
        let (e1, p1, x1) = totals(&bodies);
        let speed = bodies
            .iter()
            .map(|b| length(flat::p(b.velocity)) / f64::from(b.inverse_mass))
            .sum::<f64>()
            .max(1.0);
        let why = || format!("case {case}: {} impacts, {settings:?}", impacts.len());
        assert!(
            length(flat::sub(p1, p0)) < 1e-5 * speed,
            "momentum: {}",
            why()
        );
        assert!(
            e1 <= e0 * (1.0 + 1e-5),
            "energy grew {e0} -> {e1}: {}",
            why()
        );
        if elastic {
            assert!(
                (e1 - e0).abs() <= 1e-5 * e0,
                "energy {e0} -> {e1}: {}",
                why()
            );
        }
        let drift = flat::sub(x1, flat::add(x0, flat::scale(p0, f64::from(dt))));
        assert!(
            length(drift) < 1e-4 * speed,
            "centre drift {drift:?}: {}",
            why()
        );
    }
    assert!(bumped >= 40, "{bumped} impacts over the scenes");
}

/// Defect: an `advance` that reports its separation finished while it
/// leaves a pair overlapping (a pass that stops early, a push split the
/// wrong way, a manifold depth too short). Oracle: physics.md 20
/// (Guaranteed: when the separation ends before its cap, no pair overlaps
/// by more than rounding) and the shapes in `f64`. Whether the separation
/// ended before its cap is read without the crate's help: when a step
/// capped at 8 passes and one capped at 16 end bit-equal, passes 9 to 16
/// pushed nothing, so it ended before 16. Scenes of eight bodies packed
/// into a small arena, many overlapping at the start.
#[wasm_bindgen_test(unsupported = test)]
fn advance_leaves_nothing_overlapping_when_its_separation_ends_before_the_cap() {
    let mut rng = Rng::new(0x0924_2003);
    let mut checked = 0;
    for case in 0..40 {
        let start: Vec<Body> = (0..8)
            .map(|id| {
                let at = rng.vector(-2.5, 2.5);
                body(&mut rng, id + 1, at)
            })
            .collect();
        let run = |passes: usize| {
            let mut bodies = start.clone();
            let settings = Settings {
                max_separation_passes: passes,
                ..Settings::new(0.2, 0.4)
            };
            planar::advance(&mut bodies, 1.0 / 60.0, &settings, |_, _| true);
            bodies
        };
        let (eight, sixteen) = (run(8), run(16));
        if eight != sixteen {
            continue;
        }
        checked += 1;
        let placed: Vec<Placed> = sixteen
            .iter()
            .map(|b| place(&b.shape, flat::p(b.position), unit(b.heading)))
            .collect();
        for i in 0..placed.len() {
            for j in i + 1..placed.len() {
                let largest = flat::largest(&placed[i]).max(flat::largest(&placed[j]));
                let rounding = 64.0 * f64::from(f32::EPSILON) * largest.max(1.0);
                let gap = separation(&placed[i], &placed[j]);
                assert!(
                    gap > -rounding,
                    "case {case}: bodies {} and {} overlap by {}",
                    sixteen[i].id,
                    sixteen[j].id,
                    -gap
                );
            }
        }
    }
    assert!(checked >= 25, "{checked} scenes ended their separation");
}

/// Bodies the contract says occupy nothing (physics.md 20, Bodies): a
/// non-finite number anywhere, a negative inverse mass or inertia, a
/// heading with no direction, a shape that occupies nothing.
fn unsound(at: Vec2) -> Vec<Body> {
    let good = Body {
        id: 7,
        shape: Shape::Box { half: v2(1.0, 0.5) },
        position: at,
        heading: v2(1.0, 0.0),
        velocity: v2(-20.0, 0.0),
        spin: 1.0,
        inverse_mass: 1.0,
        inverse_inertia: 1.0,
    };
    vec![
        Body {
            inverse_mass: -1.0,
            ..good
        },
        Body {
            inverse_inertia: -0.5,
            ..good
        },
        Body {
            inverse_mass: f32::INFINITY,
            ..good
        },
        Body {
            inverse_inertia: f32::NAN,
            ..good
        },
        Body {
            position: v2(f32::NAN, at.y),
            ..good
        },
        Body {
            velocity: v2(0.0, f32::INFINITY),
            ..good
        },
        Body {
            spin: f32::NEG_INFINITY,
            ..good
        },
        Body {
            heading: Vec2::ZERO,
            ..good
        },
        Body {
            heading: v2(f32::NAN, 1.0),
            ..good
        },
        Body {
            shape: Shape::Ball { radius: -0.5 },
            ..good
        },
        Body {
            shape: Shape::Box {
                half: v2(1.0, -0.1),
            },
            ..good
        },
        Body {
            shape: Shape::Capsule {
                half_axis: v2(f32::NAN, 0.0),
                radius: 0.5,
            },
            ..good
        },
    ]
}

/// Defect: an unsound body that moves, is bumped, pushes another or is
/// pushed, or a planar function that panics on one. Oracle: physics.md 20
/// (such a body occupies nothing: every planar function leaves it as it is
/// and meets nothing with it). So a scene with one is, for the other
/// bodies, bit-equal to the scene without it, and it comes out bit-equal
/// to how it went in; `time_of_impact` says `Separated`, `manifold`
/// `None`, and `bump` changes nothing. The unsound body sits right in the
/// others' path and inside one of them.
#[wasm_bindgen_test(unsupported = test)]
fn an_unsound_body_is_left_as_it_is_and_meets_nothing() {
    let others = [
        Body {
            id: 1,
            shape: Shape::Ball { radius: 0.5 },
            position: v2(-2.0, 0.0),
            heading: v2(1.0, 0.0),
            velocity: v2(20.0, 0.0),
            spin: 0.0,
            inverse_mass: 1.0,
            inverse_inertia: 2.0,
        },
        Body {
            id: 9,
            shape: Shape::Box { half: v2(0.5, 0.5) },
            position: v2(2.0, 0.2),
            heading: v2(0.0, 1.0),
            velocity: v2(-10.0, 0.0),
            spin: -2.0,
            inverse_mass: 0.5,
            inverse_inertia: 1.0,
        },
    ];
    let settings = Settings::new(0.5, 0.5);
    let mut alone = others;
    let alone_impacts = planar::advance(&mut alone, 0.2, &settings, |_, _| true);
    assert!(!alone_impacts.is_empty(), "the others meet");
    for hostile in unsound(v2(0.0, 0.0)) {
        let mut bodies = vec![others[0], hostile, others[1]];
        let impacts = planar::advance(&mut bodies, 0.2, &settings, |_, _| true);
        let why = format!("{hostile:?}");
        assert_eq!(format!("{:?}", bodies[1]), format!("{hostile:?}"), "{why}");
        assert_eq!((bodies[0], bodies[2]), (alone[0], alone[1]), "{why}");
        assert_eq!(impacts, alone_impacts, "{why}");
        let toi = planar::time_of_impact(
            &hostile,
            Motion::of(&others[0], 0.2),
            &others[0],
            Motion::of(&others[0], 0.2),
        );
        assert_eq!(toi, Toi::Separated, "{why}");
        assert_eq!(planar::manifold(&hostile, &others[0]), None, "{why}");
        assert_eq!(planar::manifold(&others[0], &hostile), None, "{why}");
        let contact = Contact {
            point: v2(-1.0, 0.0),
            normal: v2(1.0, 0.0),
        };
        let bump = planar::bump(&others[0], &hostile, contact, 0.5, 0.5);
        assert_eq!(
            (bump.velocity_a, bump.spin_a, bump.normal_impulse),
            (others[0].velocity, others[0].spin, 0.0),
            "{why}"
        );
    }
}

/// Defect: an `advance` whose work or result runs away when many bodies
/// share one point (a spawn bug in a game): a loop past its caps, a
/// panic, or a non-finite body. Oracle: physics.md 20 (bounded work: at
/// most `(max_impacts + 1) n (n - 1) / 2` times of impact and
/// `max_separation_passes n (n - 1) / 2` manifolds; impacts in time order,
/// lower id first, at most `max_impacts`). 120 boxes, balls and capsules
/// at one point, half of them moving, come out finite, with their impacts
/// in order, within the caps.
#[wasm_bindgen_test(unsupported = test)]
fn a_hundred_bodies_at_one_point_end_finite_within_the_caps() {
    let mut rng = Rng::new(0x0924_2004);
    let mut bodies: Vec<Body> = (0..120)
        .map(|id| {
            let mut b = body(&mut rng, id, v2(4.0, -3.0));
            if id % 2 == 0 {
                b.velocity = Vec2::ZERO;
                b.spin = 0.0;
            }
            b
        })
        .collect();
    let settings = Settings::new(0.5, 0.5);
    let impacts = planar::advance(&mut bodies, 1.0 / 60.0, &settings, |_, _| true);
    assert!(impacts.len() <= settings.max_impacts, "{}", impacts.len());
    for pair in impacts.windows(2) {
        assert!(pair[0].time <= pair[1].time, "{pair:?}");
    }
    for impact in &impacts {
        assert!(impact.a < impact.b, "{impact:?}");
        assert!((0.0..=1.0).contains(&impact.time), "{impact:?}");
    }
    for b in &bodies {
        let finite = [
            b.position.x,
            b.position.y,
            b.velocity.x,
            b.velocity.y,
            b.spin,
        ]
        .iter()
        .all(|v| v.is_finite());
        assert!(finite && length(flat::p(b.heading)) > 0.5, "{b:?}");
    }
}

/// Defect: two bodies with no direction between them (two balls whose
/// centres coincide, a ball on a capsule's segment) that `advance` never
/// separates, because their manifold's normal is zero, though it reports
/// its separation finished. Oracle: physics.md 20 (when the separation
/// ends before its cap, no pair overlaps; a pair with no direction between
/// them is pushed apart along +x, the one first in body order toward −x;
/// a shuffled slice gives the same bodies, bit for bit), with overlap
/// judged by the shapes' own definitions in `f64`. Each pair at rest at one
/// point, the capsule lying along x so a push of the balls' radii alone
/// does not clear it, ends apart, the lower id on the −x side, and the
/// same with the slice reversed.
#[wasm_bindgen_test(unsupported = test)]
fn bodies_at_one_point_end_apart_along_x() {
    let at = v2(4.0, -3.0);
    let ball = |id: u64, radius: f32| Body {
        id,
        shape: Shape::Ball { radius },
        position: at,
        heading: v2(1.0, 0.0),
        velocity: Vec2::ZERO,
        spin: 0.0,
        inverse_mass: 1.0,
        inverse_inertia: 1.0,
    };
    let capsule = |id: u64| Body {
        shape: Shape::Capsule {
            half_axis: v2(1.5, 0.0),
            radius: 0.25,
        },
        inverse_mass: 0.5,
        ..ball(id, 0.0)
    };
    let pairs = [
        [ball(3, 0.5), ball(8, 0.5)],
        [ball(3, 0.5), ball(8, 0.2)],
        [ball(3, 0.4), capsule(8)],
        [capsule(3), ball(8, 0.4)],
    ];
    for pair in pairs {
        let mut bodies = pair;
        let impacts = planar::advance(&mut bodies, 1.0 / 60.0, &Settings::new(0.5, 0.5), |_, _| {
            true
        });
        assert!(impacts.is_empty(), "{impacts:?}");
        let placed = bodies.map(|b| place(&b.shape, flat::p(b.position), unit(b.heading)));
        let gap = separation(&placed[0], &placed[1]);
        assert!(
            gap > 0.0,
            "{pair:?} ends overlapping by {}: {bodies:?}",
            -gap
        );
        assert!(bodies[0].position.x < bodies[1].position.x, "{bodies:?}");
        assert_eq!(bodies[0].position.y, at.y, "{bodies:?}");
        assert_eq!(bodies[1].position.y, at.y, "{bodies:?}");
        let mut reversed = [pair[1], pair[0]];
        planar::advance(
            &mut reversed,
            1.0 / 60.0,
            &Settings::new(0.5, 0.5),
            |_, _| true,
        );
        assert_eq!([reversed[1], reversed[0]], bodies);
    }
}

/// Whether every number a body carries is finite and its heading is unit
/// to a few units in the last place, measured in `f64` (physics.md 12 and
/// 20: a heading is normalised to within a few units in the last place).
fn finite_and_unit(b: &Body) -> bool {
    let numbers = [
        b.position.x,
        b.position.y,
        b.velocity.x,
        b.velocity.y,
        b.heading.x,
        b.heading.y,
        b.spin,
    ];
    let heading = length(flat::p(b.heading));
    numbers.iter().all(|v| v.is_finite()) && (heading - 1.0).abs() <= 4.0 * f64::from(f32::EPSILON)
}

/// Defect: a turn that overflows before it is normalised, so a body
/// spinning fast enough ends with heading `(0, 0)` and from then on
/// occupies nothing. Oracle: physics.md 20 (a heading stays a unit
/// direction for any finite spin and step; a turn of `angle` turns by
/// `atan(angle)`, worked in `f64` here). A ball heading along x with
/// spin `1e30` advanced by `1/60` turns by all but a quarter turn: its
/// heading is `(c, s) / |(c, s)|` of `(1, 1e30 / 60)`, and it still meets
/// a ball laid over it.
#[wasm_bindgen_test(unsupported = test)]
fn a_heading_turned_by_a_huge_spin_stays_unit() {
    let spinning = Body {
        id: 1,
        shape: Shape::Box { half: v2(1.0, 0.5) },
        position: v2(0.0, 0.0),
        heading: v2(1.0, 0.0),
        velocity: Vec2::ZERO,
        spin: 1e30,
        inverse_mass: 1.0,
        inverse_inertia: 1.0,
    };
    let dt = 1.0f32 / 60.0;
    let mut bodies = [spinning];
    planar::advance(&mut bodies, dt, &Settings::new(0.5, 0.5), |_, _| true);
    let after = bodies[0];
    let expected = turned((1.0, 0.0), f64::from(spinning.spin * dt));
    let heading = flat::p(after.heading);
    assert!(finite_and_unit(&after), "{after:?}");
    assert!(
        (heading.0 - expected.0).abs() <= 1e-7 && (heading.1 - expected.1).abs() <= 1e-7,
        "{heading:?} against {expected:?}"
    );
    assert_eq!(after.position, spinning.position);
    let over = Body {
        id: 2,
        shape: Shape::Ball { radius: 0.25 },
        position: v2(0.0, 0.8),
        spin: 0.0,
        ..spinning
    };
    // Turned to stand along y, the box reaches 1 up, through the ball.
    let met = planar::manifold(&after, &over).expect("the turned box occupies its place");
    assert!(met.depth > 0.0, "{met:?}");
}

/// Defect: a body whose motion is near the top of `f32` makes a bump
/// overflow, and the overflow reaches the body it meets: the audit's
/// reproduction left a well-formed ball's position NaN. Oracle: physics.md
/// 20 (every planar function answers finitely for finite inputs; a body
/// whose own step `f32` cannot hold is left as it was and takes no part,
/// and no other body is made non-finite by it). A ball moving at `3e38`
/// meets well-formed balls ahead of and beside it, advanced by `0.25`, and
/// two balls at one point ride together to the top of `f32`: every body
/// ends finite with a unit heading, and the impacts are finite.
#[wasm_bindgen_test(unsupported = test)]
fn a_body_near_the_top_of_f32_makes_no_other_non_finite() {
    let ball = Body {
        id: 1,
        shape: Shape::Ball { radius: 0.5 },
        position: v2(0.0, 0.0),
        heading: v2(1.0, 0.0),
        velocity: v2(3e38, 0.0),
        spin: 0.0,
        inverse_mass: 1.0,
        inverse_inertia: 1.0,
    };
    for at in [v2(1.0, 0.0), v2(2.0, 0.0), v2(5.0, 0.3), v2(0.0, 5.0)] {
        let well_formed = Body {
            id: 2,
            position: at,
            velocity: v2(1.0, 0.0),
            ..ball
        };
        let mut bodies = [ball, well_formed];
        let impacts = planar::advance(&mut bodies, 0.25, &Settings::new(0.5, 0.5), |_, _| true);
        for b in &bodies {
            assert!(finite_and_unit(b), "beside {at}: {b:?}");
        }
        for i in &impacts {
            let numbers = [i.point.x, i.point.y, i.normal.x, i.normal.y, i.impulse];
            assert!(numbers.iter().all(|v| v.is_finite()), "{i:?}");
        }
    }
    // Two balls riding together to the top of `f32`, at one point: their
    // separation's push is not something `f32` can hold there.
    let riding = Body {
        velocity: v2(f32::MAX, 0.0),
        ..ball
    };
    let mut bodies = [riding, Body { id: 2, ..riding }];
    planar::advance(&mut bodies, 1.0, &Settings::new(0.5, 0.5), |_, _| true);
    for b in &bodies {
        assert!(finite_and_unit(b), "{b:?}");
    }
}

/// Defect: a body whose own step `f32` cannot hold (its motion, its
/// position plus its motion, its turn) that moves part way, turns to no
/// heading, or bumps the others with a non-finite motion. Oracle:
/// physics.md 20 (such a body is left exactly as it was for the step and
/// takes no part in it). So it comes out bit-equal to how it went in, and
/// the others bit-equal to the same step without it, though it sits in
/// their path.
#[wasm_bindgen_test(unsupported = test)]
fn a_body_whose_step_f32_cannot_hold_is_left_as_it_was() {
    let others = [
        Body {
            id: 1,
            shape: Shape::Ball { radius: 0.5 },
            position: v2(-2.0, 0.0),
            heading: v2(1.0, 0.0),
            velocity: v2(20.0, 0.0),
            spin: 0.0,
            inverse_mass: 1.0,
            inverse_inertia: 2.0,
        },
        Body {
            id: 9,
            shape: Shape::Box { half: v2(0.5, 0.5) },
            position: v2(2.0, 0.2),
            heading: v2(0.0, 1.0),
            velocity: v2(-10.0, 0.0),
            spin: -2.0,
            inverse_mass: 0.5,
            inverse_inertia: 1.0,
        },
    ];
    let dt = 2.0;
    let settings = Settings::new(0.5, 0.5);
    let mut alone = others;
    let alone_impacts = planar::advance(&mut alone, dt, &settings, |_, _| true);
    assert!(!alone_impacts.is_empty(), "the others meet");
    let base = Body {
        id: 5,
        shape: Shape::Box { half: v2(1.0, 0.5) },
        position: v2(0.0, 0.0),
        heading: v2(1.0, 0.0),
        velocity: Vec2::ZERO,
        spin: 0.0,
        inverse_mass: 1.0,
        inverse_inertia: 1.0,
    };
    let hostile = [
        // Its motion overflows.
        Body {
            velocity: v2(0.0, f32::MAX),
            ..base
        },
        // Its turn overflows.
        Body {
            spin: -f32::MAX,
            ..base
        },
        // Its end is past `f32`.
        Body {
            position: v2(0.0, 2e38),
            velocity: v2(0.0, 1e38),
            ..base
        },
    ];
    for hostile in hostile {
        let mut bodies = [others[0], hostile, others[1]];
        let impacts = planar::advance(&mut bodies, dt, &settings, |_, _| true);
        assert_eq!(bodies[1], hostile);
        assert_eq!((bodies[0], bodies[2]), (alone[0], alone[1]), "{hostile:?}");
        assert_eq!(impacts, alone_impacts, "{hostile:?}");
    }
}

/// A value from `normal` or, one time in three, one of `hostile`.
fn hostile_or(rng: &mut Rng, normal: f32, hostile: &[f32]) -> f32 {
    if rng.chance(33) {
        rng.pick(hostile) * if rng.chance(50) { -1.0 } else { 1.0 }
    } else {
        normal
    }
}

/// Defect: any planar function that turns finite inputs into a non-finite
/// body, impact, outcome or bump, or a heading that stops being unit: an
/// overflow in a turn, a motion, a frame between two far bodies, a bump or
/// a separation. Oracle: physics.md 20 (every planar function answers
/// finitely for finite inputs; a heading stays unit for any finite spin
/// and step) and 12 (unit to a few units in the last place), measured in
/// `f64`. Groups of bodies near one hostile place, each with hostile
/// spins, velocities, masses and inertias up to `f32::MAX` and subnormal,
/// advanced by steps from a frame to ten seconds, and every pair through
/// `time_of_impact`, `manifold` and `bump`.
#[wasm_bindgen_test(unsupported = test)]
fn no_finite_body_ends_non_finite() {
    const HUGE: [f32; 6] = [1e20, 1e30, 1e38, 3e38, f32::MAX, 1e-40];
    let mut rng = Rng::new(0x0924_A001);
    for case in 0..200 {
        let near: Vec2 = rng.vector(-50.0, 50.0);
        let centre = v2(
            hostile_or(&mut rng, near.x, &HUGE),
            hostile_or(&mut rng, near.y, &HUGE),
        );
        let count = rng.int(2, 5) as u64;
        let mut bodies: Vec<Body> = (0..count)
            .map(|id| {
                let mut b = body(&mut rng, id, centre);
                b.position = centre + rng.vector::<Vec2>(-2.0, 2.0);
                if rng.chance(20) {
                    b.position.x = hostile_or(&mut rng, b.position.x, &HUGE);
                }
                b.velocity = v2(
                    hostile_or(&mut rng, b.velocity.x, &HUGE),
                    hostile_or(&mut rng, b.velocity.y, &HUGE),
                );
                b.spin = hostile_or(&mut rng, b.spin, &HUGE);
                b.inverse_mass = hostile_or(&mut rng, b.inverse_mass, &HUGE).abs();
                b.inverse_inertia = hostile_or(&mut rng, b.inverse_inertia, &HUGE).abs();
                if rng.chance(10) {
                    b.inverse_mass = 0.0;
                }
                b
            })
            .collect();
        let dt = rng.pick(&[1.0 / 60.0, 0.25, 10.0]);
        let before = bodies.clone();
        let why = format!("case {case}: dt {dt} {before:?}");
        for a in &before {
            for b in &before {
                let toi = planar::time_of_impact(a, Motion::of(a, dt), b, Motion::of(b, dt));
                let contact = match toi {
                    Toi::Hit { fraction, contact }
                    | Toi::Failed {
                        fraction,
                        contact: Some(contact),
                    } => {
                        assert!((0.0..=1.0).contains(&fraction), "{toi:?} {why}");
                        Some(contact)
                    }
                    Toi::Failed {
                        fraction,
                        contact: None,
                    } => {
                        assert!((0.0..=1.0).contains(&fraction), "{toi:?} {why}");
                        None
                    }
                    _ => None,
                };
                if let Some(c) = contact {
                    let numbers = [c.point.x, c.point.y, c.normal.x, c.normal.y];
                    assert!(numbers.iter().all(|v| v.is_finite()), "{toi:?} {why}");
                }
                if let Some(m) = planar::manifold(a, b) {
                    let mut numbers = vec![m.normal.x, m.normal.y, m.depth];
                    numbers.extend(m.points().iter().flat_map(|p| [p.x, p.y]));
                    assert!(numbers.iter().all(|v| v.is_finite()), "{m:?} {why}");
                }
                let contact = Contact {
                    point: a.position,
                    normal: v2(1.0, 0.0),
                };
                let bump = planar::bump(a, b, contact, 0.5, 0.5);
                let numbers = [
                    bump.velocity_a.x,
                    bump.velocity_a.y,
                    bump.spin_a,
                    bump.velocity_b.x,
                    bump.velocity_b.y,
                    bump.spin_b,
                    bump.normal_impulse,
                    bump.friction_impulse,
                ];
                assert!(numbers.iter().all(|v| v.is_finite()), "{bump:?} {why}");
            }
        }
        let impacts = planar::advance(&mut bodies, dt, &Settings::new(0.5, 0.5), |_, _| true);
        for b in &bodies {
            let start = before.iter().find(|s| s.id == b.id).expect("same bodies");
            let unmoved = b == start;
            assert!(unmoved || finite_and_unit(b), "{b:?} {why}");
        }
        for i in &impacts {
            let numbers = [
                i.time, i.point.x, i.point.y, i.normal.x, i.normal.y, i.impulse,
            ];
            assert!(numbers.iter().all(|v| v.is_finite()), "{i:?} {why}");
        }
    }
}

/// A box of half-extents `half` and mass 1 heading along +x, or a fixed
/// one when `free` is false.
fn boxed(id: u64, half: Vec2, at: Vec2, velocity: Vec2, free: bool) -> Body {
    Body {
        id,
        shape: Shape::Box { half },
        position: at,
        heading: v2(1.0, 0.0),
        velocity,
        spin: 0.0,
        inverse_mass: if free { 1.0 } else { 0.0 },
        inverse_inertia: if free {
            planar::box_inverse_inertia(1.0, half)
        } else {
            0.0
        },
    }
}

/// Defect: a pair that overlaps at the start of a step and is closing is
/// never bumped (its time of impact answers `Overlapping`, which the step
/// passed over), so it keeps closing through the step and only its
/// positions are pushed apart. Oracle: physics.md 20 (an overlapping pair
/// that approaches at its manifold's contact is bumped where it stands, at
/// that instant; whatever still overlaps is then pushed a slop apart, split
/// by inverse mass; a shuffled slice gives the same, bit for bit) and a
/// head-on collision of equal masses worked by hand. Two boxes 2 by 1 of
/// mass 1 on the x axis, their centres 1.8 apart (0.2 deep), the first
/// moving at 3 toward the second at rest, for a tenth of a second. Their
/// faces meet flat on the axis, so nothing spins; the surfaces are at
/// x = 1 and x = 0.8, the contact midway at (0.9, 0) with the normal +x.
/// Without restitution both leave at 1.5 with an impulse of 1.5, move
/// 0.15, and are pushed 0.2 and a slop (a hundredth of the half-length,
/// 0.01) apart, half each: centres at 0.045 and 2.055. With restitution 1
/// they swap speeds with an impulse of 3: the first stays at 0, the second
/// moves 0.3 to 2.1, clear, so nothing is pushed.
#[wasm_bindgen_test(unsupported = test)]
fn an_overlapping_pair_that_approaches_is_bumped_where_it_stands() {
    let half = v2(1.0, 0.5);
    let start = [
        boxed(1, half, v2(0.0, 0.0), v2(3.0, 0.0), true),
        boxed(2, half, v2(1.8, 0.0), Vec2::ZERO, true),
    ];
    // Restitution, the speeds after, the impulse and the centres after.
    let cases = [
        (0.0, [1.5, 1.5], 1.5, [0.045, 2.055]),
        (1.0, [0.0, 3.0], 3.0, [0.0, 2.1]),
    ];
    for (restitution, speeds, impulse, centres) in cases {
        let settings = Settings::new(restitution, 0.5);
        let mut bodies = start;
        let impacts = planar::advance(&mut bodies, 0.1, &settings, |_, _| true);
        let why = format!("restitution {restitution}: {impacts:?}, {bodies:?}");
        assert_eq!(impacts.len(), 1, "{why}");
        let impact = impacts[0];
        assert_eq!((impact.a, impact.b, impact.time), (1, 2, 0.0), "{why}");
        assert!((impact.normal - v2(1.0, 0.0)).length() < 1e-6, "{why}");
        assert!((impact.point - v2(0.9, 0.0)).length() < 1e-5, "{why}");
        assert!((impact.impulse - impulse).abs() < 1e-5, "{why}");
        for (body, (speed, centre)) in bodies.iter().zip(speeds.into_iter().zip(centres)) {
            assert!((body.velocity - v2(speed, 0.0)).length() < 1e-5, "{why}");
            assert!((body.position - v2(centre, 0.0)).length() < 1e-5, "{why}");
            assert_eq!((body.spin, body.heading), (0.0, v2(1.0, 0.0)), "{why}");
        }
        let mut reversed = [start[1], start[0]];
        let again = planar::advance(&mut reversed, 0.1, &settings, |_, _| true);
        assert_eq!(again, impacts, "{why}");
        assert_eq!([reversed[1], reversed[0]], bodies, "{why}");
    }
}

/// Defect: a body that starts a step inside a thin wall and moving into it
/// (spawned there, or landing on it: `collide` turning true for a pair
/// already overlapping in the plane) crosses the wall's middle within the
/// step, so the separation pushes it out the far side still at speed: it
/// has passed through. Oracle: the wall is solid, and physics.md 20 (an
/// overlapping pair that approaches is bumped where it stands; a body with
/// zero inverse mass and inertia is never moved). A fixed rail 0.2 thick
/// along y and a car 2 long of mass 1 whose nose is 0.05 into the rail's
/// face, driving into it at 30, 80 and 200 a second, from either side, at
/// 60 steps a second: at 80 it would move 1.33, past the rail's middle.
/// The car is bumped at once, along the rail's face normal toward the car,
/// with the impulse that stops it (its mass times its speed), and ends on
/// the side it came from, clear of the rail, not moving into it. Then the
/// landing: an airborne car (`collide` false) crosses the rail's face
/// during one step and lands (`collide` true) in the next, and ends that
/// step on the side it came from.
#[wasm_bindgen_test(unsupported = test)]
fn a_fast_body_that_starts_in_a_thin_wall_does_not_come_out_the_far_side() {
    let settings = Settings::new(0.0, 0.0);
    let rail = boxed(1, v2(0.1, 5.0), Vec2::ZERO, Vec2::ZERO, false);
    for side in [-1.0f32, 1.0] {
        for speed in [30.0f32, 80.0, 200.0] {
            for y in [0.0f32, 1.7, -3.2] {
                let car = boxed(
                    2,
                    v2(1.0, 0.5),
                    v2(side * 1.05, y),
                    v2(-side * speed, 0.0),
                    true,
                );
                let mut bodies = [car, rail];
                let impacts = planar::advance(&mut bodies, 1.0 / 60.0, &settings, |_, _| true);
                let why = format!("side {side}, speed {speed}, y {y}: {impacts:?}, {bodies:?}");
                assert_eq!(impacts.len(), 1, "{why}");
                let impact = impacts[0];
                assert_eq!((impact.a, impact.b, impact.time), (1, 2, 0.0), "{why}");
                assert!((impact.normal - v2(side, 0.0)).length() < 1e-6, "{why}");
                assert!((impact.impulse - speed).abs() < 1e-4 * speed, "{why}");
                let after = bodies[0];
                // Its near face is beyond the rail's, on its own side.
                assert!(side * after.position.x - 1.0 > 0.1, "{why}");
                assert!(side * after.position.x - 1.0 < 0.1 + 0.02, "{why}");
                assert!(after.velocity.length() < 1e-4 * speed, "{why}");
                assert_eq!(bodies[1], rail, "{why}");
            }
        }
    }
    // Airborne at 80 a second from 2.3 short of the rail's middle: after
    // one step its nose is at 0.033, past the rail's near face at -0.1.
    let mut bodies = [
        boxed(2, v2(1.0, 0.5), v2(-2.3, 0.4), v2(80.0, 0.0), true),
        rail,
    ];
    let flown = planar::advance(&mut bodies, 1.0 / 60.0, &settings, |_, _| false);
    assert!(flown.is_empty(), "{flown:?}");
    assert!(
        bodies[0].position.x + 1.0 > -0.1 && bodies[0].position.x < 0.0,
        "{bodies:?}"
    );
    let landed = planar::advance(&mut bodies, 1.0 / 60.0, &settings, |_, _| true);
    assert_eq!(landed.len(), 1, "{landed:?}");
    assert_eq!(landed[0].time, 0.0, "{landed:?}");
    assert!(bodies[0].position.x + 1.0 < -0.1, "{bodies:?}");
    assert!(bodies[0].velocity.length() < 1e-2, "{bodies:?}");
}

/// Defect: an overlapping pair bumped though it is not closing (parting,
/// at rest, moving together, or sliding past), which would hold a pair the
/// separation is pushing apart, or turn its sliding into a bounce. Oracle:
/// physics.md 20 (a pair counts when it approaches at the contact; a bump
/// leaves a pair already parting unchanged; only bumps change velocities).
/// The boxes of the head-on case, 0.2 deep, at rest, parting, moving
/// together and sliding along their faces: no impact, every velocity and
/// spin as it was to the bit, and the pair a slop (0.01) apart in x after
/// the step, having moved by its own velocities and the push.
#[wasm_bindgen_test(unsupported = test)]
fn an_overlapping_pair_that_is_not_approaching_is_only_pushed_apart() {
    let half = v2(1.0, 0.5);
    let velocities = [
        (Vec2::ZERO, Vec2::ZERO),
        (v2(-2.0, 0.0), v2(1.0, 0.0)),
        (v2(4.0, 1.0), v2(4.0, 1.0)),
        (v2(0.0, 2.0), v2(0.0, -1.0)),
        (v2(1.0, 0.5), v2(1.5, 0.0)),
    ];
    for (first, second) in velocities {
        let start = [
            boxed(1, half, v2(0.0, 0.0), first, true),
            boxed(2, half, v2(1.8, 0.0), second, true),
        ];
        let mut bodies = start;
        let impacts = planar::advance(&mut bodies, 0.02, &Settings::new(0.5, 0.5), |_, _| true);
        let why = format!("{first:?}, {second:?}: {impacts:?}, {bodies:?}");
        assert!(impacts.is_empty(), "{why}");
        for (after, before) in bodies.iter().zip(&start) {
            assert_eq!(after.velocity, before.velocity, "{why}");
            assert_eq!((after.spin, after.heading), (0.0, v2(1.0, 0.0)), "{why}");
            let unpushed = before.position.y + before.velocity.y * 0.02;
            assert!((after.position.y - unpushed).abs() < 1e-6, "{why}");
        }
        // The faces are 2 apart when the boxes touch.
        let apart = f64::from(bodies[1].position.x) - f64::from(bodies[0].position.x) - 2.0;
        let parted = f64::from(second.x - first.x) * 0.02 - 0.2;
        let expected = if parted < 0.0 { 0.01 } else { parted };
        assert!((apart - expected).abs() < 1e-5, "{apart}: {why}");
    }
}

/// Defect: the bump of an overlapping pair worked from the wrong contact:
/// its normal, its point, or the instant, so a pair closing at an angle is
/// left closing, bounces along another line, or is bumped after it has
/// sunk further in. Oracle: two discs, whose contact is their line of
/// centres whatever their spins (the levers lie along the normal), worked
/// in `f64` from physics.md 20: the unit normal `n` from the first centre
/// to the second, the point midway between the surfaces on it, the closing
/// speed `c = (v_b - v_a) · n`; when `c` is negative the impulse is
/// `j = -(1 + e) c / (1 / m_a + 1 / m_b)` along `n` (no friction), at time
/// 0, and each leaves with `v ∓ j n / m` and its spin; when it is positive
/// nothing is bumped. Either way each centre then moves by its velocity for
/// the step,
/// and a pair still overlapping is pushed apart along its line of centres
/// to a slop apart (a hundredth of the smaller radius), split by inverse
/// mass. 300 seeded pairs of discs overlapping by a twentieth to a half of
/// the smaller radius, far from the origin too; those within a thousandth
/// of their speeds of neither closing nor parting are left out.
#[wasm_bindgen_test(unsupported = test)]
fn overlapping_discs_are_bumped_along_their_line_of_centres() {
    let mut rng = Rng::new(0x0991_2001);
    let (mut bumped, mut passed) = (0, 0);
    for case in 0..300 {
        let radii = [rng.range(0.3, 1.2), rng.range(0.3, 1.2)];
        let masses = [rng.range(0.5, 3.0), rng.range(0.5, 3.0)];
        let least = radii[0].min(radii[1]);
        let deep = rng.range(0.05, 0.5) * least;
        let origin: Vec2 = if case % 4 == 0 {
            rng.vector(-900.0, 900.0)
        } else {
            rng.vector(-5.0, 5.0)
        };
        let toward = heading(&mut rng);
        let centres = [origin, origin + toward * (radii[0] + radii[1] - deep)];
        let restitution = if case % 3 == 0 {
            0.0
        } else {
            rng.range(0.0, 1.0)
        };
        let dt = 1.0 / 60.0;
        let start: [Body; 2] = core::array::from_fn(|i| Body {
            id: 10 + i as u64,
            shape: Shape::Ball { radius: radii[i] },
            position: centres[i],
            heading: heading(&mut rng),
            velocity: rng.vector(-6.0, 6.0),
            spin: rng.range(-4.0, 4.0),
            inverse_mass: 1.0 / masses[i],
            inverse_inertia: planar::disc_inverse_inertia(masses[i], radii[i]),
        });

        // The contract, in `f64`, from the bodies as `f32` holds them.
        let at = start.map(|b| flat::p(b.position));
        let v = start.map(|b| flat::p(b.velocity));
        let r = start.map(|b| match b.shape {
            Shape::Ball { radius } => f64::from(radius),
            _ => unreachable!(),
        });
        let inverse = start.map(|b| f64::from(b.inverse_mass));
        let between = flat::sub(at[1], at[0]);
        let n = flat::scale(between, 1.0 / length(between));
        let closing = flat::dot(flat::sub(v[1], v[0]), n);
        let speeds = length(v[0]) + length(v[1]);
        if closing.abs() < 1e-3 * speeds {
            continue;
        }
        let j = if closing < 0.0 {
            -(1.0 + f64::from(restitution)) * closing / (inverse[0] + inverse[1])
        } else {
            0.0
        };
        let after = [
            flat::sub(v[0], flat::scale(n, j * inverse[0])),
            flat::add(v[1], flat::scale(n, j * inverse[1])),
        ];
        let mut ends = [
            flat::add(at[0], flat::scale(after[0], f64::from(dt))),
            flat::add(at[1], flat::scale(after[1], f64::from(dt))),
        ];
        let line = flat::sub(ends[1], ends[0]);
        let overlap = r[0] + r[1] - length(line);
        if overlap > 0.0 {
            let push = overlap + r[0].min(r[1]) / 100.0;
            let along = flat::scale(line, 1.0 / length(line));
            let total = inverse[0] + inverse[1];
            ends[0] = flat::sub(ends[0], flat::scale(along, push * inverse[0] / total));
            ends[1] = flat::add(ends[1], flat::scale(along, push * inverse[1] / total));
        }

        let settings = Settings::new(restitution, 0.0);
        let mut bodies = start;
        let impacts = planar::advance(&mut bodies, dt, &settings, |_, _| true);
        let why = format!("case {case}: closing {closing}, {impacts:?}, {start:?} -> {bodies:?}");
        // Rounding of `f32` at the bodies' coordinates and speeds.
        let far = f64::from(origin.x.abs().max(origin.y.abs())).max(1.0);
        let (near, fast) = (2e-6 * far.max(4.0), 1e-4);
        if closing < 0.0 {
            bumped += 1;
            assert_eq!(impacts.len(), 1, "{why}");
            let impact = impacts[0];
            assert_eq!((impact.a, impact.b, impact.time), (10, 11, 0.0), "{why}");
            assert!(length(flat::sub(flat::p(impact.normal), n)) < 1e-5, "{why}");
            let on_a = flat::add(at[0], flat::scale(n, r[0]));
            let on_b = flat::sub(at[1], flat::scale(n, r[1]));
            let midway = flat::scale(flat::add(on_a, on_b), 0.5);
            assert!(
                length(flat::sub(flat::p(impact.point), midway)) < near,
                "{why}"
            );
            assert!(
                (f64::from(impact.impulse) - j).abs() < 1e-4 * j.max(1.0),
                "{why}"
            );
        } else {
            passed += 1;
            assert!(impacts.is_empty(), "{why}");
        }
        for i in 0..2 {
            assert!(
                length(flat::sub(flat::p(bodies[i].velocity), after[i])) < fast,
                "{why}"
            );
            assert!((bodies[i].spin - start[i].spin).abs() < 1e-5, "{why}");
            assert!(
                length(flat::sub(flat::p(bodies[i].position), ends[i])) < near,
                "body {i} ends {:?}, not {:?}: {why}",
                bodies[i].position,
                ends[i]
            );
        }
    }
    assert!(
        bumped >= 80 && passed >= 80,
        "{bumped} bumped, {passed} not"
    );
}

/// The angular momentum of free bodies about the origin, in `f64`, with
/// each body where `at` puts it.
fn angular_momentum(bodies: &[Body], at: &[Body]) -> f64 {
    bodies
        .iter()
        .zip(at)
        .map(|(b, placed)| {
            let m = 1.0 / f64::from(b.inverse_mass);
            let i = 1.0 / f64::from(b.inverse_inertia);
            m * flat::cross(flat::p(placed.position), flat::p(b.velocity)) + i * f64::from(b.spin)
        })
        .sum()
}

/// Defect: the bump of an overlapping pair of any shapes applied with
/// levers from the wrong frame or the wrong body (the contact is worked
/// relative to the pair's first body), which makes momentum, angular
/// momentum or energy, or leaves the pair closing at the contact it
/// reports. Oracle: the physical laws in `f64` and physics.md 20 (a bump
/// keeps momentum and angular momentum and never adds energy at
/// restitution at most 1; the pair is never left approaching along the
/// normal; an impact's point is midway between the two surfaces). Random
/// pairs of boxes, balls, capsules and polygons, spinning, placed to
/// overlap by a twentieth to a third of the smaller one's least reach,
/// near the origin and far from it. Each pair that is bumped is bumped
/// once, at time 0, along a unit normal, at a point no further from either
/// shape than half their overlap and a slop (it is midway between a point
/// of each surface, which are no further apart than the shapes overlap);
/// total momentum, and angular momentum about the origin with the
/// bodies where they stood (a bump at time 0 acts there), are kept; energy
/// does not grow; and the velocities it leaves do not close at that point
/// along that normal.
#[wasm_bindgen_test(unsupported = test)]
fn a_bump_of_overlapping_shapes_keeps_the_laws_at_its_contact() {
    let mut rng = Rng::new(0x0991_2002);
    let mut bumped = 0;
    for case in 0..400 {
        let origin: Vec2 = if case % 4 == 0 {
            rng.vector(-300.0, 300.0)
        } else {
            rng.vector(-5.0, 5.0)
        };
        let mut start = [body(&mut rng, 21, origin), body(&mut rng, 22, origin)];
        // Slide the second away along a random line until the pair
        // overlaps by the depth wanted, by bisection on the shapes in f64.
        let line = heading(&mut rng);
        let placed = |b: &Body| place(&b.shape, flat::p(b.position), unit(b.heading));
        let least = |b: &Body| {
            let h = b.shape.half_extents();
            f64::from(h.x.min(h.y)).max(0.1)
        };
        let deep = f64::from(rng.range(0.05, 0.33)) * least(&start[0]).min(least(&start[1]));
        let (mut near, mut far) = (0.0f32, 6.0f32);
        for _ in 0..40 {
            let middle = 0.5 * (near + far);
            start[1].position = origin + line * middle;
            if separation(&placed(&start[0]), &placed(&start[1])) < -deep {
                near = middle;
            } else {
                far = middle;
            }
        }
        start[1].position = origin + line * near;
        let gap = separation(&placed(&start[0]), &placed(&start[1]));
        if !(gap < -0.5 * deep && gap > -2.0 * deep) {
            continue;
        }
        let restitution = rng.range(0.0, 1.0);
        let settings = Settings::new(restitution, rng.range(0.0, 1.0));
        let mut bodies = start;
        let impacts = planar::advance(&mut bodies, 1.0 / 240.0, &settings, |_, _| true);
        let why = format!("case {case}: {impacts:?}, {start:?} -> {bodies:?}");
        if impacts.is_empty() {
            for (after, before) in bodies.iter().zip(&start) {
                assert_eq!(
                    (after.velocity, after.spin),
                    (before.velocity, before.spin),
                    "{why}"
                );
            }
            continue;
        }
        bumped += 1;
        assert_eq!(impacts.len(), 1, "{why}");
        let impact = impacts[0];
        assert_eq!((impact.a, impact.b, impact.time), (21, 22, 0.0), "{why}");
        let n = flat::p(impact.normal);
        assert!((length(n) - 1.0).abs() < 1e-5, "{why}");
        let point = flat::p(impact.point);
        let probe = place(&Shape::Ball { radius: 0.0 }, point, (1.0, 0.0));
        let far_off = f64::from(origin.x.abs().max(origin.y.abs())).max(1.0);
        let reach = 0.5 * -gap + slop(&start[0].shape, &start[1].shape) + 1e-5 * far_off;
        for b in &start {
            let off = separation(&placed(b), &probe);
            assert!(off < reach, "the point is {off} off body {}: {why}", b.id);
        }

        let (e0, p0, _) = totals(&start);
        let (e1, p1, _) = totals(&bodies);
        let speed = start
            .iter()
            .map(|b| {
                let v = length(flat::p(b.velocity)) + f64::from(b.spin.abs()) * 2.0;
                v / f64::from(b.inverse_mass)
            })
            .sum::<f64>()
            .max(1.0);
        assert!(length(flat::sub(p1, p0)) < 1e-5 * speed, "momentum: {why}");
        assert!(e1 <= e0 * (1.0 + 1e-5) + 1e-9, "energy {e0} -> {e1}: {why}");
        let (l0, l1) = (
            angular_momentum(&start, &start),
            angular_momentum(&bodies, &start),
        );
        assert!(
            (l1 - l0).abs() < 1e-5 * speed * far_off.max(4.0),
            "angular momentum {l0} -> {l1}: {why}"
        );
        // The speed of each body's material at the point, and how fast the
        // pair closes there along the normal.
        let at_point = |b: &Body, from: &Body| {
            let lever = flat::sub(point, flat::p(from.position));
            let w = f64::from(b.spin);
            flat::add(flat::p(b.velocity), (-w * lever.1, w * lever.0))
        };
        let closing = |set: &[Body; 2]| {
            flat::dot(
                flat::sub(at_point(&set[1], &start[1]), at_point(&set[0], &start[0])),
                n,
            )
        };
        let (before, after) = (closing(&start), closing(&bodies));
        assert!(before < 0.0, "bumped while parting at {before}: {why}");
        assert!(
            after > -1e-4 * speed,
            "left closing at {after} (from {before}): {why}"
        );
    }
    assert!(bumped >= 100, "{bumped} pairs bumped");
}

/// A disc of radius 0.5 and mass 1 on the x axis.
fn disc(id: u64, x: f32, speed: f32) -> Body {
    Body {
        id,
        shape: Shape::Ball { radius: 0.5 },
        position: v2(x, 0.0),
        heading: v2(1.0, 0.0),
        velocity: v2(speed, 0.0),
        spin: 0.0,
        inverse_mass: 1.0,
        inverse_inertia: planar::disc_inverse_inertia(1.0, 0.5),
    }
}

/// Defect: a pair's answer kept across a bump that changed one of its
/// bodies: a pair read as "touching, not approaching" before its
/// neighbour was struck is never looked at again, so a bump stops at the
/// first body of a row instead of passing down it. Oracle: physics.md 20
/// (a kept answer stands only while neither body has moved, turned or
/// been bumped; impacts in time order, ties to the pair first in body
/// order) and the elastic collision of equal masses in a line, worked by
/// hand: each bump hands the whole speed on with an impulse of mass times
/// speed. Four equal discs in a row a slop (0.005) apart, touching, the
/// end one driven at 3 into the rest at restitution 1: three impacts, all
/// at time 0, down the row; the three discs behind are left at rest where
/// they were and the far one leaves at 3. Numbered both ways along the
/// row, so the bump runs up the body order and down it: down it, each
/// pair struck was searched, and found idle, before its body was bumped.
#[wasm_bindgen_test(unsupported = test)]
fn a_bump_passes_down_a_row_of_touching_discs_at_one_instant() {
    let settings = Settings::new(1.0, 0.0);
    for ids in [[1u64, 2, 3, 4], [4, 3, 2, 1], [2, 4, 1, 3]] {
        // The row along +x; the first is driven into the others.
        let start: Vec<Body> = (0..4)
            .map(|k| disc(ids[k], k as f32 * 1.005, if k == 0 { 3.0 } else { 0.0 }))
            .collect();
        let mut bodies = start.clone();
        let impacts = planar::advance(&mut bodies, 0.01, &settings, |_, _| true);
        let why = format!("ids {ids:?}: {impacts:?}, {bodies:?}");
        assert_eq!(impacts.len(), 3, "{why}");
        for (k, impact) in impacts.iter().enumerate() {
            let (struck, striker) = (ids[k + 1], ids[k]);
            assert_eq!(
                (impact.a, impact.b),
                (struck.min(striker), struck.max(striker)),
                "{why}"
            );
            assert_eq!(impact.time, 0.0, "{why}");
            assert!((impact.impulse - 3.0).abs() < 1e-5, "{why}");
            // From the lower id toward the higher.
            let along = if striker < struck { 1.0 } else { -1.0 };
            assert!((impact.normal - v2(along, 0.0)).length() < 1e-6, "{why}");
            let between = (k as f32 + 0.5) * 1.005;
            assert!((impact.point - v2(between, 0.0)).length() < 1e-5, "{why}");
        }
        for k in 0..3 {
            assert!(bodies[k].velocity.length() < 1e-5, "{why}");
            assert!(
                (bodies[k].position - start[k].position).length() < 1e-6,
                "{why}"
            );
        }
        assert!((bodies[3].velocity - v2(3.0, 0.0)).length() < 1e-5, "{why}");
        let moved = bodies[3].position - start[3].position;
        assert!((moved - v2(0.03, 0.0)).length() < 1e-6, "{why}");
    }
}

/// Defect: a pair's answer kept across a move: the time a pair was found
/// to meet at, read again after every body has been advanced to an
/// earlier impact elsewhere, is a fraction of a rest of the step that is
/// no longer the rest, so the pair is bumped late, overlapping. Oracle:
/// physics.md 20 (a kept answer stands only while neither body has
/// moved; contact is the surfaces within three quarters to one and a
/// quarter slops; impacts in time order) and uniform motion: two discs of
/// radius 0.5 closing head-on at `c` from a gap `g` come within a slop
/// (0.005) after `(g - 0.005) / c`, to within a quarter of a slop over
/// `c`. Three such pairs in lanes 50 apart, closing at 8, with gaps that
/// bring them together 0.2, 0.4 and 0.6 of the way through a step of a
/// tenth of a second, the last of them first in body order, so its answer
/// is found and kept while the others are bumped: three impacts at those
/// times, each pair leaving with its speeds exchanged (equal masses,
/// restitution 1).
#[wasm_bindgen_test(unsupported = test)]
fn pairs_in_separate_lanes_are_bumped_at_their_own_times() {
    let (dt, closing, slop) = (0.1f32, 8.0f32, 0.005f32);
    // Each lane's pair of ids and when, in the step, it meets.
    for lanes in [
        [((1, 2), 0.6), ((3, 4), 0.2), ((5, 6), 0.4)],
        [((1, 2), 0.2), ((3, 4), 0.4), ((5, 6), 0.6)],
        [((1, 6), 0.4), ((2, 5), 0.6), ((3, 4), 0.2)],
    ] {
        let mut start = Vec::new();
        for (lane, ((left, right), when)) in lanes.into_iter().enumerate() {
            let gap = slop + closing * dt * when;
            let y = lane as f32 * 50.0;
            for (id, x, speed) in [
                (left, -0.5 - 0.5 * gap, 0.5 * closing),
                (right, 0.5 + 0.5 * gap, -0.5 * closing),
            ] {
                start.push(Body {
                    position: v2(x, y),
                    ..disc(id, 0.0, speed)
                });
            }
        }
        let mut bodies = start.clone();
        let impacts = planar::advance(&mut bodies, dt, &Settings::new(1.0, 0.0), |_, _| true);
        let why = format!("{lanes:?}: {impacts:?}");
        let mut expected = lanes;
        expected.sort_by(|a, b| a.1.total_cmp(&b.1));
        assert_eq!(impacts.len(), 3, "{why}");
        for (impact, ((a, b), when)) in impacts.iter().zip(expected) {
            assert_eq!((impact.a, impact.b), (a, b), "{why}");
            // A quarter of a slop either way, as a share of the step.
            let band = 0.25 * slop / (closing * dt);
            assert!((impact.time - when).abs() <= band + 1e-5, "{why}");
            assert!((impact.impulse - closing).abs() < 1e-4, "{why}");
            assert!((impact.normal - v2(1.0, 0.0)).length() < 1e-6, "{why}");
        }
        for (after, before) in bodies.iter().zip(&start) {
            assert!(
                (after.velocity + before.velocity).length() < 1e-4,
                "{after:?}: {why}"
            );
        }
    }
}
