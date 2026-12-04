//! The mover's step-up against walls, edges, sills and stairs (#989,
//! physics.md 17), walked headless at a game's rate. A ball or a capsule
//! used to make every step-up's move across `up` a fixed distance longer,
//! which a wall it slid along turned into a run many times its speed.
//!
//! Every expected value is geometry worked in the test, the same step run
//! with no step height (the plain move a step-up is defined against), or a
//! number physics.md states. Runs natively and in a wasm runtime.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use sgl_core::SplitMix64;
use sgl_core::math::{Quat, Vec2, Vec3};
use sgl_physics::{
    Collider, Contacts, Convex, Cut, Floor, MoverConfig, MoverOptions, MoverSettings, MoverState,
    Shape, Vector, move_and_slide,
};
use wasm_bindgen_test::wasm_bindgen_test;

const SKIN: f32 = 0.01;
const THRESHOLD: f32 = 0.7;
const DT: f32 = 1.0 / 60.0;
const GRAVITY: f32 = 20.0;
const STEP_HEIGHT: f32 = 0.4;

/// A round body rests between `skin` and `skin * 65 / 64` from what it
/// stands on or is stopped by (physics.md 19).
const REST: f32 = 65.0 / 64.0;

/// How high the steps, sills and stairs here rise: under the step height
/// by more than a skin, and above the centre of every climber's round
/// bottom, so a climber walking at one is stopped by its face. (One that
/// meets an edge below its bottom's centre can come to rest beside it
/// with no floor, before any step-up: #1001.)
const RISE: f32 = 0.35;

fn config<V: Vector>(up: V, skin: f32, normal_threshold: f32) -> MoverConfig<V> {
    MoverConfig::new(MoverSettings {
        up,
        skin,
        snap_distance: 0.1,
        normal_threshold,
        block_epsilon: 1e-4,
    })
}

fn v3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// The box from `min` to `max`.
fn block<V: Vector>(id: u64, min: V, max: V) -> Collider<V> {
    Collider::new(
        id,
        Shape::Box {
            half: (max - min) * 0.5,
        },
        (min + max) * 0.5,
    )
}

/// The ground: its top at y = 0, id 1.
fn ground() -> Collider<Vec3> {
    block(1, v3(-60.0, -1.0, -60.0), v3(60.0, 0.0, 60.0))
}

/// How far a ball or a capsule moves on across a step's edge
/// (physics.md 17): `radius * (1 - sqrt(1 - normal_threshold²)) + 2 * skin`.
fn reach(radius: f32, threshold: f32, skin: f32) -> f32 {
    radius * (1.0 - (1.0 - threshold * threshold).sqrt()) + 2.0 * skin
}

/// The widest gap between a round bottom of `radius` and the edge it
/// rests on as a floor. The settle stops it short along `up`, by enough
/// for the gap along the contact's normal to be at most `skin * 65 / 64`
/// (physics.md 19): `back` along `up`, at most that over the floor's
/// least tilt. Its centre, a radius from the edge when touching, is then
/// at most `radius + gap + back² / (2 * radius)` from it.
fn rest_on_edge(radius: f32, threshold: f32, skin: f32) -> f32 {
    let back = skin * REST / threshold;
    skin * REST + back * back / (2.0 * radius)
}

/// A walker: its shape, half its height and width, and its radius (zero
/// for a box).
#[derive(Clone, Copy)]
struct Body {
    name: &'static str,
    shape: Shape<Vec3>,
    half_height: f32,
    half_width: f32,
    radius: f32,
}

impl Body {
    fn capsule(name: &'static str, radius: f32, half_axis: f32) -> Self {
        Self {
            name,
            shape: Shape::Capsule {
                half_axis: v3(0.0, half_axis, 0.0),
                radius,
            },
            half_height: half_axis + radius,
            half_width: radius,
            radius,
        }
    }

    fn ball(radius: f32) -> Self {
        Self {
            name: "ball",
            shape: Shape::Ball { radius },
            half_height: radius,
            half_width: radius,
            radius,
        }
    }

    fn cuboid() -> Self {
        Self {
            name: "box",
            shape: Shape::Box {
                half: v3(0.5, 0.9, 0.5),
            },
            half_height: 0.9,
            half_width: 0.5,
            radius: 0.0,
        }
    }

    /// Round bodies for walls: #989's capsule of radius 0.5, a slimmer
    /// one and a ball.
    fn round() -> [Self; 3] {
        [
            Self::capsule("capsule", 0.5, 0.4),
            Self::capsule("slim capsule", 0.3, 0.6),
            Self::ball(0.5),
        ]
    }

    /// The round bodies for walls, and a box.
    fn all() -> [Self; 4] {
        let [a, b, c] = Self::round();
        [a, b, c, Self::cuboid()]
    }

    /// Round bodies for steps [`RISE`] high: none has a radius above 0.3,
    /// so each meets such a step's face, below its edge.
    fn climbers() -> [Self; 3] {
        [
            Self::capsule("capsule", 0.3, 0.6),
            Self::capsule("low capsule", 0.25, 0.25),
            Self::ball(0.3),
        ]
    }

    /// The round bodies for steps, and a box.
    fn steppers() -> [Self; 4] {
        let [a, b, c] = Self::climbers();
        [a, b, c, Self::cuboid()]
    }

    /// Standing on the ground at (`x`, `z`), a skin above it.
    fn standing(&self, x: f32, z: f32) -> MoverState<Vec3> {
        MoverState {
            position: v3(x, self.half_height + SKIN, z),
            velocity: Vec3::ZERO,
            floor: Some(Floor {
                normal: Vec3::Y,
                id: 1,
            }),
        }
    }

    /// How far it moves on across an edge it is caught on.
    fn reach(&self) -> f32 {
        if self.radius > 0.0 {
            reach(self.radius, THRESHOLD, SKIN)
        } else {
            0.0
        }
    }

    /// The centre of a round body's bottom: a capsule's lower end, a
    /// ball's centre.
    fn foot(&self, position: Vec3) -> Vec3 {
        position - v3(0.0, self.half_height - self.radius, 0.0)
    }
}

/// One step as a game runs it: the walk across, gravity, then the mover.
fn stride(
    body: &Body,
    state: &mut MoverState<Vec3>,
    world: &[Collider<Vec3>],
    walk: Vec3,
    step_height: f32,
) -> Contacts<Vec3> {
    state.velocity = v3(walk.x, state.velocity.y - GRAVITY * DT, walk.z);
    let options = MoverOptions {
        step_height,
        ..MoverOptions::default()
    };
    let config = config(Vec3::Y, SKIN, THRESHOLD);
    move_and_slide(state, &body.shape, DT, world, &config, &options).expect("a slice answers")
}

/// A walk of `speed` at `degrees` from +x toward +z.
fn heading(degrees: f32, speed: f32) -> Vec3 {
    let angle = degrees.to_radians();
    v3(angle.cos(), 0.0, angle.sin()) * speed
}

/// How far a step moved the body across `up`.
fn run(before: Vec3, after: Vec3) -> f32 {
    (after.x - before.x).hypot(after.z - before.z)
}

/// Walks `body` from `start` for `ticks` steps with a step height, and
/// beside it the same walk with none, asserting every step that the two
/// agree exactly, contacts included, and that none climbed: what a step-up
/// that is not kept must leave (physics.md 17). Returns where it ends.
fn walks_as_with_no_step_height(
    scene: &str,
    body: &Body,
    world: &[Collider<Vec3>],
    start: MoverState<Vec3>,
    walk: impl Fn(usize) -> Vec3,
    ticks: usize,
) -> MoverState<Vec3> {
    let mut plain = start;
    let mut state = start;
    for tick in 0..ticks {
        let expected = stride(body, &mut plain, world, walk(tick), 0.0);
        let contacts = stride(body, &mut state, world, walk(tick), STEP_HEIGHT);
        let context = format!("{scene}, {}, step {tick}", body.name);
        assert!(!contacts.stepped, "{context}: stepped at {state:?}");
        assert_eq!(state, plain, "{context}");
        assert_eq!(contacts, expected, "{context}");
    }
    state
}

/// Defect (#989): a ball or a capsule walking into a tall wall at an angle
/// moves along it many times faster than it walks (10.8 times for a
/// capsule of radius 0.5 at 1 a second and 60 steps a second), reporting a
/// step every time, with or without room above it to lift. Oracle: a wall
/// taller than any lift is no step, so every step must equal the same step
/// with no step height (physics.md 17); and geometry: pressed against the
/// wall x = 2, a walk at `a` from its normal keeps its part along the wall
/// (physics.md 13), `speed * sin(a)`, and stays out of it, within its
/// skin. The ceilings leave a full lift, half of one and none.
#[wasm_bindgen_test(unsupported = test)]
fn a_tall_wall_met_at_an_angle_is_walked_along_no_faster_with_a_step_height() {
    let barrier = block(2, v3(2.0, 0.0, -60.0), v3(3.0, 6.0, 60.0));
    for body in Body::all() {
        let head = 2.0 * body.half_height + SKIN;
        for (room, headroom) in [("open", None), ("half", Some(0.2)), ("none", Some(SKIN))] {
            let mut world = vec![ground(), barrier];
            if let Some(headroom) = headroom {
                let bottom = head + headroom;
                world.push(block(
                    3,
                    v3(-60.0, bottom, -60.0),
                    v3(60.0, bottom + 1.0, 60.0),
                ));
            }
            for degrees in [15.0, 30.0, 45.0, 60.0, 75.0] {
                for speed in [0.25, 1.0, 4.0] {
                    let scene = format!("{room} ceiling, {degrees} degrees at {speed}");
                    let walk = heading(degrees, speed);
                    // 0.02 short of touching: it arrives within 20 steps.
                    let start = body.standing(2.0 - body.half_width - SKIN - 0.02, 0.0);
                    let pressed =
                        walks_as_with_no_step_height(&scene, &body, &world, start, |_| walk, 40);
                    let end =
                        walks_as_with_no_step_height(&scene, &body, &world, pressed, |_| walk, 40);
                    let along = 40.0 * walk.z * DT;
                    let moved = end.position.z - pressed.position.z;
                    assert!(
                        (moved - along).abs() <= along * 1e-4 + 1e-5,
                        "{scene}, {}: {moved} along the wall, not {along}",
                        body.name
                    );
                    let gap = 2.0 - body.half_width - end.position.x;
                    assert!(
                        gap > 0.0 && gap <= SKIN * REST + 1e-5,
                        "{scene}, {}: {gap} from the wall",
                        body.name
                    );
                }
            }
        }
    }
}

/// A box of half-extents (1, 3, 1) turned `angle` about `up`: a pillar
/// whose walls meet a walk along x at an angle.
fn turned_pillar(id: u64, at: Vec3, angle: f32) -> Collider<Vec3> {
    let corners: Vec<Vec3> = (0..8u8)
        .map(|corner| {
            let side = |bit: u8, half: f32| if corner & bit == 0 { -half } else { half };
            v3(side(1, 1.0), side(2, 3.0), side(4, 1.0))
        })
        .collect();
    let hull = Convex::hull(&corners, Quat::from_rotation_y(angle));
    Collider::new(id, Shape::Convex(hull), at)
}

/// An upright round pillar of `radius`, its ends far above and below.
fn round_pillar(id: u64, at: Vec3, radius: f32) -> Collider<Vec3> {
    let shape = Shape::Capsule {
        half_axis: v3(0.0, 8.0, 0.0),
        radius,
    };
    Collider::new(id, shape, at)
}

/// Defect (#989): the same speed-up around a round pillar and along a
/// turned wall, which a body walking straight meets at an angle. Oracle:
/// neither is a step, so every step equals the one with no step height.
#[wasm_bindgen_test(unsupported = test)]
fn a_pillar_is_walked_around_no_faster_with_a_step_height() {
    let pillars = [
        ("round", round_pillar(2, v3(3.0, 0.0, 0.3), 1.0)),
        ("turned", turned_pillar(2, v3(3.5, 3.0, 0.4), 0.6)),
    ];
    for (name, pillar) in pillars {
        let world = [ground(), pillar];
        for body in Body::all() {
            for speed in [0.25, 1.0, 4.0] {
                let scene = format!("{name} pillar at {speed}");
                let start = body.standing(1.2, 0.0);
                let walk = heading(0.0, speed);
                let ticks = ((5.0 / (speed * DT)) as usize).min(600);
                walks_as_with_no_step_height(&scene, &body, &world, start, |_| walk, ticks);
            }
        }
    }
}

/// A slope rising toward +x from the line x = 2 on the ground, at
/// `degrees` from level, uniform along z.
fn slope(id: u64, degrees: f32) -> Collider<Vec3> {
    let angle = degrees.to_radians();
    let normal = v3(-angle.sin(), angle.cos(), 0.0);
    // The box is centred on (5, 3); the plane passes through (2, 0).
    let offset = normal.x * (2.0 - 5.0) + normal.y * (0.0 - 3.0);
    block(id, v3(2.0, 0.0, -60.0), v3(8.0, 6.0, 60.0)).with_cut(Cut::new(normal, offset))
}

/// Defect (#989): the same speed-up along the foot of a slope too steep to
/// stand on, which leans away from a lifted body and lets its longer move
/// in before it slides back down. Oracle: a slope that tall is no step, so
/// every step equals the one with no step height. Steeper than the 45.6
/// degrees a floor may tilt at this threshold.
#[wasm_bindgen_test(unsupported = test)]
fn a_slope_too_steep_to_stand_on_is_walked_along_no_faster_with_a_step_height() {
    for steep in [50.0, 70.0, 85.0] {
        let world = [ground(), slope(2, steep)];
        for body in Body::all() {
            for degrees in [0.0, 45.0, 70.0] {
                for speed in [0.25, 1.0, 4.0] {
                    let scene = format!("{steep} degree slope, {degrees} degrees at {speed}");
                    let start = body.standing(1.2, 0.0);
                    let walk = heading(degrees, speed);
                    walks_as_with_no_step_height(&scene, &body, &world, start, |_| walk, 120);
                }
            }
        }
    }
}

/// Defect (#989): the speed-up on a ramp beside a wall, where the longer
/// move ends higher up the ramp, so a rule that kept only steps that
/// climbed would keep it. Oracle: a wall beside a ramp is no step for a
/// ball or a capsule, whose plain move already follows the ramp along the
/// wall: every step equals the one with no step height. The ramp rises
/// toward +z at 20 degrees, through the origin; the walks go up and down
/// it into the wall x = 2.
#[wasm_bindgen_test(unsupported = test)]
fn a_wall_beside_a_ramp_is_walked_along_no_faster_with_a_step_height() {
    let rise = 20.0f32.to_radians();
    let ramp = block(1, v3(-60.0, -40.0, -60.0), v3(60.0, 40.0, 60.0))
        .with_cut(Cut::new(v3(0.0, rise.cos(), -rise.sin()), 0.0));
    let barrier = block(2, v3(2.0, -40.0, -60.0), v3(3.0, 40.0, 60.0));
    let world = [ramp, barrier];
    for body in Body::round() {
        for degrees in [30.0, 45.0, 75.0, -30.0, -45.0, -75.0] {
            for speed in [0.25, 1.0, 4.0] {
                let scene = format!("ramp, {degrees} degrees at {speed}");
                let start = body.standing(2.0 - body.half_width - SKIN - 0.02, 0.0);
                let walk = heading(degrees, speed);
                walks_as_with_no_step_height(&scene, &body, &world, start, |_| walk, 120);
            }
        }
    }
}

/// Defect (#989): the speed-up in any level of tall walls and pillars,
/// whatever the walk. Oracle: nothing in such a level is a step, so every
/// step of a seeded walk that turns and changes pace equals the one with
/// no step height. Each level has eight obstacles taller than any lift, a
/// box, a round pillar or a turned one, at least 2 from the start.
#[wasm_bindgen_test(unsupported = test)]
fn a_level_of_tall_walls_and_pillars_is_walked_as_with_no_step_height() {
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(0x0989_0000 + seed);
        let mut unit = || (rng.next_u64() >> 40) as f32 / 16_777_216.0;
        let mut world = vec![ground()];
        for id in 2..10u64 {
            let turn = unit() * core::f32::consts::TAU;
            let away = 3.5 + unit() * 5.0;
            let at = v3(turn.cos() * away, 3.0, turn.sin() * away);
            world.push(match id % 3 {
                0 => {
                    let half = v3(0.2 + unit(), 3.0, 0.2 + unit());
                    Collider::new(id, Shape::Box { half }, at)
                }
                1 => round_pillar(id, at, 0.3 + unit()),
                _ => turned_pillar(id, at, unit() * 3.0),
            });
        }
        let radius = 0.2 + unit() * 0.4;
        let body = if seed % 2 == 0 {
            Body::capsule("capsule", radius, 0.2 + unit() * 0.6)
        } else {
            Body::ball(radius)
        };
        let walks: Vec<Vec3> = (0..12)
            .map(|_| heading(unit() * 360.0, 0.25 + unit() * 5.0))
            .collect();
        let scene = format!("level {seed}");
        let start = body.standing(0.0, 0.0);
        let walk = |tick: usize| walks[tick / 40];
        walks_as_with_no_step_height(&scene, &body, &world, start, walk, 40 * walks.len());
    }
}

/// Defect (#989): a ball or a capsule walking at 60 degrees or more from
/// straight at a step never climbed it (at 75 it reported a step again and
/// again while it slid along the riser), and one that did climb moved
/// further along the step's edge than it walked. Oracle: the requirement
/// (a walking body stopped by a step no taller than its step height climbs
/// it, physics.md 17) and geometry. The step's edge is the line x = 2,
/// y = `RISE`. In the step that climbs, the body is lifted clear of the
/// step and makes its move, `l`, at `a` from straight at the edge; its
/// bottom is then too far back for the edge to be a floor under it, so it
/// moves on straight across the edge by `reach` and stands on it: it
/// advances `l * sin(a)` along the edge and `l * cos(a) + reach` across
/// it, and ends resting on the edge, which lies under its bottom's centre
/// within the tilt a floor may have. Every other step moves it no further
/// than `l`. The fastest walk moves it far enough for its bottom to come
/// down on the edge, the slower ones leave it beside the edge.
#[wasm_bindgen_test(unsupported = test)]
fn a_round_body_climbs_a_step_from_any_direction_by_moving_on_across_its_edge() {
    let step = block(2, v3(2.0, 0.0, -60.0), v3(30.0, RISE, 60.0));
    let world = [ground(), step];
    for body in Body::climbers() {
        for degrees in [0.0, 30.0, 45.0, 60.0, 75.0, 85.0] {
            for speed in [0.25, 1.0, 4.0] {
                let context = format!("{}, {degrees} degrees at {speed}", body.name);
                let walk = heading(degrees, speed);
                let length = speed * DT;
                let mut state = body.standing(2.0 - body.radius - SKIN - 0.02, 0.0);
                let mut climbs = 0;
                for tick in 0..150 {
                    let before = state.position;
                    let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                    let moved = state.position - before;
                    if !contacts.stepped {
                        assert!(
                            run(before, state.position) <= length * (1.0 + 1e-4) + 1e-6,
                            "{context}, step {tick}: moved {moved:?}"
                        );
                        continue;
                    }
                    climbs += 1;
                    assert!(
                        (moved.z - walk.z * DT).abs() <= 1e-5,
                        "{context}: {} along the edge, not {}",
                        moved.z,
                        walk.z * DT
                    );
                    let across = walk.x * DT + body.reach();
                    assert!(
                        (moved.x - across).abs() <= 1e-5,
                        "{context}: {} across the edge, not {across}",
                        moved.x
                    );
                    // The edge under the bottom's centre.
                    let foot = body.foot(state.position);
                    let (back, above) = (2.0 - foot.x, foot.y - RISE);
                    let gap = back.hypot(above) - body.radius;
                    let widest = rest_on_edge(body.radius, THRESHOLD, SKIN);
                    assert!(
                        back > 0.0 && (-1e-5..=widest + 1e-5).contains(&gap),
                        "{context}: {back} back from the edge, {gap} off it"
                    );
                    assert!(
                        above / back.hypot(above) > THRESHOLD,
                        "{context}: the edge is no floor under {foot:?}"
                    );
                }
                assert_eq!(climbs, 1, "{context}: {state:?}");
                assert_eq!(state.floor.map(|floor| floor.id), Some(2), "{context}");
            }
        }
    }
}

/// Defect: a move on across an edge too short for the edge to be a floor
/// under the body, for some radius, floor tilt or skin, so a ball at a
/// crawl never climbs. Oracle: the requirement and geometry, in 2D. A ball
/// of radius `r` creeps (0.001 a step) at a step 1.5 `r` high, whose face
/// stops it. It climbs in one step, moving its 0.001 and the reach
/// physics.md 17 states, and ends resting on the step's corner, which lies
/// under its centre within the tilt of a floor.
#[wasm_bindgen_test(unsupported = test)]
fn a_ball_of_any_radius_climbs_a_step_at_a_crawl() {
    for radius in [0.1, 0.3, 1.0] {
        for threshold in [0.5, 0.7, 0.9] {
            for skin in [0.005, 0.02] {
                let context = format!("radius {radius}, threshold {threshold}, skin {skin}");
                let height = 1.5 * radius;
                let world = [
                    block(1, Vec2::new(-20.0, -1.0), Vec2::new(20.0, 0.0)),
                    block(2, Vec2::new(2.0, 0.0), Vec2::new(20.0, height)),
                ];
                let config = config(Vec2::Y, skin, threshold);
                let options = MoverOptions {
                    step_height: height + 0.05,
                    ..MoverOptions::default()
                };
                let body = Shape::Ball { radius };
                let length = 0.001;
                let mut state = MoverState {
                    position: Vec2::new(2.0 - radius - skin - 0.003, radius + skin),
                    velocity: Vec2::ZERO,
                    floor: Some(Floor {
                        normal: Vec2::Y,
                        id: 1,
                    }),
                };
                let mut climbs = 0;
                for _ in 0..40 {
                    let before = state.position;
                    state.velocity = Vec2::new(length / DT, state.velocity.y - GRAVITY * DT);
                    let contacts =
                        move_and_slide(&mut state, &body, DT, &world[..], &config, &options)
                            .expect("a slice answers");
                    if !contacts.stepped {
                        continue;
                    }
                    climbs += 1;
                    let across = length + reach(radius, threshold, skin);
                    let moved = state.position.x - before.x;
                    assert!(
                        (moved - across).abs() <= 1e-5,
                        "{context}: moved {moved}, not {across}"
                    );
                    let (back, above) = (2.0 - state.position.x, state.position.y - height);
                    let gap = back.hypot(above) - radius;
                    let widest = rest_on_edge(radius, threshold, skin);
                    assert!(
                        back > 0.0 && (-1e-5..=widest + 1e-5).contains(&gap),
                        "{context}: {back} back from the corner, {gap} off it"
                    );
                    assert!(
                        above / back.hypot(above) > threshold,
                        "{context}: the corner is no floor under {:?}",
                        state.position
                    );
                }
                assert_eq!(climbs, 1, "{context}: {state:?}");
                assert_eq!(state.floor.map(|floor| floor.id), Some(2), "{context}");
            }
        }
    }
}

/// Defect (#989): a ball or a capsule carried over a sill by one long move
/// lands further on than it was asked to move; or, were only steps that
/// end higher kept, no body crosses a sill at all. Oracle: the requirement
/// (the step-up makes the requested move across `up`, and is kept when it
/// ends on a floor further on, physics.md 17) and geometry. A sill 0.05
/// thick and `RISE` high stands at x = 1; a body at x = 0 asked to move 2
/// in one step is lifted over it and set down on the ground beyond, at
/// x = 2 exactly and the height it started at. With no step height the
/// sill stops it short of x = 1.
#[wasm_bindgen_test(unsupported = test)]
fn one_long_move_over_a_thin_sill_lands_where_it_was_asked_to() {
    let sill = block(2, v3(1.0, 0.0, -60.0), v3(1.05, RISE, 60.0));
    let world = [ground(), sill];
    let config = config(Vec3::Y, SKIN, THRESHOLD);
    for body in Body::all() {
        let moved = |step_height: f32| {
            let mut state = body.standing(0.0, 0.0);
            state.velocity = v3(4.0, 0.0, 0.0);
            let options = MoverOptions {
                step_height,
                ..MoverOptions::default()
            };
            let contacts =
                move_and_slide(&mut state, &body.shape, 0.5, &world[..], &config, &options)
                    .expect("a slice answers");
            (state, contacts)
        };
        let (state, contacts) = moved(STEP_HEIGHT);
        let context = format!("{}: {state:?}", body.name);
        assert!(contacts.stepped, "{context}");
        assert!((state.position.x - 2.0).abs() <= 1e-5, "{context}");
        let gap = state.position.y - body.half_height;
        assert!(
            (SKIN - 1e-5..=SKIN * REST + 1e-5).contains(&gap),
            "{context}"
        );
        assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
        let (plain, contacts) = moved(0.0);
        assert!(
            !contacts.stepped && plain.position.x < 1.0,
            "{}: {plain:?}",
            body.name
        );
    }
}

/// The distance from `point` to the box from `min` to `max`, or zero
/// inside it.
fn distance_to_block(point: Vec3, min: Vec3, max: Vec3) -> f32 {
    let nearest = point.clamp(min, max);
    (point - nearest).length()
}

/// Defect: a body that no longer crosses a thin sill at a walk, enters it,
/// or is thrown forward by it. Oracle: the requirement and geometry. The
/// sill of the test above stands at x = 2. Walking at it, straight and at
/// 45 degrees, every body climbs it and comes down beyond; no step moves a
/// body further than its move and, for a round body, the reach across an
/// edge; and a round body's bottom is never nearer the sill than its
/// radius.
#[wasm_bindgen_test(unsupported = test)]
fn a_thin_sill_is_walked_over() {
    let (min, max) = (v3(2.0, 0.0, -60.0), v3(2.05, RISE, 60.0));
    let world = [ground(), block(2, min, max)];
    for body in Body::steppers() {
        for degrees in [0.0, 45.0] {
            for speed in [0.25, 1.0, 4.0] {
                let context = format!("{}, {degrees} degrees at {speed}", body.name);
                let walk = heading(degrees, speed);
                let length = speed * DT;
                let mut state = body.standing(2.0 - body.half_width - SKIN - 0.02, 0.0);
                let mut climbed = false;
                let ticks = (2.5 / (walk.x * DT)) as usize;
                for tick in 0..ticks {
                    let before = state.position;
                    climbed |= stride(&body, &mut state, &world, walk, STEP_HEIGHT).stepped;
                    assert!(
                        run(before, state.position)
                            <= (length + body.reach()) * (1.0 + 1e-4) + 1e-6,
                        "{context}, step {tick}: {before:?} to {:?}",
                        state.position
                    );
                    if body.radius > 0.0 {
                        let clear = distance_to_block(body.foot(state.position), min, max);
                        assert!(
                            clear >= body.radius - 1e-5,
                            "{context}, step {tick}: {clear} from the sill"
                        );
                    }
                }
                assert!(climbed, "{context}");
                assert!(
                    state.position.x > 2.05 + body.half_width,
                    "{context}: {state:?}"
                );
                assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
            }
        }
    }
}

/// Five stairs from x = 2, 0.6 apart, each `rise` above the last, the top
/// one a landing: ids 10 to 14.
fn stairs(rise: f32) -> Vec<Collider<Vec3>> {
    let mut stairs = vec![ground()];
    for stair in 0..5u8 {
        let x = 2.0 + 0.6 * f32::from(stair);
        let top = rise * f32::from(stair + 1);
        stairs.push(block(
            10 + u64::from(stair),
            v3(x, 0.0, -60.0),
            v3(40.0, top, 60.0),
        ));
    }
    stairs
}

/// Defect: a body that no longer climbs stairs, climbs them faster than it
/// walks, or reports steps it did not climb. Oracle: the requirement and
/// geometry. Five stairs rise `RISE` each; a wall may stand along them,
/// which a walk at 30 degrees presses the body against. Every body reaches
/// the landing and stands on it; no step moves it further than its move
/// and, for a round body, the reach across an edge; and a round body
/// reports five steps, each of which raises it onto the next stair.
#[wasm_bindgen_test(unsupported = test)]
fn stairs_are_climbed_one_at_a_time() {
    let stairs = stairs(RISE);
    for body in Body::steppers() {
        let beside = 0.6 + body.half_width;
        let walled = block(2, v3(-60.0, -1.0, beside), v3(60.0, 9.0, beside + 1.0));
        for (degrees, wall) in [(0.0, false), (30.0, false), (60.0, false), (30.0, true)] {
            let mut world = stairs.clone();
            if wall {
                world.push(walled);
            }
            for speed in [0.5, 1.0, 4.0] {
                let context = format!("{}, {degrees} degrees at {speed}, wall {wall}", body.name);
                let walk = heading(degrees, speed);
                let length = speed * DT;
                let mut state = body.standing(2.0 - body.half_width - SKIN - 0.02, 0.0);
                let mut climbs = 0;
                let ticks = (4.5 / (walk.x * DT)) as usize;
                for tick in 0..ticks {
                    let before = state;
                    let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                    assert!(
                        run(before.position, state.position)
                            <= (length + body.reach()) * (1.0 + 1e-4) + 1e-6,
                        "{context}, step {tick}: {:?} to {:?}",
                        before.position,
                        state.position
                    );
                    if contacts.stepped && body.radius > 0.0 {
                        let stair = 10 + climbs;
                        climbs += 1;
                        assert_eq!(
                            state.floor.map(|floor| floor.id),
                            Some(stair),
                            "{context}, step {tick}"
                        );
                        assert!(
                            state.position.y > before.position.y + 0.5 * RISE,
                            "{context}, step {tick}: {:?} to {:?}",
                            before.position,
                            state.position
                        );
                    }
                }
                if body.radius > 0.0 {
                    assert_eq!(climbs, 5, "{context}: {state:?}");
                }
                assert_eq!(state.floor.map(|floor| floor.id), Some(14), "{context}");
                let gap = state.position.y - 5.0 * RISE - body.half_height;
                assert!(
                    (-1e-5..=SKIN * REST + 1e-5).contains(&gap),
                    "{context}: {state:?}"
                );
            }
        }
    }
}

/// Defect: a round body that reports a step it did not climb, or is moved
/// too far, at stairs lower than its bottom's centre, whose edges it meets
/// on its curve: stairs 0.2 high under #989's capsule of radius 0.5, the
/// slimmer one and the ball. Oracle: the requirement. Every step it
/// reports raises it onto the next stair, and no step moves it further
/// than its move and the reach across an edge. Whether it reaches the top
/// is not asserted: #1001.
#[wasm_bindgen_test(unsupported = test)]
fn every_step_reported_at_low_stairs_climbs_one() {
    let world = stairs(0.2);
    for body in Body::round() {
        for degrees in [0.0, 30.0, 60.0] {
            for speed in [0.25, 1.0, 4.0] {
                let context = format!("{}, {degrees} degrees at {speed}", body.name);
                let walk = heading(degrees, speed);
                let length = speed * DT;
                let mut state = body.standing(1.2, 0.0);
                let mut climbs = 0;
                let ticks = (5.0 / (walk.x * DT)) as usize;
                for tick in 0..ticks {
                    let before = state;
                    let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                    assert!(
                        run(before.position, state.position)
                            <= (length + body.reach()) * (1.0 + 1e-4) + 1e-6,
                        "{context}, step {tick}: {:?} to {:?}",
                        before.position,
                        state.position
                    );
                    if contacts.stepped {
                        let stair = 10 + climbs;
                        climbs += 1;
                        assert_eq!(
                            state.floor.map(|floor| floor.id),
                            Some(stair),
                            "{context}, step {tick}"
                        );
                        assert!(
                            state.position.y > before.position.y + 0.02,
                            "{context}, step {tick}: {:?} to {:?}",
                            before.position,
                            state.position
                        );
                    }
                }
                assert!(climbs <= 5, "{context}: {state:?}");
            }
        }
    }
}
