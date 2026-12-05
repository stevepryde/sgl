//! The mover's step-up against walls, edges, sills and stairs (#989,
//! physics.md 17), walked headless at a game's rate. A ball or a capsule
//! used to make every step-up's move across `up` a fixed distance longer,
//! which a wall it slid along turned into a run many times its speed. And
//! the floor a walking body keeps beside a face it cannot stand on (#1001,
//! physics.md 13): a step's nose lower than a round bottom's centre, or the
//! foot of a slope too steep to stand on, used to cost it its floor, and
//! with it the step-up. And the walk of a round body that ends a move
//! inside the contact band of a step's nose (#1011, physics.md 19), which
//! used to stop there for good. And a body in the air pushed at a slope too
//! steep to stand on (#1012, physics.md 16), which used to hang where it
//! met it.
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
    ALL_LAYERS, Collider, Contacts, Convex, Cut, Floor, MoverConfig, MoverOptions, MoverSettings,
    MoverState, Shape, Vector, move_and_collide, move_and_slide, slide,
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

/// How high the steps, sills and stairs of the step-up tests rise: under
/// the step height by more than a skin, and above the centre of every
/// climber's round bottom, so a climber walking at one is stopped by its
/// face and climbs by the step-up alone, whose every move those tests
/// work out. (A round body meets a lower step's nose on its curve, and may
/// roll onto it without a step-up: the low stairs further down.)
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

/// How far a body moves on across a step's face or edge (physics.md 17):
/// `radius * (1 - sqrt(1 - normal_threshold²)) + 2 * skin`, a box having no
/// radius.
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

    /// How far it moves on across the face or the edge of a step its
    /// lifted move left it short of: two skins for a box.
    fn reach(&self) -> f32 {
        reach(self.radius, THRESHOLD, SKIN)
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
/// body further than its move and its reach across a face or an edge; and
/// a round body's bottom is never nearer the sill than its radius.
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
/// and its reach across a face or an edge; and it reports five steps, each
/// of which raises it onto the next stair (a box's too: #1002).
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
                    if contacts.stepped {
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
                assert_eq!(climbs, 5, "{context}: {state:?}");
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

/// Defect: a round body that reports a step it did not climb, is moved too
/// far, or loses its floor (#1001), at stairs lower than its bottom's
/// centre, whose edges it meets on its curve: stairs 0.2 high under #989's
/// capsule of radius 0.5, the slimmer one and the ball. Oracle: the
/// requirement. Every step it reports raises it onto the next stair, no
/// step moves it further than its move and the reach across an edge, it
/// stands on the ground or a stair after every step, and it reaches the
/// landing and stands on it.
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
                    assert!(
                        state.floor.is_some(),
                        "{context}, step {tick}: no floor at {state:?}"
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
                assert_eq!(state.floor.map(|floor| floor.id), Some(14), "{context}");
                let gap = state.position.y - 5.0 * 0.2 - body.half_height;
                assert!(
                    (-1e-5..=SKIN * REST + 1e-5).contains(&gap),
                    "{context}: {state:?}"
                );
            }
        }
    }
}

/// Whether a round `body` at `position` rests on the ground (y = 0) beside
/// the nose of a step, the edge along z at x = 2 and y = `rise`, where a
/// fall would bring its bottom to touch the nose before the ground:
/// geometry alone. Its bottom is within a resting body's gap of the
/// ground, and its bottom's centre, a radius from the nose when they
/// touch, would get there first.
fn rests_beside_the_nose(body: &Body, position: Vec3, rise: f32) -> bool {
    let foot = body.foot(position);
    let back = 2.0 - foot.x;
    if back <= 0.0 || back >= body.radius {
        return false;
    }
    let to_ground = foot.y - body.radius;
    let to_nose = foot.y - rise - (body.radius * body.radius - back * back).sqrt();
    to_ground <= SKIN * REST + 1e-5 && (0.0..to_ground).contains(&to_nose)
}

/// Defect (#1001): a capsule walking at a step lower than its bottom's
/// centre ends a move beside the step's nose, inside its skin and touching
/// nothing, and is left with no floor for good: the ground probe met the
/// nose, which is no floor, before the ground, so the body stopped walking
/// and was never offered the step. Oracle: the requirement (a walking body
/// stands on the floor under it, physics.md 13 and 17, and climbs a step
/// no taller than its step height) and geometry. This is the issue's walk:
/// a capsule of radius 0.5 from (1.47, 0.91, 0) at 1 a second, 30 degrees
/// from straight at a step 0.3 high. Its fourth step ends where a fall of
/// 3.4 mm would touch the nose and one of 4.4 mm the ground, with no wall
/// met, which the test checks from the positions before it relies on it.
/// The body has a floor after every step, climbs once, and ends standing
/// on the step.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_left_beside_the_nose_of_a_low_step_keeps_its_floor_and_climbs() {
    let rise = 0.3;
    let world = [
        ground(),
        block(2, v3(2.0, 0.0, -60.0), v3(30.0, rise, 60.0)),
    ];
    let body = Body::capsule("capsule", 0.5, 0.4);
    let walk = heading(30.0, 1.0);
    let mut state = MoverState {
        position: v3(1.47, 0.91, 0.0),
        ..body.standing(0.0, 0.0)
    };
    let mut beside = 0;
    let mut climbs = 0;
    for tick in 0..90 {
        let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
        let floor = state.floor.map(|floor| floor.id);
        assert!(floor.is_some(), "step {tick}: no floor at {state:?}");
        if !contacts.wall && rests_beside_the_nose(&body, state.position, rise) {
            beside += 1;
            assert_eq!(floor, Some(1), "step {tick}: {state:?}");
        }
        if contacts.stepped {
            climbs += 1;
            assert_eq!(floor, Some(2), "step {tick}: {state:?}");
        }
    }
    assert!(beside > 0, "no step ended beside the nose: {state:?}");
    assert_eq!(climbs, 1, "{state:?}");
    assert_eq!(state.floor.map(|floor| floor.id), Some(2), "{state:?}");
    assert!(state.position.x > 2.0 + body.radius, "{state:?}");
    let gap = state.position.y - rise - body.half_height;
    assert!((-1e-5..=SKIN * REST + 1e-5).contains(&gap), "{state:?}");
}

/// The issue's two capsules: radius 0.5 and radius 0.3.
fn capsules() -> [Body; 2] {
    [
        Body::capsule("capsule", 0.5, 0.4),
        Body::capsule("slim capsule", 0.3, 0.6),
    ]
}

/// Defect (#1001): of 200 walks of a capsule up five stairs `rise` high,
/// up to 45 ended stranded beside a stair's nose with no floor (45, 17 and
/// 6 at 0.2, 0.25 and 0.3 under a radius of 0.5; 17 and 7 at 0.15 and 0.2
/// under 0.3). Oracle: the requirement (a walking body stands on the floor
/// under it, physics.md 13 and 17). The issue's sweep: each capsule walks
/// at 0 to 60 degrees and 0.25 to 4 a second from eight starts 3.7 mm
/// apart, until it stands on the landing or has had time to walk 3.6
/// across the 2.4 of stairs. It has a floor after every step. The sweep
/// must keep meeting the defect's place, a step that ends, having met no
/// wall, where the body would touch the first stair's nose before the
/// ground: counted from the positions, and asserted where the issue found
/// strandings. And every walk reaches the landing: up to 4 of the 200 under
/// a radius of 0.5 used to stop on a stair's nose for good, with their
/// floor, once a move ended inside the nose's contact band (#1011).
fn low_stairs_never_cost_a_capsule_its_floor(rise: f32, meets_the_nose: [bool; 2]) {
    let world = stairs(rise);
    for (body, meets) in capsules().into_iter().zip(meets_the_nose) {
        let mut beside = 0;
        for degrees in [0.0, 15.0, 30.0, 45.0, 60.0] {
            for speed in [0.25, 0.5, 1.0, 2.0, 4.0] {
                for start in 0..8u8 {
                    let x = 2.0 - body.radius - SKIN - 0.02 - 0.0037 * f32::from(start);
                    let context = format!("{}, {degrees} degrees at {speed} from {x}", body.name);
                    let walk = heading(degrees, speed);
                    let mut state = body.standing(x, 0.0);
                    let ticks = (3.6 / (walk.x * DT)) as usize;
                    for tick in 0..ticks {
                        let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                        let floor = state.floor.map(|floor| floor.id);
                        assert!(
                            floor.is_some(),
                            "{context}, step {tick}: no floor at {state:?}"
                        );
                        if floor == Some(14) {
                            break;
                        }
                        if !contacts.wall && rests_beside_the_nose(&body, state.position, rise) {
                            beside += 1;
                        }
                    }
                    assert_eq!(
                        state.floor.map(|floor| floor.id),
                        Some(14),
                        "{context}: never reached the landing, {state:?}"
                    );
                }
            }
        }
        assert!(
            !meets || beside > 0,
            "{}, rise {rise}: no step ended beside a nose",
            body.name
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn stairs_0_15_high_never_cost_a_capsule_its_floor() {
    low_stairs_never_cost_a_capsule_its_floor(0.15, [false, true]);
}

#[wasm_bindgen_test(unsupported = test)]
fn stairs_0_2_high_never_cost_a_capsule_its_floor() {
    low_stairs_never_cost_a_capsule_its_floor(0.2, [true, true]);
}

#[wasm_bindgen_test(unsupported = test)]
fn stairs_0_25_high_never_cost_a_capsule_its_floor() {
    low_stairs_never_cost_a_capsule_its_floor(0.25, [true, false]);
}

#[wasm_bindgen_test(unsupported = test)]
fn stairs_0_3_high_never_cost_a_capsule_its_floor() {
    low_stairs_never_cost_a_capsule_its_floor(0.3, [true, false]);
}

/// The mover's contact band at [`SKIN`]: a round body within 1.25 slops of a
/// collider, its slop a sixteenth of the skin (physics.md 19).
const BAND: f32 = 1.25 * SKIN / 16.0;

/// From the nose of the first stair, the edge along z at x = 2 and y =
/// `rise`, to the centre of a round `body`'s bottom at `position`, in the
/// plane across the edge and in `f64`: geometry alone. The nose is the
/// nearest part of the stair while that centre is behind it and above it.
fn from_the_nose(body: &Body, position: Vec3, rise: f32) -> (f64, f64) {
    let foot = body.foot(position);
    (f64::from(foot.x) - 2.0, f64::from(foot.y) - f64::from(rise))
}

/// The issue's capsule (#1011): radius 0.5, its bottom's centre 0.7146 mm
/// from the nose of the first of stairs 0.2 high, inside the contact band,
/// where a walk left it having touched nothing. Returns it, where it is,
/// the unit normal from the nose to its bottom's centre across the edge,
/// and that gap.
fn the_capsule_left_in_the_band() -> (Body, Vec3, (f64, f64), f64) {
    let body = Body::capsule("capsule", 0.5, 0.4);
    let at = v3(1.841_734_6, 1.075_044_3, 0.471_404_7);
    let (back, above) = from_the_nose(&body, at, 0.2);
    assert!(
        back < 0.0 && above > 0.0,
        "the nose is not the nearest part"
    );
    let apart = back.hypot(above);
    let gap = apart - f64::from(body.radius);
    assert!(
        (0.0..f64::from(BAND)).contains(&gap),
        "{gap} is not inside the band"
    );
    (body, at, (back / apart, above / apart), gap)
}

/// Defect (#1011): a capsule inside the contact band of a step's nose it
/// stands on (the nose is a floor there, leaning 18 degrees) is not moved by
/// a slide at all. The nose met it at `t = 0` and turned the motion along
/// itself; what rounding left of that motion along the normal pointed in,
/// by 2.3e-10, and was read as motion into the nose on every pass. Oracle:
/// physics.md 16 (motion left after a floor keeps its part across `up`
/// whole and only its part along `up` changes to keep it on the face) and
/// the geometry of the nose in `f64`. The issue's step: a walk of 1 a
/// second at 45 degrees with a step's fall. It ends moved by the walk
/// across `up`, to the bit, with the rise that keeps it along the nose's
/// tangent, on the stair as a floor, and no nearer the nose.
#[wasm_bindgen_test(unsupported = test)]
fn a_slide_from_inside_the_contact_band_of_a_step_nose_turns_along_it() {
    let (body, at, normal, gap) = the_capsule_left_in_the_band();
    let world = stairs(0.2);
    let config = config(Vec3::Y, SKIN, THRESHOLD);
    let walk = heading(45.0, 1.0);
    let delta = v3(walk.x * DT, -GRAVITY * DT * DT, walk.z * DT);
    let (moved, contacts) =
        slide(&body.shape, at, delta, &world[..], ALL_LAYERS, &config).expect("a slice answers");
    assert!(contacts.floor, "{contacts:?}");
    assert_eq!(contacts.last_floor_id, Some(10), "{contacts:?}");
    assert_eq!((moved.x, moved.z), (delta.x, delta.z), "moved {moved}");
    let rise = -f64::from(delta.x) * normal.0 / normal.1;
    assert!(
        (f64::from(moved.y) - rise).abs() < 1e-7,
        "moved {moved}, expected a rise of {rise}"
    );
    let (back, above) = from_the_nose(&body, at + moved, 0.2);
    let after = back.hypot(above) - f64::from(body.radius);
    assert!(after >= gap - 1e-6, "{after} from the nose, from {gap}");
}

/// Defect (#1011): `move_and_collide` from inside the contact band stops a
/// motion along the face for what rounding leaves of it along the normal.
/// Oracle: physics.md 15 (a body moved along the face that stopped it is
/// not blocked by it) and 19 (within the band a motion meets the collider
/// when it goes into the normal by more than `1e-5` of its length). The
/// issue's capsule is moved by the motion the slide's turn leaves, whose
/// part into the nose the test measures in `f64` to be under half that
/// bound (it is about a millionth of the motion's length, and far less
/// than the gap): it moves the whole way and meets nothing, as it does with
/// four units in the last place more height. The same motion with a
/// thousandth of its length into the nose is stopped where it stands.
#[wasm_bindgen_test(unsupported = test)]
fn a_motion_along_a_step_nose_from_inside_its_contact_band_is_not_stopped() {
    let (body, at, normal, gap) = the_capsule_left_in_the_band();
    let world = stairs(0.2);
    let config = config(Vec3::Y, SKIN, THRESHOLD);
    let along = v3(0.011_785_113, 0.003_926_336_3, 0.011_785_113);
    let lifted = v3(along.x, f32::from_bits(along.y.to_bits() + 4), along.z);
    let length = f64::from(along.length());
    for motion in [along, lifted] {
        let into = -(f64::from(motion.x) * normal.0 + f64::from(motion.y) * normal.1);
        assert!(
            into.abs() < 5e-6 * length && into < gap,
            "{motion} goes {into} into the nose"
        );
        let (moved, hit) =
            move_and_collide(&body.shape, at, motion, &world[..], ALL_LAYERS, &config)
                .expect("a slice answers");
        assert_eq!((moved, hit), (motion, None), "{motion}");
    }
    let press = (1e-3 * length) as f32;
    let pressed = along - v3(normal.0 as f32, normal.1 as f32, 0.0) * press;
    let (moved, hit) = move_and_collide(&body.shape, at, pressed, &world[..], ALL_LAYERS, &config)
        .expect("a slice answers");
    let hit = hit.expect("a motion into the nose meets it");
    assert_eq!((moved, hit.t, hit.id), (Vec3::ZERO, 0.0, 10), "{hit:?}");
}

/// Defect (#1011): a capsule walking up low stairs ends a move inside the
/// contact band of the first stair's nose, having touched nothing, and
/// never moves again: it has a floor, is asked to walk, and its position
/// is bit-equal step after step. Oracle: the requirement (a walking body
/// covers its motion across `up` when nothing stops it, physics.md 16 and
/// 17) and geometry. The issue's walk: a capsule of radius 0.5 from
/// (1.2074, 0.91, 0) at 1 a second, 45 degrees from straight at stairs 0.2
/// high. A step must end inside the band with no wall met, which the test
/// counts from the positions; every step that meets no wall and climbs
/// nothing covers the walk's length across `up`; and the walk, given time
/// to cover 3.6 across the 2.4 of stairs, ends standing on the landing.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_left_inside_the_contact_band_of_a_step_nose_walks_on() {
    let rise = 0.2;
    let world = stairs(rise);
    let body = Body::capsule("capsule", 0.5, 0.4);
    let walk = heading(45.0, 1.0);
    let mut state = MoverState {
        position: v3(1.2074, 0.91, 0.0),
        ..body.standing(0.0, 0.0)
    };
    let mut inside = 0;
    let ticks = (3.6 / (walk.x * DT)) as usize;
    for tick in 0..ticks {
        let before = state.position;
        let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
        let floor = state.floor.map(|floor| floor.id);
        assert!(floor.is_some(), "step {tick}: no floor at {state:?}");
        if !contacts.wall && !contacts.stepped {
            let across = run(before, state.position);
            assert!(
                (across - DT).abs() < 1e-5,
                "step {tick}: moved {across} from {before} to {state:?}"
            );
        }
        let (back, above) = from_the_nose(&body, state.position, rise);
        let gap = back.hypot(above) - f64::from(body.radius);
        if !contacts.wall && back < 0.0 && above > 0.0 && gap < f64::from(BAND) {
            inside += 1;
        }
    }
    assert!(inside > 0, "no step ended inside the band: {state:?}");
    assert_eq!(state.floor.map(|floor| floor.id), Some(14), "{state:?}");
    let gap = state.position.y - 5.0 * rise - body.half_height;
    assert!((-1e-5..=SKIN * REST + 1e-5).contains(&gap), "{state:?}");
}

/// A ramp falling toward +x at `degrees` from level to meet the ground on
/// the line x = `foot`, uniform along z, id 3.
fn ramp_down_to(foot: f32, degrees: f32) -> Collider<Vec3> {
    let angle = degrees.to_radians();
    let normal = v3(angle.sin(), angle.cos(), 0.0);
    // The box is centred on (-4, 3); the plane passes through (foot, 0).
    let offset = normal.x * (foot + 4.0) + normal.y * (0.0 - 3.0);
    block(3, v3(-10.0, 0.0, -60.0), v3(2.0, 6.0, 60.0)).with_cut(Cut::new(normal, offset))
}

/// Defect (#1001): a capsule that comes down a ramp into a low step is
/// held at the step's nose above the ramp's foot, further up than a body
/// rests, and is left with no floor: up to 12 of 120 walks stranded there
/// once a body resting beside a nose kept its floor. Oracle: the
/// requirement (the nose is the edge of the step's top, beside the body
/// and not under it, so the body stands on the floor under it within the
/// snap distance, physics.md 13, and climbs the step, 17). A walkable ramp
/// meets the ground at or just before a step from x = 2; each capsule
/// walks down it at 0 to 60 degrees and 0.25 to 4 a second, from eight
/// starts 3.7 mm apart. It has a floor
/// after every step, and ends standing on the step.
#[wasm_bindgen_test(unsupported = test)]
fn a_ramp_down_into_a_low_step_is_walked_onto_the_step() {
    let [wide, slim] = capsules();
    let valleys = [
        (wide, 20.0, 0.3, 1.8),
        (slim, 20.0, 0.15, 1.8),
        (slim, 30.0, 0.2, 1.8),
        (slim, 30.0, 0.3, 2.0),
    ];
    for (body, slope, rise, foot) in valleys {
        let ramp = ramp_down_to(foot, slope);
        let step = block(2, v3(2.0, 0.0, -60.0), v3(30.0, rise, 60.0));
        let world = [ground(), step, ramp];
        let (sin, cos) = slope.to_radians().sin_cos();
        for degrees in [0.0, 30.0, 60.0] {
            for speed in [0.25, 1.0, 4.0] {
                for start in 0..8u8 {
                    let x = foot - 0.9 - 0.0037 * f32::from(start);
                    let context = format!(
                        "{}, a {slope} degree ramp to {foot}, rise {rise}, {degrees} degrees \
                         at {speed} from {x}",
                        body.name
                    );
                    // On the ramp: its bottom's centre a radius and a skin
                    // from the plane through (foot, 0).
                    let height = (foot - x) * sin / cos + (body.radius + SKIN) / cos;
                    let mut state = MoverState {
                        position: v3(x, height + body.half_height - body.radius, 0.0),
                        velocity: Vec3::ZERO,
                        floor: Some(Floor {
                            normal: v3(sin, cos, 0.0),
                            id: 3,
                        }),
                    };
                    let walk = heading(degrees, speed);
                    let ticks = (2.0 / (walk.x * DT)) as usize;
                    for tick in 0..ticks {
                        stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                        assert!(
                            state.floor.is_some(),
                            "{context}, step {tick}: no floor at {state:?}"
                        );
                    }
                    assert_eq!(state.floor.map(|floor| floor.id), Some(2), "{context}");
                    assert!(state.position.x > 2.0 + body.radius, "{context}: {state:?}");
                    let gap = state.position.y - rise - body.half_height;
                    assert!(
                        (-1e-5..=SKIN * REST + 1e-5).contains(&gap),
                        "{context}: {state:?}"
                    );
                }
            }
        }
    }
}

/// Defect (#1001, at a slope): a body walking on level ground into the
/// foot of a slope too steep to stand on ends a move inside the slope's
/// skin, where its ground probe meets the slope before the ground, and is
/// left with no floor: a box, a capsule and a ball alike, in 25 to 82 of
/// 240 walks at a 50 degree slope. And the rule that must survive the fix
/// (0.14.0): a slope too steep to stand on is never the floor, and gives a
/// body no height. Oracle: physics.md 13 and 16. Each body walks at the
/// slope of `a_slope_too_steep_to_stand_on_...` from 0.02 short of its
/// foot. After every step it stands on the ground, never on the slope,
/// and its bottom is no higher than a body rests.
#[wasm_bindgen_test(unsupported = test)]
fn the_foot_of_a_steep_slope_never_costs_a_walking_body_its_floor() {
    for steep in [50.0, 63.0, 85.0] {
        let world = [ground(), slope(2, steep)];
        for body in Body::all() {
            for degrees in [0.0, 30.0, 60.0] {
                for speed in [0.25, 1.0, 4.0] {
                    for start in 0..4u8 {
                        let x = 2.0 - body.half_width - SKIN - 0.02 - 0.0037 * f32::from(start);
                        let context = format!(
                            "{}, a {steep} degree slope, {degrees} degrees at {speed} from {x}",
                            body.name
                        );
                        let walk = heading(degrees, speed);
                        let mut state = body.standing(x, 0.0);
                        for tick in 0..60 {
                            stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                            assert_eq!(
                                state.floor.map(|floor| floor.id),
                                Some(1),
                                "{context}, step {tick}: {state:?}"
                            );
                            let gap = state.position.y - body.half_height;
                            assert!(
                                (-1e-5..=SKIN * REST + 1e-5).contains(&gap),
                                "{context}, step {tick}: {state:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The rule of 0.14.0 that the fix for #1001 must keep, at the mover: a
/// snap never reaches a floor through a slope under the body. Defect: a
/// ground probe that looks past any face for the floor stands a body on
/// the ground while a steep slope still holds it above it. Oracle:
/// physics.md 13 (past a slope, a body is on the floor only where it
/// already rests on it, within twice the skin). A kerb 0.08 high ends in a
/// chamfer too steep to stand on, falling 2 in 1 from (2, 0.08) to the
/// ground at x = 2.04, which runs on under it: within the 0.1 probe of a
/// body on the kerb. A box and a small ball walk off the kerb over the
/// chamfer. Whenever either is said to stand on the ground, its bottom is
/// within twice the skin of it; and it ends resting on the ground.
#[wasm_bindgen_test(unsupported = test)]
fn a_walk_off_a_chamfered_kerb_stands_on_the_ground_only_once_down() {
    let top = 0.08;
    let normal = v3(2.0, 1.0, 0.0) / 5.0f32.sqrt();
    let (min, max) = (v3(-10.0, 0.0, -60.0), v3(2.04, top, 60.0));
    let centre = (min + max) * 0.5;
    let offset = normal.x * (2.0 - centre.x) + normal.y * (top - centre.y);
    let kerb = block(2, min, max).with_cut(Cut::new(normal, offset));
    let world = [ground(), kerb];
    for body in [Body::cuboid(), Body::ball(0.1)] {
        for degrees in [0.0, 30.0] {
            for speed in [0.25, 0.5, 1.0] {
                for start in 0..8u8 {
                    let x = 2.0 - body.half_width - 0.1 - 0.0037 * f32::from(start);
                    let context = format!("{}, {degrees} degrees at {speed} from {x}", body.name);
                    let walk = heading(degrees, speed);
                    let mut state = MoverState {
                        position: v3(x, top + body.half_height + SKIN, 0.0),
                        velocity: Vec3::ZERO,
                        floor: Some(Floor {
                            normal: Vec3::Y,
                            id: 2,
                        }),
                    };
                    let ticks = ((2.0 * body.half_width + 0.5) / (walk.x * DT)) as usize;
                    for tick in 0..ticks {
                        stride(&body, &mut state, &world, walk, 0.0);
                        let gap = state.position.y - body.half_height;
                        assert!(
                            state.floor.map(|floor| floor.id) != Some(1)
                                || gap <= 2.0 * SKIN + 1e-5,
                            "{context}, step {tick}: on the ground from {gap} above it"
                        );
                    }
                    assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
                    let gap = state.position.y - body.half_height;
                    assert!(
                        (-1e-5..=SKIN * REST + 1e-5).contains(&gap),
                        "{context}: {state:?}"
                    );
                }
            }
        }
    }
}

/// Defect (#1002): a box walking at a riser reports a step on a step in
/// which it climbs nothing. Its lifted move ends short of the riser's face
/// (rounding, at a walk that divides the distance to it), it comes down on
/// the floor it left, inside the gap the plain move keeps, and that gain is
/// kept as a step; the next step climbs and reports another, so five
/// stairs report seven steps. Oracle: the requirement and geometry. The
/// issue's walk: a box from x = 1 at five stairs 0.25 high and 0.6 apart
/// whose first riser is at x = 2, exactly 30 moves away at 1 a second; and
/// the same at other speeds, headings and starts. Every step reported
/// raises the box onto the next stair, by its rise; five stairs report
/// five steps; a climb moves the box its move along the risers and, across
/// them, its move or its move and the two skins physics.md 17 moves it on
/// by; no other step moves it further than its move; and a step that meets
/// a riser and stays on its floor leaves the box no nearer that riser than
/// a skin, or than it began.
#[wasm_bindgen_test(unsupported = test)]
fn a_box_reports_one_step_for_each_stair_it_climbs() {
    let rise = 0.25;
    let world = stairs(rise);
    let body = Body::cuboid();
    // The next riser's face, from a floor's id: the ground's, then each
    // stair's.
    let riser = |floor: u64| {
        let stair = if floor == 1 { 0.0 } else { (floor - 9) as f32 };
        2.0 + 0.6 * stair
    };
    for degrees in [0.0, 30.0, 60.0] {
        for speed in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0] {
            for start in 0..6u8 {
                let x = 1.0 - 0.0031 * f32::from(start);
                let context = format!("{degrees} degrees at {speed} from {x}");
                let walk = heading(degrees, speed);
                let length = speed * DT;
                let mut state = body.standing(x, 0.0);
                let mut climbs = 0u64;
                let ticks = (5.0 / (walk.x * DT)) as usize;
                for tick in 0..ticks {
                    let before = state;
                    let contacts = stride(&body, &mut state, &world, walk, STEP_HEIGHT);
                    let moved = state.position - before.position;
                    let floor = state.floor.map(|floor| floor.id);
                    let context = format!("{context}, step {tick}: {before:?} to {state:?}");
                    if contacts.stepped {
                        assert_eq!(floor, Some(10 + climbs), "{context}");
                        climbs += 1;
                        assert!((moved.y - rise).abs() <= SKIN + 1e-5, "{context}");
                        assert!((moved.z - walk.z * DT).abs() <= 1e-5, "{context}");
                        let on = moved.x - walk.x * DT;
                        assert!(
                            on.abs() <= 1e-5 || (on - body.reach()).abs() <= 1e-5,
                            "{context}: moved on {on}"
                        );
                        continue;
                    }
                    assert_eq!(floor, before.floor.map(|floor| floor.id), "{context}");
                    assert!(
                        run(before.position, state.position) <= length * (1.0 + 1e-4) + 1e-6,
                        "{context}"
                    );
                    if contacts.wall && climbs < 5 {
                        let face = riser(before.floor.expect("it walks").id);
                        let gap = |position: Vec3| face - (position.x + body.half_width);
                        let (was, is) = (gap(before.position), gap(state.position));
                        assert!(
                            is >= was.min(SKIN) - 1e-6,
                            "{context}: {is} from the riser, from {was}"
                        );
                    }
                }
                assert_eq!(climbs, 5, "{context}: {state:?}");
                assert_eq!(state.floor.map(|floor| floor.id), Some(14), "{context}");
                let gap = state.position.y - 5.0 * rise - body.half_height;
                assert!((-1e-5..=SKIN + 1e-5).contains(&gap), "{context}: {state:?}");
            }
        }
    }
}

/// Defect (#1002): a box stopped a skin short of a riser that then creeps
/// at it by less than a skin a step reports a step for a move that climbs
/// nothing, or (under `block_epsilon` a step) never climbs. Oracle: the
/// requirement and geometry, in 2D. One long move stops a box a skin from
/// the face of a step 0.25 high at x = 2; it then creeps `length` a step.
/// Until it climbs, each step moves it `length` or leaves it be, reports
/// no step and keeps it off the face; it climbs in the step its move would
/// first reach the face, so within `skin / length` steps and one more, and
/// reports that step alone, in which it moves `length` and the two skins
/// physics.md 17 moves it on by and comes to rest a skin above the step.
#[wasm_bindgen_test(unsupported = test)]
fn a_box_creeping_at_a_riser_climbs_it_once() {
    let (half, height) = (Vec2::new(0.5, 0.9), 0.25);
    let world = [
        block(1, Vec2::new(-20.0, -1.0), Vec2::new(20.0, 0.0)),
        block(2, Vec2::new(2.0, 0.0), Vec2::new(20.0, height)),
    ];
    let body = Shape::Box { half };
    let options = MoverOptions {
        step_height: STEP_HEIGHT,
        ..MoverOptions::default()
    };
    for skin in [0.005, 0.01, 0.02] {
        let config = config(Vec2::Y, skin, THRESHOLD);
        // Under `block_epsilon` (1e-4), an odd fraction of the skin, and
        // lengths that divide it, which rounding may leave short of the
        // face.
        for length in [5e-5, 0.37 * skin, skin / 10.0, skin / 4.0, skin / 2.0] {
            let context = format!("skin {skin}, {length} a step");
            let mut state = MoverState {
                position: Vec2::new(1.0, half.y + skin),
                velocity: Vec2::new(0.5 / DT, -GRAVITY * DT),
                floor: Some(Floor {
                    normal: Vec2::Y,
                    id: 1,
                }),
            };
            let gap = |state: &MoverState<Vec2>| 2.0 - (state.position.x + half.x);
            // The long move takes no step: the plain move alone stops it.
            let plain = MoverOptions::default();
            let contacts = move_and_slide(&mut state, &body, DT, &world[..], &config, &plain)
                .expect("a slice answers");
            assert!(contacts.wall && !contacts.stepped, "{context}: {state:?}");
            assert!((gap(&state) - skin).abs() <= 1e-6, "{context}: {state:?}");
            let most = (skin / length) as usize + 2;
            let mut climbs = 0;
            for tick in 0..most + 20 {
                let before = state;
                state.velocity = Vec2::new(length / DT, state.velocity.y - GRAVITY * DT);
                let contacts = move_and_slide(&mut state, &body, DT, &world[..], &config, &options)
                    .expect("a slice answers");
                let moved = state.position.x - before.position.x;
                let context = format!("{context}, step {tick}: {before:?} to {state:?}");
                if contacts.stepped {
                    climbs += 1;
                    assert!(tick < most, "{context}");
                    assert_eq!(state.floor.map(|floor| floor.id), Some(2), "{context}");
                    assert!(
                        (moved - (length + 2.0 * skin)).abs() <= 1e-6,
                        "{context}: moved {moved}"
                    );
                    let rest = state.position.y - half.y - height;
                    assert!((rest - skin).abs() <= 1e-6, "{context}: rests {rest}");
                } else if climbs == 0 {
                    assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
                    assert!(
                        moved == 0.0 || (moved - length).abs() <= 1e-6,
                        "{context}: moved {moved}"
                    );
                    assert!(gap(&state) >= -1e-6, "{context}: {} past", -gap(&state));
                } else {
                    assert!((moved - length).abs() <= 1e-6, "{context}: moved {moved}");
                }
            }
            assert_eq!(climbs, 1, "{context}: {state:?}");
        }
    }
}

// ------------------------------------------- a fall pushed at a steep slope

/// A vector from its x, y and z; 2D drops z.
fn xyz<V: Vector>(x: f32, y: f32, z: f32) -> V {
    let mut out = V::ZERO;
    out[0] = x;
    out[1] = y;
    if V::AXES == 3 {
        out[2] = z;
    }
    out
}

/// `slope`'s scene in either space: the ground's top at y = 0 (id 1) and a
/// slope rising toward +x from the line x = 2 at `degrees` (id 2), its unit
/// normal (-sin, cos).
fn steep_scene<V: Vector>(degrees: f32) -> [Collider<V>; 2] {
    let angle = degrees.to_radians();
    let normal = xyz::<V>(-angle.sin(), angle.cos(), 0.0);
    let offset = normal[0] * (2.0 - 5.0) + normal[1] * (0.0 - 3.0);
    [
        block(1, xyz(-60.0, -1.0, -60.0), xyz(60.0, 0.0, 60.0)),
        block(2, xyz(2.0, 0.0, -60.0), xyz(8.0, 6.0, 60.0)).with_cut(Cut::new(normal, offset)),
    ]
}

/// A body falling at a steep slope: its shape, half its height, and its
/// half extent along x.
struct Faller<V> {
    name: &'static str,
    shape: Shape<V>,
    half_height: f32,
    half_width: f32,
}

/// #1012's box and capsule, a slimmer capsule and a ball.
fn fallers<V: Vector>() -> [Faller<V>; 4] {
    let capsule = |name, radius: f32, half_axis: f32| Faller {
        name,
        shape: Shape::Capsule {
            half_axis: xyz(0.0, half_axis, 0.0),
            radius,
        },
        half_height: half_axis + radius,
        half_width: radius,
    };
    [
        Faller {
            name: "box",
            shape: Shape::Box {
                half: xyz(0.5, 0.9, 0.5),
            },
            half_height: 0.9,
            half_width: 0.5,
        },
        capsule("capsule", 0.5, 0.4),
        capsule("slim capsule", 0.3, 0.6),
        Faller {
            name: "ball",
            shape: Shape::Ball { radius: 0.5 },
            half_height: 0.5,
            half_width: 0.5,
        },
    ]
}

/// How far `faller` at `position` is from the slope's plane, through
/// (2, 0) with unit normal `normal`, along that normal: negative inside
/// it. Plain geometry: the plane's distance to the point of the shape
/// furthest along `-normal`.
fn clearance<V: Vector>(faller: &Faller<V>, position: V, normal: V) -> f32 {
    let centre = (position[0] - 2.0) * normal[0] + position[1] * normal[1];
    let support = match faller.shape {
        Shape::Box { half } => (0..V::AXES)
            .map(|axis| normal[axis].abs() * half[axis])
            .sum(),
        Shape::Capsule { half_axis, radius } => (half_axis[1] * normal[1]).abs() + radius,
        Shape::Ball { radius } => radius,
        Shape::Convex(_) => unreachable!("a faller is a box, a capsule or a ball"),
    };
    centre - support
}

/// One step as a game runs it with no step height: `walk` across, gravity,
/// then the mover. Returns the velocity the game handed it and the
/// contacts.
fn fall_stride<V: Vector>(
    faller: &Faller<V>,
    state: &mut MoverState<V>,
    world: &[Collider<V>],
    walk: V,
) -> (V, Contacts<V>) {
    let mut velocity = walk;
    velocity[1] = state.velocity[1] - GRAVITY * DT;
    state.velocity = velocity;
    let config = config(xyz(0.0, 1.0, 0.0), SKIN, THRESHOLD);
    let contacts = move_and_slide(
        state,
        &faller.shape,
        DT,
        world,
        &config,
        &MoverOptions::default(),
    )
    .expect("a slice answers");
    (velocity, contacts)
}

/// The most steps a body takes to come down `height` pressed against a
/// slope whose angle has sine `sine`, at the slowest the rule lets it: a
/// pressed step takes the push no height and projects the fall onto the
/// face, so its velocity along `-up` goes from `v` to `sine² * (v + g dt)`
/// and it moves down by `sine² * (v + g dt) * dt`. Free fall before the
/// body reaches the slope comes down faster.
fn steps_to_slide_down(height: f32, sine: f32) -> usize {
    let (mut speed, mut fallen, mut steps) = (0.0f32, 0.0f32, 0);
    while fallen < height {
        speed = sine * sine * (speed + GRAVITY * DT);
        fallen += speed * DT;
        steps += 1;
    }
    steps
}

/// Walks every faller in `space`, from the air beside a slope too steep to
/// stand on, pushed into it along `heading` degrees from +x toward +z (3D
/// only) at each speed, until it stands at the foot.
///
/// Oracles: physics.md 16 and 17 as #1012 states the rule. A step that
/// meets the slope alone (a wall and no floor) stops the push as a wall
/// does, keeping only its part level along the face (its z), and projects
/// the fall onto the face: with `f` the velocity the game handed it along
/// `up`, the velocity left is `f * (cos * sin, sin²)` across and along `up`
/// and the push's z, and the body moves along z by the push's z. While it
/// has no floor every step brings it lower (it neither hangs nor climbs),
/// and it is never inside the slope. It comes down no slower than
/// `steps_to_slide_down` allows, then stands on the ground, resting within
/// twice the skin of it (13), and comes to hold still across `up`: the
/// floor holds the fall, and the push is stopped.
fn falls_down_a_steep_slope<V: Vector>(space: &str, headings: &[f32]) {
    for steep in [50.0f32, 63.0, 85.0] {
        let world = steep_scene::<V>(steep);
        let (sin, cos) = steep.to_radians().sin_cos();
        let normal = xyz::<V>(-sin, cos, 0.0);
        for faller in fallers::<V>() {
            let (top, bottom) = (2.4, 2.4 - faller.half_height);
            // 0.05 short of the slope at the body's bottom.
            let x = 2.0 + bottom * cos / sin - faller.half_width - 0.05;
            let most = steps_to_slide_down(bottom, sin) + 2;
            for &degrees in headings {
                for speed in [0.25, 1.0, 4.0, 10.0] {
                    let angle = f32::to_radians(degrees);
                    let walk = xyz::<V>(angle.cos() * speed, 0.0, angle.sin() * speed);
                    let context = format!(
                        "{space} {}, {steep} degrees, {degrees} at {speed}",
                        faller.name
                    );
                    let mut state = MoverState {
                        position: xyz(x, top, 0.0),
                        velocity: V::ZERO,
                        floor: None,
                    };
                    let (mut pressed, mut landed, mut last) = (0, None, Vec::new());
                    for tick in 0..most + 30 {
                        let before = state;
                        let (asked, contacts) = fall_stride(&faller, &mut state, &world, walk);
                        let context = format!("{context}, step {tick}: {before:?} to {state:?}");
                        let gap = clearance(&faller, state.position, normal);
                        assert!(gap >= -1e-4, "{context}: inside the slope by {gap}");
                        if state.floor.is_none() {
                            assert!(landed.is_none(), "{context}: left the ground");
                            assert!(state.position[1] < before.position[1], "{context}");
                        } else if landed.is_none() {
                            assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
                            landed = Some(tick);
                        }
                        if contacts.wall && !contacts.floor && state.floor.is_none() {
                            pressed += 1;
                            let f = asked[1];
                            let along = if V::AXES == 3 { walk[2] } else { 0.0 };
                            let expected = xyz::<V>(f * cos * sin, f * sin * sin, along);
                            let tolerance = 1e-4 * (speed + f.abs());
                            for axis in 0..V::AXES {
                                let error = (state.velocity[axis] - expected[axis]).abs();
                                assert!(error <= tolerance, "{context}: axis {axis}, {expected:?}");
                            }
                            if V::AXES == 3 {
                                let along = state.position[2] - before.position[2];
                                let error = (along - walk[2] * DT).abs();
                                assert!(error <= 1e-5, "{context}: moved {along} along z");
                            }
                        }
                        if landed.is_some() {
                            let rest = state.position[1] - faller.half_height;
                            assert!((-1e-5..=2.0 * SKIN + 1e-5).contains(&rest), "{context}");
                            assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
                            last.push((state.position[0], state.position[1]));
                        }
                    }
                    assert!(
                        pressed >= 3,
                        "{context}: met the slope in the air {pressed} times"
                    );
                    let at = landed.unwrap_or_else(|| panic!("{context}: never landed"));
                    assert!(at < most, "{context}: landed at step {at}, over {most}");
                    let held = &last[last.len() - 10..];
                    assert!(
                        held.iter().all(|&place| place == held[0]),
                        "{context}: {held:?}"
                    );
                }
            }
        }
    }
}

/// Defect (#1012): a body in the air pushed at a slope too steep to stand
/// on, faster than `0.33 * tan(slope)` a second at 60 steps a second and
/// gravity 20, hung where it met the face with no floor: the climb the
/// push's projection gained was taken back with the fall. In 2D the push
/// is stopped whole; the fall must still slide down.
#[wasm_bindgen_test(unsupported = test)]
fn a_fall_pushed_at_a_steep_slope_slides_down_it_in_2d() {
    falls_down_a_steep_slope::<Vec2>("2D", &[0.0]);
}

/// Defect (#1012), in 3D, pushed straight at the slope and across it: a
/// push with a part along the face keeps that part as a wall keeps it, and
/// the fall still slides down.
#[wasm_bindgen_test(unsupported = test)]
fn a_fall_pushed_at_a_steep_slope_slides_down_it_in_3d() {
    falls_down_a_steep_slope::<Vec3>("3D", &[0.0, 30.0, 60.0]);
}

/// #1012's own cases: a box of half-extents (0.5, 0.9, 0.5) and a capsule
/// of radius 0.5 and half-axis 0.4, from (1, 2.4) with no floor, pushed
/// at 4 a second along +x at the 63 degree slope, hung at x = 1.9268744,
/// 0.8598155 above the ground, and at x = 2.0342762, 0.68087363 above it,
/// for as long as they were pushed. Oracle: as above; each stands on the
/// ground within the second and then holds still for three more.
fn the_issue_s_fall<V: Vector>(space: &str) {
    let world = steep_scene::<V>(63.0);
    let [cuboid, capsule, _, _] = fallers::<V>();
    for faller in [cuboid, capsule] {
        let mut state = MoverState {
            position: xyz(1.0, 2.4, 0.0),
            velocity: V::ZERO,
            floor: None,
        };
        for _ in 0..60 {
            fall_stride(&faller, &mut state, &world, xyz(4.0, 0.0, 0.0));
        }
        let context = format!("{space} {}: {state:?}", faller.name);
        assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
        let rest = state.position[1] - faller.half_height;
        assert!((-1e-5..=2.0 * SKIN + 1e-5).contains(&rest), "{context}");
        let held = state.position;
        for tick in 0..180 {
            fall_stride(&faller, &mut state, &world, xyz(4.0, 0.0, 0.0));
            assert_eq!(
                state.position, held,
                "{context}, held step {tick}: {state:?}"
            );
            assert_eq!(state.floor.map(|floor| floor.id), Some(1), "{context}");
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn the_box_and_the_capsule_of_1012_come_down_and_stand_at_the_foot() {
    the_issue_s_fall::<Vec2>("2D");
    the_issue_s_fall::<Vec3>("3D");
}
