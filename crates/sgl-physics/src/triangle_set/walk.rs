//! A capsule walking on a [`TriangleSet`] through [`move_and_slide`]: level
//! geometry tessellated the way a modelling tool exports it, every flat
//! face split into many triangles that meet at seams. The oracles are the
//! geometry itself (heights, slopes, wall planes) and the motion asked for:
//! a seam between two coplanar triangles must cost a body nothing.

use sgl_core::math::Vec3;
use wasm_bindgen_test::wasm_bindgen_test;

use crate::collider_set::ColliderSet;
use crate::config::{MoverConfig, MoverSettings};
use crate::contacts::Contacts;
use crate::ground::ground_under;
use crate::mover::{MoverOptions, MoverState, move_and_slide};
use crate::query::ray;
use crate::shape::{ALL_LAYERS, Collider, Shape};
use crate::slide::slide;
use crate::triangle_set::TriangleSet;
use crate::world::World;

const DT: f32 = 1.0 / 60.0;
const GRAVITY: f32 = 20.0;
const SKIN: f32 = 0.01;
const RADIUS: f32 = 0.3;
const HEIGHT: f32 = 1.8;
const FLOOR_ID: u64 = 1;
const RAMP_ID: u64 = 2;
const WALL_ID: u64 = 3;
const CEILING_ID: u64 = 4;
const STAIRS_ID: u64 = 5;

/// Triangles as a game builds them from a model: positions and indices.
#[derive(Default)]
struct Mesh {
    positions: Vec<Vec3>,
    indices: Vec<u32>,
    ids: Vec<u64>,
}

impl Mesh {
    /// The quad `a b c d` (in order round its edge) as two triangles, split
    /// along `a c` or `b d` so neighbouring quads' diagonals alternate.
    fn quad(&mut self, corners: [Vec3; 4], flip: bool, id: u64) {
        let base = u32::try_from(self.positions.len()).unwrap();
        self.positions.extend(corners);
        let [a, b, c, d] = [base, base + 1, base + 2, base + 3];
        if flip {
            self.indices.extend([a, b, d, b, c, d]);
        } else {
            self.indices.extend([a, b, c, a, c, d]);
        }
        self.ids.extend([id, id]);
    }

    /// A grid of `cells` quads over the parallelogram from `origin` along
    /// `u` and `v`, each `u` and `v` long: a flat face cut into
    /// `2 * cells.0 * cells.1` triangles.
    fn sheet(&mut self, origin: Vec3, u: Vec3, v: Vec3, cells: (u32, u32), id: u64) {
        for i in 0..cells.0 {
            for j in 0..cells.1 {
                #[allow(clippy::cast_precision_loss)]
                let p = origin + u * i as f32 + v * j as f32;
                self.quad([p, p + u, p + u + v, p + v], (i + j) % 2 == 1, id);
            }
        }
    }

    fn set(&self) -> TriangleSet {
        TriangleSet::new(&self.positions, &self.indices, &self.ids).unwrap()
    }
}

/// A floor at y = 0 from -10 to 10 on x and z, in half-metre cells.
fn floor(mesh: &mut Mesh) {
    mesh.sheet(
        Vec3::new(-10.0, 0.0, -10.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        (40, 40),
        FLOOR_ID,
    );
}

fn config() -> MoverConfig<Vec3> {
    MoverConfig::new(MoverSettings {
        up: Vec3::Y,
        skin: SKIN,
        snap_distance: 0.1,
        normal_threshold: 0.7,
        block_epsilon: 1e-4,
    })
}

fn capsule(height: f32) -> Shape<Vec3> {
    Shape::Capsule {
        half_axis: Vec3::new(0.0, height * 0.5 - RADIUS, 0.0),
        radius: RADIUS,
    }
}

/// A body of `height` standing with its feet at `feet`, a skin above them.
fn standing(feet: Vec3, height: f32) -> MoverState<Vec3> {
    MoverState {
        position: feet + Vec3::new(0.0, height * 0.5 + SKIN, 0.0),
        velocity: Vec3::ZERO,
        floor: None,
    }
}

/// Steps `state` `steps` times at the walking velocity `run` (across `up`)
/// under gravity, as a game's controller would, and returns every step's
/// contacts.
fn walk(
    state: &mut MoverState<Vec3>,
    body: &Shape<Vec3>,
    run: Vec3,
    steps: usize,
    world: &(impl World<Vec3> + ?Sized),
    options: &MoverOptions,
) -> Vec<Contacts<Vec3>> {
    let config = config();
    (0..steps)
        .map(|_| {
            state.velocity = Vec3::new(run.x, state.velocity.y - GRAVITY * DT, run.z);
            move_and_slide(state, body, DT, world, &config, options).expect("the set answers")
        })
        .collect()
}

/// Defect: a body walking across a floor cut into many triangles meets the
/// seams between them as edges (ghost collisions) and stops or hops.
/// Oracle: the run asked for: 3 m/s along x and 1 along z for two seconds
/// covers (6, 2) on a flat floor, with the feet a skin above y = 0, and the
/// body is on the floor at every step.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_walks_across_a_tessellated_floor_without_snagging_on_seams() {
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    let world = mesh.set();
    let body = capsule(HEIGHT);
    let start = Vec3::new(-5.13, 0.0, -3.07);
    let mut state = standing(start, HEIGHT);
    let run = Vec3::new(3.0, 0.0, 1.0);
    let contacts = walk(
        &mut state,
        &body,
        run,
        120,
        &world,
        &MoverOptions::default(),
    );
    for (step, c) in contacts.iter().enumerate() {
        assert!(!c.wall, "step {step} met a seam as a wall: {c:?}");
        assert!(state.floor.is_some(), "step {step} left the floor");
    }
    let travelled = state.position - standing(start, HEIGHT).position;
    assert!((travelled.x - 6.0).abs() < 1e-3, "{travelled:?}");
    assert!((travelled.z - 2.0).abs() < 1e-3, "{travelled:?}");
    // Never below the floor, and never further above it than the skin and
    // the convex kernel's slop against a triangle (a hundredth of the
    // capsule's radius): a seam is no step.
    let feet = state.position.y - HEIGHT * 0.5;
    assert!(
        (0.0..=SKIN + RADIUS * 0.01).contains(&feet),
        "feet at {feet}"
    );
    assert_eq!(state.floor.map(|f| f.id), Some(FLOOR_ID));
    assert_eq!(state.floor.map(|f| f.normal), Some(Vec3::Y));
}

/// A ramp rising `rise` over `run` along x from x = 0, cut into cells, at
/// the floor's edge, and the floor at its top continuing from x = run.
fn ramp(mesh: &mut Mesh, run: f32, rise: f32) {
    let cells = 12;
    #[allow(clippy::cast_precision_loss)]
    let step = 1.0 / cells as f32;
    mesh.sheet(
        Vec3::new(0.0, 0.0, -3.0),
        Vec3::new(run * step, rise * step, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        (cells, 12),
        RAMP_ID,
    );
    mesh.sheet(
        Vec3::new(run, rise, -3.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        (12, 12),
        RAMP_ID,
    );
}

/// Defect: a walkable ramp of many triangles stops a body at a seam, or
/// the body cannot climb it. Oracle: the ramp's geometry. A 25° ramp
/// (under the 45° a 0.7 threshold allows) climbed from its foot carries
/// the body to its top, onto the upper floor, at its height.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_climbs_a_tessellated_walkable_ramp() {
    let mut mesh = Mesh::default();
    mesh.sheet(
        Vec3::new(-6.0, 0.0, -3.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        (12, 12),
        FLOOR_ID,
    );
    let (run, rise) = (6.0, 6.0 * 25f32.to_radians().tan());
    ramp(&mut mesh, run, rise);
    let world = mesh.set();
    let body = capsule(HEIGHT);
    let mut state = standing(Vec3::new(-2.0, 0.0, 0.1), HEIGHT);
    let contacts = walk(
        &mut state,
        &body,
        Vec3::new(4.0, 0.0, 0.0),
        180,
        &world,
        &MoverOptions::default(),
    );
    assert!(
        contacts.iter().all(|c| !c.wall),
        "a seam or the foot was a wall"
    );
    let feet = state.position.y - HEIGHT * 0.5;
    assert!(
        state.position.x > run + 1.0,
        "stopped at x = {}",
        state.position.x
    );
    assert!(
        (feet - rise).abs() < 0.02,
        "feet at {feet}, the top is at {rise}"
    );
    assert_eq!(state.floor.map(|f| f.id), Some(RAMP_ID));
}

/// Defect: a slope too steep to stand on, cut into triangles, is climbed a
/// little at a time through its seams. Oracle: the threshold: a 60° slope
/// (steeper than the 45° a 0.7 threshold allows) stops a body walking into
/// it at its foot, never higher than a step's worth of rounding.
#[wasm_bindgen_test(unsupported = test)]
fn a_tessellated_slope_too_steep_to_stand_on_is_a_wall() {
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    let (run, rise) = (2.0, 2.0 * 60f32.to_radians().tan());
    ramp(&mut mesh, run, rise);
    let world = mesh.set();
    let body = capsule(HEIGHT);
    let mut state = standing(Vec3::new(-2.0, 0.0, 0.1), HEIGHT);
    let contacts = walk(
        &mut state,
        &body,
        Vec3::new(4.0, 0.0, 0.0),
        120,
        &world,
        &MoverOptions::default(),
    );
    assert!(contacts.iter().any(|c| c.wall));
    let feet = state.position.y - HEIGHT * 0.5;
    assert!(feet < 0.25, "climbed the cliff to {feet}");
    assert!(
        state.position.x < 0.5,
        "walked into the cliff to {}",
        state.position.x
    );
}

/// Defect: a wall of many triangles stops a body sliding along it at a seam.
/// Oracle: the wall's plane and the run along it: walking at 3 m/s into a
/// wall at x = 2 (diagonally, 3 m/s along z too) keeps the body a radius
/// and a skin from the wall and covers the full 3 m/s along z.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_slides_along_a_tessellated_wall_without_snagging() {
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    // The wall at x = 2, from z = -8 to 8 and y = 0 to 3, in 0.4 m cells.
    mesh.sheet(
        Vec3::new(2.0, 0.0, -8.0),
        Vec3::new(0.0, 0.0, 0.4),
        Vec3::new(0.0, 0.4, 0.0),
        (40, 8),
        WALL_ID,
    );
    let world = mesh.set();
    let body = capsule(HEIGHT);
    let mut state = standing(Vec3::new(1.0, 0.0, -6.0), HEIGHT);
    let run = Vec3::new(3.0, 0.0, 3.0);
    let contacts = walk(&mut state, &body, run, 60, &world, &MoverOptions::default());
    assert!(
        contacts
            .iter()
            .any(|c| c.wall && c.last_wall_id == Some(WALL_ID))
    );
    let gap = 2.0 - (state.position.x + RADIUS);
    assert!(
        (SKIN * 0.5..=SKIN * 1.1).contains(&gap),
        "gap to the wall {gap}"
    );
    let along = state.position.z - standing(Vec3::new(1.0, 0.0, -6.0), HEIGHT).position.z;
    assert!(
        (along - 3.0).abs() < 1e-3,
        "slid {along} along the wall in a second"
    );
    assert!(state.floor.is_some());
}

/// A ceiling at `y` from x = 0 to 6 and z = -3 to 3: a low passage's roof.
fn ceiling(mesh: &mut Mesh, y: f32) {
    mesh.sheet(
        Vec3::new(0.0, y, -3.0),
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::new(0.5, 0.0, 0.0),
        (12, 12),
        CEILING_ID,
    );
}

/// Defect: a ceiling of many triangles lets a jumping head through a seam,
/// or a crouched body walking under it snags on the seams overhead. Oracle:
/// the ceiling's height. A body jumping under a roof at 2.2 m stops with
/// its head a skin below it; a body crouched to 1.0 m walks under a roof at
/// 1.2 m for its full run, and a standing body (1.8 m) is stopped at its
/// edge.
#[wasm_bindgen_test(unsupported = test)]
fn a_tessellated_ceiling_stops_a_jump_and_a_standing_body_but_not_a_crouched_one() {
    let config = config();
    // A jump under a roof at 2.2 m.
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    ceiling(&mut mesh, 2.2);
    let world = mesh.set();
    let body = capsule(HEIGHT);
    let mut state = standing(Vec3::new(2.0, 0.0, 0.0), HEIGHT);
    state.velocity = Vec3::new(0.0, 8.0, 0.0);
    let options = MoverOptions::default();
    let mut bumped = false;
    for _ in 0..30 {
        let c = move_and_slide(&mut state, &body, DT, &world, &config, &options).unwrap();
        bumped |= c.ceiling && c.last_ceiling_id == Some(CEILING_ID);
        state.velocity.y -= GRAVITY * DT;
        let head = state.position.y + HEIGHT * 0.5;
        assert!(head <= 2.2 - SKIN * 0.5, "head through the roof at {head}");
    }
    assert!(bumped);

    // A low passage: roof at 1.2 m.
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    ceiling(&mut mesh, 1.2);
    let world = mesh.set();
    let crouched = 1.0;
    let body = capsule(crouched);
    let start = Vec3::new(-1.0, 0.0, 0.3);
    let mut state = standing(start, crouched);
    let run = Vec3::new(2.0, 0.0, 0.0);
    let contacts = walk(&mut state, &body, run, 150, &world, &options);
    assert!(
        contacts.iter().all(|c| !c.wall && !c.ceiling),
        "snagged under the roof"
    );
    let travelled = state.position.x - standing(start, crouched).position.x;
    assert!(
        (travelled - 5.0).abs() < 1e-3,
        "crouched walk covered {travelled}"
    );

    let body = capsule(HEIGHT);
    let mut state = standing(start, HEIGHT);
    let contacts = walk(&mut state, &body, run, 60, &world, &options);
    assert!(contacts.iter().any(|c| c.wall || c.ceiling));
    assert!(
        state.position.x < 0.0,
        "stood into the passage to {}",
        state.position.x
    );
    let feet = state.position.y - HEIGHT * 0.5;
    assert!(feet.abs() < 0.05, "climbed the roof's edge to {feet}");
}

/// Stairs of `count` steps, each `rise` high and `tread` deep, rising along
/// x from x = 0, every tread and riser its own quads, and a landing at the
/// top from the last tread to x = 6.
fn stairs(mesh: &mut Mesh, count: u32, rise: f32, tread: f32) {
    for k in 0..count {
        #[allow(clippy::cast_precision_loss)]
        let (x, y) = (tread * k as f32, rise * k as f32);
        // The riser up to this step, then its tread.
        mesh.sheet(
            Vec3::new(x, y, -2.0),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(0.0, rise, 0.0),
            (8, 1),
            STAIRS_ID,
        );
        mesh.sheet(
            Vec3::new(x, y + rise, -2.0),
            Vec3::new(tread, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.5),
            (1, 8),
            STAIRS_ID,
        );
    }
    #[allow(clippy::cast_precision_loss)]
    let top = Vec3::new(tread * count as f32, rise * count as f32, -2.0);
    mesh.sheet(
        top,
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        (6, 8),
        STAIRS_ID,
    );
}

/// Defect: stairs of triangles are walls to a walking body that may climb
/// steps. Oracle: the stairs' geometry: with a step height above the rise,
/// a body walks up eight 0.2 m steps to the landing at their top, 1.6 m
/// up, exactly as it climbs the same stairs built of boxes; with none it
/// stops at the first riser.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_climbs_tessellated_stairs_within_its_step_height() {
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    let (count, rise, tread) = (8, 0.2, 0.4);
    stairs(&mut mesh, count, rise, tread);
    let world = mesh.set();
    let body = capsule(HEIGHT);
    let start = Vec3::new(-1.0, 0.0, 0.0);
    let run = Vec3::new(2.0, 0.0, 0.0);
    let climbing = MoverOptions {
        step_height: 0.3,
        ..MoverOptions::default()
    };
    let mut state = standing(start, HEIGHT);
    let contacts = walk(&mut state, &body, run, 150, &world, &climbing);
    assert!(contacts.iter().any(|c| c.stepped));
    let feet = state.position.y - HEIGHT * 0.5;
    #[allow(clippy::cast_precision_loss)]
    let top = rise * count as f32;
    assert!(
        (feet - top).abs() < 0.02,
        "feet at {feet}, the top tread at {top}"
    );
    assert_eq!(state.floor.map(|f| f.id), Some(STAIRS_ID));

    // The same floor, stairs and landing as boxes, each with its own id (a
    // set keys its colliders by id).
    let mut boxes = ColliderSet::new(4.0);
    let slab = |id, lo: Vec3, hi: Vec3| {
        Collider::new(
            id,
            Shape::Box {
                half: (hi - lo) * 0.5,
            },
            (lo + hi) * 0.5,
        )
    };
    boxes.insert(slab(
        1,
        Vec3::new(-10.0, -1.0, -10.0),
        Vec3::new(10.0, 0.0, 10.0),
    ));
    for k in 0..count {
        #[allow(clippy::cast_precision_loss)]
        let (x, y) = (tread * k as f32, rise * (k + 1) as f32);
        let lo = Vec3::new(x, 0.0, -2.0);
        boxes.insert(slab(10 + u64::from(k), lo, Vec3::new(x + tread, y, 2.0)));
    }
    #[allow(clippy::cast_precision_loss)]
    let landing = Vec3::new(tread * count as f32, 0.0, -2.0);
    boxes.insert(slab(2, landing, Vec3::new(6.0 + landing.x, top, 2.0)));
    let mut on_boxes = standing(start, HEIGHT);
    walk(&mut on_boxes, &body, run, 150, &boxes, &climbing);
    let apart = (on_boxes.position - state.position).abs().max_element();
    assert!(
        apart < 1e-3,
        "{:?} on boxes, {:?} on triangles",
        on_boxes.position,
        state.position
    );

    let mut state = standing(start, HEIGHT);
    walk(&mut state, &body, run, 60, &world, &MoverOptions::default());
    let feet = state.position.y - HEIGHT * 0.5;
    assert!(feet < 0.05, "climbed to {feet} without a step height");
    assert!(state.position.x < 0.0);
}

/// Defect: a triangle world and a world of authored colliders asked as one
/// lose one of them. Oracle: both blockers. A pair of a tessellated floor
/// and a set holding one box crate: the body walks on the floor's triangles
/// and is stopped by the crate, a radius and a skin short of its face; a
/// ray and the ground under a point meet the nearer of the two.
#[wasm_bindgen_test(unsupported = test)]
fn a_triangle_set_and_a_collider_set_are_one_world() {
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    let triangles = mesh.set();
    let crate_id = 99;
    let mut colliders = ColliderSet::new(4.0);
    colliders.insert(Collider::new(
        crate_id,
        Shape::Box {
            half: Vec3::new(0.5, 0.5, 2.0),
        },
        Vec3::new(3.0, 0.5, 0.0),
    ));
    let world = (&triangles, &colliders);
    let body = capsule(HEIGHT);
    let mut state = standing(Vec3::new(0.0, 0.0, 0.0), HEIGHT);
    let contacts = walk(
        &mut state,
        &body,
        Vec3::new(3.0, 0.0, 0.0),
        60,
        &world,
        &MoverOptions::default(),
    );
    assert!(contacts.iter().any(|c| c.last_wall_id == Some(crate_id)));
    let gap = 2.5 - (state.position.x + RADIUS);
    assert!(
        (SKIN * 0.5..=SKIN * 1.1).contains(&gap),
        "gap to the crate {gap}"
    );
    assert_eq!(state.floor.map(|f| f.id), Some(FLOOR_ID));

    let on_crate = ground_under(Vec3::new(3.0, 0.5, 0.0), 1.0, 2.0, &world, ALL_LAYERS)
        .unwrap()
        .unwrap();
    assert_eq!(on_crate.id, crate_id);
    assert!((on_crate.height - 1.0).abs() < 1e-6);
    let beside = ground_under(Vec3::new(5.0, 0.5, 0.0), 1.0, 2.0, &world, ALL_LAYERS)
        .unwrap()
        .unwrap();
    assert_eq!(beside.id, FLOOR_ID);
    assert!(beside.height.abs() < 1e-6);
    let hit = ray(
        Vec3::new(0.0, 0.25, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        &world,
        ALL_LAYERS,
    )
    .unwrap()
    .unwrap();
    assert_eq!(hit.id, crate_id);
    assert!((hit.t - 0.25).abs() < 1e-6);
}

/// A floor at y = 0 from -10 to 10 on x and z as an exporter leaves one:
/// a 60 x 60 grid whose inner vertices are moved off the grid in x and z
/// (each by up to 30% of a cell) and whose cells split along either
/// diagonal, from a fixed seed, so triangles of every shape meet at seams
/// at every angle.
fn irregular_floor() -> TriangleSet {
    irregular_surface(0.0)
}

/// [`irregular_floor`] sheared to rise `slope` (a tangent) along x.
fn irregular_surface(slope: f32) -> TriangleSet {
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        #[allow(clippy::cast_precision_loss)]
        let unit = (seed >> 40) as f32 / (1u64 << 24) as f32;
        unit
    };
    let cells = 60u32;
    #[allow(clippy::cast_precision_loss)]
    let cell = 20.0 / cells as f32;
    let mut positions = Vec::new();
    for row in 0..=cells {
        for column in 0..=cells {
            let inner = column > 0 && row > 0 && column < cells && row < cells;
            let (dx, dz) = if inner {
                ((random() - 0.5) * cell * 0.6, (random() - 0.5) * cell * 0.6)
            } else {
                (0.0, 0.0)
            };
            #[allow(clippy::cast_precision_loss)]
            let (x, z) = (
                column as f32 * cell - 10.0 + dx,
                row as f32 * cell - 10.0 + dz,
            );
            positions.push(Vec3::new(x, x * slope, z));
        }
    }
    let mut indices = Vec::new();
    for row in 0..cells {
        for column in 0..cells {
            let corner = row * (cells + 1) + column;
            let quad = [corner, corner + 1, corner + cells + 2, corner + cells + 1];
            let [lo_left, lo_right, hi_right, hi_left] = quad;
            if random() < 0.5 {
                indices.extend([lo_left, lo_right, hi_right, lo_left, hi_right, hi_left]);
            } else {
                indices.extend([lo_left, lo_right, hi_left, lo_right, hi_right, hi_left]);
            }
        }
    }
    TriangleSet::new(&positions, &indices, &[FLOOR_ID]).unwrap()
}

/// Defect: a body touching a floor of irregular triangles (its feet on the
/// floor, as a game that sets them to the ground's height places them, or a
/// rounding step inside it) meets the seam ahead as a ridge, and stops dead
/// or is lifted over it. Oracle: the flat plane and the motion asked: from
/// a skin above it, touching it, and 0.1 mm inside it, a slide of 5 to 35
/// cm along any of 400 headings covers all of it, and moves nothing along
/// y.
#[wasm_bindgen_test(unsupported = test)]
fn a_slide_touching_an_irregular_floor_never_catches_on_a_seam() {
    let world = irregular_floor();
    let config = config();
    let body = capsule(HEIGHT);
    for gap in [SKIN, 0.001, 0.0, -1e-4] {
        for k in 0..400u16 {
            let turn = f32::from(k) * 0.137;
            let heading = Vec3::new(turn.cos(), 0.0, turn.sin());
            let along = f32::from(k % 7) * 0.05 + 0.05;
            let side = f32::from(k % 13) * 0.6 - 3.6;
            let start = Vec3::new(side, HEIGHT * 0.5 + gap, -side * 0.7);
            let delta = heading * along;
            let (moved, contacts) =
                slide(&body, start, delta, &world, ALL_LAYERS, &config).unwrap();
            assert!(!contacts.wall, "gap {gap}, heading {k}: a seam was a wall");
            assert!(
                (moved - delta).abs().max_element() < 1e-5,
                "gap {gap}, heading {k}: moved {moved:?} of {delta:?}"
            );
        }
    }
}

/// Defect: a walking body loses distance to the seams of an irregular floor.
/// Oracle: the run asked for: at 4 m/s for 1.5 s, along each of 24
/// headings, the body covers 6 m, on the floor.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_walks_an_irregular_floor_in_every_direction() {
    let world = irregular_floor();
    let body = capsule(HEIGHT);
    for k in 0..24u8 {
        let turn = f32::from(k) * core::f32::consts::TAU / 24.0;
        let run = Vec3::new(turn.cos(), 0.0, turn.sin()) * 4.0;
        let mut state = standing(Vec3::ZERO, HEIGHT);
        let contacts = walk(&mut state, &body, run, 90, &world, &MoverOptions::default());
        assert!(contacts.iter().all(|c| !c.wall), "heading {k} met a wall");
        let travelled = state.position - standing(Vec3::ZERO, HEIGHT).position;
        let covered = Vec3::new(travelled.x, 0.0, travelled.z).length();
        assert!(
            (covered - 6.0).abs() < 1e-3,
            "heading {k} covered {covered}"
        );
        assert_eq!(state.floor.map(|f| f.id), Some(FLOOR_ID));
    }
}

/// Defect: a triangle has no inside, so a body that gets past one is on the
/// far side for good: a fast fall through a floor, or a fast run through a
/// wall. Oracle: the surfaces' planes. Falling at 10 to 1000 m/s onto the
/// irregular floor, the feet end above y = 0; running at 10 to 1000 m/s
/// into a wall at x = 2 of many triangles, the body ends short of it.
#[wasm_bindgen_test(unsupported = test)]
fn a_fast_body_never_ends_beyond_a_surface() {
    let config = config();
    let body = capsule(HEIGHT);
    let floor_world = irregular_floor();
    let mut mesh = Mesh::default();
    floor(&mut mesh);
    mesh.sheet(
        Vec3::new(2.0, 0.0, -8.0),
        Vec3::new(0.0, 0.0, 0.4),
        Vec3::new(0.0, 0.4, 0.0),
        (40, 8),
        WALL_ID,
    );
    let wall_world = mesh.set();
    for speed in [10.0, 50.0, 200.0, 1000.0] {
        let mut state = standing(Vec3::new(0.3, 2.0, 0.2), HEIGHT);
        for _ in 0..30 {
            state.velocity.y -= speed;
            move_and_slide(
                &mut state,
                &body,
                DT,
                &floor_world,
                &config,
                &MoverOptions::default(),
            )
            .unwrap();
            let feet = state.position.y - HEIGHT * 0.5;
            assert!(
                feet > 0.0,
                "fell through the floor at {speed} m/s to {feet}"
            );
        }
        let mut state = standing(Vec3::new(0.0, 0.0, 0.1), HEIGHT);
        let contacts = walk(
            &mut state,
            &body,
            Vec3::new(speed, 0.0, 0.0),
            30,
            &wall_world,
            &MoverOptions::default(),
        );
        assert!(contacts.iter().any(|c| c.last_wall_id == Some(WALL_ID)));
        assert!(
            state.position.x + RADIUS < 2.0,
            "ran through the wall at {speed} m/s"
        );
    }
}

/// Defect: a body a rounding step or more inside a ramp of irregular
/// triangles (its feet set to the ramp's height under its centre, as a game
/// snapping to [`ground_under`] sets them, which puts a capsule's round
/// bottom `r (1 - cos θ)` into the slope) cannot walk up it: its slide,
/// turned along the face, still reads as going into it at a seam. Oracle:
/// the ramp's plane and the motion asked: from 120 such starts, a slide of
/// half a metre uphill, downhill or across covers all of its run across
/// `up` and ends above the plane.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_inside_an_irregular_ramp_walks_up_it_from_anywhere() {
    let slope = 25f32.to_radians().tan();
    let world = irregular_surface(slope);
    let config = MoverConfig::new(MoverSettings {
        up: Vec3::Y,
        skin: 0.005,
        snap_distance: 0.0,
        normal_threshold: 0.7,
        block_epsilon: 1e-4,
    });
    let (radius, height) = (0.26, 1.65);
    let body = Shape::Capsule {
        half_axis: Vec3::new(0.0, height * 0.5 - radius, 0.0),
        radius,
    };
    for k in 0..40u16 {
        let (x, z) = (f32::from(k % 8) * 0.37 - 1.5, f32::from(k / 8) * 0.41 - 1.0);
        let start = Vec3::new(x, x * slope + height * 0.5, z);
        for run in [Vec3::X, -Vec3::X, Vec3::Z] {
            let delta = run * 0.5;
            let (moved, contacts) =
                slide(&body, start, delta, &world, ALL_LAYERS, &config).unwrap();
            assert!(!contacts.wall, "start {k}, {run:?}: met a wall");
            let across = Vec3::new(moved.x, 0.0, moved.z);
            assert!(
                (across - delta).abs().max_element() < 1e-4,
                "start {k}, {run:?}: {moved:?}"
            );
            let end = start + moved;
            // It started with its feet on the plane, so its round bottom
            // inside it; it may come out, never go deeper.
            let feet = end.y - height * 0.5;
            assert!(
                feet >= end.x * slope - 1e-3,
                "start {k}, {run:?}: sank to {feet}"
            );
        }
    }
}

/// Defect: on a sliver triangle (its third corner a hair from its long
/// edge), every corner reads as level with a contact on that edge, so a
/// ridge on it is taken for the face and the body passes the mesh's open
/// border. Oracle: the border's plane. A shelf at a capsule's waist, 10 m
/// wide, whose border is the long edge of a triangle 5 mm deep, stops a
/// capsule walking into it a radius and a skin short of x = 0.
#[wasm_bindgen_test(unsupported = test)]
fn a_sliver_triangle_at_a_mesh_border_still_stops_a_body() {
    // A fan about a point 5 mm in from the border x = 0.
    let hub = Vec3::new(0.005, 1.0, 0.0);
    let corners = [
        Vec3::new(0.0, 1.0, -5.0),
        Vec3::new(10.0, 1.0, -5.0),
        Vec3::new(10.0, 1.0, 5.0),
        Vec3::new(0.0, 1.0, 5.0),
    ];
    let mut positions = vec![hub];
    positions.extend(corners);
    let indices = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];
    let world = TriangleSet::new(&positions, &indices, &[WALL_ID]).unwrap();
    let config = config();
    let body = capsule(HEIGHT);
    let start = Vec3::new(-1.0, 1.0, 0.3);
    let (moved, contacts) = slide(
        &body,
        start,
        Vec3::new(2.0, 0.0, 0.0),
        &world,
        ALL_LAYERS,
        &config,
    )
    .unwrap();
    assert!(contacts.wall, "{moved:?}");
    let gap = -(start.x + moved.x + RADIUS);
    assert!(
        (SKIN * 0.5..=SKIN * 1.1).contains(&gap),
        "gap to the border {gap}"
    );
}

/// Defect: where the kernel knows no way out (a body sunk to its centre in
/// a floor) it answers against the motion so the body stays put; read as a
/// contact with the floor's face, motion along the floor slips through.
/// Oracle: the rule for a body whose way out is unknown: it does not move.
#[wasm_bindgen_test(unsupported = test)]
fn a_body_sunk_into_a_mesh_floor_stays_put() {
    let world = irregular_floor();
    let config = config();
    let body = capsule(HEIGHT);
    let start = Vec3::new(0.31, 0.0, -0.27);
    let (moved, contacts) = slide(
        &body,
        start,
        Vec3::new(2.0, 0.0, 0.0),
        &world,
        ALL_LAYERS,
        &config,
    )
    .unwrap();
    assert_eq!(moved, Vec3::ZERO, "{contacts:?}");
}
