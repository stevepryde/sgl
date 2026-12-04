//! Real GPU queries of the portable walk's box test and child order
//! (`scene_rays_walk.wgsl`): rays along an axis, whose direction is zero
//! across it, at planes whose distances are exact; boxes a reciprocal's
//! product rounds past the interval; every octant's order against the
//! world-space f64 oracle; the nodes a ray visits down and up a stack of
//! planes; and a tree deeper than the list a walk defers on.
use super::portable_tests::{oracle_except, query_through};
use super::query::{Function, Query};
use super::tests::{Fixture, Pose, asset, triangle};
use crate::asset::{CpuMesh, Vertex};
use glam::{Mat4, Quat, Vec3};

/// One mesh of `triangles`, each its three corners.
fn mesh(triangles: &[[Vec3; 3]]) -> CpuMesh {
    let mut mesh = triangle(0., 0., false, 0);
    let vertex = mesh.vertices[0];
    mesh.vertices = triangles
        .iter()
        .flatten()
        .map(|corner| Vertex {
            position: corner.to_array(),
            ..vertex
        })
        .collect();
    mesh.indices = (0..triangles.len() as u32 * 3).collect();
    mesh
}

/// The point `along` on `axis` and `across` on the two axes after it, in
/// turn.
fn point(axis: usize, along: f32, across: [f32; 2]) -> Vec3 {
    let mut p = Vec3::ZERO;
    p[axis] = along;
    p[(axis + 1) % 3] = across[0];
    p[(axis + 2) % 3] = across[1];
    p
}

/// A triangle in the plane `at` along `axis`: its right angle at `corner`
/// and its legs `size` long along the two axes after `axis`.
fn facing(axis: usize, at: f32, corner: [f32; 2], size: f32) -> [Vec3; 3] {
    [
        point(axis, at, corner),
        point(axis, at, [corner[0] + size, corner[1]]),
        point(axis, at, [corner[0], corner[1] + size]),
    ]
}

/// The ray from `point(axis, start, at)` whose direction is `along` on
/// `axis` and `across` on the other two, over `interval`.
fn ray(
    axis: usize,
    (start, at): (f32, [f32; 2]),
    (along, across): (f32, [f32; 2]),
    interval: [f32; 2],
) -> [f32; 8] {
    let origin = point(axis, start, at);
    let direction = point(axis, along, across);
    [
        origin.x,
        origin.y,
        origin.z,
        interval[0],
        direction.x,
        direction.y,
        direction.z,
        interval[1],
    ]
}

/// The planes the lattice of the exact rays has along each axis, and its
/// unit cells along each.
const CELLS: usize = 5;

/// A lattice of unit right triangles: in each plane 0 to `cells - 1` along
/// each axis, one a cell, its right angle at the cell's lower corner. A
/// point (u, v) of a plane is on a triangle where its fractions sum to one
/// or less, and the lattice spans 0 to `cells` along every axis.
fn lattice(cells: usize) -> CpuMesh {
    let mut triangles = Vec::new();
    for axis in 0..3 {
        for at in 0..cells {
            for b in 0..cells {
                for c in 0..cells {
                    triangles.push(facing(axis, at as f32, [b as f32, c as f32], 1.));
                }
            }
        }
    }
    mesh(&triangles)
}

/// The distance a hit record holds.
fn distance(hit: &[u32; 8]) -> f32 {
    f32::from_bits(hit[4])
}

// Plausible defects: a reciprocal of a zero direction component, of either
// sign, or of one below the least normal float, that turns a box test's
// interval into NaN or infinity and hides the tree, or one the walk treats
// as crossing a slab it runs along; a ray lying in a box's face, or along
// the tree's edge, taken as outside it; a flat box, which a plane's leaf
// is, lost where the interval ends on it; a nearer child put off and never
// taken, on the rays travelling down an axis. The oracle is the lattice's
// construction: a ray along an axis first meets the plane three units from
// its start, where its point across the axis is on a triangle, at exactly 3
// over its speed; the triangles of the planes it runs within are parallel
// to it and no hit. Every value is exact in f32, so distances are compared
// exactly.
#[test]
fn portable_walk_meets_rays_along_an_axis_at_exact_distances() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let asset = asset(vec![lattice(CELLS)], true);
    let mut scene = Fixture::new(&device, &queue, &[&asset]);
    let poses = [Pose {
        model: 0,
        world: Mat4::IDENTITY,
        id: 2,
    }];
    let edge = CELLS as f32;
    // Where a ray lies across its axis, and whether a triangle is there.
    let across = [
        ([0.25, 0.25], true),
        ([1.25, 2.5], true),
        // Past its cell's hypotenuse.
        ([1.75, 2.75], false),
        // Within a plane of another family, on its cell's leg.
        ([2., 0.25], true),
        // Within the lattice's lower face.
        ([0., 0.25], true),
        // Within its upper face, which no triangle reaches there.
        ([edge, 0.25], false),
        // Along the lattice's edges, at a triangle's corner.
        ([edge, 0.], true),
        ([0., 0.], true),
        // Along a line four cells share.
        ([2., 3.], true),
        // Just outside the lattice.
        ([-1e-6, 0.25], false),
        ([edge + 1e-6, 0.], false),
    ];
    // A direction's components across its axis: zero of either sign, and
    // below the least normal float.
    let tiny = 1e-40_f32;
    assert!(tiny > 0. && tiny < f32::MIN_POSITIVE);
    let zeros = [[0., 0.], [-0., -0.], [0., -0.], [-0., 0.]];
    let subnormals = [[tiny, -tiny], [-tiny, tiny], [tiny, 0.], [-0., -tiny]];
    let mut rays = Vec::new();
    let mut expected = Vec::new();
    for axis in 0..3 {
        // Up the axis from three below its first plane, and down it from
        // three above its last.
        for (start, sense) in [(-3., 1.), (edge - 1. + 3., -1.)] {
            for speed in [1., 2., 0.5] {
                for (at, hit) in across {
                    for flat in zeros {
                        rays.push(ray(axis, (start, at), (sense * speed, flat), [0., 100.]));
                        expected.push(hit.then_some(3. / speed));
                    }
                }
                // Off every plane, where a subnormal component, read as it
                // is or as zero, moves the ray by less than a float holds.
                for (at, hit) in &across[..3] {
                    for flat in subnormals {
                        rays.push(ray(axis, (start, *at), (sense * speed, flat), [0., 100.]));
                        expected.push(hit.then_some(3. / speed));
                    }
                }
            }
            // From between two planes: half a unit to the next and one and
            // a half to the one after, with the interval's ends on the
            // first and an ULP either side of it.
            for flat in zeros {
                let from = (2.5, [1.25, 2.5]);
                for (interval, distance) in [
                    ([0., 0.5], Some(0.5)),
                    ([0., 0.5_f32.next_down()], None),
                    ([0.5, 9.], Some(0.5)),
                    ([0.5_f32.next_up(), 9.], Some(1.5)),
                ] {
                    rays.push(ray(axis, from, (sense, flat), interval));
                    expected.push(distance);
                }
            }
        }
    }
    let hits = query_through(
        &device,
        &queue,
        &mut scene,
        (None, Function::Nearest),
        &poses,
        &rays,
    );
    for (index, ((ray, hit), expected)) in rays.iter().zip(&hits).zip(expected).enumerate() {
        let actual = (hit[0] != 0).then(|| distance(hit));
        assert_eq!(actual, expected, "ray {index}: {ray:?}, hit {hit:?}");
    }
    // An any-hit ray, which keeps the links' order, meets the same boxes.
    let visible = query_through(
        &device,
        &queue,
        &mut scene,
        (None, Function::Visible),
        &poses,
        &rays,
    );
    for (index, (ray, visible)) in rays.iter().zip(&visible).enumerate() {
        assert_eq!(
            visible[0] != 0,
            hits[index][0] == 0,
            "ray {index}: {ray:?} is visible where its nearest hit is none"
        );
    }
}

// Plausible defect: a box test that multiplies by a reciprocal and takes
// its rounded products as exact. Where a ray crosses a flat box's plane
// exactly as it enters or leaves one of the box's other slabs, the two
// crossings are one distance, and their products round apart:
// fl(21 * fl(1/7)) is an ULP above 3 and fl(41 * fl(1/41)) an ULP below 1,
// while the plane's own crossing, divided by one, is exact; the box's
// interval then ends before it starts and hides the triangle. The
// triangle's box is flat, and each ray passes through the corner of it
// that is a vertex. The oracle is exact arithmetic in small integers: the
// ray reaches that vertex at 3, or at 1, where the triangle solve's
// barycentrics are exactly zero or one and its divisor is 4. A ray a
// hundred-thousandth outside the vertex misses.
#[test]
fn portable_walk_keeps_a_box_whose_reciprocal_products_round_apart() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    // Vertices (-1, -1, 0), (1, -1, 0) and (0, 1, 0).
    let asset = asset(vec![triangle(0., 0., false, 0)], true);
    let mut scene = Fixture::new(&device, &queue, &[&asset]);
    let poses = [Pose {
        model: 0,
        world: Mat4::IDENTITY,
        id: 0,
    }];
    let cases = [
        // Into the box's x slab at the first vertex, and at the second.
        ([-22., -4., 3., 0., 7., 1., -1., 100.], Some(3.)),
        ([22., -4., 3., 0., -7., 1., -1., 100.], Some(3.)),
        // Out of it at the second vertex, and at the first.
        ([-40., -2., 1., 0., 41., 1., -1., 100.], Some(1.)),
        ([40., -2., 1., 0., -41., 1., -1., 100.], Some(1.)),
        // Beside the first vertex, and beside the second.
        ([-22.00001, -4., 3., 0., 7., 1., -1., 100.], None),
        ([-39.99999, -2., 1., 0., 41., 1., -1., 100.], None),
    ];
    let rays: Vec<[f32; 8]> = cases.iter().map(|case| case.0).collect();
    for function in [Function::Nearest, Function::Visible] {
        let hits = query_through(&device, &queue, &mut scene, (None, function), &poses, &rays);
        for (index, ((ray, expected), hit)) in cases.iter().zip(&hits).enumerate() {
            if function == Function::Visible {
                assert_eq!(hit[0] != 0, expected.is_none(), "ray {index}: {ray:?}");
            } else {
                let actual = (hit[0] != 0).then(|| distance(hit));
                assert_eq!(actual, *expected, "ray {index}: {ray:?}, hit {hit:?}");
            }
        }
    }
}

// Plausible defects: a child order that loses a subtree for some sign of a
// ray's direction along some split axis, at the instance level or in a
// model's space, where a rotated, scaled or mirrored instance turns the
// ray's octant; a deferred stretch of the instance walk taken by a model
// walk inside it, or left behind by one, which needs an instance BVH deep
// enough to defer over models with interior nodes: forty instances, most
// of a small lattice; an any-hit ray ordered by a direction it should
// ignore. The oracle is the world-space f64 plane and
// edge solve (`oracle_except`), which has no hierarchy, no reciprocal and
// no order: the nearest hit's distance, instance and triangle, and for an
// any-hit ray whether there is one. The tolerance is 1e-4 of the distance,
// a thousand f32 roundings and far inside a lattice's unit spacing.
#[test]
fn portable_walk_in_every_octant_matches_the_world_f64_oracle() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let assets = [
        asset(vec![lattice(CELLS)], true),
        asset(vec![lattice(2)], true),
    ];
    let mut scene = Fixture::new(&device, &queue, &assets.iter().collect::<Vec<_>>());
    let posed = |model, scale: Vec3, rotation: Quat, translation: Vec3, id| Pose {
        model,
        world: Mat4::from_scale_rotation_translation(scale, rotation, translation),
        id,
    };
    let mut poses = vec![
        posed(0, Vec3::ONE, Quat::IDENTITY, Vec3::splat(-2.5), 3),
        posed(
            0,
            Vec3::new(1.5, 0.6, 2.),
            Quat::from_axis_angle(Vec3::new(0.36, 0.48, 0.8), 1.1),
            Vec3::new(8., 1., -3.),
            9,
        ),
        // Mirrored.
        posed(
            0,
            Vec3::new(-1., 1.2, 0.8),
            Quat::from_rotation_y(0.7),
            Vec3::new(-9., 2., 4.),
            4,
        ),
        posed(
            0,
            Vec3::splat(0.3),
            Quat::from_rotation_x(-2.),
            Vec3::new(1., 7., 2.),
            0,
        ),
    ];
    // A fixed PRNG chooses the poses and the rays; it derives no expected
    // hit.
    let mut state = 0x9e37_79b9_u32;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / 16_777_216.
    };
    for id in 10..46 {
        let turn = Quat::from_euler(
            glam::EulerRot::XYZ,
            random() * 6.,
            random() * 6.,
            random() * 6.,
        );
        let translation = Vec3::new(random(), random(), random()) * 24. - 12.;
        poses.push(posed(1, Vec3::splat(1. + random()), turn, translation, id));
    }
    let rays: Vec<[f32; 8]> = (0..1500)
        .map(|index| {
            let origin = [0; 3].map(|_| random() * 28. - 14.);
            // Towards a point near one of the instances, which the ray's
            // interval may end before or after.
            let near = poses[index % poses.len()].world.w_axis;
            let mut direction =
                [0, 1, 2].map(|axis| near[axis] + random() * 8. - 4. - origin[axis]);
            // Some within a plane or along an axis, by a zero of either
            // sign.
            match index % 8 {
                5 => direction[0] = 0.,
                6 => direction[1] = -0.,
                7 => {
                    direction[0] = 0.;
                    direction[2] = -0.;
                }
                _ => {}
            }
            let start = random() * 0.5;
            [
                origin[0],
                origin[1],
                origin[2],
                start,
                direction[0],
                direction[1],
                direction[2],
                0.6 + random() * 1.4,
            ]
        })
        .collect();
    let through = |scene: &mut Fixture, function| {
        query_through(&device, &queue, scene, (None, function), &poses, &rays)
    };
    let nearest = through(&mut scene, Function::Nearest);
    let visible = through(&mut scene, Function::Visible);
    let mut hits = 0;
    for (index, (ray, actual)) in rays.iter().zip(&nearest).enumerate() {
        let expected = oracle_except(&assets, &poses, *ray, false, None);
        assert_eq!(
            actual[0] != 0,
            expected.is_some(),
            "ray {index}: {ray:?}, GPU {actual:?}, oracle {expected:?}"
        );
        assert_eq!(
            visible[index][0] != 0,
            expected.is_none(),
            "any-hit ray {index}: {ray:?}, oracle {expected:?}"
        );
        if let Some((t, instance, mesh, primitive)) = expected {
            hits += 1;
            assert!(
                (f64::from(distance(actual)) - t).abs() <= 1e-4 * t.max(1.),
                "ray {index}: {ray:?}, GPU t {}, oracle {t}",
                distance(actual)
            );
            assert_eq!(
                actual[1..4],
                [instance, mesh, primitive],
                "ray {index}: {ray:?}"
            );
        }
    }
    // Both answers occur often, so neither comparison is idle.
    assert!(
        hits > rays.len() / 8 && hits < rays.len() * 7 / 8,
        "{hits} of {} rays hit",
        rays.len()
    );
}

/// The planes a stack holds, at 0 to `STACK - 1` along its axis.
const STACK: usize = 256;

/// The rays down and up a stack along `axis` whose origin is at `offset`,
/// through every plane's triangle, each with the plane it meets first: the
/// last from eleven above it, the first from eleven below.
fn stack_rays(axis: usize, offset: Vec3) -> [([f32; 8], u32); 2] {
    let top = STACK as f32 - 1.;
    [(top + 11., -1., STACK as u32 - 1), (-11., 1., 0)].map(|(start, sense, plane)| {
        let mut ray = ray(axis, (start, [0.5, 0.5]), (sense, [0., 0.]), [0., 1000.]);
        for (at, by) in ray.iter_mut().zip(offset.to_array()) {
            *at += by;
        }
        (ray, plane)
    })
}

/// The nodes a hit record of `Function::NearestVisits` counts.
fn visits(hit: &[u32; 8]) -> f32 {
    f32::from_bits(hit[7])
}

/// Asserts a ray through a whole stack met `plane` first, at distance 11,
/// and that its walks visited fewer nodes than the stack has leaves.
fn assert_nearest_first(what: &str, hit: &[u32; 8], named: u32, plane: u32) {
    assert_eq!(
        (hit[0], named, distance(hit)),
        (1, plane, 11.),
        "{what}: {hit:?}"
    );
    let visited = visits(hit);
    assert!(visited > 0., "{what}: an observing dispatch counts visits");
    assert!(
        visited < (STACK / super::bvh::LEAF_PRIMITIVES) as f32,
        "{what}: visited {visited} nodes"
    );
}

// Plausible defects: a nearest-hit walk that takes an interior node's
// children in the links' order whatever the ray's direction, as it did
// before #965, or reads another axis's sign than the node split along, or
// takes the farther child first; each walks the whole stack, farthest
// plane first, on the ray travelling down the axis. The oracle is a count
// no build can avoid: every plane meets the ray, a leaf holds at most
// `LEAF_PRIMITIVES` of them, and a walk that does not start at the nearest
// plane finds each plane nearer than the last, so it visits every leaf, at
// least STACK / LEAF_PRIMITIVES nodes; one that takes the nearer child
// first meets the nearest plane at the end of its first descent and then
// only rejects the siblings it put off, two nodes a level. Both senses of
// each axis, so neither order is the lucky one.
#[test]
fn portable_walk_takes_a_models_nearer_child_first_along_every_axis() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let assets: Vec<_> = (0..3)
        .map(|axis| {
            let planes: Vec<_> = (0..STACK)
                .map(|at| facing(axis, at as f32, [0., 0.], 2.))
                .collect();
            asset(vec![mesh(&planes)], true)
        })
        .collect();
    let mut scene = Fixture::new(&device, &queue, &assets.iter().collect::<Vec<_>>());
    let observing = Query::observing(&device);
    for axis in 0..3 {
        let poses = [Pose {
            model: axis,
            world: Mat4::IDENTITY,
            id: 1,
        }];
        let cases = stack_rays(axis, Vec3::ZERO);
        let rays = cases.map(|case| case.0);
        let hits = query_through(
            &device,
            &queue,
            &mut scene,
            (Some(&observing), Function::NearestVisits),
            &poses,
            &rays,
        );
        for ((_, plane), hit) in cases.iter().zip(&hits) {
            // A plane's triangle is its index in the mesh.
            assert_nearest_first(&format!("axis {axis}, plane {plane}"), hit, hit[3], *plane);
        }
    }
}

// The same defects in the instance walk, whose BVH is built by another
// split and walked in world space: a stack of instances of one triangle,
// a plane each, along each axis. The oracle is the same count, of the
// instance BVH's leaves.
#[test]
fn portable_walk_takes_the_nearer_instances_first_along_every_axis() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let assets: Vec<_> = (0..3)
        .map(|axis| asset(vec![mesh(&[facing(axis, 0., [0., 0.], 2.)])], true))
        .collect();
    let mut scene = Fixture::new(&device, &queue, &assets.iter().collect::<Vec<_>>());
    let observing = Query::observing(&device);
    for axis in 0..3 {
        let poses: Vec<_> = (0..STACK)
            .map(|at| Pose {
                model: axis,
                world: Mat4::from_translation(point(axis, at as f32, [0., 0.])),
                id: at as u32,
            })
            .collect();
        let cases = stack_rays(axis, Vec3::ZERO);
        let rays = cases.map(|case| case.0);
        let hits = query_through(
            &device,
            &queue,
            &mut scene,
            (Some(&observing), Function::NearestVisits),
            &poses,
            &rays,
        );
        for ((_, plane), hit) in cases.iter().zip(&hits) {
            // A plane's instance is its index.
            assert_nearest_first(&format!("axis {axis}, plane {plane}"), hit, hit[1], *plane);
        }
    }
}

/// The levels of the hand-built tree: more than any list a walk could keep
/// (`SCENE_BVH_MOST_DEFERRED`), and more than a build makes
/// (`bvh::MOST_SAH_DEPTH`).
const CHAIN: usize = 300;

/// A node record as the ray source contract lays it out
/// (`specs/sgl3d-architecture.md`, Ray source): its bounds' least corner,
/// the word after its subtree, their greatest corner, and its shape.
fn node(bounds: [Vec3; 2], escape: u32, shape: u32) -> [u32; 8] {
    let [min, max] = bounds.map(|corner| corner.to_array().map(f32::to_bits));
    [
        min[0], min[1], min[2], escape, max[0], max[1], max[2], shape,
    ]
}

/// The bounds of `triangles`, an ULP wider, as a build rounds them.
fn bounds(triangles: &[[Vec3; 3]]) -> [Vec3; 2] {
    let corners = || triangles.iter().flatten().copied();
    [
        corners()
            .fold(Vec3::INFINITY, Vec3::min)
            .to_array()
            .map(f32::next_down)
            .into(),
        corners()
            .fold(Vec3::NEG_INFINITY, Vec3::max)
            .to_array()
            .map(f32::next_up)
            .into(),
    ]
}

/// The BVH of mesh 0's `triangles`, lowest first along `axis`, as deep as
/// they are many, whose first word lies at source word `base`: each
/// interior node's first child is a leaf of its lowest triangle and its
/// second the node over the rest.
fn chain(triangles: &[[Vec3; 3]], axis: u32, base: u32) -> Vec<u32> {
    const NODE_WORDS: usize = 8;
    const LEAF_WORDS: usize = NODE_WORDS + 2;
    let len = (triangles.len() - 1) * (NODE_WORDS + LEAF_WORDS) + LEAF_WORDS;
    let end = base + len as u32;
    let mut words = Vec::with_capacity(len);
    for index in 0..triangles.len() {
        if index + 1 < triangles.len() {
            // The split axis above the leaf count's byte, which is zero.
            words.extend(node(bounds(&triangles[index..]), end, axis << 8));
        }
        let after = base + (words.len() + LEAF_WORDS) as u32;
        words.extend(node(bounds(&triangles[index..=index]), after, 1));
        words.extend([0, index as u32]);
    }
    assert_eq!(words.len(), len);
    words
}

// Plausible defects: a walk whose list of deferred stretches is full that
// drops the child it cannot put off, writes past the list, or ends, as
// Wicked Engine's traversal ends a ray whose stack overflows; a stretch
// popped into the wrong place once the list has been full. The contract is
// that no depth of tree loses a hit. The tree is hand built, a chain a
// level a triangle that no build of SGL's makes and the node contract
// allows; the rays travel down its split axis, so every level defers its
// first child until the list is full. The oracle is the construction:
// triangle k lies in the plane k and covers the rays at k + 0.25 and
// k + 1.25 across it, so the ray at j + 0.25 meets planes j - 1 and j, the
// higher first from above and the lower first from below, at exact
// distances; and the world f64 oracle for oblique rays. The same rays
// through the model's own build come first: they prove the oracle, not the
// chain.
#[test]
fn portable_walk_of_a_tree_deeper_than_its_deferred_list_loses_no_hit() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let triangles: Vec<_> = (0..CHAIN)
        .map(|at| facing(2, at as f32, [at as f32, 0.], 2.))
        .collect();
    let assets = [asset(vec![mesh(&triangles)], true)];
    let mut scene = Fixture::new(&device, &queue, &[&assets[0]]);
    let poses = [Pose {
        model: 0,
        world: Mat4::IDENTITY,
        id: 5,
    }];
    let mut rays = Vec::new();
    // Each ray's exact first plane and distance, where the construction
    // gives them.
    let mut exact = Vec::new();
    for column in 0..CHAIN {
        let at = [column as f32 + 0.25, 0.25];
        rays.push(ray(2, (1000., at), (-1., [0., 0.]), [0., 2000.]));
        exact.push(Some((column, 1000. - column as f32)));
        let below = column.saturating_sub(1);
        rays.push(ray(2, (-10., at), (1., [0., 0.]), [0., 2000.]));
        exact.push(Some((below, 10. + below as f32)));
        // Oblique, down the axis and across the stair.
        rays.push(ray(
            2,
            (CHAIN as f32 + 20., [column as f32 + 0.9, 0.3]),
            (-1., [-0.4, 0.05]),
            [0., 2000.],
        ));
        exact.push(None);
    }
    let check = |tree: &str, hits: &[[u32; 8]]| {
        for (index, ((ray, hit), exact)) in rays.iter().zip(hits).zip(&exact).enumerate() {
            let expected = oracle_except(&assets, &poses, *ray, false, None);
            assert_eq!(
                hit[0] != 0,
                expected.is_some(),
                "{tree}, ray {index}: {ray:?}, GPU {hit:?}, oracle {expected:?}"
            );
            if let Some((t, instance, mesh, primitive)) = expected {
                assert!(
                    (f64::from(distance(hit)) - t).abs() <= 1e-4 * t.max(1.),
                    "{tree}, ray {index}: GPU t {}, oracle {t}",
                    distance(hit)
                );
                assert_eq!(
                    hit[1..4],
                    [instance, mesh, primitive],
                    "{tree}, ray {index}"
                );
            }
            if let Some((plane, t)) = *exact {
                assert_eq!(
                    (hit[0], hit[3], distance(hit)),
                    (1, plane as u32, t),
                    "{tree}, ray {index}: {ray:?}"
                );
            }
        }
    };
    let through = |scene: &mut Fixture| {
        query_through(
            &device,
            &queue,
            scene,
            (None, Function::Nearest),
            &poses,
            &rays,
        )
    };
    check("the model's build", &through(&mut scene));
    let len = chain(&triangles, 2, 0).len();
    let range = scene.rays.allocate(&device, &queue, len).unwrap();
    scene
        .rays
        .write(&queue, range.start, &chain(&triangles, 2, range.start));
    scene.set_bvh_root(0, range.start);
    check("the chain", &through(&mut scene));
}
