//! The hardware trace (the architecture's Hardware ray tracing,
//! *Validation*) on a device with ray queries, against a brute-force CPU
//! oracle that tests every world triangle with f64 planes and edges: no
//! BVH, no TLAS, no Moller-Trumbore solve and none of the shaders' code.
//! The scene is built, deformed and its structures built as a renderer's
//! prepare builds them, then rays go through the scene ray function set the
//! hardware form's query module composes, under each form the device's
//! backend runs (`forms`): the baseline on every one, the candidate form
//! where the backend lowers its loop (Vulkan, DX12, Metal), whichever the
//! renderer takes by default. Each test reports itself unsupported, never
//! passed, where the adapter has no ray queries.
use super::{Function, Query};
use crate::asset::{Asset, CpuMesh, Material, Vertex};
use crate::content::identity::Identity;
use crate::shading::RayQueryForm;
use crate::stages::deform::Deform;
use crate::test_support;
use crate::{AlphaMode, InstanceState, Mobility, Scene};
use glam::{DMat4, DVec3, Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

const AS_RASTER: u32 = 0;
const BOTH: u32 = 1;
const SHADOW: u32 = 2;
const DIRECTIONAL_BOTH: u32 = 3;

/// A vertex at `position` facing `normal`, with alpha `alpha`.
fn vertex(position: Vec3, normal: Vec3, alpha: f32) -> Vertex {
    Vertex {
        uv1: [0.0; 2],
        tangent: [0.; 4],
        position: position.to_array(),
        normal: normal.to_array(),
        uv: [0.; 2],
        color: [1., 1., 1., alpha],
    }
}

/// A square of side `size` about `centre`, facing `facing` (an axis): its
/// two triangles wound counter-clockwise seen from that side, of material
/// `material`, its corners' alphas `alphas` in winding order.
fn square(centre: Vec3, size: f32, facing: Vec3, material: usize, alphas: [f32; 4]) -> CpuMesh {
    let u = if facing.x.abs() > 0.5 {
        Vec3::new(0., facing.x, 0.)
    } else if facing.y.abs() > 0.5 {
        Vec3::new(0., 0., facing.y)
    } else {
        Vec3::new(facing.z, 0., 0.)
    };
    let v = facing.cross(u);
    let half = size / 2.;
    let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)];
    CpuMesh {
        vertices: corners
            .iter()
            .zip(alphas)
            .map(|(&(a, b), alpha)| vertex(centre + (u * a + v * b) * half, facing, alpha))
            .collect(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
        deformation: Default::default(),
    }
}

/// A square every corner of which is opaque.
fn solid(centre: Vec3, size: f32, facing: Vec3, material: usize) -> CpuMesh {
    square(centre, size, facing, material, [1.; 4])
}

/// A material of `alpha` mode, sided as `double_sided` says, in visibility
/// group `group`.
fn material(alpha: AlphaMode, double_sided: bool, group: u32) -> Material {
    let mut material = test_support::cube().materials[0].clone();
    material.alpha = alpha;
    material.double_sided = double_sided;
    material.visibility_group = group;
    material.base = [1.; 4];
    material
}

fn opaque() -> Material {
    material(AlphaMode::Opaque, false, 0)
}

fn blended() -> Material {
    material(
        AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
        false,
        0,
    )
}

fn glass() -> Material {
    Material {
        transmission: 0.75,
        ..opaque()
    }
}

fn masked(double_sided: bool) -> Material {
    material(AlphaMode::Mask { cutoff: 0.5 }, double_sided, 0)
}

/// An opaque material that casts no directional shadow, sided as
/// `double_sided` says.
fn uncast(double_sided: bool) -> Material {
    let mut material = material(AlphaMode::Opaque, double_sided, 0);
    material.casts_directional_shadow = false;
    material
}

fn asset(meshes: Vec<CpuMesh>, materials: Vec<Material>) -> Asset {
    Asset {
        meshes,
        materials,
        ..test_support::cube()
    }
}

/// An instance the test placed: its identity, its model, its content,
/// pose and kind, and the joint matrix that deforms it whole, if it deforms.
#[derive(Clone)]
struct Placed {
    id: crate::InstanceId,
    model: crate::ModelId,
    asset: Asset,
    pose: Mat4,
    moving: bool,
    joint: Option<Mat4>,
}

/// Adds `asset` and an instance of it at `pose`, deformed whole by `joint`
/// where it deforms; its record.
fn place(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    mut asset: Asset,
    pose: Mat4,
    mobility: Mobility,
    joint: Option<Mat4>,
) -> Placed {
    if joint.is_some() {
        for mesh in &mut asset.meshes {
            mesh.deformation.influences = vec![
                crate::deformation::Influence {
                    joints: [0; 4],
                    weights: [1., 0., 0., 0.],
                };
                mesh.vertices.len()
            ];
        }
    }
    let model = scene.add_asset(device, queue, asset.clone()).unwrap().model;
    let id = scene
        .add_instance(
            device,
            queue,
            InstanceState {
                pose,
                ..InstanceState::new(model)
            },
            mobility,
        )
        .unwrap();
    if let Some(joint) = joint {
        scene
            .set_instance_deformation(queue, id, &[joint], &[])
            .unwrap();
    }
    Placed {
        id,
        model,
        asset,
        pose,
        moving: mobility.is_moving(),
        joint,
    }
}

/// What the oracle makes of a triangle a ray meets.
#[derive(Clone, Copy, Debug)]
enum Rule {
    /// It stops rays: on both sides where double-sided, else on its front.
    Solid { double_sided: bool },
    /// It stops them, as `Solid`, where its alpha (its corners' alphas
    /// interpolated, times the material's) reaches `cutoff`.
    Masked { double_sided: bool, cutoff: f32 },
}

/// One world triangle: its instance's entry, mesh and triangle; its
/// corners in index order, their alphas and normals; its authored front
/// (its object-space winding carried to the world, mirrored poses undone);
/// whether it moves; whether its material casts the directional shadow;
/// and its rule.
struct Triangle {
    id: (u32, u32, u32),
    corners: [DVec3; 3],
    alphas: [f64; 3],
    normals: [DVec3; 3],
    front: DVec3,
    moving: bool,
    casts_directional_shadow: bool,
    rule: Rule,
}

/// Every triangle of `placed` that rays may stop at under the visibility
/// mask `mask`: no blending, transmission or hidden groups.
fn triangles(placed: &[Placed], mask: u32) -> Vec<Triangle> {
    let mut triangles = Vec::new();
    for instance in placed {
        let pose = DMat4::from_cols_array(&instance.pose.to_cols_array().map(f64::from));
        let joint = instance.joint.map_or(DMat4::IDENTITY, |joint| {
            DMat4::from_cols_array(&joint.to_cols_array().map(f64::from))
        });
        let world = pose * joint;
        let normal_matrix = world.inverse().transpose();
        for (mesh_id, mesh) in instance.asset.meshes.iter().enumerate() {
            let material = &instance.asset.materials[mesh.material];
            let rule = match material.alpha {
                _ if material.transmission > 0. => continue,
                AlphaMode::Blend { .. } => continue,
                _ if material.visibility_group & mask != material.visibility_group => continue,
                AlphaMode::Opaque => Rule::Solid {
                    double_sided: material.double_sided,
                },
                AlphaMode::Mask { cutoff } => Rule::Masked {
                    double_sided: material.double_sided,
                    cutoff,
                },
            };
            for (triangle, indices) in mesh.indices.chunks_exact(3).enumerate() {
                let vertices = [0, 1, 2].map(|i| &mesh.vertices[indices[i] as usize]);
                let corners = vertices.map(|vertex| {
                    world.transform_point3(DVec3::from_array(vertex.position.map(f64::from)))
                });
                let winding = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
                triangles.push(Triangle {
                    id: (instance.id.index() as u32, mesh_id as u32, triangle as u32),
                    corners,
                    alphas: vertices.map(|vertex| f64::from(vertex.color[3] * material.base[3])),
                    normals: vertices.map(|vertex| {
                        normal_matrix
                            .transform_vector3(DVec3::from_array(vertex.normal.map(f64::from)))
                            .normalize()
                    }),
                    front: if world.determinant() < 0. {
                        -winding
                    } else {
                        winding
                    },
                    moving: instance.moving,
                    casts_directional_shadow: material.casts_directional_shadow,
                    rule,
                });
            }
        }
    }
    triangles
}

/// The kinds of instances a ray takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kinds {
    All,
    Static,
    Moving,
}

/// A triangle a ray met within its interval: the triangle, its distance
/// and identity, the barycentrics of its second and third corners, and
/// whether the ray's rules accept it.
#[derive(Clone, Copy, Debug)]
struct Met {
    triangle: usize,
    t: f64,
    id: (u32, u32, u32),
    barycentrics: [f64; 2],
    accepted: bool,
}

/// How far from an edge, a cut-out boundary or the ray's plane a meeting
/// must lie for f32 arithmetic to decide it as f64 does.
const MARGIN: f64 = 1e-4;

/// Every triangle of `triangles` but `receiver` that `ray` meets within its
/// interval, its end excluded where `open_end`, nearest first, each judged
/// by the ray's `sides` (AS_RASTER rejects a single-sided back face, SHADOW
/// a single-sided front face, BOTH neither, DIRECTIONAL_BOTH what BOTH does
/// while passing every face of a material that casts no directional shadow),
/// none for a ray whose meetings f32 arithmetic could decide otherwise
/// (near an edge, a cut-out boundary or grazing).
fn meet(
    triangles: &[Triangle],
    ray: [f32; 8],
    (sides, kinds, open_end): (u32, Kinds, bool),
    receiver: Option<(u32, u32, u32)>,
) -> Option<Vec<Met>> {
    let origin = DVec3::new(ray[0].into(), ray[1].into(), ray[2].into());
    let direction = DVec3::new(ray[4].into(), ray[5].into(), ray[6].into());
    let (t_min, t_max) = (f64::from(ray[3]), f64::from(ray[7]));
    let mut met = Vec::new();
    for (index, triangle) in triangles.iter().enumerate() {
        if receiver == Some(triangle.id) {
            continue;
        }
        let wanted = match kinds {
            Kinds::All => true,
            Kinds::Static => !triangle.moving,
            Kinds::Moving => triangle.moving,
        };
        if !wanted {
            continue;
        }
        let [a, b, c] = triangle.corners;
        let normal = (b - a).cross(c - a);
        let denominator = normal.dot(direction);
        if denominator.abs() < MARGIN * normal.length() * direction.length() {
            if denominator != 0. {
                return None;
            }
            continue;
        }
        let t = normal.dot(a - origin) / denominator;
        let point = origin + direction * t;
        let area = normal.length_squared();
        let weight = |p: DVec3, q: DVec3| (q - p).cross(point - p).dot(normal) / area;
        let bary = [weight(b, c), weight(c, a), weight(a, b)];
        if bary.iter().any(|w| w.abs() < MARGIN) {
            return None;
        }
        if bary.iter().any(|&w| w < 0.) {
            continue;
        }
        if (t - t_min).abs() < MARGIN || (t - t_max).abs() < MARGIN {
            return None;
        }
        let end = if open_end { t >= t_max } else { t > t_max };
        if t < t_min || end {
            continue;
        }
        let front = triangle.front.dot(direction) < 0.;
        let (double_sided, cutoff) = match triangle.rule {
            Rule::Solid { double_sided } => (double_sided, None),
            Rule::Masked {
                double_sided,
                cutoff,
            } => (double_sided, Some(f64::from(cutoff))),
        };
        let mut accepted = double_sided
            || match sides {
                AS_RASTER => front,
                SHADOW => !front,
                _ => true,
            };
        accepted &= sides != DIRECTIONAL_BOTH || triangle.casts_directional_shadow;
        if let Some(cutoff) = cutoff {
            let alpha: f64 = (0..3).map(|i| bary[i] * triangle.alphas[i]).sum();
            if (alpha - cutoff).abs() < MARGIN * 10. {
                return None;
            }
            accepted &= alpha >= cutoff;
        }
        met.push(Met {
            triangle: index,
            t,
            id: triangle.id,
            barycentrics: [bary[1], bary[2]],
            accepted,
        });
    }
    met.sort_by(|a, b| a.t.total_cmp(&b.t));
    Some(met)
}

/// Distances the oracle and the hardware agree on.
const T_TOLERANCE: f64 = 1e-4;

/// The answers the architecture allows a nearest ray that met `met`: the
/// accepted meetings at the nearest accepted distance, and, where a
/// rejected meeting lies at exactly that distance, those at the next
/// accepted distance too, since one opaque query cannot list ties and the
/// re-trace steps past the rejected one; a miss where every accepted
/// distance is so tied.
fn allowed(met: &[Met]) -> (Vec<Met>, bool) {
    let mut allowed = Vec::new();
    let mut accepted = met.iter().filter(|met| met.accepted).peekable();
    while let Some(&first) = accepted.peek() {
        let t = first.t;
        let group: Vec<Met> = met
            .iter()
            .filter(|other| other.accepted && (other.t - t).abs() < T_TOLERANCE)
            .copied()
            .collect();
        allowed.extend(&group);
        let tied = met
            .iter()
            .any(|other| !other.accepted && (other.t - t).abs() < T_TOLERANCE);
        if !tied {
            return (allowed, false);
        }
        while accepted
            .peek()
            .is_some_and(|next| (next.t - t).abs() < T_TOLERANCE)
        {
            accepted.next();
        }
    }
    (allowed, true)
}

/// A batch of rays through one function, accepting one side policy and
/// leaving one receiver (as `Query::bind` takes it).
struct Batch<'a> {
    function: Function,
    sides: u32,
    receiver: [u32; 2],
    rays: &'a [[f32; 8]],
}

/// The hardware forms `device`'s backend runs: the baseline on every one,
/// and the candidate form where the backend may run it
/// (`RayQueryForm::lowered`: Vulkan, DX12 and Metal).
fn forms(device: &wgpu::Device) -> Vec<RayQueryForm> {
    let mut forms = vec![RayQueryForm::Baseline];
    if RayQueryForm::lowered(device.adapter_info().backend) {
        forms.push(RayQueryForm::Candidates);
    }
    forms
}

/// Waits for the queue's work, failing rather than waiting forever.
fn wait(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .expect("the GPU finished the frame");
}

/// One frame of `scene` seen from `eye` with group zero visible, as a
/// renderer's prepare and deform pass run it while hardware ray tracing is
/// in effect in `form`, then each of `batches` traced through `query`, the
/// dispatch over that form: each batch's hits.
fn frame(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    (query, deform, form): (&Query, &mut Deform, RayQueryForm),
    eye: Vec3,
    batches: &[Batch<'_>],
) -> Vec<Vec<[u32; 8]>> {
    trace_frame(
        (device, queue),
        scene,
        (query, deform, Some(form)),
        eye,
        batches,
    )
}

fn trace_frame(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    (query, deform, form): (&Query, &mut Deform, Option<RayQueryForm>),
    eye: Vec3,
    batches: &[Batch<'_>],
) -> Vec<Vec<[u32; 8]>> {
    scene.begin_frame(device, queue);
    scene.prepare_displacements(device, queue, 0, 0., true, |_, _, _| true);
    if let Some(form) = form {
        scene
            .prepare_acceleration_structures(device, queue, eye, form)
            .expect("the device holds a TLAS");
    }
    scene.finish_displacements(device, queue, form.is_some());
    scene.update_rays(queue, 0, form.is_some());
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&Default::default());
    deform.dispatch(
        (device, &crate::view::compile::Compiler::new(device)),
        queue,
        &mut encoder,
        scene,
        None,
    );
    if !scene.instances.displaced.is_empty() {
        crate::stages::ray_producers::RayProducers::default().encode(
            &crate::view::compile::Compiler::new(device),
            (device, queue, &mut encoder),
            scene,
            0.,
            None,
        );
    }
    if form.is_some() {
        scene.encode_acceleration_structures(&mut encoder);
    }
    let tlas = scene.acceleration_structures().map(|a| &a.tlas().raw);
    let readbacks: Vec<_> = batches
        .iter()
        .map(|batch| {
            let rays = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hardware oracle rays"),
                contents: bytemuck::cast_slice(batch.rays),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let size = rays.size();
            let hits = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hardware oracle hits"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hardware oracle readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bindings = query.bind(
                device,
                (&rays, &hits),
                (batch.function, batch.sides, batch.receiver),
                tlas,
            );
            query.trace(
                &mut encoder,
                &scene.scene_group,
                scene.materials.ray_maps(),
                &bindings,
                batch.rays.len() as u32,
            );
            encoder.copy_buffer_to_buffer(&hits, 0, &readback, 0, size);
            readback
        })
        .collect();
    queue.submit([encoder.finish()]);
    scene.finish_open_frame();
    for readback in &readbacks {
        readback.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    }
    wait(device);
    let error = pollster::block_on(validation.pop());
    assert!(error.is_none(), "{error:?}");
    readbacks
        .iter()
        .map(|readback| {
            let hits = bytemuck::cast_slice(&readback.get_mapped_range(..).unwrap()).to_vec();
            readback.unmap();
            hits
        })
        .collect()
}

/// Asserts a nearest ray's hardware `hit` is one the architecture allows
/// for what the ray `met`.
fn assert_nearest(hit: &[u32; 8], met: &[Met], label: &str) {
    let (allowed, miss) = allowed(met);
    if hit[0] == 0 {
        assert!(miss, "{label}: missed; the oracle allows {allowed:?}");
        return;
    }
    let t = f64::from(f32::from_bits(hit[4]));
    let barycentrics = [f32::from_bits(hit[5]), f32::from_bits(hit[6])].map(f64::from);
    let id = (hit[1], hit[2], hit[3]);
    let matched = allowed.iter().find(|met| met.id == id);
    let Some(met) = matched else {
        panic!("{label}: hit {id:?} at {t}; the oracle allows {allowed:?}, miss {miss}");
    };
    assert!(
        (met.t - t).abs() < T_TOLERANCE,
        "{label}: hit {id:?} at {t}, the oracle's at {}",
        met.t
    );
    for (actual, expected) in barycentrics.iter().zip(met.barycentrics) {
        assert!(
            (actual - expected).abs() < 1e-3,
            "{label}: barycentrics {barycentrics:?}, the oracle's {:?}",
            met.barycentrics
        );
    }
}

/// Asserts a visibility ray's hardware answer (`visible`) is one the
/// architecture allows for what the ray `met`: occluded where it met an
/// accepted triangle, unless every accepted distance is tied with a
/// rejected triangle's.
fn assert_visible(visible: bool, met: &[Met], label: &str) {
    let (allowed, miss) = allowed(met);
    if visible {
        assert!(miss, "{label}: visible past {allowed:?}");
    } else {
        assert!(
            !allowed.is_empty(),
            "{label}: occluded; the oracle met {met:?}"
        );
    }
}

// The smallest hardware trace, first: one triangle, one ray, under each
// form. Plausible defects: the query reading another instance, mesh or
// triangle than the hardware committed (custom index, geometry or
// primitive), barycentrics in another vertex order than the portable
// solve's, or a committed hit mistaken for a miss. The oracle is the
// triangle's plane and edges in f64.
#[test]
fn one_ray_meets_one_triangle() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    for form in forms(&device) {
        let mut scene = Scene::new(&device, &queue);
        let mut mesh = solid(Vec3::new(0.2, 0.1, -2.), 2., Vec3::Z, 0);
        mesh.indices.truncate(3);
        let placed = [place(
            gpu,
            &mut scene,
            asset(vec![mesh], vec![opaque()]),
            Mat4::IDENTITY,
            Mobility::Static,
            None,
        )];
        let query = Query::with_path(&device, Some(form));
        let mut deform = Deform::new(&device);
        let ray = [0.3, -0.2, 3., 0., 0.01, 0.02, -1., 100.];
        let hits = frame(
            gpu,
            &mut scene,
            (&query, &mut deform, form),
            Vec3::Z * 10.,
            &[Batch {
                function: Function::Nearest,
                sides: AS_RASTER,
                receiver: [0; 2],
                rays: &[ray],
            }],
        );
        let met = meet(
            &triangles(&placed, 0),
            ray,
            (AS_RASTER, Kinds::All, false),
            None,
        )
        .unwrap();
        assert_eq!(met.len(), 1, "the ray meets the triangle");
        assert_nearest(&hits[0][0], &met, &format!("{form:?}: one ray"));
    }
}

/// Six squares of half-size `half` about `centre`, each facing out: a
/// closed single-sided box of material 0.
fn closed_box(centre: Vec3, half: f32) -> Vec<CpuMesh> {
    [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ]
    .map(|facing| solid(centre + facing * half, half * 2., facing, 0))
    .to_vec()
}

/// The oracle scene: a wall behind everything, and before it a single-sided
/// square seen from its back and a double-sided one seen from its back; a
/// model whose blended square hides an opaque
/// one; an all-blended square; a hidden group's square before an opaque
/// one; single- and double-sided masked squares (one predicate instance
/// under the baseline form, in the TLAS under the candidate form); two
/// moving squares, one mirrored; two instances of one square at one pose (a tie both
/// accept); one model's two coplanar squares wound opposite ways (a tie a
/// single-sided rule splits); a model whose two squares that cast no
/// directional shadow, a double-sided one and a single-sided one seen from
/// its back, hide an opaque one seen from its back; two nested closed
/// boxes; and a deforming
/// instance of an opaque and a masked square, horizontal at rest and
/// turned upright by its joint. Rays come from the camera, from inside the
/// inner box and from below. Each is placed in `scene`.
fn oracle_scene(gpu: (&wgpu::Device, &wgpu::Queue), scene: &mut Scene) -> Vec<Placed> {
    let gradient = [0., 1., 1., 1.];
    let mut placed = Vec::new();
    let mut add = |asset, pose, mobility, joint| {
        placed.push(place(gpu, scene, asset, pose, mobility, joint));
    };
    let at = Mat4::from_translation;
    let one = |mesh| asset(vec![mesh], vec![opaque()]);
    add(
        one(solid(Vec3::new(0., 0., -6.), 16., Vec3::Z, 0)),
        Mat4::IDENTITY,
        Mobility::Static,
        None,
    );
    add(
        one(solid(Vec3::ZERO, 2.5, Vec3::NEG_Z, 0)),
        at(Vec3::new(-4., 3., 0.)),
        Mobility::Static,
        None,
    );
    add(
        asset(
            vec![
                solid(Vec3::new(0., 0., 1.), 2.5, Vec3::Z, 0),
                solid(Vec3::new(0., 0., -1.), 2.5, Vec3::Z, 1),
            ],
            vec![blended(), opaque()],
        ),
        at(Vec3::new(-4., -3., 0.)),
        Mobility::Static,
        None,
    );
    add(
        asset(vec![solid(Vec3::ZERO, 2.5, Vec3::Z, 0)], vec![blended()]),
        at(Vec3::new(0., 4.5, 2.)),
        Mobility::Static,
        None,
    );
    add(
        asset(
            vec![
                solid(Vec3::new(0., 0., 1.), 2.5, Vec3::Z, 0),
                solid(Vec3::new(0., 0., -2.), 2.5, Vec3::Z, 1),
            ],
            vec![material(AlphaMode::Opaque, false, 1), opaque()],
        ),
        at(Vec3::new(0., -4.5, 0.)),
        Mobility::Static,
        None,
    );
    add(
        asset(
            vec![
                square(Vec3::ZERO, 2.5, Vec3::Z, 0, gradient),
                // Its back still cuts out where alpha fails, even without a side test.
                square(Vec3::new(0., 3., 0.), 2.5, Vec3::NEG_Z, 1, gradient),
            ],
            vec![masked(false), masked(true)],
        ),
        at(Vec3::new(4., 3., 0.5)),
        Mobility::Static,
        None,
    );
    add(
        one(solid(Vec3::new(0.3, 0., 0.), 2.5, Vec3::Z, 0)),
        Mat4::from_scale_rotation_translation(
            Vec3::new(-1., 1., 1.),
            Quat::IDENTITY,
            Vec3::new(4., -3., 0.),
        ),
        Mobility::Moving,
        None,
    );
    add(
        one(solid(Vec3::ZERO, 1.5, Vec3::Z, 0)),
        at(Vec3::new(-6.5, 0., 2.)),
        Mobility::Moving,
        None,
    );
    for _ in 0..2 {
        add(
            one(solid(Vec3::ZERO, 1.5, Vec3::Z, 0)),
            at(Vec3::new(2.2, 0., 3.)),
            Mobility::Static,
            None,
        );
    }
    add(
        asset(
            vec![
                solid(Vec3::ZERO, 1.5, Vec3::NEG_Z, 0),
                solid(Vec3::ZERO, 1.5, Vec3::Z, 0),
            ],
            vec![opaque()],
        ),
        at(Vec3::new(-2.2, 0., 3.)),
        Mobility::Static,
        None,
    );
    add(
        asset(
            vec![solid(Vec3::ZERO, 2., Vec3::NEG_Z, 0)],
            vec![material(AlphaMode::Opaque, true, 0)],
        ),
        at(Vec3::new(-6.5, 4.5, 1.)),
        Mobility::Static,
        None,
    );
    add(
        asset(
            vec![
                solid(Vec3::new(0., 0., 1.5), 1.5, Vec3::Z, 0),
                solid(Vec3::new(0., 0., 0.5), 1.5, Vec3::NEG_Z, 1),
                solid(Vec3::new(0., 0., -1.), 1.5, Vec3::NEG_Z, 2),
            ],
            vec![uncast(true), uncast(false), opaque()],
        ),
        at(Vec3::new(-6.5, -5., 0.)),
        Mobility::Static,
        None,
    );
    let mut boxes = closed_box(Vec3::ZERO, 1.5);
    boxes.extend(closed_box(Vec3::ZERO, 0.5));
    add(
        asset(boxes, vec![opaque()]),
        at(Vec3::new(0., 0., -3.)),
        Mobility::Static,
        None,
    );
    add(
        asset(
            vec![
                solid(Vec3::Y, 2., Vec3::Y, 2),
                solid(Vec3::ZERO, 2., Vec3::Y, 0),
                solid(Vec3::new(2.2, 1., 0.), 2., Vec3::Y, 3),
                square(Vec3::new(2.2, 0., 0.), 2., Vec3::Y, 1, gradient),
            ],
            vec![opaque(), masked(false), blended(), glass()],
        ),
        at(Vec3::new(5., 0.5, 4.)),
        Mobility::Moving,
        Some(Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)),
    );
    placed
}

/// The oracle scene's rays: a jittered grid from the camera toward the
/// wall, rays leaving the centre of the nested boxes every way, and rays
/// from below toward the squares' edges and backs, each over `interval`'s
/// choice of interval for ray `i`.
fn oracle_rays(interval: impl Fn(usize) -> (f32, f32)) -> Vec<[f32; 8]> {
    // A fixed PRNG chooses physical cases; it derives no expected hit.
    let mut state = 0x5eed_1234u32;
    let mut random = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16_777_216.
    };
    let mut rays = Vec::new();
    let mut push = |origin: Vec3, direction: Vec3| {
        let (t_min, t_max) = interval(rays.len());
        rays.push([
            origin.x,
            origin.y,
            origin.z,
            t_min,
            direction.x,
            direction.y,
            direction.z,
            t_max,
        ]);
    };
    for row in 0..40 {
        for column in 0..40 {
            let x = -7.5 + 15. * (column as f32 + random()) / 40.;
            let y = -7.5 + 15. * (row as f32 + random()) / 40.;
            let direction = Vec3::new(random() - 0.5, random() - 0.5, -8.) * 0.125;
            push(Vec3::new(x, y, 10.), direction);
        }
    }
    for _ in 0..256 {
        let direction = Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5);
        push(Vec3::new(0.01, 0.02, -3.03), direction.normalize() * 0.7);
    }
    for _ in 0..256 {
        let origin = Vec3::new(random() * 14. - 7., -9., random() * 8. - 5.);
        let direction = Vec3::new(random() - 0.5, 1., random() - 0.5);
        push(origin, direction);
    }
    rays
}

/// Asserts a decoded hit (`Function::Decoded`) is the hit decode of the
/// triangle the oracle's ray met, `met`, the one the architecture allows:
/// its distance, its geometric normal (its authored front) and its
/// interpolated shading normal, turned to face the ray.
fn assert_decoded(hit: &[u32; 8], met: &Met, triangles: &[Triangle], ray: [f32; 8], label: &str) {
    assert_eq!(hit[0], 1, "{label}: the decode missed {met:?}");
    let words = |at: usize| {
        DVec3::new(
            f32::from_bits(hit[at]).into(),
            f32::from_bits(hit[at + 1]).into(),
            f32::from_bits(hit[at + 2]).into(),
        )
    };
    let (normal, geometric) = (words(1), words(4));
    let t = f64::from(f32::from_bits(hit[7]));
    assert!(
        (t - met.t).abs() < T_TOLERANCE,
        "{label}: decoded at {t}, met {met:?}"
    );
    let triangle = &triangles[met.triangle];
    let expected = triangle.front.normalize();
    assert!(
        geometric.distance(expected) < 1e-3,
        "{label}: geometric normal {geometric}, the oracle's {expected} ({met:?})"
    );
    let [u, v] = met.barycentrics;
    let interpolated =
        (triangle.normals[0] * (1. - u - v) + triangle.normals[1] * u + triangle.normals[2] * v)
            .normalize();
    let direction = DVec3::new(ray[4].into(), ray[5].into(), ray[6].into());
    let facing = if expected.dot(direction) < 0. {
        interpolated
    } else {
        -interpolated
    };
    assert!(
        normal.distance(facing) < 1e-3,
        "{label}: shading normal {normal}, the oracle's {facing} ({met:?})"
    );
}

/// What the hardware's answers under `form` for `rays` through `function`,
/// accepting `sides` and leaving `receiver`, must be by the oracle over
/// `triangles`; the rays it decided.
fn check(
    (triangles, form): (&[Triangle], RayQueryForm),
    (function, sides, receiver): (Function, u32, Option<(u32, u32, u32)>),
    rays: &[[f32; 8]],
    hits: &[[u32; 8]],
) -> usize {
    let (kinds, open_end) = match function {
        Function::MovingNearest => (Kinds::Moving, false),
        Function::StaticVisible => (Kinds::Static, true),
        _ => (Kinds::All, false),
    };
    let sides = match function {
        Function::MovingNearest | Function::StaticVisible | Function::NearestExceptReceiver => {
            AS_RASTER
        }
        _ => sides,
    };
    let mut decided = 0;
    for (i, (ray, hit)) in rays.iter().zip(hits).enumerate() {
        let Some(met) = meet(triangles, *ray, (sides, kinds, open_end), receiver) else {
            continue;
        };
        decided += 1;
        let label = format!("{form:?} {function:?} sides {sides} ray {i} {ray:?}");
        match function {
            Function::Visible | Function::StaticVisible => {
                assert_visible(hit[0] == 1, &met, &label)
            }
            Function::Decoded => match allowed(&met) {
                (allowed, false) if allowed.len() == 1 => {
                    assert_decoded(hit, &allowed[0], triangles, *ray, &label)
                }
                (allowed, miss) if allowed.is_empty() && miss => {
                    assert_eq!(hit[0], 0, "{label}: decoded a hit the oracle misses")
                }
                _ => decided -= 1,
            },
            _ => assert_nearest(hit, &met, &label),
        }
    }
    decided
}

// Plausible defects, each a wrong answer against the oracle: the hardware's
// side or winding read instead of the object-space winding (mirrored square,
// boxes seen from inside); a double-sided material's back face rejected; a
// ray-traced shadow ray's side policy taking a single-sided front face, or
// rejecting a back face or a double-sided face; a directional light's
// shadow ray stopping at a material that casts no directional shadow, on
// either side or where it is double-sided, or any other ray passing it; a
// dynamic GI probe hit's ray toward the directional light doing so, or
// rejecting a single-sided face of a material that casts one; no
// re-trace past a rejected hit, or one that skips
// a nearer occluder (blended, hidden and back faces before an opaque one;
// nested boxes; any-hit visibility rays whose first hit is rejected); the
// re-trace stepping back onto the same hit; masks selecting the wrong kinds
// (static-only and moving-only functions); the open end of the static
// segment ignored; predicate instances or left-out instances not walked;
// blended-only models in the TLAS; a deforming instance's BLAS built before
// its deformation or from its rest pose, or its hits judged or decoded at
// rest; cut-out texels not cut on a deforming instance's committed hits;
// barycentrics in another vertex order; a receiver's own triangle not left
// (by index, mesh and triangle as the hardware reports them), or a nearest
// ray leaving one that takes one kind only (world-space reflections' `All`
// reach); a hit's
// distance or normals decoded from the rest pose or the wrong triangle.
// Under the candidate form, besides: a masked mesh's candidate confirmed
// on a cut-out texel or never confirmed, a candidate judged without the
// predicate's other rules, a confirmed hit judged again as another
// triangle, or a masked model left on the walk.
// Run under each form the device's backend runs, twice: at the device's
// limits, where the TLAS holds every opaque and deforming instance (and,
// under the candidate form, the masked one), and with the TLAS held to the
// four nearest, where the walk covers the rest. An exactly
// tied pair is accepted either way; one the single-sided rule splits may
// skip to the hit behind it, the limitation the architecture states.
#[test]
fn hardware_rays_match_the_oracle() {
    let probe = test_support::ray_tracing_device(|limits| limits);
    let Some(forms) = probe.map(|(device, _)| forms(&device)) else {
        return;
    };
    for (form, capacity) in forms
        .into_iter()
        .flat_map(|form| [(form, None), (form, Some(4))])
    {
        let Some((device, queue)) = test_support::ray_tracing_device(|limits| wgpu::Limits {
            max_tlas_instance_count: capacity.unwrap_or(limits.max_tlas_instance_count),
            ..limits
        }) else {
            return;
        };
        let gpu = (&device, &queue);
        let mut scene = Scene::new(&device, &queue);
        let placed = oracle_scene(gpu, &mut scene);
        let deforming = placed.last().expect("the deforming instance").id.index();
        let masked = placed
            .iter()
            .find(|placed| {
                placed.joint.is_none()
                    && matches!(placed.asset.materials[0].alpha, AlphaMode::Mask { .. })
            })
            .expect("the masked square")
            .id
            .index();
        let query = Query::with_path(&device, Some(form));
        let mut deform = Deform::new(&device);
        let nearest = oracle_rays(|_| (0., 100.));
        let segments = oracle_rays(|i| {
            let t_max = 2. + (i % 37) as f32 * 0.5;
            (0.05 * (i % 3) as f32, t_max)
        });
        // The moving rays leave the deforming instance's first opaque triangle,
        // the static ones the wall's, and the nearest rays of both kinds
        // either, as a receiver's own triangle: its index plus one and the
        // word of its first index.
        let receiver = |placed: &Placed, mesh: usize| {
            let indices = scene.models.get(placed.model).unwrap().ray_meshes[mesh].indices;
            let index = placed.id.index() as u32;
            ([index + 1, indices], Some((index, mesh as u32, 0)))
        };
        let (moving, moving_id) = receiver(placed.last().unwrap(), 1);
        let (wall, wall_id) = receiver(&placed[0], 0);
        let none = ([0; 2], None);
        let batches = [
            (Function::Nearest, AS_RASTER, none, &nearest),
            (Function::Nearest, BOTH, none, &nearest),
            (Function::Nearest, SHADOW, none, &nearest),
            (Function::Nearest, DIRECTIONAL_BOTH, none, &nearest),
            (Function::Visible, AS_RASTER, none, &segments),
            (Function::Visible, BOTH, none, &segments),
            (Function::Visible, SHADOW, none, &segments),
            (Function::Visible, DIRECTIONAL_BOTH, none, &segments),
            (Function::MovingNearest, AS_RASTER, none, &nearest),
            (
                Function::MovingNearest,
                AS_RASTER,
                (moving, moving_id),
                &nearest,
            ),
            (Function::StaticVisible, AS_RASTER, none, &segments),
            (
                Function::StaticVisible,
                AS_RASTER,
                (wall, wall_id),
                &segments,
            ),
            (Function::NearestExceptReceiver, AS_RASTER, none, &nearest),
            (
                Function::NearestExceptReceiver,
                AS_RASTER,
                (wall, wall_id),
                &nearest,
            ),
            (
                Function::NearestExceptReceiver,
                AS_RASTER,
                (moving, moving_id),
                &nearest,
            ),
            (Function::Decoded, BOTH, none, &nearest),
        ];
        let hits = frame(
            gpu,
            &mut scene,
            (&query, &mut deform, form),
            Vec3::Z * 10.,
            &batches.map(|(function, sides, (receiver, _), rays)| Batch {
                function,
                sides,
                receiver,
                rays,
            }),
        );
        let acceleration = scene.acceleration_structures().expect("structures");
        assert!(
            acceleration.holds(deforming),
            "the deforming instance, nearest the eye, is held"
        );
        if capacity.is_none() {
            // Only the candidate form's loop judges a masked model's
            // triangles in the TLAS; the baseline walks it.
            assert_eq!(
                acceleration.holds(masked),
                form == RayQueryForm::Candidates,
                "{form:?}: the masked square's instance in the TLAS"
            );
        }
        let triangles = triangles(&placed, 0);
        for (&(function, sides, (_, receiver), rays), hits) in batches.iter().zip(&hits) {
            let decided = check((&triangles, form), (function, sides, receiver), rays, hits);
            assert!(
                decided * 10 > rays.len() * 9,
                "{form:?} {function:?}: the oracle decided only {decided} of {} rays",
                rays.len()
            );
        }
    }
}

// A material edit can change BLAS membership without changing the model
// class, the number of descriptors or the pose. Trace immediately and
// again after compaction, comparing both stacks to their authored planes.
// Only the front two layers can cast directional shadows. Alpha and
// transmission edits remove and restore the last caster in each stack.
#[test]
fn hardware_rays_match_the_oracle_after_material_edits() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    for form in forms(&device) {
        let mut scene = Scene::new(&device, &queue);
        let query = Query::with_path(&device, Some(form));
        let mut deform = Deform::new(&device);
        let stack = asset(
            vec![
                square(Vec3::Z * 2., 2., Vec3::Z, 0, [0., 1., 1., 0.]),
                solid(Vec3::ZERO, 2., Vec3::Z, 1),
                solid(Vec3::Z, 2., Vec3::Z, 2),
            ],
            vec![blended(), uncast(true), glass()],
        );
        let mut placed = vec![
            place(
                gpu,
                &mut scene,
                stack.clone(),
                Mat4::from_translation(-2. * Vec3::X),
                Mobility::Static,
                None,
            ),
            place(
                gpu,
                &mut scene,
                stack,
                Mat4::from_translation(2. * Vec3::X) * Mat4::from_scale(Vec3::new(-1., 1., 1.)),
                Mobility::Moving,
                Some(Mat4::IDENTITY),
            ),
        ];
        // Spend the first frame's budget outside the test rays. The rigid
        // stack starts on the walk and is edited before its first build.
        let mut large = solid(Vec3::Z * 4., 0.5, Vec3::Z, 0);
        large.vertices.resize(
            super::acceleration::MOST_VERTICES_PER_FRAME as usize,
            large.vertices[0],
        );
        test_support::add_static(
            &device,
            &queue,
            &mut scene,
            asset(vec![large], vec![opaque()]),
        );
        let rays = [-2.5, -1.5, 1.5, 2.5].map(|x| [x, 0.125, 5., 0., 0., 0., -1., 10.]);
        let segments = rays.map(|mut ray| {
            ray[7] = 4.5;
            ray
        });
        let directional = rays.map(|mut ray| {
            ray[2] = 9.;
            ray
        });
        let batches = [
            (Function::Nearest, BOTH, &rays),
            (Function::Visible, BOTH, &segments),
            (Function::Visible, SHADOW, &rays),
            (Function::Visible, DIRECTIONAL_BOTH, &directional),
            (Function::Nearest, DIRECTIONAL_BOTH, &directional),
            (Function::NearestExceptReceiver, AS_RASTER, &rays),
            (Function::MovingNearest, AS_RASTER, &rays),
            (Function::StaticVisible, AS_RASTER, &rays),
        ]
        .map(|(function, sides, rays)| Batch {
            function,
            sides,
            receiver: [0; 2],
            rays,
        });
        let mut trace = |scene: &mut Scene, placed: &[Placed]| {
            let hits = frame(
                gpu,
                scene,
                (&query, &mut deform, form),
                Vec3::Z * 5.,
                &batches,
            );
            let geometry = triangles(placed, 0);
            for (batch, hits) in batches.iter().zip(&hits) {
                assert_eq!(
                    check(
                        (&geometry, form),
                        (batch.function, batch.sides, None),
                        batch.rays,
                        hits
                    ),
                    rays.len()
                );
            }
            let acceleration = scene.acceleration_structures().unwrap();
            // Count the budget-spending quad and the oracle triangles
            // resident on hardware. A predicate-only fix leaves extra triangles.
            let held = geometry
                .iter()
                .filter(|t| acceleration.holds(t.id.0 as usize))
                .count();
            assert_eq!(scene.diagnostic_resources().blas_triangles, held as u64 + 2);
            acceleration.holds(placed[0].id.index())
        };
        assert!(!trace(&mut scene, &placed));
        let edit = |scene: &mut Scene, placed: &mut [Placed], mesh: usize, material: Material| {
            for p in placed {
                let id = scene.drawn_model(p.model).meshes[mesh].material;
                let mut values = scene.material(id).unwrap();
                values.alpha = material.alpha;
                values.transmission = material.transmission;
                scene.set_material(&queue, id, values).unwrap();
                p.asset.materials[mesh] = material.clone();
            }
        };
        edit(&mut scene, &mut placed, 0, opaque());
        assert!(trace(&mut scene, &placed));
        // Let the rigid build start compaction before changing its mapping.
        trace(&mut scene, &placed);
        trace(&mut scene, &placed);
        edit(&mut scene, &mut placed, 0, blended());
        edit(&mut scene, &mut placed, 2, opaque());
        assert!(trace(&mut scene, &placed));
        edit(&mut scene, &mut placed, 2, glass());
        assert!(trace(&mut scene, &placed));
        edit(&mut scene, &mut placed, 0, masked(false));
        assert_eq!(trace(&mut scene, &placed), form == RayQueryForm::Candidates);
        let joint = Mat4::from_translation(Vec3::Z * 0.25);
        scene
            .set_instance_deformation(&queue, placed[1].id, &[joint], &[])
            .unwrap();
        placed[1].joint = Some(joint);
        edit(&mut scene, &mut placed, 0, blended());
        for _ in 0..5 {
            assert!(trace(&mut scene, &placed));
        }

        // Re-enable a caster behind more non-casting layers than the
        // hardware retry budget can cross. Only the directional rays
        // start above them. A predicate-only implementation misses.
        edit(&mut scene, &mut placed, 2, opaque());
        let layers = (0..260)
            .map(|i| solid(Vec3::Z * (6. + i as f32 * 0.01), 6., Vec3::Z, 0))
            .collect();
        placed.push(place(
            gpu,
            &mut scene,
            asset(layers, vec![uncast(false)]),
            Mat4::IDENTITY,
            Mobility::Moving,
            None,
        ));
        trace(&mut scene, &placed);
        assert!(
            scene
                .acceleration_structures()
                .unwrap()
                .holds(placed[2].id.index())
        );
    }
}

// A moving TLAS entry can displace the far static square, but while it
// fits it must leave the masked square's portable tree untouched. Check
// every square against the CPU triangles, including the skinned pose.
#[test]
fn only_static_coverage_changes_rebuild_the_static_walk() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| wgpu::Limits {
        max_tlas_instance_count: 2,
        ..limits
    }) else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let form = RayQueryForm::Baseline;
    let query = Query::with_path(&device, Some(form));
    let mut deform = Deform::new(&device);
    let square = |scene: &mut Scene, x, material, mobility, joint| {
        place(
            gpu,
            scene,
            asset(vec![solid(Vec3::ZERO, 1., Vec3::Z, 0)], vec![material]),
            Mat4::from_translation(Vec3::X * x),
            mobility,
            joint,
        )
    };
    let mut placed = vec![
        square(&mut scene, -4., masked(false), Mobility::Static, None),
        square(&mut scene, 10., opaque(), Mobility::Static, None),
    ];
    let rays = [-4., 10., 0., 2., 8.].map(|x| [x + 0.125, 0., 5., 0., 0., 0., -1., 10.]);
    let mut trace = |scene: &mut Scene, visible: &[Placed], builds| {
        let before = crate::counters::snapshot();
        let hits = frame(
            gpu,
            scene,
            (&query, &mut deform, form),
            Vec3::Z * 10.,
            &[Batch {
                function: Function::Nearest,
                sides: AS_RASTER,
                receiver: [0; 2],
                rays: &rays,
            }],
        );
        let counted = crate::counters::snapshot().since(&before);
        let decided = check(
            (&triangles(visible, 0), form),
            (Function::Nearest, AS_RASTER, None),
            &rays,
            &hits[0],
        );
        assert_eq!(decided, rays.len());
        assert_eq!(
            counted
                .step(crate::counters::BuildStep::StaticInstanceBvh)
                .calls,
            builds
        );
    };
    trace(&mut scene, &placed, 1);
    for joint in [None, Some(Mat4::from_translation(Vec3::Z))] {
        let moving = square(&mut scene, 0., opaque(), Mobility::Moving, joint);
        let id = moving.id;
        placed.push(moving);
        trace(&mut scene, &placed, 0);
        let mut state = *scene.instance(id).unwrap();
        state.capture_visible = false;
        scene.set_instance(&queue, id, state).unwrap();
        trace(&mut scene, &placed[..2], 0);
        state.capture_visible = true;
        scene.set_instance(&queue, id, state).unwrap();
        trace(&mut scene, &placed, 0);

        // A second mover takes the far square's slot, then gives it back.
        placed.push(square(&mut scene, 2., opaque(), Mobility::Moving, None));
        trace(&mut scene, &placed, 1);
        scene.remove_instance(placed.pop().unwrap().id).unwrap();
        trace(&mut scene, &placed, 1);
        scene.remove_instance(placed.pop().unwrap().id).unwrap();
        trace(&mut scene, &placed, 0);
    }
    // Reuse a portable slot elsewhere, then rebase both squares. Neither
    // edit changes which static entry the TLAS holds.
    scene.remove_instance(placed[0].id).unwrap();
    placed[0] = square(&mut scene, 2., masked(false), Mobility::Static, None);
    trace(&mut scene, &placed, 1);
    let shift = Vec3::X * 2.;
    scene.move_origin(&device, &queue, shift).unwrap();
    for square in &mut placed {
        square.pose = Mat4::from_translation(-shift) * square.pose;
    }
    trace(&mut scene, &placed, 1);

    // The masked square stops blocking rays without a TLAS change.
    let material = scene.drawn_model(placed[0].model).meshes[0].material;
    let mut values = scene.material(material).unwrap();
    values.alpha = blended().alpha;
    scene.set_material(&queue, material, values).unwrap();
    placed[0].asset.materials[0].alpha = values.alpha;
    trace(&mut scene, &placed, 1);
}

// A stale TLAS can bind successfully yet still hit the old triangle. Probe
// both positions and both mobility masks after each edit. With room for one
// instance the eye can change admission without a scene edit, and the
// excluded model's BLAS must build without rebuilding the TLAS.
#[test]
fn submitted_tlas_tracks_only_admitted_inputs() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| wgpu::Limits {
        max_tlas_instance_count: 1,
        ..limits
    }) else {
        return;
    };
    let gpu = (&device, &queue);
    let form = RayQueryForm::of_backend(device.adapter_info().backend);
    let query = Query::with_path(&device, Some(form));
    let mut deform = Deform::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let rays = [0., 2., 4.].map(|x| [x + 0.125, 0., 5., 0., 0., 0., -1., 10.]);
    let batches = [
        (Function::Nearest, AS_RASTER),
        (Function::MovingNearest, AS_RASTER),
        (Function::Visible, DIRECTIONAL_BOTH),
    ]
    .map(|(function, sides)| Batch {
        function,
        sides,
        receiver: [0; 2],
        rays: &rays,
    });
    let mut trace = |scene: &mut Scene, visible: &[Placed], x: f32| {
        let before = crate::counters::snapshot();
        let hits = frame(
            gpu,
            scene,
            (&query, &mut deform, form),
            Vec3::new(x, 0., 5.),
            &batches,
        );
        let geometry = triangles(visible, 0);
        for (batch, hits) in batches.iter().zip(&hits) {
            let decided = check(
                (&geometry, form),
                (batch.function, batch.sides, None),
                &rays,
                hits,
            );
            assert_eq!(decided, rays.len());
        }
        crate::counters::snapshot().since(&before)
    };
    let square = || asset(vec![solid(Vec3::ZERO, 1., Vec3::Z, 0)], vec![opaque()]);
    let mut placed = vec![place(
        gpu,
        &mut scene,
        square(),
        Mat4::IDENTITY,
        Mobility::Static,
        None,
    )];
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 1);
    // With the GPU drained after each frame, the compacted copy becomes
    // available during this run. Only its adoption warrants another build.
    let mut builds = 0;
    let mut copies = 0;
    for _ in 0..6 {
        let counts = trace(&mut scene, &placed, 0.);
        copies += counts.blas_compactions;
        builds += counts.tlas_builds;
        if counts.blas_compactions != 0 {
            assert_eq!(counts.tlas_builds, 0, "the copy is still in flight");
        }
    }
    assert_eq!((copies, builds), (1, 1));
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 0);

    // The transform alone changes. Drop the encoded frame and retry the
    // same pose, even though the CPU descriptors already show it.
    let id = placed[0].id;
    let mut state = *scene.instance(id).unwrap();
    state.pose = Mat4::from_translation(Vec3::X * 2.);
    scene.set_instance(&queue, id, state).unwrap();
    placed[0].pose = state.pose;
    scene.begin_frame(&device, &queue);
    scene
        .prepare_acceleration_structures(&device, &queue, Vec3::Z * 5., form)
        .unwrap();
    let mut abandoned = device.create_command_encoder(&Default::default());
    scene.encode_acceleration_structures(&mut abandoned);
    drop(abandoned);
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 1);
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 0);
    scene.move_origin(&device, &queue, Vec3::X * 2.).unwrap();
    placed[0].pose = Mat4::IDENTITY;
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 1);

    // Reuse the same slot, pose and model under a new identity, then
    // under a different mask. Moving-only rays now hit the square.
    let state = *scene.instance(id).unwrap();
    for mobility in [Mobility::Static, Mobility::Moving] {
        scene.remove_instance(placed[0].id).unwrap();
        placed[0].id = scene
            .add_instance(&device, &queue, state, mobility)
            .unwrap();
        placed[0].moving = mobility.is_moving();
        assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 1);
    }

    placed.push(place(
        gpu,
        &mut scene,
        asset(vec![solid(Vec3::ZERO, 1., Vec3::Z, 0)], vec![uncast(false)]),
        Mat4::from_translation(Vec3::X * 4.),
        Mobility::Static,
        None,
    ));
    let outside = trace(&mut scene, &placed, 0.);
    assert_eq!((outside.blas_builds, outside.tlas_builds), (1, 0));
    assert_eq!(trace(&mut scene, &placed, 1.).tlas_builds, 0);
    assert_eq!(trace(&mut scene, &placed, 4.).tlas_builds, 1);
    assert!(
        scene
            .acceleration_structures()
            .unwrap()
            .holds(placed[1].id.index())
    );

    // Replace geometry alone, then swap authored casting policies in
    // both directions without changing the instance or its transform.
    let mesh = solid(Vec3::Z, 1., Vec3::Z, 0);
    let model = placed[1].model;
    let caster = scene.drawn_model(placed[0].model).meshes[0].material;
    let non_caster = scene.drawn_model(model).meshes[0].material;
    for (material, authored) in [
        (non_caster, uncast(false)),
        (caster, opaque()),
        (non_caster, uncast(false)),
    ] {
        let replacement = crate::PreparedModel::new(vec![crate::ModelMesh {
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
            material,
            deformation: Default::default(),
        }])
        .unwrap();
        scene
            .set_model(&device, &queue, model, replacement)
            .unwrap();
        placed[1].asset.meshes[0] = mesh.clone();
        placed[1].asset.materials[0] = authored;
        assert_eq!(trace(&mut scene, &placed, 4.).tlas_builds, 1);
    }
    scene.remove_instance(placed.pop().unwrap().id).unwrap();
    assert_eq!(trace(&mut scene, &placed, 4.).tlas_builds, 1);
    scene.remove_instance(placed.pop().unwrap().id).unwrap();
    assert_eq!(trace(&mut scene, &[], 0.).tlas_builds, 1);
    assert_eq!(trace(&mut scene, &[], 0.).tlas_builds, 0);

    // The joint moves the square while its pose and BLAS handle stay put.
    placed.push(place(
        gpu,
        &mut scene,
        square(),
        Mat4::IDENTITY,
        Mobility::Moving,
        Some(Mat4::IDENTITY),
    ));
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 1);
    let joint = Mat4::from_translation(Vec3::X * 2.);
    scene
        .set_instance_deformation(&queue, placed[0].id, &[joint], &[])
        .unwrap();
    placed[0].joint = Some(joint);
    let moved = trace(&mut scene, &placed, 0.);
    assert_eq!((moved.deformed_blas_builds, moved.tlas_builds), (1, 1));
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 0);
    scene.free_acceleration_structures();
    assert_eq!(trace(&mut scene, &placed, 0.).tlas_builds, 1);
}

// Plausible defect: deferring a deforming BLAS while raster deformation keeps
// exchanging position slots and overwriting normals causes hardware ray
// acceptance and hit decoding to read a newer raster pose against an older
// BLAS, flipping facing, distance or shading normals. The oracle is the CPU
// double-precision triangle intersection over the last built joint pose while
// deferred, then over the newly adopted joint pose after catch-up.
#[test]
fn deferred_rays_follow_the_last_built_pose() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let form = RayQueryForm::of_backend(device.adapter_info().backend);
    let query = Query::with_path(&device, Some(form));
    let mut deform = Deform::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let square = || asset(vec![solid(Vec3::ZERO, 1., Vec3::Z, 0)], vec![opaque()]);
    let near = place(
        gpu,
        &mut scene,
        square(),
        Mat4::from_translation(Vec3::new(-4., 0., 0.)),
        Mobility::Moving,
        Some(Mat4::IDENTITY),
    );
    let mut target = place(
        gpu,
        &mut scene,
        square(),
        Mat4::IDENTITY,
        Mobility::Moving,
        Some(Mat4::IDENTITY),
    );
    let rays = [
        [0.125, 0., 5., 0., 0., 0., -1., 10.],
        [2.125, 0., 5., 0., 0., 0., -1., 10.],
        [0.125, 0., -5., 0., 0., 0., 1., 10.],
        [2.125, 0., -5., 0., 0., 0., 1., 10.],
    ];
    let batches = [
        (Function::Nearest, AS_RASTER),
        (Function::MovingNearest, AS_RASTER),
        (Function::Visible, DIRECTIONAL_BOTH),
    ]
    .map(|(function, sides)| Batch {
        function,
        sides,
        receiver: [0; 2],
        rays: &rays,
    });
    let mut run_and_check = |scene: &mut Scene, expected: &[Placed]| {
        let before = crate::counters::snapshot();
        let hits = frame(
            gpu,
            scene,
            (&query, &mut deform, form),
            Vec3::new(-4., 0., 2.),
            &batches,
        );
        let geometry = triangles(expected, 0);
        for (batch, hits) in batches.iter().zip(&hits) {
            let decided = check(
                (&geometry, form),
                (batch.function, batch.sides, None),
                &rays,
                hits,
            );
            assert_eq!(decided, rays.len());
        }
        crate::counters::snapshot().since(&before)
    };

    // Frame 0: initial builds of both instances are immediate.
    let init = run_and_check(&mut scene, &[near.clone(), target.clone()]);
    assert_eq!(init.deformed_blas_builds, 2);

    // Constrain recurring budget so only one quad fits per frame; near wins first.
    scene
        .acceleration
        .as_mut()
        .expect("structures")
        .set_deformed_budget_override(Some(1));

    // Frame 1: rotate + translate target while near also changes. Target is
    // deferred and must still trace cleanly against its committed bind pose
    // even though raster deformation wrote the new pose into the active slot.
    let pose_a = Mat4::from_translation(Vec3::X * 2.) * Mat4::from_rotation_y(std::f32::consts::PI);
    let near_pose_1 = Mat4::from_translation(Vec3::Y * 0.2);
    scene
        .set_instance_deformation(&queue, near.id, &[near_pose_1], &[])
        .unwrap();
    scene
        .set_instance_deformation(&queue, target.id, &[pose_a], &[])
        .unwrap();
    let mut near_expected = near.clone();
    near_expected.joint = Some(near_pose_1);
    let deferred = run_and_check(&mut scene, &[near_expected.clone(), target.clone()]);
    assert_eq!(deferred.deformed_blas_builds, 1);

    // Frame 2: advance target's raster pose again (exchanging raster slots) and
    // hold near's pose steady? No, keep near changing too: contention parity now
    // flips to oldest-first, so target catches up to its latest pose `pose_b`!
    let pose_b = Mat4::from_translation(Vec3::X * 2.) * Mat4::from_rotation_y(0.35);
    let near_pose_2 = Mat4::from_translation(Vec3::Y * 0.4);
    scene
        .set_instance_deformation(&queue, near.id, &[near_pose_2], &[])
        .unwrap();
    scene
        .set_instance_deformation(&queue, target.id, &[pose_b], &[])
        .unwrap();
    target.joint = Some(pose_b);
    // Near is now deferred on `near_pose_1` while target adopted `pose_b`.
    let caught_up = run_and_check(&mut scene, &[near_expected, target]);
    assert_eq!(caught_up.deformed_blas_builds, 1);
}

// Plausible defect: a distant changing character still triggers a BLAS or TLAS
// rebuild on its deferred cadence frame instead of reusing the committed TLAS.
#[test]
fn deferred_pose_reuses_the_submitted_tlas() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let form = RayQueryForm::of_backend(device.adapter_info().backend);
    let query = Query::with_path(&device, Some(form));
    let mut deform = Deform::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let square = || asset(vec![solid(Vec3::ZERO, 1., Vec3::Z, 0)], vec![opaque()]);
    let mut distant = place(
        gpu,
        &mut scene,
        square(),
        Mat4::IDENTITY,
        Mobility::Moving,
        Some(Mat4::IDENTITY),
    );
    // Eye at z = 60 (> 16 * diagonal of 2x2 quad = ~45.25).
    let eye = Vec3::new(0., 0., 60.);
    let rays = [
        [0.125, 0., 5., 0., 0., 0., -1., 10.],
        [2.125, 0., 5., 0., 0., 0., -1., 10.],
    ];
    let batches = [(Function::Nearest, AS_RASTER)].map(|(function, sides)| Batch {
        function,
        sides,
        receiver: [0; 2],
        rays: &rays,
    });
    let mut run = |scene: &mut Scene, expected: &[Placed]| {
        let before = crate::counters::snapshot();
        let hits = frame(gpu, scene, (&query, &mut deform, form), eye, &batches);
        let geometry = triangles(expected, 0);
        assert_eq!(
            check(
                (&geometry, form),
                (Function::Nearest, AS_RASTER, None),
                &rays,
                &hits[0]
            ),
            rays.len()
        );
        crate::counters::snapshot().since(&before)
    };

    // Frame 0: initial build.
    let init = run(&mut scene, &[distant.clone()]);
    assert_eq!((init.deformed_blas_builds, init.tlas_builds), (1, 1));

    // Frame 1: pose changes while distant -> deferred; both BLAS and TLAS are reused.
    let shifted = Mat4::from_translation(Vec3::X * 2.);
    scene
        .set_instance_deformation(&queue, distant.id, &[shifted], &[])
        .unwrap();
    let deferred = run(&mut scene, &[distant.clone()]);
    assert_eq!(
        (deferred.deformed_blas_builds, deferred.tlas_builds),
        (0, 0)
    );

    // Frame 2: even with no further pose edit, the distant character adopts `shifted`.
    distant.joint = Some(shifted);
    let adopted = run(&mut scene, &[distant]);
    assert_eq!((adopted.deformed_blas_builds, adopted.tlas_builds), (1, 1));
}

// Plausible defect: abandoning an encoded deformed BLAS update or skipping
// hardware tracing advances the scheduling clock or drops the pending update
// so rays stay stuck on the old pose.
#[test]
fn abandoned_deformed_updates_retry_without_advancing_age() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let form = RayQueryForm::of_backend(device.adapter_info().backend);
    let query = Query::with_path(&device, Some(form));
    let mut deform = Deform::new(&device);
    let mut scene = Scene::new(&device, &queue);
    let square = || asset(vec![solid(Vec3::ZERO, 1., Vec3::Z, 0)], vec![opaque()]);
    let mut character = place(
        gpu,
        &mut scene,
        square(),
        Mat4::IDENTITY,
        Mobility::Moving,
        Some(Mat4::IDENTITY),
    );
    // Use a distant eye (> 16 diagonals) so an accidental clock advance on
    // abandon or skip would bypass the 2-frame cadence on the next real frame.
    let eye = Vec3::new(0., 0., 60.);
    let rays = [
        [0.125, 0., 5., 0., 0., 0., -1., 10.],
        [2.125, 0., 5., 0., 0., 0., -1., 10.],
    ];
    let batches = [(Function::Nearest, AS_RASTER)].map(|(function, sides)| Batch {
        function,
        sides,
        receiver: [0; 2],
        rays: &rays,
    });
    let init_hits = frame(gpu, &mut scene, (&query, &mut deform, form), eye, &batches);
    assert_eq!(
        check(
            (&triangles(&[character.clone()], 0), form),
            (Function::Nearest, AS_RASTER, None),
            &rays,
            &init_hits[0],
        ),
        rays.len()
    );

    // Advance one submitted reuse-only frame so the distant character's clock
    // passes the 2-frame cadence and its next pose change encodes a real build.
    let reuse_before = crate::counters::snapshot();
    let _ = frame(gpu, &mut scene, (&query, &mut deform, form), eye, &batches);
    let reuse = crate::counters::snapshot().since(&reuse_before);
    assert_eq!((reuse.deformed_blas_builds, reuse.tlas_builds), (0, 0));

    let shifted = Mat4::from_translation(Vec3::X * 2.);
    scene
        .set_instance_deformation(&queue, character.id, &[shifted], &[])
        .unwrap();

    // Prepare + encode a real BLAS/TLAS build without submitting or finishing (abandoned).
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let abandoned_before = crate::counters::snapshot();
    scene.begin_frame(&device, &queue);
    scene.prepare_acceleration_structures(&device, &queue, eye, form);
    scene.update_rays(&queue, 0, true);
    let mut dropped_encoder = device.create_command_encoder(&Default::default());
    deform.dispatch(
        (&device, &crate::view::compile::Compiler::new(&device)),
        &queue,
        &mut dropped_encoder,
        &scene,
        None,
    );
    scene.encode_acceleration_structures(&mut dropped_encoder);
    let encoded_abandoned = crate::counters::snapshot().since(&abandoned_before);
    assert_eq!(
        (
            encoded_abandoned.deformed_blas_builds,
            encoded_abandoned.tlas_builds
        ),
        (1, 1)
    );
    drop(dropped_encoder);

    // Finish an untraced (skipped) frame (with raster deform submitted, as
    // Renderer::render always runs deform): must neither commit the abandoned
    // BLAS build nor advance the scheduling clock.
    let attempt = scene.begin_frame(&device, &queue);
    scene.skip_acceleration_structures();
    let mut skip_encoder = device.create_command_encoder(&Default::default());
    deform.dispatch(
        (&device, &crate::view::compile::Compiler::new(&device)),
        &queue,
        &mut skip_encoder,
        &scene,
        None,
    );
    queue.submit([skip_encoder.finish()]);
    assert!(scene.finish_frame(attempt));

    // Real submitted traced frame: retries and commits `shifted` cleanly.
    character.joint = Some(shifted);
    let before = crate::counters::snapshot();
    let retry_hits = frame(gpu, &mut scene, (&query, &mut deform, form), eye, &batches);
    let counts = crate::counters::snapshot().since(&before);
    assert_eq!((counts.deformed_blas_builds, counts.tlas_builds), (1, 1));
    assert_eq!(
        check(
            (&triangles(&[character.clone()], 0), form),
            (Function::Nearest, AS_RASTER, None),
            &rays,
            &retry_hits[0],
        ),
        rays.len()
    );

    // Mutate again on the very next frame (within distant cadence), finish a
    // skipped untraced frame, and verify the clock did NOT advance: the first
    // traced frame still defers `(0, 0)` and the second adopts `shifted_2` `(1, 1)`.
    let shifted_2 = Mat4::from_translation(Vec3::ZERO);
    scene
        .set_instance_deformation(&queue, character.id, &[shifted_2], &[])
        .unwrap();
    let attempt = scene.begin_frame(&device, &queue);
    scene.skip_acceleration_structures();
    let mut skip_encoder = device.create_command_encoder(&Default::default());
    deform.dispatch(
        (&device, &crate::view::compile::Compiler::new(&device)),
        &queue,
        &mut skip_encoder,
        &scene,
        None,
    );
    queue.submit([skip_encoder.finish()]);
    assert!(scene.finish_frame(attempt));

    let before = crate::counters::snapshot();
    let deferred_hits = frame(gpu, &mut scene, (&query, &mut deform, form), eye, &batches);
    let deferred = crate::counters::snapshot().since(&before);
    assert_eq!(
        (deferred.deformed_blas_builds, deferred.tlas_builds),
        (0, 0)
    );
    assert_eq!(
        check(
            (&triangles(&[character.clone()], 0), form),
            (Function::Nearest, AS_RASTER, None),
            &rays,
            &deferred_hits[0],
        ),
        rays.len()
    );

    character.joint = Some(shifted_2);
    let before = crate::counters::snapshot();
    let adopted_hits = frame(gpu, &mut scene, (&query, &mut deform, form), eye, &batches);
    let adopted = crate::counters::snapshot().since(&before);
    assert_eq!((adopted.deformed_blas_builds, adopted.tlas_builds), (1, 1));
    assert_eq!(
        check(
            (&triangles(&[character], 0), form),
            (Function::Nearest, AS_RASTER, None),
            &rays,
            &adopted_hits[0],
        ),
        rays.len()
    );
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let err = pollster::block_on(validation.pop());
    assert!(err.is_none(), "{err:?}");
}

// A masked cube exercises the portable fallback on baseline and the BLAS
// on candidates. The wedge's near face lies at z = 0.5 + x/2. Rays from
// z = 3 through the vacated silhouette must miss even after an in-place edit.
#[test]
fn displaced_rays_hit_the_sloping_face_at_its_analytic_distance() {
    let Some((device, queue)) = test_support::ray_tracing_device(|l| l) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, id) = test_support::add_static(
        &device,
        &queue,
        &mut scene,
        test_support::masked(test_support::cube(), 0.5),
    );
    let poses = test_support::ray_cube(&device, &queue, &mut scene, id);
    let mut deform = Deform::new(&device);
    for form in forms(&device) {
        let query = Query::with_path(&device, Some(form));
        for (at, pose) in poses.iter().enumerate() {
            let positions = pose.iter().map(|&[x, y, z]| [x, y, z + x * 0.5]).collect();
            scene
                .set_instance_ray_positions(id, Some(positions))
                .unwrap();
            let rays: Vec<_> = (0..128)
                .map(|i| {
                    let x = (i % 64) as f32 / 80. - 0.39;
                    let y = if i < 64 { at as f32 + 1.125 } else { 0. };
                    [x, y, 3., 0., 0., 0., -1., 6.]
                })
                .collect();
            let hits = frame(
                (&device, &queue),
                &mut scene,
                (&query, &mut deform, form),
                Vec3::Z * 3.,
                &[Batch {
                    function: Function::Nearest,
                    sides: AS_RASTER,
                    receiver: [0; 2],
                    rays: &rays,
                }],
            );
            let mut error = 0f32;
            for (ray, hit) in rays.iter().zip(&hits[0]) {
                // The cube maps both Z faces left to right. Its left half is a cutout.
                if ray[1] == 0. || ray[0] < 0. {
                    assert_eq!(hit[0], 0);
                    continue;
                }
                assert_ne!(hit[0], 0, "{form:?} {ray:?}");
                let distance = f32::from_bits(hit[4]);
                assert!(distance.is_finite());
                error = error.max((distance - (2.5 - ray[0] / 2.)).abs());
            }
            eprintln!("{form:?} max distance error {error} m");
            assert!(error < 1e-5);
        }
    }
}

// Only the nearer cube fits. Both must follow the edit even as the camera
// swaps their coverage, with exactly one build of each kind.
#[test]
fn displaced_rays_build_only_the_admitted_blas() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| wgpu::Limits {
        max_tlas_instance_count: 1,
        ..limits
    }) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (ids, a) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let poses = test_support::ray_cube(&device, &queue, &mut scene, a);
    let b = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::X * 4.),
                ..InstanceState::new(ids.model)
            },
            Mobility::Static,
        )
        .unwrap();
    let mut deform = Deform::new(&device);
    let form = RayQueryForm::Baseline;
    let query = Query::with_path(&device, Some(form));
    // Freeze the instance binding at the first frame's high water. Its
    // only private tree must transfer from B to A before A can be traced.
    for (at, positions) in poses.into_iter().enumerate() {
        if at == 1 {
            scene.rays.limit_bvh_to_current_use(true);
        }
        for id in [a, b] {
            scene
                .set_instance_ray_positions(id, Some(positions.clone()))
                .unwrap();
        }
        let rays = [0.1, 4.1].map(|x| [x, 1.2 + at as f32, 3., 0., 0., 0., -1., 6.]);
        let before = crate::counters::snapshot();
        let hits = frame(
            (&device, &queue),
            &mut scene,
            (&query, &mut deform, form),
            Vec3::new(4. * at as f32, 1., 3.),
            &[Batch {
                function: Function::Nearest,
                sides: AS_RASTER,
                receiver: [0; 2],
                rays: &rays,
            }],
        );
        let cost = crate::counters::snapshot().since(&before);
        for (hit, expected) in hits[0].iter().zip([a, b]) {
            assert_ne!(hit[0], 0);
            assert_eq!(hit[1] as usize, expected.index());
        }
        assert_eq!(cost.deformed_blas_builds, 1);
        assert_eq!(cost.step(crate::counters::BuildStep::RayBvh).calls, 1);
    }
}

// Vertical motion moves the cutout cube clear of the original ray. The
// right-hand ray through the new silhouette sees opaque coverage, the
// left-hand ray sees the cutout. Neither blocks the sun without permission.
fn blend_displacement(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    form: Option<RayQueryForm>,
    casts: bool,
) {
    let mut scene = Scene::new(device, queue);
    let mut cube = test_support::masked(test_support::cube(), 0.5);
    cube.materials[0].alpha = blended().alpha;
    cube.materials[0].casts_directional_shadow = casts;
    let (ids, id) = test_support::add_static(device, queue, &mut scene, cube);
    let m = ids.materials[0];
    let mut values = scene.material(m).unwrap();
    values.ray_alpha_cutoff = Some(0.5);
    scene.set_material(queue, m, values).unwrap();
    test_support::ray_producers(device, queue, &mut scene, id);
    let rays = [
        [0.2, 0.4, 3., 0., 0., 0., -1., 6.],
        [-0.2, 0.4, 3., 0., 0., 0., -1., 6.],
        [0.2, -0.4, 3., 0., 0., 0., -1., 6.],
    ];
    let mut deform = Deform::new(device);
    let query = Query::with_path(device, form);
    let batches = [AS_RASTER, BOTH, DIRECTIONAL_BOTH].map(|sides| Batch {
        function: Function::Nearest,
        sides,
        receiver: [0; 2],
        rays: &rays,
    });
    for shift in [0.3f32, -0.3] {
        scene
            .set_shader_parameters(queue, m, bytemuck::bytes_of(&[shift, 0., 0., 0.]))
            .unwrap();
        let hit = trace_frame(
            (device, queue),
            &mut scene,
            (&query, &mut deform, form),
            Vec3::Z * 3.,
            &batches,
        );
        for (index, batch) in hit.iter().enumerate() {
            let blocked = index < 2 || casts;
            let actual: Vec<_> = batch.iter().map(|h| h[0] != 0).collect();
            assert_eq!(
                actual,
                [blocked && shift > 0., false, blocked && shift < 0.],
                "{form:?} {index} {shift}"
            );
        }
    }
    // Both overrides fade the instance, but only the lower alpha
    // punches through the otherwise solid half of the ray mask.
    for (alpha, covered) in [(0.49, false), (0.51, true)] {
        scene
            .set_instance_material_override(
                queue,
                id,
                Some(crate::MaterialOverride {
                    alpha,
                    ..Default::default()
                }),
            )
            .unwrap();
        let hits = trace_frame(
            (device, queue),
            &mut scene,
            (&query, &mut deform, form),
            Vec3::Z * 3.,
            &batches,
        );
        for (index, batch) in hits.iter().enumerate() {
            assert_eq!(
                batch[2][0] != 0,
                covered && (index < 2 || casts),
                "{form:?} {alpha} {index}"
            );
            assert_eq!(batch[1][0], 0);
        }
    }
    scene
        .set_instance_material_override(queue, id, None)
        .unwrap();
    // Removing the material shader restores both rest positions. There
    // must be neither a ghost shifted cube nor a hole in ray coverage.
    scene.set_material(queue, m, values).unwrap();
    let rest = trace_frame(
        (device, queue),
        &mut scene,
        (&query, &mut deform, form),
        Vec3::Z * 3.,
        &batches,
    );
    assert_ne!(rest[0][0][0], 0);
    assert_ne!(rest[0][2][0], 0);
}

#[test]
fn displaced_blend_portable_directional_coverage() {
    if let Some((device, queue)) = test_support::device() {
        for casts in [false, true] {
            blend_displacement(&device, &queue, None, casts);
        }
    }
}
#[test]
fn displaced_blend_hardware_directional_coverage() {
    if let Some((device, queue)) = test_support::ray_tracing_device(|l| l) {
        for form in forms(&device) {
            for casts in [false, true] {
                blend_displacement(&device, &queue, Some(form), casts);
            }
        }
    }
}

// Use an opaque cube so even Baseline must intersect the displaced BLAS.
// At t=0 the shader only translates Y by its parameter. A ray at y=0.7
// reaches only the translated cube, y=-0.4 reaches only the rest cube.
fn displaced_inputs(device: &wgpu::Device, queue: &wgpu::Queue, form: Option<RayQueryForm>) {
    let mut scene = Scene::new(device, queue);
    let (ids, id) = test_support::add_static(device, queue, &mut scene, test_support::cube());
    let material = ids.materials[0];
    let plain = scene.material(material).unwrap();
    test_support::ray_producers(device, queue, &mut scene, id);
    let shaded = scene.material(material).unwrap();
    let mut deform = Deform::new(device);
    let query = Query::with_path(device, form);
    let rays = [-0.4, 0.7, 0.].map(|y| [0.2, y, 3., 0., 0., 0., -1., 6.]);
    let mut trace = |scene: &mut Scene| {
        let hits = trace_frame(
            (device, queue),
            scene,
            (&query, &mut deform, form),
            Vec3::Z * 3.,
            &[Batch {
                function: Function::Nearest,
                sides: AS_RASTER,
                receiver: [0; 2],
                rays: &rays,
            }],
        );
        if form.is_some() {
            assert!(scene.acceleration_structures().unwrap().holds(id.index()));
        }
        let hit = &hits[0];
        assert_ne!(hit[2][0], 0);
        assert!((f32::from_bits(hit[2][4]) - 2.5).abs() < 1e-5);
        [hit[0][0] != 0, hit[1][0] != 0]
    };
    let lift = |scene: &mut Scene, dy: f32| {
        scene
            .set_shader_parameters(queue, material, bytemuck::bytes_of(&[dy, 0., 0., 0.]))
            .unwrap();
    };
    lift(&mut scene, 0.3);
    assert_eq!(trace(&mut scene), [false, true], "{form:?}");
    // No intervening frame, clock change or explicit parameter write.
    scene.set_material(queue, material, plain).unwrap();
    scene.set_material(queue, material, shaded).unwrap();
    assert_eq!(trace(&mut scene), [true, false], "reset {form:?}");
    for invalid in [f32::NAN, f32::INFINITY, 0.6, -0.6] {
        lift(&mut scene, invalid);
        assert_eq!(trace(&mut scene), [true, false], "{invalid} {form:?}");
    }
}

#[test]
fn displaced_shader_reset_and_invalid_outputs_portable() {
    if let Some((device, queue)) = test_support::device() {
        displaced_inputs(&device, &queue, None);
    }
}

#[test]
fn displaced_shader_reset_and_invalid_outputs_hardware() {
    if let Some((device, queue)) = test_support::ray_tracing_device(|l| l) {
        for form in forms(&device) {
            displaced_inputs(&device, &queue, Some(form));
        }
    }
}

// Each column has an ordinary mover in front. Behind it are the casting
// and non-casting halves of one structure, a static wall, a wholly
// non-casting structure, then empty sky.
fn ddgi_columns(sides: u32, expected: [f32; 5]) {
    let run = |device: &wgpu::Device, queue: &wgpu::Queue, form| {
        let gpu = (device, queue);
        let mut scene = Scene::new(device, queue);
        let panel = |x, z, material| solid(Vec3::new(x, 0., z), 0.9, Vec3::Z, material);
        let foreground = place(
            gpu,
            &mut scene,
            asset(
                vec![solid(Vec3::new(2., 0., 3.), 5., Vec3::Z, 0)],
                vec![opaque()],
            ),
            Mat4::IDENTITY,
            Mobility::Moving,
            None,
        );
        // More than one leaf of overlapping foreground instances forces
        // a branch on every ray, even with a one-entry TLAS.
        for i in 1..=super::bvh::LEAF_PRIMITIVES {
            scene
                .add_instance(
                    device,
                    queue,
                    InstanceState {
                        pose: Mat4::from_translation(Vec3::NEG_Z * (i as f32 * 0.1)),
                        ..InstanceState::new(foreground.model)
                    },
                    Mobility::Moving,
                )
                .unwrap();
        }
        let mixed = place(
            gpu,
            &mut scene,
            asset(
                vec![panel(0., 2., 0), panel(1., 2., 1)],
                vec![opaque(), uncast(false)],
            ),
            Mat4::IDENTITY,
            Mobility::MovingStructure,
            None,
        );
        place(
            gpu,
            &mut scene,
            asset(vec![panel(2., 1., 0)], vec![opaque()]),
            Mat4::IDENTITY,
            Mobility::Static,
            None,
        );
        let noncaster = place(
            gpu,
            &mut scene,
            asset(vec![panel(3., 2., 0)], vec![uncast(false)]),
            Mat4::IDENTITY,
            Mobility::MovingStructure,
            None,
        );
        let rays = [0., 1., 2., 3., 4.].map(|x| [x, 0.1, 4., 0., 0., 0., -1., 6.]);
        let batches = [
            Function::Nearest,
            Function::MovingNearest,
            Function::Ddgi,
            Function::DdgiOverflow,
        ]
        .map(|function| Batch {
            function,
            sides,
            receiver: [0; 2],
            rays: &rays,
        });
        let hits = trace_frame(
            gpu,
            &mut scene,
            (
                &Query::with_path(device, form),
                &mut Deform::new(device),
                form,
            ),
            Vec3::new(0.5, 0., 2.),
            if form.is_none() {
                &batches
            } else {
                &batches[..3]
            },
        );
        if let Some(acceleration) = scene.acceleration_structures() {
            assert!(acceleration.holds(mixed.id.index()));
            assert_eq!(
                acceleration.holds(noncaster.id.index()),
                device.limits().max_tlas_instance_count > 1
            );
        }
        for (batch, distances) in hits.iter().zip([[1.; 5], [1.; 5], expected, expected]) {
            for (hit, distance) in batch.iter().zip(distances) {
                if distance == 0. {
                    assert_eq!(hit[0], 0, "{form:?} {hit:?}");
                } else {
                    assert!(
                        hit[0] != 0 && (f32::from_bits(hit[4]) - distance).abs() < 1e-4,
                        "{form:?} {hit:?}, expected {distance}"
                    );
                }
            }
        }
    };
    if let Some((device, queue)) = test_support::device() {
        run(&device, &queue, None);
    }
    for limited in [false, true] {
        if let Some((device, queue)) = test_support::ray_tracing_device(|mut limits| {
            if limited {
                limits.max_tlas_instance_count = 1;
            }
            limits
        }) {
            for form in forms(&device) {
                run(&device, &queue, Some(form));
            }
        }
    }
}

#[test]
fn ddgi_rays_skip_ordinary_movers_but_other_rays_hit_them() {
    ddgi_columns(BOTH, [2., 2., 3., 2., 0.]);
}

#[test]
fn ddgi_directional_visibility_respects_structure_and_material() {
    ddgi_columns(DIRECTIONAL_BOTH, [2., 0., 3., 0., 0.]);
}
