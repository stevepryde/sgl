use super::*;
use crate::content::asset::{Material, Vertex};
use crate::content::model::ModelMesh;
use crate::{InstanceState, PreparedModel, test_support};

fn displaced_mesh(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    vertices: &[[f32; 3]],
    indices: &[u32],
) -> InstanceId {
    let verts: Vec<_> = vertices
        .iter()
        .map(|&position| Vertex {
            position,
            normal: [0., 0., 1.],
            uv: [0., 0.],
            uv1: [0., 0.],
            color: [1.; 4],
            tangent: [0.; 4],
        })
        .collect();
    let mat = scene
        .add_materials(device, queue, &[Material::default()], &[])
        .unwrap()[0];
    let mesh = ModelMesh {
        vertices: verts,
        indices: indices.to_vec(),
        material: mat,
        deformation: Default::default(),
    };
    let prepared = PreparedModel::new(vec![mesh])
        .unwrap()
        .with_ray_displacement()
        .unwrap();
    let model = scene.add_model(device, queue, prepared).unwrap();
    scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .unwrap()
}

#[test]
fn failed_bvh_reservation_releases_source_for_later_registration() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let quad_verts = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    let tri_verts = [[2., -1., 0.], [3., -1., 0.], [2., 1., 0.]];
    let quad = displaced_mesh(
        &device,
        &queue,
        &mut scene,
        &quad_verts,
        &[0, 1, 2, 0, 2, 3],
    );
    let tri = displaced_mesh(&device, &queue, &mut scene, &tri_verts, &[0, 1, 2]);
    scene
        .set_instance_ray_positions(
            quad,
            Some(quad_verts.map(|[x, y, z]| [x, y, z + 0.1]).into()),
        )
        .unwrap();
    scene
        .set_instance_ray_positions(tri, Some(tri_verts.map(|[x, y, z]| [x, y, z + 0.1]).into()))
        .unwrap();
    // 42 aligned source words fit the quad (42) or triangle (35), while
    // 12 BVH words fit only the triangle (12) and reject the quad (23).
    scene.rays.cap_displaced_storage(42, 12);
    scene.prepare_displacements(&device, &queue, !0, 0., true, |_, _, _| true);
    scene.finish_displacements(&device, &queue, false);
    assert_eq!(
        scene.ray_displacement(quad).unwrap(),
        RayDisplacement::DeviceLimit
    );
    assert_eq!(
        scene.ray_displacement(tri).unwrap(),
        RayDisplacement::Active
    );
}
