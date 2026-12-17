//! Ray-only displacement reuses the model's index addresses (including
//! receiver identity), material, and packed shading attributes. In contrast
//! to skinning there is no GPU pose to read back. The submitted CPU positions
//! feed the packed block and, only for portable coverage, its inline leaves.
use super::bvh::DisplacedBuild;
use super::model::{MESH_WORDS, MeshRecord};
use super::{SceneRays, VERTEX_WORDS};
use crate::Mobility;
use crate::content::identity::{Identity, InstanceId};
use crate::scene::instances::Instance;
use crate::scene::models::Model;
use crate::scene::ray_class::RayClass;
use crate::scene::slots::Slots;
use crate::scene::static_edits::posed_bounds;
use crate::scene::{Scene, SceneError, next_generation};
use crate::shading::packed_vertex::PackedVertex;
use glam::Vec3;
use std::ops::Range;
use std::sync::Arc;

/// Selection at the last Prepare, or Inactive until a new request runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayDisplacement {
    /// No positions registered. Rays use the ordinary model.
    Rest,
    /// Waiting for a tracing view in reach with the material enabled.
    Inactive,
    /// Scene rays use the supplied positions.
    Active,
    /// No room for the requested geometry. Rays use the ordinary model.
    DeviceLimit,
}

pub(crate) struct Template {
    record: MeshRecord,
    vertices: Vec<PackedVertex>,
    indices: Vec<u32>,
}

impl Template {
    pub fn new(words: &[u32], indices: &[u32], count: u32, first: u32) -> Self {
        let vertices = &words[first as usize..][..(count * VERTEX_WORDS) as usize];
        Self {
            record: bytemuck::pod_read_unaligned(bytemuck::cast_slice(&words[..MESH_WORDS])),
            vertices: bytemuck::cast_slice(vertices).to_vec(),
            indices: indices.to_vec(),
        }
    }
}

// Receiver-plane lookup infers the mesh count from the start of the
// section table. Leave padding *before* the mesh record for BLAS alignment.
const PREFIX: u32 = (MESH_WORDS as u32).next_multiple_of(VERTEX_WORDS);

pub(crate) struct Positions {
    positions: Arc<[[f32; 3]]>,
    pub revision: u64,
    bounds: [Vec3; 2],
    selection: RayDisplacement,
    previous: RayDisplacement,
    geometry: Range<u32>,
    bvh: Range<u32>,
    root: u32,
    dirty: bool,
    upload_limited: bool,
}

impl Positions {
    pub fn vertices(&self) -> u32 {
        self.geometry.start + PREFIX
    }

    pub fn resident(&self) -> bool {
        !self.geometry.is_empty()
    }

    fn free_tree(&mut self, rays: &mut SceneRays) {
        rays.free_bvh(std::mem::take(&mut self.bvh));
        self.root = 0;
    }

    fn free(&mut self, rays: &mut SceneRays) {
        rays.free(std::mem::take(&mut self.geometry));
        self.free_tree(rays);
        self.dirty = true;
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        template: &mut Template,
    ) -> Result<(), SceneError> {
        if self.geometry.is_empty() {
            let len = PREFIX as usize + template.vertices.len() * VERTEX_WORDS as usize;
            self.geometry = rays.allocate_aligned(device, queue, len, VERTEX_WORDS)?;
            let record = MeshRecord {
                vertices: self.vertices(),
                sections: self.vertices(),
                section_count: 0,
                ..template.record
            };
            rays.write(
                queue,
                self.vertices() - MESH_WORDS as u32,
                bytemuck::cast_slice(&[record]),
            );
        }
        if self.dirty {
            for (vertex, &position) in template.vertices.iter_mut().zip(self.positions.iter()) {
                vertex.position = position;
            }
            rays.write(
                queue,
                self.vertices(),
                bytemuck::cast_slice(&template.vertices),
            );
            self.dirty = false;
            self.root = 0;
        }
        Ok(())
    }

    fn portable(&mut self, queue: &wgpu::Queue, rays: &mut SceneRays, template: &Template) {
        if self.root == 0 {
            let build = rays.displacement_scratch.get_or_insert_with(Box::default);
            self.root = crate::counters::step(crate::counters::BuildStep::RayBvh, || {
                build.build(&self.positions, &template.indices, self.bvh.start)
            });
            rays.instances
                .as_ref()
                .unwrap()
                .write(queue, self.bvh.start, &build.words);
        }
    }
}

impl Instance {
    pub fn ray_edit_bounds(&self, bounds: [Vec3; 2]) -> [Vec3; 2] {
        self.displaced.as_ref().map_or(bounds, |p| {
            [bounds[0].min(p.bounds[0]), bounds[1].max(p.bounds[1])]
        })
    }

    pub fn ray_inactive(&self) -> bool {
        self.displaced
            .as_ref()
            .is_some_and(|p| p.selection == RayDisplacement::Inactive)
    }

    pub fn displaced(&self) -> Option<&Positions> {
        self.displaced
            .as_deref()
            .filter(|p| p.selection == RayDisplacement::Active)
    }

    pub fn ray_bounds(&self, model: &Model) -> [Vec3; 2] {
        self.displaced()
            .map_or_else(|| self.bounds(model), |p| p.bounds)
    }
}

// IDs in Instances::displaced always name a live registration.
fn registered(slots: &mut Slots<InstanceId, Instance>, id: InstanceId) -> &mut Positions {
    slots.get_mut(id).unwrap().displaced.as_deref_mut().unwrap()
}

impl Scene {
    /// Replace one rigid mesh's ray positions in model space, in vertex
    /// order. Share the array across instances or alternate two arrays for
    /// animation. None restores the ordinary mesh. Raster displacement and
    /// its conservative shader bound remain the game's responsibility.
    pub fn set_instance_ray_positions(
        &mut self,
        id: InstanceId,
        positions: Option<Arc<[[f32; 3]]>>,
    ) -> Result<(), SceneError> {
        let instance = self.instances.get(id)?;
        let Some(positions) = positions else {
            self.clear_ray_positions(id);
            return Ok(());
        };
        let model = self.models.get(instance.state.model)?;
        if model.ray_class == RayClass::None
            || model
                .ray_template
                .as_ref()
                .is_none_or(|t| t.vertices.len() != positions.len())
        {
            return Err(SceneError::InvalidRayDisplacement);
        }
        if let Some(prev) = &instance.displaced
            && (Arc::ptr_eq(&prev.positions, &positions) || prev.positions == positions)
        {
            return Ok(());
        }
        let mut bounds = [Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)];
        for &position in positions.iter() {
            let p = Vec3::from_array(position);
            if !p.is_finite() {
                return Err(SceneError::NonFiniteGeometry);
            }
            bounds = [bounds[0].min(p), bounds[1].max(p)];
        }
        let before = instance
            .displaced
            .as_ref()
            .map_or(model.bounds, |p| p.bounds);
        let pose = instance.state.pose;
        if instance.state.capture_visible {
            self.gi_edits
                .mover(posed_bounds(before, pose), posed_bounds(bounds, pose));
        }
        if instance.mobility == Mobility::Static
            && before != bounds
            && instance.displaced().is_some()
            && !self
                .acceleration
                .as_ref()
                .is_some_and(|a| a.holds(id.index()))
        {
            self.ray_instances.rebuild_statics();
        }
        let instance = self.instances.slots.get_mut(id).unwrap();
        if let Some(p) = &mut instance.displaced {
            p.positions = positions;
            p.bounds = bounds;
            p.revision = next_generation();
            if p.selection == RayDisplacement::DeviceLimit {
                p.selection = RayDisplacement::Inactive;
            }
            p.dirty = true;
        } else {
            self.instances.displaced.push(id);
            instance.displaced = Some(Box::new(Positions {
                positions,
                bounds,
                revision: next_generation(),
                dirty: true,
                upload_limited: false,
                geometry: 0..0,
                bvh: 0..0,
                root: 0,
                selection: RayDisplacement::Inactive,
                previous: RayDisplacement::Inactive,
            }));
        }
        Ok(())
    }

    pub(crate) fn clear_ray_positions(&mut self, id: InstanceId) {
        let instance = self.instances.slots.get_mut(id).unwrap();
        let Some(mut p) = instance.displaced.take() else {
            return;
        };
        p.free(&mut self.rays);
        self.instances.displaced.retain(|&other| other != id);
        if self.instances.displaced.is_empty() {
            self.rays.displacement_scratch = None;
        }
        let model = self.models.get(instance.state.model).unwrap();
        let pose = instance.state.pose;
        self.ray_instances.set(id.index(), model.ray, pose);
        if instance.mobility == Mobility::Static
            && !self
                .acceleration
                .as_ref()
                .is_some_and(|a| a.holds(id.index()))
        {
            self.ray_instances.rebuild_statics();
        }
        if instance.state.capture_visible {
            self.gi_edits.mover(
                posed_bounds(p.bounds, pose),
                posed_bounds(model.bounds, pose),
            );
        }
    }

    /// Whether the last Prepare used the requested geometry or fell back.
    pub fn ray_displacement(&self, id: InstanceId) -> Result<RayDisplacement, SceneError> {
        Ok(self
            .instances
            .get(id)?
            .displaced
            .as_ref()
            .map_or(RayDisplacement::Rest, |p| {
                if p.dirty && p.selection != RayDisplacement::DeviceLimit {
                    RayDisplacement::Inactive
                } else {
                    p.selection
                }
            }))
    }

    pub(crate) fn prepare_displacements(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mask: u32,
        traced: bool,
        reaches: impl Fn([Vec3; 2], bool) -> bool,
    ) {
        if self.instances.displaced.is_empty() || (!traced && !self.instances.displacement_live) {
            return;
        }
        self.instances.displacement_live = traced;
        // Classify the whole set before allocating. An idle view can reuse
        // both caches, but a disabled surface returns its ranges immediately.
        for &id in &self.instances.displaced {
            let instance = self.instances.slots.get_mut(id).unwrap();
            let model = self.models.get(instance.state.model).unwrap();
            let material = self.materials.get(model.meshes[0].material).unwrap();
            let eligible = traced
                && instance.state.capture_visible
                && material.enabled(Some(mask))
                && !instance.draws_blended(&material.values);
            let bounds = instance.ray_edit_bounds(model.bounds);
            let p = instance.displaced.as_mut().unwrap();
            p.previous = p.selection;
            p.upload_limited = false;
            p.selection = if eligible
                && reaches(
                    posed_bounds(bounds, instance.state.pose),
                    model.ray_directional_caster,
                ) {
                RayDisplacement::Active
            } else {
                if !eligible {
                    p.free(&mut self.rays);
                }
                RayDisplacement::Inactive
            };
        }
        let mut idle = self.instances.displaced.iter();
        for &id in &self.instances.displaced {
            loop {
                let instance = self.instances.slots.get_mut(id).unwrap();
                let p = instance.displaced.as_mut().unwrap();
                if p.selection != RayDisplacement::Active {
                    break;
                }
                let model = self.models.get_mut(instance.state.model).unwrap();
                if p.upload(
                    device,
                    queue,
                    &mut self.rays,
                    model.ray_template.as_mut().unwrap(),
                )
                .is_ok()
                {
                    break;
                }
                let Some(&evict) = idle.find(|&&other| {
                    let other = registered(&mut self.instances.slots, other);
                    other.selection == RayDisplacement::Inactive && other.resident()
                }) else {
                    let p = registered(&mut self.instances.slots, id);
                    p.selection = RayDisplacement::DeviceLimit;
                    p.upload_limited = true;
                    break;
                };
                registered(&mut self.instances.slots, evict).free(&mut self.rays);
            }
        }
        if !traced {
            self.publish_displacements(false);
        }
        self.refresh_scene_group(device);
    }

    /// Re-evaluate reach after hardware acceleration falls back to portable.
    pub(crate) fn narrow_displacements(
        &mut self,
        portable_traces: bool,
        reaches: impl Fn([Vec3; 2], bool) -> bool,
    ) {
        if self.instances.displaced.is_empty() {
            return;
        }
        if !portable_traces {
            self.instances.displacement_live = false;
        }
        for &id in &self.instances.displaced {
            let instance = self.instances.slots.get_mut(id).unwrap();
            let model = self.models.get(instance.state.model).unwrap();
            let bounds = instance.ray_edit_bounds(model.bounds);
            let p = instance.displaced.as_mut().unwrap();
            if p.selection == RayDisplacement::Inactive {
                if !portable_traces {
                    p.free(&mut self.rays);
                }
                continue;
            }
            if !portable_traces
                || !reaches(
                    posed_bounds(bounds, instance.state.pose),
                    model.ray_directional_caster,
                )
            {
                if !portable_traces {
                    p.free(&mut self.rays);
                }
                p.selection = RayDisplacement::Inactive;
                p.upload_limited = false;
            }
        }
    }

    /// Reserve missing portable ranges before building any trees. Only
    /// under pressure reclaim idle trees, including newly promoted instances,
    /// regardless of their order in the registration list.
    pub(crate) fn finish_displacements(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hardware: bool,
    ) {
        if self.instances.displaced.is_empty() {
            return;
        }
        let acceleration = self.acceleration.as_ref().filter(|_| hardware);
        let held = |id: InstanceId| acceleration.is_some_and(|a| a.holds(id.index()));
        let needed = |instance: &Instance, id| {
            if held(id) || !instance.displaced().is_some_and(|p| p.bvh.is_empty()) {
                return 0;
            }
            let model = self.models.get(instance.state.model).unwrap();
            DisplacedBuild::capacity(&model.ray_template.as_ref().unwrap().indices)
        };
        let mut demand = self
            .instances
            .displaced
            .iter()
            .map(|&id| needed(self.instances.slots.get(id).unwrap(), id) as u64)
            .sum::<u64>();
        let mut idle = self.instances.displaced.iter();
        let mut evict = |slots: &mut Slots<InstanceId, Instance>, rays: &mut SceneRays| {
            for &id in idle.by_ref() {
                let p = registered(slots, id);
                if !p.bvh.is_empty() && (held(id) || p.selection != RayDisplacement::Active) {
                    let len = p.bvh.len();
                    p.free_tree(rays);
                    return Some(len as u64);
                }
            }
            None
        };
        // Reclaim the shortfall first, even if the owner of the reusable
        // range occurs after the instance being demoted.
        if demand > 0 {
            demand = demand.saturating_sub(self.rays.instances.as_ref().unwrap().available());
            while demand > 0 {
                let Some(len) = evict(&mut self.instances.slots, &mut self.rays) else {
                    break;
                };
                demand = demand.saturating_sub(len);
            }
        }
        let mut retry_source = false;
        for &id in &self.instances.displaced {
            let len = needed(self.instances.slots.get(id).unwrap(), id);
            if len == 0 {
                continue;
            }
            loop {
                if let Ok(range) = self.rays.allocate_bvh(device, queue, len) {
                    registered(&mut self.instances.slots, id).bvh = range;
                    break;
                }
                // Fragmentation or GPU allocation pressure may require more.
                if evict(&mut self.instances.slots, &mut self.rays).is_none() {
                    let p = registered(&mut self.instances.slots, id);
                    p.free(&mut self.rays);
                    p.selection = RayDisplacement::DeviceLimit;
                    retry_source = true;
                    break;
                }
            }
        }
        // Reconsider registrations blocked on source space once a failed BVH
        // reservation or portable fallback releases ranges.
        if retry_source
            || self.instances.displaced.iter().any(|&id| {
                let p = self
                    .instances
                    .slots
                    .get(id)
                    .unwrap()
                    .displaced
                    .as_ref()
                    .unwrap();
                p.selection == RayDisplacement::Inactive && p.resident()
            })
        {
            let mut idle_source = self.instances.displaced.iter();
            for &id in &self.instances.displaced {
                let instance = self.instances.slots.get_mut(id).unwrap();
                let p = instance.displaced.as_mut().unwrap();
                if !p.upload_limited {
                    continue;
                }
                p.upload_limited = false;
                let uploaded = loop {
                    let instance = self.instances.slots.get_mut(id).unwrap();
                    let p = instance.displaced.as_mut().unwrap();
                    let model = self.models.get_mut(instance.state.model).unwrap();
                    if p.upload(
                        device,
                        queue,
                        &mut self.rays,
                        model.ray_template.as_mut().unwrap(),
                    )
                    .is_ok()
                    {
                        break true;
                    }
                    let Some(&evicted) = idle_source.find(|&&other| {
                        let other = registered(&mut self.instances.slots, other);
                        other.selection == RayDisplacement::Inactive && other.resident()
                    }) else {
                        break false;
                    };
                    registered(&mut self.instances.slots, evicted).free(&mut self.rays);
                };
                if !uploaded {
                    continue;
                }
                if held(id) {
                    registered(&mut self.instances.slots, id).selection = RayDisplacement::Active;
                    continue;
                }
                let model = self
                    .models
                    .get(self.instances.slots.get(id).unwrap().state.model)
                    .unwrap();
                let len = DisplacedBuild::capacity(&model.ray_template.as_ref().unwrap().indices);
                let reserved = loop {
                    if let Ok(range) = self.rays.allocate_bvh(device, queue, len) {
                        let p = registered(&mut self.instances.slots, id);
                        p.bvh = range;
                        p.selection = RayDisplacement::Active;
                        break true;
                    }
                    if evict(&mut self.instances.slots, &mut self.rays).is_none() {
                        break false;
                    }
                };
                if !reserved {
                    let p = registered(&mut self.instances.slots, id);
                    p.free(&mut self.rays);
                    p.selection = RayDisplacement::DeviceLimit;
                }
            }
        }
        for &id in &self.instances.displaced {
            let instance = self.instances.slots.get_mut(id).unwrap();
            let p = instance.displaced.as_mut().unwrap();
            if p.selection == RayDisplacement::Active && !held(id) {
                let model = self.models.get(instance.state.model).unwrap();
                p.portable(queue, &mut self.rays, model.ray_template.as_ref().unwrap());
            }
        }
        self.publish_displacements(hardware);
        self.refresh_scene_group(device);
    }

    // Only final transitions count. Retrying a refused request every frame
    // must not keep a converged GI volume awake.
    fn publish_displacements(&mut self, hardware: bool) {
        for &id in &self.instances.displaced {
            let instance = self.instances.slots.get(id).unwrap();
            let p = instance.displaced.as_ref().unwrap();
            let model = self.models.get(instance.state.model).unwrap();
            let held = hardware && self.acceleration.as_ref().unwrap().holds(id.index());
            if p.selection == RayDisplacement::Active {
                self.ray_instances.set_geometry(
                    id.index(),
                    p.vertices() - MESH_WORDS as u32,
                    if held { 0 } else { p.root },
                );
            } else {
                self.ray_instances.set_geometry(
                    id.index(),
                    model.ray.mesh_word,
                    model.ray.bvh_root,
                );
            }
            if p.selection != p.previous {
                if instance.mobility == Mobility::Static && !held {
                    self.ray_instances.rebuild_statics();
                }
                if p.previous == RayDisplacement::Active || p.selection == RayDisplacement::Active {
                    self.gi_edits.record(
                        posed_bounds(instance.ray_edit_bounds(model.bounds), instance.state.pose),
                        true,
                    );
                }
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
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
            .set_instance_ray_positions(
                tri,
                Some(tri_verts.map(|[x, y, z]| [x, y, z + 0.1]).into()),
            )
            .unwrap();
        // 42 aligned source words fit the quad (42) or triangle (35), while
        // 12 BVH words fit only the triangle (12) and reject the quad (23).
        scene.rays.cap_displaced_storage(42, 12);
        scene.prepare_displacements(&device, &queue, !0, true, |_, _| true);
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
}
