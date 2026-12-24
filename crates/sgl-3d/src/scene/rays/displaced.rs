//! Ray-only displacement reuses the model's index addresses (including
//! receiver identity), material, and packed shading attributes. In contrast
//! to skinning, CPU positions or a material shader feed a private packed
//! block and, only for portable coverage, its inline leaves.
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
    /// No positions registered or the selected shader is absent. Rays use the ordinary model.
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

enum Source {
    Cpu(Arc<[[f32; 3]]>),
    Material {
        shader: crate::ShaderId,
        margin: f32,
        inputs: Option<Inputs>,
    },
}

#[derive(PartialEq)]
struct Inputs {
    time: f64,
    pose: glam::Mat4,
    data: [f32; 4],
    parameters: u64,
}

pub(crate) struct Positions {
    source: Source,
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
    pub fn gpu(&self) -> bool {
        matches!(self.source, Source::Material { .. })
    }

    fn capacity(&self, template: &Template) -> usize {
        DisplacedBuild::capacity(&template.indices)
            + if self.gpu() {
                template.indices.len() / 3
            } else {
                0
            }
    }

    pub fn leaf_table(&self, triangles: u32) -> u32 {
        if self.root == 0 {
            0
        } else {
            self.bvh.end - triangles
        }
    }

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
        template: &Template,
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
            if let Source::Cpu(positions) = &self.source {
                let scratch = rays.displacement_scratch.get_or_insert_with(Box::default);
                scratch.upload.clear();
                scratch.upload.extend(
                    template
                        .vertices
                        .iter()
                        .zip(positions.iter())
                        .map(|(v, &position)| PackedVertex { position, ..*v }),
                );
                rays.source.write(
                    queue,
                    self.vertices(),
                    bytemuck::cast_slice(&scratch.upload),
                );
            }
            self.dirty = false;
            self.root = 0;
        }
        Ok(())
    }

    fn portable(&mut self, queue: &wgpu::Queue, rays: &mut SceneRays, template: &Template) {
        if self.root == 0 {
            let build = rays.displacement_scratch.get_or_insert_with(Box::default);
            self.root =
                crate::counters::step(crate::counters::BuildStep::RayBvh, || match &self.source {
                    Source::Cpu(positions) => {
                        build.build(positions, &template.indices, self.bvh.start)
                    }
                    Source::Material { margin, .. } => build.build_positions(
                        |i| template.vertices[i].position,
                        &template.indices,
                        self.bvh.start,
                        *margin,
                    ),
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

mod registration;

impl Scene {
    pub(crate) fn prepare_displacements(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mask: u32,
        time: f64,
        traced: bool,
        reaches: impl Fn([Vec3; 2], bool, Mobility) -> bool,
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
            let p = instance.displaced.as_mut().unwrap();
            let mut valid = true;
            if let Source::Material {
                shader,
                margin,
                inputs,
            } = &mut p.source
            {
                valid = material
                    .values
                    .shader
                    .is_some_and(|s| s.shader == *shader && s.displacement_bound > 0.);
                if valid && *margin != material.displacement_bound() {
                    *margin = material.displacement_bound();
                    p.bounds = crate::scene::static_edits::grown(model.bounds, *margin);
                    *inputs = None;
                    p.root = 0;
                    self.ray_instances.rebuild_statics();
                }
            }
            let eligible = valid
                && traced
                && instance.state.capture_visible
                && material.enabled(Some(mask))
                && instance.ray_visible(&material.values);
            let bounds = instance.ray_edit_bounds(model.bounds);
            let p = instance.displaced.as_mut().unwrap();
            p.previous = p.selection;
            p.upload_limited = false;
            p.selection = if eligible
                && reaches(
                    posed_bounds(bounds, instance.state.pose),
                    model.ray_directional_caster,
                    instance.mobility,
                ) {
                if let Source::Material { shader, inputs, .. } = &mut p.source {
                    let current = Inputs {
                        time: if self.shaders.get(*shader).unwrap().vertex_reads_time {
                            time
                        } else {
                            0.
                        },
                        pose: instance.state.pose,
                        data: instance.shader_data,
                        parameters: material.parameters,
                    };
                    if inputs.as_ref() != Some(&current) || p.dirty {
                        *inputs = Some(current);
                        p.revision = next_generation();
                        if instance.mobility.contributes_to_gi()
                            && p.previous == RayDisplacement::Active
                        {
                            self.gi_edits
                                .record(posed_bounds(p.bounds, instance.state.pose));
                        }
                    }
                }
                RayDisplacement::Active
            } else {
                if !eligible {
                    p.free(&mut self.rays);
                }
                // A replaced shader no longer describes this surface. Keep
                // the ordinary model in ray coverage until re-registration.
                if valid {
                    RayDisplacement::Inactive
                } else {
                    RayDisplacement::Rest
                }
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
                let model = self.models.get(instance.state.model).unwrap();
                if p.upload(
                    device,
                    queue,
                    &mut self.rays,
                    model.ray_template.as_ref().unwrap(),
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
        reaches: impl Fn([Vec3; 2], bool, Mobility) -> bool,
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
            if matches!(
                p.selection,
                RayDisplacement::Inactive | RayDisplacement::Rest
            ) {
                if !portable_traces {
                    p.free(&mut self.rays);
                }
                continue;
            }
            if !portable_traces
                || !reaches(
                    posed_bounds(bounds, instance.state.pose),
                    model.ray_directional_caster,
                    instance.mobility,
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
            instance
                .displaced()
                .unwrap()
                .capacity(model.ray_template.as_ref().unwrap())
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
                    let model = self.models.get(instance.state.model).unwrap();
                    if p.upload(
                        device,
                        queue,
                        &mut self.rays,
                        model.ray_template.as_ref().unwrap(),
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
                let len = registered(&mut self.instances.slots, id)
                    .capacity(model.ray_template.as_ref().unwrap());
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
    // must not dirty unchanged structural bricks.
    pub(crate) fn publish_displacements(&mut self, hardware: bool) {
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
                if instance.mobility.contributes_to_gi()
                    && (p.previous == RayDisplacement::Active
                        || p.selection == RayDisplacement::Active)
                {
                    self.gi_edits.record(posed_bounds(
                        instance.ray_edit_bounds(model.bounds),
                        instance.state.pose,
                    ));
                }
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
