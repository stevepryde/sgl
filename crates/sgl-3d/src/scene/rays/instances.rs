//! The ray source above the model BVHs: one entry per instance at its
//! identity's index, holding what its object record lacks (its model's ray
//! words and its inverse pose), and two instance BVHs, static and moving,
//! over the posed model bounds of the capture-visible instances of each kind
//! that do not deform, on a frame the hardware path traces those its TLAS
//! does not hold alone, whose leaves name entries. Two-level, as DXR and
//! Vulkan acceleration structures, Bevy's ray-traced scene and Wicked
//! Engine's hardware path are (Wald et al. 2003; Meister et al. 2021,
//! §5.3.3). Both reflection paths read a deforming receiver's entry.
//! Only hardware rays can hit it.
//!
//! Entries set since the last traced frame are uploaded together, as Bevy
//! 9d12036 uploads the instance slots that changed in one sparse update
//! (`bevy_solari/src/scene/binder/instances.rs`,
//! `bevy_render/src/render_resource/sparse_buffer_vec.rs`): one queue write
//! of each run of set entries from the CPU copy, a run spanning gaps of a
//! few unchanged entries, so moving instances among static ones cost a
//! write a cluster rather than one each, and no command encoder or
//! submission of their own (AR-14). The BVHs are
//! built on the CPU with the model BVHs' builder and node record (`bvh`),
//! each into a range beside the entries, kept until it outgrows it: the
//! moving one on every traced frame and the static one on the first traced
//! frame after a static edit or a change of the static instances it covers
//! (a model's ray class, a pending BLAS built, an instance left out, the
//! hardware path turned on or off). They are rebuilt rather than refitted, as Bevy
//! (`scene/binder/tlas.rs`) and Wicked Engine 2ff1d9e
//! (`wiRenderer.cpp`, `UpdateRaytracingAccelerationStructures`) rebuild
//! their TLAS every frame and NVIDIA's and AMD's ray-tracing guides advise.
//! Nothing else is uploaded for unchanged content.
use super::bvh::{self, Primitive};
use super::{RayModel, SceneRays};
use crate::content::instance::Mobility;
use crate::counters::{BuildStep, step};
use crate::scene::SceneError;
use crate::scene::static_edits::posed_bounds;
use glam::{Mat4, Vec3};
use std::ops::Range;

/// An instance's entry, at its index in the entry buffer.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct InstanceEntry {
    /// The inverse of its pose, which takes a world ray into its model's
    /// space.
    pub inverse_world: [[f32; 4]; 4],
    /// Its model's first mesh record.
    pub mesh_word: u32,
    /// Its model's BVH root, zero when it has no triangles. For a deforming
    /// instance, holds the ray-snapshot positions word offset in binding 2 (or
    /// zero when rays read the current deformed slot in binding 1).
    pub bvh_root: u32,
    /// The BLAS geometry-to-mesh table, zero for identity order.
    pub geometry_map: u32,
    /// For a deforming instance, the ray-snapshot normals/tangents word offset
    /// in binding 2 (or zero when rays read the current deformed slot).
    pub ray_normals: u32,
}

/// An instance BVH's leaf record: the index of the entry it names.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct InstanceLeaf {
    pub index: u32,
}

/// An instance an instance BVH bounds (`bounded`).
pub(crate) type Bounded = Primitive<InstanceLeaf>;

/// The static instances to bound after `edits` static edits, excluding
/// those held by the TLAS at `static_coverage` on hardware frames.
pub(crate) struct StaticBuild<'a> {
    pub instances: &'a mut [Bounded],
    pub edits: u64,
    pub static_coverage: Option<u64>,
}

/// What a frame gathers for `RayInstances::update`, kept between frames so
/// that gathering allocates nothing once it has grown (AR-14): the moving
/// instances' bounds and, for a static build, the static instances'.
#[derive(Default)]
pub(crate) struct Gathered {
    pub moving: Vec<Bounded>,
    pub statics: Vec<Bounded>,
}

impl Gathered {
    /// Empties each list, keeping its room.
    pub fn clear(&mut self) {
        self.moving.clear();
        self.statics.clear();
    }
}

/// Instance `index`, whose model has triangles within `bounds`, at `pose`,
/// bounded by `posed_bounds`, which holds the posed model whatever the
/// rounding.
pub(crate) fn bounded(index: usize, bounds: [Vec3; 2], pose: Mat4) -> Bounded {
    let [min, max] = posed_bounds(bounds, pose);
    Primitive::new(
        min,
        max,
        InstanceLeaf {
            index: index as u32,
        },
    )
}

/// One instance BVH: its range beside the entries and its root, zero when it
/// bounds nothing.
#[derive(Default)]
struct InstanceBvh {
    range: Range<u32>,
    /// The instances the range holds a BVH over.
    capacity: usize,
    root: u32,
}

impl InstanceBvh {
    /// Room for a BVH over `instances`. True when its range moved, so it
    /// must be built again before a ray reads it.
    fn reserve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        instances: usize,
    ) -> Result<bool, SceneError> {
        if instances <= self.capacity {
            return Ok(false);
        }
        let capacity = instances.max(self.capacity * 2);
        let range = rays.allocate_bvh(device, queue, bvh::words::<InstanceLeaf>(capacity))?;
        rays.free_bvh(std::mem::replace(&mut self.range, range));
        self.capacity = capacity;
        self.root = 0;
        Ok(true)
    }

    /// Builds the BVH over `instances` in its range, through `words` and
    /// `leaf_scratch`.
    fn build(
        &mut self,
        queue: &wgpu::Queue,
        rays: &SceneRays,
        instances: &mut [Bounded],
        words: &mut Vec<u32>,
        leaf_scratch: &mut Vec<u32>,
    ) {
        words.clear();
        let built = bvh::append_primitives(
            instances,
            bvh::Split::EqualCounts,
            words,
            leaf_scratch,
            self.range.start,
        );
        self.root = built.rebased_root(0);
        debug_assert!(words.len() <= self.range.len(), "a BVH fits its range");
        rays.write_bvh(queue, self.range.start, words);
    }
}

pub(crate) struct RayInstances {
    ray_data: crate::scene::RayData,
    /// Group 1's entries, at their instances' indices.
    range: Range<u32>,
    /// The entries as last set, mirrored in `range` once uploaded.
    entries: Vec<InstanceEntry>,
    /// Whether each entry was set since the last upload.
    dirty: Vec<bool>,
    /// The indices of the dirty entries, each once, so frames that trace
    /// nothing keep at most one per entry however often they set it.
    written: Vec<u32>,
    statics: InstanceBvh,
    moving: InstanceBvh,
    /// Static edits and the optional TLAS static coverage revision at the
    /// last build. Cleared on range growth or `rebuild_statics`.
    statics_built: Option<(u64, Option<u64>)>,
    /// The roots the source's header names.
    roots: [u32; 2],
    /// A build's words and reusable leaf scratch (AR-14).
    words: Vec<u32>,
    leaf_words: Vec<u32>,
    /// What the scene gathers for an update, kept here between frames.
    pub gathered: Gathered,
}

impl RayInstances {
    /// No entries and empty BVHs.
    pub fn with_ray_data(ray_data: crate::scene::RayData) -> Self {
        Self {
            ray_data,
            range: 0..0,
            entries: Vec::new(),
            dirty: Vec::new(),
            written: Vec::new(),
            statics: InstanceBvh::default(),
            moving: InstanceBvh::default(),
            statics_built: None,
            roots: [0; 2],
            words: Vec::new(),
            leaf_words: Vec::new(),
            gathered: Gathered::default(),
        }
    }

    /// The TLAS grows with the entries, independently of BVH allocations.
    pub fn capacity(&self) -> usize {
        self.range.len() / super::words::<InstanceEntry>()
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn entry_bytes(&self) -> u64 {
        self.range.len() as u64 * 4
    }

    /// Reserve slot-indexed entries and enough space for a full portable
    /// walk, even while the TLAS covers every instance.
    pub fn reserve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        count: usize,
        kind: Mobility,
        instances: usize,
    ) -> Result<(), SceneError> {
        if self.ray_data == crate::scene::RayData::Disabled {
            return Ok(());
        }
        if count > self.capacity() {
            let store = rays.instances.as_mut().expect("enabled ray data");
            let capacity = count.max(self.capacity() * 2);
            let words = capacity
                .checked_mul(super::words::<InstanceEntry>())
                .ok_or(SceneError::DeviceLimit)?;
            let range = store.allocate(device, queue, words, 4)?;
            store.write(queue, 0, &[range.start]);
            store.free(std::mem::replace(&mut self.range, range));
            for index in 0..self.entries.len() {
                self.mark(index);
            }
        }
        match kind {
            Mobility::Static => {
                if self.statics.reserve(device, queue, rays, instances)? {
                    self.statics_built = None;
                }
            }
            Mobility::Moving | Mobility::MovingStructure => {
                self.moving.reserve(device, queue, rays, instances)?;
            }
        }
        Ok(())
    }

    /// Sets instance `index`'s entry to `model` at `pose`, which the next
    /// update uploads. Its index is below the reserved count.
    pub fn set(&mut self, index: usize, model: RayModel, pose: Mat4) {
        if self.ray_data == crate::scene::RayData::Disabled {
            return;
        }
        if self.entries.len() <= index {
            self.entries.resize(index + 1, bytemuck::Zeroable::zeroed());
            self.dirty.resize(index + 1, false);
        }
        self.entries[index] = InstanceEntry {
            inverse_world: pose.inverse().to_cols_array_2d(),
            mesh_word: model.mesh_word,
            bvh_root: model.bvh_root,
            geometry_map: 0,
            ray_normals: 0,
        };
        self.mark(index);
    }

    /// Keep the inverse pose set by instance edits and origin moves.
    pub fn set_geometry(&mut self, index: usize, mesh: u32, root: u32) {
        let entry = &mut self.entries[index];
        if entry.mesh_word != mesh || entry.bvh_root != root {
            entry.mesh_word = mesh;
            entry.bvh_root = root;
            self.mark(index);
        }
    }

    /// Hardware preparation sees every traced instance, including static
    /// instances whose material edits changed the mapping without a pose edit.
    pub fn set_geometry_map(&mut self, index: usize, word: u32) {
        if self.entries[index].geometry_map != word {
            self.entries[index].geometry_map = word;
            self.mark(index);
        }
    }

    /// Sets a deforming instance's coherent ray-snapshot addresses in binding 2
    /// (`positions`, `normals`), or `(0, 0)` to read live deformed slots.
    pub fn set_deformed_snapshot(&mut self, index: usize, positions: u32, normals: u32) {
        let entry = &mut self.entries[index];
        if entry.bvh_root != positions || entry.ray_normals != normals {
            entry.bvh_root = positions;
            entry.ray_normals = normals;
            self.mark(index);
        }
    }

    /// Marks entry `index` for the next upload.
    fn mark(&mut self, index: usize) {
        if !self.dirty[index] {
            self.dirty[index] = true;
            self.written.push(index as u32);
        }
    }

    /// The entries the next upload writes.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn pending(&self) -> usize {
        self.written.len()
    }

    /// The static BVH must be built again before a ray reads it: what it
    /// bounds moved with the render origin, or which static instances it
    /// covers may have changed without a static edit (a model's geometry or
    /// ray class).
    pub fn rebuild_statics(&mut self) {
        self.statics_built = None;
    }

    /// Static edits (including slot reuse), changes to static TLAS coverage
    /// and explicit invalidation suffice without walking the scene (#1061).
    pub fn statics_stale(&self, edits: u64, static_coverage: Option<u64>) -> bool {
        self.statics_built != Some((edits, static_coverage))
    }

    /// Before a traced frame: uploads the entries set since the last update,
    /// builds the moving BVH over `moving` and, given one, the static BVH,
    /// and names their roots in the header. Through the queue, never a
    /// frame's encoder, so an abandoned frame loses none of it.
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        rays: &SceneRays,
        statics: Option<StaticBuild<'_>>,
        moving: &mut [Bounded],
    ) {
        if self.ray_data == crate::scene::RayData::Disabled {
            return;
        }
        self.upload_entries(queue, rays);
        if let Some(statics) = statics {
            step(BuildStep::StaticInstanceBvh, || {
                self.statics.build(
                    queue,
                    rays,
                    statics.instances,
                    &mut self.words,
                    &mut self.leaf_words,
                )
            });
            self.statics_built = Some((statics.edits, statics.static_coverage));
        }
        step(BuildStep::MovingInstanceBvh, || {
            self.moving
                .build(queue, rays, moving, &mut self.words, &mut self.leaf_words)
        });
        let roots = [self.statics.root, self.moving.root];
        if roots != self.roots {
            rays.set_instance_roots(queue, roots);
            self.roots = roots;
        }
    }

    /// Uploads the entries set since the last upload: a queue write of
    /// each run of them in index order, from the CPU copy, a run going on
    /// over fewer than `UPLOAD_GAP` unchanged entries, which it writes as
    /// they are.
    fn upload_entries(&mut self, queue: &wgpu::Queue, rays: &SceneRays) {
        if self.written.is_empty() {
            return;
        }
        self.written.sort_unstable();
        for &index in &self.written {
            self.dirty[index as usize] = false;
        }
        let stride = std::mem::size_of::<InstanceEntry>() as u64;
        for run in self
            .written
            .chunk_by(|a, b| b - a <= crate::scene::UPLOAD_GAP)
        {
            let (first, last) = (run[0] as usize, run[run.len() - 1] as usize);
            crate::counters::write_buffer(
                queue,
                rays.instance_buffer(),
                u64::from(self.range.start) * 4 + first as u64 * stride,
                bytemuck::cast_slice(&self.entries[first..=last]),
            );
        }
        self.written.clear();
    }
}
