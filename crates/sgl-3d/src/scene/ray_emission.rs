//! Ray-only emission images. One copy per registered allocation, independent
//! of how many materials or views sample it. The image word is the only
//! field changed in the ray record. Raster keeps its original group.
use super::{Scene, SceneError, ray_class::RayClass, static_edits::posed_bounds};
use crate::content::identity::Identity;
use crate::{MaterialId, Mobility, ShaderResourceId, settings::WorldSpaceReflections};
use std::ops::Range;

pub(crate) mod bake;
use bake::RayEmissionId;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    External(ShaderResourceId),
    Managed(RayEmissionId),
}

const MAX_SPARE: usize = 8;

#[derive(Default)]
pub(crate) struct Emission {
    pub(crate) bakes: Vec<bake::Bake>,
    images: Vec<Image>,
    // Detached images kept for same-frame chain reuse (e.g. multiple
    // materials switching together from A to B) and user-vector capacity
    // reuse (AR-14). Any unclaimed chain is freed during `prepare_emission`.
    spare: Vec<Image>,
    // A removed or rebound field carries its edit until a GI-enabled
    // frame records it into the per-renderer `gi_edits` journal.
    changes: Vec<(MaterialId, Option<u64>)>,
}

#[derive(Default)]
struct Consumers {
    gi: bool,
    moving: bool,
    all: bool,
}

impl Consumers {
    fn any(&self) -> bool {
        self.gi || self.moving || self.all
    }
}

struct Image {
    id: Source,
    size: [u32; 2],
    target: Option<bake::Target>,
    users: Vec<MaterialId>,
    chain: Option<Chain>,
    wanted: Consumers,
    dirty: bool,
    encoded: Option<u64>,
    gi_dirty: bool,
    gi_encoded: Option<u64>,
}

pub(crate) struct Chain {
    range: Range<u32>,
    size: [u32; 2],
    pub first: u32,
    pub params: Option<wgpu::Buffer>,
    // Bounded inline cache of refresh bind groups sharing this destination.
    groups: [Option<(Source, wgpu::BindGroup)>; 4],
    next_slot: usize,
}

impl Chain {
    pub(crate) fn group_for(
        &mut self,
        id: Source,
        make_params: impl FnOnce() -> wgpu::Buffer,
        make_group: impl FnOnce(&wgpu::Buffer) -> wgpu::BindGroup,
    ) -> &wgpu::BindGroup {
        let params = self.params.get_or_insert_with(make_params);
        if let Some(index) = self
            .groups
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(other, _)| *other == id))
        {
            return &self.groups[index].as_ref().unwrap().1;
        }
        let slot = self
            .groups
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                let i = self.next_slot % self.groups.len();
                self.next_slot = i + 1;
                i
            });
        self.groups[slot] = Some((id, make_group(params)));
        &self.groups[slot].as_ref().unwrap().1
    }

    fn forget_groups(&mut self) {
        self.groups = Default::default();
        self.next_slot = 0;
    }

    fn evict(&mut self, id: Source) {
        for slot in &mut self.groups {
            if slot.as_ref().is_some_and(|(other, _)| *other == id) {
                *slot = None;
            }
        }
    }
}

impl Image {
    // A reused mip chain must never pin a private producer texture.
    fn release_target(&mut self) {
        if self.target.take().is_some()
            && let Some(chain) = &mut self.chain
        {
            chain.evict(self.id);
        }
    }

    fn invalidate(&mut self) {
        self.dirty = true;
        self.encoded = None;
        self.gi_dirty = true;
        self.gi_encoded = None;
    }
}

impl Emission {
    pub fn is_empty(&self) -> bool {
        // Removing the last material also removes its pending GI edit.
        // Prepare must still reclaim any unclaimed chain.
        self.images.is_empty()
            && self.changes.is_empty()
            && self.spare.iter().all(|i| i.chain.is_none())
    }

    pub fn gi(&self) -> bool {
        self.images.iter().any(|i| i.chain.is_some() && i.wanted.gi)
    }

    pub fn reflects(&self, reach: WorldSpaceReflections) -> bool {
        self.images.iter().any(|i| {
            i.chain.is_some()
                && match reach {
                    WorldSpaceReflections::Off => false,
                    WorldSpaceReflections::Moving => i.wanted.moving,
                    WorldSpaceReflections::All => i.wanted.all,
                }
        })
    }

    pub(super) fn evict(&mut self, id: ShaderResourceId, rays: &mut super::rays::SceneRays) {
        for chain in self
            .images
            .iter_mut()
            .chain(self.spare.iter_mut())
            .filter_map(|i| i.chain.as_mut())
        {
            chain.evict(Source::External(id));
        }
        let mut i = 0;
        while i < self.spare.len() {
            if self.spare[i].id == Source::External(id) {
                if let Some(chain) = self.spare.swap_remove(i).chain {
                    rays.free(chain.range);
                }
            } else {
                i += 1;
            }
        }
    }

    fn changed(&mut self, material: MaterialId) {
        if let Some((_, attempt)) = self.changes.iter_mut().find(|(m, _)| *m == material) {
            *attempt = None;
        } else {
            self.changes.push((material, None));
        }
    }

    pub fn uses(&self, material: MaterialId) -> bool {
        self.images.iter().any(|i| i.users.contains(&material))
    }

    pub(super) fn resources(&self) -> impl Iterator<Item = ShaderResourceId> + '_ {
        self.images.iter().filter_map(|i| match i.id {
            Source::External(id) => Some(id),
            Source::Managed(_) => None,
        })
    }

    pub(super) fn written(&mut self, id: ShaderResourceId) {
        if let Some(image) = self
            .images
            .iter_mut()
            .find(|i| i.id == Source::External(id))
        {
            image.invalidate();
        }
    }

    pub(super) fn forget_groups(&mut self) {
        for chain in self
            .images
            .iter_mut()
            .chain(self.spare.iter_mut())
            .filter_map(|i| i.chain.as_mut())
        {
            chain.forget_groups();
        }
    }

    pub(super) fn finish(&mut self, attempt: u64) {
        self.changes
            .retain(|&(_, encoded)| encoded != Some(attempt));
        for image in &mut self.images {
            if image.encoded == Some(attempt) {
                image.dirty = false;
                image.encoded = None;
            }
            if image.gi_encoded == Some(attempt) {
                image.gi_dirty = false;
                image.gi_encoded = None;
            }
        }
    }
}

impl Scene {
    /// Replace a material's authored emission on world reflection and GI
    /// hits. Supply scene-linear, nonnegative RGB (up to 65504) in a
    /// registered RGBA16Float or RGBA32Float 2D texture up to 512×512.
    /// Uses the emission map's UVs and wrapping, with linear mip filtering.
    /// Instance additions and GI exclusions still apply. Raster is unchanged.
    ///
    /// Finish producing mip zero before render and report every overwrite
    /// with [Self::shader_resource_written]. For view output, copy the last
    /// completed image to a separate texture. Pass None to restore the
    /// authored map and factor.
    pub fn set_ray_emission(
        &mut self,
        queue: &wgpu::Queue,
        material: MaterialId,
        resource: Option<ShaderResourceId>,
    ) -> Result<(), SceneError> {
        let source = match resource {
            Some(id) => {
                let t = self.fields.emission(id)?.texture();
                Some((Source::External(id), [t.width(), t.height()]))
            }
            None => None,
        };
        self.bind_emission(queue, material, source)
    }

    fn bind_emission(
        &mut self,
        queue: &wgpu::Queue,
        material: MaterialId,
        resource: Option<(Source, [u32; 2])>,
    ) -> Result<(), SceneError> {
        self.materials.get(material)?;
        let images = &mut self.ray_emission.images;
        let previous = images.iter().position(|i| i.users.contains(&material));
        if previous.map(|index| images[index].id) == resource.map(|(id, _)| id) {
            return Ok(());
        }

        // A sole user changing inputs at the same resolution keeps its
        // range, material word and user list. Never duplicate a shared image.
        if let (Some(index), Some((id, size))) = (previous, resource)
            && !images.iter().any(|image| image.id == id)
            && images[index].users.len() == 1
            && images[index].size == size
        {
            let image = &mut images[index];
            image.release_target();
            image.id = id;
            image.invalidate();
            return Ok(());
        }

        if let Some(index) = previous {
            let bound = self.detach_image(index, material);
            if resource.is_none() && bound {
                self.sync_emission_map(queue, material, None);
            }
            // Even an abandoned disable can already have freed the range.
            self.ray_emission.changed(material);
        }
        if let Some((id, size)) = resource {
            let mut bound_start = None;
            {
                let emission = &mut self.ray_emission;
                if let Some(image) = emission.images.iter_mut().find(|i| i.id == id) {
                    image.users.push(material);
                    if let Some(chain) = &image.chain {
                        bound_start = Some(chain.range.start);
                        emission.changed(material);
                    }
                } else {
                    let mut image = if let Some(slot) =
                        emission.spare.iter().position(|i| i.id == id)
                    {
                        emission.spare.swap_remove(slot)
                    } else if let Some(slot) = emission.spare.iter().position(|i| i.chain.is_none())
                    {
                        let mut shell = emission.spare.swap_remove(slot);
                        shell.id = id;
                        shell
                    } else {
                        Image {
                            id,
                            size,
                            target: None,
                            users: Vec::new(),
                            chain: None,
                            wanted: Consumers::default(),
                            dirty: true,
                            encoded: None,
                            gi_dirty: true,
                            gi_encoded: None,
                        }
                    };
                    image.size = size;
                    image.users.clear();
                    image.users.push(material);
                    image.wanted = Consumers::default();
                    image.invalidate();
                    if let Some(chain) = &image.chain {
                        bound_start = Some(chain.range.start);
                        emission.changed(material);
                    }
                    emission.images.push(image);
                }
            }
            if let Some(start) = bound_start {
                self.sync_emission_map(queue, material, Some(start));
            }
        }
        self.instances.emitter_revision += 1;
        Ok(())
    }

    fn sync_emission_map(
        &mut self,
        queue: &wgpu::Queue,
        material: MaterialId,
        desired: Option<u32>,
    ) {
        let current = self.materials.get(material).unwrap().ray_emission_map;
        if current == desired {
            return;
        }
        let word = self.materials.get(material).unwrap().word();
        let value = desired.unwrap_or_else(|| self.materials.authored_emission(material));
        self.rays.write_emission_map(queue, word, value);
        self.materials.get_mut(material).unwrap().ray_emission_map = desired;
    }

    /// A removed material has already freed its record and has no users.
    pub(super) fn detach_ray_emission(&mut self, material: MaterialId) {
        self.ray_emission.changes.retain(|&(m, _)| m != material);
        if let Some(index) = self
            .ray_emission
            .images
            .iter()
            .position(|i| i.users.contains(&material))
        {
            self.detach_image(index, material);
        }
    }

    fn detach_image(&mut self, index: usize, material: MaterialId) -> bool {
        let emission = &mut self.ray_emission;
        let image = &mut emission.images[index];
        image.users.retain(|&m| m != material);
        let bound = image.chain.is_some();
        if image.users.is_empty() {
            image.release_target();
            let detached = emission.images.swap_remove(index);
            if emission.spare.len() < MAX_SPARE {
                emission.spare.push(detached);
            } else if let Some(chain) = detached.chain {
                self.rays.free(chain.range);
            }
        }
        bound
    }

    // The same traversal decides residency, specialisation and local edits.
    // Portable triangles or an admitted TLAS instance must be reachable.
    fn emission_consumers(
        &mut self,
        material: MaterialId,
        gi: bool,
        reflections: WorldSpaceReflections,
        mark: bool,
        wanted: &mut Consumers,
    ) {
        let m = self.materials.get(material).unwrap();
        if !m.enabled(Some(self.rays.visibility_mask)) {
            return;
        }
        for &model in m.users.keys() {
            let meshes = self.models.get(model).unwrap();
            for &id in self.instances.of_model(model) {
                let i = self.instances.get(id).unwrap();
                let portable = i.portable_ray_candidate() && meshes.ray.bvh_root != 0;
                if (!portable
                    && !self
                        .acceleration
                        .as_ref()
                        .is_some_and(|t| t.holds(id.index())))
                    || !i.ray_visible(&m.values)
                {
                    continue;
                }
                let contributes = gi
                    && m.values.emits_into_gi
                    && i.material_override.unwrap_or_default().emits_into_gi;
                for (index, mesh) in meshes.meshes.iter().enumerate() {
                    if mesh.material != material || mesh.ray_class == RayClass::None {
                        continue;
                    }
                    wanted.gi |= contributes;
                    wanted.moving |=
                        reflections != WorldSpaceReflections::Off && i.mobility == Mobility::Moving;
                    wanted.all |= reflections == WorldSpaceReflections::All;
                    if contributes && mark {
                        let bounds = i.mesh_bounds(meshes, index).unwrap_or(meshes.bounds);
                        let [min, max] = posed_bounds(i.ray_edit_bounds(bounds), i.state.pose);
                        // A large luminous panel can fill the hemisphere
                        // well beyond the probe's stored depth range.
                        let center = min * 0.5 + max * 0.5;
                        let radius =
                            glam::Vec3::splat(crate::shading::dynamic_gi::angular_reach(max - min));
                        self.gi_edits
                            .record([center - radius, center + radius], false);
                    }
                }
            }
        }
    }

    pub(crate) fn prepare_emission(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gi: bool,
        reflections: WorldSpaceReflections,
    ) -> bool {
        let mut emission = std::mem::take(&mut self.ray_emission);
        if gi {
            for (material, attempt) in &mut emission.changes {
                self.emission_consumers(
                    *material,
                    true,
                    WorldSpaceReflections::Off,
                    true,
                    &mut Consumers::default(),
                );
                *attempt = self.frame.open;
            }
        }
        // Release every unused range before competing for space. Planning
        // and rendering must see the same capacity on a visibility swap.
        for image in &mut emission.images {
            image.wanted = Consumers::default();
            if gi || reflections != WorldSpaceReflections::Off {
                let mark_gi = gi && image.gi_dirty && image.chain.is_some();
                for &m in &image.users {
                    let mark = mark_gi && !emission.changes.iter().any(|&(id, _)| id == m);
                    self.emission_consumers(m, gi, reflections, mark, &mut image.wanted);
                }
                if mark_gi {
                    image.gi_encoded = self.frame.open;
                }
            }
            if !image.wanted.any() {
                image.target = None;
                if let Some(chain) = image.chain.take() {
                    self.rays.free(chain.range);
                }
                for &m in &image.users {
                    self.sync_emission_map(queue, m, None);
                }
            }
        }
        // Claim matching-size spare chains before freeing remaining spare
        // ranges so multi-material A/B swaps reuse storage and bind groups.
        for image in emission.images.iter_mut().filter(|i| i.wanted.any()) {
            if image.chain.is_some() {
                continue;
            }
            let size = image.size;
            if let Some(spare) = emission
                .spare
                .iter_mut()
                .find(|entry| entry.chain.as_ref().is_some_and(|c| c.size == size))
            {
                let chain = spare.chain.take().unwrap();
                for &m in &image.users {
                    self.sync_emission_map(queue, m, Some(chain.range.start));
                    if gi && image.wanted.gi && !emission.changes.iter().any(|&(id, _)| id == m) {
                        self.emission_consumers(
                            m,
                            true,
                            WorldSpaceReflections::Off,
                            true,
                            &mut Consumers::default(),
                        );
                    }
                }
                image.chain = Some(chain);
                image.dirty = true;
                image.encoded = None;
                image.gi_dirty = true;
                image.gi_encoded = gi.then_some(self.frame.open).flatten();
            }
        }
        for spare in &mut emission.spare {
            if let Some(chain) = spare.chain.take() {
                self.rays.free(chain.range);
            }
        }
        if !gi && reflections == WorldSpaceReflections::Off {
            emission.spare.clear();
        }
        let mut refresh = false;
        let mut allocated = false;
        for image in emission.images.iter_mut().filter(|i| i.wanted.any()) {
            if image.chain.is_none() {
                let size = image.size;
                // Leave the authored image in place on devices without room.
                let Ok((range, first)) = self.rays.add_hdr_image(device, queue, size) else {
                    for &m in &image.users {
                        self.sync_emission_map(queue, m, None);
                    }
                    continue;
                };
                for &m in &image.users {
                    self.sync_emission_map(queue, m, Some(range.start));
                    if gi && image.wanted.gi && !emission.changes.iter().any(|&(id, _)| id == m) {
                        self.emission_consumers(
                            m,
                            true,
                            WorldSpaceReflections::Off,
                            true,
                            &mut Consumers::default(),
                        );
                    }
                }
                allocated = true;
                image.chain = Some(Chain {
                    range,
                    size,
                    first,
                    params: None,
                    groups: Default::default(),
                    next_slot: 0,
                });
                image.dirty = true;
                image.encoded = None;
                image.gi_dirty = true;
                image.gi_encoded = gi.then_some(self.frame.open).flatten();
            } else if let Some(chain) = &image.chain {
                let start = chain.range.start;
                for &m in &image.users {
                    self.sync_emission_map(queue, m, Some(start));
                }
            }
            if let Source::Managed(id) = image.id
                && image.target.is_none()
            {
                let bake = emission.bakes.iter().find(|b| b.id == id).unwrap();
                image.target = Some(bake.target(device, queue));
            }
            refresh |= image.dirty;
        }
        self.ray_emission = emission;
        if allocated {
            self.refresh_scene_group(device);
        }
        refresh
    }

    pub(crate) fn emission_updates(
        &mut self,
    ) -> impl Iterator<Item = (Source, &wgpu::TextureView, &wgpu::Buffer, &mut Chain)> {
        let attempt = self.frame.open;
        let fields = &self.fields;
        let buffer = self.rays.source();
        self.ray_emission
            .images
            .iter_mut()
            .filter_map(move |image| {
                let chain = image.chain.as_mut()?;
                if !image.dirty {
                    return None;
                }
                image.encoded = attempt;
                let view = match image.id {
                    Source::External(id) => fields.emission(id).unwrap(),
                    Source::Managed(_) => &image.target.as_ref().unwrap().output,
                };
                Some((image.id, view, buffer, chain))
            })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
