//! Game-owned allocations, shared by handle like Bevy 9d12036's
//! examples/shader/storage_buffer.rs (MIT). SGL binds them read-only.
//! The scene snapshots identities, never copies the underlying fields.
mod fog;
mod inputs;
pub(crate) use fog::FogGroups;

const MAX_GROUPS: usize = 16;
pub(crate) use inputs::Inputs;
pub(super) use inputs::Program;
use inputs::{Cached, Slot};

use super::{Scene, SceneError, slots::Slots};
use crate::shading::{
    bind::group1,
    shader::{
        self,
        resources::{self, Kind, Usage},
    },
};
use crate::{HdrEffectId, ShaderId, ShaderProgram, ShaderResourceId as Id};
use wgpu::{BindGroupEntry, BindingResource, TextureViewDimension as Dim};

/// A live allocation from the scene's device. Keep your own wgpu handle
/// for writing it before the render pass. Never destroy or map it while
/// registered. Textures expose mip zero, buffers expose whole float4s.
pub enum ShaderResource {
    Texture2d(wgpu::Texture),
    Texture2dArray(wgpu::Texture),
    Texture3d(wgpu::Texture),
    Buffer(wgpu::Buffer),
}

enum Field {
    Ocean(Option<wgpu::Buffer>),
    Texture(Dim, wgpu::TextureView),
    Buffer(wgpu::Buffer),
}

impl Field {
    fn kind(&self) -> Kind {
        match self {
            Self::Texture(dim, _) => Kind::Texture(*dim),
            Self::Buffer(_) => Kind::Buffer,
            Self::Ocean(_) => Kind::Ocean,
        }
    }
    fn binding<'a>(&'a self, objects: &'a wgpu::Buffer) -> BindingResource<'a> {
        match self {
            Self::Texture(_, v) => BindingResource::TextureView(v),
            Self::Buffer(b) | Self::Ocean(Some(b)) => b.as_entire_binding(),
            // Only arrayLength is read in the flat variant. Borrow a
            // minimum-size range of the existing scene storage.
            Self::Ocean(None) => BindingResource::Buffer(wgpu::BufferBinding {
                buffer: objects,
                offset: 0,
                size: wgpu::BufferSize::new(crate::content::ocean::MIN_BINDING),
            }),
        }
    }
}

#[derive(Default)]
pub(super) struct Fields {
    slots: Slots<Id, Field>,
    fog: fog::Consumers,
}

impl Fields {
    pub(super) fn water_texture(&self, id: Id) -> Result<&wgpu::TextureView, SceneError> {
        match self.get(id)? {
            Field::Texture(Dim::D2, view) => Ok(view),
            _ => Err(SceneError::InvalidShaderResource(
                "expected a water field or 2D water surface texture",
            )),
        }
    }

    pub(super) fn add_ocean(&mut self) -> Id {
        self.slots.insert(Field::Ocean(None))
    }
    pub(super) fn set_ocean(&mut self, id: Id, b: Option<wgpu::Buffer>) {
        *self.slots.get_mut(id).unwrap() = Field::Ocean(b);
    }
    pub(super) fn velocity(&self, id: Id) -> Result<&wgpu::TextureView, SceneError> {
        match self.get(id)? {
            Field::Texture(Dim::D3, view) => Ok(view),
            _ => Err(SceneError::InvalidShaderResource(
                "particle velocity requires a 3D texture",
            )),
        }
    }

    pub(super) fn emission(&self, id: Id) -> Result<&wgpu::TextureView, SceneError> {
        if let Field::Texture(Dim::D2, view) = self.get(id)? {
            let t = view.texture();
            if matches!(
                t.format(),
                wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float
            ) && t.width().max(t.height()) <= 512
            {
                return Ok(view);
            }
        }
        Err(SceneError::InvalidShaderResource(
            "ray emission needs a 2D RGBA16Float or RGBA32Float texture up to 512×512",
        ))
    }

    fn get(&self, id: Id) -> Result<&Field, SceneError> {
        self.slots.get(id).ok_or(SceneError::UnknownShaderResource)
    }
}

impl Scene {
    /// Outputs of any view can overwrite another view's inputs. Compare
    /// the allocations, including a distinct view of the same texture.
    pub(crate) fn samples_output(
        &self,
        output: &wgpu::Texture,
        caustics: bool,
        effects: impl Iterator<Item = HdrEffectId>,
    ) -> bool {
        if self.fields.slots.is_empty() {
            return false;
        }
        if self.transient.fog_fields.iter().any(|f| {
            self.fog_texture(f.texture)
                .is_ok_and(|v| v.texture() == output)
        }) || self
            .ray_emission
            .resources()
            .any(|id| self.fields.emission(id).unwrap().texture() == output)
        {
            return true;
        }
        if caustics
            && self.caustics.as_ref().is_some_and(|s| {
                self.fields
                    .water_texture(s.config.field)
                    .is_ok_and(|v| v.texture() == output)
            })
        {
            return true;
        }
        let materials = self
            .shaders
            .active
            .iter()
            .filter_map(|&id| self.shaders.get(id).unwrap().inputs.as_deref());
        let effects = effects.filter_map(|id| self.hdr_effects.get(id).ok()?.inputs.as_deref());
        let glow = self
            .transient
            .batches
            .iter()
            .filter_map(|b| self.glow_shaders.slots.get(b.shader?)?.inputs.as_deref());
        materials.chain(effects).chain(glow).any(|inputs| {
            inputs.bindings(false).any(|(_, id)| {
                matches!(
                    self.fields.get(id), Ok(Field::Texture(_, view)) if view.texture() == output
                )
            })
        })
    }

    /// Register once per physical allocation. A unique identity makes an
    /// overwrite visible to every consumer, including pending history.
    pub fn add_shader_resource(&mut self, resource: ShaderResource) -> Result<Id, SceneError> {
        use ShaderResource::*;
        let device = self.materials.device();
        let fields = &mut self.fields.slots;
        let (texture, dim) = match resource {
            Buffer(b) => {
                if !b.usage().contains(wgpu::BufferUsages::STORAGE)
                    || b.size() < 16
                    || !b.size().is_multiple_of(16)
                    || b.size() > device.limits().max_storage_buffer_binding_size
                {
                    return Err(SceneError::InvalidShaderResource(
                        "expected a nonempty STORAGE buffer of whole vec4<f32> elements within max_storage_buffer_binding_size",
                    ));
                }
                if fields
                    .iter()
                    .any(|(_, f)| matches!(f,Field::Buffer(other) if *other==b))
                {
                    return Err(SceneError::ShaderResourceAlias);
                }
                return Ok(fields.insert(Field::Buffer(b)));
            }
            Texture2d(t) => (t, Dim::D2),
            Texture2dArray(t) => (t, Dim::D2Array),
            Texture3d(t) => (t, Dim::D3),
        };
        if dim == Dim::D3 {
            let size = texture.size();
            let largest = device.limits().max_texture_dimension_3d;
            if [size.width, size.height, size.depth_or_array_layers]
                .iter()
                .any(|&side| side == 0 || side > largest)
            {
                return Err(SceneError::InvalidShaderResource(
                    "3D texture size outside device limits",
                ));
            }
        }
        if texture.dimension() != dim.compatible_texture_dimension()
            || (dim == Dim::D2 && texture.depth_or_array_layers() != 1)
            || texture.sample_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            || !matches!(
                texture.format().sample_type(None, Some(device.features())),
                Some(wgpu::TextureSampleType::Float { .. })
            )
        {
            return Err(SceneError::InvalidShaderResource(
                "expected a single-sampled float TEXTURE_BINDING texture of the declared dimension",
            ));
        }
        if fields
            .iter()
            .any(|(_, f)| matches!(f,Field::Texture(_,v) if *v.texture()==texture))
        {
            return Err(SceneError::ShaderResourceAlias);
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(dim),
            mip_level_count: Some(1),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        Ok(fields.insert(Field::Texture(dim, view)))
    }

    /// Replace up to five textured boxes on either tier. Empty retires all.
    /// The list is independent of ordinary fog volumes. Invalid content
    /// leaves the old list and its resource references in force.
    pub fn update_fog_fields(&mut self, fields: &[crate::FogField]) -> Result<(), SceneError> {
        if fields.len() > crate::shading::fog::MAX_FIELDS {
            return Err(SceneError::DeviceLimit);
        }
        for field in fields {
            if !super::transient::valid_volume(&field.volume)
                || !field.emission.iter().all(|v| v.is_finite() && *v >= 0.)
            {
                return Err(SceneError::InvalidFogVolume);
            }
            self.fog_texture(field.texture)?;
        }
        if fields.is_empty() {
            self.fields.fog.clear();
        }
        self.transient.fog_fields.clear();
        self.transient.fog_fields.extend_from_slice(fields);
        Ok(())
    }

    pub(crate) fn fog_texture(&self, id: Id) -> Result<&wgpu::TextureView, SceneError> {
        use wgpu::TextureFormat::*;
        if let Field::Texture(Dim::D3, view) = self.fields.get(id)? {
            // Registration checks usage, dimensionality and sampling.
            // These linear four-channel formats filter on both tiers
            // without optional device features.
            if matches!(
                view.texture().format(),
                Rgba8Unorm | Rgba8Snorm | Rgba16Float
            ) {
                return Ok(view);
            }
        }
        Err(SceneError::InvalidShaderResource(
            "fog fields require a 3D Rgba8Unorm, Rgba8Snorm or Rgba16Float texture",
        ))
    }

    /// Unregister an allocation after its last consumer and vertex history
    /// have let it go. Evicts any dormant alternating group that held it.
    pub fn remove_shader_resource(&mut self, id: Id) -> Result<(), SceneError> {
        self.fields.get(id)?;
        if self
            .water_medium
            .is_some_and(|m| m.field == Some(id) || m.ocean == Some(id))
        {
            return Err(SceneError::ShaderResourceInUse);
        }
        if self.remove_water_resources(id)? {
            return Ok(());
        }
        if let Some(index) = self.oceans.iter().position(|f| f.ids[0] == id) {
            let ids = self.oceans[index].ids;
            self.remove_allocations(&ids)?;
            self.oceans.swap_remove(index);
            return Ok(());
        }
        self.remove_allocations(&[id])
    }

    // Check all consumers before releasing any part of an owned group.
    pub(super) fn remove_allocations(&mut self, ids: &[Id]) -> Result<(), SceneError> {
        if self
            .caustics
            .as_ref()
            .is_some_and(|s| ids.contains(&s.config.field))
        {
            return Err(SceneError::ShaderResourceInUse);
        }
        let shaders = self
            .shaders
            .slots
            .iter()
            .filter_map(|(_, s)| s.inputs.as_deref());
        let effects = self
            .hdr_effects
            .slots
            .iter()
            .filter_map(|(_, e)| e.inputs.as_deref());
        if self
            .particles
            .iter()
            .any(|(_, pool)| pool.field.is_some_and(|field| ids.contains(&field)))
            || self
                .transient
                .fog_fields
                .iter()
                .any(|f| ids.contains(&f.texture))
            || self.ray_emission.resources().any(|r| ids.contains(&r))
            || shaders
                .chain(effects)
                .chain(
                    self.glow_shaders
                        .slots
                        .iter()
                        .filter_map(|(_, m)| m.inputs.as_deref()),
                )
                .any(|i| ids.iter().any(|&resource| i.uses(resource)))
        {
            return Err(SceneError::ShaderResourceInUse);
        }
        let shaders = self
            .shaders
            .slots
            .iter_mut()
            .filter_map(|(_, s)| s.inputs.as_deref_mut());
        let effects = self
            .hdr_effects
            .slots
            .iter_mut()
            .filter_map(|(_, e)| e.inputs.as_deref_mut());
        for inputs in shaders.chain(effects).chain(
            self.glow_shaders
                .modules_mut()
                .filter_map(|m| m.inputs.as_deref_mut()),
        ) {
            for &resource in ids {
                inputs.evict(resource);
            }
        }
        if let Some(source) = &mut self.caustics {
            source.evict(ids);
        }
        for &resource in ids {
            self.fields.fog.evict(resource);
            self.ray_emission.evict(resource, &mut self.rays);
            self.fields.slots.remove(resource);
        }
        Ok(())
    }

    /// Report a write before the next render, even when the next binding
    /// will differ. An overwritten submitted allocation cannot be sampled
    /// as its old self, including after an abandoned attempt.
    pub fn shader_resource_written(&mut self, id: Id) -> Result<(), SceneError> {
        self.fields.get(id)?;
        if self.oceans.iter().any(|f| f.ids[0] == id) {
            return Err(SceneError::InvalidShaderResource(
                "use set_ocean to change an ocean",
            ));
        }
        if self.water.iter().any(|f| f.ids[0] == id) {
            return Err(SceneError::InvalidShaderResource(
                "use reset_water to invalidate a water field",
            ));
        }
        if let Some(source) = &mut self.caustics
            && source.config.field == id
        {
            source.revision = super::next_generation();
        }
        self.shaders.for_inputs(|inputs| inputs.written(id));
        for inputs in self
            .glow_shaders
            .modules_mut()
            .filter_map(|m| m.inputs.as_deref_mut())
        {
            inputs.written(id);
        }
        self.ray_emission.written(id);
        Ok(())
    }

    // A write after submission may replace a resource which the pending
    // frame supersedes. Only the next attempt knows if history was lost.
    pub(super) fn begin_shader_inputs(&mut self) {
        for &shader in &self.shaders.active {
            let inputs = self
                .shaders
                .slots
                .get_mut(shader)
                .unwrap()
                .inputs
                .as_mut()
                .unwrap();
            inputs.begin();
            if inputs.committed_users > 0
                && !inputs.marked
                && inputs.slots.iter().any(|s| s.previous().is_none())
            {
                inputs.marked = true;
                // Lost displacement can uncover pixels outside the new
                // silhouette. Include only the affected meshes' old bounds.
                for &material in &inputs.materials {
                    let m = self.materials.get(material).unwrap();
                    if m.displacement_bound() > 0.
                        || matches!(m.values.alpha, crate::AlphaMode::Mask { .. })
                    {
                        for &model in m.users.keys() {
                            for (_, p) in self.scatter.iter().filter(|(_, p)| {
                                p.model == model
                                    && self.models.get(model).unwrap().meshes.iter().any(|mesh| {
                                        mesh.material == material && mesh.scatter_drawable()
                                    })
                            }) {
                                p.mark_bounds(
                                    &mut self.footprints,
                                    p.radius,
                                    m.values.visibility_group,
                                );
                            }
                            for &instance in self.instances.of_model(model) {
                                self.footprints
                                    .mark(self.instances.get(instance).unwrap(), Some(material));
                            }
                        }
                    }
                }
            }
        }
    }

    /// Atomically select the current fields for all materials of a shader.
    pub fn set_shader_resources(&mut self, shader: ShaderId, ids: &[Id]) -> Result<(), SceneError> {
        let shader = self
            .shaders
            .slots
            .get_mut(shader)
            .ok_or(SceneError::UnknownShader)?;
        Inputs::replace(shader.inputs.as_deref_mut(), ids, &self.fields)
    }

    /// Replace all current fragment inputs, retaining their registered kinds.
    pub fn set_glow_shader_resources(
        &mut self,
        id: crate::GlowShaderId,
        ids: &[Id],
    ) -> Result<(), SceneError> {
        let shader = self
            .glow_shaders
            .slots
            .get_mut(id)
            .ok_or(SceneError::UnknownGlowShader)?;
        Inputs::replace(shader.inputs.as_deref_mut(), ids, &self.fields)
    }
    /// Atomically select the current fields for an HDR effect.
    pub fn set_hdr_effect_resources(
        &mut self,
        effect: HdrEffectId,
        ids: &[Id],
    ) -> Result<(), SceneError> {
        let effect = self
            .hdr_effects
            .slots
            .get_mut(effect)
            .ok_or(SceneError::UnknownHdrEffect)?;
        Inputs::replace(effect.inputs.as_deref_mut(), ids, &self.fields)
    }

    pub(super) fn validate_program(
        &self,
        program: ShaderProgram,
        usage: Usage,
    ) -> Result<Program, SceneError> {
        let ShaderProgram {
            mut source,
            resources: ids,
        } = program;
        let kinds = ids
            .iter()
            .map(|&id| self.fields.get(id).map(Field::kind))
            .collect::<Result<Vec<_>, _>>()?;
        let device = self.materials.device();
        let validated = shader::validate(&mut source.wgsl, usage, &kinds, &device.limits())?;
        let inputs = (!ids.is_empty()).then(|| {
            let layout = resources::layout(device, usage, &validated.inputs);
            let slots = ids
                .into_iter()
                .zip(validated.inputs)
                .map(|(current, input)| Slot {
                    current,
                    input,
                    committed: None,
                    rendered: None,
                    reset: false,
                })
                .collect();
            Box::new(Inputs {
                layout,
                materials: Vec::new(),
                slots,
                groups: Vec::new(),
                separate_first: false,
                revision: 0,
                rendered_users: 0,
                committed_users: 0,
                marked: false,
                plans_ocean_motion: false,
                usage,
                applied: None,
            })
        });
        Ok(Program {
            source,
            layout: validated.layout,
            reads_time: validated.reads_time,
            vertex_reads_time: validated.vertex_reads_time,
            reads_sun: validated.reads_sun,
            may_coat: validated.may_coat,
            reads_volume_path: validated.reads_volume_path,
            inputs,
        })
    }

    /// Probe captures can precede frame preparation. Bind current fields
    /// without creating or advancing a submission snapshot.
    pub(crate) fn prepare_capture_inputs(&mut self) {
        self.select_water_inputs(false);
        // The capture selected its own surface. Forget the trial so only a
        // real frame can promote it, keeping the binding for all six faces.
        for field in &mut self.oceans {
            field.trial = None;
        }
        self.shaders.for_inputs(Inputs::select);
    }

    /// A discarded compile pass cannot become the next submission.
    pub(crate) fn discard_plan(&mut self) {
        self.frame.open = None;
        for field in &mut self.oceans {
            field.trial = None;
        }
        for field in &mut self.water {
            field.trial = None;
        }
        self.select_water_inputs(false);
        self.select_ocean_inputs(false);
        self.shaders.for_inputs(Inputs::discard);
    }

    /// Prepare a shared effect once, even when several views apply it.
    pub(crate) fn prepare_effect_inputs(&mut self, id: HdrEffectId, attempt: u64) {
        self.hdr_effects.prepare(id, attempt);
    }
    pub(super) fn finish_effect_inputs(&mut self, attempt: u64) {
        self.hdr_effects.finish(attempt);
        self.glow_shaders.finish(attempt);
    }
    /// Shared across views. A flat ocean borrows the object buffer even for HDR.
    pub(crate) fn input_group<'a>(
        &'a self,
        inputs: &'a Inputs,
        first: bool,
    ) -> &'a wgpu::BindGroup {
        &inputs.groups[usize::from(first && inputs.separate_first)]
            .get_or_init(|| self.build_input_group(inputs, first, &self.bound))
            .group
    }

    fn build_input_group(
        &self,
        inputs: &Inputs,
        first: bool,
        buffers: &[wgpu::Buffer; 4],
    ) -> Cached {
        let mut entries = Vec::new();
        if matches!(inputs.usage, Usage::Material(_)) {
            for binding in [
                group1::OBJECTS,
                group1::SCENE_SOURCE,
                group1::OBJECT_SHADER_DATA,
            ] {
                entries.push(BindGroupEntry {
                    binding,
                    resource: buffers[binding as usize].as_entire_binding(),
                });
            }
        }
        let mut ids = Vec::new();
        for (binding, id) in inputs.bindings(first) {
            entries.push(BindGroupEntry {
                binding,
                resource: self.fields.get(id).unwrap().binding(&self.bound[0]),
            });
            ids.push(id);
        }
        let group = self
            .materials
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("game shader inputs"),
                layout: &inputs.layout,
                entries: &entries,
            });

        Cached { ids, group }
    }

    pub(crate) fn retain_scatter_groups(
        &self,
        material: crate::MaterialId,
        cache: &mut Vec<(wgpu::BindGroup, wgpu::BindGroup)>,
    ) {
        let inputs = self
            .drawn_material(material)
            .values
            .shader
            .and_then(|s| self.shaders.get(s.shader).unwrap().inputs.as_deref());
        // Follow the shader's actual history slots. Evict bindings as soon
        // as a resource is retired or the scene's source buffer changes.
        cache.retain(|(old, _)| {
            inputs.map_or(old == &self.scene_group, |i| {
                i.groups
                    .iter()
                    .any(|slot| slot.get().is_some_and(|g| g.group == *old))
            })
        });
    }

    pub(crate) fn scatter_group(
        &self,
        material: crate::MaterialId,
        placements: &wgpu::Buffer,
        params: &wgpu::Buffer,
        cache: &mut Vec<(wgpu::BindGroup, wgpu::BindGroup)>,
    ) {
        let m = self.drawn_material(material);
        let first = !m.has_shader_history();
        let inputs = m
            .values
            .shader
            .and_then(|s| self.shaders.get(s.shader).unwrap().inputs.as_deref());
        let ordinary = inputs.map_or(&self.scene_group, |i| self.input_group(i, first));
        if let Some(index) = cache.iter().position(|(old, _)| old == ordinary) {
            cache.swap(0, index);
            return;
        }
        let buffers = [
            placements.clone(),
            self.bound[1].clone(),
            self.bound[2].clone(),
            params.clone(),
        ];
        let group = match inputs {
            Some(i) => self.build_input_group(i, first, &buffers).group,
            None => super::scene_group(self.materials.device(), &self.scene_layout, &buffers),
        };
        cache.insert(0, (ordinary.clone(), group));
    }
}
