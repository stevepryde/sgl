//! Game-owned allocations, shared by handle like Bevy 9d12036's
//! examples/shader/storage_buffer.rs (MIT). SGL binds them read-only.
//! The scene snapshots identities, never copies the underlying fields.
use super::{Scene, SceneError, slots::Slots};
use crate::shader::{ShaderError, ShaderParamsLayout};
use crate::shading::{
    bind::group1,
    shader::{
        self,
        resources::{self, Input, Kind, Usage},
    },
};
use crate::{HdrEffectId, ShaderId, ShaderProgram, ShaderResourceId as Id};
use std::sync::OnceLock;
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
    Texture(Dim, wgpu::TextureView),
    Buffer(wgpu::Buffer),
}

impl Field {
    fn kind(&self) -> Kind {
        match self {
            Self::Texture(dim, _) => Kind::Texture(*dim),
            Self::Buffer(_) => Kind::Buffer,
        }
    }
    fn binding(&self) -> BindingResource<'_> {
        match self {
            Self::Texture(_, v) => BindingResource::TextureView(v),
            Self::Buffer(b) => b.as_entire_binding(),
        }
    }
}

#[derive(Default)]
pub(super) struct Fields {
    slots: Slots<Id, Field>,
}

impl Fields {
    pub(super) fn velocity(&self, id: Id) -> Result<&wgpu::TextureView, SceneError> {
        match self.get(id)? {
            Field::Texture(Dim::D3, view) => Ok(view),
            _ => Err(SceneError::InvalidShaderResource(
                "particle velocity requires a 3D texture",
            )),
        }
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
        effects: impl Iterator<Item = HdrEffectId>,
    ) -> bool {
        if self.fields.slots.is_empty() {
            return false;
        }
        let materials = self
            .shaders
            .active
            .iter()
            .filter_map(|&id| self.shaders.get(id).unwrap().inputs.as_deref());
        let effects = effects.filter_map(|id| self.hdr_effects.get(id).ok()?.inputs.as_deref());
        materials.chain(effects).any(|inputs| {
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

    /// Unregister an allocation after its last consumer and vertex history
    /// have let it go. Evicts any dormant alternating group that held it.
    pub fn remove_shader_resource(&mut self, id: Id) -> Result<(), SceneError> {
        self.fields.get(id)?;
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
            .as_ref()
            .is_some_and(|pool| pool.field == Some(id))
            || shaders.chain(effects).any(|i| i.uses(id))
        {
            return Err(SceneError::ShaderResourceInUse);
        }
        for (_, s) in self.shaders.slots.iter_mut() {
            if let Some(i) = &mut s.inputs {
                i.evict(id)
            }
        }
        for (_, e) in self.hdr_effects.slots.iter_mut() {
            if let Some(i) = &mut e.inputs {
                i.evict(id)
            }
        }
        self.fields.slots.remove(id);
        Ok(())
    }

    /// Report a write before the next render, even when the next binding
    /// will differ. An overwritten submitted allocation cannot be sampled
    /// as its old self, including after an abandoned attempt.
    pub fn shader_resource_written(&mut self, id: Id) -> Result<(), SceneError> {
        self.fields.get(id)?;
        self.shaders.for_inputs(|inputs| inputs.written(id));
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
                && inputs.slots.iter().any(|s| s.committed.is_none())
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
                usage,
                applied: None,
            })
        });
        Ok(Program {
            source,
            layout: validated.layout,
            reads_time: validated.reads_time,
            may_coat: validated.may_coat,
            reads_volume_path: validated.reads_volume_path,
            inputs,
        })
    }

    /// Probe captures can precede frame preparation. Bind current fields
    /// without creating or advancing a submission snapshot.
    pub(crate) fn prepare_capture_inputs(&mut self) {
        self.shaders.for_inputs(Inputs::select);
    }

    /// A discarded compile pass cannot become the next submission.
    pub(crate) fn discard_plan(&mut self) {
        self.frame.open = None;
        self.shaders.for_inputs(Inputs::discard);
    }

    /// Prepare a shared effect once, even when several views apply it.
    pub(crate) fn prepare_effect_inputs(&mut self, id: HdrEffectId, attempt: u64) {
        let effects = &mut self.hdr_effects;
        let Some(inputs) = effects.slots.get_mut(id).unwrap().inputs.as_deref_mut() else {
            return;
        };
        if inputs.applied == Some(attempt) {
            return;
        }
        if inputs.applied.is_none() {
            effects.active.push(id);
        }
        inputs.applied = Some(attempt);
        inputs.select_group(false);
    }

    /// Retire each unused cache once, after all views have had their turn.
    pub(super) fn finish_effect_inputs(&mut self, attempt: u64) {
        let effects = &mut self.hdr_effects;
        effects.active.retain(|&id| {
            let inputs = effects.slots.get_mut(id).unwrap().inputs.as_mut().unwrap();
            if inputs.applied == Some(attempt) {
                return true;
            }
            inputs.applied = None;
            inputs.groups.clear();
            false
        });
    }

    /// Shared across views; an HDR effect takes none of the scene buffers.
    pub(crate) fn input_group<'a>(
        &'a self,
        inputs: &'a Inputs,
        first: bool,
    ) -> &'a wgpu::BindGroup {
        &inputs.groups[usize::from(first && inputs.separate_first)]
            .get_or_init(|| {
                let mut entries = Vec::new();
                if inputs.usage != Usage::Effect {
                    for binding in [
                        group1::OBJECTS,
                        group1::SCENE_SOURCE,
                        group1::OBJECT_SHADER_DATA,
                    ] {
                        entries.push(BindGroupEntry {
                            binding,
                            resource: self.bound[binding as usize].as_entire_binding(),
                        });
                    }
                }
                let mut ids = Vec::new();
                for (binding, id) in inputs.bindings(first) {
                    entries.push(BindGroupEntry {
                        binding,
                        resource: self.fields.get(id).unwrap().binding(),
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
            })
            .group
    }
}

pub(super) struct Program {
    pub source: crate::ShaderSource,
    pub layout: ShaderParamsLayout,
    pub reads_time: bool,
    pub may_coat: bool,
    pub reads_volume_path: bool,
    pub inputs: Option<Box<Inputs>>,
}

struct Slot {
    input: Input,
    current: Id,
    // An overwrite clears just the no-longer-readable identity. The
    // revision of the attempt itself remains for temporal rejection.
    committed: Option<Id>,
    rendered: Option<Id>,
}

struct Cached {
    ids: Vec<Id>,
    group: wgpu::BindGroup,
}

pub(crate) struct Inputs {
    pub layout: wgpu::BindGroupLayout,
    pub(super) materials: Vec<crate::MaterialId>,
    slots: Vec<Slot>,
    // Most recently selected first. Slot 1 is reserved only while a new
    // material needs different previous bindings from established users.
    groups: Vec<OnceLock<Cached>>,
    separate_first: bool,
    pub revision: u64,
    // Attachments append in order. Each snapshot belongs to the prefix
    // already attached when it was taken, even across post-submit edits.
    rendered_users: usize,
    committed_users: usize,
    marked: bool,
    usage: Usage,
    // Only an effect in HdrEffects::active holds an attempt.
    applied: Option<u64>,
}

impl Inputs {
    fn uses(&self, id: Id) -> bool {
        self.slots.iter().any(|s| {
            s.current == id
                || (s.input.vertex() && (s.committed == Some(id) || s.rendered == Some(id)))
        })
    }

    fn evict(&mut self, id: Id) {
        self.groups
            .retain(|group| !group.get().is_some_and(|g| g.ids.contains(&id)));
    }

    pub(super) fn clear_groups(&mut self) {
        // Scene buffers can grow between selection and encoding. Keep the
        // selected slots available for lazy recreation in that same frame.
        for group in &mut self.groups {
            group.take();
        }
    }

    pub(super) fn detach(&mut self, material: crate::MaterialId) {
        let index = self
            .materials
            .iter()
            .position(|&id| id == material)
            .unwrap();
        self.materials.remove(index);
        if index < self.rendered_users {
            self.rendered_users -= 1;
            if self.rendered_users == 0 {
                self.discard();
            }
        }
        if index < self.committed_users {
            self.committed_users -= 1;
            if self.committed_users == 0 {
                self.marked = false;
                for slot in &mut self.slots {
                    slot.committed = None;
                }
            }
        }
        if self.committed_users == 0 {
            self.groups.clear();
        }
    }

    fn replace(inputs: Option<&mut Self>, ids: &[Id], fields: &Fields) -> Result<(), SceneError> {
        let expected = inputs.as_ref().map_or(0, |i| i.slots.len());
        if ids.len() != expected {
            return Err(SceneError::ShaderInputCount {
                expected,
                given: ids.len(),
            });
        }
        let Some(inputs) = inputs else { return Ok(()) };
        for (slot, (&id, s)) in ids.iter().zip(&inputs.slots).enumerate() {
            if fields.get(id)?.kind() != s.input.kind {
                return Err(ShaderError::Input {
                    slot,
                    reason: "replacement must match the registered buffer or texture dimension",
                }
                .into());
            }
        }
        if !ids
            .iter()
            .copied()
            .eq(inputs.slots.iter().map(|s| s.current))
        {
            for (s, &id) in inputs.slots.iter_mut().zip(ids) {
                s.current = id;
            }
            inputs.revision = super::next_generation();
        }
        Ok(())
    }

    fn written(&mut self, id: Id) {
        let mut changed = false;
        for s in &mut self.slots {
            if s.committed == Some(id) {
                s.committed = None;
            }
            if s.rendered == Some(id) {
                s.rendered = None;
            }
            changed |= s.current == id;
        }
        if changed {
            self.revision = super::next_generation();
        }
    }

    fn lost(&self) -> bool {
        self.committed_users > 0
            && self
                .slots
                .iter()
                .any(|s| s.input.vertex() && s.committed.is_none())
    }

    /// Recoverable displacement has real motion. Surface changes and lost
    /// vertex history additionally need the local temporal mask.
    pub(crate) fn rejects(&self) -> bool {
        self.lost()
            || (self.committed_users > 0
                && self
                    .slots
                    .iter()
                    .any(|s| s.input.shades && s.committed != Some(s.current)))
    }

    fn bindings(&self, first: bool) -> impl Iterator<Item = (u32, Id)> + '_ {
        let lost = first || self.lost();
        self.slots.iter().flat_map(move |s| {
            let previous = if lost {
                s.current
            } else {
                s.committed.unwrap_or(s.current)
            };
            std::iter::once((s.input.binding, s.current))
                .chain(s.input.vertex().then_some((s.input.binding + 1, previous)))
        })
    }

    /// Two independently alternating fields can need 4 × 4 pairs. Grow
    /// lazily up to that working set, then recycle the least recent slot.
    fn select_group(&mut self, first: bool) {
        const MAX_GROUPS: usize = 16;
        let target = usize::from(first);
        let mut empty = None;
        for (index, slot) in self.groups.iter().enumerate().skip(target) {
            if let Some(group) = slot.get() {
                if group
                    .ids
                    .iter()
                    .copied()
                    .eq(self.bindings(first).map(|(_, id)| id))
                {
                    self.groups[target..=index].rotate_right(1);
                    return;
                }
            } else {
                empty = Some(index);
            }
        }
        let index = empty.unwrap_or_else(|| {
            if self.groups.len() < MAX_GROUPS {
                self.groups.push(OnceLock::new());
            } else {
                self.groups.last_mut().unwrap().take();
            }
            self.groups.len() - 1
        });
        self.groups[target..=index].rotate_right(1);
    }

    fn select(&mut self) {
        self.select_group(false);
        self.separate_first = self.committed_users < self.materials.len()
            && !self.lost()
            && self
                .slots
                .iter()
                .any(|s| s.input.vertex() && s.committed.is_some_and(|id| id != s.current));
        if self.separate_first {
            self.select_group(true);
        }
    }

    fn discard(&mut self) {
        self.rendered_users = 0;
        for s in &mut self.slots {
            s.rendered = None;
        }
    }

    fn begin(&mut self) {
        self.select();
        self.rendered_users = self.materials.len();
        for s in &mut self.slots {
            s.rendered = Some(s.current);
        }
    }

    pub(super) fn finish(&mut self) {
        if self.rendered_users > 0 {
            self.committed_users = std::mem::take(&mut self.rendered_users);
            self.marked = false;
            for s in &mut self.slots {
                s.committed = s.rendered.take();
            }
        }
    }
}

// A temporary binding key or a cloned history list would allocate even
// with every GPU object cached. Measure just the scene work and lookups,
// excluding wgpu's command encoder and the driver's allocations.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn alternating_input_snapshots_allocate_nothing_after_warmup() {
    use crate::test_support;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let material = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .materials[0];
    let (shader, fields) = test_support::field_shader(&device, &mut scene);
    test_support::set_shader(&mut scene, &queue, material, (shader, 0.5));
    // Commit the material's initial parameter block just as a submitted
    // frame does, before isolating the input-selection path.
    scene.materials.prepare_frame(&queue, &scene.rays);
    scene.materials.finish_frame();
    let mut frame = |next| {
        scene.begin_shader_inputs();
        let inputs = scene
            .shaders
            .get(shader)
            .unwrap()
            .inputs
            .as_deref()
            .unwrap();
        std::hint::black_box(scene.input_group(inputs, false));
        if next != inputs.slots[0].current {
            scene.shader_resource_written(next).unwrap();
        }
        scene.set_shader_resources(shader, &[next]).unwrap();
        scene.shaders.for_inputs(Inputs::finish);
    };
    let mut cycle = || {
        for next in [fields[0], fields[1], fields[1], fields[0]] {
            frame(next);
        }
    };
    cycle();
    cycle();
    let allocations = test_support::allocations(cycle);
    assert_eq!(allocations, 0);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn a_new_material_does_not_pin_the_departed_materials_vertex_history() {
    use crate::test_support;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let ids = scene
        .add_materials(
            &device,
            &queue,
            &[Default::default(), Default::default()],
            &[],
        )
        .unwrap();
    let plain = scene.material(ids[0]).unwrap();
    let (shader, [a, b]) = test_support::field_shader(&device, &mut scene);
    test_support::set_shader(&mut scene, &queue, ids[0], (shader, 0.5));
    scene.test_frame(&device, &queue);
    test_support::set_shader(&mut scene, &queue, ids[1], (shader, 0.5));
    scene.set_material(&queue, ids[0], plain).unwrap();
    scene.set_shader_resources(shader, &[b]).unwrap();
    scene.remove_shader_resource(a).unwrap();
}
