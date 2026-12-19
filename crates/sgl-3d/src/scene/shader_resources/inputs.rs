//! Material history and shared fragment input caches.
use super::{Fields, MAX_GROUPS};
use crate::ShaderResourceId as Id;
use crate::scene::SceneError;
use crate::shader::{ShaderError, ShaderParamsLayout};
use crate::shading::shader::resources::{Input, Kind, Usage};
use std::sync::OnceLock;

pub(in crate::scene) struct Program {
    pub source: crate::ShaderSource,
    pub layout: ShaderParamsLayout,
    pub reads_time: bool,
    pub vertex_reads_time: bool,
    pub reads_sun: bool,
    pub may_coat: bool,
    pub reads_volume_path: bool,
    pub inputs: Option<Box<Inputs>>,
}

pub(super) struct Slot {
    pub(super) input: Input,
    pub(super) current: Id,
    // An overwrite clears just the no-longer-readable identity. The
    // revision of the attempt itself remains for temporal rejection.
    pub(super) committed: Option<Id>,
    pub(super) rendered: Option<Id>,
    pub(super) reset: bool,
}

impl Slot {
    pub(super) fn previous(&self) -> Option<Id> {
        if self.reset { None } else { self.committed }
    }
}

pub(super) struct Cached {
    pub(super) ids: Vec<Id>,
    pub(super) group: wgpu::BindGroup,
}

pub(crate) struct Inputs {
    pub layout: wgpu::BindGroupLayout,
    pub(in crate::scene) materials: Vec<crate::MaterialId>,
    pub(super) slots: Vec<Slot>,
    // Most recently selected first. Slot 1 is reserved only while a new
    // material needs different previous bindings from established users.
    pub(super) groups: Vec<OnceLock<Cached>>,
    pub(super) separate_first: bool,
    pub revision: u64,
    // Attachments append in order. Each snapshot belongs to the prefix
    // already attached when it was taken, even across post-submit edits.
    pub(super) rendered_users: usize,
    pub(super) committed_users: usize,
    pub(super) marked: bool,
    pub(super) plans_ocean_motion: bool,
    pub(super) usage: Usage,
    // Only an active fragment program holds an attempt.
    pub(super) applied: Option<u64>,
}

impl Inputs {
    pub(in crate::scene) fn check_modifiers(
        &self,
        limits: &wgpu::Limits,
        modifiers: crate::shading::material::Modifiers,
    ) -> Result<(), ShaderError> {
        crate::shading::shader::resources::check_limits(
            self.usage,
            self.slots.iter().map(|s| s.input),
            limits,
            modifiers,
        )
    }

    pub(super) fn uses(&self, id: Id) -> bool {
        self.slots.iter().any(|s| {
            s.current == id
                || (s.input.vertex() && (s.committed == Some(id) || s.rendered == Some(id)))
        })
    }

    pub(in crate::scene) fn evict(&mut self, id: Id) {
        self.groups
            .retain(|group| !group.get().is_some_and(|g| g.ids.contains(&id)));
    }

    pub(in crate::scene) fn clear_groups(&mut self) {
        // Scene buffers can grow between selection and encoding. Keep the
        // selected slots available for lazy recreation in that same frame.
        for group in &mut self.groups {
            group.take();
        }
    }

    pub(in crate::scene) fn detach(&mut self, material: crate::MaterialId) {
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

    pub(super) fn replace(
        inputs: Option<&mut Self>,
        ids: &[Id],
        fields: &Fields,
    ) -> Result<(), SceneError> {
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
            inputs.revision = crate::scene::next_generation();
        }
        Ok(())
    }

    pub(super) fn written(&mut self, id: Id) {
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
            self.revision = crate::scene::next_generation();
        }
    }

    pub(super) fn lost(&self) -> bool {
        self.committed_users > 0
            && self
                .slots
                .iter()
                .any(|s| s.input.vertex() && s.previous().is_none())
    }

    /// Recoverable displacement has real motion. Surface changes and lost
    /// vertex history additionally need the local temporal mask.
    pub(crate) fn rejects(&self, triplanar: bool) -> bool {
        self.lost()
            || self.slots.iter().any(|s| {
                let shades = s.input.shades || (triplanar && s.input.vertex());
                shades
                    && ((self.plans_ocean_motion && s.input.kind == Kind::Ocean)
                        || (self.committed_users > 0 && s.previous() != Some(s.current)))
            })
    }

    pub(super) fn bindings(&self, first: bool) -> impl Iterator<Item = (u32, Id)> + '_ {
        self.slots.iter().flat_map(move |s| {
            let previous = if first {
                s.current
            } else {
                s.previous().unwrap_or(s.current)
            };
            std::iter::once((s.input.binding, s.current))
                .chain(s.input.vertex().then_some((s.input.binding + 1, previous)))
        })
    }

    /// Two independently alternating fields can need 4 × 4 pairs. Grow
    /// lazily up to that working set, then recycle the least recent slot.
    pub(super) fn select_group(&mut self, first: bool) {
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

    pub(super) fn select(&mut self) {
        self.select_group(false);
        self.separate_first = self.committed_users < self.materials.len()
            && self
                .slots
                .iter()
                .any(|s| s.input.vertex() && s.previous().is_some_and(|id| id != s.current));
        if self.separate_first {
            self.select_group(true);
        }
    }

    pub(super) fn discard(&mut self) {
        self.plans_ocean_motion = false;
        self.rendered_users = 0;
        for s in &mut self.slots {
            s.rendered = None;
            s.reset = false;
        }
    }

    pub(super) fn begin(&mut self) {
        self.select();
        self.rendered_users = self.materials.len();
        for s in &mut self.slots {
            s.rendered = Some(s.current);
        }
    }

    pub(in crate::scene) fn finish(&mut self) {
        if self.rendered_users > 0 {
            self.committed_users = std::mem::take(&mut self.rendered_users);
            self.marked = false;
            for s in &mut self.slots {
                s.committed = s.rendered.take();
                s.reset = false;
            }
        }
    }
}

impl<I: crate::content::identity::Identity> crate::scene::hdr_effects::FragmentPrograms<I> {
    pub(in crate::scene) fn prepare(&mut self, id: I, attempt: u64) {
        let Some(inputs) = self.slots.get_mut(id).unwrap().inputs.as_deref_mut() else {
            return;
        };
        if inputs.applied == Some(attempt) {
            return;
        }
        if inputs.applied.is_none() {
            self.active.push(id);
        }
        inputs.applied = Some(attempt);
        inputs.select_group(false);
    }

    pub(super) fn finish(&mut self, attempt: u64) {
        self.active.retain(|&id| {
            let inputs = self.slots.get_mut(id).unwrap().inputs.as_mut().unwrap();
            if inputs.applied == Some(attempt) {
                return true;
            }
            inputs.applied = None;
            inputs.groups.clear();
            false
        });
    }
}

impl super::Scene {
    // A water handle names both allocations. Resolve new bindings too,
    // including a program attached while a field was paused on its other half.
    pub(crate) fn select_water_inputs(&mut self, render: bool) {
        for field in &self.water {
            let trial = field.trial.as_ref().filter(|_| render);
            let current = field.ids[trial.map_or(field.current.surface, |t| t.state.surface)];
            select_field(
                &mut self.shaders,
                self.hdr_effects
                    .modules_mut()
                    .chain(self.glow_shaders.modules_mut()),
                &field.ids,
                current,
                trial.is_some_and(|t| t.reset),
                false,
            );
        }
    }

    pub(in crate::scene) fn select_ocean_inputs(&mut self, render: bool) {
        for field in &mut self.oceans {
            let snapshot = if render { field.trial } else { field.committed };
            let current = field.ids[if render {
                field.target()
            } else {
                field.current
            }];
            let changed = field.selected != snapshot;
            field.selected = snapshot;
            select_field(
                &mut self.shaders,
                self.hdr_effects
                    .modules_mut()
                    .chain(self.glow_shaders.modules_mut()),
                &field.ids,
                current,
                false,
                changed,
            );
        }
    }

    // Plan the first animated frame even on first use, before there
    // are two distinct surfaces. Actual pauses need no temporal mask.
    pub(crate) fn plan_ocean_motion(&mut self) {
        self.shaders.for_inputs(|i| i.plans_ocean_motion = true);
    }
}

fn select_field<'a>(
    shaders: &mut crate::scene::shaders::Shaders,
    effects: impl Iterator<Item = &'a mut crate::scene::hdr_effects::FragmentModule>,
    ids: &[Id],
    current: Id,
    reset: bool,
    changed: bool,
) {
    let select = |inputs: &mut Inputs| {
        for slot in &mut inputs.slots {
            // Reset invalidates this attempt's previous binding only.
            // A plan or an abandoned attempt cannot erase history.
            if slot.committed.is_some_and(|id| ids.contains(&id)) {
                slot.reset = reset;
            }
            if ids.contains(&slot.current) && (slot.current != current || changed) {
                slot.current = current;
                inputs.revision = crate::scene::next_generation();
            }
        }
    };
    shaders.for_inputs(select);
    for effect in effects {
        if let Some(inputs) = &mut effect.inputs {
            select(inputs);
        }
    }
}

// A temporary binding key or a cloned history list would allocate even
// with every GPU object cached. Measure just the scene work and lookups,
// excluding wgpu's command encoder and the driver's allocations.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn alternating_input_snapshots_allocate_nothing_after_warmup() {
    use crate::scene::Scene;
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
    use crate::scene::Scene;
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
