//! Instances: each one's state, mobility, private motion
//! history and deformation, its object record and its ray entry, with the
//! `Scene` operations that add, read, change and remove them.
use super::candidates::Taken;
use super::deformation::InstanceDeformation;
use super::models::Model;
use super::objects::{Objects, ShaderData};
use super::origin::translated;
use super::rays::instances::RayInstances;
use super::shadow_clusters::PosedClusters;
use super::slots::Slots;
use super::static_edits::posed_bounds;
use super::{Scene, SceneError};
use crate::content::identity::{Identity, InstanceId, ModelId};
use crate::content::instance::{InstanceState, Mobility};
use crate::content::material::{AlphaMode, MaterialOverride, SurfaceMaterial};
use crate::shading::uniforms::{
    OBJECT_CAPTURE_VISIBLE, OBJECT_DDGI, OBJECT_DEFORMING, OBJECT_HAS_OVERRIDE,
    OBJECT_NO_GI_EMISSION, OBJECT_OVERRIDE_BLENDED, OBJECT_PREVIOUS_MIRRORED, OBJECT_STATIC,
    OBJECT_VISIBLE, ObjectUniform, object_mirrored,
};
use glam::{Mat4, Vec3};

pub(crate) struct Instance {
    pub state: InstanceState,
    pub mobility: Mobility,
    /// A static instance's caster clusters' and groups' world bounds, in
    /// its model's mesh order, which local-light shadow faces test; empty
    /// for a moving instance, which they test whole.
    pub casters: Vec<PosedClusters>,
    /// Its pose and model in the last submitted frame, when it was visible
    /// in it: a moving instance's motion is measured from it.
    drawn: Option<(Mat4, ModelId)>,
    pub(super) coverage: super::footprints::CoverageHistory,
    /// Its written record's motion is from before the last submitted frame.
    stale: bool,
    /// Its pose of its model's deformation, when the model deforms.
    pub deformation: Option<InstanceDeformation>,
    pub displaced: Option<Box<super::rays::displaced::Positions>>,
    /// What it changes of the materials its model draws with
    /// (`Scene::set_instance_material_override`), which its object record
    /// carries to the camera, the casters and the rays; none for the
    /// materials as they are.
    pub material_override: Option<MaterialOverride>,
    /// Per-instance 8-bit surface mask (`Scene::set_instance_effect_mask`),
    /// carried in the object record for HDR effects; zero by default.
    pub effect_mask: u8,
    /// The data its materials' shaders read (`Scene::set_instance_shader_data`),
    /// and as it was in the last submitted frame, none before it was in one.
    pub shader_data: [f32; 4],
    submitted_shader_data: Option<[f32; 4]>,
    /// Its written shader data's last submitted frame's is from before the
    /// last submitted frame.
    shader_stale: bool,
    /// What the frame being rendered draws of it, which a finished frame
    /// commits; none when it was added since the frame began, or when it
    /// was not active when it began.
    rendered: Option<Shown>,
    /// Whether it is among `Instances::active`.
    active: bool,
}

/// What a frame draws of an instance (`Scene::begin_frame`).
#[derive(Clone, Copy)]
struct Shown {
    pose: Mat4,
    model: ModelId,
    visible: bool,
    shader_data: [f32; 4],
}

impl Instance {
    fn new(
        state: InstanceState,
        mobility: Mobility,
        model: &Model,
        deformation: Option<InstanceDeformation>,
    ) -> Self {
        let mut instance = Self {
            state,
            mobility,
            casters: Vec::new(),
            drawn: None,
            coverage: Default::default(),
            stale: false,
            deformation,
            displaced: None,
            material_override: None,
            effect_mask: 0,
            shader_data: [0.; 4],
            submitted_shader_data: None,
            shader_stale: false,
            rendered: None,
            active: false,
        };
        instance.pose_casters(model);
        instance
    }

    /// Places a static instance's caster bounds at its pose on `model`, its
    /// model's current geometry.
    fn pose_casters(&mut self, model: &Model) {
        if self.mobility == Mobility::Static {
            self.casters = model.caster_bounds(self.state.pose);
        }
    }

    /// Its object record's bits: static, `visible`, `capture_visible` and
    /// deforming, which the GPU draw lists' cull reads, and whether it has
    /// a material override and that override fades it, which every reader
    /// of its materials does.
    pub fn flags(&self) -> u32 {
        let bit = |on: bool, bit: u32| if on { bit } else { 0 };
        bit(self.mobility == Mobility::Static, OBJECT_STATIC)
            | bit(self.gi_visible(), OBJECT_DDGI)
            | bit(self.state.visible, OBJECT_VISIBLE)
            | bit(self.state.capture_visible, OBJECT_CAPTURE_VISIBLE)
            | bit(self.deformation.is_some(), OBJECT_DEFORMING)
            | bit(self.material_override.is_some(), OBJECT_HAS_OVERRIDE)
            | bit(self.fades(), OBJECT_OVERRIDE_BLENDED)
            | bit(
                self.material_override
                    .is_some_and(|over| !over.emits_into_gi),
                OBJECT_NO_GI_EMISSION,
            )
            | object_mirrored(self.state.pose)
            | bit(
                object_mirrored(self.previous_pose()) != 0,
                OBJECT_PREVIOUS_MIRRORED,
            )
    }

    pub(crate) fn gi_visible(&self) -> bool {
        self.state.capture_visible && self.mobility.contributes_to_gi()
    }

    /// Whether its material override fades it (`MaterialOverride::fades`).
    pub fn fades(&self) -> bool {
        self.material_override.is_some_and(|over| over.fades())
    }

    /// Raster blends include faded opaque surfaces. Masked surfaces stay
    /// masked. Ray coverage separately admits blends with a ray cutoff.
    pub fn draws_blended(&self, material: &SurfaceMaterial) -> bool {
        material.blended() || (self.fades() && material.alpha == AlphaMode::Opaque)
    }

    /// What its casters take of its material override: whether it fades
    /// it, which takes its opaque meshes out of every shadow, and, where
    /// `model` has a masked mesh, the override itself, whose alpha that
    /// mesh's cut-out takes and all of which its material's shader may read.
    pub fn cast_override(&self, model: &Model) -> (bool, Option<MaterialOverride>) {
        let masked = model.ray_class == super::ray_class::RayClass::Masked;
        (self.fades(), self.material_override.filter(|_| masked))
    }

    /// Whether the next frame measures a moving instance's motion from a
    /// pose of `model`, however the frame being rendered ends: the last
    /// finished frame showed it with `model`, and the frame being rendered,
    /// if one is, draws it shown with `model` too, since finishing that frame
    /// makes its record the pose motion is measured from (F-13).
    fn last_pose_applies(&self, model: ModelId) -> bool {
        self.mobility.is_moving()
            && self.drawn.is_some_and(|(_, drawn)| drawn == model)
            && self
                .rendered
                .is_none_or(|shown| shown.visible && shown.model == model)
    }

    /// Whether it is visible with `model` now.
    fn shows(&self, model: ModelId) -> bool {
        self.state.visible && self.state.model == model
    }

    /// The pose motion is measured from: a moving instance's pose in the
    /// last submitted frame while that pose applies, else its current pose,
    /// which writes no motion.
    fn previous_pose(&self) -> Mat4 {
        match (self.mobility.is_moving(), self.drawn) {
            (true, Some((pose, model))) if model == self.state.model => pose,
            _ => self.state.pose,
        }
    }

    /// Bounds from the last finished frame (`drawn`).
    pub(super) fn drawn_departures(
        &self,
        material: Option<crate::MaterialId>,
    ) -> impl Iterator<Item = super::footprints::Departure> {
        self.coverage
            .old_marks(self.drawn.map(|(pose, _)| pose), material)
    }

    /// Bounds from the currently in-flight frame (`rendered`, falling back to
    /// `drawn` when the instance was already settled before `begin_frame`).
    pub(super) fn rendered_departures(
        &self,
        material: Option<crate::MaterialId>,
    ) -> impl Iterator<Item = super::footprints::Departure> {
        let rendered = match self.rendered {
            Some(shown) => shown.visible.then_some(shown.pose),
            None => self.drawn.map(|(pose, _)| pose),
        };
        self.coverage.new_marks(rendered, material)
    }

    /// Its object record.
    fn record(&self) -> ObjectUniform {
        let [deformed_positions, previous_positions, deformed_normals] = self
            .deformation
            .as_ref()
            .map_or([0; 3], |deformation| deformation.record);
        // Read only under `OBJECT_HAS_OVERRIDE`.
        let over = self.material_override.unwrap_or_default();
        let [red, green, blue] = over.tint;
        ObjectUniform {
            model: self.state.pose.to_cols_array_2d(),
            previous_model: self.previous_pose().to_cols_array_2d(),
            flags: self.flags(),
            deformed_positions,
            previous_positions,
            deformed_normals,
            override_tint: [red, green, blue, over.applied_alpha()],
            override_emission: over.emissive,
            effect_mask: u32::from(self.effect_mask),
        }
    }

    /// Its shader data, this frame's and the last submitted frame's, from
    /// which its shaders' motion is measured: this frame's before it was in
    /// one.
    fn shader_record(&self) -> ShaderData {
        [
            self.shader_data,
            self.submitted_shader_data.unwrap_or(self.shader_data),
        ]
    }

    /// Whether a frame would neither write nor commit anything of it: its
    /// record's motion and its shader data are as the last submitted frame
    /// left them, the instance was drawn where it stands, as it is
    /// shown, and its deformation (of `model`'s rig) is written and shown as
    /// the next frame would show it. Such an instance leaves the active
    /// set: `prepare_frame` and `finish_frame` pass it by until it is
    /// edited.
    fn settled(&self, model: Option<&super::deformation::ModelDeformation>) -> bool {
        let drawn_as_shown = self.drawn
            == self
                .state
                .visible
                .then_some((self.state.pose, self.state.model));
        !self.stale
            && !self.coverage.dirty
            && !self.shader_stale
            && self.rendered.is_none()
            && self.submitted_shader_data == Some(self.shader_data)
            && drawn_as_shown
            && self.deformation.as_ref().is_none_or(|deformation| {
                deformation.settled(model.expect("a deforming instance's model deforms"))
            })
    }

    /// Its bounds in its model's space: as deformed, when it deforms.
    pub fn bounds(&self, model: &Model) -> [Vec3; 2] {
        self.deformation
            .as_ref()
            .map_or(model.bounds, |deformation| deformation.bounds)
    }

    /// Mesh `mesh`'s bounds in its model's space as the instance shows it.
    pub fn mesh_bounds(&self, model: &Model, mesh: usize) -> Option<[Vec3; 2]> {
        match &self.deformation {
            Some(deformation) => Some(deformation.mesh_bounds[mesh]),
            None => model.meshes[mesh].ranges.bounds(),
        }
    }
}

/// A pose a record and the ray source can take.
fn validate_pose(pose: Mat4) -> Result<(), SceneError> {
    if !pose.is_finite() || !pose.inverse().is_finite() {
        return Err(SceneError::InvalidPose);
    }
    Ok(())
}

pub(crate) struct Instances {
    pub slots: Slots<InstanceId, Instance>,
    pub objects: Objects,
    /// Live static and moving instances.
    counts: [usize; 2],
    /// Changes that no motion vector describes and no footprint marks
    /// (M-9, `Scene::footprint_stands`), counted as raised: those past the
    /// footprints' cap, and those of an instance drawn with a shader that
    /// displaces its vertices and is not marked every frame. The count the
    /// frame being rendered saw, and the count the last finished frame saw:
    /// a finished frame retires what was raised before it began.
    rigid: [u64; 3],
    /// The instances whose shader data was set since the last submitted
    /// frame (`set_shader_data`), repeats and removed ones included, and
    /// how many of them the frame being rendered saw.
    shader_edits: Vec<InstanceId>,
    shader_edits_rendered: usize,
    /// The active instances, each once, removed ones among them until a
    /// finished frame drops them: those edited since they last settled
    /// (`Instance::settled`), which the frames prepare and commit, so a
    /// frame's cost follows what moves and not the scene's size. How many
    /// of them the frame being rendered prepared.
    active: Vec<InstanceId>,
    active_rendered: usize,
    /// The live moving instances in index order, as walking every
    /// instance finds them, which a traced frame bounds and the local
    /// lights' shadows test every frame.
    pub moving: Vec<InstanceId>,
    pub displaced: Vec<InstanceId>,
    pub displacement_live: bool,
    /// Changes to the set of rigid area sources. Motion alone leaves
    /// the indices valid because the shader follows the current pose.
    pub emitter_revision: u64,
    /// Each model's live instances in index order, so that what walks a
    /// model's instances every frame (`Scene::named_surfaces`) walks only
    /// those.
    of_model: std::collections::HashMap<ModelId, Vec<InstanceId>>,
}

/// `Instances::rigid`'s counts.
const RAISED: usize = 0;
const RENDERED: usize = 1;
const COMMITTED: usize = 2;

/// `Instances::counts`' index of a mobility.
fn kind(mobility: Mobility) -> usize {
    usize::from(mobility.is_moving())
}

impl Instances {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            slots: Slots::default(),
            objects: Objects::new(device),
            counts: [0; 2],
            rigid: [0; 3],
            shader_edits: Vec::new(),
            shader_edits_rendered: 0,
            active: Vec::new(),
            active_rendered: 0,
            moving: Vec::new(),
            displaced: Vec::new(),
            displacement_live: false,
            emitter_revision: 0,
            of_model: std::collections::HashMap::new(),
        }
    }

    /// Model `model`'s live instances, in index order.
    pub fn of_model(&self, model: ModelId) -> &[InstanceId] {
        self.of_model.get(&model).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn gi_placements(&self, model: ModelId) -> impl Iterator<Item = &Instance> {
        self.of_model(model)
            .iter()
            .map(|&id| self.get(id).expect("listed model instance"))
            .filter(|instance| instance.gi_visible())
    }

    /// Lists instance `id` among model `model`'s.
    fn list(&mut self, model: ModelId, id: InstanceId) {
        let listed = self.of_model.entry(model).or_default();
        let at = listed.partition_point(|other| other.index() < id.index());
        listed.insert(at, id);
    }

    /// Takes instance `id` from model `model`'s list.
    fn unlist(&mut self, model: ModelId, id: InstanceId) {
        let listed = self.of_model.get_mut(&model).expect("a listed model");
        listed.retain(|&listed| listed != id);
        if listed.is_empty() {
            self.of_model.remove(&model);
        }
    }

    pub fn get(&self, id: InstanceId) -> Result<&Instance, SceneError> {
        self.slots.get(id).ok_or(SceneError::UnknownInstance)
    }

    /// Sets instance `id`'s object record, which the next frame uploads.
    fn write(&mut self, id: InstanceId) {
        let instance = self.slots.get(id).expect("a live instance");
        self.objects.set(id.index(), &instance.record());
    }

    fn write_shader_data(&mut self, id: InstanceId) {
        let instance = self.slots.get(id).expect("a live instance");
        self.objects
            .set_shader_data(id.index(), &instance.shader_record());
    }

    /// Makes instance `id` active (`active`): an edit changed what a frame
    /// writes or commits of it.
    pub fn activate(&mut self, id: InstanceId) {
        let instance = self.slots.get_mut(id).expect("a live instance");
        if !instance.active {
            instance.active = true;
            self.active.push(id);
        }
    }

    /// Sets instance `id`'s shader data and writes it.
    pub fn set_shader_data(&mut self, id: InstanceId, data: [f32; 4]) {
        self.slots.get_mut(id).expect("a live instance").shader_data = data;
        self.shader_edits.push(id);
        self.write_shader_data(id);
        self.activate(id);
    }

    /// Capture never reuses temporal composition masks. Retire their edit
    /// list even on callback failure, keeping both the live GPU records and
    /// the active instances that commit the final sample's shader data.
    pub fn discard_capture_shader_edits(&mut self) {
        self.shader_edits.clear();
        self.shader_edits_rendered = 0;
    }

    /// The live instances whose shader data differs from the last
    /// submitted frame's, each once or more; none that was in no submitted
    /// frame, which has no last submitted data.
    pub fn shader_data_edited(&self) -> impl Iterator<Item = &Instance> + '_ {
        self.shader_edits
            .iter()
            .filter_map(|&id| self.slots.get(id))
            .filter(|instance| {
                instance
                    .submitted_shader_data
                    .is_some_and(|submitted| submitted != instance.shader_data)
            })
    }

    /// Raises the view-wide signal (M-9) for a change no footprint marks.
    pub fn raise_view_wide(&mut self) {
        self.rigid[RAISED] = self.rigid[RAISED].wrapping_add(1);
    }

    /// The instances visible with `model` now, culled or not: those whose
    /// pixels a replacement of its geometry, or an edit of what a material
    /// draws on it, changes without a motion vector.
    pub fn showing(&self, model: ModelId) -> Vec<InstanceId> {
        self.slots
            .iter()
            .filter(|(_, instance)| instance.shows(model))
            .map(|(id, _)| id)
            .collect()
    }

    /// Rewrites the object records of `model`'s instances, which the next
    /// frame prepares again.
    pub fn write_of_model(&mut self, model: ModelId) {
        for (id, instance) in self.slots.iter_mut() {
            if instance.state.model == model {
                self.objects.set(id.index(), &instance.record());
                if !instance.active {
                    instance.active = true;
                    self.active.push(id);
                }
            }
        }
    }

    /// Places the caster bounds of the static instances of `model` (`id`)
    /// after its geometry was replaced.
    pub fn pose_casters(&mut self, model: &Model, id: ModelId) {
        for (_, instance) in self.slots.iter_mut() {
            if instance.state.model == id {
                instance.pose_casters(model);
            }
        }
    }

    /// The poses of the static instances of `model`.
    pub fn static_poses(&self, model: ModelId) -> impl Iterator<Item = Mat4> + '_ {
        self.slots
            .iter()
            .filter(move |(_, instance)| {
                instance.mobility == Mobility::Static && instance.state.model == model
            })
            .map(|(_, instance)| instance.state.pose)
    }

    /// Whether `move_origin(by)` keeps every pose it translates finite.
    pub fn moves_finitely(&self, by: Vec3) -> bool {
        self.slots.iter().all(|(_, instance)| {
            let drawn = instance.drawn.map(|(pose, _)| pose);
            let shown = instance.rendered.as_ref().map(|shown| shown.pose);
            [Some(instance.state.pose), drawn, shown]
                .into_iter()
                .flatten()
                .all(|pose| translated(pose, by).is_finite())
        })
    }

    /// Moves the render origin by `by` (`Scene::move_origin`): each
    /// instance's pose and the pose its motion is measured from, so a
    /// static instance still writes no motion and a moving one the same, a
    /// static instance's caster bounds, every object record, which the next
    /// frame uploads in one write, and each rigid instance's ray entry. An
    /// instance's settledness does not change: its poses all move alike.
    pub fn move_origin(
        &mut self,
        by: Vec3,
        models: &super::models::Models,
        rays: &mut RayInstances,
    ) {
        for (id, instance) in self.slots.iter_mut() {
            instance.state.pose = translated(instance.state.pose, by);
            if let Some((pose, _)) = &mut instance.drawn {
                *pose = translated(*pose, by);
            }
            if let Some(shown) = &mut instance.rendered {
                shown.pose = translated(shown.pose, by);
            }
            let model = models
                .slots
                .get(instance.state.model)
                .expect("an instance's model lives");
            instance.pose_casters(model);
            rays.set(id.index(), model.ray, instance.state.pose);
            self.objects.set(id.index(), &instance.record());
        }
    }

    /// Commits a submitted frame, as it drew each instance it drew
    /// (`prepare_frame`): its pose and model become where it was drawn
    /// while it was visible, which a moving instance's motion is measured
    /// from, its deformation the one its motion is measured from, and its
    /// shader data the one its shaders' motion is. The view-wide changes
    /// and shader-data edits made before the frame began are retired. An
    /// instance added since commits nothing, and edits made since stay for
    /// the next frame. Only the active instances drew anything to commit:
    /// a settled one's commit would change nothing. Those that settle with
    /// it leave the active set; `models` gives the deforming ones' rigs.
    pub fn finish_frame(&mut self, models: &super::models::Models) {
        self.rigid[COMMITTED] = self.rigid[RENDERED];
        self.shader_edits.drain(..self.shader_edits_rendered);
        self.shader_edits_rendered = 0;
        let rendered = std::mem::take(&mut self.active_rendered);
        let slots = &mut self.slots;
        let mut position = 0;
        self.active.retain(|&id| {
            let at = position;
            position += 1;
            // Removed, its index perhaps another instance's.
            let Some(instance) = slots.get_mut(id) else {
                return false;
            };
            if at >= rendered {
                return true;
            }
            if let Some(shown) = instance.rendered.take() {
                // What the written records hold as previous, which a later
                // write keeps current: a rewrite is due where it changes.
                let shader_on_gpu = instance
                    .submitted_shader_data
                    .unwrap_or(instance.shader_data);
                instance.shader_stale |= shader_on_gpu != shown.shader_data;
                instance.submitted_shader_data = Some(shown.shader_data);
                if let Some(deformation) = &mut instance.deformation {
                    deformation.finish(shown.visible);
                }
                let on_gpu = instance.previous_pose();
                instance.coverage.finish();
                instance.drawn = shown.visible.then_some((shown.pose, shown.model));
                instance.stale |= instance.previous_pose() != on_gpu;
            }
            let rig = models
                .slots
                .get(instance.state.model)
                .and_then(|model| model.deformation.as_ref());
            instance.active = !instance.settled(rig);
            instance.active
        });
    }

    /// Begins a frame for the active instances (`active`): rewrites the
    /// records of moving instances not posed since the last submitted
    /// frame, whose motion it ended, and of deforming instances, whose
    /// deformed vertices this frame shows, and the shader data of instances
    /// whose data the last submitted frame changed, replaces `work` with
    /// the deformations the frame writes, and records what the frame draws
    /// of each, with the rigid changes and shader-data edits made so far,
    /// for `finish_frame`; then uploads every record and shader data set
    /// since the last frame (`Objects::upload`). A settled instance's
    /// record, deformation and drawn pose already hold what this would
    /// write, so it is passed by.
    pub fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        models: &super::models::Models,
        materials: &super::materials::Materials,
        work: &mut Vec<crate::shading::deformation::DeformDispatch>,
    ) {
        work.clear();
        self.rigid[RENDERED] = self.rigid[RAISED];
        self.shader_edits_rendered = self.shader_edits.len();
        self.active_rendered = self.active.len();
        let Self {
            slots,
            objects,
            active,
            ..
        } = self;
        for &id in active.iter() {
            let Some(instance) = slots.get_mut(id) else {
                continue;
            };
            let deforms = if let Some(deformation) = &mut instance.deformation {
                let model = models.slots.get(instance.state.model);
                let model = model.and_then(|model| model.deformation.as_ref());
                deformation.prepare(model.expect("a deforming instance's model deforms"), work);
                true
            } else {
                false
            };
            if instance.stale || deforms {
                instance.stale = false;
                objects.set(id.index(), &instance.record());
            }
            if instance.shader_stale {
                instance.shader_stale = false;
                objects.set_shader_data(id.index(), &instance.shader_record());
            }
            instance.prepare_coverage(
                models.get(instance.state.model).expect("a live model"),
                materials,
            );
            instance.rendered = Some(Shown {
                pose: instance.state.pose,
                model: instance.state.model,
                visible: instance.state.visible,
                shader_data: instance.shader_data,
            });
        }
        objects.upload(queue);
    }

    /// The active instances, which tests count.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn active(&self) -> usize {
        self.active.len()
    }
}

impl Scene {
    /// Places a model. A static instance is expected to stay as added; a
    /// moving one to be posed every frame. Mobility is fixed for its life.
    /// An instance of a deforming model moves, and starts at its bind pose.
    pub fn add_instance(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: InstanceState,
        mobility: Mobility,
    ) -> Result<InstanceId, SceneError> {
        let deforms = self.models.get(state.model)?.deformation.is_some();
        validate_pose(state.pose)?;
        if deforms && mobility == Mobility::Static {
            return Err(SceneError::DeformingModel);
        }
        let count = self.instances.slots.next_index() + 1;
        let kind_count = self.instances.counts[kind(mobility)] + 1;
        let reserved = self
            .ray_instances
            .reserve(device, queue, &mut self.rays, count, mobility, kind_count)
            .and_then(|_| self.instances.objects.reserve(device, count))
            .and_then(|_| {
                let model = self.models.get(state.model)?;
                model
                    .deformation
                    .as_ref()
                    .map(|model| InstanceDeformation::add(device, queue, &mut self.rays, model))
                    .transpose()
            });
        self.refresh_scene_group(device);
        let deformation = reserved?;
        let index = self.instances.slots.next_index();
        let meshes = self.candidate_meshes(state.model, self.models.get(state.model)?);
        let deformed = deformation
            .as_ref()
            .map(|deformation| deformation.mesh_bounds.as_slice());
        let taken = Taken {
            mirrored: crate::shading::uniforms::object_mirrored(state.pose) != 0,
            deforms: deformed.is_some(),
            faded: false,
            stationary: mobility == Mobility::Static,
        };
        if let Err(error) = self
            .candidates
            .place(index, (state.model, &meshes), taken, deformed)
        {
            if let Some(deformation) = deformation {
                deformation.free(&mut self.rays);
            }
            return Err(error);
        }
        let shaded = self.shaded_bounds(self.models.get(state.model)?);
        if state.capture_visible && mobility.contributes_to_gi() {
            self.instances.emitter_revision += 1;
            if deforms {
                self.deformation_edited();
            } else if mobility.is_moving() {
                self.gi_edits.record(posed_bounds(shaded, state.pose), true);
            } else {
                self.edited();
            }
        }
        let model = self.models.get_mut(state.model)?;
        model.instances += 1;
        if mobility == Mobility::Static {
            self.static_edits.record(posed_bounds(shaded, state.pose));
        }
        let id = self
            .instances
            .slots
            .insert(Instance::new(state, mobility, model, deformation));
        self.instances.counts[kind(mobility)] += 1;
        if mobility.is_moving() {
            let moving = &mut self.instances.moving;
            let at = moving.partition_point(|other| other.index() < id.index());
            moving.insert(at, id);
        }
        self.instances.list(state.model, id);
        self.write_instance(id);
        // Its index may be a removed instance's.
        self.instances.write_shader_data(id);
        self.instances.activate(id);
        // An appearance writes no motion (M-5): its footprint marks it.
        self.footprint_stands(id);
        Ok(id)
    }

    /// Sets instance `id`'s object record and its ray entry, which the
    /// hardware path reads for a deforming instance too.
    fn write_instance(&mut self, id: InstanceId) {
        self.instances.write(id);
        let instance = self.instances.slots.get(id).expect("a live instance");
        let (ray, pose) = (
            self.drawn_model(instance.state.model).ray,
            instance.state.pose,
        );
        self.ray_instances.set(id.index(), ray, pose);
    }

    /// Changes without a motion vector that no footprint marks (M-9): past
    /// the footprints' cap, or under a displacing shader that is not
    /// marked every frame. Deliberately conservative across frustum and
    /// occlusion culling: a culled new state can still expose history at
    /// the old one. A finished frame clears what was raised before it
    /// began.
    pub(crate) fn rigid_objects_changed(&self) -> bool {
        self.instances.rigid[RAISED] != self.instances.rigid[COMMITTED]
    }

    /// An instance's current state.
    pub fn instance(&self, id: InstanceId) -> Result<&InstanceState, SceneError> {
        Ok(&self.instances.get(id)?.state)
    }

    /// Replaces an instance's state. Changing the model resets motion until
    /// a frame shows it and keeps the material override on the new model.
    /// To switch to or from a deforming model, remove and add the instance.
    pub fn set_instance(
        &mut self,
        _queue: &wgpu::Queue,
        id: InstanceId,
        state: InstanceState,
    ) -> Result<(), SceneError> {
        let previous = self.instances.get(id)?.state.model;
        let deforms = self.models.get(state.model)?.deformation.is_some();
        let old = self.instances.get(id)?.state;
        validate_pose(state.pose)?;
        if previous != state.model && (deforms || self.instances.get(id)?.deformation.is_some()) {
            return Err(SceneError::DeformingModel);
        }
        // Its candidates name its model's meshes and, by whether its pose
        // mirrors, their sets.
        let mirrored = |pose: glam::Mat4| crate::shading::uniforms::object_mirrored(pose) != 0;
        if previous != state.model || mirrored(old.pose) != mirrored(state.pose) {
            let meshes = self.candidate_meshes(state.model, self.models.get(state.model)?);
            let instance = self.instances.get(id)?;
            let deformed = instance
                .deformation
                .as_ref()
                .map(|deformation| deformation.mesh_bounds.as_slice());
            let taken = Taken {
                mirrored: mirrored(state.pose),
                ..Taken::of(instance)
            };
            self.candidates
                .place(id.index(), (state.model, &meshes), taken, deformed)?;
        }
        if previous != state.model {
            self.clear_ray_positions(id);
            self.models.get_mut(previous)?.instances -= 1;
            self.models.get_mut(state.model)?.instances += 1;
            self.instances.unlist(previous, id);
            self.instances.list(state.model, id);
        }
        let before = self.shaded_bounds(self.models.get(previous)?);
        let after = self.shaded_bounds(self.models.get(state.model)?);
        // Record only accepted edits, and only when a ray can see a change.
        // Switching the model can change materials as well as geometry.
        let placed = old.pose != state.pose || previous != state.model;
        let mobility = self.instances.get(id)?.mobility;
        if mobility.contributes_to_gi()
            && (old.capture_visible != state.capture_visible || (state.capture_visible && placed))
        {
            if old.capture_visible != state.capture_visible || previous != state.model {
                self.instances.emitter_revision += 1;
            }
            if deforms {
                self.deformation_edited();
            } else if mobility.is_moving() {
                let instance = self.instances.get(id)?;
                let from = posed_bounds(instance.ray_edit_bounds(before), old.pose);
                let to = posed_bounds(instance.ray_edit_bounds(after), state.pose);
                self.gi_edits.mover(
                    if old.capture_visible { from } else { to },
                    if state.capture_visible { to } else { from },
                );
            } else {
                self.edited();
            }
        }
        let instance = self.instances.slots.get_mut(id).unwrap();
        if instance.mobility == Mobility::Static && instance.state != state {
            self.static_edits
                .record(posed_bounds(before, instance.state.pose));
            self.static_edits.record(posed_bounds(after, state.pose));
        }
        // A moving instance whose last submitted pose applies to the new
        // state writes its move as motion, which TAA follows per pixel; any
        // other change has no motion vector and marks where the live instance
        // stands (M-23). Between a frame's submission and `finish_frame` that
        // pose is the frame's own record as much as the last finished frame's.
        let motion_describes_it = state.visible && instance.last_pose_applies(state.model);
        let unmoving =
            state.visible && (old.visible != state.visible || (placed && !motion_describes_it));
        if old.visible && !state.visible {
            self.footprint_departure(id);
        }
        let instance = self.instances.slots.get_mut(id).unwrap();
        instance.state = state;
        instance.stale = false;
        if placed {
            instance.pose_casters(self.models.get(state.model)?);
        }
        self.write_instance(id);
        self.instances.activate(id);
        if unmoving {
            self.footprint_stands(id);
        } else if !state.visible {
            self.footprints.remove(id);
        }
        Ok(())
    }

    /// Removes an instance. Its index is reused under a new identity.
    pub fn remove_instance(&mut self, id: InstanceId) -> Result<(), SceneError> {
        self.instances.get(id)?;
        self.clear_ray_positions(id);
        self.footprint_departure(id);
        self.footprints.remove(id);
        let mut instance = self
            .instances
            .slots
            .remove(id)
            .ok_or(SceneError::UnknownInstance)?;
        self.candidates.remove(id.index());
        let deforms = instance.deformation.is_some();
        if let Some(deformation) = instance.deformation.take() {
            deformation.free(&mut self.rays);
        }
        let shaded = self.shaded_bounds(self.drawn_model(instance.state.model));
        if instance.gi_visible() {
            self.instances.emitter_revision += 1;
            if deforms {
                self.deformation_edited();
            } else if instance.mobility.is_moving() {
                self.gi_edits
                    .record(posed_bounds(shaded, instance.state.pose), true);
            } else {
                self.edited();
            }
        }
        let model = self
            .models
            .get_mut(instance.state.model)
            .expect("an instance's model lives");
        model.instances -= 1;
        self.instances.counts[kind(instance.mobility)] -= 1;
        if instance.mobility.is_moving() {
            self.instances.moving.retain(|&moving| moving != id);
        }
        self.instances.unlist(instance.state.model, id);
        if instance.mobility == Mobility::Static {
            self.static_edits
                .record(posed_bounds(shaded, instance.state.pose));
        }
        Ok(())
    }

    /// An instance's material override, or `None` where it draws its model's
    /// materials as they are.
    pub fn instance_material_override(
        &self,
        id: InstanceId,
    ) -> Result<Option<MaterialOverride>, SceneError> {
        Ok(self.instances.get(id)?.material_override)
    }

    /// Sets or clears what an instance changes of the materials its model
    /// draws with: a tint, an alpha and added emission
    /// ([`MaterialOverride`]), for hit flashes, team colours and fades. It
    /// is the instance's own, kept in its record: no material, model or
    /// other instance changes, and overridden instances share their draws
    /// as plain ones do. The camera, shadow casters, probe captures and
    /// rays all show it. Faded opaque meshes stop no rays. Masked meshes
    /// and ray-visible blends test the multiplied alpha. Tint and added
    /// emission appear in reflections and global illumination.
    /// It stays through `set_instance`, `set_material` and
    /// `set_model`.
    ///
    /// `None` or an identity override restores the materials as they are.
    /// `SceneError::InvalidMaterialFactors` refuses a tint or emission that
    /// is negative or not finite, or an alpha that is not finite, and
    /// `SceneError::DeviceLimit` an end of a fade whose draw candidates the
    /// device cannot hold; either leaves the instance as it was.
    pub fn set_instance_material_override(
        &mut self,
        _queue: &wgpu::Queue,
        id: InstanceId,
        override_: Option<MaterialOverride>,
    ) -> Result<(), SceneError> {
        let desired = match override_ {
            Some(over) if !over.valid() => return Err(SceneError::InvalidMaterialFactors),
            Some(over) if over.is_identity() => None,
            other => other,
        };
        let instance = self.instances.get(id)?;
        if instance.material_override == desired {
            return Ok(());
        }
        let model = instance.state.model;
        let seen_by_gi = instance.gi_visible();
        let (faded, fades) = (instance.fades(), desired.is_some_and(|over| over.fades()));
        let cast = instance.cast_override(self.drawn_model(model));
        // Its opaque meshes have draw candidates only while it is not faded.
        if faded != fades {
            let meshes = self.candidate_meshes(model, self.drawn_model(model));
            let deformed = instance
                .deformation
                .as_ref()
                .map(|deformation| deformation.mesh_bounds.as_slice());
            let taken = Taken {
                faded: fades,
                ..Taken::of(instance)
            };
            self.candidates
                .place(id.index(), (model, &meshes), taken, deformed)?;
        }
        let instance = self.instances.slots.get_mut(id).expect("checked above");
        instance.material_override = desired;
        let instance = self.instances.get(id)?;
        let owner = self.drawn_model(model);
        let bounds = posed_bounds(
            instance.ray_edit_bounds(self.shaded_bounds(owner)),
            instance.state.pose,
        );
        // Masked geometry can change coverage without crossing the
        // override fade threshold. Ray-visible blends also test this alpha.
        let coverage_changed = instance.cast_override(owner) != cast;
        if instance.mobility == Mobility::Static && coverage_changed {
            // Its local-light shadow caches hold what it cast.
            self.static_edits.record(bounds);
        }
        if seen_by_gi {
            if instance.deformation.is_some() {
                self.deformation_edited();
            } else {
                self.gi_edits.record(bounds, coverage_changed);
            }
            self.instances.emitter_revision += 1;
        }
        self.instances.write(id);
        // Its shading changed where it stands still (M-23).
        self.footprint_stands(id);
        Ok(())
    }

    /// Sets an instance's 8-bit surface mask for HDR effects
    /// (`effect_mask(uv)` in `hdr_effect_contract.wgsl`).
    ///
    /// Every bit is owned by the game; new instances start at `0`. The mask
    /// applies to every mesh of the instance, survives changes to state, pose,
    /// model and material override, and is discarded on removal and slot reuse.
    /// Setting the same value again does nothing.
    pub fn set_instance_effect_mask(&mut self, id: InstanceId, mask: u8) -> Result<(), SceneError> {
        let instance = self
            .instances
            .slots
            .get_mut(id)
            .ok_or(SceneError::UnknownInstance)?;
        if instance.effect_mask == mask {
            return Ok(());
        }
        instance.effect_mask = mask;
        self.instances.write(id);
        Ok(())
    }
}
