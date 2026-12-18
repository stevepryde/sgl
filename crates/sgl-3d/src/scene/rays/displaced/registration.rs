//! Registration and removal of private ray geometry.
use super::*;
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
            && let Source::Cpu(old) = &prev.source
            && (Arc::ptr_eq(old, &positions) || *old == positions)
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
        self.register_positions(id, Source::Cpu(positions), bounds);
        Ok(())
    }

    /// Re-evaluate the rigid mesh's material vertex function for rays each
    /// traced frame. Clear with set_instance_ray_positions(id, None).
    pub fn use_material_ray_displacement(&mut self, id: InstanceId) -> Result<(), SceneError> {
        let instance = self.instances.get(id)?;
        let model = self.models.get(instance.state.model)?;
        if model.ray_template.is_none() || model.ray_class == RayClass::None {
            return Err(SceneError::InvalidRayDisplacement);
        }
        let m = self.drawn_material(model.meshes[0].material);
        let Some(shader) = m.values.shader.filter(|s| s.displacement_bound > 0.) else {
            return Err(SceneError::InvalidRayDisplacement);
        };
        let shader_source = self.shaders.get(shader.shader)?;
        if shader_source.inputs.is_some() {
            return Err(SceneError::InvalidRayDisplacement);
        }
        crate::shading::shader::validate_displacement(&shader_source.source)?;
        self.register_positions(
            id,
            Source::Material {
                shader: shader.shader,
                margin: shader.displacement_bound,
                inputs: None,
            },
            self.shaded_bounds(model),
        );
        Ok(())
    }

    fn register_positions(&mut self, id: InstanceId, source: Source, bounds: [Vec3; 2]) {
        let instance = self.instances.get(id).unwrap();
        let model = self.models.get(instance.state.model).unwrap();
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
            if p.gpu() != matches!(source, Source::Material { .. }) {
                p.free_tree(&mut self.rays);
            }
            p.source = source;
            p.bounds = bounds;
            p.revision = next_generation();
            if p.selection == RayDisplacement::DeviceLimit {
                p.selection = RayDisplacement::Inactive;
            }
            p.dirty = true;
        } else {
            self.instances.displaced.push(id);
            instance.displaced = Some(Box::new(Positions {
                source,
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
                if p.dirty && p.selection == RayDisplacement::Active {
                    RayDisplacement::Inactive
                } else {
                    p.selection
                }
            }))
    }
}
