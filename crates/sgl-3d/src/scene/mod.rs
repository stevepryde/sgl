//! The scene layer: [`Scene`], the retained content a game adds, edits and
//! removes (shaders, materials, models, instances, selections, lights,
//! decals, environments, probes, dynamic GI volumes and transient geometry),
//! with the GPU buffers that mirror it and the ray-query structures built
//! from its geometry. Oceans retain the primary sampling footprint for
//! motion. Ray emission chains follow the frame's active
//! consumers. When hardware ray tracing is in effect the scene builds
//! acceleration structures nearest its camera first (`rays::acceleration`).
pub(crate) mod candidates;
pub(crate) mod caustics;
mod decal_atlas;
pub(crate) mod decals;
pub(crate) mod deformation;
pub(crate) mod dynamic_gi;
pub(crate) mod environments;
pub(crate) mod error;
pub(crate) mod footprints;
pub(crate) mod geometry;
pub(crate) mod gi_edits;
pub(crate) mod hdr_effects;
pub(crate) mod instances;
pub(crate) mod light_grid;
pub(crate) mod lights;
pub(crate) mod lod;
pub(crate) mod lookup_tables;
pub(crate) mod materials;
pub(crate) mod mesh_ranges;
pub(crate) mod models;
pub(crate) mod named_surfaces;
pub(crate) mod objects;
pub(crate) mod ocean;
pub(crate) mod origin;
pub(crate) mod outline_geometry;
pub(crate) mod particles;
pub(crate) mod planar_reflectors;
pub(crate) mod prepared;
pub(crate) mod probe_grid;
pub(crate) mod probes;
pub(crate) mod ranges;
pub(crate) mod ray_class;
pub(crate) mod ray_emission;
pub(crate) mod rays;
pub(crate) mod render_textures;
pub(crate) mod selections;
pub(crate) mod shader_resources;
pub(crate) mod shaders;
pub(crate) mod shadow_clusters;
pub(crate) mod sky_layers;
mod slots;
pub(crate) mod sprites;
pub(crate) mod static_edits;
pub(crate) mod textures;
pub(crate) mod transient;
pub(crate) mod water;
pub(crate) mod water_medium;

pub use error::SceneError;

/// How a model's shaders may change what it casts (`Scene::caster_shading`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CasterShading {
    /// One of them reads the frame's time.
    pub reads_time: bool,
    /// One of them is alpha-masked and its surface function reads the primary sun.
    pub reads_sun: bool,
    /// The latest of their materials' parameter revisions.
    pub parameters: u64,
}
pub use prepared::{PreparedModel, PreparedModelOptions};

/// Whether a scene retains data used only by ray queries. Raster geometry,
/// deformation and shadow maps are available in both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RayData {
    /// Retain portable BVHs and ray images, and allow hardware acceleration.
    #[default]
    Enabled,
    /// Omit ray-only data for this scene's whole lifetime.
    Disabled,
}

/// Immutable retained-scene capabilities, chosen before adding content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneOptions {
    pub ray_data: RayData,
}

/// Which frame of a scene was last begun and not yet finished, and which
/// was last finished, by the attempt ids `Scene::begin_frame` returns.
#[derive(Clone, Copy, Debug, Default)]
struct FrameRecord {
    open: Option<u64>,
    finished: Option<u64>,
}

use crate::content::identity::{Identity, MaterialId, ModelId};
use crate::content::instance::Mobility;
use std::sync::atomic::{AtomicU64, Ordering};

/// Retained content and the GPU buffers mirroring it, which a
/// [`Renderer`](crate::Renderer) renders. A scene starts empty; the game
/// adds, edits and removes content between frames, and each addition
/// returns the content's identity. Content only: rendering settings are
/// `settings::Settings` and each frame's camera and look are a
/// [`FrameInput`](crate::FrameInput). All dimensions are metres, Y-up.
// Its parts over a couple of hundred bytes are boxed, so a `Scene` a game
// holds and moves is small: a debug build copies one several times on the
// stack as it is built, returned and moved, and the browser's stack is
// 1 MiB (#893, as `View`).
pub struct Scene {
    ray_data: RayData,
    fields: shader_resources::Fields,
    pub(crate) caustics: Option<Box<caustics::Source>>,
    pub(crate) oceans: Vec<ocean::Field>,
    pub(crate) water: Vec<water::Field>,
    pub(crate) ray_emission: ray_emission::Emission,
    water_medium: Option<water_medium::WaterMedium>,
    /// Open field edges in -X, +X, -Z, +Z order.
    pub(crate) water_open_edges: u32,
    pub(crate) shaders: shaders::Shaders,
    sky_layers: slots::Slots<crate::SkyLayerId, sky_layers::Module>,
    pub(crate) glow_shaders: hdr_effects::FragmentPrograms<crate::GlowShaderId>,
    pub(crate) hdr_effects: hdr_effects::HdrEffects,
    /// The instances each selection holds, which a frame outlines.
    pub(crate) selections: selections::Selections,
    pub(crate) materials: Box<materials::Materials>,
    /// The pictures views draw for materials to sample.
    pub(crate) render_textures: render_textures::RenderTextures,
    pub(crate) planar_reflectors: planar_reflectors::PlanarReflectors,
    pub(crate) models: models::Models,
    pub(crate) outlines: outline_geometry::Outlines,
    pub(crate) scatter: slots::Slots<crate::ScatterId, scatter::Population>,
    pub(crate) scatter_casters: u64,
    pub(crate) instances: Box<instances::Instances>,
    /// Each instance's draw candidates, with the sets and level chains they
    /// name, which the GPU draw lists cull.
    pub(crate) candidates: Box<candidates::Candidates>,
    pub(crate) lights: lights::Lights,
    pub(crate) decals: Box<decals::Decals>,
    pub(crate) environments: Box<environments::Environments>,
    /// Lit group 0's lookup tables (`lookup_tables`).
    pub(crate) lookup_tables: wgpu::TextureView,
    pub(crate) rays: rays::SceneRays,
    /// What shadow casters draw from vertex and index buffers.
    pub(crate) geometry: geometry::GeometryBuffers,
    /// The ray source's instance entries and instance BVHs.
    pub(crate) ray_instances: Box<rays::instances::RayInstances>,
    /// The hardware path's acceleration structures, while hardware ray
    /// tracing is in effect on a device that has it; none until a frame
    /// builds them and after one runs with the setting off.
    acceleration: Option<Box<rays::acceleration::AccelerationStructures>>,
    /// Group 1: the object records and the ray buffers.
    pub(crate) scene_group: wgpu::BindGroup,
    /// The buffers `scene_group` binds: objects, ray source, ray instances.
    bound: [wgpu::Buffer; 4],
    scene_layout: wgpu::BindGroupLayout,
    /// The specular probe collection: the baked probes and the live ones.
    probes: Option<probes::UploadedProbes>,
    /// Linear sampling for GI probes and the runtime light grid.
    pub(crate) gi_sampler: wgpu::Sampler,
    pub(crate) light_grid: Box<light_grid::GridTexture>,
    /// The dynamic GI volumes' placements, finest first
    /// (`Scene::set_dynamic_gi_volumes`).
    pub(crate) dynamic_gi: Box<crate::content::dynamic_gi::Cascades<dynamic_gi::InstalledVolume>>,
    /// This scene among every scene created: a renderer given another scene
    /// restarts its history.
    pub(crate) id: u64,
    /// Changes whenever a resource renderers bind in group 0 is replaced
    /// (lights, decals, the decal atlas, light grid and specular probes).
    pub(crate) resources: u64,
    /// Changes with every edit to the content the dynamic GI volume's rays
    /// see and light (`Scene::edited`): each public edit that changes
    /// something except local lights, grid writes and moving poses (gi_edits), specular
    /// probes, transient effects and a deforming instance's
    /// pose and deformation, which the portable path's rays do not see
    /// (`deformation_edits`). A converged volume pauses while it holds
    /// still.
    pub(crate) edits: u64,
    pub(crate) gi_edits: gi_edits::GiEdits,
    /// Changes with every edit of a capture-visible deforming instance's
    /// pose or deformation, which rays see while the hardware path traces
    /// them, so the dynamic GI volume's pause counts them then.
    pub(crate) deformation_edits: u64,
    /// Caller-authored glow, heat and mist geometry.
    pub(crate) transient: Box<transient::Transient>,
    /// Device-resident sparks and their pending game step.
    pub(crate) particles: slots::Slots<crate::ParticlePoolId, particles::Pool>,
    /// Sprite images and batches (`Scene::add_sprite_batch`).
    pub(crate) sprites: Box<sprites::Sprites>,
    /// Where live instances changed by an edit no motion vector describes
    /// stand (M-23). Boxed, as the sprites are.
    pub(crate) footprints: Box<footprints::Footprints>,
    /// The world bounds static edits touched since the last submitted frame.
    pub(crate) static_edits: static_edits::StaticEdits,
    /// The frame being rendered and the last finished frame.
    frame: FrameRecord,
    /// The deformations the frame being rendered writes (the deform stage).
    pub(crate) deformations: Vec<crate::shading::deformation::DeformDispatch>,
    /// Where the render origin lies in the frame the scene was created in
    /// (`origin`).
    origin: glam::DVec3,
    /// Incremented on every successful nonzero `Scene::move_origin`.
    origin_revision: u64,
}

/// Group 1 (`shading::bind::scene`) over `objects`, `source`, `instances`
/// and the instances' `shader_data`.
pub(super) fn scene_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    [objects, source, instances, shader_data]: &[wgpu::Buffer; 4],
) -> wgpu::BindGroup {
    use crate::shading::bind::group1;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene objects and rays"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: group1::OBJECTS,
                resource: objects.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: group1::SCENE_SOURCE,
                resource: source.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: group1::SCENE_INSTANCES,
                resource: instances.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: group1::OBJECT_SHADER_DATA,
                resource: shader_data.as_entire_binding(),
            },
        ],
    })
}

impl Scene {
    /// An empty scene.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::with_options(device, queue, SceneOptions::default())
    }

    /// An empty scene with immutable capabilities. Disabling ray data skips
    /// its preparation and retention, rather than deferring those costs.
    pub fn with_options(device: &wgpu::Device, queue: &wgpu::Queue, options: SceneOptions) -> Self {
        let scene_layout = crate::shading::bind::scene(device);
        let instances = Box::new(instances::Instances::new(device));
        let rays = rays::SceneRays::with_ray_data(device, options.ray_data);
        let ray_instances = Box::new(rays::instances::RayInstances::with_ray_data(
            options.ray_data,
        ));
        let bound = Self::buffers(&instances, &rays);
        Self {
            ray_data: options.ray_data,
            fields: Default::default(),
            caustics: None,
            oceans: Vec::new(),
            water: Vec::new(),
            ray_emission: Default::default(),
            water_medium: None,
            water_open_edges: 0,
            shaders: shaders::Shaders::default(),
            sky_layers: Default::default(),
            glow_shaders: Default::default(),
            hdr_effects: Default::default(),
            selections: selections::Selections::default(),
            materials: Box::new(materials::Materials::new(device, queue)),
            render_textures: render_textures::RenderTextures::default(),
            planar_reflectors: planar_reflectors::PlanarReflectors::default(),
            models: models::Models::default(),
            outlines: Default::default(),
            scatter: Default::default(),
            scatter_casters: 0,
            candidates: Box::new(candidates::Candidates::new(&device.limits())),
            lights: lights::Lights::new(device),
            decals: Box::new(decals::Decals::new(device, queue)),
            environments: Box::new(environments::Environments::new(device, queue)),
            lookup_tables: lookup_tables::lookup_tables(device, queue),
            ray_instances,
            acceleration: None,
            scene_group: scene_group(device, &scene_layout, &bound),
            bound,
            scene_layout,
            instances,
            rays,
            geometry: geometry::GeometryBuffers::new(device),
            probes: None,
            light_grid: Box::new(light_grid::GridTexture::new(device)),
            gi_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("dynamic GI probe atlas"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            dynamic_gi: Box::default(),
            id: next_generation(),
            resources: next_generation(),
            edits: 0,
            gi_edits: gi_edits::GiEdits::default(),
            deformation_edits: 0,
            transient: Box::new(transient::Transient::new(device)),
            particles: Default::default(),
            sprites: Box::default(),
            footprints: Box::default(),
            static_edits: static_edits::StaticEdits::default(),
            frame: FrameRecord::default(),
            deformations: Vec::new(),
            origin: glam::DVec3::ZERO,
            origin_revision: 0,
        }
    }

    /// This scene's immutable ray-data capability.
    pub fn ray_data(&self) -> RayData {
        self.ray_data
    }

    /// Records an edit to content the dynamic GI volume sees (`edits`).
    pub(crate) fn edited(&mut self) {
        self.edits = self.edits.wrapping_add(1);
    }

    /// Records an edit of a capture-visible deforming instance
    /// (`deformation_edits`).
    pub(crate) fn deformation_edited(&mut self) {
        self.deformation_edits = self.deformation_edits.wrapping_add(1);
    }

    fn buffers(instances: &instances::Instances, rays: &rays::SceneRays) -> [wgpu::Buffer; 4] {
        [
            instances.objects.buffer().clone(),
            rays.source().clone(),
            rays.instance_buffer().clone(),
            instances.objects.shader_data().clone(),
        ]
    }

    /// Rebuilds group 1 after content growth replaced a buffer it binds.
    fn refresh_scene_group(&mut self, device: &wgpu::Device) {
        let buffers = Self::buffers(&self.instances, &self.rays);
        if buffers != self.bound {
            self.scene_group = scene_group(device, &self.scene_layout, &buffers);
            if buffers[0] != self.bound[0] && !self.oceans.is_empty() {
                // Cached flat inputs borrow the old object record even in HDR.
                for effect in self
                    .hdr_effects
                    .modules_mut()
                    .chain(self.glow_shaders.modules_mut())
                {
                    if let Some(inputs) = &mut effect.inputs {
                        for field in &self.oceans {
                            inputs.evict(field.ids[0]);
                        }
                    }
                }
            }
            self.bound = buffers;
            self.shaders.for_inputs(|i| i.clear_groups());
            self.ray_emission.forget_groups();
        }
    }

    /// A model an instance or level of detail draws, which lives while it
    /// does.
    pub(crate) fn drawn_model(&self, model: ModelId) -> &models::Model {
        self.models.slots.get(model).expect("a drawn model lives")
    }

    /// A material a mesh draws with, which lives while the mesh does.
    pub(crate) fn drawn_material(&self, material: MaterialId) -> &materials::Material {
        self.materials
            .slots
            .get(material)
            .expect("a mesh's material lives")
    }

    /// The farthest the shaders of `model`'s meshes' materials move a
    /// vertex, in its meshes' units (`MaterialShader::displacement_bound`).
    pub(crate) fn displacement_of(&self, model: &models::Model) -> f32 {
        model
            .meshes
            .iter()
            .map(|mesh| self.drawn_material(mesh.material).displacement_bound())
            .fold(0., f32::max)
    }

    /// How `material`'s shader may change what its casters cast
    /// (`Material::shader_casts`): None where it cannot; else whether it reads
    /// the frame's time and the latest of its parameter and shader-input
    /// revisions.
    pub(crate) fn material_caster_shading(
        &self,
        material: &materials::Material,
    ) -> Option<CasterShading> {
        if !material.shader_casts() {
            return None;
        }
        let id = material.values.shader.expect("a shader casts").shader;
        let shader = self.shaders.get(id).expect("live shader");
        let masked = matches!(material.values.alpha, crate::AlphaMode::Mask { .. });
        Some(CasterShading {
            reads_time: shader.reads_time || material.coverage_moves(),
            reads_sun: masked && shader.reads_sun,
            parameters: material
                .parameters
                .max(shader.inputs.as_ref().map_or(0, |i| i.revision)),
        })
    }

    /// How the shaders of `instance`'s eligible local-shadow caster meshes in
    /// `model` under `mask` may change what it casts (`Material::shader_casts`):
    /// None where none may; else whether one reads the frame's time, whether a
    /// masked one reads the primary sun, and the latest of their parameter
    /// revisions (`Material::parameters`). Matches `Population::LocalShadow`'s
    /// mesh eligibility (non-empty, not drawn blended, enabled by `mask`).
    pub(crate) fn caster_shading(
        &self,
        instance: &instances::Instance,
        model: &models::Model,
        mask: Option<u32>,
    ) -> Option<CasterShading> {
        model
            .meshes
            .iter()
            .filter(|mesh| mesh.count > 0)
            .map(|mesh| self.drawn_material(mesh.material))
            .filter(|material| !instance.draws_blended(&material.values) && material.enabled(mask))
            .filter_map(|material| self.material_caster_shading(material))
            .reduce(|a, b| CasterShading {
                reads_time: a.reads_time || b.reads_time,
                reads_sun: a.reads_sun || b.reads_sun,
                parameters: a.parameters.max(b.parameters),
            })
    }

    /// `instance`'s bounds in its model's space as a shadow caster: as it
    /// shows `model` (its deformation's), grown by what its materials'
    /// shaders may move its vertices (`displacement_of`).
    pub(crate) fn caster_bounds(
        &self,
        instance: &instances::Instance,
        model: &models::Model,
    ) -> [glam::Vec3; 2] {
        static_edits::grown(instance.bounds(model), self.displacement_of(model))
    }

    /// `model`'s bounds in its space, grown by what its materials' shaders
    /// may move its vertices (`displacement_of`).
    pub(crate) fn shaded_bounds(&self, model: &models::Model) -> [glam::Vec3; 2] {
        static_edits::grown(model.bounds, self.displacement_of(model))
    }

    /// Begins a frame attempt and returns its id, unique across scenes:
    /// uploads a decal atlas packed since the last one, the draw candidates,
    /// sets and chains edits changed and the shader parameter blocks the
    /// last finished frame changed, rewrites records whose motion the last
    /// finished frame ended, chooses the deformations the frame writes and
    /// shows, and records what the frame draws (each instance's pose,
    /// model, visibility and shader data, each deformation, each parameter
    /// block, and the rigid-change and static-edit marks up to now) and marks
    /// the pending footprints its own, which `finish_frame` commits. Edits made after it belong to the next frame
    /// once the frame's commands are submitted; before that they would
    /// change what it draws, and are not allowed.
    pub(crate) fn begin_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> u64 {
        self.upload_decals(device, queue);
        self.prepare_outlines(device);
        self.candidates.upload(device, queue);
        self.begin_shader_inputs();
        self.materials.prepare_frame(queue, &self.rays);
        self.instances
            .prepare_frame(queue, &self.models, &self.materials, &mut self.deformations);
        self.static_edits.begin_frame();
        self.sprites.begin_frame();
        if !self.scatter.is_empty() {
            for (_, p) in self.scatter.iter_mut() {
                p.begin_frame();
            }
        }
        if !self.particles.is_empty() {
            for (_, pool) in self.particles.iter_mut() {
                pool.begin(queue);
            }
        }
        self.footprints.begin_frame(&self.instances);
        let attempt = next_generation();
        for id in self.transient.batches.iter().filter_map(|b| b.shader) {
            self.glow_shaders.prepare(id, attempt);
        }
        self.frame.open = Some(attempt);
        attempt
    }

    /// Before a traced frame: uploads the frame's visibility mask and the
    /// instance entries set since the last traced frame, and builds the
    /// instance BVHs over the capture-visible instances whose model has
    /// triangles and does not deform: the moving one every traced frame and
    /// the static one after a static edit or a change of the instances it
    /// covers. Where the frame traces in `hardware` (after
    /// `prepare_acceleration_structures`), they cover only the instances
    /// its TLAS does not hold (predicate instances under the baseline form,
    /// pending and left out; the architecture's Hardware ray tracing,
    /// *Portable coverage*), and
    /// none whose model rays pass through whole (`RayClass::None`). The
    /// portable path sees no deforming instance, as Bevy 9d12036's
    /// ray-traced scene leaves out meshes with joint attributes
    /// (crates/bevy_solari/src/scene/blas.rs, `is_mesh_raytracing_compatible`).
    pub(crate) fn update_rays(
        &mut self,
        queue: &wgpu::Queue,
        visibility_mask: u32,
        hardware: bool,
    ) {
        if self.ray_data == RayData::Disabled {
            return;
        }
        self.rays.set_visibility_mask(queue, visibility_mask);
        let tlas = self.acceleration.as_ref().filter(|_| hardware);
        let static_coverage = tlas.map(|tlas| tlas.static_coverage_revision());
        let edits = self.static_edits.edits();
        let rebuild_statics = self.ray_instances.statics_stale(edits, static_coverage);
        // The lists of the last update, emptied: taken from the instances
        // for the gathering and handed back after.
        let mut gathered = std::mem::take(&mut self.ray_instances.gathered);
        gathered.clear();
        // Whether the instance BVHs bound `instance`: what the TLAS does
        // not hold, of a model with triangles that rays do not pass through.
        let bounds = |id: crate::content::identity::InstanceId, instance: &instances::Instance| {
            if !instance.portable_ray_candidate() {
                return None;
            }
            let model = self.drawn_model(instance.state.model);
            if model.ray.bvh_root == 0 {
                return None;
            }
            if let Some(tlas) = tlas
                && (tlas.holds(id.index()) || model.ray_class == ray_class::RayClass::None)
            {
                return None;
            }
            Some(rays::instances::bounded(
                id.index(),
                instance.ray_bounds(model),
                instance.state.pose,
            ))
        };
        // The static instances only when what they cover may have changed:
        // in index order, as before.
        if rebuild_statics {
            for (id, instance) in self.instances.slots.iter() {
                if instance.mobility == Mobility::Static
                    && let Some(bounded) = bounds(id, instance)
                {
                    gathered.statics.push(bounded);
                }
            }
        }
        for &id in &self.instances.moving {
            let instance = self
                .instances
                .slots
                .get(id)
                .expect("a live moving instance");
            if let Some(bounded) = bounds(id, instance) {
                gathered.moving.push(bounded);
            }
        }
        let rays::instances::Gathered { moving, statics } = &mut gathered;
        self.ray_instances.update(
            queue,
            &self.rays,
            rebuild_statics.then_some(rays::instances::StaticBuild {
                instances: statics.as_mut_slice(),
                edits,
                static_coverage,
            }),
            moving,
        );
        self.ray_instances.gathered = gathered;
    }

    /// Before a frame that builds the hardware path's acceleration
    /// structures for the query form `form`, seen from `eye`, and before
    /// `update_rays`, which covers what its TLAS does not hold: chooses its
    /// builds and sets the TLAS (`rays::acceleration`), creating the
    /// structures on the first such frame; none when the device's memory
    /// cannot hold them. The frame records the builds with
    /// `encode_acceleration_structures` after its deform pass, and
    /// `finish_frame` commits them.
    pub(crate) fn prepare_acceleration_structures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        eye: glam::Vec3,
        form: crate::shading::RayQueryForm,
    ) -> Option<rays::acceleration::RayTracingStats> {
        if self.ray_data == RayData::Disabled {
            return None;
        }
        if self.acceleration.is_none() {
            self.acceleration =
                rays::acceleration::AccelerationStructures::new(device).map(Box::new);
        }
        let acceleration = self.acceleration.as_mut()?;
        let stats = acceleration.prepare(
            device,
            queue,
            (&self.models, &self.instances, &mut self.rays),
            (&mut self.ray_instances, eye, form),
        );
        self.refresh_scene_group(device);
        stats
    }

    /// Records the frame's acceleration-structure builds, which
    /// `prepare_acceleration_structures` chose, into `encoder`.
    pub(crate) fn encode_acceleration_structures(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(acceleration) = &self.acceleration {
            acceleration.encode(encoder, self.rays.source(), self.rays.instance_buffer());
        }
    }

    /// A frame that keeps the hardware path's acceleration structures but
    /// does not build them, tracing no rays: it records no builds.
    pub(crate) fn skip_acceleration_structures(&mut self) {
        if let Some(acceleration) = &mut self.acceleration {
            acceleration.skip_frame();
        }
    }

    /// Frees the hardware path's acceleration structures: a frame runs with
    /// hardware ray tracing off. A frame that turns it on again builds them
    /// anew.
    pub(crate) fn free_acceleration_structures(&mut self) {
        if let Some(mut acceleration) = self.acceleration.take() {
            acceleration.free_snapshots(&mut self.rays);
        }
    }

    /// Revision of hardware-traced deformed ray geometry, advancing when an
    /// admitted deformed BLAS builds or hardware deformed membership changes.
    pub(crate) fn deformed_ray_revision(&self) -> u64 {
        self.acceleration
            .as_ref()
            .map_or(0, |acceleration| acceleration.deformed_ray_revision())
    }

    /// The hardware path's acceleration structures.
    pub(crate) fn acceleration_structures(
        &self,
    ) -> Option<&rays::acceleration::AccelerationStructures> {
        self.acceleration.as_deref()
    }

    /// Atomically replace all glow batches. An empty list clears them.
    /// Returns `DeviceLimit` without replacing the geometry if it cannot fit.
    pub fn update_effects(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batches: &[crate::effects::GlowBatch<'_>],
    ) -> Result<(), SceneError> {
        self.transient
            .update_glow(device, queue, batches, &self.glow_shaders)
    }
    /// Replace the bounded heat triangle list; empty clears it. Invalid submissions
    /// return an error and retain the previous list. Camera-path only, before bloom/HUD.
    pub fn update_heat_distortion(
        &mut self,
        queue: &wgpu::Queue,
        vertices: &[crate::heat_distortion::HeatDistortion],
    ) -> Result<(), SceneError> {
        self.transient.update_heat(queue, vertices)
    }
    /// Replace the fog volumes (`FogVolume`), which add medium to the
    /// frame's fog where they lie; empty clears them. An invalid volume
    /// fails and keeps the previous ones, as does content exceeding device limits.
    pub fn update_fog_volumes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volumes: &[crate::FogVolume],
    ) -> Result<(), SceneError> {
        self.transient.update_fog_volumes(device, queue, volumes)
    }
    /// Replace the ground mist's world positions; empty clears it.
    /// Returns `DeviceLimit` without replacing the positions if they cannot fit.
    /// Each view uploads them, ordered from its eye, in the frames that
    /// draw them. A billboard's noise pattern follows its place in the
    /// list, so keep the order to keep each billboard's pattern.
    pub fn update_mist(
        &mut self,
        device: &wgpu::Device,
        positions: &[[f32; 3]],
    ) -> Result<(), SceneError> {
        self.transient.update_mist(device, positions)
    }
    /// The installed specular probe collection.
    pub(crate) fn specular_probes(&self) -> Option<&probes::UploadedProbes> {
        self.probes.as_ref()
    }
    /// Commits frame attempt `attempt` after its commands were submitted,
    /// when it is the frame last begun and not yet finished: what it drew
    /// (`begin_frame`) becomes what the next frame's motion is measured
    /// from (each moving instance's pose and deformation while it was
    /// visible, each instance's shader data and each material's shader
    /// parameters), and the rigid changes, static edits and footprints
    /// recorded before it are no longer pending. Edits made since it began are left to the
    /// next frame. Returns whether it committed: nothing for another
    /// attempt, one already finished or a frame of another scene.
    /// `Renderer::finish_frame` calls it.
    pub(crate) fn finish_frame(&mut self, attempt: u64) -> bool {
        if self.frame.open != Some(attempt) {
            return false;
        }
        self.frame.open = None;
        self.finish_oceans();
        for field in &mut self.water {
            field.finish();
        }
        self.instances.finish_frame(&self.models);
        self.shaders.for_inputs(|i| i.finish());
        self.finish_effect_inputs(attempt);
        self.ray_emission.finish(attempt);
        if let Some(source) = &mut self.caustics {
            source.finish(attempt);
        }
        self.materials.finish_frame();
        self.render_textures.finish_frame();
        self.sprites.finish_frame();
        if !self.scatter.is_empty() {
            for (_, p) in self.scatter.iter_mut() {
                p.finish_frame();
            }
        }
        if !self.particles.is_empty() {
            for (_, pool) in self.particles.iter_mut() {
                pool.finish();
            }
        }
        self.footprints.finish_frame();
        self.static_edits.finish();
        if let Some(acceleration) = &mut self.acceleration {
            acceleration.finish_frame();
        }
        self.frame.finished = Some(attempt);
        true
    }

    /// The attempt id of the scene's last finished frame, none before one.
    pub(crate) fn last_finished(&self) -> Option<u64> {
        self.frame.finished
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Scene {
    /// One frame begun and finished, as a renderer's submitted frame does
    /// it, for tests that edit the scene between frames.
    pub(crate) fn test_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let attempt = self.begin_frame(device, queue);
        assert!(self.finish_frame(attempt));
    }

    /// Finishes the frame last begun, as a test that began it through a
    /// renderer's prepare stage does after submitting it.
    pub(crate) fn finish_open_frame(&mut self) {
        let attempt = self.frame.open.expect("a frame was begun");
        assert!(self.finish_frame(attempt));
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Scene {
    /// Group 1's layout.
    pub(crate) fn scene_layout(&self) -> &wgpu::BindGroupLayout {
        &self.scene_layout
    }

    /// The object records, as a storage binding.
    pub(crate) fn object_records(&self) -> wgpu::BindingResource<'_> {
        self.instances.objects.buffer().as_entire_binding()
    }
}

/// The GPU memory a scene's content holds (`Scene::diagnostic_resources`,
/// re-exported as `diagnostics::SceneResources`).
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneResources {
    /// Ocean field, transform scratch and spectrum bytes.
    pub ocean: u64,
    /// Geometry, materials and BVHs across both ray buffers, excluding the
    /// separately reported instance entries. Allocated, used through the
    /// last occupied word and live bytes.
    pub ray_source: u64,
    pub ray_source_used: u64,
    pub ray_source_live: u64,
    /// Bytes reserved for object records, instance entries and light records.
    pub object_records: u64,
    pub instance_entries: u64,
    pub light_records: u64,
    /// The geometry buffers' bytes (models' positions, indices and caster
    /// clusters' indices), the bytes their content holds, and how many
    /// buffers there are.
    pub geometry: u64,
    pub geometry_live: u64,
    pub geometry_buffers: u64,
    /// The hardware path's BLASes, its models' and deforming instances',
    /// and the triangles they hold. wgpu 30 reports no acceleration
    /// structure's size.
    pub blases: u64,
    pub blas_triangles: u64,
    /// The GPU draw lists' buffers: the draw candidates', the draw sets'
    /// and the level chains' bytes, and the bytes the sets' regions take
    /// in each GPU-built view's cluster list, which holds them once for
    /// each phase it culls and, a cascade's, once more for its paired
    /// regions.
    pub draw_candidates: u64,
    pub draw_sets: u64,
    pub level_chains: u64,
    pub cluster_list: u64,
}

#[cfg(any(test, feature = "diagnostics"))]
impl Scene {
    /// The GPU memory the scene's content holds.
    pub fn diagnostic_resources(&self) -> SceneResources {
        let (ray_source_used, ray_source_live) = self.rays.words_in_use();
        let instance_entries = self.ray_instances.entry_bytes();
        let [geometry, geometry_live, geometry_buffers] = self.geometry.sizes();
        let (blases, blas_triangles) = self
            .acceleration
            .as_ref()
            .map_or((0, 0), |acceleration| acceleration.held());
        let [draw_candidates, draw_sets, level_chains] = self.candidates.bytes();
        SceneResources {
            ocean: self.oceans.iter().map(ocean::Field::bytes).sum(),
            ray_source: self.rays.allocated_bytes() - instance_entries,
            ray_source_used: ray_source_used * 4 - instance_entries,
            ray_source_live: ray_source_live * 4 - instance_entries,
            object_records: self.instances.objects.buffer().size(),
            instance_entries,
            light_records: self.lights.buffer().size(),
            geometry,
            geometry_live,
            geometry_buffers,
            blases,
            blas_triangles,
            draw_candidates,
            draw_sets,
            level_chains,
            cluster_list: u64::from(self.candidates.sets.region_end())
                * std::mem::size_of::<crate::shading::vertex::DrawInstance>() as u64,
        }
    }
}

/// One more than the unchanged records a mirrored buffer's upload writes
/// over, at most, rather than start another write: a run spans gaps of up
/// to 15 records, so moving instances interleaved with a few static ones
/// take one write. The ray instance entries, the object records and
/// shader data, and the draw candidates, sets and chains upload so.
pub(crate) const UPLOAD_GAP: u32 = 16;

// Nonnegative finite binary32 to binary16, round-to-nearest-even. Input is bounded
// to the finite binary16 range, including subnormal and underflow values.
pub(super) fn to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 255) as i32 - 127;
    if exponent < -25 {
        return 0;
    }
    let significand = (bits & 0x7fffff) | 0x800000;
    let shift = if exponent < -14 {
        (-exponent - 1) as u32
    } else {
        13
    };
    let retained = significand >> shift;
    let remainder = significand & ((1u32 << shift) - 1);
    let halfway = 1u32 << (shift - 1);
    let rounded =
        retained + u32::from(remainder > halfway || (remainder == halfway && retained & 1 != 0));
    if exponent < -14 {
        rounded as u16
    } else {
        (((exponent + 14) as u32) * 1024 + rounded) as u16
    }
}

/// A value no other scene, resource or identity generation has.
pub(crate) fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[cfg_attr(any(test, feature = "diagnostics"), track_caller)]
pub(crate) fn buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    crate::counters::buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        },
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "content_tests.rs"]
mod content_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod footprints_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod material_override_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod origin_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod streaming_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod ray_data_tests;

pub(crate) mod scatter;
