//! Prepare: the frame's uploads and views. It turns the frame's input into
//! the camera's view data and the frame's data (the directional shadow's
//! cascades, fit from the camera, baked lighting and fog, the
//! jitter antialiasing chose), uploads them, ends the motion of moving
//! instances not posed since the last submitted frame, updates the scene's
//! ray instances on frames that trace them (world-space reflections,
//! dynamic GI and ray-traced shadows) and, while
//! hardware ray tracing is in effect, chooses those frames'
//! acceleration-structure builds, which it records after the deform pass
//! (`encode_acceleration_structures`), lists the candidate lights and
//! decals for the camera's tiles (filled by `stages::light_culling`) and
//! culls them for ray hits and
//! the dynamic GI volume's probe hits, builds the camera's blended draw list
//! (culled, LOD-selected, sorted back to front) on the CPU, and prepares
//! the GPU-built lists of the camera's opaque and masked surfaces and each
//! directional shadow cascade, which the cull stage builds after the
//! deform pass (`stages::cull`). The local-light shadow atlas places its own faces
//! (`shadows::local`). For a probe capture it builds the capture's own
//! views, cascades and light and decal list (`capture`). Its scene part
//! (`run_scene`: the scene's frame, ray instances and acceleration
//! structures) runs once a frame, steered by the frame's primary view; its
//! view part (`run_view`: everything else) runs for each view.
//!
//! Reads: the frame input, the camera history and the scene. Writes:
//! `FrameViews` (view uniforms, draw lists, their draw instances and
//! clusters), the frame uniform, the scene's stale object records, draw
//! candidates, ray instances and acceleration structures.
//! Honours: the effective local lights, temporal antialiasing (the shadow
//! filter), atmosphere, baked lighting, culling, world-space reflections,
//! dynamic GI, hardware ray tracing and ray-traced shadows.
//! Timing groups: none.
use crate::content::dynamic_gi::Cascades;
use crate::scene::dynamic_gi::ProbePlacement;
use crate::scene::rays::acceleration::RayTracingStats;
use crate::settings::WorldSpaceReflections;
use crate::shading::uniforms::{FrameValues, ViewUniform};
use crate::view::cascades::MAX_SHADOW_CASCADES;
use crate::view::clusters::{BoxVolume, Clusters, ViewVolume};
use crate::view::draw_list::gpu::{camera_cull, cascade_cull};
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::effective::{Effective, HardwareRayTracing};
use crate::view::frame::FrameContext;
use crate::view::history::HistoryFrame;
use crate::view::population::{Casters, Population};
use crate::view::{FrameShadow, FrameViews, Jitter, ViewData, frame_uniform, lod::LodSelector};
use crate::view::{reflected_camera, reflection_camera};
use crate::{FrameInput, Scene};
use glam::{Mat4, Vec3};

/// A probe capture's views: the frame data its views share, each face's
/// view data, each directional shadow cascade's, and what they draw. Its
/// buffers are made once and written by each capture (`Prepare::capture`),
/// growing only when a capture needs more: a bake makes its own, and a
/// renderer keeps one for its live probes' refreshes, which so create no
/// buffer in the frame loop.
pub(crate) struct CaptureViews {
    /// The frame's `FrameUniform`, with the capture's cascades.
    pub frame: wgpu::Buffer,
    /// Each face's `ViewUniform` (`ViewData::probe_face`), in cube-face
    /// order: written for the faces the last capture rendered.
    face_views: [wgpu::Buffer; 6],
    /// Each directional shadow cascade's `ViewUniform`, nearest first.
    cascade_views: [wgpu::Buffer; MAX_SHADOW_CASCADES],
    /// How many cascades the last capture has; none without a directional
    /// shadow.
    cascade_count: usize,
    /// Each cascade's shadow group 0, over its view and `frame`, from the
    /// first capture that draws cascades.
    cascade_groups: Vec<wgpu::BindGroup>,
    /// The faces the last capture renders, in cube-face order.
    pub faces: Vec<CaptureFaceView>,
    /// What every cascade draws: the capture's unculled casters.
    pub casters: DrawList,
    /// What the faces draw (`CaptureFaceView::list`): one list of the
    /// capture's unculled instances for every face of a bake, and one a
    /// face of a live refresh, culled to its view. Lists past those the
    /// last capture built are kept for the next.
    pub lists: Vec<DrawList>,
    /// The capture's draw instances: these lists' and its local-light
    /// shadow layers'.
    pub instances: DrawInstances,
    /// The scene lights and decals its surfaces take: every light that is
    /// on, baked ones taken only by receivers without baked lighting, and
    /// every decal.
    pub clusters: Clusters,
}

/// One face of a probe capture.
#[derive(Clone, Copy)]
pub(crate) struct CaptureFaceView {
    /// Its place in cube-face order, 0..6.
    pub face: u32,
    /// What it draws, in `CaptureViews::lists`.
    pub list: usize,
}

impl CaptureViews {
    /// Views no capture has filled.
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform = |label, size: usize| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        let view = std::mem::size_of::<ViewUniform>();
        Self {
            frame: uniform(
                "probe capture frame",
                std::mem::size_of::<crate::shading::uniforms::FrameUniform>(),
            ),
            face_views: std::array::from_fn(|_| uniform("probe capture face", view)),
            cascade_views: std::array::from_fn(|_| uniform("probe capture shadow cascade", view)),
            cascade_count: 0,
            cascade_groups: Vec::new(),
            faces: Vec::new(),
            casters: DrawList::default(),
            lists: Vec::new(),
            instances: DrawInstances::default(),
            clusters: Clusters::new(device, "probe capture lights and decals"),
        }
    }

    /// Makes each cascade's shadow group 0 with `group`, of its view's
    /// buffer and the frame's, unless a capture already has: the buffers
    /// are these views' for good, so the groups are too.
    pub fn ready_cascade_groups(
        &mut self,
        group: impl Fn(&wgpu::Buffer, &wgpu::Buffer) -> wgpu::BindGroup,
    ) {
        if self.cascade_groups.is_empty() && self.cascade_count > 0 {
            self.cascade_groups = self
                .cascade_views
                .iter()
                .map(|view| group(view, &self.frame))
                .collect();
        }
    }

    /// Each of the last capture's cascades' shadow group 0, nearest first,
    /// once readied.
    pub fn cascade_groups(&self) -> &[wgpu::BindGroup] {
        &self.cascade_groups[..self.cascade_count.min(self.cascade_groups.len())]
    }

    /// The `ViewUniform` of a face the last capture rendered.
    pub fn face_view(&self, face: CaptureFaceView) -> &wgpu::Buffer {
        &self.face_views[face.face as usize]
    }
}

/// Sets the frame's directional shadow cascades to views with
/// `clip_from_world`, nearest first, and prepares each one's GPU-built list
/// of casters under the frame's `mask`, which are its own, independently of
/// the main view's.
pub(crate) fn set_cascades(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &Scene,
    views: &mut FrameViews,
    mask: u32,
    clip_from_world: impl ExactSizeIterator<Item = Mat4>,
) {
    views.cascade_count = clip_from_world.len();
    for (slot, clip_from_world) in views.cascades.iter_mut().zip(clip_from_world) {
        let view = ViewData::shadow_cascade(clip_from_world);
        slot.set(queue, view);
        let started = crate::counters::Moment::now();
        slot.list
            .prepare(device, queue, scene, cascade_cull(&view, mask), false, None);
        slot.built(started);
    }
}

/// Why the hardware path did not trace a frame that asked for it.
const NO_RAY_QUERIES: &str = "the device has no hardware ray queries: the browser's WebGPU \
    has none, and a native device has them where its adapter does and the game requested \
    graphics_device::ray_tracing_features";
const NO_MEMORY: &str = "the device's memory could not hold the scene's TLAS";
const NO_RAY_DATA: &str =
    "the scene was created with RayData::Disabled; ray queries are unavailable";

#[derive(Default)]
pub(crate) struct Prepare {
    /// The last rendered frame's hardware ray tracing.
    ray_tracing: RayTracingStats,
    /// The last rendered frame's rays trace in hardware: the scene holds
    /// its acceleration structures, prepared for it.
    hardware_rays: bool,
    /// Why the hardware path did not trace the last frame that asked for
    /// it, a frame with `Settings::hardware_ray_tracing` on.
    ray_tracing_error: Option<&'static str>,
    /// The last rendered frame asked for the hardware path on a device
    /// that has it.
    hardware_requested: bool,
}

impl Prepare {
    /// Whether a frame of `scene` under `effective` reads the ray instances
    /// and visibility mask: world-space rays, the dynamic GI volume's and
    /// ray-traced shadows do. The entries set and static edits made since
    /// the last traced frame wait for the next, so the frames that skip it
    /// leave it nothing stale.
    pub fn traces(scene: &Scene, effective: &Effective) -> bool {
        scene.ray_data() == crate::RayData::Enabled
            && (effective.world_space != WorldSpaceReflections::Off
                || (effective.dynamic_gi.is_some() && scene.dynamic_gi[0].is_some())
                || effective.ray_traced_shadows)
    }

    /// The frame's scene part, after the scene's frame began
    /// (`Scene::begin_frame`), which its primary view steers with
    /// `effective` and `input`: chooses the acceleration-structure builds
    /// while hardware ray tracing is in effect, ordered from `input`'s eye,
    /// and, when the frame is `traced` (`traces`), updates the scene's ray
    /// instances under `input`'s visibility mask.
    pub fn run_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        effective: &Effective,
        input: &FrameInput,
        traced: bool,
    ) {
        // The acceleration structures are built on the frames that trace,
        // and freed by a frame with hardware ray tracing off. The portable
        // BVHs then cover what the TLAS does not hold.
        self.ray_tracing = RayTracingStats::default();
        self.hardware_rays = false;
        self.hardware_requested =
            matches!(effective.hardware_ray_tracing, HardwareRayTracing::On(_));
        match effective.hardware_ray_tracing {
            HardwareRayTracing::Off
            | HardwareRayTracing::Unsupported
            | HardwareRayTracing::DisabledByScene => {
                scene.free_acceleration_structures();
                self.ray_tracing_error = match effective.hardware_ray_tracing {
                    HardwareRayTracing::Unsupported => Some(NO_RAY_QUERIES),
                    HardwareRayTracing::DisabledByScene => Some(NO_RAY_DATA),
                    _ => None,
                };
            }
            HardwareRayTracing::On(form) if traced => {
                let prepared =
                    scene.prepare_acceleration_structures(device, queue, input.camera.eye, form);
                self.hardware_rays = prepared.is_some();
                self.ray_tracing = prepared.unwrap_or_default();
                self.ray_tracing_error = prepared.is_none().then_some(NO_MEMORY);
            }
            HardwareRayTracing::On(_) => {
                scene.skip_acceleration_structures();
                self.ray_tracing_error = None;
            }
        }
        if traced {
            scene.update_rays(queue, input.visibility_mask, self.hardware_rays);
        }
    }

    /// A view's part: uploads the view and frame data of `input` seen with
    /// `history` and `jitter` at `render_size`, and builds the view's
    /// lists. `history`'s camera carries `jitter`'s offset. Returns the
    /// data as uploaded.
    #[allow(clippy::too_many_arguments)]
    pub fn run_view(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        input: &FrameInput,
        history: HistoryFrame,
        effective: &Effective,
        jitter: Option<Jitter>,
        render_size: [u32; 2],
        views: &mut FrameViews,
        frame_buffer: &wgpu::Buffer,
    ) -> FrameValues {
        let camera = input.camera;
        // A reflected view's near plane is its reflector's (the
        // architecture's Frame, "Planar reflections"): raster, the cull's
        // planes and the depth unprojection take the clipped projection,
        // which differs in its z row alone, and everything that takes the
        // frustum's shape or view depth the camera's own.
        let clip = |projection: glam::Mat4| {
            views
                .reflected
                .and_then(|reflected| {
                    reflected_camera::oblique(projection, camera.view, reflected.plane)
                })
                .unwrap_or(projection)
        };
        let raster_projection = clip(camera.projection);
        let stable = match views.reflected {
            Some(_) => raster_projection * camera.view,
            None => history.stable,
        };
        let mut view = ViewUniform {
            view: camera.view.to_cols_array_2d(),
            projection: raster_projection.to_cols_array_2d(),
            view_projection: stable.to_cols_array_2d(),
            inverse_view_projection: stable.inverse().to_cols_array_2d(),
            stable_view_projection: stable.to_cols_array_2d(),
            previous_view_projection: history.previous.to_cols_array_2d(),
            eye: camera.eye.to_array(),
            mip_bias: 0.,
            jitter: [0.; 2],
            viewport: [render_size[0] as f32, render_size[1] as f32],
            flags: 0,
            padding: [0; 3],
        };
        let shadow = FrameShadow::camera(
            input,
            effective.shadow_quality.cascade_size(),
            effective.shadow_filter,
            history.frames,
            scene.origin(),
        );
        let cascades = match effective.dynamic_gi {
            Some(_) => scene.dynamic_gi_placements(),
            None => Default::default(),
        };
        let mut frame = frame_uniform(
            input,
            camera.eye,
            (&scene.static_lighting, scene.irradiance_volume()),
            &shadow,
            effective.fog_layout(input),
            &cascades,
        );
        // The last submitted frame's time, at which materials' vertex
        // functions evaluate the motion they write.
        frame.previous_elapsed_seconds = history.previous_elapsed_seconds as f32;
        frame.previous_animation_phase =
            crate::shading::material::animation_phase(history.previous_elapsed_seconds);
        // The panorama's yaw in the last submitted frame, which the sky's
        // motion turns from.
        frame.previous_backdrop_yaw = history.previous_backdrop_yaw;
        // Reflections' camera unprojects the frame's depth: the clipped
        // projection where the view has one.
        let reflection_camera =
            |projection: glam::Mat4, unclipped: glam::Mat4| match views.reflected {
                Some(_) => reflection_camera::Camera::clipped(camera.view, projection, unclipped),
                None => reflection_camera::Camera::new(camera.view, projection),
            };
        views.reflection_camera = reflection_camera(raster_projection, camera.projection);
        if let Some(jitter) = jitter {
            // As Diligent's `TemporalAntiAliasing::GetJitteredProjMatrix`
            // and FSR's documented jitter translation apply it to the
            // projection, which the camera history records with the jitter
            // (`CameraFrame::jittered_projection`). Motion vectors stay
            // unjittered (`stable_view_projection`).
            let jittered = history.camera.jittered_projection();
            let projection = clip(jittered);
            let raster = projection * camera.view;
            view.view_projection = raster.to_cols_array_2d();
            view.inverse_view_projection = raster.inverse().to_cols_array_2d();
            // vertex.wgsl offsets clip xy by 2 · jitter · w.
            view.jitter = [jitter.ndc[0] / 2., jitter.ndc[1] / 2.];
            view.mip_bias = jitter.mip_bias;
            views.reflection_camera = reflection_camera(projection, jittered);
        }
        let values = FrameValues { view, frame };
        crate::counters::write_buffer(queue, frame_buffer, 0, bytemuck::bytes_of(&frame));
        views.camera.set(queue, ViewData::camera(view));
        let world_space = effective.world_space != WorldSpaceReflections::Off;
        // The camera's candidates, whose tiles the light culling stage
        // fills once the opaque depth is complete.
        views.clusters.tiles(
            device,
            queue,
            &scene.lights,
            effective.local_lights,
            &scene.decals,
            camera.view,
            camera.projection,
            render_size,
        );
        if world_space {
            // Ray hits shade with the lights and decals in the camera's
            // view, as Wicked Engine's take the frame's culled light list.
            let volume = ViewVolume::new(camera.projection * camera.view);
            views.ray_lists.list(
                device,
                queue,
                &scene.lights,
                effective.local_lights,
                |light| volume.reaches(light),
                &scene.decals,
                |decal| volume.reaches_decal(decal),
            );
        }
        // The probe rays' hits shade with the lights whose range reaches
        // their cell of a grid over the cascades' extent, the box about them
        // all, and the decals that overlap it.
        let extent = cascades
            .iter()
            .flatten()
            .map(|cascade| (cascade.volume.origin, cascade.volume.end()))
            .reduce(|(min, max), (origin, end)| (min.min(origin), max.max(end)));
        if let Some((min, max)) = extent {
            views.volume_lists.grid(
                device,
                queue,
                &scene.lights,
                effective.local_lights,
                &scene.decals,
                &BoxVolume { min, max },
            );
        }
        let mask = frame.visibility_mask;
        // The frame's CPU-built lists, these and the local-light shadow
        // faces', are built into its draw instances, which the renderer then
        // uploads.
        views.instances.clear();
        let camera_view = views.camera.view;
        let cull = effective.culling;
        let started = crate::counters::Moment::now();
        let mut camera_cull = camera_cull(&camera_view, render_size, mask, cull);
        // Ray receivers must draw the triangles the BVH/BLAS traces. A
        // displacement error bound cannot bound a grazing ray's self-hit
        // distance, nor keep a shadow ray that starts on a coarser level
        // inside the base one from that level's back faces, so keep base
        // primary geometry on both builders while world-space reflections
        // or ray-traced shadows run (NVIDIA's matching raster/ray LOD).
        let base_geometry = effective.base_primary_geometry();
        if base_geometry {
            camera_cull.flags &= !crate::shading::culling::CULL_LOD;
        }
        views.camera.list.prepare(
            device,
            queue,
            scene,
            camera_cull,
            effective.occlusion_culling,
            views.reflected.map(|reflected| reflected.reflector),
        );
        views.camera.built(started);
        let lod = if base_geometry {
            None
        } else {
            LodSelector::new(camera.view, camera.projection, render_size)
        };
        // The camera's sprite batches, whose blended ones split the blended
        // list where they stand.
        views.sprites.build(scene, &camera_view);
        // Where changed live instances stand, which the frame marks where its
        // antialiasing reads the temporal masks and it continues the view's
        // history (M-23); a footprint listed has the frame bind them (F-15).
        if (effective.taa || effective.fsr) && history.valid {
            views
                .footprints
                .build(&mut views.instances, scene, &camera_view, mask);
        } else {
            views.footprints.clear();
        }
        views.blended.build(
            &mut views.instances,
            scene,
            &camera_view,
            Some(mask),
            Population::Blended {
                lod,
                cull,
                barriers: views.sprites.blended_depths(),
            },
        );
        let cascades = shadow.cascades.as_slice().iter();
        set_cascades(
            (device, queue),
            scene,
            views,
            mask,
            cascades.map(|cascade| cascade.clip_from_world),
        );
        values
    }

    /// Records the frame's acceleration-structure builds that `run` chose,
    /// after the deform pass and before any pass traces.
    pub fn encode_acceleration_structures(&self, ctx: &mut FrameContext<'_>) {
        ctx.scene.encode_acceleration_structures(ctx.encoder);
    }

    /// The last rendered frame's hardware ray tracing.
    pub fn ray_tracing_stats(&self) -> RayTracingStats {
        self.ray_tracing
    }

    /// Whether the last rendered frame's rays trace in hardware.
    pub fn hardware_rays(&self) -> bool {
        self.hardware_rays
    }

    /// Why the hardware path did not trace the last frame that asked for it.
    pub fn ray_tracing_error(&self) -> Option<&'static str> {
        self.ray_tracing_error
    }

    /// Whether the last rendered frame asked for the hardware path on a
    /// device that has it.
    pub fn hardware_requested(&self) -> bool {
        self.hardware_requested
    }

    /// Fills `views` with the views of faces `faces` (of 0..6) of a probe
    /// capture at `center` of the instances `content` holds (a bake's static
    /// ones, a live refresh's moving ones too), each face's list culled to
    /// its view when `culled` and without the materials of the visibility
    /// groups `hidden`, which still cast into its cascades, with `input`'s
    /// lights, the directional shadow's cascades about `center` in maps of
    /// `cascade_size` texels and, when `local_lights`, the scene's lights,
    /// without their shadow, lit by the `dynamic_gi` cascades whose probes
    /// group 0 binds. It writes `views`' buffers and creates none but to
    /// grow one. A capture has no fog: completion fogs what reflects it at
    /// the receiver.
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        input: &FrameInput,
        local_lights: bool,
        (center, content): (Vec3, Casters),
        (faces, culled, hidden): (std::ops::Range<u32>, bool, u32),
        cascade_size: u32,
        dynamic_gi: &Cascades<ProbePlacement>,
        views: &mut CaptureViews,
    ) {
        let shadow = FrameShadow::capture(input, center, cascade_size, scene.origin());
        let frame = frame_uniform(
            input,
            center,
            (&scene.static_lighting, scene.irradiance_volume()),
            &shadow,
            None,
            dynamic_gi,
        );
        let write = |buffer: &wgpu::Buffer, bytes: &[u8]| {
            crate::counters::write_buffer(queue, buffer, 0, bytes);
        };
        write(&views.frame, bytemuck::bytes_of(&frame));
        let mask = Some(frame.visibility_mask);
        views.instances.clear();
        // Every cascade draws the same unculled content.
        let cascades = shadow.cascades.as_slice();
        views.cascade_count = cascades.len();
        for (index, cascade) in cascades.iter().enumerate() {
            let view = ViewData::shadow_cascade(cascade.clip_from_world);
            if index == 0 {
                views.casters.build(
                    &mut views.instances,
                    scene,
                    &view,
                    mask,
                    Population::CaptureShadow(content),
                );
            }
            write(
                &views.cascade_views[index],
                bytemuck::bytes_of(&view.uniform),
            );
        }
        // A bake's faces draw one list of its unculled content; a live
        // refresh's each draw their own, culled to the face's view.
        views.faces.clear();
        let mut built = 0;
        for face in faces {
            let view = ViewData::probe_face(center, face as u8);
            if culled || built == 0 {
                if views.lists.len() == built {
                    views.lists.push(DrawList::default());
                }
                views.lists[built].build(
                    &mut views.instances,
                    scene,
                    &view,
                    mask.map(|mask| mask & !hidden),
                    Population::ProbeFace { content, culled },
                );
                built += 1;
            }
            write(
                &views.face_views[face as usize],
                bytemuck::bytes_of(&view.uniform),
            );
            views.faces.push(CaptureFaceView {
                face,
                list: built - 1,
            });
        }
        views.clusters.list(
            device,
            queue,
            &scene.lights,
            local_lights,
            |_| true,
            &scene.decals,
            |_| true,
        );
    }
}
