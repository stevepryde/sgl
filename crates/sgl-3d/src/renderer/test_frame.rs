//! Fixture access to the renderer's stages: a renderer with its one view
//! driven one frame at a time as before views, a frame prepared as `render`
//! prepares it, then single stage operations, for tests that observe one
//! stage's output.
use super::{Renderer, View, ViewError, ViewFrame, ViewOutput};
use crate::settings::Settings;
use crate::shading::uniforms::FrameValues;
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::effective::Effective;
use crate::view::frame::FrameContext;
use crate::view::history::HistoryFrame;
use crate::view::pipelines::GeometryPass;
use crate::view::population::Population;
use crate::{FrameInput, Scene};

/// The context of `frame`, borrowing the renderer's lent resources.
macro_rules! context {
    ($renderer:expr, $device:expr, $queue:expr, $encoder:expr, $scene:expr, $frame:expr) => {
        FrameContext {
            #[cfg(feature = "diagnostics")]
            ray_frames: &mut $renderer.renderer.shared.ray_frames,
            device: $device,
            queue: $queue,
            encoder: $encoder,
            timing: None,
            effective: &$frame.effective,
            sizes: $renderer.view.sizes,
            targets: &$renderer.view.targets,
            surface: $renderer.view.targets.surface(false),
            scene: $scene,
            values: &$frame.values,
            input: &$frame.input,
            views: &$renderer.view.views,
            bindings: &mut $renderer.view.bindings,
            pipelines: &mut $renderer.renderer.shared.pipelines,
            compiler: &$renderer.renderer.shared.compiler,
            history: $frame.history,
            hardware_rays: crate::view::frame::HardwareRays::of(
                &$frame.effective,
                $scene,
                $renderer.renderer.shared.prepare.hardware_rays(),
                $renderer.renderer.shared.ray_form.as_ref(),
            ),
        }
    };
}

/// A renderer and its one view, for tests that render one camera: the
/// renderer's methods through `Deref`, and the single-view frame.
pub(crate) struct TestRenderer {
    pub renderer: Renderer,
    pub view: View,
}

impl std::ops::Deref for TestRenderer {
    type Target = Renderer;
    fn deref(&self) -> &Renderer {
        &self.renderer
    }
}

impl std::ops::DerefMut for TestRenderer {
    fn deref_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }
}

/// A frame prepared by `TestRenderer::prepare_test_frame`.
pub(crate) struct TestFrame {
    effective: Effective,
    /// The lights its ray-traced shadow slots may hold.
    slot_lights: crate::stages::shadows::traced::slots::SlotLights,
    values: FrameValues,
    input: FrameInput,
    history: HistoryFrame,
}

impl TestRenderer {
    /// A renderer and a view of `output_format` at `output_size` physical
    /// pixels (`View::new`).
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        output_size: [u32; 2],
        device_scale: f32,
        settings: &Settings,
    ) -> Result<Self, ViewError> {
        let renderer = Renderer::new(device);
        let view = View::new(
            &renderer,
            device,
            queue,
            output_format,
            output_size,
            device_scale,
            settings,
        )?;
        Ok(Self { renderer, view })
    }

    /// One frame of `scene` seen by the view alone (`Renderer::render`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &mut Scene,
        input: &FrameInput,
        settings: &Settings,
        output: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        self.renderer.render(
            device,
            queue,
            encoder,
            scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input,
                settings,
                output: ViewOutput::Texture(output),
                timing,
            }],
        );
    }

    /// `Renderer::capture_specular_probe` with the view's shadow maps.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_specular_probe(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        input: &FrameInput,
        settings: &Settings,
        center: glam::Vec3,
        face_size: u32,
    ) -> Result<crate::SpecularProbeRadiance, crate::ProbeError> {
        self.renderer.capture_specular_probe(
            device,
            queue,
            scene,
            &mut self.view,
            input,
            settings,
            center,
            face_size,
        )
    }

    pub(crate) fn targets(&self) -> &crate::view::targets::SharedTargets {
        &self.view.targets
    }

    /// The deferred dynamic GI light the last frame kept, where it kept it
    /// (`Diagnostics::capture_dynamic_gi_light`).
    pub(crate) fn dynamic_gi_light(&self) -> Option<&wgpu::TextureView> {
        self.view.reflections.deferred_light()
    }

    /// The fog's froxels the last frame wrote, the froxels it integrated
    /// and its integrated volume.
    pub(crate) fn fog_volumes(&self) -> [&wgpu::TextureView; 3] {
        self.view.fog.test_volumes()
    }

    /// The last frame's ray-traced shadow mask and slot table, where the
    /// stage ran.
    pub(crate) fn traced_shadows(
        &self,
    ) -> Option<(
        &wgpu::TextureView,
        crate::shading::shadow_mask::ShadowMaskSlots,
    )> {
        self.view.traced_shadows.last()
    }

    /// The last frame's contact mask, where the contact shadow stage ran.
    pub(crate) fn contact_shadows(&self) -> Option<&wgpu::TextureView> {
        self.view.contact_shadows.last()
    }

    /// The ray-traced shadow denoiser's moments of slot table word `word`
    /// the last frame wrote, where the stage ran and the word has held a
    /// light.
    pub(crate) fn traced_shadow_moments(&self, word: usize) -> Option<&wgpu::TextureView> {
        self.view.traced_shadows.last_moments(word)
    }

    /// The ray-traced shadow trace's hits the last frame wrote, where the
    /// stage ran (`TracedShadows::last_hits`).
    pub(crate) fn traced_shadow_hits(&self) -> Option<&wgpu::TextureView> {
        self.view.traced_shadows.last_hits()
    }

    /// The world-space reflection stage, once a frame ran it.
    pub(crate) fn world_reflections(
        &self,
    ) -> Option<&crate::stages::reflections::world::WorldReflections> {
        self.view.reflections.world()
    }

    /// The motion-blurred frame, once motion blur has run.
    pub(crate) fn motion_blurred(&self) -> Option<&wgpu::TextureView> {
        self.view.motion_blur.output()
    }

    /// A renderer of HDR output at `size` for `settings`.
    pub(crate) fn for_test(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: [u32; 2],
        settings: &Settings,
    ) -> Self {
        Self::new(
            device,
            queue,
            crate::shading::gbuffer::COLOR,
            size,
            1.,
            settings,
        )
        .unwrap()
    }

    /// Prepares the frame of `scene` that `input` describes as `render`
    /// does, without antialiasing's jitter: group 0, the views, their draw
    /// lists and uniforms, and, in submissions of their own, the cull
    /// stage's early phase, which builds the GPU-built lists, and the sky
    /// stage's tables.
    pub(crate) fn prepare_test_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        input: &FrameInput,
        settings: &Settings,
    ) -> TestFrame {
        let input = *input;
        let Self { renderer, view } = self;
        let shared = &mut renderer.shared;
        let mut effective = super::effective::resolve(
            settings,
            &input,
            super::effective::SceneContent::of(scene, &input),
            shared.device(false, view.cull.occlusion_supported()),
        );
        let gbuffer = super::effective::gbuffer_targets(scene, effective.source_id);
        effective.fused = effective.fused && shared.pipelines.fused_fits(gbuffer);
        if view.targets.fit(device, gbuffer, effective.deferred_gi) {
            view.reflections.forget_inputs();
            if let Some(post_fx) = view.post_fx.as_mut() {
                post_fx.forget_inputs();
            }
        }
        shared.pipelines.specialise_for(
            effective.layers,
            scene,
            effective.shadow_filter == crate::view::effective::ShadowFilter::Soft,
        );
        let mut history = view.begin_history(scene, &input, false);
        let traced = crate::stages::prepare::Prepare::traces(scene, &effective);
        scene.begin_frame(device, queue);
        shared
            .prepare
            .run_scene(device, queue, scene, &effective, &input, traced);
        crate::stages::prepare::Prepare::camera_draws(
            scene,
            &input,
            history,
            &effective,
            None,
            view.sizes,
            &mut view.views,
        );
        let occlusion_plan = view.cull.plan_occlusion(
            effective.occlusion_culling,
            view.sizes.render,
            history.previous_camera.is_some(),
            effective.culling,
            scene
                .candidates
                .end()
                .max(u32::from(!scene.scatter.is_empty())),
        );
        shared
            .dynamic_gi
            .prepare(device, scene, &effective, &input, &shared.compiler);
        let values = crate::stages::prepare::Prepare::run_view(
            device,
            queue,
            scene,
            &input,
            history,
            &effective,
            occlusion_plan.late_phase(),
            view.sizes.render,
            &mut view.views,
            &view.bindings.frame,
            shared.dynamic_gi.uniform(),
        );
        view.history
            .set_primary_sun(&mut history, values.frame.primary_sun);
        let cascade_count = (values.frame.shadow_cascade_count as usize)
            .min(crate::view::cascades::MAX_SHADOW_CASCADES);
        crate::stages::prepare::set_cascades(
            (device, queue),
            scene,
            &mut view.views,
            values.frame.visibility_mask,
            values.frame.shadow_cascades[..cascade_count]
                .iter()
                .map(|cascade| glam::Mat4::from_cols_array_2d(&cascade.clip_from_world)),
        );
        if scene.materials.counts.holds_receivers() {
            view.targets.hold_surface(device);
        }
        let view = &mut self.view;
        view.shadows.resize(device, effective.shadow_quality);
        view.shadows.local.place(
            scene,
            (input.camera.view, input.camera.projection),
            effective.local_lights,
        );
        let mut slot_lights = crate::stages::shadows::traced::slots::SlotLights::default();
        slot_lights.fill(&input, &values, scene, view.shadows.local.ranking());
        let narrowed = super::effective::shadow_stages(
            effective,
            renderer.shared.prepare.hardware_rays(),
            &slot_lights,
        );
        // A fixture's frame draws every map, whatever reads it.
        view.shadows.local.prepare(
            device,
            queue,
            &view.bindings,
            (scene, &mut view.views.instances),
            crate::stages::shadows::local::ShadowFrame {
                eye: input.camera.eye,
                mask: values.frame.visibility_mask,
                time: input.elapsed_seconds,
                primary_sun: values.frame.primary_sun,
                layers: effective.layers,
            },
            narrowed.shadow_maps.local,
        );
        view.views.instances.upload(device, queue);
        view.fog.prepare(
            device,
            (effective.fog, effective.aerial_perspective),
            view.sizes.render,
        );

        let Self { renderer, view } = self;
        let shared = &renderer.shared;
        let effective = narrowed;
        view.sky.prepare(
            (device, &crate::view::compile::Compiler::new(device)),
            &input,
            input.camera.eye,
            effective.aerial_perspective,
            scene.applied_sky_layer(&input),
        );
        view.opaque.backdrop.set_layer(view.sky.layer_bindings());
        let mut encoder = device.create_command_encoder(&Default::default());
        view.sky.encode_planned((queue, &mut encoder), None);
        queue.submit([encoder.finish()]);
        view.bindings.refresh(
            device,
            scene,
            crate::view::bindings::EnvironmentViews::resolve(
                &scene.environments,
                &input.environment,
                view.sky.views(),
            ),
            &view.views,
            view.shadows.maps(),
            view.fog.volume(),
            (shared.dynamic_gi.atlas(), shared.dynamic_gi.generation()),
        );
        let frame = TestFrame {
            effective,
            slot_lights,
            values,
            input,
            history,
        };
        self.cull_test_views(device, queue, scene, &frame);
        frame
    }

    /// Replaces the prepared frame's directional shadow with one cascade of
    /// view-projection `clip_from_world` and its casters, as prepare builds
    /// them and the cull stage culls them, for fixtures that need a known
    /// shadow view.
    pub(crate) fn set_test_cascade(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        scene: &Scene,
        frame: &TestFrame,
        clip_from_world: glam::Mat4,
    ) {
        let (device, queue) = gpu;
        crate::stages::prepare::set_cascades(
            gpu,
            scene,
            &mut self.view.views,
            frame.values.frame.visibility_mask,
            std::iter::once(clip_from_world),
        );
        self.cull_test_views(device, queue, scene, frame);
    }

    /// The deform pass and the cull stage's early phase over the prepared
    /// views, in a submission of their own.
    fn cull_test_views(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        frame: &TestFrame,
    ) {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.shared.deform.dispatch(
            (device, &crate::view::compile::Compiler::new(device)),
            queue,
            &mut encoder,
            scene,
            None,
        );
        let mut ctx = context!(self, device, queue, &mut encoder, scene, frame);
        self.view.cull.encode_early(&mut ctx);
        queue.submit([encoder.finish()]);
    }

    /// The camera's directional shadow cascades (into the renderer's layers,
    /// or the first into `target`) and the local-light shadow faces, as
    /// `render` encodes them.
    pub(crate) fn encode_test_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        frame: &TestFrame,
        target: Option<&wgpu::TextureView>,
    ) {
        let layer = target.map(|target| {
            std::mem::replace(&mut self.view.shadows.directional.layers[0], target.clone())
        });
        let mut ctx = context!(self, device, queue, encoder, scene, frame);
        self.view.shadows.encode_local(&mut ctx);
        self.view.shadows.encode_directional(&mut ctx);
        if let Some(layer) = layer {
            self.view.shadows.directional.layers[0] = layer;
        }
    }

    /// The opaque stage of `frame`, fused or split, with the ambient
    /// occlusion its settings choose, in the parts and order `render`
    /// encodes them.
    pub(crate) fn encode_test_opaque(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        frame: &mut TestFrame,
        fused: bool,
    ) {
        frame.effective.fused = fused;
        let mut ctx = context!(self, device, queue, encoder, scene, frame);
        super::view_stages::encode_opaque(
            &mut self.view.opaque,
            &mut self.view.cull,
            &mut self.view.light_culling,
            (
                &mut self.view.traced_shadows,
                &mut self.view.contact_shadows,
            ),
            &frame.slot_lights,
            &mut ctx,
        );
    }

    /// The transparent stage's volume layers, then its blended surfaces,
    /// glow and mist into `beauty`, over the renderer's depth target.
    pub(crate) fn encode_test_transparent(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        frame: &TestFrame,
        beauty: &wgpu::TextureView,
    ) {
        let mut ctx = context!(self, device, queue, encoder, scene, frame);
        self.view.transparent.encode_volumes(&mut ctx);
        self.view.transparent.order_mist(&ctx);
        self.view.transparent.encode(
            &mut ctx,
            crate::stages::transparent::Beauty::Incident(beauty),
        );
    }

    /// The receiver pass of `frame`, after its opaque stage, then the
    /// volume layers and the blended draw onto the composite, as `render`
    /// encodes them, composing
    /// `reflections` as the screen-space method's result.
    pub(crate) fn encode_test_receivers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        frame: &TestFrame,
        reflections: Option<&wgpu::TextureView>,
    ) {
        let mut ctx = context!(self, device, queue, encoder, scene, frame);
        let drew = self.view.transparent.encode_receivers(&mut ctx);
        ctx.surface = self.view.targets.surface(drew);
        self.view.transparent.encode_volumes(&mut ctx);
        self.view.transparent.order_mist(&ctx);
        self.view.transparent.encode(
            &mut ctx,
            crate::stages::transparent::Beauty::Composite { reflections },
        );
    }

    /// Draws the camera's GPU-built draw list with `kind` into `pass` under
    /// the camera's lit group 0; `Forward` draws the sky after it, as a
    /// probe capture face does. `Fused` shades at the depth a prepass left
    /// (`encode_test_depth_prepass`).
    pub(crate) fn draw_test_camera(
        &mut self,
        scene: &Scene,
        pass: &mut wgpu::RenderPass<'_>,
        kind: GeometryPass,
    ) {
        pass.set_bind_group(0, self.view.bindings.camera_lit(), &[]);
        self.view
            .views
            .camera
            .list
            .draw(scene, &mut self.renderer.shared.pipelines, pass, kind);
        if kind == GeometryPass::Forward {
            self.view.opaque.draw_backdrop(
                &self.renderer.shared.compiler,
                pass,
                self.view.bindings.camera_unlit(),
            );
        }
    }

    /// The fused form's depth prepass of the camera's GPU-built draw list
    /// into `depth`, cleared first, for a pass that then draws `Fused` at it
    /// with `draw_test_camera`, loading it.
    pub(crate) fn encode_test_depth_prepass(
        &mut self,
        scene: &Scene,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test depth prepass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        self.draw_test_camera(scene, &mut pass, GeometryPass::Depth);
    }

    /// The camera's lit group 0, as the frame binds it.
    pub(crate) fn test_camera_lit(&self) -> &wgpu::BindGroup {
        self.view.bindings.camera_lit()
    }

    /// World-space ray hits' lit group 0, as the frame binds it.
    pub(crate) fn test_ray_hit_lit(&self) -> &wgpu::BindGroup {
        self.view.bindings.ray_hit_lit()
    }

    pub(crate) fn test_dynamic_gi(&self) -> &crate::stages::dynamic_gi::DynamicGi {
        &self.shared.dynamic_gi
    }

    pub(crate) fn test_lit_layout(&self) -> &wgpu::BindGroupLayout {
        &self.view.bindings.lit.layout
    }

    /// What each phase of the last frame appended to the camera's sets: the
    /// early phase's draw instances, then the late phase's.
    pub(crate) fn test_camera_phases(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
    ) -> [Vec<crate::shading::vertex::DrawInstance>; 2] {
        crate::view::draw_list::gpu::read_phases(&self.view.views.camera.list, device, queue, scene)
    }

    /// The cull stage's depth pyramid, once a frame culled occlusion.
    pub(crate) fn test_pyramid(&self) -> Option<&wgpu::Texture> {
        self.view.cull.pyramid()
    }

    /// The shader modules and pipelines it holds for game shaders.
    pub(crate) fn test_shader_programs(&self) -> (usize, usize) {
        self.renderer.shared.pipelines.shader_programs()
    }

    /// Whether this device writes the G-buffer and lighting in one pass.
    pub(crate) fn test_fused_supported(&self) -> bool {
        self.renderer.shared.pipelines.fused_supported()
    }

    /// Whether this device fits `Fused` with `targets`.
    pub(crate) fn test_fused_fits(&self, targets: crate::shading::gbuffer::GBufferTargets) -> bool {
        self.renderer.shared.pipelines.fused_fits(targets)
    }

    /// Whether the G-buffer pass writes anisotropy itself.
    pub(crate) fn test_anisotropy_inline(&self) -> bool {
        self.renderer.shared.pipelines.anisotropy_inline
    }

    /// The reflections stage.
    pub(crate) fn test_reflections(&self) -> &crate::stages::reflections::Reflections {
        &self.view.reflections
    }

    /// The last frame's FSR context.
    pub(crate) fn test_fsr(&self) -> Option<&crate::stages::antialiasing::fsr::Fsr> {
        self.view.antialiasing.fsr()
    }

    /// Marks the prepared camera view as a probe capture face's, so surfaces
    /// shade as captures shade them.
    pub(crate) fn test_view_as_capture(&mut self, queue: &wgpu::Queue) {
        let mut view = self.view.views.camera.view;
        view.uniform.flags |= crate::shading::uniforms::VIEW_PROBE_CAPTURE;
        self.view.views.camera.set(queue, view);
    }

    /// Draws the static capture-visible instances, whole and double-sided, into a
    /// colour pass with depth under the camera's lit group 0 of the
    /// prepared frame: a probe face's population and pipeline from the camera.
    pub(crate) fn draw_static(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        scene: &Scene,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let (device, queue) = gpu;
        let mut instances = DrawInstances::default();
        let mut list = DrawList::default();
        list.build(
            &mut instances,
            scene,
            &crate::view::ViewData::camera(bytemuck::Zeroable::zeroed()),
            None,
            Population::ProbeFace {
                content: crate::view::population::Casters::Static,
                culled: false,
            },
        );
        pass.set_bind_group(0, self.view.bindings.camera_lit(), &[]);
        instances.upload(device, queue);
        list.draw(
            scene,
            &mut self.renderer.shared.pipelines,
            &instances,
            pass,
            GeometryPass::Forward,
        );
    }
}

// Defect: recording an automatic frame consumes the fixed-to-automatic
// reset even if its encoder is abandoned. Read the GPU exposure: a retry
// must snap to the bright frame's target, then resume authored adaptation
// after finish_frame rather than resetting every later frame.
#[test]
fn abandoned_automatic_exposure_still_snaps_then_adapts_after_finish() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let settings = Settings {
        antialiasing: crate::settings::Antialiasing::Off,
        bloom: crate::settings::Bloom::Off,
        ..Default::default()
    };
    let size = [16, 16];
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let output = crate::view::targets::target(
        &device,
        "exposure lifecycle",
        size,
        crate::shading::gbuffer::COLOR,
    );
    let mut input = FrameInput::new(crate::Camera {
        view: glam::Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: glam::Vec3::ZERO,
    });
    input.backdrop = crate::Backdrop::Color([16.; 3]);
    input.frame_time_ms = 0.;
    for frame in 0..4 {
        if frame == 1 {
            input.exposure.automatic = Some(crate::AutoExposure {
                speed_brighten: 0.,
                speed_darken: 0.,
                ..Default::default()
            });
        }
        if frame == 3 {
            input.backdrop = crate::Backdrop::Color([1.; 3]);
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            &settings,
            &output,
            None,
        );
        if frame == 1 {
            drop(encoder);
            continue;
        }
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
        if frame >= 2 {
            let multiplier: f32 = bytemuck::pod_read_unaligned(&crate::test_support::read(
                &device,
                &queue,
                renderer.view.exposure.texture(),
                4,
            ));
            assert!(
                (multiplier.log2() + 4.).abs() < 0.3,
                "frame {frame}: snap to luminance 16 then hold at zero speed: {multiplier}"
            );
        }
    }
}
