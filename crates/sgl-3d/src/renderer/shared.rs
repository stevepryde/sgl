//! What every view of a scene shares: the bind group layouts and the
//! geometry pipeline cache, prepare's scene part, the mip chain stage, the
//! deform stage, the dynamic GI stage with its clipmaps, the probe
//! prefilter's programs and the device's ray-query form. A
//! frame's scene work runs once, in its primary view's stage order
//! (`prepare_view::begin_view`, `Role`).
use super::effective;
use crate::FrameInput;
use crate::Scene;
use crate::stages::post::smaa::Tables as SmaaTables;
use crate::stages::{
    deform::Deform, dynamic_gi::DynamicGi, mip_chains::MipChains, prepare::Prepare,
    probe_prefilter::PrefilterPrograms,
};
use crate::view::bindings::Layouts;
use crate::view::compile::Compiler;
use crate::view::effective::Effective;
use crate::view::pipelines::GeometryPipelines;
use crate::view::trace_paths::DeviceRayForm;

pub(super) struct Shared {
    /// The pass in progress, a frame or a planning pass, and what a
    /// planning pass queued (`view::compile`), which the geometry pipeline
    /// cache's slots follow.
    pub compiler: Compiler,
    #[cfg(feature = "diagnostics")]
    pub ray_frames: crate::view::ray_observation::RayFrames,
    pub layouts: Layouts,
    pub pipelines: GeometryPipelines,
    /// Prepare's scene part: the frame's acceleration structures.
    pub prepare: Prepare,
    /// Builds the mip chains of the decoded images added since it last ran.
    pub ray_producers: crate::stages::ray_producers::RayProducers,
    pub mip_chains: MipChains,
    pub ocean: crate::stages::ocean::Synthesis,
    pub water: crate::stages::water::Water,
    pub deform: Deform,
    /// The dynamic GI stage, shared by every view.
    pub dynamic_gi: DynamicGi,
    /// The device traces rays in hardware, in this form.
    pub ray_form: Option<DeviceRayForm>,
    /// SMAA's lookup tables, from the first frame a view may run SMAA
    /// (`frame::render`).
    pub smaa_tables: Option<SmaaTables>,
    /// The lists a frame gathers, kept between frames (AR-14).
    pub frame: super::frame::FrameScratch,
    /// The probe prefilter's programs, which every capture shares: a bake,
    /// a live refresh and `Renderer::compile`'s planning capture.
    pub probe_prefilter: PrefilterPrograms,
    /// The last primary frame's scene-wide material anisotropy (`(scene_id, aniso)`),
    /// preserved across live probe refreshes so a lower-tier secondary view does
    /// not rebuild every scene material bind group twice per frame.
    pub primary_scene_anisotropy: Option<(u64, u16)>,
}

impl Shared {
    /// The resources shared by every view on this device.
    pub fn new(device: &wgpu::Device) -> Self {
        let layouts = Layouts::new(device);
        let dynamic_gi = DynamicGi::new(device);
        let compiler = Compiler::new(device);
        let pipelines = GeometryPipelines::new(
            device,
            &compiler,
            &layouts.lit,
            [
                &layouts.shadow,
                &layouts.scene,
                &layouts.blended,
                &layouts.shadow_mask,
                &layouts.contact_shadow,
                &layouts.caster_positions,
            ],
        );
        // The form recorded for the device's backend
        // (`shading::scene_rays::METAL_FORM`, `LOWERED_FORM`).
        let ray_form = crate::scene::rays::acceleration::supported(device).then(|| {
            DeviceRayForm::new(crate::shading::RayQueryForm::of_backend(
                device.adapter_info().backend,
            ))
        });
        Self {
            compiler,
            #[cfg(feature = "diagnostics")]
            ray_frames: Default::default(),
            layouts,
            pipelines,
            prepare: Prepare::default(),
            mip_chains: MipChains::default(),
            ray_producers: Default::default(),
            ocean: Default::default(),
            water: Default::default(),
            deform: Deform::new(device),
            dynamic_gi,
            ray_form,
            smaa_tables: None,
            frame: Default::default(),
            probe_prefilter: PrefilterPrograms::default(),
            primary_scene_anisotropy: None,
        }
    }

    /// What the device gives a view's effective configuration, with that
    /// view's FSR and occlusion culling support.
    pub fn device(&self, fsr_running: bool, occlusion_supported: bool) -> effective::Device {
        effective::Device {
            fsr_running,
            fused_supported: self
                .pipelines
                .fused_fits(crate::shading::gbuffer::GBufferTargets::default()),
            occlusion_supported,
            ray_queries: self.ray_form.as_ref().map(DeviceRayForm::form),
            tier: self.pipelines.tier,
        }
    }

    /// Select the primary view's geometry specialisation and material
    /// filtering, build the mip chains that wait, then prepare the scene.
    /// Update ray instances when any view traces (`Prepare::traces`).
    pub fn run_scene(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        scene: &mut Scene,
        effective: &Effective,
        input: &FrameInput,
        (traced, timing): (bool, Option<&crate::timing::GpuTiming>),
    ) {
        self.pipelines.specialise_for(
            effective.layers,
            scene,
            effective.shadow_filter == crate::view::effective::ShadowFilter::Soft,
        );
        scene
            .materials
            .set_anisotropy(device, &scene.render_textures, effective.anisotropy);
        self.primary_scene_anisotropy = Some((scene.id, effective.anisotropy));
        self.build_mip_chains((device, queue), scene, timing);
        self.prepare
            .run_scene(device, queue, scene, effective, input, traced);
    }

    /// Builds the mip chains of `scene`'s decoded images added since the
    /// last frame or capture, before anything draws its materials, timed in
    /// `timing`.
    pub fn build_mip_chains(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        scene: &mut Scene,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        self.mip_chains.build(
            &self.compiler,
            gpu,
            scene.materials.chains(),
            &scene.rays,
            timing,
        );
    }
}
