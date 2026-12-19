//! Cull, the GPU draw lists' builder (the architecture's "GPU draw lists
//! and occlusion culling"): prepare's last GPU step, after the deform pass
//! and the acceleration-structure builds, runs the early phase for every
//! GPU-built view, the camera's opaque and masked surfaces and each
//! directional cascade's casters: the instance cull over the scene's draw
//! candidates, its finalize, then the section cull over the candidates it
//! passed, appending their sections to their sets' draws (cull.wgsl).
//! While occlusion culling runs, the renderer encodes its other two parts
//! between the opaque stage's depth parts: the late phase
//! (`encode_late`: the depth pyramid from the early set's depth, then the
//! late instance cull, its finalize and the late section cull) and the
//! pyramid again from the complete depth (`encode_pyramid`), which the next
//! frame's early phase tests against. It owns its pipelines, their layouts,
//! the bind groups over what the renderer lends it and the camera's depth
//! pyramid, its history, and nothing a pass draws from: each view's lists
//! are the view's (`view::draw_list::gpu`).
//!
//! Reads: the scene's draw candidates, sets, level chains, object records
//! (their poses and previous poses) and ray source (its section tables),
//! each GPU-built view's cull, the camera history's matrices and jitter,
//! and the opaque depth. Writes: each GPU-built view's lists, dispatch,
//! cluster lists and draws; its depth pyramid. Honours: the culling layer
//! and the visibility mask, through each view's cull; occlusion culling,
//! through whether the camera's list culls a late phase. History: the
//! pyramid, the last submitted frame's build; a frame whose camera history
//! restarted, or whose last submitted frame built none, tests no occlusion
//! early. Timing groups: `cull`, `depth pyramid`, `cull late`.
pub(crate) mod pyramid;
pub(crate) mod scatter;

use crate::shading::Module;
use crate::shading::culling::{
    CullOcclusion, DISPATCH_EARLY_SECTIONS, DISPATCH_LATE_INSTANCES, DISPATCH_LATE_SECTIONS,
    OCCLUSION_EARLY,
};
use crate::view::FrameViews;
use crate::view::compile::{Compiled, Compiler, Creation, Creator, SharedModule};
use crate::view::draw_list::gpu::CullBuffers;
use crate::view::frame::FrameContext;
use pyramid::{Builder, Pyramid, SUPPORTED_STORAGE_TEXTURES};

pub(crate) static CULL: Module = Module {
    name: "cull",
    source: sgl_post_fx::embed_wgsl!("cull.wgsl"),
    deps: &[
        &crate::shading::CULLING,
        &crate::shading::UNIFORMS,
        &crate::shading::SCENE_SOURCE,
        &crate::shading::DRAW_INSTANCE,
    ],
};
/// The entry points the cull's pipelines are created with: each phase's
/// instance test, finalisation and section test.
pub(crate) const CULL_INSTANCES_ENTRY: &str = "cull_instances";
pub(crate) const CULL_FINALIZE_ENTRY: &str = "cull_finalize";
pub(crate) const CULL_SECTIONS_ENTRY: &str = "cull_sections";
pub(crate) const CULL_INSTANCES_LATE_ENTRY: &str = "cull_instances_late";
pub(crate) const CULL_FINALIZE_LATE_ENTRY: &str = "cull_finalize_late";
pub(crate) const CULL_SECTIONS_LATE_ENTRY: &str = "cull_sections_late";

/// The bindings cull.wgsl declares.
mod binding {
    pub const VIEW: u32 = 0;
    pub const CANDIDATES: u32 = 1;
    pub const CHAINS: u32 = 2;
    pub const OBJECTS: u32 = 3;
    pub const SETS: u32 = 4;
    pub const LISTS: u32 = 5;
    pub const SOURCE: u32 = 6;
    pub const REGIONS: u32 = 7;
    pub const DRAWS: u32 = 8;
    pub const DISPATCH: u32 = 9;
    pub const PYRAMID: u32 = 10;
    pub const OCCLUSION: u32 = 11;
}

/// Each layout's bindings: what it reads, then what it writes. The
/// instance culls and the finalizes share theirs, each phase's pipeline
/// binding what it reads; the section culls never hold the dispatch they
/// are driven by, nor do the instance culls, since wgpu tracks a buffer
/// whole and refuses an indirect dispatch's source as its writable storage.
const INSTANCE_CULL: &[u32] = &[
    binding::VIEW,
    binding::CANDIDATES,
    binding::CHAINS,
    binding::OBJECTS,
    binding::SETS,
    binding::LISTS,
    binding::SOURCE,
    binding::PYRAMID,
    binding::OCCLUSION,
];
const FINALIZE: &[u32] = &[binding::VIEW, binding::LISTS, binding::DISPATCH];
const SECTION_CULL: &[u32] = &[
    binding::VIEW,
    binding::CANDIDATES,
    binding::OBJECTS,
    binding::SETS,
    binding::LISTS,
    binding::SOURCE,
    binding::REGIONS,
    binding::DRAWS,
    binding::PYRAMID,
    binding::OCCLUSION,
];

/// Instance culling, list finalisation and section culling for one phase.
struct Phase {
    instances: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
    sections: wgpu::ComputePipeline,
}

impl Phase {
    /// What creates the phase of `module`'s `entries` over `layouts`, on
    /// whichever thread runs it.
    fn job(
        module: &SharedModule,
        layouts: &[wgpu::BindGroupLayout; 3],
        entries: [&'static str; 3],
        outlines: bool,
    ) -> impl Fn(&Creator<'_>) -> Creation<Self> + use<> {
        let (module, layouts) = (module.clone(), layouts.clone());
        move |creator: &Creator<'_>| {
            Self::new(
                creator,
                module.get(creator.device()),
                &layouts,
                entries,
                outlines,
            )
        }
    }

    fn new(
        creator: &Creator<'_>,
        module: &wgpu::ShaderModule,
        layouts: &[wgpu::BindGroupLayout; 3],
        entries: [&str; 3],
        outlines: bool,
    ) -> Creation<Self> {
        let device = creator.device();
        Creation::array(std::array::from_fn(|i| {
            let entry = entries[i];
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(entry),
                        bind_group_layouts: &[Some(&layouts[i])],
                        immediate_size: 0,
                    }),
                ),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("cull_material_outlines", u8::from(outlines) as f64)],
                    ..Default::default()
                },
                cache: None,
            })
        }))
        .map(|[instances, finalize, sections]| Self {
            instances,
            finalize,
            sections,
        })
    }
}

/// A view's bind groups (the instance culls', the finalizes', the early
/// section cull's and the late section cull's, which binds the late
/// cluster list) with what they bind.
struct ViewGroups {
    bound: [wgpu::Buffer; 11],
    pyramid: wgpu::TextureView,
    groups: [wgpu::BindGroup; 4],
}

/// What the cull stage does with the depth pyramid on the current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum OcclusionPlan {
    /// Occlusion culling is disabled; frustum culling only.
    #[default]
    Off,
    /// Occlusion culling is enabled, but early culling cannot occlude this
    /// frame (no finished compatible pyramid, no previous camera, frustum
    /// culling off, or no candidates). Skip late culling and the late depth
    /// pass, building the final pyramid once for the next frame.
    BuildOnly,
    /// Full two-phase occlusion culling against the previous pyramid.
    TwoPhase,
}

impl OcclusionPlan {
    pub(crate) fn late_phase(self) -> crate::view::draw_list::gpu::LatePhase {
        match self {
            Self::Off => crate::view::draw_list::gpu::LatePhase::Off,
            Self::BuildOnly => crate::view::draw_list::gpu::LatePhase::CapacityOnly,
            Self::TwoPhase => crate::view::draw_list::gpu::LatePhase::Run,
        }
    }
}

pub(crate) struct Cull {
    scatter: scatter::Scatter,
    module: SharedModule,
    early: [Compiled<Phase>; 2],
    late: [Compiled<Phase>; 2],
    builder: Compiled<Builder>,
    layouts: [wgpu::BindGroupLayout; 3],
    /// The camera's groups, then each cascade's.
    groups: Vec<Option<ViewGroups>>,
    /// The camera's `CullOcclusion`, and one that tests nothing, which the
    /// cascades bind.
    occlusion_uniform: wgpu::Buffer,
    no_occlusion: wgpu::Buffer,
    /// A 1×1 pyramid that a view without one binds and never reads.
    no_pyramid: wgpu::TextureView,
    occlusion_supported: bool,
    /// Resolution-dependent depth pyramid; kept separate from compiled
    /// pipelines so committed disable releases GPU storage (AR-14) without
    /// discarding compiled shaders.
    pyramid: Option<Pyramid>,
    /// Plan chosen for the current frame (`plan_occlusion`).
    frame_plan: OcclusionPlan,
    /// Whether this frame built the pyramid for the next, and whether the
    /// last submitted frame did, which `finish_frame` commits.
    frame_builds: bool,
    submitted_build: bool,
}

impl Cull {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.scatter.clear();
        if let Some(pyramid) = &mut self.pyramid {
            pyramid.forget_inputs();
        }
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let layout = |label, bindings: &[u32]| cull_layout(device, label, bindings);
        let layouts = [
            layout("instance cull", INSTANCE_CULL),
            layout("cull finalize", FINALIZE),
            layout("section cull", SECTION_CULL),
        ];
        let occlusion_buffer = |label| {
            crate::counters::buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::bytes_of(&<CullOcclusion as bytemuck::Zeroable>::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            )
        };
        let no_pyramid = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("no depth pyramid"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let supported =
            device.limits().max_storage_textures_per_shader_stage >= SUPPORTED_STORAGE_TEXTURES;
        Self {
            scatter: Default::default(),
            early: Default::default(),
            late: Default::default(),
            builder: Compiled::default(),
            module: SharedModule::composed("cull", &CULL),
            layouts,
            groups: Vec::new(),
            occlusion_uniform: occlusion_buffer("cull occlusion"),
            no_occlusion: occlusion_buffer("no cull occlusion"),
            no_pyramid,
            occlusion_supported: supported,
            pyramid: None,
            frame_plan: OcclusionPlan::Off,
            frame_builds: false,
            submitted_build: false,
        }
    }

    /// Whether the device binds the pyramid's storage textures, without
    /// which occlusion culling does not run.
    pub fn occlusion_supported(&self) -> bool {
        self.occlusion_supported
    }

    /// Chooses this frame's occlusion plan before the camera draw list is
    /// prepared. Only a committed compatible pyramid with a previous camera,
    /// frustum culling and candidates can defer geometry in the early phase.
    pub fn plan_occlusion(
        &mut self,
        enabled: bool,
        render_size: [u32; 2],
        has_previous_camera: bool,
        frustum_cull: bool,
        candidates: u32,
    ) -> OcclusionPlan {
        let plan = if !enabled {
            OcclusionPlan::Off
        } else if self.submitted_build
            && self
                .pyramid
                .as_ref()
                .is_some_and(|pyramid| Builder::fits(pyramid, render_size))
            && has_previous_camera
            && frustum_cull
            && candidates > 0
        {
            OcclusionPlan::TwoPhase
        } else {
            OcclusionPlan::BuildOnly
        };
        self.frame_plan = plan;
        plan
    }

    /// Whether the current frame runs the late culling and late depth passes.
    pub fn runs_late(&self) -> bool {
        self.frame_plan == OcclusionPlan::TwoPhase
    }

    /// The early phase for every GPU-built view of the frame: each view's
    /// lists reset in the frame's encoder, then, in one compute pass, its
    /// instance cull, finalize and section cull. The camera's tests
    /// occlusion against the pyramid only when `plan_occlusion` chose
    /// `TwoPhase`.
    pub fn encode_early(&mut self, ctx: &mut FrameContext<'_>) {
        self.frame_builds = false;
        let mut occlusion = <CullOcclusion as bytemuck::Zeroable>::zeroed();
        if self.frame_plan != OcclusionPlan::Off {
            let size = ctx.sizes.render;
            if self
                .pyramid
                .as_ref()
                .is_none_or(|pyramid| !Builder::fits(pyramid, size))
            {
                self.pyramid = Some(Builder::pyramid(ctx.device, size));
                if let Some(camera) = self.groups.first_mut() {
                    *camera = None;
                }
                self.submitted_build = false;
                self.frame_plan = OcclusionPlan::BuildOnly;
            }
            if self.frame_plan == OcclusionPlan::TwoPhase
                && let Some(previous) = ctx.history.previous_camera
            {
                let pyramid = self.pyramid.as_ref().expect("pyramid prepared");
                occlusion.current = ctx
                    .history
                    .camera
                    .jittered_view_projection()
                    .to_cols_array_2d();
                occlusion.levels = pyramid.complete();
                occlusion.previous = previous.jittered_view_projection().to_cols_array_2d();
                occlusion.flags = OCCLUSION_EARLY;
            }
        }
        crate::counters::write_buffer(
            ctx.queue,
            &self.occlusion_uniform,
            0,
            bytemuck::bytes_of(&occlusion),
        );
        self.encode(
            (ctx.device, ctx.compiler),
            ctx.encoder,
            ctx.scene,
            ctx.views,
            ctx.timing,
        );
    }

    /// The late phase, after the depth part over the early set: the
    /// pyramid from its depth, then, in one compute pass, the camera's late
    /// instance cull over the early phase's late list, its finalize and the
    /// late section cull over the candidates it passed and the late section
    /// queue, appending to the late set. Nothing unless the frame runs
    /// `TwoPhase`.
    pub fn encode_late(&mut self, ctx: &mut FrameContext<'_>) {
        let list = &ctx.views.camera.list;
        if self.frame_plan != OcclusionPlan::TwoPhase || !list.late() || !list.culls() {
            return;
        }
        self.encode_pyramid_build(ctx);
        let late_compiled = self.late[usize::from(!ctx.scene.outlines.groups.is_empty())].get(
            ctx.compiler,
            "late cull",
            || {
                Phase::job(
                    &self.module,
                    &self.layouts,
                    [
                        CULL_INSTANCES_LATE_ENTRY,
                        CULL_FINALIZE_LATE_ENTRY,
                        CULL_SECTIONS_LATE_ENTRY,
                    ],
                    !ctx.scene.outlines.groups.is_empty(),
                )
            },
        );
        let Some(late) = late_compiled else {
            return;
        };
        let Some(groups) = self.groups.first().and_then(Option::as_ref) else {
            return;
        };
        let started = crate::counters::Moment::now();
        let dispatch = list.buffers().dispatch;
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull late"),
                timestamp_writes: ctx
                    .timing
                    .and_then(|timing| timing.compute_pass("cull late")),
            });
        self.scatter.encode(&mut pass, 0, list, true);
        if list.instance_workgroups()[0] == 0 {
            return;
        }
        pass.set_pipeline(&late.instances);
        pass.set_bind_group(0, &groups.groups[0], &[]);
        pass.dispatch_workgroups_indirect(dispatch, u64::from(DISPATCH_LATE_INSTANCES) * 4);
        pass.set_pipeline(&late.finalize);
        pass.set_bind_group(0, &groups.groups[1], &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&late.sections);
        pass.set_bind_group(0, &groups.groups[3], &[]);
        pass.dispatch_workgroups_indirect(dispatch, u64::from(DISPATCH_LATE_SECTIONS) * 4);
        drop(pass);
        ctx.views.camera.culled_since(started);
    }

    /// The pyramid again, from the complete opaque depth after the depth
    /// part over the early (or late) set, for the next frame's early phase.
    /// During planning passes, also discovers the late-cull pipeline job even
    /// when `BuildOnly` skips executing it (AR-13).
    pub fn encode_pyramid(&mut self, ctx: &mut FrameContext<'_>) {
        if self.frame_plan == OcclusionPlan::Off {
            return;
        }
        if ctx.compiler.planning() {
            let _ = self.late[usize::from(!ctx.scene.outlines.groups.is_empty())].get(
                ctx.compiler,
                "late cull",
                || {
                    Phase::job(
                        &self.module,
                        &self.layouts,
                        [
                            CULL_INSTANCES_LATE_ENTRY,
                            CULL_FINALIZE_LATE_ENTRY,
                            CULL_SECTIONS_LATE_ENTRY,
                        ],
                        !ctx.scene.outlines.groups.is_empty(),
                    )
                },
            );
        }
        self.frame_builds |= self.encode_pyramid_build(ctx);
    }

    /// Builds the pyramid from the opaque depth; whether there is one.
    fn encode_pyramid_build(&mut self, ctx: &mut FrameContext<'_>) -> bool {
        let Some(pyramid) = &mut self.pyramid else {
            return false;
        };
        // The pyramid is counted built in a planning pass too, whose frame
        // is not finished and so never submits one.
        let Some(builder) = self
            .builder
            .get(ctx.compiler, "depth pyramid", || Builder::new)
        else {
            return true;
        };
        builder.encode(
            ctx.device,
            ctx.encoder,
            pyramid,
            &ctx.targets.depth,
            ctx.timing,
        );
        true
    }

    /// After the caller submitted the last rendered frame: commits whether
    /// the next frame's early phase may read the pyramid, and releases the
    /// pyramid (and any camera bind group holding its view) on a committed
    /// disabled frame (F-4, AR-14).
    pub fn finish_frame(&mut self) {
        match self.frame_plan {
            OcclusionPlan::Off => {
                self.submitted_build = false;
                if self.pyramid.take().is_some()
                    && let Some(camera) = self.groups.first_mut()
                {
                    *camera = None;
                }
            }
            OcclusionPlan::BuildOnly | OcclusionPlan::TwoPhase => {
                self.submitted_build = self.frame_builds;
            }
        }
        self.frame_builds = false;
        self.frame_plan = OcclusionPlan::Off;
    }

    /// The camera's pyramid, which tests read back.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn pyramid(&self) -> Option<&wgpu::Texture> {
        self.pyramid.as_ref().map(Pyramid::texture)
    }

    /// Dispatches the early draw lists. A full frame goes through `encode_early`
    /// to prepare its occlusion test first.
    pub(super) fn encode(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        encoder: &mut wgpu::CommandEncoder,
        scene: &crate::Scene,
        views: &FrameViews,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        // The camera (slot 0), then each directional cascade marked for redraw.
        // Enumerate before filtering so cascade `i` always keeps group index `1 + i`.
        let active = || {
            std::iter::once((0usize, &views.camera)).chain(
                views.cascades[..views.cascade_count]
                    .iter()
                    .enumerate()
                    .filter(|&(index, _)| {
                        views.cascade_work[index] == crate::view::CascadeWork::Draw
                    })
                    .map(|(index, slot)| (index + 1, slot)),
            )
        };
        let count = 1 + views.cascade_count;
        for (_, slot) in active() {
            let started = crate::counters::Moment::now();
            slot.list.encode_reset(encoder);
            slot.culled_since(started);
        }
        self.scatter.retain(views);
        for (at, slot) in active() {
            let pyramid = self
                .pyramid
                .as_ref()
                .filter(|_| at == 0 && self.frame_plan != OcclusionPlan::Off)
                .map_or(&self.no_pyramid, Pyramid::view);
            self.scatter.prepare(
                device,
                compiler,
                at,
                &slot.list,
                scene.candidates.buffers()[2],
                if at == 0 {
                    &self.occlusion_uniform
                } else {
                    &self.no_occlusion
                },
                pyramid,
            );
        }
        if active().all(|(_, slot)| !slot.list.culls()) {
            return;
        }
        if self.groups.len() < count {
            self.groups.resize_with(count, || None);
        }
        for (at, slot) in active() {
            if !slot.list.culls() {
                continue;
            }
            self.prepare_groups(device, scene, at, slot.list.buffers());
        }
        let Some(early) = self.early[usize::from(!scene.outlines.groups.is_empty())].get(
            compiler,
            "cull",
            || {
                Phase::job(
                    &self.module,
                    &self.layouts,
                    [
                        CULL_INSTANCES_ENTRY,
                        CULL_FINALIZE_ENTRY,
                        CULL_SECTIONS_ENTRY,
                    ],
                    !scene.outlines.groups.is_empty(),
                )
            },
        ) else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull"),
            timestamp_writes: timing.and_then(|timing| timing.compute_pass("cull")),
        });
        for (at, slot) in active() {
            if !slot.list.culls() {
                continue;
            }
            let started = crate::counters::Moment::now();
            self.scatter.encode(&mut pass, at, &slot.list, false);
            if slot.list.instance_workgroups()[0] == 0 {
                continue;
            }
            let groups = &self.groups[at].as_ref().unwrap().groups;
            let [x, y] = slot.list.instance_workgroups();
            pass.set_pipeline(&early.instances);
            pass.set_bind_group(0, &groups[0], &[]);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&early.finalize);
            pass.set_bind_group(0, &groups[1], &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&early.sections);
            pass.set_bind_group(0, &groups[2], &[]);
            pass.dispatch_workgroups_indirect(
                slot.list.buffers().dispatch,
                u64::from(DISPATCH_EARLY_SECTIONS) * 4,
            );
            slot.culled_since(started);
        }
    }

    /// Creates view `at`'s groups over `scene`'s buffers and `view`'s
    /// unless they bind them already. The camera (view 0) binds its
    /// occlusion test and the pyramid, where there is one; a cascade binds
    /// an occlusion test that tests nothing and a stand-in pyramid.
    fn prepare_groups(
        &mut self,
        device: &wgpu::Device,
        scene: &crate::Scene,
        at: usize,
        view: CullBuffers<'_>,
    ) {
        let [candidates, sets, chains] = scene.candidates.buffers();
        let camera = at == 0;
        let buffers = [
            view.view,
            candidates,
            chains,
            scene.instances.objects.buffer(),
            sets,
            view.lists,
            scene.rays.source(),
            view.regions,
            view.draws,
            view.dispatch,
            view.late_regions,
        ];
        let occlusion = if camera {
            &self.occlusion_uniform
        } else {
            &self.no_occlusion
        };
        let pyramid = self
            .pyramid
            .as_ref()
            .filter(|_| camera && self.frame_plan != OcclusionPlan::Off)
            .map_or(&self.no_pyramid, Pyramid::view);
        if self.groups[at]
            .as_ref()
            .is_some_and(|groups| groups.bound.iter().eq(buffers) && groups.pyramid == *pyramid)
        {
            return;
        }
        let group = |label, layout: &wgpu::BindGroupLayout, bindings: &[u32], late: bool| {
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: match binding {
                        binding::PYRAMID => wgpu::BindingResource::TextureView(pyramid),
                        binding::OCCLUSION => occlusion.as_entire_binding(),
                        binding::REGIONS if late => view.late_regions.as_entire_binding(),
                        _ => buffers[binding as usize].as_entire_binding(),
                    },
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        self.groups[at] = Some(ViewGroups {
            bound: buffers.map(Clone::clone),
            pyramid: pyramid.clone(),
            groups: [
                group("instance cull", &self.layouts[0], INSTANCE_CULL, false),
                group("cull finalize", &self.layouts[1], FINALIZE, false),
                group("section cull", &self.layouts[2], SECTION_CULL, false),
                group("late section cull", &self.layouts[2], SECTION_CULL, true),
            ],
        });
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod occlusion_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

fn cull_layout(device: &wgpu::Device, label: &str, bindings: &[u32]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .map(|&binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: match binding {
                binding::VIEW | binding::OCCLUSION => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                binding::PYRAMID => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                _ => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: matches!(
                            binding,
                            binding::CANDIDATES
                                | binding::CHAINS
                                | binding::OBJECTS
                                | binding::SETS
                                | binding::SOURCE
                        ),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}
