//! The stage's shaders and their compute pipelines: the allocation's and
//! the blends', and the trace's for each path its rays take.
use super::volume::Layouts;
use crate::shading;
use crate::view::compile::{Compiler, Creation, Creator};
use crate::view::frame::HardwareRays;
use crate::view::pipelines::{LitConstants, PipelineSpecialisations};
use crate::view::trace_paths::{TracePaths, TracePipelines, TraceProgram};
use std::collections::HashMap;

/// What the stage's passes share.
pub(crate) static COMMON: shading::Module = shading::Module {
    name: "dynamic_gi_common",
    source: sgl_post_fx::embed_wgsl!("common.wgsl"),
    deps: &[&shading::DYNAMIC_GI],
};
/// The ray allocation and the trace's indirect dispatch, at the stage's own
/// group 0.
pub(crate) static ALLOCATE: shading::Module = shading::Module {
    name: "dynamic_gi_allocate",
    source: sgl_post_fx::embed_wgsl!("allocate.wgsl"),
    deps: &[&COMMON],
};
/// The indirect per-traced-probe ray listing pass, at its own read-only group 0.
pub(crate) static LIST_RAYS: shading::Module = shading::Module {
    name: "dynamic_gi_list_rays",
    source: sgl_post_fx::embed_wgsl!("list_rays.wgsl"),
    deps: &[&COMMON],
};
/// The entry points the allocation's pipelines are created with.
pub(crate) const RANK_ENTRY: &str = "rank";
pub(crate) const THRESHOLD_ENTRY: &str = "threshold";
pub(crate) const CLAIM_SUMS_ENTRY: &str = "claim_sums";
pub(crate) const CLAIM_ENTRY: &str = "claim";
pub(crate) const LIST_ENTRY: &str = "list";
pub(crate) const LIST_RAYS_ENTRY: &str = "list_rays";
pub(crate) const PREPARE_TRACE_ENTRY: &str = "prepare_trace";
/// The trace: the volume's lit group 0, whose
/// probe texture it samples for the bounce, the scene's group 1 and the
/// stage's own group 3.
pub(crate) static TRACE: shading::Module = shading::Module {
    name: "dynamic_gi_trace",
    source: sgl_post_fx::embed_wgsl!("trace.wgsl"),
    deps: &[
        &shading::SCENE_RAY_COSTS,
        &shading::BIND_LIT,
        &shading::SURFACE_RAY,
        &shading::SHADOW_MASK_NONE,
        &shading::CONTACT_SHADOW_NONE,
        &COMMON,
    ],
};
/// The entry points the trace's pipelines are created with: the trace's,
/// and the observed trace's (feature
/// `diagnostics`), which every path's program holds.
pub(crate) const TRACE_ENTRY: &str = "trace";
pub(crate) const TRACE_OBSERVED_ENTRY: &str = "trace_observed";
/// The irradiance and depth blends, at the stage's own group 0.
pub(crate) static UPDATE: shading::Module = shading::Module {
    name: "dynamic_gi_update",
    source: sgl_post_fx::embed_wgsl!("update.wgsl"),
    deps: &[&COMMON],
};
/// The entry points the blends' pipelines are created with.
pub(crate) const UPDATE_IRRADIANCE_ENTRY: &str = "update_irradiance";
pub(crate) const UPDATE_DEPTH_ENTRY: &str = "update_depth";
pub(crate) const SETTLE_ENTRY: &str = "settle";
pub(crate) const SCROLL_ENTRY: &str = "scroll";

/// The stage's pipelines.
pub(super) struct Pipelines {
    pub rank: wgpu::ComputePipeline,
    pub threshold: wgpu::ComputePipeline,
    pub claim_sums: wgpu::ComputePipeline,
    pub claim: wgpu::ComputePipeline,
    pub list: wgpu::ComputePipeline,
    pub list_rays: wgpu::ComputePipeline,
    pub prepare_trace: wgpu::ComputePipeline,
    pub update_irradiance: wgpu::ComputePipeline,
    pub update_depth: wgpu::ComputePipeline,
    pub settle: wgpu::ComputePipeline,
    pub scroll: wgpu::ComputePipeline,
}

/// The trace's programs, which compile apart from the update's: one for
/// each path its rays take and set of lit constants.
pub(super) struct Trace {
    /// The trace's programs for each path its rays take.
    pub paths: TracePaths,
    /// The trace's pipelines for each set of lit constants and path, each
    /// created when a frame first needs it or in a compile job, as the
    /// geometry pipelines specialise on the scene's rectangle lights and
    /// decals.
    pub pipelines: TracePipelines<LitConstants>,
    specialisations: PipelineSpecialisations<LitConstants>,
}

impl Pipelines {
    /// `layouts` are the stage's own groups'.
    pub fn new(creator: &Creator<'_>, layouts: &Layouts) -> Creation<Self> {
        let device = creator.device();
        let module = |label, root| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[root]).into()),
            })
        };
        let allocate_shader = module("dynamic GI allocation", &ALLOCATE);
        let list_rays_shader = module("dynamic GI list rays", &LIST_RAYS);
        let update_shader = module("dynamic GI blend", &UPDATE);
        let pipeline = |label, layout: &wgpu::BindGroupLayout, shader, entry_point| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let rank = pipeline(
            "dynamic GI ramp rank",
            &layouts.allocate,
            &allocate_shader,
            RANK_ENTRY,
        );
        let threshold = pipeline(
            "dynamic GI ramp threshold",
            &layouts.allocate,
            &allocate_shader,
            THRESHOLD_ENTRY,
        );
        let claim_sums = pipeline(
            "dynamic GI claim sums",
            &layouts.allocate,
            &allocate_shader,
            CLAIM_SUMS_ENTRY,
        );
        let claim = pipeline(
            "dynamic GI claim",
            &layouts.allocate,
            &allocate_shader,
            CLAIM_ENTRY,
        );
        let list = pipeline(
            "dynamic GI list",
            &layouts.allocate,
            &allocate_shader,
            LIST_ENTRY,
        );
        let list_rays = pipeline(
            "dynamic GI list rays",
            &layouts.list_rays,
            &list_rays_shader,
            LIST_RAYS_ENTRY,
        );
        let prepare_trace = pipeline(
            "dynamic GI dispatch",
            &layouts.allocate,
            &allocate_shader,
            PREPARE_TRACE_ENTRY,
        );
        let update_irradiance = pipeline(
            "dynamic GI irradiance blend",
            &layouts.update,
            &update_shader,
            UPDATE_IRRADIANCE_ENTRY,
        );
        let update_depth = pipeline(
            "dynamic GI depth blend",
            &layouts.update,
            &update_shader,
            UPDATE_DEPTH_ENTRY,
        );
        let settle = pipeline(
            "dynamic GI convergence",
            &layouts.update,
            &update_shader,
            SETTLE_ENTRY,
        );
        let scroll = pipeline(
            "dynamic GI scroll",
            &layouts.update,
            &update_shader,
            SCROLL_ENTRY,
        );
        rank.zip(threshold)
            .zip(claim_sums)
            .zip(claim)
            .zip(list)
            .zip(list_rays.zip(prepare_trace))
            .zip(update_irradiance)
            .zip(update_depth)
            .zip(settle)
            .zip(scroll)
            .map(
                move |(
                    (
                        (
                            (
                                (
                                    ((((rank, threshold), claim_sums), claim), list),
                                    (list_rays, prepare_trace),
                                ),
                                update_irradiance,
                            ),
                            update_depth,
                        ),
                        settle,
                    ),
                    scroll,
                )| Self {
                    rank,
                    threshold,
                    claim_sums,
                    claim,
                    list,
                    list_rays,
                    prepare_trace,
                    update_irradiance,
                    update_depth,
                    settle,
                    scroll,
                },
            )
    }
}

impl Trace {
    /// `layouts` are the stage's own groups', and `lit` and `scene` group
    /// 0's lit layout and group 1's.
    pub fn new(
        layouts: &Layouts,
        lit: &shading::bind::LitLayout,
        scene: &wgpu::BindGroupLayout,
    ) -> Self {
        Self {
            paths: TracePaths::new("dynamic GI rays", &TRACE, &layouts.trace, lit, scene),
            pipelines: HashMap::new(),
            specialisations: PipelineSpecialisations::default(),
        }
    }

    /// Makes the trace's pipeline compiled with `lit` for the path
    /// `hardware` takes; returns the path it took, or none in a planning
    /// pass while the pipeline is missing (`TracePaths::pipeline`).
    pub fn pipeline(
        &mut self,
        gpu: (&wgpu::Device, &Compiler),
        lit: LitConstants,
        hardware: Option<HardwareRays<'_>>,
    ) -> Option<TraceProgram> {
        self.specialisations
            .retain(&mut self.pipelines, lit, |&(lit, _)| lit);
        self.paths.pipeline(
            gpu,
            hardware,
            (&mut self.pipelines, lit),
            "dynamic GI rays",
            move |creator: &Creator<'_>, shader, layout, observed| {
                let constants = [
                    lit.constants().as_slice(),
                    &[
                        ("soft_shadows_enabled", 0.0),
                        ("ray_observation_enabled", f64::from(observed)),
                        ("ray_hdr_enabled", f64::from(lit.ray_hdr)),
                    ],
                ]
                .concat();
                creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("dynamic GI rays"),
                    layout: Some(layout),
                    module: shader,
                    entry_point: Some(if observed {
                        TRACE_OBSERVED_ENTRY
                    } else {
                        TRACE_ENTRY
                    }),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                })
            },
        )
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod specialisation_tests {
    use super::*;

    // Exercise the real trace pipeline builder. A, B, A must reuse A's
    // compiled pipeline; B, C must then drop A and retain B's pipeline.
    #[test]
    fn dynamic_gi_trace_pipelines_retain_current_and_previous() {
        let Some((device, _queue)) = crate::test_support::device() else {
            return;
        };
        let lit = shading::bind::lit(&device, shading::bind::BindingTier::of(&device.limits()));
        let scene = shading::bind::scene(&device);
        let compiler = Compiler::new(&device);
        let gpu = (&device, &compiler);
        let mut trace = Trace::new(&Layouts::new(&device), &lit, &scene);
        let a = LitConstants::default();
        let b = LitConstants {
            rect_lights: true,
            ..a
        };
        let c = LitConstants {
            rect_lights: true,
            films: true,
            ..a
        };
        trace.pipeline(gpu, a, None);
        let original = trace.pipelines[&(a, TraceProgram::default())]
            .ready()
            .cloned();
        trace.pipeline(gpu, b, None);
        trace.pipeline(gpu, b, None);
        trace.pipeline(gpu, a, None);
        assert_eq!(
            trace.pipelines[&(a, TraceProgram::default())]
                .ready()
                .cloned(),
            original,
            "returning to A reuses its pipeline"
        );
        trace.pipeline(gpu, b, None);
        let previous = trace.pipelines[&(b, TraceProgram::default())]
            .ready()
            .cloned();
        trace.pipeline(gpu, c, None);
        assert!(
            !trace.pipelines.contains_key(&(a, TraceProgram::default())),
            "C drops A"
        );
        assert_eq!(
            trace.pipelines[&(b, TraceProgram::default())]
                .ready()
                .cloned(),
            previous,
            "C keeps B's pipeline"
        );
        assert!(
            trace.pipelines.contains_key(&(c, TraceProgram::default())),
            "C is compiled"
        );
    }
}
