//! Demand-compiled fog passes. Aerial perspective alone needs only integration.
use super::{
    BOUND_COLUMNS_ENTRY, FILTER_FROXELS_ENTRY, INJECT_ENTRY, INTEGRATE_ENTRY, Layouts,
    SPREAD_BOUNDS_ENTRY, VOLUMETRIC_FOG, fields,
};
use crate::view::{
    compile::{Compiled, Creation, Creator, SharedModule},
    frame::FrameContext,
};

pub(super) struct Programs {
    shader: SharedModule,
    /// The columns' reaches, then their bounds.
    bounds: Compiled<[wgpu::ComputePipeline; 2]>,
    fields: Compiled<Box<fields::Programs>>,
    inject: Compiled<wgpu::ComputePipeline>,
    /// Along x, then y.
    filter: Compiled<[wgpu::ComputePipeline; 2]>,
    integrate: Compiled<wgpu::ComputePipeline>,
}

pub(super) struct Ready<'a> {
    pub fields: Option<&'a fields::Programs>,
    pub integration: &'a wgpu::ComputePipeline,
    pub inject: Option<&'a wgpu::ComputePipeline>,
    pub bounds: Option<&'a [wgpu::ComputePipeline; 2]>,
    pub filter: Option<&'a [wgpu::ComputePipeline; 2]>,
}

impl Programs {
    pub fn new() -> Self {
        Self {
            shader: SharedModule::new("volumetric fog", || {
                crate::shading::compose(&[&VOLUMETRIC_FOG])
            }),
            bounds: Compiled::default(),
            fields: Compiled::default(),
            inject: Compiled::default(),
            filter: Compiled::default(),
            integrate: Compiled::default(),
        }
    }

    pub fn request(
        &mut self,
        ctx: &FrameContext<'_>,
        layouts: &Layouts,
        use_fields: bool,
    ) -> Option<Ready<'_>> {
        // Request every pipeline needed by this frame without short-circuiting,
        // so a planning pass queues all of them in one pass and lets them
        // compile concurrently across threads.
        let field_programs = use_fields
            .then(|| fields::compile(&mut self.fields, ctx, layouts, &self.shader))
            .flatten();
        let integrate_ready = if use_fields {
            field_programs.is_some()
        } else {
            self.integrate
                .get(ctx.compiler, "volumetric fog integration", || {
                    let shader = self.shader.clone();
                    let integrate_layout = layouts.integrate.clone();
                    move |creator: &Creator<'_>| {
                        fog_pipeline(
                            creator,
                            shader.get(creator.device()),
                            "volumetric fog integration",
                            &[None, Some(&integrate_layout)],
                            INTEGRATE_ENTRY,
                            &[],
                        )
                    }
                })
                .is_some()
        };
        let (bounds_ready, inject_ready, filter_ready) = if ctx.effective.fog.is_some() {
            let bounds_ready = self
                .bounds
                .get(ctx.compiler, "volumetric fog bounds", || {
                    let shader = self.shader.clone();
                    let reach_layout = layouts.reach.clone();
                    let spread_layout = layouts.spread.clone();
                    move |creator: &Creator<'_>| {
                        let shader = shader.get(creator.device());
                        Creation::array([
                            fog_pipeline(
                                creator,
                                shader,
                                "volumetric fog column reach",
                                &[None, Some(&reach_layout)],
                                BOUND_COLUMNS_ENTRY,
                                &[],
                            ),
                            fog_pipeline(
                                creator,
                                shader,
                                "volumetric fog column bounds",
                                &[None, Some(&spread_layout)],
                                SPREAD_BOUNDS_ENTRY,
                                &[],
                            ),
                        ])
                    }
                })
                .is_some();
            let inject_ready = self
                .inject
                .get(ctx.compiler, "volumetric fog", || {
                    let shader = self.shader.clone();
                    let lit = ctx.bindings.lit.layout.clone();
                    let inject_layout = layouts.inject.clone();
                    move |creator: &Creator<'_>| {
                        fog_pipeline(
                            creator,
                            shader.get(creator.device()),
                            "volumetric fog injection",
                            &[Some(&lit), Some(&inject_layout)],
                            INJECT_ENTRY,
                            &[],
                        )
                    }
                })
                .is_some();
            let filter_ready = if ctx.effective.fog_filter {
                self.filter
                    .get(ctx.compiler, "volumetric fog filter", || {
                        let shader = self.shader.clone();
                        let filter_layout = layouts.filter.clone();
                        move |creator: &Creator<'_>| {
                            let shader = shader.get(creator.device());
                            Creation::array([0., 1.].map(|axis| {
                                fog_pipeline(
                                    creator,
                                    shader,
                                    "volumetric fog filter",
                                    &[None, Some(&filter_layout)],
                                    FILTER_FROXELS_ENTRY,
                                    &[("filter_axis", axis)],
                                )
                            }))
                        }
                    })
                    .is_some()
            } else {
                true
            };
            (bounds_ready, inject_ready, filter_ready)
        } else {
            (true, true, true)
        };
        if !(integrate_ready && bounds_ready && inject_ready && filter_ready) {
            return None;
        }
        let integrate_pipeline = match field_programs {
            Some(programs) => &programs.integration,
            None => self.integrate.ready().expect("checked ready"),
        };
        Some(Ready {
            fields: field_programs,
            integration: integrate_pipeline,
            inject: self.inject.ready(),
            bounds: self.bounds.ready(),
            filter: self.filter.ready(),
        })
    }
}

pub(super) fn fog_pipeline(
    creator: &Creator<'_>,
    shader: &wgpu::ShaderModule,
    label: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
    entry: &str,
    constants: &[(&str, f64)],
) -> Creation<wgpu::ComputePipeline> {
    let layout = creator
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: layouts,
            immediate_size: 0,
        });
    creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}
