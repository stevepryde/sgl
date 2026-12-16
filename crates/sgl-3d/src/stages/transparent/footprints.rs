//! The transparent stage's instance footprints (the register's M-23): in
//! the temporal composition pass, the view's footprint draws
//! (`view::footprints`), marking transparency and composition 1 where
//! changed live instances stand, and marking vacated pixels. All
//! pipelines in a `Compiled` slot (AR-13), made in the first frame of a
//! view whose antialiasing reads the masks, planned or not, so the first
//! instance edit creates nothing.
use crate::shading::gbuffer::DEPTH;
use crate::shading::vertex::{DRAW_INSTANCE_LAYOUT, DRAW_INSTANCE_SLOT};
use crate::view::FrameViews;
use crate::view::compile::{Compiled, Creation, Creator};
use crate::view::frame::FrameContext;
use crate::view::targets::composition_targets;

/// The footprint program, under the unlit group 0 and the scene's group 1.
pub(crate) static FOOTPRINTS: crate::shading::Module = crate::shading::Module {
    name: "footprints",
    source: sgl_post_fx::embed_wgsl!("footprints.wgsl"),
    deps: &[
        &crate::shading::BIND_UNLIT,
        &crate::shading::VERTEX_PULL,
        &crate::shading::TEMPORAL_MASKS,
    ],
};

/// The footprint pipeline.
pub(crate) struct Programs {
    /// Where changed live instances stand: everywhere they project, since the
    /// camera's cull may draw a coarser level whose surface lies on either
    /// side of the base level's.
    stands: wgpu::RenderPipeline,
    moving_alpha: wgpu::RenderPipeline,
    vacated: wgpu::RenderPipeline,
}

impl Programs {
    fn new(
        creator: &Creator<'_>,
        unlit: &wgpu::BindGroupLayout,
        scene: &wgpu::BindGroupLayout,
    ) -> Creation<Self> {
        let device = creator.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("instance footprints"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&FOOTPRINTS]).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instance footprints"),
            bind_group_layouts: &[Some(unlit), Some(scene)],
            immediate_size: 0,
        });
        let targets = composition_targets();
        let mut desc = wgpu::RenderPipelineDescriptor {
            label: Some("where instances stand"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("footprint_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(DRAW_INSTANCE_LAYOUT.buffer.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("footprint_fs"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            // Both faces: what a frame draws of a single-sided mesh lies
            // within them.
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        };
        let stands = creator.render_pipeline(&desc);
        desc.depth_stencil.as_mut().unwrap().depth_compare =
            Some(wgpu::CompareFunction::GreaterEqual);
        desc.label = Some("displaced alpha surfaces");
        desc.vertex.entry_point = Some("moving_alpha_vs");
        desc.fragment.as_mut().unwrap().entry_point = Some("moving_alpha_fs");
        // Multiple triangles can touch a pixel in both poses. Preserve
        // the largest displacement and any existing composition mark.
        let mut moved = composition_targets();
        let maximum = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Max,
        };
        moved[1].as_mut().unwrap().blend = Some(wgpu::BlendState {
            color: maximum,
            alpha: maximum,
        });
        desc.fragment.as_mut().unwrap().targets = &moved;
        let moving_alpha = creator.render_pipeline(&desc);
        let both = crate::view::targets::mask_targets();
        desc.label = Some("vacated instance bounds");
        desc.vertex.buffers = &[];
        desc.vertex.entry_point = Some("departed_vs");
        desc.fragment.as_mut().unwrap().entry_point = Some("departed_fs");
        desc.fragment.as_mut().unwrap().targets = &both;
        stands
            .zip(moving_alpha)
            .zip(creator.render_pipeline(&desc))
            .map(|((stands, moving_alpha), vacated)| Self {
                stands,
                moving_alpha,
                vacated,
            })
    }
}

#[derive(Default)]
pub(crate) struct Footprints {
    programs: Compiled<Programs>,
}

impl Footprints {
    /// The programs, where the frame has them: none in a planning pass
    /// whose job is still queued, which leaves the draws out.
    pub fn programs(&mut self, ctx: &FrameContext<'_>) -> Option<&Programs> {
        let unlit = ctx.bindings.unlit.clone();
        let scene = ctx.bindings.scene.clone();
        self.programs
            .get(ctx.compiler, "instance footprints", move || {
                move |creator: &Creator<'_>| Programs::new(creator, &unlit, &scene)
            })
            .map(|programs| &*programs)
    }

    /// Draws `views`' footprints of `scene` in `pass`, the temporal
    /// composition pass, with `programs` under `camera_unlit`.
    pub fn draw(
        programs: &Programs,
        (scene, views, camera_unlit): (&crate::Scene, &FrameViews, &wgpu::BindGroup),
        size: [u32; 2],
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let list = &views.footprints;
        if !list.vacated.is_empty() {
            pass.set_pipeline(&programs.vacated);
            pass.set_bind_group(0, camera_unlit, &[]);
            pass.set_bind_group(1, &scene.scene_group, &[]);
            for bounds in &list.vacated {
                let [(x, w), (y, h)] = bounds.pixels;
                pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0., bounds.nearest);
                pass.draw(0..3, 0..1);
            }
            pass.set_viewport(0., 0., size[0] as f32, size[1] as f32, 0., 1.);
        }
        if list.stands.is_empty() && list.moving_alpha.is_empty() {
            return;
        }
        pass.set_bind_group(0, camera_unlit, &[]);
        pass.set_bind_group(1, &scene.scene_group, &[]);
        pass.set_vertex_buffer(DRAW_INSTANCE_SLOT, views.instances.buffer().slice(..));
        for (draws, pipeline) in [
            (&list.stands, &programs.stands),
            (&list.moving_alpha, &programs.moving_alpha),
        ] {
            if !draws.is_empty() {
                pass.set_pipeline(pipeline);
                for draw in draws {
                    pass.draw(0..draw.vertices, draw.instance..draw.instance + 1);
                }
            }
        }
    }
}
