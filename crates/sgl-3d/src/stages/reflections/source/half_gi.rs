//! Half-rate directional transport for deferred receivers.
use super::{
    CachedGroup, Compiled, Compiler, Creation, Creator, DeferredGi, Inputs, ReflectionSource,
    SharedModule, shading,
};

struct Resolve {
    pipeline: wgpu::RenderPipeline,
    receivers: CachedGroup,
    lighting: CachedGroup,
}

const RESOLVE_LABEL: &str = "GI deferred resolve";
pub(crate) const RESOLVE_ENTRY: &str = "resolve_gi";
fn resolve(creator: &Creator<'_>, shader: &wgpu::ShaderModule) -> Creation<Resolve> {
    creator
        .render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(RESOLVE_LABEL),
            layout: None,
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(shading::FULLSCREEN_VS_ENTRY),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(RESOLVE_ENTRY),
                compilation_options: Default::default(),
                targets: &[
                    Some(shading::gbuffer::COLOR.into()),
                    Some(shading::gbuffer::COLOR.into()),
                ],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
        .map(|pipeline| Resolve {
            receivers: CachedGroup::new(pipeline.get_bind_group_layout(0)),
            lighting: CachedGroup::new(pipeline.get_bind_group_layout(1)),
            pipeline,
        })
}

pub(super) struct HalfGi {
    resolve: Compiled<Resolve>,
    pub(super) light: wgpu::TextureView,
    pub(super) sky: wgpu::TextureView,
    pub(super) generation: Option<u64>,
}

impl HalfGi {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            resolve: Default::default(),
            light: ReflectionSource::target(device, [1, 1], RESOLVE_LABEL),
            sky: ReflectionSource::target(device, [1, 1], "GI sky visibility"),
            generation: None,
        }
    }
    pub(super) fn fit(&mut self, device: &wgpu::Device, size: [u32; 2], enabled: bool) {
        let half = if enabled && size.iter().all(|&dim| dim >= 16) {
            size.map(|dim| dim.div_ceil(2))
        } else {
            [1, 1]
        };
        let t = self.light.texture();
        if [t.width(), t.height()] != half {
            self.light = ReflectionSource::target(device, half, RESOLVE_LABEL);
            self.sky = ReflectionSource::target(device, half, "GI sky visibility");
        }
    }
    pub(super) fn prepare(&mut self, compiler: &Compiler, shader: &SharedModule) -> bool {
        self.resolve
            .get(compiler, RESOLVE_LABEL, || {
                let shader = shader.clone();
                move |creator: &Creator<'_>| resolve(creator, shader.get(creator.device()))
            })
            .is_some()
    }
    pub(super) fn forget(&mut self) {
        if let Some(resolve) = self.resolve.ready_mut() {
            resolve.receivers.forget();
            resolve.lighting.forget();
        }
    }

    pub(super) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        input: &Inputs<'_>,
        camera: &wgpu::Buffer,
        gi: DeferredGi<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        if self.light.texture().width() > 1 {
            let texture = wgpu::BindingResource::TextureView;
            let resolve = self.resolve.ready_mut().unwrap();
            let receivers = resolve.receivers.get(
                device,
                RESOLVE_LABEL,
                &[
                    (0, texture(input.scene)),
                    (3, texture(input.normal)),
                    (4, texture(input.f0)),
                    (5, texture(input.depth)),
                    (6, camera.as_entire_binding()),
                    (13, texture(input.environment.material)),
                    (17, texture(input.anisotropy)),
                ],
            );
            let lighting = resolve.lighting.get_for_alternating(
                device,
                RESOLVE_LABEL,
                [
                    (0, gi.frame.as_entire_binding()),
                    (1, texture(gi.atlas)),
                    (2, wgpu::BindingResource::Sampler(gi.sampler)),
                ]
                .into_iter(),
                1,
                gi.generation,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(RESOLVE_LABEL),
                color_attachments: &[&self.light, &self.sky].map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Default::default(),
                    })
                }),
                timestamp_writes: timing.and_then(|t| t.render_pass(RESOLVE_LABEL)),
                ..Default::default()
            });
            pass.set_pipeline(&resolve.pipeline);
            pass.set_bind_group(0, receivers, &[]);
            pass.set_bind_group(1, lighting, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
