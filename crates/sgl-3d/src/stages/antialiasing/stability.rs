//! Resolve recurring differences left by FSR at high-contrast edges.
//!
//! Like the FidelityFX SDK 1.1.4 FSR3 luma history, look for reversals.
//! Keep the output in two halves of the same finished-frame run as FSR,
//! so a compile pass, reset or abandoned dispatch cannot leak history.
use crate::shading::gbuffer::COLOR;
use crate::view::compile::{Compiled, Creation, Creator, SharedModule};
use crate::view::frame::FrameContext;
use crate::view::history::StageRun;
use crate::view::targets::target_with_usage;

const LABEL: &str = "FSR3 stability";
pub(crate) static SHADER: crate::shading::Module = crate::shading::Module {
    name: "fsr_stability",
    source: sgl_post_fx::embed_wgsl!("stability.wgsl"),
    deps: &[&crate::shading::SCENE_COLOR, &crate::shading::LUMINANCE],
};

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct StabilityParams {
    jitter: [f32; 2],
    frames: u32,
    masks_bound: u32,
}

#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![mirror!(
        "fsr_stability",
        "StabilityParams",
        StabilityParams,
        [jitter, frames, masks_bound]
    )]
}

#[derive(Default)]
pub(super) struct Stability {
    program: Compiled<Program>,
    images: Option<Images>,
}
struct Program {
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
}
struct Images {
    current: usize,
    colors: [wgpu::TextureView; 2],
    motion: wgpu::TextureView,
    exposure: wgpu::TextureView,
    // The same composite may have masks on some frames only.
    input: wgpu::TextureView,
    groups: [Option<Bindings>; 2],
}
struct Bindings {
    masks: Option<[wgpu::TextureView; 2]>,
    groups: [wgpu::BindGroup; 2],
}
impl Program {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let shader = SharedModule::composed(LABEL, &SHADER);
        let params = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some(LABEL),
                size: size_of::<StabilityParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        creator
            .compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(LABEL),
                layout: None,
                module: shader.get(device),
                entry_point: Some("resolve"),
                compilation_options: Default::default(),
                cache: None,
            })
            .map(move |pipeline| Self { pipeline, params })
    }
}
impl Stability {
    /// Resizing replaces the SDK context and its scratch views. The
    /// program and uniform are independent of size and quality.
    pub fn release(&mut self) {
        self.images = None;
    }

    pub fn forget_masks(&mut self) {
        if let Some(images) = &mut self.images {
            images.groups[1] = None;
        }
    }

    pub fn output(&self) -> Option<&wgpu::TextureView> {
        self.images.as_ref().map(|i| &i.colors[i.current])
    }
    pub fn encode(
        &mut self,
        ctx: &mut FrameContext<'_>,
        fsr: &super::fsr::Fsr,
        exposure: &wgpu::Texture,
    ) {
        if fsr.render_size() == fsr.display_size() {
            return;
        }
        let Some(program) = self.program.get(ctx.compiler, LABEL, || Program::new) else {
            return;
        };
        if ctx.compiler.planning() {
            return;
        }
        let device = ctx.device;
        let size = fsr.display_size();
        let input = &ctx.targets.composite;
        let images = self.images.get_or_insert_with(|| Images {
            input: input.clone(),
            current: 0,
            colors: std::array::from_fn(|_| {
                target_with_usage(
                    device,
                    LABEL,
                    size,
                    COLOR,
                    wgpu::TextureUsages::STORAGE_BINDING,
                )
            }),
            exposure: exposure.create_view(&Default::default()),
            motion: fsr.dilated_motion().create_view(&Default::default()),
            groups: [None, None],
        });
        let StageRun { count, current } = fsr.run();
        let masks = ctx.targets.temporal_masks();
        if &images.input != input {
            images.input = input.clone();
            images.groups = [None, None];
        }
        let slot = &mut images.groups[usize::from(masks.is_some())];
        if slot.as_ref().is_none_or(|b| b.masks.as_ref() != masks) {
            let [r, c] = masks.map(|m| [&m[0], &m[1]]).unwrap_or([input, input]);
            let view = |binding, v| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(v),
            };
            let groups = [0, 1].map(|i| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(LABEL),
                    layout: &program.pipeline.get_bind_group_layout(0),
                    entries: &[
                        view(0, fsr.output()),
                        view(1, &images.motion),
                        view(2, &images.colors[1 - i]),
                        view(3, &images.colors[i]),
                        view(4, input),
                        view(5, r),
                        view(6, c),
                        view(8, &images.exposure),
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: program.params.as_entire_binding(),
                        },
                    ],
                })
            });
            *slot = Some(Bindings {
                masks: masks.cloned(),
                groups,
            });
        }
        let params = StabilityParams {
            jitter: fsr.jitter(),
            frames: count,
            masks_bound: u32::from(masks.is_some()),
        };
        crate::counters::write_buffer(ctx.queue, &program.params, 0, bytemuck::bytes_of(&params));
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(LABEL),
                timestamp_writes: ctx.timing.and_then(|t| t.compute_pass("FSR3")),
            });
        pass.set_pipeline(&program.pipeline);
        pass.set_bind_group(0, &slot.as_ref().unwrap().groups[current], &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        images.current = current;
    }
}
