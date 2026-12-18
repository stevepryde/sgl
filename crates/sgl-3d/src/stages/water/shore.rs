//! Mask edits only. Row distances and the column envelope share scratch
//! that lives just for the two ordered dispatches.
use super::{Creation, Creator, Field, SLOT, counters, shading};
pub(crate) static SHORE: shading::Module = shading::Module {
    name: "water shore",
    source: sgl_post_fx::embed_wgsl!("shore.wgsl"),
    deps: &[&super::GRID],
};

pub(super) struct Programs {
    rows: wgpu::ComputePipeline,
    columns: wgpu::ComputePipeline,
}

impl Programs {
    pub(super) fn new(creator: &Creator<'_>) -> Creation<Self> {
        let shader = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(SHORE.name),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[&SHORE]).into()),
            });
        let pipeline = |entry| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        pipeline("shore_rows")
            .zip(pipeline("shore_columns"))
            .map(|(rows, columns)| Self { rows, columns })
    }

    pub(super) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        f: &Field,
        view: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let scratch = counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("shore envelopes"),
                size: f.states[0].size(),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            },
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(SHORE.name),
            timestamp_writes: timing.and_then(|t| t.compute_pass(SHORE.name)),
        });
        for (pipe, last) in [
            (&self.rows, (3, f.mask.as_entire_binding())),
            (&self.columns, (2, wgpu::BindingResource::TextureView(view))),
        ] {
            let entries = [
                (
                    0,
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &f.uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(SLOT),
                    }),
                ),
                (1, scratch.as_entire_binding()),
                last,
            ];
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(SHORE.name),
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries
                    .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(f.current.area.side.div_ceil(64), 1, 1);
        }
    }
}
