//! Chunk admission and exact-size draws in the existing cull passes.
use super::*;
use crate::view::draw_list::gpu::GpuList;

pub(crate) static SCATTER: Module = Module {
    name: "scatter_cull",
    source: sgl_post_fx::embed_wgsl!("scatter.wgsl"),
    deps: &[
        &crate::shading::CULLING,
        &crate::shading::DRAW_INSTANCE,
        &crate::shading::scatter::STORAGE,
    ],
};
const BINDINGS: [u32; 8] = [
    binding::VIEW,
    binding::CANDIDATES,
    binding::CHAINS,
    binding::OBJECTS,
    binding::LISTS,
    binding::REGIONS,
    binding::OCCLUSION,
    binding::PYRAMID,
];
struct Programs {
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 2],
}
impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let layout = cull_layout(device, "scatter cull", &BINDINGS);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter cull"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter cull"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&SCATTER]).into()),
        });
        Creation::array([false, true].map(|late| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("scatter cull"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("scatter_cull"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("late", f64::from(u8::from(late)))],
                    ..Default::default()
                },
            })
        }))
        .map(move |pipelines| Self { layout, pipelines })
    }
}
struct Bound {
    buffers: [wgpu::Buffer; 7],
    pyramid: wgpu::TextureView,
    group: wgpu::BindGroup,
}
#[derive(Default)]
pub(super) struct Scatter {
    programs: Compiled<Programs>,
    groups: Vec<Vec<Bound>>,
}
impl Scatter {
    pub fn clear(&mut self) {
        self.groups.clear()
    }
    pub fn retain(&mut self, views: &FrameViews) {
        self.groups.truncate(views.cascade_count + 1);
        for (groups, slot) in self.groups.iter_mut().skip(1).zip(&views.cascades) {
            if groups.len() != slot.list.scatter.len() {
                groups.clear();
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        compiler: &Compiler,
        at: usize,
        list: &GpuList,
        chains: &wgpu::Buffer,
        occlusion: &wgpu::Buffer,
        pyramid: &wgpu::TextureView,
    ) {
        if list.scatter.is_empty() {
            if let Some(g) = self.groups.get_mut(at) {
                g.clear()
            }
            return;
        }
        let Some(programs) = self
            .programs
            .get(compiler, "scatter cull", || Programs::new)
        else {
            return;
        };
        if self.groups.len() <= at {
            self.groups.resize_with(at + 1, Vec::new)
        }
        let groups = &mut self.groups[at];
        let view = list.buffers();
        for (i, r) in list.scatter.iter().enumerate() {
            let buffers = [
                view.view,
                &r.params,
                chains,
                &r.placements,
                &r.commands,
                &r.regions,
                occlusion,
            ];
            if groups
                .get(i)
                .is_some_and(|g| g.pyramid == *pyramid && g.buffers.iter().eq(buffers))
            {
                continue;
            }
            let entries: [_; 8] = std::array::from_fn(|j| wgpu::BindGroupEntry {
                binding: BINDINGS[j],
                resource: if j == 7 {
                    wgpu::BindingResource::TextureView(pyramid)
                } else {
                    buffers[j].as_entire_binding()
                },
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &programs.layout,
                label: Some("scatter cull"),
                entries: &entries,
            });
            let bound = Bound {
                buffers: buffers.map(Clone::clone),
                pyramid: pyramid.clone(),
                group,
            };
            if i == groups.len() {
                groups.push(bound)
            } else {
                groups[i] = bound
            }
        }
        groups.truncate(list.scatter.len());
    }
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>, at: usize, list: &GpuList, late: bool) {
        if list.scatter.is_empty() {
            return;
        }
        let Some(programs) = self.programs.ready() else {
            return;
        };
        pass.set_pipeline(&programs.pipelines[usize::from(late)]);
        for (run, g) in list.scatter.iter().zip(&self.groups[at]) {
            if !run.active {
                continue;
            }
            pass.set_bind_group(0, &g.group, &[]);
            pass.dispatch_workgroups(run.groups[0], run.groups[1], 1);
        }
    }
}

#[cfg(test)]
#[test]
fn scatter_compute_validates() {
    let s = crate::shading::compose(&[&SCATTER]);
    let m = naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&m)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
}
