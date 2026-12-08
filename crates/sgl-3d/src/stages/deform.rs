//! Deform, prepare's GPU step: morphs and skins each deforming instance
//! whose deformation changed since the last submitted frame, once per frame
//! in one compute pass, into its deformed vertices in the scene source,
//! which every geometry pass reads (the architecture's "Deformation").
//!
//! Reads: the scene's deformations for the frame (`Scene::deformations`)
//! and the scene source. Writes: the deforming instances' deformed vertices
//! in the scene source. Honours: nothing. Timing group: "deform".
use crate::shading::culling::dispatch_side;
use crate::shading::deformation::{DeformDispatch, DeformHeader};
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::frame::FrameContext;

pub(crate) static DEFORM: crate::shading::Module = crate::shading::Module {
    name: "deform",
    source: sgl_post_fx::embed_wgsl!("deform.wgsl"),
    deps: &[
        &crate::shading::SCENE_SOURCE,
        &crate::shading::PACKED_VERTEX,
        &crate::shading::DEFORMATION,
        &crate::shading::NORMAL_TRANSFORM,
    ],
};
/// The entry point the deform stage's pipeline is created with.
pub(crate) const DEFORM_ENTRY: &str = "deform";

/// The workgroups that deform `vertex_count` vertices, one an invocation,
/// 64 a workgroup.
fn mesh_workgroups(vertex_count: u32) -> u32 {
    vertex_count.div_ceil(64)
}

/// The workgroups along x and y of a dispatch of `workgroups`, remapped to
/// two dimensions as the cull's dispatches are, so none exceeds WebGPU's
/// 65,535 a dimension; the shader linearises by `num_workgroups.x`.
fn workgroups(workgroups: u32) -> [u32; 2] {
    dispatch_side(workgroups)
}

/// Fills `staging` with the frame's header and `work`'s records, each with
/// its first workgroup, the workgroups of the records before it: the
/// workgroups of all of them follow one another, so one dispatch deforms
/// every mesh. Returns the workgroups, or none where they pass a `u32`.
fn pack(work: &[DeformDispatch], staging: &mut Vec<u8>) -> Option<u32> {
    staging.clear();
    let mut workgroups = 0u32;
    staging.extend_from_slice(bytemuck::bytes_of(&DeformHeader::default()));
    for record in work {
        let record = DeformDispatch {
            first_workgroup: workgroups,
            ..*record
        };
        workgroups = workgroups.checked_add(mesh_workgroups(record.vertex_count))?;
        staging.extend_from_slice(bytemuck::bytes_of(&record));
    }
    let header = DeformHeader {
        count: work.len() as u32,
        workgroups,
    };
    staging[..std::mem::size_of::<DeformHeader>()].copy_from_slice(bytemuck::bytes_of(&header));
    Some(workgroups)
}

pub(crate) struct Deform {
    pipeline: Compiled<wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    /// The frame's header and records (`pack`).
    records: wgpu::Buffer,
    /// The bind group over the scene source it was made for and `records`.
    group: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    staging: Vec<u8>,
}

impl Deform {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("deform"),
            entries: &[entry(0, false), entry(1, true)],
        });
        Self {
            pipeline: Compiled::default(),
            layout,
            records: records(
                device,
                (std::mem::size_of::<DeformHeader>() + std::mem::size_of::<DeformDispatch>())
                    as u64,
            ),
            group: None,
            staging: Vec::new(),
        }
    }

    fn pipeline(
        creator: &Creator<'_>,
        layout: &wgpu::BindGroupLayout,
    ) -> Creation<wgpu::ComputePipeline> {
        let device = creator.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deform"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&DEFORM]).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("deform"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("deform"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(DEFORM_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    /// Writes the frame's deformations, before any pass draws scene
    /// geometry.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>) {
        self.dispatch(
            (ctx.device, ctx.compiler),
            ctx.queue,
            ctx.encoder,
            ctx.scene,
            ctx.timing,
        );
    }

    /// Writes `scene`'s deformations for the frame it prepared: one
    /// dispatch over every mesh's records (`pack`).
    pub(crate) fn dispatch(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &crate::Scene,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let work = &scene.deformations;
        if work.is_empty() {
            return;
        }
        let Some(pipeline) = self.pipeline.get(compiler, "deform", || {
            let layout = self.layout.clone();
            move |creator: &Creator<'_>| Self::pipeline(creator, &layout)
        }) else {
            return;
        };
        crate::counters::deformed(work.len());
        let Some(total) = pack(work, &mut self.staging) else {
            return;
        };
        let size = self.staging.len() as u64;
        if self.records.size() < size {
            self.records = records(device, size.next_power_of_two());
            self.group = None;
        }
        crate::counters::write_buffer(queue, &self.records, 0, &self.staging);
        let source = scene.rays.source();
        if self.group.as_ref().is_none_or(|(bound, _)| bound != source) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("deform"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.records.as_entire_binding(),
                    },
                ],
            });
            self.group = Some((source.clone(), group));
        }
        let (_, group) = self.group.as_ref().unwrap();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("deform"),
            timestamp_writes: timing.and_then(|t| t.compute_pass("deform")),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        let [x, y] = workgroups(total);
        pass.dispatch_workgroups(x, y, 1);
    }
}

fn records(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("deform dispatches"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Defect: a frame's meshes past 65 535 × 64 vertices in all dispatched
    // along x alone, which wgpu refuses on a device of WebGPU's default
    // `max_compute_workgroups_per_dimension`, or a remap that leaves their
    // last vertices undeformed. The oracle is that limit and the workgroup
    // count: each dimension within the limit, reaching every workgroup.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_large_dispatch_stays_within_the_limit_and_reaches_every_workgroup() {
        let limit = wgpu::Limits::default().max_compute_workgroups_per_dimension;
        // Up to the most a dispatch of two dimensions holds.
        for total in [1, limit, limit + 1, limit * 3 + 7, limit * limit] {
            let [x, y] = workgroups(total);
            assert!(x <= limit && y <= limit, "{total}: {x} × {y}");
            assert!(
                u64::from(x) * u64::from(y) >= u64::from(total),
                "{total}: {x} × {y}"
            );
        }
    }

    // Defect: a record's first workgroup counted from its own vertices or
    // overlapping the one before, so two meshes' workgroups write one
    // mesh's vertices and another's go undeformed; or the header's count
    // or workgroups disagreeing with the records. The oracle is the
    // vertex counts: each mesh takes the ceiling of its vertices over 64
    // workgroups, consecutively from zero.
    #[wasm_bindgen_test(unsupported = test)]
    fn each_mesh_takes_its_own_run_of_workgroups() {
        let mesh = |vertex_count| DeformDispatch {
            vertex_count,
            ..Default::default()
        };
        let mut staging = Vec::new();
        let total = pack(&[mesh(1), mesh(64), mesh(65), mesh(130)], &mut staging);
        assert_eq!(total, Some(1 + 1 + 2 + 3));
        let header: DeformHeader =
            bytemuck::pod_read_unaligned(&staging[..std::mem::size_of::<DeformHeader>()]);
        assert_eq!(header.count, 4);
        assert_eq!(header.workgroups, 7);
        let records: Vec<DeformDispatch> = staging[std::mem::size_of::<DeformHeader>()..]
            .chunks(std::mem::size_of::<DeformDispatch>())
            .map(bytemuck::pod_read_unaligned)
            .collect();
        let firsts: Vec<u32> = records.iter().map(|r| r.first_workgroup).collect();
        assert_eq!(firsts, [0, 1, 2, 4]);
        // Workgroups that pass a `u32` dispatch nothing: 65 meshes of 2^26.
        assert_eq!(pack(&vec![mesh(u32::MAX); 65], &mut staging), None);
        assert!(pack(&vec![mesh(u32::MAX); 63], &mut staging).is_some());
    }
}
