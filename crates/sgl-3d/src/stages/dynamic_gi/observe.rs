//! Per-cascade probe statistics and primary/visibility work. Reduce the
//! trace and copy allocation and convergence alongside it after blending.
use super::buffers::{ALLOCATION_TRACED, Allocation, CONVERGENCE_BYTES, Convergence};
use super::{DynamicGiChanges, volume};
use crate::content::dynamic_gi::{Cascades, DYNAMIC_GI_MAX_CASCADES};
use crate::diagnostics::DynamicGiReport;
use crate::view::compile::Compiled;
use crate::view::frame::FrameContext;
use crate::view::ray_observation::{self, Readbacks, Totals};
use crate::view::trace_paths::TracePaths;

pub(crate) static OBSERVE: crate::shading::Module = crate::shading::Module {
    name: "dynamic_gi_observe",
    source: sgl_post_fx::embed_wgsl!("observe.wgsl"),
    deps: &[&super::pipelines::COMMON, &crate::shading::SCENE_RAY_REDUCE],
};
/// The entry point the observation's pipeline is created with.
#[cfg(test)]
pub(crate) const OBSERVE_ENTRY: &str = "observe";

/// The probes' bins of rays (`DDGI_OBSERVED_RAY_BINS`).
const RAY_BINS: usize = 8;

/// `DdgiObservation` in observe.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Observation {
    rays: u32,
    fixed_rays: u32,
    hits: u32,
    probes: [u32; RAY_BINS],
}

const OBSERVATION_BYTES: u64 = std::mem::size_of::<Observation>() as u64;
/// The allocation's counts the report takes: up to and including the
/// probes not yet blended.
const ALLOCATION_COUNTS: u64 = std::mem::offset_of!(Allocation, bins) as u64;
/// A cascade's part of a frame's readback.
const READBACK_BYTES: u64 = WORK_BYTES + OBSERVATION_BYTES + ALLOCATION_COUNTS + CONVERGENCE_BYTES;

const WORK_BYTES: u64 = 2 * Totals::BYTES;
const TRACE_THREADS: u32 = 32;

/// What the CPU knows of a cascade in an observed frame.
#[derive(Clone, Copy)]
pub(super) struct Frame {
    /// The frames the renderer finished before it.
    pub number: u64,
    pub cascade: u32,
    pub probes: u32,
    pub changes: DynamicGiChanges,
    pub scrolled: [i32; 3],
    pub moving_bounds: u32,
}

pub(super) struct Observer {
    pipeline: Compiled<wgpu::ComputePipeline>,
    sums: wgpu::Buffer,
    work: wgpu::Buffer,
    pub queue: Readbacks<Cascades<Frame>>,
}

impl Observer {
    pub fn for_frame<'a>(
        slot: &'a mut Option<Self>,
        ctx: &FrameContext<'_>,
    ) -> Option<&'a mut Self> {
        if !ctx.effective.dynamic_gi_observation {
            return None;
        }
        let observer = slot.get_or_insert_with(|| Self {
            pipeline: Default::default(),
            sums: ray_observation::sums(ctx.device, OBSERVATION_BYTES),
            work: ray_observation::sums(ctx.device, WORK_BYTES),
            queue: Default::default(),
        });
        if !observer.queue.available() {
            return None;
        }
        ray_observation::reduction(&mut observer.pipeline, ctx.compiler, &OBSERVE)?;
        Some(observer)
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        paths: &mut TracePaths,
        cascade: usize,
        rays: &volume::Rays,
    ) {
        let size = rays.list.texture().size();
        let groups = (size.width * size.height).div_ceil(TRACE_THREADS);
        let [x, y] = super::buffers::dispatch(groups);
        paths.prepare_costs(device, self.pipeline.ready().unwrap(), cascade, x * y, 2);
    }

    pub fn observe(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        paths: &mut TracePaths,
        cascades: Cascades<(&volume::Volume, Frame)>,
    ) {
        let frames = cascades.map(|entry| entry.map(|(_, frame)| frame));
        let readback = self.queue.copy_target(
            device,
            READBACK_BYTES * DYNAMIC_GI_MAX_CASCADES as u64,
            frames,
        );
        for (cascade, observed) in cascades.into_iter().enumerate() {
            let Some((volume, _)) = observed else {
                continue;
            };
            let buffers = &volume.buffers;
            let costs = paths.costs(cascade).unwrap();
            let group = costs.group.get(
                device,
                "dynamic GI observation",
                &[
                    (0, wgpu::BindingResource::TextureView(&costs.view)),
                    (1, self.work.as_entire_binding()),
                    (3, wgpu::BindingResource::TextureView(&volume.rays.list)),
                    (4, wgpu::BindingResource::TextureView(&volume.rays.results)),
                    (5, self.sums.as_entire_binding()),
                    (6, buffers.allocation.as_entire_binding()),
                ],
            );
            encoder.clear_buffer(&self.sums, 0, None);
            encoder.clear_buffer(&self.work, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dynamic GI observation"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(self.pipeline.ready().unwrap());
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups_indirect(&buffers.allocation, 0);
            }
            let mut offset = cascade as u64 * READBACK_BYTES;
            for (source, size) in [
                (&self.work, WORK_BYTES),
                (&self.sums, OBSERVATION_BYTES),
                (&buffers.allocation, ALLOCATION_COUNTS),
                (&buffers.convergence, CONVERGENCE_BYTES),
            ] {
                encoder.copy_buffer_to_buffer(source, 0, readback, offset, size);
                offset += size;
            }
        }
    }

    pub fn take_reports(&mut self, device: &wgpu::Device) -> Vec<DynamicGiReport> {
        let mut reports = Vec::new();
        self.queue.drain(device, |bytes, frames, skipped| {
            for (part, frame) in bytes.chunks_exact(READBACK_BYTES as usize).zip(frames) {
                if let Some(frame) = frame {
                    reports.push(report(part, frame, skipped));
                }
            }
        });
        reports
    }
}

/// The report of the cascade `frame` describes from its part `bytes` of its
/// frame's readback, with the observed frames `skipped` before that frame.
fn report(bytes: &[u8], frame: Frame, skipped: u32) -> DynamicGiReport {
    let (work, bytes) = bytes.split_at(WORK_BYTES as usize);
    let (primary, visibility) = work.split_at(Totals::BYTES as usize);
    let (observation, rest) = bytes.split_at(OBSERVATION_BYTES as usize);
    let (allocation, convergence) = rest.split_at(ALLOCATION_COUNTS as usize);
    let observation: Observation = bytemuck::pod_read_unaligned(observation);
    let allocation: &[u32] = bytemuck::cast_slice(allocation);
    let word = |offset: u64| allocation[(offset / 4) as usize];
    let converged = convergence[std::mem::offset_of!(Convergence, converged)..][..4]
        .try_into()
        .map(u32::from_le_bytes)
        .unwrap();
    DynamicGiReport {
        frame: frame.number,
        cascade: frame.cascade,
        skipped,
        probes: frame.probes,
        traced_probes: word(ALLOCATION_TRACED),
        unblended_probes: word(std::mem::offset_of!(Allocation, unblended) as u64),
        blended_requests: word(std::mem::offset_of!(Allocation, demand) as u64),
        stride: 1 << word(std::mem::offset_of!(Allocation, stride) as u64),
        probes_by_rays: observation.probes,
        rays: observation.rays,
        fixed_rays: observation.fixed_rays,
        hits: observation.hits,
        primary: Totals::read(primary),
        visibility: Totals::read(visibility),
        paused: word(std::mem::offset_of!(Allocation, paused) as u64) != 0,
        converged: converged != 0,
        changes: frame.changes,
        scrolled: frame.scrolled,
        moving_bounds: frame.moving_bounds,
    }
}

/// The layout this module mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![mirror!(
        "dynamic_gi_observe",
        "DdgiObservation",
        Observation,
        [rays, fixed_rays, hits, probes,]
    )]
}

/// The constant this module shares with its shader.
#[cfg(test)]
pub(crate) fn constants() -> Vec<crate::shading::layout_tests::Constant> {
    vec![
        crate::shading::layout_tests::Constant::new(
            "dynamic_gi_observe",
            "DDGI_TRACE_THREADS",
            naga::Literal::U32(TRACE_THREADS),
        ),
        crate::shading::layout_tests::Constant::new(
            "dynamic_gi_observe",
            "DDGI_OBSERVED_RAY_BINS",
            naga::Literal::U32(RAY_BINS as u32),
        ),
    ]
}
