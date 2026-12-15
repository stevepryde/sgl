//! Shared reduction, binding and bounded readback for tracing stages.
use super::cached_group::CachedGroup;
use super::compile::{Compiled, Compiler, Creator};
use crate::diagnostics::{RayReport, RayWork};
use std::collections::VecDeque;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

/// SceneRayTotals in scene_rays_reduce.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Totals {
    rays: [u32; 2],
    hardware_queries: [u32; 2],
    rejected_hits: [u32; 2],
    retries: [u32; 2],
    candidates: [u32; 2],
    confirmed: [u32; 2],
    hardware_exhausted: [u32; 2],
    most_hardware_queries: u32,
    portable_queries: [u32; 2],
    visits: [u32; 2],
    walk_exhausted: [u32; 2],
    most_visits: u32,
}

impl Totals {
    pub const BYTES: u64 = size_of::<Self>() as u64;

    pub fn read(bytes: &[u8]) -> RayWork {
        let sums: Self = bytemuck::pod_read_unaligned(bytes);
        let wide = |[low, high]: [u32; 2]| u64::from(high) << 32 | u64::from(low);
        RayWork {
            rays: wide(sums.rays),
            hardware_queries: wide(sums.hardware_queries),
            rejected_hits: wide(sums.rejected_hits),
            retries: wide(sums.retries),
            candidates: wide(sums.candidates),
            confirmed: wide(sums.confirmed),
            hardware_exhausted: wide(sums.hardware_exhausted),
            most_hardware_queries: sums.most_hardware_queries,
            portable_queries: wide(sums.portable_queries),
            visits: wide(sums.visits),
            walk_exhausted: wide(sums.walk_exhausted),
            most_visits: sums.most_visits,
        }
    }
}

#[cfg(test)]
pub(crate) fn mirror() -> crate::shading::layout_tests::Mirror {
    crate::shading::layout_tests::mirror!(
        "ray_reduction",
        "SceneRayTotals",
        Totals,
        [
            rays,
            hardware_queries,
            rejected_hits,
            retries,
            candidates,
            confirmed,
            hardware_exhausted,
            most_hardware_queries,
            portable_queries,
            visits,
            walk_exhausted,
            most_visits,
        ]
    )
}

pub(crate) const BINDING: u32 = 17;
pub(crate) fn entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: BINDING,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba32Uint,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    }
}

/// Workgroup records and the group which reads them. The two-dimensional
/// dispatch can be wider than a texture, so both shaders linearise it.
pub(crate) struct Costs {
    pub view: wgpu::TextureView,
    pub group: CachedGroup,
}
impl Costs {
    pub fn new(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        groups: u32,
        records: u32,
    ) -> Self {
        let width = groups.min(device.limits().max_texture_dimension_2d);
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("ray workgroups"),
                size: wgpu::Extent3d {
                    width,
                    height: groups.div_ceil(width),
                    depth_or_array_layers: 3 * records,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            view,
            group: CachedGroup::new(pipeline.get_bind_group_layout(0)),
        }
    }
}

pub(crate) fn sums(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("ray totals"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

const PENDING: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;
const MOST_PENDING: usize = 8;

struct Slot {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicU8>,
}

/// Only submitted copies are mapped. An abandoned copy just returns its
/// untouched slot. Slots and callback signals survive the next frame.
pub(crate) struct Readbacks<T> {
    next: Option<(Slot, T)>,
    pending: VecDeque<(Slot, T, u32)>,
    spare: Vec<Slot>,
    skipped: u32,
    skipping: bool,
}

impl<T> Default for Readbacks<T> {
    fn default() -> Self {
        Self {
            next: None,
            pending: VecDeque::new(),
            spare: Vec::new(),
            skipped: 0,
            skipping: false,
        }
    }
}
impl<T> Readbacks<T> {
    pub fn begin(&mut self) {
        if let Some((slot, _)) = self.next.take() {
            self.spare.push(slot);
        }
        self.skipping = false;
    }
    pub fn available(&mut self) -> bool {
        self.skipping = self.pending.len() == MOST_PENDING;
        !self.skipping
    }
    pub fn copy_target(&mut self, device: &wgpu::Device, size: u64, frame: T) -> &wgpu::Buffer {
        let slot = self.spare.pop().unwrap_or_else(|| Slot {
            ready: Arc::default(),
            buffer: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("ray observation readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                },
            ),
        });
        &self.next.insert((slot, frame)).0.buffer
    }
    pub fn submitted(&mut self) {
        if std::mem::take(&mut self.skipping) {
            self.skipped = self.skipped.saturating_add(1);
        }
        if let Some((slot, frame)) = self.next.take() {
            slot.ready.store(PENDING, Ordering::Relaxed);
            let ready = slot.ready.clone();
            slot.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    ready.store(
                        if result.is_ok() { READY } else { FAILED },
                        Ordering::Release,
                    );
                });
            self.pending
                .push_back((slot, frame, std::mem::take(&mut self.skipped)));
        }
    }
    pub fn drain(&mut self, device: &wgpu::Device, mut read: impl FnMut(&[u8], T, u32)) {
        let _ = device.poll(wgpu::PollType::Poll);
        while let Some((slot, _, _)) = self.pending.front() {
            match slot.ready.load(Ordering::Acquire) {
                PENDING => break,
                READY => {}
                _ => panic!("ray observation readback failed"),
            }
            let (slot, frame, skipped) = self.pending.pop_front().unwrap();
            {
                let mapped = slot
                    .buffer
                    .slice(..)
                    .get_mapped_range()
                    .expect("mapped ray totals");
                read(&mapped, frame, skipped);
            }
            slot.buffer.unmap();
            self.spare.push(slot);
        }
    }
}

pub(crate) fn reduction<'a>(
    slot: &'a mut Compiled<wgpu::ComputePipeline>,
    compiler: &Compiler,
    root: &'static crate::shading::Module,
) -> Option<&'a mut wgpu::ComputePipeline> {
    slot.get(compiler, root.name, || {
        move |creator: &Creator<'_>| {
            let shader = creator
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(root.name),
                    source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[root]).into()),
                });
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(root.name),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        }
    })
}

#[derive(Default)]
pub(crate) struct Pass {
    totals: Option<wgpu::Buffer>,
    ran: bool,
}

/// Screen passes belong to views. Clear each pass once and add each
/// observed view into it before copying the renderer frame's two totals.
#[derive(Default)]
pub(crate) struct RayFrames {
    pub world: Pass,
    pub shadows: Pass,
    pipeline: Compiled<wgpu::ComputePipeline>,
    queue: Readbacks<RayReport>,
    finished: u64,
}
impl RayFrames {
    pub fn begin(&mut self) {
        self.queue.begin();
        self.world.ran = false;
        self.shadows.ran = false;
    }
    pub fn ready(&mut self, compiler: &Compiler) -> bool {
        self.queue.available()
            && reduction(
                &mut self.pipeline,
                compiler,
                &crate::shading::SCREEN_RAY_REDUCE,
            )
            .is_some()
    }
    pub fn pipeline(&self) -> &wgpu::ComputePipeline {
        self.pipeline.ready().unwrap()
    }
    pub fn copy(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if !self.world.ran && !self.shadows.ran {
            return;
        }
        let report = RayReport {
            frame: self.finished,
            world_reflections: self.world.ran.then(RayWork::default),
            traced_shadows: self.shadows.ran.then(RayWork::default),
            ..Default::default()
        };
        let target = self.queue.copy_target(device, 2 * Totals::BYTES, report);
        for (pass, offset) in [(&self.world, 0), (&self.shadows, Totals::BYTES)] {
            if pass.ran {
                encoder.copy_buffer_to_buffer(
                    pass.totals.as_ref().unwrap(),
                    0,
                    target,
                    offset,
                    Totals::BYTES,
                );
            }
        }
    }
    pub fn submitted(&mut self) {
        self.queue.submitted();
        self.finished += 1;
    }
    pub fn take(&mut self, device: &wgpu::Device) -> Vec<RayReport> {
        let mut reports = Vec::new();
        self.queue.drain(device, |bytes, mut report, skipped| {
            let (world, shadows) = bytes.split_at(Totals::BYTES as usize);
            report.skipped = skipped;
            report.world_reflections = report.world_reflections.map(|_| Totals::read(world));
            report.traced_shadows = report.traced_shadows.map(|_| Totals::read(shadows));
            reports.push(report);
        });
        reports
    }

    pub fn reduce(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        costs: &mut Costs,
        select: impl FnOnce(&mut Self) -> &mut Pass,
        dispatch: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) {
        let target = select(self);
        let totals = target
            .totals
            .get_or_insert_with(|| sums(device, Totals::BYTES));
        if !target.ran {
            encoder.clear_buffer(totals, 0, None);
            target.ran = true;
        }
        let group = costs.group.get(
            device,
            "ray reduction",
            &[
                (0, wgpu::BindingResource::TextureView(&costs.view)),
                (1, totals.as_entire_binding()),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ray reduction"),
            timestamp_writes: None,
        });
        pass.set_pipeline(self.pipeline());
        pass.set_bind_group(0, group, &[]);
        dispatch(&mut pass);
    }
}
