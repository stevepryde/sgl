//! The camera's geometry statistics, read back without blocking: a frame's
//! render copies the GPU-built list's statistics words (and, with
//! diagnostics, its candidates' appended sections) for readback; once the
//! game submits the frame, `finish_frame` requests the map, which is never
//! waited on; a frame whose readback has arrived becomes what
//! `View::geometry_stats` describes, with its blended list's CPU
//! counts. An abandoned frame's copy never ran, so every frame starts with
//! nothing copied. A frame whose map fails reports nothing.
use super::GeometryStats;
use super::gpu::GpuList;
#[cfg(feature = "diagnostics")]
use crate::content::identity::ModelId;
use crate::shading::culling::CullStatistics;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Readbacks in flight at most; a frame past them is not read back, so a
/// game that never asks keeps bounded memory.
const MOST_PENDING: usize = 8;
const PENDING: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;

/// One frame's readback and what its CPU knew of it.
struct Pending {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicU8>,
    /// The blended list's counts.
    blended: GeometryStats,
    /// Each candidate slot's model, and the blended list's counts by model.
    #[cfg(feature = "diagnostics")]
    models: ModelStatistics,
    candidates: usize,
    scatter_commands: usize,
    #[cfg(feature = "diagnostics")]
    scatter: Arc<Vec<ModelId>>,
}

/// What attributes a frame's candidates' statistics to models.
#[cfg(feature = "diagnostics")]
pub(crate) struct ModelStatistics {
    pub slots: Arc<Vec<Option<ModelId>>>,
    pub blended: rustc_hash::FxHashMap<ModelId, (usize, u64)>,
}

/// The most recent completed frame's statistics.
#[derive(Default)]
struct Completed {
    stats: GeometryStats,
    #[cfg(feature = "diagnostics")]
    by_model: rustc_hash::FxHashMap<ModelId, (usize, u64)>,
}

#[derive(Default)]
pub(crate) struct StatisticsReadback {
    /// The frame rendered, until it is submitted.
    next: Option<Pending>,
    pending: VecDeque<Pending>,
    /// Readback buffers to reuse, each with the flag its map sets, which no
    /// map holds any longer: a frame takes both and makes neither (AR-14).
    spare: Vec<(wgpu::Buffer, Arc<AtomicU8>)>,
    latest: Option<Completed>,
    #[cfg(feature = "diagnostics")]
    scatter: Arc<Vec<ModelId>>,
}

impl StatisticsReadback {
    /// Starts a frame: nothing copied yet.
    pub fn begin(&mut self) {
        if let Some(next) = self.next.take() {
            self.spare.push((next.buffer, next.ready));
        }
    }

    /// Copies the frame's statistics of the camera's `list` for readback,
    /// with its blended list's counts `blended`.
    pub fn copy(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        list: &GpuList,
        blended: GeometryStats,
        #[cfg(feature = "diagnostics")] models: ModelStatistics,
    ) {
        if self.pending.len() >= MOST_PENDING {
            return;
        }
        let (draws, candidates) = list.statistics();
        let head = std::mem::size_of::<CullStatistics>() as u64;
        let ordinary = head + candidates.map_or(0, |(_, count)| u64::from(count) * 8);
        let size = ordinary + list.scatter.iter().map(|r| r.command_bytes()).sum::<u64>();
        let (buffer, ready) = match self
            .spare
            .iter()
            .position(|(spare, _)| spare.size() >= size)
        {
            Some(at) => {
                let (buffer, ready) = self.spare.swap_remove(at);
                ready.store(PENDING, Ordering::Relaxed);
                (buffer, ready)
            }
            None => (
                crate::counters::buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some("geometry statistics readback"),
                        size: size.next_power_of_two(),
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    },
                ),
                Arc::new(AtomicU8::new(PENDING)),
            ),
        };
        encoder.copy_buffer_to_buffer(draws, 0, &buffer, 0, head);
        if let Some((at, count)) = candidates.filter(|&(_, count)| count > 0) {
            encoder.copy_buffer_to_buffer(draws, at, &buffer, head, u64::from(count) * 8);
        }
        // Copy indirect counts after both phases. A hidden run has been
        // reset but never dispatched, so model attribution stays stable.
        let mut offset = ordinary;
        for r in &list.scatter {
            encoder.copy_buffer_to_buffer(&r.commands, 0, &buffer, offset, r.command_bytes());
            offset += r.command_bytes();
        }
        #[cfg(feature = "diagnostics")]
        {
            let ids = list
                .scatter
                .iter()
                .flat_map(|r| std::iter::repeat_n(r.model, (r.command_bytes() / 16) as usize));
            if !ids.clone().eq(self.scatter.iter().copied()) {
                self.scatter = Arc::new(ids.collect());
            }
        }
        self.next = Some(Pending {
            buffer,
            ready,
            blended,
            #[cfg(feature = "diagnostics")]
            models,
            scatter_commands: ((size - ordinary) / 16) as usize,
            candidates: candidates.map_or(0, |(_, count)| count as usize),
            #[cfg(feature = "diagnostics")]
            scatter: self.scatter.clone(),
        });
    }

    /// After the caller submitted the frame: requests its readback's map.
    pub fn submitted(&mut self) {
        if let Some(next) = self.next.take() {
            let ready = next.ready.clone();
            next.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let state = if result.is_ok() { READY } else { FAILED };
                    ready.store(state, Ordering::Release);
                });
            self.pending.push_back(next);
        }
    }

    /// Takes, without waiting, the frames the device has completed, in
    /// order: the newest becomes the latest.
    pub fn poll(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        while let Some(front) = self.pending.front() {
            match front.ready.load(Ordering::Acquire) {
                PENDING => break,
                READY => {}
                // A map that failed (a lost device) reports nothing of its
                // frame, as `timing` drops a failed frame's timestamps; its
                // buffer is not reused.
                _ => {
                    self.pending.pop_front();
                    continue;
                }
            }
            let pending = self.pending.pop_front().unwrap();
            let completed = self.latest.get_or_insert_with(Completed::default);
            {
                let mapped = pending
                    .buffer
                    .slice(..)
                    .get_mapped_range()
                    .expect("mapped draw list readback");
                let words: &[u32] = bytemuck::cast_slice(&mapped);
                let statistics: CullStatistics =
                    bytemuck::pod_read_unaligned(bytemuck::cast_slice(&words[..4]));
                let opaque = GeometryStats {
                    static_instances: (
                        statistics.static_sections as usize,
                        u64::from(statistics.static_triangles),
                    ),
                    moving_instances: (
                        statistics.moving_sections as usize,
                        u64::from(statistics.moving_triangles),
                    ),
                };
                completed.stats = opaque.with(&pending.blended);
                #[cfg(feature = "diagnostics")]
                {
                    // Reuse the high-water mark across completed frames.
                    let by_model = &mut completed.by_model;
                    by_model.clear();
                    by_model.extend(pending.models.blended);
                    let candidates = words[4..].chunks_exact(2);
                    for (model, counts) in pending
                        .models
                        .slots
                        .iter()
                        .take(pending.candidates)
                        .copied()
                        .zip(candidates)
                    {
                        if let Some(model) = model {
                            let total = by_model.entry(model).or_default();
                            total.0 += counts[0] as usize;
                            total.1 += u64::from(counts[1]);
                        }
                    }
                }
                let first = 4 + pending.candidates * 2;
                for (_i, command) in words[first..]
                    .chunks_exact(4)
                    .take(pending.scatter_commands)
                    .enumerate()
                {
                    let (instances, triangles) = scatter_counts(command[0], command[1]);
                    completed.stats.static_instances.0 += instances;
                    completed.stats.static_instances.1 += triangles;
                    #[cfg(feature = "diagnostics")]
                    {
                        let total = completed.by_model.entry(pending.scatter[_i]).or_default();
                        total.0 += instances;
                        total.1 += triangles;
                    }
                }
            }
            pending.buffer.unmap();
            self.spare.push((pending.buffer, pending.ready));
        }
    }

    /// The most recent completed frame's statistics; none before one
    /// completes.
    pub fn latest(&self) -> Option<GeometryStats> {
        self.latest.as_ref().map(|completed| completed.stats)
    }

    /// A borrow of the latest completed frame's counts by model.
    #[cfg(feature = "diagnostics")]
    pub fn latest_by_model(&self) -> Option<&rustc_hash::FxHashMap<ModelId, (usize, u64)>> {
        self.latest.as_ref().map(|completed| &completed.by_model)
    }
}

// The product can exceed a u32 even when one command fits the device.
fn scatter_counts(vertices: u32, instances: u32) -> (usize, u64) {
    (
        instances as usize,
        u64::from(vertices / 3) * u64::from(instances),
    )
}

#[test]
fn scatter_counts_more_than_four_billion_triangles() {
    assert_eq!(scatter_counts(300_000, 50_000), (50_000, 5_000_000_000));
}
