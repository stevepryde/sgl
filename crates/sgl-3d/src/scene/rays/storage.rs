//! Independently growable storage bindings. Offsets survive growth, including
//! writes queued before an abandoned frame.
use super::super::{SceneError, ranges::Ranges};
use std::ops::Range;

pub(super) struct Storage {
    pub buffer: wgpu::Buffer,
    words: Ranges,
    limit: u64,
    label: &'static str,
}

impl Storage {
    pub fn new(
        device: &wgpu::Device,
        label: &'static str,
        header: u32,
        extra: wgpu::BufferUsages,
        limit: u64,
    ) -> Self {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC
            | extra;
        Self {
            buffer: buffer(device, label, u64::from(header), usage),
            words: Ranges::new(header),
            limit,
            label,
        }
    }

    pub fn available(&self) -> u64 {
        self.limit - u64::from(self.words.end()) + self.words.free_units()
    }

    #[cfg(test)]
    pub fn limit_to_current_use(&mut self, limited: bool) {
        self.limit = if limited {
            // Occupy holes left by model replacement, so only ranges
            // released after this point can satisfy new tree requests.
            self.words = Ranges::new(self.words.end());
            u64::from(self.words.end())
        } else {
            u64::from(super::bvh::LEAF_BIT)
        };
    }

    #[cfg(test)]
    pub fn cap_free_words(&mut self, extra: u64, align: u32) {
        let start = self.words.end().next_multiple_of(align.max(1));
        self.words = Ranges::new(start);
        self.limit = u64::from(start) + extra;
    }

    pub fn allocate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        len: usize,
        align: u32,
    ) -> Result<Range<u32>, SceneError> {
        let range = self.reserve(len, align)?;
        self.grow(device, queue, range)
    }

    /// Check both model ranges before growing either GPU allocation.
    pub fn reserve(&mut self, len: usize, align: u32) -> Result<Range<u32>, SceneError> {
        let len = u32::try_from(len).map_err(|_| SceneError::DeviceLimit)?;
        let range = self
            .words
            .allocate_aligned(len, align)
            .ok_or(SceneError::DeviceLimit)?;
        let needed = u64::from(self.words.end());
        if needed > self.limit {
            self.words.free(range);
            return Err(SceneError::DeviceLimit);
        }
        Ok(range)
    }

    pub fn grow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        range: Range<u32>,
    ) -> Result<Range<u32>, SceneError> {
        let needed = u64::from(self.words.end());
        let capacity = self.buffer.size() / 4;
        if needed > capacity {
            let create = || {
                buffer(
                    device,
                    self.label,
                    needed.max(capacity * 2).min(self.limit),
                    self.buffer.usage(),
                )
            };
            // Native scopes resolve synchronously. Browser allocation errors
            // arrive asynchronously through the device's error handler.
            #[cfg(not(target_arch = "wasm32"))]
            let Some(grown) = super::acceleration::allocated(device, create) else {
                self.free(range);
                return Err(SceneError::DeviceLimit);
            };
            #[cfg(target_arch = "wasm32")]
            let grown = create();
            crate::counters::ray_source_growth();
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(self.label),
            });
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &grown, 0, self.buffer.size());
            queue.submit([encoder.finish()]);
            self.buffer = grown;
        }
        Ok(range)
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn words_in_use(&self) -> (u64, u64) {
        let end = u64::from(self.words.end());
        (end, end - self.words.free_units())
    }

    pub fn free(&mut self, range: Range<u32>) {
        self.words.free(range);
    }

    pub fn write(&self, queue: &wgpu::Queue, word: u32, values: &[u32]) {
        if !values.is_empty() {
            crate::counters::write_buffer(
                queue,
                &self.buffer,
                u64::from(word) * 4,
                bytemuck::cast_slice(values),
            );
        }
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &'static str,
    words: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: words * 4,
            usage,
            mapped_at_creation: false,
        },
    )
}
