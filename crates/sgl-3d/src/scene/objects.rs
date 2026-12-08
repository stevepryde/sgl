//! The scene's object records: one storage buffer holding each instance's
//! `ObjectUniform` at its index. Group 1 binds it whole, with the scene's ray
//! buffers, and each instance of a draw reads its own record at the index its
//! draw instance names (`shading::vertex::DrawInstance`), as Bevy's batched
//! draws read each instance's `MeshUniform` from one buffer. Beside it, a
//! second storage buffer holds each instance's shader data
//! (`Scene::set_instance_shader_data`), this frame's and the last submitted
//! frame's, at its index, which only a game's shader's programs read
//! (shader_inputs_bound.wgsl), as Godot b130438 keeps instance uniforms in
//! its global shader uniform buffer apart from its instance records, which
//! name only where they start (`instance_uniforms_ofs`,
//! servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h
//! 353, read through `global_shader_uniforms.data` in
//! scene_shader_forward_clustered.cpp 922–923): a program without a shader
//! reads records of the size it always did. Both grow as instances are
//! added; growing rewrites every record.
use super::SceneError;
use crate::shading::uniforms::ObjectUniform;
use crate::static_lighting::AmbientCube;

/// The bytes between consecutive records, `array<Object>`'s stride.
const STRIDE: u64 = std::mem::size_of::<ObjectUniform>() as u64;
/// The bytes of an instance's shader data: this frame's and the last
/// submitted frame's `vec4<f32>`.
const SHADER_DATA_STRIDE: u64 = std::mem::size_of::<ShaderData>() as u64;

/// An instance's shader data, this frame's and the last submitted frame's.
pub(crate) type ShaderData = [[f32; 4]; 2];

pub(crate) struct Objects {
    buffer: wgpu::Buffer,
    shader_data: wgpu::Buffer,
    /// The records and the shader data as last set, which the buffers
    /// mirror once uploaded (`upload`).
    records: Mirrored<ObjectUniform>,
    shader: Mirrored<ShaderData>,
}

/// Records kept on the CPU and uploaded together at the frame's start, as
/// the ray instance entries are (`rays::instances`): a set marks a record
/// only where it changed, and an upload writes each run of marked records
/// from the CPU copy, a run going on over fewer than `UPLOAD_GAP`
/// unchanged ones, so a frame that poses moving instances among static ones
/// writes a run a cluster, not a record an edit, and a record set again to
/// what it holds writes nothing.
struct Mirrored<T: bytemuck::Pod> {
    values: Vec<T>,
    /// Whether each value changed since the last upload, and the indices
    /// of those that did, each once.
    marked: Vec<bool>,
    changed: Vec<u32>,
    /// The buffer was replaced: the next upload writes every value.
    whole: bool,
}

impl<T: bytemuck::Pod> Mirrored<T> {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            marked: Vec::new(),
            changed: Vec::new(),
            whole: false,
        }
    }

    /// Value `index`, growing the values with zeroes to reach it.
    fn at(&mut self, index: usize) -> &mut T {
        if self.values.len() <= index {
            self.values.resize(index + 1, bytemuck::Zeroable::zeroed());
            self.marked.resize(index + 1, false);
        }
        &mut self.values[index]
    }

    /// Sets value `index`, marking it where it changed.
    fn set(&mut self, index: usize, value: T) {
        let held = self.at(index);
        if bytemuck::bytes_of(held) != bytemuck::bytes_of(&value) {
            *held = value;
            self.mark(index);
        }
    }

    fn mark(&mut self, index: usize) {
        if !self.marked[index] {
            self.marked[index] = true;
            self.changed.push(index as u32);
        }
    }

    /// Writes the values changed since the last upload into `buffer`, or
    /// every value where the buffer was replaced since.
    fn upload(&mut self, queue: &wgpu::Queue, buffer: &wgpu::Buffer) {
        let stride = std::mem::size_of::<T>() as u64;
        if self.whole {
            if !self.values.is_empty() {
                crate::counters::write_buffer(queue, buffer, 0, bytemuck::cast_slice(&self.values));
            }
        } else {
            self.changed.sort_unstable();
            for run in self
                .changed
                .chunk_by(|a, b| b - a <= crate::scene::UPLOAD_GAP)
            {
                let (first, last) = (run[0] as usize, run[run.len() - 1] as usize);
                crate::counters::write_buffer(
                    queue,
                    buffer,
                    first as u64 * stride,
                    bytemuck::cast_slice(&self.values[first..=last]),
                );
            }
        }
        for &index in &self.changed {
            self.marked[index as usize] = false;
        }
        self.changed.clear();
        self.whole = false;
    }
}

impl Objects {
    /// Room for one record.
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: object_buffer(device, 1),
            shader_data: shader_data_buffer(device, 1),
            records: Mirrored::new(),
            shader: Mirrored::new(),
        }
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub fn shader_data(&self) -> &wgpu::Buffer {
        &self.shader_data
    }

    /// Room for `count` records. A replaced buffer takes every record and
    /// every instance's shader data at the next upload.
    pub fn reserve(&mut self, device: &wgpu::Device, count: usize) -> Result<(), SceneError> {
        let capacity = self.buffer.size() / STRIDE;
        if count as u64 <= capacity {
            return Ok(());
        }
        let limits = device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
            / STRIDE;
        if count as u64 > limit {
            return Err(SceneError::DeviceLimit);
        }
        let records = (count as u64).max(capacity * 2).min(limit);
        self.buffer = object_buffer(device, records);
        self.shader_data = shader_data_buffer(device, records);
        self.records.whole = true;
        self.shader.whole = true;
        Ok(())
    }

    /// Sets the record at `index`, which the next upload writes where it
    /// changed.
    pub fn set(&mut self, index: usize, record: &ObjectUniform) {
        self.records.set(index, *record);
    }

    /// Sets the shader data of the instance at `index`.
    pub fn set_shader_data(&mut self, index: usize, data: &ShaderData) {
        self.shader.set(index, *data);
    }

    /// Sets the ambient cube of the record at `index`.
    pub fn set_baked_irradiance(&mut self, index: usize, cube: AmbientCube) {
        let mut record = *self.records.at(index);
        record.baked_irradiance = cube.packed();
        self.records.set(index, record);
    }

    /// Uploads the records and shader data set since the last upload
    /// (`Mirrored`): the scene's frame does at its start, and a probe
    /// capture before it draws.
    pub fn upload(&mut self, queue: &wgpu::Queue) {
        self.records.upload(queue, &self.buffer);
        self.shader.upload(queue, &self.shader_data);
    }
}

fn shader_data_buffer(device: &wgpu::Device, records: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("scene instance shader data"),
            size: records * SHADER_DATA_STRIDE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

fn object_buffer(device: &wgpu::Device, records: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("scene objects"),
            size: records * STRIDE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}
