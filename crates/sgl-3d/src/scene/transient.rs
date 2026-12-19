//! Buffer storage for caller-authored glow, heat shimmer, ground mist and fog volumes.
use super::SceneError;
use crate::content::transient::{
    FogVolume, Glow, GlowBatch, GlowKind, HeatDistortion, MAX_DISPLACEMENT_PIXELS, MAX_VERTICES,
};
use crate::shading::fog::{self, FogVolumeRecord};
use crate::shading::vertex::{GlowVertex, MistInstance};
use glam::Vec3;

/// The glow and heat buffers' usage: drawn from, written, and read back by
/// tests, which compare what a render origin move left in them.
const GLOW_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::VERTEX
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

pub(crate) struct Batch {
    pub range: std::ops::Range<u32>,
    pub bounds: [Vec3; 2],
    pub blend: crate::effects::GlowBlend,
    pub shader: Option<crate::GlowShaderId>,
    pub offset: u32,
}
const PARAM_WINDOW: u64 = crate::content::shader::SHADER_PARAMS_MAX_BYTES as u64;
pub(crate) struct Parameters {
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
}
impl Parameters {
    fn new(device: &wgpu::Device, size: u64) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glow params"),
            entries: &[crate::shading::glow::params_entry()],
        });
        let buffer = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("glow params"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glow params"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(PARAM_WINDOW),
                }),
            }],
        });
        Self {
            layout,
            group,
            buffer,
        }
    }
}
fn valid_triangle(vertices: &[Glow]) -> bool {
    let first = vertices[0];
    vertices.iter().all(|v| {
        v.soft_distance.is_finite()
            && v.soft_distance >= 0.
            && v.soft_distance == first.soft_distance
            && v.position
                .into_iter()
                .chain(v.color)
                .chain(v.uv)
                .all(f32::is_finite)
            && match (first.kind, v.kind) {
                (GlowKind::Uniform, GlowKind::Uniform) => true,
                (GlowKind::Line { .. }, GlowKind::Line { other, offset }) => {
                    offset.is_finite() && other.into_iter().all(f32::is_finite)
                }
                (GlowKind::Tapered { profile: a }, GlowKind::Tapered { profile: b }) => {
                    a == b
                        && b.taper.is_finite()
                        && b.ripple_frequency.into_iter().all(f32::is_finite)
                        && b.ripple_amplitude.is_finite()
                }
                _ => false,
            }
    })
}

pub(crate) struct Transient {
    pub batches: Vec<Batch>,
    parameters: Vec<u8>,
    pub uniform: Option<Parameters>,
    /// Glow vertices; `glow_count` of them are drawn.
    pub glow: wgpu::Buffer,
    pub glow_count: u32,
    /// The glow as the game gave it, which a render origin move translates.
    glow_vertices: Vec<Glow>,
    /// Heat triangle vertices; `heat_count` of them are drawn.
    pub heat: wgpu::Buffer,
    pub heat_count: u32,
    /// The heat triangles as the game gave them.
    heat_vertices: Vec<HeatDistortion>,
    /// Mist positions as the game gave them, in the render frame; each
    /// view's mist pass orders and uploads them from its eye
    /// (`stages::transparent::mist::Mist::order`).
    pub mist_positions: Vec<[f32; 3]>,
    /// Fog volume records; the first `fog_volume_corners.len()` are the
    /// scene's.
    pub fog_volumes: wgpu::Buffer,
    /// The world corners of each of the scene's fog volumes, in the records'
    /// order.
    pub fog_volume_corners: Vec<[Vec3; 8]>,
    /// Textured boxes have no ordinary volume record or upload.
    pub fog_fields: Vec<crate::FogField>,
    /// The fog volumes as the game gave them.
    fog_volume_list: Vec<FogVolume>,
    /// The records an update writes, kept between updates so that content
    /// set every frame allocates nothing once it has grown (AR-14).
    glow_records: Vec<GlowVertex>,
    fog_volume_records: Vec<FogVolumeRecord>,
}

impl Transient {
    /// No glow, heat or mist.
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            glow: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("transient glow"),
                    size: std::mem::size_of::<GlowVertex>() as u64,
                    usage: GLOW_USAGE,
                    mapped_at_creation: false,
                },
            ),
            glow_count: 0,
            batches: Vec::new(),
            parameters: Vec::new(),
            uniform: None,
            glow_vertices: Vec::new(),
            heat: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("bounded heat vertices"),
                    size: (MAX_VERTICES * std::mem::size_of::<HeatDistortion>()) as u64,
                    usage: GLOW_USAGE,
                    mapped_at_creation: false,
                },
            ),
            heat_count: 0,
            heat_vertices: Vec::new(),
            mist_positions: Vec::new(),
            fog_volumes: fog_volume_buffer(device, 1),
            fog_volume_corners: Vec::new(),
            fog_fields: Vec::new(),
            fog_volume_list: Vec::new(),
            glow_records: Vec::new(),
            fog_volume_records: Vec::new(),
        }
    }

    /// Replaces the fog volumes, growing the retained buffer as needed. Invalid volumes or
    /// content exceeding the device limits fail and keep the previous ones.
    pub fn update_fog_volumes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volumes: &[FogVolume],
    ) -> Result<(), SceneError> {
        let limits = device.limits();
        let bytes = record_bytes::<FogVolumeRecord>(
            volumes.len(),
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
        )?;
        if !volumes.iter().all(valid_volume) {
            return Err(SceneError::InvalidFogVolume);
        }
        if bytes > self.fog_volumes.size() {
            self.fog_volumes = fog_volume_buffer(device, volumes.len() as u64);
        }
        self.write_fog_volumes(queue, volumes);
        Ok(())
    }

    /// Writes accepted volumes into their reserved buffer.
    fn write_fog_volumes(&mut self, queue: &wgpu::Queue, volumes: &[FogVolume]) {
        let records = &mut self.fog_volume_records;
        records.clear();
        records.extend(volumes.iter().map(FogVolumeRecord::new));
        let bytes: &[u8] = bytemuck::cast_slice(records);
        if !bytes.is_empty() {
            crate::counters::write_buffer(queue, &self.fog_volumes, 0, bytes);
        }
        self.fog_volume_corners.clear();
        self.fog_volume_corners
            .extend(volumes.iter().map(fog::corners));
        self.fog_volume_list.clear();
        self.fog_volume_list.extend_from_slice(volumes);
    }

    /// Replaces the mist's positions, which a view's buffer of the device's
    /// largest size must hold.
    pub fn update_mist(
        &mut self,
        device: &wgpu::Device,
        positions: &[[f32; 3]],
    ) -> Result<(), SceneError> {
        record_bytes::<MistInstance>(positions.len(), device.limits().max_buffer_size)?;
        self.mist_positions.clear();
        self.mist_positions.extend_from_slice(positions);
        Ok(())
    }

    /// Validate the entire stream before changing CPU records or GPU buffers.
    pub fn update_glow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batches: &[GlowBatch<'_>],
        programs: &super::hdr_effects::FragmentPrograms<crate::GlowShaderId>,
    ) -> Result<(), SceneError> {
        let limits = device.limits();
        let limit = limits.max_buffer_size;
        let alignment = limits.min_uniform_buffer_offset_alignment as usize;
        let mut count = 0usize;
        let mut end = 0usize;
        let mut required = 0;
        for batch in batches {
            count = count
                .checked_add(batch.vertices.len())
                .ok_or(SceneError::DeviceLimit)?;
            if !batch.vertices.len().is_multiple_of(3)
                || !batch.vertices.chunks_exact(3).all(valid_triangle)
            {
                return Err(SceneError::InvalidGlow);
            }
            if let Some(shader) = batch.shader {
                let expected = programs
                    .slots
                    .get(shader.shader)
                    .ok_or(SceneError::UnknownGlowShader)?
                    .layout
                    .size;
                if shader.parameters.len() != expected as usize {
                    return Err(SceneError::ShaderParameters {
                        expected,
                        given: shader.parameters.len().try_into().unwrap_or(u32::MAX),
                    });
                }
                // Every offset exposes a full binding window, though only the
                // declared block is uploaded. Adjacent windows may overlap.
                let offset = end
                    .checked_next_multiple_of(alignment)
                    .ok_or(SceneError::DeviceLimit)?;
                required = offset
                    .checked_add(PARAM_WINDOW as usize)
                    .ok_or(SceneError::DeviceLimit)?;
                if offset > u32::MAX as usize
                    || required as u64 > limit
                    || PARAM_WINDOW > limits.max_uniform_buffer_binding_size
                    || limits.max_dynamic_uniform_buffers_per_pipeline_layout == 0
                {
                    return Err(SceneError::DeviceLimit);
                }
                end = offset + expected as usize;
            }
        }
        let bytes = record_bytes::<GlowVertex>(count, limit)?;
        if bytes > self.glow.size() {
            self.glow = crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("transient glow"),
                    size: bytes.max(self.glow.size().saturating_mul(2)).min(limit),
                    usage: GLOW_USAGE,
                    mapped_at_creation: false,
                },
            );
        }
        self.glow_count = count as u32;
        self.glow_vertices.clear();
        self.batches.clear();
        self.parameters.clear();
        for batch in batches {
            let start = self.glow_vertices.len() as u32;
            self.glow_vertices.extend_from_slice(batch.vertices);
            let mut bounds = [Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)];
            for v in batch.vertices {
                let point = Vec3::from(v.position);
                bounds = [bounds[0].min(point), bounds[1].max(point)];
            }
            let mut offset = 0;
            if let Some(shader) = batch.shader {
                let aligned = self.parameters.len().next_multiple_of(alignment);
                self.parameters.resize(aligned, 0);
                self.parameters.extend_from_slice(shader.parameters);
                offset = aligned as u32;
            }
            self.batches.push(Batch {
                range: start..self.glow_vertices.len() as u32,
                bounds,
                blend: batch.blend,
                shader: batch.shader.map(|s| s.shader),
                offset,
            });
        }
        if required == 0 {
            self.uniform = None;
        } else {
            if self
                .uniform
                .as_ref()
                .is_none_or(|u| u.buffer.size() < required as u64)
            {
                self.uniform = Some(Parameters::new(device, required as u64));
            }
            crate::counters::write_buffer(
                queue,
                &self.uniform.as_ref().unwrap().buffer,
                0,
                &self.parameters,
            );
        }
        self.write_glow(queue);
        Ok(())
    }

    /// Writes accepted vertices into their reserved buffer.
    fn write_glow(&mut self, queue: &wgpu::Queue) {
        let records = &mut self.glow_records;
        records.clear();
        records.extend(self.glow_vertices.iter().map(GlowVertex::new));
        if !records.is_empty() {
            crate::counters::write_buffer(queue, &self.glow, 0, bytemuck::cast_slice(records));
        }
    }

    pub fn update_heat(
        &mut self,
        queue: &wgpu::Queue,
        vertices: &[HeatDistortion],
    ) -> Result<(), SceneError> {
        if vertices.len() > MAX_VERTICES || !vertices.len().is_multiple_of(3) {
            return Err(SceneError::HeatVertexCount);
        }
        if vertices.iter().any(|v| {
            v.position.iter().any(|x| !x.is_finite())
                || v.displacement
                    .iter()
                    .any(|x| !x.is_finite() || x.abs() > MAX_DISPLACEMENT_PIXELS)
                || !v.weight.is_finite()
                || !(0.0..=1.0).contains(&v.weight)
        }) {
            return Err(SceneError::InvalidHeatVertex);
        }
        self.heat_count = vertices.len() as u32;
        if self.heat_count > 0 {
            crate::counters::write_buffer(queue, &self.heat, 0, bytemuck::cast_slice(vertices));
        }
        self.heat_vertices.clear();
        self.heat_vertices.extend_from_slice(vertices);
        Ok(())
    }

    /// The heat triangles as the game gave them, `heat_count` vertices: the
    /// heat pass bounds what it copies and draws by them
    /// (`stages::transparent::heat`).
    pub fn heat_vertices(&self) -> &[HeatDistortion] {
        &self.heat_vertices
    }

    /// Whether `move_origin(by)` keeps every position it translates finite.
    pub fn moves_finitely(&self, by: Vec3) -> bool {
        let glow = self.glow_vertices.iter().flat_map(|vertex| {
            let other = match vertex.kind {
                GlowKind::Line { other, .. } => Some(other),
                _ => None,
            };
            std::iter::once(vertex.position).chain(other)
        });
        let heat = self.heat_vertices.iter().map(|vertex| vertex.position);
        let fog = self
            .fog_volume_list
            .iter()
            .map(|volume| volume.center.to_array())
            .chain(self.fog_fields.iter().map(|f| f.volume.center.to_array()));
        glow.chain(heat)
            .chain(self.mist_positions.iter().copied())
            .chain(fog)
            .all(|position| (Vec3::from_array(position) - by).is_finite())
    }

    /// Moves the render origin by `by` (`Scene::move_origin`): the glow,
    /// heat and mist positions and the fog volumes' centres, rewritten as
    /// their updates write them.
    pub fn move_origin(&mut self, queue: &wgpu::Queue, by: Vec3) {
        let moved = |position: [f32; 3]| (Vec3::from_array(position) - by).to_array();
        for vertex in &mut self.glow_vertices {
            vertex.position = moved(vertex.position);
            if let GlowKind::Line { other, .. } = &mut vertex.kind {
                *other = moved(*other);
            }
        }
        for batch in &mut self.batches {
            for point in &mut batch.bounds {
                *point -= by;
            }
        }
        self.write_glow(queue);
        for vertex in &mut self.heat_vertices {
            vertex.position = moved(vertex.position);
        }
        if !self.heat_vertices.is_empty() {
            crate::counters::write_buffer(
                queue,
                &self.heat,
                0,
                bytemuck::cast_slice(&self.heat_vertices),
            );
        }
        for position in &mut self.mist_positions {
            *position = moved(*position);
        }
        for field in &mut self.fog_fields {
            field.volume.center -= by;
        }
        let mut volumes = std::mem::take(&mut self.fog_volume_list);
        for volume in &mut volumes {
            volume.center -= by;
        }
        self.write_fog_volumes(queue, &volumes);
    }
}

fn fog_volume_buffer(device: &wgpu::Device, volumes: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("fog volumes"),
            size: volumes * std::mem::size_of::<FogVolumeRecord>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

/// Bound counts before allocating CPU records or mutating retained content.
/// Draw and record indices are u32, even on hosts with wider slice lengths.
fn record_bytes<T>(count: usize, limit: u64) -> Result<u64, SceneError> {
    let count = u32::try_from(count).map_err(|_| SceneError::DeviceLimit)?;
    let bytes = u64::from(count)
        .checked_mul(std::mem::size_of::<T>() as u64)
        .ok_or(SceneError::DeviceLimit)?;
    if bytes > limit {
        return Err(SceneError::DeviceLimit);
    }
    Ok(bytes)
}

pub(super) fn valid_volume(volume: &FogVolume) -> bool {
    let rotation = volume.rotation;
    volume.center.is_finite()
        && rotation.is_finite()
        && rotation.length_squared() > 0.
        && volume.size.is_finite()
        && volume.size.min_element() > 0.
        && [volume.density, volume.edge_fade]
            .into_iter()
            .chain(volume.albedo)
            .all(|value| value.is_finite() && value >= 0.)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
