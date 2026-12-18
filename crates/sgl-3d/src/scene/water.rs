//! Scene-owned local waves. One finished state and two scratch states:
//! a retry can replay any number of substeps without reading its own trial.
use super::{Scene, SceneError};
use crate::{ShaderResource, ShaderResourceId as Id, counters};
use glam::{UVec2, Vec2, Vec3};
use wgpu::BufferUsages as Usage;

/// A square reflecting basin in field-local metres, from (0,0) to
/// (extent,extent). A game chooses its placement and rest elevation.
#[derive(Clone, Copy, Debug)]
pub struct WaterField {
    /// Cells per side.
    pub resolution: u32,
    /// Side length in metres.
    pub extent: f32,
    /// Uniform still-water depth in metres.
    pub depth: f32,
    /// Maximum absolute height in metres. Include in the material bound.
    pub displacement_bound: f32,
    /// Emit crest foam in the surface's fourth channel.
    pub foam: bool,
}

impl Default for WaterField {
    fn default() -> Self {
        Self {
            resolution: 128,
            extent: 32.,
            depth: 2.,
            displacement_bound: 0.5,
            foam: false,
        }
    }
}

/// A circular height impulse added once at the first substep.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Zeroable, bytemuck::Pod)]
pub struct WaterImpulse {
    /// Field-local X and Z in metres.
    pub center: [f32; 2],
    /// Radius in metres.
    pub radius: f32,
    /// Signed displacement at the centre, in metres.
    pub height: f32,
}

/// A cell of the published surface. Height is relative to rest, in metres.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Zeroable, bytemuck::Pod)]
pub struct WaterSample {
    pub height: f32,
    slopes: [f32; 2],
    pub foam: f32,
}

impl WaterSample {
    /// Field-local unit normal, Y up.
    pub fn normal(self) -> Vec3 {
        Vec3::new(self.slopes[0], 1., self.slopes[1]).normalize()
    }
}

const MAX_STEPS: usize = 64;
const MAX_IMPULSES: usize = 12;

// One WebGPU dynamic uniform slot, including the impulse array.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Zeroable, bytemuck::Pod)]
pub(crate) struct Step {
    pub start: [u32; 2],
    pub end: [u32; 2],
    pub side: u32,
    pub count: u32,
    pub masked: u32,
    pub foam: u32,
    pub spacing: f32,
    pub depth: f32,
    pub dt: f32,
    pub decay: f32,
    pub bound: f32,
    pub gravity: f32,
    pub pad1: u32,
    pub pad2: u32,
    pub impulses: [WaterImpulse; MAX_IMPULSES],
}

impl Step {
    pub fn size(&self) -> UVec2 {
        UVec2::from(self.end) - UVec2::from(self.start)
    }
    fn grow(&mut self) {
        if self.start != self.end {
            self.start = self.start.map(|v| v.saturating_sub(1));
            self.end = self.end.map(|v| (v + 1).min(self.side));
        }
    }
    fn include(&mut self, impulse: WaterImpulse) {
        let p = Vec2::from(impulse.center);
        let lo = ((p - impulse.radius) / self.spacing)
            .as_uvec2()
            .min(UVec2::splat(self.side - 1));
        let hi = ((p + impulse.radius) / self.spacing)
            .ceil()
            .as_uvec2()
            .min(UVec2::splat(self.side));
        if self.start == self.end {
            self.start = lo.to_array();
            self.end = hi.max(lo + 1).to_array();
        } else {
            self.start = lo.min(self.start.into()).to_array();
            self.end = hi.max(self.end.into()).to_array();
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct State {
    pub source: usize,
    pub surface: usize,
    pub optical_revision: u64,
    pub seconds: f64,
    pub area: Step,
    // After promoting a reset, the old committed pair still holds waves.
    pub retired: bool,
}

#[derive(Default)]
pub(crate) struct Trial {
    pub state: State,
    pub consumed: usize,
    pub reset: bool,
    shore_written: bool,
}

mod shore;
#[cfg(test)]
pub(crate) use shore::SHORE_SIDE;
pub(crate) use shore::Shore;

pub(crate) struct Field {
    pub shore: Option<Shore>,
    pub ids: [Id; 2],
    pub states: [wgpu::Buffer; 3],
    pub surfaces: [wgpu::Buffer; 2],
    pub uniforms: wgpu::Buffer,
    pub mask: wgpu::Buffer,
    pub groups: Option<(wgpu::BindGroupLayout, Vec<wgpu::BindGroup>)>,
    pub current: State,
    pub trial: Option<Trial>,
    pub pending: Vec<Step>,
    pub(crate) extent: f32,
    remainder: f64,
    deferred: Vec<WaterImpulse>,
    pub reset: bool,
    pub foam: bool,
    pub scratch_dirty: bool,
}

impl Field {
    fn next(&self) -> Step {
        let mut step = self.current.area;
        if let Some(last) = self.pending.last() {
            step.start = last.start;
            step.end = last.end;
        } else if self.reset {
            step.start = [0; 2];
            step.end = [0; 2];
        }
        step.foam = self.foam.into();
        step
    }

    /// Snapshot just this prefix. A step queued after submission belongs
    /// to the next attempt even when finish_frame has not been called yet.
    pub fn prepare(&mut self) -> Option<Step> {
        let mut state = self.current;
        state.area = self.next();
        if self.reset {
            state.seconds = 0.;
            state.source = self.destination(self.current.source);
        }
        for s in &self.pending {
            state.seconds += f64::from(s.dt);
        }
        let publish = state.area.start != state.area.end
            && (!self.pending.is_empty() || self.current.area.foam != state.area.foam);
        if publish || self.reset {
            state.retired = self.reset;
            state.surface ^= 1;
            // Foam alone republishes the same heights and slopes on the
            // other buffer. Only a wave step or reset changes projection.
            if self.reset || !self.pending.is_empty() {
                state.optical_revision = state.optical_revision.wrapping_add(1);
            }
        }
        self.trial = Some(Trial {
            state,
            consumed: self.pending.len(),
            reset: self.reset,
            shore_written: self.shore.as_ref().is_some_and(|s| s.dirty),
        });
        publish.then(|| {
            let mut surface = state.area;
            surface.grow();
            surface
        })
    }

    pub fn destination(&self, source: usize) -> usize {
        // Alternate the two scratch states, never overwrite the committed one.
        if source == (self.current.source + 1) % 3 {
            (self.current.source + 2) % 3
        } else {
            (self.current.source + 1) % 3
        }
    }

    pub(super) fn finish(&mut self) {
        if let Some(trial) = self.trial.take() {
            if trial.shore_written
                && let Some(s) = &mut self.shore
            {
                s.dirty = false;
            }
            self.current = trial.state;
            self.pending.drain(..trial.consumed);
            self.scratch_dirty = false;
            if trial.reset {
                self.reset = false;
            }
        }
    }
}

impl Scene {
    /// Add a persistent shader storage input. Obstacles are empty or
    /// resolution² booleans, X fastest, true for a closed cell. Remove
    /// with [Self::remove_shader_resource] after detaching its users.
    pub fn add_water_field(
        &mut self,
        field: WaterField,
        obstacles: &[bool],
    ) -> Result<Id, SceneError> {
        let device = self.materials.device();
        let side = field.resolution;
        let cells = u64::from(side).pow(2);
        let limits = device.limits();
        if side < 2
            || cells
                > limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size)
                    / 16
            || side.div_ceil(8) > limits.max_compute_workgroups_per_dimension
            || !shore::valid(device, side, obstacles)
            || ![field.extent, field.depth, field.displacement_bound]
                .into_iter()
                .all(|v| v.is_finite() && v > 0.)
        {
            return Err(SceneError::InvalidShaderResource(
                "invalid water dimensions, bound or obstacle count",
            ));
        }
        let spacing = field.extent / side as f32;
        let mut area = Step {
            side,
            spacing,
            depth: field.depth,
            gravity: 9.81,
            bound: field.displacement_bound,
            masked: (!obstacles.is_empty()).into(),
            foam: field.foam.into(),
            ..Default::default()
        };
        // Half a cell of wave travel is strictly inside the square-grid
        // Courant limit (1/sqrt(2)). Cap coarse grids at 10 ms so inputs
        // stay responsive even in shallow basins. Never vary dt between ticks.
        let limit = 0.5 * spacing / (area.gravity * area.depth).sqrt();
        if !limit.is_normal() {
            return Err(SceneError::InvalidShaderResource(
                "water step outside floating point range",
            ));
        }
        area.dt = limit.min(0.01);
        area.decay = (-area.dt).exp();
        let make = |label, size, usage| {
            counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                },
            )
        };
        let storage = Usage::STORAGE | Usage::COPY_DST;
        let states = std::array::from_fn(|_| make("water state", cells * 16, storage));
        let surfaces =
            std::array::from_fn(|_| make("water surface", cells * 16, storage | Usage::COPY_SRC));
        let uniforms = make(
            "water steps",
            ((MAX_STEPS + 1) * size_of::<Step>()) as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let bits = shore::pack(obstacles);
        let mask = shore::mask_buffer(device, &bits);
        let shore = if obstacles.is_empty() {
            None
        } else {
            Some(Shore::new(self, side, bits)?)
        };
        let [a, b] = surfaces
            .each_ref()
            .map(|s| self.add_shader_resource(ShaderResource::Buffer(s.clone())));
        let ids = [a?, b?];
        self.water.push(Field {
            ids,
            states,
            surfaces,
            mask,
            shore,
            uniforms,
            groups: None,
            current: State {
                area,
                ..Default::default()
            },
            trial: None,
            pending: Vec::new(),
            extent: field.extent,
            remainder: 0.,
            deferred: Vec::with_capacity(MAX_IMPULSES),
            reset: false,
            foam: field.foam,
            scratch_dirty: false,
        });
        Ok(ids[0])
    }

    fn water_field(&mut self, id: Id) -> Result<&mut Field, SceneError> {
        self.water
            .iter_mut()
            .find(|f| f.ids[0] == id)
            .ok_or(SceneError::UnknownShaderResource)
    }

    /// Queue elapsed time and return accepted seconds, dropping time beyond
    /// eight fixed ticks per call. Fractional time carries to the next call.
    /// Up to 12 impulses can wait for the next tick, and up to 64 whole
    /// ticks can wait for frame finish. Omit calls to pause.
    pub fn advance_water(
        &mut self,
        id: Id,
        seconds: f32,
        impulses: &[WaterImpulse],
    ) -> Result<f32, SceneError> {
        let f = self.water_field(id)?;
        let mut step = f.next();
        if !seconds.is_finite()
            || seconds <= 0.
            || f.deferred.len() + impulses.len() > MAX_IMPULSES
            || impulses.iter().any(|i| {
                !i.height.is_finite()
                    || !i.radius.is_finite()
                    || i.radius <= 0.
                    || i.center.iter().any(|v| !(0.0..=f.extent).contains(v))
            })
        {
            return Err(SceneError::InvalidShaderResource(
                "invalid water step or impulses",
            ));
        }
        let accepted = seconds.min(8. * step.dt);
        let elapsed = f.remainder + f64::from(accepted);
        let dt = f64::from(step.dt);
        let count = (elapsed / dt) as usize;
        if count + f.pending.len() > MAX_STEPS {
            return Err(SceneError::InvalidShaderResource(
                "finish a frame before queuing more water steps",
            ));
        }
        f.remainder = elapsed - count as f64 * dt;
        if count == 0 {
            f.deferred.extend_from_slice(impulses);
            return Ok(accepted);
        }
        f.pending.reserve(count + 1);
        for impulse in f.deferred.drain(..).chain(impulses.iter().copied()) {
            step.include(impulse);
            step.impulses[step.count as usize] = impulse;
            step.count += 1;
        }
        for _ in 0..count {
            step.grow();
            f.pending.push(step);
            step.count = 0;
        }
        Ok(accepted)
    }

    /// Change the published foam channel without restarting the waves.
    pub fn set_water_foam(&mut self, id: Id, enabled: bool) -> Result<(), SceneError> {
        self.water_field(id)?.foam = enabled;
        Ok(())
    }

    /// Discard pending steps and restart flat at time zero next Prepare.
    pub fn reset_water(&mut self, id: Id) -> Result<(), SceneError> {
        let f = self.water_field(id)?;
        f.pending.clear();
        f.remainder = 0.;
        f.deferred.clear();
        f.reset = true;
        if let Some(t) = &mut f.trial {
            t.consumed = 0;
            t.reset = false;
        }
        Ok(())
    }

    /// After finish_frame, encode one batch of nearest-cell samples of
    /// that finished surface, in request order. Submit before rendering
    /// again. Supply an unmapped MAP_READ | COPY_DST buffer with 16 bytes
    /// per point. Reuse it after the callback, which runs on GPU progress
    /// (poll on native, yield to the browser) and receives simulation seconds.
    pub fn sample_water(
        &self,
        id: Id,
        points: &[[f32; 2]],
        encoder: &mut wgpu::CommandEncoder,
        readback: &wgpu::Buffer,
        ready: impl FnOnce(f64, Result<&[WaterSample], wgpu::BufferAsyncError>)
        + wgpu::WasmNotSend
        + 'static,
    ) -> Result<(), SceneError> {
        let f = self
            .water
            .iter()
            .find(|f| f.ids[0] == id)
            .ok_or(SceneError::UnknownShaderResource)?;
        let step = &f.current.area;
        let bytes = points.len() as u64 * 16;
        if bytes == 0
            || readback.size() < bytes
            || !readback.usage().contains(Usage::COPY_DST | Usage::MAP_READ)
            || points
                .iter()
                .flatten()
                .any(|p| !(0.0..=f.extent).contains(p))
        {
            return Err(SceneError::InvalidShaderResource(
                "invalid water sample points or readback buffer",
            ));
        }
        for (i, &p) in points.iter().enumerate() {
            let cell = (Vec2::from(p) / step.spacing)
                .as_uvec2()
                .min(UVec2::splat(step.side - 1));
            encoder.copy_buffer_to_buffer(
                &f.surfaces[f.current.surface],
                u64::from(cell.y * step.side + cell.x) * 16,
                readback,
                i as u64 * 16,
                16,
            );
        }
        let buffer = readback.clone();
        let seconds = f.current.seconds;
        encoder.map_buffer_on_submit(readback, wgpu::MapMode::Read, ..bytes, move |result| {
            match result {
                Ok(()) => {
                    let data = buffer
                        .get_mapped_range(..bytes)
                        .expect("mapped water samples");
                    ready(seconds, Ok(bytemuck::cast_slice(&data)));
                    drop(data);
                    buffer.unmap();
                }
                Err(error) => {
                    buffer.unmap();
                    ready(seconds, Err(error));
                }
            }
        });
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn authored_endpoint_accepts_both_disturbance_and_probe() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let id = scene
        .add_water_field(
            WaterField {
                resolution: 11,
                extent: 13.,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    let center = [13., 13.];
    scene
        .advance_water(
            id,
            0.01,
            &[WaterImpulse {
                center,
                radius: 2.,
                height: 0.1,
            }],
        )
        .unwrap();
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    scene
        .sample_water(id, &[center], &mut encoder, &read, |_, _| {})
        .unwrap();
}
