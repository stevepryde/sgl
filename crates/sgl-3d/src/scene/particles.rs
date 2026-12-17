//! Scene-owned particle state. Only finish promotes the candidate, even if
//! the abandoned encoder was submitted. No view or program retains a pool.
use super::{Scene, SceneError, buffer};
use crate::shading::particles::{LANES, Layouts, Params, state_bytes};
use crate::{ParticleBurst, ParticlePool, ShaderResourceId};
use glam::Vec3;
use wgpu::{BindGroupEntry as Entry, BufferUsages as Usage};

pub(crate) struct Pool {
    capacity: u32,
    pub field: Option<ShaderResourceId>,
    pub layouts: Layouts,
    uniform: wgpu::Buffer,
    params: Params,
    dirty: bool,
    states: [State; 2],
    pub draw_args: wgpu::Buffer,
    committed: usize,
    pending: bool,
    advancing: bool,
    /// Conservative upper bound (seconds) on remaining particle lifetime
    /// in the committed / advancing state; zero guarantees every particle
    /// has expired so culling, indirect draw, and idle steps can stop.
    committed_remaining: f64,
    rendered_remaining: f64,
}

pub(crate) struct State {
    pub live: wgpu::Buffer,
    pub dispatch: wgpu::Buffer,
    /// Reads the other state, writes this one.
    pub simulation: wgpu::BindGroup,
    pub cull: wgpu::BindGroup,
    pub draw: wgpu::BindGroup,
}

impl Scene {
    /// Install a new empty pool, or remove it and discard its pending step.
    /// A rejected change leaves the existing pool intact.
    pub fn set_particle_pool(&mut self, pool: Option<ParticlePool>) -> Result<(), SceneError> {
        let Some(p) = pool else {
            self.particles = None;
            return Ok(());
        };
        let device = self.materials.device();
        let limits = device.limits();
        let bytes = state_bytes(p.capacity);
        if p.capacity == 0
            || bytes
                > limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size)
            || p.capacity.div_ceil(LANES) > limits.max_compute_workgroups_per_dimension
        {
            return Err(SceneError::ParticleCapacity);
        }
        let [min, max] = p.bounds;
        let extent = max - min;
        if !min.is_finite()
            || !extent.is_finite()
            || extent.min_element() <= 0.
            || !p.gravity.is_finite()
            || !p.lifetime.is_finite()
            || p.lifetime <= 0.
            || !p.size.is_finite()
            || p.size <= 0.
            || !p.drag.is_finite()
            || p.drag < 0.
            || !p.soft_distance.is_finite()
            || p.soft_distance < 0.
            || !p.color.iter().all(|x| x.is_finite() && *x >= 0.)
            || p.color[3] > 1.
        {
            return Err(SceneError::InvalidParticle);
        }
        let field = p
            .velocity_field
            .map(|id| self.fields.velocity(id))
            .transpose()?;
        let params = Params {
            origin: min.to_array(),
            size: p.size,
            extent: extent.to_array(),
            lifetime: p.lifetime,
            gravity: p.gravity.to_array(),
            drag: p.drag,
            color: p.color,
            position: [0.; 3],
            spread: 0.,
            velocity: [0.; 3],
            dt: 0.,
            count: 0,
            seed: p.seed,
            soft_distance: p.soft_distance,
            padding: 0,
        };
        let uniform = buffer(
            device,
            "particle parameters",
            bytemuck::bytes_of(&params),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let layouts = Layouts::new(device, field.is_some());
        let storage = |label, size| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
                    mapped_at_creation: false,
                },
            )
        };
        let indirect = |label, words: &[u32]| {
            buffer(
                device,
                label,
                bytemuck::cast_slice(words),
                Usage::STORAGE | Usage::INDIRECT | Usage::COPY_DST | Usage::COPY_SRC,
            )
        };
        let live = [
            storage("live particles", bytes),
            storage("live particles", bytes),
        ];
        let visible = storage("visible particles", u64::from(p.capacity) * 4);
        let draw_args = indirect("draw particles", &[6, 0, 0, 0]);
        let states = std::array::from_fn(|i| {
            let dispatch = indirect("dispatch particles", &[0, 1, 1]);
            let group = |label,
                         layout: &wgpu::BindGroupLayout,
                         buffers: &[&wgpu::Buffer],
                         texture: Option<&wgpu::TextureView>| {
                let mut entries: Vec<_> = buffers
                    .iter()
                    .enumerate()
                    .map(|(binding, b)| Entry {
                        binding: binding as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect();
                if let Some(t) = texture {
                    entries.push(Entry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(t),
                    });
                }
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &entries,
                })
            };
            State {
                simulation: group(
                    "particle simulation",
                    &layouts.simulation,
                    &[&uniform, &live[1 - i], &live[i], &dispatch],
                    field,
                ),
                cull: group(
                    "particle culling",
                    &layouts.cull,
                    &[&uniform, &live[i], &visible, &draw_args],
                    None,
                ),
                draw: group(
                    "particle draw",
                    &layouts.draw,
                    &[&uniform, &live[i], &visible],
                    None,
                ),
                live: live[i].clone(),
                dispatch,
            }
        });
        self.particles = Some(Box::new(Pool {
            capacity: p.capacity,
            field: p.velocity_field,
            layouts,
            uniform,
            params,
            dirty: false,
            states,
            draw_args,
            committed: 0,
            pending: false,
            advancing: false,
            committed_remaining: 0.0,
            rendered_remaining: 0.0,
        }));
        Ok(())
    }

    /// Request one nonnegative interval. Omit the call to pause. A zero
    /// interval may still spawn. Finish the frame before requesting another
    /// step. Retry an abandoned frame without reissuing its request.
    pub fn step_particles(
        &mut self,
        seconds: f32,
        burst: Option<ParticleBurst>,
    ) -> Result<(), SceneError> {
        let pool = self
            .particles
            .as_mut()
            .ok_or(SceneError::MissingParticlePool)?;
        if pool.pending {
            return Err(SceneError::ParticleStepPending);
        }
        if !seconds.is_finite() || seconds < 0. {
            return Err(SceneError::InvalidParticle);
        }
        let params = &mut pool.params;
        let burst = burst.filter(|b| b.count > 0);
        if let Some(b) = burst {
            let relative = b.position - Vec3::from(params.origin);
            if !relative.is_finite()
                || relative.min_element() < 0.
                || relative.cmpgt(Vec3::from(params.extent)).any()
                || !b.velocity.is_finite()
                || !b.spread.is_finite()
                || b.spread < 0.
            {
                return Err(SceneError::InvalidParticle);
            }
            params.position = relative.to_array();
            params.velocity = b.velocity.to_array();
            params.spread = b.spread;
        } else if seconds == 0. || pool.committed_remaining <= 0.0 {
            return Ok(());
        }
        let dt = f64::from(seconds);
        let prev = (pool.committed_remaining - dt).max(0.0);
        // Add 10 µs margin so f32 age accumulation on the GPU can never outlive
        // the conservative CPU expiry bound due to sub-ULP rounding.
        let spawned = if burst.is_some() {
            (f64::from(params.lifetime) + 1e-5 - dt).max(0.0)
        } else {
            0.0
        };
        pool.rendered_remaining = prev.max(spawned);
        params.dt = seconds;
        params.count = burst.map_or(0, |b| b.count);
        pool.pending = true;
        pool.dirty = true;
        Ok(())
    }
}

impl Pool {
    pub fn current(&self) -> &State {
        &self.states[self.committed]
    }
    pub fn rendered(&self) -> &State {
        &self.states[self.committed ^ usize::from(self.advancing)]
    }
    pub fn step(&self) -> Option<u32> {
        self.advancing
            .then_some(self.params.count.min(self.capacity))
    }

    pub fn bounds(&self) -> Option<[Vec3; 2]> {
        let remaining = if self.advancing {
            self.rendered_remaining
        } else {
            self.committed_remaining
        };
        if remaining <= 0.0 {
            return None;
        }
        let min = Vec3::from(self.params.origin);
        let max = min + Vec3::from(self.params.extent);
        // A full side encloses the diagonal radius in every camera orientation.
        Some([min - self.params.size, max + self.params.size])
    }
    pub(super) fn begin(&mut self, queue: &wgpu::Queue) {
        self.advancing = self.pending;
        if self.dirty {
            crate::counters::write_buffer(
                queue,
                &self.uniform,
                0,
                bytemuck::bytes_of(&self.params),
            );
            self.dirty = false;
        }
    }
    pub(super) fn finish(&mut self) {
        if self.advancing {
            self.committed ^= 1;
            self.advancing = false;
            self.pending = false;
            self.committed_remaining = self.rendered_remaining;
            self.params.seed = self.params.seed.wrapping_add(self.params.count);
        }
    }
    pub(super) fn moves_finitely(&self, to: Vec3) -> bool {
        let min = Vec3::from(self.params.origin) - to;
        min.is_finite() && (min + Vec3::from(self.params.extent)).is_finite()
    }
    pub(super) fn move_origin(&mut self, to: Vec3) {
        self.params.origin = (Vec3::from(self.params.origin) - to).to_array();
        self.dirty = true;
    }
}
