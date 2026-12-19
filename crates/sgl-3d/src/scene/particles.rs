//! Scene-owned particle state. Only finish promotes the candidate, even if
//! the abandoned encoder was submitted. No view or program retains a pool.
use super::{Scene, SceneError, buffer};
use crate::shading::particles::{Burst, LANES, Layouts, Params, ParticleAppearance, state_bytes};
use crate::{
    ParticleBlend, ParticleBurst, ParticlePool, ParticlePoolId, ShaderResourceId, SpriteImageId,
};
use glam::Vec3;
use wgpu::{BindGroupEntry as Entry, BufferUsages as Usage};

pub(crate) struct Pool {
    capacity: u32,
    pub field: Option<ShaderResourceId>,
    pub image: Option<SpriteImageId>,
    pub blend: ParticleBlend,
    appearance: Option<ParticleAppearance>,
    bursts: Vec<Burst>,
    gpu: Option<Gpu>,
    params: Params,
    dirty: bool,
    /// Random sequence advance, including overflow, modulo 2^32.
    requested: u32,
    committed: usize,
    pending: bool,
    advancing: bool,
    /// Youngest live particle age in the committed / advancing state,
    /// accumulated in `f32` identically to WGSL (`age + dt < lifetime`).
    /// `None` guarantees every particle has expired on the GPU so culling,
    /// indirect draw, and idle steps can stop without diverging on fractional
    /// timesteps (D-229).
    committed_youngest: Option<f32>,
    rendered_youngest: Option<f32>,
}

pub(crate) struct Gpu {
    pub layouts: Layouts,
    uniform: wgpu::Buffer,
    bursts: wgpu::Buffer,
    states: [State; 2],
    pub draw_args: wgpu::Buffer,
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
    /// Add an empty pool. Simulation storage is allocated on first emission.
    pub fn add_particle_pool(&mut self, p: ParticlePool) -> Result<ParticlePoolId, SceneError> {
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
        let mut max_size = p.size * p.size_scale[0].max(p.size_scale[1]) * (1. + p.size_jitter);
        if p.image.is_some() && ParticleAppearance::rotates(&p) {
            // Bound the projected sides of the square at every angle.
            max_size *= std::f32::consts::SQRT_2;
        }
        let excursion = p.rotation.abs()
            + p.rotation_jitter
            + (p.angular_velocity.abs() + p.angular_velocity_jitter) * p.lifetime;
        if !excursion.is_finite()
            || p.rotation_jitter < 0.
            || p.angular_velocity_jitter < 0.
            || p.color_end
                .is_some_and(|rgb| rgb.iter().any(|&v| !v.is_finite() || v < 0.))
            || !min.is_finite()
            || !max_size.is_finite()
            || !p.size_scale.iter().all(|x| x.is_finite() && *x >= 0.)
            || ![p.fade_in, p.fade_out, p.size_jitter, p.brightness_jitter]
                .iter()
                .all(|x| (0.0..=1.).contains(x))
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
        let image = p.image.map(|id| self.sprites.image(id)).transpose()?;
        if let Some(a) = p.atlas {
            let texture = image.ok_or(SceneError::InvalidParticle)?.texture();
            if a.columns == 0
                || a.rows == 0
                || a.columns.checked_mul(a.rows).is_none()
                || a.columns > texture.width()
                || a.rows > texture.height()
            {
                return Err(SceneError::InvalidParticle);
            }
        }
        p.velocity_field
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
            size_scale: p.size_scale,
            fade_in: p.fade_in,
            fade_out: p.fade_out,
            size_jitter: p.size_jitter,
            brightness_jitter: p.brightness_jitter,
            max_size,
            dt: 0.,
            count: 0,
            seed: p.seed,
            soft_distance: p.soft_distance,
            burst_count: 0,
        };
        Ok(self.particles.insert(Pool {
            capacity: p.capacity,
            field: p.velocity_field,
            image: p.image,
            blend: p.blend,
            appearance: ParticleAppearance::new(&p),
            params,
            bursts: Vec::new(),
            gpu: None,
            dirty: false,
            requested: 0,
            committed: 0,
            pending: false,
            advancing: false,
            committed_youngest: None,
            rendered_youngest: None,
        }))
    }

    /// Release the pool, its queued step and its references to scene images and fields.
    pub fn remove_particle_pool(&mut self, id: ParticlePoolId) -> Result<(), SceneError> {
        self.particles
            .remove(id)
            .ok_or(SceneError::MissingParticlePool)?;
        if self.particles.is_empty() {
            self.particles = Default::default();
        }
        Ok(())
    }

    /// Request one nonnegative interval. Bursts in slice order fill the slots
    /// free at its start. An empty slice only advances existing particles.
    /// Omit the call to pause. A zero
    /// interval may still spawn. Finish the frame before requesting another
    /// step. Retry an abandoned frame without reissuing its request.
    pub fn step_particle_pool(
        &mut self,
        id: ParticlePoolId,
        seconds: f32,
        bursts: &[ParticleBurst],
    ) -> Result<(), SceneError> {
        let pool = self
            .particles
            .get_mut(id)
            .ok_or(SceneError::MissingParticlePool)?;
        if pool.pending {
            return Err(SceneError::ParticleStepPending);
        }
        if !seconds.is_finite() || seconds < 0. {
            return Err(SceneError::InvalidParticle);
        }
        let params = &mut pool.params;
        pool.bursts.clear();
        let mut count = 0;
        let mut requested = 0u32;
        for b in bursts.iter().filter(|b| b.count > 0) {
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
            requested = requested.wrapping_add(b.count);
            if count < pool.capacity {
                count = count.saturating_add(b.count).min(pool.capacity);
                pool.bursts.push(Burst {
                    position: relative.to_array(),
                    velocity: b.velocity.to_array(),
                    spread: b.spread,
                    end: count,
                });
            }
        }
        if count == 0 && (seconds == 0. || pool.committed_youngest.is_none()) {
            return Ok(());
        }
        let start = if count > 0 {
            0.0_f32
        } else {
            pool.committed_youngest.unwrap()
        };
        let next_age = start + seconds;
        pool.rendered_youngest = (next_age < params.lifetime).then_some(next_age);
        if pool.rendered_youngest.is_some() && pool.gpu.is_none() {
            let field = pool.field.map(|id| self.fields.velocity(id)).transpose()?;
            let image = pool.image.map(|id| self.sprites.image(id)).transpose()?;
            pool.gpu = Some(Gpu::new(
                self.materials.device(),
                pool.capacity,
                params,
                field,
                image,
                pool.appearance.as_ref(),
            ));
        }
        params.dt = seconds;
        params.burst_count = pool.bursts.len() as u32;
        params.count = count;
        pool.requested = requested;
        pool.pending = true;
        pool.dirty = true;
        Ok(())
    }
}

impl Gpu {
    fn new(
        device: &wgpu::Device,
        capacity: u32,
        params: &Params,
        field: Option<&wgpu::TextureView>,
        image: Option<&wgpu::TextureView>,
        appearance: Option<&ParticleAppearance>,
    ) -> Self {
        let bytes = state_bytes(capacity);
        let uniform = buffer(
            device,
            "particle parameters",
            bytemuck::bytes_of(params),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let layouts = Layouts::new(
            device,
            field.is_some(),
            image.is_some(),
            appearance.is_some(),
        );
        let appearance = appearance.map(|a| {
            buffer(
                device,
                "particle appearance",
                bytemuck::bytes_of(a),
                Usage::UNIFORM,
            )
        });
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
        // Each retained burst accounts for at least one admission candidate.
        let bursts = storage(
            "particle bursts",
            u64::from(capacity) * size_of::<Burst>() as u64,
        );
        let sampler = image.map(|_| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            })
        });
        let visible = storage("visible particles", u64::from(capacity) * 4);
        let draw_args = indirect("draw particles", &[6, 0, 0, 0]);
        let states = std::array::from_fn(|i| {
            let dispatch = indirect("dispatch particles", &[0, 1, 1]);
            let group = |label,
                         layout: &wgpu::BindGroupLayout,
                         buffers: &[&wgpu::Buffer],
                         texture: Option<&wgpu::TextureView>,
                         sampler: Option<&wgpu::Sampler>,
                         appearance: Option<&wgpu::Buffer>| {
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
                        binding: buffers.len() as u32,
                        resource: wgpu::BindingResource::TextureView(t),
                    });
                }
                if let Some(sampler) = sampler {
                    entries.push(Entry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    });
                }
                if let Some(a) = appearance {
                    entries.push(Entry {
                        binding: 5,
                        resource: a.as_entire_binding(),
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
                    &[&uniform, &live[1 - i], &live[i], &dispatch, &bursts],
                    field,
                    None,
                    None,
                ),
                cull: group(
                    "particle culling",
                    &layouts.cull,
                    &[&uniform, &live[i], &visible, &draw_args],
                    None,
                    None,
                    None,
                ),
                draw: group(
                    "particle draw",
                    &layouts.draw,
                    &[&uniform, &live[i], &visible],
                    image,
                    sampler.as_ref(),
                    appearance.as_ref(),
                ),
                live: live[i].clone(),
                dispatch,
            }
        });
        Self {
            layouts,
            uniform,
            bursts,
            states,
            draw_args,
        }
    }
}

impl Pool {
    pub fn appearance(&self) -> Option<&ParticleAppearance> {
        self.appearance.as_ref()
    }

    pub fn gpu(&self) -> &Gpu {
        self.gpu.as_ref().expect("active particle pool")
    }

    pub fn current(&self) -> &State {
        &self.gpu().states[self.committed]
    }
    pub fn rendered(&self) -> &State {
        &self.gpu().states[self.committed ^ usize::from(self.advancing)]
    }
    pub fn step(&self) -> Option<u32> {
        (self.advancing && self.rendered_youngest.is_some()).then_some(self.params.count)
    }

    pub fn bounds(&self) -> Option<[Vec3; 2]> {
        let youngest = if self.advancing {
            self.rendered_youngest
        } else {
            self.committed_youngest
        };
        youngest?;
        let min = Vec3::from(self.params.origin);
        let max = min + Vec3::from(self.params.extent);
        // A full side encloses the diagonal radius in every camera orientation.
        Some([min - self.params.max_size, max + self.params.max_size])
    }
    pub(super) fn begin(&mut self, queue: &wgpu::Queue) {
        self.advancing = self.pending;
        if self.dirty && self.bounds().is_some() {
            if self.pending && !self.bursts.is_empty() {
                crate::counters::write_buffer(
                    queue,
                    &self.gpu().bursts,
                    0,
                    bytemuck::cast_slice(&self.bursts),
                );
            }
            crate::counters::write_buffer(
                queue,
                &self.gpu().uniform,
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
            self.committed_youngest = self.rendered_youngest;
            self.params.seed = self.params.seed.wrapping_add(self.requested);
            if self.committed_youngest.is_none() {
                self.gpu = None;
                self.dirty = false;
            }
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
