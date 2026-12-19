//! Slot uploads and view-independent corner bounds.
use super::{Anchors, Batch, RECORD, Slot, Sprite, SpriteBatch, SpriteSizing, Vec3};
use crate::asset::Sampler;
use crate::shading::sprite::{SpriteBatchUniform, SpriteRecord, SpriteVelocity, group};
use crate::sprite::SpriteFacing;
use std::collections::HashMap;

fn reach(look: &SpriteBatch, sprite: &Sprite) -> f32 {
    let mut size = sprite.size;
    if let SpriteFacing::Velocity { stretch_seconds } = look.facing {
        size.y += sprite.velocity.length() * stretch_seconds;
    }
    let corner = ((sprite.pivot - 0.5).abs() + 0.5) * size;
    corner.x.hypot(corner.y)
}

pub(super) fn fits(look: &SpriteBatch, sprite: &Sprite) -> bool {
    let radius = reach(look, sprite);
    radius.is_finite() && (sprite.position.abs() + radius).is_finite()
}

impl Slot {
    /// Capacity tracks the record buffer. Keep the stream in the slot so
    /// submitted and rendered groups retain exactly their own velocities.
    pub(super) fn velocities(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scratch: &mut Vec<SpriteVelocity>,
    ) {
        let Some(records) = &self.records else { return };
        let size = records.size() / RECORD * size_of::<SpriteVelocity>() as u64;
        if self.velocities.as_ref().is_none_or(|b| b.size() < size) {
            self.velocities = Some(crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("sprite velocities"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ));
        }
        if !self.sprites.is_empty() {
            scratch.clear();
            scratch.extend(self.sprites.iter().map(|sprite| SpriteVelocity {
                velocity: sprite.velocity.to_array(),
                padding: 0.,
            }));
            crate::counters::write_buffer(
                queue,
                self.velocities.as_ref().unwrap(),
                0,
                bytemuck::cast_slice(scratch),
            );
        }
    }
}

/// The world box every corner of `sprites` lies in for any view, for a
/// batch sized in metres: each sprite's position grown by the farthest its
/// pivot lets a corner reach, whichever way it faces.
pub(super) fn bounds(look: &SpriteBatch, sprites: &[Sprite]) -> Option<[Vec3; 2]> {
    if look.sizing != SpriteSizing::World || sprites.is_empty() {
        return None;
    }
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    for sprite in sprites {
        let reach = Vec3::splat(reach(look, sprite));
        min = min.min(sprite.position - reach);
        max = max.max(sprite.position + reach);
    }
    Some([min, max])
}

/// Where `sprites` stand, for a batch kept its size on screen
/// (`Anchors`): each sprite's reach is `bounds`'s, at one metre of view
/// depth.
pub(super) fn anchors(look: &SpriteBatch, sprites: &[Sprite]) -> Option<Anchors> {
    if look.sizing != SpriteSizing::Fixed || sprites.is_empty() {
        return None;
    }
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    let mut sum = Vec3::ZERO;
    let mut radius = 0f32;
    for sprite in sprites {
        min = min.min(sprite.position);
        max = max.max(sprite.position);
        sum += sprite.position;
        radius = radius.max(reach(look, sprite));
    }
    Some(Anchors {
        bounds: [min, max],
        centre: sum / sprites.len() as f32,
        reach: radius,
    })
}

/// Device caches and reusable staging memory for sprite uploads.
#[derive(Default)]
pub(super) struct Uploads {
    layouts: [Option<wgpu::BindGroupLayout>; 2],
    samplers: HashMap<Sampler, wgpu::Sampler>,
    records: Vec<SpriteRecord>,
    velocities: Vec<SpriteVelocity>,
}

impl Uploads {
    pub(super) fn write_records(
        &mut self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        sprites: &[Sprite],
    ) {
        if sprites.is_empty() {
            return;
        }
        self.records.clear();
        self.records.extend(sprites.iter().map(SpriteRecord::new));
        crate::counters::write_buffer(queue, buffer, 0, bytemuck::cast_slice(&self.records));
    }

    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &mut Batch,
        image: &wgpu::TextureView,
    ) {
        let slot = &mut batch.slots[batch.current];
        slot.bounds = bounds(&batch.look, &slot.sprites);
        slot.anchors = anchors(&batch.look, &slot.sprites);
        if slot.sprites.is_empty() {
            return;
        }
        let uniform = batch
            .uniform
            .get_or_insert_with(|| uniform(device, &batch.look));
        let held = slot.records.as_ref().map_or(0, wgpu::Buffer::size);
        let bytes = slot.sprites.len() as u64 * RECORD;
        if bytes > held {
            let limits = device.limits();
            let limit = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            slot.records = Some(crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("sprite records"),
                    size: bytes.max(held.saturating_mul(2)).min(limit),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ));
        }
        self.write_records(queue, slot.records.as_ref().unwrap(), &slot.sprites);
        if batch.look.velocity_facing() {
            slot.velocities(device, queue, &mut self.velocities);
        }
        if bytes > held {
            self.regroup(device, slot, &batch.look, uniform, image);
        }
    }

    pub(super) fn restyle(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &mut Batch,
        old: SpriteBatch,
        image: &wgpu::TextureView,
    ) {
        let look = &batch.look;
        let detached = batch.uniform.is_none();
        let stream_changed = old.velocity_facing() != look.velocity_facing();
        let regroup =
            detached || stream_changed || old.image != look.image || old.sampler != look.sampler;
        if let Some(uniform) = &batch.uniform {
            crate::counters::write_buffer(
                queue,
                uniform,
                0,
                bytemuck::bytes_of(&SpriteBatchUniform::new(look)),
            );
        }
        for slot in &mut batch.slots {
            if slot.records.is_none() {
                continue;
            }
            slot.bounds = bounds(look, &slot.sprites);
            slot.anchors = anchors(look, &slot.sprites);
            if stream_changed {
                if look.velocity_facing() {
                    slot.velocities(device, queue, &mut self.velocities);
                } else {
                    slot.velocities = None;
                }
            }
            if regroup {
                let uniform = batch.uniform.get_or_insert_with(|| uniform(device, look));
                self.regroup(device, slot, look, uniform, image);
            }
        }
        // A drawn current slot gave all its buffers to its footprint.
        if batch.slots[batch.current].records.is_none() {
            self.upload(device, queue, batch, image);
        }
    }

    fn regroup(
        &mut self,
        device: &wgpu::Device,
        slot: &mut Slot,
        look: &SpriteBatch,
        uniform: &wgpu::Buffer,
        image: &wgpu::TextureView,
    ) {
        let records = slot.records.as_ref().expect("binding uploaded sprites");
        let velocities = slot.velocities.as_ref();
        let layout = self.layouts[usize::from(velocities.is_some())].get_or_insert_with(|| {
            crate::shading::sprite::batch_layout(device, velocities.is_some())
        });
        let sampler = self.samplers.entry(look.sampler).or_insert_with(|| {
            device.create_sampler(&crate::shading::samplers::descriptor(&look.sampler, 1))
        });
        slot.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sprite batch"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: group::BATCH,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: group::RECORDS,
                    resource: records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: group::IMAGE,
                    resource: wgpu::BindingResource::TextureView(image),
                },
                wgpu::BindGroupEntry {
                    binding: group::SAMPLER,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: group::VELOCITY,
                    resource: velocities.unwrap_or(records).as_entire_binding(),
                },
            ][..4 + usize::from(velocities.is_some())],
        }));
    }
}

fn uniform(device: &wgpu::Device, look: &SpriteBatch) -> wgpu::Buffer {
    crate::counters::buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("sprite batch"),
            contents: bytemuck::bytes_of(&SpriteBatchUniform::new(look)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        },
    )
}
