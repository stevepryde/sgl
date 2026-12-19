//! Sprites: the images sprite batches show, each uploaded once as sRGB
//! colour with its mips, and the batches, each its look, its sprites as the
//! game gave them and, once it has sprites, its GPU records and group, with
//! the `Scene` operations that add, change and remove them. A scene without
//! sprites holds no layout, buffer or texture for them, and a batch without
//! sprites holds no buffer.
mod upload;
use super::slots::Slots;
use super::{Scene, SceneError};
use crate::asset::Image;
use crate::content::identity::{SpriteBatchId, SpriteImageId};
use crate::content::sprite::{
    Sprite, SpriteBatch, SpriteBlend, SpriteSizing, batch_valid, sprite_valid,
};
use crate::shading::sprite::SpriteRecord;
use glam::Vec3;
use upload::{Uploads, anchors, bounds, fits};

const RECORD: u64 = std::mem::size_of::<SpriteRecord>() as u64;

/// An image batches show, and how many batches show it.
struct SpriteImage {
    view: wgpu::TextureView,
    users: usize,
}

/// One of a batch's sets of sprites: the game's sprites, their bounds,
/// their records and the group that binds them with the batch's look,
/// image and sampler, made when it first holds sprites, and which edit of
/// the batch's sprites it holds (`Batch::sprites_revision`).
#[derive(Default)]
struct Slot {
    sprites: Vec<Sprite>,
    bounds: Option<[Vec3; 2]>,
    anchors: Option<Anchors>,
    records: Option<wgpu::Buffer>,
    velocities: Option<wgpu::Buffer>,
    group: Option<wgpu::BindGroup>,
    content: u64,
}

/// Where the sprites of a batch kept its size on screen stand, whose reach
/// only a view decides (`SpriteSizing::Fixed`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Anchors {
    /// The box of their positions.
    pub bounds: [Vec3; 2],
    /// The mean of their positions, which a view orders the batch by.
    pub centre: Vec3,
    /// The farthest a corner of any lies from its position at one metre of
    /// view depth, in metres, whichever way it faces.
    pub reach: f32,
}

/// The last submitted frame's sprites of a batch, where an edit since
/// replaced them: their group, count and bounds, for the masked colour
/// pass to mark where they stood.
pub(crate) struct Previous<'a> {
    pub group: &'a wgpu::BindGroup,
    pub count: u32,
    pub bounds: Option<[Vec3; 2]>,
}

/// One batch. An edit of its sprites writes a slot that neither the last
/// submitted frame nor a frame rendered and not yet finished drew, so their
/// sprites stay on the GPU while the game changes them, for the marks
/// (`previous`): two slots, and a third only for an edit made between a
/// frame's submission and its `finish_frame`.
pub(crate) struct Batch {
    pub look: SpriteBatch,
    slots: Vec<Slot>,
    /// The slot this frame draws.
    current: usize,
    /// The look's uniform, once a slot holds sprites.
    uniform: Option<wgpu::Buffer>,
    /// Change with every edit that changes its look, and its sprites.
    look_revision: u64,
    sprites_revision: u64,
    /// The revisions the frame being rendered draws, and the last submitted
    /// frame's (`Scene::finish_frame`); none before the batch was in one.
    rendered: Option<(u64, u64)>,
    submitted: Option<(u64, u64)>,
}

impl Batch {
    /// Its sprites as the game gave them, in the render frame.
    pub fn sprites(&self) -> &[Sprite] {
        &self.slots[self.current].sprites
    }

    /// Its sprites' world bounds while it is sized in metres and has any:
    /// the box of every corner any view can give them.
    pub fn bounds(&self) -> Option<[Vec3; 2]> {
        self.slots[self.current].bounds
    }

    /// Where its sprites stand while it is kept its size on screen and has
    /// any, found when they were set, as `bounds` is.
    pub fn anchors(&self) -> Option<Anchors> {
        self.slots[self.current].anchors
    }

    /// The group its draws bind; none while it never held sprites.
    pub fn group(&self) -> Option<&wgpu::BindGroup> {
        self.slots[self.current].group.as_ref()
    }

    /// Whether its look or sprites changed since the last submitted frame,
    /// or it was in none.
    pub fn changed(&self) -> bool {
        self.submitted != Some(self.revision())
    }

    /// Changes with every edit that changes its look or sprites.
    pub fn revision(&self) -> (u64, u64) {
        (self.look_revision, self.sprites_revision)
    }

    /// The slot holding edit `content` of its sprites, with sprites.
    fn holding(&self, content: u64) -> Option<&Slot> {
        self.slots
            .iter()
            .find(|slot| slot.content == content && !slot.sprites.is_empty())
    }

    /// The last submitted frame's sprites, where an edit since replaced
    /// them.
    pub fn previous(&self) -> Option<Previous<'_>> {
        let (look, content) = self.submitted?;
        if look != self.look_revision || content == self.sprites_revision {
            return None;
        }
        let slot = self.holding(content)?;
        Some(Previous {
            group: slot.group.as_ref().expect("a drawn slot has its group"),
            count: slot.sprites.len() as u32,
            bounds: slot.bounds,
        })
    }

    /// Transfer the drawn groups, including their uniform and velocity
    /// stream, before any edit can overwrite their placement. Only the
    /// current slot needs its CPU sprites again after a restyle.
    fn depart(&mut self, departed: &mut Vec<(Footprint, bool)>) {
        if !matches!(self.look.blend, SpriteBlend::Masked { .. }) {
            return;
        }
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let revision = Some((self.look_revision, slot.content));
            if slot.sprites.is_empty() || (self.submitted != revision && self.rendered != revision)
            {
                continue;
            }
            let mut drawn = std::mem::take(slot);
            if index == self.current {
                slot.sprites.clone_from(&drawn.sprites);
                slot.content = drawn.content;
            }
            self.uniform = None;
            let footprint = Footprint {
                group: drawn.group.take().expect("a drawn slot has its group"),
                records: drawn.records.take().expect("a drawn slot has records"),
                sprites: drawn.sprites,
                bounds: drawn.bounds,
                look: self.look,
            };
            departed.push((footprint, false));
        }
    }

    /// The slot an edit of its sprites writes: the current one unless a
    /// submitted or rendered frame drew it, else one neither drew, made
    /// where there is none.
    fn writable(&mut self) -> usize {
        let drawn = [self.submitted, self.rendered].map(|frame| frame.map(|(_, content)| content));
        let free = |slot: &Slot| !drawn.contains(&Some(slot.content));
        if free(&self.slots[self.current]) {
            return self.current;
        }
        if let Some(index) = self.slots.iter().position(free) {
            return index;
        }
        self.slots.push(Slot {
            content: u64::MAX,
            ..Slot::default()
        });
        self.slots.len() - 1
    }
}

/// Quads a masked batch drew that nothing draws or marks any more, after
/// the batch was removed or its look changed: what its pixels left, which
/// the masked colour pass marks in the frames rendered until one that
/// began after the edit is finished. Its group keeps the records, look and
/// image it binds alive until then.
pub(crate) struct Footprint {
    pub group: wgpu::BindGroup,
    pub bounds: Option<[Vec3; 2]>,
    records: wgpu::Buffer,
    sprites: Vec<Sprite>,
    look: SpriteBatch,
}

impl Footprint {
    pub fn count(&self) -> u32 {
        self.sprites.len() as u32
    }

    pub fn velocity(&self) -> bool {
        self.look.velocity_facing()
    }
}

#[derive(Default)]
pub(crate) struct Sprites {
    images: Slots<SpriteImageId, SpriteImage>,
    pub batches: Slots<SpriteBatchId, Batch>,
    /// Footprints of removed or restyled masked batches, each with whether
    /// a frame begun since rendered it (`begin_frame`), which retires it
    /// when it is finished.
    pub departed: Vec<(Footprint, bool)>,
    uploads: Uploads,
}

impl Sprites {
    pub(super) fn image(&self, id: SpriteImageId) -> Result<&wgpu::TextureView, SceneError> {
        self.images
            .get(id)
            .map(|image| &image.view)
            .ok_or(SceneError::UnknownSpriteImage)
    }

    pub fn begin_frame(&mut self) {
        for (_, batch) in self.batches.iter_mut() {
            batch.rendered = Some(batch.revision());
        }
        for (_, rendered) in &mut self.departed {
            *rendered = true;
        }
    }

    pub fn finish_frame(&mut self) {
        self.departed.retain(|(_, rendered)| !rendered);
        for (_, batch) in self.batches.iter_mut() {
            if let Some(rendered) = batch.rendered.take() {
                batch.submitted = Some(rendered);
            }
        }
    }

    /// Whether `move_origin(by)` keeps every sprite's position finite.
    pub fn moves_finitely(&self, by: Vec3) -> bool {
        let departed = self
            .departed
            .iter()
            .flat_map(|(footprint, _)| &footprint.sprites);
        let held = self
            .batches
            .iter()
            .flat_map(|(_, batch)| &batch.slots)
            .flat_map(|slot| &slot.sprites);
        departed
            .chain(held)
            .all(|sprite| (sprite.position - by).is_finite())
    }

    /// Moves the render origin by `by` (`Scene::move_origin`): every
    /// sprite's position in every slot, rewritten as `set_sprites` writes
    /// it, with no change of revision, so nothing is marked.
    pub fn move_origin(&mut self, queue: &wgpu::Queue, by: Vec3) {
        for (footprint, _) in &mut self.departed {
            for sprite in &mut footprint.sprites {
                sprite.position -= by;
            }
            footprint.bounds = bounds(&footprint.look, &footprint.sprites);
            self.uploads
                .write_records(queue, &footprint.records, &footprint.sprites);
        }
        for (_, batch) in self.batches.iter_mut() {
            let look = batch.look;
            for slot in &mut batch.slots {
                for sprite in &mut slot.sprites {
                    sprite.position -= by;
                }
                slot.bounds = bounds(&look, &slot.sprites);
                slot.anchors = anchors(&look, &slot.sprites);
                if let Some(records) = &slot.records {
                    self.uploads.write_records(queue, records, &slot.sprites);
                }
            }
        }
    }
}

impl Scene {
    /// Adds an image for sprite batches to show, uploaded once as sRGB
    /// colour with its mips (a decoded image's built on the GPU before the
    /// next frame draws, as a material's colour map's are). Batches cut cells from it with each sprite's
    /// region; pad an atlas's cells so their mips do not bleed.
    pub fn add_sprite_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &Image,
    ) -> Result<SpriteImageId, SceneError> {
        super::textures::validate(device, image)?;
        let view = self
            .materials
            .chains()
            .raster_map(device, queue, image, true);
        Ok(self.sprites.images.insert(SpriteImage { view, users: 0 }))
    }

    /// Removes a sprite image no batch or particle pool uses.
    pub fn remove_sprite_image(&mut self, id: SpriteImageId) -> Result<(), SceneError> {
        let image = self
            .sprites
            .images
            .get(id)
            .ok_or(SceneError::UnknownSpriteImage)?;
        if image.users > 0
            || self
                .particles
                .iter()
                .any(|(_, pool)| pool.image == Some(id))
        {
            return Err(SceneError::SpriteImageInUse);
        }
        if let Some(image) = self.sprites.images.remove(id) {
            self.materials.chains().forget(image.view.texture());
        }
        Ok(())
    }

    /// Adds a batch of sprites with the look `batch`, holding none until
    /// `set_sprites` gives it some. It holds no GPU buffer until then.
    pub fn add_sprite_batch(&mut self, batch: &SpriteBatch) -> Result<SpriteBatchId, SceneError> {
        if !batch_valid(batch) {
            return Err(SceneError::InvalidSprite);
        }
        let image = self
            .sprites
            .images
            .get_mut(batch.image)
            .ok_or(SceneError::UnknownSpriteImage)?;
        image.users += 1;
        Ok(self.sprites.batches.insert(Batch {
            look: *batch,
            slots: vec![Slot::default()],
            current: 0,
            uniform: None,
            look_revision: 0,
            sprites_revision: 0,
            rendered: None,
            submitted: None,
        }))
    }

    /// Replaces batch `id`'s look. An identical look changes nothing. Where
    /// a masked batch was drawn, the quads it drew under its old look are
    /// marked in the next frame (`Sprites::departed`), as the new look's
    /// are as any changed batch's.
    pub fn set_sprite_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: SpriteBatchId,
        batch: &SpriteBatch,
    ) -> Result<(), SceneError> {
        let sprites = &mut self.sprites;
        let entry = sprites
            .batches
            .get(id)
            .ok_or(SceneError::UnknownSpriteBatch)?;
        let old = entry.look;
        if old == *batch {
            return Ok(());
        }
        if !batch_valid(batch) || !entry.sprites().iter().all(|s| fits(batch, s)) {
            return Err(SceneError::InvalidSprite);
        }
        if sprites.images.get(batch.image).is_none() {
            return Err(SceneError::UnknownSpriteImage);
        }
        sprites.images.get_mut(old.image).expect("lives").users -= 1;
        sprites.images.get_mut(batch.image).expect("lives").users += 1;
        let entry = sprites.batches.get_mut(id).expect("checked above");
        entry.depart(&mut sprites.departed);
        entry.look = *batch;
        entry.look_revision += 1;
        let image = &sprites.images.get(batch.image).expect("checked above").view;
        sprites.uploads.restyle(device, queue, entry, old, image);
        Ok(())
    }

    /// Replaces batch `id`'s sprites, uploading their records once, the
    /// batch's buffer growing to hold them. Sprites identical to the
    /// batch's upload nothing and change nothing; none clears it, keeping
    /// its buffer, and it then draws nothing. A sprite outside its ranges
    /// fails with `InvalidSprite`, and more than the device's largest
    /// storage binding holds with `DeviceLimit`, changing nothing.
    pub fn set_sprites(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: SpriteBatchId,
        sprites: &[Sprite],
    ) -> Result<(), SceneError> {
        let batch = self
            .sprites
            .batches
            .get(id)
            .ok_or(SceneError::UnknownSpriteBatch)?;
        if batch.sprites() == sprites {
            return Ok(());
        }
        if !sprites
            .iter()
            .all(|s| sprite_valid(s) && fits(&batch.look, s))
        {
            return Err(SceneError::InvalidSprite);
        }
        let limits = device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        u32::try_from(sprites.len())
            .ok()
            .and_then(|count| u64::from(count).checked_mul(RECORD))
            .filter(|&bytes| bytes <= limit)
            .ok_or(SceneError::DeviceLimit)?;
        let image = &self
            .sprites
            .images
            .get(batch.look.image)
            .expect("a batch's image lives")
            .view;
        let batch = self.sprites.batches.get_mut(id).expect("lives");
        batch.current = batch.writable();
        batch.sprites_revision += 1;
        let target = &mut batch.slots[batch.current];
        target.sprites.clear();
        target.sprites.extend_from_slice(sprites);
        target.content = batch.sprites_revision;
        self.sprites.uploads.upload(device, queue, batch, image);
        Ok(())
    }

    /// Removes batch `id` with its buffers: those of the sprites a masked
    /// batch drew live until the next frame has marked where they stood.
    pub fn remove_sprite_batch(&mut self, id: SpriteBatchId) -> Result<(), SceneError> {
        let mut batch = self
            .sprites
            .batches
            .remove(id)
            .ok_or(SceneError::UnknownSpriteBatch)?;
        if let Some(image) = self.sprites.images.get_mut(batch.look.image) {
            image.users -= 1;
        }
        batch.depart(&mut self.sprites.departed);
        Ok(())
    }
}
