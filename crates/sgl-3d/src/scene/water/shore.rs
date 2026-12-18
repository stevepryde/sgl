//! A mask owns its derived shader input. Keep the packed bits to coalesce
//! identical edits without restarting the simulation or recomputing distance.
use super::{Id, Scene, SceneError, ShaderResource, Usage};

pub(crate) struct Shore {
    pub id: Id,
    pub view: wgpu::TextureView,
    bits: Vec<u32>,
    pub dirty: bool,
}

// The transform uses signed 32-bit squared distances and an 8192-cell
// traversal cap (the WebGPU baseline texture dimension).
pub(crate) const SHORE_SIDE: u32 = 8192;
pub(super) fn valid(device: &wgpu::Device, side: u32, mask: &[bool]) -> bool {
    mask.is_empty()
        || (mask.len() as u64 == u64::from(side).pow(2)
            && side <= device.limits().max_texture_dimension_2d.min(SHORE_SIDE))
}

pub(super) fn pack(mask: &[bool]) -> Vec<u32> {
    let mut bits = vec![0u32; mask.len().div_ceil(32)];
    for (i, &closed) in mask.iter().enumerate() {
        if closed {
            bits[i / 32] |= 1 << (i % 32);
        }
    }
    bits
}

pub(super) fn mask_buffer(device: &wgpu::Device, bits: &[u32]) -> wgpu::Buffer {
    super::super::buffer(
        device,
        "water obstacles",
        bytemuck::cast_slice(if bits.is_empty() { &[0] } else { bits }),
        Usage::STORAGE,
    )
}

impl Shore {
    pub(super) fn new(scene: &mut Scene, side: u32, bits: Vec<u32>) -> Result<Self, SceneError> {
        let texture = scene
            .materials
            .device()
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("water shore"),
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
        let view = texture.create_view(&Default::default());
        let id = scene.add_shader_resource(ShaderResource::Texture2d(texture))?;
        Ok(Self {
            id,
            view,
            bits,
            dirty: true,
        })
    }
}

impl Scene {
    /// A shore can be released only with its field or by clearing the mask.
    pub(in crate::scene) fn remove_water_resources(&mut self, id: Id) -> Result<bool, SceneError> {
        for (index, field) in self.water.iter().enumerate() {
            let shore = field.shore.as_ref().map(|s| s.id);
            if shore == Some(id) {
                return Err(SceneError::ShaderResourceInUse);
            }
            let [front, back] = field.ids;
            if front == id {
                if let Some(shore) = shore {
                    self.remove_allocations(&[front, back, shore])?;
                } else {
                    self.remove_allocations(&[front, back])?;
                }
                self.water.swap_remove(index);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Optional 2D shader input. Sample shader_input_N(cell).x in metres
    /// from the nearest solid centre (field diagonal for an all-open mask).
    /// Owned by the field. Detach users before clearing the mask.
    pub fn water_shore(&self, id: Id) -> Result<Option<Id>, SceneError> {
        let f = self
            .water
            .iter()
            .find(|f| f.ids[0] == id)
            .ok_or(SceneError::UnknownShaderResource)?;
        Ok(f.shore.as_ref().map(|s| s.id))
    }

    /// Replace closed cells, restarting flat on change. An empty slice
    /// removes the mask. A replacement keeps the existing texture handle.
    pub fn set_water_obstacles(&mut self, id: Id, mask: &[bool]) -> Result<(), SceneError> {
        let f = self.water_field(id)?;
        let side = f.current.area.side;
        let old = f.shore.as_ref().map(|s| s.id);
        let device = self.materials.device();
        if !valid(device, side, mask) {
            return Err(SceneError::InvalidShaderResource(
                "invalid water obstacle dimensions",
            ));
        }
        let bits = pack(mask);
        if self
            .water_field(id)?
            .shore
            .as_ref()
            .map_or(&[][..], |s| s.bits.as_slice())
            == bits
        {
            return Ok(());
        }
        let buffer = mask_buffer(self.materials.device(), &bits);
        let shore = match (old, mask.is_empty()) {
            (Some(key), true) => {
                self.remove_allocations(&[key])?;
                None
            }
            (None, false) => Some(Shore::new(self, side, bits)?),
            (Some(key), false) => {
                self.shader_resource_written(key)?;
                let mut s = self.water_field(id)?.shore.take().unwrap();
                s.bits = bits;
                s.dirty = true;
                Some(s)
            }
            (None, true) => return Ok(()),
        };
        self.reset_water(id)?;
        let f = self.water_field(id)?;
        let masked = u32::from(shore.is_some());
        f.current.area.masked = masked;
        if let Some(t) = &mut f.trial {
            t.state.area.masked = masked;
            t.shore_written = false;
        }
        f.shore = shore;
        f.mask = buffer;
        f.groups = None;
        Ok(())
    }
}
