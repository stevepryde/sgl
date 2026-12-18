//! A managed producer shares the external image residency and submission journal.
use super::*;
use crate::{shader::ShaderParamsLayout, shading::shader};

/// A scene-owned procedural ray image, shareable across materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RayEmissionId(u64);

pub(crate) struct Bake {
    pub id: RayEmissionId,
    pub source: String,
    size: [u32; 2],
    bytes: Vec<u8>,
    layout: ShaderParamsLayout,
    animated: bool,
    time: Option<f64>,
}

/// Owned by the resident image. The inferred layout belongs to the exact
/// pipeline used by the renderer which last baked it.
pub(crate) struct Target {
    pub output: wgpu::TextureView,
    pub params: wgpu::Buffer,
    pub clock: wgpu::Buffer,
    pub binding: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
}

pub(crate) fn uniform(device: &wgpu::Device, size: u32) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("ray producer inputs"),
            size: size.max(16).next_multiple_of(16).into(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        },
    )
}

impl Bake {
    pub(super) fn target(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Target {
        let [width, height] = self.size;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("procedural ray emission"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            mip_level_count: 1,
            sample_count: 1,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let output = texture.create_view(&Default::default());
        let params = uniform(device, self.layout.size);
        let clock = uniform(device, 16);
        crate::counters::write_buffer(queue, &params, 0, &self.bytes);
        Target {
            output,
            params,
            clock,
            binding: None,
        }
    }
}

impl Emission {
    pub(crate) fn clock(&mut self, time: f64) {
        for bake in &mut self.bakes {
            if bake.animated && bake.time != Some(time) {
                bake.time = Some(time);
                if let Some(image) = self
                    .images
                    .iter_mut()
                    .find(|i| i.id == Source::Managed(bake.id))
                {
                    image.invalidate();
                }
            }
        }
    }

    pub(crate) fn baking(&mut self) -> impl Iterator<Item = (&Bake, &mut Target)> {
        self.images.iter_mut().filter_map(|image| {
            let Source::Managed(id) = image.id else {
                return None;
            };
            if !image.dirty {
                return None;
            }
            let target = image.target.as_mut()?;
            Some((self.bakes.iter().find(|b| b.id == id).unwrap(), target))
        })
    }

    fn bake(&self, id: RayEmissionId) -> Result<&Bake, SceneError> {
        self.bakes
            .iter()
            .find(|b| b.id == id)
            .ok_or(SceneError::UnknownShaderResource)
    }
}

impl Scene {
    /// Register a procedural HDR image. The parameter block starts at zero.
    pub fn add_ray_emission_shader(
        &mut self,
        source: impl Into<String>,
        [width, height]: [u32; 2],
    ) -> Result<RayEmissionId, SceneError> {
        if width.min(height) == 0 || width.max(height) > 512 {
            return Err(SceneError::InvalidShaderResource(
                "ray emission requires 1..=512 texels per side",
            ));
        }
        let source = source.into();
        let (layout, animated) = shader::validate_emission(&source)?;
        let id = RayEmissionId(crate::scene::next_generation());
        self.ray_emission.bakes.push(Bake {
            id,
            source,
            size: [width, height],
            bytes: vec![0; layout.size as usize],
            layout,
            animated,
            time: None,
        });
        Ok(id)
    }

    /// Share one bake among materials. None restores authored emission.
    pub fn set_procedural_ray_emission(
        &mut self,
        queue: &wgpu::Queue,
        material: MaterialId,
        id: Option<RayEmissionId>,
    ) -> Result<(), SceneError> {
        let source = match id {
            Some(id) => Some((Source::Managed(id), self.ray_emission.bake(id)?.size)),
            None => None,
        };
        self.bind_emission(queue, material, source)
    }

    /// WGSL member offsets and total size of RayEmissionParams.
    pub fn ray_emission_parameters_layout(
        &self,
        id: RayEmissionId,
    ) -> Result<&ShaderParamsLayout, SceneError> {
        Ok(&self.ray_emission.bake(id)?.layout)
    }

    /// Replace the whole RayEmissionParams block and refresh on next use.
    pub fn set_ray_emission_parameters(
        &mut self,
        queue: &wgpu::Queue,
        id: RayEmissionId,
        bytes: &[u8],
    ) -> Result<(), SceneError> {
        let bake = self
            .ray_emission
            .bakes
            .iter_mut()
            .find(|b| b.id == id)
            .ok_or(SceneError::UnknownShaderResource)?;
        let expected = bake.layout.size;
        if bytes.len() != expected as usize {
            return Err(SceneError::ShaderParameters {
                expected,
                given: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
            });
        }
        if bake.bytes == bytes {
            return Ok(());
        }
        bake.bytes.copy_from_slice(bytes);
        if let Some(image) = self
            .ray_emission
            .images
            .iter_mut()
            .find(|i| i.id == Source::Managed(id))
        {
            if let Some(target) = &image.target {
                crate::counters::write_buffer(queue, &target.params, 0, bytes);
            }
            image.invalidate();
        }
        Ok(())
    }

    /// Release a bake after detaching its last material.
    pub fn remove_ray_emission_shader(&mut self, id: RayEmissionId) -> Result<(), SceneError> {
        self.ray_emission.bake(id)?;
        if self
            .ray_emission
            .images
            .iter()
            .any(|i| i.id == Source::Managed(id))
        {
            return Err(SceneError::ShaderResourceInUse);
        }
        self.ray_emission.bakes.retain(|b| b.id != id);
        Ok(())
    }
}
