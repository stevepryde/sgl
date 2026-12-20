// SPDX-License-Identifier: MIT OR Apache-2.0
//! Persistent device state. Resolution-dependent bindings live in targets.

mod pipelines;
mod targets;

pub(crate) use pipelines::{Programs, View};
pub(crate) use targets::{Targets, ViewBindings};

use crate::{
    Batch, Emitter, Error, Instance, Mesh, Scene, Sprite,
    shader::{GRID_WIDTH, SHADOW_SIZE},
};
use glam::Vec3;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindingResource as B, Buffer, BufferDescriptor, BufferUsages as U, CompareFunction, Device,
    Extent3d, FilterMode, MipmapFilterMode, Queue, RenderPipeline, Sampler, SamplerDescriptor,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension,
    util::{BufferInitDescriptor, DeviceExt},
};

const HDR: TextureFormat = TextureFormat::Rgba16Float;
const DEPTH: TextureFormat = TextureFormat::Depth32Float;

// View numbers also identify the projection in the Frame uniform.
pub(super) const SPOT: usize = 4;
pub(super) const MIRROR: usize = 5;
pub(super) const MAIN: usize = 7;
pub(super) type Uniform = [[f32; 4]; 11];
type PackedSprite = [[f32; 4]; 3];

fn buffer(device: &Device, usage: U, data: &[u8]) -> Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Velox static"),
        contents: data,
        usage,
    })
}

fn stream(device: &Device, usage: U, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("Velox stream"),
        usage: usage | U::COPY_DST,
        size,
        mapped_at_creation: false,
    })
}

fn target(
    device: &Device,
    width: u32,
    height: u32,
    layers: u32,
    format: TextureFormat,
    samples: u32,
) -> TextureView {
    let mut usage = TextureUsages::RENDER_ATTACHMENT;
    if samples == 1 {
        usage |= TextureUsages::TEXTURE_BINDING;
    }
    device
        .create_texture(&TextureDescriptor {
            label: Some("Velox target"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default())
}

fn layer(view: &TextureView, index: u32) -> TextureView {
    view.texture().create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        base_array_layer: index,
        array_layer_count: Some(1),
        ..TextureViewDescriptor::default()
    })
}

fn group(device: &Device, layout: &BindGroupLayout, data: &[(u32, B<'_>)]) -> BindGroup {
    let entries: Vec<_> = data
        .iter()
        .map(|(binding, resource)| BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("Velox"),
        layout,
        entries: &entries,
    })
}

fn bind(device: &Device, pipeline: &RenderPipeline, data: &[(u32, B<'_>)]) -> BindGroup {
    group(device, &pipeline.get_bind_group_layout(0), data)
}

pub(super) struct Draw {
    pub vertices: Buffer,
    pub indices: Buffer,
    pub count: u32,
    pub material: BindGroup,
}

impl Draw {
    fn new(
        device: &Device,
        programs: &Programs,
        sampler: &Sampler,
        mesh: &Mesh,
    ) -> Result<Self, Error> {
        let count = u32::try_from(mesh.indices.len())
            .map_err(|_| Error::InvalidInput("too many mesh indices"))?;
        if count == 0
            || !count.is_multiple_of(3)
            || mesh
                .indices
                .iter()
                .any(|&i| i as usize >= mesh.vertices.len())
        {
            return Err(Error::InvalidInput(
                "expected indexed triangles with valid vertex indices",
            ));
        }
        let m = mesh.material;
        let params = [
            f32::from(m.variant),
            m.alpha_cutoff,
            m.parameters[0],
            m.parameters[1],
        ];
        let mat = buffer(device, U::UNIFORM, bytemuck::bytes_of(&params));
        let maps = &mesh.textures;
        Ok(Self {
            vertices: buffer(device, U::VERTEX, bytemuck::cast_slice(&mesh.vertices)),
            indices: buffer(device, U::INDEX, bytemuck::cast_slice(&mesh.indices)),
            count,
            material: group(
                device,
                &programs.material,
                &[
                    (0, mat.as_entire_binding()),
                    (1, B::TextureView(&maps[0])),
                    (2, B::Sampler(sampler)),
                    (3, B::TextureView(&maps[1])),
                    (4, B::TextureView(&maps[2])),
                ],
            ),
        })
    }
}

pub(super) struct Geometry {
    pub draws: Vec<Draw>,
    pub instances: Vec<Instance>,
    pub radius: f32,
    pub max_displacement: f32,
    pub blend: bool,
    pub cast_shadows: bool,
    pub reflect: bool,
    pub max_distance: Option<f32>,
}

impl Geometry {
    fn new(
        device: &Device,
        programs: &Programs,
        repeat: &Sampler,
        batch: &Batch,
    ) -> Result<Self, Error> {
        let radius = batch
            .meshes
            .iter()
            .flat_map(|m| &m.vertices)
            .map(|v| Vec3::from_array(v.position).length_squared())
            .fold(0., f32::max)
            .sqrt();
        let draws = batch
            .meshes
            .iter()
            .map(|m| Draw::new(device, programs, repeat, m))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            draws,
            radius,
            max_displacement: batch.max_displacement,
            instances: batch.instances.clone(),
            blend: batch.blend,
            cast_shadows: batch.cast_shadows,
            reflect: batch.reflect,
            max_distance: batch.max_distance,
        })
    }
}

pub(super) struct Shadow {
    pub flux: TextureView,
    pub depth: TextureView,
    pub bindings: BindGroup,
}

pub(super) struct Ocean {
    coast: TextureView,
    pub indices: Buffer,
    pub count: u32,
}

impl Ocean {
    fn new(device: &Device, coast: TextureView) -> Self {
        let count = (GRID_WIDTH - 1).pow(2) * 6;
        let mut indices = Vec::with_capacity(count as usize);
        for j in 1..GRID_WIDTH {
            for i in 1..GRID_WIDTH {
                let a = j * GRID_WIDTH + i;
                indices.extend([
                    a - GRID_WIDTH - 1,
                    a - 1,
                    a - GRID_WIDTH,
                    a - GRID_WIDTH,
                    a - 1,
                    a,
                ]);
            }
        }
        Self {
            coast,
            count,
            indices: buffer(device, U::INDEX, bytemuck::cast_slice(&indices)),
        }
    }
}

/// Optional water allocates both mirrors and the graded grid only in wet scenes.
pub(super) struct Resources {
    pub params: [Buffer; MAIN + 1],
    pub batches: Vec<Geometry>,
    pub shadows: Vec<Shadow>,
    pub grid: TextureView,
    pub irradiance: BindGroup,
    pub ocean: Option<Ocean>,
    sm: TextureView,
    lamps: Buffer,
    linear: Sampler,
    cmp: Sampler,
}

impl Resources {
    pub fn new(device: &Device, programs: &Programs, scene: &Scene<'_>) -> Result<Self, Error> {
        let linear = device.create_sampler(&SamplerDescriptor {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            ..SamplerDescriptor::default()
        });
        let cmp = device.create_sampler(&SamplerDescriptor {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            compare: Some(CompareFunction::LessEqual),
            ..SamplerDescriptor::default()
        });
        let repeat = device.create_sampler(&SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..SamplerDescriptor::default()
        });
        let batches = scene
            .batches
            .iter()
            .map(|b| Geometry::new(device, programs, &repeat, b))
            .collect::<Result<_, _>>()?;
        let params =
            std::array::from_fn(|_| stream(device, U::UNIFORM, size_of::<Uniform>() as u64));
        let layers = 4 + u32::from(scene.spot.is_some());
        let sm = target(device, SHADOW_SIZE, SHADOW_SIZE, layers, DEPTH, 1);
        let flux = target(
            device,
            SHADOW_SIZE,
            SHADOW_SIZE,
            layers,
            TextureFormat::Rgba8Unorm,
            1,
        );
        let shadows = (0..layers)
            .map(|i| Shadow {
                flux: layer(&flux, i),
                depth: layer(&sm, i),
                bindings: bind(
                    device,
                    &programs.shadow,
                    &[(0, params[i as usize].as_entire_binding())],
                ),
            })
            .collect();

        // A storage binding must have at least one element, even when its
        // shader count is zero. No sentinel enters the lighting sum.
        let mut lights: Vec<_> = scene
            .lights
            .iter()
            .map(|l| {
                [
                    Vec3::from(l.position).extend(l.range).to_array(),
                    Vec3::from(l.color).extend(l.intensity).to_array(),
                    [l.radius, l.specular, 0., 0.],
                ]
            })
            .collect();
        if lights.is_empty() {
            lights.push([[0.; 4]; 3]);
        }
        let lamps = buffer(device, U::STORAGE, bytemuck::cast_slice(&lights));
        let data = if scene.emitters.is_empty() {
            &[0u8; size_of::<Emitter>()][..]
        } else {
            bytemuck::cast_slice(&scene.emitters)
        };
        let emitters = buffer(device, U::STORAGE, data);
        let grid = target(device, 32, 384, 1, HDR, 1);
        let irradiance = bind(
            device,
            &programs.irradiance,
            &[
                (0, params[MAIN].as_entire_binding()),
                (2, B::TextureView(&sm)),
                (10, B::TextureView(&flux)),
                (11, emitters.as_entire_binding()),
            ],
        );
        let ocean = scene
            .water
            .as_ref()
            .map(|w| Ocean::new(device, w.coast.clone()));
        Ok(Self {
            params,
            batches,
            shadows,
            grid,
            irradiance,
            ocean,
            sm,
            lamps,
            linear,
            cmp,
        })
    }
}

/// Per-frame slices grow on demand. Vertex streams can be rebound directly.
/// The sprite storage group must follow the backing buffer's high-water mark.
pub(super) struct Streams {
    pub visible: Vec<Instance>,
    pub instances: Buffer,
    packed: Vec<PackedSprite>,
    sprites: Buffer,
    pub sprite_group: BindGroup,
    max_vertices: u64,
    max_sprites: u64,
}

fn sprite_group(device: &Device, p: &Programs, res: &Resources, buffer: &Buffer) -> BindGroup {
    bind(
        device,
        &p.sprites,
        &[
            (0, res.params[MAIN].as_entire_binding()),
            (12, buffer.as_entire_binding()),
        ],
    )
}

impl Streams {
    pub fn new(device: &Device, p: &Programs, res: &Resources) -> Self {
        let limits = device.limits();
        let instances = stream(device, U::VERTEX, size_of::<Instance>() as u64);
        let sprites = stream(device, U::STORAGE, size_of::<PackedSprite>() as u64);
        let sprite_group = sprite_group(device, p, res, &sprites);
        Self {
            visible: Vec::new(),
            instances,
            packed: Vec::new(),
            sprites,
            sprite_group,
            max_vertices: limits.max_buffer_size,
            max_sprites: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
        }
    }

    pub fn prepare(
        &mut self,
        device: &Device,
        p: &Programs,
        res: &Resources,
        queue: &Queue,
        sprites: &[Sprite],
    ) -> Result<(), Error> {
        // The worst case draws each placement once per active view. Reserve
        // before recording the first pass so a growth cannot split the frame.
        let views = res.shadows.len() + if res.ocean.is_some() { 3 } else { 1 };
        let count: usize = res.batches.iter().map(|b| b.instances.len()).sum();
        let capacity = count
            .checked_mul(views)
            .ok_or(Error::InvalidInput("too many placements"))?;
        if capacity as u64
            > (self.max_vertices / size_of::<Instance>() as u64).min(u64::from(u32::MAX))
        {
            return Err(Error::InvalidInput("instance stream exceeds device limit"));
        }
        if sprites.len() as u64
            > (self.max_sprites / size_of::<PackedSprite>() as u64).min(u64::from(u32::MAX))
        {
            return Err(Error::InvalidInput("sprite stream exceeds device limit"));
        }
        self.visible.clear();
        let size = capacity as u64 * size_of::<Instance>() as u64;
        if size > self.instances.size() {
            self.instances = stream(device, U::VERTEX, size);
        }
        self.visible.reserve(capacity);
        if sprites.is_empty() {
            return Ok(());
        }
        self.packed.clear();
        self.packed.reserve(sprites.len());
        for sprite in sprites {
            self.packed.push([
                Vec3::from(sprite.position)
                    .extend(f32::from(sprite.kind))
                    .to_array(),
                [sprite.size[0], sprite.size[1], sprite.rotation, 0.],
                sprite.color,
            ]);
        }
        let data = bytemuck::cast_slice(&self.packed);
        if data.len() as u64 > self.sprites.size() {
            self.sprites = stream(device, U::STORAGE, data.len() as u64);
            self.sprite_group = sprite_group(device, p, res, &self.sprites);
        }
        queue.write_buffer(&self.sprites, 0, data);
        Ok(())
    }
}
