//! Shared storage layout for Prepare and Transparent.
use wgpu::{BindGroupLayoutEntry as Entry, BufferBindingType as Ty, ShaderStages as Stage};

pub(crate) static PARTICLES: super::Module = super::Module {
    name: "particles",
    source: sgl_post_fx::embed_wgsl!("particles.wgsl"),
    deps: &[],
};

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Params {
    pub origin: [f32; 3],
    pub size: f32,
    pub extent: [f32; 3],
    pub lifetime: f32,
    pub gravity: [f32; 3],
    pub drag: f32,
    pub color: [f32; 4],
    pub size_scale: [f32; 2],
    pub fade_in: f32,
    pub fade_out: f32,
    pub size_jitter: f32,
    pub brightness_jitter: f32,
    pub max_size: f32,
    pub dt: f32,
    pub count: u32,
    pub seed: u32,
    pub soft_distance: f32,
    pub burst_count: u32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Burst {
    pub position: [f32; 3],
    pub spread: f32,
    pub velocity: [f32; 3],
    pub end: u32,
}

#[repr(C)]
pub(crate) struct Particle {
    pub position: [f32; 3],
    pub age: f32,
    pub velocity: [f32; 3],
    pub size_factor: f32,
    pub previous: [f32; 3],
    pub brightness: f32,
}

// LiveParticles: a counter padded to the alignment of the first vec3,
// then three 16-byte rows per particle.
pub(crate) fn state_bytes(capacity: u32) -> u64 {
    16 + size_of::<Particle>() as u64 * u64::from(capacity)
}
pub(crate) const LANES: u32 = 64;

fn entry(binding: u32, visibility: Stage, ty: Ty) -> Entry {
    Entry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn camera(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("particle camera"),
        entries: &[entry(0, Stage::COMPUTE, Ty::Uniform)],
    })
}

pub(crate) struct Layouts {
    pub simulation: wgpu::BindGroupLayout,
    pub cull: wgpu::BindGroupLayout,
    pub draw: wgpu::BindGroupLayout,
}
impl Layouts {
    pub fn new(device: &wgpu::Device, field: bool, textured: bool) -> Self {
        let layout = |label, entries| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let read = Ty::Storage { read_only: true };
        let write = Ty::Storage { read_only: false };
        let compute = Stage::COMPUTE;
        let vertex = Stage::VERTEX;
        let entries = [
            entry(0, compute, Ty::Uniform),
            entry(1, compute, read),
            entry(2, compute, write),
            entry(3, compute, write),
            entry(4, compute, read),
            Entry {
                binding: 5,
                visibility: compute,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
        ];
        let fragment = Stage::FRAGMENT;
        let draw = [
            entry(0, vertex, Ty::Uniform),
            entry(1, vertex, read),
            entry(2, vertex, read),
            Entry {
                binding: 3,
                visibility: fragment,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            Entry {
                binding: 4,
                visibility: fragment,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        Self {
            simulation: layout("particle simulation", &entries[..5 + usize::from(field)]),
            cull: layout("particle culling", &entries[..4]),
            draw: layout("particle draw", &draw[..if textured { 5 } else { 3 }]),
        }
    }
}
