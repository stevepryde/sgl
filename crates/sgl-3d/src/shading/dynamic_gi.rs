//! Directional clipmap layout after Wicked Engine 4323a33 (MIT,
//! WickedEngine/shaders/voxelConeTracingHF.hlsli). Unlike its packed
//! extra cone slices, only the six signed axes cross the stage boundary.
use crate::settings::RenderPreset;
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, I64Vec3};

pub(crate) const FACES: u32 = 6;
pub(crate) const BRICK: u32 = 8;
pub(crate) const MIPS: u32 = 4;
const CASCADES: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub n: u32,
    pub count: u32,
    pub cell: f64,
    pub cones: u32,
    pub steps: u32,
}
impl Grid {
    // Takes the resolved tier, never an Off or unresolved Preset.
    pub fn new(tier: RenderPreset) -> Self {
        let (n, count, cell, cones, steps) = match tier {
            RenderPreset::Low => (32, 3, 0.25, 4, 6),
            RenderPreset::Medium => (32, 4, 0.25, 4, 6),
            RenderPreset::High => (48, 4, 0.1875, 6, 8),
        };
        Self {
            n,
            count,
            cell,
            cones,
            steps,
        }
    }
    pub fn extent(self, mip: u32) -> wgpu::Extent3d {
        let n = self.n >> mip;
        wgpu::Extent3d {
            width: n * FACES,
            height: n * self.count,
            depth_or_array_layers: n,
        }
    }
    pub fn placement(self, eye: DVec3, render_origin: DVec3) -> Placement {
        let mut cells = [I64Vec3::ZERO; CASCADES];
        let mut uniform = VoxelGiUniform {
            eye: (eye - render_origin).as_vec3().to_array(),
            n: self.n,
            count: self.count,
            cones: self.cones,
            steps: self.steps,
            pad: 0,
            cascades: Zeroable::zeroed(),
        };
        for (i, corner) in cells.iter_mut().take(self.count as usize).enumerate() {
            let width = self.cell * (1u32 << i) as f64;
            let centre = (eye / (width * BRICK as f64)).round().as_i64vec3() * BRICK as i64;
            let base = centre - I64Vec3::splat(i64::from(self.n / 2));
            *corner = base;
            uniform.cascades[i] = VoxelCascadeUniform {
                origin: (base.as_dvec3() * width - render_origin)
                    .as_vec3()
                    .to_array(),
                cell: width as f32,
                wrap: base
                    .rem_euclid(I64Vec3::splat(i64::from(self.n)))
                    .as_uvec3()
                    .to_array(),
                pad: 0,
            };
        }
        Placement { cells, uniform }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Placement {
    /// Absolute lower cell corner, used for integer overlap and entering slabs.
    pub cells: [I64Vec3; CASCADES],
    pub uniform: VoxelGiUniform,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, Debug, PartialEq)]
pub(crate) struct VoxelGiUniform {
    pub eye: [f32; 3],
    pub n: u32,
    pub count: u32,
    pub cones: u32,
    pub steps: u32,
    pub pad: u32,
    pub cascades: [VoxelCascadeUniform; CASCADES],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, Debug, PartialEq)]
pub(crate) struct VoxelCascadeUniform {
    pub origin: [f32; 3],
    pub cell: f32,
    pub wrap: [u32; 3],
    pub pad: u32,
}

/// +X, -X, +Y, -Y, +Z, -Z. Caster bytes 0..3 and 4..5 in low-to-high order;
/// bits 16..21 of `caster[1]` mark lit faces (excluding unlit-only voxels from decals).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, PartialEq)]
pub(crate) struct VoxelSurface {
    pub albedo_opacity: [u32; FACES as usize],
    pub emission: [u32; FACES as usize],
    pub caster: [u32; 2],
}
