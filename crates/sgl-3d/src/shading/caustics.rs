//! Shared projection and receiver uniform (caustics_params.wgsl).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Params {
    pub origin: [f32; 3],
    pub extent: f32,
    pub toward: [f32; 3],
    pub ior: f32,
    pub absorption: [f32; 3],
    pub f0: f32,
    pub depths: [f32; 2],
    pub size: [u32; 2],
    pub side: u32,
    pub layers: u32,
    pub light: u32,
    pub pad: u32,
}
