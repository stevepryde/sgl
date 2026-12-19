//! MultiMesh affine rows and custom data, adapted from Godot (MIT)
//! ed1daf0bf001b61586d9930840f2f1394092c079,
//! servers/rendering/renderer_rd/storage_rd/mesh_storage.cpp. See LICENSE-godot.txt.
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ScatterRecord {
    pub rows: [[f32; 4]; 3],
    pub shader_data: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Header {
    pub split: u32,
    pub chunks: u32,
    pub fade: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ChunkData {
    pub anchor: [f32; 4],
    pub pivots: [f32; 4],
    pub envelope: [f32; 4],
    pub anchor_lo: [f32; 4],
    pub anchor_lo2: [f32; 4],
}

pub(crate) static STORAGE: super::Module = super::Module {
    name: "scatter",
    source: sgl_post_fx::embed_wgsl!("scatter.wgsl"),
    deps: &[&super::CULL_WIDTH],
};
