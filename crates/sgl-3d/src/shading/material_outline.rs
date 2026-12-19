//! Hull-only group 3. A sorted directory of (mesh word, stream start,
//! vertex count, stream end, index count, deformation flag) precedes all streams. Rigid streams are
//! signed octahedral pairs. Animated streams start with one relative group
//! offset per vertex, then (canonical vertex, count, index corners...).
use glam::DVec3;

pub(crate) static PROJECTION: super::Module = super::Module {
    name: "outline_projection",
    source: sgl_post_fx::embed_wgsl!("outline_projection.wgsl"),
    deps: &[],
};

// Group 3 also declares transmission providers in the composed module.
pub(crate) const GEOMETRY: u32 = 20;
pub(crate) const INK: u32 = 21;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct OutlineInk {
    pub color: [f32; 3],
    pub width: f32,
    pub limits: [f32; 2],
    pub padding: [f32; 2],
}
pub(crate) const MAX_INCIDENT_FACES: usize = 128;
/// Shared zero-direction tolerance for both packed rigid sums and deforming
/// double-single sums: smaller residuals are treated as cancelled (no
/// expansion).
pub(crate) const ZERO_DIRECTION: f32 = 1e-12;
pub(crate) fn pack(n: DVec3, abs_sum: DVec3) -> u32 {
    let tol = f64::from(ZERO_DIRECTION);
    let n = DVec3::new(
        if n.x.abs() < abs_sum.x * tol { 0. } else { n.x },
        if n.y.abs() < abs_sum.y * tol { 0. } else { n.y },
        if n.z.abs() < abs_sum.z * tol { 0. } else { n.z },
    );
    let sum = n.abs().element_sum();
    // -32768 isn't a quantised coordinate. Reserve the pair for no direction.
    if sum == 0. {
        return 0x80008000;
    }
    let p = n / sum;
    let axis = |x: f64, y: f64| {
        let v = if p.z >= 0. {
            x
        } else {
            (1. - y.abs()) * if x > 0. { 1. } else { -1. }
        };
        (v * 32767.).round() as i16 as u16 as u32
    };
    axis(p.x, p.y) | (axis(p.y, p.x) << 16)
}
pub(crate) fn entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    let buffer = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    [
        buffer(
            GEOMETRY,
            wgpu::ShaderStages::VERTEX,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        buffer(
            INK,
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            wgpu::BufferBindingType::Uniform,
        ),
    ]
}

pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material outline"),
        entries: &entries(),
    })
}

pub(crate) struct Stream {
    pub words: Box<[u32]>,
    pub deforming: bool,
}

pub(crate) const DIRECTORY_STRIDE: usize = 6;

/// At most three words per vertex plus one per corner. Even with the
/// directory this fits inside the source budget enforced at placement
/// (seven words per vertex plus indices and a larger mesh record).
pub(crate) fn encode(streams: std::collections::BTreeMap<u32, (u32, u32, &Stream)>) -> Vec<u32> {
    let mut words = vec![0; 1 + streams.len() * DIRECTORY_STRIDE];
    words[0] = streams.len() as u32;
    for (i, (address, (vertices, indices, stream))) in streams.into_iter().enumerate() {
        let start = words.len() as u32;
        words.extend_from_slice(&stream.words);
        let end = words.len() as u32;
        let at = 1 + i * DIRECTORY_STRIDE;
        words[at..at + DIRECTORY_STRIDE].copy_from_slice(&[
            address,
            start,
            vertices,
            end,
            indices,
            u32::from(stream.deforming),
        ]);
    }
    words
}
