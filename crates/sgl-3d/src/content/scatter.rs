use glam::Mat4;

/// A rigid placement. The pivot for distance fade is the model origin.
#[derive(Clone, Copy, Debug)]
pub struct ScatterInstance {
    /// Affine model-to-world transform in the current render frame.
    pub pose: Mat4,
    /// Immutable input to both material contexts.
    pub shader_data: [f32; 4],
}
impl ScatterInstance {
    /// A placement with zero shader data.
    pub fn new(pose: Mat4) -> Self {
        Self {
            pose,
            shader_data: [0.; 4],
        }
    }
}
