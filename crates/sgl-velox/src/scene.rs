// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-side inputs. No device resources are created by their constructors.

use bytemuck::{Pod, Zeroable};
use wgpu::{RenderPassTimestampWrites, TextureFormat, TextureView};

/// Per-scene direct light budget. All instances share this list.
pub const MAX_POINT_LIGHTS: usize = 64;
/// Maximum local sources injected into the live irradiance volume.
pub const MAX_EMITTERS: usize = 1024;

/// The output view must be single-sampled and match this extent and format.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    /// RGBA8 or BGRA8, linear UNORM or sRGB.
    pub format: TextureFormat,
}

/// Vertex in local metres. Colors are normalized unsigned linear RGBA.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// XYZ tangent, W bitangent handedness.
    pub tangent: [f32; 4],
    pub color: [u16; 4],
}

/// A nonsingular affine placement with orthogonal axes. Nonuniform scale
/// is supported. The columns include translation in the fourth column.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Instance {
    pub transform: [[f32; 4]; 4],
    pub tint: [f32; 4],
}

impl Default for Instance {
    fn default() -> Self {
        Self {
            transform: glam::Mat4::IDENTITY.to_cols_array_2d(),
            tint: [1.; 4],
        }
    }
}

/// Optional game material selector and payload. The default style applies
/// the instance tint to the textured surface. The cutoff also affects casters.
#[derive(Clone, Copy, Debug, Default)]
pub struct Material {
    pub variant: u16,
    pub alpha_cutoff: f32,
    pub parameters: [f32; 2],
}

/// Indexed triangle list with three filterable 2D maps. All views must
/// belong to the renderer device. The caller can drop them after upload.
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Base color (sRGB), tangent normal and packed occlusion/roughness/metallic
    /// (both linear). One-texel maps work for solid colors.
    pub textures: [TextureView; 3],
    pub material: Material,
}

/// Meshes sharing placements and visibility policy. Blended batches draw in
/// input order after opaque geometry and leave destination depth intact.
pub struct Batch {
    pub meshes: Vec<Mesh>,
    pub instances: Vec<Instance>,
    pub blend: bool,
    pub cast_shadows: bool,
    pub reflect: bool,
    /// Optional camera distance in metres. The cutoff includes the bounding
    /// radius scaled by instance height and an animation margin.
    pub max_distance: Option<f32>,
    /// Maximum distance in local metres that the style's `displace` function
    /// moves a vertex from its rest position. Enlarges the culling sphere.
    pub max_displacement: f32,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            meshes: Vec::new(),
            instances: Vec::new(),
            blend: false,
            cast_shadows: true,
            reflect: true,
            max_distance: None,
            max_displacement: 0.,
        }
    }
}

/// Direction towards the sun. Color is linear RGB before scaling by intensity.
#[derive(Clone, Copy, Debug)]
pub struct Sun {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self {
            direction: [-0.5, 1., 0.25],
            color: [1.; 3],
            intensity: 3.,
        }
    }
}

/// A shadowed, narrow accent light. Direction points out of the lamp.
#[derive(Clone, Copy, Debug)]
pub struct SpotLight {
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

/// A local light with a positive finite range and source radius in metres.
#[derive(Clone, Copy, Debug)]
pub struct PointLight {
    pub position: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    /// Weight of the specular response.
    pub specular: f32,
}

/// A small indirect light source. A style can animate its power using phase.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Emitter {
    pub position: [f32; 3],
    pub power: f32,
    pub color: [f32; 3],
    pub phase: f32,
}

/// A horizontal ocean at Y = 0, with reflection and refraction.
pub struct Water {
    /// Filterable 2D shoreline data supplied by the game.
    pub coast: TextureView,
    /// World XZ of the low corner of the dense 96 m square of the wave grid.
    pub origin: [f32; 2],
}

/// Static inputs, consumed during renderer construction. Game asset names,
/// file formats and animation policy are independent of these buffers.
#[derive(Default)]
pub struct Scene<'a> {
    pub batches: Vec<Batch>,
    pub lights: Vec<PointLight>,
    pub emitters: Vec<Emitter>,
    pub sun: Sun,
    pub spot: Option<SpotLight>,
    pub water: Option<Water>,
    /// Optional WGSL style functions in place of [`DEFAULT_STYLE`].
    /// The game supplies functions and constants. Velox owns bindings and
    /// entry points. Game functions are subject to [`crate::SHADER_LOOP_BUDGET`].
    pub style: Option<&'a str>,
}

/// Built-in style and reference signatures for [`Scene::style`].
pub const DEFAULT_STYLE: &str = include_str!("shaders/style.wgsl");

/// Right-handed world in metres with +Y up. Supply a unit, orthogonal basis.
/// Forward points into the scene. The default camera looks along -Z.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    /// Full vertical field of view in radians.
    pub vertical_fov: f32,
    /// Near clipping distance in metres, greater than zero and below
    /// the 3,000 m environment depth.
    pub near: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: [0.; 3],
            right: [1., 0., 0.],
            up: [0., 1., 0.],
            forward: [0., 0., -1.],
            vertical_fov: std::f32::consts::FRAC_PI_3,
            near: 0.05,
        }
    }
}

/// A depth-tested, camera-facing billboard in world space.
#[derive(Clone, Copy, Debug)]
pub struct Sprite {
    pub position: [f32; 3],
    pub kind: u16,
    /// Width and height in metres.
    pub size: [f32; 2],
    /// In-plane rotation in radians.
    pub rotation: f32,
    pub color: [f32; 4],
}

/// How reflective surfaces other than the ocean sample the water view.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reflection {
    /// Receiver height in metres. Also used to project the shared ocean view.
    pub height: f32,
    /// Render another view at this height instead of reusing the ocean view.
    pub separate_view: bool,
}

/// Inputs for one encoded frame. The clock is game time in seconds and may
/// pause or jump. Frames carry no temporal color or depth history.
#[derive(Default)]
pub struct FrameInput<'a> {
    pub camera: Camera,
    pub time: f32,
    pub reflection: Reflection,
    pub sprites: &'a [Sprite],
    /// Brackets the entire encoded frame. Requires `TIMESTAMP_QUERY` only
    /// when supplied. The game owns query resolution and readback.
    pub timestamps: Option<RenderPassTimestampWrites<'a>>,
}
