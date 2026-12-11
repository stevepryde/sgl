//! Host halves of the shared shader structures: `CameraAttribs`
//! (`Shaders/Common/public/BasicStructures.fxh`),
//! `ScreenSpaceReflectionAttribs`
//! (`Shaders/PostProcess/ScreenSpaceReflection/public/ScreenSpaceReflectionStructures.fxh`)
//! and `TemporalAntiAliasingAttribs`
//! (`Shaders/PostProcess/TemporalAntiAliasing/public/TemporalAntiAliasingStructures.fxh`),
//! with the headers' `DEFAULT_VALUE` defaults. All are constant-buffer
//! layouts (`CHECK_STRUCT_ALIGNMENT`: a multiple of 16 bytes).
//!
//! Matrices are stored column by column as `[f32; 16]`. An HLSL matrix row is
//! a WGSL matrix column in this port, so these arrays are the rows of the
//! upstream row-vector matrices: a glam `Mat4::to_cols_array` of the
//! column-vector matrix (see README.md).

/// `BasicStructures.fxh` `CameraAttribs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraAttribs {
    /// Camera world position
    pub f4_position: [f32; 4],
    /// (width, height, 1/width, 1/height)
    pub f4_viewport_size: [f32; 4],

    pub f_near_plane_z: f32,
    /// fNearPlaneZ < fFarPlaneZ
    pub f_far_plane_z: f32,
    pub f_near_plane_depth: f32,
    pub f_far_plane_depth: f32,

    // Tight scene bounds
    pub f_scene_near_z: f32,
    /// fSceneNearZ < fSceneFarZ
    pub f_scene_far_z: f32,
    pub f_scene_near_depth: f32,
    pub f_scene_far_depth: f32,

    /// +1.0 for right-handed coordinate system, -1.0 for left-handed
    pub f_handness: f32,
    pub ui_frame_index: u32,
    pub padding0: f32,
    pub padding1: f32,

    /// Distance to the point of focus
    pub f_focus_distance: f32,
    /// Ratio of the aperture (known as f-stop or f-number)
    pub f_f_stop: f32,
    /// Distance between the lens and the film in mm
    pub f_focal_length: f32,
    /// Sensor width in mm
    pub f_sensor_width: f32,

    /// Sensor height in mm
    pub f_sensor_height: f32,
    /// Exposure adjustment as a log base-2 value.
    pub f_exposure: f32,
    /// TAA jitter
    pub f2_jitter: [f32; 2],

    pub m_view: [f32; 16],
    pub m_proj: [f32; 16],
    pub m_view_proj: [f32; 16],
    pub m_view_inv: [f32; 16],
    pub m_proj_inv: [f32; 16],
    pub m_view_proj_inv: [f32; 16],

    /// Any appliation-specific data
    pub f4_extra_data: [[f32; 4]; 5],
}

impl Default for CameraAttribs {
    fn default() -> Self {
        Self {
            f_focus_distance: 10.0,
            f_f_stop: 5.6,
            f_focal_length: 50.0,
            f_sensor_width: 36.0,
            f_sensor_height: 24.0,
            f_exposure: 0.0,
            ..bytemuck::Zeroable::zeroed()
        }
    }
}

impl CameraAttribs {
    /// Set the near and far clip planes z and depth values.
    ///
    /// fNearZ > fFarZ means that the depth buffer is reversed.
    pub fn set_clip_planes(&mut self, f_near_z: f32, f_far_z: f32) {
        let use_reverse_depth = f_near_z > f_far_z;
        self.f_near_plane_z = if use_reverse_depth { f_far_z } else { f_near_z };
        self.f_far_plane_z = if use_reverse_depth { f_near_z } else { f_far_z };
        self.f_near_plane_depth = if use_reverse_depth { 1.0 } else { 0.0 };
        self.f_far_plane_depth = if use_reverse_depth { 0.0 } else { 1.0 };
        self.f_scene_near_z = self.f_near_plane_z;
        self.f_scene_far_z = self.f_far_plane_z;
        self.f_scene_near_depth = self.f_near_plane_depth;
        self.f_scene_far_depth = self.f_far_plane_depth;
    }
}

/// The uniform the context gives the effects (PROVENANCE.md DFX-9, DFX-70):
/// the current and previous cameras and `curr_clip_to_prev_clip`, the
/// previous camera's view-projection after the inverse of the current one's
/// (`PrevViewProj * CurrViewProjInv`), which carries a current clip
/// position (a depth texel's NDC with w = 1) to the previous camera's clip
/// space in one product. Computed in double precision from the cameras the
/// caller gives `PostFXContext::execute`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameCameraAttribs {
    pub curr: CameraAttribs,
    pub prev: CameraAttribs,
    pub curr_clip_to_prev_clip: [f32; 16],
}

impl FrameCameraAttribs {
    pub fn new(curr: &CameraAttribs, prev: &CameraAttribs) -> Self {
        // Column-major arrays of column-vector matrices (see above):
        // element (row r, column c) is at c * 4 + r.
        let a = prev.m_view_proj.map(f64::from);
        let b = curr.m_view_proj_inv.map(f64::from);
        let curr_clip_to_prev_clip = std::array::from_fn(|i| {
            let (c, r) = (i / 4, i % 4);
            (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum::<f64>() as f32
        });
        Self {
            curr: *curr,
            prev: *prev,
            curr_clip_to_prev_clip,
        }
    }
}

/// `ScreenSpaceReflectionStructures.fxh` `ScreenSpaceReflectionAttribs`.
/// `BOOL` is four bytes, as in the C++ half of `ShaderDefinitions.fxh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScreenSpaceReflectionAttribs {
    /// A bias for accepting hits. Larger values may cause streaks, lower values may cause holes
    pub depth_buffer_thickness: f32,

    /// Regions with a roughness value greater than this threshold won't spawn rays"
    pub roughness_threshold: f32,

    /// The most detailed MIP map level in the depth hierarchy. Perfect mirrors always use 0 as the most detailed level.
    /// At most the hierarchy's top mip, `SSR_DEPTH_HIERARCHY_MAX_MIP` or lower where the viewport's longer side is under 64 pixels (PROVENANCE.md DFX-52); more counts as that mip.
    pub most_detailed_mip: u32,

    /// A boolean to describe the space used to store roughness in the materialParameters texture.
    pub is_roughness_perceptual: i32,

    /// The channel to read the roughness from the materialParameters texture
    pub roughness_channel: u32,

    /// Caps the maximum number of lookups that are performed from the depth buffer hierarchy. Most rays should terminate after approximately 20 lookups.
    /// At most 256, the top of DiligentFX's range (`SSR_MAX_TRAVERSAL_INTERSECTIONS`, PROVENANCE.md DFX-30); more count as 256.
    /// A ray that runs out of lookups before confirming a hit is a miss (PROVENANCE.md DFX-38).
    pub max_traversal_intersections: u32,

    /// This parameter is aimed at reducing noise by modify sampling in the ray tracing stage. Increasing the value increases the deviation from the ground truth but reduces the noise
    pub ggx_importance_sample_bias: f32,

    /// The value controls the kernel size in the spatial reconstruction step. Increasing the value increases the deviation from the ground truth but reduces the noise.
    /// At most 8, the top of DiligentFX's range (`SSR_SPATIAL_RECONSTRUCTION_MAX_RADIUS`, PROVENANCE.md DFX-30); more counts as 8
    pub spatial_reconstruction_radius: f32,

    /// A factor to control the accmulation of history values of radiance buffer. Higher values reduce noise, but are more likely to exhibit ghosting artefacts.
    /// Default 0.95, as Wicked Engine's `ssr_temporalCS` keeps; at 1 the current frame never enters (PROVENANCE.md DFX-49)
    pub temporal_radiance_stability_factor: f32,

    /// A factor to control the accmulation of history values of variance buffer. Higher values reduce noise, but are more likely to exhibit ghosting artefacts
    pub temporal_variance_stability_factor: f32,

    /// This parameter represents the standard deviation in the Gaussian kernel, which forms the spatial component of the bilateral filter
    pub bilateral_cleanup_spatial_sigma_factor: f32,

    /// The parameter is responsible for adjusting the intensity of SSR with time
    pub alpha_interpolation: f32,

    /// How far the effect's far plane lies from the depth buffer's own far
    /// plane (0 with reversed depth, 1 without), in device depth of the
    /// current camera (PROVENANCE.md DFX-71). What lies on or beyond it is
    /// background, which neither reflects nor is reflected. 0, the default,
    /// is the depth buffer's own far plane; a projection without one, such
    /// as SGL3D's infinite reversed-Z, gives near / far for a plane at `far`.
    pub far_plane_depth: f32,

    pub padding0: f32,

    /// The factor of the motion vectors' XY that makes them NDC motion
    /// (current − previous), as
    /// [`TemporalAntiAliasingAttribs::motion_scale`] (PROVENANCE.md DFX-71):
    /// `[1, 1]` (the default) for NDC motion, `[2, -2]` for UV motion
    /// (+y down), such as SGL3D's G-buffer.
    pub motion_scale: [f32; 2],
}

impl Default for ScreenSpaceReflectionAttribs {
    fn default() -> Self {
        Self {
            depth_buffer_thickness: 0.025,
            roughness_threshold: 0.2,
            most_detailed_mip: 0,
            is_roughness_perceptual: 1,
            roughness_channel: 0,
            max_traversal_intersections: 128,
            ggx_importance_sample_bias: 0.3,
            spatial_reconstruction_radius: 4.0,
            temporal_radiance_stability_factor: 0.95,
            temporal_variance_stability_factor: 0.9,
            bilateral_cleanup_spatial_sigma_factor: 0.9,
            alpha_interpolation: 1.0,
            far_plane_depth: 0.0,
            padding0: 0.0,
            motion_scale: [1.0, 1.0],
        }
    }
}

/// `TemporalAntiAliasingStructures.fxh` `TemporalAntiAliasingAttribs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TemporalAntiAliasingAttribs {
    /// The value is responsible for interpolating between the current and previous frame. Increasing the value increases temporal stability but may introduce ghosting
    pub temporal_stability_factor: f32,

    /// If this parameter is set to true, the current frame will be written to the current history buffer without interpolation with the previous history buffer
    pub reset_accumulation: u32,

    pub skip_rejection: u32,

    /// Nonzero when content changed this frame without a motion vector that
    /// describes the change, and the caller marks it nowhere narrower (an
    /// object appeared, departed, was shown or hidden, changed its geometry,
    /// or moved without writing its motion, where the responsive masks do
    /// not mark it). With MOTION_ADAPTIVE_HISTORY, rearms recovery across
    /// the view so newly uncovered zero-motion background does not retain
    /// object history.
    /// Motion the motion vectors carry (a moving object's, deformation's) is
    /// followed per pixel and needs no flag; default is zero.
    pub rigid_object_motion: u32,

    /// Nonzero when the camera moved this frame:
    /// [`TemporalAntiAliasing::camera_moved`](crate::temporal_anti_aliasing::TemporalAntiAliasing::camera_moved)
    /// of the cameras given to the context. With MOTION_ADAPTIVE_HISTORY,
    /// rearms recovery across the view; default is zero.
    pub camera_motion: u32,

    pub padding0: u32,

    /// The factor of the motion vectors' XY that makes them NDC motion
    /// (current − previous), the convention the resolve reads, applied where
    /// it loads them: `[1, 1]` (the default) for NDC motion, `[2, -2]` for
    /// a caller whose motion is UV (current − previous, +y down), such as
    /// SGL3D's G-buffer, which so need not be converted in a pass of its own
    /// (PROVENANCE.md DFX-70). The depth motion in Z and W is read as given.
    pub motion_scale: [f32; 2],
}

impl Default for TemporalAntiAliasingAttribs {
    fn default() -> Self {
        Self {
            temporal_stability_factor: 0.9375,
            reset_accumulation: 0,
            skip_rejection: 0,
            rigid_object_motion: 0,
            camera_motion: 0,
            padding0: 0,
            motion_scale: [1.0, 1.0],
        }
    }
}

// CHECK_STRUCT_ALIGNMENT
const _: () = assert!(size_of::<CameraAttribs>().is_multiple_of(16));
const _: () = assert!(size_of::<FrameCameraAttribs>().is_multiple_of(16));
const _: () = assert!(size_of::<ScreenSpaceReflectionAttribs>().is_multiple_of(16));
const _: () = assert!(size_of::<TemporalAntiAliasingAttribs>().is_multiple_of(16));
