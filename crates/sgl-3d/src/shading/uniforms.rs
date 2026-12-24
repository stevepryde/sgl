//! Rust mirrors of uniforms.wgsl: the view and frame data of group 0 and the
//! per-instance object record of group 1.

/// `View::flags`: a static specular probe capture face.
pub(crate) const VIEW_PROBE_CAPTURE: u32 = 1;
/// `DirectionalLight::flags`: the light has the frame's shadow cascades.
pub(crate) const DIRECTIONAL_LIGHT_SHADOW: u32 = 1;
/// `Frame::flags`: the frame has a fog volume to sample (its volumetric fog
/// or its sky's aerial perspective ran); draws fog themselves from it.
pub(crate) const FRAME_FOG: u32 = 1;
/// `Frame::flags`: the backdrop is `backdrop_color`, not the panorama.
pub(crate) const FRAME_BACKDROP_COLOR: u32 = 8;
/// `Frame::flags`: the camera's shadows take one hardware 2×2 tap.
pub(crate) const FRAME_HARDWARE_SHADOW_FILTER: u32 = 32;
/// `Frame::flags`: the dynamic GI volume lights the frame.
pub(crate) const FRAME_DYNAMIC_GI: u32 = 64;
/// `Frame::flags`: the backdrop is the procedural sky (`FrameEnvironment::Sky`):
/// the sky-view table and the lights' discs.
pub(crate) const FRAME_BACKDROP_SKY: u32 = 256;
/// `Frame::flags`: the camera's shadows take the frame-independent soft
/// (PCSS) filter (`Settings::soft_shadows`).
pub(crate) const FRAME_SOFT_SHADOW_FILTER: u32 = 512;
/// `Frame::flags`: the viewer-distance-attenuated ambient floor for
/// sky-occluded interiors is active (`FrameInput::ambient_floor`).
pub(crate) const FRAME_AMBIENT_FLOOR: u32 = 2048;
/// `Frame::flags`: the view's frame applies an HDR effect, so geometry and
/// masked sprites encode their surface mask payload into `MOTION.a`.
pub(crate) const FRAME_HDR_EFFECT_MASK: u32 = 4096;
/// `Object::flags`: a static instance; a moving one has the bit clear.
pub(crate) const OBJECT_STATIC: u32 = 1;
/// `Object::flags`: the main camera draws it (`InstanceState::visible`).
pub(crate) const OBJECT_VISIBLE: u32 = 2;
/// `Object::flags`: the other views show it
/// (`InstanceState::capture_visible`).
pub(crate) const OBJECT_CAPTURE_VISIBLE: u32 = 4;
/// `Object::flags`: it deforms.
pub(crate) const OBJECT_DEFORMING: u32 = 8;
/// `Object::flags`: it has a material override
/// (`Scene::set_instance_material_override`), whose fields its record holds.
pub(crate) const OBJECT_HAS_OVERRIDE: u32 = 16;
/// `Object::flags`: its material override fades it
/// (`MaterialOverride::fades`), so its opaque meshes draw blended.
pub(crate) const OBJECT_OVERRIDE_BLENDED: u32 = 32;
/// `Object::flags`: its pose mirrors, its determinant negative, as its
/// pipeline variant's cull takes it (`object_mirrored`): a vertex's normal
/// and tangent and a fragment's side read the bit, so neither stage takes
/// the pose's determinant (D-180).
pub(crate) const OBJECT_MIRRORED: u32 = 64;
/// An analytic light supplies this instance's glow to diffuse GI.
pub(crate) const OBJECT_NO_GI_EMISSION: u32 = 128;
/// `Object::flags`: its previous pose mirrors, classified by the same CPU
/// determinant check (`object_mirrored`) as its current pose (D-180).
pub(crate) const OBJECT_PREVIOUS_MIRRORED: u32 = 256;
pub(crate) const OBJECT_DDGI: u32 = 1 << 9;

/// `OBJECT_MIRRORED` where `pose` mirrors, else 0: the one test of a pose's
/// mirroring that its object record and its pipeline variant share.
pub(crate) fn object_mirrored(pose: glam::Mat4) -> u32 {
    if pose.determinant() < 0. {
        OBJECT_MIRRORED
    } else {
        0
    }
}

/// One rendered view (`View` in uniforms.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ViewUniform {
    pub view: [[f32; 4]; 4],
    /// Unjittered.
    pub projection: [[f32; 4]; 4],
    /// The jittered projection times the view.
    pub view_projection: [[f32; 4]; 4],
    pub inverse_view_projection: [[f32; 4]; 4],
    /// Unjittered, for motion.
    pub stable_view_projection: [[f32; 4]; 4],
    pub previous_view_projection: [[f32; 4]; 4],
    pub eye: [f32; 3],
    pub mip_bias: f32,
    /// Half the NDC jitter.
    pub jitter: [f32; 2],
    pub viewport: [f32; 2],
    pub flags: u32,
    /// WGSL rounds `View` up to its 16-byte alignment.
    pub padding: u32,
    pub output_size: [f32; 2],
}

/// One directional light (`DirectionalLight` in uniforms.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DirectionalLightUniform {
    /// From a receiver toward the light; any nonzero length.
    pub direction_to_light: [f32; 3],
    /// `DIRECTIONAL_LIGHT_*` bits.
    pub flags: u32,
    pub color: [f32; 3],
    /// Zero for no light.
    pub illuminance: f32,
    /// The scale of its light in the volumetric fog.
    pub fog_energy: f32,
    /// How dark its shadow is, 0..=1.
    pub shadow_opacity: f32,
    /// The tangent of half its angular diameter: the radius of its disc at
    /// unit distance, which sizes its highlights and its rays.
    pub disc_radius: f32,
    /// WGSL rounds `DirectionalLight` up to its 16-byte alignment.
    pub padding: f32,
}

/// The view's first active directional light (`PrimarySun` in primary_sun.wgsl),
/// shared by `FrameUniform` and `HdrEffectFrameUniform`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PrimarySunUniform {
    /// Unit world-space direction toward the light; zero when none reaches the view.
    pub sun_dir: [f32; 3],
    pub _pad0: f32,
    /// Linear RGB normal-incidence illuminance (`color * illuminance`); zero
    /// when none reaches the view.
    pub sun_color: [f32; 3],
    pub _pad1: f32,
}

impl PrimarySunUniform {
    /// Exact IEEE-754 bits of the six primary sun components for shadow-cache
    /// and temporal-invalidation comparisons.
    pub fn bits(self) -> [u32; 6] {
        [
            self.sun_dir[0].to_bits(),
            self.sun_dir[1].to_bits(),
            self.sun_dir[2].to_bits(),
            self.sun_color[0].to_bits(),
            self.sun_color[1].to_bits(),
            self.sun_color[2].to_bits(),
        ]
    }
}

/// The most cascades a directional shadow has (`FRAME_SHADOW_CASCADES` in
/// uniforms.wgsl).
pub(crate) const MAX_SHADOW_CASCADES: usize = 4;

/// One directional shadow cascade (`ShadowCascade` in uniforms.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShadowCascadeUniform {
    pub clip_from_world: [[f32; 4]; 4],
    pub texel_size: f32,
    pub far_bound: f32,
    /// WGSL rounds `ShadowCascade` up to its 16-byte alignment.
    pub padding: [f32; 2],
}

/// What every view of one frame shares (`Frame` in uniforms.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FrameUniform {
    pub directional_lights: [DirectionalLightUniform; 2],
    pub shadow_cascades: [ShadowCascadeUniform; MAX_SHADOW_CASCADES],
    pub hemisphere_sky_color: [f32; 3],
    pub hemisphere_intensity: f32,
    pub hemisphere_ground_color: [f32; 3],
    pub diffuse_environment_yaw: f32,
    pub backdrop_color: [f32; 3],
    pub diffuse_environment_intensity: f32,
    pub mist_thin_color: [f32; 3],
    pub mist_opacity: f32,
    pub mist_dense_color: [f32; 3],
    pub backdrop_yaw: f32,
    pub mist_size: [f32; 2],
    pub mist_drift: [f32; 2],
    pub backdrop_brightness: f32,
    pub reflection_yaw: f32,
    pub reflection_intensity: f32,
    pub elapsed_seconds: f32,
    pub visibility_mask: u32,
    /// `FRAME_*` bits.
    pub flags: u32,
    pub shadow_cascade_count: u32,
    /// Frames since history restarted.
    pub frame_count: u32,
    /// `shading::material::animation_phase` of the frame's time.
    pub animation_phase: f32,
    /// `FrameInput::shadow_softness`, sanitized to finite and nonnegative.
    pub shadow_softness: f32,
    /// Align the array of cascade records to 16 bytes.
    pub padding_cascades: [u32; 2],
    /// Runtime light grid. A zero cell size disables sampling.
    pub grid_origin: [f32; 3],
    pub grid_step: f32,
    pub grid_cell_size: [f32; 3],
    pub grid_padding: u32,
    /// With `FRAME_DYNAMIC_GI`, the scene's dynamic GI cascades, finest
    /// first, and how many of them the frame holds.
    pub dynamic_gi_cascades:
        [crate::shading::dynamic_gi::CascadeUniform; crate::DYNAMIC_GI_MAX_CASCADES],
    pub dynamic_gi_cascade_count: u32,
    /// With `FRAME_AMBIENT_FLOOR`, residual share (`0.0..=1.0`) retained at
    /// and beyond `ambient_floor_far`.
    pub ambient_floor_far_scale: f32,
    /// The last submitted frame's `elapsed_seconds` and `animation_phase`,
    /// which a material's vertex function evaluates motion at; this
    /// frame's after history restarts.
    pub previous_elapsed_seconds: f32,
    pub previous_animation_phase: f32,
    /// The last submitted frame's backdrop panorama yaw, which the sky's
    /// motion turns from; `backdrop_yaw` after history restarts or where
    /// either frame's backdrop is a colour.
    pub previous_backdrop_yaw: f32,
    /// With `FRAME_BACKDROP_SKY`, the camera's distance from the planet's
    /// centre, metres.
    pub sky_camera_radius: f32,
    pub padding_sky: [u32; 2],
    /// With `FRAME_AMBIENT_FLOOR`, viewer-distance-attenuated ambient fill for
    /// sky-occluded interiors (`FrameInput::ambient_floor`): sky and ground
    /// irradiance / PI (pre-multiplied by `intensity / PI`) and near/far
    /// attenuation distances in metres.
    pub ambient_floor_sky: [f32; 3],
    pub ambient_floor_near: f32,
    pub ambient_floor_ground: [f32; 3],
    pub ambient_floor_far: f32,
    /// With `FRAME_BACKDROP_SKY`, each directional light's disc: its
    /// radiance through the air (rgb) and its angular radius (a); black for
    /// a light that is off.
    pub sky_discs: [[f32; 4]; 2],
    /// The view's first active directional light, supplied to `SurfaceContext`
    /// and `EffectContext`.
    pub primary_sun: PrimarySunUniform,
    /// With `FRAME_FOG`, the frame's one fog volume's slices, which draws
    /// sample it by (`shading::fog::FogLayout`).
    pub fog: crate::shading::fog::FogLayout,
}

/// One instance's record (`Object` in uniforms.wgsl), at its index in the
/// scene's object buffer (`scene::objects`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ObjectUniform {
    pub model: [[f32; 4]; 4],
    pub previous_model: [[f32; 4]; 4],
    /// `OBJECT_*` bits.
    pub flags: u32,
    /// A deforming instance's vertices in the scene source: its positions
    /// this frame and in the last submitted frame, and its normals and
    /// tangents (`shading::deformation`). Zero for one that does not deform.
    pub deformed_positions: u32,
    pub previous_positions: u32,
    pub deformed_normals: u32,
    /// Its material override, read only where `OBJECT_HAS_OVERRIDE` is set
    /// (object_override.wgsl): the factor of its meshes' base colour and
    /// alpha, and the light added to what they emit. A record without the
    /// bit, a zeroed one included, is a plain instance's.
    pub override_tint: [f32; 4],
    pub override_emission: [f32; 3],
    /// Per-instance 8-bit surface mask (`Scene::set_instance_effect_mask`),
    /// stored in the low 8 bits with the high 24 bits zero.
    pub effect_mask: u32,
}

/// The camera's view and frame data as last uploaded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameValues {
    pub view: ViewUniform,
    pub frame: FrameUniform,
}
