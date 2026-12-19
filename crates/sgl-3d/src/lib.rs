//! Caller-driven 3D rendering for SGL, native and in the browser (WASM +
//! WebGPU). Games own composition, simulation and content.
#![deny(unsafe_code)]
mod content;
pub(crate) mod counters;
#[cfg(any(test, feature = "diagnostics"))]
pub mod diagnostics;
mod frame_input;
pub mod graphics_device;
pub mod readback;
mod renderer;
mod scene;
pub mod settings;
mod shading;
mod stages;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod test_support;
pub mod timing;
mod view;

pub use content::baked_specular_probe::{
    BakedSpecularProbe, ProbeError, SpecularProbeBox, SpecularProbeRadiance, SpecularProbeTexels,
};
pub use content::decal::Decal;
pub use content::dynamic_gi::{DYNAMIC_GI_MAX_CASCADES, DynamicGiVolume};
pub use content::hdr_effect::HdrEffect;
pub use content::identity::{
    DecalId, DecalImageId, EnvironmentId, GlowShaderId, HdrEffectId, InstanceId, LightId,
    LiveSpecularProbeId, MaterialId, ModelId, ParticlePoolId, PlanarReflectorId, RenderTextureId,
    ScatterId, SelectionId, ShaderId, ShaderResourceId, SkyLayerId, SpriteBatchId, SpriteImageId,
};
pub use content::instance::{InstanceState, Mobility};
pub use content::light::{Light, LightCookie, LightShape};
pub use content::light_grid::{LightCell, LightGrid};
pub use content::lighting::{
    AmbientFloor, Backdrop, DirectionalLight, DirectionalShadow, EnvironmentLight,
    FrameEnvironment, HemisphereLight, Mist, Sky, SkyLayer,
};
pub use content::live_specular_probe::{LiveSpecularProbe, ProbeRefresh, ProbeRefreshPace};
pub use content::material::{
    AlphaMode, DetailProjection, MaterialOutline, MaterialOverride, MicroDetail, NormalLayer,
    SurfaceMaterial, ToonShading, Wetness,
};
pub use content::model::{AssetIds, ModelMesh};
pub use content::ocean::Ocean;
pub use content::outline::Outline;
pub use content::particles::{
    ParticleAtlas, ParticleAtlasMode, ParticleBlend, ParticleBurst, ParticlePool,
};
pub use content::planar_reflector::PlanarReflector;
pub use content::render_texture::RenderTexture;
pub use content::scatter::ScatterInstance;
pub use content::shader::{MaterialShader, ShaderProgram, ShaderSource};
pub use content::spring_bones::{ColliderGroup, Spring, SpringJoint, SpringSystem};
pub use content::transient::{FogField, FogVolume};
pub use content::{
    animation, asset, baked_specular_probe, deformation, environment, geometry, spring_bones,
};
pub use frame_input::{
    AgxLook, AutoExposure, BloomParameters, Camera, ColorGrading, ColorGradingGlobal,
    ColorGradingSection, CompensationCurve, CompensationCurveError, DepthOfFieldParameters,
    Exposure, Fog, FrameInput, LocalExposure, MeteringMask, MotionBlurParameters, perspective,
};
pub use glam;
pub use readback::{OutputFrame, ReadbackError, read_output_texture_async};
#[cfg(not(target_arch = "wasm32"))]
pub use readback::{capture_output_texture, read_output_texture};
pub use renderer::capture::{CaptureSession, CapturedFrame, WarmupError};
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use renderer::test_frame::TestRenderer;
pub use renderer::{
    Compilation, CompileError, CompileJob, PlanarReflectionStats, Renderer, View, ViewError,
    ViewFrame, ViewOutput,
};
pub use scene::caustics::WaterCaustics;
pub use scene::light_grid::PreparedLightRegion;
pub use scene::ray_emission::bake::RayEmissionId;
pub use scene::rays::acceleration::RayTracingStats;
pub use scene::rays::displaced::RayDisplacement;
pub use scene::scatter::ScatterBatch;
pub use scene::shader_resources::ShaderResource;
pub use scene::water::{WaterField, WaterImpulse, WaterSample};
pub use scene::water_medium::WaterMedium;
pub use scene::{PreparedModel, PreparedModelOptions, RayData, Scene, SceneError, SceneOptions};
pub use settings::ToneMapping;
pub use stages::shadows::local::LocalShadowStats;
pub use view::capture::{Aperture, CaptureRequest, CaptureSample};
pub use view::draw_list::GeometryStats;

/// Caller-authored spatial mesh alternatives, bounded in primary-camera
/// pixels (`Scene::set_mesh_lods`).
pub mod lod {
    pub use crate::content::lod::MeshLod;
    pub use crate::shading::culling::MAX_MESH_LODS;
}
/// Textured world-space sprites (`Scene::add_sprite_batch`).
pub mod sprite {
    pub use crate::content::sprite::{
        Sprite, SpriteBatch, SpriteBlend, SpriteFacing, SpriteRegion, SpriteSizing,
    };
}
/// Caller-authored transient triangles and lines.
pub mod effects {
    pub use crate::content::transient::{
        Glow, GlowBatch, GlowBlend, GlowKind, GlowProfile, GlowShader,
    };
}
/// Shader source, parameter layouts, validation errors and limits for
/// game shaders, sky layers and HDR effects.
pub mod shader {
    pub use crate::content::shader::{
        ForbiddenItem, HDR_EFFECT_PARAMS_MAX_BYTES, MaterialShader, SHADER_LOOP_BUDGET,
        SHADER_PARAMS_MAX_BYTES, SKY_LAYER_PARAMS_MAX_BYTES, ShaderError, ShaderParamField,
        ShaderParamsLayout, ShaderSource,
    };
}
/// Caller-authored heat shimmer geometry.
pub mod heat_distortion {
    pub use crate::content::transient::{HeatDistortion, MAX_DISPLACEMENT_PIXELS, MAX_VERTICES};
}
