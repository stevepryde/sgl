//! The effective configuration: what runs, as the renderer resolves it from
//! the settings, the frame and the device (`renderer::effective`). Stages
//! read only this and the frame's authored values.
use super::pipelines::LayerConstants;
use crate::settings::{
    AmbientOcclusionQuality, Antialiasing, ContactShadows, FogQuality, FsrQuality,
    RayTracedShadowQuality, ReflectionMethod, ShadowQuality, SmaaQuality, WorldSpaceReflections,
};
use crate::shading::RayQueryForm;

/// The filter the camera's surfaces take their shadows with
/// (`shadow_filter` in shadow_sampling.wgsl).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ShadowFilter {
    /// One hardware 2×2 comparison tap.
    Hardware,
    /// Castaño's fixed kernel.
    #[default]
    Gaussian,
    /// Frame-independent contact-hardening PCSS widened to each light's
    /// penumbra (`Settings::soft_shadows`).
    Soft,
}

/// Depth of field as a frame runs it: the frame's lens, the focal length
/// its sensor and the camera's vertical field of view give, and the
/// setting's rings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DepthOfFieldFrame {
    /// Metres along the view to the plane in focus.
    pub focus_distance: f32,
    pub f_number: f32,
    /// Metres.
    pub sensor_height: f32,
    /// Metres, below `focus_distance`.
    pub focal_length: f32,
    /// The gather's rings (`Settings::depth_of_field`).
    pub rings: u32,
}

/// The size-affecting choices `View::resize` resolves: what the stages'
/// targets are made for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sizing {
    /// FSR's quality, while FSR3 is the antialiasing chosen for the preset.
    pub fsr: Option<FsrQuality>,
    /// Allocate the bloom chain on resize while bloom is enabled, else 1×1.
    pub bloom_targets: bool,
}

/// The hardware path as the settings and the device resolve it (the
/// architecture's Hardware ray tracing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HardwareRayTracing {
    /// Requested, but the scene permanently omitted ray-query data.
    DisabledByScene,
    /// `Settings::hardware_ray_tracing` is off.
    Off,
    /// It is on, and the device has no ray queries
    /// (`graphics_device::ray_tracing_features`).
    Unsupported,
    /// It is on, and the device traces rays in this form.
    On(RayQueryForm),
}

/// The screen-space reflection method that runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScreenSpace {
    pub method: ReflectionMethod,
    /// Rays traced at half resolution.
    pub half_resolution: bool,
}

/// The perceptual roughness at and above which the frame's traced lobe
/// takes no method's result, and the width of the fade below it
/// (`specular_trace_fade` in specular_lobes.wgsl).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Trace {
    pub cutoff: f32,
    pub fade: f32,
}

/// Ambient occlusion that runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AmbientOcclusion {
    pub quality: AmbientOcclusionQuality,
    /// The frame's search radius in world metres, which XeGTAO's pass
    /// clamps to the radii it takes.
    pub radius: f32,
}

/// What the view's frame draws that marks the temporal masks (Frame item
/// 9, the register's F-15): glow, mist and heat from the frame's input
/// (`renderer::effective::resolve`), the rest from the view's lists once
/// prepare has built them (`stages::transparent::writers`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CompositeDraws {
    /// The camera's blended list holds a blended or transmissive surface.
    pub blended: bool,
    /// The camera's list holds a set of an opaque or masked material whose
    /// shading changes in this frame (`Scene::shading_changes`), or the
    /// view shows a planar reflector's picture: the temporal composition
    /// marks them.
    pub moving_surfaces: bool,
    /// Glow is drawn: the scene holds some and effects draw (a diagnostics
    /// layer).
    pub glow: bool,
    /// A particle box meeting this camera.
    pub particles: bool,
    /// Mist is drawn: the scene holds some, in the frame's atmosphere.
    pub mist: bool,
    /// Heat distortion is drawn: the scene holds some and
    /// `Settings::heat_distortion` is on.
    pub heat: bool,
    /// The camera lists a blended sprite batch, a masked one that changed
    /// or the footprint of one.
    pub sprites: bool,
    /// The camera lists an instance footprint, which the temporal
    /// composition marks (`view::footprints`, the register's M-23).
    pub footprints: bool,
}

impl CompositeDraws {
    /// Whether anything draws that marks the masks.
    pub fn any(self) -> bool {
        self.blended
            || self.moving_surfaces
            || self.glow
            || self.particles
            || self.mist
            || self.heat
            || self.sprites
            || self.footprints
    }
}

/// The shadow maps a view's frame draws: each map something in the frame
/// reads (`renderer::effective::shadow_maps`, the architecture's
/// Ray-traced shadows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowMapDraws {
    /// The directional light's cascades.
    pub directional: bool,
    /// The local-light atlas's faces.
    pub local: bool,
}

impl ShadowMapDraws {
    /// Every map, as a frame draws them until it knows what reads them.
    pub const ALL: Self = Self {
        directional: true,
        local: true,
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Effective {
    /// The antialiasing in effect: the settings' choice for the preset, TAA
    /// where FSR is chosen but not running.
    pub antialiasing: Antialiasing,
    pub taa: bool,
    pub fsr: bool,
    /// The frame binds the temporal masks: while TAA or FSR runs and
    /// something marks them in the view's frame (`composite`, Frame
    /// item 9), settled once prepare has built the view's lists
    /// (`renderer::effective::temporal_masks`); false before.
    pub temporal_masks: bool,
    /// Post's RCAS sharpness in 0..=1, while it sharpens the frame.
    pub sharpness: Option<f32>,
    /// DiligentFX's post-effect context runs: for TAA, and for Crystal SSR.
    pub post_fx: bool,
    /// The shadow maps' sizes.
    pub shadow_quality: ShadowQuality,
    /// The camera's shadow filter: the quality's, for the antialiasing.
    pub shadow_filter: ShadowFilter,
    pub ambient_occlusion: Option<AmbientOcclusion>,
    pub screen_space: Option<ScreenSpace>,
    /// The cutoff and fade under which a surface's traced lobe takes the
    /// frame's method result: the screen-space method's while it runs, and
    /// the selected method's while the view shows a planar reflector's
    /// picture, which fills that result (the architecture's Frame, "Planar
    /// reflections"), whether or not the method runs.
    pub trace: Option<Trace>,
    /// What world-space rays reach where they fill the screen-space
    /// method's misses: Off without a method.
    pub world_space: WorldSpaceReflections,
    /// The hardware path: while it is on, the scene keeps its acceleration
    /// structures, built on the frames that trace rays, whose rays then
    /// trace through them.
    pub hardware_ray_tracing: HardwareRayTracing,
    /// Ray-traced shadows: the setting is on and hardware ray tracing is
    /// in effect, so the frame traces rays. Once the frame knows whether
    /// its rays trace in hardware and its slots hold a light, it is whether
    /// the ray-traced shadow stage runs (`renderer::effective::shadow_stages`),
    /// and the opaque stage then takes its two-pass form, whose G-buffer
    /// the stage reads.
    pub ray_traced_shadows: bool,
    /// How the ray-traced shadow stage denoises, while it runs: the
    /// setting resolved for the preset, Low or High.
    pub ray_traced_shadow_quality: RayTracedShadowQuality,
    /// Contact shadows' reach, never `Off`: the setting is not `Off` and the
    /// camera's projection is a perspective one. Once the frame knows its
    /// shadowed directional light and whether the ray-traced shadow stage
    /// runs, it is whether the contact shadow stage runs: a directional
    /// light holds the frame's cascades above the shadow-opacity cutoff and
    /// the ray-traced shadow stage does not run
    /// (`renderer::effective::shadow_stages`), between the opaque stage's
    /// depth and lighting parts in either form.
    pub contact_shadows: Option<ContactShadows>,
    pub water_caustics: crate::settings::CausticsQuality,
    /// The shadow maps the frame draws: every one until the frame knows
    /// what reads them, then those something reads
    /// (`renderer::effective::shadow_maps`).
    pub shadow_maps: ShadowMapDraws,
    /// The receiver pass runs: the scene holds a blended receiver of
    /// screen-space reflections, and a screen-space method, TAA, FSR, the
    /// HDR effect, depth of field or motion blur reads the surface it draws.
    pub receivers: bool,
    /// At least one shown picture belongs to a transmitting surface.
    pub planar_receivers: bool,
    pub waterline: Option<crate::WaterMedium>,
    /// The opaque stage takes its fused form, a depth prepass and the
    /// G-buffer and lighting in one pass at its depth: the device has the
    /// attachments, unless the ray-traced shadow stage, which reads the
    /// G-buffer, runs between them.
    pub fused: bool,
    /// The camera culls occlusion in two phases, the opaque stage's depth
    /// part in two: `Settings::occlusion_culling` on a device with the
    /// pyramid's storage textures, while the camera culls against its view.
    pub occlusion_culling: bool,
    /// The scene's point and spot lights render (a diagnostics layer).
    pub local_lights: bool,
    /// The volumetric fog runs, at this quality, and every draw fogs from
    /// its volume: the frame's atmosphere, with a medium (a density or fog
    /// volumes) the volume can hold, seen by a `perspective` camera.
    pub fog: Option<FogQuality>,
    /// Current textured media to inject when the fog runs.
    pub fog_fields: bool,
    /// The fog filters its froxels before it integrates them, while it runs.
    pub fog_filter: bool,
    /// The air's aerial perspective is in effect: the frame's environment
    /// is a procedural sky whose `Sky::aerial_perspective` is above 0, seen
    /// by a perspective camera. The sky stage computes its aerial volume and
    /// the fog's integration composes it into the frame's one fog volume,
    /// whether or not the fog runs.
    pub aerial_perspective: bool,
    /// The most rays a probe of the dynamic GI volume traces, while it
    /// runs: the scene holds a volume and `Settings::dynamic_gi` is not Off.
    pub dynamic_gi: Option<u32>,
    /// The camera's opaque lighting leaves the dynamic GI cascades' light to
    /// reflection source completion, which samples them once a pixel
    /// (`stages::reflections::source`): dynamic GI runs (`dynamic_gi`), the
    /// scene holds a volume and `DisabledLayers::deferred_gi` is clear.
    pub deferred_gi: bool,
    /// The transparent stage draws the volume layers where the camera's
    /// blended list holds a material whose shader reads its volume path:
    /// `Settings::volume_paths` on a device of the Extended binding tier.
    pub volume_paths: bool,
    pub bloom: bool,
    /// The frame applies the HDR effect its input names, which the scene
    /// holds (`stages::hdr_effect`).
    pub hdr_effect: bool,
    /// Depth of field's lens and gather, while it runs: the setting is on,
    /// the camera is `perspective`'s and the frame's lens is valid.
    pub depth_of_field: Option<DepthOfFieldFrame>,
    /// The share of each pixel's motion that motion blur spreads it over:
    /// the authored shutter scaled by the setting, while positive.
    pub motion_blur: Option<f32>,
    /// What draws onto the composite and marks the temporal masks.
    pub composite: CompositeDraws,
    /// The camera culls against its view (a diagnostics layer).
    pub culling: bool,
    /// SMAA may run (a diagnostics layer).
    pub smaa: bool,
    /// SMAA's preset, where it runs.
    pub smaa_quality: SmaaQuality,
    pub tone_mapping: crate::settings::ToneMapping,
    pub upscaling: crate::settings::Upscaling,
    /// Material samplers' `anisotropy_clamp`.
    pub anisotropy: u16,
    /// The geometry pipelines' constants (diagnostics layers).
    pub layers: LayerConstants,
    /// Source completion adds environment and probe specular (a
    /// diagnostics layer, compiled into its pipelines).
    pub source_environment: bool,
    /// The numerical frame probe observes this frame.
    #[cfg(feature = "diagnostics")]
    pub frame_probe: bool,
    /// The dynamic GI stage observes this frame, while it runs.
    #[cfg(feature = "diagnostics")]
    pub dynamic_gi_observation: bool,
    #[cfg(feature = "diagnostics")]
    pub ray_observation: bool,
    /// Tone mapping writes a target before presentation, for diagnostics.
    pub capture_tone_target: bool,
    /// Source completion keeps the deferred dynamic GI light, for
    /// diagnostics, while `deferred_gi`.
    pub capture_dynamic_gi_light: bool,
    /// The camera's opaque lighting writes `targets.source_id`: while
    /// world-space reflections run, the frame probe observes the frame or
    /// `Diagnostics::capture_source_id` asks for it.
    pub source_id: bool,
}

impl Effective {
    /// The frame's one fog volume's slices while it has one (`FRAME_FOG`):
    /// the fog's, over `input`'s fog length, while the fog runs, and the
    /// aerial slices while aerial perspective is in effect.
    pub fn fog_layout(&self, input: &crate::FrameInput) -> Option<crate::shading::fog::FogLayout> {
        let fog = self
            .fog
            .map(|quality| (quality.volume().1, input.fog.length));
        (fog.is_some() || self.aerial_perspective)
            .then(|| crate::shading::fog::FogLayout::new(fog, self.aerial_perspective))
    }

    /// Whether the camera's primary draws keep every mesh's base level:
    /// while rays leave its surfaces, world-space reflections' or ray-traced
    /// shadows', which trace the base level alone (the
    /// architecture's *Primary ray receivers*). Ray-traced shadows count
    /// while they are in effect, as prepare and the outline read it before
    /// the frame narrows them to whether a light holds a slot
    /// (`renderer::effective::shadow_stages`), so a light that takes or
    /// leaves a slot switches no level (the register's M-13).
    /// Offline samples always use the same highest detail across the shutter.
    pub fn base_primary_geometry(&self, history: &super::history::HistoryFrame) -> bool {
        history.capture.is_some()
            || self.world_space != WorldSpaceReflections::Off
            || self.ray_traced_shadows
    }
}
