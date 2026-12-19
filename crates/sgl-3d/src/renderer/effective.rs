//! The settings, the frame and the device resolved into the effective
//! configuration (`view::effective`): once per frame, and the size-affecting
//! choices at `View::resize`.
use crate::scene::RayData;
use crate::settings::{
    AmbientOcclusionQuality, Antialiasing, ContactShadows, DynamicGiQuality, FogQuality,
    ReflectionMethod, RenderPreset, SceneResolution, ScreenSpaceReflections, Settings,
    ShadowQuality, Sharpening, Upscaling, WorldSpaceReflections,
};
use crate::shading::RayQueryForm;
use crate::shading::bind::BindingTier;
use crate::shading::gbuffer::GBufferTargets;
use crate::stages::reflections::velvet;
use crate::view::effective::CompositeDraws;
use crate::view::effective::{
    AmbientOcclusion, Effective, HardwareRayTracing, ScreenSpace, ShadowFilter, ShadowMapDraws,
    Sizing, Trace,
};
use crate::view::pipelines::LayerConstants;
use crate::{FrameInput, Scene};

pub(super) fn gbuffer_targets(scene: &Scene, source_id: bool) -> GBufferTargets {
    let counts = &scene.materials.counts;
    GBufferTargets {
        coated: counts.holds_clearcoat(),
        anisotropy: counts.holds_anisotropy(),
        source_id,
    }
}

/// `effective` for a frame whose rays trace in hardware where `hardware`
/// and whose shadowed lights are `lights`: the ray-traced shadow stage runs
/// where the setting asks for it, the rays trace in hardware and a slot
/// holds a light; the contact shadow stage runs where the setting asks for
/// it, a directional light holds the frame's cascades and the ray-traced
/// shadow stage does not run, whose rays resolve contact already. Either
/// runs between the opaque stage's depth and lighting parts; the opaque
/// stage takes its two-pass form while the ray-traced shadow stage runs,
/// which reads the G-buffer.
pub(super) fn shadow_stages(
    effective: Effective,
    hardware: bool,
    lights: &crate::stages::shadows::traced::slots::SlotLights,
) -> Effective {
    let ray_traced_shadows = effective.ray_traced_shadows && hardware && !lights.is_empty();
    let contact_shadows = effective
        .contact_shadows
        .filter(|_| lights.directional.is_some() && !ray_traced_shadows);
    Effective {
        ray_traced_shadows,
        contact_shadows,
        fused: effective.fused && !ray_traced_shadows,
        ..effective
    }
}

/// What reads a view's shadow maps in its frame besides the camera's opaque
/// surfaces, the fog and world-space ray hits, which `Effective` holds
/// (`shadow_maps`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MapReaders {
    /// The fog takes the cascades' light: the directional slot's light
    /// scatters in the medium, its fog energy above the cutoff at which the
    /// injection leaves a light out, shadow lookup and all
    /// (`stages::fog::ENERGY_CUTOFF`). The fog samples the cascades for no
    /// other light.
    pub fog_cascades: bool,
    /// The camera's blended list holds a surface: blended surfaces take
    /// every light's shadow from the maps.
    pub blended: bool,
    /// A material passes diffuse light through
    /// (`Counts::holds_diffuse_transmission`): a camera surface's other
    /// side takes its shadow from the maps.
    pub transmission: bool,
    /// A planning pass, which plans the maps' programs for the frames that
    /// read them.
    pub planning: bool,
}

/// `effective`, as `shadow_stages` narrowed it, for a frame whose
/// ray-traced shadow stage gives its mask to the lighting pass where
/// `traced` (its rays trace in hardware), whose slots hold `lights`, and
/// whose other readers are `readers`: the frame draws a map unless the mask
/// holds every light the camera's opaque surfaces take from it and nothing
/// else reads it this frame: no fog (for the cascades, none that takes
/// their light, `MapReaders::fog_cascades`), no world-space ray hits, no
/// blended surface, no surface that passes diffuse light through. Live probes
/// draw their own shadows. The cascades are the directional slot's
/// light's. Count every eligible local light before atlas placement:
/// any beyond the slot budget still need a map.
pub(super) fn shadow_maps(
    effective: Effective,
    traced: bool,
    lights: &crate::stages::shadows::traced::slots::SlotLights,
    readers: MapReaders,
) -> Effective {
    let masked = traced && effective.ray_traced_shadows;
    let fog = effective.fog.is_some();
    let read = effective.world_space != WorldSpaceReflections::Off
        || readers.blended
        || readers.transmission
        || readers.planning;
    let local_slots = crate::shading::shadow_mask::RT_SHADOW_LIGHTS - 1;
    Effective {
        shadow_maps: ShadowMapDraws {
            directional: !masked
                || lights.directional.is_none()
                || read
                || (fog && readers.fog_cascades),
            local: !masked || lights.local.len() > local_slots || read || fog,
        },
        ..effective
    }
}

/// `effective` for a view's frame whose draws that mark the temporal masks
/// are `composite`, which prepare's lists settle
/// (`stages::transparent::writers`): the frame binds them where TAA or FSR
/// runs and anything marks them (the register's F-15). An FSR dispatch
/// without them reads its own zero default.
pub(super) fn temporal_masks(effective: Effective, composite: CompositeDraws) -> Effective {
    Effective {
        composite,
        temporal_masks: (effective.taa || effective.fsr)
            && (composite.any() || effective.waterline.is_some()),
        ..effective
    }
}

fn bloom(settings: &Settings) -> bool {
    settings.bloom.enabled(settings.preset) && !settings.diagnostics_in_effect().disable.bloom
}

/// The size-affecting choices of `settings`.
pub(super) fn sizing(settings: &Settings) -> Sizing {
    Sizing {
        fsr: settings
            .antialiasing
            .resolve(settings.preset)
            .is_fsr()
            .then_some(settings.fsr_quality.resolve(settings.preset)),
        bloom_targets: bloom(settings),
    }
}

/// The scene size for an output of `size` at `device_scale` physical
/// pixels per logical pixel, under the preset and scene resolution.
pub(super) fn scene_size(
    size: [u32; 2],
    preset: RenderPreset,
    resolution: SceneResolution,
    device_scale: f32,
) -> [u32; 2] {
    let scale = match resolution {
        SceneResolution::Preset => {
            let cap = match preset {
                RenderPreset::Low => 1.,
                RenderPreset::Medium => 1.5,
                RenderPreset::High => 1.75,
            };
            (cap / device_scale.max(1.)).min(1.)
        }
        SceneResolution::Hd => (1280. / size[0].max(1) as f32)
            .min(720. / size[1].max(1) as f32)
            .min(1.),
        SceneResolution::FullHd => (1920. / size[0].max(1) as f32)
            .min(1080. / size[1].max(1) as f32)
            .min(1.),
        SceneResolution::Full => 1.,
        SceneResolution::ThreeQuarter => 0.75,
        SceneResolution::Half => 0.5,
    };
    size.map(|x| ((x as f32 * scale).floor() as u32).max(1))
}

/// The antialiasing that runs for `settings`: their choice resolved for the
/// preset, with TAA where FSR is chosen but not `fsr_running`. The saved
/// choice is unchanged.
pub(super) fn antialiasing(settings: &Settings, fsr_running: bool) -> Antialiasing {
    match settings.antialiasing.resolve(settings.preset) {
        Antialiasing::Fsr3 if !fsr_running => Antialiasing::Taa,
        other => other,
    }
}

/// The volumetric fog and mist run: the setting, the frame's atmosphere and
/// the diagnostics layer.
pub(super) fn atmosphere(settings: &Settings, input: &FrameInput) -> bool {
    settings.atmosphere && input.atmosphere && !settings.diagnostics_in_effect().disable.atmosphere
}

/// How far from the eye the froxel volume reaches: `length` of view depth
/// along the frame's farthest corner ray, past which `Fog::start` leaves the
/// frame's medium out of every froxel.
fn fog_reach(length: f32, projection: glam::Mat4) -> f32 {
    let [scale_x, scale_y, offset_x, offset_y] = crate::shading::fog::froxel_projection(projection);
    let x = (1. + offset_x.abs()) / scale_x;
    let y = (1. + offset_y.abs()) / scale_y;
    length * (1. + x * x + y * y).sqrt()
}

/// The volumetric fog's quality while it runs: with the frame's atmosphere,
/// a medium (a positive density starting within the volume's reach, or the
/// scene's `fog_volumes`), a volume of
/// positive, finite length, and a `perspective` camera (`perspective`),
/// whose clip w is view depth, which the froxels' slices and reprojection
/// take. Without a medium there is nothing to fog, and the frame is as it
/// would be with the fog run.
fn fog(
    settings: &Settings,
    input: &FrameInput,
    fog_volumes: bool,
    perspective: bool,
) -> Option<FogQuality> {
    let fog = input.fog;
    let reach = fog_reach(fog.length, input.camera.projection);
    let medium = (fog.density > 0. && fog.effective_start() < reach) || fog_volumes;
    let volume = fog.length.is_finite() && fog.length > 0.;
    (atmosphere(settings, input) && medium && volume && perspective)
        .then_some(settings.fog_quality.resolve(settings.preset))
}

/// Whether the air's aerial perspective is in effect: under a procedural
/// sky whose `aerial_perspective` is above 0, seen by a `perspective` camera,
/// the fog's own requirement. It is independent of `FrameInput::atmosphere`
/// and `Settings::atmosphere`, which are the fog's and the mist's.
fn aerial_perspective(input: &FrameInput, perspective: bool) -> bool {
    let crate::FrameEnvironment::Sky(sky) = &input.environment else {
        return false;
    };
    perspective && sky.resolved().aerial_perspective > 0.
}

/// Motion blur's shutter: the frame's authored one scaled by the setting,
/// while that is positive and finite. It also needs `perspective`'s
/// projection, whose depth it linearises.
fn motion_blur(settings: &Settings, input: &FrameInput) -> Option<f32> {
    let shutter = input.motion_blur.shutter_angle * settings.motion_blur.shutter_scale();
    (shutter.is_finite() && shutter > 0.).then_some(shutter)
}

/// Post's sharpness while the setting sharpens a frame of `antialiasing`,
/// the antialiasing in effect: within AMD's 0..=1, NaN as the least.
/// `Preset` sharpens at Medium and High, and at Low only where FSR is the
/// antialiasing in effect or `Settings::upscaling` is on.
fn sharpness(settings: &Settings, antialiasing: Antialiasing) -> Option<f32> {
    let sharpening = match settings.sharpening {
        Sharpening::Off => false,
        Sharpening::On => true,
        Sharpening::Preset => {
            settings.preset != RenderPreset::Low
                || antialiasing.is_fsr()
                || settings.upscaling == Upscaling::On
        }
    };
    let sharpness = settings.sharpness;
    sharpening.then(|| {
        if sharpness.is_nan() {
            0.
        } else {
            sharpness.clamp(0., 1.)
        }
    })
}

/// The effective configuration of a first frame from a `perspective` camera
/// with `FrameInput::new`'s values and a scene with no fog volumes or
/// receivers: what `Renderer::new` builds stages for, so that such a frame
/// finds their pipelines built. `device` is as for `resolve`.
pub(super) fn first_frame(settings: &Settings, device: Device) -> Effective {
    let camera = crate::Camera {
        view: glam::Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: glam::Vec3::ZERO,
    };
    let effective = resolve(
        settings,
        &FrameInput::new(camera),
        SceneContent::default(),
        device,
    );
    without_blended_receivers(
        effective,
        matches!(effective.hardware_ray_tracing, HardwareRayTracing::On(_)),
    )
}

/// Resolve against the receivers actually drawn. Hardware availability
/// can fall back to portable if allocating the TLAS failed.
pub(super) fn reflection_path(effective: Effective, hardware: bool) -> Effective {
    if effective.receivers {
        effective
    } else {
        without_blended_receivers(effective, hardware)
    }
}

/// The view's configuration if its blended list holds no reflection receiver.
/// Keep the selected lobe cutoff and fade, world reach and source identity.
pub(super) fn without_blended_receivers(mut effective: Effective, hardware: bool) -> Effective {
    if hardware && effective.world_space == WorldSpaceReflections::All {
        effective.screen_space = None;
        effective.post_fx = effective.taa;
    }
    effective
}

/// What the renderer's device runs that the effective configuration
/// follows.
#[derive(Clone, Copy)]
pub(super) struct Device {
    /// FSR3's context runs on it.
    pub fsr_running: bool,
    /// It has the fused pass's attachments.
    pub fused_supported: bool,
    /// It binds the depth pyramid's storage textures.
    pub occlusion_supported: bool,
    /// It traces rays in hardware, in this form
    /// (`scene::rays::acceleration::supported`, `DeviceRayForm::form`).
    pub ray_queries: Option<RayQueryForm>,
    /// Device tier for the blended volume layers.
    pub tier: BindingTier,
}

/// Both binding tiers honour dynamic GI when the scene supplies ray data.
pub(super) fn dynamic_gi(settings: &Settings, ray_data: RayData) -> DynamicGiQuality {
    match ray_data {
        RayData::Disabled => DynamicGiQuality::Off,
        RayData::Enabled => settings.dynamic_gi.resolve(settings.preset),
    }
}

/// `Settings::volume_paths` on a device of `tier`: the setting on the
/// Extended binding tier, which alone binds the volume layers, else off.
/// The saved choice is unchanged.
pub(super) fn volume_paths(settings: &Settings, tier: BindingTier) -> bool {
    settings.volume_paths && tier == BindingTier::Extended
}

/// What a frame's scene holds that its effective configuration follows.
#[derive(Clone, Copy, Default)]
pub(super) struct SceneContent {
    pub capture: bool,
    pub ray_data: RayData,
    pub fog_volumes: bool,
    pub fog_fields: bool,
    /// A blended receiver of screen-space reflections.
    pub receivers: bool,
    /// A dynamic GI volume.
    pub dynamic_gi_volume: bool,
    /// Glow, mist and heat distortion to draw.
    pub glow: bool,
    pub particles: bool,
    pub mist: bool,
    pub heat: bool,
    /// A planar reflector's surface the view shows in this frame, which
    /// the frame adds (`renderer::reflected`).
    pub planar: bool,
    pub planar_receivers: bool,
    /// The frame's input names an HDR effect the scene holds.
    pub hdr_effect: bool,
}

impl SceneContent {
    pub fn of(scene: &crate::Scene, input: &FrameInput) -> Self {
        Self {
            capture: false,
            ray_data: scene.ray_data(),
            fog_volumes: !scene.transient.fog_volume_corners.is_empty(),
            fog_fields: !scene.transient.fog_fields.is_empty(),
            receivers: scene.materials.counts.holds_receivers(),
            dynamic_gi_volume: scene.dynamic_gi[0].is_some(),
            glow: scene.transient.glow_count > 0,
            particles: !scene.particles.is_empty(),
            mist: !scene.transient.mist_positions.is_empty(),
            heat: scene.transient.heat_count > 0,
            planar: false,
            planar_receivers: false,
            hdr_effect: scene.applied_hdr_effect(input.hdr_effect).is_some(),
        }
    }
}

/// The perceptual roughness at which `method` stops tracing and the width
/// of the fade below it: Crystal's DiligentFX `RoughnessThreshold`, fading
/// over the last 0.05 as Bevy's SSR fades out; Velvet's Hydrogent limit
/// and Godot forward-pass fade width.
fn trace_cutoff(method: ReflectionMethod) -> (f32, f32) {
    match method {
        ReflectionMethod::Crystal => (
            crate::view::post_fx::ssr_attribs().roughness_threshold,
            0.05,
        ),
        ReflectionMethod::Velvet => (velvet::ROUGHNESS_CUTOFF, velvet::ROUGHNESS_FADE),
    }
}

/// The effective configuration of a frame of a scene holding `content` on
/// a device that runs what `device` says.
pub(super) fn resolve(
    settings: &Settings,
    input: &FrameInput,
    content: SceneContent,
    device: Device,
) -> Effective {
    let Device {
        fsr_running,
        fused_supported,
        occlusion_supported,
        ray_queries,
        tier,
    } = device;
    let preset = settings.preset;
    let diagnostics = settings.diagnostics_in_effect();
    let disable = diagnostics.disable;
    let p = input.camera.projection.to_cols_array_2d();
    let perspective = crate::frame_input::is_perspective(input.camera.projection);
    let ao_quality = settings.ambient_occlusion.resolve(preset);
    // Capture bakes a subpixel and lens shift into the reversed-Z
    // perspective projection. XeGTAO removes both in its ray reconstruction.
    let ambient_occlusion = (ao_quality != AmbientOcclusionQuality::Off
        && perspective
        && (content.capture || (p[2][0] == 0. && p[2][1] == 0.))
        && p[2][2] >= 0.
        && p[3][2] > 0.)
        .then_some(AmbientOcclusion {
            quality: ao_quality,
            radius: input.ambient_occlusion_radius,
        });
    // DiligentFX's and FSR's camera inputs are for `perspective`'s
    // infinite reversed-Z projection; with other cameras SSR is off and
    // SMAA replaces TAA, and FSR's render-size frame is presented as it
    // is.
    let post_fx_camera = perspective && p[2][2] == 0. && p[3][2] > 0.;
    let antialiasing = antialiasing(settings, fsr_running);
    let taa = antialiasing == Antialiasing::Taa && !disable.taa && post_fx_camera;
    let fsr = antialiasing.is_fsr() && !disable.fsr && post_fx_camera;
    let screen_space = match settings.screen_space_reflections.resolve(preset) {
        _ if !post_fx_camera => None,
        ScreenSpaceReflections::Off => None,
        ScreenSpaceReflections::Half => Some(true),
        ScreenSpaceReflections::Full => Some(false),
        ScreenSpaceReflections::Preset => unreachable!("resolved above"),
    }
    .map(|half_resolution| ScreenSpace {
        method: settings.reflection_method,
        half_resolution,
    });
    // A planar picture fills the method's result under the selected
    // method's cutoff, whether or not that method runs.
    let trace = (screen_space.is_some() || content.planar).then(|| {
        let (cutoff, fade) = trace_cutoff(settings.reflection_method);
        Trace { cutoff, fade }
    });
    // DiligentFX's SSR shares TAA's post-effect context.
    let crystal = screen_space.is_some_and(|ssr| ssr.method == ReflectionMethod::Crystal);
    let shadow_quality = settings.shadow_quality.resolve(preset);
    // The camera's shadow filter: Godot's hard tap at Low; at High, the
    // frame-independent soft (PCSS) filter with soft shadows, else Castaño's
    // Gaussian, regardless of antialiasing mode.
    let shadow_filter = match shadow_quality {
        ShadowQuality::Low => ShadowFilter::Hardware,
        ShadowQuality::High if settings.soft_shadows.enabled(preset) => ShadowFilter::Soft,
        ShadowQuality::High => ShadowFilter::Gaussian,
        ShadowQuality::Preset => unreachable!("resolved above"),
    };
    let motion_blur = motion_blur(settings, input).filter(|_| post_fx_camera);
    // Depth of field linearises `perspective`'s depth.
    let depth_of_field = crate::stages::depth_of_field::resolve(
        settings.depth_of_field,
        &input.depth_of_field,
        input.camera.projection,
    )
    .filter(|_| post_fx_camera);
    // What the frame draws that marks the temporal masks: glow, mist and
    // heat from its input; the rest from the view's lists, and whether the
    // frame binds them, once prepare has built them (`temporal_masks`,
    // Frame item 9).
    let composite = CompositeDraws {
        glow: content.glow && !disable.effects,
        particles: content.particles && !disable.effects,
        mist: content.mist && atmosphere(settings, input),
        heat: content.heat && settings.heat_distortion,
        ..CompositeDraws::default()
    };
    let hardware_ray_tracing = match (settings.hardware_ray_tracing, content.ray_data, ray_queries)
    {
        (false, _, _) => HardwareRayTracing::Off,
        (true, RayData::Disabled, _) => HardwareRayTracing::DisabledByScene,
        (true, _, None) => HardwareRayTracing::Unsupported,
        (true, _, Some(form)) => HardwareRayTracing::On(form),
    };
    // Ray-traced shadows trace through the hardware path alone (the
    // architecture's Ray-traced shadows); elsewhere the maps shadow, their
    // path without hardware ray tracing (D-30). The
    // frame narrows it to whether the stage runs (`shadow_stages`).
    let ray_traced_shadows =
        settings.ray_traced_shadows && matches!(hardware_ray_tracing, HardwareRayTracing::On(_));
    let occlusion_culling = settings.occlusion_culling && occlusion_supported && !disable.culling;
    // The thickness test takes a share of perspective depth; the frame
    // narrows it to whether the stage runs (`shadow_stages`).
    let contact_shadows =
        Some(settings.contact_shadows).filter(|&level| level != ContactShadows::Off && perspective);
    let fog_fields = settings.fog_fields && content.fog_fields;
    let dynamic_gi = dynamic_gi(settings, content.ray_data);
    let world_space = world_space(settings, content.ray_data, screen_space.is_some());
    let source_id = world_space != WorldSpaceReflections::Off
        || diagnostics.frame_probe
        || diagnostics.capture_source_id;
    Effective {
        antialiasing,
        taa,
        fsr,
        temporal_masks: false,
        sharpness: sharpness(settings, antialiasing),
        post_fx: taa || crystal,
        shadow_quality,
        shadow_filter,
        ambient_occlusion,
        screen_space,
        trace,
        world_space,
        hardware_ray_tracing,
        ray_traced_shadows,
        ray_traced_shadow_quality: settings.ray_traced_shadow_quality.resolve(preset),
        water_caustics: settings.water_caustics,
        contact_shadows,
        shadow_maps: ShadowMapDraws::ALL,
        planar_receivers: content.planar_receivers,
        waterline: None,
        receivers: content.receivers
            && (screen_space.is_some()
                || content.planar_receivers
                || taa
                || fsr
                || content.hdr_effect
                || depth_of_field.is_some()
                || motion_blur.is_some()),
        // Occlusion culling's late phase falls between the early and late
        // depth parts in either form.
        fused: fused_supported && !disable.fused_opaque,
        occlusion_culling,
        local_lights: !disable.local_lights,
        fog: fog(
            settings,
            input,
            content.fog_volumes || fog_fields,
            perspective,
        ),
        fog_fields,
        fog_filter: settings.fog_filter,
        aerial_perspective: aerial_perspective(input, perspective),
        dynamic_gi: dynamic_gi.rays().filter(|_| content.dynamic_gi_volume),
        deferred_gi: dynamic_gi.rays().is_some()
            && content.dynamic_gi_volume
            && !disable.deferred_gi,
        volume_paths: volume_paths(settings, tier),
        bloom: bloom(settings),
        hdr_effect: content.hdr_effect,
        depth_of_field,
        motion_blur,
        composite,
        culling: !disable.culling,
        smaa: !disable.smaa,
        smaa_quality: settings.smaa_quality,
        tone_mapping: settings.tone_mapping,
        upscaling: settings.upscaling,
        anisotropy: settings.anisotropic_filtering.clamp(preset),
        layers: LayerConstants::new(&disable),
        source_environment: !disable.source_environment,
        #[cfg(feature = "diagnostics")]
        frame_probe: diagnostics.frame_probe,
        #[cfg(feature = "diagnostics")]
        dynamic_gi_observation: diagnostics.dynamic_gi || diagnostics.ray_tracing,
        #[cfg(feature = "diagnostics")]
        ray_observation: diagnostics.ray_tracing,
        capture_tone_target: diagnostics.frame_probe || diagnostics.capture_tone_target,
        capture_dynamic_gi_light: diagnostics.capture_dynamic_gi_light,
        source_id,
    }
}

/// World-space reflections need both screen-space receivers and retained
/// ray data; the requested choice itself is never rewritten.
pub(super) fn world_space(
    settings: &Settings,
    ray_data: RayData,
    screen_space: bool,
) -> WorldSpaceReflections {
    if ray_data == RayData::Enabled && screen_space {
        settings.world_space_reflections
    } else {
        WorldSpaceReflections::Off
    }
}

#[cfg(test)]
mod ray_data_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Scene policy must gate the actual effective stage configuration, even
    // on a hypothetical device with every ray feature. SSR, volume layers,
    // ambient and shadow maps remain independently available.
    #[wasm_bindgen_test(unsupported = test)]
    fn disabled_scene_gates_rays_without_changing_requested_settings() {
        let settings = Settings {
            screen_space_reflections: ScreenSpaceReflections::Full,
            world_space_reflections: WorldSpaceReflections::Moving,
            hardware_ray_tracing: true,
            ray_traced_shadows: true,
            dynamic_gi: DynamicGiQuality::High,
            volume_paths: true,
            ..Settings::default()
        };
        let requested = settings;
        let camera = crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: glam::Vec3::ZERO,
        };
        let input = FrameInput::new(camera);
        let device = Device {
            fsr_running: false,
            fused_supported: true,
            occlusion_supported: true,
            ray_queries: Some(RayQueryForm::Baseline),
            tier: BindingTier::Extended,
        };
        let content = SceneContent {
            dynamic_gi_volume: true,
            ..SceneContent::default()
        };
        let enabled = resolve(&settings, &input, content, device);
        assert!(enabled.dynamic_gi.is_some());
        assert_eq!(enabled.world_space, WorldSpaceReflections::Moving);
        assert!(enabled.ray_traced_shadows);
        let disabled = resolve(
            &settings,
            &input,
            SceneContent {
                ray_data: RayData::Disabled,
                ..content
            },
            device,
        );
        assert!(disabled.dynamic_gi.is_none());
        assert_eq!(disabled.world_space, WorldSpaceReflections::Off);
        assert_eq!(
            disabled.hardware_ray_tracing,
            HardwareRayTracing::DisabledByScene
        );
        assert!(!disabled.ray_traced_shadows);
        assert_eq!(enabled.screen_space, disabled.screen_space);
        assert!(disabled.volume_paths);
        assert_eq!(enabled.shadow_quality, disabled.shadow_quality);
        assert_eq!(enabled.ambient_occlusion, disabled.ambient_occlusion);
        assert_eq!(settings, requested);
    }

    // A preceding scene's error is not a capability of this one. Synthetic
    // hardware support reaches the no-consumer On branch on Metal/WebGPU too;
    // that branch must not attempt a hardware build or retain NO_RAY_DATA.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn enabled_scene_without_ray_consumers_clears_previous_disabled_reason() {
        use crate::view::history::{CameraFrame, CameraHistory};
        use crate::{Scene, SceneOptions, TestRenderer, test_support};
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let settings = Settings {
            hardware_ray_tracing: true,
            dynamic_gi: DynamicGiQuality::Off,
            ..Settings::default()
        };
        let mut renderer = TestRenderer::for_test(&device, &queue, [16; 2], &settings);
        let input = FrameInput::new(crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: glam::Vec3::ZERO,
        });
        let synthetic = Device {
            fsr_running: false,
            fused_supported: true,
            occlusion_supported: true,
            ray_queries: Some(RayQueryForm::Baseline),
            tier: renderer.binding_tier(),
        };
        for mode in [RayData::Disabled, RayData::Enabled] {
            let mut scene = Scene::with_options(&device, &queue, SceneOptions { ray_data: mode });
            let effective = resolve(
                &settings,
                &input,
                SceneContent::of(&scene, &input),
                synthetic,
            );
            let history = CameraHistory::default().begin(
                CameraFrame {
                    view: input.camera.view,
                    projection: input.camera.projection,
                    jitter: [0.; 2],
                },
                true,
                glam::DVec3::ZERO,
                0.,
                input.visibility_mask,
            );
            let before = crate::counters::snapshot();
            let traced = crate::stages::prepare::Prepare::traces(&scene, &effective);
            renderer
                .shared
                .prepare
                .run_scene(&device, &queue, &mut scene, &effective, &input, traced);
            crate::stages::prepare::Prepare::camera_draws(
                &scene,
                &input,
                history,
                &effective,
                None,
                crate::view::targets::Sizes {
                    render: [16; 2],
                    scene: [16; 2],
                    output: [16; 2],
                },
                &mut renderer.view.views,
            );
            crate::stages::prepare::Prepare::run_view(
                &device,
                &queue,
                &scene,
                &input,
                history,
                &effective,
                crate::view::draw_list::gpu::LatePhase::Off,
                [16; 2],
                &mut renderer.view.views,
                &renderer.view.bindings.frame,
            );
            assert_eq!(
                renderer.ray_tracing_error().is_some(),
                mode == RayData::Disabled
            );
            if mode == RayData::Enabled {
                assert_eq!(
                    effective.hardware_ray_tracing,
                    HardwareRayTracing::On(RayQueryForm::Baseline)
                );
                let delta = crate::counters::snapshot().since(&before);
                assert_eq!(delta.blas_builds + delta.tlas_builds, 0);
            }
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod temporal_mask_tests {
    use super::*;
    use crate::settings::Antialiasing;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Plausible defects: a TAA frame binds the temporal masks though nothing
    // of its input draws into them, or not when glow, mist or heat alone
    // draws; one counted although its own draw is off (glow with effects
    // disabled, mist without the frame's atmosphere, heat with the setting
    // off); an FSR frame nothing marks binds them, as every FSR frame did
    // (#975), or one a writer marks is left without them. The
    // oracle is the register's F-15 as a table for the writers the frame's
    // input decides (the view's lists decide the rest after prepare): the
    // masks are bound in a TAA or FSR frame exactly when
    // glow, mist or heat that draws marks them.
    #[wasm_bindgen_test(unsupported = test)]
    fn the_frame_wide_writers_bind_the_masks_only_where_they_draw() {
        let camera = crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: glam::Vec3::ZERO,
        };
        let mut input = FrameInput::new(camera);
        input.atmosphere = true;
        let device = Device {
            fsr_running: true,
            fused_supported: true,
            occlusion_supported: true,
            ray_queries: None,
            tier: BindingTier::Extended,
        };
        let taa = Settings {
            antialiasing: Antialiasing::Taa,
            atmosphere: true,
            heat_distortion: true,
            ..Settings::default()
        };
        let none = SceneContent::default();
        let alone = [
            SceneContent { glow: true, ..none },
            SceneContent { mist: true, ..none },
            SceneContent { heat: true, ..none },
        ];
        // As the frame settles it, from what its input draws alone.
        let held = |settings: &Settings, content| {
            let effective = resolve(settings, &input, content, device);
            temporal_masks(effective, effective.composite).temporal_masks
        };
        assert!(!held(&taa, none), "a TAA frame nothing can mark");
        for content in alone {
            assert!(held(&taa, content), "one writer alone");
        }
        let mut no_effects = taa;
        no_effects.diagnostics.disable.effects = true;
        assert!(!held(&no_effects, alone[0]), "glow with effects disabled");
        let no_atmosphere = Settings {
            atmosphere: false,
            ..taa
        };
        assert!(!held(&no_atmosphere, alone[1]), "mist without atmosphere");
        let no_heat = Settings {
            heat_distortion: false,
            ..taa
        };
        assert!(!held(&no_heat, alone[2]), "heat with the setting off");
        let fsr = Settings {
            antialiasing: Antialiasing::Fsr3,
            ..taa
        };
        assert!(!held(&fsr, none), "an FSR frame nothing can mark");
        for content in alone {
            assert!(held(&fsr, content), "one writer alone, under FSR");
        }
        let fsr_no_heat = Settings {
            heat_distortion: false,
            ..fsr
        };
        assert!(
            !held(&fsr_no_heat, alone[2]),
            "FSR, heat with the setting off"
        );
        let off = Settings {
            antialiasing: Antialiasing::Off,
            ..taa
        };
        for content in alone {
            assert!(!held(&off, content), "no temporal antialiasing");
        }
    }
}

#[cfg(test)]
mod sharpening_tests {
    use super::*;
    use crate::settings::{Antialiasing as A, Sharpening as S};
    use wasm_bindgen_test::wasm_bindgen_test;

    // Defects: `Preset` sharpens Low's unreconstructed frames (SMAA, TAA,
    // no antialiasing), or not its FSR or spatially upscaled ones; it
    // follows the FSR the settings request rather than the antialiasing in
    // effect on a device without FSR; Off or On is overridden by the
    // preset; the sharpness leaves AMD's 0..=1. The oracle is the settings
    // guide's Sharpening row as a table.
    #[wasm_bindgen_test(unsupported = test)]
    fn sharpening_follows_the_settings_guide() {
        let camera = crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: glam::Vec3::ZERO,
        };
        let input = FrameInput::new(camera);
        let device = |fsr_running| Device {
            fsr_running,
            fused_supported: true,
            occlusion_supported: true,
            ray_queries: None,
            tier: BindingTier::Extended,
        };
        let (high, low) = (RenderPreset::High, RenderPreset::Low);
        let (off, on) = (Upscaling::Off, Upscaling::On);
        // Preset, requested antialiasing, whether FSR runs on the device,
        // upscaling, sharpening, and whether the frame is sharpened.
        let cases = [
            (high, A::Preset, true, off, S::Preset, true),
            (high, A::Preset, false, off, S::Preset, true),
            (high, A::Smaa, false, off, S::Preset, true),
            (high, A::Off, false, off, S::Preset, true),
            (high, A::Fsr3, true, off, S::Preset, true),
            (high, A::Fsr3, false, off, S::Preset, true),
            (low, A::Preset, false, off, S::Preset, false),
            (low, A::Taa, false, off, S::Preset, false),
            (low, A::Off, false, off, S::Preset, false),
            (low, A::Smaa, false, on, S::Preset, true),
            (low, A::Taa, false, on, S::Preset, true),
            (low, A::Fsr3, true, off, S::Preset, true),
            // FSR requested on a device without it: TAA is in effect.
            (low, A::Fsr3, false, off, S::Preset, false),
            (low, A::Fsr3, false, on, S::Preset, true),
            (high, A::Taa, false, off, S::Off, false),
            (high, A::Fsr3, true, on, S::Off, false),
            (low, A::Fsr3, true, off, S::Off, false),
            (low, A::Smaa, false, off, S::On, true),
            (low, A::Off, false, off, S::On, true),
            (high, A::Taa, false, off, S::On, true),
        ];
        for (preset, antialiasing, fsr_running, upscaling, sharpening, sharpened) in cases {
            let settings = Settings {
                preset,
                antialiasing,
                upscaling,
                sharpening,
                ..Settings::default()
            };
            let sharpness = resolve(
                &settings,
                &input,
                SceneContent::default(),
                device(fsr_running),
            )
            .sharpness;
            assert_eq!(
                sharpness,
                sharpened.then_some(0.8),
                "{preset:?}, {antialiasing:?} on a device running FSR={fsr_running}, \
                 upscaling {upscaling:?}, sharpening {sharpening:?}"
            );
        }
        for (sharpness, effective) in [(0., 0.), (1., 1.), (1.5, 1.), (-0.5, 0.), (f32::NAN, 0.)] {
            let settings = Settings {
                sharpening: Sharpening::On,
                sharpness,
                ..Settings::default()
            };
            let resolved = resolve(&settings, &input, SceneContent::default(), device(false));
            assert_eq!(resolved.sharpness, Some(effective), "sharpness {sharpness}");
        }
    }

    // Plausible defects: `Antialiasing::Preset` fails to select FSR3 across
    // all three tiers, selects the wrong `FsrQuality` tier (inverting Low vs
    // High pixel budgets), fails to fall back to TAA when FSR is unavailable,
    // leaks preset defaults over explicit overrides, or breaks partial RON
    // deserialization.
    #[wasm_bindgen_test(unsupported = test)]
    fn three_tier_presets_resolve_monotonically_and_preserve_overrides() {
        use crate::settings::{
            AmbientOcclusionQuality as Ao, AnisotropicFiltering as Aniso, DynamicGiQuality as Gi,
            FogQuality as Fog, FsrQuality as Fsr, RayTracedShadowQuality as RtShadow,
            ScreenSpaceReflections as Ssr, ShadowQuality as Shadow,
        };
        let high = Settings::default();
        assert_eq!(high.preset, RenderPreset::High);
        let medium = Settings {
            preset: RenderPreset::Medium,
            ..Settings::default()
        };
        let low = Settings {
            preset: RenderPreset::Low,
            ..Settings::default()
        };

        // Antialiasing + FSR quality tier scaling (never inverting pixel counts).
        for (settings, expected_fsr) in [
            (&low, Fsr::Performance),
            (&medium, Fsr::Balanced),
            (&high, Fsr::Quality),
        ] {
            assert_eq!(settings.antialiasing.resolve(settings.preset), A::Fsr3);
            assert_eq!(sizing(settings).fsr, Some(expected_fsr));
            assert_eq!(antialiasing(settings, true), A::Fsr3);
            assert_eq!(antialiasing(settings, false), A::Taa);
        }

        // Monotonic scene and FSR render dimensions across Low <= Medium <= High
        // at device scales 1.0, 1.5, and 2.0 (including odd output dimensions).
        for output in [[1920, 1080], [2560, 1440], [1281, 721]] {
            for scale in [1.0f32, 1.5, 2.0] {
                let sizes: Vec<[u32; 2]> =
                    [RenderPreset::Low, RenderPreset::Medium, RenderPreset::High]
                        .into_iter()
                        .map(|preset| scene_size(output, preset, SceneResolution::Preset, scale))
                        .collect();
                assert!(sizes[0][0] <= sizes[1][0] && sizes[1][0] <= sizes[2][0]);
                assert!(sizes[0][1] <= sizes[1][1] && sizes[1][1] <= sizes[2][1]);
                let fsr_renders: Vec<[u32; 2]> = [
                    (sizes[0], Fsr::Performance),
                    (sizes[1], Fsr::Balanced),
                    (sizes[2], Fsr::Quality),
                ]
                .into_iter()
                .map(|(scene, q)| crate::stages::antialiasing::fsr::render_size(scene, q))
                .collect();
                assert!(
                    fsr_renders[0][0] <= fsr_renders[1][0]
                        && fsr_renders[1][0] <= fsr_renders[2][0]
                );
                assert!(
                    fsr_renders[0][1] <= fsr_renders[1][1]
                        && fsr_renders[1][1] <= fsr_renders[2][1]
                );
            }
        }

        // Full tier resolution table (including opt-in Preset for AO and SSR).
        let camera = crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: glam::Vec3::ZERO,
        };
        let mut input = FrameInput::new(camera);
        input.atmosphere = true;
        input.fog.density = 0.05;
        let device = Device {
            fsr_running: true,
            fused_supported: true,
            occlusion_supported: true,
            ray_queries: None,
            tier: BindingTier::Extended,
        };
        let content = SceneContent {
            ray_data: RayData::Enabled,
            dynamic_gi_volume: true,
            ..SceneContent::default()
        };
        for (
            preset,
            exp_bloom,
            exp_shadow,
            exp_filter,
            exp_rt,
            exp_ao,
            exp_ssr,
            exp_fog,
            exp_gi,
            exp_aniso,
        ) in [
            (
                RenderPreset::Low,
                false,
                Shadow::Low,
                ShadowFilter::Hardware,
                RtShadow::Low,
                Some(Ao::Low),
                None,
                Some(Fog::Low),
                Some(128),
                2u16,
            ),
            (
                RenderPreset::Medium,
                true,
                Shadow::High,
                ShadowFilter::Gaussian,
                RtShadow::Low,
                Some(Ao::Medium),
                Some(true),
                Some(Fog::Low),
                Some(128),
                4u16,
            ),
            (
                RenderPreset::High,
                true,
                Shadow::High,
                ShadowFilter::Soft,
                RtShadow::High,
                Some(Ao::High),
                Some(false),
                Some(Fog::High),
                Some(256),
                8u16,
            ),
        ] {
            let opt_in = Settings {
                preset,
                ambient_occlusion: Ao::Preset,
                screen_space_reflections: Ssr::Preset,
                ..Settings::default()
            };
            let eff = resolve(&opt_in, &input, content, device);
            assert_eq!(eff.bloom, exp_bloom, "{preset:?} bloom");
            assert_eq!(eff.shadow_quality, exp_shadow, "{preset:?} shadow");
            assert_eq!(eff.shadow_filter, exp_filter, "{preset:?} shadow_filter");
            assert_eq!(
                eff.ray_traced_shadow_quality, exp_rt,
                "{preset:?} rt_shadow"
            );
            assert_eq!(
                eff.ambient_occlusion.map(|a| a.quality),
                exp_ao,
                "{preset:?} ao"
            );
            assert_eq!(
                eff.screen_space.map(|s| s.half_resolution),
                exp_ssr,
                "{preset:?} ssr"
            );
            assert_eq!(eff.fog, exp_fog, "{preset:?} fog");
            assert_eq!(eff.dynamic_gi, exp_gi, "{preset:?} gi");
            assert_eq!(eff.anisotropy, exp_aniso, "{preset:?} aniso");
            assert!(
                eff.sharpness.is_some(),
                "{preset:?} sharpens with FSR running"
            );
        }

        // Default AO and SSR remain Off on every tier until opted in.
        for preset in [RenderPreset::Low, RenderPreset::Medium, RenderPreset::High] {
            let defaults = Settings {
                preset,
                ..Settings::default()
            };
            let eff = resolve(&defaults, &input, content, device);
            assert_eq!(eff.ambient_occlusion, None, "{preset:?} default AO off");
            assert_eq!(eff.screen_space, None, "{preset:?} default SSR off");
        }

        // Explicit overrides survive tier changes, and partial RON keeps them.
        let explicit = Settings {
            preset: RenderPreset::Low,
            antialiasing: A::Taa,
            shadow_quality: Shadow::High,
            anisotropic_filtering: Aniso::X16,
            dynamic_gi: Gi::Ultra,
            ..Settings::default()
        };
        assert_eq!(sizing(&explicit).fsr, None);
        assert_eq!(antialiasing(&explicit, true), A::Taa);
        let eff = resolve(&explicit, &input, content, device);
        assert_eq!(eff.shadow_quality, Shadow::High);
        assert_eq!(eff.anisotropy, 16);
        assert_eq!(eff.dynamic_gi, Some(crate::shading::dynamic_gi::MOST_RAYS));
        assert!(
            eff.sharpness.is_none(),
            "Low + TAA without upscaling does not sharpen"
        );

        let parsed: Settings = serde_json::from_str(
            r#"{"preset":"Medium","ambient_occlusion":"Preset","screen_space_reflections":"Preset","shadow_quality":"Low"}"#,
        )
        .expect("partial Settings deserializes");
        assert_eq!(parsed.preset, RenderPreset::Medium);
        assert_eq!(parsed.ambient_occlusion, Ao::Preset);
        assert_eq!(parsed.screen_space_reflections, Ssr::Preset);
        assert_eq!(parsed.shadow_quality, Shadow::Low);
        assert_eq!(parsed.fsr_quality, Fsr::Preset);
        assert_eq!(parsed.dynamic_gi, Gi::Preset);
    }
}

#[cfg(test)]
mod contact_shadow_tests {
    use super::*;
    use crate::stages::shadows::traced::slots::SlotLights;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Defects: the stage runs with the setting off, under an orthographic
    // camera (whose depth the thickness test does not take), without a
    // directional light with the frame's cascades above the opacity
    // cutoff, or beside the ray-traced shadow stage, whose mask the
    // lighting pass binds in its place; a level other than the setting's;
    // or the opaque stage leaves its fused form for them, though they read
    // its depth alone, or keeps it beside the ray-traced shadow stage, which
    // reads its G-buffer. The oracle is the Contact shadows design's
    // conditions as a table.
    #[wasm_bindgen_test(unsupported = test)]
    fn contact_shadows_run_as_the_design_says() {
        let camera = |projection| crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection,
            eye: glam::Vec3::ZERO,
        };
        let perspective = crate::perspective(1., 1., 0.1);
        let orthographic =
            glam::camera::rh::proj::directx::orthographic(-5., 5., -5., 5., 100., 0.1);
        let device = Device {
            fsr_running: false,
            fused_supported: true,
            occlusion_supported: true,
            ray_queries: Some(RayQueryForm::Baseline),
            tier: BindingTier::Extended,
        };
        let sun = SlotLights {
            directional: Some(0),
            ..Default::default()
        };
        let lamp = SlotLights {
            local: vec![<crate::LightId as crate::content::identity::Identity>::issue(0, 1)],
            ..Default::default()
        };
        // The setting, the projection, the frame's shadowed lights,
        // whether ray-traced shadows are asked for and the rays trace in
        // hardware, and the stage's level where it runs.
        let cases = [
            (
                ContactShadows::Medium,
                perspective,
                &sun,
                false,
                Some(ContactShadows::Medium),
            ),
            (
                ContactShadows::Short,
                perspective,
                &sun,
                false,
                Some(ContactShadows::Short),
            ),
            (
                ContactShadows::Long,
                perspective,
                &sun,
                false,
                Some(ContactShadows::Long),
            ),
            (ContactShadows::Off, perspective, &sun, false, None),
            (ContactShadows::Medium, orthographic, &sun, false, None),
            (ContactShadows::Medium, perspective, &lamp, false, None),
            (
                ContactShadows::Medium,
                perspective,
                &SlotLights::default(),
                false,
                None,
            ),
            (ContactShadows::Medium, perspective, &sun, true, None),
        ];
        for (level, projection, lights, traced, expected) in cases {
            let settings = Settings {
                contact_shadows: level,
                hardware_ray_tracing: traced,
                ray_traced_shadows: traced,
                ..Settings::default()
            };
            let input = FrameInput::new(camera(projection));
            let resolved = shadow_stages(
                resolve(&settings, &input, SceneContent::default(), device),
                traced,
                lights,
            );
            let case = format!("{level:?} {lights:?} traced {traced}");
            assert_eq!(resolved.contact_shadows, expected, "{case}");
            assert_eq!(resolved.fused, !resolved.ray_traced_shadows, "{case}");
        }
    }
}

#[cfg(test)]
mod shadow_filter_tests {
    use super::*;
    use crate::settings::SoftShadows;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Plausible defects: shadow filtering still gated on TAA or FSR (so
    // soft shadows drop out under SMAA or Off, or High without soft shadows
    // switches filters with antialiasing); the Preset value not following
    // the preset, or an explicit value overridden by it; Low shadow quality
    // taking Soft or Gaussian instead of Hardware. The oracle: Low quality
    // always takes Hardware; High takes Soft when soft_shadows resolves on
    // (Preset: on at High, off at Low) and Gaussian otherwise, independent
    // of antialiasing mode.
    #[wasm_bindgen_test(unsupported = test)]
    fn shadow_filter_is_independent_of_antialiasing() {
        let input = FrameInput::new(crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: glam::Vec3::ZERO,
        });
        use Antialiasing::{Fsr3, Smaa, Taa};
        use ShadowFilter::{Gaussian, Hardware, Soft};
        use SoftShadows as S;
        let (low, high) = (RenderPreset::Low, RenderPreset::High);
        let (low_maps, high_maps) = (ShadowQuality::Low, ShadowQuality::High);
        let rows = [
            (high, S::Preset, Taa, high_maps, Soft),
            (high, S::Preset, Fsr3, high_maps, Soft),
            (high, S::Preset, Smaa, high_maps, Soft),
            (high, S::Preset, Antialiasing::Off, high_maps, Soft),
            (low, S::Preset, Taa, high_maps, Gaussian),
            (low, S::Preset, Fsr3, high_maps, Gaussian),
            (high, S::Off, Taa, high_maps, Gaussian),
            (high, S::Off, Fsr3, high_maps, Gaussian),
            (high, S::Off, Smaa, high_maps, Gaussian),
            (high, S::Off, Antialiasing::Off, high_maps, Gaussian),
            (low, S::On, Taa, high_maps, Soft),
            (high, S::On, Fsr3, high_maps, Soft),
            (high, S::On, Smaa, high_maps, Soft),
            (high, S::On, Antialiasing::Off, high_maps, Soft),
            (low, S::On, Antialiasing::Preset, high_maps, Soft),
            (high, S::On, Taa, low_maps, Hardware),
            (high, S::Off, Smaa, low_maps, Hardware),
        ];
        for (preset, soft_shadows, antialiasing, shadow_quality, expected) in rows {
            let settings = Settings {
                preset,
                soft_shadows,
                antialiasing,
                shadow_quality,
                ..Settings::default()
            };
            // FSR runs where it is chosen.
            let device = Device {
                fsr_running: antialiasing.is_fsr(),
                fused_supported: true,
                occlusion_supported: true,
                ray_queries: None,
                tier: BindingTier::Extended,
            };
            let effective = resolve(&settings, &input, SceneContent::default(), device);
            assert_eq!(
                effective.shadow_filter, expected,
                "{preset:?}, {soft_shadows:?}, {antialiasing:?}, {shadow_quality:?} shadows"
            );
        }
    }
}
