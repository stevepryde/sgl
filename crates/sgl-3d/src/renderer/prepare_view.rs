//! Begin each view and encode its head, through the scene's one GI update.
use super::effective;
use super::shared::Shared;
use super::view::{Pending, View};
use crate::settings::{ReflectionMethod, Settings};
use crate::shading::uniforms::FrameValues;
use crate::stages::prepare::Prepare;
use crate::stages::shadows::traced::slots::SlotLights;
use crate::timing::GpuTiming;
use crate::view::effective::Effective;
use crate::view::frame::{FrameContext, HardwareRays};
use crate::view::history::HistoryFrame;
use crate::view::post_fx::PostFx;
use crate::view::targets::SharedTargets;
use crate::{FrameInput, Scene};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Which view of a frame is rendered. The primary view, the first listed,
/// runs the frame's scene work in its stage order: the deform pass, the
/// acceleration-structure builds and the dynamic GI update. Every view
/// binds the dynamic GI probes it left.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Primary,
    Secondary,
}

/// Begins the view's frame of `scene` seen as `input` with `settings`:
/// settles its last render, begins its history (which restarts for a
/// camera cut, a resize, an unfinished reset, and a frame that does not
/// follow its own last finished frame), and resolves its effective
/// configuration, holding the surface's targets from a scene's first
/// receiver on. `shown` holds this frame's pictures.
pub(super) fn begin(
    view: &mut View,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    shared: &Shared,
    scene: &Scene,
    (input, settings, waterline): (&FrameInput, &Settings, Option<crate::WaterMedium>),
    shown: &[super::reflected::Shown],
    capture: Option<crate::view::capture::Phase>,
) -> (HistoryFrame, Effective) {
    view.settle(true);
    // Once outside, no water pass remains to mask the last wet pixels.
    // Keep the committed paths until the departure actually finishes.
    let departure = waterline.is_none() && view.transparent.waterline.has_history();
    let mut history = view.begin_history(scene, input, departure);
    if waterline.is_none() && !departure {
        view.transparent.release_waterline();
    }
    history.capture = capture;
    if scene.materials.counts.holds_receivers() {
        view.targets.hold_surface(device);
    }
    let mut effective = effective::resolve(
        settings,
        input,
        effective::SceneContent {
            planar: shown.iter().any(|s| s.opaque),
            planar_receivers: shown.iter().any(|s| s.transmitting),
            capture: capture.is_some(),
            ..effective::SceneContent::of(scene, input)
        },
        shared.device(
            view.antialiasing.fsr_running(),
            view.cull.occlusion_supported(),
        ),
    );
    // The same jittered, culled list selects the reflection path and its
    // ray reach. TAA needs its context here. Other contexts can wait for
    // actual TLAS availability and the receiver decision.
    let context_jitter = if effective.taa {
        prepare_context(view, shared, device, queue, &effective, history)
    } else {
        None
    };
    let jitter = view.antialiasing.prepare(
        &effective,
        view.sizes,
        history,
        (context_jitter, shared.compiler.planning()),
    );
    history.camera.jitter = jitter.map_or([0.; 2], |j| j.ndc);
    Prepare::camera_draws(
        scene,
        input,
        history,
        &effective,
        jitter,
        view.sizes,
        &mut view.views,
    );
    effective.waterline = waterline;
    effective.receivers =
        (effective.receivers && view.views.blended.holds_receivers(scene)) || waterline.is_some();
    (history, effective)
}

fn prepare_context(
    view: &mut View,
    shared: &Shared,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    effective: &Effective,
    history: HistoryFrame,
) -> Option<[f32; 2]> {
    let View {
        post_fx,
        post,
        hdr_effect,
        depth_of_field,
        motion_blur,
        sizes,
        ..
    } = view;
    let compiler = &shared.compiler;
    let noise = history.noise(history.frames);
    let needed = effective.post_fx.then_some(effective.taa);
    if post_fx.as_deref().map(PostFx::taa) != needed {
        *post_fx = needed.map(|taa| Box::new(PostFx::new(device, queue, taa, compiler)));
        // Cached presentation groups may hold TAA's outputs.
        post.forget_inputs();
        hdr_effect.forget_inputs();
        depth_of_field.forget_inputs();
        motion_blur.forget_inputs();
    }
    post_fx
        .as_mut()
        .map(|fx| fx.prepare(device, sizes.render, noise, history.valid))
}

/// A view's frame between its head and its remaining stages: its history,
/// its effective configuration with the shadow stages its slots allow, the
/// data prepare uploaded, the lights its shadow slots may hold and its
/// environment's revision.
pub(super) struct Begun {
    pub(super) history: HistoryFrame,
    pub(super) effective: Effective,
    pub(super) values: FrameValues,
    pub(super) slot_lights: SlotLights,
    pub(super) environment_revision: u64,
}

/// A view's head, after the frame's scene work, with its begun history and
/// effective configuration: prepare's view part (and in the primary view
/// the deformation and acceleration structures), the cull stage's early
/// phase, the sky's tables, and dynamic GI in the primary view. The primary
/// view's runs before any view draws, so every view of the frame, whatever
/// the order they render in, sees the deformed geometry, the acceleration
/// structures and the probes of this frame.
pub(super) fn begin_view(
    shared: &mut Shared,
    view: &mut View,
    (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
    scene: &Scene,
    (input, timing): (&FrameInput, Option<&GpuTiming>),
    (history, effective): (HistoryFrame, Effective),
    (role, attempt, finished): (Role, u64, &Arc<AtomicBool>),
) -> Begun {
    let primary = role == Role::Primary;
    let update_gi = primary && history.capture.is_none_or(|phase| phase.index == 0);
    let hardware = HardwareRays::of(
        &effective,
        scene,
        shared.prepare.hardware_rays(),
        shared.ray_form.as_ref(),
    );
    let effective = effective::reflection_path(effective, hardware.is_some());
    if !effective.taa {
        prepare_context(view, shared, device, queue, &effective, history);
        if effective.fsr
            && let Some(fx) = &mut view.post_fx
        {
            fx.set_jitter(history.camera.jitter);
        }
    }
    let Shared {
        compiler,
        pipelines,
        prepare,
        deform,
        dynamic_gi,
        ..
    } = shared;
    let reset_on_retry = view.requires_reset(scene, input);
    let View {
        sizes,
        targets,
        views,
        bindings,
        post_fx,
        cull,
        sky,
        statistics,
        shadows,
        fog,
        reflections,
        outline,
        history: camera_history,
        rendered,
        targets_generation,
        traced_shadows,
        #[cfg(feature = "diagnostics")]
        probe,
        ..
    } = view;
    #[cfg(feature = "diagnostics")]
    if let Some(probe) =
        crate::stages::frame_probe::FrameProbe::for_frame(probe, device, effective.frame_probe)
    {
        let metadata = crate::stages::frame_probe::metadata(*sizes, input, history);
        probe.begin(device, encoder, metadata);
    }
    if primary {
        prepare.particles.encode(compiler, encoder, scene, timing);
    }
    // The camera's statistics: those completed so far, and none copied yet
    // this frame.
    statistics.poll(device);
    statistics.begin();
    let occlusion_plan = cull.plan_occlusion(
        effective.occlusion_culling,
        sizes.render,
        history.previous_camera.is_some(),
        effective.culling,
        scene
            .candidates
            .end()
            .max(u32::from(!scene.scatter.is_empty())),
    );
    let values = Prepare::run_view(
        device,
        queue,
        scene,
        input,
        history,
        &effective,
        occlusion_plan.late_phase(),
        sizes.render,
        views,
        &bindings.frame,
    );
    let mut history = history;
    camera_history.set_primary_sun(&mut history, values.frame.primary_sun);
    *rendered = Some(Pending {
        attempt,
        finished: finished.clone(),
        history,
        generation: *targets_generation,
        reset_on_retry,
    });
    targets.begin_depth(device, post_fx.is_some());
    if let Some(fx) = post_fx.as_mut()
        && !effective
            .screen_space
            .is_some_and(|ssr| ssr.method == ReflectionMethod::Crystal)
    {
        fx.release_screen_space_reflections();
    }
    let mut effective = effective;
    if effective.composite.particles {
        effective.composite.particles =
            crate::stages::transparent::particles::visible(scene, views);
    }
    // What marks the temporal masks in the view's frame, from the lists
    // prepare built, and so whether the frame binds them, where its
    // antialiasing reads them; the targets stay made, unbound, while TAA or
    // FSR runs (the register's F-15).
    let mut effective = if effective.taa || effective.fsr {
        super::effective::temporal_masks(
            effective,
            crate::stages::transparent::writers(
                effective.composite,
                scene,
                views,
                history.primary_sun_changed,
            ),
        )
    } else {
        effective
    };
    let gbuffer = super::effective::gbuffer_targets(scene, effective.source_id);
    effective.fused = effective.fused && pipelines.fused_fits(gbuffer);
    if targets.fit(device, gbuffer) {
        reflections.forget_inputs();
        if let Some(post_fx) = post_fx.as_mut() {
            post_fx.forget_inputs();
        }
    }
    targets.set_temporal_masks(
        device,
        effective.temporal_masks,
        effective.taa || effective.fsr,
    );
    let targets: &SharedTargets = targets;
    if !compiler.planning() {
        shadows.resize(device, effective.shadow_quality);
    }
    shadows.local.place(
        scene,
        (input.camera.view, input.camera.projection),
        effective.local_lights,
    );
    // The ray-traced shadows run where the frame's rays trace in hardware
    // and its slots hold a light: the directional light with cascades and
    // eligible local lights. Resolve readers before placing any local maps.
    let mut slot_lights = traced_shadows.take_slot_lights();
    slot_lights.fill(input, &values, scene, shadows.local.ranking());
    let narrowed =
        super::effective::shadow_stages(effective, prepare.hardware_rays(), &slot_lights);
    let narrowed = super::effective::shadow_maps(
        narrowed,
        hardware.is_some(),
        &slot_lights,
        super::effective::MapReaders {
            fog_cascades: slot_lights
                .directional
                .and_then(|light| input.directional_lights[light])
                .is_some_and(|light| light.fog_energy > crate::stages::fog::ENERGY_CUTOFF),
            blended: !views.blended.is_empty(),
            transmission: scene.materials.counts.holds_diffuse_transmission(),
            planning: compiler.planning(),
        },
    );
    let shadow_frame = crate::stages::shadows::local::ShadowFrame {
        eye: input.camera.eye,
        mask: values.frame.visibility_mask,
        time: input.elapsed_seconds,
        primary_sun: values.frame.primary_sun,
        layers: effective.layers,
    };
    shadows.local.prepare(
        device,
        queue,
        bindings,
        (scene, &mut views.instances),
        shadow_frame,
        narrowed.shadow_maps.local,
    );
    shadows.directional.prepare(
        (device, queue),
        scene,
        views,
        &values.frame,
        shadow_frame,
        narrowed.shadow_maps.directional,
        compiler.planning(),
    );
    // The outline's mask, of the selected instances alone.
    if history.capture.is_none_or(|phase| phase.last) {
        outline.prepare(
            scene,
            input,
            &values,
            (*sizes, effective.base_primary_geometry(&history)),
            &mut views.instances,
        );
    }
    // Every list the frame draws is built.
    views.instances.upload(device, queue);
    fog.prepare(
        device,
        (effective.fog, effective.aerial_perspective),
        sizes.render,
    );
    if update_gi {
        dynamic_gi.prepare(device, scene, &effective);
    }
    let effective = narrowed;
    // The sky stage's tables, made on its first sky frame and dropped on a
    // frame without one, which the environment's resolver binds.
    sky.prepare(
        (device, compiler),
        input,
        input.camera.eye,
        effective.aerial_perspective,
        scene.applied_sky_layer(input),
    );
    view.opaque.backdrop.set_layer(sky.layer_bindings());
    // After prepare, the local shadows', the fog's, dynamic GI's and the
    // sky's, which may replace a light cluster buffer, a shadow map, the
    // shadow records, the fog volume, the probes or the sky-view table group
    // 0 binds.
    bindings.refresh(
        device,
        scene,
        crate::view::bindings::EnvironmentViews::resolve(
            &scene.environments,
            &input.environment,
            sky.views(),
        ),
        views,
        shadows.maps(),
        fog.volume(),
        dynamic_gi.probes(),
    );
    let environment_revision = sky.environment_revision();
    let mut ctx = FrameContext {
        #[cfg(feature = "diagnostics")]
        ray_frames: &mut shared.ray_frames,
        device,
        queue,
        encoder,
        timing,
        effective: &effective,
        sizes: *sizes,
        targets,
        surface: targets.surface(false),
        scene,
        values: &values,
        input,
        views: &*views,
        bindings,
        pipelines,
        compiler,
        history,
        environment_revision,
        hardware_rays: hardware,
    };
    // Prepare's GPU steps, before any pass draws scene geometry or traces:
    // the deformations, then the acceleration structures over them, in the
    // primary view, then the cull stage's early phase for every GPU-built
    // view.
    if primary {
        deform.encode(&mut ctx);
        prepare.encode_acceleration_structures(&mut ctx);
    }
    cull.encode_early(&mut ctx);
    // First after prepare: the sky's tables, which everything that lights or
    // draws the environment reads.
    sky.encode(&mut ctx);
    // Then dynamic GI: every pass that shades reads the probes.
    if update_gi {
        dynamic_gi.encode(&mut ctx);
    }
    Begun {
        history,
        effective,
        values,
        slot_lights,
        environment_revision,
    }
}
