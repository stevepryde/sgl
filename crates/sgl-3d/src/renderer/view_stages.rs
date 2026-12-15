//! One view's frame, in the one stage order: its head (`begin_view`:
//! prepare, the cull stage's early phase, the sky's tables and, in the
//! primary view, the scene's GPU work: the deform pass, the
//! acceleration-structure builds and the dynamic GI update) and its
//! remaining stages (`finish_view`), which `frame::render` runs for each
//! view of a frame.
use super::shared::Shared;
use super::view::{Pending, View};
use crate::settings::ReflectionMethod;
use crate::shading::uniforms::FrameValues;
use crate::stages::cull::Cull;
use crate::stages::light_culling::{CullDepth, LightCulling};
use crate::stages::opaque::Opaque;
use crate::stages::prepare::Prepare;
use crate::stages::shadows::contact::ContactShadowStage;
use crate::stages::shadows::traced::TracedShadows;
use crate::stages::shadows::traced::slots::SlotLights;
use crate::timing::GpuTiming;
use crate::view::draw_list::gpu::Phase;
use crate::view::effective::Effective;
use crate::view::frame::{CameraMask, Completed, FrameContext, HardwareRays};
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

/// What a view draws in a frame: its input, the texture it draws into,
/// none for a planar reflector's reflected view, whose composite is its
/// picture, the pictures of the planar reflectors it shows, and its timing.
#[derive(Clone, Copy)]
pub(super) struct Drawn<'a> {
    pub input: &'a FrameInput,
    pub output: Option<&'a wgpu::TextureView>,
    pub pictures: &'a [crate::stages::reflections::planar::Picture],
    /// It holds a reflected view, shown in this frame or kept, so its
    /// reflections keep the planar method.
    pub keeps_pictures: bool,
    pub timing: Option<&'a GpuTiming>,
}

/// A view's frame between its head and its remaining stages: its history,
/// its effective configuration with the shadow stages its slots allow, the
/// data prepare uploaded, the lights its shadow slots may hold and its
/// environment's revision.
pub(super) struct Begun {
    history: HistoryFrame,
    effective: Effective,
    values: FrameValues,
    slot_lights: SlotLights,
    environment_revision: u64,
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
    (mut history, effective): (HistoryFrame, Effective),
    (role, attempt, finished): (Role, u64, &Arc<AtomicBool>),
) -> Begun {
    let primary = role == Role::Primary;
    let Shared {
        compiler,
        pipelines,
        prepare,
        deform,
        dynamic_gi,
        ray_form,
        ..
    } = shared;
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
        antialiasing,
        hdr_effect,
        depth_of_field,
        motion_blur,
        post,
        outline,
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
    let hardware = HardwareRays::of(
        &effective,
        scene,
        prepare.hardware_rays(),
        ray_form.as_ref(),
    );
    // TAA needs its context for jitter before prepare builds the draw lists.
    // Only a Crystal-only context that could be bypassed waits for the list.
    let without_receivers =
        super::effective::without_blended_receivers(effective, hardware.is_some());
    let defer = effective.receivers && effective.post_fx != without_receivers.post_fx;
    let mut prepare_context = |effective: &Effective, post_fx: &mut Option<Box<PostFx>>| {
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
            .map(|fx| fx.prepare(device, encoder, sizes.render, history.frames, history.valid))
    };
    let context_jitter = if defer {
        None
    } else {
        prepare_context(&without_receivers, post_fx)
    };
    let jitter = antialiasing.prepare(
        &effective,
        *sizes,
        history,
        if defer { None } else { post_fx.as_deref_mut() },
        (context_jitter, compiler.planning()),
    );
    // The camera history commits the jitter this frame applies.
    history.camera.jitter = jitter.map_or([0.; 2], |jitter| jitter.ndc);
    *rendered = Some(Pending {
        attempt,
        finished: finished.clone(),
        history,
        generation: *targets_generation,
    });
    // The camera's statistics: those completed so far, and none copied yet
    // this frame.
    statistics.poll(device);
    statistics.begin();
    let values = Prepare::run_view(
        device,
        queue,
        scene,
        input,
        history,
        &effective,
        jitter,
        sizes.render,
        views,
        &bindings.frame,
    );
    let effective = if effective.receivers
        && effective.screen_space != without_receivers.screen_space
        && views.blended.holds_receivers(scene)
    {
        effective
    } else {
        without_receivers
    };
    if defer {
        prepare_context(&effective, post_fx);
        if let (Some(fx), Some(jitter)) = (post_fx.as_mut(), jitter) {
            fx.set_jitter(jitter.ndc);
        }
    }
    targets.begin_depth(device, post_fx.is_some());
    if let Some(fx) = post_fx.as_mut()
        && !effective
            .screen_space
            .is_some_and(|ssr| ssr.method == ReflectionMethod::Crystal)
    {
        fx.release_screen_space_reflections();
    }
    // What marks the temporal masks in the view's frame, from the lists
    // prepare built, and so whether the frame binds them, where its
    // antialiasing reads them; the targets stay made, unbound, while TAA or
    // FSR runs (the register's F-15).
    let mut effective = if effective.taa || effective.fsr {
        super::effective::temporal_masks(
            effective,
            crate::stages::transparent::writers(effective.composite, scene, views),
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
    shadows.resize(device, effective.shadow_quality);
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
    shadows.local.prepare(
        device,
        queue,
        bindings,
        (scene, &mut views.instances),
        crate::stages::shadows::local::ShadowFrame {
            mask: values.frame.visibility_mask,
            time: input.elapsed_seconds,
            layers: effective.layers,
        },
        narrowed.shadow_maps.local,
    );
    // The outline's mask, of the selected instances alone.
    outline.prepare(
        scene,
        input,
        &values,
        (*sizes, effective.base_primary_geometry()),
        &mut views.instances,
    );
    // Every list the frame draws is built.
    views.instances.upload(device, queue);
    fog.prepare(
        device,
        (effective.fog, effective.aerial_perspective),
        sizes.render,
    );
    if primary {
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
    );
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
    if primary {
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

/// A view's remaining stages, after its head (`begun`), into `drawn`'s
/// output: shadows, opaque (with the cull stage's late
/// phase and pyramid while occlusion culling runs, and the ray-traced
/// shadows between its G-buffer and lighting while they run), volumetric
/// fog, the transparent stage's receivers and volume layers, the planar coverage
/// mask of the reflectors it shows, reflections with the
/// transparent stage drawn into their input (while a screen-space method
/// traces it) and onto their result, heat, exposure, antialiasing, the HDR
/// effect, depth of field, motion blur, post, then the outline. A planar reflector's
/// reflected view stops after the transparent stage: its composite,
/// scene-referred radiance before exposure, is its picture (the
/// architecture's Frame, "Planar reflections").
pub(super) fn finish_view(
    shared: &mut Shared,
    view: &mut View,
    (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
    scene: &Scene,
    drawn: Drawn<'_>,
    begun: Begun,
) {
    let Drawn {
        input,
        output,
        pictures,
        keeps_pictures,
        timing,
    } = drawn;
    let Begun {
        history,
        effective,
        values,
        slot_lights,
        environment_revision,
    } = begun;
    let Shared {
        compiler,
        pipelines,
        prepare,
        ray_form,
        ..
    } = shared;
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
        traced_shadows,
        contact_shadows,
        light_culling,
        fog,
        opaque,
        reflections,
        transparent,
        exposure,
        antialiasing,
        hdr_effect,
        depth_of_field,
        motion_blur,
        post,
        outline,
        output_format,
        output_encodes_srgb,
        #[cfg(feature = "diagnostics")]
        probe,
        #[cfg(any(test, feature = "diagnostics"))]
            completed: diagnostic_completed,
        ..
    } = view;
    let targets: &SharedTargets = targets;
    #[cfg(feature = "diagnostics")]
    let probe = probe.as_ref().filter(|_| effective.frame_probe);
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
        hardware_rays: HardwareRays::of(
            &effective,
            scene,
            prepare.hardware_rays(),
            ray_form.as_ref(),
        ),
    };
    // The stage order's: the local-light atlas, then the directional cascades.
    shadows.encode_local(&mut ctx);
    shadows.encode_directional(&mut ctx);
    encode_opaque(
        opaque,
        cull,
        light_culling,
        (traced_shadows, contact_shadows),
        &slot_lights,
        &mut ctx,
    );
    // The fog, bounded by the opaque depth, over the sky stage's aerial
    // volume, which the renderer lends: before anything that fogs.
    fog.encode(&mut ctx, sky.aerial_volume());
    traced_shadows.keep_slot_lights(slot_lights);
    // The camera's statistics, once both phases have appended to its sets.
    statistics.copy(
        device,
        ctx.encoder,
        &ctx.views.camera.list,
        ctx.views.blended.stats,
        #[cfg(feature = "diagnostics")]
        crate::view::draw_list::readback::ModelStatistics {
            slots: ctx.scene.candidates.models(),
            blended: ctx.views.blended.stats_by_model(ctx.scene),
        },
    );
    #[cfg(feature = "diagnostics")]
    if let Some(probe) = probe {
        probe.observe(
            device,
            ctx.encoder,
            0,
            &targets.color,
            &targets.color,
            false,
        );
        probe.coverage(device, ctx.encoder, &targets.depth, &targets.source_id);
    }
    // Masked sprites' depth and motion, over the opaque depth, which
    // everything after sees them in.
    transparent.encode_sprite_depth(&mut ctx);
    if effective.screen_space.is_none() && reflections.incident().is_some() {
        // The blended draw's cached groups may still bind the previous SSR result.
        transparent.resize();
    }
    // The surface reflections and the temporal consumers read from here on:
    // the nearest receiver's over the opaque depth.
    let receivers = transparent.encode_receivers(&mut ctx);
    ctx.surface = targets.surface(receivers);
    // The volume layers and the mist's order both blended draws read.
    transparent.encode_volumes(&mut ctx);
    transparent.order_mist(&ctx);
    transparent.order_sprites(&ctx);
    // The surfaces of the planar reflectors the view shows, which the
    // screen-space method's inputs leave untraced.
    let covered = reflections.mark(&mut ctx, (pictures, keeps_pictures));
    // Every reflection producer initializes composite before reading it.
    if let Some(post_fx) = post_fx.as_mut() {
        let camera = ctx.views.reflection_camera;
        post_fx.begin(
            device,
            queue,
            ctx.encoder,
            targets,
            (receivers, &covered),
            sizes.render,
            glam::Mat4::from_cols_array_2d(&camera.view),
            glam::Mat4::from_cols_array_2d(&camera.proj),
            history.previous_camera,
            // Crystal SSR's inputs, in the frames it runs in.
            ctx.effective
                .screen_space
                .is_some_and(|ssr| ssr.method == ReflectionMethod::Crystal),
            timing,
        );
    }
    let ambient_occlusion = opaque.visibility();
    reflections.complete(&mut ctx, ambient_occlusion);
    // Blended surfaces, additive effects and mist belong to both what the
    // camera sees and what reflections see, where a screen-space method
    // traces them.
    if let Some(incident) = reflections.incident() {
        transparent.encode(
            &mut ctx,
            crate::stages::transparent::Beauty::Incident(incident),
        );
    }
    let reflected = reflections.resolve(
        &mut ctx,
        post_fx.as_deref_mut(),
        ambient_occlusion,
        (pictures, &covered),
    );
    transparent.encode(
        &mut ctx,
        crate::stages::transparent::Beauty::Composite {
            reflections: reflected.as_ref(),
        },
    );
    #[cfg(feature = "diagnostics")]
    if let Some(probe) = probe {
        probe.observe(
            device,
            ctx.encoder,
            2,
            &targets.composite,
            &targets.color,
            true,
        );
    }
    // A planar reflector's reflected view stops here: its composite is its
    // picture. The frame probe never observes one (`frame::render`).
    let Some(output) = output else {
        return;
    };
    if effective.composite.heat {
        transparent.encode_heat(&mut ctx, &targets.composite);
    }
    // The frame's one exposure, which FSR, bloom and the tone map read.
    exposure.encode(&mut ctx, &targets.composite);
    let completed_kind = antialiasing.encode(&mut ctx, post_fx.as_deref_mut(), exposure.texture());
    if antialiasing.take_failure() {
        post.forget_inputs();
        hdr_effect.forget_inputs();
        depth_of_field.forget_inputs();
        motion_blur.forget_inputs();
    }
    #[cfg(any(test, feature = "diagnostics"))]
    {
        *diagnostic_completed = Some(completed_kind);
    }
    let antialiased = completed(completed_kind, post_fx, antialiasing, targets);
    // The resolved HDR frame's chain: the game's effect on the light that
    // reaches the camera, the lens's focus, then the shutter.
    let affected = hdr_effect
        .encode(&mut ctx, antialiased, exposure.view())
        .cloned();
    if hdr_effect.take_replaced() {
        // The groups of the stages after may bind the frame it made or
        // let go.
        depth_of_field.forget_inputs();
        motion_blur.forget_inputs();
        post.forget_inputs();
    }
    let antialiased = affected.as_ref().unwrap_or(antialiased);
    let focused = depth_of_field.encode(&mut ctx, antialiased).cloned();
    if depth_of_field.take_replaced() {
        // Motion blur's groups and post's may bind the focused frame it
        // made or let go.
        motion_blur.forget_inputs();
        post.forget_inputs();
    }
    let focused = focused.as_ref().unwrap_or(antialiased);
    let completed_view = motion_blur.encode(&mut ctx, focused).unwrap_or(focused);
    #[cfg(feature = "diagnostics")]
    if let Some(probe) = probe {
        probe.observe(
            device,
            ctx.encoder,
            3,
            completed_view,
            completed_view,
            false,
        );
    }
    post.encode(
        &mut ctx,
        completed_view,
        completed_kind,
        exposure.view(),
        output,
    );
    #[cfg(feature = "diagnostics")]
    if let Some(probe) = probe {
        probe.observe(
            device,
            ctx.encoder,
            4,
            post.tone_mapped(),
            completed_view,
            post.tone_mapped().texture().size() == completed_view.texture().size(),
        );
        probe.finish(ctx.encoder);
    }
    // Over the finished picture, before the game's HUD.
    outline.encode(&mut ctx, output, (*output_format, *output_encodes_srgb));
}

/// The opaque stage in the stage order's named parts: its depth part (the
/// fused form's depth prepass, or the two-pass form's G-buffer pass), per
/// phase with the cull stage's late phase between them while occlusion
/// culling runs; then light culling over the complete depth; then
/// ray-traced shadows (the two-pass form alone, whose G-buffer they read)
/// or contact shadows; then the lighting part (the fused pass, or the
/// lighting pass), each with the sky; then ambient occlusion. The two-pass
/// form's G-buffer pass applies the decals, before the depth is complete:
/// while the scene holds one, light culling first runs over the sky.
pub(super) fn encode_opaque(
    opaque: &mut Opaque,
    cull: &mut Cull,
    light_culling: &mut LightCulling,
    (traced_shadows, contact_shadows): (&mut TracedShadows, &mut ContactShadowStage),
    slot_lights: &SlotLights,
    ctx: &mut FrameContext<'_>,
) {
    if !ctx.effective.fused && !ctx.scene.decals.is_empty() {
        light_culling.encode(ctx, CullDepth::Sky);
    }
    opaque.encode_gbuffer(ctx, Phase::Early);
    if ctx.effective.occlusion_culling {
        cull.encode_late(ctx);
        opaque.encode_gbuffer(ctx, Phase::Late);
        cull.encode_pyramid(ctx);
    }
    light_culling.encode(ctx, CullDepth::Opaque);
    let traced = traced_shadows.encode(ctx, slot_lights);
    let contact = contact_shadows.encode(ctx, slot_lights.directional);
    let mask = traced
        .map(CameraMask::Traced)
        .or(contact.map(CameraMask::Contact));
    opaque.encode_lighting(ctx, mask);
    opaque.encode_ambient_occlusion(ctx);
}

/// The view holding `kind`.
pub(super) fn completed<'a>(
    kind: Completed,
    post_fx: &'a Option<Box<PostFx>>,
    antialiasing: &'a crate::stages::antialiasing::Antialiasing,
    targets: &'a SharedTargets,
) -> &'a wgpu::TextureView {
    match kind {
        Completed::Taa => post_fx.as_ref().unwrap().taa_output(),
        Completed::Fsr => antialiasing.output(),
        Completed::Composite => &targets.composite,
    }
}
