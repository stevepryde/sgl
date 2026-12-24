//! One view after prepare. Reflected views stop at the composite,
//! offline samples at accumulation, and completed views at the outline.
use super::prepare_view::Begun;
use super::shared::Shared;
use super::view::View;
use crate::settings::ReflectionMethod;
use crate::stages::cull::Cull;
use crate::stages::light_culling::{CullDepth, LightCulling};
use crate::stages::opaque::Opaque;
use crate::stages::shadows::contact::ContactShadowStage;
use crate::stages::shadows::traced::TracedShadows;
use crate::stages::shadows::traced::slots::SlotLights;
use crate::timing::GpuTiming;
use crate::view::draw_list::gpu::Phase;
use crate::view::frame::{CameraMask, Completed, FrameContext, HardwareRays};
use crate::view::post_fx::PostFx;
use crate::view::targets::SharedTargets;
use crate::{FrameInput, Scene};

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
    capture: Option<&mut crate::stages::accumulate::Accumulation>,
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
        transparent.forget_reflections();
    }
    // The surface reflections and the temporal consumers read from here on:
    // the nearest receiver's over the opaque depth.
    let receivers = transparent.encode_receivers(&mut ctx);
    ctx.surface = targets.surface(receivers);
    // The volume layers and the mist's order both blended draws read.
    transparent.encode_volumes(&mut ctx);
    transparent.order_mist(&ctx);
    transparent.order_sprites(&ctx);
    transparent.particles.cull(&mut ctx);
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
    let (completed_kind, antialiased) = if let Some(stage) = capture {
        let phase = history.capture.expect("capture sample");
        stage.encode(&mut ctx, phase);
        if !phase.last {
            return;
        }
        exposure.encode(&mut ctx, &stage.resolved);
        (Completed::Composite, &stage.resolved)
    } else {
        // The frame's one exposure, which FSR, bloom and the tone map read.
        exposure.encode(&mut ctx, &targets.composite);
        let kind = antialiasing.encode(&mut ctx, post_fx.as_deref_mut(), exposure.texture());
        if antialiasing.take_failure() {
            post.forget_inputs();
            hdr_effect.forget_inputs();
            depth_of_field.forget_inputs();
            motion_blur.forget_inputs();
        }
        (kind, completed(kind, post_fx, antialiasing, targets))
    };
    #[cfg(any(test, feature = "diagnostics"))]
    {
        *diagnostic_completed = Some(completed_kind);
    }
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
/// while a decal reaches the camera's frustum, light culling first runs over
/// the sky.
pub(super) fn encode_opaque(
    opaque: &mut Opaque,
    cull: &mut Cull,
    light_culling: &mut LightCulling,
    (traced_shadows, contact_shadows): (&mut TracedShadows, &mut ContactShadowStage),
    slot_lights: &SlotLights,
    ctx: &mut FrameContext<'_>,
) {
    if !ctx.effective.fused && ctx.views.clusters.has_decals() {
        light_culling.encode(ctx, CullDepth::Sky);
    }
    opaque.encode_gbuffer(ctx, Phase::Early);
    if ctx.effective.occlusion_culling {
        if cull.runs_late() {
            cull.encode_late(ctx);
            opaque.encode_gbuffer(ctx, Phase::Late);
        }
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
    crate::stages::opaque::material_outline::encode(ctx);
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
