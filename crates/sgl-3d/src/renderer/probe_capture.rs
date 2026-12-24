//! Specular probe capture, a renderer operation between frames: the prepare
//! stage builds the capture's six face views, a sky stage of its own
//! computes a procedural sky's tables for its position, the shadow and
//! opaque stages render the scene's content, sky and lights into them, and
//! the probe prefilter GGX-prefilters the cube. A bake
//! (`capture_specular_probe_async`), for authoring, shows the static
//! content and reads the cube back; a live probe's refresh (`refresh`)
//! shows the moving content too and copies the cube into the scene's probe
//! array on the GPU; and `Renderer::compile`'s planning capture runs a
//! refresh's capture into an encoder it drops, to queue its programs as
//! compile jobs. Each encodes one capture (`encode_capture`), and filters
//! with the programs the renderer holds for every capture.
mod refresh;

use super::{Renderer, View};
use crate::baked_specular_probe::{ProbeError, SpecularProbeRadiance, SpecularProbeTexels};
use crate::scene::probes::validate_face_size;
use crate::settings::Settings;
use crate::stages::prepare::CaptureViews;
use crate::stages::probe_prefilter::{
    ProbePrefilter, Programs, capture_size, validate_readback_size,
};
use crate::stages::shadows::local::RefreshShadows;
use crate::view::pipelines::LayerConstants;
use crate::view::population::Casters;
use crate::view::targets::CaptureFace;
use crate::{FrameInput, Scene};
use glam::Vec3;
pub(crate) use refresh::LiveRefresh;

/// What a capture is for, which decides what it shows and whose
/// local-light shadows its surfaces take.
enum Capture<'a> {
    /// For exported content: the static instances, lit by static layers of
    /// the local lights' shadows placed for the capture.
    Bake,
    /// A live probe's refresh: the moving instances too, each face culled
    /// to its view and without the materials of the visibility groups
    /// `hidden`, with its own local shadows under the borrowed view's sky.
    Refresh {
        hidden: u32,
        shadows: &'a mut RefreshShadows,
    },
}

impl Capture<'_> {
    /// The instances it shows, by whether they move.
    fn content(&self) -> Casters {
        match self {
            Self::Bake => Casters::Static,
            Self::Refresh { .. } => Casters::All,
        }
    }
}

impl Renderer {
    /// Captures the scene's static capture-visible instances and the
    /// reflection sky of `input`'s environment from `center` with
    /// `input`'s lights, the directional
    /// shadow in cascades about `center`, and the scene's lights with the
    /// static casters' shadows, then GGX-prefilters it. As in the frame,
    /// only materials whose visibility group the input's `visibility_mask`
    /// selects are drawn, so a caller leaves geometry out of a probe as a
    /// reflection probe's culling mask does (Godot's
    /// `ReflectionProbe.cull_mask`, Unity's culling mask). Surfaces'
    /// environment specular comes from the installed collection, so
    /// capturing again with a first pass's probes installed bakes one more
    /// bounce. Moving
    /// instances, effects and atmospheric post are excluded; the camera is
    /// unused. It borrows `view`'s shadow views and maps and its opaque
    /// stage, so call it between frames, not between `render` and
    /// `finish_frame`. It is not a frame: it takes nothing from, and commits
    /// nothing to, any history. Those maps follow `settings.shadow_quality`:
    /// a capture at another quality than `view`'s frames reallocates its
    /// maps and resets its local-light shadow cache, so its next frame draws
    /// every shadow again. It is for
    /// authoring and level building, never a per-frame loop. Each face
    /// renders at 2048 texels a side, or `face_size` if larger, and is
    /// averaged to `face_size` (`stages::probe_prefilter`), one face per
    /// submission.
    ///
    /// It holds the renderer, `view` and `scene` until it resolves, so the game
    /// draws no frame meanwhile; in a browser the page shows what it likes.
    /// Natively it waits on the device before it awaits its readback, so any
    /// executor finishes it; in a browser the page maps the readback once
    /// control returns to it. That readback is its only suspension, and
    /// comes after it has submitted every face and changed all it changes in
    /// the renderer: a capture dropped there leaves what a finished one
    /// does, `view`'s shadow maps at `settings.shadow_quality`, the
    /// capture's static local-light layers committed to its shadow cache
    /// and the pipelines specialised for its settings, which the next frame
    /// specialises, resizes and places again for its own as after any
    /// capture.
    #[allow(clippy::too_many_arguments)]
    pub async fn capture_specular_probe_async(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        view: &mut View,
        input: &FrameInput,
        settings: &Settings,
        center: Vec3,
        face_size: u32,
    ) -> Result<SpecularProbeRadiance, ProbeError> {
        assert!(
            view.renderer == self.id,
            "a view captures with the renderer it was created from (`View::new`)"
        );
        view.settle(false);
        if !center.is_finite() {
            return Err(ProbeError::InvalidProbe("coordinates must be finite"));
        }
        validate_face_size(face_size, &device.limits())?;
        validate_readback_size(face_size, &device.limits())?;
        self.ready_capture(device, queue, scene, view, (settings, None), false);
        let prefilter = ProbePrefilter::new(
            device,
            self.prefilter_programs(),
            face_size,
            capture_size(face_size),
        );
        let label = wgpu::CommandEncoderDescriptor {
            label: Some("author static specular probe"),
        };
        let mut encoder = device.create_command_encoder(&label);
        // A sky stage of the capture's own computes its tables and its
        // environment atlas's whole cycle for its position. The capture's
        // backdrop draw records the reflection sky (`VIEW_PROBE_CAPTURE` in
        // backdrop.wgsl): under a procedural sky, that atlas.
        let mut sky = crate::stages::sky::Sky::default();
        sky.prepare(
            (device, &self.shared.compiler),
            input,
            center,
            false,
            scene.applied_sky_layer(input),
        );
        sky.encode_planned((queue, &mut encoder), None);
        let sky = sky.capture_sky();
        // Each face renders at the capture size and is averaged into the
        // cube in its own submission, so no command buffer holds the GPU for
        // the whole capture.
        self.encode_capture(
            (device, queue),
            scene,
            view,
            (input, settings),
            (center, Capture::Bake),
            // A bake's views are its own: it is no part of a frame loop.
            &mut CaptureViews::new(device),
            (prefilter.face(), sky),
            (0..6, None),
            &mut encoder,
            |encoder, face| {
                prefilter.resolve_face(encoder, None, face);
                let face = std::mem::replace(encoder, device.create_command_encoder(&label));
                queue.submit([face.finish()]);
            },
        );
        // Commit the submitted capture's shadow layers before fallible readback.
        view.shadows.local.finish_capture();
        prefilter.encode(&mut encoder, None);
        let rgba16 = prefilter.read(device, queue, encoder).await?;
        Ok(SpecularProbeRadiance {
            face_size,
            texels: SpecularProbeTexels::Rgba16Float(rgba16),
        })
    }

    /// The prefilter's programs, made in place if no capture or compile job
    /// has made them: a bake or a refresh is never a planning pass.
    fn prefilter_programs(&mut self) -> Programs {
        self.shared
            .probe_prefilter
            .get(&self.shared.compiler)
            .expect("only a planning pass finds programs missing")
    }

    /// Readies `scene`, `view` and the pipelines for a capture with
    /// `settings`, as a frame's prepare does for its own; a live refresh's
    /// `timing` times the mip chains it builds.
    fn ready_capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        view: &mut View,
        (settings, timing): (&Settings, Option<&crate::timing::GpuTiming>),
        live_refresh: bool,
    ) {
        // Decals added since the last frame take their atlas first, and
        // decoded images their mip chains; materials take the frames their
        // meshes have now.
        scene.upload_decals(device, queue);
        // Object records set since the last frame, which it draws.
        scene.instances.objects.upload(queue);
        scene.materials.sync_frames(queue, &scene.rays);
        self.shared.build_mip_chains((device, queue), scene, timing);
        // Live refreshes preserve the primary frame's scene-wide anisotropy so
        // refreshing with a lower-preset secondary view does not churn material
        // groups; offline bakes (or a first refresh before any frame) take the
        // capture settings' own anisotropy.
        let anisotropy = live_refresh
            .then_some(self.shared.primary_scene_anisotropy)
            .flatten()
            .filter(|&(scene_id, _)| scene_id == scene.id)
            .map(|(_, aniso)| aniso)
            .unwrap_or_else(|| settings.anisotropic_filtering.clamp(settings.preset));
        scene
            .materials
            .set_anisotropy(device, &scene.render_textures, anisotropy);
        self.shared.pipelines.specialise_for(
            LayerConstants::new(&settings.diagnostics_in_effect().disable),
            scene,
            false,
        );
        // The capture draws into the frame's shadow maps, at the settings'
        // quality, and its groups bind them once its shadows are placed.
        // Planning passes keep existing shadow targets intact so committed
        // cascade layers are never discarded by discarded discovery draws.
        if !self.shared.compiler.planning() {
            view.shadows
                .resize(device, settings.shadow_quality.resolve(settings.preset));
        }
    }

    /// Encodes a capture at `center`, a bake or a live refresh
    /// (`capture`): its directional cascades, its local-light
    /// shadows, and its faces `faces` (of 0..6), each rendered into the
    /// face target `face` under a procedural sky's views `sky` (its
    /// sky-view table and environment atlas) and handed to `face_done`
    /// with its index, which resolves it. It fills `views`, the capture's
    /// views and what they draw, and writes their buffers: a bake's own,
    /// a planning capture's own, or those a renderer keeps across its
    /// refreshes, which so create none. A bake's caller commits its shadow
    /// layers once they are submitted (`finish_capture`).
    #[allow(clippy::too_many_arguments)]
    fn encode_capture(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        scene: &mut Scene,
        view: &mut View,
        (input, settings): (&FrameInput, &Settings),
        (center, capture): (Vec3, Capture<'_>),
        views: &mut CaptureViews,
        (target, sky): (&CaptureFace, Option<([wgpu::TextureView; 2], wgpu::Buffer)>),
        (faces, timing): (std::ops::Range<u32>, Option<&crate::timing::GpuTiming>),
        encoder: &mut wgpu::CommandEncoder,
        mut face_done: impl FnMut(&mut wgpu::CommandEncoder, u32),
    ) {
        if !scene.oceans.is_empty() {
            let size = target.color.texture().width();
            let camera = crate::view::probe_camera(center, 0);
            self.shared.ocean.encode(
                &self.shared.compiler,
                (device, queue, encoder),
                scene,
                settings.ocean,
                (&camera, [size; 2]),
                timing,
            );
        }
        scene.prepare_capture_inputs();
        let local_lights = !settings.diagnostics_in_effect().disable.local_lights;
        // The committed GI placement and atlas, what
        // the last submitted frame left, never a fresher frame's abandoned
        // updates, while dynamic GI is in effect.
        let dynamic_gi = self
            .shared
            .dynamic_gi
            .lights(scene)
            .filter(|_| self.dynamic_gi_in_effect(settings, scene).tier().is_some());
        let primary_sun = self.shared.prepare.capture(
            device,
            queue,
            scene,
            input,
            local_lights,
            (center, capture.content()),
            match &capture {
                Capture::Bake => (faces, false, 0),
                Capture::Refresh { hidden, .. } => (faces, true, *hidden),
            },
            settings
                .shadow_quality
                .resolve(settings.preset)
                .cascade_size(),
            &dynamic_gi.map_or(Default::default(), |(cascades, _)| cascades),
            views,
        );
        if dynamic_gi.is_some() {
            self.shared
                .dynamic_gi
                .copy_committed_sky(encoder, &views.frame);
        } else if matches!(input.environment, crate::FrameEnvironment::Sky(_))
            && let Some((_, axes)) = &sky
        {
            encoder.copy_buffer_to_buffer(
                axes,
                0,
                &views.frame,
                std::mem::offset_of!(crate::shading::uniforms::FrameUniform, diffuse_sky) as u64,
                96,
            );
        }
        let frame = crate::stages::shadows::local::ShadowFrame {
            eye: input.camera.eye,
            mask: input.visibility_mask,
            time: input.elapsed_seconds,
            primary_sun,
            layers: LayerConstants::new(&settings.diagnostics_in_effect().disable),
        };
        enum Shadows<'a> {
            Bake(crate::stages::shadows::local::CaptureShadows),
            Live(&'a RefreshShadows),
        }
        let local = match capture {
            Capture::Bake => Shadows::Bake(view.shadows.local.plan_capture(
                device,
                queue,
                &view.bindings,
                (scene, &mut views.instances),
                (center, &views.frame),
                frame,
                local_lights,
            )),
            Capture::Refresh { shadows, .. } => {
                shadows.prepare(
                    (device, queue),
                    &view.bindings,
                    (scene, &mut views.instances),
                    (center, &views.frame),
                    frame,
                    local_lights,
                    settings
                        .shadow_quality
                        .resolve(settings.preset)
                        .atlas_size(),
                );
                Shadows::Live(shadows)
            }
        };
        // Placing a bake's created the local atlases where none were.
        let maps = view.shadows.maps();
        if view.bindings.shadow_maps.directional != maps.directional {
            view.bindings.release_shadow_maps(maps);
        } else {
            view.bindings.shadow_maps = maps;
        }
        // Every list the capture draws is built.
        views.instances.upload(device, queue);
        views.ready_cascade_groups(|cascade, frame| {
            view.bindings.shadow_group(device, cascade, frame)
        });
        view.shadows.directional.encode_capture(
            encoder,
            scene,
            &mut self.shared.pipelines,
            (&views.casters, &views.instances),
            views.cascade_groups(),
            timing,
            self.shared.compiler.planning(),
        );
        match &local {
            Shadows::Live(shadows) => shadows.encode(
                &mut view.shadows.local,
                &self.shared.compiler,
                encoder,
                (scene, &mut self.shared.pipelines, &views.instances),
                timing,
            ),
            Shadows::Bake(local) => view.shadows.local.encode_capture(
                &self.shared.compiler,
                encoder,
                local,
                (scene, &mut self.shared.pipelines),
                &views.instances,
            ),
        }
        let environment = crate::view::bindings::EnvironmentViews::resolve(
            &scene.environments,
            &input.environment,
            sky.as_ref().map(|([sky_view, atlas], _)| [sky_view, atlas]),
        );
        // Surfaces here sample the installed probes (surface.wgsl).
        let generation = dynamic_gi.and_then(|_| self.shared.dynamic_gi.committed_generation());
        let dynamic_gi =
            dynamic_gi.map_or_else(|| self.shared.dynamic_gi.stand_in(), |(_, atlas)| atlas);
        for face in &views.faces {
            let buffers = [views.face_view(*face), &views.frame];
            // A live refresh keeps each face's groups across its calls; a
            // bake's and a planning capture's views are their own, so their
            // groups are too.
            let probes = || {
                scene
                    .specular_probes()
                    .unwrap_or(&view.bindings.empty_probes)
            };
            let [lit, unlit] = match &local {
                Shadows::Live(shadows) => view.bindings.refresh_groups(
                    device,
                    face.face as usize,
                    scene,
                    &environment,
                    buffers,
                    views.clusters.buffer(),
                    shadows.bindings(&view.shadows.local),
                    (dynamic_gi, generation),
                ),
                Shadows::Bake(local) => [
                    view.bindings.lit_group(
                        device,
                        scene,
                        &environment,
                        buffers,
                        probes(),
                        views.clusters.buffer(),
                        view.bindings.static_local_shadows(&local.records),
                        dynamic_gi,
                    ),
                    view.bindings.unlit_group(
                        device,
                        scene,
                        &environment,
                        views.face_view(*face),
                        &views.frame,
                    ),
                ],
            };
            view.opaque.encode_capture(
                &self.shared.compiler,
                encoder,
                scene,
                &mut self.shared.pipelines,
                (&views.lists[face.list], &views.instances),
                target,
                &unlit,
                &lit,
                timing,
            );
            face_done(encoder, face.face);
        }
    }

    /// [`Self::capture_specular_probe_async`], blocking until it completes.
    /// Native-only: a browser cannot block on WebGPU, and awaits the
    /// asynchronous form.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_specular_probe(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut Scene,
        view: &mut View,
        input: &FrameInput,
        settings: &Settings,
        center: Vec3,
        face_size: u32,
    ) -> Result<SpecularProbeRadiance, ProbeError> {
        pollster::block_on(self.capture_specular_probe_async(
            device, queue, scene, view, input, settings, center, face_size,
        ))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
