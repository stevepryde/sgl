//! Reflections: ambient occlusion of opaque surfaces' ambient light,
//! environment and probe specular, the screen-space method, world-space
//! rays, and their one composition.
pub(crate) mod planar;
pub(crate) mod probe_culling;
pub(crate) mod source;
pub(crate) mod velvet;
pub(crate) mod world;

use crate::scene::probes::UploadedProbes;
use crate::settings::{ReflectionMethod, WorldSpaceReflections};
use crate::view::bindings::FogVolume;
use crate::view::compile::Compiled;
use crate::view::effective::{Effective, ScreenSpace};
use crate::view::frame::FrameContext;
use crate::view::pipelines::LitConstants;
use crate::view::post_fx::PostFx;
use crate::view::targets::{AMBIENT_VISIBILITY_FORMAT, AMBIENT_VISIBILITY_OPEN, SharedTargets};

/// The virtual-point depth shared by the reflection methods.
static REPROJECTION: crate::shading::Module = crate::shading::Module {
    name: "reflection_reprojection",
    source: sgl_post_fx::embed_wgsl!("reprojection.wgsl"),
    deps: &[],
};

/// Wicked Engine's SSR temporal reprojection, which Velvet and world-space
/// rays accumulate through. Reads `temporal_current`, `temporal_history`,
/// `temporal_depth_history` and `linear_sampler`.
static TEMPORAL_REPROJECTION: crate::shading::Module = crate::shading::Module {
    name: "temporal_reprojection",
    source: sgl_post_fx::embed_wgsl!("temporal_reprojection.wgsl"),
    deps: &[&crate::shading::LUMINANCE, &crate::shading::DEPTH],
};

/// Reflections, in three operations. `mark` draws the planar coverage mask
/// of the reflectors the view shows, before the screen-space method's
/// inputs are made; the transparent stage draws between the other two.
/// `complete` culls the probe collection per tile, takes the share of
/// each receiver's ambient light its ambient visibility hides out of the
/// opaque beauty, and adds its environment and probe specular, writing the
/// composite and, while a screen-space method runs, the incident
/// radiance. Direct hardware rays omit that method and its incident draw.
/// Otherwise `resolve` runs the screen-space method over the surface and
/// the incident radiance, which returns premultiplied radiance and
/// confidence (Crystal through the lent post-effect context, or Velvet);
/// the planar method writes each reflector's picture over its surfaces,
/// which the method left untraced, in that result; world-space rays fill
/// the result's misses with what they reach (moving objects, or
/// everything), from opaque surfaces not under a receiver; one
/// composition adds both to the composite's opaque
/// lobes, giving a lobe under a receiver its fallback alone, since the
/// result there is the receiver's, which `resolve` returns for the blended
/// draw. Another method returns the same and plugs in beside these.
///
/// Reads: the G-buffer, colour, ambient light, depth, motion and source
/// identity, the surface (the surface depth and receiver layer), the
/// reflection camera, the ambient visibility opaque passes on
/// when ambient occlusion ran, the scene's
/// environment, probes and DFG table, the lent post-effect context
/// (Crystal), the ray-hit lit group 0 and the scene's group 1 (world rays).
/// Writes: the composite; its own incident radiance and probe tiles, and
/// each method's own targets, the planar method its pictures into the
/// screen-space method's result.
/// Honours: ambient occlusion (whether it ran), screen-space reflections
/// (method and half resolution), world-space reflections, the fog
/// (completion fogs from its volume), the source-environment diagnostics
/// layer.
/// Timing groups: `probe culling`, `reflection source completion`, `SSR *`
/// (Crystal, through the context), `Godot SSR *` (Velvet), `planar
/// reflection`, `world reflection
/// classify`, `world reflection rays`, `world reflection denoise`,
/// `reflection composition`.
/// History: Velvet's and world rays' accumulation, each continuing from the
/// view's last finished frame where it ran in it, and dropped while it does
/// not run; Crystal's is in the context.
pub(crate) struct Reflections {
    /// Probe culling, source completion and composition.
    source: source::ReflectionSource,
    /// Completion's and composition's `source::ReflectionEnvironment`.
    environment_parameters: wgpu::Buffer,
    /// While Velvet is the screen-space method.
    velvet: Compiled<velvet::Velvet>,
    /// While world-space rays run.
    world: Option<world::WorldReflections>,
    /// While the view shows a planar reflector's picture.
    planar: Option<planar::Planar>,
    /// Full ambient visibility, which completion and composition read in
    /// frames without ambient occlusion.
    full_visibility: wgpu::TextureView,
    /// The planar coverage mask of a view that shows no reflector: one
    /// texel that marks none (`shading::planar_coverage`).
    uncovered: wgpu::TextureView,
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Reflections {
    /// Whether it holds the planar method, with its targets.
    pub(crate) fn holds_planar(&self) -> bool {
        self.planar.is_some()
    }

    /// The planar method's own result, in a frame without a screen-space
    /// method.
    pub(crate) fn planar_result(&self) -> Option<&wgpu::TextureView> {
        self.planar.as_ref()?.own_result()
    }

    /// Velvet, once a frame ran it.
    pub(crate) fn velvet(&self) -> Option<&velvet::Velvet> {
        self.velvet.ready()
    }

    /// The world-space reflection stage, once a frame ran it.
    pub(crate) fn world(&self) -> Option<&world::WorldReflections> {
        self.world.as_ref()
    }
}

impl Reflections {
    /// Reflections at `size`, with source completion built for the
    /// `first_frame` the renderer expects.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: [u32; 2],
        first_frame: &Effective,
    ) -> Self {
        let variant = source_variant(first_frame);
        Self {
            source: source::ReflectionSource::new(device, size, variant),
            environment_parameters: source::environment_uniform(device, 0., 1.),
            velvet: Compiled::default(),
            world: None,
            planar: None,
            full_visibility: crate::counters::texture_init(
                device,
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("full ambient visibility"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: AMBIENT_VISIBILITY_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::bytes_of(&AMBIENT_VISIBILITY_OPEN),
            )
            .create_view(&Default::default()),
            uncovered: crate::shading::planar_coverage::none(device, queue),
        }
    }

    /// Sizes source completion for `size`, and lets go of every method's
    /// groups, which bind the view's targets its resize replaced (#1007).
    pub fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        self.source.resize(device, size);
        self.forget_methods();
    }

    /// Lets go of every reflection pass's groups when an optional G-buffer
    /// target (`material`, `anisotropy`, `source_id`) is replaced without a
    /// resize.
    pub fn forget_inputs(&mut self) {
        self.source.forget_inputs();
        self.forget_methods();
    }

    fn forget_methods(&mut self) {
        if let Some(velvet) = self.velvet.ready_mut() {
            velvet.forget_inputs();
        }
        if let Some(world) = &mut self.world {
            world.forget_inputs();
        }
        if let Some(planar) = &mut self.planar {
            planar.forget_inputs();
        }
    }

    /// The deferred dynamic GI light completion kept in the last frame for
    /// `DiagnosticTarget::DynamicGiLight`, where the view defers its sample
    /// and `Diagnostics::capture_dynamic_gi_light` asks for it.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn deferred_light(&self) -> Option<&wgpu::TextureView> {
        self.source.deferred_light()
    }

    /// Incident radiance for the screen-space method, including environment
    /// and probe specular; `None` while no method runs. The transparent
    /// stage draws into it between `complete` and `resolve`.
    pub fn incident(&self) -> Option<&wgpu::TextureView> {
        self.source.incident()
    }

    /// Probe culling and source completion: the opaque beauty with its
    /// ambient light occluded by `ambient_occlusion` (the opaque stage's
    /// visibility, when it ran), and environment and probe specular occluded
    /// by it, into the composite and, while a screen-space method runs, the
    /// incident radiance. Where a pixel's lit pass left the dynamic GI
    /// cascades' light to completion (`Effective::deferred_gi`), completion
    /// samples them there and its response to that light joins its ambient
    /// light, which the ambient occlusion occludes as the rest of it.
    pub fn complete(
        &mut self,
        ctx: &mut FrameContext<'_>,
        ambient_occlusion: Option<&wgpu::TextureView>,
    ) {
        // `traced`: alpha roughness below which SSR traces a receiver's
        // reflected lobe (the coat of a coated receiver, else the base); 0
        // keeps every lobe's environment specular when SSR is off. `fade`:
        // the width of the fade below it.
        let (traced, fade) = traced(ctx);
        let frame = &ctx.values.frame;
        crate::counters::write_buffer(
            ctx.queue,
            &self.environment_parameters,
            0,
            bytemuck::bytes_of(&source::ReflectionEnvironment {
                yaw: frame.reflection_yaw,
                intensity: frame.reflection_intensity,
                fade,
                traced,
            }),
        );
        let probes = ctx
            .scene
            .specular_probes()
            .unwrap_or(&ctx.bindings.empty_probes);
        let variant = source_variant(ctx.effective);
        if !variant.incident
            && self.source.incident().is_some()
            && let Some(world) = &mut self.world
        {
            // Both cached depth parities can bind the old screen result.
            world.forget_inputs();
        }
        self.source.use_variant(ctx.device, variant);
        // While the view shows a planar reflector it composes with a
        // variant of its own; the one it takes when the reflector leaves
        // is asked for with it, so turning away creates nothing.
        let without_planar = source::Variant {
            composition: ctx.effective.screen_space.is_some()
                || ctx.effective.world_space != WorldSpaceReflections::Off,
            ..variant
        };
        if without_planar != variant {
            self.source.ask_variant(ctx.compiler, without_planar);
        }
        let visibility = visibility(&self.full_visibility, ambient_occlusion);
        let fog = ctx.bindings.fog();
        let sky = ctx.bindings.environment().pmrem.clone();
        let deferred_gi = deferred_gi(ctx.effective, ctx.bindings, ctx.scene);
        let inputs = source_inputs(
            ctx,
            probes,
            (fog, &sky),
            &self.environment_parameters,
            &visibility,
            deferred_gi,
        );
        self.source.encode(
            ctx.encoder,
            (ctx.device, ctx.compiler),
            ctx.queue,
            inputs,
            ctx.timing,
        );
    }

    /// Before the screen-space method's inputs are made (`PostFx::begin`,
    /// Crystal's; `resolve`, Velvet's), after the receivers: the planar
    /// coverage mask of `pictures`, the planar reflectors' the view shows
    /// (the planar method kept with its targets while `keep`), which those
    /// inputs read to leave a reflector's surface untraced and `resolve`
    /// takes back; a view that shows none gets a mask that marks nothing.
    pub fn mark(
        &mut self,
        ctx: &mut FrameContext<'_>,
        (pictures, keep): (&[planar::Picture], bool),
    ) -> wgpu::TextureView {
        // The planar method lives while the view holds a reflected view,
        // shown or kept, so a reflector that returns makes no pipeline; its
        // targets only while it shows a picture.
        if pictures.is_empty() {
            self.idle_planar(keep);
            return self.uncovered.clone();
        }
        self.planar
            .get_or_insert_with(|| planar::Planar::new(ctx.device))
            .mark(ctx, pictures)
            .clone()
    }

    /// A view with no pictures may keep programs, never picture targets.
    /// A skipped producer will not rebind its method inputs this frame.
    pub fn idle_planar(&mut self, keep: bool) {
        if !keep {
            self.planar = None;
        } else if let Some(planar) = &mut self.planar {
            planar.release_targets();
        }
    }

    pub fn forget_picture_bindings(&mut self) {
        self.source.forget_composition();
        if let Some(velvet) = self.velvet.ready_mut() {
            velvet.forget_coverage();
        }
        if let Some(world) = &mut self.world {
            world.forget_inputs();
        }
    }

    /// Settles the last render's histories: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        if let Some(velvet) = self.velvet.ready_mut() {
            velvet.settle(finished);
        }
        if let Some(world) = &mut self.world {
            world.settle(finished);
        }
    }

    /// After the transparent stage drew into the incident radiance: the
    /// screen-space method over the surface but where `covered`, the
    /// frame's planar coverage mask (`mark`), holds a reflector's surface,
    /// each of `pictures`, the planar reflectors' the view shows, over its
    /// reflector's surfaces in the method's result, world-space rays
    /// filling that result's misses on opaque surfaces, and their
    /// composition into the composite. Returns the frame's method
    /// result, which receivers that are the surface compose; `None` while
    /// no method runs and no picture shows.
    pub fn resolve(
        &mut self,
        ctx: &mut FrameContext<'_>,
        post_fx: Option<&mut PostFx>,
        ambient_occlusion: Option<&wgpu::TextureView>,
        (pictures, covered): (&[planar::Picture], &wgpu::TextureView),
    ) -> Option<wgpu::TextureView> {
        let screen_space = ctx.effective.screen_space;
        // A method that does not run keeps no history.
        if !screen_space.is_some_and(|ssr| ssr.method == ReflectionMethod::Velvet) {
            self.velvet.clear();
        }
        let reach = ctx.effective.world_space;
        let lit = (reach != WorldSpaceReflections::Off).then(|| LitConstants {
            ray_hdr: ctx.scene.ray_emission.reflects(reach),
            ray_toon: ctx.scene.materials.counts.holds_toon(),
            ..LitConstants::of(ctx.scene)
        });
        if reach == WorldSpaceReflections::Off {
            self.world = None;
        }
        let (traced, fade) = traced(ctx);
        // World-space rays are asked for before the screen-space method,
        // which a planning pass may end while Velvet's programs compile.
        if let Some(lit) = lit {
            let world = self.world.get_or_insert_with(|| {
                world::WorldReflections::new(
                    ctx.device,
                    &ctx.bindings.lit,
                    &ctx.bindings.scene,
                    ctx.sizes.render,
                )
            });
            #[cfg(feature = "diagnostics")]
            world.paths.observe(
                ctx.effective.ray_observation,
                ctx.effective.ray_observation && ctx.ray_frames.ready(ctx.compiler),
            );
            world.programs((ctx.device, ctx.compiler), lit, ctx.hardware_rays, reach);
        }
        let t = ctx.targets;
        let surface = ctx.surface;
        let camera = ctx.views.reflection_camera;
        let traced_screen = if let Some(ScreenSpace {
            method,
            half_resolution,
            ..
        }) = screen_space
        {
            Some(match method {
                ReflectionMethod::Crystal => post_fx
                    .expect("Crystal SSR runs in the post-effect context")
                    .screen_space_reflections(
                        ctx.device,
                        ctx.queue,
                        ctx.encoder,
                        ctx.input.frame_time_ms / 1000.,
                        half_resolution,
                        &self.source.incident,
                        (surface.depth, &t.motion),
                        // The planar method draws its pictures over it.
                        !pictures.is_empty(),
                        ctx.timing,
                    )
                    .clone(),
                // A planning pass that lacks Velvet's programs leaves the
                // rest of the stage to the pass after its job.
                ReflectionMethod::Velvet => self
                    .velvet
                    .get(ctx.compiler, "Velvet reflections", || velvet::Velvet::new)?
                    .encode(
                        ctx.device,
                        ctx.queue,
                        ctx.encoder,
                        ctx.sizes.render,
                        half_resolution,
                        velvet::Inputs {
                            depth: surface.depth,
                            opaque_depth: &t.depth,
                            receivers: surface.receivers,
                            normal: &t.normal,
                            material: &t.material,
                            f0: &t.f0,
                            covered,
                            radiance: &self.source.incident,
                            motion: &t.motion,
                            camera,
                            frame: ctx.history,
                        },
                        ctx.timing,
                    )
                    .clone(),
            })
        } else {
            None
        };
        // The frame's method result: the screen-space method's, with each
        // planar reflector's picture written over its surfaces in it.
        let reflected = if pictures.is_empty() {
            traced_screen
        } else {
            Some(
                self.planar
                    .as_mut()
                    .expect("`mark` made the planar method")
                    .encode(ctx, pictures, traced_screen.as_ref()),
            )
        };
        // Water alone needs no opaque fallback target or composition.
        if ctx.effective.trace.is_none() && reach == WorldSpaceReflections::Off {
            return reflected;
        }
        // Direct rays have no screen contribution outside planar pictures.
        let screen = reflected.as_ref().unwrap_or(&self.source.empty).clone();
        let world_space = if let Some(lit) = lit {
            let world = self.world.as_mut().expect("asked for its programs above");
            world.encode(
                #[cfg(feature = "diagnostics")]
                ctx.ray_frames,
                ctx.encoder,
                (ctx.device, ctx.compiler),
                ctx.queue,
                [ctx.bindings.ray_hit_lit(), &ctx.scene.scene_group],
                ctx.scene.materials.ray_maps(),
                lit,
                ctx.hardware_rays,
                reach,
                ctx.history,
                ctx.sizes.render,
                world::Inputs {
                    depth: &t.depth,
                    surface_depth: surface.depth,
                    normal: &t.normal,
                    material: &t.material,
                    f0: &t.f0,
                    anisotropy: &t.anisotropy,
                    motion: &t.motion,
                    source_id: &t.source_id,
                    screen_space: &screen,
                    direct: screen_space.is_none(),
                    camera,
                    traced,
                    fade,
                },
                ctx.timing,
            );
            Some(world.output())
        } else {
            None
        };
        // Composition completes the opaque surface, so it precedes the
        // alpha-blended mist as source completion's specular does.
        let probes = ctx
            .scene
            .specular_probes()
            .unwrap_or(&ctx.bindings.empty_probes);
        let visibility = visibility(&self.full_visibility, ambient_occlusion);
        let fog = ctx.bindings.fog();
        let sky = ctx.bindings.environment().pmrem.clone();
        let deferred_gi = deferred_gi(ctx.effective, ctx.bindings, ctx.scene);
        let inputs = source_inputs(
            ctx,
            probes,
            (fog, &sky),
            &self.environment_parameters,
            &visibility,
            deferred_gi,
        );
        self.source.compose(
            ctx.encoder,
            ctx.device,
            inputs,
            surface.depth,
            &screen,
            world_space,
            ctx.timing,
        );
        reflected
    }
}

/// What source completion is built for under `effective`.
fn source_variant(effective: &Effective) -> source::Variant {
    source::Variant {
        environment: effective.source_environment,
        // Only screen-space traversal reads the incident radiance.
        incident: effective.screen_space.is_some(),
        composition: effective.trace.is_some(),
        deferred_gi: effective.deferred_gi,
        capture_light: effective.capture_dynamic_gi_light,
    }
}

/// The alpha roughness below which a surface's traced lobe takes the
/// frame's method result (a screen-space method's, or a planar reflector's
/// picture under the selected method's cutoff), and the width of its fade
/// below that (0 and 0 with no result). The methods compare perceptual
/// roughness with their own cutoff.
fn traced(ctx: &FrameContext<'_>) -> (f32, f32) {
    ctx.effective
        .trace
        .map_or((0., 0.), |trace| (trace.cutoff * trace.cutoff, trace.fade))
}

/// The visibility completion reads: the opaque stage's, or `full`
/// visibility.
fn visibility(
    full: &wgpu::TextureView,
    ambient_occlusion: Option<&wgpu::TextureView>,
) -> wgpu::TextureView {
    ambient_occlusion.unwrap_or(full).clone()
}

/// What completion's deferred dynamic GI light reads where `effective`
/// defers the sample.
fn deferred_gi<'p>(
    effective: &Effective,
    bindings: &'p crate::view::bindings::FrameBindings,
    scene: &'p crate::Scene,
) -> Option<source::DeferredGi<'p>> {
    effective.deferred_gi.then_some(source::DeferredGi {
        generation: bindings.gi_generation,
        frame: &bindings.frame,
        atlas: bindings.dynamic_gi_atlas(),
        grid: scene.light_grid.view(),
        sampler: &scene.gi_sampler,
    })
}

/// Source completion's and composition's inputs: `probes`, the frame's
/// `fog` volume, the frame environment's PMREM atlas (`sky`, as group 0
/// binds it) and `parameters` (`source::ReflectionEnvironment`) with the
/// frame's targets, scene and camera, occluded by `visibility`.
fn source_inputs<'a: 'p, 'p>(
    ctx: &FrameContext<'a>,
    probes: &'p UploadedProbes,
    (fog, sky): (FogVolume<'p>, &'p wgpu::TextureView),
    parameters: &'p wgpu::Buffer,
    visibility: &'p wgpu::TextureView,
    deferred_gi: Option<source::DeferredGi<'p>>,
) -> source::Inputs<'p> {
    let t: &'a SharedTargets = ctx.targets;
    let scene: &'a crate::Scene = ctx.scene;
    let environments = &scene.environments;
    source::Inputs {
        fog,
        frame_fog: ctx
            .effective
            .fog_layout(ctx.input)
            .map(|layout| source::SourceFog {
                defer_composite: ctx.effective.waterline.is_some(),
                layout,
                sky_affect: ctx.input.fog.sky_affect.clamp(0., 1.),
            }),
        camera: ctx.views.reflection_camera,
        scene: &t.color,
        ambient: &t.ambient,
        output: &t.composite,
        normal: &t.normal,
        anisotropy: &t.anisotropy,
        f0: &t.f0,
        depth: &t.depth,
        lookup_tables: &scene.lookup_tables,
        ambient_occlusion: visibility,
        deferred_gi,
        environment: source::Environment {
            sky,
            sampler: &environments.sampler,
            parameters,
            material: &t.material,
            probes,
        },
    }
}
