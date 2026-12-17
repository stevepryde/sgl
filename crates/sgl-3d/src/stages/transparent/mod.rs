//! Transparent: blended receivers as the surface, the volume layers, the
//! transmission copy, blended, transmissive and additive surfaces, mist and
//! distortion.
mod blended;
pub(crate) mod effects;
pub(crate) mod footprints;
pub(crate) mod heat;
pub(crate) mod mist;
pub(crate) mod particles;
pub(crate) mod sprites;
pub(crate) mod transmission;
pub(crate) mod volumes;

use crate::content::material::AlphaMode;
use crate::scene::shaders::{ShadingChange, ShadingChanges};
use crate::shading::bind::{self, BindingTier, BlendedTrace};
use crate::view::FrameViews;
use crate::view::cached_group::{Alternating, CachedGroup};
use crate::view::compile::{Compiled, Creator};
use crate::view::effective::CompositeDraws;
use crate::view::frame::FrameContext;
use crate::view::pipelines::GeometryPass;
use crate::view::targets::{SharedTargets, attachment};

/// The beauty a transparent draw composes onto.
pub(crate) enum Beauty<'a> {
    /// The reflections' incident radiance, before they trace it, so
    /// reflections show the draws.
    Incident(&'a wgpu::TextureView),
    /// The shared composite, after reflections are composed, with what the
    /// screen-space method returned while one ran, which receivers that are
    /// the surface compose into their traced lobe. While the frame binds the
    /// temporal masks (`Effective::temporal_masks`), these draws also write
    /// them, AMD's reactive and transparency and composition masks, which
    /// are cleared here and, where the view's camera list holds a set the
    /// temporal composition marks (`composed`) or the view draws an
    /// instance footprint, marked by that pass first.
    Composite {
        reflections: Option<&'a wgpu::TextureView>,
    },
}

/// Transparent: the camera's masked sprite batches' depth and motion over
/// the opaque depth (`encode_sprite_depth`, `sprites`); the receiver pass
/// (`encode_receivers`), which draws the
/// blended receivers of screen-space reflections as the surface; the volume
/// layers (`encode_volumes`), while volume paths are in effect, of the
/// blended materials whose shader reads its volume path, which both blended
/// draws read; then masked sprites' colour, blended surfaces,
/// transmissive ones among them, and blended sprite batches back to
/// front, and additive glow and ground mist, drawn (`encode`) in one pass
/// into the reflections' incident radiance while they trace it and in one
/// onto the composite (D-174), each fogged from the frame's fog volume
/// where it lies, then heat distortion (`encode_heat`), over the pixels
/// its plumes reach alone. On a device of the Extended binding tier, in a
/// frame whose blended list holds a transmissive material, the draw onto
/// the composite copies it with its mips (`transmission`) after masked
/// sprites' colour, which then has a pass of its own, and before the rest;
/// the transmissive surfaces sample the copy. Elsewhere, and in the draw
/// into the incident radiance, they blend the light behind them through.
/// While the frame has the
/// temporal masks and the scene
/// holds an opaque or masked material whose shading may change where its
/// geometry stands still (its normal layers move or it has a game's
/// shader), the draw onto the composite first marks the surfaces whose
/// shading changes in this frame (`Scene::shading_changes`) in the
/// transparency and composition mask, at the opaque depth (a masked
/// material whose shader's inputs were edited over its footprint in front
/// of it), as AMD's FSR
/// sample marks its animated textures after its lighting and before its
/// translucency (`samples/fsrapi/config/fsrapiconfig.json`, its render
/// modules' order; SDK 1.1.4, MIT, see LICENSE-amd-fidelityfx.txt); in the
/// same pass, where the view draws them, the instance footprints
/// (`footprints`, the register's M-23): where changed live instances stand.
///
/// Reads: the camera's blended draw list with its lit group 0 and the
/// geometry pipelines, the camera's opaque draw list (its sets whose
/// material's shading changes, with the temporal masks), its unlit group 0 (with the
/// fog volume), the view's footprint draws with the scene's object records
/// (with the temporal masks), the opaque depth
/// (written by masked sprites' depth, copied into the surface depth, and
/// tested by every other draw but the receiver pass), the surface depth
/// and the screen-space method's result (receivers that are the surface),
/// the scene's transient geometry (glow, heat and mist) and the camera's
/// sprite batches (`view::sprites`), the beauty it draws
/// onto (the composite copied for transmission), its volume layers (the
/// blended draws, and the second exit layer's pass the exit layer).
/// Writes: the opaque depth and the G-buffer's motion (masked sprites);
/// the surface depth, the receiver layer and the G-buffer's motion
/// (the receiver pass); its volume layers (the volumes' nearest faces over
/// the far value); its transmission copy; its mist
/// positions and its blended sprites' order, ordered from the view; that beauty
/// in place; the temporal masks while the frame has them; the completed scene in place
/// (heat) through its own snapshot of it.
/// Blended surfaces write no other depth, motion or G-buffer.
/// Honours: the receiver pass and volume paths (the effective
/// configuration's), atmosphere (mist), heat distortion, the temporal masks,
/// the effects and atmosphere diagnostics layers.
/// Timing groups: `sprites` (masked sprites' depth), `receivers`,
/// `volume layers`, `temporal composition` (the moving opaque surfaces'
/// mask and the instance footprints), `transmission copy`, `transparent`
/// (masked sprites' colour, blended surfaces and sprites, glow and mist,
/// both draws), `heat distortion`.
/// History: none; the receiver pass rebuilds the surface, the volume layers
/// are drawn from the frame's geometry and the copy is made again every
/// frame they run.
pub(crate) struct Transparent {
    /// Glow pipelines and the group binding the current opaque depth and exposure.
    glow: Compiled<effects::Effects>,
    pub particles: particles::Particles,
    /// The glow's group over the frame's depth and `exposure`, made with
    /// its programs and again when the targets are.
    glow_group: Alternating<wgpu::TextureView, wgpu::BindGroup>,
    mist: Compiled<mist::Mist>,
    /// Sprite batches' pipelines and this view's orders of them.
    sprites: sprites::Sprites,
    /// The instance footprints' pipelines.
    footprints: footprints::Footprints,
    heat: Compiled<heat::Heat>,
    /// The frame exposure that glow reads.
    exposure: wgpu::TextureView,
    /// No screen-space result, which the blended draws bind while none
    /// composes, and no transmission copy, which they bind on the Extended
    /// binding tier while none holds the frame: 1×1, zero.
    no_reflections: wgpu::TextureView,
    /// The blended group 3 of the draw into the incident radiance, which
    /// composes nothing, and of the draw onto the composite.
    blended: [BlendedGroup; 2],
    /// The copy of the composed frame transmissive surfaces sample.
    transmission: Compiled<transmission::Transmission>,
    /// The volume layers a game's shader measures its volume path from.
    volumes: volumes::Volumes,
    /// The device's binding tier, which binds the copy on `Extended`.
    tier: BindingTier,
}

/// A blended draw's group 3 (`shading::bind::blended`), kept while it binds
/// the same method result and surface depth, and its `BlendedTrace`
/// uniform, written when the values change.
struct BlendedGroup {
    group: CachedGroup,
    trace: wgpu::Buffer,
    written: Option<BlendedTrace>,
    planar: bool,
}

impl Transparent {
    /// The stage over `blended`
    /// group 3 (`shading::bind::blended`) of the device's binding `tier` for
    /// its blended draws, its glow reading the frame's `exposure`
    /// multiplier (`stages::exposure::Exposure::view`).
    pub fn new(
        device: &wgpu::Device,
        blended: &wgpu::BindGroupLayout,
        exposure: &wgpu::TextureView,
        tier: BindingTier,
    ) -> Self {
        let group = |label| BlendedGroup {
            group: CachedGroup::new(blended.clone()),
            trace: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size_of::<BlendedTrace>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            written: None,
            planar: false,
        };
        Self {
            exposure: exposure.clone(),
            glow: Compiled::default(),
            particles: Default::default(),
            glow_group: Alternating::default(),
            mist: Compiled::default(),
            sprites: Default::default(),
            footprints: Default::default(),
            heat: Compiled::default(),
            no_reflections: crate::view::targets::target(
                device,
                "no screen-space reflections",
                [1, 1],
                crate::shading::gbuffer::COLOR,
            ),
            blended: [
                group("blended incident trace"),
                group("blended composite trace"),
            ],
            transmission: Compiled::default(),
            volumes: volumes::Volumes::new(device, blended),
            tier,
        }
    }

    /// The Receivers step: when the effective configuration runs it and the
    /// camera's blended list holds receivers, copies the opaque depth into
    /// the surface depth and draws the list's receiver batches over it with
    /// the frame's jittered view, tested strictly nearer and written: each
    /// receiver's traced lobe into the receiver layer and its unjittered
    /// motion into the G-buffer's. Returns whether it drew, after which the
    /// surface is the surface targets'.
    pub fn encode_receivers(&self, ctx: &mut FrameContext<'_>) -> bool {
        let targets: &SharedTargets = ctx.targets;
        let Some(surface) = &targets.surface else {
            return false;
        };
        if !ctx.effective.receivers || !ctx.views.blended.holds_receivers(ctx.scene) {
            return false;
        }
        ctx.encoder.copy_texture_to_texture(
            targets.depth.texture().as_image_copy(),
            surface.depth.texture().as_image_copy(),
            targets.depth.texture().size(),
        );
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blended receivers"),
            color_attachments: &[
                attachment(&surface.receivers),
                loaded(attachment(&targets.motion), true),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &surface.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("receivers")),
            ..Default::default()
        });
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        ctx.views.blended.draw(
            ctx.scene,
            ctx.pipelines,
            &ctx.views.instances,
            &mut pass,
            GeometryPass::Receivers,
        );
        true
    }

    /// The Receivers and volume layers step's second part, after the
    /// receivers: when the effective
    /// configuration has volume paths and the camera's blended list holds a
    /// material whose shader reads its volume path, copies the opaque depth
    /// into each volume layer and draws those materials' batches over it
    /// (`volumes`), which this frame's blended draws then bind; otherwise
    /// they bind the opaque depth in their place. Returns whether it drew.
    /// Without volume paths it frees the layers, and the blended groups
    /// that bound them let go of them.
    pub fn encode_volumes(&mut self, ctx: &mut FrameContext<'_>) -> bool {
        if !ctx.effective.volume_paths {
            if self.volumes.release() {
                for blended in &mut self.blended {
                    blended.group.forget();
                }
            }
            return false;
        }
        self.volumes.encode(ctx, &self.no_reflections)
    }

    /// The Masked sprites step, first of Frame item 7: the camera's masked
    /// sprite batches' depth over the opaque depth and their motion into
    /// the G-buffer's (`sprites::Sprites::encode_depth`), before the
    /// receiver pass copies the opaque depth. Returns whether it drew.
    pub fn encode_sprite_depth(&mut self, ctx: &mut FrameContext<'_>) -> bool {
        self.sprites.encode_depth(ctx)
    }

    /// Orders the camera's blended sprite batches from the view's eye for
    /// the frame's draws (`encode`).
    pub fn order_sprites(&mut self, ctx: &FrameContext<'_>) {
        self.sprites.order(ctx);
    }

    /// Orders the scene's mist from the view's eye for the frame's draws
    /// (`encode`), in a frame that draws it.
    pub fn order_mist(&mut self, ctx: &FrameContext<'_>) {
        if ctx.effective.composite.mist {
            let mist = self.mist.get(ctx.compiler, "mist", || {
                let unlit = ctx.bindings.unlit.clone();
                let queue = ctx.queue.clone();
                move |creator: &Creator<'_>| mist::Mist::new(creator, &queue, &unlit)
            });
            if let Some(mist) = mist {
                let depth = ctx.targets.depth.texture();
                mist.order(
                    ctx.device,
                    ctx.queue,
                    &ctx.scene.transient,
                    ctx.values,
                    [depth.width(), depth.height()],
                );
            }
        }
    }

    pub fn forget_picture(&mut self) {
        let composite = &mut self.blended[1];
        if composite.planar {
            composite.group.forget();
            composite.planar = false;
        }
    }

    /// Lets go of the glow's groups, the heat's snapshot, the transmission
    /// copy and the targets their groups bind.
    pub fn resize(&mut self) {
        self.glow_group.forget();
        self.particles.resize();
        if let Some(heat) = self.heat.ready_mut() {
            heat.release();
        }
        if let Some(transmission) = self.transmission.ready_mut() {
            transmission.release();
        }
        // The blended draws' groups and the volume layers' bind the depth
        // the resize replaced (#1007).
        for blended in &mut self.blended {
            blended.group.forget();
        }
        self.volumes.release();
    }

    /// Masked sprites' colour, blended surfaces and sprites, glow and mist
    /// onto `beauty`, in one pass (`begin`), since all write the same
    /// attachments and test the same depth; in two where the draw copies
    /// the composed frame for transmission, which masked sprites' colour
    /// precedes and the rest follows.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>, beauty: Beauty<'_>) {
        let targets: &SharedTargets = ctx.targets;
        // The draw's slot in `blended`, and the method's result it composes.
        let (beauty, temporal_masks, (trace, reflections)) = match beauty {
            Beauty::Incident(view) => (view, None, (0, None)),
            Beauty::Composite { reflections } => {
                (&targets.composite, composite_masks(ctx), (1, reflections))
            }
        };
        // A view whose antialiasing reads the masks makes the footprints'
        // programs in its first frame, planned (`Renderer::compile`) or
        // not, since any instance edit brings them into a frame (M-23).
        if trace == 1 && (ctx.effective.taa || ctx.effective.fsr) {
            self.footprints.programs(ctx);
        }
        // The first pass that writes the temporal masks clears them: the
        // temporal composition's where the view's frame marks a surface
        // whose shading changes or a footprint, else the first pass onto
        // the beauty.
        let composite = ctx.effective.composite;
        let composition =
            temporal_masks.filter(|_| composite.moving_surfaces || composite.footprints);
        if let Some(masks) = composition {
            self.encode_composition(ctx, masks);
        }
        let mut cleared = composition.is_some();
        let masks = temporal_masks.is_some();
        // What the pass draws is made ready before it begins: the sprites'
        // programs, the copy and the blended group, the glow's programs
        // and group, and the mist, none where it does not draw, and in a
        // planning pass while they are missing.
        let mut masked = self.sprites.ready_masked(ctx, masks);
        let sprites = self.sprites.ready_blended(ctx);
        let surfaces = !ctx.views.blended.is_empty();
        // The copy of the composed frame, where a transmissive surface
        // shows, after masked sprites' colour, at the depth their depth
        // pass wrote, so transmissive surfaces show them, and before
        // anything else is drawn onto it.
        let mut copy = None;
        if trace == 1
            && self.tier == BindingTier::Extended
            && ctx.views.blended.holds_transmissive(ctx.scene)
            && let Some(transmission) = self.transmission.get(ctx.compiler, "transmission", || {
                transmission::Transmission::new
            })
        {
            if masked {
                let mut pass = begin(
                    ctx.encoder,
                    ctx.timing,
                    "masked sprites",
                    (beauty, &targets.depth),
                    temporal_masks,
                    cleared,
                );
                self.sprites.draw_masked(
                    &mut pass,
                    ctx.scene,
                    ctx.views,
                    ctx.bindings.camera_unlit(),
                    masks,
                );
                cleared = true;
                masked = false;
            }
            copy = Some(
                transmission
                    .encode(ctx.device, ctx.encoder, &targets.composite, ctx.timing)
                    .clone(),
            );
        }
        let planar = surfaces && trace == 1 && ctx.effective.planar_receivers;
        if trace == 1 {
            if planar {
                self.blended[trace].planar = true;
            } else {
                // Even an empty list must let go of a disabled picture.
                self.forget_picture();
            }
        }
        let group = surfaces.then(|| {
            Self::blended_group(
                ctx,
                &mut self.blended[trace],
                &self.no_reflections,
                (reflections, copy.as_ref(), self.volumes.held()),
                self.tier,
            )
            .clone()
        });
        let glow = composite
            .glow
            .then(|| {
                let effects = self.glow.get(ctx.compiler, "additive glow", || {
                    let unlit = ctx.bindings.unlit.clone();
                    move |creator: &Creator<'_>| effects::Effects::new(creator, &unlit)
                })?;
                let group = self.glow_group.get(
                    |bound| *bound == targets.depth,
                    || {
                        let group = effects.depth_group(ctx.device, &targets.depth, &self.exposure);
                        (targets.depth.clone(), group)
                    },
                );
                Some((&*effects, group))
            })
            .flatten();
        // Ordered before drawing, but in a planning pass whose mist is
        // still compiling.
        let mist = composite
            .mist
            .then(|| self.mist.ready())
            .flatten()
            .filter(|mist| mist.shown());
        // A frame with the temporal masks that nothing has cleared clears
        // them here, whatever it draws.
        if !(masked
            || surfaces
            || sprites
            || composite.particles
            || composite.glow
            || mist.is_some()
            || (masks && !cleared))
        {
            return;
        }
        let mut pass = begin(
            ctx.encoder,
            ctx.timing,
            "transparent draws",
            (beauty, &targets.depth),
            temporal_masks,
            cleared,
        );
        if masked {
            self.sprites.draw_masked(
                &mut pass,
                ctx.scene,
                ctx.views,
                ctx.bindings.camera_unlit(),
                masks,
            );
        }
        if surfaces || sprites {
            blended::draw(
                (ctx.scene, ctx.views, &*ctx.bindings),
                ctx.pipelines,
                &mut pass,
                (masks, planar),
                group.as_ref(),
                &self.sprites,
            );
        }
        if let Some((effects, depth_group)) = glow {
            effects.draw(
                &mut pass,
                ctx.bindings.camera_unlit(),
                depth_group,
                &ctx.scene.transient,
                masks,
            );
        }
        if composite.particles {
            self.particles.draw(
                &mut pass,
                ctx.scene,
                ctx.bindings.camera_unlit(),
                (ctx.device, &targets.depth, &self.exposure),
                masks,
            );
        }
        if let Some(mist) = mist {
            mist.draw(&mut pass, ctx.bindings.camera_unlit(), masks);
        }
        drop(pass);
        if trace == 1
            && ctx.views.reflected.is_some_and(|r| r.crest > 0.)
            && (surfaces || sprites || glow.is_some() || composite.particles || mist.is_some())
        {
            let mut depth_pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("reflected blended depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ctx.timing.and_then(|t| t.render_pass("transparent")),
                ..Default::default()
            });
            if surfaces {
                depth_pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
                ctx.views.blended.draw(
                    ctx.scene,
                    ctx.pipelines,
                    &ctx.views.instances,
                    &mut depth_pass,
                    GeometryPass::Depth,
                );
            }
            if sprites {
                for listed in ctx.views.sprites.blended() {
                    self.sprites.draw_blended_depth(
                        &mut depth_pass,
                        ctx.scene,
                        ctx.bindings.camera_unlit(),
                        listed,
                    );
                }
            }
            if let Some((effects, _)) = glow {
                effects.draw_depth(
                    &mut depth_pass,
                    ctx.bindings.camera_unlit(),
                    &ctx.scene.transient,
                );
            }
            if composite.particles {
                self.particles
                    .draw_depth(&mut depth_pass, ctx.scene, ctx.bindings.camera_unlit());
            }
            if let Some(mist) = mist {
                mist.draw_depth(&mut depth_pass, ctx.bindings.camera_unlit());
            }
        }
    }

    /// A blended draw's group 3 `blended`: the screen-space method's
    /// `reflections` with its cutoff and fade where the draw composes them,
    /// else `no_reflections` and no trace, and the frame's surface depth;
    /// on a device of `tier` `Extended`, the transmission `copy` where it
    /// holds the frame, else `no_reflections` in its place, the opaque
    /// depth, and the volume layers where they hold the frame (`volumes`),
    /// else the opaque depth in their place.
    fn blended_group<'a>(
        ctx: &FrameContext<'_>,
        blended: &'a mut BlendedGroup,
        no_reflections: &wgpu::TextureView,
        (reflections, copy, volumes): (
            Option<&wgpu::TextureView>,
            Option<&wgpu::TextureView>,
            Option<&volumes::Layers>,
        ),
        tier: BindingTier,
    ) -> &'a wgpu::BindGroup {
        // A blended receiver composes a screen-space method's result, which
        // traced it as the surface.
        let traced = ctx
            .effective
            .trace
            .filter(|_| ctx.effective.screen_space.is_some())
            .zip(reflections);
        let mut values = traced.map_or_else(BlendedTrace::default, |(trace, _)| BlendedTrace {
            cutoff: trace.cutoff,
            fade: trace.fade,
            ..BlendedTrace::default()
        });
        values.transmission = u32::from(copy.is_some());
        values.volumes = u32::from(volumes.is_some());
        if blended.written != Some(values) {
            crate::counters::write_buffer(
                ctx.queue,
                &blended.trace,
                0,
                bytemuck::bytes_of(&values),
            );
            blended.written = Some(values);
        }
        let reflections = if blended.planar {
            reflections.unwrap_or(no_reflections)
        } else {
            traced.map_or(no_reflections, |(_, view)| view)
        };
        let texture = wgpu::BindingResource::TextureView;
        // The group's entries on the stack, as many as the tier binds
        // (AR-14).
        let mut entries: [_; BLENDED_ENTRIES] = std::array::from_fn(|_| (0, texture(reflections)));
        let mut len = 0;
        let mut push = |binding, resource| {
            entries[len] = (binding, resource);
            len += 1;
        };
        push(bind::blended::REFLECTIONS, texture(reflections));
        push(bind::blended::SURFACE_DEPTH, texture(ctx.surface.depth));
        push(bind::blended::TRACE, blended.trace.as_entire_binding());
        if bind::blended::tier(bind::blended::TRANSMISSION) <= tier {
            push(
                bind::blended::TRANSMISSION,
                texture(copy.unwrap_or(no_reflections)),
            );
        }
        // The opaque depth, which the draws test read-only, as the glow
        // samples it: a game's shader's scene depth (shader_scene_depth.wgsl).
        if bind::blended::tier(bind::blended::SCENE_DEPTH) <= tier {
            push(bind::blended::SCENE_DEPTH, texture(&ctx.targets.depth));
        }
        // The volume layers a game's shader measures its path from
        // (shader_scene_depth.wgsl's scene_volume_path).
        if bind::blended::tier(bind::blended::VOLUME_ENTRY) <= tier {
            let layer = |held: fn(&volumes::Layers) -> &wgpu::TextureView| {
                texture(volumes.map_or(&ctx.targets.depth, held))
            };
            push(bind::blended::VOLUME_ENTRY, layer(|layers| &layers.entry));
            push(bind::blended::VOLUME_EXIT, layer(|layers| &layers.exit));
            push(
                bind::blended::VOLUME_SECOND_EXIT,
                layer(|layers| &layers.second_exit),
            );
        }
        blended
            .group
            .get(ctx.device, "blended reflections", &entries[..len])
    }

    /// The temporal `masks`, cleared, with the camera's opaque and masked
    /// surfaces the temporal composition marks (`composed`) marked in its
    /// transparency and composition mask, drawn at the opaque depth, which
    /// they test for equality without writing it; a masked material whose
    /// shader's inputs were edited is drawn over its footprint at or in
    /// front of the opaque depth, its cut-out texels included
    /// (`GeometryPass::TemporalComposition`); then the view's instance
    /// footprints (`footprints`, the register's M-23).
    fn encode_composition(&mut self, ctx: &mut FrameContext<'_>, masks: &[wgpu::TextureView; 2]) {
        let programs = if ctx.views.footprints.is_empty() {
            None
        } else {
            self.footprints.programs(ctx)
        };
        let attachments = masks.each_ref().map(attachment);
        let started = crate::counters::Moment::now();
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("temporal composition of moving surfaces"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &ctx.targets.depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: ctx
                .timing
                .and_then(|t| t.render_pass("temporal composition")),
            ..Default::default()
        });
        if let Some(programs) = programs {
            footprints::Footprints::draw(
                programs,
                (ctx.scene, ctx.views, ctx.bindings.camera_unlit()),
                [
                    ctx.targets.depth.texture().width(),
                    ctx.targets.depth.texture().height(),
                ],
                &mut pass,
            );
        }
        if !ctx.effective.composite.moving_surfaces {
            drop(pass);
            ctx.views.camera.recorded_since(started);
            return;
        }
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        let scene = ctx.scene;
        let changes = scene.shading_changes();
        let mirrors = &ctx.views.mirrors;
        // Whether a material's edit marks its footprint: a masked one's, whose
        // coverage the edit may have changed.
        let footprint = |material| {
            changes.of(scene, material) == ShadingChange::Edited
                && matches!(
                    scene.drawn_material(material).values.alpha,
                    AlphaMode::Mask { .. }
                )
        };
        ctx.views.camera.list.draw_materials(
            scene,
            ctx.pipelines,
            &mut pass,
            GeometryPass::TemporalComposition { footprint: false },
            &|material| composed(scene, &changes, mirrors, material) && !footprint(material),
        );
        ctx.views.camera.list.draw_materials(
            scene,
            ctx.pipelines,
            &mut pass,
            GeometryPass::TemporalComposition { footprint: true },
            &footprint,
        );
        drop(pass);
        ctx.views.camera.recorded_since(started);
    }

    /// Heat distortion of the completed scene `color` in place, marking
    /// the temporal masks under the condition the draws onto the composite
    /// mark them (`composite_masks`).
    pub fn encode_heat(&mut self, ctx: &mut FrameContext<'_>, color: &wgpu::TextureView) {
        let Some(heat) = self
            .heat
            .get(ctx.compiler, "heat distortion", || heat::Heat::new)
        else {
            return;
        };
        heat.encode(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            &ctx.scene.transient,
            &ctx.values.view.view_projection,
            ctx.sizes.scene,
            color,
            &ctx.targets.depth,
            composite_masks(ctx),
            ctx.timing,
        );
    }
}

/// The bindings a blended draw's group 3 has at most
/// (`shading::bind::blended`, the Extended tier's).
const BLENDED_ENTRIES: usize = 8;

/// A pass of the stage's draws onto `beauty`, labelled `label`, in timing
/// group `transparent`: the beauty kept, the temporal `masks` after it
/// where the frame has them, kept where a pass `cleared` them this frame
/// and cleared otherwise, and `depth` tested and never written, read-only,
/// which the glow and a game's shader sample.
fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    timing: Option<&crate::timing::GpuTiming>,
    label: &str,
    (beauty, depth): (&wgpu::TextureView, &wgpu::TextureView),
    masks: Option<&[wgpu::TextureView; 2]>,
    cleared: bool,
) -> wgpu::RenderPass<'e> {
    let (attachments, count) = with_masks(loaded(attachment(beauty), true), masks, |mask| {
        loaded(attachment(mask), cleared)
    });
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments[..count],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: None,
            stencil_ops: None,
        }),
        timestamp_writes: timing.and_then(|t| t.render_pass("transparent")),
        ..Default::default()
    })
}

/// Whether each of `now` is where `was` is but for rounding: within four
/// units in the last place of the larger, or of 1 for values below it.
/// A view's orders of what it draws back to front are kept while its eye,
/// axes and projection are steady (`sprites::Sprites::order`,
/// `mist::Mist::order`), so a camera a game recomputes every frame, whose
/// values wander in their last bits, sorts and uploads nothing while it
/// stands still; the order then departs from an exact one only between
/// quads whose depths lie that close, where either order draws the same
/// (D-174). A value that is not a number is never steady.
fn steady(was: &[f32], now: &[f32]) -> bool {
    const ROUNDING: f32 = 4. * f32::EPSILON;
    was.len() == now.len()
        && was
            .iter()
            .zip(now)
            .all(|(a, b)| (a - b).abs() <= ROUNDING * a.abs().max(b.abs()).max(1.))
}

/// The temporal masks, while the frame binds them
/// (`Effective::temporal_masks`): the one condition the blended surfaces,
/// additive effects, mist and heat distortion all follow.
fn composite_masks<'a>(ctx: &FrameContext<'a>) -> Option<&'a [wgpu::TextureView; 2]> {
    ctx.targets.temporal_masks()
}

/// What marks the temporal masks in a view's frame (Frame item 9, the
/// register's F-15): `frame`'s glow, mist and heat, which the frame's input
/// decides, and from the view's lists, which prepare built: a blended or
/// transmissive surface its blended list holds (M-11); a set its camera
/// list holds of an opaque or masked material whose shading changes in this
/// frame, or a planar reflector's picture it shows (M-16); a blended sprite
/// batch it lists, a masked one that changed, or the footprint of one
/// (M-21, M-22); an instance footprint it lists (M-23). The camera list is
/// culled on the GPU, so a set counts wherever the view's visibility mask
/// enables it.
pub(crate) fn writers(
    frame: CompositeDraws,
    scene: &crate::Scene,
    views: &FrameViews,
) -> CompositeDraws {
    let composes = || {
        let changes = scene.shading_changes();
        views
            .camera
            .list
            .holds_materials(&|material| composed(scene, &changes, &views.mirrors, material))
    };
    let sprites = &views.sprites;
    CompositeDraws {
        blended: !views.blended.is_empty(),
        moving_surfaces: (scene.materials.counts.holds_moving_surfaces()
            || !views.mirrors.is_empty())
            && composes(),
        sprites: !sprites.blended().is_empty()
            || !sprites.footprints.is_empty()
            || sprites
                .masked()
                .iter()
                .any(|listed| sprites::batch_changed(scene, listed)),
        footprints: !views.footprints.is_empty(),
        ..frame
    }
}

/// Whether the temporal composition marks the camera's sets of `material`
/// in a frame of `scene` whose shading changes are `changes` and whose view
/// shows the planar reflectors `mirrors` (the register's M-16): its shading
/// changes in this frame where its geometry stands still, or it names a
/// reflector whose picture the view shows, which moves while its surface's
/// motion vectors stand still. The one test the pass draws by and
/// `writers` counts by.
fn composed(
    scene: &crate::Scene,
    changes: &ShadingChanges,
    mirrors: &[crate::PlanarReflectorId],
    material: crate::MaterialId,
) -> bool {
    changes.of(scene, material) != ShadingChange::None
        || scene
            .drawn_material(material)
            .values
            .planar_reflector
            .is_some_and(|reflector| mirrors.contains(&reflector))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod blended_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod composition_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod effects_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod footprints_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod receiver_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sprites_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod transmission_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod writers_tests;

/// `target`, keeping what it holds when `load`.
/// A pass's colour attachments, on the stack (AR-14), and how many it
/// has: `first`, then the temporal `masks` as `mask` attaches each, where
/// the pass writes them.
fn with_masks<'a>(
    first: Option<wgpu::RenderPassColorAttachment<'a>>,
    masks: Option<&'a [wgpu::TextureView; 2]>,
    mask: impl Fn(&'a wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'a>>,
) -> ([Option<wgpu::RenderPassColorAttachment<'a>>; 3], usize) {
    match masks {
        Some([reactive, composition]) => ([first, mask(reactive), mask(composition)], 3),
        None => ([first, None, None], 1),
    }
}

fn loaded(
    mut target: Option<wgpu::RenderPassColorAttachment<'_>>,
    load: bool,
) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    if load {
        target.as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
    }
    target
}
