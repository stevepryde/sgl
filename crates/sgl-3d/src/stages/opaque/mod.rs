//! Opaque: the G-buffer and lit colour (direct, emitted and ambient
//! light) over one depth, the sky where no surface is, and ambient occlusion
//! over the G-buffer's depth and normals. Where the device has the colour
//! attachments for it and ray-traced shadows do not run, the stage takes its
//! fused form: a depth prepass with no colour target, then one fused pass
//! that writes the G-buffer and lights it at that depth, tested `Equal`, so
//! each pixel is shaded once. Otherwise it takes its two-pass form: a
//! G-buffer pass, then a lighting pass at its depth, which write the same
//! targets. Either last pass draws the sky after the surfaces, where they
//! left the cleared far depth. Lit colour keeps its ambient light whole and
//! records it apart, with the multiple scattering's share of it in its
//! alpha, for source completion to occlude by this stage's visibility.
//! Where `Effective::deferred_gi` holds, a static surface the dynamic GI
//! cascades light records its response to their light in its place, which
//! source completion lights by sampling the cascades once a visible pixel
//! (D-169, D-178). Ambient occlusion computes its bent normals in every view
//! where it runs, feeding cone specular occlusion (`SpecularAO_Cones`,
//! D-186) in source completion/composition. Diffuse GI always uses
//! the material normal, independently of screen visibility (D-206).
//!
//! The renderer encodes it in the stage order's named parts: the depth
//! (`encode_gbuffer`), per phase of the camera's draw list, which leaves
//! the depth complete, and in the two-pass form the G-buffer with it; then
//! what reads that depth (the cull stage's late phase between the early
//! and late parts while occlusion culling runs, and the contact or
//! ray-traced shadow stage); then the lighting part (`encode_lighting`):
//! the fused pass, or the lighting pass, over every phase's sets, each with
//! the sky; then ambient occlusion (`encode_ambient_occlusion`). While
//! ray-traced shadows run, whose stage reads the G-buffer's normals and F0
//! and the motion, the stage takes its two-pass form, and the lighting pass
//! takes the lights the stage's mask holds from it, bound at its group 3.
//! While contact
//! shadows run, whose stage reads the depth alone, the lighting part, in
//! either form, takes the directional light's shadow with the contact mask,
//! bound there.
//!
//! Reads: the camera view and its draw list, group 0's camera lit and unlit
//! groups, the geometry pipelines, the ray-traced shadow mask and slot table
//! while they run, the contact mask while contact shadows run; for a probe
//! capture face (`encode_capture`), the capture's draw list and the face's
//! groups.
//! Writes: the shared G-buffer, colour, ambient light, source identity and
//! depth; its own ambient occlusion targets.
//! Honours: ambient occlusion (quality and radius), the fused form (device
//! capability, diagnostics), the diagnostics layers compiled into the geometry
//! pipelines.
//! Water caustics project the field into a view-owned volume just before
//! lighting. Only the receiving material binds it alongside the mask.
//! Timing groups: optional `water caustics`, fused `depth prepass`, `depth prepass late` (occlusion
//! culling), `opaque geometry + lighting`; two-pass `geometry`,
//! `geometry late` (occlusion culling), `opaque lighting`; the sky is timed
//! with the last; then `ambient occlusion`.
pub(crate) mod ambient_occlusion;
pub(crate) mod backdrop;
pub(crate) mod caustics;
pub(crate) mod material_outline;

use crate::counters::Moment;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creator};
use crate::view::draw_list::gpu::Phase;
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::frame::{CameraMask, FrameContext};
use crate::view::pipelines::{CameraShadows, GeometryPass, GeometryPipelines};
use crate::view::targets::{CaptureFace, attachment};
use backdrop::BackdropPass;

pub(crate) struct Opaque {
    caustics: caustics::Caustics,
    pub(crate) backdrop: backdrop::BackdropDraw,
    ambient_occlusion: Compiled<ambient_occlusion::AmbientOcclusion>,
    /// Whether ambient occlusion ran this frame.
    ambient_occlusion_ran: bool,
    /// The lighting pass's group 3 while ray-traced shadows run
    /// (`shading::bind::shadow_mask`).
    shadow_mask: CachedGroup,
    /// The lighting pass's group 3 while contact shadows run
    /// (`shading::bind::contact_shadow`).
    contact_shadow: CachedGroup,
}

impl Opaque {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.caustics.release();
        self.shadow_mask.forget();
        self.contact_shadow.forget();
        if let Some(ambient_occlusion) = self.ambient_occlusion.ready_mut() {
            ambient_occlusion.forget_inputs();
        }
    }

    /// The stage over `unlit` group 0 for its sky, and the group 3 layouts
    /// of its lighting part: while ray-traced shadows run (`shadow_mask`)
    /// and while contact shadows run (`contact_shadow`).
    pub fn new(
        unlit: &wgpu::BindGroupLayout,
        [shadow_mask, contact_shadow]: [&wgpu::BindGroupLayout; 2],
    ) -> Self {
        Self {
            caustics: Default::default(),
            backdrop: backdrop::BackdropDraw::new(unlit),
            ambient_occlusion: Compiled::default(),
            ambient_occlusion_ran: false,
            shadow_mask: CachedGroup::new(shadow_mask.clone()),
            contact_shadow: CachedGroup::new(contact_shadow.clone()),
        }
    }

    /// The depth part of `phase`: in the fused form, the depth prepass over
    /// the phase's sets; in the two-pass form, the G-buffer pass over them
    /// and, after the frame's last, where the device cannot write
    /// anisotropy in it, the anisotropy fallback at `Equal` over every
    /// phase's.
    pub fn encode_gbuffer(&mut self, ctx: &mut FrameContext<'_>, phase: Phase) {
        if ctx.effective.fused {
            Self::encode_depth_prepass(ctx, phase);
        } else {
            Self::encode_gbuffer_pass(ctx, phase);
        }
    }

    /// The lighting part at the depth part's depth, then the sky: the fused
    /// pass, or in the two-pass form the lighting pass, taking the lights
    /// the ray-traced shadow mask holds from it where the ray-traced
    /// shadow stage ran, or the directional light's shadow with the contact
    /// mask where the contact shadow stage ran (`mask`). The groups that
    /// bind a mask the frame does not take let it go at once, so that they
    /// keep alive none its stage drops: the contact shadow stage's in a
    /// frame it does not run, the ray-traced shadow stage's once it has not
    /// run for its idle frames (#1019).
    pub fn encode_lighting(&mut self, ctx: &mut FrameContext<'_>, mask: Option<CameraMask<'_>>) {
        if !matches!(mask, Some(CameraMask::Traced(_))) {
            self.shadow_mask.forget();
        }
        if !matches!(mask, Some(CameraMask::Contact(_))) {
            self.contact_shadow.forget();
        }
        if ctx.effective.fused {
            debug_assert!(!matches!(mask, Some(CameraMask::Traced(_))));
            self.encode_fused(ctx, mask);
        } else {
            self.encode_lighting_pass(ctx, mask);
        }
    }

    /// Ambient occlusion over the G-buffer's depth and normals, where the
    /// settings run it, after building its depth pyramid at its radius.
    pub fn encode_ambient_occlusion(&mut self, ctx: &mut FrameContext<'_>) {
        let Some(settings) = ctx.effective.ambient_occlusion else {
            self.ambient_occlusion_ran = false;
            return;
        };
        self.ambient_occlusion_ran = true;
        let targets = ctx.targets;
        let size = [
            targets.depth.texture().width(),
            targets.depth.texture().height(),
        ];
        let Some(ao) = self
            .ambient_occlusion
            .get(ctx.compiler, "ambient occlusion", || {
                let queue = ctx.queue.clone();
                let quality = settings.quality;
                move |creator: &Creator<'_>| {
                    ambient_occlusion::AmbientOcclusion::new_for(
                        creator,
                        &queue,
                        Some((size, quality)),
                    )
                }
            })
        else {
            return;
        };
        let mut pass = ambient_occlusion::pass(ctx.encoder, ctx.timing);
        ao.encode_depth_pyramid(
            ctx.device,
            ctx.queue,
            &mut pass,
            &targets.depth,
            &ctx.views.camera.view.uniform,
            settings.radius,
        );
        ao.encode_visibility(
            ctx.device,
            ctx.queue,
            Some(ctx.compiler),
            &mut pass,
            &targets.normal,
            &ctx.views.camera.view.uniform,
            settings.quality,
            settings.radius,
            ctx.history.noise(ctx.history.frames),
        );
        ao.resolve(
            ctx.device,
            ctx.queue,
            ctx.compiler,
            &mut pass,
            &targets.depth,
            &targets.normal,
            &targets.motion,
            ctx.history,
            settings.quality,
            settings.radius,
        );
    }

    /// Settles the last render's ambient occlusion history: see `Kept::settle`.
    /// Releases private AO targets only once a frame without AO commits, so an
    /// abandoned or planning pass never discards committed history (`F-4`).
    pub fn settle(&mut self, finished: bool) {
        if let Some(ambient_occlusion) = self.ambient_occlusion.ready_mut() {
            if finished && !self.ambient_occlusion_ran {
                ambient_occlusion.release_targets();
            } else {
                ambient_occlusion.settle(finished);
            }
        }
    }

    /// This frame's ambient visibility, when ambient occlusion ran.
    pub fn visibility(&self) -> Option<&wgpu::TextureView> {
        self.ambient_occlusion
            .ready()
            .filter(|_| self.ambient_occlusion_ran)
            .and_then(|ambient_occlusion| ambient_occlusion.output())
    }

    /// The fused form's depth prepass over the camera's sets of `phase`,
    /// with no colour target: the early one clearing the depth, the late
    /// one loading it.
    fn encode_depth_prepass(ctx: &mut FrameContext<'_>, phase: Phase) {
        let late = phase == Phase::Late;
        let (label, group) = if late {
            ("opaque depth prepass, late set", "depth prepass late")
        } else {
            ("opaque depth prepass", "depth prepass")
        };
        let started = Moment::now();
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &ctx.targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: if late {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(0.)
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass(group)),
            ..Default::default()
        });
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        ctx.views.camera.list.draw_phase(
            ctx.scene,
            ctx.pipelines,
            &mut pass,
            GeometryPass::Depth,
            phase,
        );
        drop(pass);
        ctx.views.camera.recorded_since(started);
    }

    /// The fused pass at the depth prepass's depth over every phase's sets,
    /// with `mask` at its group 3 where contact shadows ran, then the sky
    /// where no surface is.
    fn encode_fused(&mut self, ctx: &mut FrameContext<'_>, mask: Option<CameraMask<'_>>) {
        let receiver = self.caustics.prepare(ctx, mask);
        let targets = ctx.targets;
        let layout = targets.gbuffer();
        let attachments = [
            attachment(&targets.normal),
            attachment(&targets.material),
            attachment(&targets.motion),
            attachment(&targets.f0),
            attachment(&targets.color),
            attachment(&targets.ambient),
            if layout.source_id {
                attachment(&targets.source_id)
            } else {
                None
            },
            if layout.anisotropy {
                attachment(&targets.anisotropy)
            } else {
                None
            },
        ];
        let backdrop = self
            .backdrop
            .pipeline(ctx.compiler, BackdropPass::Fused(layout));
        let started = Moment::now();
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fused opaque material and lighting"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: ctx
                .timing
                .and_then(|t| t.render_pass("opaque geometry + lighting")),
            ..Default::default()
        });
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        let (shadows, dry) = self.mask_group(ctx.device, mask);
        caustics::draw(
            ctx.scene,
            ctx.pipelines,
            &ctx.views.camera.list,
            &mut pass,
            GeometryPass::Fused {
                shadows,
                deferred_gi: ctx.effective.deferred_gi,
                targets: layout,
            },
            receiver,
            dry,
        );
        if let Some(backdrop) = &backdrop {
            backdrop::BackdropDraw::draw(backdrop, &mut pass, ctx.bindings.camera_unlit());
        }
        drop(pass);
        ctx.views.camera.recorded_since(started);
    }

    /// Returns the mask group for ordinary draws, where the frame has one, and
    /// returns where the camera's surfaces take their shadows from.
    fn mask_group(
        &mut self,
        device: &wgpu::Device,
        mask: Option<CameraMask<'_>>,
    ) -> (CameraShadows, Option<&wgpu::BindGroup>) {
        match mask {
            None => (CameraShadows::Maps, None),
            Some(CameraMask::Traced(shadow_mask)) => {
                let group = self.shadow_mask.get(
                    device,
                    "ray-traced shadow mask",
                    &[
                        (
                            crate::shading::bind::shadow_mask::MASK,
                            wgpu::BindingResource::TextureView(shadow_mask.mask),
                        ),
                        (
                            crate::shading::bind::shadow_mask::SLOTS,
                            shadow_mask.slots.as_entire_binding(),
                        ),
                    ],
                );
                (CameraShadows::ShadowMask, Some(group))
            }
            Some(CameraMask::Contact(contact)) => {
                let group = self.contact_shadow.get(
                    device,
                    "contact shadow mask",
                    &[(
                        crate::shading::bind::contact_shadow::MASK,
                        wgpu::BindingResource::TextureView(contact),
                    )],
                );
                (CameraShadows::ContactMask, Some(group))
            }
        }
    }

    /// The G-buffer pass over the camera's sets of `phase`: the early one
    /// clearing the targets, the late one loading them. After the frame's
    /// last (the late one, or the early one where the list culls no late
    /// phase), where the device cannot write anisotropy in it, the
    /// anisotropy fallback at `Equal` over every phase's sets.
    fn encode_gbuffer_pass(ctx: &mut FrameContext<'_>, phase: Phase) {
        let targets = ctx.targets;
        let layout = targets.gbuffer();
        let anisotropy_inline = layout.anisotropy && ctx.pipelines.anisotropy_inline;
        let anisotropy_fallback = layout.anisotropy && !ctx.pipelines.anisotropy_inline;
        let late = phase == Phase::Late;
        let last = late || !ctx.views.camera.list.late();
        // The G-buffer and depth.
        let started = Moment::now();
        {
            let mut attachments = [
                attachment(&targets.normal),
                attachment(&targets.material),
                attachment(&targets.motion),
                attachment(&targets.f0),
                if anisotropy_inline {
                    attachment(&targets.anisotropy)
                } else {
                    None
                },
            ];
            let count = if anisotropy_inline { 5 } else { 4 };
            // The late pass keeps what the early one wrote.
            if late {
                for target in &mut attachments[..count] {
                    target.as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
                }
            }
            let (label, group) = if late {
                ("stable scene geometry, late set", "geometry late")
            } else {
                ("stable scene geometry", "geometry")
            };
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                timestamp_writes: ctx.timing.and_then(|t| t.render_pass(group)),
                color_attachments: &attachments[..count],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: if late {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(0.0)
                        },
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
            ctx.views.camera.list.draw_phase(
                ctx.scene,
                ctx.pipelines,
                &mut pass,
                GeometryPass::GBuffer {
                    coated: layout.coated,
                    anisotropy: anisotropy_inline,
                },
                phase,
            );
        }
        ctx.views.camera.recorded_since(started);
        if anisotropy_fallback && last {
            let started = Moment::now();
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stable anisotropy attachment fallback"),
                color_attachments: &[attachment(&targets.anisotropy)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ctx.timing.and_then(|t| t.render_pass("geometry")),
                ..Default::default()
            });
            pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
            ctx.views.camera.list.draw(
                ctx.scene,
                ctx.pipelines,
                &mut pass,
                GeometryPass::GBufferAnisotropy,
            );
            drop(pass);
            ctx.views.camera.recorded_since(started);
        }
    }

    /// The lighting pass at the G-buffer's depth, with `mask` at its group
    /// 3 where ray-traced or contact shadows ran, then the sky where no
    /// surface is. It keeps the motion the G-buffer pass wrote.
    fn encode_lighting_pass(&mut self, ctx: &mut FrameContext<'_>, mask: Option<CameraMask<'_>>) {
        let receiver = self.caustics.prepare(ctx, mask);
        let targets = ctx.targets;
        let layout = targets.gbuffer();
        let mut attachments = [
            attachment(&targets.color),
            attachment(&targets.ambient),
            attachment(&targets.motion),
            if layout.source_id {
                attachment(&targets.source_id)
            } else {
                None
            },
        ];
        attachments[2].as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
        let backdrop = self.backdrop.pipeline(
            ctx.compiler,
            BackdropPass::Lighting {
                source_id: layout.source_id,
            },
        );
        let started = Moment::now();
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque HDR with stable depth ownership"),
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("opaque lighting")),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        let (shadows, dry) = self.mask_group(ctx.device, mask);
        caustics::draw(
            ctx.scene,
            ctx.pipelines,
            &ctx.views.camera.list,
            &mut pass,
            GeometryPass::Lighting {
                shadows,
                deferred_gi: ctx.effective.deferred_gi,
                source_id: layout.source_id,
            },
            receiver,
            dry,
        );
        if let Some(backdrop) = &backdrop {
            backdrop::BackdropDraw::draw(backdrop, &mut pass, ctx.bindings.camera_unlit());
        }
        drop(pass);
        ctx.views.camera.recorded_since(started);
    }

    /// Probe capture face `face`: `list`'s lit colour and motion with depth
    /// under `lit`, from the capture's draw instances, then the sky under
    /// `unlit`; a live refresh's `timing` times it as `probe refresh
    /// faces`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_capture(
        &mut self,
        compiler: &Compiler,
        encoder: &mut wgpu::CommandEncoder,
        scene: &crate::Scene,
        pipelines: &mut GeometryPipelines,
        list: (&DrawList, &DrawInstances),
        face: &CaptureFace,
        unlit: &wgpu::BindGroup,
        lit: &wgpu::BindGroup,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("probe capture face"),
            timestamp_writes: timing.and_then(|timing| timing.render_pass("probe refresh faces")),
            color_attachments: &[attachment(&face.color), attachment(&face.motion)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &face.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, lit, &[]);
        list.0
            .draw(scene, pipelines, list.1, &mut pass, GeometryPass::Forward);
        self.draw_backdrop(compiler, &mut pass, unlit);
    }

    /// The sky under `unlit`, in the caller's pass of a probe capture face's
    /// targets (`GeometryPass::Forward`), after its surfaces.
    pub fn draw_backdrop(
        &mut self,
        compiler: &Compiler,
        pass: &mut wgpu::RenderPass<'_>,
        unlit: &wgpu::BindGroup,
    ) {
        if let Some(backdrop) = self.backdrop.pipeline(compiler, BackdropPass::Capture) {
            backdrop::BackdropDraw::draw(&backdrop, pass, unlit);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod test_geometry;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
