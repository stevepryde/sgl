//! Opaque: the sky, the G-buffer and lit colour (direct, baked, emitted and
//! ambient light) over one depth, and ambient occlusion over the G-buffer's
//! depth and normals. Where the device has the colour attachments for it and
//! none of occlusion culling, ray-traced shadows or contact shadows runs, the
//! G-buffer and lighting are one fused pass; otherwise a G-buffer pass and a
//! lighting pass at its depth write the same targets. Lit colour keeps its
//! ambient light whole and records it apart, with the multiple scattering's
//! share of it in its alpha, for source completion to occlude by this stage's
//! visibility. Where `Effective::deferred_gi` holds, a static surface the
//! dynamic GI cascades light records its response to their light in its
//! place, and the dynamic GI resolve (`encode_dynamic_gi`, D-169) samples
//! the cascades once a visible pixel for source completion to light it by.
//!
//! The renderer encodes it in the stage order's named parts: the G-buffer
//! (`encode_gbuffer`), per phase of the camera's draw list, which leaves the
//! G-buffer complete; in the fused form, `encode_lighting` releases any
//! unused two-pass mask groups without drawing, followed by ambient occlusion
//! (`encode_ambient_occlusion`); in the two-pass form, the sky and lighting
//! pass (`encode_lighting`) at `Equal` depth over every phase's sets, and
//! ambient occlusion (`encode_ambient_occlusion`); then, in either form, the
//! dynamic GI resolve (`encode_dynamic_gi`). While occlusion culling
//! runs, the stage takes its two-pass form, and the renderer encodes the cull
//! stage's late phase between the early and late G-buffer passes, the late one
//! loading the early one's targets. While ray-traced shadows run, the stage
//! takes its two-pass form, the renderer encodes the ray-traced shadow stage
//! between its G-buffer and lighting parts, and the lighting pass takes the
//! lights the stage's mask holds from it, bound at its group 3. While contact
//! shadows run, likewise the contact shadow stage, whose mask the lighting
//! pass takes the directional light's shadow with, bound there.
//!
//! Reads: the camera view and its draw list, group 0's camera lit and unlit
//! groups, the geometry pipelines, the ray-traced shadow mask and slot table
//! while they run, the contact mask while contact shadows run; for a probe
//! capture face (`encode_capture`), the capture's draw list and the face's
//! groups.
//! Writes: the shared G-buffer, colour, ambient light, source identity and
//! depth; its own ambient occlusion and dynamic GI light targets.
//! Honours: ambient occlusion (quality and radius), the fused form (device
//! capability, diagnostics), the diagnostics layers compiled into the geometry
//! pipelines.
//! Timing groups: fused `sky`, `opaque geometry + lighting`; split
//! `geometry`, `geometry late` (occlusion culling), `sky`,
//! `opaque lighting`; then `ambient occlusion`, `dynamic GI resolve`.
pub(crate) mod ambient_occlusion;
pub(crate) mod backdrop;
pub(crate) mod dynamic_gi;

use crate::counters::Moment;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creator};
use crate::view::draw_list::gpu::Phase;
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::frame::{CameraMask, FrameContext};
use crate::view::pipelines::{CameraShadows, GeometryPass, GeometryPipelines};
use crate::view::targets::{CaptureFace, attachment};

pub(crate) struct Opaque {
    backdrop: backdrop::BackdropDraw,
    ambient_occlusion: Compiled<ambient_occlusion::AmbientOcclusion>,
    /// Whether ambient occlusion ran this frame.
    ambient_occlusion_ran: bool,
    dynamic_gi: Compiled<dynamic_gi::DynamicGi>,
    /// Whether the dynamic GI resolve ran this frame.
    dynamic_gi_ran: bool,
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
        self.shadow_mask.forget();
        self.contact_shadow.forget();
        if let Some(ambient_occlusion) = self.ambient_occlusion.ready_mut() {
            ambient_occlusion.forget_inputs();
        }
        if let Some(dynamic_gi) = self.dynamic_gi.ready_mut() {
            dynamic_gi.forget_inputs();
        }
    }

    /// The stage over `unlit` group 0 for its sky, and the group 3 layouts
    /// of its two-pass lighting: while ray-traced shadows run (`shadow_mask`)
    /// and while contact shadows run (`contact_shadow`).
    pub fn new(
        unlit: &wgpu::BindGroupLayout,
        [shadow_mask, contact_shadow]: [&wgpu::BindGroupLayout; 2],
    ) -> Self {
        Self {
            backdrop: backdrop::BackdropDraw::new(unlit),
            ambient_occlusion: Compiled::default(),
            ambient_occlusion_ran: false,
            dynamic_gi: Compiled::default(),
            dynamic_gi_ran: false,
            shadow_mask: CachedGroup::new(shadow_mask.clone()),
            contact_shadow: CachedGroup::new(contact_shadow.clone()),
        }
    }

    /// The G-buffer part of `phase`: the sky and the fused pass, which
    /// lights the surfaces as it writes the G-buffer, or the G-buffer pass
    /// over the phase's sets and, after the frame's last, where the device
    /// cannot write anisotropy in it, the anisotropy fallback at `Equal`
    /// over every phase's. The fused form has the early phase alone.
    pub fn encode_gbuffer(&mut self, ctx: &mut FrameContext<'_>, phase: Phase) {
        if ctx.effective.fused {
            if phase == Phase::Early {
                self.encode_fused(ctx);
            }
        } else {
            Self::encode_gbuffer_pass(ctx, phase);
        }
    }

    /// The lighting part: in the two-pass form, the sky and the lighting
    /// pass at the G-buffer's depth, taking the lights the ray-traced
    /// shadow mask holds from it where the ray-traced shadow stage ran, or
    /// the directional light's shadow with the contact mask where the
    /// contact shadow stage ran (`mask`); nothing in the fused form, whose
    /// G-buffer part lit the surfaces. The groups that bind a mask the
    /// frame does not take let it go at once, so that they keep alive none
    /// its stage drops: the contact shadow stage's in a frame it does not
    /// run, the ray-traced shadow stage's once it has not run for its idle
    /// frames (#1019).
    pub fn encode_lighting(&mut self, ctx: &mut FrameContext<'_>, mask: Option<CameraMask<'_>>) {
        if !matches!(mask, Some(CameraMask::Traced(_))) {
            self.shadow_mask.forget();
        }
        if !matches!(mask, Some(CameraMask::Contact(_))) {
            self.contact_shadow.forget();
        }
        if !ctx.effective.fused {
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
        let Some(ao) = self
            .ambient_occlusion
            .get(ctx.compiler, "ambient occlusion", || {
                let queue = ctx.queue.clone();
                move |creator: &Creator<'_>| {
                    ambient_occlusion::AmbientOcclusion::new(creator, &queue)
                }
            })
        else {
            return;
        };
        ao.encode_depth_pyramid(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            &targets.depth,
            &ctx.views.camera.view.uniform,
            settings.radius,
            (ctx.timing, ambient_occlusion::TIMING_GROUP),
        );
        ao.encode_visibility(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            &targets.normal,
            &ctx.views.camera.view.uniform,
            settings.quality,
            settings.radius,
            ctx.history.frames,
            ctx.timing,
        );
        ao.resolve(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            &targets.depth,
            &targets.motion,
            ctx.history,
            settings.quality,
            settings.radius,
            ctx.timing,
        );
    }

    /// Settles the last render's ambient occlusion history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        if let Some(ambient_occlusion) = self.ambient_occlusion.ready_mut() {
            ambient_occlusion.settle(finished);
        }
    }

    /// The dynamic GI cascades' light once a visible pixel the lit pass
    /// left it (D-169), where `Effective::deferred_gi` holds, after the
    /// G-buffer and lighting.
    pub fn encode_dynamic_gi(&mut self, ctx: &mut FrameContext<'_>) {
        self.dynamic_gi_ran = false;
        if !ctx.effective.deferred_gi {
            return;
        }
        let ambient_occlusion = self
            .ambient_occlusion
            .ready()
            .filter(|_| self.ambient_occlusion_ran)
            .and_then(|ambient_occlusion| ambient_occlusion.output());
        let Some(resolve) = self.dynamic_gi.get(ctx.compiler, "dynamic GI resolve", || {
            let lit = ctx.bindings.lit.layout.clone();
            let queue = ctx.queue.clone();
            move |creator: &Creator<'_>| dynamic_gi::DynamicGi::new(creator, &queue, &lit)
        }) else {
            return;
        };
        resolve.encode(
            ctx.device,
            ctx.encoder,
            (ctx.targets, ctx.sizes.render),
            (ctx.bindings.camera_lit(), ambient_occlusion),
            ctx.timing,
        );
        self.dynamic_gi_ran = true;
    }

    /// This frame's dynamic GI light, when its resolve ran.
    pub fn dynamic_gi(&self) -> Option<crate::view::targets::DynamicGiLight<'_>> {
        self.dynamic_gi
            .ready()
            .filter(|_| self.dynamic_gi_ran)
            .and_then(dynamic_gi::DynamicGi::light)
    }

    /// This frame's ambient visibility, when ambient occlusion ran.
    pub fn visibility(&self) -> Option<crate::view::targets::AmbientVisibility<'_>> {
        self.ambient_occlusion
            .ready()
            .filter(|_| self.ambient_occlusion_ran)
            .and_then(|ambient_occlusion| ambient_occlusion.output())
    }

    fn encode_fused(&mut self, ctx: &mut FrameContext<'_>) {
        let targets = ctx.targets;
        {
            let backdrop = self.backdrop.pipeline(ctx.compiler);
            let sky = [attachment(&targets.color), attachment(&targets.motion)];
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fused scene sky and depth clear"),
                color_attachments: &sky,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ctx.timing.and_then(|t| t.render_pass("sky")),
                ..Default::default()
            });
            if let Some(backdrop) = &backdrop {
                backdrop::BackdropDraw::draw(backdrop, &mut pass, ctx.bindings.camera_unlit());
            }
        }
        let views = [
            &targets.normal,
            &targets.material,
            &targets.motion,
            &targets.f0,
            &targets.color,
            &targets.ambient,
            &targets.source_id,
            &targets.anisotropy,
        ];
        // Motion and color (indices 2 and 4) keep the sky drawn above.
        let attachments = std::array::from_fn::<_, 8, _>(|index| {
            let mut target = attachment(views[index]);
            if matches!(index, 2 | 4) {
                target.as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
            }
            target
        });
        let started = Moment::now();
        {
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
            ctx.views.camera.list.draw(
                ctx.scene,
                ctx.pipelines,
                &mut pass,
                GeometryPass::Fused {
                    deferred_gi: ctx.effective.deferred_gi,
                },
            );
        }
        ctx.views.camera.recorded_since(started);
    }

    /// The G-buffer pass over the camera's sets of `phase`: the early one
    /// clearing the targets, the late one loading them. After the frame's
    /// last (the late one, or the early one where the list culls no late
    /// phase), where the device cannot write anisotropy in it, the
    /// anisotropy fallback at `Equal` over every phase's sets.
    fn encode_gbuffer_pass(ctx: &mut FrameContext<'_>, phase: Phase) {
        let targets = ctx.targets;
        let anisotropy_inline = ctx.pipelines.anisotropy_inline;
        let late = phase == Phase::Late;
        let last = late || !ctx.views.camera.list.late();
        // The G-buffer and depth.
        let started = Moment::now();
        {
            let colors = [
                &targets.normal,
                &targets.material,
                &targets.motion,
                &targets.f0,
                &targets.anisotropy,
            ];
            // The late pass keeps what the early one wrote.
            let attachments = colors.map(|view| {
                let mut target = attachment(view);
                if late {
                    target.as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
                }
                target
            });
            let (label, group) = if late {
                ("stable scene geometry, late set", "geometry late")
            } else {
                ("stable scene geometry", "geometry")
            };
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                timestamp_writes: ctx.timing.and_then(|t| t.render_pass(group)),
                color_attachments: &attachments[..if anisotropy_inline { 5 } else { 4 }],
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
                GeometryPass::GBuffer,
                phase,
            );
        }
        ctx.views.camera.recorded_since(started);
        if !anisotropy_inline && last {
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

    /// The sky, then the lighting pass at the G-buffer's depth, with
    /// `mask` at its group 3 where ray-traced or contact shadows ran.
    fn encode_lighting_pass(&mut self, ctx: &mut FrameContext<'_>, mask: Option<CameraMask<'_>>) {
        let targets = ctx.targets;
        // The sky writes color and motion; opaque geometry then writes color,
        // ambient light and identity together once, and its motion over the
        // sky's.
        {
            let mut motion = attachment(&targets.motion);
            motion.as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
            let backdrop = self.backdrop.pipeline(ctx.compiler);
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("source sky background"),
                color_attachments: &[attachment(&targets.color), motion],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ctx.timing.and_then(|t| t.render_pass("sky")),
                ..Default::default()
            });
            if let Some(backdrop) = &backdrop {
                backdrop::BackdropDraw::draw(backdrop, &mut pass, ctx.bindings.camera_unlit());
            }
        }
        let colors = [
            &targets.color,
            &targets.ambient,
            &targets.motion,
            &targets.source_id,
        ];
        // Color and motion (indices 0 and 2) keep the sky drawn above.
        let attachments = std::array::from_fn::<_, 4, _>(|index| {
            let mut target = attachment(colors[index]);
            if matches!(index, 0 | 2) {
                target.as_mut().unwrap().ops.load = wgpu::LoadOp::Load;
            }
            target
        });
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
        match mask {
            None => {}
            Some(CameraMask::Traced(shadow_mask)) => {
                let group = self.shadow_mask.get(
                    ctx.device,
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
                pass.set_bind_group(3, group, &[]);
            }
            Some(CameraMask::Contact(contact)) => {
                let group = self.contact_shadow.get(
                    ctx.device,
                    "contact shadow mask",
                    &[(
                        crate::shading::bind::contact_shadow::MASK,
                        wgpu::BindingResource::TextureView(contact),
                    )],
                );
                pass.set_bind_group(3, group, &[]);
            }
        }
        let shadows = match mask {
            None => CameraShadows::Maps,
            Some(CameraMask::Traced(_)) => CameraShadows::ShadowMask,
            Some(CameraMask::Contact(_)) => CameraShadows::ContactMask,
        };
        ctx.views.camera.list.draw(
            ctx.scene,
            ctx.pipelines,
            &mut pass,
            GeometryPass::Lighting {
                shadows,
                deferred_gi: ctx.effective.deferred_gi,
            },
        );
        drop(pass);
        ctx.views.camera.recorded_since(started);
    }

    /// Probe capture face `face`: the sky under `unlit`, then `list`'s lit
    /// colour and motion with depth under `lit`, from the capture's draw
    /// instances; a live refresh's `timing` times it as `probe refresh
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
        self.draw_backdrop(compiler, &mut pass, unlit);
        pass.set_bind_group(0, lit, &[]);
        list.0
            .draw(scene, pipelines, list.1, &mut pass, GeometryPass::Forward);
    }

    /// The sky under `unlit`, in the caller's pass, as a probe capture face
    /// draws it first.
    pub fn draw_backdrop(
        &mut self,
        compiler: &Compiler,
        pass: &mut wgpu::RenderPass<'_>,
        unlit: &wgpu::BindGroup,
    ) {
        if let Some(backdrop) = self.backdrop.pipeline(compiler) {
            backdrop::BackdropDraw::draw(&backdrop, pass, unlit);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod test_geometry;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
