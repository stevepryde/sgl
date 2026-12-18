use super::{
    CLEAR, CachedGroup, Compiled, Creator, DIRECT, FADE, FrameContext, OVER, Picture, RECEIVER,
    Rect, SCREEN, SharedModule, Slot, gbuffer, pipeline, planar_coverage, prepare_slots,
    reflected_camera, target,
};

// Without SSR, draw in the existing picture pass. With it, resolve before
// tracing so its adapters skip only fully covered lobes, then blend over
// the method result in the same pass that places opaque pictures.
pub(super) struct ReceiverPictures {
    shader: SharedModule,
    direct: Compiled<wgpu::RenderPipeline>,
    clear: Compiled<wgpu::RenderPipeline>,
    clear_group: Option<CachedGroup>,
    before: Compiled<wgpu::RenderPipeline>,
    fade: Compiled<wgpu::RenderPipeline>,
    over: Compiled<wgpu::RenderPipeline>,
    screen: Option<ScreenTargets>,
    slots: Vec<Slot>,
}
struct ScreenTargets {
    light: wgpu::TextureView,
    exclusion: wgpu::TextureView,
    fade_group: CachedGroup,
    group: CachedGroup,
}
impl ReceiverPictures {
    pub(super) fn forget_inputs(&mut self) {
        self.clear_group = None;
        self.screen = None;
        self.slots.clear();
    }

    pub(super) fn exclusion(&self) -> Option<&wgpu::TextureView> {
        self.screen.as_ref().map(|targets| &targets.exclusion)
    }

    pub(super) fn new() -> Self {
        Self {
            shader: SharedModule::composed("transmitting planar reflections", &RECEIVER),
            direct: Compiled::default(),
            clear: Compiled::default(),
            clear_group: None,
            before: Compiled::default(),
            fade: Compiled::default(),
            over: Compiled::default(),
            screen: None,
            slots: Vec::new(),
        }
    }
    pub(super) fn clear_coplanar_opaque(
        &mut self,
        ctx: &mut FrameContext<'_>,
        pictures: &[Picture],
        coverage: &wgpu::TextureView,
    ) {
        let Some(bounds) = Self::union_bounds(pictures.iter().filter(|p| p.transmitting)) else {
            return;
        };
        let shader = self.shader.clone();
        let Some(pipe) = self.clear.get(ctx.compiler, "planar coplanar clear", || {
            move |creator: &Creator<'_>| pipeline(creator, &shader, CLEAR)
        }) else {
            return;
        };
        let [(x, w), (y, h)] = reflected_camera::texels(bounds, ctx.sizes.render);
        let group = self
            .clear_group
            .get_or_insert_with(|| CachedGroup::new(pipe.get_bind_group_layout(0)))
            .get(
                ctx.device,
                "planar coplanar clear",
                &[
                    (2, wgpu::BindingResource::TextureView(&ctx.targets.depth)),
                    (8, wgpu::BindingResource::TextureView(ctx.surface.depth)),
                ],
            );
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("planar coplanar clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: coverage,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("planar reflection")),
            ..Default::default()
        });
        pass.set_scissor_rect(x, y, w, h);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn union_bounds<'a>(pictures: impl Iterator<Item = &'a Picture>) -> Option<Rect> {
        pictures.map(|p| p.bounds).reduce(|a, b| Rect {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        })
    }

    pub(super) fn prepare(
        &mut self,
        ctx: &mut FrameContext<'_>,
        pictures: &[Picture],
        coverage: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) {
        let screen = ctx.effective.screen_space.is_some();
        let job = |entry| {
            let shader = self.shader.clone();
            move |creator: &Creator<'_>| pipeline(creator, &shader, entry)
        };
        if screen != self.screen.is_some() {
            self.slots.clear();
        }
        let size = ctx.sizes.render;
        let pipe = if screen {
            let before = self
                .before
                .get(ctx.compiler, "planar receiver filter", || job(SCREEN));
            let over = self
                .over
                .get(ctx.compiler, "planar receiver blend", || job(OVER));
            let fade = self
                .fade
                .get(ctx.compiler, "planar receiver SSR fade", || job(FADE));
            let (Some(before), Some(over), Some(fade)) = (before, over, fade) else {
                return;
            };
            self.screen.get_or_insert_with(|| ScreenTargets {
                light: target(ctx.device, "filtered planar radiance", size, gbuffer::COLOR),
                exclusion: target(
                    ctx.device,
                    "planar trace exclusion",
                    size,
                    planar_coverage::FORMAT,
                ),
                fade_group: CachedGroup::new(fade.get_bind_group_layout(0)),
                group: CachedGroup::new(over.get_bind_group_layout(0)),
            });
            before
        } else {
            self.screen = None;
            let Some(direct) = self
                .direct
                .get(ctx.compiler, "planar receiver", || job(DIRECT))
            else {
                return;
            };
            direct
        };
        prepare_slots(ctx, pictures, true, pipe, &mut self.slots);
        let texture = wgpu::BindingResource::TextureView;
        for (picture, slot) in pictures
            .iter()
            .filter(|p| p.transmitting)
            .zip(&mut self.slots)
        {
            slot.group.get(
                ctx.device,
                "planar receiver",
                &[
                    (0, slot.parameters.as_entire_binding()),
                    (1, texture(coverage)),
                    (2, texture(&ctx.targets.depth)),
                    (3, texture(&ctx.targets.normal)),
                    (4, texture(&ctx.targets.material)),
                    (5, texture(&picture.color)),
                    (6, texture(&picture.depth)),
                    (7, wgpu::BindingResource::Sampler(sampler)),
                    (8, texture(ctx.surface.depth)),
                    (9, texture(ctx.surface.receivers)),
                ],
            );
        }
        if let Some(targets) = &mut self.screen {
            // Every picture has the same viewer and method.
            targets.fade_group.get(
                ctx.device,
                "planar receiver SSR fade",
                &[
                    (0, self.slots[0].parameters.as_entire_binding()),
                    (1, texture(coverage)),
                    (2, texture(&ctx.targets.depth)),
                    (8, texture(ctx.surface.depth)),
                    (9, texture(ctx.surface.receivers)),
                ],
            );
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("planar receiver filter"),
                color_attachments: &[
                    crate::view::targets::attachment(&targets.light),
                    crate::view::targets::attachment(&targets.exclusion),
                ],
                timestamp_writes: ctx
                    .timing
                    .and_then(|t| t.render_pass("planar receiver filter")),
                ..Default::default()
            });
            Self::draw_pictures(&mut pass, pipe, pictures, &self.slots, size, true);
        }
    }
    fn draw_pictures(
        pass: &mut wgpu::RenderPass<'_>,
        pipe: &wgpu::RenderPipeline,
        pictures: &[Picture],
        slots: &[Slot],
        size: [u32; 2],
        screen: bool,
    ) {
        pass.set_pipeline(pipe);
        let has_opaque = pictures.iter().any(|p| !p.transmitting);
        let all_bounds =
            (screen && has_opaque).then(|| Self::union_bounds(pictures.iter()).unwrap());
        for (i, (picture, slot)) in pictures
            .iter()
            .filter(|p| p.transmitting)
            .zip(slots)
            .enumerate()
        {
            let bounds = if let (0, Some(all)) = (i, all_bounds) {
                all
            } else {
                picture.bounds
            };
            let [(x, w), (y, h)] = reflected_camera::texels(bounds, size);
            pass.set_scissor_rect(x, y, w, h);
            pass.set_bind_group(0, slot.group.cached().unwrap(), &[]);
            pass.draw(0..3, 0..1);
        }
    }
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        pictures: &[Picture],
        size: [u32; 2],
    ) {
        if let Some(screen) = &mut self.screen {
            let group = screen.group.get(
                device,
                "planar receiver blend",
                &[(10, wgpu::BindingResource::TextureView(&screen.light))],
            );
            let bounds = Self::union_bounds(pictures.iter().filter(|p| p.transmitting)).unwrap();
            let [(x, w), (y, h)] = reflected_camera::texels(bounds, size);
            pass.set_scissor_rect(x, y, w, h);
            pass.set_pipeline(self.fade.ready().unwrap());
            pass.set_bind_group(0, screen.fade_group.cached().unwrap(), &[]);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(self.over.ready().unwrap());
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        } else if let Some(pipe) = self.direct.ready() {
            Self::draw_pictures(pass, pipe, pictures, &self.slots, size, false);
        }
    }
}
