//! Demand-driven glow variants. Only colour draws may bind opaque depth.
use super::effects::{self, Form};
use crate::view::{
    cached_group::Alternating,
    compile::{Compiled, SharedModule},
    frame::FrameContext,
};
use crate::{GlowShaderId, Scene, effects::GlowBlend, scene::transient::Batch};
use std::collections::HashMap;

type Id = Option<GlowShaderId>;
struct Variants {
    module: SharedModule,
    slots: HashMap<(GlowBlend, Form), Compiled<wgpu::RenderPipeline>>,
}
#[derive(Default)]
pub(super) struct Glow {
    variants: HashMap<(Id, bool), Variants>,
    layout: Option<wgpu::BindGroupLayout>,
    groups: Alternating<wgpu::TextureView, wgpu::BindGroup>,
}
#[derive(Clone, Copy)]
pub(super) struct Draw<'a> {
    variants: &'a HashMap<(Id, bool), Variants>,
    depth: &'a wgpu::BindGroup,
    wet: bool,
    masked: bool,
}
impl Glow {
    pub fn resize(&mut self) {
        self.groups.forget();
    }
    pub fn prepare(
        &mut self,
        ctx: &FrameContext<'_>,
        exposure: &wgpu::TextureView,
        wet: bool,
        masked: bool,
        depth: bool,
    ) -> Option<Draw<'_>> {
        let programs = &ctx.scene.glow_shaders.slots;
        self.variants
            .retain(|(id, _), _| id.is_none_or(|id| programs.get(id).is_some()));
        if !ctx.effective.composite.glow {
            self.groups.forget();
            return None;
        }
        let layout = self
            .layout
            .get_or_insert_with(|| effects::depth_layout(ctx.device));
        for batch in &ctx.scene.transient.batches {
            if batch.range.is_empty() {
                continue;
            }
            let program = batch.shader.map(|id| programs.get(id).unwrap());
            let mut prepare = |wet, blend, form| {
                let variants = self.variants.entry((batch.shader, wet)).or_insert_with(|| {
                    let source = program.map(|p| p.source.clone());
                    Variants {
                        module: SharedModule::new("glow", move || {
                            crate::shading::glow::program(source.as_deref(), wet)
                        }),
                        slots: HashMap::new(),
                    }
                });
                let label = match (form, blend) {
                    (Form::Depth, _) => "glow depth",
                    (_, GlowBlend::Blended) => "blended glow",
                    _ => "additive glow",
                };
                variants
                    .slots
                    .entry((blend, form))
                    .or_default()
                    .get(ctx.compiler, label, || {
                        let module = variants.module.clone();
                        let unlit = ctx.bindings.unlit.clone();
                        let layout = layout.clone();
                        let params = program
                            .map(|_| ctx.scene.transient.uniform.as_ref().unwrap().layout.clone());
                        let resources = program
                            .and_then(|p| p.inputs.as_ref())
                            .map(|i| i.layout.clone());
                        move |creator| {
                            let water;
                            let unlit = if wet {
                                water = crate::shading::bind::water_frame(creator.device(), false);
                                &water
                            } else {
                                &unlit
                            };
                            effects::pipeline(
                                creator,
                                unlit,
                                &layout,
                                effects::Program {
                                    shader: module.get(creator.device()),
                                    particle: None,
                                    blended: blend == GlowBlend::Blended,
                                    params: params.as_ref(),
                                    resources: resources.as_ref(),
                                },
                                form,
                            )
                        }
                    });
            };
            prepare(wet, batch.blend, Form::Color(masked));
            if depth {
                prepare(false, GlowBlend::Additive, Form::Depth);
            }
        }
        let target = &ctx.targets.depth;
        let depth = self.groups.get(
            |bound| bound == target,
            || {
                (
                    target.clone(),
                    effects::depth_group(ctx.device, layout, target, exposure),
                )
            },
        );
        Some(Draw {
            variants: &self.variants,
            depth,
            wet,
            masked,
        })
    }
}
impl Draw<'_> {
    pub fn blended(
        self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
        index: usize,
    ) {
        let b = &scene.transient.batches[index];
        self.draw(pass, scene, unlit, b, b.range.end, false);
    }
    /// The additive run and displaced depth retain submission order. Adjacent
    /// built-in ranges have identical state and need only one draw.
    pub fn ordered(
        self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
        depth: bool,
    ) {
        let mut batches = scene
            .transient
            .batches
            .iter()
            .filter(|b| !b.range.is_empty() && (depth || b.blend == GlowBlend::Additive))
            .peekable();
        while let Some(b) = batches.next() {
            let mut end = b.range.end;
            if b.shader.is_none() {
                while let Some(next) =
                    batches.next_if(|n| n.shader.is_none() && n.range.start == end)
                {
                    end = next.range.end;
                }
            }
            self.draw(pass, scene, unlit, b, end, depth);
        }
    }
    fn draw(
        self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &Scene,
        unlit: &wgpu::BindGroup,
        b: &Batch,
        end: u32,
        depth: bool,
    ) {
        let key = if depth {
            (GlowBlend::Additive, Form::Depth)
        } else {
            (b.blend, Form::Color(self.masked))
        };
        let Some(pipeline) = self.variants[&(b.shader, !depth && self.wet)].slots[&key].ready()
        else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, unlit, &[]);
        if !depth {
            pass.set_bind_group(1, self.depth, &[]);
        }
        if let Some(id) = b.shader {
            pass.set_bind_group(
                2,
                &scene.transient.uniform.as_ref().unwrap().group,
                &[b.offset],
            );
            if let Some(inputs) = &scene.glow_shaders.slots.get(id).unwrap().inputs {
                pass.set_bind_group(3, scene.input_group(inputs, false), &[]);
            }
        }
        pass.set_vertex_buffer(0, scene.transient.glow.slice(..));
        pass.draw(b.range.start..end, 0..1);
    }
}
