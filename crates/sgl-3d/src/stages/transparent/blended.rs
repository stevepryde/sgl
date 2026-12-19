//! Interleave blended surfaces, glow and sprites and bind the inputs for each beauty.
use super::sprites;
use super::volumes;
use crate::shading::bind::{self, BindingTier, BlendedTrace};
use crate::view::FrameViews;

use crate::view::frame::FrameContext;
use crate::view::pipelines::{GeometryPass, GeometryPipelines};

/// The camera's blended surfaces, glow and sprite batches, in the
/// stage's pass `pass` onto its beauty, back to front, tested against
/// the opaque depth without writing it, the surfaces with their group 3
/// `group` (none while the list is empty), each batch between
/// the surfaces farther and nearer than it (`DrawList::batches_before`),
/// and onto the temporal masks where the pass writes them (`masked`).
pub(super) fn draw(
    (scene, views): (&crate::Scene, &FrameViews),
    (lit, unlit, wet): (&wgpu::BindGroup, &wgpu::BindGroup, bool),
    pipelines: &mut GeometryPipelines,
    pass: &mut wgpu::RenderPass<'_>,
    (masked, planar, water): (bool, bool, Option<crate::MaterialId>),
    group: Option<&wgpu::BindGroup>,
    (sprites, glow): (&sprites::Sprites, Option<super::glow::Draw<'_>>),
) {
    let list = &views.blended;
    let uses_picture = |i| {
        list.planar_receiver(scene, i)
            .is_some_and(|id| views.mirrors.contains(&id))
    };
    // Soft sprites and programmable glow can replace material group 3. Restore
    // it before each surface run. Only a composite that
    // shows transmitting reflectors splits runs by the pipeline variant.
    let mut surfaces = |pass: &mut wgpu::RenderPass<'_>, mut range: std::ops::Range<usize>| {
        let Some(group) = group.filter(|_| !range.is_empty()) else {
            return;
        };
        pass.set_bind_group(0, lit, &[]);
        pass.set_bind_group(3, group, &[]);
        while !range.is_empty() {
            let excluded = |i| water.is_some_and(|id| list.batch_material(i) == id);
            if excluded(range.start) {
                range.start += 1;
                continue;
            }
            let active = planar && uses_picture(range.start);
            let end = if planar || water.is_some() {
                (range.start + 1..range.end)
                    .find(|&i| excluded(i) || (planar && uses_picture(i) != active))
                    .unwrap_or(range.end)
            } else {
                range.end
            };
            let kind = GeometryPass::Blended {
                temporal_masks: masked,
                planar: active,
                water: wet,
            };
            list.draw_batches(
                scene,
                pipelines,
                &views.instances,
                pass,
                kind,
                range.start..end,
            );
            range.start = end;
        }
    };
    let mut drawn = 0;
    use crate::view::sprites::BlendedBatch;
    for (&listed, &depth) in views
        .sprites
        .order
        .iter()
        .zip(views.sprites.blended_depths())
    {
        let farther = list.batches_before(depth);
        surfaces(pass, drawn..farther);
        drawn = drawn.max(farther);
        match listed {
            BlendedBatch::Sprite(i) => {
                sprites.draw_blended(pass, scene, unlit, &views.sprites.blended()[i], masked, wet)
            }
            BlendedBatch::Glow(i) => {
                if let Some(glow) = glow {
                    glow.blended(pass, scene, unlit, i);
                }
            }
        }
    }
    surfaces(pass, drawn..list.batch_count());
}

/// The bindings a blended draw's group 3 has at most
/// (`shading::bind::blended`, the Extended tier's).
const BLENDED_ENTRIES: usize = 8;

/// A blended draw's group 3 (`shading::bind::blended`), kept while it binds
/// the same method result and surface depth, and its `BlendedTrace`
/// uniform, written when the values change.
pub(super) struct Group {
    layout: wgpu::BindGroupLayout,
    // Each live opaque depth can pair with the receiver depth or
    // itself, with and without transmission and volume layers.
    groups: Vec<(Key, wgpu::BindGroup)>,
    trace: wgpu::Buffer,
    written: Option<BlendedTrace>,
    pub(super) planar: bool,
}

#[derive(PartialEq)]
struct Key {
    depth: wgpu::TextureView,
    surface: wgpu::TextureView,
    reflections: wgpu::TextureView,
    copy: Option<wgpu::TextureView>,
    layers: Option<wgpu::TextureView>,
}

impl Group {
    pub(super) fn prune(&mut self, targets: &crate::view::targets::SharedTargets) {
        self.groups.retain(|(key, _)| {
            targets.holds_depth(&key.depth) && targets.holds_surface_depth(&key.surface)
        });
    }
    pub(super) fn new(device: &wgpu::Device, blended: &wgpu::BindGroupLayout, label: &str) -> Self {
        Self {
            layout: blended.clone(),
            groups: Vec::new(),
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
        }
    }

    pub(super) fn forget(&mut self) {
        self.groups.clear();
    }

    pub(super) fn forget_picture(&mut self) {
        if self.planar {
            self.forget();
            self.planar = false;
        }
    }

    /// A blended draw's group 3 `blended`: the screen-space method's
    /// `reflections` with its cutoff and fade where the draw composes them,
    /// else `no_reflections` and no trace, and the frame's surface depth;
    /// on a device of `tier` `Extended`, the transmission `copy` where it
    /// holds the frame, else `no_reflections` in its place, the opaque
    /// depth, and the volume layers where they hold the frame (`volumes`),
    /// else the opaque depth in their place.
    pub(super) fn bind(
        &mut self,
        ctx: &FrameContext<'_>,
        no_reflections: &wgpu::TextureView,
        (reflections, copy, volumes): (
            Option<&wgpu::TextureView>,
            Option<&wgpu::TextureView>,
            Option<&volumes::Layers>,
        ),
        tier: BindingTier,
    ) -> &wgpu::BindGroup {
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
        if self.written != Some(values) {
            crate::counters::write_buffer(ctx.queue, &self.trace, 0, bytemuck::bytes_of(&values));
            self.written = Some(values);
        }
        let reflections = if self.planar {
            reflections.unwrap_or(no_reflections)
        } else {
            traced.map_or(no_reflections, |(_, view)| view)
        };
        let key = Key {
            depth: ctx.targets.depth.clone(),
            surface: ctx.surface.depth.clone(),
            reflections: reflections.clone(),
            copy: copy.cloned(),
            layers: volumes.map(|v| v.entry.clone()),
        };
        if let Some(index) = self.groups.iter().position(|(k, _)| *k == key) {
            return &self.groups[index].1;
        }
        // Each method has one output. A method or resolution switch
        // retires it independently of depth parity and receiver visibility.
        if reflections != no_reflections {
            self.groups
                .retain(|(k, _)| &k.reflections == no_reflections || &k.reflections == reflections);
        }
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
        push(bind::blended::TRACE, self.trace.as_entire_binding());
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
        let entries = entries.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blended reflections"),
            layout: &self.layout,
            entries: &entries[..len],
        });
        self.groups.push((key, group));
        &self.groups.last().unwrap().1
    }
}
