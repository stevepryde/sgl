use super::sprites;
use crate::view::FrameViews;
use crate::view::bindings::FrameBindings;
use crate::view::pipelines::{GeometryPass, GeometryPipelines};

/// The camera's blended surfaces and blended sprite batches, in the
/// stage's pass `pass` onto its beauty, back to front, tested against
/// the opaque depth without writing it, the surfaces with their group 3
/// `group` (none while the list is empty), each sprite batch between
/// the surfaces farther and nearer than it (`DrawList::batches_before`),
/// and onto the temporal masks where the pass writes them (`masked`).
pub(super) fn draw(
    (scene, views, bindings): (&crate::Scene, &FrameViews, &FrameBindings),
    pipelines: &mut GeometryPipelines,
    pass: &mut wgpu::RenderPass<'_>,
    (masked, planar): (bool, bool),
    group: Option<&wgpu::BindGroup>,
    sprites: &sprites::Sprites,
) {
    let list = &views.blended;
    let uses_picture = |i| {
        list.planar_receiver(scene, i)
            .is_some_and(|id| views.mirrors.contains(&id))
    };
    // Restore the groups after a sprite batch. Only a composite that
    // shows transmitting reflectors splits runs by the pipeline variant.
    let mut surfaces = |pass: &mut wgpu::RenderPass<'_>, mut range: std::ops::Range<usize>| {
        let Some(group) = group.filter(|_| !range.is_empty()) else {
            return;
        };
        pass.set_bind_group(0, bindings.camera_lit(), &[]);
        pass.set_bind_group(3, group, &[]);
        while !range.is_empty() {
            let active = planar && uses_picture(range.start);
            let end = if planar {
                (range.start + 1..range.end)
                    .find(|&i| uses_picture(i) != active)
                    .unwrap_or(range.end)
            } else {
                range.end
            };
            let kind = GeometryPass::Blended {
                temporal_masks: masked,
                planar: active,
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
    for listed in views.sprites.blended() {
        let farther = list.batches_before(listed.depth);
        surfaces(pass, drawn..farther);
        drawn = drawn.max(farther);
        sprites.draw_blended(pass, scene, bindings.camera_unlit(), listed, masked);
    }
    surfaces(pass, drawn..list.batch_count());
}
