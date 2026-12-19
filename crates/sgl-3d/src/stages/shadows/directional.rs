//! The directional light's shadow cascades: one layer of a depth array per
//! cascade, each drawn from its view's GPU-built draw list when its content
//! or projection changed (`cache`). A probe capture draws its own cascades,
//! CPU-built, into the same layers.
mod cache;

use crate::Scene;
use crate::shading::uniforms::FrameUniform;
use crate::stages::shadows::local::ShadowFrame;
use crate::view::cascades::MAX_SHADOW_CASCADES;
use crate::view::draw_list::gpu::{LatePhase, cascade_cull};
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::frame::FrameContext;
use crate::view::pipelines::{GeometryPass, GeometryPipelines};
use crate::view::{CascadeWork, FrameViews, ViewData};
use glam::Mat4;

/// Each cascade's timing group, nearest first.
const TIMING: [&str; MAX_SHADOW_CASCADES] = [
    "directional shadow cascade 0",
    "directional shadow cascade 1",
    "directional shadow cascade 2",
    "directional shadow cascade 3",
];

/// The timing group of a live probe refresh's cascades.
pub(super) const CAPTURE_TIMING: &str = "probe refresh shadows";

pub(crate) struct Directional {
    /// Every cascade's layer, as lit group 0 samples them.
    pub array: wgpu::TextureView,
    /// Each cascade's layer, nearest first.
    pub layers: [wgpu::TextureView; MAX_SHADOW_CASCADES],
    /// Exact per-layer reuse cache.
    cache: cache::Cache,
}

impl Directional {
    /// Cascades of `size` texels.
    pub fn new(device: &wgpu::Device, size: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("directional shadow cascades"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: MAX_SHADOW_CASCADES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            array: texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            layers: std::array::from_fn(|layer| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer as u32,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            }),
            cache: cache::Cache::default(),
        }
    }

    /// Each cascade's size in texels.
    pub fn size(&self) -> u32 {
        self.array.texture().width()
    }

    /// Commits the last prepared frame's cache state once submitted (F-4).
    pub fn finish_frame(&mut self) {
        self.cache.finish();
    }

    /// Invalidates all cached cascade layers after a test overwrites a layer
    /// out-of-band.
    #[cfg(test)]
    pub(crate) fn invalidate_cache(&mut self) {
        self.cache.invalidate_all();
    }

    /// Plans which cascade layers need redrawing and prepares only those
    /// slots' uniforms and draw lists.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        scene: &Scene,
        views: &mut FrameViews,
        frame_uniform: &FrameUniform,
        frame: ShadowFrame,
        readers: bool,
        planning: bool,
    ) {
        let count = (frame_uniform.shadow_cascade_count as usize).min(MAX_SHADOW_CASCADES);
        let mut matrices = [Mat4::IDENTITY; MAX_SHADOW_CASCADES];
        let mut cascade_views = [ViewData::shadow_cascade(Mat4::IDENTITY); MAX_SHADOW_CASCADES];
        let mut culls = [bytemuck::Zeroable::zeroed(); MAX_SHADOW_CASCADES];
        for index in 0..count {
            let matrix =
                Mat4::from_cols_array_2d(&frame_uniform.shadow_cascades[index].clip_from_world);
            let view = ViewData::shadow_cascade(matrix);
            matrices[index] = matrix;
            cascade_views[index] = view;
            culls[index] = cascade_cull(&view, frame.mask);
        }
        let work = self.cache.plan(
            scene,
            self.size(),
            &matrices[..count],
            &culls[..count],
            frame,
            readers,
            planning,
        );
        views.cascade_count = count;
        views.cascade_work = work;
        for (index, slot) in views.cascades.iter_mut().enumerate() {
            if index < count && work[index] == CascadeWork::Draw {
                slot.set(queue, cascade_views[index]);
                let started = crate::counters::Moment::now();
                slot.list
                    .prepare(device, queue, scene, culls[index], LatePhase::Off, None);
                let eye = frame.eye;
                slot.list.prepare_scatter(
                    device,
                    queue,
                    scene,
                    culls[index],
                    [eye; 2],
                    LatePhase::Off,
                );
                slot.built(started);
            } else {
                if index >= count || scene.scatter.is_empty() {
                    slot.list.scatter.clear();
                } else {
                    slot.list.retain_scatter(scene);
                }
                slot.clear_times();
            }
        }
    }

    /// Each of the frame's cascades that requires redraw, while something in
    /// the frame reads them (`ShadowMapDraws::directional`).
    pub fn encode(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.effective.shadow_maps.directional {
            return;
        }
        let count = ctx.views.cascade_count;
        for (index, slot) in ctx.views.cascades[..count].iter().enumerate() {
            if ctx.views.cascade_work[index] != CascadeWork::Draw {
                continue;
            }
            let started = crate::counters::Moment::now();
            let mut pass = begin(
                ctx.encoder,
                &self.layers[index],
                ctx.timing.and_then(|t| t.render_pass(TIMING[index])),
            );
            pass.set_bind_group(0, ctx.bindings.cascade(index), &[]);
            slot.list.draw(
                ctx.scene,
                ctx.pipelines,
                &mut pass,
                GeometryPass::DirectionalShadow,
            );
            drop(pass);
            slot.recorded_since(started);
        }
    }

    /// A probe capture's cascades: `casters` drawn under each of `groups`,
    /// one per cascade, nearest first; a live refresh's `timing` times them
    /// as `probe refresh shadows`. Real captures overwrite the shared layers
    /// and immediately invalidate the directional cache.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_capture(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        (casters, drawn): (&DrawList, &DrawInstances),
        groups: &[wgpu::BindGroup],
        timing: Option<&crate::timing::GpuTiming>,
        planning: bool,
    ) {
        if !planning && !groups.is_empty() {
            self.cache.invalidate_all();
        }
        for (layer, group) in self.layers.iter().zip(groups) {
            let mut pass = begin(
                encoder,
                layer,
                timing.and_then(|timing| timing.render_pass(CAPTURE_TIMING)),
            );
            pass.set_bind_group(0, group, &[]);
            casters.draw(
                scene,
                pipelines,
                drawn,
                &mut pass,
                GeometryPass::CaptureShadow,
            );
        }
    }
}

/// A depth-only pass that clears `layer`.
fn begin<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    layer: &wgpu::TextureView,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("directional shadow cascade"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: layer,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod cache_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod casters_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
