//! One renderer-owned torus. Rebuild structural edits before lighting every
//! occupied face from this frame. Only finish_frame publishes the new atlas.
mod frame;
pub(crate) mod voxel;

use crate::{
    FrameInput, Scene,
    settings::RenderPreset,
    shading::dynamic_gi::*,
    view::{
        compile::{Compiled, Compiler},
        compute_groups::ComputeGroups,
        effective::Effective,
        frame::FrameContext,
    },
};
use frame::{Inputs, Planner};
use voxel::{
    buffers::Buffers,
    pipelines::{FORMAT, Pipelines},
};

struct Field {
    generation: u64,
    tier: RenderPreset,
    capacity: usize,
    // Encoded structural writes may be submitted even if the frame is
    // abandoned. Planning never submits and leaves a clean torus alone.
    uncommitted: bool,
    // Increments whenever voxel occupancy or cascade layout changes so
    // non-structural updates can reuse an atlas's cleared empty cells and
    // mip-4 macro mask without re-running the structural opacity pass.
    structure_gen: u64,
    buffers: Buffers,
}
struct Published {
    generation: u64,
    axes: wgpu::Buffer,
    inputs: Inputs,
    view: wgpu::TextureView,
}
pub(crate) struct DynamicGi {
    pipelines: Compiled<Pipelines>,
    field: Option<Field>,
    planner: Planner,
    committed: Option<Published>,
    pending: Option<Inputs>,
    stand_in: wgpu::TextureView,
    #[cfg(feature = "diagnostics")]
    observer: crate::view::ray_observation::Readbacks<crate::diagnostics::DynamicGiReport>,
    #[cfg(feature = "diagnostics")]
    finished: u64,
}

impl DynamicGi {
    pub fn new(device: &wgpu::Device) -> Self {
        let stand_in = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("no dynamic GI"),
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            pipelines: Default::default(),
            field: None,
            planner: Default::default(),
            committed: None,
            pending: None,
            stand_in,
            #[cfg(feature = "diagnostics")]
            observer: Default::default(),
            #[cfg(feature = "diagnostics")]
            finished: 0,
        }
    }
    pub fn stand_in(&self) -> &wgpu::TextureView {
        &self.stand_in
    }
    pub fn uniform(&self) -> VoxelGiUniform {
        self.pending
            .map_or_else(Default::default, |i| i.placement.uniform)
    }
    pub fn generation(&self) -> Option<u64> {
        self.pending
            .map(|_| self.field.as_ref().unwrap().generation)
    }
    pub fn committed_generation(&self) -> Option<u64> {
        self.committed.as_ref().map(|c| c.generation)
    }
    pub fn atlas(&self) -> &wgpu::TextureView {
        if let Some(inputs) = self.pending {
            &self.field.as_ref().unwrap().buffers.atlases[inputs.output].view
        } else {
            &self.stand_in
        }
    }
    pub fn lights(&self, scene: &Scene) -> Option<(VoxelGiUniform, &wgpu::TextureView)> {
        let committed = self.committed.as_ref()?;
        let i = committed.inputs;
        if i.scene != scene.id {
            return None;
        }
        Some((
            Grid::new(i.tier).placement(i.eye, scene.origin()).uniform,
            &committed.view,
        ))
    }
    pub fn copy_committed_sky(&self, encoder: &mut wgpu::CommandEncoder, frame: &wgpu::Buffer) {
        if let Some(published) = &self.committed {
            encoder.copy_buffer_to_buffer(
                &published.axes,
                0,
                frame,
                std::mem::offset_of!(crate::shading::uniforms::FrameUniform, diffuse_sky) as u64,
                96,
            );
        }
    }
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        effective: &Effective,
        input: &FrameInput,
        compiler: &Compiler,
    ) {
        #[cfg(feature = "diagnostics")]
        self.observer.begin();
        self.pending = None;
        let Some(tier) = effective.dynamic_gi else {
            self.field = None;
            if let Some(p) = self.pipelines.ready_mut() {
                p.direct_inputs.forget();
                p.gather_inputs.forget();
            }
            return;
        };
        let Some(p) = Pipelines::get(&mut self.pipelines, compiler) else {
            return;
        };
        let old = self.committed.as_ref().map(|c| c.inputs);
        let grid = Grid::new(tier);
        let mut next = Inputs::new(scene, input, tier, effective.local_lights);
        let same_tier = self.field.as_ref().is_some_and(|f| f.tier == tier);
        let clean = same_tier && self.field.as_ref().is_some_and(|f| !f.uncommitted);
        self.planner.plan(scene, &next, old.filter(|_| clean));
        if !self.planner.dirty.is_empty() {
            self.planner
                .sections(scene, &next.placement.uniform, next.mask);
        }
        let needed = if self.planner.dirty.is_empty() {
            0
        } else {
            self.planner.sections.len()
        };
        let fresh = self
            .field
            .as_ref()
            .is_none_or(|f| f.tier != tier || f.capacity < needed);
        if fresh {
            let capacity = needed.max(voxel::buffers::SECTION_BATCH);
            let retained = self.field.as_ref().filter(|_| same_tier).map(|f| {
                (
                    f.buffers.surfaces.clone(),
                    f.buffers.direct_torus.clone(),
                    f.buffers.counts.clone(),
                    f.buffers.occupied.clone(),
                )
            });
            self.field = Some(Field {
                generation: crate::scene::next_generation(),
                tier,
                capacity,
                uncommitted: true,
                structure_gen: 1,
                buffers: Buffers::new(device, p, grid, capacity, retained),
            });
            self.planner.relight_all = true;
            self.planner.relight.clear();
        }
        let first = usize::from(tier != RenderPreset::Low);
        next.output = first + usize::from(old.is_some_and(|i| i.output == first));
        if let Some(i) = old
            && clean
            && !fresh
            && self.planner.dirty.is_empty()
            && !self.planner.relight_all
            && self.planner.relight.is_empty()
            && next.unchanged(i)
        {
            next.output = i.output;
            next.reuse = true;
        }
        if !compiler.planning() && !next.reuse {
            let field = self.field.as_mut().unwrap();
            field.uncommitted = true;
            let structure_changed = fresh
                || !clean
                || self.planner.scrolled != 0
                || self.planner.structural_dirty
                || old.is_none_or(|i| {
                    i.mask != next.mask
                        || i.placement.uniform.cascades != next.placement.uniform.cascades
                });
            if structure_changed {
                field.structure_gen += 1;
            }
        }
        self.pending = Some(next);
    }
    pub fn abandon_capture(&mut self) {
        self.pending = None;
        self.field = None;
    }
    pub fn finish_frame(&mut self) {
        self.committed = self.pending.take().map(|inputs| {
            let field = self.field.as_mut().unwrap();
            field.uncommitted = false;
            let atlas = &field.buffers.atlases[inputs.output];
            Published {
                generation: field.generation,
                axes: atlas.axes.clone(),
                inputs,
                view: atlas.view.clone(),
            }
        });
        #[cfg(feature = "diagnostics")]
        {
            self.observer.submitted();
            self.finished += 1;
        }
    }
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>) {
        let Some(i) = self.pending else { return };
        let field = self.field.as_mut().unwrap();
        let structure_gen = field.structure_gen;
        let b = &mut field.buffers;
        let dirty = self.planner.dirty.len() as u32;
        let second = i.tier != RenderPreset::Low;
        if !i.reuse {
            ctx.encoder.copy_buffer_to_buffer(
                &ctx.bindings.frame,
                std::mem::offset_of!(crate::shading::uniforms::FrameUniform, diffuse_sky) as u64,
                &b.atlases[i.output].axes,
                0,
                96,
            );
            let p = self.pipelines.ready_mut().unwrap();
            let direct = if second { 0 } else { i.output };
            let relight_all = self.planner.relight_all;
            let relight_count = self.planner.relight.len() as u32;
            let run_direct = relight_all || relight_count != 0;
            let need_opacity = second && b.atlases[i.output].structure_gen != structure_gen;
            b.upload(
                ctx.queue,
                &i.placement,
                &self.planner.dirty,
                &self.planner.sections,
            );
            if !relight_all && relight_count != 0 {
                b.upload_relight(ctx.queue, &self.planner.relight);
            }
            if dirty != 0 {
                ctx.encoder.clear_buffer(&b.occupied, 0, Some(8));
                ctx.encoder.clear_buffer(&b.indirect, 0, None);
            }
            if !relight_all && relight_count != 0 {
                ctx.encoder.clear_buffer(&b.relight_indirect, 0, None);
            }
            let mut passes = ComputeGroups::new(ctx.encoder, ctx.timing, "dynamic GI");
            if dirty != 0 {
                b.rebuild(
                    passes.group("GI voxelization and resolve"),
                    p,
                    &ctx.scene.scene_group,
                    ctx.scene.materials.ray_maps(),
                    dirty,
                    self.planner.sections.len(),
                );
                b.compact(passes.group("GI occupied faces"), p);
            }
            if !relight_all && relight_count != 0 {
                b.compact_relight(passes.group("GI occupied faces"), p, relight_count);
            }
            if need_opacity {
                let pass = passes.group("GI structural opacity");
                b.opacity(pass, p, i.output);
                b.filter(pass, p, i.output, true);
                b.atlases[i.output].structure_gen = structure_gen;
            }
            use crate::shading::bind::group0::*;
            use wgpu::BindingResource::{Sampler, TextureView};
            let common = [
                (FRAME, ctx.bindings.frame.as_entire_binding()),
                (
                    CLUSTERS,
                    ctx.views.volume_lists.buffer().as_entire_binding(),
                ),
                (DECALS, ctx.scene.decals.buffer().as_entire_binding()),
                (DECAL_ATLAS, TextureView(&ctx.scene.decals.atlas.view)),
                (DECAL_SAMPLER, Sampler(&ctx.scene.decals.sampler)),
                (LINEAR_SAMPLER, Sampler(&ctx.scene.gi_sampler)),
            ];
            if run_direct {
                let lights = (LIGHTS, ctx.scene.lights.buffer().as_entire_binding());
                let inputs = p.direct_inputs.get_for_alternating(
                    ctx.device,
                    "GI direct inputs",
                    common.iter().cloned().chain([
                        lights,
                        (LOOKUP_TABLES, TextureView(&ctx.scene.lookup_tables)),
                        (
                            ENVIRONMENT_SAMPLER,
                            Sampler(&ctx.scene.environments.sampler),
                        ),
                        (LIGHT_GRID, TextureView(ctx.scene.light_grid.view())),
                    ]),
                    0,
                    None,
                );
                let pass = passes.group("GI direct lighting");
                pass.set_pipeline(&p.direct);
                pass.set_bind_group(0, inputs, &[]);
                if relight_all {
                    pass.set_bind_group(1, b.atlases[i.output].direct_all.as_ref().unwrap(), &[]);
                    pass.dispatch_workgroups_indirect(&b.indirect, 0);
                } else {
                    pass.set_bind_group(1, b.atlases[i.output].direct_dirty.as_ref().unwrap(), &[]);
                    pass.dispatch_workgroups_indirect(&b.relight_indirect, 0);
                }
            }
            let filter_pass = passes.group("GI directional filtering");
            b.publish_direct(filter_pass, p, direct);
            let low_need_mask = !second && b.atlases[direct].structure_gen != structure_gen;
            b.filter(filter_pass, p, direct, low_need_mask);
            if low_need_mask {
                b.atlases[direct].structure_gen = structure_gen;
            }
            if second {
                let pass = passes.group("GI second bounce");
                pass.set_pipeline(&p.propagate);
                pass.set_bind_group(
                    0,
                    p.gather_inputs.get(ctx.device, "GI gather inputs", &common),
                    &[],
                );
                pass.set_bind_group(1, b.atlases[i.output].propagate.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups_indirect(&b.indirect, 0);
                // Mip 4 macro mask was already built by GI structural opacity
                // for this structure_gen and propagate preserves mip-0 alpha.
                b.filter(passes.group("GI directional filtering"), p, i.output, false);
            }
        }
        #[cfg(feature = "diagnostics")]
        if ctx.effective.dynamic_gi_observation && self.observer.available() {
            use crate::settings::DynamicGiQuality;
            let report = crate::diagnostics::DynamicGiReport {
                frame: self.finished,
                quality: DynamicGiQuality::Preset.resolve(i.tier),
                cascade_count: i.placement.uniform.count,
                cell_widths: i.placement.uniform.cascades.map(|c| c.cell),
                scrolled_bricks: self.planner.scrolled,
                dirty_bricks: dirty,
                rebuilt_bricks: dirty,
                second_bounce: second && !i.reuse,
                ..Default::default()
            };
            let target = self.observer.copy_target(ctx.device, 4, report);
            ctx.encoder
                .copy_buffer_to_buffer(&b.occupied, 0, target, 0, 4);
        }
    }
    #[cfg(feature = "diagnostics")]
    pub fn take_reports(
        &mut self,
        device: &wgpu::Device,
    ) -> Vec<crate::diagnostics::DynamicGiReport> {
        let mut reports = Vec::new();
        self.observer.drain(device, |bytes, mut report, skipped| {
            let count = bytemuck::pod_read_unaligned(bytes);
            report.skipped = skipped;
            report.occupied_cells = count;
            // lit_cells includes cells retained unchanged in a reused field.
            report.lit_cells = count;
            if report.second_bounce {
                report.propagated_cells = count;
            }
            reports.push(report);
        });
        reports
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
