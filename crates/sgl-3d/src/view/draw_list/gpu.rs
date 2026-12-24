//! A GPU-built view's draw list (the architecture's "GPU draw lists and
//! occlusion culling"): the camera's opaque and masked surfaces and each
//! directional cascade's casters. The view owns what its cull writes and
//! its passes draw from: its cull for the frame (`CullView`), its lists
//! (the visible lists, the late list and the late section queue, with
//! their counts), the dispatch buffer that drives the indirect dispatches,
//! its cluster lists, which hold every set's region of draw instances, one
//! for each phase it culls, and, for a cascade, a paired region past them,
//! and its draws: its statistics words, then each set's early indirect
//! command, then each set's late one, then each set's paired one, then, for
//! the camera with diagnostics, each candidate's appended sections. The cull
//! stage (`stages::cull`) writes them from the scene's candidates; the
//! shadow and opaque stages draw them through the executor here, one
//! `draw_indirect` per set and phase whose instances are the sections that
//! passed, with the set's region of that phase's cluster list bound as the
//! draw-instance buffer, as Bevy 9d12036's meshlet hardware raster draws
//! its visible clusters (crates/bevy_pbr/src/meshlet/
//! visibility_buffer_raster_node.rs 592, visibility_buffer_hardware_raster.wesl),
//! and for a cascade one `draw_indexed_indirect` per opaque set of its
//! paired sections over `PAIRED_INDICES`, so they keep the vertex reuse an indexed draw has.
//! A cascade draws its static instances' indexed casters from its CPU-built
//! indexed list (`indexed`), which its cull leaves to it, in the same pass.
//! Only the camera culls a late phase, while occlusion culling runs; only
//! the cascades pair.
mod indexed;
pub(crate) mod scatter;
use super::Binder;
use crate::Scene;
use crate::content::identity::MaterialId;
use crate::shading::culling::{
    CANDIDATE_STATISTICS_WORDS, CULL_CAMERA, CULL_CANDIDATE_STATISTICS, CULL_DISPATCH_WORDS,
    CULL_FRUSTUM, CULL_INDEXED_CASTERS, CULL_LOD, CULL_NEAR, CULL_PAIRED, CULL_WORKGROUP,
    CullListsHeader, CullStatistics, CullView, DrawCommand, PAIRED_INDICES, dispatch_side,
    late_entries, words,
};
use crate::shading::vertex::{DRAW_INSTANCE_SLOT, DrawInstance};
use crate::view::ViewData;
use crate::view::culling::Frustum;
use crate::view::pipelines::{Alpha, GeometryPass, GeometryPipelines, Variant};
use crate::view::population::camera_variant;
use glam::{DMat4, Mat4};
use std::ops::Range;

/// A phase of a GPU-built view's draws: the early phase's, which prepare
/// culls, and, while the camera culls occlusion, the late phase's: what
/// the early phase found occluded and the late phase finds visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Early,
    Late,
}

/// The kinds of command a view's draws hold for each set: early, late and
/// paired.
const COMMAND_KINDS: u32 = 3;

/// One set a view draws this frame: its index, which is its command's, its
/// region, the pipeline variant and material it draws with, and the
/// positions slab a cascade's casters of it pull their positions from.
struct DrawnSet {
    index: u32,
    region: Range<u32>,
    variant: Variant,
    mirrored: bool,
    material: MaterialId,
    positions: u32,
}

pub(crate) struct GpuList {
    pub scatter: Vec<scatter::Run>,
    /// The frame's `CullView`.
    uniform: wgpu::Buffer,
    /// `CullLists`: its header, then its lists' entries.
    lists: wgpu::Buffer,
    /// The indirect dispatches the finalizes write (`CULL_DISPATCH_WORDS`).
    dispatch: wgpu::Buffer,
    /// Every set's region of draw instances, for the early phase and for
    /// the late, each placed as the set's record says; the early one's
    /// paired regions follow its own, each placed alike.
    regions: wgpu::Buffer,
    late_regions: wgpu::Buffer,
    /// Its statistics, each set's early, late and paired commands, and the
    /// candidates' statistics.
    draws: wgpu::Buffer,
    /// What `draws` holds as each frame starts, which the frame's encoder
    /// copies over it: zero statistics and counts, and every command
    /// `DrawCommand::RESET`.
    reset: wgpu::Buffer,
    /// The commands each kind holds room for in `draws`: the late ones
    /// follow the early ones, the paired ones the late ones, and the
    /// candidates' statistics them all.
    commands: u32,
    /// The active prefix of `reset` copied into `draws` by `encode_reset`.
    reset_bytes: u64,
    /// Whether this list is a camera view (as opposed to a directional cascade).
    camera: bool,
    /// Whether the frame culls a late phase.
    late: bool,
    /// Whether the frame pairs (`CULL_PAIRED`), where its paired regions
    /// start, and the indices its paired draws draw.
    paired: bool,
    paired_region: u32,
    paired_indices: wgpu::Buffer,
    /// The candidates it culls this frame, and whether it counts their
    /// statistics.
    candidates: u32,
    candidate_statistics: bool,
    drawn: Vec<DrawnSet>,
    /// A cascade's CPU-built indexed list of its indexed casters.
    indexed: Option<indexed::IndexedCascade>,
}

/// A buffer of at least `size` bytes, or `buffer` when it holds them.
fn grown(
    device: &wgpu::Device,
    buffer: &mut wgpu::Buffer,
    size: u64,
    label: &str,
    usage: wgpu::BufferUsages,
) -> bool {
    if buffer.size() >= size {
        return false;
    }
    // Rounded up to a power of two, but never past what the device creates
    // and, for a storage buffer, binds whole: the scene refuses content
    // past those, a cascade's cluster list, which holds every region twice,
    // counted (`Candidates::most_regions`), so `size` itself fits.
    let limits = device.limits();
    let mut most = limits.max_buffer_size;
    if usage.contains(wgpu::BufferUsages::STORAGE) {
        most = most.min(limits.max_storage_buffer_binding_size);
    }
    *buffer = crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.next_power_of_two().min(most).max(size),
            usage,
            mapped_at_creation: false,
        },
    );
    true
}

/// The bytes of `count` records of `T`, for a binding that is never empty.
fn bytes_of<T>(count: u32) -> u64 {
    u64::from(count.max(1)) * std::mem::size_of::<T>() as u64
}

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE;

/// Whether a GPU-built draw list reserves and/or executes a late occlusion
/// culling phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LatePhase {
    /// Occlusion culling is disabled: no late capacity, no late execution.
    Off,
    /// Occlusion culling is enabled, but early culling cannot occlude this
    /// frame: keep late buffers warmed (AR-14) while executing only the early
    /// phase.
    CapacityOnly,
    /// Full two-phase occlusion culling: reserve capacity and execute both
    /// phases.
    Run,
}

impl GpuList {
    pub fn has_outlines(&self, scene: &Scene) -> bool {
        !scene.outlines.groups.is_empty()
            && self
                .drawn
                .iter()
                .any(|s| scene.outlines.groups.contains_key(&s.material))
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, size, usage| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                },
            )
        };
        Self {
            uniform: buffer(
                "cull view",
                std::mem::size_of::<CullView>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            lists: buffer("cull lists", 16, STORAGE),
            dispatch: buffer(
                "cull dispatch",
                u64::from(CULL_DISPATCH_WORDS) * 4,
                STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            regions: buffer("cluster list", 16, STORAGE),
            late_regions: buffer("late cluster list", 16, STORAGE),
            draws: buffer("view draws", 16, STORAGE),
            reset: buffer("view draws reset", 16, wgpu::BufferUsages::COPY_SRC),
            commands: 0,
            reset_bytes: std::mem::size_of::<CullStatistics>() as u64,
            camera: false,
            late: false,
            paired: false,
            paired_region: 0,
            paired_indices: crate::counters::buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("paired indices"),
                    contents: bytemuck::cast_slice(&PAIRED_INDICES),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ),
            candidates: 0,
            candidate_statistics: false,
            drawn: Vec::new(),
            scatter: Vec::new(),
            indexed: None,
        }
    }

    /// Prepares the frame's cull of `scene` from `view` (its planes, level
    /// of detail and flags; the counts are filled here), with a late phase
    /// when `late` and paired regions where its flags pair: grows its
    /// buffers to the scene's candidates, sets and regions, uploads the cull
    /// and chooses the sets it draws, those its population can show under
    /// the frame's mask, but for the camera's sets of the materials that
    /// name `mirror`, a reflected view's own reflector, whose surfaces are
    /// the mirror its picture is seen in.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        mut view: CullView,
        late: LatePhase,
        mirror: Option<crate::PlanarReflectorId>,
    ) {
        let candidates = scene.candidates.end();
        let sets = &scene.candidates.sets;
        let statistics = view.flags & CULL_CANDIDATE_STATISTICS != 0;
        let late_capacity = late != LatePhase::Off;
        let late_run = late == LatePhase::Run;
        // The queue holds a slot for each section a visible candidate's
        // chosen level draws: no more than its set's region holds.
        let queue_capacity = if late_capacity { sets.region_end() } else { 0 };
        let entries = if late_capacity {
            late_entries(candidates, queue_capacity)
        } else {
            u64::from(candidates)
        };
        grown(
            device,
            &mut self.lists,
            std::mem::size_of::<CullListsHeader>() as u64
                + entries.max(1) * std::mem::size_of::<[u32; 2]>() as u64,
            "cull lists",
            STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let regions_usage = STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC;
        let regions = bytes_of::<DrawInstance>(sets.region_end());
        let paired = view.flags & CULL_PAIRED != 0;
        grown(
            device,
            &mut self.regions,
            if paired { 2 * regions } else { regions },
            "cluster list",
            regions_usage,
        );
        if late_capacity {
            grown(
                device,
                &mut self.late_regions,
                regions,
                "late cluster list",
                regions_usage,
            );
        }
        let commands = sets.end().max(1).next_power_of_two().max(self.commands);
        let statistics_words = if statistics {
            candidates.max(1).next_power_of_two() * CANDIDATE_STATISTICS_WORDS
        } else {
            0
        };
        let draws = std::mem::size_of::<CullStatistics>() as u64
            + u64::from(COMMAND_KINDS * commands) * std::mem::size_of::<DrawCommand>() as u64
            + u64::from(statistics_words) * 4;
        let usage = STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let reallocated = grown(device, &mut self.draws, draws, "view draws", usage);
        if reallocated || commands != self.commands {
            // The candidates' statistics follow the commands, so the reset
            // they start from is written again where they move.
            self.reset = crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("view draws reset"),
                    size: self.draws.size(),
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            );
            let mut reset = vec![0u32; (self.draws.size() / 4) as usize];
            let first = words::<CullStatistics>() as usize;
            let kinds = COMMAND_KINDS * commands * words::<DrawCommand>();
            for command in reset[first..first + kinds as usize]
                .chunks_exact_mut(words::<DrawCommand>() as usize)
            {
                command.copy_from_slice(bytemuck::cast_slice(&[DrawCommand::RESET]));
            }
            crate::counters::write_buffer(queue, &self.reset, 0, bytemuck::cast_slice(&reset));
            self.commands = commands;
        }
        self.candidates = candidates;
        self.candidate_statistics = statistics;
        self.late = late_run;
        self.paired = paired;
        let header_bytes = std::mem::size_of::<CullStatistics>() as u64;
        let command_bytes = std::mem::size_of::<DrawCommand>() as u64;
        let live_sets = u64::from(sets.end());
        let mut reset_bytes = header_bytes;
        if live_sets > 0 {
            let end_command = if paired {
                2 * u64::from(commands) + live_sets
            } else if late_run {
                u64::from(commands) + live_sets
            } else {
                live_sets
            };
            reset_bytes = header_bytes + end_command * command_bytes;
        }
        if statistics && candidates > 0 {
            reset_bytes = reset_bytes.max(
                header_bytes
                    + u64::from(COMMAND_KINDS * commands) * command_bytes
                    + u64::from(candidates) * u64::from(CANDIDATE_STATISTICS_WORDS) * 4,
            );
        }
        self.reset_bytes = reset_bytes.min(self.reset.size());
        // The paired regions follow the early ones, which a set's region
        // places alike: past the last, `region_end` draw instances on.
        self.paired_region = if paired { sets.region_end().max(1) } else { 0 };
        let workgroups = candidates.div_ceil(CULL_WORKGROUP);
        view.candidates = candidates;
        view.candidate_side = dispatch_side(workgroups)[0];
        view.candidate_statistics =
            words::<CullStatistics>() + COMMAND_KINDS * commands * words::<DrawCommand>();
        view.late_command = commands;
        view.queue_capacity = queue_capacity;
        view.paired_command = 2 * commands;
        view.paired_region = self.paired_region;
        crate::counters::write_buffer(queue, &self.uniform, 0, bytemuck::bytes_of(&view));
        let camera = view.flags & CULL_CAMERA != 0;
        self.camera = camera;
        self.drawn.clear();
        for (index, key, region) in sets.iter() {
            let material = scene.drawn_material(key.material);
            let shown = if camera {
                material.enabled(Some(view.visibility_mask))
                    && (mirror.is_none() || material.values.planar_reflector != mirror)
            } else {
                // A set of indexed casters alone is the CPU-built list's.
                material.casts_directional_shadow(view.visibility_mask) && sets.pulled(index)
            };
            if !shown {
                continue;
            }
            self.drawn.push(DrawnSet {
                index,
                region,
                mirrored: key.mirrored,
                variant: camera_variant(material, key.mirrored, key.deforms),
                material: key.material,
                positions: key.positions,
            });
        }
        let indexed = &mut self.indexed;
        if view.flags & CULL_INDEXED_CASTERS != 0 {
            indexed
                .get_or_insert_with(|| indexed::IndexedCascade::new(device))
                .prepare(device, queue, scene, &view);
        } else if let Some(indexed) = indexed {
            indexed.clear();
        }
    }

    /// Starts the frame's lists in `encoder`, before the cull writes them:
    /// zero counts and statistics, and every live command reset. An abandoned
    /// frame's encoder takes its reset with it, so the next frame starts
    /// from its own.
    pub fn encode_reset(&self, encoder: &mut wgpu::CommandEncoder) {
        for run in &self.scatter {
            run.reset(encoder)
        }
        encoder.copy_buffer_to_buffer(&self.reset, 0, &self.draws, 0, self.reset_bytes);
        encoder.clear_buffer(
            &self.lists,
            0,
            Some(std::mem::size_of::<CullListsHeader>() as u64),
        );
    }

    /// The early instance cull's workgroups along x and y.
    pub fn instance_workgroups(&self) -> [u32; 2] {
        dispatch_side(self.candidates.div_ceil(CULL_WORKGROUP))
    }

    /// Whether the frame dispatches GPU culling for this view.
    /// Cascades with no GPU-drawn sets skip culling while keeping any CPU
    /// indexed list and depth clear intact.
    pub fn culls(&self) -> bool {
        self.active_scatter().next().is_some()
            || (self.candidates > 0 && (self.camera || !self.drawn.is_empty()))
    }

    /// Whether the frame culls a late phase.
    pub fn late(&self) -> bool {
        self.late
    }

    /// What the cull binds of it: its cull, lists, dispatch, cluster lists
    /// and draws.
    pub fn buffers(&self) -> CullBuffers<'_> {
        CullBuffers {
            view: &self.uniform,
            lists: &self.lists,
            dispatch: &self.dispatch,
            regions: &self.regions,
            late_regions: &self.late_regions,
            draws: &self.draws,
        }
    }

    /// Its draws and where its candidates' statistics start, in bytes,
    /// with how many there are; none without them.
    pub fn statistics(&self) -> (&wgpu::Buffer, Option<(u64, u32)>) {
        let at = u64::from(
            words::<CullStatistics>() + COMMAND_KINDS * self.commands * words::<DrawCommand>(),
        ) * 4;
        (
            &self.draws,
            self.candidate_statistics.then_some((at, self.candidates)),
        )
    }

    /// The phases the frame culls: the early one, and the late one while
    /// it culls occlusion.
    fn phases(&self) -> &'static [Phase] {
        if self.late {
            &[Phase::Early, Phase::Late]
        } else {
            &[Phase::Early]
        }
    }

    /// The draws `draw` issues: its indexed list's, one per set it draws
    /// and phase it culls, and one more per opaque set where it pairs.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn draws(&self) -> usize {
        let indexed = self.indexed.as_ref().map_or(0, |indexed| indexed.draws());
        // The sets whose paired sections it draws indexed: the opaque ones
        // (`SET_PAIRS`).
        let paired = self
            .drawn
            .iter()
            .filter(|set| self.paired && set.variant.alpha == Alpha::Opaque)
            .count();
        indexed
            + self.drawn.len() * self.phases().len()
            + paired
            + self
                .active_scatter()
                .map(|r| r.levels as usize)
                .sum::<usize>()
                * self.phases().len()
    }

    /// Issues every phase's draws in `pass`, whose group 0 the caller
    /// bound, and returns how many it issued. Preserve the depth pass's
    /// order for equal-depth fragments: ordinary then scatter in each phase.
    pub fn draw(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        kind: GeometryPass,
    ) -> usize {
        self.issue(scene, pipelines, pass, kind, self.phases(), &|_| true)
    }

    /// Whether it holds a set whose material `drawn` holds for: one
    /// `draw_materials` would draw.
    pub fn holds_materials(&self, drawn: &dyn Fn(MaterialId) -> bool) -> bool {
        self.drawn.iter().any(|set| drawn(set.material))
            || self.active_scatter().any(|r| drawn(r.material))
    }

    /// Issues every phase's draws of the sets whose material `drawn`
    /// holds for, as `draw` issues them, and returns how many it issued.
    pub fn draw_materials(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        kind: GeometryPass,
        drawn: &dyn Fn(MaterialId) -> bool,
    ) -> usize {
        self.issue(scene, pipelines, pass, kind, self.phases(), drawn)
    }

    /// Issues `phase`'s draws alone in `pass`, as `draw` issues them: none
    /// for a late phase the frame does not cull.
    pub fn draw_phase(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        kind: GeometryPass,
        phase: Phase,
    ) -> usize {
        if phase == Phase::Late && !self.late {
            return 0;
        }
        self.issue(scene, pipelines, pass, kind, &[phase], &|_| true)
    }

    /// Its indexed list's draws whose material `drawn` holds for, where it
    /// has one and the early phase draws; then per phase in `phases`, per set
    /// whose material `drawn` holds for, in set order, one indirect draw of
    /// that phase's command, whose instances are the sections in the set's
    /// region of that phase's cluster list, with its pipeline and material
    /// and, in a pass whose casters pull from it, its positions slab's
    /// group 3; then, where the view pairs and the early phase draws, an
    /// opaque set's one indexed indirect draw of its paired command over
    /// `PAIRED_INDICES`, whose instances are the sections in its paired
    /// region, with its paired pipeline.
    fn issue(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        kind: GeometryPass,
        phases: &[Phase],
        drawn: &dyn Fn(MaterialId) -> bool,
    ) -> usize {
        let mut issued = 0;
        if phases.contains(&Phase::Early)
            && let Some(indexed) = &self.indexed
        {
            debug_assert_eq!(kind, GeometryPass::DirectionalShadow);
            issued += indexed.issue(scene, pipelines, pass, drawn);
        }
        for &phase in phases {
            issued += self.issue_sets(
                scene,
                pipelines,
                pass,
                kind,
                phase,
                self.drawn.iter().filter(|set| drawn(set.material)),
            );
            if !kind.outline() {
                let mut binder = Binder::new(pipelines, kind);
                let mut positions = None;
                for r in self.active_scatter() {
                    if drawn(r.material) {
                        issued += r.issue(scene, &mut binder, pass, phase, kind, &mut positions)
                    }
                }
            }
        }
        issued
    }

    /// Specialise camera lighting at a material boundary without changing
    /// the order of phases or sets. Equal depth leaves the last draw in
    /// charge of both the G-buffer and its illumination.
    pub fn draw_runs(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        receiver: MaterialId,
        mut select: impl FnMut(bool, &mut wgpu::RenderPass<'_>) -> GeometryPass,
    ) {
        let wet = |set: &DrawnSet| set.material == receiver;
        for &phase in self.phases() {
            for run in self.drawn.chunk_by(|a, b| wet(a) == wet(b)) {
                let kind = select(wet(&run[0]), pass);
                self.issue_sets(scene, pipelines, pass, kind, phase, run.iter());
            }
            for r in self.active_scatter() {
                let kind = select(r.material == receiver, pass);
                let mut positions = None;
                r.issue(
                    scene,
                    &mut Binder::new(pipelines, kind),
                    pass,
                    phase,
                    kind,
                    &mut positions,
                );
            }
        }
    }

    fn issue_sets<'a>(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        kind: GeometryPass,
        phase: Phase,
        sets: impl Iterator<Item = &'a DrawnSet>,
    ) -> usize {
        if self.drawn.is_empty() {
            return 0;
        }
        let mut issued = 0;
        pass.set_bind_group(1, &scene.scene_group, &[]);
        let paired = self.paired && phase == Phase::Early;
        debug_assert!(!paired || kind == GeometryPass::DirectionalShadow);
        if paired {
            pass.set_index_buffer(self.paired_indices.slice(..), wgpu::IndexFormat::Uint32);
        }
        let mut binder = Binder::new(pipelines, kind);
        let stride = std::mem::size_of::<DrawInstance>() as u64;
        let command = std::mem::size_of::<DrawCommand>() as u64;
        let first = std::mem::size_of::<CullStatistics>() as u64;
        let mut positions = None;
        for set in sets {
            let mut variant = set.variant;
            if kind.outline() {
                use crate::view::pipelines::Cull;
                variant.cull = Cull::of(Cull::Front, false, set.mirrored);
                pass.set_bind_group(3, &scene.outlines.groups[&set.material], &[]);
            }
            let bound = binder.bind(pass, scene, variant, set.material);
            if kind.binds_caster_positions(variant.alpha) && positions != Some(set.positions) {
                pass.set_bind_group(3, scene.geometry.positions_group(set.positions), &[]);
                positions = Some(set.positions);
            }
            let region = |at: u32| {
                u64::from(at + set.region.start) * stride..u64::from(at + set.region.end) * stride
            };
            let (regions, index) = match phase {
                Phase::Early => (&self.regions, set.index),
                Phase::Late => (&self.late_regions, self.commands + set.index),
            };
            // Not in a planning pass whose pipeline is still compiling.
            if bound {
                pass.set_vertex_buffer(DRAW_INSTANCE_SLOT, regions.slice(region(0)));
                pass.draw_indirect(&self.draws, first + u64::from(index) * command);
            }
            issued += 1;
            if paired && set.variant.alpha == Alpha::Opaque {
                let index = 2 * self.commands + set.index;
                if binder.bind_paired(pass, scene) {
                    pass.set_vertex_buffer(
                        DRAW_INSTANCE_SLOT,
                        self.regions.slice(region(self.paired_region)),
                    );
                    pass.draw_indexed_indirect(&self.draws, first + u64::from(index) * command);
                }
                issued += 1;
            }
        }
        issued
    }
}

/// What the cull stage binds of a GPU-built view.
#[derive(Clone, Copy)]
pub(crate) struct CullBuffers<'a> {
    pub view: &'a wgpu::Buffer,
    pub lists: &'a wgpu::Buffer,
    pub dispatch: &'a wgpu::Buffer,
    pub regions: &'a wgpu::Buffer,
    pub late_regions: &'a wgpu::Buffer,
    pub draws: &'a wgpu::Buffer,
}

/// The cull of the camera `view` at `size` pixels under the frame's `mask`:
/// its population, its clip volume with the near plane (unless `culling`,
/// the diagnostics layer, is off), its level of detail where it has pixels
/// and, with diagnostics, its candidates' statistics.
pub(crate) fn camera_cull(view: &ViewData, size: [u32; 2], mask: u32, culling: bool) -> CullView {
    let camera = Mat4::from_cols_array_2d(&view.uniform.view);
    let projection = Mat4::from_cols_array_2d(&view.uniform.projection);
    let (planes, plane_errors) = Frustum::planes(camera, projection, view.uniform.jitter);
    // As the CPU builder's `LodSelector`: none for a camera without pixels
    // or with transforms the bound cannot take.
    let lod = !size.contains(&0) && camera.is_finite() && projection.is_finite();
    let absolute = |m: Mat4| DMat4::from_cols_array(&m.as_dmat4().to_cols_array().map(f64::abs));
    let flags = CULL_CAMERA
        | CULL_NEAR
        | if culling { CULL_FRUSTUM } else { 0 }
        | if lod { CULL_LOD } else { 0 }
        | if cfg!(feature = "diagnostics") {
            CULL_CANDIDATE_STATISTICS
        } else {
            0
        };
    CullView {
        planes,
        plane_errors,
        lod_clip_from_world: (projection.as_dmat4() * camera.as_dmat4())
            .as_mat4()
            .to_cols_array_2d(),
        lod_magnitude: (absolute(projection) * absolute(camera))
            .as_mat4()
            .to_cols_array_2d(),
        // WebGPU texture dimensions fit in sixteen bits.
        output_size: view.uniform.output_size[0] as u32
            | (view.uniform.output_size[1] as u32) << 16,
        lod_size: size.map(|side| side as f32),
        visibility_mask: mask,
        flags,
        ..bytemuck::Zeroable::zeroed()
    }
}

/// The cull of the directional cascade `view` under the frame's `mask`:
/// its casters, against its clip volume without its near plane, since a
/// caster between the light and the cascade casts into it (Bevy pushes a
/// cascade frustum's near plane to infinity), at level 0, since shadows
/// keep the original geometry, its paired sections drawn indexed and its
/// indexed casters left to its CPU-built list.
pub(crate) fn cascade_cull(view: &ViewData, mask: u32) -> CullView {
    let (planes, plane_errors) = Frustum::planes(
        Mat4::from_cols_array_2d(&view.uniform.view),
        Mat4::from_cols_array_2d(&view.uniform.projection),
        view.uniform.jitter,
    );
    CullView {
        planes,
        plane_errors,
        visibility_mask: mask,
        flags: CULL_FRUSTUM | CULL_PAIRED | CULL_INDEXED_CASTERS,
        ..bytemuck::Zeroable::zeroed()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod read;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use read::{read_early, read_phases};
