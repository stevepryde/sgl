//! The stage's buffers as its shaders lay them out (`common.wgsl` and
//! `allocate.wgsl`, tied by the layout test), the constants it shares with
//! them, and the frame's ray budget.

pub(super) const MOST_EMITTERS: usize = 32;

/// Workgroups to a row of a two-dimensional dispatch (`DDGI_GROUP_ROW`).
pub(super) const GROUP_ROW: u32 = 32768;

/// A workgroup per probe of `count`, in rows of `GROUP_ROW`.
pub(super) fn dispatch(count: u32) -> [u32; 2] {
    [count.min(GROUP_ROW), count.div_ceil(GROUP_ROW)]
}

/// `DdgiVolume` in common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct VolumeUniform {
    pub origin: [f32; 3],
    pub max_distance: f32,
    pub spacing: [f32; 3],
    pub max_rays: u32,
    pub probes: [u32; 3],
    pub probe_count: u32,
    pub frustum: [[f32; 4]; 6],
    pub eye: [f32; 3],
    pub frame: u32,
    pub budget: u32,
    pub moving_count: u32,
    pub changed: u32,
    pub edit_frames: u32,
    pub scroll: [u32; 3],
    pub cascade: u32,
    pub scrolled: [i32; 3],
    pub geometry_frames: u32,
    pub settled: [u32; crate::DYNAMIC_GI_MAX_CASCADES],
    /// Unwrapped cell coordinates modulo 2^32, and the lattice's spacing key.
    pub sampling_origin: [u32; 4],
    pub edit_count: u32,
    pub padding_edit_count: u32,
    pub padding_edits: [u32; 2],
    pub emitter_info: [u32; 4],
    pub emitters: [[u32; 4]; MOST_EMITTERS],
}

/// `DdgiBounds` in common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BoundsUniform {
    pub min: [f32; 3],
    pub kind: u32,
    pub max: [f32; 3],
    pub sky_reach: f32,
}
/// The most moving instances' bounds a frame takes, the nearest the camera
/// (`DDGI_MOST_MOVING_BOUNDS`): the cap on the allocation's walk over them
/// (AR-12), generously above the moving instances a volume's cells hold in
/// a game's frame.
pub(super) const MOST_MOVING_BOUNDS: u32 = 256;

/// The allocation's buffer (`DdgiAllocation` in allocate.wgsl): the
/// trace's indirect dispatch and ray count, the blends' dispatch and the
/// count of probes that trace, the starting probes' words and rays, whether
/// the volume paused, the stride the frame's periods take, the rays the
/// turns and the shortened turns may take, whether it has settled, the
/// blended probes' requests under each stride and the starting probes'
/// bins, which end on the claims' four-word alignment; then, past this, each
/// block of `CLAIM_THREADS` probes' claims, and after them each block's
/// rays in the list (`allocation_bytes`). The trace, the blends and
/// the observation read the counts from it (`DDGI_ALLOCATION_RAYS`,
/// `DDGI_ALLOCATION_TRACED`).
#[repr(C)]
pub(super) struct Allocation {
    pub groups: [u32; 3],
    pub rays: u32,
    pub blend_groups: [u32; 3],
    pub traced: u32,
    pub ramp_bins: u32,
    pub ramp_room: u32,
    pub unblended: u32,
    pub unblended_rays: u32,
    pub paused: u32,
    pub stride: u32,
    pub turn_room: u32,
    pub spare: u32,
    pub settled: u32,
    pub demand: [u32; STRIDES as usize],
    pub bins: [u32; RAMP_BINS as usize],
}
#[cfg(test)]
pub(super) const ALLOCATION_RAYS: u64 = std::mem::offset_of!(Allocation, rays) as u64;
pub(super) const ALLOCATION_BLEND_GROUPS: u64 =
    std::mem::offset_of!(Allocation, blend_groups) as u64;
#[cfg(any(test, feature = "diagnostics"))]
pub(super) const ALLOCATION_TRACED: u64 = std::mem::offset_of!(Allocation, traced) as u64;
pub(super) const ALLOCATION_SETTLED: u64 = std::mem::offset_of!(Allocation, settled) as u64;
/// Probes to a block of the claim, each workgroup's (`DDGI_CLAIM_THREADS`).
pub(super) const CLAIM_THREADS: u32 = 256;

/// The allocation's buffer for `probes` probes: its counts, each block's
/// claims in each pool, and each block's rays in the list and probes that
/// trace them, four words each.
pub(super) fn allocation_bytes(probes: u64) -> u64 {
    std::mem::size_of::<Allocation>() as u64 + probes.div_ceil(u64::from(CLAIM_THREADS)) * 32
}

/// `DdgiConvergence` in common.wgsl: the frame's sums of the active probes'
/// variability and all probes' longest period, which the allocation and the
/// blends find and each frame clears, and the windows the settle pass
/// averages them over.
#[repr(C)]
pub(super) struct Convergence {
    pub variability: u32,
    pub probes: u32,
    pub longest: u32,
    pub average: f32,
    pub window_sum: f32,
    pub window_updates: f32,
    pub window_turns: f32,
    pub previous: f32,
    pub converged: u32,
}
pub(super) const CONVERGENCE_SUMS: u64 = std::mem::offset_of!(Convergence, average) as u64;
pub(super) const CONVERGENCE_BYTES: u64 = std::mem::size_of::<Convergence>() as u64;
/// The starting probes' bins of distance (`RAMP_BINS` in allocate.wgsl).
pub(super) const RAMP_BINS: u32 = 1024;
/// The lengthenings of every period the allocation weighs (`DDGI_STRIDES`).
pub(super) const STRIDES: u32 = 7;
/// The fixed directions that classify a probe, all of which it traces on
/// its second turn (`DDGI_FIXED_RAYS`).
pub(super) use crate::shading::dynamic_gi::FIXED_RAYS;
pub(super) const FIXED_CYCLE: u32 = FIXED_RAYS / crate::shading::dynamic_gi::FIXED_RAYS_PER_FRAME;
/// A probe traces its other rays in buckets of this many
/// (`DDGI_RAY_BUCKET_COUNT`).
const RAY_BUCKET_COUNT: u32 = 4;
// Every tier's most rays a probe traces a turn (`ray_stride`) hold the turn
// that traces all of a probe's fixed rays and at least a bucket of its
// others (`ddgi_turn_rays`); fewer would cut that turn's rays.
const _: () = {
    use crate::settings::DynamicGiQuality;
    let tiers = [
        DynamicGiQuality::Off,
        DynamicGiQuality::Low,
        DynamicGiQuality::High,
        DynamicGiQuality::Ultra,
    ];
    let mut tier = 0;
    while tier < tiers.len() {
        if let Some(rays) = tiers[tier].rays() {
            assert!(crate::shading::dynamic_gi::ray_stride(rays) >= FIXED_RAYS + RAY_BUCKET_COUNT);
        }
        tier += 1;
    }
};
/// The frame's most rays, fixed rays included, in probes at the tier's
/// most: 65,536 at Ultra, 32,768 at High, 16,384 at Low. Wicked's surfel GI traces at most
/// 100,000 a frame (4323a33c `SURFEL_RAY_BUDGET`) on hardware ray tracing;
/// on SGL3D's portable walk this many cost Hyperdrive's 3,179-probe course
/// about 3.4 ms a frame in motion on an Apple M5 (#196). A lattice this
/// size or smaller requests full-density seeds even in a stack. Larger
/// lattices start nearest first with at least 32 sphere rays per cell.
pub(super) const BUDGET_PROBES: u32 = 128;

/// The frame's most rays, fixed rays included, at the tier's `max_rays`,
/// which the scene's cascades share: a cascade's ray list and ray results
/// hold them (`volume::ray_texels`).
pub(super) fn budget(max_rays: u32) -> u32 {
    max_rays * BUDGET_PROBES
}

/// Cascade `cascade` of `count`'s own part of the frame's budget, which no
/// other cascade takes: half of it the finest's, half of what remains each
/// coarser one's, and the last's the same as the one before it, so they sum
/// to the budget and one cascade alone has all of it. A cascade also takes
/// what the coarser ones left of theirs (the stack's ledger, `LEDGER_BYTES`),
/// so the finest, about the camera, has the most and none waits on another.
pub(super) fn budget_part(max_rays: u32, cascade: usize, count: usize) -> u32 {
    budget(max_rays) >> (cascade + 1).min(count - 1)
}
/// The stack's ledger (`ledger` in allocate.wgsl): a word for each cascade,
/// the rays of its budget its allocation left, which the next finer
/// cascade's takes, and one past the coarsest that nothing writes and that
/// stays 0.
pub(super) const LEDGER_BYTES: u64 = 4 * (crate::DYNAMIC_GI_MAX_CASCADES as u64 + 1);
pub(super) const UNIFORM_SETTLED: u64 = std::mem::offset_of!(VolumeUniform, settled) as u64;

/// The layouts this module mirrors.
#[cfg(test)]
pub(super) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![
        mirror!(
            "dynamic_gi_trace",
            "DdgiVolume",
            VolumeUniform,
            [
                origin,
                max_distance,
                spacing,
                max_rays,
                probes,
                probe_count,
                frustum,
                eye,
                frame,
                budget,
                moving_count,
                changed,
                edit_frames,
                scroll,
                cascade,
                scrolled,
                geometry_frames,
                settled,
                sampling_origin,
                edit_count,
                padding_edit_count,
                padding_edits,
                emitter_info,
                emitters,
            ]
        ),
        mirror!(
            "dynamic_gi_allocate",
            "DdgiConvergence",
            Convergence,
            [
                variability,
                probes,
                longest,
                average,
                window_sum,
                window_updates,
                window_turns,
                previous,
                converged,
            ]
        ),
        mirror!(
            "dynamic_gi_allocate",
            "DdgiBounds",
            BoundsUniform,
            [min, kind, max, sky_reach]
        ),
        mirror!(
            "dynamic_gi_allocate",
            "DdgiAllocation",
            Allocation,
            [
                groups,
                rays,
                blend_groups,
                traced,
                ramp_bins,
                ramp_room,
                unblended,
                unblended_rays,
                paused,
                stride,
                turn_room,
                spare,
                settled,
                demand,
                bins,
            ]
        ),
    ]
}

/// The constants this module shares with the shaders.
#[cfg(test)]
pub(super) fn constants() -> Vec<crate::shading::layout_tests::Constant> {
    use crate::shading::layout_tests::Constant;
    vec![
        Constant::new(
            "dynamic_gi_trace",
            "DDGI_GROUP_ROW",
            naga::Literal::U32(GROUP_ROW),
        ),
        Constant::new(
            "dynamic_gi_trace",
            "DDGI_ALLOCATION_RAYS",
            naga::Literal::U32((ALLOCATION_RAYS / 4) as u32),
        ),
        Constant::new(
            "dynamic_gi_trace",
            "DDGI_ALLOCATION_TRACED",
            naga::Literal::U32((ALLOCATION_TRACED / 4) as u32),
        ),
        Constant::new(
            "dynamic_gi_allocate",
            "RAMP_BINS",
            naga::Literal::U32(RAMP_BINS),
        ),
        Constant::new(
            "dynamic_gi_allocate",
            "DDGI_STRIDES",
            naga::Literal::U32(STRIDES),
        ),
        Constant::new(
            "dynamic_gi_allocate",
            "DDGI_CLAIM_THREADS",
            naga::Literal::U32(CLAIM_THREADS),
        ),
        Constant::new(
            "dynamic_gi_allocate",
            "DDGI_MOST_MOVING_BOUNDS",
            naga::Literal::U32(MOST_MOVING_BOUNDS),
        ),
        // The fixture's packed cursor must place it past visibility warmup.
        Constant::new(
            "dynamic_gi_update",
            "DDGI_VISIBILITY_WARMUP",
            naga::Literal::U32(crate::shading::dynamic_gi::VISIBILITY_WARMUP),
        ),
        Constant::new(
            "dynamic_gi_allocate",
            "DDGI_FIXED_RAYS",
            naga::Literal::U32(FIXED_RAYS),
        ),
        Constant::new(
            "dynamic_gi_allocate",
            "DDGI_RAY_BUCKET_COUNT",
            naga::Literal::U32(RAY_BUCKET_COUNT),
        ),
    ]
}
