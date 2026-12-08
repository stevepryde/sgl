//! Clusters: which scene lights and decals can reach each part of a view,
//! as shading's accessor reads them (`shading/clusters.wgsl`). The main
//! camera's are Bevy's clustered forward grid, assigned on the CPU every
//! frame, with decals as Bevy assigns its clustered decals. Probe captures
//! and world-space ray hits take one cluster holding culled lists, as Wicked
//! Engine's ray hits loop over the frame's culled lights
//! (`rtreflectionCS.hlsl`). Dynamic GI probe rays' hits take a world-space
//! grid of cubic cells over the cascades' box (`Clusters::grid`), as
//! Godot's SDFGI bins the lights its probes' rays take into a world-space
//! grid about its cascades (`sdfgi_preprocess.glsl`'s light process; practice
//! only), each cell listing the lights whose range reaches it and the
//! decals whose box overlaps it, and one more cell after them listing every
//! one that reaches the box, for a hit outside it. Every list holds its live
//! lights before its baked ones, so a receiver with baked lighting stops
//! after the live ones, and its decals after both.
//!
//! The grid's configuration ports Bevy 9d12036's `ClusterConfig::FixedZ`
//! (`crates/bevy_light/src/cluster/mod.rs`), MIT OR Apache-2.0
//! (`src/LICENSE-bevy.txt`); the assignment, a port of Bevy's clustered
//! forward assignment, is in `assign`, and culling by range in `volumes`.
mod assign;
mod volumes;

use crate::content::decal::Decal;
use crate::content::identity::Identity;
use crate::content::light::Light;
use crate::scene::decals::Decals;
use crate::scene::lights::Lights;
use crate::shading::clusters::{
    CLUSTER_HEADER_WORDS, CLUSTER_MOST_ITEMS, CLUSTER_WORLD, ClusterGrid,
};
use assign::{Clusterable, Scratch};
use glam::{Mat4, UVec2, UVec3, Vec3};
pub(crate) use volumes::{BoxVolume, ViewVolume};

/// Bevy's `ClusterConfig::FixedZ`: at most `total` clusters, `z_slices` of
/// them in depth and the rest square on the screen, the first slice
/// reaching `first_slice_depth` metres.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterConfig {
    pub total: u32,
    pub z_slices: u32,
    pub first_slice_depth: f32,
}

/// The camera's grid: Bevy's 4096 clusters and first slice, with twice its
/// 24 depth slices. Measured on Hyperdrive's tunnel route, the lights whose
/// range reaches a pixel set most of its cost; twice the slices took 2% off
/// opaque lighting there at no CPU cost, and four times the clusters 5% for
/// about a sixth more CPU time per frame.
pub(crate) const CAMERA_CLUSTERS: ClusterConfig = ClusterConfig {
    total: 4096,
    z_slices: 48,
    first_slice_depth: 5.,
};

impl ClusterConfig {
    /// `ClusterConfig::dimensions_for_screen_size`.
    fn dimensions_for_screen_size(&self, screen_size: UVec2) -> UVec3 {
        let aspect_ratio = screen_size.x as f32 / screen_size.y as f32;
        let z_slices = self.z_slices.min(self.total);
        let per_layer = self.total as f32 / z_slices as f32;
        let y = (per_layer / aspect_ratio).sqrt();
        let mut x = (y * aspect_ratio) as u32;
        let mut y = y as u32;
        if x == 0 {
            x = 1;
            y = per_layer as u32;
        }
        if y == 0 {
            x = per_layer as u32;
            y = 1;
        }
        UVec3::new(x, y, z_slices)
    }
}

/// Marks a baked light's index in a (cluster, item) pair.
const BAKED: u32 = 1 << 31;
/// Marks a decal's index in a (cluster, item) pair.
const DECAL: u32 = 1 << 30;
const KIND: u32 = BAKED | DECAL;

/// The lights and decals a view may list: its lights that are on, when
/// `lights_enabled`, live ones first, then every decal; each light's or
/// decal's index marked with its kind.
fn clusterables(
    lights: &Lights,
    lights_enabled: bool,
    decals: &Decals,
    out: &mut Vec<Clusterable>,
) {
    out.clear();
    if lights_enabled {
        for baked in [false, true] {
            out.extend(
                lights
                    .on()
                    .filter(|(_, light)| light.baked == baked)
                    .map(|(id, light)| {
                        let kind = if baked { BAKED } else { 0 };
                        Clusterable::light(id.index() as u32 | kind, light)
                    }),
            );
        }
    }
    out.extend(
        decals
            .iter()
            .map(|(id, decal)| Clusterable::decal(id.index() as u32 | DECAL, decal)),
    );
}

/// The words of the grid at the front of a view's clusters buffer.
const GRID_WORDS: usize = std::mem::size_of::<ClusterGrid>() / 4;

/// Writes clusters.wgsl's `Clusters` for `cluster_count` clusters from
/// (cluster, item) `pairs`, which hold every live light's pair before any
/// baked light's (marked `BAKED`), and those before any decal's (marked
/// `DECAL`): `GRID_WORDS` for the grid, which `Clusters::upload` fills, then
/// `Clusters::data`, each cluster's header (its first item in `data`, then
/// its live lights', baked lights' and decals' counts), then the clusters'
/// items, live lights then baked lights then decals, at most
/// `CLUSTER_MOST_ITEMS` a cluster: its first pairs. A stable counting sort;
/// `cursor` is its scratch.
fn pack(cluster_count: usize, pairs: &[(u32, u32)], cursor: &mut Vec<u32>, words: &mut Vec<u32>) {
    words.clear();
    words.resize(GRID_WORDS + cluster_count * CLUSTER_HEADER_WORDS, 0);
    let data = &mut words[GRID_WORDS..];
    for &(cluster, item) in pairs {
        let header = &mut data[cluster as usize * CLUSTER_HEADER_WORDS..][..CLUSTER_HEADER_WORDS];
        if (header[1] + header[2] + header[3]) as usize == CLUSTER_MOST_ITEMS {
            continue;
        }
        let count = match item & KIND {
            0 => 1,
            BAKED => 2,
            _ => 3,
        };
        header[count] += 1;
    }
    cursor.clear();
    let mut offset = data.len() as u32;
    for cluster in data.chunks_exact_mut(CLUSTER_HEADER_WORDS) {
        cluster[0] = offset;
        cursor.push(offset);
        offset += cluster[1] + cluster[2] + cluster[3];
    }
    words.resize(GRID_WORDS + offset as usize, 0);
    let data = &mut words[GRID_WORDS..];
    for &(cluster, item) in pairs {
        let header = &data[cluster as usize * CLUSTER_HEADER_WORDS..][..CLUSTER_HEADER_WORDS];
        let end = header[0] + header[1] + header[2] + header[3];
        let at = &mut cursor[cluster as usize];
        if *at == end {
            continue;
        }
        data[*at as usize] = item & !KIND;
        *at += 1;
    }
}

/// The most cells of the dynamic GI probe rays' grid (`Clusters::grid`),
/// 16 × 8 × 16 over a box twice as wide as it is high, besides the one for a
/// hit outside it.
pub(crate) const VOLUME_GRID_CELLS: u64 = 2048;

/// One view's clusters on the GPU: its grid and its data, as clusters.wgsl's
/// `Clusters` holds them, uploaded together. The buffer grows as the lists
/// do.
pub(crate) struct Clusters {
    label: &'static str,
    buffer: wgpu::Buffer,
    /// `GRID_WORDS` of the grid, then `Clusters::data` (`pack`).
    words: Vec<u32>,
    scratch: Scratch,
}

impl Clusters {
    pub fn new(device: &wgpu::Device, label: &'static str) -> Self {
        Self {
            label,
            buffer: clusters_buffer(device, label, GRID_BYTES + 16),
            words: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    /// The buffer group 0 binds, which `cluster` and `list` may replace.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Assigns the scene's lights, when `lights_enabled`, and its decals to
    /// the clusters of the camera `view` and unjittered `projection` at
    /// `screen` pixels, with `config`, and uploads them.
    #[allow(clippy::too_many_arguments)]
    pub fn cluster(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &Lights,
        lights_enabled: bool,
        decals: &Decals,
        view: Mat4,
        projection: Mat4,
        screen: [u32; 2],
        config: ClusterConfig,
    ) {
        clusterables(lights, lights_enabled, decals, &mut self.scratch.objects);
        let grid = assign::assign(
            view,
            projection,
            UVec2::from_array(screen).max(UVec2::ONE),
            config,
            &mut self.scratch,
        );
        let [x, y, z] = grid.dimensions;
        let scratch = &mut self.scratch;
        pack(
            (x * y * z) as usize,
            &scratch.pairs,
            &mut scratch.cursor,
            &mut self.words,
        );
        self.upload(device, queue, grid);
    }

    /// One cluster listing the scene's lights, when `lights_enabled`, that
    /// `keep_light` keeps and its decals that `keep_decal` keeps, and
    /// uploads it.
    #[allow(clippy::too_many_arguments)]
    pub fn list(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &Lights,
        lights_enabled: bool,
        keep_light: impl Fn(&Light) -> bool,
        decals: &Decals,
        keep_decal: impl Fn(&Decal) -> bool,
    ) {
        let scratch = &mut self.scratch;
        clusterables(lights, lights_enabled, decals, &mut scratch.objects);
        scratch.pairs.clear();
        for object in &scratch.objects {
            let index = (object.index & !KIND) as usize;
            let keep = if object.index & DECAL == 0 {
                keep_light(lights.slots.at(index).unwrap())
            } else {
                keep_decal(decals.slots.at(index).unwrap())
            };
            if keep {
                scratch.pairs.push((0, object.index));
            }
        }
        pack(1, &scratch.pairs, &mut scratch.cursor, &mut self.words);
        self.upload(device, queue, ClusterGrid::LIST);
    }

    /// A world-space grid of cubic cells over `extent` (`WorldGrid`),
    /// listing in each cell the scene's lights, when `lights_enabled`, whose
    /// range reaches it and its decals whose box overlaps it, and in one
    /// more cell after them every one that reaches the cells' box, which a
    /// point outside it takes; and uploads it.
    #[allow(clippy::too_many_arguments)]
    pub fn grid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &Lights,
        lights_enabled: bool,
        decals: &Decals,
        extent: &BoxVolume,
    ) {
        let world = WorldGrid::over(extent);
        let cells = world.cells();
        let scratch = &mut self.scratch;
        clusterables(lights, lights_enabled, decals, &mut scratch.objects);
        scratch.pairs.clear();
        for object in &scratch.objects {
            let index = (object.index & !KIND) as usize;
            let reach = if object.index & DECAL == 0 {
                Reach::Light(lights.slots.at(index).unwrap())
            } else {
                Reach::Decal(decals.slots.at(index).unwrap())
            };
            let reaches = |cell: &BoxVolume| match reach {
                Reach::Light(light) => cell.reaches(light),
                Reach::Decal(decal) => cell.overlaps_decal(decal),
            };
            if !reaches(&world.bounds()) {
                continue;
            }
            scratch.pairs.push((cells, object.index));
            let (low, high) = world.span(&reach.bounds());
            for z in low.z..=high.z {
                for y in low.y..=high.y {
                    for x in low.x..=high.x {
                        let cell = UVec3::new(x, y, z);
                        if reaches(&world.cell(cell)) {
                            scratch.pairs.push((world.index(cell), object.index));
                        }
                    }
                }
            }
        }
        pack(
            cells as usize + 1,
            &scratch.pairs,
            &mut scratch.cursor,
            &mut self.words,
        );
        self.upload(device, queue, world.uniform());
    }

    /// Uploads the grid and the data `pack` left in `words` in one write.
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: ClusterGrid) {
        let bytes = 4 * self.words.len() as u64;
        if bytes > self.buffer.size() {
            let limits = device.limits();
            let limit = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            // Lists beyond the device's binding are cut short, losing the
            // farthest clusters' last items; a scene that fills one is far
            // past any lighting budget.
            let size = bytes.next_power_of_two().min(limit & !3);
            self.buffer = clusters_buffer(device, self.label, size);
        }
        self.words.truncate((self.buffer.size() / 4) as usize);
        self.words[..GRID_WORDS].copy_from_slice(bytemuck::cast_slice(bytemuck::bytes_of(&grid)));
        crate::counters::write_buffer(queue, &self.buffer, 0, bytemuck::cast_slice(&self.words));
    }

    /// `Clusters::data` as the last upload wrote it.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn data(&self) -> &[u32] {
        &self.words[GRID_WORDS..]
    }
}

const GRID_BYTES: u64 = std::mem::size_of::<ClusterGrid>() as u64;

/// A light's range or a decal's box, as `Clusters::grid` places it.
#[derive(Clone, Copy)]
enum Reach<'a> {
    Light(&'a Light),
    Decal(&'a Decal),
}

impl Reach<'_> {
    /// The box about it.
    fn bounds(self) -> BoxVolume {
        match self {
            Self::Light(light) => BoxVolume {
                min: light.position - light.range,
                max: light.position + light.range,
            },
            Self::Decal(decal) => BoxVolume::about_decal(decal),
        }
    }
}

/// A world-space grid of cubic cells over a box, at most `VOLUME_GRID_CELLS`
/// of them: from `origin`, `dimensions` cells of side `side` along each
/// axis, which cover the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WorldGrid {
    pub origin: Vec3,
    pub side: f32,
    pub dimensions: UVec3,
}

impl WorldGrid {
    /// The grid of the least side whose cells over `extent` number at most
    /// `VOLUME_GRID_CELLS`, its cells as near to cubes of equal volume as
    /// whole cells along each axis allow.
    pub fn over(extent: &BoxVolume) -> Self {
        let size = (extent.max - extent.min).max(Vec3::ZERO);
        let count = |side: f32| (size / side).ceil().max(Vec3::ONE).as_uvec3();
        let cells = |side: f32| {
            let [x, y, z] = count(side).to_array().map(u64::from);
            x * y * z
        };
        // Bisect the side between one under which a cell along the longest
        // axis alone passes the most, and the longest, one cell. Each step
        // halves the interval; 32 resolve it to f32's precision.
        let longest = size.max_element().max(f32::MIN_POSITIVE);
        let (mut low, mut high) = (longest / VOLUME_GRID_CELLS as f32 / 2., longest);
        for _ in 0..32 {
            let middle = 0.5 * (low + high);
            if cells(middle) <= VOLUME_GRID_CELLS {
                high = middle;
            } else {
                low = middle;
            }
        }
        Self {
            origin: extent.min,
            side: high,
            dimensions: count(high),
        }
    }

    /// Its cells, which `pack` follows with one for a point outside them.
    pub fn cells(&self) -> u32 {
        self.dimensions.element_product()
    }

    /// The box its cells cover.
    pub fn bounds(&self) -> BoxVolume {
        BoxVolume {
            min: self.origin,
            max: self.origin + self.dimensions.as_vec3() * self.side,
        }
    }

    /// Cell `cell`'s box, grown by a thousandth of its side, so a point the
    /// shader's rounding places in it at its face is within it here.
    pub fn cell(&self, cell: UVec3) -> BoxVolume {
        let min = self.origin + cell.as_vec3() * self.side;
        BoxVolume {
            min,
            max: min + self.side,
        }
        .grown(self.side * 1e-3)
    }

    /// The first and last cells on each axis that `reach` overlaps, within
    /// the grid.
    pub fn span(&self, reach: &BoxVolume) -> (UVec3, UVec3) {
        let last = self.dimensions - 1;
        let at = |point: Vec3| {
            ((point - self.origin) / self.side)
                .floor()
                .max(Vec3::ZERO)
                .as_uvec3()
                .min(last)
        };
        (at(reach.min), at(reach.max))
    }

    /// Cell `cell`'s index, x fastest (clusters.wgsl's cluster_index).
    pub fn index(&self, cell: UVec3) -> u32 {
        (cell.z * self.dimensions.y + cell.y) * self.dimensions.x + cell.x
    }

    /// The grid as clusters.wgsl's lookup takes it: the cells' origin and
    /// one over their side in its factors.
    pub fn uniform(&self) -> ClusterGrid {
        ClusterGrid {
            dimensions: self.dimensions.to_array(),
            kind: CLUSTER_WORLD,
            factors: [self.origin.x, self.origin.y, self.origin.z, 1. / self.side],
        }
    }
}

fn clusters_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
