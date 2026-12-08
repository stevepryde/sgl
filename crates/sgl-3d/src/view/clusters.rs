//! Clusters: which scene lights and decals can reach each part of a view,
//! as shading's accessor reads them (`shading/clusters.wgsl`). A camera's
//! are its screen's 32-pixel tiles, which the light culling stage fills on
//! the GPU from its depth (`stages::light_culling`); here the CPU lists the
//! tiles' candidates, every light and decal whose bounds reach the camera's
//! frustum, and sizes the tiles' lists for them. Probe captures and
//! world-space ray hits take one cluster holding culled lists, as Wicked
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
//! Culling by range and box is in `volumes`.
mod volumes;

use crate::content::decal::Decal;
use crate::content::identity::Identity;
use crate::content::light::Light;
use crate::scene::decals::Decals;
use crate::scene::lights::Lights;
use crate::shading::clusters::{
    CLUSTER_HEADER_WORDS, CLUSTER_MOST_ITEMS, CLUSTER_TILE_SIZE, CLUSTER_TILE_WORDS, CLUSTER_WORLD,
    ClusterGrid,
};
use glam::{Mat4, UVec3, Vec3};
pub(crate) use volumes::{BoxVolume, ViewVolume};

/// Marks a baked light's index in a (cluster, item) pair.
const BAKED: u32 = 1 << 31;
/// Marks a decal's index in a (cluster, item) pair.
const DECAL: u32 = 1 << 30;
const KIND: u32 = BAKED | DECAL;

/// The lights and decals a view may list: its lights that are on, when
/// `lights_enabled`, live ones first, then every decal; each light's or
/// decal's index marked with its kind.
fn clusterables(lights: &Lights, lights_enabled: bool, decals: &Decals, out: &mut Vec<u32>) {
    out.clear();
    if lights_enabled {
        for baked in [false, true] {
            out.extend(
                lights
                    .on()
                    .filter(|(_, light)| light.baked == baked)
                    .map(|(id, _)| id.index() as u32 | if baked { BAKED } else { 0 }),
            );
        }
    }
    out.extend(decals.iter().map(|(id, _)| id.index() as u32 | DECAL));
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

/// A camera's tiles as `Clusters::tiles` last laid them out, which the
/// light culling stage fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tiles {
    /// Tiles along x and y.
    pub tiles: [u32; 2],
    /// The candidates the tiles cull: none leaves every tile empty, and
    /// the stage then runs no pass.
    pub candidates: u32,
}

/// The camera's tiles for a render of `screen` pixels.
pub(crate) fn tile_count(screen: [u32; 2]) -> [u32; 2] {
    screen.map(|side| side.max(1).div_ceil(CLUSTER_TILE_SIZE))
}

/// The most cells of the dynamic GI probe rays' grid (`Clusters::grid`),
/// 16 × 8 × 16 over a box twice as wide as it is high, besides the one for a
/// hit outside it.
pub(crate) const VOLUME_GRID_CELLS: u64 = 2048;

/// One view's clusters on the GPU: its grid and its data, as clusters.wgsl's
/// `Clusters` holds them. The buffer grows as the lists do.
pub(crate) struct Clusters {
    label: &'static str,
    buffer: wgpu::Buffer,
    /// What the CPU writes: `GRID_WORDS` of the grid, then
    /// `Clusters::data` (`pack`), or a camera's candidates (`tiles`).
    words: Vec<u32>,
    /// `words` as the buffer holds them since the last write, which a
    /// write of the same words skips.
    uploaded: Vec<u32>,
    /// The scene's marked indices a list or grid takes, or a camera's
    /// candidates' (`clusterables`).
    objects: Vec<u32>,
    /// (cluster, item) pairs, in `objects`' order.
    pairs: Vec<(u32, u32)>,
    cursor: Vec<u32>,
    /// The camera's tiles, which the last `tiles` laid out; none after a
    /// list or a grid.
    tiles: Option<Tiles>,
}

impl Clusters {
    pub fn new(device: &wgpu::Device, label: &'static str) -> Self {
        Self {
            label,
            buffer: clusters_buffer(device, label, GRID_BYTES + 16),
            words: Vec::new(),
            uploaded: Vec::new(),
            objects: Vec::new(),
            pairs: Vec::new(),
            cursor: Vec::new(),
            tiles: None,
        }
    }

    /// The buffer group 0 binds, which `tiles`, `list` and `grid` may
    /// replace.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// The camera's tiles the last `tiles` laid out.
    pub fn tile_layout(&self) -> Option<Tiles> {
        self.tiles
    }

    /// Lists as the camera's candidates the scene's lights, when
    /// `lights_enabled`, and its decals whose bounds reach the clip volume
    /// of `view` and the unjittered, unclipped `projection`, live lights,
    /// then baked lights, then decals, at most `CLUSTER_MOST_ITEMS`; lays
    /// out the tiles of a render of `screen` pixels, with room for each
    /// tile's two lists of the candidates whose bounds reach it on screen,
    /// and uploads the candidates. The light culling stage fills the tiles
    /// (`stages::light_culling`); without candidates the clusters list
    /// nothing, and it has none to fill.
    #[allow(clippy::too_many_arguments)]
    pub fn tiles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &Lights,
        lights_enabled: bool,
        decals: &Decals,
        view: Mat4,
        projection: Mat4,
        screen: [u32; 2],
    ) {
        let tiles = tile_count(screen);
        let frame = volumes::CameraFrame::new(view, projection, screen, tiles);
        clusterables(lights, lights_enabled, decals, &mut self.objects);
        self.words.clear();
        self.words.resize(GRID_WORDS + CLUSTER_HEADER_WORDS, 0);
        let mut counts = [0u32; 3];
        // The tiles' items, both lists, at most: each candidate in both of
        // every tile its bounds reach on screen.
        let mut room = 0u64;
        for &object in &self.objects {
            if self.words.len() - GRID_WORDS - CLUSTER_HEADER_WORDS == CLUSTER_MOST_ITEMS {
                break;
            }
            let index = (object & !KIND) as usize;
            let reach = if object & DECAL == 0 {
                frame.light_tiles(lights.slots.at(index).unwrap())
            } else {
                frame.decal_tiles(decals.slots.at(index).unwrap())
            };
            let Some(reach) = reach else {
                continue;
            };
            room += 2 * u64::from(reach);
            counts[match object & KIND {
                0 => 0,
                BAKED => 1,
                _ => 2,
            }] += 1;
            self.words.push(object & !KIND);
        }
        let candidates = counts.iter().sum::<u32>();
        let data = &mut self.words[GRID_WORDS..];
        data[0] = CLUSTER_HEADER_WORDS as u32;
        data[1..4].copy_from_slice(&counts);
        let (grid, total) = if candidates == 0 {
            (ClusterGrid::LIST, self.words.len() as u64)
        } else {
            let headers = u64::from(tiles[0] * tiles[1]) * CLUSTER_TILE_WORDS as u64;
            (
                ClusterGrid::tiles(tiles),
                self.words.len() as u64 + headers + room,
            )
        };
        self.tiles = Some(Tiles { tiles, candidates }).filter(|_| candidates > 0);
        self.upload(device, queue, grid, total);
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
        clusterables(lights, lights_enabled, decals, &mut self.objects);
        self.pairs.clear();
        for &object in &self.objects {
            let index = (object & !KIND) as usize;
            let keep = if object & DECAL == 0 {
                keep_light(lights.slots.at(index).unwrap())
            } else {
                keep_decal(decals.slots.at(index).unwrap())
            };
            if keep {
                self.pairs.push((0, object));
            }
        }
        pack(1, &self.pairs, &mut self.cursor, &mut self.words);
        self.tiles = None;
        self.upload(device, queue, ClusterGrid::LIST, self.words.len() as u64);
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
        clusterables(lights, lights_enabled, decals, &mut self.objects);
        self.pairs.clear();
        for &object in &self.objects {
            let index = (object & !KIND) as usize;
            let reach = if object & DECAL == 0 {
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
            self.pairs.push((cells, object));
            let (low, high) = world.span(&reach.bounds());
            for z in low.z..=high.z {
                for y in low.y..=high.y {
                    for x in low.x..=high.x {
                        let cell = UVec3::new(x, y, z);
                        if reaches(&world.cell(cell)) {
                            self.pairs.push((world.index(cell), object));
                        }
                    }
                }
            }
        }
        pack(
            cells as usize + 1,
            &self.pairs,
            &mut self.cursor,
            &mut self.words,
        );
        self.tiles = None;
        self.upload(device, queue, world.uniform(), self.words.len() as u64);
    }

    /// Puts `grid` before the words the CPU wrote and uploads them in one
    /// write, unless the buffer already holds them, growing the buffer to
    /// hold at least `total` words, the CPU's and what the GPU writes after
    /// them.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid: ClusterGrid,
        total: u64,
    ) {
        self.words[..GRID_WORDS].copy_from_slice(bytemuck::cast_slice(bytemuck::bytes_of(&grid)));
        let bytes = 4 * total;
        if bytes > self.buffer.size() {
            let limits = device.limits();
            let limit = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            // Lists beyond the device's binding are cut short, losing the
            // farthest clusters' last items, and a camera's tiles past its
            // room take its candidates; a scene that fills one is far past
            // any lighting budget.
            let size = bytes.next_power_of_two().min(limit & !3);
            self.buffer = clusters_buffer(device, self.label, size);
            self.uploaded.clear();
        }
        self.words.truncate((self.buffer.size() / 4) as usize);
        if self.words == self.uploaded {
            return;
        }
        crate::counters::write_buffer(queue, &self.buffer, 0, bytemuck::cast_slice(&self.words));
        self.uploaded.clone_from(&self.words);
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
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    // Tests read the GPU's tiles back.
    #[cfg(test)]
    let usage = usage | wgpu::BufferUsages::COPY_SRC;
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        },
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
