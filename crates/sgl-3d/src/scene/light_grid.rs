//! The live light grid. RGB holds local irradiance / PI and alpha holds
//! sky occlusion, so an unwritten texel gives open sky and no local light.
use super::{Scene, SceneError, gi_edits::GiEdits, to_half};
use crate::content::light_grid::{LightCell, LightGrid};
use glam::{DVec3, I64Vec3, Vec3};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes of one texel: four halves.
const TEXEL_BYTES: u32 = 8;
/// The cells a scroll moves at once along its axis: a voxel world's chunk.
const STRIPE: u32 = 16;

fn texel([x, y, z]: [u32; 3]) -> wgpu::Origin3d {
    wgpu::Origin3d { x, y, z }
}

/// A 3D texture of `size` texels, every texel zero (the fallback) until
/// something writes it: wgpu zero-initialises a texture on its first use.
fn zeroed(
    device: &wgpu::Device,
    label: &str,
    [width, height, depth]: [u32; 3],
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: FORMAT,
        usage,
        view_formats: &[],
    })
}

/// The sampled grid also supports scroll copies.
fn texture(device: &wgpu::Device, cells: [u32; 3]) -> wgpu::Texture {
    let usage = wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST;
    zeroed(device, "light grid", cells, usage)
}

/// What a scroll along one axis moves cells through: a box of cells
/// `STRIPE` thick across that axis, and one of zeros, which clears the
/// cells that enter.
struct Stripe {
    staging: wgpu::Texture,
    zero: wgpu::Texture,
    /// Cells across the axis.
    thickness: u32,
}

impl Stripe {
    fn new(device: &wgpu::Device, cells: [u32; 3], axis: usize) -> Self {
        let mut size = cells;
        size[axis] = cells[axis].min(STRIPE);
        let copy = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        Self {
            staging: zeroed(device, "light grid scroll", size, copy),
            zero: zeroed(
                device,
                "light grid zeros",
                size,
                wgpu::TextureUsages::COPY_SRC,
            ),
            thickness: size[axis],
        }
    }
}

/// A box of light grid cells packed for
/// `Scene::write_light_cells`: validated and encoded as the grid's
/// texture holds them, without a device, on whichever thread the game
/// chooses, so a relight's packing stays off the thread that renders. The
/// write then only copies it to the queue.
#[derive(Clone)]
pub struct PreparedLightRegion {
    corner: Vec3,
    cells: [u32; 3],
    /// RGBA16F texels, x fastest, then y, then z.
    texels: Vec<u16>,
}

impl std::fmt::Debug for PreparedLightRegion {
    /// Its box and how many texels it holds, not the texels: a relight
    /// holds millions.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedLightRegion")
            .field("corner", &self.corner)
            .field("cells", &self.cells)
            .field("texels", &(self.texels.len() / 4))
            .finish()
    }
}

impl PreparedLightRegion {
    /// The box of `cells` cells along each axis whose first cell's least
    /// corner lies at `corner`, in the scene's render frame, holding
    /// `values`, one per cell, x fastest, then y, then z. Fails with
    /// `SceneError::InvalidLightRegion` for a corner that is not
    /// finite, no cell along an axis, a number of values other than the
    /// box's cells, or a value that is not a valid `LightCell`.
    pub fn new(corner: Vec3, cells: [u32; 3], values: &[LightCell]) -> Result<Self, SceneError> {
        let count = cells
            .iter()
            .try_fold(1usize, |count, &n| count.checked_mul(n as usize));
        if !corner.is_finite()
            || cells.contains(&0)
            || count != Some(values.len())
            || !values.iter().all(LightCell::valid)
        {
            return Err(SceneError::InvalidLightRegion);
        }
        let mut texels = Vec::with_capacity(values.len() * 4);
        for cell in values {
            let [r, g, b] = cell.irradiance;
            texels.extend([r, g, b, 1. - cell.sky_visibility].map(to_half));
        }
        Ok(Self {
            corner,
            cells,
            texels,
        })
    }
}

/// The installed grid: its placement, with its origin in the frame the
/// scene was created in, so a move of the render origin translates it
/// without rounding it again, its texture and, once it has scrolled along
/// an axis, that axis's stripe.
struct Placement {
    origin: DVec3,
    cell_size: Vec3,
    cells: [u32; 3],
    step: f32,
    texture: wgpu::Texture,
    stripes: [Option<Stripe>; 3],
}

/// How far, in steps, a position may lie from the lattice and still name a
/// place on it, beyond the rounding of its `f32` magnitude.
const TOLERANCE: f64 = 1e-3;

/// The whole steps of `step` from a lattice's `origin` to `at`, both in the
/// frame the scene was created in, where the game gave `at` as `given` in
/// its render frame; `None` where `at` lies off the lattice beyond its
/// tolerance.
fn steps(origin: DVec3, step: Vec3, at: DVec3, given: Vec3) -> Option<I64Vec3> {
    let step = step.as_dvec3();
    let steps = (at - origin) / step;
    let nearest = steps.round();
    let rounding = given.as_dvec3().abs() * f64::from(f32::EPSILON) / step;
    if nearest.abs().max_element() >= i64::MAX as f64 {
        return None;
    }
    let tolerance = rounding + TOLERANCE;
    (steps - nearest)
        .abs()
        .cmple(tolerance)
        .all()
        .then(|| nearest.as_i64vec3())
}

impl Placement {
    /// The whole cells from this grid's origin to `at`, a position in the
    /// frame the scene was created in that the game gave as `given` in its
    /// render frame, or `None` where `at` lies off the lattice beyond its
    /// tolerance.
    fn cells_to(&self, at: DVec3, given: Vec3) -> Option<I64Vec3> {
        steps(self.origin, self.cell_size, at, given)
    }
}

/// The scene's light grid: its placement and what lit group 0 binds.
pub(crate) struct GridTexture {
    placement: Option<Placement>,
    /// One zero texel, which group 0 binds while no grid is installed.
    stand_in: wgpu::TextureView,
    view: wgpu::TextureView,
}

impl GridTexture {
    pub fn new(device: &wgpu::Device) -> Self {
        let stand_in = texture(device, [1; 3]).create_view(&Default::default());
        Self {
            placement: None,
            view: stand_in.clone(),
            stand_in,
        }
    }

    /// The installed grid's texture, or the stand-in.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    fn set(&mut self, placement: Option<Placement>) {
        self.view = placement
            .as_ref()
            .map_or(self.stand_in.clone(), |placement| {
                placement.texture.create_view(&Default::default())
            });
        self.placement = placement;
    }
}

// Radiance changes can reach a half-cell past the sampled point along
// the receiver normal, plus the one-cell fade at an outer grid boundary.
fn record_box(edits: &mut GiEdits, min: Vec3, max: Vec3, cell_size: Vec3) {
    let margin = cell_size * 1.5;
    edits.record([min - margin, max + margin], false);
}

// For an aligned scroll, only the slabs outside the overlap change.
// Apply this once in each direction to cover both departing and entering
// cells. A replacement or a filter change invalidates the entire box.
fn record_grid(edits: &mut GiEdits, grid: LightGrid, retained: Option<LightGrid>) {
    let min = grid.origin;
    let max = min + Vec3::from_array(grid.cells.map(|n| n as f32)) * grid.cell_size;
    let Some(other) = retained else {
        record_box(edits, min, max, grid.cell_size);
        return;
    };
    let delta = other.origin - min;
    for axis in 0..3 {
        let mut low = min;
        let mut high = max;
        if delta[axis] > 0. {
            high[axis] = other.origin[axis].min(max[axis]);
        } else if delta[axis] < 0. {
            low[axis] = (max[axis] + delta[axis]).max(min[axis]);
        } else {
            continue;
        }
        record_box(edits, low, high, grid.cell_size);
    }
}

impl Scene {
    /// Installs a grid of open-sky cells or removes it with `None`.
    /// Moving by whole cells on the same lattice preserves overlap and clears
    /// entering cells. The scroll is submitted before subsequent queue writes.
    /// Changing only `step` keeps the data. A different size or off-lattice
    /// origin starts an empty grid. [`Scene::move_origin`] keeps all cells.
    ///
    /// Invalid parameters or exceeding the device's 3D texture limit leave
    /// the previous grid intact.
    pub fn set_light_grid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid: Option<LightGrid>,
    ) -> Result<(), SceneError> {
        let previous = self.light_grid();
        let Some(grid) = grid else {
            if let Some(old) = previous {
                record_grid(&mut self.gi_edits, old, None);
                self.light_grid.set(None);
                self.resources = super::next_generation();
            }
            return Ok(());
        };
        if !grid.valid() {
            return Err(SceneError::InvalidLightGrid);
        }
        let limit = device.limits().max_texture_dimension_3d;
        if grid.cells.iter().any(|&side| side > limit) {
            return Err(SceneError::DeviceLimit);
        }
        let origin = grid.origin.as_dvec3() + self.origin();
        let shift = self.light_grid.placement.as_ref().and_then(|current| {
            let lattice = current.cell_size == grid.cell_size && current.cells == grid.cells;
            lattice
                .then(|| current.cells_to(origin, grid.origin))
                .flatten()
        });
        if let (Some(current), Some(shift), Some(old)) =
            (&mut self.light_grid.placement, shift, previous)
        {
            let same_filter = current.step == grid.step;
            if shift == I64Vec3::ZERO && same_filter {
                return Ok(());
            }
            current.step = grid.step;
            if shift != I64Vec3::ZERO {
                scroll(device, queue, current, shift);
            }
            // Use the actual snapped placement, including render-origin translation.
            let new = self.light_grid().unwrap();
            record_grid(&mut self.gi_edits, old, same_filter.then_some(new));
            if shift != I64Vec3::ZERO {
                record_grid(&mut self.gi_edits, new, same_filter.then_some(old));
            }
            return Ok(());
        }
        if let Some(old) = previous {
            record_grid(&mut self.gi_edits, old, None);
        }
        record_grid(&mut self.gi_edits, grid, None);
        let placement = Placement {
            origin,
            cell_size: grid.cell_size,
            cells: grid.cells,
            step: grid.step,
            texture: texture(device, grid.cells),
            stripes: [None, None, None],
        };
        // Group 0 binds the new texture.
        self.light_grid.set(Some(placement));
        self.resources = super::next_generation();
        Ok(())
    }

    /// The installed light grid, in the scene's render frame.
    pub fn light_grid(&self) -> Option<LightGrid> {
        self.light_grid
            .placement
            .as_ref()
            .map(|placement| LightGrid {
                origin: (placement.origin - self.origin()).as_vec3(),
                cell_size: placement.cell_size,
                cells: placement.cells,
                step: placement.step,
            })
    }

    /// Uploads a prepared box in one texture write. Its corner must be on
    /// the current grid and its extent entirely inside, otherwise returns
    /// [`SceneError::LightRegionOutside`] without writing. The edit wakes
    /// nearby GI probes. Recapture stored specular probes as needed.
    pub fn write_light_cells(
        &mut self,
        queue: &wgpu::Queue,
        region: &PreparedLightRegion,
    ) -> Result<(), SceneError> {
        let placement = self
            .light_grid
            .placement
            .as_ref()
            .ok_or(SceneError::LightRegionOutside)?;
        let corner = region.corner.as_dvec3() + self.origin();
        let first = placement
            .cells_to(corner, region.corner)
            .ok_or(SceneError::LightRegionOutside)?;
        let inside = (0..3).all(|axis| {
            first[axis] >= 0
                && first[axis] <= i64::from(placement.cells[axis]) - i64::from(region.cells[axis])
        });
        if !inside {
            return Err(SceneError::LightRegionOutside);
        }
        let first = first.to_array().map(|cell| cell as u32);
        let [width, height, depth] = region.cells;
        crate::counters::write_texture(
            queue,
            wgpu::TexelCopyTextureInfo {
                texture: &placement.texture,
                mip_level: 0,
                origin: texel(first),
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&region.texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * TEXEL_BYTES),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
        );
        let extent = Vec3::from_array(region.cells.map(|n| n as f32)) * placement.cell_size;
        record_box(
            &mut self.gi_edits,
            region.corner,
            region.corner + extent,
            placement.cell_size,
        );
        Ok(())
    }
}

/// `placement` moved by `shift` whole cells, in place: along each axis
/// in turn, the cells that stay move to their new texels a stripe
/// at a time, through the axis's stripe, in the order that reads each
/// stripe before another overwrites it, and the cells that enter are
/// cleared from its stripe of zeros, in one command buffer submitted at
/// once, as Godot ed1daf0's SDFGI scrolls its cascades by a copy when its
/// camera crosses a cell
/// (servers/rendering/renderer_rd/shaders/environment/sdfgi_preprocess.glsl
/// `MODE_SCROLL` 174-183, servers/rendering/renderer_rd/environment/gi.cpp
/// 2121-2175). A cell at index i before the move is at i − shift after it.
/// A stripe, a chunk thick, replaces copying into a fresh texture, which
/// wgpu clears whole first (it clears a 3D texture by buffer copies), at
/// twice the copies of the cells that stay.
fn scroll(device: &wgpu::Device, queue: &wgpu::Queue, placement: &mut Placement, shift: I64Vec3) {
    let cells = placement.cells;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("light grid scroll"),
    });
    // A move of the grid's size or more along an axis leaves no cell:
    // one clear along that axis, and nothing to move along the others.
    let whole = (0..3).find(|&axis| shift[axis].unsigned_abs() >= u64::from(cells[axis]));
    let axes = whole.map_or(0..3, |axis| axis..axis + 1);
    for axis in axes {
        let by = shift[axis];
        if by == 0 {
            continue;
        }
        let entering = by.unsigned_abs().min(u64::from(cells[axis])) as u32;
        let kept = cells[axis] - entering;
        let stripe =
            placement.stripes[axis].get_or_insert_with(|| Stripe::new(device, cells, axis));
        let texture = &placement.texture;
        // A box of `depth` cells across the axis from `at` along it.
        let extent = |depth: u32| {
            let mut size = cells;
            size[axis] = depth;
            wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: size[2],
            }
        };
        let at_texel = |at: u32| {
            let mut cell = [0; 3];
            cell[axis] = at;
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: texel(cell),
                aspect: wgpu::TextureAspect::All,
            }
        };
        let mut moved = 0;
        while moved < kept {
            let depth = (kept - moved).min(stripe.thickness);
            // Moving down the axis, the lowest cells first; moving up
            // it, the highest.
            let to = if by > 0 {
                moved
            } else {
                cells[axis] - moved - depth
            };
            let from = if by > 0 { to + entering } else { to - entering };
            encoder.copy_texture_to_texture(
                at_texel(from),
                stripe.staging.as_image_copy(),
                extent(depth),
            );
            encoder.copy_texture_to_texture(
                stripe.staging.as_image_copy(),
                at_texel(to),
                extent(depth),
            );
            moved += depth;
        }
        let first = if by > 0 { kept } else { 0 };
        let mut cleared = 0;
        while cleared < entering {
            let depth = (entering - cleared).min(stripe.thickness);
            encoder.copy_texture_to_texture(
                stripe.zero.as_image_copy(),
                at_texel(first + cleared),
                extent(depth),
            );
            cleared += depth;
        }
    }
    queue.submit([encoder.finish()]);
    placement.origin += shift.as_dvec3() * placement.cell_size.as_dvec3();
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "light_grid_tests.rs"]
mod tests;
