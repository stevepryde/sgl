//! The ray source: the scene's geometry and materials for shader ray queries,
//! through portable BVHs that need no hardware ray-tracing features. Each
//! texture, material and model owns ranges of the source buffer (its level
//! 0; its record; its mesh records, section tables, vertices and indices
//! (`model`); a deforming model's influences and morph targets), and each
//! deforming instance its
//! joint matrices, morph weights and deformed vertices
//! (`scene::deformation`), written when it is added or replaced and freed
//! for reuse when it is removed; the buffer grows when they do not fit.
//! Pulled raster passes read vertices from it too, so it is always current,
//! and shadow casters read a deforming instance's positions from it as a
//! vertex buffer. A second binding holds both BVH levels and ray entries.
//! Above the model BVHs, the instances' entries and the
//! instance BVHs built over them are `instances`'; the hardware path's
//! acceleration structures, built over the same geometry and entries where
//! the device traces rays in hardware, are `acceleration`'s.
use std::ops::Range;

use super::{RayData, SceneError};
use crate::asset::{CompressedFormat, Image};
use crate::shading::bind::group2::MAP_BINDINGS;
use crate::shading::map_uvs::{MapUv, MapUvs};
use crate::shading::material::MaterialUniform;
use crate::shading::packed_vertex::PackedVertex;
use storage::Storage;

pub(crate) mod acceleration;
mod bvh;
pub(crate) mod displaced;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod hardware_tests;
pub(crate) mod instances;
#[cfg(test)]
mod layout;
mod model;
mod storage;
#[cfg(test)]
pub(crate) use layout::constants;
pub(crate) use model::{PreparedRayModel, RayMesh, paired, prepare_model};
#[cfg(test)]
mod query;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use query::{Function, Query};
#[cfg(test)]
pub(crate) use query::{QUERY, SCENE_INTERSECT_ENTRY};

/// What a ray instance reads of its model.
#[derive(Clone, Copy)]
pub(crate) struct RayModel {
    /// The model's first mesh record.
    pub mesh_word: u32,
    /// Its BVH root node, zero when it has no triangles.
    pub bvh_root: u32,
    /// Reserved geometry-to-mesh table, zero without hardware or for a single mesh.
    pub geometry_table: u32,
}

/// A model's words in the two bindings: what rays read, its ranges and where each
/// mesh's vertices and indices lie.
pub(crate) struct RayModelWords {
    pub ray: RayModel,
    pub ranges: ModelRanges,
    pub meshes: Vec<RayMeshWords>,
}

/// Both placements move and are released together, including on rollback.
pub(crate) struct ModelRanges {
    geometry: Range<u32>,
    bvh: Range<u32>,
}

/// Where a mesh's packed vertices and its indices lie in the source, which a
/// BLAS reads: its first vertex record, at a multiple of `VERTEX_WORDS`, and
/// its first index, with their counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RayMeshWords {
    pub vertices: u32,
    pub vertex_count: u32,
    pub indices: u32,
    pub index_count: u32,
}

/// A packed vertex's words (`shading::packed_vertex`): the stride a BLAS
/// reads a model's positions at in whole strides, so each mesh's vertex
/// block, and the model's range, starts at a multiple of it
/// (`BlasTriangleGeometry::first_vertex` counts strides).
pub(crate) const VERTEX_WORDS: u32 = (std::mem::size_of::<PackedVertex>() / 4) as u32;

impl RayModel {
    /// Mesh `mesh`'s record, which pulled raster passes read.
    pub fn mesh_word(&self, mesh: usize) -> u32 {
        self.mesh_word + (mesh * model::MESH_WORDS) as u32
    }
}

/// The source's first words. Word 0 starts no record, so a zero image or BVH
/// root word means none.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SourceHeader {
    /// The enabled material visibility groups.
    visibility_mask: u32,
    /// The static and moving instance BVHs' roots (`instances`), zero when
    /// one bounds nothing.
    static_root: u32,
    moving_root: u32,
    padding: u32,
}

/// An image's record in the source. A bound image has zero levels and
/// stores the colour/data view indices in place of the chain offsets.
/// A software image is followed by its level 0 row by row
/// (RGBA8 or linear HDR texels, or BC7 blocks, which rays decode
/// texel by texel) and then by its mip chain below level 0 for each use it
/// serves: sRGB colour, filtered in linear light, and linear data, filtered
/// as stored (the architecture's Material mip chains), each level row by
/// row in the format of level 0, so a ray hit filters a texture by its
/// cone's footprint (scene_rays.wgsl, scene_sample_texture). A BC7 image's
/// stored levels serve both uses, as its texture's do.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ImageHeader {
    width: u32,
    height: u32,
    /// `IMAGE_RGBA8`, `IMAGE_BC7` or `IMAGE_HDR`. Unused for views.
    format: u32,
    /// The levels each of its chains holds, level 0 among them: 1 where it
    /// holds level 0 alone, or while its chains wait for the GPU
    /// (`ChainCopy`), zero for bound views.
    levels: u32,
    /// Where its chain for samples as sRGB colour, and as linear data,
    /// starts (its level 1), in words past the record's first: 0 where that
    /// use reads level 0 alone.
    color: u32,
    data: u32,
}

/// `ImageHeader::format` of RGBA8 texels.
const IMAGE_RGBA8: u32 = 0;
/// `ImageHeader::format` of BC7 blocks.
const IMAGE_BC7: u32 = 1;
/// Linear RGB stored as two half pairs.
const IMAGE_HDR: u32 = 2;
/// The most levels a chain holds, a full chain's of the content limit's
/// side (`SCENE_IMAGE_MOST_LEVELS`, which caps the walk to a level in
/// scene_rays.wgsl); a chain keeps its first levels to it.
const IMAGE_MOST_LEVELS: u32 = 32 - crate::content::load_budget::MAX_IMAGE_SIDE.leading_zeros();

/// Level `level`'s size of an image `size` texels at level 0: each side
/// halved, at least one texel.
fn level_size([width, height]: [u32; 2], level: u32) -> [u32; 2] {
    [(width >> level).max(1), (height >> level).max(1)]
}

/// The words level `level` of an image `size` texels at level 0 takes in
/// `format`: a word an RGBA8 texel, four a BC7 block, a level's edge blocks
/// whole, two words per HDR texel.
fn level_words(size: [u32; 2], format: u32, level: u32) -> usize {
    let [width, height] = level_size(size, level);
    if format == IMAGE_BC7 {
        width.div_ceil(4) as usize * height.div_ceil(4) as usize * 4
    } else if format == IMAGE_HDR {
        2 * width as usize * height as usize
    } else {
        width as usize * height as usize
    }
}

/// The levels of a full chain of an image `size` texels at level 0.
fn full_levels([width, height]: [u32; 2]) -> u32 {
    (32 - width.max(height).max(1).leading_zeros()).min(IMAGE_MOST_LEVELS)
}

/// The words a chain of `levels` levels takes below level 0.
fn chain_words(size: [u32; 2], format: u32, levels: u32) -> usize {
    (1..levels)
        .map(|level| level_words(size, format, level))
        .sum()
}

/// An image the source holds: its record's range, and the chains below its
/// level 0 that the GPU builds into its texture and `ChainCopy` copies in,
/// for an image whose texels the scene uploads as they are (`Image::Rgba8`,
/// `Image::Browser`).
pub(crate) struct RayImage {
    pub range: Range<u32>,
    /// Each use's waiting chain, `[colour, data]`, where it has one.
    pub waiting: [Option<ChainCopy>; 2],
}

/// A chain below level 0 that waits in the ray source for its texture's,
/// which the mip chain stage builds on the GPU (`stages::mip_chains`) and
/// then copies in (`SceneRays::copy_chain`): the image's record, where the
/// chain starts in it, its levels, and whether it is the colour chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChainCopy {
    pub image: u32,
    pub start: u32,
    pub levels: u32,
    pub color: bool,
}

/// A material's record in the source: its values (its maps' sampler states
/// among them), its textures, its binding flags (`MATERIAL_BINDING_*`:
/// whether every mesh drawing it has a vertex frame, whether it casts no
/// directional shadow) and each map binding's transform.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialRecord {
    material: MaterialUniform,
    textures: MaterialTextures,
    flags: u32,
    /// The map bindings past the record's sixteen
    /// (`shading::material::more_maps`), which only their samples read.
    more_maps: u32,
    map_uvs: [MapUv; MAP_BINDINGS.len()],
}

/// Each texture's image word, zero when absent. A hit reads the words
/// before `occlusion` with every material (`SCENE_TEXTURES`), and the
/// occlusion and specular maps' only where the record's bit says the map
/// is in effect.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialTextures {
    pub base: u32,
    pub metallic_roughness: u32,
    pub emission: u32,
    pub normal: u32,
    pub bump: u32,
    pub anisotropy: u32,
    pub clearcoat: u32,
    pub coat_roughness: u32,
    pub coat_normal: u32,
    pub iridescence: u32,
    pub iridescence_thickness: u32,
    pub sheen_color: u32,
    pub sheen_roughness: u32,
    pub diffuse_transmission: u32,
    pub diffuse_transmission_color: u32,
    /// The volume's thickness map, which a ray hit's transmitted lobe takes.
    pub thickness: u32,
    /// An occlusion map in its own image, and the specular and specular
    /// colour maps.
    pub occlusion: u32,
    pub specular: u32,
    pub specular_color: u32,
}

/// Words of `T`.
fn words<T>() -> usize {
    std::mem::size_of::<T>() / 4
}

pub(crate) struct SceneRays {
    ray_data: RayData,
    source: Storage,
    displacement_scratch: Option<Box<bvh::DisplacedBuild>>,
    /// Binding 2. Word zero locates the slot-indexed instance entries.
    instances: Option<Storage>,
    pub(super) visibility_mask: u32,
}

/// A chain's levels below the first, each's bytes as stored.
type StoredLevels<'a> = Vec<&'a [u8]>;

/// The levels below the first of filtered `levels`, if there are any.
fn below_first(levels: &Option<Vec<image::RgbaImage>>) -> Option<StoredLevels<'_>> {
    levels.as_ref().map(|levels| {
        levels[1..]
            .iter()
            .map(|level| level.as_raw().as_slice())
            .collect()
    })
}

impl SceneRays {
    /// A shared source holding only its header, with immutable ray capability.
    pub fn with_ray_data(device: &wgpu::Device, ray_data: RayData) -> Self {
        let limits = device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / 4;
        let mut usage = wgpu::BufferUsages::VERTEX;
        if ray_data == RayData::Enabled && acceleration::supported(device) {
            usage |= wgpu::BufferUsages::BLAS_INPUT;
        }
        Self {
            ray_data,
            displacement_scratch: None,
            source: Storage::new(
                device,
                "scene geometry and materials",
                words::<SourceHeader>() as u32,
                usage,
                limit,
            ),
            instances: (ray_data == RayData::Enabled).then(|| {
                Storage::new(
                    device,
                    "scene ray entries and portable BVHs",
                    1,
                    wgpu::BufferUsages::empty(),
                    // Leaf addresses carry the tag in bit 31.
                    limit.min(u64::from(bvh::LEAF_BIT)),
                )
            }),
            visibility_mask: 0,
        }
    }

    pub fn ray_data(&self) -> RayData {
        self.ray_data
    }

    /// The source buffer, which group 1 binds and the deform stage writes.
    pub fn source(&self) -> &wgpu::Buffer {
        &self.source.buffer
    }

    /// A disabled scene binds its existing source as the unused stand-in.
    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        self.instances
            .as_ref()
            .map_or(self.source(), |store| &store.buffer)
    }

    #[cfg(test)]
    pub(crate) fn limit_bvh_to_current_use(&mut self, limited: bool) {
        self.instances
            .as_mut()
            .unwrap()
            .limit_to_current_use(limited);
    }

    #[cfg(test)]
    pub(crate) fn cap_displaced_storage(&mut self, source_extra: u64, bvh_extra: u64) {
        self.source.cap_free_words(source_extra, VERTEX_WORDS);
        self.instances
            .as_mut()
            .unwrap()
            .cap_free_words(bvh_extra, bvh::NODE_WORDS as u32);
    }

    fn allocate_bvh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        len: usize,
    ) -> Result<Range<u32>, SceneError> {
        if len == 0 {
            return Ok(0..0);
        }
        self.instances.as_mut().expect("enabled ray data").allocate(
            device,
            queue,
            len,
            bvh::NODE_WORDS as u32,
        )
    }

    fn write_bvh(&self, queue: &wgpu::Queue, word: u32, values: &[u32]) {
        if let Some(store) = &self.instances {
            store.write(queue, word, values);
        }
    }

    /// `len` words, growing the source to hold them. Content already written
    /// keeps its words.
    pub fn allocate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        len: usize,
    ) -> Result<Range<u32>, SceneError> {
        self.allocate_aligned(device, queue, len, 1)
    }

    /// `allocate`, starting at a multiple of `align` words.
    pub fn allocate_aligned(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        len: usize,
        align: u32,
    ) -> Result<Range<u32>, SceneError> {
        self.source.allocate(device, queue, len, align)
    }

    /// End and live words across both bindings, including instance entries.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn words_in_use(&self) -> (u64, u64) {
        let (end, live) = self.source.words_in_use();
        let (extra, held) = self
            .instances
            .as_ref()
            .map_or((0, 0), Storage::words_in_use);
        (end + extra, live + held)
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn allocated_bytes(&self) -> u64 {
        self.source().size()
            + self
                .instances
                .as_ref()
                .map_or(0, |store| store.buffer.size())
    }

    /// Frees words for reuse.
    pub fn free(&mut self, range: Range<u32>) {
        self.source.free(range);
    }

    /// Writes `values` at `word`.
    pub fn write(&self, queue: &wgpu::Queue, word: u32, values: &[u32]) {
        self.source.write(queue, word, values);
    }

    /// One software image shared by every hit path. Mip zero and its
    /// chain are filled in the game encoder, after the producing pass.
    pub(super) fn add_hdr_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: [u32; 2],
    ) -> Result<(Range<u32>, u32), SceneError> {
        let [width, height] = size;
        let levels = full_levels(size);
        let first = words::<ImageHeader>();
        let color = first + level_words(size, IMAGE_HDR, 0);
        let header = ImageHeader {
            width,
            height,
            format: IMAGE_HDR,
            levels,
            color: color as u32,
            data: 0,
        };
        let range = self.allocate(device, queue, color + chain_words(size, IMAGE_HDR, levels))?;
        self.write(queue, range.start, bytemuck::cast_slice(&[header]));
        let texels = range.start + first as u32;
        Ok((range, texels))
    }

    pub(super) fn write_emission_map(&self, queue: &wgpu::Queue, word: u32, image: u32) {
        let offset = std::mem::offset_of!(MaterialRecord, textures.emission) / 4;
        self.write(queue, word + offset as u32, &[image]);
    }

    /// A pair of raster views. Neither level zero nor the generated mips
    /// need storage or copies in the source.
    pub fn add_bound_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        [width, height]: [u32; 2],
        slot: u32,
    ) -> Result<RayImage, SceneError> {
        let range = self.allocate(device, queue, words::<ImageHeader>())?;
        let header = ImageHeader {
            width,
            height,
            format: IMAGE_RGBA8,
            levels: 0,
            color: 2 * slot,
            data: 2 * slot + 1,
        };
        self.write(queue, range.start, bytemuck::cast_slice(&[header]));
        Ok(RayImage {
            range,
            waiting: [None; 2],
        })
    }

    /// An image's record, its level 0 and its chains for `uses`
    /// (`[colour, data]`, at least one), as `ImageHeader` lays them out; its
    /// word starts the range. Stored chains (prepared RGBA8 levels, a
    /// compressed image's) are written here, a decoded ETC2 or ASTC image's
    /// are filtered here from its decoded level 0, and a decoded RGBA8
    /// image's wait for its texture's (`RayImage::waiting`), which the GPU
    /// builds by the same rule.
    pub fn add_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &Image,
        uses: [bool; 2],
    ) -> Result<RayImage, SceneError> {
        if self.ray_data == RayData::Disabled {
            return Ok(RayImage {
                range: 0..0,
                waiting: [None; 2],
            });
        }
        let size = image.size();
        let filtered;
        // Level 0's texels, and each use's chain below it as stored: the
        // stored chains' levels, or none where the use has none.
        let (format, first, chains): (u32, &[u8], [Option<StoredLevels>; 2]) = match image {
            Image::Rgba8(image) => (IMAGE_RGBA8, image.as_raw().as_slice(), [None, None]),
            Image::Rgba8Mips(image) => {
                let chain = |srgb| {
                    Some(
                        image.levels(srgb)[1..]
                            .iter()
                            .map(|level| level.as_raw().as_slice())
                            .collect(),
                    )
                };
                (
                    IMAGE_RGBA8,
                    image.levels(false)[0].as_raw().as_slice(),
                    [chain(true), chain(false)],
                )
            }
            Image::Compressed(image) => match image.format {
                CompressedFormat::Bc7 => {
                    let chain: Vec<&[u8]> = image.levels[1..].iter().map(Vec::as_slice).collect();
                    (
                        IMAGE_BC7,
                        image.levels[0].as_slice(),
                        [Some(chain.clone()), Some(chain)],
                    )
                }
                CompressedFormat::Etc2Rgba8 | CompressedFormat::Astc4x4 => {
                    let decoded = image
                        .decoded_level_0
                        .as_ref()
                        .ok_or(SceneError::MissingDecodedImage)?;
                    let filter = |(used, srgb): (bool, bool)| {
                        used.then(|| crate::content::images::rgba8_levels(decoded, srgb))
                    };
                    filtered = [filter((uses[0], true)), filter((uses[1], false))];
                    (
                        IMAGE_RGBA8,
                        decoded.as_raw().as_slice(),
                        [below_first(&filtered[0]), below_first(&filtered[1])],
                    )
                }
            },
            #[cfg(target_arch = "wasm32")]
            Image::Browser(_) => {
                unreachable!(
                    "a browser image's texels are copied from its texture (`add_texture_image`)"
                )
            }
        };
        // A use the image does not serve keeps no chain; a BC7 image's one
        // chain serves both of its uses.
        let chains = [0, 1].map(|at| chains[at].clone().filter(|_| uses[at]));
        let decoded = matches!(image, Image::Rgba8(_));
        let levels = if decoded {
            full_levels(size)
        } else {
            chains
                .iter()
                .flatten()
                .map(|chain| chain.len() as u32 + 1)
                .max()
                .unwrap_or(1)
                .min(IMAGE_MOST_LEVELS)
        };
        let shared = format == IMAGE_BC7;
        let chain_len = chain_words(size, format, levels);
        let header_words = words::<ImageHeader>();
        let first_words = first.len() / 4;
        // Where each use's chain starts, past the record's first word.
        let mut at = (header_words + first_words) as u32;
        let mut starts = [0u32; 2];
        for use_at in 0..2 {
            let served = if decoded {
                uses[use_at]
            } else {
                chains[use_at].is_some()
            };
            if levels > 1 && served {
                if shared && use_at == 1 && starts[0] != 0 {
                    starts[1] = starts[0];
                } else {
                    starts[use_at] = at;
                    at += chain_len as u32;
                }
            }
        }
        let range = self.allocate(device, queue, at as usize)?;
        let header = ImageHeader {
            width: size[0],
            height: size[1],
            format,
            levels: if decoded { 1 } else { levels },
            color: if decoded { 0 } else { starts[0] },
            data: if decoded { 0 } else { starts[1] },
        };
        let mut record = Vec::with_capacity(at as usize);
        record.extend_from_slice(bytemuck::cast_slice(&[header]));
        let words_of = |bytes: &[u8], record: &mut Vec<u32>| {
            record.extend(
                bytes
                    .chunks_exact(4)
                    .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            );
        };
        words_of(first, &mut record);
        if !decoded {
            for (use_at, chain) in chains.iter().enumerate() {
                if let Some(chain) = chain
                    && starts[use_at] as usize == record.len()
                {
                    for level in chain.iter().take(levels as usize - 1) {
                        words_of(level, &mut record);
                    }
                }
            }
        }
        self.write(queue, range.start, &record);
        let waiting = [0, 1].map(|use_at| {
            (decoded && starts[use_at] != 0).then_some(ChainCopy {
                image: range.start,
                start: range.start + starts[use_at],
                levels,
                color: use_at == 0,
            })
        });
        Ok(RayImage { range, waiting })
    }

    /// A browser image's record, its level 0 copied on the GPU from
    /// `texture`'s first level, where the browser decoded it
    /// (`Image::Browser`), and room for its chains for `uses`, which wait
    /// for its textures' (`RayImage::waiting`); its word starts the range.
    /// `texture` is RGBA8 and can be copied from. The copy is submitted, so
    /// it lands after the browser's and before any frame that reads it.
    #[cfg(target_arch = "wasm32")]
    pub fn add_texture_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        uses: [bool; 2],
    ) -> Result<RayImage, SceneError> {
        if self.ray_data == RayData::Disabled {
            return Ok(RayImage {
                range: 0..0,
                waiting: [None; 2],
            });
        }
        let size = [texture.width(), texture.height()];
        let levels = full_levels(size);
        let chain_len = chain_words(size, IMAGE_RGBA8, levels) as u32;
        let mut at = (words::<ImageHeader>() + level_words(size, IMAGE_RGBA8, 0)) as u32;
        let mut starts = [0u32; 2];
        for (use_at, start) in starts.iter_mut().enumerate() {
            if levels > 1 && uses[use_at] {
                *start = at;
                at += chain_len;
            }
        }
        let header = ImageHeader {
            width: size[0],
            height: size[1],
            format: IMAGE_RGBA8,
            levels: 1,
            color: 0,
            data: 0,
        };
        let range = self.allocate(device, queue, at as usize)?;
        self.write(queue, range.start, bytemuck::cast_slice(&[header]));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("browser image ray texels"),
        });
        self.copy_level(
            device,
            &mut encoder,
            texture,
            0,
            range.start + words::<ImageHeader>() as u32,
        );
        queue.submit([encoder.finish()]);
        let waiting = [0, 1].map(|use_at| {
            (starts[use_at] != 0).then_some(ChainCopy {
                image: range.start,
                start: range.start + starts[use_at],
                levels,
                color: use_at == 0,
            })
        });
        Ok(RayImage { range, waiting })
    }

    /// Encodes the copy of `texture`'s level `level`, RGBA8, into the
    /// source at word `start`, row by row packed.
    fn copy_level(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        level: u32,
        start: u32,
    ) {
        let [width, height] = level_size([texture.width(), texture.height()], level);
        let start = u64::from(start) * 4;
        let row = width * 4;
        // A buffer copy's rows lie a multiple of 256 bytes apart; the
        // record's are packed. A level whose row is not such a multiple
        // lands in a buffer of padded rows first, each then copied into
        // place: one texture copy a row lands at the wrong offset on Metal
        // (wgpu 30) for some rows' offsets.
        let pitch = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let padded = (pitch != row).then(|| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("ray image level rows"),
                    size: u64::from(pitch) * u64::from(height),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: padded.as_ref().unwrap_or(self.source()),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: if padded.is_some() { 0 } else { start },
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        if let Some(padded) = padded {
            for y in 0..u64::from(height) {
                encoder.copy_buffer_to_buffer(
                    &padded,
                    y * u64::from(pitch),
                    self.source(),
                    start + y * u64::from(row),
                    u64::from(row),
                );
            }
        }
    }

    /// Copies the levels below the first of `texture`, whose chain the GPU
    /// has built (or whose encoder builds it before this), into the chain
    /// `chain` waits in, and names the chain in its image's header, so a ray
    /// samples it from the next submission on.
    pub fn copy_chain(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        chain: ChainCopy,
    ) {
        let size = [texture.width(), texture.height()];
        let levels = chain.levels.min(texture.mip_level_count());
        let mut at = chain.start;
        for level in 1..levels {
            self.copy_level(device, encoder, texture, level, at);
            at += level_words(size, IMAGE_RGBA8, level) as u32;
        }
        let header = |field: usize| chain.image + (field / 4) as u32;
        self.write(
            queue,
            header(std::mem::offset_of!(ImageHeader, levels)),
            &[levels],
        );
        let field = if chain.color {
            std::mem::offset_of!(ImageHeader, color)
        } else {
            std::mem::offset_of!(ImageHeader, data)
        };
        self.write(queue, header(field), &[chain.start - chain.image]);
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn image_uses_views(range: &Range<u32>) -> bool {
        range.len() == words::<ImageHeader>()
    }

    /// The source's bytes holding level 0 of the RGBA8 image record at
    /// `range`, `size` texels, after its header.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn image_texel_bytes(range: &Range<u32>, size: [u32; 2]) -> Range<u64> {
        let start = u64::from(range.start) * 4 + std::mem::size_of::<ImageHeader>() as u64;
        start..start + level_words(size, IMAGE_RGBA8, 0) as u64 * 4
    }

    /// A material's record with binding flags `flags`
    /// (`MATERIAL_BINDING_*`). Its word starts the range.
    pub fn add_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (values, flags): (&MaterialUniform, u32),
        textures: MaterialTextures,
        (more_maps, map_uvs): (u32, &MapUvs),
    ) -> Result<Range<u32>, SceneError> {
        let record = MaterialRecord {
            material: *values,
            textures,
            flags,
            more_maps,
            map_uvs: *map_uvs.rows(),
        };
        let range = self.allocate(device, queue, words::<MaterialRecord>())?;
        self.write(queue, range.start, bytemuck::cast_slice(&[record]));
        Ok(range)
    }

    /// Replaces the values of the material record at `word`.
    pub fn write_material(&self, queue: &wgpu::Queue, word: u32, values: &MaterialUniform) {
        let field = std::mem::offset_of!(MaterialRecord, material) / 4;
        self.write(queue, word + field as u32, bytemuck::cast_slice(&[*values]));
    }

    /// The binding flags (`MATERIAL_BINDING_*`) of the material record at
    /// `word`.
    pub fn write_flags(&self, queue: &wgpu::Queue, word: u32, flags: u32) {
        let field = std::mem::offset_of!(MaterialRecord, flags) / 4;
        self.write(queue, word + field as u32, &[flags]);
    }

    /// Place geometry and portable acceleration independently. Rebase each
    /// only after both ranges fit and name the mesh materials in order.
    pub fn place_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &mut PreparedRayModel,
        materials: &[u32],
    ) -> Result<RayModelWords, SceneError> {
        // Material edits can introduce gaps in any multi-mesh model. Reserve
        // the table after its prepared words, keeping all geometry aligned.
        let table = if materials.len() > 1
            && self
                .source()
                .usage()
                .contains(wgpu::BufferUsages::BLAS_INPUT)
        {
            materials.len()
        } else {
            0
        };
        let geometry = self
            .source
            .reserve(model.words().len() + table, VERTEX_WORDS)?;
        let bvh = match self.allocate_bvh(device, queue, model.bvh.len()) {
            Ok(range) => range,
            Err(error) => {
                self.free(geometry);
                return Err(error);
            }
        };
        let geometry = match self.source.grow(device, queue, geometry) {
            Ok(range) => range,
            Err(error) => {
                self.free_bvh(bvh);
                return Err(error);
            }
        };
        let ranges = ModelRanges { geometry, bvh };
        let (mut ray, meshes) = model.rebase(&ranges, materials);
        if table != 0 {
            ray.geometry_table = ranges.geometry.end - table as u32;
        }
        Ok(RayModelWords {
            ray,
            ranges,
            meshes,
        })
    }

    pub fn write_model(&self, queue: &wgpu::Queue, ranges: &ModelRanges, model: &PreparedRayModel) {
        self.write(queue, ranges.geometry.start, model.words());
        self.write_bvh(queue, ranges.bvh.start, &model.bvh);
    }

    pub fn free_model(&mut self, ranges: ModelRanges) {
        self.free(ranges.geometry);
        self.free_bvh(ranges.bvh);
    }

    fn free_bvh(&mut self, range: Range<u32>) {
        if let Some(store) = &mut self.instances {
            store.free(range);
        }
    }

    /// Reserves storage in the ray-instance buffer for a deforming instance's
    /// coherent ray-traced positions and shading frames (`vertices` vertices).
    /// Returns `None` if ray data is disabled or the device limit/memory is hit.
    pub(crate) fn allocate_snapshot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: u32,
    ) -> Option<Range<u32>> {
        let store = self.instances.as_mut()?;
        let words_per_vertex = crate::shading::deformation::DEFORMED_POSITION_WORDS
            + crate::shading::deformation::DEFORMED_NORMAL_WORDS;
        let len =
            usize::try_from(u64::from(vertices).checked_mul(u64::from(words_per_vertex))?).ok()?;
        if len == 0 {
            return Some(0..0);
        }
        store.allocate(device, queue, len, 4).ok()
    }

    /// Returns a deforming instance's ray-snapshot range to the ray-instance buffer.
    pub(crate) fn free_snapshot(&mut self, range: Range<u32>) {
        if let Some(store) = &mut self.instances
            && !range.is_empty()
        {
            store.free(range);
        }
    }

    /// Names the static and moving instance BVHs' roots in the header.
    pub fn set_instance_roots(&self, queue: &wgpu::Queue, roots: [u32; 2]) {
        crate::counters::write_buffer(
            queue,
            self.source(),
            std::mem::offset_of!(SourceHeader, static_root) as u64,
            bytemuck::cast_slice(&roots),
        );
    }

    /// Set the enabled material visibility groups before tracing this frame.
    pub fn set_visibility_mask(&mut self, queue: &wgpu::Queue, mask: u32) {
        if self.visibility_mask != mask {
            crate::counters::write_buffer(
                queue,
                self.source(),
                std::mem::offset_of!(SourceHeader, visibility_mask) as u64,
                bytemuck::bytes_of(&mask),
            );
            self.visibility_mask = mask;
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod portable_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod walk_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod normal_probe;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod secondary_normal_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod khronos_normal_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod instance_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod lod_receiver_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod cone_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod map_uv_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sampler_tests;
