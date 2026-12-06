//! The ray source: the scene's geometry and materials for shader ray queries,
//! through portable BVHs that need no hardware ray-tracing features. Each
//! texture, material and model owns ranges of the source buffer (its level
//! 0; its record; its mesh records, section tables, vertices, indices and
//! BVH (`model`); a deforming
//! model's influences and morph targets), and each deforming instance its
//! joint matrices, morph weights and deformed vertices
//! (`scene::deformation`), written when it is added or replaced and freed
//! for reuse when it is removed; the buffer grows when they do not fit.
//! Pulled raster passes read vertices from it too, so it is always current,
//! and shadow casters read a deforming instance's positions from it as a
//! vertex buffer. Above the model BVHs, the instances' entries and the
//! instance BVHs built over them are `instances`'; the hardware path's
//! acceleration structures, built over the same geometry and entries where
//! the device traces rays in hardware, are `acceleration`'s.
use std::ops::Range;

use super::ranges::Ranges;
use super::{RayData, SceneError};
use crate::asset::{CompressedFormat, Image};
use crate::shading::bind::group2::MAP_BINDINGS;
use crate::shading::map_uvs::{MapUv, MapUvs};
use crate::shading::material::MaterialUniform;
use crate::shading::packed_vertex::PackedVertex;

pub(crate) mod acceleration;
mod bvh;
mod charts;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod hardware_tests;
pub(crate) mod instances;
#[cfg(test)]
mod layout;
mod model;
#[cfg(test)]
pub(crate) use layout::{constants, mirrors};
pub(crate) use model::{PreparedRayModel, RayMesh, prepare_model};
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
}

/// A model's words in the source: what rays read, its range, and where each
/// mesh's vertices and indices lie.
pub(crate) struct RayModelWords {
    pub ray: RayModel,
    pub range: Range<u32>,
    pub meshes: Vec<RayMeshWords>,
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

/// An image's record in the source, followed by its level 0 row by row:
/// RGBA8 texels, or a BC7 image's blocks as stored, which rays decode texel
/// by texel.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ImageHeader {
    width: u32,
    height: u32,
    /// `IMAGE_RGBA8` or `IMAGE_BC7`.
    format: u32,
}

/// `ImageHeader::format` of RGBA8 texels.
const IMAGE_RGBA8: u32 = 0;
/// `ImageHeader::format` of BC7 blocks.
const IMAGE_BC7: u32 = 1;

/// A material's record in the source: its values (its maps' sampler states
/// among them), its textures, its binding flags (`MATERIAL_BINDING_*`:
/// whether lightmap charts light it, whether a mesh drawing it lacks a
/// vertex frame, whether it casts no directional shadow) and each map
/// binding's transform.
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
    source: wgpu::Buffer,
    words: Ranges,
    /// The largest source the device binds, in words.
    word_limit: u64,
    visibility_mask: u32,
}

impl SceneRays {
    /// A shared source holding only its header, with immutable ray capability.
    pub fn with_ray_data(device: &wgpu::Device, ray_data: RayData) -> Self {
        let limits = device.limits();
        let header = words::<SourceHeader>();
        Self {
            ray_data,
            source: source_buffer(device, header as u64, ray_data),
            words: Ranges::new(header as u32),
            word_limit: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
                / 4,
            visibility_mask: 0,
        }
    }

    pub fn ray_data(&self) -> RayData {
        self.ray_data
    }

    /// The source buffer, which group 1 binds and the deform stage writes.
    pub fn source(&self) -> &wgpu::Buffer {
        &self.source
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
        let len = u32::try_from(len).map_err(|_| SceneError::DeviceLimit)?;
        let range = self
            .words
            .allocate_aligned(len, align)
            .ok_or(SceneError::DeviceLimit)?;
        let needed = u64::from(self.words.end());
        if needed > self.word_limit {
            self.words.free(range);
            return Err(SceneError::DeviceLimit);
        }
        let capacity = self.source.size() / 4;
        if needed > capacity {
            crate::counters::ray_source_growth();
            let grown = source_buffer(
                device,
                needed.max(capacity * 2).min(self.word_limit),
                self.ray_data,
            );
            // Through the queue, never a frame's encoder: an abandoned frame
            // loses no content.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grow scene ray source"),
            });
            encoder.copy_buffer_to_buffer(&self.source, 0, &grown, 0, self.source.size());
            queue.submit([encoder.finish()]);
            self.source = grown;
        }
        Ok(range)
    }

    /// The words up to the last one content holds, and the words content
    /// holds.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn words_in_use(&self) -> (u64, u64) {
        let end = u64::from(self.words.end());
        (end, end - self.words.free_units())
    }

    /// Frees words for reuse.
    pub fn free(&mut self, range: Range<u32>) {
        self.words.free(range);
    }

    /// Writes `values` at `word`.
    pub fn write(&self, queue: &wgpu::Queue, word: u32, values: &[u32]) {
        if !values.is_empty() {
            crate::counters::write_buffer(
                queue,
                &self.source,
                u64::from(word) * 4,
                bytemuck::cast_slice(values),
            );
        }
    }

    /// An image's record and level 0, as stored; its word starts the range.
    pub fn add_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &Image,
    ) -> Result<Range<u32>, SceneError> {
        if self.ray_data == RayData::Disabled {
            return Ok(0..0);
        }
        let [width, height] = image.size();
        let texels;
        let (format, bytes) = match image {
            Image::Rgba8(image) => (IMAGE_RGBA8, image.as_raw().as_slice()),
            Image::Rgba8Mips(image) => (IMAGE_RGBA8, image.levels(false)[0].as_raw().as_slice()),
            Image::Compressed(image) => match image.format {
                CompressedFormat::Bc7 => (IMAGE_BC7, image.levels[0].as_slice()),
                CompressedFormat::Etc2Rgba8 | CompressedFormat::Astc4x4 => {
                    texels = image
                        .decoded_level_0
                        .as_ref()
                        .ok_or(SceneError::MissingDecodedImage)?;
                    (IMAGE_RGBA8, texels.as_raw().as_slice())
                }
            },
            #[cfg(target_arch = "wasm32")]
            Image::Browser(_) => {
                unreachable!(
                    "a browser image's level 0 is copied from its texture (`add_texture_image`)"
                )
            }
        };
        let header = ImageHeader {
            width,
            height,
            format,
        };
        let range = self.allocate(device, queue, words::<ImageHeader>() + bytes.len() / 4)?;
        let mut record = Vec::with_capacity(range.len());
        record.extend_from_slice(bytemuck::cast_slice(&[header]));
        record.extend(
            bytes
                .chunks_exact(4)
                .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
        );
        self.write(queue, range.start, &record);
        Ok(range)
    }

    /// A browser image's record, its level 0 copied on the GPU from
    /// `texture`'s first level, where the browser decoded it
    /// (`Image::Browser`); its word starts the range. `texture` is RGBA8
    /// and can be copied from. The copy is submitted, so it lands after the
    /// browser's and before any frame that reads it.
    #[cfg(target_arch = "wasm32")]
    pub fn add_texture_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Result<Range<u32>, SceneError> {
        if self.ray_data == RayData::Disabled {
            return Ok(0..0);
        }
        let (width, height) = (texture.width(), texture.height());
        let header = ImageHeader {
            width,
            height,
            format: IMAGE_RGBA8,
        };
        let texels = width as usize * height as usize;
        let range = self.allocate(device, queue, words::<ImageHeader>() + texels)?;
        self.write(queue, range.start, bytemuck::cast_slice(&[header]));
        let start = u64::from(range.start) * 4 + std::mem::size_of::<ImageHeader>() as u64;
        let row = width * 4;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("browser image ray texels"),
        });
        let mut copy = |origin_y: u32, rows: u32| {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: origin_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.source,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: start + u64::from(origin_y) * u64::from(row),
                        bytes_per_row: (rows > 1).then_some(row),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width,
                    height: rows,
                    depth_or_array_layers: 1,
                },
            );
        };
        // A buffer copy's rows lie 256 bytes apart; the record's are packed,
        // so a row whose bytes are not a multiple of 256 is copied alone.
        if row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 0 {
            copy(0, height);
        } else {
            for y in 0..height {
                copy(y, 1);
            }
        }
        queue.submit([encoder.finish()]);
        Ok(range)
    }

    /// The source's bytes holding the texels of the image record at
    /// `range`, after its header.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn image_texel_bytes(range: &Range<u32>) -> Range<u64> {
        u64::from(range.start) * 4 + std::mem::size_of::<ImageHeader>() as u64
            ..u64::from(range.end) * 4
    }

    /// A material's record with binding flags `flags`
    /// (`MATERIAL_BINDING_*`), which lightmap charts do not light; its word
    /// starts the range.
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

    /// Places prepared `model`: allocates its range at a multiple of
    /// `VERTEX_WORDS`, so its vertex blocks keep theirs, names each mesh's
    /// material record (`materials`, in mesh order) and adds the range's
    /// start to every word that addresses the source, so its words are
    /// ready to write at the range's start.
    pub fn place_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &mut PreparedRayModel,
        materials: &[u32],
    ) -> Result<RayModelWords, SceneError> {
        let align = VERTEX_WORDS.max(bvh::NODE_WORDS as u32);
        let range = self.allocate_aligned(device, queue, model.len(), align)?;
        let (ray, meshes) = model.rebase(range.start, materials);
        Ok(RayModelWords { ray, range, meshes })
    }

    /// Names the static and moving instance BVHs' roots in the header.
    pub fn set_instance_roots(&self, queue: &wgpu::Queue, roots: [u32; 2]) {
        crate::counters::write_buffer(
            queue,
            &self.source,
            std::mem::offset_of!(SourceHeader, static_root) as u64,
            bytemuck::cast_slice(&roots),
        );
    }

    /// Set the enabled material visibility groups before tracing this frame.
    pub fn set_visibility_mask(&mut self, queue: &wgpu::Queue, mask: u32) {
        if self.visibility_mask != mask {
            crate::counters::write_buffer(
                queue,
                &self.source,
                std::mem::offset_of!(SourceHeader, visibility_mask) as u64,
                bytemuck::bytes_of(&mask),
            );
            self.visibility_mask = mask;
        }
    }
}

/// A source of `words`. Where the device traces rays in hardware, BLASes
/// read their positions and indices from it (`BLAS_INPUT`).
fn source_buffer(device: &wgpu::Device, words: u64, ray_data: RayData) -> wgpu::Buffer {
    let blas_input = if ray_data == RayData::Enabled && acceleration::supported(device) {
        wgpu::BufferUsages::BLAS_INPUT
    } else {
        wgpu::BufferUsages::empty()
    };
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("scene ray source geometry and materials"),
            size: words * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | blas_input,
            mapped_at_creation: false,
        },
    )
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
mod map_uv_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sampler_tests;
