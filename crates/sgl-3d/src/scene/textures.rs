//! Material textures: each image materials were added with, as the sampled
//! textures raster binds and as a view pair or levels in the ray source.
//! Materials share a texture while any material uses it. A
//! decoded image's mip chain is built on the GPU by the mip chain stage
//! (`stages::mip_chains`), which takes the textures waiting here
//! (`Chains`) and copies levels only for software-sampled images.
//! Prepared and block-compressed chains are uploaded as stored.
use super::SceneError;
use super::rays::{ChainCopy, SceneRays};
use crate::asset::{CompressedFormat, CompressedImage, Image};
use crate::shading::bind::ray_maps;
use std::ops::Range;
use std::sync::OnceLock;

/// Tests and `diagnostics::read_map_async` read an RGBA8 texture's levels
/// back.
#[cfg(any(test, feature = "diagnostics"))]
const READBACK: wgpu::TextureUsages = wgpu::TextureUsages::COPY_SRC;
#[cfg(not(any(test, feature = "diagnostics")))]
const READBACK: wgpu::TextureUsages = wgpu::TextureUsages::empty();

/// An RGBA8 texture of `levels` levels with `first`, its first level,
/// written, sampled as sRGB colour or as linear data.
fn rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    first: &image::RgbaImage,
    (levels, usage): (u32, wgpu::TextureUsages),
    srgb: bool,
) -> wgpu::Texture {
    let texture = empty_rgba8_texture(
        device,
        [first.width(), first.height()],
        (levels, usage),
        srgb,
    );
    write_level(queue, &texture, 0, first);
    texture
}

/// An RGBA8 texture of `size` and `levels` levels, none written.
fn empty_rgba8_texture(
    device: &wgpu::Device,
    [width, height]: [u32; 2],
    (levels, usage): (u32, wgpu::TextureUsages),
    srgb: bool,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("retained material map"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | READBACK
            | usage,
        view_formats: &[],
    })
}

fn write_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    texels: &image::RgbaImage,
) {
    crate::counters::write_texture(
        queue,
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        texels.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texels.width() * 4),
            rows_per_image: Some(texels.height()),
        },
        wgpu::Extent3d {
            width: texels.width(),
            height: texels.height(),
            depth_or_array_layers: 1,
        },
    );
}

/// A decoded image as a texture of one level, for a map nothing samples
/// below its first: the environment's panorama and the white fallback.
pub(crate) fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &image::RgbaImage,
    srgb: bool,
) -> wgpu::TextureView {
    rgba8_texture(
        device,
        queue,
        image,
        (1, wgpu::TextureUsages::empty()),
        srgb,
    )
    .create_view(&Default::default())
}

/// Uploads already filtered levels without cloning or filtering them.
fn upload_rgba8_levels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    levels: &[image::RgbaImage],
    srgb: bool,
) -> wgpu::TextureView {
    let usage = wgpu::TextureUsages::empty();
    let texture = rgba8_texture(
        device,
        queue,
        &levels[0],
        (levels.len() as u32, usage),
        srgb,
    );
    for (level, mip) in (1..).zip(&levels[1..]) {
        write_level(queue, &texture, level, mip);
    }
    texture.create_view(&Default::default())
}

/// The decoded images' textures whose levels below the first are not built
/// yet (the architecture's Material mip chains). The mip chain stage takes
/// them before anything draws a material.
#[derive(Default)]
pub(crate) struct Chains {
    waiting: Vec<wgpu::Texture>,
    /// Waiting textures whose levels below the first a ray image's chain
    /// copies once built (`SceneRays::copy_chain`).
    copies: Vec<(wgpu::Texture, ChainCopy)>,
}

impl Chains {
    /// Raster-only sprites and detail normals share mip generation,
    /// without a ray descriptor or software copy.
    pub(super) fn raster_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &Image,
        srgb: bool,
    ) -> wgpu::TextureView {
        match image {
            Image::Rgba8(image) => self.upload(device, queue, image, srgb, None),
            Image::Rgba8Mips(mips) => upload_rgba8_levels(device, queue, mips.levels(srgb), srgb),
            Image::Compressed(image) => upload_compressed(device, queue, image, [srgb, !srgb])
                [usize::from(!srgb)]
            .take()
            .unwrap(),
            #[cfg(target_arch = "wasm32")]
            Image::Browser(image) => self.upload_browser(device, queue, image, srgb),
        }
    }
    /// A decoded image as a texture with every level down to one texel,
    /// its first written and the rest waiting for the mip chain stage,
    /// which draws each into the texture and then copies them into `ray`,
    /// the ray image's chain of this use, if it has one.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &image::RgbaImage,
        srgb: bool,
        ray: Option<ChainCopy>,
    ) -> wgpu::TextureView {
        let levels = 32 - image.width().max(image.height()).leading_zeros();
        if levels == 1 {
            return upload(device, queue, image, srgb);
        }
        let usage = match ray {
            Some(_) => wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            None => wgpu::TextureUsages::RENDER_ATTACHMENT,
        };
        let texture = rgba8_texture(device, queue, image, (levels, usage), srgb);
        let view = texture.create_view(&Default::default());
        if let Some(ray) = ray {
            self.copies.push((texture.clone(), ray));
        }
        self.waiting.push(texture);
        view
    }

    /// A browser's image as [`Chains::upload`] uploads decoded texels: the
    /// browser copies it into the first level on the GPU, as decoded, its
    /// alpha not premultiplied (WebGPU's `copyExternalImageToTexture`, as
    /// three.js r187's `WebGPUTextureUtils` uploads an image bitmap). The
    /// texture can be copied from (`COPY_SRC`) for the ray source.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn upload_browser(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &crate::asset::BrowserImage,
        srgb: bool,
    ) -> wgpu::TextureView {
        let [width, height] = image.size();
        let levels = 32 - width.max(height).leading_zeros();
        // The copy draws into its destination, which needs RENDER_ATTACHMENT
        // even with one level.
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let texture = empty_rgba8_texture(device, [width, height], (levels, usage), srgb);
        crate::counters::copy_external_image(
            queue,
            &wgpu::CopyExternalImageSourceInfo {
                source: wgpu::ExternalImageSource::ImageBitmap(image.bitmap.clone()),
                origin: wgpu::Origin2d::ZERO,
                flip_y: false,
            },
            wgpu::CopyExternalImageDestInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
                color_space: wgpu::PredefinedColorSpace::Srgb,
                premultiplied_alpha: false,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&Default::default());
        if levels > 1 {
            self.waiting.push(texture);
        }
        view
    }

    /// Names the ray image chain `ray` as the one the waiting texture behind
    /// `view` copies its levels into once built.
    #[cfg(target_arch = "wasm32")]
    fn copy_into(&mut self, view: &wgpu::TextureView, ray: Option<ChainCopy>) {
        if let Some(ray) = ray
            && let Some(texture) = self
                .waiting
                .iter()
                .find(|texture| *texture == view.texture())
        {
            self.copies.push((texture.clone(), ray));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    /// `texture` no longer waits: what sampled it is gone (a material's
    /// texture freed, a sprite image removed, the materials of a failed
    /// `add_materials`), so neither its chain's passes nor its memory are
    /// spent on it.
    pub fn forget(&mut self, texture: &wgpu::Texture) {
        self.waiting.retain(|waiting| waiting != texture);
        self.copies.retain(|(waiting, _)| waiting != texture);
    }

    /// The textures waiting, which the caller builds, and the ray image
    /// chains to copy from them after: none wait after.
    pub fn take(&mut self) -> (Vec<wgpu::Texture>, Vec<(wgpu::Texture, ChainCopy)>) {
        (
            std::mem::take(&mut self.waiting),
            std::mem::take(&mut self.copies),
        )
    }
}

/// A block-compressed map with its stored levels, as one texture viewed as
/// sRGB colour and as linear data where `color` and `data` ask. A texture
/// sampled one way has that way's format, as Bevy creates it; one sampled
/// both ways is linear with an sRGB view, as Godot b130438 shares an sRGB
/// view of one texture (`servers/rendering/renderer_rd/storage_rd/
/// texture_storage.cpp`: `shareable_formats`, `rd_texture_srgb`; MIT,
/// src/LICENSE-godot.txt), which needs `DownlevelFlags::VIEW_FORMATS`
/// (`validate_uses`).
fn upload_compressed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &CompressedImage,
    [color, data]: [bool; 2],
) -> [Option<wgpu::TextureView>; 2] {
    let linear = match image.format {
        CompressedFormat::Bc7 => wgpu::TextureFormat::Bc7RgbaUnorm,
        CompressedFormat::Etc2Rgba8 => wgpu::TextureFormat::Etc2Rgba8Unorm,
        CompressedFormat::Astc4x4 => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::Unorm,
        },
    };
    let srgb = linear.add_srgb_suffix();
    let srgb_view = [srgb];
    let (format, view_formats): (_, &[_]) = match [color, data] {
        [true, false] => (srgb, &[]),
        [false, true] => (linear, &[]),
        _ => (linear, &srgb_view),
    };
    let texture = crate::counters::texture_init(
        device,
        queue,
        &wgpu::TextureDescriptor {
            label: Some("retained compressed material map"),
            size: wgpu::Extent3d {
                width: image.width,
                height: image.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: image.levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats,
        },
        wgpu::util::TextureDataOrder::MipMajor,
        &image.levels.concat(),
    );
    let view = |format| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            ..Default::default()
        })
    };
    [color.then(|| view(srgb)), data.then(|| view(linear))]
}

/// Whether `device` can sample a compressed image that materials use as
/// both colour and data (`uses`), from one texture with an sRGB view:
/// `DownlevelFlags::VIEW_FORMATS`, which every wgpu backend but GL has. A
/// device does not report its adapter's downlevel flags, so its backend
/// stands for them.
pub(crate) fn validate_uses(
    device: &wgpu::Device,
    image: &Image,
    uses: [bool; 2],
) -> Result<(), SceneError> {
    if matches!(image, Image::Compressed(_))
        && uses == [true; 2]
        && device.adapter_info().backend == wgpu::Backend::Gl
    {
        return Err(SceneError::CompressedImageViews);
    }
    Ok(())
}

/// An image of `width` by `height` texels as a sampled texture of `device`:
/// it has texels and fits the device's 2D textures.
pub(crate) fn validate_size(
    device: &wgpu::Device,
    [width, height]: [u32; 2],
) -> Result<(), SceneError> {
    if width == 0 || height == 0 {
        return Err(SceneError::EmptyImage);
    }
    if width.max(height) > device.limits().max_texture_dimension_2d {
        return Err(SceneError::DeviceLimit);
    }
    Ok(())
}

/// `image` as a material texture of `device`: `validate_size`, and a
/// compressed one is a chain the device can sample.
pub(crate) fn validate(device: &wgpu::Device, image: &Image) -> Result<(), SceneError> {
    validate_size(device, image.size())?;
    if let Image::Compressed(image) = image {
        if !device
            .features()
            .contains(crate::graphics_device::compressed_image_feature(
                image.format,
            ))
        {
            return Err(SceneError::CompressionUnsupported);
        }
        if !image.is_valid() {
            return Err(SceneError::InvalidCompressedImage);
        }
    }
    Ok(())
}

/// ETC2/ASTC blocks have no CPU/ray decoder. Require the offline companion
/// only at boundaries that actually sample decoded texels, before uploading.
pub(crate) fn validate_cpu_texels(image: &Image) -> Result<(), SceneError> {
    if let Image::Compressed(image) = image
        && image.format != CompressedFormat::Bc7
        && image.decoded_level_0.is_none()
    {
        return Err(SceneError::MissingDecodedImage);
    }
    Ok(())
}

/// Immutable CPU-backed uploads. Keep GPU-generated and worker-prepared
/// mip chains distinct so their upload and readiness contracts stay intact.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct MapKey {
    size: [u32; 2],
    uses: [bool; 2],
    representation: Representation,
    digest: blake3::Hash,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Representation {
    Decoded,
    Prepared,
    Compressed(CompressedFormat),
}

impl MapKey {
    fn of(image: &Image, uses: [bool; 2]) -> Option<Self> {
        let (representation, digest) = match image {
            Image::Rgba8(pixels) => (Representation::Decoded, blake3::hash(pixels.as_raw())),
            // Rgba8MipChain has one constructor and no mutation API.
            Image::Rgba8Mips(chain) => (
                Representation::Prepared,
                blake3::hash(chain.levels(false)[0].as_raw()),
            ),
            Image::Compressed(chain) => {
                let mut hash = blake3::Hasher::new();
                hash.update(&(chain.levels.len() as u64).to_le_bytes());
                for level in &chain.levels {
                    hash.update(&(level.len() as u64).to_le_bytes());
                    hash.update(level);
                }
                if let Some(decoded) = &chain.decoded_level_0 {
                    hash.update(decoded.as_raw());
                }
                (Representation::Compressed(chain.format), hash.finalize())
            }
            #[cfg(target_arch = "wasm32")]
            Image::Browser(_) => return None,
        };
        Some(Self {
            size: image.size(),
            uses,
            representation,
            digest,
        })
    }
}

/// One image as its materials sample it.
pub(crate) struct Texture {
    /// Sampled as sRGB colour, when a material uses it for colour.
    pub color: Option<wgpu::TextureView>,
    /// Sampled as linear data, when a material uses it for data.
    pub data: Option<wgpu::TextureView>,
    /// Its header and any software texels in the ray source.
    pub ray: Range<u32>,
    /// Materials using it.
    users: usize,
    key: Option<MapKey>,
}

/// Raster-only detail has no ray record. Compute its content key once at
/// import, even when several materials enable it later on separate edits.
pub(super) struct DetailImage {
    image: Image,
    key: DetailKey,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum DetailKey {
    Immutable(MapKey),
    #[cfg(target_arch = "wasm32")]
    Browser(u64),
}

impl DetailImage {
    pub(super) fn new(image: &Image) -> Self {
        let key = match image {
            #[cfg(target_arch = "wasm32")]
            Image::Browser(browser) => DetailKey::Browser(browser.id),
            _ => DetailKey::Immutable(
                MapKey::of(image, [false, true]).expect("non-browser images have immutable keys"),
            ),
        };
        Self {
            image: image.clone(),
            key,
        }
    }
}

struct DetailTexture {
    view: wgpu::TextureView,
    users: usize,
}

#[derive(Default)]
pub(crate) struct Textures {
    ray_slots: usize,
    ray_group: OnceLock<wgpu::BindGroup>,
    samplers: OnceLock<Vec<wgpu::Sampler>>,
    entries: Vec<Option<Texture>>,
    shared: rustc_hash::FxHashMap<MapKey, usize>,
    details: rustc_hash::FxHashMap<DetailKey, DetailTexture>,
    // Reuse an array slot before falling back to the software sampler.
    free_bound: Vec<usize>,
    free: Vec<usize>,
    /// Those of them whose mip chains are not built yet.
    pub chains: Chains,
}

impl Textures {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            ray_slots: ray_maps::capacity(device.features(), &device.limits()) as usize,
            ..Default::default()
        }
    }

    pub(super) fn acquire_detail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &DetailImage,
    ) -> wgpu::TextureView {
        let texture = self
            .details
            .entry(image.key)
            .or_insert_with(|| DetailTexture {
                view: self.chains.raster_map(device, queue, &image.image, false),
                users: 0,
            });
        texture.users += 1;
        texture.view.clone()
    }

    pub(super) fn release_detail(&mut self, image: &DetailImage) {
        let texture = self.details.get_mut(&image.key).expect("active detail");
        texture.users -= 1;
        if texture.users == 0 {
            self.chains.forget(texture.view.texture());
            self.details.remove(&image.key);
        }
    }

    /// Each slot keeps its indices across registry and source growth.
    /// Fill holes and unused views with the material fallback so a device
    /// need not support partially bound arrays.
    pub fn ray_maps(
        &self,
        device: &wgpu::Device,
        fallback: &wgpu::TextureView,
    ) -> Option<&wgpu::BindGroup> {
        (self.ray_slots != 0).then(|| {
            self.ray_group.get_or_init(|| {
                // Some backends track every descriptor again at submission.
                // Bind through the last live slot where short arrays are legal.
                let slots = if device
                    .features()
                    .contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY)
                {
                    self.entries
                        .iter()
                        .take(self.ray_slots)
                        .rposition(Option::is_some)
                        .unwrap_or(0)
                        + 1
                } else {
                    self.ray_slots
                };
                let mut views = vec![fallback; slots * 2];
                for (slot, texture) in views.chunks_exact_mut(2).zip(&self.entries) {
                    if let Some(texture) = texture {
                        slot[0] = texture.color.as_ref().unwrap_or(fallback);
                        slot[1] = texture.data.as_ref().unwrap_or(fallback);
                    }
                }
                let samplers = self.samplers.get_or_init(|| ray_samplers(device));
                let samplers: Vec<_> = samplers.iter().collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ray material maps"),
                    layout: &ray_maps::layout(device).unwrap(),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: ray_maps::VIEWS,
                            resource: wgpu::BindingResource::TextureViewArray(&views),
                        },
                        wgpu::BindGroupEntry {
                            binding: ray_maps::SAMPLERS,
                            resource: wgpu::BindingResource::SamplerArray(&samplers),
                        },
                    ],
                })
            })
        })
    }

    /// `image`, as colour and data where `color` and `data` ask, with no
    /// additional users yet. Materials take references once bound.
    pub fn add(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        image: &Image,
        [color, data]: [bool; 2],
    ) -> Result<usize, SceneError> {
        let key = MapKey::of(image, [color, data]);
        if let Some(index) = key.and_then(|k| self.shared.get(&k)) {
            return Ok(*index);
        }
        let free = if self.free_bound.is_empty() {
            &mut self.free
        } else {
            &mut self.free_bound
        };
        let index = free.last().copied().unwrap_or(self.entries.len());
        let mut add_image = || {
            if index < self.ray_slots && rays.ray_data() == super::RayData::Enabled {
                rays.add_bound_image(device, queue, image.size(), index as u32)
            } else {
                rays.add_image(device, queue, image, [color, data])
            }
        };
        let (ray, [color, data]) = match image {
            Image::Rgba8(texels) => {
                let ray = add_image()?;
                let [color_ray, data_ray] = ray.waiting;
                let views = [
                    color.then(|| self.chains.upload(device, queue, texels, true, color_ray)),
                    data.then(|| self.chains.upload(device, queue, texels, false, data_ray)),
                ];
                (ray.range, views)
            }
            Image::Rgba8Mips(levels) => {
                let ray = add_image()?.range;
                let views = [
                    color.then(|| upload_rgba8_levels(device, queue, levels.levels(true), true)),
                    data.then(|| upload_rgba8_levels(device, queue, levels.levels(false), false)),
                ];
                (ray, views)
            }
            Image::Compressed(compressed) => {
                let ray = add_image()?.range;
                (
                    ray,
                    upload_compressed(device, queue, compressed, [color, data]),
                )
            }
            // Its levels reach the ray source from its textures.
            #[cfg(target_arch = "wasm32")]
            Image::Browser(browser) => {
                let views = [
                    color.then(|| self.chains.upload_browser(device, queue, browser, true)),
                    data.then(|| self.chains.upload_browser(device, queue, browser, false)),
                ];
                let source = views
                    .iter()
                    .flatten()
                    .next()
                    .expect("a texture is added for a use")
                    .texture();
                let ray = match rays.add_texture_image(device, queue, source, [color, data]) {
                    Ok(ray) => ray,
                    Err(error) => {
                        for view in views.iter().flatten() {
                            self.chains.forget(view.texture());
                        }
                        return Err(error);
                    }
                };
                for (view, chain) in views.iter().zip(ray.waiting) {
                    if let Some(view) = view {
                        self.chains.copy_into(view, chain);
                    }
                }
                (ray.range, views)
            }
        };
        let texture = Texture {
            color,
            data,
            ray,
            users: 0,
            key,
        };
        if free.pop().is_some() {
            self.entries[index] = Some(texture);
        } else {
            self.entries.push(Some(texture));
        }
        if index < self.ray_slots {
            self.ray_group.take();
        }
        if let Some(key) = key {
            self.shared.insert(key, index);
        }
        Ok(index)
    }

    pub fn get(&self, index: usize) -> &Texture {
        self.entries[index]
            .as_ref()
            .expect("a material's texture lives while it does")
    }

    pub fn use_texture(&mut self, index: usize) {
        self.entries[index]
            .as_mut()
            .expect("a material's texture lives while it does")
            .users += 1;
    }

    /// One user fewer; the last frees the texture and its ray image.
    pub fn release(&mut self, rays: &mut SceneRays, index: usize) {
        self.entries[index]
            .as_mut()
            .expect("a material's texture lives while it does")
            .users -= 1;
        self.free_unused(rays, index);
    }

    /// Frees the texture at `index` and its ray image if it is still there and
    /// no material uses it.
    pub fn free_unused(&mut self, rays: &mut SceneRays, index: usize) {
        if self.entries[index]
            .as_ref()
            .is_some_and(|texture| texture.users == 0)
        {
            if index < self.ray_slots {
                self.ray_group.take();
                self.free_bound.push(index);
            } else {
                self.free.push(index);
            }
            let texture = self.entries[index].take().unwrap();
            if let Some(key) = texture.key {
                self.shared.remove(&key);
            }
            rays.free(texture.ray);
            for view in [&texture.color, &texture.data].into_iter().flatten() {
                self.chains.forget(view.texture());
            }
        }
    }
}

/// The explicit cone level selects min or mag before sampling. Both
/// filters therefore match, even when minification selects level zero.
/// Index order matches scene_rays_maps.wgsl, U changing fastest.
fn ray_samplers(device: &wgpu::Device) -> Vec<wgpu::Sampler> {
    use crate::asset::{Sampler, TextureFilter, TextureWrap};
    let wraps = [
        TextureWrap::Repeat,
        TextureWrap::MirroredRepeat,
        TextureWrap::ClampToEdge,
    ];
    let mut samplers = Vec::with_capacity(ray_maps::SAMPLER_COUNT as usize);
    for filter in [TextureFilter::Nearest, TextureFilter::Linear] {
        for v in wraps {
            for u in wraps {
                let sampler = Sampler {
                    wrap: [u, v],
                    mag_filter: filter,
                    min_filter: filter,
                    mipmap_filter: Some(TextureFilter::Linear),
                };
                samplers.push(
                    device.create_sampler(&crate::shading::samplers::descriptor(&sampler, 1)),
                );
            }
        }
    }
    samplers
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
