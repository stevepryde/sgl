//! Fallible readback of rendered output textures for screenshots and offline
//! capture, plus the shared async buffer-mapping wait used across `sgl-3d`.
//!
//! Available in normal shipping builds without the `diagnostics` feature.
//! [`read_output_texture_async`] and [`crate::View::read_output_async`] work on
//! both native and browser WebGPU targets; [`read_output_texture`],
//! [`capture_output_texture`], [`crate::View::read_output`], and
//! [`crate::View::capture_output`] are native-only blocking convenience
//! wrappers.

use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Poll, Waker};

/// Tightly packed, opaque display-referred sRGB RGBA8 frame read back from an
/// output texture (`width * height * 4` bytes, top-to-bottom rows).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Typed failure returned by [`read_output_texture_async`],
/// [`read_output_texture`], [`capture_output_texture`], and
/// [`crate::View::read_output_async`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadbackError {
    /// The texture had zero width or zero height.
    EmptyTexture,
    /// Multisampled textures cannot be copied directly to a staging buffer.
    MultisampledTexture,
    /// The texture was not created with `wgpu::TextureUsages::COPY_SRC`.
    MissingCopySrc,
    /// The texture format is not a supported display output format.
    UnsupportedFormat(wgpu::TextureFormat),
    /// The texture format does not match the [`crate::View`]'s configured output format.
    FormatMismatch {
        expected: wgpu::TextureFormat,
        actual: wgpu::TextureFormat,
    },
    /// The aligned staging buffer exceeds the device's `max_buffer_size` limit.
    ExceedsMaxBufferSize { required: u64, limit: u64 },
    /// Mapping or polling the staging buffer failed.
    Map(String),
    /// Encoding or writing an image file failed.
    Encode(String),
}

impl fmt::Display for ReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTexture => f.write_str("cannot read back an empty texture"),
            Self::MultisampledTexture => {
                f.write_str("cannot read back a multisampled texture; resolve it first")
            }
            Self::MissingCopySrc => {
                f.write_str("output texture is missing TextureUsages::COPY_SRC")
            }
            Self::UnsupportedFormat(format) => {
                write!(
                    f,
                    "unsupported output texture format for readback: {format:?}"
                )
            }
            Self::FormatMismatch { expected, actual } => write!(
                f,
                "output texture format {actual:?} does not match view output format {expected:?}"
            ),
            Self::ExceedsMaxBufferSize { required, limit } => write!(
                f,
                "readback staging buffer requires {required} bytes, exceeding device limit {limit}"
            ),
            Self::Map(message) => write!(f, "readback buffer map failed: {message}"),
            Self::Encode(message) => write!(f, "output image encode failed: {message}"),
        }
    }
}

impl std::error::Error for ReadbackError {}

/// Maps `buffer`, whose copy the caller has submitted, for reading.
/// Natively it first waits on `device`, so the map has completed before it
/// awaits and the future finishes under any executor, a bare `block_on`
/// included, with nothing else driving the device. In a browser it only
/// awaits: the page maps the buffer once control returns to it.
pub(crate) async fn map_read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<(), String> {
    #[derive(Default)]
    struct Map {
        result: Option<Result<(), wgpu::BufferAsyncError>>,
        waker: Option<Waker>,
    }
    let map = Arc::new(Mutex::new(Map::default()));
    let mapped = Arc::clone(&map);
    // Whichever thread's poll runs the callback, the result lands here.
    buffer.map_async(wgpu::MapMode::Read, .., move |result| {
        let mut map = mapped.lock().unwrap_or_else(PoisonError::into_inner);
        map.result = Some(result);
        if let Some(waker) = map.waker.take() {
            waker.wake();
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("poll: {e}"))?;
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    std::future::poll_fn(|context| {
        let mut map = map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(result) = map.result.take() {
            Poll::Ready(result.map_err(|e| format!("map: {e}")))
        } else {
            map.waker = Some(context.waker().clone());
            Poll::Pending
        }
    })
    .await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputEncoding {
    Rgba8,
    Bgra8,
    Rgba16Float,
}

impl OutputEncoding {
    fn from_format(format: wgpu::TextureFormat) -> Result<Self, ReadbackError> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => {
                Ok(Self::Rgba8)
            }
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
                Ok(Self::Bgra8)
            }
            wgpu::TextureFormat::Rgba16Float => Ok(Self::Rgba16Float),
            other => Err(ReadbackError::UnsupportedFormat(other)),
        }
    }

    fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgba8 | Self::Bgra8 => 4,
            Self::Rgba16Float => 8,
        }
    }

    /// Whether an offscreen [`crate::View::new`] texture of this format stores
    /// sRGB-encoded values in memory (`Rgba8*` and `Bgra8*` hold sRGB bytes;
    /// `Rgba16Float` holds display-referred linear sRGB floats).
    fn offscreen_stored_is_srgb(self) -> bool {
        !matches!(self, Self::Rgba16Float)
    }
}

/// Reads an offscreen SGL3D output texture ([`crate::View::new`]) back as
/// tightly packed, opaque display-referred sRGB RGBA8 rows.
///
/// Supports `Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`, `Bgra8UnormSrgb`
/// (sRGB-encoded in memory), and `Rgba16Float` (display-referred linear sRGB,
/// converted via the IEC 61966-2-1 transfer function). For presentation surface
/// textures rendered by [`crate::View::new_surface`] — whose transfer depends on
/// `SurfaceColorSpace` and backend — call [`crate::View::read_output_async`]
/// instead so sRGB-encoded float canvases and linear 8-bit surfaces are decoded
/// with the view's exact transfer.
///
/// Validates texture dimensions, sample count, `COPY_SRC` usage, format, and
/// `max_buffer_size` before creating the staging buffer.
pub async fn read_output_texture_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Result<OutputFrame, ReadbackError> {
    let encoding = OutputEncoding::from_format(texture.format())?;
    read_output_stored_async(
        device,
        queue,
        texture,
        encoding,
        encoding.offscreen_stored_is_srgb(),
    )
    .await
}

/// Reads a texture rendered by a [`crate::View`] using the view's resolved
/// `output_encodes_srgb` transfer (`format.is_srgb() || output_encodes_srgb`).
pub(crate) async fn read_output_with_transfer_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    output_encodes_srgb: bool,
) -> Result<OutputFrame, ReadbackError> {
    let format = texture.format();
    let encoding = OutputEncoding::from_format(format)?;
    let stored_is_srgb = format.is_srgb() || output_encodes_srgb;
    read_output_stored_async(device, queue, texture, encoding, stored_is_srgb).await
}

async fn read_output_stored_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    encoding: OutputEncoding,
    stored_is_srgb: bool,
) -> Result<OutputFrame, ReadbackError> {
    let size = texture.size();
    let rgba8 = read_rows(
        device,
        queue,
        texture,
        encoding.bytes_per_pixel(),
        |mapped, stride| {
            unpack_rows(
                mapped,
                size.width,
                size.height,
                stride,
                encoding,
                stored_is_srgb,
            )
        },
    )
    .await??;
    Ok(OutputFrame {
        width: size.width,
        height: size.height,
        rgba8,
    })
}

/// Scene-linear RGB radiance in top-to-bottom row order, before exposure
/// and the HDR effect. No transfer function or display clamp.
#[derive(Clone, Debug)]
pub struct HdrFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<[f32; 3]>,
}

pub(crate) async fn read_hdr(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Result<HdrFrame, ReadbackError> {
    let size = texture.size();
    read_rows(device, queue, texture, 8, |mapped, stride| {
        let mut rgb = Vec::with_capacity(size.width as usize * size.height as usize);
        for row in mapped.chunks_exact(stride as usize) {
            for pixel in row.chunks_exact(8).take(size.width as usize) {
                rgb.push(std::array::from_fn(|i| {
                    f16_to_f32([pixel[2 * i], pixel[2 * i + 1]])
                }));
            }
        }
        HdrFrame {
            width: size.width,
            height: size.height,
            rgb,
        }
    })
    .await
}

async fn read_rows<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bpp: u32,
    decode: impl FnOnce(&[u8], u32) -> T,
) -> Result<T, ReadbackError> {
    let size = texture.size();
    if size.width == 0 || size.height == 0 {
        return Err(ReadbackError::EmptyTexture);
    }
    if texture.sample_count() != 1 {
        return Err(ReadbackError::MultisampledTexture);
    }
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        return Err(ReadbackError::MissingCopySrc);
    }

    let limit = device.limits().max_buffer_size;

    let unpadded_bytes_per_row =
        size.width
            .checked_mul(bpp)
            .ok_or(ReadbackError::ExceedsMaxBufferSize {
                required: u64::MAX,
                limit,
            })?;
    let padded_bytes_per_row = unpadded_bytes_per_row
        .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        .ok_or(ReadbackError::ExceedsMaxBufferSize {
            required: u64::MAX,
            limit,
        })?;
    let required = u64::from(padded_bytes_per_row).saturating_mul(u64::from(size.height));
    if required > limit {
        return Err(ReadbackError::ExceedsMaxBufferSize { required, limit });
    }

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sgl-3d output readback"),
        size: required,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sgl-3d output readback"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(size.height),
            },
        },
        wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    map_read(device, &buffer)
        .await
        .map_err(ReadbackError::Map)?;

    let mapped = buffer
        .slice(..)
        .get_mapped_range()
        .map_err(|e| ReadbackError::Map(e.to_string()))?;
    let decoded = decode(&mapped, padded_bytes_per_row);
    drop(mapped);
    buffer.unmap();
    Ok(decoded)
}

/// Blocking native wrapper around [`read_output_texture_async`] for offscreen
/// [`crate::View::new`] textures. Use [`crate::View::read_output`] for
/// [`crate::View::new_surface`] surface textures.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_output_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Result<OutputFrame, ReadbackError> {
    pollster::block_on(read_output_texture_async(device, queue, texture))
}

/// Reads an offscreen [`crate::View::new`] output texture and writes it to
/// `path` as an opaque RGBA8 PNG. Use [`crate::View::capture_output`] for
/// [`crate::View::new_surface`] surface textures.
#[cfg(not(target_arch = "wasm32"))]
pub fn capture_output_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    path: &Path,
) -> Result<(), ReadbackError> {
    let frame = read_output_texture(device, queue, texture)?;
    save_output_png(&frame, path)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn save_output_png(frame: &OutputFrame, path: &Path) -> Result<(), ReadbackError> {
    image::save_buffer(
        path,
        &frame.rgba8,
        frame.width,
        frame.height,
        image::ExtendedColorType::Rgba8,
    )
    .map_err(|e| ReadbackError::Encode(e.to_string()))
}

fn unpack_rows(
    src: &[u8],
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    encoding: OutputEncoding,
    stored_is_srgb: bool,
) -> Result<Vec<u8>, ReadbackError> {
    let width_usize = usize::try_from(width)
        .map_err(|_| ReadbackError::Map("texture width exceeds platform usize".to_owned()))?;
    let height_usize = usize::try_from(height)
        .map_err(|_| ReadbackError::Map("texture height exceeds platform usize".to_owned()))?;
    let stride = usize::try_from(padded_bytes_per_row)
        .map_err(|_| ReadbackError::Map("row stride exceeds platform usize".to_owned()))?;
    let dst_row_bytes = width_usize
        .checked_mul(4)
        .ok_or_else(|| ReadbackError::Map("output row byte size overflow".to_owned()))?;
    let dst_total_bytes = dst_row_bytes
        .checked_mul(height_usize)
        .ok_or_else(|| ReadbackError::Map("output frame byte size overflow".to_owned()))?;
    let src_row_bytes = width_usize
        .checked_mul(encoding.bytes_per_pixel() as usize)
        .ok_or_else(|| ReadbackError::Map("source row byte size overflow".to_owned()))?;

    let mut rgba8 = vec![0u8; dst_total_bytes];
    for row in 0..height_usize {
        let src_start = row
            .checked_mul(stride)
            .ok_or_else(|| ReadbackError::Map("source offset overflow".to_owned()))?;
        let src_row = src
            .get(src_start..src_start + src_row_bytes)
            .ok_or_else(|| ReadbackError::Map("mapped buffer smaller than expected".to_owned()))?;
        let dst_row = &mut rgba8[row * dst_row_bytes..(row + 1) * dst_row_bytes];

        match (encoding, stored_is_srgb) {
            (OutputEncoding::Rgba8, true) => {
                dst_row.copy_from_slice(src_row);
                for px in dst_row.chunks_exact_mut(4) {
                    px[3] = 255;
                }
            }
            (OutputEncoding::Rgba8, false) => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                    dst_px[0] = linear_to_srgb_u8(f32::from(src_px[0]) / 255.0);
                    dst_px[1] = linear_to_srgb_u8(f32::from(src_px[1]) / 255.0);
                    dst_px[2] = linear_to_srgb_u8(f32::from(src_px[2]) / 255.0);
                    dst_px[3] = 255;
                }
            }
            (OutputEncoding::Bgra8, true) => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                    dst_px[0] = src_px[2];
                    dst_px[1] = src_px[1];
                    dst_px[2] = src_px[0];
                    dst_px[3] = 255;
                }
            }
            (OutputEncoding::Bgra8, false) => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                    dst_px[0] = linear_to_srgb_u8(f32::from(src_px[2]) / 255.0);
                    dst_px[1] = linear_to_srgb_u8(f32::from(src_px[1]) / 255.0);
                    dst_px[2] = linear_to_srgb_u8(f32::from(src_px[0]) / 255.0);
                    dst_px[3] = 255;
                }
            }
            (OutputEncoding::Rgba16Float, false) => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(8)) {
                    dst_px[0] = linear_to_srgb_u8(f16_to_f32([src_px[0], src_px[1]]));
                    dst_px[1] = linear_to_srgb_u8(f16_to_f32([src_px[2], src_px[3]]));
                    dst_px[2] = linear_to_srgb_u8(f16_to_f32([src_px[4], src_px[5]]));
                    dst_px[3] = 255;
                }
            }
            (OutputEncoding::Rgba16Float, true) => {
                for (dst_px, src_px) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(8)) {
                    dst_px[0] = srgb_float_to_u8(f16_to_f32([src_px[0], src_px[1]]));
                    dst_px[1] = srgb_float_to_u8(f16_to_f32([src_px[2], src_px[3]]));
                    dst_px[2] = srgb_float_to_u8(f16_to_f32([src_px[4], src_px[5]]));
                    dst_px[3] = 255;
                }
            }
        }
    }
    Ok(rgba8)
}

fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u16::from_le_bytes(bytes);
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let fraction = (bits & 1023) as f32;
    sign * if exponent == 0 {
        fraction * 2f32.powi(-24)
    } else if exponent == 31 {
        if fraction == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15)
    }
}

fn srgb_float_to_u8(srgb: f32) -> u8 {
    let c = if srgb.is_nan() || srgb <= 0.0 {
        0.0
    } else if srgb >= 1.0 {
        1.0
    } else {
        srgb
    };
    (c * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = if linear.is_nan() || linear <= 0.0 {
        0.0
    } else if linear >= 1.0 {
        1.0
    } else {
        linear
    };
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    srgb_float_to_u8(srgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_bits(value: f32) -> u16 {
        if value.is_nan() {
            return 0x7e00;
        }
        if value == 0.0 {
            return if value.is_sign_negative() { 0x8000 } else { 0 };
        }
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let mant = bits & 0x007f_ffff;
        if exp > 15 {
            return sign | 0x7c00;
        }
        if exp < -14 {
            let shift = -14 - exp;
            if shift > 10 {
                return sign;
            }
            let sub = ((0x0080_0000 | mant) >> (shift + 13)) as u16;
            return sign | sub;
        }
        sign | (((exp + 15) as u16) << 10) | ((mant >> 13) as u16)
    }

    #[test]
    fn f16_and_iec_srgb_transfer_handle_edge_values() {
        assert_eq!(linear_to_srgb_u8(0.0), 0);
        assert_eq!(linear_to_srgb_u8(-0.5), 0);
        assert_eq!(linear_to_srgb_u8(f32::NAN), 0);
        assert_eq!(linear_to_srgb_u8(f32::NEG_INFINITY), 0);
        assert_eq!(linear_to_srgb_u8(1.0), 255);
        assert_eq!(linear_to_srgb_u8(2.5), 255);
        assert_eq!(linear_to_srgb_u8(f32::INFINITY), 255);

        // Linear 0.21404114 is sRGB 0.5 (127.5 -> rounds to 128); in f16 it
        // quantizes to 0.21398926 (127.486 -> 127), while sRGB 128/255 (linear
        // 0.2158605) quantizes in f16 to 0.2158203 and decodes back to 128.
        assert_eq!(linear_to_srgb_u8(0.214_041_14), 128);
        let mid_bits = f32_to_f16_bits(0.215_860_5).to_le_bytes();
        let decoded = f16_to_f32(mid_bits);
        assert!((decoded - 0.215_860_5).abs() < 0.001);
        assert_eq!(linear_to_srgb_u8(decoded), 128);

        // Toe region <= 0.0031308 uses 12.92 * c.
        assert_eq!(linear_to_srgb_u8(0.003_130_8), 10);
    }

    #[test]
    fn offscreen_transfer_matches_post_output_contract() {
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba16Float,
        ] {
            let encoding = OutputEncoding::from_format(format).unwrap();
            let post_output = crate::stages::post::Output::texture(format);
            assert_eq!(
                encoding.offscreen_stored_is_srgb(),
                format.is_srgb() || post_output.encodes_srgb,
                "offscreen transfer mismatch for {format:?}"
            );
        }
    }

    #[test]
    fn unpack_rows_strips_padding_swizzles_bgra_and_handles_both_transfers() {
        // 2x2 RGBA8 (sRGB stored) with 256-byte row alignment.
        let mut rgba_buf = vec![0x77u8; 512];
        rgba_buf[0..8].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 0]);
        rgba_buf[256..264].copy_from_slice(&[80, 90, 100, 128, 200, 210, 220, 1]);
        let unpacked = unpack_rows(&rgba_buf, 2, 2, 256, OutputEncoding::Rgba8, true).unwrap();
        assert_eq!(
            unpacked,
            vec![
                10, 20, 30, 255, 50, 60, 70, 255, 80, 90, 100, 255, 200, 210, 220, 255
            ]
        );

        // 2x1 RGBA8 and BGRA8 stored linearly (e.g. SurfaceColorSpace::ExtendedSrgbLinear):
        // linear 55/255 (~0.21569) -> sRGB 128.
        let mut linear_rgba = vec![0u8; 256];
        linear_rgba[0..8].copy_from_slice(&[55, 0, 255, 10, 255, 55, 0, 0]);
        let linear_rgba_out =
            unpack_rows(&linear_rgba, 2, 1, 256, OutputEncoding::Rgba8, false).unwrap();
        assert_eq!(linear_rgba_out, vec![128, 0, 255, 255, 255, 128, 0, 255]);

        // 2x1 BGRA8 (sRGB stored) swizzles [b, g, r, a] -> [r, g, b, 255].
        let mut bgra_buf = vec![0u8; 256];
        bgra_buf[0..8].copy_from_slice(&[10, 20, 240, 0, 250, 128, 5, 10]);
        let swizzled = unpack_rows(&bgra_buf, 2, 1, 256, OutputEncoding::Bgra8, true).unwrap();
        assert_eq!(swizzled, vec![240, 20, 10, 255, 5, 128, 250, 255]);

        let mut linear_bgra = vec![0u8; 256];
        linear_bgra[0..4].copy_from_slice(&[255, 0, 55, 0]); // B=255, G=0, R=55 linear
        let linear_bgra_out =
            unpack_rows(&linear_bgra, 1, 1, 256, OutputEncoding::Bgra8, false).unwrap();
        assert_eq!(linear_bgra_out, vec![128, 0, 255, 255]);

        // 2x1 RGBA16F (linear stored) encodes linear sRGB to display sRGB RGBA8.
        let mut f16_buf = vec![0u8; 256];
        let px0 = [
            f32_to_f16_bits(0.215_860_5),
            f32_to_f16_bits(1.0),
            f32_to_f16_bits(-0.2),
            f32_to_f16_bits(0.0),
        ];
        let px1 = [
            0x7e00u16,            // NaN -> 0
            f32_to_f16_bits(2.0), // > 1.0 -> 255
            f32_to_f16_bits(0.0),
            f32_to_f16_bits(0.5),
        ];
        for (i, word) in px0.into_iter().chain(px1).enumerate() {
            f16_buf[i * 2..i * 2 + 2].copy_from_slice(&word.to_le_bytes());
        }
        let encoded = unpack_rows(&f16_buf, 2, 1, 256, OutputEncoding::Rgba16Float, false).unwrap();
        assert_eq!(encoded, vec![128, 255, 0, 255, 0, 255, 0, 255]);

        // 1x1 RGBA16F (already sRGB-encoded, e.g. WebGPU or SurfaceColorSpace::Srgb float canvas):
        // 0.5 sRGB quantizes directly to 128 instead of double-encoding to 188.
        let mut srgb_f16_buf = vec![0u8; 256];
        for (i, word) in [
            f32_to_f16_bits(0.5),
            f32_to_f16_bits(128.0 / 255.0),
            f32_to_f16_bits(1.0),
            f32_to_f16_bits(0.0),
        ]
        .into_iter()
        .enumerate()
        {
            srgb_f16_buf[i * 2..i * 2 + 2].copy_from_slice(&word.to_le_bytes());
        }
        let srgb_f16_out =
            unpack_rows(&srgb_f16_buf, 1, 1, 256, OutputEncoding::Rgba16Float, true).unwrap();
        assert_eq!(srgb_f16_out, vec![128, 128, 255, 255]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn validation_errors_return_typed_results_without_panicking() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions {
                    enable: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            force_fallback_adapter: false,
            compatible_surface: None,
            power_preference: wgpu::PowerPreference::None,
            ..Default::default()
        }))
        .expect("noop adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_buffer_size: 1024,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))
        .expect("noop device");

        let make = |width, height, samples, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };

        let missing_copy = make(
            4,
            4,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        assert_eq!(
            read_output_texture(&device, &queue, &missing_copy),
            Err(ReadbackError::MissingCopySrc)
        );

        let msaa = make(
            4,
            4,
            4,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        assert_eq!(
            read_output_texture(&device, &queue, &msaa),
            Err(ReadbackError::MultisampledTexture)
        );

        let unsupported = make(
            4,
            4,
            1,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::COPY_SRC,
        );
        assert_eq!(
            read_output_texture(&device, &queue, &unsupported),
            Err(ReadbackError::UnsupportedFormat(
                wgpu::TextureFormat::R32Float
            ))
        );

        // 16x8 RGBA8 needs 256 * 8 = 2048 bytes > max_buffer_size (1024).
        let too_large = make(
            16,
            8,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::COPY_SRC,
        );
        assert_eq!(
            read_output_texture(&device, &queue, &too_large),
            Err(ReadbackError::ExceedsMaxBufferSize {
                required: 2048,
                limit: 1024,
            })
        );
    }
}
