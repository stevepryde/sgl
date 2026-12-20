// SPDX-License-Identifier: MIT OR Apache-2.0
// Scene adaptation from sgl-tech Thalassa, MIT, Copyright (c) 2026 Steve Pryde.
// See ../../LICENSE-Thalassa for terms.
//! Loader for the single-node, tightly packed Thalassa `GLB` profile.

use serde_json::Value;
use sgl_velox::{Material, Mesh, Vertex};
use std::{borrow::Cow, fs, io::Cursor, path::Path};
use wgpu::{
    Device, Extent3d, Queue, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureView, TextureViewDescriptor,
    util::{DeviceExt, TextureDataOrder},
};

const MODEL_NAMES: [&str; 17] = [
    "sanctum", "falls", "anemone", "chalice", "crozier", "drape", "fan", "feather", "honey", "ice",
    "kelp", "orchid", "pagoda", "palm", "rosette", "sedge", "wistaria",
];

pub struct Model {
    pub name: &'static str,
    pub meshes: Vec<Mesh>,
}

pub fn tex(
    device: &Device,
    queue: &Queue,
    width: u32,
    height: u32,
    format: TextureFormat,
    mip_level_count: u32,
    data: &[u8],
) -> TextureView {
    device
        .create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: None,
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::default(),
            data,
        )
        .create_view(&TextureViewDescriptor::default())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn png_texture(
    device: &Device,
    queue: &Queue,
    bytes: &[u8],
    srgb: bool,
    context: &str,
) -> Result<TextureView, String> {
    let mut reader = png::Decoder::new(Cursor::new(bytes))
        .read_info()
        .map_err(|err| format!("{context}: failed to decode PNG header: {err}"))?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| format!("{context}: PNG output buffer size overflow"))?;
    let mut raw = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|err| format!("{context}: failed to decode PNG image data: {err}"))?;
    raw.truncate(info.buffer_size());
    if info.bit_depth != png::BitDepth::Eight {
        return Err(format!(
            "{context}: expected 8-bit PNG map, found {:?}",
            info.bit_depth
        ));
    }
    let (width, height) = (info.width, info.height);
    if width == 0 || height == 0 {
        return Err(format!("{context}: PNG image has zero dimension"));
    }
    let mut data = match info.color_type {
        png::ColorType::Rgba => raw,
        png::ColorType::Rgb => raw
            .chunks_exact(3)
            .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
            .collect(),
        other => {
            return Err(format!(
                "{context}: expected RGB or RGBA PNG map, found {other:?}"
            ));
        }
    };
    let mut offset = 0usize;
    let levels = 1 + width.max(height).ilog2();
    let linear: [f32; 256] = std::array::from_fn(|idx| {
        let x = idx as f32 / 255.0;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    });
    let encoded: [u8; 4097] = std::array::from_fn(|idx| {
        let x = idx as f32 / 4096.0;
        ((if x <= 0.003_130_8 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        }) * 255.0)
            .round() as u8
    });
    for level in 1..levels {
        let prev_w = ((width >> (level - 1)).max(1)) as usize;
        let prev_h = ((height >> (level - 1)).max(1)) as usize;
        let start = data.len();
        for row in 0..(prev_h / 2).max(1) {
            for col in 0..(prev_w / 2).max(1) {
                let base = offset + 8 * (row * prev_w + col);
                let dx = if prev_w > 1 { 4 } else { 0 };
                let dy = if prev_h > 1 { 4 * prev_w } else { 0 };
                for channel in 0..4 {
                    let samples =
                        [0, dx, dy, dx + dy].map(|k| usize::from(data[base + k + channel]));
                    data.push(if srgb && channel < 3 {
                        encoded[(samples.map(|v| linear[v]).iter().sum::<f32>() * 1024.0).round()
                            as usize]
                    } else {
                        ((samples.iter().sum::<usize>() + 2) / 4) as u8
                    });
                }
            }
        }
        offset = start;
    }
    Ok(tex(
        device,
        queue,
        width,
        height,
        if srgb {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        },
        levels,
        &data,
    ))
}

fn read_u32_le(bytes: &[u8], offset: usize, context: &str) -> Result<usize, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("{context}: truncated GLB header at byte {offset}"))?;
    let word = u32::from_le_bytes(
        slice
            .try_into()
            .map_err(|_| format!("{context}: invalid GLB header word at byte {offset}"))?,
    );
    usize::try_from(word).map_err(|_| format!("{context}: GLB length exceeds platform usize"))
}

fn parse_glb_chunks<'a>(bytes: &'a [u8], context: &str) -> Result<(Value, &'a [u8]), String> {
    if bytes.len() < 20 {
        return Err(format!("{context}: file too small to be a valid GLB"));
    }
    let version = read_u32_le(bytes, 4, context)?;
    let total_len = read_u32_le(bytes, 8, context)?;
    if &bytes[..4] != b"glTF"
        || version != 2
        || total_len != bytes.len()
        || &bytes[16..20] != b"JSON"
    {
        return Err(format!("{context}: invalid GLB v2 header or JSON chunk"));
    }
    let json_len = read_u32_le(bytes, 12, context)?;
    let json_end = 20usize
        .checked_add(json_len)
        .filter(|&end| {
            end.checked_add(8)
                .is_some_and(|bin_start| bin_start <= bytes.len())
        })
        .ok_or_else(|| format!("{context}: GLB JSON chunk length out of bounds"))?;
    let gltf: Value = serde_json::from_slice(&bytes[20..json_end])
        .map_err(|err| format!("{context}: failed to parse glTF JSON chunk: {err}"))?;
    if &bytes[json_end + 4..json_end + 8] != b"BIN\0" {
        return Err(format!("{context}: missing GLB BIN chunk"));
    }
    Ok((gltf, &bytes[json_end + 8..]))
}

fn json_array<'a>(value: &'a Value, field: &str, context: &str) -> Result<&'a [Value], String> {
    value
        .get(field)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| format!("{context}: missing or non-array glTF field '{field}'"))
}

fn json_index(value: &Value, field: &str, context: &str) -> Result<usize, String> {
    let num = value
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{context}: missing or non-integer glTF index '{field}'"))?;
    usize::try_from(num).map_err(|_| format!("{context}: glTF index '{field}' overflows usize"))
}

fn json_optional_index(value: &Value, field: &str, context: &str) -> Result<usize, String> {
    match value.get(field) {
        None | Some(Value::Null) => Ok(0),
        Some(other) => {
            let num = other
                .as_u64()
                .ok_or_else(|| format!("{context}: non-integer glTF offset '{field}'"))?;
            usize::try_from(num)
                .map_err(|_| format!("{context}: glTF offset '{field}' overflows usize"))
        }
    }
}

fn json_entry<'a>(
    slice: &'a [Value],
    index: usize,
    label: &str,
    context: &str,
) -> Result<&'a Value, String> {
    slice
        .get(index)
        .ok_or_else(|| format!("{context}: {label} index {index} out of bounds"))
}

fn buffer_view_bytes<'a>(
    buffer_views: &[Value],
    bin: &'a [u8],
    id: usize,
    context: &str,
) -> Result<&'a [u8], String> {
    let view = json_entry(buffer_views, id, "bufferView", context)?;
    let offset = json_optional_index(view, "byteOffset", context)?;
    let length = json_index(view, "byteLength", context)?;
    let end = offset
        .checked_add(length)
        .ok_or_else(|| format!("{context}: bufferView {id} byte range overflow"))?;
    bin.get(offset..end).ok_or_else(|| {
        format!(
            "{context}: bufferView {id} range {offset}..{end} exceeds BIN size {}",
            bin.len()
        )
    })
}

fn cast_pod_slice<'a, T: bytemuck::Pod>(
    bytes: &'a [u8],
    context: &str,
) -> Result<Cow<'a, [T]>, String> {
    let stride = size_of::<T>();
    if !bytes.len().is_multiple_of(stride) {
        return Err(format!(
            "{context}: buffer byte length {} is not divisible by {stride}",
            bytes.len()
        ));
    }
    Ok(bytemuck::try_cast_slice(bytes).map_or_else(
        |_| {
            Cow::Owned(
                bytes
                    .chunks_exact(stride)
                    .map(bytemuck::pod_read_unaligned)
                    .collect(),
            )
        },
        Cow::Borrowed,
    ))
}

struct GlbTables<'a> {
    accessors: &'a [Value],
    buffer_views: &'a [Value],
    materials: &'a [Value],
    gltf_textures: &'a [Value],
    textures: &'a [TextureView],
    bin: &'a [u8],
}

fn texture_source_index(
    container: &Value,
    field: &str,
    gltf_textures: &[Value],
    context: &str,
) -> Result<usize, String> {
    let tex_ref = container
        .get(field)
        .ok_or_else(|| format!("{context}: missing texture reference '{field}'"))?;
    let tex_index = json_index(tex_ref, "index", context)?;
    let gltf_tex = json_entry(gltf_textures, tex_index, "texture", context)?;
    json_index(gltf_tex, "source", context)
}

fn material_variant(mat_name: &str, model_name: &str) -> u16 {
    match mat_name {
        "basalt" => 1,
        "stone" => 2,
        "bed" => 3,
        "bark" => 4,
        "wax" => 5,
        "paddle" => 6,
        "honey" => 7,
        "ice" => 8,
        "polyps" => 9,
        "opal" => 10,
        "falls" => 11,
        "vine" => 13,
        "moss" => 14,
        "pinna" => 15,
        "fern" => 16,
        "sprig" => 17,
        "silk" => match model_name {
            "kelp" => 12,
            "feather" => 15,
            "orchid" | "wistaria" => 18,
            _ => 0,
        },
        _ => 0,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn decode_material(
    tables: &GlbTables<'_>,
    mat_idx: usize,
    model_name: &str,
    context: &str,
) -> Result<([TextureView; 3], Material), String> {
    let mat = json_entry(tables.materials, mat_idx, "material", context)?;
    let pbr = mat
        .get("pbrMetallicRoughness")
        .ok_or_else(|| format!("{context}: material {mat_idx} missing 'pbrMetallicRoughness'"))?;
    let base_src = texture_source_index(pbr, "baseColorTexture", tables.gltf_textures, context)?;
    let normal_src = texture_source_index(mat, "normalTexture", tables.gltf_textures, context)?;
    let orm_src = texture_source_index(
        pbr,
        "metallicRoughnessTexture",
        tables.gltf_textures,
        context,
    )?;
    let get_tex = |src: usize| -> Result<TextureView, String> {
        tables
            .textures
            .get(src)
            .cloned()
            .ok_or_else(|| format!("{context}: image index {src} out of bounds"))
    };
    let maps = [get_tex(base_src)?, get_tex(normal_src)?, get_tex(orm_src)?];
    let mat_name = mat
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{context}: material {mat_idx} missing string 'name'"))?;
    let alpha_cutoff = mat
        .get("alphaCutoff")
        .and_then(Value::as_f64)
        .map_or(0.0, |value| value as f32);
    let material = Material {
        variant: material_variant(mat_name, model_name),
        alpha_cutoff,
        parameters: [
            if matches!(model_name, "drape" | "sedge") {
                1.0
            } else {
                0.0
            },
            0.0,
        ],
    };
    Ok((maps, material))
}

fn decode_primitive(
    tables: &GlbTables<'_>,
    primitive: &Value,
    model_name: &str,
    context: &str,
) -> Result<Mesh, String> {
    let attributes = primitive
        .get("attributes")
        .ok_or_else(|| format!("{context}: primitive missing 'attributes'"))?;
    let attr_bytes = |key: &str| -> Result<&[u8], String> {
        let accessor_idx = json_index(attributes, key, context)?;
        let accessor = json_entry(tables.accessors, accessor_idx, "accessor", context)?;
        let view_idx = json_index(accessor, "bufferView", context)?;
        buffer_view_bytes(tables.buffer_views, tables.bin, view_idx, context)
    };
    let positions = cast_pod_slice::<[f32; 3]>(attr_bytes("POSITION")?, context)?;
    let normals = cast_pod_slice::<[f32; 3]>(attr_bytes("NORMAL")?, context)?;
    let uvs = cast_pod_slice::<[f32; 2]>(attr_bytes("TEXCOORD_0")?, context)?;
    let tangents = cast_pod_slice::<[f32; 4]>(attr_bytes("TANGENT")?, context)?;
    let colors = cast_pod_slice::<[u16; 4]>(attr_bytes("COLOR_0")?, context)?;
    let count = positions.len();
    if normals.len() != count
        || uvs.len() != count
        || tangents.len() != count
        || colors.len() != count
    {
        return Err(format!("{context}: mismatched vertex attribute counts"));
    }
    let vertices = positions
        .iter()
        .enumerate()
        .map(|(idx, &position)| Vertex {
            position,
            normal: normals[idx],
            uv: uvs[idx],
            tangent: tangents[idx],
            color: colors[idx],
        })
        .collect();

    let indices_accessor_idx = json_index(primitive, "indices", context)?;
    let indices_accessor = json_entry(tables.accessors, indices_accessor_idx, "accessor", context)?;
    let indices_view_idx = json_index(indices_accessor, "bufferView", context)?;
    let indices_bytes =
        buffer_view_bytes(tables.buffer_views, tables.bin, indices_view_idx, context)?;
    let indices = match json_index(indices_accessor, "componentType", context)? {
        5123 => cast_pod_slice::<u16>(indices_bytes, context)?
            .iter()
            .copied()
            .map(u32::from)
            .collect(),
        5125 => cast_pod_slice::<u32>(indices_bytes, context)?.into_owned(),
        other => {
            return Err(format!(
                "{context}: expected u16 (5123) or u32 (5125) indices, found {other}"
            ));
        }
    };

    let mat_idx = json_index(primitive, "material", context)?;
    let (textures, material) = decode_material(tables, mat_idx, model_name, context)?;
    Ok(Mesh {
        vertices,
        indices,
        textures,
        material,
    })
}

fn load_model(
    device: &Device,
    queue: &Queue,
    path: &Path,
    name: &'static str,
) -> Result<Model, String> {
    let file_path = path.join(format!("{name}.glb"));
    let context = file_path.display().to_string();
    let bytes = fs::read(&file_path).map_err(|err| {
        format!(
            "Failed to read Thalassa asset '{context}': {err} (pass --assets <path> to locate the Thalassa GLB directory)"
        )
    })?;
    let (gltf, bin) = parse_glb_chunks(&bytes, &context)?;
    let buffer_views = json_array(&gltf, "bufferViews", &context)?;
    let accessors = json_array(&gltf, "accessors", &context)?;
    let images = json_array(&gltf, "images", &context)?;
    let gltf_textures = json_array(&gltf, "textures", &context)?;
    let materials = json_array(&gltf, "materials", &context)?;
    let gltf_meshes = json_array(&gltf, "meshes", &context)?;
    let root_mesh = json_entry(gltf_meshes, 0, "mesh", &context)?;
    let primitives = json_array(root_mesh, "primitives", &context)?;

    let mut textures = Vec::with_capacity(images.len());
    for (image_idx, image) in images.iter().enumerate() {
        let srgb = materials.iter().any(|mat| {
            mat.get("pbrMetallicRoughness")
                .and_then(|pbr| pbr.get("baseColorTexture"))
                .and_then(|tex_ref| tex_ref.get("index"))
                .and_then(Value::as_u64)
                .and_then(|tex_idx| usize::try_from(tex_idx).ok())
                .and_then(|tex_idx| gltf_textures.get(tex_idx))
                .and_then(|tex_def| tex_def.get("source"))
                .and_then(Value::as_u64)
                .and_then(|src| usize::try_from(src).ok())
                == Some(image_idx)
        });
        let view_idx = json_index(image, "bufferView", &context)?;
        let img_bytes = buffer_view_bytes(buffer_views, bin, view_idx, &context)?;
        let img_context = format!("{context} image[{image_idx}]");
        textures.push(png_texture(device, queue, img_bytes, srgb, &img_context)?);
    }

    let tables = GlbTables {
        accessors,
        buffer_views,
        materials,
        gltf_textures,
        textures: &textures,
        bin,
    };
    let mut meshes = Vec::with_capacity(primitives.len());
    for (prim_idx, primitive) in primitives.iter().enumerate() {
        let prim_context = format!("{context} primitive[{prim_idx}]");
        meshes.push(decode_primitive(&tables, primitive, name, &prim_context)?);
    }
    Ok(Model { name, meshes })
}

pub fn models(device: &Device, queue: &Queue, path: &Path) -> Result<Vec<Model>, String> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = MODEL_NAMES
            .into_iter()
            .map(|name| scope.spawn(move || load_model(device, queue, path, name)))
            .collect();
        let mut loaded = Vec::with_capacity(handles.len());
        for handle in handles {
            let model = handle
                .join()
                .map_err(|_| "Asset loader worker thread panicked".to_owned())??;
            loaded.push(model);
        }
        Ok(loaded)
    })
}
