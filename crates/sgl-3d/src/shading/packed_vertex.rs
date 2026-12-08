//! The scene's packed vertex (the architecture's Vertex encoding): how the ray
//! source keeps a game's `asset::Vertex` in eight words. This module encodes;
//! `packed_vertex.wgsl`, its twin, decodes.
//!
//! The UVs, colour and lightmap UV follow Godot b130438's attribute
//! compression (`servers/rendering/rendering_server.cpp`, `_surface_set_data`
//! under `ARRAY_FLAG_COMPRESS_ATTRIBUTES`; MIT, see LICENSE-godot.txt), with
//! these departures: positions stay `f32`; every value rounds to the nearest
//! step, where Godot's casts truncate; UVs span each mesh's rectangle rather
//! than a box about zero; and the colour is sRGB-encoded. The tangent frame
//! is Filament ef1a133's: the unit quaternion whose rotation's columns are
//! the tangent, bitangent and normal (`toTangentFrame`,
//! `shaders/src/common_math.glsl` 159-174; Apache-2.0, see
//! LICENSE-filament.txt), which decodes with products alone where Godot's
//! axis and angle take a sine and a cosine. Filament keeps four 16-bit
//! components with the handedness in the sign of one; the packed vertex has
//! 48 bits for the frame, so it keeps the three smallest components at 15
//! bits each, the index of the largest, which the decoder rebuilds as the
//! one that makes the quaternion unit, and the handedness in a bit of its
//! own (D-180). An absent tangent is Duff et al.'s orthonormal vector
//! (glam's `any_orthonormal_vector`), where Godot's arbitrary one vanishes
//! for normals along (1, 1, -1).
use crate::content::asset::{Vertex, tangent_frame};
use glam::{DMat3, DQuat, DVec2, DVec3, Vec2, Vec3};

/// One vertex as the ray source keeps it (the `PACKED_VERTEX_*` words of
/// packed_vertex.wgsl). Each 16-bit pair holds its first value in the low
/// half.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PackedVertex {
    pub position: [f32; 3],
    /// The tangent frame's quaternion (`frame`): its first two kept
    /// components (bits 0-14 and 15-29) and the index of the one left out
    /// (bits 30-31).
    pub frame: u32,
    /// Its third kept component (bits 0-14) and the bitangent's handedness
    /// (bit 15, set for +1), and the lightmap chart's index in its mesh's
    /// table (high half).
    pub frame_chart: u32,
    /// The UV across its mesh's rectangle (`UvRect`), as two unorm16s.
    pub uv: u32,
    /// RGBA8: the colour sRGB-encoded, the alpha linear.
    pub color: u32,
    /// The lightmap UV, as two unorm16s; (0, 0) is unassigned.
    pub lightmap_uv: u32,
}

/// The rectangle a mesh's UVs span, which its packed UVs are fractions of:
/// `min + fraction * extent`, as packed_vertex.wgsl's `vec4` (min in xy,
/// extent in zw).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct UvRect {
    pub min: [f32; 2],
    pub extent: [f32; 2],
}

impl UvRect {
    /// The rectangle `uvs` span; empty for none.
    pub fn of(uvs: impl IntoIterator<Item = [f32; 2]>) -> Self {
        let Some((min, max)) =
            uvs.into_iter()
                .map(Vec2::from_array)
                .fold(None, |bounds: Option<(Vec2, Vec2)>, uv| {
                    Some(bounds.map_or((uv, uv), |(min, max)| (min.min(uv), max.max(uv))))
                })
        else {
            return Self::default();
        };
        Self {
            min: min.to_array(),
            extent: (max - min).to_array(),
        }
    }

    /// As packed_vertex.wgsl reads it.
    pub fn words(&self) -> [f32; 4] {
        [self.min[0], self.min[1], self.extent[0], self.extent[1]]
    }
}

/// `value`, clamped to 0..=1, rounded to the nearest of `steps` + 1 steps.
fn unorm(value: f64, steps: f64) -> u32 {
    (value.clamp(0., 1.) * steps).round() as u32
}

fn unorm16_pair(value: DVec2) -> u32 {
    unorm(value.x, 65535.) | unorm(value.y, 65535.) << 16
}

const FRAME_STEPS: f64 = 32766.;

/// Decodes `[a, b, c]` and `largest` exactly as `packed_vertex.wgsl`'s
/// `packed_vertex_frame` does, returning `(normal, tangent)`.
fn decode_frame(largest: usize, [a, b, c]: [u32; 3]) -> (DVec3, DVec3) {
    let comp = |bits: u32| {
        ((bits as f64 * (2. / FRAME_STEPS) - 1.).clamp(-1., 1.)) * std::f64::consts::FRAC_1_SQRT_2
    };
    let kept = [comp(a), comp(b), comp(c)];
    let sq = kept[0] * kept[0] + kept[1] * kept[1] + kept[2] * kept[2];
    let top = (1. - sq).max(0.).sqrt();
    let [qx, qy, qz, qw] = match largest {
        0 => [top, kept[0], kept[1], kept[2]],
        1 => [kept[0], top, kept[1], kept[2]],
        2 => [kept[0], kept[1], top, kept[2]],
        _ => [kept[0], kept[1], kept[2], top],
    };
    let normal = DVec3::new(
        2. * qx * qz + 2. * qy * qw,
        -2. * qx * qw + 2. * qy * qz,
        1. - 2. * qx * qx - 2. * qy * qy,
    );
    let tangent = DVec3::new(
        1. - 2. * qy * qy - 2. * qz * qz,
        2. * qy * qx + 2. * qz * qw,
        -2. * qy * qw + 2. * qz * qx,
    );
    (normal, tangent)
}

/// Quantizes unit frame `(tangent, normal)` into `(largest, [a, b, c])`,
/// testing the surrounding 15-bit lattice corners so nonlinear coupling
/// through `sqrt(1 - dot(kept, kept))` picks the closest decoded frame.
fn quantize_frame(normal: DVec3, tangent: DVec3, match_tangent: bool) -> (usize, [u32; 3], f64) {
    let columns = DMat3::from_cols(tangent, normal.cross(tangent), normal);
    let mut q = DQuat::from_mat3(&columns).normalize().to_array();
    let largest = (0..4)
        .max_by(|&a, &b| q[a].abs().total_cmp(&q[b].abs()))
        .expect("a quaternion has components");
    if q[largest] < 0. {
        q = q.map(|component| -component);
    }
    let mut raw = (0..4)
        .filter(|&at| at != largest)
        .map(|at| (q[at] * std::f64::consts::SQRT_2 * 0.5 + 0.5).clamp(0., 1.) * FRAME_STEPS);
    let coords: [f64; 3] = std::array::from_fn(|_| raw.next().expect("three are kept"));
    let bounds = coords.map(|v| [v.floor() as u32, (v.ceil() as u32).min(FRAME_STEPS as u32)]);
    let mut best = ([bounds[0][0], bounds[1][0], bounds[2][0]], f64::INFINITY);
    for &a in &bounds[0] {
        for &b in &bounds[1] {
            for &c in &bounds[2] {
                let (dec_n, dec_t) = decode_frame(largest, [a, b, c]);
                let mut err = (dec_n - normal).length_squared();
                if match_tangent {
                    err += (dec_t - tangent).length_squared();
                }
                if err < best.1 {
                    best = ([a, b, c], err);
                }
            }
        }
    }
    (largest, best.0, best.1)
}

/// The `frame` and `frame_chart` words (`chart` aside) of a vertex's frame:
/// the unit quaternion of the rotation whose columns are its tangent, its
/// bitangent, the normal × tangent, and its normal (Filament's tangent
/// frame), its largest component made positive and left out, the three
/// others kept in order, and the handedness in a bit. The tangent is
/// projected onto the normal's plane first; an absent one (`tangent_frame`)
/// chooses the roll in that plane (starting from Duff et al.'s orthonormal
/// vector, of handedness +1) whose 15-bit quaternion decodes closest to
/// `normal`. The normal must be finite and not zero.
fn frame(vertex: &Vertex) -> (u32, u32) {
    let normal = DVec3::from_array(vertex.normal.map(f64::from))
        .try_normalize()
        .expect("a packed vertex's normal is finite and not zero");
    let (largest, [a, b, c], positive) = if tangent_frame(vertex) {
        let tangent = Vec3::from_slice(&vertex.tangent[..3]).as_dvec3();
        let tangent = (tangent - normal * normal.dot(tangent)).normalize();
        let (largest, abc, _) = quantize_frame(normal, tangent, true);
        (largest, abc, vertex.tangent[3] > 0.)
    } else {
        let across = normal.any_orthonormal_vector();
        let up = normal.cross(across);
        let mut best = quantize_frame(normal, across, false);
        for step in 1..16 {
            let angle = step as f64 * (std::f64::consts::TAU / 16.);
            let tangent = across * angle.cos() + up * angle.sin();
            let candidate = quantize_frame(normal, tangent, false);
            if candidate.2 < best.2 {
                best = candidate;
            }
        }
        (best.0, best.1, true)
    };
    (
        a | b << 15 | (largest as u32) << 30,
        c | u32::from(positive) << 15,
    )
}

/// `uv` as two unorm16s across `rect`, the packed vertex's `uv` word and a
/// second UV set's word alike (packed_vertex.wgsl's `packed_vertex_uv`).
pub(crate) fn pack_uv(uv: [f32; 2], rect: &UvRect) -> u32 {
    let fraction = |value: f32, min: f32, extent: f32| {
        if extent > 0. {
            (f64::from(value) - f64::from(min)) / f64::from(extent)
        } else {
            0.
        }
    };
    unorm16_pair(DVec2::new(
        fraction(uv[0], rect.min[0], rect.extent[0]),
        fraction(uv[1], rect.min[1], rect.extent[1]),
    ))
}

/// `vertex`, whose normal is finite and not zero, packed with its UV across
/// `uv` and its lightmap chart `chart` in its mesh's table.
pub(crate) fn pack(vertex: &Vertex, uv: &UvRect, chart: u16) -> PackedVertex {
    let (frame, handed) = frame(vertex);
    let [r, g, b, a] = vertex.color.map(|channel| channel.clamp(0., 1.));
    let srgb = |value: f32| f64::from(super::srgb::from_linear(value));
    let lightmap = Vec2::from_array(vertex.lightmap_uv);
    PackedVertex {
        position: vertex.position,
        frame,
        frame_chart: handed | u32::from(chart) << 16,
        uv: pack_uv(vertex.uv, uv),
        color: unorm(srgb(r), 255.)
            | unorm(srgb(g), 255.) << 8
            | unorm(srgb(b), 255.) << 16
            | unorm(f64::from(a), 255.) << 24,
        lightmap_uv: if lightmap.cmplt(Vec2::ZERO).any() {
            0
        } else {
            unorm16_pair(lightmap.as_dvec2())
        },
    }
}

/// The WGSL twins of the packed vertex's words, which the layout test
/// compares with packed_vertex.wgsl.
#[cfg(test)]
pub(crate) fn constants() -> Vec<crate::shading::layout_tests::Constant> {
    use std::mem::{offset_of, size_of};
    [
        ("PACKED_VERTEX_WORDS", size_of::<PackedVertex>()),
        ("PACKED_VERTEX_POSITION", offset_of!(PackedVertex, position)),
        ("PACKED_VERTEX_FRAME", offset_of!(PackedVertex, frame)),
        (
            "PACKED_VERTEX_FRAME_CHART",
            offset_of!(PackedVertex, frame_chart),
        ),
        ("PACKED_VERTEX_UV", offset_of!(PackedVertex, uv)),
        ("PACKED_VERTEX_COLOR", offset_of!(PackedVertex, color)),
        (
            "PACKED_VERTEX_LIGHTMAP_UV",
            offset_of!(PackedVertex, lightmap_uv),
        ),
    ]
    .into_iter()
    .map(|(name, bytes)| {
        crate::shading::layout_tests::Constant::new(
            "packed_vertex",
            name,
            naga::Literal::U32(u32::try_from(bytes / 4).unwrap()),
        )
    })
    .collect()
}
