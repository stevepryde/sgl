// Shared packed working-visibility word layout and bilateral spatial denoise
// kernel owned by ambient occlusion (one owner shared by `ambient_occlusion.wgsl`
// and `temporal.wgsl`).
//
// Word layout (R32Uint):
// - bits 0..7:  XeGTAO R8 working visibility (0..1.5 mapped to 0..255)
// - bits 8..15: XeGTAO R8 packed edges (left, right, top, bottom; 2 bits each)
// - bit 16:     sky flag (SGL3D's own; keeps sky and surfaces from blending)
// - bit 17:     checkerboard-unset flag (reconstructed bilaterally from
//               evaluated cardinal neighbors)
const WORKING_EDGES_SHIFT: u32 = 8u;
const WORKING_SKY: u32 = 1u << 16u;
const WORKING_UNSET: u32 = 1u << 17u;
const WORKING_INVALID: u32 = WORKING_SKY | WORKING_UNSET;

// XeGTAO_OutputWorkingTerm's 8-bit visibility over 0 to 1.5, its working scale.
fn working_visibility(visibility: f32) -> u32 {
    return u32(clamp(visibility / 1.5, 0.0, 1.0) * 255.0 + 0.5);
}
fn pack_working(visibility: u32, packed_edges: u32) -> u32 {
    return visibility | (packed_edges << WORKING_EDGES_SHIFT);
}
// Packed checkerboard pair word stored at `(x >> 1, y)` in `working`:
// - bits 0..7:   active pixel R8 working visibility (0..255)
// - bits 8..15:  active pixel R8 packed edges
// - bits 16..23: skipped pixel R8 packed edges
// - bit 24:      parity (0 = left pixel active, 1 = right pixel active)
// - bit 25:      active pixel sky flag
// - bit 26:      skipped pixel sky flag
// Halves `main_pass` writes and `resolve_from_working` global `working` reads.
fn pack_checker_pair(active_word: u32, skip_word: u32, parity: u32) -> u32 {
    let active_sky = (active_word >> 16u) & 1u;
    let skip_sky = (skip_word >> 16u) & 1u;
    let skip_edges = (skip_word >> WORKING_EDGES_SHIFT) & 255u;
    return (active_word & 0xffffu)
        | (skip_edges << 16u)
        | (parity << 24u)
        | (active_sky << 25u)
        | (skip_sky << 26u);
}
fn unpack_checker_side(pair: u32, side: u32) -> u32 {
    let is_active = side == ((pair >> 24u) & 1u);
    if is_active {
        let sky = (pair >> 25u) & 1u;
        return (pair & 0xffffu) | (sky << 16u);
    }
    let skip_sky = (pair >> 26u) & 1u;
    let skip_edges = (pair >> 16u) & 255u;
    return select(
        (skip_edges << WORKING_EDGES_SHIFT) | WORKING_UNSET,
        working_visibility(1.0) | WORKING_SKY,
        skip_sky != 0u,
    );
}
// The working bent normal (R32Uint beside the working word): a world-space
// unit vector in XeGTAO_EncodeVisibilityBentNormal's 8 bits an axis (signed
// here, so 0 is the zero vector, which marks none: sky, skipped, degenerate).
fn pack_bent(bent: vec3<f32>) -> u32 {
    return pack4x8snorm(vec4(bent, 0.0));
}
fn unpack_bent(word: u32) -> vec3<f32> {
    return unpack4x8snorm(word).xyz;
}
// `v` normalized, or 0 where it has no direction (XeGTAO_Output's normalize,
// guarded: a sum of no bent normals stays none).
fn unit_or_zero(v: vec3<f32>) -> vec3<f32> {
    let length_sq = dot(v, v);
    return select(vec3(0.0), v * inverseSqrt(max(length_sq, 1e-12)), length_sq > 1e-12);
}
fn sky_of(words: vec4<u32>) -> vec4<f32> {
    return vec4<f32>((words & vec4(WORKING_SKY)) != vec4(0u));
}
fn unset_of(words: vec4<u32>) -> vec4<f32> {
    return vec4<f32>((words & vec4(WORKING_UNSET)) != vec4(0u));
}
fn unpack_edges(word: u32) -> vec4<f32> {
    return xegtao_unpack_edges((word >> WORKING_EDGES_SHIFT) & 255u);
}
fn unpack_visibility(words: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(words & vec4((1u << WORKING_EDGES_SHIFT) - 1u)) / 255.0;
}

// One pixel of XeGTAO_Denoise's final pass from its edges (centre, left,
// right, top, bottom), visibility (centre, cardinal, corners), sky flags,
// and checkerboard-unset flags in the same order.
// When `unset` and all neighbor `unset` flags are 0 (full-rate Low or tiny
// targets), this is bit-exact upstream XeGTAO_Denoise with SGL3D's sky mask.
fn denoise_pixel(
    center: vec4<f32>,
    left: vec4<f32>,
    right: vec4<f32>,
    top: vec4<f32>,
    bottom: vec4<f32>,
    ao: f32,
    cardinal: vec4<f32>,
    corners: vec4<f32>,
    sky: f32,
    cardinal_sky: vec4<f32>,
    corners_sky: vec4<f32>,
    unset: f32,
    cardinal_unset: vec4<f32>,
    corners_unset: vec4<f32>,
) -> u32 {
    if sky > 0.5 {
        return 255u;
    }
    let card_valid = (vec4(1.0) - cardinal_sky) * (vec4(1.0) - cardinal_unset);
    let corn_valid = (vec4(1.0) - corners_sky) * (vec4(1.0) - corners_unset);
    let sym = center * vec4(left.y, right.x, top.w, bottom.z);
    let edginess = clamp(1.5 - dot(sym, vec4(1.0)), 0.0, 1.0) * (0.5 / 1.5);
    let eval_card = clamp(sym + edginess, vec4(0.0), vec4(1.0));
    let eval_corn = 0.425 * vec4(
        eval_card.x * left.z + eval_card.z * top.x,
        eval_card.z * top.y + eval_card.y * right.z,
        eval_card.w * bottom.x + eval_card.x * left.w,
        eval_card.y * right.w + eval_card.w * bottom.y,
    ) * corn_valid;
    let sym_v = sym * card_valid;
    let own_v = center * card_valid;
    let skip_card = select(
        select(card_valid, own_v, dot(own_v, vec4(1.0)) > 1e-4),
        sym_v,
        dot(sym_v, vec4(1.0)) > 1e-4,
    );
    let is_eval = unset < 0.5;
    let w_center = select(0.0, 1.2, is_eval);
    let w_card = select(skip_card, eval_card * card_valid, is_eval);
    let w_corn = select(vec4(0.0), eval_corn, is_eval);
    let sum = ao * w_center + dot(w_card, cardinal) + dot(w_corn, corners);
    let weight = w_center + dot(w_card, vec4(1.0)) + dot(w_corn, vec4(1.0));
    let vis = select(1.0 / 1.5, sum / weight, weight > 1e-4);
    // R8_UINT typed UAV conversion saturates. R32_UINT needs that conversion explicitly.
    return min(255u, u32(vis * 1.5 * 255.0 + 0.5));
}

// Low-register single-pixel bilateral denoise directly from packed working
// words: skips corners and full neighbor edge unpacks on checkerboard-unset
// pixels and skips all work on sky pixels. Produces identical results to
// `denoise_pixel`.
fn denoise_cardinal_only(wc: u32, wl: u32, wr: u32, wt: u32, wb: u32) -> u32 {
    let w_card = denoise_cardinal_weights(wc, wl, wr, wt, wb);
    let weight = dot(w_card, vec4(1.0));
    let vis = select(1.0 / 1.5, dot(w_card, unpack_visibility(vec4(wl, wr, wt, wb))) / weight, weight > 1e-4);
    return min(255u, u32(vis * 1.5 * 255.0 + 0.5));
}
// `denoise_cardinal_only`'s weights for the left, right, top and bottom
// neighbours, which the bent normal shares.
fn denoise_cardinal_weights(wc: u32, wl: u32, wr: u32, wt: u32, wb: u32) -> vec4<f32> {
    let center = unpack_edges(wc);
    let card_words = vec4(wl, wr, wt, wb);
    let card_valid = vec4<f32>((card_words & vec4(WORKING_INVALID)) == vec4(0u));
    let sym = center
        * vec4<f32>(
            f32((wl >> 12u) & 3u),
            f32((wr >> 14u) & 3u),
            f32((wt >> 8u) & 3u),
            f32((wb >> 10u) & 3u),
        )
        / 3.0;
    let sym_v = sym * card_valid;
    let own_v = center * card_valid;
    return select(
        select(card_valid, own_v, dot(own_v, vec4(1.0)) > 1e-4),
        sym_v,
        dot(sym_v, vec4(1.0)) > 1e-4,
    );
}

