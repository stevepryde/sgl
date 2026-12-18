// Shared packed working-visibility word layout and bilateral spatial denoise
// kernel owned by ambient occlusion (one owner shared by `ambient_occlusion.wgsl`
// and `temporal.wgsl`).
//
// Word layout (R32Uint):
// - bits 0..7:  XeGTAO R8 working visibility (0..1.5 mapped to 0..255)
// - bits 8..15: XeGTAO R8 packed edges (left, right, top, bottom; 2 bits each),
//               or in half-resolution Low mode, bits 8..9 hold the 2x2 block
//               representative offset (`dx | (dy << 1)`).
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
fn pack_half_working(visibility: u32, rep_offset: u32) -> u32 {
    return visibility | ((rep_offset & 3u) << WORKING_EDGES_SHIFT);
}
fn unpack_half_offset(word: u32) -> vec2<u32> {
    let bits = (word >> WORKING_EDGES_SHIFT) & 3u;
    return vec2(bits & 1u, (bits >> 1u) & 1u);
}
fn half_visibility_q8(weighted_work_vis: f32) -> u32 {
    return min(255u, u32(weighted_work_vis * 1.5 * 255.0 + 0.5));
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
fn unpack_edges(word: u32) -> vec4<f32> {
    return xegtao_unpack_edges((word >> WORKING_EDGES_SHIFT) & 255u);
}
fn unpack_visibility(words: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(words & vec4(255u)) / 255.0;
}
fn valid_weights(words: vec4<u32>) -> vec4<f32> {
    return vec4<f32>((words & vec4(WORKING_INVALID)) == vec4(0u));
}

fn evaluated_weights(center: u32, cardinal: vec4<u32>, corners: vec4<u32>) -> XeGtaoDenoiseWeights {
    let weights = xegtao_denoise_weights(unpack_edges(center),
        unpack_edges(cardinal.x), unpack_edges(cardinal.y),
        unpack_edges(cardinal.z), unpack_edges(cardinal.w));
    return XeGtaoDenoiseWeights(weights.cardinal * valid_weights(cardinal), weights.corners * valid_weights(corners));
}

fn evaluated_visibility(center: u32, cardinal: vec4<u32>, corners: vec4<u32>, weights: XeGtaoDenoiseWeights) -> u32 {
    let sum = f32(center & 255u) / 255.0 * 1.2 + dot(weights.cardinal, unpack_visibility(cardinal))
        + dot(weights.corners, unpack_visibility(corners));
    let weight = 1.2 + dot(weights.cardinal, vec4(1.0)) + dot(weights.corners, vec4(1.0));
    return min(255u, u32((sum / weight) * 1.5 * 255.0 + 0.5));
}

// Prefer mutual edges. A one-sided connection still needs the receiver's
// approval. A missing sample with no connected surface contributes no AO.
fn skipped_weights(center: u32, cardinal: vec4<u32>) -> vec4<f32> {
    let connected = unpack_edges(center) * valid_weights(cardinal);
    let reverse = vec4<f32>((cardinal >> vec4(12u, 14u, 8u, 10u)) & vec4(3u)) / 3.0;
    let mutual = connected * reverse;
    return select(connected, mutual, any(mutual > vec4(0.0)));
}
fn skipped_visibility(cardinal: vec4<u32>, weights: vec4<f32>) -> u32 {
    let weight = dot(weights, vec4(1.0));
    if weight == 0.0 { return 255u; }
    let visibility = dot(weights, unpack_visibility(cardinal)) / weight;
    return min(255u, u32(visibility * 1.5 * 255.0 + 0.5));
}

