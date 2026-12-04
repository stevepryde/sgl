// The tone map of Godot Engine's screen-space reflections: WGSL port of the
// trace's "Tone map the SSR color to have smoother roughness filtering across
// samples with varying luminance" in
// servers/rendering/renderer_rd/shaders/effects/screen_space_reflection.glsl
// and of its inverse in screen_space_reflection_resolve.glsl and
// forward_clustered/scene_forward_clustered.glsl
// (https://github.com/godotengine/godot, revision
// ed1daf0bf001b61586d9930840f2f1394092c079, 4.7.2-stable), MIT licensed
// (LICENSE-godot.txt). It is the encoding Velvet's hits are accumulated,
// filtered and sampled in, from the trace to the resolve: a hit's
// premultiplied radiance divided by 1 + its luminance. A linear average of
// values so encoded, decoded by dividing by 1 less the average's luminance,
// is the average weighted by w = 1 / (1 + luminance) each (Karis, "Tone
// mapping", 2013): an encoded luminance is 1 - w, and the average's 1 less
// the mean w.
// Modified: translated to WGSL and kept in one module, which the trace, the
// roughness filter and the resolve share; the confidence is encoded with the
// radiance; the inverse's weight (ssr_tone_map_weight); the resolved
// radiance is held to binary16's range.
// The confidence (D-120): Godot encodes the radiance alone and averages the
// confidence beside it unweighted. Wherever hits and misses are averaged
// (the roughness filter's mips, the mip chain's bilinear taps, the temporal
// accumulation), its decoded radiance is the weighted sum over the weights
// of all samples, a miss's being 1, while its confidence is the plain share
// of hits: hits of luminance L beside as many misses decode to L / (2 + L)
// at confidence 1/2, a radiance of 2 L / (2 + L) where the hits' is L, which
// darkens the edge of every blurred reflection. Encoded with the radiance,
// the confidence decodes by the same weights, and the two keep the ratio of
// a weighted mean of the hits' own radiance.

const SSR_LUMINANCE_WEIGHTS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// Binary16's largest finite value, which the resolved radiance is stored in,
// and its step below 1, which the encoded luminance is stored to.
const SSR_RADIANCE_MAX: f32 = 65504.0;
const SSR_LUMINANCE_STEP: f32 = 1.0 / 2048.0;

// A hit's premultiplied radiance (rgb) and confidence (a), encoded.
fn ssr_tone_map(color: vec4<f32>) -> vec4<f32> {
	return color / (1.0 + dot(color.rgb, SSR_LUMINANCE_WEIGHTS));
}

// The mean weight of the samples averaged into `encoded`: 1 less its
// luminance, which RGBA16F stores to one step below 1, so the difference is
// the weight to within that step, the whole weight of a sample 2048 times
// white. (Godot's inverse divides by that difference, which halves or
// doubles such a sample from one value to the next and gives infinity where
// the luminance rounds to 1, #322.) The encoded confidence bounds the weight
// from below, since no confidence exceeds 1, is stored to binary16's
// relative precision, and is the weight itself where every sample is a full
// hit. So the weight is taken as the least the stored luminance allows, and
// no less than the confidence: exact where the samples are full hits however
// bright, within a step of the weight elsewhere (0.1% where half of them
// miss), and never so small that the decoded confidence exceeds 1 or the
// decoded radiance the hits' own. Where the weight is under a step and the
// samples are partial hits, their confidence decodes towards 1. The floor
// keeps a value no encoding gives finite.
fn ssr_tone_map_weight(encoded: vec4<f32>) -> f32 {
	let by_luminance = 1.0 - dot(encoded.rgb, SSR_LUMINANCE_WEIGHTS) - SSR_LUMINANCE_STEP;
	return max(max(by_luminance, encoded.a), 1.0 / SSR_RADIANCE_MAX);
}

// The confidence `encoded` holds.
fn ssr_confidence(encoded: vec4<f32>) -> f32 {
	return encoded.a / ssr_tone_map_weight(encoded);
}

// The premultiplied radiance and confidence `encoded` holds, the radiance
// within binary16's range.
fn ssr_inverse_tone_map(encoded: vec4<f32>) -> vec4<f32> {
	let color = encoded / ssr_tone_map_weight(encoded);
	return vec4<f32>(min(color.rgb, vec3<f32>(SSR_RADIANCE_MAX)), color.a);
}
