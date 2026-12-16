// The temporal masks' reactive value (view::targets::mask_targets), which
// every draw that writes the reactive mask outputs through
// `temporal_reactive`. AMD's FSR documentation recommends clamping the
// reactivity FSR reads to about 0.9, as a value near 1 does not give good
// results (FidelityFX SDK 1.1.4, MIT, see LICENSE-amd-fidelityfx.txt,
// docs/techniques/super-resolution-upscaler.md 180, "Reactive mask").
const TEMPORAL_REACTIVE_MAX:f32=.9;
// A draw's reactive output for its `share` of the pixel: the share capped
// at TEMPORAL_REACTIVE_MAX in red and as a fraction of that cap in alpha,
// which the reactive target's blend takes: r + s (1 - r / cap) over the
// mask's `s`. That is AMD's FSR sample's union of draws, m (1 - s) + s
// (samples/fsrapi/fsrapirendermodule.cpp, its reactive target's blend),
// taken in units of the cap, so overlapping draws approach the cap and a
// pixel's reactivity never exceeds it.
fn temporal_reactive(share:f32)->vec4<f32> {
 let r=clamp(share,0.,TEMPORAL_REACTIVE_MAX);
 return vec4(r,0.,0.,r/TEMPORAL_REACTIVE_MAX);
}

// Fraction of a unit square outside its translated footprint. xyw is
// unjittered. An endpoint behind the eye has no reusable coverage.
fn temporal_alpha_change(now:vec3f, prior:vec3f, size:vec2f)->f32 {
 if min(now.z,prior.z)<=0. { return 1.; }
 let displacement=abs(now.xy/now.z-prior.xy/prior.z)*(.5*size);
 let overlap=max(vec2f(0.),vec2f(1.)-displacement);
 // One unorm8 code corresponds to a sampling stratum of motion per
 // period. Apply this precision limit before combining separate draws.
 let change=1.-overlap.x*overlap.y;
 return select(change,0.,change<=1./255.);
}
