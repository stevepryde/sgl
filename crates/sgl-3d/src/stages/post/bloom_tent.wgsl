// Bloom's upsample filter, which the chain's upsamples (bloom.wgsl), the
// tone map's composite (tone_map.wgsl) and local exposure's build
// (local_exposure_passes.wgsl) share. Ports Bevy 9d12036
// crates/bevy_post_process/src/bloom/bloom.wesl sample_input_3x3_tent,
// MIT OR Apache-2.0 (src/LICENSE-bevy.txt). Changes: the input and its
// linear sampler are parameters, sampled at level 0; the separable 3x3 tent
// over ClampToEdge bilinear taps is evaluated via algebraically equivalent
// phase-dependent 4-tap grouped bilinear sampling (2.25x fewer fetches;
// matches exact real arithmetic everywhere and stays within hardware 8-bit
// subtexel filter quantization on GPU samplers).

// [COD] slide 162, algebraically grouped to four bilinear fetches.
fn sample_input_3x3_tent(input_texture:texture_2d<f32>,input_sampler:sampler,uv:vec2<f32>)->vec3<f32> {
 let size=vec2<f32>(textureDimensions(input_texture));
 let pos=uv*size-0.5;
 let base=floor(pos);
 let s=pos-base;
 // In 1D, 0.25*T(u-1/N) + 0.5*T(u) + 0.25*T(u+1/N) expands over texels
 // (i-1, i, i+1, i+2) with weights (0.25-0.25s, 0.5-0.25s, 0.25+0.25s, 0.25s).
 // Grouping (i-1, i) and (i+1, i+2) preserves ClampToEdge borders identically.
 let w0=0.75-0.5*s;
 let w1=1.0-w0;
 let u0=(base-0.5+(0.5-0.25*s)/w0)/size;
 let u1=(base+1.5+(0.25*s)/w1)/size;
 let t00=textureSampleLevel(input_texture,input_sampler,vec2(u0.x,u0.y),0.).rgb;
 let t10=textureSampleLevel(input_texture,input_sampler,vec2(u1.x,u0.y),0.).rgb;
 let t01=textureSampleLevel(input_texture,input_sampler,vec2(u0.x,u1.y),0.).rgb;
 let t11=textureSampleLevel(input_texture,input_sampler,vec2(u1.x,u1.y),0.).rgb;
 return (t00*w0.x+t10*w1.x)*w0.y+(t01*w0.x+t11*w1.x)*w1.y;
}
