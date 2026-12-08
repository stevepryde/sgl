// Bloom's upsample filter, which the chain's upsamples (bloom.wgsl), the
// tone map's composite (tone_map.wgsl) and local exposure's build
// (local_exposure_passes.wgsl) share. Ports Bevy 9d12036
// crates/bevy_post_process/src/bloom/bloom.wesl sample_input_3x3_tent,
// MIT OR Apache-2.0 (src/LICENSE-bevy.txt). Changes: the input and its
// linear sampler are parameters, sampled at level 0.

// [COD] slide 162.
fn sample_input_3x3_tent(input_texture:texture_2d<f32>,input_sampler:sampler,uv:vec2<f32>)->vec3<f32> {
 let frag_size=1./vec2<f32>(textureDimensions(input_texture));
 let x=frag_size.x;
 let y=frag_size.y;
 let a=textureSampleLevel(input_texture,input_sampler,vec2(uv.x-x,uv.y+y),0.).rgb;
 let b=textureSampleLevel(input_texture,input_sampler,vec2(uv.x,uv.y+y),0.).rgb;
 let c=textureSampleLevel(input_texture,input_sampler,vec2(uv.x+x,uv.y+y),0.).rgb;
 let d=textureSampleLevel(input_texture,input_sampler,vec2(uv.x-x,uv.y),0.).rgb;
 let e=textureSampleLevel(input_texture,input_sampler,uv,0.).rgb;
 let f=textureSampleLevel(input_texture,input_sampler,vec2(uv.x+x,uv.y),0.).rgb;
 let g=textureSampleLevel(input_texture,input_sampler,vec2(uv.x-x,uv.y-y),0.).rgb;
 let h=textureSampleLevel(input_texture,input_sampler,vec2(uv.x,uv.y-y),0.).rgb;
 let i=textureSampleLevel(input_texture,input_sampler,vec2(uv.x+x,uv.y-y),0.).rgb;
 var sample=e*.25;
 sample+=(b+d+f+h)*.125;
 sample+=(a+c+g+i)*.0625;
 return sample;
}
