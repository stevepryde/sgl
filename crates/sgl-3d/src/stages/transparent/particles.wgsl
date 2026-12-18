// D-238. Sprite UVs, fog and coverage masks follow sprites.wgsl.
// Only image entry points use a texture or sampler.
@group(2) @binding(0) var<uniform> sparks:ParticleParams;
@group(2) @binding(1) var<storage,read> live:LiveParticles;
@group(2) @binding(2) var<storage,read> visible:array<u32>;
@group(2) @binding(3) var particle_image:texture_2d<f32>;
@group(2) @binding(4) var particle_sampler:sampler;
override particle_blended:bool=false;

struct ParticleFragment {
 @builtin(position) clip:vec4f,
 @location(0) uv:vec2f,
 @location(1) color:vec4f,
 @location(2) view_depth:f32,
 @location(3) @interpolate(flat) soft_distance:f32,
}

@vertex fn particle_vs(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->ParticleFragment {
 let p=live.particles[visible[instance]];
 let t=clamp(p.age/sparks.lifetime,0.,1.);
 var alpha=sparks.color.a;
 if sparks.fade_in>0. {
  alpha*=smoothstep(0.,sparks.fade_in,t);
 }
 if sparks.fade_out>0. {
  alpha*=smoothstep(0.,sparks.fade_out,1.-t);
 }
 let center=sparks.origin+p.position;
 let axes=sprite_axes(view.view,vec3f(0.));
 let corner=sprite_quad_corner(vertex);
 let size=sparks.size*mix(sparks.size_scale.x,sparks.size_scale.y,t)*p.size_factor;
 let position=center+size*(axes.right*corner.x+axes.up*corner.y);
 var o:ParticleFragment;
 o.clip=view.view_projection*vec4(position,1.);
 o.uv=vec2f(corner.x+.5,.5-corner.y);
 o.color=vec4f(sparks.color.rgb*p.brightness,alpha);
 o.soft_distance=sparks.soft_distance;
 o.view_depth=-(view.view*vec4(position,1.)).z;
 return o;
}

fn orb(i:ParticleFragment)->vec4f {
 let offset=i.uv*2.-1.;
 // Compact quadratic kernel in squared radius. The value and slope
 // both reach zero at the circle, including every corner of the quad.
 let core=max(0.,1.-dot(offset,offset));
 return vec4f(i.color.rgb,i.color.a*core*core);
}
fn particle_texel(i:ParticleFragment)->vec4f {
 return textureSample(particle_image,particle_sampler,i.uv)*i.color;
}
fn shade_particle(i:ParticleFragment,texel:vec4f)->vec4f {
 let a=texel.a*soft_fade(i.clip,i.view_depth,i.soft_distance);
 if particle_blended {
  return vec4f(frame_fog(texel.rgb,i.clip.xy,i.view_depth)*a,a);
 }
 return vec4f(frame_fog_premultiplied(texel.rgb,vec3f(0.),i.clip.xy,i.view_depth),a);
}
struct ParticleMasked {
 @location(0) color:vec4f,
 @location(1) reactive:vec4f,
 @location(2) composition:f32,
}
fn particle_masks(color:vec4f)->ParticleMasked {
 return ParticleMasked(color,temporal_reactive(color.a),color.a);
}
@fragment fn orb_fs(i:ParticleFragment)->@location(0) vec4f {
 return shade_particle(i,orb(i));
}
@fragment fn orb_masked_fs(i:ParticleFragment)->ParticleMasked {
 return particle_masks(shade_particle(i,orb(i)));
}
@fragment fn orb_depth_fs(i:ParticleFragment) {
 if orb(i).a<=0. {discard;}
}
@fragment fn image_fs(i:ParticleFragment)->@location(0) vec4f {
 return shade_particle(i,particle_texel(i));
}
@fragment fn image_masked_fs(i:ParticleFragment)->ParticleMasked {
 return particle_masks(shade_particle(i,particle_texel(i)));
}
@fragment fn image_depth_fs(i:ParticleFragment) {
 if particle_texel(i).a<=0. {discard;}
}
