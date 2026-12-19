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

@group(2) @binding(5) var<uniform> appearance:ParticleAppearance;

fn place_particle(p:Particle,t:f32,corner:vec2f,uv:vec2f,rgb:vec3f)->ParticleFragment {
 var alpha=sparks.color.a;
 if sparks.fade_in>0. {
  alpha*=smoothstep(0.,sparks.fade_in,t);
 }
 if sparks.fade_out>0. {
  alpha*=smoothstep(0.,sparks.fade_out,1.-t);
 }
 let center=sparks.origin+p.position;
 let axes=sprite_axes(view.view,vec3f(0.));
 let size=sparks.size*mix(sparks.size_scale.x,sparks.size_scale.y,t)*p.size_factor;
 let position=center+size*(axes.right*corner.x+axes.up*corner.y);
 var o:ParticleFragment;
 o.clip=view.view_projection*vec4(position,1.);
 o.uv=uv;
 o.color=vec4f(rgb,alpha);
 o.soft_distance=sparks.soft_distance;
 o.view_depth=-(view.view*vec4(position,1.)).z;
 return o;
}

@vertex fn particle_vs(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->ParticleFragment {
 let p=live.particles[visible[instance]];
 let t=clamp(p.age/sparks.lifetime,0.,1.);
 let corner=sprite_quad_corner(vertex);
 return place_particle(p,t,corner,corner_uv(corner),sparks.color.rgb*bitcast<f32>(p.appearance));
}

fn flipbook_cell(t:f32,count:u32)->u32 {
 // Compute floor(t * count) from IEEE-754 bits so grids above 2^24
 // cells stay exact and WGSL's finite-math rules cannot bypass guards.
 let bits=bitcast<u32>(t);
 if count<=1u||(bits&0x80000000u)!=0u||(bits&0x7fffffffu)>0x7f800000u {
  return 0u;
 }
 let exp=(bits>>23u)&0xffu;
 if exp>=127u {
  return count-1u;
 }
 if exp<95u {
  return 0u;
 }
 let m=(bits&0x7fffffu)|0x800000u;
 let shift=150u-exp;
 let c_lo=count&0xffffu;
 let c_hi=count>>16u;
 let m_lo=m&0xffffu;
 let m_hi=m>>16u;
 let p0=c_lo*m_lo;
 let p1=c_lo*m_hi;
 let p2=c_hi*m_lo;
 let p3=c_hi*m_hi;
 let mid=(p0>>16u)+(p1&0xffffu)+(p2&0xffffu);
 let prod_lo=(p0&0xffffu)|((mid&0xffffu)<<16u);
 let prod_hi=(mid>>16u)+(p1>>16u)+(p2>>16u)+p3;
 if shift>=32u {
  return min(prod_hi>>(shift-32u),count-1u);
 }
 return min((prod_hi<<(32u-shift))|(prod_lo>>shift),count-1u);
}

fn animated_particle(p:Particle,vertex:u32,dimensions:vec2u)->ParticleFragment {
 let t=clamp(p.age/sparks.lifetime,0.,1.);
 let corner=sprite_quad_corner(vertex);
 var uv=corner_uv(corner);
 let word=particle_words(p.appearance);
 let brightness=particle_brightness(p.appearance,sparks.brightness_jitter);
 let angle=appearance.rotation+variation(word+0x40000000u)*appearance.rotation_jitter;
 let spin=appearance.angular_velocity+variation(word+0x80000000u)*appearance.angular_velocity_jitter;
 if appearance.atlas_mode!=0u {
  let grid=vec2u(appearance.columns,appearance.rows);
  let count=grid.x*grid.y;
  var cell=flipbook_cell(t,count);
  if appearance.atlas_mode==RANDOM_CELL {
   cell=particle_random(word+0xc0000000u)%count;
  }
  let origin=vec2u(cell%grid.x,cell/grid.x);
  // Both factors are at most the device texture limit (16384 on the
  // largest supported grid). Keep products exact past f32's 24 bits.
  let first=origin*dimensions/grid;
  let end=(origin+1u)*dimensions/grid;
  let low=(vec2f(first)+.5)/vec2f(dimensions);
  let high=(vec2f(end-1u)+.5)/vec2f(dimensions);
  uv=mix(low,high,uv);
 }
 let rgb=mix(sparks.color.rgb,appearance.color_end,t)*brightness;
 return place_particle(p,t,rotate_corner(corner,angle+spin*p.age),uv,rgb);
}

@vertex fn particle_image_vs(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->ParticleFragment {
 return animated_particle(live.particles[visible[instance]],vertex,textureDimensions(particle_image,0));
}
@vertex fn particle_orb_vs(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->ParticleFragment {
 return animated_particle(live.particles[visible[instance]],vertex,vec2u(1u));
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
 let a=texel.a*soft_fade(effect_depth,i.clip,i.view_depth,i.soft_distance);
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

@group(1) @binding(1) var effect_depth:texture_depth_2d;
