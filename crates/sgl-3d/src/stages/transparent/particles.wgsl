// Instance indices from particle_cull. Use glow's complete fragment path.
@group(2) @binding(0) var<uniform> sparks:ParticleParams;
@group(2) @binding(1) var<storage,read> live:LiveParticles;
@group(2) @binding(2) var<storage,read> visible:array<u32>;

@vertex fn particle_vs(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->Glow {
 let center=sparks.origin+live.particles[visible[instance]].position;
 let axes=sprite_axes(view.view,vec3f(0.));
 let corner=sprite_quad_corner(vertex)*sparks.size;
 let position=center+axes.right*corner.x+axes.up*corner.y;
 var o:Glow;
 o.clip=view.view_projection*vec4(position,1.);
 o.color=sparks.color;
 o.soft_distance=sparks.soft_distance;
 o.view_depth=-(view.view*vec4(position,1.)).z;
 return o;
}
