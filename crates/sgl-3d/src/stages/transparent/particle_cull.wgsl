// One compacted draw per camera. Test the extent of the largest possible quad
// (params.max_size includes the diagonal for rotating images)
// against each homogeneous clip plane, including an oblique near plane.
@group(0) @binding(0) var<uniform> view:View;
@group(1) @binding(0) var<uniform> params:ParticleParams;
@group(1) @binding(1) var<storage,read> live:LiveParticles;
@group(1) @binding(2) var<storage,read_write> visible:array<u32>;
@group(1) @binding(3) var<storage,read_write> draw_args:array<atomic<u32>>;
override PARTICLE_LANES:u32;

@compute @workgroup_size(PARTICLE_LANES)
fn particle_cull(@builtin(global_invocation_id) id:vec3u) {
 if id.x>=live.count { return; }
 let center=view.view_projection*vec4(params.origin+live.particles[id.x].position,1.);
 let axes=sprite_axes(view.view,vec3f(0.));
 let x=view.view_projection*vec4(axes.right*params.max_size*0.5,0.);
 let y=view.view_projection*vec4(axes.up*params.max_size*0.5,0.);
 let radius=abs(x)+abs(y);
 let w=center.w+radius.w;
 if any(abs(center.xy)>vec2f(w)+radius.xy) || center.z+radius.z<0. || center.z-radius.z>w { return; }
 visible[atomicAdd(&draw_args[1],1u)]=id.x;
}
