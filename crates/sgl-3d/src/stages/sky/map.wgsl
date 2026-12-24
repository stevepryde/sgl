// Prepared maps already contain the cosine convolution. Project its six
// axes with the current map rotation, applying intensity at the receiver.
@group(1) @binding(0) var<storage,read_write> axes:array<vec4<f32>,6>;
@compute @workgroup_size(6)
fn map_axes(@builtin(local_invocation_index) f:u32){
 var n=vec3(0.);
 n[f/2u]=select(1.,-1.,f%2u!=0u);
 let d=pmrem_direction(n,frame.diffuse_environment_yaw);
 axes[f]=vec4(pmrem_sample(environment_map,environment_sampler,d,1.),0.);
}
