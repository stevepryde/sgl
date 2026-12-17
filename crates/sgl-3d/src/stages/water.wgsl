// Adapted from three.js r187 (7e89746, MIT, post/smaa/LICENSE-three.txt),
// examples/webgl_gpgpu_water.html: four-neighbour wave, cosine disturbance
// and height differences. Its half-neighbour-sum minus the older height is
// the undamped fixed Courant²=1/2 case. Factor the Laplacian into face
// gradients and divergence (Arakawa C grid, Arakawa & Lamb 1977) for
// constant-depth linear shallow water. No advection or moving shoreline.
// Apply time-based decay to both height and velocity so damping does not
// introduce a restoring force at zero wave number.
const MAX_IMPULSES:u32=12u; // One uniform slot. The host refuses longer lists.
struct WaterStep {
    start:vec2u,
    end:vec2u,
    side:u32,
    count:u32,
    masked:u32,
    foam:u32,
    spacing:f32,
    depth:f32,
    dt:f32,
    decay:f32,
    bound:f32,
    gravity:f32,
    pad1:u32,
    pad2:u32,
    impulses:array<vec4f,MAX_IMPULSES>,
}
@group(0) @binding(0) var<uniform> step_data:WaterStep;
@group(0) @binding(1) var<storage,read> state:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> result:array<vec4f>;
@group(0) @binding(3) var<storage,read> obstacles:array<u32>;

fn index_of(p:vec2u)->u32 {
    return p.x+p.y*step_data.side;
}

fn closed(p:vec2u)->bool {
    if any(p>=vec2u(step_data.side)) { return true; }
    let i=index_of(p);
    return step_data.masked!=0u && (obstacles[i/32u] & (1u<<(i%32u)))!=0u;
}

// Reflect by substituting the centre height and zero normal flow.
fn neighbour(p:vec2u,h:f32)->vec3f {
    if closed(p) { return vec3f(h,0.,0.); }
    return state[index_of(p)].xyz;
}

const X=vec2u(1,0);
const Z=vec2u(0,1);

@compute @workgroup_size(8,8)
fn advance(@builtin(global_invocation_id) tid:vec3u) {
    let p=step_data.start+tid.xy;
    if any(p>=step_data.end) || closed(p) { return; }
    let i=index_of(p);
    let cell=state[i].xyz;
    let left=neighbour(p-X,cell.x);
    let back=neighbour(p-Z,cell.x);
    let right=neighbour(p+X,cell.x);
    let front=neighbour(p+Z,cell.x);
    let scale=step_data.dt/step_data.spacing;
    let outgoing=cell.yz-step_data.gravity*scale*(vec2f(right.x,front.x)-cell.xx);
    let incoming=vec2f(left.y,back.z)-step_data.gravity*scale*(cell.xx-vec2f(left.x,back.x));
    let divergence=outgoing-incoming;
    var height=(cell.x-step_data.depth*scale*(divergence.x+divergence.y))*step_data.decay;
    for(var j=0u;j<MAX_IMPULSES;j++) {
        if j>=step_data.count { break; }
        let impulse=step_data.impulses[j];
        let distance_m=length((vec2f(p)+0.5)*step_data.spacing-impulse.xy);
        if distance_m<impulse.z {
            height+=0.5*impulse.w*(1.+cos(3.14159265*distance_m/impulse.z));
        }
    }
    result[i]=vec4f(clamp(height,-step_data.bound,step_data.bound),outgoing*step_data.decay,0.);
}

@compute @workgroup_size(8,8)
fn publish(@builtin(global_invocation_id) tid:vec3u) {
    let p=step_data.start+tid.xy;
    if any(p>=step_data.end) || closed(p) { return; }
    let i=index_of(p);
    let h=state[i].x;
    let minus=vec2f(neighbour(p-X,h).x,neighbour(p-Z,h).x);
    let plus=vec2f(neighbour(p+X,h).x,neighbour(p+Z,h).x);
    let slopes=(minus-plus)*(0.5/step_data.spacing);
    var foam=0.;
    if step_data.foam!=0u {
        let crest=vec2f(2.*h)-minus-plus;
        foam=clamp((crest.x+crest.y)/step_data.spacing,0.,1.);
    }
    result[i]=vec4f(h,slopes,foam);
}
