// A ray's kinds of instance, as bits: the instance BVHs the walk takes
// and the mobility bits of a TLAS mask (`scene::rays::acceleration`,
// `MASK_STATIC` and `MASK_MOVING`). Only scene_hardware_trace maps them
// to the directional caster bits.
const SCENE_KIND_STATIC:u32=1u;
const SCENE_KIND_MOVING:u32=2u;
const SCENE_KIND_DDGI:u32=16u;
const SCENE_KINDS_ALL:u32=SCENE_KIND_STATIC|SCENE_KIND_MOVING;

// Only observed entry points consume this invocation's counters. The
// ordinary pipelines specialise away every update.
override ray_observation_enabled:bool=false;
struct SceneRayWork {
 rays:u32,
 hardware_queries:u32,
 rejected_hits:u32,
 retries:u32,
 candidates:u32,
 confirmed:u32,
 hardware_exhausted:u32,
 most_hardware_queries:u32,
 portable_queries:u32,
 visits:u32,
 walk_exhausted:u32,
 most_visits:u32,
}
var<private> scene_ray_work:SceneRayWork;

// All paths reject invalid rays before touching a structure. Each root
// supplies scene_trace_valid for the coverage of this frame.
fn scene_trace(ray:SceneRay,kinds:u32,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool)->RawSceneHit {
 if !scene_ray_valid(ray) {
  return RawSceneHit(vec4(0u),vec4(0.));
 }
 if ray_observation_enabled {
  scene_ray_work.rays+=1u;
 }
 return scene_trace_valid(ray,kinds,any_hit,receiver,sides,open_end);
}

// The nearest hit accepting `sides` (SCENE_SIDES_*).
fn scene_trace_nearest(ray:SceneRay,sides:u32)->RawSceneHit {
 return scene_trace(ray,SCENE_KINDS_ALL,false,vec2(0u),sides,false);
}

// Closed [t_min,t_max] visibility interval, blocked by the triangles whose
// `sides` (SCENE_SIDES_*) it accepts. Direction may be non-unit. Callers
// choose geometric ray-origin offsets and emitter endpoints; this adds no bias.
fn scene_segment_visible(origin:vec3<f32>,direction:vec3<f32>,t_min:f32,t_max:f32,sides:u32)->bool {
 let ray=SceneRay(vec4(origin,t_min),vec4(direction,t_max));
 return scene_trace(ray,SCENE_KINDS_ALL,true,vec2(0u),sides,false).intersection.x==0u;
}

// The nearest hit of either kind, leaving `receiver`, as raster sides it.
fn scene_trace_nearest_except_receiver(ray:SceneRay,receiver:vec2<u32>)->RawSceneHit {
 return scene_trace(ray,SCENE_KINDS_ALL,false,receiver,SCENE_SIDES_AS_RASTER,false);
}

// The nearest moving hit, leaving `receiver`, as raster sides it.
fn scene_trace_moving_except_receiver(ray:SceneRay,receiver:vec2<u32>)->RawSceneHit {
 return scene_trace(ray,SCENE_KIND_MOVING,false,receiver,SCENE_SIDES_AS_RASTER,false);
}

// Visibility to a moving hit needs only a static any-hit in [t_min,t_hit).
// Like Wicked's TraceRay_Any (raytracingHF.hlsli, revision
// 2ff1d9e7b36091d6edf9f823af77e6bc9af20e3b, MIT), stop on the first blocker.
fn scene_static_segment_visible_except_receiver(ray:SceneRay,receiver:vec2<u32>)->bool {
 return scene_trace(ray,SCENE_KIND_STATIC,true,receiver,SCENE_SIDES_AS_RASTER,true).intersection.x==0u;
}
