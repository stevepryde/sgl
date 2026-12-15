// With complete coverage, the TLAS result (a miss on exhaustion) is final.
fn scene_trace_valid(ray:SceneRay,kinds:u32,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool)->RawSceneHit {
 var steps=0u;
 return scene_hardware_trace(ray,kinds,any_hit,receiver,sides,open_end,&steps);
}
