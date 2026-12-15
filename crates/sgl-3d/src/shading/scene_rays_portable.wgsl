// All instances are in the portable BVHs.
fn scene_trace_valid(ray:SceneRay,kinds:u32,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool)->RawSceneHit {
 return scene_walk(ray,kinds,any_hit,receiver,sides,open_end,RawSceneHit(vec4(0u),vec4(0.)));
}
