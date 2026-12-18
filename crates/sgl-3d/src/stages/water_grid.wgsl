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
@group(0) @binding(3) var<storage,read> obstacles:array<u32>;

fn index_of(p:vec2u)->u32 {
    return p.x+p.y*step_data.side;
}

fn closed(p:vec2u)->bool {
    if any(p>=vec2u(step_data.side)) { return true; }
    let i=index_of(p);
    return step_data.masked!=0u && (obstacles[i/32u] & (1u<<(i%32u)))!=0u;
}

