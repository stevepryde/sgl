// Spatial SSAA after three.js r187 (MIT), SSAARenderPass.js. Keep the
// equal-weight mean in f32. Identical samples have exactly zero residual,
// even at the largest half-float and the maximum shutter budget.
@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;

struct Sample {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) index: u32,
}

@vertex fn sample_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> Sample {
    return Sample(fullscreen_position(fullscreen_corner(vertex)), index);
}

fn update_mean(prior: vec3<f32>, current: vec3<f32>, count: u32) -> vec3<f32> {
    return prior + (current - prior) / f32(count);
}

fn mean(input: Sample) -> vec3<f32> {
    let pixel = vec2<i32>(input.position.xy);
    let current = finite_scene_color(textureLoad(scene, pixel, 0)).rgb;
    if input.index == 0u {
        return current;
    }
    return update_mean(textureLoad(previous, pixel, 0).rgb, current, input.index + 1u);
}

@fragment fn accumulate(input: Sample) -> @location(0) vec4<f32> {
    return vec4(mean(input), 1.);
}

@fragment fn resolve(input: Sample) -> @location(0) vec4<f32> {
    return finite_scene_color(vec4(mean(input), 1.));
}
