struct GlowParams { scroll: vec2f }

fn glow_fragment(color: vec4f, ctx: GlowContext, params: GlowParams) -> vec4f {
    let uv = ctx.uv + params.scroll * ctx.time;
    let brush = 0.5 + 0.5 * sin(uv.x * 12.);
    return vec4f(color.rgb, color.a * brush);
}
