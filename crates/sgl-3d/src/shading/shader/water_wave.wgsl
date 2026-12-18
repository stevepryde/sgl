// At a grid vertex, combine (height, -dh/dx, -dh/dz, foam) from both
// sources. edge is the distance to an open rim in cells, negative outside.
// A two-cell transition leaves a full interval between endpoint samples.
// Negative shore denotes no mask. Never extrapolate a cliff offshore.
fn sgl_water_wave(local:vec4f, sea:vec4f, edge:f32, shore:f32, spacing:f32)->vec4f {
    let influence=smoothstep(.5,2.5,edge);
    let wet=select(1.,smoothstep(0.,2.*spacing,shore),shore>=0.);
    let damping=mix(1.,wet,influence);
    let breaker=select(0.,influence*(1.-wet),shore>0.);
    let foam=max(breaker,max(local.w*influence,sea.w)*damping);
    return vec4f((sea.xyz+local.xyz*influence)*damping,foam);
}
