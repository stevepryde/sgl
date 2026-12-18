// The static mesh has a vertex at each cell centre. SGL supplies both
// the finished and new surface for the motion pass through the same call.
struct ShaderParams { grid:vec4f }

fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
    let cell=vec2u(v.uv*p.grid.x);
    let local=shader_vertex_0(ctx,cell.y*u32(p.grid.x)+cell.x);
    let shore=shader_vertex_1(ctx,cell).x;
    let wave=sgl_water_wave(local,vec4f(0.),3.,shore,p.grid.y);
    var out=v;
    out.position.y+=wave.x;
    out.normal=normalize(vec3f(wave.y,1.,wave.z));
    out.custom.x=wave.w;
    return out;
}

fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
    var out=s;
    let foam=ctx.custom.x;
    out.base_color=vec4f(mix(vec3f(0.03,0.24,0.27),vec3f(1.),foam),1.);
    out.transmission=1.-foam;
    out.roughness=mix(s.roughness,0.65,foam);
    return out;
}
