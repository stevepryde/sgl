// The static mesh has a vertex at each cell centre. SGL supplies both
// the finished and new surface for the motion pass through the same call.
struct ShaderParams { grid:vec4f }

fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
    let at=v.uv*p.grid.x;
    let sides=min(at,p.grid.x-at);
    let edge=min(sides.x,sides.y);
    let point=(ctx.model*vec4f(v.position,1.)).xyz;
    let ocean=shader_vertex_1(ctx,point,p.grid.y);
    let sea=vec4f(ocean.displacement.y,-ocean.slope,ocean.foam);
    var wave=sea;
    if edge>0. {
        let cell=vec2u(at);
        let local=shader_vertex_0(ctx,cell.y*u32(p.grid.x)+cell.x);
        let shore=shader_vertex_2(ctx,cell).x;
        wave=sgl_water_wave(local,sea,edge,shore,p.grid.y);
    }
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
