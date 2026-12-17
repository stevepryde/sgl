struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
    var out=v;
    let point=(ctx.model*vec4f(v.position,1.)).xyz;
    let wave=shader_vertex_0(ctx,point,v.uv.x);
    out.position+=wave.displacement;
    out.custom=vec4f(point,0.);
    return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
    var out=s;
    // The mesh can become coarse well before the image does. At grazing
    // angles the long axis of the pixel is the limiting interval.
    let point=ctx.custom.xyz;
    let spacing=max(length(dpdx(point)),length(dpdy(point)));
    let wave=shader_input_0(point,spacing);
    out.normal=wave.normal;
    out.base_color=vec4f(mix(s.base_color.rgb,vec3f(0.85),wave.foam),1.);
    out.roughness=mix(s.roughness,0.7,wave.foam);
    return out;
}
