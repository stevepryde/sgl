struct ShaderParams { state:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
    var o=s;
    let q=c.position.xy+c.position.z*vec2f(.64,.46);
    let wash=noise(q*3.);
    let grain=noise(q*vec2f(19.,42.)+wash*1.5);
    let albedo=s.base_color.rgb*(.81+.2*grain+.15*wash);
    o.base_color=vec4f(albedo*vec3f(1.05,1.,.96),1.);
    o.emission+=albedo*vec3f(.14,.176,.29);
    o.specular*=.42;
    let kind=p.state.x;
    if kind==1. {
        o.base_color=vec4f(mix(albedo,vec3f(.15,.34,.56),.44),1.);
        o.emission+=vec3f(.064,.11,.16);
    }
    return o;
}
