struct ShaderParams { state:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {
    var o=v;
    let world=(c.model*vec4f(v.position,1.)).xyz;
    let a=world.x*1.42+world.z*.74+c.time*2.7;
    let phase=a+c.instance.x+.61*sin(1.7*a+world.y*3.);
    let bend=v.color.g;
    let weight=select(bend,0.,p.state.x==0.);
    let flex=select(1.,1.32-.5*c.instance.z,c.instance.z>0.);
    let gust=(.058+.12*p.state.y)*weight*weight*flex;
    let sway=vec3f(-.5-.78*sin(phase),.17*cos(phase),.47*sin(a+.9))*gust;
    // Uniform scales vary across the patch. Invert the rotation only.
    let axes=mat3x3f(c.model[0].xyz,c.model[1].xyz,c.model[2].xyz);
    o.position+=transpose(axes)*sway/length(axes[0]);
    o.custom=v.color;
    o.color=vec4f(1.);
    return o;
}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
    var o=s;
    let kind=p.state.x;
    let tip=c.custom.r;
    var color=s.base_color.rgb;
    if kind==1. {
        let inner=vec3f(.51,.145,.33);
        let outer=vec3f(1.,.51,.58);
        let fleck=noise(c.position.xz*16.+c.position.y*9.);
        let light=smoothstep(.32,.94,tip+.14*(fleck-.5));
        color=mix(inner,outer,light)*(.69+.32*color+.14*fleck);
        o.emission=color*(.46+.58*light);
    }
    o.base_color=vec4f(color,1.);
    o.specular=.08;
    return o;
}
