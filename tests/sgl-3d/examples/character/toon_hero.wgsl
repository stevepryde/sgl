struct ShaderParams { wash:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
    var o=s;
    if p.wash.w==2. {
        o.emission=vec3f(.12,2.7,3.1)*(1.+1.8*c.instance.x);
        return o;
    }
    if p.wash.w==4. {
        // Twin iris islands share a small sun glint, just below the upper lid.
        let uv=vec2f(fract(c.uv.x*2.)-.42,c.uv.y-.46);
        let spot=1.-smoothstep(.019,.043,length(uv+.018*c.view.xy));
        o.emission=s.base_color.rgb*p.wash.rgb+vec3f(1.,.97,.85)*spot;
        return o;
    }
    if p.wash.w==3. {
        // Painted lashes and irises retain the texture's original cutout.
        o.emission=p.wash.rgb*(.75+.5*max(dot(c.sun_dir,s.normal),0.));
        return o;
    }
    let brush=noise(c.uv*vec2f(196.,331.))-.5;
    let pigment=s.base_color.rgb*(1.+.035*brush);
    o.base_color=vec4f(pigment,s.base_color.a);
    o.emission=pigment*p.wash.rgb;
    if p.wash.w==1. {
        // A narrow broken band across the curve of the crown.
        let arc=abs(s.normal.y-.43-.14*c.view.y+.065*brush);
        let silk=(1.-smoothstep(.018,.094,arc))*smoothstep(.05,.78,dot(s.normal,c.view));
        o.emission+=vec3f(.022,.102,.115)*silk;
    }
    return o;
}
