struct SkyLayerParams { opacity:f32 }
// Overlapping towers at two depths. Each puff has a ragged sunlit lip,
// rounded shoulder and a cooler, flatter underside.
fn cumulus(under:vec3f,uv:vec2f,period:f32,seed:f32)->vec3f {
    let grain=clouds(vec2f(uv.x-period*floor(uv.x/period),uv.y)*4.5+seed);
    let q=uv+vec2f(.125,.105)*(grain-.5);
    var sky=under;
    for(var i=-1;i<=1;i++){
        let cell=floor(q.x)+f32(i);
        let wcell=cell-period*floor(cell/period);
        let h=.16+.45*hash2(vec2f(wcell,seed));
        for(var j=0;j<7;j++){
            let k=vec2f(wcell+seed,f32(j));
            let x=.47+.68*(hash2(k)-.5);
            let y=h*(.24+.76*hash2(k+2.));
            let radius=.13+.166*hash2(k+5.);
            let d=(q-vec2f(cell+x,y))*vec2f(.92,1.12)/radius;
            let r=length(d);
            let sun=.39*d.x+.84*d.y+.34*sqrt(max(0.,1.-r*r))+.48*(grain-.5);
            let light=.5*smoothstep(-.47,.68,sun)+.5*smoothstep(.29,.47,sun);
            let color=(.83+.24*grain)*mix(vec3f(.38,.57,.89),vec3f(1.18,1.15,1.06),light);
            let rim=smoothstep(.81,.98,r)*smoothstep(.13,.62,sun);
            sky=mix(sky,color+rim*vec3f(.73,.68,.52),1.-smoothstep(.98,1.013,r));
        }
    }
    return sky;
}
fn sky_layer(base:vec3f,c:SkyLayerContext,p:SkyLayerParams)->vec3f {
    let ray=c.ray_dir;
    let y=max(ray.y,0.);
    let az=atan2(ray.x,-ray.z)/6.2831853+.5;
    let blue=mix(vec3f(.47,.82,1.24),vec3f(.034,.29,.76),smoothstep(.035,.375,y));
    let high=cumulus(blue,vec2f(az*12.+c.time*.006,y*1.98-.13),12.,8.);
    let low=cumulus(high,vec2f(az*24.+c.time*.016,y*3.83-.42),24.,4.);
    return mix(blue,low,p.opacity*(1.-smoothstep(.52,.84,y)));
}
