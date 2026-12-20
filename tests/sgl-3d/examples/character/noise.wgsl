fn hash2(x:vec2f)->f32 {
    var q=fract(vec3f(x.xyx)*vec3f(.1031,.103,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
fn noise(x:vec2f)->f32 {
    let f=fract(x);
    let t=f*f*(3.-2.*f);
    let p=floor(x);
    return mix(mix(hash2(p),hash2(p+vec2f(1.,0.)),t.x),
               mix(hash2(p+vec2f(0.,1.)),hash2(p+vec2f(1.)),t.x),t.y);
}
fn clouds(q:vec2f)->f32 {
    var p=q;
    var f=0.;
    var w=.5;
    for(var j=0;j<6;j++){
        f+=w*noise(p);
        p=mat2x2f(1.74,1.09,-1.09,1.74)*p+vec2f(12.,4.);
        w*=.51;
    }
    return f;
}
