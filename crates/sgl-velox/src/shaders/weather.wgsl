// Adapted from sgl-tech Thalassa, MIT, Copyright (c) 2026 Steve Pryde.
// See THIRD_PARTY_NOTICES.txt.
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
// Six noise octaves and eleven capillary bands cover the resolvable spectrum.
const CLOUD_OCTAVES=6;
const RIPPLE_BANDS=11u;
fn clouds(q:vec2f)->f32 {
    var p=q;
    var f=0.;
    var w=.5;
    for(var j=0;j<CLOUD_OCTAVES;j++){
        f+=w*noise(p);
        p=mat2x2f(1.74,1.09,-1.09,1.74)*p+vec2f(12.,4.);
        w*=.51;
    }
    return f;
}
fn caustic_lines(pos:vec3f,time:f32)->f32 {
    let q=pos.xz*1.21+pos.y*vec2f(.41,.31);
    let t=time*.36;
    let x=q+.69*vec2f(noise(q+t),noise(q.yx-t))+.08*vec2f(noise(4.2*q-t),noise(5.*q.yx+t));
    let z=sin(x.x*5.+t)+sin(4.6*x.y-t)+sin(5.4*(x.x+x.y)+t);
    let fold=sin(8.2*x.x-3.1*x.y-t)+cos(6.3*x.y+2.7*x.x+t);
    return exp(-7.*abs(z))*(.62+.38*cos(fold))+.42*exp(-9.*abs(fold));
}
// XY is the resolved slope. Z is the missing mean square slope of
// the filtered cosines, whose full-cycle mean square is one half.
fn ripples(x:vec2f,t:f32,pixel:f32)->vec3f {
    var variance=0.;
    var ripple=vec2f(0.);
    for (var i=0u;i<RIPPLE_BANDS;i++){
        let a=2.4*f32(i);
        let d=vec2f(cos(a),sin(a));
        let k=1.43*exp2(.58*f32(i));
        let crest=k*dot(x,d)+t*sqrt(9.81*k)+.71*sin(dot(x,d.yx)*k*.37+t*.52);
        let amplitude=.014-.009*smoothstep(28.,137.,k);
        let resolved=1.-smoothstep(1.1,3.14,k*pixel);
        ripple+=d*cos(crest)*amplitude*resolved;
        variance+=.5*amplitude*amplitude*(1.-resolved*resolved);
    }
    return vec3f(ripple,variance);
}
