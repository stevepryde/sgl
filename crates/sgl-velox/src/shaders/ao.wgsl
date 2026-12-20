// SPDX-License-Identifier: MIT OR Apache-2.0
fn interleaved_gradient_noise(p: vec2f) -> f32 {
    let magic = vec3f(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(p, magic.xy)));
}
// Two slices, with three samples in each direction (12 depth samples per pixel).
const AO_DIRECTIONS=2u;
const AO_STEPS=3u;
fn horizons(px:vec2f,z0:f32,p0:vec3f,n0:vec3f)->f32{
    let dims=vec2u(cam.viewport.xy);
    let v0 = normalize(-p0);

    // 1. Multi-Scale Horizon-Based GTAO (radius = 1.12 m, 2 directions x 3 steps)
    var ao = 1.0;
    if z0 < 75.0 {
        let radius_m = 1.12;
        // Screen-space pixel radius corresponding to radius_m at depth z0
        let screen_r = clamp(radius_m * cam.up.w * cam.viewport.y * 0.5 / max(z0, 0.25), 4.0, 48.0);
        let noise = interleaved_gradient_noise(px);
        let step_jitter = interleaved_gradient_noise(px + vec2f(17.0, 31.0));


        var vis_sum = 0.0;

        for (var dir_i = 0u; dir_i < AO_DIRECTIONS; dir_i++) {
            let angle = (f32(dir_i) + noise) * (PI / f32(AO_DIRECTIONS));
            let dir_px = vec2f(cos(angle), sin(angle));
            // Compute slice normal in world space
            let tangent_w = vec3f(dir_px.x,-dir_px.y,0.);
            let slice_n = normalize(cross(tangent_w, v0));
            let proj_n = n0 - slice_n * dot(n0, slice_n);
            let proj_n_len = length(proj_n);
            if proj_n_len < 1e-4 {
                vis_sum += 1.0;
                continue;
            }
            let cos_n = clamp(dot(proj_n, v0) / proj_n_len, -1.0, 1.0);
            let proj_t = cross(v0, slice_n);
            let n_angle = sign(dot(proj_n, proj_t)) * acos(cos_n);

            var h_pos = -1.0;
            var h_neg = -1.0;

            for (var s = 1u; s <= AO_STEPS; s++) {
                // Quadratic step distribution concentrates samples near crevices (contact detail!)
                let frac = (f32(s) - 0.35 + 0.5 * step_jitter) / f32(AO_STEPS);
                let step_px = max(1.5, frac * frac * screen_r);

                let offset = dir_px * step_px;
                h_pos = max(h_pos, horizon_sample(px+offset, p0, v0, dims,step_px));
                h_neg = max(h_neg, horizon_sample(px-offset, p0, v0, dims,step_px));
            }

            let h1 = n_angle + max(-acos(clamp(h_neg, -1.0, 1.0)) - n_angle, -PI * 0.5);
            let h2 = n_angle + min(acos(clamp(h_pos, -1.0, 1.0)) - n_angle, PI * 0.5);
            let i1 = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin(n_angle);
            let i2 = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin(n_angle);
            vis_sum += proj_n_len * 0.25 * (i1 + i2);
        }

        ao = saturate(vis_sum / f32(AO_DIRECTIONS));
        // Slight contrast curve for rich architectural crevice & furniture grounding
        ao = pow(ao, 1.05);
        // Smooth distance fade beyond 55m
        ao = mix(ao, 1.0, smoothstep(50.0, 72.0, z0));
    }

    return ao;
}
fn horizon_sample(px:vec2f, origin:vec3f, view:vec3f, dims:vec2u, step_px:f32)->f32 {
    let q = clamp(vec2i(px), vec2i(0), vec2i(dims)-1);
    let z=textureLoad(scene,q,0).a;
    let ray=vec3f(((vec2f(q)+0.5)*cam.viewport.zw*2.-1.)/vec2f(cam.right.w,-cam.up.w),1.);
    let delta = ray*z - origin;
    let d2 = dot(delta,delta);
    let cosine = dot(delta,view) * inverseSqrt(max(d2,1e-5));
    // 1.12 m radius, same distance and thickness attenuation as the control.
    let falloff = saturate(1.0 - d2 / (1.12*1.12));
    let thick = saturate((1.17 - sqrt(d2)) / 0.325);
    return select(-1.0,mix(-1.0,cosine,falloff*thick),d2>1e-5);
}
fn view_pos(q:vec2i)->vec3f{
 let p=clamp(q,vec2i(0),vec2i(cam.viewport.xy)-1);
 let ndc=((vec2f(p)+.5)*cam.viewport.zw*2.-1.)/vec2f(cam.right.w,-cam.up.w);
 return vec3f(ndc,1.)*textureLoad(scene,p,0).a;
}
fn nearer(a:vec3f,b:vec3f)->vec3f{return select(a,b,abs(b.z)<abs(a.z));}
struct EffectContext{eye:vec3f,ray:vec3f,distance:f32,time:f32,pixel:vec2f}
@fragment fn gtao(s:Screen)->@location(0) vec4f{
 let q=vec2i(s.uv*cam.viewport.xy);
 let p=view_pos(q);
 let x=vec2i(2,0);let y=vec2i(0,2);
 let dx=nearer(view_pos(q+x)-p,p-view_pos(q-x));
 let dy=nearer(view_pos(q+y)-p,p-view_pos(q-y));
 let n=normalize(cross(dx,dy)+vec3f(0.,0.,-.0000001));
 let ao=horizons(vec2f(q)+.5,p.z,p,n);
 let ctx=EffectContext(cam.eye.xyz,normalize(direction(s.uv)),length(p),cam.eye.w,s.pos.xy);
 return vec4f(atmosphere(ctx),ao);
}
fn meniscus(uv:vec2f,c:vec3f)->vec3f{
 let wet=1.-smoothstep(.06,.24,abs(cam.eye.y));
 if wet<=0.{return c;}
 let p=cam.eye.xyz+direction(uv)*cam.fwd.w;
 let t=cam.eye.w;
 let h=p.y-wave(p.xz).x;
 let q=uv*vec2f(81.,128.)+vec2f(t*.91,-t*.57);
 let grit=noise(q*2.6);
 let ripple=noise(q);
 let width=.009+.006*ripple;
 let film=wet*(1.-smoothstep(.002,width,abs(h+.003)));
 let bend=film*vec2f((grit-.5)*.015,.019+.015*ripple);
 let color=textureSampleLevel(scene,linear,uv+bend,0.).rgb;
 let glint=pow(grit,8.)*smoothstep(.54,.93,ripple+.21*grit);
 let rim=exp(-440.*abs(h-.003));
 let glass=mix(c,color,.82)*vec3f(.24,.86,.74)+vec3f(.014,.099,.084)*ripple+vec3f(.72,.96,.99)*(3.9*glint+.53*rim);
 return mix(c,glass,film);
}
@fragment fn compose(s:Screen)->@location(0) vec4f{
 let uv=s.uv;
 let raw=textureSampleLevel(scene,linear,uv,0.);
 let ray=direction(uv);
 let fx=textureSampleLevel(mist,linear,uv,0.);
 let e=cam.viewport.zw;
 let around=textureSampleLevel(mist,linear,uv+e,0.).a+textureSampleLevel(mist,linear,uv-e,0.).a+
 textureSampleLevel(mist,linear,uv+vec2f(e.x,-e.y),0.).a+textureSampleLevel(mist,linear,uv+vec2f(-e.x,e.y),0.).a;
 let ao=mix(1.,(fx.a+around)*.2,.76);
 var c=raw.rgb*ao;
 if HAS_WATER && cam.eye.y<.3{
  let p=cam.eye.xyz+ray*cam.fwd.w;
  let wet=1.-smoothstep(-.009,.009,p.y-wave(p.xz).x);
  c=mix(c,medium(c,raw.a*length(ray)),wet);
  c=meniscus(uv,c);
 }
 return vec4f((c+fx.rgb)*(1.-.51*dot(uv-.5,uv-.5)),1.);
}
