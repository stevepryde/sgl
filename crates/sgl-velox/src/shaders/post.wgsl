// SPDX-License-Identifier: MIT OR Apache-2.0

@group(0) @binding(14) var src_tex: texture_2d<f32>;
@group(0) @binding(15) var bloom_tex: texture_2d<f32>;
@group(0) @binding(16) var lin_sampler: sampler;

fn luma_rec709(c:vec3f)->f32{return dot(c,vec3f(.2126,.7152,.0722));}
fn karis_weight(c: vec3f) -> f32 {
    return 1.0 / (1.0 + luma_rec709(c));
}

fn finite_rgb(c: vec3f) -> vec3f {
    let ok = vec3<bool>(
        (bitcast<u32>(c.r) & 0x7f800000u) != 0x7f800000u,
        (bitcast<u32>(c.g) & 0x7f800000u) != 0x7f800000u,
        (bitcast<u32>(c.b) & 0x7f800000u) != 0x7f800000u,
    );
    return clamp(select(vec3f(0.0), c, ok), vec3f(0.0), vec3f(65000.0));
}
fn soft_threshold(c_in: vec3f, threshold: f32, knee: f32) -> vec3f {
    let c = finite_rgb(c_in);
    let br = max(c.r, max(c.g, c.b));
    let rq = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let w = (rq * rq) / max(4.0 * knee, 1e-5);
    let contrib = max(w, br - threshold) / max(br, 1e-5);
    // Clamp extreme single-pixel specular spikes so bloom glows gently on lamps/bulbs
    return min(c * contrib, vec3f(6.0));
}
// Troy Sobotka AgX Filmic Tone Mapping (with subtle Punchy look)
fn agx_default_contrast_approx(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_tonemap(val: vec3f) -> vec3f {
    // Column-major AgX inset matrix (linear sRGB -> AgX working space)
    let agx_mat = mat3x3f(
        vec3f(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
        vec3f(0.0784335999999992, 0.878468636469772,  0.0784336),
        vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3f(
        vec3f( 1.19687900512017,   -0.0528968517574562, -0.0529716355144438),
        vec3f(-0.0980208811401368,  1.15190312990417,   -0.0980434501171241),
        vec3f(-0.0990297440797205, -0.0989611768448433,  1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var v = max(val, vec3f(1e-6));
    v = agx_mat * v;
    v = clamp(log2(max(v, vec3f(1e-6))), vec3f(min_ev), vec3f(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_default_contrast_approx(v);

    // AgX Punchy look
    let luma = dot(v, vec3f(0.2126, 0.7152, 0.0722));
    v = pow(max(v, vec3f(0.0)), vec3f(1.20));
    v = vec3f(luma) + (v - vec3f(luma)) * 1.32;

    v = agx_mat_inv * v;
    return saturate(v);
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// Preserve the Phase 10 RGB bloom kernel. Accumulate five log-luminance
// scales in spare alpha via Phase 11 tent upsampling and additive blending.
// Pass 1: Bright extraction + Karis-averaged 13-tap downsample (Jimenez 2014 Call of Duty bloom)
@fragment fn meter(s: Screen) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(src_tex));
    let uv = s.uv;

    let a = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-2.0,  2.0), 0.0).rgb, 1.25, 0.45);
    let b = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 0.0,  2.0), 0.0).rgb, 1.25, 0.45);
    let c = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 2.0,  2.0), 0.0).rgb, 1.25, 0.45);
    let d = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-2.0,  0.0), 0.0).rgb, 1.25, 0.45);
    let raw = finite_rgb(textureSampleLevel(src_tex,lin_sampler,uv,0.).rgb);
    let e = soft_threshold(raw,1.25,0.45);
    let f = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 2.0,  0.0), 0.0).rgb, 1.25, 0.45);
    let g = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-2.0, -2.0), 0.0).rgb, 1.25, 0.45);
    let h = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 0.0, -2.0), 0.0).rgb, 1.25, 0.45);
    let i = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 2.0, -2.0), 0.0).rgb, 1.25, 0.45);

    let j = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-1.0,  1.0), 0.0).rgb, 1.25, 0.45);
    let k = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 1.0,  1.0), 0.0).rgb, 1.25, 0.45);
    let l = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-1.0, -1.0), 0.0).rgb, 1.25, 0.45);
    let m = soft_threshold(textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 1.0, -1.0), 0.0).rgb, 1.25, 0.45);

    let g0 = (a + b + d + e) * 0.25;
    let g1 = (b + c + e + f) * 0.25;
    let g2 = (d + e + g + h) * 0.25;
    let g3 = (e + f + h + i) * 0.25;
    let g4 = (j + k + l + m) * 0.25;

    let w0 = karis_weight(g0) * 0.125;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.5;
    let col = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5);
    return vec4f(col, log2(clamp(luma_rec709(raw),1e-5,65000.0)));
}

// Progressive 13-tap downsample for bloom pyramid mips 1..4
@fragment fn reduce_meter(s: Screen) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(src_tex));
    let uv = s.uv;
    let a = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-2.0,  2.0), 0.0);
    let b = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 0.0,  2.0), 0.0);
    let c = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 2.0,  2.0), 0.0);
    let d = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-2.0,  0.0), 0.0);
    let e = textureSampleLevel(src_tex, lin_sampler, uv,                              0.0);
    let f = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 2.0,  0.0), 0.0);
    let g = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-2.0, -2.0), 0.0);
    let h = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 0.0, -2.0), 0.0);
    let i = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 2.0, -2.0), 0.0);
    let j = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-1.0,  1.0), 0.0);
    let k = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 1.0,  1.0), 0.0);
    let l = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f(-1.0, -1.0), 0.0);
    let m = textureSampleLevel(src_tex, lin_sampler, uv + texel * vec2f( 1.0, -1.0), 0.0);

    var col = e * 0.125;
    col += (a + c + g + i) * 0.03125;
    col += (b + d + f + h) * 0.0625;
    col += (j + k + l + m) * 0.125;
    return col;
}

@fragment fn upsample(s:Screen)->@location(0) vec4f{
 let t=.69/vec2f(textureDimensions(src_tex));let e=vec2f(t.x,-t.y);
 return .25*(textureSampleLevel(src_tex,lin_sampler,s.uv+t,0.)+textureSampleLevel(src_tex,lin_sampler,s.uv-t,0.)+
 textureSampleLevel(src_tex,lin_sampler,s.uv+e,0.)+textureSampleLevel(src_tex,lin_sampler,s.uv-e,0.));
}
@fragment fn display(s:Screen)->@location(0) vec4f{
 let raw=finite_rgb(textureSampleLevel(src_tex,lin_sampler,s.uv,0.).rgb);
 let bloom=textureSampleLevel(bloom_tex,lin_sampler,s.uv,0.);
 let key=bloom.a*.2;
 let exposure=-.11+(.89-1.)*clamp(key+2.47,-4.,3.);
 let hdr=(raw+bloom.rgb*(.065/5.))*exp2(exposure);
 let shadows=1.-smoothstep(.015,.21,luma_rec709(hdr));
 let graded=pow(max(hdr,vec3f(0.)),vec3f(1./mix(1.,1.035,shadows)));
 let color=agx_tonemap(graded);
 let sat=.94*mix(1.,.97,smoothstep(.6,1.,luma_rec709(color)));
 let encoded=mix(vec3f(luma_rec709(color)),color,sat);
 // UNORM receives display values directly. Undo the transfer once if
 // the attachment itself will encode this result on store.
 if OUTPUT_SRGB {
  let c=saturate(encoded);
  return vec4f(select(pow((c+.055)/1.055,vec3f(2.4)),c/12.92,c<=vec3f(.04045)),1.);
 }
 return vec4f(encoded,1.);
}
