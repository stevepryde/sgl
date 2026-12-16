// SGL native TAA. An integral of point samples on matching footprints,
// reconstructed colour on fractional ones. See PROVENANCE.md.
#include "FullScreenTriangleVSOutput.fxh"

struct Params {
    motion_to_pixels: vec2f,
    jitter: vec2f,
    projection: vec4f,
    previous_projection: vec4f,
    previous_z: vec4f,
    previous_w: vec4f,
    reset: u32,
    background_changed: u32,
    depth_motion: u32,
    reversed: u32,
}

@group(0) @binding(0) var<uniform> frame: Params;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var motion: texture_2d<f32>;
@group(0) @binding(3) var depth: texture_depth_2d;
@group(0) @binding(4) var previous_depth: texture_depth_2d;
@group(0) @binding(5) var history: texture_2d<f32>;
@group(0) @binding(6) var integral: texture_2d<f32>;
@group(0) @binding(7) var point:sampler;
@group(0) @binding(8) var flags:texture_2d<u32>;
@group(0) @binding(9) var history_clamp: sampler;
#if MASKS > 0
@group(0) @binding(10) var reactive: texture_2d<f32>;
#endif
#if MASKS > 1
@group(0) @binding(11) var composition: texture_2d<f32>;
#endif

struct Estimate {
    @location(0) color: vec4f,
    @location(1) sum: vec4f,
    @location(2) signatures: vec4u,
}

const PERIOD = 16u;
const RADIUS = 1; // All taps of a one-pixel reconstruction footprint.
const DEPTH_TOLERANCE = 1. / 1024.; // Relative precision of binary16 motion.
const ALPHA_LAYER = 32u; // This estimate includes a layer without its own motion.
const WHITE = 65504.0;

fn read_scene(p: vec2i) -> vec3f {
    return clamp(textureLoad(scene, p, 0).rgb, vec3f(0.), vec3f(WHITE));
}

fn peak(c: vec3f) -> f32 {
    return max(c.r, max(c.g, c.b));
}

// Karis weighting. The scale keeps even the brightest sample weight
// normal in binary16. The ratio is unchanged, and 16*16 fits in a half.
fn weight(c: vec3f) -> f32 {
    return 16. / (1. + peak(c));
}

fn resampled(rgb: vec3f) -> Estimate {
    return Estimate(vec4f(rgb, 0.), vec4f(0.,0.,0.,-1.),vec4u(0u));
}

fn restart(rgb: vec3f) -> Estimate {
    return Estimate(vec4f(rgb, 0.), vec4f(0.),vec4u(0u));
}

fn view_depth(z: f32, m: vec4f) -> f32 {
    return (m.y - z*m.w) / (m.z*z - m.x);
}

fn mask(p: vec2i) -> f32 {
    var amount = 0.;
#if MASKS > 0
    amount = textureLoad(reactive, p, 0).r;
#endif
#if MASKS > 1
    amount = max(amount, textureLoad(composition, p, 0).r);
#endif
    return amount;
}

// A translated pixel overlaps four source pixels. Reconstruct by
// intersection area in the same homogeneous space as the history.
fn reconstruct(rgb: vec3f, x: vec3f, y: vec3f, xy: vec3f) -> vec3f {
    let f = abs(frame.jitter);
    let area = vec4f(1. - f.x, f.x, 1. - f.x, f.x) * vec4f(1. - f.y, 1. - f.y, f.y, f.y);
    let w = area * vec4f(weight(rgb), weight(x), weight(y), weight(xy));
    let total = w.x + w.y + w.z + w.w;
    return rgb + ((x - rgb) * w.y + (y - rgb) * w.z + (xy - rgb) * w.w) / total;
}

// Use the same support for a resampled history and for its hand-off
// to a new period. A jittered quad misses the opposite side of an edge.
struct Support {
    lo: vec3f,
    hi: vec3f,
    x: vec3f,
    y: vec3f,
    xy: vec3f,
}

fn support(p: vec2i, limit: vec2i, rgb: vec3f) -> Support {
    let forward = select(vec2i(-1), vec2i(1), frame.jitter > vec2f(0.));
    let s = clamp(p + forward, vec2i(0), limit);
    let x = read_scene(vec2i(s.x, p.y));
    let y = read_scene(vec2i(p.x, s.y));
    let xy = read_scene(s);

    let lo = min(min(rgb, xy), min(x, y));
    let hi = max(max(rgb, xy), max(x, y));
    let rev = clamp(p - forward, vec2i(0), limit);
    let u = read_scene(vec2i(rev.x, p.y));
    let w = read_scene(vec2i(p.x, rev.y));
    return Support(min(lo,min(u,w)),max(hi,max(u,w)),x,y,xy);
}

struct Footprint {
    near: f32,
    far: f32,
    centre: f32,
    front: vec2i,
    covered: bool,
}

// The four hardware gathers straddle the four corners of p.
// WGSL orders each quad bottom-left, bottom-right, top-right, top-left.
// Together the quads cover the 3x3 neighbourhood, including the border
// where the sampler repeats the last valid texel.
fn max4(v:vec4f)->f32 {return max(max(v.x,v.y),max(v.z,v.w));}

fn footprint(p:vec2i, size:vec2f) -> Footprint {
    let uv=vec2f(p)/size;
    let tl=textureGather(depth,point,uv);
    let tr=textureGather(depth,point,uv,vec2i(1,0));
    let bl=textureGather(depth,point,uv,vec2i(0,1));
    let br=textureGather(depth,point,uv,vec2i(1,1));
    let axis=vec4f(tl.x,tr.y,tl.z,bl.y); // left, right, up, down
    let diagonal=vec4f(tl.w,tr.z,bl.x,br.y);
    let sign_z=select(-1.,1.,frame.reversed!=0u);
    let z=tl.y*sign_z;
    let all_axis=axis*sign_z;
    let corners=diagonal*sign_z;
    let nearest=max(z,max4(max(all_axis,corners)));
    let farthest=min(z,-max4(max(-all_axis,-corners)));
    // Centre wins ties, then the four axial neighbours.
    var offset=vec2i(1,1);
    offset=select(offset,vec2i(-1,1),nearest==corners.z);
    offset=select(offset,vec2i(1,-1),nearest==corners.y);
    offset=select(offset,vec2i(-1,-1),nearest==corners.x);
    offset=select(offset,vec2i(0,1),nearest==all_axis.w);
    offset=select(offset,vec2i(0,-1),nearest==all_axis.z);
    offset=select(offset,vec2i(1,0),nearest==all_axis.y);
    offset=select(offset,vec2i(-1,0),nearest==all_axis.x);
    offset=select(offset,vec2i(0),nearest==z);
    let fg=vec4f(nearest*sign_z);
    let covered=nearest!=farthest && (all(tl==fg) || all(tr==fg) || all(bl==fg) || all(br==fg));
    return Footprint(nearest*sign_z,farthest*sign_z,tl.y,clamp(p+offset,vec2i(0),vec2i(size)-1),covered);
}

fn coverage(p:vec2i, limit:vec2i)->f32 {
    var response=0.;
#if MASKS > 0
    for (var y = -RADIUS; y <= RADIUS; y++) {
        for (var x = -RADIUS; x <= RADIUS; x++) {
            response=max(response,mask(clamp(p+vec2i(x,y),vec2i(0),limit)));
        }
    }
#endif
    return response;
}

// Both grids can change which side of a silhouette they sample.
// Intersect the two depth intervals in positive camera-space metres.
// Treat the clear value separately, including on infinite projections.
fn distance_to(z:f32, proj:vec4f, sky:f32) -> f32 {
    if z==sky {return 1.e30;}
    return view_depth(z,proj);
}

fn overlap(f:Footprint,p:vec2i,limit:vec2i,v:vec4f, surface: bool, was_edge:bool, matching:bool)->bool {
    let z=textureLoad(previous_depth,p,0);
    let reverse=frame.reversed!=0u;
    let sky=select(1.,0.,reverse);
    var dz=v.z;
    if frame.depth_motion==0u || v.w<=0. {
        if f.near==sky {dz=0.;} else {
            let ndc=vec2f(1.,-1.)*((2.*vec2f(f.front)+1.)/vec2f(limit+1)-1.);
            let clip=vec4f(ndc,f.near,1.);
            let w=dot(frame.previous_w,clip);
            if w<=0. {return false;}
            dz=view_depth(dot(frame.previous_z,clip)/w,frame.previous_projection)-view_depth(f.near,frame.projection);
        }
    }
    if !surface && dz==0. && all(frame.projection==frame.previous_projection) {
        let deeper=select(z > f.far, z < f.far,reverse);
        let closer=select(z > f.near,z < f.near,!reverse);
        if (!deeper && !closer) || (was_edge && closer) || (deeper && f.near!=f.far && matching) {return true;}
    }
    let uv=vec2f(p)/vec2f(limit+1);
    let tl=textureGather(previous_depth,point,uv);
    let tr=textureGather(previous_depth,point,uv,vec2i(1,0));
    let bl=textureGather(previous_depth,point,uv,vec2i(0,1));
    let br=textureGather(previous_depth,point,uv,vec2i(1,1));
    let high=max4(max(max(tl,tr),max(bl,br)));
    let low=-max4(-min(min(tl,tr),min(bl,br)));
    let prev_min=distance_to(select(low,high,reverse),frame.previous_projection,sky);
    let prev_max=distance_to(select(high,low,reverse),frame.previous_projection,sky);
    let z0=distance_to(f.near,frame.projection,sky)+dz;
    let z1=distance_to(f.far,frame.projection,sky)+dz;
    let tolerance = DEPTH_TOLERANCE;
    return (!surface || z0 <= prev_min*(1.+tolerance)) && z0<=prev_max*(1.+tolerance) && z1>=prev_min*(1.-tolerance);
}

// A temporal gradient at an adjoining, fully sampled surface.
// Compare in the same bounded space as the integral.
fn exposure_bin(c: vec3f) -> u32 {
    // Right-closed intervals leave bin zero for actual black.
    return u32(ceil(255. * peak(c) / (1. + peak(c))));
}

// A mixed pixel can be many stops from either endpoint. Move the
// observation one stop toward the previous range before comparing bins.
// An excursion at a thin edge isn't a change of the whole footprint:
// require support in both dimensions before discarding a full period.
fn outside(c: vec3f, darker: bool, endpoint: u32) -> bool {
    if darker { return exposure_bin(2. * c) < endpoint; }
    return exposure_bin(0.5 * c) > endpoint;
}

fn exposure_changed(p: vec2i, limit: vec2i, rgb: vec3f, darker: bool, endpoint: u32) -> bool {
    let x = vec2i(1, 0);
    let y = vec2i(0, 1);
    return outside(rgb, darker, endpoint) &&
           ((p.x > 0 && outside(read_scene(p-x), darker, endpoint)) ||
            (p.x < limit.x && outside(read_scene(p+x), darker, endpoint))) &&
           ((p.y > 0 && outside(read_scene(p-y), darker, endpoint)) ||
            (p.y < limit.y && outside(read_scene(p+y), darker, endpoint)));
}

fn stable(raw:vec4f)->bool {return (u32(raw.a)&16u)!=0u;}
fn bounded(c:vec3f)->vec3f { return c/(1.+peak(c)); }
fn gradient(p:vec2i,pixel:vec2i,limit:vec2i,old:vec3f,rgb:vec3f)->vec4f {
    let x=vec2i(1,0);
    let y=vec2i(0,1);
    let left=textureLoad(history,max(p-x,vec2i(0)),0);
    let right=textureLoad(history,min(p+x,limit),0);
    let top=textureLoad(history,max(p-y,vec2i(0)),0);
    let bottom=textureLoad(history,min(p+y,limit),0);
    let validx=stable(left)&&stable(right);
    let validy=stable(top)&&stable(bottom);
    let usex=validx && (!validy || peak(abs(left.rgb-right.rgb))>=peak(abs(top.rgb-bottom.rgb)));
    if !validx && !validy {return vec4f(old,0.);}
    let dir=select(y,x,usex);
    let a=bounded(select(top,left,usex).rgb);
    let b=bounded(select(bottom,right,usex).rgb);
    let lo=read_scene(max(pixel-dir,vec2i(0)));
    let hi=read_scene(min(pixel+dir,limit));
    if any(rgb!=lo)&&any(rgb!=hi) {return vec4f(old,0.);}
    let now_a=bounded(lo);
    let now_b=bounded(hi);
    let delta=peak(max(abs(a-now_a),abs(b-now_b)));
    let h=bounded(old);
    let span=b-a;
    let energy=dot(span,span);
    if energy==0. {return vec4f(old,0.);}
    let t=clamp(dot(span,h-a)/energy,0.,1.);
    let coverage=round(t*f32(PERIOD))/f32(PERIOD);
    let corrected=mix(now_a,now_b,coverage);
    return vec4f(corrected/(1.-peak(corrected)),delta);
}
fn update(f:Footprint, p:vec2i, limit:vec2i, rgb:vec3f, old:vec4f, pixel:vec2i, info:vec4u)->Estimate {
    let code=info.w;
    let prior = textureLoad(integral, p, 0);
    let across_edge = any(p != pixel) && f.near != f.far;
    let inherited = prior.a < 0. && !across_edge;
    let age = code & 31u;
    let phase = age % PERIOD;
    let complete = age >= PERIOD;
    let bit = 1u<<phase;
    let events=info.x;
    let edge = f.near!=f.far;
    let was_covered = (code & 16384u) != 0u;
    // A missing edge is not a missing surface when the foreground
    // still covers the centre and has filled the last adjacent hole.
    if (events & bit) != 0u && !edge {
        if !was_covered || textureLoad(previous_depth, p, 0) != f.near {return restart(rgb);}
    }
    let level=exposure_bin(rgb);
    let prev_min=info.y&255u;
    let prev_max=info.y>>8u;
    let low=select(min(info.z&255u,level),level,phase==0u);
    let high=select(max(info.z>>8u,level),level,phase==0u);
    let range=low|(high<<8u);
    let sky = f.far == select(1.,0.,frame.reversed!=0u);
    let includes_sky = (code&32768u)!=0u || sky;
    if includes_sky && frame.background_changed != 0u {return restart(rgb);}
    // An overlapping footprint need not sample the same surface at
    // its centre. A jump between layers contributes one site and is
    // not evidence of a change in lighting on either layer.
    let clear = select(1.,0.,frame.reversed!=0u);
    let z = distance_to(f.centre, frame.projection, clear);
    let prev = distance_to(textureLoad(previous_depth,p,0), frame.previous_projection, clear);
    let silhouette = edge && abs(prev-z) > DEPTH_TOLERANCE * max(prev,z);
    let c = vec3u(1u,2u,4u);
    let state=code>>5u;
    let last=(state>>6u)&7u;
    let flat=((vec3u(last)&c)==vec3u(0u)) & vec3<bool>(complete);
    let reference=select(prior.rgb,old.rgb,flat);
    let difference=quantizeToF16(rgb)-reference;
    let noise=(1.+min(old.rgb,rgb))/255.;
    let changed=abs(difference)>noise;
    let compare=select(vec3<bool>(phase!=0u),changed,flat);
    let going_up=difference>vec3f(0.);
    let sign_bits=select(vec3u(0u),c,going_up);
    let inc=sign_bits.x|sign_bits.y|sign_bits.z;
    let edge_bits=select(vec3u(0u),c,compare & (difference!=vec3f(0.)));
    let change=edge_bits.x|edge_bits.y|edge_bits.z;
    let prev_sign=u32(max(0.,old.a)) & 7u;
    let direction=(prev_sign&(~change))| (change&inc);
    let reversal=change&(inc^prev_sign);
    let trend=select(0u,state&63u,phase!=0u);
    let flips=(trend&7u);
    let mixed=select(7u,last,complete && !silhouette);
    let varied=(trend>>3u) | (mixed&change) | (reversal&flips);
    let current=(varied<<3u)|flips|reversal;
    // A previously covered patch may shrink to a sliver. Carry that
    // evidence only for a common foreground sample. A recess on one
    // side and raised trim on the other are not the same foreground.
    var covered = f.covered;
    if !complete && !covered && edge && was_covered {
        let front = clamp(p + (f.front - pixel), vec2i(0), limit);
        covered = textureLoad(previous_depth, front, 0) == f.near;
    }
    let w = weight(rgb);
    let total = abs(prior.a) + w;
    let mean = prior.rgb + (rgb-prior.rgb)*(w/total);
    let next = select(vec4f(mean,total),vec4f(rgb,w),phase==0u);
    let publish = phase+1u==PERIOD;
    let length = select(age+1u,PERIOD,publish);
    let changes=select(last,varied,publish);
    let tag=length | (current<<5u) | (changes<<11u) | select(0u,16384u,covered) | select(0u,32768u,includes_sky);
    var result=select(next.rgb,old.rgb,complete && !publish);
    result=select(result,select(old.rgb,rgb,changed),flat & vec3<bool>(!silhouette));
    var intervened=(u32(old.a)&8u)!=0u;
    if complete && !silhouette && last!=0u && ((level!=prev_min && level!=prev_max)||intervened) {
        let shift=gradient(p,pixel,limit,old.rgb,rgb);
        if shift.a>1./1024. {
            result=clamp(shift.rgb,vec3f(0.),vec3f(WHITE));
            intervened=true;
        } else if (level < prev_min || level > prev_max) &&
                  exposure_changed(pixel, limit, rgb, level < prev_min,
                                   select(prev_max, prev_min, level < prev_min)) {
            return restart(rgb);
        }else if intervened {
            result=old.rgb;
        }
    }
    if inherited {
        let taps = support(pixel, limit, rgb);
        // A new uniform field replaces a previously constant track,
        // including its partial sum. A varying track can legitimately
        // miss one of its colours on this phase.
        if all(taps.lo == taps.hi) && phase != 0u && trend == 0u && any(difference != vec3f(0.)) {
            return restart(rgb);
        }
        if !publish {
            // Bound the inherited estimate, never the new observations.
            let inherited_rgb = clamp(old.rgb, taps.lo, taps.hi);
            let fraction = f32(phase+1u) / f32(PERIOD);
            let prior_mass = (1.-fraction) * weight(inherited_rgb);
            let new_mass = fraction * weight(result);
            result = inherited_rgb + (result-inherited_rgb) * (new_mass/(new_mass+prior_mass));
        }
    }
    let layer = u32(old.a) & ALPHA_LAYER;
    return Estimate(vec4f(result, f32(layer+direction+select(0u,8u,intervened && !publish)+select(0u,16u,length>=PERIOD && changes==0u))),
        vec4f(next.rgb,select(next.a,-next.a,across_edge || (inherited && !publish))),vec4u((events & ~bit) | select(0u,bit,edge),select(info.y,range,publish),range,tag));
}

// Filtering RGB before inspecting the centre tag loses the provenance
// of the other samples. Gather the tags across the cubic support first.
// Tags without a layer occupy 0..31 and survive a binary16 store exactly.
fn layer_in_filter(p: vec2i, delta: vec2f, size: vec2f) -> bool {
    let uv = (vec2f(p) + floor(delta) + 1.) / size;
    let a = textureGather(3,history,history_clamp,uv,vec2i(-1,-1));
    let b = textureGather(3,history,history_clamp,uv,vec2i( 1,-1));
    let c = textureGather(3,history,history_clamp,uv,vec2i(-1, 1));
    let d = textureGather(3,history,history_clamp,uv,vec2i( 1, 1));
    return max4(max(max(a,b),max(c,d))) >= f32(ALPHA_LAYER);
}

fn reproject(q:vec2i,delta:vec2f,limit:vec2i)->vec3f {
    let t=fract(delta);
    let o=1.-t;
    let b=vec2f(q)+0.5+floor(delta);
    let w=select(vec2f(0.),-.5*t*o,(b>=vec2f(1.5)) & (b<=vec2f(limit)-1.5));
    let a=w*o;
    let d=w*t;
    let middle=1.-a-d;
    let m=b+(t+a-2.*d)/middle;
    let scale=1./vec2f(limit+1);
    let centre=textureSampleLevel(history,history_clamp,m*scale,0.).rgb;
    let l=textureSampleLevel(history,history_clamp,vec2f(b.x-1.,m.y)*scale,0.).rgb;
    let r=textureSampleLevel(history,history_clamp,vec2f(b.x+2.,m.y)*scale,0.).rgb;
    let u=textureSampleLevel(history,history_clamp,vec2f(m.x,b.y-1.)*scale,0.).rgb;
    let v=textureSampleLevel(history,history_clamp,vec2f(m.x,b.y+2.)*scale,0.).rgb;
    return centre+a.x*(l-centre)+d.x*(r-centre)+a.y*(u-centre)+d.y*(v-centre);
}

fn resolve_sample(vertex: FullScreenTriangleVSOutput, layer: bool) -> Estimate {
    let p = vec2i(vertex.f4PixelPos.xy);
    let size = vec2f(textureDimensions(scene));
    let limit = vec2i(size)-1;
    let rgb = read_scene(p);
    if frame.reset != 0u { return restart(rgb); }

    let f=footprint(p,size);

    if frame.background_changed!=0u && f.far==select(1.,0.,frame.reversed!=0u){return restart(rgb);}
    let v = textureLoad(motion,f.front,0);
    let pos = vertex.f4PixelPos.xy - v.xy*frame.motion_to_pixels;
    let q = vec2i(max(pos,vec2f(0.)));
    let offset = pos-(vec2f(q)+0.5);
    let aligned = all(abs(offset) < vec2f(1./f32(PERIOD*PERIOD)));
    var response = 1.;
    let inside=all(pos >= vec2f(0.)) && all(pos < size);
    if aligned {
        if !inside {return restart(rgb);}
        let old=textureLoad(history,q,0);
        // A moving wall cannot take the strand in front of it along.
        if any(p!=q) {
            let local = textureLoad(history,p,0);
            if layer || ((u32(old.a) | u32(local.a)) & ALPHA_LAYER) != 0u {return restart(rgb);}
        }
        let info=textureLoad(flags,q,0);
        let surface = (info.w&16400u)==16384u && f.near==f.far;
        let before=(info.x & (1u<<((info.w+15u)%PERIOD)))!=0u;
        if !overlap(f,q,limit,v,surface,before,true) {return restart(rgb);}
        response=coverage(p,limit);
        if response==0. {return update(f,q,limit,rgb,old,p,info);}
        if response>=1. {return restart(rgb);}
    } else if inside && overlap(f,q,limit,v,false,false,false) {
        response=coverage(p,limit);
    }
    let taps = support(p, limit, rgb);
    if all(taps.lo==taps.hi) {
        // On a marked, aligned track a uniform footprint leaves no
        // reusable colour. Do not carry it as an estimate into the
        // next period when a thin arrival first becomes visible.
        if aligned {return restart(rgb);}
        return resampled(rgb);
    }
    let current = reconstruct(rgb, taps.x, taps.y, taps.xy);
    if response >= 1. {return resampled(current);}
    var previous: vec3f;
#if MASKS > 1
    if !aligned && (layer || layer_in_filter(q,offset,size)) {
        // The underlying velocity belongs to another layer. On a
        // subpixel shift keep only the local sample, never its neighbours.
        if any(p!=q) { return resampled(current); }
        previous = textureLoad(history,p,0).rgb;
    } else
#endif
    {
        previous = reproject(q,offset,limit);
    }
    let h = clamp(previous,taps.lo,taps.hi);
    let overlap_area = (1.-abs(offset.x))*(1.-abs(offset.y));
    let current_share = max(2./(1.+f32(PERIOD)),1.-overlap_area);
    let share = mix(current_share,1.,response);
    let alpha = share*weight(current);
    return resampled(h + (current-h) * (alpha / (alpha + (1.-share)*weight(h))));
}

@fragment
fn resolve(vertex: FullScreenTriangleVSOutput) -> Estimate {
#if MASKS > 1
    let layer = textureLoad(reactive,vec2i(vertex.f4PixelPos.xy),0).g > 0.;
#else
    let layer = false;
#endif
    var result = resolve_sample(vertex,layer);
    if layer { result.color.a = f32(u32(result.color.a) | ALPHA_LAYER); }
    return result;
}

