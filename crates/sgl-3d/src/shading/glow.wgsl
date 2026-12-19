// GlowVertex::kind (shading/vertex.rs): a tapered profile and a line; any
// other kind is uniform.
const GLOW_TAPERED:u32=1u;
const GLOW_LINE:u32=2u;
// A glow vertex as the scene's glow buffer holds it (GlowVertex).
struct GlowVertex {
 @location(0) position:vec3<f32>,
 @location(1) color:vec4<f32>,
 @location(2) kind:u32,
 @location(3) soft_distance:f32,
 @location(4) uv:vec2<f32>,
 @location(5) taper:f32,
 @location(6) ripple_frequency:vec2<f32>,
 @location(7) ripple_amplitude:f32,
 @location(8) other:vec3<f32>,
 @location(9) offset:f32,
}
struct Glow {
 @builtin(position) clip:vec4<f32>,
 @location(0) uv:vec2<f32>,
 @location(1) color:vec4<f32>,
 @location(2) @interpolate(flat) kind:u32,
 @location(3) view_depth:f32,
 @location(4) @interpolate(flat) soft_distance:f32,
 @location(5) @interpolate(flat) taper:f32,
 @location(6) @interpolate(flat) ripple_frequency:vec2<f32>,
 @location(7) @interpolate(flat) ripple_amplitude:f32,
}
@vertex fn glow_vs(vertex:GlowVertex)->Glow {
 let position=vertex.position;
 let other=vertex.other;
 var o:Glow;
 o.clip=view.view_projection*vec4(position,1.);
 o.uv=vertex.uv;
 o.color=vertex.color;
 o.kind=vertex.kind;
 o.soft_distance=vertex.soft_distance;
 o.taper=vertex.taper;
 o.ripple_frequency=vertex.ripple_frequency;
 o.ripple_amplitude=vertex.ripple_amplitude;
 o.view_depth=-(view.view*vec4(position,1.)).z;
 if vertex.kind==GLOW_LINE {
  var end=view.view_projection*vec4(other,1.);
  // Expand the visible segment. Dividing an endpoint behind the camera by a
  // clamped W changes its projected direction and skews the one-pixel strip.
  // Near plane is clip.z = clip.w; clip before the perspective division.
  let start_near=o.clip.w-o.clip.z;
  let end_near=end.w-end.z;
  if start_near<0. && end_near<0. {
   o.clip=vec4(0.,0.,-1.,1.);
   return o;
  }
  if start_near<0. {
   let t=start_near/(start_near-end_near);
   o.clip=mix(o.clip,end,t);
   o.clip.z=o.clip.w;
   let end_depth=-(view.view*vec4(other,1.)).z;
   o.view_depth=mix(o.view_depth,end_depth,t);
  } else if end_near<0. {
   let t=end_near/(end_near-start_near);
   end=mix(end,o.clip,t);
   end.z=end.w;
  }
  let size=max(view.viewport,vec2(1.));
  let delta=(end.xy/end.w-o.clip.xy/o.clip.w)*size;
  let along=delta/max(length(delta),.00001);
  // One drawing-buffer pixel, perpendicular to the projected segment at every depth.
  o.clip=vec4(o.clip.xy+vec2(-along.y,along.x)*vertex.offset*2./size*o.clip.w,o.clip.zw);
 }
 return o;
}
fn mul_finite(a:f32,b:f32)->bool {
 let ea=(bitcast<u32>(a)>>23u)&0xffu;
 let eb=(bitcast<u32>(b)>>23u)&0xffu;
 if ea==0u||eb==0u||ea+eb<=380u {
  return true;
 }
 if ea+eb>=382u {
  return false;
 }
 let ma=bitcast<f32>((bitcast<u32>(a)&0x007fffffu)|0x3f800000u);
 let mb=bitcast<f32>((bitcast<u32>(b)&0x007fffffu)|0x3f800000u);
 // Product is (ma * mb) * 2^127; finite in f32 iff ma * mb < 2.
 return ma*mb<2.;
}
fn glow_alpha(i:Glow)->f32 {
 var alpha=i.color.a;
 if i.kind==GLOW_TAPERED {
  if i.ripple_amplitude>0. {
   var wave=0.;
   if mul_finite(i.uv.x,i.ripple_frequency.x)&&mul_finite(i.uv.y,i.ripple_frequency.y) {
    let p0=i.uv.x*i.ripple_frequency.x;
    let p1=i.uv.y*i.ripple_frequency.y;
    if ((bitcast<u32>(p0*.5+p1*.5)>>23u)&0xffu)<254u {
     wave=sin(p0+p1);
    }
   }
   alpha*=clamp((1.-2.*i.ripple_amplitude)+max(1.+wave,0.)*i.ripple_amplitude,0.,1.);
  }
  // (1 - clamp(v, 0, 1))^taper with taper == 0 leaving alpha whole.
  // Small v uses the positive power series for -ln(1 - v) to avoid both
  // 1 - v cancellation and WGSL's permitted positive log2 error near 1.
  if i.taper>0. {
   if i.uv.y>=1. {
    return 0.;
   }
   if i.uv.y>0. {
    if i.uv.y<.25 {
     let v=i.uv.y;
     let neg_ln=v*(1.+v*(.5+v*(1./3.+v*(.25+v*(.2+v*(1./6.+v*(1./7.+v*(.125+v*(1./9.+v*.1)))))))));
     let et=(bitcast<u32>(i.taper)>>23u)&0xffu;
     let el=(bitcast<u32>(neg_ln)>>23u)&0xffu;
     if et>=1u&&el>=1u&&et+el>=262u {
      return 0.;
     }
     let decay=clamp(exp(-(i.taper*neg_ln)*(1./3.)),0.,1.);
     alpha=((alpha*decay)*decay)*decay;
    } else {
     if i.taper>=671. {
      return 0.;
     }
     let decay=clamp(pow(1.-i.uv.y,i.taper*(1./3.)),0.,1.);
     alpha=((alpha*decay)*decay)*decay;
    }
   }
  }
 }
 return alpha;
}
override glow_blended:bool=false;
fn glow_color(i:Glow)->vec4f {
 let ctx=GlowContext(i.uv,i.clip.xy,i.view_depth,frame.elapsed_seconds,frame.animation_phase);
 return glow_shade(vec4f(i.color.rgb,glow_alpha(i)),ctx);
}
// Vertex alpha can exceed one or be negative; only additive light uses
// unbounded alpha. Depth tests bounded coverage before soft fade.
fn glow_coverage(alpha:f32)->f32 {
 let clean=bitcast<f32>(select(0u,bitcast<u32>(alpha),finite(alpha)));
 return clamp(clean,0.,1.);
}
@fragment fn glow_depth_fs(i:Glow) {
 if glow_coverage(glow_color(i).a)<=0. {discard;}
}

fn glow_soft_color(i:Glow)->vec4f {
 let color=glow_color(i);
 let alpha=select(color.a,glow_coverage(color.a),glow_blended);
 let a=alpha*soft_fade(effect_depth,i.clip,i.view_depth,i.soft_distance);
 if glow_blended {
  return vec4f(frame_fog(color.rgb,i.clip.xy,i.view_depth)*a,a);
 }
 // The background already contains the in-scattered light (D-44).
 return vec4f(frame_fog_premultiplied(color.rgb,vec3f(0.),i.clip.xy,i.view_depth),a);
}
@fragment fn glow_soft_fs(i:Glow)->@location(0) vec4<f32> {
 return glow_soft_color(i);
}
// The frame's exposure multiplier (stages/exposure.rs), which the tone map
// and FSR apply: the fixed exposure's, or with automatic exposure the one
// the last rendered frame adapted to, since this frame's is metered from the
// frame the glow is drawn onto.
@group(1) @binding(2) var effect_exposure:texture_2d<f32>;
// The temporal masks (view/targets.rs): additive glow is a reactive emitter in AMD's FSR
// sample (FidelityFX SDK 1.1.4, MIT, see LICENSE-amd-fidelityfx.txt,
// framework/rendermodules/translucency/shaders/particlerender.hlsl:249-254 and
// samples/fsrapi/fsrapirendermodule.cpp:100-101): reactivity max(r, g, b)
// times alpha, no transparency and composition. Modified: the colour is the
// glow's radiance at the frame's exposure, the light it adds to the frame
// FSR accumulates and the tone map shows (FSR multiplies its input by that
// exposure before every comparison: ffx_fsr2_common.h PrepareRgb), as the
// sample's particle colour is at its exposure of 1; and the reactivity is
// capped at 0.9, as AMD's FSR documentation recommends ("Reactive mask";
// temporal_reactive).
struct GlowMasked {
 @location(0) color:vec4<f32>,
 @location(1) reactive:vec4<f32>,
 @location(2) composition:f32,
}
fn additive_reactive(rgb:vec3f,exposure:f32,alpha:f32)->f32 {
 var peak=max(rgb.r,max(rgb.g,rgb.b));
 var a=alpha;
 if peak<0.&&a<0. {
  peak=-peak;
  a=-a;
 }
 if !(peak>0.&&exposure>0.&&a>0.) {
  return 0.;
 }
 let ea=(bitcast<u32>(peak)>>23u)&0xffu;
 let eb=(bitcast<u32>(exposure)>>23u)&0xffu;
 let ec=(bitcast<u32>(a)>>23u)&0xffu;
 if ea>=1u&&eb>=1u&&ec>=1u&&ea+eb+ec>=382u {
  return 1.;
 }
 let lo=min(peak,min(exposure,a));
 let hi=max(peak,max(exposure,a));
 var mid=a;
 if (peak>=exposure&&peak<=a)||(peak>=a&&peak<=exposure) {
  mid=peak;
 } else if (exposure>=peak&&exposure<=a)||(exposure>=a&&exposure<=peak) {
  mid=exposure;
 }
 let p=lo*hi;
 let ep=(bitcast<u32>(p)>>23u)&0xffu;
 let em=(bitcast<u32>(mid)>>23u)&0xffu;
 if ep>=1u&&em>=1u&&ep+em>=255u {
  return 1.;
 }
 return p*mid;
}
@fragment fn glow_soft_masked_fs(i:Glow)->GlowMasked {
 let color=glow_soft_color(i);
 if glow_blended {return GlowMasked(color,temporal_reactive(color.a),color.a);}
 let exposure=textureLoad(effect_exposure,vec2(0),0).r;
 return GlowMasked(color,temporal_reactive(additive_reactive(color.rgb,exposure,color.a)),0.);
}

@group(1) @binding(1) var effect_depth:texture_depth_2d;
