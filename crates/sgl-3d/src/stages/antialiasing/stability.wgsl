// SGL's post-resolve history, inspired by the sign changes in FidelityFX SDK
// 1.1.4 FSR3 luma instability and the local support boxes in Godot / DiligentFX
// TAA. This operates on scene-linear RGB outside the SDK (U-17).
@group(0) @binding(0) var resolved:texture_2d<f32>;
@group(0) @binding(1) var motion:texture_2d<f32>;
@group(0) @binding(2) var previous:texture_2d<f32>;
@group(0) @binding(3) var output_image:texture_storage_2d<rgba16float,write>;
@group(0) @binding(4) var source:texture_2d<f32>;
@group(0) @binding(5) var reactive:texture_2d<f32>;
@group(0) @binding(6) var composition:texture_2d<f32>;
// Render-pixel jitter, finished frames since reset, temporal masks bound.
struct StabilityParams {
 jitter:vec2<f32>,
 frames:u32,
 masks_bound:u32,
}
@group(0) @binding(7) var<uniform> params:StabilityParams;
@group(0) @binding(8) var exposure:texture_2d<f32>;

// Bound latency at one Quality cycle even for more aggressive scaling.
// Eight samples per output pixel at 1.5x in both dimensions.
const SAMPLES=8.;
const CYCLE=SAMPLES*1.5*1.5;
const CONTRAST=1./255.;

// Both 3x3 footprints cover the immediate jitter neighbours in nine taps.
const RADIUS:i32=1;
fn mask_coverage(q:vec2<i32>,dims:vec2<i32>)->f32 {
 if params.masks_bound==0u {return 0.;}
 var mask=0.;
 for(var j=-RADIUS;j<=RADIUS;j++) {
  for(var i=-RADIUS;i<=RADIUS;i++) {
   let t=clamp(q+vec2(i,j),vec2(0),dims-1);
   mask=max(mask,max(textureLoad(reactive,t,0).r,textureLoad(composition,t,0).r));
  }
 }
 return saturate(mask);
}

fn peak(c:vec3<f32>)->f32 {
 return max(c.r,max(c.g,c.b));
}

fn read_source(p:vec2<i32>)->vec3<f32> {
 let last=vec2<i32>(textureDimensions(source))-1;
 return finite_scene_color(textureLoad(source,clamp(p,vec2(0),last),0)).rgb;
}

@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=textureDimensions(resolved);
 if any(id.xy>=size) {return;}
 let p=vec2<i32>(id.xy);
 let rgb=finite_scene_color(textureLoad(resolved,p,0)).rgb;
 let dims=vec2<i32>(textureDimensions(source));
 let uv=(vec2<f32>(p)+.5)/vec2<f32>(size);
 let q=clamp(vec2<i32>(uv*vec2<f32>(dims)+params.jitter),vec2(0),dims-1);

 // FSR already reprojected. Only reuse the fraction of this same texel
 // that still overlaps, attenuated over the sample horizon. Its nearest
 // surface motion excludes projection jitter.
 let speed=abs(textureLoad(motion,q,0).xy*vec2<f32>(size));
 let coverage=saturate(vec2(1.)-speed);
 let overlap=coverage.x*coverage.y*(1.-mask_coverage(q,dims));
 if params.frames==0u || overlap<=0. {
  textureStore(output_image,p,vec4(rgb,0.));
  return;
 }

 // Alpha's sign records the last significant change. A monotone change
 // alone cannot start filtering. One plus the remaining hold is its
 // integer magnitude. Keep a full cycle, then fade over the next.
 let old=textureLoad(previous,p,0);
 let y=luminance(rgb);
 let last=luminance(old.rgb);
 let delta=(y-last)/max(max(y,last),1e-6);
 let direction=select(sign(old.a),sign(delta),abs(delta)>CONTRAST);
 let reversal=direction*old.a<0.;
 let hold=select(max(1.,floor(abs(old.a))-1.),1.+2.*CYCLE,reversal);
 let confidence=saturate((hold-1.)/CYCLE);
 let age=min(f32(params.frames),CYCLE);
 let weight=confidence*pow(overlap,SAMPLES)*(age/(1.+age));
 // Karis HDR weights at the current exposure for both samples. Divide
 // by their sum to return to scene linear without subtracting near-ones.
 let e=textureLoad(exposure,vec2(0),0).r;
 let a=(1.-weight)/(1.+e*peak(rgb));
 let b=weight/(1.+e*peak(old.rgb));
 var filtered=mix(rgb,old.rgb,b/(a+b));

 // A jitter phase can miss an entire strip. After four consecutive
 // unsupported footprints (half the sample horizon), constrain to the
 // new surface. Sixteenths in alpha are exact in half precision. A phase
 // missing the bright side and one missing the dark side disagree, so
 // they cannot count together as evidence that a feature departed.
 var missed=0.;
 if hold>1. {
  var low=read_source(q);
  var high=low;
  for(var j=-RADIUS;j<=RADIUS;j++) {
   for(var i=-RADIUS;i<=RADIUS;i++) {
    let tap=read_source(q+vec2(i,j));
    low=min(low,tap);
    high=max(high,tap);
   }
  }
  let value=luminance(filtered);
  let bound=clamp(value,luminance(low),luminance(high));
  if abs(value-bound)>CONTRAST*max(value,bound) {
   let side=select(0.,.5,value>bound);
   let prior=fract(abs(old.a));
   let consecutive=select(0.,prior-side,(prior>=.5)==(side>=.5));
   let misses=min(.25,consecutive+1./16.);
   missed=side+misses;
   // FSR can reconstruct a narrow strip even when source taps miss it.
   // Reject only the extra history beyond both sources of evidence.
   if misses>=.25 {filtered=clamp(filtered,min(low,rgb),max(high,rgb));}
  }
 }
 textureStore(output_image,p,vec4(filtered,direction*(hold+missed)));
}
