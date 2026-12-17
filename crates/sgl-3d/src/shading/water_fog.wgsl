// Group 0 only in transparent draws over a resolved water interval.
@group(0) @binding(31) var<uniform> basin:Basin;
@group(0) @binding(32) var water_span:texture_storage_2d<rg32float,read>;

fn frame_fog(color:vec3f,pixel:vec2f,depth:f32)->vec3f {
 return frame_fog_premultiplied(color,vec3f(1.),pixel,depth);
}
fn frame_fog_premultiplied(color:vec3f,alpha:vec3f,pixel:vec2f,depth:f32)->vec3f {
 let uv=pixel/view.viewport;
 let interval=textureLoad(water_span,vec2i(pixel)).xy;
 // The sign marks total internal reflection. Discard the entire
 // fragment, including alpha, transmitted light and temporal masks.
 if interval.y<0. && depth> -interval.y {discard;}
 let span=min(abs(interval),vec2f(depth));
 if span.x>=span.y {
  return fog_composite_premultiplied(color,alpha,air_to(uv,depth,false));
 }
 // Convert axial depth to metres along this ray, also off axis.
 var distance=span.y-span.x;
 if projection_perspective(view.projection) {
  let h=view.inverse_view_projection*vec4f(fog_froxel_ndc(uv),1.,1.);
  let ray=normalize(h.xyz/h.w-view.eye);
  distance/=-(view.view*vec4f(ray,0.)).z;
 }
 let back=fog_composite_premultiplied(color,alpha,air_segment(uv,span.y,depth,false));
 return fog_composite_premultiplied(through_water(back,alpha,distance),alpha,air_to(uv,span.x,false));
}
// Masked sprites have opaque depth. Wet composites apply both media
// in the resolve. Incident radiance always uses ordinary frame fog.
fn masked_fog(color:vec3f,pixel:vec2f,depth:f32)->vec3f {
 return color;
}
