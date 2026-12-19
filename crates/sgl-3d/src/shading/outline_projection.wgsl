fn outline_project(c:vec4<f32>,d:vec4<f32>,size:vec2<f32>,width:f32,limits:vec2<f32>)->vec2<f32>{
 // Beyond these projection ranges leave the vertex unexpanded. With
 // w in (1e-12, 1e12], |NDC| and |d| <= 1e10, and half-size <= 32768,
 // every intermediate under any WGSL reassociation stays below 4e36.
 if c.w<=1e-12 || c.w>1e12 || any(abs(c.xy)*1e-10>vec2(c.w)) ||
    any(abs(d.xyw)>vec3(1e10)) {return vec2(0.);}
 let half_size=size*0.5;
 let q=half_size*(d.xy-c.xy/c.w*d.w)/c.w;
 let scale=max(abs(q.x),abs(q.y));
 if scale<=1e-12 {return vec2(0.);}
 let unit=q/scale;
 let magnitude=length(unit);
 // Bound each product BEFORE multiplying. Even a minimum pixel
 // clamp can exceed the clip budget. Half-size is at least 0.5,
 // so the final offset is at most 2e30 per component.
 let length_px=scale*magnitude;
 let projected=length_px*min(width,1e30/max(length_px,1.));
 let pixels=min(clamp(projected,limits.x,limits.y),1e30/max(c.w,1.));
 return unit/magnitude*(pixels/half_size)*c.w;
}
fn outline_add(xy:vec2<f32>,offset:vec2<f32>)->vec2<f32>{
 // Leave headroom for addition even at the largest finite clip input.
 return clamp(xy,vec2(-1e37),vec2(1e37))+offset;
}
