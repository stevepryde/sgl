@group(1) @binding(1) var effect_depth:texture_depth_2d;
fn soft_fade(clip:vec4f,view_depth:f32,soft_distance:f32)->f32 {
 if soft_distance<=0. {
  return 1.;
 }
 let z=textureLoad(effect_depth,vec2<i32>(clip.xy),0);
 // A clear depth texel is sky.
 if z<=0. {
  return 1.;
 }
 // Whatever projection the view has, a planar reflector's reflected
 // view's clipped one among them (view_depth.wgsl).
 // The fragment's unjittered position: raster offsets clip xy by 2
 // jitter w.
 let ndc=vec2(clip.x/view.viewport.x*2.-1.,1.-clip.y/view.viewport.y*2.)-2.*view.jitter;
 let oblique=view_oblique_depth(view.projection,ndc);
 let scene_depth=projected_view_depth(view.projection,z,oblique);
 return clamp((scene_depth-view_depth)/soft_distance,0.,1.);
}
