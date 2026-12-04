// The scene depth provider of the camera's blended draws on the Extended
// binding tier: the opaque depth (bind_blended_extended.wgsl's
// blended_scene_depth), which those draws test without writing it, as
// Godot b130438 gives its transparent pass the depth copied after its
// opaque pass (render_forward_clustered.cpp 2451–2512) and Filament ef1a133
// its refractive pass the opaque pass's (RendererUtils.cpp 312–381). It
// holds no blended surface, no receiver and no effect. Reads `view`.
fn scene_depth_available()->bool {
 return true;
}
// The share of device depth the view ray through `pixel`, a position in
// the render target in texels, gives by its direction under the view's
// projection (view_depth.wgsl): 0 but in a planar reflector's reflected
// view. The view's jitter is removed: raster offsets clip xy by 2 jitter w.
fn scene_oblique_depth(pixel:vec2<f32>)->f32 {
 let ndc=vec2(pixel.x/view.viewport.x*2.-1.,1.-pixel.y/view.viewport.y*2.)-2.*view.jitter;
 return view_oblique_depth(view.projection,ndc);
}
// The linear view depth in metres of device depth `z` on the view ray whose
// direction gives `oblique` of it (scene_oblique_depth) under the view's
// projection (view_depth.wgsl): SCENE_DEPTH_FAR at the sky.
fn scene_view_depth(z:f32,oblique:f32)->f32 {
 return projected_view_depth(view.projection,z,oblique);
}
// The linear view depth in metres of the opaque surface at `pixel`, a
// position in the render target in texels: SCENE_DEPTH_FAR at the sky.
fn scene_depth(pixel:vec2<f32>)->f32 {
 let last=vec2<i32>(textureDimensions(blended_scene_depth))-vec2(1);
 let texel=clamp(vec2<i32>(floor(pixel)),vec2(0),last);
 return scene_view_depth(textureLoad(blended_scene_depth,texel,0),scene_oblique_depth(pixel));
}
// The distance in metres along the fragment's view ray from it to the
// opaque surface behind it, 0 where that surface is in front of it: along
// a perspective view's ray from the eye, its depth difference over the
// ray's cosine with the view axis; along an orthographic one's, the
// difference. At most SCENE_DEPTH_FAR.
fn scene_depth_behind(ctx:SurfaceContext)->f32 {
 return scene_along_ray(ctx,scene_depth(ctx.pixel)-ctx.view_depth);
}
// A difference `depth` in linear view depth along the fragment's view ray,
// as a distance: over the ray's cosine with the view axis along a
// perspective view's ray from the eye, the difference along an
// orthographic one's. Within 0 and SCENE_DEPTH_FAR.
fn scene_along_ray(ctx:SurfaceContext,depth:f32)->f32 {
 let difference=max(depth,0.);
 if !projection_perspective(view.projection) {
  return min(difference,SCENE_DEPTH_FAR);
 }
 let position=(view.view*vec4(ctx.position,1.)).xyz;
 return min(difference*length(position)/max(-position.z,1e-6),SCENE_DEPTH_FAR);
}
// The fragment's view ray inside the volume its material bounds, from the
// transparent stage's volume layers (bind_blended_extended.wgsl), where the
// draw's group 3 holds this frame's (BlendedTrace.volumes): each layer's
// texel is the device depth (reversed-Z: nearer is greater) of the nearest
// front face (entry), back face (exit) and back face behind that (second
// exit), 0 where there is none; a face counts only where it is nearer than
// the opaque texel, which the layers' passes do not test. A `front`
// fragment's path runs to the nearest exit at or
// behind it while at most one exit lies in front of it, else to the opaque
// surface. A back fragment's runs from the nearest entry in front of it
// where no other exit lies between, else from the eye where neither an
// entry nor another exit lies in front of it; where another exit lies in
// front of it, which hides where its own segment starts, it is reported
// hidden with the length from the eye, an upper bound. A face within
// SCENE_VOLUME_SAME_FACE of the fragment's depth lies at the fragment: an
// exit there ends a front fragment's path and an entry there starts a back
// fragment's, each of length 0, as where a volume's two sides meet at an
// edge. Lengths are measured as scene_depth_behind measures them.
fn scene_volume_path(ctx:SurfaceContext)->VolumePath {
 if blended_trace.volumes==0u {
  return VolumePath(0.,VOLUME_NONE);
 }
 let last=vec2<i32>(textureDimensions(blended_scene_depth))-vec2(1);
 let texel=clamp(vec2<i32>(floor(ctx.pixel)),vec2(0),last);
 let opaque=textureLoad(blended_scene_depth,texel,0);
 let slope=scene_oblique_depth(ctx.pixel);
 if ctx.front {
  let to_opaque=scene_along_ray(ctx,scene_view_depth(opaque,slope)-ctx.view_depth);
  let exit=textureLoad(blended_volume_exit,texel,0);
  if exit<=opaque {
   return VolumePath(to_opaque,VOLUME_OPAQUE);
  }
  let exit_depth=scene_view_depth(exit,slope);
  let nearest=ctx.view_depth*(1.-SCENE_VOLUME_SAME_FACE);
  if exit_depth>=nearest {
   return VolumePath(scene_along_ray(ctx,exit_depth-ctx.view_depth),VOLUME_EXIT);
  }
  let second=textureLoad(blended_volume_second_exit,texel,0);
  if second<=opaque {
   return VolumePath(to_opaque,VOLUME_OPAQUE);
  }
  let second_depth=scene_view_depth(second,slope);
  if second_depth>=nearest {
   return VolumePath(scene_along_ray(ctx,second_depth-ctx.view_depth),VOLUME_EXIT);
  }
  return VolumePath(to_opaque,VOLUME_HIDDEN);
 }
 let from_eye=scene_along_ray(ctx,ctx.view_depth);
 let entry=textureLoad(blended_volume_entry,texel,0);
 let entry_depth=scene_view_depth(entry,slope);
 let entered=entry>opaque && entry_depth<ctx.view_depth*(1.+SCENE_VOLUME_SAME_FACE);
 let exit=textureLoad(blended_volume_exit,texel,0);
 let second=textureLoad(blended_volume_second_exit,texel,0);
 if !scene_exit_ahead(exit,opaque,ctx.view_depth,slope) {
  if entered {
   return VolumePath(scene_along_ray(ctx,ctx.view_depth-entry_depth),VOLUME_ENTRY);
  }
  return VolumePath(from_eye,VOLUME_EYE);
 }
 // Another exit lies in front: the entry starts this segment only where
 // every such exit, at most one, precedes it.
 if entered && exit>entry && !scene_exit_ahead(second,opaque,ctx.view_depth,slope) {
  return VolumePath(scene_along_ray(ctx,ctx.view_depth-entry_depth),VOLUME_ENTRY);
 }
 return VolumePath(from_eye,VOLUME_HIDDEN);
}
// How far from a fragment, as a share of its view depth, a layer's face
// must lie to be elsewhere than at it. A back fragment's own face is
// usually the exit layer's, and where a volume's two sides meet (a wedge's
// edge at its silhouette, a sheet) the other side's face is at the
// fragment's depth: each up to the rounding of the depth target and of the
// fragment's interpolated position (about 1e-6 of the depth in f32), which
// this equality tolerance clears with margin. Without it that rounding
// puts such a face on either side of the fragment from one pixel to the
// next, and the path runs to the opaque surface or from the eye instead.
const SCENE_VOLUME_SAME_FACE:f32=1e-4;
// Whether exit layer texel `exit` holds a face (nearer than the `opaque`
// texel) in front of a back fragment at linear view depth `view_depth` on
// the view ray of `slope` (scene_oblique_depth), other than its own.
fn scene_exit_ahead(exit:f32,opaque:f32,view_depth:f32,slope:f32)->bool {
 return exit>opaque && scene_view_depth(exit,slope)<view_depth*(1.-SCENE_VOLUME_SAME_FACE);
}
