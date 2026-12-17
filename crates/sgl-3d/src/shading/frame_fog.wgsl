// The frame's volumetric fog over what a draw shades at frame position
// `pixel` (a fragment's position xy) and `view_depth` metres deep (one over
// a perspective fragment's position w): its volume sampled where the point
// lies (fog_volume_sample), while FRAME_FOG is set. Reads `view`,
// `frame`, `fog_volume` and `fog_sampler`.
fn frame_fog(color:vec3<f32>,pixel:vec2<f32>,view_depth:f32)->vec3<f32> {
 return frame_fog_premultiplied(color,vec3(1.),pixel,view_depth);
}
// frame_fog of `color` premultiplied by a coverage of `alpha`, each
// channel's own (fog_composite_premultiplied): a blended surface's colour.
fn frame_fog_premultiplied(color:vec3<f32>,alpha:vec3<f32>,pixel:vec2<f32>,view_depth:f32)->vec3<f32> {
 if (frame.flags&FRAME_FOG)==0u {
  return color;
 }
 return fog_composite_premultiplied(color,alpha,fog_volume_sample(fog_volume,fog_sampler,pixel/view.viewport,view_depth,frame.fog));
}
// Masked sprites have opaque depth. Wet composites apply both media
// in the resolve. Incident radiance always uses ordinary frame fog.
fn masked_fog(color:vec3f,pixel:vec2f,depth:f32)->vec3f {
 return frame_fog(color,pixel,depth);
}
