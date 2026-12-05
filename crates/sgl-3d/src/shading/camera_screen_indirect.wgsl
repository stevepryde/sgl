// The screen-space indirect light provider of the opaque stage's lighting
// pass while the pass has a same-frame result (the architecture's
// Screen-space indirect light): what this frame's pass wrote, bilaterally
// upsampled at the fragment's current pixel. Every other lit program composes
// camera_screen_indirect_none.wgsl instead; a program composes exactly one.
fn camera_screen_indirect(pixel_xy:vec2<f32>,view_depth:f32,normal:vec3<f32>)->ScreenIndirect {
 return screen_indirect_read(screen_indirect_kept,screen_indirect_view,pixel_xy,view_depth,normal);
}
