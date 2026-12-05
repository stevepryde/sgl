// The screen-space indirect light provider of every lit program but the
// opaque stage's lighting pass while the pass has a same-frame result: probe
// captures, blended surfaces, fused passes, and the camera's opaque surfaces
// while the setting is off or on its first frame without prior radiance,
// which take none and bind nothing for it. A program composes exactly one
// provider (camera_screen_indirect.wgsl being the other).
fn camera_screen_indirect(pixel_xy:vec2<f32>,view_depth:f32,normal:vec3<f32>)->ScreenIndirect {
 return screen_indirect_none();
}
