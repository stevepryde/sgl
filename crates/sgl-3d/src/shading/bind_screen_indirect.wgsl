// Group 3 of the opaque stage's lighting pass while screen-space indirect
// light has a same-frame result, which the opaque stage binds from its pass:
// this frame's filtered result and the current view (screen_indirect.wgsl).
// Its numbers stay clear of the blended group 3's and the shadow mask's,
// which the same program declares. Rust layout: shading::bind::screen_indirect.
@group(3) @binding(10) var screen_indirect_kept:texture_2d<u32>;
@group(3) @binding(11) var<uniform> screen_indirect_view:ScreenIndirectView;
