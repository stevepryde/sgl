// The mist: billboards at the scene's mist positions, facing the view as
// sprites do (shading/sprite.wgsl), shaded by drifting noise and fogged
// where they stand.
struct Mist {
 @builtin(position) clip:vec4<f32>,
 @location(0) uv:vec2<f32>,
 // Where the billboard's noise starts, in noise cells.
 @location(1) @interpolate(flat) seed:vec2<f32>,
}
// A billboard's noise starts a whole number of cells below this on each
// axis, chosen by hashing its place in the scene's mist positions, so each
// shows its own pattern. Few enough cells that the finest octave's
// coordinates (4.3 times the base) stay below 2^11 at rest, where f32
// resolves 2^-13 of a cell.
const MIST_SEED_CELLS:u32=256u;
@vertex fn mist_vs(@builtin(vertex_index) id:u32,@location(0) center:vec3<f32>,@location(1) index:u32)->Mist {
 let p=sprite_quad_corner(id);
 // In the view's image plane, as a sprite of SpriteFacing::Camera faces it.
 let axes=sprite_axes(view.view,vec3(0.));
 var o:Mist;
 o.clip=view.view_projection*vec4(center+axes.right*p.x*frame.mist_size.x+axes.up*p.y*frame.mist_size.y,1.);
 o.uv=p+vec2(.5);
 // The noise's own hash (mist_noise.wgsl), over the index and two odd constants.
 let h=hash_final(index,0x9e3779b9u,0x85ebca6bu);
 o.seed=vec2(f32(h%MIST_SEED_CELLS),f32((h/MIST_SEED_CELLS)%MIST_SEED_CELLS));
 return o;
}
fn mist_alpha(i:Mist)->vec2<f32> {
 // The noise, 7 by 3 cells across the billboard, moves with the mist's drift.
 let drift=(i.uv-frame.mist_drift*frame.elapsed_seconds)*vec2(7.,3.)+i.seed;
 let noise=noise2(drift)*.325+.325+noise2(drift*2.1)*.125+.125+noise2(drift*4.3)*.05+.05;
 // Nothing from the inscribed circle's edge out: the quad's edges touch it.
 let alpha=(1.-smoothstep(.15,.5,length(i.uv-vec2(.5))))*smoothstep(.15,.7,noise)*frame.mist_opacity;
 return vec2(noise,alpha);
}
fn mist_color(i:Mist)->vec4<f32> {
 let sample=mist_alpha(i);
 let color=mix(frame.mist_thin_color,frame.mist_dense_color,sample.x);
 // A fragment's position w is one over its view depth.
 return vec4(frame_fog(color,i.clip.xy,1./i.clip.w),sample.y);
}
@fragment fn mist_fs(i:Mist)->@location(0) vec4<f32> {
 return mist_color(i);
}
@fragment fn mist_depth_fs(i:Mist) {
 if mist_alpha(i).y<=0. {discard;}
}
// The temporal masks (view/targets.rs): mist is a translucent material in AMD's FSR sample
// (FidelityFX SDK 1.1.4, MIT, see LICENSE-amd-fidelityfx.txt,
// framework/rendermodules/translucency/shaders/translucencyps.hlsl:168-169 and
// samples/fsrapi/fsrapirendermodule.cpp:100-101): no reactivity, its alpha as
// transparency and composition.
struct MistMasked {
 @location(0) color:vec4<f32>,
 @location(1) reactive:vec4<f32>,
 @location(2) composition:f32,
}
@fragment fn mist_masked_fs(i:Mist)->MistMasked {
 let color=mist_color(i);
 return MistMasked(color,temporal_reactive(0.),color.a);
}
