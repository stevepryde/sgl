// Planar reflections (stages/reflections/planar.rs; the architecture's
// Reflections): where the surface at a pixel is a planar reflector's, its
// traced lobe's reflected radiance is the reflector's picture, the scene as
// the view's mirrored camera rendered it this frame, in the form every
// method returns (premultiplied radiance, confidence): confidence 1 where
// the surface's reflected ray stays in the picture, falling to 0 where it
// leaves it. Composition takes it by the one formula (specular_lobes.wgsl).
// Vertex entry fullscreen_vs.
struct PlanarParameters {
 // The viewer's raster clip space, with its device depth, to world.
 world_from_clip:mat4x4<f32>,
 // World to the picture's clip space: the reflected view's unclipped
 // projection times its view, whose x, y and w place a point in the picture.
 picture_from_world:mat4x4<f32>,
 // The picture's clip space, with its device depth, to world.
 world_from_picture:mat4x4<f32>,
 // The reflector's plane (unit normal, d), positive on the reflecting side.
 plane:vec4<f32>,
 // The viewer's eye.
 eye:vec3<f32>,
 opaque:u32,
 // The width, as a share of each of the picture's sides, of the border a
 // lookup fades across (view::reflected_camera::Crop).
 fade:vec2<f32>,
 // The reflector's place in the coverage mask.
 place:u32,
 first:u32,
 trace:vec2f,
}
@group(0) @binding(0) var<uniform> planar:PlanarParameters;
// The planar coverage mask (planar_coverage.wgsl): the reflector's place
// where its surface is nearest, including a transmitting receiver.
@group(0) @binding(1) var planar_coverage:texture_2d<f32>;
@group(0) @binding(2) var planar_depth:texture_depth_2d;
@group(0) @binding(3) var planar_normal:texture_2d<f32>;
@group(0) @binding(4) var planar_material:texture_2d<f32>;
@group(0) @binding(5) var planar_picture:texture_2d<f32>;
@group(0) @binding(6) var planar_picture_depth:texture_depth_2d;
@group(0) @binding(7) var planar_sampler:sampler;

// Where `clip`, in the picture's clip space, lies in the picture, with its
// clip w, positive in front of the reflected camera.
fn planar_uv(clip:vec4<f32>)->vec3<f32> {
 return vec3(clip.xy/clip.w*vec2(.5,-.5)+vec2(.5),clip.w);
}
// How far inside the picture `uv` lies: 1 in its interior, falling smoothly
// to 0 at its edges over `planar.fade` of each side, 0 outside it.
fn planar_inside(uv:vec2<f32>)->f32 {
 let edge=smoothstep(vec2(0.),planar.fade,min(uv,vec2(1.)-uv));
 return edge.x*edge.y;
}
// The confidence in the picture read at `uv` for a surface point whose own
// texel is at `own`: 1 where the lookup stays at its own texel or inside
// the picture's border, falling smoothly to 0 as it nears the picture's
// edge, which no texel lies beyond, so the border's texels are never
// stretched over what the picture does not hold and composition fills the
// rest from the surface's fallback (D-128). It is measured against the
// point's own place in the border: a reflector that runs off the screen's
// edge, where its picture has no guard band, keeps its picture whole to the
// edge wherever its reflected ray stays at its own texel. The fade is the
// screen-edge fade of a screen-space method (Godot ed1daf0's
// `margin_blend`, a smoothstep over its margin; velvet's trace), over the
// picture's own border.
fn planar_confidence(own:vec2<f32>,uv:vec2<f32>)->f32 {
 // Both axes fade at a corner. Even a tiny positive product is the
 // full reference weight for a lookup that stays at its own texel.
 let reference=planar_inside(own);
 let inside=planar_inside(uv);
 if reference==0. {return sign(inside);}
 return saturate(inside/reference);
}
// The picture's radiance, premultiplied by the confidence in it, and that
// confidence, for a surface point `world` of the reflector whose traced
// lobe's normal is `normal`, seen from the viewer's eye. The picture
// holds, at the point's own texel, what the mirror direction reaches and,
// in its depth, how far that is: the texel sampled is where the surface's
// own reflected ray reaches that distance, so a surface in the plane with
// the plane's normal reads its own texel and a mapped normal bends the
// picture by the angle it turns the ray, less for what is near (D-77). A
// ray the normal turns into the plane is mirrored back out of it; one that
// leaves behind the reflected camera reaches nothing the picture holds.
fn planar_lookup(world:vec3<f32>,normal:vec3<f32>)->vec3<f32> {
 let own=planar_uv(planar.picture_from_world*vec4(world,1.));
 var direction=reflect(normalize(world-planar.eye),normal);
 let away=dot(direction,planar.plane.xyz);
 if away<0. {
  direction-=2.*away*planar.plane.xyz;
 }
 let size=vec2<f32>(textureDimensions(planar_picture_depth));
 let texel=clamp(vec2<i32>(own.xy*size),vec2(0),vec2<i32>(size)-vec2(1));
 let depth=textureLoad(planar_picture_depth,texel,0);
 // Nothing drawn (the sky): the ray's direction alone places it.
 var aim=planar.picture_from_world*vec4(direction,0.);
 if depth>0. {
  let hit=planar.world_from_picture*vec4(own.x*2.-1.,1.-own.y*2.,depth,1.);
  aim=planar.picture_from_world*vec4(world+direction*distance(hit.xyz/hit.w,world),1.);
 }
 if aim.w<=0. {
  return vec3(0.);
 }
 let uv=planar_uv(aim).xy;
 return vec3(uv,planar_confidence(own.xy,uv));
}
fn planar_radiance(world:vec3<f32>,normal:vec3<f32>)->vec4<f32> {
 let lookup=planar_lookup(world,normal);
 let uv=lookup.xy;
 let confidence=lookup.z;
 return vec4(max(textureSampleLevel(planar_picture,planar_sampler,uv,0.).rgb,vec3(0.))*confidence,confidence);
}
@fragment fn planar_fs(@builtin(position) position:vec4<f32>)->@location(0) vec4<f32> {
 let p=vec2<i32>(position.xy);
 if planar_coverage_place(planar_coverage,p)!=planar.place {
  discard;
 }
 let size=vec2<f32>(textureDimensions(planar_depth));
 let ndc=vec2(position.x/size.x*2.-1.,1.-position.y/size.y*2.);
 let world=planar.world_from_clip*vec4(ndc,textureLoad(planar_depth,p,0),1.);
 let material=gbuffer_material(textureLoad(planar_material,p,0));
 let normal=gbuffer_reflection_normal(textureLoad(planar_normal,p,0),material.coat);
 return planar_radiance(world.xyz/world.w,normal);
}
