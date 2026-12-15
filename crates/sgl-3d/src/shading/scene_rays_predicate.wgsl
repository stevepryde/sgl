// The one acceptance predicate of every scene ray (the architecture's Ray
// source), whoever found the candidate: the portable walk's triangle solve
// or the hardware's query. It decides a found candidate from the ray in its
// model's space: the receiver's own triangle, visibility group, alpha mode,
// the interval and its open end, side under the ray's side policy from the
// triangle's object-space winding, whether its material casts the shadow
// the ray stands for, and cut-out texels. With it, what makes a ray valid
// and the side policies, which every trace module composes.
// Which sides of a triangle a ray accepts, beside the receiver it leaves:
// a camera-origin ray rejects a single-sided material's back faces, as
// raster culls them; a dynamic GI probe ray and its visibility ray accept
// both sides of every triangle, as Wicked Engine's DDGI trace culls none;
// a ray-traced shadow ray rejects a single-sided material's front faces,
// the shadow maps' rule in a ray's terms (a map draws a single-sided
// caster's front faces from the light, so a ray from the receiver meets
// that caster's back), as Wicked Engine 2ff1d9e's RT shadows cull them
// (screenspaceshadowCS.hlsl 227, RAY_FLAG_CULL_FRONT_FACING_TRIANGLES; MIT,
// src/LICENSE-wicked.txt). A ray leaving a lit face whose origin lies a
// rounding behind it meets that face from behind, which this policy
// accepts: the ray's start past the surface (Wicked's TMin, from an origin
// lifted off it, traced_ray_origin) keeps it from its own receiver.
// A double-sided material occludes from either side under every policy.
// A directional light's ray-traced shadow ray and a dynamic GI probe hit's
// visibility ray toward the directional light both take
// SCENE_SIDES_DIRECTIONAL_BOTH: both sides of every triangle, matching the
// directional cascades' two-sided rasterization, while passing every triangle
// of a material that casts no directional shadow
// (asset::Material::casts_directional_shadow off, the record's
// MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW), whichever side it meets, since
// the cascades' lists leave that material's meshes out
// (Material::casts_directional_shadow); a local light's ray keeps
// SCENE_SIDES_SHADOW (and stops at those materials), as the local atlas draws
// them.
const SCENE_SIDES_AS_RASTER:u32=0u;
const SCENE_SIDES_BOTH:u32=1u;
const SCENE_SIDES_SHADOW:u32=2u;
const SCENE_SIDES_DIRECTIONAL_BOTH:u32=3u;
// A finite ray with a nonempty direction over a nonnegative interval. Its
// finiteness is the exponent-bit test (finite.wgsl), which fast math cannot
// fold away, so no NaN or infinity reaches a ray query, whose behaviour for
// one is undefined (wgpu's ShaderRuntimeChecks::ray_query_initialization_tracking).
fn scene_ray_valid(ray:SceneRay)->bool {
 return all_finite(ray.origin) && all_finite(ray.direction) &&
    ray.origin.w>=0. && ray.direction.w>=ray.origin.w && any(ray.direction.xyz!=vec3(0.));
}

// The winding of the triangle with edges `e1` and `e2` seen along
// `direction`, all in its model's space: positive where the ray meets its
// front, the counter-clockwise side raster draws as front. It is
// Moller-Trumbore's determinant, which the portable walk's solve divides
// by.
fn scene_winding(e1:vec3<f32>,e2:vec3<f32>,direction:vec3<f32>)->f32 {
 return dot(e1,cross(direction,e2));
}

// A triangle a ray found: instance `index`'s triangle `primitive_id` of its
// mesh `mesh_id`, at distance `t` and barycentrics (those of its second and
// third vertices). Only the portable solve supplies `winding`.
struct SceneCandidate {
 index:u32,
 mesh_id:u32,
 primitive_id:u32,
 t:f32,
 barycentrics:vec2<f32>,
 winding:f32,
}

// The predicate's checks that need no triangle solve: whether a ray leaving
// `receiver` (its instance's index plus one and its triangle's first index
// word, zero for none) may stop at triangle `primitive_id` of the mesh whose
// record is at `mesh`, of instance `index`: not the receiver's own triangle
// (a surface-origin straight ray cannot re-intersect it; the caller
// supplies the raster identity, not a distance epsilon), in a visible
// group, and neither blended nor transmissive (rays pass through the
// surfaces the transparent stage draws, which write no depth and cast no
// shadow): blended as raster draws it (material_blends), so an opaque mesh
// of an instance its material override fades is passed through too.
fn scene_accepts_triangle(index:u32,mesh:u32,primitive_id:u32,receiver:vec2<u32>)->bool {
 if receiver.x!=0u && receiver.x==index+1u && receiver.y==scene_source[mesh+SCENE_MESH_INDICES]+primitive_id*3u {
  return false;
 }
 let material=scene_source[mesh+SCENE_MESH_MATERIAL_WORD];
 let group=scene_source[material+SCENE_MATERIAL_VISIBILITY_GROUP];
 if (group&scene_source[SCENE_HEADER_VISIBILITY_MASK])!=group {
  return false;
 }
 let flags=scene_source[material+SCENE_MATERIAL_FLAGS];
 return (flags&MATERIAL_TRANSMISSIVE)==0u && !material_blends(flags,object_override_blends(index));
}

// The rest of the predicate, for `candidate` on the mesh whose record is at
// `mesh`, which scene_accepts_triangle accepted: within the ray's interval
// from its start up to `maximum` (the nearest hit so far, else its end),
// short of the end where the interval is open (`open_end`: visibility to a
// hit at that distance), on a side `sides` (SCENE_SIDES_*) accepts, of a
// material that casts the shadow `sides` stands for, and not a masked
// material's cut-out texel. A rejected candidate never narrows the
// interval.
fn scene_accepts_solved(ray:SceneRay,candidate:SceneCandidate,mesh:u32,maximum:f32,sides:u32,open_end:bool)->bool {
 return scene_accepts_hit(ray,candidate,mesh,maximum,sides,open_end,true,false);
}
fn scene_accepts_hit(ray:SceneRay,candidate:SceneCandidate,mesh:u32,maximum:f32,sides:u32,open_end:bool,check_mask:bool,from_query:bool)->bool {
 if candidate.t<ray.origin.w || candidate.t>maximum {
  return false;
 }
 if open_end && candidate.t>=ray.direction.w {
  return false;
 }
 let material_word=scene_source[mesh+SCENE_MESH_MATERIAL_WORD];
 let flags=scene_source[material_word+SCENE_MATERIAL_FLAGS];
 // A directional light's rays pass a material that casts no directional
 // shadow, whose record only those rays read the bit of.
 if sides==SCENE_SIDES_DIRECTIONAL_BOTH && (scene_source[material_word+SCENE_MATERIAL_BINDING_FLAGS]&MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW)!=0u {
  return false;
 }
 // Only single-sided raster and local-shadow hits need the authored side.
 // A hardware query reconstructs it here from the shown positions so both
 // GI and directional rays skip the geometry and inverse pose (#1118).
 if (sides==SCENE_SIDES_AS_RASTER || sides==SCENE_SIDES_SHADOW) && (flags&MATERIAL_DOUBLE_SIDED)==0u {
  var winding=candidate.winding;
  if from_query {
   let index=candidate.index;
   let triangle=scene_triangle(mesh,candidate.primitive_id);
   let a=scene_shown_position(index,mesh,triangle.x);
   let e1=scene_shown_position(index,mesh,triangle.y)-a;
   let e2=scene_shown_position(index,mesh,triangle.z)-a;
   let direction=(scene_instances[index].inverse_world*vec4(ray.direction.xyz,0.)).xyz;
   winding=scene_winding(e1,e2,direction);
  }
  // A triangle met edge-on (zero winding) has neither side.
  if select(winding>=0.,winding<=0.,sides==SCENE_SIDES_AS_RASTER) {
   return false;
  }
 }
 // A masked material's cut-out texels are no surface to any traversal,
 // nearest, any-hit or visibility, as raster discards them; the test
 // samples the base alpha as a hit's shading does (scene_base_color, times
 // its instance's material override's alpha, as ray_base_color), at the
 // packed UVs and colour, which deformation leaves.
 if check_mask && (flags&MATERIAL_ALPHA_MASK)!=0u {
  let material=scene_material(material_word);
  let b=vec3(1.-candidate.barycentrics.x-candidate.barycentrics.y,candidate.barycentrics);
  let vertices=scene_vertex_words(mesh,candidate.primitive_id);
  let uv=scene_interpolated_uv(scene_mesh_uv_rect(mesh),vertices,b);
  var uv1=vec2(0.);
  if scene_map_on_uv1(material.values.map_uv_bits,MATERIAL_SLOT_BASE) {
   uv1=scene_interpolated_uv1(mesh,scene_triangle(mesh,candidate.primitive_id),b);
  }
  let color=scene_interpolated_color(vertices,b);
  if material_cut_out(material.values,scene_base_color(material,uv,uv1,color,0.).a*object_override_tint(candidate.index).a) {
   return false;
  }
 }
 return true;
}

// The bits of the least normal f32, 2^-126.
const SCENE_LEAST_NORMAL_BITS:u32=0x00800000u;
// The interval start that steps past a hit at nonnegative distance `t`:
// the next f32 above it, since an absolute step rounds back to the same
// distance far from the origin and repeats the hit; at least the least
// normal f32, since a GPU may flush a subnormal start to zero. Above
// f32::MAX it is infinite, past every interval's end (AR-2: shared by
// scene_rays_hardware.wgsl and stages/dynamic_gi/trace.wgsl).
fn scene_ray_after(t:f32)->f32 {
 let bits=select(bitcast<u32>(t),0u,t<=0.);
 return bitcast<f32>(max(bits+1u,SCENE_LEAST_NORMAL_BITS));
}
