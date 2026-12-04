// The portable walk: finite-interval geometry queries through the scene's
// two-level ray source, the instance BVH of each kind, static and moving,
// over the instances' posed model bounds, whose leaves name instance entries,
// then each instance's model BVH with the ray in that model's space, as DXR
// and Vulkan traverse a TLAS and its BLASes (Wald et al. 2003). Binned SAH
// model BVHs and EqualCounts instance BVHs; Moller-Trumbore triangle solve,
// whose candidates the shared predicate decides (scene_rays_predicate.wgsl).
// `scene::rays::bvh` builds every tree, and `scene::rays::instances` the
// instance BVHs, over the instances the hardware path's TLAS does not hold
// on a frame it traces.
// The portable function set (scene_rays_portable.wgsl) and the hardware
// module (scene_rays_hardware.wgsl) both compose it.
// A BVH node's words in the source (`scene::rays::bvh::Node`): its bounds, the
// word after its subtree, and its shape: a leaf's record count in the low
// bits (SCENE_BVH_COUNT_MASK), zero there for an interior node, whose split
// axis lies above them (SCENE_BVH_AXIS_SHIFT). An interior node's first
// child follows it, the side lower along that axis; a leaf's records follow
// the leaf.
const SCENE_BVH_NODE_WORDS:u32=8u;
const SCENE_BVH_NODE_MIN:u32=0u;
const SCENE_BVH_NODE_ESCAPE:u32=3u;
const SCENE_BVH_NODE_MAX:u32=4u;
const SCENE_BVH_NODE_SHAPE:u32=7u;
const SCENE_BVH_COUNT_MASK:u32=255u;
const SCENE_BVH_AXIS_SHIFT:u32=8u;
// A leaf primitive's: a triangle of one of the model's meshes.
const SCENE_BVH_PRIMITIVE_WORDS:u32=2u;
const SCENE_BVH_PRIMITIVE_MESH:u32=0u;
const SCENE_BVH_PRIMITIVE_TRIANGLE:u32=1u;
// An instance BVH leaf's: the index of the instance entry it names.
const SCENE_BVH_INSTANCE_WORDS:u32=1u;
// The most records a leaf names, in either kind of BVH
// (`scene::rays::bvh::LEAF_PRIMITIVES`).
const SCENE_BVH_LEAF_PRIMITIVES:u32=4u;
// A ray's kinds of instance, as bits: the instance BVHs the walk takes
// and, on the hardware path, the TLAS instance masks its cull mask selects
// (`scene::rays::acceleration`, `MASK_STATIC` and `MASK_MOVING`).
const SCENE_KIND_STATIC:u32=1u;
const SCENE_KIND_MOVING:u32=2u;
const SCENE_KINDS_ALL:u32=SCENE_KIND_STATIC|SCENE_KIND_MOVING;
// The most BVH nodes one ray visits across its instance walk and the model
// walks it starts (AR-12), as AMD's FidelityFX SSSR caps a ray's hierarchy
// lookups at `max_traversal_intersections` (FidelityFX SDK
// samples/hybridreflections/shaders/ffx_sssr_intersect.h, revision
// c6efa6bf7f2027b3ec94f28578bb5965eabb9e55). On the CPU, the most a ray
// visited in this walk was 2,081 over a 2-million-triangle terrain at grazing
// angles, 1,173 inside half a million foliage triangles and 19,238 across a
// forest of 40,000 instances of a 5,000-triangle tree at 0 to 3 degrees
// (#160), with median-split model BVHs. Rebuilt with surface area model BVHs
// (#187), a forest of that size took at most 24,977 where its median-split
// one took 29,027, and a terrain 1,799 where it took 2,153; the cap is over
// twice the forest's. Those walks took every node's first child first. A
// nearest-hit walk now takes the nearer one first (D-122, #965) and visits
// fewer: on the GPU, the worst of a million rays over a 259,000-triangle
// terrain, a city of 12,000 boxes and a forest of 3,000 instances of a
// 3,000-triangle tree visited 338, 226 and 991 nodes where the fixed order's
// visited 460, 1,700 and 4,563. A ray that reaches the cap reports a miss.
const SCENE_BVH_MOST_VISITS:u32=65536u;
// A walk of a BVH ends whatever the source holds, so corrupt words (a stale
// range, a rebase error) cost a wrong answer, never an unbounded loop that
// hangs the GPU: a ray visits at most SCENE_BVH_MOST_VISITS nodes; every node
// a walk visits lies whole within its stretch of the source, which ends
// within the source; a node's subtree ends after the node and within that
// stretch, so a walk stops at an escape that does not, and its ray reports a
// miss as at the cap; and a leaf names at most a leaf's records, all within
// the source.
// Counts one more node visit of a ray's `visits`, false once the ray has
// made SCENE_BVH_MOST_VISITS, after which it stays exhausted.
fn scene_bvh_visit(visits:ptr<function,u32>)->bool {
 if *visits>=SCENE_BVH_MOST_VISITS {
  *visits=SCENE_BVH_MOST_VISITS+1u;
  return false;
 }
 *visits+=1u;
 return true;
}
// Whether a ray's walks stopped at SCENE_BVH_MOST_VISITS or at a link that
// does not lead forward: either way the ray reports a miss.
fn scene_bvh_exhausted(visits:u32)->bool {
 return visits>SCENE_BVH_MOST_VISITS;
}
// What a pipeline that observes its rays (feature diagnostics: the dynamic
// GI stage's observation) counts of its invocation's walks so far: the
// queries, the nodes their walks visited, and those that stopped at
// SCENE_BVH_MOST_VISITS or at a link that does not lead forward. Every
// other pipeline leaves ray_observation_enabled off and counts nothing.
override ray_observation_enabled:bool=false;
struct SceneRayWalks {
 queries:u32,
 visits:u32,
 exhausted:u32,
}
var<private> scene_ray_walks:SceneRayWalks;
// Counts one query whose walks visited `visits` nodes.
fn scene_observe_walks(visits:u32) {
 if ray_observation_enabled {
  scene_ray_walks.queries+=1u;
  scene_ray_walks.visits+=min(visits,SCENE_BVH_MOST_VISITS);
  scene_ray_walks.exhausted+=select(0u,1u,scene_bvh_exhausted(visits));
 }
}
// Leaf `node`'s first record and how many of `words` each its `shape` names.
fn scene_bvh_leaf(node:u32,shape:u32,words:u32)->vec2<u32> {
 let first=node+SCENE_BVH_NODE_WORDS;
 let length=arrayLength(&scene_source);
 let room=select(0u,(length-first)/words,first<length);
 return vec2(first,min(min(shape&SCENE_BVH_COUNT_MASK,SCENE_BVH_LEAF_PRIMITIVES),room));
}
// A ray as the walk of one BVH tests boxes with it, in that BVH's space,
// made once a walk (#965): the walk divided by the direction six times a
// node before. Wicked Engine's software traversal multiplies by a
// reciprocal direction likewise (2ff1d9e `raytracingHF.hlsli`,
// `rcpDirection`, MIT), and PBRT's (4e, section 6.8.2, `invDir`).
struct SceneSlabRay {
 origin:vec3<f32>,
 direction:vec3<f32>,
 // The direction's reciprocal along each axis the ray crosses the slabs
 // of, 1 along the others.
 inverse:vec3<f32>,
 // The axes whose slabs the ray runs along instead: its direction there
 // is zero, of either sign, or below the least normal float, whose
 // reciprocal can overflow and which a GPU may read as zero.
 along:vec3<bool>,
 // A bit an axis the ray travels down.
 descending:u32,
}
const SCENE_SLAB_LEAST_CROSSING:f32=1.17549435e-38;
fn scene_slab_ray(origin:vec3<f32>,direction:vec3<f32>,ordered:bool)->SceneSlabRay {
 let along=abs(direction)<vec3(SCENE_SLAB_LEAST_CROSSING);
 var descending=0u;
 if ordered {
  descending=select(0u,1u,direction.x<0.)|select(0u,2u,direction.y<0.)|select(0u,4u,direction.z<0.);
 }
 return SceneSlabRay(origin,direction,vec3(1.)/select(direction,vec3(1.),along),along,descending);
}
// Where a ray crosses a pair of an axis's planes, `difference` from its
// origin. The product can overflow for a finite, nearly parallel direction.
// Saturate that endpoint before min/max, preserving overlap with finite
// nonnegative t.
fn scene_slab_endpoints(difference:vec3<f32>,inverse:vec3<f32>)->vec3<f32> {
 let t=difference*inverse;
 let finite=(bitcast<vec3<u32>>(t)&vec3(FINITE_EXPONENT_BITS))!=vec3(FINITE_EXPONENT_BITS);
 let beyond=select(vec3(-3.402823466e+38),vec3(3.402823466e+38),(difference<vec3(0.))==(inverse<vec3(0.)));
 return select(beyond,t,finite);
}
// The end of a box's interval, widened so the rounding of a reciprocal's
// product never hides a box the exact slabs meet (PBRT 4e, section 6.8.2,
// "Conservative ray-bounds intersections": an endpoint (x-o)*(1/d) carries
// three roundings, of e=2^-24 each where every one is correctly rounded, and
// widening the end by (1+3e)/(1-3e) covers both endpoints'). WGSL rounds a
// difference and a product correctly but allows a quotient 2.5 ULP, at most
// 5e (W3C WGSL, section 15.7.4.1), so an endpoint here carries 7e
// and the end is widened by 1+16e, which is 1+2^-20, over the (1+7e)/(1-7e)
// that covers them. The interval's end, the nearest hit so far or the
// ray's, is widened with the box's, so a box that starts exactly at it is
// met and the triangle solve decides. A valid ray's interval starts at
// zero or later, so an end below zero stays behind it. An end past the
// widest float it could widen takes the largest.
const SCENE_SLAB_WIDENING:f32=1.00000095367432;
fn scene_slab_end(far:f32)->f32 {
 return select(far*SCENE_SLAB_WIDENING,3.402823466e+38,far>3.4e+38);
}
// Whether the ray meets node `node`'s box within its interval.
fn scene_portable_bounds(node:u32,ray:SceneSlabRay,minimum:f32,maximum:f32)->bool {
 let lo=scene_v3(node+SCENE_BVH_NODE_MIN);
 let hi=scene_v3(node+SCENE_BVH_NODE_MAX);
 let a=scene_slab_endpoints(lo-ray.origin,ray.inverse);
 let b=scene_slab_endpoints(hi-ray.origin,ray.inverse);
 // An axis the ray runs along bounds no interval.
 let low=select(min(a,b),vec3(-3.402823466e+38),ray.along);
 let high=select(max(a,b),vec3(3.402823466e+38),ray.along);
 let near=max(max(minimum,low.x),max(low.y,low.z));
 let far=min(min(maximum,high.x),min(high.y,high.z));
 // Along such an axis the ray stays where it starts, or strays by what
 // a direction below the least normal float moves it over its interval:
 // the box must hold some of that stretch.
 if any(ray.along) {
  let start=ray.origin+ray.direction*minimum;
  let end=ray.origin+ray.direction*maximum;
  if any(ray.along&((max(start,end)<lo)|(min(start,end)>hi))) {
   return false;
  }
 }
 return near<=scene_slab_end(far);
}
// The stretches of a ray's BVHs its walks have put off, each a first node
// and the word it ends before. Where a nearest-hit ray travels down an
// interior node's split axis, its second child is the nearer, so the walk
// takes it first and puts off the first child and what follows the node,
// as PBRT orders a node's children by the sign of the ray's direction
// along its split axis (4e, section 7.3.5, `dirIsNeg[node->axis]`); a
// stretch's first node is tested against the nearest hit when the walk
// reaches it, which skips it whole once a nearer hit is known. It replaces
// the escape links' fixed first-child-first order for those rays (D-122,
// #965). An any-hit ray keeps the links' order: its first hit ends it, and
// ordering it saved no visits and cost time.
// A walk has put off no more stretches than it has interior nodes above
// it, so a list this long orders an instance BVH and a model BVH of about
// this many levels between them; PBRT's stack holds as many nodes (pbrt-v4
// b4ce968 `BVHAggregate::Intersect`, `nodesToVisit[64]`), and Hyperdrive's
// world reaches 25 levels (`scene::rays::bvh`, `MOST_SAH_DEPTH`). Wicked
// Engine's software traversal ends a ray that overflows its stack of 32
// (2ff1d9e `raytracingHF.hlsli`, `RAYTRACE_STACKSIZE`; MIT); here a full
// list costs only the order: the walk takes that node's children in the
// links' order, which needs no list, so no depth of tree loses a hit. One
// list serves a ray's instance walk and each model walk inside it, which
// empties what it added before it ends.
const SCENE_BVH_MOST_DEFERRED:u32=64u;
struct SceneBvhDeferred {
 stretches:array<vec2<u32>,SCENE_BVH_MOST_DEFERRED>,
 count:u32,
}
// One BVH's walk: the node it visits next, the word its stretch ends
// before, and how many deferred stretches are not its own.
struct SceneBvhWalk {
 node:u32,
 stop:u32,
 base:u32,
}
// The walk of the BVH at `root`, zero for none, whose deferred stretches
// follow the `base` already there.
fn scene_bvh_walk(root:u32,base:u32)->SceneBvhWalk {
 let length=arrayLength(&scene_source);
 if root==0u || length<SCENE_BVH_NODE_WORDS || root>length-SCENE_BVH_NODE_WORDS {
  return SceneBvhWalk(0u,0u,base);
 }
 return SceneBvhWalk(root,min(scene_source[root+SCENE_BVH_NODE_ESCAPE],length),base);
}
// Moves `walk` on to `next`, or, where its stretch ends there, to the
// stretch it put off last. No stretch is empty, so one step suffices.
fn scene_bvh_move(walk:ptr<function,SceneBvhWalk>,deferred:ptr<function,SceneBvhDeferred>,next:u32) {
 (*walk).node=next;
 if next>=(*walk).stop && (*deferred).count>(*walk).base {
  (*deferred).count-=1u;
  let stretch=(*deferred).stretches[(*deferred).count];
  (*walk).node=stretch.x;
  (*walk).stop=stretch.y;
 }
}
// The next leaf of `walk` whose box the ray meets within `minimum` and
// `maximum`, zero once the walk is over or the ray exhausted; the walk
// resumes after it. Each turn visits one node, so a ray's visits bound the
// turns of every call.
fn scene_bvh_next_leaf(walk:ptr<function,SceneBvhWalk>,deferred:ptr<function,SceneBvhDeferred>,ray:SceneSlabRay,minimum:f32,maximum:f32,visits:ptr<function,u32>)->u32 {
 for(var turns=0u;turns<SCENE_BVH_MOST_VISITS;turns++) {
  let node=(*walk).node;
  let stop=(*walk).stop;
  if node>=stop || !scene_bvh_visit(visits) {
   return 0u;
  }
  // A node lies whole within its stretch, and its subtree ends after it
  // and within the stretch.
  var escape=0u;
  if stop-node>=SCENE_BVH_NODE_WORDS {
   escape=scene_source[node+SCENE_BVH_NODE_ESCAPE];
  }
  if escape<node+SCENE_BVH_NODE_WORDS || escape>stop {
   *visits=SCENE_BVH_MOST_VISITS+1u;
   return 0u;
  }
  if !scene_portable_bounds(node,ray,minimum,maximum) {
   scene_bvh_move(walk,deferred,escape);
   continue;
  }
  let shape=scene_source[node+SCENE_BVH_NODE_SHAPE];
  if (shape&SCENE_BVH_COUNT_MASK)!=0u {
   scene_bvh_move(walk,deferred,escape);
   return node;
  }
  // An interior node: its first child follows it, and its second follows
  // the first's subtree.
  let first=node+SCENE_BVH_NODE_WORDS;
  scene_bvh_move(walk,deferred,first);
  let down=((ray.descending>>((shape>>SCENE_BVH_AXIS_SHIFT)&31u))&1u)!=0u;
  if !down || escape-first<SCENE_BVH_NODE_WORDS || (*deferred).count+2u>SCENE_BVH_MOST_DEFERRED {
   continue;
  }
  let second=scene_source[first+SCENE_BVH_NODE_ESCAPE];
  if second<=first || second>=escape {
   continue;
  }
  // The second child first, then the first, then what follows the node.
  if escape<stop {
   (*deferred).stretches[(*deferred).count]=vec2(escape,stop);
   (*deferred).count+=1u;
  }
  (*deferred).stretches[(*deferred).count]=vec2(first,second);
  (*deferred).count+=1u;
  (*walk).node=second;
  (*walk).stop=escape;
 }
 return 0u;
}

// Instance `index`'s triangle `primitive_id` of its mesh `mesh_id` met by the
// ray in its model's space (`origin`, `direction`) closer than `maximum`:
// the Moller-Trumbore solve, whose candidate the shared predicate decides.
// Keep geometric arithmetic, intervals and materials identical.
fn scene_intersect_primitive(ray:SceneRay,index:u32,mesh_id:u32,primitive_id:u32,origin:vec3<f32>,direction:vec3<f32>,maximum:f32,receiver:vec2<u32>,sides:u32,open_end:bool)->RawSceneHit {
 let miss=RawSceneHit(vec4(0u),vec4(0.));
 let mesh=scene_instances[index].mesh_word+mesh_id*SCENE_MESH_WORDS;
 if !scene_accepts_triangle(index,mesh,primitive_id,receiver) {
  return miss;
 }
 let vertices=scene_vertex_words(mesh,primitive_id);
 let a=scene_vertex_position(vertices.x);
 let e1=scene_vertex_position(vertices.y)-a;
 let e2=scene_vertex_position(vertices.z)-a;
 let p=cross(direction,e2);
 let determinant=scene_winding(e1,e2,direction);
 // No grazing-angle epsilon: a small nonzero determinant is a valid solve.
 if !finite(determinant) || determinant==0. {
  return miss;
 }
 let offset=origin-a;
 let q=cross(offset,e1);
 let u=dot(offset,p)/determinant;
 let v=dot(direction,q)/determinant;
 let t=dot(e2,q)/determinant;
 if !all_finite(vec4(t,u,v,0.)) {
  return miss;
 }
 if u<0. || v<0. || u+v>1. {
  return miss;
 }
 let candidate=SceneCandidate(index,mesh_id,primitive_id,t,vec2(u,v),determinant);
 if !scene_accepts_solved(ray,candidate,mesh,maximum,sides,open_end) {
  return miss;
 }
 return RawSceneHit(vec4(1u,index,mesh_id,primitive_id),vec4(t,u,v,0.));
}

// Instance `index`'s nearest accepted hit closer than `maximum`, or with
// `any_hit` its first: its model's BVH walked with the ray in model space.
// A leaf names only instances whose model has triangles.
fn scene_trace_model(index:u32,ray:SceneRay,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool,maximum_before:f32,visits:ptr<function,u32>,deferred:ptr<function,SceneBvhDeferred>)->RawSceneHit {
 var closest=RawSceneHit(vec4(0u),vec4(0.));
 let instance=scene_instances[index];
 // Do not normalize the transformed direction: retaining its magnitude
 // preserves WORLD t under arbitrary scale.
 let origin=(instance.inverse_world*vec4(ray.origin.xyz,1.)).xyz;
 let direction=(instance.inverse_world*vec4(ray.direction.xyz,0.)).xyz;
 if !all_finite(vec4(origin,0.)) || !all_finite(vec4(direction,0.)) {
  return closest;
 }
 var maximum=maximum_before;
 let slabs=scene_slab_ray(origin,direction,!any_hit);
 var walk=scene_bvh_walk(instance.bvh_root,(*deferred).count);
 // Each leaf costs the ray a visit, which bound the leaves too.
 for(var leaves=0u;leaves<SCENE_BVH_MOST_VISITS;leaves++) {
  let node=scene_bvh_next_leaf(&walk,deferred,slabs,ray.origin.w,maximum,visits);
  if node==0u {
   break;
  }
  let leaf_records=scene_bvh_leaf(node,scene_source[node+SCENE_BVH_NODE_SHAPE],SCENE_BVH_PRIMITIVE_WORDS);
  for(var primitive=0u;primitive<leaf_records.y;primitive++) {
   let leaf=leaf_records.x+primitive*SCENE_BVH_PRIMITIVE_WORDS;
   let mesh_id=scene_source[leaf+SCENE_BVH_PRIMITIVE_MESH];
   let primitive_id=scene_source[leaf+SCENE_BVH_PRIMITIVE_TRIANGLE];
   let hit=scene_intersect_primitive(ray,index,mesh_id,primitive_id,origin,direction,maximum,receiver,sides,open_end);
   if hit.intersection.x==0u {
    continue;
   }
   maximum=hit.coords.x;
   closest=hit;
   if any_hit {
    return closest;
   }
  }
 }
 return closest;
}

// The instance BVH at `root` (a header root, zero when it bounds nothing)
// walked with the world-space ray after `nearest`: the nearest accepted hit
// closer than it, or with `any_hit` the first; else `nearest`.
fn scene_trace_instances(root:u32,ray:SceneRay,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool,nearest:RawSceneHit,visits:ptr<function,u32>,deferred:ptr<function,SceneBvhDeferred>)->RawSceneHit {
 var closest=nearest;
 if root==0u {
  return closest;
 }
 var maximum=select(ray.direction.w,nearest.coords.x,nearest.intersection.x!=0u);
 let slabs=scene_slab_ray(ray.origin.xyz,ray.direction.xyz,!any_hit);
 var walk=scene_bvh_walk(root,(*deferred).count);
 // Each leaf costs the ray a visit, which bound the leaves too.
 for(var leaves=0u;leaves<SCENE_BVH_MOST_VISITS;leaves++) {
  let node=scene_bvh_next_leaf(&walk,deferred,slabs,ray.origin.w,maximum,visits);
  if node==0u {
   break;
  }
  let leaf_records=scene_bvh_leaf(node,scene_source[node+SCENE_BVH_NODE_SHAPE],SCENE_BVH_INSTANCE_WORDS);
  for(var leaf=0u;leaf<leaf_records.y;leaf++) {
   let index=scene_source[leaf_records.x+leaf*SCENE_BVH_INSTANCE_WORDS];
   let hit=scene_trace_model(index,ray,any_hit,receiver,sides,open_end,maximum,visits,deferred);
   if hit.intersection.x==0u {
    continue;
   }
   maximum=hit.coords.x;
   closest=hit;
   if any_hit {
    return closest;
   }
  }
 }
 return closest;
}

// The walk of a valid ray over the instance BVHs of `kinds`
// (SCENE_KIND_*), the static one first, then the moving one within its
// nearest hit: the nearest accepted hit nearer than `nearest`, or with
// `any_hit` the first, leaving `receiver`, accepting `sides`, its
// interval's end excluded when `open_end`; else `nearest`. The two walks
// share one visit budget, and a ray that exhausts it reports a miss.
fn scene_walk(ray:SceneRay,kinds:u32,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool,nearest:RawSceneHit)->RawSceneHit {
 let miss=RawSceneHit(vec4(0u),vec4(0.));
 var hit=nearest;
 var visits=0u;
 var deferred:SceneBvhDeferred;
 if (kinds&SCENE_KIND_STATIC)!=0u {
  hit=scene_trace_instances(scene_source[SCENE_HEADER_STATIC_ROOT],ray,any_hit,receiver,sides,open_end,hit,&visits,&deferred);
  if scene_bvh_exhausted(visits) {
   scene_observe_walks(visits);
   return miss;
  }
  if any_hit && hit.intersection.x!=0u {
   scene_observe_walks(visits);
   return hit;
  }
 }
 if (kinds&SCENE_KIND_MOVING)!=0u {
  hit=scene_trace_instances(scene_source[SCENE_HEADER_MOVING_ROOT],ray,any_hit,receiver,sides,open_end,hit,&visits,&deferred);
 }
 scene_observe_walks(visits);
 if scene_bvh_exhausted(visits) {
  return miss;
 }
 return hit;
}
