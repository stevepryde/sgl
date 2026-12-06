// The portable walk: finite-interval geometry queries through the scene's
// two-level ray source, the instance BVH of each kind, static and moving,
// over the instances' posed model bounds, whose leaves name instance entries,
// then each instance's model BVH with the ray in that model's space, as DXR
// and Vulkan traverse a TLAS and its BLASes (Wald et al. 2003). Binned SAH
// model BVHs and EqualCounts instance BVHs; 64-byte quantized 4-wide QBVH4
// interior nodes (Ylitie et al. 2017) unpacked with `unpack4x8unorm` and
// slab-tested simultaneously in `vec4<f32>` by exact `t_near` distance, with
// early-out Moller-Trumbore triangle solves whose candidates the shared
// predicate decides (scene_rays_predicate.wgsl).
// `scene::rays::bvh` builds every tree, and `scene::rays::instances` the
// instance BVHs, over the instances the hardware path's TLAS does not hold
// on a frame it traces.
// The portable function set (scene_rays_portable.wgsl) and the hardware
// module (scene_rays_hardware.wgsl) both compose it.
//
// An interior QBVH4 node's words in the source (`scene::rays::bvh::Node`):
// 16 words (64 bytes, one GPU cache line) holding `base_min` (words 0..3),
// packed power-of-2 axis exponents (word 3), quantized child min bounds
// (words 4..7), `escape` (word 7), quantized child max bounds (words 8..11),
// padding (word 11), and 4 child references (words 12..16; `0` = unused,
// SCENE_BVH_LEAF_BIT = leaf whose first word is its primitive count).
const SCENE_BVH_NODE_WORDS:u32=16u;
const SCENE_BVH_NODE_BASE_MIN:u32=0u;
const SCENE_BVH_NODE_EXPONENTS:u32=3u;
const SCENE_BVH_NODE_QMIN:u32=4u;
const SCENE_BVH_NODE_ESCAPE:u32=7u;
const SCENE_BVH_NODE_QMAX:u32=8u;
const SCENE_BVH_NODE_CHILDREN:u32=12u;
const SCENE_BVH_LEAF_BIT:u32=0x80000000u;
// A leaf primitive's inline geometry and identity: precomputed (v0, e1, e2)
// in model space plus (mesh, triangle), eliminating dependent index/vertex
// pointer chases during traversal.
const SCENE_BVH_PRIMITIVE_WORDS:u32=11u;
const SCENE_BVH_PRIMITIVE_V0:u32=0u;
const SCENE_BVH_PRIMITIVE_MESH:u32=3u;
const SCENE_BVH_PRIMITIVE_E1:u32=4u;
const SCENE_BVH_PRIMITIVE_TRIANGLE:u32=7u;
const SCENE_BVH_PRIMITIVE_E2:u32=8u;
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
// c6efa6bf7f2027b3ec94f28578bb5965eabb9e55). A ray that reaches the cap
// reports a miss.
const SCENE_BVH_MOST_VISITS:u32=65536u;
// Compact per-ray traversal stack (32 u32 entries = 128 bytes, 4x smaller
// than the prior 512-byte deferred stack) shared by the instance walk and the
// model walks it starts (AR-12). In a 4-wide QBVH4, 32 entries covers deep
// multi-million-triangle trees; if an arbitrarily deep tree ever fills it,
// traversal falls back to an exact escape-link walk so no hit is lost.
const SCENE_BVH_STACK_SIZE:u32=32u;
const SCENE_BVH_MISS_T:f32=3.402823466e+38;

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

// Leaf `leaf_ref`'s first record and how many of `words` each its count word
// names, clamped to SCENE_BVH_LEAF_PRIMITIVES and the source length.
fn scene_bvh_leaf(leaf_ref:u32,words:u32)->vec2<u32> {
 let addr=leaf_ref&(~SCENE_BVH_LEAF_BIT);
 let length=arrayLength(&scene_source);
 if addr==0u || addr>=length {
  return vec2(0u,0u);
 }
 let first=addr+1u;
 let room=select(0u,(length-first)/words,first<length);
 return vec2(first,min(min(scene_source[addr],SCENE_BVH_LEAF_PRIMITIVES),room));
}

fn scene_bvh_leaf_valid(leaf_ref:u32,length:u32)->bool {
 let addr=leaf_ref&(~SCENE_BVH_LEAF_BIT);
 return addr>0u && addr<length;
}

// A ray as the walk of one BVH tests boxes with it, in that BVH's space,
// precomputing reciprocal direction once per BVH walk (Wicked Engine
// `raytracingHF.hlsli` `rcpDirection`, MIT; PBRT 4e section 6.8.2 `invDir`).
const SCENE_SLAB_MIN_DIR:f32=1e-18;
struct SceneSlabRay {
 origin:vec3<f32>,
 direction:vec3<f32>,
 inv_dir:vec3<f32>,
 along:vec3<bool>,
 has_along:bool,
}
fn scene_slab_ray(origin:vec3<f32>,direction:vec3<f32>)->SceneSlabRay {
 let along=abs(direction)<vec3(SCENE_SLAB_MIN_DIR);
 let inv_dir=vec3(1.)/select(direction,vec3(1.),along);
 return SceneSlabRay(origin,direction,inv_dir,along,any(along));
}

// Conservative slab widening factor: inverse of (1 + 2^-20) covering PBRT 4e
// section 6.8.2 plus WGSL's 2.5 ULP quotient tolerance (W3C WGSL 15.7.4.1).
const SCENE_SLAB_INV_WIDENING:f32=0.99999904632659;

// Tests all 4 quantized children of QBVH4 interior node `node` simultaneously
// against `ray` over `[minimum, maximum]`. Returns a 4-bit hit mask, the 4
// child references, and their `t_near` distances.
struct SceneNode4Hits {
 mask:u32,
 children:vec4<u32>,
 t_near:vec4<f32>,
}
fn scene_node4_intersect(node:u32,ray:SceneSlabRay,minimum:f32,maximum:f32)->SceneNode4Hits {
 let base_rel=scene_v3(node+SCENE_BVH_NODE_BASE_MIN)-ray.origin;
 let exp_word=scene_source[node+SCENE_BVH_NODE_EXPONENTS];
 let scale=vec3<f32>(
  bitcast<f32>((exp_word&0xffu)<<23u),
  bitcast<f32>(((exp_word>>8u)&0xffu)<<23u),
  bitcast<f32>(((exp_word>>16u)&0xffu)<<23u),
 );
 let qmin_x=unpack4x8unorm(scene_source[node+SCENE_BVH_NODE_QMIN]);
 let qmax_x=unpack4x8unorm(scene_source[node+SCENE_BVH_NODE_QMAX]);
 let qmin_y=unpack4x8unorm(scene_source[node+SCENE_BVH_NODE_QMIN+1u]);
 let qmax_y=unpack4x8unorm(scene_source[node+SCENE_BVH_NODE_QMAX+1u]);
 let qmin_z=unpack4x8unorm(scene_source[node+SCENE_BVH_NODE_QMIN+2u]);
 let qmax_z=unpack4x8unorm(scene_source[node+SCENE_BVH_NODE_QMAX+2u]);
 let o_inv=base_rel*ray.inv_dir;
 let s_inv=scale*ray.inv_dir;
 let tx0=qmin_x*s_inv.x+o_inv.x;
 let tx1=qmax_x*s_inv.x+o_inv.x;
 let ty0=qmin_y*s_inv.y+o_inv.y;
 let ty1=qmax_y*s_inv.y+o_inv.y;
 let tz0=qmin_z*s_inv.z+o_inv.z;
 let tz1=qmax_z*s_inv.z+o_inv.z;
 var tmin_x=min(tx0,tx1);
 var tmax_x=max(tx0,tx1);
 var tmin_y=min(ty0,ty1);
 var tmax_y=max(ty0,ty1);
 var tmin_z=min(tz0,tz1);
 var tmax_z=max(tz0,tz1);
 var alive=vec4<bool>(true);
 if ray.has_along {
  let along_dir=select(vec3(0.),ray.direction,ray.along);
  let s=along_dir*minimum;
  let e=along_dir*maximum;
  let lo_s=min(s,e);
  let hi_s=max(s,e);
  if ray.along.x {
   let dx0=qmin_x*scale.x+base_rel.x;
   let dx1=qmax_x*scale.x+base_rel.x;
   alive=alive&(vec4(hi_s.x)>=dx0)&(vec4(lo_s.x)<=dx1);
   tmin_x=vec4(-SCENE_BVH_MISS_T);
   tmax_x=vec4(SCENE_BVH_MISS_T);
  }
  if ray.along.y {
   let dy0=qmin_y*scale.y+base_rel.y;
   let dy1=qmax_y*scale.y+base_rel.y;
   alive=alive&(vec4(hi_s.y)>=dy0)&(vec4(lo_s.y)<=dy1);
   tmin_y=vec4(-SCENE_BVH_MISS_T);
   tmax_y=vec4(SCENE_BVH_MISS_T);
  }
  if ray.along.z {
   let dz0=qmin_z*scale.z+base_rel.z;
   let dz1=qmax_z*scale.z+base_rel.z;
   alive=alive&(vec4(hi_s.z)>=dz0)&(vec4(lo_s.z)<=dz1);
   tmin_z=vec4(-SCENE_BVH_MISS_T);
   tmax_z=vec4(SCENE_BVH_MISS_T);
  }
 }
 let t_near=max(max(vec4(minimum),tmin_x),max(tmin_y,tmin_z));
 let t_far=min(min(vec4(maximum),tmax_x),min(tmax_y,tmax_z));
 let c=vec4<u32>(
  scene_source[node+SCENE_BVH_NODE_CHILDREN],
  scene_source[node+SCENE_BVH_NODE_CHILDREN+1u],
  scene_source[node+SCENE_BVH_NODE_CHILDREN+2u],
  scene_source[node+SCENE_BVH_NODE_CHILDREN+3u],
 );
 let hit=alive&(c!=vec4(0u))&(t_near*SCENE_SLAB_INV_WIDENING<=t_far);
 let mask=select(0u,1u,hit.x)|select(0u,2u,hit.y)|select(0u,4u,hit.z)|select(0u,8u,hit.w);
 return SceneNode4Hits(mask,select(vec4(0u),c,hit),select(vec4(SCENE_BVH_MISS_T),t_near,hit));
}

// Compact per-ray traversal stack (128 bytes of node refs).
struct SceneBvhStack {
 nodes:array<u32,SCENE_BVH_STACK_SIZE>,
 top:u32,
}

// Cold-path exact escape-link state (only used if the 32-entry QBVH4 stack
// fills on an arbitrarily deep tree).
struct SceneBvhOverflow {
 next:u32,
 stop:u32,
 leaf_node:u32,
 leaf_mask:u32,
}

fn scene_bvh_overflow_step(
 ov:ptr<function,SceneBvhOverflow>,
 ray:SceneSlabRay,
 minimum:f32,
 maximum:f32,
 visits:ptr<function,u32>,
 length:u32,
)->u32 {
 if (*ov).leaf_mask!=0u {
  let slot=countTrailingZeros((*ov).leaf_mask);
  (*ov).leaf_mask&=(*ov).leaf_mask-1u;
  let leaf=scene_source[(*ov).leaf_node+SCENE_BVH_NODE_CHILDREN+slot];
  if !scene_bvh_leaf_valid(leaf,length) {
   *visits=SCENE_BVH_MOST_VISITS+1u;
   return 0u;
  }
  return leaf;
 }
 let o=(*ov).next;
 let stop=(*ov).stop;
 if !scene_bvh_visit(visits) {
  return 0u;
 }
 if o+SCENE_BVH_NODE_WORDS>stop || stop>length {
  *visits=SCENE_BVH_MOST_VISITS+1u;
  return 0u;
 }
 let escape_o=scene_source[o+SCENE_BVH_NODE_ESCAPE];
 if escape_o<o+SCENE_BVH_NODE_WORDS || escape_o>stop {
  *visits=SCENE_BVH_MOST_VISITS+1u;
  return 0u;
 }
 let res=scene_node4_intersect(o,ray,minimum,maximum);
 var next_o=escape_o;
 var leaf_mask=0u;
 for(var i=0u;i<4u;i++) {
  let child=res.children[i];
  if child==0u {
   continue;
  }
  if (child&SCENE_BVH_LEAF_BIT)!=0u {
   leaf_mask|=1u<<i;
  } else {
   if child<=o || child>=escape_o {
    *visits=SCENE_BVH_MOST_VISITS+1u;
    return 0u;
   }
   if next_o==escape_o {
    next_o=child;
   }
  }
 }
 (*ov).next=select(next_o,0u,next_o>=stop);
 if leaf_mask!=0u {
  let slot=countTrailingZeros(leaf_mask);
  (*ov).leaf_node=o;
  (*ov).leaf_mask=leaf_mask&(leaf_mask-1u);
  let leaf=res.children[slot];
  if !scene_bvh_leaf_valid(leaf,length) {
   *visits=SCENE_BVH_MOST_VISITS+1u;
   return 0u;
  }
  return leaf;
 }
 return 0u;
}

// Processes a 3- or 4-child hit of interior node `node`, pushing deferred
// siblings onto `stack` (or entering `ov` on overflow) and returning the
// nearest child to descend into next (`0u` if overflow was entered or corrupt).
fn scene_bvh_push_many(
 node:u32,
 res:SceneNode4Hits,
 any_hit:bool,
 stack:ptr<function,SceneBvhStack>,
 ov:ptr<function,SceneBvhOverflow>,
 visits:ptr<function,u32>,
 length:u32,
)->u32 {
 var c0=res.children.x; var c1=res.children.y; var c2=res.children.z; var c3=res.children.w;
 var t0=res.t_near.x; var t1=res.t_near.y; var t2=res.t_near.z; var t3=res.t_near.w;
 if any_hit {
  t0=select(t0,-1.,(c0&SCENE_BVH_LEAF_BIT)!=0u);
  t1=select(t1,-1.,(c1&SCENE_BVH_LEAF_BIT)!=0u);
  t2=select(t2,-1.,(c2&SCENE_BVH_LEAF_BIT)!=0u);
  t3=select(t3,-1.,(c3&SCENE_BVH_LEAF_BIT)!=0u);
 }
 if t1<t0 { let tc=c0; c0=c1; c1=tc; let tt=t0; t0=t1; t1=tt; }
 if t3<t2 { let tc=c2; c2=c3; c3=tc; let tt=t2; t2=t3; t3=tt; }
 if t2<t0 { let tc=c0; c0=c2; c2=tc; let tt=t0; t0=t2; t2=tt; }
 if t3<t1 { let tc=c1; c1=c3; c3=tc; let tt=t1; t1=t3; t3=tt; }
 if t2<t1 { let tc=c1; c1=c2; c2=tc; let tt=t1; t1=t2; t2=tt; }
 let push_count=select(0u,1u,c1!=0u)+select(0u,1u,c2!=0u)+select(0u,1u,c3!=0u);
 if (*stack).top+push_count<=SCENE_BVH_STACK_SIZE {
  if c3!=0u {
   (*stack).nodes[(*stack).top]=c3;
   (*stack).top+=1u;
  }
  if c2!=0u {
   (*stack).nodes[(*stack).top]=c2;
   (*stack).top+=1u;
  }
  if c1!=0u {
   (*stack).nodes[(*stack).top]=c1;
   (*stack).top+=1u;
  }
  return c0;
 }
 let escape=scene_source[node+SCENE_BVH_NODE_ESCAPE];
 if escape<node+SCENE_BVH_NODE_WORDS || escape>length {
  *visits=SCENE_BVH_MOST_VISITS+1u;
  return 0u;
 }
 (*ov).next=node;
 (*ov).stop=escape;
 (*ov).leaf_mask=0u;
 return 0u;
}

// Instance `index`'s nearest accepted hit closer than `maximum_before`, or
// with `any_hit` its first: its model's QBVH4 walked with the ray in model
// space. Traversal and leaf intersection are fused to keep register pressure
// low and avoid per-leaf function call overhead.
fn scene_trace_model(
 index:u32,
 ray:SceneRay,
 any_hit:bool,
 receiver:vec2<u32>,
 sides:u32,
 open_end:bool,
 maximum_before:f32,
 visits:ptr<function,u32>,
 stack:ptr<function,SceneBvhStack>,
)->RawSceneHit {
 var closest=RawSceneHit(vec4(0u),vec4(0.));
 let instance=scene_instances[index];
 if instance.bvh_root==0u {
  return closest;
 }
 // Do not normalize the transformed direction: retaining its magnitude
 // preserves WORLD t under arbitrary scale.
 let origin=(instance.inverse_world*vec4(ray.origin.xyz,1.)).xyz;
 let direction=(instance.inverse_world*vec4(ray.direction.xyz,0.)).xyz;
 if !all_finite(vec4(origin,0.)) || !all_finite(vec4(direction,0.)) {
  return closest;
 }
 var maximum=maximum_before;
 let t_min=ray.origin.w;
 let t_max=ray.direction.w;
 let slabs=scene_slab_ray(origin,direction);
 let base=(*stack).top;
 let length=arrayLength(&scene_source);
 let mesh_word=instance.mesh_word;
 var curr=instance.bvh_root;
 var ov=SceneBvhOverflow(0u,0u,0u,0u);

 for(var turns=0u;turns<SCENE_BVH_MOST_VISITS;turns++) {
  var leaf_ref=0u;
  if curr==0u {
   if ov.leaf_mask!=0u || ov.next!=0u {
    leaf_ref=scene_bvh_overflow_step(&ov,slabs,t_min,maximum,visits,length);
    if scene_bvh_exhausted(*visits) {
     break;
    }
    if leaf_ref==0u {
     continue;
    }
   } else if (*stack).top>base {
    (*stack).top-=1u;
    curr=(*stack).nodes[(*stack).top];
   } else {
    break;
   }
  }
  if leaf_ref==0u {
   if !scene_bvh_visit(visits) {
    break;
   }
   if (curr&SCENE_BVH_LEAF_BIT)!=0u {
    leaf_ref=curr;
    curr=0u;
    if !scene_bvh_leaf_valid(leaf_ref,length) {
     *visits=SCENE_BVH_MOST_VISITS+1u;
     break;
    }
   } else {
    if length<SCENE_BVH_NODE_WORDS || curr>length-SCENE_BVH_NODE_WORDS {
     *visits=SCENE_BVH_MOST_VISITS+1u;
     break;
    }
    let res=scene_node4_intersect(curr,slabs,t_min,maximum);
    let mask=res.mask;
    if mask==0u {
     curr=0u;
     continue;
    }
    // Validate preorder invariant for every hit interior child.
    let c=res.children;
    if (c.x!=0u && (c.x&SCENE_BVH_LEAF_BIT)==0u && c.x<=curr) ||
       (c.y!=0u && (c.y&SCENE_BVH_LEAF_BIT)==0u && c.y<=curr) ||
       (c.z!=0u && (c.z&SCENE_BVH_LEAF_BIT)==0u && c.z<=curr) ||
       (c.w!=0u && (c.w&SCENE_BVH_LEAF_BIT)==0u && c.w<=curr) {
     *visits=SCENE_BVH_MOST_VISITS+1u;
     break;
    }
    var next_child=0u;
    if (mask&(mask-1u))==0u {
     // Fast path (~60% of nodes): exactly 1 child hit -> no sort, no push!
     next_child=c[countTrailingZeros(mask)];
    } else {
     let low_bit=countTrailingZeros(mask);
     let rest=mask&(mask-1u);
     if (rest&(rest-1u))==0u {
      // Fast path (~25% of nodes): exactly 2 children hit -> 1 compare, 1 push!
      let hi_bit=countTrailingZeros(rest);
      let ca=c[low_bit];
      let cb=c[hi_bit];
      var ta=res.t_near[low_bit];
      var tb=res.t_near[hi_bit];
      if any_hit {
       ta=select(ta,-1.,(ca&SCENE_BVH_LEAF_BIT)!=0u);
       tb=select(tb,-1.,(cb&SCENE_BVH_LEAF_BIT)!=0u);
      }
      let swap=tb<ta;
      let near_c=select(ca,cb,swap);
      let far_c=select(cb,ca,swap);
      if (*stack).top<SCENE_BVH_STACK_SIZE {
       (*stack).nodes[(*stack).top]=far_c;
       (*stack).top+=1u;
       next_child=near_c;
      } else {
       let escape=scene_source[curr+SCENE_BVH_NODE_ESCAPE];
       if escape<curr+SCENE_BVH_NODE_WORDS || escape>length {
        *visits=SCENE_BVH_MOST_VISITS+1u;
        break;
       }
       ov=SceneBvhOverflow(curr,escape,0u,0u);
       curr=0u;
       continue;
      }
     } else {
      // 3 or 4 children hit.
      next_child=scene_bvh_push_many(curr,res,any_hit,stack,&ov,visits,length);
      if scene_bvh_exhausted(*visits) {
       break;
      }
      if next_child==0u {
       curr=0u;
       continue;
      }
     }
    }
    if (next_child&SCENE_BVH_LEAF_BIT)!=0u {
     leaf_ref=next_child;
     curr=0u;
     if !scene_bvh_leaf_valid(leaf_ref,length) {
      *visits=SCENE_BVH_MOST_VISITS+1u;
      break;
     }
    } else {
     curr=next_child;
     continue;
    }
   }
  }
  // Intersect leaf_ref's inline triangles immediately (zero mesh/index/vertex chases).
  let leaf_records=scene_bvh_leaf(leaf_ref,SCENE_BVH_PRIMITIVE_WORDS);
  for(var primitive=0u;primitive<SCENE_BVH_LEAF_PRIMITIVES;primitive++) {
   if primitive>=leaf_records.y {
    break;
   }
   let leaf=leaf_records.x+primitive*SCENE_BVH_PRIMITIVE_WORDS;
   let a=scene_v3(leaf+SCENE_BVH_PRIMITIVE_V0);
   let e1=scene_v3(leaf+SCENE_BVH_PRIMITIVE_E1);
   let e2=scene_v3(leaf+SCENE_BVH_PRIMITIVE_E2);
   let pvec=cross(direction,e2);
   let det=dot(e1,pvec);
   // No grazing-angle epsilon: a small nonzero determinant is a valid solve.
   if !finite(det) || det==0. {
    continue;
   }
   let abs_det=abs(det);
   let sign_det=select(1.,-1.,det<0.);
   let offset=origin-a;
   let u_s=dot(offset,pvec)*sign_det;
   if !(u_s>=0. && u_s<=abs_det) {
    continue;
   }
   let qvec=cross(offset,e1);
   let v_s=dot(direction,qvec)*sign_det;
   if !(v_s>=0. && u_s+v_s<=abs_det) {
    continue;
   }
   let t=(dot(e2,qvec)*sign_det)/abs_det;
   if !finite(t) || t<t_min || t>maximum || (open_end && t>=t_max) {
    continue;
   }
   let mesh_id=scene_source[leaf+SCENE_BVH_PRIMITIVE_MESH];
   let primitive_id=scene_source[leaf+SCENE_BVH_PRIMITIVE_TRIANGLE];
   let mesh=mesh_word+mesh_id*SCENE_MESH_WORDS;
   if !scene_accepts_triangle(index,mesh,primitive_id,receiver) {
    continue;
   }
   let u=u_s/abs_det;
   let v=v_s/abs_det;
   if !all_finite(vec4(t,u,v,0.)) || u<0. || v<0. || u+v>1. {
    continue;
   }
   let candidate=SceneCandidate(index,mesh_id,primitive_id,t,vec2(u,v),det);
   if !scene_accepts_solved(ray,candidate,mesh,maximum,sides,open_end) {
    continue;
   }
   maximum=t;
   closest=RawSceneHit(vec4(1u,index,mesh_id,primitive_id),vec4(t,u,v,0.));
   if any_hit {
    (*stack).top=base;
    return closest;
   }
  }
 }
 (*stack).top=base;
 return closest;
}

// The instance BVH at `root` (a header root, zero when it bounds nothing)
// walked with the world-space ray after `nearest`: the nearest accepted hit
// closer than it, or with `any_hit` the first; else `nearest`.
fn scene_trace_instances(
 root:u32,
 ray:SceneRay,
 any_hit:bool,
 receiver:vec2<u32>,
 sides:u32,
 open_end:bool,
 nearest:RawSceneHit,
 visits:ptr<function,u32>,
 stack:ptr<function,SceneBvhStack>,
)->RawSceneHit {
 var closest=nearest;
 if root==0u {
  return closest;
 }
 var maximum=select(ray.direction.w,nearest.coords.x,nearest.intersection.x!=0u);
 let length=arrayLength(&scene_source);
 // Fast path for a single-leaf instance BVH (e.g. 1..4 instances):
 if (root&SCENE_BVH_LEAF_BIT)!=0u {
  if !scene_bvh_visit(visits) {
   return closest;
  }
  if !scene_bvh_leaf_valid(root,length) {
   *visits=SCENE_BVH_MOST_VISITS+1u;
   return closest;
  }
  let leaf_records=scene_bvh_leaf(root,SCENE_BVH_INSTANCE_WORDS);
  for(var leaf=0u;leaf<SCENE_BVH_LEAF_PRIMITIVES;leaf++) {
   if leaf>=leaf_records.y {
    break;
   }
   let index=scene_source[leaf_records.x+leaf*SCENE_BVH_INSTANCE_WORDS];
   let hit=scene_trace_model(index,ray,any_hit,receiver,sides,open_end,maximum,visits,stack);
   if hit.intersection.x==0u {
    continue;
   }
   maximum=hit.coords.x;
   closest=hit;
   if any_hit {
    return closest;
   }
  }
  return closest;
 }
 let slabs=scene_slab_ray(ray.origin.xyz,ray.direction.xyz);
 let base=(*stack).top;
 var curr=root;
 var ov=SceneBvhOverflow(0u,0u,0u,0u);
 for(var turns=0u;turns<SCENE_BVH_MOST_VISITS;turns++) {
  var leaf_ref=0u;
  if curr==0u {
   if ov.leaf_mask!=0u || ov.next!=0u {
    leaf_ref=scene_bvh_overflow_step(&ov,slabs,ray.origin.w,maximum,visits,length);
    if scene_bvh_exhausted(*visits) {
     break;
    }
    if leaf_ref==0u {
     continue;
    }
   } else if (*stack).top>base {
    (*stack).top-=1u;
    curr=(*stack).nodes[(*stack).top];
   } else {
    break;
   }
  }
  if leaf_ref==0u {
   if !scene_bvh_visit(visits) {
    break;
   }
   if (curr&SCENE_BVH_LEAF_BIT)!=0u {
    leaf_ref=curr;
    curr=0u;
    if !scene_bvh_leaf_valid(leaf_ref,length) {
     *visits=SCENE_BVH_MOST_VISITS+1u;
     break;
    }
   } else {
    if length<SCENE_BVH_NODE_WORDS || curr>length-SCENE_BVH_NODE_WORDS {
     *visits=SCENE_BVH_MOST_VISITS+1u;
     break;
    }
    let res=scene_node4_intersect(curr,slabs,ray.origin.w,maximum);
    if res.mask==0u {
     curr=0u;
     continue;
    }
    let c=res.children;
    if (c.x!=0u && (c.x&SCENE_BVH_LEAF_BIT)==0u && c.x<=curr) ||
       (c.y!=0u && (c.y&SCENE_BVH_LEAF_BIT)==0u && c.y<=curr) ||
       (c.z!=0u && (c.z&SCENE_BVH_LEAF_BIT)==0u && c.z<=curr) ||
       (c.w!=0u && (c.w&SCENE_BVH_LEAF_BIT)==0u && c.w<=curr) {
     *visits=SCENE_BVH_MOST_VISITS+1u;
     break;
    }
    let next_child=scene_bvh_push_many(curr,res,any_hit,stack,&ov,visits,length);
    if scene_bvh_exhausted(*visits) {
     break;
    }
    if next_child==0u {
     curr=0u;
     continue;
    }
    if (next_child&SCENE_BVH_LEAF_BIT)!=0u {
     leaf_ref=next_child;
     curr=0u;
     if !scene_bvh_leaf_valid(leaf_ref,length) {
      *visits=SCENE_BVH_MOST_VISITS+1u;
      break;
     }
    } else {
     curr=next_child;
     continue;
    }
   }
  }
  let leaf_records=scene_bvh_leaf(leaf_ref,SCENE_BVH_INSTANCE_WORDS);
  for(var leaf=0u;leaf<SCENE_BVH_LEAF_PRIMITIVES;leaf++) {
   if leaf>=leaf_records.y {
    break;
   }
   let index=scene_source[leaf_records.x+leaf*SCENE_BVH_INSTANCE_WORDS];
   let hit=scene_trace_model(index,ray,any_hit,receiver,sides,open_end,maximum,visits,stack);
   if hit.intersection.x==0u {
    continue;
   }
   maximum=hit.coords.x;
   closest=hit;
   if any_hit {
    (*stack).top=base;
    return closest;
   }
  }
 }
 (*stack).top=base;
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
 var stack:SceneBvhStack;
 if (kinds&SCENE_KIND_STATIC)!=0u {
  hit=scene_trace_instances(scene_source[SCENE_HEADER_STATIC_ROOT],ray,any_hit,receiver,sides,open_end,hit,&visits,&stack);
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
  hit=scene_trace_instances(scene_source[SCENE_HEADER_MOVING_ROOT],ray,any_hit,receiver,sides,open_end,hit,&visits,&stack);
 }
 scene_observe_walks(visits);
 if scene_bvh_exhausted(visits) {
  return miss;
 }
 return hit;
}
