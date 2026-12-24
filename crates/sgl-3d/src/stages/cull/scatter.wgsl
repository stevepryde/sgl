// GPU rejection and compaction adapted from Wicked Engine (MIT)
// 4323a33c94d021d45404adaf863e9b01673ab365,
// WickedEngine/shaders/hairparticle_simulateCS.hlsl. D-253 rejects a
// spatial chunk before its lanes pull their immutable rows.
struct ScatterParams {
 current:vec4<f32>, previous:vec4<f32>,
 candidate:DrawCandidate,
 count:u32, levels:u32, radius:f32, displacement:f32,
}
@group(0) @binding(0) var<uniform> cull_view:CullView;
@group(0) @binding(1) var<storage,read> params:ScatterParams;
@group(0) @binding(2) var<storage,read> cull_chains:array<LodChain>;
@group(0) @binding(3) var<storage,read> scatter:ScatterStorage;
@group(0) @binding(5) var<storage,read_write> commands:array<atomic<u32>>;
@group(0) @binding(7) var<storage,read_write> visible:array<DrawInstance>;
@group(0) @binding(10) var cull_pyramid:texture_2d<f32>;
@group(0) @binding(11) var<uniform> cull_occlusion:CullOcclusion;
override late:bool=false;
var<workgroup> admitted:u32;
fn scatter_admit(group:u32,chunk:u32)->bool{
 let state=8u*params.levels+group;
 if late && atomicLoad(&commands[state])==0u{return false;}
 let at=5u*chunk;
 let a=scatter.words[at].xyz;
 let alo=scatter.words[at+3u].xyz;
 let alo2=scatter.words[at+4u].xyz;
 let tail=bitcast<u32>(scatter.words[at+3u].w);
 let piv=scatter.words[at+1u].xyz;
 // Exact monotone endpoint reconstruction guarantees every chunk pivot lies in
 // [box_lo, box_hi], preventing rounded anchor residuals from over-culling.
 let box_lo=scatter_add_tail3(-piv,a,alo,alo2,tail);
 let box_hi=scatter_add_tail3(piv,a,alo,alo2,tail);
 if f32_mag(scatter.fade.y)!=0u {
  let nearest=vec3(
   f32_clamp_exact(params.current.x,box_lo.x,box_hi.x),
   f32_clamp_exact(params.current.y,box_lo.y,box_hi.y),
   f32_clamp_exact(params.current.z,box_lo.z,box_hi.z),
  );
  if scatter_distance_cmp(nearest,params.current.xyz,scatter.fade.y,true){return false;}
 }
 if (cull_view.flags&CULL_FRUSTUM)==0u{return true;}
 let rad_env=params.radius*scatter.words[at+2u].xyz;
 // Outward ULP margins absorb the <=0.5 ULP rounding of box_lo/box_hi and the
 // radius*envelope product + subtraction/addition without re-introducing anchor drift.
 let world_lo=f32_step_down3(f32_step_down3(box_lo)-f32_step_up3(rad_env));
 let world_hi=f32_step_up3(f32_step_up3(box_hi)+f32_step_up3(rad_env));
 let identity=mat4x4(vec4(1.,0.,0.,0.),vec4(0.,1.,0.,0.),vec4(0.,0.,1.,0.),vec4(0.,0.,0.,1.));
 if !cull_reaches(identity,world_lo,world_hi,vec2(0.)){return false;}
 if late{return !cull_occluded(cull_occlusion.current,identity,world_lo,world_hi,vec2(0.));}
 if (cull_occlusion.flags&OCCLUSION_EARLY)!=0u && cull_occluded(cull_occlusion.previous,identity,world_lo,world_hi,vec2(0.)){
   atomicStore(&commands[state],1u);
   return false;
 }
 return true;
}
@compute @workgroup_size(CULL_WORKGROUP)
fn scatter_cull(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let group=wg.y*CULL_MAX_WORKGROUPS+wg.x;
 let chunk=params.candidate.object+group;
 let live=group<params.candidate.flags;
 if lane==0u && live{admitted=select(0u,1u,scatter_admit(group,chunk));}
 workgroupBarrier();
 if !live || admitted==0u{return;}
 let at_chunk=5u*chunk;
 let start=bitcast<u32>(scatter.words[at_chunk].w);
 let end=bitcast<u32>(scatter.words[at_chunk+1u].w);
 let i=start+lane;
 if i>=end{return;}
 let model=scatter_pose(i);
 if f32_mag(scatter.fade.y)!=0u && scatter_distance_cmp(model[3].xyz,params.current.xyz,scatter.fade.y,false){return;}
 let chosen=cull_level(params.candidate,model);
 let lo=min(vec3(0.),chosen.lo-params.displacement);
 let hi=max(vec3(0.),chosen.hi+params.displacement);
 if (cull_view.flags&CULL_FRUSTUM)!=0u && !cull_reaches(model,lo,hi,vec2(0.)){return;}
 var level=0u;
 if chosen.level!=NO_LEVEL{level=chosen.level+1u;}
 if level>=params.levels{return;}
 let command=level+select(0u,params.levels,late);
 let at=4u*command;
 let triangles=atomicLoad(&commands[at])/3u;
 if triangles==0u{return;}
 // Exactly one invocation per placement in the winding, at most one
 // increment in one region. Each region holds params.count records.
 let slot=atomicAdd(&commands[at+1u],1u);
 let first_vertex=select(NO_POSITIONS,params.candidate.positions,chosen.mesh==params.candidate.mesh);
 visible[command*params.count+slot]=DrawInstance(i,chosen.mesh,0u,triangles,first_vertex);
}
