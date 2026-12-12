// The deform stage: morphs and skins every deforming mesh of the frame in
// one dispatch, one vertex per invocation, each workgroup 64 vertices of
// one mesh, from its model's vertex records into the instance's deformed
// positions, normals and tangents in the scene source, which every
// geometry pass then reads. A workgroup finds its mesh's record by a binary
// search over the records' first workgroups, so the meshes need no barrier
// between them, where a dispatch a mesh on the shared read-write source
// took one each.
//
// Ported from Bevy 9d12036, MIT OR Apache-2.0 (src/LICENSE-bevy.txt):
// morph_vertex (crates/bevy_pbr/src/render/mesh.wesl, with morph.wesl's
// targets), and skin_model and skin_normals
// (crates/bevy_pbr/src/render/skinning.wesl) with mesh_tangent_local_to_world
// (mesh_functions.wesl). Changed: run once per frame in compute rather than
// in every pass's vertex shader, as Wicked Engine 4323a33's skinningCS.hlsl
// (MIT, src/LICENSE-wicked.txt) runs them; the result stays in the model's
// space, which the instance's pose then places; a tangent keeps its
// handedness, which the pose's mirroring flips later. A skinned normal takes
// the skin's cofactor (cofactor_normal): Bevy's inverse transpose
// (inverse_transpose_3x3m) is the cofactor over the determinant, whose
// division makes a skin with an axis scaled to zero NaN, and whose sign,
// rounding noise in such a skin, flips a mirrored skin's normal against
// its deformed winding and its kept tangent handedness. Wicked's
// skinningCS.hlsl (163, 170) takes the skin itself, which tilts a normal
// under non-uniform scale.
@group(0) @binding(0) var<storage,read_write> source:array<u32>;
struct DeformDispatches {
 header:DeformHeader,
 records:array<DeformDispatch>,
}
@group(0) @binding(1) var<storage,read> dispatches:DeformDispatches;
// The invocation's mesh, which its workgroup found.
var<private> dispatch:DeformDispatch;

fn source_f32(at:u32)->f32 {
 return bitcast<f32>(source[at]);
}
fn source_v3(at:u32)->vec3<f32> {
 return vec3(source_f32(at),source_f32(at+1u),source_f32(at+2u));
}
fn source_v4(at:u32)->vec4<f32> {
 return vec4(source_v3(at),source_f32(at+3u));
}
fn store_v3(at:u32,value:vec3<f32>) {
 source[at]=bitcast<u32>(value.x);
 source[at+1u]=bitcast<u32>(value.y);
 source[at+2u]=bitcast<u32>(value.z);
}
fn store_v4(at:u32,value:vec4<f32>) {
 store_v3(at,value.xyz);
 source[at+3u]=bitcast<u32>(value.w);
}
fn joint_matrix(joint:u32)->mat4x4<f32> {
 let at=dispatch.joints+joint*JOINT_WORDS;
 return mat4x4(source_v4(at),source_v4(at+4u),source_v4(at+8u),source_v4(at+12u));
}
// Bevy's skin_model: the weighted sum of the vertex's joint matrices.
fn skin_model(vertex_index:u32)->mat4x4<f32> {
 let influence=dispatch.influences+vertex_index*INFLUENCE_WORDS;
 let joints=vec4(source[influence],source[influence+1u],source[influence+2u],source[influence+3u]);
 let weights=source_v4(influence+INFLUENCE_WEIGHTS);
 return weights.x*joint_matrix(joints.x)
  +weights.y*joint_matrix(joints.y)
  +weights.z*joint_matrix(joints.z)
  +weights.w*joint_matrix(joints.w);
}
// Bevy's skin_normals, guarded: a normal whose plane the skin collapses to a
// line or a point keeps its unskinned direction rather than normalising zero
// to NaN, which shading would spread.
fn skin_normals(model:mat4x4<f32>,normal:vec3<f32>)->vec3<f32> {
 let skinned=cofactor_normal(model,normal);
 return select(normal,normalize(skinned),dot(skinned,skinned)>0.);
}
// Past 65 535 workgroups a dispatch wraps into rows of `workgroups.x`
// (`dispatch_side`); a direct dispatch's `num_workgroups` holds on DX12.
@compute @workgroup_size(64) fn deform(@builtin(workgroup_id) group_id:vec3<u32>,@builtin(local_invocation_index) local:u32,@builtin(num_workgroups) workgroups:vec3<u32>) {
 let group=group_id.y*workgroups.x+group_id.x;
 let count=min(dispatches.header.count,arrayLength(&dispatches.records));
 if group>=dispatches.header.workgroups||count==0u {
  return;
 }
 // The last record whose first workgroup is at or before this one: the
 // records' first workgroups ascend. Uniform across the workgroup.
 var low=0u;
 var high=count;
 for (var step=0u; step<DEFORM_SEARCH_STEPS&&high-low>1u; step++) {
  let middle=low+(high-low)/2u;
  if dispatches.records[middle].first_workgroup<=group {
   low=middle;
  } else {
   high=middle;
  }
 }
 dispatch=dispatches.records[low];
 let vertex_index=(group-dispatch.first_workgroup)*64u+local;
 if group<dispatch.first_workgroup||vertex_index>=dispatch.vertex_count {
  return;
 }
 let vertex=dispatch.vertices+vertex_index*PACKED_VERTEX_WORDS;
 var position=source_v3(vertex+PACKED_VERTEX_POSITION);
 let frame=packed_vertex_frame(source[vertex+PACKED_VERTEX_FRAME],source[vertex+PACKED_VERTEX_FRAME_HANDED]);
 var normal=frame.normal;
 var tangent=frame.tangent;
 // Bevy's morph_vertex: each target's displacement at its weight.
 let deltas=dispatch.morph_targets+dispatch.morph_target_count;
 // At most a mesh's most targets, their weight offsets within the source,
 // so the loop ends whatever the count says (AR-12).
 let length=arrayLength(&source);
 let targets=min(min(dispatch.morph_target_count,DEFORM_MOST_MORPH_TARGETS),select(0u,length-dispatch.morph_targets,dispatch.morph_targets<length));
 for (var morph=0u; morph<targets; morph++) {
  let weight=source_f32(dispatch.weights+source[dispatch.morph_targets+morph]);
  if weight==0. {
   continue;
  }
  let delta=deltas+(morph*dispatch.vertex_count+vertex_index)*MORPH_DELTA_WORDS;
  position+=weight*source_v3(delta);
  normal+=weight*source_v3(delta+MORPH_DELTA_NORMAL);
  tangent+=vec4(weight*source_v3(delta+MORPH_DELTA_TANGENT),0.);
 }
 // The morphed normal made unit, as Bevy's mesh_normal_local_to_world and
 // skin_normals normalise it after morph_vertex, so every stored normal is
 // unit (the shader contract's MaterialVertex); morphs that cancel it keep
 // the rest normal rather than storing zero, which shading would normalise
 // to NaN, and the skin then takes that.
 let morphed=dot(normal,normal);
 normal=select(frame.normal,normal*inverseSqrt(morphed),morphed>0.);
 if dispatch.influences!=0u {
  let model=skin_model(vertex_index);
  position=(model*vec4(position,1.)).xyz;
  normal=skin_normals(model,normal);
  // Bevy guards on the rest tangent, which the packed frame never leaves
  // zero; a tangent the morphs cancel or the skin collapses (a joint scaled
  // to zero) stays zero here instead, keeping its handedness, and shading
  // takes an absent tangent's for it (pbr_tangent_frame).
  let skinned=mat3x3<f32>(model[0].xyz,model[1].xyz,model[2].xyz)*tangent.xyz;
  tangent=vec4(select(vec3(0.),normalize(skinned),dot(skinned,skinned)>0.),tangent.w);
 }
 store_v3(dispatch.positions+vertex_index*DEFORMED_POSITION_WORDS,position);
 let tangent_frame=dispatch.normals+vertex_index*DEFORMED_NORMAL_WORDS;
 store_v3(tangent_frame,normal);
 store_v4(tangent_frame+DEFORMED_TANGENT,tangent);
}
