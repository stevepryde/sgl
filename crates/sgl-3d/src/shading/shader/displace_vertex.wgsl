@group(0) @binding(2) var<uniform> sgl_vertex_params:ShaderParams;
@compute @workgroup_size(64)
fn sgl_displace(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) grid:vec3u) {
 let i=id.x+id.y*grid.x*64u;
 if i>=sgl_job.count {
  return;
 }
 let mesh=sgl_job.mesh;
 let at=sgl_words[mesh+SCENE_MESH_VERTICES]+i*PACKED_VERTEX_WORDS;
 let dst=sgl_job.vertices+i*PACKED_VERTEX_WORDS;
 let f=sgl_words[at+PACKED_VERTEX_FRAME];
 let h=sgl_words[at+PACKED_VERTEX_FRAME_HANDED];
 let u=sgl_words[at+PACKED_VERTEX_UV];
 let c=sgl_words[at+PACKED_VERTEX_COLOR];
 let frame=packed_vertex_frame(f,h);
 let uv=packed_vertex_uv(u,sgl_vec4(mesh+SCENE_MESH_UV_RECT));
 var data=vec4f(0.);
 let stream=sgl_words[mesh+SCENE_MESH_SHADER_DATA];
 if stream!=0u {
  data=sgl_vec4(stream+i*SCENE_SHADER_DATA_WORDS);
 }
 let rest=MaterialVertex(sgl_point(at),frame.normal,frame.tangent,uv,packed_vertex_color(c),data,vec4f(0.));
 let ctx=VertexContext(sgl_job.model,sgl_job.instance,sgl_job.time,sgl_job.phase,false);
 let p=material_vertex(rest,ctx,sgl_vertex_params).position;
 let finite=all((bitcast<vec3u>(p)&vec3u(0x7f800000u))!=vec3u(0x7f800000u));
 let valid=finite && all(p>=rest.position-sgl_job.bound) && all(p<=rest.position+sgl_job.bound);
 let bits=bitcast<vec3u>(select(rest.position,p,valid));
 sgl_words[dst]=bits.x;
 sgl_words[dst+1u]=bits.y;
 sgl_words[dst+2u]=bits.z;
 sgl_words[dst+PACKED_VERTEX_FRAME]=f;
 sgl_words[dst+PACKED_VERTEX_FRAME_HANDED]=h;
 sgl_words[dst+PACKED_VERTEX_UV]=u;
 sgl_words[dst+PACKED_VERTEX_COLOR]=c;
}
