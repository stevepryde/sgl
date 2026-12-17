// Same linear footprint as mip_chains.wgsl. Each dispatch reads only the
// preceding level. Source and destination words are absolute, zero source
// selects the game texture. The fourth half is unused.
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> words:array<u32>;
struct Level {
 src:u32,
 dst:u32,
 size:vec2<u32>,
}
@group(0) @binding(2) var<uniform> level:Level;

fn read_hdr(x:u32,y:u32)->vec3<f32> {
 let at=level.src+2u*(x+y*level.size.x);
 return vec3(unpack2x16float(words[at]),unpack2x16float(words[at+1u]).x);
}
fn hdr_row(columns:MipFootprint,y:u32)->vec3<f32> {
 let x=columns.first;
 var sum=columns.shares.x*read_hdr(x,y);
 if columns.shares.y>0. { sum+=columns.shares.y*read_hdr(x+1u,y); }
 if columns.shares.z>0. { sum+=columns.shares.z*read_hdr(x+2u,y); }
 return sum;
}

@compute @workgroup_size(8,8)
fn refresh(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=select(max(level.size/2u,vec2(1u)),level.size,level.src==0u);
 if any(id.xy>=size) { return; }
 var rgb:vec3<f32>;
 if level.src==0u {
  rgb=textureLoad(source,id.xy,0).rgb;
 } else {
  let columns=mip_footprint(id.x,level.size.x);
  let rows=mip_footprint(id.y,level.size.y);
  rgb=rows.shares.x*hdr_row(columns,rows.first);
  if rows.shares.y>0. { rgb+=rows.shares.y*hdr_row(columns,rows.first+1u); }
  if rows.shares.z>0. { rgb+=rows.shares.z*hdr_row(columns,rows.first+2u); }
 }
 let at=level.dst+2u*(id.x+size.x*id.y);
 let bounded=clamp(rgb,vec3(0.),vec3(65504.));
 words[at]=pack2x16float(bounded.xy);
 words[at+1u]=pack2x16float(vec2(bounded.z,1.));
}
