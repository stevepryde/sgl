// Linear RGB normals, sampled at neutral mip bias as for the base lobe.
@group(2) @binding(26) var detail_map:texture_2d<f32>;
@group(2) @binding(27) var detail_sampler:sampler;

fn detail_raw(uv:vec2<f32>)->vec3<f32> {
 return material_raw_normal(textureSample(detail_map,detail_sampler,uv));
}

// Hill & Barré-Brisebois, Blending in Detail (2012), UDN. Accumulate
// the detail XY perturbation in world space. For three projections,
// project the weighted sum onto the tangent plane following Mikkelsen,
// Surface Gradient-Based Bump Mapping Framework (JCGT 2020, sec. 5).
// Flat detail leaves even a tilted base normal alone.
fn material_detail(i:Fragment,front:bool,base:SurfaceNormalSample)->SurfaceNormalSample {
 if !normal_maps_enabled {
  return base;
 }
 let n=surface_geometry_normal(i,front);
 let distance_to_eye=distance(view.eye,i.world);
 let amount=modifiers.strength*(1.-smoothstep(modifiers.fade_start,modifiers.fade_end,distance_to_eye));
 var perturbation:vec3<f32>;
 var variance:f32;
 if modifiers.triplanar!=0u {
  let p=i.world*modifiers.scale;
  let x=detail_raw(p.yz);
  let y=detail_raw(p.zx);
  let z=detail_raw(p.xy);
  let squared=n*n;
  let weights=squared*squared;
  let w=weights/dot(weights,vec3(1.));
  // Normal Y points along decreasing V, as in map_uv_texel_frame.
  let delta=w.x*vec3(0.,x.x,-x.y)+w.y*vec3(-y.y,0.,y.x)+w.z*vec3(z.x,-z.y,0.);
  // Reverse the entire frame on an authored back, as surface_derivative_frame does.
  perturbation=select(-1.,1.,front)*(delta-n*dot(delta,n));
  variance=dot(w*w,vec3(pbr_toksvig_variance(x,amount),pbr_toksvig_variance(y,amount),pbr_toksvig_variance(z,amount)));
 } else {
  let raw=detail_raw(i.uv*modifiers.scale);
  let frame_uv=surface_derivative_frame(i,front,i.uv);
  perturbation=frame_uv[0]*raw.x+frame_uv[1]*raw.y;
  variance=pbr_toksvig_variance(raw,amount);
 }
 if amount==0. {
  return base;
 }
 let combined=base.normal+amount*perturbation;
 let normal=select(base.normal,normalize(combined),dot(combined,combined)>0.);
 return SurfaceNormalSample(normal,min(base.variance+variance,PBR_TOKSVIG_MAX_VARIANCE));
}
