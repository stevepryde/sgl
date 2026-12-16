// Instance footprints (stages/transparent/footprints.rs, the register's
// M-23): a changed live instance's opaque and masked meshes where it stands,
// marking transparency and composition 1 in the temporal composition pass.
// Each draw instance names the instance's object record in group 1 and a mesh
// in the scene source, whose triangles the draw pulls whole, at the record's
// pose and, where it names deformed positions, at those (scene_shown_position):
// the base level of detail, without the material's vertex function or alpha
// test, so a masked mesh's cut-out texels are marked too.
@vertex fn footprint_vs(@builtin(vertex_index) vertex:u32,drawn:DrawInstance)->@builtin(position) vec4<f32> {
 let index=scene_pulled_vertex(drawn.mesh,drawn_index(drawn,vertex));
 let position=scene_shown_position(drawn.object,drawn.mesh,index);
 return view.view_projection*objects[drawn.object].model*vec4(position,1.);
}
// Transparency and composition 1; the reactive target is not written
// (view::targets::composition_targets).
@fragment fn footprint_fs()->@location(1) f32 {
 return 1.;
}

// A displaced layer may be narrower than a pixel and miss this
// jitter site in both poses. Rasterize a conservative footprint of
// each endpoint, never the swept area between them (M-23).
const TRI_CORNERS=3u; // Exactly the three edges of one authored triangle.
alias AlphaPose=array<vec4f,TRI_CORNERS>;
struct Extent {
 lower:vec2f, upper:vec2f, nearest:f32,
 edges:mat4x3f,
}

fn extent(triangle:AlphaPose)->Extent {
 var bounds:Extent;
 bounds.nearest=-1.;
 let a=triangle[0].xyw;
 let b=triangle[1].xyw;
 let c=triangle[2].xyw;
 let ab=cross(a,b);
 let bc=cross(b,c);
 let ca=cross(c,a);
 // A fused cross product can leave a residual even for an edge-on
 // triangle. Each determinant term passes through at most five rounded
 // operations. Six binary32 unit roundoffs bound their relative error.
 let det=dot(ab,c);
 let scale=dot(abs(a.yzx*b.zxy)+abs(a.zxy*b.yzx),abs(c));
 if abs(det)<=(6./16777216.)*scale {return bounds;}
 let winding=sign(det);

 // Bound the near-clipped triangle, matching the mesh bounds path.
 var lo=vec2f(1.);
 var hi=vec2f(-1.);
 var nearest=-1.;
 for(var i=0u;i<TRI_CORNERS;i++) {
  let p=triangle[i];
  let q=triangle[(i+1u)%TRI_CORNERS];
  let dp=p.w-p.z;
  let dq=q.w-q.z;
  if dp>=0. && p.w>0. {
   lo=min(lo,p.xy/p.w);
   hi=max(hi,p.xy/p.w);
   nearest=max(nearest,p.z/p.w);
  }
  if (dp>=0.)!=(dq>=0.) {
   let cut=mix(p,q,dp/(dp-dq));
   if cut.w>0. {
    lo=min(lo,cut.xy/cut.w);
    hi=max(hi,cut.xy/cut.w);
    nearest=1.;
   }
  }
 }
 if nearest<0. || any(lo>=hi) {return bounds;}
 let half_size=.5*view.viewport;
 bounds.lower=floor((lo+1.)*half_size);
 bounds.upper=ceil((hi+1.)*half_size);
 bounds.nearest=min(1.,nearest);

 // The three homogeneous edge functions are proportional to the
 // barycentric weights opposite them. Interpolate w-z with those
 // weights for the fourth edge introduced by near clipping.
 let near=bc*(a.z-triangle[0].z)+ca*(b.z-triangle[1].z)+ab*(c.z-triangle[2].z);
 bounds.edges=mat4x3f(ab,bc,ca,near)*winding;
 return bounds;
}

// Triangle vs unit pixel: X and Y are handled by the rectangle. Expand
// the directed edges by the support of a half-pixel square in NDC.
fn sides(bounds:Extent,ndc:vec2f)->vec4f {
 let rows=transpose(bounds.edges);
 return rows*vec3(ndc,1.)+abs(rows[0])/view.viewport.x+abs(rows[1])/view.viewport.y;
}

struct AlphaMove {
 @builtin(position) clip:vec4f,
 @location(0) @interpolate(flat) upper:vec2f,
 @location(1) @interpolate(linear) edges:vec4f,
 @location(2) @interpolate(flat) other:vec4f,
 @location(3) @interpolate(linear) other_edges:vec4f,
 @location(4) @interpolate(flat) change:f32,
}
@vertex fn moving_alpha_vs(@builtin(vertex_index) vertex:u32,drawn:DrawInstance)->AlphaMove {
 var out:AlphaMove;
 out.clip=SCENE_DUMMY_CLIP;
 let object=objects[drawn.object];
 let base=vertex/(2u*TRI_CORNERS)*TRI_CORNERS;
 let previous=vertex%(2u*TRI_CORNERS)<TRI_CORNERS;
 var here:AlphaPose;
 var there:AlphaPose;
 var change=0.;
 for(var i=0u;i<TRI_CORNERS;i++) {
  let index=scene_pulled_vertex(drawn.mesh,drawn_index(drawn,base+i));
  let position=scene_shown_position(drawn.object,drawn.mesh,index);
  var prior=position;
  if object.previous_positions!=0u {
   prior=scene_deformed_position(object.previous_positions,drawn.mesh,index);
  }
  // Compare the object's two poses through the same unjittered camera.
  let before=view.stable_view_projection*(object.previous_model*vec4(prior,1.));
  let now=view.stable_view_projection*(object.model*vec4(position,1.));
  change=max(change,temporal_alpha_change(now.xyw,before.xyw,view.viewport));
  here[i]=select(now,before,previous);
  there[i]=select(before,now,previous);
 }
 if change==0. {return out;}
 let bounds=extent(here);
 if bounds.nearest<0. {return out;}
 out.upper=bounds.upper;
 out.change=change;
 let corner=vertex%TRI_CORNERS;
 let pixel=bounds.lower+2.*(bounds.upper-bounds.lower)*vec2f(vec2(corner==1u,corner==2u));
 let ndc=pixel*2./view.viewport-1.;
 out.clip=vec4(ndc,bounds.nearest,1.);
 out.edges=sides(bounds,ndc);
 // A subpixel move keeps fractional reactivity on common coverage.
 // It can still leave a thin strand wholly outside its former pixel.
 if change<1. {
  let other=extent(there);
  out.other=vec4(other.lower,other.upper);
  out.other_edges=sides(other,ndc);
 }
 return out;
}
@fragment fn moving_alpha_fs(i:AlphaMove)->@location(1) f32 {
 let pixel=vec2(i.clip.x,view.viewport.y-i.clip.y);
 if any(pixel>=i.upper) || any(i.edges<vec4f(0.)) { discard; }
 if all(pixel>=i.other.xy) && all(pixel<i.other.zw) && all(i.other_edges>=vec4f(0.)) { discard; }
 return i.change;
}

// A full triangle in the projected viewport. Its farthest viewport
// coordinate (z=1) maps to the vacated mesh's nearest reversed depth.
@vertex fn departed_vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
 return vec4<f32>(select(-1.,3.,i==1u),select(-1.,3.,i==2u),1.,1.);
}
struct Departed { @location(0) reactive:vec4<f32>,@location(1) composition:f32 }
@fragment fn departed_fs()->Departed { return Departed(temporal_reactive(1.),1.); }
