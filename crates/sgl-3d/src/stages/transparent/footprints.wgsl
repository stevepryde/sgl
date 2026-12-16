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
struct AlphaMove {
 @builtin(position) clip:vec4f,
 @location(0) @interpolate(flat) upper:vec2f,
 @location(1) @interpolate(linear) sides:vec3f,
}

const TRI_CORNERS=3u; // Exactly the three edges of one authored triangle.
@vertex fn moving_alpha_vs(@builtin(vertex_index) vertex:u32,drawn:DrawInstance)->AlphaMove {
 var out:AlphaMove;
 out.clip=SCENE_DUMMY_CLIP;
 let object=objects[drawn.object];
 let base=vertex/(2u*TRI_CORNERS)*TRI_CORNERS;
 let previous=vertex%(2u*TRI_CORNERS)<TRI_CORNERS;
 var triangle:array<vec4f,TRI_CORNERS>;
 var displaced=false;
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
  displaced=displaced || temporal_alpha_change(now.xyw,before.xyw,view.viewport)>=1.;
  triangle[i]=select(now,before,previous);
 }
 if !displaced {return out;}

 // Bound the near-clipped triangle, matching the mesh bounds path.
 var lo=vec2f(1.);
 var hi=vec2f(-1.);
 var nearest=-1.;
 for(var i=0u;i<TRI_CORNERS;i++) {
  let a=triangle[i];
  let b=triangle[(i+1u)%TRI_CORNERS];
  let da=a.w-a.z;
  let db=b.w-b.z;
  if da>=0. && a.w>0. {
   lo=min(lo,a.xy/a.w);
   hi=max(hi,a.xy/a.w);
   nearest=max(nearest,a.z/a.w);
  }
  if (da>=0.)!=(db>=0.) {
   let cut=mix(a,b,da/(da-db));
   if cut.w>0. {
    lo=min(lo,cut.xy/cut.w);
    hi=max(hi,cut.xy/cut.w);
    nearest=1.;
   }
  }
 }
 if nearest<0. || any(lo>=hi) {return out;}
 let half_size=.5*view.viewport;
 let lower=floor((lo+1.)*half_size);
 out.upper=ceil((hi+1.)*half_size);
 let corner=vertex%TRI_CORNERS;
 let pixel=lower+2.*(out.upper-lower)*vec2f(vec2(corner==1u,corner==2u));
 let ndc=pixel/half_size-1.;
 out.clip=vec4(ndc,min(1.,nearest),1.);

 // Triangle vs unit pixel: the bounding rectangle handles X and Y.
 // Expand each directed edge by the support of a half-pixel square.
 // Homogeneous lines still work when a vertex crosses the eye plane.
 let a=triangle[0].xyw;
 let b=triangle[1].xyw;
 let c=triangle[2].xyw;
 let lines=mat3x3f(cross(a,b),cross(b,c),cross(c,a));
 let winding=sign(dot(lines[0],c));
 let dx=abs(vec3f(lines[0].x,lines[1].x,lines[2].x));
 let dy=abs(vec3f(lines[0].y,lines[1].y,lines[2].y));
 out.sides=winding*(vec3(ndc,1.)*lines)+dx/view.viewport.x+dy/view.viewport.y;
 return out;
}
@fragment fn moving_alpha_fs(i:AlphaMove)->@location(1) f32 {
 let pixel=vec2(i.clip.x,view.viewport.y-i.clip.y);
 if any(pixel>=i.upper) || any(i.sides<vec3f(0.)) { discard; }
 return 1.;
}

// A full triangle in the projected viewport. Its farthest viewport
// coordinate (z=1) maps to the vacated mesh's nearest reversed depth.
@vertex fn departed_vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
 return vec4<f32>(select(-1.,3.,i==1u),select(-1.,3.,i==2u),1.,1.);
}
struct Departed { @location(0) reactive:vec4<f32>,@location(1) composition:f32 }
@fragment fn departed_fs()->Departed { return Departed(temporal_reactive(1.),1.); }
