// A world-space ray hit's Surface (surface.wgsl). The hit supplies its actual
// position, authored material and triangle UV differential frames; textures are
// pulled from the scene's ray buffers at the level of detail the ray's cone
// gives them (ray_cone, ray_map_footprint), each where its map binding
// samples (ray_map_uv; a normal map's scrolling
// layers where the frame's time puts them, as raster's), and the decals its
// list holds (decals.wgsl) sample the atlas's level 0. The outgoing
// direction is toward the receiver, never toward the primary camera. Reads
// the lit bindings and the scene's ray buffers.
fn ray_tangent_frame(hit:SceneHit)->mat3x3<f32> {
 let side=select(-1.,1.,hit.front_face);
 let frame=pbr_tangent_frame(hit.normal*side,hit.authored_tangent);
 return mat3x3(frame[0]*side,frame[1]*side,frame[2]*side);
}
// Where map binding `slot` of `material` samples at the hit (scene_map_uv).
fn ray_map_uv(hit:SceneHit,material:SceneMaterial,slot:u32)->vec2<f32> {
 return scene_map_uv(material,slot,hit.uv,hit.uv1);
}
// Whether normal-map binding `slot`'s texel is taken on the hit's vertex
// tangent frame: where every mesh drawing its material has one (its binding
// flags set MATERIAL_BINDING_VERTEX_FRAMES) and the binding
// samples the vertex frame's UV set, the normal map's (the first without
// one).
fn ray_authored_frame(material:SceneMaterial,slot:u32)->bool {
 let bits=material.values.map_uv_bits;
 let normal_set=(material.values.maps&MATERIAL_MAP_NORMAL)!=0u && scene_map_on_uv1(bits,MATERIAL_SLOT_RELIEF);
 return (material.flags&MATERIAL_BINDING_VERTEX_FRAMES)!=0u && scene_map_on_uv1(bits,slot)==normal_set;
}
// The hit's position derivatives along the coordinates relief binding
// `slot` samples at: its triangle's along the binding's UV set, carried
// through its transform (map_uv_frame).
fn ray_slot_frame(hit:SceneHit,material:SceneMaterial,slot:u32)->MapUvFrame {
 let bits=material.values.map_uv_bits;
 var frame=MapUvFrame(hit.tangent,hit.bitangent);
 if scene_map_on_uv1(bits,slot) {
  frame=MapUvFrame(hit.tangent1,hit.bitangent1);
 }
 if scene_map_transformed(bits,slot) {
  frame=map_uv_frame(scene_map_uv_rows(material.word,slot),frame.du,frame.dv);
 }
 return frame;
}
// A ray's cone at its hit (Akenine-Möller et al., "Texture Level of Detail
// Strategies for Real-Time Ray Tracing", Ray Tracing Gems ch. 20, 2019, a
// cone of no width at its origin): its width there, the
// distance it travelled times `spread`, the angle it spreads by, and the
// absolute cosine between it and the surface's geometric normal, at least
// RAY_CONE_LEAST_COSINE, so a grazing hit's footprint stays bounded. A
// spread of 0 is a ray with no cone, which samples level 0 exactly as before
// cones existed.
struct RayCone {
 width:f32,
 cosine:f32,
}
const RAY_CONE_LEAST_COSINE:f32=.1;
fn ray_cone(hit:SceneHit,outgoing:vec3<f32>,spread:f32)->RayCone {
 return RayCone(hit.distance*spread,max(abs(dot(hit.geometric_normal,outgoing)),RAY_CONE_LEAST_COSINE));
}
// The share of its UV square map binding `slot`'s coordinates the cone
// covers at the hit: the cone's cross-section, its width squared, over the
// surface's area a unit of those coordinates spans (the cross product of
// the binding's position derivatives, ray_slot_frame) times the cosine,
// as Ray Tracing Gems ch. 20 relates a triangle's texel and world areas; 0
// where the cone has no width or the coordinates do not span the triangle,
// which samples level 0.
fn ray_frame_footprint(frame:MapUvFrame,cone:RayCone)->f32 {
 let area=length(cross(frame.du,frame.dv));
 if cone.width<=0. || !(area>0.) {
  return 0.;
 }
 return cone.width*cone.width/(area*cone.cosine);
}
fn ray_map_footprint(hit:SceneHit,material:SceneMaterial,slot:u32,cone:RayCone)->f32 {
 if cone.width<=0. {
  return 0.;
 }
 return ray_frame_footprint(ray_slot_frame(hit,material,slot),cone);
}
// ray_map_footprint's twin for a binding past the record's sixteen, read
// from `more` (scene_hit_more_maps). A binding on the second UV set takes
// the hit's frame along it, which scene_decode_hit derives only where one of
// the first sixteen samples that set too; elsewhere it reads zero and the
// binding samples level 0.
fn ray_more_map_footprint(hit:SceneHit,material:SceneMaterial,more:SceneMoreMaps,slot:u32,cone:RayCone)->f32 {
 if cone.width<=0. {
  return 0.;
 }
 var frame=MapUvFrame(hit.tangent,hit.bitangent);
 if material_more_map_on_uv1(more.word,slot) {
  frame=MapUvFrame(hit.tangent1,hit.bitangent1);
 }
 if material_more_map_transformed(more.word,slot) {
  frame=map_uv_frame(scene_map_uv_rows(material.word,slot),frame.du,frame.dv);
 }
 return ray_frame_footprint(frame,cone);
}
// Whether the hit has a frame relief binding `slot`'s texel can be taken
// on: an authored tangent frame (ray_authored_frame), else a UV
// differential frame of nonzero axes.
fn ray_has_map_frame(hit:SceneHit,material:SceneMaterial,slot:u32)->bool {
 if ray_authored_frame(material,slot) {
  return true;
 }
 let frame=ray_slot_frame(hit,material,slot);
 return dot(frame.du,frame.du)!=0. && dot(frame.dv,frame.dv)!=0.;
}
// The tangent frame relief binding `slot`'s texel is taken on, the frame of
// the coordinates it was sampled at (surface_map_frame): the authored
// tangent frame carried through the binding's transform
// (ray_authored_frame), else the dual of the triangle's UV frame along the
// binding's coordinates.
fn ray_map_frame(hit:SceneHit,material:SceneMaterial,slot:u32)->mat3x3<f32> {
 if ray_authored_frame(material,slot) {
  let authored=ray_tangent_frame(hit);
  if !scene_map_transformed(material.values.map_uv_bits,slot) {
   return authored;
  }
  return map_uv_authored_frame(scene_map_uv_rows(material.word,slot),authored);
 }
 // scene_trace flips the interpolated normal of accepted two-sided backs.
 // dp/du and dp/dv come from actual triangle positions and UVs. Their dual
 // cotangent frame is the same surface gradient construction as
 // surface_map_frame. The dual UV frame must retain the signed UV
 // Jacobian. Its orientation is measured against the authored geometric
 // normal, not the back-flipped lighting normal. This is the glTF
 // tangent.w / mirrored-UV handedness; n already reverses all three TBN
 // columns for accepted back faces.
 let frame=ray_slot_frame(hit,material,slot);
 return map_uv_relief_frame(frame.du,frame.dv,hit.normal,hit.geometric_normal);
}
fn ray_normal(hit:SceneHit,material:SceneMaterial,cone:RayCone)->vec3<f32> {
 var n=hit.normal;
 if !ray_has_map_frame(hit,material,MATERIAL_SLOT_RELIEF) {
  return n;
 }
 let uv=ray_map_uv(hit,material,MATERIAL_SLOT_RELIEF);
 // A normal map's layers and a bump map's differences take the binding's
 // footprint.
 let footprint=ray_map_footprint(hit,material,MATERIAL_SLOT_RELIEF,cone);
 if normal_maps_enabled && (material.values.maps&MATERIAL_MAP_NORMAL)!=0u {
  let normal_map=material.textures[SCENE_TEXTURE_NORMAL];
  let layered=(material.values.flags&MATERIAL_NORMAL_LAYERS)!=0u;
  let phase=frame.animation_phase;
  let layers=select(1u,2u,layered);
  var first=vec4(0.);
  var second=vec4(0.);
  for (var layer=0u;layer<layers;layer++) {
   var sample_uv=uv;
   if layered {
    var params=material.values.normal_layers[0];
    if layer!=0u {
     params=material.values.normal_layers[1];
    }
    sample_uv=material_normal_layer_uv(params,uv,phase);
   }
   let sample=scene_sample_map(material.values.map_samplers,normal_map,MATERIAL_SLOT_RELIEF,sample_uv,false,footprint);
   if layer==0u {
    first=sample;
   } else {
    second=sample;
   }
  }
  let mapped=select(material_mapped_normal(material.values,first),material_layered_normal(material.values,first,second),layered);
  n=normalize(ray_map_frame(hit,material,MATERIAL_SLOT_RELIEF)*mapped);
 }
 // MaterialNode.NORMAL selects normalMap OR ELSE bumpMap: a bump map is in
 // effect only without a normal map (scene::materials::maps), so its bit
 // alone selects it, with the normal-map stage disabled too.
 if bump_maps_enabled && (material.values.maps&MATERIAL_MAP_BUMP)!=0u {
  // One authored texel on each UV axis gives the bump surface gradient, per
  // metre where raster's is per pixel: a hit has no pixel footprint (D-45).
  let bump_map=material.textures[SCENE_TEXTURE_BUMP];
  let step=1./vec2<f32>(scene_texture_size(bump_map));
  // Along the bump map's own coordinates.
  let frame=ray_slot_frame(hit,material,MATERIAL_SLOT_RELIEF);
  let du=frame.du;
  let dv=frame.dv;
  let offsets=array<vec2<f32>,4>(vec2(step.x,0.),vec2(-step.x,0.),vec2(0.,step.y),vec2(0.,-step.y));
  let taps=select(0u,4u,bump_map!=0u);
  var heights=array<f32,4>(1.,1.,1.,1.);
  for (var tap=0u;tap<taps;tap++) {
   heights[tap]=scene_sample_map(material.values.map_samplers,bump_map,MATERIAL_SLOT_RELIEF,uv+offsets[tap],false,footprint).r;
  }
  let dhdu=(heights[0]-heights[1])/(2.*step.x)*material.values.bump_scale;
  let dhdv=(heights[2]-heights[3])/(2.*step.y)*material.values.bump_scale;
  // Match Three's faceDirection correction while retaining the physical UV
  // height-gradient contract and current central-difference samples.
  let a=cross(dv,n);
  let b=cross(n,du);
  let determinant=dot(du,a)*select(-1.,1.,hit.front_face);
  n=normalize(abs(determinant)*n-sign(determinant)*(dhdu*a+dhdv*b));
 }
 return n;
}
// The coat's normal (Surface.coat_normal), as surface_coat_normal takes it,
// on ray_map_frame where the hit has one.
fn ray_coat_normal(hit:SceneHit,material:SceneMaterial,cone:RayCone)->vec3<f32> {
 if normal_maps_enabled && (material.values.maps&MATERIAL_MAP_COAT_NORMAL)!=0u && ray_has_map_frame(hit,material,MATERIAL_SLOT_COAT_NORMAL) {
  return normalize(ray_map_frame(hit,material,MATERIAL_SLOT_COAT_NORMAL)*material_coat_normal(material.values,scene_sample_map(material.values.map_samplers,material.textures[SCENE_TEXTURE_COAT_NORMAL],MATERIAL_SLOT_COAT_NORMAL,ray_map_uv(hit,material,MATERIAL_SLOT_COAT_NORMAL),false,ray_map_footprint(hit,material,MATERIAL_SLOT_COAT_NORMAL,cone))));
 }
 return hit.normal;
}
// A hit's base colour and emission, with its instance's material override
// (object_override.wgsl) as raster_material applies it: the base colour and
// alpha times its tint, the emission plus its own.
fn ray_base_color(hit:SceneHit,material:SceneMaterial,cone:RayCone)->vec4<f32> {
 return scene_base_color(material,hit.uv,hit.uv1,hit.color,ray_map_footprint(hit,material,MATERIAL_SLOT_BASE,cone))*object_override_tint(hit.instance_id);
}
// HDR images supply absolute radiance, ordinary images modulate the factor.
fn ray_mapped_emission(material:SceneMaterial,texel:vec3<f32>)->vec3<f32> {
 let image=material.textures[SCENE_TEXTURE_EMISSION];
 if ray_hdr_enabled && image!=0u && scene_source[image+SCENE_IMAGE_FORMAT]==SCENE_IMAGE_HDR {
  return texel;
 }
 return material.values.emission*texel;
}
fn ray_emission(hit:SceneHit,material:SceneMaterial,cone:RayCone)->vec3<f32> {
 var emission=ray_mapped_emission(material,scene_sample_map(material.values.map_samplers,material.textures[SCENE_TEXTURE_EMISSION],MATERIAL_SLOT_EMISSION,ray_map_uv(hit,material,MATERIAL_SLOT_EMISSION),true,ray_map_footprint(hit,material,MATERIAL_SLOT_EMISSION,cone)).rgb)+object_override_emission(hit.instance_id);
 // A hit's flags are its object record's, so a hit is moving exactly where
 // raster's object.flags say so.
 if !instance_emission_enabled && (hit.instance_flags&OBJECT_STATIC)==0u {
  emission=vec3(0.);
 }
 return emission;
}
// Material map samples for a ray hit, gathered in one loop over a bitmask of
// active non-zero textures so backend compilers inline `scene_sample_texture`
// (and its BC7 decoder) once instead of per map slot.
const RAY_FETCH_BASE:u32=0u;
const RAY_FETCH_EMISSION:u32=1u;
const RAY_FETCH_MR:u32=2u;
const RAY_FETCH_NORMAL_0:u32=3u;
const RAY_FETCH_NORMAL_1:u32=4u;
const RAY_FETCH_BUMP_0:u32=5u;
const RAY_FETCH_BUMP_1:u32=6u;
const RAY_FETCH_BUMP_2:u32=7u;
const RAY_FETCH_BUMP_3:u32=8u;
const RAY_FETCH_ANISOTROPY:u32=9u;
const RAY_FETCH_CLEARCOAT:u32=10u;
const RAY_FETCH_COAT_ROUGHNESS:u32=11u;
const RAY_FETCH_COAT_NORMAL:u32=12u;
const RAY_FETCH_SPECULAR:u32=13u;
const RAY_FETCH_SPECULAR_COLOR:u32=14u;
const RAY_FETCH_OCCLUSION:u32=15u;
const RAY_FETCH_SHEEN_COLOR:u32=16u;
const RAY_FETCH_SHEEN_ROUGHNESS:u32=17u;
const RAY_FETCH_DIFFUSE_TRANSMISSION:u32=18u;
const RAY_FETCH_DIFFUSE_TRANSMISSION_COLOR:u32=19u;
const RAY_FETCH_THICKNESS:u32=20u;
const RAY_FETCH_IRIDESCENCE:u32=21u;
const RAY_FETCH_IRIDESCENCE_THICKNESS:u32=22u;

struct RaySurfaceMaps {
 base:vec4<f32>,
 emission:vec3<f32>,
 mr:vec4<f32>,
 normal0:vec4<f32>,
 normal1:vec4<f32>,
 bump:vec4<f32>,
 anisotropy:vec3<f32>,
 clearcoat:vec4<f32>,
 coat_roughness:vec4<f32>,
 coat_normal:vec4<f32>,
 specular:vec4<f32>,
 specular_color:vec4<f32>,
 occlusion:vec4<f32>,
 sheen_color:vec4<f32>,
 sheen_roughness:vec4<f32>,
 diffuse_transmission:vec4<f32>,
 diffuse_transmission_color:vec4<f32>,
 thickness:vec4<f32>,
 iridescence:vec4<f32>,
 iridescence_thickness:vec4<f32>,
 has_relief_frame:bool,
 has_coat_normal_frame:bool,
}

fn ray_fetch_surface_maps(hit:SceneHit,material:SceneMaterial,cone:RayCone,need_base_emission:bool,own_light:bool,unlit:bool,probe_hit:bool)->RaySurfaceMaps {
 var out=RaySurfaceMaps(
  vec4(1.),vec3(1.),vec4(1.),vec4(1.),vec4(1.),vec4(1.),vec3(1.),
  vec4(1.),vec4(1.),vec4(1.),vec4(1.),vec4(1.),vec4(1.),vec4(1.),
  vec4(1.),vec4(1.),vec4(1.),vec4(1.),vec4(1.),vec4(1.),false,false,
 );
 let maps=material.values.maps;
 var pending=0u;
 if need_base_emission {
  if material.textures[SCENE_TEXTURE_BASE]!=0u {
   pending|=1u<<RAY_FETCH_BASE;
  }
  if own_light && material.textures[SCENE_TEXTURE_EMISSION]!=0u {
   pending|=1u<<RAY_FETCH_EMISSION;
  }
 }
 var relief_uv=vec2(0.);
 var relief_footprint=0.;
 var bump_step=vec2(0.);
 var more=SceneMoreMaps(0u,vec2(0.));
 var specular_image=0u;
 var specular_color_image=0u;
 var occlusion_image=0u;
 if !unlit {
  if material.textures[SCENE_TEXTURE_METALLIC_ROUGHNESS]!=0u {
   pending|=1u<<RAY_FETCH_MR;
  }
  let want_normal=normal_maps_enabled && (maps&MATERIAL_MAP_NORMAL)!=0u;
  let want_bump=bump_maps_enabled && (maps&MATERIAL_MAP_BUMP)!=0u;
  if want_normal || want_bump {
   out.has_relief_frame=ray_has_map_frame(hit,material,MATERIAL_SLOT_RELIEF);
   if out.has_relief_frame {
    relief_uv=ray_map_uv(hit,material,MATERIAL_SLOT_RELIEF);
    relief_footprint=ray_map_footprint(hit,material,MATERIAL_SLOT_RELIEF,cone);
    if want_normal && material.textures[SCENE_TEXTURE_NORMAL]!=0u {
     pending|=1u<<RAY_FETCH_NORMAL_0;
     if (material.values.flags&MATERIAL_NORMAL_LAYERS)!=0u {
      pending|=1u<<RAY_FETCH_NORMAL_1;
     }
    }
    if want_bump && material.textures[SCENE_TEXTURE_BUMP]!=0u {
     bump_step=1./vec2<f32>(scene_texture_size(material.textures[SCENE_TEXTURE_BUMP]));
     pending|=(1u<<RAY_FETCH_BUMP_0)|(1u<<RAY_FETCH_BUMP_1)|(1u<<RAY_FETCH_BUMP_2)|(1u<<RAY_FETCH_BUMP_3);
    }
   }
  }
  if anisotropy_enabled && !probe_hit && material.values.anisotropy_strength>0. && material.textures[SCENE_TEXTURE_ANISOTROPY]!=0u {
   pending|=1u<<RAY_FETCH_ANISOTROPY;
  }
  if clearcoat_enabled && !probe_hit && material.values.coat>0. {
   if material.textures[SCENE_TEXTURE_CLEARCOAT]!=0u {
    pending|=1u<<RAY_FETCH_CLEARCOAT;
   }
   if material.textures[SCENE_TEXTURE_COAT_ROUGHNESS]!=0u {
    pending|=1u<<RAY_FETCH_COAT_ROUGHNESS;
   }
   if normal_maps_enabled && (maps&MATERIAL_MAP_COAT_NORMAL)!=0u {
    out.has_coat_normal_frame=ray_has_map_frame(hit,material,MATERIAL_SLOT_COAT_NORMAL);
    if out.has_coat_normal_frame && material.textures[SCENE_TEXTURE_COAT_NORMAL]!=0u {
     pending|=1u<<RAY_FETCH_COAT_NORMAL;
    }
   }
  }
  if occlusion_specular_maps_enabled && (maps&(MATERIAL_MAP_SPECULAR|MATERIAL_MAP_SPECULAR_COLOR|MATERIAL_MAP_OCCLUSION))!=0u {
   more=scene_hit_more_maps(hit,material);
   if (maps&MATERIAL_MAP_SPECULAR)!=0u {
    specular_image=scene_material_texture(material,SCENE_TEXTURE_SPECULAR);
    if specular_image!=0u {
     pending|=1u<<RAY_FETCH_SPECULAR;
    }
   }
   if (maps&MATERIAL_MAP_SPECULAR_COLOR)!=0u {
    specular_color_image=scene_material_texture(material,SCENE_TEXTURE_SPECULAR_COLOR);
    if specular_color_image!=0u {
     pending|=1u<<RAY_FETCH_SPECULAR_COLOR;
    }
   }
   if (maps&MATERIAL_MAP_OCCLUSION)!=0u {
    occlusion_image=scene_material_texture(material,SCENE_TEXTURE_OCCLUSION);
    if occlusion_image!=0u {
     pending|=1u<<RAY_FETCH_OCCLUSION;
    }
   }
  }
  if sheens_enabled && !probe_hit && any(material.values.sheen>vec3(0.)) {
   if material.textures[SCENE_TEXTURE_SHEEN_COLOR]!=0u {
    pending|=1u<<RAY_FETCH_SHEEN_COLOR;
   }
   if material.textures[SCENE_TEXTURE_SHEEN_ROUGHNESS]!=0u {
    pending|=1u<<RAY_FETCH_SHEEN_ROUGHNESS;
   }
  }
  if diffuse_transmission_enabled && material.values.diffuse_transmission>0. {
   if material.textures[SCENE_TEXTURE_DIFFUSE_TRANSMISSION]!=0u {
    pending|=1u<<RAY_FETCH_DIFFUSE_TRANSMISSION;
   }
   if material.textures[SCENE_TEXTURE_DIFFUSE_TRANSMISSION_COLOR]!=0u {
    pending|=1u<<RAY_FETCH_DIFFUSE_TRANSMISSION_COLOR;
   }
   if material.textures[SCENE_TEXTURE_THICKNESS]!=0u {
    pending|=1u<<RAY_FETCH_THICKNESS;
   }
  }
  if films_enabled && material.values.iridescence>0. {
   if material.textures[SCENE_TEXTURE_IRIDESCENCE]!=0u {
    pending|=1u<<RAY_FETCH_IRIDESCENCE;
   }
   if material.textures[SCENE_TEXTURE_IRIDESCENCE_THICKNESS]!=0u {
    pending|=1u<<RAY_FETCH_IRIDESCENCE_THICKNESS;
   }
  }
 }
 while pending!=0u {
  let kind=countTrailingZeros(pending);
  pending&=pending-1u;
  var image=0u;
  var slot=MATERIAL_SLOT_BASE;
  var srgb=false;
  var custom_uv=false;
  var is_more=false;
  var sample_uv=vec2(0.);
  var footprint=0.;
  switch kind {
   case RAY_FETCH_BASE: {
    image=material.textures[SCENE_TEXTURE_BASE];
    slot=MATERIAL_SLOT_BASE;
    srgb=true;
   }
   case RAY_FETCH_EMISSION: {
    image=material.textures[SCENE_TEXTURE_EMISSION];
    slot=MATERIAL_SLOT_EMISSION;
    srgb=true;
   }
   case RAY_FETCH_MR: {
    image=material.textures[SCENE_TEXTURE_METALLIC_ROUGHNESS];
    slot=MATERIAL_SLOT_METALLIC_ROUGHNESS;
   }
   case RAY_FETCH_NORMAL_0,RAY_FETCH_NORMAL_1: {
    if normal_maps_enabled {
     image=material.textures[SCENE_TEXTURE_NORMAL];
     slot=MATERIAL_SLOT_RELIEF;
     custom_uv=true;
     footprint=relief_footprint;
     sample_uv=relief_uv;
     if (material.values.flags&MATERIAL_NORMAL_LAYERS)!=0u {
      var params=material.values.normal_layers[0];
      if kind==RAY_FETCH_NORMAL_1 {
       params=material.values.normal_layers[1];
      }
      sample_uv=material_normal_layer_uv(params,relief_uv,frame.animation_phase);
     }
    }
   }
   case RAY_FETCH_BUMP_0,RAY_FETCH_BUMP_1,RAY_FETCH_BUMP_2,RAY_FETCH_BUMP_3: {
    if bump_maps_enabled {
     image=material.textures[SCENE_TEXTURE_BUMP];
     slot=MATERIAL_SLOT_RELIEF;
     custom_uv=true;
     footprint=relief_footprint;
     var delta=vec2(0.,-bump_step.y);
     if kind==RAY_FETCH_BUMP_0 {
      delta=vec2(bump_step.x,0.);
     } else if kind==RAY_FETCH_BUMP_1 {
      delta=vec2(-bump_step.x,0.);
     } else if kind==RAY_FETCH_BUMP_2 {
      delta=vec2(0.,bump_step.y);
     }
     sample_uv=relief_uv+delta;
    }
   }
   case RAY_FETCH_ANISOTROPY: {
    if anisotropy_enabled && !probe_hit {
     image=material.textures[SCENE_TEXTURE_ANISOTROPY];
     slot=MATERIAL_SLOT_ANISOTROPY;
    }
   }
   case RAY_FETCH_CLEARCOAT: {
    if clearcoat_enabled && !probe_hit {
     image=material.textures[SCENE_TEXTURE_CLEARCOAT];
     slot=MATERIAL_SLOT_CLEARCOAT;
    }
   }
   case RAY_FETCH_COAT_ROUGHNESS: {
    if clearcoat_enabled && !probe_hit {
     image=material.textures[SCENE_TEXTURE_COAT_ROUGHNESS];
     slot=MATERIAL_SLOT_COAT_ROUGHNESS;
    }
   }
   case RAY_FETCH_COAT_NORMAL: {
    if clearcoat_enabled && !probe_hit && normal_maps_enabled {
     image=material.textures[SCENE_TEXTURE_COAT_NORMAL];
     slot=MATERIAL_SLOT_COAT_NORMAL;
    }
   }
   case RAY_FETCH_SPECULAR: {
    if occlusion_specular_maps_enabled {
     image=specular_image;
     slot=MATERIAL_SLOT_SPECULAR;
     is_more=true;
    }
   }
   case RAY_FETCH_SPECULAR_COLOR: {
    if occlusion_specular_maps_enabled {
     image=specular_color_image;
     slot=MATERIAL_SLOT_SPECULAR_COLOR;
     srgb=true;
     is_more=true;
    }
   }
   case RAY_FETCH_OCCLUSION: {
    if occlusion_specular_maps_enabled {
     image=occlusion_image;
     slot=MATERIAL_SLOT_OCCLUSION;
     is_more=true;
    }
   }
   case RAY_FETCH_SHEEN_COLOR: {
    if sheens_enabled && !probe_hit {
     image=material.textures[SCENE_TEXTURE_SHEEN_COLOR];
     slot=MATERIAL_SLOT_SHEEN_COLOR;
     srgb=true;
    }
   }
   case RAY_FETCH_SHEEN_ROUGHNESS: {
    if sheens_enabled && !probe_hit {
     image=material.textures[SCENE_TEXTURE_SHEEN_ROUGHNESS];
     slot=MATERIAL_SLOT_SHEEN_ROUGHNESS;
    }
   }
   case RAY_FETCH_DIFFUSE_TRANSMISSION: {
    if diffuse_transmission_enabled {
     image=material.textures[SCENE_TEXTURE_DIFFUSE_TRANSMISSION];
     slot=MATERIAL_SLOT_DIFFUSE_TRANSMISSION;
    }
   }
   case RAY_FETCH_DIFFUSE_TRANSMISSION_COLOR: {
    if diffuse_transmission_enabled {
     image=material.textures[SCENE_TEXTURE_DIFFUSE_TRANSMISSION_COLOR];
     slot=MATERIAL_SLOT_DIFFUSE_TRANSMISSION_COLOR;
     srgb=true;
    }
   }
   case RAY_FETCH_THICKNESS: {
    if diffuse_transmission_enabled {
     image=material.textures[SCENE_TEXTURE_THICKNESS];
     slot=MATERIAL_SLOT_THICKNESS;
    }
   }
   case RAY_FETCH_IRIDESCENCE: {
    if films_enabled {
     image=material.textures[SCENE_TEXTURE_IRIDESCENCE];
     slot=MATERIAL_SLOT_IRIDESCENCE;
    }
   }
   case RAY_FETCH_IRIDESCENCE_THICKNESS: {
    if films_enabled {
     image=material.textures[SCENE_TEXTURE_IRIDESCENCE_THICKNESS];
     slot=MATERIAL_SLOT_IRIDESCENCE_THICKNESS;
    }
   }
   default: {}
  }
  if image==0u {
   continue;
  }
  var state=0u;
  if occlusion_specular_maps_enabled && is_more {
   sample_uv=scene_more_map_uv(material,more.word,slot,hit.uv,more.uv1);
   state=material_more_map_sampler(more.word,slot);
   footprint=ray_more_map_footprint(hit,material,more,slot,cone);
  } else {
   if !custom_uv {
    sample_uv=ray_map_uv(hit,material,slot);
    footprint=ray_map_footprint(hit,material,slot,cone);
   }
   state=material_map_sampler(material.values.map_samplers,slot);
  }
  let texel=scene_sample_texture(image,sample_uv,state,srgb,footprint);
  switch kind {
   case RAY_FETCH_BASE: { out.base=texel; }
   case RAY_FETCH_EMISSION: { out.emission=texel.rgb; }
   case RAY_FETCH_MR: { out.mr=texel; }
   case RAY_FETCH_NORMAL_0: { if normal_maps_enabled { out.normal0=texel; } }
   case RAY_FETCH_NORMAL_1: { if normal_maps_enabled { out.normal1=texel; } }
   case RAY_FETCH_BUMP_0: { if bump_maps_enabled { out.bump.x=texel.r; } }
   case RAY_FETCH_BUMP_1: { if bump_maps_enabled { out.bump.y=texel.r; } }
   case RAY_FETCH_BUMP_2: { if bump_maps_enabled { out.bump.z=texel.r; } }
   case RAY_FETCH_BUMP_3: { if bump_maps_enabled { out.bump.w=texel.r; } }
   case RAY_FETCH_ANISOTROPY: { if anisotropy_enabled && !probe_hit { out.anisotropy=texel.rgb; } }
   case RAY_FETCH_CLEARCOAT: { if clearcoat_enabled && !probe_hit { out.clearcoat=texel; } }
   case RAY_FETCH_COAT_ROUGHNESS: { if clearcoat_enabled && !probe_hit { out.coat_roughness=texel; } }
   case RAY_FETCH_COAT_NORMAL: { if clearcoat_enabled && !probe_hit && normal_maps_enabled { out.coat_normal=texel; } }
   case RAY_FETCH_SPECULAR: { if occlusion_specular_maps_enabled { out.specular=texel; } }
   case RAY_FETCH_SPECULAR_COLOR: { if occlusion_specular_maps_enabled { out.specular_color=texel; } }
   case RAY_FETCH_OCCLUSION: { if occlusion_specular_maps_enabled { out.occlusion=texel; } }
   case RAY_FETCH_SHEEN_COLOR: { if sheens_enabled && !probe_hit { out.sheen_color=texel; } }
   case RAY_FETCH_SHEEN_ROUGHNESS: { if sheens_enabled && !probe_hit { out.sheen_roughness=texel; } }
   case RAY_FETCH_DIFFUSE_TRANSMISSION: { if diffuse_transmission_enabled { out.diffuse_transmission=texel; } }
   case RAY_FETCH_DIFFUSE_TRANSMISSION_COLOR: { if diffuse_transmission_enabled { out.diffuse_transmission_color=texel; } }
   case RAY_FETCH_THICKNESS: { if diffuse_transmission_enabled { out.thickness=texel; } }
   case RAY_FETCH_IRIDESCENCE: { if films_enabled { out.iridescence=texel; } }
   case RAY_FETCH_IRIDESCENCE_THICKNESS: { if films_enabled { out.iridescence_thickness=texel; } }
   default: {}
  }
 }
 return out;
}

// Its decals are those of `clusters`, the ray hits' lists; its maps are
// sampled where `cone` covers them (ray_map_footprint).
fn ray_surface(hit:SceneHit,material:SceneMaterial,base:vec4<f32>,emission:vec3<f32>,outgoing:vec3<f32>,clusters:ClusterRange,cone:RayCone)->Surface {
 let fetched=ray_fetch_surface_maps(hit,material,cone,false,false,false,false);
 return ray_surface_from_maps(hit,material,base,emission,outgoing,clusters,fetched,false);
}
fn ray_surface_from_maps(hit:SceneHit,material:SceneMaterial,base:vec4<f32>,emission:vec3<f32>,outgoing:vec3<f32>,clusters:ClusterRange,fetched:RaySurfaceMaps,probe_hit:bool)->Surface {
 let unlit=(material.values.flags&MATERIAL_UNLIT)!=0u;
 let maps=material.values.maps;
 var relief_n=hit.normal;
 if fetched.has_relief_frame {
  if normal_maps_enabled && (maps&MATERIAL_MAP_NORMAL)!=0u {
   let layered=(material.values.flags&MATERIAL_NORMAL_LAYERS)!=0u;
   let mapped=select(material_mapped_normal(material.values,fetched.normal0),material_layered_normal(material.values,fetched.normal0,fetched.normal1),layered);
   relief_n=normalize(ray_map_frame(hit,material,MATERIAL_SLOT_RELIEF)*mapped);
  }
  if bump_maps_enabled && (maps&MATERIAL_MAP_BUMP)!=0u {
   let step=1./vec2<f32>(scene_texture_size(material.textures[SCENE_TEXTURE_BUMP]));
   let frame=ray_slot_frame(hit,material,MATERIAL_SLOT_RELIEF);
   let du=frame.du;
   let dv=frame.dv;
   let dhdu=(fetched.bump.x-fetched.bump.y)/(2.*step.x)*material.values.bump_scale;
   let dhdv=(fetched.bump.z-fetched.bump.w)/(2.*step.y)*material.values.bump_scale;
   let a=cross(dv,relief_n);
   let b=cross(relief_n,du);
   let determinant=dot(du,a)*select(-1.,1.,hit.front_face);
   relief_n=normalize(abs(determinant)*relief_n-sign(determinant)*(dhdu*a+dhdv*b));
  }
 }
 var decaled=DecalSurface(base.rgb,relief_n,material.values.roughness*fetched.mr.g,material.values.metallic*fetched.mr.b);
 if !unlit {
  decaled=decal_surface(decaled,clusters,hit.position,hit.normal,vec3(0.),vec3(0.));
 }
 let n=decaled.normal;
 var anisotropy=vec4(0.);
 if anisotropy_enabled && !probe_hit && material.values.anisotropy_strength>0. {
  anisotropy=pbr_resolve_anisotropy(n,ray_tangent_frame(hit),material.values.anisotropy_strength,material.values.anisotropy_rotation,(maps&MATERIAL_MAP_ANISOTROPY)!=0u,fetched.anisotropy);
 }
 var s:Surface;
 s.position=hit.position;
 s.view=outgoing;
 s.viewer=hit.distance;
 s.normal=n;
 s.geometry_normal=hit.normal;
 s.base=vec4(decaled.base,base.a);
 s.metallic=decaled.metallic;
 // The specular and specular colour maps and an occlusion map of its own,
 // as raster_material and raster_surface take them: only while the scene
 // holds a material with one (occlusion_specular_maps_enabled), and then
 // where their bits are set, their words read there alone; else the record's
 // factors and the metallic-roughness texel, as before those maps existed.
 var specular=vec4(1.);
 var specular_color=vec4(1.);
 var occlusion=fetched.mr;
 if occlusion_specular_maps_enabled {
  if (maps&MATERIAL_MAP_SPECULAR)!=0u {
   specular=fetched.specular;
  }
  if (maps&MATERIAL_MAP_SPECULAR_COLOR)!=0u {
   specular_color=fetched.specular_color;
  }
  if (maps&MATERIAL_MAP_OCCLUSION)!=0u {
   occlusion=fetched.occlusion;
  }
 }
 s.specular=material_specular(material.values,specular);
 s.dielectric_f0=material_dielectric_f0(material.values,specular_color,s.specular);
 s.roughness=clamp(decaled.roughness,PBR_MIN_PERCEPTUAL_ROUGHNESS,1.);
 // The coat's and the film's maps, as raster_surface takes them; a map
 // not in effect reads white (texture word 0).
 s.coat_normal=n;
 if clearcoat_enabled {
  var coat_roughness=material.values.coat_roughness;
  s.coat_normal=hit.normal;
  if !probe_hit && material.values.coat>0. {
   s.coat=material_coat(material.values,fetched.clearcoat);
   coat_roughness=material_coat_roughness(material.values,fetched.coat_roughness);
   if normal_maps_enabled && (maps&MATERIAL_MAP_COAT_NORMAL)!=0u && fetched.has_coat_normal_frame {
    s.coat_normal=normalize(ray_map_frame(hit,material,MATERIAL_SLOT_COAT_NORMAL)*material_coat_normal(material.values,fetched.coat_normal));
   }
  }
  // A coatless surface's coat normal is its base normal (Surface).
  if s.coat<=0. {
   s.coat_normal=n;
  }
  s.coat_roughness=clamp(coat_roughness,PBR_MIN_PERCEPTUAL_ROUGHNESS,1.);
 }
 // The sheen's and the diffuse transmission's maps likewise, their colours
 // sRGB.
 var sheen_roughness=material.values.sheen_roughness;
 if sheens_enabled && !probe_hit && any(material.values.sheen>vec3(0.)) {
  s.sheen=material_sheen(material.values,fetched.sheen_color);
  sheen_roughness=material_sheen_roughness(material.values,fetched.sheen_roughness);
 }
 s.sheen_roughness=clamp(sheen_roughness,PBR_MIN_PERCEPTUAL_ROUGHNESS,1.);
 s.diffuse_transmission_color=material.values.diffuse_transmission_color;
 if diffuse_transmission_enabled && material.values.diffuse_transmission>0. {
  s.diffuse_transmission=material_diffuse_transmission(material.values,fetched.diffuse_transmission);
  s.diffuse_transmission_color=material_diffuse_transmission_color(material.values,fetched.diffuse_transmission_color);
  // Its volume, as raster_surface takes it.
  let thickness=material_thickness(material.values,fetched.thickness);
  s.volume_thickness=transmission_world_thickness(thickness,objects[hit.instance_id].model);
  s.volume_attenuation=material.values.attenuation;
 }
 s.anisotropy=anisotropy;
 s.emission=emission;
 s.environment_scale=select(1.,material.values.environment_scale,anisotropy_enabled);
 s.occlusion=material_occlusion(material.values,occlusion);
 s.unlit=unlit;
 s.moving=(hit.instance_flags&OBJECT_STATIC)==0u;
 if films_enabled && material.values.iridescence>0. {
  let strength=material_iridescence(material.values,fetched.iridescence);
  let thickness=material_iridescence_thickness(material.values,fetched.iridescence_thickness);
  s.film=surface_film(s,strength,material.values.iridescence_ior,thickness);
 }
 return s;
}
// Where a probe hit's visibility ray starts past the hit, and how far
// short of the light it ends (light_visibility_ray), in metres: Wicked's
// DDGI shadow ray's TMin (ddgi_raytraceCS.hlsl).
const PROBE_HIT_T_MIN:f32=.001;
// A probe ray's hit's direct light (SHADOW_RECEIVER_PROBE_HIT), the
// dynamic GI probes': one light of the frame's
// directional lights and the lights of `list` the surface takes, drawn by
// `random.x` in proportion to the luminance of the diffuse light it would
// bring unshadowed, f, the light's own f times the sum W of every light's
// luminance over its own; its diffuse light alone, unoccluded by a map,
// and, for a light that casts a shadow, its visibility one any-hit ray
// toward it through the one acceptance predicate over both kinds of
// instance and both sides of every triangle, at its shadow opacity, the
// ray not cast at or below the cutoff. The estimate's mean is the sum of
// every light's shadowed light, as a uniform draw's is; its luminance is W
// at most, where a uniform draw of one light of N returned N times a
// light's, and a hit one light alone reaches returns that light's exactly
// (D-167).
// A light that casts no shadow lights the hit unoccluded, as it lights every
// other receiver, as Godot's VoxelGI traces a light only where it has one
// (b13043816a0f234985030ec035363a005bc86c32,
// servers/rendering/renderer_rd/shaders/environment/voxel_gi.glsl 297,
// `has_shadow` from gi.cpp 3036; MIT, src/LICENSE-godot.txt). The ray ends
// short of where `random.yz` draws it on the light, as ray-traced shadows'
// rays do (light_surface.wgsl, light_visibility_ray): a point of a point or
// spot light's sphere or of a rectangle's face, or a direction within a
// directional light's disc. A hit that passes diffuse light to its other
// side takes a light behind it there (surface_transmitted_brdf), seen by
// the same ray, which then leaves from its transmitted lobe's point
// (surface_transmitted_point), a thin wall's own face behind at its TMin.
//
// Ports Wicked Engine df44c3db4c4927492bc9c791eac715d98d7ed091's light
// sampling at a hit (WickedEngine/shaders/ddgi_raytraceCS.hlsl 329–490: one
// light drawn uniformly, its diffuse light times NdotL / PI times the light
// count, and a TraceRay_Any shadow ray from 0.001 to the light, to infinity
// for a directional light, culling no side), MIT (src/LICENSE-wicked.txt).
// Changed: each light reaches the hit as every receiver's does
// (scene_light_sample, a rectangle integrated over its face), its shadow
// opacity applies, a light without a shadow casts no ray, and the ray's
// end is drawn on the light as SGL3D's ray-traced shadows draw it and
// ends its TMin short of it, so the light's own fixture never occludes it
// (#228). Changed (#1042): the light is drawn in proportion to its
// unshadowed light's luminance where Wicked draws it uniformly, as Shirley,
// Wang and Zimmerman choose one light of many by its estimated
// contribution ("Monte Carlo Techniques for Direct Lighting Calculations",
// ACM TOG 15(1), 1996), in one pass over the lights by a weighted reservoir
// of one (Chao, "A General Purpose Unequal Probability Sampling Plan",
// Biometrika 69(3), 1982), its one random number mapped back to [0, 1)
// after each light's outcome. Where one light of a cluster's N gives most
// of a hit's light, a uniform draw returned nothing for N - 1 hits of N and
// N times the light for one, which the probe's ray held raw. Not
// taken: NVIDIA RTXGI's shading of every light at a hit (practice only),
// which casts a shadow ray for each. The allocation measures a
// texel's inconsistency against its own deviation, so less noise leaves it
// as it was: in a static room with two shadowed lights a probe still traced
// about 63 rays a frame at High after 250 frames with one light per hit and
// 76 with every light, each hit casting a shadow ray per light.
// The light a probe hit drew (probe_hit_light): its unshadowed light at
// the hit and that light's luminance, its direction, and which light it
// is, a directional light's index or a scene light's.
struct ProbeHitPick {
 light:vec3<f32>,
 weight:f32,
 direction:vec3<f32>,
 index:u32,
 directional:bool,
}
// The largest f32 below 1: a draw at 1, which a hash's word near 2^32
// rounds to, would pass over a light that is certain.
const PROBE_HIT_DRAW_MOST:f32=.99999994;
fn probe_hit_light(s:Surface,list:ClusterRange,random:vec3<f32>)->vec3<f32> {
 // The surface's reflectance as shade_lit derives it, its DFG lookup at the
 // view included, so each light is shaded as every receiver's lights are.
 return probe_hit_light_reflecting(s,surface_view_reflectance(s),list,random);
}
// probe_hit_light with the surface's reflectance as shade_lit derives it,
// which shade_ray_hit finds once for both. Each light's diffuse light alone
// is evaluated (surface_direct_diffuse), as surface_direct_light gives it
// at LightSample.specular 0.
struct ProbeHitShaded {
 base_color:vec3<f32>,
 direct_light:vec3<f32>,
 ray:SceneRay,
 sides:u32,
 opacity:f32,
 needs_ray:bool,
}

fn probe_hit_light_plan(base_color:vec3<f32>,s:Surface,reflectance:SurfaceReflectance,list:ClusterRange,random:vec3<f32>)->ProbeHitShaded {
 var plan=ProbeHitShaded(
  base_color,vec3(0.),SceneRay(vec4(0.),vec4(0.)),SCENE_SIDES_BOTH,0.,false,
 );
 let transmits=surface_transmits(s);
 let back=surface_transmitted_point(s);
 // The lights taken so far: their luminances' sum, the one drawn among
 // them, and the draw, uniform in [0, 1) whatever the lights before it
 // came to.
 var total=0.;
 var pick=ProbeHitPick(vec3(0.),0.,vec3(0.),0u,false);
 var draw=min(random.x,PROBE_HIT_DRAW_MOST);
 // Lazily cache the front/back light-grid sun visibility across directional lights.
 var sun_cached=vec2(-1.);
 // The directional lights, then the cluster's, in their lists' order: at
 // most FRAME_DIRECTIONAL_LIGHTS and CLUSTER_MOST_ITEMS (cluster_range).
 let local_count=select(0u,list.lights,local_lights_enabled);
 for (var at=0u;at<FRAME_DIRECTIONAL_LIGHTS+local_count;at++) {
  var sample:LightSample;
  var index=at;
  let directional=!local_lights_enabled || at<FRAME_DIRECTIONAL_LIGHTS;
  if directional {
   let light=frame.directional_lights[at];
   if light.illuminance<=0. {
    continue;
   }
   let direction=normalize(light.direction_to_light);
   let behind=dot(s.normal,direction)<=0.;
   if behind && !transmits {
    continue;
   }
   var sun:f32;
   if behind {
    if sun_cached.y<0. {
     sun_cached.y=grid_sun(grid_sample(back,-s.geometry_normal));
    }
    sun=sun_cached.y;
   } else {
    if sun_cached.x<0. {
     sun_cached.x=grid_sun(grid_sample(s.position,s.geometry_normal));
    }
    sun=sun_cached.x;
   }
   sample=LightSample(direction,light.color*light.illuminance*sun,select(1.,0.,behind),select(0.,1.,behind),0.,NO_RECT_LIGHT,0.);
  } else {
   index=cluster_item(list.first+at-FRAME_DIRECTIONAL_LIGHTS);
   // A probe hit takes diffuse light alone, which its base normal bounds.
   sample=scene_light_sample(index,s.position,s.normal,s.normal,s.geometry_normal,vec2(0.),SHADOW_RECEIVER_PROBE_HIT,transmits,back,0.,vec3(0.),vec3(0.));
   if sample.visibility<=0. && sample.transmitted_visibility<=0. {
    continue;
   }
  }
  let light=surface_direct_diffuse(s,reflectance,sample);
  let weight=luminance(light);
  // A light that brings nothing is never drawn, and weighs nothing.
  if !(weight>0.) {
   continue;
  }
  total+=weight;
  // The light replaces the one drawn so far by its share of the sum; the
  // draw's place within the outcome it fell in is uniform again. The
  // first light with a weight is certain.
  let share=weight/total;
  if pick.weight<=0. || draw<share {
   pick=ProbeHitPick(light,weight,sample.direction,index,directional);
   draw=min(draw/share,PROBE_HIT_DRAW_MOST);
  } else {
   draw=min((draw-share)/(1.-share),PROBE_HIT_DRAW_MOST);
  }
 }
 if pick.weight<=0. {
  return plan;
 }
 // The visibility ray's direction: toward where it ends on the light.
 var ray=vec3(0.);
 // A light at infinity: Wicked's FLT_MAX.
 var distance=3.402823466e+38;
 // The shadow opacity of a light that casts a shadow, else none.
 var opacity=0.;
 // The visibility ray's side policy: both sides, as the probe ray's.
 var sides=SCENE_SIDES_BOTH;
 // Where the visibility ray leaves: the hit, or, toward a light behind a
 // hit that passes light through, its transmitted lobe's point.
 var origin=s.position;
 if !local_lights_enabled || pick.directional {
  let light=frame.directional_lights[pick.index];
  origin=select(s.position,back,dot(s.normal,pick.direction)<=0.);
  // The light with the frame's cascades is the one directional light
  // that casts a shadow. Its visibility ray leaves within its disc.
  opacity=select(0.,light.shadow_opacity,(light.flags&DIRECTIONAL_LIGHT_SHADOW)!=0u);
  ray=directional_ray_direction(pick.direction,light.disc_radius,random.yz);
  // Its ray passes what casts no directional shadow, as the cascades do.
  sides=SCENE_SIDES_DIRECTIONAL_BOTH;
 } else {
  origin=select(s.position,back,transmits && dot(s.normal,pick.direction)<0.);
  let light=lights[pick.index];
  let visibility_ray=light_visibility_ray(light,origin,random.yz,PROBE_HIT_T_MIN);
  ray=visibility_ray.xyz;
  distance=visibility_ray.w;
  opacity=select(0.,light.shadow_opacity,(light.flags&LIGHT_CASTS_SHADOW)!=0u);
 }
 plan.direct_light=pick.light*(total/pick.weight);
 plan.ray=SceneRay(vec4(origin,PROBE_HIT_T_MIN),vec4(ray,distance));
 plan.sides=sides;
 plan.opacity=opacity;
 plan.needs_ray=opacity>SHADOW_OPACITY_CUTOFF;
 return plan;
}

fn probe_hit_light_finish(plan:ProbeHitShaded,visible:bool)->vec3<f32> {
 var visibility=1.;
 if plan.needs_ray {
  visibility=shadow_opacity_visibility(select(0.,1.,visible),plan.opacity);
 }
 // One visibility scales the light's front and transmitted lobes alike,
 // as its one ray saw both.
 return plan.direct_light*visibility;
}

fn probe_hit_light_reflecting(s:Surface,reflectance:SurfaceReflectance,list:ClusterRange,random:vec3<f32>)->vec3<f32> {
 let plan=probe_hit_light_plan(vec3(0.),s,reflectance,list,random);
 var visible=true;
 if plan.needs_ray {
  visible=scene_segment_visible(plan.ray.origin.xyz,plan.ray.direction.xyz,plan.ray.origin.w,plan.ray.direction.w,plan.sides);
 }
 return probe_hit_light_finish(plan,visible);
}

// A light may represent the emission of one fixture while another
// instance of that same model supplies its own. Both still block rays.
fn ray_emits_into_gi(material_flags:u32,instance_flags:u32)->bool {
 return (material_flags&MATERIAL_EMITS_INTO_GI)!=0u && (instance_flags&OBJECT_NO_GI_EMISSION)==0u;
}

// Shades a dynamic GI probe hit without casting its visibility ray, returning
// the ray to trace so the caller can share one `scene_trace` call site for
// both the probe ray and its direct-light visibility ray.
fn shade_probe_hit_plan(hit:SceneHit,outgoing:vec3<f32>,random:vec3<f32>,cone_spread:f32,emission_weight:f32)->ProbeHitShaded {
 var empty=ProbeHitShaded(
  vec3(0.),vec3(0.),SceneRay(vec4(0.),vec4(0.)),SCENE_SIDES_BOTH,0.,false,
 );
 let material=scene_material(hit.material_word);
 let cone=ray_cone(hit,outgoing,cone_spread);
 let own_light=ray_emits_into_gi(material.values.flags,hit.instance_flags);
 let unlit=(material.values.flags&MATERIAL_UNLIT)!=0u;
 if unlit && !own_light {
  return empty;
 }
 let fetched=ray_fetch_surface_maps(hit,material,cone,true,own_light,unlit,true);
 let base=material.values.base*hit.color*fetched.base*object_override_tint(hit.instance_id);
 var emission=vec3(0.);
 if own_light {
  emission=(ray_mapped_emission(material,fetched.emission)+object_override_emission(hit.instance_id))*emission_weight;
  if !instance_emission_enabled && (hit.instance_flags&OBJECT_STATIC)==0u {
   emission=vec3(0.);
  }
 }
 if unlit {
  empty.base_color=max(vec3(0.),shade_unlit(unlit_surface(base,emission)).color);
  return empty;
 }
 var clusters=ClusterRange(0u,0u,0u);
 if local_lights_enabled || decals_enabled {
  clusters=cluster_range(hit.position,vec2(0.));
 }
 let context=ShadeContext(vec2(0.),SHADOW_RECEIVER_PROBE_HIT,false,true,clusters,untraced_reflection(),vec3(0.),vec3(0.));
 let s=ray_surface_from_maps(hit,material,base,emission,outgoing,context.clusters,fetched,true);
 let reflectance=surface_view_reflectance(s);
 let color=shade_lit_reflecting(s,context,reflectance).color;
 return probe_hit_light_plan(color,s,reflectance,context.clusters,random);
}
override ray_toon_enabled:bool=false;
// Radiance leaving a ray hit toward `outgoing` as `receiver`, a world-space
// reflection ray's hit (SHADOW_RECEIVER_CAPTURE) or a dynamic GI probe
// ray's (SHADOW_RECEIVER_PROBE_HIT), its ambient light unoccluded by the
// frame's ambient occlusion. An
// offscreen hit has no camera pixel or view depth: a reflection ray's hit
// takes the directional shadow's first cascade that holds it, with the
// fixed filter, and its environment specular from the installed probes and
// the reflection sky beyond them, as a probe capture's surfaces take it. A
// probe ray's hit takes its diffuse light alone and the one light `random`
// draws (probe_hit_light); other hits ignore `random`. Its maps are sampled
// at the level of detail of the ray's cone, which spreads by `cone_spread`
// radians from its origin (ray_cone); 0 samples level 0.
//
// A probe ray's hit on a material that does not emit into global
// illumination (MATERIAL_EMITS_INTO_GI clear, from
// SurfaceMaterial::emits_into_gi), a fixture a scene light stands for,
// takes none of the light the material gives off itself: its emission, and
// an unlit material's whole colour, all of which is its own light. That light
// reaches the probes once, through the scene light and the hits it lights.
// The hit still ends the ray, so the surface occludes, and a lit one still
// reflects the light that reaches it, as Unity's emission GI flag None
// keeps a glowing material's light out of its GI while the object stays a
// GI contributor (MaterialGlobalIlluminationFlags.None, practice only).
// Not taken: Godot's GeometryInstance3D.gi_mode, Unity's Contribute GI and
// Unreal's Affect Dynamic Indirect Lighting, which take the whole object out
// of GI, occluder and bounce too. A reflection ray's hit keeps it: a
// reflection shows the fixture as it glows.
fn shade_ray_hit(hit:SceneHit,outgoing:vec3<f32>,receiver:u32,random:vec3<f32>,cone_spread:f32)->vec3<f32> {
 let material=scene_material(hit.material_word);
 let cone=ray_cone(hit,outgoing,cone_spread);
 let probe_hit=receiver==SHADOW_RECEIVER_PROBE_HIT;
 let own_light=!probe_hit || ray_emits_into_gi(material.values.flags,hit.instance_flags);
 let unlit=(material.values.flags&MATERIAL_UNLIT)!=0u;
 if unlit && !own_light {
  return vec3(0.);
 }
 let fetched=ray_fetch_surface_maps(hit,material,cone,true,own_light,unlit,probe_hit);
 let base=material.values.base*hit.color*fetched.base*object_override_tint(hit.instance_id);
 var emission=vec3(0.);
 if own_light {
  emission=ray_mapped_emission(material,fetched.emission)+object_override_emission(hit.instance_id);
  if !instance_emission_enabled && (hit.instance_flags&OBJECT_STATIC)==0u {
   emission=vec3(0.);
  }
 }
 if unlit {
  return shade_unlit(unlit_surface(base,emission)).color;
 }
 var clusters=ClusterRange(0u,0u,0u);
 if local_lights_enabled || decals_enabled {
  clusters=cluster_range(hit.position,vec2(0.));
 }
 let context=ShadeContext(vec2(0.),receiver,!probe_hit,true,clusters,untraced_reflection(),vec3(0.),vec3(0.));
 let s=ray_surface_from_maps(hit,material,base,emission,outgoing,context.clusters,fetched,probe_hit);
 let reflectance=surface_view_reflectance(s);
 if ray_toon_enabled && !probe_hit && (material.values.flags&MATERIAL_TOON)!=0u {
  let toon=decode_toon(scene_source[hit.material_word+SCENE_MATERIAL_TOON_SHADOW],scene_source[hit.material_word+SCENE_MATERIAL_TOON_RIM]);
  return max(vec3(0.),shade_visible(s,context,reflectance,toon).color);
 }
 var color=shade_lit_reflecting(s,context,reflectance).color;
 if probe_hit {
  color+=probe_hit_light_reflecting(s,reflectance,context.clusters,random);
 }
 return max(vec3(0.),color);
}
